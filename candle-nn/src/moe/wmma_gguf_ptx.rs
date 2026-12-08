//! Qualification of the dynamically loaded GGUF WMMA prefill path. The
//! static production control is kept until this passes on actual hardware.
use super::wmma_ptx::{prefix, view};
use candle::cuda_backend::cudarc::driver::{DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg};
use candle::cuda_backend::{kernels, CudaDType};
use candle::quantized::{GgmlDType, QTensor};
use candle::{CudaStorage, DType, Device, Result, Storage, Tensor};
use half::{bf16, f16};

fn codec(dtype: GgmlDType) -> Option<(&'static str, u32)> {
    Some(match dtype {
        GgmlDType::Q8_0 => ("q8_0", 32),
        GgmlDType::Q4K => ("q4_k", 32),
        GgmlDType::Q2K => ("q2_k", 64),
        GgmlDType::Q3K => ("q3_k", 64),
        GgmlDType::Q5K => ("q5_k", 64),
        GgmlDType::Q6K => ("q6_k", 64),
        _ => return None,
    })
}

fn launch<T: CudaDType + DeviceRepr>(
    input: &Tensor,
    weights: &QTensor,
    scales: &Option<Tensor>,
    pairs: &Tensor,
    experts: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    let (rows, k) = input.dims2()?;
    let (e, n, wk) = weights.shape().dims3()?;
    let routes = if scales.is_some() {
        rows
    } else {
        rows.checked_mul(topk)
            .ok_or_else(|| candle::Error::msg("GGUF WMMA route overflow"))?
    };
    let dtype = weights.dtype();
    let (name, lanes) =
        codec(dtype).ok_or_else(|| candle::Error::msg("unsupported GGUF WMMA codec"))?;
    let qk = dtype.block_size();
    if n == 0
        || n.div_ceil(32) > 65535
        || k == 0
        || k != wk
        || k % qk != 0
        || k > i32::MAX as usize - qk
        || e == 0
        || e > i32::MAX as usize
        || routes == 0
        || routes > i32::MAX as usize - 32
        || topk == 0
        || topk > e
        || pairs.elem_count() != routes
        || experts.elem_count() != routes
        || scales.as_ref().is_some_and(|s| s.elem_count() != routes)
    {
        candle::bail!("invalid GGUF WMMA prefill shape");
    }
    let dev = input.device().as_cuda_device()?;
    if !input.device().same_device(&weights.device())
        || [pairs, experts]
            .into_iter()
            .chain(scales.iter())
            .any(|x| !input.device().same_device(x.device()))
    {
        candle::bail!("GGUF WMMA prefill requires one CUDA device");
    }
    let ty = match input.dtype() {
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        _ => candle::bail!("GGUF WMMA prefill requires FP16/BF16"),
    };
    let count = dev.get_or_load_func("candle_wmma_decode_count", &kernels::MOE_WMMA)?;
    let func = dev.get_or_load_func(
        &format!("candle_gguf_wmma_{name}_{ty}"),
        &kernels::MOE_WMMA_GGUF,
    )?;
    let (x, xl) = input.storage_and_layout();
    if xl.start_offset() % 8 != 0 {
        candle::bail!("GGUF WMMA input view must be aligned to 16 bytes");
    }
    let x = view::<T>(&x, xl, input.elem_count())?;
    let (pair, pl) = pairs.storage_and_layout();
    let pair = view::<u32>(&pair, pl, routes)?;
    let (expert, el) = experts.storage_and_layout();
    let expert = view::<u32>(&expert, el, routes)?;
    let scales_storage = scales.as_ref().map(Tensor::storage_and_layout);
    let scales_view = match &scales_storage {
        Some((s, l)) => Some(view::<f32>(s, l, routes)?),
        None => None,
    };
    let stream = dev.cuda_stream();
    let (scales_ptr, scales_guard) = match &scales_view {
        Some(s) => {
            let (ptr, guard) = s.device_ptr(&stream);
            (ptr, Some(guard))
        }
        None => (0, None),
    };
    let (w, weights_guard) = weights.device_ptr_with_guard(&stream)?;
    let w = w as u64;
    let (e_i, t_i, r_i, n_i, k_i) = (e as i32, topk as i32, routes as i32, n as i32, k as i32);
    let mut counts = dev.alloc_zeros::<i32>(e)?;
    let mut offsets = dev.alloc_zeros::<i32>(e + 1)?;
    let mut out = dev.alloc_zeros::<f32>(
        routes
            .checked_mul(n)
            .ok_or_else(|| candle::Error::msg("GGUF WMMA output overflow"))?,
    )?;
    // Same 32x32 tile and byte layout as the legacy host wrapper.
    let shared =
        ((2 * 32 * qk * 2 + 32 * dtype.type_size()).next_multiple_of(4) + 32 * 32 * 4) as u32;
    // SAFETY: the CUDA count kernel guards expert IDs; all buffers are
    // bounded above and the prefix/GEMM run on the same context and stream.
    unsafe {
        count
            .builder()
            .arg(&expert)
            .arg(&mut counts)
            .arg(&r_i)
            .arg(&e_i)
            .launch(LaunchConfig {
                grid_dim: (routes.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(candle::Error::wrap)?;
    }
    prefix(dev, &counts, &mut offsets, e)?;
    unsafe {
        func.builder()
            .arg(&x)
            .arg(&w)
            .arg(&pair)
            .arg(&offsets)
            .arg(&scales_ptr)
            .arg(&mut out)
            .arg(&e_i)
            .arg(&t_i)
            .arg(&r_i)
            .arg(&n_i)
            .arg(&k_i)
            .launch(LaunchConfig {
                grid_dim: (e as u32, n.div_ceil(32) as u32, 1),
                block_dim: (lanes, 4, 1),
                shared_mem_bytes: shared,
            })
            .map_err(candle::Error::wrap)?;
    }
    drop((weights_guard, scales_guard));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        (routes, n),
        candle::op::BackpropOp::none(),
        false,
    ))
}

#[test]
#[ignore = "requires physical SM70+ with a matching WMMA CUDA build"]
fn wmma_gguf_prefill_matches_legacy() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let (major, minor) = device
        .as_cuda_device()?
        .cuda_stream()
        .context()
        .compute_capability()
        .map_err(candle::Error::wrap)?;
    let cc = major * 10 + minor;
    if cc < 70
        || kernels::MOE_WMMA_GGUF.static_ptx().is_none()
        || (cc >= 80 && kernels::moe_selection::compiled_moe_backend(1).is_none())
    {
        candle::bail!("GGUF parity requires WMMA hardware and a matching build");
    }
    let pairs = Tensor::from_vec(vec![0u32, 2, 1, 3], 4, &device)?;
    let experts = Tensor::from_vec(vec![0u32, 0, 1, 1], 4, &device)?;
    for kind in [
        GgmlDType::Q8_0,
        GgmlDType::Q4K,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
    ] {
        let k = kind.block_size();
        let weights = Tensor::from_vec(
            (0..2 * 33 * k)
                .map(|i| (i % 19) as f32 * 0.125 - 1.)
                .collect::<Vec<_>>(),
            (2, 33, k),
            &Device::Cpu,
        )?;
        let weights = QTensor::quantize_onto(&weights, kind, &device)?;
        for ty in [DType::F16, DType::BF16] {
            if ty == DType::BF16 && cc < 80 {
                continue;
            }
            for scales in [
                None,
                Some(Tensor::from_vec(vec![0.25f32, 1., 0.5, 0.75], 4, &device)?),
            ] {
                let m = if scales.is_some() { 4 } else { 2 };
                let input = Tensor::from_vec(
                    (0..m * k)
                        .map(|i| (i % 13) as f32 * 0.0625)
                        .collect::<Vec<_>>(),
                    (m, k),
                    &device,
                )?;
                let legacy =
                    super::moe_gemm_gguf(&input, &weights, &scales, &pairs, &experts, 2, true, ty)?;
                let input = input.to_dtype(ty)?;
                let candidate = match ty {
                    DType::F16 => launch::<f16>(&input, &weights, &scales, &pairs, &experts, 2)?,
                    DType::BF16 => launch::<bf16>(&input, &weights, &scales, &pairs, &experts, 2)?,
                    _ => unreachable!(),
                };
                assert_eq!(
                    legacy.flatten_all()?.to_vec1::<f32>()?,
                    candidate.flatten_all()?.to_vec1::<f32>()?,
                    "{kind:?} {ty:?}"
                );
            }
        }
    }
    Ok(())
}
