//! Dense WMMA decode pilot: launch the original decode tile and the existing
//! light prefix scan through Candle's driver cache, without a host trampoline.
use candle::cuda_backend::cudarc::driver::{
    CudaView, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use candle::cuda_backend::{kernels, CudaDType};
use candle::{CudaStorage, DType, Layout, Result, Storage, Tensor};

fn view<'a, T: CudaDType>(
    storage: &'a Storage,
    layout: &Layout,
    len: usize,
) -> Result<CudaView<'a, T>> {
    let Storage::Cuda(storage) = storage else {
        candle::bail!("WMMA PTX decode requires CUDA tensors");
    };
    if !layout.is_contiguous() {
        candle::bail!("WMMA PTX decode requires contiguous tensor views");
    }
    let start = layout.start_offset();
    let end = start
        .checked_add(len)
        .ok_or_else(|| candle::Error::msg("WMMA PTX tensor view overflow"))?;
    storage
        .as_cuda_slice::<T>()?
        .try_slice(start..end)
        .ok_or_else(|| candle::Error::msg("WMMA PTX tensor view exceeds device storage"))
}

fn pos_i32(n: usize) -> Result<i32> {
    i32::try_from(n)
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| candle::Error::msg("WMMA PTX dimensions must fit positive i32"))
}

pub(super) fn decode<T: CudaDType + DeviceRepr + ValidAsZeroBits>(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    expert_ids: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    let module = &kernels::MOE_WMMA;
    let (rows, cols) = input.dims2()?;
    let (experts, features, weight_cols) = weights.dims3()?;
    let routes = if topk_weights.is_some() {
        rows
    } else {
        rows.checked_mul(topk)
            .ok_or_else(|| candle::Error::msg("WMMA PTX route count overflow"))?
    };
    if cols != weight_cols
        || cols % 8 != 0
        || cols > (i32::MAX as usize - 16)
        || routes > (i32::MAX as usize - 32)
        || experts > 1024
        || topk > experts
        || features.div_ceil(32) > 65535
        || sorted_token_ids.elem_count() != routes
        || expert_ids.elem_count() != routes
        || topk_weights
            .as_ref()
            .is_some_and(|t| t.elem_count() != routes)
    {
        candle::bail!("invalid shape for WMMA PTX decode");
    }
    let (size_m, size_n, size_k, num_experts, topk) = (
        pos_i32(routes)?,
        pos_i32(features)?,
        pos_i32(cols)?,
        pos_i32(experts)?,
        pos_i32(topk)?,
    );
    let symbol = match input.dtype() {
        DType::F16 => "candle_wmma_decode_f16",
        DType::BF16 => "candle_wmma_decode_bf16",
        _ => candle::bail!("WMMA PTX decode requires FP16 or BF16"),
    };
    for tensor in [weights, sorted_token_ids, expert_ids]
        .into_iter()
        .chain(topk_weights.iter())
    {
        if !input.device().same_device(tensor.device()) {
            candle::bail!("WMMA PTX decode inputs must share one CUDA device");
        }
    }
    let dev = input.device().as_cuda_device()?;
    let count = dev.get_or_load_func("candle_wmma_decode_count", module)?;
    let scan = dev.get_or_load_func("candle_wmma_decode_scan", module)?;
    let gemm = dev.get_or_load_func(symbol, module)?;
    let (x, xl) = input.storage_and_layout();
    let (w, wl) = weights.storage_and_layout();
    // float4 loads require 16-byte alignment (eight F16/BF16 elements).
    if xl.start_offset() % 8 != 0 || wl.start_offset() % 8 != 0 {
        candle::bail!("WMMA PTX input and weight views must be 16-byte aligned");
    }
    let (sorted, sl) = sorted_token_ids.storage_and_layout();
    let (ids, il) = expert_ids.storage_and_layout();
    let x = view::<T>(&x, xl, input.elem_count())?;
    let w = view::<T>(&w, wl, weights.elem_count())?;
    let sorted = view::<u32>(&sorted, sl, routes)?;
    let ids = view::<u32>(&ids, il, routes)?;
    let scalars = topk_weights.as_ref().map(Tensor::storage_and_layout);
    let scalars = match &scalars {
        Some((storage, layout)) => Some(view::<f32>(storage, layout, routes)?),
        None => None,
    };
    let stream = dev.cuda_stream();
    let (scalars_ptr, scalars_guard) = match &scalars {
        Some(s) => {
            let (ptr, guard) = s.device_ptr(&stream);
            (ptr, Some(guard))
        }
        None => (0, None),
    };
    let mut counts = dev.alloc_zeros::<i32>(experts)?;
    let mut offsets = dev.alloc_zeros::<i32>(experts + 1)?;
    let out_len = routes
        .checked_mul(features)
        .ok_or_else(|| candle::Error::msg("WMMA PTX output size overflow"))?;
    let mut output = dev.alloc_zeros::<T>(out_len)?;

    // SAFETY: the count kernel guards expert IDs. Each block below
    // uses the same stream; the scan has enough threads/shared memory to
    // cover the bounded expert vector; the GEMM checks token-pair indices.
    unsafe {
        count
            .builder()
            .arg(&ids)
            .arg(&mut counts)
            .arg(&size_m)
            .arg(&num_experts)
            .launch(LaunchConfig {
                grid_dim: (routes.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(candle::Error::wrap)?;
        let scan_threads = experts.max(32) as u32;
        scan.builder()
            .arg(&counts)
            .arg(&mut offsets)
            .arg(&num_experts)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (scan_threads, 1, 1),
                shared_mem_bytes: scan_threads * 4,
            })
            .map_err(candle::Error::wrap)?;
        // Same decode tile and layout as the original host wrapper:
        // A/B: 32×16×2 bytes each, plus C: 32×32×4 bytes.
        gemm.builder()
            .arg(&x)
            .arg(&w)
            .arg(&sorted)
            .arg(&offsets)
            .arg(&scalars_ptr)
            .arg(&mut output)
            .arg(&num_experts)
            .arg(&topk)
            .arg(&size_m)
            .arg(&size_n)
            .arg(&size_k)
            .launch(LaunchConfig {
                grid_dim: (experts as u32, features.div_ceil(32) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 6144,
            })
            .map_err(candle::Error::wrap)?;
    }
    drop(scalars_guard);
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
        (routes, features),
        candle::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    #[test]
    #[ignore = "requires a compatible WMMA GPU and CANDLE_MOE_WMMA_DECODE unset"]
    fn wmma_dense_decode_matches_legacy() -> Result<()> {
        assert_ne!(
            std::env::var_os("CANDLE_MOE_WMMA_DECODE").as_deref(),
            Some(std::ffi::OsStr::new("ptx")),
        );
        let device = candle::Device::new_cuda(0)?;
        let pairs = Tensor::from_vec(vec![0u32, 2, 1, 3], 4, &device)?;
        let expert_ids = Tensor::from_vec(vec![0u32, 0, 1, 1], 4, &device)?;
        let raw_weights = Tensor::from_vec(
            (0..2 * 33 * 16)
                .map(|i| (i % 7) as f32 * 0.125)
                .collect::<Vec<_>>(),
            (2, 33, 16),
            &device,
        )?;
        let (major, minor) = device
            .as_cuda_device()?
            .cuda_stream()
            .context()
            .compute_capability()
            .map_err(candle::Error::wrap)?;
        let cap = major as usize * 10 + minor as usize;
        for (dt, dtype_id) in [(DType::F16, 0), (DType::BF16, 1)] {
            if kernels::moe_selection::select_moe_backend(cap, dtype_id)
                != Some(kernels::moe_selection::MoeBackend::Wmma)
                || kernels::moe_selection::compiled_moe_backend(dtype_id)
                    != Some(kernels::moe_selection::MoeBackend::Wmma)
            {
                if dt == DType::F16 {
                    candle::bail!("test requires a WMMA build and GPU");
                }
                continue;
            }
            let weights = raw_weights.to_dtype(dt)?;
            for scales in [
                None,
                Some(Tensor::from_vec(vec![0.25f32, 1., 0.5, 0.75], 4, &device)?),
            ] {
                let rows = if scales.is_some() { 4 } else { 2 };
                let input = Tensor::from_vec(
                    (0..rows * 16)
                        .map(|i| (i % 11) as f32 * 0.0625)
                        .collect::<Vec<_>>(),
                    (rows, 16),
                    &device,
                )?
                .to_dtype(dt)?;
                let expected = super::super::moe_gemm(
                    &input,
                    &weights,
                    &scales,
                    &pairs,
                    &expert_ids,
                    2,
                    false,
                )?;
                let actual = if dt == DType::F16 {
                    decode::<f16>(&input, &weights, &scales, &pairs, &expert_ids, 2)?
                } else {
                    decode::<bf16>(&input, &weights, &scales, &pairs, &expert_ids, 2)?
                };
                assert_eq!(
                    actual
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                    expected
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                );
            }
        }
        Ok(())
    }
}
