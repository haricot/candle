//! Driver-loaded GGUF WMMA prefill. The historic launcher is a test control.
use super::wmma_ptx::{prefix, view};
use candle::cuda_backend::cudarc::driver::{DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg};
use candle::cuda_backend::{kernels, CudaDType};
use candle::quantized::{GgmlDType, QTensor};
use candle::{CudaStorage, DType, Result, Storage, Tensor};
use half::{bf16, f16};

fn entry(dtype: GgmlDType, activation: DType) -> Option<(&'static str, u32)> {
    // Use fixed entry names so a warmed cache lookup doesn't allocate.
    let (f16, bf16, lanes) = match dtype {
        GgmlDType::Q8_0 => (
            "candle_gguf_wmma_q8_0_f16",
            "candle_gguf_wmma_q8_0_bf16",
            32,
        ),
        GgmlDType::Q4K => (
            "candle_gguf_wmma_q4_k_f16",
            "candle_gguf_wmma_q4_k_bf16",
            32,
        ),
        GgmlDType::Q2K => (
            "candle_gguf_wmma_q2_k_f16",
            "candle_gguf_wmma_q2_k_bf16",
            64,
        ),
        GgmlDType::Q3K => (
            "candle_gguf_wmma_q3_k_f16",
            "candle_gguf_wmma_q3_k_bf16",
            64,
        ),
        GgmlDType::Q5K => (
            "candle_gguf_wmma_q5_k_f16",
            "candle_gguf_wmma_q5_k_bf16",
            64,
        ),
        GgmlDType::Q6K => (
            "candle_gguf_wmma_q6_k_f16",
            "candle_gguf_wmma_q6_k_bf16",
            64,
        ),
        _ => return None,
    };
    match activation {
        DType::F16 => Some((f16, lanes)),
        DType::BF16 => Some((bf16, lanes)),
        _ => None,
    }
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
    let (symbol, lanes) = entry(dtype, input.dtype())
        .ok_or_else(|| candle::Error::msg("unsupported GGUF WMMA codec or activation dtype"))?;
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
    let count = dev.get_or_load_func("candle_wmma_decode_count", &kernels::MOE_WMMA)?;
    let func = dev.get_or_load_func(symbol, &kernels::MOE_WMMA_GGUF)?;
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

// Both paths accept the same FP32 activations and include the input cast.
pub(super) fn prefill(
    input: &Tensor,
    weights: &QTensor,
    scales: &Option<Tensor>,
    pairs: &Tensor,
    experts: &Tensor,
    topk: usize,
    ty: DType,
) -> Result<Tensor> {
    let input = input.to_dtype(ty)?;
    match ty {
        DType::F16 => launch::<f16>(&input, weights, scales, pairs, experts, topk),
        DType::BF16 => launch::<bf16>(&input, weights, scales, pairs, experts, topk),
        _ => candle::bail!("GGUF WMMA prefill requires FP16/BF16"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe::wmma_benchmark::{
        gpu::{compare_warm, first_load, gate_dtypes, sorted_routes},
        same_output,
    };
    use candle::Device;
    const CODECS: [GgmlDType; 6] = [
        GgmlDType::Q8_0,
        GgmlDType::Q4K,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
    ];

    fn weights(kind: GgmlDType, e: usize, n: usize, k: usize, device: &Device) -> Result<QTensor> {
        let w = Tensor::from_vec(
            (0..e * n * k)
                .map(|i| (i % 19) as f32 * 0.125 - 1.)
                .collect::<Vec<_>>(),
            (e, n, k),
            &Device::Cpu,
        )?;
        QTensor::quantize_onto(&w, kind, device)
    }

    #[test]
    #[ignore = "requires physical SM70+ with a matching WMMA CUDA build"]
    fn wmma_gguf_prefill_matches_legacy() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtypes = gate_dtypes(&device, &kernels::MOE_WMMA_GGUF)?;
        // Cross both a 32-row tile boundary and a quantization-block boundary.
        const TOKENS: usize = 35;
        const TOPK: usize = 2;
        let routes = TOKENS * TOPK;
        let (experts, pairs) = sorted_routes(&device, TOKENS, 2, TOPK)?;
        for kind in CODECS {
            let k = 2 * kind.block_size();
            let weights = weights(kind, 2, 33, k, &device)?;
            for &ty in &dtypes {
                for weighted in [false, true] {
                    let scales = weighted
                        .then(|| {
                            Tensor::from_vec(
                                (0..routes).map(|i| (i % 4 + 1) as f32 * 0.25).collect(),
                                routes,
                                &device,
                            )
                        })
                        .transpose()?;
                    let m = if weighted { routes } else { TOKENS };
                    let input = Tensor::from_vec(
                        (0..m * k)
                            .map(|i| ((i % 13) as f32 - 6.) * 0.0625)
                            .collect::<Vec<_>>(),
                        (m, k),
                        &device,
                    )?;
                    let legacy = super::super::moe_gemm_gguf_impl(
                        &input, &weights, &scales, &pairs, &experts, TOPK, true, ty, true,
                    )?;
                    let ptx = super::super::moe_gemm_gguf(
                        &input, &weights, &scales, &pairs, &experts, TOPK, true, ty,
                    )?;
                    same_output(
                        &format!("{kind:?} {ty:?} weighted={weighted}"),
                        &legacy,
                        &ptx,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires physical SM70+ with a matching WMMA CUDA build"]
    fn wmma_gguf_prefill_q8_known_projection() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtypes = gate_dtypes(&device, &kernels::MOE_WMMA_GGUF)?;
        const K: usize = 64;
        const N: usize = 33;
        const M: usize = 35;
        // Two Q8_0 blocks per weight row. A maximum of 127 sets both scales
        // to one. The input reads only coefficients 1 and 33.
        let mut w = vec![0f32; N * K];
        for (col, row) in w.chunks_exact_mut(K).enumerate() {
            row[0] = 127.;
            row[1] = col as f32 - 16.;
            row[32] = 127.;
            row[33] = -2.;
        }
        let w = Tensor::from_vec(w, (1, N, K), &Device::Cpu)?;
        let w = QTensor::quantize_onto(&w, GgmlDType::Q8_0, &device)?;
        let mut x = vec![0f32; M * K];
        let mut expected = Vec::with_capacity(M * N);
        for (token, row) in x.chunks_exact_mut(K).enumerate() {
            row[1] = (token + 1) as f32;
            row[33] = 0.5;
            expected.extend((0..N).map(|col| row[1] * (col as f32 - 16.) - 1.));
        }
        let input = Tensor::from_vec(x, (M, K), &device)?;
        let oracle = Tensor::from_vec(expected, (M, N), &Device::Cpu)?;
        let (experts, pairs) = sorted_routes(&device, M, 1, 1)?;
        for ty in dtypes {
            let legacy = super::super::moe_gemm_gguf_impl(
                &input, &w, &None, &pairs, &experts, 1, true, ty, true,
            )?;
            let ptx =
                super::super::moe_gemm_gguf(&input, &w, &None, &pairs, &experts, 1, true, ty)?;
            same_output("Q8_0 reference vs CPU", &oracle, &legacy)?;
            same_output("Q8_0 PTX vs CPU", &oracle, &ptx)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "timing gate: needs an idle WMMA GPU with a matching build"]
    fn wmma_gguf_prefill_latency() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtypes = gate_dtypes(&device, &kernels::MOE_WMMA_GGUF)?;
        first_load(
            "gguf_prefill_q8_0_f16",
            &[
                (&kernels::MOE_WMMA, "candle_wmma_decode_count"),
                (&kernels::MOE_WMMA, "candle_wmma_decode_scan"),
                (&kernels::MOE_WMMA_GGUF, "candle_gguf_wmma_q8_0_f16"),
            ],
        )?;
        const E: usize = 8;
        const K: usize = 512;
        const TOPK: usize = 2;
        let shapes = [32, 128];
        let cases = CODECS.len() * dtypes.len() * shapes.len();
        let mut within_budget = true;
        for kind in CODECS {
            let weights = weights(kind, E, 128, K, &device)?;
            for &ty in &dtypes {
                for tokens in shapes {
                    let (experts, pairs) = sorted_routes(&device, tokens, E, TOPK)?;
                    let input = Tensor::ones((tokens, K), DType::F32, &device)?;
                    let label =
                        format!("WMMA_GGUF_WARM codec={kind:?} dtype={ty:?} tokens={tokens}");
                    within_budget &= compare_warm(
                        &device,
                        &label,
                        cases,
                        || {
                            super::super::moe_gemm_gguf_impl(
                                &input, &weights, &None, &pairs, &experts, TOPK, true, ty, true,
                            )
                        },
                        || {
                            super::super::moe_gemm_gguf(
                                &input, &weights, &None, &pairs, &experts, TOPK, true, ty,
                            )
                        },
                    )?;
                }
            }
        }
        assert!(
            within_budget,
            "GGUF WMMA prefill regressed at P50 or exceeded the 3% warm P95 gate"
        );
        Ok(())
    }
}
