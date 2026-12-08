//! Dense WMMA prefill and decode pilot. Both retain their original tensor-core
//! tiles, and compute integer expert offsets on the same driver stream.
use candle::cuda_backend::cudarc::driver::{
    CudaSlice, CudaView, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use candle::cuda_backend::{kernels, CudaDType, CudaDevice};
use candle::{CudaStorage, DType, Layout, Result, Storage, Tensor};

pub(super) fn view<'a, T: CudaDType>(
    storage: &'a Storage,
    layout: &Layout,
    len: usize,
) -> Result<CudaView<'a, T>> {
    let Storage::Cuda(storage) = storage else {
        candle::bail!("dense WMMA PTX requires CUDA tensors");
    };
    if !layout.is_contiguous() {
        candle::bail!("dense WMMA PTX requires contiguous tensor views");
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

pub(super) fn launch<T: CudaDType + DeviceRepr + ValidAsZeroBits>(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    expert_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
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
        || (!is_prefill && experts > 1024)
        || topk > experts
        || features.div_ceil(32) > 65535
        || sorted_token_ids.elem_count() != routes
        || expert_ids.elem_count() != routes
        || topk_weights
            .as_ref()
            .is_some_and(|t| t.elem_count() != routes)
    {
        candle::bail!("invalid shape for dense WMMA PTX");
    }
    let (size_m, size_n, size_k, num_experts, topk) = (
        pos_i32(routes)?,
        pos_i32(features)?,
        pos_i32(cols)?,
        pos_i32(experts)?,
        pos_i32(topk)?,
    );
    let symbol = match (input.dtype(), is_prefill) {
        (DType::F16, false) => "candle_wmma_decode_f16",
        (DType::F16, true) => "candle_wmma_prefill_f16",
        (DType::BF16, false) => "candle_wmma_decode_bf16",
        (DType::BF16, true) => "candle_wmma_prefill_bf16",
        _ => candle::bail!("dense WMMA PTX requires FP16 or BF16"),
    };
    for tensor in [weights, sorted_token_ids, expert_ids]
        .into_iter()
        .chain(topk_weights.iter())
    {
        if !input.device().same_device(tensor.device()) {
            candle::bail!("dense WMMA PTX inputs must share one CUDA device");
        }
    }
    let dev = input.device().as_cuda_device()?;
    let count = dev.get_or_load_func("candle_wmma_decode_count", module)?;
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
    }
    prefix(dev, &counts, &mut offsets, experts)?;
    // SAFETY: count and prefix ran on this stream, the validated views
    // cover the vectorized accesses, and the GEMM checks token-pair indices.
    unsafe {
        // Same per-phase tiles and layout as the original host wrapper:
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

const PREFIX_TILE: usize = 256;

pub(super) fn prefix(
    dev: &CudaDevice,
    counts: &CudaSlice<i32>,
    offsets: &mut CudaSlice<i32>,
    len: usize,
) -> Result<()> {
    let n = pos_i32(len)?;
    let module = &kernels::MOE_WMMA;
    if len <= 1024 {
        let scan = dev.get_or_load_func("candle_wmma_decode_scan", module)?;
        let threads = len.max(32) as u32;
        // SAFETY: the caller provides len counts and len + 1 offsets.
        unsafe {
            scan.builder()
                .arg(counts)
                .arg(offsets)
                .arg(&n)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: threads * 4,
                })
        }
        .map_err(candle::Error::wrap)?;
    } else {
        let scan = dev.get_or_load_func("candle_wmma_scan_tiles", module)?;
        let add = dev.get_or_load_func("candle_wmma_add_tiles", module)?;
        let tiles = len.div_ceil(PREFIX_TILE);
        let mut totals = dev.alloc_zeros::<i32>(tiles)?;
        let mut bases = dev.alloc_zeros::<i32>(tiles + 1)?;
        let cfg = LaunchConfig {
            grid_dim: (tiles as u32, 1, 1),
            block_dim: (PREFIX_TILE as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: grids cover len counts, with per-kernel bounds checks;
        // each block owns a disjoint tile and one total. offsets[0] starts
        // at zero and is not modified by the large-vector kernels.
        unsafe {
            scan.builder()
                .arg(counts)
                .arg(&mut *offsets)
                .arg(&mut totals)
                .arg(&n)
                .launch(cfg)
                .map_err(candle::Error::wrap)?;
        }
        // tiles < len here, and all launches share the Candle device stream.
        prefix(dev, &totals, &mut bases, tiles)?;
        unsafe {
            add.builder()
                .arg(offsets)
                .arg(&bases)
                .arg(&n)
                .launch(cfg)
                .map_err(candle::Error::wrap)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "wmma_benchmark.rs"]
mod wmma_benchmark;

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    fn gate_dtypes(device: &candle::Device) -> Result<Vec<DType>> {
        use kernels::moe_selection::{compiled_moe_backend, MoeBackend};
        let (major, minor) = device
            .as_cuda_device()?
            .cuda_stream()
            .context()
            .compute_capability()
            .map_err(candle::Error::wrap)?;
        let cc = major * 10 + minor;
        if cc < 70 || compiled_moe_backend(0) != Some(MoeBackend::Wmma) {
            candle::bail!("dense WMMA cutover requires an SM70+ GPU and matching build");
        }
        let mut dtypes = vec![DType::F16];
        if cc >= 80 {
            if compiled_moe_backend(1) != Some(MoeBackend::Wmma) {
                candle::bail!("SM80+ cutover must also test BF16; rebuild for this GPU");
            }
            dtypes.push(DType::BF16);
        }
        eprintln!("WMMA_DENSE_CUTOVER_GPU cc={cc} dtypes={dtypes:?}");
        Ok(dtypes)
    }

    #[test]
    #[ignore = "requires compatible WMMA hardware and the pilot variable unset"]
    fn wmma_dense_prefill_and_decode_match_legacy() -> Result<()> {
        assert!(std::env::var_os(super::super::DENSE_WMMA_PILOT).is_none());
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
        for dt in gate_dtypes(&device)? {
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
                for is_prefill in [false, true] {
                    let expected = super::super::moe_gemm(
                        &input,
                        &weights,
                        &scales,
                        &pairs,
                        &expert_ids,
                        2,
                        is_prefill,
                    )?;
                    let actual = if dt == DType::F16 {
                        launch::<f16>(
                            &input,
                            &weights,
                            &scales,
                            &pairs,
                            &expert_ids,
                            2,
                            is_prefill,
                        )?
                    } else {
                        launch::<bf16>(
                            &input,
                            &weights,
                            &scales,
                            &pairs,
                            &expert_ids,
                            2,
                            is_prefill,
                        )?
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
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a compatible WMMA GPU"]
    fn wmma_dense_prefix_matches_integer_oracle() -> Result<()> {
        let device = candle::Device::new_cuda(0)?;
        let dev = device.as_cuda_device()?;
        let stream = dev.cuda_stream();
        for len in [1, 31, 32, 256, 1024, 1025, 2049, 262145] {
            let counts: Vec<i32> = (0..len)
                .map(|i| {
                    if i % 11 == 0 || i + 1 == len {
                        (i % 7 + 1) as i32
                    } else {
                        0
                    }
                })
                .collect();
            let device_counts = stream.clone_htod(&counts).map_err(candle::Error::wrap)?;
            let mut offsets = dev.alloc_zeros::<i32>(len + 1)?;
            prefix(dev, &device_counts, &mut offsets, len)?;
            let actual = stream.clone_dtoh(&offsets).map_err(candle::Error::wrap)?;
            let expected: Vec<i32> = std::iter::once(0)
                .chain(counts.iter().scan(0, |sum, n| {
                    *sum += *n;
                    Some(*sum)
                }))
                .collect();
            assert_eq!(actual, expected, "expert count {len}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires compatible WMMA hardware and the pilot variable unset"]
    fn wmma_dense_prefill_sparse_large_expert_set() -> Result<()> {
        assert!(std::env::var_os(super::super::DENSE_WMMA_PILOT).is_none());
        let device = candle::Device::new_cuda(0)?;
        gate_dtypes(&device)?;
        let input = Tensor::from_vec(
            (0..32).map(|i| (i % 7) as f32 * 0.125).collect::<Vec<_>>(),
            (2, 16),
            &device,
        )?
        .to_dtype(DType::F16)?;
        let weights = Tensor::ones((1025, 33, 16), DType::F16, &device)?;
        let pairs = Tensor::from_vec(vec![3u32, 1, 0, 2], 4, &device)?;
        let experts = Tensor::from_vec(vec![0u32, 256, 1024, 1024], 4, &device)?;
        let legacy = super::super::moe_gemm(&input, &weights, &None, &pairs, &experts, 2, true)?;
        let ptx = launch::<f16>(&input, &weights, &None, &pairs, &experts, 2, true)?;
        assert_eq!(
            ptx.flatten_all()?.to_vec1::<f16>()?,
            legacy.flatten_all()?.to_vec1::<f16>()?,
        );
        Ok(())
    }

    #[test]
    #[ignore = "timing gate: needs an idle WMMA GPU and the pilot variable unset"]
    fn wmma_dense_cutover_latency() -> Result<()> {
        use super::wmma_benchmark::{percentile_sorted, slowdown_p_value, MAX_P95_RATIO};
        use std::time::{Duration, Instant};
        assert!(std::env::var_os(super::super::DENSE_WMMA_PILOT).is_none());
        let device = candle::Device::new_cuda(0)?;
        let dtypes = gate_dtypes(&device)?;

        // An empty Candle module cache, not a claim that the driver's
        // persistent JIT cache is cold. Exclude these loads from warm samples.
        let first = {
            let cold = candle::Device::new_cuda(0)?;
            cold.synchronize()?;
            let start = Instant::now();
            let entry = cold
                .as_cuda_device()?
                .get_or_load_func("candle_wmma_decode_count", &kernels::MOE_WMMA)?;
            let elapsed = start.elapsed();
            std::hint::black_box(entry);
            elapsed
        };
        eprintln!("WMMA_DENSE_COLD candle_cache=empty driver_cache=uncontrolled module_first_entry_us={:.2}",
            first.as_secs_f64() * 1e6);

        fn sample(device: &candle::Device, f: &dyn Fn() -> Result<Tensor>) -> Result<Duration> {
            device.synchronize()?;
            let start = Instant::now();
            let output = f()?;
            device.synchronize()?;
            let elapsed = start.elapsed();
            std::hint::black_box(output);
            Ok(elapsed)
        }

        const E: usize = 32;
        const N: usize = 256;
        const K: usize = 256;
        const TOPK: usize = 2;
        const SAMPLES: usize = 100;
        let mut within_budget = true;
        // Correct for the four warm shapes evaluated per supported dtype.
        let alpha = 0.05 / (dtypes.len() * 4) as f64;
        for dt in dtypes {
            let weights = Tensor::ones((E, N, K), dt, &device)?;
            for (tokens, is_prefill) in [(1, false), (16, false), (64, true), (256, true)] {
                let input = Tensor::ones((tokens, K), dt, &device)?;
                let mut routed: Vec<(u32, u32)> = (0..tokens * TOPK)
                    .map(|pair| ((pair % E) as u32, pair as u32))
                    .collect();
                routed.sort_unstable();
                let (experts, pairs): (Vec<u32>, Vec<u32>) = routed.into_iter().unzip();
                let experts = Tensor::from_vec(experts, tokens * TOPK, &device)?;
                let pairs = Tensor::from_vec(pairs, tokens * TOPK, &device)?;
                let legacy = || {
                    super::super::moe_gemm(
                        &input, &weights, &None, &pairs, &experts, TOPK, is_prefill,
                    )
                };
                let ptx = || {
                    if dt == DType::F16 {
                        launch::<f16>(&input, &weights, &None, &pairs, &experts, TOPK, is_prefill)
                    } else {
                        launch::<bf16>(&input, &weights, &None, &pairs, &experts, TOPK, is_prefill)
                    }
                };
                for _ in 0..10 {
                    sample(&device, &legacy)?;
                    sample(&device, &ptx)?;
                }
                let mut before = Vec::with_capacity(SAMPLES);
                let mut after = Vec::with_capacity(SAMPLES);
                for i in 0..SAMPLES {
                    if i % 2 == 0 {
                        before.push(sample(&device, &legacy)?);
                        after.push(sample(&device, &ptx)?);
                    } else {
                        after.push(sample(&device, &ptx)?);
                        before.push(sample(&device, &legacy)?);
                    }
                }
                let p = slowdown_p_value(&before, &after);
                before.sort_unstable();
                after.sort_unstable();
                let (p50_before, p50_after) = (
                    percentile_sorted(&before, 50),
                    percentile_sorted(&after, 50),
                );
                let (p95_before, p95_after) = (
                    percentile_sorted(&before, 95),
                    percentile_sorted(&after, 95),
                );
                let p95_ratio = p95_after.as_secs_f64() / p95_before.as_secs_f64();
                let median_slower = p50_after > p50_before && p < alpha;
                eprintln!("WMMA_DENSE_WARM dtype={dt:?} prefill={is_prefill} tokens={tokens} legacy_p50_us={:.2} ptx_p50_us={:.2} legacy_p95_us={:.2} ptx_p95_us={:.2} p95_ratio={p95_ratio:.4} paired_p={p:.6} alpha={alpha:.6}",
                    p50_before.as_secs_f64() * 1e6, p50_after.as_secs_f64() * 1e6,
                    p95_before.as_secs_f64() * 1e6, p95_after.as_secs_f64() * 1e6);
                within_budget &= p95_ratio <= MAX_P95_RATIO && !median_slower;
            }
        }
        assert!(
            within_budget,
            "dense WMMA PTX regressed at P50 or exceeded the 3% warm P95 gate"
        );
        Ok(())
    }
}
