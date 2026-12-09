//! Hardware-independent analysis shared by the physical WMMA gate.
use std::time::Duration;

fn percentile_sorted(samples: &[Duration], percentile: usize) -> Duration {
    samples[(samples.len() * percentile).div_ceil(100) - 1]
}

/// Exact one-sided sign test on paired, interleaved samples. Ties are
/// excluded. Under the null, a nonzero pair is equally likely to go either
/// way. This detects a systematic slowdown; it does not prove equivalence.
fn slowdown_p_value(legacy: &[Duration], ptx: &[Duration]) -> f64 {
    assert_eq!(legacy.len(), ptx.len());
    let mut positive = 0;
    let mut negative = 0;
    for (before, after) in legacy.iter().zip(ptx) {
        positive += usize::from(after > before);
        negative += usize::from(after < before);
    }
    let n = positive + negative;
    if positive <= negative {
        return 1.;
    }
    // P[X >= positive] = P[X <= negative] for Binomial(n, 1/2).
    // For the 100-pair gate this recurrence is exact up to f64 rounding.
    let mut term = 0.5_f64.powi(n as i32);
    let mut tail = term;
    for i in 1..=negative {
        term *= (n - i + 1) as f64 / i as f64;
        tail += term;
    }
    tail
}

fn within_budget(reference_p95: Duration, candidate_p95: Duration, p: f64, alpha: f64) -> bool {
    candidate_p95.as_nanos() * 100 <= reference_p95.as_nanos() * 103 && p >= alpha
}

pub(super) fn same_output(
    label: &str,
    reference: &candle::Tensor,
    candidate: &candle::Tensor,
) -> candle::Result<()> {
    use safetensors::tensor::View;
    if reference.dims() != candidate.dims() || reference.dtype() != candidate.dtype() {
        candle::bail!(
            "{label}: expected {:?} {:?}, got {:?} {:?}",
            reference.dims(),
            reference.dtype(),
            candidate.dims(),
            candidate.dtype()
        );
    }
    let reference = reference.data();
    let candidate = candidate.data();
    if let Some(i) = reference
        .iter()
        .zip(candidate.iter())
        .position(|(a, b)| a != b)
    {
        candle::bail!(
            "{label}: output differs at byte {i}: expected {:#04x}, got {:#04x}",
            reference[i],
            candidate[i]
        );
    }
    Ok(())
}

#[cfg(all(feature = "cuda", not(feature = "cuda-kernel-catalog")))]
pub(super) mod gpu {
    use super::*;
    use candle::cuda_backend::kernels;
    use candle::{DType, Device, Result, Tensor};
    use std::time::Instant;

    pub(crate) fn gate_dtypes(device: &Device, module: &kernels::Module) -> Result<Vec<DType>> {
        use kernels::moe_selection::{compiled_moe_backend, MoeBackend};
        let stream = device.as_cuda_device()?.cuda_stream();
        let ctx = stream.context();
        let (major, minor) = ctx.compute_capability().map_err(candle::Error::wrap)?;
        let cc = 10 * major + minor;
        let target = module
            .static_ptx()
            .and_then(|ptx| {
                ptx.lines()
                    .find_map(|line| line.trim().strip_prefix(".target "))
            })
            .and_then(|target| target.split([',', ' ']).next());
        if cc < 70
            || target != Some(format!("sm_{cc}").as_str())
            || compiled_moe_backend(0) != Some(MoeBackend::Wmma)
            || (cc >= 80 && compiled_moe_backend(1) != Some(MoeBackend::Wmma))
        {
            candle::bail!("WMMA qualification requires a matching SM70+ build: device sm_{cc}, PTX target {target:?}");
        }
        let mut dtypes = vec![DType::F16];
        if cc >= 80 {
            dtypes.push(DType::BF16);
        }
        let name = ctx.name().map_err(candle::Error::wrap)?;
        eprintln!("WMMA_GPU name={name:?} cc={cc} dtypes={dtypes:?}");
        Ok(dtypes)
    }

    pub(crate) fn sorted_routes(
        device: &Device,
        tokens: usize,
        experts: usize,
        topk: usize,
    ) -> Result<(Tensor, Tensor)> {
        let routes = tokens * topk;
        let mut routed: Vec<_> = (0..routes)
            .map(|pair| ((pair % experts) as u32, pair as u32))
            .collect();
        routed.sort_unstable();
        let (experts, pairs): (Vec<_>, Vec<_>) = routed.into_iter().unzip();
        Ok((
            Tensor::from_vec(experts, routes, device)?,
            Tensor::from_vec(pairs, routes, device)?,
        ))
    }

    pub(crate) fn first_load(label: &str, entries: &[(&kernels::Module, &str)]) -> Result<()> {
        let cold = Device::new_cuda(0)?;
        cold.synchronize()?;
        let cuda = cold.as_cuda_device()?;
        let start = Instant::now();
        for &(module, symbol) in entries {
            std::hint::black_box(cuda.get_or_load_func(symbol, module)?);
        }
        let elapsed = start.elapsed();
        eprintln!(
            "WMMA_COLD path={label} entries={} candle_cache=empty driver_cache=uncontrolled admission_us={:.2}",
            entries.len(),
            elapsed.as_secs_f64() * 1e6,
        );
        Ok(())
    }

    pub(crate) fn compare_warm(
        device: &Device,
        label: &str,
        cases: usize,
        legacy: impl Fn() -> Result<Tensor>,
        ptx: impl Fn() -> Result<Tensor>,
    ) -> Result<bool> {
        // Check the actual timed shape before collecting latencies.
        same_output(label, &legacy()?, &ptx()?)?;
        let sample = |f: &dyn Fn() -> Result<Tensor>| -> Result<Duration> {
            device.synchronize()?;
            let start = Instant::now();
            let output = f()?;
            device.synchronize()?;
            let elapsed = start.elapsed();
            std::hint::black_box(output);
            Ok(elapsed)
        };
        for _ in 0..10 {
            sample(&legacy)?;
            sample(&ptx)?;
        }
        const PAIRS: usize = 100;
        let mut before = Vec::with_capacity(PAIRS);
        let mut after = Vec::with_capacity(PAIRS);
        for i in 0..PAIRS {
            if i % 2 == 0 {
                before.push(sample(&legacy)?);
                after.push(sample(&ptx)?);
            } else {
                after.push(sample(&ptx)?);
                before.push(sample(&legacy)?);
            }
        }
        let p = slowdown_p_value(&before, &after);
        let alpha = 0.05 / cases as f64;
        before.sort_unstable();
        after.sort_unstable();
        let ref95 = percentile_sorted(&before, 95);
        let ptx95 = percentile_sorted(&after, 95);
        let us = |d: Duration| d.as_secs_f64() * 1e6;
        let pass = within_budget(ref95, ptx95, p, alpha);
        eprintln!("{label} legacy_p50_us={:.2} ptx_p50_us={:.2} legacy_p95_us={:.2} ptx_p95_us={:.2} p95_ratio={:.4} paired_p={p:.6} alpha={alpha:.6} pass={pass}",
            us(percentile_sorted(&before, 50)), us(percentile_sorted(&after, 50)), us(ref95), us(ptx95), us(ptx95) / us(ref95));
        Ok(pass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_nearest_rank_for_gate() {
        let v = (1..=100).map(Duration::from_nanos).collect::<Vec<_>>();
        assert_eq!(percentile_sorted(&v, 50), Duration::from_nanos(50));
        assert_eq!(percentile_sorted(&v, 95), Duration::from_nanos(95));
    }

    #[test]
    fn p95_boundary_and_paired_slowdown() {
        let ns = Duration::from_nanos;
        assert!(within_budget(ns(100), ns(103), 1.0, 0.01));
        assert!(!within_budget(ns(100), ns(104), 1.0, 0.01));
        assert!(!within_budget(ns(100), ns(100), 0.001, 0.01));
    }

    #[test]
    fn output_comparison_checks_bits_and_shape() -> candle::Result<()> {
        use candle::{Device, Tensor};
        let x = Tensor::from_vec(vec![0f32, 1.], 2, &Device::Cpu)?;
        let y = Tensor::from_vec(vec![-0f32, 1.], 2, &Device::Cpu)?;
        same_output("same", &x, &x)?;
        assert!(same_output("sign", &x, &y).is_err());
        assert!(same_output("shape", &x, &x.reshape((2, 1))?).is_err());
        Ok(())
    }

    #[test]
    fn paired_sign_test_keeps_order_and_excludes_ties() {
        let legacy = [Duration::from_nanos(10); 12];
        let mut ptx = legacy;
        assert_eq!(slowdown_p_value(&legacy, &ptx), 1.);
        ptx[..8].fill(Duration::from_nanos(11));
        assert_eq!(slowdown_p_value(&legacy, &ptx), 1. / 256.);
        assert_eq!(slowdown_p_value(&ptx, &legacy), 1.);
        ptx[8..].fill(Duration::from_nanos(9));
        assert!((slowdown_p_value(&legacy, &ptx) - 794. / 4096.).abs() < 1e-12);
    }
}
