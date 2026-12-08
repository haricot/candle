//! Hardware-independent analysis shared by the physical WMMA gate.
use std::time::Duration;

pub(super) const MAX_P95_RATIO: f64 = 1.03;

pub(super) fn percentile_sorted(samples: &[Duration], percentile: usize) -> Duration {
    samples[(samples.len() * percentile).div_ceil(100) - 1]
}

/// Exact one-sided sign test on paired, interleaved samples. Ties are
/// excluded. Under the null, a nonzero pair is equally likely to go either
/// way. This detects a systematic slowdown; it does not prove equivalence.
pub(super) fn slowdown_p_value(legacy: &[Duration], ptx: &[Duration]) -> f64 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_nearest_rank_for_gate() {
        let v = (1..=100).map(Duration::from_nanos).collect::<Vec<_>>();
        assert_eq!(percentile_sorted(&v, 50), Duration::from_nanos(50));
        assert_eq!(percentile_sorted(&v, 95), Duration::from_nanos(95));
        assert_eq!(MAX_P95_RATIO, 1.03);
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
