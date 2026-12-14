//! Deterministic initialization shared by the CPU exercises.
use anyhow::Result;
use candle_core::Tensor;
use candle_nn::{AdamW, VarMap};
use rand::{rngs::StdRng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

pub fn gaussian(rng: &mut StdRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let x: f32 = StandardNormal.sample(rng);
            x * scale
        })
        .collect()
}

// The Candle CPU RNG is not seedable. Set the example's weights in stable order.
pub fn optimizer(vm: &VarMap, seed: u64) -> Result<AdamW> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut vars = vm
        .data()
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect::<Vec<_>>();
    vars.sort_by(|x, y| x.0.cmp(&y.0));
    for (name, v) in vars {
        // Keep BatchNorm's zero mean and unit variance.
        if name.ends_with("running_mean") || name.ends_with("running_var") {
            continue;
        }
        let n = v.elem_count();
        let data = if name.ends_with("bias") {
            vec![0.; n]
        } else if name.ends_with("weight") && v.rank() == 1 {
            vec![1.; n]
        } else {
            let scale = if name.ends_with("weight") {
                (v.dims()[1..].iter().product::<usize>() as f32)
                    .sqrt()
                    .recip()
            } else {
                0.12
            };
            gaussian(&mut rng, n, scale)
        };
        v.set(&Tensor::from_vec(data, v.shape(), v.device())?)?;
    }
    Ok(AdamW::new_lr(vm.all_vars(), 0.005)?)
}
