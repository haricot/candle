//! Reproducible, small CPU training runs. No network or pretrained weights.
use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor};
use candle_jepa::{
    causal::CausalJepa,
    discrete::{Codebook, DiscreteJepa},
    ijepa::{IJepa, VisionConfig},
    lejepa::{LeJepa, SigReg},
    PatchMask, TransformerConfig,
};
use candle_nn::{AdamW, Optimizer, VarBuilder, VarMap};
use rand::{rngs::StdRng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

const NET: TransformerConfig = TransformerConfig {
    width: 12,
    depth: 1,
    heads: 3,
    mlp: 24,
};
const IMAGE: VisionConfig = VisionConfig {
    image_size: 8,
    patch_size: 2,
    channels: 1,
    transformer: NET,
};
const CPU: Device = Device::Cpu;
const STEPS: usize = 32;

fn gaussian(rng: &mut StdRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let x: f32 = StandardNormal.sample(rng);
            x * scale
        })
        .collect()
}

// The Candle CPU RNG is not seedable. Set the example's weights in stable order.
fn optimizer(vm: &VarMap) -> Result<AdamW> {
    let mut rng = StdRng::seed_from_u64(2026);
    let mut vars = vm
        .data()
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect::<Vec<_>>();
    vars.sort_by(|x, y| x.0.cmp(&y.0));
    for (name, v) in vars {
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
        v.set(&Tensor::from_vec(data, v.shape(), &CPU)?)?;
    }
    Ok(AdamW::new_lr(vm.all_vars(), 0.005)?)
}

fn report(label: &str, start: f32, end: f32) -> Result<()> {
    println!("{label:<16} {start:.6} -> {end:.6}");
    ensure!(
        start.is_finite() && end.is_finite() && end < start,
        "{label} failed to fit the toy data"
    );
    Ok(())
}

fn vision() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(99);
    let data: Vec<_> = (0..12)
        .flat_map(|i| {
            (0..64).map(move |p| {
                let (x, y) = (p % 8, p / 8);
                let u = match i % 3 {
                    0 => x,
                    1 => y,
                    _ => x + y,
                };
                if (u + i / 3) % 6 < 3 {
                    1f32
                } else {
                    -1.
                }
            })
        })
        .collect();
    let x = Tensor::from_vec(data, (12, 1, 8, 8), &CPU)?;
    let mask = PatchMask::rectangles(12, 4, &[(1, 1, 2, 2)])?;
    let mut ij = IJepa::new(IMAGE, NET, &CPU)?;
    let mut opt = optimizer(&ij.params)?;
    ij.update_target(0.)?;
    let start = ij.forward(&x, &mask)?.loss.to_scalar()?;
    for _ in 0..STEPS {
        opt.backward_step(&ij.forward(&x, &mask)?.loss)?;
        ij.update_target(0.99)?;
    }
    report("I-JEPA", start, ij.forward(&x, &mask)?.loss.to_scalar()?)?;

    let vm = VarMap::new();
    let le = LeJepa::new(IMAGE, 8, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    let mut opt = optimizer(&vm)?;
    let views = [x.clone(), x.affine(0.85, 0.07)?];
    let reg = SigReg {
        knots: 17,
        slices: 32,
    };
    // Fix the quadrature directions across steps only for the comparison.
    let dirs = Tensor::from_vec(gaussian(&mut rng, 8 * 32, 1.), (8, 32), &CPU)?;
    let loss = || reg.loss(&le.project(&views)?, &dirs, 0.1);
    let start = loss()?.total.to_scalar()?;
    for _ in 0..STEPS {
        opt.backward_step(&loss()?.total)?;
    }
    report("LeJEPA", start, loss()?.total.to_scalar()?)?;

    let prototypes = Tensor::from_vec(gaussian(&mut rng, 16 * 12, 1.), (16, 12), &CPU)?;
    let mut disc = DiscreteJepa::new(IMAGE, NET, 3, Codebook::new(&prototypes)?)?;
    let mut opt = optimizer(&disc.params)?;
    disc.sync_target()?;
    let weights = [1., 1., 1., 0.25];
    let start = disc.forward(&x, &mask)?.total(weights)?.to_scalar()?;
    for _ in 0..STEPS {
        let step = disc.forward(&x, &mask)?;
        opt.backward_step(&step.total(weights)?)?;
        disc.update(&step, 0.99, 0.90)?;
    }
    report(
        "Discrete-JEPA",
        start,
        disc.forward(&x, &mask)?.total(weights)?.to_scalar()?,
    )?;
    let ids = disc.tokenize(&x)?.flatten_all()?.to_vec1::<u32>()?;
    let active = ids.iter().collect::<std::collections::HashSet<_>>().len();
    println!("Prototypes actifs sur le lot {active}/16");
    ensure!(active > 1, "all tokens collapsed onto a single prototype");
    Ok(())
}

// The first object carries a signal at t=1. The hidden object receives
// the opposite value at t=1 and the original signal at t=2. At t=0 only
// object identities are present. The signal cannot be read from either anchor.
fn exchange(signals: &[f32]) -> Result<(Tensor, Tensor)> {
    let mut batch = vec![];
    for &v in signals {
        for (a, b) in [(0., 0.), (v, -v), (0., v)] {
            batch.extend([-1., a, 0., 0., 0., 0., 0., 0.]);
            batch.extend([1., b, 0., 0., 0., 0., 0., 0.]);
        }
    }
    let x = Tensor::from_vec(batch, (signals.len(), 3, 2, 8), &CPU)?;
    Ok((
        x.narrow(1, 0, 2)?.contiguous()?,
        x.narrow(1, 2, 1)?.contiguous()?,
    ))
}

fn interaction() -> Result<()> {
    let vm = VarMap::new();
    let net = TransformerConfig {
        width: 8,
        heads: 2,
        depth: 2,
        mlp: 16,
    };
    let model = CausalJepa::new(2, 1, net, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    let mut opt = optimizer(&vm)?;
    let (past, future) = exchange(&[-1., -0.8, -0.6, -0.4, -0.2, 0., 0.2, 0.4, 0.6, 0.8, 1.])?;
    let start = model.loss(&past, &future, &[1])?.total.to_scalar()?;
    for _ in 0..512 {
        opt.backward_step(&model.loss(&past, &future, &[1])?.total)?;
    }
    report(
        "Causal-JEPA",
        start,
        model.loss(&past, &future, &[1])?.total.to_scalar()?,
    )?;
    // Separate probes from both training values and the initial six development points.
    let probes = [
        -0.95f32, -0.75, -0.55, -0.35, -0.15, 0.15, 0.35, 0.55, 0.75, 0.95,
    ];
    let (history, _) = exchange(&probes)?;
    let scores = model
        .predict(&history, &[1])?
        .narrow(1, 2, 1)?
        .narrow(2, 1, 1)?
        .narrow(3, 1, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let error = scores
        .iter()
        .zip(probes)
        .map(|(y, x)| (x - y).powi(2))
        .sum::<f32>()
        / probes.len() as f32;
    let baseline = probes.iter().map(|x| x * x).sum::<f32>() / probes.len() as f32;
    println!("Objet masqué, {} signaux hors entraînement | MSE {error:.6} | prédiction zéro {baseline:.6}", probes.len());
    ensure!(error < baseline, "the model did not learn the transfer");
    Ok(())
}

fn main() -> Result<()> {
    println!("Exercices synthétiques sur CPU · perte avant et après entraînement");
    vision()?;
    interaction()
}
