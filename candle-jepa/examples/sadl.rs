//! Paired CPU experiment on MNIST. Labels are only used by the frozen 1-NN probe.
mod common;
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_jepa::{
    ijepa::VisionConfig,
    lejepa::{LeJepa, SigReg},
    sadl::{effective_rank, Sadl},
    TransformerConfig,
};
use candle_nn::{Optimizer, VarBuilder, VarMap};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::io::Read;
use std::path::Path;

const CPU: Device = Device::Cpu;
const SIDE: usize = 28;
const PIXELS: usize = SIDE * SIDE;
const BATCH: usize = 32;
const STEPS: usize = 64;
const TEST: usize = 1000;
const SEEDS: usize = 10;
const PROJECTION: usize = 8;
const LAMBDA: f64 = 0.1;
const REG: SigReg = SigReg {
    knots: 17,
    slices: 32,
};
const IMAGE: VisionConfig = VisionConfig {
    image_size: SIDE,
    patch_size: 7,
    channels: 1,
    transformer: TransformerConfig {
        width: 16,
        depth: 1,
        heads: 4,
        mlp: 32,
    },
};

struct Split {
    images: Vec<f32>,
    labels: Vec<u8>,
}

impl Split {
    fn load(dir: &Path, prefix: &str, count: usize) -> Result<Self> {
        let read = |file: &str, magic: u32, width: usize| -> Result<Vec<u8>> {
            let path = dir.join(format!("{prefix}-{file}"));
            let mut src = std::fs::File::open(&path).with_context(|| path.display().to_string())?;
            let mut word = || -> Result<u32> {
                let mut bytes = [0u8; 4];
                src.read_exact(&mut bytes)?;
                Ok(u32::from_be_bytes(bytes))
            };
            ensure!(
                word()? == magic && word()? as usize >= count,
                "invalid MNIST header"
            );
            if width == PIXELS {
                ensure!(word()? == 28 && word()? == 28, "expected 28x28 digits");
            }
            let mut bytes = vec![0; count * width];
            src.read_exact(&mut bytes)?;
            Ok(bytes)
        };
        let images = read("images-idx3-ubyte", 2051, PIXELS)?
            .into_iter()
            .map(|p| p as f32 / 255.)
            .collect();
        let labels = read("labels-idx1-ubyte", 2049, 1)?;
        ensure!(labels.iter().all(|l| *l < 10), "invalid digit");
        Ok(Self { images, labels })
    }
}

// One original view and one randomly translated by at most two pixels per axis.
fn translated(batch: &[f32], rng: &mut StdRng) -> Result<Tensor> {
    let mut out = vec![0f32; batch.len()];
    for (x, y) in batch.chunks_exact(PIXELS).zip(out.chunks_exact_mut(PIXELS)) {
        let dx = rng.random_range(-2i32..=2);
        let dy = rng.random_range(-2i32..=2);
        for (i, p) in x.iter().enumerate() {
            let (r, c) = ((i / SIDE) as i32 + dy, (i % SIDE) as i32 + dx);
            if (0..28).contains(&r) && (0..28).contains(&c) {
                y[r as usize * SIDE + c as usize] = *p;
            }
        }
    }
    Ok(Tensor::from_vec(out, (BATCH, 1, SIDE, SIDE), &CPU)?)
}

fn encode(model: &LeJepa, images: &[f32]) -> Result<(Tensor, Tensor)> {
    let (mut h, mut z) = (vec![], vec![]);
    for batch in images.chunks(64 * PIXELS) {
        let x = Tensor::from_slice(batch, (batch.len() / PIXELS, 1, SIDE, SIDE), &CPU)?;
        let (before, after) = model.encode_view(&x)?;
        h.push(before.detach());
        z.push(after.detach());
    }
    Ok((Tensor::cat(&h, 0)?, Tensor::cat(&z, 0)?))
}

fn nearest(train: &Tensor, test: &Tensor, labels: &[u8], expected: &[u8]) -> Result<f64> {
    // The test vector norm is common to all candidates.
    let costs = (test.matmul(&train.t()?)? * -2.)?.broadcast_add(&train.sqr()?.sum(1)?)?;
    let ids = costs.argmin(1)?.to_vec1::<u32>()?;
    let hits = ids
        .iter()
        .zip(expected)
        .filter(|(i, y)| labels[**i as usize] == **y)
        .count();
    Ok(100. * hits as f64 / expected.len() as f64)
}

struct Metrics {
    h: f64,
    z: f64,
    accuracy: f64,
    active: usize,
}

fn run(seed: u64, use_sadl: bool, train: &Split, test: &Split) -> Result<Metrics> {
    let vm = VarMap::new();
    let model = LeJepa::new(
        IMAGE,
        PROJECTION,
        VarBuilder::from_varmap(&vm, DType::F32, &CPU),
    )?;
    let mut opt = common::optimizer(&vm, seed)?;
    // Reset both streams for each member of the pair.
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5ad1);
    let mut active = 0;
    for batch in train.images.chunks_exact(BATCH * PIXELS) {
        let views = [
            Tensor::from_slice(batch, (BATCH, 1, SIDE, SIDE), &CPU)?,
            translated(batch, &mut rng)?,
        ];
        let dirs = Tensor::from_vec(
            common::gaussian(&mut rng, PROJECTION * REG.slices, 1.),
            (PROJECTION, REG.slices),
            &CPU,
        )?;
        let (h, z) = model.representations(&views)?;
        let loss = if use_sadl {
            let step = Sadl::default().loss(&h, &z, REG, &dirs, LAMBDA)?;
            active += usize::from(step.supply.demand > step.supply.capacity());
            step.total
        } else {
            REG.loss(&z, &dirs, LAMBDA)?.total
        };
        ensure!(
            loss.to_scalar::<f32>()?.is_finite(),
            "non-finite loss at seed {seed}"
        );
        opt.backward_step(&loss)?;
    }
    let (train_h, _) = encode(&model, &train.images)?;
    let (h, z) = encode(&model, &test.images)?;
    Ok(Metrics {
        h: effective_rank(&h.unsqueeze(0)?)?,
        z: effective_rank(&z.unsqueeze(0)?)?,
        accuracy: nearest(&train_h, &h, &train.labels, &test.labels)?,
        active,
    })
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .context("expected MNIST directory")?;
    let train = Split::load(Path::new(&dir), "train", BATCH * STEPS)?;
    let test = Split::load(Path::new(&dir), "t10k", TEST)?;
    println!(
        "MNIST · {} images sans étiquettes à l'entraînement · {TEST} en test · {STEPS} étapes",
        BATCH * STEPS
    );
    println!("Chaque paire compare LeJEPA seul puis LeJEPA + SADL (poids 0,01).");
    println!("Graine  |  Rang H /16  |  Rang Z /8   |  1-NN sur H (%)  | SADL actif");
    let mut pairs = Vec::new();
    for seed in 0..SEEDS as u64 {
        let a = run(seed, false, &train, &test)?;
        let b = run(seed, true, &train, &test)?;
        println!(
            "{seed:7} | {:5.2}  {:5.2} | {:5.2}  {:5.2} | {:6.2}   {:6.2}   | {:2}/{STEPS}",
            a.h, b.h, a.z, b.z, a.accuracy, b.accuracy, b.active
        );
        pairs.push((a, b));
    }
    let mean = |f: fn(&Metrics) -> f64| {
        let a = pairs.iter().map(|(x, _)| f(x)).sum::<f64>() / SEEDS as f64;
        let b = pairs.iter().map(|(_, x)| f(x)).sum::<f64>() / SEEDS as f64;
        (a, b)
    };
    let (h0, h1) = mean(|x| x.h);
    let (z0, z1) = mean(|x| x.z);
    let (p0, p1) = mean(|x| x.accuracy);
    let count = pairs.iter().map(|(_, b)| b.active).sum::<usize>();
    println!(
        "Moyenne | {h0:5.2}  {h1:5.2} | {z0:5.2}  {z1:5.2} | {p0:6.2}   {p1:6.2}   | {count}/{}",
        SEEDS * STEPS
    );
    let wins = pairs
        .iter()
        .filter(|(a, b)| b.accuracy > a.accuracy)
        .count();
    let higher_rank = pairs.iter().filter(|(a, b)| b.h > a.h).count();
    println!("Rang effectif de H plus élevé avec SADL sur {higher_rank}/{SEEDS} graines");
    println!(
        "Écart 1-NN {:+.2} points · amélioration sur {wins}/{SEEDS} graines",
        p1 - p0
    );
    Ok(())
}
