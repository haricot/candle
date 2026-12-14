//! Paired CPU training and open-loop prediction on held-out PushT episodes.
mod common;
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_jepa::{
    ijepa::VisionConfig,
    lejepa::SigReg,
    lewm::{Config, LeWM, Objective},
    sadl::{effective_rank, Sadl},
    TransformerConfig,
};
use candle_nn::{Optimizer, VarBuilder, VarMap};
use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::{ListAccessor, RowAccessor},
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::path::Path;

const CPU: Device = Device::Cpu;
const SIDE: usize = 16;
const PIXELS: usize = 3 * SIDE * SIDE;
const STRIDE: usize = 3;
const CONTROL: usize = 2 * STRIDE;
const HISTORY: usize = 3;
const HORIZON: usize = 3;
const T: usize = HISTORY + HORIZON;
const SPAN: usize = (T - 1) * STRIDE + 1;
const TRAIN_EPISODES: usize = 180;
const EPISODES: usize = 206;
const BATCH: usize = 24;
const STEPS: usize = 500;
const D: usize = 16;
const REG: SigReg = SigReg {
    knots: 17,
    slices: 32,
};
const CONFIG: Config = Config {
    vision: VisionConfig {
        image_size: SIDE,
        patch_size: 4,
        channels: 3,
        transformer: TransformerConfig {
            width: 16,
            depth: 1,
            heads: 4,
            mlp: 32,
        },
    },
    predictor: TransformerConfig {
        width: D,
        depth: 2,
        heads: 4,
        mlp: 4 * D,
    },
    projector_hidden: 64,
    action_dim: CONTROL,
    history: HISTORY,
};

struct Data {
    rgb: Vec<u8>,
    actions: Vec<[f32; 2]>,
    train: Vec<usize>,
    test: Vec<usize>,
}

impl Data {
    fn load(dir: &Path) -> Result<Self> {
        let rgb = std::fs::read(dir.join("raw.rgb"))?;
        let file = SerializedFileReader::new(std::fs::File::open(dir.join("file-000.parquet"))?)?;
        let mut actions = vec![];
        let mut starts = vec![];
        for item in file.get_row_iter(None)? {
            let row = item?;
            let i = actions.len();
            // The pinned Parquet schema is checked as well as the frame alignment.
            let col = |key: &str| {
                row.get_column_iter()
                    .position(|(name, _)| name == key)
                    .context("missing PushT column")
            };
            let episode = usize::try_from(row.get_long(col("episode_index")?)?)?;
            let frame = usize::try_from(row.get_long(col("frame_index")?)?)?;
            ensure!(
                row.get_long(col("index")?)? == i as i64,
                "out-of-order video"
            );
            if frame == 0 {
                starts.push(i);
            }
            ensure!(
                starts.len() == episode + 1 && i - starts[episode] == frame,
                "discontinuous episode"
            );
            let act = row.get_list(col("action")?)?;
            let pair = [act.get_float(0)?, act.get_float(1)?];
            ensure!(
                act.len() == 2 && pair.iter().all(|v| v.is_finite()),
                "invalid control"
            );
            actions.push(pair);
        }
        ensure!(
            starts.len() == EPISODES
                && actions.len() == 25650
                && rgb.len() == PIXELS * actions.len(),
            "unexpected PushT video length"
        );
        // Fit control normalization on training episodes only.
        let n = starts[TRAIN_EPISODES];
        for axis in 0..2 {
            let mean = actions[..n].iter().map(|a| a[axis] as f64).sum::<f64>() / n as f64;
            let var = actions[..n]
                .iter()
                .map(|a| (a[axis] as f64 - mean).powi(2))
                .sum::<f64>()
                / (n - 1) as f64;
            ensure!(var > 0., "degenerate controls");
            for a in &mut actions {
                a[axis] = ((a[axis] as f64 - mean) / var.sqrt()) as f32;
            }
        }
        starts.push(actions.len());
        let mut train = vec![];
        let mut test = vec![];
        for (ep, s) in starts.windows(2).enumerate() {
            ensure!(s[1] - s[0] >= SPAN, "short episode");
            let valid = s[0]..=s[1] - SPAN;
            if ep < TRAIN_EPISODES {
                train.extend(valid);
            } else {
                test.extend(valid.step_by(SPAN));
            }
        }
        Ok(Self {
            rgb,
            actions,
            train,
            test,
        })
    }

    fn batch(&self, starts: &[usize]) -> Result<(Tensor, Tensor)> {
        let b = starts.len();
        let mut x = Vec::with_capacity(b * T * PIXELS);
        let mut u = Vec::with_capacity(b * (T - 1) * CONTROL);
        for &start in starts {
            for j in 0..T {
                let offset = (start + j * STRIDE) * PIXELS;
                let image = &self.rgb[offset..offset + PIXELS];
                for c in 0..3 {
                    x.extend(image.chunks_exact(3).map(|p| (255. - p[c] as f32) / 64.));
                }
            }
            // No control from the target frame is included.
            u.extend(
                self.actions[start..start + SPAN - 1]
                    .iter()
                    .flatten()
                    .copied(),
            );
        }
        Ok((
            Tensor::from_vec(x, (b, T, 3, SIDE, SIDE), &CPU)?,
            Tensor::from_vec(u, (b, T - 1, CONTROL), &CPU)?,
        ))
    }
}

#[derive(Default)]
struct Metrics {
    rank: f64,
    ratio: [f64; 2],
    shuffled: [f64; 2],
    choice: f64,
    active: usize,
}

// If several plans tie for best, share credit instead of favoring plan zero.
fn goal_score(costs: &[Vec<f32>]) -> f64 {
    let n = costs[0].len();
    (0..n)
        .map(|i| {
            let best = costs.iter().map(|c| c[i]).fold(f32::INFINITY, f32::min);
            if costs[0][i] > best {
                0.
            } else {
                1. / costs.iter().filter(|c| c[i] == best).count() as f64
            }
        })
        .sum::<f64>()
        * 100.
        / n as f64
}

fn evaluate(model: &LeWM, data: &Data, active: usize) -> Result<Metrics> {
    let (x, u) = data.batch(&data.test)?;
    let (h, z) = model.encode(&x.narrow(1, 0, HISTORY)?)?;
    let obs = z.detach();
    let mut plans = vec![model.rollout(&obs, &u)?.detach()];
    // Same observed history, same goal. Rotate only the future controls.
    let future = u.narrow(1, HISTORY - 1, HORIZON)?;
    let b = future.dim(0)?;
    for shift in [b / 4, b / 2, 3 * b / 4] {
        let perm = Tensor::cat(
            &[
                future.narrow(0, shift, b - shift)?,
                future.narrow(0, 0, shift)?,
            ],
            0,
        )?;
        let wrong = Tensor::cat(&[u.narrow(1, 0, HISTORY - 1)?, perm], 1)?;
        plans.push(model.rollout(&obs, &wrong)?.detach());
    }
    // Encode the targets independently, only after all four predictions.
    let (_, target) = model.encode(&x.narrow(1, HISTORY, HORIZON)?)?;
    let copy = obs.narrow(1, HISTORY - 1, 1)?;
    let mut m = Metrics {
        rank: effective_rank(&h)?,
        active,
        ..Metrics::default()
    };
    for (i, t) in [0, HORIZON - 1].into_iter().enumerate() {
        let y = target.narrow(1, t, 1)?.detach();
        let denom = (&copy - &y)?.sqr()?.mean_all()?.to_scalar::<f32>()? as f64;
        ensure!(
            denom.is_finite() && denom > 1e-10,
            "degenerate persistence error"
        );
        let costs = plans
            .iter()
            .map(|p| {
                (p.narrow(1, t, 1)? - &y)?
                    .sqr()?
                    .mean(2)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        ensure!(
            costs.iter().flatten().all(|v| v.is_finite()),
            "non-finite prediction"
        );
        let scale = b as f64 * denom;
        m.ratio[i] = costs[0].iter().map(|&v| f64::from(v)).sum::<f64>() / scale;
        m.shuffled[i] = costs[1..]
            .iter()
            .flatten()
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / (scale * (costs.len() - 1) as f64);
        if t == HORIZON - 1 {
            m.choice = goal_score(&costs);
        }
    }
    Ok(m)
}

fn run(data: &Data, seed: u64, with_sadl: bool) -> Result<Metrics> {
    let vm = VarMap::new();
    let model = LeWM::new(CONFIG, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    let mut opt = common::optimizer(&vm, seed)?;
    let mut rng = StdRng::seed_from_u64(seed ^ 0x1e77);
    let objective = Objective {
        sigreg: REG,
        sadl: with_sadl.then(Sadl::default),
        ..Objective::default()
    };
    let mut active = 0;
    let warmup = STEPS / 100;
    for step in 0..STEPS {
        let progress = step.saturating_sub(warmup) as f64 / (STEPS - warmup) as f64;
        let scale = if step < warmup {
            (step + 1) as f64 / warmup as f64
        } else {
            0.5 * (1. + (std::f64::consts::PI * progress).cos())
        };
        opt.set_learning_rate(0.002 * scale);
        let starts: Vec<_> = (0..BATCH)
            .map(|_| data.train[rng.random_range(0..data.train.len())])
            .collect();
        let (x, u) = data.batch(&starts)?;
        let dirs = Tensor::from_vec(
            common::gaussian(&mut rng, D * REG.slices, 1.),
            (D, REG.slices),
            &CPU,
        )?;
        let loss = model.loss(&x, &u, objective, &dirs)?;
        active += usize::from(loss.supply.is_some_and(|s| s.demand > s.capacity()));
        ensure!(
            loss.total.to_scalar::<f32>()?.is_finite(),
            "non-finite loss at seed {seed}"
        );
        opt.backward_step(&loss.total)?;
    }
    evaluate(&model, data, active)
}

fn report(label: &str, name: &str, rows: &[Metrics]) {
    let avg = |f: fn(&Metrics) -> f64| rows.iter().map(f).sum::<f64>() / rows.len() as f64;
    let active = rows.iter().map(|m| m.active).sum::<usize>();
    println!("{label:>7} | {name:12} | {:5.3}  {:6.3} | {:5.3}  {:6.3} | {:5.1} % | {:5.2} | {active}/{}",
        avg(|m|m.ratio[0]),avg(|m|m.shuffled[0]),avg(|m|m.ratio[1]),avg(|m|m.shuffled[1]),
        avg(|m|m.choice),avg(|m|m.rank),rows.len()*STEPS);
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .context("expected PushT directory")?;
    let data = Data::load(Path::new(&dir))?;
    println!("PushT · {TRAIN_EPISODES} épisodes d'entraînement · {} épisodes de test · {} séquences distinctes", EPISODES-TRAIN_EPISODES, data.test.len());
    println!("Erreur relative à la copie du dernier état (1,00). Plus bas = mieux.");
    println!("Témoin = actions permutées. Choix = séquence retrouvée parmi quatre à 0,9 s (hasard 25 %).");
    println!(
        " Graine | Modèle       | 0,3 s  témoin | 0,9 s  témoin |  Choix  | Rang H | SADL actif"
    );
    let mut results = [vec![], vec![]];
    let names = ["LeWM", "LeWM + SADL"];
    for seed in 3072..=3074 {
        for (i, rows) in results.iter_mut().enumerate() {
            let m = run(&data, seed, i == 1)?;
            report(&seed.to_string(), names[i], std::slice::from_ref(&m));
            rows.push(m);
        }
    }
    for (name, rows) in names.iter().zip(&results) {
        report("Moyenne", name, rows);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranking_shares_ties_and_counts_misses() {
        let c = vec![
            vec![0., 2., 1.],
            vec![1., 1., 1.],
            vec![1., 2., 2.],
            vec![2., 2., 3.],
        ];
        assert_eq!(goal_score(&c), 50.);
        assert_eq!(goal_score(&vec![vec![1.; 5]; 4]), 25.);
    }

    #[test]
    fn each_transition_ends_before_its_target_frame() -> Result<()> {
        let data = Data {
            rgb: (0..=SPAN).flat_map(|i| vec![i as u8; PIXELS]).collect(),
            actions: (0..=SPAN).map(|i| [i as f32, -(i as f32)]).collect(),
            train: vec![],
            test: vec![],
        };
        let (x, u) = data.batch(&[1])?;
        assert_eq!(x.dims(), [1, T, 3, SIDE, SIDE]);
        let control = u.get(0)?.to_vec2::<f32>()?;
        for (j, a) in control.iter().enumerate() {
            let target = 1 + (j + 1) * STRIDE;
            assert_eq!(a[CONTROL - 2], (target - 1) as f32);
            assert_eq!(
                x.get(0)?
                    .get(j + 1)?
                    .flatten_all()?
                    .get(0)?
                    .to_scalar::<f32>()?,
                (255. - target as f32) / 64.
            );
        }
        Ok(())
    }
}
