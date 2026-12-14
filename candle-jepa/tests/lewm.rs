#![cfg(feature = "sadl")]
use candle_core::{DType, Device, Result, Tensor, Var};
use candle_jepa::{
    ijepa::VisionConfig,
    lejepa::SigReg,
    lewm::{Config, LeWM, Objective},
    sadl::Sadl,
    TransformerConfig,
};
use candle_nn::{VarBuilder, VarMap};
const CPU: Device = Device::Cpu;
const NET: TransformerConfig = TransformerConfig {
    width: 4,
    depth: 1,
    heads: 2,
    mlp: 16,
};
const CFG: Config = Config {
    vision: VisionConfig {
        image_size: 4,
        patch_size: 2,
        channels: 1,
        transformer: NET,
    },
    predictor: NET,
    projector_hidden: 8,
    action_dim: 2,
    history: 3,
};
const REG: SigReg = SigReg {
    knots: 17,
    slices: 4,
};

fn model(cfg: Config) -> Result<(VarMap, LeWM)> {
    let vm = VarMap::new();
    let m = LeWM::new(cfg, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    // Reproduce PyTorch arrays in row-major order. Split the concatenated
    // reference QKV weights at rows d and 2d. BN buffers keep their defaults.
    for (name, v) in vm.data().lock().unwrap().iter() {
        if name.ends_with("running_mean") || name.ends_with("running_var") {
            continue;
        }
        let offset = if name.ends_with("key.weight") {
            16
        } else if name.ends_with("value.weight") {
            32
        } else {
            0
        };
        let values = if name.ends_with("bias") {
            vec![0f32; v.elem_count()]
        } else if name.ends_with("weight") && v.rank() == 1 {
            vec![1f32; v.elem_count()]
        } else {
            (0..v.elem_count())
                .map(|i| (0.4 * (0.61 * (i + offset + 1) as f64).sin()) as f32)
                .collect()
        };
        v.set(&Tensor::from_vec(values, v.shape(), &CPU)?)?;
    }
    Ok((vm, m))
}

fn inputs() -> Result<(Var, Var)> {
    let z = (0..20)
        .map(|i| (0.6 * (0.23 * (i + 3) as f64).cos()) as f32)
        .collect::<Vec<_>>();
    let a = (0..10)
        .map(|i| (0.7 * (0.47 * (i + 1) as f64).sin()) as f32)
        .collect::<Vec<_>>();
    Ok((
        Var::from_slice(&z, (1, 5, 4), &CPU)?,
        Var::from_slice(&a, (1, 5, 2), &CPU)?,
    ))
}

fn close(x: &Tensor, expected: &[f64], tol: f64) -> Result<()> {
    let values = x.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(values.len(), expected.len());
    for (i, (a, b)) in values.iter().zip(expected).enumerate() {
        assert!(
            (*a as f64 - b).abs() < tol,
            "element {i}: got {a}, expected {b}"
        );
    }
    Ok(())
}

fn distance(x: &Tensor, y: &Tensor) -> Result<f32> {
    (x - y)?.abs()?.max_all()?.to_scalar()
}

#[test]
fn shared_predictor_matches_pytorch_values_and_gradients() -> Result<()> {
    // zju3dv/SADL 45dc31a0, module.Embedder + shared_model.SharedCore
    // and SharedPredictor + module.MLP with BatchNorm in eval mode.
    // 3 windows of length 3, 5 aligned outputs. Backpropagate sum(y ** 2).
    let (_, m) = model(CFG)?;
    let (z, a) = inputs()?;
    let y = m.predict(&z, &a)?;
    close(
        &y,
        &[
            0.00056809,
            -0.004701891,
            -0.002136895,
            0.003988907,
            -0.001729075,
            -0.004916615,
            8.8621e-05,
            0.004946184,
            0.001827132,
            0.008619198,
            0.001048695,
            -0.008269296,
            0.001853362,
            0.00889099,
            0.001113165,
            -0.008519581,
            0.002080504,
            0.008809585,
            0.000858855,
            -0.008523025,
        ],
        2e-7,
    )?;
    let g = y.sqr()?.sum_all()?.backward()?;
    close(
        g.get(&z).unwrap(),
        &[
            -5.6224e-05,
            0.000108747,
            9.005e-06,
            -6.1528e-05,
            5.67e-06,
            4.6582e-05,
            -3.0236e-05,
            -2.2016e-05,
            -2.5012e-05,
            7.2076e-05,
            -0.000199258,
            0.000152194,
            2.621e-06,
            2.2342e-05,
            -9.7021e-05,
            7.2058e-05,
            1.8842e-05,
            -3.039e-06,
            -8.2396e-05,
            6.6593e-05,
        ],
        2e-8,
    )?;
    close(
        g.get(&a).unwrap(),
        &[
            1.82e-06, 2.111e-06, 5.3e-07, 6.31e-07, 3.932e-06, 4.766e-06, -6.19e-07, -7.15e-07,
            -4.57e-07, -5.33e-07,
        ],
        2e-9,
    )
}

#[test]
fn paired_causal_mask_blocks_future_states_and_actions() -> Result<()> {
    let (_, m) = model(CFG)?;
    let (z, a) = inputs()?;
    let alter = |x: &Tensor| {
        Tensor::cat(
            &[x.narrow(1, 0, 2)?, x.narrow(1, 2, 3)?.affine(-1., 0.5)?],
            1,
        )
    };
    let y = m.predict(&z, &a)?;
    for v in [m.predict(&z, &alter(&a)?)?, m.predict(&alter(&z)?, &a)?] {
        assert!(distance(&v.narrow(1, 0, 2)?, &y.narrow(1, 0, 2)?)? < 1e-7);
        assert!(distance(&v.narrow(1, 2, 1)?, &y.narrow(1, 2, 1)?)? > 1e-6);
    }
    let grad = y.narrow(1, 0, 1)?.sqr()?.sum_all()?.backward()?;
    let g = grad.get(&a).unwrap();
    assert!(g.narrow(1, 0, 1)?.abs()?.max_all()?.to_scalar::<f32>()? > 0.);
    assert_eq!(g.narrow(1, 1, 4)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
    Ok(())
}

#[test]
fn rollout_uses_only_observations_then_its_own_outputs() -> Result<()> {
    let (z, a) = inputs()?;
    for history in [1, 3] {
        let (_, m) = model(Config { history, ..CFG })?;
        for k in [1, 2, 4] {
            let mut observed = z.narrow(1, 0, k)?;
            let forecast = m.rollout(&observed, &a)?;
            assert_eq!(forecast.dims(), [1, 6 - k, 4]);
            for i in k - 1..5 {
                let one = m
                    .predict(&observed, &a.narrow(1, 0, i + 1)?)?
                    .narrow(1, i, 1)?;
                assert!(distance(&one, &forecast.narrow(1, i + 1 - k, 1)?)? < 1e-6);
                observed = Tensor::cat(&[observed, one], 1)?;
            }
        }
    }
    Ok(())
}

fn videos() -> Result<(Tensor, Tensor, Tensor)> {
    let x = Tensor::arange(0f32, 384., &CPU)?
        .sin()?
        .reshape((4, 6, 1, 4, 4))?;
    let a = Tensor::arange(0f32, 40., &CPU)?.cos()?.reshape((4, 5, 2))?;
    Ok((x, a, Tensor::eye(4, DType::F32, &CPU)?))
}

#[test]
fn training_matches_objective_and_updates_all_branches() -> Result<()> {
    let (vm, m) = model(CFG)?;
    let (x, a, dirs) = videos()?;
    let obj = Objective {
        sigreg: REG,
        ..Objective::default()
    };
    let loss = m.loss(&x, &a, obj, &dirs)?;
    let scalar = |x: &Tensor| x.to_scalar::<f32>();
    let expected = scalar(&loss.prediction)?
        + 0.015 * scalar(&loss.regularization)?
        + 0.01 * scalar(&loss.supply.as_ref().unwrap().penalty)?;
    assert!((scalar(&loss.total)? - expected).abs() < 1e-6);
    let g = loss.total.backward()?;
    for key in [
        "vision.semantic",
        "projector.up.weight",
        "dynamics.action.up.weight",
        "dynamics.core.encoder.layer.0.attention.attention.query.weight",
        "dynamics.pred_proj.down.weight",
    ] {
        let lock = vm.data().lock().unwrap();
        let grad = g
            .get(&lock[key])
            .unwrap()
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(grad.is_finite() && grad > 0., "invalid gradient for {key}");
    }
    let base = m.loss(&x, &a, Objective { sadl: None, ..obj }, &dirs)?;
    let off = m.loss(
        &x,
        &a,
        Objective {
            sadl: Some(Sadl { weight: 0. }),
            ..obj
        },
        &dirs,
    )?;
    assert!(base.supply.is_none());
    assert_eq!(scalar(&base.total)?, scalar(&off.total)?);
    let (_, z) = m.encode(&x)?;
    let (_, z0) = m.encode(&x.narrow(0, 0, 1)?.narrow(1, 0, 1)?)?;
    assert!(distance(&z0, &z.narrow(0, 0, 1)?.narrow(1, 0, 1)?)? < 1e-5);
    Ok(())
}

#[test]
fn rejects_empty_or_misaligned_sequences() -> Result<()> {
    assert!(model(Config { history: 0, ..CFG }).is_err());
    let (_, m) = model(CFG)?;
    let (z, a) = inputs()?;
    assert!(m.predict(&z, &a.narrow(1, 0, 4)?).is_err());
    assert!(m.rollout(&z, &a.narrow(1, 0, 4)?).is_err());
    assert!(m.predict(&z, &a.affine(f64::NAN, 0.)?).is_err());
    let (x, u, dirs) = videos()?;
    let obj = Objective {
        sigreg: REG,
        ..Objective::default()
    };
    assert!(m.loss(&x, &u.narrow(1, 0, 4)?, obj, &dirs).is_err());
    assert!(m
        .loss(
            &x,
            &u,
            Objective {
                sigreg_weight: -1.,
                ..obj
            },
            &dirs
        )
        .is_err());
    Ok(())
}
