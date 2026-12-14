#![cfg(feature = "sadl")]
// Reference: zju3dv/SADL 45dc31a0, SIGReg(knots=17) with fixed projections,
// CanonicalCapacityMatching(mode="reference_excitation_free_energy", demand_alpha=0.5).
// Inputs here are view-major. The reference receives H.transpose(0,1) and Z.
// All values and gradients below were evaluated with the authors' PyTorch code.
use candle_core::{DType, Device, Result, Tensor, Var};
use candle_jepa::{
    ijepa::VisionConfig,
    lejepa::{LeJepa, SigReg},
    sadl::{effective_rank, supply, Loss, Sadl},
    TransformerConfig,
};
use candle_nn::{VarBuilder, VarMap};
const CPU: Device = Device::Cpu;
const H1: [f32; 24] = [
    8., 2., 1., 10., 2., 1., 10., 4., 0., 8., 4., 0., 7., 2., 0., 11., 1., 1., 11., 4., 1., 7., 5.,
    0.,
];
const Z1: [f32; 16] = [
    -1., -1., 1., -1., 1., 1., -1., 1., -1.2, -0.5, 0.9, -1.3, 1.1, 0.4, -0.8, 1.2,
];
const H2: [f32; 16] = [
    -1., -1., 1., -1., 1., 1., -1., 1., 1., 1., -0.7, 0.3, -1., -1., 1., -1.,
];
const Z2: [f32; 24] = [
    -1., -1., -1., 1., -1., 1., 1., 1., -1., -1., 1., 1., -1.2, -0.5, -1., 0.9, -1.3, 1., 1.1, 0.4,
    -1., -0.8, 1.2, 1.,
];
const D1: [f32; 8] = [1., 0., 1., -1., 0., 2., 1., 1.];
const D2: [f32; 12] = [1., 0., 0., -1., 0., 2., 0., 1., 0., 0., 1., 1.];
const REG: SigReg = SigReg {
    knots: 17,
    slices: 4,
};

fn fixture(h: &[f32], z: &[f32], dirs: &[f32]) -> Result<(Var, Var, Loss)> {
    let h = Var::from_slice(h, (2, 4, h.len() / 8), &CPU)?;
    let z = Var::from_slice(z, (2, 4, z.len() / 8), &CPU)?;
    let dirs = Tensor::from_slice(dirs, (z.dim(2)?, 4), &CPU)?;
    let loss = Sadl::default().loss(&h, &z, REG, &dirs, 0.015)?;
    Ok((h, z, loss))
}

fn close(got: f64, expected: f64, tol: f64) {
    assert!(
        (got - expected).abs() <= tol,
        "got {got}, expected {expected} ± {tol}"
    );
}

fn values(loss: &Loss, expected: [f64; 7]) -> Result<()> {
    let s = &loss.supply;
    let actual = [
        loss.base.regularization.to_scalar::<f32>()? as f64,
        s.q_reg,
        s.q_exc,
        s.demand,
        s.k_exc,
        s.k_tr,
        s.penalty.to_scalar::<f32>()? as f64,
    ];
    for (a, e) in actual.into_iter().zip(expected) {
        close(a, e, 2e-5);
    }
    Ok(())
}

fn gradient(g: &Tensor, expected: &[f64]) -> Result<()> {
    let g = g.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(g.len(), expected.len());
    for (a, e) in g.iter().zip(expected) {
        close(*a as f64, *e, 3e-5);
    }
    Ok(())
}

#[test]
fn pytorch_excitation_and_projector_gradient() -> Result<()> {
    let (h, z, loss) = fixture(&H1, &Z1, &D1)?;
    values(
        &loss,
        [
            0.19465515, 0.87896013, 0.9961952, 0.93574351, 0.14280786, 0.98001885, 3.53378153,
        ],
    )?;
    assert!(loss.supply.k_exc < loss.supply.k_tr);
    let g = loss.supply.penalty.backward()?;
    assert!(g.get(&z).is_none());
    gradient(
        g.get(&h).unwrap(),
        &[
            0.24806176,
            0.20501985,
            -0.12464754,
            -0.05901939,
            0.17719765,
            -0.08449375,
            -0.10691846,
            -0.15797208,
            0.13248883,
            0.20016266,
            -0.13014989,
            0.09233504,
            0.38152543,
            0.23540162,
            0.10519948,
            -0.19864886,
            0.33910677,
            -0.04794619,
            -0.24038213,
            -0.18835385,
            -0.09735818,
            0.33979213,
            -0.292059,
            0.05578748,
        ],
    )?;
    let total = loss.total.backward()?;
    gradient(
        total.get(&z).unwrap(),
        &[
            0.01081146,
            -0.03228229,
            0.00765729,
            0.01696771,
            -0.00465521,
            0.03843854,
            -0.01381354,
            -0.01081146,
            -0.01387544,
            0.03104291,
            -0.00418553,
            -0.01920887,
            0.00762329,
            -0.0375109,
            0.01042742,
            0.01296363,
        ],
    )?;
    close(effective_rank(&h)?, 2.08332610, 1e-5);
    close(effective_rank(&z)?, 1.97928882, 1e-5);
    Ok(())
}

#[test]
fn pytorch_transmission_includes_derivative_of_relative_ridge() -> Result<()> {
    let (h, z, loss) = fixture(&H2, &Z2, &D2)?;
    values(
        &loss,
        [
            0.44945014, 0.72052431, 0.99737310, 0.84772140, 0.99564475, 0.15002395, 2.99896383,
        ],
    )?;
    assert!(loss.supply.k_tr < loss.supply.k_exc);
    let g = loss.supply.penalty.backward()?;
    assert!(g.get(&z).is_none());
    let gh = g.get(&h).unwrap();
    gradient(
        gh,
        &[
            2.27961254,
            -1.32547224,
            0.16975424,
            2.64482999,
            -1.31077099,
            -0.191085,
            -1.28848028,
            -1.07221675,
            2.41402125,
            -0.98010844,
            0.28487575,
            3.45060682,
            -1.23379207,
            -0.53526622,
            -1.31522048,
            -1.99128771,
        ],
    )?;
    close(
        (h.as_tensor() * gh)?.sum_all()?.to_scalar::<f32>()? as f64,
        0.,
        1e-5,
    );
    Ok(())
}

#[test]
fn finite_differences_in_both_bottlenecks() -> Result<()> {
    for (hh, zz) in [(&H1[..], &Z1[..]), (&H2[..], &Z2[..])] {
        let v: Vec<_> = hh.iter().map(|&f| f as f64).collect();
        let h = Var::from_slice(&v, (2, 4, hh.len() / 8), &CPU)?;
        let z = Tensor::from_slice(zz, (2, 4, zz.len() / 8), &CPU)?.to_dtype(DType::F64)?;
        let d = Tensor::new(0.1f64, &CPU)?;
        let d0 = Tensor::new(1f64, &CPU)?;
        let g = supply(&h, &z, &d, &d0)?.penalty.backward()?;
        let grads = g.get(&h).unwrap().flatten_all()?.to_vec1::<f64>()?;
        let loss = |x: Vec<f64>| {
            supply(&Tensor::from_vec(x, h.shape(), &CPU)?, &z, &d, &d0)?
                .penalty
                .to_scalar::<f64>()
        };
        for (i, &grad) in grads.iter().enumerate() {
            let (mut a, mut b) = (v.clone(), v.clone());
            a[i] += 1e-5;
            b[i] -= 1e-5;
            close(grad, (loss(a)? - loss(b)?) / 2e-5, 1e-6);
        }
    }
    Ok(())
}

#[test]
fn inactive_and_constant_inputs_are_finite() -> Result<()> {
    let healthy = fixture(&Z1, &Z1, &D1)?;
    assert!(healthy.2.supply.capacity() > healthy.2.supply.demand);
    let collapsed = fixture(&[0.; 16], &[0.; 16], &D1)?;
    assert_eq!(collapsed.2.supply.demand, 0.);
    for (h, _, loss) in [healthy, collapsed] {
        assert_eq!(loss.supply.penalty.to_scalar::<f32>()?, 0.);
        let g = loss.supply.penalty.backward()?;
        assert_eq!(g.get(&h).unwrap().abs()?.max_all()?.to_scalar::<f32>()?, 0.);
    }
    let (_, _, loss) = fixture(&[1.; 16], &Z1, &D1)?;
    assert!(loss.supply.penalty.to_scalar::<f32>()?.is_finite());
    assert_eq!(
        effective_rank(&Tensor::ones((2, 2, 8), DType::F32, &CPU)?)?,
        0.
    );
    Ok(())
}

#[test]
fn rank_and_validation() -> Result<()> {
    let x = Tensor::from_slice(&Z1[..8], (1, 4, 2), &CPU)?;
    close(effective_rank(&x)?, 2., 1e-12);
    for scale in [1e-200, 1e200] {
        close(
            effective_rank(&(x.to_dtype(DType::F64)? * scale)?)?,
            2.,
            1e-12,
        );
    }
    close(effective_rank(&x.narrow(2, 0, 1)?)?, 1., 1e-12);
    let z = Tensor::cat(&[&x, &x, &x], 2)?;
    close(effective_rank(&z)?, 2., 1e-10);
    let d = Tensor::new(1f32, &CPU)?;
    assert!(supply(&z, &x.transpose(0, 1)?, &d, &d).is_err());
    assert!(supply(&z, &x, &d, &d.zeros_like()?).is_err());
    assert!(supply(&z, &x, &Tensor::new(f32::NAN, &CPU)?, &d).is_err());
    assert!(effective_rank(&Tensor::new(&[[[f64::NAN], [1.]]], &CPU)?).is_err());
    Ok(())
}

#[test]
fn lejepa_zero_weight_and_end_to_end_backward() -> Result<()> {
    let vm = VarMap::new();
    let cfg = VisionConfig {
        image_size: 8,
        patch_size: 2,
        channels: 1,
        transformer: TransformerConfig {
            width: 8,
            heads: 2,
            depth: 1,
            mlp: 16,
        },
    };
    let le = LeJepa::new(cfg, 2, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    let x = Tensor::arange(0f32, 256., &CPU)?
        .sin()?
        .reshape((4, 1, 8, 8))?;
    let views = [x.clone(), x.affine(0.9, 0.2)?];
    let dirs = Tensor::from_slice(&D1, (2, 4), &CPU)?;
    let (h, z) = le.representations(&views)?;
    assert_eq!(h.dims(), [2, 4, 8]);
    let original = REG.loss(&le.project(&views)?, &dirs, 0.1)?;
    let off = Sadl { weight: 0. }.loss(&h, &z, REG, &dirs, 0.1)?;
    assert_eq!(
        off.total.to_scalar::<f32>()?,
        original.total.to_scalar::<f32>()?
    );
    let g0 = original.total.backward()?;
    let g1 = off.total.backward()?;
    let step = le.forward_sadl(&views, REG, 0.1, Sadl::default())?;
    let g = step.total.backward()?;
    for (name, var) in vm.data().lock().unwrap().iter() {
        let diff = (g0.get(var).unwrap() - g1.get(var).unwrap())?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-6, "gradient changed at {name}");
        let grad = g.get(var).unwrap().sqr()?.sum_all()?.to_scalar::<f32>()?;
        assert!(grad.is_finite(), "non-finite gradient at {name}");
    }
    assert!(Sadl { weight: -1. }.loss(&h, &z, REG, &dirs, 0.1).is_err());
    Ok(())
}
