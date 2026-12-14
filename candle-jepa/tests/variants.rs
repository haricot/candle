use candle_core::{DType, Device, Result, Tensor, Var};
use candle_jepa::{
    causal::CausalJepa,
    discrete::{Codebook, DiscreteJepa},
    ijepa::{IJepa, VisionConfig, VisionEncoder},
    lejepa::{LeJepa, SigReg},
    PatchMask, TransformerConfig,
};
use candle_nn::{Optimizer, VarBuilder, VarMap, SGD};

const CPU: Device = Device::Cpu;
const NET: TransformerConfig = TransformerConfig {
    width: 8,
    heads: 2,
    depth: 1,
    mlp: 16,
};
const IMAGE: VisionConfig = VisionConfig {
    image_size: 8,
    patch_size: 2,
    channels: 1,
    transformer: NET,
};

fn floats(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.411).sin()).collect()
}
fn input() -> Result<Tensor> {
    Tensor::from_vec(floats(128), (2, 1, 8, 8), &CPU)
}
fn maximum(x: &Tensor) -> Result<f32> {
    x.abs()?.max_all()?.to_scalar()
}
fn check_gradients(loss: &Tensor, vm: &VarMap, prefixes: &[&str]) -> Result<()> {
    assert!(loss.to_scalar::<f32>()?.is_finite());
    let grads = loss.backward()?;
    let map = vm.data().lock().unwrap();
    for prefix in prefixes {
        let mut energy = 0.;
        for (name, var) in map.iter().filter(|(k, _)| k.starts_with(prefix)) {
            let g = grads
                .get(var)
                .unwrap_or_else(|| panic!("missing gradient for {name}"));
            let e = g.sqr()?.sum_all()?.to_scalar::<f32>()?;
            assert!(e.is_finite(), "non-finite gradient for {name}");
            energy += e;
        }
        assert!(energy > 0., "zero gradient for {prefix}");
    }
    Ok(())
}

#[test]
fn separate_indices_per_image_and_mask_errors() -> Result<()> {
    let m = PatchMask::new(4, &[vec![1, 3], vec![2, 0]], &[vec![2], vec![1]])?;
    let x = Tensor::arange(0f32, 8., &CPU)?.reshape((2, 4, 1))?;
    assert_eq!(
        m.visible(&x)?.flatten_all()?.to_vec1::<f32>()?,
        [1., 3., 6., 4.]
    );
    assert_eq!(m.targets(&x)?.flatten_all()?.to_vec1::<f32>()?, [2., 5.]);
    for t in [vec![], vec![0], vec![2, 2], vec![4]] {
        assert!(PatchMask::new(4, &[vec![0]], &[t]).is_err());
    }
    assert!(PatchMask::new(4, &[vec![1, 2], vec![0]], &[vec![3], vec![1]]).is_err());
    assert!(PatchMask::rectangles(1, 2, &[(1, 0, 2, 2)]).is_err());
    assert!(PatchMask::rectangles(1, 2, &[(0, 0, 2, 2)]).is_err());
    assert!(PatchMask::rectangles(1, 2, &[(0, 0, 1, 2), (0, 1, 2, 1)]).is_err());
    assert!(m.visible(&x.narrow(1, 0, 2)?).is_err());
    Ok(())
}

#[test]
fn ijepa_hides_pixels_before_attention_and_stops_teacher_gradients() -> Result<()> {
    let mut model = IJepa::new(IMAGE, NET, &CPU)?;
    let mask = PatchMask::rectangles(2, 4, &[(0, 0, 1, 1), (2, 2, 2, 2)])?;
    let x = input()?;
    let mut edited = floats(128);
    edited[0] += 31.;
    edited[64 + 7 * 8 + 7] -= 12.;
    let edited = Tensor::from_vec(edited, x.shape(), &CPU)?;
    let a = model.forward(&x, &mask)?;
    let b = model.forward(&edited, &mask)?;
    assert_eq!(a.prediction.dims(), [2, 5, 8]);
    assert_eq!(maximum(&(&a.prediction - &b.prediction)?)?, 0.);
    assert!(maximum(&(&a.target - &b.target)?)? > 1e-4);
    assert!(!a.target.track_op());
    assert_eq!(
        maximum(&(model.encoder().forward(&x)? - model.target_encoder().forward(&x)?)?)?,
        0.
    );
    check_gradients(&a.loss, &model.params, &["regions", "online"])?;
    let frozen = model.target_encoder().forward(&x)?;
    let mut opt = SGD::new(model.params.all_vars(), 0.002)?;
    opt.backward_step(&model.forward(&x, &mask)?.loss)?;
    assert_eq!(
        maximum(&(&frozen - model.target_encoder().forward(&x)?)?)?,
        0.
    );
    assert!(maximum(&(&frozen - model.encoder().forward(&x)?)?)? > 0.);
    model.update_target(0.5)?;
    assert!(maximum(&(&frozen - model.target_encoder().forward(&x)?)?)? > 0.);
    model.update_target(0.)?;
    assert_eq!(
        maximum(&(model.encoder().forward(&x)? - model.target_encoder().forward(&x)?)?)?,
        0.
    );
    assert!(model.update_target(f64::NAN).is_err());
    Ok(())
}

#[test]
fn ijepa_different_contexts_in_a_batch_match_individual_predictions() -> Result<()> {
    let model = IJepa::new(IMAGE, NET, &CPU)?;
    let x = input()?;
    // Drop some patches from both sets and vary target order and context per image.
    let visible = [vec![3, 5, 6, 9], vec![7, 0, 3, 1]];
    let targets = [vec![15, 1], vec![2, 8]];
    let batch = model.forward(&x, &PatchMask::new(16, &visible, &targets)?)?;
    for i in 0..2 {
        let mask = PatchMask::new(16, &visible[i..=i], &targets[i..=i])?;
        let one = model.forward(&x.narrow(0, i, 1)?, &mask)?;
        let delta = (batch.prediction.narrow(0, i, 1)? - one.prediction)?;
        assert!(maximum(&delta)? < 1e-4);
        assert!(maximum(&(batch.target.narrow(0, i, 1)? - one.target)?)? < 1e-4);
    }
    Ok(())
}

#[test]
fn validation_rejects_bad_image_and_missing_hf_positions() -> Result<()> {
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &CPU);
    assert!(VisionEncoder::from_hf(IMAGE, vb.clone()).is_err());
    assert!(VisionEncoder::new(
        VisionConfig {
            patch_size: 3,
            ..IMAGE
        },
        vb.clone()
    )
    .is_err());
    assert!(TransformerConfig { heads: 3, ..NET }.validate().is_err());
    let enc = VisionEncoder::new(IMAGE, vb)?;
    assert!(enc.forward(&input()?.narrow(2, 0, 4)?).is_err());
    Ok(())
}

#[test]
fn sigreg_scalar_quadrature_and_gradient_match() -> Result<()> {
    let reg = SigReg {
        knots: 17,
        slices: 1,
    };
    let projection = Tensor::new(&[[2f64]], &CPU)?;
    let x = [-1.6f64, -0.5, 0.3, 1.7, -1., -0.1, 0.2, 0.9];
    let input = Var::from_slice(&x, (2, 4, 1), &CPU)?;
    let oracle = |x: &[f64]| {
        let mut sum = 0.;
        // Independent, full [-3,3] trapezoidal integral, including both endpoints.
        for view in x.chunks_exact(4) {
            for k in -16i32..=16 {
                let t = 3. * k as f64 / 16.;
                let phi = (-0.5 * t * t).exp();
                let re = view.iter().map(|z| (t * z).cos()).sum::<f64>() / 4. - phi;
                let im = view.iter().map(|z| (t * z).sin()).sum::<f64>() / 4.;
                let weight = if k.abs() == 16 { 0.5 } else { 1. };
                sum += weight * phi * (re * re + im * im) * 3. / 16. * 4. / 2.;
            }
        }
        sum
    };
    let loss = reg.statistic(&input, &projection)?;
    assert!((loss.to_scalar::<f64>()? - oracle(&x)).abs() < 1e-10);
    let g = loss
        .backward()?
        .get(&input)
        .unwrap()
        .flatten_all()?
        .to_vec1::<f64>()?;
    for (i, &grad) in g.iter().enumerate() {
        let mut a = x;
        let mut b = x;
        a[i] += 1e-6;
        b[i] -= 1e-6;
        assert!((grad - (oracle(&a) - oracle(&b)) / 2e-6).abs() < 1e-7);
    }
    let collapsed = reg
        .statistic(&input.zeros_like()?, &projection)?
        .to_scalar::<f64>()?;
    assert!(collapsed > oracle(&x));
    assert!(reg.statistic(&input, &projection.zeros_like()?).is_err());
    assert!(reg.loss(&input, &projection, -0.5).is_err());
    Ok(())
}

#[test]
fn lejepa_backpropagates_through_both_views() -> Result<()> {
    let vm = VarMap::new();
    let model = LeJepa::new(IMAGE, 6, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    let x = Var::from_tensor(&input()?)?;
    let y = Var::from_tensor(&input()?.affine(0.8, 0.12)?)?;
    let loss = model.forward(
        &[x.as_tensor().clone(), y.as_tensor().clone()],
        SigReg {
            knots: 9,
            slices: 12,
        },
        0.1,
    )?;
    let grads = loss.total.backward()?;
    for v in [&x, &y] {
        assert!(maximum(grads.get(v).unwrap())? > 0.);
    }
    check_gradients(&loss.total, &vm, &["vision", "first", "last"])
}

#[test]
fn discrete_codes_straight_through_and_ema() -> Result<()> {
    let mut book = Codebook::new(&Tensor::new(&[[0f32, 0.], [8., 8.], [-5., -5.]], &CPU)?)?;
    let z = Var::from_slice(&[0f32, 1., 2., 1., 9., 8.], (1, 3, 2), &CPU)?;
    let q = book.quantize(&z)?;
    assert_eq!(q.codes.to_vec2::<u32>()?[0], [0, 0, 1]);
    assert_eq!(
        q.vectors.flatten_all()?.to_vec1::<f32>()?,
        [0., 0., 0., 0., 8., 8.]
    );
    let g = q.vectors.sum_all()?.backward()?;
    assert_eq!(g.get(&z).unwrap().flatten_all()?.to_vec1::<f32>()?, [1.; 6]);
    book.update(&z, 0.5)?;
    assert_eq!(
        book.entries().to_vec2::<f32>()?,
        [[1., 1.], [9., 8.], [-5., -5.]]
    );
    book.update(&Tensor::new(&[[[3f32, 1.]]], &CPU)?, 0.5)?;
    assert_eq!(
        book.entries().to_vec2::<f32>()?,
        [[2., 1.], [9., 8.], [-5., -5.]]
    );
    assert!(book.update(&z, 1.).is_err());
    Ok(())
}

#[test]
fn discrete_all_heads_and_tokenizer() -> Result<()> {
    let book = Codebook::new(&Tensor::from_vec(floats(8 * 7), (7, 8), &CPU)?)?;
    let mut model = DiscreteJepa::new(IMAGE, NET, 2, book)?;
    let mask = PatchMask::rectangles(2, 4, &[(1, 1, 2, 2)])?;
    let x = input()?;
    let before = model.codebook().entries().copy()?;
    let y = model.forward(&x, &mask)?;
    let codes = model.tokenize(&x)?;
    assert_eq!(codes.dims(), [2, 2]);
    assert_eq!(codes.to_vec2::<u32>()?, y.target_codes.to_vec2::<u32>()?);
    assert_eq!(maximum(&(model.codebook().entries() - &before)?)?, 0.);
    let loss = y.total([1., 1., 1., 0.25])?;
    check_gradients(
        &loss,
        &model.params,
        &["online", "p2s", "s2p", "p2p", "semantic_queries"],
    )?;
    model.update(&y, 0.96, 0.9)?;
    assert!(maximum(&(model.codebook().entries() - &before)?)? > 0.);
    Ok(())
}

#[test]
fn causal_follows_object_identity_when_reordering_slots() -> Result<()> {
    let vm = VarMap::new();
    let model = CausalJepa::new(3, 2, NET, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    let x = Tensor::from_vec(floats(144), (2, 3, 3, 8), &CPU)?;
    let order = Tensor::new(&[2u32, 0, 1], &CPU)?;
    let expected = model.predict(&x, &[0, 2])?.index_select(&order, 2)?;
    let y = model.predict(&x.index_select(&order, 2)?, &[0, 1])?;
    assert!(maximum(&(y - expected)?)? < 1e-4);
    Ok(())
}

#[test]
fn causal_no_hidden_leakage_and_context_matters() -> Result<()> {
    let vm = VarMap::new();
    let model = CausalJepa::new(3, 2, NET, VarBuilder::from_varmap(&vm, DType::F32, &CPU))?;
    let x = Tensor::from_vec(floats(144), (2, 3, 3, 8), &CPU)?;
    let mut edit = floats(144);
    for b in 0..2 {
        for t in 1..3 {
            edit[((b * 3 + t) * 3 + 1) * 8] += 17.;
        }
    }
    let b = Tensor::from_vec(edit, x.shape(), &CPU)?;
    let p = model.predict(&x, &[1])?;
    assert_eq!(p.dims(), [2, 5, 3, 8]);
    assert_eq!(maximum(&(&p - model.predict(&b, &[1])?)?)?, 0.);
    let mut visible = floats(144);
    visible[24] += 2.;
    let c = Tensor::from_vec(visible, x.shape(), &CPU)?;
    let delta = (&p - model.predict(&c, &[1])?)?
        .narrow(1, 3, 2)?
        .narrow(2, 1, 1)?;
    assert!(maximum(&delta)? > 1e-6);
    let f = Tensor::from_vec(floats(96), (2, 2, 3, 8), &CPU)?;
    let loss = model.loss(&x, &f, &[1])?;
    assert!(loss.masked_history.to_scalar::<f32>()? > 0.);
    assert_eq!(
        model.loss(&x, &f, &[])?.masked_history.to_scalar::<f32>()?,
        0.
    );
    assert_eq!(model.forecast(&x)?.dims(), f.dims());
    assert!(model.predict(&x, &[0, 0]).is_err());
    assert!(model.predict(&x, &[3]).is_err());
    assert!(model.predict(&x, &[0, 1, 2]).is_err());
    check_gradients(
        &loss.total,
        &vm,
        &["identity", "time", "mask", "transformer", "out"],
    )
}
