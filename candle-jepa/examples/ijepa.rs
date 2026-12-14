//! Run the public Hugging Face I-JEPA ViT-H/14 encoder on a JPEG or PNG.
use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor};
use candle_jepa::ijepa::{VisionConfig, VisionEncoder};
use candle_nn::VarBuilder;
use std::path::Path;

// Independent float32 reference for the bundled cat.jpg, using identical
// resized pixels. Sample four channels at four different spatial positions.
fn check_sample(tokens: &Tensor, norm: f32) -> Result<()> {
    let reference = [
        (0, [-0.01413074, 0.7355304, 0.22313967, 0.04909399]),
        (63, [0.05867727, 1.228606, -0.00498971, -0.0680974]),
        (128, [0.00415076, 0.24073233, 0.12664984, -0.06964286]),
        (255, [-0.09827687, 0.20266742, 0.03444943, -0.19190307]),
    ];
    let patches = tokens.squeeze(0)?.to_vec2::<f32>()?;
    for (patch, expected) in reference {
        for (i, value) in expected.into_iter().enumerate() {
            let channel = i * 320;
            ensure!(
                (patches[patch][channel] - value).abs() < 0.001,
                "I-JEPA sample mismatch at patch {patch}, channel {channel}"
            );
        }
    }
    ensure!((norm - 14.740088).abs() < 0.001, "pooled norm mismatch");
    println!("Image de référence validée sur 16 composantes et la norme du vecteur moyen.");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        (2..=3).contains(&args.len()),
        "usage: ijepa MODEL.safetensors IMAGE [OUTPUT.safetensors]"
    );
    if let Some(out) = args.get(2) {
        ensure!(!Path::new(out).exists(), "destination already exists");
    }
    let dev = &Device::Cpu;
    let image = image::open(&args[1])?.to_rgb8();
    let rgb = image::imageops::resize(&image, 224, 224, image::imageops::FilterType::Triangle);
    let pixels = Tensor::from_vec(rgb.into_raw(), (1, 224, 224, 3), dev)?
        .to_dtype(DType::F32)?
        .affine(2. / 255., -1.)?
        .permute((0, 3, 1, 2))?
        .contiguous()?;
    let vb = VarBuilder::from_buffered_safetensors(std::fs::read(&args[0])?, DType::F32, dev)?;
    let model = VisionEncoder::from_hf(VisionConfig::VIT_H14, vb)?;
    let tokens = model.forward(&pixels)?;
    let pooled = tokens.mean(1)?;
    let norm = pooled.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    ensure!(
        tokens.dims() == [1, 256, 1280] && norm.is_finite() && norm > 0.,
        "invalid encoder output"
    );
    println!(
        "I-JEPA ViT-H/14 | patches {:?} | mean {:?} | L2 {norm:.6}",
        tokens.dims(),
        pooled.dims()
    );
    if std::env::var_os("IJEPA_CHECK_SAMPLE").is_some() {
        check_sample(&tokens, norm)?;
    }
    if let Some(path) = args.get(2) {
        let tensors = std::collections::HashMap::from([("patches", tokens), ("pooled", pooled)]);
        candle_core::safetensors::save(&tensors, path)?;
    }
    Ok(())
}
