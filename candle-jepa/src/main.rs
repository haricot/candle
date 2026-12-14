use anyhow::{ensure, Result};
use candle_core::Device;
use candle_jepa::pioupiou::Pioupiou;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 4,
        "usage: candle-jepa <jepa.bin|GGUF> <demande> <dernière phrase> <suite 1> [suite 2] ..."
    );
    let model = Pioupiou::load(&args[0], &Device::Cpu)?;
    let choices = args[3..].iter().map(String::as_str).collect::<Vec<_>>();
    let scores = model.scores(&args[1], &args[2], &choices)?;
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(j.cmp(&i)));
    for i in order {
        println!("{:+.6}\t{}", scores[i], choices[i]);
    }
    Ok(())
}
