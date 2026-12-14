//! Optional numeric oracle. Link the unmodified upstream crate only in this test.
//! Built by scripts/reference.sh, outside the Candle dependency graph.
use candle_jepa::{pioupiou::Pioupiou, Device};
use pioupiou_jepa::{jeu, modele, redacteur};
use std::collections::BTreeMap;

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}

fn top(scores: &[f32]) -> usize {
    (0..scores.len())
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .expect("path to extracted jepa.bin");
    let ours = Pioupiou::load(&path, &Device::Cpu)?;
    let reference = modele::Modele::depuis_octets(&std::fs::read(path)?)?;
    let data = jeu::generer(&jeu::Options::default());
    let letters = &data.redacteur[2];
    let english = letters.iter().filter(|x| x["langue"] == "en").count();
    let french = letters.iter().filter(|x| x["langue"] == "fr").count();
    assert!(english > 0 && french > 0);
    println!(
        "seed=2026 split=test letters={} fr={french} en={english}",
        letters.len()
    );
    let mut errors = [0f32; 4];
    let mut matches = 0usize;
    let mut correct = 0usize;
    let mut comparisons = 0usize;
    let pairs = redacteur::paires_masquees(&data.jepa[2], letters);
    let mut candidates = BTreeMap::<&str, Vec<&str>>::new();
    for p in &pairs {
        candidates.entry(&p.lettre).or_default().push(&p.cible);
    }
    assert_eq!(candidates.len(), letters.len());
    for p in &pairs {
        let q = &p.demande;
        let last = &p.derniere;
        let predicted = reference.predire(q, last);
        let options = &candidates[p.lettre.as_str()];
        assert!(options.len() > 1);
        let expected: Vec<f32> = options
            .iter()
            .map(|s| modele::cosinus(&predicted, &reference.cible.encoder(s)))
            .collect();
        let actual = ours.scores(q, last, options)?;
        comparisons += actual.len();
        matches += usize::from(top(&actual) == top(&expected));
        correct += usize::from(options[top(&actual)] == p.cible);
        for text in [q, last] {
            errors[0] = errors[0].max(max_diff(
                &ours.encode(text)?.to_vec1()?,
                &reference.encodeur.encoder(text),
            ));
        }
        errors[1] = errors[1].max(max_diff(
            &ours.encode_target(&p.cible)?.to_vec1()?,
            &reference.cible.encoder(&p.cible),
        ));
        errors[2] = errors[2].max(max_diff(&ours.predict(q, last)?.to_vec1()?, &predicted));
        errors[3] = errors[3].max(max_diff(&actual, &expected));
    }
    let official = modele::precision_suivante(&reference, &pairs);
    println!("top1_agreement={matches}/{} scores={comparisons} target_hits={correct}/{} reference_accuracy={official:.6}",pairs.len(),pairs.len());
    println!(
        "max_abs online={:.7e} target={:.7e} prediction={:.7e} cosine={:.7e}",
        errors[0], errors[1], errors[2], errors[3]
    );
    assert!(pairs.len() >= 100);
    assert_eq!(matches, pairs.len());
    assert_eq!(correct as f64 / pairs.len() as f64, official);
    assert!(errors.iter().all(|&v| v <= 1e-4));
    println!("PASS");
    compare_speed(&ours, &reference, &pairs);
    Ok(())
}

// Both measurements include the two text encodings and the predictor.
// They exclude loading, the ranker and the rest of the desktop assistant.
fn compare_speed(ours: &Pioupiou, reference: &modele::Modele, pairs: &[modele::Paire]) {
    use std::{hint::black_box, time::Instant};
    let mut measurements = [Vec::new(), Vec::new()];
    for round in 0..8 {
        for pass in 0..2 {
            let which = (round + pass) % 2;
            let start = Instant::now();
            if which == 0 {
                for p in pairs {
                    black_box(reference.predire(&p.demande, &p.derniere));
                }
            } else {
                for p in pairs {
                    black_box(ours.predict(&p.demande, &p.derniere).unwrap());
                }
            }
            if round > 0 {
                measurements[which].push(start.elapsed().as_secs_f64() * 1e6 / pairs.len() as f64);
            }
        }
    }
    let [base, port] = measurements.map(|mut times| {
        times.sort_by(f64::total_cmp);
        times[3]
    });
    println!(
        "median_us_per_prediction reference={base:.2} candle={port:.2} ratio={:.2}",
        port / base
    );
}
