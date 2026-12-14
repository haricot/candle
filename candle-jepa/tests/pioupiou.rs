use candle_core::Tensor;
use candle_jepa::{pioupiou::Pioupiou, Device};

fn load() -> Pioupiou {
    let path = std::env::var_os("JEPA_FILE").unwrap_or_else(|| "jepa.bin".into());
    Pioupiou::load(path, &Device::Cpu).expect("run scripts/get-core.sh first or set JEPA_FILE")
}

#[test]
#[ignore = "requires official Pioupiou weights"]
fn real_candidates() {
    let model = load();
    let scores = model
        .scores(
            "Écris un courriel à M. Martin pour décaler notre rendez-vous à jeudi.",
            "Bonjour Monsieur Martin,",
            &[
                "Seriez-vous disponible jeudi pour notre rendez-vous ?",
                "Veuillez régler la facture de 127 euros.",
                "Il fait beau à Paris.",
            ],
        )
        .unwrap();
    for (&actual, expected) in scores.iter().zip([0.569603, 0.259181, -0.216509]) {
        assert!((actual - expected).abs() < 1e-4);
    }
    assert!(model.scores("test", "", &[]).is_err());
}

#[test]
#[ignore = "requires official Pioupiou weights"]
fn real_batch_matches_singleton() {
    let model = load();
    let examples = [
        ("À demain !", ""),
        ("Hello!", "The price is £9."),
        ("L’été 2026", "Zoé"),
    ];
    let encode = |i: usize| {
        let v = examples.map(|(a, b)| model.encode([a, b][i]).unwrap());
        Tensor::stack(&v, 0).unwrap()
    };
    let q = encode(0);
    let last = encode(1);
    let rows = model
        .predict_latents(&q, &last)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert_eq!(rows.len(), examples.len());
    for (row, (a, b)) in rows.iter().zip(examples) {
        let single = model.predict(a, b).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(single.len(), 64);
        assert!(row.iter().zip(&single).all(|(x, y)| (x - y).abs() < 1e-4));
    }
    assert!(model
        .predict_latents(&q, &last.narrow(0, 0, 1).unwrap())
        .is_err());
    assert!(model
        .predict_latents(&q.narrow(1, 0, 63).unwrap(), &last)
        .is_err());
}
