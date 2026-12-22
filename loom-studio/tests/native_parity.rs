// Offline checks, compiled only when the owner supplied local weights.
#![cfg(feature = "embedded-model")]
#![allow(dead_code)]
#[path = "../src/nerial.rs"]
mod nerial;
use nerial::Engine;
#[cfg(feature = "native-parity-fixtures")]
use serde::Deserialize;
const META: &[u8] = include_bytes!("../model/meta.json");
const WEIGHTS: &[u8] = include_bytes!("../model/weights.bin");
#[cfg(feature = "native-parity-fixtures")]
const FIXTURES: &[u8] = include_bytes!("../model/golden-dialogue-b.json");
#[cfg(feature = "native-parity-fixtures")]
#[derive(Deserialize)]
struct Case {
    history: Vec<String>,
    budget: usize,
    ids: Vec<usize>,
    text: String,
    flags: Flags,
    first_logits: Option<Vec<f32>>,
}
#[cfg(feature = "native-parity-fixtures")]
#[derive(Deserialize)]
struct Flags {
    context_cut: bool,
    no_stop: bool,
    generated: usize,
}
#[cfg(feature = "native-parity-fixtures")]
#[test]
fn all_pytorch_fixture_ids_and_first_logits_match() {
    let model = Engine::load(META, WEIGHTS).unwrap();
    let cases: Vec<Case> = serde_json::from_slice(FIXTURES).unwrap();
    assert_eq!(cases.len(), 15);
    let mut matched_ids = 0;
    let mut logits_cases = 0;
    for (i, c) in cases.into_iter().enumerate() {
        let turns = c
            .history
            .iter()
            .enumerate()
            .map(|(i, s)| (if i % 2 == 0 { "user" } else { "assistant" }, s.as_str()))
            .collect::<Vec<_>>();
        let mut streamed = String::new();
        let out = model
            .generate_native(&c.history, c.budget, |s| {
                streamed.push_str(s);
                true
            })
            .unwrap();
        assert_eq!(streamed, c.text, "stream #{i}");
        assert_eq!(out.ids, c.ids, "IDs #{i}");
        assert_eq!(out.text, c.text, "text #{i}");
        assert_eq!(out.generated_tokens, c.flags.generated);
        assert_eq!(out.context_truncated, c.flags.context_cut);
        assert_eq!(
            out.stop_reason,
            if c.flags.no_stop { "limit" } else { "eos" }
        );
        assert!(out.duration_ms >= 0.0 && out.tokens_per_second.is_finite());
        if let Some(ttft) = out.first_token_ms {
            assert!((0.0..=out.duration_ms).contains(&ttft));
        }
        if c.history.iter().all(|s| !s.trim().is_empty()) {
            assert_eq!(model.generate(&turns, c.budget).unwrap().ids, c.ids)
        } else {
            assert!(
                model.generate(&turns, c.budget).is_err(),
                "empty user input must not be sent via the UI"
            )
        }
        if let Some(reference) = c.first_logits {
            logits_cases += 1;
            let native = model.first_logits(&turns).unwrap();
            assert_eq!(native.len(), reference.len());
            let err = reference
                .iter()
                .zip(native)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 0.00015, "first-step logits max error: {err:e}");
        }
        matched_ids += out.ids.len();
    }
    assert_eq!(matched_ids, 76);
    assert_eq!(logits_cases, 1);
}
#[test]
fn invalid_inputs_budget_and_cancel_are_honored() {
    let e = Engine::load(META, WEIGHTS).unwrap();
    assert!(e.generate(&[("user", " ")], 24).is_err());
    assert!(e.generate(&[("assistant", "salut")], 24).is_err());
    assert!(e.generate(&[("user", "bonjour")], 0).is_err());
    let limited = e.generate(&[("user", "Merci !")], 1).unwrap();
    assert_eq!((limited.stop_reason, limited.ids.len()), ("limit", 1));
    let cancelled = e
        .generate_with(&[("user", "Merci !")], 24, |_| false)
        .unwrap();
    assert_eq!(
        (cancelled.stop_reason, cancelled.ids.len()),
        ("cancelled", 1)
    );
}
#[test]
fn truncated_and_nonfinite_model_rejected() {
    assert!(Engine::load(META, &WEIGHTS[..WEIGHTS.len() - 4]).is_err());
    let mut bad = WEIGHTS.to_vec();
    bad[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Engine::load(META, &bad).is_err());
}
