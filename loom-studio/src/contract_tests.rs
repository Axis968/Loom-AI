// Extra 0.6 contract tests. Keep this as src/contract_tests.rs and include
// #[cfg(test)] mod contract_tests; in main.rs. No network, fixtures from scratch.
use super::*;

struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        use std::{
            sync::atomic::{AtomicU64, Ordering},
            time::{SystemTime, UNIX_EPOCH},
        };
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let ticks = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!(
            "loom06-contract-{}-{ticks}-{id}",
            std::process::id()
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(feature = "embedded-model")]
const LOOP_PROMPT: &str = "Explique le rôle d'une boucle en une phrase.";
#[cfg(feature = "embedded-model")]
const EXPECTED: &str = "Une boucle répète des instructions.";

fn legacy_fixture(model: &str, title: &str) -> Vec<u8> {
    serde_json::to_vec_pretty(&serde_json::json!({
        "chats":[
            {"title":"Archive", "draft":" À finir… ", "messages":[
              {"role":"user","content":"Ancienne question ?"},
              {"role":"assistant","content":"Cette réponse ancienne n’est pas à régénérer."}]},
            {"title":title,"draft":"brouillon actif","messages":[]}],
        "settings":{"endpoint":"http://127.0.0.1:9","model":model,"instruction":"Réponds en français."},
        "active":1, "still":true
    })).unwrap()
}

#[test]
fn fresh_studio_has_default_selection_without_network() {
    let dir = Dir::new();
    let app = Studio::from_store(read_store(&dir.0).unwrap(), None);
    assert_eq!(app.store.settings.model, "nerial-dialogue-b");
    assert_eq!(app.edit.model, app.store.settings.model);
    assert_eq!(app.store.chats.len(), 1);
    assert!(app.store.chats[0].messages.is_empty());
    assert!(
        !dir.0.join("studio-v06.json").exists(),
        "merely loading the empty profile must not write it"
    );
}

#[test]
fn supported_legacy_profiles_preserve_all_content_and_keep_the_original_bytes() {
    for old_model in ["", "loom-local/nerial-dialogue-b-experimental"] {
        let dir = Dir::new();
        let legacy = dir.0.join("studio-v04.json");
        let bytes = legacy_fixture(old_model, "À reprendre");
        fs::write(&legacy, &bytes).unwrap();
        let mut app = Studio::from_store(read_store(&dir.0).unwrap(), Some(dir.0.clone()));
        assert_eq!(app.store.settings.model, "nerial-dialogue-b");
        assert_eq!(app.store.settings.instruction, "Réponds en français.");
        assert_eq!(app.store.chats.len(), 2);
        assert!(app.store.still);
        assert_eq!(app.active, 1);
        assert_eq!(app.store.chats[1].title, "À reprendre");
        assert_eq!(app.store.chats[1].draft, "brouillon actif");
        assert_eq!(app.store.chats[0].draft, " À finir… ");
        let turns = &app.store.chats[0].messages;
        assert_eq!(turns.len(), 2);
        assert_eq!(
            (&turns[0].role[..], &turns[0].content[..]),
            ("user", "Ancienne question ?")
        );
        assert_eq!(
            (&turns[1].role[..], &turns[1].content[..]),
            ("assistant", "Cette réponse ancienne n’est pas à régénérer.")
        );
        app.store.chats[1].draft = "Brouillon uniquement en 0.6".into();
        app.save();
        assert_eq!(fs::read(&legacy).unwrap(), bytes);
        let new_bytes = fs::read(dir.0.join("studio-v06.json")).unwrap();
        assert!(String::from_utf8(new_bytes)
            .unwrap()
            .contains("Brouillon uniquement en 0.6"));
        assert_eq!(
            read_store(&dir.0).unwrap().chats[1].draft,
            "Brouillon uniquement en 0.6"
        );
    }
}

#[test]
fn v06_precedence_and_corrupt_profile_fail_closed() {
    let dir = Dir::new();
    fs::write(dir.0.join("studio-v02.json"), legacy_fixture("", "Avant")).unwrap();
    fs::write(dir.0.join("studio-v04.json"), legacy_fixture("", "Quatre")).unwrap();
    assert_eq!(read_store(&dir.0).unwrap().chats[1].title, "Quatre");
    for name in ["studio-v04.json", "studio-v06.json"] {
        let p = dir.0.join(name);
        fs::write(&p, b"{oops").unwrap();
        assert!(
            read_store(&dir.0).is_err(),
            "corrupt {name} must not fall through to an earlier revision"
        );
        assert_eq!(fs::read(&p).unwrap(), b"{oops");
        fs::write(&p, legacy_fixture("", "Restaurée")).unwrap();
    }
}

#[cfg(feature = "embedded-model")]
#[test]
fn embedded_weights_reproduce_real_pytorch_greedy_french_offline() {
    let mut settings = Settings::default();
    settings.model = "nerial-dialogue-b".into();
    settings.endpoint = "http://127.0.0.1:9".into(); // no dependency on optional backend.
    let turns = vec![Turn {
        role: "user".into(),
        content: LOOP_PROMPT.into(),
    }];
    // Thread-backed infer is independent of Tokio.
    let text = iced::futures::executor::block_on(infer(settings, turns)).unwrap();
    assert_eq!(text, EXPECTED);
}

#[cfg(feature = "native-parity-fixtures")]
#[test]
fn all_pytorch_reference_traces_match_tokens_and_text() {
    #[derive(serde::Deserialize)]
    struct Golden {
        history: Vec<String>,
        budget: usize,
        ids: Vec<usize>,
        text: String,
        first_logits: Option<Vec<f32>>,
    }
    let gold: Vec<Golden> =
        serde_json::from_slice(include_bytes!("../model/golden-dialogue-b.json")).unwrap();
    assert_eq!(gold.len(), 15);
    let engine = embedded().unwrap();
    for (i, sample) in gold.iter().enumerate() {
        let turns = sample
            .history
            .iter()
            .enumerate()
            .map(|(index, text)| {
                (
                    if index % 2 == 0 { "user" } else { "assistant" },
                    text.as_str(),
                )
            })
            .collect::<Vec<_>>();
        if sample
            .history
            .last()
            .is_some_and(|text| text.trim().is_empty())
        {
            assert!(
                engine.generate(&turns, sample.budget).is_err(),
                "empty UI input must be rejected"
            );
        }
        let output = engine
            .generate_native(&sample.history, sample.budget, |_| true)
            .unwrap();
        assert_eq!(output.ids, sample.ids, "token reference case {i}");
        assert_eq!(output.text, sample.text, "rendered reference case {i}");
        if let Some(expected) = &sample.first_logits {
            let actual = engine.first_logits(&turns).unwrap();
            assert!(actual.len() >= expected.len());
            let err = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 0.0003, "case {i}: logit max error {err}");
        }
    }
}
