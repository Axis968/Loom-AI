use iced::{Element, Task, Theme};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg_attr(not(feature = "embedded-model"), allow(dead_code))]
mod nerial;
mod orbit;
mod view;

const UNTITLED: &str = "Nouvelle conversation";
const FILE_NAME: &str = "studio-v06.json";
const MODEL: &str = "nerial-dialogue-b";
const CHECKPOINT_SHA256: &str = "aa4d8339314073c618801c9299b84dd241d3ee9f6d257055b2f3ba95da24da76";
const BUDGET: usize = 24;
const MAX_INPUT_BYTES: usize = 32768;

#[cfg(feature = "embedded-model")]
fn embedded() -> Result<&'static nerial::Engine, String> {
    static ENGINE: std::sync::OnceLock<Result<nerial::Engine, String>> = std::sync::OnceLock::new();
    ENGINE
        .get_or_init(|| {
            nerial::Engine::load(
                include_bytes!("../model/meta.json"),
                include_bytes!("../model/weights.bin"),
            )
        })
        .as_ref()
        .map_err(Clone::clone)
}

#[cfg(not(feature = "embedded-model"))]
const MODEL_UNAVAILABLE: &str =
    "Nérial indisponible : build sans poids. Consultez le guide de compilation.";

#[cfg(not(feature = "embedded-model"))]
fn embedded() -> Result<&'static nerial::Engine, String> {
    Err(MODEL_UNAVAILABLE.into())
}

#[derive(Clone, Serialize, Deserialize)]
struct Turn {
    role: String,
    content: String,
}

#[derive(Serialize, Deserialize)]
struct Chat {
    title: String,
    messages: Vec<Turn>,
    #[serde(default)]
    draft: String,
}

impl Default for Chat {
    fn default() -> Self {
        Self {
            title: UNTITLED.into(),
            messages: Vec::new(),
            draft: String::new(),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Settings {
    model: String,
    endpoint: String,
    instruction: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: MODEL.into(),
            endpoint: "http://127.0.0.1:11434".into(),
            instruction: String::new(),
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Store {
    chats: Vec<Chat>,
    settings: Settings,
    #[serde(default)]
    active: usize,
    #[serde(default)]
    still: bool,
}

// An unreadable current file is never treated as an empty history.
fn read_store(dir: &Path) -> Result<Store, String> {
    for name in [FILE_NAME, "studio-v04.json", "studio-v02.json"] {
        let path = dir.join(name);
        match fs::read(&path) {
            Ok(bytes) => {
                return serde_json::from_slice(&bytes)
                    .map_err(|e| format!("{} · {e}", path.display()));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{} · {e}", path.display())),
        }
    }
    Ok(Store::default())
}

fn write_store(dir: &Path, store: &Store) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".studio-{}.tmp", std::process::id()));
    let mut options = fs::OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    let result = (|| {
        serde_json::to_writer(&mut file, store).map_err(io::Error::other)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, dir.join(FILE_NAME))
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn native_alias(model: &str) -> bool {
    matches!(
        model.trim(),
        "" | MODEL | "loom-local/nerial-dialogue-b-experimental"
    )
}

fn run_native(settings: Settings, messages: Vec<Turn>) -> Result<nerial::Generation, String> {
    run_native_with(settings, messages, |_| true)
}

fn run_native_with(
    settings: Settings,
    mut messages: Vec<Turn>,
    keep_running: impl FnMut(&str) -> bool,
) -> Result<nerial::Generation, String> {
    if !native_alias(&settings.model) {
        return Err("Choisissez le modèle Nérial intégré.".into());
    }
    let bytes = messages
        .iter()
        .rev()
        .take(7)
        .map(|t| t.content.len())
        .sum::<usize>();
    if bytes > MAX_INPUT_BYTES {
        return Err("Cette demande est trop longue pour Nérial Dialogue B.".into());
    }
    // The usual GUI path ends in a user turn. Preserve the final seven turns.
    if messages.len() > 7 {
        messages.drain(..messages.len() - 7);
    }
    // Dialogue B was trained without a system channel; keep legacy instructions in the profile only.
    let history = messages
        .iter()
        .map(|t| (t.role.as_str(), t.content.as_str()))
        .collect::<Vec<_>>();
    let generated = embedded()?.generate_with(&history, BUDGET, keep_running)?;
    if generated.text.trim().is_empty() {
        return Err("Nérial n’a pas généré de réponse.".into());
    }
    Ok(generated)
}

async fn list_models(_legacy_address: String) -> Result<Vec<String>, String> {
    embedded()?;
    Ok(vec![MODEL.to_owned()])
}

#[cfg(feature = "embedded-model")]
async fn infer(settings: Settings, messages: Vec<Turn>) -> Result<String, String> {
    let (send, receive) = iced::futures::channel::oneshot::channel();
    std::thread::Builder::new()
        .name("nerial-cpu".to_owned())
        .spawn(move || {
            let result =
                run_native_with(settings, messages, |_| !send.is_canceled()).map(|g| g.text);
            let _ = send.send(result);
        })
        .map_err(|error| error.to_string())?;
    receive
        .await
        .map_err(|_| "Le calcul local a été interrompu.".to_owned())?
}

struct Studio {
    store: Store,
    storage: Option<PathBuf>,
    storage_warning: Option<String>,
    dirty: bool,
    active: usize,
    search: String,
    sidebar: bool,
    rename: Option<String>,
    confirm_delete: bool,
    settings: bool,
    edit: Settings,
    models: Vec<String>,
    connected: bool,
    discovering: bool,
    status: String,
    busy: bool,
    motion: orbit::Motion,
    still_edit: bool,
    // Any new request or change of endpoint invalidates older callbacks.
    generation: u64,
    request: Option<iced::task::Handle>,
}

#[derive(Debug, Clone)]
enum Msg {
    Frame(std::time::Instant),
    Still(bool),
    New,
    Select(usize),
    Search(String),
    Sidebar,
    Rename,
    Title(String),
    SaveTitle,
    Delete,
    ConfirmDelete,
    Cancel,
    Settings,
    Model(String),
    Endpoint(String),
    Instruction(String),
    Discover,
    Models(u64, Result<Vec<String>, String>),
    SaveSettings,
    Draft(String),
    Prompt(String),
    Send,
    Retry,
    Stop,
    Done(u64, Result<String, String>),
    Copy(String),
    Flush,
    Close(iced::window::Id),
}

fn thread_end() -> Task<Msg> {
    use iced::widget::scrollable;
    scrollable::snap_to(
        scrollable::Id::new("thread"),
        scrollable::RelativeOffset::END,
    )
}

fn focus() -> Task<Msg> {
    use iced::widget::text_input;
    text_input::focus(text_input::Id::new("composer"))
}

impl Studio {
    fn new() -> (Self, Task<Msg>) {
        let path = std::env::var_os("LOOM_STUDIO_PROFILE_DIR")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .or_else(|| {
                let profile_name = if cfg!(feature = "embedded-model") {
                    "LoomStudio"
                } else {
                    "LoomStudioSourcePreview"
                };
                dirs::data_local_dir().map(|p| p.join(profile_name))
            });
        let loaded = path
            .as_deref()
            .ok_or_else(|| "Dossier de données introuvable".to_owned())
            .and_then(read_store);
        let mut studio = match loaded {
            Ok(store) => Self::from_store(store, path),
            Err(error) => {
                let mut studio = Self::from_store(Store::default(), None);
                studio.storage_warning =
                    Some(format!("Sauvegarde désactivée. Fichier préservé · {error}"));
                studio
            }
        };
        let task = Task::batch([studio.discover(), thread_end(), focus()]);
        (studio, task)
    }

    fn from_store(mut store: Store, storage: Option<PathBuf>) -> Self {
        // Embedded-only edition. Legacy settings remain untouched in the previous profile file.
        store.settings.model = MODEL.into();
        if store.chats.is_empty() {
            store.chats.push(Chat::default());
        }
        let active = store.active.min(store.chats.len() - 1);
        Self {
            active,
            edit: store.settings.clone(),
            store,
            storage,
            storage_warning: None,
            dirty: false,
            sidebar: true,
            rename: None,
            confirm_delete: false,
            search: String::new(),
            settings: false,
            models: vec![],
            status: String::new(),
            connected: false,
            discovering: false,
            busy: false,
            motion: orbit::Motion::default(),
            still_edit: false,
            generation: 0,
            request: None,
        }
    }

    fn subscription(&self) -> iced::Subscription<Msg> {
        let close = iced::window::close_requests().map(Msg::Close);
        let mut subs = vec![close];
        if self.dirty && self.storage.is_some() {
            subs.push(iced::time::every(Duration::from_secs(1)).map(|_| Msg::Flush));
        }
        if self.animates() {
            subs.push(iced::time::every(Duration::from_millis(33)).map(Msg::Frame));
        }
        iced::Subscription::batch(subs)
    }

    fn animates(&self) -> bool {
        !self.store.still
            && !self.settings
            && !self.confirm_delete
            && self.rename.is_none()
            && (self.busy || self.store.chats[self.active].messages.is_empty())
    }

    fn save(&mut self) {
        self.dirty = false;
        self.store.active = self.active;
        if let Some(dir) = &self.storage {
            self.storage_warning = write_store(dir, &self.store)
                .err()
                .map(|e| format!("Sauvegarde impossible · {e}"));
        }
    }

    fn matches(&self, chat: &Chat) -> bool {
        let query = self.search.trim().to_lowercase();
        query.is_empty()
            || chat.title.to_lowercase().contains(&query)
            || chat
                .messages
                .iter()
                .any(|t| t.content.to_lowercase().contains(&query))
            || chat.draft.to_lowercase().contains(&query)
    }

    fn can_retry(&self) -> bool {
        if self.busy || self.settings {
            return false;
        }
        let turns = &self.store.chats[self.active].messages;
        match turns.as_slice() {
            [.., user, answer] if answer.role == "assistant" => user.role == "user",
            [.., user] => user.role == "user",
            [] => false,
        }
    }

    fn invalidate(&mut self) {
        if let Some(handle) = self.request.take() {
            handle.abort();
        }
        self.generation = self.generation.wrapping_add(1);
        self.discovering = false;
        self.busy = false;
    }

    fn discover(&mut self) -> Task<Msg> {
        self.invalidate();
        self.discovering = true;
        self.status = "Recherche des modèles locaux…".into();
        let id = self.generation;
        let legacy_address = self.edit.endpoint.clone();
        let (task, handle) =
            Task::perform(list_models(legacy_address), move |r| Msg::Models(id, r)).abortable();
        self.request = Some(handle);
        task
    }

    #[cfg(not(feature = "embedded-model"))]
    fn request(&mut self, _retry: bool) -> Task<Msg> {
        // Avoid consuming or publishing a draft when there is no model.
        self.status = MODEL_UNAVAILABLE.into();
        Task::none()
    }

    #[cfg(feature = "embedded-model")]
    fn request(&mut self, retry: bool) -> Task<Msg> {
        let settings = self.store.settings.clone();
        if !native_alias(&settings.model) {
            self.status = "Choisissez un modèle local dans les paramètres.".into();
            return Task::none();
        }
        let chat = &mut self.store.chats[self.active];
        if !retry {
            let content = chat.draft.trim().to_owned();
            if content.is_empty() {
                return Task::none();
            }
            if chat.messages.is_empty() && chat.title == UNTITLED {
                chat.title = content
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(48)
                    .collect();
            }
            chat.messages.push(Turn {
                role: "user".into(),
                content,
            });
            chat.draft.clear();
        }
        // Keep the existing answer visible and persisted until replacement succeeds.
        let mut context = chat.messages.clone();
        if retry && context.last().is_some_and(|t| t.role == "assistant") {
            context.pop();
        }
        if !retry {
            self.save();
        }
        self.invalidate();
        self.busy = true;
        self.status = "Génération en cours…".into();
        let id = self.generation;
        let (task, handle) =
            Task::perform(infer(settings, context), move |r| Msg::Done(id, r)).abortable();
        self.request = Some(handle);
        Task::batch([task, thread_end()])
    }

    fn dismiss(&mut self) -> Task<Msg> {
        self.rename = None;
        self.confirm_delete = false;
        if self.settings {
            self.settings = false;
            self.edit = self.store.settings.clone();
            return Task::batch([self.discover(), thread_end(), focus()]);
        }
        focus()
    }

    fn select(&mut self, index: usize) -> Task<Msg> {
        self.active = index;
        self.save();
        Task::batch([self.dismiss(), thread_end()])
    }

    fn update(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::Frame(now) if self.animates() => self.motion.tick(now, self.busy),
            Msg::Still(value) if self.settings => self.still_edit = value,
            Msg::New if !self.busy => {
                self.search.clear();
                self.store.chats.push(Chat::default());
                return self.select(self.store.chats.len() - 1);
            }
            Msg::Select(i) if !self.busy && i < self.store.chats.len() => {
                return self.select(i);
            }
            Msg::Search(s) => self.search = s,
            Msg::Sidebar => self.sidebar = !self.sidebar,
            Msg::Rename if !self.busy && !self.settings => {
                self.confirm_delete = false;
                self.rename = Some(self.store.chats[self.active].title.clone());
                use iced::widget::text_input;
                let id = text_input::Id::new("title");
                return text_input::focus(id.clone()).chain(text_input::select_all(id));
            }
            Msg::Title(s) if self.rename.is_some() => self.rename = Some(s),
            Msg::SaveTitle if self.rename.is_some() && !self.busy => {
                let title = self.rename.as_deref().unwrap_or("").trim();
                if !title.is_empty() {
                    self.store.chats[self.active].title = title.to_owned();
                    self.rename = None;
                    self.save();
                    return focus();
                }
            }
            Msg::Delete if !self.busy && !self.settings => {
                self.rename = None;
                self.confirm_delete = true;
            }
            Msg::ConfirmDelete if self.confirm_delete && !self.busy => {
                self.store.chats.remove(self.active);
                if self.store.chats.is_empty() {
                    self.store.chats.push(Chat::default());
                }
                return self.select(self.active.min(self.store.chats.len() - 1));
            }
            Msg::Cancel if !self.busy => return self.dismiss(),
            Msg::Settings if !self.busy => {
                if self.settings {
                    return self.dismiss();
                }
                self.rename = None;
                self.confirm_delete = false;
                self.settings = true;
                self.still_edit = self.store.still;
                self.edit = self.store.settings.clone();
                return self.discover();
            }
            Msg::Model(s) if self.settings => self.edit.model = s,
            Msg::Endpoint(s) if self.settings => {
                self.invalidate();
                self.edit.endpoint = s;
                self.models.clear();
                self.connected = false;
                self.status = "Adresse conservée ; Nérial ne l’utilise pas.".into();
            }
            Msg::Instruction(s) if self.settings => self.edit.instruction = s,
            Msg::Discover if !self.busy => return self.discover(),
            Msg::Models(id, result) if self.discovering && id == self.generation => {
                self.discovering = false;
                self.request = None;
                self.connected = result.is_ok();
                match result {
                    Ok(models) => {
                        self.models = models;
                        self.status = if self.models.is_empty() {
                            "Aucun modèle local détecté.".into()
                        } else if self.edit.model.trim().is_empty() {
                            "Choisissez un modèle dans les paramètres.".into()
                        } else {
                            "Nérial est prêt.".into()
                        };
                    }
                    Err(e) => {
                        self.status = e;
                        self.models.clear();
                    }
                }
            }
            Msg::SaveSettings if self.settings => {
                self.edit.endpoint = self.edit.endpoint.trim().to_owned();
                self.edit.model = self.edit.model.trim().to_owned();
                if !native_alias(&self.edit.model) {
                    self.invalidate();
                    self.status = "Choisissez le modèle Nérial intégré.".into();
                    return Task::none();
                }
                self.edit.model = MODEL.into();
                self.store.settings = self.edit.clone();
                self.store.still = self.still_edit;
                self.save();
                return self.dismiss();
            }
            Msg::Draft(s) if !self.settings => {
                self.store.chats[self.active].draft = s;
                self.dirty = true;
            }
            Msg::Prompt(s) if !self.settings && !self.busy => {
                let draft = &mut self.store.chats[self.active].draft;
                if draft.trim().is_empty() {
                    *draft = s;
                    self.dirty = true;
                }
                use iced::widget::text_input;
                return focus().chain(text_input::move_cursor_to_end(text_input::Id::new(
                    "composer",
                )));
            }
            Msg::Send
                if !self.busy
                    && !self.settings
                    && !self.confirm_delete
                    && self.rename.is_none() =>
            {
                return self.request(false);
            }
            Msg::Retry if self.can_retry() && !self.confirm_delete && self.rename.is_none() => {
                return self.request(true);
            }
            Msg::Stop if self.busy => {
                self.invalidate();
                self.status = "Génération interrompue.".into();
                return focus();
            }
            Msg::Done(id, result) if self.busy && id == self.generation => {
                self.busy = false;
                self.request = None;
                match result {
                    Ok(content) => {
                        let turns = &mut self.store.chats[self.active].messages;
                        if turns.last().is_some_and(|t| t.role == "assistant") {
                            turns.pop();
                        }
                        turns.push(Turn {
                            role: "assistant".into(),
                            content,
                        });
                        self.connected = true;
                        self.status = "Réponse reçue.".into();
                        self.save();
                        return Task::batch([thread_end(), focus()]);
                    }
                    Err(e) => {
                        self.connected = false;
                        self.status = e;
                    }
                }
            }
            Msg::Copy(s) => return iced::clipboard::write(s),
            Msg::Flush if self.dirty => self.save(),
            Msg::Close(id) => {
                self.invalidate();
                if self.dirty || self.storage_warning.is_some() {
                    self.save();
                }
                return iced::window::close(id);
            }
            _ => {}
        }
        Task::none()
    }
}

fn write_self_test(path: &Path) -> Result<(), String> {
    if !path.is_absolute() {
        return Err("Le chemin de sortie doit être absolu.".into());
    }
    // Fail explicitly and avoid writing a deceptive report in a source-only build.
    embedded()?;

    let mut studio = Studio::from_store(Store::default(), None);
    let prompt = "Explique le rôle d'une boucle en une phrase.";
    let _ = studio.update(Msg::Draft(prompt.into()));
    let _ = studio.update(Msg::Send);
    let turns = studio.store.chats[0].messages.clone();
    if !studio.busy || turns.len() != 1 || turns[0].role != "user" {
        return Err("Le trajet normal d’envoi n’a pas été déclenché.".into());
    }
    let got = run_native(studio.store.settings.clone(), turns)?;
    let _ = studio.update(Msg::Done(studio.generation, Ok(got.text.clone())));
    let answer = studio.store.chats[0]
        .messages
        .last()
        .ok_or("Réponse manquante.")?;
    if answer.role != "assistant"
        || answer.content != "Une boucle répète des instructions."
        || studio.busy
    {
        return Err("Le test de génération de référence a échoué.".into());
    }
    let report = serde_json::json!({
        "ok": true, "version": env!("CARGO_PKG_VERSION"), "model": MODEL,
        "backend": "embedded-rust-cpu", "checkpoint_sha256": CHECKPOINT_SHA256,
        "prompt": prompt, "answer": answer.content, "token_ids": got.ids,
        "stop_reason": got.stop_reason, "gui_messages": studio.store.chats[0].messages.len(),
        "generated_tokens": got.generated_tokens, "context_truncated": got.context_truncated,
        "duration_ms": got.duration_ms, "first_token_ms": got.first_token_ms,
        "external_process": false, "http": false,
    });
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut file, &report).map_err(|e| e.to_string())?;
    file.write_all(b"\n").map_err(|e| e.to_string())
}

fn main() -> iced::Result {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [] => {}
        [flag, path] if flag == "--self-test" => {
            if let Err(err) = write_self_test(Path::new(path)) {
                eprintln!("{err}");
                std::process::exit(2);
            }
            return Ok(());
        }
        _ => {
            eprintln!("Usage : Loom Studio [--self-test chemin-de-sortie-absolu]");
            std::process::exit(2);
        }
    }
    iced::application("Loom Studio", Studio::update, Studio::view)
        .theme(Studio::theme)
        .subscription(Studio::subscription)
        .window(iced::window::Settings {
            size: iced::Size::new(1280.0, 850.0),
            min_size: Some(iced::Size::new(850.0, 590.0)),
            icon: iced::window::icon::from_file_data(include_bytes!("../assets/icon.png"), None)
                .ok(),
            exit_on_close_request: false,
            ..Default::default()
        })
        .run_with(Studio::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Studio {
        Studio::from_store(Store::default(), None)
    }

    #[test]
    fn embedded_is_default_and_only_supported_model() {
        assert_eq!(session().store.settings.model, MODEL);
        assert!(native_alias("loom-local/nerial-dialogue-b-experimental"));
        assert!(!native_alias("huggingface:cloud"));
        let wrong = Settings {
            model: "external".into(),
            ..Settings::default()
        };
        assert!(run_native(wrong, Vec::new()).is_err());
    }

    #[test]
    fn settings_are_staged_and_stale_discovery_is_ignored() {
        let mut app = session();
        let _ = app.update(Msg::Settings);
        let id = app.generation;
        let _ = app.update(Msg::Model("trial".into()));
        let _ = app.update(Msg::Endpoint("http://example.org".into()));
        let _ = app.update(Msg::Models(id, Ok(vec!["old".into()])));
        assert!(app.models.is_empty());
        let _ = app.update(Msg::SaveSettings);
        assert!(app.settings);
        let _ = app.update(Msg::Cancel);
        assert_eq!(app.store.settings.model, MODEL);
        assert_eq!(app.edit.endpoint, Settings::default().endpoint);
    }

    #[test]
    fn draft_survives_switch_and_delete_requires_confirmation() {
        let mut app = session();
        app.store.settings.model = "not-installed".into();
        let _ = app.update(Msg::Draft("Un brouillon".into()));
        let _ = app.update(Msg::Send);
        assert!(app.store.chats[0].messages.is_empty());
        app.store.settings.model = MODEL.into();
        let _ = app.update(Msg::New);
        assert!(app.store.chats[app.active].draft.is_empty());
        let _ = app.update(Msg::Select(0));
        assert_eq!(app.store.chats[app.active].draft, "Un brouillon");
        let _ = app.update(Msg::Rename);
        let _ = app.update(Msg::Title("Notes".into()));
        let _ = app.update(Msg::SaveTitle);
        assert_eq!(app.store.chats[0].title, "Notes");
        let _ = app.update(Msg::Search("BROUILLON".into()));
        assert!(app.matches(&app.store.chats[0]));
        let _ = app.update(Msg::Delete);
        let _ = app.update(Msg::Cancel);
        let _ = app.update(Msg::ConfirmDelete);
        assert_eq!(app.store.chats.len(), 2);
        let _ = app.update(Msg::Delete);
        let _ = app.update(Msg::ConfirmDelete);
        assert_eq!(app.store.chats.len(), 1);
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn cancelled_or_failed_retries_never_remove_the_old_answer() {
        let mut app = session();
        app.store.settings.model = MODEL.into();
        let _ = app.update(Msg::Draft("Question".into()));
        let _ = app.update(Msg::Send);
        let _ = app.update(Msg::Done(app.generation, Ok("Original".into())));
        let _ = app.update(Msg::Retry);
        let cancelled = app.generation;
        let _ = app.update(Msg::Stop);
        let _ = app.update(Msg::Retry);
        let _ = app.update(Msg::Done(cancelled, Ok("Trop tard".into())));
        assert!(app.busy);
        let _ = app.update(Msg::Done(app.generation, Err("Échec".into())));
        assert_eq!(app.store.chats[0].messages[1].content, "Original");
        let _ = app.update(Msg::Retry);
        let _ = app.update(Msg::Done(app.generation, Ok("Nouvelle".into())));
        assert_eq!(app.store.chats[0].messages.len(), 2);
        assert_eq!(app.store.chats[0].messages[1].content, "Nouvelle");
    }

    #[cfg(not(feature = "embedded-model"))]
    #[test]
    fn public_build_has_no_inference_and_keeps_drafts() {
        let mut app = session();
        let _ = app.update(Msg::Draft("Brouillon à préserver".into()));
        let _ = app.update(Msg::Send);
        assert_eq!(app.status, MODEL_UNAVAILABLE);
        assert!(!app.busy);
        assert!(app.store.chats[0].messages.is_empty());
        assert_eq!(app.store.chats[0].draft, "Brouillon à préserver");
        let models = iced::futures::executor::block_on(list_models("http://127.0.0.1:9".into()));
        assert_eq!(models, Err(MODEL_UNAVAILABLE.into()));
    }

    #[test]
    fn legacy_store_is_preserved_and_corrupt_file_does_not_fall_back() {
        let dir = std::env::temp_dir().join(format!("loom-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let legacy = dir.join("studio-v04.json");
        let data = r#"{"settings":{"model":"demo","endpoint":"http://localhost","instruction":""},
            "chats":[{"title":"Archive","messages":[]}]}"#;
        fs::write(&legacy, data).unwrap();
        let mut store = read_store(&dir).unwrap();
        assert_eq!(store.chats[0].title, "Archive");
        write_store(&dir, &store).unwrap();
        store.chats[0].draft = "Texte".into();
        write_store(&dir, &store).unwrap();
        assert_eq!(read_store(&dir).unwrap().chats[0].draft, "Texte");
        assert_eq!(fs::read_to_string(&legacy).unwrap(), data);
        fs::write(dir.join(FILE_NAME), "{").unwrap();
        assert!(read_store(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn genuine_reply_through_request_and_done() {
        let p =
            std::env::temp_dir().join(format!("loom06-native-test-{}.json", std::process::id()));
        if p.exists() {
            std::fs::remove_file(&p).unwrap();
        }
        write_self_test(&p).unwrap();
        let data = std::fs::read(&p).unwrap();
        assert!(write_self_test(&p).is_err());
        assert_eq!(std::fs::read(&p).unwrap(), data);
        let report: serde_json::Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(report["backend"], "embedded-rust-cpu");
        assert_eq!(report["gui_messages"], 2);
        std::fs::remove_file(&p).unwrap();
    }
}

#[cfg(test)]
mod contract_tests;
