use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::Duration;

use eframe::egui;
#[cfg(unix)]
use meais_core::gui_control::{endpoint_path, socket_path};
use meais_core::gui_control::{
    parse_request, read_message, remove_endpoint, write_endpoint, write_response, ControlEndpoint,
    ControlRequest, ControlResponse,
};
use meais_core::MeaisPaths;
use serde::Serialize;
use serde_json::{json, Value};

use meais_books::audiobook::voice_training::dataset_needs_preparation;
use meais_core::mdl::SuiteCatalog;

use crate::commands::AppAction;
use crate::i18n::Language;
use crate::setup_wizard::WizardExample;
use crate::shell::MeaisApp;
use crate::state::{AppState, BooksMode, LoraStudioTab, Overlay, StudioTab};
use crate::ui::{JobProgress, ToastKind};

pub struct PendingControl {
    pub request: ControlRequest,
    pub reply: SyncSender<ControlResponse>,
}

pub struct ControlServer {
    paths: MeaisPaths,
    pid: u32,
}

impl ControlServer {
    pub fn start(
        paths: MeaisPaths,
        ctx: egui::Context,
    ) -> io::Result<(Self, Receiver<PendingControl>)> {
        let (sender, receiver) = mpsc::channel::<PendingControl>();
        let pid = std::process::id();
        start_listener(&paths, sender, ctx)?;
        Ok((Self { paths, pid }, receiver))
    }
}

impl Drop for ControlServer {
    fn drop(&mut self) {
        remove_endpoint(&self.paths, self.pid);
        #[cfg(unix)]
        let _ = std::fs::remove_file(socket_path(&self.paths));
    }
}

#[cfg(unix)]
fn start_listener(
    paths: &MeaisPaths,
    sender: mpsc::Sender<PendingControl>,
    ctx: egui::Context,
) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};

    paths.ensure_dirs().map_err(io::Error::other)?;
    let socket = socket_path(paths);
    if socket.exists() {
        match UnixStream::connect(&socket) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!("another MEAIS GUI is using {}", socket.display()),
                ));
            }
            Err(_) => {
                let _ = std::fs::remove_file(&socket);
                let _ = std::fs::remove_file(endpoint_path(paths));
            }
        }
    }
    let listener = UnixListener::bind(&socket)?;
    std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o600))?;
    let endpoint = ControlEndpoint::local(paths);
    if let Err(error) = write_endpoint(paths, &endpoint) {
        let _ = std::fs::remove_file(&socket);
        return Err(error);
    }
    std::thread::Builder::new()
        .name("meais-gui-control".into())
        .spawn(move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(stream) => {
                        let sender = sender.clone();
                        let ctx = ctx.clone();
                        let _ = std::thread::Builder::new()
                            .name("meais-gui-request".into())
                            .spawn(move || serve_unix(stream, sender, ctx));
                    }
                    Err(error) => {
                        tracing::warn!(%error, "GUI control connection failed");
                    }
                }
            }
        })?;
    Ok(())
}

#[cfg(unix)]
fn serve_unix(
    mut stream: std::os::unix::net::UnixStream,
    sender: mpsc::Sender<PendingControl>,
    ctx: egui::Context,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let response = match read_message(&stream) {
        Ok(line) => match parse_request(&line) {
            Ok(request) => forward_request(request, sender, ctx),
            Err(error) => ControlResponse::error(error),
        },
        Err(error) => ControlResponse::error(format!("Unable to read control request: {error}")),
    };
    let _ = write_response(&mut stream, &response);
}

#[cfg(windows)]
fn start_listener(
    paths: &MeaisPaths,
    sender: mpsc::Sender<PendingControl>,
    ctx: egui::Context,
) -> io::Result<()> {
    use std::net::TcpListener;

    paths.ensure_dirs().map_err(io::Error::other)?;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    let token = format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    );
    let endpoint = ControlEndpoint::loopback(std::process::id(), address.port(), token.clone());
    write_endpoint(paths, &endpoint)?;
    std::thread::Builder::new()
        .name("meais-gui-control".into())
        .spawn(move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(stream) => {
                        let sender = sender.clone();
                        let ctx = ctx.clone();
                        let token = token.clone();
                        let _ = std::thread::Builder::new()
                            .name("meais-gui-request".into())
                            .spawn(move || serve_tcp(stream, sender, ctx, token));
                    }
                    Err(error) => tracing::warn!(%error, "GUI control connection failed"),
                }
            }
        })?;
    Ok(())
}

#[cfg(windows)]
fn serve_tcp(
    mut stream: std::net::TcpStream,
    sender: mpsc::Sender<PendingControl>,
    ctx: egui::Context,
    token: String,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let response = match read_message(&stream) {
        Ok(line) => match parse_request(&line) {
            Ok(request) if request.token.as_deref() == Some(token.as_str()) => {
                forward_request(request, sender, ctx)
            }
            Ok(_) => ControlResponse::error("Invalid GUI control token"),
            Err(error) => ControlResponse::error(error),
        },
        Err(error) => ControlResponse::error(format!("Unable to read control request: {error}")),
    };
    let _ = write_response(&mut stream, &response);
}

fn forward_request(
    request: ControlRequest,
    sender: mpsc::Sender<PendingControl>,
    ctx: egui::Context,
) -> ControlResponse {
    let (reply, receiver) = mpsc::sync_channel(1);
    if sender.send(PendingControl { request, reply }).is_err() {
        return ControlResponse::error("The GUI event loop is shutting down");
    }
    ctx.request_repaint();
    match receiver.recv_timeout(Duration::from_secs(25)) {
        Ok(response) => response,
        Err(_) => ControlResponse::error(
            "The GUI did not answer within 25 seconds; screenshots may be unsupported by this backend",
        ),
    }
}

pub fn handle_pending(app: &mut MeaisApp, pending: PendingControl, ctx: &egui::Context) {
    let PendingControl { request, reply } = pending;
    if request.command == "screenshot" {
        request_screenshot(app, request.args, ctx, reply);
        return;
    }
    if request.command == "quit" {
        app.session.clean_shutdown(&mut app.state);
        let _ = reply.send(ControlResponse::success(json!({"quitting": true})));
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        return;
    }
    let response = dispatch_request(app, &request, ctx);
    let _ = reply.send(response);
}

fn dispatch_request(
    app: &mut MeaisApp,
    request: &ControlRequest,
    ctx: &egui::Context,
) -> ControlResponse {
    let result = match request.command.as_str() {
        "open" => open_screen(app, &request.args),
        "status" => Ok(status(app)),
        "actions" => Ok(json!({"actions": ACTION_SPECS})),
        "action" => run_named_action(app, &request.args),
        "notify" => notify(app, &request.args),
        "set" => set_setting(app, &request.args),
        "jobs.list" => Ok(json!({"jobs": app.state.jobs.snapshots()})),
        "jobs.history" => Ok(json!({
            "entries": app.state.jobs.history.clone(),
            "count": app.state.jobs.history.len(),
        })),
        "jobs.history.clear" => app
            .state
            .jobs
            .clear_history()
            .map(|()| json!({"cleared": true}))
            .map_err(|error| error.to_string()),
        "jobs.retry" => string_arg(&request.args, "id").and_then(|id| {
            app.state
                .retry_job(id)
                .map(|new_id| json!({"retried": id, "job_id": new_id}))
        }),
        "jobs.status" => string_arg(&request.args, "id").and_then(|id| {
            app.state
                .jobs
                .snapshot(id)
                .map(|job| json!({"job": job}))
                .ok_or_else(|| format!("Unknown job: {id}"))
        }),
        "jobs.cancel" => string_arg(&request.args, "id").and_then(|id| {
            if app.state.jobs.cancel_by_id(id) {
                Ok(json!({"cancelled": id}))
            } else {
                Err(format!("Job is unknown or not running: {id}"))
            }
        }),
        other => Err(format!("Unknown GUI control command: {other}")),
    };
    ctx.request_repaint();
    match result {
        Ok(data) => ControlResponse::success(data),
        Err(error) => ControlResponse::error(error),
    }
}

fn open_screen(app: &mut MeaisApp, args: &Value) -> Result<Value, String> {
    let screen = string_arg(args, "screen")?;
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty());
    match screen {
        "chat" => {
            reject_path(screen, path)?;
            app.state.select_tab(StudioTab::Chat);
        }
        "books" => {
            app.state.select_tab(StudioTab::Books);
            if let Some(path) = path {
                app.state.books.source_path = path.into();
            }
        }
        "canvas" => {
            app.state.select_tab(StudioTab::CanvasStudio);
            if let Some(path) = path {
                app.state.images.use_canvas_source(PathBuf::from(path));
            }
        }
        "lora-studio" => {
            app.state.select_tab(StudioTab::LoraStudio);
            app.state.images.lora_studio_tab = LoraStudioTab::Image;
            if let Some(path) = path {
                app.state
                    .images
                    .set_lora_studio_dataset_root(PathBuf::from(path));
            }
        }
        "dub-studio" => {
            app.state.select_tab(StudioTab::DubStudio);
            if let Some(path) = path {
                app.state.dubbing.set_input_path(PathBuf::from(path));
            }
        }
        "viewer" => {
            app.state.select_tab(StudioTab::Viewer);
            if let Some(path) = path {
                let path = PathBuf::from(path);
                if path.is_file() {
                    app.state.viewer.open_asset(&path);
                } else {
                    app.state.viewer.open_folder(path);
                }
            }
        }
        "models" => {
            reject_path(screen, path)?;
            app.state.overlay = Some(Overlay::Models);
        }
        "jobs" => {
            reject_path(screen, path)?;
            app.state.overlay = Some(Overlay::JobLog);
        }
        "settings" => {
            reject_path(screen, path)?;
            app.state.overlay = Some(Overlay::Settings);
        }
        "setup-wizard" => {
            reject_path(screen, path)?;
            app.state.open_setup_wizard();
        }
        _ => {
            return Err(format!(
                "Unknown screen `{screen}`; expected chat, books, canvas, lora-studio, dub-studio, viewer, models, jobs, settings, or setup-wizard"
            ));
        }
    }
    Ok(json!({"screen": screen, "path": path}))
}

fn reject_path(screen: &str, path: Option<&str>) -> Result<(), String> {
    if path.is_some() {
        Err(format!("--path is not supported for the {screen} screen"))
    } else {
        Ok(())
    }
}

fn status(app: &MeaisApp) -> Value {
    let state = &app.state;
    let overlay = state.overlay.map(overlay_name);
    let screen = match state.overlay {
        Some(Overlay::Models) => "models",
        Some(Overlay::JobLog) => "jobs",
        Some(Overlay::Settings) => "settings",
        Some(Overlay::SetupWizard) => "setup-wizard",
        _ => tab_name(state.active_tab),
    };
    let toasts = state
        .toasts
        .snapshot()
        .into_iter()
        .map(|toast| {
            json!({
                "id": toast.id,
                "kind": format!("{:?}", toast.kind).to_ascii_lowercase(),
                "text": toast.text,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "pid": std::process::id(),
        "screen": screen,
        "studio": tab_name(state.active_tab),
        "open_panels": {
            "left": !state.sidebar_collapsed,
            "right": !state.right_panel.collapsed,
            "overlay": overlay,
            "viewer_inspector": state.viewer.inspector_open,
        },
        "reduce_motion": state.reduce_motion(),
        "language": state.settings.language.as_str(),
        "autosave": app.session.status(state),
        "setup_wizard": {
            "open": state.overlay == Some(Overlay::SetupWizard),
            "step": state.wizard.step,
            "marker": state.wizard.marker,
            "load_error": state.wizard.load_error,
            "recommendation": state.wizard.recommendation,
            "models": state.wizard.models,
            "ffmpeg_path": state.wizard.ffmpeg_path,
        },
        "toasts": toasts,
        "jobs": state.jobs.snapshots(),
        "job_history_count": state.jobs.history.len(),
        "tabs": tabs_status(state),
        "selected_paths": {
            "chat_session": state.chat.selected_session,
            "books_source": state.books.source_path,
            "books_project": state.books.plot_path,
            "canvas_source": state.images.job.source_image,
            "lora_studio_dataset": state.images.training.dataset_root,
            "lora_studio_output": state.images.training.output_directory,
            "dub_studio_input": state.dubbing.input_path,
            "dub_studio_output": state.dubbing.output_path,
            "dub_studio_checkpoint": state.dubbing.checkpoint_path,
            "viewer_folder": state.viewer.folder_path,
            "viewer_image": state.viewer.selected_path(),
            "models_directory": state.paths.models(),
        }
    })
}

fn tab_name(tab: StudioTab) -> &'static str {
    match tab {
        StudioTab::Chat => "chat",
        StudioTab::Books => "books",
        StudioTab::CanvasStudio => "canvas",
        StudioTab::LoraStudio => "lora-studio",
        StudioTab::DubStudio => "dub-studio",
        StudioTab::Viewer => "viewer",
    }
}

fn progress_running(progress: Option<&JobProgress>) -> bool {
    progress.is_some_and(JobProgress::is_running)
}

fn progress_id(progress: Option<&JobProgress>) -> Option<&str> {
    progress.map(|progress| progress.id.as_str())
}

fn tabs_status(state: &AppState) -> Value {
    let books = &state.books;
    let chapter = books.selected_chapter();
    let voice_running = progress_running(state.jobs.voice.progress.as_ref());
    let books_running = state.jobs.books.is_running();
    let dubbing_running = state
        .jobs
        .dubbing
        .progress
        .as_ref()
        .is_some_and(JobProgress::is_running);
    let voice_lora_active = state.active_tab == StudioTab::LoraStudio
        && state.images.lora_studio_tab == LoraStudioTab::Voice;
    let lora_studio_tab = match state.images.lora_studio_tab {
        LoraStudioTab::Image => "image-lora",
        LoraStudioTab::Voice => "voice-lora",
    };
    let active_downloads = state
        .jobs
        .downloads
        .values()
        .filter(|download| download.progress.is_running())
        .count();

    json!({
        "chat": {
            "active": state.active_tab == StudioTab::Chat,
            "session_id": state.chat.selected_session,
            "session_title": state.chat.session.as_ref().map(|session| &session.metadata.title),
            "composer_chars": state.chat.composer.chars().count(),
            "generating": state.chat.generating,
            "sidecar_status": format!("{:?}", state.chat.sidecar_status),
            "model_id": state.chat.session.as_ref().map(|session| &session.metadata.model_id),
            "notice": state.chat.notice,
        },
        "images": {
            "active": state.active_tab == StudioTab::CanvasStudio,
            "base_model_id": state.images.job.base_model_id,
            "gallery_count": state.images.gallery.len(),
            "dataset_root": state.images.training.dataset_root,
            "output_dir": state.images.training.output_directory,
            "has_dataset": state.images.dataset.is_some(),
            "dataset_scanning": state.images.dataset_scanning,
            "lora_running": progress_running(state.jobs.lora.progress.as_ref()),
            "notice": state.images.notice,
        },
        "lora-studio": {
            "active": state.active_tab == StudioTab::LoraStudio,
            "subtab": lora_studio_tab,
            "dataset_root": state.images.training.dataset_root,
            "output_dir": state.images.training.output_directory,
            "dataset_images": state.images.dataset.as_ref().map(|dataset| dataset.entries.len()),
            "lora_running": progress_running(state.jobs.lora.progress.as_ref()),
            "notice": state.images.notice,
        },
        "books": {
            "active": state.active_tab == StudioTab::Books && state.overlay.is_none(),
            "mode": books.mode,
            "has_book": books.book.is_some(),
            "book_title": books.book.as_ref().map(|book| &book.metadata.title),
            "chapters": books.book.as_ref().map_or(0, |book| book.chapters.len()),
            "selected_chapter": books.selected_chapter,
            "chapter_id": chapter.map(|chapter| chapter.id),
            "chapter_title": chapter.map(|chapter| &chapter.title),
            "selected_voice": books.selected_voice,
            "voices_count": books.voices.len(),
            "narration_queue_len": books.narration_queue.len(),
            "audiobook_output": books.audiobook_output,
            "audiobook_format": books.audiobook_format.extension(),
            "running": books_running,
            "job_id": progress_id(state.jobs.books.progress.as_ref()),
            "notice": books.notice,
        },
        "voice-lora": {
            "active": voice_lora_active && state.overlay.is_none(),
            "voice_name": state.voices.config.voice_name,
            "dataset_dir": state.voices.config.dataset_dir,
            "dataset_exists": state.voices.config.dataset_dir.exists(),
            "needs_preparation": dataset_needs_preparation(&state.voices.config.dataset_dir)
                || state.voices.config.dataset_dir.is_file(),
            "clips": state.voices.clips.len(),
            "preparing": state.voices.preparing,
            "scanning": state.voices.scanning,
            "running": voice_running,
            "job_id": progress_id(state.jobs.voice.progress.as_ref()),
            "has_plan": state.voices.plan.is_some(),
            "error": state.voices.error,
            "notice": state.voices.notice,
        },
        "dub-studio": {
            "active": state.active_tab == StudioTab::DubStudio,
            "input_path": state.dubbing.input_path,
            "output_path": state.dubbing.output_path,
            "source_language": state.dubbing.source_language,
            "target_language": state.dubbing.target_language,
            "has_job": state.dubbing.state.is_some(),
            "checkpoint_path": state.dubbing.checkpoint_path,
            "next_stage": state.dubbing.resume_stage().map(|stage| format!("{stage:?}")),
            "running": dubbing_running,
            "job_id": progress_id(state.jobs.dubbing.progress.as_ref()),
            "notice": state.dubbing.notice,
        },
        "models": {
            "open": state.overlay == Some(Overlay::Models),
            "installed_count": state.models.installed.len(),
            "installed_ids": state.models.installed.iter().map(|model| &model.descriptor.id).collect::<Vec<_>>(),
            "selected": state.models.selected,
            "bundled_catalog_count": state.models.bundled_catalog.as_ref().map(|catalog| catalog.models.len()),
            "has_signed_catalog": state.models.catalog.is_some(),
            "resolving_downloads": state.models.bundled_downloads_running(),
            "active_downloads": active_downloads,
            "notice": state.models.notice,
        },
    })
}

fn overlay_name(overlay: Overlay) -> &'static str {
    match overlay {
        Overlay::Models => "models",
        Overlay::JobLog => "jobs",
        Overlay::Settings => "settings",
        Overlay::About => "about",
        Overlay::CommandPalette => "command-palette",
        Overlay::Shortcuts => "shortcuts",
        Overlay::SetupWizard => "setup-wizard",
    }
}

#[derive(Debug, Serialize)]
pub struct ActionSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub description: &'static str,
}

pub const ACTION_SPECS: &[ActionSpec] = &[
    ActionSpec {
        name: "new-chat",
        usage: "new-chat",
        description: "Create and select a new chat",
    },
    ActionSpec {
        name: "toggle-left-panel",
        usage: "toggle-left-panel",
        description: "Toggle the navigation sidebar",
    },
    ActionSpec {
        name: "toggle-right-panel",
        usage: "toggle-right-panel",
        description: "Toggle the setup guide",
    },
    ActionSpec {
        name: "open-command-palette",
        usage: "open-command-palette",
        description: "Open the command palette",
    },
    ActionSpec {
        name: "show-shortcuts",
        usage: "show-shortcuts",
        description: "Show keyboard shortcuts",
    },
    ActionSpec {
        name: "export-project",
        usage: "export-project [path]",
        description: "Export finished project outputs as one ZIP archive",
    },
    ActionSpec {
        name: "retry-job",
        usage: "retry-job <id>",
        description: "Retry a saved job with its original parameters and current validation",
    },
    ActionSpec {
        name: "cancel-job",
        usage: "cancel-job <id>",
        description: "Cancel a running GUI job",
    },
    ActionSpec {
        name: "validate-lora-studio",
        usage: "validate-lora-studio",
        description: "Validate LoRA Studio training settings",
    },
    ActionSpec {
        name: "start-training",
        usage: "start-training",
        description: "Start image LoRA training in LoRA Studio after the button's validation",
    },
    ActionSpec {
        name: "start-voice-training",
        usage: "start-voice-training",
        description:
            "Start voice training on the Voice LoRA tab, auto-preparing the dataset if needed",
    },
    ActionSpec {
        name: "start-narration",
        usage: "start-narration",
        description:
            "Queue audiobook narration for the selected chapter in the current Books project",
    },
    ActionSpec {
        name: "export-audiobook",
        usage: "export-audiobook",
        description: "Assemble and export the narrated audiobook for the current Books project",
    },
    ActionSpec {
        name: "start-dubbing",
        usage: "start-dubbing",
        description: "Start movie dubbing with the current Dub Studio tab inputs",
    },
    ActionSpec {
        name: "refresh-models",
        usage: "refresh-models",
        description: "Refresh the installed models list in the Models panel",
    },
    ActionSpec {
        name: "download-model",
        usage: "download-model <model-id>",
        description: "Queue a verified download for a bundled catalog model in the Models tab",
    },
    ActionSpec {
        name: "send-chat",
        usage: "send-chat <text>",
        description: "Send text through the live chat composer",
    },
    ActionSpec {
        name: "select-image",
        usage: "select-image <path>",
        description: "Open an image in Viewer",
    },
    ActionSpec {
        name: "toggle-language",
        usage: "toggle-language",
        description: "Switch the GUI language between English and Russian",
    },
    ActionSpec {
        name: "dismiss-toasts",
        usage: "dismiss-toasts",
        description: "Dismiss all visible notifications",
    },
    ActionSpec {
        name: "save-session",
        usage: "save-session",
        description: "Atomically save the current workspace session",
    },
    ActionSpec {
        name: "restore-session",
        usage: "restore-session",
        description: "Restore the saved workspace session when no jobs are running",
    },
    ActionSpec {
        name: "discard-restore",
        usage: "discard-restore",
        description: "Discard the saved session and its backup",
    },
    ActionSpec {
        name: "open-setup-wizard",
        usage: "open-setup-wizard",
        description: "Open the first-run setup wizard",
    },
    ActionSpec {
        name: "wizard-next",
        usage: "wizard-next",
        description: "Advance to the next setup wizard step",
    },
    ActionSpec {
        name: "wizard-back",
        usage: "wizard-back",
        description: "Return to the previous setup wizard step",
    },
    ActionSpec {
        name: "wizard-skip",
        usage: "wizard-skip",
        description: "Skip setup and persist the first-run marker",
    },
    ActionSpec {
        name: "wizard-finish",
        usage: "wizard-finish",
        description: "Finish setup and persist the completion marker",
    },
    ActionSpec {
        name: "wizard-download-ffmpeg",
        usage: "wizard-download-ffmpeg",
        description: "Confirm and queue the ffmpeg background installation",
    },
    ActionSpec {
        name: "wizard-download-model",
        usage: "wizard-download-model <model-id>",
        description: "Confirm and queue verified files for a model in the setup plan",
    },
    ActionSpec {
        name: "wizard-example",
        usage: "wizard-example <chat|books|canvas|lora-studio|dub-studio|viewer>",
        description: "Finish setup and open a safe local example",
    },
];

pub const ACTION_REGISTRY: &[ActionSpec] = ACTION_SPECS;

#[derive(Debug, PartialEq, Eq)]
enum NamedAction {
    App(AppAction),
    CommandPalette,
    ExportProject(Option<PathBuf>),
    RetryJob(String),
    CancelJob(String),
    ValidateLoraStudio,
    StartTraining,
    StartVoiceTraining,
    StartNarration,
    ExportAudiobook,
    StartDubbing,
    RefreshModels,
    DownloadModel(String),
    SendChat(String),
    SelectImage(PathBuf),
    DismissToasts,
    ToggleLanguage,
    SaveSession,
    RestoreSession,
    DiscardRestore,
    OpenSetupWizard,
    WizardNext,
    WizardBack,
    WizardSkip,
    WizardFinish,
    WizardDownloadFfmpeg,
    WizardDownloadModel(String),
    WizardExample(WizardExample),
}

fn parse_action(name: &str, args: &[String]) -> Result<NamedAction, String> {
    let no_args = |action| {
        if args.is_empty() {
            Ok(action)
        } else {
            Err(format!("Action `{name}` does not accept arguments"))
        }
    };
    match name {
        "new-chat" => no_args(NamedAction::App(AppAction::NewChat)),
        "toggle-left-panel" => no_args(NamedAction::App(AppAction::ToggleSidebar)),
        "toggle-right-panel" => no_args(NamedAction::App(AppAction::ToggleSetupGuide)),
        "open-command-palette" => no_args(NamedAction::CommandPalette),
        "export-project" => match args {
            [] => Ok(NamedAction::ExportProject(None)),
            [path] if !path.is_empty() => Ok(NamedAction::ExportProject(Some(PathBuf::from(path)))),
            _ => Err("Action `export-project` accepts at most one non-empty path".into()),
        },
        "show-shortcuts" => no_args(NamedAction::App(AppAction::ShowShortcuts)),
        "validate-lora-studio" => no_args(NamedAction::ValidateLoraStudio),
        "start-training" => no_args(NamedAction::StartTraining),
        "start-voice-training" => no_args(NamedAction::StartVoiceTraining),
        "start-narration" => no_args(NamedAction::StartNarration),
        "export-audiobook" => no_args(NamedAction::ExportAudiobook),
        "start-dubbing" => no_args(NamedAction::StartDubbing),
        "refresh-models" => no_args(NamedAction::RefreshModels),
        "download-model" => {
            let model_id = one_arg(name, args)?;
            if model_id.trim().is_empty() {
                Err("Action `download-model` requires a non-blank model-id".into())
            } else {
                Ok(NamedAction::DownloadModel(model_id.into()))
            }
        }
        "dismiss-toasts" => no_args(NamedAction::DismissToasts),
        "toggle-language" => no_args(NamedAction::ToggleLanguage),
        "save-session" => no_args(NamedAction::SaveSession),
        "restore-session" => no_args(NamedAction::RestoreSession),
        "discard-restore" => no_args(NamedAction::DiscardRestore),
        "open-setup-wizard" => no_args(NamedAction::OpenSetupWizard),
        "wizard-next" => no_args(NamedAction::WizardNext),
        "wizard-back" => no_args(NamedAction::WizardBack),
        "wizard-skip" => no_args(NamedAction::WizardSkip),
        "wizard-finish" => no_args(NamedAction::WizardFinish),
        "wizard-download-ffmpeg" => no_args(NamedAction::WizardDownloadFfmpeg),
        "wizard-download-model" => {
            one_arg(name, args).map(|model_id| NamedAction::WizardDownloadModel(model_id.into()))
        }
        "wizard-example" => one_arg(name, args)
            .and_then(WizardExample::parse)
            .map(NamedAction::WizardExample),
        "retry-job" => one_arg(name, args).map(|id| NamedAction::RetryJob(id.into())),
        "cancel-job" => one_arg(name, args).map(|id| NamedAction::CancelJob(id.into())),
        "send-chat" => one_arg(name, args).map(|text| NamedAction::SendChat(text.into())),
        "select-image" => one_arg(name, args).map(|path| NamedAction::SelectImage(path.into())),
        _ => Err(format!(
            "Unknown action `{name}`; run `meais gui actions` to list actions"
        )),
    }
}

fn one_arg<'a>(name: &str, args: &'a [String]) -> Result<&'a str, String> {
    if args.len() == 1 && !args[0].is_empty() {
        Ok(&args[0])
    } else {
        Err(format!(
            "Action `{name}` requires exactly one non-empty argument"
        ))
    }
}

fn run_named_action(app: &mut MeaisApp, args: &Value) -> Result<Value, String> {
    let name = string_arg(args, "name")?;
    let raw_args = args
        .get("args")
        .and_then(Value::as_array)
        .ok_or_else(|| "action args must be an array".to_owned())?
        .iter()
        .map(|arg| {
            arg.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "action arguments must be strings".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    match parse_action(name, &raw_args)? {
        NamedAction::App(action) => {
            app.state.run_action(action);
            Ok(json!({"action": name}))
        }
        NamedAction::CommandPalette => {
            app.state.open_command_palette();
            Ok(json!({"action": name}))
        }
        NamedAction::ExportProject(output) => {
            let job_id = app.state.start_project_export(output)?;
            Ok(json!({"action": name, "job_id": job_id}))
        }
        NamedAction::RetryJob(id) => {
            let job_id = app.state.retry_job(&id)?;
            Ok(json!({"action": name, "retried": id, "job_id": job_id}))
        }
        NamedAction::CancelJob(id) => {
            if app.state.jobs.cancel_by_id(&id) {
                Ok(json!({"action": name, "cancelled": id}))
            } else {
                Err(format!("Job is unknown or not running: {id}"))
            }
        }
        NamedAction::ValidateLoraStudio => {
            app.state.images.validate_training();
            let rows = meais_images::forge::forge_validation_rows(
                &app.state.images.training,
                &app.state.images.likeness,
                app.state.images.dataset.as_ref(),
                app.state.images.validation_attempted,
            );
            Ok(json!({"action": name, "checks": rows}))
        }
        NamedAction::StartTraining => {
            let id = app.state.start_lora_training()?;
            Ok(json!({"action": name, "job_id": id}))
        }
        NamedAction::StartVoiceTraining => start_voice_training(&mut app.state, name),
        NamedAction::StartNarration => start_narration(&mut app.state, name),
        NamedAction::ExportAudiobook => export_audiobook(&mut app.state, name),
        NamedAction::StartDubbing => start_dubbing(&mut app.state, name),
        NamedAction::RefreshModels => refresh_models(&mut app.state, name),
        NamedAction::DownloadModel(model_id) => download_model(&mut app.state, name, &model_id),
        NamedAction::SendChat(text) => {
            app.state.select_tab(StudioTab::Chat);
            app.state.chat.composer = text.clone();
            app.state.chat.begin_send(&app.state.chat_store);
            if app.state.chat.pending_send.is_some() {
                Ok(json!({
                    "action": name,
                    "session_id": app.state.chat.selected_session,
                    "accepted": true,
                }))
            } else {
                Err(app
                    .state
                    .chat
                    .notice
                    .clone()
                    .unwrap_or_else(|| "Chat message was not accepted".into()))
            }
        }
        NamedAction::SelectImage(path) => {
            if !path.is_file() {
                return Err(format!(
                    "Image does not exist or is not a file: {}",
                    path.display()
                ));
            }
            app.state.viewer.open_asset(&path);
            app.state.select_tab(StudioTab::Viewer);
            Ok(json!({"action": name, "path": path}))
        }
        NamedAction::DismissToasts => {
            app.state.toasts.clear();
            Ok(json!({"action": name}))
        }
        NamedAction::ToggleLanguage => {
            app.state.settings.language = app.state.settings.language.toggled();
            Ok(json!({
                "action": name,
                "language": app.state.settings.language.as_str(),
            }))
        }
        NamedAction::SaveSession => {
            let data = app
                .session
                .save_now(&mut app.state)
                .map_err(|error| error.to_string())?;
            Ok(json!({"action": name, "session": data}))
        }
        NamedAction::RestoreSession => {
            if app.state.jobs.has_running_jobs() {
                return Err("Wait for running jobs to finish before restoring a session".into());
            }
            let data = app.session.restore_now(&mut app.state)?;
            Ok(json!({"action": name, "session": data}))
        }
        NamedAction::DiscardRestore => {
            let data = app.session.discard(&mut app.state)?;
            Ok(json!({"action": name, "session": data}))
        }
        NamedAction::OpenSetupWizard => {
            app.state.open_setup_wizard();
            Ok(json!({"action": name, "step": app.state.wizard.step}))
        }
        NamedAction::WizardNext => {
            app.state.wizard_next();
            Ok(json!({"action": name, "step": app.state.wizard.step}))
        }
        NamedAction::WizardBack => {
            app.state.wizard_back();
            Ok(json!({"action": name, "step": app.state.wizard.step}))
        }
        NamedAction::WizardSkip => {
            app.state
                .skip_setup_wizard()
                .map_err(|error| error.to_string())?;
            Ok(json!({"action": name, "skipped": true}))
        }
        NamedAction::WizardFinish => {
            app.state
                .finish_setup_wizard()
                .map_err(|error| error.to_string())?;
            Ok(json!({"action": name, "completed": true}))
        }
        NamedAction::WizardDownloadFfmpeg => {
            let id = app.state.confirm_wizard_ffmpeg_download()?;
            Ok(json!({"action": name, "job_id": id}))
        }
        NamedAction::WizardDownloadModel(model_id) => {
            let ids = app.state.confirm_wizard_model_download(&model_id)?;
            Ok(json!({"action": name, "model_id": model_id, "job_ids": ids}))
        }
        NamedAction::WizardExample(example) => {
            app.state.open_wizard_example(example)?;
            Ok(json!({"action": name, "example": example.as_str(), "screen": example.as_str()}))
        }
    }
}

fn fail_with_voice_error(state: &mut AppState, message: String) -> Result<Value, String> {
    state.voices.error = Some(message.clone());
    Err(message)
}

fn start_voice_training(state: &mut AppState, name: &str) -> Result<Value, String> {
    state.select_tab(StudioTab::LoraStudio);
    state.images.lora_studio_tab = LoraStudioTab::Voice;
    if progress_running(state.jobs.voice.progress.as_ref()) {
        return fail_with_voice_error(state, "Voice training is already running".into());
    }
    if state.voices.preparing {
        return fail_with_voice_error(
            state,
            "Wait for voice dataset preparation to finish before starting voice training".into(),
        );
    }
    if state.voices.config.voice_name.trim().is_empty() {
        return fail_with_voice_error(
            state,
            "Voice training requires a voice name in the Voice LoRA tab".into(),
        );
    }
    if state.voices.config.dataset_dir.as_os_str().is_empty() {
        return fail_with_voice_error(
            state,
            "Voice training requires a dataset folder or audio file in the Voice LoRA tab".into(),
        );
    }
    if !state.voices.config.dataset_dir.exists() {
        return fail_with_voice_error(
            state,
            format!(
                "Voice dataset path does not exist: {}",
                state.voices.config.dataset_dir.display()
            ),
        );
    }
    if let Err(error) = state.voices.config.validate() {
        return fail_with_voice_error(state, error.to_string());
    }
    let config = state.voices.config.clone();
    let needs_preparation =
        dataset_needs_preparation(&config.dataset_dir) || config.dataset_dir.is_file();
    let output_root = state.paths.state().join("voice-training");
    if let Err(error) = state.jobs.start_voice(config.clone(), output_root) {
        return fail_with_voice_error(state, error);
    }
    state.voices.error = None;
    Ok(json!({
        "action": name,
        "job_id": progress_id(state.jobs.voice.progress.as_ref()),
        "voice_name": config.voice_name,
        "dataset": config.dataset_dir,
        "preparing_dataset": needs_preparation,
    }))
}

fn start_narration(state: &mut AppState, name: &str) -> Result<Value, String> {
    state.select_tab(StudioTab::Books);
    state.books.mode = BooksMode::Audiobook;
    if state.jobs.books.is_running() {
        return Err("A Books narration or assembly job is already running".into());
    }
    if state.books.selected_voice.is_none() {
        return Err("Create a voice profile before queuing narration".into());
    }
    let Some(chapter) = state.books.selected_chapter() else {
        return Err("Load a book and select a chapter before narration".into());
    };
    let chapter_id = chapter.id;
    state.books.start_queue_chapter(&mut state.jobs);
    if state.jobs.books.is_running() {
        Ok(json!({
            "action": name,
            "job_id": progress_id(state.jobs.books.progress.as_ref()),
            "chapter_id": chapter_id,
            "segments": state.books.narration_queue.len(),
            "notice": state.books.notice,
        }))
    } else {
        Err(state
            .books
            .notice
            .clone()
            .unwrap_or_else(|| "Narration was not queued".into()))
    }
}

fn export_audiobook(state: &mut AppState, name: &str) -> Result<Value, String> {
    state.select_tab(StudioTab::Books);
    state.books.mode = BooksMode::Audiobook;
    if state.jobs.books.is_running() {
        return Err("A Books narration or assembly job is already running".into());
    }
    let Some(book) = &state.books.book else {
        return Err("Load a book before assembling the audiobook".into());
    };
    if book.chapters.is_empty() {
        return Err("The book has no chapters".into());
    }
    if book.chapters.iter().any(|chapter| chapter.audio.is_none()) {
        return Err("Narrate every chapter before assembling the audiobook".into());
    }
    state.books.start_assembly(&mut state.jobs);
    if state.jobs.books.is_running() {
        Ok(json!({
            "action": name,
            "job_id": progress_id(state.jobs.books.progress.as_ref()),
            "output": state.books.audiobook_output,
            "format": state.books.audiobook_format.extension(),
            "notice": state.books.notice,
        }))
    } else {
        Err(state
            .books
            .notice
            .clone()
            .unwrap_or_else(|| "Audiobook export was not queued".into()))
    }
}

fn start_dubbing(state: &mut AppState, name: &str) -> Result<Value, String> {
    state.select_tab(StudioTab::DubStudio);
    let job_id = state
        .dubbing
        .start_pipeline(&mut state.jobs)
        .inspect_err(|error| {
            state.dubbing.notice = Some(error.clone());
        })?;
    Ok(json!({"action": name, "job_id": job_id}))
}

fn refresh_models(state: &mut AppState, name: &str) -> Result<Value, String> {
    state.models.refresh(&state.paths);
    state.overlay = Some(Overlay::Models);
    Ok(json!({
        "action": name,
        "installed_count": state.models.installed.len(),
        "selected": state.models.selected,
        "bundled_catalog_count": state.models.bundled_catalog.as_ref().map(|catalog| catalog.models.len()),
    }))
}

fn download_model(state: &mut AppState, name: &str, model_id: &str) -> Result<Value, String> {
    if model_id.trim().is_empty() {
        return Err("Action `download-model` requires a non-blank model-id".into());
    }
    let catalog = SuiteCatalog::bundled().map_err(|error| error.to_string())?;
    if catalog.model(model_id).is_none() {
        return Err(format!(
            "Model is not in the bundled suite catalog: {model_id}"
        ));
    }
    state
        .models
        .download_bundled_model(&state.paths, &mut state.jobs, model_id);
    state.models.selected = Some(model_id.to_owned());
    state.overlay = Some(Overlay::Models);
    Ok(json!({
        "action": name,
        "model_id": model_id,
        "resolving": true,
        "notice": state.models.notice,
    }))
}

fn notify(app: &mut MeaisApp, args: &Value) -> Result<Value, String> {
    let text = string_arg(args, "text")?;
    let error = args.get("error").and_then(Value::as_bool).unwrap_or(false);
    let id = app.state.toasts.push(
        if error {
            ToastKind::Error
        } else {
            ToastKind::Info
        },
        text,
    );
    Ok(json!({"toast_id": id, "error": error}))
}

fn set_setting(app: &mut MeaisApp, args: &Value) -> Result<Value, String> {
    let setting = string_arg(args, "setting")?;
    let value = string_arg(args, "value")?;
    match setting {
        "reduce-motion" => {
            let reduced = parse_bool(value)?;
            app.state.set_reduce_motion(reduced);
        }
        "left-panel" => app.state.sidebar_collapsed = !parse_open(value)?,
        "right-panel" => app.state.set_right_panel_collapsed(!parse_open(value)?),
        "language" => app.state.settings.language = Language::parse(value)?,
        "autosave" => app.state.settings.autosave_enabled = parse_bool(value)?,
        "autosave-interval" => {
            app.state.settings.autosave_interval_seconds = parse_autosave_interval(value)?;
        }
        _ => {
            return Err(format!(
                "Unknown setting `{setting}`; expected reduce-motion, language, left-panel, right-panel, autosave, or autosave-interval"
            ));
        }
    }
    Ok(json!({"setting": setting, "value": value}))
}

fn parse_bool(value: &str) -> Result<bool, String> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!("Expected true or false, got `{value}`")),
    }
}

fn parse_autosave_interval(value: &str) -> Result<u64, String> {
    let seconds = value
        .parse::<u64>()
        .map_err(|error| format!("Expected an autosave interval in seconds: {error}"))?;
    if (5..=3_600).contains(&seconds) {
        Ok(seconds)
    } else {
        Err("Autosave interval must be between 5 and 3600 seconds".into())
    }
}

fn parse_open(value: &str) -> Result<bool, String> {
    match value {
        "open" => Ok(true),
        "closed" => Ok(false),
        _ => Err(format!("Expected open or closed, got `{value}`")),
    }
}

fn string_arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("Missing or empty string argument: {key}"))
}

fn request_screenshot(
    _app: &mut MeaisApp,
    args: Value,
    ctx: &egui::Context,
    reply: SyncSender<ControlResponse>,
) {
    let path = match string_arg(&args, "path") {
        Ok(path) => PathBuf::from(path),
        Err(error) => {
            let _ = reply.send(ControlResponse::error(error));
            return;
        }
    };
    ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaintWhileHidden);
    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
        egui::ScreenshotCallback::new(move |image| {
            let response = save_screenshot(&path, &image)
                .map(ControlResponse::success)
                .unwrap_or_else(ControlResponse::error);
            let _ = reply.send(response);
        }),
    ));
    ctx.request_repaint();
}

fn save_screenshot(path: &PathBuf, image: &egui::ColorImage) -> Result<Value, String> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("creating {}: {error}", parent.display()))?;
    }
    let width = u32::try_from(image.width()).map_err(|_| "Screenshot width is too large")?;
    let height = u32::try_from(image.height()).map_err(|_| "Screenshot height is too large")?;
    let bytes = image
        .pixels()
        .iter()
        .flat_map(|pixel| pixel.to_array())
        .collect::<Vec<_>>();
    let buffer = image::RgbaImage::from_raw(width, height, bytes)
        .ok_or_else(|| "The GUI returned an invalid screenshot buffer".to_owned())?;
    buffer
        .save_with_format(path, image::ImageFormat::Png)
        .map_err(|error| format!("saving screenshot {}: {error}", path.display()))?;
    Ok(json!({"path": path, "width": width, "height": height}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_entries_parse_with_their_documented_arity() {
        for spec in ACTION_SPECS {
            let args = match spec.name {
                "retry-job" | "cancel-job" => vec!["job-id".into()],
                "send-chat" => vec!["hello".into()],
                "select-image" => vec!["image.png".into()],
                "wizard-download-model" | "download-model" => vec!["z-image-turbo".into()],
                "wizard-example" => vec!["chat".into()],
                _ => Vec::new(),
            };
            parse_action(spec.name, &args).expect("registered action should parse");
        }
        assert!(parse_action("missing", &[]).is_err());
        assert!(parse_action("new-chat", &["unexpected".into()]).is_err());
        assert_eq!(
            parse_action("export-project", &[]).expect("default export path"),
            NamedAction::ExportProject(None)
        );
        assert_eq!(
            parse_action("export-project", &["project.zip".into()]).expect("explicit export path"),
            NamedAction::ExportProject(Some(PathBuf::from("project.zip")))
        );
        assert!(parse_action("export-project", &["one.zip".into(), "two.zip".into()]).is_err());
        assert_eq!(
            parse_action("send-chat", &[]).expect_err("text is required"),
            "Action `send-chat` requires exactly one non-empty argument"
        );
    }

    #[test]
    fn new_live_control_actions_are_registered_and_parse_cleanly() {
        let no_arg_actions = [
            ("start-voice-training", NamedAction::StartVoiceTraining),
            ("start-narration", NamedAction::StartNarration),
            ("export-audiobook", NamedAction::ExportAudiobook),
            ("start-dubbing", NamedAction::StartDubbing),
            ("refresh-models", NamedAction::RefreshModels),
        ];
        for (name, expected) in &no_arg_actions {
            assert!(
                ACTION_SPECS.iter().any(|spec| spec.name == *name),
                "{name} must be listed in ACTION_SPECS"
            );
            assert!(matches!(
                parse_action(name, &[]),
                Ok(ref actual) if actual == expected
            ));
            assert!(parse_action(name, &["unexpected".into()]).is_err());
        }
        assert!(ACTION_SPECS.iter().any(|spec| {
            spec.name == "download-model" && spec.usage == "download-model <model-id>"
        }));
        assert_eq!(
            parse_action("download-model", &["mirror-qwen3-asr-0.6b".into()]),
            Ok(NamedAction::DownloadModel("mirror-qwen3-asr-0.6b".into()))
        );
        for bad in [
            vec![],
            vec!["".into()],
            vec!["   ".into()],
            vec!["one".into(), "two".into()],
        ] {
            assert!(parse_action("download-model", &bad).is_err());
        }

        let mut names = std::collections::BTreeSet::new();
        for spec in ACTION_SPECS {
            assert!(
                names.insert(spec.name),
                "duplicate action name: {}",
                spec.name
            );
        }
    }

    #[test]
    fn start_voice_training_validates_inputs_and_queues_with_auto_preparation() {
        let temp = tempfile::tempdir().expect("temp dir");
        let mut state = AppState::new(MeaisPaths::from_home(temp.path()));

        let error = start_voice_training(&mut state, "start-voice-training")
            .expect_err("voice name required");
        assert!(error.contains("voice name"), "{error}");
        assert_eq!(state.active_tab, StudioTab::LoraStudio);
        assert_eq!(state.images.lora_studio_tab, LoraStudioTab::Voice);
        assert!(state.voices.error.is_some());

        state.voices.config.voice_name = "Narrator".into();
        let error =
            start_voice_training(&mut state, "start-voice-training").expect_err("dataset required");
        assert!(error.contains("dataset folder or audio file"), "{error}");

        state.voices.config.dataset_dir = temp.path().join("missing-dataset");
        let error = start_voice_training(&mut state, "start-voice-training")
            .expect_err("dataset must exist");
        assert!(error.contains("does not exist"), "{error}");
        assert!(state.jobs.voice.pending.is_none());

        let dataset_dir = temp.path().join("raw-recordings");
        std::fs::create_dir_all(&dataset_dir).expect("create dataset dir");
        std::fs::write(dataset_dir.join("take.wav"), b"raw-audio").expect("write wav");
        state.voices.config.dataset_dir = dataset_dir;
        let value =
            start_voice_training(&mut state, "start-voice-training").expect("valid voice job");
        assert_eq!(value["action"], json!("start-voice-training"));
        assert_eq!(value["preparing_dataset"], json!(true));
        assert!(value["job_id"].as_str().is_some_and(|id| !id.is_empty()));
        assert!(state.jobs.voice.pending.is_some());
        assert_eq!(state.voices.error, None);

        let error =
            start_voice_training(&mut state, "start-voice-training").expect_err("already running");
        assert!(error.contains("already running"), "{error}");
    }

    #[test]
    fn books_dubbing_and_models_actions_validate_missing_state() {
        let temp = tempfile::tempdir().expect("temp dir");
        let mut state = AppState::new(MeaisPaths::from_home(temp.path()));

        assert!(start_narration(&mut state, "start-narration").is_err());
        assert_eq!(state.active_tab, StudioTab::Books);
        assert!(export_audiobook(&mut state, "export-audiobook").is_err());

        let error = start_dubbing(&mut state, "start-dubbing").expect_err("empty dubbing input");
        assert!(!error.is_empty());
        assert_eq!(state.active_tab, StudioTab::DubStudio);
        assert!(state.dubbing.notice.is_some());

        let error = download_model(&mut state, "download-model", "not-a-bundled-model")
            .expect_err("unknown catalog model rejected");
        assert!(
            error.contains("not in the bundled suite catalog"),
            "{error}"
        );

        let refreshed = refresh_models(&mut state, "refresh-models").expect("refresh models");
        assert_eq!(refreshed["action"], json!("refresh-models"));
        assert_eq!(state.overlay, Some(Overlay::Models));
    }

    #[test]
    fn status_tabs_report_every_major_tab() {
        let temp = tempfile::tempdir().expect("temp dir");
        let state = AppState::new(MeaisPaths::from_home(temp.path()));
        let tabs = tabs_status(&state);
        for tab in [
            "chat",
            "images",
            "lora-studio",
            "books",
            "voice-lora",
            "dub-studio",
            "models",
        ] {
            assert!(
                tabs.get(tab).is_some_and(Value::is_object),
                "missing tab `{tab}`"
            );
        }
        assert_eq!(tabs["voice-lora"]["active"], json!(false));
        assert_eq!(tabs["books"]["has_book"], json!(false));
        assert_eq!(tabs["models"]["installed_count"], json!(0));
    }

    #[test]
    fn settings_accept_only_documented_values() {
        assert_eq!(parse_bool("true"), Ok(true));
        assert!(parse_bool("yes").is_err());
        assert_eq!(parse_open("closed"), Ok(false));
        assert!(parse_open("false").is_err());
        assert_eq!(parse_autosave_interval("5"), Ok(5));
        assert_eq!(parse_autosave_interval("3600"), Ok(3_600));
        assert!(parse_autosave_interval("4").is_err());
        assert!(parse_autosave_interval("soon").is_err());
    }
}
