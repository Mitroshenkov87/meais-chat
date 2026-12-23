use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use meais_books::audiobook::assembly::{AssemblyPlan, AssemblyPlanner, AssemblySpec};
use meais_books::audiobook::ingest::ingest_book;
use meais_books::audiobook::model::{BookProject, ExportFormat};
use meais_books::audiobook::playback::{PlaybackState, PlaybackStatus};
use meais_books::audiobook::russian::{normalize_explicit_stress, StressDictionary};
use meais_books::audiobook::tts_worker::NarrationQueue;
use meais_books::audiobook::voice_training::{
    dry_run as dry_run_voice, scan_dataset as scan_voice_dataset, voice_id, write_dry_run_manifest,
    TrainingClip, VoiceTrainingConfig, VoiceTrainingPlan,
};
use meais_books::audiobook::voices::{VoiceProfile, VoiceRegistry};
use meais_books::plotweaver::bible::{CharacterSheet, PlotProject, TimelineEvent, WorldEntry};
use meais_books::plotweaver::continuity::{ContinuityChecker, ContinuityReport};
use meais_books::plotweaver::export::{ManuscriptExporter, ManuscriptFormat, ManuscriptProvenance};
use meais_books::plotweaver::workflow::{ChapterDraft, OutlineNode};
use meais_chat_engine::{
    CancellationToken, ChatRequestMessage, ChatRole, ChatStore, ContextBudgeter, CrossTabCommand,
    CrossTabDispatch, CrossTabDispatcher, SamplingParams, SamplingPreset, SidecarConfig,
    SidecarStatus, StoredMessage, StoredSession, DEFAULT_MODEL_ID,
};
use meais_core::automode::{
    generation_preset, lora_preset, voice_preset, HardwareCapacity, HardwareTier,
};
use meais_core::gpu_lock::{GpuLock, GpuLockQueueState};
use meais_core::hardware::HardwareProfile;
use meais_core::license_gate::LicenseGate;
use meais_core::mdl::{
    huggingface_search_url, parse_huggingface_models, verify_file_sha256, DownloadJob,
    HuggingFaceModel, InstalledModel, ModelCatalog, ModelStore, SafetyPolicy, SuiteCatalog,
    HF_SEARCH_LIMIT,
};
use meais_core::MeaisPaths;
use meais_dubbing::media::{ffprobe_command, parse_ffprobe_json, CommandSpec, MediaProbeResult};
use meais_dubbing::segments::{DiarizedTranscript, SpeakerId, TranscriptSegment};
use meais_dubbing::{
    DubbingJobConfig, DubbingJobState, DubbingPipeline, LanguageCode, PipelineStage,
    DEFAULT_CHECKPOINT_FILE, PIPELINE_STAGES,
};
use meais_images::canvas::{CanvasJobSpec, DEFAULT_BASE_MODEL_ID};
use meais_images::forge::{
    scan_dataset, BaseModelKind, CaptionQueue, DatasetManifest, LoraRecord, LoraTrainingConfig,
    LoraTrainingMode, QualityGateConfig, TrainingJob,
};
use meais_images::policy::{AdultContext, FailClosedAgeEstimator};
use meais_viewer::browser::{
    FolderEntry, FolderIndex, FolderScanOptions, SortDirection, SortOrder,
};
use meais_viewer::formats::MediaFormat;
use meais_viewer::handoff::{ViewerHandoffDispatcher, ViewerHandoffEnvelope};
use meais_viewer::metadata::{Histogram, ImageMetadata, ProvenanceBadge};
use meais_viewer::{
    inspect_metadata, read_provenance_badge, BatchConvertConfig, BatchConvertPlan, BatchConverter,
    ClarityMediaKind, ClarityRequest, EnlargeOutputFormat, EnlargeRequest, EnlargeScale,
    ViewportState,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::i18n::Language;
use crate::jobs::JobsState;
use crate::ui::{ThumbnailCache, ToastCenter, ToastKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudioTab {
    Chat,
    Books,
    CanvasStudio,
    ModelForge,
    Dubbing,
    Viewer,
}

impl StudioTab {
    pub const ALL: [Self; 6] = [
        Self::Chat,
        Self::Books,
        Self::CanvasStudio,
        Self::ModelForge,
        Self::Dubbing,
        Self::Viewer,
    ];

    pub fn title(self, language: Language) -> &'static str {
        crate::i18n::t(
            language,
            match self {
                Self::Chat => "Chat",
                Self::Books => "Books",
                Self::CanvasStudio => "Canvas Studio",
                Self::ModelForge => "Model Forge",
                Self::Dubbing => "Dubbing",
                Self::Viewer => "Viewer",
            },
        )
    }

    pub fn subtitle(self, language: Language) -> &'static str {
        crate::i18n::t(
            language,
            match self {
                Self::Chat => "MEAIS Chat · local conversations",
                Self::Books => "BookCraft · narration and drafting",
                Self::CanvasStudio => "ForgeCraft · image generation",
                Self::ModelForge => "ForgeCraft · image LoRA and voice training",
                Self::Dubbing => "Movie Dubber · resumable local pipelines",
                Self::Viewer => "ViewCraft · inspection and restoration",
            },
        )
    }

    pub fn shortcut_index(self) -> usize {
        match self {
            Self::Chat => 1,
            Self::Books => 2,
            Self::CanvasStudio => 3,
            Self::ModelForge => 4,
            Self::Dubbing => 5,
            Self::Viewer => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overlay {
    Models,
    JobLog,
    Settings,
    About,
    CommandPalette,
    Shortcuts,
    SetupWizard,
}

#[derive(Debug, Clone)]
pub struct HardwareSnapshot {
    pub profile: Option<HardwareProfile>,
    pub error: Option<String>,
}

impl HardwareSnapshot {
    pub fn probe() -> Self {
        match HardwareProfile::probe() {
            Ok(profile) => Self {
                profile: Some(profile),
                error: None,
            },
            Err(error) => Self {
                profile: None,
                error: Some(error.to_string()),
            },
        }
    }

    pub fn gpu_detection_error(&self) -> Option<&str> {
        if self
            .profile
            .as_ref()
            .is_some_and(|profile| !profile.gpus.is_empty())
        {
            None
        } else {
            self.error.as_deref()
        }
    }

    pub fn summary(&self, language: Language) -> String {
        let Some(profile) = &self.profile else {
            return crate::i18n::t(language, "Hardware unavailable").into();
        };
        let gpu = profile
            .gpus
            .first()
            .map(|gpu| gpu.name.as_str())
            .unwrap_or("CPU");
        format!(
            "{gpu} · {:.1} {}",
            profile.ram.available_mb as f64 / 1024.0,
            crate::i18n::t(language, "GiB RAM free")
        )
    }
}

#[derive(Debug, Clone)]
pub struct GpuLockSnapshot {
    pub state: Option<GpuLockQueueState>,
    pub error: Option<String>,
    pub inspected_at: DateTime<Utc>,
}

impl GpuLockSnapshot {
    pub fn read(paths: &MeaisPaths) -> Self {
        let (state, error) = match GpuLock::from_paths(paths).state() {
            Ok(state) => (state, None),
            Err(error) => (None, Some(error.to_string())),
        };
        Self {
            state,
            error,
            inspected_at: Utc::now(),
        }
    }

    pub fn label(&self, language: Language) -> String {
        if self.error.is_some() {
            return crate::i18n::t(language, "GPU lock unreadable").into();
        }
        self.state
            .as_ref()
            .map(|state| {
                format!(
                    "{} · {} · {} MiB",
                    state.holder.tab, state.holder.model_id, state.holder.vram_mb
                )
            })
            .unwrap_or_else(|| crate::i18n::t(language, "GPU lock free").into())
    }
}

#[derive(Default)]
pub struct CrossTabQueue {
    pub dispatcher: CrossTabDispatcher,
    pub viewer_dispatcher: ViewerHandoffDispatcher,
    pub dispatched: VecDeque<CrossTabDispatch>,
    pub viewer_dispatched: VecDeque<ViewerHandoffEnvelope>,
}

impl CrossTabQueue {
    pub fn dispatch(&mut self, command: CrossTabCommand) -> Result<(), String> {
        let dispatch = self
            .dispatcher
            .dispatch(command)
            .map_err(|error| error.to_string())?;
        self.dispatched.push_back(dispatch);
        Ok(())
    }

    pub fn remember_viewer(&mut self, envelope: ViewerHandoffEnvelope) {
        self.viewer_dispatched.push_back(envelope);
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum TaskPoll<T> {
    Pending,
    Ready(T),
    Disconnected,
}

#[derive(Debug)]
pub struct BackgroundTask<T> {
    receiver: Receiver<T>,
}

impl<T: Send + 'static> BackgroundTask<T> {
    pub fn spawn<F>(work: F) -> Self
    where
        F: FnOnce() -> T + Send + 'static,
    {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let value = work();
            let _ = sender.send(value);
        });
        Self { receiver }
    }

    pub fn from_runtime<Fut>(runtime: &tokio::runtime::Runtime, future: Fut) -> Self
    where
        Fut: std::future::Future<Output = T> + Send + 'static,
    {
        let (sender, receiver) = std::sync::mpsc::channel();
        runtime.spawn(async move {
            let value = future.await;
            let _ = sender.send(value);
        });
        Self { receiver }
    }

    pub fn poll(&self) -> TaskPoll<T> {
        match self.receiver.try_recv() {
            Ok(value) => TaskPoll::Ready(value),
            Err(TryRecvError::Empty) => TaskPoll::Pending,
            Err(TryRecvError::Disconnected) => TaskPoll::Disconnected,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AutomaticTask {
    Canvas,
    ImageLora,
    Voices,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AutomaticApplyKey {
    tier: HardwareTier,
    total_ram_mb: u64,
    task: AutomaticTask,
    dataset_size: Option<usize>,
}

pub struct RightPanelViewState {
    pub collapsed: bool,
    pub automatic: bool,
    pub manual_settings: bool,
    pub automatic_reason: String,
    pub automatic_precision: String,
    pub catalog: Option<SuiteCatalog>,
    pub catalog_error: Option<String>,
    pub our_models_filter: String,
    pub show_all_hf: bool,
    pub hf_query: String,
    pub hf_results: Vec<HuggingFaceModel>,
    pub hf_loading: bool,
    pub hf_error: Option<String>,
    pub hf_last_edit: Instant,
    pub hf_dirty: bool,
    hf_receiver: Option<Receiver<Result<Vec<HuggingFaceModel>, String>>>,
    last_automatic: Option<AutomaticApplyKey>,
}

impl Default for RightPanelViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl RightPanelViewState {
    pub fn new() -> Self {
        let (catalog, catalog_error) = match SuiteCatalog::bundled() {
            Ok(catalog) => (Some(catalog), None),
            Err(error) => (None, Some(error.to_string())),
        };
        Self {
            collapsed: false,
            automatic: true,
            manual_settings: false,
            automatic_reason: String::new(),
            automatic_precision: String::new(),
            catalog,
            catalog_error,
            our_models_filter: String::new(),
            show_all_hf: false,
            hf_query: String::new(),
            hf_results: Vec::new(),
            hf_loading: false,
            hf_error: None,
            hf_last_edit: Instant::now(),
            hf_dirty: false,
            hf_receiver: None,
            last_automatic: None,
        }
    }

    pub fn set_automatic(&mut self, automatic: bool) {
        self.automatic = automatic;
        self.manual_settings = !automatic;
        self.last_automatic = None;
    }

    pub fn set_manual_settings(&mut self, manual: bool) {
        self.manual_settings = manual;
        self.automatic = !manual;
        self.last_automatic = None;
    }

    pub fn set_hf_enabled(&mut self, enabled: bool) {
        self.show_all_hf = enabled;
        if enabled {
            self.hf_dirty = true;
            self.hf_last_edit = Instant::now()
                .checked_sub(Duration::from_millis(600))
                .unwrap_or_else(Instant::now);
        }
    }

    pub fn hf_query_changed(&mut self) {
        self.hf_dirty = true;
        self.hf_last_edit = Instant::now();
    }

    pub fn hf_needs_repaint(&self) -> bool {
        self.show_all_hf && (self.hf_loading || self.hf_dirty)
    }

    pub fn poll_hf(&mut self, runtime: &tokio::runtime::Runtime, pipeline_tag: Option<&str>) {
        let completed = self
            .hf_receiver
            .as_ref()
            .map(|receiver| receiver.try_recv());
        match completed {
            Some(Ok(Ok(models))) => {
                self.hf_results = models;
                self.hf_loading = false;
                self.hf_error = None;
                self.hf_receiver = None;
            }
            Some(Ok(Err(error))) => {
                self.hf_loading = false;
                self.hf_error = Some(error);
                self.hf_receiver = None;
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.hf_loading = false;
                self.hf_error = Some("The model search worker disconnected".into());
                self.hf_receiver = None;
            }
            Some(Err(TryRecvError::Empty)) | None => {}
        }
        if !self.show_all_hf
            || !self.hf_dirty
            || self.hf_receiver.is_some()
            || self.hf_last_edit.elapsed() < Duration::from_millis(500)
        {
            return;
        }
        let url = match huggingface_search_url(&self.hf_query, HF_SEARCH_LIMIT, pipeline_tag) {
            Ok(url) => url,
            Err(error) => {
                self.hf_error = Some(error.to_string());
                self.hf_dirty = false;
                return;
            }
        };
        self.hf_dirty = false;
        self.hf_loading = true;
        self.hf_error = None;
        let (sender, receiver) = std::sync::mpsc::channel();
        runtime.spawn(async move {
            let result = async {
                let url = SafetyPolicy::default()
                    .check(&url)
                    .map_err(|error| error.to_string())?;
                let response = reqwest::Client::builder()
                    .redirect(reqwest::redirect::Policy::none())
                    .timeout(Duration::from_secs(20))
                    .build()
                    .map_err(|error| error.to_string())?
                    .get(url)
                    .send()
                    .await
                    .map_err(|error| error.to_string())?;
                if !response.status().is_success() {
                    return Err(format!("Hugging Face returned HTTP {}", response.status()));
                }
                let bytes = response.bytes().await.map_err(|error| error.to_string())?;
                parse_huggingface_models(&bytes).map_err(|error| error.to_string())
            }
            .await;
            let _ = sender.send(result);
        });
        self.hf_receiver = Some(receiver);
    }
}

pub struct AppState {
    pub paths: MeaisPaths,
    pub active_tab: StudioTab,
    pub sidebar_collapsed: bool,
    pub right_panel: RightPanelViewState,
    pub overlay: Option<Overlay>,
    pub hardware: HardwareSnapshot,
    pub gpu_lock: GpuLockSnapshot,
    pub cross_tab: CrossTabQueue,
    pub chat_store: ChatStore,
    pub chat: ChatViewState,
    pub books: BooksViewState,
    pub images: ImagesViewState,
    pub voices: VoiceTrainingState,
    pub dubbing: DubbingViewState,
    pub viewer: ViewerViewState,
    pub models: ModelsViewState,
    pub settings: SettingsViewState,
    pub wizard: crate::setup_wizard::SetupWizardState,
    pub jobs: JobsState,
    pub thumbnails: ThumbnailCache,
    pub toasts: ToastCenter,
}

impl AppState {
    pub fn new(paths: MeaisPaths) -> Self {
        let chat_store = ChatStore::new(&paths);
        let chat = ChatViewState::new(&chat_store);
        let books = BooksViewState::new(&paths);
        let models = ModelsViewState::new(&paths);
        let jobs = JobsState::new(&paths);
        let settings = SettingsViewState {
            project_export_output: paths
                .home()
                .join("exports")
                .join("meais-project.zip")
                .to_string_lossy()
                .into_owned(),
            ..Default::default()
        };
        let hardware = HardwareSnapshot::probe();
        let gpu_lock = GpuLockSnapshot::read(&paths);
        let wizard = crate::setup_wizard::SetupWizardState::new(&paths, &hardware);
        let overlay = wizard.should_show().then_some(Overlay::SetupWizard);
        Self {
            paths,
            active_tab: StudioTab::Chat,
            sidebar_collapsed: false,
            right_panel: RightPanelViewState::new(),
            overlay,
            hardware,
            gpu_lock,
            cross_tab: CrossTabQueue::default(),
            chat_store,
            chat,
            books,
            images: ImagesViewState::default(),
            voices: VoiceTrainingState::default(),
            dubbing: DubbingViewState::default(),
            viewer: ViewerViewState::default(),
            models,
            settings,
            wizard,
            jobs,
            thumbnails: ThumbnailCache::default(),
            toasts: ToastCenter::default(),
        }
    }

    pub fn apply_automatic_mode(&mut self) {
        if !self.right_panel.automatic {
            self.right_panel.last_automatic = None;
            return;
        }
        let task = match self.active_tab {
            StudioTab::CanvasStudio => AutomaticTask::Canvas,
            StudioTab::ModelForge => match self.images.forge_tab {
                ModelForgeTab::ImageLora => AutomaticTask::ImageLora,
                ModelForgeTab::Voices => AutomaticTask::Voices,
            },
            _ => return,
        };
        let capacity = self
            .hardware
            .profile
            .as_ref()
            .map(HardwareCapacity::from_profile)
            .unwrap_or(HardwareCapacity {
                total_vram_gib: 0.0,
                free_vram_gib: 0.0,
                total_ram_gib: 0.0,
            });
        let dataset_size = match task {
            AutomaticTask::ImageLora => self
                .images
                .dataset
                .as_ref()
                .map(|dataset| dataset.entries.len()),
            AutomaticTask::Voices if !self.voices.clips.is_empty() => Some(self.voices.clips.len()),
            _ => None,
        };
        let key = AutomaticApplyKey {
            tier: capacity.tier(),
            total_ram_mb: (capacity.total_ram_gib * 1024.0).round() as u64,
            task,
            dataset_size,
        };
        if self.right_panel.last_automatic == Some(key) {
            return;
        }
        let descriptors = self
            .right_panel
            .catalog
            .as_ref()
            .map(|catalog| catalog.descriptors().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        match task {
            AutomaticTask::Canvas => {
                let preset = generation_preset(
                    capacity.tier(),
                    capacity.memory_budget_gib(),
                    capacity.total_ram_gib,
                    &descriptors,
                );
                self.right_panel.automatic_reason = preset.reason.clone();
                self.right_panel.automatic_precision = preset.precision.into();
                self.images.job.base_model_id = preset.model_id;
                self.images.job.sampler.steps = preset.steps;
                self.images.job.sampler.guidance_scale = preset.guidance;
                self.images.job.parameters.insert(
                    "precision".into(),
                    serde_json::Value::String(preset.precision.into()),
                );
                self.images.job.parameters.insert(
                    "cpu_offload".into(),
                    serde_json::Value::Bool(preset.cpu_offload),
                );
            }
            AutomaticTask::ImageLora => {
                let preset = lora_preset(
                    capacity.tier(),
                    capacity.memory_budget_gib(),
                    capacity.total_ram_gib,
                    dataset_size,
                    &descriptors,
                );
                self.right_panel.automatic_reason = preset.reason.clone();
                self.right_panel.automatic_precision = preset.precision.into();
                if let Ok(base_model) = BaseModelKind::custom(preset.base_model) {
                    self.images.training.base_model = base_model;
                }
                self.images.training.rank = preset.rank;
                self.images.training.grad_accum = preset.grad_accum;
                self.images
                    .training
                    .apply_automatic_preset(preset.steps, preset.learning_rate);
            }
            AutomaticTask::Voices => {
                let preset = voice_preset(capacity.tier());
                self.right_panel.automatic_reason = preset.reason.clone();
                self.right_panel.automatic_precision = "adapter precision".into();
                self.voices.config.base_model_id = preset.base_model_id.into();
                self.voices.config.rank = preset.rank;
                self.voices.config.alpha = preset.alpha;
                self.voices.config.lr = preset.lr;
                self.voices.config.epochs = preset.epochs;
                self.voices.config.batch_size = preset.batch_size;
                self.voices.config.grad_accum = preset.grad_accum;
            }
        }
        self.right_panel.last_automatic = Some(key);
    }

    pub fn toast(&mut self, text: impl Into<String>) {
        self.toasts.push(ToastKind::Info, text);
    }

    pub fn success_toast(&mut self, text: impl Into<String>) {
        self.toasts.push(ToastKind::Success, text);
    }

    pub fn error_toast(&mut self, text: impl Into<String>) {
        self.toasts.push(ToastKind::Error, text);
    }

    pub fn dismiss_toast(&mut self, id: u64) {
        self.toasts.dismiss(id);
    }

    pub fn select_tab(&mut self, tab: StudioTab) {
        self.active_tab = tab;
        self.overlay = None;
    }

    pub fn toggle_sidebar(&mut self) {
        self.sidebar_collapsed = !self.sidebar_collapsed;
    }

    pub fn set_right_panel_collapsed(&mut self, collapsed: bool) {
        self.right_panel.collapsed = collapsed;
    }

    pub fn toggle_overlay(&mut self, overlay: Overlay) {
        self.overlay = if self.overlay == Some(overlay) {
            None
        } else {
            Some(overlay)
        };
    }

    pub fn close_overlay(&mut self) {
        self.overlay = None;
    }

    pub fn set_reduce_motion(&mut self, reduced: bool) {
        self.settings.reduce_motion = reduced;
    }

    pub fn reduce_motion(&self) -> bool {
        self.settings.reduce_motion
    }

    pub fn refresh_runtime_status(&mut self) {
        self.hardware = HardwareSnapshot::probe();
        self.gpu_lock = GpuLockSnapshot::read(&self.paths);
    }

    pub fn poll_background_tasks(&mut self, runtime: &tokio::runtime::Runtime) -> bool {
        let viewer_busy = self.viewer.poll_background();
        self.images.poll_dataset_scan();
        self.voices.poll_scan();
        self.models.poll_verification(runtime);
        self.models.poll_bundled_downloads(&mut self.jobs);
        self.wizard.poll_background(&mut self.jobs);
        viewer_busy
            || self.images.dataset_scanning
            || self.voices.scanning
            || self.models.verification_running()
            || self.models.bundled_downloads_running()
            || self.wizard.plan_loading
            || self.wizard.has_pending_downloads()
    }

    pub fn dispatch(&mut self, command: CrossTabCommand) {
        match self.cross_tab.dispatch(command) {
            Ok(()) => self.toast("Cross-tab action queued"),
            Err(error) => self.error_toast(error),
        }
    }

    pub fn poll_cross_tab(&mut self) {
        while let Some(dispatch) = self.cross_tab.dispatcher.try_next() {
            self.apply_dispatch(dispatch);
        }
        while let Some(envelope) = self.cross_tab.viewer_dispatcher.try_next() {
            self.apply_viewer_handoff(envelope);
        }
    }

    fn apply_dispatch(&mut self, dispatch: CrossTabDispatch) {
        let target_title = dispatch.target_title();
        match dispatch.command {
            CrossTabCommand::SendToPlotweaverOutline { text } => {
                self.books.mode = BooksMode::Plotweaver;
                self.books.append_outline(&text);
                self.active_tab = StudioTab::Books;
            }
            CrossTabCommand::SendToAudiobookText { text } => {
                self.books.mode = BooksMode::Audiobook;
                self.books.incoming_text = text;
                self.active_tab = StudioTab::Books;
            }
            CrossTabCommand::SendToCanvasPrompt {
                prompt,
                reference_asset,
            } => {
                self.images.job.prompt = prompt;
                self.images.job.source_image = reference_asset;
                self.active_tab = StudioTab::CanvasStudio;
            }
            CrossTabCommand::SendToForgeCaption {
                caption,
                asset_path,
            } => {
                self.images.forge_tab = ModelForgeTab::ImageLora;
                self.images.incoming_caption = Some((caption, asset_path));
                self.active_tab = StudioTab::ModelForge;
            }
            CrossTabCommand::SendToDubbingTranslate {
                text,
                source_language,
                target_language,
            } => {
                self.dubbing.source_language = source_language.unwrap_or_default();
                self.dubbing.target_language = target_language;
                self.dubbing.apply_incoming_translation(&text);
                self.active_tab = StudioTab::Dubbing;
            }
            CrossTabCommand::OpenInViewer { asset_path } => {
                self.viewer.open_asset(&asset_path);
                self.active_tab = StudioTab::Viewer;
            }
        }
        self.toast(format!("Received {target_title} handoff"));
    }

    fn apply_viewer_handoff(&mut self, envelope: ViewerHandoffEnvelope) {
        let handoff = envelope.handoff;
        match envelope.target {
            meais_viewer::ViewerHandoffTarget::Chat => {
                self.chat.composer = handoff.message.unwrap_or_default();
                if !self.chat.composer.is_empty() {
                    self.chat.composer.push('\n');
                }
                self.chat
                    .composer
                    .push_str(&format!("Asset: {}", handoff.asset_path.display()));
                self.active_tab = StudioTab::Chat;
            }
            meais_viewer::ViewerHandoffTarget::CanvasImages => {
                self.images.job.prompt = handoff.message.unwrap_or_default();
                self.images.job.source_image = Some(handoff.asset_path);
                self.active_tab = StudioTab::CanvasStudio;
            }
            meais_viewer::ViewerHandoffTarget::Dubbing => {
                self.dubbing.input_path = handoff.asset_path.to_string_lossy().into_owned();
                self.active_tab = StudioTab::Dubbing;
            }
        }
        self.toast("ViewCraft handoff received");
    }
}

trait DispatchTargetTitle {
    fn target_title(&self) -> &'static str;
}

impl DispatchTargetTitle for CrossTabDispatch {
    fn target_title(&self) -> &'static str {
        match self.target {
            meais_chat_engine::CrossTabTarget::Books => "BookCraft",
            meais_chat_engine::CrossTabTarget::Images => "ForgeCraft",
            meais_chat_engine::CrossTabTarget::Dubbing => "Movie Dubber",
            meais_chat_engine::CrossTabTarget::Viewer => "ViewCraft",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatSendRequest {
    pub session_id: String,
    pub user_message_id: String,
    pub model_id: String,
    pub messages: Vec<ChatRequestMessage>,
    pub sampling: SamplingParams,
    pub preset: SamplingPreset,
    pub cancellation: CancellationToken,
}

#[derive(Debug, Clone, Copy)]
pub enum ChatControl {
    StartSidecar,
    StopSidecar,
}

pub struct ChatViewState {
    pub sessions: Vec<meais_chat_engine::SessionMetadata>,
    pub selected_session: Option<String>,
    pub session: Option<StoredSession>,
    pub composer: String,
    pub viewer_asset_path: String,
    pub new_title: String,
    pub rename_title: String,
    pub sampling_preset: SamplingPreset,
    pub sidecar_config: SidecarConfig,
    pub sidecar_status: SidecarStatus,
    pub sidecar_error: Option<String>,
    pub generating: bool,
    pub streaming_text: String,
    pub cancellation: Option<CancellationToken>,
    pub pending_send: Option<ChatSendRequest>,
    pub pending_control: Option<ChatControl>,
    pub notice: Option<String>,
}

impl ChatViewState {
    pub fn new(store: &ChatStore) -> Self {
        let sessions = store.list_sessions().unwrap_or_default();
        let selected_session = sessions.first().map(|session| session.id.clone());
        let session = selected_session
            .as_deref()
            .and_then(|id| store.load_session(id).ok());
        Self {
            sessions,
            selected_session,
            session,
            composer: String::new(),
            viewer_asset_path: String::new(),
            new_title: String::new(),
            rename_title: String::new(),
            sampling_preset: SamplingPreset::Balanced,
            sidecar_config: SidecarConfig::default(),
            sidecar_status: SidecarStatus::Stopped,
            sidecar_error: None,
            generating: false,
            streaming_text: String::new(),
            cancellation: None,
            pending_send: None,
            pending_control: None,
            notice: None,
        }
    }

    pub fn refresh(&mut self, store: &ChatStore) {
        match store.list_sessions() {
            Ok(sessions) => self.sessions = sessions,
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn select(&mut self, store: &ChatStore, session_id: &str) {
        match store.load_session(session_id) {
            Ok(session) => {
                self.rename_title = session.metadata.title.clone();
                self.selected_session = Some(session_id.into());
                self.session = Some(session);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn create(&mut self, store: &ChatStore) {
        let title = if self.new_title.trim().is_empty() {
            "New chat"
        } else {
            self.new_title.trim()
        };
        match store.create_session(title, DEFAULT_MODEL_ID, None) {
            Ok(metadata) => {
                self.new_title.clear();
                self.refresh(store);
                self.select(store, &metadata.id);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn rename(&mut self, store: &ChatStore) {
        let Some(session_id) = self.selected_session.clone() else {
            return;
        };
        match store.rename_session(&session_id, self.rename_title.clone()) {
            Ok(_) => {
                self.refresh(store);
                self.select(store, &session_id);
                self.notice = Some("Conversation renamed".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn delete(&mut self, store: &ChatStore) {
        let Some(session_id) = self.selected_session.clone() else {
            return;
        };
        match store.delete_session(&session_id) {
            Ok(()) => {
                self.session = None;
                self.selected_session = None;
                self.refresh(store);
                if let Some(first) = self.sessions.first().map(|session| session.id.clone()) {
                    self.select(store, &first);
                }
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn active_messages(&self) -> Vec<StoredMessage> {
        self.session
            .as_ref()
            .and_then(|session| session.active_path().ok())
            .map(|path| path.into_iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn branch_options(&self) -> Vec<(String, String)> {
        let Some(session) = &self.session else {
            return Vec::new();
        };
        let Some(leaf_id) = session.metadata.active_leaf_id.as_deref() else {
            return Vec::new();
        };
        let parent_id = session
            .message(leaf_id)
            .and_then(|message| message.parent_id.as_deref());
        session
            .children(parent_id)
            .into_iter()
            .map(|message| {
                let preview: String = message.content.chars().take(32).collect();
                (
                    message.id.clone(),
                    format!("{} · {preview}", message.role.as_str()),
                )
            })
            .collect()
    }

    pub fn switch_branch(&mut self, store: &ChatStore, leaf_id: &str) {
        let Some(session_id) = self.selected_session.clone() else {
            return;
        };
        match store.switch_branch(&session_id, leaf_id) {
            Ok(_) => self.select(store, &session_id),
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn begin_send(&mut self, store: &ChatStore) {
        if self.generating || self.pending_send.is_some() {
            return;
        }
        let content = self.composer.trim().to_owned();
        self.streaming_text.clear();
        if content.is_empty() {
            return;
        }
        let Some(session) = self.session.clone() else {
            self.notice = Some("Create or select a conversation first".into());
            return;
        };
        let message = StoredMessage::new(
            ChatRole::User,
            content,
            session.metadata.active_leaf_id.clone(),
        );
        let user_message_id = message.id.clone();
        if let Err(error) = store.append_message(&session.metadata.id, message) {
            self.notice = Some(error.to_string());
            return;
        }
        self.composer.clear();
        self.select(store, &session.metadata.id);

        let messages = self
            .active_messages()
            .iter()
            .map(|message| ChatRequestMessage::new(message.role, message.content.clone()))
            .collect::<Vec<_>>();
        let sampling = SamplingParams::for_preset(self.sampling_preset);
        let system_prompt = self
            .session
            .as_ref()
            .and_then(|session| session.metadata.system_prompt.as_deref());
        let budget = ContextBudgeter::new(self.sidecar_config.ctx_size).prepare(
            system_prompt,
            &messages,
            sampling.max_tokens,
        );
        match budget {
            Ok(prompt) => {
                let cancellation = CancellationToken::new();
                self.cancellation = Some(cancellation.clone());
                self.generating = true;
                self.pending_send = Some(ChatSendRequest {
                    session_id: session.metadata.id,
                    user_message_id,
                    model_id: session.metadata.model_id,
                    messages: prompt.messages,
                    sampling,
                    preset: self.sampling_preset,
                    cancellation,
                });
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn append_stream_delta(&mut self, delta: &str) {
        self.streaming_text.push_str(delta);
    }

    pub fn is_thinking(&self) -> bool {
        self.generating && self.streaming_text.is_empty()
    }

    pub fn cancel(&mut self) {
        if let Some(cancellation) = &self.cancellation {
            cancellation.cancel();
            self.notice = Some("Cancellation requested".into());
        }
    }

    pub fn finish_response(
        &mut self,
        store: &ChatStore,
        request: &ChatSendRequest,
        result: Result<String, String>,
    ) {
        self.generating = false;
        self.streaming_text.clear();
        self.cancellation = None;
        match result {
            Ok(content) if !content.trim().is_empty() => {
                let message = StoredMessage::new(
                    ChatRole::Assistant,
                    content,
                    Some(request.user_message_id.clone()),
                )
                .with_generation_metadata(
                    request.model_id.clone(),
                    request.preset,
                    None,
                );
                if let Err(error) = store.append_message(&request.session_id, message) {
                    self.notice = Some(error.to_string());
                }
            }
            Ok(_) => self.notice = Some("The local model returned an empty response".into()),
            Err(error) => self.notice = Some(error),
        }
        self.select(store, &request.session_id);
        self.refresh(store);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BooksMode {
    Audiobook,
    Plotweaver,
}

pub struct BooksViewState {
    pub mode: BooksMode,
    pub source_path: String,
    pub book: Option<BookProject>,
    pub selected_chapter: usize,
    pub incoming_text: String,
    pub voices: Vec<VoiceProfile>,
    pub selected_voice: Option<Uuid>,
    pub apply_russian_stress: bool,
    pub normalize_text: bool,
    pub narration_queue: NarrationQueue,
    pub playback: Option<PlaybackState>,
    pub audiobook_output: String,
    pub audiobook_format: ExportFormat,
    pub assembly: Option<AssemblyPlan>,
    pub plot: Option<PlotProject>,
    pub plot_path: String,
    pub plot_title: String,
    pub plot_premise: String,
    pub plot_genre: String,
    pub entity_name: String,
    pub entity_role: String,
    pub entity_description: String,
    pub draft_title: String,
    pub draft_content: String,
    pub continuity: Option<ContinuityReport>,
    pub manuscript_format: ManuscriptFormat,
    pub manuscript_output: String,
    pub notice: Option<String>,
}

impl BooksViewState {
    pub fn new(paths: &MeaisPaths) -> Self {
        let voices = VoiceRegistry::load(paths)
            .map(|registry| registry.list().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        let selected_voice = voices.first().map(|voice| voice.id);
        Self {
            mode: BooksMode::Audiobook,
            source_path: String::new(),
            book: None,
            selected_chapter: 0,
            incoming_text: String::new(),
            voices,
            selected_voice,
            apply_russian_stress: true,
            normalize_text: true,
            narration_queue: NarrationQueue::new(),
            playback: None,
            audiobook_output: "audiobook.m4b".into(),
            audiobook_format: ExportFormat::M4b,
            assembly: None,
            plot: None,
            plot_path: String::new(),
            plot_title: "Untitled story".into(),
            plot_premise: String::new(),
            plot_genre: String::new(),
            entity_name: String::new(),
            entity_role: "Character".into(),
            entity_description: String::new(),
            draft_title: String::new(),
            draft_content: String::new(),
            continuity: None,
            manuscript_format: ManuscriptFormat::Markdown,
            manuscript_output: "manuscript.md".into(),
            notice: None,
        }
    }

    pub fn load_book(&mut self) {
        match ingest_book(self.source_path.trim()) {
            Ok(book) => {
                self.playback = PlaybackState::new(&book).ok();
                self.book = Some(book);
                self.selected_chapter = 0;
                self.narration_queue = NarrationQueue::new();
                self.assembly = None;
                self.notice = Some("Book ingested".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn selected_chapter(&self) -> Option<&meais_books::audiobook::model::Chapter> {
        let book = self.book.as_ref()?;
        let index = self
            .selected_chapter
            .min(book.chapters.len().saturating_sub(1));
        book.chapters.get(index)
    }

    pub fn normalized_preview(&self) -> String {
        let text = self
            .selected_chapter()
            .and_then(|chapter| chapter.paragraphs.first())
            .map(|paragraph| paragraph.text.as_str())
            .unwrap_or(&self.incoming_text);
        let text = if self.normalize_text {
            meais_books::audiobook::ingest::normalize_unicode(text)
        } else {
            text.to_owned()
        };
        if self.apply_russian_stress {
            normalize_explicit_stress(&StressDictionary::russian_defaults().apply_stress(&text))
        } else {
            text
        }
    }

    pub fn queue_chapter(&mut self) {
        let Some(voice_id) = self.selected_voice else {
            self.notice = Some("Create a voice profile before queuing narration".into());
            return;
        };
        let Some(book) = &self.book else {
            return;
        };
        let Some(chapter) = book.chapters.get(self.selected_chapter) else {
            return;
        };
        let output = PathBuf::from(&self.audiobook_output)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("segments");
        match self.narration_queue.enqueue_chapter(
            chapter,
            voice_id,
            &book.metadata.language,
            output,
        ) {
            Ok(count) => {
                self.notice = Some(format!(
                    "Narration plan preview only (no audio generated): {count} segments"
                ))
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn plan_assembly(&mut self) {
        let Some(book) = &self.book else {
            return;
        };
        let spec =
            AssemblySpec::from_project(book, self.audiobook_output.clone(), self.audiobook_format);
        match AssemblyPlanner::plan(spec) {
            Ok(plan) => {
                self.notice = Some(format!(
                    "Assembly plan preview only (no audiobook file written): {:.1} minutes",
                    plan.total_duration_ms as f64 / 60_000.0
                ));
                self.assembly = Some(plan);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn toggle_playback(&mut self) {
        if let Some(playback) = &mut self.playback {
            if playback.status == PlaybackStatus::Playing {
                playback.pause();
            } else {
                playback.play();
            }
        }
    }

    pub fn create_plot(&mut self) {
        let mut plot = PlotProject::new(self.plot_title.clone(), self.plot_premise.clone());
        plot.genre = self.plot_genre.clone();
        self.plot = Some(plot);
        self.continuity = None;
        self.notice = Some("Plotweaver project created".into());
    }

    pub fn load_plot(&mut self) {
        match PlotProject::load_from(self.plot_path.trim()) {
            Ok(plot) => {
                self.plot_title = plot.title.clone();
                self.plot_premise = plot.premise.clone();
                self.plot_genre = plot.genre.clone();
                self.plot = Some(plot);
                self.notice = Some("Plotweaver project loaded".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn save_plot(&mut self) {
        let Some(plot) = &mut self.plot else {
            return;
        };
        let result = if self.plot_path.trim().is_empty() {
            None
        } else {
            Some(plot.save_to(self.plot_path.trim()))
        };
        match result {
            Some(Ok(())) => self.notice = Some("Plotweaver project saved".into()),
            Some(Err(error)) => self.notice = Some(error.to_string()),
            None => self.notice = Some("Choose a project JSON path before saving".into()),
        }
    }

    pub fn append_outline(&mut self, text: &str) {
        let plot = self.plot.get_or_insert_with(|| {
            PlotProject::new("Handoff story", "Created from a Chat handoff")
        });
        let order = plot.outline.len();
        plot.outline.push(OutlineNode::new(
            format!("Outline {}", order + 1),
            text,
            order,
        ));
    }

    pub fn add_entity(&mut self) {
        let Some(plot) = &mut self.plot else {
            self.notice = Some("Create a Plotweaver project first".into());
            return;
        };
        if self.entity_name.trim().is_empty() {
            return;
        }
        match self.entity_role.as_str() {
            "Location" => {
                plot.bible.world.push(WorldEntry::new(
                    self.entity_name.clone(),
                    "Location",
                    self.entity_description.clone(),
                ));
            }
            "Timeline event" => {
                let order = plot.bible.timeline.len() as i64;
                plot.bible.timeline.push(TimelineEvent::new(
                    self.entity_name.clone(),
                    self.entity_description.clone(),
                    order,
                ));
            }
            _ => {
                plot.bible.characters.push(CharacterSheet::new(
                    self.entity_name.clone(),
                    self.entity_role.clone(),
                ));
                if let Some(character) = plot.bible.characters.last_mut() {
                    character.description = self.entity_description.clone();
                }
            }
        }
        self.entity_name.clear();
        self.entity_description.clear();
    }

    pub fn add_draft(&mut self) {
        let Some(plot) = &mut self.plot else {
            return;
        };
        if self.draft_title.trim().is_empty() {
            return;
        }
        let order = plot.drafts.len();
        plot.drafts.push(ChapterDraft::new(
            self.draft_title.clone(),
            self.draft_content.clone(),
            order,
        ));
        self.draft_title.clear();
        self.draft_content.clear();
    }

    pub fn check_continuity(&mut self) {
        if let Some(plot) = &self.plot {
            self.continuity = Some(ContinuityChecker.check_project(plot));
        }
    }

    pub fn export_manuscript(&mut self) {
        let Some(plot) = &self.plot else {
            return;
        };
        let exporter = ManuscriptExporter::new(ManuscriptProvenance {
            app_version: env!("CARGO_PKG_VERSION").into(),
            model_id: DEFAULT_MODEL_ID.into(),
            model_sha256: "unavailable".into(),
            license: meais_core::mdl::LicenseInfo {
                spdx: "NOASSERTION".into(),
                name: None,
                url: None,
            },
        });
        match exporter.export(plot, self.manuscript_format, self.manuscript_output.trim()) {
            Ok(export) => {
                self.notice = Some(format!("Exported {}", export.output_path.display()));
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelForgeTab {
    ImageLora,
    Voices,
}

pub struct ImagesViewState {
    pub forge_tab: ModelForgeTab,
    pub job: CanvasJobSpec,
    pub seed_input: String,
    pub last_canvas_plan: Option<CanvasJobSpec>,
    pub gallery: Vec<PathBuf>,
    pub gallery_input: String,
    pub training: LoraTrainingConfig,
    pub model_age_input: String,
    model_age_input_value: Option<u8>,
    pub dataset: Option<DatasetManifest>,
    pub captions: Option<CaptionQueue>,
    pub likeness: QualityGateConfig,
    pub lora_record_path: String,
    pub lora_file_path: String,
    pub trusted_public_key: String,
    pub lora_record: Option<LoraRecord>,
    pub signature_status: Option<String>,
    pub incoming_caption: Option<(String, PathBuf)>,
    pub validation_attempted: bool,
    pub notice: Option<String>,
    pub dataset_scanning: bool,
    dataset_scan_root: PathBuf,
    dataset_scan_task: Option<BackgroundTask<Result<DatasetManifest, String>>>,
}

impl Default for ImagesViewState {
    fn default() -> Self {
        let job = CanvasJobSpec::default();
        let seed_input = job.seed_display();
        let training = LoraTrainingConfig::default();
        let model_age_input = training
            .model_age
            .map(|age| age.to_string())
            .unwrap_or_default();
        let model_age_input_value = training.model_age;
        Self {
            forge_tab: ModelForgeTab::ImageLora,
            job,
            seed_input,
            last_canvas_plan: None,
            gallery: Vec::new(),
            gallery_input: String::new(),
            training,
            model_age_input,
            model_age_input_value,
            dataset: None,
            captions: None,
            likeness: QualityGateConfig::default(),
            lora_record_path: String::new(),
            lora_file_path: String::new(),
            trusted_public_key: String::new(),
            lora_record: None,
            signature_status: None,
            incoming_caption: None,
            validation_attempted: false,
            notice: None,
            dataset_scanning: false,
            dataset_scan_root: PathBuf::new(),
            dataset_scan_task: None,
        }
    }
}

impl ImagesViewState {
    pub fn sync_model_age_input(&mut self) {
        if self.model_age_input_value != self.training.model_age {
            self.model_age_input = self
                .training
                .model_age
                .map(|age| age.to_string())
                .unwrap_or_default();
            self.model_age_input_value = self.training.model_age;
        }
    }

    pub fn update_model_age_from_input(&mut self) {
        let input = self.model_age_input.trim();
        self.training.model_age = if input.is_empty() {
            None
        } else {
            input.parse::<u8>().ok()
        };
        self.model_age_input_value = self.training.model_age;
    }

    pub fn prepare_canvas_job(&mut self) -> Option<CanvasJobSpec> {
        match self.seed_input.trim().parse::<u64>() {
            Ok(seed) => self.job.seed = seed,
            Err(error) => {
                self.notice = Some(format!("Invalid seed: {error}"));
                return None;
            }
        }
        match self.job.validate() {
            Ok(()) => Some(self.job.clone()),
            Err(error) => {
                self.notice = Some(error.to_string());
                None
            }
        }
    }

    pub fn plan_canvas(&mut self) {
        if let Some(job) = self.prepare_canvas_job() {
            self.notice = Some(format!(
                "Canvas plan preview only (job {} valid, no image generated)",
                job.id
            ));
            self.last_canvas_plan = Some(job);
        }
    }

    pub fn set_aspect_ratio(&mut self, width: u32, height: u32) {
        self.job.width = width;
        self.job.height = height;
    }

    pub fn use_canvas_source(&mut self, path: PathBuf) {
        self.job.source_image = Some(path.clone());
        self.notice = Some(format!("Canvas source set to {}", path.display()));
    }

    pub fn set_forge_dataset_root(&mut self, root: PathBuf) {
        if self.training.dataset_root != root {
            self.dataset = None;
            self.captions = None;
            self.dataset_scan_task = None;
            self.dataset_scanning = false;
        }
        self.training.dataset_root = root;
    }

    pub fn add_gallery_output(&mut self) {
        let path = gallery_path_from_input(&self.gallery_input);
        if path.is_file() {
            self.gallery.push(path.clone());
            self.notice = Some(format!("Added {}", path.display()));
            self.gallery_input.clear();
        } else {
            self.notice = Some("Choose an existing image output".into());
        }
    }

    pub fn scan_forge_dataset(&mut self) {
        let root = self.training.dataset_root.clone();
        let mode = self.training.dataset_mode;
        self.dataset_scan_root = root.clone();
        self.dataset_scanning = true;
        self.dataset_scan_task = Some(BackgroundTask::spawn(move || {
            scan_dataset(&root, mode).map_err(|error| error.to_string())
        }));
    }

    pub fn scan_forge_dataset_blocking(&mut self) {
        self.dataset_scan_task = None;
        self.dataset_scanning = false;
        let result = scan_dataset(&self.training.dataset_root, self.training.dataset_mode)
            .map_err(|error| error.to_string());
        self.apply_dataset_scan(result);
    }

    pub fn poll_dataset_scan(&mut self) {
        let outcome = self
            .dataset_scan_task
            .as_ref()
            .map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready(result)) => {
                let current = self.training.dataset_root == self.dataset_scan_root;
                self.dataset_scan_task = None;
                self.dataset_scanning = false;
                if current {
                    self.apply_dataset_scan(result);
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.dataset_scan_task = None;
                self.dataset_scanning = false;
                self.notice = Some("The dataset scan worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }
    }

    fn apply_dataset_scan(&mut self, result: Result<DatasetManifest, String>) {
        match result {
            Ok(dataset) => {
                self.captions = Some(CaptionQueue::from_dataset(&dataset));
                self.notice = Some(format!("Scanned {} dataset images", dataset.entries.len()));
                self.dataset = Some(dataset);
            }
            Err(error) => {
                self.dataset = None;
                self.captions = None;
                self.notice = Some(error);
            }
        }
    }

    pub fn has_forge_dataset(&self) -> bool {
        self.dataset.as_ref().is_some_and(|dataset| {
            dataset.root == self.training.dataset_root && !dataset.entries.is_empty()
        })
    }

    pub fn inspect_training_source(&mut self) {
        match self.training.inspect_source_lora() {
            Ok(source) => {
                self.training.rank = source.rank;
                match BaseModelKind::custom(source.base_model_id.clone()) {
                    Ok(base_model) => self.training.base_model = base_model,
                    Err(error) => {
                        self.notice = Some(error.to_string());
                        return;
                    }
                }
                self.notice = Some(format!(
                    "Source LoRA: {} tensors · rank {} · base {}",
                    source.tensor_count, source.rank, source.base_model_id
                ));
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn training_validation_error(&self) -> Option<String> {
        if self.training.mode == LoraTrainingMode::MakeUncensored && !self.has_forge_dataset() {
            return Some("Make uncensored requires a scanned dataset containing images".into());
        }
        self.training
            .validate()
            .and_then(|()| self.likeness.validate())
            .err()
            .map(|error| error.to_string())
    }

    pub fn validate_training(&mut self) {
        self.validation_attempted = true;
        self.notice = Some(match self.training_validation_error() {
            Some(error) => error,
            None => "LoRA v2 training configuration is valid".into(),
        });
    }

    pub fn prepare_training_job(&mut self) -> Option<TrainingJob> {
        self.validation_attempted = true;
        match self.training_validation_error() {
            Some(error) => {
                self.notice = Some(error);
                None
            }
            None => Some(TrainingJob::new(self.training.clone())),
        }
    }

    pub fn load_lora_record(&mut self) {
        match LoraRecord::read_from(self.lora_record_path.trim()) {
            Ok(record) => {
                self.signature_status = Some(if record.schema == "meais-lora-verify/2" {
                    "LoRA v2 record is structurally valid; supply a trusted key to authenticate it"
                        .into()
                } else {
                    "Legacy LoRA record loaded".into()
                });
                self.lora_record = Some(record);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn verify_lora_signature(&mut self) {
        let Some(record) = &self.lora_record else {
            return;
        };
        let result = (|| {
            let bytes =
                hex::decode(self.trusted_public_key.trim()).map_err(|error| error.to_string())?;
            let bytes: [u8; 32] = bytes
                .try_into()
                .map_err(|_| "Ed25519 public key must contain 32 bytes".to_owned())?;
            let key = ed25519_dalek::VerifyingKey::from_bytes(&bytes)
                .map_err(|error| error.to_string())?;
            record.verify(&key).map_err(|error| error.to_string())
        })();
        self.signature_status = Some(match result {
            Ok(()) => "Ed25519 signature verified with the trusted key".into(),
            Err(error) => format!("Signature verification failed: {error}"),
        });
    }

    pub fn verify_lora_hash(&mut self) {
        let Some(record) = &self.lora_record else {
            return;
        };
        match meais_images::forge::lora_record::verify_lora_file_hash(
            record,
            self.lora_file_path.trim(),
        ) {
            Ok(true) => {
                self.signature_status = Some("LoRA file hash matches the signed record".into())
            }
            Ok(false) => self.signature_status = Some("LoRA file hash mismatch".into()),
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn policy_summary(&self) -> String {
        match self.training.adult_context {
            AdultContext::General if self.training.mode != LoraTrainingMode::MakeUncensored => {
                "General policy gate: ready".into()
            }
            _ => {
                let estimator = FailClosedAgeEstimator;
                format!(
                    "Restricted policy gate: {} is required and fails closed when unavailable",
                    estimator.descriptor().name
                )
            }
        }
    }
}

#[derive(Default)]
pub struct VoiceTrainingState {
    pub config: VoiceTrainingConfig,
    pub clips: Vec<TrainingClip>,
    pub plan: Option<VoiceTrainingPlan>,
    pub manifest_path: Option<PathBuf>,
    pub error: Option<String>,
    pub notice: Option<String>,
    pub scanning: bool,
    scan_task: Option<BackgroundTask<Result<Vec<TrainingClip>, String>>>,
}

impl VoiceTrainingState {
    pub fn scan(&mut self) {
        self.error = None;
        self.notice = None;
        let dir = self.config.dataset_dir.clone();
        self.scanning = true;
        self.scan_task = Some(BackgroundTask::spawn(move || {
            scan_voice_dataset(&dir).map_err(|error| error.to_string())
        }));
    }

    pub fn poll_scan(&mut self) {
        let outcome = self.scan_task.as_ref().map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready(result)) => {
                self.scan_task = None;
                self.scanning = false;
                match result {
                    Ok(clips) => {
                        self.notice = Some(format!("Scanned {} voice clips", clips.len()));
                        self.clips = clips;
                    }
                    Err(error) => self.error = Some(error),
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.scan_task = None;
                self.scanning = false;
                self.error = Some("The voice dataset scan worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }
    }

    pub fn dry_run(&mut self) {
        self.error = None;
        self.notice = None;
        match dry_run_voice(&self.config) {
            Ok(plan) => {
                self.clips = plan.clips.clone();
                self.notice = Some(format!(
                    "Dry run ready: {} optimizer steps · {:.1} GiB VRAM estimated",
                    plan.optimizer_steps, plan.vram_estimate_gb
                ));
                self.plan = Some(plan);
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    pub fn save_manifest(&mut self, paths: &MeaisPaths) {
        self.error = None;
        self.notice = None;
        let id = voice_id(&self.config.voice_name);
        if id.is_empty() {
            self.error = Some("Voice name must contain a letter or number".into());
            return;
        }
        let output = paths
            .state()
            .join("voice-training")
            .join(format!("{id}-dry-run.json"));
        match write_dry_run_manifest(&self.config, &output) {
            Ok(plan) => {
                self.clips = plan.clips.clone();
                self.plan = Some(plan);
                self.manifest_path = Some(output.clone());
                self.notice = Some(format!("Saved dry-run manifest to {}", output.display()));
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    pub fn register_voice(&mut self, paths: &MeaisPaths) -> Option<VoiceProfile> {
        self.error = None;
        self.notice = None;
        let id = voice_id(&self.config.voice_name);
        if id.is_empty() {
            self.error = Some("Voice name must contain a letter or number".into());
            return None;
        }
        let result = (|| {
            let mut registry = VoiceRegistry::load(paths).map_err(|error| error.to_string())?;
            let mut profile = VoiceProfile::new(self.config.voice_name.trim(), "und");
            profile.description = "Voice trained in Model Forge".into();
            profile.engine_voice = Some(id);
            registry
                .create(profile.clone())
                .map_err(|error| error.to_string())?;
            registry.save().map_err(|error| error.to_string())?;
            Ok(profile)
        })();
        match result {
            Ok(profile) => {
                self.notice = Some(format!("Registered {} for Books narration", profile.name));
                Some(profile)
            }
            Err(error) => {
                self.error = Some(error);
                None
            }
        }
    }
}

pub struct DubbingViewState {
    pub input_path: String,
    pub output_path: String,
    pub work_dir: String,
    pub source_language: String,
    pub target_language: String,
    pub probe: Option<MediaProbeResult>,
    pub transcript_draft: Option<DiarizedTranscript>,
    pub probe_json_path: String,
    pub state: Option<DubbingJobState>,
    pub selected_stage: PipelineStage,
    pub checkpoint_path: String,
    pub translation_options: meais_dubbing::TranslationOptions,
    pub notice: Option<String>,
}

impl Default for DubbingViewState {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: "dubbed.mkv".into(),
            work_dir: "dubbing-work".into(),
            source_language: String::new(),
            target_language: "ru".into(),
            probe: None,
            transcript_draft: None,
            probe_json_path: String::new(),
            state: None,
            selected_stage: PipelineStage::Probe,
            checkpoint_path: format!("dubbing-work/{DEFAULT_CHECKPOINT_FILE}"),
            translation_options: meais_dubbing::TranslationOptions::default(),
            notice: None,
        }
    }
}

impl DubbingViewState {
    pub fn set_input_path(&mut self, path: PathBuf) {
        self.input_path = path.to_string_lossy().into_owned();
        self.probe = None;
    }

    pub fn set_project_path(&mut self, path: PathBuf) {
        self.checkpoint_path = path.to_string_lossy().into_owned();
    }

    pub fn build_config(&self) -> Result<DubbingJobConfig, String> {
        let target =
            LanguageCode::new(self.target_language.clone()).map_err(|error| error.to_string())?;
        let mut config = DubbingJobConfig::new(
            self.input_path.trim(),
            self.output_path.trim(),
            self.work_dir.trim(),
            target,
        );
        config.source_language = if self.source_language.trim().is_empty() {
            None
        } else {
            Some(
                LanguageCode::new(self.source_language.clone())
                    .map_err(|error| error.to_string())?,
            )
        };
        config.validate().map_err(|error| error.to_string())?;
        Ok(config)
    }

    pub fn probe_command(&self) -> CommandSpec {
        ffprobe_command("ffprobe", self.input_path.trim())
    }

    pub fn load_probe_json(&mut self) {
        let result = std::fs::read_to_string(self.probe_json_path.trim())
            .map_err(|error| error.to_string())
            .and_then(|json| parse_ffprobe_json(&json).map_err(|error| error.to_string()));
        match result {
            Ok(probe) => {
                if let Err(error) = probe.validate_for_dubbing() {
                    self.notice = Some(error.to_string());
                } else {
                    self.notice = Some("Media probe loaded".into());
                }
                self.probe = Some(probe);
            }
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn create_job(&mut self) {
        match self
            .build_config()
            .and_then(|config| DubbingJobState::new(config).map_err(|error| error.to_string()))
        {
            Ok(mut state) => {
                self.checkpoint_path = DubbingPipeline::checkpoint_path(&state.config)
                    .to_string_lossy()
                    .into_owned();
                if let Some(transcript) = self.transcript_draft.take() {
                    if let Some(record) = state
                        .stages
                        .iter_mut()
                        .find(|record| record.stage == PipelineStage::AsrAndDiarization)
                    {
                        record.artifacts.transcript = Some(transcript);
                    }
                }
                self.state = Some(state);
                self.notice = Some(format!("Created {} pipeline stages", PIPELINE_STAGES.len()));
            }
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn load_checkpoint(&mut self) {
        match DubbingJobState::load(self.checkpoint_path.trim()) {
            Ok(state) => {
                self.probe = state
                    .record(PipelineStage::Probe)
                    .and_then(|record| record.artifacts.probe.clone());
                self.state = Some(state);
                self.notice = Some("Checkpoint loaded".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn save_checkpoint(&mut self) {
        let Some(state) = &self.state else {
            return;
        };
        match state.save(self.checkpoint_path.trim()) {
            Ok(()) => self.notice = Some("Checkpoint saved".into()),
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn resume_stage(&self) -> Option<PipelineStage> {
        self.state.as_ref()?.next_pending_stage()
    }

    pub fn select_stage(&mut self, stage: PipelineStage) {
        self.selected_stage = stage;
    }

    pub fn apply_incoming_translation(&mut self, text: &str) {
        if text.trim().is_empty() {
            return;
        }
        let speaker = SpeakerId::new("chat-handoff")
            .unwrap_or_else(|_| SpeakerId::new("speaker").expect("valid speaker"));
        let segment = TranscriptSegment::new(speaker.clone(), 0, 4_000, text);
        let transcript = DiarizedTranscript {
            source_language: LanguageCode::new(self.source_language.clone()).ok(),
            speakers: vec![meais_dubbing::SpeakerProfile::new(speaker)],
            segments: vec![segment],
        };
        if let Some(state) = &mut self.state {
            if let Some(record) = state
                .stages
                .iter_mut()
                .find(|record| record.stage == PipelineStage::AsrAndDiarization)
            {
                record.artifacts.transcript = Some(transcript);
            }
        } else {
            self.transcript_draft = Some(transcript);
        }
        self.notice = Some("Translation handoff added to the transcript editor".into());
    }
}

struct ViewerInspection {
    metadata: Result<ImageMetadata, String>,
    histogram: Option<Histogram>,
    provenance: Result<ProvenanceBadge, String>,
}

pub struct ViewerViewState {
    pub folder_path: String,
    pub scan_options: FolderScanOptions,
    pub index: Option<FolderIndex>,
    pub filter_text: String,
    pub viewport: ViewportState,
    pub metadata: Option<ImageMetadata>,
    pub provenance: Option<ProvenanceBadge>,
    pub histogram: Option<Histogram>,
    pub worker_model_id: String,
    pub enlarge_output: String,
    pub enlarge_scale: EnlargeScale,
    pub enlarge_format: EnlargeOutputFormat,
    pub enlarge_tiles: u32,
    pub face_enhance: bool,
    pub clarity_output: String,
    pub clarity: ClarityRequest,
    pub batch: BatchConvertConfig,
    pub batch_plan: Option<BatchConvertPlan>,
    pub inspector_open: bool,
    pub notice: Option<String>,
    pub scanning: bool,
    pub inspecting: bool,
    scan_task: Option<BackgroundTask<Result<FolderIndex, String>>>,
    inspect_task: Option<BackgroundTask<ViewerInspection>>,
    pending_open: Option<PathBuf>,
}

impl Default for ViewerViewState {
    fn default() -> Self {
        Self {
            folder_path: String::new(),
            scan_options: FolderScanOptions {
                read_dimensions: true,
                ..FolderScanOptions::default()
            },
            index: None,
            filter_text: String::new(),
            viewport: ViewportState::default(),
            metadata: None,
            provenance: None,
            histogram: None,
            worker_model_id: "viewcraft-upscaler".into(),
            enlarge_output: "enlarged.png".into(),
            enlarge_scale: EnlargeScale::X4,
            enlarge_format: EnlargeOutputFormat::Png,
            enlarge_tiles: 256,
            face_enhance: false,
            clarity_output: "restored.png".into(),
            clarity: ClarityRequest::new(
                "viewcraft-upscaler",
                "input.png",
                "restored.png",
                ClarityMediaKind::Image,
            ),
            batch: BatchConvertConfig::default(),
            batch_plan: None,
            inspector_open: true,
            notice: None,
            scanning: false,
            inspecting: false,
            scan_task: None,
            inspect_task: None,
            pending_open: None,
        }
    }
}

impl ViewerViewState {
    pub fn open_folder(&mut self, path: PathBuf) {
        self.folder_path = path.to_string_lossy().into_owned();
        self.pending_open = None;
        self.scan();
    }

    pub fn scan(&mut self) {
        self.pending_open = None;
        let root = self.folder_path.trim().to_owned();
        let options = self.scan_options;
        self.scanning = true;
        self.notice = None;
        self.scan_task = Some(BackgroundTask::spawn(move || {
            FolderIndex::scan_with_options(&root, options).map_err(|error| error.to_string())
        }));
    }

    pub fn apply_filter(&mut self) {
        let Some(index) = &mut self.index else {
            return;
        };
        let mut filter = index.filter.clone();
        filter.text = self.filter_text.clone();
        if let Err(error) = index.set_filter(filter) {
            self.notice = Some(error.to_string());
        }
    }

    pub fn sort(&mut self, order: SortOrder, direction: SortDirection) {
        if let Some(index) = &mut self.index {
            if let Err(error) = index.set_sort(order, direction) {
                self.notice = Some(error.to_string());
            }
        }
    }

    pub fn select(&mut self, visible_index: usize) {
        if self
            .index
            .as_mut()
            .and_then(|index| index.select(visible_index))
            .is_some()
        {
            self.inspect_selected();
        }
    }

    pub fn selected_path(&self) -> Option<PathBuf> {
        self.index
            .as_ref()?
            .selected()
            .map(|entry| entry.path.clone())
    }

    pub fn open_asset(&mut self, path: &Path) {
        match FolderEntry::from_path(path.to_path_buf(), false) {
            Ok(entry) => {
                let mut index = FolderIndex::from_entries(path.to_path_buf(), vec![entry]);
                let _ = index.select_path(path);
                self.index = Some(index);
            }
            Err(error) => {
                self.notice = Some(error.to_string());
                return;
            }
        }
        if let Some(parent) = path.parent() {
            self.folder_path = parent.to_string_lossy().into_owned();
            self.scan();
            self.pending_open = Some(path.to_path_buf());
        } else {
            self.inspect_selected();
        }
    }

    pub fn inspect_selected(&mut self) {
        let Some(path) = self.selected_path() else {
            self.metadata = None;
            self.provenance = None;
            self.histogram = None;
            self.inspect_task = None;
            self.inspecting = false;
            return;
        };
        self.clarity.input_path = path.clone();
        self.enlarge_output = path
            .with_file_name(format!(
                "{}-enlarged.{}",
                path.file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("image"),
                self.enlarge_format.extension()
            ))
            .to_string_lossy()
            .into_owned();
        self.clarity_output = path
            .with_file_name(format!(
                "{}-clarity.png",
                path.file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("image")
            ))
            .to_string_lossy()
            .into_owned();
        self.metadata = None;
        self.provenance = None;
        self.histogram = None;
        self.inspecting = true;
        self.inspect_task = Some(BackgroundTask::spawn(move || {
            let metadata = inspect_metadata(&path).map_err(|error| error.to_string());
            let histogram = image::open(&path)
                .ok()
                .map(|image| Histogram::from_rgba_image(&image.into_rgba8()));
            let provenance =
                read_provenance_badge(&path).map_err(|error| error.to_string());
            ViewerInspection {
                metadata,
                histogram,
                provenance,
            }
        }));
    }

    pub fn poll_background(&mut self) -> bool {
        let scan_outcome = self.scan_task.as_ref().map(|task| task.poll());
        match scan_outcome {
            Some(TaskPoll::Ready(Ok(index))) => {
                self.scan_task = None;
                self.scanning = false;
                self.apply_scanned_index(index);
            }
            Some(TaskPoll::Ready(Err(error))) => {
                self.scan_task = None;
                self.scanning = false;
                self.notice = Some(error);
            }
            Some(TaskPoll::Disconnected) => {
                self.scan_task = None;
                self.scanning = false;
                self.notice = Some("The viewer folder scan worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }

        let inspect_outcome = self.inspect_task.as_ref().map(|task| task.poll());
        match inspect_outcome {
            Some(TaskPoll::Ready(inspection)) => {
                self.inspect_task = None;
                self.inspecting = false;
                match inspection.metadata {
                    Ok(metadata) => {
                        self.metadata = Some(metadata);
                        self.histogram = inspection.histogram;
                    }
                    Err(error) => self.notice = Some(error),
                }
                match inspection.provenance {
                    Ok(badge) => self.provenance = Some(badge),
                    Err(error) => self.notice = Some(error),
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.inspect_task = None;
                self.inspecting = false;
                self.notice = Some("The viewer inspector worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }

        self.scan_task.is_some() || self.inspect_task.is_some()
    }

    fn apply_scanned_index(&mut self, mut index: FolderIndex) {
        if let Some(target) = self.pending_open.take() {
            if index.select_path(&target).is_none() {
                match FolderEntry::from_path(target.clone(), false) {
                    Ok(entry) => {
                        index = FolderIndex::from_entries(target, vec![entry]);
                        let _ = index.first();
                    }
                    Err(error) => self.notice = Some(error.to_string()),
                }
            }
        } else {
            let _ = index.first();
        }
        self.notice = Some(format!("Indexed {} files", index.visible_len()));
        self.index = Some(index);
        self.inspect_selected();
    }

    pub fn enlarge_request(&self) -> Result<EnlargeRequest, String> {
        let request = EnlargeRequest {
            model_id: self.worker_model_id.clone(),
            input_path: self
                .selected_path()
                .ok_or_else(|| "Select an image first".to_owned())?,
            output_path: self.enlarge_output.clone().into(),
            scale: self.enlarge_scale,
            tile_size: self.enlarge_tiles,
            face_enhance: self.face_enhance,
            output_format: self.enlarge_format,
        };
        request.validate().map_err(|error| error.to_string())?;
        Ok(request)
    }

    pub fn clarity_request(&self) -> Result<ClarityRequest, String> {
        let mut request = self.clarity.clone();
        request.model_id = self.worker_model_id.clone();
        request.input_path = self
            .selected_path()
            .ok_or_else(|| "Select an image first".to_owned())?;
        request.output_path = self.clarity_output.clone().into();
        request.media_kind = if self
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.format)
            .is_some_and(MediaFormat::is_video)
        {
            ClarityMediaKind::Video
        } else {
            ClarityMediaKind::Image
        };
        request.validate().map_err(|error| error.to_string())?;
        Ok(request)
    }

    pub fn preview_enlarge_plan(&mut self) {
        self.notice = Some(match self.enlarge_request() {
            Ok(request) => format!(
                "Enlarge plan preview only (no output file written): {}× · {}",
                request.scale.factor(),
                request.output_path.display()
            ),
            Err(error) => error,
        });
    }

    pub fn preview_clarity_plan(&mut self) {
        self.notice = Some(match self.clarity_request() {
            Ok(request) => format!(
                "Clarity plan preview only (no output file written): {}",
                request.output_path.display()
            ),
            Err(error) => error,
        });
    }

    pub fn plan_batch(&mut self) {
        let inputs = self
            .index
            .as_ref()
            .map(|index| {
                index
                    .entries()
                    .iter()
                    .map(|entry| entry.path.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        match BatchConverter::new(self.batch.clone()).and_then(|converter| converter.plan(&inputs))
        {
            Ok(plan) => {
                self.notice = Some(format!(
                    "Batch plan preview only (no output files written): {} planned, {} skipped",
                    plan.planned_count(),
                    plan.skipped_count()
                ));
                self.batch_plan = Some(plan);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }
}

pub struct ModelsViewState {
    pub installed: Vec<InstalledModel>,
    pub catalog: Option<ModelCatalog>,
    pub bundled_catalog: Option<SuiteCatalog>,
    pub catalog_path: String,
    pub filter: String,
    pub selected: Option<String>,
    pub verification: BTreeMap<String, String>,
    pub verify_requested: Option<String>,
    pub license_gate: LicenseGate,
    pub notice: Option<String>,
    models_dir: PathBuf,
    verify_task: Option<BackgroundTask<(String, String)>>,
    bundled_download_tasks: Vec<(String, BackgroundTask<Result<meais_core::setup::SetupModelPlan, String>>)>,
}

impl ModelsViewState {
    pub fn new(paths: &MeaisPaths) -> Self {
        let installed = ModelStore::new(paths.models())
            .list_installed()
            .unwrap_or_default();
        let selected = installed.first().map(|model| model.descriptor.id.clone());
        let (bundled_catalog, catalog_error) = match SuiteCatalog::bundled() {
            Ok(catalog) => (Some(catalog), None),
            Err(error) => (None, Some(error.to_string())),
        };
        Self {
            installed,
            catalog: None,
            bundled_catalog,
            catalog_path: paths
                .models()
                .join("index.json")
                .to_string_lossy()
                .into_owned(),
            filter: String::new(),
            selected,
            verification: BTreeMap::new(),
            verify_requested: None,
            license_gate: LicenseGate::default(),
            notice: catalog_error,
            models_dir: paths.models().to_path_buf(),
            verify_task: None,
            bundled_download_tasks: Vec::new(),
        }
    }

    pub fn refresh(&mut self, paths: &MeaisPaths) {
        match ModelStore::new(paths.models()).list_installed() {
            Ok(installed) => {
                self.installed = installed;
                if self.selected.as_deref().is_none_or(|selected| {
                    !self
                        .installed
                        .iter()
                        .any(|model| model.descriptor.id == selected)
                }) {
                    self.selected = self
                        .installed
                        .first()
                        .map(|model| model.descriptor.id.clone());
                }
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn load_catalog(&mut self) {
        match ModelCatalog::open(self.catalog_path.trim()) {
            Ok(catalog) => {
                self.notice = Some(format!(
                    "Verified catalog serial {} with {} entries",
                    catalog.serial(),
                    catalog.entries().len()
                ));
                self.catalog = Some(catalog);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn verification_running(&self) -> bool {
        self.verify_task.is_some() || self.verify_requested.is_some()
    }

    pub fn bundled_downloads_running(&self) -> bool {
        !self.bundled_download_tasks.is_empty()
    }

    pub fn poll_verification(&mut self, runtime: &tokio::runtime::Runtime) {
        let outcome = self.verify_task.as_ref().map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready((model_id, message))) => {
                self.verify_task = None;
                self.verification.insert(model_id, message);
            }
            Some(TaskPoll::Disconnected) => {
                self.verify_task = None;
            }
            Some(TaskPoll::Pending) | None => {}
        }
        if self.verify_task.is_some() {
            return;
        }
        let Some(model_id) = self.verify_requested.take() else {
            return;
        };
        let store = ModelStore::new(&self.models_dir);
        self.verification.insert(
            model_id.clone(),
            "Verifying manifest and required checksums…".into(),
        );
        let future = async move {
            let result = run_model_verification(&store, &model_id).await;
            let message = match result {
                Ok(message) => message,
                Err(error) => format!("Verification failed: {error}"),
            };
            (model_id, message)
        };
        self.verify_task = Some(BackgroundTask::from_runtime(runtime, future));
    }

    pub fn download_bundled_model(
        &mut self,
        paths: &MeaisPaths,
        _jobs: &mut JobsState,
        model_id: &str,
    ) {
        let paths = paths.clone();
        let id = model_id.to_owned();
        self.bundled_download_tasks.push((
            id.clone(),
            BackgroundTask::spawn(move || {
                meais_core::setup::catalog_model_download_plan(&paths, &id, "Model Manager")
            }),
        ));
        self.notice = Some(format!("Resolving verified sources for {model_id}…"));
    }

    pub fn poll_bundled_downloads(&mut self, jobs: &mut JobsState) {
        let mut i = 0;
        while i < self.bundled_download_tasks.len() {
            let outcome = self.bundled_download_tasks[i].1.poll();
            match outcome {
                TaskPoll::Ready(result) => {
                    let (model_id, _) = self.bundled_download_tasks.remove(i);
                    let result = result.and_then(|plan| {
                        if !plan.download_available {
                            return Err(plan.download_error.unwrap_or_else(|| {
                                format!(
                                    "No verified download source is available for {model_id}"
                                )
                            }));
                        }
                        let mut count = 0;
                        for file in plan.files {
                            jobs.queue_download(DownloadJob::new(
                                plan.id.clone(),
                                file.url,
                                file.destination,
                                file.sha256,
                                Some(file.size_bytes),
                            ))?;
                            count += 1;
                        }
                        Ok(count)
                    });
                    self.notice = Some(match result {
                        Ok(count) => format!("Queued {count} verified files for {model_id}"),
                        Err(error) => error,
                    });
                }
                TaskPoll::Disconnected => {
                    let (model_id, _) = self.bundled_download_tasks.remove(i);
                    self.notice = Some(format!(
                        "Resolving download sources for {model_id} failed unexpectedly"
                    ));
                }
                TaskPoll::Pending => i += 1,
            }
        }
    }
}

async fn run_model_verification(
    store: &ModelStore,
    model_id: &str,
) -> Result<String, String> {
    let descriptor = store
        .read_model(model_id)
        .map_err(|error| error.to_string())?;
    descriptor.validate().map_err(|error| error.to_string())?;
    let root = store
        .resolve_model_path(model_id)
        .map_err(|error| error.to_string())?;
    let required = descriptor.required_files().cloned().collect::<Vec<_>>();
    let mut verified = 0_usize;
    for file in required {
        let path = root.join(&file.path);
        if verify_file_sha256(&path, &file.sha256)
            .await
            .map_err(|error| error.to_string())?
        {
            verified += 1;
        } else {
            return Err(format!("Checksum mismatch: {}", path.display()));
        }
    }
    Ok(format!(
        "Manifest valid · {verified} required checksums verified"
    ))
}

pub struct SettingsViewState {
    pub command_query: String,
    pub command_selection: usize,
    pub license_gate: LicenseGate,
    pub reduce_motion: bool,
    pub language: Language,
    pub autosave_enabled: bool,
    pub autosave_interval_seconds: u64,
    pub project_export_output: String,
}

impl Default for SettingsViewState {
    fn default() -> Self {
        Self {
            command_query: String::new(),
            command_selection: 0,
            license_gate: LicenseGate::default(),
            reduce_motion: false,
            language: Language::detect(),
            autosave_enabled: true,
            autosave_interval_seconds: 30,
            project_export_output: String::new(),
        }
    }
}

pub fn default_base_model_id() -> &'static str {
    DEFAULT_BASE_MODEL_ID
}

fn strip_wrapping_quotes(value: &str) -> &str {
    let trimmed = value.trim();
    for quote in ['"', '\''] {
        if trimmed.len() >= 2 && trimmed.starts_with(quote) && trimmed.ends_with(quote) {
            return trimmed[1..trimmed.len() - 1].trim();
        }
    }
    trimmed
}

fn gallery_path_from_input(input: &str) -> PathBuf {
    let mut value = strip_wrapping_quotes(input);
    if value
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("file://"))
    {
        value = &value[7..];
        #[cfg(windows)]
        {
            let bytes = value.as_bytes();
            if bytes.len() >= 3
                && bytes[0] == b'/'
                && bytes[1].is_ascii_alphabetic()
                && bytes[2] == b':'
            {
                value = &value[1..];
            }
        }
    }
    PathBuf::from(strip_wrapping_quotes(value))
}

#[cfg(test)]
mod tests {
    use super::{gallery_path_from_input, ImagesViewState};
    use std::path::{Path, PathBuf};

    #[test]
    fn gallery_path_input_strips_quotes_and_file_urls() {
        assert_eq!(
            gallery_path_from_input(r#"  "file:///tmp/out.png" "#),
            PathBuf::from("/tmp/out.png")
        );
        assert_eq!(
            gallery_path_from_input("'/tmp/quoted image.png'"),
            PathBuf::from("/tmp/quoted image.png")
        );
        assert_eq!(
            gallery_path_from_input("FILE:///tmp/upper.png"),
            PathBuf::from("/tmp/upper.png")
        );
        assert_eq!(
            gallery_path_from_input("plain.png"),
            PathBuf::from("plain.png")
        );
        assert_eq!(
            gallery_path_from_input("日本語のファイル.png"),
            PathBuf::from("日本語のファイル.png")
        );
    }

    #[test]
    fn add_gallery_output_registers_cleaned_existing_file() {
        let directory = tempfile::tempdir().expect("temp dir");
        let image = directory.path().join("gallery image.png");
        std::fs::write(&image, b"png-bytes").unwrap();

        let mut state = ImagesViewState {
            gallery_input: format!("\"file://{}\"", image.display()),
            ..Default::default()
        };
        state.add_gallery_output();

        assert_eq!(state.gallery, vec![image]);
        assert!(state.gallery_input.is_empty());
        let missing = Path::new("/definitely/missing.png");
        state.gallery_input = format!("\"{}\"", missing.display());
        state.add_gallery_output();
        assert_eq!(state.gallery.len(), 1);
    }

    #[test]
    fn background_task_reports_pending_ready_and_disconnected_transitions() {
        use super::{BackgroundTask, TaskPoll};

        let (sender, receiver) = std::sync::mpsc::channel();
        let task = BackgroundTask { receiver };
        assert_eq!(task.poll(), TaskPoll::Pending);
        sender.send(42).expect("send value");
        assert_eq!(task.poll(), TaskPoll::Ready(42));
        assert_eq!(task.poll(), TaskPoll::Pending);
        drop(sender);
        assert_eq!(task.poll(), TaskPoll::Disconnected);

        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let runtime_task = BackgroundTask::from_runtime(&runtime, async { "done".to_owned() });
        for _ in 0..1_000 {
            if let TaskPoll::Ready(value) = runtime_task.poll() {
                assert_eq!(value, "done");
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("runtime background task did not complete");
    }

    #[test]
    fn viewer_scan_and_inspection_decode_off_the_calling_thread() {
        use super::ViewerViewState;

        let directory = tempfile::tempdir().expect("temp dir");
        for index in 0..3u8 {
            let image = image::RgbaImage::from_pixel(
                64,
                48,
                image::Rgba([40 + index * 50, 100, 180, 255]),
            );
            image
                .save(directory.path().join(format!("photo-{index}.png")))
                .expect("save png");
        }
        std::fs::write(directory.path().join("notes.txt"), b"not an image").expect("txt");

        let mut viewer = ViewerViewState::default();
        let started = std::time::Instant::now();
        viewer.open_folder(directory.path().to_path_buf());
        assert!(started.elapsed() < std::time::Duration::from_millis(500));
        assert!(viewer.scanning);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while viewer.poll_background() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(!viewer.scanning);
        assert!(!viewer.inspecting);
        let index = viewer.index.as_ref().expect("folder index");
        assert_eq!(index.visible_len(), 3);
        assert!(viewer.metadata.is_some());
        assert_eq!(
            viewer.histogram.as_ref().map(|h| h.total_pixels),
            Some(64 * 48)
        );

        let target = directory.path().join("photo-2.png");
        viewer.open_asset(&target);
        assert_eq!(viewer.selected_path().as_deref(), Some(target.as_path()));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while viewer.poll_background() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(
            viewer.histogram.as_ref().map(|h| h.total_pixels),
            Some(64 * 48)
        );
        assert!(viewer
            .metadata
            .as_ref()
            .and_then(|m| m.format)
            .is_some());
    }

    #[test]
    fn forge_dataset_scan_updates_state_after_background_completion() {
        let directory = tempfile::tempdir().expect("temp dir");
        for index in 0..5u8 {
            let image = image::RgbaImage::from_pixel(
                96,
                96,
                image::Rgba([index * 40, 120, 200, 255]),
            );
            image
                .save(directory.path().join(format!("img-{index}.png")))
                .expect("save png");
        }

        let mut images = ImagesViewState::default();
        images.training.dataset_mode = meais_images::forge::DatasetMode::Expert;
        images.set_forge_dataset_root(directory.path().to_path_buf());
        images.scan_forge_dataset();
        assert!(images.dataset_scanning);
        assert!(images.dataset.is_none());

        for _ in 0..5_000 {
            images.poll_dataset_scan();
            if !images.dataset_scanning {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(!images.dataset_scanning);
        assert_eq!(
            images.dataset.as_ref().map(|d| d.entries.len()),
            Some(5),
            "notice: {:?}",
            images.notice
        );
        assert_eq!(images.notice.as_deref(), Some("Scanned 5 dataset images"));
        assert!(images.captions.is_some());
    }

    #[test]
    fn model_checksum_verification_runs_via_background_polling() {
        use super::{ModelsViewState, MeaisPaths};

        let directory = tempfile::tempdir().expect("temp dir");
        let paths = MeaisPaths::from_home(directory.path().join("home"));
        let model_dir = paths.models().join("test-model");
        std::fs::create_dir_all(&model_dir).expect("model dir");
        std::fs::write(model_dir.join("weights.gguf"), b"hello world").expect("weights");
        std::fs::write(
            model_dir.join("meais-model.json"),
            serde_json::json!({
                "schema": "meais-model/1",
                "id": "test-model",
                "name": "Test model",
                "version": "1",
                "kind": "llm",
                "license": {"spdx": "MIT"},
                "files": [{
                    "path": "weights.gguf",
                    "sha256": "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9",
                    "size_bytes": 11,
                    "required": true
                }]
            })
            .to_string(),
        )
        .expect("descriptor");

        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let mut models = ModelsViewState::new(&paths);
        models.verify_requested = Some("test-model".into());
        models.poll_verification(&runtime);
        assert!(models.verify_requested.is_none());
        let wait_for_message = |models: &mut ModelsViewState| {
            for _ in 0..5_000 {
                models.poll_verification(&runtime);
                if !models.verification_running() {
                    return models.verification.get("test-model").cloned();
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            None
        };
        assert_eq!(
            wait_for_message(&mut models).as_deref(),
            Some("Manifest valid · 1 required checksums verified")
        );

        std::fs::write(model_dir.join("weights.gguf"), b"tampered").expect("tamper weights");
        models.verify_requested = Some("test-model".into());
        let result = wait_for_message(&mut models);
        assert!(
            result
                .as_deref()
                .is_some_and(|message| message.starts_with("Verification failed: Checksum mismatch")),
            "unexpected verification result: {result:?}"
        );
    }

    #[test]
    fn viewer_plan_previews_never_write_output_files() {
        use super::{FolderEntry, FolderIndex, ViewerViewState};

        let directory = tempfile::tempdir().expect("temp dir");
        let input = directory.path().join("source.png");
        image::RgbaImage::from_pixel(8, 8, image::Rgba([12, 24, 48, 255]))
            .save(&input)
            .expect("save png");

        let mut state = ViewerViewState::default();
        state.preview_enlarge_plan();
        assert_eq!(state.notice.as_deref(), Some("Select an image first"));
        state.preview_clarity_plan();
        assert_eq!(state.notice.as_deref(), Some("Select an image first"));

        let entry = FolderEntry::from_path(input, false).expect("folder entry");
        let mut index = FolderIndex::from_entries(directory.path().to_path_buf(), vec![entry]);
        index.select(0);
        state.index = Some(index);
        let enlarge_out = directory.path().join("enlarged-out.png");
        let clarity_out = directory.path().join("clarity-out.png");
        state.enlarge_output = enlarge_out.to_string_lossy().into_owned();
        state.clarity_output = clarity_out.to_string_lossy().into_owned();

        state.preview_enlarge_plan();
        assert!(state.notice.as_deref().is_some_and(|notice| {
            notice.starts_with("Enlarge plan preview only (no output file written):")
        }));
        assert!(!enlarge_out.exists());

        state.preview_clarity_plan();
        assert!(state.notice.as_deref().is_some_and(|notice| {
            notice.starts_with("Clarity plan preview only (no output file written):")
        }));
        assert!(!clarity_out.exists());

        state.batch.output_directory = directory.path().join("batch-out");
        state.batch.dry_run = false;
        state.plan_batch();
        assert!(state.batch_plan.is_some());
        assert_eq!(
            state.notice.as_deref(),
            Some("Batch plan preview only (no output files written): 1 planned, 0 skipped")
        );
        assert!(!state.batch.output_directory.exists());
    }

    #[test]
    fn books_narration_and_assembly_previews_only_report_plans() {
        use meais_books::audiobook::model::AudioSegmentRef;

        let directory = tempfile::tempdir().expect("temp dir");
        let source = directory.path().join("book.txt");
        std::fs::write(&source, "Chapter One\n\nA paragraph for narration preview.\n")
            .expect("write txt");
        let output = directory.path().join("audiobook.m4b");

        let paths = meais_core::MeaisPaths::from_home(directory.path().join("home"));
        let mut state = super::BooksViewState {
            source_path: source.to_string_lossy().into_owned(),
            audiobook_output: output.to_string_lossy().into_owned(),
            ..super::BooksViewState::new(&paths)
        };
        state.load_book();
        let book = state.book.as_mut().expect("book ingested");
        book.chapters[0].audio = Some(AudioSegmentRef::new("chapter.wav", 2000, 24_000, 1));
        state.selected_voice = Some(uuid::Uuid::new_v4());
        state.selected_chapter = 0;

        state.queue_chapter();
        let queued = state.narration_queue.len();
        assert!(queued > 0);
        assert_eq!(
            state.notice,
            Some(format!(
                "Narration plan preview only (no audio generated): {queued} segments"
            ))
        );

        state.plan_assembly();
        assert!(state.assembly.is_some());
        assert_eq!(
            state.notice.as_deref(),
            Some("Assembly plan preview only (no audiobook file written): 0.0 minutes")
        );
        assert!(!output.exists());
        assert!(!directory.path().join("segments").exists());
    }

    #[test]
    fn canvas_plan_preview_states_no_image_was_generated() {
        let mut state = super::ImagesViewState::default();
        state.job.prompt = "A lighthouse at dusk".into();
        state.plan_canvas();
        assert!(state.last_canvas_plan.is_some());
        assert!(state.notice.as_deref().is_some_and(|notice| {
            notice.contains("plan preview only") && notice.contains("no image generated")
        }));
    }
}
