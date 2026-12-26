use crate::i18n::Language;
use crate::jobs::JobsState;
use crate::ui::ThumbnailCache;
use crate::ui::ToastCenter;
use crate::ui::ToastKind;
use chrono::DateTime;
use chrono::Utc;
use meais_chat_engine::ChatStore;
use meais_chat_engine::CrossTabCommand;
use meais_chat_engine::CrossTabDispatch;
use meais_chat_engine::CrossTabDispatcher;
use meais_core::automode::generation_preset;
use meais_core::automode::lora_preset;
use meais_core::automode::voice_preset;
use meais_core::automode::HardwareCapacity;
use meais_core::gpu_lock::GpuLock;
use meais_core::gpu_lock::GpuLockQueueState;
use meais_core::hardware::HardwareProfile;
use meais_core::license_gate::LicenseGate;
use meais_core::mdl::{P2pConfig, P2pSeederManager, P2pSeederStatus};
use meais_core::MeaisPaths;
use meais_images::forge::BaseModelKind;
use meais_viewer::handoff::ViewerHandoffDispatcher;
use meais_viewer::handoff::ViewerHandoffEnvelope;
use serde::Deserialize;
use serde::Serialize;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::TryRecvError;
use std::time::{Duration, Instant};

use super::models::AutomaticApplyKey;
use super::{
    AutomaticTask, BooksMode, BooksViewState, ChatViewState, DubbingViewState, ImagesViewState,
    LoraStudioTab, ModelsViewState, RightPanelViewState, ViewerViewState, VoiceTrainingState,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudioTab {
    Chat,
    Books,
    CanvasStudio,
    LoraStudio,
    DubStudio,
    Viewer,
}

impl StudioTab {
    pub const ALL: [Self; 6] = [
        Self::Chat,
        Self::Books,
        Self::CanvasStudio,
        Self::LoraStudio,
        Self::DubStudio,
        Self::Viewer,
    ];

    pub fn title(self, language: Language) -> &'static str {
        crate::i18n::t(
            language,
            match self {
                Self::Chat => "Chat",
                Self::Books => "Books",
                Self::CanvasStudio => "Canvas Studio",
                Self::LoraStudio => "LoRA Studio",
                Self::DubStudio => "Dub Studio",
                Self::Viewer => "Viewer",
            },
        )
    }

    pub fn subtitle(self, language: Language) -> &'static str {
        crate::i18n::t(
            language,
            match self {
                Self::Chat => "MEAIS Chat · local conversations",
                Self::Books => "Books · narration and drafting",
                Self::CanvasStudio => "Canvas Studio · image generation",
                Self::LoraStudio => "LoRA Studio · image and voice adapters",
                Self::DubStudio => "Dub Studio · resumable local pipelines",
                Self::Viewer => "Viewer · inspection and restoration",
            },
        )
    }

    pub fn shortcut_index(self) -> usize {
        match self {
            Self::Chat => 1,
            Self::Books => 2,
            Self::CanvasStudio => 3,
            Self::LoraStudio => 4,
            Self::DubStudio => 5,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    #[default]
    Optimal,
    Low,
    Medium,
    High,
}

impl QualityPreset {
    pub const ALL: [Self; 4] = [Self::Optimal, Self::Low, Self::Medium, Self::High];

    pub fn label(self, language: Language) -> &'static str {
        crate::i18n::t(
            language,
            match self {
                Self::Optimal => "Optimal for your hardware",
                Self::Low => "Low",
                Self::Medium => "Medium",
                Self::High => "High",
            },
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct P2pSettings {
    pub fallback_enabled: bool,
    pub seeding_enabled: bool,
    /// A positive KiB/s limit. None means unlimited.
    pub upload_limit_kib_s: Option<u64>,
    pub pause_during_gpu_work: bool,
}

impl From<P2pConfig> for P2pSettings {
    fn from(config: P2pConfig) -> Self {
        Self {
            fallback_enabled: config.fallback_enabled,
            seeding_enabled: config.seeding_enabled,
            upload_limit_kib_s: config.upload_limit_kib_s,
            pause_during_gpu_work: config.pause_during_gpu_work,
        }
    }
}

impl Default for P2pSettings {
    fn default() -> Self {
        P2pConfig::default().into()
    }
}

impl P2pSettings {
    pub fn config(&self) -> P2pConfig {
        P2pConfig {
            fallback_enabled: self.fallback_enabled,
            seeding_enabled: self.seeding_enabled,
            upload_limit_kib_s: self.upload_limit_kib_s,
            pause_during_gpu_work: self.pause_during_gpu_work,
        }
    }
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
    pub(super) receiver: Receiver<T>,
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
    pub p2p_seeder: P2pSeederManager,
    p2p_seeder_task: Option<BackgroundTask<(P2pSettings, Result<(), String>)>>,
    p2p_applied: Option<P2pSettings>,
    p2p_models_refreshed_at: Option<Instant>,
    p2p_last_status_refresh: Option<Instant>,
    p2p_last_gpu_error: Option<String>,
    pub quality_preset: QualityPreset,
    pub wizard: crate::setup_wizard::SetupWizardState,
    pub jobs: JobsState,
    pub thumbnails: ThumbnailCache,
    pub toasts: ToastCenter,
    pub(crate) session_revision: u64,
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
        let exports = paths.home().join("exports");
        let mut dubbing = DubbingViewState::default();
        let dubbing_work = paths.state().join("dubbing").join("work");
        dubbing.output_path = exports
            .join("dubbing")
            .join("dubbed.mkv")
            .to_string_lossy()
            .into_owned();
        dubbing.work_dir = dubbing_work.to_string_lossy().into_owned();
        dubbing.checkpoint_path = dubbing_work
            .join(meais_dubbing::DEFAULT_CHECKPOINT_FILE)
            .to_string_lossy()
            .into_owned();
        let mut viewer = ViewerViewState::default();
        let viewer_output: PathBuf = exports.join("viewer");
        viewer.batch.output_directory = viewer_output.clone();
        viewer.enlarge_output = viewer_output
            .join("enlarged.webp")
            .to_string_lossy()
            .into_owned();
        viewer.clarity_output = viewer_output
            .join("restored.webp")
            .to_string_lossy()
            .into_owned();
        let hardware = HardwareSnapshot::probe();
        let gpu_lock = GpuLockSnapshot::read(&paths);
        let wizard = crate::setup_wizard::SetupWizardState::new(&paths, &hardware);
        let overlay = wizard.should_show().then_some(Overlay::SetupWizard);
        let p2p_seeder = P2pSeederManager::new(settings.p2p.config());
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
            dubbing,
            viewer,
            models,
            settings,
            p2p_seeder,
            p2p_seeder_task: None,
            p2p_applied: None,
            p2p_models_refreshed_at: None,
            p2p_last_status_refresh: None,
            p2p_last_gpu_error: None,
            quality_preset: QualityPreset::Optimal,
            wizard,
            jobs,
            thumbnails: ThumbnailCache::default(),
            toasts: ToastCenter::default(),
            session_revision: 1,
        }
    }

    /// UI input and completed background state transitions increment this once;
    /// autosave can then skip expensive snapshots while nothing has changed.
    pub(crate) fn mark_session_dirty(&mut self) {
        self.session_revision = self.session_revision.wrapping_add(1);
    }

    pub fn set_nsfw_enabled(&mut self, enabled: bool) {
        self.mark_session_dirty();
        self.settings.nsfw_enabled = enabled;
        self.images.set_nsfw_enabled(enabled);
    }

    pub fn apply_automatic_mode(&mut self) {
        if !self.right_panel.automatic {
            self.right_panel.last_automatic = None;
            return;
        }
        let task = match self.active_tab {
            StudioTab::CanvasStudio => AutomaticTask::Canvas,
            StudioTab::LoraStudio => match self.images.lora_studio_tab {
                LoraStudioTab::Image => AutomaticTask::ImageLora,
                LoraStudioTab::Voice => AutomaticTask::VoiceLora,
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
            AutomaticTask::VoiceLora if !self.voices.clips.is_empty() => {
                Some(self.voices.clips.len())
            }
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
            AutomaticTask::VoiceLora => {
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
        self.right_panel.set_collapsed(collapsed);
    }

    pub fn set_expert_mode(&mut self, enabled: bool) {
        self.right_panel.set_manual_settings(enabled);
    }

    pub fn expert_mode(&self) -> bool {
        self.right_panel.manual_settings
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

    pub fn p2p_status(&self) -> P2pSeederStatus {
        self.p2p_seeder.status()
    }

    pub fn poll_p2p(&mut self, runtime: &tokio::runtime::Runtime, active_generation: bool) {
        let gpu_busy = match self.gpu_lock.error.clone() {
            Some(error) => {
                // An unknown lock state must never resume seeding during GPU work.
                if self.p2p_last_gpu_error.as_deref() != Some(error.as_str()) {
                    self.error_toast(format!("P2P GPU precaution: {error}"));
                    self.p2p_last_gpu_error = Some(error);
                }
                true
            }
            None => active_generation || self.gpu_lock.state.is_some(),
        };
        let refresh_interval = self
            .p2p_last_status_refresh
            .as_ref()
            .is_none_or(|last| last.elapsed() >= Duration::from_secs(1));
        if refresh_interval || gpu_busy {
            self.p2p_seeder.set_gpu_busy(gpu_busy);
            self.p2p_last_status_refresh = Some(Instant::now());
        }
        let config_changed = self.p2p_applied.as_ref() != Some(&self.settings.p2p);
        let models_due = self.settings.p2p.seeding_enabled
            && self
                .p2p_models_refreshed_at
                .is_none_or(|last| last.elapsed() >= Duration::from_secs(10));
        if let Some(result) = self.p2p_seeder_task.as_ref().map(BackgroundTask::poll) {
            match result {
                TaskPoll::Ready((applied, result)) => {
                    self.p2p_applied = Some(applied);
                    self.p2p_seeder_task = None;
                    if let Err(error) = result {
                        self.error_toast(format!("P2P: {error}"));
                    }
                }
                TaskPoll::Disconnected => {
                    self.p2p_seeder_task = None;
                    self.error_toast("P2P seeder task disconnected");
                }
                TaskPoll::Pending => return,
            }
        }
        if self.p2p_seeder_task.is_some() || (!config_changed && !models_due) {
            return;
        }
        self.jobs
            .download_queue
            .set_p2p_config(self.settings.p2p.config());
        let settings = self.settings.p2p.clone();
        let config = settings.config();
        let seeder = self.p2p_seeder.clone();
        let models = if self.settings.p2p.seeding_enabled {
            let installed: std::collections::BTreeSet<String> =
                meais_core::mdl::ModelStore::new(self.paths.models())
                    .list_installed()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|model| model.descriptor.id)
                    .collect();
            let mut models = Vec::new();
            if let Some(catalog) = &self.right_panel.catalog {
                for model in &catalog.models {
                    if !installed.contains(&model.descriptor.id) {
                        continue;
                    }
                    let root = self.paths.models().join(&model.descriptor.id);
                    for file in &model.descriptor.files {
                        if let Ok(Some(file)) = meais_core::mdl::P2pSeedModel::from_signed_file(
                            catalog,
                            &model.descriptor.id,
                            &root,
                            &file.path,
                        ) {
                            models.push(file);
                        }
                    }
                }
            }
            models
        } else {
            Vec::new()
        };
        self.p2p_models_refreshed_at = Some(Instant::now());
        self.p2p_seeder_task = Some(BackgroundTask::from_runtime(runtime, async move {
            let result = seeder
                .set_config(config, models)
                .await
                .map_err(|e| e.to_string());
            (settings, result)
        }));
    }

    /// Queue the active P2P configuration before launching any queued download.
    pub fn prepare_download_p2p(&mut self, runtime: &tokio::runtime::Runtime) {
        self.jobs
            .download_queue
            .set_p2p_config(self.settings.p2p.config());
        if self.p2p_applied.is_none() && self.p2p_seeder_task.is_none() {
            let settings = self.settings.p2p.clone();
            let seeder = self.p2p_seeder.clone();
            self.p2p_seeder_task = Some(BackgroundTask::from_runtime(runtime, async move {
                let result = seeder
                    .set_config(settings.config(), Vec::new())
                    .await
                    .map_err(|e| e.to_string());
                (settings, result)
            }));
        }
    }

    pub fn poll_background_tasks(&mut self, runtime: &tokio::runtime::Runtime) -> bool {
        let viewer_busy = self.viewer.poll_background();
        self.images.poll_dataset_scan();
        self.images.poll_auto_dataset();
        self.voices.poll_scan();
        self.voices.poll_prepare();
        self.models.poll_verification(runtime);
        self.models.poll_bundled_downloads(&mut self.jobs);
        self.wizard.poll_background(&mut self.jobs);
        viewer_busy
            || self.images.dataset_scanning
            || self.images.auto_dataset_running()
            || self.voices.scanning
            || self.voices.preparing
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
            self.mark_session_dirty();
            self.apply_dispatch(dispatch);
        }
        while let Some(envelope) = self.cross_tab.viewer_dispatcher.try_next() {
            self.mark_session_dirty();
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
                self.images.lora_studio_tab = LoraStudioTab::Image;
                self.images.incoming_caption = Some((caption, asset_path));
                self.active_tab = StudioTab::LoraStudio;
            }
            CrossTabCommand::SendToDubbingTranslate {
                text,
                source_language,
                target_language,
            } => {
                self.dubbing.source_language = source_language.unwrap_or_default();
                self.dubbing.target_language = target_language;
                self.dubbing.apply_incoming_translation(&text);
                self.active_tab = StudioTab::DubStudio;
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
                self.active_tab = StudioTab::DubStudio;
            }
        }
        self.toast("Viewer handoff received");
    }
}

trait DispatchTargetTitle {
    fn target_title(&self) -> &'static str;
}

impl DispatchTargetTitle for CrossTabDispatch {
    fn target_title(&self) -> &'static str {
        match self.target {
            meais_chat_engine::CrossTabTarget::Books => "Books",
            meais_chat_engine::CrossTabTarget::Images => "Canvas Studio",
            meais_chat_engine::CrossTabTarget::Dubbing => "Dub Studio",
            meais_chat_engine::CrossTabTarget::Viewer => "Viewer",
        }
    }
}

pub struct SettingsViewState {
    pub p2p: P2pSettings,
    pub nsfw_enabled: bool,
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
            p2p: P2pSettings::default(),
            nsfw_enabled: false,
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
