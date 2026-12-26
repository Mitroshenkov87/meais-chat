use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use meais_books::audiobook::assembly::AssemblyPlan;
use meais_books::audiobook::model::{BookProject, ExportFormat};
use meais_books::audiobook::voice_training::{
    TrainingClip, VoiceTrainingConfig, VoiceTrainingPlan,
};
use meais_books::plotweaver::bible::PlotProject;
use meais_books::plotweaver::continuity::ContinuityReport;
use meais_books::plotweaver::export::ManuscriptFormat;
use meais_chat_engine::{SessionMetadata, SidecarConfig, StoredSession};
use meais_core::session::SessionStore;
use meais_dubbing::media::MediaProbeResult;
use meais_dubbing::segments::DiarizedTranscript;
use meais_dubbing::{DubbingJobState, PipelineStage, TranslationOptions};
use meais_images::canvas::CanvasJobSpec;
use meais_images::forge::{
    CaptionQueue, DatasetManifest, LoraRecord, LoraTrainingConfig, QualityGateConfig,
};
use meais_viewer::browser::{FolderIndex, FolderScanOptions};
use meais_viewer::metadata::{ImageMetadata, ProvenanceBadge};
use meais_viewer::{
    BatchConvertConfig, BatchConvertPlan, ClarityRequest, EnlargeOutputFormat, EnlargeScale,
    ViewportState,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::i18n::Language;
use crate::jobs::DownloadFormState;
use crate::state::{AppState, BooksMode, LoraStudioTab, QualityPreset, StudioTab};

const CHANGE_DEBOUNCE: Duration = Duration::from_secs(2);
const SNAPSHOT_POLL: Duration = Duration::from_secs(1);

type SaveRequest = (u64, SessionSnapshot);
type SaveResult = (u64, io::Result<DateTime<Utc>>);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub active_tab: StudioTab,
    pub sidebar_collapsed: bool,
    pub right_panel: RightPanelSnapshot,
    pub chat: ChatSnapshot,
    pub books: BooksSnapshot,
    pub images: ImagesSnapshot,
    pub voices: VoicesSnapshot,
    pub dubbing: DubbingSnapshot,
    pub viewer: ViewerSnapshot,
    pub download_form: DownloadFormState,
    pub settings: SettingsSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RightPanelSnapshot {
    pub collapsed: bool,
    #[serde(default)]
    pub explicit: bool,
    pub automatic: bool,
    pub manual_settings: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSnapshot {
    pub sessions: Vec<SessionMetadata>,
    pub selected_session: Option<String>,
    pub session: Option<StoredSession>,
    pub composer: String,
    pub viewer_asset_path: String,
    pub new_title: String,
    pub rename_title: String,
    pub sampling_preset: meais_chat_engine::SamplingPreset,
    pub sidecar_config: SidecarConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BooksSnapshot {
    pub mode: BooksMode,
    pub source_path: String,
    pub book: Option<BookProject>,
    pub selected_chapter: usize,
    pub incoming_text: String,
    pub selected_voice: Option<Uuid>,
    pub apply_russian_stress: bool,
    pub normalize_text: bool,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImagesSnapshot {
    pub lora_studio_tab: LoraStudioTab,
    #[serde(default)]
    pub merge: crate::state::LoraMergeState,
    pub job: CanvasJobSpec,
    pub seed_input: String,
    pub last_canvas_plan: Option<CanvasJobSpec>,
    pub gallery: Vec<PathBuf>,
    pub gallery_input: String,
    pub training: LoraTrainingConfig,
    pub model_age_input: String,
    pub dataset: Option<DatasetManifest>,
    pub captions: Option<CaptionQueue>,
    pub likeness: QualityGateConfig,
    pub lora_record_path: String,
    pub lora_file_path: String,
    pub trusted_public_key: String,
    pub lora_record: Option<LoraRecord>,
    pub signature_status: Option<String>,
    pub incoming_caption: Option<(String, PathBuf)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoicesSnapshot {
    pub config: VoiceTrainingConfig,
    pub clips: Vec<TrainingClip>,
    pub plan: Option<VoiceTrainingPlan>,
    pub manifest_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubbingSnapshot {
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
    pub translation_options: TranslationOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewerSnapshot {
    pub folder_path: String,
    pub scan_options: FolderScanOptions,
    pub index: Option<FolderIndex>,
    pub filter_text: String,
    pub viewport: ViewportState,
    pub metadata: Option<ImageMetadata>,
    pub provenance: Option<ProvenanceBadge>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingsSnapshot {
    pub reduce_motion: bool,
    #[serde(default)]
    pub language: Language,
    pub autosave_enabled: bool,
    pub autosave_interval_seconds: u64,
    #[serde(default)]
    pub project_export_output: String,
    #[serde(default)]
    pub quality_preset: QualityPreset,
    #[serde(default)]
    pub nsfw_enabled: bool,
    #[serde(default)]
    pub p2p: crate::state::P2pSettings,
}

impl SessionSnapshot {
    pub fn capture(state: &AppState) -> Self {
        Self {
            active_tab: state.active_tab,
            sidebar_collapsed: state.sidebar_collapsed,
            right_panel: RightPanelSnapshot {
                collapsed: state.right_panel.collapsed,
                explicit: state.right_panel.open_explicitly_set,
                automatic: state.right_panel.automatic,
                manual_settings: state.right_panel.manual_settings,
            },
            chat: ChatSnapshot {
                sessions: state.chat.sessions.clone(),
                selected_session: state.chat.selected_session.clone(),
                session: state.chat.session.clone(),
                composer: state.chat.composer.clone(),
                viewer_asset_path: state.chat.viewer_asset_path.clone(),
                new_title: state.chat.new_title.clone(),
                rename_title: state.chat.rename_title.clone(),
                sampling_preset: state.chat.sampling_preset,
                sidecar_config: state.chat.sidecar_config.clone(),
            },
            books: BooksSnapshot {
                mode: state.books.mode,
                source_path: state.books.source_path.clone(),
                book: state.books.book.clone(),
                selected_chapter: state.books.selected_chapter,
                incoming_text: state.books.incoming_text.clone(),
                selected_voice: state.books.selected_voice,
                apply_russian_stress: state.books.apply_russian_stress,
                normalize_text: state.books.normalize_text,
                audiobook_output: state.books.audiobook_output.clone(),
                audiobook_format: state.books.audiobook_format,
                assembly: state.books.assembly.clone(),
                plot: state.books.plot.clone(),
                plot_path: state.books.plot_path.clone(),
                plot_title: state.books.plot_title.clone(),
                plot_premise: state.books.plot_premise.clone(),
                plot_genre: state.books.plot_genre.clone(),
                entity_name: state.books.entity_name.clone(),
                entity_role: state.books.entity_role.clone(),
                entity_description: state.books.entity_description.clone(),
                draft_title: state.books.draft_title.clone(),
                draft_content: state.books.draft_content.clone(),
                continuity: state.books.continuity.clone(),
                manuscript_format: state.books.manuscript_format,
                manuscript_output: state.books.manuscript_output.clone(),
            },
            images: ImagesSnapshot {
                lora_studio_tab: state.images.lora_studio_tab,
                merge: state.images.merge.clone(),
                job: state.images.job.clone(),
                seed_input: state.images.seed_input.clone(),
                last_canvas_plan: state.images.last_canvas_plan.clone(),
                gallery: state.images.gallery.clone(),
                gallery_input: state.images.gallery_input.clone(),
                training: state.images.training.clone(),
                model_age_input: state.images.model_age_input.clone(),
                dataset: state.images.dataset.clone(),
                captions: state.images.captions.clone(),
                likeness: state.images.likeness.clone(),
                lora_record_path: state.images.lora_record_path.clone(),
                lora_file_path: state.images.lora_file_path.clone(),
                trusted_public_key: state.images.trusted_public_key.clone(),
                lora_record: state.images.lora_record.clone(),
                signature_status: state.images.signature_status.clone(),
                incoming_caption: state.images.incoming_caption.clone(),
            },
            voices: VoicesSnapshot {
                config: state.voices.config.clone(),
                clips: state.voices.clips.clone(),
                plan: state.voices.plan.clone(),
                manifest_path: state.voices.manifest_path.clone(),
            },
            dubbing: DubbingSnapshot {
                input_path: state.dubbing.input_path.clone(),
                output_path: state.dubbing.output_path.clone(),
                work_dir: state.dubbing.work_dir.clone(),
                source_language: state.dubbing.source_language.clone(),
                target_language: state.dubbing.target_language.clone(),
                probe: state.dubbing.probe.clone(),
                transcript_draft: state.dubbing.transcript_draft.clone(),
                probe_json_path: state.dubbing.probe_json_path.clone(),
                state: state.dubbing.state.clone(),
                selected_stage: state.dubbing.selected_stage,
                checkpoint_path: state.dubbing.checkpoint_path.clone(),
                translation_options: state.dubbing.translation_options,
            },
            viewer: ViewerSnapshot {
                folder_path: state.viewer.folder_path.clone(),
                scan_options: state.viewer.scan_options,
                index: state.viewer.index.clone(),
                filter_text: state.viewer.filter_text.clone(),
                viewport: state.viewer.viewport.clone(),
                metadata: state.viewer.metadata.clone(),
                provenance: state.viewer.provenance.clone(),
                worker_model_id: state.viewer.worker_model_id.clone(),
                enlarge_output: state.viewer.enlarge_output.clone(),
                enlarge_scale: state.viewer.enlarge_scale,
                enlarge_format: state.viewer.enlarge_format,
                enlarge_tiles: state.viewer.enlarge_tiles,
                face_enhance: state.viewer.face_enhance,
                clarity_output: state.viewer.clarity_output.clone(),
                clarity: state.viewer.clarity.clone(),
                batch: state.viewer.batch.clone(),
                batch_plan: state.viewer.batch_plan.clone(),
                inspector_open: state.viewer.inspector_open,
            },
            download_form: state.jobs.download_form.clone(),
            settings: SettingsSnapshot {
                reduce_motion: state.settings.reduce_motion,
                language: state.settings.language,
                autosave_enabled: state.settings.autosave_enabled,
                autosave_interval_seconds: state.settings.autosave_interval_seconds,
                project_export_output: state.settings.project_export_output.clone(),
                quality_preset: state.quality_preset,
                nsfw_enabled: state.settings.nsfw_enabled,
                p2p: state.settings.p2p.clone(),
            },
        }
    }

    pub fn apply(self, state: &mut AppState) -> Result<(), String> {
        state.active_tab = self.active_tab;
        state.sidebar_collapsed = self.sidebar_collapsed;
        state.right_panel.collapsed = if self.right_panel.explicit {
            self.right_panel.collapsed
        } else {
            true
        };
        state.right_panel.open_explicitly_set = self.right_panel.explicit;
        state.right_panel.set_automatic(true);

        if let Some(saved) = self.chat.session {
            let use_saved = match state.chat_store.load_session(&saved.metadata.id) {
                Ok(current) => current.metadata.updated_at < saved.metadata.updated_at,
                Err(_) => true,
            };
            if use_saved {
                state
                    .chat_store
                    .restore_session(&saved)
                    .map_err(|error| format!("restoring chat conversation: {error}"))?;
            }
        }
        state.chat.sessions = self.chat.sessions;
        state.chat.selected_session = self.chat.selected_session;
        state.chat.composer = self.chat.composer;
        state.chat.viewer_asset_path = self.chat.viewer_asset_path;
        state.chat.new_title = self.chat.new_title;
        state.chat.rename_title = self.chat.rename_title;
        state.chat.sampling_preset = self.chat.sampling_preset;
        state.chat.sidecar_config = self.chat.sidecar_config;
        state.chat.refresh(&state.chat_store);
        if let Some(selected) = state.chat.selected_session.clone() {
            state.chat.select(&state.chat_store, &selected);
        }

        state.books.mode = self.books.mode;
        state.books.source_path = self.books.source_path;
        state.books.book = self.books.book;
        state.books.selected_chapter = self.books.selected_chapter;
        state.books.incoming_text = self.books.incoming_text;
        state.books.selected_voice = self.books.selected_voice;
        state.books.apply_russian_stress = self.books.apply_russian_stress;
        state.books.normalize_text = self.books.normalize_text;
        state.books.audiobook_output = self.books.audiobook_output;
        state.books.audiobook_format = self.books.audiobook_format;
        state.books.assembly = self.books.assembly;
        state.books.refresh_playback();
        state.books.plot = self.books.plot;
        state.books.plot_path = self.books.plot_path;
        state.books.plot_title = self.books.plot_title;
        state.books.plot_premise = self.books.plot_premise;
        state.books.plot_genre = self.books.plot_genre;
        state.books.entity_name = self.books.entity_name;
        state.books.entity_role = self.books.entity_role;
        state.books.entity_description = self.books.entity_description;
        state.books.draft_title = self.books.draft_title;
        state.books.draft_content = self.books.draft_content;
        state.books.continuity = self.books.continuity;
        state.books.manuscript_format = self.books.manuscript_format;
        state.books.manuscript_output = self.books.manuscript_output;

        state.images.lora_studio_tab = self.images.lora_studio_tab;
        state.images.merge = self.images.merge;
        state.images.job = self.images.job;
        state.images.seed_input = self.images.seed_input;
        state.images.last_canvas_plan = self.images.last_canvas_plan;
        state.images.gallery = self.images.gallery;
        state.images.gallery_input = self.images.gallery_input;
        state.images.training = self.images.training;
        state.images.model_age_input = self.images.model_age_input;
        state.images.sync_model_age_input();
        state.images.dataset = self.images.dataset;
        state.images.captions = self.images.captions;
        state.images.likeness = self.images.likeness;
        state.images.lora_record_path = self.images.lora_record_path;
        state.images.lora_file_path = self.images.lora_file_path;
        state.images.trusted_public_key = self.images.trusted_public_key;
        state.images.lora_record = self.images.lora_record;
        state.images.signature_status = self.images.signature_status;
        state.images.incoming_caption = self.images.incoming_caption;

        state.voices.config = self.voices.config;
        state.voices.clips = self.voices.clips;
        state.voices.plan = self.voices.plan;
        state.voices.manifest_path = self.voices.manifest_path;

        state.dubbing.input_path = self.dubbing.input_path;
        state.dubbing.output_path = self.dubbing.output_path;
        state.dubbing.work_dir = self.dubbing.work_dir;
        state.dubbing.source_language = self.dubbing.source_language;
        state.dubbing.target_language = self.dubbing.target_language;
        state.dubbing.probe = self.dubbing.probe;
        state.dubbing.transcript_draft = self.dubbing.transcript_draft;
        state.dubbing.probe_json_path = self.dubbing.probe_json_path;
        state.dubbing.state = self.dubbing.state;
        state.dubbing.selected_stage = self.dubbing.selected_stage;
        state.dubbing.checkpoint_path = self.dubbing.checkpoint_path;
        state.dubbing.translation_options = self.dubbing.translation_options;

        state.viewer.folder_path = self.viewer.folder_path;
        state.viewer.scan_options = self.viewer.scan_options;
        state.viewer.index = self.viewer.index;
        state.viewer.filter_text = self.viewer.filter_text;
        state.viewer.viewport = self.viewer.viewport;
        state.viewer.metadata = self.viewer.metadata;
        state.viewer.provenance = self.viewer.provenance;
        state.viewer.worker_model_id = self.viewer.worker_model_id;
        state.viewer.enlarge_output = self.viewer.enlarge_output;
        state.viewer.enlarge_scale = self.viewer.enlarge_scale;
        state.viewer.enlarge_format = self.viewer.enlarge_format;
        state.viewer.enlarge_tiles = self.viewer.enlarge_tiles;
        state.viewer.face_enhance = self.viewer.face_enhance;
        state.viewer.clarity_output = self.viewer.clarity_output;
        state.viewer.clarity = self.viewer.clarity;
        state.viewer.batch = self.viewer.batch;
        state.viewer.batch_plan = self.viewer.batch_plan;
        state.viewer.inspector_open = self.viewer.inspector_open;
        if state.viewer.selected_path().is_some() {
            state.viewer.inspect_selected();
        }

        state.jobs.download_form = self.download_form;
        state.settings.reduce_motion = self.settings.reduce_motion;
        state.settings.language = self.settings.language;
        state.settings.autosave_enabled = self.settings.autosave_enabled;
        state.settings.autosave_interval_seconds =
            self.settings.autosave_interval_seconds.clamp(5, 3_600);
        if !self.settings.project_export_output.trim().is_empty() {
            state.settings.project_export_output = self.settings.project_export_output;
        }
        state.quality_preset = self.settings.quality_preset;
        state.set_nsfw_enabled(self.settings.nsfw_enabled);
        state.settings.p2p = self.settings.p2p;
        Ok(())
    }
}

pub struct SessionManager {
    store: SessionStore,
    unclean_shutdown: bool,
    restored: bool,
    recovered_from_backup: bool,
    last_saved_at: Option<DateTime<Utc>>,
    last_error: Option<String>,
    observed_revision: u64,
    pending_since: Option<Instant>,
    last_poll: Instant,
    last_save: Instant,
    discarded: bool,
    was_enabled: bool,
    clean: bool,
    save_sender: Option<mpsc::SyncSender<SaveRequest>>,
    save_receiver: Receiver<SaveResult>,
    save_worker: Option<std::thread::JoinHandle<()>>,
    outstanding_save: bool,
    #[cfg(test)]
    snapshot_captures: usize,
}

impl SessionManager {
    pub fn initialize(paths: &meais_core::MeaisPaths, state: &mut AppState) -> io::Result<Self> {
        let store = SessionStore::new(paths);
        let unclean_shutdown = store.begin()?;
        let mut restored = false;
        let mut recovered_from_backup = false;
        let mut last_saved_at = None;
        let mut last_error = None;
        match store.load() {
            Ok(recovered) => {
                last_saved_at = Some(recovered.value.saved_at);
                recovered_from_backup = recovered.recovered_from_backup;
                match recovered.value.decode::<SessionSnapshot>() {
                    Ok(snapshot) => match snapshot.apply(state) {
                        Ok(()) => {
                            restored = true;
                            if unclean_shutdown {
                                state.toast(
                                    "Recovered the previous session after an unclean shutdown",
                                );
                            }
                            if let Some(warning) = recovered.warning {
                                state.toast(warning);
                            }
                        }
                        Err(error) => last_error = Some(error),
                    },
                    Err(error) => last_error = Some(error.to_string()),
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => last_error = Some(error.to_string()),
        }
        if let Some(error) = &last_error {
            state.error_toast(format!("Session restore failed: {error}"));
        }
        let was_enabled = state.settings.autosave_enabled;
        let now = Instant::now();
        let (save_sender, save_receiver, save_worker) = spawn_session_writer(store.clone());
        Ok(Self {
            store,
            unclean_shutdown,
            restored,
            recovered_from_backup,
            last_saved_at,
            last_error,
            observed_revision: state.session_revision,
            pending_since: None,
            last_poll: now,
            last_save: now,
            discarded: false,
            was_enabled,
            clean: false,
            save_sender: Some(save_sender),
            save_receiver,
            save_worker: Some(save_worker),
            outstanding_save: false,
            #[cfg(test)]
            snapshot_captures: 0,
        })
    }

    pub fn poll(&mut self, state: &mut AppState) {
        self.poll_background_save(state);
        if self.clean || self.last_poll.elapsed() < SNAPSHOT_POLL {
            return;
        }
        self.last_poll = Instant::now();
        let revision = state.session_revision;
        if revision != self.observed_revision {
            self.observed_revision = revision;
            self.pending_since.get_or_insert_with(Instant::now);
            self.discarded = false;
        }
        let disabling = self.was_enabled && !state.settings.autosave_enabled;
        let changed = self.pending_since.is_some_and(|changed| {
            changed.elapsed() >= CHANGE_DEBOUNCE && (state.settings.autosave_enabled || disabling)
        });
        let periodic = state.settings.autosave_enabled
            && !self.discarded
            && self.last_save.elapsed()
                >= Duration::from_secs(state.settings.autosave_interval_seconds.clamp(5, 3_600));
        if (changed || periodic) && !self.outstanding_save {
            if let Err(error) = self.queue_save(state) {
                self.remember_error(state, error.to_string());
            }
        }
        self.was_enabled = state.settings.autosave_enabled;
    }

    pub fn save_now(&mut self, state: &mut AppState) -> io::Result<Value> {
        self.drain_background_save(state)?;
        self.queue_save(state)?;
        self.drain_background_save(state)?;
        Ok(json!({"saved": true, "saved_at": self.last_saved_at, "path": self.store.path()}))
    }

    pub fn restore_now(&mut self, state: &mut AppState) -> Result<Value, String> {
        self.drain_background_save(state)
            .map_err(|error| error.to_string())?;
        let recovered = self.store.load().map_err(|error| error.to_string())?;
        let saved_at = recovered.value.saved_at;
        let snapshot = recovered
            .value
            .decode::<SessionSnapshot>()
            .map_err(|error| error.to_string())?;
        snapshot.apply(state)?;
        self.restored = true;
        self.recovered_from_backup = recovered.recovered_from_backup;
        self.last_saved_at = Some(saved_at);
        self.observed_revision = state.session_revision;
        self.pending_since = None;
        self.discarded = false;
        self.last_error = None;
        state.success_toast("Session restored");
        Ok(json!({
            "restored": true,
            "saved_at": saved_at,
            "recovered_from_backup": self.recovered_from_backup,
        }))
    }

    pub fn discard(&mut self, state: &mut AppState) -> Result<Value, String> {
        self.drain_background_save(state)
            .map_err(|error| error.to_string())?;
        self.store.discard().map_err(|error| error.to_string())?;
        self.observed_revision = state.session_revision;
        self.pending_since = None;
        self.last_save = Instant::now();
        self.last_saved_at = None;
        self.restored = false;
        self.recovered_from_backup = false;
        self.discarded = true;
        self.last_error = None;
        state.toast("Saved session discarded; new changes will be autosaved");
        Ok(json!({"discarded": true}))
    }

    pub fn clean_shutdown(&mut self, state: &mut AppState) {
        if self.clean {
            return;
        }
        let save_final_state = !self.discarded
            && (state.settings.autosave_enabled
                || (self.was_enabled && !state.settings.autosave_enabled));
        if save_final_state {
            if let Err(error) = self.save_now(state) {
                self.remember_error(state, format!("Final autosave failed: {error}"));
            }
        }
        if let Err(error) = self.store.clean_exit() {
            self.remember_error(state, error.to_string());
        }
        self.clean = true;
    }

    pub fn status(&self, state: &AppState) -> Value {
        json!({
            "enabled": state.settings.autosave_enabled,
            "interval_seconds": state.settings.autosave_interval_seconds,
            "unclean_shutdown": self.unclean_shutdown,
            "restored": self.restored,
            "recovered_from_backup": self.recovered_from_backup,
            "last_saved_at": self.last_saved_at,
            "last_error": self.last_error,
            "disk": self.store.status(),
        })
    }

    fn queue_save(&mut self, state: &mut AppState) -> io::Result<()> {
        let revision = state.session_revision;
        let snapshot = SessionSnapshot::capture(state);
        #[cfg(test)]
        {
            self.snapshot_captures += 1;
        }
        let Some(sender) = &self.save_sender else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "session writer is shut down",
            ));
        };
        match sender.try_send((revision, snapshot)) {
            Ok(()) => {
                self.outstanding_save = true;
                self.observed_revision = revision;
                self.pending_since = None;
                self.discarded = false;
                self.was_enabled = state.settings.autosave_enabled;
                self.clean = false;
                Ok(())
            }
            Err(mpsc::TrySendError::Full(_)) => Ok(()),
            Err(mpsc::TrySendError::Disconnected(_)) => Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "session writer is shut down",
            )),
        }
    }

    fn poll_background_save(&mut self, state: &mut AppState) {
        if !self.outstanding_save {
            return;
        }
        match self.save_receiver.try_recv() {
            Ok((_revision, result)) => self.record_save_result(state, result),
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.outstanding_save = false;
                self.remember_error(state, "Session writer stopped unexpectedly".into());
            }
        }
    }

    fn drain_background_save(&mut self, state: &mut AppState) -> io::Result<()> {
        while self.outstanding_save {
            match self.save_receiver.recv_timeout(Duration::from_secs(30)) {
                Ok((_revision, result)) => self.record_save_result(state, result),
                Err(RecvTimeoutError::Timeout) => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "session save did not complete within 30 seconds",
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.outstanding_save = false;
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "session writer stopped unexpectedly",
                    ));
                }
            }
        }
        Ok(())
    }

    fn record_save_result(&mut self, state: &mut AppState, result: io::Result<DateTime<Utc>>) {
        self.outstanding_save = false;
        self.last_save = Instant::now();
        match result {
            Ok(saved_at) => {
                self.last_saved_at = Some(saved_at);
                self.last_error = None;
            }
            Err(error) => {
                // A newer revision remains dirty and will be retried by poll.
                self.remember_error(state, format!("Session save failed: {error}"));
                self.pending_since = Some(Instant::now());
            }
        }
    }

    fn remember_error(&mut self, state: &mut AppState, error: String) {
        if self.last_error.as_deref() != Some(error.as_str()) {
            state.error_toast(error.clone());
        }
        self.last_error = Some(error);
    }
}

impl Drop for SessionManager {
    fn drop(&mut self) {
        // Closing the queue lets its last ordered snapshot finish. This avoids
        // losing a queued save if the whole application exits at once.
        self.save_sender.take();
        if let Some(worker) = self.save_worker.take() {
            let _ = worker.join();
        }
    }
}

fn spawn_session_writer(
    store: SessionStore,
) -> (
    mpsc::SyncSender<SaveRequest>,
    Receiver<SaveResult>,
    std::thread::JoinHandle<()>,
) {
    let (save_sender, write_receiver) = mpsc::sync_channel(1);
    let (result_sender, save_receiver) = mpsc::channel();
    let worker = std::thread::Builder::new()
        .name("meais-session-writer".into())
        .spawn(move || {
            while let Ok((revision, snapshot)) = write_receiver.recv() {
                let result = store.save(&snapshot);
                if result_sender.send((revision, result)).is_err() {
                    break;
                }
            }
        })
        .expect("start session writer");
    (save_sender, save_receiver, worker)
}

#[cfg(test)]
mod tests {
    use meais_core::session::SessionEnvelope;

    use super::*;

    #[test]
    fn legacy_session_without_explicit_panel_choice_restores_collapsed_simple_defaults() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut saved_state = AppState::new(paths.clone());
        saved_state.right_panel.set_collapsed(false);
        saved_state.right_panel.set_manual_settings(true);
        let mut legacy = serde_json::to_value(SessionSnapshot::capture(&saved_state))
            .expect("serialize legacy snapshot");
        legacy["right_panel"]
            .as_object_mut()
            .expect("right panel object")
            .remove("explicit");
        legacy["right_panel"]["collapsed"] = serde_json::json!(false);
        let snapshot: SessionSnapshot =
            serde_json::from_value(legacy).expect("decode legacy snapshot without explicit flag");

        let mut restored = AppState::new(paths);
        snapshot
            .apply(&mut restored)
            .expect("apply legacy snapshot");
        assert!(restored.right_panel.collapsed);
        assert!(!restored.right_panel.manual_settings);
        assert_eq!(
            restored.quality_preset,
            crate::state::QualityPreset::Optimal
        );

        saved_state.right_panel.set_collapsed(false);
        saved_state.right_panel.set_manual_settings(true);
        SessionSnapshot::capture(&saved_state)
            .apply(&mut restored)
            .expect("apply explicit open panel");
        assert!(!restored.right_panel.collapsed);
    }

    #[test]
    fn snapshot_round_trip_preserves_model_age_and_windows_paths() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        state.active_tab = StudioTab::LoraStudio;
        state.chat.composer = "Draft text".into();
        state.settings.language = Language::Russian;
        state.images.training.model_age = Some(18);
        state.images.model_age_input = "18".into();
        state.images.training.dataset_root = PathBuf::from(r"C:\MEAIS\dataset");
        state.viewer.folder_path = r"C:\Users\example\Pictures".into();
        let snapshot = SessionSnapshot::capture(&state);
        let envelope = SessionEnvelope::new(&snapshot).expect("serialize session");
        let restored = envelope
            .decode::<SessionSnapshot>()
            .expect("decode session");
        restored.apply(&mut state).expect("apply session");

        assert_eq!(state.active_tab, StudioTab::LoraStudio);
        assert_eq!(state.chat.composer, "Draft text");
        assert_eq!(state.settings.language, Language::Russian);
        assert_eq!(state.images.training.model_age, Some(18));
        assert_eq!(
            state.images.training.dataset_root,
            PathBuf::from(r"C:\MEAIS\dataset")
        );
        assert_eq!(state.viewer.folder_path, r"C:\Users\example\Pictures");
    }

    #[test]
    fn p2p_session_defaults_are_safe_and_user_choices_round_trip() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        let mut old = serde_json::to_value(SessionSnapshot::capture(&state)).unwrap();
        old["settings"].as_object_mut().unwrap().remove("p2p");
        let old: SessionSnapshot = serde_json::from_value(old).unwrap();
        assert!(!old.settings.p2p.seeding_enabled);
        assert!(old.settings.p2p.fallback_enabled);
        old.apply(&mut state).unwrap();
        assert!(!state.settings.p2p.seeding_enabled);

        state.settings.p2p.seeding_enabled = true;
        state.settings.p2p.upload_limit_kib_s = None;
        let saved = serde_json::to_value(SessionSnapshot::capture(&state)).unwrap();
        let restored: SessionSnapshot = serde_json::from_value(saved).unwrap();
        restored.apply(&mut state).unwrap();
        assert!(state.settings.p2p.seeding_enabled);
        assert_eq!(state.settings.p2p.upload_limit_kib_s, None);
    }

    #[test]
    fn nsfw_setting_defaults_off_for_legacy_sessions_and_round_trips() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        assert!(!state.settings.nsfw_enabled);

        let mut legacy = serde_json::to_value(SessionSnapshot::capture(&state)).unwrap();
        legacy["settings"]
            .as_object_mut()
            .unwrap()
            .remove("nsfw_enabled");
        let legacy: SessionSnapshot = serde_json::from_value(legacy).unwrap();
        assert!(!legacy.settings.nsfw_enabled);

        state.set_nsfw_enabled(true);
        let saved = serde_json::to_value(SessionSnapshot::capture(&state)).unwrap();
        let restored: SessionSnapshot = serde_json::from_value(saved).unwrap();
        restored.apply(&mut state).unwrap();
        assert!(state.settings.nsfw_enabled);
    }

    #[test]
    fn canonical_studio_tab_names_round_trip() {
        for (token, expected) in [
            ("image", LoraStudioTab::Image),
            ("voice", LoraStudioTab::Voice),
        ] {
            let parsed: LoraStudioTab =
                serde_json::from_value(serde_json::Value::String(token.into())).unwrap();
            assert_eq!(parsed, expected);
        }
        let mut snapshot = serde_json::to_value(SessionSnapshot::capture(&AppState::new(
            meais_core::MeaisPaths::from_home("/tmp/meais-alias-test"),
        )))
        .unwrap();
        snapshot["active_tab"] = serde_json::json!("lora_studio");
        snapshot["images"]["lora_studio_tab"] = serde_json::json!("voice");
        let snapshot: SessionSnapshot = serde_json::from_value(snapshot).unwrap();
        assert_eq!(snapshot.active_tab, StudioTab::LoraStudio);
        assert_eq!(snapshot.images.lora_studio_tab, LoraStudioTab::Voice);

        for retired_name in ["model-forge", "model_forge"] {
            let mut snapshot = serde_json::to_value(SessionSnapshot::capture(&AppState::new(
                meais_core::MeaisPaths::from_home("/tmp/meais-retired-name-test"),
            )))
            .unwrap();
            snapshot["active_tab"] = serde_json::json!(retired_name);
            assert!(serde_json::from_value::<SessionSnapshot>(snapshot).is_err());
        }
    }

    #[test]
    fn clean_shutdown_respects_discard_and_saves_an_autosave_disable_change() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        let mut manager = SessionManager::initialize(&state.paths.clone(), &mut state)
            .expect("initialize session");
        manager.save_now(&mut state).expect("save session");
        manager.discard(&mut state).expect("discard session");
        manager.clean_shutdown(&mut state);
        assert!(!manager.store.path().exists());
        assert!(!manager.store.marker_path().exists());

        let mut manager =
            SessionManager::initialize(&state.paths.clone(), &mut state).expect("restart session");
        state.settings.autosave_enabled = false;
        manager.clean_shutdown(&mut state);
        let saved = manager.store.load().expect("load final settings");
        let snapshot = saved
            .value
            .decode::<SessionSnapshot>()
            .expect("decode settings");
        assert!(!snapshot.settings.autosave_enabled);
    }

    #[test]
    fn discard_waits_for_new_changes_before_autosaving_again() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        let mut manager = SessionManager::initialize(&state.paths.clone(), &mut state)
            .expect("initialize session");
        manager.save_now(&mut state).expect("save session");
        manager.discard(&mut state).expect("discard session");
        assert!(!manager.store.path().exists());
        assert!(manager.discarded);
        state.chat.composer = "new work".into();
        state.mark_session_dirty();
        manager.last_poll = Instant::now() - SNAPSHOT_POLL;
        manager.poll(&mut state);
        assert!(manager.pending_since.is_some());
        assert!(!manager.discarded);
    }

    #[test]
    fn idle_polling_skips_snapshots_and_background_save_persists_changes() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        let mut manager = SessionManager::initialize(&state.paths.clone(), &mut state)
            .expect("initialize session");
        for _ in 0..3 {
            manager.last_poll = Instant::now() - SNAPSHOT_POLL;
            manager.poll(&mut state);
        }
        assert_eq!(manager.snapshot_captures, 0);

        state.chat.composer = "saved in background".into();
        state.mark_session_dirty();
        manager.pending_since = Some(Instant::now() - CHANGE_DEBOUNCE);
        manager.last_poll = Instant::now() - SNAPSHOT_POLL;
        manager.poll(&mut state);
        assert_eq!(manager.snapshot_captures, 1);
        assert!(manager.outstanding_save);
        manager
            .drain_background_save(&mut state)
            .expect("drain background save");

        // Completing the writer does not trigger another full snapshot.
        manager.last_poll = Instant::now() - SNAPSHOT_POLL;
        manager.poll(&mut state);
        assert_eq!(manager.snapshot_captures, 1);
        let result = manager.save_now(&mut state).expect("explicit save drains");
        assert_eq!(result["saved"], true);
        let saved = manager.store.load().expect("load persisted snapshot");
        let snapshot = saved
            .value
            .decode::<SessionSnapshot>()
            .expect("decode persisted snapshot");
        assert_eq!(snapshot.chat.composer, "saved in background");
    }
}
