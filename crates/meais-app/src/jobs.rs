use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use meais_books::audiobook::assembly::AssemblyPlan;
use meais_books::audiobook::tts_worker::NarrationQueue;
use meais_books::audiobook::voice_training::{voice_id, VoiceTrainingConfig};
use meais_chat_engine::CancellationToken as DubbingCancellationToken;
use meais_core::export::ExportProjectRequest;
use meais_core::job_history::{
    JobHistoryEntry, JobHistoryStatus, JobHistoryStore, JOB_HISTORY_LIMIT,
};
use meais_core::mdl::{DownloadJob, DownloadQueue};
use meais_core::MeaisPaths;
use meais_images::canvas::CanvasJobSpec;
use meais_images::forge::TrainingJob;
use meais_images::CancellationToken as ImagesCancellationToken;
use meais_viewer::{BatchConvertPlan, ClarityRequest, EnlargeRequest};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::ui::{JobProgress, TrainingTelemetry};

#[derive(Default)]
pub struct CanvasJobState {
    pub progress: Option<JobProgress>,
    pub cancellation: Option<ImagesCancellationToken>,
    pub(crate) pending: Option<CanvasJobSpec>,
}

#[derive(Default)]
pub struct LoraJobState {
    pub progress: Option<JobProgress>,
    pub telemetry: TrainingTelemetry,
    pub cancellation: Option<ImagesCancellationToken>,
    pub(crate) pending: Option<TrainingJob>,
}

pub struct VoiceJobRequest {
    pub config: VoiceTrainingConfig,
    pub output_dir: PathBuf,
    pub cancellation: DubbingCancellationToken,
}

#[derive(Default)]
pub struct VoiceJobState {
    pub progress: Option<JobProgress>,
    pub telemetry: TrainingTelemetry,
    pub cancellation: Option<DubbingCancellationToken>,
    pub(crate) pending: Option<VoiceJobRequest>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "operation", content = "request", rename_all = "snake_case")]
pub enum ViewerJobRequest {
    Enlarge(EnlargeRequest),
    Clarity(ClarityRequest),
    Batch(BatchConvertPlan),
}

#[derive(Default)]
pub struct ViewerJobState {
    pub progress: Option<JobProgress>,
    pub cancellation: Option<DubbingCancellationToken>,
    pub(crate) pending: Option<ViewerJobRequest>,
}

#[derive(Debug, Clone)]
pub enum BooksJobRequest {
    Narration {
        queue: NarrationQueue,
        model_id: String,
        chapter: meais_books::audiobook::model::Chapter,
        russian_stress: bool,
    },
    Assemble(AssemblyPlan),
}

#[derive(Default)]
pub struct BooksJobState {
    pub progress: Option<JobProgress>,
    pub cancellation: Option<DubbingCancellationToken>,
    pub(crate) pending: Option<BooksJobRequest>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackCommand {
    Pause,
    Resume,
    Stop,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlaybackParameters {
    pub path: PathBuf,
    pub chapter_id: uuid::Uuid,
    pub start_ms: u64,
    pub speed: f32,
    pub volume: f32,
}

impl BooksJobState {
    pub fn is_running(&self) -> bool {
        self.progress.as_ref().is_some_and(JobProgress::is_running)
    }
}

#[derive(Default)]
pub struct DubbingRuntimeState {
    pub progress: Option<JobProgress>,
    pub cancellation: Option<DubbingCancellationToken>,
    pub(crate) pending_checkpoint: Option<PathBuf>,
}

#[derive(Default)]
pub struct ExportJobState {
    pub progress: Option<JobProgress>,
    pub(crate) pending: Option<ExportProjectRequest>,
    pub(crate) cancellation: Arc<AtomicBool>,
}

pub struct FfmpegJobRequest {
    pub id: Uuid,
    pub tools: PathBuf,
    pub cancellation: DubbingCancellationToken,
}

#[derive(Default)]
pub struct FfmpegJobState {
    pub progress: Option<JobProgress>,
    pub cancellation: Option<DubbingCancellationToken>,
    pub(crate) pending: Option<FfmpegJobRequest>,
}

pub struct DownloadViewState {
    pub job: DownloadJob,
    pub progress: JobProgress,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub cancel_requested: bool,
    pub(crate) cancel_sent: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadFormState {
    pub model_id: String,
    pub url: String,
    pub destination: String,
    pub sha256: String,
    pub expected_size: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct JobSnapshot {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub status: String,
    pub fraction: Option<f32>,
    pub step: String,
    pub elapsed_seconds: f64,
    pub eta_seconds: Option<f64>,
}

impl JobSnapshot {
    fn new(kind: &str, progress: &JobProgress, now: Instant) -> Self {
        Self {
            id: progress.id.clone(),
            kind: kind.into(),
            title: progress.title.clone(),
            status: format!("{:?}", progress.status).to_ascii_lowercase(),
            fraction: progress.fraction,
            step: progress.step.clone(),
            elapsed_seconds: progress.elapsed_at(now).as_secs_f64(),
            eta_seconds: progress.eta_at(now).map(|eta| eta.as_secs_f64()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceJobParameters {
    pub config: VoiceTrainingConfig,
    pub output_root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubbingJobParameters {
    pub checkpoint_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfmpegJobParameters {
    pub tools: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJobParameters {
    pub model_id: String,
    pub url: String,
    pub destination: PathBuf,
    pub sha256: String,
    pub expected_size: Option<u64>,
}

impl From<&DownloadJob> for DownloadJobParameters {
    fn from(job: &DownloadJob) -> Self {
        Self {
            model_id: job.model_id.clone(),
            url: job.url.clone(),
            destination: job.destination.clone(),
            sha256: job.sha256.clone(),
            expected_size: job.expected_size,
        }
    }
}

pub struct JobsState {
    pub canvas: CanvasJobState,
    pub lora: LoraJobState,
    pub voice: VoiceJobState,
    pub dubbing: DubbingRuntimeState,
    pub viewer: ViewerJobState,
    pub books: BooksJobState,
    pub playback_pending: Option<PlaybackParameters>,
    pub export: ExportJobState,
    pub ffmpeg: FfmpegJobState,
    pub downloads: BTreeMap<Uuid, DownloadViewState>,
    pub download_form: DownloadFormState,
    pub history: Vec<JobHistoryEntry>,
    pub history_error: Option<String>,
    history_store: Option<JobHistoryStore>,
    pub(crate) download_queue: DownloadQueue,
    pub(crate) pending_downloads: Vec<DownloadJob>,
}

pub fn managed_voice_lora_output_dir(paths: &MeaisPaths, voice_id: &str) -> PathBuf {
    paths.models().join(format!("voice-training-{voice_id}"))
}

impl Default for JobsState {
    fn default() -> Self {
        Self {
            canvas: CanvasJobState::default(),
            lora: LoraJobState::default(),
            voice: VoiceJobState::default(),
            dubbing: DubbingRuntimeState::default(),
            viewer: ViewerJobState::default(),
            books: BooksJobState::default(),
            playback_pending: None,
            export: ExportJobState::default(),
            ffmpeg: FfmpegJobState::default(),
            downloads: BTreeMap::new(),
            download_form: DownloadFormState::default(),
            history: Vec::new(),
            history_error: None,
            history_store: None,
            download_queue: DownloadQueue::new(),
            pending_downloads: Vec::new(),
        }
    }
}

impl JobsState {
    pub fn new(paths: &meais_core::MeaisPaths) -> Self {
        let store = JobHistoryStore::new(paths);
        let (history, history_error) = match store.load() {
            Ok(history) => (history.entries, None),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };
        Self {
            history,
            history_error,
            history_store: Some(store),
            ..Self::default()
        }
    }

    pub fn record_terminal(
        &mut self,
        kind: &str,
        progress: &JobProgress,
        parameters: serde_json::Value,
        output_paths: Vec<PathBuf>,
        error: Option<&str>,
    ) -> io::Result<()> {
        let status = match progress.status {
            crate::ui::JobStatus::Completed => JobHistoryStatus::Completed,
            crate::ui::JobStatus::Failed => JobHistoryStatus::Failed,
            crate::ui::JobStatus::Cancelled => JobHistoryStatus::Cancelled,
            crate::ui::JobStatus::Queued | crate::ui::JobStatus::Running => return Ok(()),
        };
        let mut entry = JobHistoryEntry::new(
            &progress.id,
            kind,
            &progress.title,
            status,
            progress.started_wall_at(),
            parameters,
        );
        entry.output_paths = output_paths;
        if status == JobHistoryStatus::Failed {
            entry = entry.with_error(error.unwrap_or(&progress.step));
        }
        if let Some(store) = &self.history_store {
            match store.record(entry) {
                Ok(history) => {
                    self.history = history.entries;
                    self.history_error = None;
                }
                Err(error) => {
                    self.history_error = Some(error.to_string());
                    return Err(error);
                }
            }
        } else {
            if let Some(existing) = self
                .history
                .iter_mut()
                .find(|existing| existing.id == entry.id)
            {
                *existing = entry;
            } else {
                self.history.insert(0, entry);
            }
            self.history.truncate(JOB_HISTORY_LIMIT);
        }
        Ok(())
    }

    pub fn clear_history(&mut self) -> io::Result<()> {
        if let Some(store) = &self.history_store {
            store.clear()?;
        }
        self.history.clear();
        self.history_error = None;
        Ok(())
    }

    pub fn history_entry(&self, id: &str) -> Option<&JobHistoryEntry> {
        self.history.iter().find(|entry| entry.id == id)
    }

    pub fn start_canvas(&mut self, job: CanvasJobSpec) {
        if self
            .canvas
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return;
        }
        let cancellation = ImagesCancellationToken::new();
        self.canvas.cancellation = Some(cancellation);
        self.canvas.progress = Some(JobProgress::start_with_id(
            job.id.to_string(),
            "Image generation",
            "Waiting for the Canvas worker",
            Instant::now(),
        ));
        self.canvas.pending = Some(job);
    }

    pub fn cancel_canvas(&mut self) {
        if let Some(cancellation) = &self.canvas.cancellation {
            cancellation.cancel();
        }
    }

    pub fn start_lora(&mut self, job: TrainingJob) {
        if self
            .lora
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return;
        }
        self.lora.telemetry.begin(Some(job.config.steps), "queued");
        let cancellation = ImagesCancellationToken::new();
        self.lora.cancellation = Some(cancellation);
        self.lora.progress = Some(JobProgress::start_with_id(
            job.id.to_string(),
            "LoRA training",
            "Running training preflight",
            Instant::now(),
        ));
        self.lora.pending = Some(job);
    }

    pub fn cancel_lora(&mut self) {
        if let Some(cancellation) = &self.lora.cancellation {
            cancellation.cancel();
        }
    }

    pub fn start_voice(
        &mut self,
        config: VoiceTrainingConfig,
        output_root: &MeaisPaths,
    ) -> Result<(), String> {
        if self
            .voice
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return Ok(());
        }
        config.validate().map_err(|error| error.to_string())?;
        let id = voice_id(&config.voice_name);
        if id.is_empty() {
            return Err("Voice name must contain a letter or number".into());
        }
        self.voice.telemetry.begin(None, "queued");
        let cancellation = DubbingCancellationToken::new();
        self.voice.cancellation = Some(cancellation.clone());
        self.voice.progress = Some(JobProgress::start(
            "Voice training",
            "Waiting for the voice training worker",
            Instant::now(),
        ));
        self.voice.pending = Some(VoiceJobRequest {
            config,
            output_dir: managed_voice_lora_output_dir(output_root, &id),
            cancellation,
        });
        Ok(())
    }

    pub fn cancel_voice(&mut self) {
        if let Some(cancellation) = &self.voice.cancellation {
            cancellation.cancel();
        }
    }

    pub fn start_viewer(&mut self, request: ViewerJobRequest) -> Result<String, String> {
        if self
            .viewer
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return Err("A Viewer job is already running".into());
        }
        if let ViewerJobRequest::Batch(plan) = &request {
            if plan.config.dry_run {
                return Err("Disable dry run to write converted output files".into());
            }
            if plan.items.is_empty() {
                return Err("Open a folder with convertible images first".into());
            }
        }
        let title = match &request {
            ViewerJobRequest::Enlarge(_) => "Viewer enlarge",
            ViewerJobRequest::Clarity(_) => "Viewer Clarity",
            ViewerJobRequest::Batch(_) => "Viewer batch convert",
        };
        let id = Uuid::new_v4().to_string();
        self.viewer.cancellation = Some(DubbingCancellationToken::new());
        self.viewer.progress = Some(JobProgress::start_with_id(
            &id,
            title,
            "Waiting for the Viewer runtime",
            Instant::now(),
        ));
        self.viewer.pending = Some(request);
        Ok(id)
    }

    pub fn cancel_viewer(&mut self) {
        if let Some(cancellation) = &self.viewer.cancellation {
            cancellation.cancel();
        }
        if let Some(progress) = &mut self.viewer.progress {
            progress.set_step("Cancellation requested");
        }
    }

    pub fn start_books(&mut self, request: BooksJobRequest) -> Result<String, String> {
        if self
            .books
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return Err("A Books narration or assembly job is already running".into());
        }
        let (title, step) = match &request {
            BooksJobRequest::Narration { queue, .. } => {
                if queue.is_empty() {
                    return Err("The narration queue is empty".into());
                }
                ("Books narration", "Waiting for the narration worker")
            }
            BooksJobRequest::Assemble(plan) => {
                if plan.items.is_empty() {
                    return Err("Narrated audio is required before assembly".into());
                }
                if self
                    .viewer
                    .progress
                    .as_ref()
                    .is_some_and(JobProgress::is_running)
                {
                    return Err("Wait for the Viewer GPU job to finish".into());
                }
                ("Books audiobook assembly", "Waiting for the audio runtime")
            }
        };
        let id = Uuid::new_v4().to_string();
        self.books.cancellation = Some(DubbingCancellationToken::new());
        self.books.progress = Some(JobProgress::start_with_id(&id, title, step, Instant::now()));
        self.books.pending = Some(request);
        Ok(id)
    }

    pub fn cancel_books(&mut self) {
        if let Some(cancellation) = &self.books.cancellation {
            cancellation.cancel();
        }
        if let Some(progress) = &mut self.books.progress {
            progress.set_step("Cancellation requested");
        }
    }

    pub fn start_dubbing(&mut self, checkpoint: PathBuf, job_id: Uuid) -> Result<(), String> {
        if self
            .dubbing
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return Err("A dubbing pipeline is already running".into());
        }
        let job =
            meais_dubbing::DubbingJobState::load(&checkpoint).map_err(|error| error.to_string())?;
        if job.next_pending_stage().is_none() {
            return Err("The dubbing job is complete; there is nothing to resume".into());
        }
        let cancellation = DubbingCancellationToken::new();
        self.dubbing.cancellation = Some(cancellation);
        self.dubbing.progress = Some(JobProgress::start_with_id(
            job_id.to_string(),
            "Dub Studio pipeline",
            "Loading the checkpoint",
            Instant::now(),
        ));
        self.dubbing.pending_checkpoint = Some(checkpoint);
        Ok(())
    }

    pub fn cancel_dubbing(&mut self) {
        if let Some(cancellation) = &self.dubbing.cancellation {
            cancellation.cancel();
        }
    }

    pub fn start_export(&mut self, request: ExportProjectRequest) -> Result<String, String> {
        if self
            .export
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return Err("Project export is already running".into());
        }
        let id = Uuid::new_v4().to_string();
        self.export.cancellation.store(false, Ordering::Relaxed);
        self.export.progress = Some(JobProgress::start_with_id(
            &id,
            "Project archive export",
            "Collecting finished outputs",
            Instant::now(),
        ));
        self.export.pending = Some(request);
        Ok(id)
    }

    pub fn cancel_export(&mut self) {
        self.export.cancellation.store(true, Ordering::Relaxed);
        if let Some(progress) = &mut self.export.progress {
            progress.set_step("Cancellation requested");
        }
    }

    pub fn start_ffmpeg(&mut self, tools: PathBuf) -> Result<Uuid, String> {
        if self
            .ffmpeg
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return Err("ffmpeg installation is already running".into());
        }
        let id = Uuid::new_v4();
        let cancellation = DubbingCancellationToken::new();
        self.ffmpeg.cancellation = Some(cancellation.clone());
        self.ffmpeg.progress = Some(JobProgress::start_with_id(
            id.to_string(),
            "ffmpeg installation",
            "Waiting for the ffmpeg installer",
            Instant::now(),
        ));
        self.ffmpeg.pending = Some(FfmpegJobRequest {
            id,
            tools,
            cancellation,
        });
        Ok(id)
    }

    pub fn cancel_ffmpeg(&mut self) {
        if let Some(cancellation) = &self.ffmpeg.cancellation {
            cancellation.cancel();
        }
    }

    pub fn start_download(&mut self) -> Result<Uuid, String> {
        let expected_size = if self.download_form.expected_size.trim().is_empty() {
            None
        } else {
            Some(
                self.download_form
                    .expected_size
                    .trim()
                    .parse::<u64>()
                    .map_err(|error| format!("Invalid expected size: {error}"))?,
            )
        };
        let job = DownloadJob::new(
            self.download_form.model_id.trim(),
            self.download_form.url.trim(),
            self.download_form.destination.trim(),
            self.download_form.sha256.trim(),
            expected_size,
        );
        self.queue_download(job)
    }

    pub fn queue_download(&mut self, job: DownloadJob) -> Result<Uuid, String> {
        if job.model_id.is_empty() || job.url.is_empty() || job.destination.as_os_str().is_empty() {
            return Err("Model ID, download URL, and destination are required".into());
        }
        if self.downloads.values().any(|download| {
            download.progress.is_running() && download.job.destination == job.destination
        }) {
            return Err("This file already has a running download".into());
        }
        let id = job.id;
        let total_bytes = job.expected_size;
        let title = job
            .destination
            .file_name()
            .and_then(|name| name.to_str())
            .map(|name| format!("Downloading {} · {name}", job.model_id))
            .unwrap_or_else(|| format!("Downloading {}", job.model_id));
        self.downloads.insert(
            id,
            DownloadViewState {
                progress: JobProgress::start_with_id(
                    id.to_string(),
                    title,
                    "Waiting for the download queue",
                    Instant::now(),
                ),
                job,
                downloaded_bytes: 0,
                total_bytes,
                cancel_requested: false,
                cancel_sent: false,
            },
        );
        self.pending_downloads.push(self.downloads[&id].job.clone());
        Ok(id)
    }

    pub fn cancel_download(&mut self, id: Uuid) {
        if let Some(download) = self.downloads.get_mut(&id) {
            download.cancel_requested = true;
            download.progress.set_step("Cancellation requested");
        }
    }

    pub fn snapshots(&self) -> Vec<JobSnapshot> {
        let now = Instant::now();
        let mut snapshots = Vec::new();
        for (kind, progress) in [
            ("canvas", self.canvas.progress.as_ref()),
            ("lora", self.lora.progress.as_ref()),
            ("voice", self.voice.progress.as_ref()),
            ("dubbing", self.dubbing.progress.as_ref()),
            ("viewer", self.viewer.progress.as_ref()),
            ("books", self.books.progress.as_ref()),
            ("export", self.export.progress.as_ref()),
            ("ffmpeg", self.ffmpeg.progress.as_ref()),
        ] {
            if let Some(progress) = progress {
                snapshots.push(JobSnapshot::new(kind, progress, now));
            }
        }
        snapshots.extend(
            self.downloads
                .values()
                .map(|download| JobSnapshot::new("download", &download.progress, now)),
        );
        snapshots
    }

    pub fn snapshot(&self, id: &str) -> Option<JobSnapshot> {
        self.snapshots().into_iter().find(|job| job.id == id)
    }

    pub fn cancel_by_id(&mut self, id: &str) -> bool {
        let Some(job) = self.snapshot(id) else {
            return false;
        };
        if !matches!(job.status.as_str(), "queued" | "running") {
            return false;
        }
        match job.kind.as_str() {
            "canvas" => self.cancel_canvas(),
            "lora" => self.cancel_lora(),
            "voice" => self.cancel_voice(),
            "dubbing" => self.cancel_dubbing(),
            "viewer" => self.cancel_viewer(),
            "books" => self.cancel_books(),
            "export" => self.cancel_export(),
            "ffmpeg" => self.cancel_ffmpeg(),
            "download" => {
                if let Ok(id) = Uuid::parse_str(id) {
                    self.cancel_download(id);
                }
            }
            _ => return false,
        }
        true
    }

    pub fn has_running_jobs(&self) -> bool {
        self.canvas
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
            || self
                .lora
                .progress
                .as_ref()
                .is_some_and(JobProgress::is_running)
            || self
                .voice
                .progress
                .as_ref()
                .is_some_and(JobProgress::is_running)
            || self
                .dubbing
                .progress
                .as_ref()
                .is_some_and(JobProgress::is_running)
            || self
                .viewer
                .progress
                .as_ref()
                .is_some_and(JobProgress::is_running)
            || self
                .export
                .progress
                .as_ref()
                .is_some_and(JobProgress::is_running)
            || self
                .ffmpeg
                .progress
                .as_ref()
                .is_some_and(JobProgress::is_running)
            || self
                .downloads
                .values()
                .any(|download| download.progress.is_running())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dubbing_launch_rejects_missing_checkpoints_without_queueing_work() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut jobs = JobsState::default();
        let error = jobs
            .start_dubbing(directory.path().join("missing.json"), Uuid::new_v4())
            .expect_err("missing checkpoint must be reported synchronously");
        assert!(error.contains("missing.json"));
        assert!(jobs.dubbing.pending_checkpoint.is_none());
        assert!(jobs.dubbing.cancellation.is_none());
    }

    #[test]
    fn image_jobs_track_start_state_and_existing_cancellation_tokens() {
        let mut jobs = JobsState::default();
        jobs.start_canvas(CanvasJobSpec::default());
        assert!(jobs
            .canvas
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running));
        assert!(jobs.canvas.pending.is_some());
        jobs.cancel_canvas();
        assert!(jobs
            .canvas
            .cancellation
            .as_ref()
            .is_some_and(|token| token.is_cancelled()));

        let training = TrainingJob::new(Default::default());
        let total_steps = training.config.steps;
        jobs.start_lora(training);
        assert!(jobs
            .lora
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running));
        assert_eq!(
            jobs.lora.progress.as_ref().map(|progress| progress.status),
            Some(crate::ui::JobStatus::Queued)
        );
        assert_eq!(jobs.lora.telemetry.total_steps, Some(total_steps));
        assert!(jobs.lora.telemetry.previews.is_empty());
        jobs.cancel_lora();
        assert!(jobs
            .lora
            .cancellation
            .as_ref()
            .is_some_and(|token| token.is_cancelled()));
    }

    #[test]
    fn download_form_preserves_unknown_totals_and_cancel_request() {
        let mut jobs = JobsState::default();
        jobs.download_form.model_id = "example-model".into();
        jobs.download_form.url = "https://huggingface.co/example/model.bin".into();
        jobs.download_form.destination = "models/example/model.bin".into();
        jobs.download_form.sha256 = "ab".repeat(32);
        let id = jobs.start_download().expect("download request");
        let download = &jobs.downloads[&id];
        assert_eq!(download.total_bytes, None);
        assert_eq!(download.progress.fraction, None);
        assert_eq!(jobs.pending_downloads.len(), 1);
        jobs.cancel_download(id);
        assert!(jobs.downloads[&id].cancel_requested);
        assert!(!jobs.downloads[&id].cancel_sent);
    }

    #[test]
    fn terminal_jobs_are_persisted_with_outputs_and_fix_hints() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut jobs = JobsState::new(&paths);
        let mut progress =
            JobProgress::start_with_id("job-1", "Image generation", "Working", Instant::now());
        progress.fail("CUDA out of memory", Instant::now());
        jobs.record_terminal(
            "canvas",
            &progress,
            serde_json::json!({"prompt": "A landscape"}),
            Vec::new(),
            Some("CUDA out of memory"),
        )
        .expect("record failed job");

        let reopened = JobsState::new(&paths);
        let entry = reopened.history_entry("job-1").expect("persisted entry");
        assert_eq!(entry.status, JobHistoryStatus::Failed);
        assert_eq!(entry.parameters["prompt"], "A landscape");
        assert!(entry.hint.as_deref().unwrap_or_default().contains("16 GB"));

        let mut completed =
            JobProgress::start_with_id("job-2", "Image generation", "Working", Instant::now());
        completed.complete(Instant::now());
        jobs.record_terminal(
            "canvas",
            &completed,
            serde_json::Value::Null,
            vec![PathBuf::from("images/output.png")],
            None,
        )
        .expect("record completed job");
        assert_eq!(
            JobHistoryStore::new(&paths)
                .get("job-2")
                .expect("read job")
                .expect("completed entry")
                .output_paths,
            vec![PathBuf::from("images/output.png")]
        );
    }

    #[test]
    fn export_jobs_track_progress_and_cancellation() {
        let mut jobs = JobsState::default();
        let request = ExportProjectRequest::new(r"C:\MEAIS\exports\project.zip");
        let id = jobs.start_export(request.clone()).expect("start export");
        assert!(jobs.export.pending.is_some());
        assert!(jobs
            .export
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running));
        assert!(jobs.snapshot(&id).is_some());
        jobs.cancel_export();
        assert!(jobs.export.cancellation.load(Ordering::Relaxed));
        assert!(jobs.has_running_jobs());
        assert_eq!(
            jobs.start_export(request).expect_err("duplicate export"),
            "Project export is already running"
        );
    }

    #[test]
    fn voice_training_saves_directly_to_mdl_backed_library() {
        let home = tempfile::tempdir().expect("home");
        let paths = meais_core::MeaisPaths::from_home(home.path());
        let mut jobs = JobsState::default();
        let config = VoiceTrainingConfig {
            voice_name: "Narrator".into(),
            dataset_dir: "dataset".into(),
            ..VoiceTrainingConfig::default()
        };
        jobs.start_voice(config, &paths).expect("voice request");
        let request = jobs.voice.pending.expect("pending request");
        assert!(request.output_dir.starts_with(paths.models()));
        assert!(!request
            .output_dir
            .starts_with(paths.state().join("voice-training")));
        assert_eq!(
            meais_books::audiobook::voice_training::adapter_dir(&request.output_dir),
            request.output_dir
        );
    }

    #[test]
    fn voice_start_uses_the_validated_configuration_and_worker_cancellation() {
        let home = tempfile::tempdir().expect("home");
        let paths = meais_core::MeaisPaths::from_home(home.path());
        let mut jobs = JobsState::default();
        let config = VoiceTrainingConfig {
            voice_name: "Narrator".into(),
            dataset_dir: "dataset".into(),
            ..VoiceTrainingConfig::default()
        };
        jobs.start_voice(config, &paths).expect("voice request");
        let request = jobs.voice.pending.as_ref().expect("pending request");
        assert!(request.output_dir.starts_with(paths.models()));
        jobs.cancel_voice();
        assert!(jobs
            .voice
            .cancellation
            .as_ref()
            .is_some_and(|token| token.is_cancelled()));
    }
}
