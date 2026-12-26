mod books;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use meais_core::export::{export_project_with_progress, ExportError, ExportProgress, ExportReport};
use meais_core::gpu_lock::GpuLock;
use meais_core::mdl::{DownloadJob, DownloadProgress};
use meais_core::worker::{
    PersistentWorkerPool, WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerMessage,
    WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use meais_dubbing::{
    DubbingJobState, DubbingPipeline, DubbingProgressEvent, DubbingTranslator, DubbingWorkerBridge,
    StageStatus,
};
use meais_images::canvas::{CanvasJobResult, CanvasProgressEvent, CanvasWorkerBridge};
use meais_images::forge::{ForgeTrainingBridge, TrainingProgress, TrainingResult};
use meais_images::policy::WorkerAgeEstimator;
use meais_viewer::{
    BatchConvertReport, BatchConverter, BatchItemStatus, ClarityMediaKind, ClarityWorkerBridge,
    EnlargeWorkerBridge, ViewerWorkerProgress, ViewerWorkerResult,
};
use serde_json::Value;
use tokio::runtime::Runtime;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::state::AppState;

#[derive(Default)]
pub struct JobRuntime {
    canvas: Option<ActiveJob<CanvasEvent>>,
    lora: Option<ActiveJob<LoraEvent>>,
    voice: Option<ActiveJob<VoiceEvent>>,
    dubbing: Option<ActiveJob<DubbingEvent>>,
    viewer: Option<ActiveJob<ViewerEvent>>,
    books: Option<ActiveJob<books::BooksEvent>>,
    playback: Option<books::ActivePlayback>,
    export: Option<ActiveJob<ExportEvent>>,
    ffmpeg: Option<ActiveJob<FfmpegEvent>>,
    downloads: BTreeMap<Uuid, ActiveJob<DownloadEvent>>,
}

struct ActiveJob<T> {
    receiver: mpsc::UnboundedReceiver<T>,
    parameters: Value,
}

enum CanvasEvent {
    Progress(CanvasProgressEvent),
    Finished(Result<CanvasJobResult, String>),
}

enum LoraEvent {
    Progress(TrainingProgress),
    Finished(Result<TrainingResult, String>),
}

enum VoiceEvent {
    Progress(meais_core::worker::WorkerProgress),
    Finished(Result<VoiceResult, String>),
}

pub struct VoiceResult {
    pub output: Value,
    pub artifacts: Vec<PathBuf>,
}

#[derive(Debug)]
enum ViewerEvent {
    Progress(ViewerProgress),
    Finished(Result<ViewerResult, String>),
}

#[derive(Debug)]
struct ViewerProgress {
    fraction: f32,
    step: String,
}

#[derive(Debug)]
enum ViewerResult {
    Enlarge(ViewerWorkerResult),
    Clarity {
        result: ViewerWorkerResult,
        open_in_viewer: bool,
    },
    Batch(BatchConvertReport),
}

enum DubbingEvent {
    Progress(DubbingProgressEvent),
    Finished(Box<Result<DubbingJobState, String>>),
}

enum ExportEvent {
    Progress(ExportProgress),
    Finished(Result<ExportReport, String>),
}

enum DownloadEvent {
    Progress(DownloadProgress),
    Finished(Box<DownloadFinished>),
}

enum FfmpegEvent {
    Finished(Result<PathBuf, String>),
}

struct DownloadFinished {
    job: Option<DownloadJob>,
    result: Result<DownloadJob, String>,
}

impl JobRuntime {
    pub fn poll(&mut self, state: &mut AppState, runtime: &Runtime) {
        let active_before = self.is_active();
        state.prepare_download_p2p(runtime);
        self.start_canvas(state, runtime);
        self.start_lora(state, runtime);
        self.start_voice(state, runtime);
        self.start_dubbing(state, runtime);
        self.start_viewer(state, runtime);
        self.start_books(state, runtime);
        self.start_playback(state, runtime);
        self.start_export(state);
        self.start_ffmpeg(state, runtime);
        self.start_downloads(state, runtime);
        self.poll_canvas(state);
        self.poll_lora(state);
        self.poll_voice(state);
        self.poll_dubbing(state);
        self.poll_viewer(state);
        self.poll_books(state);
        self.poll_playback(state);
        if state.jobs.playback_pending.is_some() {
            self.start_playback(state, runtime);
        }
        self.poll_export(state);
        self.poll_ffmpeg(state);
        self.poll_downloads(state, runtime);
        if active_before && !self.is_active() {
            state.mark_session_dirty();
        }
    }

    pub fn is_active(&self) -> bool {
        self.canvas.is_some()
            || self.lora.is_some()
            || self.voice.is_some()
            || self.dubbing.is_some()
            || self.viewer.is_some()
            || self.books.is_some()
            || self.playback.is_some()
            || self.export.is_some()
            || self.ffmpeg.is_some()
            || !self.downloads.is_empty()
    }

    fn start_canvas(&mut self, state: &mut AppState, runtime: &Runtime) {
        if self.canvas.is_some() {
            return;
        }
        let Some(mut job) = state.jobs.canvas.pending.take() else {
            return;
        };
        let Some(cancellation) = state.jobs.canvas.cancellation.clone() else {
            return;
        };
        if !job.parameters.contains_key("output_directory")
            && !job.parameters.contains_key("output_dir")
        {
            let output_directory = state.paths.home().join("outputs").join("images");
            job.parameters.insert(
                "output_directory".into(),
                Value::String(output_directory.to_string_lossy().into_owned()),
            );
        }
        let bridge = CanvasWorkerBridge::new(
            python_worker_spec("images_worker.py"),
            job.base_model_id.clone(),
            GpuLock::from_paths(&state.paths),
            Arc::new(
                WorkerAgeEstimator::new(python_worker_spec("images_worker.py"))
                    .with_models_dir(state.paths.models().to_path_buf()),
            ),
        );
        let parameters = serde_json::to_value(&job).unwrap_or(Value::Null);
        let (sender, receiver) = mpsc::unbounded_channel();
        let (progress, mut worker_events) = mpsc::unbounded_channel();
        let event_sender = sender.clone();
        runtime.spawn(async move {
            while let Some(event) = worker_events.recv().await {
                if event_sender.send(CanvasEvent::Progress(event)).is_err() {
                    break;
                }
            }
        });
        runtime.spawn(async move {
            let result = bridge
                .run_job(&job, Some(progress), cancellation)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(CanvasEvent::Finished(result));
        });
        self.canvas = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    fn poll_canvas(&mut self, state: &mut AppState) {
        let mut disconnected = false;
        let mut finished = false;
        let mut history_outputs = Vec::new();
        let mut history_error = None;
        let parameters = self
            .canvas
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = &mut self.canvas {
            loop {
                match active.receiver.try_recv() {
                    Ok(CanvasEvent::Progress(event)) => {
                        if let Some(progress) = &mut state.jobs.canvas.progress {
                            progress.set_fraction(event.fraction);
                            progress.set_step(
                                event
                                    .message
                                    .unwrap_or_else(|| humanize_stage(&event.stage)),
                            );
                        }
                    }
                    Ok(CanvasEvent::Finished(result)) => {
                        finished = true;
                        match result {
                            Ok(result) => {
                                history_outputs = result.artifacts.clone();
                                state.images.gallery.extend(result.artifacts);
                                state.images.notice = Some("Image generation completed".into());
                                if let Some(progress) = &mut state.jobs.canvas.progress {
                                    progress.set_step("Image saved");
                                    progress.complete(Instant::now());
                                }
                                state.success_toast("Image generation completed");
                            }
                            Err(error) => {
                                history_error = Some(error.clone());
                                finish_image_error(
                                    &mut state.jobs.canvas.progress,
                                    &error,
                                    &mut state.images.notice,
                                );
                            }
                        }
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The Canvas worker disconnected".into());
            finish_image_error(
                &mut state.jobs.canvas.progress,
                "The Canvas worker disconnected",
                &mut state.images.notice,
            );
        }
        if finished || disconnected {
            record_history(
                state,
                "canvas",
                state.jobs.canvas.progress.clone(),
                parameters,
                history_outputs,
                history_error,
            );
            self.canvas = None;
            state.jobs.canvas.cancellation = None;
        }
    }

    fn start_lora(&mut self, state: &mut AppState, runtime: &Runtime) {
        if self.lora.is_some() {
            return;
        }
        let Some(mut job) = state.jobs.lora.pending.take() else {
            return;
        };
        let Some(cancellation) = state.jobs.lora.cancellation.clone() else {
            return;
        };
        let bridge = ForgeTrainingBridge::new(
            python_worker_spec("images_worker.py"),
            job.config.base_model.model_id(),
            GpuLock::from_paths(&state.paths),
            Arc::new(
                WorkerAgeEstimator::new(python_worker_spec("images_worker.py"))
                    .with_models_dir(state.paths.models().to_path_buf()),
            ),
        );
        let parameters = serde_json::to_value(&job.config).unwrap_or(Value::Null);
        let (sender, receiver) = mpsc::unbounded_channel();
        let (progress, mut worker_events) = mpsc::unbounded_channel();
        let event_sender = sender.clone();
        runtime.spawn(async move {
            while let Some(event) = worker_events.recv().await {
                if event_sender.send(LoraEvent::Progress(event)).is_err() {
                    break;
                }
            }
        });
        runtime.spawn(async move {
            let result = bridge
                .run_job(&mut job, Some(progress), cancellation)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(LoraEvent::Finished(result));
        });
        self.lora = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    fn poll_lora(&mut self, state: &mut AppState) {
        let mut disconnected = false;
        let mut finished = false;
        let mut history_outputs = Vec::new();
        let mut history_error = None;
        let parameters = self
            .lora
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = &mut self.lora {
            loop {
                match active.receiver.try_recv() {
                    Ok(LoraEvent::Progress(event)) => {
                        state.jobs.lora.telemetry.record_progress(
                            &event.stage,
                            event.message.as_deref(),
                            (event.stage == "training").then_some(event.step),
                            Some(event.total_steps),
                        );
                        if let Some(progress) = &mut state.jobs.lora.progress {
                            progress.set_fraction(event.fraction);
                            progress.set_step(event.message.unwrap_or_else(|| {
                                format!(
                                    "{} · step {}/{}",
                                    humanize_stage(&event.stage),
                                    event.step,
                                    event.total_steps
                                )
                            }));
                        }
                    }
                    Ok(LoraEvent::Finished(result)) => {
                        finished = true;
                        match result {
                            Ok(result) => {
                                history_outputs = result
                                    .checkpoints
                                    .iter()
                                    .chain(result.previews.iter())
                                    .cloned()
                                    .collect();
                                state.jobs.lora.telemetry.record_lora_result(
                                    result.checkpoints.clone(),
                                    result.previews.clone(),
                                    &result.output,
                                );
                                let final_checkpoint = result
                                    .output
                                    .get("checkpoint_path")
                                    .and_then(Value::as_str)
                                    .map(PathBuf::from)
                                    .or_else(|| result.checkpoints.first().cloned());
                                state.images.lora_file_path = final_checkpoint
                                    .as_ref()
                                    .map(|path| path.to_string_lossy().into_owned())
                                    .unwrap_or_default();
                                if let Some(lora_path) = final_checkpoint.as_ref() {
                                    let rating =
                                        meais_images::forge::lora_content_rating(lora_path);
                                    if let Some(mut manifest) =
                                        meais_images::forge::LoraManifest::read_for_lora(lora_path)
                                    {
                                        manifest.content_rating = rating;
                                        let _ = manifest.write();
                                    }
                                }
                                state.images.reload_lora_library();
                                state.images.notice = Some(format!(
                                    "LoRA training completed · {} checkpoint(s)",
                                    result.checkpoints.len()
                                ));
                                if let Some(progress) = &mut state.jobs.lora.progress {
                                    progress.set_step("Checkpoint saved");
                                    progress.complete(Instant::now());
                                }
                                state.success_toast("LoRA training completed");
                            }
                            Err(error) => {
                                history_error = Some(error.clone());
                                finish_image_error(
                                    &mut state.jobs.lora.progress,
                                    &error,
                                    &mut state.images.notice,
                                );
                            }
                        }
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The LoRA training worker disconnected".into());
            finish_image_error(
                &mut state.jobs.lora.progress,
                "The LoRA training worker disconnected",
                &mut state.images.notice,
            );
        }
        if finished || disconnected {
            state
                .images
                .cleanup_managed_prepared_dataset_after_training();
            record_history(
                state,
                "lora",
                state.jobs.lora.progress.clone(),
                parameters,
                history_outputs,
                history_error,
            );
            self.lora = None;
            state.jobs.lora.cancellation = None;
        }
    }

    fn start_voice(&mut self, state: &mut AppState, runtime: &Runtime) {
        if self.voice.is_some() {
            return;
        }
        let Some(request) = state.jobs.voice.pending.take() else {
            return;
        };
        let models_root = state.paths.models().to_path_buf();
        let mut spec = python_worker_spec("books_worker.py");
        spec.tab = "lora-studio/voice-lora".into();
        spec.model_id = Some(request.config.base_model_id.clone());
        spec.requires_gpu = true;
        spec.vram_mb = 12_288;
        spec.env.insert(
            "MEAIS_MODELS_DIR".into(),
            models_root.to_string_lossy().into_owned(),
        );
        let supervisor =
            WorkerSupervisor::new(spec).with_gpu_lock(GpuLock::from_paths(&state.paths));
        let dataset_source = request.config.dataset_dir.clone();
        let prepare_target_fallback = request.output_dir.join("dataset");
        let mdl_model_id = request
            .output_dir
            .strip_prefix(&models_root)
            .expect("Voice output must be inside the managed model library")
            .to_string_lossy()
            .replace('\\', "/");
        let ui_language = state.settings.language;
        let voice_name = request.config.voice_name.clone();
        let base_model_id = request.config.base_model_id.clone();
        let mut worker_request = WorkerRequest {
            operation: "books.voice_train".into(),
            model_id: Some(base_model_id.clone()),
            input: serde_json::json!({
                "dataset": dataset_source,
                "output_dir": request.output_dir,
                "voice_id": mdl_model_id,
                "voice_name": voice_name,
                "models_dir": models_root.to_string_lossy().to_string(),
                "base_model_id": base_model_id,
                "rank": request.config.rank,
                "alpha": request.config.alpha,
                "lr": request.config.lr,
                "epochs": request.config.epochs,
                "batch_size": request.config.batch_size,
                "grad_accum": request.config.grad_accum,
                "adapter_scale": request.config.adapter_scale,
            }),
            parameters: Default::default(),
        };
        let parameters = serde_json::to_value(crate::jobs::VoiceJobParameters {
            config: request.config.clone(),
            output_root: request
                .output_dir
                .parent()
                .map(PathBuf::from)
                .unwrap_or_default(),
        })
        .unwrap_or(Value::Null);
        let cancellation = request.cancellation;
        let (sender, receiver) = mpsc::unbounded_channel();
        runtime.spawn(async move {
            let outcome = async {
                if meais_books::audiobook::voice_training::dataset_needs_preparation(
                    &dataset_source,
                ) || dataset_source.is_file()
                {
                    let ru = matches!(ui_language, crate::i18n::Language::Russian);
                    let target = if dataset_source.is_dir() {
                        dataset_source.clone()
                    } else {
                        prepare_target_fallback.clone()
                    };
                    let _ = sender.send(VoiceEvent::Progress(meais_core::worker::WorkerProgress {
                        fraction: 0.02,
                        stage: Some("preparing_dataset".into()),
                        message: Some(if ru {
                            "Подготовка датасета: нарезка и расшифровка аудио…".into()
                        } else {
                            "Preparing dataset: slicing and transcribing audio…".into()
                        }),
                    }));
                    let prepare_request =
                        meais_books::audiobook::voice_training::VoicePrepareRequest {
                            input_path: dataset_source.clone(),
                            output_dir: target,
                            language: if ru { "ru".into() } else { "en".into() },
                            ..Default::default()
                        };
                    let progress_sender = sender.clone();
                    let prepared = tokio::task::spawn_blocking(move || {
                        meais_books::audiobook::voice_training::prepare_voice_dataset_with_progress(
                            &prepare_request,
                            |fraction, _stage, message| {
                                let text = message.unwrap_or_else(|| {
                                    if ru {
                                        "Расшифровка фрагментов…".into()
                                    } else {
                                        "Transcribing clips…".into()
                                    }
                                });
                                let _ = progress_sender.send(VoiceEvent::Progress(
                                    meais_core::worker::WorkerProgress {
                                        fraction: 0.02 + fraction.clamp(0.0, 1.0) * 0.18,
                                        stage: Some("preparing_dataset".into()),
                                        message: Some(text),
                                    },
                                ));
                            },
                        )
                    })
                    .await
                    .map_err(|error| format!("Dataset preparation task failed: {error}"))?
                    .map_err(|error| {
                        if ru {
                            format!("Не удалось подготовить датасет: {error}")
                        } else {
                            format!("Could not prepare the voice dataset: {error}")
                        }
                    })?;
                    if let Some(map) = worker_request.input.as_object_mut() {
                        map.insert(
                            "dataset".into(),
                            Value::String(prepared.output_dir.to_string_lossy().into_owned()),
                        );
                    }
                }
                run_voice_worker(supervisor, worker_request, cancellation, sender.clone()).await
            }
            .await;
            let result = outcome.inspect(|result| {
                if let Err(error) = books::register_trained_voice_lora_mdl(
                    &models_root,
                    &result.output,
                    &voice_name,
                    &base_model_id,
                ) {
                    tracing::warn!(error = %error, "voice MDL store registration warning");
                }
            });
            let _ = sender.send(VoiceEvent::Finished(result));
        });
        self.voice = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    fn poll_voice(&mut self, state: &mut AppState) {
        let mut disconnected = false;
        let mut finished = false;
        let mut history_outputs = Vec::new();
        let mut history_error = None;
        let parameters = self
            .voice
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = &mut self.voice {
            loop {
                match active.receiver.try_recv() {
                    Ok(VoiceEvent::Progress(event)) => {
                        let stage = event.stage.as_deref().unwrap_or("training");
                        state.jobs.voice.telemetry.record_progress(
                            stage,
                            event.message.as_deref(),
                            None,
                            None,
                        );
                        if let Some(progress) = &mut state.jobs.voice.progress {
                            progress.set_fraction(event.fraction);
                            progress.set_step(event.message.unwrap_or_else(|| {
                                humanize_stage(event.stage.as_deref().unwrap_or("training"))
                            }));
                        }
                    }
                    Ok(VoiceEvent::Finished(result)) => {
                        finished = true;
                        match result {
                            Ok(result) => {
                                history_outputs = result.artifacts.clone();
                                state
                                    .jobs
                                    .voice
                                    .telemetry
                                    .record_voice_result(&result.output);
                                state.voices.manifest_path = result
                                    .output
                                    .get("manifest_path")
                                    .and_then(Value::as_str)
                                    .map(PathBuf::from)
                                    .or_else(|| result.artifacts.last().cloned());
                                if let Some(dataset) = result
                                    .output
                                    .get("dataset")
                                    .and_then(Value::as_str)
                                    .map(PathBuf::from)
                                    .filter(|dir| dir.is_dir())
                                {
                                    state.voices.config.dataset_dir = dataset;
                                }
                                let registered = result
                                    .output
                                    .get("mdl_model_dir")
                                    .and_then(Value::as_str)
                                    .map(PathBuf::from)
                                    .is_some_and(|dir| dir.join("meais-model.json").is_file());
                                state.voices.notice = Some(
                                    if result.output.get("dry_run").and_then(Value::as_bool)
                                        == Some(true)
                                    {
                                        "Voice worker completed in CPU baseline mode".into()
                                    } else if registered {
                                        "Voice training completed and registered in model store"
                                            .into()
                                    } else {
                                        "Voice training completed".into()
                                    },
                                );
                                if let Some(progress) = &mut state.jobs.voice.progress {
                                    progress.set_step("Voice adapter artifacts saved");
                                    progress.complete(Instant::now());
                                }
                                state.success_toast("Voice training completed");
                            }
                            Err(error) => {
                                history_error = Some(error.clone());
                                finish_voice_error(state, &error);
                            }
                        }
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The voice training worker disconnected".into());
            finish_voice_error(state, "The voice training worker disconnected");
        }
        if finished || disconnected {
            state
                .models
                .trained_loras
                .refresh(&state.paths, state.settings.nsfw_enabled);
            record_history(
                state,
                "voice",
                state.jobs.voice.progress.clone(),
                parameters,
                history_outputs,
                history_error,
            );
            self.voice = None;
            state.jobs.voice.cancellation = None;
        }
    }

    fn start_dubbing(&mut self, state: &mut AppState, runtime: &Runtime) {
        if self.dubbing.is_some() {
            return;
        }
        let Some(checkpoint) = state.jobs.dubbing.pending_checkpoint.take() else {
            return;
        };
        let Some(cancellation) = state.jobs.dubbing.cancellation.clone() else {
            return;
        };
        let parameters = serde_json::to_value(crate::jobs::DubbingJobParameters {
            checkpoint_path: checkpoint.clone(),
        })
        .unwrap_or(Value::Null);
        let gpu_lock = GpuLock::from_paths(&state.paths);
        let pool = Arc::new(PersistentWorkerPool::new().with_gpu_lock(gpu_lock.clone()));
        let worker = DubbingWorkerBridge::new(python_worker_spec("dubbing_worker.py"), gpu_lock)
            .with_persistent_pool(pool.clone());
        let translator = DubbingTranslator::local_or_worker(
            format!(
                "http://{}:{}",
                state.chat.sidecar_config.host, state.chat.sidecar_config.port
            ),
            worker.clone(),
            state.chat.sidecar_status == meais_chat_engine::SidecarStatus::Ready,
        );
        let pipeline = match translator.with_options(state.dubbing.translation_options) {
            Ok(translator) => DubbingPipeline::new(translator, worker),
            Err(error) => {
                state.dubbing.notice = Some(error.to_string());
                if let Some(progress) = &mut state.jobs.dubbing.progress {
                    progress.fail(error.to_string(), Instant::now());
                }
                record_history(
                    state,
                    "dubbing",
                    state.jobs.dubbing.progress.clone(),
                    parameters,
                    Vec::new(),
                    Some(error.to_string()),
                );
                return;
            }
        };
        let (sender, receiver) = mpsc::unbounded_channel();
        let progress = sender.clone();
        runtime.spawn(async move {
            let result = pipeline
                .resume_with_progress(checkpoint, cancellation, move |event| {
                    let _ = progress.send(DubbingEvent::Progress(event));
                })
                .await;
            pool.release_all().await;
            let result = result.map_err(|error| error.to_string());
            let _ = sender.send(DubbingEvent::Finished(Box::new(result)));
        });
        self.dubbing = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    fn poll_dubbing(&mut self, state: &mut AppState) {
        let mut disconnected = false;
        let mut finished = false;
        let mut history_outputs = Vec::new();
        let mut history_error = None;
        let parameters = self
            .dubbing
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = &mut self.dubbing {
            loop {
                match active.receiver.try_recv() {
                    Ok(DubbingEvent::Progress(event)) => {
                        if let Some(progress) = &mut state.jobs.dubbing.progress {
                            progress.set_fraction(event.fraction);
                            progress.set_step(event.message.clone().unwrap_or_else(|| {
                                format!(
                                    "{} · {:.1}%",
                                    humanize_stage(&format!("{:?}", event.stage)),
                                    event.percentage
                                )
                            }));
                        }
                        if event.status != StageStatus::Running {
                            if let Ok(job) =
                                DubbingJobState::load(state.dubbing.checkpoint_path.trim())
                            {
                                state.dubbing.state = Some(job);
                            }
                        } else if let Some(job) = &mut state.dubbing.state {
                            job.current_stage = event.stage;
                            let completed = job
                                .stages
                                .iter()
                                .filter(|record| record.status == StageStatus::Completed)
                                .count() as f32;
                            let stage_fraction = (event.fraction
                                * meais_dubbing::PIPELINE_STAGES.len() as f32
                                - completed)
                                .clamp(0.0, 1.0);
                            if let Some(record) = job
                                .stages
                                .iter_mut()
                                .find(|record| record.stage == event.stage)
                            {
                                record.status = event.status;
                                record.fraction = stage_fraction;
                                record.message = event.message;
                            }
                        }
                    }
                    Ok(DubbingEvent::Finished(result)) => {
                        finished = true;
                        match *result {
                            Ok(job) => {
                                let completion_notice = job
                                    .record(meais_dubbing::PipelineStage::MuxMkv)
                                    .and_then(|record| record.message.clone())
                                    .unwrap_or_else(|| "Dub Studio pipeline completed".into());
                                history_outputs = vec![job.config.output_path.clone()];
                                state.dubbing.state = Some(job);
                                state.dubbing.notice = Some(completion_notice);
                                if let Some(progress) = &mut state.jobs.dubbing.progress {
                                    progress.set_step("Dubbed video saved");
                                    progress.complete(Instant::now());
                                }
                                state.success_toast("Dub Studio pipeline completed");
                            }
                            Err(error) => {
                                if !error.to_ascii_lowercase().contains("cancel") {
                                    history_error = Some(error.clone());
                                }
                                if let Ok(job) =
                                    DubbingJobState::load(state.dubbing.checkpoint_path.trim())
                                {
                                    state.dubbing.state = Some(job);
                                }
                                state.dubbing.notice = Some(error.clone());
                                if let Some(progress) = &mut state.jobs.dubbing.progress {
                                    if error.to_ascii_lowercase().contains("cancel") {
                                        progress.cancel(Instant::now());
                                    } else {
                                        progress.fail(error, Instant::now());
                                    }
                                }
                            }
                        }
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The dubbing worker disconnected".into());
            state.dubbing.notice = Some("The dubbing worker disconnected".into());
            if let Some(progress) = &mut state.jobs.dubbing.progress {
                progress.fail("The dubbing worker disconnected", Instant::now());
            }
        }
        if finished || disconnected {
            if let Ok(job) =
                DubbingJobState::load(parameters["checkpoint_path"].as_str().unwrap_or_default())
            {
                if let Err(error) =
                    meais_dubbing::cleanup::cleanup_intermediate_audio_after_job(&job)
                {
                    state.error_toast(format!("Dub Studio temporary-file cleanup failed: {error}"));
                }
            }
            record_history(
                state,
                "dubbing",
                state.jobs.dubbing.progress.clone(),
                parameters,
                history_outputs,
                history_error,
            );
            self.dubbing = None;
            state.jobs.dubbing.cancellation = None;
        }
    }

    fn start_viewer(&mut self, state: &mut AppState, runtime: &Runtime) {
        if self.viewer.is_some() {
            return;
        }
        let Some(request) = state.jobs.viewer.pending.take() else {
            return;
        };
        let parameters = serde_json::to_value(&request).unwrap_or(Value::Null);
        let cancellation = state.jobs.viewer.cancellation.clone().unwrap_or_default();
        let (sender, receiver) = mpsc::unbounded_channel();
        let lock = GpuLock::from_paths(&state.paths);
        match request {
            crate::jobs::ViewerJobRequest::Enlarge(request) => {
                let progress_sender = sender.clone();
                runtime.spawn(async move {
                    let bridge =
                        EnlargeWorkerBridge::new(python_worker_spec("viewer_worker.py"), lock);
                    let (progress, mut updates) = mpsc::unbounded_channel::<ViewerWorkerProgress>();
                    tokio::spawn(async move {
                        while let Some(update) = updates.recv().await {
                            let _ = progress_sender.send(ViewerEvent::Progress(ViewerProgress {
                                fraction: update.fraction,
                                step: update
                                    .message
                                    .or(update.stage)
                                    .unwrap_or_else(|| "Enlarging image".into()),
                            }));
                        }
                    });
                    let result = bridge
                        .enlarge(request, Some(progress), cancellation)
                        .await
                        .map(ViewerResult::Enlarge)
                        .map_err(|error| error.to_string());
                    let _ = sender.send(ViewerEvent::Finished(result));
                });
            }
            crate::jobs::ViewerJobRequest::Clarity(request) => {
                let progress_sender = sender.clone();
                let open_in_viewer = request.media_kind == ClarityMediaKind::Image;
                runtime.spawn(async move {
                    let bridge =
                        ClarityWorkerBridge::new(python_worker_spec("viewer_worker.py"), lock);
                    let (progress, mut updates) = mpsc::unbounded_channel::<ViewerWorkerProgress>();
                    tokio::spawn(async move {
                        while let Some(update) = updates.recv().await {
                            let _ = progress_sender.send(ViewerEvent::Progress(ViewerProgress {
                                fraction: update.fraction,
                                step: update
                                    .message
                                    .or(update.stage)
                                    .unwrap_or_else(|| "Restoring image".into()),
                            }));
                        }
                    });
                    let result = bridge
                        .restore(request, Some(progress), cancellation)
                        .await
                        .map(|result| ViewerResult::Clarity {
                            result,
                            open_in_viewer,
                        })
                        .map_err(|error| error.to_string());
                    let _ = sender.send(ViewerEvent::Finished(result));
                });
            }
            crate::jobs::ViewerJobRequest::Batch(plan) => {
                runtime.spawn_blocking(move || {
                    let progress_sender = sender.clone();
                    let result = BatchConverter::new(plan.config.clone())
                        .and_then(|converter| {
                            converter.run_with_progress(
                                &plan,
                                cancellation,
                                move |completed, total, step| {
                                    let _ = progress_sender.send(ViewerEvent::Progress(
                                        ViewerProgress {
                                            fraction: completed as f32 / total.max(1) as f32,
                                            step,
                                        },
                                    ));
                                },
                            )
                        })
                        .map(ViewerResult::Batch)
                        .map_err(|error| error.to_string());
                    let _ = sender.send(ViewerEvent::Finished(result));
                });
            }
        }
        self.viewer = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    fn poll_viewer(&mut self, state: &mut AppState) {
        let mut finished = false;
        let mut disconnected = false;
        let mut history_outputs = Vec::new();
        let mut history_error = None;
        let mut output_directory = None;
        let parameters = self
            .viewer
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = self.viewer.as_mut() {
            loop {
                match active.receiver.try_recv() {
                    Ok(ViewerEvent::Progress(event)) => {
                        if let Some(progress) = state.jobs.viewer.progress.as_mut() {
                            progress.set_fraction(event.fraction);
                            progress.set_step(event.step);
                        }
                    }
                    Ok(ViewerEvent::Finished(result)) => {
                        finished = true;
                        match result {
                            Ok(ViewerResult::Enlarge(result)) => {
                                history_outputs = vec![result.output_path.clone()];
                                state.viewer.open_asset(&result.output_path);
                                state.viewer.notice = Some(format!(
                                    "Enlarge complete · {}",
                                    result.output_path.display()
                                ));
                                if let Some(progress) = state.jobs.viewer.progress.as_mut() {
                                    progress.set_step("Enlarged image saved");
                                    progress.complete(Instant::now());
                                }
                            }
                            Ok(ViewerResult::Clarity {
                                result,
                                open_in_viewer,
                            }) => {
                                history_outputs = vec![result.output_path.clone()];
                                if open_in_viewer {
                                    state.viewer.open_asset(&result.output_path);
                                }
                                state.viewer.notice = Some(format!(
                                    "Clarity complete · {}",
                                    result.output_path.display()
                                ));
                                if let Some(progress) = state.jobs.viewer.progress.as_mut() {
                                    progress.set_step("Restored output saved");
                                    progress.complete(Instant::now());
                                }
                            }
                            Ok(ViewerResult::Batch(report)) => {
                                history_outputs = report
                                    .items
                                    .iter()
                                    .filter_map(|item| match item {
                                        BatchItemStatus::Completed { output_path, .. } => {
                                            Some(output_path.clone())
                                        }
                                        _ => None,
                                    })
                                    .collect();
                                output_directory = parameters
                                    .pointer("/request/config/output_directory")
                                    .and_then(Value::as_str)
                                    .map(PathBuf::from);
                                let summary = format!(
                                    "Batch convert: {} completed, {} skipped, {} failed, {} cancelled",
                                    report.completed, report.skipped, report.failed, report.cancelled
                                );
                                state.viewer.notice = Some(summary.clone());
                                if let Some(progress) = state.jobs.viewer.progress.as_mut() {
                                    progress.set_step(summary);
                                    if report.failed > 0 || report.cancelled > 0 {
                                        progress.cancel(Instant::now());
                                    } else {
                                        progress.complete(Instant::now());
                                    }
                                }
                            }
                            Err(error) => {
                                state.viewer.notice = Some(error.clone());
                                if !error.to_ascii_lowercase().contains("cancel") {
                                    history_error = Some(error.clone());
                                }
                                if let Some(progress) = state.jobs.viewer.progress.as_mut() {
                                    if error.to_ascii_lowercase().contains("cancel") {
                                        progress.cancel(Instant::now());
                                    } else {
                                        progress.fail(error, Instant::now());
                                    }
                                }
                            }
                        }
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The Viewer worker disconnected".into());
            if let Some(progress) = state.jobs.viewer.progress.as_mut() {
                progress.fail("The Viewer worker disconnected", Instant::now());
            }
        }
        if finished || disconnected {
            output_directory = output_directory.or_else(|| {
                parameters
                    .pointer("/request/config/output_directory")
                    .and_then(Value::as_str)
                    .map(PathBuf::from)
            });
            record_history(
                state,
                "viewer",
                state.jobs.viewer.progress.clone(),
                parameters,
                history_outputs,
                history_error,
            );
            if let Some(path) = output_directory {
                state.viewer.batch.output_directory = path;
            }
            self.viewer = None;
            state.jobs.viewer.cancellation = None;
        }
    }

    fn start_export(&mut self, state: &mut AppState) {
        if self.export.is_some() {
            return;
        }
        let Some(request) = state.jobs.export.pending.take() else {
            return;
        };
        let parameters = serde_json::to_value(&request).unwrap_or(Value::Null);
        let cancellation = state.jobs.export.cancellation.clone();
        let (sender, receiver) = mpsc::unbounded_channel();
        std::thread::spawn(move || {
            let result = export_project_with_progress(&request, |event| {
                if cancellation.load(Ordering::Relaxed) {
                    return Err(ExportError::Cancelled);
                }
                let _ = sender.send(ExportEvent::Progress(event));
                Ok(())
            })
            .map_err(|error| error.to_string());
            let _ = sender.send(ExportEvent::Finished(result));
        });
        self.export = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    fn poll_export(&mut self, state: &mut AppState) {
        let mut disconnected = false;
        let mut finished = false;
        let mut history_outputs = Vec::new();
        let mut history_error = None;
        let parameters = self
            .export
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = &mut self.export {
            loop {
                match active.receiver.try_recv() {
                    Ok(ExportEvent::Progress(event)) => {
                        if let Some(progress) = &mut state.jobs.export.progress {
                            if event.total > 0 {
                                progress.set_fraction(event.completed as f32 / event.total as f32);
                            }
                            progress.set_step(match event.member {
                                Some(member) => format!("Added {member}"),
                                None => format!("Preparing {} output file(s)", event.total),
                            });
                        }
                    }
                    Ok(ExportEvent::Finished(result)) => {
                        finished = true;
                        match result {
                            Ok(report) => {
                                history_outputs = vec![report.output.clone()];
                                if let Some(progress) = &mut state.jobs.export.progress {
                                    progress.set_step("Project archive saved");
                                    progress.complete(Instant::now());
                                }
                                state.success_toast(format!(
                                    "Project archive exported: {}",
                                    report.output.display()
                                ));
                            }
                            Err(error) => {
                                if let Some(progress) = &mut state.jobs.export.progress {
                                    if error.to_ascii_lowercase().contains("cancel") {
                                        progress.cancel(Instant::now());
                                    } else {
                                        history_error = Some(error.clone());
                                        progress.fail(error.clone(), Instant::now());
                                    }
                                }
                                if error.to_ascii_lowercase().contains("cancel") {
                                    state.toast("Project export cancelled");
                                } else {
                                    state.error_toast(format!("Project export failed: {error}"));
                                }
                            }
                        }
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The project export worker disconnected".into());
            if let Some(progress) = &mut state.jobs.export.progress {
                progress.fail("The project export worker disconnected", Instant::now());
            }
            state.error_toast("Project export failed: The project export worker disconnected");
        }
        if finished || disconnected {
            record_history(
                state,
                "export",
                state.jobs.export.progress.clone(),
                parameters,
                history_outputs,
                history_error,
            );
            self.export = None;
            state.jobs.export.pending = None;
        }
    }

    fn start_ffmpeg(&mut self, state: &mut AppState, runtime: &Runtime) {
        if self.ffmpeg.is_some() {
            return;
        }
        let Some(request) = state.jobs.ffmpeg.pending.take() else {
            return;
        };
        let parameters = serde_json::to_value(crate::jobs::FfmpegJobParameters {
            tools: request.tools.clone(),
        })
        .unwrap_or(Value::Null);
        if let Some(progress) = &mut state.jobs.ffmpeg.progress {
            progress.set_fraction(0.0);
            progress.set_indeterminate();
            progress.set_step("Downloading and verifying ffmpeg");
        }
        let (sender, receiver) = mpsc::unbounded_channel();
        runtime.spawn(async move {
            let result =
                meais_dubbing::ffmpeg::ensure_ffmpeg_at(request.tools, request.cancellation)
                    .await
                    .map_err(|error| error.to_string());
            let _ = sender.send(FfmpegEvent::Finished(result));
        });
        self.ffmpeg = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    fn poll_ffmpeg(&mut self, state: &mut AppState) {
        let mut disconnected = false;
        let mut finished = false;
        let mut output = None;
        let mut history_error = None;
        let parameters = self
            .ffmpeg
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = &mut self.ffmpeg {
            match active.receiver.try_recv() {
                Ok(FfmpegEvent::Finished(result)) => {
                    finished = true;
                    match result {
                        Ok(path) => {
                            output = Some(path.clone());
                            state.wizard.ffmpeg_path = Some(path);
                            if let Some(progress) = &mut state.jobs.ffmpeg.progress {
                                progress.set_step("ffmpeg ready");
                                progress.complete(Instant::now());
                            }
                            state.success_toast("ffmpeg installation completed");
                        }
                        Err(error) => {
                            state.dubbing.notice = Some(error.clone());
                            if let Some(progress) = &mut state.jobs.ffmpeg.progress {
                                if error.to_ascii_lowercase().contains("cancel") {
                                    progress.cancel(Instant::now());
                                } else {
                                    history_error = Some(error.clone());
                                    progress.fail(error, Instant::now());
                                }
                            }
                        }
                    }
                }
                Err(mpsc::error::TryRecvError::Empty) => {}
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    disconnected = true;
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The ffmpeg installer disconnected".into());
            if let Some(progress) = &mut state.jobs.ffmpeg.progress {
                progress.fail("The ffmpeg installer disconnected", Instant::now());
            }
        }
        if finished || disconnected {
            record_history(
                state,
                "ffmpeg",
                state.jobs.ffmpeg.progress.clone(),
                parameters,
                output.into_iter().collect(),
                history_error,
            );
            self.ffmpeg = None;
            state.jobs.ffmpeg.cancellation = None;
        }
    }

    fn start_downloads(&mut self, state: &mut AppState, runtime: &Runtime) {
        for job in std::mem::take(&mut state.jobs.pending_downloads) {
            let id = job.id;
            let queue = state.jobs.download_queue.clone();
            let (sender, receiver) = mpsc::unbounded_channel();
            let (progress_sender, mut progress_receiver) = mpsc::channel(16);
            let event_sender = sender.clone();
            runtime.spawn(async move {
                while let Some(progress) = progress_receiver.recv().await {
                    if event_sender
                        .send(DownloadEvent::Progress(progress))
                        .is_err()
                    {
                        break;
                    }
                }
            });
            runtime.spawn(async move {
                queue.enqueue(job).await;
                let result = queue
                    .run(id, Some(progress_sender))
                    .await
                    .map_err(|error| error.to_string());
                let job = queue.job(id).await;
                let _ = sender.send(DownloadEvent::Finished(Box::new(DownloadFinished {
                    job,
                    result,
                })));
            });
            let parameters = serde_json::to_value(crate::jobs::DownloadJobParameters::from(
                &state.jobs.downloads[&id].job,
            ))
            .unwrap_or(Value::Null);
            self.downloads.insert(
                id,
                ActiveJob {
                    receiver,
                    parameters,
                },
            );
        }
    }

    fn poll_downloads(&mut self, state: &mut AppState, runtime: &Runtime) {
        let cancelled = state
            .jobs
            .downloads
            .values_mut()
            .filter(|download| {
                download.cancel_requested && !download.cancel_sent && download.progress.is_running()
            })
            .map(|download| {
                download.cancel_sent = true;
                download.job.id
            })
            .collect::<Vec<_>>();
        for id in cancelled {
            let queue = state.jobs.download_queue.clone();
            runtime.spawn(async move {
                let _ = queue.cancel(id).await;
            });
        }

        let mut completed = Vec::new();
        for (id, active) in &mut self.downloads {
            let mut disconnected = false;
            let mut verified_model = None;
            loop {
                match active.receiver.try_recv() {
                    Ok(DownloadEvent::Progress(event)) => {
                        if let Some(download) = state.jobs.downloads.get_mut(id) {
                            download.downloaded_bytes = event.downloaded_bytes;
                            download.total_bytes = event.total_bytes;
                            if let Some(total) = event.total_bytes.filter(|total| *total > 0) {
                                download
                                    .progress
                                    .set_fraction(event.downloaded_bytes as f32 / total as f32);
                                download.progress.set_step(format!(
                                    "{} of {}",
                                    format_bytes(event.downloaded_bytes),
                                    format_bytes(total)
                                ));
                            } else {
                                download.progress.set_indeterminate();
                                download.progress.set_step(format!(
                                    "{} downloaded · total unknown",
                                    format_bytes(event.downloaded_bytes)
                                ));
                            }
                        }
                    }
                    Ok(DownloadEvent::Finished(finished)) => {
                        let DownloadFinished { job, result } = *finished;
                        let mut history_error = None;
                        if let Some(download) = state.jobs.downloads.get_mut(id) {
                            if let Some(job) = job {
                                download.downloaded_bytes = job.downloaded_bytes;
                                download.total_bytes = job.expected_size;
                                download.job = job;
                            }
                            match result {
                                Ok(_) => {
                                    download.progress.set_step("Download verified");
                                    download.progress.complete(Instant::now());
                                    verified_model = Some(download.job.model_id.clone());
                                    state.models.notice = Some(format!(
                                        "Downloaded and verified {}",
                                        download.job.destination.display()
                                    ));
                                }
                                Err(error) => {
                                    if download.cancel_requested
                                        || error.to_ascii_lowercase().contains("cancel")
                                    {
                                        download.progress.cancel(Instant::now());
                                    } else {
                                        history_error = Some(error.clone());
                                        download.progress.fail(error.clone(), Instant::now());
                                    }
                                    state.models.notice = Some(error);
                                }
                            }
                        }
                        if let Some(model_id) = verified_model.take() {
                            match meais_core::setup::finalize_model_if_ready(
                                &state.paths,
                                &model_id,
                            ) {
                                Ok(true) => {
                                    state.models.refresh(&state.paths);
                                    state.wizard.refresh_installed(&state.paths);
                                }
                                Ok(false) => {}
                                Err(error) => {
                                    state.models.notice = Some(format!(
                                        "Model files downloaded; descriptor finalization failed: {error}"
                                    ));
                                }
                            }
                        }
                        if let Some(download) = state.jobs.downloads.get(id) {
                            let output_paths =
                                if download.progress.status == crate::ui::JobStatus::Completed {
                                    vec![download.job.destination.clone()]
                                } else {
                                    Vec::new()
                                };
                            record_history(
                                state,
                                "download",
                                Some(download.progress.clone()),
                                active.parameters.clone(),
                                output_paths,
                                history_error,
                            );
                        }
                        completed.push(*id);
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if disconnected {
                let progress = if let Some(download) = state.jobs.downloads.get_mut(id) {
                    download
                        .progress
                        .fail("The download worker disconnected", Instant::now());
                    Some(download.progress.clone())
                } else {
                    None
                };
                record_history(
                    state,
                    "download",
                    progress,
                    active.parameters.clone(),
                    Vec::new(),
                    Some("The download worker disconnected".into()),
                );
                completed.push(*id);
            }
        }
        for id in completed {
            self.downloads.remove(&id);
        }
        let active = state
            .jobs
            .downloads
            .values()
            .filter(|download| download.progress.is_running())
            .map(|download| download.job.destination.clone())
            .collect::<Vec<_>>();
        if let Err(error) = meais_core::cleanup::cleanup_partial_downloads(
            state.paths.models(),
            &active,
            meais_core::cleanup::DEFAULT_ORPHAN_AGE,
        ) {
            state.error_toast(format!("Download temporary-file cleanup failed: {error}"));
        }
    }
}

fn record_history(
    state: &mut AppState,
    kind: &str,
    progress: Option<crate::ui::JobProgress>,
    parameters: Value,
    output_paths: Vec<PathBuf>,
    error: Option<String>,
) {
    let Some(progress) = progress else {
        return;
    };
    if let Err(save_error) =
        state
            .jobs
            .record_terminal(kind, &progress, parameters, output_paths, error.as_deref())
    {
        state.error_toast(format!("Unable to save job history: {save_error}"));
    }
}

fn finish_image_error(
    progress: &mut Option<crate::ui::JobProgress>,
    error: &str,
    notice: &mut Option<String>,
) {
    *notice = Some(error.to_owned());
    if let Some(progress) = progress {
        if error.to_ascii_lowercase().contains("cancel") {
            progress.cancel(Instant::now());
        } else {
            progress.fail(error, Instant::now());
        }
    }
}

fn finish_voice_error(state: &mut AppState, error: &str) {
    state.voices.error = Some(error.to_owned());
    if let Some(progress) = &mut state.jobs.voice.progress {
        if error.to_ascii_lowercase().contains("cancel") {
            progress.cancel(Instant::now());
        } else {
            progress.fail(error, Instant::now());
        }
    }
}

async fn run_voice_worker(
    supervisor: WorkerSupervisor,
    request: WorkerRequest,
    cancellation: meais_chat_engine::CancellationToken,
    progress: mpsc::UnboundedSender<VoiceEvent>,
) -> Result<VoiceResult, String> {
    let envelope = WorkerEnvelope::request(request);
    let mut handle = supervisor
        .spawn(envelope)
        .await
        .map_err(|error| error.to_string())?;
    let mut result = None;
    loop {
        let event = tokio::select! {
            _ = cancellation.cancelled() => {
                let _ = handle.cancel_and_wait().await;
                return Err("The operation was cancelled".into());
            }
            event = handle.recv() => event,
        };
        match event {
            Some(WorkerEvent::Message(envelope)) => match envelope.message {
                WorkerMessage::Progress(event) => {
                    let _ = progress.send(VoiceEvent::Progress(event));
                }
                WorkerMessage::Result(result_message) => {
                    result = Some(VoiceResult {
                        output: result_message.output,
                        artifacts: result_message.artifacts,
                    });
                }
                WorkerMessage::Error(error) => {
                    return Err(format!("{}: {}", error.code, error.message));
                }
                WorkerMessage::Cancel(cancel) => {
                    return Err(cancel
                        .reason
                        .unwrap_or_else(|| "The operation was cancelled".into()));
                }
                WorkerMessage::Request(_) => {
                    return Err("The voice worker emitted an unexpected request".into());
                }
                WorkerMessage::Log(_) => {}
            },
            Some(WorkerEvent::Exited(WorkerExitCode::Ok)) => {
                return result.ok_or_else(|| "The voice worker returned no result".into());
            }
            Some(WorkerEvent::Exited(WorkerExitCode::Cancelled)) => {
                return Err("The operation was cancelled".into());
            }
            Some(WorkerEvent::Exited(code)) => {
                return Err(format!("The voice worker exited with code {}", code.code()));
            }
            None => return Err("The voice worker event stream ended unexpectedly".into()),
        }
    }
}

pub(crate) fn python_worker_spec(script: &str) -> WorkerSpec {
    let mut spec = WorkerSpec::new("python3");
    spec.args
        .push(resolve_worker_script(script).to_string_lossy().into_owned());
    spec
}

fn resolve_worker_script(script: &str) -> PathBuf {
    if let Some(directory) = std::env::var_os("MEAIS_WORKERS_DIR").filter(|value| !value.is_empty())
    {
        return PathBuf::from(directory).join(script);
    }
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf));
    let manifest_workers = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .map(|root| root.join("workers"));
    resolve_worker_script_from(
        script,
        exe_dir.as_deref(),
        cwd.as_deref(),
        manifest_workers.as_deref(),
    )
}

fn resolve_worker_script_from(
    script: &str,
    exe_dir: Option<&std::path::Path>,
    cwd: Option<&std::path::Path>,
    manifest_workers: Option<&std::path::Path>,
) -> PathBuf {
    let mut directories = Vec::new();
    if let Some(exe_dir) = exe_dir {
        directories.push(exe_dir.join("workers"));
        if let Some(parent) = exe_dir.parent() {
            directories.push(parent.join("workers"));
            if let Some(grandparent) = parent.parent() {
                directories.push(grandparent.join("workers"));
            }
        }
    }
    if let Some(cwd) = cwd {
        directories.push(cwd.join("workers"));
    }
    if let Some(manifest_workers) = manifest_workers {
        directories.push(manifest_workers.to_path_buf());
    }
    let fallback = directories
        .first()
        .cloned()
        .unwrap_or_else(|| PathBuf::from("workers"));
    let relative = directories
        .into_iter()
        .map(|directory| directory.join(script))
        .find(|candidate| candidate.is_file());
    relative.unwrap_or_else(|| fallback.join(script))
}

fn humanize_stage(stage: &str) -> String {
    let stage = stage.replace(['_', '-'], " ");
    let mut characters = stage.chars();
    characters
        .next()
        .map(|first| first.to_uppercase().collect::<String>() + characters.as_str())
        .unwrap_or_else(|| "Working".into())
}

fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::JobsState;
    use meais_chat_engine::CancellationToken;
    use meais_core::export::{ExportKind, ExportProjectRequest};

    #[test]
    fn lora_completion_deletes_only_managed_prepared_dataset_folder() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut state = AppState::new(meais_core::MeaisPaths::from_home(
            directory.path().join("home"),
        ));
        let raw = directory.path().join("raw-photos");
        std::fs::create_dir_all(&raw).expect("raw dir");
        state.images.set_photos_for_training_dir(raw.clone());

        let managed = state
            .images
            .create_managed_prepared_dataset_dir()
            .expect("managed dir");
        state.images.set_lora_studio_dataset_root(managed.clone());

        let (sender, receiver) = mpsc::unbounded_channel();
        sender
            .send(LoraEvent::Finished(Ok(TrainingResult {
                job_id: Uuid::new_v4(),
                checkpoints: vec![directory.path().join("out.safetensors")],
                previews: Vec::new(),
                output: Value::Null,
            })))
            .expect("send result");

        let mut jobs = JobRuntime {
            lora: Some(ActiveJob {
                receiver,
                parameters: Value::Null,
            }),
            ..JobRuntime::default()
        };
        jobs.poll_lora(&mut state);

        assert!(!managed.exists());
        assert!(state.images.managed_prepared_dataset_dir.is_none());
        assert_eq!(state.images.training.dataset_root, raw);
        assert!(raw.exists());

        let user_folder = directory.path().join("user-prepared");
        std::fs::create_dir_all(&user_folder).expect("user folder");
        state
            .images
            .set_photos_for_training_dir(user_folder.clone());
        state.images.managed_prepared_dataset_dir = Some(user_folder.clone());
        state
            .images
            .cleanup_managed_prepared_dataset_after_training();
        assert!(user_folder.exists());
        assert!(state.images.managed_prepared_dataset_dir.is_none());
    }

    #[test]
    fn lora_failure_cancel_and_disconnect_clean_managed_temp_but_keep_unmanaged() {
        let directory = tempfile::tempdir().expect("temporary directory");
        for outcome in 0..3 {
            let mut state = AppState::new(meais_core::MeaisPaths::from_home(
                directory.path().join(format!("home-{outcome}")),
            ));
            let raw = directory.path().join(format!("raw-photos-{outcome}"));
            std::fs::create_dir_all(&raw).expect("raw dir");
            state.images.set_photos_for_training_dir(raw.clone());

            let managed = state
                .images
                .create_managed_prepared_dataset_dir()
                .expect("managed dir");
            state.images.set_lora_studio_dataset_root(managed.clone());

            let user_unmanaged = std::env::temp_dir().join(format!(
                "user-unmanaged-lora-{}-{outcome}",
                uuid::Uuid::new_v4().simple()
            ));
            std::fs::create_dir_all(&user_unmanaged).expect("unmanaged user folder");
            state.images.training.dataset_root = raw.clone();

            let (sender, receiver) = mpsc::unbounded_channel();
            match outcome {
                0 => {
                    sender
                        .send(LoraEvent::Finished(Err(
                            "training failed: CUDA OOM".to_owned()
                        )))
                        .expect("send failure");
                }
                1 => {
                    sender
                        .send(LoraEvent::Finished(Err("cancelled".to_owned())))
                        .expect("send cancel");
                }
                _ => drop(sender),
            }

            let mut jobs = JobRuntime {
                lora: Some(ActiveJob {
                    receiver,
                    parameters: Value::Null,
                }),
                ..JobRuntime::default()
            };
            jobs.poll_lora(&mut state);

            assert!(!managed.exists(), "managed temp cleaned on terminal path");
            assert!(state.images.managed_prepared_dataset_dir.is_none());
            assert!(state.images.training.dataset_root != managed);
            assert!(raw.exists(), "user photos folder untouched");
            assert!(user_unmanaged.exists(), "unmanaged folder untouched");
            assert!(jobs.lora.is_none());
            let _ = std::fs::remove_dir_all(&user_unmanaged);
        }
    }

    #[test]
    fn export_runtime_writes_an_archive_and_persistent_history() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path().join("data"));
        let mut state = AppState::new(paths);
        let image = directory.path().join("image.png");
        std::fs::write(&image, b"image").unwrap();
        let output = directory.path().join("project.zip");
        let mut request = ExportProjectRequest::new(&output);
        request.add_file(image, ExportKind::Image);
        let id = state.jobs.start_export(request).expect("queue export");
        let runtime = Runtime::new().expect("runtime");
        let mut jobs = JobRuntime::default();

        for _ in 0..1_000 {
            jobs.poll(&mut state, &runtime);
            if !jobs.is_active() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        assert!(output.is_file());
        let entry = state.jobs.history_entry(&id).expect("export history");
        assert_eq!(entry.kind, "export");
        assert_eq!(
            entry.status,
            meais_core::job_history::JobHistoryStatus::Completed
        );
        assert_eq!(entry.output_paths, vec![output]);
        assert_eq!(entry.parameters["files"][0]["kind"], "image");
    }

    #[test]
    fn viewer_batch_converts_an_image_through_the_live_job_boundary() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("source.png");
        image::RgbaImage::from_pixel(8, 8, image::Rgba([20, 40, 60, 255]))
            .save(&input)
            .expect("save PNG");
        let output = directory.path().join("converted");
        let config =
            meais_viewer::BatchConvertConfig::new(&output, meais_viewer::MediaFormat::Jpeg);
        let converter = meais_viewer::BatchConverter::new(config.clone()).expect("converter");
        let plan = converter.plan(&[input]).expect("plan");
        let mut jobs = JobsState::default();
        jobs.start_viewer(crate::jobs::ViewerJobRequest::Batch(plan.clone()))
            .expect("queue conversion");
        let runtime = Runtime::new().expect("runtime");
        let mut state = AppState::new(meais_core::MeaisPaths::from_home(
            directory.path().join("home"),
        ));
        state.jobs.viewer = jobs.viewer;
        let mut worker = JobRuntime::default();
        for _ in 0..1_000 {
            worker.poll(&mut state, &runtime);
            if worker.viewer.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(worker.viewer.is_none());
        assert!(output.join("source.jpg").is_file());
        assert_eq!(
            state
                .jobs
                .viewer
                .progress
                .as_ref()
                .map(|progress| progress.status),
            Some(crate::ui::JobStatus::Completed)
        );
        assert_eq!(
            state
                .jobs
                .history
                .first()
                .map(|entry| entry.output_paths.as_slice()),
            Some(&[output.join("source.jpg")][..])
        );
    }

    #[test]
    fn cancelled_viewer_batch_does_not_write_output() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("source.png");
        image::RgbaImage::from_pixel(8, 8, image::Rgba([20, 40, 60, 255]))
            .save(&input)
            .expect("save PNG");
        let output = directory.path().join("converted");
        let converter = meais_viewer::BatchConverter::new(meais_viewer::BatchConvertConfig::new(
            &output,
            meais_viewer::MediaFormat::Png,
        ))
        .expect("converter");
        let plan = converter.plan(&[input]).expect("plan");
        let token = CancellationToken::new();
        token.cancel();
        let report = converter.run(&plan, token).expect("cancelled report");
        assert_eq!(report.cancelled, 1);
        assert!(!output.exists());
    }

    #[test]
    fn worker_script_is_found_relative_to_the_executable() {
        let root = tempfile::tempdir().expect("temp root");
        let exe_dir = root.path().join("bin");
        std::fs::create_dir_all(&exe_dir).unwrap();
        let workers_dir = root.path().join("workers");
        std::fs::create_dir_all(&workers_dir).unwrap();
        let script = workers_dir.join("images_worker.py");
        std::fs::write(&script, b"# worker").unwrap();
        let unrelated_cwd = root.path().join("elsewhere");
        std::fs::create_dir_all(&unrelated_cwd).unwrap();

        let resolved = resolve_worker_script_from(
            "images_worker.py",
            Some(&exe_dir),
            Some(&unrelated_cwd),
            None,
        );
        assert_eq!(resolved, script);
    }

    #[test]
    fn worker_script_falls_back_to_cwd_workers_directory() {
        let root = tempfile::tempdir().expect("temp root");
        let exe_dir = root.path().join("target").join("debug");
        std::fs::create_dir_all(&exe_dir).unwrap();
        let cwd = root.path().join("checkout");
        let workers_dir = cwd.join("workers");
        std::fs::create_dir_all(&workers_dir).unwrap();
        let script = workers_dir.join("images_worker.py");
        std::fs::write(&script, b"# worker").unwrap();

        let resolved =
            resolve_worker_script_from("images_worker.py", Some(&exe_dir), Some(&cwd), None);
        assert_eq!(resolved, script);
    }
}
