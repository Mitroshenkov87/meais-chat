use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use meais_chat_engine::CancellationToken;
use meais_core::{
    gpu_lock::GpuLock,
    worker::{
        PersistentWorkerPool, WorkerEnvelope, WorkerEvent, WorkerMessage, WorkerRequest,
        WorkerSpec, WorkerSupervisor,
    },
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;

use crate::{
    audio::read_audio,
    config::{LanguageCode, TimeFitConfig},
    ffmpeg::ensure_ffmpeg,
    segments::{
        AlignedSegment, DiarizedTranscript, ReferenceClip, SynthesizedSegment, TranslatedSegment,
    },
    timefit::{run_time_stretch, time_fit_audio_command},
    DubbingError, Result,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccentuateRequest {
    pub model_id: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccentuateResponse {
    pub accentuated_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StemSeparateRequest {
    pub model_id: String,
    pub input_audio: PathBuf,
    pub vocals_output: PathBuf,
    pub accompaniment_output: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StemSeparateResponse {
    pub vocals_path: PathBuf,
    pub accompaniment_path: Option<PathBuf>,
    #[serde(default)]
    pub passthrough: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslateRequest {
    pub model_id: String,
    pub source_language: Option<LanguageCode>,
    pub target_language: LanguageCode,
    pub texts: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslateResponse {
    pub translations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrDiarizeRequest {
    pub asr_model_id: String,
    pub forced_aligner_model_id: String,
    pub diarization_model_id: String,
    pub vocals_path: PathBuf,
    pub work_dir: PathBuf,
    pub source_language: Option<LanguageCode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrDiarizeResponse {
    pub transcript: DiarizedTranscript,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesizeTtsRequest {
    pub model_id: String,
    pub segment: TranslatedSegment,
    pub reference_clip: Option<ReferenceClip>,
    pub output_path: PathBuf,
    pub target_language: LanguageCode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizeTtsResponse {
    pub segment: SynthesizedSegment,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeStretchAlignRequest {
    pub model_id: String,
    pub translated: TranslatedSegment,
    pub synthesized: SynthesizedSegment,
    pub output_path: PathBuf,
    pub time_fit: TimeFitConfig,
    #[serde(default)]
    pub media_duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeStretchAlignResponse {
    pub segment: AlignedSegment,
}

#[derive(Debug, Clone)]
pub struct DubbingWorkerBridge {
    spec: WorkerSpec,
    gpu_lock: GpuLock,
    ffmpeg: Option<PathBuf>,
    persistent_pool: Option<Arc<PersistentWorkerPool>>,
    voice: Option<String>,
    reference_audio: Option<PathBuf>,
    reference_text: Option<String>,
}

impl DubbingWorkerBridge {
    pub fn new(mut spec: WorkerSpec, gpu_lock: GpuLock) -> Self {
        spec.requires_gpu = true;
        Self {
            spec,
            gpu_lock,
            ffmpeg: None,
            persistent_pool: None,
            voice: None,
            reference_audio: None,
            reference_text: None,
        }
    }

    pub fn with_ffmpeg(mut self, ffmpeg: impl Into<PathBuf>) -> Self {
        self.ffmpeg = Some(ffmpeg.into());
        self
    }

    pub fn with_persistent_pool(mut self, pool: Arc<PersistentWorkerPool>) -> Self {
        self.persistent_pool = Some(pool);
        self
    }

    pub async fn release_persistent_worker(&self) {
        if let Some(pool) = &self.persistent_pool {
            pool.release_all().await;
        }
    }

    pub fn with_voice_options(
        mut self,
        voice: Option<String>,
        reference_audio: Option<PathBuf>,
        reference_text: Option<String>,
    ) -> Self {
        self.voice = voice.filter(|value| !value.trim().is_empty());
        self.reference_audio = reference_audio;
        self.reference_text = reference_text.filter(|value| !value.trim().is_empty());
        self
    }

    pub fn spec(&self) -> &WorkerSpec {
        &self.spec
    }

    pub fn gpu_lock(&self) -> &GpuLock {
        &self.gpu_lock
    }

    pub async fn stem_separate(
        &self,
        request: StemSeparateRequest,
        cancellation: CancellationToken,
    ) -> Result<StemSeparateResponse> {
        validate_stem_separation_model_id(&request.model_id)?;
        validate_path("stem separation input", &request.input_audio)?;
        validate_path("vocals output", &request.vocals_output)?;
        validate_path("accompaniment output", &request.accompaniment_output)?;
        if request.vocals_output == request.accompaniment_output {
            return Err(DubbingError::invalid_input(
                "stem separation",
                "vocals and accompaniment outputs must differ",
            ));
        }
        let response: StemSeparateResponse = self
            .execute("stem_separate", &request.model_id, &request, cancellation)
            .await?;
        validate_path("worker vocals output", &response.vocals_path)?;
        if let Some(accompaniment) = &response.accompaniment_path {
            validate_path("worker accompaniment output", accompaniment)?;
            if response.vocals_path == *accompaniment {
                return Err(DubbingError::Worker(
                    "stem separation returned the same path for both stems".into(),
                ));
            }
        } else if !response.passthrough {
            return Err(DubbingError::Worker(
                "stem separation omitted accompaniment without reporting passthrough".into(),
            ));
        }
        Ok(response)
    }

    pub async fn accentuate(
        &self,
        request: AccentuateRequest,
        cancellation: CancellationToken,
    ) -> Result<AccentuateResponse> {
        validate_model_id(&request.model_id)?;
        if request.text.trim().is_empty() {
            return Err(DubbingError::invalid_input(
                "Russian accentuation",
                "text must not be empty",
            ));
        }
        self.execute(
            "books.accentuate",
            &request.model_id,
            &request,
            cancellation,
        )
        .await
    }

    pub async fn translate(
        &self,
        request: TranslateRequest,
        cancellation: CancellationToken,
    ) -> Result<TranslateResponse> {
        validate_model_id(&request.model_id)?;
        if request.texts.is_empty() || request.texts.iter().any(|text| text.trim().is_empty()) {
            return Err(DubbingError::invalid_input(
                "translation",
                "at least one nonempty source text is required",
            ));
        }
        let response: TranslateResponse = self
            .execute("translate", &request.model_id, &request, cancellation)
            .await?;
        if response.translations.len() != request.texts.len()
            || response
                .translations
                .iter()
                .any(|text| text.trim().is_empty())
        {
            return Err(DubbingError::Worker(
                "translation returned an empty or incomplete result".into(),
            ));
        }
        Ok(response)
    }

    pub async fn asr_diarize(
        &self,
        request: AsrDiarizeRequest,
        cancellation: CancellationToken,
    ) -> Result<AsrDiarizeResponse> {
        validate_model_id(&request.asr_model_id)?;
        validate_model_id(&request.forced_aligner_model_id)?;
        validate_model_id(&request.diarization_model_id)?;
        validate_path("ASR input", &request.vocals_path)?;
        validate_path("ASR working directory", &request.work_dir)?;
        let model_id = request.asr_model_id.clone();
        let mut parameters = BTreeMap::new();
        parameters.insert(
            "diarization_model_id".into(),
            Value::String(request.diarization_model_id.clone()),
        );
        parameters.insert(
            "forced_aligner_model_id".into(),
            Value::String(request.forced_aligner_model_id.clone()),
        );
        let mut response: AsrDiarizeResponse = self
            .execute_with_parameters("asr_diarize", &model_id, &request, parameters, cancellation)
            .await?;
        response.transcript.validate()?;
        response.transcript.rebuild_speakers();
        Ok(response)
    }

    pub async fn synthesize_tts(
        &self,
        request: SynthesizeTtsRequest,
        cancellation: CancellationToken,
    ) -> Result<SynthesizeTtsResponse> {
        validate_model_id(&request.model_id)?;
        request.segment.validate()?;
        validate_path("TTS output", &request.output_path)?;
        if let Some(reference) = &request.reference_clip {
            validate_path("speaker reference clip", &reference.path)?;
            if reference.duration_ms == 0 || !reference.quality_score.is_finite() {
                return Err(DubbingError::invalid_input(
                    "voice cloning",
                    "the reference clip must have a positive duration and finite quality score",
                ));
            }
        }
        let mut input = serde_json::to_value(&request)?;
        if let Some(object) = input.as_object_mut() {
            if let Some(voice) = &self.voice {
                object.insert("voice".into(), Value::String(voice.clone()));
                object.insert("voice_model_id".into(), Value::String(voice.clone()));
            }
            if let Some(reference_audio) = &self.reference_audio {
                object.insert(
                    "reference_audio".into(),
                    Value::String(reference_audio.to_string_lossy().into_owned()),
                );
            }
            if let Some(reference_text) = &self.reference_text {
                object.insert(
                    "reference_text".into(),
                    Value::String(reference_text.clone()),
                );
            }
        }
        let response: SynthesizeTtsResponse = self
            .execute("synthesize_tts", &request.model_id, &input, cancellation)
            .await?;
        response.segment.validate()?;
        if response.segment.source_segment_id != request.segment.source_segment_id
            || response.segment.speaker != request.segment.speaker
        {
            return Err(DubbingError::Worker(
                "voice cloning returned a segment with mismatched identity".into(),
            ));
        }
        Ok(response)
    }

    pub async fn time_stretch_align(
        &self,
        request: TimeStretchAlignRequest,
        cancellation: CancellationToken,
    ) -> Result<TimeStretchAlignResponse> {
        validate_model_id(&request.model_id)?;
        request.time_fit.validate()?;
        request.translated.validate()?;
        request.synthesized.validate()?;
        validate_path("aligned audio output", &request.output_path)?;
        if request.translated.source_segment_id != request.synthesized.source_segment_id {
            return Err(DubbingError::invalid_input(
                "time alignment",
                "translated and synthesized segment identifiers must match",
            ));
        }
        if cancellation.is_cancelled() {
            return Err(DubbingError::Cancelled);
        }
        let source_segment_id = request.translated.source_segment_id;
        let speaker = request.translated.speaker.clone();
        let time_fit = request.time_fit;
        let (request, stretch_rate) = tokio::task::spawn_blocking(move || {
            let input = read_audio(&request.synthesized.audio_path)?;
            let input_duration_sec = input.duration_sec();
            if input_duration_sec <= 0.0 {
                return Err(DubbingError::invalid_input(
                    "time alignment",
                    "synthesized audio must have positive duration",
                ));
            }
            let media_end_ms = request.media_duration_ms.unwrap_or(u64::MAX);
            let slot_end_ms = request.translated.end_ms.min(media_end_ms);
            if slot_end_ms <= request.translated.start_ms {
                return Err(DubbingError::invalid_input(
                    "time alignment",
                    "the segment starts at or beyond the source media duration",
                ));
            }
            let target_duration_sec = (slot_end_ms - request.translated.start_ms) as f64 / 1_000.0;
            let stretch_rate = (input_duration_sec / target_duration_sec).clamp(
                f64::from(request.time_fit.min_rate),
                f64::from(request.time_fit.max_rate),
            );
            Ok::<_, DubbingError>((request, stretch_rate))
        })
        .await??;
        let ffmpeg = match &self.ffmpeg {
            Some(ffmpeg) => ffmpeg.clone(),
            None => ensure_ffmpeg(cancellation.clone()).await?,
        };
        let media_end_ms = request.media_duration_ms.unwrap_or(u64::MAX);
        let slot_end_ms = request.translated.end_ms.min(media_end_ms);
        let maximum_duration_sec = (slot_end_ms - request.translated.start_ms) as f64 / 1_000.0;
        let command = time_fit_audio_command(
            ffmpeg,
            &request.synthesized.audio_path,
            &request.output_path,
            stretch_rate,
            maximum_duration_sec,
        )?;
        run_time_stretch(command, cancellation.clone()).await?;
        let output_path = request.output_path.clone();
        let output = tokio::task::spawn_blocking(move || read_audio(output_path)).await??;
        let duration_ms = (output.duration_sec() * 1_000.0).round().max(1.0) as u64;
        let end_ms = request
            .translated
            .start_ms
            .checked_add(duration_ms)
            .ok_or_else(|| {
                DubbingError::invalid_input("time alignment", "aligned segment end overflows")
            })?
            .min(media_end_ms);
        let response = TimeStretchAlignResponse {
            segment: AlignedSegment {
                source_segment_id: request.translated.source_segment_id,
                speaker: request.translated.speaker,
                target_start_ms: request.translated.start_ms,
                target_end_ms: request.translated.end_ms,
                start_ms: request.translated.start_ms,
                end_ms,
                audio_path: request.output_path,
                stretch_rate: stretch_rate as f32,
                shift_ms: 0,
                translated_text: request.translated.translated_text,
            },
        };
        if cancellation.is_cancelled() {
            return Err(DubbingError::Cancelled);
        }
        response.segment.validate()?;
        if response.segment.source_segment_id != source_segment_id
            || response.segment.speaker != speaker
            || response.segment.stretch_rate < time_fit.min_rate
            || response.segment.stretch_rate > time_fit.max_rate
            || response.segment.shift_ms.unsigned_abs() > time_fit.max_shift_ms
        {
            return Err(DubbingError::Worker(
                "time alignment returned a segment outside the requested identity or timing bounds"
                    .into(),
            ));
        }
        Ok(response)
    }

    async fn execute<Request, Response>(
        &self,
        operation: &str,
        model_id: &str,
        request: &Request,
        cancellation: CancellationToken,
    ) -> Result<Response>
    where
        Request: Serialize,
        Response: DeserializeOwned,
    {
        self.execute_with_parameters(operation, model_id, request, BTreeMap::new(), cancellation)
            .await
    }

    async fn execute_with_parameters<Request, Response>(
        &self,
        operation: &str,
        model_id: &str,
        request: &Request,
        parameters: BTreeMap<String, Value>,
        cancellation: CancellationToken,
    ) -> Result<Response>
    where
        Request: Serialize,
        Response: DeserializeOwned,
    {
        if cancellation.is_cancelled() {
            return Err(DubbingError::Cancelled);
        }
        let envelope_model_id = if model_id.is_empty() {
            None
        } else {
            Some(model_id.into())
        };
        let lock_model_id = envelope_model_id
            .clone()
            .unwrap_or_else(|| "original-audio-passthrough".into());
        let worker_request = WorkerRequest {
            operation: operation.into(),
            model_id: envelope_model_id,
            input: serde_json::to_value(request)?,
            parameters,
        };
        let mut spec = self.spec.clone();
        spec.model_id = Some(lock_model_id);
        spec.requires_gpu = true;
        if let Some(pool) = &self.persistent_pool {
            spec.env
                .insert("MEAIS_WORKER_KEEP_ALIVE".into(), "1".into());
            let task_pool = Arc::clone(pool);
            let mut task = tokio::spawn(async move {
                let response = task_pool.execute(spec, worker_request).await?;
                serde_json::from_value::<serde_json::Value>(response.result.output)
                    .map_err(Into::into)
            });
            let result = tokio::select! {
                result = &mut task => result
                    .map_err(|error| DubbingError::Worker(format!("persistent worker task failed: {error}")))
                    .and_then(|result| result),
                _ = cancellation.cancelled() => {
                    task.abort();
                    let _ = task.await;
                    pool.release_all().await;
                    return Err(DubbingError::Cancelled);
                }
            };
            let result = match result {
                Ok(result) => result,
                Err(error) => {
                    pool.release_all().await;
                    return Err(error);
                }
            };
            let decoded = serde_json::from_value(result);
            if decoded.is_err() {
                pool.release_all().await;
            }
            return decoded.map_err(Into::into);
        }
        let envelope = WorkerEnvelope::request(worker_request);
        let supervisor = WorkerSupervisor::new(spec).with_gpu_lock(self.gpu_lock.clone());
        let mut handle = supervisor.spawn(envelope).await?;
        let mut result = None;

        loop {
            let event = tokio::select! {
                _ = cancellation.cancelled() => {
                    let _ = handle.cancel_and_wait().await;
                    return Err(DubbingError::Cancelled);
                }
                event = handle.recv() => event,
            };
            match event {
                Some(WorkerEvent::Message(envelope)) => match envelope.message {
                    WorkerMessage::Progress(progress) => {
                        tracing::trace!(
                            operation,
                            fraction = progress.fraction,
                            message = progress.message.as_deref().unwrap_or(""),
                            "Dubbing worker progress"
                        );
                    }
                    WorkerMessage::Log(log) => {
                        tracing::debug!(operation, message = %log.message, "Dubbing worker log");
                    }
                    WorkerMessage::Result(worker_result) => {
                        if result.is_some() {
                            return Err(DubbingError::Worker(
                                "the worker returned more than one result".into(),
                            ));
                        }
                        result = Some(serde_json::from_value(worker_result.output)?);
                    }
                    WorkerMessage::Error(error) => {
                        let _ = handle.cancel_and_wait().await;
                        return Err(DubbingError::Worker(format!(
                            "{}: {}",
                            error.code, error.message
                        )));
                    }
                    WorkerMessage::Request(_) | WorkerMessage::Cancel(_) => {
                        return Err(DubbingError::Worker(
                            "the worker sent an invalid response envelope".into(),
                        ));
                    }
                },
                Some(WorkerEvent::Exited(exit_code)) => {
                    if !exit_code.is_success() {
                        return Err(
                            if exit_code == meais_core::worker::WorkerExitCode::Cancelled {
                                DubbingError::Cancelled
                            } else {
                                DubbingError::Worker(format!(
                                "the worker exited with code {:?} before completing the request",
                                exit_code
                            ))
                            },
                        );
                    }
                    return result.ok_or_else(|| {
                        DubbingError::Worker("the worker exited without a result".into())
                    });
                }
                None => {
                    return Err(DubbingError::Worker(
                        "the worker event stream closed unexpectedly".into(),
                    ));
                }
            }
        }
    }
}

fn validate_model_id(model_id: &str) -> Result<()> {
    meais_core::mdl::types::validate_model_id(model_id).map_err(|_| {
        DubbingError::invalid_input(
            "worker model identifier",
            format!("`{model_id}` is invalid"),
        )
    })
}

fn validate_stem_separation_model_id(model_id: &str) -> Result<()> {
    if model_id.is_empty() {
        Ok(())
    } else {
        validate_model_id(model_id)
    }
}

fn validate_path(kind: &str, path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        Err(DubbingError::invalid_input(
            kind,
            "the path must not be empty",
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use meais_chat_engine::CancellationToken;
    use meais_core::{
        gpu_lock::GpuLock,
        worker::{WorkerMessage, WorkerRequest, WorkerSpec, WORKER_PROTOCOL},
    };
    use uuid::Uuid;

    use super::{
        validate_stem_separation_model_id, DubbingWorkerBridge, StemSeparateRequest,
        StemSeparateResponse, SynthesizeTtsRequest, TimeStretchAlignRequest,
        TimeStretchAlignResponse, TranslateRequest,
    };
    use crate::{
        audio::{read_audio, write_wav, WavAudio},
        config::{LanguageCode, TimeFitConfig},
        ffmpeg::discover_ffmpeg,
        segments::{ReferenceClip, SpeakerId, SynthesizedSegment, TranslatedSegment},
        DubbingError,
    };

    #[test]
    fn stem_request_serializes_as_worker_input() {
        let request = StemSeparateRequest {
            model_id: "meais-demucs-hybrid".into(),
            input_audio: "source.wav".into(),
            vocals_output: "vocals.wav".into(),
            accompaniment_output: "accompaniment.wav".into(),
        };
        let value = serde_json::to_value(&request).expect("request JSON");
        assert_eq!(value["model_id"], "meais-demucs-hybrid");
        assert_eq!(value["vocals_output"], "vocals.wav");
        let envelope = meais_core::worker::WorkerEnvelope::request(WorkerRequest {
            operation: "stem_separate".into(),
            model_id: Some(request.model_id),
            input: value,
            parameters: Default::default(),
        });
        assert_eq!(envelope.protocol, WORKER_PROTOCOL);
        assert!(matches!(envelope.message, WorkerMessage::Request(_)));
    }

    #[test]
    fn empty_stem_separation_model_id_passes_validation() {
        validate_stem_separation_model_id("").expect("empty separation model selects passthrough");
        validate_stem_separation_model_id("tiger-dnr").expect("selected separation model");
        assert!(validate_stem_separation_model_id("not valid").is_err());
    }

    #[test]
    fn translation_and_passthrough_requests_use_catalog_models_and_optional_stems() {
        let request = TranslateRequest {
            model_id: "mirror-opus-mt-en-ru".into(),
            source_language: Some(LanguageCode::new("en").expect("source")),
            target_language: LanguageCode::new("ru").expect("target"),
            texts: vec!["A line".into()],
        };
        let value = serde_json::to_value(request).expect("translation JSON");
        assert_eq!(value["model_id"], "mirror-opus-mt-en-ru");
        assert_eq!(value["texts"][0], "A line");
        let passthrough: StemSeparateResponse = serde_json::from_value(serde_json::json!({
            "vocals_path": "vocals.wav",
            "accompaniment_path": null,
            "passthrough": true
        }))
        .expect("passthrough response");
        assert_eq!(passthrough.accompaniment_path, None);
    }

    #[test]
    fn tts_and_alignment_requests_retain_segment_identity() {
        let id = Uuid::new_v4();
        let speaker = SpeakerId::new("speaker-a").expect("speaker");
        let translated = TranslatedSegment {
            source_segment_id: id,
            speaker: speaker.clone(),
            start_ms: 0,
            end_ms: 2_000,
            source_text: "Source".into(),
            translated_text: "Target".into(),
            character_budget: 34,
            syllable_budget: 8,
            used_fallback: false,
        };
        let tts = SynthesizeTtsRequest {
            model_id: "meais-xtts-v2".into(),
            segment: translated.clone(),
            reference_clip: Some(ReferenceClip {
                path: "reference.wav".into(),
                source_segment_id: id,
                duration_ms: 2_000,
                quality_score: 0.9,
            }),
            output_path: "speech.wav".into(),
            target_language: LanguageCode::new("ru").expect("language"),
        };
        let value = serde_json::to_value(tts).expect("TTS JSON");
        assert_eq!(value["segment"]["source_segment_id"], id.to_string());
        assert_eq!(value["reference_clip"]["path"], "reference.wav");

        let alignment = TimeStretchAlignRequest {
            model_id: "meais-xtts-v2".into(),
            translated,
            synthesized: SynthesizedSegment {
                source_segment_id: id,
                speaker,
                audio_path: "speech.wav".into(),
                natural_duration_ms: 1_900,
                sample_rate: 48_000,
                channels: 1,
            },
            output_path: "aligned.wav".into(),
            time_fit: TimeFitConfig::default(),
            media_duration_ms: None,
        };
        let value = serde_json::to_value(alignment).expect("alignment JSON");
        assert_eq!(value["time_fit"]["min_rate"], 0.75);
    }

    async fn align_tone(
        target_duration_ms: u64,
        time_fit: TimeFitConfig,
        ffmpeg: PathBuf,
    ) -> (tempfile::TempDir, TimeStretchAlignResponse, WavAudio) {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("synthesized.wav");
        let output = directory.path().join("aligned.flac");
        let samples = (0..8_000)
            .map(|index| 0.5 * (std::f32::consts::TAU * 440.0 * index as f32 / 8_000.0).sin())
            .collect();
        write_wav(&input, &WavAudio::new(samples, 8_000, 1).expect("tone")).expect("write tone");
        let id = Uuid::from_u128(42);
        let speaker = SpeakerId::new("speaker-a").expect("speaker");
        let bridge = DubbingWorkerBridge::new(
            WorkerSpec::new("worker-that-must-not-start"),
            GpuLock::new(directory.path().join("gpu.lock")),
        )
        .with_ffmpeg(ffmpeg);
        let response = bridge
            .time_stretch_align(
                TimeStretchAlignRequest {
                    model_id: "meais-xtts-v2".into(),
                    translated: TranslatedSegment {
                        source_segment_id: id,
                        speaker: speaker.clone(),
                        start_ms: 2_000,
                        end_ms: 2_000 + target_duration_ms,
                        source_text: "Source tone".into(),
                        translated_text: "Aligned tone".into(),
                        character_budget: 20,
                        syllable_budget: 4,
                        used_fallback: false,
                    },
                    synthesized: SynthesizedSegment {
                        source_segment_id: id,
                        speaker,
                        audio_path: input,
                        natural_duration_ms: 9_000,
                        sample_rate: 8_000,
                        channels: 1,
                    },
                    output_path: output,
                    time_fit,
                    media_duration_ms: None,
                },
                CancellationToken::new(),
            )
            .await
            .expect("alignment");
        assert!(!directory.path().join("gpu.lock").exists());
        let audio = read_audio(directory.path().join("aligned.flac")).expect("aligned FLAC");
        (directory, response, audio)
    }

    fn dominant_frequency_hz(audio: &WavAudio) -> f64 {
        let start = audio.frame_count() / 10;
        let end = audio.frame_count() * 9 / 10;
        let samples = &audio.samples[start..end];
        (300..=600)
            .map(|frequency| {
                let step =
                    std::f64::consts::TAU * f64::from(frequency) / f64::from(audio.sample_rate);
                let (real, imaginary) = samples.iter().enumerate().fold(
                    (0.0_f64, 0.0_f64),
                    |(real, imaginary), (index, sample)| {
                        let angle = step * index as f64;
                        (
                            real + f64::from(*sample) * angle.cos(),
                            imaginary + f64::from(*sample) * angle.sin(),
                        )
                    },
                );
                (frequency, real * real + imaginary * imaginary)
            })
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .expect("frequency range")
            .0 as f64
    }

    #[tokio::test]
    async fn ffmpeg_alignment_preserves_tone_pitch() {
        let Some(ffmpeg) = discover_ffmpeg(Path::new("")) else {
            return;
        };
        let time_fit = TimeFitConfig {
            min_rate: 0.75,
            max_rate: 1.25,
            max_shift_ms: 500,
            silence_padding_ms: 80,
        };
        let (_directory, _response, audio) = align_tone(800, time_fit, ffmpeg).await;
        let frequency = dominant_frequency_hz(&audio);
        assert!(
            (frequency - 440.0).abs() <= 2.0,
            "expected 440 Hz after stretching, got {frequency} Hz"
        );
    }

    #[tokio::test]
    async fn alignment_fits_shorter_and_longer_windows_without_worker_or_gpu() {
        let Some(ffmpeg) = discover_ffmpeg(Path::new("")) else {
            return;
        };
        let time_fit = TimeFitConfig {
            min_rate: 0.75,
            max_rate: 1.25,
            max_shift_ms: 500,
            silence_padding_ms: 80,
        };
        for (target_duration_ms, expected_rate) in [(800, 1.25), (1_300, 10.0 / 13.0)] {
            let (directory, response, audio) =
                align_tone(target_duration_ms, time_fit, ffmpeg.clone()).await;
            let segment = response.segment;
            assert!((segment.stretch_rate - expected_rate).abs() < 1e-6);
            let actual_duration_ms = (audio.duration_sec() * 1_000.0).round() as u64;
            assert!((actual_duration_ms as f64 - target_duration_ms as f64).abs() <= 50.0);
            assert_eq!(segment.end_ms - segment.start_ms, actual_duration_ms);
            assert_eq!(segment.source_segment_id, Uuid::from_u128(42));
            assert_eq!(segment.speaker.as_str(), "speaker-a");
            assert_eq!(segment.target_start_ms, 2_000);
            assert_eq!(segment.target_end_ms, 2_000 + target_duration_ms);
            assert_eq!(segment.start_ms, 2_000);
            assert_eq!(segment.shift_ms, 0);
            assert_eq!(segment.audio_path, directory.path().join("aligned.flac"));
            assert_eq!(segment.translated_text, "Aligned tone");
            assert!(audio.samples.iter().any(|sample| sample.abs() > 0.1));
        }
    }

    #[tokio::test]
    async fn alignment_clamps_rate_to_both_time_fit_limits() {
        let Some(ffmpeg) = discover_ffmpeg(Path::new("")) else {
            return;
        };
        let time_fit = TimeFitConfig {
            min_rate: 0.75,
            max_rate: 1.25,
            max_shift_ms: 500,
            silence_padding_ms: 80,
        };
        for (target_duration_ms, expected_rate, expected_duration_ms) in
            [(100, 1.25, 100), (10_000, 0.75, 1_333)]
        {
            let (_directory, response, audio) =
                align_tone(target_duration_ms, time_fit, ffmpeg.clone()).await;
            assert_eq!(response.segment.stretch_rate, expected_rate);
            assert!(
                (audio.duration_sec() * 1_000.0 - f64::from(expected_duration_ms)).abs() <= 50.0
            );
            assert_eq!(
                response.segment.end_ms - response.segment.start_ms,
                (audio.duration_sec() * 1_000.0).round() as u64
            );
            assert!(response.segment.end_ms > response.segment.start_ms);
        }
    }

    #[tokio::test]
    async fn cancellation_prevents_worker_spawn_and_lock_acquisition() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let bridge = DubbingWorkerBridge::new(
            WorkerSpec::new("worker-that-must-not-start"),
            GpuLock::new(directory.path().join("gpu.lock")),
        );
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let result = bridge
            .stem_separate(
                StemSeparateRequest {
                    model_id: "meais-demucs-hybrid".into(),
                    input_audio: "source.wav".into(),
                    vocals_output: "vocals.wav".into(),
                    accompaniment_output: "accompaniment.wav".into(),
                },
                cancellation,
            )
            .await;
        assert!(matches!(result, Err(DubbingError::Cancelled)));
        assert!(!directory.path().join("gpu.lock").exists());
    }

    fn process_alive(pid: u32) -> bool {
        #[cfg(target_os = "linux")]
        {
            Path::new("/proc").join(pid.to_string()).exists()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = pid;
            false
        }
    }

    #[tokio::test]
    async fn persistent_worker_is_reused_within_stage_and_released_between_stages() {
        use std::sync::Arc;
        use std::time::Duration;

        use meais_core::worker::PersistentWorkerPool;

        let directory = tempfile::tempdir().expect("temporary directory");
        let script = r#"
import datetime, json, os, sys, time
with open(os.environ["MIRROR_DUB_PID"], "w") as pid_file:
    pid_file.write(str(os.getpid()))
for raw in sys.stdin:
    envelope = json.loads(raw)
    data = envelope["payload"]["input"]
    if data.get("texts") == ["wait"]:
        with open(os.environ["MIRROR_DUB_WAIT"], "w") as started:
            started.write(str(os.getpid()))
        time.sleep(60)
    response = {
        "protocol": "meais-worker/1",
        "request_id": envelope["request_id"],
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "type": "result",
        "payload": {"output": {"translations": [text.upper() for text in data["texts"]], "pid": os.getpid()}, "artifacts": []},
    }
    sys.stdout.write(json.dumps(response) + "\n")
    sys.stdout.flush()
"#;
        let mut spec = WorkerSpec::new("python3");
        spec.env.insert(
            "MIRROR_DUB_PID".into(),
            directory.path().join("pid").to_string_lossy().into_owned(),
        );
        spec.env.insert(
            "MIRROR_DUB_WAIT".into(),
            directory
                .path()
                .join("waiting")
                .to_string_lossy()
                .into_owned(),
        );
        spec.args = vec!["-c".into(), script.into()];
        let pool = Arc::new(
            PersistentWorkerPool::new()
                .with_gpu_lock(GpuLock::new(directory.path().join("gpu.lock"))),
        );
        let bridge =
            DubbingWorkerBridge::new(spec, GpuLock::new(directory.path().join("unused.lock")))
                .with_persistent_pool(pool.clone());
        let request = |text: &str| TranslateRequest {
            model_id: "mirror-opus-mt-en-ru".into(),
            source_language: Some(LanguageCode::new("en").expect("language")),
            target_language: LanguageCode::new("ru").expect("language"),
            texts: vec![text.into()],
        };
        bridge
            .translate(request("first"), CancellationToken::new())
            .await
            .expect("first translation");
        let first_pid = pool.warm_pid().await.expect("warm worker");
        bridge
            .translate(request("second"), CancellationToken::new())
            .await
            .expect("second translation");
        assert_eq!(pool.warm_pid().await, Some(first_pid));

        bridge.release_persistent_worker().await;
        assert_eq!(pool.warm_pid().await, None);
        assert!(!process_alive(first_pid));
        bridge
            .translate(request("next stage"), CancellationToken::new())
            .await
            .expect("next stage starts a fresh worker");
        let next_pid = pool.warm_pid().await.expect("fresh worker");
        assert_ne!(next_pid, first_pid);

        let cancellation = CancellationToken::new();
        let waiting_cancellation = cancellation.clone();
        let waiting = tokio::spawn(async move {
            bridge
                .translate(request("wait"), waiting_cancellation)
                .await
        });
        tokio::time::timeout(Duration::from_secs(10), async {
            let started = directory.path().join("waiting");
            loop {
                if std::fs::read_to_string(&started).ok().as_deref() == Some(&next_pid.to_string())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("waiting worker stayed warm");
        cancellation.cancel();
        let result = tokio::time::timeout(Duration::from_secs(10), waiting)
            .await
            .expect("cancellation completed")
            .expect("task joined");
        assert!(matches!(result, Err(DubbingError::Cancelled)));
        assert_eq!(pool.warm_pid().await, None);
        assert!(!process_alive(next_pid));
    }
}
