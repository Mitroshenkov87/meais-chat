use std::{collections::BTreeMap, path::PathBuf};

use meais_chat_engine::CancellationToken;
use meais_core::{
    gpu_lock::GpuLock,
    worker::{
        WorkerEnvelope, WorkerEvent, WorkerMessage, WorkerRequest, WorkerSpec, WorkerSupervisor,
    },
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;

use crate::{
    config::{LanguageCode, TimeFitConfig},
    segments::{
        AlignedSegment, DiarizedTranscript, ReferenceClip, SynthesizedSegment, TranslatedSegment,
    },
    DubbingError, Result,
};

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
    pub accompaniment_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrDiarizeRequest {
    pub asr_model_id: String,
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
    pub reference_clip: ReferenceClip,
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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeStretchAlignResponse {
    pub segment: AlignedSegment,
}

#[derive(Debug, Clone)]
pub struct DubbingWorkerBridge {
    spec: WorkerSpec,
    gpu_lock: GpuLock,
}

impl DubbingWorkerBridge {
    pub fn new(mut spec: WorkerSpec, gpu_lock: GpuLock) -> Self {
        spec.requires_gpu = true;
        Self { spec, gpu_lock }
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
        validate_model_id(&request.model_id)?;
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
        validate_path("worker accompaniment output", &response.accompaniment_path)?;
        if response.vocals_path == response.accompaniment_path {
            return Err(DubbingError::Worker(
                "stem separation returned the same path for both stems".into(),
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
        validate_model_id(&request.diarization_model_id)?;
        validate_path("ASR input", &request.vocals_path)?;
        validate_path("ASR working directory", &request.work_dir)?;
        let model_id = request.asr_model_id.clone();
        let mut parameters = BTreeMap::new();
        parameters.insert(
            "diarization_model_id".into(),
            Value::String(request.diarization_model_id.clone()),
        );
        let mut response: AsrDiarizeResponse = self
            .execute_with_parameters(
                "asr_diarize",
                &model_id,
                &request,
                parameters,
                cancellation,
            )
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
        validate_path("speaker reference clip", &request.reference_clip.path)?;
        if request.reference_clip.duration_ms == 0
            || !request.reference_clip.quality_score.is_finite()
        {
            return Err(DubbingError::invalid_input(
                "voice cloning",
                "the reference clip must have a positive duration and finite quality score",
            ));
        }
        let response: SynthesizeTtsResponse = self
            .execute("synthesize_tts", &request.model_id, &request, cancellation)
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
        let response: TimeStretchAlignResponse = self
            .execute(
                "time_stretch_align",
                &request.model_id,
                &request,
                cancellation,
            )
            .await?;
        response.segment.validate()?;
        if response.segment.source_segment_id != request.translated.source_segment_id
            || response.segment.speaker != request.translated.speaker
            || response.segment.stretch_rate < request.time_fit.min_rate
            || response.segment.stretch_rate > request.time_fit.max_rate
            || response.segment.shift_ms.unsigned_abs() > request.time_fit.max_shift_ms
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
        self.execute_with_parameters(
            operation,
            model_id,
            request,
            BTreeMap::new(),
            cancellation,
        )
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
        let envelope = WorkerEnvelope::request(WorkerRequest {
            operation: operation.into(),
            model_id: Some(model_id.into()),
            input: serde_json::to_value(request)?,
            parameters,
        });
        let mut spec = self.spec.clone();
        spec.model_id = Some(model_id.into());
        spec.requires_gpu = true;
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
                        return Err(if exit_code == meais_core::worker::WorkerExitCode::Cancelled {
                            DubbingError::Cancelled
                        } else {
                            DubbingError::Worker(format!(
                                "the worker exited with code {:?} before completing the request",
                                exit_code
                            ))
                        });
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
        DubbingError::invalid_input("worker model identifier", format!("`{model_id}` is invalid"))
    })
}

fn validate_path(kind: &str, path: &PathBuf) -> Result<()> {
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
    use meais_chat_engine::CancellationToken;
    use meais_core::{
        gpu_lock::GpuLock,
        worker::{WorkerMessage, WorkerRequest, WorkerSpec, WORKER_PROTOCOL},
    };
    use uuid::Uuid;

    use super::{
        DubbingWorkerBridge, StemSeparateRequest, SynthesizeTtsRequest, TimeStretchAlignRequest,
    };
    use crate::{
        config::{LanguageCode, TimeFitConfig},
        segments::{
            ReferenceClip, SpeakerId, SynthesizedSegment, TranslatedSegment,
        },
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
            reference_clip: ReferenceClip {
                path: "reference.wav".into(),
                source_segment_id: id,
                duration_ms: 2_000,
                quality_score: 0.9,
            },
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
        };
        let value = serde_json::to_value(alignment).expect("alignment JSON");
        assert_eq!(value["time_fit"]["min_rate"], 0.75);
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
}
