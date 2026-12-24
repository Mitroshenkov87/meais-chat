use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use meais_books::audiobook::{
    russian::{from_plus, normalize_explicit_stress, preserve_user_stress, StressDictionary},
    voice_training::{is_russian_language, DEFAULT_ACCENTOR_MODEL},
};
use meais_chat_engine::CancellationToken;
use meais_core::{
    mdl::LicenseInfo,
    provenance::{MediaKind, ProvenanceRecord},
};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    cleanup::cleanup_intermediate_audio,
    config::{DubbingJobConfig, SubtitleFormat, TimeStretchMode},
    media::{
        audio_extraction_command, inspect_media, mix_dialogue_windows_command, mkv_mux_command,
        run_command, stem_mix_command, CommandSpec, MediaProbeResult,
    },
    script::ScriptLine,
    segments::{
        ass_from_aligned, srt_from_aligned, AlignedSegment, DiarizedTranscript, ReferenceClip,
        ReferenceClipSelector, SpeakerId,
    },
    state::{DubbingJobState, DubbingProgressEvent, PipelineStage, StageArtifacts, StageStatus},
    timefit::{plan_timefit, time_fit_audio_command},
    translate::DubbingTranslator,
    worker::{
        AccentuateRequest, AsrDiarizeRequest, DubbingWorkerBridge, StemSeparateRequest,
        SynthesizeTtsRequest, TimeStretchAlignRequest,
    },
    DubbingError, Result,
};

pub const DEFAULT_CHECKPOINT_FILE: &str = "dubbing-checkpoint.json";
type ProgressCallback = Arc<dyn Fn(DubbingProgressEvent) + Send + Sync>;

#[derive(Clone)]
pub struct DubbingPipeline {
    translator: DubbingTranslator,
    worker: DubbingWorkerBridge,
    ffprobe: PathBuf,
    ffmpeg: PathBuf,
    auto_cleanup: bool,
}

impl DubbingPipeline {
    pub fn new(translator: DubbingTranslator, worker: DubbingWorkerBridge) -> Self {
        Self {
            translator,
            worker,
            ffprobe: PathBuf::from("ffprobe"),
            ffmpeg: PathBuf::from("ffmpeg"),
            auto_cleanup: true,
        }
    }

    pub fn with_media_programs(
        mut self,
        ffprobe: impl Into<PathBuf>,
        ffmpeg: impl Into<PathBuf>,
    ) -> Self {
        self.ffprobe = ffprobe.into();
        self.ffmpeg = ffmpeg.into();
        self
    }

    pub fn with_auto_cleanup(mut self, auto_cleanup: bool) -> Self {
        self.auto_cleanup = auto_cleanup;
        self
    }

    pub fn checkpoint_path(config: &DubbingJobConfig) -> PathBuf {
        config.work_dir.join(DEFAULT_CHECKPOINT_FILE)
    }

    pub async fn run(
        &self,
        config: DubbingJobConfig,
        cancellation: CancellationToken,
    ) -> Result<DubbingJobState> {
        let checkpoint = Self::checkpoint_path(&config);
        let state = DubbingJobState::new(config)?;
        self.execute(state, checkpoint, cancellation, None).await
    }

    pub async fn run_with_progress<F>(
        &self,
        config: DubbingJobConfig,
        cancellation: CancellationToken,
        progress: F,
    ) -> Result<DubbingJobState>
    where
        F: Fn(DubbingProgressEvent) + Send + Sync + 'static,
    {
        let checkpoint = Self::checkpoint_path(&config);
        let state = DubbingJobState::new(config)?;
        self.execute(state, checkpoint, cancellation, Some(Arc::new(progress)))
            .await
    }

    pub async fn run_with_channel(
        &self,
        config: DubbingJobConfig,
        cancellation: CancellationToken,
        progress: tokio::sync::mpsc::UnboundedSender<DubbingProgressEvent>,
    ) -> Result<DubbingJobState> {
        self.run_with_progress(config, cancellation, move |event| {
            let _ = progress.send(event);
        })
        .await
    }

    pub async fn resume(
        &self,
        checkpoint: impl AsRef<Path>,
        cancellation: CancellationToken,
    ) -> Result<DubbingJobState> {
        let checkpoint = checkpoint.as_ref();
        let state = DubbingJobState::load(checkpoint)?;
        self.execute(state, checkpoint.to_path_buf(), cancellation, None)
            .await
    }

    pub async fn resume_with_progress<F>(
        &self,
        checkpoint: impl AsRef<Path>,
        cancellation: CancellationToken,
        progress: F,
    ) -> Result<DubbingJobState>
    where
        F: Fn(DubbingProgressEvent) + Send + Sync + 'static,
    {
        let checkpoint = checkpoint.as_ref();
        let state = DubbingJobState::load(checkpoint)?;
        self.execute(
            state,
            checkpoint.to_path_buf(),
            cancellation,
            Some(Arc::new(progress)),
        )
        .await
    }

    pub async fn resume_with_channel(
        &self,
        checkpoint: impl AsRef<Path>,
        cancellation: CancellationToken,
        progress: tokio::sync::mpsc::UnboundedSender<DubbingProgressEvent>,
    ) -> Result<DubbingJobState> {
        self.resume_with_progress(checkpoint, cancellation, move |event| {
            let _ = progress.send(event);
        })
        .await
    }

    async fn execute(
        &self,
        mut state: DubbingJobState,
        checkpoint: PathBuf,
        cancellation: CancellationToken,
        progress: Option<ProgressCallback>,
    ) -> Result<DubbingJobState> {
        create_directory(&state.config.work_dir)?;
        if let Some(parent) = state
            .config
            .output_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            create_directory(parent)?;
        }

        while let Some(stage) = state.next_pending_stage() {
            if cancellation.is_cancelled() {
                state.cancel()?;
                state.save(&checkpoint)?;
                emit(progress.as_ref(), state.progress_event());
                return Err(DubbingError::Cancelled);
            }
            state.begin_stage(stage)?;
            state.save(&checkpoint)?;
            emit(progress.as_ref(), state.progress_event());

            match self.run_stage(stage, &state, cancellation.clone()).await {
                Ok(artifacts) => {
                    let audio_passthrough =
                        stage == PipelineStage::StemSeparation && artifacts.audio_passthrough;
                    state.complete_stage(stage, artifacts)?;
                    state.save(&checkpoint)?;
                    let mut event = state.progress_event();
                    if stage != PipelineStage::MuxMkv {
                        event.stage = stage;
                        event.status = StageStatus::Completed;
                        event.message = audio_passthrough.then(|| {
                            "Original audio passthrough; no source-separation model is selected"
                                .into()
                        });
                    }
                    if stage == PipelineStage::MuxMkv && self.auto_cleanup {
                        let message = match cleanup_intermediate_audio(&state) {
                            Ok(count) => {
                                format!("Dubbed video saved; removed {count} temporary audio files")
                            }
                            Err(error) => {
                                let message = format!(
                                    "Dubbed video saved; intermediate audio cleanup was incomplete: {error}"
                                );
                                tracing::error!("{message}");
                                message
                            }
                        };
                        if let Some(record) =
                            state.stages.iter_mut().find(|record| record.stage == stage)
                        {
                            record.message = Some(message.clone());
                        }
                        state.save(&checkpoint)?;
                        event.message = Some(message);
                    }
                    emit(progress.as_ref(), event);
                }
                Err(error) => {
                    if matches!(error, DubbingError::Cancelled) || cancellation.is_cancelled() {
                        state.cancel()?;
                    } else {
                        state.fail(error.to_string())?;
                    }
                    state.save(&checkpoint)?;
                    emit(progress.as_ref(), state.progress_event());
                    return Err(error);
                }
            }
        }
        Ok(state)
    }

    async fn run_stage(
        &self,
        stage: PipelineStage,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        match stage {
            PipelineStage::Probe => self.probe(state, cancellation).await,
            PipelineStage::ExtractAudio => self.extract_audio(state, cancellation).await,
            PipelineStage::StemSeparation => self.stem_separate(state, cancellation).await,
            PipelineStage::AsrAndDiarization => self.asr_diarize(state, cancellation).await,
            PipelineStage::Translation => self.translate(state, cancellation).await,
            PipelineStage::VoiceClonedTts => self.synthesize(state, cancellation).await,
            PipelineStage::TimeStretchAlign => self.time_stretch(state, cancellation).await,
            PipelineStage::MixAudio => self.mix_audio(state, cancellation).await,
            PipelineStage::MuxMkv => self.mux(state, cancellation).await,
            PipelineStage::Completed | PipelineStage::Failed | PipelineStage::Cancelled => Err(
                DubbingError::InvalidState(format!("terminal stage {stage:?} cannot be executed")),
            ),
        }
    }

    async fn probe(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let probe =
            inspect_media(self.ffprobe.clone(), &state.config.input_path, cancellation).await?;
        probe.validate_for_dubbing()?;
        probe.selected_audio(&state.config.audio_track)?;
        Ok(StageArtifacts {
            probe: Some(probe),
            ..StageArtifacts::default()
        })
    }

    async fn extract_audio(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let probe = required_probe(state)?;
        let selected = probe.selected_audio(&state.config.audio_track)?;
        let output = state.config.work_dir.join("source-audio.flac");
        let channels = if selected.channels == 1 { 1 } else { 2 };
        let command = audio_extraction_command(
            self.ffmpeg.clone(),
            &state.config.input_path,
            selected.index,
            &output,
            channels,
        )?;
        run_command(command, cancellation).await?;
        Ok(StageArtifacts {
            source_audio: Some(output),
            ..StageArtifacts::default()
        })
    }

    async fn stem_separate(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let input = required_artifacts(state, PipelineStage::ExtractAudio)?
            .source_audio
            .clone()
            .ok_or_else(|| missing_artifact("extracted source audio"))?;
        let vocals = state.config.work_dir.join("vocals.flac");
        let accompaniment = state.config.work_dir.join("accompaniment.flac");
        let response = self
            .worker
            .stem_separate(
                StemSeparateRequest {
                    model_id: state.config.models.separation.clone(),
                    input_audio: input,
                    vocals_output: vocals,
                    accompaniment_output: accompaniment,
                },
                cancellation,
            )
            .await?;
        Ok(StageArtifacts {
            vocals: Some(response.vocals_path),
            accompaniment: response.accompaniment_path,
            audio_passthrough: response.passthrough,
            ..StageArtifacts::default()
        })
    }

    async fn asr_diarize(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let vocals = required_artifacts(state, PipelineStage::StemSeparation)?
            .vocals
            .clone()
            .ok_or_else(|| missing_artifact("vocals stem"))?;
        let response = self
            .worker
            .asr_diarize(
                AsrDiarizeRequest {
                    asr_model_id: state.config.models.asr.clone(),
                    forced_aligner_model_id: state.config.models.forced_aligner.clone(),
                    diarization_model_id: state.config.models.diarization.clone(),
                    vocals_path: vocals,
                    work_dir: state.config.work_dir.join("reference-clips"),
                    source_language: state.config.source_language.clone(),
                },
                cancellation,
            )
            .await?;
        Ok(StageArtifacts {
            transcript: Some(response.transcript),
            ..StageArtifacts::default()
        })
    }

    async fn translate(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let transcript = required_transcript(state)?;
        let mut translated_segments = self
            .translator
            .translate_with_model(
                transcript,
                &state.config.target_language,
                &state.config.models.translation,
                cancellation.clone(),
            )
            .await?;
        if state.config.russian_stress && is_russian_language(state.config.target_language.as_str())
        {
            accentuate_translations(&self.worker, &mut translated_segments, cancellation.clone())
                .await;
        }
        for segment in &translated_segments {
            segment.validate()?;
        }
        Ok(StageArtifacts {
            translated_segments,
            ..StageArtifacts::default()
        })
    }

    async fn synthesize(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let transcript = required_transcript(state)?;
        let translated =
            &required_artifacts(state, PipelineStage::Translation)?.translated_segments;
        if translated.is_empty() {
            return Err(missing_artifact("translated segments"));
        }
        let output_dir = state.config.work_dir.join("tts");
        create_directory(&output_dir)?;
        let mut synthesized_segments = Vec::with_capacity(translated.len());
        for segment in translated {
            let reference_clip = select_reference_clip(transcript, &segment.speaker);
            let response = self
                .worker
                .synthesize_tts(
                    SynthesizeTtsRequest {
                        model_id: state.config.models.tts.clone(),
                        segment: segment.clone(),
                        reference_clip,
                        output_path: output_dir.join(format!("{}.flac", segment.source_segment_id)),
                        target_language: state.config.target_language.clone(),
                    },
                    cancellation.clone(),
                )
                .await?;
            synthesized_segments.push(response.segment);
        }
        Ok(StageArtifacts {
            synthesized_segments,
            ..StageArtifacts::default()
        })
    }

    async fn time_stretch(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        match state.config.time_stretch_mode {
            TimeStretchMode::PureRust => self.time_stretch_local(state, cancellation).await,
            TimeStretchMode::Worker => self.time_stretch_with_worker(state, cancellation).await,
        }
    }

    async fn time_stretch_with_worker(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let translated =
            &required_artifacts(state, PipelineStage::Translation)?.translated_segments;
        let synthesized =
            &required_artifacts(state, PipelineStage::VoiceClonedTts)?.synthesized_segments;
        let output_dir = state.config.work_dir.join("aligned");
        create_directory(&output_dir)?;
        let mut aligned_segments = Vec::with_capacity(translated.len());
        for translated in translated {
            let synthesized = synthesized
                .iter()
                .find(|segment| segment.source_segment_id == translated.source_segment_id)
                .ok_or_else(|| {
                    DubbingError::InvalidState(format!(
                        "segment {} has no synthesized audio",
                        translated.source_segment_id
                    ))
                })?;
            let response = self
                .worker
                .time_stretch_align(
                    TimeStretchAlignRequest {
                        model_id: state.config.models.tts.clone(),
                        translated: translated.clone(),
                        synthesized: synthesized.clone(),
                        output_path: output_dir
                            .join(format!("{}.flac", translated.source_segment_id)),
                        time_fit: state.config.time_fit,
                        media_duration_ms: Some(required_probe(state)?.duration_ms),
                    },
                    cancellation.clone(),
                )
                .await?;
            aligned_segments.push(response.segment);
        }
        aligned_segments.sort_by_key(|segment| (segment.start_ms, segment.end_ms));
        Ok(StageArtifacts {
            aligned_segments,
            ..StageArtifacts::default()
        })
    }

    async fn time_stretch_local(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let translated =
            &required_artifacts(state, PipelineStage::Translation)?.translated_segments;
        let synthesized =
            &required_artifacts(state, PipelineStage::VoiceClonedTts)?.synthesized_segments;
        let output_dir = state.config.work_dir.join("aligned");
        create_directory(&output_dir)?;
        let script: Vec<_> = translated
            .iter()
            .enumerate()
            .map(|(index, segment)| {
                let mut line = ScriptLine::new(
                    segment.start_ms as f64 / 1_000.0,
                    segment.end_ms as f64 / 1_000.0,
                    segment.source_text.clone(),
                );
                line.id = index + 1;
                line.translation = segment.translated_text.clone();
                line.speaker = Some(segment.speaker.to_string());
                line
            })
            .collect();
        let mut durations = BTreeMap::new();
        for (index, segment) in translated.iter().enumerate() {
            let audio = synthesized
                .iter()
                .find(|candidate| candidate.source_segment_id == segment.source_segment_id)
                .ok_or_else(|| {
                    DubbingError::InvalidState(format!(
                        "segment {} has no synthesized audio",
                        segment.source_segment_id
                    ))
                })?;
            durations.insert(index + 1, audio.natural_duration_ms as f64 / 1_000.0);
        }
        let media_duration_ms = required_probe(state)?.duration_ms;
        if media_duration_ms == 0 {
            return Err(DubbingError::invalid_input(
                "time alignment",
                "source media duration must be positive",
            ));
        }
        let total_sec = Some(media_duration_ms as f64 / 1_000.0);
        let plan = plan_timefit(&script, &durations, &state.config.time_fit, total_sec)?;
        let mut aligned_segments = Vec::with_capacity(translated.len());
        for (index, translated) in translated.iter().enumerate() {
            let synthesized = synthesized
                .iter()
                .find(|segment| segment.source_segment_id == translated.source_segment_id)
                .ok_or_else(|| missing_artifact("synthesized segment"))?;
            let placed = plan.get(index + 1).ok_or_else(|| {
                DubbingError::InvalidState(format!("line {} has no time-fit placement", index + 1))
            })?;
            let output = output_dir.join(format!("{}.flac", translated.source_segment_id));
            let placed_duration = placed.end_sec - placed.start_sec;
            let fitted_natural_duration = placed.natural_duration_sec / placed.stretch_rate;
            if (placed.stretch_rate - 1.0).abs() < 0.001
                && placed_duration + 0.001 >= fitted_natural_duration
            {
                tokio::fs::copy(&synthesized.audio_path, &output)
                    .await
                    .map_err(|error| {
                        DubbingError::io(
                            format!(
                                "copying {} to {}",
                                synthesized.audio_path.display(),
                                output.display()
                            ),
                            error,
                        )
                    })?;
            } else {
                let command = time_fit_audio_command(
                    self.ffmpeg.clone(),
                    &synthesized.audio_path,
                    &output,
                    placed.stretch_rate,
                    placed_duration,
                )?;
                run_command(command, cancellation.clone()).await?;
            }
            let start_ms = ((placed.start_sec * 1_000.0).round().max(0.0) as u64)
                .min(media_duration_ms.saturating_sub(1));
            let end_ms = ((placed.end_sec * 1_000.0)
                .round()
                .max(start_ms as f64 + 1.0) as u64)
                .min(media_duration_ms);
            let segment = AlignedSegment {
                source_segment_id: translated.source_segment_id,
                speaker: translated.speaker.clone(),
                target_start_ms: translated.start_ms,
                target_end_ms: translated.end_ms,
                start_ms,
                end_ms,
                audio_path: output,
                stretch_rate: placed.stretch_rate as f32,
                shift_ms: (placed.start_sec * 1_000.0 - translated.start_ms as f64).round() as i64,
                translated_text: translated.translated_text.clone(),
            };
            segment.validate()?;
            aligned_segments.push(segment);
        }
        aligned_segments.sort_by_key(|segment| (segment.start_ms, segment.end_ms));
        Ok(StageArtifacts {
            aligned_segments,
            ..StageArtifacts::default()
        })
    }

    async fn mix_audio(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let accompaniment = required_artifacts(state, PipelineStage::StemSeparation)?
            .accompaniment
            .clone();
        let aligned = &required_artifacts(state, PipelineStage::TimeStretchAlign)?.aligned_segments;
        let probe = required_probe(state)?;
        let dubbed_dialogue = state.config.work_dir.join("dubbed-dialogue.flac");
        let timeline = dialogue_timeline_command(
            self.ffmpeg.clone(),
            aligned,
            &dubbed_dialogue,
            probe.duration_ms,
        )?;
        run_command(timeline, cancellation.clone()).await?;
        let mixed_audio = state.config.work_dir.join("mixed-dub.flac");
        if let Some(accompaniment) = accompaniment {
            let mix = stem_mix_command(
                self.ffmpeg.clone(),
                &dubbed_dialogue,
                accompaniment,
                &mixed_audio,
                state.config.mix,
            )?;
            run_command(mix, cancellation).await?;
        } else {
            let source_audio = required_artifacts(state, PipelineStage::ExtractAudio)?
                .source_audio
                .clone()
                .ok_or_else(|| missing_artifact("extracted source audio"))?;
            let windows = aligned
                .iter()
                .map(|segment| {
                    crate::audio::DialogueMixWindow::new(
                        segment.start_ms as f64 / 1_000.0,
                        segment.end_ms as f64 / 1_000.0,
                    )
                })
                .collect::<Vec<_>>();
            let mix = mix_dialogue_windows_command(
                self.ffmpeg.clone(),
                source_audio,
                aligned,
                &windows,
                &mixed_audio,
                state.config.mix,
            )?;
            run_command(mix, cancellation).await?;
        }
        Ok(StageArtifacts {
            dubbed_dialogue: Some(dubbed_dialogue),
            mixed_audio: Some(mixed_audio),
            ..StageArtifacts::default()
        })
    }

    async fn mux(
        &self,
        state: &DubbingJobState,
        cancellation: CancellationToken,
    ) -> Result<StageArtifacts> {
        let probe = required_probe(state)?;
        let aligned = &required_artifacts(state, PipelineStage::TimeStretchAlign)?.aligned_segments;
        let mixed_audio = required_artifacts(state, PipelineStage::MixAudio)?
            .mixed_audio
            .clone()
            .ok_or_else(|| missing_artifact("mixed audio"))?;
        let subtitles = state.config.work_dir.join(format!(
            "dubbed.{}",
            state.config.subtitle_format.extension()
        ));
        let subtitle_text = match state.config.subtitle_format {
            SubtitleFormat::Srt => srt_from_aligned(aligned)?,
            SubtitleFormat::Ass => ass_from_aligned(aligned)?,
        };
        fs::write(&subtitles, subtitle_text)
            .map_err(|error| DubbingError::io(format!("writing {}", subtitles.display()), error))?;
        let command = mkv_mux_command(
            self.ffmpeg.clone(),
            &state.config.input_path,
            mixed_audio,
            &subtitles,
            &state.config.output_path,
            probe,
            &state.config.target_language,
            &state.config.dubbed_audio_title,
            state.config.subtitle_format,
        )?;
        run_command(command, cancellation).await?;
        let provenance = self.write_provenance(state, aligned).await?;
        Ok(StageArtifacts {
            subtitles: Some(subtitles),
            output: Some(state.config.output_path.clone()),
            provenance: Some(provenance),
            ..StageArtifacts::default()
        })
    }

    async fn write_provenance(
        &self,
        state: &DubbingJobState,
        aligned: &[AlignedSegment],
    ) -> Result<PathBuf> {
        let input = state.config.input_path.clone();
        let input_hash = tokio::task::spawn_blocking(move || sha256_file(&input)).await??;
        let prompt_material = serde_json::to_vec(aligned)?;
        let prompt_hash = hex::encode(Sha256::digest(&prompt_material));
        let mut parameters = BTreeMap::new();
        parameters.insert("models".into(), serde_json::to_value(&state.config.models)?);
        parameters.insert("mix".into(), serde_json::to_value(state.config.mix)?);
        parameters.insert(
            "time_fit".into(),
            serde_json::to_value(state.config.time_fit)?,
        );
        parameters.insert(
            "time_stretch_mode".into(),
            serde_json::to_value(state.config.time_stretch_mode)?,
        );
        parameters.insert(
            "source_language".into(),
            serde_json::to_value(&state.config.source_language)?,
        );
        parameters.insert(
            "target_language".into(),
            Value::String(state.config.target_language.to_string()),
        );
        parameters.insert(
            "audio_track".into(),
            serde_json::to_value(&state.config.audio_track)?,
        );
        parameters.insert(
            "subtitle_format".into(),
            serde_json::to_value(state.config.subtitle_format)?,
        );
        let mut source_hashes = BTreeMap::new();
        source_hashes.insert("input".into(), input_hash);
        let record = ProvenanceRecord::new(
            env!("CARGO_PKG_VERSION"),
            "dubbing",
            MediaKind::Video,
            &state.config.models.tts,
            "unavailable",
            prompt_hash,
            parameters,
            source_hashes,
            LicenseInfo {
                spdx: "NOASSERTION".into(),
                name: None,
                url: None,
            },
        );
        Ok(record.write_sidecar(&state.config.output_path)?)
    }
}

async fn accentuate_translations(
    worker: &DubbingWorkerBridge,
    segments: &mut [crate::segments::TranslatedSegment],
    cancellation: CancellationToken,
) {
    let dictionary = StressDictionary::russian_defaults();
    let mut use_neural_stress = true;
    for segment in segments {
        if use_neural_stress {
            match worker
                .accentuate(
                    AccentuateRequest {
                        model_id: DEFAULT_ACCENTOR_MODEL.into(),
                        text: segment.translated_text.clone(),
                    },
                    cancellation.clone(),
                )
                .await
            {
                Ok(response) => {
                    segment.translated_text =
                        preserve_user_stress(&segment.translated_text, &response.accentuated_text);
                    continue;
                }
                Err(error) => {
                    tracing::warn!(
                        "RUAccent is unavailable; using the Russian stress dictionary: {error}"
                    );
                    use_neural_stress = false;
                }
            }
        }
        segment.translated_text = from_plus(&normalize_explicit_stress(
            &dictionary.apply_stress(&segment.translated_text),
        ));
    }
}

fn emit(progress: Option<&ProgressCallback>, event: DubbingProgressEvent) {
    if let Some(progress) = progress {
        progress(event);
    }
}

fn required_artifacts(state: &DubbingJobState, stage: PipelineStage) -> Result<&StageArtifacts> {
    let record = state.record(stage).ok_or_else(|| {
        DubbingError::InvalidState(format!("stage {stage:?} has no state record"))
    })?;
    if record.status != StageStatus::Completed {
        return Err(DubbingError::InvalidState(format!(
            "stage {stage:?} has not completed"
        )));
    }
    Ok(&record.artifacts)
}

fn required_probe(state: &DubbingJobState) -> Result<&MediaProbeResult> {
    required_artifacts(state, PipelineStage::Probe)?
        .probe
        .as_ref()
        .ok_or_else(|| missing_artifact("media probe"))
}

fn required_transcript(state: &DubbingJobState) -> Result<&DiarizedTranscript> {
    required_artifacts(state, PipelineStage::AsrAndDiarization)?
        .transcript
        .as_ref()
        .ok_or_else(|| missing_artifact("diarized transcript"))
}

fn missing_artifact(name: &str) -> DubbingError {
    DubbingError::InvalidState(format!("the checkpoint is missing {name}"))
}

fn create_directory(path: &Path) -> Result<()> {
    fs::create_dir_all(path)
        .map_err(|error| DubbingError::io(format!("creating {}", path.display()), error))
}

fn select_reference_clip(
    transcript: &DiarizedTranscript,
    speaker: &SpeakerId,
) -> Option<ReferenceClip> {
    if let Some(clip) = transcript
        .speakers
        .iter()
        .find(|profile| profile.id == *speaker)
        .and_then(|profile| {
            profile
                .reference_clips
                .iter()
                .filter(|clip| clip.duration_ms > 0 && clip.quality_score.is_finite())
                .max_by(|left, right| left.quality_score.total_cmp(&right.quality_score))
        })
    {
        return Some(clip.clone());
    }
    ReferenceClipSelector::default()
        .select(speaker, &transcript.segments)
        .ok()?
        .into_iter()
        .next()
}

fn dialogue_timeline_command(
    program: impl Into<PathBuf>,
    segments: &[AlignedSegment],
    output: impl AsRef<Path>,
    source_duration_ms: u64,
) -> Result<CommandSpec> {
    if segments.is_empty() {
        return Err(DubbingError::invalid_input(
            "dialogue timeline",
            "at least one aligned segment is required",
        ));
    }
    for segment in segments {
        segment.validate()?;
    }
    let duration_ms = source_duration_ms;
    if duration_ms == 0 {
        return Err(DubbingError::invalid_input(
            "dialogue timeline",
            "the output duration must be positive",
        ));
    }
    let mut command = CommandSpec::new(program);
    command.argv.extend(["-nostdin".into(), "-y".into()]);
    for segment in segments {
        command.argv.push("-i".into());
        command.argv.push(segment.audio_path.as_os_str().into());
    }
    let mut filter = String::new();
    for (index, segment) in segments.iter().enumerate() {
        filter.push_str(&format!(
            "[{index}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,adelay={}:all=1[a{index}];",
            segment.start_ms
        ));
    }
    for index in 0..segments.len() {
        filter.push_str(&format!("[a{index}]"));
    }
    filter.push_str(&format!(
        "amix=inputs={}:duration=longest:normalize=0,atrim=duration={:.3},apad=whole_dur={:.3}[dialogue]",
        segments.len(),
        duration_ms as f64 / 1_000.0,
        duration_ms as f64 / 1_000.0
    ));
    command.argv.extend([
        "-filter_complex".into(),
        filter.into(),
        "-map".into(),
        "[dialogue]".into(),
        "-ar".into(),
        "48000".into(),
        "-ac".into(),
        "2".into(),
        "-c:a".into(),
        "flac".into(),
        output.as_ref().as_os_str().into(),
    ]);
    Ok(command)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)
        .map_err(|error| DubbingError::io(format!("opening {}", path.display()), error))?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(hex::encode(hash.finalize()))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use meais_chat_engine::CancellationToken;
    use meais_core::{gpu_lock::GpuLock, worker::WorkerSpec};
    use uuid::Uuid;

    use super::{
        dialogue_timeline_command, select_reference_clip, sha256_file, DubbingPipeline,
        DEFAULT_CHECKPOINT_FILE,
    };
    use crate::{
        config::{DubbingJobConfig, LanguageCode},
        segments::{AlignedSegment, DiarizedTranscript, ReferenceClip, SpeakerId, SpeakerProfile},
        state::{DubbingJobState, PipelineStage},
        translate::DubbingTranslator,
        worker::DubbingWorkerBridge,
        DubbingError,
    };

    #[cfg(unix)]
    use crate::state::{StageArtifacts, PIPELINE_STAGES};

    fn aligned(id: Uuid, start_ms: u64, end_ms: u64) -> AlignedSegment {
        AlignedSegment {
            source_segment_id: id,
            speaker: SpeakerId::new("speaker-a").expect("speaker"),
            target_start_ms: start_ms,
            target_end_ms: end_ms,
            start_ms,
            end_ms,
            audio_path: PathBuf::from(format!("{id}.flac")),
            stretch_rate: 1.0,
            shift_ms: 0,
            translated_text: "Translated dialogue".into(),
        }
    }

    #[test]
    fn dialogue_timeline_places_segments_and_pads_to_source_duration() {
        let segments = vec![
            aligned(Uuid::new_v4(), 1_000, 2_000),
            aligned(Uuid::new_v4(), 4_000, 5_500),
        ];
        let command = dialogue_timeline_command("ffmpeg", &segments, "dialogue.flac", 8_000)
            .expect("timeline command");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|value| value.to_string_lossy())
            .collect();
        let filter = args
            .windows(2)
            .find(|pair| pair[0] == "-filter_complex")
            .expect("filter")[1]
            .as_ref();
        assert!(filter.contains("adelay=1000:all=1"));
        assert!(filter.contains("adelay=4000:all=1"));
        assert!(filter.contains("amix=inputs=2"));
        assert!(filter.contains("apad=whole_dur=8.000"));
        assert!(filter.contains("atrim=duration=8.000"));
        assert_eq!(args.last().map(AsRef::as_ref), Some("dialogue.flac"));
        assert!(args.windows(2).any(|pair| pair == ["-c:a", "flac"]));
    }

    #[test]
    fn synthesis_reference_selection_is_speaker_specific() {
        let speaker_a = SpeakerId::new("speaker-a").expect("speaker");
        let speaker_b = SpeakerId::new("speaker-b").expect("speaker");
        let id_a = Uuid::new_v4();
        let id_b = Uuid::new_v4();
        let mut profile_a = SpeakerProfile::new(speaker_a.clone());
        profile_a.reference_clips.push(ReferenceClip {
            path: "actor-a.flac".into(),
            source_segment_id: id_a,
            duration_ms: 4_000,
            quality_score: 0.9,
        });
        let mut profile_b = SpeakerProfile::new(speaker_b.clone());
        profile_b.reference_clips.push(ReferenceClip {
            path: "actor-b.flac".into(),
            source_segment_id: id_b,
            duration_ms: 4_000,
            quality_score: 0.9,
        });
        let transcript = DiarizedTranscript {
            source_language: None,
            speakers: vec![profile_a, profile_b],
            segments: Vec::new(),
        };
        assert_eq!(
            select_reference_clip(&transcript, &speaker_a).unwrap().path,
            PathBuf::from("actor-a.flac")
        );
        assert_eq!(
            select_reference_clip(&transcript, &speaker_b).unwrap().path,
            PathBuf::from("actor-b.flac")
        );
    }

    #[test]
    fn source_hash_is_sha256() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("source.bin");
        std::fs::write(&path, b"source").expect("source file");
        assert_eq!(
            sha256_file(&path).expect("hash"),
            "41cf6794ba4200b839c53531555f0f3998df4cbb01a4d5cb0b94e3ca5e23947d"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn fallback_mix_uses_original_bed_and_loudness_normalization() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().expect("temporary directory");
        let work = directory.path().join("work");
        fs::create_dir_all(&work).expect("work directory");
        let config = DubbingJobConfig::new(
            directory.path().join("input.mkv"),
            directory.path().join("output.mkv"),
            work.clone(),
            LanguageCode::new("ru").expect("language"),
        );
        let mut state = DubbingJobState::new(config).expect("checkpoint");
        for stage in PIPELINE_STAGES.iter().copied() {
            state.begin_stage(stage).expect("start stage");
            state
                .complete_stage(stage, StageArtifacts::default())
                .expect("complete stage");
            if stage == PipelineStage::TimeStretchAlign {
                break;
            }
        }
        let probe = crate::media::parse_ffprobe_json(
            r#"{"format":{"duration":"8.0"},"streams":[{"index":0,"codec_type":"video","codec_name":"h264"},{"index":1,"codec_type":"audio","codec_name":"aac","channels":2}]}"#,
        )
        .expect("probe");
        state
            .stages
            .iter_mut()
            .find(|record| record.stage == PipelineStage::Probe)
            .expect("probe stage")
            .artifacts
            .probe = Some(probe);
        let source_audio = work.join("source-audio.flac");
        fs::write(&source_audio, "source").expect("source audio");
        state
            .stages
            .iter_mut()
            .find(|record| record.stage == PipelineStage::ExtractAudio)
            .expect("extract stage")
            .artifacts
            .source_audio = Some(source_audio.clone());
        let mut segment = aligned(Uuid::new_v4(), 1_000, 2_000);
        segment.audio_path = work.join("line.flac");
        fs::write(&segment.audio_path, "line").expect("dialogue audio");
        state
            .stages
            .iter_mut()
            .find(|record| record.stage == PipelineStage::TimeStretchAlign)
            .expect("alignment stage")
            .artifacts
            .aligned_segments = vec![segment];
        let ffmpeg = work.join("fake-ffmpeg");
        let arguments = work.join("ffmpeg-arguments.txt");
        fs::write(
            &ffmpeg,
            format!(
                "#!/bin/sh\nprintf '%s\\n' '---' \"$@\" >> '{}'\nfor argument in \"$@\"; do last=\"$argument\"; done\n: > \"$last\"\n",
                arguments.display()
            ),
        )
        .expect("fake ffmpeg");
        let mut permissions = fs::metadata(&ffmpeg).expect("metadata").permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&ffmpeg, permissions).expect("permissions");
        let pipeline = DubbingPipeline::new(
            DubbingTranslator::local("http://127.0.0.1:1"),
            DubbingWorkerBridge::new(
                WorkerSpec::new("worker-that-must-not-start"),
                GpuLock::new(directory.path().join("gpu.lock")),
            ),
        )
        .with_media_programs("ffprobe-must-not-run", ffmpeg);
        pipeline
            .mix_audio(&state, CancellationToken::new())
            .await
            .expect("fallback mix");
        let executed = fs::read_to_string(arguments).expect("arguments");
        assert_eq!(executed.lines().filter(|line| *line == "---").count(), 2);
        assert!(executed.contains(source_audio.to_string_lossy().as_ref()));
        assert!(executed.contains("loudnorm=I=-16:TP=-1.5:LRA=11"));
        assert!(executed.contains("volume="));
        assert!(executed.contains("adelay=1000:all=1"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn successful_mux_copies_video_then_cleans_temporary_audio() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().expect("temporary directory");
        let work = directory.path().join("work");
        fs::create_dir_all(&work).expect("work directory");
        let config = DubbingJobConfig::new(
            directory.path().join("input.wav"),
            directory.path().join("output.mkv"),
            work.clone(),
            LanguageCode::new("ru").expect("language"),
        );
        fs::write(&config.input_path, "original user input").expect("input");
        let mut state = DubbingJobState::new(config.clone()).expect("checkpoint");
        for stage in PIPELINE_STAGES
            .iter()
            .copied()
            .filter(|stage| *stage != PipelineStage::MuxMkv)
        {
            state.begin_stage(stage).expect("start prior stage");
            state
                .complete_stage(stage, StageArtifacts::default())
                .expect("complete prior stage");
        }
        let temporary = work.join("dialogue.flac");
        fs::write(&temporary, "temporary audio").expect("temporary audio");
        fs::write(work.join("mixed.flac"), "mixed audio").expect("mixed audio");
        let subtitle = work.join("watch/part-001.ass");
        fs::create_dir_all(subtitle.parent().expect("subtitle directory"))
            .expect("subtitle directory");
        fs::write(&subtitle, "[Script Info]").expect("subtitle");
        let probe = crate::media::parse_ffprobe_json(
            r#"{"format":{"duration":"2.0"},"streams":[{"index":0,"codec_type":"video","codec_name":"h264"},{"index":1,"codec_type":"audio","codec_name":"aac","channels":2}]}"#,
        )
        .expect("test media metadata");
        let artifacts = state
            .stages
            .iter_mut()
            .find(|record| record.stage == PipelineStage::Probe)
            .map(|record| &mut record.artifacts)
            .expect("probe artifacts");
        artifacts.probe = Some(probe);
        let artifacts = state
            .stages
            .iter_mut()
            .find(|record| record.stage == PipelineStage::MixAudio)
            .map(|record| &mut record.artifacts)
            .expect("mix artifacts");
        artifacts.dubbed_dialogue = Some(temporary.clone());
        artifacts.mixed_audio = Some(work.join("mixed.flac"));
        artifacts.subtitles = Some(subtitle.clone());
        state
            .stages
            .iter_mut()
            .find(|record| record.stage == PipelineStage::TimeStretchAlign)
            .expect("alignment artifacts")
            .artifacts
            .aligned_segments = vec![aligned(Uuid::new_v4(), 1_000, 2_000)];
        state
            .save(DubbingPipeline::checkpoint_path(&config))
            .expect("resumable checkpoint");
        let pipeline = DubbingPipeline::new(
            DubbingTranslator::local("http://127.0.0.1:1"),
            DubbingWorkerBridge::new(
                WorkerSpec::new("worker-that-must-not-start"),
                GpuLock::new(directory.path().join("gpu.lock")),
            ),
        )
        .with_media_programs("ffprobe-must-not-run", work.join("fake-ffmpeg"));
        let ffmpeg = work.join("fake-ffmpeg");
        let arguments = work.join("ffmpeg-arguments.txt");
        fs::write(
            &ffmpeg,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nfor argument in \"$@\"; do last=\"$argument\"; done\n: > \"$last\"\n",
                arguments.display()
            ),
        )
        .expect("test exporter");
        let mut permissions = fs::metadata(&ffmpeg)
            .expect("exporter metadata")
            .permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&ffmpeg, permissions).expect("exporter permission");
        let checkpoint = DubbingPipeline::checkpoint_path(&config);
        pipeline
            .resume(&checkpoint, CancellationToken::new())
            .await
            .expect("successful final export and cleanup");
        let state = DubbingJobState::load(checkpoint).expect("final checkpoint");
        assert_eq!(state.current_stage, PipelineStage::Completed);
        assert!(!temporary.exists());
        assert!(config.output_path.exists());
        assert!(config.input_path.exists());
        assert!(subtitle.exists());
        let executed = fs::read_to_string(arguments).expect("exporter arguments");
        assert!(executed
            .lines()
            .collect::<Vec<_>>()
            .windows(2)
            .any(|argument| argument == ["-c:v", "copy"]));
    }

    #[tokio::test]
    async fn pre_cancelled_run_writes_a_resumable_checkpoint() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let config = DubbingJobConfig::new(
            directory.path().join("source.mkv"),
            directory.path().join("output.mkv"),
            directory.path().join("work"),
            LanguageCode::new("ru").expect("language"),
        );
        let worker = DubbingWorkerBridge::new(
            WorkerSpec::new("worker-that-must-not-start"),
            GpuLock::new(directory.path().join("gpu.lock")),
        );
        let pipeline = DubbingPipeline::new(DubbingTranslator::local("http://127.0.0.1:1"), worker);
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let result = pipeline.run(config, cancellation).await;
        assert!(matches!(result, Err(DubbingError::Cancelled)));
        let checkpoint = directory.path().join("work").join(DEFAULT_CHECKPOINT_FILE);
        let state = DubbingJobState::load(checkpoint).expect("checkpoint");
        assert_eq!(state.current_stage, PipelineStage::Cancelled);
        assert_eq!(state.next_pending_stage(), Some(PipelineStage::Probe));
    }
}
