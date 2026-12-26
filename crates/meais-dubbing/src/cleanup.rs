use std::{collections::BTreeSet, fs, path::Path};

use crate::{
    state::{DubbingJobState, PipelineStage},
    DubbingError, Result,
};

/// Remove only intermediate audio recorded in a successfully completed checkpoint.
///
/// Inputs, delivered media and arbitrary files in the work directory are not cleanup
/// candidates. Existing WAV checkpoints are supported, as are new FLAC checkpoints.
pub fn cleanup_intermediate_audio(state: &DubbingJobState) -> Result<usize> {
    if state.current_stage != PipelineStage::Completed {
        return Err(DubbingError::InvalidState(
            "intermediate audio cannot be cleaned before export completes".into(),
        ));
    }
    cleanup_intermediate_audio_after_job(state)
}

/// Terminal GUI jobs also clean generated stems and chunks on cancellation or failure.
/// The candidate list is still exclusively derived from this job's checkpoint.
pub fn cleanup_intermediate_audio_after_job(state: &DubbingJobState) -> Result<usize> {
    let config = &state.config;
    let work_dir = fs::canonicalize(&config.work_dir).map_err(|error| {
        DubbingError::io(format!("resolving {}", config.work_dir.display()), error)
    })?;
    let preserved = [
        Some(config.input_path.as_path()),
        Some(config.output_path.as_path()),
        state
            .record(PipelineStage::MuxMkv)
            .and_then(|record| record.artifacts.output.as_deref()),
        state
            .record(PipelineStage::MuxMkv)
            .and_then(|record| record.artifacts.subtitles.as_deref()),
        state
            .record(PipelineStage::MuxMkv)
            .and_then(|record| record.artifacts.provenance.as_deref()),
    ];
    let mut candidates = Vec::new();
    for record in &state.stages {
        candidates.extend(
            [
                record.artifacts.source_audio.as_ref(),
                record.artifacts.vocals.as_ref(),
                record.artifacts.accompaniment.as_ref(),
                record.artifacts.dubbed_dialogue.as_ref(),
                record.artifacts.mixed_audio.as_ref(),
            ]
            .into_iter()
            .flatten()
            .cloned(),
        );
        candidates.extend(
            record
                .artifacts
                .transcript
                .iter()
                .flat_map(|transcript| &transcript.speakers)
                .flat_map(|speaker| &speaker.reference_clips)
                .map(|clip| clip.path.clone()),
        );
        candidates.extend(
            record
                .artifacts
                .transcript
                .iter()
                .flat_map(|transcript| &transcript.segments)
                .filter_map(|segment| segment.reference_audio.clone()),
        );
        candidates.extend(
            record
                .artifacts
                .synthesized_segments
                .iter()
                .map(|segment| segment.audio_path.clone()),
        );
        candidates.extend(
            record
                .artifacts
                .aligned_segments
                .iter()
                .map(|segment| segment.audio_path.clone()),
        );
    }
    let candidates = candidates.into_iter().collect::<BTreeSet<_>>();
    let mut removed = 0;
    for path in candidates {
        if !is_intermediate_audio(&path) || preserved.contains(&Some(path.as_path())) {
            continue;
        }
        let path = if path.is_absolute() {
            path
        } else {
            config.work_dir.join(path)
        };
        let Some(parent) = path.parent() else {
            continue;
        };
        // Resolve the parent, not the file, so paths containing `..` cannot escape the
        // work directory. Never unlink a symlink, even when its target is elsewhere.
        let Ok(parent) = fs::canonicalize(parent) else {
            continue;
        };
        if !parent.starts_with(&work_dir) {
            continue;
        }
        let path = parent.join(path.file_name().expect("a file parent implies a file name"));
        if preserved
            .iter()
            .flatten()
            .any(|protected| fs::canonicalize(protected).is_ok_and(|protected| protected == path))
        {
            continue;
        }
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
            continue;
        }
        fs::remove_file(&path)
            .map_err(|error| DubbingError::io(format!("removing {}", path.display()), error))?;
        removed += 1;
    }
    Ok(removed)
}

fn is_intermediate_audio(path: &Path) -> bool {
    path.extension().is_some_and(|extension| {
        extension.eq_ignore_ascii_case("wav")
            || extension.eq_ignore_ascii_case("flac")
            || extension.eq_ignore_ascii_case("pcm")
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use uuid::Uuid;

    use super::cleanup_intermediate_audio;
    use crate::{
        config::{DubbingJobConfig, LanguageCode},
        segments::{SpeakerId, SynthesizedSegment},
        state::{DubbingJobState, PipelineStage, StageArtifacts, StageStatus},
    };

    #[test]
    fn successful_export_cleans_flac_and_legacy_wav_but_preserves_user_files() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let work = directory.path().join("work");
        std::fs::create_dir_all(work.join("tts")).expect("TTS directory");
        let input = directory.path().join("source.flac");
        let output = directory.path().join("dubbed.mkv");
        let config = DubbingJobConfig::new(
            &input,
            &output,
            &work,
            LanguageCode::new("ru").expect("language"),
        );
        config.validate().expect("valid config");
        let mut state = DubbingJobState::new(config).expect("new state");
        let source = work.join("source-audio.flac");
        let vocals = work.join("vocals.flac");
        let legacy = work.join("legacy.wav");
        let clip = work.join("tts").join(format!("{}.flac", Uuid::new_v4()));
        let unrelated = work.join("notes.wav");
        let subtitle = work.join("dubbed.srt");
        let provenance = directory.path().join("dubbed.mkv.media.json");
        for path in [
            &input,
            &output,
            &source,
            &vocals,
            &legacy,
            &clip,
            &unrelated,
            &subtitle,
            &provenance,
        ] {
            std::fs::write(path, b"test").expect("test file");
        }
        for (stage, artifacts) in [
            (PipelineStage::Probe, StageArtifacts::default()),
            (
                PipelineStage::ExtractAudio,
                StageArtifacts {
                    source_audio: Some(source.clone()),
                    ..StageArtifacts::default()
                },
            ),
            (
                PipelineStage::StemSeparation,
                StageArtifacts {
                    vocals: Some(vocals.clone()),
                    accompaniment: Some(legacy.clone()),
                    ..StageArtifacts::default()
                },
            ),
            (
                PipelineStage::VoiceClonedTts,
                StageArtifacts {
                    synthesized_segments: vec![SynthesizedSegment {
                        source_segment_id: Uuid::new_v4(),
                        speaker: SpeakerId::new("speaker").expect("speaker"),
                        audio_path: clip.clone(),
                        natural_duration_ms: 1_000,
                        sample_rate: 48_000,
                        channels: 1,
                    }],
                    ..StageArtifacts::default()
                },
            ),
            (
                PipelineStage::MuxMkv,
                StageArtifacts {
                    output: Some(output.clone()),
                    subtitles: Some(subtitle.clone()),
                    provenance: Some(provenance.clone()),
                    ..StageArtifacts::default()
                },
            ),
        ] {
            state
                .stages
                .iter_mut()
                .find(|record| record.stage == stage)
                .expect("known stage")
                .artifacts = artifacts;
        }
        // Focus this unit test on cleanup; the pipeline test covers the mux transition itself.
        for record in &mut state.stages {
            record.status = StageStatus::Completed;
            record.fraction = 1.0;
        }
        state.current_stage = PipelineStage::Completed;
        assert_eq!(cleanup_intermediate_audio(&state).expect("cleanup"), 4);
        for path in [&source, &vocals, &legacy, &clip] {
            assert!(!path.exists(), "{} should be removed", path.display());
        }
        for path in [&input, &output, &unrelated, &subtitle, &provenance] {
            assert!(path.exists(), "{} must be preserved", path.display());
        }
        // Cleanup is idempotent after the state is persisted by the pipeline.
        assert_eq!(
            cleanup_intermediate_audio(&state).expect("second cleanup"),
            0
        );
    }

    #[test]
    fn unfinished_export_and_outside_audio_are_not_removed() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let work = directory.path().join("work");
        std::fs::create_dir_all(&work).expect("work directory");
        let outside = directory.path().join("input.wav");
        std::fs::write(&outside, b"user audio").expect("input audio");
        let config = DubbingJobConfig::new(
            directory.path().join("source.mkv"),
            directory.path().join("output.mkv"),
            &work,
            LanguageCode::new("ru").expect("language"),
        );
        let mut state = DubbingJobState::new(config).expect("new state");
        assert!(cleanup_intermediate_audio(&state).is_err());
        for record in &mut state.stages {
            record.status = StageStatus::Completed;
            if record.stage == PipelineStage::ExtractAudio {
                record.artifacts.source_audio = Some(outside.clone());
            }
            if record.stage == PipelineStage::StemSeparation {
                record.artifacts.vocals = Some(work.join("..").join("input.wav"));
            }
        }
        state.current_stage = PipelineStage::Completed;
        assert_eq!(cleanup_intermediate_audio(&state).expect("cleanup"), 0);
        assert!(outside.exists());
    }

    #[test]
    fn cancelled_job_cleans_recorded_pcm_and_preserves_user_audio() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let work = directory.path().join("work");
        std::fs::create_dir_all(work.join("separation")).expect("separation directory");
        let input = directory.path().join("source.pcm");
        std::fs::write(&input, b"source").expect("input");
        let stem = work.join("separation/vocals.pcm");
        std::fs::write(&stem, b"stem").expect("stem");
        let output = directory.path().join("dubbed.mkv");
        let config = DubbingJobConfig::new(
            &input,
            &output,
            &work,
            LanguageCode::new("ru").expect("language"),
        );
        let mut state = DubbingJobState::new(config).expect("new state");
        let record = state
            .stages
            .iter_mut()
            .find(|record| record.stage == PipelineStage::StemSeparation)
            .expect("separation record");
        record.artifacts.vocals = Some(PathBuf::from("separation/vocals.pcm"));
        record.status = StageStatus::Failed;
        assert_eq!(
            crate::cleanup::cleanup_intermediate_audio_after_job(&state).expect("terminal cleanup"),
            1
        );
        assert!(!stem.exists());
        assert!(input.exists());
    }
}
