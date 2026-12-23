use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    config::DubbingJobConfig,
    media::MediaProbeResult,
    segments::{AlignedSegment, DiarizedTranscript, SynthesizedSegment, TranslatedSegment},
    DubbingError, Result,
};

pub const DUBBING_STATE_SCHEMA: &str = "meais-dubbing-state/1";
pub const PIPELINE_STAGES: [PipelineStage; 9] = [
    PipelineStage::Probe,
    PipelineStage::ExtractAudio,
    PipelineStage::StemSeparation,
    PipelineStage::AsrAndDiarization,
    PipelineStage::Translation,
    PipelineStage::VoiceClonedTts,
    PipelineStage::TimeStretchAlign,
    PipelineStage::MixAudio,
    PipelineStage::MuxMkv,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStage {
    Probe,
    ExtractAudio,
    StemSeparation,
    AsrAndDiarization,
    Translation,
    VoiceClonedTts,
    TimeStretchAlign,
    MixAudio,
    MuxMkv,
    Completed,
    Failed,
    Cancelled,
}

impl PipelineStage {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    pub fn index(self) -> Option<usize> {
        PIPELINE_STAGES.iter().position(|stage| *stage == self)
    }

    pub fn next(self) -> Option<Self> {
        self.index()
            .and_then(|index| PIPELINE_STAGES.get(index + 1).copied())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl StageStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StageArtifacts {
    pub probe: Option<MediaProbeResult>,
    pub source_audio: Option<PathBuf>,
    pub vocals: Option<PathBuf>,
    pub accompaniment: Option<PathBuf>,
    pub audio_passthrough: bool,
    pub transcript: Option<DiarizedTranscript>,
    pub translated_segments: Vec<TranslatedSegment>,
    pub synthesized_segments: Vec<SynthesizedSegment>,
    pub aligned_segments: Vec<AlignedSegment>,
    pub dubbed_dialogue: Option<PathBuf>,
    pub mixed_audio: Option<PathBuf>,
    pub subtitles: Option<PathBuf>,
    pub output: Option<PathBuf>,
    pub provenance: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageRecord {
    pub stage: PipelineStage,
    pub status: StageStatus,
    pub fraction: f32,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
    pub message: Option<String>,
    pub error: Option<String>,
    #[serde(default)]
    pub artifacts: StageArtifacts,
}

impl StageRecord {
    fn new(stage: PipelineStage) -> Self {
        Self {
            stage,
            status: StageStatus::Pending,
            fraction: 0.0,
            started_at: None,
            finished_at: None,
            message: None,
            error: None,
            artifacts: StageArtifacts::default(),
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.fraction.is_finite() || !(0.0..=1.0).contains(&self.fraction) {
            return Err(DubbingError::InvalidState(format!(
                "stage {:?} has an invalid progress fraction",
                self.stage
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubbingProgressEvent {
    pub job_id: Uuid,
    pub stage: PipelineStage,
    pub status: StageStatus,
    pub fraction: f32,
    pub percentage: f32,
    pub message: Option<String>,
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubbingJobState {
    pub schema: String,
    pub job_id: Uuid,
    pub config: DubbingJobConfig,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub current_stage: PipelineStage,
    pub stages: Vec<StageRecord>,
}

impl DubbingJobState {
    pub fn new(config: DubbingJobConfig) -> Result<Self> {
        config.validate()?;
        let now = Utc::now();
        Ok(Self {
            schema: DUBBING_STATE_SCHEMA.into(),
            job_id: Uuid::new_v4(),
            config,
            created_at: now,
            updated_at: now,
            current_stage: PipelineStage::Probe,
            stages: PIPELINE_STAGES
                .iter()
                .copied()
                .map(StageRecord::new)
                .collect(),
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
        let state: Self = serde_json::from_slice(&bytes)?;
        state.validate()?;
        Ok(state)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| {
                DubbingError::io(format!("creating {}", parent.display()), error)
            })?;
        }

        let mut temporary_name = OsString::from(path.as_os_str());
        temporary_name.push(format!(".{}.tmp", Uuid::new_v4()));
        let temporary_path = PathBuf::from(temporary_name);
        let result: Result<()> = (|| {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temporary_path)
                .map_err(|error| {
                    DubbingError::io(format!("creating {}", temporary_path.display()), error)
                })?;
            serde_json::to_writer_pretty(&mut file, self)?;
            file.write_all(b"\n").map_err(|error| {
                DubbingError::io(format!("writing {}", temporary_path.display()), error)
            })?;
            file.sync_all().map_err(|error| {
                DubbingError::io(format!("syncing {}", temporary_path.display()), error)
            })?;
            fs::rename(&temporary_path, path).map_err(|error| {
                DubbingError::io(
                    format!(
                        "replacing {} with {}",
                        path.display(),
                        temporary_path.display()
                    ),
                    error,
                )
            })?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary_path);
        }
        result
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema != DUBBING_STATE_SCHEMA {
            return Err(DubbingError::InvalidState(format!(
                "unsupported checkpoint schema `{}`",
                self.schema
            )));
        }
        self.config.validate()?;
        if self.stages.len() != PIPELINE_STAGES.len()
            || self
                .stages
                .iter()
                .zip(PIPELINE_STAGES)
                .any(|(record, stage)| record.stage != stage)
        {
            return Err(DubbingError::InvalidState(
                "checkpoint stage records are missing or out of order".into(),
            ));
        }
        for record in &self.stages {
            record.validate()?;
        }
        let completed = self
            .stages
            .iter()
            .filter(|record| record.status == StageStatus::Completed)
            .count();
        if (self.current_stage == PipelineStage::Completed) != (completed == PIPELINE_STAGES.len())
        {
            return Err(DubbingError::InvalidState(
                "the completed state must have exactly nine completed stages".into(),
            ));
        }
        if self.current_stage == PipelineStage::Failed
            && !self
                .stages
                .iter()
                .any(|record| record.status == StageStatus::Failed)
        {
            return Err(DubbingError::InvalidState(
                "the failed state has no failed stage record".into(),
            ));
        }
        if self.current_stage == PipelineStage::Cancelled
            && !self
                .stages
                .iter()
                .any(|record| record.status == StageStatus::Cancelled)
        {
            return Err(DubbingError::InvalidState(
                "the cancelled state has no cancelled stage record".into(),
            ));
        }
        Ok(())
    }

    pub fn record(&self, stage: PipelineStage) -> Option<&StageRecord> {
        self.stages.iter().find(|record| record.stage == stage)
    }

    pub fn artifacts(&self, stage: PipelineStage) -> Option<&StageArtifacts> {
        self.record(stage).map(|record| &record.artifacts)
    }

    pub fn next_pending_stage(&self) -> Option<PipelineStage> {
        self.stages
            .iter()
            .find(|record| record.status != StageStatus::Completed)
            .map(|record| record.stage)
    }

    pub fn begin_stage(&mut self, stage: PipelineStage) -> Result<()> {
        if self.current_stage == PipelineStage::Completed {
            return Err(DubbingError::InvalidState(
                "a completed job cannot start another stage".into(),
            ));
        }
        if self.next_pending_stage() != Some(stage) {
            return Err(DubbingError::InvalidState(format!(
                "stage {stage:?} is not the next resumable stage"
            )));
        }
        let now = Utc::now();
        let record = self.record_mut(stage)?;
        record.status = StageStatus::Running;
        record.fraction = 0.0;
        record.started_at = Some(now);
        record.finished_at = None;
        record.message = None;
        record.error = None;
        self.current_stage = stage;
        self.updated_at = now;
        Ok(())
    }

    pub fn update_progress(
        &mut self,
        stage: PipelineStage,
        fraction: f32,
        message: Option<String>,
    ) -> Result<()> {
        if self.current_stage != stage || !fraction.is_finite() || !(0.0..=1.0).contains(&fraction)
        {
            return Err(DubbingError::InvalidState(format!(
                "cannot update progress for stage {stage:?}"
            )));
        }
        let record = self.record_mut(stage)?;
        if record.status != StageStatus::Running {
            return Err(DubbingError::InvalidState(format!(
                "stage {stage:?} is not running"
            )));
        }
        record.fraction = fraction;
        record.message = message;
        self.updated_at = Utc::now();
        Ok(())
    }

    pub fn complete_stage(
        &mut self,
        stage: PipelineStage,
        artifacts: StageArtifacts,
    ) -> Result<()> {
        if self.current_stage != stage {
            return Err(DubbingError::InvalidState(format!(
                "stage {stage:?} is not the current stage"
            )));
        }
        let now = Utc::now();
        let record = self.record_mut(stage)?;
        if record.status != StageStatus::Running {
            return Err(DubbingError::InvalidState(format!(
                "stage {stage:?} is not running"
            )));
        }
        record.status = StageStatus::Completed;
        record.fraction = 1.0;
        record.finished_at = Some(now);
        record.message = None;
        record.error = None;
        record.artifacts = artifacts;
        self.current_stage = stage.next().unwrap_or(PipelineStage::Completed);
        self.updated_at = now;
        Ok(())
    }

    pub fn fail(&mut self, error: impl Into<String>) -> Result<()> {
        let stage = self.active_or_pending_stage()?;
        let message = error.into();
        let now = Utc::now();
        let record = self.record_mut(stage)?;
        record.status = StageStatus::Failed;
        record.finished_at = Some(now);
        record.error = Some(message.clone());
        record.message = Some(message);
        self.current_stage = PipelineStage::Failed;
        self.updated_at = now;
        Ok(())
    }

    pub fn cancel(&mut self) -> Result<()> {
        let stage = self.active_or_pending_stage()?;
        let now = Utc::now();
        let record = self.record_mut(stage)?;
        record.status = StageStatus::Cancelled;
        record.finished_at = Some(now);
        record.message = Some("Cancelled".into());
        self.current_stage = PipelineStage::Cancelled;
        self.updated_at = now;
        Ok(())
    }

    pub fn progress_fraction(&self) -> f32 {
        if self.current_stage == PipelineStage::Completed {
            return 1.0;
        }
        let completed = self
            .stages
            .iter()
            .filter(|record| record.status == StageStatus::Completed)
            .count() as f32;
        let running = self
            .stages
            .iter()
            .find(|record| record.status == StageStatus::Running)
            .map(|record| record.fraction)
            .unwrap_or(0.0);
        ((completed + running) / PIPELINE_STAGES.len() as f32).clamp(0.0, 1.0)
    }

    pub fn progress_percentage(&self) -> f32 {
        self.progress_fraction() * 100.0
    }

    pub fn progress_event(&self) -> DubbingProgressEvent {
        let (stage, status, message) = match self.current_stage {
            PipelineStage::Completed => (PipelineStage::Completed, StageStatus::Completed, None),
            PipelineStage::Failed => {
                let record = self
                    .stages
                    .iter()
                    .find(|record| record.status == StageStatus::Failed);
                (
                    record
                        .map(|record| record.stage)
                        .unwrap_or(PipelineStage::Failed),
                    StageStatus::Failed,
                    record.and_then(|record| record.message.clone()),
                )
            }
            PipelineStage::Cancelled => {
                let record = self
                    .stages
                    .iter()
                    .find(|record| record.status == StageStatus::Cancelled);
                (
                    record
                        .map(|record| record.stage)
                        .unwrap_or(PipelineStage::Cancelled),
                    StageStatus::Cancelled,
                    record.and_then(|record| record.message.clone()),
                )
            }
            stage => {
                let record = self.record(stage);
                (
                    stage,
                    record
                        .map(|record| record.status)
                        .unwrap_or(StageStatus::Pending),
                    record.and_then(|record| record.message.clone()),
                )
            }
        };
        DubbingProgressEvent {
            job_id: self.job_id,
            stage,
            status,
            fraction: self.progress_fraction(),
            percentage: self.progress_percentage(),
            message,
            timestamp: Utc::now(),
        }
    }

    fn record_mut(&mut self, stage: PipelineStage) -> Result<&mut StageRecord> {
        self.stages
            .iter_mut()
            .find(|record| record.stage == stage)
            .ok_or_else(|| {
                DubbingError::InvalidState(format!("stage {stage:?} has no checkpoint record"))
            })
    }

    fn active_or_pending_stage(&self) -> Result<PipelineStage> {
        self.current_stage
            .index()
            .map(|_| self.current_stage)
            .or_else(|| self.next_pending_stage())
            .ok_or_else(|| {
                DubbingError::InvalidState("a terminal job has no stage to update".into())
            })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        DubbingJobState, PipelineStage, StageArtifacts, StageStatus, DUBBING_STATE_SCHEMA,
    };
    use crate::config::{DubbingJobConfig, LanguageCode};

    fn state() -> DubbingJobState {
        DubbingJobState::new(DubbingJobConfig::new(
            "source.mkv",
            "dubbed.mkv",
            "work",
            LanguageCode::new("ru").expect("language"),
        ))
        .expect("state")
    }

    #[test]
    fn stage_order_and_terminal_states_are_stable() {
        assert_eq!(
            PipelineStage::Probe.next(),
            Some(PipelineStage::ExtractAudio)
        );
        assert_eq!(PipelineStage::MuxMkv.next(), None);
        assert!(PipelineStage::Failed.is_terminal());
        assert!(!PipelineStage::Translation.is_terminal());
    }

    #[test]
    fn completed_stages_are_skipped_when_resuming() {
        let mut state = state();
        for stage in [PipelineStage::Probe, PipelineStage::ExtractAudio] {
            state.begin_stage(stage).expect("begin");
            state
                .complete_stage(stage, StageArtifacts::default())
                .expect("complete");
        }
        assert_eq!(
            state.next_pending_stage(),
            Some(PipelineStage::StemSeparation)
        );
        assert!(state.begin_stage(PipelineStage::Translation).is_err());
        state
            .begin_stage(PipelineStage::StemSeparation)
            .expect("resume");
        state
            .update_progress(PipelineStage::StemSeparation, 0.5, None)
            .expect("progress");
        assert!((state.progress_percentage() - 27.777779).abs() < 0.001);
    }

    #[test]
    fn failed_and_cancelled_checkpoints_can_be_resumed() {
        let mut failed = state();
        failed.begin_stage(PipelineStage::Probe).expect("begin");
        failed.fail("probe failed").expect("failure");
        assert_eq!(failed.current_stage, PipelineStage::Failed);
        assert_eq!(failed.next_pending_stage(), Some(PipelineStage::Probe));
        failed.begin_stage(PipelineStage::Probe).expect("retry");

        let mut cancelled = state();
        cancelled.cancel().expect("cancel");
        assert_eq!(cancelled.current_stage, PipelineStage::Cancelled);
        assert_eq!(
            cancelled
                .record(PipelineStage::Probe)
                .expect("record")
                .status,
            StageStatus::Cancelled
        );
        cancelled.begin_stage(PipelineStage::Probe).expect("retry");
    }

    #[test]
    fn checkpoint_round_trip_uses_atomic_replacement() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("checkpoint.json");
        let mut state = state();
        state.begin_stage(PipelineStage::Probe).expect("begin");
        let artifacts = StageArtifacts {
            source_audio: Some(PathBuf::from("source.wav")),
            ..StageArtifacts::default()
        };
        state
            .complete_stage(PipelineStage::Probe, artifacts)
            .expect("complete");
        state.save(&path).expect("first save");
        state.save(&path).expect("replacement");
        let loaded = DubbingJobState::load(&path).expect("load");
        assert_eq!(loaded, state);
        assert_eq!(loaded.schema, DUBBING_STATE_SCHEMA);
        let temporary_files = std::fs::read_dir(directory.path())
            .expect("directory")
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(temporary_files, 0);
    }

    #[test]
    fn finishing_the_last_stage_computes_full_progress() {
        let mut state = state();
        for stage in super::PIPELINE_STAGES {
            state.begin_stage(stage).expect("begin");
            state
                .complete_stage(stage, StageArtifacts::default())
                .expect("complete");
        }
        assert_eq!(state.current_stage, PipelineStage::Completed);
        assert_eq!(state.progress_fraction(), 1.0);
        assert_eq!(state.progress_percentage(), 100.0);
        assert!(state.validate().is_ok());
    }
}
