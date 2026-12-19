pub mod config;
pub mod error;
pub mod media;
pub mod pipeline;
pub mod segments;
pub mod state;
pub mod translate;
pub mod worker;

pub use config::{
    AudioTrackSelector, DubbingJobConfig, DubbingModelIds, LanguageCode, MixConfig,
    SubtitleFormat, TimeFitConfig,
};
pub use error::{DubbingError, Result};
pub use media::{
    AudioStreamInfo, CommandOutput, CommandSpec, MediaProbeResult, SubtitleStreamInfo,
    VideoStreamInfo,
};
pub use pipeline::{DubbingPipeline, DEFAULT_CHECKPOINT_FILE};
pub use segments::{
    AlignedSegment, DiarizedTranscript, ReferenceClip, ReferenceClipSelector, SegmentQuality,
    SpeakerId, SpeakerProfile, SynthesizedSegment, TranscriptSegment, TranslatedSegment,
};
pub use state::{
    DubbingJobState, DubbingProgressEvent, PipelineStage, StageArtifacts, StageRecord, StageStatus,
    DUBBING_STATE_SCHEMA, PIPELINE_STAGES,
};
pub use translate::{spoken_duration_budgets, DubbingTranslator, TranslationOptions};
pub use worker::{
    AsrDiarizeRequest, AsrDiarizeResponse, DubbingWorkerBridge, StemSeparateRequest,
    StemSeparateResponse, SynthesizeTtsRequest, SynthesizeTtsResponse, TimeStretchAlignRequest,
    TimeStretchAlignResponse,
};
