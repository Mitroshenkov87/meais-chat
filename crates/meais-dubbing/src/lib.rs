pub mod actor_voice;
pub mod audio;
pub mod cleanup;
pub mod config;
pub mod error;
pub mod ffmpeg;
pub mod media;
pub mod pipeline;
pub mod profanity;
pub mod queue;
pub mod review;
pub mod script;
pub mod segmenter;
pub mod segments;
pub mod state;
pub mod subtitles_in;
pub mod timefit;
pub mod translate;
pub mod voices;
pub mod vxdub;
pub mod worker;

pub use actor_voice::{
    blend_embeddings, compute_adapter_scale, compute_centroid, cosine_similarity,
    score_actor_candidates, ActorVoiceBlend, ActorVoiceCandidate, ActorVoiceRecord,
    SpeakerEmbedding,
};
pub use audio::{DialogueMixWindow, DubbedLineAudio, VadConfig, WavAudio, WavSampleFormat};
pub use config::{
    AudioTrackSelector, DubbingJobConfig, DubbingModelIds, LanguageCode, MixConfig, SubtitleFormat,
    TimeFitConfig, TimeStretchMode,
};
pub use error::{DubbingError, Result};
pub use media::{
    AudioStreamInfo, CommandOutput, CommandSpec, MediaProbeResult, SubtitleStreamInfo,
    VideoStreamInfo,
};
pub use pipeline::{DubbingPipeline, DEFAULT_CHECKPOINT_FILE};
pub use profanity::{apply_profanity_policy, contains_profanity, soften_profanity, ProfanityMode};
pub use queue::{DubJobQueue, DubQueueItem, DubQueueStatus, QueueSummary};
pub use review::{
    apply_overrides, estimate_watch_readiness, LineOverride, LineReviewState, ReviewBadge,
    ReviewState, WatchEta, WatchPlaybackAction, WatchReadiness,
};
pub use script::{AsrSegment, DialogueWindow, ScriptLine, ScriptLineKind, ScriptSource};
pub use segmenter::{SegmentedLine, SegmenterConfig, SpeakerTurn, TimedWord};
pub use segments::{
    AlignedSegment, DiarizedTranscript, ReferenceClip, ReferenceClipSelector, SegmentQuality,
    SpeakerId, SpeakerProfile, SynthesizedSegment, TranscriptSegment, TranslatedSegment,
};
pub use state::{
    DubbingJobState, DubbingProgressEvent, PipelineStage, StageArtifacts, StageRecord, StageStatus,
    DUBBING_STATE_SCHEMA, PIPELINE_STAGES,
};
pub use subtitles_in::SubtitleCue;
pub use timefit::{FitVerdict, PlacedLine, TimeFitPlan};
pub use translate::{spoken_duration_budgets, DubbingTranslator, TranslationOptions};
pub use voices::{
    assess_reference_clip, build_reference_clip_from_segments, pick_reference_lines,
    pick_voice_for_speaker, RefClipAssessment, VoiceCatalogEntry, VoiceGender, VoiceLibrary,
    VoiceSelection,
};
pub use vxdub::{
    fingerprint_asset, inspect_dub_archive, pack_dub_archive, sha256_file, unpack_dub_archive,
    DubArchive, DubArchiveApp, DubArchiveEntry, DubArchiveInspection, DubArchiveManifest,
};
pub use worker::{
    AccentuateRequest, AccentuateResponse, AsrDiarizeRequest, AsrDiarizeResponse,
    DubbingWorkerBridge, StemSeparateRequest, StemSeparateResponse, SynthesizeTtsRequest,
    SynthesizeTtsResponse, TimeStretchAlignRequest, TimeStretchAlignResponse, TranslateRequest,
    TranslateResponse,
};
