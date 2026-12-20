#![forbid(unsafe_code)]

pub mod batch;
pub mod browser;
pub mod clarity;
pub mod error;
pub mod formats;
pub mod handoff;
pub mod heic;
pub mod metadata;
pub mod resize;
pub mod tile;
pub mod viewport;
pub mod workers;

pub use batch::{
    BatchConvertConfig, BatchConvertItem, BatchConvertPlan, BatchConvertReport, BatchConverter,
    BatchItemStatus, OverwritePolicy, ResizeMode, ResizeOptions,
};
pub use browser::{
    CachedThumbnail, FolderEntry, FolderFilter, FolderIndex, FolderScanOptions, SortDirection,
    SortOrder, ThumbnailCache, ThumbnailCacheKey, ThumbnailRequest, ThumbnailWindow,
};
pub use error::{Result, ViewerError};
pub use formats::{
    conversion_output_path, detect_file_format, detect_format, detect_magic, encode_image,
    EncodeOptions, EncoderPlan, FormatDetection, FormatDetectionSource, ImageDimensions,
    MediaClass, MediaFormat,
};
pub use handoff::{
    open_result_image, CropRect, ViewerHandoff, ViewerHandoffDispatcher, ViewerHandoffEnvelope,
    ViewerHandoffTarget, ViewerOpenRequest, ViewerOpenSource,
};
pub use metadata::{
    inspect_metadata, read_provenance_badge, ColorProfileSource, ColorSpaceInfo, ExifSummary,
    Histogram, ImageMetadata, ProvenanceBadge, ProvenanceHashStatus, ProvenanceStatus,
    VideoPreviewMetadata,
};
pub use viewport::{
    CheckerboardBackground, CompareMode, CompareState, PanOffset, QuickActionBar, Rotation,
    ShortcutAction, ShortcutBinding, ShortcutMap, SlideshowController, ViewportState, ZoomMode,
    DEFAULT_ZOOM_STEP, MAX_ZOOM, MIN_ZOOM,
};
pub use workers::{
    ClarityLimits, ClarityMediaKind, ClarityRequest, ClarityWorkerBridge, DynamicRange,
    EnlargeOutputFormat, EnlargeRequest, EnlargeScale, EnlargeWorkerBridge, ViewerWorkerProgress,
    ViewerWorkerResult, WorkerModelRef, CLARITY_OPERATION, ENLARGE_OPERATION,
};
