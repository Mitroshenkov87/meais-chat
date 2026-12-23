pub mod metadata;
pub mod output;
pub mod prompt;
pub mod spec;
pub mod worker;

pub use prompt::enhance_prompt;

pub use metadata::{embed_canvas_metadata, parse_canvas_metadata, CanvasPictureMetadata};
pub use output::{
    save_canvas_image, save_canvas_job_image, AdultOutputRouter, CanvasOutputOptions,
    SavedCanvasOutput,
};
pub use spec::{
    CanvasJobSpec, EnlargeUpscaleRequest, GenerationMode, ImageSize, LoraStackEntry, OutputFormat,
    RegionRefineSpec, SamplerConfig, DEFAULT_BASE_MODEL_ID, MAX_OUTPAINT_SIDE,
};
pub use worker::{CanvasJobResult, CanvasProgressEvent, CanvasWorkerBridge};
