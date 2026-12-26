pub mod aliases;
pub mod metadata;
pub mod output;
pub mod prompt;
pub mod spec;
pub mod worker;

pub use prompt::{
    build_prompt_enhance_messages, enhance_prompt, enhance_prompt_with_client,
    enhance_prompt_with_sidecar, PromptEnhanceLlmClient, PromptEnhanceRequest, PromptEnhanceResult,
};

pub use metadata::{embed_canvas_metadata, parse_canvas_metadata, CanvasPictureMetadata};
pub use output::{
    save_canvas_image, save_canvas_job_image, AdultOutputRouter, CanvasOutputOptions,
    SavedCanvasOutput,
};
pub use spec::{
    CanvasJobSpec, EnlargeUpscaleRequest, GenerationMode, ImageSize, LoraStackEntry, OutputFormat,
    RegionRefineSpec, SamplerConfig, DEFAULT_BASE_MODEL_ID, MAX_OUTPAINT_SIDE,
};
pub use worker::{
    select_image_backend, CanvasJobResult, CanvasProgressEvent, CanvasWorkerBridge, ImageBackend,
    IMAGE_BACKEND_ENV,
};
