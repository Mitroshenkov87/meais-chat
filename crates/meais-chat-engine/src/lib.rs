pub mod budget;
pub mod client;
pub mod config;
pub mod dispatch;
pub mod error;
pub mod gguf_meta;
pub mod sidecar;
pub mod store;
pub mod vram_plan;

pub use budget::{BudgetedPrompt, ContextBudgeter};
pub use client::{
    max_tokens_for_reasoning, CancellationToken, ChatCompletionResponse, ChatRequestMessage,
    ChatRole, ChatUsage, GenerationTimings, LocalChatClient, ReasoningEffort, StreamChunk,
};
pub use config::{
    model_supports_thinking, SamplingParams, SamplingPreset, SidecarConfig, DEFAULT_MODEL_ID,
};
pub use dispatch::{CrossTabCommand, CrossTabDispatch, CrossTabDispatcher, CrossTabTarget};
pub use error::{ChatEngineError, Result};
pub use sidecar::{LlamaSidecar, SidecarStatus, VramCapacity};
pub use store::{ChatStore, SessionMetadata, StoredMessage, StoredSession};
pub use vram_plan::{
    plan_server, preflight_memory, preflight_memory_with_cache_type, vram_budget_gb,
    MemoryShortfall, MoeRamPlan, PreflightDecision, RamPressure, ServerPlan,
};
