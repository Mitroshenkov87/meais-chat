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
    CancellationToken, ChatCompletionResponse, ChatRequestMessage, ChatRole, ChatUsage,
    LocalChatClient, StreamChunk,
};
pub use config::{SamplingParams, SamplingPreset, SidecarConfig, DEFAULT_MODEL_ID};
pub use dispatch::{CrossTabCommand, CrossTabDispatch, CrossTabDispatcher, CrossTabTarget};
pub use error::{ChatEngineError, Result};
pub use sidecar::{LlamaSidecar, SidecarStatus, VramCapacity};
pub use store::{ChatStore, SessionMetadata, StoredMessage, StoredSession};
pub use vram_plan::{plan_server, vram_budget_gb, ServerPlan};
