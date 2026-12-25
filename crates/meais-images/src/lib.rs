pub mod canvas;
pub mod error;
pub mod forge;
pub mod policy;
pub mod quality;
pub mod sd_cpp;

pub use canvas::{
    build_prompt_enhance_messages, enhance_prompt, enhance_prompt_with_client,
    enhance_prompt_with_sidecar, PromptEnhanceLlmClient, PromptEnhanceRequest, PromptEnhanceResult,
};
pub use error::{ImagesError, Result};
pub use forge::{lora_visible, ContentRating};
pub use quality::QualityPreset;
pub use sd_cpp::{
    build_sd_cpp_args, detect_sd_cli, detect_sd_cli_at, detect_sd_cli_with, run_sd_cpp,
    run_sd_cpp_cancellable, sd_cpp_command, SdCppPlan, SD_CLI_PATH_ENV,
};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tokio::sync::Notify;

#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    inner: Arc<CancellationInner>,
}

#[derive(Debug, Default)]
struct CancellationInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::SeqCst) {
            self.inner.notify.notify_waiters();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        loop {
            let notified = self.inner.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CancellationToken;

    #[tokio::test]
    async fn cancellation_is_shared_and_awakens_waiters() {
        let token = CancellationToken::new();
        let waiter = token.clone();
        let task = tokio::spawn(async move {
            waiter.cancelled().await;
        });
        token.cancel();
        task.await.expect("cancellation task should complete");
        assert!(token.is_cancelled());
        token.cancelled().await;
    }
}
