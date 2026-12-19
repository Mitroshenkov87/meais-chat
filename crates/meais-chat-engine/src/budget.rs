use std::sync::Arc;

use crate::{
    client::{ChatRequestMessage, ChatRole},
    error::{ChatEngineError, Result},
};

type SummaryHook = Arc<dyn Fn(&[ChatRequestMessage]) -> Option<String> + Send + Sync>;

#[derive(Clone)]
pub struct ContextBudgeter {
    ctx_size: u32,
    summary_hook: Option<SummaryHook>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetedPrompt {
    pub messages: Vec<ChatRequestMessage>,
    pub max_tokens: u32,
    pub estimated_prompt_tokens: u32,
    pub estimated_total_tokens: u32,
    pub truncated_messages: usize,
}

impl ContextBudgeter {
    pub fn new(ctx_size: u32) -> Self {
        Self {
            ctx_size,
            summary_hook: None,
        }
    }

    pub fn with_summary_hook<F>(mut self, hook: F) -> Self
    where
        F: Fn(&[ChatRequestMessage]) -> Option<String> + Send + Sync + 'static,
    {
        self.summary_hook = Some(Arc::new(hook));
        self
    }

    pub fn ctx_size(&self) -> u32 {
        self.ctx_size
    }

    pub fn estimate_message(&self, message: &ChatRequestMessage) -> u32 {
        4 + estimate_tokens(message.role.as_str()) + estimate_tokens(&message.content)
    }

    pub fn estimate_messages(&self, messages: &[ChatRequestMessage]) -> u32 {
        messages
            .iter()
            .map(|message| self.estimate_message(message))
            .sum()
    }

    pub fn prepare(
        &self,
        system_prompt: Option<&str>,
        messages: &[ChatRequestMessage],
        max_tokens: u32,
    ) -> Result<BudgetedPrompt> {
        if self.ctx_size == 0 {
            return Err(ChatEngineError::ContextBudget(
                "context size must be greater than zero".into(),
            ));
        }
        if max_tokens > self.ctx_size {
            return Err(ChatEngineError::ContextBudget(format!(
                "completion budget {max_tokens} exceeds context size {}",
                self.ctx_size
            )));
        }
        let available = self.ctx_size - max_tokens;
        let mut retained = Vec::new();
        if let Some(system_prompt) = system_prompt {
            retained.push(ChatRequestMessage::new(ChatRole::System, system_prompt));
        }
        retained.extend(
            messages
                .iter()
                .filter(|message| message.role == ChatRole::System)
                .cloned(),
        );

        let mut used = self.estimate_messages(&retained);
        if used > available {
            return Err(ChatEngineError::ContextBudget(format!(
                "system prompts require {used} tokens, but only {available} are available"
            )));
        }

        let history: Vec<_> = messages
            .iter()
            .filter(|message| message.role != ChatRole::System)
            .collect();
        let mut retained_history = Vec::new();
        let mut first_retained = history.len();
        for (index, message) in history.iter().enumerate().rev() {
            let cost = self.estimate_message(message);
            if used.saturating_add(cost) > available {
                break;
            }
            used += cost;
            retained_history.push((*message).clone());
            first_retained = index;
        }
        retained_history.reverse();

        if first_retained > 0 {
            if let Some(hook) = &self.summary_hook {
                let removed: Vec<_> = history[..first_retained]
                    .iter()
                    .map(|message| (*message).clone())
                    .collect();
                if let Some(summary) = hook(&removed).filter(|summary| !summary.trim().is_empty()) {
                    let summary = ChatRequestMessage::new(
                        ChatRole::System,
                        format!("Previous conversation summary:\n{summary}"),
                    );
                    used = used.saturating_add(self.estimate_message(&summary));
                    retained.push(summary);
                }
            }
        }

        while used > available && !retained_history.is_empty() {
            let removed = retained_history.remove(0);
            used = used.saturating_sub(self.estimate_message(&removed));
            first_retained += 1;
        }
        if used > available {
            return Err(ChatEngineError::ContextBudget(format!(
                "preserved prompts and summary require {used} tokens, but only {available} are available"
            )));
        }

        retained.extend(retained_history);
        Ok(BudgetedPrompt {
            messages: retained,
            max_tokens,
            estimated_prompt_tokens: used,
            estimated_total_tokens: used + max_tokens,
            truncated_messages: first_retained,
        })
    }

    pub fn prepare_messages(
        &self,
        system_prompt: Option<&str>,
        messages: &[ChatRequestMessage],
        max_tokens: u32,
    ) -> Result<Vec<ChatRequestMessage>> {
        self.prepare(system_prompt, messages, max_tokens)
            .map(|prompt| prompt.messages)
    }
}

pub fn estimate_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let characters = text.chars().count() as u32;
    characters.saturating_add(3) / 4
}
