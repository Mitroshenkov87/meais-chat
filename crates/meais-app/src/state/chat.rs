use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use meais_chat_engine::max_tokens_for_reasoning;
use meais_chat_engine::model_supports_thinking;
use meais_chat_engine::CancellationToken;
use meais_chat_engine::ChatRequestMessage;
use meais_chat_engine::ChatRole;
use meais_chat_engine::ChatStore;
use meais_chat_engine::ContextBudgeter;
use meais_chat_engine::ReasoningEffort;
use meais_chat_engine::SamplingParams;
use meais_chat_engine::SamplingPreset;
use meais_chat_engine::ServerPlan;
use meais_chat_engine::SidecarConfig;
use meais_chat_engine::SidecarStatus;
use meais_chat_engine::StoredMessage;
use meais_chat_engine::StoredSession;
use meais_chat_engine::DEFAULT_MODEL_ID;
use meais_core::hardware::{inference_gpu_probe, InferenceGpuStats};

#[derive(Debug, Clone)]
pub struct ChatSendRequest {
    pub session_id: String,
    pub user_message_id: String,
    pub model_id: String,
    pub messages: Vec<ChatRequestMessage>,
    pub sampling: SamplingParams,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preset: SamplingPreset,
    pub cancellation: CancellationToken,
}

#[derive(Debug, Clone, Copy)]
pub enum ChatControl {
    StartSidecar,
    StopSidecar,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ContextBudgetKey {
    session_id: Option<String>,
    active_leaf_id: Option<String>,
    message_count: usize,
    ctx_size: u32,
    sampling_preset: SamplingPreset,
    reasoning_effort: Option<ReasoningEffort>,
    system_prompt: Option<String>,
}

impl ContextBudgetKey {
    fn matches(&self, inputs: ContextBudgetInputs<'_>) -> bool {
        self.session_id.as_deref() == inputs.session_id
            && self.active_leaf_id.as_deref() == inputs.active_leaf_id
            && self.message_count == inputs.message_count
            && self.ctx_size == inputs.ctx_size
            && self.sampling_preset == inputs.sampling_preset
            && self.reasoning_effort == inputs.reasoning_effort
            && self.system_prompt.as_deref() == inputs.system_prompt
    }
}

#[derive(Clone, Copy)]
struct ContextBudgetInputs<'a> {
    session_id: Option<&'a str>,
    active_leaf_id: Option<&'a str>,
    message_count: usize,
    ctx_size: u32,
    sampling_preset: SamplingPreset,
    reasoning_effort: Option<ReasoningEffort>,
    system_prompt: Option<&'a str>,
}

struct ContextBudgetCache {
    key: ContextBudgetKey,
    result: Result<ContextBudgetSummary, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextBudgetSummary {
    pub estimated_total_tokens: u32,
    pub truncated_messages: usize,
}

pub struct PendingChatAppend {
    pub session_id: String,
    pub message_id: String,
    pub receiver: Receiver<meais_chat_engine::Result<StoredMessage>>,
}

pub struct ChatViewState {
    pub sessions: Vec<meais_chat_engine::SessionMetadata>,
    pub selected_session: Option<String>,
    pub session: Option<StoredSession>,
    pub composer: String,
    pub viewer_asset_path: String,
    pub new_title: String,
    pub rename_title: String,
    pub sampling_preset: SamplingPreset,
    pub reasoning_effort: ReasoningEffort,
    pub tokens_per_second: Option<f64>,
    pub live_gpu: Option<InferenceGpuStats>,
    pub server_plan: Option<ServerPlan>,
    pub sidecar_config: SidecarConfig,
    pub sidecar_status: SidecarStatus,
    pub sidecar_error: Option<String>,
    pub generating: bool,
    pub streaming_text: String,
    pub cancellation: Option<CancellationToken>,
    pub pending_send: Option<ChatSendRequest>,
    pub pending_control: Option<ChatControl>,
    pub pending_persistence: Vec<PendingChatAppend>,
    pub notice: Option<String>,
    sidecar_thinking_capable: Option<bool>,
    context_budget_cache: Option<ContextBudgetCache>,
    #[cfg(test)]
    context_budget_calculations: usize,
    live_gpu_receiver: Option<Receiver<Option<InferenceGpuStats>>>,
    last_live_gpu_poll: Option<Instant>,
}

impl ChatViewState {
    pub fn new(store: &ChatStore) -> Self {
        let sessions = store.list_sessions().unwrap_or_default();
        let selected_session = sessions.first().map(|session| session.id.clone());
        let session = selected_session
            .as_deref()
            .and_then(|id| store.load_session(id).ok());
        Self {
            sessions,
            selected_session,
            session,
            composer: String::new(),
            viewer_asset_path: String::new(),
            new_title: String::new(),
            rename_title: String::new(),
            sampling_preset: SamplingPreset::Balanced,
            reasoning_effort: ReasoningEffort::Low,
            tokens_per_second: None,
            live_gpu: None,
            server_plan: None,
            sidecar_config: SidecarConfig::default(),
            sidecar_status: SidecarStatus::Stopped,
            sidecar_error: None,
            generating: false,
            streaming_text: String::new(),
            cancellation: None,
            pending_send: None,
            pending_control: None,
            pending_persistence: Vec::new(),
            notice: None,
            sidecar_thinking_capable: None,
            context_budget_cache: None,
            #[cfg(test)]
            context_budget_calculations: 0,
            live_gpu_receiver: None,
            last_live_gpu_poll: None,
        }
    }

    pub fn refresh(&mut self, store: &ChatStore) {
        match store.list_sessions() {
            Ok(sessions) => self.sessions = sessions,
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn select(&mut self, store: &ChatStore, session_id: &str) {
        match store.load_session(session_id) {
            Ok(session) => {
                self.rename_title = session.metadata.title.clone();
                self.selected_session = Some(session_id.into());
                self.session = Some(session);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn create(&mut self, store: &ChatStore) {
        let title = if self.new_title.trim().is_empty() {
            "New chat"
        } else {
            self.new_title.trim()
        };
        match store.create_session(title, DEFAULT_MODEL_ID, None) {
            Ok(metadata) => {
                self.new_title.clear();
                self.refresh(store);
                self.select(store, &metadata.id);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn rename(&mut self, store: &ChatStore) {
        let Some(session_id) = self.selected_session.clone() else {
            return;
        };
        match store.rename_session(&session_id, self.rename_title.clone()) {
            Ok(_) => {
                self.refresh(store);
                self.select(store, &session_id);
                self.notice = Some("Conversation renamed".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn delete(&mut self, store: &ChatStore) {
        let Some(session_id) = self.selected_session.clone() else {
            return;
        };
        match store.delete_session(&session_id) {
            Ok(()) => {
                self.session = None;
                self.selected_session = None;
                self.refresh(store);
                if let Some(first) = self.sessions.first().map(|session| session.id.clone()) {
                    self.select(store, &first);
                }
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn sidecar_started(&mut self, thinking_capable: bool, plan: Option<ServerPlan>) {
        self.sidecar_thinking_capable = Some(thinking_capable);
        self.server_plan = plan;
    }

    pub fn sidecar_stopped(&mut self) {
        self.sidecar_thinking_capable = None;
        self.server_plan = None;
        self.live_gpu = None;
    }

    pub fn thinking_capable(&self) -> bool {
        if self.sidecar_status == SidecarStatus::Ready {
            return self.sidecar_thinking_capable.unwrap_or(false);
        }
        self.session
            .as_ref()
            .is_some_and(|session| model_supports_thinking(&session.metadata.model_id, "", ""))
    }

    pub fn update_tokens_per_second(&mut self, value: Option<f64>) {
        if value.is_some_and(|rate| rate.is_finite() && rate > 0.0) {
            self.tokens_per_second = value;
        }
    }

    /// nvidia-smi runs on a short-lived worker thread, at most once every four seconds.
    pub fn poll_live_gpu(&mut self, active: bool) {
        if let Some(receiver) = &self.live_gpu_receiver {
            match receiver.try_recv() {
                Ok(stats) => {
                    self.live_gpu = stats;
                    self.live_gpu_receiver = None;
                }
                Err(TryRecvError::Disconnected) => self.live_gpu_receiver = None,
                Err(TryRecvError::Empty) => {}
            }
        }
        let due = self
            .last_live_gpu_poll
            .is_none_or(|last| last.elapsed() >= Duration::from_secs(4));
        if active && due && self.live_gpu_receiver.is_none() {
            let (sender, receiver) = mpsc::channel();
            self.live_gpu_receiver = Some(receiver);
            self.last_live_gpu_poll = Some(Instant::now());
            std::thread::spawn(move || {
                let _ = sender.send(inference_gpu_probe().ok().flatten());
            });
        }
    }

    pub fn active_messages(&self) -> Vec<&StoredMessage> {
        self.session
            .as_ref()
            .and_then(|session| session.active_path().ok())
            .unwrap_or_default()
    }

    fn context_budget_inputs(&self) -> ContextBudgetInputs<'_> {
        let session = self.session.as_ref();
        ContextBudgetInputs {
            session_id: session.map(|session| session.metadata.id.as_str()),
            active_leaf_id: session.and_then(|session| session.metadata.active_leaf_id.as_deref()),
            message_count: session.map_or(0, |session| session.messages.len()),
            ctx_size: self.sidecar_config.ctx_size,
            sampling_preset: self.sampling_preset,
            reasoning_effort: self.thinking_capable().then_some(self.reasoning_effort),
            system_prompt: session.and_then(|session| session.metadata.system_prompt.as_deref()),
        }
    }

    pub fn context_budget_summary(&mut self) -> Option<ContextBudgetSummary> {
        let inputs = self.context_budget_inputs();
        if let Some(cache) = &self.context_budget_cache {
            if cache.key.matches(inputs) {
                return cache.result.as_ref().ok().copied();
            }
        }

        let key = ContextBudgetKey {
            session_id: inputs.session_id.map(str::to_owned),
            active_leaf_id: inputs.active_leaf_id.map(str::to_owned),
            message_count: inputs.message_count,
            ctx_size: inputs.ctx_size,
            sampling_preset: inputs.sampling_preset,
            reasoning_effort: inputs.reasoning_effort,
            system_prompt: inputs.system_prompt.map(str::to_owned),
        };
        #[cfg(test)]
        {
            self.context_budget_calculations += 1;
        }
        let messages = self
            .active_messages()
            .into_iter()
            .map(|message| ChatRequestMessage::new(message.role, message.content.clone()))
            .collect::<Vec<_>>();
        let sampling = SamplingParams::for_preset(key.sampling_preset);
        let result = ContextBudgeter::new(key.ctx_size)
            .prepare(
                key.system_prompt.as_deref(),
                &messages,
                max_tokens_for_reasoning(sampling.max_tokens, key.reasoning_effort),
            )
            .map(|prompt| ContextBudgetSummary {
                estimated_total_tokens: prompt.estimated_total_tokens,
                truncated_messages: prompt.truncated_messages,
            })
            .map_err(|error| error.to_string());
        let summary = result.as_ref().ok().copied();
        self.context_budget_cache = Some(ContextBudgetCache { key, result });
        summary
    }

    pub fn branch_options(&self) -> Vec<(String, String)> {
        let Some(session) = &self.session else {
            return Vec::new();
        };
        let Some(leaf_id) = session.metadata.active_leaf_id.as_deref() else {
            return Vec::new();
        };
        let parent_id = session
            .message(leaf_id)
            .and_then(|message| message.parent_id.as_deref());
        session
            .children(parent_id)
            .into_iter()
            .map(|message| {
                let preview: String = message.content.chars().take(32).collect();
                (
                    message.id.clone(),
                    format!("{} · {preview}", message.role.as_str()),
                )
            })
            .collect()
    }

    pub fn switch_branch(&mut self, store: &ChatStore, leaf_id: &str) {
        let Some(session_id) = self.selected_session.clone() else {
            return;
        };
        match store.switch_branch(&session_id, leaf_id) {
            Ok(_) => self.select(store, &session_id),
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn begin_send(&mut self, store: &ChatStore) {
        if self.generating || self.pending_send.is_some() {
            return;
        }
        let content = self.composer.trim().to_owned();
        self.streaming_text.clear();
        self.tokens_per_second = None;
        if content.is_empty() {
            return;
        }
        if self.session.is_none() || self.selected_session.is_none() {
            let title: String = content.chars().take(48).collect();
            match store.create_session(title, DEFAULT_MODEL_ID, None) {
                Ok(metadata) => {
                    self.refresh(store);
                    self.select(store, &metadata.id);
                }
                Err(error) => {
                    self.notice = Some(error.to_string());
                    return;
                }
            }
        }
        let Some(session) = self.session.clone() else {
            self.notice = Some("Create or select a conversation first".into());
            return;
        };
        let message = StoredMessage::new(
            ChatRole::User,
            content,
            session.metadata.active_leaf_id.clone(),
        );
        let user_message_id = message.id.clone();
        let messages = self
            .active_messages()
            .iter()
            .map(|message| ChatRequestMessage::new(message.role, message.content.clone()))
            .collect::<Vec<_>>();
        let mut sampling = SamplingParams::for_preset(self.sampling_preset);
        let reasoning_effort = self.thinking_capable().then_some(self.reasoning_effort);
        sampling.max_tokens = max_tokens_for_reasoning(sampling.max_tokens, reasoning_effort);
        let system_prompt = self
            .session
            .as_ref()
            .and_then(|session| session.metadata.system_prompt.as_deref());
        let budget = ContextBudgeter::new(self.sidecar_config.ctx_size).prepare(
            system_prompt,
            &messages,
            sampling.max_tokens,
        );
        match budget {
            Ok(prompt) => {
                if !self.queue_append(store, session.metadata.id.clone(), message) {
                    return;
                }
                self.composer.clear();
                let cancellation = CancellationToken::new();
                self.cancellation = Some(cancellation.clone());
                self.generating = true;
                self.pending_send = Some(ChatSendRequest {
                    session_id: session.metadata.id,
                    user_message_id,
                    model_id: session.metadata.model_id,
                    messages: prompt.messages,
                    sampling,
                    reasoning_effort,
                    preset: self.sampling_preset,
                    cancellation,
                });
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    fn queue_append(
        &mut self,
        store: &ChatStore,
        session_id: String,
        message: StoredMessage,
    ) -> bool {
        match store.append_message_deferred(&session_id, message.clone()) {
            Ok(receiver) => {
                self.pending_persistence.push(PendingChatAppend {
                    session_id: session_id.clone(),
                    message_id: message.id.clone(),
                    receiver,
                });
                if let Some(session) = self
                    .session
                    .as_mut()
                    .filter(|session| session.metadata.id == session_id)
                {
                    session.push(message);
                }
                self.update_session_metadata();
                true
            }
            Err(error) => {
                self.notice = Some(error.to_string());
                false
            }
        }
    }

    fn update_session_metadata(&mut self) {
        let Some(metadata) = self
            .session
            .as_ref()
            .map(|session| session.metadata.clone())
        else {
            return;
        };
        self.rename_title = metadata.title.clone();
        self.selected_session = Some(metadata.id.clone());
        if let Some(current) = self
            .sessions
            .iter_mut()
            .find(|current| current.id == metadata.id)
        {
            *current = metadata;
        } else {
            self.sessions.push(metadata);
        }
        self.sessions.sort_by(|left, right| {
            right
                .updated_at
                .cmp(&left.updated_at)
                .then_with(|| left.id.cmp(&right.id))
        });
    }

    /// Only the result channel is touched by each UI frame. Disk IO happens on
    /// ChatStore's worker, including the fallback for a malformed legacy file.
    pub fn poll_persistence(&mut self) {
        let mut index = 0;
        while index < self.pending_persistence.len() {
            match self.pending_persistence[index].receiver.try_recv() {
                Err(TryRecvError::Empty) => index += 1,
                result => {
                    let pending = self.pending_persistence.swap_remove(index);
                    match result {
                        Ok(Ok(_)) => {
                            if self.session.as_ref().is_some_and(|session| {
                                session.metadata.id == pending.session_id
                                    && session.message(&pending.message_id).is_some()
                            }) {
                                self.update_session_metadata();
                            }
                        }
                        Ok(Err(error)) => {
                            self.notice = Some(format!("Chat could not be saved: {error}"))
                        }
                        Err(TryRecvError::Disconnected) => {
                            self.notice = Some("Chat persistence worker stopped".into());
                        }
                        Err(TryRecvError::Empty) => unreachable!(),
                    }
                }
            }
        }
    }

    pub fn append_stream_delta(&mut self, delta: &str) {
        self.streaming_text.push_str(delta);
    }

    pub fn is_thinking(&self) -> bool {
        self.generating && self.streaming_text.is_empty()
    }

    pub fn cancel(&mut self) {
        if let Some(cancellation) = &self.cancellation {
            cancellation.cancel();
            self.notice = Some("Cancellation requested".into());
        }
    }

    pub fn finish_response(
        &mut self,
        store: &ChatStore,
        request: &ChatSendRequest,
        result: Result<String, String>,
    ) {
        self.generating = false;
        self.streaming_text.clear();
        self.cancellation = None;
        match result {
            Ok(content) if !content.trim().is_empty() => {
                let message = StoredMessage::new(
                    ChatRole::Assistant,
                    content,
                    Some(request.user_message_id.clone()),
                )
                .with_generation_metadata(
                    request.model_id.clone(),
                    request.preset,
                    None,
                );
                let queued = self.queue_append(store, request.session_id.clone(), message);
                if !queued
                    || !self
                        .session
                        .as_ref()
                        .is_some_and(|session| session.metadata.id == request.session_id)
                {
                    self.select(store, &request.session_id);
                    self.refresh(store);
                }
            }
            Ok(_) => {
                self.notice = Some("The local model returned an empty response".into());
                self.select(store, &request.session_id);
                self.refresh(store);
            }
            Err(error) => {
                self.notice = Some(error);
                self.select(store, &request.session_id);
                self.refresh(store);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_send_creates_a_conversation_and_queues_the_message() {
        let directory = tempfile::tempdir().expect("temp dir");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let store = ChatStore::new(&paths);
        let mut state = ChatViewState::new(&store);
        assert!(state.session.is_none());
        state.composer = "Привет, расскажи о море".into();
        state.begin_send(&store);
        assert!(state.session.is_some());
        assert!(state.pending_send.is_some());
        assert!(state.generating);
        let messages = state.active_messages();
        assert_eq!(messages.len(), 1);
        assert!(std::ptr::eq(
            messages[0],
            state
                .session
                .as_ref()
                .expect("session")
                .message(&messages[0].id)
                .expect("message")
        ));
        assert_eq!(
            state
                .pending_send
                .as_ref()
                .and_then(|request| request.reasoning_effort),
            None
        );
    }

    #[test]
    fn context_budget_cache_tracks_inputs_but_not_the_composer() {
        let directory = tempfile::tempdir().expect("temp dir");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let store = ChatStore::new(&paths);
        let mut state = ChatViewState::new(&store);
        state.composer = "First message".into();
        state.begin_send(&store);

        assert!(state.context_budget_summary().is_some());
        assert_eq!(state.context_budget_calculations, 1);
        state.composer.push_str(" and more typing");
        assert!(state.context_budget_summary().is_some());
        assert_eq!(state.context_budget_calculations, 1);

        state.sidecar_config.ctx_size += 256;
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 2);
        state.sampling_preset = SamplingPreset::Precise;
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 3);
        state.sidecar_started(true, None);
        state.sidecar_status = SidecarStatus::Ready;
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 4);
        state.reasoning_effort = ReasoningEffort::High;
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 5);
        state
            .session
            .as_mut()
            .expect("session")
            .metadata
            .system_prompt = Some("Be concise".into());
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 6);
        let session = state.session.as_mut().expect("session");
        session
            .messages
            .push(StoredMessage::new(ChatRole::System, "Context", None));
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 7);
        state
            .session
            .as_mut()
            .expect("session")
            .metadata
            .active_leaf_id = None;
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 8);
        state.session.as_mut().expect("session").metadata.id = "another-session".into();
        state.context_budget_summary();
        assert_eq!(state.context_budget_calculations, 9);
    }

    #[test]
    fn finish_response_updates_memory_and_persisted_active_path() {
        let directory = tempfile::tempdir().expect("temp dir");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let store = ChatStore::new(&paths);
        let mut state = ChatViewState::new(&store);
        state.composer = "Hello".into();
        state.begin_send(&store);
        let request = state.pending_send.clone().expect("request");
        let other = store
            .create_session("Other", DEFAULT_MODEL_ID, None)
            .expect("other session");
        state.refresh(&store);

        state.finish_response(&store, &request, Ok("Reply".into()));

        assert!(!state.generating);
        assert_eq!(
            state.selected_session.as_deref(),
            Some(request.session_id.as_str())
        );
        let messages = state.active_messages();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, "Reply");
        assert_eq!(
            messages[1].parent_id.as_deref(),
            Some(request.user_message_id.as_str())
        );
        let session = state.session.as_ref().expect("session");
        assert_eq!(
            session.metadata.active_leaf_id.as_deref(),
            Some(messages[1].id.as_str())
        );
        assert_eq!(state.sessions[0].id, request.session_id);
        assert_eq!(state.sessions[1].id, other.id);
        assert_eq!(
            state.sessions[0].active_leaf_id,
            session.metadata.active_leaf_id
        );

        let persisted = store
            .load_session(&request.session_id)
            .expect("persisted session");
        assert_eq!(session.messages, persisted.messages);
        assert_eq!(
            session.metadata.active_leaf_id,
            persisted.metadata.active_leaf_id
        );
        let persisted_list = store.list_sessions().expect("session list");
        assert_eq!(persisted_list[0].id, request.session_id);
        assert_eq!(persisted_list[1].id, other.id);
    }

    #[test]
    fn finish_response_reloads_request_session_after_a_conversation_switch() {
        let directory = tempfile::tempdir().expect("temp dir");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let store = ChatStore::new(&paths);
        let mut state = ChatViewState::new(&store);
        state.composer = "Hello".into();
        state.begin_send(&store);
        let request = state.pending_send.clone().expect("request");
        let other = store
            .create_session("Other", DEFAULT_MODEL_ID, None)
            .expect("other session");
        state.select(&store, &other.id);

        state.finish_response(&store, &request, Ok("Reply".into()));

        assert_eq!(
            state.selected_session.as_deref(),
            Some(request.session_id.as_str())
        );
        let messages = state.active_messages();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, "Reply");
        let persisted = store
            .load_session(&request.session_id)
            .expect("persisted session");
        assert_eq!(state.session.expect("session"), persisted);
    }
}
