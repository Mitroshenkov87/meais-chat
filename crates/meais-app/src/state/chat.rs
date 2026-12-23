use meais_chat_engine::CancellationToken;
use meais_chat_engine::ChatRequestMessage;
use meais_chat_engine::ChatRole;
use meais_chat_engine::ChatStore;
use meais_chat_engine::ContextBudgeter;
use meais_chat_engine::SamplingParams;
use meais_chat_engine::SamplingPreset;
use meais_chat_engine::SidecarConfig;
use meais_chat_engine::SidecarStatus;
use meais_chat_engine::StoredMessage;
use meais_chat_engine::StoredSession;
use meais_chat_engine::DEFAULT_MODEL_ID;

#[derive(Debug, Clone)]
pub struct ChatSendRequest {
    pub session_id: String,
    pub user_message_id: String,
    pub model_id: String,
    pub messages: Vec<ChatRequestMessage>,
    pub sampling: SamplingParams,
    pub preset: SamplingPreset,
    pub cancellation: CancellationToken,
}

#[derive(Debug, Clone, Copy)]
pub enum ChatControl {
    StartSidecar,
    StopSidecar,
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
    pub sidecar_config: SidecarConfig,
    pub sidecar_status: SidecarStatus,
    pub sidecar_error: Option<String>,
    pub generating: bool,
    pub streaming_text: String,
    pub cancellation: Option<CancellationToken>,
    pub pending_send: Option<ChatSendRequest>,
    pub pending_control: Option<ChatControl>,
    pub notice: Option<String>,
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
            sidecar_config: SidecarConfig::default(),
            sidecar_status: SidecarStatus::Stopped,
            sidecar_error: None,
            generating: false,
            streaming_text: String::new(),
            cancellation: None,
            pending_send: None,
            pending_control: None,
            notice: None,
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

    pub fn active_messages(&self) -> Vec<StoredMessage> {
        self.session
            .as_ref()
            .and_then(|session| session.active_path().ok())
            .map(|path| path.into_iter().cloned().collect())
            .unwrap_or_default()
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
        if let Err(error) = store.append_message(&session.metadata.id, message) {
            self.notice = Some(error.to_string());
            return;
        }
        self.composer.clear();
        self.select(store, &session.metadata.id);

        let messages = self
            .active_messages()
            .iter()
            .map(|message| ChatRequestMessage::new(message.role, message.content.clone()))
            .collect::<Vec<_>>();
        let sampling = SamplingParams::for_preset(self.sampling_preset);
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
                let cancellation = CancellationToken::new();
                self.cancellation = Some(cancellation.clone());
                self.generating = true;
                self.pending_send = Some(ChatSendRequest {
                    session_id: session.metadata.id,
                    user_message_id,
                    model_id: session.metadata.model_id,
                    messages: prompt.messages,
                    sampling,
                    preset: self.sampling_preset,
                    cancellation,
                });
            }
            Err(error) => self.notice = Some(error.to_string()),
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
                if let Err(error) = store.append_message(&request.session_id, message) {
                    self.notice = Some(error.to_string());
                }
            }
            Ok(_) => self.notice = Some("The local model returned an empty response".into()),
            Err(error) => self.notice = Some(error),
        }
        self.select(store, &request.session_id);
        self.refresh(store);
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
        assert_eq!(state.active_messages().len(), 1);
    }
}
