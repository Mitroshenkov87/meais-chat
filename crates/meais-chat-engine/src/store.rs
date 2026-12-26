use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use chrono::{DateTime, Utc};
use meais_core::MeaisPaths;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    budget::estimate_tokens,
    client::ChatRole,
    config::SamplingPreset,
    error::{ChatEngineError, Result},
};

const SESSION_FILE: &str = "session.json";
const MESSAGES_FILE: &str = "messages.jsonl";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMetadata {
    pub id: String,
    pub title: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub model_id: String,
    pub system_prompt: Option<String>,
    pub active_leaf_id: Option<String>,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMessage {
    pub id: String,
    pub parent_id: Option<String>,
    pub role: ChatRole,
    pub content: String,
    pub created_at: DateTime<Utc>,
    pub model_id: Option<String>,
    pub sampling_preset: Option<SamplingPreset>,
    pub token_count: Option<u32>,
    pub provenance_id: Option<String>,
}

impl StoredMessage {
    pub fn new(role: ChatRole, content: impl Into<String>, parent_id: Option<String>) -> Self {
        let content = content.into();
        let token_count = estimate_tokens(&content);
        Self {
            id: Uuid::new_v4().to_string(),
            parent_id,
            role,
            content,
            created_at: Utc::now(),
            model_id: None,
            sampling_preset: None,
            token_count: Some(token_count),
            provenance_id: None,
        }
    }

    pub fn with_generation_metadata(
        mut self,
        model_id: impl Into<String>,
        sampling_preset: SamplingPreset,
        provenance_id: Option<String>,
    ) -> Self {
        self.model_id = Some(model_id.into());
        self.sampling_preset = Some(sampling_preset);
        self.provenance_id = provenance_id;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StoredSession {
    pub metadata: SessionMetadata,
    pub messages: Vec<StoredMessage>,
    #[serde(skip)]
    message_index: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct StoredSessionData {
    metadata: SessionMetadata,
    messages: Vec<StoredMessage>,
}

impl<'de> Deserialize<'de> for StoredSession {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let data = StoredSessionData::deserialize(deserializer)?;
        Ok(Self::new(data.metadata, data.messages))
    }
}

impl StoredSession {
    pub fn new(metadata: SessionMetadata, messages: Vec<StoredMessage>) -> Self {
        let message_index = messages
            .iter()
            .enumerate()
            .map(|(index, message)| (message.id.clone(), index))
            .collect();
        Self {
            metadata,
            messages,
            message_index,
        }
    }

    pub fn push_message(&mut self, message: StoredMessage) {
        self.message_index
            .insert(message.id.clone(), self.messages.len());
        self.messages.push(message);
    }

    pub fn message(&self, message_id: &str) -> Option<&StoredMessage> {
        self.message_index
            .get(message_id)
            .and_then(|index| self.messages.get(*index))
    }

    pub fn children(&self, parent_id: Option<&str>) -> Vec<&StoredMessage> {
        self.messages
            .iter()
            .filter(|message| message.parent_id.as_deref() == parent_id)
            .collect()
    }

    pub fn active_path(&self) -> Result<Vec<&StoredMessage>> {
        let mut path = Vec::new();
        let mut visited = HashSet::new();
        let mut cursor = self.metadata.active_leaf_id.as_deref();
        while let Some(message_id) = cursor {
            if !visited.insert(message_id) {
                return Err(ChatEngineError::Store(format!(
                    "session `{}` contains a parent cycle at message `{message_id}`",
                    self.metadata.id
                )));
            }
            let message = self.message(message_id).ok_or_else(|| {
                ChatEngineError::Store(format!(
                    "session `{}` references missing message `{message_id}`",
                    self.metadata.id
                ))
            })?;
            cursor = message.parent_id.as_deref();
            path.push(message);
        }
        path.reverse();
        Ok(path)
    }

    /// Add a validated child without reading the whole JSONL file back.
    pub fn push(&mut self, message: StoredMessage) {
        self.metadata.active_leaf_id = Some(message.id.clone());
        self.metadata.updated_at = Utc::now();
        self.message_index
            .insert(message.id.clone(), self.messages.len());
        self.messages.push(message);
    }
}

#[derive(Debug, Clone)]
pub struct ChatStore {
    root: PathBuf,
    appends: Option<std::sync::Arc<AppendWriter>>,
}

/// One ordered queue handles all UI clones without racing JSONL appends.
#[derive(Debug)]
struct AppendWriter {
    sender: std::sync::Mutex<Option<Sender<AppendJob>>>,
    worker: std::sync::Mutex<Option<thread::JoinHandle<()>>>,
}

enum AppendJob {
    Append {
        session_id: String,
        message: StoredMessage,
        result: Sender<Result<StoredMessage>>,
    },
    Flush(Sender<()>),
}

impl AppendWriter {
    fn new(root: PathBuf) -> Self {
        let (sender, receiver) = mpsc::channel::<AppendJob>();
        let worker = thread::Builder::new()
            .name("meais-chat-persistence".into())
            .spawn(move || {
                let store = ChatStore {
                    root,
                    appends: None,
                };
                while let Ok(job) = receiver.recv() {
                    match job {
                        AppendJob::Append {
                            session_id,
                            message,
                            result,
                        } => {
                            let append_result = store.append_message(&session_id, message);
                            let _ = result.send(append_result);
                        }
                        AppendJob::Flush(result) => {
                            let _ = result.send(());
                        }
                    }
                }
            })
            .expect("start chat persistence worker");
        Self {
            sender: std::sync::Mutex::new(Some(sender)),
            worker: std::sync::Mutex::new(Some(worker)),
        }
    }
}

impl Drop for AppendWriter {
    fn drop(&mut self) {
        // Close the channel before joining, letting already queued records drain.
        if let Ok(sender) = self.sender.get_mut() {
            sender.take();
        }
        if let Ok(worker) = self.worker.get_mut() {
            if let Some(worker) = worker.take() {
                let _ = worker.join();
            }
        }
    }
}

impl ChatStore {
    pub fn new(paths: &MeaisPaths) -> Self {
        Self::from_root(paths.state().join("chat"))
    }

    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let appends = AppendWriter::new(root.clone());
        Self {
            root,
            appends: Some(std::sync::Arc::new(appends)),
        }
    }

    /// Queue an append for a background worker. Callers that need persistence
    /// to complete before continuing (CLI and APIs) use `append_message`.
    pub fn append_message_deferred(
        &self,
        session_id: &str,
        message: StoredMessage,
    ) -> Result<Receiver<Result<StoredMessage>>> {
        let (result, receiver) = mpsc::channel();
        self.appends
            .as_ref()
            .and_then(|appends| appends.sender.lock().ok())
            .and_then(|sender| sender.as_ref().cloned())
            .ok_or_else(|| ChatEngineError::Store("chat persistence is shut down".into()))?
            .send(AppendJob::Append {
                session_id: session_id.into(),
                message,
                result,
            })
            .map_err(|_| ChatEngineError::Store("chat persistence is shut down".into()))?;
        Ok(receiver)
    }

    /// Wait until appends queued before this call have finished on disk.
    fn flush_pending_appends(&self) -> Result<()> {
        let Some(appends) = self.appends.as_ref() else {
            return Ok(());
        };
        let (result, receiver) = mpsc::channel();
        appends
            .sender
            .lock()
            .ok()
            .and_then(|sender| sender.as_ref().cloned())
            .ok_or_else(|| ChatEngineError::Store("chat persistence is shut down".into()))?
            .send(AppendJob::Flush(result))
            .map_err(|_| ChatEngineError::Store("chat persistence is shut down".into()))?;
        receiver
            .recv()
            .map_err(|_| ChatEngineError::Store("chat persistence worker stopped".into()))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn create_session(
        &self,
        title: impl Into<String>,
        model_id: impl Into<String>,
        system_prompt: Option<String>,
    ) -> Result<SessionMetadata> {
        self.create_session_with_id(Uuid::new_v4().to_string(), title, model_id, system_prompt)
    }

    pub fn create_session_with_id(
        &self,
        session_id: impl Into<String>,
        title: impl Into<String>,
        model_id: impl Into<String>,
        system_prompt: Option<String>,
    ) -> Result<SessionMetadata> {
        let session_id = session_id.into();
        let directory = self.session_dir(&session_id)?;
        if directory.join(SESSION_FILE).is_file() {
            return Err(ChatEngineError::Store(format!(
                "session `{session_id}` already exists"
            )));
        }
        let now = Utc::now();
        let title = title.into();
        let metadata = SessionMetadata {
            id: session_id,
            title: if title.trim().is_empty() {
                "New chat".into()
            } else {
                title
            },
            created_at: now,
            updated_at: now,
            model_id: model_id.into(),
            system_prompt,
            active_leaf_id: None,
            archived: false,
            tags: Vec::new(),
        };
        fs::create_dir_all(&directory).map_err(|error| {
            ChatEngineError::io(format!("creating {}", directory.display()), error)
        })?;
        write_json_atomic(&directory.join(SESSION_FILE), &metadata)?;
        write_atomic(&directory.join(MESSAGES_FILE), &[])?;
        Ok(metadata)
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionMetadata>> {
        self.flush_pending_appends()?;
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => {
                return Err(ChatEngineError::io(
                    format!("listing {}", self.root.display()),
                    error,
                ))
            }
        };
        let mut sessions: Vec<SessionMetadata> = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| {
                ChatEngineError::io(format!("listing {}", self.root.display()), error)
            })?;
            let path = entry.path().join(SESSION_FILE);
            if !path.is_file() {
                continue;
            }
            sessions.push(read_json(&path)?);
        }
        sessions.sort_by(|left, right| {
            right
                .updated_at
                .cmp(&left.updated_at)
                .then_with(|| left.id.cmp(&right.id))
        });
        Ok(sessions)
    }

    pub fn load_session(&self, session_id: &str) -> Result<StoredSession> {
        self.flush_pending_appends()?;
        let directory = self.session_dir(session_id)?;
        let metadata: SessionMetadata = read_json(&directory.join(SESSION_FILE))?;
        if metadata.id != session_id {
            return Err(ChatEngineError::Store(format!(
                "session file contains `{}` instead of `{session_id}`",
                metadata.id
            )));
        }
        let messages = read_messages(&directory.join(MESSAGES_FILE))?;
        let session = StoredSession::new(metadata, messages);
        validate_session(&session)?;
        Ok(session)
    }

    pub fn append_message(
        &self,
        session_id: &str,
        message: StoredMessage,
    ) -> Result<StoredMessage> {
        let mut session = self.load_session(session_id)?;
        if message.id.trim().is_empty() || session.message(&message.id).is_some() {
            return Err(ChatEngineError::Store(format!(
                "message identifier `{}` is empty or already exists",
                message.id
            )));
        }
        if let Some(parent_id) = &message.parent_id {
            if session.message(parent_id).is_none() {
                return Err(ChatEngineError::Store(format!(
                    "parent message `{parent_id}` does not exist in session `{session_id}`"
                )));
            }
        }
        session.metadata.active_leaf_id = Some(message.id.clone());
        session.metadata.updated_at = Utc::now();
        session.push(message.clone());
        let directory = self.session_dir(session_id)?;
        if let Err(error) = self.append_record(&directory.join(MESSAGES_FILE), &message) {
            // Torn legacy JSONL cannot safely accept another record. Preserve
            // the already validated history with a complete atomic fallback.
            eprintln!("chat append failed, rewriting validated history: {error}");
            self.save_session(&session)?;
        } else {
            write_json_atomic(&directory.join(SESSION_FILE), &session.metadata)?;
        }
        Ok(message)
    }

    pub fn regenerate_branch(
        &self,
        session_id: &str,
        parent_id: &str,
        mut message: StoredMessage,
    ) -> Result<StoredMessage> {
        message.parent_id = Some(parent_id.into());
        self.append_message(session_id, message)
    }

    pub fn switch_branch(&self, session_id: &str, leaf_id: &str) -> Result<SessionMetadata> {
        let mut session = self.load_session(session_id)?;
        if session.message(leaf_id).is_none() {
            return Err(ChatEngineError::Store(format!(
                "message `{leaf_id}` does not exist in session `{session_id}`"
            )));
        }
        session.metadata.active_leaf_id = Some(leaf_id.into());
        session.metadata.updated_at = Utc::now();
        write_json_atomic(
            &self.session_dir(session_id)?.join(SESSION_FILE),
            &session.metadata,
        )?;
        Ok(session.metadata)
    }

    pub fn active_messages(&self, session_id: &str) -> Result<Vec<StoredMessage>> {
        let session = self.load_session(session_id)?;
        Ok(session.active_path()?.into_iter().cloned().collect())
    }

    pub fn rename_session(
        &self,
        session_id: &str,
        title: impl Into<String>,
    ) -> Result<SessionMetadata> {
        let title = title.into();
        if title.trim().is_empty() {
            return Err(ChatEngineError::Store(
                "session title must not be empty".into(),
            ));
        }
        let mut session = self.load_session(session_id)?;
        session.metadata.title = title;
        session.metadata.updated_at = Utc::now();
        write_json_atomic(
            &self.session_dir(session_id)?.join(SESSION_FILE),
            &session.metadata,
        )?;
        Ok(session.metadata)
    }

    pub fn delete_session(&self, session_id: &str) -> Result<()> {
        let directory = self.session_dir(session_id)?;
        fs::remove_dir_all(&directory).map_err(|error| {
            ChatEngineError::io(format!("removing {}", directory.display()), error)
        })
    }

    pub fn restore_session(&self, session: &StoredSession) -> Result<()> {
        validate_session(session)?;
        self.save_session(session)
    }

    fn append_record(&self, path: &Path, message: &StoredMessage) -> Result<()> {
        let mut encoded = serde_json::to_vec(message)?;
        let path_to_append = path;
        if file_needs_record_separator(path_to_append)? {
            encoded.insert(0, b'\n');
        }
        encoded.push(b'\n');
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|error| ChatEngineError::io(format!("opening {}", path.display()), error))?;
        file.write_all(&encoded)
            .map_err(|error| ChatEngineError::io(format!("appending {}", path.display()), error))?;
        file.sync_all()
            .map_err(|error| ChatEngineError::io(format!("syncing {}", path.display()), error))
    }

    fn save_session(&self, session: &StoredSession) -> Result<()> {
        let directory = self.session_dir(&session.metadata.id)?;
        let mut jsonl = Vec::new();
        for message in &session.messages {
            serde_json::to_writer(&mut jsonl, message)?;
            jsonl.push(b'\n');
        }
        write_atomic(&directory.join(MESSAGES_FILE), &jsonl)?;
        write_json_atomic(&directory.join(SESSION_FILE), &session.metadata)
    }

    fn session_dir(&self, session_id: &str) -> Result<PathBuf> {
        let valid = !session_id.is_empty()
            && session_id.len() <= 128
            && session_id.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
            });
        if !valid {
            return Err(ChatEngineError::Store(format!(
                "invalid session identifier `{session_id}`"
            )));
        }
        Ok(self.root.join(session_id))
    }
}

fn file_needs_record_separator(path: &Path) -> Result<bool> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(ChatEngineError::io(
                format!("opening {} for append validation", path.display()),
                error,
            ));
        }
    };
    let length = file
        .seek(SeekFrom::End(0))
        .map_err(|error| ChatEngineError::io(format!("seeking {}", path.display()), error))?;
    if length == 0 {
        return Ok(false);
    }
    file.seek(SeekFrom::End(-1))
        .map_err(|error| ChatEngineError::io(format!("seeking {}", path.display()), error))?;
    let mut last = [0];
    file.read_exact(&mut last)
        .map_err(|error| ChatEngineError::io(format!("reading {}", path.display()), error))?;
    Ok(last[0] != b'\n')
}

fn validate_session(session: &StoredSession) -> Result<()> {
    let mut ids = HashSet::new();
    for message in &session.messages {
        if message.id.trim().is_empty() || !ids.insert(&message.id) {
            return Err(ChatEngineError::Store(format!(
                "session `{}` has an empty or duplicate message identifier `{}`",
                session.metadata.id, message.id
            )));
        }
        if let Some(parent_id) = &message.parent_id {
            if session.message(parent_id).is_none() {
                return Err(ChatEngineError::Store(format!(
                    "message `{}` references missing parent `{parent_id}`",
                    message.id
                )));
            }
        }
    }
    if session.metadata.active_leaf_id.is_some() {
        session.active_path()?;
    }
    Ok(())
}

fn read_messages(path: &Path) -> Result<Vec<StoredMessage>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(ChatEngineError::io(
                format!("reading {}", path.display()),
                error,
            ))
        }
    };
    let mut messages = Vec::new();
    for line in bytes.split(|byte| *byte == b'\n') {
        if line.iter().all(|byte| byte.is_ascii_whitespace()) {
            continue;
        }
        messages.push(serde_json::from_slice(line)?);
    }
    Ok(messages)
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path)
        .map_err(|error| ChatEngineError::io(format!("reading {}", path.display()), error))?;
    serde_json::from_slice(&bytes).map_err(Into::into)
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(value)?)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        ChatEngineError::Store(format!("{} has no parent directory", path.display()))
    })?;
    fs::create_dir_all(parent)
        .map_err(|error| ChatEngineError::io(format!("creating {}", parent.display()), error))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            ChatEngineError::Store(format!("{} has an invalid file name", path.display()))
        })?;
    let temporary = parent.join(format!(".{file_name}.{}.tmp", Uuid::new_v4()));

    let result = (|| -> Result<()> {
        let mut file = File::create(&temporary).map_err(|error| {
            ChatEngineError::io(format!("creating {}", temporary.display()), error)
        })?;
        file.write_all(bytes).map_err(|error| {
            ChatEngineError::io(format!("writing {}", temporary.display()), error)
        })?;
        file.sync_all().map_err(|error| {
            ChatEngineError::io(format!("syncing {}", temporary.display()), error)
        })?;
        fs::rename(&temporary, path).map_err(|error| {
            ChatEngineError::io(format!("replacing {} atomically", path.display()), error)
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn store() -> (tempfile::TempDir, ChatStore, SessionMetadata) {
        let directory = tempfile::tempdir().expect("temporary chat store");
        let store = ChatStore::from_root(directory.path());
        let metadata = store
            .create_session("test", "model", None)
            .expect("create session");
        (directory, store, metadata)
    }

    #[test]
    fn append_message_preserves_the_existing_jsonl_prefix() {
        let (_directory, store, metadata) = store();
        let first = StoredMessage::new(ChatRole::User, "hello", None);
        store
            .append_message(&metadata.id, first.clone())
            .expect("first append");
        let path = store.root().join(&metadata.id).join(MESSAGES_FILE);
        let prefix = fs::read(&path).expect("first JSONL bytes");
        let second = StoredMessage::new(ChatRole::Assistant, "world", Some(first.id.clone()));
        store
            .append_message(&metadata.id, second.clone())
            .expect("second append");

        let actual = fs::read(&path).expect("appended JSONL bytes");
        assert!(actual.starts_with(&prefix));
        assert!(actual.ends_with(b"\n"));
        let session = store.load_session(&metadata.id).expect("reloaded session");
        assert_eq!(session.message(&second.id).expect("indexed child"), &second);
        assert_eq!(
            session
                .active_path()
                .expect("active path")
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>(),
            ["hello", "world"]
        );
    }

    #[test]
    fn append_message_recovers_a_legacy_missing_final_newline() {
        let (_directory, store, metadata) = store();
        let first = StoredMessage::new(ChatRole::User, "hello", None);
        store
            .append_message(&metadata.id, first.clone())
            .expect("first append");
        let path = store.root().join(&metadata.id).join(MESSAGES_FILE);
        let mut bytes = fs::read(&path).expect("legacy bytes");
        bytes.pop();
        fs::write(&path, bytes).expect("legacy JSONL without final newline");
        store
            .append_message(
                &metadata.id,
                StoredMessage::new(ChatRole::Assistant, "world", Some(first.id)),
            )
            .expect("append after legacy file");
        let loaded = store
            .load_session(&metadata.id)
            .expect("valid legacy append");
        assert_eq!(loaded.messages.len(), 2);
    }

    #[test]
    fn reads_wait_for_previously_queued_appends() {
        let (_directory, store, metadata) = store();
        let message = StoredMessage::new(ChatRole::User, "hello", None);
        let _receiver = store
            .append_message_deferred(&metadata.id, message.clone())
            .expect("queue message");

        let loaded = store.load_session(&metadata.id).expect("persisted session");
        assert_eq!(loaded.messages.as_slice(), std::slice::from_ref(&message));
        assert_eq!(loaded.metadata.active_leaf_id, Some(message.id.clone()));
        let sessions = store.list_sessions().expect("session list");
        assert_eq!(sessions[0].active_leaf_id, Some(message.id));
    }

    #[test]
    fn deferred_appends_are_ordered_and_shared_across_clones() {
        let (_directory, store, metadata) = store();
        let first = StoredMessage::new(ChatRole::User, "hello", None);
        let first_receiver = store
            .append_message_deferred(&metadata.id, first.clone())
            .expect("queue first message");
        let second = StoredMessage::new(ChatRole::Assistant, "world", Some(first.id.clone()));
        let second_receiver = store
            .clone()
            .append_message_deferred(&metadata.id, second.clone())
            .expect("queue child through clone");
        for receiver in [first_receiver, second_receiver] {
            receiver
                .recv_timeout(Duration::from_secs(10))
                .expect("background result")
                .expect("append result");
        }
        let loaded = store.load_session(&metadata.id).expect("persisted session");
        assert_eq!(loaded.messages, [first, second]);
    }
}
