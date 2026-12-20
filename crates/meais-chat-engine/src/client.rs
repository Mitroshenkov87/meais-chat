use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, Notify};

use crate::{
    config::SamplingParams,
    error::{ChatEngineError, Result},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatRequestMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatRequestMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatUsage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamChunk {
    pub delta: String,
    pub finish_reason: Option<String>,
    pub usage: Option<ChatUsage>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub choices: Vec<ChatCompletionChoice>,
    #[serde(default)]
    pub usage: Option<ChatUsage>,
}

impl ChatCompletionResponse {
    pub fn content(&self) -> Option<&str> {
        self.choices
            .first()
            .map(|choice| choice.message.content.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCompletionChoice {
    #[serde(default)]
    pub index: usize,
    pub message: ChatRequestMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CancellationToken {
    inner: Arc<CancellationInner>,
}

#[derive(Debug)]
struct CancellationInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancellationInner {
                cancelled: AtomicBool::new(false),
                notify: Notify::new(),
            }),
        }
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

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct LocalChatClient {
    http: reqwest::Client,
    base_url: String,
    model_id: String,
}

impl LocalChatClient {
    pub fn new(base_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.into().trim_end_matches('/').into(),
            model_id: model_id.into(),
        }
    }

    pub fn with_http_client(
        http: reqwest::Client,
        base_url: impl Into<String>,
        model_id: impl Into<String>,
    ) -> Self {
        Self {
            http,
            base_url: base_url.into().trim_end_matches('/').into(),
            model_id: model_id.into(),
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub async fn stream_chat(
        &self,
        messages: Vec<ChatRequestMessage>,
        sampling: SamplingParams,
    ) -> Result<mpsc::Receiver<Result<StreamChunk>>> {
        self.stream_chat_with_cancellation(messages, sampling, CancellationToken::new())
            .await
    }

    pub async fn stream_chat_with_cancellation(
        &self,
        messages: Vec<ChatRequestMessage>,
        sampling: SamplingParams,
        cancellation: CancellationToken,
    ) -> Result<mpsc::Receiver<Result<StreamChunk>>> {
        let request = self.request(&messages, &sampling, true);
        let response = tokio::select! {
            _ = cancellation.cancelled() => return Err(ChatEngineError::Cancelled),
            response = self.http.post(self.endpoint()).json(&request).send() => response?,
        };
        let response = ensure_success(response).await?;
        let (sender, receiver) = mpsc::channel(32);

        tokio::spawn(async move {
            if let Err(error) = read_event_stream(response, sender.clone(), cancellation).await {
                let _ = sender.send(Err(error)).await;
            }
        });
        Ok(receiver)
    }

    pub async fn complete_chat(
        &self,
        messages: Vec<ChatRequestMessage>,
        sampling: SamplingParams,
    ) -> Result<ChatCompletionResponse> {
        self.complete_chat_inner(messages, sampling, None).await
    }

    pub async fn complete_chat_with_format(
        &self,
        messages: Vec<ChatRequestMessage>,
        sampling: SamplingParams,
        response_format: Option<Value>,
    ) -> Result<ChatCompletionResponse> {
        self.complete_chat_inner(messages, sampling, response_format)
            .await
    }

    async fn complete_chat_inner(
        &self,
        messages: Vec<ChatRequestMessage>,
        sampling: SamplingParams,
        response_format: Option<Value>,
    ) -> Result<ChatCompletionResponse> {
        let mut request = self.request(&messages, &sampling, false);
        request.response_format = response_format;
        let response = self
            .http
            .post(self.endpoint())
            .json(&request)
            .send()
            .await?;
        ensure_success(response)
            .await?
            .json()
            .await
            .map_err(Into::into)
    }

    fn endpoint(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    fn request<'a>(
        &'a self,
        messages: &'a [ChatRequestMessage],
        sampling: &'a SamplingParams,
        stream: bool,
    ) -> LocalChatRequest<'a> {
        LocalChatRequest {
            model: &self.model_id,
            messages,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k,
            min_p: sampling.min_p,
            repeat_penalty: sampling.repeat_penalty,
            max_tokens: sampling.max_tokens,
            stop: &sampling.stop_tokens,
            seed: sampling.seed,
            stream,
            response_format: None,
        }
    }
}

#[derive(Serialize)]
struct LocalChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatRequestMessage],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    repeat_penalty: f32,
    max_tokens: u32,
    stop: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<Value>,
}

async fn ensure_success(response: reqwest::Response) -> Result<reqwest::Response> {
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status().as_u16();
    let body = response.text().await.unwrap_or_default();
    Err(ChatEngineError::HttpStatus { status, body })
}

async fn read_event_stream(
    response: reqwest::Response,
    sender: mpsc::Sender<Result<StreamChunk>>,
    cancellation: CancellationToken,
) -> Result<()> {
    let mut stream = response.bytes_stream();
    let mut buffer = Vec::new();

    loop {
        let next = tokio::select! {
            _ = cancellation.cancelled() => return Err(ChatEngineError::Cancelled),
            next = stream.next() => next,
        };
        let Some(next) = next else {
            break;
        };
        buffer.extend_from_slice(&next?);

        while let Some(newline) = buffer.iter().position(|byte| *byte == b'\n') {
            let mut line: Vec<u8> = buffer.drain(..=newline).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = std::str::from_utf8(&line).map_err(|error| {
                ChatEngineError::io(
                    "decoding the local server event stream",
                    std::io::Error::new(std::io::ErrorKind::InvalidData, error),
                )
            })?;
            if !process_event_line(line, &sender).await? {
                return Ok(());
            }
        }
    }

    if !buffer.is_empty() {
        if buffer.last() == Some(&b'\r') {
            buffer.pop();
        }
        let line = std::str::from_utf8(&buffer).map_err(|error| {
            ChatEngineError::io(
                "decoding the local server event stream",
                std::io::Error::new(std::io::ErrorKind::InvalidData, error),
            )
        })?;
        process_event_line(line, &sender).await?;
    }
    Ok(())
}

async fn process_event_line(
    line: &str,
    sender: &mpsc::Sender<Result<StreamChunk>>,
) -> Result<bool> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(true);
    };
    let data = data.trim_start();
    if data == "[DONE]" {
        return Ok(false);
    }

    let event: WireStreamEvent = serde_json::from_str(data)?;
    if event.choices.is_empty() {
        if event.usage.is_some() {
            let chunk = StreamChunk {
                delta: String::new(),
                finish_reason: None,
                usage: event.usage,
            };
            if sender.send(Ok(chunk)).await.is_err() {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    for choice in event.choices {
        let chunk = StreamChunk {
            delta: choice
                .delta
                .and_then(|delta| delta.content)
                .unwrap_or_default(),
            finish_reason: choice.finish_reason,
            usage: event.usage.clone(),
        };
        if sender.send(Ok(chunk)).await.is_err() {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Deserialize)]
struct WireStreamEvent {
    #[serde(default)]
    choices: Vec<WireStreamChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct WireStreamChoice {
    #[serde(default)]
    delta: Option<WireStreamDelta>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct WireStreamDelta {
    #[serde(default)]
    content: Option<String>,
}
