use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;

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

pub fn max_tokens_for_reasoning(max_tokens: u32, effort: Option<ReasoningEffort>) -> u32 {
    let minimum = match effort {
        Some(ReasoningEffort::Low) => 1_024,
        Some(ReasoningEffort::High) => 2_048,
        Some(ReasoningEffort::Off) | None => return max_tokens,
    };
    max_tokens.max(minimum)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Off,
    #[default]
    Low,
    High,
}

impl ReasoningEffort {
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "none",
            Self::Low => "low",
            Self::High => "high",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct GenerationTimings {
    #[serde(default)]
    pub predicted_per_second: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StreamChunk {
    pub delta: String,
    pub finish_reason: Option<String>,
    pub usage: Option<ChatUsage>,
    pub timings: Option<GenerationTimings>,
}

impl StreamChunk {
    pub fn tokens_per_second(&self, elapsed: Duration) -> Option<f64> {
        if let Some(rate) = self
            .timings
            .and_then(|timings| timings.predicted_per_second)
            .filter(|rate| rate.is_finite() && *rate > 0.0)
        {
            return Some(rate);
        }
        let tokens = self.usage.as_ref()?.completion_tokens;
        let seconds = elapsed.as_secs_f64();
        (tokens > 0 && seconds > 0.0).then_some(f64::from(tokens) / seconds)
    }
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
        self.stream_chat_with_cancellation_and_reasoning(messages, sampling, cancellation, None)
            .await
    }

    pub async fn stream_chat_with_cancellation_and_reasoning(
        &self,
        messages: Vec<ChatRequestMessage>,
        sampling: SamplingParams,
        cancellation: CancellationToken,
        reasoning: Option<ReasoningEffort>,
    ) -> Result<mpsc::Receiver<Result<StreamChunk>>> {
        let request = self.request(&messages, &sampling, true, reasoning);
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
        let mut request = self.request(&messages, &sampling, false, None);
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
        reasoning: Option<ReasoningEffort>,
    ) -> LocalChatRequest<'a> {
        LocalChatRequest {
            model: &self.model_id,
            messages,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k,
            min_p: sampling.min_p,
            repeat_penalty: sampling.repeat_penalty,
            max_tokens: max_tokens_for_reasoning(sampling.max_tokens, reasoning),
            stop: &sampling.stop_tokens,
            seed: sampling.seed,
            stream,
            stream_options: stream.then_some(StreamOptions {
                include_usage: true,
            }),
            chat_template_kwargs: reasoning.map(|effort| ChatTemplateKwargs {
                enable_thinking: effort != ReasoningEffort::Off,
            }),
            reasoning_effort: reasoning.map(ReasoningEffort::as_str),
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
    stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<Value>,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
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
        if event.usage.is_some() || event.timings.is_some() {
            let chunk = StreamChunk {
                delta: String::new(),
                finish_reason: None,
                usage: event.usage,
                timings: event.timings,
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
            timings: event.timings,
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
    #[serde(default)]
    timings: Option<GenerationTimings>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_completion_budget_reserves_thinking_tokens() {
        for (effort, initial, expected) in [
            (None, 256, 256),
            (Some(ReasoningEffort::Off), 256, 256),
            (Some(ReasoningEffort::Low), 256, 1_024),
            (Some(ReasoningEffort::High), 256, 2_048),
            (Some(ReasoningEffort::Low), 4_096, 4_096),
            (Some(ReasoningEffort::High), 4_096, 4_096),
        ] {
            assert_eq!(max_tokens_for_reasoning(initial, effort), expected);
        }
    }

    #[test]
    fn reasoning_effort_uses_native_b11476_request_fields() {
        let client = LocalChatClient::new("http://localhost:8080", "huihui-qwen36-27b");
        let messages = vec![ChatRequestMessage::new(ChatRole::User, "Hello")];
        let sampling = SamplingParams::default();
        for (effort, expected, enable_thinking) in [
            (ReasoningEffort::Off, "none", false),
            (ReasoningEffort::Low, "low", true),
            (ReasoningEffort::High, "high", true),
        ] {
            let body =
                serde_json::to_value(client.request(&messages, &sampling, true, Some(effort)))
                    .expect("request JSON");
            assert_eq!(body["reasoning_effort"], expected);
            assert_eq!(
                body["chat_template_kwargs"]["enable_thinking"],
                enable_thinking
            );
            assert_eq!(body["stream_options"]["include_usage"], true);
        }

        let body = serde_json::to_value(client.request(&messages, &sampling, false, None))
            .expect("non-thinking request JSON");
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("chat_template_kwargs").is_none());
        assert!(body.get("stream_options").is_none());
    }

    #[tokio::test]
    async fn streamed_rates_prefer_real_timings_then_reported_tokens() {
        let (sender, mut receiver) = mpsc::channel(2);
        process_event_line(
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":20,\"total_tokens\":24},\"timings\":{\"predicted_per_second\":12.5}}",
            &sender,
        )
        .await
        .expect("process usage chunk");
        let chunk = receiver.recv().await.expect("usage chunk").expect("chunk");
        assert_eq!(
            chunk
                .timings
                .and_then(|timings| timings.predicted_per_second),
            Some(12.5)
        );
        assert_eq!(chunk.tokens_per_second(Duration::from_secs(2)), Some(12.5));
        assert_eq!(
            chunk.usage.as_ref().map(|usage| usage.completion_tokens),
            Some(20)
        );
        let fallback = StreamChunk {
            timings: None,
            ..chunk
        };
        assert_eq!(
            fallback.tokens_per_second(Duration::from_secs(2)),
            Some(10.0)
        );
        assert_eq!(fallback.tokens_per_second(Duration::ZERO), None);
    }
}
