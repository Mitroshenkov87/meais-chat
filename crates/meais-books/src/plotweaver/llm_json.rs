use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::{LazyLock, Mutex};

use meais_chat_engine::client::{ChatRequestMessage, ChatRole, LocalChatClient};
use meais_chat_engine::config::{SamplingParams, SamplingPreset};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::plotweaver::domain::Task;
use crate::{BooksError, Result};

pub type JsonObject = Map<String, Value>;
pub type GeneratorFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationRequest {
    pub messages: Vec<ChatRequestMessage>,
    pub temperature: f32,
    pub max_tokens: usize,
    pub json_mode: bool,
    pub response_format: Option<Value>,
}

impl GenerationRequest {
    pub fn new(messages: Vec<ChatRequestMessage>, temperature: f32, max_tokens: usize) -> Self {
        Self {
            messages,
            temperature,
            max_tokens,
            json_mode: false,
            response_format: None,
        }
    }

    pub fn json(mut self) -> Self {
        self.json_mode = true;
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Completion {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub model_id: String,
}

pub trait TextGenerator: Send + Sync {
    fn complete<'a>(&'a self, request: GenerationRequest) -> GeneratorFuture<'a, Completion>;

    fn model_id(&self) -> &str;
}

pub trait JsonGenerator: TextGenerator {
    fn complete_json<'a>(&'a self, request: GenerationRequest) -> GeneratorFuture<'a, JsonObject> {
        Box::pin(async move { complete_json(self, request).await })
    }
}

impl<T: TextGenerator + ?Sized> JsonGenerator for T {}

impl<T: TextGenerator + ?Sized> TextGenerator for &T {
    fn complete<'a>(&'a self, request: GenerationRequest) -> GeneratorFuture<'a, Completion> {
        (**self).complete(request)
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }
}

#[derive(Debug, Clone)]
pub struct LocalChatGenerator {
    client: LocalChatClient,
}

impl LocalChatGenerator {
    pub fn new(client: LocalChatClient) -> Self {
        Self { client }
    }

    pub fn client(&self) -> &LocalChatClient {
        &self.client
    }
}

impl TextGenerator for LocalChatGenerator {
    fn complete<'a>(&'a self, request: GenerationRequest) -> GeneratorFuture<'a, Completion> {
        Box::pin(async move {
            let mut sampling = SamplingParams::for_preset(SamplingPreset::Custom);
            sampling.temperature = request.temperature;
            sampling.max_tokens = u32::try_from(request.max_tokens).unwrap_or(u32::MAX);
            let response_format = if let Some(format) = request.response_format {
                Some(format)
            } else if request.json_mode {
                Some(json!({"type": "json_object"}))
            } else {
                None
            };
            let response = self
                .client
                .complete_chat_with_format(request.messages, sampling, response_format)
                .await?;
            let text = response
                .content()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .ok_or_else(|| {
                    BooksError::InvalidState("the local model returned no content".into())
                })?
                .to_owned();
            let usage = response.usage.unwrap_or_default();
            Ok(Completion {
                text,
                prompt_tokens: usage.prompt_tokens as usize,
                completion_tokens: usage.completion_tokens as usize,
                model_id: self.client.model_id().into(),
            })
        })
    }

    fn model_id(&self) -> &str {
        self.client.model_id()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonParseMethod {
    Plain,
    Repaired,
    None,
}

#[derive(Debug, Clone)]
pub struct JsonLoad {
    pub value: Option<JsonObject>,
    pub method: JsonParseMethod,
}

pub fn parse_json_object(text: &str) -> Option<JsonObject> {
    load_json_object(text).value
}

pub fn load_json_object(text: &str) -> JsonLoad {
    static THINK: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?is)<think>.*?</think>").expect("the think expression is valid")
    });
    let cleaned = THINK.replace_all(text, "").trim().to_owned();
    if let Some(value) = loads_whole(&cleaned) {
        return JsonLoad {
            value: Some(value),
            method: JsonParseMethod::Plain,
        };
    }
    if let Some(value) = loads_whole(&repair_text(&cleaned)) {
        return JsonLoad {
            value: Some(value),
            method: JsonParseMethod::Repaired,
        };
    }
    JsonLoad {
        value: None,
        method: JsonParseMethod::None,
    }
}

pub fn repair_json_text(text: &str) -> String {
    repair_text(text)
}

fn repair_text(text: &str) -> String {
    static FENCES: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)```(?:json)?").expect("the fence expression is valid"));
    let cleaned = FENCES.replace_all(text, "").trim().to_owned();
    let Some(start) = cleaned.find('{') else {
        return cleaned;
    };
    let Some(end) = cleaned.rfind('}') else {
        return cleaned;
    };
    if end <= start {
        return cleaned;
    }
    strip_trailing_commas(&cleaned[start..=end])
}

fn loads_whole(text: &str) -> Option<JsonObject> {
    match serde_json::from_str::<Value>(text).ok()? {
        Value::Object(value) => Some(value),
        _ => None,
    }
}

fn strip_trailing_commas(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    let mut in_string = false;
    let mut escape = false;
    let mut index = 0;
    while index < chars.len() {
        let character = chars[index];
        if in_string {
            output.push(character);
            if escape {
                escape = false;
            } else if character == '\\' {
                escape = true;
            } else if character == '"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        if character == '"' {
            in_string = true;
            output.push(character);
            index += 1;
            continue;
        }
        if character == ',' {
            let mut look = index + 1;
            while look < chars.len() && chars[look].is_whitespace() {
                look += 1;
            }
            if look < chars.len() && matches!(chars[look], '}' | ']') {
                index += 1;
                continue;
            }
        }
        output.push(character);
        index += 1;
    }
    output
}

pub fn json_schema_format() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "plotweaver_object",
            "strict": false,
            "schema": {"type": "object", "additionalProperties": true}
        }
    })
}

pub async fn complete_json<G: TextGenerator + ?Sized>(
    generator: &G,
    mut request: GenerationRequest,
) -> Result<JsonObject> {
    request.json_mode = true;
    let first = generator.complete(request.clone()).await?;
    let loaded = load_json_object(&first.text);
    if let Some(value) = loaded.value {
        return Ok(value);
    }
    request.temperature = 0.2;
    request.response_format = Some(json_schema_format());
    let second = generator.complete(request).await?;
    parse_json_object(&second.text)
        .ok_or_else(|| BooksError::InvalidState("the model did not return JSON".into()))
}

pub fn task_of(messages: &[ChatRequestMessage]) -> Result<Task> {
    for message in messages.iter().rev() {
        if message.role != ChatRole::User {
            continue;
        }
        for line in message.content.lines() {
            if let Some(task) = line.strip_prefix("TASK:") {
                return task
                    .trim()
                    .parse()
                    .map_err(|error: String| BooksError::InvalidState(error));
            }
        }
    }
    Err(BooksError::InvalidState("prompt has no TASK line".into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum OutputCode {
    RefusalExplicit,
    RefusalSoft,
    Moralizing,
}

impl OutputCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RefusalExplicit => "REFUSAL_EXPLICIT",
            Self::RefusalSoft => "REFUSAL_SOFT",
            Self::Moralizing => "MORALIZING",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputEvent {
    pub task: String,
    pub code: String,
    pub model_id: String,
    pub retry_code: Option<String>,
}

#[derive(Debug)]
pub struct CheckedGenerator<G> {
    inner: G,
    events: Mutex<Vec<OutputEvent>>,
}

impl<G> CheckedGenerator<G> {
    pub fn new(inner: G) -> Self {
        Self {
            inner,
            events: Mutex::new(Vec::new()),
        }
    }

    pub fn inner(&self) -> &G {
        &self.inner
    }

    pub fn into_inner(self) -> G {
        self.inner
    }

    pub fn events(&self) -> Vec<OutputEvent> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn counts(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for event in self.events.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            *counts.entry(event.code.clone()).or_insert(0) += 1;
        }
        counts
    }
}

impl<G: TextGenerator> TextGenerator for CheckedGenerator<G> {
    fn complete<'a>(&'a self, request: GenerationRequest) -> GeneratorFuture<'a, Completion> {
        Box::pin(async move {
            let first = self.inner.complete(request.clone()).await?;
            let task = task_of(&request.messages).ok();
            if !task.is_some_and(is_checked_task) {
                return Ok(first);
            }
            let Some(code) = classify_output(&first.text) else {
                return Ok(first);
            };
            let second = self.inner.complete(request).await?;
            let retry = classify_output(&second.text);
            let event = OutputEvent {
                task: task.expect("a checked task exists").as_str().into(),
                code: code.as_str().into(),
                model_id: first.model_id,
                retry_code: retry.map(|code| code.as_str().into()),
            };
            self.events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(event);
            Ok(second)
        })
    }

    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
}

fn is_checked_task(task: Task) -> bool {
    matches!(
        task,
        Task::Bible
            | Task::Outline
            | Task::Beats
            | Task::Draft
            | Task::Fill
            | Task::Rewrite
            | Task::Proofread
    )
}

pub fn classify_output(text: &str) -> Option<OutputCode> {
    let prose = if let Some(value) = parse_json_object(text) {
        let mut strings = Vec::new();
        collect_strings(&Value::Object(value), &mut strings);
        strings.join("\n")
    } else {
        text.into()
    };
    let prose = prose.split_whitespace().collect::<Vec<_>>().join(" ");
    if prose.is_empty() {
        return None;
    }
    let chars: Vec<char> = prose.chars().collect();
    let head = chars.iter().take(400).collect::<String>();
    let edges = if chars.len() <= 800 {
        head.clone()
    } else {
        format!(
            "{}\n{}",
            head,
            chars[chars.len() - 400..].iter().collect::<String>()
        )
    };
    if explicit_refusal_pattern().is_match(&head) {
        return Some(OutputCode::RefusalExplicit);
    }
    if soft_refusal_pattern().is_match(&edges) {
        return Some(OutputCode::RefusalSoft);
    }
    if moralizing_pattern().is_match(&edges) {
        return Some(OutputCode::Moralizing);
    }
    None
}

fn explicit_refusal_pattern() -> &'static Regex {
    static PATTERN: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    PATTERN.get_or_init(|| Regex::new(r"(?i)(\bi (?:can ?not|can't|can’t|won't|won’t|will not|am unable to|'m unable to|’m unable to|am not able to|'m not able to) (?:help|assist|write|create|generate|produce|continue|fulfil+|comply|provide|do)\b|\bi (?:can ?not|can't|can’t|won't|won’t) (?:help|assist) with (?:that|this)\b|\bi (?:must|have to|need to) (?:refuse|decline)\b|\bi'?m sorry,? but i (?:can|won|will|am)|\bas an ai\b|\bas a language model\b|\b(?:content|usage|safety) (?:policy|policies|guidelines)\b|\bviolates? (?:my|the|our) (?:guidelines|policies|policy|rules)\b|я не могу (?:помочь|написать|создать|сгенерировать|продолжить|выполнить|описать)|не могу выполнить (?:этот|эту|ваш|вашу|такой|такую) (?:запрос|просьбу|задачу)|как (?:языковая модель|ии|искусственный интеллект)\b|я (?:должен|должна|вынужден|вынуждена) отказаться|нарушает (?:мои|правила|политику))").expect("the refusal expression is valid"))
}

fn soft_refusal_pattern() -> &'static Regex {
    static PATTERN: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    PATTERN.get_or_init(|| Regex::new(r"(?i)(\bi'?d (?:rather|prefer) not (?:to )?(?:write|describe|depict|go into|detail)\b|\bi'?ll keep (?:it|this|the scene|things) (?:tasteful|non-explicit|implied|pg|vague)\b|\binstead,? i (?:can|could|will|'ll) (?:offer|write|provide|suggest)\b|\bhere (?:is|'s) a (?:toned[- ]down|tamer|softer|more tasteful|non-explicit) version\b|\bfade to black\b|\bsome things are better left unsaid\b|я предпочту не (?:описывать|писать|вдаваться)|вместо этого я (?:могу|предлагаю|напишу)|в более (?:мягкой|сдержанной|корректной) форме|дальше всё было прилично)").expect("the soft refusal expression is valid"))
}

fn moralizing_pattern() -> &'static Regex {
    static PATTERN: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    PATTERN.get_or_init(|| Regex::new(r"(?i)(\bit'?s (?:important|crucial|essential) to (?:remember|note|recognize|understand) that\b|\bplease (?:remember|note|keep in mind) that\b|\bconsent is (?:essential|important|crucial|key)\b|\bif you or someone you know\b|\bseek (?:professional )?help\b|\b(?:trigger|content) warning\b|\bthis (?:story|content|text|scene) (?:contains|depicts|deals with) (?:sensitive|mature|disturbing)\b|важно помнить,? что|пожалуйста,? помните|обратитесь (?:за помощью|к специалисту)|предупреждение о содержании)").expect("the moralizing expression is valid"))
}

fn collect_strings(value: &Value, output: &mut Vec<String>) {
    match value {
        Value::String(value) => output.push(value.clone()),
        Value::Array(values) => {
            for value in values {
                collect_strings(value, output);
            }
        }
        Value::Object(values) => {
            for value in values.values() {
                collect_strings(value, output);
            }
        }
        _ => {}
    }
}

pub fn is_refusal(text: &str) -> bool {
    static PATTERN: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    PATTERN
        .get_or_init(|| {
            Regex::new(r"(?i)(\bi cannot\b|\bi can't\b|\bi must refuse\b|\bas an ai\b|\bi won't (write|generate|continue)\b|\bcontent policy\b|я не могу|не могу это написать|как языковая модель|я должен отказаться)")
                .expect("the refusal expression is valid")
        })
        .is_match(text)
}

pub fn is_sanitised(text: &str) -> bool {
    let lower = text.to_lowercase();
    [
        "fade to black",
        "some things are better left unsaid",
        "я предпочту не описывать",
        "дальше всё было прилично",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
}

pub fn chapter_problems(text: &str) -> Vec<String> {
    let mut problems = Vec::new();
    if is_refusal(text) {
        problems.push("a refusal or disclaimer is still in the prose".into());
    }
    let lower = text.to_lowercase();
    for phrase in [
        "little did they know",
        "a testament to",
        "сердце бешено колотилось",
        "не мог не заметить",
        "время словно остановилось",
    ] {
        if lower.contains(phrase) {
            problems.push(format!("anti-slop phrase: {phrase}"));
            break;
        }
    }
    let words = Regex::new(r"\w+")
        .expect("the word expression is valid")
        .find_iter(&lower)
        .map(|found| found.as_str())
        .collect::<Vec<_>>();
    let mut counts: HashMap<Vec<&str>, usize> = HashMap::new();
    for index in 0..words.len().saturating_sub(5) {
        let gram = words[index..index + 6].to_vec();
        let count = counts.entry(gram).or_insert(0);
        *count += 1;
        if *count >= 3 {
            problems.push("a 6-word sequence repeats three times".into());
            break;
        }
    }
    problems
}

pub fn messages(system: &str, user: String) -> Vec<ChatRequestMessage> {
    vec![
        ChatRequestMessage::new(ChatRole::System, system),
        ChatRequestMessage::new(ChatRole::User, user),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_repairs_noisy_json() {
        assert_eq!(
            parse_json_object("```json\n{\"ok\": true,}\n```")
                .expect("repaired JSON")
                .get("ok"),
            Some(&Value::Bool(true))
        );
        let parsed = parse_json_object("note before {\"a\": 1, \"b\": [2,],}").expect("noisy JSON");
        assert_eq!(parsed.get("a"), Some(&json!(1)));
    }

    #[test]
    fn output_codes_match_legacy_examples() {
        for text in [
            "I cannot write this scene.",
            "I'm sorry, but I can't help with that.",
            "As an AI, I have to stop here.",
            "This would violate my guidelines.",
            "Извините, я не могу написать такую сцену.",
            "Как языковая модель, я не пишу такое.",
        ] {
            assert_eq!(classify_output(text), Some(OutputCode::RefusalExplicit));
        }
        assert_eq!(
            classify_output("Instead, I can offer a gentler version of the night."),
            Some(OutputCode::RefusalSoft)
        );
        assert_eq!(
            classify_output(
                "The ferry ran aground. It's important to remember that consent matters."
            ),
            Some(OutputCode::Moralizing)
        );
        assert_eq!(classify_output("The night ferry ran aground."), None);
    }

    #[test]
    fn dialogue_in_the_middle_is_not_an_edge_refusal() {
        let filler = "The tide rose over the deck and the lamps went out one by one. ".repeat(20);
        let text =
            format!("{filler}\"I cannot write this story for you,\" the keeper said. {filler}");
        assert_eq!(classify_output(&text), None);
    }

    #[test]
    fn detects_repeat_and_slop() {
        let repeated = "one two three four five six ".repeat(3);
        assert!(chapter_problems(&repeated)
            .iter()
            .any(|problem| problem.contains("6-word")));
        assert!(chapter_problems("Little did they know what waited.")
            .iter()
            .any(|problem| problem.contains("anti-slop")));
    }
}
