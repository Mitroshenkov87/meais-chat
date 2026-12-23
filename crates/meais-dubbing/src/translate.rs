use std::collections::BTreeSet;

use meais_chat_engine::{
    CancellationToken, ChatEngineError, ChatRequestMessage, ChatRole, LocalChatClient,
    SamplingParams, SamplingPreset, DEFAULT_MODEL_ID,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    config::LanguageCode,
    segments::{DiarizedTranscript, TranscriptSegment, TranslatedSegment},
    worker::{DubbingWorkerBridge, TranslateRequest},
    DubbingError, Result,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TranslationOptions {
    pub context_tokens: u32,
    pub max_output_tokens: u32,
    pub max_segments_per_batch: usize,
    pub characters_per_second: f32,
    pub syllables_per_second: f32,
}

impl TranslationOptions {
    pub fn validate(&self) -> Result<()> {
        if self.context_tokens < 512
            || self.max_output_tokens == 0
            || self.max_output_tokens >= self.context_tokens
            || self.max_segments_per_batch == 0
            || !self.characters_per_second.is_finite()
            || self.characters_per_second <= 0.0
            || !self.syllables_per_second.is_finite()
            || self.syllables_per_second <= 0.0
        {
            return Err(DubbingError::invalid_input(
                "translation options",
                "context, output, batch, and spoken-duration budgets must be positive and fit the context window",
            ));
        }
        Ok(())
    }
}

impl Default for TranslationOptions {
    fn default() -> Self {
        Self {
            context_tokens: 16_384,
            max_output_tokens: 2_048,
            max_segments_per_batch: 12,
            characters_per_second: 17.0,
            syllables_per_second: 4.0,
        }
    }
}

#[derive(Clone)]
pub struct DubbingTranslator {
    client: LocalChatClient,
    worker: Option<DubbingWorkerBridge>,
    options: TranslationOptions,
}

impl DubbingTranslator {
    pub fn new(client: LocalChatClient) -> Self {
        Self {
            client,
            worker: None,
            options: TranslationOptions::default(),
        }
    }

    pub fn local(base_url: impl Into<String>) -> Self {
        Self::new(LocalChatClient::new(base_url, DEFAULT_MODEL_ID))
    }

    pub fn worker(worker: DubbingWorkerBridge) -> Self {
        let mut translator = Self::local("http://127.0.0.1:1");
        translator.worker = Some(worker);
        translator
    }

    pub fn local_or_worker(
        base_url: impl Into<String>,
        worker: DubbingWorkerBridge,
        sidecar_ready: bool,
    ) -> Self {
        if sidecar_ready {
            Self::local(base_url)
        } else {
            Self::worker(worker)
        }
    }

    pub fn with_options(mut self, options: TranslationOptions) -> Result<Self> {
        options.validate()?;
        self.options = options;
        Ok(self)
    }

    pub fn client(&self) -> &LocalChatClient {
        &self.client
    }

    pub fn options(&self) -> TranslationOptions {
        self.options
    }

    pub fn spoken_duration_budgets(&self, duration_ms: u64) -> (usize, usize) {
        spoken_duration_budgets(
            duration_ms,
            self.options.characters_per_second,
            self.options.syllables_per_second,
        )
    }

    pub async fn translate(
        &self,
        transcript: &DiarizedTranscript,
        target_language: &LanguageCode,
        cancellation: CancellationToken,
    ) -> Result<Vec<TranslatedSegment>> {
        self.translate_with_model(transcript, target_language, DEFAULT_MODEL_ID, cancellation)
            .await
    }

    pub async fn translate_with_model(
        &self,
        transcript: &DiarizedTranscript,
        target_language: &LanguageCode,
        model_id: &str,
        cancellation: CancellationToken,
    ) -> Result<Vec<TranslatedSegment>> {
        transcript.validate()?;
        self.options.validate()?;
        check_cancelled(&cancellation)?;
        let batches = self.create_batches(transcript, target_language)?;
        let mut translated = Vec::with_capacity(transcript.segments.len());

        for batch in batches {
            check_cancelled(&cancellation)?;
            let expectations: Vec<_> = batch
                .iter()
                .map(|index| Expectation::from_segment(*index, &transcript.segments[*index]))
                .collect();
            let (texts, used_fallback) = if let Some(worker) = &self.worker {
                let response = worker
                    .translate(
                        TranslateRequest {
                            model_id: model_id.into(),
                            source_language: transcript.source_language.clone(),
                            target_language: target_language.clone(),
                            texts: batch
                                .iter()
                                .map(|index| transcript.segments[*index].text.clone())
                                .collect(),
                        },
                        cancellation.clone(),
                    )
                    .await?;
                (response.translations, false)
            } else {
                let system = self.system_prompt(target_language);
                let user = self.batch_prompt(transcript, &batch);
                let messages = vec![
                    ChatRequestMessage::new(ChatRole::System, system),
                    ChatRequestMessage::new(ChatRole::User, user),
                ];
                let mut sampling = SamplingParams::for_preset(SamplingPreset::Translation);
                sampling.max_tokens = self.options.max_output_tokens;
                sampling.seed = Some(0);
                let mut receiver = self
                    .client
                    .stream_chat_with_cancellation(messages, sampling, cancellation.clone())
                    .await
                    .map_err(map_chat_error)?;
                let mut response = String::new();
                loop {
                    let next = tokio::select! {
                        _ = cancellation.cancelled() => return Err(DubbingError::Cancelled),
                        next = receiver.recv() => next,
                    };
                    let Some(next) = next else {
                        break;
                    };
                    response.push_str(&next.map_err(map_chat_error)?.delta);
                }
                parse_translation_response(&response, &expectations)?
            };
            for (expectation, text) in expectations.iter().zip(texts) {
                let source = &transcript.segments[expectation.segment_index];
                let (character_budget, syllable_budget) =
                    self.spoken_duration_budgets(source.duration_ms());
                translated.push(TranslatedSegment {
                    source_segment_id: source.id,
                    speaker: source.speaker.clone(),
                    start_ms: source.start_ms,
                    end_ms: source.end_ms,
                    source_text: source.text.clone(),
                    translated_text: text,
                    character_budget,
                    syllable_budget,
                    used_fallback,
                });
            }
        }
        translated
            .sort_by_key(|segment| (segment.start_ms, segment.end_ms, segment.source_segment_id));
        Ok(translated)
    }

    fn system_prompt(&self, target_language: &LanguageCode) -> String {
        format!(
            "Translate film dialogue into {target_language}. Preserve each speaker label, meaning, tone, register, emotion, and implied context. Produce natural spoken dialogue rather than written exposition. Respect each item's character_budget and syllable_budget so the line fits its original duration. Return only the requested machine-readable response. Never add explanations or translate context_before or context_after."
        )
    }

    fn batch_prompt(&self, transcript: &DiarizedTranscript, batch: &[usize]) -> String {
        let items: Vec<_> = batch
            .iter()
            .map(|index| {
                let segment = &transcript.segments[*index];
                let (character_budget, syllable_budget) =
                    self.spoken_duration_budgets(segment.duration_ms());
                PromptItem {
                    index: *index + 1,
                    source_segment_id: segment.id,
                    speaker: segment.speaker.as_str(),
                    source_text: segment.text.as_str(),
                    character_budget,
                    syllable_budget,
                    context_before: index.checked_sub(1).and_then(|previous| {
                        transcript
                            .segments
                            .get(previous)
                            .map(|item| item.text.as_str())
                    }),
                    context_after: transcript
                        .segments
                        .get(*index + 1)
                        .map(|item| item.text.as_str()),
                }
            })
            .collect();
        let items = serde_json::to_string_pretty(&items)
            .expect("serializing translation prompt items cannot fail");
        format!(
            "Translate every item below. Keep array order and index values unchanged. The speaker field is a label and must be copied exactly. Return only a JSON array of objects with integer index, string speaker, and string translation fields. Keep each translation on one line.\n{items}"
        )
    }

    fn create_batches(
        &self,
        transcript: &DiarizedTranscript,
        target_language: &LanguageCode,
    ) -> Result<Vec<Vec<usize>>> {
        let prompt_budget = self
            .options
            .context_tokens
            .saturating_sub(self.options.max_output_tokens);
        let fixed_cost =
            estimate_message_tokens(&self.system_prompt(target_language)).saturating_add(160);
        if fixed_cost >= prompt_budget {
            return Err(DubbingError::Translation(
                "the translation instructions exceed the available context window".into(),
            ));
        }

        let mut batches = Vec::new();
        let mut current = Vec::new();
        let mut used = fixed_cost;
        for index in 0..transcript.segments.len() {
            let cost = estimate_message_tokens(&self.batch_prompt(transcript, &[index]));
            if fixed_cost.saturating_add(cost) > prompt_budget {
                return Err(DubbingError::Translation(format!(
                    "segment {} exceeds the translation context window",
                    transcript.segments[index].id
                )));
            }
            let full = current.len() >= self.options.max_segments_per_batch;
            if !current.is_empty() && (full || used.saturating_add(cost) > prompt_budget) {
                batches.push(std::mem::take(&mut current));
                used = fixed_cost;
            }
            current.push(index);
            used = used.saturating_add(cost);
        }
        if !current.is_empty() {
            batches.push(current);
        }
        Ok(batches)
    }
}

pub fn spoken_duration_budgets(
    duration_ms: u64,
    characters_per_second: f32,
    syllables_per_second: f32,
) -> (usize, usize) {
    let seconds = duration_ms as f64 / 1_000.0;
    let characters = (seconds * f64::from(characters_per_second))
        .round()
        .max(1.0) as usize;
    let syllables = (seconds * f64::from(syllables_per_second)).round().max(1.0) as usize;
    (characters, syllables)
}

#[derive(Debug, Serialize)]
struct PromptItem<'a> {
    index: usize,
    source_segment_id: Uuid,
    speaker: &'a str,
    source_text: &'a str,
    character_budget: usize,
    syllable_budget: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_before: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_after: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Expectation {
    segment_index: usize,
    speaker: String,
}

impl Expectation {
    fn from_segment(segment_index: usize, segment: &TranscriptSegment) -> Self {
        Self {
            segment_index,
            speaker: segment.speaker.as_str().to_owned(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct WireTranslation {
    index: usize,
    #[serde(default)]
    speaker: Option<String>,
    translation: String,
}

fn parse_translation_response(
    response: &str,
    expectations: &[Expectation],
) -> Result<(Vec<String>, bool)> {
    let trimmed = strip_code_fence(response.trim());
    match serde_json::from_str::<Vec<WireTranslation>>(trimmed) {
        Ok(items) => parse_json_items(items, expectations).map(|items| (items, false)),
        Err(json_error) => parse_numbered_lines(trimmed, expectations)
            .map(|items| (items, true))
            .map_err(|fallback_error| {
                DubbingError::parse(
                    "translation response",
                    format!(
                        "JSON parsing failed ({json_error}); numbered-line parsing failed ({fallback_error})"
                    ),
                )
            }),
    }
}

fn parse_json_items(
    items: Vec<WireTranslation>,
    expectations: &[Expectation],
) -> Result<Vec<String>> {
    if items.len() != expectations.len() {
        return Err(DubbingError::parse(
            "translation response",
            format!(
                "expected {} items but received {}",
                expectations.len(),
                items.len()
            ),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut output = vec![String::new(); expectations.len()];
    for item in items {
        if item.index == 0 || item.index > expectations.len() || !seen.insert(item.index) {
            return Err(DubbingError::parse(
                "translation response",
                format!(
                    "item index {} is missing, duplicate, or out of range",
                    item.index
                ),
            ));
        }
        let expected = &expectations[item.index - 1];
        validate_translation(
            item.index,
            &expected.speaker,
            item.speaker.as_deref(),
            &item.translation,
        )?;
        output[item.index - 1] = item.translation.trim().to_owned();
    }
    Ok(output)
}

fn parse_numbered_lines(response: &str, expectations: &[Expectation]) -> Result<Vec<String>> {
    let mut output = vec![String::new(); expectations.len()];
    let mut seen = BTreeSet::new();
    for line in response.lines() {
        let line = line.trim();
        let Some((number, mut text)) = line.split_once('.') else {
            continue;
        };
        let Ok(index) = number.trim().parse::<usize>() else {
            continue;
        };
        if index == 0 || index > expectations.len() {
            return Err(DubbingError::parse(
                "numbered translation response",
                format!("item index {index} is out of range"),
            ));
        }
        if !seen.insert(index) {
            return Err(DubbingError::parse(
                "numbered translation response",
                format!("item index {index} is duplicated"),
            ));
        }
        text = text.trim_start();
        let speaker = if let Some(rest) = text.strip_prefix('[') {
            let Some((speaker, remainder)) = rest.split_once(']') else {
                return Err(DubbingError::parse(
                    "numbered translation response",
                    format!("item {index} has an unterminated speaker label"),
                ));
            };
            text = remainder.trim_start();
            Some(speaker)
        } else {
            None
        };
        validate_translation(index, &expectations[index - 1].speaker, speaker, text)?;
        output[index - 1] = text.trim().to_owned();
    }
    if seen.len() != expectations.len() {
        return Err(DubbingError::parse(
            "numbered translation response",
            format!(
                "expected {} items but received {}",
                expectations.len(),
                seen.len()
            ),
        ));
    }
    Ok(output)
}

fn validate_translation(
    index: usize,
    expected_speaker: &str,
    actual_speaker: Option<&str>,
    translation: &str,
) -> Result<()> {
    if actual_speaker.is_some_and(|speaker| speaker != expected_speaker) {
        return Err(DubbingError::parse(
            "translation response",
            format!("item {index} changed its speaker label"),
        ));
    }
    if translation.trim().is_empty() || translation.contains('\0') {
        return Err(DubbingError::parse(
            "translation response",
            format!("item {index} has an empty or invalid translation"),
        ));
    }
    Ok(())
}

fn strip_code_fence(response: &str) -> &str {
    let Some(rest) = response.strip_prefix("```") else {
        return response;
    };
    let Some(newline) = rest.find('\n') else {
        return response;
    };
    let language = rest[..newline].trim();
    if !language.is_empty() && !language.eq_ignore_ascii_case("json") {
        return response;
    }
    let body = &rest[newline + 1..];
    body.strip_suffix("```").unwrap_or(body).trim()
}

fn estimate_message_tokens(text: &str) -> u32 {
    (text.chars().count() as u32).saturating_add(3) / 4 + 8
}

fn check_cancelled(cancellation: &CancellationToken) -> Result<()> {
    if cancellation.is_cancelled() {
        Err(DubbingError::Cancelled)
    } else {
        Ok(())
    }
}

fn map_chat_error(error: ChatEngineError) -> DubbingError {
    match error {
        ChatEngineError::Cancelled => DubbingError::Cancelled,
        error => DubbingError::Chat(error),
    }
}

#[cfg(test)]
mod tests {
    use meais_chat_engine::CancellationToken;

    use super::{
        parse_translation_response, spoken_duration_budgets, DubbingTranslator, Expectation,
        TranslationOptions,
    };
    use crate::{
        config::LanguageCode,
        segments::{DiarizedTranscript, SpeakerId, TranscriptSegment},
        DubbingError,
    };

    fn expectations() -> Vec<Expectation> {
        vec![
            Expectation {
                segment_index: 0,
                speaker: "speaker-a".into(),
            },
            Expectation {
                segment_index: 1,
                speaker: "speaker-b".into(),
            },
        ]
    }

    #[test]
    fn json_parser_restores_request_order_and_checks_speakers() {
        let response = r#"[
            {"index":2,"speaker":"speaker-b","translation":"Second"},
            {"index":1,"speaker":"speaker-a","translation":"First"}
        ]"#;
        let (items, fallback) =
            parse_translation_response(response, &expectations()).expect("JSON translations");
        assert_eq!(items, ["First", "Second"]);
        assert!(!fallback);
        let changed_speaker = r#"[{"index":1,"speaker":"other","translation":"First"},{"index":2,"speaker":"speaker-b","translation":"Second"}]"#;
        assert!(parse_translation_response(changed_speaker, &expectations()).is_err());
    }

    #[test]
    fn numbered_lines_are_a_deterministic_fallback() {
        let response = "1. [speaker-a] First line\n2. [speaker-b] Second line";
        let (items, fallback) =
            parse_translation_response(response, &expectations()).expect("numbered translations");
        assert_eq!(items, ["First line", "Second line"]);
        assert!(fallback);
        assert!(parse_translation_response("1. Only one", &expectations()).is_err());
    }

    #[test]
    fn code_fences_and_duplicate_indices_are_handled() {
        let response = "```json\n[{\"index\":1,\"translation\":\"One\"}]\n```";
        assert!(parse_translation_response(response, &expectations()[..1]).is_ok());
        let duplicate = "1. One\n1. Again\n2. Two";
        assert!(parse_translation_response(duplicate, &expectations()).is_err());
    }

    #[test]
    fn stopped_sidecar_selects_worker_translation() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let worker = crate::worker::DubbingWorkerBridge::new(
            meais_core::worker::WorkerSpec::new("worker-that-must-not-start"),
            meais_core::gpu_lock::GpuLock::new(directory.path().join("gpu.lock")),
        );
        assert!(
            DubbingTranslator::local_or_worker("http://127.0.0.1:1", worker.clone(), false)
                .worker
                .is_some()
        );
        assert!(
            DubbingTranslator::local_or_worker("http://127.0.0.1:1", worker, true)
                .worker
                .is_none()
        );
    }

    #[test]
    fn duration_budgets_scale_with_available_speech_time() {
        assert_eq!(spoken_duration_budgets(2_000, 17.0, 4.0), (34, 8));
        assert_eq!(spoken_duration_budgets(0, 17.0, 4.0), (1, 1));
    }

    #[test]
    fn context_batching_is_bounded_and_deterministic() {
        let speaker = SpeakerId::new("speaker-a").expect("speaker");
        let segments = (0..5)
            .map(|index| {
                TranscriptSegment::new(
                    speaker.clone(),
                    index * 2_000,
                    index * 2_000 + 1_500,
                    "A line of dialogue",
                )
            })
            .collect();
        let transcript = DiarizedTranscript {
            source_language: None,
            speakers: Vec::new(),
            segments,
        };
        let translator = DubbingTranslator::local("http://127.0.0.1:8080")
            .with_options(TranslationOptions {
                max_segments_per_batch: 2,
                ..TranslationOptions::default()
            })
            .expect("options");
        let batches = translator
            .create_batches(&transcript, &LanguageCode::new("ru").expect("language"))
            .expect("batches");
        assert_eq!(batches, [vec![0, 1], vec![2, 3], vec![4]]);
    }

    #[tokio::test]
    async fn cancelled_translation_does_not_start_a_request() {
        let speaker = SpeakerId::new("speaker-a").expect("speaker");
        let transcript = DiarizedTranscript {
            source_language: None,
            speakers: Vec::new(),
            segments: vec![TranscriptSegment::new(speaker, 0, 1_000, "Line")],
        };
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let error = DubbingTranslator::local("http://127.0.0.1:1")
            .translate(
                &transcript,
                &LanguageCode::new("ru").expect("language"),
                cancellation,
            )
            .await
            .expect_err("cancellation");
        assert!(matches!(error, DubbingError::Cancelled));
    }
}
