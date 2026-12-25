//! Local, bounded pre-narration text preparation.
//!
//! The sidecar is stopped before this module returns to its TTS caller. Failed chunks
//! retain their original text and are reported instead of silently disappearing.

use std::future::Future;
use std::pin::Pin;

use meais_chat_engine::{
    ChatRequestMessage, ChatRole, LlamaSidecar, LocalChatClient, SamplingParams, SidecarConfig,
    DEFAULT_MODEL_ID,
};
use meais_core::{gpu_lock::GpuLockGuard, MeaisPaths};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    audiobook::{
        chunking::{self, split_paragraphs},
        model::{Chapter, NarrationStatus},
    },
    BooksError, Result,
};

const DEFAULT_MAX_CHUNK_CHARS: usize = 2_400;
const MAX_OUTPUT_TOKENS: u32 = 8_192;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextPrepOptions {
    /// An ISO language code such as `en` or `ru`, or `None` for model-side detection.
    pub source_lang: Option<String>,
    pub target_lang: String,
    /// Explicitly request translation; differing declared languages also enable it.
    pub translate: bool,
    pub clean_formatting: bool,
    pub prepare_narration_markup: bool,
    /// Unicode scalar values per request, including stored paragraph separators.
    pub max_chunk_chars: usize,
    pub model_id: String,
}

impl Default for TextPrepOptions {
    fn default() -> Self {
        Self {
            source_lang: None,
            target_lang: "ru".into(),
            translate: false,
            clean_formatting: true,
            prepare_narration_markup: true,
            max_chunk_chars: DEFAULT_MAX_CHUNK_CHARS,
            model_id: DEFAULT_MODEL_ID.to_owned(),
        }
    }
}

impl TextPrepOptions {
    fn validate(&self) -> Result<()> {
        if self.max_chunk_chars == 0 {
            return Err(BooksError::invalid_input(
                "text preparation options",
                "max_chunk_chars must be at least one",
            ));
        }
        if self.target_lang.trim().is_empty() {
            return Err(BooksError::invalid_input(
                "text preparation options",
                "target_lang must not be empty",
            ));
        }
        if self.model_id.trim().is_empty() {
            return Err(BooksError::invalid_input(
                "text preparation options",
                "model_id must not be empty",
            ));
        }
        Ok(())
    }

    fn translation_enabled(&self) -> bool {
        self.translate
            || self
                .source_lang
                .as_deref()
                .is_some_and(|source| !source.trim().eq_ignore_ascii_case(self.target_lang.trim()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedChapter {
    pub id: Uuid,
    pub title: String,
    pub index: usize,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextPrepReport {
    pub chapters_processed: usize,
    pub chunks_processed: usize,
    /// Whether translation mode was requested, not whether wording actually changed.
    pub translated: bool,
    pub cleaned: bool,
    pub fallback_chunks: usize,
    pub warnings: Vec<String>,
}

pub type TextPrepFuture<'a> = Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>>;

/// An injectable local-LLM interface; unit tests never require a running server.
pub trait TextPrepLlmClient: Send + Sync {
    fn complete_text_prep<'a>(
        &'a self,
        system_prompt: &'a str,
        user_prompt: &'a str,
    ) -> TextPrepFuture<'a>;
}

impl TextPrepLlmClient for LocalChatClient {
    fn complete_text_prep<'a>(
        &'a self,
        system_prompt: &'a str,
        user_prompt: &'a str,
    ) -> TextPrepFuture<'a> {
        Box::pin(async move {
            let sampling = SamplingParams {
                temperature: 0.1,
                top_p: 0.9,
                top_k: 20,
                min_p: 0.0,
                repeat_penalty: 1.0,
                max_tokens: MAX_OUTPUT_TOKENS,
                stop_tokens: Vec::new(),
                seed: Some(0),
            };
            let response = self
                .complete_chat(
                    vec![
                        ChatRequestMessage::new(ChatRole::System, system_prompt),
                        ChatRequestMessage::new(ChatRole::User, user_prompt),
                    ],
                    sampling,
                )
                .await?;
            let content = response
                .content()
                .map(str::trim)
                .filter(|content| !content.is_empty())
                .ok_or_else(|| {
                    BooksError::InvalidState(
                        "the local text-preparation model returned no content".into(),
                    )
                })?;
            Ok(content.to_owned())
        })
    }
}

/// Split on paragraphs and existing sentence/abbreviation-aware boundaries.
/// Oversized words are the only content split without a natural boundary.
pub fn split_for_text_prep(text: &str, max_chunk_chars: usize) -> Vec<String> {
    let limit = max_chunk_chars.max(1);
    let mut output = Vec::new();
    let mut current = String::new();

    for paragraph in split_paragraphs(text) {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() {
            continue;
        }
        let mut pieces = Vec::new();
        if paragraph.chars().count() <= limit {
            pieces.push(paragraph.to_owned());
        } else {
            for sentence in chunking::split_sentences(paragraph) {
                if sentence.chars().count() <= limit {
                    pieces.push(sentence);
                } else {
                    pieces.extend(chunking::split_long_sentence(&sentence, limit));
                }
            }
        }
        for piece in pieces {
            if current.is_empty() {
                current = piece;
                continue;
            }
            let candidate_len = current.chars().count() + 2 + piece.chars().count();
            if candidate_len <= limit {
                current.push_str("\n\n");
                current.push_str(&piece);
            } else {
                output.push(std::mem::take(&mut current));
                current = piece;
            }
        }
    }
    if !current.is_empty() {
        output.push(current);
    }
    output
}

pub fn build_text_prep_messages(chunk: &str, options: &TextPrepOptions) -> Vec<ChatRequestMessage> {
    let source = options
        .source_lang
        .as_deref()
        .map(str::trim)
        .filter(|source| !source.is_empty())
        .unwrap_or("the language detected in the supplied text");
    let mut system = format!(
        "You prepare literary text for audiobook narration. Return only the prepared passage. Preserve every story event, fact, names, dialogue, tone, order, and literary content. Do not add commentary, summaries, headings, disclaimers, labels, quotation wrappers, or censorship. Source language: {source}. Target language: {}.",
        options.target_lang.trim()
    );
    if options.translation_enabled() {
        system.push_str(&format!(
            " Translate the complete passage into {} faithfully; never summarize or omit content",
            options.target_lang.trim()
        ));
        if options.source_lang.is_none() {
            system.push_str(", but keep a passage already in the target language in that language");
        }
        system.push('.');
    } else {
        system.push_str(" Keep the passage in its source language; do not translate it.");
    }
    if options.clean_formatting {
        system.push_str(" Repair OCR artifacts, repeated page headers and footers, stray page numbers, broken end-of-line hyphenation, line-wrapping, punctuation spacing, and only obvious typographical errors. Do not modernize the author's style or intentionally unusual spelling.");
    }
    if options.prepare_narration_markup {
        system.push_str(&format!(
            " Make the result natural for local TTS in {}: expand ambiguous abbreviations, initials where their pronunciation is unambiguous, and spoken numeric forms; normalize ellipses, quotation marks, dashes, and paragraph punctuation without changing meaning. Preserve existing explicit stress marks and never add stress-diaresis notation. Use plain-text sentences and blank lines only between paragraphs. The downstream stage handles text chunking, pauses, and Russian stress.",
            options.target_lang.trim()
        ));
    }
    if !options.clean_formatting && !options.prepare_narration_markup {
        system
            .push_str(" Preserve formatting and wording exactly except for requested translation.");
    }
    vec![
        ChatRequestMessage::new(ChatRole::System, system),
        ChatRequestMessage::new(ChatRole::User, chunk),
    ]
}

pub async fn prepare_text_with_client<C: TextPrepLlmClient + ?Sized>(
    text: &str,
    options: &TextPrepOptions,
    client: &C,
) -> Result<(String, TextPrepReport)> {
    options.validate()?;
    let mut prepared = Vec::new();
    let mut report = TextPrepReport {
        chapters_processed: 0,
        chunks_processed: 0,
        translated: options.translation_enabled(),
        cleaned: options.clean_formatting,
        fallback_chunks: 0,
        warnings: Vec::new(),
    };
    prepare_chunks(text, options, client, &mut prepared, &mut report, None).await;
    Ok((prepared.join("\n\n"), report))
}

pub async fn prepare_chapters_with_client<C: TextPrepLlmClient + ?Sized>(
    chapters: &[Chapter],
    options: &TextPrepOptions,
    client: &C,
) -> Result<(Vec<Chapter>, TextPrepReport)> {
    options.validate()?;
    let mut prepared_chapters = Vec::with_capacity(chapters.len());
    let mut report = TextPrepReport {
        chapters_processed: 0,
        chunks_processed: 0,
        translated: options.translation_enabled(),
        cleaned: options.clean_formatting,
        fallback_chunks: 0,
        warnings: Vec::new(),
    };
    for (chapter_index, chapter) in chapters.iter().enumerate() {
        let mut chapter_changed = false;
        let mut prepared_chapter = chapter.clone();
        for (paragraph_index, paragraph) in chapter.paragraphs.iter().enumerate() {
            let mut prepared = Vec::new();
            prepare_chunks(
                &paragraph.text,
                options,
                client,
                &mut prepared,
                &mut report,
                Some((chapter_index + 1, chapter.id)),
            )
            .await;
            let text = prepared.join("\n\n");
            if text != paragraph.text {
                chapter_changed = true;
                prepared_chapter.paragraphs[paragraph_index].text = text;
                prepared_chapter.paragraphs[paragraph_index]
                    .speaker_spans
                    .clear();
                prepared_chapter.paragraphs[paragraph_index]
                    .audio_segments
                    .clear();
                prepared_chapter.paragraphs[paragraph_index].narration = NarrationStatus::Pending;
            }
        }
        if chapter_changed {
            prepared_chapter.narration = NarrationStatus::Pending;
            prepared_chapter.audio = None;
        }
        report.chapters_processed += 1;
        prepared_chapters.push(prepared_chapter);
    }
    Ok((prepared_chapters, report))
}

async fn prepare_chunks<C: TextPrepLlmClient + ?Sized>(
    text: &str,
    options: &TextPrepOptions,
    client: &C,
    output: &mut Vec<String>,
    report: &mut TextPrepReport,
    chapter: Option<(usize, Uuid)>,
) {
    for (chunk_index, chunk) in split_for_text_prep(text, options.max_chunk_chars)
        .into_iter()
        .enumerate()
    {
        report.chunks_processed += 1;
        let messages = build_text_prep_messages(&chunk, options);
        let system = messages
            .first()
            .map_or("", |message| message.content.as_str());
        let user = messages
            .get(1)
            .map_or("", |message| message.content.as_str());
        match client.complete_text_prep(system, user).await {
            Ok(prepared) if !prepared.trim().is_empty() => output.push(prepared.trim().to_owned()),
            Ok(_) => record_fallback(
                &chunk,
                "the local model returned an empty passage",
                chunk_index + 1,
                chapter,
                output,
                report,
            ),
            Err(error) => record_fallback(
                &chunk,
                &error.to_string(),
                chunk_index + 1,
                chapter,
                output,
                report,
            ),
        }
    }
}

fn record_fallback(
    original: &str,
    error: &str,
    chunk_index: usize,
    chapter: Option<(usize, Uuid)>,
    output: &mut Vec<String>,
    report: &mut TextPrepReport,
) {
    report.fallback_chunks += 1;
    let chapter_context = chapter.map_or_else(String::new, |(index, id)| {
        format!(" in chapter {index} ({id})")
    });
    let warning = format!(
        "Text preparation failed{chapter_context}, chunk {chunk_index}: {error}; retained the original chunk"
    );
    tracing::warn!("{warning}");
    report.warnings.push(warning);
    output.push(original.to_owned());
}

/// Run preparation as a complete, exclusive GPU stage. All successful, failed,
/// and fallback paths stop the server and release its inference lock before returning.
pub async fn prepare_chapters_with_sidecar(
    chapters: &[Chapter],
    options: &TextPrepOptions,
    paths: &MeaisPaths,
) -> Result<(Vec<Chapter>, TextPrepReport)> {
    options.validate()?;
    let mut sidecar = BookTextPrepSidecar {
        paths: paths.clone(),
        sidecar: LlamaSidecar::new(paths.clone(), SidecarConfig::default()),
    };
    prepare_chapters_with_managed_sidecar(chapters, options, &mut sidecar).await
}

async fn prepare_chapters_with_managed_sidecar<S: TextPrepSidecar>(
    chapters: &[Chapter],
    options: &TextPrepOptions,
    sidecar: &mut S,
) -> Result<(Vec<Chapter>, TextPrepReport)> {
    let result = async {
        sidecar.start(options).await?;
        let client = sidecar.inference_client(options).await?;
        prepare_chapters_with_client(chapters, options, &client).await
    }
    .await;
    let stop = sidecar.stop().await;
    match (result, stop) {
        (Ok(prepared), Ok(())) => Ok(prepared),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(stop_error)) => Err(BooksError::InvalidState(format!(
            "{error}; additionally failed to stop the text-preparation sidecar: {stop_error}"
        ))),
    }
}

type LifecycleFuture<'a> = Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
type ClientFuture<'a, C> = Pin<Box<dyn Future<Output = Result<C>> + Send + 'a>>;

trait TextPrepSidecar {
    type Client: TextPrepLlmClient;

    fn start<'a>(&'a mut self, options: &'a TextPrepOptions) -> LifecycleFuture<'a>;
    fn inference_client<'a>(
        &'a mut self,
        options: &'a TextPrepOptions,
    ) -> ClientFuture<'a, Self::Client>;
    fn stop(&mut self) -> LifecycleFuture<'_>;
}

struct InferenceLockedClient {
    client: LocalChatClient,
    // Dropping this client releases inference before the server itself stops.
    _inference_guard: GpuLockGuard,
}

impl TextPrepLlmClient for InferenceLockedClient {
    fn complete_text_prep<'a>(
        &'a self,
        system_prompt: &'a str,
        user_prompt: &'a str,
    ) -> TextPrepFuture<'a> {
        self.client.complete_text_prep(system_prompt, user_prompt)
    }
}

struct BookTextPrepSidecar {
    paths: MeaisPaths,
    sidecar: LlamaSidecar,
}

impl TextPrepSidecar for BookTextPrepSidecar {
    type Client = InferenceLockedClient;

    fn start<'a>(&'a mut self, options: &'a TextPrepOptions) -> LifecycleFuture<'a> {
        Box::pin(async move {
            self.sidecar
                .start(&options.model_id)
                .await
                .map_err(Into::into)
        })
    }

    fn inference_client<'a>(
        &'a mut self,
        options: &'a TextPrepOptions,
    ) -> ClientFuture<'a, Self::Client> {
        Box::pin(async move {
            let inference_guard = LlamaSidecar::acquire_inference_lock(
                &self.paths,
                self.sidecar.config(),
                &options.model_id,
                self.sidecar.config().startup_timeout,
            )
            .await?;
            Ok(InferenceLockedClient {
                client: LocalChatClient::new(self.sidecar.base_url(), &options.model_id),
                _inference_guard: inference_guard,
            })
        })
    }

    fn stop(&mut self) -> LifecycleFuture<'_> {
        Box::pin(async move { self.sidecar.stop().await.map_err(Into::into) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audiobook::model::Paragraph;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct MockClient {
        calls: Mutex<Vec<(String, String)>>,
        fails: bool,
    }

    impl TextPrepLlmClient for MockClient {
        fn complete_text_prep<'a>(
            &'a self,
            system_prompt: &'a str,
            user_prompt: &'a str,
        ) -> TextPrepFuture<'a> {
            Box::pin(async move {
                self.calls
                    .lock()
                    .expect("mock calls")
                    .push((system_prompt.to_owned(), user_prompt.to_owned()));
                if self.fails {
                    return Err(BooksError::InvalidState("mock offline".into()));
                }
                Ok(user_prompt.replace("Dr. 17", "Доктор семнадцать"))
            })
        }
    }

    #[tokio::test]
    async fn english_to_russian_translation_prompt_and_output() {
        let client = MockClient::default();
        let options = TextPrepOptions {
            source_lang: Some("en".into()),
            target_lang: "ru".into(),
            ..Default::default()
        };
        let (text, report) = prepare_text_with_client("Dr. 17 entered.", &options, &client)
            .await
            .expect("translation");
        assert_eq!(text, "Доктор семнадцать entered.");
        assert!(report.translated && report.cleaned && report.fallback_chunks == 0);
        let calls = client.calls.lock().expect("calls");
        assert!(calls[0]
            .0
            .contains("Source language: en. Target language: ru"));
        assert!(calls[0]
            .0
            .contains("Translate the complete passage into ru"));
        assert!(calls[0].0.contains("OCR"));
        assert!(calls[0]
            .0
            .contains("downstream stage handles text chunking"));
    }

    #[tokio::test]
    async fn russian_cleanup_keeps_language_and_narration_settings() {
        let client = MockClient::default();
        let options = TextPrepOptions {
            source_lang: Some("ru".into()),
            prepare_narration_markup: false,
            ..Default::default()
        };
        let (text, report) = prepare_text_with_client("Др. 17 пришёл.", &options, &client)
            .await
            .expect("Russian cleanup");
        assert_eq!(text, "Др. 17 пришёл.");
        assert!(!report.translated);
        let calls = client.calls.lock().expect("calls");
        assert!(calls[0].0.contains("do not translate"));
        assert!(calls[0].0.contains("broken end-of-line hyphenation"));
        assert!(!calls[0].0.contains("local TTS"));
    }

    #[test]
    fn bounded_splitting_is_deterministic_and_utf8_safe() {
        for text in [
            "One. Two.\n\nThree. Four.",
            "Ёжик ёжик ёжик. Следующее предложение.",
            "d",
            "🙂🙂🙂🙂🙂",
            "   ",
        ] {
            let chunks = split_for_text_prep(text, 12);
            assert_eq!(chunks, split_for_text_prep(text, 12));
            assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 12));
        }
        assert_eq!(
            split_for_text_prep("One.\n\nTwo.", 24),
            vec!["One.\n\nTwo."]
        );
        assert_eq!(split_for_text_prep("x", 0), vec!["x"]);
    }

    #[tokio::test]
    async fn chapter_identity_order_and_structure_survive_multiple_chunks() {
        let client = MockClient::default();
        let chapters = vec![
            Chapter::new(
                "First",
                vec![Paragraph::new("One. Two."), Paragraph::new("Three.")],
            ),
            Chapter::new("Second", vec![Paragraph::new("Four. Five.")]),
        ];
        let options = TextPrepOptions {
            source_lang: Some("en".into()),
            target_lang: "en".into(),
            max_chunk_chars: 10,
            ..Default::default()
        };
        let (prepared, report) = prepare_chapters_with_client(&chapters, &options, &client)
            .await
            .expect("chapters");
        assert_eq!(report.chapters_processed, 2);
        assert!(report.chunks_processed >= 4);
        for (before, after) in chapters.iter().zip(&prepared) {
            assert_eq!(before.id, after.id);
            assert_eq!(before.title, after.title);
            assert_eq!(before.index, after.index);
            assert_eq!(before.paragraphs.len(), after.paragraphs.len());
            assert!(after
                .paragraphs
                .iter()
                .zip(&before.paragraphs)
                .all(|(after, before)| after.id == before.id));
            assert!(after.audio.is_none());
            assert!(after
                .paragraphs
                .iter()
                .enumerate()
                .all(|(index, paragraph)| paragraph.index == index));
        }
        assert_eq!(
            client.calls.lock().expect("calls").len(),
            report.chunks_processed
        );
    }

    #[tokio::test]
    async fn every_failed_chunk_falls_back_and_is_reported() {
        let client = MockClient {
            fails: true,
            ..Default::default()
        };
        let (text, report) = prepare_text_with_client(
            "First sentence.\n\nSecond sentence.",
            &TextPrepOptions {
                source_lang: Some("en".into()),
                max_chunk_chars: 16,
                ..Default::default()
            },
            &client,
        )
        .await
        .expect("fallback is not a failed book");
        assert_eq!(text, "First sentence.\n\nSecond sentence.");
        assert_eq!(report.fallback_chunks, 2);
        assert_eq!(report.warnings.len(), 2);
        assert!(report.warnings[0].contains("retained the original chunk"));
    }

    #[tokio::test]
    async fn empty_model_output_is_an_explicit_fallback() {
        struct EmptyClient;
        impl TextPrepLlmClient for EmptyClient {
            fn complete_text_prep<'a>(&'a self, _: &'a str, _: &'a str) -> TextPrepFuture<'a> {
                Box::pin(async { Ok("  ".to_owned()) })
            }
        }
        let (text, report) = prepare_text_with_client(
            "Original passage.",
            &TextPrepOptions::default(),
            &EmptyClient,
        )
        .await
        .expect("fallback");
        assert_eq!(text, "Original passage.");
        assert_eq!(report.fallback_chunks, 1);
        assert!(report.warnings[0].contains("empty passage"));
    }

    struct LifecycleClient(Arc<std::sync::Mutex<Vec<&'static str>>>);

    impl TextPrepLlmClient for LifecycleClient {
        fn complete_text_prep<'a>(&'a self, _: &'a str, _: &'a str) -> TextPrepFuture<'a> {
            Box::pin(async { Ok("Already in the pipeline".to_owned()) })
        }
    }

    impl Drop for LifecycleClient {
        fn drop(&mut self) {
            self.0.lock().expect("events").push("client-dropped");
        }
    }

    struct LifecycleSidecar {
        events: Arc<std::sync::Mutex<Vec<&'static str>>>,
        fail_start: bool,
        fail_client: bool,
    }

    impl TextPrepSidecar for LifecycleSidecar {
        type Client = LifecycleClient;

        fn start<'a>(&'a mut self, _: &'a TextPrepOptions) -> LifecycleFuture<'a> {
            Box::pin(async move {
                self.events.lock().expect("events").push("llm-started");
                if self.fail_start {
                    Err(BooksError::InvalidState("start failed".into()))
                } else {
                    Ok(())
                }
            })
        }

        fn inference_client<'a>(
            &'a mut self,
            _: &'a TextPrepOptions,
        ) -> ClientFuture<'a, Self::Client> {
            Box::pin(async move {
                if self.fail_client {
                    Err(BooksError::InvalidState("client failed".into()))
                } else {
                    Ok(LifecycleClient(self.events.clone()))
                }
            })
        }

        fn stop(&mut self) -> LifecycleFuture<'_> {
            Box::pin(async move {
                self.events.lock().expect("events").push("llm-stopped");
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn llm_client_and_sidecar_shutdown_precede_the_tts_stage() {
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sidecar = LifecycleSidecar {
            events: events.clone(),
            fail_start: false,
            fail_client: false,
        };
        let chapter = Chapter::new("Chapter", vec![Paragraph::new("Text")]);
        prepare_chapters_with_managed_sidecar(
            &[chapter],
            &TextPrepOptions::default(),
            &mut sidecar,
        )
        .await
        .expect("prepared chapter");
        events.lock().expect("events").push("tts-started");
        assert_eq!(
            *events.lock().expect("events"),
            [
                "llm-started",
                "client-dropped",
                "llm-stopped",
                "tts-started"
            ]
        );
    }

    #[tokio::test]
    async fn lifecycle_errors_always_attempt_stop_and_prevent_tts() {
        for (fail_start, fail_client) in [(true, false), (false, true)] {
            let events = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut sidecar = LifecycleSidecar {
                events: events.clone(),
                fail_start,
                fail_client,
            };
            let result = prepare_chapters_with_managed_sidecar(
                &[],
                &TextPrepOptions::default(),
                &mut sidecar,
            )
            .await;
            assert!(result.is_err());
            assert_eq!(
                *events.lock().expect("events"),
                ["llm-started", "llm-stopped"]
            );
        }
    }
}
