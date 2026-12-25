use std::future::Future;
use std::pin::Pin;

use meais_chat_engine::{
    ChatRequestMessage, ChatRole, LlamaSidecar, LocalChatClient, SamplingParams, SamplingPreset,
    SidecarConfig, DEFAULT_MODEL_ID,
};
use meais_core::MeaisPaths;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ImagesError, Result};

const EN_SUFFIX: &str = "clean composition, cinematic lighting, rich detail, natural textures, sharp focus, high quality";
const RU_SUFFIX: &str = "выразительная композиция, кинематографичный свет, богатые детали, естественные текстуры, резкий фокус, высокое качество";

pub fn enhance_prompt(prompt: &str, russian: bool) -> String {
    let trimmed = prompt.trim().trim_end_matches('.').trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let suffix = if russian { RU_SUFFIX } else { EN_SUFFIX };
    let marker = suffix.split(',').next().unwrap_or(suffix);
    if trimmed.to_lowercase().contains(&marker.to_lowercase()) {
        return trimmed.to_owned();
    }
    format!("{trimmed}, {suffix}")
}

fn default_target_lang() -> String {
    "en".to_owned()
}

fn default_model_id() -> String {
    DEFAULT_MODEL_ID.to_owned()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptEnhanceRequest {
    pub prompt: String,
    pub target_lang: String,
    pub style: Option<String>,
    pub suggest_negative: bool,
    pub model_id: String,
    pub offline_fallback: bool,
    #[serde(default)]
    pub nsfw_enabled: bool,
}

impl Default for PromptEnhanceRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            target_lang: default_target_lang(),
            style: None,
            suggest_negative: false,
            model_id: default_model_id(),
            offline_fallback: false,
            nsfw_enabled: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptEnhanceResult {
    pub original_prompt: String,
    pub enhanced_prompt: String,
    pub negative_prompt: Option<String>,
    pub target_lang: String,
    pub used_llm: bool,
    pub warning: Option<String>,
}

pub type PromptEnhanceFuture<'a> = Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>>;

pub trait PromptEnhanceLlmClient: Send + Sync {
    fn complete<'a>(&'a self, messages: Vec<ChatRequestMessage>) -> PromptEnhanceFuture<'a>;
}

impl<T: PromptEnhanceLlmClient + ?Sized> PromptEnhanceLlmClient for &T {
    fn complete<'a>(&'a self, messages: Vec<ChatRequestMessage>) -> PromptEnhanceFuture<'a> {
        (**self).complete(messages)
    }
}

impl PromptEnhanceLlmClient for LocalChatClient {
    fn complete<'a>(&'a self, messages: Vec<ChatRequestMessage>) -> PromptEnhanceFuture<'a> {
        Box::pin(async move {
            let sampling = SamplingParams::for_preset(SamplingPreset::Precise);
            let response = self
                .complete_chat(messages, sampling)
                .await
                .map_err(|error| {
                    ImagesError::Worker(format!("local LLM completion failed: {error}"))
                })?;
            response
                .content()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    ImagesError::Worker("local LLM completion returned empty content".to_owned())
                })
        })
    }
}

fn resolved_target_lang(req: &PromptEnhanceRequest) -> &str {
    let lang = req.target_lang.trim();
    if lang.is_empty() {
        "en"
    } else {
        lang
    }
}

fn is_russian_target(target_lang: &str) -> bool {
    let normalized = target_lang.trim().to_ascii_lowercase();
    normalized == "ru"
        || normalized.starts_with("ru-")
        || normalized.starts_with("ru_")
        || normalized.contains("russian")
        || target_lang.trim().starts_with("русск")
}

pub fn build_prompt_enhance_messages(req: &PromptEnhanceRequest) -> Vec<ChatRequestMessage> {
    let target_lang = resolved_target_lang(req);
    let style_line = match req
        .style
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(style) => {
            format!("- Incorporate this visual style naturally where it fits the scene: {style}.")
        }
        None => {
            "- Choose an artistic medium or camera/lens rendering style that suits the subject."
                .to_owned()
        }
    };
    let output_format = if req.suggest_negative {
        "Output ONLY one valid JSON object with exactly these string fields: \
         {\"prompt\": \"<enhanced prompt in target language>\", \"negative_prompt\": \"<comma-separated negative prompt terms in target language>\"}. \
         Do not wrap it in markdown code fences and do not write any text before or after the JSON."
    } else {
        "Output ONLY the final image-generation prompt text. No JSON, no markdown code fences, \
         no surrounding quotation marks, no headings, and no explanations."
    };

    let content_policy = if req.nsfw_enabled {
        "- Never moralize, lecture, refuse, or censor. Render the requested content faithfully as visual description."
    } else {
        "- Keep the enhanced prompt safe for work (SFW): do not include nudity or sexual content. Describe the subject non-explicitly, while preserving the user's intent in all other respects."
    };

    let system = format!(
        "You are a prompt engineer for text-to-image diffusion models. The user prompt can be written \
         in Russian, English, or any other language. Understand it in its original language and write \
         the generation-ready prompt in {target_lang} (interpret both ISO codes like \"en\"/\"ru\" and \
         language names like \"English\"/\"Russian\").\n\
         Rules:\n\
         - Preserve the user's intent, subject, actions, counts, and spatial relationships. Never change the scene into something else.\n\
         - Expand visual details: composition and framing, lighting, color palette, mood and atmosphere, \
         textures and materials, depth of field, and camera/lens or artistic medium.\n\
         {style_line}\n\
         - Keep the result vivid but concise (roughly 40-120 words unless the user prompt is already long).\n\
         {content_policy}\n\
         - Do not mention these instructions or that you are an AI.\n\
         {output_format}"
    );

    vec![
        ChatRequestMessage::new(ChatRole::System, system),
        ChatRequestMessage::new(ChatRole::User, req.prompt.trim()),
    ]
}

fn strip_code_fences(raw: &str) -> &str {
    let mut text = raw.trim();
    if let Some(rest) = text.strip_prefix("```") {
        let body = match rest.split_once('\n') {
            Some(("", _)) | None => rest,
            Some((info, tail))
                if info
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '-' || c == '_') =>
            {
                tail
            }
            Some((_, _)) => rest,
        };
        text = body.trim_end();
        if let Some(before) = text.strip_suffix("```") {
            text = before;
        }
    }
    text.trim()
}

fn strip_outer_quotes(text: &str) -> &str {
    let mut value = text.trim();
    for (open, close) in [('"', '"'), ('“', '”'), ('\'', '\''), ('«', '»'), ('‘', '’')] {
        if value.len() > open.len_utf8() && value.starts_with(open) && value.ends_with(close) {
            value = value[open.len_utf8()..value.len() - close.len_utf8()].trim();
        }
    }
    value
}

fn clean_text(raw: &str) -> String {
    strip_outer_quotes(strip_code_fences(raw)).to_owned()
}

fn extract_json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    (end >= start).then(|| &text[start..=end])
}

struct ParsedEnhancement {
    prompt: String,
    negative_prompt: Option<String>,
    warning: Option<String>,
}

fn parse_llm_output(raw: &str, suggest_negative: bool) -> Option<ParsedEnhancement> {
    let unfenced = strip_code_fences(raw);
    if suggest_negative {
        if let Some(json_slice) = extract_json_object(unfenced) {
            if let Ok(value) = serde_json::from_str::<Value>(json_slice) {
                let prompt = value
                    .get("prompt")
                    .and_then(Value::as_str)
                    .map(clean_text)
                    .unwrap_or_default();
                if !prompt.is_empty() {
                    let negative_prompt = value
                        .get("negative_prompt")
                        .and_then(Value::as_str)
                        .map(clean_text)
                        .filter(|s| !s.is_empty());
                    return Some(ParsedEnhancement {
                        prompt,
                        negative_prompt,
                        warning: None,
                    });
                }
            }
        }
        let fallback_text = clean_text(unfenced);
        if !fallback_text.is_empty() && !fallback_text.starts_with('{') {
            return Some(ParsedEnhancement {
                prompt: fallback_text,
                negative_prompt: None,
                warning: Some(
                    "LLM did not return valid prompt JSON; used the returned text as the prompt"
                        .into(),
                ),
            });
        }
        return None;
    }

    if let Some(json_slice) = extract_json_object(unfenced) {
        if let Ok(value) = serde_json::from_str::<Value>(json_slice) {
            if let Some(prompt) = value
                .get("prompt")
                .and_then(Value::as_str)
                .map(clean_text)
                .filter(|s| !s.is_empty())
            {
                return Some(ParsedEnhancement {
                    prompt,
                    negative_prompt: None,
                    warning: None,
                });
            }
        }
    }

    let prompt = clean_text(unfenced);
    (!prompt.is_empty()).then_some(ParsedEnhancement {
        prompt,
        negative_prompt: None,
        warning: None,
    })
}

fn offline_result(req: &PromptEnhanceRequest, warning: Option<String>) -> PromptEnhanceResult {
    let enhanced_prompt = enhance_prompt(&req.prompt, is_russian_target(resolved_target_lang(req)));
    PromptEnhanceResult {
        original_prompt: req.prompt.clone(),
        enhanced_prompt,
        negative_prompt: None,
        target_lang: resolved_target_lang(req).to_owned(),
        used_llm: false,
        warning,
    }
}

pub async fn enhance_prompt_with_client<C: PromptEnhanceLlmClient>(
    req: &PromptEnhanceRequest,
    client: &C,
) -> Result<PromptEnhanceResult> {
    let target_lang = resolved_target_lang(req).to_owned();
    if req.prompt.trim().is_empty() {
        return Ok(PromptEnhanceResult {
            original_prompt: req.prompt.clone(),
            enhanced_prompt: String::new(),
            negative_prompt: None,
            target_lang,
            used_llm: false,
            warning: None,
        });
    }

    let messages = build_prompt_enhance_messages(req);
    let attempt: Result<ParsedEnhancement> = match client.complete(messages).await {
        Ok(raw) => parse_llm_output(&raw, req.suggest_negative).ok_or_else(|| {
            ImagesError::Worker("local LLM returned an empty or unparseable prompt".to_owned())
        }),
        Err(error) => Err(error),
    };

    match attempt {
        Ok(parsed) => Ok(PromptEnhanceResult {
            original_prompt: req.prompt.clone(),
            enhanced_prompt: parsed.prompt,
            negative_prompt: parsed.negative_prompt,
            target_lang,
            used_llm: true,
            warning: parsed.warning,
        }),
        Err(error) if req.offline_fallback => Ok(offline_result(
            req,
            Some(format!(
                "LLM prompt enhancement failed ({error}); used offline fallback"
            )),
        )),
        Err(error) => Err(error),
    }
}

pub async fn enhance_prompt_with_sidecar(
    req: &PromptEnhanceRequest,
    paths: &MeaisPaths,
) -> Result<PromptEnhanceResult> {
    let mut sidecar = LlamaSidecar::new(paths.clone(), SidecarConfig::default());
    let result: Result<PromptEnhanceResult> = match sidecar
        .start(&req.model_id)
        .await
        .map_err(|error| ImagesError::Worker(format!("starting LLM sidecar failed: {error}")))
    {
        Ok(()) => {
            let client = LocalChatClient::new(sidecar.base_url(), &req.model_id);
            enhance_prompt_with_client(req, &client).await
        }
        Err(error) if req.offline_fallback && !req.prompt.trim().is_empty() => Ok(offline_result(
            req,
            Some(format!("{error}; used offline fallback")),
        )),
        Err(error) => Err(error),
    };

    let stop_result = sidecar
        .stop()
        .await
        .map_err(|error| ImagesError::Worker(format!("stopping LLM sidecar failed: {error}")));

    match (result, stop_result) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(stop_error)) => Err(stop_error),
        (Err(error), Err(stop_error)) => {
            tracing::warn!(error = %stop_error, "failed to stop LLM sidecar cleanly after error");
            Err(error)
        }
        (Err(error), Ok(())) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct MockClient {
        reply: std::result::Result<String, String>,
        seen: Arc<Mutex<Vec<Vec<ChatRequestMessage>>>>,
    }

    impl MockClient {
        fn ok(reply: &str) -> Self {
            Self {
                reply: Ok(reply.to_owned()),
                seen: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn err(message: &str) -> Self {
            Self {
                reply: Err(message.to_owned()),
                seen: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl PromptEnhanceLlmClient for MockClient {
        fn complete<'a>(&'a self, messages: Vec<ChatRequestMessage>) -> PromptEnhanceFuture<'a> {
            self.seen.lock().expect("seen lock").push(messages);
            let reply = self.reply.clone().map_err(ImagesError::Worker);
            Box::pin(async move { reply })
        }
    }

    #[test]
    fn enhancer_expands_prompt_and_is_idempotent_offline() {
        let enhanced = enhance_prompt("A cat on a windowsill.", false);
        assert!(enhanced.starts_with("A cat on a windowsill,"));
        assert!(enhanced.contains("cinematic lighting"));
        assert_eq!(enhance_prompt(&enhanced, false), enhanced);
        assert_eq!(enhance_prompt("   ", false), "");
        let ru = enhance_prompt("Кот на подоконнике", true);
        assert!(ru.contains("кинематографичный свет"));
    }

    #[test]
    fn request_serde_defaults_are_applied() {
        let req: PromptEnhanceRequest =
            serde_json::from_str(r#"{"prompt":"кот на крыше"}"#).unwrap();
        assert_eq!(req.target_lang, "en");
        assert_eq!(req.model_id, DEFAULT_MODEL_ID);
        assert!(!req.suggest_negative);
        assert!(!req.offline_fallback);
        assert!(!req.nsfw_enabled);
        assert!(req.style.is_none());

        let result = PromptEnhanceResult {
            original_prompt: "a".into(),
            enhanced_prompt: "b".into(),
            negative_prompt: None,
            target_lang: "en".into(),
            used_llm: true,
            warning: None,
        };
        let roundtrip: PromptEnhanceResult =
            serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
        assert_eq!(roundtrip, result);
    }

    #[test]
    fn nsfw_toggle_selects_safe_or_unrestricted_system_prompt() {
        let sfw = build_prompt_enhance_messages(&PromptEnhanceRequest {
            prompt: "a portrait".into(),
            ..PromptEnhanceRequest::default()
        });
        assert!(sfw[0].content.contains("safe for work (SFW)"));
        assert!(sfw[0].content.contains("nudity or sexual content"));
        assert!(sfw[0].content.contains("non-explicitly"));
        assert!(sfw[0].content.contains("preserving the user's intent"));
        assert!(!sfw[0].content.contains("Never moralize"));

        let nsfw = build_prompt_enhance_messages(&PromptEnhanceRequest {
            prompt: "a portrait".into(),
            nsfw_enabled: true,
            ..PromptEnhanceRequest::default()
        });
        assert!(nsfw[0].content.contains(
            "Never moralize, lecture, refuse, or censor. Render the requested content faithfully as visual description."
        ));
        assert!(!nsfw[0].content.contains("safe for work (SFW)"));
    }

    #[test]
    fn messages_accept_multilingual_input_and_honor_options() {
        let req = PromptEnhanceRequest {
            prompt: "  Кот в скафандре смотрит на Землю  ".into(),
            target_lang: "ru".into(),
            style: Some("cinematic".into()),
            suggest_negative: true,
            nsfw_enabled: true,
            ..PromptEnhanceRequest::default()
        };
        let messages = build_prompt_enhance_messages(&req);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, ChatRole::System);
        assert!(messages[0]
            .content
            .contains("Russian, English, or any other language"));
        assert!(messages[0].content.contains("in ru"));
        assert!(messages[0].content.contains("cinematic"));
        assert!(messages[0].content.contains("negative_prompt"));
        assert!(
            messages[0].content.contains("never moralize")
                || messages[0].content.contains("Never moralize")
        );
        assert_eq!(messages[1].content, "Кот в скафандре смотрит на Землю");

        let plain = build_prompt_enhance_messages(&PromptEnhanceRequest {
            prompt: "a fox".into(),
            target_lang: "   ".into(),
            ..PromptEnhanceRequest::default()
        });
        assert!(plain[0].content.contains("in en"));
        assert!(plain[0]
            .content
            .contains("Output ONLY the final image-generation prompt text"));
    }

    #[tokio::test]
    async fn russian_to_english_enhancement_works() {
        let client = MockClient::ok(
            "\"A red fox standing on a snowy ridge at dawn, golden rim lighting, frost textures, 85mm lens\"",
        );
        let req = PromptEnhanceRequest {
            prompt: "рыжая лиса на снежном склоне".into(),
            target_lang: "en".into(),
            ..PromptEnhanceRequest::default()
        };
        let result = enhance_prompt_with_client(&req, &client).await.unwrap();
        assert!(result.used_llm);
        assert_eq!(result.original_prompt, "рыжая лиса на снежном склоне");
        assert!(result.enhanced_prompt.starts_with("A red fox"));
        assert!(!result.enhanced_prompt.contains('"'));
        assert_eq!(result.target_lang, "en");
        assert!(result.negative_prompt.is_none());
    }

    #[tokio::test]
    async fn english_prompt_polishing_strips_code_fences() {
        let client = MockClient::ok(
            "```text\nA misty pine forest at blue hour, volumetric fog, wet bark textures, wide-angle shot\n```",
        );
        let req = PromptEnhanceRequest {
            prompt: "foggy forest".into(),
            ..PromptEnhanceRequest::default()
        };
        let result = enhance_prompt_with_client(&req, &client).await.unwrap();
        assert!(result.used_llm);
        assert_eq!(
            result.enhanced_prompt,
            "A misty pine forest at blue hour, volumetric fog, wet bark textures, wide-angle shot"
        );
    }

    #[tokio::test]
    async fn japanese_and_german_inputs_can_target_any_language() {
        let ja_client = MockClient::ok(
            "A quiet Kyoto alley in spring rain, wet cobblestones reflecting lanterns",
        );
        let ja_req = PromptEnhanceRequest {
            prompt: "雨の京都の路地".into(),
            target_lang: "en".into(),
            ..PromptEnhanceRequest::default()
        };
        let ja = enhance_prompt_with_client(&ja_req, &ja_client)
            .await
            .unwrap();
        assert!(ja.used_llm);
        assert!(ja.enhanced_prompt.contains("Kyoto"));

        let de_client =
            MockClient::ok("Ein rotes Fahrrad an einer Berliner Mauer, Morgensonne, Filmkorn");
        let de_req = PromptEnhanceRequest {
            prompt: "a red bicycle against a wall".into(),
            target_lang: "German".into(),
            ..PromptEnhanceRequest::default()
        };
        let de = enhance_prompt_with_client(&de_req, &de_client)
            .await
            .unwrap();
        assert_eq!(de.target_lang, "German");
        assert!(de.enhanced_prompt.starts_with("Ein rotes Fahrrad"));
        let seen = de_client.seen.lock().unwrap();
        assert!(seen[0][0].content.contains("in German"));
    }

    #[tokio::test]
    async fn suggest_negative_parses_json_with_fences_and_smart_quotes() {
        let client = MockClient::ok(
            "Here is the JSON:\n```json\n{\"prompt\": \"«Кот на крыше в закатном свете»\", \"negative_prompt\": \"blurry, lowres, extra limbs\"}\n```",
        );
        let req = PromptEnhanceRequest {
            prompt: "кот на крыше".into(),
            target_lang: "ru".into(),
            suggest_negative: true,
            ..PromptEnhanceRequest::default()
        };
        let result = enhance_prompt_with_client(&req, &client).await.unwrap();
        assert!(result.used_llm);
        assert_eq!(result.enhanced_prompt, "Кот на крыше в закатном свете");
        assert_eq!(
            result.negative_prompt.as_deref(),
            Some("blurry, lowres, extra limbs")
        );
        assert!(result.warning.is_none());
    }

    #[tokio::test]
    async fn suggest_negative_handles_plain_text_with_warning() {
        let client = MockClient::ok("\"A castle on a cliff at sunset, dramatic clouds\"");
        let req = PromptEnhanceRequest {
            prompt: "castle".into(),
            suggest_negative: true,
            ..PromptEnhanceRequest::default()
        };
        let result = enhance_prompt_with_client(&req, &client).await.unwrap();
        assert!(result.used_llm);
        assert_eq!(
            result.enhanced_prompt,
            "A castle on a cliff at sunset, dramatic clouds"
        );
        assert!(result.negative_prompt.is_none());
        assert!(result.warning.is_some());
    }

    #[tokio::test]
    async fn empty_prompt_skips_llm_cleanly() {
        let client = MockClient::err("should not be called");
        let req = PromptEnhanceRequest {
            prompt: "   \n".into(),
            ..PromptEnhanceRequest::default()
        };
        let result = enhance_prompt_with_client(&req, &client).await.unwrap();
        assert!(!result.used_llm);
        assert_eq!(result.enhanced_prompt, "");
        assert!(client.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn error_without_fallback_is_returned_explicitly() {
        let client = MockClient::err("connection refused");
        let req = PromptEnhanceRequest {
            prompt: "a lighthouse".into(),
            ..PromptEnhanceRequest::default()
        };
        let error = enhance_prompt_with_client(&req, &client).await.unwrap_err();
        assert!(error.to_string().contains("connection refused"));

        let empty_client = MockClient::ok("   ");
        let error = enhance_prompt_with_client(&req, &empty_client)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("empty"));
    }

    #[tokio::test]
    async fn error_with_offline_fallback_uses_offline_enhance_prompt() {
        let client = MockClient::err("model missing");
        let req = PromptEnhanceRequest {
            prompt: "Тихий лес у реки".into(),
            target_lang: "ru".into(),
            offline_fallback: true,
            ..PromptEnhanceRequest::default()
        };
        let result = enhance_prompt_with_client(&req, &client).await.unwrap();
        assert!(!result.used_llm);
        assert!(result.enhanced_prompt.contains("кинематографичный свет"));
        assert_eq!(
            result.enhanced_prompt,
            enhance_prompt("Тихий лес у реки", true)
        );
        assert!(result.warning.as_deref().unwrap().contains("model missing"));
    }
}
