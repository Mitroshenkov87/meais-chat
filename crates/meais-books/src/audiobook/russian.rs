use std::collections::BTreeMap;
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};

use meais_chat_engine::client::{ChatRequestMessage, ChatRole};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::audiobook::model::{Paragraph, SpeakerProfile, SpeakerSpan};
use crate::{BooksError, Result};

pub const STRESS_ACUTE: char = '\u{0301}';
const RUSSIAN_VOWELS: &str = "аеёиоуыэюяАЕЁИОУЫЭЮЯ";

pub fn is_russian_language(language: &str) -> bool {
    language
        .split(['-', '_'])
        .next()
        .is_some_and(|language| language.eq_ignore_ascii_case("ru"))
}

pub fn russian_stress_enabled(language: &str, legacy_flag: bool, disabled: bool) -> bool {
    !disabled && (legacy_flag || is_russian_language(language))
}

pub fn to_plus(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut previous = None;
    for character in text.chars() {
        if character == STRESS_ACUTE && previous.is_some_and(is_russian_vowel) {
            output.pop();
            output.push('+');
            output.push(previous.expect("a preceding vowel was checked"));
        } else {
            output.push(character);
        }
        previous = Some(character);
    }
    output
}

pub fn from_plus(text: &str) -> String {
    map_word_tokens(text, token_to_acute)
}

pub fn strip_stress(text: &str) -> String {
    let characters: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len());
    for (index, character) in characters.iter().copied().enumerate() {
        if character == STRESS_ACUTE {
            continue;
        }
        if character == '+' {
            let follows_vowel = index > 0 && is_russian_vowel(characters[index - 1]);
            let precedes_vowel = characters
                .get(index + 1)
                .is_some_and(|next| is_russian_vowel(*next));
            if follows_vowel || precedes_vowel {
                continue;
            }
        }
        output.push(character);
    }
    output
}

fn is_russian_vowel(character: char) -> bool {
    RUSSIAN_VOWELS.contains(character)
}

fn has_stress(token: &str) -> bool {
    token.contains([STRESS_ACUTE, '+'])
}

fn token_to_acute(token: &str) -> String {
    if token.contains(STRESS_ACUTE)
        || token.chars().filter(|character| *character == '+').count() != 1
    {
        return token.to_owned();
    }
    let plus_index = token
        .chars()
        .position(|character| character == '+')
        .unwrap_or(0);
    let following = token.chars().nth(plus_index + 1);
    let plain: Vec<char> = token
        .chars()
        .filter(|character| *character != '+')
        .collect();
    let plain_before_plus = token
        .chars()
        .take(plus_index)
        .filter(|character| *character != '+')
        .count();
    let stressed = if following.is_some_and(is_russian_vowel) {
        Some(plain_before_plus)
    } else {
        (0..plain_before_plus).rev().find(|index| {
            plain
                .get(*index)
                .is_some_and(|character| is_russian_vowel(*character))
        })
    };
    let Some(stressed) = stressed.filter(|index| *index < plain.len()) else {
        return token.to_owned();
    };
    let mut output = String::with_capacity(token.len());
    for (index, character) in plain.into_iter().enumerate() {
        output.push(character);
        if index == stressed {
            output.push(STRESS_ACUTE);
        }
    }
    output
}

pub fn preserve_user_stress(original: &str, worker_accentuated: &str) -> String {
    let marked: BTreeMap<String, String> = map_word_tokens(original, |token| token.to_owned())
        .split(|character: char| {
            !(character.is_alphanumeric() || matches!(character, STRESS_ACUTE | '+'))
        })
        .filter(|token| has_stress(token))
        .map(|token| (strip_stress(token).to_lowercase(), token_to_acute(token)))
        .collect();
    map_word_tokens(worker_accentuated, |token| {
        marked
            .get(&strip_stress(token).to_lowercase())
            .cloned()
            .unwrap_or_else(|| token.to_owned())
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StressRule {
    pub word: String,
    pub stressed_form: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pronunciation: Option<String>,
}

impl StressRule {
    pub fn new(
        word: impl Into<String>,
        stressed_form: impl Into<String>,
        pronunciation: Option<String>,
    ) -> Result<Self> {
        let rule = Self {
            word: word.into().to_lowercase(),
            stressed_form: stressed_form.into(),
            pronunciation,
        };
        rule.validate()?;
        Ok(rule)
    }

    pub fn validate(&self) -> Result<()> {
        if self.word.trim().is_empty() || self.word.contains('+') {
            return Err(BooksError::invalid_input(
                "stress rule",
                "the dictionary key must be a nonempty word without stress marks",
            ));
        }
        if self
            .stressed_form
            .chars()
            .filter(|character| *character == '+')
            .count()
            != 1
        {
            return Err(BooksError::invalid_input(
                "stress rule",
                "the stressed form must contain exactly one '+' mark",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StressDictionary {
    rules: BTreeMap<String, StressRule>,
}

impl StressDictionary {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn russian_defaults() -> Self {
        let mut dictionary = Self::new();
        for (word, stressed, pronunciation) in [
            ("молоко", "молоко+", None),
            ("звонит", "звони+т", None),
            ("творог", "творо+г", None),
            ("свекла", "свё+кла", Some("свё+кла")),
            ("что", "что+", Some("што+")),
            ("его", "его+", Some("ево+")),
            ("сегодня", "сего+дня", Some("сево+дня")),
        ] {
            let rule = StressRule {
                word: word.into(),
                stressed_form: stressed.into(),
                pronunciation: pronunciation.map(str::to_owned),
            };
            dictionary.rules.insert(rule.word.clone(), rule);
        }
        dictionary
    }

    pub fn insert(&mut self, rule: StressRule) -> Result<Option<StressRule>> {
        rule.validate()?;
        Ok(self.rules.insert(rule.word.to_lowercase(), rule))
    }

    pub fn remove(&mut self, word: &str) -> Option<StressRule> {
        self.rules.remove(&word.to_lowercase())
    }

    pub fn get(&self, word: &str) -> Option<&StressRule> {
        self.rules.get(&word.to_lowercase())
    }

    pub fn rules(&self) -> impl Iterator<Item = &StressRule> {
        self.rules.values()
    }

    pub fn apply_stress(&self, text: &str) -> String {
        map_word_tokens(text, |token| {
            if token.contains(STRESS_ACUTE) {
                return token.to_owned();
            }
            if token.contains('+') {
                return normalize_stress_token(token);
            }
            let Some(rule) = self.get(token) else {
                return token.to_owned();
            };
            match_case(token, &rule.stressed_form)
        })
    }

    pub fn apply_pronunciation(&self, text: &str) -> String {
        map_word_tokens(text, |token| {
            if token.contains(STRESS_ACUTE) {
                return token.to_owned();
            }
            if token.contains('+') {
                return normalize_stress_token(token);
            }
            let Some(rule) = self.get(token) else {
                return token.to_owned();
            };
            let replacement = rule.pronunciation.as_deref().unwrap_or(&rule.stressed_form);
            match_case(token, replacement)
        })
    }

    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
        let dictionary: Self = serde_json::from_slice(&bytes)?;
        for rule in dictionary.rules.values() {
            rule.validate()?;
        }
        Ok(dictionary)
    }

    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(path, bytes)
            .map_err(|error| BooksError::io(format!("writing {}", path.display()), error))
    }
}

pub fn normalize_explicit_stress(text: &str) -> String {
    map_word_tokens(text, normalize_stress_token)
}

fn apply_dictionary_stress(dictionary: &StressDictionary, text: &str) -> String {
    from_plus(&normalize_explicit_stress(&dictionary.apply_stress(text)))
}

pub fn dictionary_stress(text: &str) -> String {
    apply_dictionary_stress(&StressDictionary::russian_defaults(), text)
}

pub struct RussianStressProcessor {
    dictionary: StressDictionary,
    use_neural_stress: bool,
}

impl Default for RussianStressProcessor {
    fn default() -> Self {
        Self {
            dictionary: StressDictionary::russian_defaults(),
            use_neural_stress: true,
        }
    }
}

impl RussianStressProcessor {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn apply<F, Fut>(&mut self, text: &str, accentuate: F) -> (String, Option<BooksError>)
    where
        F: FnOnce(String) -> Fut,
        Fut: Future<Output = Result<String>>,
    {
        if self.use_neural_stress {
            match accentuate(text.to_owned()).await {
                Ok(accentuated) => return (preserve_user_stress(text, &accentuated), None),
                Err(error) => {
                    self.use_neural_stress = false;
                    return (apply_dictionary_stress(&self.dictionary, text), Some(error));
                }
            }
        }
        (apply_dictionary_stress(&self.dictionary, text), None)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerMarking {
    pub spans: Vec<SpeakerSpan>,
    pub unresolved_speakers: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SpeakerMarker {
    narrator_id: Uuid,
    speakers: BTreeMap<String, Uuid>,
}

impl SpeakerMarker {
    pub fn new(narrator_id: Uuid) -> Self {
        Self {
            narrator_id,
            speakers: BTreeMap::new(),
        }
    }

    pub fn from_profiles(profiles: &[SpeakerProfile]) -> Result<Self> {
        let narrator = profiles
            .iter()
            .find(|profile| profile.is_narrator)
            .or_else(|| profiles.first())
            .ok_or_else(|| {
                BooksError::invalid_input(
                    "speaker profiles",
                    "at least one narrator or speaker profile is required",
                )
            })?;
        let mut marker = Self::new(narrator.id);
        for profile in profiles {
            marker.register_speaker(profile);
        }
        Ok(marker)
    }

    pub fn register_speaker(&mut self, profile: &SpeakerProfile) {
        self.speakers
            .insert(normalize_speaker_name(&profile.name), profile.id);
        for alias in &profile.aliases {
            self.speakers
                .insert(normalize_speaker_name(alias), profile.id);
        }
    }

    pub fn mark_paragraph(&self, paragraph: &mut Paragraph) -> SpeakerMarking {
        let marking = self.mark_text(&paragraph.text);
        paragraph.speaker_spans = marking.spans.clone();
        marking
    }

    pub fn mark_text(&self, text: &str) -> SpeakerMarking {
        let mut dialogue = find_dialogue(text);
        dialogue.sort_by_key(|range| range.start_byte);
        dialogue.dedup_by_key(|range| (range.start_byte, range.end_byte));

        if dialogue.is_empty() {
            return SpeakerMarking {
                spans: nonempty_span(text, 0, text.len())
                    .map(|(start, end)| vec![SpeakerSpan::new(self.narrator_id, start, end)])
                    .unwrap_or_default(),
                unresolved_speakers: Vec::new(),
            };
        }

        let mut spans = Vec::new();
        let mut unresolved = Vec::new();
        let mut cursor = 0;
        for range in dialogue {
            if range.start_byte < cursor || range.end_byte > text.len() {
                continue;
            }
            if let Some((start, end)) = nonempty_span(text, cursor, range.start_byte) {
                spans.push(SpeakerSpan::new(self.narrator_id, start, end));
            }
            if let Some((start, end)) = nonempty_span(text, range.start_byte, range.end_byte) {
                let speaker_id = range
                    .attribution
                    .as_deref()
                    .and_then(|name| self.speakers.get(&normalize_speaker_name(name)))
                    .copied()
                    .unwrap_or(self.narrator_id);
                let mut span = SpeakerSpan::new(speaker_id, start, end);
                span.speaker_name = range.attribution.clone();
                span.confidence = Some(if range.attribution.is_some() {
                    0.78
                } else {
                    0.55
                });
                if let Some(name) = range.attribution {
                    if !self.speakers.contains_key(&normalize_speaker_name(&name)) {
                        unresolved.push(name);
                    }
                }
                spans.push(span);
            }
            cursor = range.end_byte;
        }
        if let Some((start, end)) = nonempty_span(text, cursor, text.len()) {
            spans.push(SpeakerSpan::new(self.narrator_id, start, end));
        }
        unresolved.sort();
        unresolved.dedup();
        SpeakerMarking {
            spans,
            unresolved_speakers: unresolved,
        }
    }
}

#[derive(Debug, Clone)]
struct DialogueRange {
    start_byte: usize,
    end_byte: usize,
    attribution: Option<String>,
}

fn find_dialogue(text: &str) -> Vec<DialogueRange> {
    static QUOTED: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        let name_pattern = r"([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]+)";
        let attribution_verbs = r"(?:сказал|сказала|спросил|спросила|ответил|ответила|произнёс|произнесла|пробормотал|пробормотала|воскликнул|воскликнула|шепнул|шепнула|said|asked|replied|whispered)";
        regex::Regex::new(&format!(
            r#"[\"“«]([^\"”»\n]+)[\"”»]\s*[—–-]\s*{name_pattern}(?:\s+{attribution_verbs})?"#
        ))
        .expect("the dialogue expression is valid")
    });
    static DASHED: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        let name_pattern = r"([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]+)";
        let attribution_verbs = r"(?:сказал|сказала|спросил|спросила|ответил|ответила|произнёс|произнесла|пробормотал|пробормотала|воскликнул|воскликнула|шепнул|шепнула|said|asked|replied|whispered)";
        regex::Regex::new(&format!(
            r"(?m)^\s*[—–]\s*([^—–\n]+?)(?:\s+[—–]\s*{name_pattern}(?:\s+{attribution_verbs})?[.!?]?)?\s*$"
        ))
        .expect("the dash dialogue expression is valid")
    });
    let quoted = &*QUOTED;
    let dashed = &*DASHED;

    let mut ranges = Vec::new();
    for captures in quoted.captures_iter(text) {
        if let Some(dialogue) = captures.get(1) {
            ranges.push(DialogueRange {
                start_byte: dialogue.start(),
                end_byte: dialogue.end(),
                attribution: captures.get(2).map(|value| value.as_str().to_owned()),
            });
        }
    }
    for captures in dashed.captures_iter(text) {
        if let Some(dialogue) = captures.get(1) {
            let range = DialogueRange {
                start_byte: dialogue.start(),
                end_byte: dialogue.end(),
                attribution: captures.get(2).map(|value| value.as_str().to_owned()),
            };
            if !ranges.iter().any(|existing| {
                existing.start_byte < range.end_byte && range.start_byte < existing.end_byte
            }) {
                ranges.push(range);
            }
        }
    }
    ranges
}

fn nonempty_span(text: &str, start_byte: usize, end_byte: usize) -> Option<(usize, usize)> {
    if start_byte >= end_byte || end_byte > text.len() {
        return None;
    }
    let start_char = text[..start_byte].chars().count();
    let end_char = start_char + text[start_byte..end_byte].chars().count();
    (start_char < end_char).then_some((start_char, end_char))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerTaggingRequest {
    pub model_id: String,
    pub messages: Vec<ChatRequestMessage>,
    pub response_schema: Value,
}

pub fn build_speaker_tagging_request(
    model_id: impl Into<String>,
    text: &str,
    profiles: &[SpeakerProfile],
) -> SpeakerTaggingRequest {
    let speakers: Vec<Value> = profiles
        .iter()
        .map(|profile| {
            json!({
                "id": profile.id,
                "name": profile.name,
                "aliases": profile.aliases,
                "is_narrator": profile.is_narrator,
            })
        })
        .collect();
    let instructions = "Tag dialogue and narration spans in the supplied text. Return only a JSON array. Each item must contain speaker_id, start_char, end_char, and confidence from 0 to 1. Character offsets are Unicode scalar offsets into the original text. Use the narrator for unattributed narration and never invent speaker IDs.";
    SpeakerTaggingRequest {
        model_id: model_id.into(),
        messages: vec![
            ChatRequestMessage::new(ChatRole::System, instructions),
            ChatRequestMessage::new(
                ChatRole::User,
                json!({"speakers": speakers, "text": text}).to_string(),
            ),
        ],
        response_schema: json!({
            "type": "array",
            "items": {
                "type": "object",
                "required": ["speaker_id", "start_char", "end_char", "confidence"],
                "properties": {
                    "speaker_id": {"type": "string"},
                    "start_char": {"type": "integer", "minimum": 0},
                    "end_char": {"type": "integer", "minimum": 1},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1}
                }
            }
        }),
    }
}

pub fn parse_speaker_tagging_response(text: &str, response: &str) -> Result<Vec<SpeakerSpan>> {
    let spans: Vec<SpeakerSpan> = serde_json::from_str(response)?;
    for span in &spans {
        span.validate(text)?;
    }
    Ok(spans)
}

fn map_word_tokens(text: &str, mut transform: impl FnMut(&str) -> String) -> String {
    let mut output = String::with_capacity(text.len());
    let mut token = String::new();
    for character in text.chars() {
        if character.is_alphanumeric() || matches!(character, STRESS_ACUTE | '+') {
            token.push(character);
        } else {
            if !token.is_empty() {
                output.push_str(&transform(&token));
                token.clear();
            }
            output.push(character);
        }
    }
    if !token.is_empty() {
        output.push_str(&transform(&token));
    }
    output
}

fn normalize_stress_token(token: &str) -> String {
    if !token.contains('+') {
        return token.to_owned();
    }
    let plain: String = token
        .chars()
        .filter(|character| *character != '+')
        .collect();
    let characters: Vec<char> = plain.chars().collect();
    if characters.is_empty() {
        return plain;
    }
    let plus_index = token.chars().position(|character| character == '+');
    let vowels: Vec<usize> = characters
        .iter()
        .enumerate()
        .filter_map(|(index, character)| RUSSIAN_VOWELS.contains(*character).then_some(index))
        .collect();
    if vowels.is_empty() {
        return plain;
    }
    let plain_before_plus = token
        .chars()
        .take(plus_index.unwrap_or(0))
        .filter(|character| *character != '+')
        .count();
    let vowel_index = plus_index
        .and_then(|_| {
            vowels
                .iter()
                .copied()
                .find(|index| *index == plain_before_plus || *index + 1 == plain_before_plus)
        })
        .unwrap_or(vowels[0]);
    let mut output = String::with_capacity(token.len());
    for (index, character) in characters.iter().enumerate() {
        output.push(*character);
        if index == vowel_index {
            output.push('+');
        }
    }
    output
}

fn match_case(source: &str, replacement: &str) -> String {
    if source.chars().all(char::is_uppercase) && source.chars().any(char::is_alphabetic) {
        return replacement.to_uppercase();
    }
    let mut source_chars = source.chars();
    if source_chars.next().is_some_and(char::is_uppercase) {
        let mut chars = replacement.chars();
        if let Some(first) = chars.next() {
            return first.to_uppercase().collect::<String>() + chars.as_str();
        }
    }
    replacement.to_owned()
}

fn normalize_speaker_name(name: &str) -> String {
    name.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub fn default_override_path(base: impl Into<PathBuf>) -> PathBuf {
    base.into().join("stress-overrides.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stress_notation_converts_both_ways() {
        assert_eq!(to_plus("замо\u{301}к и молоко\u{301}"), "зам+ок и молок+о");
        assert_eq!(from_plus("зам+ок, C++ и +мир"), "замо\u{301}к, C++ и +мир");
        assert_eq!(from_plus("молоко+"), "молоко\u{301}");
        assert_eq!(strip_stress("за+мо\u{301}к"), "замок");
        assert_eq!(strip_stress("C++ и +окно"), "C++ и окно");
    }

    #[test]
    fn dictionary_preserves_either_user_notation() {
        let dictionary = StressDictionary::russian_defaults();
        assert_eq!(
            dictionary.apply_stress("молоко\u{301} и молоко"),
            "молоко\u{301} и молоко+"
        );
        assert_eq!(
            dictionary.apply_stress("звони+т и звонит"),
            "звони+т и звони+т"
        );
    }

    #[test]
    fn worker_output_keeps_user_stress() {
        let original = "Он сказал замо\u{301}к, а не замок.";
        let worker = "О\u{301}н сказа\u{301}л замок, а\u{301} не\u{301} замо\u{301}к.";
        assert_eq!(
            preserve_user_stress(original, worker),
            "О\u{301}н сказа\u{301}л замо\u{301}к, а\u{301} не\u{301} замо\u{301}к."
        );
    }

    #[test]
    fn stress_defaults_follow_language_and_explicit_controls() {
        assert!(russian_stress_enabled("ru", false, false));
        assert!(russian_stress_enabled("ru-RU", false, false));
        assert!(!russian_stress_enabled("ru", false, true));
        assert!(!russian_stress_enabled("en", false, false));
        assert!(russian_stress_enabled("en", true, false));
    }

    #[tokio::test]
    async fn shared_processor_preserves_user_stress_and_falls_back_once() {
        let mut processor = RussianStressProcessor::new();
        let (text, fallback) = processor
            .apply("Он сказал замо\u{301}к", |_| async {
                Ok("О\u{301}н сказа\u{301}л замок".into())
            })
            .await;
        assert!(fallback.is_none());
        assert_eq!(text, "О\u{301}н сказа\u{301}л замо\u{301}к");

        let (text, fallback) = processor
            .apply("молоко и звонит", |_| async {
                Err(BooksError::Worker("accentuator unavailable".into()))
            })
            .await;
        assert!(fallback.is_some());
        assert_eq!(text, "молоко\u{301} и звони\u{301}т");

        let (text, fallback) = processor
            .apply("творог", |_| async {
                panic!("neural stress must remain disabled")
            })
            .await;
        assert!(fallback.is_none());
        assert_eq!(text, "творо\u{301}г");
    }
}
