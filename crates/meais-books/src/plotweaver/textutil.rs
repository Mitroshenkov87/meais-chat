use std::fs;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use regex::Regex;

static NEWLINE_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*\n\s*").expect("the newline expression is valid"));
static PRONUNCIATION_PATTERNS: LazyLock<Mutex<std::collections::HashMap<String, Regex>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

use crate::audiobook::russian::STRESS_ACUTE;
use crate::{BooksError, Result};

pub fn restore_yo(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut word = String::new();
    for character in text.chars() {
        if character.is_alphanumeric() {
            word.push(character);
        } else {
            push_yo_word(&mut output, &word);
            word.clear();
            output.push(character);
        }
    }
    push_yo_word(&mut output, &word);
    output
}

fn push_yo_word(output: &mut String, word: &str) {
    if word.is_empty() {
        return;
    }
    let lower = word.to_lowercase();
    let replacement = match lower.as_str() {
        "еще" => "ещё",
        "ее" => "её",
        "мое" => "моё",
        "твое" => "твоё",
        "свое" => "своё",
        "моею" => "моёю",
        "черный" => "чёрный",
        "черная" => "чёрная",
        "черное" => "чёрное",
        "желтый" => "жёлтый",
        "зеленый" => "зелёный",
        "идет" => "идёт",
        "берет" => "берёт",
        "течет" => "течёт",
        "учет" => "учёт",
        "прием" => "приём",
        "очем" => "очём",
        "причем" => "приём",
        "жесткий" => "жёсткий",
        "черствый" => "чёрствый",
        "пчелы" => "пчёлы",
        "счет" => "счёт",
        "расчет" => "расчёт",
        "легкий" => "лёгкий",
        "легкая" => "лёгкая",
        "теплый" => "тёплый",
        "теплая" => "тёплая",
        "мертвый" => "мёртвый",
        "звезды" => "звёзды",
        "звезда" => "звезда",
        "актер" => "актёр",
        "режиссер" => "режиссёр",
        "шофер" => "шофёр",
        "трех" => "трёх",
        "четырех" => "четырёх",
        "самолет" => "самолёт",
        "полет" => "полёт",
        "взлет" => "взлёт",
        "надежный" => "надёжный",
        "сестры" => "сёстры",
        "слезы" => "слёзы",
        "береза" => "берёза",
        "бересте" => "берёсте",
        _ => {
            output.push_str(word);
            return;
        }
    };
    output.push_str(&match_case(word, replacement));
}

pub fn apply_pronunciations(text: &str, pronunciations: &[(String, String)]) -> String {
    let mut result = text.to_owned();
    for (surface, stressed) in pronunciations {
        let surface = surface.trim();
        let stressed = stressed.trim();
        if surface.is_empty()
            || stressed.is_empty()
            || surface == stressed
            || surface.contains(STRESS_ACUTE)
        {
            continue;
        }
        let mut patterns = PRONUNCIATION_PATTERNS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let pattern = patterns.entry(surface.to_owned()).or_insert_with(|| {
            Regex::new(&format!("(?i){}", regex::escape(surface)))
                .expect("an escaped pronunciation expression is valid")
        });
        let pattern = pattern.clone();
        let mut output = String::with_capacity(result.len());
        let mut cursor = 0;
        for found in pattern.find_iter(&result) {
            let before = result[..found.start()].chars().next_back();
            let after = result[found.end()..].chars().next();
            if before.is_some_and(is_word_or_stress) || after.is_some_and(is_word_character) {
                continue;
            }
            if after == Some(STRESS_ACUTE)
                || result[found.start()..found.end()].contains(STRESS_ACUTE)
            {
                continue;
            }
            output.push_str(&result[cursor..found.start()]);
            output.push_str(&match_case(found.as_str(), stressed));
            cursor = found.end();
        }
        output.push_str(&result[cursor..]);
        result = output;
    }
    result
}

pub fn prepare_prose(text: &str, pronunciations: &[(String, String)]) -> String {
    let collapsed = NEWLINE_PATTERN.replace_all(text, " ");
    apply_pronunciations(&restore_yo(collapsed.trim()), pronunciations)
}

pub fn read_text(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
    decode_text(&bytes)
        .map_err(|message| BooksError::parse(format!("text file {}", path.display()), message))
}

pub fn decode_text(bytes: &[u8]) -> std::result::Result<String, String> {
    if let Some(rest) = bytes.strip_prefix(&[0xff, 0xfe]) {
        return decode_utf16(rest, true);
    }
    if let Some(rest) = bytes.strip_prefix(&[0xfe, 0xff]) {
        return decode_utf16(rest, false);
    }
    let rest = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    std::str::from_utf8(rest)
        .map(str::to_owned)
        .map_err(|error| format!("text is not valid UTF-8: {error}"))
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn decode_utf16(bytes: &[u8], little_endian: bool) -> std::result::Result<String, String> {
    if bytes.len() & 1 != 0 {
        return Err("UTF-16 text has an odd number of bytes".into());
    }
    let units = bytes.chunks_exact(2).map(|pair| {
        if little_endian {
            u16::from_le_bytes([pair[0], pair[1]])
        } else {
            u16::from_be_bytes([pair[0], pair[1]])
        }
    });
    char::decode_utf16(units)
        .collect::<std::result::Result<String, _>>()
        .map_err(|error| format!("text is not valid UTF-16: {error}"))
}

fn is_word_character(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn is_word_or_stress(character: char) -> bool {
    is_word_character(character) || character == STRESS_ACUTE
}

fn match_case(source: &str, replacement: &str) -> String {
    if source.chars().all(char::is_uppercase) && source.chars().any(char::is_alphabetic) {
        return replacement.to_uppercase();
    }
    if source.chars().next().is_some_and(char::is_uppercase) {
        let mut chars = replacement.chars();
        if let Some(first) = chars.next() {
            return first.to_uppercase().collect::<String>() + chars.as_str();
        }
    }
    replacement.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yo_is_restored_without_changing_vse() {
        let restored = restore_yo("Еще рано, все на месте, ее нет.");
        assert_eq!(restored, "Ещё рано, все на месте, её нет.");
        assert_eq!(restore_yo("все"), "все");
    }

    #[test]
    fn pronunciation_is_idempotent() {
        let pairs = vec![("Илья".into(), "Илья\u{301}".into())];
        let stressed = prepare_prose("Илья смотрит.", &pairs);
        assert_eq!(stressed, "Илья\u{301} смотрит.");
        assert_eq!(prepare_prose(&stressed, &pairs), stressed);
    }

    #[test]
    fn decodes_bom_encodings() {
        assert_eq!(decode_text(b"\xef\xbb\xbfhello").expect("UTF-8"), "hello");
        let utf16 = [0xff, 0xfe, b'h', 0, b'i', 0];
        assert_eq!(decode_text(&utf16).expect("UTF-16"), "hi");
    }
}
