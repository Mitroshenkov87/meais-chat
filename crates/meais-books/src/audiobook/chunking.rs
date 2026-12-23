use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{BooksError, Result};

pub const SHORT_SENTENCE: usize = 40;
pub const LONG_CHUNK: usize = 60;
pub const SOFT_MS: u32 = 120;
pub const COMMA_MS: u32 = 380;
pub const COLON_MS: u32 = 480;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pause {
    Soft,
    Comma,
    Colon,
    Sentence,
    Ellipsis,
    Paragraph,
}

impl Pause {
    pub fn ms(self, sentence_ms: u32, paragraph_ms: u32) -> u32 {
        match self {
            Self::Soft => SOFT_MS.min(sentence_ms),
            Self::Comma => COMMA_MS.min(sentence_ms),
            Self::Colon => COLON_MS.min(sentence_ms),
            Self::Sentence => sentence_ms,
            Self::Ellipsis => sentence_ms.saturating_mul(13) / 10,
            Self::Paragraph => paragraph_ms,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    pub text: String,
    pub pause_after: Pause,
}

impl Chunk {
    pub fn pause_ms(&self, settings: PauseSettings) -> u32 {
        self.pause_after
            .ms(settings.sentence_ms, settings.paragraph_ms)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PauseSettings {
    pub sentence_ms: u32,
    pub paragraph_ms: u32,
}

impl Default for PauseSettings {
    fn default() -> Self {
        Self {
            sentence_ms: 650,
            paragraph_ms: 1_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkLimits {
    pub max_chars: usize,
    pub max_bytes: usize,
}

impl Default for ChunkLimits {
    fn default() -> Self {
        Self {
            max_chars: 500,
            max_bytes: 2_000,
        }
    }
}

impl ChunkLimits {
    pub fn validate(self) -> Result<Self> {
        if self.max_chars == 0 || self.max_bytes == 0 {
            return Err(BooksError::invalid_input(
                "chunk limits",
                "maximum characters and bytes must both be at least one",
            ));
        }
        Ok(self)
    }

    fn fits(self, text: &str) -> bool {
        text.chars().count() <= self.max_chars && text.len() <= self.max_bytes
    }
}

fn is_terminator(character: char) -> bool {
    matches!(character, '.' | '!' | '?' | '…')
}

fn is_closing(character: char) -> bool {
    matches!(character, '"' | '\'' | '»' | '”' | '’' | ')' | ']' | '}')
}

fn abbreviation_before(text: &str, end: usize) -> Option<String> {
    let prefix = text[..end].trim_end_matches(['.', '!', '?']);
    let word = prefix
        .rsplit(|character: char| character.is_whitespace())
        .next()?
        .trim_start_matches(|character: char| !character.is_alphanumeric());
    let lower = word.to_lowercase();
    let known = matches!(
        lower.as_str(),
        "т.д"
            | "т.п"
            | "т.е"
            | "г"
            | "ул"
            | "д"
            | "стр"
            | "рис"
            | "им"
            | "mr"
            | "mrs"
            | "ms"
            | "dr"
            | "prof"
            | "st"
            | "vs"
            | "etc"
            | "e.g"
            | "i.e"
    );
    known.then_some(lower)
}

fn abbreviation_blocks_boundary(abbreviation: &str, next: Option<char>) -> bool {
    if matches!(
        abbreviation,
        "mr" | "mrs" | "ms" | "dr" | "prof" | "st" | "г" | "ул" | "д" | "им"
    ) {
        return true;
    }
    next.is_none_or(|character| character.is_lowercase() || character == '—' || character == '–')
}

fn is_ellipsis(run: &[(usize, char)]) -> bool {
    let marks: Vec<char> = run
        .iter()
        .map(|(_, character)| *character)
        .filter(|character| is_terminator(*character))
        .collect();
    marks.contains(&'…') || (marks.len() >= 2 && marks.iter().all(|character| *character == '.'))
}

fn push_sentence(output: &mut Vec<String>, text: &str, start: usize, end: usize) {
    let sentence = text[start..end].trim();
    if !sentence.is_empty() {
        output.push(sentence.to_owned());
    }
}

pub fn split_sentences(text: &str) -> Vec<String> {
    let characters: Vec<(usize, char)> = text.char_indices().collect();
    let mut output = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while index < characters.len() {
        if !is_terminator(characters[index].1) {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < characters.len()
            && (is_terminator(characters[end].1) || is_closing(characters[end].1))
        {
            end += 1;
        }
        let next = characters.get(end).map(|(_, character)| *character);
        if next.is_some_and(|character| !character.is_whitespace()) {
            index += 1;
            continue;
        }
        let next_nonspace = characters[end..]
            .iter()
            .find(|(_, character)| !character.is_whitespace())
            .map(|(_, character)| *character);
        let terminator_end = characters[end - 1].0 + characters[end - 1].1.len_utf8();
        if characters[end - 1].1 == '.'
            && abbreviation_before(&text[start..terminator_end], terminator_end - start)
                .is_some_and(|abbreviation| {
                    abbreviation_blocks_boundary(&abbreviation, next_nonspace)
                })
        {
            index = end;
            continue;
        }
        if is_ellipsis(&characters[index..end])
            && next_nonspace.is_some_and(|character| {
                character.is_lowercase() || matches!(character, '-' | '–' | '—')
            })
        {
            index = end;
            continue;
        }
        push_sentence(&mut output, text, start, terminator_end);
        let mut following = end;
        while following < characters.len() && characters[following].1.is_whitespace() {
            following += 1;
        }
        start = characters
            .get(following)
            .map_or(text.len(), |(offset, _)| *offset);
        index = following;
    }
    if start < text.len() {
        push_sentence(&mut output, text, start, text.len());
    }
    output
}

pub fn trailing_pause(text: &str) -> Pause {
    let trimmed = text.trim_end().trim_end_matches(is_closing).trim_end();
    let mut tail = trimmed.chars().rev();
    match (tail.next(), tail.next()) {
        (Some('…'), _) | (Some('.'), Some('.')) => Pause::Ellipsis,
        (Some('.' | '!' | '?'), _) => Pause::Sentence,
        (Some(','), _) => Pause::Comma,
        (Some(';' | ':' | '—' | '–'), _) => Pause::Colon,
        _ => Pause::Soft,
    }
}

fn break_rank(character: char) -> u8 {
    match character {
        ';' | ':' | '—' | '–' => 3,
        ',' => 2,
        _ => 0,
    }
}

fn split_long_with_limits(sentence: &str, limits: ChunkLimits) -> Vec<String> {
    let limits = ChunkLimits {
        max_chars: limits.max_chars.max(1),
        max_bytes: limits.max_bytes.max(1),
    };
    let mut remaining = sentence.trim().to_owned();
    let mut output = Vec::new();
    while !limits.fits(&remaining) {
        let characters: Vec<char> = remaining.chars().collect();
        let mut bytes = 0;
        let mut capacity = 0;
        for character in &characters {
            if capacity == limits.max_chars || bytes + character.len_utf8() > limits.max_bytes {
                break;
            }
            bytes += character.len_utf8();
            capacity += 1;
        }
        if capacity == 0 {
            break;
        }
        let floor = (capacity / 3).max(1);
        let mut best = None;
        for minimum in [floor, 1] {
            for index in 0..capacity {
                let next_is_space = characters
                    .get(index + 1)
                    .is_none_or(|character| character.is_whitespace());
                let (left, rank) = if characters[index].is_whitespace() {
                    (index, 1)
                } else if next_is_space && break_rank(characters[index]) > 0 {
                    (index + 1, break_rank(characters[index]))
                } else {
                    continue;
                };
                if left < minimum || left > capacity {
                    continue;
                }
                if best.is_none_or(|(best_left, best_rank)| {
                    rank > best_rank || (rank == best_rank && left > best_left)
                }) {
                    best = Some((left, rank));
                }
            }
            if best.is_some() {
                break;
            }
        }
        let cut = best.map_or(capacity, |(left, _)| left);
        let piece: String = characters[..cut].iter().collect();
        if !piece.trim().is_empty() {
            output.push(piece.trim().to_owned());
        }
        remaining = characters[cut..]
            .iter()
            .skip_while(|character| character.is_whitespace())
            .collect();
    }
    if !remaining.trim().is_empty() {
        output.push(remaining.trim().to_owned());
    }
    output
}

pub fn split_long_sentence(sentence: &str, max_chars: usize) -> Vec<String> {
    split_long_with_limits(
        sentence,
        ChunkLimits {
            max_chars,
            max_bytes: usize::MAX,
        },
    )
}

pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    chunk_text_with_limits(
        text,
        ChunkLimits {
            max_chars,
            max_bytes: usize::MAX,
        },
    )
}

pub fn chunk_text_with_limits(text: &str, limits: ChunkLimits) -> Vec<String> {
    let limits = ChunkLimits {
        max_chars: limits.max_chars.max(1),
        max_bytes: limits.max_bytes.max(1),
    };
    let mut chunks = Vec::new();
    let mut current = String::new();
    for sentence in split_sentences(text) {
        if !limits.fits(&sentence) {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            chunks.extend(split_long_with_limits(&sentence, limits));
            continue;
        }
        if current.is_empty() {
            current = sentence;
            continue;
        }
        let candidate = format!("{current} {sentence}");
        let avoid_short_tail =
            sentence.chars().count() < SHORT_SENTENCE && current.chars().count() >= LONG_CHUNK;
        if limits.fits(&candidate) && !avoid_short_tail {
            current = candidate;
        } else {
            chunks.push(std::mem::take(&mut current));
            current = sentence;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

pub fn split_paragraphs(text: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();
    let mut current = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !current.is_empty() {
                paragraphs.push(current.join(" "));
                current.clear();
            }
        } else {
            current.push(line.trim());
        }
    }
    if !current.is_empty() {
        paragraphs.push(current.join(" "));
    }
    paragraphs
}

pub fn chunk_paragraphs(text: &str, max_chars: usize) -> Vec<Chunk> {
    chunk_paragraphs_with_limits(
        text,
        ChunkLimits {
            max_chars,
            max_bytes: usize::MAX,
        },
    )
}

pub fn chunk_paragraphs_with_limits(text: &str, limits: ChunkLimits) -> Vec<Chunk> {
    let mut output = Vec::new();
    for paragraph in split_paragraphs(text) {
        let pieces = chunk_text_with_limits(&paragraph, limits);
        let count = pieces.len();
        for (index, text) in pieces.into_iter().enumerate() {
            output.push(Chunk {
                pause_after: if index + 1 == count {
                    Pause::Paragraph
                } else {
                    trailing_pause(&text)
                },
                text,
            });
        }
    }
    output
}

pub fn chunk_hash(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_keep_abbreviations_quotes_and_decimals() {
        let text = "Dr. Smith paid 3.14 руб. Он живёт на ул. Лесной, т.д. и т.п. «Готово!» Дальше.";
        assert_eq!(
            split_sentences(text),
            vec![
                "Dr. Smith paid 3.14 руб.",
                "Он живёт на ул. Лесной, т.д. и т.п.",
                "«Готово!»",
                "Дальше."
            ]
        );
        assert_eq!(
            split_sentences("Mr. Jones arrived. Etc. Stays."),
            vec!["Mr. Jones arrived.", "Etc.", "Stays."]
        );
    }

    #[test]
    fn ellipsis_and_closing_brackets_stay_attached() {
        assert_eq!(
            split_sentences("Он... ушёл. Она замолчала... Следующая. (Правда?) Да."),
            vec![
                "Он... ушёл.",
                "Она замолчала...",
                "Следующая.",
                "(Правда?)",
                "Да."
            ]
        );
        assert_eq!(trailing_pause("Подожди...»"), Pause::Ellipsis);
        assert_eq!(trailing_pause("Правда?)"), Pause::Sentence);
    }

    #[test]
    fn packing_enforces_character_and_byte_limits() {
        let limits = ChunkLimits {
            max_chars: 12,
            max_bytes: 24,
        };
        let chunks = chunk_text_with_limits("ёжик ёжик ёжик ёжик ёжик.", limits);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| limits.fits(chunk)));
        assert_eq!(chunks.join(" ").replace(' ', ""), "ёжикёжикёжикёжикёжик.");
    }

    #[test]
    fn paragraphs_and_pauses_are_preserved() {
        let chunks = chunk_paragraphs("Раз. Два!\n\nТри... Четыре?", 12);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].pause_after, Pause::Paragraph);
        assert_eq!(
            chunks.last().map(|chunk| chunk.pause_after),
            Some(Pause::Paragraph)
        );
        assert_eq!(Pause::Ellipsis.ms(800, 1_200), 1_040);
    }

    #[test]
    fn hash_is_deterministic_and_content_sensitive() {
        assert_eq!(chunk_hash("Привет"), chunk_hash("Привет"));
        assert_ne!(chunk_hash("Привет"), chunk_hash("Привет!"));
        assert_eq!(chunk_hash("x").len(), 64);
    }
}
