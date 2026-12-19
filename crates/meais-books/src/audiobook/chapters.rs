use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::audiobook::chunking;
use crate::{BooksError, Result};

pub const AUTO_SIZE_LIMIT: usize = 50_000;
pub const DEFAULT_MAX_CHARS: usize = 20_000;

static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)^\s*(chapter|глава|часть|part)\s+(?:[\dIVXLCDMivxlcdm]+\s*\.?\s*$|",
        r"(?:(?:двадцать|тридцать|сорок|пятьдесят)\s+)?",
        r"(?:перв|втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят|одиннадцат|двенадцат|",
        r"тринадцат|четырнадцат|пятнадцат|шестнадцат|семнадцат|восемнадцат|девятнадцат|двадцат|",
        r"тридцат|сороков|пятидесят)(?:ая|ья)\s*\.?\s*$|",
        r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b\s*\.?\s*$)"
    ))
    .expect("the chapter heading expression is valid")
});
static MARKDOWN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^#{1,6}\s+\S").expect("the Markdown expression is valid"));
static SEPARATOR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*\*\*\*\s*$").expect("the separator expression is valid"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitMode {
    Auto,
    Heading,
    Size { max_chars: usize },
    Words { target_words: usize },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChapterHint {
    pub title: String,
    pub offset: usize,
}

pub fn read_hints_file(path: impl AsRef<Path>) -> Result<Vec<ChapterHint>> {
    let path = path.as_ref();
    match fs::read(path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(BooksError::io(
            format!("reading chapter hints {}", path.display()),
            error,
        )),
    }
}

pub fn write_hints_file(path: impl AsRef<Path>, hints: &[ChapterHint]) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            BooksError::io(format!("creating {}", parent.display()), error)
        })?;
    }
    fs::write(path, serde_json::to_vec_pretty(hints)?)
        .map_err(|error| BooksError::io(format!("writing {}", path.display()), error))
}

pub fn split_by_headings(text: &str) -> Vec<(String, String)> {
    let mut parts = Vec::new();
    let mut title = String::new();
    let mut body = String::new();
    let mut found = false;
    for line in text.split('\n') {
        if SEPARATOR_RE.is_match(line) {
            parts.push((std::mem::take(&mut title), std::mem::take(&mut body)));
            found = true;
        } else if HEADING_RE.is_match(line) || MARKDOWN_RE.is_match(line) {
            parts.push((std::mem::take(&mut title), std::mem::take(&mut body)));
            title = line.trim().trim_start_matches('#').trim().to_owned();
            body.push_str(line.trim_end());
            body.push('\n');
            found = true;
        } else {
            body.push_str(line.trim_end_matches('\r'));
            body.push('\n');
        }
    }
    parts.push((title, body));
    if !found {
        return Vec::new();
    }
    parts
        .into_iter()
        .filter(|(title, body)| !title.is_empty() || !body.trim().is_empty())
        .map(|(title, body)| (title, body.trim().to_owned()))
        .collect()
}

fn floor_boundary(text: &str, mut offset: usize) -> usize {
    offset = offset.min(text.len());
    while offset > 0 && !text.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

pub fn split_by_hints(text: &str, hints: &[ChapterHint]) -> Vec<(String, String)> {
    if hints.is_empty() {
        return if text.trim().is_empty() {
            Vec::new()
        } else {
            vec![("Chapter 1".into(), text.trim().to_owned())]
        };
    }
    let mut bounds: Vec<_> = hints.iter().collect();
    bounds.sort_by_key(|hint| hint.offset);
    bounds.dedup_by_key(|hint| hint.offset);
    let mut parts = Vec::new();
    let first = floor_boundary(text, bounds[0].offset);
    if !text[..first].trim().is_empty() {
        parts.push(("Preface".into(), text[..first].trim().to_owned()));
    }
    for (index, hint) in bounds.iter().enumerate() {
        let start = floor_boundary(text, hint.offset);
        let end = bounds
            .get(index + 1)
            .map_or(text.len(), |next| floor_boundary(text, next.offset));
        if end > start && !text[start..end].trim().is_empty() {
            parts.push((hint.title.clone(), text[start..end].trim().to_owned()));
        }
    }
    parts
}

pub fn split_by_size(text: &str, max_chars: usize) -> Vec<(String, String)> {
    if max_chars == 0 {
        return Vec::new();
    }
    let mut bodies = Vec::new();
    let mut current = String::new();
    for paragraph in chunking::split_paragraphs(text) {
        if paragraph.chars().count() > max_chars {
            if !current.is_empty() {
                bodies.push(std::mem::take(&mut current));
            }
            bodies.extend(chunking::chunk_text(&paragraph, max_chars));
            continue;
        }
        let additional = paragraph.chars().count() + if current.is_empty() { 0 } else { 2 };
        if !current.is_empty() && current.chars().count() + additional > max_chars {
            bodies.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push_str("\n\n");
        }
        current.push_str(&paragraph);
    }
    if !current.is_empty() {
        bodies.push(current);
    }
    bodies
        .into_iter()
        .enumerate()
        .map(|(index, body)| (format!("Chapter {}", index + 1), body))
        .collect()
}

pub fn split_by_word_size(text: &str, target_words: usize) -> Vec<(String, String)> {
    if target_words == 0 {
        return Vec::new();
    }
    let mut bodies = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut count = 0;
    for paragraph in chunking::split_paragraphs(text) {
        let words = paragraph.split_whitespace().count();
        if !current.is_empty() && count + words > target_words {
            bodies.push(current.join("\n\n"));
            current.clear();
            count = 0;
        }
        if words > target_words && current.is_empty() {
            let mut piece = Vec::new();
            for word in paragraph.split_whitespace() {
                if piece.len() == target_words {
                    bodies.push(piece.join(" "));
                    piece.clear();
                }
                piece.push(word);
            }
            if !piece.is_empty() {
                bodies.push(piece.join(" "));
            }
            continue;
        }
        current.push(paragraph);
        count += words;
    }
    if !current.is_empty() {
        bodies.push(current.join("\n\n"));
    }
    bodies
        .into_iter()
        .enumerate()
        .map(|(index, body)| (format!("Chapter {}", index + 1), body))
        .collect()
}

pub fn split_text(text: &str, mode: SplitMode) -> Result<Vec<(String, String)>> {
    if text.trim().is_empty() {
        return Err(BooksError::invalid_input("chapter source", "text is empty"));
    }
    let parts = match mode {
        SplitMode::Auto => {
            let headings = split_by_headings(text);
            if headings.len() > 1 || headings.first().is_some_and(|(title, _)| !title.is_empty()) {
                headings
            } else if text.chars().count() > AUTO_SIZE_LIMIT {
                split_by_size(text, AUTO_SIZE_LIMIT)
            } else {
                vec![("Chapter 1".into(), text.trim().to_owned())]
            }
        }
        SplitMode::Heading => {
            let headings = split_by_headings(text);
            if headings.is_empty() {
                vec![("Chapter 1".into(), text.trim().to_owned())]
            } else {
                headings
            }
        }
        SplitMode::Size { max_chars } => {
            if max_chars == 0 {
                return Err(BooksError::invalid_input(
                    "chapter size",
                    "maximum characters must be at least one",
                ));
            }
            split_by_size(text, max_chars)
        }
        SplitMode::Words { target_words } => {
            if target_words == 0 {
                return Err(BooksError::invalid_input(
                    "chapter size",
                    "target words must be at least one",
                ));
            }
            split_by_word_size(text, target_words)
        }
    };
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headings_support_languages_and_numerals() {
        let text = "Глава 1\nОдин.\nЧасть II\nДва.\nChapter IV\nThree.\nPart 2\nFour.\nГлава первая\nПять.";
        let parts = split_by_headings(text);
        assert_eq!(parts.len(), 5);
        assert_eq!(parts[0].0, "Глава 1");
        assert_eq!(parts[2].0, "Chapter IV");
        assert_eq!(parts[4].0, "Глава первая");
        assert!(split_by_headings("Часть первая книги была скучной.\nТекст.").is_empty());
    }

    #[test]
    fn hints_split_utf8_offsets_and_preamble() {
        let text = "Вступление.\nГлава 1\nЁжик.\nГлава 2\nДальше.";
        let second = text.find("Глава 2").unwrap();
        let hints = vec![
            ChapterHint {
                title: "One".into(),
                offset: text.find("Глава 1").unwrap(),
            },
            ChapterHint {
                title: "Two".into(),
                offset: second + 1,
            },
        ];
        let parts = split_by_hints(text, &hints);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].0, "Preface");
        assert_eq!(parts[2].0, "Two");
    }

    #[test]
    fn size_split_uses_paragraphs_and_words() {
        let text = "one two three.\n\nfour five six.\n\nseven eight nine.";
        let parts = split_by_size(text, 22);
        assert!(parts.len() >= 2);
        assert!(parts.iter().all(|(_, body)| body.chars().count() <= 22));
        let words = split_by_word_size(text, 4);
        assert!(words.len() >= 3);
        assert!(words.iter().all(|(_, body)| body.split_whitespace().count() <= 4));
    }

    #[test]
    fn hints_file_round_trip() {
        let directory = std::env::temp_dir().join(format!(
            "meais-chapters-test-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("hints")
        ));
        let _ = fs::remove_dir_all(&directory);
        let path = directory.join("hints.json");
        let hints = vec![ChapterHint {
            title: "Start".into(),
            offset: 0,
        }];
        write_hints_file(&path, &hints).unwrap();
        assert_eq!(read_hints_file(&path).unwrap(), hints);
        fs::remove_dir_all(directory).unwrap();
    }
}
