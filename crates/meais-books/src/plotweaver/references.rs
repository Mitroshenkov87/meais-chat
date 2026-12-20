use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::audiobook::ingest::ingest_book;
use crate::plotweaver::textutil::read_text;
use crate::{BooksError, Result};

const MINHASH_PERMUTATIONS: usize = 64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleMeasurement {
    pub words: usize,
    pub sentences: usize,
    pub avg_sentence_words: f64,
    pub dialogue_lines: usize,
}

impl std::fmt::Display for StyleMeasurement {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "words={}, sentences={}, avg_sentence_words={:.1}, dialogue_lines={}",
            self.words, self.sentences, self.avg_sentence_words, self.dialogue_lines
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlapHit {
    pub kind: String,
    pub excerpt: String,
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlapReport {
    pub attached: bool,
    pub flagged: bool,
    pub max_jaccard: f64,
    pub hits: Vec<OverlapHit>,
    pub note: String,
}

impl OverlapReport {
    pub fn unattached() -> Self {
        Self {
            attached: false,
            flagged: false,
            max_jaccard: 0.0,
            hits: Vec::new(),
            note: "No reference books.".into(),
        }
    }

    pub fn to_value(&self) -> Value {
        json!({
            "attached": self.attached,
            "flagged": self.flagged,
            "max_jaccard": (self.max_jaccard * 10_000.0).round() / 10_000.0,
            "note": self.note,
            "hits": self.hits,
        })
    }
}

pub fn read_reference(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_lowercase();
    match extension.as_str() {
        "txt" | "md" => read_text(path),
        "docx" | "epub" => {
            let book = ingest_book(path)?;
            let mut blocks = Vec::new();
            for chapter in book.chapters {
                if !chapter.title.trim().is_empty() {
                    blocks.push(chapter.title);
                }
                blocks.extend(
                    chapter
                        .paragraphs
                        .into_iter()
                        .map(|paragraph| paragraph.text),
                );
            }
            Ok(blocks.join("\n"))
        }
        _ => Err(BooksError::UnsupportedFormat(extension)),
    }
}

pub fn tokens(text: &str) -> Vec<String> {
    Regex::new(r"[A-Za-zА-Яа-яЁё0-9]+")
        .expect("the word expression is valid")
        .find_iter(text)
        .map(|word| word.as_str().into())
        .collect()
}

pub fn lemma(word: &str) -> String {
    let lower = word.to_lowercase();
    if !lower
        .chars()
        .any(|character| matches!(character, 'А'..='Я' | 'а'..='я' | 'Ё' | 'ё'))
    {
        return lower;
    }
    let length = lower.chars().count();
    if length < 6 {
        return lower;
    }
    for suffix in [
        "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими", "ать", "ять", "еть", "ить",
        "ует", "ает", "яет", "ила", "ила", "ов", "ев", "ам", "ям", "ах", "ях", "ой", "ей", "ий",
        "ый", "ая", "яя", "ое", "ее", "ые", "ие", "у", "ю", "а", "я", "и", "ы", "е", "о",
    ] {
        if lower.ends_with(suffix) && length - suffix.chars().count() >= 4 {
            return lower[..lower.len() - suffix.len()].into();
        }
    }
    lower
}

pub fn lemmas(text: &str) -> Vec<String> {
    tokens(text).iter().map(|word| lemma(word)).collect()
}

pub fn measure_style(text: &str) -> StyleMeasurement {
    let words = tokens(text);
    let sentences = Regex::new(r"[.!?]+")
        .expect("the sentence expression is valid")
        .split(text)
        .filter(|part| !part.trim().is_empty())
        .count();
    let dialogue_lines = text
        .lines()
        .filter(|line| {
            let line = line.trim_start();
            line.starts_with(['—', '-', '–', '"', '«'])
        })
        .count();
    let average = if sentences == 0 {
        0.0
    } else {
        words.len() as f64 / sentences as f64
    };
    StyleMeasurement {
        words: words.len(),
        sentences,
        avg_sentence_words: (average * 10.0).round() / 10.0,
        dialogue_lines,
    }
}

pub fn compare_texts(generated: &str, reference: &str) -> OverlapReport {
    compare_texts_with_limit(generated, reference, 0.02)
}

pub fn compare_texts_with_limit(
    generated: &str,
    reference: &str,
    jaccard_limit: f64,
) -> OverlapReport {
    let mut report = OverlapReport {
        attached: true,
        flagged: false,
        max_jaccard: 0.0,
        hits: Vec::new(),
        note: "Lexical overlap only. Embedding cosine is not run in this build.".into(),
    };
    let generated_lemmas = lemmas(generated);
    let reference_lemmas = lemmas(reference);
    let generated_words = tokens(generated);
    let eight_generated = shingles(&generated_lemmas, 8);
    let eight_reference = shingles(&reference_lemmas, 8);
    if !eight_generated.is_empty() && !eight_reference.is_empty() {
        let intersection = eight_generated.intersection(&eight_reference).count();
        let union = eight_generated.union(&eight_reference).count();
        let exact = intersection as f64 / union as f64;
        let estimate = minhash_jaccard(&eight_generated, &eight_reference);
        let score = exact.max(estimate);
        report.max_jaccard = report.max_jaccard.max(score);
        if score > jaccard_limit {
            report.flagged = true;
            report.hits.push(OverlapHit {
                kind: "jaccard-8".into(),
                excerpt: format!("8-gram Jaccard {score:.3}"),
                score,
            });
        }
    }
    let twelve_reference = shingles(&reference_lemmas, 12);
    if !twelve_reference.is_empty() && generated_lemmas.len() >= 12 {
        for index in 0..=generated_lemmas.len() - 12 {
            let window = generated_lemmas[index..index + 12].to_vec();
            if twelve_reference.contains(&window) {
                report.flagged = true;
                report.hits.push(OverlapHit {
                    kind: "run-12".into(),
                    excerpt: generated_words[index..index + 12].join(" "),
                    score: 1.0,
                });
                break;
            }
        }
    }
    let generated_words = tokens(generated).into_iter().collect::<HashSet<_>>();
    for name in name_blocklist(reference) {
        if generated_words.contains(&name) {
            report.flagged = true;
            report.hits.push(OverlapHit {
                kind: "name".into(),
                excerpt: name,
                score: 1.0,
            });
        }
    }
    report
}

fn shingles(words: &[String], size: usize) -> BTreeSet<Vec<String>> {
    if words.len() < size {
        return BTreeSet::new();
    }
    (0..=words.len() - size)
        .map(|index| words[index..index + size].to_vec())
        .collect()
}

fn minhash_jaccard(left: &BTreeSet<Vec<String>>, right: &BTreeSet<Vec<String>>) -> f64 {
    let left = minhash(left);
    let right = minhash(right);
    let equal = left
        .iter()
        .zip(right.iter())
        .filter(|(left, right)| left == right)
        .count();
    equal as f64 / MINHASH_PERMUTATIONS as f64
}

fn minhash(shingles: &BTreeSet<Vec<String>>) -> [u64; MINHASH_PERMUTATIONS] {
    let mut signature = [u64::MAX; MINHASH_PERMUTATIONS];
    for shingle in shingles {
        let digest = Sha256::digest(shingle.join(" ").as_bytes());
        let first = u64::from_le_bytes(digest[0..8].try_into().expect("eight digest bytes"));
        let second = u64::from_le_bytes(digest[8..16].try_into().expect("eight digest bytes")) | 1;
        for (index, slot) in signature.iter_mut().enumerate() {
            let hash = first.wrapping_add(second.wrapping_mul(index as u64 + 1));
            *slot = (*slot).min(hash);
        }
    }
    signature
}

fn name_blocklist(text: &str) -> BTreeSet<String> {
    let stop = [
        "this",
        "that",
        "with",
        "from",
        "they",
        "them",
        "have",
        "were",
        "это",
        "этот",
        "эта",
        "как",
        "его",
        "её",
        "она",
        "они",
        "если",
        "когда",
        "только",
        "после",
        "перед",
        "chapter",
        "глава",
    ];
    let mut counts = BTreeMap::<String, usize>::new();
    for found in Regex::new(r"\b[А-ЯA-Z][а-яa-z]{3,}\b")
        .expect("the name expression is valid")
        .find_iter(text)
    {
        let word = found.as_str();
        if stop.contains(&word.to_lowercase().as_str()) {
            continue;
        }
        *counts.entry(word.into()).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .filter(|(_, count)| *count >= 2)
        .map(|(word, _)| word)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_sentences_and_dialogue() {
        let stats = measure_style("One sentence. Two!\n— Dialogue?\nNarration.");
        assert_eq!(stats.words, 5);
        assert_eq!(stats.sentences, 4);
        assert_eq!(stats.dialogue_lines, 1);
    }

    #[test]
    fn flags_shared_run_and_repeated_name() {
        let sentence = "north wind and the quiet river keep the old stone bridge";
        let shared = format!("{sentence} {sentence}");
        let report = compare_texts(&shared, &shared);
        assert!(report.flagged);
        assert!(report.hits.iter().any(|hit| hit.kind == "run-12"));
        let names = compare_texts(
            "Воронов вышел на пирс.",
            "Воронов видел Воронов на пирсе и молчал.",
        );
        assert!(names
            .hits
            .iter()
            .any(|hit| hit.kind == "name" && hit.excerpt == "Воронов"));
    }

    #[test]
    fn short_unrelated_text_has_no_overlap() {
        let report = compare_texts("A short new sentence.", "Different words entirely.");
        assert!(!report.flagged);
        assert_eq!(report.max_jaccard, 0.0);
    }
}
