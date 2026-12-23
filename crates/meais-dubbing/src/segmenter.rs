use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimedWord {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub speaker: Option<String>,
    pub confidence: f32,
}

impl TimedWord {
    pub fn new(start_sec: f64, end_sec: f64, text: impl Into<String>) -> Self {
        Self {
            start_sec,
            end_sec,
            text: text.into(),
            speaker: None,
            confidence: 1.0,
        }
    }

    pub fn with_speaker(mut self, speaker: impl Into<String>) -> Self {
        self.speaker = Some(speaker.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerTurn {
    pub start_sec: f64,
    pub end_sec: f64,
    pub speaker: String,
}

impl SpeakerTurn {
    pub fn new(start_sec: f64, end_sec: f64, speaker: impl Into<String>) -> Self {
        Self {
            start_sec,
            end_sec,
            speaker: speaker.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentedLine {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmenterConfig {
    pub hard_pause_sec: f64,
    pub max_duration_sec: f64,
    pub max_words: usize,
    pub max_chars: usize,
    pub max_unpunctuated_duration_sec: f64,
    pub max_repeat: usize,
}

impl Default for SegmenterConfig {
    fn default() -> Self {
        Self {
            hard_pause_sec: 0.6,
            max_duration_sec: 8.0,
            max_words: 24,
            max_chars: 240,
            max_unpunctuated_duration_sec: 6.0,
            max_repeat: 3,
        }
    }
}

pub fn clean_timed_words(words: &[TimedWord], language: Option<&str>) -> Vec<TimedWord> {
    static JUNK: OnceLock<Regex> = OnceLock::new();
    static MIXED: OnceLock<Regex> = OnceLock::new();
    let junk =
        JUNK.get_or_init(|| Regex::new(r"[=#<>\[\]{}|\\^~_*@\u{fffd}]+").expect("junk regex"));
    let mixed = MIXED.get_or_init(|| {
        Regex::new(r"[^\W\d_]{2,}\d+[^\W\d_]+|\d+[^\W\d_]{3,}\d").expect("mixed token regex")
    });
    let mut output: Vec<TimedWord> = Vec::new();
    for word in words {
        if !word.start_sec.is_finite() || !word.end_sec.is_finite() {
            continue;
        }
        let text = junk.replace_all(&word.text, "");
        let text = strip_foreign_script(&text, language);
        if text.trim().is_empty() || mixed.is_match(&text) {
            continue;
        }
        if !text.chars().any(char::is_alphanumeric) {
            if let Some(previous) = output.last_mut() {
                previous.text.push_str(text.trim());
            }
            continue;
        }
        let mut cleaned = word.clone();
        cleaned.text = text;
        cleaned.end_sec = cleaned.end_sec.max(cleaned.start_sec);
        if !cleaned.text.starts_with(char::is_whitespace) && !output.is_empty() {
            if let Some(previous) = output.last_mut() {
                previous.text.push_str(&cleaned.text);
                previous.end_sec = previous.end_sec.max(cleaned.end_sec);
                continue;
            }
        }
        output.push(cleaned);
    }
    output
}

fn strip_foreign_script(text: &str, language: Option<&str>) -> String {
    let Some(language) = language else {
        return text.to_owned();
    };
    let kept: String = text
        .chars()
        .filter(|character| {
            if !character.is_alphabetic() {
                return true;
            }
            let code = *character as u32;
            match language {
                "en" | "de" | "fr" | "es" | "it" | "pt" | "nl" | "pl" | "cs" | "sv" | "da"
                | "no" | "fi" | "tr" | "ro" | "hu" => {
                    code < 0x250 || (0x1e00..=0x1eff).contains(&code)
                }
                "ru" | "uk" | "be" | "bg" | "sr" | "kk" => {
                    code < 0x250 || (0x400..=0x52f).contains(&code)
                }
                _ => true,
            }
        })
        .collect();
    if kept.chars().any(char::is_alphabetic) || !text.chars().any(char::is_alphabetic) {
        kept
    } else {
        String::new()
    }
}

pub fn collapse_asr_loops(words: &[TimedWord], max_repeat: usize) -> Vec<TimedWord> {
    let mut output = Vec::new();
    let mut index = 0;
    while index < words.len() {
        let normalized = normalize_word(&words[index].text);
        let mut end = index;
        while end + 1 < words.len()
            && !normalized.is_empty()
            && normalize_word(&words[end + 1].text) == normalized
        {
            end += 1;
        }
        let count = end - index + 1;
        if count > max_repeat {
            output.push(words[index].clone());
        } else {
            output.extend_from_slice(&words[index..=end]);
        }
        index = end + 1;
    }
    output
}

fn normalize_word(text: &str) -> String {
    text.chars()
        .filter(|character| character.is_alphanumeric() || *character == '_')
        .flat_map(char::to_lowercase)
        .collect()
}

pub fn is_sentence_end(word: &str, next_word: Option<&str>) -> bool {
    static END: OnceLock<Regex> = OnceLock::new();
    static ACRONYM: OnceLock<Regex> = OnceLock::new();
    let end = END.get_or_init(|| Regex::new(r#"[.!?…]+[\"'»”)\]]*$"#).expect("sentence end regex"));
    let text = word.trim();
    if !end.is_match(text) {
        return false;
    }
    if text.ends_with(['.', '"', '\'']) && !text.ends_with("...") {
        let lowercase = text
            .trim_end_matches(['"', '\'', '»', '”', ')'])
            .to_lowercase();
        const ABBREVIATIONS: &[&str] = &[
            "mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "etc.", "jr.", "sr.", "prof.", "e.g.",
            "i.e.", "u.s.", "a.m.", "p.m.", "т.е.", "т.д.", "т.п.", "г.",
        ];
        if ABBREVIATIONS.contains(&lowercase.as_str()) {
            return false;
        }
        let acronym =
            ACRONYM.get_or_init(|| Regex::new(r"^(?:[a-zа-я]\.){2,}$").expect("acronym regex"));
        if acronym.is_match(lowercase.trim_end_matches(','))
            && next_word
                .and_then(|word| word.trim_start().chars().next())
                .is_some_and(char::is_lowercase)
        {
            return false;
        }
    }
    true
}

pub fn segment_words_into_lines(
    words: &[TimedWord],
    config: &SegmenterConfig,
) -> Vec<SegmentedLine> {
    segment_words_with_turns(words, &[], config)
}

pub fn segment_words_with_turns(
    words: &[TimedWord],
    turns: &[SpeakerTurn],
    config: &SegmenterConfig,
) -> Vec<SegmentedLine> {
    let mut words = clean_timed_words(words, None);
    words.sort_by(|left, right| left.start_sec.total_cmp(&right.start_sec));
    let words = collapse_asr_loops(&words, config.max_repeat);
    if words.is_empty() {
        return Vec::new();
    }
    let speakers: Vec<_> = if turns.is_empty() {
        words.iter().map(|word| word.speaker.clone()).collect()
    } else {
        words
            .iter()
            .map(|word| speaker_at(word.start_sec, word.end_sec, turns))
            .collect()
    };
    let punctuated = has_sentence_punctuation(&words);
    let max_duration = if punctuated {
        config.max_duration_sec
    } else {
        config
            .max_duration_sec
            .min(config.max_unpunctuated_duration_sec)
    };
    let mut pieces: Vec<Vec<TimedWord>> = vec![vec![words[0].clone()]];
    for index in 1..words.len() {
        let previous = &words[index - 1];
        let current = &words[index];
        let gap = current.start_sec - previous.end_sec;
        let speaker_break = speakers[index] != speakers[index - 1]
            && (speakers[index].is_some() || speakers[index - 1].is_some());
        let sentence_break = punctuated && is_sentence_end(&previous.text, Some(&current.text));
        if gap > config.hard_pause_sec || speaker_break || sentence_break {
            pieces.push(vec![current.clone()]);
        } else {
            pieces.last_mut().expect("one piece").push(current.clone());
        }
    }

    let lowercase_input = words
        .iter()
        .all(|word| !word.text.chars().any(char::is_uppercase));
    let mut output = Vec::new();
    for (piece_index, piece) in pieces.iter().enumerate() {
        for part in split_long_piece(
            piece,
            max_duration,
            config.max_words.max(1),
            config.max_chars.max(8),
        ) {
            let mut text = part
                .iter()
                .map(|word| word.text.trim())
                .collect::<Vec<_>>()
                .join(" ");
            if lowercase_input {
                text = capitalize_english_i(&text);
            }
            text = tidy_punctuation(&text);
            if text.is_empty()
                || impossible_rate(part[0].start_sec, part[part.len() - 1].end_sec, &text)
            {
                continue;
            }
            uppercase_first(&mut text);
            let piece_speaker = pieces[piece_index]
                .iter()
                .find_map(|word| word.speaker.clone());
            let speaker = if turns.is_empty() {
                piece_speaker
            } else {
                speaker_at(part[0].start_sec, part[part.len() - 1].end_sec, turns)
            };
            output.push(SegmentedLine {
                start_sec: (part[0].start_sec * 1_000.0).round() / 1_000.0,
                end_sec: (part[part.len() - 1].end_sec * 1_000.0).round() / 1_000.0,
                text,
                speaker,
            });
        }
    }
    output
}

fn has_sentence_punctuation(words: &[TimedWord]) -> bool {
    static END: OnceLock<Regex> = OnceLock::new();
    let end = END.get_or_init(|| Regex::new(r#"[.!?…]+[\"'»”)\]]*$"#).expect("end regex"));
    let count = words
        .iter()
        .filter(|word| end.is_match(word.text.trim()))
        .count();
    words.len() < 12 || count * 30 >= words.len()
}

fn speaker_at(start: f64, end: f64, turns: &[SpeakerTurn]) -> Option<String> {
    let mut best: Option<(&SpeakerTurn, f64)> = None;
    for turn in turns {
        let overlap = (end.min(turn.end_sec) - start.max(turn.start_sec)).max(0.0);
        if overlap > best.map_or(0.0, |(_, score)| score) {
            best = Some((turn, overlap));
        }
    }
    if let Some((turn, _)) = best {
        return Some(turn.speaker.clone());
    }
    let middle = (start + end) / 2.0;
    turns
        .iter()
        .min_by(|left, right| {
            let distance = |turn: &SpeakerTurn| {
                (middle - turn.start_sec)
                    .abs()
                    .min((middle - turn.end_sec).abs())
            };
            distance(left).total_cmp(&distance(right))
        })
        .map(|turn| turn.speaker.clone())
}

fn split_long_piece(
    piece: &[TimedWord],
    max_duration: f64,
    max_words: usize,
    max_chars: usize,
) -> Vec<Vec<TimedWord>> {
    let duration = piece[piece.len() - 1].end_sec - piece[0].start_sec;
    let chars = piece
        .iter()
        .map(|word| word.text.trim().len() + 1)
        .sum::<usize>();
    if (duration <= max_duration && piece.len() <= max_words && chars <= max_chars)
        || piece.len() < 4
    {
        return vec![piece.to_vec()];
    }
    let mut best_index = None;
    let mut best_score = f64::NEG_INFINITY;
    for index in 1..piece.len() {
        let left = piece[index - 1].end_sec - piece[0].start_sec;
        let right = piece[piece.len() - 1].end_sec - piece[index].start_sec;
        if (left < 1.0 || right < 1.0) && piece.len() > 6 {
            continue;
        }
        let gap = (piece[index].start_sec - piece[index - 1].end_sec).max(0.0);
        let previous = piece[index - 1].text.trim();
        let next = piece[index]
            .text
            .trim()
            .trim_matches([',', '.'])
            .to_lowercase();
        let mut score = 4.0 * gap.min(0.6);
        if previous.ends_with([',', ';', ':', '—', '–']) {
            score += 1.0;
        }
        const CONJUNCTIONS: &[&str] = &[
            "and",
            "but",
            "so",
            "because",
            "or",
            "then",
            "which",
            "that",
            "when",
            "if",
            "while",
            "until",
            "although",
            "и",
            "но",
            "а",
            "потому",
            "или",
            "что",
            "когда",
            "если",
            "und",
            "aber",
            "weil",
            "oder",
            "dass",
            "wenn",
        ];
        if CONJUNCTIONS.contains(&next.as_str()) {
            score += 0.4;
        }
        score -= 0.8 * (left - right).abs() / duration.max(1e-6);
        if score > best_score {
            best_score = score;
            best_index = Some(index);
        }
    }
    let index = best_index
        .unwrap_or(piece.len() / 2)
        .clamp(1, piece.len() - 1);
    let mut left = split_long_piece(&piece[..index], max_duration, max_words, max_chars);
    left.extend(split_long_piece(
        &piece[index..],
        max_duration,
        max_words,
        max_chars,
    ));
    left
}

fn impossible_rate(start: f64, end: f64, text: &str) -> bool {
    let letters = text
        .chars()
        .filter(|character| character.is_alphanumeric())
        .count();
    letters >= 6 && letters as f64 / (end - start).max(0.01) > 40.0
}

pub fn tidy_punctuation(text: &str) -> String {
    static SPACE_BEFORE: OnceLock<Regex> = OnceLock::new();
    static TRAILING: OnceLock<Regex> = OnceLock::new();
    static BEFORE_END: OnceLock<Regex> = OnceLock::new();
    static REPEATED: OnceLock<Regex> = OnceLock::new();
    let mut text = text.to_owned();
    if !text.contains('(') {
        text = text.replace(')', "");
    }
    if !text.contains(')') {
        text = text.replace('(', "");
    }
    let text = SPACE_BEFORE
        .get_or_init(|| Regex::new(r"\s+([.,!?;:…])").expect("punctuation regex"))
        .replace_all(&text, "$1");
    let text = TRAILING
        .get_or_init(|| Regex::new(r"([.!?…])\.*[,;:]+[.,;:]*(\s|$)").expect("punctuation regex"))
        .replace_all(&text, "$1$2");
    let text = BEFORE_END
        .get_or_init(|| Regex::new(r"[,;:]+([.!?…])").expect("punctuation regex"))
        .replace_all(&text, "$1");
    REPEATED
        .get_or_init(|| Regex::new(r"([,;:])[,;:]+").expect("punctuation regex"))
        .replace_all(&text, "$1")
        .trim()
        .to_owned()
}

fn capitalize_english_i(text: &str) -> String {
    static I: OnceLock<Regex> = OnceLock::new();
    static CONTRACTION: OnceLock<Regex> = OnceLock::new();
    let text = I
        .get_or_init(|| Regex::new(r"\bi\b").expect("pronoun regex"))
        .replace_all(text, "I");
    CONTRACTION
        .get_or_init(|| Regex::new(r"\bi'(m|ve|ll|d)\b").expect("contraction regex"))
        .replace_all(&text, |captures: &regex::Captures<'_>| {
            format!("I'{}", &captures[1])
        })
        .into_owned()
}

fn uppercase_first(text: &mut String) {
    if let Some(first) = text
        .chars()
        .next()
        .filter(|character| character.is_lowercase())
    {
        let uppercase: String = first.to_uppercase().collect();
        text.replace_range(..first.len_utf8(), &uppercase);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(texts: &[&str], step: f64) -> Vec<TimedWord> {
        texts
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let start = index as f64 * step;
                TimedWord::new(start, start + step * 0.8, format!(" {text}"))
            })
            .collect()
    }

    #[test]
    fn sentence_breaks_honor_abbreviations_and_acronyms() {
        assert!(!is_sentence_end("Mr.", Some("Smith")));
        assert!(!is_sentence_end("т.д.", Some("далее")));
        assert!(!is_sentence_end("г.", Some("Москва")));
        assert!(!is_sentence_end("A.I.", Some("can")));
        assert!(is_sentence_end("A.I.", Some("It")));
        assert!(is_sentence_end("Hello!", Some("Next")));
    }

    #[test]
    fn segmentation_breaks_at_sentences_and_long_pauses() {
        let input = words(&["Hello.", "Next", "line", "here"], 0.4);
        let lines = segment_words_into_lines(&input, &SegmenterConfig::default());
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "Hello.");
        let mut paused = words(&["one", "two"], 0.4);
        paused[1].start_sec = 2.0;
        paused[1].end_sec = 2.3;
        assert_eq!(
            segment_words_into_lines(&paused, &SegmenterConfig::default()).len(),
            2
        );
    }

    #[test]
    fn speaker_turns_and_word_speakers_force_breaks() {
        let input = vec![
            TimedWord::new(0.0, 0.4, " Hello").with_speaker("a"),
            TimedWord::new(0.4, 0.8, " there").with_speaker("b"),
        ];
        assert_eq!(
            segment_words_into_lines(&input, &SegmenterConfig::default()).len(),
            2
        );
        let input = words(&["Hello", "there"], 0.4);
        let turns = [
            SpeakerTurn::new(0.0, 0.4, "a"),
            SpeakerTurn::new(0.4, 0.8, "b"),
        ];
        let lines = segment_words_with_turns(&input, &turns, &SegmenterConfig::default());
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1].speaker.as_deref(), Some("b"));
    }

    #[test]
    fn long_lines_split_near_pauses_and_respect_limits() {
        let texts: Vec<String> = (0..40).map(|index| format!("word{index}")).collect();
        let input = words(&texts.iter().map(String::as_str).collect::<Vec<_>>(), 0.5);
        let lines = segment_words_into_lines(
            &input,
            &SegmenterConfig {
                max_duration_sec: 8.0,
                ..SegmenterConfig::default()
            },
        );
        assert!(lines.len() >= 3);
        assert!(lines
            .iter()
            .all(|line| line.end_sec - line.start_sec <= 8.0));
    }

    #[test]
    fn character_limit_splits_even_short_word_lists() {
        let input = words(
            &["extraordinary", "remarkable", "exceptional", "outstanding"],
            0.5,
        );
        let lines = segment_words_into_lines(
            &input,
            &SegmenterConfig {
                max_chars: 30,
                ..SegmenterConfig::default()
            },
        );
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn collapses_decoding_loops_but_keeps_natural_repetition() {
        let three = words(&["yeah", "yeah", "yeah", "now"], 0.3);
        assert_eq!(collapse_asr_loops(&three, 3).len(), 4);
        let six = words(&["B.I.", "B.I.", "B.I.", "B.I.", "B.I.", "B.I."], 0.3);
        assert_eq!(collapse_asr_loops(&six, 3).len(), 1);
    }

    #[test]
    fn cleans_debris_and_glues_word_pieces() {
        let input = vec![
            TimedWord::new(0.0, 0.2, " A"),
            TimedWord::new(0.2, 0.4, ".I."),
            TimedWord::new(0.4, 0.5, " =#"),
            TimedWord::new(0.5, 0.7, " Wellсем"),
        ];
        let cleaned = clean_timed_words(&input, Some("en"));
        assert_eq!(cleaned.len(), 2);
        assert_eq!(cleaned[0].text, " A.I.");
        assert_eq!(cleaned[1].text.trim(), "Well");
    }

    #[test]
    fn tidies_punctuation_capitalization_and_impossible_rates() {
        assert_eq!(tidy_punctuation("at your place.).,"), "at your place.");
        assert_eq!(tidy_punctuation("Wait..."), "Wait...");
        let input = words(&["hello", "world"], 0.01);
        assert!(segment_words_into_lines(&input, &SegmenterConfig::default()).is_empty());
        let input = words(&["i'm", "here"], 0.4);
        assert_eq!(
            segment_words_into_lines(&input, &SegmenterConfig::default())[0].text,
            "I'm here"
        );
    }
}
