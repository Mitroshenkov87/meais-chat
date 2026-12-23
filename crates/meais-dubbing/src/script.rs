use std::{collections::BTreeMap, sync::OnceLock};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{
    segmenter::{segment_words_with_turns, SegmenterConfig, SpeakerTurn, TimedWord},
    subtitles_in::{clean_text, is_music, sdh_speaker, SubtitleCue},
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DialogueWindow {
    pub start_sec: f64,
    pub end_sec: f64,
}

impl DialogueWindow {
    pub fn new(start_sec: f64, end_sec: f64) -> Self {
        Self { start_sec, end_sec }
    }

    pub fn duration_sec(self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }

    pub fn overlap_sec(self, other: Self) -> f64 {
        overlap(self.start_sec, self.end_sec, other.start_sec, other.end_sec)
    }
}

pub fn dialogue_windows(
    segments: &[(f64, f64)],
    merge_gap_sec: f64,
    pad_sec: f64,
    min_duration_sec: f64,
    total_sec: Option<f64>,
) -> Vec<DialogueWindow> {
    let mut sorted: Vec<_> = segments
        .iter()
        .copied()
        .filter(|(start, end)| start.is_finite() && end.is_finite() && end > start)
        .collect();
    sorted.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut windows: Vec<DialogueWindow> = Vec::new();
    for (start, end) in sorted {
        let start = (start - pad_sec).max(0.0);
        let mut end = end + pad_sec;
        if let Some(total) = total_sec {
            end = end.min(total.max(0.0));
        }
        if end <= start {
            continue;
        }
        if let Some(previous) = windows.last_mut() {
            if start - previous.end_sec < merge_gap_sec {
                previous.end_sec = previous.end_sec.max(end);
                continue;
            }
        }
        windows.push(DialogueWindow::new(start, end));
    }
    windows.retain(|window| window.duration_sec() >= min_duration_sec);
    for window in &mut windows {
        window.start_sec = (window.start_sec * 1_000.0).round() / 1_000.0;
        window.end_sec = (window.end_sec * 1_000.0).round() / 1_000.0;
    }
    windows
}

pub fn overlap(a_start: f64, a_end: f64, b_start: f64, b_end: f64) -> f64 {
    (a_end.min(b_end) - a_start.max(b_start)).max(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptSource {
    Asr,
    Subtitles,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptLineKind {
    Speech,
    Music,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptLine {
    pub id: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub translation: String,
    pub speaker: Option<String>,
    pub source: ScriptSource,
    pub keep_original: bool,
    pub kind: ScriptLineKind,
    pub tag: Option<String>,
    pub placed_start_sec: Option<f64>,
}

impl ScriptLine {
    pub fn new(start_sec: f64, end_sec: f64, text: impl Into<String>) -> Self {
        Self {
            id: 0,
            start_sec,
            end_sec,
            text: text.into(),
            translation: String::new(),
            speaker: None,
            source: ScriptSource::Asr,
            keep_original: false,
            kind: ScriptLineKind::Speech,
            tag: None,
            placed_start_sec: None,
        }
    }

    pub fn duration_sec(&self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrSegment {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub words: Vec<TimedWord>,
}

impl AsrSegment {
    pub fn new(start_sec: f64, end_sec: f64, text: impl Into<String>) -> Self {
        Self {
            start_sec,
            end_sec,
            text: text.into(),
            words: Vec::new(),
        }
    }
}

pub fn build_script_from_asr(
    segments: &[AsrSegment],
    language: Option<&str>,
    turns: &[SpeakerTurn],
    config: &SegmenterConfig,
) -> Vec<ScriptLine> {
    let mut words = Vec::new();
    for segment in segments {
        if segment.words.is_empty() {
            if !segment.text.trim().is_empty() {
                words.push(TimedWord::new(
                    segment.start_sec,
                    segment.end_sec,
                    format!(" {}", segment.text.trim()),
                ));
            }
        } else {
            words.extend(segment.words.iter().cloned());
        }
    }
    words = crate::segmenter::clean_timed_words(&words, language);
    let mut lines: Vec<_> = segment_words_with_turns(&words, turns, config)
        .into_iter()
        .map(|line| {
            let mut script = ScriptLine::new(line.start_sec, line.end_sec, line.text);
            script.speaker = line.speaker;
            script
        })
        .collect();
    number_lines(&mut lines);
    lines
}

pub fn build_script_from_cues(cues: &[SubtitleCue], target: bool) -> Vec<ScriptLine> {
    let mut lines = Vec::new();
    for cue in cues {
        let music = is_music(&cue.text);
        let text = clean_text(&cue.text);
        if text.is_empty() && !music {
            continue;
        }
        let mut line = ScriptLine::new(cue.start_sec, cue.end_sec, "");
        line.source = ScriptSource::Subtitles;
        line.keep_original = music;
        line.kind = if music {
            ScriptLineKind::Music
        } else {
            ScriptLineKind::Speech
        };
        line.tag = sdh_speaker(&cue.text);
        if target {
            line.translation = text;
        } else {
            line.text = text;
        }
        lines.push(line);
    }
    number_lines(&mut lines);
    lines
}

fn number_lines(lines: &mut [ScriptLine]) {
    lines.sort_by(|left, right| left.start_sec.total_cmp(&right.start_sec));
    for (index, line) in lines.iter_mut().enumerate() {
        line.id = index + 1;
    }
}

pub fn attach_cue_text(lines: &mut [ScriptLine], cues: &[SubtitleCue], target: bool) -> usize {
    let mut attached = 0;
    for line in lines {
        let matching: Vec<_> = cues
            .iter()
            .filter(|cue| {
                overlap(line.start_sec, line.end_sec, cue.start_sec, cue.end_sec)
                    > 0.3 * line.duration_sec().min(cue.duration_sec())
            })
            .collect();
        if matching.is_empty() {
            continue;
        }
        let text = matching
            .iter()
            .map(|cue| clean_text(&cue.text))
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if !text.trim().is_empty() {
            if target {
                line.translation = text.trim().to_owned();
            } else {
                line.text = text.trim().to_owned();
            }
            attached += 1;
        }
        if matching.iter().any(|cue| is_music(&cue.text)) {
            line.keep_original = true;
            line.kind = ScriptLineKind::Music;
        }
        if line.tag.is_none() {
            line.tag = matching.iter().find_map(|cue| sdh_speaker(&cue.text));
        }
    }
    attached
}

pub fn snap_to_dialogue_windows(
    lines: &mut [ScriptLine],
    windows: &[DialogueWindow],
    max_move_sec: f64,
) {
    if windows.is_empty() {
        return;
    }
    for line in lines {
        if let Some(start) = windows
            .iter()
            .map(|window| window.start_sec)
            .min_by(|left, right| {
                (left - line.start_sec)
                    .abs()
                    .total_cmp(&(right - line.start_sec).abs())
            })
        {
            if (start - line.start_sec).abs() <= max_move_sec {
                line.start_sec = start;
            }
        }
        if let Some(end) = windows
            .iter()
            .map(|window| window.end_sec)
            .min_by(|left, right| {
                (left - line.end_sec)
                    .abs()
                    .total_cmp(&(right - line.end_sec).abs())
            })
        {
            if (end - line.end_sec).abs() <= max_move_sec && end > line.start_sec {
                line.end_sec = end;
            }
        }
    }
}

pub fn assign_speakers(lines: &mut [ScriptLine], turns: &[SpeakerTurn]) {
    for line in lines {
        let mut scores: BTreeMap<&str, f64> = BTreeMap::new();
        for turn in turns {
            let overlap = overlap(line.start_sec, line.end_sec, turn.start_sec, turn.end_sec);
            if overlap > 0.0 {
                *scores.entry(&turn.speaker).or_default() += overlap;
            }
        }
        if let Some((speaker, _)) =
            scores
                .into_iter()
                .max_by(|(left_name, left), (right_name, right)| {
                    left.total_cmp(right)
                        .then_with(|| right_name.cmp(left_name))
                })
        {
            line.speaker = Some(speaker.to_owned());
        }
    }
}

pub fn speakers_from_tags(lines: &[ScriptLine], min_coverage: f64) -> BTreeMap<usize, String> {
    let speech: Vec<_> = lines.iter().filter(|line| !line.keep_original).collect();
    let tagged: Vec<_> = speech.iter().filter(|line| line.tag.is_some()).collect();
    let names: std::collections::BTreeSet<_> = tagged
        .iter()
        .filter_map(|line| line.tag.as_ref())
        .map(|tag| tag.to_uppercase())
        .collect();
    if speech.is_empty()
        || (tagged.len() as f64) < min_coverage * speech.len() as f64
        || names.len() < 2
    {
        return BTreeMap::new();
    }
    let first = tagged
        .iter()
        .min_by(|left, right| left.start_sec.total_cmp(&right.start_sec))
        .and_then(|line| line.tag.as_ref())
        .map(|tag| title_case(tag))
        .unwrap_or_default();
    let mut output = BTreeMap::new();
    let mut last = String::new();
    for line in speech {
        if let Some(tag) = &line.tag {
            last = title_case(tag);
        }
        output.insert(
            line.id,
            if last.is_empty() {
                first.clone()
            } else {
                last.clone()
            },
        );
    }
    output
}

fn title_case(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            chars.next().map_or_else(String::new, |first| {
                first
                    .to_uppercase()
                    .chain(chars.flat_map(char::to_lowercase))
                    .collect()
            })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn cluster_speakers(features: &[Vec<f32>], threshold: f32, max_speakers: usize) -> Vec<usize> {
    if features.is_empty() {
        return Vec::new();
    }
    let dimensions = features.iter().map(Vec::len).max().unwrap_or(0);
    if dimensions == 0 {
        return vec![0; features.len()];
    }
    let mut centered = vec![vec![0.0_f32; dimensions]; features.len()];
    for dimension in 0..dimensions {
        let mean = features
            .iter()
            .map(|feature| feature.get(dimension).copied().unwrap_or(0.0))
            .sum::<f32>()
            / features.len() as f32;
        for (row, feature) in centered.iter_mut().zip(features) {
            row[dimension] = feature.get(dimension).copied().unwrap_or(0.0) - mean;
        }
    }
    for row in &mut centered {
        let norm = row
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt()
            .max(1e-9);
        for value in row {
            *value /= norm;
        }
    }
    let mut clusters: Vec<Vec<usize>> = (0..features.len()).map(|index| vec![index]).collect();
    while clusters.len() > 1 {
        let mut best = (0, 1, f32::INFINITY);
        for left in 0..clusters.len() {
            for right in left + 1..clusters.len() {
                let mut distance = 0.0;
                let mut count = 0;
                for &a in &clusters[left] {
                    for &b in &clusters[right] {
                        let cosine = centered[a]
                            .iter()
                            .zip(&centered[b])
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        distance += 1.0 - cosine;
                        count += 1;
                    }
                }
                distance /= count.max(1) as f32;
                if distance < best.2 {
                    best = (left, right, distance);
                }
            }
        }
        if clusters.len() <= max_speakers.max(1) && best.2 > threshold {
            break;
        }
        let right = clusters.remove(best.1);
        clusters[best.0].extend(right);
    }
    clusters.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| left.iter().min().cmp(&right.iter().min()))
    });
    let mut labels = vec![0; features.len()];
    for (label, cluster) in clusters.iter().enumerate() {
        for &index in cluster {
            labels[index] = label;
        }
    }
    labels
}

pub fn estimate_syllables(text: &str, language: &str) -> usize {
    let lowercase = text.to_lowercase();
    let vowels: &str = match language {
        "ru" => "аеёиоуыэюя",
        "de" => "aeiouyäöü",
        _ => "aeiouy",
    };
    if matches!(language, "en" | "de") {
        static ENGLISH_VOWELS: OnceLock<Regex> = OnceLock::new();
        static GERMAN_VOWELS: OnceLock<Regex> = OnceLock::new();
        let regex = if language == "de" {
            GERMAN_VOWELS.get_or_init(|| Regex::new(r"[aeiouyäöü]+").expect("vowel regex"))
        } else {
            ENGLISH_VOWELS.get_or_init(|| Regex::new(r"[aeiouy]+").expect("vowel regex"))
        };
        regex.find_iter(&lowercase).count().max(1)
    } else {
        lowercase
            .chars()
            .filter(|character| vowels.contains(*character))
            .count()
            .max(1)
    }
}

pub fn estimate_spoken_duration(text: &str, language: &str) -> f64 {
    let syllables_per_sec = match language {
        "ru" => 5.6,
        "en" => 5.0,
        "de" => 5.2,
        _ => 5.2,
    };
    let short_pauses = text
        .chars()
        .filter(|character| matches!(character, ',' | ';' | ':'))
        .count();
    let trimmed = text.trim_end_matches(['.', '!', '?', '…', ' ']);
    let sentence_pauses = trimmed
        .chars()
        .filter(|character| matches!(character, '.' | '!' | '?' | '…'))
        .count();
    estimate_syllables(text, language) as f64 / syllables_per_sec
        + short_pauses as f64 * 0.12
        + sentence_pauses as f64 * 0.25
}

pub fn fit_text_to_slot(text: &str, language: &str, slot_sec: f64) -> String {
    if slot_sec <= 0.0 || estimate_spoken_duration(text, language) <= slot_sec + 1e-6 {
        return text.to_owned();
    }
    let mut best = text.to_owned();
    for variant in shorten_text(text, language, 0.7) {
        best = variant;
        if estimate_spoken_duration(&best, language) <= slot_sec + 1e-6 {
            break;
        }
    }
    best
}

pub fn kept_share(variant: &str, text: &str) -> f64 {
    let letters = text
        .chars()
        .filter(|character| character.is_alphanumeric())
        .count();
    if letters == 0 {
        1.0
    } else {
        (variant
            .chars()
            .filter(|character| character.is_alphanumeric())
            .count() as f64
            / letters as f64)
            .min(1.0)
    }
}

pub fn acceptable_variant(variant: &str, text: &str, min_keep: f64) -> bool {
    kept_share(variant, text) >= min_keep && (word_count(variant) >= 2 || word_count(text) < 2)
}

fn word_count(text: &str) -> usize {
    static WORDS: OnceLock<Regex> = OnceLock::new();
    WORDS
        .get_or_init(|| Regex::new(r"\w+").expect("word regex"))
        .find_iter(text)
        .count()
}

pub fn shorten_text(text: &str, language: &str, min_keep: f64) -> Vec<String> {
    let mut output = Vec::new();
    let add = |candidate: String, output: &mut Vec<String>| {
        static SPACE_BEFORE: OnceLock<Regex> = OnceLock::new();
        static SPACES: OnceLock<Regex> = OnceLock::new();
        let candidate = SPACE_BEFORE
            .get_or_init(|| Regex::new(r"\s+([,.!?…])").expect("punctuation regex"))
            .replace_all(&candidate, "$1");
        let mut candidate = SPACES
            .get_or_init(|| Regex::new(r"\s+").expect("space regex"))
            .replace_all(&candidate, " ")
            .trim_matches([' ', ',', ';'])
            .to_owned();
        if let Some(first) = candidate.chars().next() {
            if first.is_lowercase() && text.chars().next().is_some_and(char::is_uppercase) {
                candidate.replace_range(..first.len_utf8(), &first.to_uppercase().to_string());
            }
        }
        if !candidate.is_empty()
            && candidate != text
            && !output.contains(&candidate)
            && acceptable_variant(&candidate, text, min_keep)
        {
            output.push(candidate);
        }
    };
    static PARENTHETICAL: OnceLock<Regex> = OnceLock::new();
    let without_parenthetical = PARENTHETICAL
        .get_or_init(|| Regex::new(r"\s*[(\[][^)\]]*[)\]]").expect("parenthetical regex"))
        .replace_all(text, "")
        .into_owned();
    add(without_parenthetical.clone(), &mut output);
    let fillers: &[&str] = match language {
        "ru" => &[
            "вообще-то",
            "так сказать",
            "послушай",
            "в общем",
            "знаете",
            "знаешь",
            "просто",
            "слушай",
            "как бы",
            "ладно",
            "ведь",
            "ну",
            "вот",
            "же",
        ],
        "en" => &[
            "you know", "actually", "i mean", "really", "just", "well", "okay", "like", "so", "oh",
        ],
        "de" => &[
            "eigentlich",
            "na ja",
            "halt",
            "eben",
            "doch",
            "also",
            "mal",
            "ja",
        ],
        _ => &[],
    };
    let mut shortened = without_parenthetical;
    for filler in fillers {
        let pattern = format!(r"(?i)(^|[\s,]){}([\s,.!?]|$)", regex::escape(filler));
        if let Ok(regex) = Regex::new(&pattern) {
            shortened = regex.replace_all(&shortened, "$1$2").into_owned();
        }
    }
    add(shortened.clone(), &mut output);
    let mut previous = String::new();
    let mut repeated = Vec::new();
    for word in shortened.split_whitespace() {
        let normalized: String = word
            .chars()
            .filter(|character| character.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if normalized.is_empty() || normalized != previous {
            repeated.push(word);
        }
        previous = normalized;
    }
    shortened = repeated.join(" ");
    add(shortened.clone(), &mut output);
    let mut clauses = Vec::new();
    let mut start = 0;
    for (index, character) in shortened.char_indices() {
        if matches!(character, ',' | ';' | ':') {
            clauses.push(&shortened[start..=index]);
            start = index + character.len_utf8();
        }
    }
    if !clauses.is_empty() && start < shortened.len() {
        let candidate = format!(
            "{}.",
            clauses.join(" ").trim_end_matches([',', ';', ':', ' '])
        );
        add(candidate, &mut output);
    }
    output
}

pub fn split_breath_groups(lines: &[ScriptLine]) -> Vec<Vec<ScriptLine>> {
    let mut sorted: Vec<_> = lines.to_vec();
    sorted.sort_by(|left, right| {
        left.start_sec
            .total_cmp(&right.start_sec)
            .then_with(|| left.id.cmp(&right.id))
    });
    let mut groups: Vec<Vec<ScriptLine>> = Vec::new();
    for line in sorted {
        if line.keep_original || line.text.trim().is_empty() {
            continue;
        }
        if let Some(group) = groups.last_mut() {
            let previous = group.last().expect("nonempty group");
            if previous.speaker == line.speaker && line.start_sec - previous.end_sec < 1.2 {
                group.push(line);
                continue;
            }
        }
        groups.push(vec![line]);
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(id: usize, start: f64, end: f64, text: &str) -> ScriptLine {
        let mut line = ScriptLine::new(start, end, text);
        line.id = id;
        line
    }

    #[test]
    fn dialogue_windows_merge_pad_and_drop_short_regions() {
        let windows = dialogue_windows(
            &[(1.0, 2.0), (2.3, 3.0), (6.0, 6.1), (8.0, 9.0)],
            0.6,
            0.15,
            0.3,
            Some(8.9),
        );
        assert_eq!(windows[0], DialogueWindow::new(0.85, 3.15));
        assert_eq!(windows.last().expect("window").end_sec, 8.9);
        assert_eq!(windows.len(), 3);
    }

    #[test]
    fn cue_scripts_mark_music_and_attach_source_text() {
        let mut cues = vec![SubtitleCue::new(0.8, 4.3, "ANNA: Good evening.")];
        cues.push(SubtitleCue::new(18.0, 20.0, "♪ Happy birthday ♪"));
        let mut lines = build_script_from_cues(&cues, true);
        assert_eq!(lines[0].translation, "Good evening.");
        assert_eq!(lines[0].tag.as_deref(), Some("ANNA"));
        assert!(lines[1].keep_original);
        assert_eq!(lines[1].kind, ScriptLineKind::Music);
        let source = [SubtitleCue::new(0.9, 4.2, "Добрый вечер.")];
        assert_eq!(attach_cue_text(&mut lines, &source, false), 1);
        assert_eq!(lines[0].text, "Добрый вечер.");
    }

    #[test]
    fn asr_segments_rebuild_long_lines_and_number_them() {
        let words = (0..40)
            .map(|index| {
                TimedWord::new(
                    index as f64 * 0.5,
                    index as f64 * 0.5 + 0.4,
                    format!(" word{index}"),
                )
            })
            .collect();
        let segment = AsrSegment {
            start_sec: 0.0,
            end_sec: 20.0,
            text: String::new(),
            words,
        };
        let lines = build_script_from_asr(&[segment], Some("en"), &[], &SegmenterConfig::default());
        assert!(lines.len() >= 2);
        assert_eq!(
            lines.iter().map(|line| line.id).collect::<Vec<_>>(),
            (1..=lines.len()).collect::<Vec<_>>()
        );
        assert!(lines.iter().all(|line| line.duration_sec() <= 6.0));
    }

    #[test]
    fn snaps_edges_and_assigns_dominant_speakers() {
        let mut lines = vec![line(1, 0.9, 2.1, "hello")];
        snap_to_dialogue_windows(&mut lines, &[DialogueWindow::new(1.0, 2.0)], 0.2);
        assert_eq!((lines[0].start_sec, lines[0].end_sec), (1.0, 2.0));
        assign_speakers(
            &mut lines,
            &[
                SpeakerTurn::new(1.0, 1.3, "a"),
                SpeakerTurn::new(1.3, 2.0, "b"),
            ],
        );
        assert_eq!(lines[0].speaker.as_deref(), Some("b"));
    }

    #[test]
    fn subtitle_tags_supply_speakers_only_with_coverage() {
        let mut lines = vec![line(1, 0.0, 1.0, "one"), line(2, 1.0, 2.0, "two")];
        lines[0].tag = Some("ANNA".into());
        lines[1].tag = Some("BOB".into());
        let speakers = speakers_from_tags(&lines, 0.6);
        assert_eq!(speakers.get(&1).map(String::as_str), Some("Anna"));
        assert_eq!(speakers.get(&2).map(String::as_str), Some("Bob"));
        lines[1].tag = None;
        assert!(speakers_from_tags(&lines, 0.6).is_empty());
    }

    #[test]
    fn clusters_separate_voice_feature_groups() {
        let mut features = Vec::new();
        for index in 0..5 {
            features.push(vec![1.0 + index as f32 * 0.001, 0.0]);
        }
        for index in 0..3 {
            features.push(vec![0.0, 1.0 + index as f32 * 0.001]);
        }
        let labels = cluster_speakers(&features, 0.35, 8);
        assert_eq!(&labels[..5], &[0, 0, 0, 0, 0]);
        assert_eq!(&labels[5..], &[1, 1, 1]);
    }

    #[test]
    fn estimates_syllables_and_spoken_duration() {
        assert_eq!(estimate_syllables("Hello world", "en"), 3);
        assert_eq!(estimate_syllables("Привет", "ru"), 2);
        assert!(
            estimate_spoken_duration("Привет, как дела?", "ru")
                < estimate_spoken_duration(
                    "Здравствуйте, как поживаете в этот прекрасный вечер?",
                    "ru"
                )
        );
        assert!(
            estimate_spoken_duration("Wait, stop.", "en")
                > estimate_spoken_duration("Wait stop", "en")
        );
    }

    #[test]
    fn shortening_preserves_meaning_and_fits_slots() {
        let text =
            "Ну, знаешь, я просто хотел сказать (тихо), что это было очень, очень важно, понимаешь";
        let variants = shorten_text(text, "ru", 0.7);
        assert!(!variants.is_empty());
        assert!(variants.iter().all(|variant| variant.len() < text.len()));
        assert!(!variants[0].contains("(тихо)"));
        assert!(variants
            .iter()
            .all(|variant| acceptable_variant(variant, text, 0.7)));
        assert!(fit_text_to_slot(text, "ru", 1.0).len() < text.len());
        assert_eq!(fit_text_to_slot("Да.", "ru", 2.0), "Да.");
    }

    #[test]
    fn breath_groups_split_on_speaker_gap_music_and_empty_text() {
        let mut lines = vec![
            line(1, 0.0, 1.0, "one"),
            line(2, 1.5, 2.0, "two"),
            line(3, 4.0, 5.0, "three"),
            line(4, 5.2, 6.0, "four"),
        ];
        lines[0].speaker = Some("a".into());
        lines[1].speaker = Some("a".into());
        lines[2].speaker = Some("a".into());
        lines[3].speaker = Some("b".into());
        let groups = split_breath_groups(&lines);
        assert_eq!(groups.iter().map(Vec::len).collect::<Vec<_>>(), [2, 1, 1]);
    }
}
