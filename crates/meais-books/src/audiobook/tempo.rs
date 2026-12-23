use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::audiobook::audio::AudioBuffer;
use crate::{BooksError, Result};

pub const MODES: [&str; 3] = ["unhurried", "thoughtful", "standard"];
pub const TAGS: [&str; 3] = ["slow", "normal", "fast"];
pub const MIN_TAG_CLIPS: usize = 12;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TempoTag {
    Slow,
    #[default]
    Normal,
    Fast,
}

impl TempoTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Slow => "slow",
            Self::Normal => "normal",
            Self::Fast => "fast",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "slow" => Some(Self::Slow),
            "normal" => Some(Self::Normal),
            "fast" => Some(Self::Fast),
            _ => None,
        }
    }
}

pub fn normalize_mode(value: &str) -> Result<&'static str> {
    let mode = value.trim().to_ascii_lowercase();
    match mode.as_str() {
        "unhurried" => Ok("unhurried"),
        "thoughtful" | "" => Ok("thoughtful"),
        "standard" => Ok("standard"),
        _ => Err(BooksError::invalid_input(
            "tempo mode",
            format!("expected unhurried, thoughtful, or standard; got {value}"),
        )),
    }
}

pub fn mode_to_tag(mode: &str) -> Result<TempoTag> {
    match normalize_mode(mode)? {
        "unhurried" => Ok(TempoTag::Slow),
        "thoughtful" => Ok(TempoTag::Normal),
        "standard" => Ok(TempoTag::Fast),
        _ => unreachable!("mode was normalized"),
    }
}

pub fn clamp_fine(value: i32) -> i32 {
    value.clamp(-10, 10)
}

pub fn spoken_chars(text: &str) -> usize {
    let words: Vec<usize> = text
        .split_whitespace()
        .filter_map(|word| {
            let count = word
                .chars()
                .filter(|character| character.is_alphanumeric())
                .count();
            (count > 0).then_some(count)
        })
        .collect();
    words.iter().sum::<usize>() + words.len().saturating_sub(1)
}

pub fn syllable_count(text: &str) -> usize {
    text.split_whitespace()
        .filter(|word| word.chars().any(|character| character.is_alphanumeric()))
        .map(|word| {
            let lower = word.to_lowercase();
            if lower
                .chars()
                .any(|character| "аеёиоуыэюя".contains(character))
            {
                return lower
                    .chars()
                    .filter(|character| "аеёиоуыэюя".contains(*character))
                    .count()
                    .max(1);
            }
            let mut groups = 0;
            let mut previous_vowel = false;
            for character in lower.chars() {
                let vowel = "aeiouy".contains(character);
                if vowel && !previous_vowel {
                    groups += 1;
                }
                previous_vowel = vowel;
            }
            if groups > 1 && lower.ends_with('e') && !lower.ends_with("le") {
                groups -= 1;
            }
            groups.max(1)
        })
        .sum()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeakingRate {
    pub chars_per_second: f32,
    pub syllables_per_second: f32,
    pub words_per_minute: f32,
}

pub fn measure_speaking_rate(text: &str, speech_seconds: f32) -> SpeakingRate {
    if !speech_seconds.is_finite() || speech_seconds <= 0.0 {
        return SpeakingRate::default();
    }
    let words = text
        .split_whitespace()
        .filter(|word| word.chars().any(|character| character.is_alphanumeric()))
        .count();
    SpeakingRate {
        chars_per_second: spoken_chars(text) as f32 / speech_seconds,
        syllables_per_second: syllable_count(text) as f32 / speech_seconds,
        words_per_minute: words as f32 * 60.0 / speech_seconds,
    }
}

pub fn speech_seconds(audio: &AudioBuffer) -> Result<f32> {
    audio.validate()?;
    let channels = usize::from(audio.channels);
    let hop = (audio.sample_rate as usize / 100).max(1);
    let frames: Vec<f32> = audio
        .samples
        .chunks(channels * hop)
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            20.0 * (frame.iter().map(|sample| sample * sample).sum::<f32>() / frame.len() as f32)
                .sqrt()
                .max(1e-9)
                .log10()
        })
        .collect();
    let Some(maximum) = frames.iter().copied().reduce(f32::max) else {
        return Ok(0.0);
    };
    let voiced: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter_map(|(index, db)| (*db > maximum - 35.0).then_some(index))
        .collect();
    let (Some(first), Some(last)) = (voiced.first(), voiced.last()) else {
        return Ok(0.0);
    };
    Ok((last - first + 1) as f32 * hop as f32 / audio.sample_rate as f32)
}

pub fn auto_tag(rate: Option<f32>, reference: f32) -> TempoTag {
    let Some(rate) = rate.filter(|rate| rate.is_finite() && *rate > 0.0) else {
        return TempoTag::Normal;
    };
    if reference <= 0.0 {
        TempoTag::Normal
    } else if rate < reference * 0.93 {
        TempoTag::Slow
    } else if rate > reference * 1.07 {
        TempoTag::Fast
    } else {
        TempoTag::Normal
    }
}

pub fn classify_tempo(chars_per_second: f32, reference: f32) -> TempoTag {
    auto_tag(Some(chars_per_second), reference)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipTempoReport {
    pub audio: PathBuf,
    pub speech_seconds: f32,
    pub rate: SpeakingRate,
    pub tempo: TempoTag,
    pub tempo_source: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TagSummary {
    pub clips: usize,
    pub script_clips: usize,
    pub median_chars_per_second: Option<f32>,
    pub median_words_per_minute: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TempoReport {
    pub tags: BTreeMap<String, TagSummary>,
    pub enabled: bool,
    pub reread: Vec<String>,
    pub steps_pct: BTreeMap<String, i32>,
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    })
}

pub fn summarize_tempo(clips: &[ClipTempoReport]) -> TempoReport {
    let mut report = TempoReport::default();
    for tag in TAGS {
        let picked: Vec<_> = clips
            .iter()
            .filter(|clip| clip.tempo.as_str() == tag)
            .collect();
        let mut rates: Vec<f32> = picked
            .iter()
            .map(|clip| clip.rate.chars_per_second)
            .filter(|rate| *rate > 0.0)
            .collect();
        let mut wpm: Vec<f32> = picked
            .iter()
            .map(|clip| clip.rate.words_per_minute)
            .filter(|rate| *rate > 0.0)
            .collect();
        report.tags.insert(
            tag.into(),
            TagSummary {
                clips: picked.len(),
                script_clips: picked
                    .iter()
                    .filter(|clip| clip.tempo_source == "script")
                    .count(),
                median_chars_per_second: median(&mut rates),
                median_words_per_minute: median(&mut wpm),
            },
        );
    }
    report.enabled = report.tags["slow"].clips >= MIN_TAG_CLIPS
        && report.tags["fast"].clips >= MIN_TAG_CLIPS
        && report.tags["normal"].clips >= 1;
    let normal = report.tags["normal"].median_chars_per_second;
    let slow = report.tags["slow"].median_chars_per_second;
    let fast = report.tags["fast"].median_chars_per_second;
    if let (Some(normal), Some(slow)) = (normal, slow) {
        let step = 100.0 * (1.0 - slow / normal);
        report
            .steps_pct
            .insert("unhurried".into(), step.round() as i32);
        if step < 8.0 {
            report.reread.push("unhurried".into());
        }
    }
    if let (Some(normal), Some(fast)) = (normal, fast) {
        let step = 100.0 * (fast / normal - 1.0);
        report.steps_pct.insert("brisk".into(), step.round() as i32);
        if step < 8.0 {
            report.reread.push("brisk".into());
        }
    }
    report
}

pub fn read_tags(dataset: impl AsRef<Path>) -> Result<BTreeMap<String, TempoTag>> {
    let path = dataset.as_ref().join("tempo.csv");
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(BooksError::io(format!("reading {}", path.display()), error)),
    };
    let mut tags = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((name, tag)) = line.split_once('|') {
            if let Some(tag) = TempoTag::parse(tag) {
                tags.insert(
                    Path::new(name.trim())
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    tag,
                );
            }
        }
    }
    Ok(tags)
}

pub fn write_tags(dataset: impl AsRef<Path>, tags: &BTreeMap<String, TempoTag>) -> Result<PathBuf> {
    let path = dataset.as_ref().join("tempo.csv");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    }
    let mut text = String::from("# clip|tempo tag: slow, normal, fast\n");
    for (name, tag) in tags {
        text.push_str(&format!("{name}|{}\n", tag.as_str()));
    }
    fs::write(&path, text)
        .map_err(|error| BooksError::io(format!("writing {}", path.display()), error))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_rate_syllables_and_words() {
        let rate = measure_speaking_rate("Молоко и хлеб на столе.", 2.0);
        assert_eq!(rate.chars_per_second, 11.0);
        assert!(rate.syllables_per_second > 0.0);
        assert_eq!(rate.words_per_minute, 150.0);
        assert_eq!(measure_speaking_rate("text", 0.0), SpeakingRate::default());
        assert_eq!(syllable_count("молоко"), 3);
    }

    #[test]
    fn modes_and_tags_are_stable() {
        assert_eq!(mode_to_tag("unhurried").unwrap(), TempoTag::Slow);
        assert_eq!(mode_to_tag("thoughtful").unwrap(), TempoTag::Normal);
        assert_eq!(mode_to_tag("standard").unwrap(), TempoTag::Fast);
        assert!(mode_to_tag("quick").is_err());
        assert_eq!(classify_tempo(8.0, 10.0), TempoTag::Slow);
        assert_eq!(classify_tempo(12.0, 10.0), TempoTag::Fast);
        assert_eq!(classify_tempo(10.0, 10.0), TempoTag::Normal);
    }

    #[test]
    fn summary_reports_tempo_steps() {
        let clips = [("slow", 8.0), ("normal", 10.0), ("fast", 12.0)]
            .into_iter()
            .map(|(tag, rate)| ClipTempoReport {
                audio: PathBuf::from(format!("{tag}.wav")),
                speech_seconds: 1.0,
                rate: SpeakingRate {
                    chars_per_second: rate,
                    syllables_per_second: rate / 2.0,
                    words_per_minute: rate * 10.0,
                },
                tempo: TempoTag::parse(tag).unwrap(),
                tempo_source: "script".into(),
            })
            .collect::<Vec<_>>();
        let report = summarize_tempo(&clips);
        assert_eq!(report.steps_pct["unhurried"], 20);
        assert_eq!(report.steps_pct["brisk"], 20);
        assert!(report.reread.is_empty());
    }
}
