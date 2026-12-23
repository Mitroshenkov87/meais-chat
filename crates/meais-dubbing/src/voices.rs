use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    str::FromStr,
    sync::OnceLock,
};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    actor_voice::cosine_similarity,
    audio::{peak, rms, WavAudio},
    script::ScriptLine,
    Result,
};

pub const REFERENCE_MIN_SEC: f64 = 5.0;
pub const REFERENCE_MAX_SEC: f64 = 15.0;
pub const REFERENCE_PREFERRED_LINE_SEC: f64 = 3.0;
pub const REFERENCE_MIN_LINE_SEC: f64 = 1.5;
pub const REFERENCE_MIN_SIMILARITY: f32 = 0.75;
pub const REFERENCE_MAX_WORD_ERROR_RATE: f32 = 0.35;
pub const REFERENCE_PADDING_SEC: f64 = 0.12;
pub const REFERENCE_FADE_SEC: f64 = 0.01;
pub const REFERENCE_GAP_SEC: f64 = 0.25;
pub const REFERENCE_SHOUT_DB: f32 = 6.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceGender {
    #[default]
    Unknown,
    Female,
    Male,
    NonBinary,
}

impl VoiceGender {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "female" | "f" | "woman" => Self::Female,
            "male" | "m" | "man" => Self::Male,
            "nonbinary" | "non_binary" | "non-binary" | "nb" => Self::NonBinary,
            _ => Self::Unknown,
        }
    }
}

impl FromStr for VoiceGender {
    type Err = std::convert::Infallible;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        Ok(Self::parse(value))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceCatalogEntry {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub gender: VoiceGender,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub base_model: String,
    #[serde(default = "full_adapter_scale")]
    pub adapter_scale: f32,
    #[serde(default)]
    pub path: PathBuf,
    #[serde(default)]
    pub reference_clip: Option<PathBuf>,
    #[serde(default)]
    pub preview: Option<PathBuf>,
    #[serde(default)]
    pub reference_text: String,
    #[serde(default)]
    pub centroid: Option<Vec<f32>>,
    #[serde(default)]
    pub repository_id: String,
}

impl VoiceCatalogEntry {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            language: String::new(),
            gender: VoiceGender::Unknown,
            description: String::new(),
            license: String::new(),
            base_model: String::new(),
            adapter_scale: 1.0,
            path: PathBuf::new(),
            reference_clip: None,
            preview: None,
            reference_text: String::new(),
            centroid: None,
            repository_id: String::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VoiceLibrary {
    pub root: PathBuf,
    pub voices: Vec<VoiceCatalogEntry>,
}

impl VoiceLibrary {
    pub fn new(voices: Vec<VoiceCatalogEntry>) -> Self {
        let mut library = Self {
            root: PathBuf::new(),
            voices,
        };
        library.sort();
        library
    }

    pub fn load(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(_) => {
                return Ok(Self {
                    root: root.to_path_buf(),
                    voices: Vec::new(),
                })
            }
        };
        let mut folders: Vec<PathBuf> = entries
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_dir()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| !name.starts_with('.'))
            })
            .collect();
        folders.sort();
        let mut voices = Vec::new();
        for folder in folders {
            if !folder.join("adapter_model.safetensors").is_file()
                || !folder.join("adapter_config.json").is_file()
            {
                continue;
            }
            let info = read_json_object(&folder.join("voice.json"));
            let metadata = read_json_object(&folder.join("training_meta.json"));
            let id = folder
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .to_owned();
            let name = string_field(&info, "name")
                .or_else(|| string_field(&info, "voice_name"))
                .unwrap_or_else(|| id.clone());
            let reference = folder.join("ref_sample.wav");
            let preview = folder.join("preview.wav");
            let reference_clip = reference.is_file().then_some(reference.clone());
            let preview = if preview.is_file() {
                Some(preview)
            } else {
                reference_clip.clone()
            };
            let adapter_scale = info
                .get("adapter_scale")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite())
                .map_or(1.0, |value| {
                    ((value.clamp(0.1, 1.0) * 100.0).round() / 100.0) as f32
                });
            voices.push(VoiceCatalogEntry {
                id,
                name,
                language: string_field(&info, "language").unwrap_or_default(),
                gender: VoiceGender::parse(
                    &string_field(&info, "gender")
                        .or_else(|| string_field(&info, "voice_type"))
                        .unwrap_or_default(),
                ),
                description: string_field(&info, "description").unwrap_or_default(),
                license: string_field(&info, "license").unwrap_or_default(),
                base_model: string_field(&info, "base_model").unwrap_or_default(),
                adapter_scale,
                path: folder,
                reference_clip,
                preview,
                reference_text: string_field(&metadata, "ref_sample_text").unwrap_or_default(),
                centroid: None,
                repository_id: string_field(&info, "repo_id").unwrap_or_default(),
            });
        }
        let mut library = Self {
            root: root.to_path_buf(),
            voices,
        };
        library.sort();
        Ok(library)
    }

    pub fn get(&self, voice_id: &str) -> Option<&VoiceCatalogEntry> {
        self.voices.iter().find(|voice| voice.id == voice_id)
    }

    pub fn default_single_voice(&self, target_language: &str) -> Option<&VoiceCatalogEntry> {
        self.voices
            .iter()
            .filter(|voice| voice.reference_clip.is_some())
            .find(|voice| language_matches(&voice.language, target_language))
    }

    fn sort(&mut self) {
        self.voices.sort_by(|left, right| {
            left.name
                .to_lowercase()
                .cmp(&right.name.to_lowercase())
                .then_with(|| left.id.cmp(&right.id))
        });
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceSelection {
    pub voice_id: String,
    pub name: String,
    pub reference_clip: Option<PathBuf>,
    pub adapter_scale: f32,
    pub similarity: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefClipAssessment {
    pub ok: bool,
    pub drop_index: Option<usize>,
    pub reference_text: String,
    pub word_error_rate: f32,
    pub extra_leading_words: bool,
    pub duration_sec: f64,
    pub peak_db: f32,
    pub rms_db: f32,
}

pub fn pick_voice_for_speaker(
    library: &VoiceLibrary,
    target_language: &str,
    gender: VoiceGender,
    speaker_embedding: Option<&[f32]>,
) -> Option<VoiceSelection> {
    let language_pool: Vec<_> = library
        .voices
        .iter()
        .filter(|voice| language_matches(&voice.language, target_language))
        .collect();
    let pool: Vec<_> = if language_pool.is_empty() {
        library.voices.iter().collect()
    } else {
        language_pool
    };
    let gender_pool: Vec<_> = pool
        .iter()
        .copied()
        .filter(|voice| {
            gender == VoiceGender::Unknown
                || voice.gender == VoiceGender::Unknown
                || voice.gender == gender
        })
        .collect();
    let pool = if gender_pool.is_empty() {
        pool
    } else {
        gender_pool
    };
    let mut scored: Vec<_> = pool
        .iter()
        .map(|voice| {
            let similarity = speaker_embedding
                .zip(voice.centroid.as_deref())
                .map(|(actor, centroid)| cosine_similarity(actor, centroid));
            (*voice, similarity)
        })
        .collect();
    if speaker_embedding.is_some() {
        scored.sort_by(|left, right| {
            right
                .1
                .unwrap_or(-1.0)
                .total_cmp(&left.1.unwrap_or(-1.0))
                .then_with(|| left.0.name.to_lowercase().cmp(&right.0.name.to_lowercase()))
        });
    }
    scored.first().map(|(voice, similarity)| VoiceSelection {
        voice_id: voice.id.clone(),
        name: voice.name.clone(),
        reference_clip: voice.reference_clip.clone(),
        adapter_scale: voice.adapter_scale,
        similarity: *similarity,
    })
}

pub fn pick_reference_lines(
    lines: &[ScriptLine],
    speaker: Option<&str>,
    max_seconds: f64,
) -> Vec<ScriptLine> {
    pick_reference_lines_with_embeddings(lines, speaker, max_seconds, None, None)
}

pub fn pick_reference_lines_with_embeddings(
    lines: &[ScriptLine],
    speaker: Option<&str>,
    max_seconds: f64,
    speech_audio: Option<&WavAudio>,
    embeddings: Option<&BTreeMap<usize, Vec<f32>>>,
) -> Vec<ScriptLine> {
    let candidates: Vec<_> = lines
        .iter()
        .filter(|line| {
            !line.keep_original
                && speaker.is_none_or(|speaker| line.speaker.as_deref() == Some(speaker))
                && line.duration_sec() >= REFERENCE_MIN_LINE_SEC - 1e-6
        })
        .collect();
    if candidates.is_empty() || max_seconds <= 0.0 {
        return Vec::new();
    }
    let anchor = candidates
        .iter()
        .max_by(|left, right| {
            left.duration_sec()
                .total_cmp(&right.duration_sec())
                .then_with(|| right.start_sec.total_cmp(&left.start_sec))
        })
        .copied()
        .expect("nonempty candidates");
    let anchor_embedding = embeddings.and_then(|embeddings| embeddings.get(&anchor.id));
    let anchor_rms = speech_audio
        .map(|audio| median_rms(&segment_samples(audio, anchor), audio.sample_rate))
        .unwrap_or(0.0);
    let pool: Vec<_> = candidates
        .into_iter()
        .filter(|line| {
            if line.id != anchor.id {
                if let Some(similarity) =
                    anchor_embedding.zip(embeddings.and_then(|embeddings| embeddings.get(&line.id)))
                {
                    if cosine_similarity(similarity.0, similarity.1) < REFERENCE_MIN_SIMILARITY {
                        return false;
                    }
                }
            }
            if line.duration_sec() < REFERENCE_PREFERRED_LINE_SEC {
                if let Some(audio) = speech_audio {
                    if is_shouted(&segment_samples(audio, line), audio.sample_rate, anchor_rms) {
                        return false;
                    }
                }
            }
            true
        })
        .collect();
    let mut long: Vec<_> = pool
        .iter()
        .copied()
        .filter(|line| line.duration_sec() >= REFERENCE_PREFERRED_LINE_SEC - 1e-6)
        .collect();
    let mut short: Vec<_> = pool
        .into_iter()
        .filter(|line| line.duration_sec() < REFERENCE_PREFERRED_LINE_SEC - 1e-6)
        .collect();
    long.sort_by(|left, right| right.duration_sec().total_cmp(&left.duration_sec()));
    short.sort_by(|left, right| right.duration_sec().total_cmp(&left.duration_sec()));
    let mut selected = Vec::new();
    let mut total = 0.0;
    for line in long {
        if total + line.duration_sec() <= max_seconds + 1e-6 {
            total += line.duration_sec();
            selected.push(line);
        }
    }
    if total < REFERENCE_MIN_SEC {
        for line in short {
            if total + line.duration_sec() <= max_seconds + 1e-6 {
                total += line.duration_sec();
                selected.push(line);
                if total >= REFERENCE_MIN_SEC {
                    break;
                }
            }
        }
    }
    selected.sort_by(|left, right| left.start_sec.total_cmp(&right.start_sec));
    selected.into_iter().cloned().collect()
}

pub fn build_reference_clip_from_segments(
    lines: &[ScriptLine],
    speech_audio: &WavAudio,
) -> Result<(WavAudio, String)> {
    build_reference_clip_with_bounds(lines, speech_audio, lines)
}

pub fn build_reference_clip_with_bounds(
    lines: &[ScriptLine],
    speech_audio: &WavAudio,
    bounds: &[ScriptLine],
) -> Result<(WavAudio, String)> {
    speech_audio.validate()?;
    let mono = speech_audio.mono_samples();
    let sample_rate = speech_audio.sample_rate;
    let mut ordered: Vec<_> = lines.iter().collect();
    ordered.sort_by(|left, right| left.start_sec.total_cmp(&right.start_sec));
    let gap = vec![0.0; (REFERENCE_GAP_SEC * f64::from(sample_rate)).round() as usize];
    let mut parts = Vec::new();
    for line in ordered {
        let (start, end) = chunk_span(line, bounds, mono.len(), sample_rate);
        if end > start {
            let mut segment = mono[start..end].to_vec();
            fade(&mut segment, sample_rate);
            parts.push(segment);
            parts.push(gap.clone());
        }
    }
    let mut samples = if parts.is_empty() {
        Vec::new()
    } else {
        parts.pop();
        parts.into_iter().flatten().collect()
    };
    let audio_peak = peak(&samples);
    if audio_peak > 0.9 {
        for sample in &mut samples {
            *sample *= 0.9 / audio_peak;
        }
    }
    let text = lines
        .iter()
        .map(|line| line.text.trim())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    Ok((WavAudio::new(samples, sample_rate, 1)?, text))
}

pub fn assess_reference_clip(
    audio: &WavAudio,
    lines: &[ScriptLine],
    hypothesis: &str,
) -> RefClipAssessment {
    let joined = lines
        .iter()
        .map(|line| line.text.trim())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let hypothesis = hypothesis.trim();
    let error = word_error_rate(&joined, hypothesis);
    let leading = extra_leading_words(&joined, hypothesis);
    let mono = audio.mono_samples();
    let audio_peak = peak(&mono);
    let audio_rms = rms(&mono);
    let audio_ok = audio.sample_rate > 0
        && !mono.is_empty()
        && mono.iter().all(|sample| sample.is_finite())
        && audio_peak > 0.0;
    let ok =
        audio_ok && !hypothesis.is_empty() && error <= REFERENCE_MAX_WORD_ERROR_RATE && !leading;
    let reference_text = if ok {
        hypothesis.to_owned()
    } else {
        joined.clone()
    };
    let drop_index = (!ok)
        .then(|| worst_chunk(lines, hypothesis, leading))
        .flatten();
    RefClipAssessment {
        ok,
        drop_index,
        reference_text,
        word_error_rate: error,
        extra_leading_words: leading,
        duration_sec: audio.duration_sec(),
        peak_db: 20.0 * (audio_peak + 1e-12).log10(),
        rms_db: 20.0 * (audio_rms + 1e-12).log10(),
    }
}

pub fn reference_log(line_count: usize, seconds: f64, status: &str) -> String {
    format!("reference: {line_count} lines, {seconds:.1} s, check {status}")
}

fn language_matches(voice_language: &str, target_language: &str) -> bool {
    let voice = voice_language.get(..2).unwrap_or(voice_language);
    let target = target_language.get(..2).unwrap_or(target_language);
    !target.is_empty() && voice.eq_ignore_ascii_case(target)
}

fn read_json_object(path: &Path) -> Value {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(text.trim_start_matches('\u{feff}')).ok())
        .filter(|value: &Value| value.is_object())
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()))
}

fn string_field(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn segment_samples(audio: &WavAudio, line: &ScriptLine) -> Vec<f32> {
    audio.range(line.start_sec, line.end_sec).mono_samples()
}

fn median_rms(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.is_empty() || sample_rate == 0 {
        return 0.0;
    }
    let frame = ((0.03 * f64::from(sample_rate)) as usize).max(1);
    let mut values: Vec<f32> = samples.chunks(frame).map(rms).collect();
    values.sort_by(f32::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn is_shouted(samples: &[f32], sample_rate: u32, anchor_rms: f32) -> bool {
    if anchor_rms <= 1e-8 || samples.is_empty() {
        return false;
    }
    20.0 * ((median_rms(samples, sample_rate) + 1e-12) / anchor_rms).log10() > REFERENCE_SHOUT_DB
}

fn chunk_span(
    line: &ScriptLine,
    bounds: &[ScriptLine],
    sample_count: usize,
    sample_rate: u32,
) -> (usize, usize) {
    let duration = sample_count as f64 / f64::from(sample_rate.max(1));
    let mut previous_end = 0.0_f64;
    let mut next_start = duration;
    for other in bounds {
        if other.id == line.id {
            continue;
        }
        if other.end_sec <= line.start_sec + 1e-3 {
            previous_end = previous_end.max(other.end_sec);
        }
        if other.start_sec >= line.end_sec - 1e-3 {
            next_start = next_start.min(other.start_sec);
        }
    }
    let start = previous_end.max(line.start_sec - REFERENCE_PADDING_SEC);
    let end = next_start.min(line.end_sec + REFERENCE_PADDING_SEC);
    let to_frame = |seconds: f64| {
        (seconds * f64::from(sample_rate))
            .round()
            .clamp(0.0, sample_count as f64) as usize
    };
    let mut start = to_frame(start);
    let mut end = to_frame(end);
    if end <= start {
        start = to_frame(line.start_sec);
        end = to_frame(line.end_sec);
    }
    (start, end)
}

fn fade(samples: &mut [f32], sample_rate: u32) {
    let count =
        (samples.len() / 2).min((REFERENCE_FADE_SEC * f64::from(sample_rate)).round() as usize);
    for index in 0..count {
        let gain = index as f32 / (count.saturating_sub(1)).max(1) as f32;
        samples[index] *= gain;
        let last = samples.len() - 1 - index;
        samples[last] *= gain;
    }
}

fn words(text: &str) -> Vec<String> {
    static WORDS: OnceLock<Regex> = OnceLock::new();
    WORDS
        .get_or_init(|| Regex::new(r"[\w']+").expect("word regex"))
        .find_iter(&text.to_lowercase())
        .map(|word| word.as_str().to_owned())
        .collect()
}

fn word_error_rate(reference: &str, hypothesis: &str) -> f32 {
    let reference = words(reference);
    let hypothesis = words(hypothesis);
    if reference.is_empty() {
        return if hypothesis.is_empty() { 0.0 } else { 1.0 };
    }
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    for (row, left) in reference.iter().enumerate() {
        let mut current = vec![row + 1];
        for (column, right) in hypothesis.iter().enumerate() {
            current.push(
                (previous[column + 1] + 1)
                    .min(current[column] + 1)
                    .min(previous[column] + usize::from(left != right)),
            );
        }
        previous = current;
    }
    previous[hypothesis.len()] as f32 / reference.len() as f32
}

fn extra_leading_words(reference: &str, hypothesis: &str) -> bool {
    let reference = words(reference);
    let hypothesis = words(hypothesis);
    if reference.is_empty() || hypothesis.is_empty() || reference[0] == hypothesis[0] {
        return false;
    }
    hypothesis[1..].contains(&reference[0])
}

fn worst_chunk(lines: &[ScriptLine], hypothesis: &str, leading: bool) -> Option<usize> {
    if lines.is_empty() {
        return None;
    }
    if leading {
        return Some(0);
    }
    let heard = words(hypothesis);
    lines
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| {
            let score = |line: &ScriptLine| {
                let words = words(&line.text);
                if words.is_empty() {
                    0.0
                } else {
                    words.iter().filter(|word| heard.contains(word)).count() as f32
                        / words.len() as f32
                }
            };
            score(left).total_cmp(&score(right))
        })
        .map(|(index, _)| index)
}

const fn full_adapter_scale() -> f32 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::script::ScriptLine;

    fn line(id: usize, start: f64, end: f64, speaker: &str, text: &str) -> ScriptLine {
        let mut line = ScriptLine::new(start, end, text);
        line.id = id;
        line.speaker = Some(speaker.into());
        line
    }

    #[test]
    fn library_discovers_complete_voices_and_clamps_adapter_scale() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let voice = directory.path().join("voice-a");
        fs::create_dir_all(&voice).expect("voice directory");
        fs::write(voice.join("adapter_model.safetensors"), b"adapter").expect("adapter");
        fs::write(voice.join("adapter_config.json"), b"{}").expect("config");
        fs::write(voice.join("ref_sample.wav"), b"wav").expect("reference");
        fs::write(
            voice.join("voice.json"),
            r#"{"name":"Anna","language":"ru-RU","gender":"female","adapter_scale":4}"#,
        )
        .expect("voice metadata");
        fs::write(
            voice.join("training_meta.json"),
            r#"{"ref_sample_text":"Привет"}"#,
        )
        .expect("training metadata");
        fs::create_dir_all(directory.path().join("incomplete")).expect("incomplete voice");
        let library = VoiceLibrary::load(directory.path()).expect("library");
        assert_eq!(library.voices.len(), 1);
        assert_eq!(library.voices[0].name, "Anna");
        assert_eq!(library.voices[0].gender, VoiceGender::Female);
        assert_eq!(library.voices[0].adapter_scale, 1.0);
        assert_eq!(
            library.default_single_voice("ru").expect("default").id,
            "voice-a"
        );
        assert!(library.default_single_voice("de").is_none());
    }

    #[test]
    fn voice_selection_prefers_language_gender_and_centroid_similarity() {
        let mut near = VoiceCatalogEntry::new("near", "Near");
        near.language = "en".into();
        near.gender = VoiceGender::Female;
        near.centroid = Some(vec![1.0, 0.1]);
        let mut far = VoiceCatalogEntry::new("far", "Far");
        far.language = "en".into();
        far.gender = VoiceGender::Female;
        far.centroid = Some(vec![0.0, 1.0]);
        let mut wrong_language = VoiceCatalogEntry::new("wrong", "Wrong");
        wrong_language.language = "de".into();
        wrong_language.gender = VoiceGender::Female;
        wrong_language.centroid = Some(vec![1.0, 0.0]);
        let library = VoiceLibrary::new(vec![far, wrong_language, near]);
        let selected =
            pick_voice_for_speaker(&library, "en-US", VoiceGender::Female, Some(&[1.0, 0.0]))
                .expect("selected voice");
        assert_eq!(selected.voice_id, "near");
        assert!(selected.similarity.expect("score") > 0.9);
    }

    #[test]
    fn reference_selection_uses_long_lines_then_short_lines_only_to_minimum() {
        let lines = vec![
            line(1, 0.0, 3.0, "a", "first"),
            line(2, 3.0, 6.0, "a", "second"),
            line(3, 6.0, 8.0, "a", "short"),
            line(4, 8.0, 13.0, "b", "other speaker"),
        ];
        let selected = pick_reference_lines(&lines, Some("a"), 15.0);
        assert_eq!(
            selected.iter().map(|line| line.id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        let lines = vec![
            line(1, 0.0, 3.0, "a", "long"),
            line(2, 3.0, 5.0, "a", "short one"),
            line(3, 5.0, 6.4, "a", "too short"),
        ];
        let selected = pick_reference_lines(&lines, Some("a"), 15.0);
        assert_eq!(
            selected.iter().map(|line| line.id).collect::<Vec<_>>(),
            vec![1, 2]
        );
    }

    #[test]
    fn reference_selection_rejects_different_embedding() {
        let lines = vec![
            line(1, 0.0, 5.0, "a", "anchor"),
            line(2, 5.0, 10.0, "a", "different voice"),
        ];
        let embeddings = BTreeMap::from([(1, vec![1.0, 0.0]), (2, vec![0.0, 1.0])]);
        let selected =
            pick_reference_lines_with_embeddings(&lines, Some("a"), 15.0, None, Some(&embeddings));
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].id, 1);
    }

    #[test]
    fn reference_build_concatenates_pads_fades_and_normalizes() {
        let lines = vec![line(1, 0.1, 0.2, "a", "One"), line(2, 0.4, 0.5, "a", "Two")];
        let audio = WavAudio::new(vec![1.0; 1_000], 1_000, 1).expect("audio");
        let (reference, text) =
            build_reference_clip_from_segments(&lines, &audio).expect("reference");
        assert_eq!(text, "One Two");
        assert_eq!(reference.channels, 1);
        assert_eq!(reference.frame_count(), 320 + 250 + 340);
        assert_eq!(reference.samples[0], 0.0);
        assert!(peak(&reference.samples) <= 0.9);
        assert!(reference.samples[320..570]
            .iter()
            .all(|sample| *sample == 0.0));
    }

    #[test]
    fn assessment_checks_transcription_audio_and_worst_line() {
        let lines = vec![
            line(1, 0.0, 1.0, "a", "Hello world"),
            line(2, 1.0, 2.0, "a", "Good night"),
        ];
        let audio = WavAudio::new(vec![0.2; 100], 100, 1).expect("audio");
        let good = assess_reference_clip(&audio, &lines, "hello world good night");
        assert!(good.ok);
        assert_eq!(good.word_error_rate, 0.0);
        assert_eq!(good.reference_text, "hello world good night");
        assert!(good.rms_db.is_finite());
        let bad = assess_reference_clip(&audio, &lines, "hello world completely different");
        assert!(!bad.ok);
        assert_eq!(bad.drop_index, Some(1));
        assert!(bad.word_error_rate > REFERENCE_MAX_WORD_ERROR_RATE);
        let leading = assess_reference_clip(&audio, &lines, "um hello world good night");
        assert!(leading.extra_leading_words);
        assert_eq!(leading.drop_index, Some(0));
        let silent = WavAudio::new(vec![0.0; 100], 100, 1).expect("silence");
        assert!(!assess_reference_clip(&silent, &lines, "hello world good night").ok);
    }

    #[test]
    fn word_error_rate_handles_substitutions_and_empty_text() {
        assert_eq!(word_error_rate("Hello, world!", "hello world"), 0.0);
        assert_eq!(word_error_rate("a b c d", "a x c d"), 0.25);
        assert_eq!(word_error_rate("", ""), 0.0);
        assert_eq!(word_error_rate("", "word"), 1.0);
    }
}
