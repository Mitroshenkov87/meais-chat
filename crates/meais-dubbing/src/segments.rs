use std::{collections::BTreeSet, fmt, path::PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    config::{LanguageCode, SubtitleFormat},
    DubbingError, Result,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SpeakerId(String);

impl SpeakerId {
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        if value.trim().is_empty()
            || value.len() > 128
            || value.chars().any(|character| character.is_control())
        {
            return Err(DubbingError::invalid_input(
                "speaker identifier",
                "the identifier must contain 1 to 128 printable characters",
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SpeakerId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl TryFrom<String> for SpeakerId {
    type Error = DubbingError;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

impl From<SpeakerId> for String {
    fn from(value: SpeakerId) -> Self {
        value.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceClip {
    pub path: PathBuf,
    pub source_segment_id: Uuid,
    pub duration_ms: u64,
    pub quality_score: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerProfile {
    pub id: SpeakerId,
    #[serde(default)]
    pub reference_clips: Vec<ReferenceClip>,
    pub total_speech_ms: u64,
    pub average_pitch_hz: Option<f32>,
    pub average_energy_db: Option<f32>,
}

impl SpeakerProfile {
    pub fn new(id: SpeakerId) -> Self {
        Self {
            id,
            reference_clips: Vec::new(),
            total_speech_ms: 0,
            average_pitch_hz: None,
            average_energy_db: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self
            .average_pitch_hz
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(DubbingError::invalid_input(
                "speaker profile",
                "average pitch must be finite and positive",
            ));
        }
        if self
            .average_energy_db
            .is_some_and(|value| !value.is_finite())
        {
            return Err(DubbingError::invalid_input(
                "speaker profile",
                "average energy must be finite",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmentQuality {
    pub speech_probability: f32,
    pub signal_to_noise_db: f32,
}

impl SegmentQuality {
    pub fn score(self) -> f32 {
        let snr_score = ((self.signal_to_noise_db + 10.0) / 40.0).clamp(0.0, 1.0);
        self.speech_probability.clamp(0.0, 1.0) * 0.7 + snr_score * 0.3
    }

    fn validate(self) -> Result<()> {
        if !self.speech_probability.is_finite()
            || !(0.0..=1.0).contains(&self.speech_probability)
            || !self.signal_to_noise_db.is_finite()
        {
            return Err(DubbingError::invalid_input(
                "segment quality",
                "speech probability must be in 0..=1 and signal-to-noise ratio must be finite",
            ));
        }
        Ok(())
    }
}

impl Default for SegmentQuality {
    fn default() -> Self {
        Self {
            speech_probability: 1.0,
            signal_to_noise_db: 20.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: Uuid,
    pub speaker: SpeakerId,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub confidence: f32,
    pub quality: SegmentQuality,
    pub reference_audio: Option<PathBuf>,
}

impl TranscriptSegment {
    pub fn new(speaker: SpeakerId, start_ms: u64, end_ms: u64, text: impl Into<String>) -> Self {
        Self {
            id: Uuid::new_v4(),
            speaker,
            start_ms,
            end_ms,
            text: text.into(),
            confidence: 1.0,
            quality: SegmentQuality::default(),
            reference_audio: None,
        }
    }

    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    pub fn validate(&self) -> Result<()> {
        if self.start_ms >= self.end_ms || self.text.trim().is_empty() {
            return Err(DubbingError::invalid_input(
                "transcript segment",
                format!(
                    "segment {} must have positive duration and nonempty text",
                    self.id
                ),
            ));
        }
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(DubbingError::invalid_input(
                "transcript segment",
                "confidence must be between zero and one",
            ));
        }
        self.quality.validate()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiarizedTranscript {
    pub source_language: Option<LanguageCode>,
    #[serde(default)]
    pub speakers: Vec<SpeakerProfile>,
    #[serde(default)]
    pub segments: Vec<TranscriptSegment>,
}

impl DiarizedTranscript {
    pub fn validate(&self) -> Result<()> {
        if self.segments.is_empty() {
            return Err(DubbingError::invalid_input(
                "diarized transcript",
                "at least one transcript segment is required",
            ));
        }
        let mut ids = BTreeSet::new();
        for segment in &self.segments {
            segment.validate()?;
            if !ids.insert(segment.id) {
                return Err(DubbingError::invalid_input(
                    "diarized transcript",
                    format!("duplicate segment identifier {}", segment.id),
                ));
            }
        }
        for speaker in &self.speakers {
            speaker.validate()?;
        }
        Ok(())
    }

    pub fn rebuild_speakers(&mut self) {
        let existing = std::mem::take(&mut self.speakers);
        let mut speakers: Vec<SpeakerProfile> = Vec::new();
        for segment in &self.segments {
            let position = speakers
                .iter()
                .position(|profile| profile.id == segment.speaker);
            let index = position.unwrap_or_else(|| {
                speakers.push(
                    existing
                        .iter()
                        .find(|profile| profile.id == segment.speaker)
                        .cloned()
                        .unwrap_or_else(|| SpeakerProfile::new(segment.speaker.clone())),
                );
                speakers.len() - 1
            });
            speakers[index].total_speech_ms = speakers[index]
                .total_speech_ms
                .saturating_add(segment.duration_ms());
        }
        self.speakers = speakers;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranslatedSegment {
    pub source_segment_id: Uuid,
    pub speaker: SpeakerId,
    pub start_ms: u64,
    pub end_ms: u64,
    pub source_text: String,
    pub translated_text: String,
    pub character_budget: usize,
    pub syllable_budget: usize,
    pub used_fallback: bool,
}

impl TranslatedSegment {
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    pub fn validate(&self) -> Result<()> {
        if self.start_ms >= self.end_ms || self.translated_text.trim().is_empty() {
            return Err(DubbingError::invalid_input(
                "translated segment",
                format!(
                    "segment {} must have positive duration and nonempty translated text",
                    self.source_segment_id
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizedSegment {
    pub source_segment_id: Uuid,
    pub speaker: SpeakerId,
    pub audio_path: PathBuf,
    pub natural_duration_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
}

impl SynthesizedSegment {
    pub fn validate(&self) -> Result<()> {
        if self.audio_path.as_os_str().is_empty()
            || self.natural_duration_ms == 0
            || self.sample_rate == 0
            || !matches!(self.channels, 1 | 2)
        {
            return Err(DubbingError::invalid_input(
                "synthesized segment",
                format!(
                    "segment {} requires an audio path, positive duration, sample rate, and mono or stereo audio",
                    self.source_segment_id
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedSegment {
    pub source_segment_id: Uuid,
    pub speaker: SpeakerId,
    pub target_start_ms: u64,
    pub target_end_ms: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub audio_path: PathBuf,
    pub stretch_rate: f32,
    pub shift_ms: i64,
    pub translated_text: String,
}

impl AlignedSegment {
    pub fn validate(&self) -> Result<()> {
        if self.target_start_ms >= self.target_end_ms
            || self.start_ms >= self.end_ms
            || self.audio_path.as_os_str().is_empty()
            || self.translated_text.trim().is_empty()
            || !self.stretch_rate.is_finite()
            || self.stretch_rate <= 0.0
        {
            return Err(DubbingError::invalid_input(
                "aligned segment",
                format!(
                    "segment {} has invalid timing, audio, text, or rate",
                    self.source_segment_id
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceClipSelector {
    pub min_clip_ms: u64,
    pub max_clip_ms: u64,
    pub target_total_ms: u64,
    pub min_speech_probability: f32,
    pub max_clips: usize,
}

impl ReferenceClipSelector {
    pub fn select(
        &self,
        speaker: &SpeakerId,
        segments: &[TranscriptSegment],
    ) -> Result<Vec<ReferenceClip>> {
        if self.min_clip_ms == 0
            || self.min_clip_ms > self.max_clip_ms
            || self.target_total_ms == 0
            || self.max_clips == 0
            || !self.min_speech_probability.is_finite()
            || !(0.0..=1.0).contains(&self.min_speech_probability)
        {
            return Err(DubbingError::invalid_input(
                "reference clip selector",
                "clip bounds, target duration, probability, and clip count are invalid",
            ));
        }
        let mut candidates: Vec<_> = segments
            .iter()
            .filter(|segment| {
                segment.speaker == *speaker
                    && segment.reference_audio.is_some()
                    && (self.min_clip_ms..=self.max_clip_ms).contains(&segment.duration_ms())
                    && segment.quality.speech_probability >= self.min_speech_probability
            })
            .collect();
        candidates.sort_by(|left, right| {
            right
                .quality
                .score()
                .total_cmp(&left.quality.score())
                .then_with(|| left.start_ms.cmp(&right.start_ms))
                .then_with(|| left.id.cmp(&right.id))
        });
        let mut selected = Vec::new();
        let mut total = 0_u64;
        for segment in candidates.into_iter().take(self.max_clips) {
            let path = segment.reference_audio.clone().ok_or_else(|| {
                DubbingError::InvalidState("a selected reference clip has no path".into())
            })?;
            let duration_ms = segment.duration_ms();
            total = total.saturating_add(duration_ms);
            selected.push(ReferenceClip {
                path,
                source_segment_id: segment.id,
                duration_ms,
                quality_score: segment.quality.score(),
            });
            if total >= self.target_total_ms {
                break;
            }
        }
        Ok(selected)
    }
}

impl Default for ReferenceClipSelector {
    fn default() -> Self {
        Self {
            min_clip_ms: 2_000,
            max_clip_ms: 12_000,
            target_total_ms: 15_000,
            min_speech_probability: 0.75,
            max_clips: 4,
        }
    }
}

pub fn srt_from_translated(segments: &[TranslatedSegment]) -> Result<String> {
    let cues = segments
        .iter()
        .map(|segment| SubtitleCue {
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            text: segment.translated_text.as_str(),
        })
        .collect();
    render_subtitles(SubtitleFormat::Srt, cues)
}

pub fn ass_from_translated(segments: &[TranslatedSegment]) -> Result<String> {
    let cues = segments
        .iter()
        .map(|segment| SubtitleCue {
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            text: segment.translated_text.as_str(),
        })
        .collect();
    render_subtitles(SubtitleFormat::Ass, cues)
}

pub fn srt_from_aligned(segments: &[AlignedSegment]) -> Result<String> {
    let cues = segments
        .iter()
        .map(|segment| SubtitleCue {
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            text: segment.translated_text.as_str(),
        })
        .collect();
    render_subtitles(SubtitleFormat::Srt, cues)
}

pub fn ass_from_aligned(segments: &[AlignedSegment]) -> Result<String> {
    let cues = segments
        .iter()
        .map(|segment| SubtitleCue {
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            text: segment.translated_text.as_str(),
        })
        .collect();
    render_subtitles(SubtitleFormat::Ass, cues)
}

pub fn format_srt_timestamp(milliseconds: u64) -> String {
    let hours = milliseconds / 3_600_000;
    let minutes = milliseconds / 60_000 % 60;
    let seconds = milliseconds / 1_000 % 60;
    let millis = milliseconds % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

pub fn format_ass_timestamp(milliseconds: u64) -> String {
    let hours = milliseconds / 3_600_000;
    let minutes = milliseconds / 60_000 % 60;
    let seconds = milliseconds / 1_000 % 60;
    let centiseconds = milliseconds % 1_000 / 10;
    format!("{hours}:{minutes:02}:{seconds:02}.{centiseconds:02}")
}

#[derive(Clone, Copy)]
struct SubtitleCue<'a> {
    start_ms: u64,
    end_ms: u64,
    text: &'a str,
}

fn render_subtitles(format: SubtitleFormat, mut cues: Vec<SubtitleCue<'_>>) -> Result<String> {
    if cues.is_empty() {
        return Err(DubbingError::invalid_input(
            "subtitles",
            "at least one subtitle cue is required",
        ));
    }
    cues.sort_by_key(|cue| (cue.start_ms, cue.end_ms));
    validate_cue_timeline(&cues)?;
    match format {
        SubtitleFormat::Srt => {
            let mut output = String::new();
            for (index, cue) in cues.iter().enumerate() {
                output.push_str(&format!(
                    "{}\n{} --> {}\n{}\n\n",
                    index + 1,
                    format_srt_timestamp(cue.start_ms),
                    format_srt_timestamp(cue.end_ms),
                    escape_srt_text(cue.text)
                ));
            }
            Ok(output)
        }
        SubtitleFormat::Ass => {
            let mut output = String::from(
                "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n\
                 [V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
                 Style: Dubbed,Sans,48,&H00FFFFFF,&H000000FF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,40,1\n\n\
                 [Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
            );
            for cue in cues {
                output.push_str(&format!(
                    "Dialogue: 0,{},{},Dubbed,,0,0,0,,{}\n",
                    format_ass_timestamp(cue.start_ms),
                    format_ass_timestamp(cue.end_ms),
                    escape_ass_text(cue.text)
                ));
            }
            Ok(output)
        }
    }
}

fn validate_cue_timeline(cues: &[SubtitleCue<'_>]) -> Result<()> {
    let mut previous_end = None;
    for cue in cues {
        if cue.start_ms >= cue.end_ms || cue.text.trim().is_empty() {
            return Err(DubbingError::invalid_input(
                "subtitles",
                "every cue must have positive duration and nonempty text",
            ));
        }
        if previous_end.is_some_and(|end| cue.start_ms < end) {
            return Err(DubbingError::invalid_input(
                "subtitles",
                format!(
                    "cue at {} overlaps the previous cue",
                    format_srt_timestamp(cue.start_ms)
                ),
            ));
        }
        previous_end = Some(cue.end_ms);
    }
    Ok(())
}

fn escape_srt_text(text: &str) -> String {
    text.lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

fn escape_ass_text(text: &str) -> String {
    escape_srt_text(text)
        .replace('{', "\\{")
        .replace('}', "\\}")
        .replace('\n', "\\N")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use uuid::Uuid;

    use super::{
        ass_from_aligned, format_ass_timestamp, format_srt_timestamp, srt_from_aligned,
        AlignedSegment, DiarizedTranscript, ReferenceClipSelector, SegmentQuality, SpeakerId,
        SpeakerProfile, TranscriptSegment, TranslatedSegment,
    };

    fn transcript_segment(
        id: Uuid,
        speaker: &str,
        start_ms: u64,
        end_ms: u64,
        snr_db: f32,
    ) -> TranscriptSegment {
        let mut segment = TranscriptSegment::new(
            SpeakerId::new(speaker).expect("speaker"),
            start_ms,
            end_ms,
            "A line of dialogue",
        );
        segment.id = id;
        segment.reference_audio = Some(PathBuf::from(format!("{id}.wav")));
        segment.quality = SegmentQuality {
            speech_probability: 0.98,
            signal_to_noise_db: snr_db,
        };
        segment
    }

    #[test]
    fn reference_selection_prefers_clean_audio_and_stops_at_target() {
        let speaker = SpeakerId::new("speaker-a").expect("speaker");
        let segments = vec![
            transcript_segment(Uuid::new_v4(), "speaker-a", 0, 5_000, 8.0),
            transcript_segment(Uuid::new_v4(), "speaker-a", 5_000, 11_000, 25.0),
            transcript_segment(Uuid::new_v4(), "speaker-a", 11_000, 17_000, 18.0),
            transcript_segment(Uuid::new_v4(), "speaker-b", 0, 8_000, 30.0),
        ];
        let selected = ReferenceClipSelector {
            target_total_ms: 10_000,
            ..ReferenceClipSelector::default()
        }
        .select(&speaker, &segments)
        .expect("clips");
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].source_segment_id, segments[1].id);
        assert_eq!(
            selected.iter().map(|clip| clip.duration_ms).sum::<u64>(),
            12_000
        );
    }

    #[test]
    fn rebuilding_profiles_accumulates_speech_per_speaker() {
        let mut transcript = DiarizedTranscript {
            source_language: None,
            speakers: vec![SpeakerProfile::new(SpeakerId::new("a").expect("speaker"))],
            segments: vec![
                transcript_segment(Uuid::new_v4(), "a", 0, 2_000, 20.0),
                transcript_segment(Uuid::new_v4(), "a", 2_000, 5_000, 20.0),
                transcript_segment(Uuid::new_v4(), "b", 5_000, 6_000, 20.0),
            ],
        };
        transcript.rebuild_speakers();
        assert_eq!(transcript.speakers.len(), 2);
        assert_eq!(transcript.speakers[0].total_speech_ms, 5_000);
        assert_eq!(transcript.speakers[1].total_speech_ms, 1_000);
    }

    fn aligned(id: Uuid, start_ms: u64, end_ms: u64, text: &str) -> AlignedSegment {
        AlignedSegment {
            source_segment_id: id,
            speaker: SpeakerId::new("speaker-a").expect("speaker"),
            target_start_ms: start_ms,
            target_end_ms: end_ms,
            start_ms,
            end_ms,
            audio_path: PathBuf::from(format!("{id}.wav")),
            stretch_rate: 1.0,
            shift_ms: 0,
            translated_text: text.into(),
        }
    }

    #[test]
    fn srt_is_sorted_and_formats_milliseconds() {
        let output = srt_from_aligned(&[
            aligned(Uuid::new_v4(), 3_723_456, 3_724_000, "Second"),
            aligned(Uuid::new_v4(), 1_000, 2_500, "First"),
        ])
        .expect("SRT");
        assert!(output.starts_with("1\n00:00:01,000 --> 00:00:02,500\nFirst\n"));
        assert!(output.contains("2\n01:02:03,456 --> 01:02:04,000\nSecond"));
        assert_eq!(format_srt_timestamp(3_723_456), "01:02:03,456");
        assert_eq!(format_ass_timestamp(3_723_456), "1:02:03.45");
    }

    #[test]
    fn ass_escapes_line_breaks_and_braces() {
        let output = ass_from_aligned(&[aligned(
            Uuid::new_v4(),
            0,
            2_000,
            "First line\n{second line}",
        )])
        .expect("ASS");
        assert!(output.contains("First line\\N\\{second line\\}"));
        assert!(output.starts_with("[Script Info]"));
    }

    #[test]
    fn overlapping_cues_are_rejected() {
        let id = Uuid::new_v4();
        assert!(srt_from_aligned(&[
            aligned(id, 0, 2_000, "First"),
            aligned(Uuid::new_v4(), 1_999, 3_000, "Second"),
        ])
        .is_err());
    }

    #[test]
    fn translated_segments_carry_spoken_budgets() {
        let segment = TranslatedSegment {
            source_segment_id: Uuid::new_v4(),
            speaker: SpeakerId::new("speaker-a").expect("speaker"),
            start_ms: 0,
            end_ms: 2_000,
            source_text: "Source".into(),
            translated_text: "Target".into(),
            character_budget: 36,
            syllable_budget: 15,
            used_fallback: false,
        };
        segment.validate().expect("valid translation");
        assert_eq!(segment.duration_ms(), 2_000);
    }
}
