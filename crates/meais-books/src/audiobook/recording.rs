use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::audiobook::audio::{peak_dbfs, read_wav, rms_dbfs, write_wav, AudioBuffer};
use crate::audiobook::tempo::{measure_speaking_rate, spoken_chars, SpeakingRate};
use crate::{BooksError, Result};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecordingConfig {
    pub frame_ms: u64,
    pub threshold_dbfs: Option<f32>,
    pub min_speech_ms: u64,
    pub min_silence_ms: u64,
    pub padding_ms: u64,
    pub min_clip_seconds: f32,
    pub max_clip_seconds: f32,
    pub quiet_dbfs: f32,
    pub clipping_threshold: f32,
    pub max_runs_per_line: usize,
}

impl Default for RecordingConfig {
    fn default() -> Self {
        Self {
            frame_ms: 10,
            threshold_dbfs: None,
            min_speech_ms: 120,
            min_silence_ms: 200,
            padding_ms: 150,
            min_clip_seconds: 0.3,
            max_clip_seconds: 20.0,
            quiet_dbfs: -40.0,
            clipping_threshold: 0.999,
            max_runs_per_line: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechRun {
    pub start_frame: usize,
    pub end_frame: usize,
}

impl SpeechRun {
    pub fn duration_ms(self, sample_rate: u32) -> u64 {
        ((self.end_frame - self.start_frame) as u128 * 1_000 / u128::from(sample_rate.max(1)))
            as u64
    }
}

pub fn frame_rms_dbfs(audio: &AudioBuffer, frame_ms: u64) -> Result<Vec<f32>> {
    audio.validate()?;
    if frame_ms == 0 {
        return Err(BooksError::invalid_input(
            "recording analysis",
            "frame duration must be positive",
        ));
    }
    let hop = (audio.sample_rate as u64 * frame_ms / 1_000).max(1) as usize;
    let channels = usize::from(audio.channels);
    Ok(audio
        .samples
        .chunks(channels * hop)
        .filter(|frame| !frame.is_empty())
        .map(rms_dbfs)
        .collect())
}

fn percentile(sorted: &[f32], fraction: f32) -> f32 {
    if sorted.is_empty() {
        return f32::NEG_INFINITY;
    }
    let index = ((sorted.len() - 1) as f32 * fraction).round() as usize;
    sorted[index]
}

pub fn detect_speech_runs(audio: &AudioBuffer, config: &RecordingConfig) -> Result<Vec<SpeechRun>> {
    let db = frame_rms_dbfs(audio, config.frame_ms)?;
    if db.is_empty() {
        return Ok(Vec::new());
    }
    let hop = (audio.sample_rate as u64 * config.frame_ms / 1_000).max(1) as usize;
    let threshold = if let Some(threshold) = config.threshold_dbfs {
        threshold
    } else {
        let mut sorted = db.clone();
        sorted.sort_by(f32::total_cmp);
        (percentile(&sorted, 0.05) + 8.0).max(percentile(&sorted, 0.95) - 35.0)
    };
    let mut raw = Vec::new();
    let mut start = None;
    for (index, value) in db.iter().copied().chain([f32::NEG_INFINITY]).enumerate() {
        let active = value > threshold;
        match (start, active) {
            (None, true) => start = Some(index),
            (Some(_), false) => {
                raw.push((start.take().expect("a run was started"), index));
            }
            _ => {}
        }
    }
    let min_gap_frames = (config.min_silence_ms / config.frame_ms.max(1)) as usize;
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for run in raw {
        if let Some(previous) = merged.last_mut() {
            if run.0.saturating_sub(previous.1) < min_gap_frames {
                previous.1 = run.1;
                continue;
            }
        }
        merged.push(run);
    }
    let min_frames = (config.min_speech_ms / config.frame_ms.max(1)).max(1) as usize;
    Ok(merged
        .into_iter()
        .filter(|(start, end)| end - start >= min_frames)
        .map(|(start, end)| SpeechRun {
            start_frame: (start * hop).min(audio.frame_count()),
            end_frame: (end * hop).min(audio.frame_count()),
        })
        .collect())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptLine {
    pub index: usize,
    pub text: String,
}

pub fn parse_reading_script(text: &str) -> Vec<ScriptLine> {
    let mut lines = Vec::new();
    let mut in_statement = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with("===") {
            let upper = line.to_uppercase();
            in_statement = upper.contains("STATEMENT") || upper.contains("ЗАЯВЛЕНИЕ");
            continue;
        }
        if line.is_empty() || in_statement || (line.starts_with('[') && line.ends_with(']')) {
            continue;
        }
        let clean = line
            .replace('\u{301}', "")
            .split('[')
            .next()
            .unwrap_or(line)
            .trim()
            .to_owned();
        if !clean.is_empty() {
            lines.push(ScriptLine {
                index: lines.len(),
                text: clean,
            });
        }
    }
    lines
}

#[derive(Clone, Copy, Debug)]
enum AlignmentAction {
    Start,
    RunSkip,
    LineSkip,
    Match(usize),
}

pub fn align_speech_to_script(
    runs: &[SpeechRun],
    script: &[ScriptLine],
    sample_rate: u32,
) -> Vec<Option<SpeechRun>> {
    align_speech_to_script_with_limit(runs, script, sample_rate, 8)
}

fn align_speech_to_script_with_limit(
    runs: &[SpeechRun],
    script: &[ScriptLine],
    sample_rate: u32,
    max_runs_per_line: usize,
) -> Vec<Option<SpeechRun>> {
    if script.is_empty() {
        return Vec::new();
    }
    let speech_seconds = runs
        .iter()
        .map(|run| (run.end_frame - run.start_frame) as f32)
        .sum::<f32>()
        / sample_rate.max(1) as f32;
    let total_chars = script
        .iter()
        .map(|line| spoken_chars(&line.text))
        .sum::<usize>();
    let rate = (total_chars as f32 / speech_seconds.max(0.1)).max(1.0);
    let rows = script.len() + 1;
    let columns = runs.len() + 1;
    let mut costs = vec![f32::INFINITY; rows * columns];
    let mut actions = vec![AlignmentAction::Start; rows * columns];
    costs[0] = 0.0;
    let skip_cost = |run: SpeechRun| {
        0.3 + 0.4 * (run.end_frame - run.start_frame) as f32 / sample_rate.max(1) as f32
    };
    for run in 0..runs.len() {
        costs[run + 1] = costs[run] + skip_cost(runs[run]);
        actions[run + 1] = AlignmentAction::RunSkip;
    }
    for line in 1..rows {
        for run_end in 0..columns {
            let index = line * columns + run_end;
            let skip_line = costs[(line - 1) * columns + run_end] + 3.0;
            if skip_line < costs[index] {
                costs[index] = skip_line;
                actions[index] = AlignmentAction::LineSkip;
            }
            let expected = (spoken_chars(&script[line - 1].text) as f32 / rate).max(0.4);
            for count in 1..=max_runs_per_line.min(run_end) {
                let start_run = run_end - count;
                let start = runs[start_run].start_frame;
                let end = runs[run_end - 1].end_frame;
                let duration = (end - start) as f32 / sample_rate.max(1) as f32;
                let ratio = (duration.max(0.001) / expected).ln();
                let cost = costs[(line - 1) * columns + start_run] + 4.0 * ratio * ratio;
                if cost < costs[index] {
                    costs[index] = cost;
                    actions[index] = AlignmentAction::Match(count);
                }
            }
            if run_end > 0 {
                let cost = costs[line * columns + run_end - 1] + skip_cost(runs[run_end - 1]);
                if cost < costs[index] {
                    costs[index] = cost;
                    actions[index] = AlignmentAction::RunSkip;
                }
            }
        }
    }
    let mut spans = vec![None; script.len()];
    let mut line = script.len();
    let mut run_end = runs.len();
    while line > 0 {
        match actions[line * columns + run_end] {
            AlignmentAction::RunSkip => run_end = run_end.saturating_sub(1),
            AlignmentAction::LineSkip => line -= 1,
            AlignmentAction::Match(count) => {
                if count > 0 && run_end >= count {
                    spans[line - 1] = Some(SpeechRun {
                        start_frame: runs[run_end - count].start_frame,
                        end_frame: runs[run_end - 1].end_frame,
                    });
                    run_end -= count;
                }
                line -= 1;
            }
            AlignmentAction::Start => break,
        }
    }
    spans
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipIssue {
    pub code: String,
    pub severity: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipQuality {
    pub duration_seconds: f32,
    pub peak_dbfs: f32,
    pub rms_dbfs: f32,
    pub clipped_percent: f32,
    pub issues: Vec<ClipIssue>,
}

pub fn check_clip_quality(audio: &AudioBuffer, config: &RecordingConfig) -> ClipQuality {
    let duration = audio.duration_seconds() as f32;
    let clipped = audio
        .samples
        .iter()
        .filter(|sample| sample.abs() >= config.clipping_threshold)
        .count() as f32
        * 100.0
        / audio.samples.len().max(1) as f32;
    let peak = peak_dbfs(&audio.samples);
    let rms = rms_dbfs(&audio.samples);
    let mut issues = Vec::new();
    let mut issue = |condition: bool, code: &str, severity: &str| {
        if condition {
            issues.push(ClipIssue {
                code: code.into(),
                severity: severity.into(),
            });
        }
    };
    issue(duration < config.min_clip_seconds, "too_short", "bad");
    issue(duration > config.max_clip_seconds, "too_long", "warn");
    issue(rms < config.quiet_dbfs, "too_quiet", "warn");
    issue(clipped > 0.1, "clipping", "warn");
    ClipQuality {
        duration_seconds: duration,
        peak_dbfs: peak,
        rms_dbfs: rms,
        clipped_percent: clipped,
        issues,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecordingClip {
    pub line_index: usize,
    pub text: String,
    pub speech: SpeechRun,
    pub quality: ClipQuality,
    pub tempo: SpeakingRate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecordingAnalysis {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_ms: u64,
    pub speech_runs: Vec<SpeechRun>,
    pub clips: Vec<RecordingClip>,
    pub missing_lines: Vec<usize>,
}

fn clip_slice(audio: &AudioBuffer, run: SpeechRun, padding_ms: u64) -> AudioBuffer {
    let channels = usize::from(audio.channels);
    let padding = (audio.sample_rate as u64 * padding_ms / 1_000) as usize;
    let start = run.start_frame.saturating_sub(padding);
    let end = (run.end_frame + padding).min(audio.frame_count());
    AudioBuffer {
        samples: audio.samples[start * channels..end * channels].to_vec(),
        sample_rate: audio.sample_rate,
        channels: audio.channels,
    }
}

pub fn analyze_recording(
    audio: &AudioBuffer,
    script_text: &str,
    config: &RecordingConfig,
) -> Result<RecordingAnalysis> {
    if config.max_runs_per_line == 0 || config.frame_ms == 0 {
        return Err(BooksError::invalid_input(
            "recording configuration",
            "frame duration and runs per line must be positive",
        ));
    }
    let runs = detect_speech_runs(audio, config)?;
    let script = parse_reading_script(script_text);
    let spans = align_speech_to_script_with_limit(
        &runs,
        &script,
        audio.sample_rate,
        config.max_runs_per_line,
    );
    let mut clips = Vec::new();
    let mut missing_lines = Vec::new();
    for (line, span) in script.iter().zip(spans) {
        if let Some(speech) = span {
            let clip = clip_slice(audio, speech, config.padding_ms);
            let speech_duration = speech.duration_ms(audio.sample_rate) as f32 / 1_000.0;
            clips.push(RecordingClip {
                line_index: line.index,
                text: line.text.clone(),
                speech,
                quality: check_clip_quality(&clip, config),
                tempo: measure_speaking_rate(&line.text, speech_duration),
            });
        } else {
            missing_lines.push(line.index);
        }
    }
    Ok(RecordingAnalysis {
        sample_rate: audio.sample_rate,
        channels: audio.channels,
        duration_ms: audio.duration_ms(),
        speech_runs: runs,
        clips,
        missing_lines,
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingExportResult {
    pub output_directory: PathBuf,
    pub clips_written: usize,
    pub manifest_path: PathBuf,
}

pub fn export_recording_clips(
    recording: impl AsRef<Path>,
    script_text: &str,
    output_directory: impl AsRef<Path>,
    config: &RecordingConfig,
) -> Result<RecordingExportResult> {
    let audio = read_wav(recording)?;
    let analysis = analyze_recording(&audio, script_text, config)?;
    let output_directory = output_directory.as_ref();
    fs::create_dir_all(output_directory).map_err(|error| {
        BooksError::io(format!("creating {}", output_directory.display()), error)
    })?;
    for clip in &analysis.clips {
        let name = format!("clip-{:04}", clip.line_index + 1);
        let samples = clip_slice(&audio, clip.speech, config.padding_ms);
        write_wav(output_directory.join(format!("{name}.wav")), &samples)?;
        fs::write(
            output_directory.join(format!("{name}.txt")),
            format!("{}\n", clip.text),
        )
        .map_err(|error| BooksError::io("writing clip transcript", error))?;
    }
    let manifest_path = output_directory.join("recording-report.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(&analysis)?)
        .map_err(|error| BooksError::io("writing recording report", error))?;
    Ok(RecordingExportResult {
        output_directory: output_directory.to_path_buf(),
        clips_written: analysis.clips.len(),
        manifest_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn recording() -> AudioBuffer {
        let rate = 8_000;
        let mut samples = vec![0.0; rate / 10];
        for _ in 0..2 {
            samples.extend((0..rate / 2).map(|index| (index as f32 * 0.1).sin() * 0.3));
            samples.extend(vec![0.0; rate * 3 / 10]);
        }
        AudioBuffer::new(samples, rate as u32, 1).unwrap()
    }

    #[test]
    fn detects_runs_and_aligns_script_lines() {
        let audio = recording();
        let config = RecordingConfig {
            padding_ms: 0,
            ..RecordingConfig::default()
        };
        let runs = detect_speech_runs(&audio, &config).unwrap();
        assert_eq!(runs.len(), 2);
        assert!(runs.iter().all(|run| run.duration_ms(8_000) >= 490));
        let analysis = analyze_recording(&audio, "First line.\nSecond line.", &config).unwrap();
        assert_eq!(analysis.clips.len(), 2);
        assert!(analysis.missing_lines.is_empty());
        assert_eq!(analysis.clips[0].text, "First line.");
        assert!(analysis.clips[0].speech.start_frame < analysis.clips[1].speech.start_frame);
    }

    #[test]
    fn quality_detects_clipping_quiet_and_duration() {
        let config = RecordingConfig::default();
        let clipped = AudioBuffer::new(vec![1.0; 8_000], 8_000, 1).unwrap();
        let quality = check_clip_quality(&clipped, &config);
        assert!(quality.issues.iter().any(|issue| issue.code == "clipping"));
        let quiet = AudioBuffer::silence(8_000, 8_000, 1);
        assert!(check_clip_quality(&quiet, &config)
            .issues
            .iter()
            .any(|issue| issue.code == "too_quiet"));
        let short = AudioBuffer::silence(800, 8_000, 1);
        assert!(check_clip_quality(&short, &config)
            .issues
            .iter()
            .any(|issue| issue.code == "too_short"));
    }

    #[test]
    fn exports_wav_transcript_pairs() {
        let directory = std::env::temp_dir().join(format!("meais-recording-{}", Uuid::new_v4()));
        let input = directory.join("recording.wav");
        write_wav(&input, &recording()).unwrap();
        let output = directory.join("dataset");
        let result = export_recording_clips(
            &input,
            "First line.\nSecond line.",
            &output,
            &RecordingConfig::default(),
        )
        .unwrap();
        assert_eq!(result.clips_written, 2);
        assert!(output.join("clip-0001.wav").is_file());
        assert_eq!(
            fs::read_to_string(output.join("clip-0002.txt")).unwrap(),
            "Second line.\n"
        );
        fs::remove_dir_all(directory).unwrap();
    }
}
