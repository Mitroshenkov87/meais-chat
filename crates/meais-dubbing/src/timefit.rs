use std::{collections::BTreeMap, path::Path};

use meais_chat_engine::CancellationToken;
use serde::{Deserialize, Serialize};

use crate::{
    audio::{read_wav, write_wav, WavAudio},
    config::TimeFitConfig,
    media::{run_command, CommandOutput, CommandSpec},
    script::ScriptLine,
    DubbingError, Result,
};

pub const MIN_DIALOGUE_GAP_SEC: f64 = 0.06;
pub const EARLY_START_SEC: f64 = 0.25;
pub const INTERJECTION_EXTENSION_SEC: f64 = 0.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    Fits,
    Shifted,
    Stretched,
    TooLong,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacedLine {
    pub line_id: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub stretch_rate: f64,
    pub natural_duration_sec: f64,
    pub verdict: FitVerdict,
}

impl PlacedLine {
    pub fn needs_retry(&self) -> bool {
        self.verdict == FitVerdict::TooLong
    }

    pub fn shift_sec(&self, line: &ScriptLine) -> f64 {
        self.start_sec - line.start_sec
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeFitPlan {
    pub placements: Vec<PlacedLine>,
}

impl TimeFitPlan {
    pub fn get(&self, line_id: usize) -> Option<&PlacedLine> {
        self.placements
            .iter()
            .find(|placement| placement.line_id == line_id)
    }

    pub fn is_complete(&self) -> bool {
        self.placements
            .iter()
            .all(|placement| !placement.needs_retry())
    }

    pub fn count(&self, verdict: FitVerdict) -> usize {
        self.placements
            .iter()
            .filter(|placement| placement.verdict == verdict)
            .count()
    }
}

pub fn is_short_interjection(line: &ScriptLine) -> bool {
    let source = line.text.trim();
    !source.is_empty()
        && (line.duration_sec() <= 1.0 + 1e-6
            || source
                .split_whitespace()
                .filter(|word| word.chars().any(char::is_alphanumeric))
                .count()
                <= 2)
}

pub fn interjection_end(line: &ScriptLine, next_start_sec: Option<f64>) -> f64 {
    let cap = line.end_sec + INTERJECTION_EXTENSION_SEC;
    next_start_sec.map_or(cap, |next| cap.min(next - MIN_DIALOGUE_GAP_SEC))
}

pub fn plan_timefit(
    lines: &[ScriptLine],
    natural_durations: &BTreeMap<usize, f64>,
    config: &TimeFitConfig,
    total_duration_sec: Option<f64>,
) -> Result<TimeFitPlan> {
    config.validate()?;
    if total_duration_sec.is_some_and(|duration| !duration.is_finite() || duration <= 0.0) {
        return Err(DubbingError::invalid_input(
            "time fitting",
            "media duration must be finite and positive",
        ));
    }
    let mut order: Vec<_> = lines
        .iter()
        .filter(|line| natural_durations.contains_key(&line.id))
        .collect();
    order.sort_by(|left, right| left.start_sec.total_cmp(&right.start_sec));
    let mut placements = Vec::with_capacity(order.len());
    let mut previous_end = 0.0_f64;
    for (index, line) in order.iter().enumerate() {
        let duration = natural_durations[&line.id];
        if !duration.is_finite() || duration <= 0.0 || line.end_sec <= line.start_sec {
            return Err(DubbingError::invalid_input(
                "time fitting",
                format!("line {} has an invalid duration or slot", line.id),
            ));
        }
        let next_start = order.get(index + 1).map_or_else(
            || total_duration_sec.unwrap_or(line.end_sec + 3.0),
            |next| next.start_sec,
        );
        let earliest = (line.start_sec - EARLY_START_SEC)
            .max(0.0)
            .max(if placements.is_empty() {
                0.0
            } else {
                previous_end + MIN_DIALOGUE_GAP_SEC
            })
            .max(line.start_sec - config.max_shift_ms as f64 / 1_000.0);
        let latest = line.start_sec + config.max_shift_ms as f64 / 1_000.0;
        let start = line.start_sec.max(earliest).min(latest.max(earliest));
        let mut placement = if is_short_interjection(line) {
            place_interjection(line, duration, earliest, start, next_start, config)
        } else {
            place_standard(line, duration, earliest, latest, start, next_start, config)
        };
        if let Some(total_duration_sec) = total_duration_sec {
            placement.start_sec = placement
                .start_sec
                .min((total_duration_sec - 0.001).max(0.0));
            let minimum_end = (placement.start_sec + 0.001).min(total_duration_sec);
            placement.end_sec = placement.end_sec.clamp(minimum_end, total_duration_sec);
        }
        previous_end = placement.end_sec;
        placements.push(placement);
    }
    Ok(TimeFitPlan { placements })
}

#[allow(clippy::too_many_arguments)]
fn place_standard(
    line: &ScriptLine,
    duration: f64,
    earliest: f64,
    latest: f64,
    start: f64,
    next_start: f64,
    config: &TimeFitConfig,
) -> PlacedLine {
    let limit = (next_start - MIN_DIALOGUE_GAP_SEC).max(line.start_sec + 0.001);
    if duration <= line.duration_sec() && start + duration <= limit {
        return placed(line.id, start, duration, 1.0, FitVerdict::Fits);
    }
    if start + duration <= limit {
        return placed(line.id, start, duration, 1.0, FitVerdict::Shifted);
    }
    if earliest + duration <= limit {
        let shifted = (limit - duration).clamp(earliest, latest.max(earliest));
        return placed(line.id, shifted, duration, 1.0, FitVerdict::Shifted);
    }
    let available = (limit - earliest).max(0.001);
    let required = duration / available;
    let rate = required.min(f64::from(config.max_rate));
    let verdict = if required <= f64::from(config.max_rate) + 1e-6 {
        FitVerdict::Stretched
    } else {
        FitVerdict::TooLong
    };
    placed(line.id, earliest, duration, rate, verdict)
}

fn place_interjection(
    line: &ScriptLine,
    duration: f64,
    earliest: f64,
    start: f64,
    next_start: f64,
    config: &TimeFitConfig,
) -> PlacedLine {
    let soft_limit = line.end_sec.max(interjection_end(line, Some(next_start)));
    if duration <= line.duration_sec() && start + duration <= soft_limit {
        return placed(line.id, start, duration, 1.0, FitVerdict::Fits);
    }
    if earliest + duration <= soft_limit {
        let shifted = start.min(soft_limit - duration).max(earliest);
        return placed(line.id, shifted, duration, 1.0, FitVerdict::Shifted);
    }
    let hard_limit = next_start - MIN_DIALOGUE_GAP_SEC;
    let available = (hard_limit - earliest).max(0.001);
    let max_rate = f64::from(config.max_rate);
    if earliest + duration / max_rate <= hard_limit + 1e-6 {
        let rate = if duration <= available {
            1.0
        } else {
            (duration / available).min(max_rate)
        };
        let verdict = if rate > 1.001 {
            FitVerdict::Stretched
        } else {
            FitVerdict::Shifted
        };
        return placed(line.id, earliest, duration, rate, verdict);
    }
    placed(line.id, earliest, duration, max_rate, FitVerdict::TooLong)
}

fn placed(
    line_id: usize,
    start_sec: f64,
    natural_duration_sec: f64,
    stretch_rate: f64,
    verdict: FitVerdict,
) -> PlacedLine {
    let stretch_rate = (stretch_rate * 1_000.0).round() / 1_000.0;
    PlacedLine {
        line_id,
        start_sec,
        end_sec: start_sec + natural_duration_sec / stretch_rate,
        stretch_rate,
        natural_duration_sec,
        verdict,
    }
}

pub fn slot_for(line: &ScriptLine, lines: &[ScriptLine], total_sec: Option<f64>) -> f64 {
    let next = lines
        .iter()
        .filter(|candidate| candidate.start_sec > line.start_sec)
        .map(|candidate| candidate.start_sec)
        .min_by(f64::total_cmp)
        .or(total_sec)
        .unwrap_or(line.end_sec + 3.0);
    line.duration_sec()
        .max(next - MIN_DIALOGUE_GAP_SEC - line.start_sec)
        + EARLY_START_SEC
}

pub fn best_take(durations: &[f64], slot_sec: f64, completeness: Option<&[f64]>) -> Option<usize> {
    if durations.is_empty() || completeness.is_some_and(|scores| scores.len() != durations.len()) {
        return None;
    }
    let default_scores;
    let scores = match completeness {
        Some(scores) => scores,
        None => {
            default_scores = vec![1.0; durations.len()];
            &default_scores
        }
    };
    let fitting: Vec<_> = (0..durations.len())
        .filter(|index| durations[*index] <= slot_sec && scores[*index] >= 0.7 - 1e-6)
        .collect();
    if !fitting.is_empty() {
        return fitting.into_iter().max_by(|left, right| {
            scores[*left]
                .to_bits()
                .cmp(&scores[*right].to_bits())
                .then_with(|| durations[*left].total_cmp(&durations[*right]))
        });
    }
    let top = scores.iter().copied().max_by(f64::total_cmp)?;
    let near: Vec<_> = (0..durations.len())
        .filter(|index| scores[*index] >= top - 1e-6)
        .collect();
    let hard_limit = slot_sec * 1.25 / 1.15;
    let near_fits = near.iter().any(|index| durations[*index] <= hard_limit);
    let hard: Vec<_> = (0..durations.len())
        .filter(|index| durations[*index] <= hard_limit && scores[*index] >= 0.85)
        .collect();
    if !near_fits && !hard.is_empty() {
        return hard.into_iter().max_by(|left, right| {
            scores[*left]
                .total_cmp(&scores[*right])
                .then_with(|| durations[*right].total_cmp(&durations[*left]))
        });
    }
    near.into_iter()
        .min_by(|left, right| durations[*left].total_cmp(&durations[*right]))
}

pub fn build_atempo_chain(rate: f64) -> Result<String> {
    if !rate.is_finite() || rate <= 0.0 {
        return Err(DubbingError::invalid_input(
            "time stretching",
            "the atempo rate must be finite and positive",
        ));
    }
    let mut remaining = rate;
    let mut factors = Vec::new();
    while remaining > 2.0 + 1e-9 {
        factors.push(2.0);
        remaining /= 2.0;
    }
    while remaining < 0.5 - 1e-9 {
        factors.push(0.5);
        remaining /= 0.5;
    }
    factors.push(remaining);
    Ok(factors
        .iter()
        .map(|factor| format!("atempo={factor:.6}"))
        .collect::<Vec<_>>()
        .join(","))
}

pub fn time_stretch_command(
    program: impl Into<std::path::PathBuf>,
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    rate: f64,
) -> Result<CommandSpec> {
    let chain = build_atempo_chain(rate)?;
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        input.as_ref().as_os_str().into(),
        "-filter:a".into(),
        chain.into(),
        "-c:a".into(),
        "flac".into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
}

pub fn time_fit_audio_command(
    program: impl Into<std::path::PathBuf>,
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    rate: f64,
    maximum_duration_sec: f64,
) -> Result<CommandSpec> {
    if !maximum_duration_sec.is_finite() || maximum_duration_sec <= 0.0 {
        return Err(DubbingError::invalid_input(
            "time fitting",
            "maximum audio duration must be finite and positive",
        ));
    }
    let chain = build_atempo_chain(rate)?;
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        input.as_ref().as_os_str().into(),
        "-filter:a".into(),
        format!(
            "silenceremove=stop_periods=-1:stop_duration=0.10:stop_threshold=-50dB,{chain},atrim=duration={maximum_duration_sec:.6},asetpts=N/SR/TB"
        )
        .into(),
        "-c:a".into(),
        "flac".into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
}

pub async fn run_time_stretch(
    spec: CommandSpec,
    cancellation: CancellationToken,
) -> Result<CommandOutput> {
    run_command(spec, cancellation).await
}

pub fn time_stretch_wav_pure_rust(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    rate: f64,
) -> Result<()> {
    if !rate.is_finite() || rate <= 0.0 {
        return Err(DubbingError::invalid_input(
            "pure Rust time stretching",
            "the rate must be finite and positive",
        ));
    }
    let audio = read_wav(input)?;
    write_wav(output, &stretch_wav_linear(&audio, rate)?)
}

fn stretch_wav_linear(audio: &WavAudio, rate: f64) -> Result<WavAudio> {
    audio.validate()?;
    if (rate - 1.0).abs() < 0.001 || audio.frame_count() == 0 {
        return Ok(audio.clone());
    }
    let frames = (audio.frame_count() as f64 / rate).round().max(1.0) as usize;
    let channels = usize::from(audio.channels);
    let mut samples = vec![0.0; frames * channels];
    for frame in 0..frames {
        let position = (frame as f64 * rate).min((audio.frame_count() - 1) as f64);
        let left = position.floor() as usize;
        let right = (left + 1).min(audio.frame_count() - 1);
        let fraction = (position - left as f64) as f32;
        for channel in 0..channels {
            let a = audio.samples[left * channels + channel];
            let b = audio.samples[right * channels + channel];
            samples[frame * channels + channel] = a + (b - a) * fraction;
        }
    }
    WavAudio::new(samples, audio.sample_rate, audio.channels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(id: usize, start: f64, end: f64, text: &str) -> ScriptLine {
        let mut line = ScriptLine::new(start, end, text);
        line.id = id;
        line.translation = text.into();
        line
    }

    fn config() -> TimeFitConfig {
        TimeFitConfig {
            min_rate: 0.75,
            max_rate: 1.25,
            max_shift_ms: 500,
            silence_padding_ms: 80,
        }
    }

    #[test]
    fn fits_shifts_stretches_and_flags_long_lines() {
        let lines = vec![
            line(1, 0.0, 2.0, "First line"),
            line(2, 3.0, 4.0, "Second line"),
            line(3, 4.5, 5.0, "Third line"),
            line(4, 5.2, 6.0, "Fourth line"),
        ];
        let durations = BTreeMap::from([(1, 1.5), (2, 1.3), (3, 0.85), (4, 3.0)]);
        let plan = plan_timefit(&lines, &durations, &config(), Some(7.0)).expect("plan");
        assert_eq!(plan.get(1).expect("line").verdict, FitVerdict::Fits);
        assert_eq!(plan.get(2).expect("line").verdict, FitVerdict::Shifted);
        assert!(matches!(
            plan.get(3).expect("line").verdict,
            FitVerdict::Shifted | FitVerdict::Stretched
        ));
        assert_eq!(plan.get(4).expect("line").verdict, FitVerdict::TooLong);
        assert_eq!(plan.get(4).expect("line").stretch_rate, 1.25);
        assert!(!plan.is_complete());
        for pair in plan.placements.windows(2) {
            assert!(pair[1].start_sec + 1e-6 >= pair[0].end_sec);
        }
    }

    #[test]
    fn starts_earlier_only_within_safe_limits() {
        let lines = vec![line(1, 1.0, 2.2, "A much longer line")];
        let plan =
            plan_timefit(&lines, &BTreeMap::from([(1, 1.3)]), &config(), Some(2.2)).expect("plan");
        assert!(
            (plan.placements[0].start_sec - 0.84).abs() < 1e-6,
            "{:?}",
            plan.placements[0]
        );
        assert_eq!(plan.placements[0].verdict, FitVerdict::Shifted);
        let tight = TimeFitConfig {
            max_shift_ms: 0,
            ..config()
        };
        let plan =
            plan_timefit(&lines, &BTreeMap::from([(1, 3.0)]), &tight, Some(2.0)).expect("plan");
        assert!(plan.placements[0].start_sec >= 1.0);
    }

    #[test]
    fn short_interjections_use_following_pauses() {
        let lines = vec![
            line(1, 0.0, 0.36, "Whoa!"),
            line(2, 1.4, 2.2, "Next words here"),
        ];
        let plan = plan_timefit(
            &lines,
            &BTreeMap::from([(1, 0.9), (2, 0.6)]),
            &config(),
            Some(4.0),
        )
        .expect("plan");
        assert_ne!(plan.get(1).expect("line").verdict, FitVerdict::TooLong);
        assert_eq!(plan.get(1).expect("line").stretch_rate, 1.0);
        let tight = vec![
            line(1, 0.0, 0.36, "Yes!"),
            line(2, 0.45, 1.2, "Go now please"),
        ];
        let plan = plan_timefit(
            &tight,
            &BTreeMap::from([(1, 2.0), (2, 0.5)]),
            &config(),
            Some(3.0),
        )
        .expect("plan");
        assert_eq!(plan.get(1).expect("line").verdict, FitVerdict::TooLong);
    }

    #[test]
    fn overlong_last_line_is_clamped_to_media_end() {
        let lines = vec![line(1, 8.0, 9.0, "A final line with too much speech")];
        let plan =
            plan_timefit(&lines, &BTreeMap::from([(1, 8.0)]), &config(), Some(10.0)).expect("plan");
        let placement = plan.get(1).expect("placement");
        assert_eq!(placement.verdict, FitVerdict::TooLong);
        assert_eq!(placement.stretch_rate, 1.25);
        assert!(placement.end_sec <= 10.0);
        assert!(placement.end_sec > placement.start_sec);
    }

    #[test]
    fn overlong_audio_command_trims_trailing_silence_and_duration() {
        let command = time_fit_audio_command("ffmpeg", "in.flac", "out.flac", 1.25, 2.0)
            .expect("time-fit command");
        let args = command
            .argv
            .iter()
            .map(|argument| argument.to_string_lossy())
            .collect::<Vec<_>>();
        let filter = args
            .windows(2)
            .find(|pair| pair[0] == "-filter:a")
            .expect("filter")[1]
            .as_ref();
        assert!(filter.contains("silenceremove=stop_periods=-1"));
        assert!(filter.contains("atempo=1.250000"));
        assert!(filter.contains("atrim=duration=2.000000"));
    }

    #[test]
    fn rejects_invalid_durations_and_rates() {
        let lines = vec![line(1, 0.0, 1.0, "Hello")];
        assert!(plan_timefit(&lines, &BTreeMap::from([(1, 0.0)]), &config(), None).is_err());
        assert!(plan_timefit(&lines, &BTreeMap::new(), &config(), None)
            .expect("empty")
            .placements
            .is_empty());
        let invalid = TimeFitConfig {
            min_rate: 2.0,
            max_rate: 1.0,
            ..config()
        };
        assert!(plan_timefit(&lines, &BTreeMap::from([(1, 1.0)]), &invalid, None).is_err());
    }

    #[test]
    fn chooses_natural_complete_takes_and_fallbacks() {
        assert_eq!(best_take(&[2.5, 1.8, 1.9], 2.0, None), Some(2));
        assert_eq!(best_take(&[3.0, 2.6], 2.0, None), Some(1));
        assert_eq!(best_take(&[3.0, 1.8], 2.0, Some(&[1.0, 0.72])), Some(1));
        assert_eq!(best_take(&[], 2.0, None), None);
        assert_eq!(best_take(&[1.0], 2.0, Some(&[])), None);
    }

    #[test]
    fn atempo_chain_decomposes_extreme_factors() {
        assert_eq!(build_atempo_chain(1.0).expect("chain"), "atempo=1.000000");
        assert_eq!(
            build_atempo_chain(4.0).expect("chain"),
            "atempo=2.000000,atempo=2.000000"
        );
        assert_eq!(
            build_atempo_chain(0.25).expect("chain"),
            "atempo=0.500000,atempo=0.500000"
        );
        assert_eq!(
            build_atempo_chain(2.5).expect("chain"),
            "atempo=2.000000,atempo=1.250000"
        );
        assert!(build_atempo_chain(0.0).is_err());
        assert!(build_atempo_chain(f64::NAN).is_err());
    }

    #[test]
    fn command_uses_filter_chain_and_output_paths() {
        let command = time_stretch_command("ffmpeg", "in.wav", "out.wav", 2.5).expect("command");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|arg| arg.to_string_lossy())
            .collect();
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-filter:a", "atempo=2.000000,atempo=1.250000"]));
        assert_eq!(args.last().map(AsRef::as_ref), Some("out.wav"));
    }

    #[test]
    fn time_stretch_commands_use_lossless_flac() {
        let command = time_stretch_command("ffmpeg", "speech.flac", "aligned.flac", 1.5)
            .expect("time-stretch command");
        assert!(command
            .argv
            .ends_with(&["-c:a".into(), "flac".into(), "aligned.flac".into(),]));
    }

    #[test]
    fn pure_rust_fallback_changes_flac_duration() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("in.wav");
        let output = directory.path().join("nested/out.wav");
        write_wav(
            &input,
            &WavAudio::new(
                (0..1_000).map(|index| index as f32 / 1_000.0).collect(),
                1_000,
                1,
            )
            .expect("audio"),
        )
        .expect("write");
        time_stretch_wav_pure_rust(&input, &output, 2.0).expect("stretch");
        let stretched = read_wav(output).expect("read");
        assert_eq!(stretched.frame_count(), 500);
        assert_eq!(stretched.sample_rate, 1_000);
    }
}
