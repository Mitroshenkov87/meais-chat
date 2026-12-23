use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{script::ScriptLine, timefit::FitVerdict};

pub const WATCH_READY_AHEAD_SEC: f64 = 300.0;
pub const WATCH_LOW_WATER_SEC: f64 = 2.0;
pub const WATCH_RESUME_AHEAD_SEC: f64 = 45.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewBadge {
    FitWarning,
    LowConfidence,
    ProfanitySoftened,
    Overridden,
    MissingAudio,
    AiGenerated,
    TinySpeaker,
    DiarizationMissing,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LineOverride {
    pub line_id: usize,
    #[serde(default)]
    pub translation: Option<String>,
    #[serde(default)]
    pub keep_original: Option<bool>,
    #[serde(default)]
    pub speaker: Option<String>,
}

impl LineOverride {
    pub fn new(line_id: usize) -> Self {
        Self {
            line_id,
            ..Self::default()
        }
    }

    pub fn with_translation(line_id: usize, translation: impl Into<String>) -> Self {
        Self {
            line_id,
            translation: Some(translation.into()),
            keep_original: None,
            speaker: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LineReviewState {
    #[serde(default)]
    pub fit: Option<FitVerdict>,
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub profanity_softened: bool,
    #[serde(default)]
    pub overridden: bool,
    #[serde(default)]
    pub audio_present: Option<bool>,
    #[serde(default)]
    pub ai_generated: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReviewState {
    #[serde(default)]
    pub overrides: BTreeMap<usize, LineOverride>,
    #[serde(default)]
    pub badges: BTreeMap<usize, BTreeSet<ReviewBadge>>,
}

impl ReviewState {
    pub fn set_override(&mut self, line_override: LineOverride) {
        self.overrides.insert(line_override.line_id, line_override);
    }

    pub fn clear_override(&mut self, line_id: usize) -> bool {
        self.overrides.remove(&line_id).is_some()
    }

    pub fn set_badges(&mut self, line_id: usize, badges: impl IntoIterator<Item = ReviewBadge>) {
        self.badges.insert(line_id, badges.into_iter().collect());
    }

    pub fn badges_for(&self, line_id: usize) -> BTreeSet<ReviewBadge> {
        let mut badges = self.badges.get(&line_id).cloned().unwrap_or_default();
        if self.overrides.contains_key(&line_id) {
            badges.insert(ReviewBadge::Overridden);
        }
        badges
    }

    pub fn needs_attention(&self) -> bool {
        !self.overrides.is_empty() || self.badges.values().any(|badges| !badges.is_empty())
    }
}

pub fn review_badges(state: &LineReviewState) -> BTreeSet<ReviewBadge> {
    let mut badges = BTreeSet::new();
    if state.fit == Some(FitVerdict::TooLong) {
        badges.insert(ReviewBadge::FitWarning);
    }
    if state.confidence.is_some_and(|confidence| confidence < 0.75) {
        badges.insert(ReviewBadge::LowConfidence);
    }
    if state.profanity_softened {
        badges.insert(ReviewBadge::ProfanitySoftened);
    }
    if state.overridden {
        badges.insert(ReviewBadge::Overridden);
    }
    if state.audio_present == Some(false) {
        badges.insert(ReviewBadge::MissingAudio);
    }
    if state.ai_generated {
        badges.insert(ReviewBadge::AiGenerated);
    }
    badges
}

pub fn apply_overrides(lines: &mut [ScriptLine], review: &ReviewState) -> usize {
    let mut applied = 0;
    for line in lines {
        let Some(line_override) = review.overrides.get(&line.id) else {
            continue;
        };
        let mut changed = false;
        if let Some(translation) = &line_override.translation {
            changed |= line.translation != *translation;
            line.translation.clone_from(translation);
        }
        if let Some(keep_original) = line_override.keep_original {
            changed |= line.keep_original != keep_original;
            line.keep_original = keep_original;
        }
        if let Some(speaker) = &line_override.speaker {
            changed |= line.speaker.as_ref() != Some(speaker);
            line.speaker = Some(speaker.clone());
        }
        applied += usize::from(changed);
    }
    applied
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatchPlaybackAction {
    Play,
    Pause,
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WatchReadiness {
    pub total_sec: f64,
    pub dubbed_until_sec: f64,
    pub finished: bool,
    pub playing: bool,
    pub buffering: bool,
    pub eta_seconds: Option<f64>,
}

impl WatchReadiness {
    pub fn new(total_sec: f64) -> Self {
        Self {
            total_sec: total_sec.max(0.0),
            dubbed_until_sec: 0.0,
            finished: false,
            playing: false,
            buffering: false,
            eta_seconds: None,
        }
    }

    pub fn ready(&self) -> bool {
        self.finished
            || self.dubbed_until_sec >= WATCH_READY_AHEAD_SEC.min((self.total_sec - 0.5).max(0.0))
    }

    pub fn buffered_seconds(&self, position_sec: f64) -> f64 {
        (self.dubbed_until_sec - position_sec).max(0.0)
    }

    pub fn start(&mut self) -> bool {
        if !self.ready() {
            return false;
        }
        self.playing = true;
        self.buffering = false;
        true
    }

    pub fn stop(&mut self) {
        self.playing = false;
        self.buffering = false;
    }

    pub fn update(
        &mut self,
        position_sec: f64,
        dubbed_until_sec: f64,
        finished: bool,
    ) -> WatchPlaybackAction {
        self.dubbed_until_sec = self.dubbed_until_sec.max(dubbed_until_sec);
        self.finished |= finished;
        if !self.playing {
            return WatchPlaybackAction::None;
        }
        if self.buffering {
            if self.finished
                || self.dubbed_until_sec
                    >= self.total_sec.min(position_sec + WATCH_RESUME_AHEAD_SEC)
            {
                self.buffering = false;
                return WatchPlaybackAction::Play;
            }
            return WatchPlaybackAction::None;
        }
        if !self.finished && position_sec >= self.dubbed_until_sec - WATCH_LOW_WATER_SEC {
            self.buffering = true;
            return WatchPlaybackAction::Pause;
        }
        WatchPlaybackAction::None
    }
}

pub fn estimate_watch_readiness(
    total_sec: f64,
    dubbed_until_sec: f64,
    finished: bool,
    dubbing_rate: Option<f64>,
) -> WatchReadiness {
    let total_sec = if total_sec.is_finite() {
        total_sec.max(0.0)
    } else {
        0.0
    };
    let dubbed_until_sec = if dubbed_until_sec.is_finite() {
        dubbed_until_sec.clamp(0.0, total_sec.max(dubbed_until_sec))
    } else {
        0.0
    };
    let eta_seconds = dubbing_rate
        .filter(|rate| rate.is_finite() && *rate > 0.0)
        .map(|rate| ((total_sec - dubbed_until_sec).max(0.0) / rate).max(0.0));
    WatchReadiness {
        total_sec,
        dubbed_until_sec,
        finished,
        playing: false,
        buffering: false,
        eta_seconds,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WatchEta {
    pub alpha: f64,
    pub rate: f64,
    last: Option<(f64, f64)>,
}

impl WatchEta {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 1.0),
            rate: 0.0,
            last: None,
        }
    }

    pub fn update(&mut self, now_sec: f64, done_sec: f64, total_sec: f64) -> f64 {
        if let Some((last_now, last_done)) = self.last {
            let elapsed = now_sec - last_now;
            let completed = done_sec - last_done;
            if elapsed > 0.0 && completed >= 0.0 {
                let sample = completed / elapsed;
                self.rate = if self.rate == 0.0 {
                    sample
                } else {
                    self.alpha * sample + (1.0 - self.alpha) * self.rate
                };
            }
        }
        self.last = Some((now_sec, done_sec));
        if self.rate <= 0.0 {
            -1.0
        } else {
            ((total_sec - done_sec).max(0.0) / self.rate).max(0.0)
        }
    }
}

impl Default for WatchEta {
    fn default() -> Self {
        Self::new(0.3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn badges_cover_fit_confidence_profanity_audio_and_overrides() {
        let badges = review_badges(&LineReviewState {
            fit: Some(FitVerdict::TooLong),
            confidence: Some(0.4),
            profanity_softened: true,
            overridden: true,
            audio_present: Some(false),
            ai_generated: true,
        });
        assert_eq!(badges.len(), 6);
        assert!(badges.contains(&ReviewBadge::FitWarning));
        assert!(badges.contains(&ReviewBadge::LowConfidence));
        assert!(badges.contains(&ReviewBadge::MissingAudio));
        assert!(review_badges(&LineReviewState::default()).is_empty());
    }

    #[test]
    fn overrides_change_only_selected_lines_and_are_badged() {
        let mut first = ScriptLine::new(0.0, 1.0, "one");
        first.id = 1;
        let mut second = ScriptLine::new(1.0, 2.0, "two");
        second.id = 2;
        second.translation = "old".into();
        let mut review = ReviewState::default();
        review.set_override(LineOverride::with_translation(2, "new"));
        assert_eq!(apply_overrides(&mut [first.clone()], &review), 0);
        let mut lines = vec![first, second];
        assert_eq!(apply_overrides(&mut lines, &review), 1);
        assert_eq!(lines[1].translation, "new");
        assert!(review.badges_for(2).contains(&ReviewBadge::Overridden));
        assert_eq!(apply_overrides(&mut lines, &review), 0);
        assert!(review.clear_override(2));
        assert!(!review.clear_override(2));
    }

    #[test]
    fn watch_becomes_ready_after_initial_buffer_or_for_short_films() {
        assert!(!estimate_watch_readiness(1_000.0, 299.0, false, None).ready());
        assert!(estimate_watch_readiness(1_000.0, 300.0, false, None).ready());
        assert!(estimate_watch_readiness(20.0, 19.5, false, None).ready());
        assert!(estimate_watch_readiness(1_000.0, 0.0, true, None).ready());
    }

    #[test]
    fn watch_pauses_at_low_water_and_resumes_with_resume_buffer() {
        let mut watch = estimate_watch_readiness(1_000.0, 300.0, false, None);
        assert!(watch.start());
        assert_eq!(
            watch.update(299.0, 300.0, false),
            WatchPlaybackAction::Pause
        );
        assert!(watch.buffering);
        assert_eq!(watch.update(299.0, 330.0, false), WatchPlaybackAction::None);
        assert_eq!(watch.update(299.0, 344.0, false), WatchPlaybackAction::Play);
        assert!(!watch.buffering);
        watch.stop();
        assert_eq!(watch.update(999.0, 999.0, false), WatchPlaybackAction::None);
    }

    #[test]
    fn watch_eta_uses_rate_and_exponential_average() {
        let ready = estimate_watch_readiness(100.0, 40.0, false, Some(2.0));
        assert_eq!(ready.eta_seconds, Some(30.0));
        assert_eq!(
            estimate_watch_readiness(100.0, 40.0, false, Some(0.0)).eta_seconds,
            None
        );
        let mut eta = WatchEta::default();
        assert_eq!(eta.update(0.0, 0.0, 100.0), -1.0);
        assert_eq!(eta.update(10.0, 20.0, 100.0), 40.0);
        let averaged = eta.update(20.0, 60.0, 100.0);
        assert!((averaged - (40.0 / 2.6)).abs() < 1e-9);
    }
}
