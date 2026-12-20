use std::collections::VecDeque;

pub const FULL_SPEED_S: f64 = 2.5 * 60.0 * 60.0;
pub const PAUSE_C: f32 = 83.0;
pub const RESUME_C: f32 = 75.0;
pub const THROTTLE_S: f64 = 60.0;
pub const MEDIAN_WINDOW_S: f64 = 5.0 * 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Run,
    Pause,
    Resume,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub action: Action,
    pub reason: &'static str,
}

impl Decision {
    fn new(action: Action, reason: &'static str) -> Self {
        Self { action, reason }
    }
}

pub fn decide(elapsed_s: f64, median_c: Option<f32>, throttling_s: f64, paused: bool) -> Decision {
    let elapsed = elapsed_s.max(0.0);
    let throttle = throttling_s.max(0.0);
    if elapsed < FULL_SPEED_S {
        return Decision::new(Action::Run, "full speed for the first 2.5 hours");
    }
    let hot = median_c.is_some_and(|temperature| temperature >= PAUSE_C);
    let throttling = throttle > THROTTLE_S;
    if paused {
        if median_c.is_some_and(|temperature| temperature <= RESUME_C) && !throttling {
            return Decision::new(Action::Resume, "GPU at or below 75 C");
        }
        if hot {
            return Decision::new(Action::Pause, "5-minute median is at least 83 C");
        }
        if throttling {
            return Decision::new(
                Action::Pause,
                "GPU has been throttling for more than 60 seconds",
            );
        }
        return Decision::new(Action::Pause, "waiting until the GPU is at or below 75 C");
    }
    if hot {
        return Decision::new(Action::Pause, "5-minute median is at least 83 C");
    }
    if throttling {
        return Decision::new(
            Action::Pause,
            "GPU has been throttling for more than 60 seconds",
        );
    }
    Decision::new(Action::Run, "within limits")
}

#[derive(Debug, Clone, Copy)]
struct TimedTemperature {
    timestamp: f64,
    celsius: f32,
}

#[derive(Debug, Clone)]
pub struct ThermalController {
    started_at: f64,
    paused: bool,
    samples: VecDeque<TimedTemperature>,
    throttling_since: Option<f64>,
}

impl ThermalController {
    pub fn new(started_at: f64) -> Self {
        Self {
            started_at: started_at.max(0.0),
            paused: false,
            samples: VecDeque::new(),
            throttling_since: None,
        }
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn median_c(&self) -> Option<f32> {
        let mut temperatures: Vec<f32> = self
            .samples
            .iter()
            .filter_map(|sample| sample.celsius.is_finite().then_some(sample.celsius))
            .collect();
        if temperatures.is_empty() {
            return None;
        }
        temperatures.sort_by(f32::total_cmp);
        let middle = temperatures.len() / 2;
        if temperatures.len() % 2 == 1 {
            Some(temperatures[middle])
        } else {
            Some((temperatures[middle - 1] + temperatures[middle]) / 2.0)
        }
    }

    pub fn record(
        &mut self,
        timestamp: f64,
        temperature_c: Option<f32>,
        throttling: bool,
    ) -> Decision {
        let timestamp = timestamp.max(0.0);
        if throttling {
            self.throttling_since.get_or_insert(timestamp);
        } else {
            self.throttling_since = None;
        }
        if let Some(celsius) = temperature_c.filter(|value| value.is_finite()) {
            self.samples
                .push_back(TimedTemperature { timestamp, celsius });
        }
        while self
            .samples
            .front()
            .is_some_and(|sample| timestamp - sample.timestamp > MEDIAN_WINDOW_S)
        {
            self.samples.pop_front();
        }
        let throttling_s = self
            .throttling_since
            .map(|since| (timestamp - since).max(0.0))
            .unwrap_or(0.0);
        let decision = decide(
            timestamp - self.started_at,
            self.median_c(),
            throttling_s,
            self.paused,
        );
        self.paused = decision.action == Action::Pause;
        decision
    }
}

#[cfg(test)]
mod tests {
    use super::{decide, Action, ThermalController, FULL_SPEED_S};

    #[test]
    fn thermal_windows_match_the_suite_rule() {
        assert_eq!(decide(10.0, Some(90.0), 0.0, false).action, Action::Run);
        let hot = decide(FULL_SPEED_S + 1.0, Some(83.0), 0.0, false);
        assert_eq!(hot.action, Action::Pause);
        assert!(hot.reason.contains("83"));
        assert_eq!(
            decide(FULL_SPEED_S + 1.0, None, 61.0, false).action,
            Action::Pause
        );
        assert_eq!(
            decide(FULL_SPEED_S + 1.0, Some(75.0), 0.0, true).action,
            Action::Resume
        );
        assert_eq!(
            decide(FULL_SPEED_S + 1.0, Some(80.0), 0.0, true).action,
            Action::Pause
        );
        assert_eq!(
            decide(FULL_SPEED_S + 1.0, None, 0.0, false).action,
            Action::Run
        );
    }

    #[test]
    fn controller_uses_a_five_minute_median_and_tracks_pause_resume() {
        let mut controller = ThermalController::new(0.0);
        assert_eq!(
            controller.record(FULL_SPEED_S, Some(90.0), false).action,
            Action::Pause
        );
        assert!(controller.paused());
        controller.record(FULL_SPEED_S + 10.0, Some(70.0), false);
        let resumed = controller.record(FULL_SPEED_S + 20.0, Some(75.0), false);
        assert_eq!(controller.median_c(), Some(75.0));
        assert_eq!(resumed.action, Action::Resume);
        assert!(!controller.paused());
        assert_eq!(
            controller
                .record(FULL_SPEED_S + 30.0, Some(70.0), false)
                .action,
            Action::Run
        );
        controller.record(FULL_SPEED_S + 400.0, Some(70.0), false);
        assert_eq!(controller.median_c(), Some(70.0));
    }

    #[test]
    fn sustained_throttling_pauses_and_a_cool_reading_does_not_override_it() {
        let mut controller = ThermalController::new(0.0);
        controller.record(FULL_SPEED_S, Some(70.0), true);
        let decision = controller.record(FULL_SPEED_S + 61.0, Some(70.0), true);
        assert_eq!(decision.action, Action::Pause);
        let waiting = controller.record(FULL_SPEED_S + 62.0, Some(70.0), true);
        assert_eq!(waiting.action, Action::Pause);
        let resumed = controller.record(FULL_SPEED_S + 63.0, Some(70.0), false);
        assert_eq!(resumed.action, Action::Resume);
    }
}
