use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use egui::{Rect, RichText, Sense, Stroke, StrokeKind, Ui, Vec2};

use crate::i18n::{message, t, Language};
use crate::theme::{
    secondary_button, show_card, TypeRole, BORDER, ELEVATED, ERROR, HONEY, SUCCESS, TEXT_SECONDARY,
    WARNING,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct JobProgress {
    pub id: String,
    pub title: String,
    pub step: String,
    pub fraction: Option<f32>,
    pub status: JobStatus,
    started_at: Instant,
    started_wall_at: DateTime<Utc>,
    finished_at: Option<Instant>,
}

impl JobProgress {
    pub fn start(title: impl Into<String>, step: impl Into<String>, now: Instant) -> Self {
        Self::start_with_id(uuid::Uuid::new_v4().to_string(), title, step, now)
    }

    pub fn start_with_id(
        id: impl Into<String>,
        title: impl Into<String>,
        step: impl Into<String>,
        now: Instant,
    ) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            step: step.into(),
            fraction: None,
            status: JobStatus::Queued,
            started_at: now,
            started_wall_at: Utc::now(),
            finished_at: None,
        }
    }

    pub fn set_fraction(&mut self, fraction: f32) {
        self.fraction = Some(fraction.clamp(0.0, 1.0));
        if self.status == JobStatus::Queued {
            self.status = JobStatus::Running;
        }
    }

    pub fn set_indeterminate(&mut self) {
        self.fraction = None;
    }

    pub fn set_step(&mut self, step: impl Into<String>) {
        self.step = step.into();
    }

    pub fn complete(&mut self, now: Instant) {
        self.fraction = Some(1.0);
        self.status = JobStatus::Completed;
        self.finished_at = Some(now);
    }

    pub fn fail(&mut self, error: impl Into<String>, now: Instant) {
        self.step = error.into();
        self.status = JobStatus::Failed;
        self.finished_at = Some(now);
    }

    pub fn cancel(&mut self, now: Instant) {
        self.step = "Cancelled".into();
        self.status = JobStatus::Cancelled;
        self.finished_at = Some(now);
    }

    pub fn is_running(&self) -> bool {
        matches!(self.status, JobStatus::Queued | JobStatus::Running)
    }

    pub fn started_wall_at(&self) -> DateTime<Utc> {
        self.started_wall_at
    }

    pub fn elapsed_at(&self, now: Instant) -> Duration {
        self.finished_at
            .unwrap_or(now)
            .checked_duration_since(self.started_at)
            .unwrap_or_default()
    }

    pub fn eta_at(&self, now: Instant) -> Option<Duration> {
        estimated_remaining(self.elapsed_at(now), self.fraction)
    }
}

pub fn estimated_remaining(elapsed: Duration, fraction: Option<f32>) -> Option<Duration> {
    let fraction = fraction.filter(|fraction| fraction.is_finite() && *fraction > 0.0)?;
    let fraction = fraction.clamp(0.0, 1.0);
    let remaining = elapsed.as_secs_f64() * (1.0 - f64::from(fraction)) / f64::from(fraction);
    Some(Duration::from_secs_f64(remaining.max(0.0)))
}

pub fn format_job_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    if seconds >= 3_600 {
        format!(
            "{}h {:02}m {:02}s",
            seconds / 3_600,
            seconds / 60 % 60,
            seconds % 60
        )
    } else if seconds >= 60 {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

pub fn indeterminate_phase(time_seconds: f64, reduced_motion: bool) -> f32 {
    if reduced_motion {
        0.0
    } else {
        (time_seconds * 0.65).rem_euclid(1.0) as f32
    }
}

pub fn job_progress_card(
    ui: &mut Ui,
    language: Language,
    progress: &JobProgress,
    reduced_motion: bool,
) -> bool {
    let mut cancel_clicked = false;
    show_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(TypeRole::Section.text(message(language, &progress.title)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (label, color) = match progress.status {
                    JobStatus::Queued => (t(language, "Queued"), TEXT_SECONDARY),
                    JobStatus::Running => (t(language, "Running"), HONEY),
                    JobStatus::Completed => (t(language, "Completed"), SUCCESS),
                    JobStatus::Failed => (t(language, "Failed"), ERROR),
                    JobStatus::Cancelled => (t(language, "Cancelled"), WARNING),
                };
                ui.colored_label(color, label);
            });
        });
        ui.add_space(8.0);
        let now = Instant::now();
        let elapsed = progress.elapsed_at(now);
        let eta = progress.eta_at(now);
        let percent = progress
            .fraction
            .map(|fraction| format!("{:.0}%", fraction * 100.0))
            .unwrap_or_else(|| "—".into());
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(percent).strong());
            ui.label(RichText::new(message(language, &progress.step)).color(TEXT_SECONDARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let eta = eta
                    .map(|eta| format!("{} {}", t(language, "ETA"), format_job_duration(eta)))
                    .unwrap_or_else(|| t(language, "ETA unknown").into());
                ui.label(RichText::new(eta).small().color(TEXT_SECONDARY));
                ui.label(
                    RichText::new(format!(
                        "{} {}",
                        t(language, "Elapsed"),
                        format_job_duration(elapsed)
                    ))
                    .small()
                    .color(TEXT_SECONDARY),
                );
            });
        });
        ui.add_space(4.0);
        progress_bar(ui, progress.fraction, reduced_motion);
        if progress.is_running() {
            ui.add_space(8.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                cancel_clicked = secondary_button(ui, t(language, "Cancel")).clicked();
            });
        }
    });
    cancel_clicked
}

pub(crate) fn progress_bar(ui: &mut Ui, fraction: Option<f32>, reduced_motion: bool) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 8.0), Sense::hover());
    let radius = 4.0;
    ui.painter().rect(
        rect,
        radius,
        ELEVATED,
        Stroke::new(1.0, BORDER),
        StrokeKind::Inside,
    );
    match fraction {
        Some(fraction) => {
            let fill = Rect::from_min_size(
                rect.min,
                Vec2::new(
                    (rect.width() * fraction.clamp(0.0, 1.0)).max(0.0),
                    rect.height(),
                ),
            );
            if fill.width() > 0.0 {
                ui.painter().rect_filled(fill, radius, HONEY);
            }
        }
        None => {
            let time = ui.input(|input| input.time);
            let phase = indeterminate_phase(time, reduced_motion);
            let segment_width = (rect.width() * 0.32).max(24.0).min(rect.width());
            let travel = (rect.width() - segment_width).max(0.0);
            let fill = Rect::from_min_size(
                rect.min + Vec2::new(travel * phase, 0.0),
                Vec2::new(segment_width, rect.height()),
            );
            ui.painter().rect_filled(fill, radius, HONEY);
            if !reduced_motion {
                ui.ctx().request_repaint_after(Duration::from_millis(33));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eta_uses_elapsed_time_and_fraction() {
        assert_eq!(
            estimated_remaining(Duration::from_secs(30), Some(0.25)),
            Some(Duration::from_secs(90))
        );
        assert_eq!(
            estimated_remaining(Duration::from_secs(30), Some(1.0)),
            Some(Duration::ZERO)
        );
        assert_eq!(
            estimated_remaining(Duration::from_secs(30), Some(0.0)),
            None
        );
        assert_eq!(estimated_remaining(Duration::from_secs(30), None), None);
    }

    #[test]
    fn first_worker_progress_moves_a_queued_job_to_running() {
        let start = Instant::now();
        let mut progress = JobProgress::start("Training", "Queued", start);
        assert_eq!(progress.status, JobStatus::Queued);
        assert!(progress.is_running());
        progress.set_fraction(0.25);
        assert_eq!(progress.status, JobStatus::Running);
    }

    #[test]
    fn elapsed_freezes_when_job_finishes() {
        let start = Instant::now();
        let mut progress = JobProgress::start("Training", "Preparing", start);
        progress.complete(start + Duration::from_secs(12));
        assert_eq!(
            progress.elapsed_at(start + Duration::from_secs(60)),
            Duration::from_secs(12)
        );
        assert_eq!(progress.fraction, Some(1.0));
    }

    #[test]
    fn reduced_motion_stops_the_indeterminate_sweep() {
        assert_eq!(indeterminate_phase(10.0, true), 0.0);
        assert_ne!(
            indeterminate_phase(0.5, false),
            indeterminate_phase(1.0, false)
        );
    }

    #[test]
    fn durations_are_compact_and_stable() {
        assert_eq!(format_job_duration(Duration::from_secs(9)), "9s");
        assert_eq!(format_job_duration(Duration::from_secs(65)), "1m 05s");
        assert_eq!(
            format_job_duration(Duration::from_secs(3_661)),
            "1h 01m 01s"
        );
    }
}
