use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{Align2, Color32, FontId, RichText, Sense, Stroke, StrokeKind, Ui, Vec2};

use crate::i18n::{message, t, Language};
use crate::theme::{
    secondary_button, show_card, TypeRole, BORDER, ELEVATED, ERROR, HONEY, SUCCESS, TEXT_PRIMARY,
    TEXT_SECONDARY, WARNING,
};
use crate::ui::job_progress::{format_job_duration, progress_bar};
use crate::ui::thumbnail::thumbnail_tile;
use crate::ui::{JobProgress, JobStatus, ThumbnailCache};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingStatus {
    Idle,
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl TrainingStatus {
    pub fn label(self, language: Language) -> &'static str {
        t(
            language,
            match self {
                Self::Idle => "Idle",
                Self::Queued => "Queued",
                Self::Running => "Running",
                Self::Done => "Done",
                Self::Failed => "Failed",
                Self::Cancelled => "Cancelled",
            },
        )
    }

    fn color(self) -> Color32 {
        match self {
            Self::Idle | Self::Queued => TEXT_SECONDARY,
            Self::Running => HONEY,
            Self::Done => SUCCESS,
            Self::Failed => ERROR,
            Self::Cancelled => WARNING,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossPoint {
    pub step: u32,
    pub loss: f64,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct ParsedTrainingMetrics {
    pub step: Option<u32>,
    pub total_steps: Option<u32>,
    pub loss: Option<f64>,
}

#[derive(Debug, Default, Clone)]
pub struct TrainingTelemetry {
    pub current_step: Option<u32>,
    pub total_steps: Option<u32>,
    pub stage: String,
    pub losses: Vec<LossPoint>,
    pub checkpoints: Vec<PathBuf>,
    pub previews: Vec<PathBuf>,
}

impl TrainingTelemetry {
    pub fn begin(&mut self, total_steps: Option<u32>, stage: impl Into<String>) {
        self.current_step = None;
        self.total_steps = total_steps;
        self.stage = stage.into();
        self.losses.clear();
        self.checkpoints.clear();
        self.previews.clear();
    }

    pub fn record_progress(
        &mut self,
        stage: &str,
        message: Option<&str>,
        fallback_step: Option<u32>,
        fallback_total_steps: Option<u32>,
    ) {
        self.stage = stage.to_owned();
        let parsed = message.map(parse_training_message).unwrap_or_default();
        self.current_step = parsed.step.or(fallback_step).or(self.current_step);
        self.total_steps = parsed
            .total_steps
            .or(fallback_total_steps)
            .or(self.total_steps);
        if let (Some(step), Some(loss)) = (parsed.step.or(self.current_step), parsed.loss) {
            self.record_loss(step, loss);
        }
    }

    pub fn record_loss(&mut self, step: u32, loss: f64) {
        if !loss.is_finite() || loss < 0.0 {
            return;
        }
        let point = LossPoint { step, loss };
        if let Some(previous) = self
            .losses
            .last_mut()
            .filter(|previous| previous.step == step)
        {
            *previous = point;
        } else {
            self.losses.push(point);
        }
    }

    pub fn record_lora_result(
        &mut self,
        checkpoints: Vec<PathBuf>,
        previews: Vec<PathBuf>,
        output: &serde_json::Value,
    ) {
        self.checkpoints = checkpoints;
        self.previews = previews;
        self.record_result_output(output);
    }

    pub fn record_voice_result(&mut self, output: &serde_json::Value) {
        self.record_result_output(output);
    }

    fn record_result_output(&mut self, output: &serde_json::Value) {
        let steps = output
            .get("steps_completed")
            .and_then(serde_json::Value::as_u64)
            .and_then(|steps| u32::try_from(steps).ok());
        if let Some(steps) = steps {
            self.current_step = Some(steps);
            self.total_steps = Some(self.total_steps.unwrap_or(steps).max(steps));
        }
        let loss = output
            .get("final_loss")
            .and_then(serde_json::Value::as_f64)
            .filter(|loss| loss.is_finite() && *loss >= 0.0);
        if let (Some(step), Some(loss)) = (self.current_step, loss) {
            if !self.losses.iter().any(|point| point.step == step) {
                self.record_loss(step, loss);
            }
        }
    }
}

pub fn parse_training_message(message: &str) -> ParsedTrainingMetrics {
    let normalized = message.replace(['=', ','], " ");
    let tokens = normalized.split_whitespace().collect::<Vec<_>>();
    let mut parsed = ParsedTrainingMetrics::default();
    for (index, token) in tokens.iter().enumerate() {
        let clean = token
            .trim_matches(|character: char| matches!(character, ':' | ';' | '(' | ')' | '[' | ']'));
        let lowercase = clean.to_ascii_lowercase();
        if lowercase == "step" || lowercase == "steps" {
            if let Some(value) = tokens.get(index + 1) {
                let (step, total) = parse_step_pair(value);
                parsed.step = parsed.step.or(step);
                parsed.total_steps = parsed.total_steps.or(total);
            }
        } else if let Some(value) = lowercase.strip_prefix("step") {
            if !value.is_empty()
                && value
                    .chars()
                    .next()
                    .is_some_and(|character| character.is_ascii_digit())
            {
                let (step, total) = parse_step_pair(value);
                parsed.step = parsed.step.or(step);
                parsed.total_steps = parsed.total_steps.or(total);
            }
        }
        if lowercase == "loss" {
            if let Some(value) = tokens.get(index + 1) {
                parsed.loss = parsed.loss.or_else(|| parse_loss(value));
            }
        } else if let Some(value) = lowercase.strip_prefix("loss:") {
            parsed.loss = parsed.loss.or_else(|| parse_loss(value));
        }
    }
    parsed
}

fn parse_step_pair(value: &str) -> (Option<u32>, Option<u32>) {
    let clean = value.trim_matches(|character: char| {
        matches!(character, ':' | ';' | ',' | '(' | ')' | '[' | ']')
    });
    let mut parts = clean.split('/');
    let step = parts.next().and_then(|value| value.parse::<u32>().ok());
    let total = parts.next().and_then(|value| value.parse::<u32>().ok());
    if parts.next().is_some() {
        return (None, None);
    }
    (step, total)
}

fn parse_loss(value: &str) -> Option<f64> {
    let clean = value.trim_matches(|character: char| {
        matches!(character, ':' | ';' | ',' | '(' | ')' | '[' | ']')
    });
    clean
        .parse::<f64>()
        .ok()
        .filter(|loss| loss.is_finite() && *loss >= 0.0)
}

#[allow(clippy::too_many_arguments)]
pub fn training_dashboard(
    ui: &mut Ui,
    language: Language,
    title: &str,
    progress: Option<&JobProgress>,
    telemetry: &TrainingTelemetry,
    thumbnails: &mut ThumbnailCache,
    reduced_motion: bool,
    show_samples: bool,
) -> bool {
    let status = progress.map_or(TrainingStatus::Idle, |progress| match progress.status {
        JobStatus::Queued => TrainingStatus::Queued,
        JobStatus::Running => TrainingStatus::Running,
        JobStatus::Completed => TrainingStatus::Done,
        JobStatus::Failed => TrainingStatus::Failed,
        JobStatus::Cancelled => TrainingStatus::Cancelled,
    });
    let mut cancel_clicked = false;
    show_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(TypeRole::Section.text(title));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.colored_label(status.color(), format!("● {}", status.label(language)));
            });
        });
        ui.add_space(8.0);
        let now = Instant::now();
        let elapsed = progress.map_or(Duration::ZERO, |progress| progress.elapsed_at(now));
        let step = telemetry
            .current_step
            .map(|step| step.to_string())
            .unwrap_or_else(|| "—".into());
        let total = telemetry
            .total_steps
            .map(|total| total.to_string())
            .unwrap_or_else(|| "—".into());
        let stage = if telemetry.stage.is_empty() {
            t(language, "Waiting for training").into()
        } else {
            message(language, &humanize_stage(&telemetry.stage))
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!("{} {step} / {total}", t(language, "Step")))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new(format!("{}: {stage}", t(language, "Stage"))).color(TEXT_SECONDARY),
            );
            ui.label(
                RichText::new(format!(
                    "{} {}",
                    t(language, "Elapsed"),
                    format_job_duration(elapsed)
                ))
                .small()
                .color(TEXT_SECONDARY),
            );
            if let Some(progress) = progress {
                let percent = progress
                    .fraction
                    .map(|fraction| format!("{:.0}%", fraction * 100.0))
                    .unwrap_or_else(|| t(language, "Progress pending").into());
                ui.label(RichText::new(percent).color(HONEY));
            }
        });
        if let Some(progress) = progress {
            ui.add_space(4.0);
            progress_bar(ui, progress.fraction, reduced_motion);
            if !progress.step.is_empty() {
                ui.label(
                    RichText::new(message(language, &progress.step))
                        .small()
                        .color(TEXT_SECONDARY),
                );
            }
        }
        ui.add_space(8.0);
        section_label(ui, t(language, "Loss curve"));
        loss_curve(ui, language, &telemetry.losses);
        if show_samples {
            ui.add_space(8.0);
            section_label(ui, t(language, "Checkpoint samples"));
            if telemetry.previews.is_empty() {
                ui.label(RichText::new(t(language, "No samples yet")).color(TEXT_SECONDARY));
            } else {
                egui::ScrollArea::horizontal()
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for (index, path) in telemetry.previews.iter().enumerate() {
                                ui.vertical(|ui| {
                                    thumbnail_tile(
                                        ui,
                                        language,
                                        thumbnails,
                                        path,
                                        Vec2::new(144.0, 104.0),
                                        false,
                                    );
                                    ui.label(
                                        RichText::new(format!(
                                            "{} {}",
                                            t(language, "Sample"),
                                            index + 1
                                        ))
                                        .small()
                                        .color(TEXT_SECONDARY),
                                    );
                                });
                            }
                        });
                    });
            }
        }
        if !telemetry.checkpoints.is_empty() {
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "{}: {}",
                    t(language, "Checkpoints saved"),
                    telemetry.checkpoints.len()
                ))
                .small()
                .color(SUCCESS),
            );
        }
        if progress.is_some_and(JobProgress::is_running) {
            ui.add_space(8.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                cancel_clicked = secondary_button(ui, t(language, "Cancel")).clicked();
            });
        }
    });
    cancel_clicked
}

fn section_label(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).strong().color(TEXT_PRIMARY));
}

fn loss_curve(ui: &mut Ui, language: Language, losses: &[LossPoint]) {
    if losses.is_empty() {
        ui.label(
            RichText::new(t(language, "No loss values reported yet"))
                .small()
                .color(TEXT_SECONDARY),
        );
        return;
    }
    let latest = losses.last().expect("nonempty loss history");
    ui.label(
        RichText::new(format!(
            "{} {:.6} · {} {}",
            t(language, "Latest loss"),
            latest.loss,
            t(language, "step"),
            latest.step
        ))
        .small()
        .color(TEXT_SECONDARY),
    );
    let desired = Vec2::new(ui.available_width(), 144.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    ui.painter().rect(
        rect,
        4.0,
        ELEVATED,
        Stroke::new(1.0, BORDER),
        StrokeKind::Inside,
    );
    let plot = rect.shrink2(Vec2::new(12.0, 12.0));
    let min_loss = losses
        .iter()
        .map(|point| point.loss)
        .fold(f64::INFINITY, f64::min);
    let max_loss = losses
        .iter()
        .map(|point| point.loss)
        .fold(f64::NEG_INFINITY, f64::max);
    let range = (max_loss - min_loss).max(0.000_001);
    let min_step = losses.first().map_or(0, |point| point.step);
    let max_step = losses.last().map_or(min_step + 1, |point| point.step);
    let step_range = max_step.saturating_sub(min_step).max(1);
    let points = losses
        .iter()
        .map(|point| {
            let x = plot.left()
                + plot.width() * point.step.saturating_sub(min_step) as f32 / step_range as f32;
            let normalized = ((point.loss - min_loss) / range) as f32;
            egui::pos2(x, plot.bottom() - plot.height() * normalized)
        })
        .collect::<Vec<_>>();
    for pair in points.windows(2) {
        ui.painter()
            .line_segment([pair[0], pair[1]], Stroke::new(2.0, HONEY));
    }
    for point in points {
        ui.painter().circle_filled(point, 2.5, HONEY);
    }
    ui.painter().text(
        plot.left_top(),
        Align2::LEFT_TOP,
        format!("max {max_loss:.4}"),
        FontId::proportional(10.0),
        TEXT_SECONDARY,
    );
    ui.painter().text(
        plot.left_bottom(),
        Align2::LEFT_BOTTOM,
        format!("min {min_loss:.4}"),
        FontId::proportional(10.0),
        TEXT_SECONDARY,
    );
}

fn humanize_stage(stage: &str) -> String {
    let stage = stage.replace(['_', '-'], " ");
    let mut characters = stage.chars();
    characters
        .next()
        .map(|first| first.to_uppercase().collect::<String>() + characters.as_str())
        .unwrap_or_else(|| "Training".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_worker_step_and_loss_messages() {
        assert_eq!(
            parse_training_message("step 12/500; loss 0.08321"),
            ParsedTrainingMetrics {
                step: Some(12),
                total_steps: Some(500),
                loss: Some(0.08321),
            }
        );
        assert_eq!(
            parse_training_message("Voice step=7/20, loss=1.2e-3"),
            ParsedTrainingMetrics {
                step: Some(7),
                total_steps: Some(20),
                loss: Some(0.0012),
            }
        );
        assert_eq!(
            parse_training_message("step14/30 loss:2.5"),
            ParsedTrainingMetrics {
                step: Some(14),
                total_steps: Some(30),
                loss: Some(2.5),
            }
        );
    }

    #[test]
    fn ignores_unrelated_counts_and_invalid_losses() {
        assert_eq!(
            parse_training_message("latent 2/8"),
            ParsedTrainingMetrics::default()
        );
        assert_eq!(parse_training_message("step 2/8; loss NaN").loss, None);
        assert_eq!(parse_training_message("step 2/8; loss -1").loss, None);
        assert_eq!(parse_training_message("step nope").step, None);
    }

    #[test]
    fn telemetry_prefers_message_steps_and_replaces_duplicate_losses() {
        let mut telemetry = TrainingTelemetry::default();
        telemetry.record_progress(
            "training",
            Some("step 12/500; loss 0.5"),
            Some(40),
            Some(500),
        );
        telemetry.record_progress(
            "training",
            Some("step 12/500; loss 0.4"),
            Some(41),
            Some(500),
        );
        assert_eq!(telemetry.current_step, Some(12));
        assert_eq!(
            telemetry.losses,
            vec![LossPoint {
                step: 12,
                loss: 0.4
            }]
        );
    }

    #[test]
    fn result_uses_only_real_preview_paths_and_final_metrics() {
        let mut telemetry = TrainingTelemetry::default();
        telemetry.record_lora_result(
            vec!["adapter.safetensors".into()],
            Vec::new(),
            &serde_json::json!({"steps_completed": 20, "final_loss": 0.125}),
        );
        assert_eq!(telemetry.current_step, Some(20));
        assert_eq!(telemetry.losses[0].loss, 0.125);
        assert!(telemetry.previews.is_empty());
        assert_eq!(telemetry.checkpoints.len(), 1);
    }
}
