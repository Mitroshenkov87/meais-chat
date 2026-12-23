use egui::{Label, RichText, ScrollArea};
use meais_core::job_history::JobHistoryStatus;

use crate::i18n::{message, t};
use crate::state::AppState;
use crate::theme::{
    secondary_button, show_card, ERROR, SPACE_2, SPACE_3, SUCCESS, TEXT_SECONDARY, WARNING,
};

pub fn show(ui: &mut egui::Ui, state: &mut AppState) {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    let expert_mode = state.right_panel.manual_settings;
    ui.label(
        RichText::new(tr("The last 500 completed, failed, and cancelled jobs"))
            .color(TEXT_SECONDARY),
    );
    ui.add_space(SPACE_2);
    let mut clear = false;
    let mut retry = None;
    let mut copy = false;
    ui.horizontal(|ui| {
        ui.label(format!(
            "{}: {}",
            tr("Saved entries"),
            state.jobs.history.len()
        ));
        if !state.jobs.history.is_empty() && secondary_button(ui, tr("Copy history")).clicked() {
            copy = true;
        }
        if !state.jobs.history.is_empty() && secondary_button(ui, tr("Clear history")).clicked() {
            clear = true;
        }
    });
    if let Some(error) = &state.jobs.history_error {
        ui.colored_label(ERROR, message(language, error));
    }
    ui.add_space(SPACE_2);
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if state.jobs.history.is_empty() {
                ui.label(
                    RichText::new(tr(
                        "Finished jobs will appear here and remain available after restart.",
                    ))
                    .color(TEXT_SECONDARY),
                );
            }
            for entry in &state.jobs.history {
                show_card(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(message(language, &entry.title)).strong());
                        let (status, color) = match entry.status {
                            JobHistoryStatus::Completed => (tr("Completed"), SUCCESS),
                            JobHistoryStatus::Failed => (tr("Failed"), ERROR),
                            JobHistoryStatus::Cancelled => (tr("Cancelled"), WARNING),
                        };
                        ui.colored_label(color, status);
                        if expert_mode {
                            ui.label(
                                RichText::new(format!("{} · {}", entry.kind, entry.id))
                                    .small()
                                    .monospace()
                                    .color(TEXT_SECONDARY),
                            );
                        }
                    });
                    ui.label(
                        RichText::new(format!(
                            "{} {} · {} {}",
                            tr("Started"),
                            entry
                                .started_at
                                .with_timezone(&chrono::Local)
                                .format("%Y-%m-%d %H:%M"),
                            tr("ended"),
                            entry.ended_at.with_timezone(&chrono::Local).format("%H:%M")
                        ))
                        .small()
                        .color(TEXT_SECONDARY),
                    );
                    if let Some(error) = &entry.error {
                        ui.add(
                            Label::new(RichText::new(message(language, error)).color(ERROR)).wrap(),
                        );
                    }
                    if let Some(hint) = &entry.hint {
                        ui.add(
                            Label::new(
                                RichText::new(format!(
                                    "{}: {}",
                                    tr("How to fix"),
                                    message(language, hint)
                                ))
                                .color(TEXT_SECONDARY),
                            )
                            .wrap(),
                        );
                    }
                    if !entry.output_paths.is_empty() {
                        ui.label(tr("Outputs:"));
                        for path in &entry.output_paths {
                            let text = if expert_mode {
                                path.display().to_string()
                            } else {
                                path.file_name()
                                    .map(|name| name.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| path.display().to_string())
                            };
                            ui.label(RichText::new(text).small().color(TEXT_SECONDARY));
                        }
                    }
                    let busy = state.jobs.snapshots().iter().any(|job| {
                        job.kind == entry.kind
                            && matches!(job.status.as_str(), "queued" | "running")
                            && entry.kind != "download"
                    });
                    if ui
                        .add_enabled(!busy, egui::Button::new(tr("Retry")))
                        .on_hover_text(tr("Run with the saved parameters and current validation"))
                        .clicked()
                    {
                        retry = Some(entry.id.clone());
                    }
                });
                ui.add_space(SPACE_2);
            }
        });
    if copy {
        match history_json(&state.jobs.history) {
            Ok(json) => {
                ui.ctx().copy_text(json);
                state.success_toast(tr("Job history copied"));
            }
            Err(error) => state.error_toast(error.to_string()),
        }
    }
    if clear {
        if let Err(error) = state.jobs.clear_history() {
            state.error_toast(error.to_string());
        } else {
            state.success_toast(tr("Job history cleared"));
        }
    }
    if let Some(id) = retry {
        match state.retry_job(&id) {
            Ok(_) => {
                state.overlay = None;
                state.success_toast(tr("Job restarted"));
            }
            Err(error) => state.error_toast(error),
        }
    }
    ui.add_space(SPACE_3);
}

fn history_json(
    history: &[meais_core::job_history::JobHistoryEntry],
) -> serde_json::Result<String> {
    serde_json::to_string_pretty(history)
}

#[cfg(test)]
mod tests {
    use super::history_json;
    use chrono::Utc;
    use meais_core::job_history::{JobHistoryEntry, JobHistoryStatus};
    use serde_json::json;

    #[test]
    fn copied_job_history_contains_diagnostics_and_outputs() {
        let mut entry = JobHistoryEntry::new(
            "job-7",
            "viewer",
            "Enlarge",
            JobHistoryStatus::Failed,
            Utc::now(),
            json!({"format":"webp"}),
        );
        entry.error = Some("failed".into());
        entry.hint = Some("retry".into());
        entry.output_paths.push("result.webp".into());
        let json = history_json(&[entry]).expect("serialize history");
        assert!(json.contains("failed") && json.contains("retry"));
        assert!(json.contains("result.webp") && json.contains("webp"));
    }
}
