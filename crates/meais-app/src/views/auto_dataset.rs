use egui::RichText;

use crate::i18n::{t, Language};
use crate::state::ImagesViewState;
use crate::theme::{pill, SPACE_2, TEXT_PRIMARY, TEXT_SECONDARY};

use super::{error as error_notice, notice};

pub fn show_preparation_status(
    ui: &mut egui::Ui,
    language: Language,
    state: &ImagesViewState,
    detailed: bool,
) {
    if state.auto_dataset_running() {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(150));
        ui.horizontal_wrapped(|ui| {
            ui.spinner();
            ui.label(RichText::new(t(language, "Preparing dataset…")).color(TEXT_PRIMARY));
        });
        if let Some(progress) = &state.auto_dataset.progress {
            ui.add(
                egui::ProgressBar::new(progress.fraction.clamp(0.0, 1.0)).text(
                    progress
                        .message
                        .clone()
                        .or_else(|| progress.stage.clone())
                        .unwrap_or_default(),
                ),
            );
        }
    }

    error_notice(ui, language, &state.auto_dataset.error);
    if state.auto_dataset_running() || detailed {
        notice(ui, language, &state.auto_dataset.notice);
    }

    if detailed {
        if let Some(report) = &state.auto_dataset.report {
            ui.add_space(SPACE_2);
            ui.horizontal_wrapped(|ui| {
                pill(
                    ui,
                    format!("{}: {}", t(language, "Scanned"), report.total_scanned),
                );
                pill(
                    ui,
                    format!("{}: {}", t(language, "Accepted"), report.accepted_count),
                );
                pill(
                    ui,
                    format!("{}: {}", t(language, "Rejected"), report.rejected_count),
                );
            });
            let rejected = &report.rejected_breakdown;
            ui.horizontal_wrapped(|ui| {
                for (label, count) in [
                    (t(language, "Blurry"), rejected.blurry),
                    (t(language, "Duplicate"), rejected.duplicate),
                    (t(language, "Low resolution"), rejected.low_res),
                    (t(language, "Corrupt"), rejected.corrupt),
                    (t(language, "Outlier face"), rejected.outlier_face),
                ] {
                    ui.label(
                        RichText::new(format!("{label}: {count}"))
                            .small()
                            .color(TEXT_SECONDARY),
                    );
                }
            });
        }
    }
}
