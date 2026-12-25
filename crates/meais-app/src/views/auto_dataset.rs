use egui::{ComboBox, RichText, ScrollArea, TextEdit};
use meais_core::MeaisPaths;
use meais_images::forge::PREPARE_DATASET_RESOLUTIONS;

use crate::i18n::{t, Language};
use crate::icons::{icon_text_button, OrbIcon};
use crate::state::ImagesViewState;
use crate::theme::{
    pill, section_header, show_card, HONEY, SPACE_2, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
};

use super::{error as error_notice, notice, path_edit_row};

enum AutoDatasetAction {
    Prepare,
    ApplyTrainingDataset,
    SaveCaption(usize),
}

pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    paths: &MeaisPaths,
    runtime: &tokio::runtime::Runtime,
) {
    state.ensure_auto_dataset_output_dir();
    state.poll_auto_dataset();
    if state.auto_dataset_running() {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(150));
    }
    let mut action = None;
    let running = state.auto_dataset_running();
    let report = state.auto_dataset.report.clone();

    show_card(ui, |ui| {
        section_header(
            ui,
            t(language, "Auto-Dataset Wizard"),
            Some(t(
                language,
                "Filter raw photos, auto-caption them, and fill the training dataset path",
            )),
        );

        ui.label(RichText::new(t(language, "Raw photos folder")).color(TEXT_PRIMARY));
        let mut raw_pick = None;
        let initial_raw = state.auto_dataset.input_dir.clone();
        path_edit_row(
            ui,
            &mut state.auto_dataset.input_dir,
            t(language, "Raw photos folder"),
            |ui| {
                if ui.button(t(language, "Choose folder...")).clicked() {
                    raw_pick = super::native_pick_folder(&initial_raw);
                }
            },
        );
        if let Some(dir) = raw_pick {
            state.set_auto_dataset_input_dir(dir);
            state.ensure_auto_dataset_output_dir();
        }

        ui.label(RichText::new(t(language, "Prepared output folder")).color(TEXT_SECONDARY));
        let mut out_pick = None;
        let initial_out = state.auto_dataset.output_dir.clone();
        path_edit_row(
            ui,
            &mut state.auto_dataset.output_dir,
            t(language, "Prepared output folder"),
            |ui| {
                if ui.button(t(language, "Choose folder...")).clicked() {
                    out_pick = super::native_pick_folder(&initial_out);
                }
            },
        );
        if let Some(dir) = out_pick {
            state.auto_dataset.output_dir = dir;
        }

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(t(language, "Trigger token")).color(TEXT_PRIMARY));
            ui.add(
                TextEdit::singleline(&mut state.auto_dataset.trigger_token)
                    .hint_text(t(language, "e.g. sks person"))
                    .desired_width(220.0),
            );
            ui.label(RichText::new(t(language, "Resolution")).color(TEXT_PRIMARY));
            ComboBox::from_id_salt("auto-dataset-resolution")
                .selected_text(state.auto_dataset.resolution.to_string())
                .show_ui(ui, |ui| {
                    for resolution in PREPARE_DATASET_RESOLUTIONS {
                        ui.selectable_value(
                            &mut state.auto_dataset.resolution,
                            resolution,
                            format!("{resolution} × {resolution}"),
                        );
                    }
                });
        });

        ui.add_space(SPACE_2);
        ui.horizontal_wrapped(|ui| {
            let button = egui::Button::new(RichText::new(t(language, "Prepare Dataset")).strong())
                .min_size(egui::vec2(180.0, 36.0));
            if ui.add_enabled(!running, button).clicked() {
                action = Some(AutoDatasetAction::Prepare);
            }
            if running {
                ui.spinner();
                ui.label(t(language, "Preparing dataset…"));
            }
        });
        if running {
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
        notice(ui, language, &state.auto_dataset.notice);

        if let Some(report) = &report {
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
            if report.nsfw_enabled {
                let clothing = &report.clothing_breakdown;
                ui.horizontal_wrapped(|ui| {
                    for (label, count) in [
                        (t(language, "Clothed"), clothing.clothed),
                        (t(language, "Unclothed"), clothing.unclothed),
                        (t(language, "Partial"), clothing.partial),
                    ] {
                        ui.label(
                            RichText::new(format!("{label}: {count}"))
                                .small()
                                .color(TEXT_PRIMARY),
                        );
                    }
                });
            }

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(report.output_dir.display().to_string())
                        .small()
                        .color(TEXT_SECONDARY),
                );
                if icon_text_button(ui, OrbIcon::Check, t(language, "Use as training dataset"))
                    .clicked()
                {
                    action = Some(AutoDatasetAction::ApplyTrainingDataset);
                }
            });
            if !report.report_path.as_os_str().is_empty() {
                ui.label(
                    RichText::new(report.report_path.display().to_string())
                        .small()
                        .color(TEXT_SECONDARY),
                );
            }

            ui.add_space(SPACE_2);
            ui.label(
                RichText::new(t(language, "Editable captions"))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ScrollArea::vertical()
                .id_salt("auto-dataset-captions")
                .max_height(300.0)
                .show(ui, |ui| {
                    for (index, item) in report.items.iter().enumerate() {
                        if index >= state.auto_dataset.caption_drafts.len() {
                            break;
                        }
                        let title_path = if item.output_path.as_os_str().is_empty() {
                            &item.source_path
                        } else {
                            &item.output_path
                        };
                        let name = title_path
                            .file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                            .unwrap_or_else(|| title_path.display().to_string());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(name).small().color(TEXT_SECONDARY));
                            let status_label = if item.is_accepted() {
                                t(language, "Accepted")
                            } else {
                                t(language, "Rejected")
                            };
                            ui.label(
                                RichText::new(status_label)
                                    .small()
                                    .color(if item.is_accepted() { SUCCESS } else { HONEY }),
                            );
                            if let Some(reason) = item
                                .reason
                                .as_deref()
                                .map(str::trim)
                                .filter(|reason| !reason.is_empty())
                            {
                                ui.label(RichText::new(reason).small().color(TEXT_SECONDARY));
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            let edit_width = (ui.available_width() - 116.0).max(160.0);
                            if ui
                                .add(
                                    TextEdit::singleline(
                                        &mut state.auto_dataset.caption_drafts[index],
                                    )
                                    .desired_width(edit_width),
                                )
                                .changed()
                            {
                                if let Some(saved) = state.auto_dataset.caption_saved.get_mut(index)
                                {
                                    *saved = false;
                                }
                            }
                            if ui.button(t(language, "Save caption")).clicked() {
                                action = Some(AutoDatasetAction::SaveCaption(index));
                            }
                        });
                        if state
                            .auto_dataset
                            .caption_saved
                            .get(index)
                            .copied()
                            .unwrap_or(false)
                        {
                            ui.label(RichText::new(t(language, "Saved")).small().color(SUCCESS));
                        }
                        if let Some(error) = state
                            .auto_dataset
                            .caption_errors
                            .get(index)
                            .and_then(|error| error.as_ref())
                        {
                            ui.colored_label(crate::theme::ERROR, error);
                        }
                        ui.add_space(SPACE_2);
                    }
                });
        }
    });

    match action {
        Some(AutoDatasetAction::Prepare) => state.start_auto_dataset(paths, runtime),
        Some(AutoDatasetAction::ApplyTrainingDataset) => {
            state.apply_auto_dataset_to_training();
        }
        Some(AutoDatasetAction::SaveCaption(index)) => {
            state.save_auto_dataset_caption(index);
        }
        None => {}
    }
}
