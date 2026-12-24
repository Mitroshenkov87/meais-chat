use egui::{Color32, ComboBox, RichText};
use meais_core::MeaisPaths;
use std::path::{Path, PathBuf};

use crate::i18n::{message, t, Language};
use crate::icons::{icon_text_button, OrbIcon};
use crate::state::{AppState, Overlay};
use crate::theme::{
    section_header, show_card, BORDER, CANVAS, DEEP_HONEY, ELEVATED, ERROR, HONEY, PANEL, SPACE_2,
    SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};
use crate::views::{file_name_label, folder_picker_row, quality_combo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsAction {
    SaveSession,
    RestoreSession,
    DiscardRestore,
    ExportProject,
}

pub fn language_label(language: Language) -> &'static str {
    match language {
        Language::Russian => "Язык",
        Language::English => "Language",
    }
}

pub fn show(ui: &mut egui::Ui, state: &mut AppState) -> Option<SettingsAction> {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    let expert_mode = state.expert_mode();
    let mut action = None;
    ui.label(
        RichText::new(tr("Appearance, diagnostics, and GPU arbitration")).color(TEXT_SECONDARY),
    );
    ui.add_space(SPACE_3);
    crate::views::p2p::show(ui, state);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Appearance & accessibility"),
            Some(tr("Graphite palette and interaction preferences")),
        );
        ui.horizontal(|ui| {
            ui.label(RichText::new(language_label(language)).color(TEXT_PRIMARY));
            ComboBox::from_id_salt("interface-language")
                .selected_text(match state.settings.language {
                    Language::English => "English",
                    Language::Russian => "Русский",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.settings.language, Language::English, "English");
                    ui.selectable_value(&mut state.settings.language, Language::Russian, "Русский");
                });
        });
        ui.add_space(SPACE_2);
        quality_combo(
            ui,
            "settings-quality-preset",
            language,
            &mut state.quality_preset,
        );
        ui.add_space(SPACE_2);
        let mut expert = state.expert_mode();
        if ui.checkbox(&mut expert, tr("Expert Mode")).changed() {
            state.set_expert_mode(expert);
        }
        ui.label(
            RichText::new(tr("Show advanced technical settings and paths"))
                .small()
                .color(TEXT_SECONDARY),
        );
        let mut reduce_motion = state.reduce_motion();
        if ui
            .checkbox(&mut reduce_motion, tr("Reduce motion"))
            .changed()
        {
            state.set_reduce_motion(reduce_motion);
        }
        ui.label(
            RichText::new(tr(
                "Panel, tab, dialog, and notification transitions become instant.",
            ))
            .small()
            .color(TEXT_SECONDARY),
        );
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Project archive"),
            Some(tr(
                "Bundle finished books, generated images, dubbed media, and metadata into one ZIP archive.",
            )),
        );
        let archive_path = PathBuf::from(state.settings.project_export_output.trim());
        if let Some(folder) = folder_picker_row(
            ui,
            language,
            tr("Save folder"),
            archive_path.parent().unwrap_or_else(|| Path::new(".")),
        ) {
            let file_name = archive_path
                .file_name()
                .map(|name| name.to_owned())
                .unwrap_or_else(|| "meais-project.zip".into());
            state.settings.project_export_output =
                folder.join(file_name).to_string_lossy().into_owned();
        }
        if let Some(file_name) = file_name_label(&state.settings.project_export_output) {
            ui.label(RichText::new(file_name).color(TEXT_PRIMARY).strong());
        }
        if expert_mode {
            ui.add_space(SPACE_2);
            ui.label(tr("Archive output path"));
            ui.add(
                egui::TextEdit::singleline(&mut state.settings.project_export_output)
                    .desired_width(f32::INFINITY),
            );
        }
        ui.add_space(SPACE_2);
        let running = state
            .jobs
            .export
            .progress
            .as_ref()
            .is_some_and(crate::ui::JobProgress::is_running);
        if ui
            .add_enabled(!running, egui::Button::new(tr("Export project archive")))
            .clicked()
        {
            action = Some(SettingsAction::ExportProject);
        }
        if let Some(progress) = state.jobs.export.progress.clone() {
            ui.add_space(SPACE_2);
            if crate::ui::job_progress_card(ui, language, &progress, state.reduce_motion()) {
                state.jobs.cancel_export();
            }
        }
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("First-run setup"),
            Some(tr("Check hardware, review recommendations, download selected components, or open examples.")),
        );
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Info, tr("Open setup wizard")).clicked() {
                state.open_setup_wizard();
            }
            if icon_text_button(ui, OrbIcon::Info, tr("About")).clicked() {
                state.toggle_overlay(Overlay::About);
            }
        });
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Session autosave"),
            Some(tr("Restore the last session silently after a clean exit and with a notification after a crash")),
        );
        ui.checkbox(
            &mut state.settings.autosave_enabled,
            tr("Autosave open projects"),
        );
        ui.horizontal(|ui| {
            ui.label(tr("Interval (seconds)"));
            ui.add_enabled(
                state.settings.autosave_enabled,
                egui::DragValue::new(&mut state.settings.autosave_interval_seconds)
                    .range(5..=3_600)
                    .speed(5),
            );
        });
        if expert_mode {
            ui.label(
                RichText::new(state.paths.home().join("autosave").display().to_string())
                    .monospace()
                    .small()
                    .color(TEXT_SECONDARY),
            );
        }
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Save, tr("Save session now")).clicked() {
                action = Some(SettingsAction::SaveSession);
            }
            let can_restore = can_restore_session(state.jobs.has_running_jobs());
            if ui
                .add_enabled_ui(can_restore, |ui| {
                    icon_text_button(ui, OrbIcon::Refresh, tr("Restore saved session"))
                })
                .inner
                .clicked()
            {
                action = Some(SettingsAction::RestoreSession);
            }
            if !can_restore {
                ui.colored_label(
                    WARNING,
                    tr("Wait for running jobs to finish before restoring"),
                );
            }
            if crate::theme::secondary_button(ui, tr("Discard saved session")).clicked() {
                action = Some(SettingsAction::DiscardRestore);
            }
        });
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(ui, tr("Hardware profile"), None);
        if let Some(profile) = &state.hardware.profile {
            for gpu in &profile.gpus {
                ui.label(format!(
                    "{} · {:.1} / {:.1} GiB VRAM",
                    gpu.name,
                    gpu.free_vram_mb as f64 / 1024.0,
                    gpu.total_vram_mb as f64 / 1024.0
                ));
            }
            if profile.gpus.is_empty() {
                ui.label(tr("No discrete GPU reported; CPU workers remain available"));
            }
            ui.label(format!(
                "RAM: {:.1} / {:.1} GiB",
                profile.ram.available_mb as f64 / 1024.0,
                profile.ram.total_mb as f64 / 1024.0
            ));
        }
        if let Some(error) = state.hardware.gpu_detection_error() {
            ui.colored_label(ERROR, message(language, error));
        }
        ui.separator();
        section_header(ui, tr("GPU lock"), None);
        if let Some(lock) = &state.gpu_lock.state {
            ui.label(format!("{}: {}", tr("Model"), lock.holder.model_id));
            if expert_mode {
                ui.label(format!(
                    "{}: {} / {} · PID {} · {}",
                    tr("Holder"),
                    lock.holder.app,
                    lock.holder.tab,
                    lock.holder.pid,
                    lock.holder.heartbeat_at.to_rfc3339()
                ));
                ui.label(format!(
                    "{} · {} {}",
                    state.paths.gpu_lock_file().display(),
                    lock.waiting.len(),
                    tr("waiting requests")
                ));
            }
        } else {
            ui.colored_label(SUCCESS, tr("GPU lock is free"));
        }
        if let Some(error) = &state.gpu_lock.error {
            ui.colored_label(ERROR, message(language, error));
        }
        if icon_text_button(ui, OrbIcon::Refresh, tr("Refresh hardware + GPU lock")).clicked() {
            state.refresh_runtime_status();
        }
    });
    if expert_mode {
        ui.add_space(SPACE_3);
        show_card(ui, |ui| {
            section_header(ui, tr("Paths & storage"), None);
            paths(ui, language, &state.paths);
            ui.label(RichText::new(state.paths.gpu_lock_file().display().to_string()).monospace());
            ui.separator();
            section_header(ui, tr("Palette"), None);
            for (name, color) in [
                (tr("Canvas"), CANVAS),
                (tr("Panel"), PANEL),
                (tr("Elevated"), ELEVATED),
                (tr("Border"), BORDER),
                (tr("Primary text"), TEXT_PRIMARY),
                (tr("Secondary text"), TEXT_SECONDARY),
                (tr("Honey"), HONEY),
                (tr("Deep honey"), DEEP_HONEY),
                (tr("Success"), SUCCESS),
                (tr("Warning"), WARNING),
                (tr("Error"), ERROR),
            ] {
                swatch(ui, name, color);
            }
            if let Some(profile) = &state.hardware.profile {
                ui.label(RichText::new(profile.probed_at.to_rfc3339()).small());
            }
        });
    }
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(ui, tr("Keyboard shortcuts"), None);
        crate::shortcuts::shortcut_list(ui, language);
        if crate::theme::secondary_button(ui, tr("Show shortcut guide")).clicked() {
            state.show_shortcuts();
        }
    });
    action
}

pub(crate) fn can_restore_session(has_running_jobs: bool) -> bool {
    !has_running_jobs
}

fn paths(ui: &mut egui::Ui, language: Language, paths: &MeaisPaths) {
    for (name, path) in [
        (t(language, "Home"), paths.home().to_path_buf()),
        (t(language, "Models"), paths.models().to_path_buf()),
        (t(language, "Runtime"), paths.runtime()),
        (t(language, "Cache"), paths.cache()),
        (t(language, "State"), paths.state()),
    ] {
        ui.label(name);
        ui.label(
            RichText::new(path.display().to_string())
                .monospace()
                .small()
                .color(TEXT_SECONDARY),
        );
    }
}

fn swatch(ui: &mut egui::Ui, name: &str, color: Color32) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(32.0, 20.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 4.0, color);
        ui.label(format!(
            "{name} · #{:02X}{:02X}{:02X}",
            color.r(),
            color.g(),
            color.b()
        ));
    });
}

#[cfg(test)]
mod tests {
    use super::{can_restore_session, language_label};
    use crate::i18n::Language;

    #[test]
    fn restoring_is_blocked_while_jobs_can_still_write_state() {
        assert!(can_restore_session(false));
        assert!(!can_restore_session(true));
    }

    #[test]
    fn language_label_is_never_mixed() {
        assert_eq!(language_label(Language::Russian), "Язык");
        assert_eq!(language_label(Language::English), "Language");
    }
}
