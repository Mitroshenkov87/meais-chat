use egui::{CollapsingHeader, Color32, ComboBox, RichText};
use meais_core::gpu_lock::GPU_LOCK_SCHEMA;
use meais_core::MeaisPaths;

use crate::i18n::{message, t, Language};
use crate::icons::{icon_text_button, OrbIcon};
use crate::state::{AppState, Overlay};
use crate::theme::{
    page_header, pill, section_header, show_card, BORDER, CANVAS, DEEP_HONEY, ELEVATED, ERROR,
    HONEY, PANEL, SPACE_2, SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};
use crate::views::notice;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsAction {
    SaveSession,
    RestoreSession,
    DiscardRestore,
    ExportProject,
}

pub fn show(ui: &mut egui::Ui, state: &mut AppState) -> Option<SettingsAction> {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    let mut action = None;
    page_header(
        ui,
        tr("Theme & Settings"),
        Some(tr("Appearance, diagnostics, and GPU arbitration")),
    );
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Appearance & accessibility"),
            Some(tr("Graphite palette and interaction preferences")),
        );
        ui.horizontal(|ui| {
            ui.label(tr("Language / Язык"));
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
            tr("First-run setup"),
            Some(tr("Check hardware, review recommendations, download selected components, or open examples.")),
        );
        if icon_text_button(ui, OrbIcon::Info, tr("Open setup wizard")).clicked() {
            state.open_setup_wizard();
        }
        if icon_text_button(ui, OrbIcon::Info, tr("About")).clicked() {
            state.toggle_overlay(Overlay::About);
        }
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Project archive"),
            Some(tr("Bundle finished books, generated images, dubbed media, and metadata into one ZIP archive.")),
        );
        ui.label(tr("Archive output path"));
        ui.add(
            egui::TextEdit::singleline(&mut state.settings.project_export_output)
                .desired_width(f32::INFINITY),
        );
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
        ui.label(
            RichText::new(state.paths.home().join("autosave").display().to_string())
                .monospace()
                .small()
                .color(TEXT_SECONDARY),
        );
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
    ui.columns(2, |columns| {
        show_card(&mut columns[0], |ui| {
            section_header(ui, tr("Paths & storage"), None);
            CollapsingHeader::new(tr("Details")).show(ui, |ui| paths(ui, language, &state.paths));
            ui.separator();
            section_header(ui, tr("Hardware profile"), None);
            if let Some(profile) = &state.hardware.profile {
                for gpu in &profile.gpus {
                    ui.label(format!(
                        "{} · {} · {}/{} MiB VRAM",
                        gpu.name, gpu.vendor, gpu.free_vram_mb, gpu.total_vram_mb
                    ));
                    if let Some(driver) = &gpu.driver_version {
                        ui.label(format!("{} {driver}", tr("Driver")));
                    }
                }
                if profile.gpus.is_empty() {
                    ui.label(tr("No discrete GPU reported; CPU workers remain available"));
                }
                ui.label(format!(
                    "RAM: {} MiB / {} MiB",
                    profile.ram.available_mb, profile.ram.total_mb
                ));
                ui.label(
                    RichText::new(profile.probed_at.to_rfc3339())
                        .small()
                        .color(TEXT_SECONDARY),
                );
            }
            if let Some(error) = state.hardware.gpu_detection_error() {
                ui.colored_label(ERROR, message(language, error));
            }
            if icon_text_button(ui, OrbIcon::Refresh, tr("Refresh hardware + GPU lock")).clicked() {
                state.refresh_runtime_status();
            }
        });
        show_card(&mut columns[1], |ui| {
            section_header(ui, tr("GPU lock"), Some(GPU_LOCK_SCHEMA));
            CollapsingHeader::new(tr("Details")).show(ui, |ui| {
                ui.label(
                    RichText::new(state.paths.gpu_lock_file().display().to_string()).monospace(),
                );
            });
            if let Some(lock) = &state.gpu_lock.state {
                ui.label(format!(
                    "{}: {} / {}",
                    tr("Holder"),
                    lock.holder.app,
                    lock.holder.tab
                ));
                ui.label(format!(
                    "{}: {} · {} MiB · {}",
                    tr("Model"),
                    lock.holder.model_id,
                    lock.holder.vram_mb,
                    lock.holder.priority
                ));
                ui.label(format!(
                    "PID {} · {}",
                    lock.holder.pid,
                    lock.holder.heartbeat_at.to_rfc3339()
                ));
                ui.label(format!("{} {}", lock.waiting.len(), tr("waiting requests")));
                for waiting in &lock.waiting {
                    ui.label(format!(
                        "{}: {} / {} · PID {}",
                        tr("Waiting"),
                        waiting.app,
                        waiting.tab,
                        waiting.pid
                    ));
                }
            } else {
                ui.colored_label(SUCCESS, tr("GPU lock is free"));
            }
            if let Some(error) = &state.gpu_lock.error {
                ui.colored_label(ERROR, message(language, error));
            }
            ui.separator();
            section_header(
                ui,
                tr("Palette"),
                Some(tr("Maximally dark graphite · nuclear honey accents")),
            );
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
        });
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(ui, tr("Keyboard shortcuts"), None);
        crate::shortcuts::shortcut_list(ui, language);
        if crate::theme::secondary_button(ui, tr("Show shortcut guide")).clicked() {
            state.show_shortcuts();
        }
        ui.add_space(SPACE_2);
        pill(ui, tr("Graphite surfaces · honey actions · 4/8 px grid"));
    });
    let message = state
        .settings
        .command_query
        .is_empty()
        .then(|| tr("Use Ctrl+K to search studios, settings, and actions.").to_owned());
    notice(ui, language, &message);
    action
}

pub(crate) fn can_restore_session(has_running_jobs: bool) -> bool {
    !has_running_jobs
}

fn paths(ui: &mut egui::Ui, language: Language, paths: &MeaisPaths) {
    for (name, path) in [
        (t(language, "Home"), paths.home()),
        (t(language, "Models"), paths.models()),
        (t(language, "Runtime"), &paths.runtime()),
        (t(language, "Cache"), &paths.cache()),
        (t(language, "State"), &paths.state()),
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
    use super::can_restore_session;

    #[test]
    fn restoring_is_blocked_while_jobs_can_still_write_state() {
        assert!(can_restore_session(false));
        assert!(!can_restore_session(true));
    }
}
