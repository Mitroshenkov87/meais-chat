use egui::{CollapsingHeader, Color32, RichText};
use meais_core::gpu_lock::GPU_LOCK_SCHEMA;
use meais_core::MeaisPaths;

use crate::icons::{icon_text_button, OrbIcon};
use crate::state::AppState;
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
}

pub fn show(ui: &mut egui::Ui, state: &mut AppState) -> Option<SettingsAction> {
    let mut action = None;
    page_header(
        ui,
        "Theme & Settings",
        Some("Appearance, diagnostics, and GPU arbitration"),
    );
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            "Appearance & accessibility",
            Some("Graphite palette and interaction preferences"),
        );
        let mut reduce_motion = state.reduce_motion();
        if ui.checkbox(&mut reduce_motion, "Reduce motion").changed() {
            state.set_reduce_motion(reduce_motion);
        }
        ui.label(
            RichText::new("Panel, tab, dialog, and notification transitions become instant.")
                .small()
                .color(TEXT_SECONDARY),
        );
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            "Session autosave",
            Some("Restore the last session silently after a clean exit and with a notification after a crash"),
        );
        ui.checkbox(
            &mut state.settings.autosave_enabled,
            "Autosave open projects",
        );
        ui.horizontal(|ui| {
            ui.label("Interval (seconds)");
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
            if icon_text_button(ui, OrbIcon::Save, "Save session now").clicked() {
                action = Some(SettingsAction::SaveSession);
            }
            if icon_text_button(ui, OrbIcon::Refresh, "Restore saved session").clicked() {
                action = Some(SettingsAction::RestoreSession);
            }
            if crate::theme::secondary_button(ui, "Discard saved session").clicked() {
                action = Some(SettingsAction::DiscardRestore);
            }
        });
    });
    ui.add_space(SPACE_3);
    ui.columns(2, |columns| {
        show_card(&mut columns[0], |ui| {
            section_header(ui, "Paths & storage", None);
            CollapsingHeader::new("Details").show(ui, |ui| paths(ui, &state.paths));
            ui.separator();
            section_header(ui, "Hardware profile", None);
            if let Some(profile) = &state.hardware.profile {
                for gpu in &profile.gpus {
                    ui.label(format!(
                        "{} · {} · {}/{} MiB VRAM free",
                        gpu.name, gpu.vendor, gpu.free_vram_mb, gpu.total_vram_mb
                    ));
                    if let Some(driver) = &gpu.driver_version {
                        ui.label(format!("Driver {driver}"));
                    }
                }
                if profile.gpus.is_empty() {
                    ui.label("No discrete GPU reported; CPU workers remain available");
                }
                ui.label(format!(
                    "RAM: {} MiB available / {} MiB total",
                    profile.ram.available_mb, profile.ram.total_mb
                ));
                ui.label(
                    RichText::new(format!("Probed {}", profile.probed_at.to_rfc3339()))
                        .small()
                        .color(TEXT_SECONDARY),
                );
            }
            if let Some(error) = &state.hardware.error {
                ui.colored_label(ERROR, error);
            }
            if icon_text_button(ui, OrbIcon::Refresh, "Refresh hardware + GPU lock").clicked() {
                state.refresh_runtime_status();
            }
        });
        show_card(&mut columns[1], |ui| {
            section_header(ui, "GPU lock", Some(GPU_LOCK_SCHEMA));
            CollapsingHeader::new("Details").show(ui, |ui| {
                ui.label(
                    RichText::new(state.paths.gpu_lock_file().display().to_string()).monospace(),
                );
            });
            if let Some(lock) = &state.gpu_lock.state {
                ui.label(format!("Holder: {} / {}", lock.holder.app, lock.holder.tab));
                ui.label(format!(
                    "Model: {} · {} MiB · priority {}",
                    lock.holder.model_id, lock.holder.vram_mb, lock.holder.priority
                ));
                ui.label(format!(
                    "PID {} · heartbeat {}",
                    lock.holder.pid,
                    lock.holder.heartbeat_at.to_rfc3339()
                ));
                ui.label(format!("{} waiting requests", lock.waiting.len()));
                for waiting in &lock.waiting {
                    ui.label(format!(
                        "Waiting: {} / {} · PID {}",
                        waiting.app, waiting.tab, waiting.pid
                    ));
                }
            } else {
                ui.colored_label(SUCCESS, "GPU lock is free");
            }
            if let Some(error) = &state.gpu_lock.error {
                ui.colored_label(ERROR, error);
            }
            ui.separator();
            section_header(
                ui,
                "Palette",
                Some("Maximally dark graphite · nuclear honey accents"),
            );
            for (name, color) in [
                ("Canvas", CANVAS),
                ("Panel", PANEL),
                ("Elevated", ELEVATED),
                ("Border", BORDER),
                ("Primary text", TEXT_PRIMARY),
                ("Secondary text", TEXT_SECONDARY),
                ("Honey", HONEY),
                ("Deep honey", DEEP_HONEY),
                ("Success", SUCCESS),
                ("Warning", WARNING),
                ("Error", ERROR),
            ] {
                swatch(ui, name, color);
            }
        });
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(ui, "Keyboard shortcuts", None);
        crate::shortcuts::shortcut_list(ui);
        if crate::theme::secondary_button(ui, "Show shortcut guide").clicked() {
            state.show_shortcuts();
        }
        ui.add_space(SPACE_2);
        pill(ui, "Graphite surfaces · honey actions · 4/8 px grid");
    });
    let message = state
        .settings
        .command_query
        .is_empty()
        .then_some("Use Ctrl+K to search studios, settings, and actions.".to_owned());
    notice(ui, &message);
    action
}

fn paths(ui: &mut egui::Ui, paths: &MeaisPaths) {
    for (name, path) in [
        ("Home", paths.home()),
        ("Models", paths.models()),
        ("Runtime", &paths.runtime()),
        ("Cache", &paths.cache()),
        ("State", &paths.state()),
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
