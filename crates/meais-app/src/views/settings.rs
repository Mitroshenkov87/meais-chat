use egui::{Color32, RichText};
use meais_core::gpu_lock::GPU_LOCK_SCHEMA;
use meais_core::MeaisPaths;

use crate::state::AppState;
use crate::theme::{section_header, BORDER, CANVAS, CYAN, ELEVATED, ERROR, GOLD, PANEL, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING};
use crate::views::notice;

pub fn show(ui: &mut egui::Ui, state: &mut AppState) {
    section_header(ui, "Settings & diagnostics", Some("Shared paths, hardware, GPU arbitration, and Orb Core"));
    ui.add_space(8.0);
    ui.columns(2, |columns| {
        crate::theme::card_frame().show(&mut columns[0], |ui| {
            section_header(ui, "Paths & storage", None);
            paths(ui, &state.paths);
            ui.separator();
            section_header(ui, "Hardware profile", None);
            if let Some(profile) = &state.hardware.profile {
                for gpu in &profile.gpus {
                    ui.label(format!("{} · {} · {}/{} MiB VRAM free", gpu.name, gpu.vendor, gpu.free_vram_mb, gpu.total_vram_mb));
                    if let Some(driver) = &gpu.driver_version {
                        ui.label(format!("Driver {driver}"));
                    }
                }
                if profile.gpus.is_empty() {
                    ui.label("No discrete GPU reported; CPU workers remain available");
                }
                ui.label(format!("RAM: {} MiB available / {} MiB total", profile.ram.available_mb, profile.ram.total_mb));
                ui.label(RichText::new(format!("Probed {}", profile.probed_at.to_rfc3339())).small().color(TEXT_SECONDARY));
            }
            if let Some(error) = &state.hardware.error {
                ui.colored_label(ERROR, error);
            }
            if ui.button("Refresh hardware + GPU lock").clicked() {
                state.refresh_runtime_status();
            }
        });
        crate::theme::card_frame().show(&mut columns[1], |ui| {
            section_header(ui, "GPU lock", Some(GPU_LOCK_SCHEMA));
            ui.label(RichText::new(state.paths.gpu_lock_file().display().to_string()).monospace());
            if let Some(lock) = &state.gpu_lock.state {
                ui.label(format!("Holder: {} / {}", lock.holder.app, lock.holder.tab));
                ui.label(format!("Model: {} · {} MiB · priority {}", lock.holder.model_id, lock.holder.vram_mb, lock.holder.priority));
                ui.label(format!("PID {} · heartbeat {}", lock.holder.pid, lock.holder.heartbeat_at.to_rfc3339()));
                ui.label(format!("{} waiting requests", lock.waiting.len()));
                for waiting in &lock.waiting {
                    ui.label(format!("Waiting: {} / {} · PID {}", waiting.app, waiting.tab, waiting.pid));
                }
            } else {
                ui.colored_label(SUCCESS, "GPU lock is free");
            }
            if let Some(error) = &state.gpu_lock.error {
                ui.colored_label(ERROR, error);
            }
            ui.separator();
            section_header(ui, "Orb Core palette", Some("Midnight navy · luminous cyan · brushed gold"));
            for (name, color) in [("Canvas", CANVAS), ("Panel", PANEL), ("Elevated", ELEVATED), ("Border", BORDER), ("Primary text", TEXT_PRIMARY), ("Secondary text", TEXT_SECONDARY), ("Cyan", CYAN), ("Gold", GOLD), ("Success", SUCCESS), ("Warning", WARNING), ("Error", ERROR)] {
                swatch(ui, name, color);
            }
        });
    });
    ui.add_space(8.0);
    crate::theme::card_frame().show(ui, |ui| {
        section_header(ui, "Keyboard shortcuts", None);
        for (keys, action) in [("Ctrl+1 … Ctrl+5", "Switch studio"), ("Ctrl+M", "Toggle Model Manager"), ("Ctrl+,", "Toggle Settings"), ("Ctrl+Enter", "Send chat prompt"), ("Esc", "Close overlay")] {
            ui.horizontal(|ui| {
                ui.label(RichText::new(keys).monospace().color(CYAN));
                ui.label(action);
            });
        }
    });
    let notice = state.settings.command_query.is_empty().then_some("Command search: use Ctrl+1…5 to jump directly to a studio.".to_owned());
    notice_ui(ui, &notice);
}

fn paths(ui: &mut egui::Ui, paths: &MeaisPaths) {
    for (name, path) in [("Home", paths.home()), ("Models", paths.models()), ("Runtime", &paths.runtime()), ("Cache", &paths.cache()), ("State", &paths.state())] {
        ui.label(name);
        ui.label(RichText::new(path.display().to_string()).monospace().small().color(TEXT_SECONDARY));
    }
}

fn swatch(ui: &mut egui::Ui, name: &str, color: Color32) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(28.0, 18.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 4.0, color);
        ui.label(format!("{name} · #{:02X}{:02X}{:02X}", color.r(), color.g(), color.b()));
    });
}

fn notice_ui(ui: &mut egui::Ui, value: &Option<String>) {
    notice(ui, value);
}
