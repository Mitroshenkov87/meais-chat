pub mod about;
pub mod auto_dataset;
pub mod books;
pub mod chat;
pub mod command_palette;
pub mod dubbing;
pub mod images;
pub mod job_log;
pub(crate) mod lora_merge;
pub mod models;
pub mod p2p;
pub mod right_panel;
pub mod settings;
pub mod setup_wizard;
pub mod viewer;
pub mod voices;

use std::path::PathBuf;

use egui::{RichText, Ui};

use crate::i18n::{message, t, Language};
use crate::theme::{ERROR, HONEY, SPACE_2, TEXT_SECONDARY};

pub const PLAN_PREVIEW_BANNER_TEXT: &str = "Plan preview — live worker execution is not wired yet";

pub fn plan_preview_banner(ui: &mut Ui, language: Language) {
    ui.colored_label(
        HONEY,
        RichText::new(t(language, PLAN_PREVIEW_BANNER_TEXT)).strong(),
    );
}

pub fn notice(ui: &mut Ui, language: Language, notice: &Option<String>) {
    if let Some(notice) = notice {
        ui.add_space(SPACE_2);
        ui.label(
            RichText::new(message(language, notice))
                .color(TEXT_SECONDARY)
                .italics(),
        );
    }
}

pub fn error(ui: &mut Ui, language: Language, error: &Option<String>) {
    if let Some(error) = error {
        ui.colored_label(ERROR, message(language, error));
    }
}

pub fn path_editor(ui: &mut Ui, path: &mut PathBuf) -> egui::Response {
    let mut text = path.to_string_lossy().into_owned();
    let response = ui.add(egui::TextEdit::singleline(&mut text).desired_width(f32::INFINITY));
    if response.changed() {
        *path = PathBuf::from(text);
    }
    response
}

pub fn text_edit_row(
    ui: &mut Ui,
    text: &mut String,
    hint: &str,
    actions: impl FnOnce(&mut Ui),
) -> egui::Response {
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            actions(ui);
            ui.add(
                egui::TextEdit::singleline(text)
                    .hint_text(hint)
                    .desired_width(ui.available_width()),
            )
        })
        .inner
    })
    .inner
}

pub fn path_edit_row(
    ui: &mut Ui,
    path: &mut PathBuf,
    hint: &str,
    actions: impl FnOnce(&mut Ui),
) -> egui::Response {
    let mut text = path.to_string_lossy().into_owned();
    let response = text_edit_row(ui, &mut text, hint, actions);
    if response.changed() {
        *path = PathBuf::from(text);
    }
    response
}

pub fn quality_combo(
    ui: &mut Ui,
    id_salt: &str,
    language: Language,
    preset: &mut crate::state::QualityPreset,
) -> bool {
    let before = *preset;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(t(language, "Quality")).color(crate::theme::TEXT_PRIMARY));
        egui::ComboBox::from_id_salt(id_salt)
            .selected_text(preset.label(language))
            .show_ui(ui, |ui| {
                for option in crate::state::QualityPreset::ALL {
                    ui.selectable_value(preset, option, option.label(language));
                }
            });
    });
    *preset != before
}

pub fn folder_label(folder: &std::path::Path) -> String {
    folder
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| folder.display().to_string())
}

pub fn file_name_label(path: &str) -> Option<String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return None;
    }
    std::path::Path::new(trimmed)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
}

pub fn folder_picker_row(
    ui: &mut Ui,
    language: Language,
    label: &str,
    folder: &std::path::Path,
) -> Option<PathBuf> {
    let mut selected = None;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).color(crate::theme::TEXT_PRIMARY));
        ui.label(
            RichText::new(folder_label(folder))
                .strong()
                .color(crate::theme::TEXT_PRIMARY),
        );
        if crate::icons::icon_text_button(
            ui,
            crate::icons::OrbIcon::Folder,
            t(language, "Choose folder..."),
        )
        .clicked()
        {
            selected = native_pick_folder(folder);
        }
    });
    selected
}

pub fn native_pick_folder(initial: &std::path::Path) -> Option<PathBuf> {
    platform_pick_folder(initial)
}

pub fn native_save_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    platform_save_file(initial, title)
}

pub fn native_pick_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    platform_pick_file(initial, title)
}

fn dialog_output(mut command: std::process::Command) -> Option<Option<PathBuf>> {
    let output = command.stderr(std::process::Stdio::null()).output().ok()?;
    if !output.status.success() {
        return Some(None);
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if text.is_empty() {
        Some(None)
    } else {
        Some(Some(PathBuf::from(text)))
    }
}

#[cfg(target_os = "linux")]
fn platform_pick_folder(initial: &std::path::Path) -> Option<PathBuf> {
    let mut zenity = std::process::Command::new("zenity");
    zenity
        .arg("--file-selection")
        .arg("--directory")
        .arg("--title")
        .arg("Choose folder");
    if initial.is_dir() {
        zenity.arg(format!("--filename={}/", initial.display()));
    }
    if let Some(result) = dialog_output(zenity) {
        return result;
    }
    let mut kdialog = std::process::Command::new("kdialog");
    kdialog.arg("--getexistingdirectory").arg(initial);
    dialog_output(kdialog).flatten()
}

#[cfg(target_os = "linux")]
fn platform_save_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let mut zenity = std::process::Command::new("zenity");
    zenity
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            "--title",
        ])
        .arg(title)
        .arg(format!("--filename={}", initial.display()));
    if let Some(result) = dialog_output(zenity) {
        return result;
    }
    let mut kdialog = std::process::Command::new("kdialog");
    kdialog.arg("--getsavefilename").arg(initial);
    dialog_output(kdialog).flatten()
}

#[cfg(target_os = "linux")]
fn platform_pick_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let start_dir = initial
        .parent()
        .filter(|dir| dir.is_dir())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut zenity = std::process::Command::new("zenity");
    zenity.arg("--file-selection").arg("--title").arg(title);
    if initial.is_file() {
        zenity.arg(format!("--filename={}", initial.display()));
    }
    if let Some(result) = dialog_output(zenity) {
        return result;
    }
    let mut kdialog = std::process::Command::new("kdialog");
    kdialog.arg("--getopenfilename").arg(start_dir);
    dialog_output(kdialog).flatten()
}

#[cfg(target_os = "windows")]
fn powershell_dialog(script: &str) -> Option<PathBuf> {
    let mut command = std::process::Command::new("powershell");
    command
        .args(["-NoProfile", "-STA", "-Command"])
        .arg(script)
        .creation_flags(0x0800_0000);
    dialog_output(command).flatten()
}

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
fn platform_pick_folder(initial: &std::path::Path) -> Option<PathBuf> {
    let path = initial.to_string_lossy().replace('\'', "''");
    powershell_dialog(&format!(
        "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.SelectedPath = '{path}'; if ($d.ShowDialog() -eq 'OK') {{ [Console]::WriteLine($d.SelectedPath) }}"
    ))
}

#[cfg(target_os = "windows")]
fn platform_save_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let title = title.replace('\'', "''");
    let path = initial.to_string_lossy().replace('\'', "''");
    powershell_dialog(&format!(
        "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.SaveFileDialog; $d.Title = '{title}'; $d.FileName = '{path}'; $d.OverwritePrompt = $true; if ($d.ShowDialog() -eq 'OK') {{ [Console]::WriteLine($d.FileName) }}"
    ))
}

#[cfg(target_os = "windows")]
fn platform_pick_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let title = title.replace('\'', "''");
    let path = initial.to_string_lossy().replace('\'', "''");
    powershell_dialog(&format!(
        "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = '{title}'; $d.InitialDirectory = '{}'; if (Test-Path '{path}') {{ $d.FileName = '{path}' }}; if ($d.ShowDialog() -eq 'OK') {{ [Console]::WriteLine($d.FileName) }}",
        initial
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .display()
    ))
}

#[cfg(target_os = "macos")]
fn platform_pick_folder(initial: &std::path::Path) -> Option<PathBuf> {
    let script = format!(
        "POSIX path of (choose folder default location (POSIX file \"{}\"))",
        initial.to_string_lossy().replace('"', "")
    );
    dialog_output({
        let mut command = std::process::Command::new("osascript");
        command.args(["-e", &script]);
        command
    })
    .flatten()
}

#[cfg(target_os = "macos")]
fn platform_save_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let name = initial
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .replace('"', "");
    let script = format!(
        "POSIX path of (choose file name with prompt \"{}\" default name \"{name}\")",
        title.replace('"', "")
    );
    dialog_output({
        let mut command = std::process::Command::new("osascript");
        command.args(["-e", &script]);
        command
    })
    .flatten()
}

#[cfg(target_os = "macos")]
fn platform_pick_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let prompt = title.replace('"', "");
    let script = format!(
        "POSIX path of (choose file with prompt \"{prompt}\" default location (POSIX file \"{}\"))",
        initial
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .to_string_lossy()
            .replace('"', "")
    );
    dialog_output({
        let mut command = std::process::Command::new("osascript");
        command.args(["-e", &script]);
        command
    })
    .flatten()
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn platform_pick_folder(initial: &std::path::Path) -> Option<PathBuf> {
    let _ = initial;
    None
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn platform_save_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let _ = (initial, title);
    None
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn platform_pick_file(initial: &std::path::Path, title: &str) -> Option<PathBuf> {
    let _ = (initial, title);
    None
}

pub fn format_duration(milliseconds: u64) -> String {
    let seconds = milliseconds / 1_000;
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3_600,
        seconds / 60 % 60,
        seconds % 60
    )
}

pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} {}", UNITS[unit])
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod smoke_tests {
    use crate::i18n::Language;
    use crate::state::{AppState, StudioTab};
    use eframe::egui;

    fn run_frame(ctx: &egui::Context, mut render: impl FnMut(&mut egui::Ui)) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| render(ui));
        output.textures_delta.clear();
    }

    #[test]
    fn polished_views_render_at_1440x900_in_both_languages() {
        for language in [Language::English, Language::Russian] {
            let directory = tempfile::tempdir().expect("temp dir");
            let paths = meais_core::MeaisPaths::from_home(directory.path());
            let mut state = AppState::new(paths);
            state.close_overlay();
            let ctx = egui::Context::default();
            crate::theme::apply_theme(&ctx);
            for expert_mode in [false, true] {
                state.right_panel.manual_settings = expert_mode;
                for tab in StudioTab::ALL {
                    if matches!(tab, StudioTab::CanvasStudio | StudioTab::LoraStudio) {
                        continue;
                    }
                    state.active_tab = tab;
                    for _ in 0..2 {
                        run_frame(&ctx, |ui| match tab {
                            StudioTab::Chat => {
                                super::chat::show(
                                    ui,
                                    language,
                                    &mut state.chat,
                                    &state.chat_store,
                                    true,
                                    expert_mode,
                                );
                            }
                            StudioTab::Books => super::books::show(
                                ui,
                                language,
                                &mut state.books,
                                &mut state.jobs,
                                true,
                                &mut state.quality_preset,
                                expert_mode,
                            ),
                            StudioTab::DubStudio => super::dubbing::show(
                                ui,
                                language,
                                &mut state.dubbing,
                                &mut state.jobs,
                                true,
                                &mut state.quality_preset,
                                expert_mode,
                            ),
                            StudioTab::Viewer => super::viewer::show(
                                ui,
                                language,
                                &mut state.viewer,
                                &mut state.cross_tab,
                                &mut state.thumbnails,
                                &mut state.jobs,
                                true,
                                &mut state.quality_preset,
                                expert_mode,
                            ),
                            StudioTab::CanvasStudio | StudioTab::LoraStudio => {}
                        });
                    }
                }
                for overlay_index in 0..3 {
                    let title = match overlay_index {
                        0 => "smoke-settings",
                        1 => "smoke-models",
                        _ => "smoke-job-log",
                    };
                    run_frame(&ctx, |ui| {
                        let ctx = ui.ctx().clone();
                        egui::Window::new(title).show(&ctx, |ui| match overlay_index {
                            0 => {
                                super::settings::show(ui, &mut state);
                            }
                            1 => super::models::show(
                                ui,
                                language,
                                &mut state.models,
                                &mut state.jobs,
                                &state.paths,
                                &state.hardware,
                                true,
                                expert_mode,
                                state.settings.nsfw_enabled,
                            ),
                            _ => super::job_log::show(ui, &mut state),
                        });
                    });
                }
            }
        }
    }
}
