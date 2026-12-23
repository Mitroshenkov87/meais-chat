pub mod about;
pub mod books;
pub mod chat;
pub mod command_palette;
pub mod dubbing;
pub mod images;
pub mod job_log;
pub mod models;
pub mod right_panel;
pub mod settings;
pub mod setup_wizard;
pub mod viewer;
pub mod voices;

use std::path::PathBuf;

use egui::{RichText, Ui};

use crate::i18n::{message, t, Language};
use crate::theme::{ERROR, HONEY, SPACE_2, TEXT_SECONDARY};

pub const PLAN_PREVIEW_BANNER_TEXT: &str =
    "Plan preview — live worker execution is not wired yet";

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
