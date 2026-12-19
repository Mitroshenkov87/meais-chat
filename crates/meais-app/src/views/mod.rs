pub mod books;
pub mod chat;
pub mod dubbing;
pub mod images;
pub mod models;
pub mod settings;
pub mod viewer;

use std::path::PathBuf;

use egui::{RichText, Ui};

use crate::theme::{ERROR, TEXT_SECONDARY};

pub fn notice(ui: &mut Ui, notice: &Option<String>) {
    if let Some(notice) = notice {
        ui.add_space(6.0);
        ui.label(RichText::new(notice).color(TEXT_SECONDARY).italics());
    }
}

pub fn error(ui: &mut Ui, error: &Option<String>) {
    if let Some(error) = error {
        ui.colored_label(ERROR, error);
    }
}

pub fn path_editor(ui: &mut Ui, path: &mut PathBuf) -> egui::Response {
    let mut text = path.to_string_lossy().into_owned();
    let response = ui.text_edit_singleline(&mut text);
    if response.changed() {
        *path = PathBuf::from(text);
    }
    response
}

pub fn format_duration(milliseconds: u64) -> String {
    let seconds = milliseconds / 1_000;
    format!("{:02}:{:02}:{:02}", seconds / 3_600, seconds / 60 % 60, seconds % 60)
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
