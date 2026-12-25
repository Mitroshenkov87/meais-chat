use egui::{Key, Modifiers, Response, RichText, Ui};

use crate::i18n::{t, Language};
use crate::state::StudioTab;
use crate::theme::{ELEVATED, HONEY_HOVER, RADIUS_SMALL, SPACE_1, SPACE_2, TEXT_SECONDARY};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShortcutId {
    StudioChat,
    StudioBooks,
    StudioCanvas,
    StudioLoraStudio,
    StudioDubStudio,
    StudioViewer,
    Models,
    Settings,
    CommandPalette,
    Shortcuts,
    ToggleSidebar,
    ToggleSetupGuide,
    SendChat,
    CloseOverlay,
}

#[derive(Debug, Clone, Copy)]
pub struct Shortcut {
    pub id: ShortcutId,
    pub keys: &'static str,
    pub description: &'static str,
    pub key: Option<Key>,
    pub modifiers: Modifiers,
}

impl Shortcut {
    const fn new(
        id: ShortcutId,
        keys: &'static str,
        description: &'static str,
        key: Option<Key>,
        modifiers: Modifiers,
    ) -> Self {
        Self {
            id,
            keys,
            description,
            key,
            modifiers,
        }
    }
}

pub const SHORTCUTS: &[Shortcut] = &[
    Shortcut::new(
        ShortcutId::StudioChat,
        "Ctrl+1",
        "Open Chat",
        Some(Key::Num1),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::StudioBooks,
        "Ctrl+2",
        "Open Books",
        Some(Key::Num2),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::StudioCanvas,
        "Ctrl+3",
        "Open Canvas Studio",
        Some(Key::Num3),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::StudioLoraStudio,
        "Ctrl+4",
        "Open LoRA Studio",
        Some(Key::Num4),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::StudioDubStudio,
        "Ctrl+5",
        "Open Dub Studio",
        Some(Key::Num5),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::StudioViewer,
        "Ctrl+6",
        "Open Viewer",
        Some(Key::Num6),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::Models,
        "Ctrl+M",
        "Toggle Model Manager",
        Some(Key::M),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::Settings,
        "Ctrl+,",
        "Toggle Theme & Settings",
        Some(Key::Comma),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::CommandPalette,
        "Ctrl+K",
        "Open quick command palette",
        Some(Key::K),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::Shortcuts,
        "F1 or ?",
        "Show keyboard shortcuts",
        Some(Key::F1),
        Modifiers::NONE,
    ),
    Shortcut::new(
        ShortcutId::ToggleSidebar,
        "Ctrl+B",
        "Toggle navigation sidebar",
        Some(Key::B),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::ToggleSetupGuide,
        "Ctrl+J",
        "Toggle Setup guide",
        Some(Key::J),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::SendChat,
        "Ctrl+Enter",
        "Send chat prompt",
        Some(Key::Enter),
        Modifiers::CTRL,
    ),
    Shortcut::new(
        ShortcutId::CloseOverlay,
        "Esc",
        "Close overlay",
        Some(Key::Escape),
        Modifiers::NONE,
    ),
];

pub fn shortcut(id: ShortcutId) -> &'static Shortcut {
    SHORTCUTS
        .iter()
        .find(|shortcut| shortcut.id == id)
        .expect("shortcut table contains every shortcut ID")
}

pub fn studio_shortcut(tab: StudioTab) -> ShortcutId {
    match tab {
        StudioTab::Chat => ShortcutId::StudioChat,
        StudioTab::Books => ShortcutId::StudioBooks,
        StudioTab::CanvasStudio => ShortcutId::StudioCanvas,
        StudioTab::LoraStudio => ShortcutId::StudioLoraStudio,
        StudioTab::DubStudio => ShortcutId::StudioDubStudio,
        StudioTab::Viewer => ShortcutId::StudioViewer,
    }
}

pub fn key_cap(ui: &mut Ui, keys: &str) {
    egui::Frame::new()
        .fill(ELEVATED)
        .stroke(egui::Stroke::new(1.0, crate::theme::BORDER))
        .corner_radius(RADIUS_SMALL)
        .inner_margin(egui::Margin::symmetric(SPACE_2 as i8, SPACE_1 as i8))
        .show(ui, |ui| {
            ui.label(
                RichText::new(keys)
                    .monospace()
                    .small()
                    .strong()
                    .color(HONEY_HOVER),
            );
        });
}

pub fn shortcut_tooltip(response: Response, label: &str, id: ShortcutId) -> Response {
    response.on_hover_ui(|ui| {
        ui.horizontal(|ui| {
            ui.label(label);
            key_cap(ui, shortcut(id).keys);
        });
    })
}

pub fn show_overlay(ctx: &egui::Context, state: &mut crate::state::AppState, opacity: f32) {
    let mut frame = crate::theme::nested_panel_frame();
    frame.fill = frame.fill.gamma_multiply(opacity);
    let response = egui::Modal::new(egui::Id::unique(egui::IdSalt::new("keyboard-shortcuts")))
        .frame(frame)
        .backdrop_color(egui::Color32::from_black_alpha((140.0 * opacity) as u8))
        .show(ctx, |ui| {
            ui.set_opacity(opacity);
            ui.set_min_width(ctx.content_rect().width().min(480.0));
            ui.horizontal(|ui| {
                ui.label(RichText::new(t(state.settings.language, "Keyboard shortcuts")).heading());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button(t(state.settings.language, "Close"))
                        .clicked()
                    {
                        state.close_overlay();
                    }
                    key_cap(ui, "Esc");
                });
            });
            ui.add_space(SPACE_2);
            egui::ScrollArea::vertical()
                .max_height(ctx.content_rect().height() - 160.0)
                .auto_shrink([false, true])
                .show(ui, |ui| shortcut_list(ui, state.settings.language));
        });
    if response.should_close() {
        state.close_overlay();
    }
}

pub fn shortcut_list(ui: &mut Ui, language: Language) {
    for entry in SHORTCUTS {
        ui.horizontal(|ui| {
            key_cap(ui, entry.keys);
            ui.label(t(language, entry.description));
        });
        ui.add_space(SPACE_1);
    }
    ui.label(
        RichText::new(t(
            language,
            "? opens this guide only when no text field is active.",
        ))
        .small()
        .color(TEXT_SECONDARY),
    );
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn shortcut_ids_and_display_keys_are_unique() {
        let ids = SHORTCUTS
            .iter()
            .map(|entry| entry.id)
            .collect::<BTreeSet<_>>();
        let keys = SHORTCUTS
            .iter()
            .map(|entry| entry.keys)
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), SHORTCUTS.len());
        assert_eq!(keys.len(), SHORTCUTS.len());
        assert_eq!(shortcut(ShortcutId::CommandPalette).key, Some(Key::K));
        assert_eq!(studio_shortcut(StudioTab::Viewer), ShortcutId::StudioViewer);
    }
}
