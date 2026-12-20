use egui::{Align, Label, Layout, RichText, Ui, Vec2};

use crate::icons::{paint_icon, OrbIcon};
use crate::theme::{primary_button, TypeRole, SPACE_2, SPACE_3, TEXT_SECONDARY};

pub struct EmptyState<'a> {
    pub icon: OrbIcon,
    pub heading: &'a str,
    pub description: &'a str,
    pub action: Option<&'a str>,
}

impl<'a> EmptyState<'a> {
    pub fn new(icon: OrbIcon, heading: &'a str, description: &'a str) -> Self {
        Self {
            icon,
            heading,
            description,
            action: None,
        }
    }

    pub fn action(mut self, label: &'a str) -> Self {
        self.action = Some(label);
        self
    }
}

pub fn empty_state(ui: &mut Ui, state: EmptyState<'_>) -> bool {
    let mut clicked = false;
    let size = Vec2::new(ui.available_width(), ui.available_height().max(180.0));
    ui.allocate_ui_with_layout(size, Layout::top_down(Align::Center), |ui| {
        ui.add_space(SPACE_3);
        ui.vertical_centered(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(48.0), egui::Sense::hover());
            paint_icon(ui.painter(), rect, state.icon, true);
            ui.add_space(SPACE_2);
            ui.label(TypeRole::Section.text(state.heading));
            ui.set_max_width(420.0);
            ui.add(
                Label::new(
                    TypeRole::Body
                        .rich_text(state.description)
                        .color(TEXT_SECONDARY),
                )
                .wrap(),
            );
            if let Some(action) = state.action {
                ui.add_space(SPACE_2);
                clicked = primary_button(ui, RichText::new(action).strong()).clicked();
            }
        });
    });
    clicked
}
