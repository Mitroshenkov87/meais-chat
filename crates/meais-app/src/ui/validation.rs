use egui::{Response, RichText, Sense, Ui, Vec2, WidgetInfo};

use crate::i18n::{message, t, Language};
use crate::icons::{paint_icon_tinted, OrbIcon};
use crate::theme::{ERROR, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING};

pub use meais_images::forge::{ValidationRow, ValidationStatus};

pub fn validation_checklist(ui: &mut Ui, language: Language, rows: &[ValidationRow]) {
    ui.vertical(|ui| {
        for row in rows {
            ui.horizontal_top(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
                let (icon, color, status) = match row.status {
                    ValidationStatus::Pending => (OrbIcon::Info, TEXT_SECONDARY, "Pending"),
                    ValidationStatus::Pass => (OrbIcon::Check, SUCCESS, "Pass"),
                    ValidationStatus::Warn => (OrbIcon::Error, WARNING, "Warning"),
                    ValidationStatus::Fail => (OrbIcon::Error, ERROR, "Fail"),
                };
                paint_icon_tinted(ui.painter(), rect, icon, color, color);
                ui.vertical(|ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(message(language, &row.label))
                                .color(TEXT_PRIMARY)
                                .strong(),
                        );
                        ui.label(RichText::new(t(language, status)).small().color(color));
                    });
                    if let Some(reason) = &row.reason {
                        ui.label(
                            RichText::new(message(language, reason))
                                .small()
                                .color(TEXT_SECONDARY),
                        );
                    }
                    if let Some(hint) = &row.fix_hint {
                        ui.label(
                            RichText::new(format!(
                                "{}: {}",
                                t(language, "Fix"),
                                message(language, hint)
                            ))
                            .small()
                            .color(TEXT_SECONDARY),
                        );
                    }
                });
            });
            ui.add_space(4.0);
        }
    });
}

pub fn action_with_disabled_reason(
    ui: &mut Ui,
    enabled: bool,
    label: &str,
    disabled_reason: Option<&str>,
    button: impl FnOnce(&mut Ui) -> Response,
) -> Response {
    if enabled {
        return button(ui);
    }
    let response = ui.add_enabled_ui(false, button).inner;
    if let Some(reason) = disabled_reason {
        let focus = ui.interact(
            response.rect,
            response.id.with("disabled-reason"),
            Sense::focusable_noninteractive(),
        );
        focus.widget_info(|| WidgetInfo::labeled(egui::accesskit::Role::Button, false, label));
        focus.clone().on_hover_text(reason);
        if focus.has_focus() {
            focus.show_tooltip_text(reason);
        }
        response.clone().on_disabled_hover_text(reason);
    }
    response
}
