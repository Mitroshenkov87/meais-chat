use egui::{Align, Key, Modifiers, RichText, TextEdit};

use crate::commands::{available_commands, filter_commands};
use crate::i18n::t;
use crate::shortcuts::{key_cap, shortcut};
use crate::state::AppState;
use crate::theme::{nested_panel_frame, TEXT_SECONDARY};

pub fn show(ctx: &egui::Context, state: &mut AppState, opacity: f32) {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    let commands = available_commands(state);
    let query = state.settings.command_query.clone();
    let matches = filter_commands(&commands, &query);
    if !matches.is_empty() {
        state.settings.command_selection = state.settings.command_selection.min(matches.len() - 1);
    } else {
        state.settings.command_selection = 0;
    }
    if ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::ArrowDown)) {
        state.move_command_selection(1, matches.len());
    }
    if ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::ArrowUp)) {
        state.move_command_selection(-1, matches.len());
    }
    let mut selected_action = ctx
        .input_mut(|input| input.consume_key(Modifiers::NONE, Key::Enter))
        .then(|| {
            matches
                .get(state.settings.command_selection)
                .map(|command| command.action)
        })
        .flatten();
    let mut close = false;
    let mut frame = nested_panel_frame();
    frame.fill = frame.fill.gamma_multiply(opacity);
    let width = ctx.content_rect().width().clamp(320.0, 620.0);
    let response = egui::Modal::new(egui::Id::unique(egui::IdSalt::new("quick-command-palette")))
        .frame(frame)
        .backdrop_color(egui::Color32::from_black_alpha((140.0 * opacity) as u8))
        .show(ctx, |ui| {
            ui.set_opacity(opacity);
            ui.set_width(width);
            ui.horizontal(|ui| {
                ui.label(RichText::new(tr("Quick command")).heading());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button(tr("Close")).clicked() {
                        close = true;
                    }
                    key_cap(ui, "Esc");
                });
            });
            let search = ui.add(
                TextEdit::singleline(&mut state.settings.command_query)
                    .id_salt("quick-command-search")
                    .hint_text(tr("Search studios, settings, and actions…"))
                    .desired_width(f32::INFINITY),
            );
            search.request_focus();
            if search.changed() {
                state.settings.command_selection = 0;
            }
            ui.add_space(8.0);
            if matches.is_empty() {
                ui.label(RichText::new(tr("No matching commands")).color(TEXT_SECONDARY));
            }
            egui::ScrollArea::vertical()
                .max_height(380.0)
                .auto_shrink([false, true])
                .animated(!state.reduce_motion())
                .show(ui, |ui| {
                    let query = state.settings.command_query.clone();
                    let matches = filter_commands(&commands, &query);
                    for (index, command) in matches.into_iter().enumerate() {
                        let selected = index == state.settings.command_selection;
                        let response = ui
                            .selectable_label(
                                selected,
                                RichText::new(format!(
                                    "{}  ·  {}",
                                    tr(command.group),
                                    command.title
                                )),
                            )
                            .on_hover_text(command.keywords);
                        if response.hovered() {
                            state.settings.command_selection = index;
                        }
                        if selected {
                            response.scroll_to_me(Some(Align::Center));
                        }
                        if let Some(shortcut_id) = command.shortcut {
                            let rect = response.rect;
                            ui.painter().text(
                                rect.right_center() - egui::vec2(8.0, 0.0),
                                egui::Align2::RIGHT_CENTER,
                                shortcut(shortcut_id).keys,
                                egui::FontId::monospace(11.0),
                                TEXT_SECONDARY,
                            );
                        }
                        if response.clicked() {
                            selected_action = Some(command.action);
                        }
                    }
                });
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                key_cap(ui, "↑↓");
                ui.label(RichText::new(tr("Select")).small().color(TEXT_SECONDARY));
                key_cap(ui, "Enter");
                ui.label(RichText::new(tr("Run")).small().color(TEXT_SECONDARY));
                key_cap(ui, "Esc");
                ui.label(RichText::new(tr("Close")).small().color(TEXT_SECONDARY));
            });
        });
    if response.should_close() || close {
        state.close_overlay();
    }
    if let Some(action) = selected_action {
        state.run_action(action);
    }
}
