use egui::{ComboBox, RichText, ScrollArea, TextEdit};
use meais_chat_engine::{
    ChatRole, ChatStore, CrossTabCommand, ReasoningEffort, SamplingPreset, SidecarStatus,
};

use crate::i18n::{message, t, Language};
use crate::icons::{
    icon_button, icon_text_button, primary_icon_text_button,
    primary_icon_text_button_with_shortcut, OrbIcon,
};
use crate::shortcuts::ShortcutId;
use crate::state::{ChatControl, ChatViewState};
use crate::theme::{
    nested_panel_frame, pill, section_header, status_dot, TypeRole, BORDER, CANVAS, ELEVATED,
    ERROR, HONEY, PANEL, RADIUS, SPACE_2, SPACE_3, SPACE_6, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui::{empty_state, EmptyState};

fn model_status_key(status: SidecarStatus) -> &'static str {
    match status {
        SidecarStatus::Ready => "Model ready",
        SidecarStatus::Starting => "Loading model...",
        SidecarStatus::Stopped | SidecarStatus::Failed => "Model not loaded",
    }
}

pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ChatViewState,
    store: &ChatStore,
    reduced_motion: bool,
    expert_mode: bool,
) -> Vec<CrossTabCommand> {
    let tr = |text| t(language, text);
    let mut action = None;
    let mut commands = Vec::new();
    egui::Panel::left("chat-conversations")
        .resizable(true)
        .default_size(232.0)
        .min_size(190.0)
        .max_size(320.0)
        .frame(nested_panel_frame())
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                section_header(ui, tr("Conversations"), None);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icon_button(ui, OrbIcon::Delete, tr("Delete"), false)
                        .on_hover_text(tr("Delete the selected local conversation"))
                        .clicked()
                    {
                        action = Some(Action::Delete);
                    }
                });
            });
            crate::views::text_edit_row(ui, &mut state.new_title, tr("New conversation"), |ui| {
                if icon_button(ui, OrbIcon::Add, tr("Create conversation"), false).clicked() {
                    action = Some(Action::Create);
                }
            });
            ui.separator();
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if state.sessions.is_empty()
                        && empty_state(
                            ui,
                            EmptyState::new(
                                OrbIcon::Chat,
                                tr("No conversations yet"),
                                tr("Start a private local conversation with a new chat."),
                            )
                            .action(tr("New chat")),
                        )
                    {
                        action = Some(Action::Create);
                    }
                    for session in &state.sessions {
                        let selected = state.selected_session.as_deref() == Some(&session.id);
                        let title = if session.title.trim().is_empty() {
                            tr("Untitled")
                        } else {
                            &session.title
                        };
                        if ui.selectable_label(selected, title).clicked() {
                            action = Some(Action::Select(session.id.clone()));
                        }
                        ui.label(
                            RichText::new(session.updated_at.format("%Y-%m-%d %H:%M").to_string())
                                .small()
                                .color(TEXT_SECONDARY),
                        );
                        ui.add_space(SPACE_2);
                    }
                });
        });

    egui::CentralPanel::default()
        .frame(nested_panel_frame().fill(CANVAS))
        .show(ui, |ui| {
            if expert_mode {
                egui::Panel::bottom("chat-handoff-dock")
                    .resizable(false)
                    .frame(nested_panel_frame())
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(tr("Handoff")).small().color(TEXT_SECONDARY),
                            );
                            if icon_text_button(ui, OrbIcon::Books, tr("Send to Books")).clicked() {
                                if let Some(text) = handoff_text(state, &state.active_messages()) {
                                    commands.push(CrossTabCommand::SendToPlotweaverOutline { text });
                                }
                            }
                            if icon_text_button(ui, OrbIcon::Images, tr("Send to Canvas")).clicked() {
                                if let Some(prompt) = handoff_text(state, &state.active_messages()) {
                                    commands.push(CrossTabCommand::SendToCanvasPrompt {
                                        prompt,
                                        reference_asset: None,
                                    });
                                }
                            }
                            if icon_text_button(ui, OrbIcon::Dubbing, tr("Send to Dub Studio")).clicked() {
                                if let Some(text) = handoff_text(state, &state.active_messages()) {
                                    commands.push(CrossTabCommand::SendToDubbingTranslate {
                                        text,
                                        source_language: None,
                                        target_language: "ru".into(),
                                    });
                                }
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            if icon_text_button(ui, OrbIcon::Viewer, tr("Open in Viewer")).clicked()
                                && !state.viewer_asset_path.trim().is_empty()
                            {
                                commands.push(CrossTabCommand::OpenInViewer {
                                    asset_path: state.viewer_asset_path.trim().into(),
                                });
                            }
                            ui.add(
                                TextEdit::singleline(&mut state.viewer_asset_path)
                                    .hint_text(tr("Image path for Viewer"))
                                    .desired_width(ui.available_width()),
                            );
                        });
                    });
            }

            egui::Panel::bottom("chat-composer-dock")
                .resizable(false)
                .frame(nested_panel_frame())
                .show(ui, |ui| {
                    ui.add(
                        TextEdit::multiline(&mut state.composer)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text(tr("Write a prompt for the local model…")),
                    );
                    ui.add_space(SPACE_2);
                    ui.horizontal(|ui| {
                        if state.sidecar_status != SidecarStatus::Ready {
                            ui.label(
                                RichText::new(tr(
                                    "The model will load automatically when you send a message.",
                                ))
                                .small()
                                .color(TEXT_SECONDARY),
                            );
                        }
                        if state.thinking_capable() {
                            ui.label(RichText::new(tr("Reasoning")).small().color(TEXT_SECONDARY));
                            ComboBox::from_id_salt("chat-reasoning-effort")
                                .selected_text(message(
                                    language,
                                    &format!("{:?}", state.reasoning_effort),
                                ))
                                .show_ui(ui, |ui| {
                                    for effort in [
                                        ReasoningEffort::Off,
                                        ReasoningEffort::Low,
                                        ReasoningEffort::High,
                                    ] {
                                        ui.selectable_value(
                                            &mut state.reasoning_effort,
                                            effort,
                                            message(language, &format!("{effort:?}")),
                                        );
                                    }
                                });
                        }
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                if state.generating {
                                    if icon_text_button(ui, OrbIcon::Stop, tr("Cancel")).clicked()
                                    {
                                        action = Some(Action::Cancel);
                                    }
                                } else {
                                    let can_send = !state.composer.trim().is_empty();
                                    if ui
                                        .add_enabled_ui(can_send, |ui| {
                                            primary_icon_text_button_with_shortcut(
                                                ui,
                                                OrbIcon::Send,
                                                tr("Send"),
                                                ShortcutId::SendChat,
                                            )
                                        })
                                        .inner
                                        .clicked()
                                    {
                                        action = Some(Action::Send);
                                    }
                                }
                            },
                        );
                    });
                });

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Model"))
                        .size(15.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                let status_color = match state.sidecar_status {
                    SidecarStatus::Ready => SUCCESS,
                    SidecarStatus::Failed => ERROR,
                    SidecarStatus::Starting => HONEY,
                    SidecarStatus::Stopped => TEXT_SECONDARY,
                };
                status_dot(ui, status_color, tr(model_status_key(state.sidecar_status)));
                if let Some(rate) = state.tokens_per_second {
                    pill(ui, format!("{rate:.1} tok/s"));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    match state.sidecar_status {
                        SidecarStatus::Stopped | SidecarStatus::Failed => {
                            if primary_icon_text_button(ui, OrbIcon::Play, tr("Load model")).clicked()
                            {
                                state.pending_control = Some(ChatControl::StartSidecar);
                            }
                        }
                        SidecarStatus::Starting => {
                            ui.add(egui::Spinner::new());
                        }
                        SidecarStatus::Ready => {
                            if icon_text_button(ui, OrbIcon::Stop, tr("Unload model")).clicked() {
                                state.pending_control = Some(ChatControl::StopSidecar);
                            }
                        }
                    }
                });
            });
            if state.sidecar_error.is_some() {
                let error_label = ui.colored_label(ERROR, tr("Model load failed"));
                if let Some(error) = &state.sidecar_error {
                    let response = if expert_mode {
                        ui.label(RichText::new(message(language, error)).small().color(TEXT_SECONDARY))
                    } else {
                        error_label
                    };
                    response.on_hover_text(message(language, error));
                }
            }

            if expert_mode {
                ui.horizontal_wrapped(|ui| {
                    ui.label(tr("Branch"));
                    let branches = state.branch_options();
                    let active = state
                        .session
                        .as_ref()
                        .and_then(|session| session.metadata.active_leaf_id.clone());
                    ComboBox::from_id_salt("chat-branch")
                        .selected_text(
                            active
                                .as_deref()
                                .and_then(|active| branches.iter().find(|(id, _)| id == active))
                                .map(|(_, label)| label.as_str())
                                .unwrap_or_else(|| tr("Root")),
                        )
                        .show_ui(ui, |ui| {
                            for (id, label) in branches {
                                if ui
                                    .selectable_label(active.as_deref() == Some(&id), label)
                                    .clicked()
                                {
                                    action = Some(Action::SwitchBranch(id));
                                }
                            }
                        });
                    if icon_text_button(ui, OrbIcon::Rename, tr("Rename")).clicked() {
                        action = Some(Action::Rename);
                    }
                    ui.label(tr("Sampling"));
                    ComboBox::from_id_salt("sampling-preset")
                        .selected_text(message(language, &format!("{:?}", state.sampling_preset)))
                        .show_ui(ui, |ui| {
                            for preset in [
                                SamplingPreset::Balanced,
                                SamplingPreset::Creative,
                                SamplingPreset::Precise,
                                SamplingPreset::Translation,
                                SamplingPreset::Drafting,
                                SamplingPreset::Custom,
                            ] {
                                ui.selectable_value(
                                    &mut state.sampling_preset,
                                    preset,
                                    message(language, &format!("{preset:?}")),
                                );
                            }
                        });
                });
                ui.add(
                    TextEdit::singleline(&mut state.rename_title)
                        .hint_text(tr("Conversation title"))
                        .desired_width(280.0),
                );
                ui.label(
                    RichText::new(format!(
                        "{}:{}",
                        state.sidecar_config.host, state.sidecar_config.port
                    ))
                    .monospace()
                    .small()
                    .color(TEXT_SECONDARY),
                );
                if let Some(prompt) = state.context_budget_summary() {
                    let fraction = prompt.estimated_total_tokens as f32
                        / state.sidecar_config.ctx_size.max(1) as f32;
                    ui.add(
                        egui::ProgressBar::new(fraction.clamp(0.0, 1.0))
                            .desired_width(f32::INFINITY)
                            .text(format!(
                                "{}: {} / {} · {}: {}",
                                tr("Context"),
                                prompt.estimated_total_tokens,
                                state.sidecar_config.ctx_size,
                                tr("omitted"),
                                prompt.truncated_messages
                            )),
                    );
                }
            }
            ui.separator();

            let messages = state.active_messages();
            let mut copied = false;
            ScrollArea::vertical()
                .id_salt("chat-messages")
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .animated(!reduced_motion)
                .show(ui, |ui| {
                    ui.add_space(SPACE_2);
                    for message in &messages {
                        copied |= message_card(
                            ui,
                            language,
                            message.role,
                            &message.content,
                            message.token_count,
                            true,
                            None,
                        );
                    }
                    if state.is_thinking() {
                        thinking_bubble(ui, language, reduced_motion);
                    } else if state.generating && !state.streaming_text.is_empty() {
                        let caret = if caret_visible(ui.input(|input| input.time), reduced_motion) {
                            " ▌"
                        } else {
                            ""
                        };
                        message_card(
                            ui,
                            language,
                            ChatRole::Assistant,
                            &state.streaming_text,
                            None,
                            false,
                            Some(caret).filter(|caret| !caret.is_empty()),
                        );
                        if !reduced_motion {
                            ui.ctx()
                                .request_repaint_after(std::time::Duration::from_millis(80));
                        }
                    }
                    if state.generating {
                        ui.scroll_to_rect(ui.max_rect(), Some(egui::Align::BOTTOM));
                    }
                    if messages.is_empty() && !state.generating {
                        ui.add_space(SPACE_6 * 3.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                TypeRole::PageTitle
                                    .rich_text(tr("Begin a private, local conversation"))
                                    .color(TEXT_SECONDARY),
                            );
                            if state.sidecar_status == SidecarStatus::Stopped {
                                ui.label(
                                    RichText::new(tr("The model will load automatically when you send a message."))
                                        .small()
                                        .color(TEXT_SECONDARY),
                                );
                            }
                        });
                    }
                });

            if copied {
                state.notice = Some("Message copied to clipboard".into());
            }
            crate::views::notice(ui, language, &state.notice);
        });

    if ui.input(|input| input.key_pressed(egui::Key::Enter) && input.modifiers.ctrl) {
        action = Some(Action::Send);
    }

    match action {
        Some(Action::Select(id)) => state.select(store, &id),
        Some(Action::Create) => state.create(store),
        Some(Action::Rename) => state.rename(store),
        Some(Action::Delete) => state.delete(store),
        Some(Action::SwitchBranch(id)) => state.switch_branch(store, &id),
        Some(Action::Send) => state.begin_send(store),
        Some(Action::Cancel) => state.cancel(),
        None => {}
    }
    commands
}

fn handoff_text(
    state: &ChatViewState,
    messages: &[&meais_chat_engine::StoredMessage],
) -> Option<String> {
    if !state.composer.trim().is_empty() {
        return Some(state.composer.trim().to_owned());
    }
    messages
        .iter()
        .rev()
        .find(|message| message.role == ChatRole::Assistant)
        .map(|message| message.content.clone())
}

fn message_card(
    ui: &mut egui::Ui,
    language: Language,
    role: ChatRole,
    content: &str,
    tokens: Option<u32>,
    allow_copy: bool,
    trailing_text: Option<&str>,
) -> bool {
    let name = match role {
        ChatRole::User => t(language, "You"),
        ChatRole::Assistant => "MEAIS",
        ChatRole::System => t(language, "System"),
        ChatRole::Tool => t(language, "Tool"),
    };
    let user = role == ChatRole::User;
    let alignment = if user {
        egui::Align::RIGHT
    } else {
        egui::Align::LEFT
    };
    let mut copied = false;
    ui.with_layout(egui::Layout::top_down(alignment), |ui| {
        ui.set_max_width(ui.available_width() * 0.86);
        let bubble = egui::Frame::new()
            .fill(if user { ELEVATED } else { PANEL })
            .stroke(egui::Stroke::new(1.0, BORDER))
            .corner_radius(RADIUS)
            .inner_margin(SPACE_3)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    pill(ui, name);
                    if let Some(tokens) = tokens {
                        ui.label(
                            RichText::new(format!("{tokens} {}", t(language, "tokens")))
                                .small()
                                .color(TEXT_SECONDARY),
                        );
                    }
                });
                render_content(ui, content, trailing_text);
            });
        if allow_copy && bubble.response.hovered() {
            let button_rect = egui::Rect::from_min_size(
                bubble.response.rect.right_top() - egui::vec2(58.0, 6.0),
                egui::vec2(52.0, 24.0),
            );
            if ui
                .put(button_rect, egui::Button::new(t(language, "Copy")).small())
                .clicked()
            {
                ui.ctx().copy_text(content.to_owned());
                copied = true;
            }
        }
    });
    ui.add_space(SPACE_2);
    copied
}

fn thinking_bubble(ui: &mut egui::Ui, language: Language, reduced_motion: bool) {
    let content = format!(
        "{}{}",
        t(language, "Thinking"),
        thinking_dots(ui.input(|input| input.time), reduced_motion)
    );
    message_card(
        ui,
        language,
        ChatRole::Assistant,
        &content,
        None,
        false,
        None,
    );
    if !reduced_motion {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(120));
    }
}

fn caret_visible(time_seconds: f64, reduced_motion: bool) -> bool {
    reduced_motion || (time_seconds * 1.8).rem_euclid(1.0) < 0.6
}

fn thinking_dots(time_seconds: f64, reduced_motion: bool) -> &'static str {
    if reduced_motion {
        return "…";
    }
    match (time_seconds * 3.0).rem_euclid(4.0) as usize {
        0 => "",
        1 => ".",
        2 => "..",
        _ => "…",
    }
}

fn render_content(ui: &mut egui::Ui, content: &str, trailing_text: Option<&str>) {
    let mut rest = content;
    while let Some(start) = rest.find("```") {
        let (text, tail) = rest.split_at(start);
        if !text.trim().is_empty() {
            ui.label(RichText::new(text.trim()).color(TEXT_PRIMARY));
        }
        let after = &tail[3..];
        if let Some(end) = after.find("```") {
            let block = &after[..end];
            let code = block
                .split_once('\n')
                .map(|(_, code)| code)
                .unwrap_or(block);
            egui::Frame::new()
                .fill(CANVAS)
                .inner_margin(SPACE_3)
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(code).monospace().color(TEXT_PRIMARY))
                            .wrap(),
                    );
                });
            rest = &after[end + 3..];
        } else {
            text_with_trailing(
                ui,
                RichText::new(after).monospace().color(TEXT_PRIMARY),
                trailing_text,
            );
            return;
        }
    }
    if !rest.trim().is_empty() {
        text_with_trailing(
            ui,
            RichText::new(rest.trim()).color(TEXT_PRIMARY),
            trailing_text,
        );
    } else if let Some(trailing_text) = trailing_text {
        ui.label(RichText::new(trailing_text).color(TEXT_PRIMARY));
    }
}

fn text_with_trailing(ui: &mut egui::Ui, text: RichText, trailing_text: Option<&str>) {
    if let Some(trailing_text) = trailing_text {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.label(text);
            ui.label(RichText::new(trailing_text).color(TEXT_PRIMARY));
        });
    } else {
        ui.label(text);
    }
}

enum Action {
    Select(String),
    Create,
    Rename,
    Delete,
    SwitchBranch(String),
    Send,
    Cancel,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduced_motion_keeps_caret_and_thinking_indicator_static() {
        assert!(caret_visible(0.0, true));
        assert!(caret_visible(0.75, true));
        assert_eq!(thinking_dots(0.0, true), thinking_dots(10.0, true));
        assert_ne!(thinking_dots(0.0, false), thinking_dots(0.4, false));
        assert_ne!(caret_visible(0.1, false), caret_visible(0.55, false));
    }
}
