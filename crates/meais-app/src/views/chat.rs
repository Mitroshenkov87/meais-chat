use egui::{CollapsingHeader, ComboBox, RichText, ScrollArea, TextEdit};
use meais_chat_engine::{
    ChatRequestMessage, ChatRole, ChatStore, ContextBudgeter, CrossTabCommand, SamplingParams,
    SamplingPreset, SidecarStatus, DEFAULT_MODEL_ID,
};

use crate::i18n::{message, t, Language};
use crate::icons::{
    icon_button, icon_text_button, primary_icon_text_button,
    primary_icon_text_button_with_shortcut, OrbIcon,
};
use crate::shortcuts::ShortcutId;
use crate::state::{ChatControl, ChatViewState};
use crate::theme::{
    nested_panel_frame, page_header, pill, section_header, status_dot, TypeRole, CANVAS, ERROR,
    HONEY, SPACE_2, SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui::{empty_state, EmptyState};

pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ChatViewState,
    store: &ChatStore,
    reduced_motion: bool,
) -> Vec<CrossTabCommand> {
    let tr = |text| t(language, text);
    let mut action = None;
    let mut commands = Vec::new();
    egui::Panel::left("chat-conversations")
        .resizable(true)
        .default_size(260.0)
        .min_size(200.0)
        .max_size(400.0)
        .frame(nested_panel_frame())
        .show(ui, |ui| {
            section_header(
                ui,
                tr("Conversations"),
                Some(tr("Local sessions and branches")),
            );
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
            ui.horizontal(|ui| {
                page_header(ui, "MEAIS Chat", Some(DEFAULT_MODEL_ID));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let status_color = match state.sidecar_status {
                        SidecarStatus::Ready => SUCCESS,
                        SidecarStatus::Failed => ERROR,
                        SidecarStatus::Starting => HONEY,
                        SidecarStatus::Stopped => TEXT_SECONDARY,
                    };
                    status_dot(
                        ui,
                        status_color,
                        &message(language, &format!("Sidecar {:?}", state.sidecar_status)),
                    );
                });
            });
            ui.horizontal_wrapped(|ui| {
                if primary_icon_text_button(ui, OrbIcon::Play, tr("Start local server")).clicked() {
                    state.pending_control = Some(ChatControl::StartSidecar);
                }
                if icon_text_button(ui, OrbIcon::Stop, tr("Stop")).clicked() {
                    state.pending_control = Some(ChatControl::StopSidecar);
                }
            });
            CollapsingHeader::new(tr("Details")).show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "{}:{}",
                        state.sidecar_config.host, state.sidecar_config.port
                    ))
                    .monospace()
                    .color(TEXT_SECONDARY),
                );
            });
            if let Some(error) = &state.sidecar_error {
                ui.colored_label(ERROR, message(language, error));
            }

            let messages = state.active_messages();
            let sampling = SamplingParams::for_preset(state.sampling_preset);
            let request_messages = messages
                .iter()
                .map(|message| ChatRequestMessage::new(message.role, message.content.clone()))
                .collect::<Vec<_>>();
            let system_prompt = state
                .session
                .as_ref()
                .and_then(|session| session.metadata.system_prompt.as_deref());
            if let Ok(prompt) = ContextBudgeter::new(state.sidecar_config.ctx_size).prepare(
                system_prompt,
                &request_messages,
                sampling.max_tokens,
            ) {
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
                if icon_text_button(ui, OrbIcon::Delete, tr("Delete"))
                    .on_hover_text(tr("Delete the selected local conversation"))
                    .clicked()
                {
                    action = Some(Action::Delete);
                }
            });
            ui.add(
                TextEdit::singleline(&mut state.rename_title)
                    .hint_text(tr("Conversation title"))
                    .desired_width(f32::INFINITY),
            );
            ui.separator();

            let available = (ui.available_height() - 224.0).max(160.0);
            let mut copied = false;
            ScrollArea::vertical()
                .id_salt("chat-messages")
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .animated(!reduced_motion)
                .max_height(available)
                .show(ui, |ui| {
                    for message in &messages {
                        copied |= message_card(
                            ui,
                            language,
                            message.role,
                            &message.content,
                            message.token_count,
                            true,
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
                        let content = format!("{}{caret}", state.streaming_text);
                        message_card(ui, language, ChatRole::Assistant, &content, None, false);
                        if !reduced_motion {
                            ui.ctx()
                                .request_repaint_after(std::time::Duration::from_millis(80));
                        }
                    }
                    if state.generating {
                        ui.scroll_to_rect(ui.max_rect(), Some(egui::Align::BOTTOM));
                    }
                    if messages.is_empty() && !state.generating {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                TypeRole::PageTitle
                                    .rich_text(tr("Begin a private, local conversation"))
                                    .color(TEXT_SECONDARY),
                            );
                        });
                    }
                });
            if copied {
                state.notice = Some("Message copied to clipboard".into());
            }

            ui.horizontal(|ui| {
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
                if state.generating {
                    if icon_text_button(ui, OrbIcon::Stop, tr("Cancel")).clicked() {
                        action = Some(Action::Cancel);
                    }
                } else if primary_icon_text_button_with_shortcut(
                    ui,
                    OrbIcon::Send,
                    tr("Send"),
                    ShortcutId::SendChat,
                )
                .clicked()
                {
                    action = Some(Action::Send);
                }
            });
            ui.add(
                TextEdit::multiline(&mut state.composer)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text(tr("Write a prompt for the local model…")),
            );
            if ui.input(|input| input.key_pressed(egui::Key::Enter) && input.modifiers.ctrl) {
                action = Some(Action::Send);
            }

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Handoff")).small().color(TEXT_SECONDARY));
                if icon_text_button(ui, OrbIcon::Books, tr("Send to Books")).clicked() {
                    if let Some(text) = handoff_text(state, &messages) {
                        commands.push(CrossTabCommand::SendToPlotweaverOutline { text });
                    }
                }
                if icon_text_button(ui, OrbIcon::Images, tr("Send to Canvas")).clicked() {
                    if let Some(prompt) = handoff_text(state, &messages) {
                        commands.push(CrossTabCommand::SendToCanvasPrompt {
                            prompt,
                            reference_asset: None,
                        });
                    }
                }
                if icon_text_button(ui, OrbIcon::Dubbing, tr("Send to Dubbing")).clicked() {
                    if let Some(text) = handoff_text(state, &messages) {
                        commands.push(CrossTabCommand::SendToDubbingTranslate {
                            text,
                            source_language: None,
                            target_language: "ru".into(),
                        });
                    }
                }
            });
            ui.horizontal(|ui| {
                if icon_text_button(ui, OrbIcon::Viewer, tr("Open in Viewer")).clicked()
                    && !state.viewer_asset_path.trim().is_empty()
                {
                    commands.push(CrossTabCommand::OpenInViewer {
                        asset_path: state.viewer_asset_path.trim().into(),
                    });
                }
                ui.add(
                    TextEdit::singleline(&mut state.viewer_asset_path)
                        .hint_text(tr("Image path for ViewCraft"))
                        .desired_width(ui.available_width()),
                );
            });
            crate::views::notice(ui, language, &state.notice);
        });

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
    messages: &[meais_chat_engine::StoredMessage],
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
            .fill(if user {
                crate::theme::ELEVATED
            } else {
                crate::theme::PANEL
            })
            .stroke(egui::Stroke::new(1.0, crate::theme::BORDER))
            .corner_radius(crate::theme::RADIUS)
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
                render_content(ui, content);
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
    message_card(ui, language, ChatRole::Assistant, &content, None, false);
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

fn render_content(ui: &mut egui::Ui, content: &str) {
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
                        TextEdit::multiline(&mut code.to_owned())
                            .font(egui::TextStyle::Monospace)
                            .desired_width(f32::INFINITY)
                            .interactive(false),
                    );
                });
            rest = &after[end + 3..];
        } else {
            ui.label(RichText::new(after).monospace().color(TEXT_PRIMARY));
            return;
        }
    }
    if !rest.trim().is_empty() {
        ui.label(RichText::new(rest.trim()).color(TEXT_PRIMARY));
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
