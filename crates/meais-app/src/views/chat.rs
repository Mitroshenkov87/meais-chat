use egui::{ComboBox, RichText, ScrollArea, TextEdit};
use meais_chat_engine::{
    ChatRequestMessage, ChatRole, ChatStore, ContextBudgeter, CrossTabCommand, SamplingParams,
    SamplingPreset, SidecarStatus, DEFAULT_MODEL_ID,
};

use crate::icons::{icon_button, icon_text_button, primary_icon_text_button, OrbIcon};
use crate::state::{ChatControl, ChatViewState};
use crate::theme::{
    nested_panel_frame, pill, section_header, show_card, status_dot, CANVAS, ERROR, HONEY,
    SPACE_2, SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
};

pub fn show(ui: &mut egui::Ui, state: &mut ChatViewState, store: &ChatStore) -> Vec<CrossTabCommand> {
    let mut action = None;
    let mut commands = Vec::new();
    egui::SidePanel::left("chat-conversations")
        .resizable(true)
        .default_width(260.0)
        .min_width(200.0)
        .max_width(400.0)
        .frame(nested_panel_frame())
        .show_inside(ui, |ui| {
            section_header(ui, "Conversations", Some("Local sessions and branches"));
            crate::views::text_edit_row(ui, &mut state.new_title, "New conversation", |ui| {
                if icon_button(ui, OrbIcon::Add, "Create conversation", false).clicked() {
                    action = Some(Action::Create);
                }
            });
            ui.separator();
            ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                for session in &state.sessions {
                    let selected = state.selected_session.as_deref() == Some(&session.id);
                    let title = if session.title.trim().is_empty() { "Untitled" } else { &session.title };
                    if ui.selectable_label(selected, title).clicked() {
                        action = Some(Action::Select(session.id.clone()));
                    }
                    ui.label(RichText::new(session.updated_at.format("%Y-%m-%d %H:%M").to_string()).small().color(TEXT_SECONDARY));
                    ui.add_space(SPACE_2);
                }
            });
        });

    egui::CentralPanel::default().frame(nested_panel_frame().fill(CANVAS)).show_inside(ui, |ui| {
        ui.horizontal(|ui| {
            section_header(ui, "Atomic Chat", Some(DEFAULT_MODEL_ID));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let status_color = match state.sidecar_status {
                    SidecarStatus::Ready => SUCCESS,
                    SidecarStatus::Failed => ERROR,
                    SidecarStatus::Starting => HONEY,
                    SidecarStatus::Stopped => TEXT_SECONDARY,
                };
                status_dot(ui, status_color, &format!("Sidecar {:?}", state.sidecar_status));
            });
        });
        ui.horizontal_wrapped(|ui| {
            if primary_icon_text_button(ui, OrbIcon::Play, "Start local server").clicked() {
                state.pending_control = Some(ChatControl::StartSidecar);
            }
            if icon_text_button(ui, OrbIcon::Stop, "Stop").clicked() {
                state.pending_control = Some(ChatControl::StopSidecar);
            }
            ui.label(RichText::new(format!("{}:{}", state.sidecar_config.host, state.sidecar_config.port)).monospace().color(TEXT_SECONDARY));
        });
        if let Some(error) = &state.sidecar_error {
            ui.colored_label(ERROR, error);
        }

        let messages = state.active_messages();
        let sampling = SamplingParams::for_preset(state.sampling_preset);
        let request_messages = messages
            .iter()
            .map(|message| ChatRequestMessage::new(message.role, message.content.clone()))
            .collect::<Vec<_>>();
        let system_prompt = state.session.as_ref().and_then(|session| session.metadata.system_prompt.as_deref());
        if let Ok(prompt) = ContextBudgeter::new(state.sidecar_config.ctx_size).prepare(system_prompt, &request_messages, sampling.max_tokens) {
            let fraction = prompt.estimated_total_tokens as f32 / state.sidecar_config.ctx_size.max(1) as f32;
            ui.add(egui::ProgressBar::new(fraction.clamp(0.0, 1.0)).desired_width(f32::INFINITY).text(format!(
                "Context: {} / {} tokens · {} omitted",
                prompt.estimated_total_tokens, state.sidecar_config.ctx_size, prompt.truncated_messages
            )));
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Branch");
            let branches = state.branch_options();
            let active = state.session.as_ref().and_then(|session| session.metadata.active_leaf_id.clone());
            ComboBox::from_id_salt("chat-branch")
                .selected_text(active.as_deref().and_then(|active| branches.iter().find(|(id, _)| id == active)).map(|(_, label)| label.as_str()).unwrap_or("Root"))
                .show_ui(ui, |ui| {
                    for (id, label) in branches {
                        if ui.selectable_label(active.as_deref() == Some(&id), label).clicked() {
                            action = Some(Action::SwitchBranch(id));
                        }
                    }
                });
            if icon_text_button(ui, OrbIcon::Rename, "Rename").clicked() {
                action = Some(Action::Rename);
            }
            if icon_text_button(ui, OrbIcon::Delete, "Delete").on_hover_text("Delete the selected local conversation").clicked() {
                action = Some(Action::Delete);
            }
        });
        ui.add(TextEdit::singleline(&mut state.rename_title).hint_text("Conversation title").desired_width(f32::INFINITY));
        ui.separator();

        let available = (ui.available_height() - 224.0).max(160.0);
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .max_height(available)
            .show(ui, |ui| {
                for message in &messages {
                    message_card(ui, message.role, &message.content, message.token_count);
                }
                if state.generating {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new("Local model is generating…").color(HONEY));
                    });
                }
                if messages.is_empty() {
                    ui.centered_and_justified(|ui| {
                        ui.label(RichText::new("Begin a private, local conversation").size(20.0).color(TEXT_SECONDARY));
                    });
                }
            });

        ui.horizontal(|ui| {
            ui.label("Sampling");
            ComboBox::from_id_salt("sampling-preset")
                .selected_text(format!("{:?}", state.sampling_preset))
                .show_ui(ui, |ui| {
                    for preset in [SamplingPreset::Balanced, SamplingPreset::Creative, SamplingPreset::Precise, SamplingPreset::Translation, SamplingPreset::Drafting, SamplingPreset::Custom] {
                        ui.selectable_value(&mut state.sampling_preset, preset, format!("{preset:?}"));
                    }
                });
            if state.generating {
                if icon_text_button(ui, OrbIcon::Stop, "Cancel").clicked() {
                    action = Some(Action::Cancel);
                }
            } else if primary_icon_text_button(ui, OrbIcon::Send, "Send  Ctrl+Enter").clicked() {
                action = Some(Action::Send);
            }
        });
        ui.add(TextEdit::multiline(&mut state.composer).desired_rows(3).desired_width(f32::INFINITY).hint_text("Write a prompt for the local model…"));
        if ui.input(|input| input.key_pressed(egui::Key::Enter) && input.modifiers.ctrl) {
            action = Some(Action::Send);
        }

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Handoff").small().color(TEXT_SECONDARY));
            if icon_text_button(ui, OrbIcon::Books, "Send to Books").clicked() {
                if let Some(text) = handoff_text(state, &messages) {
                    commands.push(CrossTabCommand::SendToPlotweaverOutline { text });
                }
            }
            if icon_text_button(ui, OrbIcon::Images, "Send to Canvas").clicked() {
                if let Some(prompt) = handoff_text(state, &messages) {
                    commands.push(CrossTabCommand::SendToCanvasPrompt { prompt, reference_asset: None });
                }
            }
            if icon_text_button(ui, OrbIcon::Dubbing, "Send to Dubbing").clicked() {
                if let Some(text) = handoff_text(state, &messages) {
                    commands.push(CrossTabCommand::SendToDubbingTranslate { text, source_language: None, target_language: "ru".into() });
                }
            }
        });
        ui.horizontal(|ui| {
            if icon_text_button(ui, OrbIcon::Viewer, "Open in Viewer").clicked() && !state.viewer_asset_path.trim().is_empty() {
                commands.push(CrossTabCommand::OpenInViewer { asset_path: state.viewer_asset_path.trim().into() });
            }
            ui.add(TextEdit::singleline(&mut state.viewer_asset_path).hint_text("Image path for ViewCraft").desired_width(ui.available_width()));
        });
        crate::views::notice(ui, &state.notice);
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

fn handoff_text(state: &ChatViewState, messages: &[meais_chat_engine::StoredMessage]) -> Option<String> {
    if !state.composer.trim().is_empty() {
        return Some(state.composer.trim().to_owned());
    }
    messages.iter().rev().find(|message| message.role == ChatRole::Assistant).map(|message| message.content.clone())
}

fn message_card(ui: &mut egui::Ui, role: ChatRole, content: &str, tokens: Option<u32>) {
    let name = match role {
        ChatRole::User => "You",
        ChatRole::Assistant => "MEAIS",
        ChatRole::System => "System",
        ChatRole::Tool => "Tool",
    };
    show_card(ui, |ui| {
        ui.horizontal(|ui| {
            pill(ui, name);
            if let Some(tokens) = tokens {
                ui.label(RichText::new(format!("{tokens} tokens")).small().color(TEXT_SECONDARY));
            }
        });
        render_content(ui, content);
    });
    ui.add_space(SPACE_2);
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
            let code = block.split_once('\n').map(|(_, code)| code).unwrap_or(block);
            egui::Frame::none().fill(CANVAS).inner_margin(SPACE_3).show(ui, |ui| {
                ui.add(TextEdit::multiline(&mut code.to_owned()).font(egui::TextStyle::Monospace).desired_width(f32::INFINITY).interactive(false));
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
