use egui::{CollapsingHeader, Frame, Label, RichText, ScrollArea, TextEdit};
use meais_chat_engine::RamPressure;
use meais_core::automode::{HardwareCapacity, FULL_PRECISION_TURBO_MODEL};
use meais_core::mdl::InstalledModel;
use tokio::runtime::Runtime;

use crate::i18n::{message, t, Language};
use crate::icons::{icon_button_with_shortcut, OrbIcon};
use crate::jobs::JobsState;
use crate::shortcuts::ShortcutId;
use crate::state::{
    ChatViewState, HardwareSnapshot, ImagesViewState, LoraStudioTab, RightPanelViewState,
    StudioTab, VoiceTrainingState,
};
use crate::theme::{
    pill, section_header, show_card, ELEVATED, ERROR, HONEY_HOVER, RADIUS_SMALL, SPACE_1, SPACE_2,
    SPACE_3, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui::{model_card, ModelCardAction, ModelCardData};

#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut RightPanelViewState,
    hardware: &HardwareSnapshot,
    chat: &ChatViewState,
    active_tab: StudioTab,
    lora_studio_tab: LoraStudioTab,
    images: &ImagesViewState,
    voices: &VoiceTrainingState,
    installed: &[InstalledModel],
    nsfw_enabled: &mut bool,
    jobs: &mut JobsState,
    reduced_motion: bool,
    runtime: &Runtime,
) {
    state.poll_hf(runtime, hf_pipeline_tag(active_tab, lora_studio_tab));
    ui.horizontal(|ui| {
        section_header(ui, t(language, "Setup guide"), None);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button_with_shortcut(
                ui,
                OrbIcon::Collapse,
                t(language, "Collapse setup guide"),
                false,
                ShortcutId::ToggleSetupGuide,
            )
            .clicked()
            {
                state.set_collapsed(true);
            }
        });
    });
    ui.add_space(SPACE_2);
    ScrollArea::vertical()
        .auto_shrink([false, true])
        .show(ui, |ui| {
            mode_controls(ui, language, state, nsfw_enabled);
            ui.add_space(SPACE_3);
            hardware_summary(ui, language, hardware, chat);
            if matches!(active_tab, StudioTab::CanvasStudio | StudioTab::LoraStudio) {
                ui.add_space(SPACE_3);
                automatic_summary(
                    ui,
                    language,
                    state,
                    active_tab,
                    lora_studio_tab,
                    images,
                    voices,
                );
            }
            ui.add_space(SPACE_3);
            model_sources(
                ui,
                language,
                state,
                hardware,
                installed,
                jobs,
                reduced_motion,
                active_tab,
                lora_studio_tab,
            );
        });
}

fn mode_controls(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut RightPanelViewState,
    nsfw_enabled: &mut bool,
) {
    mode_controls_observed(ui, language, state, nsfw_enabled, |_| {});
}

fn mode_controls_observed(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut RightPanelViewState,
    nsfw_enabled: &mut bool,
    observe: impl FnOnce(&egui::Response),
) {
    show_card(ui, |ui| {
        let mut expert = state.manual_settings;
        if ui
            .checkbox(&mut expert, t(language, "Expert Mode"))
            .changed()
        {
            state.set_manual_settings(expert);
        }
        ui.add_space(SPACE_2);
        let nsfw_checkbox = ui.checkbox(
            nsfw_enabled,
            t(language, "NSFW mode (Images & LoRA Studio)"),
        );
        observe(&nsfw_checkbox);
        ui.label(
            RichText::new(t(
                language,
                "Visibility only: reveals NSFW LoRAs and compact base underlays. SFW by default.",
            ))
            .small()
            .color(TEXT_SECONDARY),
        );
        ui.label(
            RichText::new(if expert {
                t(
                    language,
                    "Manual settings are active. Adjust the Advanced controls on the page.",
                )
            } else {
                t(language, "Choose models and settings for this computer")
            })
            .small()
            .color(TEXT_SECONDARY),
        );
    });
}

fn hardware_summary(
    ui: &mut egui::Ui,
    language: Language,
    hardware: &HardwareSnapshot,
    chat: &ChatViewState,
) {
    show_card(ui, |ui| {
        section_header(ui, t(language, "Detected hardware"), None);
        if let Some(profile) = &hardware.profile {
            let capacity = HardwareCapacity::from_profile(profile);
            if let Some(gpu) = profile.gpus.iter().max_by_key(|gpu| gpu.total_vram_mb) {
                ui.add(Label::new(RichText::new(&gpu.name).strong().color(TEXT_PRIMARY)).wrap());
                ui.label(format!(
                    "VRAM: {:.1} GiB total · {:.1} GiB free",
                    gpu.total_vram_mb as f64 / 1024.0,
                    gpu.free_vram_mb as f64 / 1024.0
                ));
            } else {
                ui.label(t(language, "CPU mode · no NVIDIA GPU detected"));
            }
            ui.label(format!(
                "RAM: {:.1} GiB total · {:.1} GiB free",
                profile.ram.total_mb as f64 / 1024.0,
                profile.ram.available_mb as f64 / 1024.0
            ));
            ui.add_space(SPACE_1);
            pill(ui, message(language, capacity.tier().label()));
            ui.add_space(SPACE_1);
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(t(language, "Live inference"))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            if let Some(rate) = chat.tokens_per_second {
                ui.label(format!("{rate:.1} tok/s"));
            }
        });
        if let Some(gpu) = chat.live_gpu {
            ui.label(format!(
                "GPU: {} / {} MiB · {}: {}",
                gpu.used_vram_mb,
                gpu.total_vram_mb,
                t(language, "Temperature"),
                gpu.temperature_c
                    .map(|temperature| format!("{temperature} °C"))
                    .unwrap_or_else(|| t(language, "N/A").into())
            ));
        } else {
            ui.label(t(language, "CPU / N/A"));
        }
        if let Some(moe) = chat
            .server_plan
            .as_ref()
            .and_then(|plan| plan.moe_ram.as_ref())
        {
            ui.label(format!(
                "MoE VRAM / RAM: {} / {} MiB · {}: {} MiB",
                moe.planned_vram_mib,
                moe.planned_ram_mib,
                t(language, "CPU experts"),
                moe.offloaded_expert_mib
            ));
            let pressure = match moe.pressure {
                RamPressure::Unknown => "RAM pressure unknown",
                RamPressure::Tight => "RAM tight",
                RamPressure::Balanced => "RAM balanced",
                RamPressure::Comfortable => "RAM comfortable",
            };
            ui.label(
                RichText::new(if moe.over_budget {
                    t(
                        language,
                        "MoE RAM budget exceeded; use a smaller quant or context",
                    )
                } else {
                    t(language, pressure)
                })
                .small()
                .color(if moe.over_budget {
                    ERROR
                } else {
                    TEXT_SECONDARY
                }),
            );
        }
        if hardware.profile.is_none() {
            ui.label(t(language, "CPU / low-memory fallback"));
            if let Some(error) = &hardware.error {
                ui.add(Label::new(RichText::new(error).small().color(TEXT_SECONDARY)).wrap());
            }
        }
    });
}

fn automatic_summary(
    ui: &mut egui::Ui,
    language: Language,
    state: &RightPanelViewState,
    active_tab: StudioTab,
    lora_studio_tab: LoraStudioTab,
    images: &ImagesViewState,
    voices: &VoiceTrainingState,
) {
    show_card(ui, |ui| {
        section_header(
            ui,
            if state.automatic {
                t(language, "Recommended setup")
            } else {
                t(language, "Current setup")
            },
            Some(match active_tab {
                StudioTab::CanvasStudio => t(language, "Canvas Studio image generation"),
                StudioTab::LoraStudio if lora_studio_tab == LoraStudioTab::Voice => {
                    t(language, "Voice training")
                }
                _ => t(language, "Image LoRA training"),
            }),
        );
        match active_tab {
            StudioTab::CanvasStudio => {
                ui.add(
                    Label::new(
                        RichText::new(&images.job.base_model_id)
                            .monospace()
                            .strong()
                            .color(TEXT_PRIMARY),
                    )
                    .wrap(),
                );
                let precision = if state.automatic {
                    state.automatic_precision.as_str()
                } else {
                    "custom"
                };
                ui.label(format!(
                    "{} · {} {} · {} {:.1}",
                    message(language, precision),
                    images.job.sampler.steps,
                    t(language, "steps"),
                    t(language, "guidance"),
                    images.job.sampler.guidance_scale
                ));
            }
            StudioTab::LoraStudio if lora_studio_tab == LoraStudioTab::Image => {
                ui.add(
                    Label::new(
                        RichText::new(images.training.base_model.model_id())
                            .monospace()
                            .strong()
                            .color(TEXT_PRIMARY),
                    )
                    .wrap(),
                );
                if state.automatic {
                    ui.label(format!(
                        "{} {}",
                        message(language, &state.automatic_precision),
                        t(language, "precision")
                    ));
                }
                ui.label(format!(
                    "{} {} · {} {} · {} {}",
                    t(language, "Rank"),
                    images.training.rank,
                    images.training.steps,
                    t(language, "steps"),
                    t(language, "gradient accumulation"),
                    images.training.grad_accum
                ));
                ui.label(format!(
                    "{} {:.5}",
                    t(language, "Learning rate"),
                    images.training.learning_rate
                ));
            }
            _ => {
                ui.add(
                    Label::new(
                        RichText::new(&voices.config.base_model_id)
                            .monospace()
                            .strong()
                            .color(TEXT_PRIMARY),
                    )
                    .wrap(),
                );
                ui.label(format!(
                    "{} {} · {} {} · {} {}",
                    t(language, "Rank"),
                    voices.config.rank,
                    t(language, "alpha"),
                    voices.config.alpha,
                    voices.config.epochs,
                    t(language, "epochs")
                ));
                ui.label(format!(
                    "{} {} · {} {} · LR {:.1e}",
                    t(language, "Batch"),
                    voices.config.batch_size,
                    t(language, "gradient accumulation"),
                    voices.config.grad_accum,
                    voices.config.lr
                ));
            }
        }
        ui.add_space(SPACE_1);
        let reason = if state.automatic && language == Language::Russian {
            t(language, "Automatic hardware recommendation").into()
        } else if state.automatic {
            message(language, &state.automatic_reason)
        } else {
            t(
                language,
                "Manual settings are active. Adjust the Advanced controls on the page.",
            )
            .into()
        };
        ui.add(Label::new(RichText::new(reason).small().color(TEXT_SECONDARY)).wrap());
    });
}

#[allow(clippy::too_many_arguments)]
fn model_sources(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut RightPanelViewState,
    hardware: &HardwareSnapshot,
    installed: &[InstalledModel],
    jobs: &mut JobsState,
    reduced_motion: bool,
    active_tab: StudioTab,
    lora_studio_tab: LoraStudioTab,
) {
    section_header(
        ui,
        t(language, "Model sources"),
        Some(t(
            language,
            "Curated mirrors first, public hub search second",
        )),
    );
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        let count = state
            .catalog
            .as_ref()
            .map(|catalog| catalog.models.len())
            .unwrap_or(0);
        CollapsingHeader::new(format!("{} · {count}", t(language, "Our models")))
            .default_open(true)
            .show(ui, |ui| {
                ui.add(
                    TextEdit::singleline(&mut state.our_models_filter)
                        .hint_text(t(language, "Filter our models"))
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(SPACE_1);
                if let Some(error) = &state.catalog_error {
                    ui.add(Label::new(RichText::new(error).small().color(ERROR)).wrap());
                }
                if let Some(catalog) = &state.catalog {
                    ui.label(
                        RichText::new(format!(
                            "{} · {} · {}",
                            t(language, "Verified snapshot"),
                            catalog.serial,
                            t(language, "works offline")
                        ))
                        .small()
                        .color(TEXT_SECONDARY),
                    );
                    let query = state.our_models_filter.trim().to_ascii_lowercase();
                    let vram_gib = hardware
                        .profile
                        .as_ref()
                        .map(HardwareCapacity::from_profile)
                        .map(|capacity| capacity.total_vram_gib)
                        .unwrap_or(0.0);
                    ScrollArea::vertical()
                        .id_salt("our-models-list")
                        .max_height(400.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for model in catalog.models.iter().filter(|model| {
                                model.descriptor.id != FULL_PRECISION_TURBO_MODEL
                                    && (query.is_empty()
                                        || model
                                            .descriptor
                                            .display_name
                                            .to_ascii_lowercase()
                                            .contains(&query)
                                        || model
                                            .descriptor
                                            .id
                                            .to_ascii_lowercase()
                                            .contains(&query)
                                        || model
                                            .descriptor
                                            .task
                                            .to_ascii_lowercase()
                                            .contains(&query))
                            }) {
                                let download = jobs
                                    .downloads
                                    .values()
                                    .find(|download| download.job.model_id == model.descriptor.id);
                                let action = model_card(
                                    ui,
                                    language,
                                    ModelCardData {
                                        name: &model.descriptor.display_name,
                                        id: &model.descriptor.id,
                                        detail: &model.descriptor.task,
                                        size_bytes: model.descriptor.size_bytes(),
                                        fit: model.descriptor.fit(vram_gib),
                                        installed: installed.iter().any(|installed| {
                                            installed.descriptor.id == model.descriptor.id
                                        }),
                                        selected: false,
                                        reduced_motion,
                                        download,
                                        downloadable: false,
                                    },
                                );
                                if let Some(ModelCardAction::CancelDownload(id)) = action {
                                    jobs.cancel_download(id);
                                }
                                ui.add_space(SPACE_2);
                            }
                        });
                }
            });
    });
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        let mut enabled = state.show_all_hf;
        if ui
            .checkbox(&mut enabled, t(language, "Show all Hugging Face models"))
            .changed()
        {
            state.set_hf_enabled(enabled);
        }
        if !state.show_all_hf {
            return;
        }
        ui.label(
            RichText::new(t(
                language,
                "Public metadata search only · no weights are downloaded",
            ))
            .small()
            .color(TEXT_SECONDARY),
        );
        let response = ui.add(
            TextEdit::singleline(&mut state.hf_query)
                .hint_text(t(language, "Search Hugging Face"))
                .desired_width(f32::INFINITY),
        );
        if response.changed() {
            state.hf_query_changed();
        }
        if let Some(tag) = hf_pipeline_tag(active_tab, lora_studio_tab) {
            ui.label(
                RichText::new(format!("{}: {tag}", t(language, "Task filter")))
                    .small()
                    .color(TEXT_SECONDARY),
            );
        }
        if state.hf_loading {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(t(language, "Loading models…"));
            });
        }
        if let Some(error) = &state.hf_error {
            ui.add(Label::new(RichText::new(error).small().color(ERROR)).wrap());
        }
        if !state.hf_loading
            && state.hf_results.is_empty()
            && state.hf_error.is_none()
            && !state.hf_dirty
        {
            ui.label(RichText::new(t(language, "No models found")).color(TEXT_SECONDARY));
        }
        for model in &state.hf_results {
            ui.add_space(SPACE_1);
            Frame::new()
                .fill(ELEVATED)
                .corner_radius(RADIUS_SMALL)
                .inner_margin(SPACE_2)
                .show(ui, |ui| {
                    ui.add(
                        Label::new(RichText::new(&model.id).strong().color(TEXT_PRIMARY)).wrap(),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{}: {}",
                                t(language, "Downloads"),
                                model.downloads
                            ))
                            .small()
                            .color(TEXT_SECONDARY),
                        );
                        if let Some(task) = &model.pipeline_tag {
                            ui.label(RichText::new(task).small().color(HONEY_HOVER));
                        }
                    });
                });
        }
    });
}

fn hf_pipeline_tag(active_tab: StudioTab, lora_studio_tab: LoraStudioTab) -> Option<&'static str> {
    match active_tab {
        StudioTab::CanvasStudio => Some("text-to-image"),
        StudioTab::LoraStudio if lora_studio_tab == LoraStudioTab::Voice => Some("text-to-speech"),
        StudioTab::LoraStudio => Some("text-to-image"),
        StudioTab::Chat | StudioTab::Books => Some("text-generation"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{CentralPanel, PointerButton, Pos2, RawInput, Vec2};

    #[test]
    fn nsfw_toggle_is_visible_and_independent_of_expert_mode() {
        for expert in [false, true] {
            for initial_nsfw in [false, true] {
                let mut state = RightPanelViewState::default();
                state.set_manual_settings(expert);
                let mut nsfw = initial_nsfw;
                let ctx = egui::Context::default();
                let mut frame = |input: RawInput, nsfw: &mut bool| {
                    let mut response = None;
                    let mut output = ctx.run_ui(input, |ctx| {
                        CentralPanel::default().show(ctx, |ui| {
                            mode_controls_observed(
                                ui,
                                Language::English,
                                &mut state,
                                nsfw,
                                |checkbox| response = Some(checkbox.clone()),
                            );
                        });
                    });
                    output.textures_delta.clear();
                    response.expect("controls must render in normal and expert modes")
                };

                let rect = frame(RawInput::default(), &mut nsfw).rect;
                let pos = rect.center();
                for press in [true, false] {
                    let input = RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            Pos2::ZERO,
                            Vec2::new(800.0, 600.0),
                        )),
                        events: vec![
                            egui::Event::PointerMoved(pos),
                            egui::Event::PointerButton {
                                pos,
                                button: PointerButton::Primary,
                                pressed: press,
                                modifiers: Default::default(),
                            },
                        ],
                        ..Default::default()
                    };
                    frame(input, &mut nsfw);
                }
                assert_eq!(nsfw, !initial_nsfw, "expert_mode={expert}");
                assert_eq!(state.manual_settings, expert);
            }
        }
    }
}
