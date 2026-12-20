use egui::{CollapsingHeader, Color32, Frame, Label, RichText, ScrollArea, Stroke, TextEdit};
use meais_core::automode::HardwareCapacity;
use meais_core::mdl::{InstalledModel, ModelFit, SuiteModelDescriptor};
use tokio::runtime::Runtime;

use crate::icons::{icon_button, OrbIcon};
use crate::state::{
    HardwareSnapshot, ImagesViewState, ModelForgeTab, RightPanelViewState, StudioTab,
    VoiceTrainingState,
};
use crate::theme::{
    pill, section_header, show_card, BORDER, ELEVATED, ERROR, HONEY_HOVER, RADIUS_SMALL, SPACE_1,
    SPACE_2, SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};

#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut egui::Ui,
    state: &mut RightPanelViewState,
    hardware: &HardwareSnapshot,
    active_tab: StudioTab,
    forge_tab: ModelForgeTab,
    images: &ImagesViewState,
    voices: &VoiceTrainingState,
    installed: &[InstalledModel],
    runtime: &Runtime,
) {
    state.poll_hf(runtime, hf_pipeline_tag(active_tab, forge_tab));
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Setup guide")
                .size(18.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(ui, OrbIcon::Collapse, "Collapse setup guide", false).clicked() {
                state.collapsed = true;
            }
        });
    });
    ui.add_space(SPACE_2);
    ScrollArea::vertical()
        .auto_shrink([false, true])
        .show(ui, |ui| {
            mode_controls(ui, state);
            ui.add_space(SPACE_3);
            hardware_summary(ui, hardware);
            if matches!(active_tab, StudioTab::CanvasStudio | StudioTab::ModelForge) {
                ui.add_space(SPACE_3);
                automatic_summary(ui, state, active_tab, forge_tab, images, voices);
            }
            ui.add_space(SPACE_3);
            model_sources(ui, state, hardware, installed, active_tab, forge_tab);
        });
}

fn mode_controls(ui: &mut egui::Ui, state: &mut RightPanelViewState) {
    show_card(ui, |ui| {
        let mut automatic = state.automatic;
        if ui.checkbox(&mut automatic, "Automatic mode").changed() {
            state.set_automatic(automatic);
        }
        ui.label(
            RichText::new("Choose models and settings for this computer")
                .small()
                .color(TEXT_SECONDARY),
        );
        ui.add_space(SPACE_1);
        let mut manual = state.manual_settings;
        if ui.checkbox(&mut manual, "Manual settings").changed() {
            state.set_manual_settings(manual);
        }
    });
}

fn hardware_summary(ui: &mut egui::Ui, hardware: &HardwareSnapshot) {
    show_card(ui, |ui| {
        section_header(ui, "Detected hardware", None);
        if let Some(profile) = &hardware.profile {
            let capacity = HardwareCapacity::from_profile(profile);
            if let Some(gpu) = profile.gpus.iter().max_by_key(|gpu| gpu.total_vram_mb) {
                ui.add(Label::new(RichText::new(&gpu.name).strong()).wrap());
                ui.label(format!(
                    "VRAM: {:.1} GiB total · {:.1} GiB free",
                    gpu.total_vram_mb as f64 / 1024.0,
                    gpu.free_vram_mb as f64 / 1024.0
                ));
            } else {
                ui.label("CPU mode · no NVIDIA GPU detected");
            }
            ui.label(format!(
                "RAM: {:.1} GiB total · {:.1} GiB free",
                profile.ram.total_mb as f64 / 1024.0,
                profile.ram.available_mb as f64 / 1024.0
            ));
            ui.add_space(SPACE_1);
            pill(ui, capacity.tier().label());
        } else {
            ui.label("CPU / low-memory fallback");
            if let Some(error) = &hardware.error {
                ui.add(Label::new(RichText::new(error).small().color(TEXT_SECONDARY)).wrap());
            }
        }
    });
}

fn automatic_summary(
    ui: &mut egui::Ui,
    state: &RightPanelViewState,
    active_tab: StudioTab,
    forge_tab: ModelForgeTab,
    images: &ImagesViewState,
    voices: &VoiceTrainingState,
) {
    show_card(ui, |ui| {
        section_header(
            ui,
            if state.automatic {
                "Recommended setup"
            } else {
                "Current setup"
            },
            Some(match active_tab {
                StudioTab::CanvasStudio => "Canvas Studio image generation",
                StudioTab::ModelForge if forge_tab == ModelForgeTab::Voices => "Voice training",
                _ => "Image LoRA training",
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
                    "{} · {} steps · guidance {:.1}",
                    precision, images.job.sampler.steps, images.job.sampler.guidance_scale
                ));
            }
            StudioTab::ModelForge if forge_tab == ModelForgeTab::ImageLora => {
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
                    ui.label(format!("{} precision", state.automatic_precision));
                }
                ui.label(format!(
                    "Rank {} · {} steps · gradient accumulation {}",
                    images.training.rank, images.training.steps, images.training.grad_accum
                ));
                ui.label(format!(
                    "Learning rate {:.5}",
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
                    "Rank {} · alpha {} · {} epochs",
                    voices.config.rank, voices.config.alpha, voices.config.epochs
                ));
                ui.label(format!(
                    "Batch {} · gradient accumulation {} · LR {:.1e}",
                    voices.config.batch_size, voices.config.grad_accum, voices.config.lr
                ));
            }
        }
        ui.add_space(SPACE_1);
        let reason = if state.automatic {
            state.automatic_reason.as_str()
        } else {
            "Manual settings are active. Adjust the Advanced controls on the page."
        };
        ui.add(Label::new(RichText::new(reason).small().color(TEXT_SECONDARY)).wrap());
    });
}

fn model_sources(
    ui: &mut egui::Ui,
    state: &mut RightPanelViewState,
    hardware: &HardwareSnapshot,
    installed: &[InstalledModel],
    active_tab: StudioTab,
    forge_tab: ModelForgeTab,
) {
    section_header(
        ui,
        "Model sources",
        Some("Curated mirrors first, public hub search second"),
    );
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        let count = state
            .catalog
            .as_ref()
            .map(|catalog| catalog.models.len())
            .unwrap_or(0);
        CollapsingHeader::new(format!("Our models · {count}"))
            .default_open(true)
            .show(ui, |ui| {
                ui.add(
                    TextEdit::singleline(&mut state.our_models_filter)
                        .hint_text("Filter our models")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(SPACE_1);
                if let Some(error) = &state.catalog_error {
                    ui.add(Label::new(RichText::new(error).small().color(ERROR)).wrap());
                }
                if let Some(catalog) = &state.catalog {
                    ui.label(
                        RichText::new(format!(
                            "Verified snapshot · serial {} · works offline",
                            catalog.serial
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
                                query.is_empty()
                                    || model
                                        .descriptor
                                        .display_name
                                        .to_ascii_lowercase()
                                        .contains(&query)
                                    || model.descriptor.id.to_ascii_lowercase().contains(&query)
                                    || model.descriptor.task.to_ascii_lowercase().contains(&query)
                            }) {
                                suite_model_row(ui, &model.descriptor, vram_gib, installed);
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
            .checkbox(&mut enabled, "Show all Hugging Face models")
            .changed()
        {
            state.set_hf_enabled(enabled);
        }
        if !state.show_all_hf {
            return;
        }
        ui.label(
            RichText::new("Public metadata search only · no weights are downloaded")
                .small()
                .color(TEXT_SECONDARY),
        );
        let response = ui.add(
            TextEdit::singleline(&mut state.hf_query)
                .hint_text("Search Hugging Face")
                .desired_width(f32::INFINITY),
        );
        if response.changed() {
            state.hf_query_changed();
        }
        if let Some(tag) = hf_pipeline_tag(active_tab, forge_tab) {
            ui.label(
                RichText::new(format!("Task filter: {tag}"))
                    .small()
                    .color(TEXT_SECONDARY),
            );
        }
        if state.hf_loading {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Loading models…");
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
            ui.label(RichText::new("No models found").color(TEXT_SECONDARY));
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
                            RichText::new(format!("{} downloads", model.downloads))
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

fn suite_model_row(
    ui: &mut egui::Ui,
    descriptor: &SuiteModelDescriptor,
    vram_gib: f64,
    installed: &[InstalledModel],
) {
    Frame::new()
        .fill(ELEVATED)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(RADIUS_SMALL)
        .inner_margin(SPACE_2)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    Label::new(
                        RichText::new(&descriptor.display_name)
                            .strong()
                            .color(TEXT_PRIMARY),
                    )
                    .wrap(),
                );
                fit_badge(ui, descriptor.fit(vram_gib));
            });
            ui.add(
                Label::new(
                    RichText::new(&descriptor.id)
                        .monospace()
                        .small()
                        .color(TEXT_SECONDARY),
                )
                .wrap(),
            );
            ui.label(
                RichText::new(format!(
                    "{} · min {:.1} GiB · recommended {:.1} GiB",
                    descriptor.task,
                    descriptor.tier.min_vram_gib,
                    descriptor.tier.recommended_vram_gib
                ))
                .small(),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(&descriptor.license)
                        .small()
                        .color(TEXT_SECONDARY),
                );
                for mirror in &descriptor.mirrors {
                    pill(ui, mirror.kind.label());
                }
                if installed
                    .iter()
                    .any(|model| model.descriptor.id == descriptor.id)
                {
                    pill(ui, "installed");
                }
            });
        });
}

fn fit_badge(ui: &mut egui::Ui, fit: ModelFit) {
    let color: Color32 = match fit {
        ModelFit::Fits => SUCCESS,
        ModelFit::Tight => WARNING,
        ModelFit::TooLarge => ERROR,
    };
    Frame::new()
        .fill(color.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0_f32, color))
        .corner_radius(RADIUS_SMALL)
        .inner_margin(egui::Margin::symmetric(SPACE_1 as i8, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(fit.label()).small().color(color));
        });
}

fn hf_pipeline_tag(active_tab: StudioTab, forge_tab: ModelForgeTab) -> Option<&'static str> {
    match active_tab {
        StudioTab::CanvasStudio => Some("text-to-image"),
        StudioTab::ModelForge if forge_tab == ModelForgeTab::Voices => Some("text-to-speech"),
        StudioTab::ModelForge => Some("text-to-image"),
        StudioTab::Chat | StudioTab::Books => Some("text-generation"),
        _ => None,
    }
}
