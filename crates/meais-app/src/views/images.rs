use egui::{CollapsingHeader, ComboBox, DragValue, Grid, RichText, ScrollArea, TextEdit};
use meais_books::audiobook::voices::VoiceProfile;
use meais_chat_engine::CrossTabCommand;
use meais_core::MeaisPaths;
use meais_images::canvas::{GenerationMode, OutputFormat};
use meais_images::forge::{DatasetMode, LoraTrainingMode};
use meais_images::policy::AdultContext;

use crate::icons::{icon_button, icon_text_button, primary_icon_text_button, OrbIcon};
use crate::state::{ImagesViewState, ModelForgeTab, VoiceTrainingState};
use crate::theme::{pill, section_header, show_card, HONEY, SPACE_2, SPACE_3, SUCCESS, TEXT_SECONDARY};
use crate::views::{notice, path_editor};

#[derive(Default)]
pub struct ForgeOutput {
    pub command: Option<CrossTabCommand>,
    pub registered_voice: Option<VoiceProfile>,
}

pub fn show_canvas(
    ui: &mut egui::Ui,
    state: &mut ImagesViewState,
    manual_settings: bool,
) -> Option<CrossTabCommand> {
    let mut open_in_viewer = None;
    let mut action = None;
    section_header(ui, "Canvas Studio", Some("ForgeCraft · image generation"));
    ui.add_space(SPACE_3);
    canvas(ui, state, manual_settings, &mut action, &mut open_in_viewer);
    notice(ui, &state.notice);
    if let Some(action) = action {
        match action {
            CanvasAction::Plan => state.plan_canvas(),
            CanvasAction::Gallery => state.add_gallery_output(),
        }
    }
    open_in_viewer.map(|asset_path| CrossTabCommand::OpenInViewer { asset_path })
}

pub fn show_forge(
    ui: &mut egui::Ui,
    state: &mut ImagesViewState,
    voices: &mut VoiceTrainingState,
    paths: &MeaisPaths,
    manual_settings: bool,
) -> ForgeOutput {
    let mut output = ForgeOutput::default();
    section_header(ui, "Model Forge", Some("ForgeCraft · image LoRA and voice training"));
    ui.add_space(SPACE_3);
    ui.horizontal(|ui| {
        ui.selectable_value(&mut state.forge_tab, ModelForgeTab::ImageLora, "Image LoRA");
        ui.selectable_value(&mut state.forge_tab, ModelForgeTab::Voices, "Voices");
    });
    ui.add_space(SPACE_3);
    match state.forge_tab {
        ModelForgeTab::ImageLora => {
            let mut action = None;
            forge(ui, state, manual_settings, &mut action);
            notice(ui, &state.notice);
            if let Some(action) = action {
                match action {
                    ForgeAction::Scan => state.scan_forge_dataset(),
                    ForgeAction::InspectSource => state.inspect_training_source(),
                    ForgeAction::ValidateTraining => state.validate_training(),
                    ForgeAction::LoadRecord => state.load_lora_record(),
                    ForgeAction::VerifySignature => state.verify_lora_signature(),
                    ForgeAction::VerifyHash => state.verify_lora_hash(),
                }
            }
        }
        ModelForgeTab::Voices => {
            output.registered_voice = crate::views::voices::show(ui, voices, paths, manual_settings);
        }
    }
    output
}

fn canvas(
    ui: &mut egui::Ui,
    state: &mut ImagesViewState,
    manual_settings: bool,
    action: &mut Option<CanvasAction>,
    open: &mut Option<std::path::PathBuf>,
) {
    ui.columns(2, |columns| {
        show_card(&mut columns[0], |ui| {
            section_header(ui, "Canvas job", Some(state.job.base_model_id.as_str()));
            ui.label("Prompt");
            ui.add(TextEdit::multiline(&mut state.job.prompt).desired_rows(4).desired_width(f32::INFINITY));
            ui.label("Negative prompt");
            ui.add(TextEdit::multiline(&mut state.job.negative_prompt).desired_rows(2).desired_width(f32::INFINITY));
            Grid::new("canvas-model-fields")
                .num_columns(2)
                .spacing([SPACE_3, SPACE_2])
                .show(ui, |ui| {
                    ui.label("Generation mode");
                    ComboBox::from_id_salt("canvas-mode").selected_text(format!("{:?}", state.job.mode)).show_ui(ui, |ui| {
                        for mode in [GenerationMode::TextToImage, GenerationMode::Img2Img, GenerationMode::Inpaint, GenerationMode::RegionRefine, GenerationMode::Restyle, GenerationMode::Outpaint] {
                            ui.selectable_value(&mut state.job.mode, mode, format!("{mode:?}"));
                        }
                    });
                    ui.end_row();
                    ui.label("Output format");
                    ComboBox::from_id_salt("canvas-output").selected_text(format!("{:?}", state.job.output_format)).show_ui(ui, |ui| {
                        ui.selectable_value(&mut state.job.output_format, OutputFormat::Webp, "WebP");
                        ui.selectable_value(&mut state.job.output_format, OutputFormat::Jpeg, "JPEG");
                    });
                    ui.end_row();
                });
            ui.horizontal_wrapped(|ui| {
                for (label, width, height) in [("Square", 1024, 1024), ("Portrait", 832, 1216), ("Landscape", 1216, 832)] {
                    if ui.button(label).clicked() {
                        state.set_aspect_ratio(width, height);
                    }
                }
                ui.add(DragValue::new(&mut state.job.width).prefix("W ").range(1..=8192).fixed_decimals(0));
                ui.add(DragValue::new(&mut state.job.height).prefix("H ").range(1..=8192).fixed_decimals(0));
            });
            if manual_settings {
                CollapsingHeader::new("Advanced")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.label("Base model");
                        ui.add(TextEdit::singleline(&mut state.job.base_model_id).desired_width(f32::INFINITY));
                        ui.horizontal_wrapped(|ui| {
                            ui.add(DragValue::new(&mut state.job.sampler.steps).prefix("Steps ").range(1..=500));
                            ui.add(DragValue::new(&mut state.job.sampler.guidance_scale).prefix("CFG ").range(0.0..=50.0).fixed_decimals(1));
                            ui.add(TextEdit::singleline(&mut state.seed_input).hint_text("Seed").desired_width(144.0));
                        });
                        ui.columns(2, |columns| {
                            columns[0].add(TextEdit::singleline(&mut state.job.sampler.sampler_name).hint_text("Sampler").desired_width(f32::INFINITY));
                            columns[1].add(TextEdit::singleline(&mut state.job.sampler.scheduler).hint_text("Scheduler").desired_width(f32::INFINITY));
                        });
                    });
            }
            ui.horizontal(|ui| {
                ui.checkbox(&mut state.job.metadata, "Signed provenance metadata");
                ComboBox::from_id_salt("canvas-policy").selected_text(format!("{:?}", state.job.adult_context)).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.job.adult_context, AdultContext::General, "General");
                    ui.selectable_value(&mut state.job.adult_context, AdultContext::Sexual, "Restricted adult");
                });
            });
            if primary_icon_text_button(ui, OrbIcon::Play, "Generate image plan").clicked() {
                *action = Some(CanvasAction::Plan);
            }
            if let Some(plan) = &state.last_canvas_plan {
                pill(ui, format!("Ready · {} × {} · seed {}", plan.width, plan.height, plan.seed));
                ui.label(RichText::new(plan.output_path("canvas-output").display().to_string()).monospace().small().color(TEXT_SECONDARY));
            }
        });
        show_card(&mut columns[1], |ui| {
            section_header(ui, "Output gallery", Some("Existing Canvas outputs and handoffs"));
            crate::views::text_edit_row(ui, &mut state.gallery_input, "Generated image path", |ui| {
                if icon_text_button(ui, OrbIcon::Add, "Add output").clicked() {
                    *action = Some(CanvasAction::Gallery);
                }
            });
            let height = ui.available_height().max(200.0);
            ScrollArea::vertical().auto_shrink([false, false]).max_height(height).show(ui, |ui| {
                if state.gallery.is_empty() {
                    ui.centered_and_justified(|ui| {
                        ui.label(RichText::new("Generated outputs will appear here").color(TEXT_SECONDARY));
                    });
                }
                for path in &state.gallery {
                    ui.horizontal(|ui| {
                        ui.label(path.display().to_string());
                        if icon_button(ui, OrbIcon::Folder, "Open in Viewer", false).clicked() {
                            *open = Some(path.clone());
                        }
                    });
                }
            });
        });
    });
}

fn forge(
    ui: &mut egui::Ui,
    state: &mut ImagesViewState,
    manual_settings: bool,
    action: &mut Option<ForgeAction>,
) {
    show_card(ui, |ui| {
        section_header(ui, "Image LoRA v2 training", Some("Dataset checks, captions, likeness gates, and signatures"));
        let previous_mode = state.training.mode;
        Grid::new("forge-path-fields")
            .num_columns(2)
            .spacing([SPACE_3, SPACE_2])
            .show(ui, |ui| {
                ui.label("Training mode");
                ComboBox::from_id_salt("lora-training-mode")
                    .selected_text(state.training.mode.label())
                    .show_ui(ui, |ui| {
                        for mode in [
                            LoraTrainingMode::New,
                            LoraTrainingMode::Continue,
                            LoraTrainingMode::Correct,
                            LoraTrainingMode::MakeCensored,
                            LoraTrainingMode::MakeUncensored,
                        ] {
                            ui.selectable_value(&mut state.training.mode, mode, mode.label());
                        }
                    });
                ui.end_row();
                if state.training.mode.requires_source() {
                    ui.label("Source LoRA");
                    crate::views::path_edit_row(
                        ui,
                        &mut state.training.source_lora,
                        "Existing LoRA .safetensors",
                        |ui| {
                            if icon_text_button(ui, OrbIcon::Search, "Read source").clicked() {
                                *action = Some(ForgeAction::InspectSource);
                            }
                        },
                    );
                    ui.end_row();
                }
                ui.label("Dataset");
                crate::views::path_edit_row(ui, &mut state.training.dataset_root, "Dataset directory", |ui| {
                    ComboBox::from_id_salt("dataset-mode").selected_text(format!("{:?}", state.training.dataset_mode)).show_ui(ui, |ui| {
                        ui.selectable_value(&mut state.training.dataset_mode, DatasetMode::Simple, "Simple");
                        ui.selectable_value(&mut state.training.dataset_mode, DatasetMode::Expert, "Expert");
                    });
                });
                ui.end_row();
                ui.label("Output directory");
                path_editor(ui, &mut state.training.output_directory);
                ui.end_row();
            });
        if state.training.mode != previous_mode {
            state.training.set_mode(state.training.mode);
        }
        ui.label(
            RichText::new(state.training.resolved_output_path().display().to_string())
                .monospace()
                .small()
                .color(TEXT_SECONDARY),
        );
        match state.training.mode {
            LoraTrainingMode::New => {}
            LoraTrainingMode::Continue => {
                ui.label("Loads the source adapter and trains additional steps at a lower learning rate.");
            }
            LoraTrainingMode::Correct => {
                ui.label("Uses a small image-and-caption correction dataset.");
            }
            LoraTrainingMode::MakeCensored => {
                ui.label("Trains the source adapter toward clothed outputs.");
            }
            LoraTrainingMode::MakeUncensored => {
                ui.label("Requires a scanned image dataset and restricted-adult age checks.");
            }
        }
        state.sync_model_age_input();
        ui.horizontal_wrapped(|ui| {
            ui.label("Model age");
            let response = ui.add(
                TextEdit::singleline(&mut state.model_age_input)
                    .hint_text("Not specified")
                    .desired_width(80.0),
            );
            if response.changed() {
                state.update_model_age_from_input();
            }
            let input = state.model_age_input.trim();
            if !input.is_empty() && input.parse::<u8>().is_err() {
                ui.label(RichText::new("Enter a number").small().color(HONEY));
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.add(
                DragValue::new(&mut state.training.steps)
                    .prefix("Steps ")
                    .range(1..=1_000_000),
            );
            ui.add(
                DragValue::new(&mut state.training.learning_rate)
                    .prefix("LR ")
                    .speed(0.00001)
                    .fixed_decimals(5),
            );
        });
        if icon_text_button(ui, OrbIcon::Scan, "Scan + caption plan").clicked() {
            *action = Some(ForgeAction::Scan);
        }
        if manual_settings {
            CollapsingHeader::new("Advanced")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Base model");
                        ui.label(RichText::new(state.training.base_model.model_id()).monospace());
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.add(DragValue::new(&mut state.training.rank).prefix("Rank ").range(1..=1024));
                        ui.add(DragValue::new(&mut state.training.grad_accum).prefix("Grad accum ").range(1..=1024));
                        ui.add(DragValue::new(&mut state.training.training_seed).prefix("Seed "));
                    });
                });
        }
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut state.training.face_training_enabled, "Face training");
            ui.checkbox(&mut state.training.full_figure_enabled, "Full-figure training");
            ui.add(DragValue::new(&mut state.likeness.sface_similarity_threshold).prefix("SFace ≥ ").range(0.0..=1.0).fixed_decimals(2));
            ui.add(DragValue::new(&mut state.likeness.full_figure_score_threshold).prefix("Figure ≥ ").range(0.0..=1.0).fixed_decimals(2));
            let uncensored_without_dataset = state.training.mode
                == LoraTrainingMode::MakeUncensored
                && !state.has_forge_dataset();
            ui.add_enabled_ui(!uncensored_without_dataset, |ui| {
                if primary_icon_text_button(ui, OrbIcon::Check, "Validate training").clicked() {
                    *action = Some(ForgeAction::ValidateTraining);
                }
            });
            if uncensored_without_dataset {
                ui.label(
                    RichText::new("Select and scan a dataset with images to enable this action")
                        .small()
                        .color(HONEY),
                );
            }
            let nsfw_model_age_missing = (state.training.mode == LoraTrainingMode::MakeUncensored
                || state.training.adult_context.is_sexual())
                && !matches!(state.training.model_age, Some(age) if age >= 18);
            if nsfw_model_age_missing {
                ui.label(
                    RichText::new("NSFW LoRA requires Model age 18 or more")
                        .small()
                        .color(HONEY),
                );
            }
        });
        ui.label(state.policy_summary());
        if let Some(dataset) = &state.dataset {
            ui.horizontal_wrapped(|ui| {
                pill(ui, format!("{} images", dataset.entries.len()));
                ui.label(format!("{} entries with technical issues", dataset.entries_with_issues().count()));
                ui.label(format!("{} caption tasks", state.captions.as_ref().map(|queue| queue.len()).unwrap_or(0)));
            });
            ScrollArea::vertical().auto_shrink([false, false]).max_height(160.0).show(ui, |ui| {
                for entry in dataset.entries_with_issues() {
                    ui.label(RichText::new(format!("{} · {:?}", entry.relative_path.display(), entry.technical_issues)).small().color(TEXT_SECONDARY));
                }
            });
        }
        if let Some((caption, path)) = &state.incoming_caption {
            ui.label(format!("Incoming caption for {}", path.display()));
            ui.label(caption);
        }
    });
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(ui, "Ed25519 signature & file integrity", Some("LoRA verification record v2"));
        crate::views::text_edit_row(ui, &mut state.lora_record_path, "Record JSON path", |ui| {
            if icon_text_button(ui, OrbIcon::Search, "Inspect record").clicked() {
                *action = Some(ForgeAction::LoadRecord);
            }
        });
        crate::views::text_edit_row(ui, &mut state.trusted_public_key, "Trusted Ed25519 public key (hex)", |ui| {
            if primary_icon_text_button(ui, OrbIcon::Check, "Verify signature").clicked() {
                *action = Some(ForgeAction::VerifySignature);
            }
        });
        crate::views::text_edit_row(ui, &mut state.lora_file_path, "LoRA safetensors path", |ui| {
            if primary_icon_text_button(ui, OrbIcon::Check, "Verify file hash").clicked() {
                *action = Some(ForgeAction::VerifyHash);
            }
        });
        if let Some(record) = &state.lora_record {
            ui.horizontal_wrapped(|ui| {
                pill(ui, &record.schema);
                ui.label(format!(
                    "{} · trigger {}",
                    record.base_model_id, record.subject_trigger
                ));
                if let Some(mode) = record.training_mode {
                    pill(ui, mode.label());
                }
                ui.colored_label(if record.real_person_permission_confirmed || !record.real_person { SUCCESS } else { HONEY }, format!("Real person: {} · permission: {}", record.real_person, record.real_person_permission_confirmed));
            });
        }
        if let Some(status) = &state.signature_status {
            ui.label(status);
        }
    });
}

enum CanvasAction {
    Plan,
    Gallery,
}

enum ForgeAction {
    Scan,
    InspectSource,
    ValidateTraining,
    LoadRecord,
    VerifySignature,
    VerifyHash,
}
