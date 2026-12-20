use egui::{ComboBox, DragValue, RichText, ScrollArea, TextEdit};
use meais_chat_engine::CrossTabCommand;
use meais_images::canvas::{GenerationMode, OutputFormat, DEFAULT_BASE_MODEL_ID};
use meais_images::forge::DatasetMode;
use meais_images::policy::AdultContext;

use crate::state::{ImagesMode, ImagesViewState};
use crate::theme::{card_frame, cyan_pill, gold_badge, section_header, GOLD, SUCCESS, TEXT_SECONDARY};
use crate::views::{notice, path_editor};

pub fn show(ui: &mut egui::Ui, state: &mut ImagesViewState) -> Option<CrossTabCommand> {
    let mut open_in_viewer = None;
    let mut action = None;
    ui.horizontal(|ui| {
        section_header(ui, "ForgeCraft", Some("Canvas generation and signed LoRA training"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.selectable_value(&mut state.mode, ImagesMode::Forge, "Model Forge");
            ui.selectable_value(&mut state.mode, ImagesMode::Canvas, "Canvas Studio");
        });
    });
    ui.separator();
    match state.mode {
        ImagesMode::Canvas => canvas(ui, state, &mut action, &mut open_in_viewer),
        ImagesMode::Forge => forge(ui, state, &mut action),
    }
    notice(ui, &state.notice);
    if let Some(action) = action {
        match action {
            Action::PlanCanvas => state.plan_canvas(),
            Action::Gallery => state.add_gallery_output(),
            Action::Scan => state.scan_forge_dataset(),
            Action::ValidateTraining => state.validate_training(),
            Action::LoadRecord => state.load_lora_record(),
            Action::VerifySignature => state.verify_lora_signature(),
            Action::VerifyHash => state.verify_lora_hash(),
        }
    }
    open_in_viewer.map(|asset_path| CrossTabCommand::OpenInViewer { asset_path })
}

fn canvas(ui: &mut egui::Ui, state: &mut ImagesViewState, action: &mut Option<Action>, open: &mut Option<std::path::PathBuf>) {
    ui.columns(2, |columns| {
        card_frame().show(&mut columns[0], |ui| {
            section_header(ui, "Canvas job", Some(DEFAULT_BASE_MODEL_ID));
            ui.label("Prompt");
            ui.add(TextEdit::multiline(&mut state.job.prompt).desired_rows(4));
            ui.label("Negative prompt");
            ui.add(TextEdit::multiline(&mut state.job.negative_prompt).desired_rows(2));
            ui.horizontal(|ui| {
                ui.label("Model");
                ui.add(TextEdit::singleline(&mut state.job.base_model_id).desired_width(220.0));
                ComboBox::from_id_salt("canvas-mode").selected_text(format!("{:?}", state.job.mode)).show_ui(ui, |ui| {
                    for mode in [GenerationMode::TextToImage, GenerationMode::Img2Img, GenerationMode::Inpaint, GenerationMode::RegionRefine, GenerationMode::Restyle, GenerationMode::Outpaint] {
                        ui.selectable_value(&mut state.job.mode, mode, format!("{mode:?}"));
                    }
                });
            });
            ui.horizontal_wrapped(|ui| {
                for (label, width, height) in [("Square", 1024, 1024), ("Portrait", 832, 1216), ("Landscape", 1216, 832)] {
                    if ui.button(label).clicked() {
                        state.set_aspect_ratio(width, height);
                    }
                }
                ui.add(DragValue::new(&mut state.job.width).prefix("W ").range(1..=8192));
                ui.add(DragValue::new(&mut state.job.height).prefix("H ").range(1..=8192));
            });
            ui.horizontal_wrapped(|ui| {
                ui.add(DragValue::new(&mut state.job.sampler.steps).prefix("Steps ").range(1..=500));
                ui.add(DragValue::new(&mut state.job.sampler.guidance_scale).prefix("CFG ").range(0.0..=50.0));
                ui.add(TextEdit::singleline(&mut state.seed_input).hint_text("Seed").desired_width(150.0));
            });
            ui.horizontal(|ui| {
                ui.add(TextEdit::singleline(&mut state.job.sampler.sampler_name).hint_text("Sampler"));
                ui.add(TextEdit::singleline(&mut state.job.sampler.scheduler).hint_text("Scheduler"));
                ComboBox::from_id_salt("canvas-output").selected_text(format!("{:?}", state.job.output_format)).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.job.output_format, OutputFormat::Webp, "WebP");
                    ui.selectable_value(&mut state.job.output_format, OutputFormat::Jpeg, "JPEG");
                });
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut state.job.metadata, "Signed provenance metadata");
                ComboBox::from_id_salt("canvas-policy").selected_text(format!("{:?}", state.job.adult_context)).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.job.adult_context, AdultContext::General, "General");
                    ui.selectable_value(&mut state.job.adult_context, AdultContext::Sexual, "Restricted adult");
                });
            });
            if ui.button(RichText::new("Validate generation plan").color(GOLD).strong()).clicked() {
                *action = Some(Action::PlanCanvas);
            }
            if let Some(plan) = &state.last_canvas_plan {
                cyan_pill(ui, format!("Ready · {} × {} · seed {}", plan.width, plan.height, plan.seed));
                ui.label(RichText::new(plan.output_path("canvas-output").display().to_string()).monospace().small().color(TEXT_SECONDARY));
            }
        });
        card_frame().show(&mut columns[1], |ui| {
            section_header(ui, "Output gallery", Some("Existing Canvas outputs and handoffs"));
            ui.horizontal(|ui| {
                ui.add(TextEdit::singleline(&mut state.gallery_input).hint_text("Generated image path"));
                if ui.button("Add output").clicked() {
                    *action = Some(Action::Gallery);
                }
            });
            ScrollArea::vertical().show(ui, |ui| {
                for path in &state.gallery {
                    ui.horizontal(|ui| {
                        ui.label(path.display().to_string());
                        if ui.button("Open").clicked() {
                            *open = Some(path.clone());
                        }
                    });
                }
            });
        });
    });
}

fn forge(ui: &mut egui::Ui, state: &mut ImagesViewState, action: &mut Option<Action>) {
    card_frame().show(ui, |ui| {
        section_header(ui, "LoRA v2 training", Some("Dataset checks, captions, likeness gates, and signatures"));
        ui.horizontal(|ui| {
            ui.label("Dataset");
            path_editor(ui, &mut state.training.dataset_root);
            ComboBox::from_id_salt("dataset-mode").selected_text(format!("{:?}", state.training.dataset_mode)).show_ui(ui, |ui| {
                ui.selectable_value(&mut state.training.dataset_mode, DatasetMode::Simple, "Simple");
                ui.selectable_value(&mut state.training.dataset_mode, DatasetMode::Expert, "Expert");
            });
            if ui.button("Scan + caption plan").clicked() {
                *action = Some(Action::Scan);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Output");
            path_editor(ui, &mut state.training.output_directory);
            ui.label("Base model");
            ui.label(RichText::new(state.training.base_model.model_id()).monospace());
        });
        ui.horizontal_wrapped(|ui| {
            ui.add(DragValue::new(&mut state.training.rank).prefix("Rank ").range(1..=1024));
            ui.add(DragValue::new(&mut state.training.steps).prefix("Steps ").range(1..=1_000_000));
            ui.add(DragValue::new(&mut state.training.grad_accum).prefix("Grad accum ").range(1..=1024));
            ui.add(DragValue::new(&mut state.training.learning_rate).prefix("LR ").speed(0.00001));
            ui.add(DragValue::new(&mut state.training.training_seed).prefix("Seed "));
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut state.training.face_training_enabled, "Face training");
            ui.checkbox(&mut state.training.full_figure_enabled, "Full-figure training");
            ui.add(DragValue::new(&mut state.likeness.sface_similarity_threshold).prefix("SFace ≥ ").range(0.0..=1.0));
            ui.add(DragValue::new(&mut state.likeness.full_figure_score_threshold).prefix("Figure ≥ ").range(0.0..=1.0));
            if ui.button("Validate training").clicked() {
                *action = Some(Action::ValidateTraining);
            }
        });
        ui.label(state.policy_summary());
        if let Some(dataset) = &state.dataset {
            ui.horizontal_wrapped(|ui| {
                gold_badge(ui, format!("{} images", dataset.entries.len()));
                ui.label(format!("{} entries with technical issues", dataset.entries_with_issues().count()));
                ui.label(format!("{} caption tasks", state.captions.as_ref().map(|queue| queue.len()).unwrap_or(0)));
            });
            ScrollArea::vertical().max_height(130.0).show(ui, |ui| {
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
    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        section_header(ui, "Ed25519 signature & file integrity", Some("LoRA verification record v2"));
        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut state.lora_record_path).hint_text("Record JSON path"));
            if ui.button("Inspect record").clicked() {
                *action = Some(Action::LoadRecord);
            }
        });
        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut state.trusted_public_key).hint_text("Trusted Ed25519 public key (hex)"));
            if ui.button("Verify signature").clicked() {
                *action = Some(Action::VerifySignature);
            }
        });
        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut state.lora_file_path).hint_text("LoRA safetensors path"));
            if ui.button("Verify file hash").clicked() {
                *action = Some(Action::VerifyHash);
            }
        });
        if let Some(record) = &state.lora_record {
            ui.horizontal_wrapped(|ui| {
                cyan_pill(ui, &record.schema);
                ui.label(format!("{} · trigger {}", record.base_model_id, record.subject_trigger));
                ui.colored_label(if record.real_person_permission_confirmed || !record.real_person { SUCCESS } else { GOLD }, format!("Real person: {} · permission: {}", record.real_person, record.real_person_permission_confirmed));
            });
        }
        if let Some(status) = &state.signature_status {
            ui.label(status);
        }
    });
}

enum Action {
    PlanCanvas,
    Gallery,
    Scan,
    ValidateTraining,
    LoadRecord,
    VerifySignature,
    VerifyHash,
}
