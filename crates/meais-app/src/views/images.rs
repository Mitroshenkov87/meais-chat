use egui::{CollapsingHeader, ComboBox, DragValue, Grid, RichText, ScrollArea, TextEdit};
use meais_books::audiobook::voices::VoiceProfile;
use meais_chat_engine::CrossTabCommand;
use meais_core::MeaisPaths;
use meais_images::canvas::{GenerationMode, OutputFormat};
use meais_images::forge::{DatasetMode, LoraTrainingMode};
use meais_images::policy::AdultContext;
use meais_viewer::handoff::ViewerHandoff;

use crate::i18n::{message, t, Language};
use crate::icons::{icon_button, icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::{CrossTabQueue, ImagesViewState, ModelForgeTab, VoiceTrainingState};
use crate::theme::{
    page_header, pill, section_header, show_card, HONEY, SPACE_2, SPACE_3, SUCCESS, TEXT_SECONDARY,
};
use crate::ui::{
    action_with_disabled_reason, drop_notice, drop_zone, empty_state, job_progress_card,
    thumbnail_tile, training_dashboard, validation_checklist, DropSelection, DropTarget,
    EmptyState, ThumbnailCache, ValidationRow,
};
use crate::views::{notice, path_editor};

#[derive(Default)]
pub struct ForgeOutput {
    pub command: Option<CrossTabCommand>,
    pub registered_voice: Option<VoiceProfile>,
}

#[allow(clippy::too_many_arguments)]
pub fn show_canvas(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    jobs: &mut JobsState,
    queue: &mut CrossTabQueue,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
) -> Option<CrossTabCommand> {
    let mut open_in_viewer = None;
    let mut action = None;
    page_header(
        ui,
        t(language, "Canvas Studio"),
        Some(t(language, "ForgeCraft · image generation")),
    );
    ui.add_space(SPACE_3);
    canvas(
        ui,
        language,
        state,
        jobs,
        thumbnails,
        manual_settings,
        reduced_motion,
        &mut action,
        &mut open_in_viewer,
    );
    notice(ui, language, &state.notice);
    if let Some(action) = action {
        match action {
            CanvasAction::Plan => state.plan_canvas(),
            CanvasAction::Generate => {
                if let Some(job) = state.prepare_canvas_job() {
                    state.last_canvas_plan = Some(job.clone());
                    jobs.start_canvas(job);
                }
            }
            CanvasAction::Gallery => state.add_gallery_output(),
            CanvasAction::UseAsSource(path) => state.use_canvas_source(path),
            CanvasAction::SendToChat(path) => {
                let handoff = ViewerHandoff::new(path);
                match queue.viewer_dispatcher.send_to_chat(handoff) {
                    Ok(envelope) => {
                        queue.remember_viewer(envelope);
                        state.notice = Some("Output sent to Chat".into());
                    }
                    Err(error) => state.notice = Some(error.to_string()),
                }
            }
        }
    }
    open_in_viewer.map(|asset_path| CrossTabCommand::OpenInViewer { asset_path })
}

#[allow(clippy::too_many_arguments)]
pub fn show_forge(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    voices: &mut VoiceTrainingState,
    jobs: &mut JobsState,
    paths: &MeaisPaths,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
) -> ForgeOutput {
    let mut output = ForgeOutput::default();
    page_header(
        ui,
        t(language, "Model Forge"),
        Some(t(language, "ForgeCraft · image LoRA and voice training")),
    );
    ui.add_space(SPACE_3);
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.forge_tab,
            ModelForgeTab::ImageLora,
            t(language, "Image LoRA"),
        );
        ui.selectable_value(
            &mut state.forge_tab,
            ModelForgeTab::Voices,
            t(language, "Voices"),
        );
    });
    ui.add_space(SPACE_3);
    match state.forge_tab {
        ModelForgeTab::ImageLora => {
            let mut action = None;
            forge(
                ui,
                language,
                state,
                jobs,
                thumbnails,
                manual_settings,
                reduced_motion,
                &mut action,
            );
            notice(ui, language, &state.notice);
            if let Some(action) = action {
                match action {
                    ForgeAction::Scan => state.scan_forge_dataset(),
                    ForgeAction::DatasetDrop(selection) => {
                        let notice =
                            drop_notice(language, &selection, t(language, "dataset folder"));
                        if let Some(path) = selection.path {
                            state.set_forge_dataset_root(path);
                            state.scan_forge_dataset();
                        }
                        if let Some(outcome) = state.notice.take() {
                            state.notice = Some(format!("{notice} · {outcome}"));
                        } else {
                            state.notice = Some(notice);
                        }
                    }
                    ForgeAction::InspectSource => state.inspect_training_source(),
                    ForgeAction::ValidateTraining => state.validate_training(),
                    ForgeAction::StartTraining => {
                        if let Some(job) = state.prepare_training_job() {
                            jobs.start_lora(job);
                        }
                    }
                    ForgeAction::LoadRecord => state.load_lora_record(),
                    ForgeAction::VerifySignature => state.verify_lora_signature(),
                    ForgeAction::VerifyHash => state.verify_lora_hash(),
                }
            }
        }
        ModelForgeTab::Voices => {
            output.registered_voice = crate::views::voices::show(
                ui,
                language,
                voices,
                jobs,
                paths,
                thumbnails,
                manual_settings,
                reduced_motion,
            );
        }
    }
    output
}

#[allow(clippy::too_many_arguments)]
fn canvas(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    jobs: &mut JobsState,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
    action: &mut Option<CanvasAction>,
    open: &mut Option<std::path::PathBuf>,
) {
    let tr = |text| t(language, text);
    ui.columns(2, |columns| {
        show_card(&mut columns[0], |ui| {
            section_header(ui, tr("Canvas job"), Some(state.job.base_model_id.as_str()));
            ui.label(tr("Prompt"));
            ui.add(
                TextEdit::multiline(&mut state.job.prompt)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            ui.label(tr("Negative prompt"));
            ui.add(
                TextEdit::multiline(&mut state.job.negative_prompt)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );
            Grid::new("canvas-model-fields")
                .num_columns(2)
                .spacing([SPACE_3, SPACE_2])
                .show(ui, |ui| {
                    ui.label(tr("Generation mode"));
                    ComboBox::from_id_salt("canvas-mode")
                        .selected_text(message(language, &format!("{:?}", state.job.mode)))
                        .show_ui(ui, |ui| {
                            for mode in [
                                GenerationMode::TextToImage,
                                GenerationMode::Img2Img,
                                GenerationMode::Inpaint,
                                GenerationMode::RegionRefine,
                                GenerationMode::Restyle,
                                GenerationMode::Outpaint,
                            ] {
                                ui.selectable_value(
                                    &mut state.job.mode,
                                    mode,
                                    message(language, &format!("{mode:?}")),
                                );
                            }
                        });
                    ui.end_row();
                    ui.label(tr("Output format"));
                    ComboBox::from_id_salt("canvas-output")
                        .selected_text(format!("{:?}", state.job.output_format))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.job.output_format,
                                OutputFormat::Webp,
                                "WebP",
                            );
                            ui.selectable_value(
                                &mut state.job.output_format,
                                OutputFormat::Jpeg,
                                "JPEG",
                            );
                        });
                    ui.end_row();
                });
            ui.horizontal_wrapped(|ui| {
                for (label, width, height) in [
                    ("Square", 1024, 1024),
                    ("Portrait", 832, 1216),
                    ("Landscape", 1216, 832),
                ] {
                    if ui.button(tr(label)).clicked() {
                        state.set_aspect_ratio(width, height);
                    }
                }
                ui.add(
                    DragValue::new(&mut state.job.width)
                        .prefix("W ")
                        .range(1..=8192)
                        .fixed_decimals(0),
                );
                ui.add(
                    DragValue::new(&mut state.job.height)
                        .prefix("H ")
                        .range(1..=8192)
                        .fixed_decimals(0),
                );
            });
            if manual_settings {
                CollapsingHeader::new(tr("Advanced"))
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.label(tr("Base model"));
                        ui.add(
                            TextEdit::singleline(&mut state.job.base_model_id)
                                .desired_width(f32::INFINITY),
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                DragValue::new(&mut state.job.sampler.steps)
                                    .prefix("Steps ")
                                    .range(1..=500),
                            );
                            ui.add(
                                DragValue::new(&mut state.job.sampler.guidance_scale)
                                    .prefix("CFG ")
                                    .range(0.0..=50.0)
                                    .fixed_decimals(1),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.seed_input)
                                    .hint_text(tr("Seed"))
                                    .desired_width(144.0),
                            );
                        });
                        ui.columns(2, |columns| {
                            columns[0].add(
                                TextEdit::singleline(&mut state.job.sampler.sampler_name)
                                    .hint_text(tr("Sampler"))
                                    .desired_width(f32::INFINITY),
                            );
                            columns[1].add(
                                TextEdit::singleline(&mut state.job.sampler.scheduler)
                                    .hint_text(tr("Scheduler"))
                                    .desired_width(f32::INFINITY),
                            );
                        });
                    });
            }
            ui.horizontal(|ui| {
                ui.checkbox(&mut state.job.metadata, tr("Signed provenance metadata"));
                ComboBox::from_id_salt("canvas-policy")
                    .selected_text(message(language, &format!("{:?}", state.job.adult_context)))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.job.adult_context,
                            AdultContext::General,
                            tr("General"),
                        );
                        ui.selectable_value(
                            &mut state.job.adult_context,
                            AdultContext::Sexual,
                            tr("Restricted adult"),
                        );
                    });
            });
            ui.horizontal_wrapped(|ui| {
                if icon_text_button(ui, OrbIcon::Check, tr("Preview plan: image")).clicked() {
                    *action = Some(CanvasAction::Plan);
                }
                let running = jobs
                    .canvas
                    .progress
                    .as_ref()
                    .is_some_and(|progress| progress.is_running());
                if icon_text_button(ui, OrbIcon::Images, tr("Generate image")).clicked() && !running
                {
                    *action = Some(CanvasAction::Generate);
                }
            });
            if let Some(progress) = &jobs.canvas.progress {
                if job_progress_card(ui, language, progress, reduced_motion) {
                    jobs.cancel_canvas();
                }
            }
            if let Some(plan) = &state.last_canvas_plan {
                pill(
                    ui,
                    format!(
                        "{} · {} × {} · {} {}",
                        tr("Ready"),
                        plan.width,
                        plan.height,
                        tr("seed"),
                        plan.seed
                    ),
                );
                CollapsingHeader::new(tr("Details")).show(ui, |ui| {
                    ui.label(
                        RichText::new(plan.output_path("canvas-output").display().to_string())
                            .monospace()
                            .small()
                            .color(TEXT_SECONDARY),
                    );
                });
            }
        });
        show_card(&mut columns[1], |ui| {
            section_header(
                ui,
                tr("Output gallery"),
                Some(tr("Existing Canvas outputs and handoffs")),
            );
            crate::views::text_edit_row(
                ui,
                &mut state.gallery_input,
                tr("Generated image path"),
                |ui| {
                    if icon_text_button(ui, OrbIcon::Add, tr("Add output")).clicked() {
                        *action = Some(CanvasAction::Gallery);
                    }
                },
            );
            let height = ui.available_height().max(200.0);
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .max_height(height)
                .show(ui, |ui| {
                    if state.gallery.is_empty() && empty_state(
                    ui,
                    EmptyState::new(
                        OrbIcon::Images,
                        tr("No generated outputs"),
                        tr("Generate an image plan or add an existing output to start a gallery."),
                    )
                    .action(tr("Generate image")),
                ) {
                    *action = Some(CanvasAction::Plan);
                }
                    if !state.gallery.is_empty() {
                        let columns = (ui.available_width() / 176.0).floor().max(1.0) as usize;
                        Grid::new("canvas-output-gallery")
                            .num_columns(columns)
                            .spacing([SPACE_3, SPACE_3])
                            .show(ui, |ui| {
                                for (index, path) in state.gallery.iter().enumerate() {
                                    canvas_gallery_tile(
                                        ui, language, thumbnails, path, action, open,
                                    );
                                    if (index + 1) % columns == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                    }
                });
        });
    });
}

fn canvas_gallery_tile(
    ui: &mut egui::Ui,
    language: Language,
    thumbnails: &mut ThumbnailCache,
    path: &std::path::Path,
    action: &mut Option<CanvasAction>,
    open: &mut Option<std::path::PathBuf>,
) {
    let size = egui::vec2(160.0, 184.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let hovered = ui
        .ctx()
        .pointer_hover_pos()
        .is_some_and(|position| rect.contains(position));
    let mut tile = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    thumbnail_tile(
        &mut tile,
        language,
        thumbnails,
        path,
        egui::vec2(160.0, 112.0),
        false,
    );
    tile.label(
        RichText::new(path.file_name().unwrap_or_default().to_string_lossy())
            .small()
            .color(TEXT_SECONDARY),
    );
    if hovered {
        tile.horizontal(|ui| {
            if icon_button(ui, OrbIcon::Viewer, t(language, "Open in Viewer"), false).clicked() {
                *open = Some(path.to_path_buf());
            }
            if icon_button(ui, OrbIcon::Chat, t(language, "Send to Chat"), false).clicked() {
                *action = Some(CanvasAction::SendToChat(path.to_path_buf()));
            }
            if icon_button(
                ui,
                OrbIcon::Images,
                t(language, "Use as Canvas source"),
                false,
            )
            .clicked()
            {
                *action = Some(CanvasAction::UseAsSource(path.to_path_buf()));
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn forge(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    jobs: &mut JobsState,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
    action: &mut Option<ForgeAction>,
) {
    let tr = |text| t(language, text);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Image LoRA v2 training"),
            Some(tr(
                "Dataset checks, captions, likeness gates, and signatures",
            )),
        );
        let previous_mode = state.training.mode;
        Grid::new("forge-path-fields")
            .num_columns(2)
            .spacing([SPACE_3, SPACE_2])
            .show(ui, |ui| {
                ui.label(tr("Training mode"));
                ComboBox::from_id_salt("lora-training-mode")
                    .selected_text(t(language, state.training.mode.label()))
                    .show_ui(ui, |ui| {
                        for mode in [
                            LoraTrainingMode::New,
                            LoraTrainingMode::Continue,
                            LoraTrainingMode::Correct,
                            LoraTrainingMode::MakeCensored,
                            LoraTrainingMode::MakeUncensored,
                        ] {
                            ui.selectable_value(
                                &mut state.training.mode,
                                mode,
                                t(language, mode.label()),
                            );
                        }
                    });
                ui.end_row();
                if state.training.mode.requires_source() {
                    ui.label(tr("Source LoRA"));
                    crate::views::path_edit_row(
                        ui,
                        &mut state.training.source_lora,
                        tr("Existing LoRA .safetensors"),
                        |ui| {
                            if icon_text_button(ui, OrbIcon::Search, tr("Read source")).clicked() {
                                *action = Some(ForgeAction::InspectSource);
                            }
                        },
                    );
                    ui.end_row();
                }
                ui.label(tr("Dataset"));
                crate::views::path_edit_row(
                    ui,
                    &mut state.training.dataset_root,
                    tr("Dataset directory"),
                    |ui| {
                        ComboBox::from_id_salt("dataset-mode")
                            .selected_text(message(
                                language,
                                &format!("{:?}", state.training.dataset_mode),
                            ))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut state.training.dataset_mode,
                                    DatasetMode::Simple,
                                    tr("Simple"),
                                );
                                ui.selectable_value(
                                    &mut state.training.dataset_mode,
                                    DatasetMode::Expert,
                                    tr("Expert"),
                                );
                            });
                    },
                );
                ui.end_row();
                ui.label(tr("Output directory"));
                path_editor(ui, &mut state.training.output_directory);
                ui.end_row();
            });
        if let Some(selection) = drop_zone(
            ui,
            "forge-dataset-drop",
            language,
            tr("Drop a dataset folder"),
            tr("Drop a folder or an image; the first suitable item sets the dataset path"),
            DropTarget::Folder,
        ) {
            *action = Some(ForgeAction::DatasetDrop(selection));
        }
        if state.training.mode != previous_mode {
            state.training.set_mode(state.training.mode);
        }
        CollapsingHeader::new(tr("Details")).show(ui, |ui| {
            ui.label(
                RichText::new(state.training.resolved_output_path().display().to_string())
                    .monospace()
                    .small()
                    .color(TEXT_SECONDARY),
            );
        });
        match state.training.mode {
            LoraTrainingMode::New => {}
            LoraTrainingMode::Continue => {
                ui.label(tr(
                    "Loads the source adapter and trains additional steps at a lower learning rate.",
                ));
            }
            LoraTrainingMode::Correct => {
                ui.label(tr("Uses a small image-and-caption correction dataset."));
            }
            LoraTrainingMode::MakeCensored => {
                ui.label(tr("Trains the source adapter toward clothed outputs."));
            }
            LoraTrainingMode::MakeUncensored => {
                ui.label(tr(
                    "Requires a scanned image dataset and restricted-adult age checks.",
                ));
            }
        }
        state.sync_model_age_input();
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Model age"));
            let response = ui.add(
                TextEdit::singleline(&mut state.model_age_input)
                    .hint_text(tr("Not specified"))
                    .desired_width(80.0),
            );
            if response.changed() {
                state.update_model_age_from_input();
            }
            let input = state.model_age_input.trim();
            if !input.is_empty() && input.parse::<u8>().is_err() {
                ui.label(RichText::new(tr("Enter a number")).small().color(HONEY));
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
        if icon_text_button(ui, OrbIcon::Scan, tr("Scan + caption plan")).clicked() {
            *action = Some(ForgeAction::Scan);
        }
        if manual_settings {
            CollapsingHeader::new(tr("Advanced"))
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(tr("Base model"));
                        ui.label(RichText::new(state.training.base_model.model_id()).monospace());
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.add(
                            DragValue::new(&mut state.training.rank)
                                .prefix("Rank ")
                                .range(1..=1024),
                        );
                        ui.add(
                            DragValue::new(&mut state.training.grad_accum)
                                .prefix("Grad accum ")
                                .range(1..=1024),
                        );
                        ui.add(DragValue::new(&mut state.training.training_seed).prefix("Seed "));
                    });
                });
        }
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(
                &mut state.training.face_training_enabled,
                tr("Face training"),
            );
            ui.checkbox(
                &mut state.training.full_figure_enabled,
                tr("Full-figure training"),
            );
            ui.add(
                DragValue::new(&mut state.likeness.sface_similarity_threshold)
                    .prefix("SFace ≥ ")
                    .range(0.0..=1.0)
                    .fixed_decimals(2),
            );
            ui.add(
                DragValue::new(&mut state.likeness.full_figure_score_threshold)
                    .prefix("Figure ≥ ")
                    .range(0.0..=1.0)
                    .fixed_decimals(2),
            );
            let uncensored_without_dataset = state.training.mode
                == LoraTrainingMode::MakeUncensored
                && !state.has_forge_dataset();
            let validate_reason = uncensored_without_dataset.then_some(tr(
                "Select and scan a dataset with images to enable this action",
            ));
            if action_with_disabled_reason(
                ui,
                !uncensored_without_dataset,
                tr("Validate training"),
                validate_reason,
                |ui| primary_icon_text_button(ui, OrbIcon::Check, tr("Validate training")),
            )
            .clicked()
            {
                *action = Some(ForgeAction::ValidateTraining);
            }
            let running = jobs
                .lora
                .progress
                .as_ref()
                .is_some_and(|progress| progress.is_running());
            let training_error = state.training_validation_error();
            let start_reason = if running {
                Some(tr("LoRA training is already running").into())
            } else {
                training_error
                    .as_deref()
                    .map(|error| message(language, error))
            };
            if action_with_disabled_reason(
                ui,
                !running && training_error.is_none(),
                tr("Start training"),
                start_reason.as_deref(),
                |ui| primary_icon_text_button(ui, OrbIcon::Train, tr("Start training")),
            )
            .clicked()
            {
                *action = Some(ForgeAction::StartTraining);
            }
        });
        ui.label(message(language, &state.policy_summary()));
        ui.add_space(SPACE_2);
        section_header(ui, tr("Validation checklist"), None);
        validation_checklist(ui, language, &forge_validation_rows(state));
        if let Some(dataset) = &state.dataset {
            ui.horizontal_wrapped(|ui| {
                pill(ui, format!("{}: {}", tr("Images"), dataset.entries.len()));
                ui.label(format!(
                    "{}: {}",
                    tr("entries with technical issues"),
                    dataset.entries_with_issues().count()
                ));
                ui.label(format!(
                    "{}: {}",
                    tr("caption tasks"),
                    state
                        .captions
                        .as_ref()
                        .map(|queue| queue.len())
                        .unwrap_or(0)
                ));
            });
            if !dataset.entries.is_empty() {
                ui.add_space(SPACE_2);
                ScrollArea::horizontal()
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for entry in dataset.entries.iter().take(12) {
                                ui.vertical(|ui| {
                                    thumbnail_tile(
                                        ui,
                                        language,
                                        thumbnails,
                                        &entry.path,
                                        egui::vec2(96.0, 76.0),
                                        false,
                                    );
                                    ui.label(
                                        RichText::new(entry.relative_path.display().to_string())
                                            .small()
                                            .color(TEXT_SECONDARY),
                                    );
                                });
                            }
                        });
                    });
            }
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .max_height(160.0)
                .show(ui, |ui| {
                    for entry in dataset.entries_with_issues() {
                        ui.label(
                            RichText::new(format!(
                                "{} · {:?}",
                                entry.relative_path.display(),
                                entry.technical_issues
                            ))
                            .small()
                            .color(TEXT_SECONDARY),
                        );
                    }
                });
        }
        if let Some((caption, path)) = &state.incoming_caption {
            ui.label(format!("{}: {}", tr("Incoming caption"), path.display()));
            ui.label(caption);
        }
    });
    ui.add_space(SPACE_3);
    if training_dashboard(
        ui,
        language,
        tr("LoRA training dashboard"),
        jobs.lora.progress.as_ref(),
        &jobs.lora.telemetry,
        thumbnails,
        reduced_motion,
        true,
    ) {
        jobs.cancel_lora();
    }
    ui.add_space(SPACE_3);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Ed25519 signature & file integrity"),
            Some(tr("LoRA verification record v2")),
        );
        crate::views::text_edit_row(
            ui,
            &mut state.lora_record_path,
            tr("Record JSON path"),
            |ui| {
                if icon_text_button(ui, OrbIcon::Search, tr("Inspect record")).clicked() {
                    *action = Some(ForgeAction::LoadRecord);
                }
            },
        );
        crate::views::text_edit_row(
            ui,
            &mut state.trusted_public_key,
            tr("Trusted Ed25519 public key (hex)"),
            |ui| {
                if primary_icon_text_button(ui, OrbIcon::Check, tr("Verify signature")).clicked() {
                    *action = Some(ForgeAction::VerifySignature);
                }
            },
        );
        crate::views::text_edit_row(
            ui,
            &mut state.lora_file_path,
            tr("LoRA safetensors path"),
            |ui| {
                if primary_icon_text_button(ui, OrbIcon::Check, tr("Verify file hash")).clicked() {
                    *action = Some(ForgeAction::VerifyHash);
                }
            },
        );
        if let Some(record) = &state.lora_record {
            ui.horizontal_wrapped(|ui| {
                pill(ui, &record.schema);
                ui.label(format!(
                    "{} · {} {}",
                    record.base_model_id,
                    tr("trigger"),
                    record.subject_trigger
                ));
                if let Some(mode) = record.training_mode {
                    pill(ui, t(language, mode.label()));
                }
                ui.colored_label(
                    if record.real_person_permission_confirmed || !record.real_person {
                        SUCCESS
                    } else {
                        HONEY
                    },
                    format!(
                        "{}: {} · {}: {}",
                        tr("Real person"),
                        if record.real_person {
                            tr("yes")
                        } else {
                            tr("no")
                        },
                        tr("permission"),
                        if record.real_person_permission_confirmed {
                            tr("yes")
                        } else {
                            tr("no")
                        }
                    ),
                );
            });
        }
        if let Some(status) = &state.signature_status {
            ui.label(message(language, status));
        }
    });
}

fn forge_validation_rows(state: &ImagesViewState) -> Vec<ValidationRow> {
    meais_images::forge::forge_validation_rows(
        &state.training,
        &state.likeness,
        state.dataset.as_ref(),
        state.validation_attempted,
    )
}

enum CanvasAction {
    Plan,
    Generate,
    Gallery,
    UseAsSource(std::path::PathBuf),
    SendToChat(std::path::PathBuf),
}

enum ForgeAction {
    Scan,
    DatasetDrop(DropSelection),
    InspectSource,
    ValidateTraining,
    StartTraining,
    LoadRecord,
    VerifySignature,
    VerifyHash,
}

#[cfg(test)]
mod tests {
    use meais_images::forge::LoraTrainingConfig;

    use super::*;
    use crate::ui::ValidationStatus;

    #[test]
    fn checklist_is_pending_before_validation() {
        let state = ImagesViewState::default();
        let rows = forge_validation_rows(&state);
        assert!(rows
            .iter()
            .all(|row| row.status == ValidationStatus::Pending));
    }

    #[test]
    fn restricted_age_failure_has_the_existing_reason_and_a_fix_hint() {
        let mut state = ImagesViewState::default();
        state.training = LoraTrainingConfig {
            mode: LoraTrainingMode::MakeUncensored,
            dataset_root: "dataset".into(),
            output_directory: "output".into(),
            ..LoraTrainingConfig::default()
        };
        state.validation_attempted = true;
        state.training.model_age = Some(17);
        let rows = forge_validation_rows(&state);
        let policy = rows.last().expect("policy row");
        assert_eq!(policy.status, ValidationStatus::Fail);
        assert_eq!(
            policy.reason.as_deref(),
            Some("NSFW LoRA requires Model age 18 or more")
        );
        assert_eq!(
            policy.fix_hint.as_deref(),
            Some("Set Model age to 18 or more.")
        );
        assert!(state.training_validation_error().is_some());
    }

    #[test]
    fn validation_uses_the_shared_configuration_and_quality_checks() {
        let mut state = ImagesViewState::default();
        state.training = LoraTrainingConfig::new("dataset", "output");
        state.likeness.sface_similarity_threshold = 2.0;
        state.validation_attempted = true;
        let rows = forge_validation_rows(&state);
        assert_eq!(rows[0].status, ValidationStatus::Pass);
        assert_eq!(rows[1].status, ValidationStatus::Fail);
        assert!(rows[1]
            .fix_hint
            .as_deref()
            .is_some_and(|hint| hint.contains("zero and one")));
    }
}
