use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use egui::{CollapsingHeader, ComboBox, DragValue, RichText, ScrollArea, Slider, Stroke, TextEdit};
use meais_books::audiobook::voices::VoiceProfile;
use meais_chat_engine::CrossTabCommand;
use meais_core::MeaisPaths;
use meais_images::canvas::aliases::{lora_trigger_token, CanvasLoraAliasState};
use meais_images::canvas::{GenerationMode, OutputFormat};
use meais_images::forge::{BaseModelKind, DatasetMode, LoraTrainingMode, TRAINING_RESOLUTIONS};
use meais_images::policy::AdultContext;
use meais_images::QualityPreset;
use meais_viewer::handoff::ViewerHandoff;

use crate::i18n::{message, t, Language};
use crate::icons::{icon_button, icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::{CrossTabQueue, ImagesViewState, LoraStudioTab, VoiceTrainingState};
use crate::theme::{
    page_header, pill, section_header, show_card, CANVAS, ERROR, HONEY, HONEY_HOVER, SPACE_2,
    SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};
use crate::ui::{
    action_with_disabled_reason, drop_notice, drop_zone, empty_state, job_progress_card,
    thumbnail_tile, training_dashboard, DropSelection, DropTarget, EmptyState, ThumbnailCache,
    ValidationRow, ValidationStatus,
};
use crate::views::{native_pick_folder, notice, path_edit_row};

#[derive(Default)]
pub struct LoraStudioOutput {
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
    nsfw_enabled: bool,
) -> Option<CrossTabCommand> {
    state.set_nsfw_enabled(nsfw_enabled);
    state.poll_prompt_improvement();
    if state.is_prompt_improving() {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(100));
    }
    let mut action = None;
    let mut open_in_viewer = None;
    page_header(
        ui,
        t(language, "Generate images"),
        Some(t(
            language,
            "Create images from text — quality and LoRA are ready by default",
        )),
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
        nsfw_enabled,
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
pub fn show_lora_studio(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    voices: &mut VoiceTrainingState,
    jobs: &mut JobsState,
    paths: &MeaisPaths,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
    runtime: &tokio::runtime::Runtime,
    nsfw_enabled: bool,
) -> LoraStudioOutput {
    state.set_nsfw_enabled(nsfw_enabled);
    let mut output = LoraStudioOutput::default();
    let (title, subtitle) = match state.lora_studio_tab {
        LoraStudioTab::Image => (
            t(language, "Image LoRA"),
            t(
                language,
                "Character, style and merger tools with optimal defaults",
            ),
        ),
        LoraStudioTab::Voice => (
            t(language, "Voice LoRA"),
            t(language, "Voice preparation and adapter training"),
        ),
    };
    page_header(ui, title, Some(subtitle));
    ui.add_space(SPACE_3);
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut state.lora_studio_tab,
            LoraStudioTab::Image,
            t(language, "Image LoRA"),
        );
        ui.selectable_value(
            &mut state.lora_studio_tab,
            LoraStudioTab::Voice,
            t(language, "Voice LoRA"),
        );
    });
    ui.add_space(SPACE_3);
    match state.lora_studio_tab {
        LoraStudioTab::Image => {
            state.ensure_lora_studio_storage_for_mode(paths);
            if let Some(job) = state.poll_individual_lora_training(paths) {
                jobs.start_lora(job);
            }
            let mut action = None;
            lora_studio(
                ui,
                language,
                state,
                jobs,
                paths,
                thumbnails,
                manual_settings,
                reduced_motion,
                &mut action,
            );
            if let Some(action) = super::lora_merge::show(ui, language, state, paths) {
                super::lora_merge::run_action(action, state, paths, runtime);
            }
            notice(ui, language, &state.notice);
            if let Some(action) = action {
                match action {
                    LoraStudioAction::Scan => state.scan_lora_studio_dataset(),
                    LoraStudioAction::DatasetDrop(selection) => {
                        let notice =
                            drop_notice(language, &selection, t(language, "dataset folder"));
                        if let Some(path) = selection.path {
                            state.set_photos_for_training_dir(path);
                            state.scan_lora_studio_dataset();
                        }
                        if let Some(outcome) = state.notice.take() {
                            state.notice = Some(format!("{notice} · {outcome}"));
                        } else {
                            state.notice = Some(notice);
                        }
                    }
                    LoraStudioAction::InspectSource => state.inspect_training_source(),
                    LoraStudioAction::ValidateTraining => state.validate_training(),
                    LoraStudioAction::PrepareDataset => {
                        state.start_managed_dataset_preparation(paths, runtime, true);
                    }
                    LoraStudioAction::StartTraining => {
                        if let Some(job) =
                            state.start_individual_lora_training(paths, runtime, manual_settings)
                        {
                            jobs.start_lora(job);
                        }
                    }
                    LoraStudioAction::LoadRecord => state.load_lora_record(),
                    LoraStudioAction::VerifySignature => state.verify_lora_signature(),
                    LoraStudioAction::VerifyHash => state.verify_lora_hash(),
                }
            }
        }
        LoraStudioTab::Voice => {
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

fn primary_action_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).color(CANVAS).strong().size(16.0))
            .fill(HONEY)
            .stroke(Stroke::new(1.0, HONEY_HOVER))
            .min_size(egui::vec2(200.0, 44.0)),
    )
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
    nsfw_enabled: bool,
    action: &mut Option<CanvasAction>,
    open: &mut Option<PathBuf>,
) {
    let tr = |text| t(language, text);
    state.ensure_lora_library_loaded();
    ui.columns(2, |columns| {
        show_card(&mut columns[0], |ui| {
            section_header(
                ui,
                tr("Image prompt"),
                Some(state.job.base_model_id.as_str()),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Prompt")).strong().color(TEXT_PRIMARY));
                if icon_text_button(ui, OrbIcon::Rename, tr("Improve prompt")).clicked() {
                    let russian = state.enhance_target_lang.trim().eq_ignore_ascii_case("ru")
                        || language == Language::Russian;
                    if state.enhance_with_llm {
                        match MeaisPaths::resolve() {
                            Ok(paths) => {
                                state.start_prompt_improvement(paths, nsfw_enabled, russian);
                            }
                            Err(error) => {
                                state.notice = Some(format!(
                                    "Local LLM is unavailable ({error}); choose local polish or check MEAIS model settings"
                                ));
                            }
                        }
                    } else {
                        state.improve_canvas_prompt(russian);
                    }
                }
                if state.is_prompt_improving() {
                    ui.spinner();
                }
                ui.checkbox(&mut state.enhance_with_llm, "LLM");
                if state.enhance_with_llm {
                    ComboBox::from_id_salt("canvas-enhance-target-lang")
                        .selected_text(state.enhance_target_lang.as_str())
                        .show_ui(ui, |ui| {
                            for lang in ["en", "ru", "ja", "de", "es", "fr", "zh"] {
                                ui.selectable_value(
                                    &mut state.enhance_target_lang,
                                    lang.to_owned(),
                                    lang,
                                );
                            }
                        });
                }
                if state.prompt_improved && !state.job.prompt.trim().is_empty() {
                    ui.colored_label(SUCCESS, tr("Improved"));
                }
            });
            if ui
                .add(
                    TextEdit::multiline(&mut state.job.prompt)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                )
                .changed()
            {
                state.prompt_improved = false;
            }
            ui.label(RichText::new(tr("Negative prompt")).color(TEXT_SECONDARY));
            ui.add(
                TextEdit::multiline(&mut state.job.negative_prompt)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );

            ui.add_space(SPACE_2);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Quality")).strong().color(TEXT_PRIMARY));
                let previous = state.canvas_quality;
                ComboBox::from_id_salt("canvas-quality")
                    .selected_text(t(language, state.canvas_quality.label()))
                    .show_ui(ui, |ui| {
                        for preset in QualityPreset::ALL {
                            ui.selectable_value(
                                &mut state.canvas_quality,
                                preset,
                                t(language, preset.label()),
                            );
                        }
                    });
                if state.canvas_quality != previous {
                    state.apply_canvas_quality(state.canvas_quality);
                }
            });

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Aspect ratio")).color(TEXT_PRIMARY));
                for (label, width, height) in [
                    ("Square", 1024, 1024),
                    ("Portrait", 832, 1216),
                    ("Landscape", 1216, 832),
                ] {
                    if ui.button(tr(label)).clicked() {
                        state.set_aspect_ratio(width, height);
                    }
                }
            });

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Generation mode")).color(TEXT_PRIMARY));
                ComboBox::from_id_salt("canvas-mode")
                    .selected_text(canvas_mode_label(language, state.job.mode))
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
                                canvas_mode_label(language, mode),
                            );
                        }
                    });
                ui.label(RichText::new(tr("Output format")).color(TEXT_PRIMARY));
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
            });

            ui.add_space(SPACE_2);
            ui.label(
                RichText::new(tr("LoRA (optional)"))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            let choices = state.canvas_lora_choices();
            let selected = state.selected_canvas_lora();
            let selected_label = selected
                .as_ref()
                .and_then(|id| {
                    choices
                        .iter()
                        .find(|(choice_id, _)| choice_id == id)
                        .map(|(_, label)| label.clone())
                })
                .unwrap_or_else(|| tr("None").to_owned());
            ui.horizontal_wrapped(|ui| {
                ComboBox::from_id_salt("canvas-lora-picker")
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(selected.is_none(), tr("None"))
                            .clicked()
                        {
                            state.select_canvas_lora(None);
                        }
                        for (model_id, label) in &choices {
                            if ui
                                .selectable_label(
                                    selected.as_deref() == Some(model_id.as_str()),
                                    label,
                                )
                                .clicked()
                            {
                                state.select_canvas_lora(Some(model_id.as_str()));
                            }
                        }
                    });
                if icon_text_button(ui, OrbIcon::Refresh, tr("Refresh")).clicked() {
                    state.reload_lora_library();
                }
            });
            if state.job.loras.is_empty() && choices.is_empty() {
                ui.label(
                    RichText::new(tr(
                        "No LoRAs found yet — trained LoRAs appear here automatically",
                    ))
                    .small()
                    .color(TEXT_SECONDARY),
                );
            }
            if let Some(entry) = state.job.loras.first_mut() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(tr("LoRA strength")).color(TEXT_PRIMARY));
                    ui.add(Slider::new(&mut entry.strength, 0.0..=2.0).fixed_decimals(2));
                });
                if let Some(description) = state
                    .lora_library
                    .iter()
                    .find(|item| item.model_id == entry.model_id)
                    .and_then(|item| item.description.as_deref())
                    .filter(|value| !value.is_empty())
                {
                    ui.label(RichText::new(description).small().color(TEXT_SECONDARY));
                }
            }

            let _ = base_lora_underlay(
                ui,
                language,
                state.job.nsfw_enabled,
                &state.lora_library,
                &mut state.job.base_lora_path,
                &mut state.job.base_lora_scale,
            );
            canvas_lora_alias_editor(ui, language, state, &choices);

            if manual_settings {
                CollapsingHeader::new(tr("Advanced"))
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.label(RichText::new(tr("Base model")).color(TEXT_PRIMARY));
                        ui.add(
                            TextEdit::singleline(&mut state.job.base_model_id)
                                .desired_width(f32::INFINITY),
                        );
                        ui.horizontal_wrapped(|ui| {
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
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                TextEdit::singleline(&mut state.job.sampler.sampler_name)
                                    .hint_text(tr("Sampler"))
                                    .desired_width(180.0),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.job.sampler.scheduler)
                                    .hint_text(tr("Scheduler"))
                                    .desired_width(180.0),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(
                                &mut state.job.metadata,
                                RichText::new(tr("Signed provenance metadata")).color(TEXT_PRIMARY),
                            );
                            ComboBox::from_id_salt("canvas-policy")
                                .selected_text(message(
                                    language,
                                    &format!("{:?}", state.job.adult_context),
                                ))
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
                            if let Some(precision) = state
                                .job
                                .parameters
                                .get("precision")
                                .and_then(|value| value.as_str())
                            {
                                pill(ui, format!("{}: {}", tr("Precision"), precision));
                            }
                        });
                    });
            }

            ui.add_space(SPACE_2);
            ui.horizontal_wrapped(|ui| {
                let running = jobs
                    .canvas
                    .progress
                    .as_ref()
                    .is_some_and(|progress| progress.is_running());
                if action_with_disabled_reason(
                    ui,
                    !running,
                    tr("Generate"),
                    running.then(|| tr("Image generation is already running")),
                    |ui| primary_action_button(ui, tr("Generate")),
                )
                .clicked()
                {
                    *action = Some(CanvasAction::Generate);
                }
                if manual_settings
                    && icon_text_button(ui, OrbIcon::Check, tr("Preview plan: image")).clicked()
                {
                    *action = Some(CanvasAction::Plan);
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
            CollapsingHeader::new(tr("Add output")).show(ui, |ui| {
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
            });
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
                        egui::Grid::new("canvas-output-gallery")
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

fn canvas_lora_alias_editor(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    choices: &[(String, String)],
) {
    if state.job.loras.is_empty() && state.job.base_lora_path.is_none() {
        return;
    }
    let mut attachments = state
        .job
        .loras
        .iter()
        .map(|lora| {
            let name = state
                .lora_library
                .iter()
                .find(|item| item.model_id == lora.model_id)
                .map(|item| item.name.clone())
                .or_else(|| {
                    choices
                        .iter()
                        .find(|(id, _)| id == &lora.model_id)
                        .and_then(|(_, label)| {
                            label.rsplit_once(" [").map(|(name, _)| name.to_owned())
                        })
                })
                .unwrap_or_else(|| lora.model_id.clone());
            (format!("lora:{}", lora.model_id), name)
        })
        .collect::<Vec<_>>();
    if let Some(path) = state.job.base_lora_path.clone() {
        let name = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("compact-nsfw-base")
            .to_owned();
        attachments.push((format!("base:{}", path.display()), name));
    }

    // `ImagesViewState` belongs to the shared training state file. Keep this
    // generation-only editor separate without coupling it to training sessions.
    type SharedAliases = Arc<Mutex<CanvasLoraAliasState>>;
    let aliases = ui.data_mut(|data| {
        data.get_temp_mut_or_default::<SharedAliases>(egui::Id::unique("canvas-lora-alias-state"))
            .clone()
    });
    let mut aliases = aliases
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    aliases.reconcile(&attachments);
    let selections = attachments
        .iter()
        .map(|(key, name)| {
            (
                key.clone(),
                name.clone(),
                aliases.get(key).unwrap_or("lora").to_owned(),
            )
        })
        .collect::<Vec<_>>();
    ui.add_space(SPACE_2);
    ui.label(
        RichText::new(t(language, "LoRA aliases"))
            .strong()
            .color(TEXT_PRIMARY),
    );
    ui.label(
        RichText::new(t(
            language,
            "Click @alias to insert it into the prompt; it expands to the trigger when generated",
        ))
        .small()
        .color(TEXT_SECONDARY),
    );
    for (key, name, alias) in selections {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(name).small().color(TEXT_SECONDARY));
            let mut edited = alias.clone();
            let response = ui.add(TextEdit::singleline(&mut edited).desired_width(112.0));
            if response.changed() {
                aliases.set_alias(&key, &edited);
            }
            let insertion = aliases.get(&key).unwrap_or(&alias).to_owned();
            let display = format!("@{insertion}");
            if ui
                .small_button(&display)
                .on_hover_text(t(language, "Insert alias into prompt"))
                .clicked()
            {
                if !state.job.prompt.is_empty() && !state.job.prompt.ends_with(char::is_whitespace)
                {
                    state.job.prompt.push(' ');
                }
                state.job.prompt.push('@');
                state.job.prompt.push_str(&insertion);
                state.job.prompt.push(' ');
            }
        });
    }
    aliases.reconcile(&attachments);
    for lora in &mut state.job.loras {
        let key = format!("lora:{}", lora.model_id);
        lora.alias = aliases.get(&key).unwrap_or_default().to_owned();
        if lora
            .trigger_word
            .as_deref()
            .is_none_or(|trigger| trigger.trim().is_empty())
        {
            lora.trigger_word = state
                .lora_library
                .iter()
                .find(|item| item.model_id == lora.model_id)
                .and_then(|item| item.path.as_deref())
                .and_then(lora_trigger_token);
        }
    }
    if let Some(path) = &state.job.base_lora_path {
        let key = format!("base:{}", path.display());
        state.job.base_lora_alias = aliases.get(&key).unwrap_or_default().to_owned();
        if state
            .job
            .base_lora_trigger
            .as_deref()
            .is_none_or(|trigger| trigger.trim().is_empty())
        {
            state.job.base_lora_trigger = lora_trigger_token(path);
        }
    } else {
        state.job.base_lora_alias.clear();
        state.job.base_lora_trigger = None;
    }
}

fn base_lora_underlay(
    ui: &mut egui::Ui,
    language: Language,
    nsfw_enabled: bool,
    library: &[meais_images::forge::LoraLibraryEntry],
    path: &mut Option<PathBuf>,
    scale: &mut Option<f32>,
) -> Option<bool> {
    let mut toggle = None;
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), 112.0),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            if !nsfw_enabled {
                ui.add_space(SPACE_2);
                ui.label(
                    RichText::new(t(language, "SFW base · compact NSFW underlay is hidden"))
                        .small()
                        .color(TEXT_SECONDARY),
                );
                return;
            }
            let preset = meais_images::forge::z_image_turbo_nsfw_base_lora_preset();
            ui.label(
                RichText::new(format!(
                    "{} · ~{} MB · {}",
                    preset.name, preset.approximate_size_mb, preset.license
                ))
                .small()
                .color(TEXT_SECONDARY),
            );
            let mut selected = path.is_some();
            if ui
                .checkbox(
                    &mut selected,
                    RichText::new(t(language, "Use compact base NSFW LoRA underlay"))
                        .color(TEXT_PRIMARY),
                )
                .changed()
            {
                toggle = Some(selected);
                if !selected {
                    *path = None;
                    *scale = None;
                }
            }
            if selected {
                let mut value = path
                    .as_ref()
                    .map(|path| path.to_string_lossy().into_owned())
                    .unwrap_or_default();
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add(
                            TextEdit::singleline(&mut value)
                                .hint_text(t(language, "Local .safetensors underlay"))
                                .desired_width(240.0),
                        )
                        .changed()
                    {
                        *path = (!value.trim().is_empty()).then(|| PathBuf::from(value.trim()));
                    }
                    if icon_text_button(ui, OrbIcon::Folder, t(language, "Choose local file..."))
                        .clicked()
                    {
                        let initial = path.clone().unwrap_or_else(|| {
                            meais_images::forge::standard_lora_dir().join(preset.id)
                        });
                        if let Some(chosen) = crate::views::native_pick_file(
                            &initial,
                            t(language, "Choose base LoRA..."),
                        ) {
                            *path = Some(chosen);
                        }
                    }
                });
                if let Some(local) = library
                    .iter()
                    .find(|entry| entry.model_id == preset.id)
                    .and_then(|entry| entry.path.clone())
                {
                    if ui
                        .link(t(language, "Use installed compact preset"))
                        .clicked()
                    {
                        *path = Some(local);
                    }
                }
                let mut value = scale.unwrap_or(preset.default_scale);
                if ui
                    .add(
                        DragValue::new(&mut value)
                            .range(0.0..=2.0)
                            .speed(0.05)
                            .prefix(t(language, "Scale ")),
                    )
                    .changed()
                {
                    *scale = Some(value);
                }
            }
        },
    );
    toggle
}

fn canvas_mode_label(language: Language, mode: GenerationMode) -> &'static str {
    match mode {
        GenerationMode::TextToImage => t(language, "Text to image"),
        GenerationMode::Img2Img => t(language, "Image to image"),
        GenerationMode::Inpaint => t(language, "Inpaint"),
        GenerationMode::RegionRefine => t(language, "Region refine"),
        GenerationMode::Restyle => t(language, "Restyle"),
        GenerationMode::Outpaint => t(language, "Outpaint"),
    }
}

fn canvas_gallery_tile(
    ui: &mut egui::Ui,
    language: Language,
    thumbnails: &mut ThumbnailCache,
    path: &Path,
    action: &mut Option<CanvasAction>,
    open: &mut Option<PathBuf>,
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
        tile.horizontal_wrapped(|ui| {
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
fn lora_studio(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ImagesViewState,
    jobs: &mut JobsState,
    _paths: &MeaisPaths,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
    action: &mut Option<LoraStudioAction>,
) {
    let tr = |text| t(language, text);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Individual LoRA"),
            Some(tr("Name, images and quality — the rest is automatic")),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(tr("Training mode")).color(TEXT_PRIMARY));
            let previous_mode = state.training.mode;
            ComboBox::from_id_salt("lora-training-mode")
                .selected_text(
                    RichText::new(t(language, state.training.mode.label())).color(TEXT_PRIMARY),
                )
                .show_ui(ui, |ui| {
                    for mode in [
                        LoraTrainingMode::New,
                        LoraTrainingMode::Continue,
                        LoraTrainingMode::Correct,
                        LoraTrainingMode::MakeCensored,
                        LoraTrainingMode::MakeUncensored,
                    ]
                    .into_iter()
                    .filter(|mode| {
                        state.training.nsfw_enabled || *mode != LoraTrainingMode::MakeUncensored
                    }) {
                        ui.selectable_value(
                            &mut state.training.mode,
                            mode,
                            RichText::new(t(language, mode.label())).color(TEXT_PRIMARY),
                        );
                    }
                });
            if state.training.mode != previous_mode {
                state.training.set_mode(state.training.mode);
                state.apply_lora_studio_quality(state.lora_studio_quality);
                state.sync_training_base_lora_underlay();
            }
        });

        ui.label(RichText::new(tr("LoRA name")).strong().color(TEXT_PRIMARY));
        ui.add(
            TextEdit::singleline(&mut state.lora_name)
                .hint_text(tr("Model name"))
                .desired_width(f32::INFINITY),
        );
        ui.label(RichText::new(tr("Description / notes")).color(TEXT_PRIMARY));
        ui.add(
            TextEdit::multiline(&mut state.lora_description)
                .desired_rows(2)
                .hint_text(tr("Style, character, trigger words or notes"))
                .desired_width(f32::INFINITY),
        );
        state.sync_lora_studio_identity();

        if state.training.mode.requires_source() {
            ui.label(RichText::new(tr("Source LoRA")).color(TEXT_PRIMARY));
            let mut text = state.training.source_lora.to_string_lossy().into_owned();
            if ui
                .add(TextEdit::singleline(&mut text).desired_width(f32::INFINITY))
                .changed()
            {
                state.training.source_lora = PathBuf::from(text);
            }
            ui.horizontal_wrapped(|ui| {
                if icon_text_button(ui, OrbIcon::Search, tr("Read source")).clicked() {
                    *action = Some(LoraStudioAction::InspectSource);
                }
            });
        }

        ui.add_space(SPACE_2);
        ui.label(
            RichText::new(tr("Images for training"))
                .strong()
                .color(TEXT_PRIMARY),
        );
        if let Some(selection) = drop_zone(
            ui,
            "lora-studio-dataset-drop",
            language,
            tr("Drop a dataset folder"),
            tr("Drop a folder or an image; the first suitable item sets the dataset path"),
            DropTarget::Folder,
        ) {
            *action = Some(LoraStudioAction::DatasetDrop(selection));
        }
        let mut folder_path = state.photos_input_dir();
        let initial_folder = folder_path.clone();
        let mut picked_folder = None;
        let folder_response =
            path_edit_row(ui, &mut folder_path, tr("Images for training"), |ui| {
                if ui.button(tr("Choose folder...")).clicked() {
                    picked_folder = native_pick_folder(&initial_folder);
                }
            });
        if let Some(dir) = picked_folder {
            state.set_photos_for_training_dir(dir);
        } else if folder_response.changed() {
            state.set_photos_for_training_dir(folder_path);
        }
        if manual_settings && !state.photos_input_dir().as_os_str().is_empty() {
            ui.label(
                RichText::new(
                    if ImagesViewState::dataset_has_captions(&state.photos_input_dir()) {
                        tr("Folder already contains captions — ready to train directly")
                    } else {
                        tr("Folder will be filtered and captioned automatically")
                    },
                )
                .small()
                .color(TEXT_SECONDARY),
            );
        }

        super::auto_dataset::show_preparation_status(ui, language, state, manual_settings);

        match state.training.mode {
            LoraTrainingMode::New => {}
            LoraTrainingMode::Continue => {
                ui.label(
                    RichText::new(tr(
                        "Loads the source adapter and trains additional steps at a lower learning rate.",
                    ))
                    .color(TEXT_SECONDARY),
                );
            }
            LoraTrainingMode::Correct => {
                ui.label(
                    RichText::new(tr("Uses a small image-and-caption correction dataset."))
                        .color(TEXT_SECONDARY),
                );
            }
            LoraTrainingMode::MakeCensored => {
                ui.label(
                    RichText::new(tr("Trains the source adapter toward clothed outputs."))
                        .color(TEXT_SECONDARY),
                );
            }
            LoraTrainingMode::MakeUncensored => {
                ui.label(
                    RichText::new(tr(
                        "Requires a scanned image dataset and restricted-adult age checks.",
                    ))
                    .color(TEXT_SECONDARY),
                );
            }
        }

        if manual_settings {
            ui.add_space(SPACE_2);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Quality")).strong().color(TEXT_PRIMARY));
                let previous = state.lora_studio_quality;
                ComboBox::from_id_salt("lora-studio-quality")
                    .selected_text(t(language, state.lora_studio_quality.label()))
                    .show_ui(ui, |ui| {
                        for preset in QualityPreset::ALL {
                            ui.selectable_value(
                                &mut state.lora_studio_quality,
                                preset,
                                t(language, preset.label()),
                            );
                        }
                    });
                if state.lora_studio_quality != previous {
                    state.apply_lora_studio_quality(state.lora_studio_quality);
                }
            });
        }

        state.sync_model_age_input();
        let show_model_age = manual_settings
            || state.training.mode == LoraTrainingMode::MakeUncensored
            || (state.training.nsfw_enabled && state.training.adult_context.is_sexual());
        if show_model_age {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Model age")).color(TEXT_PRIMARY));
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
        }

        if state.training.nsfw_enabled {
            ui.add_space(SPACE_2);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr("Adult content context")).color(TEXT_PRIMARY));
                let selected_label = if state.training.adult_context.is_sexual() {
                    tr("Restricted adult")
                } else {
                    tr("General")
                };
                ComboBox::from_id_salt("lora-studio-adult-context")
                    .selected_text(RichText::new(selected_label).color(TEXT_PRIMARY))
                    .show_ui(ui, |ui| {
                        for (context, label) in [
                            (AdultContext::General, tr("General")),
                            (AdultContext::Sexual, tr("Restricted adult")),
                        ] {
                            if ui
                                .selectable_label(
                                    state.training.adult_context == context,
                                    RichText::new(label).color(TEXT_PRIMARY),
                                )
                                .clicked()
                            {
                                state.training.adult_context = context;
                                state.training.content_rating =
                                    state.training.resolved_content_rating();
                            }
                        }
                    });
            });
            if let Some(selected) = base_lora_underlay(
                ui,
                language,
                state.training.nsfw_enabled,
                &state.lora_library,
                &mut state.training.base_lora_path,
                &mut state.training.base_lora_scale,
            ) {
                state.set_training_base_lora_selected(selected);
            }
        }

        if manual_settings {
            ui.add_space(SPACE_2);
            ui.group(|ui| {
                ui.label(
                    RichText::new(tr("Expert settings"))
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(tr("Trigger token")).color(TEXT_PRIMARY));
                    let trigger_hint = ImagesViewState::derive_trigger_token(&state.lora_name);
                    ui.add(
                        TextEdit::singleline(&mut state.auto_dataset.trigger_token)
                            .hint_text(trigger_hint)
                            .desired_width(220.0),
                    );
                    ui.label(RichText::new(tr("Resolution")).color(TEXT_PRIMARY));
                    let selected_resolution = state.training.resolved_resolution();
                    ComboBox::from_id_salt("lora-studio-resolution")
                        .selected_text(format!("{selected_resolution} × {selected_resolution}"))
                        .show_ui(ui, |ui| {
                            for resolution in TRAINING_RESOLUTIONS {
                                if ui
                                    .selectable_label(
                                        selected_resolution == resolution,
                                        RichText::new(format!("{resolution} × {resolution}"))
                                            .color(TEXT_PRIMARY),
                                    )
                                    .clicked()
                                {
                                    state.training.resolution = Some(resolution);
                                    state.auto_dataset.resolution = resolution;
                                }
                            }
                        });
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(
                        &mut state.auto_dataset.blur_filter_enabled,
                        tr("Filter blurry images"),
                    );
                    if state.auto_dataset.blur_filter_enabled {
                        ui.label(RichText::new(tr("Blur threshold")).color(TEXT_PRIMARY));
                        ui.add(
                            egui::Slider::new(&mut state.auto_dataset.blur_threshold, 10.0..=400.0)
                                .fixed_decimals(0),
                        );
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    let can_prepare = !state.auto_dataset_running()
                        && !state.photos_input_dir().as_os_str().is_empty();
                    if ui
                        .add_enabled(
                            can_prepare,
                            egui::Button::new(
                                RichText::new(tr("Prepare Dataset"))
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            ),
                        )
                        .clicked()
                    {
                        *action = Some(LoraStudioAction::PrepareDataset);
                    }
                    if !state.photos_input_dir().as_os_str().is_empty()
                        && icon_text_button(ui, OrbIcon::Scan, tr("Scan")).clicked()
                    {
                        *action = Some(LoraStudioAction::Scan);
                    }
                });
            });

            CollapsingHeader::new(tr("Advanced"))
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(tr("Base model")).color(TEXT_PRIMARY));
                        ComboBox::from_id_salt("lora-studio-base-model")
                            .selected_text(state.training.base_model.model_id().to_owned())
                            .show_ui(ui, |ui| {
                                for model_id in
                                    ["z-image-turbo-bf16-16gb", "z-image-turbo", "z-image"]
                                {
                                    if ui
                                        .selectable_label(
                                            state.training.base_model.model_id() == model_id,
                                            model_id,
                                        )
                                        .clicked()
                                    {
                                        if let Ok(kind) = BaseModelKind::custom(model_id) {
                                            state.training.base_model = kind;
                                        }
                                    }
                                }
                            });
                        ui.label(
                            RichText::new(state.training.base_model.model_id())
                                .monospace()
                                .small()
                                .color(TEXT_SECONDARY),
                        );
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
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(tr("Dataset")).color(TEXT_PRIMARY));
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
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(
                            &mut state.training.face_training_enabled,
                            RichText::new(tr("Face training")).color(TEXT_PRIMARY),
                        );
                        ui.checkbox(
                            &mut state.training.full_figure_enabled,
                            RichText::new(tr("Full-figure training")).color(TEXT_PRIMARY),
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
                    });
                    ui.label(
                        RichText::new(message(language, &state.policy_summary()))
                            .small()
                            .color(TEXT_SECONDARY),
                    );
                    let uncensored_without_dataset = state.training.mode
                        == LoraTrainingMode::MakeUncensored
                        && !state.has_lora_studio_dataset();
                    let validate_reason = uncensored_without_dataset.then_some(tr(
                        "Select and scan a dataset with images to enable this action",
                    ));
                    ui.horizontal_wrapped(|ui| {
                        if action_with_disabled_reason(
                            ui,
                            !uncensored_without_dataset,
                            tr("Validate training"),
                            validate_reason,
                            |ui| icon_text_button(ui, OrbIcon::Check, tr("Validate training")),
                        )
                        .clicked()
                        {
                            *action = Some(LoraStudioAction::ValidateTraining);
                        }
                    });
                });
        }

        ui.add_space(SPACE_2);
        ui.horizontal_wrapped(|ui| {
            let running = jobs
                .lora
                .progress
                .as_ref()
                .is_some_and(|progress| progress.is_running());
            let preparing = state.auto_dataset_running();
            let training_error = state.training_validation_error();
            let start_reason = if running {
                Some(tr("LoRA training is already running").into())
            } else if preparing {
                Some(tr("Preparing dataset…").into())
            } else {
                training_error
                    .as_deref()
                    .map(|error| message(language, error))
            };
            if action_with_disabled_reason(
                ui,
                !running && !preparing && training_error.is_none(),
                tr("Train"),
                start_reason.as_deref(),
                |ui| primary_action_button(ui, tr("Train")),
            )
            .clicked()
            {
                *action = Some(LoraStudioAction::StartTraining);
            }
        });

        if manual_settings {
            ui.add_space(SPACE_2);
            section_header(ui, tr("Validation checklist"), None);
            lora_studio_checklist(
                ui,
                language,
                &lora_studio_validation_rows(state),
                manual_settings,
            );
        }

        if let Some(dataset) = state.dataset.as_ref().filter(|_| manual_settings) {
            ui.horizontal_wrapped(|ui| {
                pill(ui, format!("{}: {}", tr("Images"), dataset.entries.len()));
                if manual_settings {
                    ui.label(
                        RichText::new(format!(
                            "{}: {}",
                            tr("entries with technical issues"),
                            dataset.entries_with_issues().count()
                        ))
                        .color(TEXT_SECONDARY),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{}: {}",
                            tr("caption tasks"),
                            state
                                .captions
                                .as_ref()
                                .map(|queue| queue.len())
                                .unwrap_or(0)
                        ))
                        .color(TEXT_SECONDARY),
                    );
                }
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
            if manual_settings {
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
        }
        if let Some((caption, path)) = &state.incoming_caption {
            ui.label(
                RichText::new(format!("{}: {}", tr("Incoming caption"), path.display()))
                    .color(TEXT_PRIMARY),
            );
            ui.label(RichText::new(caption).color(TEXT_SECONDARY));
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
    if manual_settings {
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
                        *action = Some(LoraStudioAction::LoadRecord);
                    }
                },
            );
            crate::views::text_edit_row(
                ui,
                &mut state.trusted_public_key,
                tr("Trusted Ed25519 public key (hex)"),
                |ui| {
                    if primary_icon_text_button(ui, OrbIcon::Check, tr("Verify signature"))
                        .clicked()
                    {
                        *action = Some(LoraStudioAction::VerifySignature);
                    }
                },
            );
            crate::views::text_edit_row(
                ui,
                &mut state.lora_file_path,
                tr("LoRA safetensors path"),
                |ui| {
                    if primary_icon_text_button(ui, OrbIcon::Check, tr("Verify file hash"))
                        .clicked()
                    {
                        *action = Some(LoraStudioAction::VerifyHash);
                    }
                },
            );
            if let Some(record) = &state.lora_record {
                ui.horizontal_wrapped(|ui| {
                    pill(ui, &record.schema);
                    ui.label(
                        RichText::new(format!(
                            "{} · {} {}",
                            record.base_model_id,
                            tr("trigger"),
                            record.subject_trigger
                        ))
                        .color(TEXT_PRIMARY),
                    );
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
                ui.label(RichText::new(message(language, status)).color(TEXT_PRIMARY));
            }
        });
    }
}

fn lora_studio_checklist(
    ui: &mut egui::Ui,
    language: Language,
    rows: &[ValidationRow],
    detailed: bool,
) {
    ui.vertical(|ui| {
        for row in rows {
            ui.horizontal_top(|ui| {
                let (rect, _) =
                    ui.allocate_exact_size(egui::Vec2::splat(20.0), egui::Sense::hover());
                let (icon, color, status) = match row.status {
                    ValidationStatus::Pending => (OrbIcon::Info, TEXT_SECONDARY, "Pending"),
                    ValidationStatus::Pass => (OrbIcon::Check, SUCCESS, "Pass"),
                    ValidationStatus::Warn => (OrbIcon::Error, WARNING, "Warning"),
                    ValidationStatus::Fail => (OrbIcon::Error, ERROR, "Fail"),
                };
                crate::icons::paint_icon_tinted(ui.painter(), rect, icon, color, color);
                ui.vertical(|ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(message(language, &row.label))
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(RichText::new(t(language, status)).small().color(color));
                    });
                    if let Some(reason) = &row.reason {
                        ui.label(
                            RichText::new(message(language, reason))
                                .small()
                                .color(TEXT_PRIMARY),
                        );
                    }
                    let show_hint = detailed
                        || matches!(row.status, ValidationStatus::Fail | ValidationStatus::Warn);
                    if show_hint {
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
                    }
                });
            });
            ui.add_space(4.0);
        }
    });
}

fn lora_studio_validation_rows(state: &ImagesViewState) -> Vec<ValidationRow> {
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
    UseAsSource(PathBuf),
    SendToChat(PathBuf),
}

enum LoraStudioAction {
    Scan,
    DatasetDrop(DropSelection),
    InspectSource,
    ValidateTraining,
    PrepareDataset,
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
        let rows = lora_studio_validation_rows(&state);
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
        let rows = lora_studio_validation_rows(&state);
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
        let rows = lora_studio_validation_rows(&state);
        assert_eq!(rows[0].status, ValidationStatus::Pass);
        assert_eq!(rows[1].status, ValidationStatus::Fail);
        assert!(rows[1]
            .fix_hint
            .as_deref()
            .is_some_and(|hint| hint.contains("zero and one")));
    }
}
