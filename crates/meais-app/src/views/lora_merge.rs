use std::path::PathBuf;

use egui::{ComboBox, DragValue, RichText, ScrollArea, TextEdit};
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerMessage, WorkerSupervisor,
};
use meais_images::forge::{LoraMergeConfig, LoraMergeContentRating, LoraMergeInput};
use tokio::runtime::Runtime;

use crate::i18n::{t, Language};
use crate::icons::{icon_text_button, OrbIcon};
use crate::state::{ImagesViewState, LoraMergeState, TaskPoll};
use crate::theme::{section_header, show_card, ERROR};

pub enum MergeAction {
    Plan,
    Execute,
}

pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    images: &mut ImagesViewState,
) -> Option<MergeAction> {
    let mut action = None;
    show_card(ui, |ui| {
        section_header(
            ui,
            t(language, "Merge LoRAs"),
            Some(t(
                language,
                "Combine two or more local adapters into one .safetensors",
            )),
        );
        let mut remove = None;
        let can_remove = images.merge.inputs.len() > 2;
        for (index, input) in images.merge.inputs.iter_mut().enumerate() {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    TextEdit::singleline(&mut input.path)
                        .hint_text(t(language, "Local LoRA .safetensors"))
                        .desired_width(310.0),
                );
                ui.label(t(language, "Weight"));
                ui.add(DragValue::new(&mut input.weight).speed(0.05));
                if ui
                    .add_enabled(can_remove, egui::Button::new(t(language, "Remove")))
                    .clicked()
                {
                    remove = Some(index);
                }
            });
        }
        if let Some(index) = remove {
            images.merge.inputs.remove(index);
        }
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Add, t(language, "Add LoRA")).clicked() {
                images.merge.inputs.push(Default::default());
            }
            if icon_text_button(ui, OrbIcon::Folder, t(language, "Choose local file...")).clicked()
            {
                if let Some(path) = crate::views::native_pick_file(
                    &images.training.output_directory,
                    t(language, "Choose LoRA..."),
                ) {
                    if let Some(input) = images
                        .merge
                        .inputs
                        .iter_mut()
                        .find(|input| input.path.trim().is_empty())
                    {
                        input.path = path.to_string_lossy().into_owned();
                    } else {
                        images.merge.inputs.push(crate::state::LoraMergeEntryState {
                            path: path.to_string_lossy().into_owned(),
                            weight: 1.0,
                        });
                    }
                }
            }
        });
        let mut selected_library_path = None;
        ComboBox::from_id_salt("merge-from-library")
            .selected_text(t(language, "Add from LoRA library"))
            .show_ui(ui, |ui| {
                for entry in &images.lora_library {
                    let rating = entry
                        .path
                        .as_ref()
                        .map(meais_images::forge::lora_content_rating)
                        .unwrap_or_default();
                    if !meais_images::forge::lora_visible(rating, images.job.nsfw_enabled) {
                        continue;
                    }
                    if ui
                        .button(format!(
                            "{} [{}]",
                            entry.name,
                            rating.as_str().to_uppercase()
                        ))
                        .clicked()
                    {
                        selected_library_path = entry.path.clone();
                    }
                }
            });
        if let Some(path) = selected_library_path {
            let path = path.to_string_lossy().into_owned();
            if let Some(input) = images
                .merge
                .inputs
                .iter_mut()
                .find(|input| input.path.trim().is_empty())
            {
                input.path = path;
            } else {
                images
                    .merge
                    .inputs
                    .push(crate::state::LoraMergeEntryState { path, weight: 1.0 });
            }
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(t(language, "Target rank"));
            ui.add(DragValue::new(&mut images.merge.rank).range(1..=1024));
            ui.label(t(language, "Alpha (optional)"));
            ui.add(TextEdit::singleline(&mut images.merge.alpha).desired_width(64.0));
            ui.label(t(language, "Name (optional)"));
            ui.add(TextEdit::singleline(&mut images.merge.name).desired_width(180.0));
        });
        ui.add(
            TextEdit::singleline(&mut images.merge.output_path)
                .hint_text(t(language, "Merged output .safetensors"))
                .desired_width(f32::INFINITY),
        );
        ComboBox::from_id_salt("merge-content-rating")
            .selected_text(images.merge.content_rating.as_str())
            .show_ui(ui, |ui| {
                for rating in [
                    LoraMergeContentRating::Auto,
                    LoraMergeContentRating::Sfw,
                    LoraMergeContentRating::Nsfw,
                ] {
                    ui.selectable_value(&mut images.merge.content_rating, rating, rating.as_str());
                }
            });
        ui.horizontal_wrapped(|ui| {
            let running = images.merge.task.is_some();
            if ui
                .add_enabled(
                    !running,
                    egui::Button::new(t(language, "Preview merge plan")),
                )
                .clicked()
            {
                action = Some(MergeAction::Plan);
            }
            if ui
                .add_enabled(!running, egui::Button::new(t(language, "Merge LoRAs")))
                .clicked()
            {
                action = Some(MergeAction::Execute);
            }
            if running {
                ui.spinner();
                ui.label(t(language, "Merging locally…"));
            }
        });
        if let Err(error) = config(&images.merge)
            .and_then(|config| config.worker_request().map_err(|error| error.to_string()))
        {
            ui.label(RichText::new(error).small().color(ERROR));
        }
        if !images.merge.dry_run_plan.is_empty() {
            ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                ui.add(
                    TextEdit::multiline(&mut images.merge.dry_run_plan.as_str())
                        .desired_width(f32::INFINITY)
                        .interactive(false),
                );
            });
        }
    });
    action
}

pub fn run_action(action: MergeAction, images: &mut ImagesViewState, runtime: &Runtime) {
    let config = match config(&images.merge) {
        Ok(config) => config,
        Err(error) => {
            images.notice = Some(error);
            return;
        }
    };
    match config.worker_request() {
        Ok(request) => match serde_json::to_string_pretty(&request) {
            Ok(plan) => images.merge.dry_run_plan = plan,
            Err(error) => images.notice = Some(error.to_string()),
        },
        Err(error) => {
            images.notice = Some(error.to_string());
            return;
        }
    }
    if matches!(action, MergeAction::Plan) {
        images.notice = Some("Merge plan validated; no files were changed".into());
        return;
    }
    images.merge.task = Some(crate::state::BackgroundTask::from_runtime(
        runtime,
        execute(config),
    ));
    images.notice = Some("Local LoRA merge started".into());
}

pub fn poll(images: &mut ImagesViewState) {
    let Some(result) = images.merge.task.as_ref().map(|task| task.poll()) else {
        return;
    };
    match result {
        TaskPoll::Pending => {}
        TaskPoll::Disconnected => {
            images.merge.task = None;
            images.notice = Some("LoRA merge worker disconnected".into());
        }
        TaskPoll::Ready(Ok(result)) => {
            images.merge.task = None;
            images.notice = Some(format!(
                "LoRA merge complete: {}",
                result
                    .output
                    .get("output_path")
                    .and_then(|value| value.as_str())
                    .unwrap_or(&images.merge.output_path)
            ));
            images.reload_lora_library();
        }
        TaskPoll::Ready(Err(error)) => {
            images.merge.task = None;
            images.notice = Some(format!("LoRA merge failed: {error}"));
        }
    }
}

fn config(state: &LoraMergeState) -> Result<LoraMergeConfig, String> {
    let alpha = if state.alpha.trim().is_empty() {
        None
    } else {
        Some(
            state
                .alpha
                .trim()
                .parse::<u32>()
                .map_err(|error| format!("Alpha must be a positive integer: {error}"))?,
        )
    };
    let output_path = if state.output_path.trim().is_empty() {
        meais_images::forge::standard_lora_dir().join("merged-lora.safetensors")
    } else {
        PathBuf::from(state.output_path.trim())
    };
    Ok(LoraMergeConfig {
        loras: state
            .inputs
            .iter()
            .filter(|input| !input.path.trim().is_empty())
            .map(|input| LoraMergeInput::new(input.path.trim(), input.weight))
            .collect(),
        output_path,
        rank: state.rank,
        alpha,
        name: (!state.name.trim().is_empty()).then(|| state.name.trim().to_owned()),
        content_rating: state.content_rating,
    })
}

async fn execute(config: LoraMergeConfig) -> Result<meais_core::worker::WorkerResult, String> {
    let request = config.worker_request().map_err(|error| error.to_string())?;
    let supervisor =
        WorkerSupervisor::new(crate::job_runtime::python_worker_spec("images_worker.py"));
    let mut worker = supervisor
        .spawn(WorkerEnvelope::request(request))
        .await
        .map_err(|error| error.to_string())?;
    let mut result = None;
    while let Some(event) = worker.recv().await {
        match event {
            WorkerEvent::Message(envelope) => match envelope.message {
                WorkerMessage::Result(value) => result = Some(value),
                WorkerMessage::Error(error) => {
                    return Err(format!("{}: {}", error.code, error.message));
                }
                WorkerMessage::Cancel(error) => {
                    return Err(error.reason.unwrap_or_else(|| "Merge cancelled".into()));
                }
                WorkerMessage::Progress(_) | WorkerMessage::Log(_) => {}
                WorkerMessage::Request(_) => {
                    return Err("Worker returned an unexpected request".into());
                }
            },
            WorkerEvent::Exited(WorkerExitCode::Ok) => {
                return result.ok_or_else(|| "Worker returned no merge result".into());
            }
            WorkerEvent::Exited(code) => return Err(format!("Merge worker exited: {code:?}")),
        }
    }
    Err("Merge worker disconnected".into())
}
