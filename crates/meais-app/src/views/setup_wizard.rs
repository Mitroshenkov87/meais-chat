use egui::{ComboBox, RichText, ScrollArea, Vec2};
use uuid::Uuid;

use crate::i18n::{message, t, Language};
use crate::setup_wizard::{WizardExample, WizardRuntimeStatus, WizardStep};
use crate::state::AppState;
use crate::theme::{
    nested_panel_frame, page_header, primary_button, secondary_button, section_header, show_card,
    ERROR, SPACE_2, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};
use crate::ui::job_progress_card;
use crate::views::format_bytes;
use meais_core::full_setup::RuntimeComponent;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WizardUiAction {
    Back,
    Next,
    Skip,
    Finish,
    RefreshHardware,
    CheckPython,
    InstallPython,
    DownloadModel(String),
    DownloadFfmpeg,
    CancelDownload(Uuid),
    CancelFfmpeg,
    Example(WizardExample),
    RetryRuntime(meais_core::full_setup::RuntimeComponent, Option<String>),
}

pub fn show(ctx: &egui::Context, state: &mut AppState, opacity: f32) -> Vec<WizardUiAction> {
    state.wizard.python.poll();
    let language = state.settings.language;
    let tr = |text| t(language, text);
    let mut actions = Vec::new();
    let screen = ctx.content_rect();
    let max_size = (screen.size() - Vec2::splat(48.0)).max(Vec2::new(320.0, 320.0));
    let mut frame = nested_panel_frame();
    frame.fill = frame.fill.gamma_multiply(opacity);
    egui::Window::new(
        RichText::new(tr("MEAIS first-run setup")).color(TEXT_PRIMARY.gamma_multiply(opacity)),
    )
    .frame(frame)
    .collapsible(false)
    .resizable(true)
    .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
    .constrain(true)
    .default_size((screen.size() * 0.78).min(max_size))
    .min_size(Vec2::new(680.0, 520.0).min(max_size))
    .max_size(max_size)
    .scroll([false, false])
    .show(ctx, |ui| {
        ui.set_opacity(opacity);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("A local setup plan for this computer"))
                    .small()
                    .color(TEXT_SECONDARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ComboBox::from_id_salt("wizard-language")
                    .selected_text(match language {
                        Language::English => "English",
                        Language::Russian => "Русский",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.settings.language,
                            Language::English,
                            "English",
                        );
                        ui.selectable_value(
                            &mut state.settings.language,
                            Language::Russian,
                            "Русский",
                        );
                    });
            });
        });
        ui.add_space(SPACE_2);
        ui.horizontal_wrapped(|ui| {
            for (index, step) in WizardStep::ALL.into_iter().enumerate() {
                let color = if step == state.wizard.step {
                    TEXT_PRIMARY
                } else {
                    TEXT_SECONDARY
                };
                ui.label(
                    RichText::new(format!("{}. {}", index + 1, step.title(language))).color(color),
                );
            }
        });
        ui.add(
            egui::ProgressBar::new((state.wizard.step.index() + 1) as f32 / 4.0).show_percentage(),
        );
        ui.separator();
        if let Some(error) = &state.wizard.load_error {
            ui.colored_label(ERROR, message(language, error));
        }
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .animated(!state.reduce_motion())
            .show(ui, |ui| match state.wizard.step {
                WizardStep::Gpu => gpu_step(ui, state, &mut actions),
                WizardStep::Recommendations => recommendations_step(ui, state),
                WizardStep::Downloads => downloads_step(ui, state, &mut actions),
                WizardStep::Examples => examples_step(ui, state, &mut actions),
            });
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            if secondary_button(ui, tr("Skip")).clicked() {
                actions.push(WizardUiAction::Skip);
            }
            if state.wizard.step != WizardStep::Gpu && secondary_button(ui, tr("Back")).clicked() {
                actions.push(WizardUiAction::Back);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if state.wizard.step == WizardStep::Examples {
                    if primary_button(ui, tr("Finish")).clicked() {
                        actions.push(WizardUiAction::Finish);
                    }
                } else if primary_button(ui, tr("Next")).clicked() {
                    actions.push(WizardUiAction::Next);
                }
            });
        });
    });
    actions
}

fn gpu_step(ui: &mut egui::Ui, state: &AppState, actions: &mut Vec<WizardUiAction>) {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    page_header(
        ui,
        tr("GPU check"),
        Some(tr(
            "MEAIS uses nvidia-smi to detect NVIDIA GPUs and available VRAM.",
        )),
    );
    if let Some(error) = state.hardware.gpu_detection_error() {
        ui.colored_label(WARNING, message(language, error));
        ui.label(tr(
            "GPU detection failed. You can continue with CPU-only setup and retry detection later.",
        ));
    }
    if let Some(profile) = &state.hardware.profile {
        if profile.gpus.is_empty() {
            ui.label(tr("No supported GPU was detected. CPU-only workers remain available; image generation and training will be slower."));
        }
        for gpu in &profile.gpus {
            show_card(ui, |ui| {
                ui.label(RichText::new(&gpu.name).strong().color(TEXT_PRIMARY));
                ui.label(format!(
                    "{}: {:.1} GiB · {}: {:.1} GiB",
                    tr("Total VRAM"),
                    gpu.total_vram_mb as f64 / 1024.0,
                    tr("Free VRAM"),
                    gpu.free_vram_mb as f64 / 1024.0
                ));
                if let Some(driver) = &gpu.driver_version {
                    ui.label(format!("{}: {driver}", tr("Driver")));
                }
            });
            ui.add_space(SPACE_2);
        }
        ui.label(format!(
            "RAM: {:.1} GiB · {:.1} GiB {}",
            profile.ram.total_mb as f64 / 1024.0,
            profile.ram.available_mb as f64 / 1024.0,
            tr("available")
        ));
    }
    if secondary_button(ui, tr("Refresh hardware")).clicked() {
        actions.push(WizardUiAction::RefreshHardware);
    }
    if cfg!(windows) {
        ui.add_space(SPACE_2);
        python_status(ui, state, actions);
    }
    if !state.wizard.runtime_components.is_empty() {
        ui.add_space(SPACE_2);
        show_card(ui, |ui| {
            section_header(
                ui,
                tr("Runtime components"),
                Some(tr("Missing managed runtimes install automatically")),
            );
            for component in &state.wizard.runtime_components {
                ui.horizontal_wrapped(|ui| {
                    let title = if component.component == RuntimeComponent::WorkerVenv {
                        format!(
                            "{} · {}",
                            tr("Python worker environment"),
                            component.worker.as_deref().unwrap_or(&component.name)
                        )
                    } else {
                        component.name.clone()
                    };
                    ui.label(RichText::new(title).strong());
                    let (status, color) = match component.status {
                        WizardRuntimeStatus::Installed => (tr("Installed"), SUCCESS),
                        WizardRuntimeStatus::Installing => {
                            ui.spinner();
                            (tr("Installing"), TEXT_SECONDARY)
                        }
                        WizardRuntimeStatus::Skipped => (tr("Skipped"), WARNING),
                        WizardRuntimeStatus::Failed => (tr("Failed"), ERROR),
                    };
                    ui.colored_label(color, status);
                });
                ui.label(message(language, &component.message));
                if component.status == WizardRuntimeStatus::Failed
                    && secondary_button(ui, tr("Retry")).clicked()
                {
                    actions.push(WizardUiAction::RetryRuntime(
                        component.component,
                        component.worker.clone(),
                    ));
                }
                ui.add_space(SPACE_2);
            }
        });
    }
}

fn python_status(ui: &mut egui::Ui, state: &AppState, actions: &mut Vec<WizardUiAction>) {
    use meais_core::python_runtime::PythonStatus;

    let language = state.settings.language;
    let tr = |text| t(language, text);
    let python = &state.wizard.python;
    let running = python.install_running();
    show_card(ui, |ui| {
        section_header(ui, tr("Python"), None);
        match python.probe.as_ref().map(|probe| &probe.status) {
            Some(PythonStatus::Found { path, version }) => {
                ui.colored_label(
                    SUCCESS,
                    format!("{}: {version} ({})", tr("Python found"), path.display()),
                );
                if python
                    .probe
                    .as_ref()
                    .is_some_and(|probe| probe.store_stub_precedes_interpreter())
                {
                    ui.colored_label(
                        WARNING,
                        tr("A real Python is installed, but the Microsoft Store stub is still first on PATH for python.exe/python3.exe. Turn off the python.exe and python3.exe app execution aliases. MEAIS will use the real Python it found."),
                    );
                }
            }
            Some(PythonStatus::StoreStubOnly { .. } | PythonStatus::NotFound) => {
                ui.colored_label(WARNING, tr("Python is required for image generation, audiobooks, dubbing and model training. No real Python was found."));
                if matches!(
                    python.probe.as_ref().map(|probe| &probe.status),
                    Some(PythonStatus::StoreStubOnly { .. })
                ) {
                    ui.label(tr(
                        "Windows is pointing python.exe/python3.exe to the Microsoft Store stub.",
                    ));
                }
                ui.label(tr("Install Python from python.org (https://www.python.org/downloads/windows/) and enable 'Add python.exe to PATH'. If the Store alias is in the way, turn off the python.exe and python3.exe app execution aliases in Settings > Apps > Advanced app settings > App execution aliases."));
            }
            None => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tr("Checking Python"));
                });
            }
        }
        if let Some(status) = &python.install {
            ui.horizontal(|ui| {
                if running {
                    ui.spinner();
                }
                ui.label(tr(status.step.label()));
            });
            if let Some(error) = &status.error {
                if status.cancelled {
                    ui.colored_label(WARNING, message(language, error));
                } else {
                    ui.colored_label(ERROR, message(language, error));
                }
            }
        }
        ui.horizontal_wrapped(|ui| {
            if !python.probing && !running && secondary_button(ui, tr("Check again")).clicked() {
                actions.push(WizardUiAction::CheckPython);
            }
            let missing = python.probe.as_ref().is_some_and(|probe| {
                matches!(
                    &probe.status,
                    PythonStatus::StoreStubOnly { .. } | PythonStatus::NotFound
                )
            });
            if missing && !running && primary_button(ui, tr("Install Python")).clicked() {
                actions.push(WizardUiAction::InstallPython);
            }
        });
        if python.probing && python.probe.is_some() {
            ui.label(tr("Checking Python"));
        }
    });
}

fn recommendations_step(ui: &mut egui::Ui, state: &AppState) {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    let recommendation = &state.wizard.recommendation;
    page_header(
        ui,
        tr("Recommendations"),
        Some(tr(
            "The 16 GB and 24 GB tiers target laptop RTX 4090 and RTX 3090 class hardware.",
        )),
    );
    let tier = match recommendation.tier {
        meais_core::setup::VramTier::Below16 => {
            tr("Below 16 GB VRAM: lighter settings and offload")
        }
        meais_core::setup::VramTier::From16To23 => tr("16–23 GB VRAM: balanced local setup"),
        meais_core::setup::VramTier::AtLeast24 => tr("24 GB or more VRAM: extra quality headroom"),
    };
    ui.label(RichText::new(tier).heading().color(TEXT_PRIMARY));
    for note in &recommendation.notes {
        ui.label(message(language, note));
    }
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        section_header(ui, tr("Images"), Some(&recommendation.image_model_id));
        ui.label(format!(
            "{}: {} · {}: {}",
            tr("precision"),
            recommendation.image_precision,
            tr("steps"),
            recommendation.image_steps
        ));
        ui.label(format!(
            "CPU offload: {}",
            if recommendation.cpu_offload {
                tr("yes")
            } else {
                tr("no")
            }
        ));
    });
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        section_header(ui, tr("Chat"), Some(&recommendation.chat_model_id));
        ui.label(tr("The existing default chat model is retained."));
    });
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        section_header(ui, tr("Dub Studio"), None);
        for model in &recommendation.dubbing_model_ids {
            ui.label(model);
        }
        ui.label(tr("The existing default dubbing models are retained."));
    });
}

fn model_download_progress(ui: &mut egui::Ui, state: &AppState, actions: &mut Vec<WizardUiAction>) {
    if state.wizard.full_models.primary.is_empty() {
        return;
    }
    let language = state.settings.language;
    let tr: fn(&'static str) -> &'static str = match language {
        Language::English => |text| text,
        Language::Russian => |text| t(Language::Russian, text),
    };
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Models for every tab"),
            Some(tr("All companion models install automatically; hardware selects only the primary Chat and Canvas presets.")),
        );
        for models in [
            &state.wizard.full_models.primary,
            &state.wizard.full_models.auxiliary,
        ] {
            for model in models {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(&model.id).strong());
                    ui.label(message(language, &model.purpose));
                    let (status, color) = if model.installed {
                        (tr("Installed"), SUCCESS)
                    } else if !model.download_available {
                        (tr("Unavailable"), ERROR)
                    } else if state.wizard.automatic_models_queued.contains(&model.id) {
                        (tr("Downloading or queued"), TEXT_SECONDARY)
                    } else {
                        (tr("Preparing download"), WARNING)
                    };
                    ui.colored_label(color, status);
                    ui.label(
                        model
                            .size_bytes
                            .map(format_bytes)
                            .unwrap_or_else(|| tr("Size unknown").into()),
                    );
                });
                if let Some(error) = &model.error {
                    ui.label(message(language, error));
                }
                for download in state
                    .jobs
                    .downloads
                    .values()
                    .filter(|job| job.job.model_id == model.id)
                {
                    if job_progress_card(ui, language, &download.progress, state.reduce_motion()) {
                        actions.push(WizardUiAction::CancelDownload(download.job.id));
                    }
                }
            }
        }
    });
    ui.add_space(SPACE_2);
}

fn downloads_step(ui: &mut egui::Ui, state: &AppState, actions: &mut Vec<WizardUiAction>) {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    page_header(
        ui,
        tr("Downloads"),
        Some(tr("First-run setup downloads all required primary and companion models. Every transfer is verified and cancellable.")),
    );
    if state.wizard.plan_loading {
        ui.spinner();
    }
    model_download_progress(ui, state, actions);
    for model in &state.wizard.models {
        show_card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(&model.id).strong().color(TEXT_PRIMARY));
                ui.label(match model.purpose.as_str() {
                    "Chat" => tr("Chat"),
                    "Dub Studio" => tr("Dub Studio"),
                    _ => tr("Images"),
                });
                ui.label(if model.installed {
                    RichText::new(tr("Installed")).color(SUCCESS)
                } else {
                    RichText::new(tr("Not installed")).color(WARNING)
                });
            });
            ui.label(
                RichText::new(match model.size_bytes {
                    Some(size) => format_bytes(size),
                    None => tr("Size unknown").into(),
                })
                .small()
                .color(TEXT_SECONDARY),
            );
            if model.download_available {
                ui.label(message(
                    language,
                    &format!("{} verified files", model.files.len()),
                ));
            }
            if !model.installed && model.download_available {
                if primary_button(ui, tr("Download")).clicked() {
                    actions.push(WizardUiAction::DownloadModel(model.id.clone()));
                }
            } else if !model.installed {
                ui.label(tr("No verified source for this default is in the bundled catalog. Install it through Model Manager; you can skip this step."));
            }
            for download in state
                .jobs
                .downloads
                .values()
                .filter(|download| download.job.model_id == model.id)
            {
                if job_progress_card(ui, language, &download.progress, state.reduce_motion()) {
                    actions.push(WizardUiAction::CancelDownload(download.job.id));
                }
            }
        });
        ui.add_space(SPACE_2);
    }
    show_card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("ffmpeg").strong().color(TEXT_PRIMARY));
            ui.label(if state.wizard.ffmpeg_path.is_some() {
                RichText::new(tr("Installed")).color(SUCCESS)
            } else {
                RichText::new(tr("Not installed")).color(WARNING)
            });
        });
        if let Some(path) = &state.wizard.ffmpeg_path {
            ui.label(
                RichText::new(path.display().to_string())
                    .small()
                    .monospace()
                    .color(TEXT_SECONDARY),
            );
        } else {
            ui.label(format!("{} · {}", tr("Dub Studio"), tr("Size unknown")));
            if primary_button(ui, tr("Download")).clicked() {
                actions.push(WizardUiAction::DownloadFfmpeg);
            }
        }
        if let Some(progress) = &state.jobs.ffmpeg.progress {
            if job_progress_card(ui, language, progress, state.reduce_motion()) {
                actions.push(WizardUiAction::CancelFfmpeg);
            }
        }
    });
}

fn examples_step(ui: &mut egui::Ui, state: &AppState, actions: &mut Vec<WizardUiAction>) {
    let language = state.settings.language;
    let tr = |text| t(language, text);
    page_header(
        ui,
        tr("Examples"),
        Some(tr("Open a small local example or instruction. These actions do not download models, start training, or start generation.")),
    );
    for example in WizardExample::ALL {
        let description = match example {
            WizardExample::Chat => tr("Load a short story prompt into Chat without sending it."),
            WizardExample::Books => tr("Load a short paragraph into Books without queuing narration."),
            WizardExample::Canvas => tr("Load a landscape prompt and the recommended image settings without generating."),
            WizardExample::LoraStudio => tr("Open a general LoRA Studio setup with Model age 18; no dataset is scanned and no training starts."),
            WizardExample::DubStudio => tr("Open Dub Studio with instructions for an existing local video."),
            WizardExample::Viewer => tr("Generate and open a small local sample image in Viewer."),
        };
        show_card(ui, |ui| {
            ui.label(
                RichText::new(example.tab().title(language))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(description);
            if secondary_button(ui, tr("Open example")).clicked() {
                actions.push(WizardUiAction::Example(example));
            }
        });
        ui.add_space(SPACE_2);
    }
}
