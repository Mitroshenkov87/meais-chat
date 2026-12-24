use egui::{CollapsingHeader, Grid, Label, RichText, ScrollArea, TextEdit};
use meais_core::automode::{HardwareCapacity, FULL_PRECISION_TURBO_MODEL};
use meais_core::mdl::ModelDescriptor;
use meais_core::MeaisPaths;

use crate::i18n::{message, t, Language};
use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::{HardwareSnapshot, ModelsViewState};
use crate::theme::{
    pill, section_header, show_card, SPACE_2, SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
    WARNING,
};
use crate::ui::{
    empty_state, job_progress_card, model_card, EmptyState, ModelCardAction, ModelCardData,
};
use crate::views::{format_bytes, notice};

#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ModelsViewState,
    jobs: &mut JobsState,
    paths: &MeaisPaths,
    hardware: &HardwareSnapshot,
    reduced_motion: bool,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    let mut refresh = false;
    let mut load_catalog = false;
    let mut start_download = false;
    let mut download_model = None;
    let mut cancel_download = None;
    let mut select_model = None;
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(tr(
                "MDL catalog, installation, integrity, and license gates",
            ))
            .color(TEXT_SECONDARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_text_button(ui, OrbIcon::Refresh, tr("Refresh")).clicked() {
                refresh = true;
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        pill(
            ui,
            format!("{}: {}", tr("Installed"), state.installed.len()),
        );
    });
    if expert_mode {
        CollapsingHeader::new(tr("Details")).show(ui, |ui| {
            ui.label(
                RichText::new(paths.models().display().to_string())
                    .monospace()
                    .color(TEXT_SECONDARY),
            );
        });
        crate::views::text_edit_row(
            ui,
            &mut state.catalog_path,
            tr("Signed catalog index.json"),
            |ui| {
                if primary_icon_text_button(ui, OrbIcon::Check, tr("Verify + load catalog"))
                    .clicked()
                {
                    load_catalog = true;
                }
            },
        );
        if let Some(catalog) = &state.catalog {
            ui.label(format!(
                "{}: {} · {}: {}",
                tr("Catalog serial"),
                catalog.serial(),
                tr("Entries"),
                catalog.entries().len()
            ));
        }
        if let Some(catalog) = &state.bundled_catalog {
            ui.label(format!(
                "{}: {} · {}: {}",
                tr("Bundled catalog serial"),
                catalog.serial,
                tr("Entries"),
                catalog.models.len()
            ));
        }
    }
    ui.label(tr("Filter files"));
    ui.add(
        TextEdit::singleline(&mut state.filter)
            .desired_width(f32::INFINITY)
            .hint_text(tr("Filter models by name…")),
    );
    ui.add_space(SPACE_3);
    if expert_mode {
        show_card(ui, |ui| {
            section_header(
                ui,
                tr("Download model file"),
                Some(tr(
                    "HTTPS download with resumable transfer and SHA-256 verification",
                )),
            );
            Grid::new("model-download-fields")
                .num_columns(2)
                .spacing([SPACE_3, SPACE_2])
                .show(ui, |ui| {
                    ui.label(tr("Model ID"));
                    ui.add(
                        TextEdit::singleline(&mut jobs.download_form.model_id)
                            .desired_width(f32::INFINITY),
                    );
                    ui.end_row();
                    ui.label(tr("Download URL"));
                    ui.add(
                        TextEdit::singleline(&mut jobs.download_form.url)
                            .desired_width(f32::INFINITY)
                            .hint_text("https://…"),
                    );
                    ui.end_row();
                    ui.label(tr("Destination"));
                    ui.add(
                        TextEdit::singleline(&mut jobs.download_form.destination)
                            .desired_width(f32::INFINITY),
                    );
                    ui.end_row();
                    ui.label(tr("Expected SHA-256"));
                    ui.add(
                        TextEdit::singleline(&mut jobs.download_form.sha256)
                            .desired_width(f32::INFINITY),
                    );
                    ui.end_row();
                    ui.label(tr("Expected bytes (optional)"));
                    ui.add(
                        TextEdit::singleline(&mut jobs.download_form.expected_size)
                            .desired_width(160.0),
                    );
                    ui.end_row();
                });
            if primary_icon_text_button(ui, OrbIcon::Download, tr("Start download")).clicked() {
                start_download = true;
            }
        });
    }

    let vram_gib = hardware
        .profile
        .as_ref()
        .map(HardwareCapacity::from_profile)
        .map(|capacity| capacity.total_vram_gib)
        .unwrap_or(0.0);
    ui.add_space(SPACE_3);
    ui.columns(2, |columns| {
        show_card(&mut columns[0], |ui| {
            ScrollArea::vertical()
                .auto_shrink([false, true])
                .max_height(460.0)
                .show(ui, |ui| {
                    section_header(ui, tr("Available models"), None);
                    if state.installed.is_empty()
                        && state.catalog.is_none()
                        && state.bundled_catalog.is_none()
                        && empty_state(
                            ui,
                            EmptyState::new(
                                OrbIcon::Models,
                                tr("No models installed"),
                                tr("Load the signed catalog to discover models available for this workspace."),
                            )
                            .action(tr("Load catalog")),
                        )
                    {
                        load_catalog = true;
                    }
                    for model in &state.installed {
                        let descriptor = &model.descriptor;
                        if !matches_filter(descriptor, &state.filter) {
                            continue;
                        }
                        let detail = format!("{:?} · {}", descriptor.kind, descriptor.version);
                        let action = model_card(
                            ui,
                            language,
                            ModelCardData {
                                name: &descriptor.name,
                                id: if expert_mode { &descriptor.id } else { "" },
                                detail: if expert_mode { &detail } else { "" },
                                size_bytes: descriptor.size_bytes(),
                                fit: descriptor.fit(vram_gib),
                                installed: true,
                                selected: state.selected.as_deref() == Some(&descriptor.id),
                                reduced_motion,
                                download: download_for(jobs, &descriptor.id),
                                downloadable: false,
                            },
                        );
                        match action {
                            Some(ModelCardAction::Select) => {
                                select_model = Some(descriptor.id.clone());
                            }
                            Some(ModelCardAction::Download(id)) => {
                                download_model = Some(id);
                            }
                            Some(ModelCardAction::CancelDownload(id)) => {
                                jobs.cancel_download(id);
                            }
                            None => {}
                        }
                        ui.add_space(SPACE_2);
                    }
                    if let Some(catalog) = &state.catalog {
                        for descriptor in catalog.entries().iter().filter(|descriptor| {
                            !state
                                .installed
                                .iter()
                                .any(|model| model.descriptor.id == descriptor.id)
                        }) {
                            if !matches_filter(descriptor, &state.filter) {
                                continue;
                            }
                            let detail = format!("{:?} · {}", descriptor.kind, descriptor.version);
                            let action = model_card(
                                ui,
                                language,
                                ModelCardData {
                                    name: &descriptor.name,
                                    id: if expert_mode { &descriptor.id } else { "" },
                                    detail: if expert_mode { &detail } else { "" },
                                    size_bytes: descriptor.size_bytes(),
                                    fit: descriptor.fit(vram_gib),
                                    installed: false,
                                    selected: state.selected.as_deref() == Some(&descriptor.id),
                                    reduced_motion,
                                    download: download_for(jobs, &descriptor.id),
                                    downloadable: false,
                                },
                            );
                            match action {
                                Some(ModelCardAction::Select) => {
                                    select_model = Some(descriptor.id.clone());
                                }
                                Some(ModelCardAction::Download(id)) => {
                                    download_model = Some(id);
                                }
                                Some(ModelCardAction::CancelDownload(id)) => {
                                    jobs.cancel_download(id);
                                }
                                None => {}
                            }
                            ui.add_space(SPACE_2);
                        }
                    }
                    if let Some(catalog) = &state.bundled_catalog {
                        for suite in catalog.models.iter().filter(|suite| {
                            suite.descriptor.id != FULL_PRECISION_TURBO_MODEL
                                && !state.installed.iter().any(|model| {
                                    model.descriptor.id == suite.descriptor.id
                                })
                        }) {
                            let descriptor = meais_core::setup::runtime_descriptor(&suite.descriptor);
                            if !matches_filter(&descriptor, &state.filter) {
                                continue;
                            }
                            let detail = suite.descriptor.task.clone();
                            let action = model_card(
                                ui,
                                language,
                                ModelCardData {
                                    name: &descriptor.name,
                                    id: if expert_mode { &descriptor.id } else { "" },
                                    detail: if expert_mode { &detail } else { "" },
                                    size_bytes: descriptor.size_bytes(),
                                    fit: descriptor.fit(vram_gib),
                                    installed: false,
                                    selected: state.selected.as_deref() == Some(&descriptor.id),
                                    reduced_motion,
                                    download: download_for(jobs, &descriptor.id),
                                    downloadable: true,
                                },
                            );
                            match action {
                                Some(ModelCardAction::Select) => {
                                    select_model = Some(descriptor.id.clone());
                                }
                                Some(ModelCardAction::Download(id)) => {
                                    download_model = Some(id);
                                }
                                Some(ModelCardAction::CancelDownload(id)) => {
                                    jobs.cancel_download(id);
                                }
                                None => {}
                            }
                            ui.add_space(SPACE_2);
                        }
                    }
                });
        });
        show_card(&mut columns[1], |ui| {
            if let Some(model) = state
                .installed
                .iter()
                .find(|model| Some(&model.descriptor.id) == state.selected.as_ref())
            {
                ScrollArea::vertical()
                    .auto_shrink([false, true])
                    .max_height(460.0)
                    .show(ui, |ui| {
                        pill(ui, &model.descriptor.name);
                        if expert_mode {
                            ui.label(&model.descriptor.id);
                        }
                        if let Some(description) = &model.descriptor.description {
                            ui.add(Label::new(RichText::new(description).color(TEXT_PRIMARY)).wrap());
                        }
                        if expert_mode {
                            CollapsingHeader::new(tr("Details")).show(ui, |ui| {
                                ui.label(
                                    RichText::new(model.root.display().to_string())
                                        .monospace()
                                        .small(),
                                );
                                for file in &model.descriptor.files {
                                    ui.label(format!(
                                        "{} · {} · {}: {}",
                                        file.path,
                                        format_bytes(file.size_bytes),
                                        tr("required"),
                                        if file.required { tr("yes") } else { tr("no") }
                                    ));
                                }
                            });
                        }
                        ui.label(format!("{}: {}", tr("License"), model.descriptor.license.spdx));
                        let allowed = state
                            .license_gate
                            .allows(&model.descriptor.license.spdx);
                        ui.colored_label(
                            if allowed { SUCCESS } else { WARNING },
                            format!(
                                "{}: {}",
                                tr("License gate"),
                                if allowed {
                                    tr("allowed")
                                } else {
                                    tr("review required")
                                }
                            ),
                        );
                        ui.label(format!(
                            "{}: {}",
                            tr("Views"),
                            model
                                .views
                                .iter()
                                .map(|view| view.name.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                        if icon_text_button(ui, OrbIcon::Check, tr("Verify model files")).clicked() {
                            state.verify_requested = Some(model.descriptor.id.clone());
                        }
                        if let Some(result) = state.verification.get(&model.descriptor.id) {
                            ui.label(message(language, result));
                        }
                    });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new(tr("Select an installed model to inspect it"))
                            .color(TEXT_SECONDARY),
                    );
                });
            }
        });
    });

    let mut unmatched_downloads = jobs.downloads.values().filter(|download| {
        !state
            .installed
            .iter()
            .any(|model| model.descriptor.id == download.job.model_id)
            && !state.catalog.as_ref().is_some_and(|catalog| {
                catalog
                    .entries()
                    .iter()
                    .any(|model| model.id == download.job.model_id)
            })
            && !state
                .bundled_catalog
                .as_ref()
                .is_some_and(|catalog| catalog.model(&download.job.model_id).is_some())
    });
    if unmatched_downloads.next().is_some() {
        ui.add_space(SPACE_2);
        section_header(ui, tr("Other downloads"), None);
        for download in jobs.downloads.values().filter(|download| {
            !state
                .installed
                .iter()
                .any(|model| model.descriptor.id == download.job.model_id)
                && !state.catalog.as_ref().is_some_and(|catalog| {
                    catalog
                        .entries()
                        .iter()
                        .any(|model| model.id == download.job.model_id)
                })
                && !state
                    .bundled_catalog
                    .as_ref()
                    .is_some_and(|catalog| catalog.model(&download.job.model_id).is_some())
        }) {
            if job_progress_card(ui, language, &download.progress, reduced_motion) {
                cancel_download = Some(download.job.id);
            }
            ui.add_space(SPACE_2);
        }
    }
    if let Some(model_id) = select_model {
        state.selected = Some(model_id);
    }
    notice(ui, language, &state.notice);
    if refresh {
        state.refresh(paths);
    }
    if load_catalog {
        state.load_catalog();
    }
    if start_download {
        match jobs.start_download() {
            Ok(_) => state.notice = Some("Model download queued".into()),
            Err(error) => state.notice = Some(error),
        }
    }
    if let Some(model_id) = download_model {
        state.download_bundled_model(paths, jobs, &model_id);
    }
    if let Some(id) = cancel_download {
        jobs.cancel_download(id);
    }
}

pub fn show_with_p2p(
    ui: &mut egui::Ui,
    app: &mut crate::state::AppState,
    reduced_motion: bool,
    expert_mode: bool,
) {
    crate::views::p2p::show(ui, app);
    ui.add_space(SPACE_3);
    let language = app.settings.language;
    show(
        ui,
        language,
        &mut app.models,
        &mut app.jobs,
        &app.paths,
        &app.hardware,
        reduced_motion,
        expert_mode,
    );
}

fn download_for<'a>(
    jobs: &'a JobsState,
    model_id: &str,
) -> Option<&'a crate::jobs::DownloadViewState> {
    jobs.downloads
        .values()
        .find(|download| download.job.model_id == model_id)
}

fn matches_filter(descriptor: &ModelDescriptor, filter: &str) -> bool {
    let filter = filter.trim().to_ascii_lowercase();
    filter.is_empty()
        || descriptor.id.to_ascii_lowercase().contains(&filter)
        || descriptor.name.to_ascii_lowercase().contains(&filter)
        || format!("{:?}", descriptor.kind)
            .to_ascii_lowercase()
            .contains(&filter)
}
