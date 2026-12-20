use egui::{RichText, ScrollArea, TextEdit};
use meais_core::mdl::ModelDescriptor;
use meais_core::MeaisPaths;

use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::state::ModelsViewState;
use crate::theme::{pill, section_header, show_card, SPACE_3, SUCCESS, TEXT_SECONDARY, WARNING};
use crate::views::{format_bytes, notice};

pub fn show(ui: &mut egui::Ui, state: &mut ModelsViewState, paths: &MeaisPaths) {
    let mut refresh = false;
    let mut load_catalog = false;
    ui.horizontal(|ui| {
        section_header(ui, "Model Manager", Some("MDL catalog, installation, integrity, and license gates"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_text_button(ui, OrbIcon::Refresh, "Refresh").clicked() {
                refresh = true;
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        pill(ui, format!("{} installed", state.installed.len()));
        ui.label(RichText::new(paths.models().display().to_string()).monospace().color(TEXT_SECONDARY));
    });
    crate::views::text_edit_row(ui, &mut state.catalog_path, "Signed catalog index.json", |ui| {
        if primary_icon_text_button(ui, OrbIcon::Check, "Verify + load catalog").clicked() {
            load_catalog = true;
        }
    });
    if let Some(catalog) = &state.catalog {
        ui.label(format!("Catalog serial {} · generated {} · {} entries", catalog.serial(), catalog.generated_at().to_rfc3339(), catalog.entries().len()));
    }
    ui.add(TextEdit::singleline(&mut state.filter).desired_width(f32::INFINITY).hint_text("Filter models by name, ID, or kind"));
    ui.add_space(SPACE_3);
    ui.columns(2, |columns| {
        show_card(&mut columns[0], |ui| {
            ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                section_header(ui, "Installed models", None);
                for model in &state.installed {
                    if !matches_filter(&model.descriptor, &state.filter) {
                        continue;
                    }
                    if ui.selectable_label(state.selected.as_deref() == Some(&model.descriptor.id), &model.descriptor.name).clicked() {
                        state.selected = Some(model.descriptor.id.clone());
                    }
                    ui.label(RichText::new(format!("{} · {:?} · {}", model.descriptor.id, model.descriptor.kind, model.descriptor.version)).small().color(TEXT_SECONDARY));
                }
                if let Some(catalog) = &state.catalog {
                    section_header(ui, "Catalog", None);
                    for descriptor in catalog.entries() {
                        if matches_filter(descriptor, &state.filter) {
                            ui.label(format!("{} · {} · {:?}", descriptor.name, descriptor.id, descriptor.kind));
                        }
                    }
                }
            });
        });
        show_card(&mut columns[1], |ui| {
            if let Some(model) = state.installed.iter().find(|model| Some(&model.descriptor.id) == state.selected.as_ref()) {
                ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    pill(ui, &model.descriptor.name);
                    ui.label(&model.descriptor.id);
                    if let Some(description) = &model.descriptor.description {
                        ui.label(description);
                    }
                    ui.label(RichText::new(model.root.display().to_string()).monospace().small());
                    ui.label(format!("License: {}", model.descriptor.license.spdx));
                    let allowed = state.license_gate.allows(&model.descriptor.license.spdx);
                    ui.colored_label(if allowed { SUCCESS } else { WARNING }, format!("License gate: {}", if allowed { "allowed" } else { "review required" }));
                    ui.label(format!("Views: {}", model.views.iter().map(|view| view.name.as_str()).collect::<Vec<_>>().join(", ")));
                    for file in &model.descriptor.files {
                        ui.label(format!("{} · {} · required: {}", file.path, format_bytes(file.size_bytes), file.required));
                    }
                    if primary_icon_text_button(ui, OrbIcon::Check, "Verify manifest + required file checksums").clicked() {
                        state.verify_requested = Some(model.descriptor.id.clone());
                    }
                    if let Some(result) = state.verification.get(&model.descriptor.id) {
                        ui.label(result);
                    }
                });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label(RichText::new("Select an installed model to inspect it").color(TEXT_SECONDARY));
                });
            }
        });
    });
    notice(ui, &state.notice);
    if refresh {
        state.refresh(paths);
    }
    if load_catalog {
        state.load_catalog();
    }
}

fn matches_filter(descriptor: &ModelDescriptor, filter: &str) -> bool {
    let filter = filter.trim().to_ascii_lowercase();
    filter.is_empty()
        || descriptor.id.to_ascii_lowercase().contains(&filter)
        || descriptor.name.to_ascii_lowercase().contains(&filter)
        || format!("{:?}", descriptor.kind).to_ascii_lowercase().contains(&filter)
}
