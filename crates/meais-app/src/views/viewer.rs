use egui::{CollapsingHeader, ComboBox, DragValue, RichText, ScrollArea, TextEdit};
use meais_viewer::browser::{SortDirection, SortOrder};
use meais_viewer::formats::MediaFormat;
use meais_viewer::handoff::{ViewerHandoff, ViewerHandoffTarget};
use meais_viewer::viewport::{CompareMode, ShortcutAction};
use meais_viewer::{
    ClarityLimits, DynamicRange, EnlargeOutputFormat, EnlargeScale, ProvenanceStatus,
};

use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::state::{CrossTabQueue, ViewerViewState};
use crate::theme::{
    page_header, pill, section_header, show_card, ERROR, SPACE_3, SUCCESS, TEXT_SECONDARY,
};
use crate::ui::{
    drop_notice, drop_zone, empty_state, thumbnail_tile, DropSelection, DropTarget, EmptyState,
    ThumbnailCache,
};
use crate::views::{format_bytes, notice};

pub fn show(
    ui: &mut egui::Ui,
    state: &mut ViewerViewState,
    queue: &mut CrossTabQueue,
    thumbnails: &mut ThumbnailCache,
) {
    let mut action = None;
    ui.horizontal(|ui| {
        page_header(
            ui,
            "ViewCraft",
            Some("Fast browsing, inspection, restoration, and conversion"),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.checkbox(&mut state.inspector_open, "Inspector");
        });
    });
    crate::views::text_edit_row(ui, &mut state.folder_path, "Image folder", |ui| {
        ui.checkbox(&mut state.scan_options.include_videos, "Video");
        ui.checkbox(&mut state.scan_options.recursive, "Recursive");
        if primary_icon_text_button(ui, OrbIcon::Folder, "Open folder").clicked() {
            action = Some(Action::Scan);
        }
    });
    if let Some(selection) = drop_zone(
        ui,
        "viewer-folder-drop",
        "Drop an image folder",
        "Drop a folder or an image; multiple drops use the first suitable item",
        DropTarget::Folder,
    ) {
        action = Some(Action::FolderDrop(selection));
    }
    ui.add_space(SPACE_3);
    ui.horizontal(|ui| {
        if ui.text_edit_singleline(&mut state.filter_text).changed() {
            action = Some(Action::Filter);
        }
        ComboBox::from_id_salt("viewer-sort")
            .selected_text(format!(
                "{:?}",
                state
                    .index
                    .as_ref()
                    .map(|index| index.sort_order)
                    .unwrap_or(SortOrder::NaturalName)
            ))
            .show_ui(ui, |ui| {
                for order in [
                    SortOrder::Name,
                    SortOrder::NaturalName,
                    SortOrder::ModifiedTime,
                    SortOrder::Size,
                    SortOrder::Dimensions,
                    SortOrder::Extension,
                ] {
                    if ui.button(format!("{order:?}")).clicked() {
                        action = Some(Action::Sort(order));
                    }
                }
            });
        if icon_text_button(ui, OrbIcon::Refresh, "Toggle direction").clicked() {
            action = Some(Action::Direction);
        }
        if let Some(index) = &state.index {
            ui.label(format!(
                "{} visible / {} total",
                index.visible_len(),
                index.entries().len()
            ));
        }
    });
    ui.separator();
    let main_height = (ui.available_height() - 184.0).max(320.0);
    let thumbnails_width = 160.0;
    let inspector_width = if state.inspector_open { 280.0 } else { 0.0 };
    let viewport_width =
        (ui.available_width() - thumbnails_width - inspector_width - SPACE_3 * 3.0).max(320.0);
    if state.index.is_none() {
        show_card(ui, |ui| {
            if empty_state(
                ui,
                EmptyState::new(
                    OrbIcon::Folder,
                    "No folder open",
                    "Open an image folder to browse files and inspect their metadata.",
                )
                .action("Open folder"),
            ) {
                action = Some(Action::Scan);
            }
        });
    } else {
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(thumbnails_width, main_height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if let Some(index) = &state.index {
                                let thumbnail_window = index.thumbnail_window(80);
                                for visible_index in thumbnail_window.indices {
                                    if let Some(entry) = index.entry(visible_index) {
                                        let selected =
                                            index.selected_index() == Some(visible_index);
                                        let dimensions = entry
                                            .dimensions
                                            .map(|value| {
                                                format!(" · {}×{}", value.width, value.height)
                                            })
                                            .unwrap_or_default();
                                        let clicked = thumbnail_tile(
                                            ui,
                                            thumbnails,
                                            &entry.path,
                                            egui::vec2(136.0, 88.0),
                                            selected,
                                        )
                                        .clicked();
                                        if clicked
                                            || ui
                                                .selectable_label(
                                                    selected,
                                                    format!(
                                                        "{}{}\n{}",
                                                        entry.file_name,
                                                        dimensions,
                                                        format_bytes(entry.size_bytes)
                                                    ),
                                                )
                                                .clicked()
                                        {
                                            action = Some(Action::Select(visible_index));
                                        }
                                    }
                                }
                            }
                        });
                },
            );
            ui.separator();
            ui.allocate_ui_with_layout(
                egui::vec2(viewport_width, main_height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| viewport(ui, state, &mut action),
            );
            if state.inspector_open {
                ui.separator();
                ui.allocate_ui_with_layout(
                    egui::vec2(inspector_width, main_height),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| inspector(ui, state, &mut action),
                );
            }
        });
    }
    ui.add_space(SPACE_3);
    batch_panel(ui, state, &mut action);
    notice(ui, &state.notice);

    if let Some(action) = action {
        match action {
            Action::Scan => state.scan(),
            Action::FolderDrop(selection) => {
                let notice = drop_notice(&selection, "folder");
                if let Some(path) = selection.path {
                    state.open_folder(path);
                }
                if let Some(outcome) = state.notice.take() {
                    state.notice = Some(format!("{notice} · {outcome}"));
                } else {
                    state.notice = Some(notice);
                }
            }
            Action::Filter => state.apply_filter(),
            Action::Sort(order) => {
                let direction = state
                    .index
                    .as_ref()
                    .map(|index| index.sort_direction)
                    .unwrap_or(SortDirection::Ascending);
                state.sort(order, direction);
            }
            Action::Direction => {
                let (order, direction) = state
                    .index
                    .as_ref()
                    .map(|index| (index.sort_order, index.sort_direction))
                    .unwrap_or((SortOrder::NaturalName, SortDirection::Ascending));
                state.sort(
                    order,
                    match direction {
                        SortDirection::Ascending => SortDirection::Descending,
                        SortDirection::Descending => SortDirection::Ascending,
                    },
                );
            }
            Action::Select(index) => state.select(index),
            Action::View(view_action) => {
                let image = state
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.dimensions)
                    .unwrap_or_default();
                let window = meais_viewer::ImageDimensions {
                    width: 1000,
                    height: 700,
                };
                if let Err(error) = state.viewport.apply_view_action(view_action, image, window) {
                    state.notice = Some(error.to_string());
                }
            }
            Action::Slideshow => {
                if state.viewport.slideshow.paused {
                    let count = state.index.as_ref().map_or(0, |index| index.visible_len());
                    if let Some(selected) = state.viewport.slideshow.start(count) {
                        state.select(selected);
                    }
                } else {
                    state.viewport.slideshow.pause();
                }
            }
            Action::Enlarge => match state.enlarge_request() {
                Ok(request) => {
                    state.notice = Some(format!(
                        "Enlarge plan ready: {}× · {}",
                        request.scale.factor(),
                        request.output_path.display()
                    ))
                }
                Err(error) => state.notice = Some(error),
            },
            Action::Clarity => match state.clarity_request() {
                Ok(request) => {
                    state.notice = Some(format!(
                        "Clarity plan ready: {}",
                        request.output_path.display()
                    ))
                }
                Err(error) => state.notice = Some(error),
            },
            Action::Batch => state.plan_batch(),
            Action::Handoff(target) => {
                if let Some(path) = state.selected_path() {
                    let mut handoff = ViewerHandoff::new(path);
                    handoff.metadata = state.metadata.clone();
                    handoff.provenance = state
                        .provenance
                        .as_ref()
                        .and_then(|badge| badge.record.clone());
                    let result = match target {
                        ViewerHandoffTarget::Chat => queue.viewer_dispatcher.send_to_chat(handoff),
                        ViewerHandoffTarget::CanvasImages => {
                            queue.viewer_dispatcher.send_to_canvas(handoff)
                        }
                        ViewerHandoffTarget::Dubbing => {
                            queue.viewer_dispatcher.send_to_dubbing(handoff)
                        }
                    };
                    match result {
                        Ok(envelope) => {
                            queue.remember_viewer(envelope);
                            state.notice = Some("Viewer handoff queued".into());
                        }
                        Err(error) => state.notice = Some(error.to_string()),
                    }
                }
            }
        }
    }
}

fn viewport(ui: &mut egui::Ui, state: &mut ViewerViewState, action: &mut Option<Action>) {
    ui.vertical(|ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            for (label, view_action) in [
                ("−", ShortcutAction::ZoomOut),
                ("Fit", ShortcutAction::FitToWindow),
                ("1:1", ShortcutAction::ActualSize),
                ("+", ShortcutAction::ZoomIn),
                ("Rotate", ShortcutAction::RotateClockwise),
            ] {
                if ui.button(label).clicked() {
                    *action = Some(Action::View(view_action));
                }
            }
            ComboBox::from_id_salt("compare-mode")
                .selected_text(format!("{:?}", state.viewport.compare.mode))
                .show_ui(ui, |ui| {
                    for mode in [
                        CompareMode::Off,
                        CompareMode::SplitVertical,
                        CompareMode::SplitHorizontal,
                        CompareMode::SideBySide,
                        CompareMode::Blink,
                    ] {
                        ui.selectable_value(
                            &mut state.viewport.compare.mode,
                            mode,
                            format!("{mode:?}"),
                        );
                    }
                });
            if icon_text_button(
                ui,
                if state.viewport.slideshow.paused {
                    OrbIcon::Play
                } else {
                    OrbIcon::Stop
                },
                if state.viewport.slideshow.paused {
                    "Slideshow"
                } else {
                    "Pause"
                },
            )
            .clicked()
            {
                *action = Some(Action::Slideshow);
            }
            ui.checkbox(&mut state.viewport.checkerboard.enabled, "Checkerboard");
        });
        let image = state
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.dimensions)
            .unwrap_or_default();
        let scale = state.viewport.effective_scale(
            image,
            meais_viewer::ImageDimensions {
                width: 1000,
                height: 700,
            },
        );
        ui.label(format!(
            "Zoom {:.0}% · pan {:.0}, {:.0} · rotation {}° · {:?}",
            scale * 100.0,
            state.viewport.pan.x,
            state.viewport.pan.y,
            state.viewport.rotation.degrees(),
            state.viewport.compare.mode
        ));
        let preview_height = (ui.available_height() - 64.0).max(240.0);
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width().max(200.0), preview_height),
            egui::Sense::drag(),
        );
        ui.painter().rect_filled(rect, 8.0, crate::theme::CANVAS);
        ui.painter().rect_stroke(
            rect,
            8.0,
            egui::Stroke::new(1.0_f32, crate::theme::BORDER),
            egui::StrokeKind::Middle,
        );
        if state.viewport.checkerboard.enabled {
            let cell = state.viewport.checkerboard.cell_size.max(4) as f32;
            let mut row = 0;
            let mut y = rect.top();
            while y < rect.bottom() {
                let mut column = 0;
                let mut x = rect.left();
                while x < rect.right() {
                    if (row + column) % 2 == 0 {
                        let tile =
                            egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(cell, cell))
                                .intersect(rect);
                        ui.painter().rect_filled(tile, 0.0, crate::theme::PANEL);
                    }
                    x += cell;
                    column += 1;
                }
                y += cell;
                row += 1;
            }
        }
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            state
                .selected_path()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "Select an item to inspect".into()),
            egui::FontId::proportional(15.0),
            TEXT_SECONDARY,
        );
        if response.dragged() {
            let delta = response.drag_delta();
            if let Err(error) = state.viewport.pan_by(delta.x, delta.y) {
                state.notice = Some(error.to_string());
            }
        }
        if response.hovered() {
            let wheel = ui.input(|input| input.smooth_scroll_delta.y);
            if wheel != 0.0 {
                if let Err(error) = state.viewport.zoom_wheel(
                    wheel / 120.0,
                    image,
                    meais_viewer::ImageDimensions {
                        width: 1000,
                        height: 700,
                    },
                ) {
                    state.notice = Some(error.to_string());
                }
            }
        }
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Chat, "Send to Chat").clicked() {
                *action = Some(Action::Handoff(ViewerHandoffTarget::Chat));
            }
            if icon_text_button(ui, OrbIcon::Images, "Send to Canvas").clicked() {
                *action = Some(Action::Handoff(ViewerHandoffTarget::CanvasImages));
            }
            if icon_text_button(ui, OrbIcon::Dubbing, "Send to Dubbing").clicked() {
                *action = Some(Action::Handoff(ViewerHandoffTarget::Dubbing));
            }
        });
    });
}

fn inspector(ui: &mut egui::Ui, state: &mut ViewerViewState, action: &mut Option<Action>) {
    ui.vertical(|ui| {
        ui.set_min_width(280.0);
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .max_height(ui.available_height().max(320.0))
            .show(ui, |ui| {
                section_header(ui, "Inspector", None);
                if let Some(metadata) = &state.metadata {
                    CollapsingHeader::new("Details").show(ui, |ui| {
                        ui.label(format!(
                            "{} · {}",
                            metadata.path.display(),
                            format_bytes(metadata.file_size_bytes)
                        ));
                        for (key, value) in &metadata.exif.fields {
                            ui.label(
                                RichText::new(format!("{key}: {value}"))
                                    .small()
                                    .color(TEXT_SECONDARY),
                            );
                        }
                    });
                    if let Some(dimensions) = metadata.dimensions {
                        ui.label(format!(
                            "{} × {} · ratio {:.3}",
                            dimensions.width,
                            dimensions.height,
                            dimensions.aspect_ratio().unwrap_or(0.0)
                        ));
                    }
                    ui.label(format!("Format: {:?}", metadata.format));
                    ui.label(format!(
                        "Color profile: {} · {}",
                        metadata.color.has_profile(),
                        metadata
                            .color
                            .description
                            .as_deref()
                            .unwrap_or("not described")
                    ));
                    if let Some(orientation) = metadata.exif.orientation {
                        ui.label(format!("EXIF orientation: {orientation}"));
                    }
                    if let Some(histogram) = &state.histogram {
                        ui.label(format!(
                            "Histogram: {} pixels · RGB + luma · 256 bins",
                            histogram.total_pixels
                        ));
                        let normalized = meais_viewer::Histogram::normalized(&histogram.luma);
                        let peak = normalized.iter().copied().fold(0.0_f32, f32::max);
                        ui.add(egui::ProgressBar::new(peak).text("Luma histogram decoded"));
                    }
                }
                if let Some(badge) = &state.provenance {
                    let color = if badge.is_trustworthy() {
                        SUCCESS
                    } else if badge.status == ProvenanceStatus::Missing {
                        TEXT_SECONDARY
                    } else {
                        ERROR
                    };
                    ui.colored_label(
                        color,
                        format!(
                            "Provenance: {:?} · hash {:?}",
                            badge.status, badge.hash_status
                        ),
                    );
                    if let Some(record) = &badge.record {
                        ui.label(format!(
                            "{} · {} · {}",
                            record.id, record.tab, record.model_id
                        ));
                    }
                    if let Some(message) = &badge.message {
                        ui.colored_label(ERROR, message);
                    }
                }
                ui.separator();
                section_header(ui, "Enlarge", None);
                crate::views::text_edit_row(
                    ui,
                    &mut state.worker_model_id,
                    "MDL upscaler ID",
                    |ui| {
                        ComboBox::from_id_salt("enlarge-scale")
                            .selected_text(format!("{}×", state.enlarge_scale.factor()))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut state.enlarge_scale,
                                    EnlargeScale::X4,
                                    "4×",
                                );
                                ui.selectable_value(
                                    &mut state.enlarge_scale,
                                    EnlargeScale::X8,
                                    "8×",
                                );
                            });
                    },
                );
                ui.add(
                    TextEdit::singleline(&mut state.enlarge_output)
                        .hint_text("Enlarge output")
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    ui.add(
                        DragValue::new(&mut state.enlarge_tiles)
                            .prefix("Tile ")
                            .range(64..=4096),
                    );
                    ui.checkbox(&mut state.face_enhance, "Face enhance");
                    ComboBox::from_id_salt("enlarge-format")
                        .selected_text(format!("{:?}", state.enlarge_format))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.enlarge_format,
                                EnlargeOutputFormat::Png,
                                "PNG",
                            );
                            ui.selectable_value(
                                &mut state.enlarge_format,
                                EnlargeOutputFormat::Avif,
                                "AVIF",
                            );
                        });
                });
                if primary_icon_text_button(ui, OrbIcon::Play, "Build Enlarge worker plan")
                    .clicked()
                {
                    *action = Some(Action::Enlarge);
                }
                ui.separator();
                section_header(ui, "Clarity", Some("SDR, non-generative restoration"));
                ui.add(
                    TextEdit::singleline(&mut state.clarity_output)
                        .hint_text("Clarity output")
                        .desired_width(f32::INFINITY),
                );
                ui.add(
                    DragValue::new(&mut state.clarity.denoise_strength)
                        .prefix("Denoise ")
                        .range(0.0..=1.0)
                        .fixed_decimals(2),
                );
                ui.add(
                    DragValue::new(&mut state.clarity.deblock_strength)
                        .prefix("Deblock ")
                        .range(0.0..=1.0)
                        .fixed_decimals(2),
                );
                ui.add(
                    DragValue::new(&mut state.clarity.sharpen_strength)
                        .prefix("Sharpen ")
                        .range(0.0..=ClarityLimits::STRICT.max_sharpen_strength)
                        .fixed_decimals(2),
                );
                ui.checkbox(&mut state.clarity.preserve_grain, "Preserve grain");
                ui.label(
                    RichText::new(format!(
                        "{:?} only · interpolation and generated detail disabled",
                        DynamicRange::Sdr
                    ))
                    .small()
                    .color(TEXT_SECONDARY),
                );
                if primary_icon_text_button(ui, OrbIcon::Play, "Build Clarity worker plan")
                    .clicked()
                {
                    *action = Some(Action::Clarity);
                }
            });
    });
}

fn batch_panel(ui: &mut egui::Ui, state: &mut ViewerViewState, action: &mut Option<Action>) {
    show_card(ui, |ui| {
        section_header(
            ui,
            "Batch convert",
            Some("Plan all indexed inputs without executing writes"),
        );
        ui.label("Output");
        crate::views::path_edit_row(
            ui,
            &mut state.batch.output_directory,
            "Output directory",
            |ui| {
                ComboBox::from_id_salt("batch-format")
                    .selected_text(state.batch.encoder.format.canonical_extension())
                    .show_ui(ui, |ui| {
                        for format in [
                            MediaFormat::Webp,
                            MediaFormat::Png,
                            MediaFormat::Jpeg,
                            MediaFormat::Avif,
                            MediaFormat::Gif,
                            MediaFormat::Bmp,
                            MediaFormat::Tiff,
                        ] {
                            ui.selectable_value(
                                &mut state.batch.encoder.format,
                                format,
                                format.canonical_extension(),
                            );
                        }
                    });
            },
        );
        ui.horizontal_wrapped(|ui| {
            ui.add(
                TextEdit::singleline(&mut state.batch.naming_template).hint_text("{name}-{index}"),
            );
            ui.checkbox(&mut state.batch.preserve_provenance, "Preserve provenance");
            ui.checkbox(&mut state.batch.dry_run, "Dry run");
            if primary_icon_text_button(ui, OrbIcon::Play, "Build batch plan").clicked() {
                *action = Some(Action::Batch);
            }
        });
        if let Some(plan) = &state.batch_plan {
            pill(
                ui,
                format!(
                    "{} planned · {} skipped",
                    plan.planned_count(),
                    plan.skipped_count()
                ),
            );
        }
    });
}

enum Action {
    Scan,
    FolderDrop(DropSelection),
    Filter,
    Sort(SortOrder),
    Direction,
    Select(usize),
    View(ShortcutAction),
    Slideshow,
    Enlarge,
    Clarity,
    Batch,
    Handoff(ViewerHandoffTarget),
}
