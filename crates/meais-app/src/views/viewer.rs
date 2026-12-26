use egui::{CollapsingHeader, ComboBox, DragValue, RichText, ScrollArea, TextEdit};
use meais_viewer::browser::{SortDirection, SortOrder};
use meais_viewer::formats::MediaFormat;
use meais_viewer::handoff::{ViewerHandoff, ViewerHandoffTarget};
use meais_viewer::viewport::{CompareMode, ShortcutAction};
use meais_viewer::{
    ClarityLimits, ClarityMediaKind, EnlargeOutputFormat, EnlargeScale, ProvenanceStatus,
};

use crate::i18n::{message, t, Language};
use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::{CrossTabQueue, QualityPreset, ViewerViewState};
use crate::theme::{
    pill, section_header, show_card, ERROR, SPACE_2, SPACE_3, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui::{
    drop_notice, drop_zone, empty_state, job_progress_card, thumbnail_tile, DropSelection,
    DropTarget, EmptyState, ThumbnailCache,
};
use crate::views::{file_name_label, folder_picker_row, format_bytes, notice, quality_combo};

#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ViewerViewState,
    queue: &mut CrossTabQueue,
    thumbnails: &mut ThumbnailCache,
    jobs: &mut JobsState,
    reduced_motion: bool,
    quality_preset: &mut QualityPreset,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    let mut action = None;
    ScrollArea::vertical()
        .id_salt("viewer-workspace-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(tr("Viewer"))
                        .size(18.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.checkbox(&mut state.inspector_open, tr("Inspector"));
                });
            });
            ui.label(RichText::new(tr("Image folder")).color(TEXT_PRIMARY));
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    TextEdit::singleline(&mut state.folder_path)
                        .hint_text(tr("Image folder"))
                        .desired_width(320.0),
                );
                if primary_icon_text_button(ui, OrbIcon::Folder, tr("Open folder")).clicked() {
                    action = Some(Action::Scan);
                }
                if icon_text_button(ui, OrbIcon::Folder, tr("Choose folder...")).clicked() {
                    if let Some(folder) = crate::views::native_pick_folder(std::path::Path::new(
                        state.folder_path.trim(),
                    )) {
                        state.open_folder(folder);
                    }
                }
            });
            if expert_mode {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut state.scan_options.include_videos, tr("Video"));
                    ui.checkbox(&mut state.scan_options.recursive, tr("Recursive"));
                });
            }
            if let Some(selection) = drop_zone(
                ui,
                "viewer-folder-drop",
                language,
                tr("Drop an image folder"),
                tr("Drop a folder or an image; multiple drops use the first suitable item"),
                DropTarget::Folder,
            ) {
                action = Some(Action::FolderDrop(selection));
            }
            ui.add_space(SPACE_3);
            ui.horizontal_wrapped(|ui| {
                ui.label(tr("Filter files"));
                let filter = ui.add(
                    TextEdit::singleline(&mut state.filter_text)
                        .hint_text(tr("Filter by file name…"))
                        .desired_width(220.0),
                );
                if filter.changed() {
                    action = Some(Action::Filter);
                }
                ComboBox::from_id_salt("viewer-sort")
                    .selected_text(message(
                        language,
                        &format!(
                            "{:?}",
                            state
                                .index
                                .as_ref()
                                .map(|index| index.sort_order)
                                .unwrap_or(SortOrder::NaturalName)
                        ),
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
                            if ui
                                .button(message(language, &format!("{order:?}")))
                                .clicked()
                            {
                                action = Some(Action::Sort(order));
                            }
                        }
                    });
                if icon_text_button(ui, OrbIcon::Refresh, tr("Toggle direction")).clicked() {
                    action = Some(Action::Direction);
                }
                if let Some(index) = &state.index {
                    ui.label(format!(
                        "{}: {} / {}: {}",
                        tr("Visible"),
                        index.visible_len(),
                        tr("Total"),
                        index.entries().len()
                    ));
                }
            });
            ui.separator();
            let main_height = 340.0_f32;
            let thumbnails_width = 160.0;
            let inspector_width = if state.inspector_open { 280.0 } else { 0.0 };
            let viewport_width =
                (ui.available_width() - thumbnails_width - inspector_width - SPACE_3 * 3.0)
                    .max(320.0);
            if state.index.is_none() {
                show_card(ui, |ui| {
                    if empty_state(
                        ui,
                        EmptyState::new(
                            OrbIcon::Folder,
                            tr("No folder open"),
                            tr("Open an image folder to browse files and inspect their metadata."),
                        )
                        .action(tr("Open folder")),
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
                                                        format!(
                                                            " · {}×{}",
                                                            value.width, value.height
                                                        )
                                                    })
                                                    .unwrap_or_default();
                                                let clicked = thumbnail_tile(
                                                    ui,
                                                    language,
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
                        |ui| viewport(ui, language, state, &mut action),
                    );
                    if state.inspector_open {
                        ui.separator();
                        ui.allocate_ui_with_layout(
                            egui::vec2(inspector_width, main_height),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| inspector(ui, language, state, &mut action, expert_mode),
                        );
                    }
                });
            }
            ui.add_space(SPACE_3);
            batch_panel(
                ui,
                language,
                state,
                &mut action,
                quality_preset,
                expert_mode,
            );
            if let Some(progress) = &jobs.viewer.progress {
                ui.add_space(SPACE_3);
                if job_progress_card(ui, language, progress, reduced_motion) {
                    jobs.cancel_viewer();
                }
            }
            notice(ui, language, &state.notice);
        });

    if let Some(action) = action {
        match action {
            Action::Scan => state.scan(),
            Action::FolderDrop(selection) => {
                let notice = drop_notice(language, &selection, tr("folder"));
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
            Action::Enlarge => state.start_enlarge(jobs),
            Action::Clarity => state.start_clarity(jobs),
            Action::Batch => {
                apply_viewer_quality(*quality_preset, state);
                state.start_batch(jobs);
            }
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

fn viewport(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ViewerViewState,
    action: &mut Option<Action>,
) {
    let tr = |text| t(language, text);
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
                if ui.button(tr(label)).clicked() {
                    *action = Some(Action::View(view_action));
                }
            }
            ComboBox::from_id_salt("compare-mode")
                .selected_text(message(
                    language,
                    &format!("{:?}", state.viewport.compare.mode),
                ))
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
                            message(language, &format!("{mode:?}")),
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
                    tr("Slideshow")
                } else {
                    tr("Pause")
                },
            )
            .clicked()
            {
                *action = Some(Action::Slideshow);
            }
            ui.checkbox(&mut state.viewport.checkerboard.enabled, tr("Checkerboard"));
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
            "{} {:.0}% · {} {:.0}, {:.0} · {} {}° · {}",
            tr("Zoom"),
            scale * 100.0,
            tr("pan"),
            state.viewport.pan.x,
            state.viewport.pan.y,
            tr("rotation"),
            state.viewport.rotation.degrees(),
            message(language, &format!("{:?}", state.viewport.compare.mode))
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
                .and_then(|path| file_name_label(&path.to_string_lossy()))
                .unwrap_or_else(|| tr("Select an item to inspect").into()),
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
            if icon_text_button(ui, OrbIcon::Chat, tr("Send to Chat")).clicked() {
                *action = Some(Action::Handoff(ViewerHandoffTarget::Chat));
            }
            if icon_text_button(ui, OrbIcon::Images, tr("Send to Canvas")).clicked() {
                *action = Some(Action::Handoff(ViewerHandoffTarget::CanvasImages));
            }
            if icon_text_button(ui, OrbIcon::Dubbing, tr("Send to Dub Studio")).clicked() {
                *action = Some(Action::Handoff(ViewerHandoffTarget::Dubbing));
            }
        });
    });
}

fn inspector(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ViewerViewState,
    action: &mut Option<Action>,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    ui.vertical(|ui| {
        ui.set_min_width(280.0);
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .max_height(ui.available_height().max(320.0))
            .show(ui, |ui| {
                section_header(ui, tr("Inspector"), None);
                if let Some(metadata) = &state.metadata {
                    CollapsingHeader::new(tr("Details")).show(ui, |ui| {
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
                            "{} × {} · {} {:.3}",
                            dimensions.width,
                            dimensions.height,
                            tr("ratio"),
                            dimensions.aspect_ratio().unwrap_or(0.0)
                        ));
                    }
                    ui.label(format!("{}: {:?}", tr("Format"), metadata.format));
                    ui.label(format!(
                        "{}: {} · {}",
                        tr("Color profile"),
                        if metadata.color.has_profile() {
                            tr("yes")
                        } else {
                            tr("no")
                        },
                        metadata
                            .color
                            .description
                            .as_deref()
                            .unwrap_or_else(|| tr("not described"))
                    ));
                    if let Some(orientation) = metadata.exif.orientation {
                        ui.label(format!("{}: {orientation}", tr("EXIF orientation")));
                    }
                    if let Some(histogram) = &state.histogram {
                        ui.label(format!(
                            "{}: {} · RGB + luma · 256",
                            tr("Histogram"),
                            histogram.total_pixels
                        ));
                        let normalized = meais_viewer::Histogram::normalized(&histogram.luma);
                        let peak = normalized.iter().copied().fold(0.0_f32, f32::max);
                        ui.add(egui::ProgressBar::new(peak).text(tr("Luma histogram decoded")));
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
                            "{}: {} · {}: {}",
                            tr("Provenance"),
                            message(language, &format!("{:?}", badge.status)),
                            tr("hash"),
                            message(language, &format!("{:?}", badge.hash_status))
                        ),
                    );
                    if let Some(record) = &badge.record {
                        ui.label(format!(
                            "{} · {} · {}",
                            record.id, record.tab, record.model_id
                        ));
                    }
                    if let Some(message) = &badge.message {
                        ui.colored_label(ERROR, crate::i18n::message(language, message));
                    }
                }
                ui.separator();
                section_header(ui, tr("Enlarge"), None);
                if expert_mode {
                    ui.add(
                        TextEdit::singleline(&mut state.worker_model_id)
                            .hint_text(tr("MDL upscaler ID"))
                            .desired_width(f32::INFINITY),
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    ComboBox::from_id_salt("enlarge-scale")
                        .selected_text(format!("{}×", state.enlarge_scale.factor()))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut state.enlarge_scale, EnlargeScale::X4, "4×");
                            ui.selectable_value(&mut state.enlarge_scale, EnlargeScale::X8, "8×");
                        });
                    ui.checkbox(&mut state.face_enhance, tr("Face enhance"));
                });
                if expert_mode {
                    ui.add(
                        TextEdit::singleline(&mut state.enlarge_output)
                            .hint_text(tr("Enlarge output"))
                            .desired_width(f32::INFINITY),
                    );
                    ui.add(
                        DragValue::new(&mut state.enlarge_tiles)
                            .prefix("Tile ")
                            .range(64..=4096),
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    ComboBox::from_id_salt("enlarge-format")
                        .selected_text(format!("{:?}", state.enlarge_format))
                        .show_ui(ui, |ui| {
                            for format in [
                                EnlargeOutputFormat::Webp,
                                EnlargeOutputFormat::Avif,
                                EnlargeOutputFormat::Png,
                                EnlargeOutputFormat::Jpeg,
                            ] {
                                ui.selectable_value(
                                    &mut state.enlarge_format,
                                    format,
                                    format.extension().to_ascii_uppercase(),
                                );
                            }
                        });
                });
                if icon_text_button(ui, OrbIcon::Play, tr("Enlarge")).clicked() {
                    *action = Some(Action::Enlarge);
                }
                ui.separator();
                section_header(
                    ui,
                    tr("Clarity"),
                    Some(tr("SDR, non-generative restoration")),
                );
                if expert_mode {
                    ui.add(
                        TextEdit::singleline(&mut state.clarity_output)
                            .hint_text(tr("Clarity output"))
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
                }
                if expert_mode && matches!(state.clarity.media_kind, ClarityMediaKind::Video) {
                    ComboBox::from_id_salt("clarity-video-codec")
                        .selected_text(format!("{:?}", state.clarity.video_codec))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.clarity.video_codec,
                                meais_viewer::clarity::encode::VideoCodec::Av1,
                                tr("AV1 (auto hardware / SVT fallback)"),
                            );
                            ui.selectable_value(
                                &mut state.clarity.video_codec,
                                meais_viewer::clarity::encode::VideoCodec::Hevc,
                                tr("HEVC (fast NVENC / AV1 fallback)"),
                            );
                        });
                }
                ui.checkbox(&mut state.clarity.preserve_grain, tr("Preserve grain"));
                ui.label(
                    RichText::new(format!(
                        "SDR · {}",
                        tr("interpolation and generated detail disabled")
                    ))
                    .small()
                    .color(TEXT_SECONDARY),
                );
                if icon_text_button(ui, OrbIcon::Play, tr("Run Clarity")).clicked() {
                    *action = Some(Action::Clarity);
                }
            });
    });
}

fn apply_viewer_quality(preset: QualityPreset, state: &mut ViewerViewState) {
    let (jpeg_quality, avif_quality) = match preset {
        QualityPreset::Low => (75, 60),
        QualityPreset::Medium => (85, 75),
        QualityPreset::Optimal => (90, 80),
        QualityPreset::High => (96, 95),
    };
    state.batch.encoder.jpeg_quality = jpeg_quality;
    state.batch.encoder.avif_quality = avif_quality;
}

fn batch_panel(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut ViewerViewState,
    action: &mut Option<Action>,
    quality_preset: &mut QualityPreset,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Batch convert"),
            Some(tr(
                "Convert indexed images and write them to the output directory",
            )),
        );
        if let Some(folder) = folder_picker_row(
            ui,
            language,
            tr("Output folder"),
            &state.batch.output_directory,
        ) {
            state.batch.output_directory = folder;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Format"));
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
            if icon_text_button(ui, OrbIcon::Play, tr("Convert images")).clicked() {
                *action = Some(Action::Batch);
            }
        });
        quality_combo(ui, "viewer-batch-quality", language, quality_preset);
        if expert_mode {
            ui.horizontal_wrapped(|ui| {
                ui.label(tr("Output"));
                crate::views::path_edit_row(
                    ui,
                    &mut state.batch.output_directory,
                    tr("Output directory"),
                    |_ui| {},
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    TextEdit::singleline(&mut state.batch.naming_template)
                        .hint_text("{name}-{index}"),
                );
                ui.checkbox(
                    &mut state.batch.preserve_provenance,
                    tr("Preserve provenance"),
                );
            });
        }
        if let Some(plan) = &state.batch_plan {
            ui.add_space(SPACE_2);
            pill(
                ui,
                format!(
                    "{}: {} · {}: {}",
                    tr("Planned"),
                    plan.planned_count(),
                    tr("Skipped"),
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
