use egui::{ComboBox, RichText, ScrollArea, TextEdit};
use meais_books::audiobook::model::ExportFormat;
use meais_books::plotweaver::continuity::ContinuitySeverity;
use meais_books::plotweaver::export::ManuscriptFormat;
use std::path::{Path, PathBuf};

use crate::i18n::{message, t, Language};
use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::{BooksMode, BooksViewState, QualityPreset};
use crate::theme::{
    pill, section_header, show_card, ERROR, HONEY, SPACE_2, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
    WARNING,
};
use crate::ui::{drop_notice, drop_zone, DropTarget};
use crate::views::{
    file_name_label, folder_picker_row, format_duration, native_pick_file, notice, quality_combo,
};

pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut BooksViewState,
    jobs: &mut JobsState,
    reduced_motion: bool,
    quality_preset: &mut QualityPreset,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    let mut action = None;
    ScrollArea::vertical()
        .id_salt("books-workspace-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(
                    &mut state.mode,
                    BooksMode::Audiobook,
                    tr("Audiobook Pipeline"),
                );
                ui.selectable_value(
                    &mut state.mode,
                    BooksMode::Plotweaver,
                    tr("Plotweaver Studio"),
                );
            });
            ui.add_space(SPACE_2);
            let mut cancel_books = false;
            match state.mode {
                BooksMode::Audiobook => audiobook(
                    ui,
                    language,
                    state,
                    &mut action,
                    &mut cancel_books,
                    reduced_motion,
                    jobs.books.progress.as_ref(),
                    jobs.books.is_running(),
                    quality_preset,
                    expert_mode,
                ),
                BooksMode::Plotweaver => {
                    plotweaver(ui, language, state, &mut action, expert_mode);
                }
            }
            notice(ui, language, &state.notice);
            if cancel_books {
                jobs.cancel_books();
            }
        });
    if let Some(action) = action {
        match action {
            Action::LoadBook => state.load_book(),
            Action::Queue => state.start_queue_chapter(jobs),
            Action::ResumeQueue => state.resume_queue(jobs),
            Action::Assemble => state.start_assembly(jobs),
            Action::StopPlayback => state.stop_playback(),
            Action::Playback => {
                let start = state.playback.as_ref().is_some_and(|playback| {
                    matches!(
                        playback.status,
                        meais_books::audiobook::playback::PlaybackStatus::Stopped
                            | meais_books::audiobook::playback::PlaybackStatus::Ended
                    )
                });
                state.playback_pending = state.toggle_playback();
                if start {
                    if let Some(parameters) = state.playback_parameters() {
                        jobs.playback_pending = Some(parameters);
                        if let Some(playback) = state.playback.as_mut() {
                            playback.set_buffering(true);
                        }
                    }
                }
            }
            Action::CreatePlot => state.create_plot(),
            Action::LoadPlot => state.load_plot(),
            Action::SavePlot => state.save_plot(),
            Action::AddEntity => state.add_entity(),
            Action::AddDraft => state.add_draft(),
            Action::Check => state.check_continuity(),
            Action::Export => state.export_manuscript(),
        }
    }
}

fn audiobook_format_label(format: ExportFormat) -> String {
    format!("{format:?}").to_ascii_uppercase()
}

fn apply_audiobook_quality(preset: QualityPreset, state: &mut BooksViewState) {
    let format = match preset {
        QualityPreset::Low => ExportFormat::Mp3,
        QualityPreset::Medium => ExportFormat::Mp3,
        QualityPreset::Optimal => ExportFormat::M4b,
        QualityPreset::High => ExportFormat::Flac,
    };
    state.audiobook_format = format;
    let path = PathBuf::from(state.audiobook_output.trim());
    let updated = path.with_extension(format.extension());
    state.audiobook_output = updated.to_string_lossy().into_owned();
}

fn file_in_folder(folder: &Path, current_path: &str, default_name: &str) -> String {
    let name = Path::new(current_path.trim())
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_else(|| default_name.into());
    folder.join(name).to_string_lossy().into_owned()
}

#[allow(clippy::too_many_arguments)]
fn audiobook(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut BooksViewState,
    action: &mut Option<Action>,
    cancel_books: &mut bool,
    reduced_motion: bool,
    progress: Option<&crate::ui::JobProgress>,
    running: bool,
    quality_preset: &mut QualityPreset,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    show_card(ui, |ui| {
        section_header(ui, tr("Source document"), Some("TXT, FB2, EPUB, DOCX"));
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Book file"));
            let label = file_name_label(&state.source_path)
                .unwrap_or_else(|| tr("No file selected").to_owned());
            ui.label(RichText::new(label).color(TEXT_PRIMARY).strong());
            if icon_text_button(ui, OrbIcon::Folder, tr("Choose file...")).clicked() {
                let initial = PathBuf::from(state.source_path.trim());
                let title = tr("Choose file...");
                if let Some(path) = native_pick_file(&initial, title) {
                    state.source_path = path.to_string_lossy().into_owned();
                    *action = Some(Action::LoadBook);
                }
            }
        });
        if let Some(selection) = drop_zone(
            ui,
            "book-file-drop",
            language,
            tr("Book file"),
            "TXT, FB2, EPUB, DOCX",
            DropTarget::Document,
        ) {
            if let Some(path) = &selection.path {
                let _ = drop_notice(language, &selection, tr("Book file"));
                state.source_path = path.to_string_lossy().into_owned();
                *action = Some(Action::LoadBook);
            }
        }
        ui.add_space(SPACE_2);
        let output_path = PathBuf::from(state.audiobook_output.trim());
        if let Some(folder) = folder_picker_row(
            ui,
            language,
            tr("Save folder"),
            output_path.parent().unwrap_or_else(|| Path::new(".")),
        ) {
            state.audiobook_output =
                file_in_folder(&folder, &state.audiobook_output, "audiobook.m4b");
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Format"));
            ComboBox::from_id_salt("audiobook-format")
                .selected_text(audiobook_format_label(state.audiobook_format))
                .show_ui(ui, |ui| {
                    for format in [
                        ExportFormat::Mp3,
                        ExportFormat::Opus,
                        ExportFormat::Flac,
                        ExportFormat::M4b,
                        ExportFormat::Wav,
                    ] {
                        if ui
                            .selectable_value(
                                &mut state.audiobook_format,
                                format,
                                audiobook_format_label(format),
                            )
                            .clicked()
                        {
                            state.audiobook_output = PathBuf::from(state.audiobook_output.trim())
                                .with_extension(format.extension())
                                .to_string_lossy()
                                .into_owned();
                        }
                    }
                });
            ui.label(tr("Voice"));
            ComboBox::from_id_salt("book-voice")
                .selected_text(
                    state
                        .selected_voice
                        .and_then(|id| state.voices.iter().find(|voice| voice.id == id))
                        .map(|voice| voice.name.as_str())
                        .unwrap_or_else(|| tr("No voice profile")),
                )
                .show_ui(ui, |ui| {
                    for voice in &state.voices {
                        ui.selectable_value(&mut state.selected_voice, Some(voice.id), &voice.name);
                    }
                });
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut state.prepare_with_llm, "Prepare text with local LLM");
            if state.prepare_with_llm {
                ui.label("Source");
                ui.add(
                    TextEdit::singleline(&mut state.prep_source_lang)
                        .hint_text("auto")
                        .desired_width(60.0),
                );
                ui.label("Target");
                ui.add(TextEdit::singleline(&mut state.prep_target_lang).desired_width(60.0));
            }
        });
        if state.voices.is_empty() {
            ui.label(RichText::new(tr("Train voices in LoRA Studio")).color(HONEY));
        }
        if quality_combo(ui, "books-quality-preset", language, quality_preset) {
            apply_audiobook_quality(*quality_preset, state);
        }
        if *quality_preset == QualityPreset::Optimal {
            ui.label(
                RichText::new(tr("Recommended for this computer"))
                    .small()
                    .color(TEXT_SECONDARY),
            );
        }
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            let can_start = state.book.is_some() && !running;
            if ui
                .add_enabled_ui(can_start, |ui| {
                    primary_icon_text_button(ui, OrbIcon::Play, tr("Start narration"))
                })
                .inner
                .clicked()
            {
                *action = Some(Action::Queue);
            }
            if !state.narration_queue.is_empty()
                && ui
                    .add_enabled_ui(!running, |ui| {
                        icon_text_button(ui, OrbIcon::Refresh, tr("Resume narration"))
                    })
                    .inner
                    .clicked()
            {
                *action = Some(Action::ResumeQueue);
            }
            if state.book.is_none() {
                ui.label(RichText::new(tr("Choose a book file to start")).color(TEXT_SECONDARY));
            } else {
                ui.label(
                    RichText::new(format!("{}: {}", tr("Queued"), state.narration_queue.len()))
                        .color(TEXT_SECONDARY),
                );
            }
        });
        if expert_mode {
            ui.separator();
            crate::views::text_edit_row(ui, &mut state.source_path, "TXT, FB2, EPUB, DOCX", |ui| {
                if icon_text_button(ui, OrbIcon::Folder, tr("Ingest book")).clicked() {
                    *action = Some(Action::LoadBook);
                }
            });
            ui.checkbox(
                &mut state.apply_russian_stress,
                tr("Russian stress dictionary"),
            );
            ui.checkbox(&mut state.normalize_text, tr("Unicode normalization"));
            crate::views::text_edit_row(
                ui,
                &mut state.audiobook_output,
                tr("Audiobook output path"),
                |_ui| {},
            );
        }
    });

    if let Some(progress) = progress {
        ui.add_space(SPACE_2);
        show_card(ui, |ui| {
            *cancel_books |=
                crate::ui::job_progress::job_progress_card(ui, language, progress, reduced_motion);
        });
    }

    if let Some(book) = &state.book {
        ui.add_space(SPACE_2);
        ui.horizontal_wrapped(|ui| {
            pill(ui, &book.metadata.title);
            ui.label(format!(
                "{}: {} · {} · {}",
                tr("Chapters"),
                book.chapters.len(),
                book.metadata.language,
                book.metadata.authors.join(", ")
            ));
        });
        let normalized_preview = state.normalized_preview();
        let queued_jobs = state.narration_queue.len();
        let mut chapter_selection = None;
        ui.columns(2, |columns| {
            show_card(&mut columns[0], |ui| {
                section_header(ui, tr("Chapters"), None);
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(240.0)
                    .show(ui, |ui| {
                        for (index, chapter) in book.chapters.iter().enumerate() {
                            if ui
                                .selectable_label(
                                    state.selected_chapter == index,
                                    format!("{:02}. {}", index + 1, chapter.title),
                                )
                                .clicked()
                            {
                                chapter_selection = Some(index);
                            }
                        }
                    });
            });
            show_card(&mut columns[1], |ui| {
                section_header(
                    ui,
                    tr("Segment preview"),
                    Some(tr("Normalization and stress are applied before synthesis")),
                );
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(220.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new(normalized_preview).color(TEXT_PRIMARY));
                    });
                ui.horizontal_wrapped(|ui| {
                    if queued_jobs > 0 {
                        if icon_text_button(ui, OrbIcon::Play, tr("Resume narration")).clicked() {
                            *action = Some(Action::ResumeQueue);
                        }
                    } else if icon_text_button(ui, OrbIcon::Check, tr("Narrate selected chapter"))
                        .clicked()
                    {
                        *action = Some(Action::Queue);
                    }
                    if icon_text_button(ui, OrbIcon::Play, tr("Play / pause preview")).clicked() {
                        *action = Some(Action::Playback);
                    }
                    if icon_text_button(ui, OrbIcon::Stop, tr("Stop preview")).clicked() {
                        *action = Some(Action::StopPlayback);
                    }
                });
            });
        });
        if let Some(index) = chapter_selection {
            state.select_chapter(index);
        }
        ui.horizontal_wrapped(|ui| {
            if primary_icon_text_button(ui, OrbIcon::Check, tr("Assemble audiobook")).clicked() {
                *action = Some(Action::Assemble);
            }
            if let Some(file_name) = file_name_label(&state.audiobook_output) {
                ui.label(RichText::new(file_name).color(TEXT_SECONDARY));
            }
        });
        if let Some(assembly) = &state.assembly {
            ui.label(format!(
                "{}: {} · {} · {}: {}",
                tr("Assembly"),
                assembly.items.len(),
                format_duration(assembly.total_duration_ms),
                tr("chapter markers"),
                assembly.markers.len()
            ));
        }
        if let Some(playback) = &state.playback {
            ui.label(format!(
                "{}: {} · {:.2}× · {}",
                tr("Playback"),
                message(language, &format!("{:?}", playback.status)),
                playback.speed,
                format_duration(playback.position.position_ms)
            ));
        }
    }
}

fn plotweaver(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut BooksViewState,
    action: &mut Option<Action>,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Plotweaver project"),
            Some(tr("Story bible, drafting, continuity, and export")),
        );
        ui.columns(2, |columns| {
            columns[0].add(
                TextEdit::singleline(&mut state.plot_title)
                    .hint_text(tr("Title"))
                    .desired_width(f32::INFINITY),
            );
            columns[1].add(
                TextEdit::singleline(&mut state.plot_genre)
                    .hint_text(tr("Genre"))
                    .desired_width(f32::INFINITY),
            );
        });
        ui.add(
            TextEdit::multiline(&mut state.plot_premise)
                .desired_rows(3)
                .desired_width(f32::INFINITY)
                .hint_text(tr("Premise")),
        );
        ui.horizontal_wrapped(|ui| {
            if primary_icon_text_button(ui, OrbIcon::Add, tr("New project")).clicked() {
                *action = Some(Action::CreatePlot);
            }
            if icon_text_button(ui, OrbIcon::Save, tr("Save")).clicked() {
                *action = Some(Action::SavePlot);
            }
            if icon_text_button(ui, OrbIcon::Folder, tr("Load")).clicked() {
                *action = Some(Action::LoadPlot);
            }
        });
        let plot_path = PathBuf::from(state.plot_path.trim());
        if let Some(folder) = folder_picker_row(
            ui,
            language,
            tr("Save folder"),
            plot_path.parent().unwrap_or_else(|| Path::new(".")),
        ) {
            state.plot_path = file_in_folder(&folder, &state.plot_path, "plot-project.json");
        }
        if expert_mode {
            crate::views::text_edit_row(
                ui,
                &mut state.plot_path,
                tr("Project JSON path"),
                |_ui| {},
            );
        }
    });
    if let Some(plot) = &state.plot {
        ui.add_space(SPACE_2);
        ui.horizontal_wrapped(|ui| {
            pill(ui, &plot.title);
            ui.label(format!(
                "{}: {}",
                tr("Characters"),
                plot.bible.characters.len()
            ));
            ui.label(format!("{}: {}", tr("Locations"), plot.bible.world.len()));
            ui.label(format!(
                "{}: {}",
                tr("Timeline events"),
                plot.bible.timeline.len()
            ));
            ui.label(format!("{}: {}", tr("Chapters"), plot.drafts.len()));
        });
        ui.columns(2, |columns| {
            show_card(&mut columns[0], |ui| {
                section_header(
                    ui,
                    tr("Story bible"),
                    Some(tr("Characters, locations, and timeline")),
                );
                crate::views::text_edit_row(ui, &mut state.entity_name, tr("Name"), |ui| {
                    ComboBox::from_id_salt("entity-kind")
                        .selected_text(message(language, &state.entity_role))
                        .show_ui(ui, |ui| {
                            for kind in ["Character", "Location", "Timeline event"] {
                                ui.selectable_value(&mut state.entity_role, kind.into(), tr(kind));
                            }
                        });
                });
                ui.add(
                    TextEdit::singleline(&mut state.entity_description)
                        .hint_text(tr("Description"))
                        .desired_width(f32::INFINITY),
                );
                if primary_icon_text_button(ui, OrbIcon::Add, tr("Add to story bible")).clicked() {
                    *action = Some(Action::AddEntity);
                }
                for character in &plot.bible.characters {
                    ui.label(
                        RichText::new(format!("{} · {}", character.name, character.role)).strong(),
                    );
                    ui.label(
                        RichText::new(&character.description)
                            .small()
                            .color(TEXT_SECONDARY),
                    );
                }
                for location in &plot.bible.world {
                    ui.label(format!(
                        "{} · {}",
                        location.name,
                        message(language, &location.category)
                    ));
                }
                for event in plot.bible.ordered_timeline() {
                    ui.label(format!("{} · {}", event.order, event.title));
                }
            });
            show_card(&mut columns[1], |ui| {
                section_header(
                    ui,
                    tr("Chapter drafting"),
                    Some(tr("Add and revise manuscript chapters")),
                );
                ui.add(
                    TextEdit::singleline(&mut state.draft_title)
                        .hint_text(tr("Chapter title"))
                        .desired_width(f32::INFINITY),
                );
                ui.add(
                    TextEdit::multiline(&mut state.draft_content)
                        .desired_rows(6)
                        .desired_width(f32::INFINITY)
                        .hint_text(tr("Chapter draft")),
                );
                if primary_icon_text_button(ui, OrbIcon::Add, tr("Add chapter")).clicked() {
                    *action = Some(Action::AddDraft);
                }
                for draft in &plot.drafts {
                    ui.label(format!(
                        "{} · v{} · {}",
                        draft.title,
                        draft.version,
                        draft.order + 1
                    ));
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Check, tr("Run continuity check")).clicked() {
                *action = Some(Action::Check);
            }
            ComboBox::from_id_salt("manuscript-format")
                .selected_text(format!("{:?}", state.manuscript_format))
                .show_ui(ui, |ui| {
                    for format in [
                        ManuscriptFormat::Markdown,
                        ManuscriptFormat::Epub,
                        ManuscriptFormat::Docx,
                    ] {
                        if ui
                            .selectable_value(
                                &mut state.manuscript_format,
                                format,
                                format!("{format:?}"),
                            )
                            .clicked()
                        {
                            state.manuscript_output = PathBufExt::with_extension(
                                &state.manuscript_output,
                                format.extension(),
                            );
                        }
                    }
                });
        });
        let manuscript_path = PathBuf::from(state.manuscript_output.trim());
        if let Some(folder) = folder_picker_row(
            ui,
            language,
            tr("Save folder"),
            manuscript_path.parent().unwrap_or_else(|| Path::new(".")),
        ) {
            state.manuscript_output =
                file_in_folder(&folder, &state.manuscript_output, "manuscript.md");
        }
        if primary_icon_text_button(ui, OrbIcon::Download, tr("Export manuscript")).clicked() {
            *action = Some(Action::Export);
        }
        if expert_mode {
            crate::views::text_edit_row(
                ui,
                &mut state.manuscript_output,
                tr("Export path"),
                |_ui| {},
            );
        }
        if let Some(report) = &state.continuity {
            let color = if report.is_consistent() {
                SUCCESS
            } else {
                ERROR
            };
            ui.colored_label(
                color,
                format!(
                    "{}: {} · {}: {}",
                    tr("Continuity"),
                    report.issues.len(),
                    tr("consistent"),
                    if report.is_consistent() {
                        tr("yes")
                    } else {
                        tr("no")
                    }
                ),
            );
            for issue in &report.issues {
                let severity_color = match issue.severity {
                    ContinuitySeverity::Info => TEXT_SECONDARY,
                    ContinuitySeverity::Warning => WARNING,
                    ContinuitySeverity::Error | ContinuitySeverity::Critical => ERROR,
                };
                ui.colored_label(
                    severity_color,
                    format!(
                        "{}: {}",
                        message(language, &format!("{:?}", issue.severity)),
                        message(language, &issue.message)
                    ),
                );
                if !issue.evidence.is_empty() {
                    ui.label(RichText::new(&issue.evidence).small().color(TEXT_SECONDARY));
                }
            }
        }
    }
}

struct PathBufExt;
impl PathBufExt {
    fn with_extension(path: &str, extension: &str) -> String {
        PathBuf::from(path)
            .with_extension(extension)
            .to_string_lossy()
            .into_owned()
    }
}

enum Action {
    LoadBook,
    Queue,
    ResumeQueue,
    Assemble,
    Playback,
    StopPlayback,
    CreatePlot,
    LoadPlot,
    SavePlot,
    AddEntity,
    AddDraft,
    Check,
    Export,
}
