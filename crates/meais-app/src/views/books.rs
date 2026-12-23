use egui::{ComboBox, RichText, ScrollArea, TextEdit};
use meais_books::audiobook::model::ExportFormat;
use meais_books::plotweaver::continuity::ContinuitySeverity;
use meais_books::plotweaver::export::ManuscriptFormat;

use crate::i18n::{message, t, Language};
use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::{BooksMode, BooksViewState};
use crate::theme::{
    page_header, pill, section_header, show_card, ERROR, HONEY, SPACE_2, SPACE_3, SUCCESS,
    TEXT_SECONDARY, WARNING,
};
use crate::views::{format_duration, notice};

pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut BooksViewState,
    jobs: &mut JobsState,
    reduced_motion: bool,
) {
    let tr = |text| t(language, text);
    let mut action = None;
    ui.horizontal(|ui| {
        page_header(
            ui,
            tr("BookCraft"),
            Some(tr("Audiobook production and Plotweaver drafting")),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.selectable_value(
                &mut state.mode,
                BooksMode::Plotweaver,
                tr("Plotweaver Studio"),
            );
            ui.selectable_value(
                &mut state.mode,
                BooksMode::Audiobook,
                tr("Audiobook Pipeline"),
            );
        });
    });
    ui.separator();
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
        ),
        BooksMode::Plotweaver => plotweaver(ui, language, state, &mut action),
    }
    notice(ui, language, &state.notice);
    if cancel_books {
        jobs.cancel_books();
    }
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

fn audiobook(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut BooksViewState,
    action: &mut Option<Action>,
    cancel_books: &mut bool,
    reduced_motion: bool,
    progress: Option<&crate::ui::JobProgress>,
) {
    let tr = |text| t(language, text);
    show_card(ui, |ui| {
        section_header(ui, tr("Source document"), Some("TXT, FB2, EPUB, DOCX"));
        crate::views::text_edit_row(ui, &mut state.source_path, "/path/to/book.epub", |ui| {
            if primary_icon_text_button(ui, OrbIcon::Folder, tr("Ingest book")).clicked() {
                *action = Some(Action::LoadBook);
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut state.apply_russian_stress,
                tr("Russian stress dictionary"),
            );
            ui.checkbox(&mut state.normalize_text, tr("Unicode normalization"));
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
            if state.voices.is_empty() {
                ui.label(RichText::new(tr("Train voices in Model Forge")).color(HONEY));
            }
        });
    });
    ui.add_space(SPACE_3);
    if let Some(book) = &state.book {
        ui.horizontal(|ui| {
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
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(&mut columns[0], |ui| {
                    section_header(ui, tr("Chapters"), None);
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
                        ui.label(
                            RichText::new(format!(
                                "{}: {} · {:?}",
                                tr("paragraphs"),
                                chapter.paragraphs.len(),
                                chapter.narration
                            ))
                            .small()
                            .color(TEXT_SECONDARY),
                        );
                    }
                });
            show_card(&mut columns[1], |ui| {
                section_header(
                    ui,
                    tr("Segment preview"),
                    Some(tr("Normalization and stress are applied before synthesis")),
                );
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height((ui.available_height() - 64.0).max(160.0))
                    .show(ui, |ui| {
                        ui.label(normalized_preview);
                    });
                ui.horizontal(|ui| {
                    if queued_jobs > 0 {
                        if icon_text_button(ui, OrbIcon::Play, tr("Resume narration")).clicked() {
                            *action = Some(Action::ResumeQueue);
                        }
                    } else if icon_text_button(ui, OrbIcon::Check, tr("Narrate selected chapter"))
                        .clicked()
                    {
                        *action = Some(Action::Queue);
                    }
                    ui.label(format!("{}: {queued_jobs}", tr("Queued")));
                });
            });
        });
        if let Some(index) = chapter_selection {
            state.select_chapter(index);
        }

        if let Some(progress) = progress {
            *cancel_books |=
                crate::ui::job_progress::job_progress_card(ui, language, progress, reduced_motion);
        }
        crate::views::text_edit_row(
            ui,
            &mut state.audiobook_output,
            tr("Audiobook output path"),
            |ui| {
                if icon_text_button(ui, OrbIcon::Play, tr("Play / pause preview")).clicked() {
                    *action = Some(Action::Playback);
                }
                if icon_text_button(ui, OrbIcon::Stop, tr("Stop preview")).clicked() {
                    *action = Some(Action::StopPlayback);
                }
                if primary_icon_text_button(ui, OrbIcon::Check, tr("Assemble audiobook")).clicked()
                {
                    *action = Some(Action::Assemble);
                }
                ComboBox::from_id_salt("audiobook-format")
                    .selected_text(format!("{:?}", state.audiobook_format))
                    .show_ui(ui, |ui| {
                        for format in [
                            ExportFormat::Mp3,
                            ExportFormat::Opus,
                            ExportFormat::Flac,
                            ExportFormat::M4b,
                            ExportFormat::Wav,
                        ] {
                            ui.selectable_value(
                                &mut state.audiobook_format,
                                format,
                                format!("{format:?}"),
                            );
                        }
                    });
            },
        );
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
    } else {
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), ui.available_height().max(160.0)),
            egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
            |ui| {
                ui.label(
                    RichText::new(tr(
                        "Ingest a book to inspect chapters and build a narration queue.",
                    ))
                    .color(TEXT_SECONDARY),
                );
            },
        );
    }
}

fn plotweaver(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut BooksViewState,
    action: &mut Option<Action>,
) {
    let tr = |text| t(language, text);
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
        if primary_icon_text_button(ui, OrbIcon::Add, tr("New project")).clicked() {
            *action = Some(Action::CreatePlot);
        }
        ui.add(
            TextEdit::multiline(&mut state.plot_premise)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .hint_text(tr("Premise")),
        );
        crate::views::text_edit_row(ui, &mut state.plot_path, tr("Project JSON path"), |ui| {
            if icon_text_button(ui, OrbIcon::Save, tr("Save")).clicked() {
                *action = Some(Action::SavePlot);
            }
            if icon_text_button(ui, OrbIcon::Folder, tr("Load")).clicked() {
                *action = Some(Action::LoadPlot);
            }
        });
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
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height((ui.available_height() - 160.0).max(180.0))
                    .show(ui, |ui| {
                        for character in &plot.bible.characters {
                            ui.label(
                                RichText::new(format!("{} · {}", character.name, character.role))
                                    .strong(),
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
                ComboBox::from_id_salt("draft-list")
                    .selected_text(tr("Existing chapters"))
                    .show_ui(ui, |ui| {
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
        });
        ui.horizontal(|ui| {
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
        crate::views::text_edit_row(ui, &mut state.manuscript_output, tr("Export path"), |ui| {
            if primary_icon_text_button(ui, OrbIcon::Download, tr("Export manuscript")).clicked() {
                *action = Some(Action::Export);
            }
        });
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
        std::path::PathBuf::from(path)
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
