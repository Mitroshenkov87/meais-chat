use egui::{ComboBox, RichText, ScrollArea, TextEdit};
use meais_books::audiobook::model::ExportFormat;
use meais_books::plotweaver::continuity::ContinuitySeverity;
use meais_books::plotweaver::export::ManuscriptFormat;

use crate::state::{BooksMode, BooksViewState};
use crate::theme::{card_frame, gold_badge, section_header, ERROR, SUCCESS, TEXT_SECONDARY, WARNING};
use crate::views::{format_duration, notice};

pub fn show(ui: &mut egui::Ui, state: &mut BooksViewState) {
    let mut action = None;
    ui.horizontal(|ui| {
        section_header(ui, "BookCraft", Some("Audiobook production and Plotweaver drafting"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.selectable_value(&mut state.mode, BooksMode::Plotweaver, "Plotweaver Studio");
            ui.selectable_value(&mut state.mode, BooksMode::Audiobook, "Audiobook Pipeline");
        });
    });
    ui.separator();
    match state.mode {
        BooksMode::Audiobook => audiobook(ui, state, &mut action),
        BooksMode::Plotweaver => plotweaver(ui, state, &mut action),
    }
    notice(ui, &state.notice);
    if let Some(action) = action {
        match action {
            Action::LoadBook => state.load_book(),
            Action::Queue => state.queue_chapter(),
            Action::Assemble => state.plan_assembly(),
            Action::Playback => state.toggle_playback(),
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

fn audiobook(ui: &mut egui::Ui, state: &mut BooksViewState, action: &mut Option<Action>) {
    card_frame().show(ui, |ui| {
        section_header(ui, "Source document", Some("TXT, FB2, EPUB, or DOCX"));
        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut state.source_path).desired_width(520.0).hint_text("/path/to/book.epub"));
            if ui.button("Ingest book").clicked() {
                *action = Some(Action::LoadBook);
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut state.apply_russian_stress, "Russian stress dictionary");
            ui.checkbox(&mut state.normalize_text, "Unicode normalization");
            ComboBox::from_id_salt("book-voice")
                .selected_text(state.selected_voice.and_then(|id| state.voices.iter().find(|voice| voice.id == id)).map(|voice| voice.name.as_str()).unwrap_or("No voice profile"))
                .show_ui(ui, |ui| {
                    for voice in &state.voices {
                        ui.selectable_value(&mut state.selected_voice, Some(voice.id), &voice.name);
                    }
                });
        });
    });
    ui.add_space(10.0);
    if let Some(book) = &state.book {
        ui.horizontal(|ui| {
            gold_badge(ui, &book.metadata.title);
            ui.label(format!("{} chapters · {} · {}", book.chapters.len(), book.metadata.language, book.metadata.authors.join(", ")));
        });
        let normalized_preview = state.normalized_preview();
        let queued_jobs = state.narration_queue.len();
        let selected_chapter = &mut state.selected_chapter;
        ui.columns(2, |columns| {
            ScrollArea::vertical().show(&mut columns[0], |ui| {
                section_header(ui, "Chapters", None);
                for (index, chapter) in book.chapters.iter().enumerate() {
                    if ui.selectable_label(*selected_chapter == index, format!("{:02}. {}", index + 1, chapter.title)).clicked() {
                        *selected_chapter = index;
                    }
                    ui.label(RichText::new(format!("{} paragraphs · {:?}", chapter.paragraphs.len(), chapter.narration)).small().color(TEXT_SECONDARY));
                }
            });
            card_frame().show(&mut columns[1], |ui| {
                section_header(ui, "Segment preview", Some("Normalization and stress are applied before synthesis"));
                ScrollArea::vertical().max_height(210.0).show(ui, |ui| {
                    ui.label(normalized_preview);
                });
                ui.horizontal(|ui| {
                    if ui.button("Queue chapter narration").clicked() {
                        *action = Some(Action::Queue);
                    }
                    ui.label(format!("{queued_jobs} queued jobs"));
                });
            });
        });

        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut state.audiobook_output).hint_text("Audiobook output path"));
            ComboBox::from_id_salt("audiobook-format").selected_text(format!("{:?}", state.audiobook_format)).show_ui(ui, |ui| {
                for format in [ExportFormat::Mp3, ExportFormat::Opus, ExportFormat::Flac, ExportFormat::M4b, ExportFormat::Wav] {
                    ui.selectable_value(&mut state.audiobook_format, format, format!("{format:?}"));
                }
            });
            if ui.button("Plan assembly").clicked() {
                *action = Some(Action::Assemble);
            }
            if ui.button("Play / pause").clicked() {
                *action = Some(Action::Playback);
            }
        });
        if let Some(assembly) = &state.assembly {
            ui.label(format!("Assembly: {} items · {} · {} chapter markers", assembly.items.len(), format_duration(assembly.total_duration_ms), assembly.markers.len()));
        }
        if let Some(playback) = &state.playback {
            ui.label(format!("Playback: {:?} · {:.2}× · {}", playback.status, playback.speed, format_duration(playback.position.position_ms)));
        }
    } else {
        ui.label(RichText::new("Ingest a book to inspect chapters and build a narration queue.").color(TEXT_SECONDARY));
    }
}

fn plotweaver(ui: &mut egui::Ui, state: &mut BooksViewState, action: &mut Option<Action>) {
    card_frame().show(ui, |ui| {
        section_header(ui, "Plotweaver project", Some("Story bible, drafting, continuity, and export"));
        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut state.plot_title).hint_text("Title"));
            ui.add(TextEdit::singleline(&mut state.plot_genre).hint_text("Genre"));
            if ui.button("New project").clicked() {
                *action = Some(Action::CreatePlot);
            }
        });
        ui.add(TextEdit::multiline(&mut state.plot_premise).desired_rows(2).hint_text("Premise"));
        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut state.plot_path).desired_width(450.0).hint_text("Project JSON path"));
            if ui.button("Load").clicked() {
                *action = Some(Action::LoadPlot);
            }
            if ui.button("Save").clicked() {
                *action = Some(Action::SavePlot);
            }
        });
    });
    if let Some(plot) = &state.plot {
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            gold_badge(ui, &plot.title);
            ui.label(format!("{} characters", plot.bible.characters.len()));
            ui.label(format!("{} locations", plot.bible.world.len()));
            ui.label(format!("{} timeline events", plot.bible.timeline.len()));
            ui.label(format!("{} chapters", plot.drafts.len()));
        });
        ui.columns(2, |columns| {
            card_frame().show(&mut columns[0], |ui| {
                section_header(ui, "Story bible", Some("Characters, locations, and timeline"));
                ui.horizontal(|ui| {
                    ui.add(TextEdit::singleline(&mut state.entity_name).hint_text("Name"));
                    ComboBox::from_id_salt("entity-kind").selected_text(&state.entity_role).show_ui(ui, |ui| {
                        for kind in ["Character", "Location", "Timeline event"] {
                            ui.selectable_value(&mut state.entity_role, kind.into(), kind);
                        }
                    });
                });
                ui.add(TextEdit::singleline(&mut state.entity_description).hint_text("Description"));
                if ui.button("Add to story bible").clicked() {
                    *action = Some(Action::AddEntity);
                }
                ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                    for character in &plot.bible.characters {
                        ui.label(RichText::new(format!("{} · {}", character.name, character.role)).strong());
                        ui.label(RichText::new(&character.description).small().color(TEXT_SECONDARY));
                    }
                    for location in &plot.bible.world {
                        ui.label(format!("{} · {}", location.name, location.category));
                    }
                    for event in plot.bible.ordered_timeline() {
                        ui.label(format!("{} · {}", event.order, event.title));
                    }
                });
            });
            card_frame().show(&mut columns[1], |ui| {
                section_header(ui, "Chapter drafting", Some("Add and revise manuscript chapters"));
                ui.add(TextEdit::singleline(&mut state.draft_title).hint_text("Chapter title"));
                ui.add(TextEdit::multiline(&mut state.draft_content).desired_rows(6).hint_text("Chapter draft"));
                if ui.button("Add chapter").clicked() {
                    *action = Some(Action::AddDraft);
                }
                ComboBox::from_id_salt("draft-list").selected_text("Existing chapters").show_ui(ui, |ui| {
                    for draft in &plot.drafts {
                        ui.label(format!("{} · v{} · {}", draft.title, draft.version, draft.order + 1));
                    }
                });
            });
        });
        ui.horizontal(|ui| {
            if ui.button("Run continuity check").clicked() {
                *action = Some(Action::Check);
            }
            ComboBox::from_id_salt("manuscript-format").selected_text(format!("{:?}", state.manuscript_format)).show_ui(ui, |ui| {
                for format in [ManuscriptFormat::Markdown, ManuscriptFormat::Epub, ManuscriptFormat::Docx] {
                    if ui.selectable_value(&mut state.manuscript_format, format, format!("{format:?}")).clicked() {
                        state.manuscript_output = PathBufExt::with_extension(&state.manuscript_output, format.extension());
                    }
                }
            });
            ui.add(TextEdit::singleline(&mut state.manuscript_output).hint_text("Export path"));
            if ui.button("Export manuscript").clicked() {
                *action = Some(Action::Export);
            }
        });
        if let Some(report) = &state.continuity {
            let color = if report.is_consistent() { SUCCESS } else { ERROR };
            ui.colored_label(color, format!("Continuity: {} issues · consistent: {}", report.issues.len(), report.is_consistent()));
            for issue in &report.issues {
                let severity_color = match issue.severity {
                    ContinuitySeverity::Info => TEXT_SECONDARY,
                    ContinuitySeverity::Warning => WARNING,
                    ContinuitySeverity::Error | ContinuitySeverity::Critical => ERROR,
                };
                ui.colored_label(severity_color, format!("{:?}: {}", issue.severity, issue.message));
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
        std::path::PathBuf::from(path).with_extension(extension).to_string_lossy().into_owned()
    }
}

enum Action {
    LoadBook,
    Queue,
    Assemble,
    Playback,
    CreatePlot,
    LoadPlot,
    SavePlot,
    AddEntity,
    AddDraft,
    Check,
    Export,
}
