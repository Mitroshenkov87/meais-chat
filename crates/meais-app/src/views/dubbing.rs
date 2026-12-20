use egui::{Grid, RichText, ScrollArea, TextEdit};
use meais_dubbing::translate::spoken_duration_budgets;
use meais_dubbing::{PipelineStage, StageStatus, PIPELINE_STAGES};

use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::state::DubbingViewState;
use crate::theme::{pill, section_header, show_card, ERROR, HONEY, SPACE_2, SPACE_3, SUCCESS, TEXT_SECONDARY, WARNING};
use crate::views::{format_duration, notice};

pub fn show(ui: &mut egui::Ui, state: &mut DubbingViewState) {
    let mut action = None;
    section_header(ui, "Movie Dubber", Some("Local media translation with resumable checkpoints"));
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        ui.columns(2, |columns| {
            columns[0].add(TextEdit::singleline(&mut state.input_path).desired_width(f32::INFINITY).hint_text("Source video"));
            columns[1].add(TextEdit::singleline(&mut state.output_path).desired_width(f32::INFINITY).hint_text("dubbed.mkv"));
        });
        Grid::new("dubbing-job-fields")
            .num_columns(2)
            .spacing([SPACE_3, SPACE_2])
            .show(ui, |ui| {
                ui.label("Working directory");
                ui.add(TextEdit::singleline(&mut state.work_dir).desired_width(f32::INFINITY));
                ui.end_row();
                ui.label("Source language");
                ui.add(TextEdit::singleline(&mut state.source_language).desired_width(72.0).hint_text("Auto"));
                ui.end_row();
                ui.label("Target language");
                ui.add(TextEdit::singleline(&mut state.target_language).desired_width(72.0));
                ui.end_row();
            });
        if primary_icon_text_button(ui, OrbIcon::Play, "Create job plan").clicked() {
            action = Some(Action::Create);
        }
        ui.label(RichText::new(state.probe_command().display_command()).monospace().small().color(TEXT_SECONDARY));
        crate::views::text_edit_row(ui, &mut state.probe_json_path, "Existing ffprobe JSON output", |ui| {
            if icon_text_button(ui, OrbIcon::Folder, "Load probe JSON").clicked() {
                action = Some(Action::Probe);
            }
        });
    });
    if let Some(probe) = &state.probe {
        ui.add_space(SPACE_2);
        show_card(ui, |ui| {
            section_header(ui, "Media probe", Some(&format_duration(probe.duration_ms)));
            ui.horizontal_wrapped(|ui| {
                pill(ui, format!("{} video", probe.video_streams.len()));
                pill(ui, format!("{} audio", probe.audio_streams.len()));
                pill(ui, format!("{} subtitles", probe.subtitle_streams.len()));
            });
            for stream in &probe.video_streams {
                ui.label(format!("V{} · {} · {}×{} · {}", stream.index, stream.codec_name, stream.width.unwrap_or(0), stream.height.unwrap_or(0), stream.frame_rate.as_deref().unwrap_or("unknown rate")));
            }
            for stream in &probe.audio_streams {
                ui.label(format!("A{} · {} · {} channels · {} Hz · {}", stream.index, stream.codec_name, stream.channels, stream.sample_rate.unwrap_or(0), stream.language.as_deref().unwrap_or("unknown language")));
            }
            for stream in &probe.subtitle_streams {
                ui.label(format!("S{} · {} · {}", stream.index, stream.codec_name, stream.language.as_deref().unwrap_or("unknown language")));
            }
        });
    }
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        section_header(ui, "Pipeline checkpoint", Some("Completed stages are preserved when resuming"));
        let resume_stage = state.resume_stage();
        let has_job = state.state.is_some();
        crate::views::text_edit_row(ui, &mut state.checkpoint_path, "Checkpoint JSON", |ui| {
            if let Some(stage) = resume_stage {
                pill(ui, format!("Resume at {stage:?}"));
            }
            if has_job {
                if primary_icon_text_button(ui, OrbIcon::Play, "Plan resume").clicked() {
                    action = Some(Action::Resume);
                }
                if icon_text_button(ui, OrbIcon::Refresh, "Reset job").clicked() {
                    action = Some(Action::Reset);
                }
            }
            if icon_text_button(ui, OrbIcon::Save, "Save").clicked() {
                action = Some(Action::Save);
            }
            if icon_text_button(ui, OrbIcon::Folder, "Load").clicked() {
                action = Some(Action::Load);
            }
        });
        if let Some(job) = &state.state {
            ui.add(egui::ProgressBar::new(job.progress_fraction()).desired_width(f32::INFINITY).text(format!("{:.1}% · {:?}", job.progress_percentage(), job.current_stage)));
            ui.horizontal_wrapped(|ui| {
                for stage in PIPELINE_STAGES {
                    let record = job.record(stage);
                    let status = record.map(|record| record.status).unwrap_or(StageStatus::Pending);
                    let color = match status {
                        StageStatus::Completed => SUCCESS,
                        StageStatus::Running => HONEY,
                        StageStatus::Failed => ERROR,
                        StageStatus::Cancelled => WARNING,
                        StageStatus::Pending => TEXT_SECONDARY,
                    };
                    ui.colored_label(color, format!("{} {stage:?}", stage.index().unwrap_or(0) + 1));
                }
            });
            if let Some(record) = job.stages.iter().find(|record| record.error.is_some()) {
                ui.colored_label(ERROR, record.error.as_deref().unwrap_or_default());
            }
        }
    });
    transcript_editor(ui, state);
    notice(ui, &state.notice);
    match action {
        Some(Action::Create) => state.create_job(),
        Some(Action::Probe) => state.load_probe_json(),
        Some(Action::Load) => state.load_checkpoint(),
        Some(Action::Save) => state.save_checkpoint(),
        Some(Action::Reset) => state.create_job(),
        Some(Action::Resume) => {
            state.notice = Some(match state.resume_stage() {
                Some(stage) => format!("Resume plan starts at {stage:?}; completed artifacts are retained"),
                None => "The dubbing job is complete".into(),
            });
        }
        None => {}
    }
}

fn transcript_editor(ui: &mut egui::Ui, state: &mut DubbingViewState) {
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        section_header(ui, "Dialogue timeline", Some("Inline transcript and spoken-duration budgets"));
        let transcript = state.state.as_mut().and_then(|job| job.stages.iter_mut().find(|record| record.stage == PipelineStage::AsrAndDiarization)).and_then(|record| record.artifacts.transcript.as_mut())
            .or(state.transcript_draft.as_mut());
        if let Some(transcript) = transcript {
            for profile in &transcript.speakers {
                ui.label(format!("{} · {} speech · {} reference clips", profile.id, format_duration(profile.total_speech_ms), profile.reference_clips.len()));
            }
            ScrollArea::vertical().auto_shrink([false, false]).max_height(ui.available_height().max(240.0)).show(ui, |ui| {
                for segment in &mut transcript.segments {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("{} · {}–{}", segment.speaker, format_duration(segment.start_ms), format_duration(segment.end_ms))).monospace().color(TEXT_SECONDARY));
                        let (characters, syllables) = spoken_duration_budgets(segment.duration_ms(), state.translation_options.characters_per_second, state.translation_options.syllables_per_second);
                        ui.label(format!("≤ {characters} chars · ≤ {syllables} syllables"));
                    });
                    ui.add(TextEdit::multiline(&mut segment.text).desired_width(f32::INFINITY));
                    ui.separator();
                }
            });
            if icon_text_button(ui, OrbIcon::Refresh, "Rebuild speaker totals").clicked() {
                transcript.rebuild_speakers();
            }
        } else {
            ui.allocate_ui_with_layout(
                egui::vec2(ui.available_width(), ui.available_height().max(120.0)),
                egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                |ui| {
                    ui.label(RichText::new("Load a checkpoint with diarized segments or receive a Chat translation handoff.").color(TEXT_SECONDARY));
                },
            );
        }
    });
}

enum Action {
    Create,
    Probe,
    Load,
    Save,
    Reset,
    Resume,
}
