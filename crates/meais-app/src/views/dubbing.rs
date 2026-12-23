use std::path::PathBuf;

use egui::{CollapsingHeader, RichText, ScrollArea, Sense, TextEdit, Vec2, WidgetInfo};
use meais_dubbing::translate::spoken_duration_budgets;
use meais_dubbing::{DubbingJobState, PipelineStage, StageArtifacts, StageStatus, PIPELINE_STAGES};

use crate::i18n::{message, t, Language};
use crate::icons::{icon_text_button, paint_icon_tinted, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::{DubbingViewState, QualityPreset};
use crate::theme::{
    pill, section_header, show_card, BORDER, ELEVATED, ERROR, HONEY, HOVER_FILL, RADIUS, SPACE_2,
    SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};
use crate::ui::{
    drop_notice, drop_zone, empty_state, job_progress_card, DropSelection, DropTarget, EmptyState,
};
use crate::views::{
    file_name_label, folder_picker_row, format_duration, native_pick_file, notice, quality_combo,
};

fn language_code_label(code: &str) -> &'static str {
    match code {
        "ru" => "Русский",
        "en" => "English",
        "de" => "Deutsch",
        "fr" => "Français",
        "es" => "Español",
        "it" => "Italiano",
        "pt" => "Português",
        "zh" => "中文",
        "ja" => "日本語",
        _ => "",
    }
}

fn dubbing_language_combo(
    ui: &mut egui::Ui,
    id_salt: &str,
    language: Language,
    value: &mut String,
    allow_auto: bool,
) {
    let options: &[&str] = &["ru", "en", "de", "fr", "es", "it", "pt", "zh", "ja"];
    let selected = if value.trim().is_empty() {
        t(language, "Auto")
    } else {
        let native = language_code_label(value.trim());
        if native.is_empty() {
            value.trim()
        } else {
            native
        }
    };
    egui::ComboBox::from_id_salt(id_salt)
        .selected_text(selected)
        .show_ui(ui, |ui| {
            if allow_auto {
                ui.selectable_value(value, String::new(), t(language, "Auto"));
            }
            for code in options {
                ui.selectable_value(value, (*code).to_owned(), language_code_label(code));
            }
        });
}

pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut DubbingViewState,
    jobs: &mut JobsState,
    reduced_motion: bool,
    quality_preset: &mut QualityPreset,
    expert_mode: bool,
) {
    let tr = |text| t(language, text);
    let mut action = None;
    let running = jobs
        .dubbing
        .progress
        .as_ref()
        .is_some_and(|progress| progress.is_running());
    ScrollArea::vertical()
        .id_salt("dubbing-workspace-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.label(
                RichText::new(tr("Video dubbing"))
                    .size(20.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new(tr("Video dubbing and voice translation")).color(TEXT_SECONDARY),
            );
            ui.add_space(SPACE_2);
            show_card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(tr("Video file"));
                    let label = file_name_label(&state.input_path)
                        .unwrap_or_else(|| tr("No file selected").to_owned());
                    ui.label(RichText::new(label).color(TEXT_PRIMARY).strong());
                    if icon_text_button(ui, OrbIcon::Folder, tr("Choose video...")).clicked() {
                        let initial = PathBuf::from(state.input_path.trim());
                        if let Some(path) = native_pick_file(&initial, tr("Choose video...")) {
                            state.set_input_path(path);
                        }
                    }
                });
                if let Some(selection) = drop_zone(
                    ui,
                    "dubbing-media-drop",
                    language,
                    tr("Drop input media"),
                    tr("Video or audio file; multiple drops use the first supported media file"),
                    DropTarget::MediaFile,
                ) {
                    action = Some(Action::InputDrop(selection));
                }
                let output_path = PathBuf::from(state.output_path.trim());
                if let Some(folder) = folder_picker_row(
                    ui,
                    language,
                    tr("Output folder"),
                    output_path
                        .parent()
                        .unwrap_or_else(|| std::path::Path::new(".")),
                ) {
                    let name = output_path
                        .file_name()
                        .map(|name| name.to_os_string())
                        .unwrap_or_else(|| "dubbed.mkv".into());
                    state.output_path = folder.join(name).to_string_lossy().into_owned();
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label(tr("Source language"));
                    dubbing_language_combo(
                        ui,
                        "dubbing-source-language",
                        language,
                        &mut state.source_language,
                        true,
                    );
                    ui.label(tr("Target language"));
                    dubbing_language_combo(
                        ui,
                        "dubbing-target-language",
                        language,
                        &mut state.target_language,
                        false,
                    );
                });
                quality_combo(ui, "dubbing-quality-preset", language, quality_preset);
                if *quality_preset == QualityPreset::Optimal {
                    ui.label(
                        RichText::new(tr("Recommended for this computer"))
                            .small()
                            .color(TEXT_SECONDARY),
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    let can_start = !running && !state.input_path.trim().is_empty();
                    if ui
                        .add_enabled_ui(can_start, |ui| {
                            primary_icon_text_button(ui, OrbIcon::Play, tr("Start dubbing"))
                        })
                        .inner
                        .clicked()
                    {
                        action = Some(Action::Run);
                    }
                    if state.input_path.trim().is_empty() {
                        ui.label(
                            RichText::new(tr("Choose a video file to start")).color(TEXT_SECONDARY),
                        );
                    }
                });
                if expert_mode {
                    ui.separator();
                    ui.label(tr("Working directory"));
                    ui.add(TextEdit::singleline(&mut state.work_dir).desired_width(f32::INFINITY));
                    if let Some(probe) = &state.probe {
                        ui.label(format!(
                            "{}: {}",
                            tr("Source video"),
                            format_duration(probe.duration_ms)
                        ));
                    }
                    CollapsingHeader::new(tr("Details")).show(ui, |ui| {
                        ui.label(
                            RichText::new(state.probe_command().display_command())
                                .monospace()
                                .small()
                                .color(TEXT_SECONDARY),
                        );
                        crate::views::text_edit_row(
                            ui,
                            &mut state.probe_json_path,
                            tr("Existing ffprobe JSON output"),
                            |ui| {
                                if icon_text_button(ui, OrbIcon::Folder, tr("Load probe JSON"))
                                    .clicked()
                                {
                                    action = Some(Action::Probe);
                                }
                            },
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.label(tr("Output"));
                            ui.add(
                                TextEdit::singleline(&mut state.output_path)
                                    .desired_width(f32::INFINITY),
                            );
                        });
                    });
                }
            });
            if let Some(probe) = &state.probe {
                ui.add_space(SPACE_2);
                show_card(ui, |ui| {
                    section_header(
                        ui,
                        tr("Media probe"),
                        Some(&format_duration(probe.duration_ms)),
                    );
                    ui.horizontal_wrapped(|ui| {
                        pill(
                            ui,
                            format!("{}: {}", tr("Video"), probe.video_streams.len()),
                        );
                        pill(
                            ui,
                            format!("{}: {}", tr("Audio"), probe.audio_streams.len()),
                        );
                        pill(
                            ui,
                            format!("{}: {}", tr("Subtitles"), probe.subtitle_streams.len()),
                        );
                    });
                    if expert_mode {
                        for stream in &probe.video_streams {
                            ui.label(format!(
                                "V{} · {} · {}×{} · {}",
                                stream.index,
                                stream.codec_name,
                                stream.width.unwrap_or(0),
                                stream.height.unwrap_or(0),
                                stream
                                    .frame_rate
                                    .as_deref()
                                    .unwrap_or_else(|| tr("unknown rate"))
                            ));
                        }
                        for stream in &probe.audio_streams {
                            ui.label(format!(
                                "A{} · {} · {} {} · {} Hz · {}",
                                stream.index,
                                stream.codec_name,
                                stream.channels,
                                tr("channels"),
                                stream.sample_rate.unwrap_or(0),
                                stream
                                    .language
                                    .as_deref()
                                    .unwrap_or_else(|| tr("unknown language"))
                            ));
                        }
                        for stream in &probe.subtitle_streams {
                            ui.label(format!(
                                "S{} · {} · {}",
                                stream.index,
                                stream.codec_name,
                                stream
                                    .language
                                    .as_deref()
                                    .unwrap_or_else(|| tr("unknown language"))
                            ));
                        }
                    }
                });
            }
            if !expert_mode {
                if let Some(job) = &state.state {
                    ui.add_space(SPACE_2);
                    show_card(ui, |ui| {
                        ui.add(
                            egui::ProgressBar::new(job.progress_fraction())
                                .desired_width(f32::INFINITY)
                                .text(format!(
                                    "{:.1}% · {}",
                                    job.progress_percentage(),
                                    stage_label(language, job.current_stage)
                                )),
                        );
                    });
                }
            }
            if expert_mode {
                ui.add_space(SPACE_2);
                show_card(ui, |ui| {
                    section_header(
                        ui,
                        tr("Pipeline checkpoint"),
                        Some(tr("Completed stages are preserved when resuming")),
                    );
                    let resume_stage = state.resume_stage();
                    let has_job = state.state.is_some();
                    crate::views::text_edit_row(
                        ui,
                        &mut state.checkpoint_path,
                        tr("Checkpoint JSON"),
                        |ui| {
                            if let Some(stage) = resume_stage {
                                pill(
                                    ui,
                                    format!(
                                        "{}: {}",
                                        tr("Resume at"),
                                        stage_label(language, stage)
                                    ),
                                );
                            }
                            if has_job {
                                if resume_stage.is_none()
                                    && primary_icon_text_button(
                                        ui,
                                        OrbIcon::Play,
                                        tr("Run pipeline"),
                                    )
                                    .clicked()
                                {
                                    action = Some(Action::Resume);
                                }
                                if icon_text_button(ui, OrbIcon::Refresh, tr("Reset job")).clicked()
                                {
                                    action = Some(Action::Reset);
                                }
                            }
                            if icon_text_button(ui, OrbIcon::Save, tr("Save")).clicked() {
                                action = Some(Action::Save);
                            }
                            if icon_text_button(ui, OrbIcon::Folder, tr("Load")).clicked() {
                                action = Some(Action::Load);
                            }
                        },
                    );
                    if let Some(selection) = drop_zone(
                        ui,
                        "dubbing-project-drop",
                        language,
                        tr("Drop a dubbing project"),
                        tr("Checkpoint JSON; multiple drops use the first JSON file"),
                        DropTarget::ProjectFile,
                    ) {
                        action = Some(Action::ProjectDrop(selection));
                    }
                    let selected = if let Some(job) = &state.state {
                        ui.add(
                            egui::ProgressBar::new(job.progress_fraction())
                                .desired_width(f32::INFINITY)
                                .text(format!(
                                    "{:.1}% · {:?}",
                                    job.progress_percentage(),
                                    stage_label(language, job.current_stage)
                                )),
                        );
                        ui.add_space(SPACE_2);
                        let selected = stage_stepper(ui, language, job, state.selected_stage);
                        ui.add_space(SPACE_2);
                        stage_details(ui, language, job, selected.unwrap_or(state.selected_stage));
                        selected
                    } else {
                        None
                    };
                    if let Some(stage) = selected {
                        state.select_stage(stage);
                    }
                });
            }
            if let Some(progress) = &jobs.dubbing.progress {
                ui.add_space(SPACE_2);
                if job_progress_card(ui, language, progress, reduced_motion) {
                    jobs.cancel_dubbing();
                }
            }
            if expert_mode {
                transcript_editor(ui, language, state, &mut action);
            }
            notice(ui, language, &state.notice);
        });
    match action {
        Some(Action::InputDrop(selection)) => {
            let notice = drop_notice(language, &selection, tr("media file"));
            if let Some(path) = selection.path {
                state.set_input_path(path);
            }
            state.notice = Some(notice);
        }
        Some(Action::ProjectDrop(selection)) => {
            let notice = drop_notice(language, &selection, tr("project checkpoint"));
            if let Some(path) = selection.path {
                state.set_project_path(path);
                state.load_checkpoint();
            }
            if let Some(outcome) = state.notice.take() {
                state.notice = Some(format!("{notice} · {outcome}"));
            } else {
                state.notice = Some(notice);
            }
        }
        Some(Action::Probe) => state.load_probe_json(),
        Some(Action::Load) => state.load_checkpoint(),
        Some(Action::Save) => state.save_checkpoint(),
        Some(Action::Reset) => state.create_job(),
        Some(Action::Run) => {
            state.apply_quality_preset(*quality_preset);
            state.state = None;
            if let Err(error) = state.start_pipeline(jobs) {
                state.notice = Some(error);
            }
        }
        Some(Action::Resume) => {
            state.apply_quality_preset(*quality_preset);
            if let Err(error) = state.start_pipeline(jobs) {
                state.notice = Some(error);
            }
        }
        None => {}
    }
}

fn stage_stepper(
    ui: &mut egui::Ui,
    language: Language,
    job: &DubbingJobState,
    selected: PipelineStage,
) -> Option<PipelineStage> {
    let mut clicked = None;
    ScrollArea::horizontal()
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                for (index, stage) in PIPELINE_STAGES.into_iter().enumerate() {
                    if index > 0 {
                        let (line, _) =
                            ui.allocate_exact_size(Vec2::new(16.0, 58.0), Sense::hover());
                        ui.painter().line_segment(
                            [
                                egui::pos2(line.left(), line.center().y),
                                egui::pos2(line.right(), line.center().y),
                            ],
                            egui::Stroke::new(1.0, BORDER),
                        );
                    }
                    let status = job
                        .record(stage)
                        .map(|record| record.status)
                        .unwrap_or(StageStatus::Pending);
                    if stage_button(ui, language, stage, status, selected == stage).clicked() {
                        clicked = Some(stage);
                    }
                }
            });
        });
    clicked
}

fn stage_button(
    ui: &mut egui::Ui,
    language: Language,
    stage: PipelineStage,
    status: StageStatus,
    selected: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(108.0, 58.0), Sense::click());
    let (icon, color, status_label) = match status {
        StageStatus::Completed => (OrbIcon::Check, SUCCESS, "Done"),
        StageStatus::Running => (OrbIcon::Refresh, HONEY, "Active"),
        StageStatus::Failed => (OrbIcon::Error, ERROR, "Error"),
        StageStatus::Cancelled => (OrbIcon::Error, WARNING, "Cancelled"),
        StageStatus::Pending => (OrbIcon::Info, TEXT_SECONDARY, "Pending"),
    };
    let fill = if response.is_pointer_button_down_on() || selected {
        HOVER_FILL
    } else {
        ELEVATED
    };
    let border = if selected || response.hovered() || status == StageStatus::Running {
        HONEY
    } else {
        BORDER
    };
    ui.painter().rect(
        rect,
        RADIUS,
        fill,
        egui::Stroke::new(if selected { 2.0 } else { 1.0 }, border),
        egui::StrokeKind::Inside,
    );
    paint_icon_tinted(
        ui.painter(),
        egui::Rect::from_center_size(
            egui::pos2(rect.center().x, rect.top() + 17.0),
            Vec2::splat(20.0),
        ),
        icon,
        color,
        color,
    );
    ui.painter().text(
        egui::pos2(rect.center().x, rect.top() + 38.0),
        egui::Align2::CENTER_CENTER,
        stage_label(language, stage),
        egui::FontId::proportional(12.0),
        TEXT_PRIMARY,
    );
    ui.painter().text(
        egui::pos2(rect.center().x, rect.top() + 51.0),
        egui::Align2::CENTER_CENTER,
        t(language, status_label),
        egui::FontId::proportional(10.0),
        color,
    );
    response.widget_info(|| {
        WidgetInfo::labeled(
            egui::accesskit::Role::Button,
            ui.is_enabled(),
            format!(
                "{} · {}",
                stage_label(language, stage),
                t(language, status_label)
            ),
        )
    });
    response
}

fn stage_details(
    ui: &mut egui::Ui,
    language: Language,
    job: &DubbingJobState,
    stage: PipelineStage,
) {
    let Some(record) = job.record(stage) else {
        return;
    };
    crate::theme::nested_panel_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(stage_label(language, stage)).strong());
            ui.label(
                RichText::new(format!(
                    "{}: {}",
                    t(language, "Status"),
                    message(language, &format!("{:?}", record.status))
                ))
                .color(TEXT_SECONDARY),
            );
            if record.status == StageStatus::Running {
                ui.label(
                    RichText::new(format!(
                        "{}: {:.0}%",
                        t(language, "Stage progress"),
                        record.fraction * 100.0
                    ))
                    .color(HONEY),
                );
            }
        });
        if let Some(message) = &record.message {
            ui.label(RichText::new(crate::i18n::message(language, message)).color(TEXT_SECONDARY));
        }
        if let Some(error) = &record.error {
            ui.colored_label(ERROR, message(language, error));
        }
        if let Some(started) = record.started_at {
            ui.label(
                RichText::new(format!(
                    "{}: {}",
                    t(language, "Started"),
                    started.to_rfc3339()
                ))
                .small()
                .color(TEXT_SECONDARY),
            );
        }
        if let Some(finished) = record.finished_at {
            ui.label(
                RichText::new(format!(
                    "{}: {}",
                    t(language, "Finished"),
                    finished.to_rfc3339()
                ))
                .small()
                .color(TEXT_SECONDARY),
            );
        }
        ui.label(RichText::new(t(language, "Produced artifacts")).strong());
        let artifacts = artifact_paths(&record.artifacts);
        if artifacts.is_empty() {
            ui.label(
                RichText::new(t(language, "No produced artifact paths yet"))
                    .small()
                    .color(TEXT_SECONDARY),
            );
        } else {
            for (label, path) in artifacts {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(message(language, &label))
                            .small()
                            .color(TEXT_SECONDARY),
                    );
                    ui.label(
                        RichText::new(path.display().to_string())
                            .monospace()
                            .small(),
                    );
                });
            }
        }
    });
}

fn artifact_paths(artifacts: &StageArtifacts) -> Vec<(String, PathBuf)> {
    let mut paths = Vec::new();
    for (label, path) in [
        ("Source audio", artifacts.source_audio.as_ref()),
        ("Vocals", artifacts.vocals.as_ref()),
        ("Accompaniment", artifacts.accompaniment.as_ref()),
        ("Dubbed dialogue", artifacts.dubbed_dialogue.as_ref()),
        ("Mixed audio", artifacts.mixed_audio.as_ref()),
        ("Subtitles", artifacts.subtitles.as_ref()),
        ("Output video", artifacts.output.as_ref()),
        ("Provenance", artifacts.provenance.as_ref()),
    ] {
        if let Some(path) = path {
            paths.push((label.into(), path.clone()));
        }
    }
    if let Some(transcript) = &artifacts.transcript {
        for profile in &transcript.speakers {
            for clip in &profile.reference_clips {
                paths.push((
                    format!("Reference clip · {}", profile.id),
                    clip.path.clone(),
                ));
            }
        }
    }
    for segment in &artifacts.synthesized_segments {
        paths.push((
            format!("Synthesized · {}", segment.speaker),
            segment.audio_path.clone(),
        ));
    }
    for segment in &artifacts.aligned_segments {
        paths.push((
            format!("Aligned · {}", segment.speaker),
            segment.audio_path.clone(),
        ));
    }
    paths
}

fn stage_label(language: Language, stage: PipelineStage) -> &'static str {
    t(
        language,
        match stage {
            PipelineStage::Probe => "Probe",
            PipelineStage::ExtractAudio => "Extract audio",
            PipelineStage::StemSeparation => "Separate stems",
            PipelineStage::AsrAndDiarization => "ASR + speakers",
            PipelineStage::Translation => "Translation",
            PipelineStage::VoiceClonedTts => "Voice TTS",
            PipelineStage::TimeStretchAlign => "Time align",
            PipelineStage::MixAudio => "Mix audio",
            PipelineStage::MuxMkv => "Mux MKV",
            PipelineStage::Completed => "Completed",
            PipelineStage::Failed => "Failed",
            PipelineStage::Cancelled => "Cancelled",
        },
    )
}

fn transcript_editor(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut DubbingViewState,
    action: &mut Option<Action>,
) {
    let tr = |text| t(language, text);
    ui.add_space(SPACE_2);
    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Dialogue timeline"),
            Some(tr("Inline transcript and spoken-duration budgets")),
        );
        let transcript = state
            .state
            .as_mut()
            .and_then(|job| {
                job.stages
                    .iter_mut()
                    .find(|record| record.stage == PipelineStage::AsrAndDiarization)
            })
            .and_then(|record| record.artifacts.transcript.as_mut())
            .or(state.transcript_draft.as_mut());
        if let Some(transcript) = transcript {
            for profile in &transcript.speakers {
                ui.label(format!(
                    "{} · {} {} · {} {}",
                    profile.id,
                    format_duration(profile.total_speech_ms),
                    tr("speech"),
                    profile.reference_clips.len(),
                    tr("reference clips")
                ));
            }
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .max_height(ui.available_height().max(240.0))
                .show(ui, |ui| {
                    for segment in &mut transcript.segments {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} · {}–{}",
                                    segment.speaker,
                                    format_duration(segment.start_ms),
                                    format_duration(segment.end_ms)
                                ))
                                .monospace()
                                .color(TEXT_SECONDARY),
                            );
                            let (characters, syllables) = spoken_duration_budgets(
                                segment.duration_ms(),
                                state.translation_options.characters_per_second,
                                state.translation_options.syllables_per_second,
                            );
                            ui.label(format!(
                                "≤ {characters} {} · ≤ {syllables} {}",
                                tr("chars"),
                                tr("syllables")
                            ));
                        });
                        ui.add(TextEdit::multiline(&mut segment.text).desired_width(f32::INFINITY));
                        ui.separator();
                    }
                });
            if icon_text_button(ui, OrbIcon::Refresh, tr("Rebuild speaker totals")).clicked() {
                transcript.rebuild_speakers();
            }
        } else if empty_state(
            ui,
            EmptyState::new(
                OrbIcon::Dubbing,
                tr("No dubbing project"),
                tr("Load a checkpoint to inspect its dialogue timeline and resume work."),
            )
            .action(tr("Load project")),
        ) {
            *action = Some(Action::Load);
        }
    });
}

enum Action {
    InputDrop(DropSelection),
    ProjectDrop(DropSelection),
    Probe,
    Load,
    Save,
    Reset,
    Run,
    Resume,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_selection_is_a_state_action() {
        let mut state = DubbingViewState::default();
        state.select_stage(PipelineStage::Translation);
        assert_eq!(state.selected_stage, PipelineStage::Translation);
    }

    #[test]
    fn artifact_details_include_produced_paths() {
        let artifacts = StageArtifacts {
            source_audio: Some("work/source.wav".into()),
            output: Some("dubbed.mkv".into()),
            ..StageArtifacts::default()
        };
        let paths = artifact_paths(&artifacts);
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0].0, "Source audio");
        assert_eq!(paths[0].1, PathBuf::from("work/source.wav"));
        assert_eq!(paths[1].1, PathBuf::from("dubbed.mkv"));
    }
}
