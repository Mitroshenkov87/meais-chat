use egui::{CollapsingHeader, DragValue, Grid, RichText, ScrollArea, TextEdit};
use meais_books::audiobook::voice_training::total_audio_minutes;
use meais_books::audiobook::voices::VoiceProfile;
use meais_core::MeaisPaths;

use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::VoiceTrainingState;
use crate::theme::{pill, section_header, show_card, HONEY, SPACE_2, SPACE_3, TEXT_SECONDARY};
use crate::ui::{training_dashboard, ThumbnailCache};
use crate::views::{error, format_duration, notice, path_editor};

pub fn show(
    ui: &mut egui::Ui,
    state: &mut VoiceTrainingState,
    jobs: &mut JobsState,
    paths: &MeaisPaths,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
) -> Option<VoiceProfile> {
    let mut action = None;
    section_header(
        ui,
        "Voice training",
        Some("Prepare an audiobook voice adapter and inspect its training plan"),
    );
    ui.add_space(SPACE_3);

    show_card(ui, |ui| {
        section_header(
            ui,
            "Dataset and adapter",
            Some("WAV clips with TXT sidecars or metadata.csv transcripts"),
        );
        Grid::new("voice-training-fields")
            .num_columns(2)
            .spacing([SPACE_3, SPACE_2])
            .show(ui, |ui| {
                ui.label("Voice name");
                ui.add(
                    TextEdit::singleline(&mut state.config.voice_name).desired_width(f32::INFINITY),
                );
                ui.end_row();
                ui.label("Dataset directory");
                path_editor(ui, &mut state.config.dataset_dir);
                ui.end_row();
            });
        ui.add_space(SPACE_2);
        if manual_settings {
            CollapsingHeader::new("Advanced")
                .default_open(true)
                .show(ui, |ui| {
                    ui.label("Base model ID");
                    ui.add(
                        TextEdit::singleline(&mut state.config.base_model_id)
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.add(
                            DragValue::new(&mut state.config.rank)
                                .prefix("Rank ")
                                .range(1..=512),
                        );
                        ui.add(
                            DragValue::new(&mut state.config.alpha)
                                .prefix("Alpha ")
                                .range(1..=1_024),
                        );
                        ui.add(
                            DragValue::new(&mut state.config.lr)
                                .prefix("LR ")
                                .speed(0.000001)
                                .range(0.000001..=0.1)
                                .custom_formatter(|value, _| format!("{value:.1e}")),
                        );
                        ui.add(
                            DragValue::new(&mut state.config.epochs)
                                .prefix("Epochs ")
                                .range(1..=200),
                        );
                        ui.add(
                            DragValue::new(&mut state.config.batch_size)
                                .prefix("Batch ")
                                .range(1..=64),
                        );
                        ui.add(
                            DragValue::new(&mut state.config.grad_accum)
                                .prefix("Grad accum ")
                                .range(1..=64),
                        );
                        ui.add(
                            DragValue::new(&mut state.config.adapter_scale)
                                .prefix("Adapter scale ")
                                .speed(0.01)
                                .range(0.0..=2.0)
                                .fixed_decimals(2),
                        );
                    });
                });
        }
        ui.checkbox(&mut state.config.tempo_tags, "Analyze and apply tempo tags");
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Scan, "Scan dataset").clicked() {
                action = Some(Action::Scan);
            }
            if primary_icon_text_button(ui, OrbIcon::Train, "Dry run").clicked() {
                action = Some(Action::DryRun);
            }
            let running = jobs
                .voice
                .progress
                .as_ref()
                .is_some_and(|progress| progress.is_running());
            if icon_text_button(ui, OrbIcon::Play, "Start voice training").clicked() && !running {
                action = Some(Action::StartTraining);
            }
            if icon_text_button(ui, OrbIcon::Save, "Save dry-run manifest").clicked() {
                action = Some(Action::SaveManifest);
            }
            if icon_text_button(ui, OrbIcon::Voice, "Register voice in Books").clicked() {
                action = Some(Action::Register);
            }
        });
    });

    ui.add_space(SPACE_3);
    if training_dashboard(
        ui,
        "Voice training dashboard",
        jobs.voice.progress.as_ref(),
        &jobs.voice.telemetry,
        thumbnails,
        reduced_motion,
        false,
    ) {
        jobs.cancel_voice();
    }

    error(ui, &state.error);
    notice(ui, &state.notice);
    if let Some(path) = &state.manifest_path {
        CollapsingHeader::new("Details").show(ui, |ui| {
            ui.label(
                RichText::new(path.display().to_string())
                    .monospace()
                    .small()
                    .color(TEXT_SECONDARY),
            );
        });
    }

    if !state.clips.is_empty() {
        ui.add_space(SPACE_3);
        show_card(ui, |ui| {
            let txt = state
                .clips
                .iter()
                .filter(|clip| clip.transcript_source == "txt")
                .count();
            let metadata = state
                .clips
                .iter()
                .filter(|clip| clip.transcript_source == "metadata_csv")
                .count();
            section_header(ui, "Dataset scan", None);
            ui.horizontal_wrapped(|ui| {
                pill(ui, format!("{} clips", state.clips.len()));
                pill(
                    ui,
                    format!("{:.2} minutes", total_audio_minutes(&state.clips)),
                );
                pill(ui, format!("{txt} TXT sidecars"));
                pill(ui, format!("{metadata} metadata.csv rows"));
            });
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .max_height(240.0)
                .show(ui, |ui| {
                    for clip in &state.clips {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(
                                    clip.audio.file_name().unwrap_or_default().to_string_lossy(),
                                )
                                .strong(),
                            );
                            ui.label(
                                RichText::new(format_duration(clip.duration_ms))
                                    .monospace()
                                    .color(HONEY),
                            );
                            ui.label(
                                RichText::new(&clip.transcript_source)
                                    .small()
                                    .color(TEXT_SECONDARY),
                            );
                        });
                        ui.label(
                            RichText::new(&clip.transcript)
                                .small()
                                .color(TEXT_SECONDARY),
                        );
                        ui.add_space(SPACE_2);
                    }
                });
        });
    }

    if let Some(plan) = &state.plan {
        ui.add_space(SPACE_3);
        show_card(ui, |ui| {
            section_header(
                ui,
                "Dry-run plan",
                Some("No training process has been started"),
            );
            ui.horizontal_wrapped(|ui| {
                pill(
                    ui,
                    format!("{} steps / epoch", plan.optimizer_steps_per_epoch),
                );
                pill(ui, format!("{} optimizer steps", plan.optimizer_steps));
                pill(ui, format!("{:.1} GiB VRAM", plan.vram_estimate_gb));
            });
            ui.label(format!("Needed models: {}", plan.needed_models.join(", ")));
            ui.label(format!(
                "Base model: {} · voice: {}",
                plan.base_model_id, plan.voice_name
            ));
            ui.add_space(SPACE_2);
            section_header(ui, "Tempo report", None);
            for (tag, summary) in &plan.tempo.tags {
                let rate = summary
                    .median_chars_per_second
                    .map(|value| format!("{value:.1} chars/s"))
                    .unwrap_or_else(|| "unmeasured".into());
                let wpm = summary
                    .median_words_per_minute
                    .map(|value| format!("{value:.0} WPM"))
                    .unwrap_or_else(|| "unmeasured".into());
                ui.label(format!(
                    "{tag}: {} clips · {} script tags · {rate} · {wpm}",
                    summary.clips, summary.script_clips
                ));
            }
            if !plan.tempo.reread.is_empty() {
                ui.label(format!("Clips to reread: {}", plan.tempo.reread.join(", ")));
            }
        });
    }

    match action {
        Some(Action::Scan) => state.scan(),
        Some(Action::DryRun) => state.dry_run(),
        Some(Action::StartTraining) => {
            if let Err(error) =
                jobs.start_voice(state.config.clone(), paths.state().join("voice-training"))
            {
                state.error = Some(error);
            }
        }
        Some(Action::SaveManifest) => state.save_manifest(paths),
        Some(Action::Register) => return state.register_voice(paths),
        None => {}
    }
    None
}

enum Action {
    Scan,
    DryRun,
    StartTraining,
    SaveManifest,
    Register,
}
