use egui::{CollapsingHeader, DragValue, Grid, RichText, ScrollArea, TextEdit};
use meais_books::audiobook::voice_training::{dataset_needs_preparation, total_audio_minutes};
use meais_books::audiobook::voices::VoiceProfile;
use meais_core::MeaisPaths;

use crate::i18n::{t, Language};
use crate::icons::{icon_text_button, primary_icon_text_button, OrbIcon};
use crate::jobs::JobsState;
use crate::state::VoiceTrainingState;
use crate::theme::{
    pill, section_header, show_card, HONEY, SPACE_2, SPACE_3, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui::{training_dashboard, ThumbnailCache};
use crate::views::{error, format_duration, notice, path_editor};

#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut egui::Ui,
    language: Language,
    state: &mut VoiceTrainingState,
    jobs: &mut JobsState,
    paths: &MeaisPaths,
    thumbnails: &mut ThumbnailCache,
    manual_settings: bool,
    reduced_motion: bool,
) -> Option<VoiceProfile> {
    let tr = |text| t(language, text);
    let mut action = None;
    section_header(
        ui,
        tr("Voice training"),
        Some(tr(
            "Prepare an audiobook voice adapter and inspect its training plan",
        )),
    );
    ui.add_space(SPACE_3);

    show_card(ui, |ui| {
        section_header(
            ui,
            tr("Dataset and adapter"),
            Some(tr(
                "Long audio or a folder of clips — automatic slicing and transcription to 24 kHz FLAC",
            )),
        );
        Grid::new("voice-training-fields")
            .num_columns(2)
            .spacing([SPACE_3, SPACE_2])
            .show(ui, |ui| {
                ui.label(tr("Voice name"));
                ui.add(
                    TextEdit::singleline(&mut state.config.voice_name).desired_width(f32::INFINITY),
                );
                ui.end_row();
                ui.label(tr("Dataset folder or audio file"));
                if manual_settings {
                    path_editor(ui, &mut state.config.dataset_dir);
                } else {
                    ui.label(
                        RichText::new(crate::views::folder_label(&state.config.dataset_dir))
                            .color(crate::theme::TEXT_PRIMARY),
                    );
                }
                ui.end_row();
            });
        ui.add_space(SPACE_2);
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Folder, tr("Choose folder...")).clicked() {
                if let Some(folder) = crate::views::native_pick_folder(&state.config.dataset_dir) {
                    state.config.dataset_dir = folder;
                }
            }
            if icon_text_button(ui, OrbIcon::Folder, tr("Choose audio file...")).clicked() {
                if let Some(file) = crate::views::native_pick_file(
                    &state.config.dataset_dir,
                    tr("Choose audio file..."),
                ) {
                    state.config.dataset_dir = file;
                }
            }
            let running = jobs
                .voice
                .progress
                .as_ref()
                .is_some_and(|progress| progress.is_running());
            if icon_text_button(
                ui,
                OrbIcon::Scan,
                tr("Prepare dataset (slice + transcribe)"),
            )
            .clicked()
                && !state.preparing
                && !running
            {
                state.prepare_dataset(paths, language);
            }
            if state.preparing {
                ui.label(tr("Slicing audio and transcribing clips..."));
            }
        });
        ui.add_space(SPACE_2);
        ui.label(
            RichText::new(tr(
                "Voice adapters are saved to the managed Voice LoRA library. Export them from Model Manager.",
            ))
            .small()
            .color(TEXT_SECONDARY),
        );
        if manual_settings {
            CollapsingHeader::new(tr("Advanced"))
                .default_open(true)
                .show(ui, |ui| {
                    ui.label(tr("Base model ID"));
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
        if manual_settings {
            ui.checkbox(
                &mut state.config.tempo_tags,
                tr("Analyze and apply tempo tags"),
            );
        }
        ui.horizontal_wrapped(|ui| {
            if icon_text_button(ui, OrbIcon::Scan, tr("Scan dataset")).clicked() {
                action = Some(Action::Scan);
            }
            if manual_settings
                && primary_icon_text_button(ui, OrbIcon::Train, tr("Dry run")).clicked()
            {
                action = Some(Action::DryRun);
            }
            let running = jobs
                .voice
                .progress
                .as_ref()
                .is_some_and(|progress| progress.is_running());
            if icon_text_button(ui, OrbIcon::Play, tr("Start voice training")).clicked() && !running
            {
                action = Some(Action::StartTraining);
            }
            if manual_settings
                && icon_text_button(ui, OrbIcon::Save, tr("Save dry-run manifest")).clicked()
            {
                action = Some(Action::SaveManifest);
            }
            if icon_text_button(ui, OrbIcon::Voice, tr("Register voice in Books")).clicked() {
                action = Some(Action::Register);
            }
        });
    });

    ui.add_space(SPACE_3);
    if training_dashboard(
        ui,
        language,
        tr("Voice training dashboard"),
        jobs.voice.progress.as_ref(),
        &jobs.voice.telemetry,
        thumbnails,
        reduced_motion,
        false,
    ) {
        jobs.cancel_voice();
    }

    error(ui, language, &state.error);
    notice(ui, language, &state.notice);
    if let Some(path) = &state.manifest_path {
        CollapsingHeader::new(tr("Details")).show(ui, |ui| {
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
            section_header(ui, tr("Dataset scan"), None);
            ui.horizontal_wrapped(|ui| {
                pill(ui, format!("{}: {}", tr("Clips"), state.clips.len()));
                pill(
                    ui,
                    format!("{:.2} {}", total_audio_minutes(&state.clips), tr("minutes")),
                );
                pill(ui, format!("{txt} {}", tr("TXT sidecars")));
                pill(ui, format!("{metadata} {}", tr("metadata.csv rows")));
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
                                .strong()
                                .color(TEXT_PRIMARY),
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
                tr("Dry-run plan"),
                Some(tr("No training process has been started")),
            );
            ui.horizontal_wrapped(|ui| {
                pill(
                    ui,
                    format!("{} {}", plan.optimizer_steps_per_epoch, tr("steps / epoch")),
                );
                pill(
                    ui,
                    format!("{} {}", plan.optimizer_steps, tr("optimizer steps")),
                );
                pill(ui, format!("{:.1} GiB VRAM", plan.vram_estimate_gb));
            });
            ui.label(format!(
                "{}: {}",
                tr("Needed models"),
                plan.needed_models.join(", ")
            ));
            ui.label(format!(
                "{}: {} · {}: {}",
                tr("Base model"),
                plan.base_model_id,
                tr("voice"),
                plan.voice_name
            ));
            ui.add_space(SPACE_2);
            section_header(ui, tr("Tempo report"), None);
            for (tag, summary) in &plan.tempo.tags {
                let rate = summary
                    .median_chars_per_second
                    .map(|value| format!("{value:.1} {}", tr("chars/s")))
                    .unwrap_or_else(|| tr("unmeasured").into());
                let wpm = summary
                    .median_words_per_minute
                    .map(|value| format!("{value:.0} WPM"))
                    .unwrap_or_else(|| tr("unmeasured").into());
                ui.label(format!(
                    "{tag}: {} {} · {} {} · {rate} · {wpm}",
                    summary.clips,
                    tr("clips"),
                    summary.script_clips,
                    tr("script tags")
                ));
            }
            if !plan.tempo.reread.is_empty() {
                ui.label(format!(
                    "{}: {}",
                    tr("Clips to reread"),
                    plan.tempo.reread.join(", ")
                ));
            }
        });
    }

    match action {
        Some(Action::Scan) => {
            if dataset_needs_preparation(&state.config.dataset_dir)
                || state.config.dataset_dir.is_file()
            {
                state.error = Some(
                    if language == Language::Russian {
                        "Сначала подготовьте датасет кнопкой «Подготовить датасет (нарезка + расшифровка)» или нажмите «Начать обучение голоса» — подготовка запустится автоматически."
                    } else {
                        "Run \"Prepare dataset (slice + transcribe)\" first, or press Start voice training and preparation will run automatically."
                    }
                    .into(),
                );
            } else {
                state.scan();
            }
        }
        Some(Action::DryRun) => state.dry_run(),
        Some(Action::StartTraining) => {
            if let Err(error) = jobs.start_voice(state.config.clone(), paths) {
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
