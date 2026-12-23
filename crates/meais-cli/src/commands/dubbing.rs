use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_core::MeaisPaths;
use meais_dubbing::media::{ffprobe_command, parse_ffprobe_json};
use meais_dubbing::{
    DubbingJobConfig, DubbingJobState, DubbingPipeline, LanguageCode, PIPELINE_STAGES,
};
use serde_json::json;

use crate::output::emit;

#[derive(Debug, Args)]
pub struct DubbingArgs {
    #[command(subcommand)]
    command: DubbingCommand,
}

#[derive(Debug, Subcommand)]
enum DubbingCommand {
    Probe {
        input: PathBuf,
        #[arg(long, default_value = "ffprobe")]
        ffprobe: PathBuf,
        #[arg(long, help = "Parse existing ffprobe JSON and include stream metadata")]
        probe_json: Option<PathBuf>,
    },
    Plan {
        input: PathBuf,
        output: PathBuf,
        work_dir: PathBuf,
        #[arg(long, default_value = "ru")]
        target_language: String,
        #[arg(long)]
        source_language: Option<String>,
    },
    Status {
        checkpoint: PathBuf,
    },
    Resume {
        checkpoint: PathBuf,
    },
}

pub async fn run(args: DubbingArgs, _paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        DubbingCommand::Probe {
            input,
            ffprobe,
            probe_json,
        } => {
            let command = ffprobe_command(ffprobe, &input);
            let probe = probe_json
                .map(|path| {
                    let text = std::fs::read_to_string(&path)
                        .with_context(|| format!("reading {}", path.display()))?;
                    parse_ffprobe_json(&text).context("parsing ffprobe JSON")
                })
                .transpose()?;
            if let Some(probe) = &probe {
                probe
                    .validate_for_dubbing()
                    .context("validating media probe")?;
            }
            let human = format!(
                "Command: {}\nVideo streams: {}\nAudio streams: {}\nSubtitle streams: {}",
                command.display_command(),
                probe.as_ref().map_or(0, |probe| probe.video_streams.len()),
                probe.as_ref().map_or(0, |probe| probe.audio_streams.len()),
                probe
                    .as_ref()
                    .map_or(0, |probe| probe.subtitle_streams.len())
            );
            emit(
                json_output,
                "dubbing probe",
                json!({
                    "input": input,
                    "command": command.display_command(),
                    "program": command.program,
                    "arguments": command.argv,
                    "probe": probe,
                }),
                human,
            )
        }
        DubbingCommand::Plan {
            input,
            output,
            work_dir,
            target_language,
            source_language,
        } => {
            let config = build_config(input, output, work_dir, &target_language, source_language)?;
            let checkpoint = DubbingPipeline::checkpoint_path(&config);
            let state = DubbingJobState::new(config).context("creating dubbing plan")?;
            let human = format!(
                "Job: {}\nInput: {}\nOutput: {}\nTarget: {}\nStages: {}\nCheckpoint: {}\nNext stage: {:?}",
                state.job_id,
                state.config.input_path.display(),
                state.config.output_path.display(),
                state.config.target_language,
                PIPELINE_STAGES.len(),
                checkpoint.display(),
                state.next_pending_stage()
            );
            emit(
                json_output,
                "dubbing plan",
                json!({"state": state, "checkpoint": checkpoint, "stages": PIPELINE_STAGES}),
                human,
            )
        }
        DubbingCommand::Status { checkpoint } => {
            let state = DubbingJobState::load(&checkpoint).context("loading dubbing checkpoint")?;
            let human = status_text(&state, &checkpoint);
            emit(json_output, "dubbing status", state, human)
        }
        DubbingCommand::Resume { checkpoint } => {
            let state = DubbingJobState::load(&checkpoint).context("loading dubbing checkpoint")?;
            let next = state.next_pending_stage();
            let value = json!({
                "checkpoint": checkpoint,
                "job_id": state.job_id,
                "config": state.config,
                "current_stage": state.current_stage,
                "resume_stage": next,
                "completed_stages": state.stages.iter().filter(|record| record.status == meais_dubbing::StageStatus::Completed).count(),
                "progress_percentage": state.progress_percentage(),
                "resumable": next.is_some(),
            });
            let human = format!(
                "{}\nResume stage: {}\nResumable: {}",
                status_text(&state, &checkpoint),
                next.map(|stage| format!("{stage:?}"))
                    .unwrap_or_else(|| "none".into()),
                next.is_some()
            );
            emit(json_output, "dubbing resume", value, human)
        }
    }
}

fn build_config(
    input: PathBuf,
    output: PathBuf,
    work_dir: PathBuf,
    target_language: &str,
    source_language: Option<String>,
) -> Result<DubbingJobConfig> {
    let target = LanguageCode::new(target_language).context("parsing target language")?;
    let mut config = DubbingJobConfig::new(input, output, work_dir, target);
    config.source_language = source_language
        .map(LanguageCode::new)
        .transpose()
        .context("parsing source language")?;
    config.validate().context("validating dubbing job")?;
    Ok(config)
}

fn status_text(state: &DubbingJobState, checkpoint: &Path) -> String {
    format!(
        "Job: {}\nCheckpoint: {}\nCurrent stage: {:?}\nNext pending: {:?}\nProgress: {:.1}%\nUpdated: {}",
        state.job_id,
        checkpoint.display(),
        state.current_stage,
        state.next_pending_stage(),
        state.progress_percentage(),
        state.updated_at
    )
}
