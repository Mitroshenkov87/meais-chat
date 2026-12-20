use anyhow::Result;
use clap::{Args, Subcommand};
use meais_core::MeaisPaths;
use serde_json::{json, Value};

use crate::commands::gui;
use crate::output::emit;

#[derive(Debug, Args)]
pub struct JobsArgs {
    #[command(subcommand)]
    command: JobsCommand,
}

#[derive(Debug, Subcommand)]
enum JobsCommand {
    List,
    Status { id: String },
    Cancel { id: String },
}

pub async fn run(args: JobsArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        JobsCommand::List => {
            let data = gui::request(paths, "jobs.list", Value::Null)?;
            let human = jobs_text(data["jobs"].as_array());
            emit(json_output, "jobs list", data, human)
        }
        JobsCommand::Status { id } => {
            let data = gui::request(paths, "jobs.status", json!({"id": id}))?;
            let human = data["job"].as_object().map_or_else(
                || "Job status unavailable".to_owned(),
                |job| job_text(&Value::Object(job.clone())),
            );
            emit(json_output, "jobs status", data, human)
        }
        JobsCommand::Cancel { id } => {
            let data = gui::request(paths, "jobs.cancel", json!({"id": id}))?;
            emit(json_output, "jobs cancel", data, "Cancellation requested")
        }
    }
}

fn jobs_text(jobs: Option<&Vec<Value>>) -> String {
    let Some(jobs) = jobs else {
        return "No jobs".into();
    };
    if jobs.is_empty() {
        return "No jobs".into();
    }
    jobs.iter().map(job_text).collect::<Vec<_>>().join("\n")
}

fn job_text(job: &Value) -> String {
    let fraction = job["fraction"]
        .as_f64()
        .map(|fraction| format!("{:.1}%", fraction * 100.0))
        .unwrap_or_else(|| "unknown".into());
    let eta = job["eta_seconds"]
        .as_f64()
        .map(|eta| format!("{eta:.1}s"))
        .unwrap_or_else(|| "unknown".into());
    format!(
        "{}  {}  {}  {}  {}  elapsed {:.1}s  ETA {}\n    {}",
        job["id"].as_str().unwrap_or_default(),
        job["kind"].as_str().unwrap_or_default(),
        job["status"].as_str().unwrap_or_default(),
        job["title"].as_str().unwrap_or_default(),
        fraction,
        job["elapsed_seconds"].as_f64().unwrap_or_default(),
        eta,
        job["step"].as_str().unwrap_or_default(),
    )
}
