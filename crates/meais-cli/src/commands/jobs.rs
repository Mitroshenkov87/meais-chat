use anyhow::Result;
use clap::{Args, Subcommand};
use meais_core::job_history::JobHistoryStore;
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
    Status {
        id: String,
    },
    Cancel {
        id: String,
    },
    History {
        #[arg(long)]
        clear: bool,
    },
    Retry {
        id: String,
    },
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
        JobsCommand::History { clear: true } => {
            let data = match gui::request_if_running(paths, "jobs.history.clear", Value::Null)? {
                Some(data) => data,
                None => {
                    let store = JobHistoryStore::new(paths);
                    store.clear()?;
                    json!({"cleared": true, "path": store.path()})
                }
            };
            emit(json_output, "jobs history", data, "Job history cleared")
        }
        JobsCommand::History { clear: false } => {
            let store = JobHistoryStore::new(paths);
            let history = store.load()?;
            let count = history.entries.len();
            let data = json!({
                "entries": history.entries,
                "count": count,
                "path": store.path(),
            });
            let human = history_text(data["entries"].as_array());
            emit(json_output, "jobs history", data, human)
        }
        JobsCommand::Retry { id } => {
            let data = gui::request_or_launch(paths, "jobs.retry", json!({"id": id}))?;
            let new_id = data["job_id"].as_str().unwrap_or("unknown").to_owned();
            emit(
                json_output,
                "jobs retry",
                data,
                format!("Retried {id} as job {new_id}"),
            )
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

fn history_text(entries: Option<&Vec<Value>>) -> String {
    let Some(entries) = entries else {
        return "No job history".into();
    };
    if entries.is_empty() {
        return "No job history".into();
    }
    entries
        .iter()
        .map(|entry| {
            let mut line = format!(
                "{}  {}  {}  {}\n    Started {} · ended {}",
                entry["id"].as_str().unwrap_or_default(),
                entry["kind"].as_str().unwrap_or_default(),
                entry["status"].as_str().unwrap_or_default(),
                entry["title"].as_str().unwrap_or_default(),
                entry["started_at"].as_str().unwrap_or_default(),
                entry["ended_at"].as_str().unwrap_or_default(),
            );
            if let Some(error) = entry["error"].as_str() {
                line.push_str(&format!("\n    Error: {error}"));
            }
            if let Some(hint) = entry["hint"].as_str() {
                line.push_str(&format!("\n    How to fix: {hint}"));
            }
            let outputs = entry["output_paths"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>();
            if !outputs.is_empty() {
                line.push_str(&format!("\n    Outputs: {}", outputs.join(", ")));
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_output_includes_failure_guidance_and_outputs() {
        let entries = vec![json!({
            "id": "job-1",
            "kind": "canvas",
            "status": "failed",
            "title": "Image generation",
            "started_at": "2026-01-01T00:00:00Z",
            "ended_at": "2026-01-01T00:01:00Z",
            "error": "CUDA out of memory",
            "hint": "Choose settings that fit 16 GB",
            "output_paths": ["output.png"],
        })];
        let text = history_text(Some(&entries));
        assert!(text.contains("CUDA out of memory"));
        assert!(text.contains("How to fix: Choose settings that fit 16 GB"));
        assert!(text.contains("Outputs: output.png"));
        assert_eq!(history_text(Some(&Vec::new())), "No job history");
    }
}
