use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use clap::{Args, Subcommand};
use meais_core::export::{export_project, ExportProjectRequest};
use meais_core::job_history::{JobHistoryEntry, JobHistoryStatus, JobHistoryStore};
use meais_core::MeaisPaths;
use serde_json::json;
use uuid::Uuid;

use crate::output::emit;

#[derive(Debug, Args)]
pub struct ExportArgs {
    #[command(subcommand)]
    command: ExportCommand,
}

#[derive(Debug, Subcommand)]
enum ExportCommand {
    Project(ProjectExportArgs),
}

#[derive(Debug, Args)]
struct ProjectExportArgs {
    #[arg(long, value_name = "FILE", help = "Destination ZIP archive")]
    output: PathBuf,
    #[arg(long, value_name = "DIR", help = "Finished book output directory")]
    books_dir: Option<PathBuf>,
    #[arg(long, value_name = "DIR", help = "Generated image output directory")]
    images_dir: Option<PathBuf>,
    #[arg(long, value_name = "DIR", help = "Dubbed media output directory")]
    dubbing_dir: Option<PathBuf>,
    #[arg(
        long = "model",
        value_name = "ID",
        help = "Model ID used for the outputs"
    )]
    models_used: Vec<String>,
    #[arg(
        long,
        value_name = "CODE",
        help = "Output language code, for example en or ru"
    )]
    language: Option<String>,
}

pub async fn run(args: ExportArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        ExportCommand::Project(args) => project(args, paths, json_output),
    }
}

fn project(args: ProjectExportArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let mut request = ExportProjectRequest::with_default_directories(paths, &args.output);
    if args.books_dir.is_some() {
        request.books_dir = args.books_dir;
    }
    if args.images_dir.is_some() {
        request.images_dir = args.images_dir;
    }
    if args.dubbing_dir.is_some() {
        request.dubbing_dir = args.dubbing_dir;
    }
    request.models_used = args.models_used;
    request.language = args.language.unwrap_or_else(detect_language);
    request.settings = json!({
        "source_directories": {
            "books": request.books_dir,
            "images": request.images_dir,
            "dubbing": request.dubbing_dir,
        }
    });

    let id = Uuid::new_v4().to_string();
    let started_at = Utc::now();
    let result = export_project(&request);
    let mut entry = JobHistoryEntry::new(
        &id,
        "export",
        "Project archive export",
        if result.is_ok() {
            JobHistoryStatus::Completed
        } else {
            JobHistoryStatus::Failed
        },
        started_at,
        serde_json::to_value(&request).context("serializing export job parameters")?,
    );
    match &result {
        Ok(report) => entry.output_paths = vec![report.output.clone()],
        Err(error) => entry = entry.with_error(error.to_string()),
    }
    JobHistoryStore::new(paths)
        .record(entry)
        .context("saving project export job history")?;

    match result {
        Ok(report) => {
            let file_count = report.metadata.included_files.len();
            emit(
                json_output,
                "export project",
                json!({"job_id": id, "report": report}),
                format!("Exported {file_count} file(s) to {}", args.output.display()),
            )
        }
        Err(error) => Err(anyhow!(error)),
    }
}

fn detect_language() -> String {
    std::env::var_os("LC_ALL")
        .or_else(|| std::env::var_os("LANG"))
        .map(|locale| locale.to_string_lossy().into_owned())
        .filter(|locale| locale.to_ascii_lowercase().starts_with("ru"))
        .map(|_| "ru".into())
        .unwrap_or_else(|| "en".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_export_records_a_retryable_completed_job() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path().join("data"));
        let images = directory.path().join("images");
        std::fs::create_dir_all(&images).unwrap();
        std::fs::write(images.join("result.png"), b"image").unwrap();
        let output = directory.path().join("project.zip");
        let args = ProjectExportArgs {
            output: output.clone(),
            books_dir: None,
            images_dir: Some(images),
            dubbing_dir: None,
            models_used: vec!["canvas-model".into()],
            language: Some("en".into()),
        };

        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime
            .block_on(run(
                ExportArgs {
                    command: ExportCommand::Project(args),
                },
                &paths,
                false,
            ))
            .expect("run export command");

        let history = JobHistoryStore::new(&paths).load().expect("load history");
        assert_eq!(history.entries.len(), 1);
        let entry = &history.entries[0];
        assert_eq!(entry.kind, "export");
        assert_eq!(entry.status, JobHistoryStatus::Completed);
        assert_eq!(entry.output_paths, vec![output.clone()]);
        assert_eq!(entry.parameters["models_used"][0], "canvas-model");
        assert!(output.is_file());
    }
}
