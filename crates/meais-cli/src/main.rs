#![forbid(unsafe_code)]

mod commands;
mod output;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use meais_core::MeaisPaths;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "meais",
    version,
    about = "MEAIS Chat local studio and service CLI"
)]
struct Cli {
    #[arg(long, global = true, help = "Emit structured JSON")]
    pub json: bool,

    #[arg(
        long,
        global = true,
        value_name = "PATH",
        help = "Override the MEAIS data directory"
    )]
    pub data_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Chat(commands::chat::ChatArgs),
    Books(commands::books::BooksArgs),
    Images(commands::images::ImagesArgs),
    Dubbing(commands::dubbing::DubbingArgs),
    Export(commands::export::ExportArgs),
    Viewer(commands::viewer::ViewerArgs),
    Models(commands::models::ModelsArgs),
    Gui(commands::gui::GuiArgs),
    Jobs(commands::jobs::JobsArgs),
    Session(commands::session::SessionArgs),
    Setup(commands::setup::SetupArgs),
    Doctor(commands::doctor::DoctorArgs),
}

impl Command {
    fn name(&self) -> &'static str {
        match self {
            Self::Chat(_) => "chat",
            Self::Books(_) => "books",
            Self::Images(_) => "images",
            Self::Dubbing(_) => "dubbing",
            Self::Export(_) => "export",
            Self::Viewer(_) => "viewer",
            Self::Models(_) => "models",
            Self::Gui(_) => "gui",
            Self::Jobs(_) => "jobs",
            Self::Session(_) => "session",
            Self::Setup(_) => "setup",
            Self::Doctor(_) => "doctor",
        }
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("meais=warn")),
        )
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init()
        .ok();

    let cli = Cli::parse();
    let json = cli.json;
    let command = cli.command.name();
    if let Err(error) = run(cli).await {
        output::emit_error(json, command, &error);
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<()> {
    let paths = resolve_paths(cli.data_dir.as_ref())?;
    match cli.command {
        Command::Chat(args) => commands::chat::run(args, &paths, cli.json).await,
        Command::Books(args) => commands::books::run(args, &paths, cli.json).await,
        Command::Images(args) => commands::images::run(args, &paths, cli.json).await,
        Command::Dubbing(args) => commands::dubbing::run(args, &paths, cli.json).await,
        Command::Export(args) => commands::export::run(args, &paths, cli.json).await,
        Command::Viewer(args) => commands::viewer::run(args, &paths, cli.json).await,
        Command::Models(args) => commands::models::run(args, &paths, cli.json).await,
        Command::Gui(args) => commands::gui::run(args, &paths, cli.json).await,
        Command::Jobs(args) => commands::jobs::run(args, &paths, cli.json).await,
        Command::Session(args) => commands::session::run(args, &paths, cli.json).await,
        Command::Setup(args) => commands::setup::run(args, &paths, cli.json).await,
        Command::Doctor(args) => commands::doctor::run(args, &paths, cli.json).await,
    }
}

fn resolve_paths(data_dir: Option<&PathBuf>) -> Result<MeaisPaths> {
    match data_dir {
        Some(path) if path.as_os_str().is_empty() => anyhow::bail!("--data-dir must not be empty"),
        Some(path) => Ok(MeaisPaths::from_home(path)),
        None => MeaisPaths::resolve().context("resolving MEAIS paths"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_and_job_commands_parse_with_global_output_flags() {
        for arguments in [
            vec!["meais", "--json", "gui", "status"],
            vec!["meais", "gui", "open", "viewer", "--path", "/tmp/images"],
            vec!["meais", "gui", "action", "send-chat", "hello world"],
            vec!["meais", "gui", "notify", "saved", "--error"],
            vec!["meais", "jobs", "list", "--data-dir", "/tmp/meais"],
            vec!["meais", "jobs", "cancel", "job-id"],
            vec!["meais", "jobs", "history", "--json"],
            vec!["meais", "jobs", "history", "--clear"],
            vec!["meais", "jobs", "retry", "job-id"],
            vec!["meais", "gui", "open", "jobs"],
            vec!["meais", "gui", "action", "retry-job", "job-id"],
            vec!["meais", "gui", "action", "export-project"],
            vec!["meais", "gui", "action", "export-project", "project.zip"],
            vec![
                "meais",
                "export",
                "project",
                "--output",
                "project.zip",
                "--json",
            ],
            vec![
                "meais",
                "export",
                "project",
                "--output",
                "project.zip",
                "--books-dir",
                "books",
                "--images-dir",
                "images",
                "--dubbing-dir",
                "dubbing",
                "--model",
                "canvas-model",
                "--language",
                "ru",
            ],
            vec!["meais", "session", "status", "--json"],
            vec!["meais", "session", "restore"],
            vec!["meais", "session", "discard"],
            vec!["meais", "gui", "action", "save-session"],
            vec!["meais", "gui", "action", "restore-session"],
            vec!["meais", "gui", "action", "discard-restore"],
            vec!["meais", "gui", "set", "autosave", "true"],
            vec!["meais", "gui", "set", "autosave-interval", "30"],
            vec!["meais", "gui", "set", "language", "en"],
            vec!["meais", "gui", "set", "language", "ru"],
            vec!["meais", "gui", "action", "toggle-language"],
            vec!["meais", "gui", "open", "setup-wizard"],
            vec!["meais", "gui", "action", "open-setup-wizard"],
            vec!["meais", "gui", "action", "wizard-next"],
            vec!["meais", "gui", "action", "wizard-back"],
            vec!["meais", "gui", "action", "wizard-skip"],
            vec!["meais", "gui", "action", "wizard-finish"],
            vec!["meais", "gui", "action", "wizard-download-ffmpeg"],
            vec![
                "meais",
                "gui",
                "action",
                "wizard-download-model",
                "z-image-turbo",
            ],
            vec!["meais", "gui", "action", "wizard-example", "viewer"],
            vec!["meais", "setup", "status", "--json"],
            vec!["meais", "setup", "reset", "--json"],
            vec!["meais", "setup", "plan", "--json"],
        ] {
            Cli::try_parse_from(arguments).expect("new CLI command should parse");
        }
    }

    #[test]
    fn export_project_requires_an_output_archive() {
        assert!(Cli::try_parse_from(["meais", "export", "project"]).is_err());
    }

    #[test]
    fn forge_check_and_legacy_record_verification_both_parse() {
        Cli::try_parse_from([
            "meais",
            "images",
            "forge",
            "check",
            "--dataset",
            "dataset",
            "--output",
            "output",
            "--model-age",
            "18",
        ])
        .expect("forge check should parse");
        Cli::try_parse_from(["meais", "images", "forge", "record.json"])
            .expect("legacy forge verification should parse");
        Cli::try_parse_from(["meais", "models", "list"]).expect("models list should still parse");
    }
}
