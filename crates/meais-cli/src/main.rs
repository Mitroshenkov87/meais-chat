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
    Voices(commands::voices::VoicesArgs),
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
            Self::Voices(_) => "voices",
        }
    }
}

#[cfg(test)]
mod setup_tests {
    use super::*;
    use crate::commands::setup::{SetupArgs, SetupCommand};
    use meais_core::sd_cli::SdCliBackend;

    fn setup_args(arguments: &[&str]) -> SetupArgs {
        let cli =
            Cli::try_parse_from(std::iter::once("meais").chain(arguments.iter().copied())).unwrap();
        match cli.command {
            Command::Setup(args) => args,
            _ => panic!("expected setup command"),
        }
    }

    #[test]
    fn bare_setup_runs_full_install() {
        let args = setup_args(&["setup"]);
        assert!(args.command.is_none());
        assert!(!args.dry_run);
    }

    #[test]
    fn setup_install_and_dry_run_are_supported() {
        let args = setup_args(&["setup", "install"]);
        assert!(matches!(
            args.command,
            Some(SetupCommand::Install { dry_run: false })
        ));
        let args = setup_args(&["setup", "install", "--dry-run"]);
        assert!(matches!(
            args.command,
            Some(SetupCommand::Install { dry_run: true })
        ));
        let args = setup_args(&["setup", "--dry-run"]);
        assert!(args.command.is_none());
        assert!(args.dry_run);
    }

    #[test]
    fn existing_setup_subcommands_still_parse() {
        assert!(matches!(
            setup_args(&["setup", "plan"]).command,
            Some(SetupCommand::Plan)
        ));
        assert!(matches!(
            setup_args(&["setup", "sd-cli"]).command,
            Some(SetupCommand::SdCli {
                backend: SdCliBackend::Vulkan,
                force: false
            })
        ));
        assert!(matches!(
            setup_args(&["setup", "status"]).command,
            Some(SetupCommand::Status)
        ));
        assert!(matches!(
            setup_args(&["setup", "reset"]).command,
            Some(SetupCommand::Reset)
        ));
        assert!(matches!(
            setup_args(&["setup", "llama-server"]).command,
            Some(SetupCommand::LlamaServer {
                backend: None,
                force: false
            })
        ));
        assert!(matches!(
            setup_args(&["setup", "llama-server", "--backend", "cuda12", "--force"]).command,
            Some(SetupCommand::LlamaServer {
                backend: Some(SdCliBackend::Cuda12),
                force: true
            })
        ));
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
    meais_core::cleanup::spawn_orphan_sweep();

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
    if let Some(data_dir) = cli.data_dir {
        std::env::set_var("MEAIS_DATA_DIR", data_dir);
    }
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
        Command::Voices(args) => commands::voices::run(args, &paths, cli.json).await,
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

    #[test]
    fn voices_subcommands_parse_defaults_flags_and_json() {
        for arguments in [
            vec![
                "meais",
                "voices",
                "prepare",
                "--input",
                "/tmp/raw.flac",
                "--output",
                "/tmp/dataset",
            ],
            vec![
                "meais",
                "--json",
                "voices",
                "prepare",
                "--input",
                "/tmp/raw-dir",
                "--output",
                "/tmp/dataset",
                "--language",
                "en",
                "--min-sec",
                "4.5",
                "--max-sec",
                "12",
                "--target-minutes",
                "12.5",
                "--asr-model",
                "custom-asr",
                "--force",
            ],
            vec![
                "meais",
                "voices",
                "train",
                "--id",
                "alice-voice",
                "--name",
                "Alice Voice",
                "--dataset",
                "/tmp/dataset",
            ],
            vec![
                "meais",
                "voices",
                "train",
                "--id",
                "alice-voice",
                "--name",
                "Alice Voice",
                "--notes",
                "Clean studio takes",
                "--dataset",
                "/tmp/raw.flac",
                "--base-model",
                "mirror-qwen3-tts-12hz-1.7b-base",
                "--steps",
                "250",
                "--language",
                "en",
                "--auto-prepare",
                "--asr-model",
                "custom-asr",
                "--json",
            ],
            vec!["meais", "voices", "list"],
            vec!["meais", "voices", "list", "--json"],
        ] {
            let cli = Cli::try_parse_from(arguments).expect("voices command should parse");
            assert_eq!(cli.command.name(), "voices");
        }
        assert!(
            Cli::try_parse_from(["meais", "voices", "prepare", "--input", "/tmp/a.flac"]).is_err()
        );
        assert!(Cli::try_parse_from([
            "meais", "voices", "train", "--id", "alice", "--name", "Alice"
        ])
        .is_err());
    }

    #[test]
    fn books_narrate_and_audiobook_narrate_parse() {
        for arguments in [
            vec![
                "meais",
                "books",
                "narrate",
                "--input",
                "/tmp/book.txt",
                "--voice",
                "alice-voice",
            ],
            vec![
                "meais",
                "books",
                "narrate",
                "--project",
                "/tmp/project.json",
                "--voice",
                "/tmp/ref.flac",
                "--reference-text",
                "Reference transcript",
                "--tts-model",
                "custom-tts",
                "--output-dir",
                "/tmp/narrated",
                "--export-m4b",
                "/tmp/book.m4b",
                "--export-opus",
                "/tmp/book.opus",
                "--language",
                "en",
                "--russian-stress",
                "--keep-intermediates",
                "--json",
            ],
            vec![
                "meais",
                "books",
                "audiobook",
                "/tmp/book.epub",
                "--execute",
                "--narrate",
                "--voice",
                "alice-voice",
            ],
            vec![
                "meais",
                "books",
                "audiobook",
                "--project",
                "/tmp/project.json",
                "--output",
                "/tmp/book.opus",
                "--format",
                "opus",
                "--execute",
                "--narrate",
                "--voice",
                "/tmp/ref.flac",
                "--reference-text",
                "Ref text",
                "--tts-model",
                "custom-tts",
                "--language",
                "en",
                "--russian-stress",
                "--keep-intermediates",
            ],
        ] {
            let cli = Cli::try_parse_from(arguments).expect("books narration command should parse");
            assert_eq!(cli.command.name(), "books");
        }
        assert!(
            Cli::try_parse_from(["meais", "books", "narrate", "--input", "/tmp/book.txt"]).is_err()
        );
    }

    #[test]
    fn dubbing_run_parses_defaults_and_all_flags() {
        let cli = Cli::try_parse_from([
            "meais",
            "dubbing",
            "run",
            "--input",
            "/tmp/movie.mkv",
            "--output",
            "/tmp/dubbed.mkv",
        ])
        .expect("minimal dubbing run should parse");
        assert_eq!(cli.command.name(), "dubbing");

        let full_arguments = [
            "meais",
            "--json",
            "dubbing",
            "run",
            "--input",
            "/tmp/movie.mp4",
            "--output",
            "/tmp/dubbed.mkv",
            "--source-lang",
            "de",
            "--target-lang",
            "ru",
            "--voice",
            "actor-voice-lora",
            "--reference-audio",
            "/tmp/ref.flac",
            "--reference-text",
            "Guten Tag",
            "--asr-model",
            "custom-asr",
            "--diarization-model",
            "custom-diar",
            "--translation-model",
            "mirror-opus-mt-de-ru",
            "--tts-model",
            "custom-tts",
            "--work-dir",
            "/tmp/dub-work",
            "--keep-intermediates",
        ];
        Cli::try_parse_from(full_arguments).expect("full dubbing run should parse");
        assert!(Cli::try_parse_from(["meais", "dubbing", "run", "--input", "/tmp/a.mkv"]).is_err());
        assert!(
            Cli::try_parse_from(["meais", "dubbing", "run", "--output", "/tmp/b.mkv"]).is_err()
        );
    }
}
