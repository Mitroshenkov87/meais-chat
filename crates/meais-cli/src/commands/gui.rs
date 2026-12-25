use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use meais_core::gui_control;
use meais_core::MeaisPaths;
use serde_json::{json, Value};

use crate::output::emit;

const NOT_RUNNING: &str = "GUI is not running; start it with: meais gui open <screen>";

#[derive(Debug, Args)]
pub struct GuiArgs {
    #[command(subcommand)]
    command: GuiCommand,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Screen {
    Chat,
    Books,
    Canvas,
    LoraStudio,
    DubStudio,
    Viewer,
    Models,
    Jobs,
    Settings,
    SetupWizard,
}

impl Screen {
    fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Books => "books",
            Self::Canvas => "canvas",
            Self::LoraStudio => "lora-studio",
            Self::DubStudio => "dub-studio",
            Self::Viewer => "viewer",
            Self::Models => "models",
            Self::Jobs => "jobs",
            Self::Settings => "settings",
            Self::SetupWizard => "setup-wizard",
        }
    }
}

#[derive(Debug, Subcommand)]
enum GuiCommand {
    Open {
        screen: Screen,
        #[arg(long)]
        path: Option<PathBuf>,
    },
    Launch,
    Status,
    Actions,
    Action {
        name: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    Screenshot {
        path: PathBuf,
    },
    Notify {
        text: String,
        #[arg(long)]
        error: bool,
    },
    Set {
        setting: String,
        value: String,
    },
    Quit,
}

pub async fn run(args: GuiArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        GuiCommand::Open { screen, path } => {
            let data = request_or_launch(
                paths,
                "open",
                json!({"screen": screen.as_str(), "path": path}),
            )?;
            emit(
                json_output,
                "gui open",
                data.clone(),
                format!("Opened {} in MEAIS Chat", screen.as_str()),
            )
        }
        GuiCommand::Launch => {
            let (data, launched) = match raw_request(paths, "status", Value::Null) {
                Ok(data) => (data, false),
                Err(error) if is_not_running(&error) => (launch(paths)?, true),
                Err(error) => return Err(error),
            };
            emit(
                json_output,
                "gui launch",
                json!({"launched": launched, "status": data}),
                if launched {
                    "Started MEAIS Chat"
                } else {
                    "MEAIS Chat is already running"
                },
            )
        }
        GuiCommand::Status => {
            let data = request(paths, "status", Value::Null)?;
            emit(json_output, "gui status", data.clone(), status_text(&data))
        }
        GuiCommand::Actions => {
            let data = request(paths, "actions", Value::Null)?;
            let human = data["actions"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|action| {
                    format!(
                        "{}\n    {}",
                        action["usage"].as_str().unwrap_or_default(),
                        action["description"].as_str().unwrap_or_default()
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            emit(json_output, "gui actions", data, human)
        }
        GuiCommand::Action { name, args } => {
            let data = request(paths, "action", json!({"name": name, "args": args}))?;
            emit(json_output, "gui action", data, "GUI action completed")
        }
        GuiCommand::Screenshot { path } => {
            let data = request(paths, "screenshot", json!({"path": path}))?;
            let saved = data["path"].as_str().unwrap_or_default().to_owned();
            emit(
                json_output,
                "gui screenshot",
                data,
                format!("Screenshot saved to {saved}"),
            )
        }
        GuiCommand::Notify { text, error } => {
            let data = request(paths, "notify", json!({"text": text, "error": error}))?;
            emit(json_output, "gui notify", data, "Notification shown")
        }
        GuiCommand::Set { setting, value } => {
            let data = request(paths, "set", json!({"setting": setting, "value": value}))?;
            emit(json_output, "gui set", data, "GUI setting updated")
        }
        GuiCommand::Quit => {
            let data = request(paths, "quit", Value::Null)?;
            emit(json_output, "gui quit", data, "MEAIS Chat is closing")
        }
    }
}

pub fn request_if_running(paths: &MeaisPaths, command: &str, args: Value) -> Result<Option<Value>> {
    match raw_request(paths, command, args) {
        Ok(data) => Ok(Some(data)),
        Err(error) if is_not_running(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

pub fn request(paths: &MeaisPaths, command: &str, args: Value) -> Result<Value> {
    raw_request(paths, command, args).map_err(|error| {
        if error
            .downcast_ref::<io::Error>()
            .is_some_and(is_not_running_io)
        {
            anyhow!(NOT_RUNNING)
        } else {
            error
        }
    })
}

fn raw_request(paths: &MeaisPaths, command: &str, args: Value) -> Result<Value> {
    gui_control::send(paths, command, args)
        .map_err(anyhow::Error::from)?
        .into_result()
        .map_err(anyhow::Error::msg)
}

pub fn request_or_launch(paths: &MeaisPaths, command: &str, args: Value) -> Result<Value> {
    match raw_request(paths, command, args.clone()) {
        Ok(data) => Ok(data),
        Err(error) if is_not_running(&error) => {
            launch(paths)?;
            request(paths, command, args)
        }
        Err(error) => Err(error),
    }
}

fn is_not_running(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<io::Error>()
        .is_some_and(is_not_running_io)
}

fn is_not_running_io(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound
            | io::ErrorKind::ConnectionRefused
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::NotConnected
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::AddrNotAvailable
    )
}

fn launch(paths: &MeaisPaths) -> Result<Value> {
    let executable = app_executable();
    let mut child = Command::new(&executable)
        .env("MEAIS_HOME", paths.home())
        .env("MEAIS_MODELS_DIR", paths.models())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("starting GUI executable {}", executable.display()))?;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match raw_request(paths, "status", Value::Null) {
            Ok(data) => return Ok(data),
            Err(error) if is_not_running(&error) => {}
            Err(_) => {}
        }
        if let Some(status) = child.try_wait().context("checking GUI startup")? {
            anyhow::bail!("GUI exited during startup with {status}");
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("GUI control channel did not become ready within 20 seconds");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn app_executable() -> PathBuf {
    let binary = if cfg!(windows) {
        "meais-app.exe"
    } else {
        "meais-app"
    };
    if let Ok(current) = std::env::current_exe() {
        if let Some(directory) = current.parent() {
            let adjacent = directory.join(binary);
            if adjacent.is_file() {
                return adjacent;
            }
        }
    }
    if let Some(path) = std::env::var_os("MEAIS_APP_BIN").filter(|path| !path.is_empty()) {
        return PathBuf::from(path);
    }
    Path::new(binary).to_path_buf()
}

fn status_text(data: &Value) -> String {
    let panels = &data["open_panels"];
    let tabs = &data["tabs"];
    format!(
        "Screen: {}\nStudio: {}\nLanguage: {}\nPanels: left {}, right {}, overlay {}\nReduce motion: {}\nToasts: {}\nJobs: {}\nViewer folder: {}\nLoRA Studio dataset: {}\nDub Studio input: {}\nBooks: chapters {}, selected {}, narration running {}\nVoice LoRA: {}, dataset {} (running {})\nModels: {} installed, {} active downloads",
        data["screen"].as_str().unwrap_or("unknown"),
        data["studio"].as_str().unwrap_or("unknown"),
        data["language"].as_str().unwrap_or("unknown"),
        data["open_panels"]["left"].as_bool().unwrap_or(false),
        panels["right"].as_bool().unwrap_or(false),
        panels["overlay"].as_str().unwrap_or("none"),
        data["reduce_motion"].as_bool().unwrap_or(false),
        data["toasts"].as_array().map_or(0, Vec::len),
        data["jobs"].as_array().map_or(0, Vec::len),
        data["selected_paths"]["viewer_folder"].as_str().unwrap_or("none"),
        data["selected_paths"]["lora_studio_dataset"].as_str().unwrap_or("none"),
        data["selected_paths"]["dub_studio_input"].as_str().unwrap_or("none"),
        tabs["books"]["chapters"].as_u64().unwrap_or(0),
        tabs["books"]["selected_chapter"].as_u64().unwrap_or(0),
        tabs["books"]["running"].as_bool().unwrap_or(false),
        tabs["voice-lora"]["voice_name"].as_str().unwrap_or("unnamed"),
        tabs["voice-lora"]["dataset_dir"].as_str().unwrap_or("none"),
        tabs["voice-lora"]["running"].as_bool().unwrap_or(false),
        tabs["models"]["installed_count"].as_u64().unwrap_or(0),
        tabs["models"]["active_downloads"].as_u64().unwrap_or(0),
    )
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::{Cli, Command};

    fn parse_gui_action(argv: &[&str]) -> (String, Vec<String>) {
        let cli = Cli::try_parse_from(argv).expect("gui action should parse");
        match cli.command {
            Command::Gui(GuiArgs {
                command: GuiCommand::Action { name, args },
            }) => (name, args),
            other => panic!("expected gui action, got {other:?}"),
        }
    }

    #[test]
    fn gui_actions_for_major_tabs_parse_names_and_arguments() {
        for (name, extra) in [
            ("start-voice-training", vec![]),
            ("start-narration", vec![]),
            ("export-audiobook", vec![]),
            ("start-dubbing", vec![]),
            ("refresh-models", vec![]),
            ("download-model", vec!["mirror-qwen3-asr-0.6b"]),
            ("wizard-download-model", vec!["mirror-qwen3-asr-0.6b"]),
            ("start-training", vec![]),
        ] {
            let mut argv = vec!["meais", "gui", "action", name];
            argv.extend(extra.iter().copied());
            let (parsed_name, parsed_args) = parse_gui_action(&argv);
            assert_eq!(parsed_name, name);
            assert_eq!(parsed_args, extra);
        }
    }

    #[test]
    fn gui_action_passes_hyphenated_and_missing_model_id_through_to_control_validation() {
        let (name, args) = parse_gui_action(&["meais", "gui", "action", "download-model"]);
        assert_eq!(name, "download-model");
        assert!(args.is_empty());

        let (name, args) = parse_gui_action(&[
            "meais",
            "gui",
            "action",
            "download-model",
            "--some-model-id",
        ]);
        assert_eq!(name, "download-model");
        assert_eq!(args, vec!["--some-model-id"]);
    }
}
