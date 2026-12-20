use anyhow::Result;
use clap::{Args, Subcommand};
use meais_core::session::SessionStore;
use meais_core::MeaisPaths;
use serde_json::json;

use crate::commands::gui;
use crate::output::emit;

#[derive(Debug, Args)]
pub struct SessionArgs {
    #[command(subcommand)]
    command: SessionCommand,
}

#[derive(Debug, Subcommand)]
enum SessionCommand {
    Status,
    Restore,
    Discard,
}

pub async fn run(args: SessionArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let store = SessionStore::new(paths);
    match args.command {
        SessionCommand::Status => {
            let status = store.status();
            let human = format!(
                "Autosave: {}\nSaved at: {}\nRunning marker: {}\nRecovered from backup: {}\nError: {}",
                if status.available { "available" } else { "unavailable" },
                status
                    .saved_at
                    .map(|time| time.to_rfc3339())
                    .unwrap_or_else(|| "none".into()),
                if status.marker_present { "present" } else { "absent" },
                status.recovered_from_backup,
                status.error.as_deref().unwrap_or("none"),
            );
            emit(json_output, "session status", status, human)
        }
        SessionCommand::Restore => {
            let args = json!({"name": "restore-session", "args": []});
            if let Some(data) = gui::request_if_running(paths, "action", args)? {
                return emit(
                    json_output,
                    "session restore",
                    data,
                    "Session restored in MEAIS Chat",
                );
            }
            let recovered = store.load()?;
            let saved_at = recovered.value.saved_at;
            let from_backup = recovered.recovered_from_backup;
            let human = format!(
                "Saved session from {} is valid and will be restored when MEAIS Chat starts{}",
                saved_at.to_rfc3339(),
                if from_backup {
                    " (using the backup)"
                } else {
                    ""
                }
            );
            emit(
                json_output,
                "session restore",
                json!({
                    "validated": true,
                    "saved_at": saved_at,
                    "recovered_from_backup": from_backup,
                    "session": recovered.value,
                }),
                human,
            )
        }
        SessionCommand::Discard => {
            let args = json!({"name": "discard-restore", "args": []});
            let data = match gui::request_if_running(paths, "action", args)? {
                Some(data) => data,
                None => {
                    store.discard()?;
                    json!({"discarded": true, "path": store.path()})
                }
            };
            emit(
                json_output,
                "session discard",
                data,
                "Saved session discarded",
            )
        }
    }
}
