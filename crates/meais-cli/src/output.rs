use std::fmt::Display;

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::json;

pub fn emit<T: Serialize>(
    json_output: bool,
    command: &str,
    value: T,
    human: impl Display,
) -> Result<()> {
    if json_output {
        let envelope = json!({
            "command": command,
            "data": value,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&envelope).context("serializing command output")?
        );
    } else {
        println!("{human}");
    }
    Ok(())
}

pub fn emit_error(json_output: bool, command: &str, error: &anyhow::Error) {
    if json_output {
        let envelope = json!({
            "command": command,
            "error": format!("{error:#}"),
        });
        match serde_json::to_string(&envelope) {
            Ok(output) => eprintln!("{output}"),
            Err(_) => eprintln!("{{\"error\":\"output serialization failed\"}}"),
        }
    } else {
        eprintln!("error: {error:#}");
    }
}
