use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_chat_engine::{
    ChatEngineError, ChatRequestMessage, ChatStore, ContextBudgeter, LlamaSidecar, SamplingParams,
    SamplingPreset, SidecarConfig, StoredMessage, DEFAULT_MODEL_ID,
};
use meais_core::MeaisPaths;
use serde_json::json;

use crate::output::emit;

#[derive(Debug, Args)]
pub struct ChatArgs {
    #[command(subcommand)]
    command: ChatCommand,
}

#[derive(Debug, Subcommand)]
enum ChatCommand {
    List,
    Send {
        session_id: String,
        text: String,
        #[arg(long, default_value = "balanced")]
        preset: String,
        #[arg(long, help = "Persist the user message before building the request")]
        store: bool,
    },
    Branch {
        session_id: String,
        #[arg(long, help = "Switch the active path to this leaf message")]
        leaf_id: Option<String>,
    },
    Status,
}

pub async fn run(args: ChatArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let store = ChatStore::new(paths);
    match args.command {
        ChatCommand::List => {
            let sessions = store.list_sessions().context("listing chat sessions")?;
            let human = if sessions.is_empty() {
                "No chat sessions".to_owned()
            } else {
                sessions
                    .iter()
                    .map(|session| {
                        format!(
                            "{}\t{}\t{}\t{}",
                            session.id, session.title, session.model_id, session.updated_at
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            emit(json_output, "chat list", sessions, human)
        }
        ChatCommand::Send {
            session_id,
            text,
            preset,
            store: persist,
        } => send(&store, &session_id, &text, &preset, persist, json_output),
        ChatCommand::Branch {
            session_id,
            leaf_id,
        } => {
            if let Some(leaf_id) = &leaf_id {
                store
                    .switch_branch(&session_id, leaf_id)
                    .context("switching chat branch")?;
            }
            let session = store
                .load_session(&session_id)
                .context("loading chat session")?;
            let active_path = session.active_path().context("reading active branch")?;
            let branches = session
                .messages
                .iter()
                .map(|message| {
                    json!({
                        "id": message.id,
                        "parent_id": message.parent_id,
                        "role": message.role,
                        "preview": message.content.chars().take(120).collect::<String>(),
                        "created_at": message.created_at,
                    })
                })
                .collect::<Vec<_>>();
            let value = json!({
                "session": session.metadata,
                "active_path": active_path.into_iter().map(|message| &message.id).collect::<Vec<_>>(),
                "messages": branches,
                "switched": leaf_id.is_some(),
            });
            let human = format!(
                "Session: {}\nActive leaf: {}\nMessages: {}\nActive path: {} messages",
                session.metadata.title,
                session.metadata.active_leaf_id.as_deref().unwrap_or("none"),
                session.messages.len(),
                value["active_path"].as_array().map_or(0, Vec::len)
            );
            emit(json_output, "chat branch", value, human)
        }
        ChatCommand::Status => {
            let config = SidecarConfig::default();
            let sidecar = LlamaSidecar::new(paths.clone(), config.clone());
            let value = json!({
                "default_model_id": DEFAULT_MODEL_ID,
                "endpoint": format!("{}/v1/chat/completions", sidecar.base_url()),
                "status": format!("{:?}", sidecar.status()).to_ascii_lowercase(),
                "config": config,
                "model_store": paths.models(),
            });
            let human = format!(
                "Default model: {DEFAULT_MODEL_ID}\nEndpoint: {}\nStatus: {:?}\nContext: {} tokens\nGPU layers: {}",
                sidecar.base_url(),
                sidecar.status(),
                config.ctx_size,
                config.gpu_layers
            );
            emit(json_output, "chat status", value, human)
        }
    }
}

fn send(
    store: &ChatStore,
    session_id: &str,
    text: &str,
    preset: &str,
    persist: bool,
    json_output: bool,
) -> Result<()> {
    if text.trim().is_empty() {
        anyhow::bail!("chat text must not be empty");
    }
    let preset = parse_preset(preset)?;
    let mut session = match store.load_session(session_id) {
        Ok(session) => session,
        Err(ChatEngineError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            store
                .create_session_with_id(session_id, "New chat", DEFAULT_MODEL_ID, None)
                .and_then(|_| store.load_session(session_id))
                .context("creating chat session")?
        }
        Err(error) => return Err(error).context("loading chat session"),
    };
    let message = StoredMessage::new(
        meais_chat_engine::ChatRole::User,
        text.trim(),
        session.metadata.active_leaf_id.clone(),
    );
    if persist {
        store
            .append_message(session_id, message.clone())
            .context("storing chat message")?;
        session = store
            .load_session(session_id)
            .context("reloading chat session")?;
    }
    let mut messages = session
        .active_path()
        .context("reading active chat path")?
        .into_iter()
        .map(|message| ChatRequestMessage::new(message.role, message.content.clone()))
        .collect::<Vec<_>>();
    if !persist {
        messages.push(ChatRequestMessage::new(
            message.role,
            message.content.clone(),
        ));
    }
    let sampling = SamplingParams::for_preset(preset);
    let config = SidecarConfig::default();
    let prompt = ContextBudgeter::new(config.ctx_size)
        .prepare(
            session.metadata.system_prompt.as_deref(),
            &messages,
            sampling.max_tokens,
        )
        .context("budgeting chat request")?;
    let value = json!({
        "session_id": session_id,
        "message": message,
        "stored": persist,
        "model_id": session.metadata.model_id,
        "endpoint": format!("http://{}:{}/v1/chat/completions", config.host, config.port),
        "sampling": sampling,
        "request": {
            "model": session.metadata.model_id,
            "messages": prompt.messages,
            "stream": false,
        },
        "budget": {
            "context_size": config.ctx_size,
            "estimated_prompt_tokens": prompt.estimated_prompt_tokens,
            "estimated_total_tokens": prompt.estimated_total_tokens,
            "max_tokens": prompt.max_tokens,
            "truncated_messages": prompt.truncated_messages,
        }
    });
    let human = format!(
        "Session: {session_id}\nModel: {}\nEndpoint: http://{}:{}/v1/chat/completions\nMessages: {}\nEstimated tokens: {} + {} completion\nStored user message: {}",
        session.metadata.model_id,
        config.host,
        config.port,
        prompt.messages.len(),
        prompt.estimated_prompt_tokens,
        prompt.max_tokens,
        persist
    );
    emit(json_output, "chat send", value, human)
}

fn parse_preset(value: &str) -> Result<SamplingPreset> {
    match value.trim().to_ascii_lowercase().as_str() {
        "balanced" => Ok(SamplingPreset::Balanced),
        "creative" => Ok(SamplingPreset::Creative),
        "precise" => Ok(SamplingPreset::Precise),
        "translation" => Ok(SamplingPreset::Translation),
        "drafting" => Ok(SamplingPreset::Drafting),
        "custom" => Ok(SamplingPreset::Custom),
        _ => anyhow::bail!("unknown sampling preset `{value}`"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn chat_send_creates_missing_session_with_requested_id() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "meais-chat-send-test-{}-{unique}",
            std::process::id()
        ));
        let store = ChatStore::new(&MeaisPaths::from_home(&root));
        let session_id = "e2e-session";

        send(&store, session_id, "Hello", "balanced", true, true).unwrap();

        let session = store.load_session(session_id).unwrap();
        assert_eq!(session.metadata.id, session_id);
        assert_eq!(session.metadata.model_id, DEFAULT_MODEL_ID);
        assert_eq!(session.active_path().unwrap()[0].content, "Hello");
        send(&store, session_id, "Again", "balanced", true, true).unwrap();
        assert_eq!(store.load_session(session_id).unwrap().messages.len(), 2);
        std::fs::remove_dir_all(root).unwrap();
    }
}
