use std::{path::PathBuf, sync::Arc};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, Mutex};
use uuid::Uuid;

use crate::error::{ChatEngineError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossTabTarget {
    Books,
    Images,
    Dubbing,
    Viewer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossTabCommand {
    SendToPlotweaverOutline {
        text: String,
    },
    SendToAudiobookText {
        text: String,
    },
    SendToCanvasPrompt {
        prompt: String,
        reference_asset: Option<PathBuf>,
    },
    SendToForgeCaption {
        caption: String,
        asset_path: PathBuf,
    },
    SendToDubbingTranslate {
        text: String,
        source_language: Option<String>,
        target_language: String,
    },
    OpenInViewer {
        asset_path: PathBuf,
    },
}

impl CrossTabCommand {
    pub fn target(&self) -> CrossTabTarget {
        match self {
            Self::SendToPlotweaverOutline { .. } | Self::SendToAudiobookText { .. } => {
                CrossTabTarget::Books
            }
            Self::SendToCanvasPrompt { .. } | Self::SendToForgeCaption { .. } => {
                CrossTabTarget::Images
            }
            Self::SendToDubbingTranslate { .. } => CrossTabTarget::Dubbing,
            Self::OpenInViewer { .. } => CrossTabTarget::Viewer,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossTabDispatch {
    pub id: String,
    pub target: CrossTabTarget,
    pub command: CrossTabCommand,
    pub provenance_id: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub struct CrossTabDispatcher {
    sender: mpsc::UnboundedSender<CrossTabDispatch>,
    receiver: Arc<Mutex<mpsc::UnboundedReceiver<CrossTabDispatch>>>,
}

impl CrossTabDispatcher {
    pub fn new() -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self {
            sender,
            receiver: Arc::new(Mutex::new(receiver)),
        }
    }

    pub fn dispatch(&self, command: CrossTabCommand) -> Result<CrossTabDispatch> {
        self.dispatch_with_provenance(command, None)
    }

    pub fn dispatch_with_provenance(
        &self,
        command: CrossTabCommand,
        provenance_id: Option<String>,
    ) -> Result<CrossTabDispatch> {
        let dispatch = CrossTabDispatch {
            id: Uuid::new_v4().to_string(),
            target: command.target(),
            command,
            provenance_id,
            created_at: Utc::now(),
        };
        self.sender.send(dispatch.clone()).map_err(|_| {
            ChatEngineError::Dispatch("the cross-tab receiver is closed".into())
        })?;
        Ok(dispatch)
    }

    pub async fn next(&self) -> Option<CrossTabDispatch> {
        self.receiver.lock().await.recv().await
    }

    pub fn try_next(&self) -> Option<CrossTabDispatch> {
        self.receiver
            .try_lock()
            .ok()?
            .try_recv()
            .ok()
    }
}

impl Default for CrossTabDispatcher {
    fn default() -> Self {
        Self::new()
    }
}
