use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::{DateTime, Utc};
use meais_chat_engine::{CrossTabCommand, CrossTabDispatch, CrossTabDispatcher, CrossTabTarget};
use meais_core::provenance::{MediaKind, ProvenanceRecord};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, Mutex};
use uuid::Uuid;

use crate::metadata::ImageMetadata;
use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewerHandoffTarget {
    Chat,
    CanvasImages,
    Dubbing,
}

impl ViewerHandoffTarget {
    pub fn cross_tab_target(self) -> Option<CrossTabTarget> {
        match self {
            Self::Chat => None,
            Self::CanvasImages => Some(CrossTabTarget::Images),
            Self::Dubbing => Some(CrossTabTarget::Dubbing),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CropRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl CropRect {
    pub fn validate(&self) -> Result<()> {
        let values = [self.x, self.y, self.width, self.height];
        if values.iter().any(|value| !value.is_finite())
            || self.x < 0.0
            || self.y < 0.0
            || self.width <= 0.0
            || self.height <= 0.0
            || self.x > 1.0
            || self.y > 1.0
            || self.x + self.width > 1.0
            || self.y + self.height > 1.0
        {
            return Err(ViewerError::invalid_input(
                "handoff crop",
                "crop coordinates must be finite, normalized, and within the image",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewerHandoff {
    pub asset_path: PathBuf,
    pub crop: Option<CropRect>,
    pub metadata: Option<ImageMetadata>,
    pub provenance: Option<ProvenanceRecord>,
    pub message: Option<String>,
}

impl ViewerHandoff {
    pub fn new(asset_path: impl Into<PathBuf>) -> Self {
        Self {
            asset_path: asset_path.into(),
            crop: None,
            metadata: None,
            provenance: None,
            message: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.asset_path.as_os_str().is_empty() {
            return Err(ViewerError::invalid_input(
                "handoff asset",
                "an asset path is required",
            ));
        }
        if let Some(crop) = self.crop {
            crop.validate()?;
        }
        if let Some(metadata) = &self.metadata {
            if metadata.path != self.asset_path {
                return Err(ViewerError::invalid_input(
                    "handoff metadata",
                    "metadata must belong to the handoff asset",
                ));
            }
        }
        if let Some(provenance) = &self.provenance {
            if provenance.media_kind != MediaKind::Image {
                return Err(ViewerError::invalid_input(
                    "handoff provenance",
                    "an image provenance record is required",
                ));
            }
        }
        Ok(())
    }

    pub fn provenance_id(&self) -> Option<String> {
        self.provenance.as_ref().map(|record| record.id.to_string())
    }

    pub fn canvas_command(&self) -> Result<CrossTabCommand> {
        self.validate()?;
        Ok(CrossTabCommand::SendToCanvasPrompt {
            prompt: self.message.clone().unwrap_or_default(),
            reference_asset: Some(self.asset_path.clone()),
        })
    }

    pub fn dispatch_to_canvas(&self, dispatcher: &CrossTabDispatcher) -> Result<CrossTabDispatch> {
        let provenance_id = self.provenance_id();
        Ok(dispatcher.dispatch_with_provenance(self.canvas_command()?, provenance_id)?)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewerHandoffEnvelope {
    pub id: Uuid,
    pub target: ViewerHandoffTarget,
    pub handoff: ViewerHandoff,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub struct ViewerHandoffDispatcher {
    sender: mpsc::UnboundedSender<ViewerHandoffEnvelope>,
    receiver: Arc<Mutex<mpsc::UnboundedReceiver<ViewerHandoffEnvelope>>>,
}

impl ViewerHandoffDispatcher {
    pub fn new() -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self {
            sender,
            receiver: Arc::new(Mutex::new(receiver)),
        }
    }

    pub fn dispatch(
        &self,
        target: ViewerHandoffTarget,
        handoff: ViewerHandoff,
    ) -> Result<ViewerHandoffEnvelope> {
        handoff.validate()?;
        let envelope = ViewerHandoffEnvelope {
            id: Uuid::new_v4(),
            target,
            handoff,
            created_at: Utc::now(),
        };
        self.sender
            .send(envelope.clone())
            .map_err(|_| ViewerError::Handoff("the viewer handoff receiver is closed".into()))?;
        Ok(envelope)
    }

    pub fn send_to_chat(&self, handoff: ViewerHandoff) -> Result<ViewerHandoffEnvelope> {
        self.dispatch(ViewerHandoffTarget::Chat, handoff)
    }

    pub fn send_to_canvas(&self, handoff: ViewerHandoff) -> Result<ViewerHandoffEnvelope> {
        self.dispatch(ViewerHandoffTarget::CanvasImages, handoff)
    }

    pub fn send_to_dubbing(&self, handoff: ViewerHandoff) -> Result<ViewerHandoffEnvelope> {
        self.dispatch(ViewerHandoffTarget::Dubbing, handoff)
    }

    pub async fn next(&self) -> Option<ViewerHandoffEnvelope> {
        self.receiver.lock().await.recv().await
    }

    pub fn try_next(&self) -> Option<ViewerHandoffEnvelope> {
        self.receiver.try_lock().ok()?.try_recv().ok()
    }
}

impl Default for ViewerHandoffDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewerOpenSource {
    BookCraft,
    ForgeCraftImages,
    MovieDubber,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewerOpenRequest {
    pub id: Uuid,
    pub source: ViewerOpenSource,
    pub asset_path: PathBuf,
    pub provenance_id: Option<String>,
    pub created_at: DateTime<Utc>,
}

impl ViewerOpenRequest {
    pub fn new(source: ViewerOpenSource, asset_path: impl Into<PathBuf>) -> Result<Self> {
        let asset_path = asset_path.into();
        validate_asset_path(&asset_path)?;
        Ok(Self {
            id: Uuid::new_v4(),
            source,
            asset_path,
            provenance_id: None,
            created_at: Utc::now(),
        })
    }

    pub fn with_provenance_id(mut self, provenance_id: impl Into<String>) -> Self {
        self.provenance_id = Some(provenance_id.into());
        self
    }

    pub fn cross_tab_command(&self) -> CrossTabCommand {
        CrossTabCommand::OpenInViewer {
            asset_path: self.asset_path.clone(),
        }
    }

    pub fn dispatch(&self, dispatcher: &CrossTabDispatcher) -> Result<CrossTabDispatch> {
        Ok(dispatcher
            .dispatch_with_provenance(self.cross_tab_command(), self.provenance_id.clone())?)
    }

    pub fn from_dispatch(source: ViewerOpenSource, dispatch: CrossTabDispatch) -> Result<Self> {
        if dispatch.target != CrossTabTarget::Viewer {
            return Err(ViewerError::Handoff(
                "the dispatch is not addressed to ViewCraft".into(),
            ));
        }
        let CrossTabCommand::OpenInViewer { asset_path } = dispatch.command else {
            return Err(ViewerError::Handoff(
                "the dispatch does not contain an image open command".into(),
            ));
        };
        validate_asset_path(&asset_path)?;
        Ok(Self {
            id: Uuid::parse_str(&dispatch.id).unwrap_or_else(|_| Uuid::new_v4()),
            source,
            asset_path,
            provenance_id: dispatch.provenance_id,
            created_at: dispatch.created_at,
        })
    }
}

pub fn open_result_image(
    source: ViewerOpenSource,
    asset_path: impl AsRef<Path>,
) -> Result<ViewerOpenRequest> {
    ViewerOpenRequest::new(source, asset_path.as_ref().to_path_buf())
}

fn validate_asset_path(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        Err(ViewerError::invalid_input(
            "viewer open request",
            "an asset path is required",
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use meais_chat_engine::{CrossTabDispatcher, CrossTabTarget};

    use super::{
        open_result_image, CropRect, ViewerHandoff, ViewerHandoffDispatcher, ViewerHandoffTarget,
        ViewerOpenRequest, ViewerOpenSource,
    };

    #[test]
    fn handoff_dispatch_preserves_crop_and_provenance_ready_asset() {
        let dispatcher = ViewerHandoffDispatcher::new();
        let mut handoff = ViewerHandoff::new("result.png");
        handoff.crop = Some(CropRect {
            x: 0.1,
            y: 0.1,
            width: 0.8,
            height: 0.8,
        });
        handoff.message = Some("Use this crop as a reference".into());
        let envelope = dispatcher
            .dispatch(ViewerHandoffTarget::Chat, handoff.clone())
            .expect("handoff");
        assert_eq!(envelope.target, ViewerHandoffTarget::Chat);
        assert_eq!(
            dispatcher.try_next().expect("queued handoff").handoff,
            handoff
        );
    }

    #[test]
    fn invalid_crops_are_rejected_before_dispatch() {
        let dispatcher = ViewerHandoffDispatcher::new();
        let mut handoff = ViewerHandoff::new("result.png");
        handoff.crop = Some(CropRect {
            x: 0.8,
            y: 0.0,
            width: 0.4,
            height: 1.0,
        });
        assert!(dispatcher.send_to_dubbing(handoff).is_err());
        assert!(dispatcher.try_next().is_none());
    }

    #[test]
    fn canvas_uses_the_existing_cross_tab_contract() {
        let dispatcher = CrossTabDispatcher::new();
        let mut handoff = ViewerHandoff::new("reference.webp");
        handoff.message = Some("Extend the background".into());
        handoff
            .dispatch_to_canvas(&dispatcher)
            .expect("Canvas dispatch");
        let dispatch = dispatcher.try_next().expect("dispatch");
        assert_eq!(dispatch.target, CrossTabTarget::Images);
        assert!(matches!(
            dispatch.command,
            meais_chat_engine::CrossTabCommand::SendToCanvasPrompt { .. }
        ));
    }

    #[test]
    fn results_from_other_tabs_round_trip_open_in_viewer() {
        let dispatcher = CrossTabDispatcher::new();
        let request = open_result_image(ViewerOpenSource::ForgeCraftImages, "canvas.png")
            .expect("open request")
            .with_provenance_id("record-id");
        request.dispatch(&dispatcher).expect("dispatch");
        let received = dispatcher.try_next().expect("dispatch");
        let open = ViewerOpenRequest::from_dispatch(ViewerOpenSource::ForgeCraftImages, received)
            .expect("open command");
        assert_eq!(open.asset_path, std::path::PathBuf::from("canvas.png"));
        assert_eq!(open.provenance_id.as_deref(), Some("record-id"));
    }
}
