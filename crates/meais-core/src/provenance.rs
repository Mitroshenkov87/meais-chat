use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::mdl::LicenseInfo;
use crate::{MeaisError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Text,
    Audio,
    Image,
    Video,
    Document,
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceRecord {
    pub id: Uuid,
    pub created_at: DateTime<Utc>,
    pub app_version: String,
    pub tab: String,
    pub media_kind: MediaKind,
    pub model_id: String,
    pub model_sha256: String,
    pub prompt_hash: String,
    pub parameters: BTreeMap<String, Value>,
    pub source_hashes: BTreeMap<String, String>,
    pub license: LicenseInfo,
}

impl ProvenanceRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        app_version: impl Into<String>,
        tab: impl Into<String>,
        media_kind: MediaKind,
        model_id: impl Into<String>,
        model_sha256: impl Into<String>,
        prompt_hash: impl Into<String>,
        parameters: BTreeMap<String, Value>,
        source_hashes: BTreeMap<String, String>,
        license: LicenseInfo,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            created_at: Utc::now(),
            app_version: app_version.into(),
            tab: tab.into(),
            media_kind,
            model_id: model_id.into(),
            model_sha256: model_sha256.into(),
            prompt_hash: prompt_hash.into(),
            parameters,
            source_hashes,
            license,
        }
    }

    pub fn sidecar_path(media_path: impl AsRef<Path>) -> PathBuf {
        let media_path = media_path.as_ref();
        let mut sidecar = OsString::from(media_path.as_os_str());
        sidecar.push(".provenance.json");
        PathBuf::from(sidecar)
    }

    pub fn write_sidecar(&self, media_path: impl AsRef<Path>) -> Result<PathBuf> {
        let path = Self::sidecar_path(media_path);
        self.write_to(&path)?;
        Ok(path)
    }

    pub fn read_sidecar(media_path: impl AsRef<Path>) -> Result<Self> {
        Self::read_from(Self::sidecar_path(media_path))
    }

    pub fn write_to(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| MeaisError::io(format!("creating {}", parent.display()), error))?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(path, bytes)
            .map_err(|error| MeaisError::io(format!("writing {}", path.display()), error))
    }

    pub fn read_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
        serde_json::from_slice(&bytes).map_err(MeaisError::from)
    }
}
