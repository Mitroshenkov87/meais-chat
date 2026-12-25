use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

use base64::Engine;
use chrono::{DateTime, Utc};
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{MeaisError, Result};

pub const MODEL_SCHEMA: &str = "meais-model/1";
pub const APP_MODELS_SCHEMA: &str = "meais-app-models/1";
pub const SIGNED_INDEX_SCHEMA: &str = "meais-model-index/1";
pub const MODEL_DESCRIPTOR_FILE: &str = "meais-model.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub schema: String,
    pub id: String,
    pub name: String,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub kind: ModelKind,
    pub license: LicenseInfo,
    pub files: Vec<ModelFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

impl ModelDescriptor {
    pub fn validate(&self) -> Result<()> {
        if self.schema != MODEL_SCHEMA {
            return Err(MeaisError::InvalidDescriptor(format!(
                "unsupported schema `{}`",
                self.schema
            )));
        }
        validate_model_id(&self.id)?;
        if self.name.trim().is_empty() || self.version.trim().is_empty() {
            return Err(MeaisError::InvalidDescriptor(
                "name and version must not be empty".into(),
            ));
        }
        if self.files.is_empty() {
            return Err(MeaisError::InvalidDescriptor(
                "at least one model file is required".into(),
            ));
        }
        for file in &self.files {
            validate_relative_path(&file.path)?;
            if file.sha256.len() != 64 || !file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(MeaisError::InvalidDescriptor(format!(
                    "file `{}` has an invalid SHA-256 digest",
                    file.path
                )));
            }
        }
        Ok(())
    }

    pub fn required_files(&self) -> impl Iterator<Item = &ModelFile> {
        self.files.iter().filter(|file| file.required)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFile {
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(default = "default_true")]
    pub required: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Llm,
    Tts,
    Asr,
    Diffusion,
    Upscaler,
    Video,
    Embedding,
    Lora,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "LicenseInfoWire")]
pub struct LicenseInfo {
    pub spdx: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Deserialize)]
struct LicenseInfoObject {
    spdx: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    url: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum LicenseInfoWire {
    Spdx(String),
    Structured(LicenseInfoObject),
}

impl From<LicenseInfoWire> for LicenseInfo {
    fn from(license: LicenseInfoWire) -> Self {
        match license {
            LicenseInfoWire::Spdx(spdx) => Self {
                spdx,
                name: None,
                url: None,
            },
            LicenseInfoWire::Structured(license) => Self {
                spdx: license.spdx,
                name: license.name,
                url: license.url,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppModelsManifest {
    pub schema: String,
    pub app: String,
    pub serial: u64,
    pub generated_at: DateTime<Utc>,
    pub requirements: Vec<ModelRequirement>,
}

impl AppModelsManifest {
    pub fn validate(&self) -> Result<()> {
        if self.schema != APP_MODELS_SCHEMA {
            return Err(MeaisError::InvalidDescriptor(format!(
                "unsupported application model schema `{}`",
                self.schema
            )));
        }
        if self.app.trim().is_empty() {
            return Err(MeaisError::InvalidDescriptor(
                "application name must not be empty".into(),
            ));
        }
        for requirement in &self.requirements {
            validate_model_id(&requirement.model_id)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRequirement {
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub kind: ModelKind,
    pub required: bool,
    pub min_free_vram_mb: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor_url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedIndex {
    pub schema: String,
    pub serial: u64,
    pub generated_at: DateTime<Utc>,
    pub entries: Vec<ModelDescriptor>,
    pub public_key: String,
    pub signature: String,
}

#[derive(Serialize)]
struct SignedIndexPayload<'a> {
    schema: &'a str,
    serial: u64,
    generated_at: &'a DateTime<Utc>,
    entries: &'a [ModelDescriptor],
}

impl SignedIndex {
    pub fn signed_payload(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(&SignedIndexPayload {
            schema: &self.schema,
            serial: self.serial,
            generated_at: &self.generated_at,
            entries: &self.entries,
        })
        .map_err(MeaisError::from)
    }

    pub fn verify(&self) -> Result<()> {
        let key_bytes = decode_key_or_signature(&self.public_key)?;
        let key_bytes: [u8; 32] = key_bytes.try_into().map_err(|_| {
            MeaisError::Signature("the Ed25519 public key must contain 32 bytes".into())
        })?;
        let verifying_key = VerifyingKey::from_bytes(&key_bytes)
            .map_err(|error| MeaisError::Signature(error.to_string()))?;
        self.verify_with_key(&verifying_key)
    }

    pub fn verify_with_key(&self, verifying_key: &VerifyingKey) -> Result<()> {
        if self.schema != SIGNED_INDEX_SCHEMA {
            return Err(MeaisError::InvalidIndex(format!(
                "unsupported schema `{}`",
                self.schema
            )));
        }
        let mut model_ids = BTreeSet::new();
        for entry in &self.entries {
            entry.validate()?;
            if !model_ids.insert(&entry.id) {
                return Err(MeaisError::InvalidIndex(format!(
                    "duplicate model entry `{}`",
                    entry.id
                )));
            }
        }
        let signature_bytes = decode_key_or_signature(&self.signature)?;
        let signature = Signature::from_slice(&signature_bytes)
            .map_err(|error| MeaisError::Signature(error.to_string()))?;
        verifying_key
            .verify_strict(&self.signed_payload()?, &signature)
            .map_err(|error| MeaisError::Signature(error.to_string()))
    }

    pub fn entry(&self, model_id: &str) -> Option<&ModelDescriptor> {
        self.entries.iter().find(|entry| entry.id == model_id)
    }
}

pub fn verify_signed_index(index: &SignedIndex) -> Result<()> {
    index.verify()
}

pub fn validate_magnet_uri(uri: &str) -> Result<()> {
    let query = uri.strip_prefix("magnet:?").ok_or_else(|| {
        MeaisError::InvalidDescriptor("magnet URI must start with `magnet:?`".into())
    })?;
    let mut has_v1 = false;
    let mut has_v2 = false;
    for exact_topic in query.split('&').filter_map(|part| part.strip_prefix("xt=")) {
        if let Some(hash) = exact_topic.strip_prefix("urn:btih:") {
            let valid_hex = hash.len() == 40 && hash.bytes().all(|byte| byte.is_ascii_hexdigit());
            let valid_base32 = hash.len() == 32
                && hash.bytes().all(|byte| {
                    byte.is_ascii_uppercase()
                        || byte.is_ascii_lowercase()
                        || matches!(byte, b'2'..=b'7')
                });
            has_v1 |= valid_hex || valid_base32;
        } else if let Some(hash) = exact_topic.strip_prefix("urn:btmh:") {
            has_v2 |= hash.len() == 68
                && hash.starts_with("1220")
                && hash[4..].bytes().all(|byte| byte.is_ascii_hexdigit());
        }
    }
    if has_v1 || has_v2 {
        Ok(())
    } else {
        Err(MeaisError::InvalidDescriptor(
            "magnet URI must contain a valid `xt=urn:btih:` (v1) or `xt=urn:btmh:` (v2) exact topic"
                .into(),
        ))
    }
}

pub fn validate_model_id(model_id: &str) -> Result<()> {
    let mut chars = model_id.chars();
    let valid = model_id.len() <= 128
        && chars
            .next()
            .is_some_and(|character| character.is_ascii_alphanumeric())
        && chars.all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-')
        });
    if valid {
        Ok(())
    } else {
        Err(MeaisError::InvalidModelId(model_id.into()))
    }
}

pub fn validate_relative_path(path: &str) -> Result<()> {
    let candidate = Path::new(path);
    if path.is_empty()
        || candidate.is_absolute()
        || candidate
            .components()
            .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
    {
        return Err(MeaisError::InvalidDescriptor(format!(
            "model file path `{path}` must be relative and stay inside the model directory"
        )));
    }
    Ok(())
}

fn decode_key_or_signature(encoded: &str) -> Result<Vec<u8>> {
    if let Ok(bytes) = hex::decode(encoded) {
        return Ok(bytes);
    }
    base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|error| {
            MeaisError::Signature(format!("invalid key or signature encoding: {error}"))
        })
}

fn default_true() -> bool {
    true
}
