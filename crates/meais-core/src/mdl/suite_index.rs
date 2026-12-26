use std::collections::BTreeSet;

use base64::Engine;
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::mdl::types::{
    validate_magnet_uri, validate_model_id, validate_relative_path, MODEL_DESCRIPTOR_FILE,
};
use crate::{MeaisError, Result};

const BUNDLED_INDEX: &str = include_str!("../../assets/suite-index/index.json");
const BUNDLED_SIGNATURE: &str = include_str!("../../assets/suite-index/index.json.sig");
const BUNDLED_PUBLIC_KEY: &str = include_str!("../../assets/suite-index/index-public.pem");

const BUNDLED_DESCRIPTORS: &[(&str, &str)] = &[
    ("dinov2-base", include_str!("../../assets/suite-index/descriptors/dinov2-base/meais-model.json")),
    ("florence2-large", include_str!("../../assets/suite-index/descriptors/florence2-large/meais-model.json")),
    ("gemma4-31b", include_str!("../../assets/suite-index/descriptors/gemma4-31b/meais-model.json")),
    ("huihui-qwen36-27b", include_str!("../../assets/suite-index/descriptors/huihui-qwen36-27b/meais-model.json")),
    ("mirror-fairface-age-image-detection", include_str!("../../assets/suite-index/descriptors/mirror-fairface-age-image-detection/meais-model.json")),
    ("mirror-nsfw-image-detection", include_str!("../../assets/suite-index/descriptors/mirror-nsfw-image-detection/meais-model.json")),
    ("mirror-opus-mt-de-en", include_str!("../../assets/suite-index/descriptors/mirror-opus-mt-de-en/meais-model.json")),
    ("mirror-opus-mt-en-de", include_str!("../../assets/suite-index/descriptors/mirror-opus-mt-en-de/meais-model.json")),
    ("mirror-opus-mt-en-ru", include_str!("../../assets/suite-index/descriptors/mirror-opus-mt-en-ru/meais-model.json")),
    ("mirror-opus-mt-ru-en", include_str!("../../assets/suite-index/descriptors/mirror-opus-mt-ru-en/meais-model.json")),
    ("mirror-qwen3-asr-0.6b", include_str!("../../assets/suite-index/descriptors/mirror-qwen3-asr-0.6b/meais-model.json")),
    ("mirror-qwen3-forcedaligner-0.6b", include_str!("../../assets/suite-index/descriptors/mirror-qwen3-forcedaligner-0.6b/meais-model.json")),
    ("mirror-qwen3-tts-12hz-0.6b-base", include_str!("../../assets/suite-index/descriptors/mirror-qwen3-tts-12hz-0.6b-base/meais-model.json")),
    ("mirror-qwen3-tts-12hz-1.7b-base", include_str!("../../assets/suite-index/descriptors/mirror-qwen3-tts-12hz-1.7b-base/meais-model.json")),
    ("mirror-qwen3-tts-12hz-1.7b-ru-stress-cf", include_str!("../../assets/suite-index/descriptors/mirror-qwen3-tts-12hz-1.7b-ru-stress-cf/meais-model.json")),
    ("mirror-qwen3guard-gen-0.6b", include_str!("../../assets/suite-index/descriptors/mirror-qwen3guard-gen-0.6b/meais-model.json")),
    ("mirror-ruaccent-accentuator", include_str!("../../assets/suite-index/descriptors/mirror-ruaccent-accentuator/meais-model.json")),
    ("mirror-sage-fredt5-distilled-95m", include_str!("../../assets/suite-index/descriptors/mirror-sage-fredt5-distilled-95m/meais-model.json")),
    ("mirror-siglip2-so400m-patch14-384", include_str!("../../assets/suite-index/descriptors/mirror-siglip2-so400m-patch14-384/meais-model.json")),
    ("mirror-z-image-turbo-controlnet-union-2.1", include_str!("../../assets/suite-index/descriptors/mirror-z-image-turbo-controlnet-union-2.1/meais-model.json")),
    ("mivolo-v2", include_str!("../../assets/suite-index/descriptors/mivolo-v2/meais-model.json")),
    ("pyannote-embedding", include_str!("../../assets/suite-index/descriptors/pyannote-embedding/meais-model.json")),
    ("pyannote-speaker-diarization-community-1", include_str!("../../assets/suite-index/descriptors/pyannote-speaker-diarization-community-1/meais-model.json")),
    ("qwen3-4b-writer", include_str!("../../assets/suite-index/descriptors/qwen3-4b-writer/meais-model.json")),
    ("qwen3-vl-4b-instruct", include_str!("../../assets/suite-index/descriptors/qwen3-vl-4b-instruct/meais-model.json")),
    ("t-lite-it-2.1", include_str!("../../assets/suite-index/descriptors/t-lite-it-2.1/meais-model.json")),
    ("voices-ru", include_str!("../../assets/suite-index/descriptors/voices-ru/meais-model.json")),
    ("yunet-2023mar", include_str!("../../assets/suite-index/descriptors/yunet-2023mar/meais-model.json")),
    ("z-image", include_str!("../../assets/suite-index/descriptors/z-image/meais-model.json")),
    ("z-image-turbo", include_str!("../../assets/suite-index/descriptors/z-image-turbo/meais-model.json")),
    ("z-image-turbo-bf16", include_str!("../../assets/suite-index/descriptors/z-image-turbo-bf16/meais-model.json")),
    ("z-image-turbo-bf16-16gb", include_str!("../../assets/suite-index/descriptors/z-image-turbo-bf16-16gb/meais-model.json")),
    ("z-image-turbo-nsfw-base-lora", include_str!("../../assets/suite-index/descriptors/z-image-turbo-nsfw-base-lora/meais-model.json")),
    ("zimage-turbo-training-adapter", include_str!("../../assets/suite-index/descriptors/zimage-turbo-training-adapter/meais-model.json")),
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteIndex {
    pub head: String,
    pub serial: u64,
    pub generated_at: String,
    pub models: Vec<SuiteIndexEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteIndexEntry {
    pub id: String,
    pub repo: String,
    pub revision: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteModelDescriptor {
    pub schema: String,
    pub id: String,
    pub display_name: String,
    pub task: String,
    pub license: String,
    pub files: Vec<SuiteModelFile>,
    #[serde(default)]
    pub mirrors: Vec<SuiteMirror>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnet: Option<String>,
    pub tier: SuiteTier,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteModelFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    #[serde(default)]
    pub sources: Vec<SuiteMirror>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteMirror {
    pub kind: SuiteMirrorKind,
    #[serde(rename = "ref")]
    pub reference: String,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SuiteMirrorKind {
    Hf,
    Kaggle,
    Modelscope,
    Gdrive,
    Url,
    #[serde(alias = "torrent", alias = "magnet")]
    P2p,
    #[serde(other)]
    Other,
}

impl SuiteMirrorKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Hf => "HF",
            Self::Kaggle => "Kaggle",
            Self::Modelscope => "ModelScope",
            Self::Gdrive => "Google Drive",
            Self::Url => "URL",
            Self::P2p => "P2P",
            Self::Other => "Other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SuiteTier {
    pub min_vram_gib: f64,
    pub recommended_vram_gib: f64,
    pub gpu_min_cc: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SuiteModel {
    pub entry: SuiteIndexEntry,
    pub descriptor: SuiteModelDescriptor,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SuiteCatalog {
    pub head: String,
    pub serial: u64,
    pub generated_at: String,
    pub models: Vec<SuiteModel>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFit {
    Fits,
    Tight,
    TooLarge,
}

pub fn model_fit(
    available_vram_gib: f64,
    min_vram_gib: Option<f64>,
    recommended_vram_gib: Option<f64>,
    size_bytes: u64,
) -> ModelFit {
    let size_gib = size_bytes as f64 / 1024.0_f64.powi(3);
    let minimum = min_vram_gib
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(size_gib);
    let recommended = recommended_vram_gib
        .filter(|value| value.is_finite() && *value >= minimum)
        .unwrap_or(minimum * 1.25);
    ModelFit::from_vram(minimum, recommended, available_vram_gib)
}

impl ModelFit {
    pub fn from_vram(min_vram_gib: f64, recommended_vram_gib: f64, vram_gib: f64) -> Self {
        if vram_gib >= recommended_vram_gib {
            Self::Fits
        } else if vram_gib >= min_vram_gib {
            Self::Tight
        } else {
            Self::TooLarge
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fits => "fits",
            Self::Tight => "tight",
            Self::TooLarge => "too large",
        }
    }
}

impl SuiteCatalog {
    pub fn bundled() -> Result<Self> {
        Self::from_signed_parts(
            BUNDLED_INDEX.as_bytes(),
            BUNDLED_SIGNATURE,
            BUNDLED_PUBLIC_KEY,
            BUNDLED_DESCRIPTORS,
        )
    }

    pub fn from_signed_parts(
        index_bytes: &[u8],
        signature_base64: &str,
        public_key_pem: &str,
        descriptors: &[(&str, &str)],
    ) -> Result<Self> {
        verify_detached_signature(index_bytes, signature_base64, public_key_pem)?;
        let index: SuiteIndex = serde_json::from_slice(index_bytes)?;
        if index.head.trim().is_empty() {
            return Err(MeaisError::InvalidIndex(
                "the suite index head is empty".into(),
            ));
        }
        let mut ids = BTreeSet::new();
        let descriptor_map = descriptors
            .iter()
            .copied()
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut models = Vec::with_capacity(index.models.len());
        for entry in index.models {
            validate_model_id(&entry.id)?;
            if !ids.insert(entry.id.clone()) {
                return Err(MeaisError::InvalidIndex(format!(
                    "duplicate suite model `{}`",
                    entry.id
                )));
            }
            let descriptor_bytes = descriptor_map
                .get(entry.id.as_str())
                .ok_or_else(|| {
                    MeaisError::InvalidIndex(format!(
                        "descriptor `{}` is missing from the suite snapshot",
                        entry.id
                    ))
                })?
                .as_bytes();
            let actual = format!("{:x}", Sha256::digest(descriptor_bytes));
            if actual != entry.sha256.to_ascii_lowercase() {
                return Err(MeaisError::HashMismatch {
                    path: format!("descriptors/{}/{MODEL_DESCRIPTOR_FILE}", entry.id),
                    expected: entry.sha256,
                    actual,
                });
            }
            let descriptor: SuiteModelDescriptor = serde_json::from_slice(descriptor_bytes)?;
            descriptor.validate()?;
            if descriptor.id != entry.id {
                return Err(MeaisError::InvalidIndex(format!(
                    "descriptor id `{}` does not match index entry `{}`",
                    descriptor.id, entry.id
                )));
            }
            models.push(SuiteModel { entry, descriptor });
        }
        if models.len() != descriptors.len() {
            return Err(MeaisError::InvalidIndex(
                "the suite snapshot contains descriptors outside the signed index".into(),
            ));
        }
        Ok(Self {
            head: index.head,
            serial: index.serial,
            generated_at: index.generated_at,
            models,
        })
    }

    pub fn model(&self, id: &str) -> Option<&SuiteModelDescriptor> {
        self.models
            .iter()
            .find(|model| model.descriptor.id == id)
            .map(|model| &model.descriptor)
    }

    pub fn descriptors(&self) -> impl Iterator<Item = &SuiteModelDescriptor> {
        self.models.iter().map(|model| &model.descriptor)
    }
}

impl SuiteModelDescriptor {
    pub fn validate(&self) -> Result<()> {
        if self.schema != "meais-model/1" {
            return Err(MeaisError::InvalidDescriptor(format!(
                "unsupported suite descriptor schema `{}`",
                self.schema
            )));
        }
        validate_model_id(&self.id)?;
        if self.display_name.trim().is_empty()
            || self.task.trim().is_empty()
            || self.license.trim().is_empty()
        {
            return Err(MeaisError::InvalidDescriptor(
                "suite model name, task, and license must not be empty".into(),
            ));
        }
        if !self.tier.min_vram_gib.is_finite()
            || !self.tier.recommended_vram_gib.is_finite()
            || !self.tier.gpu_min_cc.is_finite()
            || self.tier.min_vram_gib < 0.0
            || self.tier.recommended_vram_gib < self.tier.min_vram_gib
            || self.tier.gpu_min_cc < 0.0
        {
            return Err(MeaisError::InvalidDescriptor(format!(
                "suite model `{}` has an invalid hardware tier",
                self.id
            )));
        }
        if let Some(magnet) = &self.magnet {
            validate_magnet_uri(magnet).map_err(|error| {
                MeaisError::InvalidDescriptor(format!(
                    "suite model `{}` has an invalid magnet URI: {error}",
                    self.id
                ))
            })?;
        }
        for mirror in self
            .mirrors
            .iter()
            .chain(self.files.iter().flat_map(|file| &file.sources))
            .filter(|source| source.kind == SuiteMirrorKind::P2p)
        {
            validate_magnet_uri(&mirror.reference).map_err(|error| {
                MeaisError::InvalidDescriptor(format!(
                    "suite model `{}` has an invalid P2P mirror: {error}",
                    self.id
                ))
            })?;
        }
        for file in &self.files {
            validate_relative_path(&file.path)?;
            for source in &file.sources {
                if let Some(path) = &source.path {
                    validate_relative_path(path)?;
                }
            }
            if file.sha256.len() != 64 || !file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(MeaisError::InvalidDescriptor(format!(
                    "suite file `{}` has an invalid SHA-256 digest",
                    file.path
                )));
            }
        }
        Ok(())
    }

    pub fn magnet_links(&self) -> Vec<&str> {
        let model = self.magnet.as_deref().into_iter().chain(
            self.mirrors
                .iter()
                .filter(|mirror| mirror.kind == SuiteMirrorKind::P2p)
                .map(|mirror| mirror.reference.as_str()),
        );
        model
            .chain(self.files.iter().flat_map(|file| {
                file.sources
                    .iter()
                    .filter(|mirror| mirror.kind == SuiteMirrorKind::P2p)
                    .map(|mirror| mirror.reference.as_str())
            }))
            .filter(|magnet| validate_magnet_uri(magnet).is_ok())
            .collect()
    }

    pub fn magnet_for_file(&self, file: &SuiteModelFile) -> Option<String> {
        file.sources
            .iter()
            .chain(&self.mirrors)
            .filter(|source| source.kind == SuiteMirrorKind::P2p)
            .map(|source| source.reference.clone())
            .chain(self.magnet.clone())
            .find(|magnet| validate_magnet_uri(magnet).is_ok())
    }

    pub fn size_bytes(&self) -> u64 {
        self.files
            .iter()
            .fold(0_u64, |total, file| total.saturating_add(file.size))
    }

    pub fn fit(&self, vram_gib: f64) -> ModelFit {
        ModelFit::from_vram(
            self.tier.min_vram_gib,
            self.tier.recommended_vram_gib,
            vram_gib,
        )
    }
}

impl crate::mdl::ModelDescriptor {
    pub fn size_bytes(&self) -> u64 {
        self.files
            .iter()
            .fold(0_u64, |total, file| total.saturating_add(file.size_bytes))
    }

    pub fn fit(&self, vram_gib: f64) -> ModelFit {
        let metadata_gib = |key: &str| self.metadata.get(key).and_then(serde_json::Value::as_f64);
        let metadata_mb = |key: &str| {
            self.metadata
                .get(key)
                .and_then(serde_json::Value::as_f64)
                .map(|value| value / 1024.0)
        };
        let minimum = metadata_gib("min_vram_gib")
            .or_else(|| metadata_gib("min_free_vram_gib"))
            .or_else(|| metadata_mb("min_vram_mb"))
            .or_else(|| metadata_mb("min_free_vram_mb"));
        let recommended =
            metadata_gib("recommended_vram_gib").or_else(|| metadata_mb("recommended_vram_mb"));
        model_fit(vram_gib, minimum, recommended, self.size_bytes())
    }
}

impl SuiteMirror {
    pub fn download_url(&self, file_path: &str) -> Option<String> {
        let revision = self.revision.as_deref().unwrap_or("").trim();
        match self.kind {
            SuiteMirrorKind::Modelscope => Some(format!(
                "https://www.modelscope.cn/models/{}/resolve/{}/{}",
                self.reference,
                if revision.is_empty() {
                    "master"
                } else {
                    revision
                },
                file_path
            )),
            SuiteMirrorKind::Hf => Some(format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                self.reference,
                if revision.is_empty() {
                    "main"
                } else {
                    revision
                },
                file_path
            )),
            SuiteMirrorKind::P2p => None,
            // A URL mirror is a direct file, or—when accompanied by a pinned
            // revision—a base URL for the descriptor's validated relative path.
            // The revision records provenance only; unlike HF/ModelScope, it
            // must not be interpolated into an already-resolved GitHub URL.
            SuiteMirrorKind::Url if revision.is_empty() => Some(self.reference.clone()),
            SuiteMirrorKind::Url => Some(format!(
                "{}/{file_path}",
                self.reference.trim_end_matches('/')
            )),
            _ => None,
        }
    }
}

pub fn verify_detached_signature(
    index_bytes: &[u8],
    signature_base64: &str,
    public_key_pem: &str,
) -> Result<()> {
    let signature_bytes = base64::engine::general_purpose::STANDARD
        .decode(signature_base64.trim())
        .map_err(|error| {
            MeaisError::Signature(format!("invalid suite signature encoding: {error}"))
        })?;
    let signature = Signature::from_slice(&signature_bytes)
        .map_err(|error| MeaisError::Signature(error.to_string()))?;
    let key = public_key_from_pem(public_key_pem)?;
    key.verify_strict(index_bytes, &signature)
        .map_err(|error| MeaisError::Signature(error.to_string()))
}

fn public_key_from_pem(pem: &str) -> Result<VerifyingKey> {
    let encoded = pem
        .lines()
        .filter(|line| !line.starts_with("-----"))
        .collect::<String>();
    let der = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|error| MeaisError::Signature(format!("invalid suite public key: {error}")))?;
    let key_bytes: [u8; 32] = der
        .get(der.len().saturating_sub(32)..)
        .ok_or_else(|| MeaisError::Signature("the suite public key is too short".into()))?
        .try_into()
        .map_err(|_| MeaisError::Signature("the suite public key must contain 32 bytes".into()))?;
    VerifyingKey::from_bytes(&key_bytes).map_err(|error| MeaisError::Signature(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::{
        model_fit, ModelFit, SuiteCatalog, SuiteMirror, SuiteMirrorKind, SuiteModelDescriptor,
        SuiteModelFile, SuiteTier, BUNDLED_DESCRIPTORS, BUNDLED_INDEX, BUNDLED_PUBLIC_KEY,
        BUNDLED_SIGNATURE,
    };

    #[test]
    fn bundled_snapshot_verifies_all_thirty_four_descriptors() {
        let catalog = SuiteCatalog::bundled().expect("bundled suite catalog");
        assert_eq!(catalog.serial, 18);
        assert_eq!(BUNDLED_DESCRIPTORS.len(), 34);
        assert_eq!(catalog.models.len(), 34);
        assert!(catalog
            .model("mirror-qwen3-tts-12hz-1.7b-ru-stress-cf")
            .is_some());
        assert!(catalog.model("mirror-ruaccent-accentuator").is_some());
        assert!(catalog.model("z-image").is_some());
        assert!(catalog.model("mirror-qwen3-tts-12hz-1.7b-base").is_some());
        assert!(catalog.model("zimage-turbo-training-adapter").is_some());
        assert!(catalog.model("z-image-turbo-nsfw-base-lora").is_some());
        for (id, _) in BUNDLED_DESCRIPTORS {
            assert!(
                catalog.model(id).is_some(),
                "missing bundled descriptor {id}"
            );
        }
    }

    #[test]
    fn tampered_index_fails_signature_verification() {
        let tampered = BUNDLED_INDEX.replace("\"serial\": 18", "\"serial\": 19");
        assert_ne!(tampered, BUNDLED_INDEX);
        let result = SuiteCatalog::from_signed_parts(
            tampered.as_bytes(),
            BUNDLED_SIGNATURE,
            BUNDLED_PUBLIC_KEY,
            BUNDLED_DESCRIPTORS,
        );
        assert!(result.is_err());
    }

    #[test]
    fn descriptor_hash_is_checked_against_the_signed_entry() {
        let owned = BUNDLED_DESCRIPTORS
            .iter()
            .map(|(id, descriptor)| {
                let descriptor = if *id == "z-image" {
                    descriptor.replace("Z-Image (base)", "Tampered model")
                } else {
                    (*descriptor).to_owned()
                };
                (*id, descriptor)
            })
            .collect::<Vec<_>>();
        let descriptors = owned
            .iter()
            .map(|(id, descriptor)| (*id, descriptor.as_str()))
            .collect::<Vec<_>>();
        let result = SuiteCatalog::from_signed_parts(
            BUNDLED_INDEX.as_bytes(),
            BUNDLED_SIGNATURE,
            BUNDLED_PUBLIC_KEY,
            &descriptors,
        );
        assert!(
            result.is_err(),
            "tampered descriptor unexpectedly passed its SHA-256 check"
        );
    }

    #[test]
    fn synthetic_descriptor_supports_modelscope_mirror_urls() {
        let mirror = SuiteMirror {
            kind: SuiteMirrorKind::Modelscope,
            reference: "example/test-model".into(),
            revision: None,
            path: None,
        };
        let descriptor = SuiteModelDescriptor {
            schema: "meais-model/1".into(),
            id: "synthetic-modelscope".into(),
            display_name: "Synthetic ModelScope model".into(),
            task: "text-generation".into(),
            license: "apache-2.0".into(),
            files: vec![SuiteModelFile {
                path: "weights/model.safetensors".into(),
                size: 42,
                sha256: "0".repeat(64),
                sources: Vec::new(),
            }],
            mirrors: vec![mirror],
            magnet: None,
            tier: SuiteTier {
                min_vram_gib: 0.0,
                recommended_vram_gib: 2.0,
                gpu_min_cc: 0.0,
            },
        };
        descriptor.validate().expect("synthetic descriptor");
        assert_eq!(
            descriptor.mirrors[0].download_url(&descriptor.files[0].path).as_deref(),
            Some("https://www.modelscope.cn/models/example/test-model/resolve/master/weights/model.safetensors")
        );
        let pinned = SuiteMirror {
            revision: Some("v1".into()),
            ..descriptor.mirrors[0].clone()
        };
        assert_eq!(
            pinned.download_url("config.json").as_deref(),
            Some("https://www.modelscope.cn/models/example/test-model/resolve/v1/config.json")
        );
    }

    #[test]
    fn pinned_url_base_mirrors_do_not_need_a_network_tree_lookup() {
        let mirror = SuiteMirror {
            kind: SuiteMirrorKind::Url,
            reference: "https://github.com/example/assets/raw/47534e27/models/detector/".into(),
            revision: Some("47534e27".into()),
            path: None,
        };
        assert_eq!(
            mirror.download_url("detector.onnx").as_deref(),
            Some("https://github.com/example/assets/raw/47534e27/models/detector/detector.onnx")
        );
    }

    #[test]
    fn fit_badges_use_minimum_and_recommended_vram() {
        assert_eq!(ModelFit::from_vram(8.0, 16.0, 16.0), ModelFit::Fits);
        assert_eq!(ModelFit::from_vram(8.0, 16.0, 8.0), ModelFit::Tight);
        assert_eq!(ModelFit::from_vram(8.0, 16.0, 7.5), ModelFit::TooLarge);
    }

    #[test]
    fn model_fit_uses_requirements_before_size_and_allows_tight_size_estimates() {
        let gib = 1024_u64.pow(3);
        assert_eq!(model_fit(12.0, Some(8.0), Some(11.5), gib), ModelFit::Fits);
        assert_eq!(model_fit(9.0, Some(8.0), Some(11.5), gib), ModelFit::Tight);
        assert_eq!(
            model_fit(7.0, Some(8.0), Some(11.5), gib),
            ModelFit::TooLarge
        );
        assert_eq!(model_fit(10.0, None, None, 8 * gib), ModelFit::Fits);
        assert_eq!(model_fit(9.0, None, None, 8 * gib), ModelFit::Tight);
        assert_eq!(model_fit(7.0, None, None, 8 * gib), ModelFit::TooLarge);
    }

    #[test]
    fn model_fit_ignores_invalid_requirements_and_saturates_sizes() {
        assert_eq!(
            model_fit(2.2, Some(f64::NAN), Some(-1.0), 2 * 1024_u64.pow(3)),
            ModelFit::Tight
        );
        let descriptor = SuiteModelDescriptor {
            schema: "meais-model/1".into(),
            id: "large".into(),
            display_name: "Large".into(),
            task: "test".into(),
            license: "MIT".into(),
            files: vec![
                SuiteModelFile {
                    path: "a".into(),
                    size: u64::MAX,
                    sha256: "0".repeat(64),
                    sources: Vec::new(),
                },
                SuiteModelFile {
                    path: "b".into(),
                    size: 1,
                    sha256: "0".repeat(64),
                    sources: Vec::new(),
                },
            ],
            mirrors: Vec::new(),
            magnet: None,
            tier: SuiteTier {
                min_vram_gib: 0.0,
                recommended_vram_gib: 0.0,
                gpu_min_cc: 0.0,
            },
        };
        assert_eq!(descriptor.size_bytes(), u64::MAX);
    }
}
