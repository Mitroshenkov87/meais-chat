use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use meais_core::mdl::{ModelKind, ModelStore};
use meais_core::MeaisPaths;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::forge::training::LoraTrainingConfig;
use crate::{ImagesError, Result};

pub const LORA_MANIFEST_SCHEMA: &str = "meais-lora-manifest/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraManifest {
    pub schema: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub lora_file: PathBuf,
    pub base_model_id: String,
    pub steps: u32,
    pub rank: u32,
    pub training_seed: u64,
    pub created_at: DateTime<Utc>,
}

impl LoraManifest {
    pub fn from_config(config: &LoraTrainingConfig) -> Self {
        let name = config.lora_name.trim();
        Self {
            schema: LORA_MANIFEST_SCHEMA.into(),
            name: if name.is_empty() {
                "LoRA".to_owned()
            } else {
                name.to_owned()
            },
            description: config.lora_description.trim().to_owned(),
            lora_file: config.resolved_output_path(),
            base_model_id: config.base_model.model_id().to_owned(),
            steps: config.steps,
            rank: config.rank,
            training_seed: config.training_seed,
            created_at: Utc::now(),
        }
    }

    pub fn write_for_config(config: &LoraTrainingConfig) -> Result<PathBuf> {
        let manifest = Self::from_config(config);
        let output_dir = manifest
            .lora_file
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(output_dir).map_err(|error| {
            ImagesError::io(format!("creating {}", output_dir.display()), error)
        })?;
        let path = manifest_path_for_lora(&manifest.lora_file);
        let bytes = serde_json::to_vec_pretty(&manifest)?;
        fs::write(&path, bytes)
            .map_err(|error| ImagesError::io(format!("writing {}", path.display()), error))?;
        Ok(path)
    }

    pub fn read_for_lora(lora_path: impl AsRef<Path>) -> Option<Self> {
        let path = manifest_path_for_lora(lora_path);
        let bytes = fs::read(path).ok()?;
        let manifest: Self = serde_json::from_slice(&bytes).ok()?;
        (manifest.schema == LORA_MANIFEST_SCHEMA).then_some(manifest)
    }
}

pub fn manifest_path_for_lora(lora_path: impl AsRef<Path>) -> PathBuf {
    let lora_path = lora_path.as_ref();
    let file_name = lora_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = lora_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or(file_name);
    lora_path.with_file_name(format!("{stem}.lora-manifest.json"))
}

pub fn standard_lora_dir_for(paths: &MeaisPaths) -> PathBuf {
    paths.models().join("loras")
}

pub fn standard_lora_dir() -> PathBuf {
    MeaisPaths::resolve()
        .map(|paths| standard_lora_dir_for(&paths))
        .unwrap_or_else(|_| PathBuf::from("loras"))
}

pub fn sanitize_model_id(raw: &str) -> String {
    let mut out = String::new();
    for character in raw.trim().chars() {
        if character.is_ascii_alphanumeric() {
            out.push(character.to_ascii_lowercase());
        } else if matches!(character, '.' | '_' | '-') && !out.is_empty() {
            out.push(character);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
        if out.len() >= 120 {
            break;
        }
    }
    let trimmed = out.trim_matches(['.', '_', '-']);
    if trimmed.is_empty() {
        "lora".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn humanize_stem(stem: &str) -> String {
    let words: Vec<&str> = stem
        .split(['_', '-', '.'])
        .filter(|part| !part.is_empty())
        .collect();
    if words.is_empty() {
        return stem.to_owned();
    }
    words.join(" ")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraLibraryEntry {
    pub model_id: String,
    pub name: String,
    pub description: Option<String>,
    pub path: Option<PathBuf>,
    pub model_store: bool,
}

pub fn discover_lora_library(
    models_dir: impl AsRef<Path>,
    extra_dirs: &[PathBuf],
) -> Vec<LoraLibraryEntry> {
    let models_dir = models_dir.as_ref();
    let mut entries: Vec<LoraLibraryEntry> = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let mut seen_paths = BTreeSet::new();

    if let Ok(installed) = ModelStore::new(models_dir).list_installed() {
        for model in installed {
            if model.descriptor.kind != ModelKind::Lora {
                continue;
            }
            let description = model
                .descriptor
                .description
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned);
            seen_ids.insert(model.descriptor.id.clone());
            seen_paths.insert(model.root.clone());
            entries.push(LoraLibraryEntry {
                model_id: model.descriptor.id.clone(),
                name: model.descriptor.name.clone(),
                description,
                path: Some(model.root),
                model_store: true,
            });
        }
    }

    let mut scan_dirs = vec![models_dir.join("loras")];
    for dir in extra_dirs {
        if !dir.as_os_str().is_empty() && !scan_dirs.contains(dir) {
            scan_dirs.push(dir.clone());
        }
    }
    for dir in scan_dirs {
        if !dir.is_dir() {
            continue;
        }
        for entry in WalkDir::new(&dir)
            .follow_links(false)
            .max_depth(4)
            .into_iter()
            .filter_map(std::result::Result::ok)
        {
            if !entry.file_type().is_file()
                || entry
                    .path()
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_none_or(|ext| !ext.eq_ignore_ascii_case("safetensors"))
            {
                continue;
            }
            let path = entry.path().to_path_buf();
            if seen_paths.contains(&path) {
                continue;
            }
            seen_paths.insert(path.clone());
            let manifest = LoraManifest::read_for_lora(&path);
            let stem = path
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_else(|| "lora".into());
            let base_id = manifest
                .as_ref()
                .and_then(|m| {
                    let candidate = sanitize_model_id(&m.name);
                    (!candidate.is_empty()).then_some(candidate)
                })
                .unwrap_or_else(|| sanitize_model_id(&stem));
            let mut model_id = base_id.clone();
            let mut suffix = 2u32;
            while seen_ids.contains(&model_id) {
                model_id = format!("{base_id}-{suffix}");
                suffix += 1;
            }
            seen_ids.insert(model_id.clone());
            let name = manifest
                .as_ref()
                .map(|m| m.name.trim())
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| humanize_stem(&stem));
            let description = manifest
                .as_ref()
                .map(|m| m.description.trim())
                .filter(|value| !value.is_empty())
                .map(str::to_owned);
            entries.push(LoraLibraryEntry {
                model_id,
                name,
                description,
                path: Some(path),
                model_store: false,
            });
        }
    }

    entries.sort_by(|left, right| {
        left.name
            .to_lowercase()
            .cmp(&right.name.to_lowercase())
            .then_with(|| left.model_id.cmp(&right.model_id))
    });
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_roundtrip_preserves_name_and_notes() {
        let directory = tempfile::tempdir().expect("temp dir");
        let mut config = LoraTrainingConfig::new(
            directory.path().join("dataset"),
            directory.path().join("out"),
        );
        config.lora_name = "My Portrait LoRA".into();
        config.lora_description = "Studio lighting and soft film grain".into();
        let manifest_path = LoraManifest::write_for_config(&config).expect("write manifest");
        assert_eq!(
            manifest_path.file_name().unwrap().to_string_lossy(),
            format!(
                "{}.lora-manifest.json",
                config
                    .resolved_output_path()
                    .file_stem()
                    .unwrap()
                    .to_string_lossy()
            )
        );
        let manifest = LoraManifest::read_for_lora(config.resolved_output_path()).expect("read");
        assert_eq!(manifest.name, "My Portrait LoRA");
        assert_eq!(manifest.description, "Studio lighting and soft film grain");
        std::fs::write(config.resolved_output_path(), b"stub").expect("checkpoint stub");

        let entries = discover_lora_library(directory.path().join("models"), &[]);
        assert!(entries.is_empty());
        let entries = discover_lora_library(
            directory.path().join("models"),
            &[config.output_directory.clone()],
        );
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "My Portrait LoRA");
        assert_eq!(entries[0].model_id, "my-portrait-lora");
    }

    #[test]
    fn sanitize_model_id_produces_valid_ids() {
        assert_eq!(sanitize_model_id("Портрет: Анна"), "lora");
        assert_eq!(sanitize_model_id("Anna's LoRA v2"), "anna-s-lora-v2");
        assert!(meais_core::mdl::types::validate_model_id(&sanitize_model_id("Портрет")).is_ok());
    }
}
