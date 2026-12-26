use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use meais_core::mdl::{ModelKind, ModelStore};
use meais_core::MeaisPaths;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use walkdir::WalkDir;

use crate::canvas::spec::DEFAULT_BASE_MODEL_ID;
use crate::forge::catalog::{lora_content_rating, ContentRating};
use crate::forge::merge::{LoraMergeConfig, LoraMergeInput};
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
    #[serde(default)]
    pub content_rating: ContentRating,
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
            content_rating: config.resolved_content_rating(),
        }
    }

    pub fn write(&self) -> Result<PathBuf> {
        let output_dir = self
            .lora_file
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(output_dir).map_err(|error| {
            ImagesError::io(format!("creating {}", output_dir.display()), error)
        })?;
        let path = manifest_path_for_lora(&self.lora_file);
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(&path, bytes)
            .map_err(|error| ImagesError::io(format!("writing {}", path.display()), error))?;
        Ok(path)
    }

    pub fn write_for_config(config: &LoraTrainingConfig) -> Result<PathBuf> {
        Self::from_config(config).write()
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

pub fn rating_sidecar_path_for_lora(lora_path: impl AsRef<Path>) -> PathBuf {
    let lora_path = lora_path.as_ref();
    PathBuf::from(format!("{}.meais-model.json", lora_path.display()))
}

pub fn write_lora_rating_sidecar(
    lora_path: impl AsRef<Path>,
    rating: ContentRating,
    name: &str,
) -> Result<PathBuf> {
    let lora_path = lora_path.as_ref();
    let path = rating_sidecar_path_for_lora(lora_path);
    let file_name = lora_path
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut descriptor = fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    let object = descriptor.as_object_mut().expect("descriptor object");
    if let Some(existing_files) = object.get("files").and_then(Value::as_array) {
        if !existing_files.is_empty()
            && !existing_files.iter().any(|entry| {
                entry
                    .get("path")
                    .and_then(Value::as_str)
                    .is_some_and(|listed| listed == file_name)
            })
        {
            return Ok(path);
        }
    }
    object.insert("schema".into(), json!("meais-model/1"));
    object.entry("id").or_insert_with(|| {
        let stem = lora_path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "lora".into());
        json!(sanitize_model_id(if name.trim().is_empty() {
            &stem
        } else {
            name.trim()
        }))
    });
    if !name.trim().is_empty() {
        object.insert("name".into(), json!(name.trim()));
    }
    object.entry("version").or_insert_with(|| json!("1"));
    object.insert("kind".into(), json!("lora"));
    object
        .entry("license")
        .or_insert_with(|| json!({"spdx": "Apache-2.0"}));
    object.insert("files".into(), json!([{"path": file_name}]));

    let mut tags: Vec<Value> = object
        .get("tags")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|tag| {
            tag.as_str().is_none_or(|tag| {
                !tag.trim().eq_ignore_ascii_case("sfw") && !tag.trim().eq_ignore_ascii_case("nsfw")
            })
        })
        .cloned()
        .collect();
    tags.push(json!(rating.as_str()));
    object.insert("tags".into(), Value::Array(tags));

    let mut metadata = object
        .get("metadata")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    metadata.insert("content_rating".into(), json!(rating.as_str()));
    object.insert("metadata".into(), Value::Object(metadata));

    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|error| ImagesError::io(format!("creating {}", parent.display()), error))?;
    }
    let bytes = serde_json::to_vec_pretty(&descriptor)?;
    fs::write(&path, bytes)
        .map_err(|error| ImagesError::io(format!("writing {}", path.display()), error))?;
    Ok(path)
}

pub fn merged_lora_stem(name: Option<&str>, loras: &[LoraMergeInput]) -> String {
    if let Some(name) = name.map(str::trim).filter(|name| !name.is_empty()) {
        return sanitize_model_id(name);
    }
    if let Some(stem) = loras
        .first()
        .and_then(|input| input.path.file_stem())
        .map(|stem| stem.to_string_lossy())
        .filter(|stem| !stem.trim().is_empty())
    {
        return sanitize_model_id(&stem);
    }
    "merged-lora".to_owned()
}

pub fn unique_lora_path(dir: &Path, stem: &str) -> PathBuf {
    let base = sanitize_model_id(stem);
    let mut candidate = dir.join(format!("{base}.safetensors"));
    let mut suffix = 2u32;
    while fs::symlink_metadata(&candidate).is_ok() {
        candidate = dir.join(format!("{base}-{suffix}.safetensors"));
        suffix = suffix.saturating_add(1);
    }
    candidate
}

pub fn register_merged_lora(
    output_path: impl AsRef<Path>,
    config: &LoraMergeConfig,
    base_model_id: Option<&str>,
) -> Result<(PathBuf, PathBuf)> {
    let output_path = output_path.as_ref();
    let rating = lora_content_rating(output_path);
    let fallback_stem = output_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "merged-lora".into());
    let name = config
        .name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(&fallback_stem)
        .to_owned();
    let manifest = LoraManifest {
        schema: LORA_MANIFEST_SCHEMA.into(),
        name: name.clone(),
        description: String::new(),
        lora_file: output_path.to_path_buf(),
        base_model_id: base_model_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(DEFAULT_BASE_MODEL_ID)
            .to_owned(),
        steps: 0,
        rank: config.rank,
        training_seed: 0,
        created_at: Utc::now(),
        content_rating: rating,
    };
    let manifest_path = manifest.write()?;
    let sidecar_path = write_lora_rating_sidecar(output_path, rating, &name)?;
    Ok((manifest_path, sidecar_path))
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

    #[test]
    fn rating_sidecar_uses_catalog_conventions_and_preserves_tags() {
        let directory = tempfile::tempdir().expect("temp dir");
        let lora = directory.path().join("portrait.safetensors");
        fs::write(&lora, b"weights").expect("lora stub");
        let sidecar =
            write_lora_rating_sidecar(&lora, ContentRating::Nsfw, "Portrait").expect("sidecar");
        assert_eq!(lora_content_rating(&lora), ContentRating::Nsfw);
        let value: Value = serde_json::from_slice(&fs::read(&sidecar).unwrap()).unwrap();
        assert_eq!(value["files"][0]["path"], "portrait.safetensors");
        assert_eq!(value["metadata"]["content_rating"], "nsfw");
        assert!(value["tags"].as_array().unwrap().contains(&json!("nsfw")));

        write_lora_rating_sidecar(&lora, ContentRating::Sfw, "Portrait").expect("update sidecar");
        assert_eq!(lora_content_rating(&lora), ContentRating::Sfw);
        let updated: Value = serde_json::from_slice(&fs::read(&sidecar).unwrap()).unwrap();
        let tags = updated["tags"].as_array().unwrap();
        assert!(tags.contains(&json!("sfw")));
        assert!(!tags.contains(&json!("nsfw")));
    }

    #[test]
    fn merged_names_derive_from_name_or_input_and_avoid_collisions() {
        let directory = tempfile::tempdir().expect("temp dir");
        let inputs = vec![
            LoraMergeInput::new(directory.path().join("Style A.safetensors"), 1.0),
            LoraMergeInput::new(directory.path().join("b.safetensors"), 1.0),
        ];
        assert_eq!(merged_lora_stem(Some("My Merge"), &inputs), "my-merge");
        assert_eq!(merged_lora_stem(None, &inputs), "style-a");
        assert_eq!(merged_lora_stem(Some("  "), &inputs), "style-a");
        assert_eq!(merged_lora_stem(None, &[]), "merged-lora");

        let first = unique_lora_path(directory.path(), "my-merge");
        assert_eq!(
            first.file_name().unwrap().to_string_lossy(),
            "my-merge.safetensors"
        );
        fs::write(&first, b"existing").expect("existing lora");
        let second = unique_lora_path(directory.path(), "my-merge");
        assert_eq!(
            second.file_name().unwrap().to_string_lossy(),
            "my-merge-2.safetensors"
        );
        fs::write(&second, b"existing 2").expect("second lora");
        let third = unique_lora_path(directory.path(), "my-merge");
        assert_eq!(
            third.file_name().unwrap().to_string_lossy(),
            "my-merge-3.safetensors"
        );

        fs::write(&third, b"").expect("merged output");
        let config = LoraMergeConfig {
            loras: inputs,
            output_path: third.clone(),
            rank: 16,
            name: Some("My Merge".into()),
            content_rating: crate::forge::merge::LoraMergeContentRating::Nsfw,
            ..Default::default()
        };
        write_lora_rating_sidecar(&third, ContentRating::Nsfw, "My Merge").expect("rating sidecar");
        let (manifest_path, sidecar_path) =
            register_merged_lora(&third, &config, Some("z-image-turbo-bf16-16gb"))
                .expect("register merged");
        assert_eq!(manifest_path, manifest_path_for_lora(&third));
        assert!(sidecar_path.is_file());
        let manifest = LoraManifest::read_for_lora(&third).expect("manifest");
        assert_eq!(manifest.name, "My Merge");
        assert_eq!(manifest.rank, 16);
        assert_eq!(manifest.content_rating, ContentRating::Nsfw);

        let models_dir = directory.path().join("models");
        let library_dir = models_dir.join("loras");
        fs::create_dir_all(&library_dir).expect("library dir");
        let lib_lora = library_dir.join("lib.safetensors");
        fs::write(&lib_lora, b"weights").expect("lib lora");
        write_lora_rating_sidecar(&lib_lora, ContentRating::Sfw, "Lib LoRA").expect("lib sidecar");
        let mut lib_config = LoraTrainingConfig::new(directory.path(), &library_dir);
        lib_config.lora_name = "Lib LoRA".into();
        lib_config.output_path = lib_lora.clone();
        LoraManifest::write_for_config(&lib_config).expect("lib manifest");
        let entries = discover_lora_library(&models_dir, &[]);
        assert!(entries.iter().any(|entry| entry.name == "Lib LoRA"));
    }

    #[test]
    fn manifest_rating_follows_nsfw_signals_over_explicit_sfw() {
        let directory = tempfile::tempdir().expect("temp dir");
        let mut config = LoraTrainingConfig::new(
            directory.path().join("dataset"),
            directory.path().join("out"),
        );
        assert_eq!(
            LoraManifest::from_config(&config).content_rating,
            ContentRating::Sfw
        );

        config.nsfw_enabled = true;
        config.content_rating = ContentRating::Sfw;
        assert_eq!(
            LoraManifest::from_config(&config).content_rating,
            ContentRating::Nsfw
        );

        config.nsfw_enabled = false;
        config.adult_context = crate::policy::AdultContext::Sexual;
        assert_eq!(
            LoraManifest::from_config(&config).content_rating,
            ContentRating::Nsfw
        );

        config.adult_context = crate::policy::AdultContext::General;
        config.mode = crate::forge::LoraTrainingMode::MakeUncensored;
        assert_eq!(
            LoraManifest::from_config(&config).content_rating,
            ContentRating::Nsfw
        );

        config.mode = crate::forge::LoraTrainingMode::Continue;
        let source = directory.path().join("source.safetensors");
        fs::write(&source, b"weights").expect("source weights");
        write_lora_rating_sidecar(&source, ContentRating::Nsfw, "Source").expect("source sidecar");
        config.source_lora = source;
        assert_eq!(
            LoraManifest::from_config(&config).content_rating,
            ContentRating::Nsfw
        );
    }
}
