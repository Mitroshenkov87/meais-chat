use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use ed25519_dalek::VerifyingKey;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::{MeaisError, Result};

use super::types::{validate_model_id, ModelDescriptor, SignedIndex, MODEL_DESCRIPTOR_FILE};
use super::verify::{read_verified_index, read_verified_index_with_key};

pub const VIEW_FILE: &str = ".meais-view.json";
pub const VIEW_SCHEMA: &str = "meais-view/1";

#[derive(Debug, Clone)]
pub struct ModelCatalog {
    index: SignedIndex,
    source: Option<PathBuf>,
}

impl ModelCatalog {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let index = read_verified_index(path)?;
        Ok(Self {
            index,
            source: Some(path.to_path_buf()),
        })
    }

    pub fn open_with_key(path: impl AsRef<Path>, verifying_key: &VerifyingKey) -> Result<Self> {
        let path = path.as_ref();
        let index = read_verified_index_with_key(path, verifying_key)?;
        Ok(Self {
            index,
            source: Some(path.to_path_buf()),
        })
    }

    pub fn from_index(index: SignedIndex) -> Result<Self> {
        index.verify()?;
        Ok(Self {
            index,
            source: None,
        })
    }

    pub fn index(&self) -> &SignedIndex {
        &self.index
    }

    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    pub fn serial(&self) -> u64 {
        self.index.serial
    }

    pub fn generated_at(&self) -> DateTime<Utc> {
        self.index.generated_at
    }

    pub fn entries(&self) -> &[ModelDescriptor] {
        &self.index.entries
    }

    pub fn find(&self, model_id: &str) -> Option<&ModelDescriptor> {
        self.index.entry(model_id)
    }

    pub fn accept_update(&mut self, index: SignedIndex) -> Result<()> {
        index.verify()?;
        if index.serial <= self.index.serial {
            return Err(MeaisError::InvalidIndex(format!(
                "catalog serial {} does not advance current serial {}",
                index.serial, self.index.serial
            )));
        }
        self.index = index;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFolderView {
    pub schema: String,
    pub name: String,
    #[serde(default)]
    pub model_ids: Vec<String>,
}

impl ModelFolderView {
    pub fn new(name: impl Into<String>, model_ids: Vec<String>) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(MeaisError::InvalidDescriptor(
                "folder view name must not be empty".into(),
            ));
        }
        let mut unique = BTreeSet::new();
        for model_id in &model_ids {
            validate_model_id(model_id)?;
            unique.insert(model_id.clone());
        }
        Ok(Self {
            schema: VIEW_SCHEMA.into(),
            name,
            model_ids: unique.into_iter().collect(),
        })
    }

    fn validate(&self) -> Result<()> {
        if self.schema != VIEW_SCHEMA {
            return Err(MeaisError::InvalidDescriptor(format!(
                "unsupported folder view schema `{}`",
                self.schema
            )));
        }
        for model_id in &self.model_ids {
            validate_model_id(model_id)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct InstalledModel {
    pub root: PathBuf,
    pub descriptor: ModelDescriptor,
    pub views: Vec<ModelFolderView>,
}

#[derive(Debug, Clone)]
pub struct ModelStore {
    models_dir: PathBuf,
}

impl ModelStore {
    pub fn new(models_dir: impl Into<PathBuf>) -> Self {
        Self {
            models_dir: models_dir.into(),
        }
    }

    pub fn open(models_dir: impl Into<PathBuf>) -> Result<Self> {
        let store = Self::new(models_dir);
        fs::create_dir_all(&store.models_dir).map_err(|error| {
            MeaisError::io(format!("creating {}", store.models_dir.display()), error)
        })?;
        Ok(store)
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn set_models_dir(&mut self, models_dir: impl Into<PathBuf>) -> Result<()> {
        let models_dir = models_dir.into();
        fs::create_dir_all(&models_dir)
            .map_err(|error| MeaisError::io(format!("creating {}", models_dir.display()), error))?;
        self.models_dir = models_dir;
        Ok(())
    }

    pub fn list_installed(&self) -> Result<Vec<InstalledModel>> {
        if !self.models_dir.exists() {
            return Ok(Vec::new());
        }
        let mut installed = Vec::new();
        for entry in WalkDir::new(&self.models_dir)
            .follow_links(false)
            .into_iter()
            .filter_entry(|entry| entry.file_name() != ".git")
        {
            let entry = entry?;
            if !entry.file_type().is_file() || entry.file_name() != MODEL_DESCRIPTOR_FILE {
                continue;
            }
            let descriptor = match read_descriptor(entry.path()) {
                Ok(descriptor) => descriptor,
                Err(error) => {
                    tracing::warn!(
                        path = %entry.path().display(),
                        error = %error,
                        "skipping model folder with invalid meais-model.json"
                    );
                    continue;
                }
            };
            let root = entry
                .path()
                .parent()
                .expect("a descriptor path always has a parent")
                .to_path_buf();
            let views = match self.views_for_path(&root) {
                Ok(views) => views,
                Err(error) => {
                    tracing::warn!(
                        path = %root.display(),
                        error = %error,
                        "could not load model folder views; listing model without views"
                    );
                    Vec::new()
                }
            };
            installed.push(InstalledModel {
                root,
                descriptor,
                views,
            });
        }
        installed.sort_by(|left, right| left.descriptor.id.cmp(&right.descriptor.id));
        Ok(installed)
    }

    pub fn resolve_model_path(&self, model_id: &str) -> Result<PathBuf> {
        validate_model_id(model_id)?;
        let direct = self.models_dir.join(model_id);
        let direct_descriptor = direct.join(MODEL_DESCRIPTOR_FILE);
        if direct_descriptor.is_file() {
            let descriptor = read_descriptor(&direct_descriptor)?;
            if descriptor.id == model_id {
                return Ok(direct);
            }
        }
        Err(MeaisError::ModelNotFound(model_id.into()))
    }

    pub fn read_model(&self, model_id: &str) -> Result<ModelDescriptor> {
        read_descriptor(
            self.resolve_model_path(model_id)?
                .join(MODEL_DESCRIPTOR_FILE),
        )
    }

    pub fn remove_model(&self, model_id: &str) -> Result<()> {
        let root = self.resolve_model_path(model_id)?;
        if root == self.models_dir || !root.starts_with(&self.models_dir) {
            return Err(MeaisError::InvalidDescriptor(
                "refusing to remove a directory outside the model store".into(),
            ));
        }
        fs::remove_dir_all(&root)
            .map_err(|error| MeaisError::io(format!("removing {}", root.display()), error))?;
        self.remove_from_views(model_id)?;
        Ok(())
    }

    pub fn create_view(
        &self,
        view_id: &str,
        name: impl Into<String>,
        model_ids: Vec<String>,
    ) -> Result<PathBuf> {
        validate_model_id(view_id)?;
        let view = ModelFolderView::new(name, model_ids)?;
        let directory = self.models_dir.join(view_id);
        fs::create_dir_all(&directory)
            .map_err(|error| MeaisError::io(format!("creating {}", directory.display()), error))?;
        write_json(directory.join(VIEW_FILE), &view)?;
        Ok(directory)
    }

    pub fn list_views(&self) -> Result<Vec<(PathBuf, ModelFolderView)>> {
        if !self.models_dir.exists() {
            return Ok(Vec::new());
        }
        let mut views = Vec::new();
        for entry in WalkDir::new(&self.models_dir).follow_links(false) {
            let entry = entry?;
            if !entry.file_type().is_file() || entry.file_name() != VIEW_FILE {
                continue;
            }
            let view: ModelFolderView = read_json(entry.path())?;
            view.validate()?;
            views.push((
                entry
                    .path()
                    .parent()
                    .expect("a view path always has a parent")
                    .to_path_buf(),
                view,
            ));
        }
        views.sort_by(|left, right| left.0.cmp(&right.0));
        Ok(views)
    }

    pub fn add_to_view(&self, view_id: &str, model_id: &str) -> Result<()> {
        validate_model_id(view_id)?;
        validate_model_id(model_id)?;
        self.resolve_model_path(model_id)?;
        let marker = self.models_dir.join(view_id).join(VIEW_FILE);
        let mut view: ModelFolderView = read_json(&marker)?;
        view.validate()?;
        if !view.model_ids.iter().any(|item| item == model_id) {
            view.model_ids.push(model_id.into());
            view.model_ids.sort();
        }
        write_json(&marker, &view)
    }

    pub fn remove_from_view(&self, view_id: &str, model_id: &str) -> Result<()> {
        validate_model_id(view_id)?;
        validate_model_id(model_id)?;
        let marker = self.models_dir.join(view_id).join(VIEW_FILE);
        let mut view: ModelFolderView = read_json(&marker)?;
        view.model_ids.retain(|item| item != model_id);
        write_json(&marker, &view)
    }

    fn views_for_path(&self, model_root: &Path) -> Result<Vec<ModelFolderView>> {
        let mut views = Vec::new();
        for (directory, view) in self.list_views()? {
            if model_root.starts_with(directory)
                || view
                    .model_ids
                    .iter()
                    .any(|id| self.models_dir.join(id) == model_root)
            {
                views.push(view);
            }
        }
        Ok(views)
    }

    fn remove_from_views(&self, model_id: &str) -> Result<()> {
        for (_, mut view) in self.list_views()? {
            let original_len = view.model_ids.len();
            view.model_ids.retain(|item| item != model_id);
            if view.model_ids.len() != original_len {
                let marker = self.find_view_marker(&view)?;
                if let Some(marker) = marker {
                    write_json(&marker, &view)?;
                }
            }
        }
        Ok(())
    }

    fn find_view_marker(&self, target: &ModelFolderView) -> Result<Option<PathBuf>> {
        for (directory, view) in self.list_views()? {
            if view.name == target.name && directory.starts_with(&self.models_dir) {
                return Ok(Some(directory.join(VIEW_FILE)));
            }
        }
        Ok(None)
    }
}

fn read_descriptor(path: impl AsRef<Path>) -> Result<ModelDescriptor> {
    let value: serde_json::Value = read_json(path)?;
    let descriptor: ModelDescriptor =
        serde_json::from_value(installed_descriptor_value(value)).map_err(MeaisError::from)?;
    descriptor.validate()?;
    Ok(descriptor)
}

/// Older installers copied the signed suite descriptor into the model folder.
/// Treat that on-disk metadata as a runtime descriptor without relaxing any
/// of the runtime validation, notably the model id and file path checks.
fn installed_descriptor_value(mut value: serde_json::Value) -> serde_json::Value {
    let Some(object) = value.as_object_mut() else {
        return value;
    };
    if !object.contains_key("display_name") || object.contains_key("name") {
        return value;
    }
    if let Some(name) = object.remove("display_name") {
        object.insert("name".into(), name);
    }
    object
        .entry("version")
        .or_insert_with(|| serde_json::Value::String("1".into()));
    if !object.contains_key("kind") {
        let task = object
            .get("task")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let kind = match task.as_str() {
            "text-to-image" | "image-to-image" => "diffusion",
            "text-to-speech" => "tts",
            "automatic-speech-recognition" => "asr",
            "text-generation" => "llm",
            task if task.contains("embedding") => "embedding",
            task if task.contains("upscal") => "upscaler",
            task if task.contains("video") => "video",
            task if task.contains("lora") => "lora",
            _ => "other",
        };
        object.insert("kind".into(), kind.into());
    }
    if let Some(files) = object
        .get_mut("files")
        .and_then(serde_json::Value::as_array_mut)
    {
        for file in files {
            let Some(file) = file.as_object_mut() else {
                continue;
            };
            if !file.contains_key("size_bytes") {
                if let Some(size) = file.remove("size") {
                    file.insert("size_bytes".into(), size);
                }
            }
        }
    }
    value
}

fn read_json<T: for<'de> Deserialize<'de>>(path: impl AsRef<Path>) -> Result<T> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
    serde_json::from_slice(&bytes).map_err(MeaisError::from)
}

fn write_json<T: Serialize>(path: impl AsRef<Path>, value: &T) -> Result<()> {
    let path = path.as_ref();
    let bytes = serde_json::to_vec_pretty(value)?;
    fs::write(path, bytes)
        .map_err(|error| MeaisError::io(format!("writing {}", path.display()), error))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::ModelStore;

    #[test]
    fn model_resolution_never_uses_another_variants_folder() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let store = ModelStore::new(directory.path());
        let other = directory.path().join("z-image-turbo");
        std::fs::create_dir_all(&other).expect("other variant");
        std::fs::write(
            other.join("meais-model.json"),
            serde_json::to_vec(&json!({
                "schema": "meais-model/1",
                "id": "z-image-turbo-bf16-16gb",
                "name": "Wrong variant folder",
                "version": "1",
                "kind": "diffusion",
                "license": {"spdx": "apache-2.0"},
                "files": [{
                    "path": "weights.safetensors",
                    "sha256": "ab".repeat(32),
                    "size_bytes": 1
                }]
            }))
            .expect("descriptor"),
        )
        .expect("descriptor file");
        assert!(store.resolve_model_path("z-image-turbo-bf16-16gb").is_err());

        let direct = directory.path().join("z-image-turbo-bf16-16gb");
        std::fs::create_dir_all(&direct).expect("direct variant");
        std::fs::copy(
            other.join("meais-model.json"),
            direct.join("meais-model.json"),
        )
        .expect("direct descriptor");
        assert_eq!(
            store
                .resolve_model_path("z-image-turbo-bf16-16gb")
                .expect("direct model"),
            direct
        );
    }

    #[test]
    fn installed_descriptor_accepts_suite_layout_and_string_license() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let model = directory.path().join("z-image-turbo-bf16-16gb");
        std::fs::create_dir_all(&model).expect("model folder");
        std::fs::write(
            model.join("meais-model.json"),
            serde_json::to_vec_pretty(&json!({
                "schema": "meais-model/1",
                "id": "z-image-turbo-bf16-16gb",
                "display_name": "Z-Image Turbo BF16 (16 GB)",
                "task": "text-to-image",
                "license": "apache-2.0",
                "tier": {"min_vram_gib": 16, "recommended_vram_gib": 16, "gpu_min_cc": 80},
                "files": [{
                    "path": "transformer/weights.safetensors",
                    "sha256": "ab".repeat(32),
                    "size": 2507962544_u64
                }]
            }))
            .expect("suite descriptor json"),
        )
        .expect("write suite descriptor");

        let installed = ModelStore::new(directory.path())
            .list_installed()
            .expect("read suite-layout installed descriptor");
        assert_eq!(installed.len(), 1);
        assert_eq!(installed[0].descriptor.name, "Z-Image Turbo BF16 (16 GB)");
        assert_eq!(installed[0].descriptor.version, "1");
        assert_eq!(
            installed[0].descriptor.kind,
            crate::mdl::types::ModelKind::Diffusion
        );
        assert_eq!(installed[0].descriptor.license.spdx, "apache-2.0");
        assert_eq!(installed[0].descriptor.files[0].size_bytes, 2507962544);
    }

    #[test]
    fn installed_descriptor_keeps_structured_license_fields() {
        let descriptor: crate::mdl::types::LicenseInfo =
            serde_json::from_value(json!({"spdx": "Apache-2.0", "name": "Apache License 2.0"}))
                .expect("structured license");
        assert_eq!(descriptor.spdx, "Apache-2.0");
        assert_eq!(descriptor.name.as_deref(), Some("Apache License 2.0"));
    }

    #[test]
    fn list_installed_skips_corrupt_sibling_descriptors() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let store = ModelStore::new(directory.path());
        let good = directory.path().join("good-voice");
        std::fs::create_dir_all(&good).expect("good model folder");
        std::fs::write(
            good.join("meais-model.json"),
            serde_json::to_vec_pretty(&json!({
                "schema": "meais-model/1",
                "id": "good-voice",
                "name": "Good Voice",
                "version": "1.0.0",
                "kind": "lora",
                "license": {"spdx": "Apache-2.0"},
                "files": [{
                    "path": "adapter_model.safetensors",
                    "sha256": "ab".repeat(32),
                    "size_bytes": 128
                }]
            }))
            .expect("valid descriptor json"),
        )
        .expect("write valid descriptor");

        let partial = directory.path().join("legacy-partial");
        std::fs::create_dir_all(&partial).expect("partial folder");
        std::fs::write(
            partial.join("meais-model.json"),
            br#"{"schema":"meais-model/1","id":"legacy-partial"}"#,
        )
        .expect("write partial descriptor");

        let broken = directory.path().join("third-party-broken");
        std::fs::create_dir_all(&broken).expect("broken folder");
        std::fs::write(broken.join("meais-model.json"), b"{not valid json")
            .expect("write broken json");

        let installed = store.list_installed().expect("list installed models");
        assert_eq!(installed.len(), 1);
        assert_eq!(installed[0].descriptor.id, "good-voice");
        assert!(store.read_model("legacy-partial").is_err());
    }
}
