use std::path::{Path, PathBuf};

use meais_core::mdl::ModelStore;

use crate::forge::LoraTrainingConfig;

pub const ZIMAGE_TURBO_TRAINING_ADAPTER_ID: &str = "zimage-turbo-training-adapter";
pub const ZIMAGE_TURBO_TRAINING_ADAPTER_FILE: &str = "zimage_turbo_training_adapter_v2.safetensors";

/// Resolve the adapter from a local model descriptor, without any network access.
pub fn resolve_zimage_turbo_training_adapter(models_dir: impl AsRef<Path>) -> Option<PathBuf> {
    let store = ModelStore::new(models_dir.as_ref().to_path_buf());
    let descriptor = store.read_model(ZIMAGE_TURBO_TRAINING_ADAPTER_ID).ok()?;
    let root = store
        .resolve_model_path(ZIMAGE_TURBO_TRAINING_ADAPTER_ID)
        .ok()?;
    descriptor
        .files
        .iter()
        .filter(|file| file.required)
        .map(|file| root.join(&file.path))
        .find(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| {
                        extension.eq_ignore_ascii_case("safetensors")
                            || extension.eq_ignore_ascii_case("bin")
                    })
        })
}

/// Attach Ostris only to Z-Image-Turbo, preserving a manually configured path.
pub fn apply_automatic_training_adapter(
    config: &mut LoraTrainingConfig,
    models_dir: &Path,
) -> bool {
    if config.training_adapter_path.is_some() {
        return false;
    }
    let model_id = config.base_model.model_id();
    if model_id != "z-image-turbo" && !model_id.starts_with("z-image-turbo-") {
        return false;
    }
    if let Some(adapter) = resolve_zimage_turbo_training_adapter(models_dir) {
        config.training_adapter_path = Some(adapter);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use meais_core::mdl::{LicenseInfo, ModelDescriptor, ModelFile, ModelKind};
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn attaches_installed_turbo_adapter_and_serializes_its_path() {
        let home = tempdir().expect("tempdir");
        let models = home.path().join("models");
        let root = models.join(ZIMAGE_TURBO_TRAINING_ADAPTER_ID);
        fs::create_dir_all(&root).expect("model root");
        let adapter = root.join(ZIMAGE_TURBO_TRAINING_ADAPTER_FILE);
        fs::write(&adapter, b"local adapter test fixture").expect("adapter fixture");
        let descriptor = ModelDescriptor {
            schema: meais_core::mdl::types::MODEL_SCHEMA.into(),
            id: ZIMAGE_TURBO_TRAINING_ADAPTER_ID.into(),
            name: "Ostris Z-Image-Turbo training adapter v2".into(),
            version: "2.0.0".into(),
            description: Some("Local adapter used by Z-Image-Turbo LoRA training".into()),
            kind: ModelKind::Lora,
            license: LicenseInfo {
                spdx: "Apache-2.0".into(),
                name: None,
                url: None,
            },
            files: vec![ModelFile {
                path: ZIMAGE_TURBO_TRAINING_ADAPTER_FILE.into(),
                sha256: "20a541d3e016ab8de0da076321b48b6cd9b3ffd072d9df830a068220ab2265f6".into(),
                size_bytes: 340194488,
                media_type: Some("application/x-safetensors".into()),
                required: true,
            }],
            tags: Vec::new(),
            metadata: Default::default(),
        };
        fs::write(
            root.join(meais_core::mdl::types::MODEL_DESCRIPTOR_FILE),
            serde_json::to_vec(&descriptor).expect("descriptor"),
        )
        .expect("write descriptor");
        let mut config = LoraTrainingConfig::default();
        assert!(apply_automatic_training_adapter(&mut config, &models));
        assert_eq!(config.training_adapter_path, Some(adapter));
        assert!(
            serde_json::to_value(config).expect("training config")["training_adapter_path"]
                .as_str()
                .is_some()
        );
    }

    #[test]
    fn preserves_manual_path_and_does_not_attach_to_other_models() {
        let home = tempdir().expect("tempdir");
        let manual = home.path().join("manual.safetensors");
        let mut config = LoraTrainingConfig {
            training_adapter_path: Some(manual.clone()),
            ..Default::default()
        };
        assert!(!apply_automatic_training_adapter(&mut config, home.path()));
        assert_eq!(config.training_adapter_path, Some(manual));
        config.training_adapter_path = None;
        assert!(!apply_automatic_training_adapter(&mut config, home.path()));
        assert!(serde_json::to_value(config)
            .expect("training config")
            .get("training_adapter_path")
            .is_none());
    }

    #[test]
    fn missing_adapter_and_other_models_leave_payload_unchanged() {
        let home = tempdir().expect("tempdir");
        let mut config = LoraTrainingConfig::default();
        assert!(!apply_automatic_training_adapter(&mut config, home.path()));
        assert!(serde_json::to_value(&config)
            .expect("training config")
            .get("training_adapter_path")
            .is_none());
        config.base_model =
            crate::forge::BaseModelKind::custom("different-image-model").expect("base model");
        assert!(!apply_automatic_training_adapter(&mut config, home.path()));
        assert!(config.training_adapter_path.is_none());
    }
}
