use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use ed25519_dalek::SigningKey;
use meais_core::mdl::types::validate_model_id;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::forge::lora_record::{verify_lora_file_hash, LoraRecord};
use crate::forge::safetensors::write_metadata;
use crate::forge::training::LoraTrainingMode;
use crate::{ImagesError, Result};

pub const ADULT_CONTENT_KEY: &str = "meais.lora.adult_content";
pub const TRIGGER_KEY: &str = "meais.subject.trigger";
pub const REAL_PERSON_KEY: &str = "meais.subject.real_person";
pub const REAL_PERSON_PERMISSION_KEY: &str =
    "meais.subject.real_person_permission_confirmed";
pub const LORA_BASE_KEY: &str = "meais.lora.base";
pub const LORA_TRAINING_MODE_KEY: &str = "meais.lora.training_mode";
pub const EXPORT_MANIFEST_SCHEMA: &str = "meais-forge-export/1";
pub const RESERVED_TOKENS: &[&str] = &[
    "safety",
    "minor",
    "minors",
    "age",
    "gate",
    "gates",
    "threshold",
    "thresholds",
    "nsfw",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraExportProject {
    pub name: String,
    pub base_model_id: String,
    pub subject_trigger: String,
    pub training_seed: u64,
    pub training_mode: LoraTrainingMode,
    pub adult_content: bool,
    pub real_person: bool,
    pub real_person_permission_confirmed: bool,
    pub signer_key_id: String,
}

impl LoraExportProject {
    pub fn new(
        name: impl Into<String>,
        base_model_id: impl Into<String>,
        subject_trigger: impl Into<String>,
        training_seed: u64,
    ) -> Self {
        Self {
            name: name.into(),
            base_model_id: base_model_id.into(),
            subject_trigger: subject_trigger.into(),
            training_seed,
            training_mode: LoraTrainingMode::New,
            adult_content: false,
            real_person: false,
            real_person_permission_confirmed: false,
            signer_key_id: "local-forge".into(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        let mut components = Path::new(&self.name).components();
        if self.name.is_empty()
            || !matches!(components.next(), Some(Component::Normal(_)))
            || components.next().is_some()
        {
            return Err(ImagesError::invalid_input(
                "LoRA export",
                "the export name must be a plain file name",
            ));
        }
        validate_model_id(&self.base_model_id)?;
        if self.subject_trigger.trim().is_empty() || self.signer_key_id.trim().is_empty() {
            return Err(ImagesError::invalid_input(
                "LoRA export",
                "the subject trigger and signer key identifier must be populated",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraExportManifest {
    pub schema: String,
    pub lora_file: PathBuf,
    pub record_file: PathBuf,
    pub lora_sha256: String,
    pub base_model_id: String,
    pub subject_trigger: String,
    pub training_seed: u64,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct LoraExport {
    pub lora_path: PathBuf,
    pub record_path: PathBuf,
    pub manifest_path: PathBuf,
    pub record: LoraRecord,
}

pub fn metadata(project: &LoraExportProject) -> BTreeMap<String, String> {
    BTreeMap::from([
        (
            ADULT_CONTENT_KEY.into(),
            project.adult_content.to_string(),
        ),
        (TRIGGER_KEY.into(), project.subject_trigger.clone()),
        (
            REAL_PERSON_KEY.into(),
            project.real_person.to_string(),
        ),
        (
            REAL_PERSON_PERMISSION_KEY.into(),
            project.real_person_permission_confirmed.to_string(),
        ),
        (LORA_BASE_KEY.into(), project.base_model_id.clone()),
        (
            LORA_TRAINING_MODE_KEY.into(),
            project.training_mode.as_str().into(),
        ),
    ])
}

pub fn export_lora(
    project: &LoraExportProject,
    checkpoint: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    signing_key: &SigningKey,
) -> Result<LoraExport> {
    project.validate()?;
    let checkpoint = checkpoint.as_ref();
    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir).map_err(|error| {
        ImagesError::io(format!("creating {}", output_dir.display()), error)
    })?;
    let lora_path = output_dir.join(&project.name).with_extension("safetensors");
    let export_metadata = metadata(project);
    write_metadata(checkpoint, &lora_path, export_metadata.clone())?;
    let lora_sha256 = file_sha256(&lora_path)?;
    let mut record = LoraRecord::unsigned(
        lora_sha256.clone(),
        project.base_model_id.clone(),
        project.subject_trigger.clone(),
        project.training_seed,
    );
    record.adult_content = project.adult_content;
    record.real_person = project.real_person;
    record.real_person_permission_confirmed = project.real_person_permission_confirmed;
    record.training_mode = Some(project.training_mode);
    record.sign(signing_key, project.signer_key_id.clone())?;
    record.verify(&signing_key.verifying_key())?;
    if !verify_lora_file_hash(&record, &lora_path)? {
        return Err(ImagesError::LoraRecord(
            "the exported LoRA hash changed before the record was written".into(),
        ));
    }
    let record_path = record.write_sidecar(&lora_path)?;
    let manifest_path = suffixed_path(&lora_path, ".manifest.json");
    let manifest = LoraExportManifest {
        schema: EXPORT_MANIFEST_SCHEMA.into(),
        lora_file: lora_path.clone(),
        record_file: record_path.clone(),
        lora_sha256,
        base_model_id: project.base_model_id.clone(),
        subject_trigger: project.subject_trigger.clone(),
        training_seed: project.training_seed,
        metadata: export_metadata,
    };
    atomic_write(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)?;
    Ok(LoraExport {
        lora_path,
        record_path,
        manifest_path,
        record,
    })
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .map_err(|error| ImagesError::io(format!("opening {}", path.display()), error))?;
    let mut digest = Sha256::new();
    std::io::copy(&mut file, &mut digest)
        .map_err(|error| ImagesError::io(format!("hashing {}", path.display()), error))?;
    Ok(hex::encode(digest.finalize()))
}

fn suffixed_path(path: &Path, suffix: &str) -> PathBuf {
    let mut name = OsString::from(path.as_os_str());
    name.push(suffix);
    PathBuf::from(name)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = suffixed_path(path, &format!(".{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| {
                ImagesError::io(format!("creating {}", temporary.display()), error)
            })?;
        file.write_all(bytes).map_err(|error| {
            ImagesError::io(format!("writing {}", temporary.display()), error)
        })?;
        file.sync_all().map_err(|error| {
            ImagesError::io(format!("syncing {}", temporary.display()), error)
        })?;
        drop(file);
        fs::rename(&temporary, path).map_err(|error| {
            ImagesError::io(format!("publishing {}", path.display()), error)
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use ed25519_dalek::SigningKey;
    use serde_json::json;

    use super::{export_lora, LoraExportManifest, LoraExportProject, EXPORT_MANIFEST_SCHEMA};
    use crate::forge::lora_record::verify_lora_file_hash;
    use crate::forge::safetensors::read_header;
    use crate::forge::training::LoraTrainingMode;

    fn checkpoint(path: &std::path::Path) {
        let header = serde_json::to_vec(&json!({
            "lora.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "__metadata__": {"trainer": "forge-test"}
        }))
        .expect("header JSON");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        std::fs::write(path, bytes).expect("checkpoint");
    }

    #[test]
    fn export_writes_metadata_signed_record_manifest_and_verified_hash() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("checkpoint.safetensors");
        checkpoint(&source);
        let mut project = LoraExportProject::new("portrait", "z-image", "person_token", 77);
        project.training_mode = LoraTrainingMode::MakeCensored;
        project.adult_content = true;
        project.real_person = true;
        project.real_person_permission_confirmed = true;
        let key = SigningKey::from_bytes(&[9_u8; 32]);
        let export = export_lora(&project, &source, directory.path().join("export"), &key)
            .expect("LoRA export");
        let parsed = read_header(&export.lora_path).expect("exported safetensors");
        assert_eq!(parsed.metadata["trainer"], "forge-test");
        assert_eq!(parsed.metadata["meais.lora.base"], "z-image");
        assert_eq!(parsed.metadata["meais.subject.trigger"], "person_token");
        assert_eq!(parsed.metadata["meais.lora.adult_content"], "true");
        assert_eq!(parsed.metadata["meais.lora.training_mode"], "make_censored");
        assert_eq!(
            export.record.training_mode,
            Some(LoraTrainingMode::MakeCensored)
        );
        export
            .record
            .verify(&key.verifying_key())
            .expect("record signature");
        assert!(verify_lora_file_hash(&export.record, &export.lora_path).expect("hash"));
        let manifest: LoraExportManifest = serde_json::from_slice(
            &std::fs::read(&export.manifest_path).expect("manifest bytes"),
        )
        .expect("manifest JSON");
        assert_eq!(manifest.schema, EXPORT_MANIFEST_SCHEMA);
        assert_eq!(manifest.lora_sha256, export.record.lora_sha256);
    }

    #[test]
    fn export_rejects_invalid_checkpoints_and_names() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("checkpoint.safetensors");
        std::fs::write(&source, b"not safetensors").expect("invalid checkpoint");
        let project = LoraExportProject::new("portrait", "z-image", "person_token", 1);
        assert!(export_lora(
            &project,
            &source,
            directory.path().join("export"),
            &SigningKey::from_bytes(&[1_u8; 32]),
        )
        .is_err());
        let invalid = LoraExportProject::new("../escape", "z-image", "person_token", 1);
        assert!(invalid.validate().is_err());
    }
}
