use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use chrono::{DateTime, Utc};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use meais_core::mdl::types::validate_model_id;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::forge::training::LoraTrainingMode;
use crate::{ImagesError, Result};

pub const LORA_RECORD_SCHEMA_V2: &str = "meais-lora-verify/2";
pub const LORA_RECORD_SCHEMA_V1: &str = "meais-lora-verify/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraRecord {
    pub record_id: Uuid,
    pub schema: String,
    pub created_at: DateTime<Utc>,
    pub lora_sha256: String,
    pub base_model_id: String,
    pub subject_trigger: String,
    #[serde(default)]
    pub adult_content: bool,
    #[serde(default)]
    pub real_person: bool,
    #[serde(default)]
    pub real_person_permission_confirmed: bool,
    #[serde(default)]
    pub training_seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_mode: Option<LoraTrainingMode>,
    #[serde(default)]
    pub signer_key_id: String,
    #[serde(default, alias = "signature")]
    pub signature_b64: String,
}

#[derive(Serialize)]
struct LoraRecordPayload<'a> {
    record_id: &'a Uuid,
    schema: &'a str,
    created_at: &'a DateTime<Utc>,
    lora_sha256: &'a str,
    base_model_id: &'a str,
    subject_trigger: &'a str,
    adult_content: bool,
    real_person: bool,
    real_person_permission_confirmed: bool,
    training_seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    training_mode: Option<LoraTrainingMode>,
    signer_key_id: &'a str,
}

impl LoraRecord {
    pub fn unsigned(
        lora_sha256: impl Into<String>,
        base_model_id: impl Into<String>,
        subject_trigger: impl Into<String>,
        training_seed: u64,
    ) -> Self {
        Self {
            record_id: Uuid::new_v4(),
            schema: LORA_RECORD_SCHEMA_V2.into(),
            created_at: Utc::now(),
            lora_sha256: lora_sha256.into(),
            base_model_id: base_model_id.into(),
            subject_trigger: subject_trigger.into(),
            adult_content: false,
            real_person: false,
            real_person_permission_confirmed: false,
            training_seed,
            training_mode: None,
            signer_key_id: String::new(),
            signature_b64: String::new(),
        }
    }

    fn payload(&self) -> LoraRecordPayload<'_> {
        LoraRecordPayload {
            record_id: &self.record_id,
            schema: &self.schema,
            created_at: &self.created_at,
            lora_sha256: &self.lora_sha256,
            base_model_id: &self.base_model_id,
            subject_trigger: &self.subject_trigger,
            adult_content: self.adult_content,
            real_person: self.real_person,
            real_person_permission_confirmed: self.real_person_permission_confirmed,
            training_seed: self.training_seed,
            training_mode: self.training_mode,
            signer_key_id: &self.signer_key_id,
        }
    }

    pub fn signing_bytes(&self) -> Result<Vec<u8>> {
        canonical_json_bytes(&serde_json::to_value(self.payload())?)
    }

    pub fn signing_digest(&self) -> Result<[u8; 32]> {
        Ok(Sha256::digest(self.signing_bytes()?).into())
    }

    pub fn sign(
        &mut self,
        signing_key: &SigningKey,
        signer_key_id: impl Into<String>,
    ) -> Result<()> {
        self.schema = LORA_RECORD_SCHEMA_V2.into();
        self.signer_key_id = signer_key_id.into();
        self.signature_b64.clear();
        self.validate_unsigned()?;
        let signature = signing_key.sign(&self.signing_digest()?);
        self.signature_b64 = STANDARD.encode(signature.to_bytes());
        Ok(())
    }

    pub fn verify(&self, verifying_key: &VerifyingKey) -> Result<()> {
        self.validate()?;
        let signature_bytes = STANDARD.decode(&self.signature_b64).map_err(|error| {
            ImagesError::Signature(format!("invalid base64 signature encoding: {error}"))
        })?;
        let signature = Signature::from_slice(&signature_bytes)
            .map_err(|error| ImagesError::Signature(error.to_string()))?;
        let digest = self.signing_digest()?;
        let hashed_result = verifying_key.verify_strict(&digest, &signature);
        if hashed_result.is_ok() {
            return Ok(());
        }
        if self.schema == LORA_RECORD_SCHEMA_V1 {
            return verifying_key
                .verify_strict(&self.signing_bytes()?, &signature)
                .map_err(|error| ImagesError::Signature(error.to_string()));
        }
        hashed_result.map_err(|error| ImagesError::Signature(error.to_string()))
    }

    pub fn sidecar_path(lora_path: impl AsRef<Path>) -> PathBuf {
        let lora_path = lora_path.as_ref();
        let mut path = OsString::from(lora_path.as_os_str());
        path.push(".lora.json");
        PathBuf::from(path)
    }

    pub fn write_sidecar(&self, lora_path: impl AsRef<Path>) -> Result<PathBuf> {
        let path = Self::sidecar_path(lora_path);
        self.write_to(&path)?;
        Ok(path)
    }

    pub fn read_sidecar(lora_path: impl AsRef<Path>) -> Result<Self> {
        Self::read_from(Self::sidecar_path(lora_path))
    }

    pub fn read_verified_sidecar(
        lora_path: impl AsRef<Path>,
        verifying_key: &VerifyingKey,
    ) -> Result<Self> {
        let record = Self::read_sidecar(lora_path)?;
        record.verify(verifying_key)?;
        Ok(record)
    }

    pub fn write_to(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| ImagesError::io(format!("creating {}", parent.display()), error))?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(path, bytes)
            .map_err(|error| ImagesError::io(format!("writing {}", path.display()), error))
    }

    pub fn read_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| ImagesError::io(format!("reading {}", path.display()), error))?;
        let record: Self = serde_json::from_slice(&bytes)?;
        record.validate()?;
        Ok(record)
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_unsigned()?;
        if self.signature_b64.trim().is_empty() {
            return Err(ImagesError::LoraRecord(
                "the signature must not be empty".into(),
            ));
        }
        if self.schema == LORA_RECORD_SCHEMA_V2 && self.signer_key_id.trim().is_empty() {
            return Err(ImagesError::LoraRecord(
                "the signer key identifier must not be empty".into(),
            ));
        }
        Ok(())
    }

    fn validate_unsigned(&self) -> Result<()> {
        if !matches!(
            self.schema.as_str(),
            LORA_RECORD_SCHEMA_V1 | LORA_RECORD_SCHEMA_V2
        ) {
            return Err(ImagesError::LoraRecord(format!(
                "unsupported schema `{}`",
                self.schema
            )));
        }
        if self.record_id.is_nil() || self.subject_trigger.trim().is_empty() {
            return Err(ImagesError::LoraRecord(
                "record ID and subject trigger must be populated".into(),
            ));
        }
        validate_model_id(&self.base_model_id)?;
        if self.lora_sha256.len() != 64
            || !self
                .lora_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(ImagesError::LoraRecord(
                "the LoRA SHA-256 digest must contain 64 hexadecimal characters".into(),
            ));
        }
        Ok(())
    }
}

pub fn verify_lora_file_hash(record: &LoraRecord, lora_path: impl AsRef<Path>) -> Result<bool> {
    let lora_path = lora_path.as_ref();
    let bytes = fs::read(lora_path)
        .map_err(|error| ImagesError::io(format!("reading {}", lora_path.display()), error))?;
    Ok(hex::encode(Sha256::digest(bytes)).eq_ignore_ascii_case(&record.lora_sha256))
}

fn canonical_json_bytes(value: &Value) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    write_canonical_json(value, &mut output)?;
    Ok(output)
}

fn write_canonical_json(value: &Value, output: &mut Vec<u8>) -> Result<()> {
    match value {
        Value::Object(object) => {
            let sorted: BTreeMap<_, _> = object.iter().collect();
            output.push(b'{');
            for (index, (key, value)) in sorted.into_iter().enumerate() {
                if index > 0 {
                    output.push(b',');
                }
                output.extend(serde_json::to_vec(key)?);
                output.push(b':');
                write_canonical_json(value, output)?;
            }
            output.push(b'}');
        }
        Value::Array(array) => {
            output.push(b'[');
            for (index, value) in array.iter().enumerate() {
                if index > 0 {
                    output.push(b',');
                }
                write_canonical_json(value, output)?;
            }
            output.push(b']');
        }
        _ => output.extend(serde_json::to_vec(value)?),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ed25519_dalek::{Signer, SigningKey};
    use serde_json::json;

    use super::{
        canonical_json_bytes, verify_lora_file_hash, LoraRecord, LORA_RECORD_SCHEMA_V1,
    };
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine;
    use sha2::{Digest, Sha256};

    fn signing_key() -> SigningKey {
        SigningKey::from_bytes(&[7_u8; 32])
    }

    fn record() -> LoraRecord {
        LoraRecord::unsigned(
            "a".repeat(64),
            "z-image-turbo-fp8",
            "subject_token",
            12345,
        )
    }

    #[test]
    fn canonical_json_sorts_object_keys() {
        let bytes = canonical_json_bytes(&json!({"b": 1, "a": {"d": 2, "c": 3}}))
            .expect("canonical JSON");
        assert_eq!(
            String::from_utf8(bytes).expect("UTF-8"),
            "{\"a\":{\"c\":3,\"d\":2},\"b\":1}"
        );
    }

    #[test]
    fn signed_records_verify_and_detect_changes() {
        let key = signing_key();
        let mut record = record();
        record.adult_content = true;
        record.sign(&key, "local-signing-key").expect("sign record");
        record
            .verify(&key.verifying_key())
            .expect("verify record");
        record.subject_trigger.push_str("_changed");
        assert!(record.verify(&key.verifying_key()).is_err());
    }

    #[test]
    fn sidecars_round_trip_and_check_file_hashes() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let lora_path = directory.path().join("subject.safetensors");
        std::fs::write(&lora_path, b"weights").expect("test weights");
        let mut record = LoraRecord::unsigned(
            hex::encode(Sha256::digest(b"weights")),
            "z-image-turbo-fp8",
            "subject_token",
            7,
        );
        record
            .sign(&signing_key(), "local-signing-key")
            .expect("sign record");
        let sidecar = record.write_sidecar(&lora_path).expect("write sidecar");
        assert!(sidecar.is_file());
        let loaded = LoraRecord::read_verified_sidecar(
            &lora_path,
            &signing_key().verifying_key(),
        )
        .expect("read verified sidecar");
        assert_eq!(loaded.record_id, record.record_id);
        assert!(verify_lora_file_hash(&loaded, &lora_path).expect("hash check"));
    }

    #[test]
    fn version_one_records_remain_readable_and_verifiable() {
        let key = signing_key();
        let mut legacy = record();
        legacy.schema = LORA_RECORD_SCHEMA_V1.into();
        legacy.signer_key_id.clear();
        let signature = key.sign(&legacy.signing_bytes().expect("legacy payload"));
        legacy.signature_b64 = STANDARD.encode(signature.to_bytes());
        legacy
            .verify(&key.verifying_key())
            .expect("legacy direct-payload signature");

        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("legacy.json");
        std::fs::write(&path, serde_json::to_vec(&legacy).expect("legacy JSON"))
            .expect("write legacy record");
        let loaded = LoraRecord::read_from(path).expect("read legacy record");
        assert_eq!(loaded.schema, LORA_RECORD_SCHEMA_V1);
    }
}
