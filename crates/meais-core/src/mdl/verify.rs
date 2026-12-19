use std::fs;
use std::path::Path;

use ed25519_dalek::VerifyingKey;

use crate::{MeaisError, Result};

use super::types::SignedIndex;

pub fn verify_signed_index(index: &SignedIndex) -> Result<()> {
    index.verify()
}

pub fn read_verified_index(path: impl AsRef<Path>) -> Result<SignedIndex> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
    let index: SignedIndex = serde_json::from_slice(&bytes)?;
    index.verify()?;
    Ok(index)
}

pub fn read_verified_index_with_key(
    path: impl AsRef<Path>,
    verifying_key: &VerifyingKey,
) -> Result<SignedIndex> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
    let index: SignedIndex = serde_json::from_slice(&bytes)?;
    index.verify_with_key(verifying_key)?;
    Ok(index)
}
