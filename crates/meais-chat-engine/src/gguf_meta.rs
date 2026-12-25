use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use thiserror::Error;

const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 1_000_000;
const MAX_DEPTH: usize = 32;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error while reading GGUF metadata: {0}")]
    Io(#[from] io::Error),
    #[error("unexpected end of GGUF metadata")]
    UnexpectedEof,
    #[error("the file is not a GGUF file")]
    BadMagic,
    #[error("GGUF version {0} is too old")]
    UnsupportedVersion(u32),
    #[error("GGUF string is unreasonably long")]
    StringTooLong,
    #[error("GGUF array is unreasonably long")]
    ArrayTooLong,
    #[error("GGUF metadata is nested too deeply")]
    TooDeep,
    #[error("unknown GGUF type {0}")]
    UnknownType(u32),
    #[error("GGUF metadata size does not fit this platform")]
    SizeOverflow,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    String(String),
}

impl GgufValue {
    pub fn as_count(&self) -> usize {
        match self {
            Self::Unsigned(value) => usize::try_from(*value).unwrap_or(0),
            Self::Signed(value) => usize::try_from(*value).unwrap_or(0),
            Self::Float(value) if value.is_finite() && *value >= 0.0 => *value as usize,
            Self::String(value) => value.parse().unwrap_or(0),
            _ => 0,
        }
    }
}

pub fn read_planner_fields(
    path: impl AsRef<Path>,
) -> Result<BTreeMap<String, GgufValue>, GgufError> {
    let file = File::open(path)?;
    read_planner_fields_from(file)
}

pub fn read_planner_fields_from(
    reader: impl Read,
) -> Result<BTreeMap<String, GgufValue>, GgufError> {
    let mut reader = GgufReader { inner: reader };
    if reader.bytes(4)? != b"GGUF" {
        return Err(GgufError::BadMagic);
    }
    let version = reader.u32()?;
    if version < 2 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let _tensor_count = reader.u64()?;
    let pairs = reader.u64()?;
    if pairs > MAX_ARRAY_ITEMS {
        return Err(GgufError::ArrayTooLong);
    }
    let mut fields = BTreeMap::new();
    for _ in 0..pairs {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        if is_planner_field(&key) && value_type != GgufType::Array as u32 {
            fields.insert(key, reader.value(value_type, 0)?);
        } else {
            reader.skip(value_type, 0)?;
        }
    }
    Ok(fields)
}

pub fn block_and_experts(path: impl AsRef<Path>) -> (usize, usize) {
    let Ok(fields) = read_planner_fields(path) else {
        return (0, 0);
    };
    block_and_experts_from_fields(&fields)
}

pub fn architecture_from_fields(fields: &BTreeMap<String, GgufValue>) -> &str {
    match fields.get("general.architecture") {
        Some(GgufValue::String(value)) => value.as_str(),
        _ => "",
    }
}

pub fn block_and_experts_from_fields(fields: &BTreeMap<String, GgufValue>) -> (usize, usize) {
    let architecture = architecture_from_fields(fields);
    let block = fields
        .get(&format!("{architecture}.block_count"))
        .or_else(|| fields.get("block_count"))
        .map(GgufValue::as_count)
        .unwrap_or(0);
    let experts = fields
        .get(&format!("{architecture}.expert_count"))
        .or_else(|| fields.get("expert_count"))
        .map(GgufValue::as_count)
        .unwrap_or(0);
    (block, experts)
}

fn is_planner_field(key: &str) -> bool {
    key == "general.architecture"
        || ["block_count", "expert_count", "embedding_length"]
            .iter()
            .any(|suffix| key == *suffix || key.ends_with(&format!(".{suffix}")))
}

#[repr(u32)]
enum GgufType {
    Bool = 7,
    String = 8,
    Array = 9,
}

struct GgufReader<R> {
    inner: R,
}

impl<R: Read> GgufReader<R> {
    fn bytes(&mut self, size: usize) -> Result<Vec<u8>, GgufError> {
        let mut bytes = vec![0; size];
        self.inner
            .read_exact(&mut bytes)
            .map_err(|error| match error.kind() {
                io::ErrorKind::UnexpectedEof => GgufError::UnexpectedEof,
                _ => GgufError::Io(error),
            })?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(
            self.bytes(4)?
                .try_into()
                .map_err(|_| GgufError::UnexpectedEof)?,
        ))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(
            self.bytes(8)?
                .try_into()
                .map_err(|_| GgufError::UnexpectedEof)?,
        ))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let length = self.u64()?;
        if length > MAX_STRING_BYTES {
            return Err(GgufError::StringTooLong);
        }
        let length = usize::try_from(length).map_err(|_| GgufError::SizeOverflow)?;
        Ok(String::from_utf8_lossy(&self.bytes(length)?).into_owned())
    }

    fn skip(&mut self, value_type: u32, depth: usize) -> Result<(), GgufError> {
        if depth > MAX_DEPTH {
            return Err(GgufError::TooDeep);
        }
        if value_type == GgufType::String as u32 {
            let length = self.u64()?;
            if length > MAX_STRING_BYTES {
                return Err(GgufError::StringTooLong);
            }
            let length = usize::try_from(length).map_err(|_| GgufError::SizeOverflow)?;
            self.bytes(length)?;
            return Ok(());
        }
        if value_type == GgufType::Array as u32 {
            let item_type = self.u32()?;
            let count = self.u64()?;
            if count > MAX_ARRAY_ITEMS {
                return Err(GgufError::ArrayTooLong);
            }
            for _ in 0..count {
                self.skip(item_type, depth + 1)?;
            }
            return Ok(());
        }
        self.bytes(scalar_size(value_type).ok_or(GgufError::UnknownType(value_type))?)?;
        Ok(())
    }

    fn value(&mut self, value_type: u32, depth: usize) -> Result<GgufValue, GgufError> {
        if value_type == GgufType::String as u32 {
            return self.string().map(GgufValue::String);
        }
        if value_type == GgufType::Bool as u32 {
            return Ok(GgufValue::Bool(self.bytes(1)?[0] != 0));
        }
        if value_type == GgufType::Array as u32 {
            self.skip(value_type, depth)?;
            return Err(GgufError::UnknownType(value_type));
        }
        let bytes =
            self.bytes(scalar_size(value_type).ok_or(GgufError::UnknownType(value_type))?)?;
        let value = match value_type {
            0 => GgufValue::Unsigned(u64::from(bytes[0])),
            1 => GgufValue::Signed(i64::from(bytes[0] as i8)),
            2 => GgufValue::Unsigned(u64::from(u16::from_le_bytes([bytes[0], bytes[1]]))),
            3 => GgufValue::Signed(i64::from(i16::from_le_bytes([bytes[0], bytes[1]]))),
            4 => GgufValue::Unsigned(u64::from(u32::from_le_bytes(
                bytes.try_into().map_err(|_| GgufError::UnexpectedEof)?,
            ))),
            5 => GgufValue::Signed(i64::from(i32::from_le_bytes(
                bytes.try_into().map_err(|_| GgufError::UnexpectedEof)?,
            ))),
            6 => GgufValue::Float(f64::from(f32::from_le_bytes(
                bytes.try_into().map_err(|_| GgufError::UnexpectedEof)?,
            ))),
            10 => GgufValue::Unsigned(u64::from_le_bytes(
                bytes.try_into().map_err(|_| GgufError::UnexpectedEof)?,
            )),
            11 => GgufValue::Signed(i64::from_le_bytes(
                bytes.try_into().map_err(|_| GgufError::UnexpectedEof)?,
            )),
            12 => GgufValue::Float(f64::from_le_bytes(
                bytes.try_into().map_err(|_| GgufError::UnexpectedEof)?,
            )),
            other => return Err(GgufError::UnknownType(other)),
        };
        Ok(value)
    }
}

fn scalar_size(value_type: u32) -> Option<usize> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(value: &str) -> Vec<u8> {
        let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(value.as_bytes());
        bytes
    }

    #[test]
    fn reads_architecture_blocks_and_experts() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&3_u64.to_le_bytes());
        bytes.extend(string("general.architecture"));
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        bytes.extend(string("llama"));
        bytes.extend(string("llama.block_count"));
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&32_u32.to_le_bytes());
        bytes.extend(string("llama.expert_count"));
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        let fields = read_planner_fields_from(bytes.as_slice()).expect("valid metadata");
        assert_eq!(block_and_experts_from_fields(&fields), (32, 8));
    }

    #[test]
    fn rejects_truncation_and_bad_magic() {
        assert!(matches!(
            read_planner_fields_from(b"NOPE".as_slice()),
            Err(GgufError::BadMagic)
        ));
        assert!(matches!(
            read_planner_fields_from(b"GGUF\x03".as_slice()),
            Err(GgufError::UnexpectedEof)
        ));
    }
}
