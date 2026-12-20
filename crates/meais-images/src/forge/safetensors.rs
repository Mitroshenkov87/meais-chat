use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ImagesError, Result};

const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_offsets: [u64; 2],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub metadata: BTreeMap<String, String>,
    pub header_len: u64,
    pub file_len: u64,
}

impl SafetensorsHeader {
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    pub fn data_start(&self) -> u64 {
        8 + self.header_len
    }
}

pub fn read_header(path: impl AsRef<Path>) -> Result<SafetensorsHeader> {
    let path = path.as_ref();
    let mut file = File::open(path)
        .map_err(|error| ImagesError::io(format!("opening {}", path.display()), error))?;
    let file_len = file
        .metadata()
        .map_err(|error| ImagesError::io(format!("reading {}", path.display()), error))?
        .len();
    let mut length_bytes = [0_u8; 8];
    file.read_exact(&mut length_bytes).map_err(|error| {
        ImagesError::io(format!("reading the header of {}", path.display()), error)
    })?;
    let header_len = u64::from_le_bytes(length_bytes);
    validate_header_len(header_len, file_len)?;
    let mut header_bytes = vec![0_u8; header_len as usize];
    file.read_exact(&mut header_bytes).map_err(|error| {
        ImagesError::io(format!("reading the header of {}", path.display()), error)
    })?;
    parse_header(&header_bytes, header_len, file_len)
}

pub fn read_header_bytes(bytes: &[u8]) -> Result<SafetensorsHeader> {
    if bytes.len() < 8 {
        return Err(ImagesError::invalid_input(
            "safetensors header",
            "the file is shorter than its eight-byte length prefix",
        ));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().map_err(|_| {
        ImagesError::invalid_input("safetensors header", "invalid length prefix")
    })?);
    let file_len = bytes.len() as u64;
    validate_header_len(header_len, file_len)?;
    let end = 8 + header_len as usize;
    parse_header(&bytes[8..end], header_len, file_len)
}

fn parse_header(
    header_bytes: &[u8],
    header_len: u64,
    file_len: u64,
) -> Result<SafetensorsHeader> {
    let root: Value = serde_json::from_slice(header_bytes)?;
    let object = root.as_object().ok_or_else(|| {
        ImagesError::invalid_input("safetensors header", "the JSON root must be an object")
    })?;
    let metadata = match object.get("__metadata__") {
        None => BTreeMap::new(),
        Some(value) => {
            let values = value.as_object().ok_or_else(|| {
                ImagesError::invalid_input(
                    "safetensors metadata",
                    "__metadata__ must be an object",
                )
            })?;
            let mut metadata = BTreeMap::new();
            for (key, value) in values {
                let value = value.as_str().ok_or_else(|| {
                    ImagesError::invalid_input(
                        "safetensors metadata",
                        format!("metadata value `{key}` must be a string"),
                    )
                })?;
                metadata.insert(key.clone(), value.to_owned());
            }
            metadata
        }
    };
    let data_start = 8_u64.checked_add(header_len).ok_or_else(|| {
        ImagesError::invalid_input("safetensors header", "the data offset overflowed")
    })?;
    let mut tensors = BTreeMap::new();
    for (name, value) in object {
        if name == "__metadata__" {
            continue;
        }
        let tensor: TensorInfo = serde_json::from_value(value.clone()).map_err(|error| {
            ImagesError::invalid_input(
                "safetensors tensor",
                format!("invalid tensor `{name}`: {error}"),
            )
        })?;
        let [start, end] = tensor.data_offsets;
        let valid = start <= end
            && data_start.checked_add(end).is_some_and(|end| end <= file_len)
            && data_start.checked_add(start).is_some_and(|start| start <= file_len);
        if !valid {
            return Err(ImagesError::invalid_input(
                "safetensors tensor",
                format!("tensor `{name}` has data offsets outside the file"),
            ));
        }
        tensors.insert(name.clone(), tensor);
    }
    Ok(SafetensorsHeader {
        tensors,
        metadata,
        header_len,
        file_len,
    })
}

fn validate_header_len(header_len: u64, file_len: u64) -> Result<()> {
    if header_len > MAX_HEADER_BYTES
        || header_len == 0
        || 8_u64
            .checked_add(header_len)
            .is_none_or(|header_end| header_end > file_len)
    {
        return Err(ImagesError::invalid_input(
            "safetensors header",
            "the header length is invalid or exceeds the file size",
        ));
    }
    Ok(())
}

pub fn write_metadata(
    source: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    extra: BTreeMap<String, String>,
) -> Result<()> {
    let source = source.as_ref();
    let destination = destination.as_ref();
    let parsed = read_header(source)?;
    let header_len = parsed.header_len as usize;
    let mut file = File::open(source)
        .map_err(|error| ImagesError::io(format!("opening {}", source.display()), error))?;
    let mut header_bytes = vec![0_u8; header_len];
    file.seek(SeekFrom::Start(8)).map_err(|error| {
        ImagesError::io(format!("seeking in {}", source.display()), error)
    })?;
    file.read_exact(&mut header_bytes).map_err(|error| {
        ImagesError::io(format!("reading {}", source.display()), error)
    })?;
    let mut root: Value = serde_json::from_slice(&header_bytes)?;
    let object = root.as_object_mut().ok_or_else(|| {
        ImagesError::invalid_input("safetensors header", "the JSON root must be an object")
    })?;
    let data_start = parsed.data_start();
    let mut metadata = parsed.metadata;
    metadata.extend(extra);
    object.insert(
        "__metadata__".into(),
        serde_json::to_value(metadata).expect("string metadata always serializes"),
    );
    let mut new_header = serde_json::to_vec(&root)?;
    let padding = (8 - new_header.len() % 8) % 8;
    new_header.resize(new_header.len() + padding, b' ');
    let new_len = u64::try_from(new_header.len()).map_err(|_| {
        ImagesError::invalid_input("safetensors header", "the rewritten header is too large")
    })?;
    if new_len > MAX_HEADER_BYTES {
        return Err(ImagesError::invalid_input(
            "safetensors header",
            "the rewritten header exceeds the size limit",
        ));
    }

    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            ImagesError::io(format!("creating {}", parent.display()), error)
        })?;
    }
    let temporary = temporary_path(destination);
    let result = (|| -> Result<()> {
        let mut output = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| {
                ImagesError::io(format!("creating {}", temporary.display()), error)
            })?;
        output.write_all(&new_len.to_le_bytes()).map_err(|error| {
            ImagesError::io(format!("writing {}", temporary.display()), error)
        })?;
        output.write_all(&new_header).map_err(|error| {
            ImagesError::io(format!("writing {}", temporary.display()), error)
        })?;
        file.seek(SeekFrom::Start(data_start)).map_err(|error| {
            ImagesError::io(format!("seeking in {}", source.display()), error)
        })?;
        std::io::copy(&mut file, &mut output).map_err(|error| {
            ImagesError::io(format!("copying tensor data to {}", temporary.display()), error)
        })?;
        output.sync_all().map_err(|error| {
            ImagesError::io(format!("syncing {}", temporary.display()), error)
        })?;
        drop(output);
        fs::rename(&temporary, destination).map_err(|error| {
            ImagesError::io(format!("publishing {}", destination.display()), error)
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

fn temporary_path(destination: &Path) -> PathBuf {
    let file_name = destination
        .file_name()
        .unwrap_or_else(|| "model.safetensors".as_ref())
        .to_string_lossy();
    destination.with_file_name(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    use serde_json::json;

    use super::{read_header, read_header_bytes, write_metadata};

    fn fixture() -> Vec<u8> {
        let header = serde_json::to_vec(&json!({
            "weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "__metadata__": {"keep": "original", "replace": "old"}
        }))
        .expect("header JSON");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        bytes
    }

    #[test]
    fn reads_tensors_metadata_and_validated_offsets() {
        let parsed = read_header_bytes(&fixture()).expect("valid safetensors");
        assert_eq!(parsed.tensor_names(), vec!["weight"]);
        assert_eq!(parsed.tensors["weight"].shape, vec![2]);
        assert_eq!(parsed.metadata["keep"], "original");
        assert_eq!(parsed.data_start() as usize, fixture().len() - 8);

        let mut invalid = fixture();
        let header = serde_json::to_vec(&json!({
            "weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 9]}
        }))
        .expect("header JSON");
        invalid.truncate(8);
        invalid.splice(..8, (header.len() as u64).to_le_bytes());
        invalid.extend_from_slice(&header);
        invalid.extend_from_slice(&[0; 8]);
        assert!(read_header_bytes(&invalid).is_err());
    }

    #[test]
    fn metadata_rewrite_preserves_weights_and_existing_keys() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.safetensors");
        let destination = directory.path().join("output.safetensors");
        fs::write(&source, fixture()).expect("fixture");
        write_metadata(
            &source,
            &destination,
            BTreeMap::from([
                ("replace".into(), "new".into()),
                ("meais.lora.base".into(), "z-image".into()),
            ]),
        )
        .expect("metadata rewrite");
        let original = read_header(&source).expect("source header");
        let rewritten = read_header(&destination).expect("rewritten header");
        assert_eq!(rewritten.header_len % 8, 0);
        assert_eq!(rewritten.metadata["keep"], "original");
        assert_eq!(rewritten.metadata["replace"], "new");
        assert_eq!(rewritten.metadata["meais.lora.base"], "z-image");
        assert_eq!(original.tensors, rewritten.tensors);
        let source_bytes = fs::read(&source).expect("source bytes");
        let output_bytes = fs::read(&destination).expect("output bytes");
        assert_eq!(
            &output_bytes[rewritten.data_start() as usize..],
            &source_bytes[original.data_start() as usize..]
        );
    }

    #[test]
    fn in_place_rewrite_is_atomic_and_readable() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("model.safetensors");
        fs::write(&path, fixture()).expect("fixture");
        write_metadata(
            &path,
            &path,
            BTreeMap::from([("meais.subject.trigger".into(), "subject".into())]),
        )
        .expect("in-place rewrite");
        let parsed = read_header(path).expect("rewritten header");
        assert_eq!(parsed.metadata["meais.subject.trigger"], "subject");
    }
}
