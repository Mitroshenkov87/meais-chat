use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{MeaisError, Result};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxRuntime {
    pub version: String,
    pub max_opset: u32,
    pub provider: String,
}

impl OnnxRuntime {
    pub fn new(
        version: impl Into<String>,
        max_opset: u32,
        provider: impl Into<String>,
    ) -> Self {
        Self {
            version: version.into(),
            max_opset,
            provider: provider.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxPrebuilt {
    pub path: PathBuf,
    pub onnxruntime: String,
    pub opset: Option<u32>,
    pub provider: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl OnnxPrebuilt {
    pub fn new(path: impl Into<PathBuf>, onnxruntime: impl Into<String>, opset: u32) -> Self {
        Self {
            path: path.into(),
            onnxruntime: onnxruntime.into(),
            opset: Some(opset),
            provider: None,
            metadata: BTreeMap::new(),
        }
    }

    pub fn artifact_opset(&self) -> Option<u32> {
        self.opset
            .or_else(|| {
                self.metadata
                    .get("opset")
                    .and_then(|value| value.trim().parse().ok())
            })
            .or_else(|| parse_opset_from_name(&self.path))
    }
}

pub fn parse_opset_from_name(path: impl AsRef<Path>) -> Option<u32> {
    let name = path
        .as_ref()
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let bytes = name.as_bytes();
    let mut position = 0_usize;
    while let Some(found) = name[position..].find("opset") {
        let start = position + found + "opset".len();
        let mut digits = start;
        while digits < bytes.len() && matches!(bytes[digits], b'-' | b'_' | b'.') {
            digits += 1;
        }
        let end = bytes[digits..]
            .iter()
            .position(|byte| !byte.is_ascii_digit())
            .map(|offset| digits + offset)
            .unwrap_or(bytes.len());
        if end > digits {
            if let Ok(opset) = name[digits..end].parse() {
                return Some(opset);
            }
        }
        position = start;
        if position >= name.len() {
            break;
        }
    }
    None
}

pub fn select_prebuilt<'a>(
    artifacts: &'a [OnnxPrebuilt],
    runtime: &OnnxRuntime,
) -> Result<Option<&'a OnnxPrebuilt>> {
    let mut matching = Vec::new();
    for artifact in artifacts {
        let provider_matches = artifact.provider.as_deref().is_none_or(|provider| {
            provider.is_empty() || provider.eq_ignore_ascii_case(&runtime.provider)
        });
        if !provider_matches || !version_matches(&runtime.version, &artifact.onnxruntime)? {
            continue;
        }
        let Some(opset) = artifact.artifact_opset() else {
            continue;
        };
        if opset <= runtime.max_opset {
            matching.push((opset, artifact));
        }
    }
    matching.sort_by(|(left_opset, left), (right_opset, right)| {
        right_opset
            .cmp(left_opset)
            .then_with(|| left.path.cmp(&right.path))
    });
    Ok(matching.first().map(|(_, artifact)| *artifact))
}

pub fn stale_reason(runtime: Option<&OnnxRuntime>, version_spec: &str, opset: u32) -> String {
    let Some(runtime) = runtime else {
        return "the app did not report an onnxruntime version".into();
    };
    match version_matches(&runtime.version, version_spec) {
        Ok(false) => {
            return format!(
                "built for onnxruntime {version_spec}, installed {}",
                runtime.version
            );
        }
        Err(error) => return error.to_string(),
        Ok(true) => {}
    }
    if opset > runtime.max_opset {
        return format!(
            "built for opset {opset}, onnxruntime {} runs up to {}",
            runtime.version, runtime.max_opset
        );
    }
    String::new()
}

pub fn version_matches(version: &str, spec: &str) -> Result<bool> {
    let have = version_parts(version)?;
    for raw in spec.split(',') {
        let raw = raw.trim();
        let (operator, version) = split_clause(raw)?;
        let (version, wildcard) = version
            .strip_suffix(".*")
            .map_or((version, false), |prefix| (prefix, true));
        let want = numeric_parts(version).ok_or_else(|| invalid_spec(raw))?;
        if wildcard {
            if !matches!(operator, Operator::Equal | Operator::NotEqual) {
                return Err(invalid_spec(raw));
            }
            let prefix = have.len() >= want.len() && have[..want.len()] == want;
            if (operator == Operator::Equal) != prefix {
                return Ok(false);
            }
            continue;
        }
        let (left, right) = padded(&have, &want);
        let ordering = left.cmp(&right);
        let matches = match operator {
            Operator::Equal => ordering == Ordering::Equal,
            Operator::NotEqual => ordering != Ordering::Equal,
            Operator::GreaterEqual => ordering != Ordering::Less,
            Operator::LessEqual => ordering != Ordering::Greater,
            Operator::Greater => ordering == Ordering::Greater,
            Operator::Less => ordering == Ordering::Less,
            Operator::Compatible => {
                ordering != Ordering::Less
                    && have.len() >= want.len().saturating_sub(1)
                    && have[..want.len().saturating_sub(1)]
                        == want[..want.len().saturating_sub(1)]
            }
        };
        if !matches {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operator {
    Equal,
    NotEqual,
    GreaterEqual,
    LessEqual,
    Greater,
    Less,
    Compatible,
}

fn split_clause(raw: &str) -> Result<(Operator, &str)> {
    for (text, operator) in [
        ("~=", Operator::Compatible),
        ("==", Operator::Equal),
        ("!=", Operator::NotEqual),
        (">=", Operator::GreaterEqual),
        ("<=", Operator::LessEqual),
        (">", Operator::Greater),
        ("<", Operator::Less),
    ] {
        if let Some(version) = raw.strip_prefix(text) {
            return Ok((operator, version.trim()));
        }
    }
    Ok((Operator::Equal, raw.trim()))
}

fn version_parts(version: &str) -> Result<Vec<u64>> {
    numeric_parts(version.trim())
        .ok_or_else(|| MeaisError::InvalidModelSelection(format!("not a version: {version:?}")))
}

fn numeric_parts(version: &str) -> Option<Vec<u64>> {
    let mut parts = Vec::new();
    let mut digits = String::new();
    let mut chars = version.chars().peekable();
    while let Some(character) = chars.next() {
        if character.is_ascii_digit() {
            digits.push(character);
            continue;
        }
        if character == '.' && !digits.is_empty() && chars.peek().is_some_and(|c| c.is_ascii_digit()) {
            parts.push(digits.parse().ok()?);
            digits.clear();
            continue;
        }
        break;
    }
    if digits.is_empty() {
        return None;
    }
    parts.push(digits.parse().ok()?);
    Some(parts)
}

fn padded(left: &[u64], right: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let width = left.len().max(right.len());
    let mut left = left.to_vec();
    let mut right = right.to_vec();
    left.resize(width, 0);
    right.resize(width, 0);
    (left, right)
}

fn invalid_spec(raw: &str) -> MeaisError {
    MeaisError::InvalidModelSelection(format!("not a version spec: {raw:?}"))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        parse_opset_from_name, select_prebuilt, stale_reason, version_matches, OnnxPrebuilt,
        OnnxRuntime,
    };

    #[test]
    fn version_specs_match_legacy_rules() {
        assert!(version_matches("1.20.1", ">=1.20,<2").expect("version spec"));
        assert!(!version_matches("2.0.0", ">=1.20,<2").expect("version spec"));
        assert!(version_matches("1.20.1", "==1.20.*").expect("wildcard"));
        assert!(version_matches("1.21.0", "!=1.20.*").expect("wildcard"));
        assert!(version_matches("1.20.1", "~=1.20").expect("compatible"));
        assert!(version_matches("1.21.0", "~=1.20").expect("compatible"));
        assert!(!version_matches("1.21.0", "~=1.20.1").expect("compatible"));
        assert!(version_matches("1.20", "1.20.0").expect("bare equality"));
        assert!(version_matches("not-a-version", ">=1").is_err());
        assert!(version_matches("1.20", ">=1.*").is_err());
    }

    #[test]
    fn opset_is_read_from_explicit_values_metadata_or_names() {
        assert_eq!(parse_opset_from_name("model-opset17.onnx"), Some(17));
        assert_eq!(parse_opset_from_name("model_opset_18_fp16.onnx"), Some(18));
        assert_eq!(parse_opset_from_name("model.onnx"), None);
        let mut artifact = OnnxPrebuilt::new("model-opset19.onnx", ">=1", 17);
        artifact.opset = None;
        artifact
            .metadata
            .insert("opset".into(), "18".into());
        assert_eq!(artifact.artifact_opset(), Some(18));
        artifact.metadata.clear();
        assert_eq!(artifact.artifact_opset(), Some(19));
    }

    #[test]
    fn selection_matches_runtime_provider_and_highest_supported_opset() {
        let mut cpu = OnnxPrebuilt::new("cpu-opset17.onnx", ">=1.20,<2", 17);
        cpu.provider = Some("cpu".into());
        let mut cuda = OnnxPrebuilt::new("cuda-opset18.onnx", ">=1.20,<2", 18);
        cuda.provider = Some("cuda".into());
        let newer = OnnxPrebuilt::new("cpu-opset20.onnx", ">=1.20,<2", 20);
        let artifacts = vec![cpu, cuda, newer];
        let runtime = OnnxRuntime::new("1.22.1", 19, "CPU");
        let selected = select_prebuilt(&artifacts, &runtime)
            .expect("selection")
            .expect("compatible artifact");
        assert_eq!(selected.path, PathBuf::from("cpu-opset17.onnx"));
        assert!(stale_reason(Some(&runtime), ">=1.20,<2", 20).contains("opset 20"));
        assert!(stale_reason(None, ">=1", 17).contains("did not report"));
    }

    #[test]
    fn stale_runtime_or_provider_has_no_prebuilt_match() {
        let artifact = OnnxPrebuilt::new("model.onnx", ">=1.20", 17);
        assert!(select_prebuilt(
            std::slice::from_ref(&artifact),
            &OnnxRuntime::new("1.19", 21, "cpu")
        )
        .expect("selection")
        .is_none());
        assert!(stale_reason(
            Some(&OnnxRuntime::new("1.19", 21, "cpu")),
            ">=1.20",
            17
        )
        .contains("installed 1.19"));
    }
}
