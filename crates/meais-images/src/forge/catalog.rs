use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use super::safetensors;

use meais_core::mdl::ModelDescriptor;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContentRating {
    #[default]
    Sfw,
    Nsfw,
}

impl ContentRating {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sfw => "sfw",
            Self::Nsfw => "nsfw",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "sfw" => Some(Self::Sfw),
            "nsfw" => Some(Self::Nsfw),
            _ => None,
        }
    }
}

impl fmt::Display for ContentRating {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

pub const fn lora_visible(rating: ContentRating, nsfw_enabled: bool) -> bool {
    nsfw_enabled || matches!(rating, ContentRating::Sfw)
}

pub fn content_rating_from_descriptor(descriptor: &ModelDescriptor) -> ContentRating {
    descriptor
        .metadata
        .get("content_rating")
        .and_then(Value::as_str)
        .and_then(ContentRating::parse)
        .unwrap_or_else(|| content_rating_from_tags(descriptor.tags.iter().map(String::as_str)))
}

pub fn content_rating_from_value(descriptor: &Value) -> ContentRating {
    if let Some(rating) = descriptor
        .get("content_rating")
        .and_then(Value::as_str)
        .and_then(ContentRating::parse)
    {
        return rating;
    }
    if let Some(rating) = descriptor
        .get("metadata")
        .and_then(|metadata| metadata.get("content_rating"))
        .and_then(Value::as_str)
        .and_then(ContentRating::parse)
    {
        return rating;
    }
    let tags = descriptor
        .get("tags")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str);
    content_rating_from_tags(tags)
}

const MAX_CACHED_FILE_METADATA: usize = 8192;

type FileSignatureKey = (PathBuf, Option<SystemTime>, u64);

static SAFETENSORS_RATING_CACHE: OnceLock<Mutex<HashMap<FileSignatureKey, Option<ContentRating>>>> =
    OnceLock::new();
static DESCRIPTOR_VALUE_CACHE: OnceLock<Mutex<HashMap<FileSignatureKey, Option<Value>>>> =
    OnceLock::new();

fn cached_by_file_signature<T: Clone>(
    slot: &'static OnceLock<Mutex<HashMap<FileSignatureKey, T>>>,
    path: &Path,
    compute: impl FnOnce(&Path) -> T,
) -> T {
    let key = fs::metadata(path)
        .ok()
        .map(|metadata| (path.to_path_buf(), metadata.modified().ok(), metadata.len()));
    if let Some(key) = &key {
        if let Ok(cache) = slot.get_or_init(|| Mutex::new(HashMap::new())).lock() {
            if let Some(value) = cache.get(key) {
                return value.clone();
            }
        }
    }
    let value = compute(path);
    if let Some(key) = key {
        if let Ok(mut cache) = slot.get_or_init(|| Mutex::new(HashMap::new())).lock() {
            cache.retain(|(cached_path, _, _), _| cached_path != path);
            if cache.len() >= MAX_CACHED_FILE_METADATA {
                cache.clear();
            }
            cache.insert(key, value.clone());
        }
    }
    value
}

pub fn lora_content_rating(path: impl AsRef<Path>) -> ContentRating {
    let path = path.as_ref();
    if path.is_dir()
        || path
            .file_name()
            .is_some_and(|name| name == "meais-model.json")
    {
        return read_descriptor_rating(path).unwrap_or_default();
    }

    // Match workers/images_worker.py `_lora_is_nsfw`: safetensors metadata,
    // then per-file sidecars, then a directory descriptor only when it belongs
    // to this file, then an `nsfw` filename token.
    if path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        && safetensors_metadata_rating(path) == Some(ContentRating::Nsfw)
    {
        return ContentRating::Nsfw;
    }

    for sidecar in per_file_sidecars(path) {
        if let Some(rating) = read_descriptor_rating(&sidecar) {
            if rating == ContentRating::Nsfw {
                return ContentRating::Nsfw;
            }
            // An explicit sfw sidecar still belongs to this file; keep looking
            // only for an nsfw mark, same as the Python detector.
        }
    }

    if let Some(parent) = path.parent() {
        let directory_descriptor = parent.join("meais-model.json");
        if let Some(record) = read_descriptor_value(&directory_descriptor) {
            if directory_descriptor_applies(path, &record)
                && content_rating_from_value(&record) == ContentRating::Nsfw
            {
                return ContentRating::Nsfw;
            }
            if directory_descriptor_applies(path, &record) {
                return content_rating_from_value(&record);
            }
        }
    }

    if filename_marks_nsfw(path) {
        ContentRating::Nsfw
    } else {
        ContentRating::Sfw
    }
}

fn read_descriptor_value(path: &Path) -> Option<Value> {
    cached_by_file_signature(&DESCRIPTOR_VALUE_CACHE, path, |path| {
        let bytes = fs::read(path).ok()?;
        serde_json::from_slice(&bytes).ok()
    })
}

fn read_descriptor_rating(path: &Path) -> Option<ContentRating> {
    if path.is_file() {
        let descriptor = read_descriptor_value(path)?;
        return Some(content_rating_from_value(&descriptor));
    }
    let descriptor_path = model_descriptor_path(path)?;
    let descriptor = read_descriptor_value(&descriptor_path)?;
    Some(content_rating_from_value(&descriptor))
}

fn per_file_sidecars(path: &Path) -> Vec<PathBuf> {
    let mut sidecars = Vec::new();
    let full = PathBuf::from(format!("{}.meais-model.json", path.display()));
    sidecars.push(full);
    sidecars.push(PathBuf::from(format!("{}.lora.json", path.display())));
    if let Some(stem) = path.file_stem() {
        if let Some(parent) = path.parent() {
            sidecars.push(parent.join(format!("{}.meais-model.json", stem.to_string_lossy())));
            sidecars.push(parent.join(format!("{}.lora.json", stem.to_string_lossy())));
        }
    }
    sidecars.retain(|sidecar| sidecar.is_file());
    sidecars
}

fn directory_descriptor_applies(candidate: &Path, record: &Value) -> bool {
    let listed: Vec<String> = record
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| item.get("path").and_then(Value::as_str))
        .map(|name| {
            Path::new(name)
                .file_name()
                .map(|file| file.to_string_lossy().into_owned())
                .unwrap_or_else(|| name.to_owned())
        })
        .collect();
    if let Some(name) = candidate.file_name().and_then(|name| name.to_str()) {
        if listed.iter().any(|listed_name| listed_name == name) {
            return true;
        }
    }
    let Some(parent) = candidate.parent() else {
        return false;
    };
    let Ok(entries) = fs::read_dir(parent) else {
        return false;
    };
    let has_other = entries.filter_map(std::result::Result::ok).any(|entry| {
        let sibling = entry.path();
        sibling != candidate
            && sibling
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    });
    !has_other
}

fn safetensors_metadata_rating(path: &Path) -> Option<ContentRating> {
    cached_by_file_signature(&SAFETENSORS_RATING_CACHE, path, |path| {
        let header = safetensors::read_header(path).ok()?;
        header
            .metadata
            .get("meais.lora.content_rating")
            .and_then(|rating| ContentRating::parse(rating))
    })
}

fn filename_marks_nsfw(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let needle = b"nsfw";
    let mut start = 0;
    while let Some(offset) = lower[start..].find("nsfw") {
        let index = start + offset;
        let before_ok = index == 0 || !bytes[index - 1].is_ascii_alphanumeric();
        let after = index + needle.len();
        let after_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = index + 1;
    }
    false
}

fn content_rating_from_tags<'a>(tags: impl Iterator<Item = &'a str>) -> ContentRating {
    let tags: Vec<String> = tags.map(|tag| tag.trim().to_ascii_lowercase()).collect();
    if tags.iter().any(|tag| tag.contains("nsfw")) {
        ContentRating::Nsfw
    } else if tags.iter().any(|tag| tag.contains("sfw")) {
        ContentRating::Sfw
    } else {
        ContentRating::default()
    }
}

fn model_descriptor_path(path: &Path) -> Option<PathBuf> {
    if path
        .file_name()
        .is_some_and(|name| name == "meais-model.json")
    {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        return Some(path.join("meais-model.json"));
    }
    if let Some(parent) = path.parent() {
        if let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) {
            let descriptor = parent.join(format!("{stem}.meais-model.json"));
            if descriptor.is_file() {
                return Some(descriptor);
            }
        }
    }
    let sibling = path.with_file_name(format!(
        "{}.meais-model.json",
        path.file_name()?.to_string_lossy()
    ));
    if sibling.is_file() {
        return Some(sibling);
    }
    path.parent().map(|parent| parent.join("meais-model.json"))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactLoraPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub source_repo: &'static str,
    pub license: &'static str,
    pub approximate_size_mb: u32,
    pub rating: ContentRating,
    pub role: &'static str,
    pub default_scale: f32,
}

pub const Z_IMAGE_TURBO_NSFW_BASE_LORA_PRESET: CompactLoraPreset = CompactLoraPreset {
    id: "z-image-turbo-nsfw-base-lora",
    name: "Z-Image-Turbo base NSFW LoRA (compact)",
    source_repo: "qqnyanddld/nsfw-z-image-lora",
    license: "Apache-2.0",
    approximate_size_mb: 220,
    rating: ContentRating::Nsfw,
    role: "base_lora",
    default_scale: 1.0,
};

pub const ZIMAGE_TURBO_TRAINING_ADAPTER: CompactLoraPreset = CompactLoraPreset {
    id: "zimage-turbo-training-adapter",
    name: "Ostris Z-Image-Turbo training adapter (de-distilled, v2)",
    source_repo: "ostris/zimage_turbo_training_adapter",
    license: "Apache-2.0",
    approximate_size_mb: 325,
    rating: ContentRating::Sfw,
    role: "training_adapter",
    default_scale: 1.0,
};

pub const fn z_image_turbo_nsfw_base_lora_preset() -> CompactLoraPreset {
    Z_IMAGE_TURBO_NSFW_BASE_LORA_PRESET
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn turbo_training_adapter_is_distinct_and_apache_licensed() {
        let preset = ZIMAGE_TURBO_TRAINING_ADAPTER;
        assert_eq!(preset.id, "zimage-turbo-training-adapter");
        assert_eq!(preset.source_repo, "ostris/zimage_turbo_training_adapter");
        assert_eq!(preset.license, "Apache-2.0");
        assert_eq!(preset.rating, ContentRating::Sfw);
        assert_eq!(preset.role, "training_adapter");
        assert_ne!(preset.id, Z_IMAGE_TURBO_NSFW_BASE_LORA_PRESET.id);
    }

    #[test]
    fn new_descriptor_templates_are_pinned_and_validate() {
        for descriptor in [
            include_str!("../../../meais-core/assets/suite-index/descriptors/zimage-turbo-training-adapter/meais-model.json"),
            include_str!("../../../meais-core/assets/suite-index/descriptors/z-image-turbo-nsfw-base-lora/meais-model.json"),
        ] {
            let descriptor: meais_core::mdl::SuiteModelDescriptor =
                serde_json::from_str(descriptor).expect("descriptor JSON");
            descriptor.validate().expect("valid descriptor");
            assert!(descriptor
                .files
                .iter()
                .all(|file| file.path.ends_with(".safetensors")));
            for source in descriptor.mirrors {
                assert_eq!(source.kind, meais_core::mdl::SuiteMirrorKind::Hf);
                assert_eq!(source.revision.as_deref().map(str::len), Some(40));
            }
        }
    }

    #[test]
    fn rating_checks_fields_in_precedence_order_and_defaults_to_sfw() {
        assert_eq!(
            content_rating_from_value(&json!({
                "content_rating": "nsfw",
                "metadata": {"content_rating": "sfw"},
                "tags": ["sfw"]
            })),
            ContentRating::Nsfw
        );
        assert_eq!(
            content_rating_from_value(&json!({
                "metadata": {"content_rating": "SFW"},
                "tags": ["nsfw"]
            })),
            ContentRating::Sfw
        );
        assert_eq!(
            content_rating_from_value(&json!({"tags": ["image", "rating:NSFW"]})),
            ContentRating::Nsfw
        );
        assert_eq!(
            content_rating_from_value(&json!({"tags": ["portrait", "sfw"]})),
            ContentRating::Sfw
        );
        assert_eq!(
            content_rating_from_value(&json!({"tags": ["portrait"]})),
            ContentRating::Sfw
        );
        assert_eq!(ContentRating::default().as_str(), "sfw");
    }

    #[test]
    fn rating_is_serde_and_display_friendly_for_badges() {
        assert_eq!(ContentRating::Nsfw.as_str(), "nsfw");
        assert_eq!(ContentRating::Nsfw.to_string(), "nsfw");
        assert_eq!(
            serde_json::to_string(&ContentRating::Nsfw).expect("rating JSON"),
            "\"nsfw\""
        );
        assert_eq!(
            serde_json::from_str::<ContentRating>("\"sfw\"").expect("rating JSON"),
            ContentRating::Sfw
        );
    }

    #[test]
    fn visibility_hides_nsfw_until_enabled() {
        assert!(lora_visible(ContentRating::Sfw, false));
        assert!(lora_visible(ContentRating::Sfw, true));
        assert!(!lora_visible(ContentRating::Nsfw, false));
        assert!(lora_visible(ContentRating::Nsfw, true));
    }

    #[test]
    fn reads_model_descriptor_for_directory_and_lora_file() {
        let directory = tempfile::tempdir().expect("temporary model directory");
        fs::write(
            directory.path().join("meais-model.json"),
            serde_json::to_vec(&json!({"metadata": {"content_rating": "nsfw"}}))
                .expect("descriptor JSON"),
        )
        .expect("descriptor");
        assert_eq!(lora_content_rating(directory.path()), ContentRating::Nsfw);
        let lora = directory.path().join("adapter.safetensors");
        fs::write(&lora, b"weights").expect("LoRA fixture");
        assert_eq!(lora_content_rating(&lora), ContentRating::Nsfw);
        let missing_directory = tempfile::tempdir().expect("empty model directory");
        assert_eq!(
            lora_content_rating(missing_directory.path()),
            ContentRating::Sfw
        );
    }

    #[test]
    fn shared_folder_descriptor_does_not_relabel_sibling_loras() {
        let directory = tempfile::tempdir().expect("temporary lora directory");
        let merged = directory.path().join("merged.safetensors");
        let sibling = directory.path().join("alice.safetensors");
        fs::write(&merged, b"weights").expect("merged");
        fs::write(&sibling, b"weights").expect("sibling");
        fs::write(
            directory.path().join("meais-model.json"),
            serde_json::to_vec(&json!({
                "files": [{"path": "merged.safetensors"}],
                "tags": ["nsfw"],
                "metadata": {"content_rating": "nsfw"}
            }))
            .expect("descriptor JSON"),
        )
        .expect("descriptor");
        assert_eq!(lora_content_rating(&merged), ContentRating::Nsfw);
        assert_eq!(lora_content_rating(&sibling), ContentRating::Sfw);
        let named = directory.path().join("bob-nsfw.safetensors");
        fs::write(&named, b"weights").expect("named");
        assert_eq!(lora_content_rating(&named), ContentRating::Nsfw);
    }

    #[test]
    fn safetensors_rating_reads_sparse_header_and_refreshes_on_signature_change() {
        use std::io::{Seek, SeekFrom, Write};

        fn write_fixture(path: &Path, rating: &str, extra_byte: bool) {
            let header = serde_json::to_vec(&json!({
                "__metadata__": {"meais.lora.content_rating": rating},
                "lora_A": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
            }))
            .expect("header JSON");
            let mut file = fs::File::create(path).expect("create fixture");
            file.write_all(&(header.len() as u64).to_le_bytes())
                .expect("write header length");
            file.write_all(&header).expect("write header");
            let length = 512 * 1024 * 1024 + if extra_byte { 4096 } else { 0 };
            file.set_len(length).expect("sparse extend");
            file.seek(SeekFrom::Start(length)).expect("seek");
            if extra_byte {
                file.write_all(&[0]).expect("append marker byte");
            }
        }

        let directory = tempfile::tempdir().expect("temp dir");
        let path = directory.path().join("sparse.safetensors");
        write_fixture(&path, "nsfw", false);
        assert_eq!(
            safetensors_metadata_rating(&path),
            Some(ContentRating::Nsfw)
        );
        assert_eq!(
            safetensors_metadata_rating(&path),
            Some(ContentRating::Nsfw)
        );
        assert_eq!(lora_content_rating(&path), ContentRating::Nsfw);

        write_fixture(&path, "sfw", true);
        assert_eq!(safetensors_metadata_rating(&path), Some(ContentRating::Sfw));
        assert_eq!(lora_content_rating(&path), ContentRating::Sfw);
    }

    #[test]
    fn compact_nsfw_base_lora_has_stable_metadata() {
        let preset = z_image_turbo_nsfw_base_lora_preset();
        assert_eq!(preset.id, "z-image-turbo-nsfw-base-lora");
        assert_eq!(preset.name, "Z-Image-Turbo base NSFW LoRA (compact)");
        assert_eq!(preset.source_repo, "qqnyanddld/nsfw-z-image-lora");
        assert_eq!(preset.license, "Apache-2.0");
        assert!((170..=300).contains(&preset.approximate_size_mb));
        assert_eq!(preset.rating, ContentRating::Nsfw);
        assert_eq!(preset.role, "base_lora");
        assert_eq!(preset.default_scale, 1.0);
    }
}
