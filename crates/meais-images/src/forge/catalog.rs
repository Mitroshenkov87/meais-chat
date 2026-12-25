use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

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

pub fn lora_content_rating(path: impl AsRef<Path>) -> ContentRating {
    let path = path.as_ref();
    let Some(descriptor_path) = model_descriptor_path(path) else {
        return ContentRating::default();
    };
    let Ok(bytes) = fs::read(descriptor_path) else {
        return ContentRating::default();
    };
    let Ok(descriptor) = serde_json::from_slice::<Value>(&bytes) else {
        return ContentRating::default();
    };
    content_rating_from_value(&descriptor)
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

pub const fn z_image_turbo_nsfw_base_lora_preset() -> CompactLoraPreset {
    Z_IMAGE_TURBO_NSFW_BASE_LORA_PRESET
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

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
