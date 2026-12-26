use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use meais_core::mdl::{ModelKind, ModelStore};
use meais_core::MeaisPaths;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainedLoraKind {
    Image,
    Voice,
}

impl TrainedLoraKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Image => "Image",
            Self::Voice => "Voice",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainedLoraEntry {
    pub id: String,
    pub name: String,
    pub kind: TrainedLoraKind,
    pub size_bytes: u64,
    pub created_at: String,
    pub notes: String,
    pub nsfw: bool,
    /// Payload copied by Export: a Voice adapter directory or an Image file.
    pub source: PathBuf,
    /// Image: the MDL model directory or a standard-library `.safetensors` file.
    /// Voice: the adapter directory.
    pub delete_root: PathBuf,
    pub library_root: PathBuf,
}

#[derive(Debug, Clone, Default)]
pub struct TrainedLoraLibrary {
    pub entries: Vec<TrainedLoraEntry>,
    pub last_error: Option<String>,
}

impl TrainedLoraLibrary {
    pub fn refresh(&mut self, paths: &MeaisPaths, nsfw_enabled: bool) {
        match list_trained_loras(paths, nsfw_enabled) {
            Ok(entries) => {
                self.entries = entries;
                self.last_error = None;
            }
            Err(error) => self.last_error = Some(error.to_string()),
        }
    }

    pub fn export(&self, id: &str, destination: &Path) -> Result<PathBuf, String> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.id == id)
            .ok_or_else(|| "This trained LoRA is no longer in the library".to_owned())?;
        export_trained_lora(entry, destination).map_err(|error| error.to_string())
    }

    pub fn delete(&mut self, paths: &MeaisPaths, id: &str) -> Result<(), String> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.id == id)
            .ok_or_else(|| "This trained LoRA is no longer in the library".to_owned())?;
        let library_root = canonical_existing(&entry.library_root)?;
        let delete_root = canonical_existing(&entry.delete_root)?;
        if !delete_root.starts_with(&library_root) || delete_root == library_root {
            return Err("Refusing to delete a LoRA outside its managed library".into());
        }
        let delete_standalone_file = entry.delete_root == entry.source;
        delete_without_following_links(&entry.delete_root).map_err(|error| error.to_string())?;
        if delete_standalone_file {
            for sidecar in [
                meais_images::forge::manifest_path_for_lora(&entry.source),
                PathBuf::from(format!("{}.meais-model.json", entry.source.display())),
                PathBuf::from(format!("{}.lora.json", entry.source.display())),
            ] {
                let Ok(canonical_sidecar) = canonical_existing(&sidecar) else {
                    continue;
                };
                if canonical_sidecar.starts_with(&library_root)
                    && fs::symlink_metadata(&canonical_sidecar)
                        .is_ok_and(|metadata| metadata.file_type().is_file())
                {
                    fs::remove_file(canonical_sidecar).map_err(|error| error.to_string())?;
                }
            }
        }
        self.refresh(paths, true);
        Ok(())
    }
}

pub fn list_trained_loras(
    paths: &MeaisPaths,
    nsfw_enabled: bool,
) -> io::Result<Vec<TrainedLoraEntry>> {
    let image_dir = meais_images::forge::standard_lora_dir_for(paths);
    let mut entries = Vec::new();
    for item in meais_images::forge::discover_lora_library(paths.models(), &[]) {
        let Some(catalog_path) = item.path else {
            continue;
        };
        let descriptor_path = if item.model_store {
            catalog_path.join("meais-model.json")
        } else {
            catalog_path
                .parent()
                .map(|parent| parent.join("meais-model.json"))
                .unwrap_or_default()
        };
        let descriptor = fs::read(descriptor_path).ok().and_then(|bytes| {
            serde_json::from_slice::<meais_core::mdl::ModelDescriptor>(&bytes).ok()
        });
        let source = if item.model_store {
            installed_image_safetensors(&catalog_path)
        } else {
            catalog_path.is_file().then_some(catalog_path)
        };
        let Some(source) = source else {
            continue;
        };
        if descriptor.as_ref().is_some_and(|descriptor| {
            descriptor
                .tags
                .iter()
                .any(|tag| matches!(tag.as_str(), "voice" | "voice-training"))
        }) {
            continue;
        }
        let rating = meais_images::forge::lora_content_rating(&source);
        if !meais_images::forge::lora_visible(rating, nsfw_enabled) {
            continue;
        }
        let created_at = descriptor
            .as_ref()
            .and_then(|descriptor| descriptor.metadata.get("created_at"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| modified_date(&source));
        let delete_root = if item.model_store {
            source
                .parent()
                .expect("an MDL safetensors file has a model directory")
                .to_path_buf()
        } else {
            source.clone()
        };
        entries.push(TrainedLoraEntry {
            id: format!("image:{}", source.display()),
            name: item.name,
            kind: TrainedLoraKind::Image,
            size_bytes: directory_size(&source),
            created_at,
            notes: item.description.unwrap_or_default(),
            nsfw: rating == meais_images::forge::ContentRating::Nsfw,
            source,
            delete_root,
            library_root: if item.model_store {
                paths.models().to_path_buf()
            } else {
                image_dir.clone()
            },
        });
    }
    if let Ok(store) = ModelStore::open(paths.models().to_path_buf()) {
        for installed in store.list_installed().unwrap_or_default() {
            let descriptor = installed.descriptor;
            if descriptor.kind != ModelKind::Lora
                || !descriptor.id.starts_with("voice-training-")
                || !descriptor.tags.iter().any(|tag| tag == "voice")
            {
                continue;
            }
            let source = installed.root.clone();
            if !source.is_dir() {
                continue;
            }
            entries.push(TrainedLoraEntry {
                id: format!("voice:{}", descriptor.id),
                name: descriptor.name,
                kind: TrainedLoraKind::Voice,
                size_bytes: directory_size(&source),
                created_at: descriptor
                    .metadata
                    .get("created_at")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| modified_date(&source)),
                notes: descriptor.description.unwrap_or_default(),
                nsfw: false,
                source,
                delete_root: installed.root,
                library_root: paths.models().to_path_buf(),
            });
        }
    }
    for source in legacy_voice_adapters(paths) {
        let id = source
            .parent()
            .and_then(Path::file_name)
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "voice".into());
        entries.push(TrainedLoraEntry {
            id: format!("legacy-voice:{id}"),
            name: id,
            kind: TrainedLoraKind::Voice,
            size_bytes: directory_size(&source),
            created_at: modified_date(&source),
            notes: "CLI-trained Voice LoRA adapter".into(),
            nsfw: false,
            delete_root: source
                .parent()
                .expect("a legacy Voice adapter has a job directory")
                .to_path_buf(),
            source,
            library_root: paths.state().join("voice-adapters"),
        });
    }
    entries.sort_by(|left, right| {
        right
            .created_at
            .cmp(&left.created_at)
            .then_with(|| left.name.to_lowercase().cmp(&right.name.to_lowercase()))
    });
    Ok(entries)
}

fn installed_image_safetensors(root: &Path) -> Option<PathBuf> {
    let mut candidates = fs::read_dir(root)
        .ok()?
        .filter_map(Result::ok)
        .filter(|entry| {
            entry.file_type().is_ok_and(|kind| kind.is_file())
                && entry
                    .path()
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"))
        })
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    candidates.sort_by_key(|path| {
        (
            path.file_name()
                .is_none_or(|name| name != "weights.safetensors"),
            path.file_name().map(|name| name.to_os_string()),
        )
    });
    candidates.into_iter().next()
}

fn legacy_voice_adapters(paths: &MeaisPaths) -> Vec<PathBuf> {
    let root = paths.state().join("voice-adapters");
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path().join("adapter"))
        .filter(|path| path.is_dir())
        .collect()
}

fn canonical_existing(path: &Path) -> Result<PathBuf, String> {
    path.canonicalize()
        .map_err(|error| format!("Cannot access {}: {error}", path.display()))
}

fn copy_without_following_links(source: &Path, destination: &Path) -> io::Result<u64> {
    let metadata = fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        return Err(io::Error::other("symbolic links are not exported"));
    }
    if metadata.file_type().is_file() {
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(source, destination)
    } else if metadata.file_type().is_dir() {
        fs::create_dir_all(destination)?;
        let mut size = 0;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            size +=
                copy_without_following_links(&entry.path(), &destination.join(entry.file_name()))?;
        }
        Ok(size)
    } else {
        Err(io::Error::other("unsupported LoRA library entry"))
    }
}

fn export_trained_lora(entry: &TrainedLoraEntry, destination: &Path) -> io::Result<PathBuf> {
    canonical_existing(&entry.library_root).map_err(io::Error::other)?;
    let source = canonical_existing(&entry.source).map_err(io::Error::other)?;
    if destination.starts_with(&source)
        || destination
            .ancestors()
            .any(|ancestor| fs::canonicalize(ancestor).is_ok_and(|canonical| canonical == source))
    {
        return Err(io::Error::other(
            "export destination must not be the library source or its subdirectory",
        ));
    }
    if entry.source.is_file() {
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        copy_without_following_links(&entry.source, destination)?;
        return Ok(destination.to_path_buf());
    }
    fs::create_dir_all(destination)?;
    let output_file;
    let output_dir;
    let output = if entry.source.is_dir() {
        output_dir = destination.join(
            entry
                .source
                .file_name()
                .ok_or_else(|| io::Error::other("missing adapter directory name"))?,
        );
        &output_dir
    } else {
        output_file = destination.join(
            entry
                .source
                .file_name()
                .ok_or_else(|| io::Error::other("missing LoRA file name"))?,
        );
        &output_file
    };
    copy_without_following_links(&entry.source, output)?;
    Ok(output.to_path_buf())
}

fn delete_without_following_links(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(io::Error::other("refusing to delete a symbolic link"));
    }
    if metadata.file_type().is_file() {
        fs::remove_file(path)
    } else if metadata.file_type().is_dir() {
        for entry in fs::read_dir(path)? {
            delete_without_following_links(&entry?.path())?;
        }
        fs::remove_dir(path)
    } else {
        Err(io::Error::other("unsupported LoRA library entry"))
    }
}

fn directory_size(path: &Path) -> u64 {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return 0;
    };
    if metadata.file_type().is_symlink() {
        return 0;
    }
    if metadata.is_file() {
        return metadata.len();
    }
    fs::read_dir(path)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| directory_size(&entry.path()))
        .sum()
}

fn modified_date(path: &Path) -> String {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|time| {
            chrono::DateTime::from_timestamp(
                time.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs() as i64,
                0,
            )
        })
        .map(|date| date.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| "Unknown".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_image(path: &Path, rating: &str) {
        fs::write(path, b"weights").expect("weights");
        fs::write(
            meais_images::forge::manifest_path_for_lora(path),
            serde_json::to_vec(&meais_images::forge::LoraManifest {
                schema: "meais-lora-manifest/1".into(),
                name: path.file_stem().unwrap().to_string_lossy().into_owned(),
                description: "Portrait notes".into(),
                lora_file: path.to_path_buf(),
                base_model_id: "test".into(),
                steps: 10,
                rank: 4,
                training_seed: 7,
                created_at: chrono::DateTime::from_timestamp(1, 0).unwrap(),
                content_rating: if rating == "nsfw" {
                    meais_images::forge::ContentRating::Nsfw
                } else {
                    meais_images::forge::ContentRating::Sfw
                },
            })
            .expect("manifest"),
        )
        .expect("manifest file");
        fs::write(
            format!("{}.lora.json", path.display()),
            serde_json::json!({ "content_rating": rating }).to_string(),
        )
        .expect("rating sidecar");
    }

    #[test]
    fn lists_image_and_legacy_voice_loras_and_filters_nsfw() {
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        fs::create_dir_all(paths.state()).expect("state layout");
        let images = meais_images::forge::standard_lora_dir_for(&paths);
        fs::create_dir_all(&images).expect("image library");
        fixture_image(&images.join("safe.safetensors"), "sfw");
        fixture_image(&images.join("adult.safetensors"), "nsfw");
        let voice = paths.state().join("voice-adapters/voice-123/adapter");
        fs::create_dir_all(&voice).expect("voice");
        fs::write(voice.join("adapter.safetensors"), b"adapter").expect("adapter");
        let managed_voice = paths.models().join("voice-training-narrator");
        fs::create_dir_all(&managed_voice).expect("managed Voice library");
        fs::write(managed_voice.join("adapter_model.safetensors"), b"adapter").expect("adapter");
        fs::write(
            managed_voice.join("meais-model.json"),
            serde_json::json!({
                "schema": "meais-model/1",
                "id": "voice-training-narrator",
                "name": "Narrator",
                "version": "1",
                "description": "Managed voice notes",
                "kind": "lora",
                "license": { "spdx": "NOASSERTION" },
                "files": [{ "path": "adapter_model.safetensors", "sha256": "0000000000000000000000000000000000000000000000000000000000000000", "size_bytes": 7 }],
                "tags": ["voice", "lora", "tts"],
                "metadata": { "created_at": "2026-04-03T00:00:00Z" }
            })
            .to_string(),
        )
        .expect("Voice descriptor");

        let visible = list_trained_loras(&paths, false).expect("SFW library");
        assert_eq!(visible.len(), 3);
        assert_eq!(
            visible
                .iter()
                .filter(|entry| entry.kind == TrainedLoraKind::Image)
                .count(),
            1
        );
        assert_eq!(
            visible
                .iter()
                .filter(|entry| entry.kind == TrainedLoraKind::Voice)
                .count(),
            2
        );
        let managed = visible
            .iter()
            .find(|entry| entry.id == "voice:voice-training-narrator")
            .expect("directly saved managed Voice adapter");
        assert_eq!(managed.source, managed_voice);
        assert_eq!(managed.delete_root, managed_voice);
        assert_eq!(managed.notes, "Managed voice notes");
        assert_eq!(managed.created_at, "2026-04-03T00:00:00Z");
        assert!(visible.iter().all(|entry| !entry.nsfw));
        assert_eq!(list_trained_loras(&paths, true).expect("all").len(), 4);
    }

    #[test]
    fn lists_and_exports_mdl_merged_image_loras() {
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        let root = paths.models().join("merged-style");
        fs::create_dir_all(&root).expect("merged library");
        let weights = root.join("weights.safetensors");
        fs::write(&weights, b"merged weights").expect("weights");
        fs::write(
            root.join("meais-model.json"),
            serde_json::json!({
                "schema": "meais-model/1",
                "id": "merged-style",
                "name": "Merged style",
                "version": "1",
                "description": "Merged portrait and studio adapters",
                "kind": "lora",
                "license": { "spdx": "NOASSERTION" },
                "files": [{ "path": "weights.safetensors", "sha256": "0000000000000000000000000000000000000000000000000000000000000000", "size_bytes": 13 }],
                "tags": ["image-training", "merged"],
                "metadata": { "created_at": "2026-04-03T00:00:00Z" }
            })
            .to_string(),
        )
        .expect("descriptor");

        let entries = list_trained_loras(&paths, false).expect("merged listing");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "Merged style");
        assert_eq!(entries[0].source, weights);
        assert_eq!(entries[0].created_at, "2026-04-03T00:00:00Z");
        let mut library = TrainedLoraLibrary {
            entries,
            last_error: None,
        };
        let export = tempfile::tempdir().expect("export");
        let destination = export.path().join("style.safetensors");
        library
            .export("image", &destination)
            .expect_err("source must be selected");
        library
            .export(&format!("image:{}", weights.display()), &destination)
            .expect("merged export");
        assert_eq!(
            fs::read(destination).expect("export bytes"),
            b"merged weights"
        );
        assert_eq!(
            fs::read(&weights).expect("library bytes"),
            b"merged weights"
        );
        library
            .delete(&paths, &format!("image:{}", weights.display()))
            .expect("delete owned MDL root");
        assert!(!root.exists());
    }

    #[test]
    fn file_export_preserves_library_and_refuses_same_source() {
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        let images = meais_images::forge::standard_lora_dir_for(&paths);
        fs::create_dir_all(&images).expect("image library");
        let source = images.join("safe.safetensors");
        fixture_image(&source, "sfw");
        let mut library = TrainedLoraLibrary {
            entries: list_trained_loras(&paths, false).expect("list"),
            last_error: None,
        };
        let export = tempfile::tempdir().expect("export");
        let destination = export.path().join("copy.safetensors");
        library
            .export(&format!("image:{}", source.display()), &destination)
            .expect("file export");
        assert_eq!(fs::read(destination).expect("copy"), b"weights");
        assert_eq!(fs::read(&source).expect("source"), b"weights");
        assert!(library
            .export(&format!("image:{}", source.display()), &source)
            .is_err());
        library
            .delete(&paths, &format!("image:{}", source.display()))
            .expect("confirmed library delete");
        assert!(!source.exists());
        assert!(!meais_images::forge::manifest_path_for_lora(&source).exists());
        let _ = fs::remove_dir_all(images);
    }

    #[test]
    fn export_copies_adapter_sidecars_and_preserves_library() {
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        let voice = paths.state().join("voice-adapters/test-voice/adapter");
        fs::create_dir_all(&voice).expect("voice adapter");
        fs::write(voice.join("adapter.safetensors"), b"weights").expect("adapter");
        fs::write(voice.join("adapter_config.json"), b"{}").expect("config");
        let library = TrainedLoraLibrary {
            entries: list_trained_loras(&paths, false).expect("list"),
            last_error: None,
        };
        let output = tempfile::tempdir().expect("export");
        let exported = library
            .export("legacy-voice:test-voice", output.path())
            .expect("export");
        assert_eq!(
            fs::read(exported.join("adapter.safetensors")).expect("copy"),
            b"weights"
        );
        assert!(voice.join("adapter_config.json").exists());
        assert!(exported.join("adapter_config.json").exists());
    }

    #[test]
    fn export_copies_image_safetensors_without_removing_source() {
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        fs::create_dir_all(paths.state()).expect("state layout");
        let images = meais_images::forge::standard_lora_dir_for(&paths);
        fs::create_dir_all(&images).expect("image library");
        let image = images.join("portrait.safetensors");
        fixture_image(&image, "sfw");
        let library = TrainedLoraLibrary {
            entries: list_trained_loras(&paths, false).expect("list"),
            last_error: None,
        };
        let output = tempfile::tempdir().expect("export");
        library
            .export(
                &library.entries[0].id,
                &output.path().join("portrait.safetensors"),
            )
            .expect("export");
        assert_eq!(
            fs::read(output.path().join("portrait.safetensors")).unwrap(),
            b"weights"
        );
        assert!(image.exists());
    }
}
