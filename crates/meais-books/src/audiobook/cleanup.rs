//! Conservative post-export cleanup for generated narration intermediates.

use std::fs;
use std::path::{Path, PathBuf};

use uuid::Uuid;

use crate::audiobook::assembly::AssemblySpec;
use crate::{BooksError, Result};

pub fn intermediate_paths(spec: &AssemblySpec) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for chapter in &spec.chapters {
        if let Some(audio) = &chapter.chapter_audio {
            paths.push(audio.path.clone());
        }
        paths.extend(chapter.paragraphs.iter().map(|audio| audio.path.clone()));
    }
    paths.sort();
    paths.dedup();
    paths
}

fn clean_filename(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    if name.starts_with(".meais-export-") {
        return name.ends_with(".flac") || name.ends_with(".ffmeta");
    }
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default();
    let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
        return false;
    };
    if !["wav", "flac", "opus", "ffmeta"]
        .iter()
        .any(|allowed| extension.eq_ignore_ascii_case(allowed))
    {
        return false;
    }
    if Uuid::parse_str(stem).is_ok() {
        return true;
    }
    let parts = stem.split('-').collect::<Vec<_>>();
    if parts.len() == 10 && parts[0].bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Uuid::parse_str(parts[..2].join("-").as_str()).is_ok()
            && Uuid::parse_str(parts[5..].join("-").as_str()).is_ok();
    }
    stem.split_once("-chapter")
        .is_some_and(|(id, suffix)| suffix.is_empty() && Uuid::parse_str(id).is_ok())
}

/// Only regular generated audio is removed. In particular, do not follow
/// symlinks, recurse through directories, or delete arbitrary user recordings.
pub fn cleanup_intermediate_files(
    root: &Path,
    paths: &[PathBuf],
    outputs: &[PathBuf],
) -> Result<usize> {
    let root = root.canonicalize().map_err(|error| {
        BooksError::io(format!("validating cleanup root {}", root.display()), error)
    })?;
    let protected = outputs
        .iter()
        .filter_map(|output| output.canonicalize().ok())
        .collect::<Vec<_>>();
    let mut removed = 0;
    for path in paths {
        let metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(BooksError::io(
                    format!("inspecting {}", path.display()),
                    error,
                ))
            }
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() || !clean_filename(path) {
            continue;
        }
        let canonical = path.canonicalize().map_err(|error| {
            BooksError::io(format!("validating cleanup path {}", path.display()), error)
        })?;
        if protected.contains(&canonical) || !canonical.starts_with(&root) {
            continue;
        }
        // Every new Books-produced FLAC intermediate is a valid FLAC. Future-format
        // or corrupt placeholder files are retained rather than mistaken for audio.
        if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("flac"))
        {
            let magic = fs::read(path).map_err(|error| BooksError::io("validating FLAC", error))?;
            if !magic.starts_with(b"fLaC") {
                continue;
            }
        }
        fs::remove_file(path).map_err(|error| {
            BooksError::io(format!("removing intermediate {}", path.display()), error)
        })?;
        removed += 1;
    }
    Ok(removed)
}

pub struct IntermediateLease {
    directory: PathBuf,
    created: bool,
}

impl IntermediateLease {
    /// A unique, export-owned staging directory for caller inputs.
    pub fn create(output: &Path) -> Result<Self> {
        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io("creating export directory", error))?;
        let directory = parent.join(format!(".meais-export-inputs-{}", Uuid::new_v4()));
        fs::create_dir(&directory)
            .map_err(|error| BooksError::io("creating private export staging", error))?;
        Ok(Self {
            directory,
            created: true,
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn finish(mut self) -> Result<()> {
        // The directory and its generated filenames are private to this export.
        // Remove leaves without following links, then remove our empty directory.
        let files = fs::read_dir(&self.directory)
            .map_err(|error| BooksError::io("reading private export staging", error))?;
        for entry in files {
            let entry =
                entry.map_err(|error| BooksError::io("reading private export staging", error))?;
            let metadata = entry
                .file_type()
                .map_err(|error| BooksError::io("validating private export staging", error))?;
            if metadata.is_file() && !metadata.is_symlink() {
                fs::remove_file(entry.path())
                    .map_err(|error| BooksError::io("removing private export staging", error))?;
            }
        }
        fs::remove_dir(&self.directory)
            .map_err(|error| BooksError::io("removing private export staging", error))?;
        self.created = false;
        Ok(())
    }
}

impl Drop for IntermediateLease {
    fn drop(&mut self) {
        // Retain intermediates on error or cancellation so the export can be
        // inspected or resumed. Only successful exports call `finish`.
        // Never recursively remove directories during unwinding: a generated
        // audio path is not permission to delete user data.
        if self.created {
            self.created = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audiobook::audio::{write_flac, AudioBuffer};

    #[test]
    fn cleanup_protects_outputs_sources_and_symlinks() {
        let directory = std::env::temp_dir().join(format!("meais-cleanup-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        let chunk = directory
            .join(Uuid::new_v4().to_string())
            .with_extension("flac");
        write_flac(&chunk, &AudioBuffer::silence(240, 24_000, 1)).unwrap();
        let output = directory.join("book.opus");
        fs::write(&output, b"book").unwrap();
        let source = directory.join("one.flac");
        fs::write(&source, b"not a validated FLAC").unwrap();
        let user = directory.join("recording.wav");
        fs::write(&user, b"user audio").unwrap();
        let before = fs::metadata(&output).unwrap().modified().unwrap();
        #[cfg(unix)]
        let link = {
            let link = directory
                .join(Uuid::new_v4().to_string())
                .with_extension("flac");
            std::os::unix::fs::symlink(&chunk, &link).unwrap();
            link
        };
        assert_eq!(
            cleanup_intermediate_files(
                &directory,
                &[
                    chunk.clone(),
                    output.clone(),
                    source.clone(),
                    user.clone(),
                    #[cfg(unix)]
                    link
                ],
                std::slice::from_ref(&output),
            )
            .unwrap(),
            1
        );
        assert!(!chunk.exists());
        assert!(source.exists() && user.exists() && output.exists());
        assert_eq!(fs::metadata(&output).unwrap().modified().unwrap(), before);
        fs::remove_dir_all(directory).unwrap();
    }
}
