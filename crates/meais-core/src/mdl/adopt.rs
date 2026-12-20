use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::mdl::types::{validate_relative_path, ModelDescriptor};
use crate::{MeaisError, Result};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdoptFile {
    pub model_id: String,
    pub path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

impl AdoptFile {
    pub fn new(
        model_id: impl Into<String>,
        path: impl Into<String>,
        size_bytes: u64,
        sha256: impl Into<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            path: path.into(),
            size_bytes,
            sha256: sha256.into().to_ascii_lowercase(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        validate_relative_path(&self.path)?;
        if self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(MeaisError::InvalidDescriptor(format!(
                "file `{}` has an invalid SHA-256 digest",
                self.path
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdoptOptions {
    pub dry_run: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdoptState {
    Adopted,
    Reused,
    Skipped,
    Pending,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdoptMethod {
    Hardlink,
    Copy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdoptEntry {
    pub file: AdoptFile,
    pub state: AdoptState,
    pub blob: PathBuf,
    pub source: Option<PathBuf>,
    pub method: Option<AdoptMethod>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateBlob {
    pub path: PathBuf,
    pub bytes: u64,
    pub blob: PathBuf,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdoptReport {
    pub entries: Vec<AdoptEntry>,
    pub duplicates: Vec<DuplicateBlob>,
    pub reclaimable_bytes: u64,
}

impl AdoptReport {
    pub fn ready(&self) -> bool {
        self.entries
            .iter()
            .all(|entry| matches!(entry.state, AdoptState::Adopted | AdoptState::Reused))
    }

    pub fn count(&self, state: AdoptState) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.state == state)
            .count()
    }
}

pub fn adopt_descriptors(
    models_dir: impl AsRef<Path>,
    descriptors: &[ModelDescriptor],
    source_roots: &[PathBuf],
) -> Result<AdoptReport> {
    let mut files = Vec::new();
    for descriptor in descriptors {
        descriptor.validate()?;
        for file in &descriptor.files {
            files.push(AdoptFile::new(
                descriptor.id.clone(),
                file.path.clone(),
                file.size_bytes,
                file.sha256.clone(),
            ));
        }
    }
    adopt_local_files(models_dir, &files, source_roots)
}

pub fn adopt_local_files(
    models_dir: impl AsRef<Path>,
    files: &[AdoptFile],
    source_roots: &[PathBuf],
) -> Result<AdoptReport> {
    adopt_local_files_with_options(models_dir, files, source_roots, AdoptOptions::default())
}

pub fn adopt_local_files_with_options(
    models_dir: impl AsRef<Path>,
    files: &[AdoptFile],
    source_roots: &[PathBuf],
    options: AdoptOptions,
) -> Result<AdoptReport> {
    if source_roots.is_empty() {
        return Err(MeaisError::InvalidDescriptor(
            "adoption needs at least one source directory".into(),
        ));
    }
    for root in source_roots {
        if !root.is_dir() {
            return Err(MeaisError::InvalidDescriptor(format!(
                "{} is not a directory",
                root.display()
            )));
        }
    }
    for file in files {
        file.validate()?;
    }
    let models_dir = models_dir.as_ref();
    let candidates = Candidates::build(files, source_roots)?;
    let mut report = AdoptReport::default();
    for file in files {
        let blob = blob_path(models_dir, &file.sha256);
        let candidate = candidates.get(file).cloned();
        let mut entry = AdoptEntry {
            file: file.clone(),
            state: AdoptState::Skipped,
            blob: blob.clone(),
            source: candidate.clone(),
            method: None,
            reason: None,
        };
        if options.dry_run {
            if verified_blob(&blob, file.size_bytes, &file.sha256)? {
                entry.state = AdoptState::Reused;
            } else if candidate.is_some() {
                entry.state = AdoptState::Pending;
            } else {
                entry.reason = Some("no candidate".into());
            }
            report.entries.push(entry);
            continue;
        }
        if regular_file(&blob) && fs::metadata(&blob).map(|meta| meta.len()).ok() == Some(file.size_bytes) {
            if file_sha256(&blob)? == file.sha256 {
                write_verified_marker(&blob, &file.sha256)?;
                entry.state = AdoptState::Reused;
                if let Some(source) = candidate {
                    add_duplicate(
                        &mut report,
                        source,
                        blob.clone(),
                        file.size_bytes,
                        &file.sha256,
                    )?;
                }
                report.entries.push(entry);
                continue;
            }
        }
        let Some(source) = candidate else {
            entry.reason = Some("no candidate".into());
            report.entries.push(entry);
            continue;
        };
        let actual = match file_sha256(&source) {
            Ok(actual) => actual,
            Err(_) => {
                entry.reason = Some("could not read".into());
                report.entries.push(entry);
                continue;
            }
        };
        if actual != file.sha256 {
            entry.reason = Some("sha256 mismatch".into());
            report.entries.push(entry);
            continue;
        }
        let method = place_blob(&source, &blob)?;
        write_verified_marker(&blob, &file.sha256)?;
        entry.state = AdoptState::Adopted;
        entry.method = Some(method);
        if method == AdoptMethod::Copy {
            add_duplicate(
                &mut report,
                source,
                blob.clone(),
                file.size_bytes,
                &file.sha256,
            )?;
        }
        report.entries.push(entry);
    }
    let mut seen = std::collections::BTreeSet::new();
    report.reclaimable_bytes = report
        .duplicates
        .iter()
        .filter(|row| {
            let identity = fs::canonicalize(&row.path).unwrap_or_else(|_| row.path.clone());
            seen.insert(identity)
        })
        .map(|row| row.bytes)
        .sum();
    Ok(report)
}

pub fn blob_path(models_dir: impl AsRef<Path>, sha256: &str) -> PathBuf {
    models_dir.as_ref().join("blobs").join(sha256)
}

pub(crate) fn verified_blob(path: &Path, size: u64, sha256: &str) -> Result<bool> {
    if !regular_file(path) || fs::metadata(path).map(|metadata| metadata.len()).ok() != Some(size) {
        return Ok(false);
    }
    let marker = verified_marker(path);
    if marker.is_file()
        && fs::read_to_string(&marker)
            .map(|text| text.trim().eq_ignore_ascii_case(sha256))
            .unwrap_or(false)
    {
        return Ok(true);
    }
    Ok(file_sha256(path)? == sha256)
}

pub(crate) fn file_sha256(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let mut file = fs::File::open(path)
        .map_err(|error| MeaisError::io(format!("opening {}", path.display()), error))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex::encode(digest.finalize()))
}

pub(crate) fn place_blob(source: &Path, blob: &Path) -> Result<AdoptMethod> {
    let parent = blob.parent().ok_or_else(|| {
        MeaisError::InvalidDescriptor("a blob path must have a parent directory".into())
    })?;
    fs::create_dir_all(parent)
        .map_err(|error| MeaisError::io(format!("creating {}", parent.display()), error))?;
    let source = fs::canonicalize(source)
        .map_err(|error| MeaisError::io(format!("resolving {}", source.display()), error))?;
    if same_file(Some(&source), blob) {
        return Ok(AdoptMethod::Hardlink);
    }
    let temporary = blob.with_file_name(format!(
        "{}.adopting",
        blob.file_name()
            .unwrap_or_else(|| "blob".as_ref())
            .to_string_lossy()
    ));
    if temporary.exists() || temporary.is_symlink() {
        fs::remove_file(&temporary).map_err(|error| {
            MeaisError::io(format!("removing {}", temporary.display()), error)
        })?;
    }
    let result = (|| -> Result<AdoptMethod> {
        let method = match fs::hard_link(&source, &temporary) {
            Ok(()) => AdoptMethod::Hardlink,
            Err(_) => {
                fs::copy(&source, &temporary).map_err(|error| {
                    MeaisError::io(format!("copying {}", source.display()), error)
                })?;
                AdoptMethod::Copy
            }
        };
        fs::rename(&temporary, blob).map_err(|error| {
            MeaisError::io(format!("publishing {}", blob.display()), error)
        })?;
        Ok(method)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|error| MeaisError::io(format!("creating {}", parent.display()), error))?;
    let file_name = path
        .file_name()
        .unwrap_or_else(|| "output".as_ref())
        .to_string_lossy();
    let temporary = parent.join(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| MeaisError::io(format!("creating {}", temporary.display()), error))?;
        file.write_all(bytes)
            .map_err(|error| MeaisError::io(format!("writing {}", temporary.display()), error))?;
        file.sync_all()
            .map_err(|error| MeaisError::io(format!("syncing {}", temporary.display()), error))?;
        drop(file);
        fs::rename(&temporary, path)
            .map_err(|error| MeaisError::io(format!("publishing {}", path.display()), error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

fn write_verified_marker(blob: &Path, sha256: &str) -> Result<()> {
    atomic_write(&verified_marker(blob), format!("{sha256}\n").as_bytes())
}

pub(crate) fn verified_marker(blob: &Path) -> PathBuf {
    blob.with_file_name(format!(
        "{}.verified",
        blob.file_name()
            .unwrap_or_else(|| "blob".as_ref())
            .to_string_lossy()
    ))
}

fn add_duplicate(
    report: &mut AdoptReport,
    source: PathBuf,
    blob: PathBuf,
    bytes: u64,
    expected: &str,
) -> Result<()> {
    if source.is_symlink()
        || same_file(Some(&source), &blob)
        || report
            .duplicates
            .iter()
            .any(|row| row.path == source && row.blob == blob)
    {
        return Ok(());
    }
    if file_sha256(&source)? == expected {
        report.duplicates.push(DuplicateBlob {
            path: source,
            bytes,
            blob,
        });
    }
    Ok(())
}

fn regular_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|metadata| metadata.file_type().is_file() && !metadata.file_type().is_symlink())
        .unwrap_or(false)
}

#[cfg(unix)]
fn same_file(left: Option<&Path>, right: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;

    let Some(left) = left else {
        return false;
    };
    match (fs::metadata(left), fs::metadata(right)) {
        (Ok(left), Ok(right)) => left.dev() == right.dev() && left.ino() == right.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_file(left: Option<&Path>, right: &Path) -> bool {
    let Some(left) = left else {
        return false;
    };
    match (fs::canonicalize(left), fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

struct Candidates {
    direct: BTreeMap<(String, String), PathBuf>,
    by_name: BTreeMap<String, Vec<(PathBuf, u64)>>,
}

impl Candidates {
    fn build(files: &[AdoptFile], roots: &[PathBuf]) -> Result<Self> {
        let mut direct = BTreeMap::new();
        let mut by_name = BTreeMap::<String, Vec<(PathBuf, u64)>>::new();
        for root in roots {
            for file in files {
                let candidate = root.join(&file.path);
                if candidate.is_file()
                    && fs::metadata(&candidate).map(|meta| meta.len()).ok()
                        == Some(file.size_bytes)
                {
                    direct
                        .entry((file.model_id.clone(), file.path.clone()))
                        .or_insert(candidate);
                }
            }
            for entry in WalkDir::new(root).follow_links(false) {
                let entry = entry?;
                if !entry.file_type().is_file() {
                    continue;
                }
                let path = entry.into_path();
                let size = fs::metadata(&path)
                    .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?
                    .len();
                if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
                    by_name
                        .entry(name.to_owned())
                        .or_default()
                        .push((path, size));
                }
            }
        }
        Ok(Self { direct, by_name })
    }

    fn get(&self, file: &AdoptFile) -> Option<&PathBuf> {
        if let Some(path) = self.direct.get(&(file.model_id.clone(), file.path.clone())) {
            return Some(path);
        }
        let name = Path::new(&file.path).file_name()?.to_str()?;
        self.by_name.get(name)?.iter().find_map(|(path, size)| {
            (*size == file.size_bytes).then_some(path)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use sha2::{Digest, Sha256};

    use super::{adopt_local_files_with_options, AdoptFile, AdoptMethod, AdoptOptions, AdoptState};

    fn digest(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    #[test]
    fn adoption_links_matches_skips_mismatches_and_reuses_blobs() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let sources = directory.path().join("sources");
        fs::create_dir_all(sources.join("nested")).expect("source directories");
        let good = sources.join("weights.bin");
        let nested = sources.join("nested/voice.bin");
        let wrong = sources.join("wrong.bin");
        fs::write(&good, b"good-weights").expect("good source");
        fs::write(&nested, b"voice-weights").expect("voice source");
        fs::write(&wrong, b"bad--weights").expect("wrong source");
        let before = fs::read(&good).expect("source before adoption");
        let files = vec![
            AdoptFile::new("model", "weights.bin", 12, digest(b"good-weights")),
            AdoptFile::new("voice", "voice.bin", 13, digest(b"voice-weights")),
            AdoptFile::new("other", "wrong.bin", 12, digest(b"other-weight")),
        ];
        let models = directory.path().join("models");
        let report = adopt_local_files_with_options(
            &models,
            &files,
            &[sources.clone()],
            AdoptOptions::default(),
        )
        .expect("adoption report");
        assert_eq!(report.count(AdoptState::Adopted), 2);
        assert_eq!(report.count(AdoptState::Skipped), 1);
        assert_eq!(fs::read(&good).expect("source after adoption"), before);
        assert_eq!(report.entries[0].method, Some(AdoptMethod::Hardlink));
        assert_eq!(
            fs::read(models.join("blobs").join(digest(b"good-weights")))
                .expect("adopted blob"),
            b"good-weights"
        );
        let again = adopt_local_files_with_options(
            &models,
            &files,
            &[sources],
            AdoptOptions::default(),
        )
        .expect("second adoption");
        assert_eq!(again.count(AdoptState::Reused), 2);
        assert_eq!(again.count(AdoptState::Adopted), 0);
    }

    #[test]
    fn dry_run_does_not_write_and_separate_copies_are_reported() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("weights.bin");
        fs::write(&source, b"weights").expect("source");
        let file = AdoptFile::new("model", "weights.bin", 7, digest(b"weights"));
        let models = directory.path().join("models");
        let preview = adopt_local_files_with_options(
            &models,
            std::slice::from_ref(&file),
            &[directory.path().to_path_buf()],
            AdoptOptions { dry_run: true },
        )
        .expect("dry run");
        assert_eq!(preview.entries[0].state, AdoptState::Pending);
        assert!(!models.exists());
        let blob = models.join("blobs").join(digest(b"weights"));
        fs::create_dir_all(blob.parent().expect("blob parent")).expect("blob directory");
        fs::write(&blob, b"weights").expect("independent blob");
        let reused = adopt_local_files_with_options(
            &models,
            std::slice::from_ref(&file),
            &[directory.path().to_path_buf()],
            AdoptOptions::default(),
        )
        .expect("reuse");
        assert_eq!(reused.entries[0].state, AdoptState::Reused);
        assert!(!reused.duplicates.is_empty());
        assert_eq!(reused.reclaimable_bytes, 7);
    }
}
