use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::mdl::adopt::{
    atomic_write, blob_path, file_sha256, place_blob, verified_blob, verified_marker,
};
use crate::mdl::store::InstalledModel;
use crate::mdl::types::ModelDescriptor;
use crate::{MeaisError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairOptions {
    pub dry_run: bool,
    pub quarantine_corrupt: bool,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            quarantine_corrupt: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepairState {
    Store,
    Adopted,
    Found,
    Missing,
    Corrupt,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairFile {
    pub model_id: String,
    pub path: String,
    pub sha256: String,
    pub state: RepairState,
    pub source: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairReport {
    pub files: Vec<RepairFile>,
    pub quarantined: Vec<PathBuf>,
    pub refs_path: Option<PathBuf>,
    pub adopted: usize,
    pub missing: usize,
    pub corrupt: usize,
    pub ready: bool,
}

pub fn repair_store(
    models_dir: impl AsRef<Path>,
    descriptors: &[ModelDescriptor],
    extra_roots: &[PathBuf],
    options: RepairOptions,
) -> Result<RepairReport> {
    let models_dir = models_dir.as_ref();
    for descriptor in descriptors {
        descriptor.validate()?;
    }
    let candidates = RepairCandidates::build(models_dir, descriptors, extra_roots)?;
    let mut report = RepairReport::default();
    let mut references = BTreeMap::<String, BTreeMap<String, String>>::new();
    for descriptor in descriptors {
        for file in &descriptor.files {
            let blob = blob_path(models_dir, &file.sha256);
            let mut row = RepairFile {
                model_id: descriptor.id.clone(),
                path: file.path.clone(),
                sha256: file.sha256.to_ascii_lowercase(),
                state: RepairState::Missing,
                source: None,
            };
            if verified_blob(&blob, file.size_bytes, &file.sha256)? {
                row.state = RepairState::Store;
                row.source = Some(blob.clone());
            } else {
                if blob.exists() || blob.is_symlink() {
                    row.state = RepairState::Corrupt;
                    report.corrupt += 1;
                    if options.quarantine_corrupt && !options.dry_run {
                        report.quarantined.push(quarantine(models_dir, &blob)?);
                    }
                }
                if let Some(source) = candidates.find(&descriptor.id, file) {
                    if file_sha256(&source)? == file.sha256 {
                        row.source = Some(source.clone());
                        if options.dry_run {
                            row.state = RepairState::Found;
                        } else {
                            place_blob(&source, &blob)?;
                            row.state = RepairState::Adopted;
                            report.adopted += 1;
                        }
                    }
                }
            }
            if matches!(row.state, RepairState::Missing | RepairState::Corrupt) {
                report.missing += 1;
            } else {
                references
                    .entry(descriptor.id.clone())
                    .or_default()
                    .insert(file.path.clone(), file.sha256.to_ascii_lowercase());
            }
            report.files.push(row);
        }
    }
    if !options.dry_run {
        let refs_path = models_dir.join("refs/index.json");
        atomic_write(&refs_path, &serde_json::to_vec_pretty(&references)?)?;
        report.refs_path = Some(refs_path);
    }
    report.ready = report.missing == 0;
    Ok(report)
}

fn quarantine(models_dir: &Path, blob: &Path) -> Result<PathBuf> {
    let blobs = models_dir.join("blobs");
    if blob.parent() != Some(blobs.as_path()) {
        return Err(MeaisError::InvalidDescriptor(
            "only corrupt blobs inside the store can be quarantined".into(),
        ));
    }
    let directory = models_dir.join("quarantine");
    fs::create_dir_all(&directory)
        .map_err(|error| MeaisError::io(format!("creating {}", directory.display()), error))?;
    let name = blob
        .file_name()
        .unwrap_or_else(|| "corrupt-blob".as_ref())
        .to_string_lossy();
    let destination = directory.join(format!("{name}.{}", uuid::Uuid::new_v4()));
    fs::rename(blob, &destination).map_err(|error| {
        MeaisError::io(
            format!(
                "quarantining {} as {}",
                blob.display(),
                destination.display()
            ),
            error,
        )
    })?;
    let marker = verified_marker(blob);
    if marker.is_file() {
        let marker_destination =
            directory.join(format!("{}.verified.{}", name, uuid::Uuid::new_v4()));
        fs::rename(&marker, marker_destination)
            .map_err(|error| MeaisError::io(format!("quarantining {}", marker.display()), error))?;
    }
    Ok(destination)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstalledFileState {
    Valid,
    Missing,
    Corrupt,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledFileReport {
    pub path: PathBuf,
    pub expected_sha256: String,
    pub actual_sha256: Option<String>,
    pub state: InstalledFileState,
}

pub fn verify_installed_files(installed: &InstalledModel) -> Result<Vec<InstalledFileReport>> {
    let mut report = Vec::new();
    for file in &installed.descriptor.files {
        let path = installed.root.join(&file.path);
        let mut row = InstalledFileReport {
            path: path.clone(),
            expected_sha256: file.sha256.clone(),
            actual_sha256: None,
            state: InstalledFileState::Missing,
        };
        if path.is_file() {
            let actual = file_sha256(&path)?;
            let valid_size = fs::metadata(&path)
                .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?
                .len()
                == file.size_bytes;
            row.state = if valid_size && actual == file.sha256 {
                InstalledFileState::Valid
            } else {
                InstalledFileState::Corrupt
            };
            row.actual_sha256 = Some(actual);
        }
        report.push(row);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CleanupOptions {
    pub dry_run: bool,
    pub remove_orphans: bool,
    pub remove_partials: bool,
}

impl Default for CleanupOptions {
    fn default() -> Self {
        Self {
            dry_run: true,
            remove_orphans: true,
            remove_partials: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanupKind {
    OrphanBlob,
    Partial,
    Temporary,
    VerifiedMarker,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanupEntry {
    pub path: PathBuf,
    pub kind: CleanupKind,
    pub bytes: u64,
    pub removed: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanupReport {
    pub entries: Vec<CleanupEntry>,
    pub reclaimable_bytes: u64,
}

impl CleanupReport {
    pub fn count(&self, kind: CleanupKind) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.kind == kind)
            .count()
    }
}

pub fn cleanup_store(
    models_dir: impl AsRef<Path>,
    referenced_digests: &BTreeSet<String>,
    options: CleanupOptions,
) -> Result<CleanupReport> {
    let models_dir = models_dir.as_ref();
    if !models_dir.exists() {
        return Ok(CleanupReport::default());
    }
    let blobs = models_dir.join("blobs");
    let mut report = CleanupReport::default();
    for entry in WalkDir::new(models_dir).follow_links(false) {
        let entry = entry?;
        if !entry.file_type().is_file() || entry.file_type().is_symlink() {
            continue;
        }
        let path = entry.into_path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        let kind = if path.parent() == Some(blobs.as_path()) && is_digest(name) {
            let orphan = !referenced_digests.contains(&name.to_ascii_lowercase());
            if orphan && options.remove_orphans {
                Some(CleanupKind::OrphanBlob)
            } else {
                None
            }
        } else if path.parent() == Some(blobs.as_path())
            && name.len() == 73
            && name.ends_with(".verified")
            && is_digest(&name[..64])
            && !referenced_digests.contains(&name[..64].to_ascii_lowercase())
            && options.remove_orphans
        {
            Some(CleanupKind::VerifiedMarker)
        } else if options.remove_partials && (name.ends_with(".part") || name.ends_with(".partial"))
        {
            Some(CleanupKind::Partial)
        } else if options.remove_partials && (name.ends_with(".tmp") || name.ends_with(".adopting"))
        {
            Some(CleanupKind::Temporary)
        } else {
            None
        };
        let Some(kind) = kind else {
            continue;
        };
        let bytes = entry_or_file_len(&path)?;
        let removed = if options.dry_run {
            false
        } else {
            fs::remove_file(&path)
                .map_err(|error| MeaisError::io(format!("removing {}", path.display()), error))?;
            true
        };
        report.reclaimable_bytes += bytes;
        report.entries.push(CleanupEntry {
            path,
            kind,
            bytes,
            removed,
        });
    }
    report
        .entries
        .sort_by(|left, right| left.path.cmp(&right.path));
    Ok(report)
}

fn is_digest(name: &str) -> bool {
    name.len() == 64 && name.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn entry_or_file_len(path: &Path) -> Result<u64> {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))
}

struct RepairCandidates {
    direct: BTreeMap<(String, String), PathBuf>,
    by_name: BTreeMap<String, Vec<(PathBuf, u64)>>,
}

impl RepairCandidates {
    fn build(
        models_dir: &Path,
        descriptors: &[ModelDescriptor],
        extra_roots: &[PathBuf],
    ) -> Result<Self> {
        let roots = extra_roots
            .iter()
            .cloned()
            .chain(std::iter::once(models_dir.to_path_buf()));
        let blobs = models_dir.join("blobs");
        let quarantine = models_dir.join("quarantine");
        let mut direct = BTreeMap::new();
        let mut by_name = BTreeMap::<String, Vec<(PathBuf, u64)>>::new();
        for root in roots {
            if !root.is_dir() {
                continue;
            }
            for descriptor in descriptors {
                for file in &descriptor.files {
                    let candidate = root.join(&file.path);
                    if candidate.is_file()
                        && fs::metadata(&candidate).map(|meta| meta.len()).ok()
                            == Some(file.size_bytes)
                    {
                        direct
                            .entry((descriptor.id.clone(), file.path.clone()))
                            .or_insert(candidate);
                    }
                }
            }
            for entry in WalkDir::new(&root)
                .follow_links(false)
                .into_iter()
                .filter_entry(|entry| {
                    let path = entry.path();
                    path != blobs && path != quarantine
                })
            {
                let entry = entry?;
                if !entry.file_type().is_file() {
                    continue;
                }
                let path = entry.into_path();
                if path.parent() == Some(blobs.as_path()) {
                    continue;
                }
                let size = match fs::metadata(&path) {
                    Ok(metadata) => metadata.len(),
                    Err(_) => continue,
                };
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

    fn find(&self, model_id: &str, file: &crate::mdl::types::ModelFile) -> Option<PathBuf> {
        if let Some(path) = self.direct.get(&(model_id.to_owned(), file.path.clone())) {
            return Some(path.clone());
        }
        let name = Path::new(&file.path).file_name()?.to_str()?;
        self.by_name
            .get(name)?
            .iter()
            .find_map(|(path, size)| (*size == file.size_bytes).then_some(path.clone()))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;

    use sha2::{Digest, Sha256};

    use super::{
        cleanup_store, repair_store, CleanupKind, CleanupOptions, RepairOptions, RepairState,
    };
    use crate::mdl::types::{LicenseInfo, ModelDescriptor, ModelFile, ModelKind, MODEL_SCHEMA};

    fn descriptor(payload: &[u8]) -> ModelDescriptor {
        ModelDescriptor {
            schema: MODEL_SCHEMA.into(),
            id: "model".into(),
            name: "Model".into(),
            version: "1".into(),
            description: None,
            kind: ModelKind::Other,
            license: LicenseInfo {
                spdx: "Apache-2.0".into(),
                name: None,
                url: None,
            },
            files: vec![ModelFile {
                path: "weights.bin".into(),
                sha256: hex::encode(Sha256::digest(payload)),
                size_bytes: payload.len() as u64,
                media_type: None,
                required: true,
            }],
            tags: Vec::new(),
            metadata: Default::default(),
        }
    }

    #[test]
    fn repair_adopts_valid_bytes_rebuilds_refs_and_is_idempotent() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let models = directory.path().join("models");
        let source = directory.path().join("incoming/weights.bin");
        fs::create_dir_all(source.parent().expect("parent")).expect("source directory");
        fs::write(&source, b"valid weights").expect("source bytes");
        let descriptors = vec![descriptor(b"valid weights")];
        let report = repair_store(
            &models,
            &descriptors,
            &[directory.path().join("incoming")],
            RepairOptions::default(),
        )
        .expect("repair");
        assert!(report.ready);
        assert_eq!(report.adopted, 1);
        assert_eq!(report.files[0].state, RepairState::Adopted);
        assert_eq!(
            fs::read(&source).expect("source unchanged"),
            b"valid weights"
        );
        assert!(models.join("refs/index.json").is_file());
        let again = repair_store(&models, &descriptors, &[], RepairOptions::default())
            .expect("second repair");
        assert_eq!(again.files[0].state, RepairState::Store);
        assert_eq!(again.adopted, 0);
    }

    #[test]
    fn corrupt_blobs_can_be_quarantined_without_touching_external_files() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let models = directory.path().join("models");
        let descriptor = descriptor(b"expected");
        let blob = models.join("blobs").join(&descriptor.files[0].sha256);
        fs::create_dir_all(blob.parent().expect("parent")).expect("blob directory");
        fs::write(&blob, b"bad").expect("corrupt blob");
        let outside = directory.path().join("outside.bin");
        fs::write(&outside, b"keep").expect("outside file");
        let report = repair_store(
            &models,
            &[descriptor],
            &[],
            RepairOptions {
                dry_run: false,
                quarantine_corrupt: true,
            },
        )
        .expect("repair report");
        assert_eq!(report.corrupt, 1);
        assert_eq!(report.files[0].state, RepairState::Corrupt);
        assert_eq!(report.quarantined.len(), 1);
        assert!(!blob.exists());
        assert_eq!(fs::read(outside).expect("outside unchanged"), b"keep");
    }

    #[test]
    fn cleanup_defaults_to_dry_run_and_only_removes_store_waste() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let models = directory.path().join("models");
        let orphan = models.join("blobs").join("a".repeat(64));
        let referenced = models.join("blobs").join("b".repeat(64));
        let partial = models.join("downloads/model.part");
        fs::create_dir_all(orphan.parent().expect("parent")).expect("blob directory");
        fs::create_dir_all(partial.parent().expect("parent")).expect("partial directory");
        fs::write(&orphan, b"orphan").expect("orphan");
        fs::write(&referenced, b"referenced").expect("referenced");
        fs::write(&partial, b"partial").expect("partial");
        let outside = directory.path().join("outside.tmp");
        fs::write(&outside, b"keep").expect("outside temporary");
        let referenced_digests = BTreeSet::from(["b".repeat(64)]);
        let preview = cleanup_store(&models, &referenced_digests, CleanupOptions::default())
            .expect("dry cleanup");
        assert_eq!(preview.count(CleanupKind::OrphanBlob), 1);
        assert_eq!(preview.count(CleanupKind::Partial), 1);
        assert!(orphan.exists());
        let applied = cleanup_store(
            &models,
            &referenced_digests,
            CleanupOptions {
                dry_run: false,
                ..CleanupOptions::default()
            },
        )
        .expect("applied cleanup");
        assert!(applied.entries.iter().all(|entry| entry.removed));
        assert!(!orphan.exists());
        assert!(!partial.exists());
        assert!(referenced.exists());
        assert_eq!(fs::read(outside).expect("outside unchanged"), b"keep");
    }
}
