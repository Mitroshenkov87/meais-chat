//! Ownership-checked temporary-file lifecycle helpers.
//!
//! Scratch directories are deliberately opt-in: a name prefix alone never makes
//! a directory disposable. This module never recursively searches user folders.

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use sysinfo::{Pid, ProcessesToUpdate, System};
use uuid::Uuid;

const SCRATCH_DIRECTORY: &str = "meais-scratch";
const MARKER: &str = ".meais-scratch";
const OWNER: &str = ".meais-owner.json";
pub const DEFAULT_ORPHAN_AGE: Duration = Duration::from_secs(24 * 60 * 60);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub directories_removed: usize,
    pub files_removed: usize,
}

/// Remove stale scratch left by crashed MEAIS processes.
pub fn spawn_orphan_sweep() {
    if let Err(error) = std::thread::Builder::new()
        .name("meais-orphan-temp-sweep".into())
        .spawn(|| {
            if let Err(error) = sweep_orphans() {
                tracing::warn!(%error, "managed temporary-file sweep failed");
            }
        })
    {
        tracing::warn!(%error, "could not start managed temporary-file sweep");
    }
}

pub fn sweep_orphans() -> io::Result<CleanupReport> {
    sweep_orphans_in(&std::env::temp_dir(), DEFAULT_ORPHAN_AGE)
}

/// Sweep only marked MEAIS directories immediately below `temporary_root`.
/// This is public so downstream applications and tests can use an isolated
/// temporary root without changing process-wide environment variables.
pub fn sweep_orphans_in(temporary_root: &Path, minimum_age: Duration) -> io::Result<CleanupReport> {
    let mut report = CleanupReport::default();
    if !fs::symlink_metadata(temporary_root)
        .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
    {
        return Ok(report);
    }
    let entries = match fs::read_dir(temporary_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(report),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        // DirEntry::file_type does not follow symlinks.
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != SCRATCH_DIRECTORY && !name.starts_with("meais-") {
            continue;
        }
        if entry.path().join(MARKER).is_file() {
            if name == SCRATCH_DIRECTORY {
                for child in fs::read_dir(entry.path())? {
                    let child = child?;
                    if child.file_type()?.is_dir() && child.path().join(MARKER).is_file() {
                        sweep_owned_directory(child.path(), minimum_age, &mut report)?;
                    }
                }
            } else {
                sweep_owned_directory(entry.path(), minimum_age, &mut report)?;
            }
        }
    }
    Ok(report)
}

#[derive(Debug, Serialize, Deserialize)]
struct Ownership {
    pid: u32,
}

#[derive(Debug)]
pub struct TempGuard {
    path: PathBuf,
    remove_on_drop: bool,
}

impl TempGuard {
    pub fn new() -> io::Result<Self> {
        Self::new_in(&std::env::temp_dir())
    }

    pub fn new_in(temporary_root: &Path) -> io::Result<Self> {
        let root = temporary_root.join(SCRATCH_DIRECTORY);
        fs::create_dir_all(&root)?;
        fs::write(root.join(MARKER), b"meais managed scratch\n")?;
        let path = root.join(Uuid::new_v4().simple().to_string());
        fs::create_dir(&path)?;
        fs::write(path.join(MARKER), b"meais managed scratch\n")?;
        write_ownership(&path, std::process::id())?;
        Ok(Self {
            path,
            remove_on_drop: true,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Keep this directory when it is intentionally a resumable result.
    pub fn into_path(mut self) -> PathBuf {
        self.remove_on_drop = false;
        self.path.clone()
    }

    pub fn remove(mut self) -> io::Result<()> {
        self.remove_on_drop = false;
        remove_owned_directory(&self.path).map(|_| ())
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        if self.remove_on_drop {
            if let Err(error) = remove_owned_directory(&self.path) {
                tracing::warn!(path = %self.path.display(), %error, "could not remove managed temporary directory");
            }
        }
    }
}

fn write_ownership(path: &Path, pid: u32) -> io::Result<()> {
    let encoded = serde_json::to_vec(&Ownership { pid }).map_err(io::Error::other)?;
    fs::write(path.join(OWNER), encoded)
}

fn read_ownership(path: &Path) -> io::Result<Ownership> {
    serde_json::from_slice(&fs::read(path.join(OWNER))?).map_err(io::Error::other)
}

fn process_is_alive(pid: u32) -> bool {
    let Ok(mut system) = System::new() else {
        return true;
    };
    system.refresh_processes(ProcessesToUpdate::All, true);
    system.process(Pid::from_u32(pid)).is_some()
}

fn is_old_enough(path: &Path, minimum_age: Duration) -> io::Result<bool> {
    let modified = fs::symlink_metadata(path)?.modified()?;
    Ok(SystemTime::now()
        .duration_since(modified)
        .is_ok_and(|age| age >= minimum_age))
}

fn sweep_owned_directory(
    path: PathBuf,
    minimum_age: Duration,
    report: &mut CleanupReport,
) -> io::Result<()> {
    // An absent or invalid owner record is retained rather than guessed about.
    let ownership = read_ownership(&path)?;
    if process_is_alive(ownership.pid) || !is_old_enough(&path, minimum_age)? {
        return Ok(());
    }
    if remove_owned_directory(&path)? {
        report.directories_removed += 1;
    }
    Ok(())
}

fn has_marker(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path.join(MARKER)) {
        Ok(metadata) => Ok(metadata.file_type().is_file()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn remove_owned_directory(path: &Path) -> io::Result<bool> {
    if !path.is_absolute() || !has_marker(path)? {
        return Ok(false);
    }
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_dir() || metadata.file_type().is_symlink() {
        return Ok(false);
    }
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return Ok(false);
        }
    }
    let mut removed_files = 0;
    remove_without_following_links(path, &mut removed_files)?;
    Ok(true)
}

fn remove_without_following_links(path: &Path, files: &mut usize) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || metadata.file_type().is_file() {
        fs::remove_file(path)?;
        *files += 1;
        return Ok(());
    }
    if metadata.file_type().is_dir() {
        // Do not recurse over every unsupported filesystem entry type.
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            remove_without_following_links(&entry.path(), files)?;
        }
        fs::remove_dir(path)?;
    }
    Ok(())
}

/// Delete a single temporary artifact, never a symlink or a directory.
pub fn remove_managed_file(path: &Path) -> io::Result<bool> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
        return Ok(false);
    }
    fs::remove_file(path)?;
    Ok(true)
}

/// Remove stale partial downloads only from the managed download directory.
/// Active destinations are excluded before any filename patterns are matched.
pub fn cleanup_partial_downloads(
    models_dir: &Path,
    active_destinations: &[PathBuf],
    minimum_age: Duration,
) -> io::Result<CleanupReport> {
    let downloads = models_dir.join("downloads");
    let active = active_destinations
        .iter()
        .filter_map(|path| path.file_name())
        .flat_map(|name| {
            let mut partial = name.to_os_string();
            partial.push(".part");
            let mut legacy_partial = name.to_os_string();
            legacy_partial.push(".partial");
            [name.to_os_string(), partial, legacy_partial]
        })
        .collect::<BTreeSet<_>>();
    let mut report = CleanupReport::default();
    if !fs::symlink_metadata(models_dir)
        .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
    {
        return Ok(report);
    }
    if !fs::symlink_metadata(&downloads)
        .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
    {
        return Ok(report);
    }
    let entries = match fs::read_dir(&downloads) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(report),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        if active.contains(&name) {
            continue;
        }
        let name = name.to_string_lossy();
        if !(name.ends_with(".part") || name.ends_with(".partial"))
            || !entry.file_type()?.is_file()
            || entry.file_type()?.is_symlink()
            || !is_old_enough(&entry.path(), minimum_age)?
        {
            continue;
        }
        if remove_managed_file(&entry.path())? {
            report.files_removed += 1;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dead_owner(path: &Path) {
        write_ownership(path, u32::MAX).expect("ownership");
        let mut options = fs::OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.write(true).custom_flags(0x0200_0000);
        }
        let file = options.open(path).expect("open directory");
        file.set_times(fs::FileTimes::new().set_modified(SystemTime::UNIX_EPOCH))
            .expect("age directory");
    }

    #[test]
    fn temp_guard_removes_only_owned_tree_on_drop() {
        let root = tempfile::tempdir().expect("temporary root");
        let user_file = root.path().join("user.wav");
        fs::write(&user_file, b"user").expect("user file");
        let path;
        {
            let guard = TempGuard::new_in(root.path()).expect("managed scratch");
            path = guard.path().to_path_buf();
            fs::write(path.join("chunk.flac"), b"temporary").expect("chunk");
        }
        assert!(!path.exists());
        assert!(user_file.exists());
        TempGuard::new_in(root.path())
            .expect("managed scratch")
            .remove()
            .expect("explicit post-job cleanup");
    }

    #[test]
    fn orphan_sweep_keeps_user_fresh_active_and_unmarked_entries() {
        let root = tempfile::tempdir().expect("temporary root");
        let user_directory = root.path().join("meais-user-project");
        fs::create_dir(&user_directory).expect("user directory");
        fs::write(user_directory.join("keep.part"), b"user").expect("user file");
        let ordinary = root.path().join("ordinary");
        fs::create_dir(&ordinary).expect("ordinary directory");
        fs::write(ordinary.join("keep.wav"), b"user").expect("user audio");

        let orphaned = TempGuard::new_in(root.path()).expect("orphan");
        let orphan_path = orphaned.into_path();
        dead_owner(&orphan_path);
        let fresh = TempGuard::new_in(root.path()).expect("fresh scratch");
        let fresh_path = fresh.into_path();
        write_ownership(&fresh_path, u32::MAX).expect("fresh dead owner");
        let live = TempGuard::new_in(root.path()).expect("active scratch");
        let live_path = live.into_path();

        // Fresh and live entries remain even when they have recorded owners.
        sweep_orphans_in(root.path(), DEFAULT_ORPHAN_AGE).expect("sweep");
        assert!(!orphan_path.exists());
        assert!(fresh_path.exists());
        assert!(live_path.exists());
        assert!(user_directory.join("keep.part").exists());
        assert!(ordinary.join("keep.wav").exists());
        assert!(root.path().join(SCRATCH_DIRECTORY).exists());
        // Remove retained fixtures without requiring a successful cleanup of
        // the intentionally fresh entry.
        drop(TempGuard::new_in(root.path()).expect("fixture guard"));
        let _ = fs::remove_dir_all(root.path().join(SCRATCH_DIRECTORY));
    }

    #[cfg(unix)]
    #[test]
    fn guard_does_not_follow_a_symlink_into_a_managed_directory() {
        let root = tempfile::tempdir().expect("root");
        let guard = TempGuard::new_in(root.path()).expect("guard");
        let managed = guard.into_path();
        let marker = managed.join(MARKER);
        let outside = root.path().join("user");
        fs::create_dir(&outside).expect("user dir");
        fs::write(outside.join("keep.wav"), b"keep").expect("user file");
        fs::remove_file(&marker).expect("real marker before replacement");
        std::os::unix::fs::symlink(managed.join("target"), &marker).expect("marker symlink");
        fs::write(managed.join("target"), b"keep").expect("target");
        drop(TempGuard {
            path: managed.clone(),
            remove_on_drop: true,
        });
        assert!(marker.exists(), "removal must never follow a symlink");
        fs::remove_dir_all(managed).expect("fixture cleanup");
        assert!(outside.join("keep.wav").exists());
        let _ = fs::remove_dir_all(outside);
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_ignores_symlinked_roots_and_preserves_their_targets() {
        let root = tempfile::tempdir().expect("temporary root");
        let real = root.path().join("real");
        fs::create_dir(&real).expect("real temp root");
        let managed = TempGuard::new_in(&real).expect("guard").into_path();
        let old_job = managed.parent().expect("scratch parent").join("old-job");
        fs::rename(&managed, &old_job).expect("age fixture");
        let real_temp = root.path().join("temp");
        std::os::unix::fs::symlink(&real, &real_temp).expect("symlinked temp");
        assert_eq!(
            sweep_orphans_in(&real_temp, Duration::ZERO).unwrap(),
            CleanupReport::default()
        );
        assert!(old_job.exists());
        let models = root.path().join("models");
        fs::create_dir(&models).expect("models");
        let downloads = models.join("downloads");
        fs::create_dir(&downloads).expect("downloads");
        let stale = downloads.join("keep.part");
        fs::write(&stale, b"user data").expect("stale file");
        let linked_models = root.path().join("linked-models");
        std::os::unix::fs::symlink(&models, &linked_models).expect("symlinked models");
        assert_eq!(
            cleanup_partial_downloads(&linked_models, &[], Duration::ZERO).unwrap(),
            CleanupReport::default()
        );
        let other_models = root.path().join("other-models");
        fs::create_dir(&other_models).expect("other models");
        let linked_downloads = other_models.join("downloads");
        std::os::unix::fs::symlink(&downloads, &linked_downloads).expect("linked downloads");
        assert_eq!(
            cleanup_partial_downloads(&other_models, &[], Duration::ZERO).unwrap(),
            CleanupReport::default()
        );
        assert!(old_job.exists());
    }

    #[test]
    fn partial_cleanup_preserves_active_recent_and_unmanaged_files() {
        let root = tempfile::tempdir().expect("temporary root");
        let models = root.path().join("models");
        let downloads = models.join("downloads");
        fs::create_dir_all(&downloads).expect("downloads");
        let active_destination = downloads.join("active.bin");
        let active = downloads.join("active.bin.part");
        let recent = downloads.join("recent.bin.part");
        let user = downloads.join("user.bin");
        fs::write(&active, b"partial").expect("active");
        fs::write(&recent, b"partial").expect("recent");
        fs::write(&user, b"user").expect("user file");
        let report = cleanup_partial_downloads(
            &models,
            std::slice::from_ref(&active_destination),
            DEFAULT_ORPHAN_AGE,
        )
        .expect("partial cleanup");
        assert_eq!(report.files_removed, 0);
        assert!(active.exists());
        assert!(recent.exists());
        assert!(user.exists());

        let legacy_partial = downloads.join("active.bin.partial");
        fs::write(&legacy_partial, b"partial").expect("legacy partial");
        let report = cleanup_partial_downloads(
            &models,
            &[active_destination, active.clone()],
            Duration::ZERO,
        )
        .expect("legacy active partial cleanup");
        assert_eq!(report.files_removed, 1);
        assert!(!recent.exists());
        assert!(legacy_partial.exists());
        let _ = fs::remove_dir_all(models);
    }

    #[test]
    fn partial_cleanup_removes_only_stale_inactive_part_files() {
        let root = tempfile::tempdir().expect("temporary root");
        let models = root.path().join("models");
        let downloads = models.join("downloads");
        fs::create_dir_all(&downloads).expect("downloads");
        let mut active = Vec::new();
        for (name, remove) in [
            ("old.part", true),
            ("old.partial", true),
            ("active.part", false),
            ("active.partial", false),
            ("recent.partial", false),
            ("user.wav", false),
            ("unrelated.part.user", false),
        ] {
            let path = downloads.join(name);
            fs::write(&path, name).expect("fixture");
            if remove || name == "recent.partial" {
                continue;
            }
            if name.starts_with("active.") {
                active.push(path);
            }
        }
        for name in ["old.part", "old.partial"] {
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(downloads.join(name))
                .expect("old partial");
            file.set_times(
                fs::FileTimes::new().set_modified(SystemTime::now() - Duration::from_secs(3_600)),
            )
            .expect("old timestamp");
        }

        let report = cleanup_partial_downloads(&models, &active, Duration::from_secs(60))
            .expect("partial cleanup");
        assert_eq!(report.files_removed, 2);
        for name in [
            "active.part",
            "active.partial",
            "recent.partial",
            "user.wav",
            "unrelated.part.user",
        ] {
            assert!(downloads.join(name).exists(), "{name} must remain");
        }
        assert!(!downloads.join("old.part").exists());
        assert!(!downloads.join("old.partial").exists());
        let _ = fs::remove_dir_all(models);
    }
}
