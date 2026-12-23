#[cfg(unix)]
use std::fs::File;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq)]
pub struct RecoveredJson<T> {
    pub value: T,
    pub recovered_from_backup: bool,
    pub warning: Option<String>,
}

pub fn backup_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("session.json");
    path.with_file_name(format!("{file_name}.bak"))
}

pub fn read_json_with_backup<T: DeserializeOwned>(path: &Path) -> io::Result<RecoveredJson<T>> {
    match read_json(path) {
        Ok(value) => Ok(RecoveredJson {
            value,
            recovered_from_backup: false,
            warning: None,
        }),
        Err(main_error) => {
            let backup = backup_path(path);
            match read_json(&backup) {
                Ok(value) => Ok(RecoveredJson {
                    value,
                    recovered_from_backup: true,
                    warning: Some(format!(
                        "Recovered {} from its backup after: {main_error}",
                        path.display()
                    )),
                }),
                Err(backup_error) if main_error.kind() == io::ErrorKind::NotFound => {
                    let kind = if backup_error.kind() == io::ErrorKind::NotFound {
                        io::ErrorKind::NotFound
                    } else {
                        backup_error.kind()
                    };
                    Err(io::Error::new(
                        kind,
                        format!("{main_error}; backup {}: {backup_error}", backup.display()),
                    ))
                }
                Err(backup_error) => Err(io::Error::new(
                    main_error.kind(),
                    format!(
                        "unable to read {}: {main_error}; backup {}: {backup_error}",
                        path.display(),
                        backup.display()
                    ),
                )),
            }
        }
    }
}

pub fn write_json_with_backup<T: Serialize + DeserializeOwned>(
    path: &Path,
    value: &T,
) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    if path.is_file() && read_json::<T>(path).is_ok() {
        let previous = fs::read(path)?;
        write_bytes_atomically(&backup_path(path), &previous)?;
    }
    write_bytes_atomically(path, &bytes)
}

pub fn write_json_atomically<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    write_bytes_atomically(path, &bytes)
}

pub fn remove_with_backup(path: &Path) -> io::Result<()> {
    let mut missing = 0;
    for candidate in [path.to_path_buf(), backup_path(path)] {
        match fs::remove_file(&candidate) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => missing += 1,
            Err(error) => {
                return Err(io::Error::new(
                    error.kind(),
                    format!("removing {}: {error}", candidate.display()),
                ));
            }
        }
    }
    if missing == 2 {
        return Ok(());
    }
    sync_parent(path)
}

fn read_json<T: DeserializeOwned>(path: &Path) -> io::Result<T> {
    let bytes = fs::read(path).map_err(|error| {
        io::Error::new(error.kind(), format!("reading {}: {error}", path.display()))
    })?;
    serde_json::from_slice(&bytes).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("decoding {}: {error}", path.display()),
        )
    })
}

fn write_bytes_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} has no parent directory", path.display()),
        )
    })?;
    fs::create_dir_all(parent).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("creating {}: {error}", parent.display()),
        )
    })?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} has an invalid file name", path.display()),
            )
        })?;
    let temporary = parent.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    let result = (|| {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| contextual("creating", &temporary, error))?;
        file.write_all(bytes)
            .map_err(|error| contextual("writing", &temporary, error))?;
        file.flush()
            .map_err(|error| contextual("flushing", &temporary, error))?;
        file.sync_all()
            .map_err(|error| contextual("syncing", &temporary, error))?;
        drop(file);
        replace_file(&temporary, path)?;
        sync_parent(path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

#[cfg(not(windows))]
pub(crate) fn replace_file(source: &Path, target: &Path) -> io::Result<()> {
    fs::rename(source, target).map_err(|error| contextual("replacing", target, error))
}

#[cfg(windows)]
pub(crate) fn replace_file(source: &Path, target: &Path) -> io::Result<()> {
    use std::time::Duration;

    let mut last_error = None;
    for attempt in 0..10 {
        match fs::rename(source, target) {
            Ok(()) => return Ok(()),
            Err(error) => {
                let retryable = error.kind() == io::ErrorKind::PermissionDenied
                    || error.kind() == io::ErrorKind::AlreadyExists
                    || matches!(error.raw_os_error(), Some(5 | 32 | 33));
                last_error = Some(error);
                if !retryable {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50 * (attempt + 1)));
            }
        }
    }
    if target.exists() {
        let displaced = target.with_file_name(format!(
            ".{}.{}.replace",
            target
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("state"),
            Uuid::new_v4().simple()
        ));
        fs::rename(target, &displaced).map_err(|error| contextual("preserving", target, error))?;
        match fs::rename(source, target) {
            Ok(()) => {
                let _ = fs::remove_file(displaced);
                return Ok(());
            }
            Err(error) => {
                let _ = fs::rename(&displaced, target);
                return Err(contextual("replacing", target, error));
            }
        }
    }
    Err(contextual(
        "replacing",
        target,
        last_error.unwrap_or_else(|| io::Error::other("atomic replacement failed")),
    ))
}

#[cfg(unix)]
fn sync_parent(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| contextual("syncing directory", parent, error))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent(_path: &Path) -> io::Result<()> {
    Ok(())
}

fn contextual(operation: &str, path: &Path, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("{operation} {}: {error}", path.display()),
    )
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct Example {
        text: String,
    }

    #[test]
    fn writes_preserve_the_previous_valid_copy_and_recover_corruption() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("session.json");
        write_json_with_backup(
            &path,
            &Example {
                text: "first".into(),
            },
        )
        .expect("first write");
        write_json_with_backup(
            &path,
            &Example {
                text: "second".into(),
            },
        )
        .expect("second write");
        fs::write(&path, b"not json").expect("corrupt main copy");

        let recovered = read_json_with_backup::<Example>(&path).expect("backup recovery");
        assert_eq!(recovered.value.text, "first");
        assert!(recovered.recovered_from_backup);
        assert!(recovered.warning.is_some());
    }

    #[test]
    fn a_corrupt_main_copy_does_not_replace_the_last_good_backup() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("history.json");
        let first = Example {
            text: "good".into(),
        };
        write_json_with_backup(&path, &first).expect("first write");
        write_json_with_backup(&path, &Example { text: "new".into() }).expect("second write");
        fs::write(&path, b"{").expect("corrupt main copy");
        write_json_with_backup(
            &path,
            &Example {
                text: "third".into(),
            },
        )
        .expect("third write");

        let backup = read_json_with_backup::<Example>(&backup_path(&path)).expect("read backup");
        assert_eq!(backup.value, first);
    }

    #[test]
    fn discard_removes_both_copies_and_is_idempotent() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("state.json");
        let value = Example {
            text: "saved".into(),
        };
        write_json_with_backup(&path, &value).expect("first write");
        write_json_with_backup(&path, &value).expect("second write");
        remove_with_backup(&path).expect("discard");
        assert!(!path.exists());
        assert!(!backup_path(&path).exists());
        remove_with_backup(&path).expect("idempotent discard");
    }
}
