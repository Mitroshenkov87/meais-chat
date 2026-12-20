use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::persistence::{
    backup_path, read_json_with_backup, remove_with_backup, write_json_atomically,
    write_json_with_backup, RecoveredJson,
};
use crate::MeaisPaths;

pub const SESSION_SCHEMA: &str = "meais-session/1";
pub const SESSION_FILE: &str = "session.json";
pub const RUNNING_MARKER_FILE: &str = "running.lock";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionEnvelope {
    pub schema: String,
    pub saved_at: DateTime<Utc>,
    pub state: Value,
}

impl SessionEnvelope {
    pub fn new<T: Serialize>(state: &T) -> io::Result<Self> {
        Ok(Self {
            schema: SESSION_SCHEMA.into(),
            saved_at: Utc::now(),
            state: serde_json::to_value(state).map_err(io::Error::other)?,
        })
    }

    pub fn decode<T: DeserializeOwned>(&self) -> io::Result<T> {
        if self.schema != SESSION_SCHEMA {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported session schema `{}`", self.schema),
            ));
        }
        serde_json::from_value(self.state.clone()).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid session state: {error}"),
            )
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunningMarker {
    pub pid: u32,
    pub started_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionDiskStatus {
    pub path: PathBuf,
    pub backup_path: PathBuf,
    pub marker_path: PathBuf,
    pub marker_present: bool,
    pub available: bool,
    pub saved_at: Option<DateTime<Utc>>,
    pub recovered_from_backup: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SessionStore {
    root: PathBuf,
}

impl SessionStore {
    pub fn new(paths: &MeaisPaths) -> Self {
        Self::from_root(paths.home().join("autosave"))
    }

    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn path(&self) -> PathBuf {
        self.root.join(SESSION_FILE)
    }

    pub fn backup_path(&self) -> PathBuf {
        backup_path(&self.path())
    }

    pub fn marker_path(&self) -> PathBuf {
        self.root.join(RUNNING_MARKER_FILE)
    }

    pub fn begin(&self) -> io::Result<bool> {
        let unclean_shutdown = self.marker_path().is_file();
        write_json_atomically(
            &self.marker_path(),
            &RunningMarker {
                pid: std::process::id(),
                started_at: Utc::now(),
            },
        )?;
        Ok(unclean_shutdown)
    }

    pub fn clean_exit(&self) -> io::Result<()> {
        match fs::remove_file(self.marker_path()) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(io::Error::new(
                error.kind(),
                format!("removing {}: {error}", self.marker_path().display()),
            )),
        }
    }

    pub fn save<T: Serialize + DeserializeOwned>(&self, state: &T) -> io::Result<DateTime<Utc>> {
        let envelope = SessionEnvelope::new(state)?;
        let saved_at = envelope.saved_at;
        write_json_with_backup(&self.path(), &envelope)?;
        Ok(saved_at)
    }

    pub fn load(&self) -> io::Result<RecoveredJson<SessionEnvelope>> {
        let recovered = read_json_with_backup::<SessionEnvelope>(&self.path())?;
        if recovered.value.schema != SESSION_SCHEMA {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported session schema `{}`", recovered.value.schema),
            ));
        }
        Ok(recovered)
    }

    pub fn discard(&self) -> io::Result<()> {
        remove_with_backup(&self.path())
    }

    pub fn status(&self) -> SessionDiskStatus {
        let mut status = SessionDiskStatus {
            path: self.path(),
            backup_path: self.backup_path(),
            marker_path: self.marker_path(),
            marker_present: self.marker_path().is_file(),
            available: false,
            saved_at: None,
            recovered_from_backup: false,
            error: None,
        };
        match self.load() {
            Ok(recovered) => {
                status.available = true;
                status.saved_at = Some(recovered.value.saved_at);
                status.recovered_from_backup = recovered.recovered_from_backup;
                status.error = recovered.warning;
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => status.error = Some(error.to_string()),
        }
        status
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct State {
        screen: String,
    }

    #[test]
    fn marker_distinguishes_clean_and_unclean_starts() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let store = SessionStore::from_root(directory.path());
        assert!(!store.begin().expect("first start"));
        assert!(store.begin().expect("unclean start"));
        store.clean_exit().expect("clean exit");
        assert!(!store.begin().expect("clean start"));
    }

    #[test]
    fn envelope_round_trips_state_and_rejects_unknown_schemas() {
        let envelope = SessionEnvelope::new(&State {
            screen: "viewer".into(),
        })
        .expect("envelope");
        assert_eq!(envelope.decode::<State>().expect("decode").screen, "viewer");
        let mut invalid = envelope;
        invalid.schema = "future/2".into();
        assert!(invalid.decode::<State>().is_err());
    }

    #[test]
    fn status_reports_backup_recovery() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let store = SessionStore::from_root(directory.path());
        let state = State {
            screen: "chat".into(),
        };
        store.save(&state).expect("first save");
        store.save(&state).expect("second save");
        fs::write(store.path(), b"broken").expect("corrupt session");
        let status = store.status();
        assert!(status.available);
        assert!(status.recovered_from_backup);
    }
}
