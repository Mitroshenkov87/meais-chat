use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use directories::BaseDirs;
use serde::{Deserialize, Serialize};

use crate::{MeaisError, Result};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeaisPaths {
    home: PathBuf,
    models_dir: PathBuf,
}

impl MeaisPaths {
    pub fn resolve() -> Result<Self> {
        let home = match env::var_os("MEAIS_HOME") {
            Some(value) if !value.is_empty() => PathBuf::from(value),
            _ => default_home()?,
        };
        let models_dir = match env::var_os("MEAIS_MODELS_DIR") {
            Some(value) if !value.is_empty() => PathBuf::from(value),
            _ => home.join("models"),
        };
        Ok(Self { home, models_dir })
    }

    pub fn from_home(home: impl Into<PathBuf>) -> Self {
        let home = home.into();
        let models_dir = home.join("models");
        Self { home, models_dir }
    }

    pub fn with_models_dir(home: impl Into<PathBuf>, models_dir: impl Into<PathBuf>) -> Self {
        Self {
            home: home.into(),
            models_dir: models_dir.into(),
        }
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    pub fn runtime(&self) -> PathBuf {
        self.home.join("runtime")
    }

    pub fn cache(&self) -> PathBuf {
        self.home.join("cache")
    }

    pub fn tools(&self) -> PathBuf {
        self.home.join("tools")
    }

    pub fn state(&self) -> PathBuf {
        self.home.join("state")
    }

    pub fn models(&self) -> &Path {
        &self.models_dir
    }

    pub fn gpu_lock_file(&self) -> PathBuf {
        self.runtime().join("gpu.lock")
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        for directory in [
            self.home.clone(),
            self.runtime(),
            self.cache(),
            self.tools(),
            self.state(),
            self.models_dir.clone(),
        ] {
            fs::create_dir_all(&directory).map_err(|error| {
                MeaisError::io(format!("creating {}", directory.display()), error)
            })?;
        }
        Ok(())
    }
}

#[cfg(windows)]
fn default_home() -> Result<PathBuf> {
    if let Some(value) = env::var_os("LOCALAPPDATA") {
        if !value.is_empty() {
            return Ok(compatible_home(
                PathBuf::from(value),
                "MEAIS",
                "MEAIS Suite",
            ));
        }
    }
    BaseDirs::new()
        .map(|dirs| compatible_home(dirs.data_local_dir(), "MEAIS", "MEAIS Suite"))
        .ok_or_else(|| {
            MeaisError::PathResolution("the local application data directory is unavailable".into())
        })
}

#[cfg(not(windows))]
fn default_home() -> Result<PathBuf> {
    if let Some(value) = env::var_os("XDG_DATA_HOME") {
        if !value.is_empty() {
            return Ok(compatible_home(
                PathBuf::from(value),
                "meais",
                "meais-suite",
            ));
        }
    }
    BaseDirs::new()
        .map(|dirs| compatible_home(dirs.home_dir().join(".local/share"), "meais", "meais-suite"))
        .ok_or_else(|| MeaisError::PathResolution("the home directory is unavailable".into()))
}

fn compatible_home(base: impl Into<PathBuf>, current: &str, legacy: &str) -> PathBuf {
    let base = base.into();
    let current = base.join(current);
    let legacy = base.join(legacy);
    if !current.exists() && legacy.exists() {
        legacy
    } else {
        current
    }
}

#[cfg(test)]
mod tests {
    use super::compatible_home;

    #[test]
    fn legacy_home_is_only_a_compatibility_fallback() {
        let base = tempfile::tempdir().unwrap();
        let current = base.path().join("meais");
        let legacy = base.path().join("meais-suite");

        assert_eq!(
            compatible_home(base.path(), "meais", "meais-suite"),
            current
        );

        std::fs::create_dir(&legacy).unwrap();
        assert_eq!(compatible_home(base.path(), "meais", "meais-suite"), legacy);

        std::fs::create_dir(&current).unwrap();
        assert_eq!(
            compatible_home(base.path(), "meais", "meais-suite"),
            current
        );
    }
}
