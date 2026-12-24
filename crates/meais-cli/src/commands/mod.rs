pub mod books;
pub mod chat;
pub mod doctor;
pub mod dubbing;
pub mod export;
pub mod gui;
pub mod images;
pub mod jobs;
pub mod models;
pub mod session;
pub mod setup;
pub mod viewer;
pub mod voices;

use std::path::PathBuf;

use meais_core::worker::WorkerSpec;

pub(crate) fn python_worker_spec(script: &str) -> WorkerSpec {
    let mut spec = WorkerSpec::new("python3");
    spec.args
        .push(resolve_worker_script(script).to_string_lossy().into_owned());
    spec
}

fn resolve_worker_script(script: &str) -> PathBuf {
    if let Some(directory) = std::env::var_os("MEAIS_WORKERS_DIR").filter(|value| !value.is_empty())
    {
        return PathBuf::from(directory).join(script);
    }
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf));
    let manifest_workers = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .map(|root| root.join("workers"));
    let mut directories = Vec::new();
    if let Some(directory) = exe_dir {
        directories.push(directory.join("workers"));
        if let Some(parent) = directory.parent() {
            directories.push(parent.join("workers"));
            if let Some(grandparent) = parent.parent() {
                directories.push(grandparent.join("workers"));
            }
        }
    }
    if let Some(directory) = cwd {
        directories.push(directory.join("workers"));
    }
    if let Some(directory) = manifest_workers {
        directories.push(directory);
    }
    directories
        .into_iter()
        .map(|directory| directory.join(script))
        .find(|candidate| candidate.is_file())
        .unwrap_or_else(|| PathBuf::from("workers").join(script))
}
