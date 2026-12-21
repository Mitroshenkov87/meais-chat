use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Args;
use meais_core::gpu_lock::GpuLock;
use meais_core::hardware::HardwareProfile;
use meais_core::MeaisPaths;
use serde_json::json;

use crate::commands::models::paths_value;
use crate::output::emit;

#[derive(Debug, Args)]
pub struct DoctorArgs {}

pub async fn run(_args: DoctorArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    let hardware = HardwareProfile::probe().context("probing hardware")?;
    let gpu_lock = GpuLock::from_paths(paths)
        .state()
        .context("reading GPU lock")?;
    let directories = [
        ("home", paths.home()),
        ("models", paths.models()),
        ("runtime", &paths.runtime()),
        ("cache", &paths.cache()),
        ("state", &paths.state()),
    ]
    .into_iter()
    .map(|(name, path)| {
        json!({
            "name": name,
            "path": path,
            "exists": path.exists(),
            "is_directory": path.is_dir(),
        })
    })
    .collect::<Vec<_>>();
    let workers = ["python3", "ffmpeg", "ffprobe", "llama-server"]
        .into_iter()
        .map(|program| {
            let path = executable_on_path(program, &paths.tools());
            json!({"program": program, "available": path.is_some(), "path": path})
        })
        .collect::<Vec<_>>();
    let healthy = directories.iter().all(|directory| {
        !directory["exists"].as_bool().unwrap_or(false)
            || directory["is_directory"].as_bool().unwrap_or(false)
    });
    let human = format!(
        "Hardware: {} GPU(s), {} MiB RAM available\nGPU lock: {}\nPaths: {}\nWorkers:\n{}",
        hardware.gpus.len(),
        hardware.ram.available_mb,
        gpu_lock
            .as_ref()
            .map(|lock| format!(
                "held by {} / {} (PID {})",
                lock.holder.app, lock.holder.tab, lock.holder.pid
            ))
            .unwrap_or_else(|| "free".into()),
        if healthy { "valid" } else { "invalid" },
        workers
            .iter()
            .map(|worker| format!(
                "  {}: {}",
                worker["program"].as_str().unwrap_or_default(),
                worker["path"].as_str().unwrap_or("not found")
            ))
            .collect::<Vec<_>>()
            .join("\n")
    );
    emit(
        json_output,
        "doctor",
        json!({
            "healthy": healthy,
            "hardware": hardware,
            "gpu_lock": gpu_lock.map(|lock| json!({"holder": lock.holder, "waiting": lock.waiting})),
            "paths": paths_value(paths),
            "directories": directories,
            "workers": workers,
        }),
        human,
    )
}

fn executable_on_path(program: &str, tools: &Path) -> Option<PathBuf> {
    find_executable(
        program,
        tools,
        std::env::var_os("PATH").as_deref(),
        &executable_extensions(),
    )
}

fn find_executable(
    program: &str,
    tools: &Path,
    path: Option<&OsStr>,
    extensions: &[OsString],
) -> Option<PathBuf> {
    let candidate = Path::new(program);
    if candidate.components().count() > 1 {
        return executable_candidates(candidate, extensions)
            .into_iter()
            .find(|candidate| candidate.is_file());
    }
    std::iter::once(tools.to_path_buf())
        .chain(
            path.into_iter()
                .flat_map(|path| std::env::split_paths(path).collect::<Vec<_>>()),
        )
        .flat_map(|directory| {
            executable_candidates(&directory.join(program), extensions).into_iter()
        })
        .find(|candidate| candidate.is_file())
}

fn executable_candidates(base: &Path, extensions: &[OsString]) -> Vec<PathBuf> {
    std::iter::once(base.to_path_buf())
        .chain(
            extensions
                .iter()
                .filter(|extension| !extension.is_empty())
                .map(|extension| {
                    let mut name = base.as_os_str().to_os_string();
                    name.push(extension);
                    PathBuf::from(name)
                }),
        )
        .collect()
}

#[cfg(windows)]
fn executable_extensions() -> Vec<OsString> {
    std::env::var_os("PATHEXT")
        .unwrap_or_else(|| OsString::from(".exe;.cmd;.bat"))
        .to_string_lossy()
        .split(';')
        .filter(|extension| !extension.is_empty())
        .map(OsString::from)
        .collect()
}

#[cfg(not(windows))]
fn executable_extensions() -> Vec<OsString> {
    vec![OsString::new()]
}

#[cfg(test)]
mod tests {
    use super::find_executable;
    use std::ffi::OsString;

    #[test]
    fn windows_style_extensions_and_tools_directory_are_searched() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let tools = directory.path().join("tools");
        let path_dir = directory.path().join("path");
        std::fs::create_dir_all(&tools).expect("tools");
        std::fs::create_dir_all(&path_dir).expect("path");
        let ffmpeg = tools.join("ffmpeg.exe");
        let python = path_dir.join("python3.exe");
        std::fs::write(&ffmpeg, b"ffmpeg").expect("ffmpeg fixture");
        std::fs::write(&python, b"python").expect("python fixture");
        let path = std::env::join_paths([path_dir]).expect("PATH");
        let extensions = vec![OsString::from(".exe"), OsString::from(".cmd")];
        assert_eq!(
            find_executable("ffmpeg", &tools, Some(&path), &extensions),
            Some(ffmpeg.clone())
        );
        assert_eq!(
            find_executable("python3", &tools, Some(&path), &extensions),
            Some(python)
        );
        assert_eq!(
            find_executable(
                ffmpeg.to_str().expect("UTF-8 fixture path"),
                &tools,
                Some(&path),
                &extensions,
            ),
            Some(ffmpeg)
        );
        assert_eq!(
            find_executable("missing", &tools, Some(&path), &extensions),
            None
        );
    }
}
