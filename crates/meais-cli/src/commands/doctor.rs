use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Args;
use meais_core::gpu_lock::GpuLock;
use meais_core::hardware::HardwareProfile;
use meais_core::python_runtime::{probe_python, PythonStatus};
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
    let python = probe_python();
    let python_interpreter = python.interpreter.as_ref();
    let python_stub_paths = python.stub_paths();
    let python_status = match &python.status {
        PythonStatus::Found { .. } => "found",
        PythonStatus::StoreStubOnly { .. } => "store_stub_only",
        PythonStatus::NotFound => "not_found",
    };
    let python_worker = json!({
        "program": "python3",
        "available": python_interpreter.is_some(),
        "path": python_interpreter.map(|python| python.program.clone()),
        "version": python_interpreter.map(|python| python.version.clone()),
        "status": python_status,
        "store_stub_seen": !python_stub_paths.is_empty(),
        "store_stub_paths": python_stub_paths,
    });
    let sd_cli = meais_images::sd_cpp::detect_sd_cli_at(None, Some(&paths.tools()));
    let sd_cli_worker = json!({
        "program": "sd-cli",
        "available": sd_cli.is_some(),
        "path": sd_cli,
    });
    let workers = std::iter::once(python_worker)
        .chain(std::iter::once(sd_cli_worker))
        .chain(
            ["ffmpeg", "ffprobe", "llama-server"]
                .into_iter()
                .map(|program| {
                    let path = executable_on_path(program, &paths.tools());
                    json!({"program": program, "available": path.is_some(), "path": path})
                }),
        )
        .collect::<Vec<_>>();
    let paths_healthy = directories.iter().all(|directory| {
        !directory["exists"].as_bool().unwrap_or(false)
            || directory["is_directory"].as_bool().unwrap_or(false)
    });
    let healthy = doctor_is_healthy(paths_healthy, python_interpreter.is_some());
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
        if paths_healthy { "valid" } else { "invalid" },
        workers
            .iter()
            .map(|worker| {
                let mut status = worker["path"].as_str().unwrap_or("not found").to_owned();
                if let Some(version) = worker["version"].as_str() {
                    status.push_str(&format!(" ({version})"));
                }
                if worker["store_stub_seen"].as_bool().unwrap_or(false) {
                    status.push_str("; Microsoft Store stub seen");
                    let stubs = worker["store_stub_paths"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|path| path.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    if !stubs.is_empty() {
                        status.push_str(&format!(": {stubs}"));
                    }
                }
                format!(
                    "  {}: {}",
                    worker["program"].as_str().unwrap_or_default(),
                    status
                )
            })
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

fn doctor_is_healthy(paths_healthy: bool, python_available: bool) -> bool {
    paths_healthy && python_available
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
    use super::{doctor_is_healthy, find_executable};
    use std::ffi::{OsStr, OsString};

    #[test]
    fn missing_python_is_not_healthy() {
        assert!(!doctor_is_healthy(true, false));
        assert!(doctor_is_healthy(true, true));
        assert!(!doctor_is_healthy(false, true));
    }

    #[test]
    fn missing_sd_cli_does_not_make_doctor_unhealthy() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let tools = directory.path().join("tools");
        let sd_cli = meais_images::sd_cpp::detect_sd_cli_with(
            None,
            None,
            Some(&tools),
            Some(OsStr::new("")),
        );
        assert!(sd_cli.is_none());
        assert!(doctor_is_healthy(true, true));

        let managed = tools.join("sd-cpp");
        std::fs::create_dir_all(&managed).expect("managed directory");
        let binary = managed.join(if cfg!(windows) {
            "sd-cli.exe"
        } else {
            "sd-cli"
        });
        std::fs::write(&binary, b"fixture").expect("sd-cli fixture");
        assert_eq!(
            meais_images::sd_cpp::detect_sd_cli_with(
                None,
                None,
                Some(&tools),
                Some(OsStr::new("")),
            ),
            Some(binary)
        );
        assert!(doctor_is_healthy(true, true));
    }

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
