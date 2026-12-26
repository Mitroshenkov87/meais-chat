use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{mpsc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::MeaisPaths;

pub const PYTHON_INSTALLER_URL: &str =
    "https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe";
pub const PYTHON_INSTALLER_SHA256: &str =
    "5da012101ba2e17113a9a1cd901e9ce1441086f2b7ecb5de06ec94163899a190";
pub const PYTHON_INSTALLER_ARGS: [&str; 4] = [
    "/passive",
    "InstallAllUsers=0",
    "PrependPath=1",
    "Include_test=0",
];

const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const PYTHON_PROBE_SCRIPT: &str =
    "import sys; print(f'Python {sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}'); print('64-bit' if sys.maxsize > 2**32 else '32-bit')";
const MIN_PYTHON: (u32, u32, u32) = (3, 11, 0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPython {
    pub program: PathBuf,
    pub prefix_args: Vec<String>,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PythonCandidateStatus {
    Found { version: String },
    StoreStub,
    Invalid { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonCandidate {
    pub program: PathBuf,
    pub prefix_args: Vec<String>,
    pub status: PythonCandidateStatus,
}

impl PythonCandidate {
    fn new(program: PathBuf, prefix_args: &[&str]) -> Self {
        Self {
            program,
            prefix_args: prefix_args.iter().map(|arg| (*arg).into()).collect(),
            status: PythonCandidateStatus::Invalid {
                reason: "not checked".into(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PythonStatus {
    Found { path: PathBuf, version: String },
    StoreStubOnly { stub_paths: Vec<PathBuf> },
    NotFound,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonProbe {
    pub status: PythonStatus,
    pub interpreter: Option<ResolvedPython>,
    pub checked: Vec<PythonCandidate>,
}

impl PythonProbe {
    pub fn stub_paths(&self) -> Vec<PathBuf> {
        self.checked
            .iter()
            .filter(|candidate| candidate.status == PythonCandidateStatus::StoreStub)
            .map(|candidate| candidate.program.clone())
            .collect()
    }

    pub fn store_stub_precedes_interpreter(&self) -> bool {
        let Some(interpreter) = &self.interpreter else {
            return false;
        };
        for candidate in &self.checked {
            if candidate.program == interpreter.program
                && candidate.prefix_args == interpreter.prefix_args
            {
                return false;
            }
            if candidate.status == PythonCandidateStatus::StoreStub {
                return true;
            }
        }
        false
    }

    pub fn error_message(&self) -> String {
        python_not_found_message(&self.stub_paths())
    }
}

pub fn is_windows_store_stub_path(path: &str) -> bool {
    let normalized = path.replace('/', "\\").to_ascii_lowercase();
    let components = normalized
        .split('\\')
        .filter(|component| !component.is_empty())
        .collect::<Vec<_>>();
    let Some(file_name) = components.last().copied() else {
        return false;
    };
    if !is_python_alias_name(file_name) {
        return false;
    }
    components.windows(2).any(|pair| {
        let microsoft = pair[0] == "microsoft"
            || pair[0].starts_with("micros~")
            || pair[0].starts_with("microsof~");
        let windows_apps = pair[1] == "windowsapps" || pair[1].starts_with("window~");
        microsoft && windows_apps
    })
}

fn is_python_alias_name(file_name: &str) -> bool {
    if !file_name.ends_with(".exe") {
        return false;
    }
    let Some(stem) = file_name
        .strip_suffix(".exe")
        .and_then(|stem| stem.strip_prefix("python"))
    else {
        return false;
    };
    if stem.is_empty() || stem == "3" {
        return true;
    }
    stem.strip_prefix("3.")
        .is_some_and(|minor| !minor.is_empty() && minor.bytes().all(|byte| byte.is_ascii_digit()))
}

fn is_store_stub_probe_error(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    lower.contains("9009")
        || lower.contains("python was not found")
        || lower.contains("microsoft store")
}

pub fn python_not_found_message(stub_paths: &[PathBuf]) -> String {
    let stub_path = stub_paths
        .first()
        .map(|path| format!(" Detected stub: {}.", path.display()))
        .unwrap_or_default();
    format!(
        "Python 3.11+ (64-bit) was not found. Windows may be using the Microsoft Store python stub (exit code 9009).{stub_path} Install 64-bit Python 3.13 from python.org with 'Add python.exe to PATH', or turn off the python.exe and python3.exe app execution aliases in Settings > Apps > Advanced app settings > App execution aliases."
    )
}

pub fn python_installer_arguments() -> &'static [&'static str] {
    &PYTHON_INSTALLER_ARGS
}

pub fn verify_python_installer_sha256(path: &Path) -> Result<(), String> {
    let mut file = fs::File::open(path)
        .map_err(|error| format!("opening Python installer {}: {error}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("reading Python installer {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let actual = hex::encode(digest.finalize());
    if actual != PYTHON_INSTALLER_SHA256 {
        let _ = fs::remove_file(path);
        return Err(format!(
            "Python installer SHA-256 mismatch: expected {PYTHON_INSTALLER_SHA256}, got {actual}. The downloaded installer was deleted."
        ));
    }
    Ok(())
}

fn worker_cache() -> &'static Mutex<HashMap<String, ResolvedPython>> {
    static CACHE: OnceLock<Mutex<HashMap<String, ResolvedPython>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn worker_resolution_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

pub fn clear_python_cache() {
    if let Ok(mut cache) = worker_cache().lock() {
        cache.clear();
    }
}

pub fn probe_python() -> PythonProbe {
    clear_python_cache();
    probe_candidates_with(python_candidates(), probe_candidate_version)
}

pub fn resolve_python_worker() -> Result<ResolvedPython, String> {
    resolve_python_for_worker("default")
}

pub fn resolve_python_for_worker(worker: &str) -> Result<ResolvedPython, String> {
    let key = normalize_python_worker_name(worker);
    let cached = || {
        worker_cache()
            .lock()
            .ok()
            .and_then(|cache| cache.get(&key).cloned())
    };
    if let Some(resolved) = cached() {
        return Ok(resolved);
    }
    let _resolution_guard = worker_resolution_lock()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(resolved) = cached() {
        return Ok(resolved);
    }
    let resolved = resolve_python_for_worker_uncached(&key)?;
    if let Ok(mut cache) = worker_cache().lock() {
        cache.insert(key, resolved.clone());
    }
    Ok(resolved)
}

fn resolve_python_for_worker_uncached(worker: &str) -> Result<ResolvedPython, String> {
    let home = MeaisPaths::resolve()
        .ok()
        .map(|paths| paths.home().to_path_buf());
    let data_dir = std::env::var_os("MEAIS_DATA_DIR")
        .filter(|directory| !directory.is_empty())
        .map(PathBuf::from)
        .or_else(|| home.clone());
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let path = std::env::var_os("PATH");
    let tools = MeaisPaths::resolve().ok().map(|paths| paths.tools());
    let extensions = executable_extensions();
    let mut candidates = worker_python_candidates_with(
        worker,
        home.as_deref(),
        |name| std::env::var_os(name),
        WorkerSearchPaths {
            tools: tools.as_deref(),
            path: path.as_deref(),
            data_dir: data_dir.as_deref(),
            exe_dir: exe_dir.as_deref(),
        },
        &extensions,
    );
    candidates
        .sort_by_key(|candidate| is_windows_store_stub_path(&candidate.program.to_string_lossy()));
    let probe = probe_candidates_with(candidates, probe_candidate_version);
    probe.interpreter.clone().ok_or_else(|| {
        worker_resolution_error(
            worker,
            data_dir.as_deref(),
            home.as_deref(),
            exe_dir.as_deref(),
            &probe,
        )
    })
}

fn worker_resolution_error(
    worker: &str,
    data_dir: Option<&Path>,
    home: Option<&Path>,
    exe_dir: Option<&Path>,
    probe: &PythonProbe,
) -> String {
    let stub_detail = if probe.stub_paths().is_empty() {
        String::new()
    } else {
        format!(" Store-stub executables: {:?}.", probe.stub_paths())
    };
    let env_var = worker_python_env_var(worker);
    let checked = probe
        .checked
        .iter()
        .map(|candidate| candidate.program.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mut locations = Vec::new();
    if supports_worker_venv_discovery(worker) {
        for root in [data_dir, home].into_iter().flatten() {
            locations.extend([
                root.join("venvs").join(worker),
                root.join("venvs").join("tts"),
            ]);
        }
        if home.is_none() {
            locations.push(PathBuf::from("MEAIS_HOME/venvs"));
        }
        if let Some(exe_dir) = exe_dir {
            locations.extend([
                exe_dir.join("venvs").join(worker),
                exe_dir.join("venvs").join("tts"),
                exe_dir.join("venv-tts"),
                exe_dir.join(".venv"),
                exe_dir.join("venv"),
            ]);
        }
    }
    let locations = locations
        .into_iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "Python 3.11+ (64-bit) was not found for worker '{worker}'. Checked: {}.{stub_detail} Venv locations searched: {}. Set {env_var}=/path/to/venv/bin/python or create {}/venvs/{worker} (containing its bin/python). MEAIS_PYTHON and PATH are also checked as fallbacks.",
        if checked.is_empty() { "no usable candidates" } else { &checked },
        if locations.is_empty() { "no applicable worker venvs" } else { &locations },
        data_dir
            .or(home)
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "<data-dir>".into()),
    )
}

pub fn normalize_python_worker_name(worker: &str) -> String {
    let mut normalized = String::new();
    let mut previous_underscore = false;
    for character in worker.trim().chars() {
        let mapped = if character.is_ascii_alphanumeric() {
            character.to_ascii_lowercase()
        } else {
            '_'
        };
        if mapped == '_' {
            if previous_underscore || normalized.is_empty() {
                continue;
            }
            previous_underscore = true;
        } else {
            previous_underscore = false;
        }
        normalized.push(mapped);
    }
    while normalized.ends_with('_') {
        normalized.pop();
    }
    if normalized.is_empty() {
        "default".into()
    } else {
        normalized
    }
}

pub fn worker_python_env_var(worker: &str) -> String {
    format!(
        "MEAIS_PYTHON_{}",
        normalize_python_worker_name(worker).to_ascii_uppercase()
    )
}

pub fn worker_venv_python(home: &Path, worker: &str) -> Option<PathBuf> {
    let venv = home
        .join("venvs")
        .join(normalize_python_worker_name(worker));
    let relative_paths: [(&str, &str); 2] = if cfg!(windows) {
        [("Scripts", "python.exe"), ("bin", "python")]
    } else {
        [("bin", "python"), ("Scripts", "python.exe")]
    };
    relative_paths
        .into_iter()
        .map(|(directory, executable)| venv.join(directory).join(executable))
        .find(|path| path.is_file())
}

fn probe_candidates_with<F>(candidates: Vec<PythonCandidate>, mut probe: F) -> PythonProbe
where
    F: FnMut(&PythonCandidate) -> Result<String, String>,
{
    let mut checked = Vec::new();
    let mut stub_paths = Vec::new();
    for mut candidate in candidates {
        match probe(&candidate).and_then(|version| {
            if python_version_tuple(&version).is_some_and(is_compatible_python_version) {
                Ok(version)
            } else {
                Err(format!(
                    "unsupported Python version ({version}); need Python >= 3.11"
                ))
            }
        }) {
            Ok(version) => {
                let label = python_version_label(&version).unwrap_or_else(|| version.clone());
                candidate.status = PythonCandidateStatus::Found {
                    version: label.clone(),
                };
                let interpreter = ResolvedPython {
                    program: candidate.program.clone(),
                    prefix_args: candidate.prefix_args.clone(),
                    version: label.clone(),
                };
                checked.push(candidate);
                return PythonProbe {
                    status: PythonStatus::Found {
                        path: interpreter.program.clone(),
                        version: label,
                    },
                    interpreter: Some(interpreter),
                    checked,
                };
            }
            Err(reason) => {
                if is_windows_store_stub_path(&candidate.program.to_string_lossy())
                    || is_store_stub_probe_error(&reason)
                {
                    candidate.status = PythonCandidateStatus::StoreStub;
                    if !stub_paths.contains(&candidate.program) {
                        stub_paths.push(candidate.program.clone());
                    }
                } else {
                    candidate.status = PythonCandidateStatus::Invalid { reason };
                }
                checked.push(candidate);
            }
        }
    }
    let status = if stub_paths.is_empty() {
        PythonStatus::NotFound
    } else {
        PythonStatus::StoreStubOnly { stub_paths }
    };
    PythonProbe {
        status,
        interpreter: None,
        checked,
    }
}

fn probe_candidate_version(candidate: &PythonCandidate) -> Result<String, String> {
    probe_candidate_version_with_timeout(candidate, PROBE_TIMEOUT)
}

fn probe_candidate_version_with_timeout(
    candidate: &PythonCandidate,
    timeout: Duration,
) -> Result<String, String> {
    let mut command = Command::new(&candidate.program);
    command
        .args(&candidate.prefix_args)
        .arg("-c")
        .arg(PYTHON_PROBE_SCRIPT)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command
        .spawn()
        .map_err(|error| format!("could not start: {error}"))?;
    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("probe stdout was not piped".into());
    };
    let Some(mut stderr) = child.stderr.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("probe stderr was not piped".into());
    };
    let (stdout_tx, stdout_rx) = mpsc::channel();
    let (stderr_tx, stderr_rx) = mpsc::channel();
    thread::spawn(move || {
        let mut buffer = Vec::new();
        let result = stdout.read_to_end(&mut buffer).map(|_| buffer);
        let _ = stdout_tx.send(result);
    });
    thread::spawn(move || {
        let mut buffer = Vec::new();
        let result = stderr.read_to_end(&mut buffer).map(|_| buffer);
        let _ = stderr_tx.send(result);
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(25)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("probe timed out after {timeout:?}"));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("could not wait for Python probe: {error}"));
            }
        }
    };
    let remaining = deadline.saturating_duration_since(Instant::now());
    let stdout = receive_pipe(&stdout_rx, remaining, "stdout")?;
    let remaining = deadline.saturating_duration_since(Instant::now());
    let stderr = receive_pipe(&stderr_rx, remaining, "stderr")?;
    let output = Output {
        status,
        stdout,
        stderr,
    };
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr);
        let detail = detail.trim();
        let code = output
            .status
            .code()
            .map(|code| code.to_string())
            .unwrap_or_else(|| "unknown".into());
        return Err(if detail.is_empty() {
            format!("probe exited with code {code}")
        } else {
            format!("probe exited with code {code}: {detail}")
        });
    }
    parse_python_probe_output(&output.stdout)
}

fn receive_pipe(
    receiver: &mpsc::Receiver<std::io::Result<Vec<u8>>>,
    timeout: Duration,
    name: &str,
) -> Result<Vec<u8>, String> {
    receiver
        .recv_timeout(timeout.max(Duration::from_millis(1)))
        .map_err(|error| format!("could not read probe {name} within timeout ({error})"))?
        .map_err(|error| format!("reading probe {name}: {error}"))
}

fn parse_python_version(output: &[u8]) -> Option<String> {
    String::from_utf8_lossy(output)
        .lines()
        .map(str::trim)
        .find_map(python_version_label)
}

fn python_version_tuple(version: &str) -> Option<(u32, u32, u32)> {
    let trimmed = version.trim();
    let raw = trimmed
        .strip_prefix("Python")
        .map(str::trim_start)
        .unwrap_or(trimmed);
    let token = raw.split_whitespace().next()?;
    if raw.len() != token.len() && raw[token.len()..].chars().any(|c| c.is_alphanumeric()) {
        return None;
    }
    let mut parts = token.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    let patch = parts.next()?.parse::<u32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn is_compatible_python_version(version: (u32, u32, u32)) -> bool {
    version >= MIN_PYTHON
}

fn python_version_label(version: &str) -> Option<String> {
    let (major, minor, patch) = python_version_tuple(version)?;
    Some(format!("Python {major}.{minor}.{patch}"))
}

fn parse_python_probe_output(output: &[u8]) -> Result<String, String> {
    let text = String::from_utf8_lossy(output);
    let version = parse_python_version(output)
        .ok_or_else(|| "probe did not print a valid Python version".to_string())?;
    let bits = text
        .lines()
        .map(str::trim)
        .find_map(|line| match line {
            "64-bit" => Some(64),
            "32-bit" => Some(32),
            _ => None,
        })
        .ok_or_else(|| "probe did not report interpreter pointer width".to_string())?;
    if bits != 64 {
        return Err("32-bit Python is not supported; install 64-bit Python 3.11+".into());
    }
    let tuple = python_version_tuple(&version).expect("label came from parsed version");
    if !is_compatible_python_version(tuple) {
        return Err(format!(
            "unsupported {version}; Python 3.11+ (64-bit) is required"
        ));
    }
    Ok(version)
}

fn python_candidates() -> Vec<PythonCandidate> {
    let path = std::env::var_os("PATH");
    let tools = MeaisPaths::resolve().ok().map(|paths| paths.tools());
    let extensions = executable_extensions();
    let mut candidates = system_python_candidates_with(
        std::env::var_os("MEAIS_PYTHON").filter(|value| !value.is_empty()),
        tools.as_deref(),
        path.as_deref(),
        &extensions,
    );
    dedup_candidates(&mut candidates);
    candidates
}

#[derive(Clone, Copy, Default)]
struct WorkerSearchPaths<'a> {
    tools: Option<&'a Path>,
    path: Option<&'a OsStr>,
    data_dir: Option<&'a Path>,
    exe_dir: Option<&'a Path>,
}

fn worker_python_candidates_with<F>(
    worker: &str,
    home: Option<&Path>,
    get_env: F,
    search: WorkerSearchPaths<'_>,
    extensions: &[OsString],
) -> Vec<PythonCandidate>
where
    F: Fn(&str) -> Option<OsString>,
{
    let mut candidates = Vec::new();
    let worker_env = worker_python_env_var(worker);
    if let Some(value) = get_env(&worker_env).filter(|value| !value.is_empty()) {
        candidates.push(override_candidate(
            value,
            search.tools,
            search.path,
            extensions,
        ));
    }
    if supports_worker_venv_discovery(worker) {
        for root in [search.data_dir, home].into_iter().flatten() {
            for role in [worker, "tts"] {
                if let Some(venv_python) = worker_venv_python(root, role) {
                    candidates.push(PythonCandidate::new(venv_python, &[]));
                }
            }
        }
        if let Some(exe_dir) = search.exe_dir {
            let names = [
                worker,
                "tts",
                "venv-tts",
                &format!("venv-{}", worker.replace('_', "-")),
                ".venv",
                "venv",
            ];
            let mut paths = Vec::new();
            for name in names {
                for relative in ["bin/python", "bin/python3", "Scripts/python.exe"] {
                    let venv = if name == ".venv" || name == "venv" || name.starts_with("venv-") {
                        exe_dir.join(name)
                    } else {
                        exe_dir.join("venvs").join(name)
                    };
                    let candidate = venv.join(relative);
                    if candidate.is_file() && !paths.contains(&candidate) {
                        paths.push(candidate);
                    }
                }
            }
            candidates.extend(
                paths
                    .into_iter()
                    .map(|path| PythonCandidate::new(path, &[])),
            );
        }
    }
    candidates.extend(system_python_candidates_with(
        get_env("MEAIS_PYTHON").filter(|value| !value.is_empty()),
        search.tools,
        search.path,
        extensions,
    ));
    dedup_candidates(&mut candidates);
    candidates
}

fn supports_worker_venv_discovery(worker: &str) -> bool {
    matches!(
        normalize_python_worker_name(worker).as_str(),
        "books" | "books_tts" | "tts" | "dubbing" | "dubbing_tts" | "images"
    )
}

fn system_python_candidates_with(
    global_override: Option<OsString>,
    tools: Option<&Path>,
    path: Option<&OsStr>,
    extensions: &[OsString],
) -> Vec<PythonCandidate> {
    let mut candidates = Vec::new();
    if let Some(value) = global_override {
        candidates.push(override_candidate(value, tools, path, extensions));
    }

    #[cfg(windows)]
    {
        for (program, prefix_args) in [
            ("python3", &[][..]),
            ("python", &[][..]),
            ("py", &["-3"][..]),
        ] {
            candidates.extend(
                find_all_executables(Path::new(program), tools, path, extensions)
                    .into_iter()
                    .map(|program| PythonCandidate::new(program, prefix_args)),
            );
        }
        candidates.extend(standard_windows_candidates());
    }

    #[cfg(not(windows))]
    {
        for program in [
            "python3.13",
            "python3.12",
            "python3.11",
            "python3",
            "python",
        ] {
            candidates.extend(
                find_all_executables(Path::new(program), tools, path, extensions)
                    .into_iter()
                    .map(|program| PythonCandidate::new(program, &[])),
            );
        }
    }

    dedup_candidates(&mut candidates);
    candidates
}

fn dedup_candidates(candidates: &mut Vec<PythonCandidate>) {
    let mut seen = HashSet::new();
    candidates.retain(|candidate| {
        seen.insert((candidate.program.clone(), candidate.prefix_args.clone()))
    });
}

fn override_candidate(
    value: OsString,
    tools: Option<&Path>,
    path: Option<&OsStr>,
    extensions: &[OsString],
) -> PythonCandidate {
    let override_path = PathBuf::from(value);
    let resolved = if has_directory(&override_path) {
        Some(override_path.clone())
    } else {
        find_executable(&override_path, tools, path, extensions)
    };
    PythonCandidate::new(resolved.unwrap_or(override_path), &[])
}

#[cfg(windows)]
fn standard_windows_candidates() -> Vec<PythonCandidate> {
    let program_files = std::env::var_os("PROGRAMFILES").map(PathBuf::from);
    let local_app_data = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    let mut candidates = standard_windows_candidates_from(program_files, local_app_data.clone());
    candidates.extend(windows_py_launcher_candidates(local_app_data.as_deref()));
    dedup_candidates(&mut candidates);
    candidates
}

#[cfg_attr(not(windows), allow(dead_code))]
fn standard_windows_candidates_from(
    program_files: Option<PathBuf>,
    local_app_data: Option<PathBuf>,
) -> Vec<PythonCandidate> {
    let mut roots = Vec::new();
    if let Some(program_files) = program_files {
        roots.push(program_files);
    }
    if let Some(local_app_data) = &local_app_data {
        roots.push(local_app_data.join("Programs").join("Python"));
        roots.push(local_app_data.join("Python"));
        roots.push(local_app_data.join("Python").join("PythonCore"));
    }
    let mut installs = Vec::new();
    for root in roots {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let directory = entry.path();
            if !directory.is_dir() {
                continue;
            }
            let name = directory
                .file_name()
                .and_then(OsStr::to_str)
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !(name.starts_with("python") || name.starts_with("pythoncore")) {
                continue;
            }
            let program = directory.join("python.exe");
            if program.is_file() {
                installs.push((install_sort_key(&directory), program));
            }
        }
    }
    installs.sort_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    installs
        .into_iter()
        .map(|(_, program)| PythonCandidate::new(program, &[]))
        .collect()
}

#[cfg_attr(not(windows), allow(dead_code))]
fn install_sort_key(directory: &Path) -> (u32, u32, u32) {
    let name = directory
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or_default();
    let groups = name
        .split(|character: char| !character.is_ascii_digit())
        .filter(|group| !group.is_empty())
        .collect::<Vec<_>>();
    if groups.len() >= 2 {
        return (
            groups[0].parse().unwrap_or(0),
            groups[1].parse().unwrap_or(0),
            groups
                .get(2)
                .and_then(|group| group.parse().ok())
                .unwrap_or(0),
        );
    }
    let Some(digits) = groups.first().copied() else {
        return (0, 0, 0);
    };
    if digits.len() >= 2 {
        let (major, minor) = digits.split_at(1);
        (major.parse().unwrap_or(0), minor.parse().unwrap_or(0), 0)
    } else {
        (0, 0, 0)
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn windows_py_launcher_candidates(local_app_data: Option<&Path>) -> Vec<PythonCandidate> {
    let Some(local_app_data) = local_app_data else {
        return Vec::new();
    };
    [
        local_app_data
            .join("Programs")
            .join("Python")
            .join("Launcher")
            .join("py.exe"),
        local_app_data.join("Python").join("bin").join("py.exe"),
        local_app_data.join("Python").join("py.exe"),
    ]
    .into_iter()
    .filter(|path| path.is_file())
    .map(|path| PythonCandidate::new(path, &["-3"]))
    .collect()
}

fn has_directory(path: &Path) -> bool {
    path.components().count() > 1 || path.to_string_lossy().contains(['/', '\\'])
}

fn find_executable(
    program: &Path,
    tools: Option<&Path>,
    path: Option<&OsStr>,
    extensions: &[OsString],
) -> Option<PathBuf> {
    find_all_executables(program, tools, path, extensions)
        .into_iter()
        .next()
}

fn find_all_executables(
    program: &Path,
    tools: Option<&Path>,
    path: Option<&OsStr>,
    extensions: &[OsString],
) -> Vec<PathBuf> {
    if has_directory(program) {
        return executable_candidates(program, extensions)
            .into_iter()
            .filter(|candidate| candidate.is_file())
            .collect();
    }
    tools
        .into_iter()
        .map(Path::to_path_buf)
        .chain(
            path.into_iter()
                .flat_map(|path| std::env::split_paths(path).collect::<Vec<_>>()),
        )
        .flat_map(|directory| executable_candidates(&directory.join(program), extensions))
        .filter(|candidate| candidate.is_file())
        .collect()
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
    use super::*;

    fn candidate(path: &str, prefix_args: &[&str]) -> PythonCandidate {
        PythonCandidate::new(PathBuf::from(path), prefix_args)
    }

    #[test]
    fn detects_store_stub_alias_paths_without_matching_real_store_packages() {
        for path in [
            r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\python3.exe",
            r"c:/users/x/appdata/local/microsoft/windowsapps/python.exe",
            r"C:\USERS\X\APPDATA\LOCAL\MICROSOFT\WINDOWSAPPS\PYTHON3.EXE",
            r"C:\Users\X~1\AppData\Local\MICROS~1\WINDOW~1\python.exe",
            r"C:\Users\X~1\AppData\Local\MICROS~1\WINDOW~1\python3.exe",
        ] {
            assert!(is_windows_store_stub_path(path), "{path}");
        }
        for path in [
            r"C:\Program Files\Python313\python.exe",
            r"C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.13_3.13.0.0_x64__qbz5n2kfra8p0\python.exe",
            r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\py.exe",
            r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\python.exe.bak",
            r"C:\meais-venv\Scripts\python.exe",
            "/usr/bin/python3",
        ] {
            assert!(!is_windows_store_stub_path(path), "{path}");
        }
    }

    #[test]
    fn resolution_probes_store_alias_and_uses_real_store_python() {
        let alias = r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\python3.exe";
        let real_store = r"C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.13_3.13.0.0_x64__qbz5n2kfra8p0\python.exe";
        let probe = probe_candidates_with(
            vec![candidate(alias, &[]), candidate(real_store, &[])],
            |candidate| {
                assert_eq!(candidate.program, PathBuf::from(alias));
                Ok("Python 3.13.17".into())
            },
        );
        assert!(probe.interpreter.is_some());
        assert!(probe.stub_paths().is_empty());

        let probe = probe_candidates_with(
            vec![candidate(alias, &[]), candidate(real_store, &[])],
            |candidate| {
                if candidate.program == Path::new(alias) {
                    Err("probe exited with code 9009: Python was not found".into())
                } else {
                    Ok("Python 3.13.17".into())
                }
            },
        );
        assert_eq!(
            probe.interpreter,
            Some(ResolvedPython {
                program: PathBuf::from(real_store),
                prefix_args: Vec::new(),
                version: "Python 3.13.17".into(),
            })
        );
    }

    #[test]
    fn stub_only_resolution_reports_the_store_stub() {
        let stub = r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\python3.exe";
        let short_stub = r"C:\Users\X~1\AppData\Local\MICROS~1\WINDOW~1\python.exe";
        let probe = probe_candidates_with(
            vec![candidate(stub, &[]), candidate(short_stub, &[])],
            |_| Err("exit code 9009".into()),
        );
        assert!(matches!(probe.status, PythonStatus::StoreStubOnly { .. }));
        let error = resolve_probe(probe).expect_err("stub is not a real Python");
        assert!(error.contains("Microsoft Store python stub"));
        assert!(error.contains(stub));
        assert!(error.contains("9009"));
    }

    #[test]
    fn py_launcher_is_a_real_python_with_a_prefix_argument() {
        let launcher = r"C:\Windows\py.exe";
        let probe = probe_candidates_with(vec![candidate(launcher, &["-3"])], |_| {
            Ok("Python 3.13.17".into())
        });
        let resolved = resolve_probe(probe).expect("py launcher");
        assert_eq!(resolved.program, PathBuf::from(launcher));
        assert_eq!(resolved.prefix_args, vec!["-3"]);
    }

    #[test]
    fn version_and_arch_validation_rejects_old_32_bit_and_garbage() {
        assert_eq!(
            parse_python_version(b"Python 3.13.17\n"),
            Some("Python 3.13.17".into())
        );
        assert_eq!(parse_python_version(b""), None);
        assert_eq!(
            parse_python_version(b"Python was not found; run without arguments"),
            None
        );
        assert_eq!(parse_python_version(b"Python 3.13\n"), None);
        assert_eq!(parse_python_version(b"Python 3.13.17rc1\n"), None);

        assert!(python_version_tuple("3.10.14").is_some_and(|v| !is_compatible_python_version(v)));
        assert!(python_version_tuple("Python 3.11.0").is_some_and(is_compatible_python_version));
        assert!(python_version_tuple("Python 3.13.17").is_some_and(is_compatible_python_version));
        assert!(
            python_version_tuple("Python 2.7.18").is_some_and(|v| !is_compatible_python_version(v))
        );
        assert!(python_version_tuple("garbage").is_none());
        assert!(python_version_tuple("3.11").is_none());
        assert!(python_version_tuple("3.11.0 extra").is_none());

        assert_eq!(
            parse_python_probe_output(b"Python 3.13.17\n64-bit\n"),
            Ok("Python 3.13.17".into())
        );
        assert!(parse_python_probe_output(b"Python 3.13.17\n32-bit\n")
            .unwrap_err()
            .contains("32-bit"));
        assert!(parse_python_probe_output(b"Python 3.10.11\n64-bit\n").is_err());
        assert!(parse_python_probe_output(b"garbage\n").is_err());

        let probe = probe_candidates_with(
            vec![
                candidate("/fake/python310", &[]),
                candidate("/fake/python32", &[]),
                candidate("/fake/python313", &[]),
            ],
            |candidate| match candidate.program.to_str().unwrap() {
                "/fake/python310" => Ok("Python 3.10.11".into()),
                "/fake/python32" => Err("32-bit Python is not supported".into()),
                _ => Ok("Python 3.13.17".into()),
            },
        );
        assert_eq!(
            probe
                .interpreter
                .as_ref()
                .map(|python| python.program.to_str().unwrap()),
            Some("/fake/python313")
        );
    }

    #[cfg(unix)]
    #[test]
    fn hanging_python_probe_is_killed_at_timeout() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().expect("temp directory");
        let script = directory.path().join("hung-python");
        fs::write(&script, b"#!/bin/sh\nsleep 5\n").expect("script");
        let mut permissions = fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&script, permissions).unwrap();
        let candidate = PythonCandidate::new(script, &[]);
        let started = Instant::now();
        let error = probe_candidate_version_with_timeout(&candidate, Duration::from_millis(200))
            .expect_err("hung probe must time out");
        assert!(error.contains("timed out"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn windows_discovery_includes_user_launchers_and_sorts_newest_first() {
        let directory = tempfile::tempdir().expect("temp directory");
        let local = directory.path().join("Local");
        let pf = directory.path().join("Program Files");
        for relative in [
            "Programs/Python/Python311/python.exe",
            "Programs/Python/Python313/python.exe",
            "Python/pythoncore-3.12-64/python.exe",
        ] {
            let path = local.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"").unwrap();
        }
        let pf_old = pf.join("Python310/python.exe");
        fs::create_dir_all(pf_old.parent().unwrap()).unwrap();
        fs::write(pf_old, b"").unwrap();
        let launcher = local.join("Programs/Python/Launcher/py.exe");
        fs::create_dir_all(launcher.parent().unwrap()).unwrap();
        fs::write(&launcher, b"").unwrap();

        let installs = standard_windows_candidates_from(Some(pf.clone()), Some(local.clone()));
        assert_eq!(
            installs
                .iter()
                .map(|candidate| candidate.program.clone())
                .collect::<Vec<_>>(),
            vec![
                local.join("Programs/Python/Python313/python.exe"),
                local.join("Python/pythoncore-3.12-64/python.exe"),
                local.join("Programs/Python/Python311/python.exe"),
                pf.join("Python310/python.exe"),
            ]
        );

        let launchers = windows_py_launcher_candidates(Some(&local));
        assert_eq!(launchers.len(), 1);
        assert_eq!(launchers[0].prefix_args, vec!["-3"]);
        assert_eq!(launchers[0].program, launcher);
    }

    #[test]
    fn worker_candidates_honor_override_then_venv_then_global_fallback() {
        let directory = tempfile::tempdir().expect("temp directory");
        let home = directory.path();
        let venv_python = home.join("venvs").join("tts").join("bin").join("python");
        let windows_venv_python = home
            .join("venvs")
            .join("tts")
            .join("Scripts")
            .join("python.exe");
        let venv_file = if cfg!(windows) {
            &windows_venv_python
        } else {
            &venv_python
        };
        fs::create_dir_all(venv_file.parent().unwrap()).unwrap();
        fs::write(venv_file, b"python").unwrap();

        let override_path = home.join("custom-python");
        let global_path = home.join("global-python");
        let extensions = vec![OsString::new()];
        let candidates = worker_python_candidates_with(
            "tts",
            Some(home),
            |name| match name {
                "MEAIS_PYTHON_TTS" => Some(override_path.as_os_str().to_os_string()),
                "MEAIS_PYTHON" => Some(global_path.as_os_str().to_os_string()),
                _ => None,
            },
            WorkerSearchPaths::default(),
            &extensions,
        );
        assert_eq!(candidates[0].program, override_path);
        assert_eq!(candidates[1].program, *venv_file);
        assert_eq!(candidates[2].program, global_path);

        let without_override = worker_python_candidates_with(
            "tts",
            Some(home),
            |name| (name == "MEAIS_PYTHON").then(|| global_path.as_os_str().to_os_string()),
            WorkerSearchPaths::default(),
            &extensions,
        );
        assert_eq!(without_override[0].program, *venv_file);
        assert_eq!(without_override[1].program, global_path);

        assert_eq!(worker_python_env_var("image-gen"), "MEAIS_PYTHON_IMAGE_GEN");
        assert_eq!(normalize_python_worker_name(" Books / TTS "), "books_tts");
    }

    #[test]
    fn worker_candidates_discover_data_dir_and_executable_venvs() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let data_dir = directory.path().join("custom-data");
        let home = directory.path().join("home");
        let exe_dir = directory.path().join("bin");
        let data_books = data_dir.join("venvs/books/bin/python");
        let data_tts = data_dir.join("venvs/tts/bin/python");
        let home_tts = home.join("venvs/tts/bin/python");
        let sibling_tts = exe_dir.join("venvs/tts/bin/python");
        let sibling_short = exe_dir.join("venv-tts/bin/python");
        for path in [
            &data_books,
            &data_tts,
            &home_tts,
            &sibling_tts,
            &sibling_short,
        ] {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"python").unwrap();
        }
        let global = PathBuf::from("python3");
        let candidates = worker_python_candidates_with(
            "books",
            Some(&home),
            |name| (name == "MEAIS_PYTHON").then(|| global.clone().into_os_string()),
            WorkerSearchPaths {
                data_dir: Some(&data_dir),
                exe_dir: Some(&exe_dir),
                ..WorkerSearchPaths::default()
            },
            &[OsString::new()],
        );
        assert_eq!(candidates[0].program, data_books);
        assert_eq!(candidates[1].program, data_tts);
        assert_eq!(candidates[2].program, home_tts);
        assert!(candidates
            .iter()
            .any(|candidate| candidate.program == sibling_tts));
        assert!(candidates
            .iter()
            .any(|candidate| candidate.program == sibling_short));
    }

    #[test]
    fn worker_discovery_keeps_override_first_and_does_not_assume_sibling_venvs_for_images() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let data_dir = directory.path().join("data");
        let override_path = directory.path().join("chosen-python");
        let venv = data_dir.join("venvs/tts/bin/python");
        fs::create_dir_all(venv.parent().unwrap()).unwrap();
        fs::write(&venv, b"python").unwrap();
        let candidates = worker_python_candidates_with(
            "books",
            None,
            |name| (name == "MEAIS_PYTHON_BOOKS").then(|| override_path.clone().into_os_string()),
            WorkerSearchPaths {
                data_dir: Some(&data_dir),
                ..WorkerSearchPaths::default()
            },
            &[OsString::new()],
        );
        assert_eq!(candidates[0].program, override_path);
        assert_eq!(candidates[1].program, venv);

        let images = worker_python_candidates_with(
            "image-gen",
            None,
            |_| None,
            WorkerSearchPaths {
                data_dir: Some(&data_dir),
                ..WorkerSearchPaths::default()
            },
            &[OsString::new()],
        );
        assert!(!images.iter().any(|candidate| candidate.program == venv));
    }

    #[test]
    fn worker_error_lists_injected_locations_and_actionable_override() {
        let probe = probe_candidates_with(Vec::new(), |_| {
            panic!("there are no Python candidates to probe")
        });
        let error = worker_resolution_error(
            "books",
            Some(Path::new("/custom/data")),
            Some(Path::new("/home/meais")),
            Some(Path::new("/usr/bin")),
            &probe,
        );
        let normalized = error.replace('\\', "/");
        for expected in [
            "MEAIS_PYTHON_BOOKS=/path/to/venv/bin/python",
            "/custom/data/venvs/books",
            "/custom/data/venvs/tts",
            "/home/meais/venvs/books",
            "/usr/bin/venv-tts",
            "/usr/bin/.venv",
            "/usr/bin/venv",
            "MEAIS_PYTHON and PATH",
        ] {
            assert!(normalized.contains(expected), "missing {expected}: {error}");
        }
    }

    #[test]
    fn worker_cache_is_keyed_and_clearable() {
        clear_python_cache();
        let cache = worker_cache();
        let first = ResolvedPython {
            program: PathBuf::from("/fake/python-a"),
            prefix_args: Vec::new(),
            version: "Python 3.13.17".into(),
        };
        let second = ResolvedPython {
            program: PathBuf::from("/fake/python-b"),
            prefix_args: Vec::new(),
            version: "Python 3.12.8".into(),
        };
        {
            let mut entries = cache.lock().unwrap();
            entries.insert("images".into(), first.clone());
            entries.insert("books".into(), second.clone());
        }
        assert_eq!(cache.lock().unwrap().get("images").cloned(), Some(first));
        assert_eq!(cache.lock().unwrap().get("books").cloned(), Some(second));
        clear_python_cache();
        assert!(cache.lock().unwrap().is_empty());
    }

    #[test]
    fn installer_download_is_pinned_per_user_and_arguments_are_silent() {
        assert_eq!(
            PYTHON_INSTALLER_URL,
            "https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe"
        );
        assert_eq!(
            PYTHON_INSTALLER_SHA256,
            "5da012101ba2e17113a9a1cd901e9ce1441086f2b7ecb5de06ec94163899a190"
        );
        assert_eq!(
            python_installer_arguments(),
            [
                "/passive",
                "InstallAllUsers=0",
                "PrependPath=1",
                "Include_test=0"
            ]
        );
    }

    #[test]
    fn installer_sha256_mismatch_is_rejected_and_deleted() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let installer = directory.path().join("python-installer.exe");
        fs::write(&installer, b"not the official installer").expect("installer fixture");
        let error = verify_python_installer_sha256(&installer).expect_err("hash mismatch");
        assert!(error.contains("SHA-256 mismatch"));
        assert!(!installer.exists());
    }

    fn resolve_probe(probe: PythonProbe) -> Result<ResolvedPython, String> {
        probe
            .interpreter
            .clone()
            .ok_or_else(|| probe.error_message())
    }
}
