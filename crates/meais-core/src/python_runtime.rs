use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::MeaisPaths;

pub const PYTHON_INSTALLER_URL: &str =
    "https://www.python.org/ftp/python/3.15.3/python-3.15.3-amd64.exe";
pub const PYTHON_INSTALLER_SHA256: &str =
    "fe13ff24929b14629d05df373260205465162c847e940ecd00afe7a30b182403";
pub const PYTHON_INSTALLER_ARGS: [&str; 4] = [
    "/passive",
    "InstallAllUsers=1",
    "PrependPath=1",
    "Include_test=0",
];

const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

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
    path.replace('/', "\\")
        .to_ascii_lowercase()
        .contains("microsoft\\windowsapps")
}

pub fn python_not_found_message(stub_paths: &[PathBuf]) -> String {
    let stub_path = stub_paths
        .first()
        .map(|path| format!(" Detected stub: {}.", path.display()))
        .unwrap_or_default();
    format!(
        "Python was not found. Windows is using the Microsoft Store python stub (exit code 9009).{stub_path} Install Python from python.org with 'Add python.exe to PATH', or turn off the python.exe and python3.exe app execution aliases in Settings > Apps > Advanced app settings > App execution aliases."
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

pub fn probe_python() -> PythonProbe {
    probe_candidates_with(python_candidates(), |candidate| {
        probe_candidate_version(candidate)
    })
}

pub fn resolve_python_worker() -> Result<ResolvedPython, String> {
    let probe = probe_python();
    probe.interpreter.clone().ok_or_else(|| {
        #[cfg(windows)]
        {
            probe.error_message()
        }
        #[cfg(not(windows))]
        {
            "Python 3 was not found. Install Python 3 and ensure python3 or python is on PATH, or set MEAIS_PYTHON to its executable path.".into()
        }
    })
}

fn probe_candidates_with<F>(candidates: Vec<PythonCandidate>, mut probe: F) -> PythonProbe
where
    F: FnMut(&PythonCandidate) -> Result<String, String>,
{
    let mut checked = Vec::new();
    let mut stub_paths = Vec::new();
    for mut candidate in candidates {
        if is_windows_store_stub_path(&candidate.program.to_string_lossy()) {
            candidate.status = PythonCandidateStatus::StoreStub;
            stub_paths.push(candidate.program.clone());
            checked.push(candidate);
            continue;
        }
        match probe(&candidate) {
            Ok(version) => {
                candidate.status = PythonCandidateStatus::Found {
                    version: version.clone(),
                };
                let interpreter = ResolvedPython {
                    program: candidate.program.clone(),
                    prefix_args: candidate.prefix_args.clone(),
                    version: version.clone(),
                };
                checked.push(candidate);
                return PythonProbe {
                    status: PythonStatus::Found {
                        path: interpreter.program.clone(),
                        version,
                    },
                    interpreter: Some(interpreter),
                    checked,
                };
            }
            Err(reason) => {
                candidate.status = PythonCandidateStatus::Invalid { reason };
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
    let mut command = Command::new(&candidate.program);
    command
        .args(&candidate.prefix_args)
        .arg("--version")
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
    let deadline = Instant::now() + PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(25));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("--version timed out after {PROBE_TIMEOUT:?}"));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("could not wait for --version: {error}"));
            }
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|error| format!("could not read --version output: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "--version exited with code {}",
            output
                .status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "unknown".into())
        ));
    }
    parse_python_version(&output.stdout)
        .or_else(|| parse_python_version(&output.stderr))
        .ok_or_else(|| "--version did not print a Python 3 version".into())
}

fn parse_python_version(output: &[u8]) -> Option<String> {
    String::from_utf8_lossy(output)
        .lines()
        .find(|line| line.starts_with("Python 3."))
        .map(|line| line.trim_end().to_owned())
}

fn python_candidates() -> Vec<PythonCandidate> {
    let path = std::env::var_os("PATH");
    let tools = MeaisPaths::resolve().ok().map(|paths| paths.tools());
    let extensions = executable_extensions();
    let mut candidates = Vec::new();

    if let Some(override_path) = std::env::var_os("MEAIS_PYTHON").filter(|value| !value.is_empty())
    {
        let override_path = PathBuf::from(override_path);
        let resolved = if has_directory(&override_path) {
            Some(override_path.clone())
        } else {
            find_executable(
                &override_path,
                tools.as_deref(),
                path.as_deref(),
                &extensions,
            )
        };
        candidates.push(PythonCandidate::new(resolved.unwrap_or(override_path), &[]));
    }

    #[cfg(windows)]
    {
        for (program, prefix_args) in [
            ("python3", &[][..]),
            ("python", &[][..]),
            ("py", &["-3"][..]),
        ] {
            candidates.extend(
                find_all_executables(
                    Path::new(program),
                    tools.as_deref(),
                    path.as_deref(),
                    &extensions,
                )
                .into_iter()
                .map(|program| PythonCandidate::new(program, prefix_args)),
            );
        }
        candidates.extend(standard_windows_candidates());
    }

    #[cfg(not(windows))]
    {
        for program in ["python3", "python"] {
            if let Some(program) =
                find_executable(Path::new(program), None, path.as_deref(), &extensions)
            {
                candidates.push(PythonCandidate::new(program, &[]));
            }
        }
    }

    candidates
}

#[cfg(windows)]
fn standard_windows_candidates() -> Vec<PythonCandidate> {
    let program_files = std::env::var_os("PROGRAMFILES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));
    let mut roots = vec![program_files];
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        roots.push(
            PathBuf::from(local_app_data)
                .join("Programs")
                .join("Python"),
        );
    }
    let mut candidates = Vec::new();
    for root in roots {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        let mut installs = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(OsStr::to_str)
                    .is_some_and(|name| name.to_ascii_lowercase().starts_with("python3"))
            })
            .collect::<Vec<_>>();
        installs.sort();
        candidates.extend(installs.into_iter().filter_map(|directory| {
            let program = directory.join("python.exe");
            program
                .is_file()
                .then(|| PythonCandidate::new(program, &[]))
        }));
    }
    candidates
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
    if has_directory(program) {
        return executable_candidates(program, extensions)
            .into_iter()
            .find(|candidate| candidate.is_file());
    }
    #[cfg(windows)]
    {
        find_all_executables(program, tools, path, extensions)
            .into_iter()
            .next()
    }
    #[cfg(not(windows))]
    {
        tools
            .into_iter()
            .map(Path::to_path_buf)
            .chain(
                path.into_iter()
                    .flat_map(|path| std::env::split_paths(path).collect::<Vec<_>>()),
            )
            .flat_map(|directory| executable_candidates(&directory.join(program), extensions))
            .find(|candidate| candidate.is_file())
    }
}

#[cfg(windows)]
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
    fn detects_store_stub_paths_with_either_slash_style_and_any_case() {
        for path in [
            r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\python3.exe",
            r"c:/users/x/appdata/local/microsoft/windowsapps/python.exe",
            r"C:\USERS\X\APPDATA\LOCAL\MICROSOFT\WINDOWSAPPS\PYTHON3.EXE",
            r"C:/Users/x/AppData/Local/Microsoft/WindowsApps/python3.exe",
        ] {
            assert!(is_windows_store_stub_path(path), "{path}");
        }
        for path in [
            r"C:\Program Files\Python315\python.exe",
            r"C:\meais-venv\Scripts\python.exe",
            "/usr/bin/python3",
        ] {
            assert!(!is_windows_store_stub_path(path), "{path}");
        }
    }

    #[test]
    fn resolution_skips_a_stub_and_uses_a_real_python_later() {
        let stub = r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\python3.exe";
        let real = r"C:\Program Files\Python315\python.exe";
        let probe = probe_candidates_with(
            vec![candidate(stub, &[]), candidate(real, &[])],
            |candidate| {
                assert_eq!(candidate.program, PathBuf::from(real));
                Ok("Python 3.15.3".into())
            },
        );
        assert_eq!(
            probe.interpreter,
            Some(ResolvedPython {
                program: PathBuf::from(real),
                prefix_args: Vec::new(),
                version: "Python 3.15.3".into(),
            })
        );
    }

    #[test]
    fn stub_only_resolution_reports_the_store_stub() {
        let stub = r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\python3.exe";
        let probe = probe_candidates_with(vec![candidate(stub, &[])], |_| {
            panic!("a Store stub must not be launched")
        });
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
            Ok("Python 3.15.3".into())
        });
        let resolved = resolve_probe(probe).expect("py launcher");
        assert_eq!(resolved.program, PathBuf::from(launcher));
        assert_eq!(resolved.prefix_args, vec!["-3"]);
    }

    #[test]
    fn version_output_requires_a_python_three_line() {
        assert_eq!(
            parse_python_version(b"Python 3.15.3\n"),
            Some("Python 3.15.3".into())
        );
        assert_eq!(parse_python_version(b""), None);
        assert_eq!(
            parse_python_version(
                b"Python was not found; run without arguments to install from the Microsoft Store"
            ),
            None
        );
        assert_eq!(parse_python_version(b"Python 2.7.18\n"), None);
    }

    #[test]
    fn installer_download_is_pinned_and_arguments_are_silent() {
        assert_eq!(
            PYTHON_INSTALLER_URL,
            "https://www.python.org/ftp/python/3.15.3/python-3.15.3-amd64.exe"
        );
        assert_eq!(
            PYTHON_INSTALLER_SHA256,
            "fe13ff24929b14629d05df373260205465162c847e940ecd00afe7a30b182403"
        );
        assert_eq!(
            python_installer_arguments(),
            [
                "/passive",
                "InstallAllUsers=1",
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
