use std::ffi::{OsStr, OsString};
#[cfg(windows)]
use std::path::Path;
use std::path::PathBuf;
use std::process::{Child, ExitStatus};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use meais_core::python_runtime::PythonProbe;

#[cfg_attr(not(windows), allow(dead_code))]
const INSTALLER_TIMEOUT: Duration = Duration::from_secs(10 * 60);
const UAC_CANCEL_EXIT_CODE: i32 = 1223;
const MSI_CANCEL_EXIT_CODE: i32 = 1602;
#[cfg_attr(not(windows), allow(dead_code))]
const POWERSHELL_UTF8_PREFIX: &str =
    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [Console]::OutputEncoding; ";
#[cfg_attr(not(windows), allow(dead_code))]
const PATH_FROM_REGISTRY_SCRIPT: &str =
    "$machine = [Environment]::GetEnvironmentVariable('Path', 'Machine'); $user = [Environment]::GetEnvironmentVariable('Path', 'User'); [Console]::Out.Write($machine + [char]0 + $user)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PythonInstallStep {
    Downloading,
    Verifying,
    Installing,
    Checking,
}

impl PythonInstallStep {
    pub fn label(self) -> &'static str {
        match self {
            Self::Downloading => "Downloading",
            Self::Verifying => "Verifying",
            Self::Installing => "Installing Python",
            Self::Checking => "Checking Python",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonInstallStatus {
    pub step: PythonInstallStep,
    pub finished: bool,
    pub cancelled: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PythonInstallError {
    message: String,
    cancelled: bool,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl PythonInstallError {
    fn failure(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            cancelled: false,
        }
    }

    fn cancelled(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            cancelled: true,
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(not(windows), allow(dead_code))]
enum PythonInstallEvent {
    Step(PythonInstallStep),
    Finished(Result<PythonProbe, PythonInstallError>),
}

#[derive(Debug, Clone, Default)]
struct PythonWizardEvents {
    probe: Option<PythonProbe>,
    install: Option<PythonInstallEvent>,
}

#[derive(Debug, Clone)]
pub struct PythonWizardState {
    pub probe: Option<PythonProbe>,
    pub probing: bool,
    pub install: Option<PythonInstallStatus>,
    events: Arc<Mutex<PythonWizardEvents>>,
}

impl Default for PythonWizardState {
    fn default() -> Self {
        Self {
            probe: None,
            probing: false,
            install: None,
            events: Arc::new(Mutex::new(PythonWizardEvents::default())),
        }
    }
}

impl PythonWizardState {
    pub fn start_probe(&mut self) {
        #[cfg(not(windows))]
        return;

        #[cfg(windows)]
        {
            if self.probing || self.install_running() {
                return;
            }
            self.probing = true;
            self.install = None;
            if let Ok(mut events) = self.events.lock() {
                events.probe = None;
            }
            let events = Arc::clone(&self.events);
            std::thread::spawn(move || {
                let _ = refresh_process_path_from_registry();
                meais_core::python_runtime::clear_python_cache();
                let probe = meais_core::python_runtime::probe_python();
                if let Ok(mut events) = events.lock() {
                    events.probe = Some(probe);
                }
            });
        }
    }

    pub fn poll(&mut self) {
        let (probe, install) = match self.events.lock() {
            Ok(mut events) => (events.probe.take(), events.install.take()),
            Err(_) => return,
        };
        if let Some(probe) = probe {
            self.probe = Some(probe);
            self.probing = false;
        }
        match install {
            Some(PythonInstallEvent::Step(step)) => {
                if let Some(status) = &mut self.install {
                    status.step = step;
                }
            }
            Some(PythonInstallEvent::Finished(Ok(probe))) => {
                self.probe = Some(probe);
                self.probing = false;
                if let Some(status) = &mut self.install {
                    status.step = PythonInstallStep::Checking;
                    status.finished = true;
                    status.cancelled = false;
                }
            }
            Some(PythonInstallEvent::Finished(Err(error))) => {
                if let Some(status) = &mut self.install {
                    status.finished = true;
                    status.cancelled = error.cancelled;
                    status.error = Some(error.message);
                }
            }
            None => {}
        }
    }

    pub fn install_running(&self) -> bool {
        self.install.as_ref().is_some_and(|status| !status.finished)
    }

    #[cfg(windows)]
    pub fn start_install(&mut self) -> Result<(), String> {
        if self
            .probe
            .as_ref()
            .and_then(|probe| probe.interpreter.as_ref())
            .is_some()
        {
            return Err("Python is already installed".into());
        }
        if self.install_running() {
            return Err("Python installation is already running".into());
        }
        self.probing = false;
        self.install = Some(PythonInstallStatus {
            step: PythonInstallStep::Downloading,
            finished: false,
            cancelled: false,
            error: None,
        });
        if let Ok(mut events) = self.events.lock() {
            events.install = None;
        }
        let events = Arc::clone(&self.events);
        std::thread::spawn(move || {
            let result = install_python(|step| {
                if let Ok(mut events) = events.lock() {
                    events.install = Some(PythonInstallEvent::Step(step));
                }
            });
            if let Ok(mut events) = events.lock() {
                events.install = Some(PythonInstallEvent::Finished(result));
            }
        });
        Ok(())
    }

    #[cfg(not(windows))]
    pub fn start_install(&mut self) -> Result<(), String> {
        Err("Python installation is available on Windows only".into())
    }
}

#[cfg(windows)]
fn install_python<F>(progress: F) -> Result<PythonProbe, PythonInstallError>
where
    F: Fn(PythonInstallStep),
{
    use std::fs::File;
    use std::io::Write;
    use std::process::{Command, Stdio};

    use meais_core::python_runtime::{
        clear_python_cache, probe_python, python_installer_arguments,
        verify_python_installer_sha256, PYTHON_INSTALLER_URL,
    };
    use uuid::Uuid;

    struct DownloadedInstaller(PathBuf);

    impl Drop for DownloadedInstaller {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let installer =
        std::env::temp_dir().join(format!("meais-python-3.13.17-{}.exe", Uuid::new_v4()));
    progress(PythonInstallStep::Downloading);
    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("meais-chat/", env!("CARGO_PKG_VERSION")))
        .timeout(INSTALLER_TIMEOUT)
        .build()
        .map_err(|error| {
            PythonInstallError::failure(format!(
                "Could not initialize the Python download: {error}"
            ))
        })?;
    let mut response = client
        .get(PYTHON_INSTALLER_URL)
        .send()
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|error| {
            PythonInstallError::failure(format!(
                "Could not download the official Python installer: {error}"
            ))
        })?;
    let mut file = File::create(&installer).map_err(|error| {
        PythonInstallError::failure(format!("Could not create {}: {error}", installer.display()))
    })?;
    let downloaded = DownloadedInstaller(installer.clone());
    std::io::copy(&mut response, &mut file).map_err(|error| {
        PythonInstallError::failure(format!("Could not save the Python installer: {error}"))
    })?;
    file.flush().map_err(|error| {
        PythonInstallError::failure(format!("Could not finish the Python download: {error}"))
    })?;
    drop(file);

    progress(PythonInstallStep::Verifying);
    verify_python_installer_sha256(&installer).map_err(PythonInstallError::failure)?;
    verify_authenticode_signature(&installer).map_err(PythonInstallError::failure)?;

    progress(PythonInstallStep::Installing);
    let mut command = Command::new(&installer);
    command
        .args(python_installer_arguments())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = command.spawn().map_err(|error| {
        PythonInstallError::failure(format!("Could not start the Python installer: {error}"))
    })?;
    let status = wait_for_child(&mut child, INSTALLER_TIMEOUT)?;
    classify_installer_exit(status.code())?;
    drop(downloaded);

    refresh_process_path_from_registry().map_err(PythonInstallError::failure)?;
    progress(PythonInstallStep::Checking);
    clear_python_cache();
    let probe = probe_python();
    if probe.interpreter.is_none() {
        return Err(PythonInstallError::failure(format!(
            "The Python installer finished, but no compatible 64-bit Python 3.11+ interpreter was found. {}",
            probe.error_message()
        )));
    }
    Ok(probe)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn wait_for_child(child: &mut Child, timeout: Duration) -> Result<ExitStatus, PythonInstallError> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(PythonInstallError::failure(format!(
                    "Python installation timed out after {} minutes.",
                    timeout.as_secs() / 60
                )));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(PythonInstallError::failure(format!(
                    "Could not wait for the Python installer: {error}"
                )));
            }
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn classify_installer_exit(code: Option<i32>) -> Result<(), PythonInstallError> {
    match code {
        Some(0 | 3010) => Ok(()),
        Some(UAC_CANCEL_EXIT_CODE) => Err(PythonInstallError::cancelled(
            "Python installation was cancelled (UAC prompt declined, exit code 1223).",
        )),
        Some(MSI_CANCEL_EXIT_CODE) => Err(PythonInstallError::cancelled(
            "Python installation was cancelled (exit code 1602).",
        )),
        code => Err(PythonInstallError::failure(format!(
            "Python installation failed with exit code {}.",
            code.map(|code| code.to_string())
                .unwrap_or_else(|| "unknown".into())
        ))),
    }
}

#[cfg(windows)]
fn verify_authenticode_signature(installer: &Path) -> Result<(), String> {
    const SCRIPT: &str = "$signature = Get-AuthenticodeSignature -LiteralPath $env:MEAIS_PYTHON_INSTALLER; [Console]::Out.Write($signature.Status.ToString() + \"`n\" + $signature.SignerCertificate.Subject)";
    let output = hidden_powershell(SCRIPT)
        .env("MEAIS_PYTHON_INSTALLER", installer)
        .output()
        .map_err(|error| format!("Could not verify the Python installer signature: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "Could not verify the Python installer signature: {}",
            decode_utf8_console(&output.stderr).trim()
        ));
    }
    let decoded = decode_utf8_console(&output.stdout);
    let mut lines = decoded.lines();
    let status = lines.next().unwrap_or_default().trim();
    let signer = lines.collect::<Vec<_>>().join("\n");
    let python_foundation_signer = signer.split(',').any(|part| {
        part.trim()
            .eq_ignore_ascii_case("CN=Python Software Foundation")
    });
    if status != "Valid" || !python_foundation_signer {
        return Err(format!(
            "The Python installer has an invalid or unexpected Authenticode signature (status: {status}; signer: {signer})."
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn refresh_process_path_from_registry() -> Result<(), String> {
    let output = hidden_powershell(PATH_FROM_REGISTRY_SCRIPT)
        .output()
        .map_err(|error| format!("Could not refresh PATH from the registry: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "Could not refresh PATH from the registry: {}",
            decode_utf8_console(&output.stderr).trim()
        ));
    }
    let decoded = decode_utf8_console(&output.stdout);
    let mut values = decoded.splitn(2, '\0');
    let machine = values.next().unwrap_or_default();
    let user = values.next().unwrap_or_default();
    let current = std::env::var_os("PATH").unwrap_or_default();
    let merged = merge_path_values(machine, user, &current)?;
    std::env::set_var("PATH", merged);
    Ok(())
}

#[cfg_attr(not(windows), allow(dead_code))]
fn merge_path_values(machine: &str, user: &str, current: &OsStr) -> Result<OsString, String> {
    use std::collections::BTreeSet;

    let machine = OsString::from(machine);
    let user = OsString::from(user);
    let current = OsString::from(current);
    let mut seen = BTreeSet::new();
    let paths = [&machine, &user, &current]
        .into_iter()
        .flat_map(|value| std::env::split_paths(value))
        .filter(|path| seen.insert(path.to_string_lossy().to_ascii_lowercase()))
        .collect::<Vec<_>>();
    std::env::join_paths(paths)
        .map_err(|error| format!("Could not merge the installed Python PATH: {error}"))
}

#[cfg_attr(not(windows), allow(dead_code))]
fn decode_utf8_console(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .trim_start_matches('\u{feff}')
        .to_owned()
}

#[cfg(windows)]
fn powershell_program() -> PathBuf {
    powershell_program_from(std::env::var_os("SystemRoot").as_deref())
}

#[cfg_attr(not(windows), allow(dead_code))]
fn powershell_program_from(system_root: Option<&OsStr>) -> PathBuf {
    let root = system_root
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    root.join("System32")
        .join("WindowsPowerShell")
        .join("v1.0")
        .join("powershell.exe")
}

#[cfg(windows)]
fn hidden_powershell(script: &str) -> std::process::Command {
    use std::os::windows::process::CommandExt;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut command = std::process::Command::new(powershell_program());
    let script = format!("{POWERSHELL_UTF8_PREFIX}{script}");
    command
        .args(["-NoProfile", "-NonInteractive", "-Command", script.as_str()])
        .creation_flags(CREATE_NO_WINDOW);
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uac_and_msi_cancellation_are_reported_as_cancelled_status() {
        let uac = classify_installer_exit(Some(1223)).expect_err("UAC cancel");
        assert!(uac.cancelled);
        assert!(uac.message.contains("1223"));

        let msi = classify_installer_exit(Some(1602)).expect_err("MSI cancel");
        assert!(msi.cancelled);

        let failure = classify_installer_exit(Some(1603)).expect_err("install failure");
        assert!(!failure.cancelled);
        assert!(failure.message.contains("1603"));
        assert!(classify_installer_exit(Some(0)).is_ok());
        assert!(classify_installer_exit(Some(3010)).is_ok());
    }

    #[test]
    fn python_setup_reports_cancelled_status_to_ui_state() {
        let mut state = PythonWizardState {
            install: Some(PythonInstallStatus {
                step: PythonInstallStep::Installing,
                finished: false,
                cancelled: false,
                error: None,
            }),
            ..PythonWizardState::default()
        };
        state.events.lock().unwrap().install = Some(PythonInstallEvent::Finished(Err(
            PythonInstallError::cancelled("cancelled"),
        )));
        state.poll();
        let status = state.install.as_ref().unwrap();
        assert!(status.finished);
        assert!(status.cancelled);
        assert_eq!(status.error.as_deref(), Some("cancelled"));
        assert!(!state.install_running());
    }

    #[cfg(unix)]
    #[test]
    fn stuck_installer_process_is_terminated_at_timeout() {
        let mut child = std::process::Command::new("sleep")
            .arg("5")
            .spawn()
            .expect("sleep child");
        let error = wait_for_child(&mut child, Duration::from_millis(150))
            .expect_err("installer must time out");
        assert!(!error.cancelled);
        assert!(error.message.contains("timed out"));
        assert!(child.try_wait().unwrap().is_some());
    }

    #[test]
    fn powershell_path_and_utf8_helpers_preserve_non_ascii_paths() {
        let root = OsStr::new(r"D:\Windows");
        assert_eq!(
            powershell_program_from(Some(root)),
            PathBuf::from(r"D:\Windows")
                .join("System32")
                .join("WindowsPowerShell")
                .join("v1.0")
                .join("powershell.exe")
        );
        assert!(POWERSHELL_UTF8_PREFIX.contains("OutputEncoding"));
        let merged = merge_path_values(
            "/usr/bin",
            "/tmp/Пользователь/Python313",
            OsStr::new("/usr/local/bin:/usr/bin"),
        )
        .unwrap();
        let paths = std::env::split_paths(&merged).collect::<Vec<_>>();
        assert!(paths.contains(&PathBuf::from("/tmp/Пользователь/Python313")));
        assert_eq!(
            paths
                .iter()
                .filter(|path| **path == std::path::Path::new("/usr/bin"))
                .count(),
            1
        );
        assert_eq!(decode_utf8_console("\u{feff}Привет".as_bytes()), "Привет");
    }
}
