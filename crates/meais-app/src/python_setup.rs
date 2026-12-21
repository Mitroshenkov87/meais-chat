use std::sync::{Arc, Mutex};

#[cfg(windows)]
use meais_core::python_runtime::probe_python;
use meais_core::python_runtime::PythonProbe;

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
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
#[cfg_attr(not(windows), allow(dead_code))]
enum PythonInstallEvent {
    Step(PythonInstallStep),
    Finished(Result<PythonProbe, String>),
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
                let probe = probe_python();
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
                }
            }
            Some(PythonInstallEvent::Finished(Err(error))) => {
                if let Some(status) = &mut self.install {
                    status.finished = true;
                    status.error = Some(error);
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
fn install_python<F>(progress: F) -> Result<PythonProbe, String>
where
    F: Fn(PythonInstallStep),
{
    use std::fs::File;
    use std::io::Write;
    use std::process::Command;
    use std::time::Duration;

    use meais_core::python_runtime::{
        python_installer_arguments, verify_python_installer_sha256, PYTHON_INSTALLER_URL,
    };
    use uuid::Uuid;

    struct DownloadedInstaller(std::path::PathBuf);

    impl Drop for DownloadedInstaller {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let installer =
        std::env::temp_dir().join(format!("meais-python-3.15.3-{}.exe", Uuid::new_v4()));
    progress(PythonInstallStep::Downloading);
    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("meais-chat/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|error| format!("Could not initialize the Python download: {error}"))?;
    let mut response = client
        .get(PYTHON_INSTALLER_URL)
        .send()
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|error| format!("Could not download the official Python installer: {error}"))?;
    let mut file = File::create(&installer)
        .map_err(|error| format!("Could not create {}: {error}", installer.display()))?;
    let downloaded = DownloadedInstaller(installer.clone());
    std::io::copy(&mut response, &mut file)
        .map_err(|error| format!("Could not save the Python installer: {error}"))?;
    file.flush()
        .map_err(|error| format!("Could not finish the Python download: {error}"))?;
    drop(file);

    progress(PythonInstallStep::Verifying);
    verify_python_installer_sha256(&installer)?;
    verify_authenticode_signature(&installer)?;

    progress(PythonInstallStep::Installing);
    let status = Command::new(&installer)
        .args(python_installer_arguments())
        .status()
        .map_err(|error| format!("Could not start the Python installer: {error}"))?;
    match status.code() {
        Some(0 | 3010) => {}
        Some(1602) => {
            return Err("Python installation was cancelled (exit code 1602).".into());
        }
        code => {
            return Err(format!(
                "Python installation failed with exit code {}.",
                code.map(|code| code.to_string())
                    .unwrap_or_else(|| "unknown".into())
            ));
        }
    }
    drop(downloaded);

    refresh_process_path_from_registry()?;
    progress(PythonInstallStep::Checking);
    Ok(probe_python())
}

#[cfg(windows)]
fn verify_authenticode_signature(installer: &std::path::Path) -> Result<(), String> {
    const SCRIPT: &str = "$signature = Get-AuthenticodeSignature -LiteralPath $env:MEAIS_PYTHON_INSTALLER; [Console]::Out.Write($signature.Status.ToString() + \"`n\" + $signature.SignerCertificate.Subject)";
    let output = hidden_powershell(SCRIPT)
        .env("MEAIS_PYTHON_INSTALLER", installer)
        .output()
        .map_err(|error| format!("Could not verify the Python installer signature: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "Could not verify the Python installer signature: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let output = String::from_utf8_lossy(&output.stdout);
    let mut lines = output.lines();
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
    use std::collections::BTreeSet;
    use std::ffi::OsString;

    const SCRIPT: &str = "$machine = [Environment]::GetEnvironmentVariable('Path', 'Machine'); $user = [Environment]::GetEnvironmentVariable('Path', 'User'); [Console]::Out.Write($machine + [char]0 + $user)";
    let output = hidden_powershell(SCRIPT)
        .output()
        .map_err(|error| format!("Could not refresh PATH from the registry: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "Could not refresh PATH from the registry: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let mut values = output.stdout.splitn(2, |byte| *byte == 0);
    let machine = values.next().unwrap_or_default();
    let user = values.next().unwrap_or_default();
    let machine = OsString::from(String::from_utf8_lossy(machine).into_owned());
    let user = OsString::from(String::from_utf8_lossy(user).into_owned());
    let current = std::env::var_os("PATH").unwrap_or_default();
    let mut seen = BTreeSet::new();
    let paths = [&machine, &user, &current]
        .into_iter()
        .flat_map(|value| std::env::split_paths(value))
        .filter(|path| seen.insert(path.to_string_lossy().to_ascii_lowercase()))
        .collect::<Vec<_>>();
    let merged = std::env::join_paths(paths)
        .map_err(|error| format!("Could not merge the installed Python PATH: {error}"))?;
    std::env::set_var("PATH", merged);
    Ok(())
}

#[cfg(windows)]
fn hidden_powershell(script: &str) -> std::process::Command {
    use std::os::windows::process::CommandExt;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut command = std::process::Command::new("powershell.exe");
    command
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .creation_flags(CREATE_NO_WINDOW);
    command
}
