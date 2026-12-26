use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use sha2::{Digest, Sha256};

use crate::{
    python_runtime::{probe_python, ResolvedPython},
    sd_cli::SdCliBackend,
    setup::ManagedRuntimeStore,
    MeaisError, MeaisPaths, Result,
};

pub const WORKER_REQUIREMENTS: [(&str, &str); 3] = [
    ("images", "requirements-diffusers.txt"),
    ("tts", "requirements-qwen-tts.txt"),
    ("dubbing", "requirements-dubbing.txt"),
];
const QWEN_OVERRIDE: &str = "overrides-qwen-tts.txt";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerVenvStage {
    Creating,
    InstallingTorch,
    InstallingRequirements,
    Recording,
}

impl WorkerVenvStage {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Creating => "Creating virtual environment",
            Self::InstallingTorch => "Installing the hardware-selected PyTorch runtime",
            Self::InstallingRequirements => "Installing verified worker requirements",
            Self::Recording => "Recording managed runtime state",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedCommand {
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl ManagedCommand {
    fn new(program: impl Into<PathBuf>, args: impl IntoIterator<Item = String>) -> Self {
        Self {
            program: program.into(),
            args: args.into_iter().collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerVenvPlan {
    pub worker: String,
    pub venv_dir: PathBuf,
    pub python: PathBuf,
    pub requirements: PathBuf,
    pub commands: Vec<ManagedCommand>,
}

pub fn managed_worker_venv_dir(paths: &MeaisPaths, worker: &str) -> PathBuf {
    paths.home().join("venvs").join(worker)
}

pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    }
}

fn venv_program(venv_dir: &Path, program: &str) -> PathBuf {
    if cfg!(windows) {
        venv_dir.join("Scripts").join(format!("{program}.exe"))
    } else {
        venv_dir.join("bin").join(program)
    }
}

pub fn discover_workers_directory() -> Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(directory) = std::env::var_os("MEAIS_WORKERS_DIR").filter(|value| !value.is_empty())
    {
        candidates.push(PathBuf::from(directory));
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(directory) = executable.parent() {
            candidates.push(directory.join("workers"));
            candidates.push(directory.to_path_buf());
        }
    }
    if let Ok(directory) = std::env::current_dir() {
        candidates.push(directory.join("workers"));
        candidates.push(directory);
    }
    candidates.push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("workers"),
    );
    candidates
        .iter()
        .find(|directory| requirements_discovery(directory).is_ok())
        .cloned()
        .ok_or_else(|| {
            MeaisError::PathResolution(format!(
                "worker requirements-diffusers.txt, requirements-qwen-tts.txt, and requirements-dubbing.txt were not found; set MEAIS_WORKERS_DIR (checked: {})",
                candidates
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })
}

pub fn requirements_discovery(workers_dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let mut files = BTreeMap::new();
    let mut missing = Vec::new();
    for (worker, file_name) in WORKER_REQUIREMENTS {
        let path = workers_dir.join(file_name);
        if path.is_file() {
            files.insert(worker.into(), path);
        } else {
            missing.push(file_name);
        }
    }
    if !missing.is_empty() {
        return Err(MeaisError::PathResolution(format!(
            "missing worker requirement files in {}: {}",
            workers_dir.display(),
            missing.join(", ")
        )));
    }
    Ok(files)
}

pub fn plan_worker_venvs(
    paths: &MeaisPaths,
    workers_dir: &Path,
    interpreter: &ResolvedPython,
    backend: SdCliBackend,
) -> Result<Vec<WorkerVenvPlan>> {
    let requirements = requirements_discovery(workers_dir)?;
    WORKER_REQUIREMENTS
        .iter()
        .map(|(worker, _)| {
            plan_worker_venv(
                paths,
                workers_dir,
                interpreter,
                backend,
                worker,
                requirements[*worker].clone(),
            )
        })
        .collect()
}

fn plan_worker_venv(
    paths: &MeaisPaths,
    workers_dir: &Path,
    interpreter: &ResolvedPython,
    backend: SdCliBackend,
    worker: &str,
    requirements: PathBuf,
) -> Result<WorkerVenvPlan> {
    let venv_dir = managed_worker_venv_dir(paths, worker);
    let python = venv_python_path(&venv_dir);
    let mut commands = Vec::new();
    if !python.is_file() {
        commands.push(ManagedCommand::new(
            &interpreter.program,
            interpreter
                .prefix_args
                .iter()
                .cloned()
                .chain([
                    "-m".into(),
                    "venv".into(),
                    venv_dir.to_string_lossy().into_owned(),
                ])
                .collect::<Vec<_>>(),
        ));
        commands.push(ManagedCommand::new(
            &python,
            ["-m", "ensurepip", "--upgrade"]
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        ));
    }
    if worker == "dubbing" {
        commands.push(ManagedCommand::new(
            &python,
            [
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "uv>=0.9,<1",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>(),
        ));
    }
    let torch_index = match (backend, std::env::consts::OS) {
        (SdCliBackend::Cuda12, _) => Some("https://download.pytorch.org/whl/cu128"),
        (SdCliBackend::Cpu | SdCliBackend::Vulkan, "windows" | "linux") => {
            Some("https://download.pytorch.org/whl/cpu")
        }
        _ => None,
    };
    if let Some(index) = torch_index {
        let args = vec![
            "install".into(),
            "--index-url".into(),
            index.into(),
            "torch<2.16".into(),
            "torchaudio<2.16".into(),
        ];
        commands.push(if worker == "dubbing" {
            ManagedCommand::new(
                venv_program(&venv_dir, "uv"),
                std::iter::once("pip".into())
                    .chain(args)
                    .chain(["--python".into(), python.to_string_lossy().into_owned()])
                    .collect::<Vec<_>>(),
            )
        } else {
            ManagedCommand::new(
                &python,
                std::iter::once("-m".into())
                    .chain(std::iter::once("pip".into()))
                    .chain(args)
                    .collect::<Vec<_>>(),
            )
        });
    }
    if worker == "dubbing" {
        let override_file = workers_dir.join(QWEN_OVERRIDE);
        if !override_file.is_file() {
            return Err(MeaisError::PathResolution(format!(
                "missing dubbing dependency override: {}",
                override_file.display()
            )));
        }
        commands.push(ManagedCommand::new(
            venv_program(&venv_dir, "uv"),
            [
                "pip".into(),
                "install".into(),
                "--python".into(),
                python.to_string_lossy().into_owned(),
                "--override".into(),
                override_file.to_string_lossy().into_owned(),
                "--requirement".into(),
                requirements.to_string_lossy().into_owned(),
            ]
            .into_iter()
            .collect::<Vec<_>>(),
        ));
    } else {
        commands.push(ManagedCommand::new(
            &python,
            [
                "-m".into(),
                "pip".into(),
                "install".into(),
                "--disable-pip-version-check".into(),
                "--no-input".into(),
                "--requirement".into(),
                requirements.to_string_lossy().into_owned(),
            ]
            .into_iter()
            .collect::<Vec<_>>(),
        ));
    }
    Ok(WorkerVenvPlan {
        worker: worker.into(),
        venv_dir,
        python,
        requirements,
        commands,
    })
}

pub fn ensure_worker_venvs<F>(
    paths: &MeaisPaths,
    backend: SdCliBackend,
    progress: F,
) -> Vec<(String, Result<PathBuf>)>
where
    F: FnMut(&str, WorkerVenvStage),
{
    ensure_worker_venvs_with_force(paths, backend, false, progress)
}

pub fn ensure_worker_venvs_with_force<F>(
    paths: &MeaisPaths,
    backend: SdCliBackend,
    force: bool,
    mut progress: F,
) -> Vec<(String, Result<PathBuf>)>
where
    F: FnMut(&str, WorkerVenvStage),
{
    WORKER_REQUIREMENTS
        .iter()
        .map(|(worker, _)| {
            let result =
                ensure_worker_venv_with_force(paths, worker, backend, force, &mut progress);
            ((*worker).into(), result)
        })
        .collect()
}

pub fn ensure_worker_venv(
    paths: &MeaisPaths,
    worker: &str,
    backend: SdCliBackend,
) -> Result<PathBuf> {
    ensure_worker_venv_with_force(paths, worker, backend, false, |_, _| {})
}

pub fn ensure_worker_venv_with_force<F>(
    paths: &MeaisPaths,
    worker: &str,
    backend: SdCliBackend,
    force: bool,
    mut progress: F,
) -> Result<PathBuf>
where
    F: FnMut(&str, WorkerVenvStage),
{
    if !WORKER_REQUIREMENTS.iter().any(|(name, _)| *name == worker) {
        return Err(MeaisError::InvalidModelSelection(format!(
            "unknown Python worker venv `{worker}`; expected images, tts, or dubbing"
        )));
    }
    let existing_python = venv_python_path(&managed_worker_venv_dir(paths, worker));
    if !force && existing_python.is_file() {
        return Ok(existing_python);
    }
    let interpreter = probe_python().interpreter.ok_or_else(|| {
        MeaisError::WorkerTask(
            "Python 3 is missing; install 64-bit Python 3.11+ before creating worker environments"
                .into(),
        )
    })?;
    let workers_dir = discover_workers_directory()?;
    let requirements = requirements_discovery(&workers_dir)?;
    let plan = plan_worker_venv(
        paths,
        &workers_dir,
        &interpreter,
        backend,
        worker,
        requirements[worker].clone(),
    )?;
    install_worker_venv_with(paths, &plan, &mut progress, run_command)
}

pub fn install_worker_venv_with<F, R>(
    paths: &MeaisPaths,
    plan: &WorkerVenvPlan,
    mut progress: F,
    mut run: R,
) -> Result<PathBuf>
where
    F: FnMut(&str, WorkerVenvStage),
    R: FnMut(&ManagedCommand) -> Result<()>,
{
    if plan.python.is_file() && plan.commands.is_empty() {
        return Ok(plan.python.clone());
    }
    for command in &plan.commands {
        let stage = if command.args.windows(2).any(|args| args == ["-m", "venv"]) {
            WorkerVenvStage::Creating
        } else if command.args.iter().any(|arg| arg == "torch<2.16") {
            WorkerVenvStage::InstallingTorch
        } else {
            WorkerVenvStage::InstallingRequirements
        };
        progress(&plan.worker, stage);
        run(command)?;
    }
    if !plan.python.is_file() {
        return Err(MeaisError::WorkerTask(format!(
            "the {} venv installer finished without creating {}",
            plan.worker,
            plan.python.display()
        )));
    }
    progress(&plan.worker, WorkerVenvStage::Recording);
    let requirements_sha256 = file_sha256(&plan.requirements)?;
    ManagedRuntimeStore::new(paths)
        .record(
            &format!("worker-venv:{}", plan.worker),
            plan.python.clone(),
            None,
            BTreeMap::from([
                (
                    "requirements".into(),
                    plan.requirements.to_string_lossy().into_owned(),
                ),
                ("requirements_sha256".into(), requirements_sha256),
            ]),
        )
        .map_err(|error| MeaisError::io("recording managed Python worker state", error))?;
    crate::python_runtime::clear_python_cache();
    Ok(plan.python.clone())
}

fn run_command(command: &ManagedCommand) -> Result<()> {
    let output = Command::new(&command.program)
        .args(&command.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|error| {
            MeaisError::io(format!("starting {}", command.program.display()), error)
        })?;
    if output.status.success() {
        return Ok(());
    }
    let detail = String::from_utf8_lossy(&output.stderr);
    let detail = detail.trim();
    Err(MeaisError::WorkerTask(format!(
        "Python environment command failed ({}): {}",
        command
            .program
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("python"),
        if detail.is_empty() {
            format!("exit status {}", output.status)
        } else {
            detail.chars().take(4_000).collect()
        }
    )))
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)
        .map_err(|error| MeaisError::io(format!("opening {}", path.display()), error))?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(hex::encode(digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interpreter() -> ResolvedPython {
        ResolvedPython {
            program: PathBuf::from("/mock/python3"),
            prefix_args: Vec::new(),
            version: "Python 3.13.0".into(),
        }
    }

    fn requirement_fixture() -> tempfile::TempDir {
        let directory = tempfile::tempdir().expect("requirements fixture");
        for (_, file_name) in WORKER_REQUIREMENTS {
            fs::write(directory.path().join(file_name), "fixture==1\n").expect("requirements");
        }
        fs::write(
            directory.path().join(QWEN_OVERRIDE),
            "transformers==4.57.6\n",
        )
        .expect("override");
        directory
    }

    #[test]
    fn discovers_all_requirements_and_reports_missing_files() {
        let directory = requirement_fixture();
        let files = requirements_discovery(directory.path()).expect("all requirements");
        assert_eq!(files.len(), 3);
        for (worker, file_name) in WORKER_REQUIREMENTS {
            assert_eq!(files[worker], directory.path().join(file_name));
        }
        fs::remove_file(directory.path().join("requirements-dubbing.txt")).expect("remove fixture");
        let error = requirements_discovery(directory.path()).expect_err("missing requirement");
        assert!(error.to_string().contains("requirements-dubbing.txt"));
    }

    #[test]
    fn plans_seven_offline_inspectable_commands_without_running_pip() {
        let workers = requirement_fixture();
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        let plans = plan_worker_venvs(&paths, workers.path(), &interpreter(), SdCliBackend::Cuda12)
            .expect("plans");
        assert_eq!(plans.len(), 3);
        assert_eq!(plans[0].worker, "images");
        assert!(plans[0]
            .requirements
            .ends_with("requirements-diffusers.txt"));
        assert!(plans[1].requirements.ends_with("requirements-qwen-tts.txt"));
        assert!(plans[2].requirements.ends_with("requirements-dubbing.txt"));
        for plan in &plans {
            assert_eq!(plan.commands[0].program, PathBuf::from("/mock/python3"));
            assert!(plan.commands[0]
                .args
                .windows(2)
                .any(|args| args == ["-m", "venv"]));
            assert!(plan.commands.iter().any(|command| {
                command
                    .args
                    .contains(&"https://download.pytorch.org/whl/cu128".into())
            }));
            assert!(plan.commands.iter().any(|command| {
                command
                    .args
                    .iter()
                    .any(|arg| arg == &plan.requirements.to_string_lossy())
            }));
        }
        let dubbing = &plans[2];
        assert!(dubbing.commands.iter().any(|command| {
            command
                .args
                .iter()
                .any(|arg| arg.ends_with("overrides-qwen-tts.txt"))
        }));
        assert!(!plans[0]
            .commands
            .iter()
            .any(|command| { command.args.iter().any(|arg| arg.contains("fp32")) }));
    }

    #[test]
    fn mocked_install_records_managed_state_and_never_uses_network() {
        let workers = requirement_fixture();
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        let plan = plan_worker_venvs(&paths, workers.path(), &interpreter(), SdCliBackend::Cpu)
            .expect("plans")
            .remove(0);
        let mut commands = Vec::new();
        let installed = install_worker_venv_with(
            &paths,
            &plan,
            |_, _| {},
            |command| {
                commands.push(command.clone());
                if command.args.windows(2).any(|args| args == ["-m", "venv"]) {
                    fs::create_dir_all(plan.python.parent().expect("venv parent"))
                        .expect("venv directory");
                    fs::write(&plan.python, b"mock Python").expect("mock interpreter");
                }
                Ok(())
            },
        )
        .expect("mocked install");
        assert_eq!(installed, plan.python);
        assert_eq!(commands, plan.commands);
        let state = ManagedRuntimeStore::new(&paths).load().expect("state");
        let record = &state.components["worker-venv:images"];
        assert!(record.managed);
        assert_eq!(record.path, installed);
        assert_eq!(
            record.details["requirements"],
            plan.requirements.to_string_lossy()
        );
        assert_eq!(record.details["requirements_sha256"].len(), 64);
        assert_eq!(
            crate::python_runtime::worker_venv_python(paths.home(), "images"),
            Some(installed)
        );
    }

    #[test]
    fn unknown_worker_and_existing_venv_paths_never_touch_network_or_pip() {
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        let error = ensure_worker_venv(&paths, "unknown-worker", SdCliBackend::Cpu)
            .expect_err("unknown worker rejected");
        assert!(error.to_string().contains("unknown Python worker venv"));

        let python = venv_python_path(&managed_worker_venv_dir(&paths, "tts"));
        fs::create_dir_all(python.parent().expect("venv bin")).expect("venv dir");
        fs::write(&python, b"existing venv python").expect("python file");
        let installed = ensure_worker_venv(&paths, "tts", SdCliBackend::Cuda12)
            .expect("existing venv skipped without probing or pip");
        assert_eq!(installed, python);
        assert!(ManagedRuntimeStore::new(&paths)
            .load()
            .expect("state")
            .components
            .is_empty());
    }

    #[test]
    fn cpu_and_vulkan_backends_select_cpu_torch_index_without_fp32() {
        let workers = requirement_fixture();
        let home = tempfile::tempdir().expect("home");
        let paths = MeaisPaths::from_home(home.path());
        for backend in [SdCliBackend::Cpu, SdCliBackend::Vulkan] {
            let plans =
                plan_worker_venvs(&paths, workers.path(), &interpreter(), backend).expect("plans");
            for plan in &plans {
                assert!(plan.commands.iter().any(|command| {
                    command
                        .args
                        .contains(&"https://download.pytorch.org/whl/cpu".into())
                }));
                assert!(!plan
                    .commands
                    .iter()
                    .flat_map(|command| &command.args)
                    .any(|arg| arg.to_ascii_lowercase().contains("fp32")));
            }
        }
        let macos_like = plan_worker_venv(
            &paths,
            workers.path(),
            &interpreter(),
            SdCliBackend::Cpu,
            "images",
            workers.path().join("requirements-diffusers.txt"),
        )
        .expect("plan");
        assert!(macos_like.commands.iter().any(|command| {
            command.args.iter().any(|arg| {
                arg == "requirements-diffusers.txt" || arg.ends_with("requirements-diffusers.txt")
            })
        }));
    }
}
