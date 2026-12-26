use std::collections::BTreeSet;
use std::io;
use std::path::PathBuf;

use meais_core::automode::{FULL_PRECISION_TURBO_MODEL, TURBO_16GB_MODEL};
use meais_core::full_setup::{
    compute_full_setup_plan, FullModelPlan, FullSetupPlan, FullSetupStatuses, RuntimeComponent,
    RuntimeDetection, RuntimePlanAction, SETUP_PYTHON_WORKERS,
};
use meais_core::hardware::HardwareProfile;
use meais_core::mdl::{DownloadJob, SuiteCatalog};
use meais_core::python_runtime::{worker_venv_python, PythonStatus};
use meais_core::python_venvs::ensure_worker_venv_with_force;
use meais_core::sd_cli::SdCliBackend;
#[cfg(not(test))]
use meais_core::setup::model_download_plan;
use meais_core::setup::{
    catalog_model_download_plan, recommendation_for_profile, SetupMarker, SetupMarkerStore,
    SetupModelPlan, SetupOutcome, SetupRecommendation,
};
use meais_core::MeaisPaths;
#[cfg(test)]
use meais_core::{mdl::resolve_suite_file_with, setup::model_download_plan_with};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::i18n::{t, Language};
use crate::jobs::JobsState;
use crate::python_setup::PythonWizardState;
use crate::state::{
    AppState, BackgroundTask, HardwareSnapshot, LoraStudioTab, Overlay, StudioTab, TaskPoll,
};
use crate::ui::JobStatus;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WizardStep {
    Gpu,
    Recommendations,
    Downloads,
    Examples,
}

impl WizardStep {
    pub const ALL: [Self; 4] = [
        Self::Gpu,
        Self::Recommendations,
        Self::Downloads,
        Self::Examples,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::Gpu => 0,
            Self::Recommendations => 1,
            Self::Downloads => 2,
            Self::Examples => 3,
        }
    }

    pub fn title(self, language: Language) -> &'static str {
        t(
            language,
            match self {
                Self::Gpu => "GPU check",
                Self::Recommendations => "Recommendations",
                Self::Downloads => "Downloads",
                Self::Examples => "Examples",
            },
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WizardExample {
    Chat,
    Books,
    Canvas,
    LoraStudio,
    DubStudio,
    Viewer,
}

impl WizardExample {
    pub const ALL: [Self; 6] = [
        Self::Chat,
        Self::Books,
        Self::Canvas,
        Self::LoraStudio,
        Self::DubStudio,
        Self::Viewer,
    ];

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "chat" => Ok(Self::Chat),
            "books" => Ok(Self::Books),
            "canvas" => Ok(Self::Canvas),
            "lora-studio" => Ok(Self::LoraStudio),
            "dub-studio" => Ok(Self::DubStudio),
            "viewer" => Ok(Self::Viewer),
            _ => Err(format!(
                "Unknown example `{value}`; expected chat, books, canvas, lora-studio, dub-studio, or viewer"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Books => "books",
            Self::Canvas => "canvas",
            Self::LoraStudio => "lora-studio",
            Self::DubStudio => "dub-studio",
            Self::Viewer => "viewer",
        }
    }

    pub fn tab(self) -> StudioTab {
        match self {
            Self::Chat => StudioTab::Chat,
            Self::Books => StudioTab::Books,
            Self::Canvas => StudioTab::CanvasStudio,
            Self::LoraStudio => StudioTab::LoraStudio,
            Self::DubStudio => StudioTab::DubStudio,
            Self::Viewer => StudioTab::Viewer,
        }
    }
}

#[cfg(not(test))]
fn wizard_model_download_plan(
    paths: &MeaisPaths,
    recommendation: &SetupRecommendation,
) -> Vec<SetupModelPlan> {
    model_download_plan(paths, recommendation)
}

#[cfg(test)]
fn wizard_model_download_plan(
    paths: &MeaisPaths,
    recommendation: &SetupRecommendation,
) -> Vec<SetupModelPlan> {
    model_download_plan_with(paths, recommendation, |descriptor, file| {
        resolve_suite_file_with(descriptor, file, |source| {
            let remote_path = source.path.as_deref().unwrap_or(&file.path);
            Ok(vec![
                meais_core::mdl::SuiteRemoteFile {
                    path: remote_path.into(),
                    size: file.size + 1,
                    lfs_oid: Some("cd".repeat(32)),
                },
                meais_core::mdl::SuiteRemoteFile {
                    path: format!("fp8/{remote_path}"),
                    size: file.size,
                    lfs_oid: Some(file.sha256.clone()),
                },
            ])
        })
    })
}

#[cfg(test)]
fn wizard_full_model_plan(
    _paths: &MeaisPaths,
    _recommendation: &SetupRecommendation,
) -> FullModelPlan {
    // Full catalog resolution is covered by core's injected-resolver plan tests.
    FullModelPlan::default()
}

#[cfg(not(test))]
fn wizard_full_model_plan(
    paths: &MeaisPaths,
    recommendation: &SetupRecommendation,
) -> FullModelPlan {
    meais_core::full_setup::full_model_plan(paths, recommendation)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WizardNotice {
    Success(String),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardRuntimeStatus {
    Installed,
    Installing,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WizardRuntimeComponent {
    pub component: RuntimeComponent,
    pub name: String,
    pub worker: Option<String>,
    pub status: WizardRuntimeStatus,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutomaticRuntimeAction {
    SdCli,
    Ffmpeg,
    Python,
    WorkerVenv,
    LlamaServer,
}

type WizardPlan = (Vec<SetupModelPlan>, Option<PathBuf>, FullModelPlan);
type VenvBatchResult = Vec<(String, Result<PathBuf, String>)>;

#[derive(Debug)]
pub struct SetupWizardState {
    pub step: WizardStep,
    pub marker: Option<SetupMarker>,
    pub load_error: Option<String>,
    pub recommendation: SetupRecommendation,
    pub models: Vec<SetupModelPlan>,
    pub ffmpeg_path: Option<PathBuf>,
    pub python: PythonWizardState,
    pub plan_loading: bool,
    pub notices: Vec<WizardNotice>,
    confirmations: BTreeSet<String>,
    plan_task: Option<BackgroundTask<WizardPlan>>,
    pending_model_downloads: Vec<(String, BackgroundTask<Result<SetupModelPlan, String>>)>,
    sd_cli_task: Option<BackgroundTask<Result<PathBuf, String>>>,
    llama_server_task: Option<BackgroundTask<Result<PathBuf, String>>>,
    venv_task: Option<BackgroundTask<VenvBatchResult>>,
    automatic_runtime_started: bool,
    automatic_python_started: bool,
    automatic_venvs_started: bool,
    pub runtime_components: Vec<WizardRuntimeComponent>,
    pub full_models: FullModelPlan,
    pub automatic_models_queued: BTreeSet<String>,
}

impl SetupWizardState {
    pub fn new(paths: &MeaisPaths, hardware: &HardwareSnapshot) -> Self {
        let store = SetupMarkerStore::new(paths);
        let (marker, load_error) = match store.load() {
            Ok(marker) => (marker, None),
            Err(error) => (None, Some(error.to_string())),
        };
        let recommendation = recommendation_for_profile(hardware.profile.as_ref());
        let mut wizard = Self {
            step: WizardStep::Gpu,
            marker,
            load_error,
            recommendation,
            models: Vec::new(),
            ffmpeg_path: meais_dubbing::ffmpeg::discover_ffmpeg(&paths.tools()),
            python: PythonWizardState::default(),
            plan_loading: false,
            notices: Vec::new(),
            confirmations: BTreeSet::new(),
            plan_task: None,
            pending_model_downloads: Vec::new(),
            sd_cli_task: None,
            llama_server_task: None,
            venv_task: None,
            automatic_runtime_started: false,
            automatic_python_started: false,
            automatic_venvs_started: false,
            runtime_components: Vec::new(),
            full_models: FullModelPlan::default(),
            automatic_models_queued: BTreeSet::new(),
        };
        wizard.refresh_installed(paths);
        wizard.python.start_probe();
        wizard
    }

    pub fn should_show(&self) -> bool {
        self.marker.is_none()
    }

    pub fn reopen(&mut self, paths: &MeaisPaths, hardware: &HardwareSnapshot) {
        self.step = WizardStep::Gpu;
        self.confirmations.clear();
        self.recommendation = recommendation_for_profile(hardware.profile.as_ref());
        self.refresh_installed(paths);
        self.python.start_probe();
    }

    pub fn refresh_installed(&mut self, paths: &MeaisPaths) {
        let paths = paths.clone();
        let recommendation = self.recommendation.clone();
        self.plan_loading = true;
        self.plan_task = Some(BackgroundTask::spawn(move || {
            let models = wizard_model_download_plan(&paths, &recommendation);
            let full_models = wizard_full_model_plan(&paths, &recommendation);
            let ffmpeg_path = meais_dubbing::ffmpeg::discover_ffmpeg(&paths.tools());
            (models, ffmpeg_path, full_models)
        }));
    }

    pub fn has_pending_downloads(&self) -> bool {
        !self.pending_model_downloads.is_empty()
    }

    pub fn poll_background(&mut self, jobs: &mut JobsState) {
        let plan_outcome = self.plan_task.as_ref().map(|task| task.poll());
        match plan_outcome {
            Some(TaskPoll::Ready((models, ffmpeg_path, full_models))) => {
                self.models = models;
                self.ffmpeg_path = ffmpeg_path;
                self.full_models = full_models;
                self.plan_task = None;
                self.plan_loading = false;
            }
            Some(TaskPoll::Disconnected) => {
                self.plan_task = None;
                self.plan_loading = false;
                self.notices.push(WizardNotice::Error(
                    "The setup download plan worker disconnected".into(),
                ));
            }
            Some(TaskPoll::Pending) | None => {}
        }

        let mut index = 0;
        while index < self.pending_model_downloads.len() {
            let outcome = self.pending_model_downloads[index].1.poll();
            match outcome {
                TaskPoll::Ready(result) => {
                    let (model_id, _) = self.pending_model_downloads.remove(index);
                    match result.and_then(|plan| queue_model_plan(plan, jobs)) {
                        Ok(ids) => self.notices.push(WizardNotice::Success(format!(
                            "Queued {} verified files for {model_id}",
                            ids.len()
                        ))),
                        Err(error) => self.notices.push(WizardNotice::Error(error)),
                    }
                }
                TaskPoll::Disconnected => {
                    let (model_id, _) = self.pending_model_downloads.remove(index);
                    self.notices.push(WizardNotice::Error(format!(
                        "Resolving download sources for {model_id} failed unexpectedly"
                    )));
                }
                TaskPoll::Pending => index += 1,
            }
        }

        match self.sd_cli_task.as_ref().map(BackgroundTask::poll) {
            Some(TaskPoll::Ready(Ok(path))) => {
                self.sd_cli_task = None;
                self.set_runtime_component(
                    RuntimeComponent::SdCli,
                    WizardRuntimeStatus::Installed,
                    path.display().to_string(),
                );
                self.notices.push(WizardNotice::Success(
                    "sd-cli installation completed".into(),
                ));
            }
            Some(TaskPoll::Ready(Err(error))) => {
                self.sd_cli_task = None;
                self.set_runtime_component(
                    RuntimeComponent::SdCli,
                    WizardRuntimeStatus::Failed,
                    error.clone(),
                );
                self.notices.push(WizardNotice::Error(format!(
                    "sd-cli installation failed: {error}"
                )));
            }
            Some(TaskPoll::Disconnected) => {
                self.sd_cli_task = None;
                let error = "The sd-cli installer disconnected unexpectedly".to_owned();
                self.set_runtime_component(
                    RuntimeComponent::SdCli,
                    WizardRuntimeStatus::Failed,
                    error.clone(),
                );
                self.notices.push(WizardNotice::Error(error));
            }
            Some(TaskPoll::Pending) | None => {}
        }

        match self.llama_server_task.as_ref().map(BackgroundTask::poll) {
            Some(TaskPoll::Ready(Ok(path))) => {
                self.llama_server_task = None;
                self.set_runtime_component(
                    RuntimeComponent::LlamaServer,
                    WizardRuntimeStatus::Installed,
                    path.display().to_string(),
                );
                self.notices.push(WizardNotice::Success(
                    "llama-server installation completed".into(),
                ));
            }
            Some(TaskPoll::Ready(Err(error))) => {
                self.llama_server_task = None;
                self.set_runtime_component(
                    RuntimeComponent::LlamaServer,
                    WizardRuntimeStatus::Failed,
                    error.clone(),
                );
                self.notices.push(WizardNotice::Error(format!(
                    "llama-server installation failed: {error}"
                )));
            }
            Some(TaskPoll::Disconnected) => {
                self.llama_server_task = None;
                let error = "The llama-server installer disconnected unexpectedly".to_owned();
                self.set_runtime_component(
                    RuntimeComponent::LlamaServer,
                    WizardRuntimeStatus::Failed,
                    error.clone(),
                );
                self.notices.push(WizardNotice::Error(error));
            }
            Some(TaskPoll::Pending) | None => {}
        }

        match self.venv_task.as_ref().map(BackgroundTask::poll) {
            Some(TaskPoll::Ready(results)) => {
                self.venv_task = None;
                for (worker, result) in results {
                    match result {
                        Ok(path) => self.set_venv_runtime_component(
                            &worker,
                            WizardRuntimeStatus::Installed,
                            path.display().to_string(),
                        ),
                        Err(error) => {
                            self.set_venv_runtime_component(
                                &worker,
                                WizardRuntimeStatus::Failed,
                                error.clone(),
                            );
                            self.notices.push(WizardNotice::Error(format!(
                                "Python worker environment installation failed ({worker}): {error}"
                            )));
                        }
                    }
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.venv_task = None;
                let error = "The Python environment installer disconnected unexpectedly".to_owned();
                for component in self.runtime_components.iter_mut().filter(|component| {
                    component.component == RuntimeComponent::WorkerVenv
                        && component.status == WizardRuntimeStatus::Installing
                }) {
                    component.status = WizardRuntimeStatus::Failed;
                    component.message = error.clone();
                }
                self.notices.push(WizardNotice::Error(error));
            }
            Some(TaskPoll::Pending) | None => {}
        }
    }

    pub fn next(&mut self) {
        let next = (self.step.index() + 1).min(WizardStep::ALL.len() - 1);
        self.step = WizardStep::ALL[next];
    }

    pub fn back(&mut self) {
        self.step = WizardStep::ALL[self.step.index().saturating_sub(1)];
    }

    pub fn confirm_download(&mut self, id: impl Into<String>) {
        self.confirmations.insert(id.into());
    }

    pub fn consume_download_confirmation(&mut self, id: &str) -> bool {
        self.confirmations.remove(id)
    }

    /// Start managed installers from the real app update loop. Constructing the
    /// wizard and its unit tests never calls this method.
    pub fn start_automatic_runtime_setup(
        &mut self,
        paths: &MeaisPaths,
        jobs: &mut JobsState,
        runtime: &tokio::runtime::Runtime,
        profile: Option<&HardwareProfile>,
    ) {
        self.python.poll();
        let backend = meais_core::setup::runtime_backend_for_profile(profile);
        if !self.automatic_runtime_started {
            let sd_cli = RuntimeDetection::from_path(meais_images::sd_cpp::detect_sd_cli_at(
                None,
                Some(&paths.tools()),
            ));
            let ffmpeg = RuntimeDetection::from_path(
                meais_dubbing::ffmpeg::discover_ffmpeg(&paths.tools())
                    .filter(|_| meais_dubbing::ffmpeg::discover_ffprobe(&paths.tools()).is_some()),
            );
            let python = self
                .python
                .probe
                .as_ref()
                .map(|probe| match &probe.status {
                    PythonStatus::Found { path, .. } => RuntimeDetection::installed(path.clone()),
                    PythonStatus::StoreStubOnly { .. } | PythonStatus::NotFound => {
                        RuntimeDetection::missing().with_unavailable_reason((!cfg!(windows)).then(
                            || {
                                "The automatic Python installer is available on Windows only."
                                    .to_string()
                            },
                        ))
                    }
                })
                .unwrap_or_else(RuntimeDetection::missing);
            let worker_venvs = SETUP_PYTHON_WORKERS
                .into_iter()
                .map(|worker| {
                    (
                        worker.to_string(),
                        RuntimeDetection::from_path(worker_venv_python(paths.home(), worker)),
                    )
                })
                .collect();
            let llama_server = RuntimeDetection::from_path(
                meais_core::llama_server::discover_llama_server(&paths.tools()),
            );
            let plan = compute_full_setup_plan(&FullSetupStatuses {
                sd_cli,
                ffmpeg,
                python,
                worker_venvs,
                llama_server,
            });
            self.runtime_components = plan
                .steps
                .iter()
                .filter(|step| step.managed)
                .map(|step| WizardRuntimeComponent {
                    component: step.component,
                    name: step.name.clone(),
                    worker: step.worker.clone(),
                    status: match step.action {
                        RuntimePlanAction::AlreadyInstalled => WizardRuntimeStatus::Installed,
                        RuntimePlanAction::NeedsInstall => WizardRuntimeStatus::Installing,
                        RuntimePlanAction::Unavailable => WizardRuntimeStatus::Skipped,
                    },
                    message: step.reason.clone().unwrap_or_else(|| match step.action {
                        RuntimePlanAction::AlreadyInstalled => "Already installed".into(),
                        RuntimePlanAction::NeedsInstall => "Waiting to install".into(),
                        RuntimePlanAction::Unavailable => "Not managed by this setup".into(),
                    }),
                })
                .collect();
            self.automatic_runtime_started = true;
            for action in automatic_runtime_actions(&plan, false) {
                match action {
                    AutomaticRuntimeAction::SdCli => {
                        self.start_sd_cli_install(paths, runtime, profile)
                    }
                    AutomaticRuntimeAction::Ffmpeg => self.start_ffmpeg_install(paths, jobs),
                    AutomaticRuntimeAction::LlamaServer => {
                        self.start_llama_server_install(paths, runtime, backend)
                    }
                    AutomaticRuntimeAction::Python | AutomaticRuntimeAction::WorkerVenv => {}
                }
            }
        }
        if !self.automatic_python_started {
            let missing = self.python.probe.as_ref().is_some_and(|probe| {
                matches!(
                    probe.status,
                    PythonStatus::NotFound | PythonStatus::StoreStubOnly { .. }
                )
            });
            let marked_for_install = self.runtime_components.iter().any(|component| {
                component.component == RuntimeComponent::Python
                    && component.status == WizardRuntimeStatus::Installing
            });
            if cfg!(windows) && missing && marked_for_install {
                self.automatic_python_started = true;
                match self.python.start_install() {
                    Ok(()) => self.set_runtime_component(
                        RuntimeComponent::Python,
                        WizardRuntimeStatus::Installing,
                        "Installing verified Python 3.11",
                    ),
                    Err(error) => self.set_runtime_component(
                        RuntimeComponent::Python,
                        WizardRuntimeStatus::Failed,
                        error,
                    ),
                }
            }
        }
        if !self.automatic_venvs_started && self.venv_task.is_none() {
            let pending_workers = self
                .runtime_components
                .iter()
                .filter(|component| {
                    component.component == RuntimeComponent::WorkerVenv
                        && component.status == WizardRuntimeStatus::Installing
                })
                .filter_map(|component| component.worker.clone())
                .collect::<Vec<_>>();
            if pending_workers.is_empty() {
                self.automatic_venvs_started = true;
            } else if self
                .python
                .probe
                .as_ref()
                .and_then(|probe| probe.interpreter.as_ref())
                .is_some()
            {
                self.start_worker_venvs_install(paths, pending_workers, backend, false);
                self.automatic_venvs_started = true;
            } else if !self.python.probing && self.python.probe.is_some() {
                if !cfg!(windows) {
                    self.set_runtime_component(
                        RuntimeComponent::Python,
                        WizardRuntimeStatus::Skipped,
                        "Install Python using your operating system package manager",
                    );
                    for worker in pending_workers {
                        self.set_venv_runtime_component(
                            &worker,
                            WizardRuntimeStatus::Skipped,
                            "Install Python using your operating system package manager",
                        );
                    }
                    self.automatic_venvs_started = true;
                } else if self
                    .python
                    .install
                    .as_ref()
                    .is_some_and(|status| status.finished && status.error.is_some())
                {
                    for worker in pending_workers {
                        self.set_venv_runtime_component(
                            &worker,
                            WizardRuntimeStatus::Failed,
                            "Python installation failed",
                        );
                    }
                    self.automatic_venvs_started = true;
                }
            }
        }
    }

    fn start_sd_cli_install(
        &mut self,
        paths: &MeaisPaths,
        runtime: &tokio::runtime::Runtime,
        profile: Option<&HardwareProfile>,
    ) {
        if self.sd_cli_task.is_some()
            || meais_images::sd_cpp::detect_sd_cli_at(None, Some(&paths.tools())).is_some()
        {
            return;
        }
        let tools = paths.tools();
        let candidates = meais_core::setup::sd_cli_backend_candidates(profile);
        self.sd_cli_task = Some(BackgroundTask::from_runtime(runtime, async move {
            let mut errors = Vec::new();
            for backend in candidates {
                match meais_core::sd_cli::ensure_sd_cli_with_force(
                    tools.clone(),
                    backend,
                    std::future::pending::<()>(),
                    false,
                )
                .await
                {
                    Ok(path) => return Ok(path),
                    Err(error) => errors.push(format!("{}: {error}", backend.as_str())),
                }
            }
            Err(errors.join("; "))
        }));
        self.set_runtime_component(
            RuntimeComponent::SdCli,
            WizardRuntimeStatus::Installing,
            "Installing sd-cli",
        );
    }

    fn start_llama_server_install(
        &mut self,
        paths: &MeaisPaths,
        runtime: &tokio::runtime::Runtime,
        backend: SdCliBackend,
    ) {
        if self.llama_server_task.is_some()
            || meais_core::llama_server::discover_managed_llama_server(&paths.tools()).is_some()
        {
            return;
        }
        let tools = paths.tools();
        self.llama_server_task = Some(BackgroundTask::from_runtime(runtime, async move {
            meais_core::llama_server::ensure_llama_server(
                tools,
                backend,
                std::future::pending::<()>(),
            )
            .await
            .map_err(|error| error.to_string())
        }));
        self.set_runtime_component(
            RuntimeComponent::LlamaServer,
            WizardRuntimeStatus::Installing,
            "Installing llama-server",
        );
    }

    fn start_worker_venvs_install(
        &mut self,
        paths: &MeaisPaths,
        workers: Vec<String>,
        backend: SdCliBackend,
        force: bool,
    ) {
        if self.venv_task.is_some() || workers.is_empty() {
            return;
        }
        for worker in &workers {
            self.set_venv_runtime_component(
                worker,
                WizardRuntimeStatus::Installing,
                "Installing Python worker environment",
            );
        }
        let paths = paths.clone();
        self.venv_task = Some(BackgroundTask::spawn(move || {
            workers
                .into_iter()
                .map(|worker| {
                    let result =
                        ensure_worker_venv_with_force(&paths, &worker, backend, force, |_, _| {})
                            .map_err(|error| error.to_string());
                    (worker, result)
                })
                .collect()
        }));
    }

    fn start_ffmpeg_install(&mut self, paths: &MeaisPaths, jobs: &mut JobsState) {
        if jobs
            .ffmpeg
            .progress
            .as_ref()
            .is_some_and(|progress| progress.is_running())
        {
            return;
        }
        match jobs.start_ffmpeg(paths.tools()) {
            Ok(_) => self.set_runtime_component(
                RuntimeComponent::Ffmpeg,
                WizardRuntimeStatus::Installing,
                "Installing ffmpeg and ffprobe",
            ),
            Err(error) => self.set_runtime_component(
                RuntimeComponent::Ffmpeg,
                WizardRuntimeStatus::Failed,
                error,
            ),
        }
    }

    pub fn retry_runtime_component(
        &mut self,
        component: RuntimeComponent,
        worker: Option<String>,
        paths: &MeaisPaths,
        jobs: &mut JobsState,
        runtime: &tokio::runtime::Runtime,
        profile: Option<&HardwareProfile>,
    ) {
        match component {
            RuntimeComponent::SdCli => self.start_sd_cli_install(paths, runtime, profile),
            RuntimeComponent::Ffmpeg => self.start_ffmpeg_install(paths, jobs),
            RuntimeComponent::LlamaServer => self.start_llama_server_install(
                paths,
                runtime,
                meais_core::setup::runtime_backend_for_profile(profile),
            ),
            RuntimeComponent::WorkerVenv => {
                if let Some(worker) = worker {
                    self.start_worker_venvs_install(
                        paths,
                        vec![worker],
                        meais_core::setup::runtime_backend_for_profile(profile),
                        true,
                    );
                }
            }
            RuntimeComponent::Python if cfg!(windows) => {
                self.automatic_python_started = true;
                self.automatic_venvs_started = false;
                match self.python.start_install() {
                    Ok(()) => self.set_runtime_component(
                        RuntimeComponent::Python,
                        WizardRuntimeStatus::Installing,
                        "Installing verified Python 3.11",
                    ),
                    Err(error) => self.set_runtime_component(
                        RuntimeComponent::Python,
                        WizardRuntimeStatus::Failed,
                        error,
                    ),
                }
            }
            _ => {}
        }
    }

    pub fn sync_runtime_components(&mut self, paths: &MeaisPaths, jobs: &JobsState) {
        self.python.poll();
        if !self.automatic_runtime_started {
            return;
        }
        if let Some(path) = meais_images::sd_cpp::detect_sd_cli_at(None, Some(&paths.tools())) {
            self.set_runtime_component(
                RuntimeComponent::SdCli,
                WizardRuntimeStatus::Installed,
                path.display().to_string(),
            );
        }
        if let Some(path) = meais_dubbing::ffmpeg::discover_ffmpeg(&paths.tools())
            .filter(|_| meais_dubbing::ffmpeg::discover_ffprobe(&paths.tools()).is_some())
        {
            self.ffmpeg_path = Some(path.clone());
            self.set_runtime_component(
                RuntimeComponent::Ffmpeg,
                WizardRuntimeStatus::Installed,
                path.display().to_string(),
            );
        } else if let Some(progress) = &jobs.ffmpeg.progress {
            match progress.status {
                JobStatus::Running | JobStatus::Queued => self.set_runtime_component(
                    RuntimeComponent::Ffmpeg,
                    WizardRuntimeStatus::Installing,
                    progress.step.clone(),
                ),
                JobStatus::Failed | JobStatus::Cancelled => self.set_runtime_component(
                    RuntimeComponent::Ffmpeg,
                    WizardRuntimeStatus::Failed,
                    progress.step.clone(),
                ),
                JobStatus::Completed => self.set_runtime_component(
                    RuntimeComponent::Ffmpeg,
                    WizardRuntimeStatus::Failed,
                    "The installer completed without discoverable ffmpeg and ffprobe",
                ),
            }
        }
        if self.llama_server_task.is_none() {
            if let Some(path) = meais_core::llama_server::discover_llama_server(&paths.tools()) {
                self.set_runtime_component(
                    RuntimeComponent::LlamaServer,
                    WizardRuntimeStatus::Installed,
                    path.display().to_string(),
                );
            }
        }
        match self.python.install.clone() {
            Some(status) if !status.finished => self.set_runtime_component(
                RuntimeComponent::Python,
                WizardRuntimeStatus::Installing,
                status.step.label(),
            ),
            Some(status) if status.error.is_some() => self.set_runtime_component(
                RuntimeComponent::Python,
                WizardRuntimeStatus::Failed,
                status
                    .error
                    .unwrap_or_else(|| "Python installation failed".into()),
            ),
            _ => {
                if let Some(probe) = &self.python.probe {
                    match &probe.status {
                        PythonStatus::Found { path, .. } => self.set_runtime_component(
                            RuntimeComponent::Python,
                            WizardRuntimeStatus::Installed,
                            path.display().to_string(),
                        ),
                        PythonStatus::NotFound | PythonStatus::StoreStubOnly { .. } => {
                            if !cfg!(windows) {
                                self.set_runtime_component(
                                    RuntimeComponent::Python,
                                    WizardRuntimeStatus::Skipped,
                                    "Install Python using your operating system package manager",
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Starts the full first-run setup from the app update loop only.
    pub fn begin_automatic_provisioning(&mut self) -> bool {
        self.should_show()
    }

    /// Uses the same verified job path as manual buttons, without network work in `new`.
    pub fn queue_missing_full_models(&mut self, jobs: &mut JobsState) {
        if !self.begin_automatic_provisioning() {
            return;
        }
        let queued = self
            .pending_model_downloads
            .iter()
            .map(|(model_id, _)| model_id.clone())
            .chain(self.automatic_models_queued.iter().cloned())
            .chain(
                jobs.pending_downloads
                    .iter()
                    .map(|job| job.model_id.clone()),
            )
            .chain(
                jobs.downloads
                    .values()
                    // Plan refresh after the last file is asynchronous. Keep
                    // terminal manual jobs from requeueing stale entries too.
                    .map(|download| download.job.model_id.clone()),
            )
            .collect::<std::collections::BTreeSet<_>>();
        let ids = meais_core::full_setup::pending_full_model_ids(&self.full_models, &queued)
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        for id in ids {
            let Some(model) = self
                .full_models
                .models()
                .find(|model| model.id == id)
                .and_then(|model| model.download_plan.clone())
            else {
                continue;
            };
            match queue_model_plan(model, jobs) {
                Ok(_) => {
                    self.automatic_models_queued.insert(id);
                }
                // A partial enqueue leaves its jobs in the shared queue; do not
                // enqueue the same prefix again on the next frame or toast every
                // frame after a queue error. Existing jobs still expose Retry.
                Err(error) => {
                    self.automatic_models_queued.insert(id);
                    self.notices.push(WizardNotice::Error(error));
                }
            }
        }
    }

    fn set_runtime_component(
        &mut self,
        component: RuntimeComponent,
        status: WizardRuntimeStatus,
        message: impl Into<String>,
    ) {
        if let Some(component) = self
            .runtime_components
            .iter_mut()
            .find(|candidate| candidate.component == component && candidate.worker.is_none())
        {
            component.status = status;
            component.message = message.into();
        }
    }

    fn set_venv_runtime_component(
        &mut self,
        worker: &str,
        status: WizardRuntimeStatus,
        message: impl Into<String>,
    ) {
        if let Some(component) = self.runtime_components.iter_mut().find(|candidate| {
            candidate.component == RuntimeComponent::WorkerVenv
                && candidate.worker.as_deref() == Some(worker)
        }) {
            component.status = status;
            component.message = message.into();
        }
    }
}

fn automatic_runtime_actions(
    plan: &FullSetupPlan,
    already_started: bool,
) -> Vec<AutomaticRuntimeAction> {
    if already_started {
        return Vec::new();
    }
    [
        (RuntimeComponent::SdCli, AutomaticRuntimeAction::SdCli),
        (RuntimeComponent::Ffmpeg, AutomaticRuntimeAction::Ffmpeg),
        (RuntimeComponent::Python, AutomaticRuntimeAction::Python),
        (
            RuntimeComponent::WorkerVenv,
            AutomaticRuntimeAction::WorkerVenv,
        ),
        (
            RuntimeComponent::LlamaServer,
            AutomaticRuntimeAction::LlamaServer,
        ),
    ]
    .into_iter()
    .filter(|(component, _)| {
        plan.steps.iter().any(|step| {
            step.component == *component && step.action == RuntimePlanAction::NeedsInstall
        })
    })
    .map(|(_, action)| action)
    .collect()
}

impl AppState {
    pub fn open_setup_wizard(&mut self) {
        self.wizard.reopen(&self.paths, &self.hardware);
        self.overlay = Some(Overlay::SetupWizard);
    }

    pub fn wizard_next(&mut self) {
        self.wizard.next();
    }

    pub fn wizard_back(&mut self) {
        self.wizard.back();
    }

    pub fn skip_setup_wizard(&mut self) -> io::Result<()> {
        let marker = SetupMarkerStore::new(&self.paths).record(SetupOutcome::Skipped)?;
        self.wizard.marker = Some(marker);
        self.wizard.load_error = None;
        self.overlay = None;
        Ok(())
    }

    pub fn finish_setup_wizard(&mut self) -> io::Result<()> {
        let marker = SetupMarkerStore::new(&self.paths).record(SetupOutcome::Completed)?;
        self.wizard.marker = Some(marker);
        self.wizard.load_error = None;
        self.overlay = None;
        Ok(())
    }

    pub fn confirm_wizard_model_download(&mut self, model_id: &str) -> Result<Vec<Uuid>, String> {
        self.wizard.confirm_download(model_id);
        self.start_confirmed_wizard_model_download(model_id)
    }

    pub fn start_confirmed_wizard_model_download(
        &mut self,
        model_id: &str,
    ) -> Result<Vec<Uuid>, String> {
        if !self.wizard.consume_download_confirmation(model_id) {
            return Err("Download requires explicit confirmation".into());
        }
        if let Some(model) = self
            .wizard
            .models
            .iter()
            .find(|model| model.id == model_id)
            .cloned()
        {
            return queue_model_plan(model, &mut self.jobs);
        }
        validate_uncached_model_request(model_id)?;
        let paths = self.paths.clone();
        let id = model_id.to_owned();
        self.wizard.pending_model_downloads.push((
            model_id.to_owned(),
            BackgroundTask::spawn(move || catalog_model_download_plan(&paths, &id, "Explicit")),
        ));
        Ok(Vec::new())
    }

    #[cfg(test)]
    fn start_confirmed_wizard_model_download_with<F>(
        &mut self,
        model_id: &str,
        build_plan: F,
    ) -> Result<Vec<Uuid>, String>
    where
        F: FnOnce() -> Result<SetupModelPlan, String>,
    {
        if !self.wizard.consume_download_confirmation(model_id) {
            return Err("Download requires explicit confirmation".into());
        }
        let model = match self
            .wizard
            .models
            .iter()
            .find(|model| model.id == model_id)
            .cloned()
        {
            Some(model) => model,
            None => build_plan()?,
        };
        queue_model_plan(model, &mut self.jobs)
    }

    pub fn confirm_wizard_ffmpeg_download(&mut self) -> Result<Uuid, String> {
        self.wizard.confirm_download("ffmpeg");
        self.start_confirmed_wizard_ffmpeg_download()
    }

    pub fn start_confirmed_wizard_ffmpeg_download(&mut self) -> Result<Uuid, String> {
        if !self.wizard.consume_download_confirmation("ffmpeg") {
            return Err("Download requires explicit confirmation".into());
        }
        if self.wizard.ffmpeg_path.is_some() {
            return Err("ffmpeg is already installed".into());
        }
        self.jobs.start_ffmpeg(self.paths.tools())
    }

    pub fn open_wizard_example(&mut self, example: WizardExample) -> Result<(), String> {
        self.finish_setup_wizard()
            .map_err(|error| error.to_string())?;
        let language = self.settings.language;
        match example {
            WizardExample::Chat => {
                self.chat.composer = t(
                    language,
                    "Give me three ideas for a short story about a lighthouse.",
                )
                .into();
                self.chat.notice =
                    Some(t(language, "Example prompt loaded; nothing was sent.").into());
            }
            WizardExample::Books => {
                self.books.mode = crate::state::BooksMode::Audiobook;
                self.books.incoming_text = t(
                    language,
                    "At dawn, the lighthouse keeper found a letter tucked beneath the door.",
                )
                .into();
                self.books.notice = Some(
                    t(
                        language,
                        "Example text loaded; narration has not been queued.",
                    )
                    .into(),
                );
            }
            WizardExample::Canvas => {
                self.images.job.prompt = t(
                    language,
                    "A quiet lighthouse on a rocky coast at sunrise, watercolor illustration.",
                )
                .into();
                self.images.job.base_model_id = self.wizard.recommendation.image_model_id.clone();
                self.images.job.sampler.steps = self.wizard.recommendation.image_steps;
                self.images.job.parameters.insert(
                    "precision".into(),
                    serde_json::Value::String(self.wizard.recommendation.image_precision.clone()),
                );
                self.images.job.parameters.insert(
                    "cpu_offload".into(),
                    serde_json::Value::Bool(self.wizard.recommendation.cpu_offload),
                );
                self.images.notice = Some(
                    t(
                        language,
                        "Example prompt loaded; image generation was not started.",
                    )
                    .into(),
                );
            }
            WizardExample::LoraStudio => {
                self.images.lora_studio_tab = LoraStudioTab::Image;
                self.images.training.mode = meais_images::forge::LoraTrainingMode::New;
                self.images.training.adult_context = meais_images::policy::AdultContext::General;
                self.images.model_age_input = "18".into();
                self.images.update_model_age_from_input();
                self.images.notice = Some(
                    t(language, "Choose and scan a dataset, review Model age, then validate. Training was not started; NSFW modes still require Model age 18 or more.").into(),
                );
            }
            WizardExample::DubStudio => {
                self.dubbing.notice = Some(
                    t(language, "Choose an existing video, create a job plan, and inspect the stages. No pipeline was started.").into(),
                );
            }
            WizardExample::Viewer => {
                let path = self
                    .paths
                    .cache()
                    .join("examples")
                    .join("wizard-sample.png");
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|error| format!("creating {}: {error}", parent.display()))?;
                }
                let image = image::RgbaImage::from_fn(320, 200, |x, y| {
                    let horizon = y > 110;
                    if horizon {
                        image::Rgba([24, 62 + (y / 8) as u8, 92, 255])
                    } else {
                        image::Rgba([
                            220 - (y / 3) as u8,
                            132 + (x / 12) as u8,
                            54 + (y / 5) as u8,
                            255,
                        ])
                    }
                });
                image
                    .save(&path)
                    .map_err(|error| format!("saving {}: {error}", path.display()))?;
                self.viewer.open_asset(&path);
                self.viewer.notice =
                    Some(t(language, "Generated example image opened locally.").into());
            }
        }
        self.select_tab(example.tab());
        Ok(())
    }
}

fn validate_uncached_model_request(model_id: &str) -> Result<(), String> {
    if model_id == FULL_PRECISION_TURBO_MODEL {
        return Err(format!(
            "The full-precision {FULL_PRECISION_TURBO_MODEL} package is not available for download; use {TURBO_16GB_MODEL} instead"
        ));
    }
    let catalog = SuiteCatalog::bundled().map_err(|error| error.to_string())?;
    if catalog.model(model_id).is_none() {
        return Err(format!(
            "Model is not in the bundled suite catalog: {model_id}"
        ));
    }
    Ok(())
}

fn queue_model_plan(model: SetupModelPlan, jobs: &mut JobsState) -> Result<Vec<Uuid>, String> {
    if model.installed {
        return Err(format!("Model is already installed: {}", model.id));
    }
    if !model.download_available {
        return Err(model.download_error.unwrap_or_else(|| {
            format!("No verified download source is available for {}", model.id)
        }));
    }
    let mut ids = Vec::new();
    for file in model.files {
        let job = DownloadJob::new(
            model.id.clone(),
            file.url,
            file.destination,
            file.sha256,
            Some(file.size_bytes),
        );
        let job = job.with_p2p_fallback(file.p2p_fallback);
        ids.push(jobs.queue_download(job)?);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths() -> (tempfile::TempDir, MeaisPaths) {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        (directory, paths)
    }

    #[test]
    fn automatic_model_queue_uses_verified_plan_and_is_idempotent_without_downloading() {
        let (_directory, paths) = paths();
        let hardware = HardwareSnapshot {
            profile: None,
            error: Some("probe unavailable".into()),
        };
        let mut wizard = SetupWizardState::new(&paths, &hardware);
        let plan = meais_core::setup::SetupModelPlan {
            id: "injected-companion".into(),
            purpose: "Test only".into(),
            installed: false,
            size_bytes: Some(4),
            download_available: true,
            download_error: None,
            files: vec![meais_core::setup::SetupDownloadFile {
                path: "model.bin".into(),
                destination: paths.models().join("injected-companion/model.bin"),
                url: "injected://never-contacted".into(),
                sha256: "injected-not-a-network-test".into(),
                size_bytes: 4,
                p2p_fallback: None,
            }],
        };
        let injected_files = plan.files.clone();
        wizard
            .full_models
            .auxiliary
            .push(meais_core::full_setup::FullModelPlanEntry {
                id: plan.id.clone(),
                group: meais_core::full_setup::ModelGroup::Auxiliary,
                purpose: plan.purpose.clone(),
                installed: false,
                size_bytes: plan.size_bytes,
                download_available: true,
                error: None,
                download_plan: Some(plan),
                files: injected_files,
            });
        let mut jobs = JobsState::default();
        wizard.queue_missing_full_models(&mut jobs);
        assert_eq!(jobs.pending_downloads.len(), 1);
        assert_eq!(jobs.downloads.len(), 1);
        wizard.queue_missing_full_models(&mut jobs);
        assert_eq!(jobs.pending_downloads.len(), 1);
        assert_eq!(jobs.downloads.len(), 1);

        jobs.pending_downloads.clear();
        for download in jobs.downloads.values_mut() {
            download.progress.status = crate::ui::JobStatus::Completed;
        }
        wizard.automatic_models_queued.clear(); // Model Manager has no automatic marker.
        wizard.queue_missing_full_models(&mut jobs);
        assert!(
            jobs.pending_downloads.is_empty(),
            "a completed manual job guards the still-stale installation metadata"
        );

        jobs.downloads.clear();
        wizard
            .automatic_models_queued
            .insert("injected-companion".into());
        wizard.queue_missing_full_models(&mut jobs);
        assert!(
            jobs.pending_downloads.is_empty(),
            "a finished model is not requeued from stale installation metadata"
        );
    }

    #[test]
    fn skipped_setup_never_queues_full_models() {
        let (_directory, paths) = paths();
        let hardware = HardwareSnapshot {
            profile: None,
            error: None,
        };
        let mut wizard = SetupWizardState::new(&paths, &hardware);
        wizard
            .full_models
            .auxiliary
            .push(meais_core::full_setup::FullModelPlanEntry {
                id: "injected-after-skip".into(),
                group: meais_core::full_setup::ModelGroup::Auxiliary,
                purpose: "offline skip fixture".into(),
                installed: false,
                size_bytes: Some(1),
                download_available: true,
                error: None,
                download_plan: Some(SetupModelPlan {
                    id: "injected-after-skip".into(),
                    purpose: "offline skip fixture".into(),
                    installed: false,
                    size_bytes: Some(1),
                    download_available: true,
                    download_error: None,
                    files: vec![meais_core::setup::SetupDownloadFile {
                        path: "model.bin".into(),
                        destination: paths.models().join("injected-after-skip/model.bin"),
                        url: "injected://never-contacted".into(),
                        sha256: "ab".repeat(32),
                        size_bytes: 1,
                        p2p_fallback: None,
                    }],
                }),
                files: Vec::new(),
            });
        // `files` is the pure selector's duplicate-safe view of the same plan.
        wizard.full_models.auxiliary[0].files = wizard.full_models.auxiliary[0]
            .download_plan
            .as_ref()
            .expect("injected plan")
            .files
            .clone();
        wizard.marker = Some(SetupMarker::new(SetupOutcome::Skipped));
        let mut jobs = JobsState::default();
        wizard.queue_missing_full_models(&mut jobs);
        assert!(jobs.pending_downloads.is_empty());
        assert!(jobs.downloads.is_empty());
        assert!(wizard.automatic_models_queued.is_empty());
    }

    #[test]
    fn automatic_runtime_actions_are_ordered_and_idempotent_without_starting_work() {
        let plan = compute_full_setup_plan(&FullSetupStatuses {
            worker_venvs: SETUP_PYTHON_WORKERS
                .into_iter()
                .map(|worker| (worker.to_string(), RuntimeDetection::missing()))
                .collect(),
            ..FullSetupStatuses::default()
        });
        assert_eq!(
            automatic_runtime_actions(&plan, false),
            vec![
                AutomaticRuntimeAction::SdCli,
                AutomaticRuntimeAction::Ffmpeg,
                AutomaticRuntimeAction::Python,
                AutomaticRuntimeAction::WorkerVenv,
                AutomaticRuntimeAction::LlamaServer,
            ]
        );
        assert!(automatic_runtime_actions(&plan, true).is_empty());

        let installed = RuntimeDetection::installed(PathBuf::from("/tool"));
        let plan = compute_full_setup_plan(&FullSetupStatuses {
            sd_cli: installed.clone(),
            ffmpeg: installed.clone(),
            python: installed.clone(),
            llama_server: installed.clone(),
            worker_venvs: SETUP_PYTHON_WORKERS
                .into_iter()
                .map(|worker| (worker.to_string(), installed.clone()))
                .collect(),
        });
        assert!(automatic_runtime_actions(&plan, false).is_empty());
    }

    #[test]
    fn runtime_component_updates_keep_worker_venvs_separate() {
        let (_directory, paths) = paths();
        let hardware = HardwareSnapshot {
            profile: None,
            error: None,
        };
        let mut wizard = SetupWizardState::new(&paths, &hardware);
        wizard.runtime_components = vec![
            WizardRuntimeComponent {
                component: RuntimeComponent::WorkerVenv,
                name: "Python worker venv: images".into(),
                worker: Some("images".into()),
                status: WizardRuntimeStatus::Installing,
                message: String::new(),
            },
            WizardRuntimeComponent {
                component: RuntimeComponent::WorkerVenv,
                name: "Python worker venv: tts".into(),
                worker: Some("tts".into()),
                status: WizardRuntimeStatus::Installing,
                message: String::new(),
            },
            WizardRuntimeComponent {
                component: RuntimeComponent::LlamaServer,
                name: "llama-server".into(),
                worker: None,
                status: WizardRuntimeStatus::Installing,
                message: String::new(),
            },
        ];
        wizard.set_venv_runtime_component(
            "tts",
            WizardRuntimeStatus::Installed,
            "/venv/tts/bin/python",
        );
        assert_eq!(
            wizard.runtime_components[0].status,
            WizardRuntimeStatus::Installing
        );
        assert_eq!(
            wizard.runtime_components[1].status,
            WizardRuntimeStatus::Installed
        );
        assert!(wizard.llama_server_task.is_none());
        assert!(wizard.venv_task.is_none());
    }

    #[test]
    fn constructing_the_wizard_does_not_start_runtime_network_work() {
        let (_directory, paths) = paths();
        let hardware = HardwareSnapshot {
            profile: None,
            error: None,
        };
        let wizard = SetupWizardState::new(&paths, &hardware);
        assert!(!wizard.automatic_runtime_started);
        assert!(wizard.sd_cli_task.is_none());
        assert!(wizard.runtime_components.is_empty());
    }

    #[test]
    fn detected_gpu_suppresses_stale_probe_error() {
        let profile = meais_core::hardware::HardwareProfile {
            gpus: vec![meais_core::hardware::GpuInfo {
                name: "NVIDIA GeForce RTX 4090".into(),
                vendor: "NVIDIA".into(),
                device_id: None,
                total_vram_mb: 23_028,
                free_vram_mb: 22_219,
                driver_version: Some("621.24".into()),
            }],
            ram: meais_core::hardware::RamInfo {
                total_mb: 32_761,
                available_mb: 27_548,
            },
            probed_at: chrono::Utc::now(),
        };
        let snapshot = HardwareSnapshot {
            profile: Some(profile),
            error: Some("stale probe error".into()),
        };
        assert_eq!(snapshot.gpu_detection_error(), None);
        let without_gpu = HardwareSnapshot {
            profile: None,
            error: Some("probe failed".into()),
        };
        assert_eq!(without_gpu.gpu_detection_error(), Some("probe failed"));
    }

    #[test]
    fn wizard_navigation_is_bounded_and_skip_persists() {
        let (_directory, paths) = paths();
        let hardware = HardwareSnapshot {
            profile: None,
            error: Some("probe unavailable".into()),
        };
        let mut wizard = SetupWizardState::new(&paths, &hardware);
        assert!(wizard.should_show());
        wizard.back();
        assert_eq!(wizard.step, WizardStep::Gpu);
        wizard.next();
        wizard.next();
        wizard.next();
        wizard.next();
        assert_eq!(wizard.step, WizardStep::Examples);
        wizard.back();
        assert_eq!(wizard.step, WizardStep::Downloads);

        let mut state = AppState::new(paths.clone());
        assert_eq!(state.overlay, Some(Overlay::SetupWizard));
        state.skip_setup_wizard().expect("skip setup");
        assert_eq!(state.overlay, None);
        assert_eq!(
            state.wizard.marker.as_ref().map(|marker| marker.outcome),
            Some(SetupOutcome::Skipped)
        );
        let reopened = AppState::new(paths);
        assert_eq!(reopened.overlay, None);
    }

    #[test]
    fn navigation_and_unconfirmed_requests_never_queue_downloads() {
        let (_directory, paths) = paths();
        let mut state = AppState::new(paths);
        assert!(state.wizard.plan_loading);
        assert!(state.wizard.models.is_empty());
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        for _ in 0..1_000 {
            state.poll_background_tasks(&runtime);
            if !state.wizard.plan_loading {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(!state.wizard.plan_loading);
        assert!(!state.wizard.models.is_empty());
        state.wizard_next();
        state.wizard_next();
        assert!(state.jobs.pending_downloads.is_empty());
        assert!(state.jobs.ffmpeg.pending.is_none());
        let model_id = state.wizard.recommendation.image_model_id.clone();
        assert!(state
            .start_confirmed_wizard_model_download(&model_id)
            .is_err());
        assert!(state.start_confirmed_wizard_ffmpeg_download().is_err());
        assert!(state.jobs.pending_downloads.is_empty());
        assert!(state.jobs.ffmpeg.pending.is_none());

        let ids = state
            .confirm_wizard_model_download(&model_id)
            .expect("confirmed model download");
        assert!(!ids.is_empty());
        assert_eq!(state.jobs.pending_downloads.len(), ids.len());
        assert!(state
            .jobs
            .pending_downloads
            .iter()
            .all(|job| job.destination.starts_with(state.paths.models())));

        state.wizard.ffmpeg_path = None;
        let ffmpeg_id = state
            .confirm_wizard_ffmpeg_download()
            .expect("confirmed ffmpeg download");
        assert_eq!(
            state.jobs.ffmpeg.pending.as_ref().map(|request| request.id),
            Some(ffmpeg_id)
        );
    }

    #[test]
    fn explicit_bundled_catalog_model_download_is_allowed() {
        let (_directory, paths) = paths();
        let mut state = AppState::new(paths);
        let model_id = "z-image-turbo-bf16";
        assert!(meais_core::mdl::SuiteCatalog::bundled()
            .expect("bundled catalog")
            .model(model_id)
            .is_some());
        assert!(!state.wizard.models.iter().any(|model| model.id == model_id));
        let destination = state.paths.models().join(model_id).join("model_index.json");
        let plan = SetupModelPlan {
            id: model_id.into(),
            purpose: "Explicit".into(),
            installed: false,
            size_bytes: Some(1),
            download_available: true,
            download_error: None,
            files: vec![meais_core::setup::SetupDownloadFile {
                path: "model_index.json".into(),
                destination: destination.clone(),
                url: "https://huggingface.co/example/model/resolve/main/model_index.json".into(),
                sha256: "ab".repeat(32),
                size_bytes: 1,
                p2p_fallback: None,
            }],
        };
        state.wizard.confirm_download(model_id);
        let ids = state
            .start_confirmed_wizard_model_download_with(model_id, || Ok(plan))
            .expect("explicit catalog download");
        assert_eq!(ids.len(), 1);
        assert_eq!(state.jobs.pending_downloads[0].destination, destination);
    }

    #[test]
    fn unknown_explicit_model_is_still_rejected() {
        let (_directory, paths) = paths();
        let mut state = AppState::new(paths);
        let error = state
            .confirm_wizard_model_download("not-a-catalog-model")
            .expect_err("unknown model");
        assert!(error.contains("not in the bundled suite catalog"));
    }

    #[test]
    fn finishing_persists_completion_and_examples_do_not_start_jobs() {
        let (_directory, paths) = paths();
        let mut state = AppState::new(paths);
        state
            .open_wizard_example(WizardExample::LoraStudio)
            .expect("open example");
        assert_eq!(state.active_tab, StudioTab::LoraStudio);
        assert_eq!(state.images.training.model_age, Some(18));
        assert_eq!(
            state.images.training.adult_context,
            meais_images::policy::AdultContext::General
        );
        assert!(state.jobs.lora.pending.is_none());
        assert!(state.jobs.pending_downloads.is_empty());
        assert_eq!(
            SetupMarkerStore::new(&state.paths)
                .load()
                .expect("load marker")
                .expect("completion")
                .outcome,
            SetupOutcome::Completed
        );
    }

    #[test]
    fn every_example_opens_its_section_without_starting_work() {
        let (_directory, paths) = paths();
        let mut state = AppState::new(paths);
        for example in WizardExample::ALL {
            state.open_wizard_example(example).expect("open example");
            assert_eq!(state.active_tab, example.tab());
            assert!(state.chat.pending_send.is_none());
            assert!(state.jobs.canvas.pending.is_none());
            assert!(state.jobs.lora.pending.is_none());
            assert!(state.jobs.voice.pending.is_none());
            assert!(state.jobs.dubbing.pending_checkpoint.is_none());
            assert!(state.jobs.ffmpeg.pending.is_none());
            assert!(state.jobs.pending_downloads.is_empty());
        }
        let sample = state.viewer.selected_path().expect("Viewer sample");
        assert!(sample.is_file());
        assert_eq!(
            sample.file_name().and_then(|name| name.to_str()),
            Some("wizard-sample.png")
        );
    }

    #[test]
    fn setup_and_automatic_vram_tiers_and_parameters_stay_aligned() {
        use meais_core::automode::{
            classify_hardware, generation_preset, BF16_RAM_MIN_GIB, BF16_RAM_MIN_MB,
            TURBO_16GB_MODEL, TURBO_BF16_MODEL,
        };
        use meais_core::setup::{recommend_for_vram, VramTier};

        for (vram_mb, ram_mb) in [
            (16 * 1024, 32 * 1024),
            (16 * 1024, 64 * 1024),
            (23_028, BF16_RAM_MIN_MB - 1),
            (23_028, BF16_RAM_MIN_MB),
            (24 * 1024, 64 * 1024),
        ] {
            let recommendation = recommend_for_vram(vram_mb, ram_mb);
            let automatic = generation_preset(
                classify_hardware(vram_mb, ram_mb),
                vram_mb as f64 / 1024.0,
                ram_mb as f64 / 1024.0,
                &[],
            );
            assert_eq!(recommendation.image_model_id, automatic.model_id);
            assert_eq!(recommendation.image_precision, automatic.precision);
            assert_eq!(recommendation.image_steps, automatic.steps);
            assert!(matches!(
                recommendation.image_precision.as_str(),
                "bf16" | "fp8" | "int8" | "nf4"
            ));
            assert_eq!(
                recommendation.image_model_id == TURBO_BF16_MODEL,
                recommendation.image_precision == "bf16"
            );
            if recommendation.image_model_id == TURBO_16GB_MODEL {
                assert_ne!(recommendation.image_precision, "fp32");
            }
            if recommendation.tier == VramTier::From16To23 {
                assert_eq!(recommendation.image_precision, "fp8");
                assert!(!recommendation.cpu_offload);
            }
        }
        assert!(
            recommend_for_vram(24 * 1024, BF16_RAM_MIN_GIB * 1024 - 1).notes[0]
                .contains(&format!("{BF16_RAM_MIN_GIB} GiB"))
        );

        let (_directory, paths) = paths();
        let hardware = HardwareSnapshot {
            profile: None,
            error: None,
        };
        let mut state = AppState::new(paths.clone());
        state.wizard = SetupWizardState::new(&paths, &hardware);
        state.wizard.recommendation = recommend_for_vram(12 * 1024, 64 * 1024);
        state
            .open_wizard_example(WizardExample::Canvas)
            .expect("canvas example");
        assert_eq!(
            state
                .images
                .job
                .parameters
                .get("precision")
                .and_then(|v| v.as_str()),
            Some(state.wizard.recommendation.image_precision.as_str())
        );
        assert_eq!(
            state
                .images
                .job
                .parameters
                .get("cpu_offload")
                .and_then(|v| v.as_bool()),
            Some(true)
        );
    }

    #[test]
    fn recommendations_match_the_live_chat_and_dubbing_defaults() {
        for vram_mb in [8 * 1024, 16 * 1024, 24 * 1024] {
            let recommendation = meais_core::setup::recommend_for_vram(vram_mb, 64 * 1024);
            assert_eq!(
                recommendation.chat_model_id,
                meais_chat_engine::DEFAULT_MODEL_ID
            );
            let defaults = meais_dubbing::DubbingModelIds::default();
            assert_eq!(
                recommendation.dubbing_model_ids,
                vec![
                    defaults.asr,
                    defaults.forced_aligner,
                    defaults.diarization,
                    meais_core::automode::SMALL_TTS_MODEL.into(),
                    defaults.translation,
                ]
            );
        }
    }
}
