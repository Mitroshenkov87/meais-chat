use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::python_runtime::{probe_python, worker_venv_python, PythonStatus};
use crate::sd_cli::discover_managed_sd_cli;
use crate::setup::{full_model_download_plan_with, SetupModelPlan, SetupRecommendation};
use crate::MeaisPaths;

/// Model IDs that still need to enter a download queue. Installed, already
/// queued, cancel-pending, and unavailable entries never produce duplicates.
pub fn pending_full_model_ids<'a>(
    plan: &'a FullModelPlan,
    queued_or_cancelled: &std::collections::BTreeSet<String>,
) -> Vec<&'a str> {
    plan.models()
        .filter(|model| {
            !model.installed
                && model.download_available
                && !model.files.is_empty()
                && !queued_or_cancelled.contains(&model.id)
        })
        .map(|model| model.id.as_str())
        .collect()
}

pub const UNAVAILABLE_FULL_SETUP_MODEL: &str = "mirror-tiger-dnr";

/// Companions required by the current default Book, Dub Studio, LoRA Studio,
/// and Viewer flows. Hardware tier never filters this list.
pub const SETUP_AUXILIARY_MODELS: [(&str, &str); 20] = [
    ("mirror-qwen3-asr-0.6b", "Dub Studio · speech recognition"),
    (
        "mirror-qwen3-forcedaligner-0.6b",
        "Dub Studio · forced alignment",
    ),
    (
        "pyannote-speaker-diarization-community-1",
        "Dub Studio · speaker diarization",
    ),
    (
        "mirror-qwen3-tts-12hz-1.7b-base",
        "Dub Studio and Books · TTS voice cloning",
    ),
    (
        "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf",
        "Books and Dub Studio · Russian stress-aware TTS",
    ),
    (
        "mirror-opus-mt-en-ru",
        "Dub Studio · English–Russian translation",
    ),
    (
        "mirror-ruaccent-accentuator",
        "Books · Russian accentuation",
    ),
    ("voices-ru", "Books and Dub Studio · Russian voices"),
    (
        "zimage-turbo-training-adapter",
        "LoRA Studio · automatic Z-Image training",
    ),
    (
        "z-image-turbo-nsfw-base-lora",
        "LoRA Studio · compact NSFW base LoRA underlay",
    ),
    ("yunet-2023mar", "Viewer/LoRA Studio · face detection"),
    (
        "florence2-large",
        "Viewer/LoRA Studio · image understanding",
    ),
    ("dinov2-base", "Viewer/LoRA Studio · image embeddings"),
    (
        "mirror-siglip2-so400m-patch14-384",
        "Viewer/LoRA Studio · image similarity",
    ),
    ("mivolo-v2", "Viewer/LoRA Studio · age estimation"),
    (
        "mirror-fairface-age-image-detection",
        "Viewer/LoRA Studio · age protection",
    ),
    (
        "mirror-nsfw-image-detection",
        "Viewer/LoRA Studio · content safety",
    ),
    (
        "mirror-sage-fredt5-distilled-95m",
        "Viewer/LoRA Studio · text correction",
    ),
    (
        "qwen3-vl-4b-instruct",
        "Viewer/LoRA Studio · vision-language analysis",
    ),
    (
        "qwen3-4b-writer",
        "Books PlotWeaver/Canvas · local writing companion",
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelGroup {
    Primary,
    Auxiliary,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FullModelPlanEntry {
    pub id: String,
    pub group: ModelGroup,
    pub purpose: String,
    pub installed: bool,
    pub size_bytes: Option<u64>,
    pub download_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing)]
    pub download_plan: Option<SetupModelPlan>,
    #[serde(default, skip_serializing)]
    pub files: Vec<crate::setup::SetupDownloadFile>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FullModelPlan {
    pub primary: Vec<FullModelPlanEntry>,
    pub auxiliary: Vec<FullModelPlanEntry>,
}

impl FullModelPlan {
    pub fn models(&self) -> impl Iterator<Item = &FullModelPlanEntry> {
        self.primary.iter().chain(&self.auxiliary)
    }

    pub fn requires_download(&self) -> bool {
        self.models()
            .any(|model| !model.installed && model.download_available)
    }
}

/// Resolve the default two primary models and all mandatory companions. Tests
/// inject the resolver and unavailable-model factory; no hardware tier reaches
/// the auxiliary selection logic.
pub fn full_model_plan_with<F, U>(
    recommendation: &SetupRecommendation,
    mut resolve: F,
    mut unavailable: U,
) -> FullModelPlan
where
    F: FnMut(&str, &str) -> SetupModelPlan,
    U: FnMut(&str, &str) -> FullModelPlanEntry,
{
    let mut plan = FullModelPlan::default();
    for (id, purpose) in [
        (recommendation.chat_model_id.as_str(), "Chat"),
        (recommendation.image_model_id.as_str(), "Canvas Studio"),
    ] {
        plan.primary
            .push(model_entry(ModelGroup::Primary, resolve(id, purpose)));
    }
    plan.auxiliary = SETUP_AUXILIARY_MODELS
        .iter()
        .map(|(id, purpose)| model_entry(ModelGroup::Auxiliary, resolve(id, purpose)))
        .collect();
    plan.auxiliary.push(unavailable(
        UNAVAILABLE_FULL_SETUP_MODEL,
        "Dub Studio · audio separation (not in bundled catalog)",
    ));
    plan
}

pub fn full_model_plan(paths: &MeaisPaths, recommendation: &SetupRecommendation) -> FullModelPlan {
    let paths = paths.clone();
    let recommendation = recommendation.clone();
    crate::setup::outside_tokio_runtime(move || {
        let mut resolver = crate::mdl::SuiteSourceResolver::new();
        full_model_download_plan_with(&paths, &recommendation, |descriptor, file| {
            resolver.resolve_file(descriptor, file)
        })
    })
}

pub fn unavailable_full_model_entry(id: &str, purpose: &str) -> FullModelPlanEntry {
    FullModelPlanEntry {
        id: id.into(),
        group: ModelGroup::Auxiliary,
        purpose: purpose.into(),
        installed: false,
        size_bytes: None,
        download_available: false,
        error: Some(
            "Required by default dubbing but no verified bundled catalog source exists".into(),
        ),
        download_plan: None,
        files: Vec::new(),
    }
}

fn model_entry(group: ModelGroup, model: SetupModelPlan) -> FullModelPlanEntry {
    let download_plan = model.clone();
    FullModelPlanEntry {
        id: model.id,
        group,
        purpose: model.purpose,
        installed: model.installed,
        size_bytes: model.size_bytes,
        download_available: model.download_available,
        error: model.download_error.clone(),
        download_plan: Some(download_plan),
        files: model.files,
    }
}

/// Books uses the TTS environment through the existing worker-role fallback.
pub const SETUP_PYTHON_WORKERS: [&str; 3] = ["images", "tts", "dubbing"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeComponent {
    SdCli,
    Ffmpeg,
    Python,
    WorkerVenv,
    LlamaServer,
}

impl RuntimeComponent {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SdCli => "sd-cli",
            Self::Ffmpeg => "ffmpeg",
            Self::Python => "python",
            Self::WorkerVenv => "worker_venv",
            Self::LlamaServer => "llama-server",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RuntimeDetection {
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable_reason: Option<String>,
}

impl RuntimeDetection {
    pub fn installed(path: PathBuf) -> Self {
        Self {
            installed: true,
            path: Some(path),
            unavailable_reason: None,
        }
    }

    pub fn missing() -> Self {
        Self::default()
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            unavailable_reason: Some(reason.into()),
            ..Self::default()
        }
    }

    pub fn from_path(path: Option<PathBuf>) -> Self {
        path.map_or_else(Self::missing, Self::installed)
    }

    pub fn with_unavailable_reason(mut self, reason: Option<String>) -> Self {
        self.unavailable_reason = reason;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FullSetupStatuses {
    pub sd_cli: RuntimeDetection,
    /// Supplied by the caller because ffmpeg discovery lives in meais-dubbing.
    pub ffmpeg: RuntimeDetection,
    pub python: RuntimeDetection,
    pub worker_venvs: Vec<(String, RuntimeDetection)>,
    pub llama_server: RuntimeDetection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuntimePlanAction {
    AlreadyInstalled,
    NeedsInstall,
    Unavailable,
}

impl RuntimePlanAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AlreadyInstalled => "already-installed",
            Self::NeedsInstall => "needs-install",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimePlanStep {
    pub component: RuntimeComponent,
    pub name: String,
    pub managed: bool,
    pub action: RuntimePlanAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FullSetupPlan {
    pub steps: Vec<RuntimePlanStep>,
}

impl FullSetupPlan {
    pub fn step(&self, component: RuntimeComponent) -> Option<&RuntimePlanStep> {
        self.steps.iter().find(|step| step.component == component)
    }
}

/// Compute deterministic setup work from probed state. This function performs
/// no discovery, I/O, installation, or network activity.
pub fn compute_full_setup_plan(statuses: &FullSetupStatuses) -> FullSetupPlan {
    let mut steps = Vec::with_capacity(5 + statuses.worker_venvs.len());
    steps.push(managed_step(
        RuntimeComponent::SdCli,
        "sd-cli",
        None,
        &statuses.sd_cli,
    ));
    steps.push(managed_step(
        RuntimeComponent::Ffmpeg,
        "ffmpeg/ffprobe",
        None,
        &statuses.ffmpeg,
    ));
    steps.push(managed_step(
        RuntimeComponent::Python,
        "Python",
        None,
        &statuses.python,
    ));
    steps.extend(statuses.worker_venvs.iter().map(|(worker, detection)| {
        managed_step(
            RuntimeComponent::WorkerVenv,
            format!("Python worker venv: {worker}"),
            Some(worker.clone()),
            detection,
        )
    }));
    steps.push(managed_step(
        RuntimeComponent::LlamaServer,
        "llama-server",
        None,
        &statuses.llama_server,
    ));
    FullSetupPlan { steps }
}

fn managed_step(
    component: RuntimeComponent,
    name: impl Into<String>,
    worker: Option<String>,
    detection: &RuntimeDetection,
) -> RuntimePlanStep {
    step(component, name.into(), true, worker, detection)
}

fn step(
    component: RuntimeComponent,
    name: String,
    managed: bool,
    worker: Option<String>,
    detection: &RuntimeDetection,
) -> RuntimePlanStep {
    let (action, reason) = if detection.installed {
        (RuntimePlanAction::AlreadyInstalled, None)
    } else if let Some(reason) = &detection.unavailable_reason {
        (RuntimePlanAction::Unavailable, Some(reason.clone()))
    } else if managed {
        (RuntimePlanAction::NeedsInstall, None)
    } else {
        (
            RuntimePlanAction::Unavailable,
            Some("This component is not managed by setup".into()),
        )
    };
    RuntimePlanStep {
        component,
        name,
        managed,
        action,
        worker,
        path: detection.path.clone(),
        reason,
    }
}

/// Probe core-owned runtime state. ffmpeg status is injected to preserve the
/// existing crate dependency direction.
pub fn detect_full_setup_statuses(
    paths: &MeaisPaths,
    ffmpeg: RuntimeDetection,
) -> FullSetupStatuses {
    let python_probe = probe_python();
    let python_path = match &python_probe.status {
        PythonStatus::Found { path, .. } => Some(path.clone()),
        PythonStatus::StoreStubOnly { .. } | PythonStatus::NotFound => None,
    };
    let python_reason = match &python_probe.status {
        PythonStatus::Found { .. } => None,
        PythonStatus::StoreStubOnly { .. } => (!cfg!(windows)).then(|| {
            "Only Microsoft Store Python stubs were found; install 64-bit Python 3.11+".into()
        }),
        PythonStatus::NotFound => (!cfg!(windows)).then(|| {
            "Automatic Python installation is available only in the Windows setup wizard; install 64-bit Python 3.11+".into()
        }),
    };
    let requirements = crate::python_venvs::discover_workers_directory()
        .and_then(|directory| crate::python_venvs::requirements_discovery(&directory));
    let requirements_error = requirements.as_ref().err().map(ToString::to_string);
    let venv_unavailable_reason = if python_path.is_none() {
        Some(
            "Python 3.11+ must be installed before creating worker virtual environments"
                .to_string(),
        )
    } else {
        requirements_error
    };
    let worker_venvs = SETUP_PYTHON_WORKERS
        .into_iter()
        .map(|worker| {
            let detection = RuntimeDetection::from_path(worker_venv_python(paths.home(), worker));
            if detection.installed {
                return (worker.into(), detection);
            }
            (
                worker.into(),
                detection.with_unavailable_reason(venv_unavailable_reason.clone()),
            )
        })
        .collect();
    FullSetupStatuses {
        sd_cli: RuntimeDetection::from_path(discover_sd_cli(&paths.tools())),
        ffmpeg,
        python: RuntimeDetection::from_path(python_path).with_unavailable_reason(python_reason),
        worker_venvs,
        llama_server: RuntimeDetection::from_path(crate::llama_server::discover_llama_server(
            &paths.tools(),
        )),
    }
}

/// Locate an existing sd-cli without introducing a dependency on meais-images.
pub fn discover_sd_cli(tools: &Path) -> Option<PathBuf> {
    std::env::var_os("MEAIS_SD_CLI_PATH")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| discover_managed_sd_cli(tools))
        .or_else(|| {
            std::env::var_os("PATH").and_then(|path| {
                std::env::split_paths(&path).find_map(|directory| {
                    ["sd-cli", "sd-cli.exe"]
                        .into_iter()
                        .map(|program| directory.join(program))
                        .find(|candidate| candidate.is_file())
                })
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::setup::recommend_for_vram;
    use std::collections::BTreeSet;

    fn injected_full_model_plan(recommendation: &SetupRecommendation) -> FullModelPlan {
        full_model_plan_with(
            recommendation,
            |id, purpose| SetupModelPlan {
                id: id.into(),
                purpose: purpose.into(),
                installed: false,
                size_bytes: Some(4),
                download_available: true,
                download_error: None,
                files: Vec::new(),
            },
            |id, purpose| FullModelPlanEntry {
                id: id.into(),
                group: ModelGroup::Auxiliary,
                purpose: purpose.into(),
                installed: false,
                size_bytes: None,
                download_available: false,
                error: Some("not in catalog".into()),
                download_plan: None,
                files: Vec::new(),
            },
        )
    }

    #[test]
    fn primary_sets_vary_but_auxiliary_sizes_are_independent_of_hardware() {
        let mut first_auxiliaries = None;
        for vram_mb in [0, 8 * 1024, 16 * 1024, 24 * 1024] {
            let recommendation = recommend_for_vram(vram_mb, 64 * 1024);
            let plan = injected_full_model_plan(&recommendation);
            assert_eq!(plan.primary.len(), 2);
            assert_eq!(plan.primary[0].id, recommendation.chat_model_id);
            assert_eq!(plan.primary[1].id, recommendation.image_model_id);
            let auxiliaries = plan
                .auxiliary
                .iter()
                .map(|model| model.id.clone())
                .collect::<BTreeSet<_>>();
            if let Some(expected) = &first_auxiliaries {
                assert_eq!(&auxiliaries, expected);
            } else {
                first_auxiliaries = Some(auxiliaries);
            }
            assert!(plan
                .auxiliary
                .iter()
                .all(|model| !model.id.contains("fp32")));
            assert!(!plan
                .auxiliary
                .iter()
                .any(|model| ["gemma4-31b", "huihui-qwen36-27b"].contains(&model.id.as_str())));
            assert_eq!(
                plan.auxiliary
                    .iter()
                    .map(|model| model.id.as_str())
                    .collect::<BTreeSet<_>>(),
                SETUP_AUXILIARY_MODELS
                    .iter()
                    .map(|(id, _)| *id)
                    .chain([UNAVAILABLE_FULL_SETUP_MODEL])
                    .collect::<BTreeSet<_>>()
            );
        }
        let mid = injected_full_model_plan(&recommend_for_vram(16 * 1024, 64 * 1024));
        let high = injected_full_model_plan(&recommend_for_vram(24 * 1024, 64 * 1024));
        assert_ne!(mid.primary[1].id, high.primary[1].id);
        // High-RAM CPU-only setups may use the same large preset as a GPU tier.
    }

    #[test]
    fn bundled_full_model_plans_keep_available_companions_and_report_tiger() {
        let directory = tempfile::tempdir().expect("temporary model directory");
        let paths = MeaisPaths::from_home(directory.path());
        let plan = crate::setup::full_model_download_plan_with(
            &paths,
            &recommend_for_vram(16 * 1024, 64 * 1024),
            |descriptor, file| {
                crate::mdl::resolve_suite_file_with(descriptor, file, |source| {
                    let remote_path = source
                        .path
                        .clone()
                        .unwrap_or_else(|| format!("fp8/{}", file.path));
                    Ok(vec![crate::mdl::SuiteRemoteFile {
                        path: remote_path,
                        size: file.size,
                        lfs_oid: file
                            .path
                            .ends_with(".safetensors")
                            .then(|| file.sha256.clone()),
                    }])
                })
            },
        );
        assert_eq!(
            crate::mdl::SuiteCatalog::bundled()
                .expect("bundled catalog")
                .serial,
            18
        );
        assert_eq!(plan.models().count(), 23);
        let tiger = plan
            .auxiliary
            .iter()
            .find(|model| model.id == UNAVAILABLE_FULL_SETUP_MODEL)
            .expect("dubbing separation must be diagnosed");
        assert!(!tiger.download_available);
        assert!(tiger
            .error
            .as_deref()
            .expect("missing catalog reason")
            .contains("no verified bundled catalog source"));
        let unavailable = plan
            .models()
            .filter(|model| model.id != UNAVAILABLE_FULL_SETUP_MODEL && !model.download_available)
            .map(|model| {
                format!(
                    "{}: {}",
                    model.id,
                    model.error.as_deref().unwrap_or("unknown")
                )
            })
            .collect::<Vec<_>>();
        assert!(unavailable.is_empty(), "{unavailable:#?}");
        let adapter = plan
            .auxiliary
            .iter()
            .find(|model| model.id == "zimage-turbo-training-adapter")
            .expect("automatic training adapter stays in the plan");
        assert!(adapter.download_available, "{:?}", adapter.error);
        let nsfw_base = plan
            .auxiliary
            .iter()
            .find(|model| model.id == "z-image-turbo-nsfw-base-lora")
            .expect("NSFW base LoRA stays in the plan");
        assert!(nsfw_base.download_available, "{:?}", nsfw_base.error);
    }

    #[test]
    fn public_plan_json_excludes_internal_urls_and_preserves_group_order() {
        let plan = injected_full_model_plan(&recommend_for_vram(16 * 1024, 64 * 1024));
        let encoded = serde_json::to_value(&plan).expect("serialize model groups");
        let model = &encoded["primary"][0];
        for key in ["download_plan", "files", "url", "sha256"] {
            assert!(model.get(key).is_none(), "internal field leaked: {key}");
        }
        assert_eq!(model["group"], "primary");
        assert!(plan
            .primary
            .iter()
            .all(|model| model.group == ModelGroup::Primary));
        assert!(plan
            .auxiliary
            .iter()
            .all(|model| model.group == ModelGroup::Auxiliary));
    }

    #[test]
    fn pending_models_skip_installed_unavailable_and_already_queued() {
        let mut plan = injected_full_model_plan(&recommend_for_vram(16 * 1024, 64 * 1024));
        plan.primary[0].installed = true;
        plan.primary[1].files.push(crate::setup::SetupDownloadFile {
            path: "model.gguf".into(),
            destination: PathBuf::from("unused"),
            url: "injected://never-downloaded".into(),
            sha256: "injected".into(),
            size_bytes: 4,
            p2p_fallback: None,
        });
        plan.auxiliary[0]
            .files
            .push(crate::setup::SetupDownloadFile {
                path: "model.bin".into(),
                destination: PathBuf::from("unused"),
                url: "injected://never-downloaded".into(),
                sha256: "injected".into(),
                size_bytes: 4,
                p2p_fallback: None,
            });
        let queued = BTreeSet::new();
        let first = pending_full_model_ids(&plan, &queued)
            .into_iter()
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        assert_eq!(first.len(), 2);
        assert!(first.contains(plan.primary[1].id.as_str()));
        assert!(first.contains(plan.auxiliary[0].id.as_str()));
        assert!(pending_full_model_ids(&plan, &first).is_empty());
    }

    fn statuses() -> FullSetupStatuses {
        FullSetupStatuses {
            worker_venvs: vec![("books".into(), RuntimeDetection::missing())],
            ..FullSetupStatuses::default()
        }
    }

    #[test]
    fn missing_managed_runtimes_need_install_in_stable_order() {
        let plan = compute_full_setup_plan(&statuses());
        let components = plan
            .steps
            .iter()
            .map(|step| step.component)
            .collect::<Vec<_>>();
        assert_eq!(
            components,
            vec![
                RuntimeComponent::SdCli,
                RuntimeComponent::Ffmpeg,
                RuntimeComponent::Python,
                RuntimeComponent::WorkerVenv,
                RuntimeComponent::LlamaServer,
            ]
        );
        for component in [
            RuntimeComponent::SdCli,
            RuntimeComponent::Ffmpeg,
            RuntimeComponent::Python,
            RuntimeComponent::WorkerVenv,
            RuntimeComponent::LlamaServer,
        ] {
            assert_eq!(
                plan.step(component).map(|step| step.action),
                Some(RuntimePlanAction::NeedsInstall)
            );
        }
        assert!(plan.steps.iter().all(|step| step.managed));
        let venv_steps = plan
            .steps
            .iter()
            .filter(|step| step.component == RuntimeComponent::WorkerVenv)
            .count();
        assert_eq!(venv_steps, 1);
        assert_eq!(
            plan.steps
                .iter()
                .find(|step| step.component == RuntimeComponent::WorkerVenv)
                .and_then(|step| step.worker.as_deref()),
            Some("books")
        );
    }

    #[test]
    fn installed_runtimes_are_skipped_without_losing_their_paths() {
        let installed = RuntimeDetection::installed(PathBuf::from("/tool"));
        let plan = compute_full_setup_plan(&FullSetupStatuses {
            sd_cli: installed.clone(),
            ffmpeg: installed.clone(),
            python: installed.clone(),
            worker_venvs: vec![("books".into(), installed.clone())],
            llama_server: installed.clone(),
        });
        assert!(plan
            .steps
            .iter()
            .all(|step| step.action == RuntimePlanAction::AlreadyInstalled));
        assert!(plan
            .steps
            .iter()
            .all(|step| step.path == Some(PathBuf::from("/tool"))));
    }

    #[test]
    fn unavailable_runtime_does_not_hide_other_needed_installs() {
        let plan = compute_full_setup_plan(&FullSetupStatuses {
            sd_cli: RuntimeDetection::unavailable("unsupported architecture"),
            ..statuses()
        });
        assert_eq!(plan.steps[0].action, RuntimePlanAction::Unavailable);
        assert_eq!(
            plan.steps[0].reason.as_deref(),
            Some("unsupported architecture")
        );
        assert_eq!(plan.steps[1].action, RuntimePlanAction::NeedsInstall);
        assert_eq!(plan.steps[2].action, RuntimePlanAction::NeedsInstall);
    }
}
