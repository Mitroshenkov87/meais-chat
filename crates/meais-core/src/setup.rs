use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::automode::{
    classify_hardware, image_memory_preset, BF16_RAM_MIN_GIB, FULL_PRECISION_TURBO_MODEL,
    TURBO_16GB_MODEL, TURBO_BF16_MODEL, VRAM_16_GIB_MB, VRAM_24_MIN_MB,
};
use crate::hardware::HardwareProfile;
use crate::mdl::{
    LicenseInfo, ModelDescriptor, ModelFile, ModelKind, ModelMode, ModelStore, SuiteCatalog,
    SuiteMirror, SuiteMirrorKind, SuiteModelDescriptor, SuiteModelFile, SuiteSourceResolver,
};
use crate::persistence::{
    backup_path, read_json_with_backup, remove_with_backup, write_json_atomically,
    write_json_with_backup,
};
use crate::sd_cli::SdCliBackend;
use crate::MeaisPaths;

pub const SETUP_MARKER_SCHEMA: &str = "meais-setup-wizard/1";
pub const DEFAULT_CHAT_MODEL_ID: &str = "t-lite-it-2.1";
pub const DEFAULT_DUBBING_MODEL_IDS: [&str; 5] = [
    "mirror-qwen3-asr-0.6b",
    "mirror-qwen3-forcedaligner-0.6b",
    "pyannote-speaker-diarization-community-1",
    "mirror-qwen3-tts-12hz-1.7b-base",
    "mirror-opus-mt-en-ru",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetupOutcome {
    Completed,
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupMarker {
    pub schema: String,
    pub outcome: SetupOutcome,
    pub updated_at: DateTime<Utc>,
}

impl SetupMarker {
    pub fn new(outcome: SetupOutcome) -> Self {
        Self {
            schema: SETUP_MARKER_SCHEMA.into(),
            outcome,
            updated_at: Utc::now(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SetupMarkerStore {
    path: PathBuf,
}

impl SetupMarkerStore {
    pub fn new(paths: &MeaisPaths) -> Self {
        Self::from_path(paths.home().join("setup").join("wizard.json"))
    }

    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn backup_path(&self) -> PathBuf {
        backup_path(&self.path)
    }

    pub fn load(&self) -> io::Result<Option<SetupMarker>> {
        match read_json_with_backup::<SetupMarker>(&self.path) {
            Ok(recovered) if recovered.value.schema == SETUP_MARKER_SCHEMA => {
                Ok(Some(recovered.value))
            }
            Ok(recovered) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported setup marker schema `{}`",
                    recovered.value.schema
                ),
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub fn record(&self, outcome: SetupOutcome) -> io::Result<SetupMarker> {
        let marker = SetupMarker::new(outcome);
        write_json_with_backup(&self.path, &marker)?;
        Ok(marker)
    }

    pub fn reset(&self) -> io::Result<()> {
        remove_with_backup(&self.path)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramTier {
    Below16,
    From16To23,
    AtLeast24,
}

impl VramTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Below16 => "below16",
            Self::From16To23 => "from16_to23",
            Self::AtLeast24 => "at_least24",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupRecommendation {
    pub tier: VramTier,
    pub image_model_id: String,
    pub image_precision: String,
    pub image_steps: u32,
    pub cpu_offload: bool,
    pub chat_model_id: String,
    pub dubbing_model_ids: Vec<String>,
    pub notes: Vec<String>,
}

pub fn recommend_for_vram(total_vram_mb: u64, total_ram_mb: u64) -> SetupRecommendation {
    let hw_tier = classify_hardware(total_vram_mb, total_ram_mb);
    let preset = image_memory_preset(
        hw_tier,
        total_vram_mb as f64 / 1024.0,
        total_ram_mb as f64 / 1024.0,
        ModelMode::Generate,
    );
    let tier = if total_vram_mb < VRAM_16_GIB_MB {
        VramTier::Below16
    } else if total_vram_mb < VRAM_24_MIN_MB {
        VramTier::From16To23
    } else {
        VramTier::AtLeast24
    };
    let cpu_offload = matches!(tier, VramTier::Below16);
    let precision_label = preset.precision.to_uppercase();
    let tier_note = match tier {
        VramTier::Below16 => format!(
            "Use the optimized Z-Image-Turbo {precision_label} preset with CPU offload, smaller images, and one GPU job at a time."
        ),
        VramTier::From16To23 => format!(
            "The 16 GB Z-Image-Turbo {precision_label} preset fits 16 GB and leaves room for the catalog chat and dubbing defaults when sections run one at a time."
        ),
        VramTier::AtLeast24 if preset.precision == "bf16" => format!(
            "24 GB VRAM and at least {BF16_RAM_MIN_GIB} GiB system RAM select the BF16 Z-Image-Turbo transformer with the FP8 text encoder for better quality; components remain staged between RAM and VRAM."
        ),
        VramTier::AtLeast24 => format!(
            "24 GB VRAM with less than {BF16_RAM_MIN_GIB} GiB system RAM selects the {precision_label} Z-Image-Turbo preset to avoid exhausting ordinary RAM during staging."
        ),
    };
    SetupRecommendation {
        tier,
        image_model_id: preset.model_id.into(),
        image_precision: preset.precision.into(),
        image_steps: preset.steps,
        cpu_offload,
        chat_model_id: DEFAULT_CHAT_MODEL_ID.into(),
        dubbing_model_ids: DEFAULT_DUBBING_MODEL_IDS
            .into_iter()
            .map(str::to_owned)
            .collect(),
        notes: vec![
            tier_note,
            "Chat uses a quantized GGUF catalog model; dubbing uses catalog ASR, diarization, TTS, and translation models. Run GPU-heavy sections separately."
                .into(),
        ],
    }
}

pub fn runtime_backend_choice(
    has_nvidia: bool,
    has_any_gpu: bool,
    os: &str,
    arch: &str,
) -> SdCliBackend {
    if has_nvidia && matches!(os, "windows" | "linux") && arch == "x86_64" {
        SdCliBackend::Cuda12
    } else if !has_any_gpu || os == "macos" {
        SdCliBackend::Cpu
    } else {
        SdCliBackend::Vulkan
    }
}

pub fn sd_cli_backend_choice(
    has_nvidia: bool,
    has_any_gpu: bool,
    os: &str,
    arch: &str,
) -> SdCliBackend {
    if has_nvidia && os == "windows" && arch == "x86_64" {
        SdCliBackend::Cuda12
    } else if has_any_gpu || os == "macos" {
        SdCliBackend::Vulkan
    } else {
        SdCliBackend::Cpu
    }
}

fn profile_gpu_flags(profile: Option<&HardwareProfile>) -> (bool, bool) {
    let has_any_gpu = profile.is_some_and(|profile| !profile.gpus.is_empty());
    let has_nvidia = profile.is_some_and(|profile| {
        profile
            .gpus
            .iter()
            .any(|gpu| gpu.vendor.eq_ignore_ascii_case("nvidia"))
    });
    (has_nvidia, has_any_gpu)
}

pub fn runtime_backend_for_profile(profile: Option<&HardwareProfile>) -> SdCliBackend {
    let (has_nvidia, has_any_gpu) = profile_gpu_flags(profile);
    runtime_backend_choice(
        has_nvidia,
        has_any_gpu,
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

pub fn sd_cli_backend_for_profile(profile: Option<&HardwareProfile>) -> SdCliBackend {
    let (has_nvidia, has_any_gpu) = profile_gpu_flags(profile);
    sd_cli_backend_choice(
        has_nvidia,
        has_any_gpu,
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

pub fn sd_cli_backend_candidates(profile: Option<&HardwareProfile>) -> Vec<SdCliBackend> {
    match sd_cli_backend_for_profile(profile) {
        SdCliBackend::Cuda12 => vec![
            SdCliBackend::Cuda12,
            SdCliBackend::Vulkan,
            SdCliBackend::Cpu,
        ],
        SdCliBackend::Vulkan => vec![SdCliBackend::Vulkan, SdCliBackend::Cpu],
        SdCliBackend::Cpu => vec![SdCliBackend::Cpu],
    }
}

pub fn recommendation_for_profile(profile: Option<&HardwareProfile>) -> SetupRecommendation {
    let vram_mb = profile
        .and_then(|profile| profile.gpus.iter().map(|gpu| gpu.total_vram_mb).max())
        .unwrap_or(0);
    let ram_mb = profile.map(|profile| profile.ram.total_mb).unwrap_or(0);
    recommend_for_vram(vram_mb, ram_mb)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupDownloadFile {
    pub path: String,
    pub destination: PathBuf,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p2p_fallback: Option<crate::mdl::P2pFallbackSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupModelPlan {
    pub id: String,
    pub purpose: String,
    pub installed: bool,
    pub size_bytes: Option<u64>,
    pub download_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_error: Option<String>,
    pub files: Vec<SetupDownloadFile>,
}

const Z_IMAGE_TURBO_MIRROR: &str = "Mitroshenkov87/meais-mirror-z-image-turbo";

fn is_shared_image_file(path: &str) -> bool {
    path == "model_index.json"
        || path.starts_with("scheduler/")
        || path.starts_with("tokenizer/")
        || path.starts_with("vae/")
}

fn use_mirror_main(file: &mut SuiteModelFile) {
    file.sources = vec![SuiteMirror {
        kind: SuiteMirrorKind::Hf,
        reference: Z_IMAGE_TURBO_MIRROR.into(),
        revision: Some("main".into()),
        path: None,
    }];
}

fn image_download_descriptor(
    catalog: &SuiteCatalog,
    model_id: &str,
) -> Result<SuiteModelDescriptor, String> {
    let mut descriptor = catalog
        .model(model_id)
        .cloned()
        .ok_or_else(|| format!("Model is not in the bundled suite catalog: {model_id}"))?;
    if !matches!(model_id, TURBO_16GB_MODEL | TURBO_BF16_MODEL) {
        return Ok(descriptor);
    }

    if model_id == TURBO_BF16_MODEL {
        let fp8 = catalog
            .model(TURBO_16GB_MODEL)
            .ok_or_else(|| format!("Missing FP8 text encoder source: {TURBO_16GB_MODEL}"))?;
        descriptor.files.extend(
            fp8.files
                .iter()
                .filter(|file| file.path.starts_with("text_encoder/"))
                .cloned(),
        );
    }
    let shared = catalog
        .model(FULL_PRECISION_TURBO_MODEL)
        .ok_or_else(|| "Missing signed Z-Image shared-file metadata".to_owned())?
        .files
        .iter()
        .filter(|file| is_shared_image_file(&file.path))
        .cloned()
        .collect::<Vec<_>>();
    for file in &mut descriptor.files {
        if is_shared_image_file(&file.path)
            || matches!(
                file.path.as_str(),
                "text_encoder/config.json" | "text_encoder/generation_config.json"
            )
        {
            use_mirror_main(file);
        }
    }
    for mut file in shared {
        if !descriptor
            .files
            .iter()
            .any(|current| current.path == file.path)
        {
            use_mirror_main(&mut file);
            descriptor.files.push(file);
        }
    }
    Ok(descriptor)
}

pub fn model_download_plan(
    paths: &MeaisPaths,
    recommendation: &SetupRecommendation,
) -> Vec<SetupModelPlan> {
    let paths = paths.clone();
    let recommendation = recommendation.clone();
    outside_tokio_runtime(move || {
        let mut resolver = SuiteSourceResolver::new();
        model_download_plan_with(&paths, &recommendation, |descriptor, file| {
            resolver.resolve_file(descriptor, file)
        })
    })
}

pub(crate) fn outside_tokio_runtime<T>(action: impl FnOnce() -> T + Send + 'static) -> T
where
    T: Send + 'static,
{
    if tokio::runtime::Handle::try_current().is_err() {
        return action();
    }
    std::thread::spawn(action)
        .join()
        .unwrap_or_else(|_| panic!("suite source resolution thread panicked"))
}

pub fn model_download_plan_with<F>(
    paths: &MeaisPaths,
    recommendation: &SetupRecommendation,
    mut resolve: F,
) -> Vec<SetupModelPlan>
where
    F: FnMut(&SuiteModelDescriptor, &SuiteModelFile) -> Result<String, String>,
{
    let catalog = SuiteCatalog::bundled().ok();
    let store = ModelStore::new(paths.models());
    let installed = store.list_installed().unwrap_or_default();
    let mut purposes = Vec::new();
    purposes.push((recommendation.chat_model_id.clone(), "Chat"));
    purposes.extend(
        recommendation
            .dubbing_model_ids
            .iter()
            .map(|id| (id.clone(), "Dub Studio")),
    );
    purposes.push((recommendation.image_model_id.clone(), "Images"));
    let mut seen = BTreeSet::new();
    purposes
        .into_iter()
        .filter(|(id, _)| seen.insert(id.clone()))
        .map(|(id, purpose)| {
            let installed = installed.iter().any(|model| model.descriptor.id == id);
            let descriptor = catalog
                .as_ref()
                .and_then(|catalog| image_download_descriptor(catalog, &id).ok());
            descriptor.map_or_else(
                || SetupModelPlan {
                    id,
                    purpose: purpose.into(),
                    installed,
                    size_bytes: None,
                    download_available: false,
                    download_error: None,
                    files: Vec::new(),
                },
                |descriptor| {
                    suite_model_plan_with(paths, &descriptor, purpose, installed, &mut resolve)
                },
            )
        })
        .collect()
}

pub fn catalog_model_download_plan(
    paths: &MeaisPaths,
    model_id: &str,
    purpose: &str,
) -> Result<SetupModelPlan, String> {
    let paths = paths.clone();
    let model_id = model_id.to_owned();
    let purpose = purpose.to_owned();
    outside_tokio_runtime(move || {
        let mut resolver = SuiteSourceResolver::new();
        catalog_model_download_plan_with(&paths, &model_id, &purpose, |descriptor, file| {
            resolver.resolve_file(descriptor, file)
        })
    })
}

/// Build the full default set with one injected resolver. The resolver is the
/// only metadata network boundary; tests supply deterministic offline results.
pub(crate) fn full_model_download_plan_with<F>(
    paths: &MeaisPaths,
    recommendation: &SetupRecommendation,
    mut resolve: F,
) -> crate::full_setup::FullModelPlan
where
    F: FnMut(&SuiteModelDescriptor, &SuiteModelFile) -> Result<String, String>,
{
    crate::full_setup::full_model_plan_with(
        recommendation,
        |id, purpose| {
            catalog_model_download_plan_with(paths, id, purpose, &mut resolve).unwrap_or_else(
                |error| SetupModelPlan {
                    id: id.into(),
                    purpose: purpose.into(),
                    installed: false,
                    size_bytes: None,
                    download_available: false,
                    download_error: Some(error),
                    files: Vec::new(),
                },
            )
        },
        crate::full_setup::unavailable_full_model_entry,
    )
}

pub(crate) fn catalog_model_download_plan_with<F>(
    paths: &MeaisPaths,
    model_id: &str,
    purpose: &str,
    mut resolve: F,
) -> Result<SetupModelPlan, String>
where
    F: FnMut(&SuiteModelDescriptor, &SuiteModelFile) -> Result<String, String>,
{
    if model_id == FULL_PRECISION_TURBO_MODEL {
        return Err(format!(
            "The full-precision {FULL_PRECISION_TURBO_MODEL} package is not available for download; use {TURBO_16GB_MODEL} instead"
        ));
    }
    let catalog = SuiteCatalog::bundled().map_err(|error| error.to_string())?;
    let descriptor = image_download_descriptor(&catalog, model_id)?;
    let installed = ModelStore::new(paths.models())
        .list_installed()
        .unwrap_or_default()
        .iter()
        .any(|model| model.descriptor.id == model_id);
    Ok(suite_model_plan_with(
        paths,
        &descriptor,
        purpose,
        installed,
        |descriptor, file| resolve(descriptor, file),
    ))
}

fn suite_model_plan_with<F>(
    paths: &MeaisPaths,
    descriptor: &SuiteModelDescriptor,
    purpose: &str,
    installed: bool,
    mut resolve: F,
) -> SetupModelPlan
where
    F: FnMut(&SuiteModelDescriptor, &SuiteModelFile) -> Result<String, String>,
{
    let mut files = Vec::new();
    let mut errors = Vec::new();
    for file in &descriptor.files {
        match resolve(descriptor, file) {
            Ok(url) => {
                let p2p_fallback =
                    match crate::mdl::P2pFallbackSpec::from_signed_file(descriptor, &file.path) {
                        Ok(fallback) => fallback,
                        Err(error) => {
                            errors.push(error.to_string());
                            None
                        }
                    };
                files.push(SetupDownloadFile {
                    path: file.path.clone(),
                    destination: paths.models().join(&descriptor.id).join(&file.path),
                    url,
                    sha256: file.sha256.clone(),
                    size_bytes: file.size,
                    p2p_fallback,
                })
            }
            Err(error) => errors.push(error),
        }
    }
    let download_error = (!errors.is_empty()).then(|| errors.join("\n"));
    SetupModelPlan {
        id: descriptor.id.clone(),
        purpose: purpose.into(),
        installed,
        size_bytes: Some(descriptor.size_bytes()),
        download_available: !descriptor.files.is_empty() && errors.is_empty(),
        download_error,
        files,
    }
}

pub fn finalize_model_if_ready(paths: &MeaisPaths, model_id: &str) -> io::Result<bool> {
    let catalog = SuiteCatalog::bundled().map_err(io::Error::other)?;
    if catalog.model(model_id).is_none() {
        return Ok(false);
    }
    let descriptor = image_download_descriptor(&catalog, model_id).map_err(io::Error::other)?;
    let root = paths.models().join(model_id);
    let ready = descriptor.files.iter().all(|file| {
        std::fs::metadata(root.join(&file.path))
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == file.size)
    });
    if !ready {
        return Ok(false);
    }
    let model_descriptor = runtime_descriptor(&descriptor);
    write_json_atomically(
        &root.join(crate::mdl::types::MODEL_DESCRIPTOR_FILE),
        &model_descriptor,
    )?;
    Ok(true)
}

pub const MANAGED_RUNTIME_STATE_SCHEMA: &str = "meais-managed-runtimes/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedRuntimeRecord {
    pub managed: bool,
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub details: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedRuntimeState {
    pub schema: String,
    pub components: BTreeMap<String, ManagedRuntimeRecord>,
}

impl Default for ManagedRuntimeState {
    fn default() -> Self {
        Self {
            schema: MANAGED_RUNTIME_STATE_SCHEMA.into(),
            components: std::collections::BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ManagedRuntimeStore {
    path: PathBuf,
}

impl ManagedRuntimeStore {
    pub fn new(paths: &MeaisPaths) -> Self {
        Self::from_path(paths.runtime().join("managed-runtimes.json"))
    }

    pub fn from_tools(tools: &Path) -> Self {
        let home = tools.parent().unwrap_or(tools);
        Self::from_path(home.join("runtime").join("managed-runtimes.json"))
    }

    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> io::Result<ManagedRuntimeState> {
        match read_json_with_backup::<ManagedRuntimeState>(&self.path) {
            Ok(recovered) if recovered.value.schema == MANAGED_RUNTIME_STATE_SCHEMA => {
                Ok(recovered.value)
            }
            Ok(recovered) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported managed runtime schema `{}`",
                    recovered.value.schema
                ),
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                Ok(ManagedRuntimeState::default())
            }
            Err(error) => Err(error),
        }
    }

    pub fn record(
        &self,
        component: &str,
        path: PathBuf,
        backend: Option<String>,
        details: BTreeMap<String, String>,
    ) -> io::Result<ManagedRuntimeRecord> {
        let mut state = self.load()?;
        let record = ManagedRuntimeRecord {
            managed: true,
            path,
            backend,
            details,
        };
        state.components.insert(component.into(), record.clone());
        write_json_with_backup(&self.path, &state)?;
        Ok(record)
    }
}

pub fn runtime_descriptor(descriptor: &SuiteModelDescriptor) -> ModelDescriptor {
    let kind = match descriptor.task.as_str() {
        "text-generation" => ModelKind::Llm,
        "text-to-speech" => ModelKind::Tts,
        "automatic-speech-recognition" => ModelKind::Asr,
        "text-to-image" | "image-to-image" => ModelKind::Diffusion,
        _ => ModelKind::Other,
    };
    let mut metadata = std::collections::BTreeMap::new();
    metadata.insert(
        "min_vram_gib".into(),
        serde_json::Value::from(descriptor.tier.min_vram_gib),
    );
    metadata.insert(
        "recommended_vram_gib".into(),
        serde_json::Value::from(descriptor.tier.recommended_vram_gib),
    );
    ModelDescriptor {
        schema: crate::mdl::types::MODEL_SCHEMA.into(),
        id: descriptor.id.clone(),
        name: descriptor.display_name.clone(),
        version: "1.0.0".into(),
        description: Some(descriptor.task.clone()),
        kind,
        license: LicenseInfo {
            spdx: descriptor.license.clone(),
            name: None,
            url: None,
        },
        files: descriptor
            .files
            .iter()
            .map(|file| ModelFile {
                path: file.path.clone(),
                sha256: file.sha256.clone(),
                size_bytes: file.size,
                media_type: None,
                required: true,
            })
            .collect(),
        tags: vec!["setup-wizard".into()],
        metadata,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::automode::{
        generation_preset, BF16_RAM_MIN_MB, TURBO_16GB_PRECISION, TURBO_BF16_PRECISION,
    };

    #[test]
    fn recommendations_cover_the_vram_tiers_and_exact_boundaries() {
        assert_eq!(recommend_for_vram(0, 64 * 1024).tier, VramTier::Below16);
        assert_eq!(
            recommend_for_vram(16 * 1024 - 1, 64 * 1024).tier,
            VramTier::Below16
        );
        let sixteen = recommend_for_vram(16 * 1024, 64 * 1024);
        assert_eq!(sixteen.tier, VramTier::From16To23);
        assert_eq!(sixteen.image_model_id, TURBO_16GB_MODEL);
        assert!(!sixteen.cpu_offload);
        assert_eq!(
            recommend_for_vram(22 * 1024, 64 * 1024).tier,
            VramTier::From16To23
        );
        assert_eq!(
            recommend_for_vram(22_999, 64 * 1024).tier,
            VramTier::From16To23
        );
        assert_eq!(
            recommend_for_vram(23_000, 64 * 1024).tier,
            VramTier::AtLeast24
        );
        assert_eq!(
            recommend_for_vram(23_028, 64 * 1024).tier,
            VramTier::AtLeast24
        );
        let twenty_four = recommend_for_vram(24 * 1024, 64 * 1024);
        assert_eq!(twenty_four.tier, VramTier::AtLeast24);
        assert_eq!(twenty_four.image_model_id, TURBO_BF16_MODEL);
        assert_eq!(twenty_four.image_precision, "bf16");
        assert!(twenty_four.notes[0].contains("BF16"));

        for recommendation in [
            recommend_for_vram(8 * 1024, 64 * 1024),
            recommend_for_vram(16 * 1024 - 1, 64 * 1024),
            sixteen.clone(),
            recommend_for_vram(23_028, 64 * 1024),
            twenty_four,
        ] {
            assert_eq!(recommendation.chat_model_id, DEFAULT_CHAT_MODEL_ID);
            assert_eq!(recommendation.dubbing_model_ids, DEFAULT_DUBBING_MODEL_IDS);
            let expected = if recommendation.tier == VramTier::AtLeast24 {
                TURBO_BF16_MODEL
            } else {
                TURBO_16GB_MODEL
            };
            assert_eq!(recommendation.image_model_id, expected);
            assert_ne!(recommendation.image_model_id, "z-image-turbo");
            assert_ne!(recommendation.image_model_id, "z-image");
        }
        assert!(recommend_for_vram(12 * 1024, 64 * 1024).cpu_offload);
        assert_eq!(sixteen.image_steps, 8);
        assert_eq!(recommend_for_vram(23_028, 64 * 1024).image_steps, 8);
        assert_eq!(recommend_for_vram(8 * 1024, 64 * 1024).image_steps, 8);
    }

    #[test]
    fn recommendation_requires_64gb_ram_for_bf16() {
        for (vram_mb, ram_mb, expected_model, expected_precision) in [
            (24 * 1024, 32 * 1024, TURBO_16GB_MODEL, "fp8"),
            (24 * 1024, 64 * 1024, TURBO_BF16_MODEL, "bf16"),
            (16 * 1024, 64 * 1024, TURBO_16GB_MODEL, "fp8"),
        ] {
            let recommendation = recommend_for_vram(vram_mb, ram_mb);
            assert_eq!(recommendation.image_model_id, expected_model);
            assert_eq!(recommendation.image_precision, expected_precision);
        }
        assert_eq!(
            recommend_for_vram(24 * 1024, BF16_RAM_MIN_MB - 1).image_model_id,
            TURBO_16GB_MODEL
        );
        assert_eq!(
            recommend_for_vram(24 * 1024, BF16_RAM_MIN_MB).image_model_id,
            TURBO_BF16_MODEL
        );
    }

    #[test]
    fn setup_recommendations_share_automode_tiers_precision_and_labels() {
        assert_eq!(TURBO_16GB_PRECISION, "fp8");
        assert_eq!(TURBO_BF16_PRECISION, "bf16");
        assert_eq!(BF16_RAM_MIN_MB, BF16_RAM_MIN_GIB * 1024);
        for (vram_mb, ram_mb) in [
            (8 * 1024, 32 * 1024),
            (16 * 1024 - 1, 64 * 1024),
            (16 * 1024, 64 * 1024),
            (23_000 - 1, 64 * 1024),
            (23_000, BF16_RAM_MIN_MB - 1),
            (23_028, BF16_RAM_MIN_MB - 1),
            (23_028, BF16_RAM_MIN_MB),
            (24 * 1024, 64 * 1024),
        ] {
            let recommendation = recommend_for_vram(vram_mb, ram_mb);
            let tier = classify_hardware(vram_mb, ram_mb);
            let automatic =
                generation_preset(tier, vram_mb as f64 / 1024.0, ram_mb as f64 / 1024.0, &[]);
            assert_eq!(recommendation.image_model_id, automatic.model_id);
            assert_eq!(recommendation.image_precision, automatic.precision);
            assert_eq!(recommendation.image_steps, automatic.steps);
            assert_eq!(
                recommendation.image_precision == "bf16",
                recommendation.image_model_id == TURBO_BF16_MODEL
            );
            assert!(!matches!(
                recommendation.image_precision.as_str(),
                "fp32" | "float32" | "fp16" | "float16"
            ));
            assert!(
                recommendation.notes[0].contains(&recommendation.image_precision.to_uppercase())
            );
            if recommendation.tier == VramTier::Below16 {
                assert!(recommendation.cpu_offload);
            } else {
                assert!(!recommendation.cpu_offload);
            }
        }
        let note_16 = &recommend_for_vram(16 * 1024, 64 * 1024).notes[0];
        assert!(note_16.contains("FP8"), "{note_16}");
        let note_24_low_ram = &recommend_for_vram(24 * 1024, 32 * 1024).notes[0];
        assert!(
            note_24_low_ram.contains(&format!("{BF16_RAM_MIN_GIB} GiB")),
            "{note_24_low_ram}"
        );
    }

    #[test]
    fn completion_and_skip_markers_survive_reopening_and_reset() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let store = SetupMarkerStore::new(&paths);
        assert_eq!(store.load().expect("empty marker"), None);

        let skipped = store.record(SetupOutcome::Skipped).expect("skip marker");
        assert_eq!(skipped.outcome, SetupOutcome::Skipped);
        assert!(store.path().is_file());
        assert_eq!(
            SetupMarkerStore::new(&paths)
                .load()
                .expect("reload skip")
                .expect("marker")
                .outcome,
            SetupOutcome::Skipped
        );

        store
            .record(SetupOutcome::Completed)
            .expect("completion marker");
        assert_eq!(
            store
                .load()
                .expect("reload completion")
                .expect("marker")
                .outcome,
            SetupOutcome::Completed
        );
        store.reset().expect("reset");
        assert_eq!(store.load().expect("empty after reset"), None);
        assert!(!store.backup_path().exists());
        store.reset().expect("idempotent reset");
    }

    #[test]
    fn backend_choices_follow_os_arch_and_vendor_without_fp32() {
        assert_eq!(
            runtime_backend_choice(true, true, "windows", "x86_64"),
            SdCliBackend::Cuda12
        );
        assert_eq!(
            runtime_backend_choice(true, true, "linux", "x86_64"),
            SdCliBackend::Cuda12
        );
        assert_eq!(
            sd_cli_backend_choice(true, true, "linux", "x86_64"),
            SdCliBackend::Vulkan
        );
        assert_eq!(
            sd_cli_backend_choice(true, true, "windows", "x86_64"),
            SdCliBackend::Cuda12
        );
        assert_eq!(
            runtime_backend_choice(false, true, "linux", "x86_64"),
            SdCliBackend::Vulkan
        );
        assert_eq!(
            runtime_backend_choice(false, false, "windows", "x86_64"),
            SdCliBackend::Cpu
        );
        assert_eq!(
            runtime_backend_choice(false, true, "macos", "aarch64"),
            SdCliBackend::Cpu
        );
        assert_eq!(
            runtime_backend_choice(true, true, "macos", "aarch64"),
            SdCliBackend::Cpu
        );
        let nvidia = HardwareProfile {
            gpus: vec![crate::hardware::GpuInfo {
                name: "GPU".into(),
                vendor: "NVIDIA".into(),
                device_id: None,
                total_vram_mb: 24 * 1024,
                free_vram_mb: 20 * 1024,
                driver_version: None,
            }],
            ram: crate::hardware::RamInfo {
                total_mb: 64 * 1024,
                available_mb: 32 * 1024,
            },
            probed_at: Utc::now(),
        };
        assert_eq!(
            sd_cli_backend_candidates(Some(&nvidia)),
            if cfg!(all(windows, target_arch = "x86_64")) {
                vec![
                    SdCliBackend::Cuda12,
                    SdCliBackend::Vulkan,
                    SdCliBackend::Cpu,
                ]
            } else {
                vec![SdCliBackend::Vulkan, SdCliBackend::Cpu]
            }
        );
        assert_eq!(sd_cli_backend_candidates(None), vec![SdCliBackend::Cpu]);
    }

    #[test]
    fn managed_runtime_store_persists_and_validates_schema() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let store = ManagedRuntimeStore::new(&paths);
        assert!(store.load().expect("empty state").components.is_empty());
        let recorded = store
            .record(
                "llama-server",
                paths.tools().join("llama-cpp/llama-server"),
                Some("cpu".into()),
                BTreeMap::from([("release".into(), "b13721".into())]),
            )
            .expect("record");
        assert!(recorded.managed);
        let reloaded = ManagedRuntimeStore::new(&paths)
            .load()
            .expect("reload state");
        assert_eq!(reloaded.schema, MANAGED_RUNTIME_STATE_SCHEMA);
        assert_eq!(reloaded.components["llama-server"], recorded);
        std::fs::write(store.path(), r#"{"schema":"other/1","components":{}}"#)
            .expect("overwrite schema");
        assert!(store.load().is_err());
    }

    #[test]
    fn full_precision_turbo_catalog_download_is_rejected() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let error = catalog_model_download_plan(&paths, FULL_PRECISION_TURBO_MODEL, "Images")
            .expect_err("full-precision Turbo must not be offered");
        assert!(error.contains(TURBO_16GB_MODEL));
        assert!(!paths.models().exists());
    }

    #[test]
    fn plan_has_verified_fp8_sources_without_downloading_weights() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let plan = model_download_plan_with(
            &paths,
            &recommend_for_vram(16 * 1024, 64 * 1024),
            |descriptor, file| {
                crate::mdl::resolve_suite_file_with(descriptor, file, |source| {
                    let revision = source.revision.as_deref().unwrap_or_default();
                    let quantized = revision == "111b2548fc0ef370976c9b43d1aed976cb7a2cf2"
                        && file.path != "transformer/config.json";
                    let remote_path = if quantized {
                        format!("fp8/{}", file.path)
                    } else {
                        file.path.clone()
                    };
                    let lfs_oid = file
                        .path
                        .ends_with(".safetensors")
                        .then(|| file.sha256.clone());
                    let mut entries = vec![crate::mdl::SuiteRemoteFile {
                        path: remote_path,
                        size: file.size,
                        lfs_oid,
                    }];
                    if quantized {
                        entries.push(crate::mdl::SuiteRemoteFile {
                            path: file.path.clone(),
                            size: file.size + 1,
                            lfs_oid: Some("cd".repeat(32)),
                        });
                    }
                    Ok(entries)
                })
            },
        );
        let image = plan
            .iter()
            .find(|model| model.id == TURBO_16GB_MODEL)
            .expect("image plan");
        assert!(image.download_available, "{:?}", image.download_error);
        assert!(!image.installed);
        assert!(image.size_bytes.is_some());
        assert!(image
            .files
            .iter()
            .all(|file| file.url.starts_with("https://")));
        for file in &image.files {
            if file
                .url
                .contains("111b2548fc0ef370976c9b43d1aed976cb7a2cf2")
                && file.path != "transformer/config.json"
            {
                assert!(file.url.contains("/fp8/"), "{}", file.url);
            }
        }
        assert!(image.files.iter().any(|file| {
            file.path == "transformer/config.json"
                && file.url.contains("meais-z-image-turbo-bf16")
                && !file.url.contains("/fp8/")
        }));
        for path in [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "tokenizer/tokenizer.json",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ] {
            let file = image
                .files
                .iter()
                .find(|file| file.path == path)
                .unwrap_or_else(|| panic!("missing shared file {path}"));
            assert!(file.url.contains(Z_IMAGE_TURBO_MIRROR), "{}", file.url);
            assert!(file.url.contains("/resolve/main/"), "{}", file.url);
        }
        assert!(image.files.iter().all(|file| {
            !file
                .url
                .contains("097de9bed91ab31e143aa0920c3c32c6a7eddbec")
        }));
        for model_id in
            std::iter::once(DEFAULT_CHAT_MODEL_ID).chain(DEFAULT_DUBBING_MODEL_IDS.iter().copied())
        {
            assert!(plan
                .iter()
                .find(|model| model.id == model_id)
                .is_some_and(|model| model.download_available));
        }
        assert!(!paths.models().exists());
    }

    #[test]
    fn bf16_plan_combines_bf16_transformer_fp8_encoder_and_main_shared_files() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let plan = model_download_plan_with(
            &paths,
            &recommend_for_vram(24 * 1024, 64 * 1024),
            |descriptor, file| {
                crate::mdl::resolve_suite_file_with(descriptor, file, |source| {
                    let revision = source.revision.as_deref().unwrap_or_default();
                    let quantized = revision == "111b2548fc0ef370976c9b43d1aed976cb7a2cf2"
                        && file.path != "transformer/config.json";
                    let remote_path = if quantized {
                        format!("fp8/{}", file.path)
                    } else {
                        file.path.clone()
                    };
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
        let image = plan
            .iter()
            .find(|model| model.id == TURBO_BF16_MODEL)
            .expect("BF16 image plan");
        assert!(image.download_available, "{:?}", image.download_error);
        assert!(image.files.iter().any(|file| {
            file.path == "transformer/diffusion_pytorch_model-00001-of-00003.safetensors"
                && file.url.contains("meais-z-image-turbo-bf16")
        }));
        assert!(image.files.iter().any(|file| {
            file.path == "text_encoder/model-00001-of-00003.safetensors"
                && file.url.contains(Z_IMAGE_TURBO_MIRROR)
                && file.url.contains("/fp8/")
        }));
        assert!(!image.files.iter().any(|file| {
            file.path == "text_encoder/model-00001-of-00003.safetensors"
                && file.url.contains("/resolve/main/text_encoder/")
        }));
        for path in [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "tokenizer/tokenizer.json",
            "vae/diffusion_pytorch_model.safetensors",
        ] {
            let file = image
                .files
                .iter()
                .find(|file| file.path == path)
                .unwrap_or_else(|| panic!("missing shared file {path}"));
            assert!(file.url.contains("/resolve/main/"), "{}", file.url);
        }
        assert!(image.files.iter().all(|file| {
            !file
                .url
                .contains("097de9bed91ab31e143aa0920c3c32c6a7eddbec")
                && !file.url.contains("Tongyi-MAI")
        }));
    }
}
