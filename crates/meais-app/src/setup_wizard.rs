use std::collections::BTreeSet;
use std::io;
use std::path::PathBuf;

use meais_core::automode::{FULL_PRECISION_TURBO_MODEL, TURBO_16GB_MODEL};
use meais_core::mdl::{DownloadJob, SuiteCatalog};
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WizardNotice {
    Success(String),
    Error(String),
}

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
    plan_task: Option<BackgroundTask<(Vec<SetupModelPlan>, Option<PathBuf>)>>,
    pending_model_downloads: Vec<(String, BackgroundTask<Result<SetupModelPlan, String>>)>,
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
            let ffmpeg_path = meais_dubbing::ffmpeg::discover_ffmpeg(&paths.tools());
            (models, ffmpeg_path)
        }));
    }

    pub fn has_pending_downloads(&self) -> bool {
        !self.pending_model_downloads.is_empty()
    }

    pub fn poll_background(&mut self, jobs: &mut JobsState) {
        let plan_outcome = self.plan_task.as_ref().map(|task| task.poll());
        match plan_outcome {
            Some(TaskPoll::Ready((models, ffmpeg_path))) => {
                self.models = models;
                self.ffmpeg_path = ffmpeg_path;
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
