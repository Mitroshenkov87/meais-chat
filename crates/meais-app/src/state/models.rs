use crate::jobs::JobsState;
use meais_core::automode::HardwareTier;
use meais_core::license_gate::LicenseGate;
use meais_core::mdl::huggingface_search_url;
use meais_core::mdl::parse_huggingface_models;
use meais_core::mdl::verify_file_sha256;
use meais_core::mdl::DownloadJob;
use meais_core::mdl::HuggingFaceModel;
use meais_core::mdl::InstalledModel;
use meais_core::mdl::ModelCatalog;
use meais_core::mdl::ModelStore;
use meais_core::mdl::SafetyPolicy;
use meais_core::mdl::SuiteCatalog;
use meais_core::mdl::HF_SEARCH_LIMIT;
use meais_core::mdl::{ModelDescriptor, ModelKind};
use meais_core::MeaisPaths;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::TryRecvError;
use std::time::Duration;
use std::time::Instant;

use super::{BackgroundTask, TaskPoll};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AutomaticTask {
    Canvas,
    ImageLora,
    VoiceLora,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct AutomaticApplyKey {
    pub(super) tier: HardwareTier,
    pub(super) total_ram_mb: u64,
    pub(super) task: AutomaticTask,
    pub(super) dataset_size: Option<usize>,
}

pub struct RightPanelViewState {
    pub collapsed: bool,
    pub open_explicitly_set: bool,
    pub automatic: bool,
    pub manual_settings: bool,
    pub automatic_reason: String,
    pub automatic_precision: String,
    pub catalog: Option<SuiteCatalog>,
    pub catalog_error: Option<String>,
    pub our_models_filter: String,
    pub show_all_hf: bool,
    pub hf_query: String,
    pub hf_results: Vec<HuggingFaceModel>,
    pub hf_loading: bool,
    pub hf_error: Option<String>,
    pub hf_last_edit: Instant,
    pub hf_dirty: bool,
    hf_receiver: Option<Receiver<Result<Vec<HuggingFaceModel>, String>>>,
    pub(super) last_automatic: Option<AutomaticApplyKey>,
}

impl Default for RightPanelViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl RightPanelViewState {
    pub fn new() -> Self {
        let (catalog, catalog_error) = match SuiteCatalog::bundled() {
            Ok(catalog) => (Some(catalog), None),
            Err(error) => (None, Some(error.to_string())),
        };
        Self {
            collapsed: true,
            open_explicitly_set: false,
            automatic: true,
            manual_settings: false,
            automatic_reason: String::new(),
            automatic_precision: String::new(),
            catalog,
            catalog_error,
            our_models_filter: String::new(),
            show_all_hf: false,
            hf_query: String::new(),
            hf_results: Vec::new(),
            hf_loading: false,
            hf_error: None,
            hf_last_edit: Instant::now(),
            hf_dirty: false,
            hf_receiver: None,
            last_automatic: None,
        }
    }

    pub fn set_collapsed(&mut self, collapsed: bool) {
        self.collapsed = collapsed;
        self.open_explicitly_set = true;
    }

    pub fn set_automatic(&mut self, automatic: bool) {
        self.automatic = automatic;
        self.manual_settings = !automatic;
        self.last_automatic = None;
    }

    pub fn set_manual_settings(&mut self, manual: bool) {
        self.manual_settings = manual;
        self.automatic = !manual;
        self.last_automatic = None;
    }

    pub fn set_hf_enabled(&mut self, enabled: bool) {
        self.show_all_hf = enabled;
        if enabled {
            self.hf_dirty = true;
            self.hf_last_edit = Instant::now()
                .checked_sub(Duration::from_millis(600))
                .unwrap_or_else(Instant::now);
        }
    }

    pub fn hf_query_changed(&mut self) {
        self.hf_dirty = true;
        self.hf_last_edit = Instant::now();
    }

    pub fn hf_needs_repaint(&self) -> bool {
        self.show_all_hf && (self.hf_loading || self.hf_dirty)
    }

    pub fn poll_hf(&mut self, runtime: &tokio::runtime::Runtime, pipeline_tag: Option<&str>) {
        let completed = self
            .hf_receiver
            .as_ref()
            .map(|receiver| receiver.try_recv());
        match completed {
            Some(Ok(Ok(models))) => {
                self.hf_results = models;
                self.hf_loading = false;
                self.hf_error = None;
                self.hf_receiver = None;
            }
            Some(Ok(Err(error))) => {
                self.hf_loading = false;
                self.hf_error = Some(error);
                self.hf_receiver = None;
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.hf_loading = false;
                self.hf_error = Some("The model search worker disconnected".into());
                self.hf_receiver = None;
            }
            Some(Err(TryRecvError::Empty)) | None => {}
        }
        if !self.show_all_hf
            || !self.hf_dirty
            || self.hf_receiver.is_some()
            || self.hf_last_edit.elapsed() < Duration::from_millis(500)
        {
            return;
        }
        let url = match huggingface_search_url(&self.hf_query, HF_SEARCH_LIMIT, pipeline_tag) {
            Ok(url) => url,
            Err(error) => {
                self.hf_error = Some(error.to_string());
                self.hf_dirty = false;
                return;
            }
        };
        self.hf_dirty = false;
        self.hf_loading = true;
        self.hf_error = None;
        let (sender, receiver) = std::sync::mpsc::channel();
        runtime.spawn(async move {
            let result = async {
                let url = SafetyPolicy::default()
                    .check(&url)
                    .map_err(|error| error.to_string())?;
                let response = reqwest::Client::builder()
                    .redirect(reqwest::redirect::Policy::none())
                    .timeout(Duration::from_secs(20))
                    .build()
                    .map_err(|error| error.to_string())?
                    .get(url)
                    .send()
                    .await
                    .map_err(|error| error.to_string())?;
                if !response.status().is_success() {
                    return Err(format!("Hugging Face returned HTTP {}", response.status()));
                }
                let bytes = response.bytes().await.map_err(|error| error.to_string())?;
                parse_huggingface_models(&bytes).map_err(|error| error.to_string())
            }
            .await;
            let _ = sender.send(result);
        });
        self.hf_receiver = Some(receiver);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCatalogGroup {
    Main,
    Helper,
    BundledLora,
}

/// Installed descriptors can lose their original setup task (`ModelKind::Other`),
/// so stable id markers supplement the descriptor kind.
pub fn model_catalog_group(model: &ModelDescriptor) -> ModelCatalogGroup {
    let id = model.id.to_ascii_lowercase();
    if matches!(model.kind, ModelKind::Other)
        && ["lora", "training-adapter", "training_adapter"]
            .into_iter()
            .any(|marker| id.contains(marker))
    {
        return ModelCatalogGroup::BundledLora;
    }
    match model.kind {
        ModelKind::Llm | ModelKind::Diffusion | ModelKind::Video => ModelCatalogGroup::Main,
        ModelKind::Other
            if model.description.as_deref().is_some_and(|description| {
                ["text-to-image", "image-to-image", "image-generation"]
                    .into_iter()
                    .any(|task| description.contains(task))
            }) =>
        {
            ModelCatalogGroup::Main
        }
        ModelKind::Lora => ModelCatalogGroup::BundledLora,
        ModelKind::Tts
        | ModelKind::Asr
        | ModelKind::Embedding
        | ModelKind::Upscaler
        | ModelKind::Other => ModelCatalogGroup::Helper,
    }
}

pub fn bundled_lora_is_nsfw(model: &ModelDescriptor) -> bool {
    model
        .metadata
        .get("content_rating")
        .and_then(serde_json::Value::as_str)
        == Some("nsfw")
        || model
            .tags
            .iter()
            .any(|tag| tag.eq_ignore_ascii_case("nsfw"))
        || model.id.to_ascii_lowercase().contains("nsfw")
}

pub fn filter_installed_models<'a>(
    models: impl IntoIterator<Item = &'a ModelDescriptor>,
    query: &str,
    nsfw_enabled: bool,
) -> impl Iterator<Item = &'a ModelDescriptor> {
    let query = query.trim().to_lowercase();
    models.into_iter().filter(move |model| {
        let matches = query.is_empty()
            || model.name.to_lowercase().contains(&query)
            || model.id.to_lowercase().contains(&query)
            || format!("{:?}", model.kind).to_lowercase().contains(&query)
            || model
                .tags
                .iter()
                .any(|tag| tag.to_lowercase().contains(&query));
        matches
            && (nsfw_enabled
                || model_catalog_group(model) != ModelCatalogGroup::BundledLora
                || !bundled_lora_is_nsfw(model))
    })
}

pub struct ModelsViewState {
    pub installed: Vec<InstalledModel>,
    pub catalog: Option<ModelCatalog>,
    pub bundled_catalog: Option<SuiteCatalog>,
    pub catalog_path: String,
    pub filter: String,
    pub selected: Option<String>,
    pub verification: BTreeMap<String, String>,
    pub verify_requested: Option<String>,
    pub license_gate: LicenseGate,
    pub notice: Option<String>,
    pub trained_loras: crate::state::TrainedLoraLibrary,
    pub trained_lora_delete: Option<String>,
    pub trained_lora_export: Option<String>,
    pub trained_lora_task: Option<BackgroundTask<Result<String, String>>>,
    pub trained_lora_last_nsfw: Option<bool>,
    models_dir: PathBuf,
    verify_task: Option<BackgroundTask<(String, String)>>,
    bundled_download_tasks: Vec<(
        String,
        BackgroundTask<Result<meais_core::setup::SetupModelPlan, String>>,
    )>,
}

impl ModelsViewState {
    pub fn new(paths: &MeaisPaths) -> Self {
        let installed = ModelStore::new(paths.models())
            .list_installed()
            .unwrap_or_default();
        let selected = installed.first().map(|model| model.descriptor.id.clone());
        let (bundled_catalog, catalog_error) = match SuiteCatalog::bundled() {
            Ok(catalog) => (Some(catalog), None),
            Err(error) => (None, Some(error.to_string())),
        };
        Self {
            installed,
            catalog: None,
            bundled_catalog,
            catalog_path: paths
                .models()
                .join("index.json")
                .to_string_lossy()
                .into_owned(),
            filter: String::new(),
            selected,
            verification: BTreeMap::new(),
            verify_requested: None,
            license_gate: LicenseGate::default(),
            notice: catalog_error,
            trained_loras: crate::state::TrainedLoraLibrary::default(),
            trained_lora_delete: None,
            trained_lora_export: None,
            trained_lora_task: None,
            trained_lora_last_nsfw: None,
            models_dir: paths.models().to_path_buf(),
            verify_task: None,
            bundled_download_tasks: Vec::new(),
        }
    }

    pub fn poll_trained_lora_task(&mut self) {
        let Some(outcome) = self.trained_lora_task.as_ref().map(|task| task.poll()) else {
            return;
        };
        if matches!(outcome, TaskPoll::Pending) {
            return;
        }
        self.trained_lora_task = None;
        self.trained_lora_export = None;
        match outcome {
            TaskPoll::Ready(result) => {
                self.notice = Some(match result {
                    Ok(message) => message,
                    Err(error) => error,
                })
            }
            TaskPoll::Disconnected => {
                self.notice = Some("The LoRA export stopped unexpectedly".into())
            }
            TaskPoll::Pending => unreachable!(),
        }
    }

    pub fn refresh(&mut self, paths: &MeaisPaths) {
        match ModelStore::new(paths.models()).list_installed() {
            Ok(installed) => {
                self.installed = installed;
                if self.selected.as_deref().is_none_or(|selected| {
                    !self
                        .installed
                        .iter()
                        .any(|model| model.descriptor.id == selected)
                }) {
                    self.selected = self
                        .installed
                        .first()
                        .map(|model| model.descriptor.id.clone());
                }
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn load_catalog(&mut self) {
        match ModelCatalog::open(self.catalog_path.trim()) {
            Ok(catalog) => {
                self.notice = Some(format!(
                    "Verified catalog serial {} with {} entries",
                    catalog.serial(),
                    catalog.entries().len()
                ));
                self.catalog = Some(catalog);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn verification_running(&self) -> bool {
        self.verify_task.is_some() || self.verify_requested.is_some()
    }

    pub fn bundled_downloads_running(&self) -> bool {
        !self.bundled_download_tasks.is_empty()
    }

    pub fn poll_verification(&mut self, runtime: &tokio::runtime::Runtime) {
        let outcome = self.verify_task.as_ref().map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready((model_id, message))) => {
                self.verify_task = None;
                self.verification.insert(model_id, message);
            }
            Some(TaskPoll::Disconnected) => {
                self.verify_task = None;
            }
            Some(TaskPoll::Pending) | None => {}
        }
        if self.verify_task.is_some() {
            return;
        }
        let Some(model_id) = self.verify_requested.take() else {
            return;
        };
        let store = ModelStore::new(&self.models_dir);
        self.verification.insert(
            model_id.clone(),
            "Verifying manifest and required checksums…".into(),
        );
        let future = async move {
            let result = run_model_verification(&store, &model_id).await;
            let message = match result {
                Ok(message) => message,
                Err(error) => format!("Verification failed: {error}"),
            };
            (model_id, message)
        };
        self.verify_task = Some(BackgroundTask::from_runtime(runtime, future));
    }

    pub fn download_bundled_model(
        &mut self,
        paths: &MeaisPaths,
        _jobs: &mut JobsState,
        model_id: &str,
    ) {
        let paths = paths.clone();
        let id = model_id.to_owned();
        self.bundled_download_tasks.push((
            id.clone(),
            BackgroundTask::spawn(move || {
                meais_core::setup::catalog_model_download_plan(&paths, &id, "Model Manager")
            }),
        ));
        self.notice = Some(format!("Resolving verified sources for {model_id}…"));
    }

    pub fn poll_bundled_downloads(&mut self, jobs: &mut JobsState) {
        let mut i = 0;
        while i < self.bundled_download_tasks.len() {
            let outcome = self.bundled_download_tasks[i].1.poll();
            match outcome {
                TaskPoll::Ready(result) => {
                    let (model_id, _) = self.bundled_download_tasks.remove(i);
                    let result = result.and_then(|plan| {
                        if !plan.download_available {
                            return Err(plan.download_error.unwrap_or_else(|| {
                                format!("No verified download source is available for {model_id}")
                            }));
                        }
                        let mut count = 0;
                        for file in plan.files {
                            jobs.queue_download(
                                DownloadJob::new(
                                    plan.id.clone(),
                                    file.url,
                                    file.destination,
                                    file.sha256,
                                    Some(file.size_bytes),
                                )
                                .with_p2p_fallback(file.p2p_fallback),
                            )?;
                            count += 1;
                        }
                        Ok(count)
                    });
                    self.notice = Some(match result {
                        Ok(count) => format!("Queued {count} verified files for {model_id}"),
                        Err(error) => error,
                    });
                }
                TaskPoll::Disconnected => {
                    let (model_id, _) = self.bundled_download_tasks.remove(i);
                    self.notice = Some(format!(
                        "Resolving download sources for {model_id} failed unexpectedly"
                    ));
                }
                TaskPoll::Pending => i += 1,
            }
        }
    }
}

async fn run_model_verification(store: &ModelStore, model_id: &str) -> Result<String, String> {
    let descriptor = store
        .read_model(model_id)
        .map_err(|error| error.to_string())?;
    descriptor.validate().map_err(|error| error.to_string())?;
    let root = store
        .resolve_model_path(model_id)
        .map_err(|error| error.to_string())?;
    let required = descriptor.required_files().cloned().collect::<Vec<_>>();
    let mut verified = 0_usize;
    for file in required {
        let path = root.join(&file.path);
        if verify_file_sha256(&path, &file.sha256)
            .await
            .map_err(|error| error.to_string())?
        {
            verified += 1;
        } else {
            return Err(format!("Checksum mismatch: {}", path.display()));
        }
    }
    Ok(format!(
        "Manifest valid · {verified} required checksums verified"
    ))
}

#[cfg(test)]
mod catalog_tests {
    use super::*;
    use meais_core::mdl::types::{LicenseInfo, MODEL_SCHEMA};
    use meais_core::mdl::ModelKind;

    fn model(id: &str, kind: ModelKind) -> ModelDescriptor {
        ModelDescriptor {
            schema: MODEL_SCHEMA.into(),
            id: id.into(),
            name: id.into(),
            version: "1".into(),
            description: None,
            kind,
            license: LicenseInfo {
                spdx: "Apache-2.0".into(),
                name: None,
                url: None,
            },
            files: Vec::new(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn classifies_primary_helpers_and_bundled_adapters() {
        for (descriptor, expected) in [
            (model("qwen-chat", ModelKind::Llm), ModelCatalogGroup::Main),
            (
                model("z-image-turbo", ModelKind::Diffusion),
                ModelCatalogGroup::Main,
            ),
            (model("video", ModelKind::Video), ModelCatalogGroup::Main),
            (model("piper", ModelKind::Tts), ModelCatalogGroup::Helper),
            (model("whisper", ModelKind::Asr), ModelCatalogGroup::Helper),
            (
                model("upscaler", ModelKind::Upscaler),
                ModelCatalogGroup::Helper,
            ),
            (
                model("embedding", ModelKind::Embedding),
                ModelCatalogGroup::Helper,
            ),
            (
                model("z-image-turbo-nsfw-base-lora", ModelKind::Other),
                ModelCatalogGroup::BundledLora,
            ),
            (
                model("signed-style-lora", ModelKind::Lora),
                ModelCatalogGroup::BundledLora,
            ),
        ] {
            assert_eq!(model_catalog_group(&descriptor), expected);
        }
        let mut discovered_image = model("other-image", ModelKind::Other);
        discovered_image.description = Some("image-to-image".into());
        assert_eq!(
            model_catalog_group(&discovered_image),
            ModelCatalogGroup::Main
        );
    }

    #[test]
    fn filters_typed_queries_and_all_nsfw_bundled_loras() {
        let sfw = model("portrait-lora", ModelKind::Lora);
        let mut nsfw = model("night-lora", ModelKind::Lora);
        nsfw.metadata.insert(
            "content_rating".into(),
            serde_json::Value::String("nsfw".into()),
        );
        let helper = model("tts", ModelKind::Tts);
        let models = [&sfw, &nsfw, &helper];
        assert_eq!(filter_installed_models(models, "lora", false).count(), 1);
        assert_eq!(filter_installed_models(models, "lora", true).count(), 2);
        assert_eq!(filter_installed_models([&nsfw], "missing", true).count(), 0);
    }
}
