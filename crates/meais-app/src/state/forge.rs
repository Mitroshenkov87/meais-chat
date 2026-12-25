use meais_books::audiobook::voice_training::prepare_voice_dataset;
use meais_books::audiobook::voice_training::voice_id;
use meais_books::audiobook::voice_training::write_dry_run_manifest;
use meais_books::audiobook::voice_training::VoiceTrainingConfig;
use meais_books::audiobook::voice_training::VoiceTrainingPlan;
use meais_books::audiobook::voice_training::{
    dry_run as dry_run_voice, scan_dataset as scan_voice_dataset,
};
use meais_books::audiobook::voice_training::{
    TrainingClip, VoicePrepareRequest, VoicePrepareResult,
};
use meais_books::audiobook::voices::VoiceProfile;
use meais_books::audiobook::voices::VoiceRegistry;
use meais_core::automode::HardwareCapacity;
use meais_core::hardware::HardwareProfile;
use meais_core::MeaisPaths;
use meais_images::canvas::enhance_prompt;
use meais_images::canvas::CanvasJobSpec;
use meais_images::canvas::LoraStackEntry;
use meais_images::canvas::DEFAULT_BASE_MODEL_ID;
use meais_images::forge::discover_lora_library;
use meais_images::forge::scan_dataset;
use meais_images::forge::standard_lora_dir;
use meais_images::forge::standard_lora_dir_for;
use meais_images::forge::BaseModelKind;
use meais_images::forge::CaptionQueue;
use meais_images::forge::DatasetManifest;
use meais_images::forge::LoraLibraryEntry;
use meais_images::forge::LoraManifest;
use meais_images::forge::LoraRecord;
use meais_images::forge::LoraTrainingConfig;
use meais_images::forge::LoraTrainingMode;
use meais_images::forge::QualityGateConfig;
use meais_images::forge::TrainingJob;
use meais_images::policy::AdultContext;
use meais_images::policy::WorkerAgeEstimator;
use meais_images::QualityPreset;
use serde::Deserialize;
use serde::Serialize;
use std::path::PathBuf;

use super::{BackgroundTask, TaskPoll};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelForgeTab {
    #[serde(alias = "canvas")]
    #[serde(alias = "image-lora", alias = "image_lora")]
    Image,
    #[serde(alias = "voices")]
    #[serde(alias = "voice_lora")]
    Voice,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraMergeEntryState {
    pub path: String,
    pub weight: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub struct LoraMergeState {
    pub inputs: Vec<LoraMergeEntryState>,
    pub output_path: String,
    #[serde(default = "default_merge_rank")]
    pub rank: u32,
    pub alpha: String,
    pub name: String,
    pub content_rating: meais_images::forge::LoraMergeContentRating,
    #[serde(skip)]
    pub dry_run_plan: String,
    #[serde(skip)]
    pub task: Option<BackgroundTask<Result<meais_core::worker::WorkerResult, String>>>,
}

impl Default for LoraMergeEntryState {
    fn default() -> Self {
        Self {
            path: String::new(),
            weight: 1.0,
        }
    }
}

impl Default for LoraMergeState {
    fn default() -> Self {
        Self {
            inputs: vec![
                LoraMergeEntryState::default(),
                LoraMergeEntryState::default(),
            ],
            output_path: String::new(),
            rank: default_merge_rank(),
            alpha: String::new(),
            name: String::new(),
            content_rating: meais_images::forge::LoraMergeContentRating::Auto,
            dry_run_plan: String::new(),
            task: None,
        }
    }
}

impl Clone for LoraMergeState {
    fn clone(&self) -> Self {
        Self {
            inputs: self.inputs.clone(),
            output_path: self.output_path.clone(),
            rank: self.rank,
            alpha: self.alpha.clone(),
            name: self.name.clone(),
            content_rating: self.content_rating,
            dry_run_plan: self.dry_run_plan.clone(),
            task: None,
        }
    }
}

impl std::fmt::Debug for LoraMergeState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoraMergeState")
            .field("inputs", &self.inputs)
            .field("output_path", &self.output_path)
            .field("rank", &self.rank)
            .field("alpha", &self.alpha)
            .field("name", &self.name)
            .field("content_rating", &self.content_rating)
            .finish_non_exhaustive()
    }
}

const fn default_merge_rank() -> u32 {
    16
}

pub struct ImagesViewState {
    pub forge_tab: ModelForgeTab,
    pub merge: LoraMergeState,
    pub job: CanvasJobSpec,
    pub seed_input: String,
    pub last_canvas_plan: Option<CanvasJobSpec>,
    pub gallery: Vec<PathBuf>,
    pub gallery_input: String,
    pub training: LoraTrainingConfig,
    pub model_age_input: String,
    model_age_input_value: Option<u8>,
    pub dataset: Option<DatasetManifest>,
    pub captions: Option<CaptionQueue>,
    pub likeness: QualityGateConfig,
    pub lora_record_path: String,
    pub lora_file_path: String,
    pub trusted_public_key: String,
    pub lora_record: Option<LoraRecord>,
    pub signature_status: Option<String>,
    pub incoming_caption: Option<(String, PathBuf)>,
    pub validation_attempted: bool,
    pub notice: Option<String>,
    pub dataset_scanning: bool,
    pub lora_name: String,
    pub lora_description: String,
    pub forge_output_picker_open: bool,
    pub forge_dataset_picker_open: bool,
    pub forge_quality: QualityPreset,
    pub canvas_quality: QualityPreset,
    pub lora_library: Vec<LoraLibraryEntry>,
    pub prompt_improved: bool,
    pub enhance_with_llm: bool,
    pub enhance_target_lang: String,
    lora_library_loaded: bool,
    hardware_capacity: Option<HardwareCapacity>,
    dataset_scan_root: PathBuf,
    dataset_scan_task: Option<BackgroundTask<Result<DatasetManifest, String>>>,
}

impl Default for ImagesViewState {
    fn default() -> Self {
        let job = CanvasJobSpec::default();
        let seed_input = job.seed_display();
        let training = LoraTrainingConfig {
            output_directory: standard_lora_dir(),
            ..LoraTrainingConfig::default()
        };
        let model_age_input = training
            .model_age
            .map(|age| age.to_string())
            .unwrap_or_default();
        let model_age_input_value = training.model_age;
        Self {
            forge_tab: ModelForgeTab::Image,
            merge: LoraMergeState::default(),
            job,
            seed_input,
            last_canvas_plan: None,
            gallery: Vec::new(),
            gallery_input: String::new(),
            training,
            model_age_input,
            model_age_input_value,
            dataset: None,
            captions: None,
            likeness: QualityGateConfig::default(),
            lora_record_path: String::new(),
            lora_file_path: String::new(),
            trusted_public_key: String::new(),
            lora_record: None,
            signature_status: None,
            incoming_caption: None,
            validation_attempted: false,
            notice: None,
            dataset_scanning: false,
            lora_name: String::new(),
            lora_description: String::new(),
            forge_output_picker_open: false,
            forge_dataset_picker_open: false,
            forge_quality: QualityPreset::default(),
            canvas_quality: QualityPreset::default(),
            lora_library: Vec::new(),
            prompt_improved: false,
            enhance_with_llm: false,
            enhance_target_lang: "en".to_owned(),
            lora_library_loaded: false,
            hardware_capacity: None,
            dataset_scan_root: PathBuf::new(),
            dataset_scan_task: None,
        }
    }
}

impl ImagesViewState {
    pub fn ensure_forge_storage(&mut self, paths: &MeaisPaths) {
        if self.training.output_directory.as_os_str().is_empty() {
            self.training.output_directory = standard_lora_dir_for(paths);
        }
    }

    pub fn is_custom_lora_output(&self, paths: &MeaisPaths) -> bool {
        self.training.output_directory != standard_lora_dir_for(paths)
    }

    pub fn reset_lora_output_to_default(&mut self, paths: &MeaisPaths) {
        self.training.output_directory = standard_lora_dir_for(paths);
        self.training.output_path = PathBuf::new();
    }

    pub fn set_lora_output_dir(&mut self, dir: PathBuf) {
        if !dir.as_os_str().is_empty() {
            self.training.output_directory = dir;
            self.training.output_path = PathBuf::new();
        }
    }

    pub fn sync_forge_identity(&mut self) {
        self.training.lora_name = if self.lora_name.trim().is_empty() {
            "LoRA".to_owned()
        } else {
            self.lora_name.trim().to_owned()
        };
        self.training.lora_description = self.lora_description.trim().to_owned();
    }

    pub fn hardware_capacity(&mut self) -> HardwareCapacity {
        if let Some(capacity) = self.hardware_capacity {
            return capacity;
        }
        let capacity = HardwareProfile::probe()
            .ok()
            .map(|profile| HardwareCapacity::from_profile(&profile))
            .filter(|capacity| capacity.total_ram_gib > 0.0)
            .unwrap_or(HardwareCapacity {
                total_vram_gib: 16.0,
                free_vram_gib: 16.0,
                total_ram_gib: 32.0,
            });
        self.hardware_capacity = Some(capacity);
        capacity
    }

    pub fn apply_forge_quality(&mut self, preset: QualityPreset) {
        self.forge_quality = preset;
        let capacity = self.hardware_capacity();
        let dataset_size = self.dataset.as_ref().map(|dataset| dataset.entries.len());
        preset.apply_lora(&mut self.training, capacity, dataset_size);
    }

    pub fn apply_canvas_quality(&mut self, preset: QualityPreset) {
        self.canvas_quality = preset;
        let capacity = self.hardware_capacity();
        preset.apply_canvas(&mut self.job, capacity);
    }

    pub fn improve_canvas_prompt(&mut self, russian: bool) -> bool {
        if self.job.prompt.trim().is_empty() {
            self.notice = Some("Write a few words describing the image first".into());
            self.prompt_improved = false;
            return false;
        }
        let enhanced = enhance_prompt(&self.job.prompt, russian);
        if enhanced == self.job.prompt.trim() {
            self.notice = Some("Prompt is already detailed — ready to generate".into());
            self.prompt_improved = true;
            return false;
        }
        self.job.prompt = enhanced;
        self.prompt_improved = true;
        self.notice = Some("Prompt improved".into());
        true
    }

    pub fn ensure_lora_library_loaded(&mut self) {
        if !self.lora_library_loaded {
            self.reload_lora_library();
        }
    }

    pub fn reload_lora_library(&mut self) {
        self.lora_library_loaded = true;
        let mut extra_dirs = Vec::new();
        if !self.training.output_directory.as_os_str().is_empty() {
            extra_dirs.push(self.training.output_directory.clone());
        }
        self.lora_library = match MeaisPaths::resolve() {
            Ok(paths) => discover_lora_library(paths.models(), &extra_dirs),
            Err(_) => discover_lora_library("", &extra_dirs),
        };
    }

    pub fn canvas_lora_choices(&self) -> Vec<(String, String)> {
        let mut choices: Vec<(String, String)> = Vec::new();
        for entry in &self.lora_library {
            let rating = entry
                .path
                .as_ref()
                .map(meais_images::forge::lora_content_rating)
                .unwrap_or_default();
            if meais_images::forge::lora_visible(rating, self.job.nsfw_enabled)
                && !choices.iter().any(|(id, _)| id == &entry.model_id)
            {
                choices.push((
                    entry.model_id.clone(),
                    format!("{} [{}]", entry.name, rating.as_str().to_uppercase()),
                ));
            }
        }
        for lora in &self.job.loras {
            let rating = self
                .lora_library
                .iter()
                .find(|entry| entry.model_id == lora.model_id)
                .and_then(|entry| entry.path.as_ref())
                .map(meais_images::forge::lora_content_rating)
                .unwrap_or_default();
            if meais_images::forge::lora_visible(rating, self.job.nsfw_enabled)
                && !choices.iter().any(|(id, _)| id == &lora.model_id)
            {
                choices.push((
                    lora.model_id.clone(),
                    format!("{} [{}]", lora.model_id, rating.as_str().to_uppercase()),
                ));
            }
        }
        choices
    }

    pub fn selected_canvas_lora(&self) -> Option<String> {
        self.job.loras.first().map(|lora| lora.model_id.clone())
    }

    pub fn select_canvas_lora(&mut self, model_id: Option<&str>) {
        let strength = self
            .job
            .loras
            .first()
            .map(|lora| lora.strength)
            .unwrap_or(1.0)
            .clamp(0.0, 2.0);
        self.job.loras.clear();
        if let Some(model_id) = model_id.filter(|value| !value.trim().is_empty()) {
            self.job.loras.push(LoraStackEntry::new(model_id, strength));
        }
    }

    pub fn sync_model_age_input(&mut self) {
        if self.model_age_input_value != self.training.model_age {
            self.model_age_input = self
                .training
                .model_age
                .map(|age| age.to_string())
                .unwrap_or_default();
            self.model_age_input_value = self.training.model_age;
        }
    }

    pub fn update_model_age_from_input(&mut self) {
        let input = self.model_age_input.trim();
        self.training.model_age = if input.is_empty() {
            None
        } else {
            input.parse::<u8>().ok()
        };
        self.model_age_input_value = self.training.model_age;
    }

    pub fn set_nsfw_enabled(&mut self, enabled: bool) {
        self.job.nsfw_enabled = enabled;
        self.training.nsfw_enabled = enabled;
        if !enabled {
            let selected_is_nsfw = self.selected_canvas_lora().is_some_and(|id| {
                self.lora_library
                    .iter()
                    .find(|entry| entry.model_id == id)
                    .and_then(|entry| entry.path.as_ref())
                    .is_some_and(|path| {
                        meais_images::forge::lora_content_rating(path)
                            == meais_images::forge::ContentRating::Nsfw
                    })
            });
            if selected_is_nsfw {
                self.select_canvas_lora(None);
            }
            self.job.lora_path = None;
            self.job.lora_scale = None;
            self.job.base_lora_path = None;
            self.job.base_lora_scale = None;
            self.training.base_lora_path = None;
            self.training.base_lora_scale = None;
            self.training.adult_context = AdultContext::General;
            if self.training.mode == LoraTrainingMode::MakeUncensored {
                self.training.set_mode(LoraTrainingMode::New);
            }
            self.training.content_rating = meais_images::forge::ContentRating::Sfw;
        } else {
            self.training.content_rating = if self.training.base_lora_path.is_some()
                || self.training.adult_context.is_sexual()
                || self.training.mode == LoraTrainingMode::MakeUncensored
            {
                meais_images::forge::ContentRating::Nsfw
            } else {
                meais_images::forge::ContentRating::Sfw
            };
        }
    }

    pub fn prepare_canvas_job(&mut self) -> Option<CanvasJobSpec> {
        match self.seed_input.trim().parse::<u64>() {
            Ok(seed) => self.job.seed = seed,
            Err(error) => {
                self.notice = Some(format!("Invalid seed: {error}"));
                return None;
            }
        }
        match self.job.validate() {
            Ok(()) if !self.job.nsfw_enabled && self.job.base_lora_path.is_some() => {
                self.notice = Some("Enable NSFW mode to use a base LoRA underlay".into());
                None
            }
            Ok(()) => Some(self.job.clone()),
            Err(error) => {
                self.notice = Some(error.to_string());
                None
            }
        }
    }

    pub fn plan_canvas(&mut self) {
        if let Some(job) = self.prepare_canvas_job() {
            self.notice = Some(format!(
                "Canvas plan preview only (job {} valid, no image generated)",
                job.id
            ));
            self.last_canvas_plan = Some(job);
        }
    }

    pub fn set_aspect_ratio(&mut self, width: u32, height: u32) {
        self.job.width = width;
        self.job.height = height;
    }

    pub fn use_canvas_source(&mut self, path: PathBuf) {
        self.job.source_image = Some(path.clone());
        self.notice = Some(format!("Canvas source set to {}", path.display()));
    }

    pub fn set_forge_dataset_root(&mut self, root: PathBuf) {
        if self.training.dataset_root != root {
            self.dataset = None;
            self.captions = None;
            self.dataset_scan_task = None;
            self.dataset_scanning = false;
        }
        self.training.dataset_root = root;
    }

    pub fn add_gallery_output(&mut self) {
        let path = gallery_path_from_input(&self.gallery_input);
        if path.is_file() {
            self.gallery.push(path.clone());
            self.notice = Some(format!("Added {}", path.display()));
            self.gallery_input.clear();
        } else {
            self.notice = Some("Choose an existing image output".into());
        }
    }

    pub fn scan_forge_dataset(&mut self) {
        let root = self.training.dataset_root.clone();
        let mode = self.training.dataset_mode;
        self.dataset_scan_root = root.clone();
        self.dataset_scanning = true;
        self.dataset_scan_task = Some(BackgroundTask::spawn(move || {
            scan_dataset(&root, mode).map_err(|error| error.to_string())
        }));
    }

    pub fn scan_forge_dataset_blocking(&mut self) {
        self.dataset_scan_task = None;
        self.dataset_scanning = false;
        let result = scan_dataset(&self.training.dataset_root, self.training.dataset_mode)
            .map_err(|error| error.to_string());
        self.apply_dataset_scan(result);
    }

    pub fn poll_dataset_scan(&mut self) {
        let outcome = self.dataset_scan_task.as_ref().map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready(result)) => {
                let current = self.training.dataset_root == self.dataset_scan_root;
                self.dataset_scan_task = None;
                self.dataset_scanning = false;
                if current {
                    self.apply_dataset_scan(result);
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.dataset_scan_task = None;
                self.dataset_scanning = false;
                self.notice = Some("The dataset scan worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }
    }

    fn apply_dataset_scan(&mut self, result: Result<DatasetManifest, String>) {
        match result {
            Ok(dataset) => {
                self.captions = Some(CaptionQueue::from_dataset(&dataset));
                self.notice = Some(format!("Scanned {} dataset images", dataset.entries.len()));
                self.dataset = Some(dataset);
                if self.forge_quality == QualityPreset::Optimal {
                    self.apply_forge_quality(QualityPreset::Optimal);
                }
            }
            Err(error) => {
                self.dataset = None;
                self.captions = None;
                self.notice = Some(error);
            }
        }
    }

    pub fn has_forge_dataset(&self) -> bool {
        self.dataset.as_ref().is_some_and(|dataset| {
            dataset.root == self.training.dataset_root && !dataset.entries.is_empty()
        })
    }

    pub fn inspect_training_source(&mut self) {
        match self.training.inspect_source_lora() {
            Ok(source) => {
                self.training.rank = source.rank;
                match BaseModelKind::custom(source.base_model_id.clone()) {
                    Ok(base_model) => self.training.base_model = base_model,
                    Err(error) => {
                        self.notice = Some(error.to_string());
                        return;
                    }
                }
                self.notice = Some(format!(
                    "Source LoRA: {} tensors · rank {} · base {}",
                    source.tensor_count, source.rank, source.base_model_id
                ));
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn training_validation_error(&self) -> Option<String> {
        if self.training.mode == LoraTrainingMode::MakeUncensored && !self.has_forge_dataset() {
            return Some("Make uncensored requires a scanned dataset containing images".into());
        }
        self.training
            .validate()
            .and_then(|()| self.likeness.validate())
            .err()
            .map(|error| error.to_string())
    }

    pub fn validate_training(&mut self) {
        self.set_nsfw_enabled(self.training.nsfw_enabled);
        self.validation_attempted = true;
        self.notice = Some(match self.training_validation_error() {
            Some(error) => error,
            None => "LoRA v2 training configuration is valid".into(),
        });
    }

    pub fn prepare_training_job(&mut self) -> Option<TrainingJob> {
        self.set_nsfw_enabled(self.training.nsfw_enabled);
        self.sync_forge_identity();
        if !self.training.nsfw_enabled && self.training.adult_context != AdultContext::General {
            self.validation_attempted = true;
            return None;
        }
        if self.training.output_directory.as_os_str().is_empty() {
            self.training.output_directory = standard_lora_dir();
        }
        self.validation_attempted = true;
        match self.training_validation_error() {
            Some(error) => {
                self.notice = Some(error);
                None
            }
            None => {
                let _ = LoraManifest::write_for_config(&self.training);
                Some(TrainingJob::new(self.training.clone()))
            }
        }
    }

    pub fn load_lora_record(&mut self) {
        match LoraRecord::read_from(self.lora_record_path.trim()) {
            Ok(record) => {
                self.signature_status = Some(if record.schema == "meais-lora-verify/2" {
                    "LoRA v2 record is structurally valid; supply a trusted key to authenticate it"
                        .into()
                } else {
                    "Legacy LoRA record loaded".into()
                });
                self.lora_record = Some(record);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn verify_lora_signature(&mut self) {
        let Some(record) = &self.lora_record else {
            return;
        };
        let result = (|| {
            let bytes =
                hex::decode(self.trusted_public_key.trim()).map_err(|error| error.to_string())?;
            let bytes: [u8; 32] = bytes
                .try_into()
                .map_err(|_| "Ed25519 public key must contain 32 bytes".to_owned())?;
            let key = ed25519_dalek::VerifyingKey::from_bytes(&bytes)
                .map_err(|error| error.to_string())?;
            record.verify(&key).map_err(|error| error.to_string())
        })();
        self.signature_status = Some(match result {
            Ok(()) => "Ed25519 signature verified with the trusted key".into(),
            Err(error) => format!("Signature verification failed: {error}"),
        });
    }

    pub fn verify_lora_hash(&mut self) {
        let Some(record) = &self.lora_record else {
            return;
        };
        match meais_images::forge::lora_record::verify_lora_file_hash(
            record,
            self.lora_file_path.trim(),
        ) {
            Ok(true) => {
                self.signature_status = Some("LoRA file hash matches the signed record".into())
            }
            Ok(false) => self.signature_status = Some("LoRA file hash mismatch".into()),
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn policy_summary(&self) -> String {
        match self.training.adult_context {
            AdultContext::General if self.training.mode != LoraTrainingMode::MakeUncensored => {
                "General policy gate: ready".into()
            }
            _ => {
                let estimator = WorkerAgeEstimator::default();
                format!(
                    "Restricted policy gate: {} is required and fails closed when unavailable",
                    estimator.descriptor().name
                )
            }
        }
    }
}

type VoicePrepareTaskResult = Result<(VoicePrepareResult, Vec<TrainingClip>), String>;

#[derive(Default)]
pub struct VoiceTrainingState {
    pub config: VoiceTrainingConfig,
    pub clips: Vec<TrainingClip>,
    pub plan: Option<VoiceTrainingPlan>,
    pub manifest_path: Option<PathBuf>,
    pub error: Option<String>,
    pub notice: Option<String>,
    pub scanning: bool,
    pub preparing: bool,
    scan_task: Option<BackgroundTask<Result<Vec<TrainingClip>, String>>>,
    prepare_task: Option<BackgroundTask<VoicePrepareTaskResult>>,
    prepare_language: crate::i18n::Language,
}

impl VoiceTrainingState {
    pub fn prepare_dataset(&mut self, paths: &MeaisPaths, language: crate::i18n::Language) {
        self.error = None;
        self.notice = None;
        let input = self.config.dataset_dir.clone();
        if input.as_os_str().is_empty() {
            self.error = Some(
                if language == crate::i18n::Language::Russian {
                    "Выберите папку с записями или аудиофайл для подготовки датасета."
                } else {
                    "Choose a recording folder or an audio file to prepare the dataset."
                }
                .into(),
            );
            return;
        }
        let output_dir = if input.is_dir() {
            input.clone()
        } else {
            let slug = voice_id(&self.config.voice_name);
            let folder = if slug.is_empty() {
                input
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .filter(|stem| !stem.trim().is_empty())
                    .unwrap_or_else(|| "dataset".into())
            } else {
                slug
            };
            paths.state().join("voice-datasets").join(folder)
        };
        let request = VoicePrepareRequest {
            input_path: input,
            output_dir,
            language: if language == crate::i18n::Language::Russian {
                "ru".into()
            } else {
                "en".into()
            },
            ..VoicePrepareRequest::default()
        };
        self.preparing = true;
        self.prepare_language = language;
        self.prepare_task = Some(BackgroundTask::spawn(move || {
            let prepared = prepare_voice_dataset(&request).map_err(|error| error.to_string())?;
            let clips = scan_voice_dataset(&prepared.output_dir).unwrap_or_default();
            Ok((prepared, clips))
        }));
    }

    pub fn poll_prepare(&mut self) {
        let outcome = self.prepare_task.as_ref().map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready(result)) => {
                self.prepare_task = None;
                self.preparing = false;
                match result {
                    Ok((prepared, clips)) => {
                        self.config.dataset_dir = prepared.output_dir.clone();
                        self.plan = None;
                        if !clips.is_empty() {
                            self.clips = clips;
                        }
                        let minutes = prepared.total_seconds / 60.0;
                        self.notice = Some(
                            if self.prepare_language == crate::i18n::Language::Russian {
                                format!(
                                "Датасет готов: {} фрагментов ({:.1} мин), расшифровано: {}, уже готово: {}",
                                prepared.clips_count, minutes, prepared.transcribed_count, prepared.skipped_count
                            )
                            } else {
                                format!(
                                "Dataset ready: {} clips ({:.1} min), {} transcribed, {} already done",
                                prepared.clips_count, minutes, prepared.transcribed_count, prepared.skipped_count
                            )
                            },
                        );
                    }
                    Err(error) => {
                        self.error =
                            Some(if self.prepare_language == crate::i18n::Language::Russian {
                                format!("Не удалось подготовить датасет: {error}")
                            } else {
                                format!("Dataset preparation failed: {error}")
                            });
                    }
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.prepare_task = None;
                self.preparing = false;
                self.error = Some(if self.prepare_language == crate::i18n::Language::Russian {
                    "Процесс подготовки датасета прервался.".into()
                } else {
                    "The dataset preparation process disconnected.".into()
                });
            }
            Some(TaskPoll::Pending) | None => {}
        }
    }

    pub fn scan(&mut self) {
        self.error = None;
        self.notice = None;
        let dir = self.config.dataset_dir.clone();
        self.scanning = true;
        self.scan_task = Some(BackgroundTask::spawn(move || {
            scan_voice_dataset(&dir).map_err(|error| error.to_string())
        }));
    }

    pub fn poll_scan(&mut self) {
        let outcome = self.scan_task.as_ref().map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready(result)) => {
                self.scan_task = None;
                self.scanning = false;
                match result {
                    Ok(clips) => {
                        self.notice = Some(format!("Scanned {} voice clips", clips.len()));
                        self.clips = clips;
                    }
                    Err(error) => self.error = Some(error),
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.scan_task = None;
                self.scanning = false;
                self.error = Some("The voice dataset scan worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }
    }

    pub fn dry_run(&mut self) {
        self.error = None;
        self.notice = None;
        match dry_run_voice(&self.config) {
            Ok(plan) => {
                self.clips = plan.clips.clone();
                self.notice = Some(format!(
                    "Dry run ready: {} optimizer steps · {:.1} GiB VRAM estimated",
                    plan.optimizer_steps, plan.vram_estimate_gb
                ));
                self.plan = Some(plan);
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    pub fn save_manifest(&mut self, paths: &MeaisPaths) {
        self.error = None;
        self.notice = None;
        let id = voice_id(&self.config.voice_name);
        if id.is_empty() {
            self.error = Some("Voice name must contain a letter or number".into());
            return;
        }
        let output = paths
            .state()
            .join("voice-training")
            .join(format!("{id}-dry-run.json"));
        match write_dry_run_manifest(&self.config, &output) {
            Ok(plan) => {
                self.clips = plan.clips.clone();
                self.plan = Some(plan);
                self.manifest_path = Some(output.clone());
                self.notice = Some(format!("Saved dry-run manifest to {}", output.display()));
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    pub fn register_voice(&mut self, paths: &MeaisPaths) -> Option<VoiceProfile> {
        self.error = None;
        self.notice = None;
        let id = voice_id(&self.config.voice_name);
        if id.is_empty() {
            self.error = Some("Voice name must contain a letter or number".into());
            return None;
        }
        let result = (|| {
            let mut registry = VoiceRegistry::load(paths).map_err(|error| error.to_string())?;
            let mut profile = VoiceProfile::new(self.config.voice_name.trim(), "und");
            profile.description = "Voice trained in LoRA Studio".into();
            profile.engine_voice = Some(id);
            registry
                .create(profile.clone())
                .map_err(|error| error.to_string())?;
            registry.save().map_err(|error| error.to_string())?;
            Ok(profile)
        })();
        match result {
            Ok(profile) => {
                self.notice = Some(format!("Registered {} for Books narration", profile.name));
                Some(profile)
            }
            Err(error) => {
                self.error = Some(error);
                None
            }
        }
    }
}

pub fn default_base_model_id() -> &'static str {
    DEFAULT_BASE_MODEL_ID
}

fn strip_wrapping_quotes(value: &str) -> &str {
    let trimmed = value.trim();
    for quote in ['"', '\''] {
        if trimmed.len() >= 2 && trimmed.starts_with(quote) && trimmed.ends_with(quote) {
            return trimmed[1..trimmed.len() - 1].trim();
        }
    }
    trimmed
}

fn gallery_path_from_input(input: &str) -> PathBuf {
    let mut value = strip_wrapping_quotes(input);
    if value
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("file://"))
    {
        value = &value[7..];
        #[cfg(windows)]
        {
            let bytes = value.as_bytes();
            if bytes.len() >= 3
                && bytes[0] == b'/'
                && bytes[1].is_ascii_alphabetic()
                && bytes[2] == b':'
            {
                value = &value[1..];
            }
        }
    }
    PathBuf::from(strip_wrapping_quotes(value))
}

#[cfg(test)]
mod tests {
    use super::{gallery_path_from_input, ImagesViewState};
    use std::path::{Path, PathBuf};

    #[test]
    fn gallery_path_input_strips_quotes_and_file_urls() {
        assert_eq!(
            gallery_path_from_input(r#"  "file:///tmp/out.png" "#),
            PathBuf::from("/tmp/out.png")
        );
        assert_eq!(
            gallery_path_from_input("'/tmp/quoted image.png'"),
            PathBuf::from("/tmp/quoted image.png")
        );
        assert_eq!(
            gallery_path_from_input("FILE:///tmp/upper.png"),
            PathBuf::from("/tmp/upper.png")
        );
        assert_eq!(
            gallery_path_from_input("plain.png"),
            PathBuf::from("plain.png")
        );
        assert_eq!(
            gallery_path_from_input("日本語のファイル.png"),
            PathBuf::from("日本語のファイル.png")
        );
    }

    #[test]
    fn lora_choices_filter_and_badge_ratings_with_the_shared_gate() {
        let directory = tempfile::tempdir().expect("temporary LoRA library");
        let sfw = directory.path().join("sfw.safetensors");
        let nsfw = directory.path().join("nsfw.safetensors");
        std::fs::write(&sfw, b"placeholder").expect("SFW LoRA fixture");
        std::fs::write(&nsfw, b"placeholder").expect("NSFW LoRA fixture");
        std::fs::write(
            directory.path().join("nsfw.meais-model.json"),
            r#"{"content_rating":"nsfw"}"#,
        )
        .expect("NSFW descriptor");
        let entry = |model_id: &str, path: PathBuf| meais_images::forge::LoraLibraryEntry {
            model_id: model_id.into(),
            name: model_id.into(),
            description: None,
            path: Some(path),
            model_store: false,
        };
        let mut state = ImagesViewState {
            lora_library: vec![entry("sfw", sfw), entry("nsfw", nsfw)],
            ..Default::default()
        };
        assert_eq!(
            state.canvas_lora_choices(),
            vec![("sfw".into(), "sfw [SFW]".into())]
        );
        state.set_nsfw_enabled(true);
        assert!(state
            .canvas_lora_choices()
            .contains(&("nsfw".into(), "nsfw [NSFW]".into())));
    }

    #[test]
    fn disabling_nsfw_clears_underlays_and_restricted_training_payload_fields() {
        let mut state = ImagesViewState::default();
        state.set_nsfw_enabled(true);
        state.job.base_lora_path = Some(PathBuf::from("base.safetensors"));
        state.job.base_lora_scale = Some(1.0);
        state.training.base_lora_path = Some(PathBuf::from("base.safetensors"));
        state.training.base_lora_scale = Some(1.0);
        state.training.adult_context = meais_images::policy::AdultContext::Sexual;
        state.training.content_rating = meais_images::forge::ContentRating::Nsfw;
        state.set_nsfw_enabled(false);
        assert!(!state.job.nsfw_enabled);
        assert!(!state.training.nsfw_enabled);
        assert_eq!(state.job.base_lora_path, None);
        assert_eq!(state.job.base_lora_scale, None);
        assert_eq!(state.training.base_lora_path, None);
        assert_eq!(state.training.base_lora_scale, None);
        assert_eq!(
            state.training.adult_context,
            meais_images::policy::AdultContext::General
        );
        assert_eq!(
            state.training.content_rating,
            meais_images::forge::ContentRating::Sfw
        );
    }

    #[test]
    fn add_gallery_output_registers_cleaned_existing_file() {
        let directory = tempfile::tempdir().expect("temp dir");
        let image = directory.path().join("gallery image.png");
        std::fs::write(&image, b"png-bytes").unwrap();

        let mut state = ImagesViewState {
            gallery_input: format!("\"file://{}\"", image.display()),
            ..Default::default()
        };
        state.add_gallery_output();

        assert_eq!(state.gallery, vec![image]);
        assert!(state.gallery_input.is_empty());
        let missing = Path::new("/definitely/missing.png");
        state.gallery_input = format!("\"{}\"", missing.display());
        state.add_gallery_output();
        assert_eq!(state.gallery.len(), 1);
    }
}
