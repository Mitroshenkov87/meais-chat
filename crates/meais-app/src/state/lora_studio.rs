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
use meais_core::worker::WorkerProgress;
use meais_core::MeaisPaths;
use meais_images::canvas::CanvasJobSpec;
use meais_images::canvas::LoraStackEntry;
use meais_images::canvas::DEFAULT_BASE_MODEL_ID;
use meais_images::canvas::{enhance_prompt_with_sidecar, PromptEnhanceRequest};
use meais_images::forge::dataset_prepared_resolution;
use meais_images::forge::discover_lora_library;
use meais_images::forge::save_dataset_caption;
use meais_images::forge::scan_dataset;
use meais_images::forge::standard_lora_dir;
use meais_images::forge::standard_lora_dir_for;
use meais_images::forge::AutoDatasetBridge;
use meais_images::forge::BaseModelKind;
use meais_images::forge::CaptionQueue;
use meais_images::forge::DatasetManifest;
use meais_images::forge::LoraLibraryEntry;
use meais_images::forge::LoraManifest;
use meais_images::forge::LoraRecord;
use meais_images::forge::LoraTrainingConfig;
use meais_images::forge::LoraTrainingMode;
use meais_images::forge::PrepareDatasetConfig;
use meais_images::forge::PrepareDatasetResponse;
use meais_images::forge::QualityGateConfig;
use meais_images::forge::TrainingJob;
use meais_images::forge::DEFAULT_PREPARE_RESOLUTION;
use meais_images::policy::AdultContext;
use meais_images::policy::WorkerAgeEstimator;
use meais_images::CancellationToken;
use meais_images::QualityPreset;
use serde::Deserialize;
use serde::Serialize;
use std::path::{Path, PathBuf};

use super::{BackgroundTask, TaskPoll};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraStudioTab {
    #[serde(alias = "canvas")]
    #[serde(alias = "image-lora", alias = "image_lora")]
    Image,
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

pub type PromptImprovementTask = BackgroundTask<(
    Result<meais_images::canvas::PromptEnhanceResult, String>,
    String,
    bool,
)>;

pub const DEFAULT_DATASET_BLUR_THRESHOLD: f32 = 80.0;

const NSFW_BASE_LORA_PRESET_ID: &str = "z-image-turbo-nsfw-base-lora";
const NSFW_BASE_LORA_FILE: &str = "lora-nsfw1.safetensors";

fn compact_nsfw_base_lora_in_root(root: &Path) -> Option<PathBuf> {
    let folder = root.join(NSFW_BASE_LORA_PRESET_ID);
    if folder.is_dir() {
        let preferred = folder.join(NSFW_BASE_LORA_FILE);
        if preferred.is_file() {
            return Some(preferred);
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(&folder)
            .ok()?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.is_file()
                    && path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        files.sort();
        if let Some(first) = files.into_iter().next() {
            return Some(first);
        }
    }
    let direct = root.join(NSFW_BASE_LORA_FILE);
    direct.is_file().then_some(direct)
}

fn discover_compact_nsfw_base_lora(paths: Option<&MeaisPaths>) -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(paths) = paths {
        roots.push(standard_lora_dir_for(paths));
        roots.push(paths.models().to_path_buf());
    }
    roots.push(standard_lora_dir());
    if let Ok(resolved) = MeaisPaths::resolve() {
        roots.push(resolved.models().to_path_buf());
    }
    for root in roots {
        if let Some(found) = compact_nsfw_base_lora_in_root(&root) {
            return Some(found);
        }
    }
    None
}

#[derive(Debug)]
pub struct AutoDatasetState {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub trigger_token: String,
    pub resolution: u32,
    pub blur_filter_enabled: bool,
    pub blur_threshold: f32,
    pub report: Option<PrepareDatasetResponse>,
    pub caption_drafts: Vec<String>,
    pub caption_saved: Vec<bool>,
    pub caption_errors: Vec<Option<String>>,
    pub progress: Option<WorkerProgress>,
    pub error: Option<String>,
    pub notice: Option<String>,
    pub task: Option<BackgroundTask<Result<PrepareDatasetResponse, String>>>,
    pub(crate) progress_rx: Option<tokio::sync::mpsc::UnboundedReceiver<WorkerProgress>>,
}

impl Default for AutoDatasetState {
    fn default() -> Self {
        Self {
            input_dir: PathBuf::new(),
            output_dir: PathBuf::new(),
            trigger_token: String::new(),
            resolution: DEFAULT_PREPARE_RESOLUTION,
            blur_filter_enabled: true,
            blur_threshold: DEFAULT_DATASET_BLUR_THRESHOLD,
            report: None,
            caption_drafts: Vec::new(),
            caption_saved: Vec::new(),
            caption_errors: Vec::new(),
            progress: None,
            error: None,
            notice: None,
            task: None,
            progress_rx: None,
        }
    }
}

pub struct ImagesViewState {
    pub lora_studio_tab: LoraStudioTab,
    pub auto_dataset: AutoDatasetState,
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
    pub lora_studio_dataset_picker_open: bool,
    pub lora_studio_quality: QualityPreset,
    pub canvas_quality: QualityPreset,
    pub lora_library: Vec<LoraLibraryEntry>,
    pub prompt_improved: bool,
    pub prompt_task: Option<PromptImprovementTask>,
    pub enhance_with_llm: bool,
    pub enhance_target_lang: String,
    pub managed_prepared_dataset_dir: Option<PathBuf>,
    train_after_prepare: bool,
    train_after_scan: bool,
    lora_library_loaded: bool,
    hardware_capacity: Option<HardwareCapacity>,
    dataset_scan_root: PathBuf,
    dataset_scan_task: Option<BackgroundTask<Result<DatasetManifest, String>>>,
    base_lora_opt_out: bool,
    training_base_lora_auto: bool,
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
            lora_studio_tab: LoraStudioTab::Image,
            auto_dataset: AutoDatasetState::default(),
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
            lora_studio_dataset_picker_open: false,
            lora_studio_quality: QualityPreset::default(),
            canvas_quality: QualityPreset::default(),
            lora_library: Vec::new(),
            prompt_improved: false,
            prompt_task: None,
            enhance_with_llm: false,
            enhance_target_lang: "en".to_owned(),
            managed_prepared_dataset_dir: None,
            train_after_prepare: false,
            train_after_scan: false,
            lora_library_loaded: false,
            hardware_capacity: None,
            dataset_scan_root: PathBuf::new(),
            dataset_scan_task: None,
            base_lora_opt_out: false,
            training_base_lora_auto: false,
        }
    }
}

impl ImagesViewState {
    pub fn ensure_lora_studio_storage(&mut self, paths: &MeaisPaths) {
        if self.training.output_directory.as_os_str().is_empty() {
            self.training.output_directory = standard_lora_dir_for(paths);
        }
    }

    pub fn ensure_lora_studio_storage_for_mode(&mut self, paths: &MeaisPaths) {
        self.reset_lora_output_to_default(paths);
        self.ensure_lora_studio_storage(paths);
        let _ = std::fs::create_dir_all(standard_lora_dir_for(paths));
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

    pub fn sync_lora_studio_identity(&mut self) {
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

    pub fn apply_lora_studio_quality(&mut self, preset: QualityPreset) {
        self.lora_studio_quality = preset;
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
        let enhanced = meais_images::canvas::enhance_prompt(&self.job.prompt, russian);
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
        self.set_nsfw_enabled_for(enabled, None);
    }

    fn set_nsfw_enabled_for(&mut self, enabled: bool, paths: Option<&MeaisPaths>) {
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
            self.training.use_base_lora = None;
            self.base_lora_opt_out = false;
            self.training_base_lora_auto = false;
            self.training.adult_context = AdultContext::General;
            if self.training.mode == LoraTrainingMode::MakeUncensored {
                self.training.set_mode(LoraTrainingMode::New);
            }
            self.training.content_rating = meais_images::forge::ContentRating::Sfw;
        } else {
            self.training.content_rating = meais_images::forge::ContentRating::Nsfw;
            self.sync_training_base_lora_underlay_for(paths);
        }
    }

    pub fn sync_training_base_lora_underlay(&mut self) {
        self.sync_training_base_lora_underlay_for(None);
    }

    fn sync_training_base_lora_underlay_for(&mut self, paths: Option<&MeaisPaths>) {
        if !self.training.nsfw_enabled {
            return;
        }
        if self.training.mode != LoraTrainingMode::New {
            if self.training_base_lora_auto {
                self.training.base_lora_path = None;
                self.training.base_lora_scale = None;
                self.training_base_lora_auto = false;
            }
            return;
        }
        if self.base_lora_opt_out || self.training.base_lora_path.is_some() {
            return;
        }
        if let Some(preset) = discover_compact_nsfw_base_lora(paths) {
            self.training.base_lora_scale = Some(1.0);
            self.training.base_lora_path = Some(preset);
            self.training_base_lora_auto = true;
        }
    }

    pub fn set_training_base_lora_selected(&mut self, selected: bool) {
        self.set_training_base_lora_selected_in(selected, None);
    }

    fn set_training_base_lora_selected_in(&mut self, selected: bool, paths: Option<&MeaisPaths>) {
        if selected {
            self.base_lora_opt_out = false;
            self.training_base_lora_auto = false;
            self.training.use_base_lora = None;
            if self.training.nsfw_enabled && self.training.base_lora_path.is_none() {
                if let Some(preset) = discover_compact_nsfw_base_lora(paths) {
                    self.training.base_lora_path = Some(preset);
                    self.training.base_lora_scale = Some(1.0);
                }
            }
        } else {
            self.base_lora_opt_out = true;
            self.training_base_lora_auto = false;
            self.training.base_lora_path = None;
            self.training.base_lora_scale = None;
            self.training.use_base_lora = Some(false);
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

    pub fn set_lora_studio_dataset_root(&mut self, root: PathBuf) {
        let is_managed_root = self
            .managed_prepared_dataset_dir
            .as_ref()
            .is_some_and(|managed| managed == &root);
        if !is_managed_root {
            self.cleanup_managed_prepared_dataset();
            if self.auto_dataset.input_dir != root {
                self.auto_dataset.input_dir = root.clone();
            }
        }
        if self.training.dataset_root != root {
            self.dataset = None;
            self.captions = None;
            self.dataset_scan_task = None;
            self.dataset_scanning = false;
            self.training.resolution = dataset_prepared_resolution(&root);
        }
        self.training.dataset_root = root;
    }

    pub fn set_photos_for_training_dir(&mut self, dir: PathBuf) {
        self.set_lora_studio_dataset_root(dir);
    }

    pub fn photos_input_dir(&self) -> PathBuf {
        if !self.auto_dataset.input_dir.as_os_str().is_empty() {
            self.auto_dataset.input_dir.clone()
        } else {
            self.training.dataset_root.clone()
        }
    }

    pub fn derive_trigger_token(name: &str) -> String {
        let mut slug = String::new();
        let mut pending_sep = false;
        for ch in name.trim().to_lowercase().chars() {
            if ch.is_ascii_alphanumeric() {
                if pending_sep && !slug.is_empty() {
                    slug.push('_');
                }
                pending_sep = false;
                slug.push(ch);
                if slug.len() >= 48 {
                    break;
                }
            } else {
                pending_sep = true;
            }
        }
        let trimmed = slug.trim_matches('_');
        if trimmed.is_empty() {
            "sks_subject".to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    pub fn dataset_has_captions(dir: &Path) -> bool {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return false;
        };
        let mut has_image = false;
        let mut has_caption = false;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let extension = path
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            match extension.as_str() {
                "webp" | "jpg" | "jpeg" | "png" | "gif" | "bmp" | "tif" | "tiff" | "avif" => {
                    has_image = true;
                }
                "txt" => has_caption = true,
                _ => {}
            }
            if has_image && has_caption {
                return true;
            }
        }
        false
    }

    pub fn is_managed_prepared_dataset_path(dir: &Path) -> bool {
        const PREFIX: &str = "meais-prepared-dataset-";
        dir.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(PREFIX) && name.len() > PREFIX.len())
    }

    pub fn create_managed_prepared_dataset_dir(&mut self) -> Result<PathBuf, String> {
        self.cleanup_managed_prepared_dataset();
        let dir = std::env::temp_dir().join(format!(
            "meais-prepared-dataset-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).map_err(|error| {
            format!(
                "Could not create temporary dataset folder {}: {error}",
                dir.display()
            )
        })?;
        self.managed_prepared_dataset_dir = Some(dir.clone());
        Ok(dir)
    }

    pub fn cleanup_managed_prepared_dataset(&mut self) {
        if let Some(dir) = self.managed_prepared_dataset_dir.take() {
            meais_images::forge::remove_managed_temp_dir_in_temp(&dir);
        }
    }

    pub fn cleanup_managed_prepared_dataset_after_training(&mut self) {
        if let Some(managed) = self.managed_prepared_dataset_dir.clone() {
            if self.training.dataset_root == managed {
                self.training.dataset_root = self.auto_dataset.input_dir.clone();
                self.dataset = None;
                self.captions = None;
            }
        }
        self.cleanup_managed_prepared_dataset();
    }

    pub fn start_managed_dataset_preparation(
        &mut self,
        paths: &MeaisPaths,
        runtime: &tokio::runtime::Runtime,
        expert_mode: bool,
    ) -> bool {
        if self.auto_dataset_running() {
            return false;
        }
        let input_dir = self.photos_input_dir();
        if !input_dir.is_dir() {
            self.auto_dataset.error = Some(format!(
                "Photos folder does not exist: {}",
                input_dir.display()
            ));
            return false;
        }
        self.sync_lora_studio_identity();
        let output_dir = match self.create_managed_prepared_dataset_dir() {
            Ok(dir) => dir,
            Err(error) => {
                self.auto_dataset.error = Some(error);
                return false;
            }
        };
        self.configure_managed_preparation(input_dir, output_dir, expert_mode);
        self.train_after_prepare = false;
        self.train_after_scan = false;
        self.start_auto_dataset(paths, runtime);
        if !self.auto_dataset_running() {
            self.cleanup_managed_prepared_dataset();
            return false;
        }
        true
    }

    fn configure_managed_preparation(
        &mut self,
        input_dir: PathBuf,
        output_dir: PathBuf,
        expert_mode: bool,
    ) {
        self.auto_dataset.input_dir = input_dir;
        self.auto_dataset.output_dir = output_dir.clone();
        self.managed_prepared_dataset_dir = Some(output_dir);
        if expert_mode {
            if self.auto_dataset.trigger_token.trim().is_empty() {
                self.auto_dataset.trigger_token = Self::derive_trigger_token(&self.lora_name);
            }
            if !meais_images::forge::PREPARE_DATASET_RESOLUTIONS
                .contains(&self.auto_dataset.resolution)
            {
                self.auto_dataset.resolution = DEFAULT_PREPARE_RESOLUTION;
            }
            self.training.resolution = Some(self.auto_dataset.resolution);
        } else {
            self.auto_dataset.trigger_token = Self::derive_trigger_token(&self.lora_name);
            self.auto_dataset.resolution = DEFAULT_PREPARE_RESOLUTION;
            self.auto_dataset.blur_filter_enabled = true;
            self.auto_dataset.blur_threshold = DEFAULT_DATASET_BLUR_THRESHOLD;
        }
    }

    pub fn start_individual_lora_training(
        &mut self,
        paths: &MeaisPaths,
        runtime: &tokio::runtime::Runtime,
        expert_mode: bool,
    ) -> Option<TrainingJob> {
        if self.auto_dataset_running() || self.dataset_scanning {
            return None;
        }
        let input_dir = self.photos_input_dir();
        if !input_dir.is_dir() {
            self.notice = Some("Choose a folder with photos for training".into());
            return None;
        }
        self.sync_lora_studio_identity();
        if !Self::dataset_has_captions(&input_dir) {
            if self.start_managed_dataset_preparation(paths, runtime, expert_mode) {
                self.train_after_prepare = true;
                self.notice = Some("Preparing dataset automatically before training…".into());
            }
            return None;
        }
        self.set_lora_studio_dataset_root(input_dir);
        if !expert_mode {
            self.training.resolution = dataset_prepared_resolution(&self.training.dataset_root);
        }
        self.scan_lora_studio_dataset();
        self.train_after_scan = true;
        None
    }

    pub fn poll_individual_lora_training(&mut self, paths: &MeaisPaths) -> Option<TrainingJob> {
        self.poll_auto_dataset();
        self.poll_dataset_scan();
        if self.train_after_prepare {
            if self.auto_dataset_running() {
                return None;
            }
            self.train_after_prepare = false;
            if self.auto_dataset.error.is_some() || self.auto_dataset.report.is_none() {
                self.cleanup_managed_prepared_dataset();
                return None;
            }
            self.scan_lora_studio_dataset();
            self.train_after_scan = true;
            return None;
        }
        if self.train_after_scan {
            if self.dataset_scanning {
                return None;
            }
            self.train_after_scan = false;
            if !self.has_lora_studio_dataset() {
                self.notice = Some("No usable images found in the training dataset".into());
                self.cleanup_managed_prepared_dataset();
                return None;
            }
            return match self.prepare_training_job_with_models(paths) {
                Some(job) => Some(job),
                None => {
                    self.cleanup_managed_prepared_dataset();
                    None
                }
            };
        }
        None
    }

    pub fn set_auto_dataset_input_dir(&mut self, dir: PathBuf) {
        self.auto_dataset.input_dir = dir;
        if self.auto_dataset.output_dir.as_os_str().is_empty() {
            self.ensure_auto_dataset_output_dir();
        }
    }

    pub fn ensure_auto_dataset_output_dir(&mut self) {
        if self.auto_dataset.output_dir.as_os_str().is_empty()
            && !self.auto_dataset.input_dir.as_os_str().is_empty()
        {
            self.auto_dataset.output_dir =
                default_auto_dataset_output_dir(&self.auto_dataset.input_dir);
        }
    }

    pub fn build_auto_dataset_config(&self) -> Result<PrepareDatasetConfig, String> {
        let config = PrepareDatasetConfig {
            input_dir: self.auto_dataset.input_dir.clone(),
            output_dir: self.auto_dataset.output_dir.clone(),
            trigger_token: self.auto_dataset.trigger_token.trim().to_owned(),
            resolution: self.auto_dataset.resolution,
            nsfw_enabled: self.training.nsfw_enabled,
            blur_threshold: Some(if self.auto_dataset.blur_filter_enabled {
                self.auto_dataset.blur_threshold.max(0.0)
            } else {
                0.0
            }),
            dedup_threshold: None,
            min_dimension: None,
            captioner_model_path: None,
        };
        config.validate().map_err(|error| error.to_string())?;
        if !config.input_dir.is_dir() {
            return Err(format!(
                "Raw photos folder does not exist: {}",
                config.input_dir.display()
            ));
        }
        Ok(config)
    }

    pub fn start_auto_dataset(&mut self, paths: &MeaisPaths, runtime: &tokio::runtime::Runtime) {
        if self.auto_dataset_running() {
            return;
        }
        self.ensure_auto_dataset_output_dir();
        let config = match self.build_auto_dataset_config() {
            Ok(config) => config,
            Err(error) => {
                self.auto_dataset.error = Some(error);
                return;
            }
        };
        let mut spec = crate::job_runtime::python_worker_spec("images_worker.py");
        spec.env.insert(
            "MEAIS_MODELS_DIR".into(),
            paths.models().to_string_lossy().into_owned(),
        );
        let bridge = AutoDatasetBridge::new(spec);
        let (progress_tx, progress_rx) = tokio::sync::mpsc::unbounded_channel();
        self.auto_dataset.progress = None;
        self.auto_dataset.progress_rx = Some(progress_rx);
        self.auto_dataset.error = None;
        self.auto_dataset.notice = None;
        self.auto_dataset.report = None;
        self.auto_dataset.caption_drafts.clear();
        self.auto_dataset.caption_saved.clear();
        self.auto_dataset.caption_errors.clear();
        self.auto_dataset.task = Some(BackgroundTask::from_runtime(runtime, async move {
            bridge
                .prepare_dataset(&config, Some(progress_tx), CancellationToken::new())
                .await
                .map_err(|error| error.to_string())
        }));
    }

    pub fn auto_dataset_running(&self) -> bool {
        self.auto_dataset.task.is_some()
    }

    pub fn poll_auto_dataset(&mut self) {
        if let Some(progress_rx) = self.auto_dataset.progress_rx.as_mut() {
            while let Ok(update) = progress_rx.try_recv() {
                self.auto_dataset.progress = Some(update);
            }
        }
        let outcome = self.auto_dataset.task.as_ref().map(|task| task.poll());
        match outcome {
            Some(TaskPoll::Ready(result)) => {
                self.auto_dataset.task = None;
                self.auto_dataset.progress_rx = None;
                match result {
                    Ok(report) => self.apply_auto_dataset_result(report),
                    Err(error) => {
                        self.auto_dataset.error = Some(error);
                        self.cleanup_managed_prepared_dataset();
                    }
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.auto_dataset.task = None;
                self.auto_dataset.progress_rx = None;
                self.auto_dataset.error = Some("Auto-dataset worker disconnected".into());
                self.cleanup_managed_prepared_dataset();
            }
            Some(TaskPoll::Pending) | None => {}
        }
    }

    pub fn apply_auto_dataset_result(&mut self, report: PrepareDatasetResponse) {
        self.auto_dataset.output_dir = report.output_dir.clone();
        self.auto_dataset.caption_drafts = report
            .items
            .iter()
            .map(|item| item.caption.clone())
            .collect();
        self.auto_dataset.caption_saved = vec![false; report.items.len()];
        self.auto_dataset.caption_errors = vec![None; report.items.len()];
        self.auto_dataset.error = None;
        self.set_lora_studio_dataset_root(report.output_dir.clone());
        if meais_images::forge::TRAINING_RESOLUTIONS.contains(&report.resolution) {
            self.training.resolution = Some(report.resolution);
        }
        self.auto_dataset.notice = Some(format!(
            "Dataset ready: {} accepted, {} rejected; training dataset path updated",
            report.accepted_count, report.rejected_count
        ));
        self.auto_dataset.report = Some(report);
    }

    pub fn apply_auto_dataset_to_training(&mut self) {
        let dir = self
            .auto_dataset
            .report
            .as_ref()
            .map(|report| report.output_dir.clone())
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| self.auto_dataset.output_dir.clone());
        if dir.as_os_str().is_empty() {
            return;
        }
        self.set_lora_studio_dataset_root(dir.clone());
        self.auto_dataset.notice = Some(format!("Training dataset set to {}", dir.display()));
    }

    pub fn save_auto_dataset_caption(&mut self, index: usize) {
        if index >= self.auto_dataset.caption_drafts.len() {
            return;
        }
        let Some(item) = self
            .auto_dataset
            .report
            .as_ref()
            .and_then(|report| report.items.get(index))
            .cloned()
        else {
            return;
        };
        let caption_path = item.effective_caption_path();
        let draft = self.auto_dataset.caption_drafts[index].clone();
        if let Some(saved) = self.auto_dataset.caption_saved.get_mut(index) {
            *saved = false;
        }
        if let Some(error) = self.auto_dataset.caption_errors.get_mut(index) {
            *error = None;
        }
        match save_dataset_caption(&caption_path, &draft) {
            Ok(()) => {
                if let Some(slot) = self.auto_dataset.caption_saved.get_mut(index) {
                    *slot = true;
                }
                if let Some(report) = self.auto_dataset.report.as_mut() {
                    if let Some(entry) = report.items.get_mut(index) {
                        entry.caption = draft.trim().to_owned();
                        entry.caption_path = caption_path;
                    }
                }
            }
            Err(error) => {
                if let Some(slot) = self.auto_dataset.caption_errors.get_mut(index) {
                    *slot = Some(error.to_string());
                }
            }
        }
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

    /// Run local enhancement without starting a model on the UI thread. Any
    /// unavailable-model or inference failure is handled by the prompt module's
    /// offline fallback, which is explicit in the returned warning.
    pub fn start_prompt_improvement(
        &mut self,
        paths: MeaisPaths,
        nsfw_enabled: bool,
        russian: bool,
    ) {
        if self.prompt_task.is_some() || self.job.prompt.trim().is_empty() {
            return;
        }
        let original_prompt = self.job.prompt.clone();
        let request = PromptEnhanceRequest {
            prompt: original_prompt.clone(),
            target_lang: self.enhance_target_lang.clone(),
            style: None,
            suggest_negative: false,
            model_id: meais_chat_engine::DEFAULT_MODEL_ID.to_owned(),
            offline_fallback: true,
            nsfw_enabled,
        };
        self.notice = Some("Improving prompt with the local LLM…".into());
        self.prompt_task = Some(BackgroundTask::spawn(move || {
            let result = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| error.to_string())
                .and_then(|runtime| {
                    runtime
                        .block_on(enhance_prompt_with_sidecar(&request, &paths))
                        .map_err(|error| error.to_string())
                });
            (result, original_prompt, russian)
        }));
    }

    pub fn poll_prompt_improvement(&mut self) {
        let Some(result) = self.prompt_task.as_ref().map(BackgroundTask::poll) else {
            return;
        };
        match result {
            TaskPoll::Pending => {}
            TaskPoll::Ready((result, original, russian)) => {
                match result {
                    Ok(result) => {
                        self.job.prompt = result.enhanced_prompt;
                        self.prompt_improved = true;
                        self.notice = Some(if result.used_llm {
                            result
                                .warning
                                .unwrap_or_else(|| "Enhanced with the local LLM".into())
                        } else {
                            result.warning.unwrap_or_else(|| {
                                "Local LLM unavailable; used local prompt polish".into()
                            })
                        });
                    }
                    Err(error) => {
                        self.prompt_improved = true;
                        self.job.prompt = meais_images::canvas::enhance_prompt(&original, russian);
                        self.notice = Some(format!(
                            "Local LLM unavailable; used local prompt polish: {error}"
                        ));
                    }
                }
                self.prompt_task = None;
            }
            TaskPoll::Disconnected => {
                self.notice = Some(
                    "Prompt improvement was interrupted; your original prompt is unchanged".into(),
                );
                self.prompt_task = None;
            }
        }
    }

    pub fn is_prompt_improving(&self) -> bool {
        self.prompt_task.is_some()
    }

    pub fn scan_lora_studio_dataset(&mut self) {
        let root = self.training.dataset_root.clone();
        let mode = self.training.dataset_mode;
        self.dataset_scan_root = root.clone();
        self.dataset_scanning = true;
        self.dataset_scan_task = Some(BackgroundTask::spawn(move || {
            scan_dataset(&root, mode).map_err(|error| error.to_string())
        }));
    }

    pub fn scan_lora_studio_dataset_blocking(&mut self) {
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
                if self.training.resolution.is_none() {
                    self.training.resolution = dataset_prepared_resolution(&dataset.root);
                }
                self.captions = Some(CaptionQueue::from_dataset(&dataset));
                self.notice = Some(format!("Scanned {} dataset images", dataset.entries.len()));
                self.dataset = Some(dataset);
                if self.lora_studio_quality == QualityPreset::Optimal {
                    self.apply_lora_studio_quality(QualityPreset::Optimal);
                }
            }
            Err(error) => {
                self.dataset = None;
                self.captions = None;
                self.notice = Some(error);
            }
        }
    }

    pub fn has_lora_studio_dataset(&self) -> bool {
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
        let photos_dir = self.photos_input_dir();
        let has_dataset_dir = !photos_dir.as_os_str().is_empty() && photos_dir.is_dir();
        if self.training.mode == LoraTrainingMode::MakeUncensored
            && !self.has_lora_studio_dataset()
            && !has_dataset_dir
        {
            return Some("Make uncensored requires a scanned dataset containing images".into());
        }
        self.training
            .validate()
            .and_then(|()| self.likeness.validate())
            .err()
            .map(|error| error.to_string())
    }

    pub fn prepare_training_job_with_models(&mut self, paths: &MeaisPaths) -> Option<TrainingJob> {
        if meais_images::forge::apply_automatic_training_adapter(&mut self.training, paths.models())
        {
            self.notice = Some(
                "Automatically using the installed Ostris Z-Image-Turbo training adapter".into(),
            );
        }
        self.prepare_training_job_in_library(paths)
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
        self.prepare_training_job_inner(None)
    }

    pub fn prepare_training_job_in_library(&mut self, paths: &MeaisPaths) -> Option<TrainingJob> {
        self.prepare_training_job_inner(Some(paths))
    }

    fn prepare_training_job_inner(&mut self, paths: Option<&MeaisPaths>) -> Option<TrainingJob> {
        self.set_nsfw_enabled_for(self.training.nsfw_enabled, paths);
        self.training.use_base_lora = self.base_lora_opt_out.then_some(false);
        self.training.content_rating = self.training.resolved_content_rating();
        self.sync_lora_studio_identity();
        if !self.training.nsfw_enabled && self.training.adult_context != AdultContext::General {
            self.validation_attempted = true;
            return None;
        }
        if let Some(paths) = paths {
            self.reset_lora_output_to_default(paths);
        } else {
            self.training.output_path = PathBuf::new();
        }
        if self.training.output_directory.as_os_str().is_empty() {
            self.training.output_directory = paths
                .map(standard_lora_dir_for)
                .unwrap_or_else(standard_lora_dir);
        }
        self.training.cleanup_intermediates = true;
        self.validation_attempted = true;
        match self.training_validation_error() {
            Some(error) => {
                self.notice = Some(error);
                None
            }
            None => {
                let _ = std::fs::create_dir_all(&self.training.output_directory);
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

pub fn default_auto_dataset_output_dir(input_dir: &std::path::Path) -> PathBuf {
    let name = input_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| "dataset".into());
    match input_dir.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(format!("{name}-dataset")),
        _ => PathBuf::from(format!("{name}-dataset")),
    }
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
    use super::{
        default_auto_dataset_output_dir, discover_lora_library, gallery_path_from_input,
        standard_lora_dir_for, BackgroundTask, ImagesViewState, LoraTrainingMode, MeaisPaths,
    };
    use std::path::{Path, PathBuf};

    use meais_images::canvas::PromptEnhanceResult;

    #[test]
    fn prompt_improvement_falls_back_without_claiming_llm_success() {
        let mut state = ImagesViewState {
            prompt_task: Some(BackgroundTask::spawn(|| {
                (
                    Ok(PromptEnhanceResult {
                        original_prompt: "portrait".into(),
                        enhanced_prompt: "Offline polished portrait".into(),
                        negative_prompt: None,
                        target_lang: "en".into(),
                        used_llm: false,
                        warning: Some("Local LLM unavailable; used local prompt polish".into()),
                    }),
                    "portrait".into(),
                    false,
                )
            })),
            ..Default::default()
        };
        for _ in 0..200 {
            state.poll_prompt_improvement();
            if state.prompt_task.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(state.job.prompt, "Offline polished portrait");
        assert!(state
            .notice
            .as_deref()
            .is_some_and(|notice| notice.contains("local prompt polish")));
    }

    #[test]
    fn prompt_improvement_applies_local_llm_result_on_background_task() {
        let mut state = ImagesViewState {
            enhance_target_lang: "en".into(),
            ..Default::default()
        };
        state.job.prompt = "a lighthouse".into();
        state.job.negative_prompt = "existing negative".into();
        state.prompt_task = Some(BackgroundTask::spawn(|| {
            (
                Ok(PromptEnhanceResult {
                    original_prompt: "a lighthouse".into(),
                    enhanced_prompt: "A detailed lighthouse at sunset".into(),
                    negative_prompt: None,
                    target_lang: "en".into(),
                    used_llm: true,
                    warning: None,
                }),
                "a lighthouse".into(),
                false,
            )
        }));
        for _ in 0..200 {
            state.poll_prompt_improvement();
            if state.prompt_task.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(state.prompt_task.is_none());
        assert_eq!(state.job.prompt, "A detailed lighthouse at sunset");
        assert_eq!(state.job.negative_prompt, "existing negative");
        assert!(state.prompt_improved);
    }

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

    fn sample_prepared_report(
        output_dir: &std::path::Path,
    ) -> meais_images::forge::PrepareDatasetResponse {
        meais_images::forge::PrepareDatasetResponse {
            output_dir: output_dir.to_path_buf(),
            report_path: output_dir.join("report.json"),
            total_scanned: 3,
            accepted_count: 2,
            rejected_count: 1,
            rejected_breakdown: meais_images::forge::RejectedBreakdown {
                blurry: 1,
                ..Default::default()
            },
            clothing_breakdown: meais_images::forge::ClothingBreakdown {
                clothed: 2,
                ..Default::default()
            },
            resolution: 768,
            trigger_token: "sks".into(),
            nsfw_enabled: true,
            items: vec![meais_images::forge::PrepareDatasetItem {
                source_path: output_dir.join("raw.webp"),
                output_path: output_dir.join("1.webp"),
                caption_path: output_dir.join("1.txt"),
                caption: "sks initial".into(),
                status: "accepted".into(),
                reason: None,
                blur_score: Some(120.0),
                clothing_state: Some("clothed".into()),
            }],
        }
    }

    #[test]
    fn auto_dataset_defaults_and_handoff_use_unified_nsfw_flag() {
        let temp = tempfile::tempdir().expect("temp directory");
        let raw = temp.path().join("raw-photos");
        std::fs::create_dir(&raw).expect("raw folder");
        let mut state = ImagesViewState::default();
        state.set_auto_dataset_input_dir(raw.clone());
        assert_eq!(state.auto_dataset.resolution, 768);
        assert_eq!(
            state.auto_dataset.output_dir,
            default_auto_dataset_output_dir(&raw)
        );
        state.auto_dataset.trigger_token = " sks ".into();
        state.set_nsfw_enabled(true);
        let config = state.build_auto_dataset_config().expect("valid config");
        assert!(config.nsfw_enabled);
        assert_eq!(config.trigger_token, "sks");
        state.set_nsfw_enabled(false);
        assert!(
            !state
                .build_auto_dataset_config()
                .expect("config")
                .nsfw_enabled
        );
    }

    #[test]
    fn auto_dataset_result_auto_fills_training_root_and_saves_captions() {
        let temp = tempfile::tempdir().expect("temp directory");
        let prepared = temp.path().join("prepared");
        std::fs::create_dir(&prepared).expect("prepared dir");
        let mut state = ImagesViewState::default();
        state.apply_auto_dataset_result(sample_prepared_report(&prepared));
        assert_eq!(state.training.dataset_root, prepared);
        assert_eq!(state.auto_dataset.caption_drafts, vec!["sks initial"]);

        state.auto_dataset.caption_drafts[0] = "  sks edited portrait  ".into();
        state.save_auto_dataset_caption(0);
        assert!(state.auto_dataset.caption_saved[0]);
        assert!(state.auto_dataset.caption_errors[0].is_none());
        assert_eq!(
            std::fs::read_to_string(prepared.join("1.txt")).expect("saved txt"),
            "sks edited portrait\n"
        );
        assert_eq!(
            state.auto_dataset.report.as_ref().expect("report").items[0].caption,
            "sks edited portrait"
        );
        assert_eq!(state.training.resolution, Some(768));

        state.auto_dataset.caption_drafts[0] = "   ".into();
        state.save_auto_dataset_caption(0);
        assert!(!state.auto_dataset.caption_saved[0]);
        assert!(state.auto_dataset.caption_errors[0].is_some());
    }

    #[test]
    fn training_resolution_defaults_to_dataset_report_or_768() {
        let temp = tempfile::tempdir().expect("temp directory");
        let plain = temp.path().join("plain");
        std::fs::create_dir(&plain).expect("plain dir");
        let mut state = ImagesViewState::default();
        assert_eq!(state.training.resolution, None);

        state.set_lora_studio_dataset_root(plain.clone());
        assert_eq!(state.training.resolution, None);
        assert_eq!(state.training.resolved_resolution(), 768);
        assert!(serde_json::to_value(&state.training)
            .expect("serialize config")
            .get("resolution")
            .is_none());

        let prepared = temp.path().join("prepared-1024");
        std::fs::create_dir(&prepared).expect("prepared dir");
        std::fs::write(
            prepared.join("dataset_report.json"),
            r#"{"resolution": 1024}"#,
        )
        .expect("write report");
        state.set_lora_studio_dataset_root(prepared);
        assert_eq!(state.training.resolution, Some(1024));
        let worker = state.training.worker_request().expect("worker request");
        assert_eq!(worker.input["resolution"], 1024);

        state.training.resolution = Some(512);
        state.set_lora_studio_dataset_root(plain);
        assert_eq!(state.training.resolution, None);
    }

    #[test]
    fn managed_prepared_dataset_is_created_in_temp_and_cleaned_after_training() {
        let mut state = ImagesViewState::default();
        let raw = tempfile::tempdir().expect("raw photos dir");
        state.set_photos_for_training_dir(raw.path().to_path_buf());

        let managed = state
            .create_managed_prepared_dataset_dir()
            .expect("create managed dir");
        assert_eq!(
            state.managed_prepared_dataset_dir.as_deref(),
            Some(managed.as_path())
        );
        assert!(managed.is_dir());
        assert!(managed.starts_with(std::env::temp_dir()));
        assert!(ImagesViewState::is_managed_prepared_dataset_path(&managed));
        assert_eq!(
            managed
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("meais-prepared-dataset-")),
            Some(true)
        );

        state.set_lora_studio_dataset_root(managed.clone());
        assert_eq!(
            state.managed_prepared_dataset_dir.as_deref(),
            Some(managed.as_path()),
            "wiring managed dir into training must keep tracking it"
        );
        assert_eq!(state.photos_input_dir(), raw.path());
        std::fs::write(managed.join("1.txt"), "sks_subject portrait").expect("write caption");

        state.cleanup_managed_prepared_dataset_after_training();
        assert!(!managed.exists(), "managed temp folder deleted on success");
        assert!(state.managed_prepared_dataset_dir.is_none());
        assert_eq!(state.training.dataset_root, raw.path());
        assert!(raw.path().exists(), "raw photos folder untouched");
    }

    #[test]
    fn managed_cleanup_never_deletes_user_or_unprefixed_folders() {
        let user_dir = tempfile::tempdir().expect("user folder");
        std::fs::write(user_dir.path().join("photo.png"), b"png").expect("write image");

        let mut state = ImagesViewState::default();
        state.set_photos_for_training_dir(user_dir.path().to_path_buf());
        assert!(state.managed_prepared_dataset_dir.is_none());
        state.cleanup_managed_prepared_dataset();
        state.cleanup_managed_prepared_dataset_after_training();
        assert!(user_dir.path().exists());

        state.managed_prepared_dataset_dir = Some(user_dir.path().to_path_buf());
        state.cleanup_managed_prepared_dataset();
        assert!(
            user_dir.path().exists(),
            "file_name guard blocks user folder deletion"
        );
        assert!(state.managed_prepared_dataset_dir.is_none());

        let bare_prefix = std::env::temp_dir().join("meais-prepared-dataset-");
        assert!(!ImagesViewState::is_managed_prepared_dataset_path(
            &bare_prefix
        ));
        assert!(!ImagesViewState::is_managed_prepared_dataset_path(
            user_dir.path()
        ));
    }

    #[test]
    fn changing_dataset_path_clears_managed_tracking_without_touching_user_folder() {
        let user_a = tempfile::tempdir().expect("user A");
        let user_b = tempfile::tempdir().expect("user B");
        let mut state = ImagesViewState::default();
        state.set_photos_for_training_dir(user_a.path().to_path_buf());
        let managed = state
            .create_managed_prepared_dataset_dir()
            .expect("managed dir");

        state.set_photos_for_training_dir(user_b.path().to_path_buf());
        assert!(state.managed_prepared_dataset_dir.is_none());
        assert_eq!(state.training.dataset_root, user_b.path());
        assert_eq!(state.auto_dataset.input_dir, user_b.path());
        assert!(user_a.path().exists() && user_b.path().exists());
        let _ = std::fs::remove_dir_all(managed);
    }

    #[test]
    fn trigger_token_derives_lowercase_ascii_slug_with_fallback() {
        assert_eq!(
            ImagesViewState::derive_trigger_token("Anna Portrait"),
            "anna_portrait"
        );
        assert_eq!(
            ImagesViewState::derive_trigger_token("  My Cool Model 2.0! "),
            "my_cool_model_2_0"
        );
        assert_eq!(
            ImagesViewState::derive_trigger_token("AnnaPortrait"),
            "annaportrait"
        );
        assert_eq!(ImagesViewState::derive_trigger_token(""), "sks_subject");
        assert_eq!(ImagesViewState::derive_trigger_token("   "), "sks_subject");
        assert_eq!(ImagesViewState::derive_trigger_token("Анна"), "sks_subject");
        assert_eq!(ImagesViewState::derive_trigger_token("!!!"), "sks_subject");
    }

    #[test]
    fn dataset_has_captions_detects_sidecars_alongside_images() {
        let dir = tempfile::tempdir().expect("dataset dir");
        assert!(!ImagesViewState::dataset_has_captions(dir.path()));

        std::fs::write(dir.path().join("1.png"), b"png").expect("write png");
        assert!(
            !ImagesViewState::dataset_has_captions(dir.path()),
            "raw photos have no captions"
        );

        std::fs::write(dir.path().join("1.txt"), "sks_subject").expect("write caption");
        assert!(ImagesViewState::dataset_has_captions(dir.path()));

        let txt_only = tempfile::tempdir().expect("txt only dir");
        std::fs::write(txt_only.path().join("1.txt"), "caption").expect("write txt");
        assert!(!ImagesViewState::dataset_has_captions(txt_only.path()));
        assert!(!ImagesViewState::dataset_has_captions(
            &dir.path().join("missing")
        ));
    }

    #[test]
    fn normal_mode_preparation_uses_derived_trigger_and_768_while_expert_keeps_custom() {
        let raw = tempfile::tempdir().expect("raw dir");
        let mut state = ImagesViewState {
            lora_name: "My Anna LoRA".into(),
            ..Default::default()
        };
        state.auto_dataset.trigger_token = "custom_tok".into();
        state.auto_dataset.resolution = 1024;
        let managed = std::env::temp_dir().join("meais-prepared-dataset-test-cfg");

        state.configure_managed_preparation(raw.path().to_path_buf(), managed.clone(), false);
        assert_eq!(state.auto_dataset.trigger_token, "my_anna_lora");
        assert_eq!(state.auto_dataset.resolution, 768);
        assert_eq!(state.auto_dataset.output_dir, managed);
        let config = state.build_auto_dataset_config().expect("valid config");
        assert_eq!(config.trigger_token, "my_anna_lora");
        assert_eq!(config.resolution, 768);
        assert_eq!(config.input_dir, raw.path());

        state.auto_dataset.trigger_token = "custom_tok".into();
        state.auto_dataset.resolution = 1024;
        state.configure_managed_preparation(raw.path().to_path_buf(), managed.clone(), true);
        assert_eq!(state.auto_dataset.trigger_token, "custom_tok");
        assert_eq!(state.auto_dataset.resolution, 1024);
        assert_eq!(state.training.resolution, Some(1024));
        assert_eq!(
            state.managed_prepared_dataset_dir.as_deref(),
            Some(managed.as_path())
        );
    }

    #[test]
    fn normal_mode_training_output_resolves_to_standard_library_and_registers() {
        let temp = tempfile::tempdir().expect("temp dir");
        let paths = MeaisPaths::from_home(temp.path().join("home"));
        let stale_dir = temp.path().join("stale-custom-dir");
        std::fs::create_dir_all(&stale_dir).expect("stale dir");

        let mut state = ImagesViewState {
            lora_name: "Portrait Anna".into(),
            ..Default::default()
        };
        state.training.dataset_root = temp.path().join("dataset");
        state.training.output_directory = stale_dir.clone();
        state.training.output_path = stale_dir.join("custom-name.safetensors");

        state.ensure_lora_studio_storage_for_mode(&paths);
        let library_dir = standard_lora_dir_for(&paths);
        assert_eq!(state.training.output_directory, library_dir);
        assert!(state.training.output_path.as_os_str().is_empty());

        state.training.output_directory = stale_dir.clone();
        state.training.output_path = stale_dir.join("stale.safetensors");
        let job = state
            .prepare_training_job_in_library(&paths)
            .expect("valid normal mode training job");
        assert_eq!(job.config.output_directory, library_dir);
        assert!(job.config.output_path.as_os_str().is_empty());
        assert!(job.config.cleanup_intermediates);
        let expected_output = job.config.resolved_output_path();
        assert!(expected_output.starts_with(&library_dir));

        let manifest_path = meais_images::forge::manifest_path_for_lora(&expected_output);
        assert!(manifest_path.is_file(), "manifest written into library");

        std::fs::write(&expected_output, b"stub safetensors").expect("stub checkpoint");
        meais_images::forge::write_lora_rating_sidecar(
            &expected_output,
            meais_images::forge::ContentRating::Nsfw,
            "Portrait Anna",
        )
        .expect("rating sidecar");
        assert_eq!(
            meais_images::forge::lora_content_rating(&expected_output),
            meais_images::forge::ContentRating::Nsfw
        );

        let entries = discover_lora_library(paths.models(), &[]);
        assert!(entries
            .iter()
            .any(|entry| entry.name == "Portrait Anna"
                && entry.path.as_ref() == Some(&expected_output)));

        let expert_dir = temp.path().join("expert-out");
        std::fs::create_dir_all(&expert_dir).expect("expert dir");
        state.training.output_directory = expert_dir.clone();
        state.training.output_path = expert_dir.join("expert.safetensors");
        let expert_job = state
            .prepare_training_job_with_models(&paths)
            .expect("valid expert training job also uses library");
        assert_eq!(expert_job.config.output_directory, library_dir);
        assert!(expert_job.config.output_path.as_os_str().is_empty());
        assert!(!expert_dir.join("expert.safetensors").exists());
    }

    #[test]
    fn nsfw_adult_controls_are_independent_of_expert_mode_and_save_to_library() {
        let temp = tempfile::tempdir().expect("temp dir");
        let paths = MeaisPaths::from_home(temp.path().join("home"));
        let dataset = temp.path().join("dataset");
        std::fs::create_dir_all(&dataset).expect("dataset dir");
        let underlay = temp.path().join("base-nsfw.safetensors");
        std::fs::write(&underlay, b"weights").expect("underlay file");

        let mut state = ImagesViewState {
            lora_name: "Adult Style".into(),
            ..Default::default()
        };
        state.set_nsfw_enabled(true);
        state.training.dataset_root = dataset;
        state.training.mode = LoraTrainingMode::New;
        state.training.adult_context = meais_images::policy::AdultContext::Sexual;
        state.training.model_age = Some(25);
        state.training.base_lora_path = Some(underlay.clone());
        state.training.base_lora_scale = Some(0.8);
        state.training.content_rating = meais_images::forge::ContentRating::Nsfw;

        let job = state
            .prepare_training_job_in_library(&paths)
            .expect("valid NSFW job in non-expert mode");
        assert_eq!(job.config.mode, LoraTrainingMode::New);
        assert_eq!(
            job.config.adult_context,
            meais_images::policy::AdultContext::Sexual
        );
        assert_eq!(
            job.config.base_lora_path.as_deref(),
            Some(underlay.as_path())
        );
        assert_eq!(
            job.config.content_rating,
            meais_images::forge::ContentRating::Nsfw
        );
        assert_eq!(job.config.output_directory, standard_lora_dir_for(&paths));
        assert!(
            meais_images::forge::manifest_path_for_lora(job.config.resolved_output_path())
                .is_file()
        );
    }

    #[test]
    fn cleanup_after_failed_or_cancelled_training_removes_only_managed_temp() {
        let user_dir = tempfile::tempdir().expect("user dataset dir");
        std::fs::write(user_dir.path().join("keep.txt"), b"keep").expect("keep file");

        for dataset_is_managed in [false, true] {
            let mut state = ImagesViewState::default();
            state.set_photos_for_training_dir(user_dir.path().to_path_buf());
            let managed = state
                .create_managed_prepared_dataset_dir()
                .expect("managed dir");
            if dataset_is_managed {
                state.set_lora_studio_dataset_root(managed.clone());
            } else {
                state.training.dataset_root = user_dir.path().to_path_buf();
            }

            state.cleanup_managed_prepared_dataset_after_training();
            assert!(!managed.exists());
            assert!(state.managed_prepared_dataset_dir.is_none());
            assert!(user_dir.path().join("keep.txt").is_file());
            assert_eq!(state.training.dataset_root, user_dir.path());
        }

        let user_named_folder = user_dir.path().join("user-owned-dataset");
        std::fs::create_dir_all(&user_named_folder).expect("user named folder");
        let mut state = ImagesViewState {
            managed_prepared_dataset_dir: Some(user_named_folder.clone()),
            ..Default::default()
        };
        state.cleanup_managed_prepared_dataset();
        assert!(user_named_folder.is_dir());
    }

    #[test]
    fn expert_blur_filter_controls_dataset_config_and_normal_mode_resets_defaults() {
        let raw = tempfile::tempdir().expect("raw dir");
        let mut state = ImagesViewState {
            lora_name: "Anna LoRA".into(),
            ..Default::default()
        };
        state.set_auto_dataset_input_dir(raw.path().to_path_buf());
        state.auto_dataset.trigger_token = "sks_person".into();

        let default_config = state.build_auto_dataset_config().expect("default config");
        assert_eq!(default_config.blur_threshold, Some(80.0));

        state.auto_dataset.blur_filter_enabled = false;
        let disabled_config = state.build_auto_dataset_config().expect("disabled config");
        assert_eq!(disabled_config.blur_threshold, Some(0.0));
        disabled_config
            .validate()
            .expect("zero threshold disables blur");

        state.auto_dataset.blur_filter_enabled = true;
        state.auto_dataset.blur_threshold = 35.0;
        let custom_config = state.build_auto_dataset_config().expect("custom config");
        assert_eq!(custom_config.blur_threshold, Some(35.0));

        let managed = std::env::temp_dir().join("meais-prepared-dataset-blur-test");
        state.auto_dataset.blur_filter_enabled = false;
        state.configure_managed_preparation(raw.path().to_path_buf(), managed, false);
        assert!(state.auto_dataset.blur_filter_enabled);
        assert_eq!(state.auto_dataset.blur_threshold, 80.0);
    }

    #[test]
    fn nsfw_enabled_general_context_tags_training_config_and_manifest_nsfw() {
        let temp = tempfile::tempdir().expect("temp dir");
        let paths = MeaisPaths::from_home(temp.path().join("home"));
        let dataset = temp.path().join("dataset");
        std::fs::create_dir_all(&dataset).expect("dataset dir");

        let mut state = ImagesViewState {
            lora_name: "General NSFW Portrait".into(),
            ..Default::default()
        };
        state.set_nsfw_enabled(true);
        assert_eq!(
            state.training.content_rating,
            meais_images::forge::ContentRating::Nsfw
        );
        state.training.dataset_root = dataset;
        state.training.adult_context = meais_images::policy::AdultContext::General;
        state.training.content_rating = meais_images::forge::ContentRating::Sfw;

        let job = state
            .prepare_training_job_in_library(&paths)
            .expect("valid NSFW general-context job");
        assert_eq!(
            job.config.content_rating,
            meais_images::forge::ContentRating::Nsfw
        );
        let manifest =
            meais_images::forge::LoraManifest::read_for_lora(job.config.resolved_output_path())
                .expect("manifest");
        assert_eq!(
            manifest.content_rating,
            meais_images::forge::ContentRating::Nsfw
        );
        assert_eq!(
            crate::i18n::t(crate::i18n::Language::Russian, "Individual LoRA"),
            "Индивидуальная LoRA"
        );
    }

    fn install_compact_preset(dir: &std::path::Path, file_name: &str) -> PathBuf {
        let path = dir.join("z-image-turbo-nsfw-base-lora").join(file_name);
        std::fs::create_dir_all(path.parent().unwrap()).expect("preset dir");
        std::fs::write(&path, b"preset weights").expect("preset file");
        path
    }

    fn training_fixture(temp: &tempfile::TempDir) -> (MeaisPaths, PathBuf) {
        let paths = MeaisPaths::from_home(temp.path().join("home"));
        let dataset = temp.path().join("dataset");
        std::fs::create_dir_all(&dataset).expect("dataset dir");
        (paths, dataset)
    }

    #[test]
    fn compact_nsfw_underlay_discovery_checks_lora_and_models_dirs() {
        let temp = tempfile::tempdir().expect("temp dir");
        let (paths, _) = training_fixture(&temp);
        let lora_root = standard_lora_dir_for(&paths);
        let preset = install_compact_preset(&lora_root, "custom-name.safetensors");
        assert_eq!(
            super::compact_nsfw_base_lora_in_root(&lora_root),
            Some(preset.clone())
        );
        assert_eq!(
            super::discover_compact_nsfw_base_lora(Some(&paths)),
            Some(preset)
        );

        let temp2 = tempfile::tempdir().expect("temp dir 2");
        let (paths2, _) = training_fixture(&temp2);
        let store_preset = install_compact_preset(paths2.models(), "lora-nsfw1.safetensors");
        assert_eq!(
            super::discover_compact_nsfw_base_lora(Some(&paths2)),
            Some(store_preset)
        );

        let temp3 = tempfile::tempdir().expect("temp dir 3");
        let (paths3, _) = training_fixture(&temp3);
        let direct = lora_direct(&paths3);
        assert_eq!(
            super::compact_nsfw_base_lora_in_root(&standard_lora_dir_for(&paths3)),
            Some(direct)
        );
    }

    fn lora_direct(paths: &MeaisPaths) -> PathBuf {
        let direct = standard_lora_dir_for(paths).join("lora-nsfw1.safetensors");
        std::fs::create_dir_all(direct.parent().unwrap()).expect("lora dir");
        std::fs::write(&direct, b"direct weights").expect("direct lora");
        direct
    }

    #[test]
    fn nsfw_new_mode_auto_attaches_installed_underlay_and_prepare_keeps_existing_scale() {
        let temp = tempfile::tempdir().expect("temp dir");
        let (paths, dataset) = training_fixture(&temp);
        let preset =
            install_compact_preset(&standard_lora_dir_for(&paths), "lora-nsfw1.safetensors");
        let mut state = ImagesViewState::default();
        state.training.dataset_root = dataset;
        state.set_nsfw_enabled_for(true, Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset.clone()));
        assert_eq!(state.training.base_lora_scale, Some(1.0));

        state.training.base_lora_scale = Some(0.7);
        state.set_nsfw_enabled(true);
        assert_eq!(state.training.base_lora_scale, Some(0.7));

        let mut via_prepare = ImagesViewState::default();
        via_prepare.training.dataset_root = temp.path().join("dataset");
        via_prepare.training.nsfw_enabled = true;
        let job = via_prepare
            .prepare_training_job_in_library(&paths)
            .expect("auto-filled preset file exists so validation passes");
        assert_eq!(job.config.base_lora_path, Some(preset.clone()));
        assert_eq!(job.config.base_lora_scale, Some(1.0));

        let mut uninstalled = ImagesViewState::default();
        uninstalled.training.dataset_root = temp.path().join("dataset");
        uninstalled.set_nsfw_enabled(true);
        assert_eq!(uninstalled.training.base_lora_path, None);
        assert_eq!(uninstalled.training.base_lora_scale, None);
        uninstalled.set_nsfw_enabled_for(
            true,
            Some(&MeaisPaths::from_home(temp.path().join("empty-home"))),
        );
        assert_eq!(uninstalled.training.base_lora_path, None);
    }

    #[test]
    fn compact_underlay_opt_out_survives_nsfw_and_prepare_and_can_be_cleared() {
        let temp = tempfile::tempdir().expect("temp dir");
        let (paths, dataset) = training_fixture(&temp);
        let preset =
            install_compact_preset(&standard_lora_dir_for(&paths), "lora-nsfw1.safetensors");
        let mut state = ImagesViewState {
            lora_name: "OptOutTest".into(),
            ..Default::default()
        };
        state.training.dataset_root = dataset;
        state.set_nsfw_enabled_for(true, Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset.clone()));

        state.set_training_base_lora_selected_in(false, Some(&paths));
        assert_eq!(state.training.base_lora_path, None);
        assert_eq!(state.training.base_lora_scale, None);

        state.set_nsfw_enabled_for(true, Some(&paths));
        state.validate_training();
        let job = state
            .prepare_training_job_in_library(&paths)
            .expect("training without underlay is still valid");
        assert_eq!(job.config.base_lora_path, None);
        assert_eq!(job.config.base_lora_scale, None);
        assert_eq!(state.training.base_lora_path, None);

        state.set_training_base_lora_selected_in(true, Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset));
        assert_eq!(state.training.base_lora_scale, Some(1.0));
    }

    #[test]
    fn opted_out_new_nsfw_worker_request_disables_base_lora_but_default_keeps_auto_discovery() {
        let temp = tempfile::tempdir().expect("temp dir");
        let (paths, dataset) = training_fixture(&temp);
        install_compact_preset(&standard_lora_dir_for(&paths), "lora-nsfw1.safetensors");

        let mut opted_out = ImagesViewState {
            lora_name: "OptOutRequest".into(),
            ..Default::default()
        };
        opted_out.training.dataset_root = dataset.clone();
        opted_out.set_nsfw_enabled_for(true, Some(&paths));
        opted_out.set_training_base_lora_selected(false);
        let opt_out_job = opted_out
            .prepare_training_job_in_library(&paths)
            .expect("opted-out training job is valid");
        let opt_out_request = opt_out_job
            .config
            .worker_request()
            .expect("opted-out worker request");
        assert_eq!(opt_out_request.input["use_base_lora"], false);
        assert!(opt_out_request.input["base_lora_path"].is_null());
        assert_eq!(
            serde_json::to_value(&opt_out_job.config).expect("job config json")["use_base_lora"],
            false
        );

        let mut default_nsfw = ImagesViewState {
            lora_name: "DefaultRequest".into(),
            ..Default::default()
        };
        default_nsfw.training.dataset_root = dataset.clone();
        default_nsfw.set_nsfw_enabled_for(true, Some(&paths));
        let default_job = default_nsfw
            .prepare_training_job_in_library(&paths)
            .expect("default NSFW job is valid");
        let default_request = default_job
            .config
            .worker_request()
            .expect("default worker request");
        assert!(default_request.input.get("use_base_lora").is_none());

        let uninstalled_paths = MeaisPaths::from_home(temp.path().join("empty-home"));
        let mut uninstalled = ImagesViewState {
            lora_name: "UninstalledRequest".into(),
            ..Default::default()
        };
        uninstalled.training.dataset_root = dataset;
        uninstalled.set_nsfw_enabled_for(true, Some(&uninstalled_paths));
        assert!(uninstalled.training.base_lora_path.is_none());
        let uninstalled_job = uninstalled
            .prepare_training_job_in_library(&uninstalled_paths)
            .expect("uninstalled preset training job is valid");
        let uninstalled_request = uninstalled_job
            .config
            .worker_request()
            .expect("uninstalled worker request");
        assert!(uninstalled_request.input.get("use_base_lora").is_none());
        assert!(uninstalled_request.input["base_lora_path"].is_null());

        opted_out.set_nsfw_enabled(false);
        assert_eq!(opted_out.training.use_base_lora, None);
        opted_out.set_nsfw_enabled(true);
        assert_eq!(opted_out.training.use_base_lora, None);
    }

    #[test]
    fn nsfw_off_clears_underlay_and_resets_opt_out_so_next_on_reattaches() {
        let temp = tempfile::tempdir().expect("temp dir");
        let (paths, _) = training_fixture(&temp);
        let preset =
            install_compact_preset(&standard_lora_dir_for(&paths), "lora-nsfw1.safetensors");
        let mut state = ImagesViewState::default();
        state.set_nsfw_enabled_for(true, Some(&paths));
        state.set_training_base_lora_selected_in(false, Some(&paths));
        state.job.base_lora_path = Some(preset.clone());
        state.job.base_lora_scale = Some(0.9);
        state.training.base_lora_path = Some(preset.clone());
        state.training.base_lora_scale = Some(0.9);

        state.set_nsfw_enabled(false);
        assert_eq!(state.job.base_lora_path, None);
        assert_eq!(state.job.base_lora_scale, None);
        assert_eq!(state.training.base_lora_path, None);
        assert_eq!(state.training.base_lora_scale, None);

        state.set_nsfw_enabled_for(true, Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset));
        assert_eq!(state.training.base_lora_scale, Some(1.0));
    }

    #[test]
    fn non_new_modes_only_drop_auto_underlay_and_keep_explicit_underlay() {
        let temp = tempfile::tempdir().expect("temp dir");
        let (paths, _) = training_fixture(&temp);
        let preset =
            install_compact_preset(&standard_lora_dir_for(&paths), "lora-nsfw1.safetensors");
        let mut state = ImagesViewState::default();
        state.set_nsfw_enabled_for(true, Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset.clone()));

        state.training.set_mode(LoraTrainingMode::Continue);
        state.set_nsfw_enabled(true);
        assert_eq!(state.training.base_lora_path, None);
        assert_eq!(state.training.base_lora_scale, None);

        state.training.set_mode(LoraTrainingMode::New);
        state.sync_training_base_lora_underlay_for(Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset.clone()));

        state.training.set_mode(LoraTrainingMode::Continue);
        state.sync_training_base_lora_underlay_for(Some(&paths));
        assert_eq!(state.training.base_lora_path, None);

        state.set_training_base_lora_selected_in(true, Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset.clone()));
        state.sync_training_base_lora_underlay_for(Some(&paths));
        state.set_nsfw_enabled_for(true, Some(&paths));
        assert_eq!(state.training.base_lora_path, Some(preset));

        for mode in [LoraTrainingMode::Correct, LoraTrainingMode::MakeCensored] {
            let mut other = ImagesViewState::default();
            other.training.mode = mode;
            other.set_nsfw_enabled_for(true, Some(&paths));
            assert_eq!(other.training.base_lora_path, None);
        }
    }
}
