use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::canvas::aliases::{expand_lora_aliases, CanvasLoraAlias};
use meais_core::mdl::types::validate_model_id;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::policy::AdultContext;
use crate::{ImagesError, Result};

pub const DEFAULT_BASE_MODEL_ID: &str = "z-image-turbo-bf16-16gb";
pub const ENLARGE_CLI_PROGRAM: &str = "meais-enlarge-cli";
pub const MAX_OUTPAINT_SIDE: u32 = 16_384;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationMode {
    #[default]
    TextToImage,
    Img2Img,
    Inpaint,
    RegionRefine,
    Restyle,
    Outpaint,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    #[default]
    Webp,
    Jpeg,
    Png,
    Avif,
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Webp => "webp",
            Self::Jpeg => "jpg",
            Self::Png => "png",
            Self::Avif => "avif",
        }
    }

    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let extension = path
            .as_ref()
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match extension.as_str() {
            "webp" => Ok(Self::Webp),
            "jpg" | "jpeg" => Ok(Self::Jpeg),
            "png" => Ok(Self::Png),
            "avif" => Ok(Self::Avif),
            _ => Err(ImagesError::invalid_input(
                "output format",
                format!("unsupported image extension `{extension}`"),
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplerConfig {
    pub steps: u32,
    pub guidance_scale: f32,
    pub denoise_strength: f32,
    pub sampler_name: String,
    pub scheduler: String,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            steps: 8,
            guidance_scale: 1.0,
            denoise_strength: 1.0,
            sampler_name: "euler".into(),
            scheduler: "simple".into(),
        }
    }
}

impl SamplerConfig {
    pub fn validate(&self) -> Result<()> {
        if self.steps == 0 {
            return Err(ImagesError::invalid_input(
                "sampler",
                "steps must be greater than zero",
            ));
        }
        if !self.guidance_scale.is_finite() || self.guidance_scale < 0.0 {
            return Err(ImagesError::invalid_input(
                "sampler",
                "guidance scale must be a finite nonnegative number",
            ));
        }
        if !self.denoise_strength.is_finite() || !(0.0..=1.0).contains(&self.denoise_strength) {
            return Err(ImagesError::invalid_input(
                "sampler",
                "denoise strength must be between zero and one",
            ));
        }
        if self.sampler_name.trim().is_empty() || self.scheduler.trim().is_empty() {
            return Err(ImagesError::invalid_input(
                "sampler",
                "sampler and scheduler names must be populated",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraStackEntry {
    pub model_id: String,
    pub strength: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_record_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_word: Option<String>,
    #[serde(default)]
    pub alias: String,
}

impl LoraStackEntry {
    pub fn new(model_id: impl Into<String>, strength: f32) -> Self {
        Self {
            model_id: model_id.into(),
            strength,
            verified_record_path: None,
            trigger_word: None,
            alias: String::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        validate_model_id(&self.model_id)?;
        if !self.strength.is_finite() || !(0.0..=2.0).contains(&self.strength) {
            return Err(ImagesError::invalid_input(
                "LoRA stack entry",
                "strength must be between zero and two",
            ));
        }
        if self
            .verified_record_path
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            return Err(ImagesError::invalid_input(
                "LoRA stack entry",
                "the verified record path must not be empty",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}

impl ImageSize {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionRefineSpec {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub feather_pixels: u32,
    pub strength: f32,
    pub original_image_seed: u64,
}

impl RegionRefineSpec {
    pub fn new(x: u32, y: u32, width: u32, height: u32, original_image_seed: u64) -> Self {
        Self {
            x,
            y,
            width,
            height,
            feather_pixels: 16,
            strength: 0.65,
            original_image_seed,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(ImagesError::invalid_input(
                "region refinement",
                "the region dimensions must be greater than zero",
            ));
        }
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(ImagesError::invalid_input(
                "region refinement",
                "strength must be between zero and one",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CanvasJobSpec {
    pub id: Uuid,
    pub mode: GenerationMode,
    pub prompt: String,
    pub negative_prompt: String,
    pub base_model_id: String,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub sampler: SamplerConfig,
    pub loras: Vec<LoraStackEntry>,
    /// Optional single-LoRA protocol fields used by the CLI worker bridge.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_lora_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_lora_scale: Option<f32>,
    #[serde(default)]
    pub base_lora_alias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_lora_trigger: Option<String>,
    pub source_image: Option<PathBuf>,
    pub source_dimensions: Option<ImageSize>,
    pub mask_image: Option<PathBuf>,
    pub region_refine: Option<RegionRefineSpec>,
    pub restyle_strength_percent: Option<u8>,
    pub outpaint_target_size: Option<ImageSize>,
    pub output_format: OutputFormat,
    pub metadata: bool,
    pub adult_context: AdultContext,
    #[serde(default)]
    pub nsfw_enabled: bool,
    pub parameters: BTreeMap<String, Value>,
}

impl Default for CanvasJobSpec {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4(),
            mode: GenerationMode::TextToImage,
            prompt: String::new(),
            negative_prompt: String::new(),
            base_model_id: DEFAULT_BASE_MODEL_ID.into(),
            width: 1024,
            height: 1024,
            seed: random_seed(),
            sampler: SamplerConfig::default(),
            loras: Vec::new(),
            lora_path: None,
            lora_scale: None,
            base_lora_path: None,
            base_lora_scale: None,
            base_lora_alias: String::new(),
            base_lora_trigger: None,
            source_image: None,
            source_dimensions: None,
            mask_image: None,
            region_refine: None,
            restyle_strength_percent: None,
            outpaint_target_size: None,
            output_format: OutputFormat::Webp,
            metadata: false,
            adult_context: AdultContext::General,
            nsfw_enabled: false,
            parameters: BTreeMap::new(),
        }
    }
}

impl CanvasJobSpec {
    /// Expand aliases in the outbound clone, leaving the editable prompt intact.
    pub fn with_expanded_lora_aliases(&self) -> Self {
        let mut expanded = self.clone();
        let mut aliases = self
            .loras
            .iter()
            .map(|lora| {
                CanvasLoraAlias::new(
                    &lora.alias,
                    lora.trigger_word.as_deref().unwrap_or(&lora.model_id),
                )
            })
            .collect::<Vec<_>>();
        if self.base_lora_path.is_some() && !self.base_lora_alias.is_empty() {
            aliases.push(CanvasLoraAlias::new(
                &self.base_lora_alias,
                self.base_lora_trigger
                    .as_deref()
                    .unwrap_or("compact-nsfw-base"),
            ));
        }
        expanded.prompt = expand_lora_aliases(&self.prompt, &aliases);
        if let Some(prompt) = expanded.parameters.get("prompt").and_then(Value::as_str) {
            let prompt = expand_lora_aliases(prompt, &aliases);
            expanded
                .parameters
                .insert("prompt".into(), Value::String(prompt));
        }
        expanded
    }

    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Self::default()
        }
    }

    pub fn for_region_refine(prompt: impl Into<String>, region: RegionRefineSpec) -> Self {
        Self {
            mode: GenerationMode::RegionRefine,
            prompt: prompt.into(),
            seed: region.original_image_seed,
            region_refine: Some(region),
            ..Self::default()
        }
    }

    pub fn for_restyle(
        prompt: impl Into<String>,
        source_image: impl Into<PathBuf>,
        strength_percent: u8,
    ) -> Self {
        Self {
            mode: GenerationMode::Restyle,
            prompt: prompt.into(),
            source_image: Some(source_image.into()),
            restyle_strength_percent: Some(strength_percent),
            ..Self::default()
        }
    }

    pub fn for_outpaint(
        prompt: impl Into<String>,
        source_image: impl Into<PathBuf>,
        target_size: ImageSize,
    ) -> Self {
        Self {
            mode: GenerationMode::Outpaint,
            prompt: prompt.into(),
            source_image: Some(source_image.into()),
            outpaint_target_size: Some(target_size),
            width: target_size.width,
            height: target_size.height,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(ImagesError::invalid_input(
                "Canvas job",
                "the prompt must not be empty",
            ));
        }
        if !self.base_model_id.to_ascii_lowercase().ends_with(".gguf") {
            validate_model_id(&self.base_model_id)?;
        }
        if self.width == 0 || self.height == 0 {
            return Err(ImagesError::invalid_input(
                "Canvas job",
                "image dimensions must be greater than zero",
            ));
        }
        self.sampler.validate()?;
        for lora in &self.loras {
            lora.validate()?;
        }
        for (scale, path) in [
            (self.lora_scale, self.lora_path.as_ref()),
            (self.base_lora_scale, self.base_lora_path.as_ref()),
        ] {
            if path.is_some_and(|path| !path.is_file()) {
                return Err(ImagesError::invalid_input(
                    "Canvas LoRA",
                    "the selected LoRA file must exist",
                ));
            }
            if path.is_some() && !scale.is_some_and(|scale| scale.is_finite() && scale > 0.0) {
                return Err(ImagesError::invalid_input(
                    "Canvas LoRA",
                    "LoRA scale must be a finite positive number",
                ));
            }
        }
        if matches!(
            self.mode,
            GenerationMode::Img2Img
                | GenerationMode::Inpaint
                | GenerationMode::RegionRefine
                | GenerationMode::Restyle
                | GenerationMode::Outpaint
        ) && self.source_image.is_none()
        {
            return Err(ImagesError::invalid_input(
                "Canvas job",
                "this generation mode requires a source image",
            ));
        }
        if self.mode == GenerationMode::Inpaint && self.mask_image.is_none() {
            return Err(ImagesError::invalid_input(
                "Canvas job",
                "inpainting requires a mask image",
            ));
        }
        if self.mode == GenerationMode::RegionRefine {
            let region = self.region_refine.as_ref().ok_or_else(|| {
                ImagesError::invalid_input(
                    "Canvas job",
                    "region refinement requires region coordinates",
                )
            })?;
            region.validate()?;
            if self.seed != region.original_image_seed {
                return Err(ImagesError::invalid_input(
                    "Canvas job",
                    "region refinement must preserve the original image seed",
                ));
            }
        }
        if self.mode == GenerationMode::Restyle {
            let strength = self.restyle_strength_percent.ok_or_else(|| {
                ImagesError::invalid_input("Canvas restyle", "restyle strength is required")
            })?;
            if !(1..=100).contains(&strength) {
                return Err(ImagesError::invalid_input(
                    "Canvas restyle",
                    "restyle strength must be between 1 and 100 percent",
                ));
            }
        }
        if self.mode == GenerationMode::Outpaint {
            let target = self.outpaint_target_size.ok_or_else(|| {
                ImagesError::invalid_input("Canvas outpaint", "an outpaint target size is required")
            })?;
            if target.width == 0
                || target.height == 0
                || target.width > MAX_OUTPAINT_SIDE
                || target.height > MAX_OUTPAINT_SIDE
            {
                return Err(ImagesError::invalid_input(
                    "Canvas outpaint",
                    format!("target dimensions must be between 1 and {MAX_OUTPAINT_SIDE} pixels"),
                ));
            }
            let source = self.source_dimensions.or_else(|| {
                self.source_image
                    .as_ref()
                    .filter(|path| path.is_file())
                    .and_then(|path| image::image_dimensions(path).ok())
                    .map(|(width, height)| ImageSize::new(width, height))
            });
            if let Some(source) = source {
                if target.width < source.width || target.height < source.height {
                    return Err(ImagesError::invalid_input(
                        "Canvas outpaint",
                        "target dimensions must not be smaller than the source image",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn seed_display(&self) -> String {
        self.seed.to_string()
    }

    pub fn output_path(&self, directory: impl AsRef<Path>) -> PathBuf {
        directory
            .as_ref()
            .join(self.id.to_string())
            .with_extension(self.output_format.extension())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnlargeUpscaleRequest {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub scale: u32,
    pub output_format: OutputFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
}

impl EnlargeUpscaleRequest {
    pub fn new(
        input_path: impl Into<PathBuf>,
        output_path: impl Into<PathBuf>,
        scale: u32,
    ) -> Self {
        Self {
            input_path: input_path.into(),
            output_path: output_path.into(),
            scale,
            output_format: OutputFormat::Webp,
            model_id: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.input_path.as_os_str().is_empty() || self.output_path.as_os_str().is_empty() {
            return Err(ImagesError::invalid_input(
                "upscale request",
                "input and output paths must be populated",
            ));
        }
        if !(2..=8).contains(&self.scale) {
            return Err(ImagesError::invalid_input(
                "upscale request",
                "scale must be between two and eight",
            ));
        }
        if OutputFormat::from_path(&self.output_path)? != self.output_format {
            return Err(ImagesError::invalid_input(
                "upscale request",
                "the output extension must match the selected format",
            ));
        }
        if let Some(model_id) = &self.model_id {
            validate_model_id(model_id)?;
        }
        Ok(())
    }

    pub fn cli_args(&self) -> Result<Vec<OsString>> {
        self.validate()?;
        let mut args = vec![
            "--input".into(),
            self.input_path.as_os_str().into(),
            "--output".into(),
            self.output_path.as_os_str().into(),
            "--scale".into(),
            self.scale.to_string().into(),
            "--format".into(),
            self.output_format.extension().into(),
        ];
        if let Some(model_id) = &self.model_id {
            args.push("--model-id".into());
            args.push(model_id.into());
        }
        Ok(args)
    }
}

pub fn random_seed() -> u64 {
    let uuid = Uuid::new_v4();
    let mut bytes = [0_u8; 8];
    bytes.copy_from_slice(&uuid.as_bytes()[..8]);
    u64::from_le_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{
        CanvasJobSpec, EnlargeUpscaleRequest, GenerationMode, ImageSize, OutputFormat,
        RegionRefineSpec, DEFAULT_BASE_MODEL_ID, MAX_OUTPAINT_SIDE,
    };

    #[test]
    fn defaults_match_canvas_output_requirements() {
        let job = CanvasJobSpec::new("a landscape");
        assert_eq!(job.base_model_id, DEFAULT_BASE_MODEL_ID);
        assert_eq!(job.output_format, OutputFormat::Webp);
        assert!(!job.metadata);
        assert!(!job.nsfw_enabled);
        assert_eq!(job.seed_display(), job.seed.to_string());
    }

    #[test]
    fn outbound_job_expands_lora_and_base_underlay_aliases() {
        use super::LoraStackEntry;
        let mut job = CanvasJobSpec::new("Портрет @anna, @maraquia light, me@anna.com");
        job.loras = vec![
            LoraStackEntry {
                model_id: "anna".into(),
                strength: 1.0,
                trigger_word: Some("ann4".into()),
                alias: "anna".into(),
                ..LoraStackEntry::new("anna", 1.0)
            },
            LoraStackEntry {
                model_id: "maraquia".into(),
                strength: 0.8,
                trigger_word: Some("maraquia_style".into()),
                alias: "maraquia".into(),
                ..LoraStackEntry::new("maraquia", 0.8)
            },
        ];
        job.base_lora_path = Some(PathBuf::from("underlay.safetensors"));
        job.base_lora_alias = "underlay".into();
        job.base_lora_trigger = Some("base style".into());
        job.parameters.insert(
            "prompt".into(),
            serde_json::Value::String("@anna @underlay".into()),
        );
        let expanded = job.with_expanded_lora_aliases();
        assert_eq!(
            expanded.prompt,
            "Портрет ann4, maraquia_style light, me@anna.com"
        );
        assert_eq!(expanded.parameters["prompt"], "ann4 base style");
        assert_eq!(job.prompt, "Портрет @anna, @maraquia light, me@anna.com");
    }

    #[test]
    fn missing_trigger_falls_back_to_the_model_id() {
        use super::LoraStackEntry;
        let mut job = CanvasJobSpec::new("portrait @anna");
        job.loras = vec![LoraStackEntry {
            alias: "anna".into(),
            ..LoraStackEntry::new("anna-model", 1.0)
        }];
        assert_eq!(
            job.with_expanded_lora_aliases().prompt,
            "portrait anna-model"
        );
    }

    #[test]
    fn region_refinement_preserves_the_original_seed() {
        let region = RegionRefineSpec::new(10, 20, 128, 256, 42);
        let job = CanvasJobSpec::for_region_refine("refine the detail", region);
        assert_eq!(job.mode, GenerationMode::RegionRefine);
        assert_eq!(job.seed, 42);
        assert!(job.validate().is_err());

        let mut job = job;
        job.source_image = Some(PathBuf::from("source.webp"));
        job.validate().expect("valid region refinement");
        job.seed = 43;
        assert!(job.validate().is_err());
    }

    #[test]
    fn inpaint_requires_a_mask() {
        let mut job = CanvasJobSpec::new("replace the selected area");
        job.mode = GenerationMode::Inpaint;
        job.source_image = Some(PathBuf::from("source.webp"));
        assert!(job.validate().is_err());
        job.mask_image = Some(PathBuf::from("mask.webp"));
        job.validate().expect("valid inpaint job");
    }

    #[test]
    fn lora_fields_validate_and_serialize_only_when_present() {
        let job = CanvasJobSpec::new("a landscape");
        job.validate().expect("plain Canvas remains valid");
        let json = serde_json::to_value(&job).expect("serialized Canvas job");
        for field in [
            "lora_path",
            "lora_scale",
            "base_lora_path",
            "base_lora_scale",
        ] {
            assert!(json.get(field).is_none(), "unexpected {field}");
        }
        assert_eq!(json["loras"], serde_json::json!([]));

        let json = serde_json::to_value(CanvasJobSpec {
            lora_path: Some("style.safetensors".into()),
            lora_scale: Some(0.75),
            base_lora_path: Some("base.safetensors".into()),
            base_lora_scale: Some(0.5),
            ..CanvasJobSpec::new("a landscape")
        })
        .expect("serialized LoRA Canvas job");
        assert_eq!(json["lora_path"], "style.safetensors");
        assert_eq!(json["lora_scale"], 0.75);
        assert_eq!(json["base_lora_path"], "base.safetensors");
        assert_eq!(json["base_lora_scale"], 0.5);
    }

    #[test]
    fn restyle_requires_a_source_and_bounded_strength() {
        let mut job = CanvasJobSpec::for_restyle("watercolour", "source.webp", 55);
        job.validate().expect("valid restyle job");
        job.restyle_strength_percent = Some(0);
        assert!(job.validate().is_err());
        job.restyle_strength_percent = None;
        assert!(job.validate().is_err());
        job.restyle_strength_percent = Some(55);
        job.source_image = None;
        assert!(job.validate().is_err());
    }

    #[test]
    fn outpaint_validates_target_against_known_source_dimensions() {
        let mut job = CanvasJobSpec::for_outpaint(
            "extend the landscape",
            "source.webp",
            ImageSize::new(1280, 768),
        );
        job.source_dimensions = Some(ImageSize::new(1024, 512));
        job.validate().expect("valid outpaint job");
        job.outpaint_target_size = Some(ImageSize::new(1000, 768));
        assert!(job.validate().is_err());
        job.outpaint_target_size = Some(ImageSize::new(MAX_OUTPAINT_SIDE + 1, 768));
        assert!(job.validate().is_err());
    }

    #[test]
    fn enlarge_arguments_are_stable() {
        let request = EnlargeUpscaleRequest::new("input image.webp", "output image.webp", 4);
        assert_eq!(
            request.cli_args().expect("valid request"),
            vec![
                OsString::from("--input"),
                OsString::from("input image.webp"),
                OsString::from("--output"),
                OsString::from("output image.webp"),
                OsString::from("--scale"),
                OsString::from("4"),
                OsString::from("--format"),
                OsString::from("webp"),
            ]
        );
    }

    #[test]
    fn webp_is_default_and_png_jpeg_avif_are_explicit_formats() {
        assert_eq!(OutputFormat::default(), OutputFormat::Webp);
        assert_eq!(OutputFormat::default().extension(), "webp");
        assert_eq!(crate::forge::training::PREVIEW_FORMAT.extension(), "webp");
        let job = CanvasJobSpec::new("default");
        assert_eq!(
            job.output_path("out"),
            PathBuf::from("out").join(format!("{}.webp", job.id))
        );
        assert_eq!(
            OutputFormat::from_path("result.webp").expect("WebP"),
            OutputFormat::Webp
        );
        assert_eq!(
            OutputFormat::from_path("result.jpeg").expect("JPEG"),
            OutputFormat::Jpeg
        );
        assert_eq!(
            OutputFormat::from_path("result.png").expect("PNG"),
            OutputFormat::Png
        );
        assert_eq!(
            OutputFormat::from_path("result.AVIF").expect("AVIF"),
            OutputFormat::Avif
        );
        assert!(OutputFormat::from_path("result.bmp").is_err());
    }
}
