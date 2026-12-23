use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use image::imageops::FilterType;
use image::{DynamicImage, ImageReader};
use meais_chat_engine::CancellationToken;
use meais_core::provenance::ProvenanceRecord;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::formats::{encode_image, EncodeOptions, ImageDimensions, MediaFormat};
use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverwritePolicy {
    Error,
    Skip,
    Replace,
    Rename,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResizeMode {
    Fit,
    Fill,
    Stretch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResizeOptions {
    pub mode: ResizeMode,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub only_downscale: bool,
}

impl ResizeOptions {
    pub fn fit(width: Option<u32>, height: Option<u32>) -> Self {
        Self {
            mode: ResizeMode::Fit,
            width,
            height,
            only_downscale: true,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.width == Some(0)
            || self.height == Some(0)
            || (self.width.is_none() && self.height.is_none())
        {
            return Err(ViewerError::invalid_input(
                "resize options",
                "at least one non-zero dimension is required",
            ));
        }
        if self.mode != ResizeMode::Fit && (self.width.is_none() || self.height.is_none()) {
            return Err(ViewerError::invalid_input(
                "resize options",
                "fill and stretch modes require both width and height",
            ));
        }
        Ok(())
    }

    pub fn output_dimensions(self, source: ImageDimensions) -> Result<ImageDimensions> {
        self.validate()?;
        ImageDimensions::new(source.width, source.height)?;
        let (width, height) = match (self.width, self.height) {
            (Some(width), Some(height)) if self.mode == ResizeMode::Fit => {
                let scale =
                    (width as f32 / source.width as f32).min(height as f32 / source.height as f32);
                (
                    scale_dimension(source.width, scale),
                    scale_dimension(source.height, scale),
                )
            }
            (Some(width), Some(height)) => (width, height),
            (Some(width), None) => (
                width,
                scale_dimension(source.height, width as f32 / source.width as f32),
            ),
            (None, Some(height)) => (
                scale_dimension(source.width, height as f32 / source.height as f32),
                height,
            ),
            (None, None) => unreachable!("validated resize dimensions"),
        };
        if self.only_downscale && (width > source.width || height > source.height) {
            return Ok(source);
        }
        ImageDimensions::new(width, height)
    }

    fn apply(self, image: &DynamicImage) -> Result<DynamicImage> {
        let source = ImageDimensions::new(image.width(), image.height())?;
        let target = self.output_dimensions(source)?;
        if target == source {
            return Ok(image.clone());
        }
        Ok(match self.mode {
            ResizeMode::Fit | ResizeMode::Stretch => {
                image.resize_exact(target.width, target.height, FilterType::Lanczos3)
            }
            ResizeMode::Fill => {
                image.resize_to_fill(target.width, target.height, FilterType::Lanczos3)
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchConvertConfig {
    pub output_directory: PathBuf,
    pub encoder: EncodeOptions,
    pub naming_template: String,
    pub overwrite: OverwritePolicy,
    pub resize: Option<ResizeOptions>,
    pub preserve_provenance: bool,
    pub dry_run: bool,
}

impl BatchConvertConfig {
    pub fn new(output_directory: impl Into<PathBuf>, format: MediaFormat) -> Self {
        Self {
            output_directory: output_directory.into(),
            encoder: EncodeOptions::new(format),
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.encoder.validate()?;
        if self.output_directory.as_os_str().is_empty() {
            return Err(ViewerError::invalid_input(
                "output directory",
                "a directory is required",
            ));
        }
        if self.naming_template.trim().is_empty() {
            return Err(ViewerError::invalid_input(
                "output naming template",
                "a template is required",
            ));
        }
        if let Some(resize) = self.resize {
            resize.validate()?;
        }
        Ok(())
    }
}

impl Default for BatchConvertConfig {
    fn default() -> Self {
        Self {
            output_directory: "converted".into(),
            encoder: EncodeOptions::default(),
            naming_template: "{name}".into(),
            overwrite: OverwritePolicy::Error,
            resize: None,
            preserve_provenance: true,
            dry_run: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "details")]
pub enum BatchItemStatus {
    Pending,
    Planned {
        output_path: PathBuf,
    },
    Skipped {
        reason: String,
    },
    Running,
    Completed {
        output_path: PathBuf,
        provenance_path: Option<PathBuf>,
    },
    Failed {
        error: String,
    },
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchConvertItem {
    pub input_path: PathBuf,
    pub output_path: Option<PathBuf>,
    pub source_format: Option<MediaFormat>,
    pub source_dimensions: Option<ImageDimensions>,
    pub status: BatchItemStatus,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchConvertPlan {
    pub config: BatchConvertConfig,
    pub items: Vec<BatchConvertItem>,
}

impl BatchConvertPlan {
    pub fn planned_count(&self) -> usize {
        self.items
            .iter()
            .filter(|item| matches!(item.status, BatchItemStatus::Planned { .. }))
            .count()
    }

    pub fn skipped_count(&self) -> usize {
        self.items
            .iter()
            .filter(|item| matches!(item.status, BatchItemStatus::Skipped { .. }))
            .count()
    }

    pub fn is_dry_run(&self) -> bool {
        self.config.dry_run
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BatchConvertReport {
    pub items: Vec<BatchItemStatus>,
    pub completed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cancelled: usize,
}

impl BatchConvertReport {
    fn push(&mut self, status: BatchItemStatus) {
        match status {
            BatchItemStatus::Completed { .. } => self.completed += 1,
            BatchItemStatus::Skipped { .. } => self.skipped += 1,
            BatchItemStatus::Failed { .. } => self.failed += 1,
            BatchItemStatus::Cancelled => self.cancelled += 1,
            BatchItemStatus::Pending
            | BatchItemStatus::Planned { .. }
            | BatchItemStatus::Running => {}
        }
        self.items.push(status);
    }
}

#[derive(Debug, Clone)]
pub struct BatchConverter {
    config: BatchConvertConfig,
}

impl BatchConverter {
    pub fn new(config: BatchConvertConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &BatchConvertConfig {
        &self.config
    }

    pub fn plan(&self, inputs: &[PathBuf]) -> Result<BatchConvertPlan> {
        self.config.validate()?;
        let mut items = Vec::with_capacity(inputs.len());
        let mut claimed = BTreeMap::<PathBuf, PathBuf>::new();
        for (index, input) in inputs.iter().enumerate() {
            let mut item = self.plan_item(input, index + 1)?;
            if let Some(output) = &item.output_path {
                if let Some(previous) = claimed.get(output) {
                    item.status = BatchItemStatus::Failed {
                        error: format!("output path is also produced by {}", previous.display()),
                    };
                } else {
                    claimed.insert(output.clone(), input.clone());
                }
            }
            items.push(item);
        }
        Ok(BatchConvertPlan {
            config: self.config.clone(),
            items,
        })
    }

    pub fn dry_run(&self, inputs: &[PathBuf]) -> Result<BatchConvertPlan> {
        let mut config = self.config.clone();
        config.dry_run = true;
        BatchConverter::new(config)?.plan(inputs)
    }

    pub fn run(
        &self,
        plan: &BatchConvertPlan,
        cancellation: CancellationToken,
    ) -> Result<BatchConvertReport> {
        self.run_with_progress(plan, cancellation, |_, _, _| {})
    }

    /// Convert every planned item and report completion of each item.
    ///
    /// The callback executes on the converter's background thread. GUI callers
    /// must send its values over a channel rather than touching UI state here.
    pub fn run_with_progress(
        &self,
        plan: &BatchConvertPlan,
        cancellation: CancellationToken,
        mut on_progress: impl FnMut(usize, usize, String),
    ) -> Result<BatchConvertReport> {
        let total = plan.items.len();
        let mut processed = 0usize;
        self.run_with_item_result(plan, cancellation, |item| {
            processed += 1;
            let step = match &item {
                BatchItemStatus::Completed { output_path, .. } => {
                    format!("Converted {}", output_path.display())
                }
                BatchItemStatus::Skipped { reason } => format!("Skipped: {reason}"),
                BatchItemStatus::Failed { error } => format!("Conversion failed: {error}"),
                BatchItemStatus::Cancelled => "Conversion cancelled".into(),
                _ => "Processed item".into(),
            };
            on_progress(processed, total, step);
        })
    }

    fn run_with_item_result(
        &self,
        plan: &BatchConvertPlan,
        cancellation: CancellationToken,
        mut on_item: impl FnMut(&BatchItemStatus),
    ) -> Result<BatchConvertReport> {
        if plan.config != self.config {
            return Err(ViewerError::invalid_input(
                "batch plan",
                "the plan belongs to a different converter configuration",
            ));
        }
        let mut report = BatchConvertReport::default();
        for item in &plan.items {
            let output_path = match &item.status {
                BatchItemStatus::Planned { output_path } => output_path.clone(),
                BatchItemStatus::Skipped { .. } | BatchItemStatus::Failed { .. } => {
                    report.push(item.status.clone());
                    on_item(report.items.last().expect("just recorded item"));
                    continue;
                }
                _ => {
                    report.push(BatchItemStatus::Failed {
                        error: "item was not prepared by the batch planner".into(),
                    });
                    on_item(report.items.last().expect("just recorded item"));
                    continue;
                }
            };
            if cancellation.is_cancelled() {
                report.push(BatchItemStatus::Cancelled);
                on_item(report.items.last().expect("just recorded item"));
                continue;
            }
            if self.config.dry_run {
                report.push(BatchItemStatus::Planned { output_path });
                on_item(report.items.last().expect("just recorded item"));
                continue;
            }
            let result = match self.convert_item(item, &output_path, &cancellation) {
                Ok(provenance_path) => BatchItemStatus::Completed {
                    output_path,
                    provenance_path,
                },
                Err(ViewerError::Cancelled) => BatchItemStatus::Cancelled,
                Err(error) => BatchItemStatus::Failed {
                    error: error.to_string(),
                },
            };
            on_item(&result);
            report.push(result);
        }
        Ok(report)
    }

    fn plan_item(&self, input: &Path, index: usize) -> Result<BatchConvertItem> {
        let mut item = BatchConvertItem {
            input_path: input.to_path_buf(),
            output_path: None,
            source_format: None,
            source_dimensions: None,
            status: BatchItemStatus::Pending,
        };
        let Some(format) = MediaFormat::from_path(input) else {
            item.status = BatchItemStatus::Failed {
                error: "the input extension is not supported".into(),
            };
            return Ok(item);
        };
        item.source_format = Some(format);
        if !format.supports_native_decode() {
            item.status = BatchItemStatus::Failed {
                error: format!(
                    "native {} decoding is unavailable",
                    format.canonical_extension()
                ),
            };
            return Ok(item);
        }
        let dimensions = ImageReader::open(input)
            .and_then(ImageReader::with_guessed_format)
            .map_err(|error| ViewerError::io(format!("opening {}", input.display()), error))?
            .into_dimensions()
            .ok()
            .map(|(width, height)| ImageDimensions { width, height });
        item.source_dimensions = dimensions;
        let output_name = self.render_output_name(input, index, dimensions)?;
        let mut output = self.config.output_directory.join(output_name);
        validate_relative_output(&output, &self.config.output_directory)?;
        if self.config.overwrite == OverwritePolicy::Rename {
            output = available_renamed_path(output);
        }
        if output.exists() {
            match self.config.overwrite {
                OverwritePolicy::Error => {
                    item.status = BatchItemStatus::Failed {
                        error: format!("{} already exists", output.display()),
                    };
                    item.output_path = Some(output);
                    return Ok(item);
                }
                OverwritePolicy::Skip => {
                    item.status = BatchItemStatus::Skipped {
                        reason: "the output already exists".into(),
                    };
                    item.output_path = Some(output);
                    return Ok(item);
                }
                OverwritePolicy::Replace | OverwritePolicy::Rename => {}
            }
        }
        item.status = BatchItemStatus::Planned {
            output_path: output.clone(),
        };
        item.output_path = Some(output);
        Ok(item)
    }

    fn render_output_name(
        &self,
        input: &Path,
        index: usize,
        dimensions: Option<ImageDimensions>,
    ) -> Result<PathBuf> {
        let name = input
            .file_stem()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
            .unwrap_or("image");
        let source_extension = input
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        let mut output_name = self.config.naming_template.clone();
        for (placeholder, value) in [
            ("{name}", name.to_string()),
            ("{index}", index.to_string()),
            ("{ext}", source_extension.into()),
            (
                "{format}",
                self.config.encoder.format.canonical_extension().into(),
            ),
            (
                "{width}",
                dimensions
                    .map(|value| value.width.to_string())
                    .unwrap_or_default(),
            ),
            (
                "{height}",
                dimensions
                    .map(|value| value.height.to_string())
                    .unwrap_or_default(),
            ),
        ] {
            output_name = output_name.replace(placeholder, &value);
        }
        if output_name.contains('{') || output_name.contains('}') {
            return Err(ViewerError::invalid_input(
                "output naming template",
                "the template contains an unknown placeholder",
            ));
        }
        let output_name = PathBuf::from(output_name);
        let output_name = match output_name.extension() {
            Some(_) => output_name,
            None => output_name.with_extension(self.config.encoder.format.canonical_extension()),
        };
        if MediaFormat::from_path(&output_name) != Some(self.config.encoder.format) {
            return Err(ViewerError::invalid_input(
                "output naming template",
                "the output extension must match the selected encoder",
            ));
        }
        Ok(output_name)
    }

    fn convert_item(
        &self,
        item: &BatchConvertItem,
        output: &Path,
        cancellation: &CancellationToken,
    ) -> Result<Option<PathBuf>> {
        if cancellation.is_cancelled() {
            return Err(ViewerError::Cancelled);
        }
        let provenance = if self.config.preserve_provenance {
            let sidecar = ProvenanceRecord::sidecar_path(&item.input_path);
            sidecar
                .exists()
                .then(|| ProvenanceRecord::read_sidecar(&item.input_path))
                .transpose()?
        } else {
            None
        };
        let decoded = image::open(&item.input_path)?;
        if cancellation.is_cancelled() {
            return Err(ViewerError::Cancelled);
        }
        let converted = match self.config.resize {
            Some(resize) => resize.apply(&decoded)?,
            None => decoded,
        };
        let bytes = encode_image(&converted, &self.config.encoder)?;
        if cancellation.is_cancelled() {
            return Err(ViewerError::Cancelled);
        }
        if output.exists() {
            match self.config.overwrite {
                OverwritePolicy::Error => {
                    return Err(ViewerError::Batch(format!(
                        "{} already exists",
                        output.display()
                    )))
                }
                OverwritePolicy::Skip => {
                    return Err(ViewerError::Batch(format!(
                        "{} appeared after planning",
                        output.display()
                    )))
                }
                OverwritePolicy::Replace | OverwritePolicy::Rename => {}
            }
        }
        write_atomic(
            output,
            &bytes,
            self.config.overwrite == OverwritePolicy::Replace,
        )?;
        let provenance_path = provenance
            .as_ref()
            .map(|record| record.write_sidecar(output))
            .transpose()?;
        Ok(provenance_path)
    }
}

fn scale_dimension(value: u32, scale: f32) -> u32 {
    (value as f32 * scale).round().clamp(1.0, u32::MAX as f32) as u32
}

fn validate_relative_output(output: &Path, root: &Path) -> Result<()> {
    let relative = output.strip_prefix(root).map_err(|_| {
        ViewerError::invalid_input(
            "output path",
            "the path must stay inside the output directory",
        )
    })?;
    if relative.as_os_str().is_empty()
        || relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
    {
        return Err(ViewerError::invalid_input(
            "output path",
            "the naming template must produce a relative path without parent components",
        ));
    }
    Ok(())
}

fn available_renamed_path(original: PathBuf) -> PathBuf {
    if !original.exists() {
        return original;
    }
    let parent = original.parent().unwrap_or_else(|| Path::new("."));
    let stem = original
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("image");
    let extension = original
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();
    for index in 1..100_000 {
        let candidate = parent.join(format!("{stem}_{index}.{extension}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    parent.join(format!("{stem}_{}.{}", Uuid::new_v4(), extension))
}

fn write_atomic(path: &Path, bytes: &[u8], replace: bool) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| ViewerError::io(format!("creating {}", parent.display()), error))?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("converted-image");
    let temporary = path.with_file_name(format!(".{file_name}.{}.tmp", Uuid::new_v4()));
    let result = (|| -> Result<()> {
        fs::write(&temporary, bytes)
            .map_err(|error| ViewerError::io(format!("writing {}", temporary.display()), error))?;
        if replace && path.exists() {
            fs::remove_file(path)
                .map_err(|error| ViewerError::io(format!("replacing {}", path.display()), error))?;
        }
        fs::rename(&temporary, path)
            .map_err(|error| ViewerError::io(format!("committing {}", path.display()), error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use std::fs;

    use image::{DynamicImage, Rgba, RgbaImage};
    use meais_chat_engine::CancellationToken;

    use super::{BatchConverter, BatchItemStatus, OverwritePolicy, ResizeMode, ResizeOptions};
    use crate::formats::{EncodeOptions, ImageDimensions, MediaFormat};

    fn save_input(path: &std::path::Path, width: u32, height: u32) {
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            width,
            height,
            Rgba([20, 40, 60, 255]),
        ))
        .save(path)
        .expect("input image");
    }

    #[test]
    fn dry_run_plans_names_without_writing() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("photo.png");
        save_input(&input, 8, 4);
        let mut config =
            super::BatchConvertConfig::new(directory.path().join("out"), MediaFormat::Webp);
        config.naming_template = "{name}-{index}-{width}x{height}".into();
        config.dry_run = true;
        let converter = BatchConverter::new(config).expect("converter");
        let plan = converter.plan(&[input]).expect("plan");
        assert_eq!(plan.planned_count(), 1);
        assert!(plan.items[0]
            .output_path
            .as_ref()
            .expect("output")
            .ends_with("photo-1-8x4.webp"));
        let report = converter
            .run(&plan, CancellationToken::new())
            .expect("dry run report");
        assert_eq!(report.completed, 0);
        assert!(!directory.path().join("out").exists());
    }

    #[test]
    fn converter_resizes_and_encodes_real_files() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("photo.png");
        save_input(&input, 8, 4);
        let output = directory.path().join("output");
        let mut config = super::BatchConvertConfig::new(&output, MediaFormat::Jpeg);
        config.encoder = EncodeOptions::new(MediaFormat::Jpeg);
        config.resize = Some(ResizeOptions::fit(Some(4), Some(4)));
        let converter = BatchConverter::new(config).expect("converter");
        let plan = converter.plan(&[input]).expect("plan");
        let report = converter
            .run(&plan, CancellationToken::new())
            .expect("report");
        assert_eq!(report.completed, 1);
        assert!(output.join("photo.jpg").is_file());
        let metadata = fs::metadata(output.join("photo.jpg")).expect("output metadata");
        assert!(metadata.len() > 0);
    }

    #[test]
    fn overwrite_skip_and_conflicts_are_visible_in_the_plan() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("photo.png");
        save_input(&input, 2, 2);
        let output = directory.path().join("out");
        fs::create_dir(&output).expect("output directory");
        fs::write(output.join("photo.webp"), b"existing").expect("existing output");
        let mut config = super::BatchConvertConfig::new(&output, MediaFormat::Webp);
        config.overwrite = OverwritePolicy::Skip;
        let converter = BatchConverter::new(config).expect("converter");
        let plan = converter.plan(&[input]).expect("plan");
        assert!(matches!(
            plan.items[0].status,
            BatchItemStatus::Skipped { .. }
        ));
        assert_eq!(plan.skipped_count(), 1);
    }

    #[test]
    fn cancellation_stops_remaining_items() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("photo.png");
        save_input(&input, 2, 2);
        let converter = BatchConverter::new(super::BatchConvertConfig::new(
            directory.path().join("out"),
            MediaFormat::Png,
        ))
        .expect("converter");
        let plan = converter.plan(&[input]).expect("plan");
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let report = converter.run(&plan, cancellation).expect("report");
        assert_eq!(report.cancelled, 1);
        assert!(!directory.path().join("out").exists());
    }

    #[test]
    fn resize_rules_preserve_fit_and_reject_invalid_modes() {
        let fit = ResizeOptions::fit(Some(100), Some(100));
        assert_eq!(
            fit.output_dimensions(ImageDimensions {
                width: 200,
                height: 100
            })
            .expect("fit dimensions"),
            ImageDimensions {
                width: 100,
                height: 50
            }
        );
        let fill = ResizeOptions {
            mode: ResizeMode::Fill,
            width: Some(100),
            height: None,
            only_downscale: false,
        };
        assert!(fill.validate().is_err());
    }

    #[test]
    fn templates_cannot_escape_the_output_directory() {
        let mut config = super::BatchConvertConfig::new("out", MediaFormat::Png);
        config.naming_template = "../{name}".into();
        let converter = BatchConverter::new(config).expect("converter");
        assert!(converter.plan(&["image.png".into()]).is_err());
    }
}
