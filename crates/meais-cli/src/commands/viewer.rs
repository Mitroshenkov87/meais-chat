use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_core::MeaisPaths;
use meais_viewer::browser::{FolderIndex, FolderScanOptions};
use meais_viewer::formats::MediaFormat;
use meais_viewer::{
    inspect_metadata, read_provenance_badge, BatchConvertConfig, BatchConverter, ClarityMediaKind,
    ClarityRequest, ClarityWorkerBridge, DynamicRange, EnlargeOutputFormat, EnlargeRequest,
    EnlargeScale, EnlargeWorkerBridge, Histogram, OverwritePolicy,
};
use serde_json::json;

use crate::output::emit;

#[derive(Debug, Args)]
pub struct ViewerArgs {
    #[command(subcommand)]
    command: ViewerCommand,
}

#[derive(Debug, Subcommand)]
enum ViewerCommand {
    Inspect {
        path: PathBuf,
        #[arg(long)]
        histogram: bool,
    },
    Batch {
        folder: PathBuf,
        output_directory: PathBuf,
        #[arg(long, default_value = "webp")]
        format: String,
        #[arg(long, default_value = "{name}")]
        naming_template: String,
        #[arg(long, default_value = "error")]
        overwrite: String,
        #[arg(long)]
        recursive: bool,
    },
    Enlarge {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "viewcraft-upscaler")]
        model_id: String,
        #[arg(long, default_value = "4")]
        scale: u32,
        #[arg(long, default_value_t = 256)]
        tile_size: u32,
        #[arg(long)]
        face_enhance: bool,
    },
    Clarity {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "viewcraft-upscaler")]
        model_id: String,
        #[arg(long, default_value = "image")]
        media_kind: String,
        #[arg(long, default_value_t = 0.35)]
        denoise: f32,
        #[arg(long, default_value_t = 0.25)]
        deblock: f32,
        #[arg(long, default_value_t = 0.2)]
        sharpen: f32,
    },
}

pub async fn run(args: ViewerArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        ViewerCommand::Inspect { path, histogram } => {
            let metadata = inspect_metadata(&path).context("inspecting image metadata")?;
            let provenance = read_provenance_badge(&path).context("reading provenance badge")?;
            let histogram = histogram
                .then(|| {
                    image::open(&path)
                        .map(|image| Histogram::from_rgba_image(&image.into_rgba8()))
                        .context("decoding image histogram")
                })
                .transpose()?;
            let human = format!(
                "Path: {}\nFormat: {:?}\nSize: {} bytes\nDimensions: {}\nColor profile: {}\nEXIF fields: {}\nProvenance: {:?}\nHash: {:?}\nTrustworthy: {}",
                metadata.path.display(),
                metadata.format,
                metadata.file_size_bytes,
                metadata.dimensions.map(|value| format!("{} × {}", value.width, value.height)).unwrap_or_else(|| "unknown".into()),
                metadata.color.description.as_deref().unwrap_or("none"),
                metadata.exif.fields.len(),
                provenance.status,
                provenance.hash_status,
                provenance.is_trustworthy()
            );
            emit(
                json_output,
                "viewer inspect",
                json!({"metadata": metadata, "provenance": provenance, "histogram": histogram}),
                human,
            )
        }
        ViewerCommand::Batch {
            folder,
            output_directory,
            format,
            naming_template,
            overwrite,
            recursive,
        } => {
            let format = MediaFormat::from_extension(&format)
                .ok_or_else(|| anyhow::anyhow!("unknown output format `{format}`"))?;
            let index = FolderIndex::scan_with_options(
                &folder,
                FolderScanOptions {
                    recursive,
                    read_dimensions: true,
                    ..FolderScanOptions::default()
                },
            )
            .context("scanning batch folder")?;
            let mut config = BatchConvertConfig::new(output_directory, format);
            config.naming_template = naming_template;
            config.overwrite = parse_overwrite(&overwrite)?;
            config.dry_run = true;
            let converter =
                BatchConverter::new(config).context("validating batch configuration")?;
            let inputs = index
                .entries()
                .iter()
                .map(|entry| entry.path.clone())
                .collect::<Vec<_>>();
            let plan = converter
                .plan(&inputs)
                .context("building batch conversion plan")?;
            let human = format!(
                "Folder: {}\nInputs: {}\nPlanned: {}\nSkipped: {}\nOutput format: {}\nDry run: {}",
                folder.display(),
                plan.items.len(),
                plan.planned_count(),
                plan.skipped_count(),
                format.canonical_extension(),
                plan.is_dry_run()
            );
            emit(json_output, "viewer batch", plan, human)
        }
        ViewerCommand::Enlarge {
            input,
            output,
            model_id,
            scale,
            tile_size,
            face_enhance,
        } => {
            let scale = match scale {
                4 => EnlargeScale::X4,
                8 => EnlargeScale::X8,
                _ => anyhow::bail!("Enlarge scale must be 4 or 8"),
            };
            let output_format = enlarge_output_format(&output)?;
            let request = EnlargeRequest {
                model_id,
                input_path: input,
                output_path: output,
                scale,
                tile_size,
                face_enhance,
                output_format,
            };
            request.validate().context("validating Enlarge request")?;
            let bridge = EnlargeWorkerBridge::new(
                meais_core::worker::WorkerSpec::new("python3"),
                meais_core::gpu_lock::GpuLock::from_paths(paths),
            );
            let worker_request = bridge
                .worker_request(&request)
                .context("building Enlarge worker request")?;
            let human = format!(
                "Operation: {}\nInput: {}\nOutput: {}\nScale: {}×\nTile size: {}\nFace enhance: {}",
                worker_request.operation,
                request.input_path.display(),
                request.output_path.display(),
                request.scale.factor(),
                request.tile_size,
                request.face_enhance
            );
            emit(
                json_output,
                "viewer enlarge",
                json!({"request": request, "worker_request": worker_request}),
                human,
            )
        }
        ViewerCommand::Clarity {
            input,
            output,
            model_id,
            media_kind,
            denoise,
            deblock,
            sharpen,
        } => {
            let media_kind = match media_kind.trim().to_ascii_lowercase().as_str() {
                "image" => ClarityMediaKind::Image,
                "video" => ClarityMediaKind::Video,
                _ => anyhow::bail!("Clarity media kind must be image or video"),
            };
            let mut request = ClarityRequest::new(model_id, input, output, media_kind);
            request.dynamic_range = DynamicRange::Sdr;
            request.denoise_strength = denoise;
            request.deblock_strength = deblock;
            request.sharpen_strength = sharpen;
            request.validate().context("validating Clarity request")?;
            let bridge = ClarityWorkerBridge::new(
                meais_core::worker::WorkerSpec::new("python3"),
                meais_core::gpu_lock::GpuLock::from_paths(paths),
            );
            let worker_request = bridge
                .worker_request(&request)
                .context("building Clarity worker request")?;
            let human = format!(
                "Operation: {}\nInput: {}\nOutput: {}\nMedia: {:?}\nDynamic range: {:?}\nDenoise: {}\nDeblock: {}\nSharpen: {}\nGenerated detail: {}",
                worker_request.operation,
                request.input_path.display(),
                request.output_path.display(),
                request.media_kind,
                request.dynamic_range,
                request.denoise_strength,
                request.deblock_strength,
                request.sharpen_strength,
                request.generative_detail
            );
            emit(
                json_output,
                "viewer clarity",
                json!({"request": request, "worker_request": worker_request}),
                human,
            )
        }
    }
}

pub(crate) fn enlarge_output_format(path: &std::path::Path) -> Result<EnlargeOutputFormat> {
    match path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "webp" => Ok(EnlargeOutputFormat::Webp),
        "png" => Ok(EnlargeOutputFormat::Png),
        "avif" => Ok(EnlargeOutputFormat::Avif),
        "jpg" | "jpeg" => Ok(EnlargeOutputFormat::Jpeg),
        _ => anyhow::bail!("Enlarge output must end in .webp, .avif, .png, .jpg, or .jpeg"),
    }
}

fn parse_overwrite(value: &str) -> Result<OverwritePolicy> {
    match value.trim().to_ascii_lowercase().as_str() {
        "error" => Ok(OverwritePolicy::Error),
        "skip" => Ok(OverwritePolicy::Skip),
        "replace" => Ok(OverwritePolicy::Replace),
        "rename" => Ok(OverwritePolicy::Rename),
        _ => anyhow::bail!("overwrite must be error, skip, replace, or rename"),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::enlarge_output_format;
    use meais_viewer::EnlargeOutputFormat;

    #[test]
    fn enlarge_accepts_webp_and_existing_formats_case_insensitively() {
        for (name, expected) in [
            ("image.webp", EnlargeOutputFormat::Webp),
            ("image.WEBP", EnlargeOutputFormat::Webp),
            ("image.avif", EnlargeOutputFormat::Avif),
            ("image.png", EnlargeOutputFormat::Png),
            ("image.jpg", EnlargeOutputFormat::Jpeg),
            ("image.jpeg", EnlargeOutputFormat::Jpeg),
        ] {
            assert_eq!(
                enlarge_output_format(Path::new(name)).expect("supported format"),
                expected
            );
        }
        let error = enlarge_output_format(Path::new("image.bmp"))
            .expect_err("invalid extension")
            .to_string();
        assert!(error.contains(".webp") && error.contains(".avif") && error.contains(".png"));
    }
}
