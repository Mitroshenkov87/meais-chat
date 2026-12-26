use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use directories::UserDirs;
use image::codecs::avif::AvifEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::webp::WebPEncoder;
use image::{DynamicImage, ExtendedColorType, ImageEncoder};
use meais_core::provenance::ProvenanceRecord;
use serde::{Deserialize, Serialize};

use crate::canvas::metadata::{embed_canvas_metadata, CanvasPictureMetadata};
use crate::canvas::spec::{CanvasJobSpec, OutputFormat};
use crate::policy::AdultContext;
use crate::{ImagesError, Result};

#[derive(Debug, Clone)]
pub struct CanvasOutputOptions {
    pub format: OutputFormat,
    pub jpeg_quality: u8,
    pub provenance: Option<ProvenanceRecord>,
    pub metadata: Option<CanvasPictureMetadata>,
}

impl Default for CanvasOutputOptions {
    fn default() -> Self {
        Self {
            format: OutputFormat::Webp,
            jpeg_quality: 90,
            provenance: None,
            metadata: None,
        }
    }
}

impl CanvasOutputOptions {
    pub fn for_job(job: &CanvasJobSpec) -> Self {
        Self {
            format: job.output_format,
            metadata: job.metadata.then(|| CanvasPictureMetadata::from_job(job)),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedCanvasOutput {
    pub image_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance_path: Option<PathBuf>,
}

pub fn save_canvas_image(
    image: &DynamicImage,
    path: impl AsRef<Path>,
    options: &CanvasOutputOptions,
) -> Result<SavedCanvasOutput> {
    let path = path.as_ref();
    let actual_format = OutputFormat::from_path(path)?;
    if actual_format != options.format {
        return Err(ImagesError::invalid_input(
            "output path",
            "the file extension must match the selected output format",
        ));
    }
    if !(1..=100).contains(&options.jpeg_quality) {
        return Err(ImagesError::invalid_input(
            "JPEG quality",
            "quality must be between one and one hundred",
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| ImagesError::io(format!("creating {}", parent.display()), error))?;
    }
    let encoded = encode_canvas_image(image, options.format, options.jpeg_quality)?;
    let encoded = match options.metadata.as_ref() {
        Some(metadata) => embed_canvas_metadata(&encoded, options.format, metadata)?,
        None => encoded,
    };
    atomic_write(path, &encoded)?;

    let provenance_path = options
        .provenance
        .as_ref()
        .map(|record| record.write_sidecar(path))
        .transpose()?;
    Ok(SavedCanvasOutput {
        image_path: path.to_path_buf(),
        provenance_path,
    })
}

pub fn save_canvas_job_image(
    image: &DynamicImage,
    path: impl AsRef<Path>,
    job: &CanvasJobSpec,
    options: &CanvasOutputOptions,
) -> Result<SavedCanvasOutput> {
    job.validate()?;
    let mut options = options.clone();
    options.format = job.output_format;
    if job.metadata && options.metadata.is_none() {
        options.metadata = Some(CanvasPictureMetadata::from_job(job));
    }
    save_canvas_image(image, path, &options)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .unwrap_or_else(|| "canvas-output".as_ref())
        .to_string_lossy();
    let temporary = parent.join(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| ImagesError::io(format!("creating {}", temporary.display()), error))?;
        file.write_all(bytes)
            .map_err(|error| ImagesError::io(format!("writing {}", temporary.display()), error))?;
        file.sync_all()
            .map_err(|error| ImagesError::io(format!("syncing {}", temporary.display()), error))?;
        drop(file);
        fs::rename(&temporary, path).map_err(|error| {
            ImagesError::io(
                format!("replacing {} with {}", path.display(), temporary.display()),
                error,
            )
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub fn encode_canvas_image(
    image: &DynamicImage,
    format: OutputFormat,
    jpeg_quality: u8,
) -> Result<Vec<u8>> {
    if !(1..=100).contains(&jpeg_quality) {
        return Err(ImagesError::invalid_input(
            "JPEG quality",
            "quality must be between one and one hundred",
        ));
    }
    let mut bytes = Vec::new();
    match format {
        OutputFormat::Webp => {
            let pixels = image.to_rgba8();
            WebPEncoder::new_lossless(&mut bytes).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgba8,
            )?;
        }
        OutputFormat::Jpeg => {
            let pixels = image.to_rgb8();
            JpegEncoder::new_with_quality(&mut bytes, jpeg_quality).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgb8,
            )?;
        }
        OutputFormat::Png => {
            let pixels = image.to_rgba8();
            PngEncoder::new(&mut bytes).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgba8,
            )?;
        }
        OutputFormat::Avif => {
            let pixels = image.to_rgba8();
            AvifEncoder::new_with_speed_quality(&mut bytes, 10, jpeg_quality).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgba8,
            )?;
        }
    }
    Ok(bytes)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdultOutputRouter {
    downloads_dir: PathBuf,
}

impl AdultOutputRouter {
    pub fn local() -> Result<Self> {
        let directories = UserDirs::new().ok_or_else(|| {
            ImagesError::invalid_input(
                "output directory",
                "the local user directories are unavailable",
            )
        })?;
        let downloads = directories
            .download_dir()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| directories.home_dir().join("Downloads"));
        Ok(Self::from_downloads_dir(downloads))
    }

    pub fn from_downloads_dir(downloads_dir: impl Into<PathBuf>) -> Self {
        Self {
            downloads_dir: downloads_dir.into(),
        }
    }

    pub fn downloads_dir(&self) -> &Path {
        &self.downloads_dir
    }

    pub fn adult_directory(&self) -> PathBuf {
        self.downloads_dir.join("MEAIS").join("MEAIS-Images-18+")
    }

    pub fn route(&self, file_name: &str) -> Result<PathBuf> {
        validate_file_name(file_name)?;
        Ok(self.adult_directory().join(file_name))
    }

    pub fn route_for_context(
        &self,
        context: AdultContext,
        standard_directory: &Path,
        file_name: &str,
    ) -> Result<PathBuf> {
        validate_file_name(file_name)?;
        match context {
            AdultContext::General => Ok(standard_directory.join(file_name)),
            AdultContext::Sexual => self.route(file_name),
        }
    }
}

fn validate_file_name(file_name: &str) -> Result<()> {
    let mut components = Path::new(file_name).components();
    let valid = !file_name.is_empty()
        && matches!(components.next(), Some(Component::Normal(_)))
        && components.next().is_none();
    if valid {
        Ok(())
    } else {
        Err(ImagesError::invalid_input(
            "output file name",
            "a plain file name without directory components is required",
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use image::{DynamicImage, Rgba, RgbaImage};
    use meais_core::mdl::LicenseInfo;
    use meais_core::provenance::{MediaKind, ProvenanceRecord};

    use super::{
        encode_canvas_image, save_canvas_image, save_canvas_job_image, AdultOutputRouter,
        CanvasOutputOptions,
    };
    use crate::canvas::metadata::{parse_canvas_metadata, CanvasPictureMetadata};
    use crate::canvas::spec::{CanvasJobSpec, OutputFormat};
    use crate::policy::AdultContext;

    fn sample_image() -> DynamicImage {
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(8, 8, Rgba([10, 20, 30, 255])))
    }

    #[test]
    fn encodes_webp_and_jpeg_and_explicit_png_and_avif() {
        let webp =
            encode_canvas_image(&sample_image(), OutputFormat::Webp, 90).expect("WebP encoding");
        assert_eq!(&webp[..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");

        let jpeg =
            encode_canvas_image(&sample_image(), OutputFormat::Jpeg, 90).expect("JPEG encoding");
        assert_eq!(&jpeg[..2], &[0xff, 0xd8]);

        let png =
            encode_canvas_image(&sample_image(), OutputFormat::Png, 90).expect("PNG encoding");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        let avif =
            encode_canvas_image(&sample_image(), OutputFormat::Avif, 90).expect("AVIF encoding");
        assert_eq!(&avif[4..12], b"ftypavif");
    }

    #[test]
    fn default_output_options_save_webp() {
        assert_eq!(CanvasOutputOptions::default().format, OutputFormat::Webp);
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("default.webp");
        let saved = save_canvas_image(&sample_image(), &path, &CanvasOutputOptions::default())
            .expect("default WebP save");
        let bytes = std::fs::read(saved.image_path).expect("read WebP output");
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WEBP");

        let explicit_png = directory.path().join("explicit.png");
        save_canvas_image(
            &sample_image(),
            &explicit_png,
            &CanvasOutputOptions {
                format: OutputFormat::Png,
                ..CanvasOutputOptions::default()
            },
        )
        .expect("explicit PNG save");
        let bytes = std::fs::read(explicit_png).expect("read PNG output");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn saves_an_optional_provenance_sidecar() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let provenance = ProvenanceRecord::new(
            "0.1.0",
            "images",
            MediaKind::Image,
            "z-image-turbo-fp8",
            "model-hash",
            "prompt-hash",
            BTreeMap::new(),
            BTreeMap::new(),
            LicenseInfo {
                spdx: "Apache-2.0".into(),
                name: None,
                url: None,
            },
        );
        let options = CanvasOutputOptions {
            provenance: Some(provenance),
            ..CanvasOutputOptions::default()
        };
        let path = directory.path().join("result.webp");
        let saved = save_canvas_image(&sample_image(), &path, &options).expect("saved image");
        assert!(saved.image_path.is_file());
        let sidecar = saved.provenance_path.expect("provenance sidecar");
        assert!(sidecar.is_file());
        ProvenanceRecord::read_sidecar(&path).expect("readable provenance");
    }

    #[test]
    fn job_metadata_flag_embeds_generation_parameters_atomically() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut job = CanvasJobSpec::new("a portrait");
        job.metadata = true;
        job.seed = 91;
        let path = directory.path().join("result.webp");
        save_canvas_job_image(
            &sample_image(),
            &path,
            &job,
            &CanvasOutputOptions::for_job(&job),
        )
        .expect("saved image");
        let bytes = std::fs::read(path).expect("output bytes");
        assert_eq!(
            parse_canvas_metadata(&bytes),
            Some(CanvasPictureMetadata::from_job(&job))
        );
    }

    #[test]
    fn adult_routing_stays_under_the_local_downloads_directory() {
        let router = AdultOutputRouter::from_downloads_dir("/local/Downloads");
        let adult = router
            .route_for_context(
                AdultContext::Sexual,
                std::path::Path::new("/output"),
                "a.webp",
            )
            .expect("adult route");
        assert_eq!(
            adult,
            std::path::Path::new("/local/Downloads/MEAIS/MEAIS-Images-18+/a.webp")
        );
        let general = router
            .route_for_context(
                AdultContext::General,
                std::path::Path::new("/output"),
                "a.webp",
            )
            .expect("general route");
        assert_eq!(general, std::path::Path::new("/output/a.webp"));
        assert!(router.route("../a.webp").is_err());
    }
}
