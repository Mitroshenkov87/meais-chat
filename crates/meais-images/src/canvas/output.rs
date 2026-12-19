use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};

use directories::UserDirs;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::webp::WebPEncoder;
use image::{DynamicImage, ExtendedColorType, ImageEncoder};
use meais_core::provenance::ProvenanceRecord;
use serde::{Deserialize, Serialize};

use crate::canvas::spec::OutputFormat;
use crate::policy::AdultContext;
use crate::{ImagesError, Result};

#[derive(Debug, Clone)]
pub struct CanvasOutputOptions {
    pub format: OutputFormat,
    pub jpeg_quality: u8,
    pub provenance: Option<ProvenanceRecord>,
}

impl Default for CanvasOutputOptions {
    fn default() -> Self {
        Self {
            format: OutputFormat::Webp,
            jpeg_quality: 90,
            provenance: None,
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
    let file = File::create(path)
        .map_err(|error| ImagesError::io(format!("creating {}", path.display()), error))?;
    let mut writer = BufWriter::new(file);
    match options.format {
        OutputFormat::Webp => {
            let pixels = image.to_rgba8();
            WebPEncoder::new_lossless(&mut writer).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgba8,
            )?;
        }
        OutputFormat::Jpeg => {
            let pixels = image.to_rgb8();
            JpegEncoder::new_with_quality(&mut writer, options.jpeg_quality).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgb8,
            )?;
        }
    }
    writer
        .flush()
        .map_err(|error| ImagesError::io(format!("flushing {}", path.display()), error))?;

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
        self.downloads_dir.join("MEAIS").join("ForgeCraft-18+")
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
        encode_canvas_image, save_canvas_image, AdultOutputRouter, CanvasOutputOptions,
    };
    use crate::canvas::spec::OutputFormat;
    use crate::policy::AdultContext;

    fn sample_image() -> DynamicImage {
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(8, 8, Rgba([10, 20, 30, 255])))
    }

    #[test]
    fn encodes_webp_and_jpeg() {
        let webp = encode_canvas_image(&sample_image(), OutputFormat::Webp, 90)
            .expect("WebP encoding");
        assert_eq!(&webp[..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");

        let jpeg = encode_canvas_image(&sample_image(), OutputFormat::Jpeg, 90)
            .expect("JPEG encoding");
        assert_eq!(&jpeg[..2], &[0xff, 0xd8]);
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
    fn adult_routing_stays_under_the_local_downloads_directory() {
        let router = AdultOutputRouter::from_downloads_dir("/local/Downloads");
        let adult = router
            .route_for_context(AdultContext::Sexual, std::path::Path::new("/output"), "a.webp")
            .expect("adult route");
        assert_eq!(
            adult,
            std::path::Path::new("/local/Downloads/MEAIS/ForgeCraft-18+/a.webp")
        );
        let general = router
            .route_for_context(AdultContext::General, std::path::Path::new("/output"), "a.webp")
            .expect("general route");
        assert_eq!(general, std::path::Path::new("/output/a.webp"));
        assert!(router.route("../a.webp").is_err());
    }
}
