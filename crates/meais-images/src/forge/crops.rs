use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use image::codecs::webp::WebPEncoder;
use image::{DynamicImage, ExtendedColorType, GenericImageView, ImageEncoder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::forge::dataset::{is_supported_image, technical_issues, TechnicalIssue, MIN_IMAGE_SIDE};
use crate::{ImagesError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CropKind {
    Face,
    FullFigure,
    Whole,
}

impl CropKind {
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Face => "face",
            Self::FullFigure => "figure",
            Self::Whole => "whole",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImportedPhoto {
    pub source: PathBuf,
    pub image_id: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebPInfo {
    pub width: u32,
    pub height: u32,
    pub animated: bool,
    pub complete: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaceHint {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl FaceHint {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PhotoSource {
    pub path: PathBuf,
    pub face: Option<FaceHint>,
}

impl From<PathBuf> for PhotoSource {
    fn from(path: PathBuf) -> Self {
        Self { path, face: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreparedFormat {
    Webp,
    Jpeg,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedCrop {
    pub image_id: String,
    pub crop: CropKind,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub format: PreparedFormat,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedPhoto {
    pub source: PathBuf,
    pub image_id: String,
    pub technical_issues: Vec<TechnicalIssue>,
    pub crops: Vec<PreparedCrop>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedPhoto {
    pub source: PathBuf,
    pub reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepareReport {
    pub imported: usize,
    pub prepared: usize,
    pub files: Vec<PathBuf>,
    pub photos: Vec<PreparedPhoto>,
    pub skipped: Vec<SkippedPhoto>,
}

#[derive(Debug, Clone, Copy)]
struct Rect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

pub fn image_id(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))[..12].to_owned()
}

pub fn import_photo(path: impl AsRef<Path>) -> Result<ImportedPhoto> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| ImagesError::io(format!("reading {}", path.display()), error))?;
    Ok(ImportedPhoto {
        source: path.to_path_buf(),
        image_id: image_id(&bytes),
        bytes,
    })
}

pub fn prepared_path(
    root: impl AsRef<Path>,
    image_id: &str,
    crop: CropKind,
    webp: bool,
) -> PathBuf {
    let extension = if webp { "webp" } else { "jpg" };
    root.as_ref()
        .join(format!("{image_id}-{}.{extension}", crop.suffix()))
}

pub fn probe_webp(bytes: &[u8]) -> Result<WebPInfo> {
    if bytes.len() < 20 || !bytes.starts_with(b"RIFF") || &bytes[8..12] != b"WEBP" {
        return Err(ImagesError::invalid_input(
            "WebP probe",
            "invalid or unsupported WebP container",
        ));
    }
    let declared = u32::from_le_bytes(
        bytes[4..8]
            .try_into()
            .map_err(|_| ImagesError::invalid_input("WebP probe", "invalid RIFF length"))?,
    ) as usize;
    let complete = declared
        .checked_add(8)
        .is_some_and(|end| end <= bytes.len());
    let end = declared
        .checked_add(8)
        .filter(|end| *end <= bytes.len())
        .unwrap_or(bytes.len());
    let mut position = 12_usize;
    let mut dimensions = None;
    let mut animated = false;
    let mut image_chunk = false;
    while position + 8 <= end {
        let name = &bytes[position..position + 4];
        let length = u32::from_le_bytes(
            bytes[position + 4..position + 8]
                .try_into()
                .map_err(|_| ImagesError::invalid_input("WebP probe", "invalid chunk length"))?,
        ) as usize;
        let payload_start = position + 8;
        let Some(payload_end) = payload_start.checked_add(length) else {
            break;
        };
        if payload_end > end {
            break;
        }
        let payload = &bytes[payload_start..payload_end];
        match name {
            b"VP8X" if payload.len() >= 10 => {
                animated |= payload[0] & 0x02 != 0;
                dimensions = Some((1 + read_u24(&payload[4..7]), 1 + read_u24(&payload[7..10])));
            }
            b"ANIM" | b"ANMF" => animated = true,
            b"VP8L" => {
                image_chunk = true;
                if dimensions.is_none() {
                    dimensions = vp8l_dimensions(payload);
                }
            }
            b"VP8 " => {
                image_chunk = true;
                if dimensions.is_none() {
                    dimensions = vp8_dimensions(payload);
                }
            }
            _ => {}
        }
        position = payload_end + (length % 2);
    }
    let (width, height) = dimensions.ok_or_else(|| {
        ImagesError::invalid_input("WebP probe", "the WebP dimensions are unavailable")
    })?;
    if width == 0 || height == 0 {
        return Err(ImagesError::invalid_input(
            "WebP probe",
            "the WebP dimensions must be positive",
        ));
    }
    Ok(WebPInfo {
        width,
        height,
        animated,
        complete: complete && image_chunk && position == end,
    })
}

pub fn prepare_dataset(
    sources: &[PathBuf],
    output_dir: impl AsRef<Path>,
    crops: &[CropKind],
) -> Result<PrepareReport> {
    let sources: Vec<PhotoSource> = sources.iter().cloned().map(PhotoSource::from).collect();
    prepare_dataset_with_hints(&sources, output_dir, crops)
}

pub fn prepare_dataset_with_hints(
    sources: &[PhotoSource],
    output_dir: impl AsRef<Path>,
    crops: &[CropKind],
) -> Result<PrepareReport> {
    if sources.is_empty() {
        return Err(ImagesError::invalid_input(
            "dataset preparation",
            "at least one source photo is required",
        ));
    }
    if crops.is_empty() {
        return Err(ImagesError::invalid_input(
            "dataset preparation",
            "at least one crop kind is required",
        ));
    }
    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir)
        .map_err(|error| ImagesError::io(format!("creating {}", output_dir.display()), error))?;
    let mut report = PrepareReport::default();
    let mut hashes = BTreeMap::<String, PathBuf>::new();
    for source in sources {
        let result = prepare_one(source, output_dir, crops, &mut hashes);
        match result {
            Ok(photo) => {
                report.imported += 1;
                report.prepared += photo.crops.len();
                report
                    .files
                    .extend(photo.crops.iter().map(|crop| crop.path.clone()));
                report.photos.push(photo);
            }
            Err(error) => report.skipped.push(SkippedPhoto {
                source: source.path.clone(),
                reason: error.to_string(),
            }),
        }
    }
    Ok(report)
}

fn prepare_one(
    source: &PhotoSource,
    output_dir: &Path,
    crops: &[CropKind],
    hashes: &mut BTreeMap<String, PathBuf>,
) -> Result<PreparedPhoto> {
    let imported = import_photo(&source.path)?;
    let decoded = image::load_from_memory(&imported.bytes)?;
    let mut issues = technical_issues(&decoded);
    let digest = hex::encode(Sha256::digest(&imported.bytes));
    if hashes.insert(digest, imported.source.clone()).is_some() {
        issues.push(TechnicalIssue::DuplicateHash);
    }
    let figure = figure_rect(&decoded);
    let face = source
        .face
        .map(|hint| padded_face_rect(hint, decoded.dimensions()));
    let mut prepared = Vec::new();
    for crop in crops {
        let rect = match crop {
            CropKind::Whole => Rect {
                x: 0,
                y: 0,
                width: decoded.width(),
                height: decoded.height(),
            },
            CropKind::FullFigure => figure,
            CropKind::Face => face.unwrap_or_else(|| fallback_face_rect(figure)),
        };
        let image = normalize_crop(&decoded, rect);
        let (bytes, format) = encode_normalized(&image)?;
        let path = prepared_path(
            output_dir,
            &imported.image_id,
            *crop,
            format == PreparedFormat::Webp,
        );
        atomic_write(&path, &bytes)?;
        prepared.push(PreparedCrop {
            image_id: imported.image_id.clone(),
            crop: *crop,
            path,
            width: image.width(),
            height: image.height(),
            format,
        });
    }
    Ok(PreparedPhoto {
        source: imported.source,
        image_id: imported.image_id,
        technical_issues: issues,
        crops: prepared,
    })
}

fn figure_rect(image: &DynamicImage) -> Rect {
    let rgba = image.to_rgba8();
    let (width, height) = rgba.dimensions();
    let mut background = [0_u64; 3];
    let mut samples = 0_u64;
    for (x, y) in border_pixels(width, height) {
        let pixel = rgba.get_pixel(x, y).0;
        for channel in 0..3 {
            background[channel] += u64::from(pixel[channel]);
        }
        samples += 1;
    }
    let background = background.map(|total| (total / samples.max(1)) as i32);
    let mut left = width;
    let mut top = height;
    let mut right = 0;
    let mut bottom = 0;
    let mut found = false;
    for (x, y, pixel) in rgba.enumerate_pixels() {
        let difference = (0..3)
            .map(|channel| i32::from(pixel[channel]).abs_diff(background[channel]))
            .max()
            .unwrap_or(0);
        if difference >= 28 || pixel[3] < 240 {
            found = true;
            left = left.min(x);
            top = top.min(y);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    let subject = if found {
        Rect {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        }
    } else {
        Rect {
            x: 0,
            y: 0,
            width,
            height,
        }
    };
    pad_rect(subject, 0.08, (width, height))
}

fn border_pixels(width: u32, height: u32) -> impl Iterator<Item = (u32, u32)> {
    let top_bottom = (0..width).flat_map(move |x| {
        let bottom_y = height.saturating_sub(1);
        [Some((x, 0)), (height > 1).then_some((x, bottom_y))]
            .into_iter()
            .flatten()
    });
    let sides = (1..height.saturating_sub(1)).flat_map(move |y| {
        let right_x = width.saturating_sub(1);
        [Some((0, y)), (width > 1).then_some((right_x, y))]
            .into_iter()
            .flatten()
    });
    top_bottom.chain(sides)
}

fn padded_face_rect(hint: FaceHint, dimensions: (u32, u32)) -> Rect {
    pad_rect(
        Rect {
            x: hint.x,
            y: hint.y,
            width: hint.width.max(1),
            height: hint.height.max(1),
        },
        0.6,
        dimensions,
    )
}

fn fallback_face_rect(figure: Rect) -> Rect {
    let width = ((f64::from(figure.width) * 0.60).round() as u32)
        .max(1)
        .min(figure.width);
    let height = ((f64::from(figure.height) * 0.35).round() as u32)
        .max(1)
        .min(figure.height);
    Rect {
        x: figure.x + (figure.width - width) / 2,
        y: figure.y,
        width,
        height,
    }
}

fn pad_rect(rect: Rect, fraction: f64, dimensions: (u32, u32)) -> Rect {
    let (image_width, image_height) = dimensions;
    let pad_x = (f64::from(rect.width) * fraction / 2.0).ceil() as u32;
    let pad_y = (f64::from(rect.height) * fraction / 2.0).ceil() as u32;
    let left = rect.x.saturating_sub(pad_x).min(image_width - 1);
    let top = rect.y.saturating_sub(pad_y).min(image_height - 1);
    let right = rect
        .x
        .saturating_add(rect.width)
        .saturating_add(pad_x)
        .min(image_width);
    let bottom = rect
        .y
        .saturating_add(rect.height)
        .saturating_add(pad_y)
        .min(image_height);
    Rect {
        x: left,
        y: top,
        width: (right - left).max(1),
        height: (bottom - top).max(1),
    }
}

fn normalize_crop(image: &DynamicImage, rect: Rect) -> DynamicImage {
    let cropped = image.crop_imm(rect.x, rect.y, rect.width, rect.height);
    let short_side = cropped.width().min(cropped.height());
    if short_side >= MIN_IMAGE_SIDE {
        return cropped;
    }
    let scale = f64::from(MIN_IMAGE_SIDE) / f64::from(short_side.max(1));
    let width = ((f64::from(cropped.width()) * scale).round() as u32).max(1);
    let height = ((f64::from(cropped.height()) * scale).round() as u32).max(1);
    cropped.resize_exact(width, height, image::imageops::FilterType::Lanczos3)
}

fn encode_normalized(image: &DynamicImage) -> Result<(Vec<u8>, PreparedFormat)> {
    let pixels = image.to_rgba8();
    let mut webp = Vec::new();
    match WebPEncoder::new_lossless(&mut webp).write_image(
        pixels.as_raw(),
        pixels.width(),
        pixels.height(),
        ExtendedColorType::Rgba8,
    ) {
        Ok(()) => Ok((webp, PreparedFormat::Webp)),
        Err(_) => {
            let pixels = image.to_rgb8();
            let mut jpeg = Vec::new();
            JpegEncoder::new_with_quality(&mut jpeg, 95).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgb8,
            )?;
            Ok((jpeg, PreparedFormat::Jpeg))
        }
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let file_name = path
        .file_name()
        .unwrap_or_else(|| "prepared-image".as_ref())
        .to_string_lossy();
    let temporary = path.with_file_name(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()));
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
        fs::rename(&temporary, path)
            .map_err(|error| ImagesError::io(format!("publishing {}", path.display()), error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

fn vp8l_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.len() < 5 || payload[0] != 0x2f {
        return None;
    }
    let bits = u32::from_le_bytes(payload[1..5].try_into().ok()?);
    Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1))
}

fn vp8_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.len() < 10 || payload[3..6] != [0x9d, 0x01, 0x2a] {
        return None;
    }
    let width = u16::from_le_bytes(payload[6..8].try_into().ok()?) & 0x3fff;
    let height = u16::from_le_bytes(payload[8..10].try_into().ok()?) & 0x3fff;
    Some((u32::from(width), u32::from(height)))
}

fn read_u24(bytes: &[u8]) -> u32 {
    u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16)
}

pub fn dataset_sources(root: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    let root = root.as_ref();
    let mut sources = Vec::new();
    for entry in WalkDir::new(root).follow_links(false).sort_by_file_name() {
        let entry = entry?;
        if entry.file_type().is_file() && is_supported_image(entry.path()) {
            sources.push(entry.into_path());
        }
    }
    Ok(sources)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use image::{DynamicImage, Rgba, RgbaImage};

    use super::{
        dataset_sources, image_id, prepare_dataset, prepare_dataset_with_hints, prepared_path,
        probe_webp, CropKind, FaceHint, PhotoSource, PreparedFormat,
    };
    use crate::forge::dataset::TechnicalIssue;

    fn source_image() -> RgbaImage {
        RgbaImage::from_fn(320, 480, |x, y| {
            if (80..240).contains(&x) && (60..430).contains(&y) {
                Rgba([180, 90, 40, 255])
            } else {
                Rgba([10, 12, 14, 255])
            }
        })
    }

    #[test]
    fn ids_paths_and_webp_probe_match_the_dataset_layout() {
        let bytes = b"source photograph";
        assert_eq!(image_id(bytes).len(), 12);
        assert_eq!(
            prepared_path("prepared", "abcdef123456", CropKind::FullFigure, true),
            std::path::PathBuf::from("prepared/abcdef123456-figure.webp")
        );
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("source.webp");
        DynamicImage::ImageRgba8(source_image())
            .save(&path)
            .expect("source WebP");
        let info = probe_webp(&fs::read(path).expect("WebP bytes")).expect("WebP info");
        assert_eq!((info.width, info.height), (320, 480));
        assert!(info.complete);
        assert!(!info.animated);
    }

    #[test]
    fn preparation_emits_all_crops_without_a_detected_face() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.png");
        source_image().save(&source).expect("source image");
        let report = prepare_dataset(
            &[source],
            directory.path().join("prepared"),
            &[CropKind::Face, CropKind::FullFigure, CropKind::Whole],
        )
        .expect("prepared dataset");
        assert_eq!(report.imported, 1);
        assert_eq!(report.prepared, 3);
        assert!(report.skipped.is_empty());
        for file in &report.files {
            assert_eq!(
                file.extension().and_then(|value| value.to_str()),
                Some("webp")
            );
            let decoded = image::open(file).expect("prepared image");
            assert!(decoded.width().min(decoded.height()) >= 512);
        }
        let whole = report.photos[0]
            .crops
            .iter()
            .find(|crop| crop.crop == CropKind::Whole)
            .expect("whole crop");
        assert_eq!((whole.width, whole.height), (512, 768));
    }

    #[test]
    fn face_hints_are_optional_and_duplicates_are_reported() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.jpg");
        DynamicImage::ImageRgba8(source_image())
            .to_rgb8()
            .save(&source)
            .expect("source image");
        let report = prepare_dataset_with_hints(
            &[
                PhotoSource {
                    path: source.clone(),
                    face: Some(FaceHint::new(120, 80, 80, 90)),
                },
                PhotoSource::from(source),
            ],
            directory.path().join("prepared"),
            &[CropKind::Face],
        )
        .expect("prepared dataset");
        assert_eq!(report.photos.len(), 2);
        assert!(report.photos[1]
            .technical_issues
            .contains(&TechnicalIssue::DuplicateHash));
        assert!(report
            .photos
            .iter()
            .all(|photo| photo.crops[0].format == PreparedFormat::Webp));
    }

    #[test]
    fn dataset_sources_discovers_avif_and_skips_non_images() {
        let directory = tempfile::tempdir().expect("temporary directory");
        fs::write(directory.path().join("one.avif"), b"avif bytes").expect("write AVIF");
        fs::write(directory.path().join("two.AVIF"), b"avif bytes").expect("write AVIF");
        fs::write(directory.path().join("three.png"), b"png bytes").expect("write PNG");
        fs::write(directory.path().join("notes.txt"), b"text").expect("write text");
        let sources = dataset_sources(directory.path()).expect("dataset sources");
        assert_eq!(sources.len(), 3);
        assert!(sources.iter().any(|path| path.ends_with("one.avif")));
        assert!(sources.iter().any(|path| path.ends_with("two.AVIF")));
    }

    #[test]
    fn unreadable_sources_are_skipped_without_png_output() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("broken.jpg");
        fs::write(&source, b"not an image").expect("broken source");
        let report = prepare_dataset(
            &[source],
            directory.path().join("prepared"),
            &[CropKind::Whole],
        )
        .expect("preparation report");
        assert_eq!(report.imported, 0);
        assert_eq!(report.skipped.len(), 1);
        assert!(report.files.is_empty());
        assert!(!directory
            .path()
            .join("prepared")
            .join("broken.png")
            .exists());
    }

    #[test]
    fn vp8x_animation_flag_and_dimensions_are_read() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&30_u32.to_le_bytes());
        bytes.extend_from_slice(b"WEBPVP8X");
        bytes.extend_from_slice(&10_u32.to_le_bytes());
        bytes.extend_from_slice(&[2, 0, 0, 0, 15, 0, 0, 31, 0, 0]);
        bytes.extend_from_slice(b"VP8L");
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        let info = probe_webp(&bytes).expect("extended WebP");
        assert_eq!((info.width, info.height), (16, 32));
        assert!(info.animated);
        assert!(info.complete);
    }
}
