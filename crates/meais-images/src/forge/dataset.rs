use std::collections::BTreeMap;
use std::fs;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use image::{DynamicImage, GenericImageView, ImageReader};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::{ImagesError, Result};

pub const DATASET_SCHEMA: &str = "meais-forge-dataset/1";
pub const MIN_IMAGE_SIDE: u32 = 512;
const BLUR_VARIANCE_THRESHOLD: f32 = 18.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetMode {
    Simple,
    Expert,
}

impl DatasetMode {
    pub fn photo_range(self) -> RangeInclusive<usize> {
        match self {
            Self::Simple => 10..=500,
            Self::Expert => 5..=500,
        }
    }

    pub fn validate_count(self, count: usize) -> Result<()> {
        let range = self.photo_range();
        if range.contains(&count) {
            Ok(())
        } else {
            Err(ImagesError::DatasetSize {
                min: *range.start(),
                max: *range.end(),
                actual: count,
            })
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TechnicalIssue {
    TooSmall,
    Blurry,
    CollageSuspect,
    DuplicateHash,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetEntry {
    pub path: PathBuf,
    pub relative_path: PathBuf,
    pub sha256: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub technical_issues: Vec<TechnicalIssue>,
}

impl DatasetEntry {
    pub fn has_issue(&self, issue: TechnicalIssue) -> bool {
        self.technical_issues.contains(&issue)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub schema: String,
    pub root: PathBuf,
    pub mode: DatasetMode,
    pub created_at: DateTime<Utc>,
    pub entries: Vec<DatasetEntry>,
}

impl DatasetManifest {
    pub(crate) fn empty(mode: DatasetMode) -> Self {
        Self {
            schema: DATASET_SCHEMA.into(),
            root: PathBuf::new(),
            mode,
            created_at: Utc::now(),
            entries: Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema != DATASET_SCHEMA {
            return Err(ImagesError::invalid_input(
                "dataset manifest",
                format!("unsupported schema `{}`", self.schema),
            ));
        }
        self.mode.validate_count(self.entries.len())?;
        for entry in &self.entries {
            if entry.path.as_os_str().is_empty()
                || entry.relative_path.as_os_str().is_empty()
                || entry.width == 0
                || entry.height == 0
            {
                return Err(ImagesError::invalid_input(
                    "dataset entry",
                    "paths and dimensions must be populated",
                ));
            }
            if entry.sha256.len() != 64
                || !entry.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(ImagesError::invalid_input(
                    "dataset entry",
                    "the SHA-256 digest must contain 64 hexadecimal characters",
                ));
            }
        }
        Ok(())
    }

    pub fn training_images(&self) -> impl Iterator<Item = &Path> {
        self.entries.iter().map(|entry| entry.path.as_path())
    }

    pub fn entries_with_issues(&self) -> impl Iterator<Item = &DatasetEntry> {
        self.entries
            .iter()
            .filter(|entry| !entry.technical_issues.is_empty())
    }

    pub fn issue_count(&self, issue: TechnicalIssue) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.has_issue(issue))
            .count()
    }
}

pub fn scan_dataset(root: impl AsRef<Path>, mode: DatasetMode) -> Result<DatasetManifest> {
    let root = root.as_ref();
    let metadata = fs::metadata(root)
        .map_err(|error| ImagesError::io(format!("reading {}", root.display()), error))?;
    if !metadata.is_dir() {
        return Err(ImagesError::invalid_input(
            "dataset",
            "the dataset root must be a directory",
        ));
    }

    let mut entries = Vec::new();
    let mut hashes = BTreeMap::<String, PathBuf>::new();
    for item in WalkDir::new(root).follow_links(false).sort_by_file_name() {
        let item = item?;
        if !item.file_type().is_file() || !is_supported_image(item.path()) {
            continue;
        }
        let path = item.path().to_path_buf();
        let bytes = fs::read(&path)
            .map_err(|error| ImagesError::io(format!("reading {}", path.display()), error))?;
        let sha256 = hex::encode(Sha256::digest(&bytes));
        let is_avif = path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| value.eq_ignore_ascii_case("avif"));
        let (width, height, mut technical_issues) = if is_avif {
            inspect_avif(&path, &bytes)?
        } else {
            let reader = ImageReader::open(&path)
                .map_err(|error| ImagesError::io(format!("opening {}", path.display()), error))?
                .with_guessed_format()?;
            let (width, height) = reader.into_dimensions()?;
            let decoded = image::open(&path)?;
            let issues = technical_issues(&decoded);
            (width, height, issues)
        };
        if hashes.insert(sha256.clone(), path.clone()).is_some() {
            technical_issues.push(TechnicalIssue::DuplicateHash);
        }
        entries.push(DatasetEntry {
            relative_path: path.strip_prefix(root).unwrap_or(&path).to_path_buf(),
            path,
            sha256,
            width,
            height,
            technical_issues,
        });
    }
    entries.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    let manifest = DatasetManifest {
        schema: DATASET_SCHEMA.into(),
        root: root.to_path_buf(),
        mode,
        created_at: Utc::now(),
        entries,
    };
    manifest.validate()?;
    Ok(manifest)
}

pub(crate) fn is_supported_image(path: &Path) -> bool {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    matches!(
        extension.as_str(),
        "webp" | "jpg" | "jpeg" | "png" | "gif" | "bmp" | "tif" | "tiff" | "avif"
    )
}

fn inspect_avif(path: &Path, bytes: &[u8]) -> Result<(u32, u32, Vec<TechnicalIssue>)> {
    if let Ok(decoded) = image::open(path) {
        let issues = technical_issues(&decoded);
        return Ok((decoded.width(), decoded.height(), issues));
    }
    let (width, height) = avif_dimensions(bytes)?;
    let mut issues = Vec::new();
    if width.min(height) < MIN_IMAGE_SIDE {
        issues.push(TechnicalIssue::TooSmall);
    }
    Ok((width, height, issues))
}

fn avif_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let invalid = || {
        ImagesError::invalid_input(
            "AVIF dataset image",
            "the file is not a valid AVIF container with an ispe box",
        )
    };
    let brand_match = |slice: &[u8]| {
        slice
            .as_chunks::<4>()
            .0
            .iter()
            .any(|brand| brand == b"avif" || brand == b"avis")
    };
    let ftyp = find_bmff_box(bytes, b"ftyp").ok_or_else(invalid)?;
    if !ftyp.get(..4).is_some_and(&brand_match) && !brand_match(ftyp.get(8..).unwrap_or(&[])) {
        return Err(invalid());
    }
    let meta = find_bmff_box(bytes, b"meta").ok_or_else(invalid)?;
    let iprp = find_bmff_box(meta.get(4..).ok_or_else(invalid)?, b"iprp").ok_or_else(invalid)?;
    let ipco = find_bmff_box(iprp, b"ipco").ok_or_else(invalid)?;
    let ispe = find_bmff_box(ipco, b"ispe").ok_or_else(invalid)?;
    let ispe_payload = ispe.get(4..12).ok_or_else(invalid)?;
    let width = u32::from_be_bytes(ispe_payload[..4].try_into().map_err(|_| invalid())?);
    let height = u32::from_be_bytes(ispe_payload[4..].try_into().map_err(|_| invalid())?);
    if width == 0 || height == 0 {
        return Err(invalid());
    }
    Ok((width, height))
}

fn find_bmff_box<'a>(bytes: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    let mut position = 0_usize;
    while position.checked_add(8)? <= bytes.len() {
        let size32 = u32::from_be_bytes(bytes[position..position + 4].try_into().ok()?);
        let name: &[u8] = &bytes[position + 4..position + 8];
        let (header, size) = if size32 == 1 {
            let largesize =
                u64::from_be_bytes(bytes.get(position + 8..position + 16)?.try_into().ok()?);
            (16_usize, usize::try_from(largesize).ok()?)
        } else if size32 == 0 {
            (8_usize, bytes.len() - position)
        } else {
            (8_usize, size32 as usize)
        };
        let end = position.checked_add(size)?;
        if size < header || end > bytes.len() {
            return None;
        }
        if name == target {
            return Some(&bytes[position + header..end]);
        }
        position = end;
    }
    None
}

pub(crate) fn technical_issues(image: &DynamicImage) -> Vec<TechnicalIssue> {
    let mut issues = Vec::new();
    let (width, height) = image.dimensions();
    if width.min(height) < MIN_IMAGE_SIDE {
        issues.push(TechnicalIssue::TooSmall);
    }
    let analysis = resize_for_analysis(image, 256);
    if laplacian_variance(&analysis) < BLUR_VARIANCE_THRESHOLD {
        issues.push(TechnicalIssue::Blurry);
    }
    if has_collage_seams(&resize_for_analysis(image, 512)) {
        issues.push(TechnicalIssue::CollageSuspect);
    }
    issues
}

fn resize_for_analysis(image: &DynamicImage, max_side: u32) -> image::GrayImage {
    let (width, height) = image.dimensions();
    let longest = width.max(height).max(1);
    let scale = f64::from(max_side) / f64::from(longest);
    let target_width = if scale < 1.0 {
        ((f64::from(width) * scale).round() as u32).max(1)
    } else {
        width
    };
    let target_height = if scale < 1.0 {
        ((f64::from(height) * scale).round() as u32).max(1)
    } else {
        height
    };
    image
        .resize_exact(
            target_width,
            target_height,
            image::imageops::FilterType::Triangle,
        )
        .to_luma8()
}

fn laplacian_variance(image: &image::GrayImage) -> f32 {
    if image.width() < 3 || image.height() < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut sum_squared = 0.0_f64;
    let mut count = 0_u64;
    for y in 1..image.height() - 1 {
        for x in 1..image.width() - 1 {
            let center = i32::from(image.get_pixel(x, y)[0]);
            let laplacian = 4 * center
                - i32::from(image.get_pixel(x - 1, y)[0])
                - i32::from(image.get_pixel(x + 1, y)[0])
                - i32::from(image.get_pixel(x, y - 1)[0])
                - i32::from(image.get_pixel(x, y + 1)[0]);
            let value = f64::from(laplacian);
            sum += value;
            sum_squared += value * value;
            count += 1;
        }
    }
    let count = count as f64;
    let mean = sum / count;
    (sum_squared / count - mean * mean) as f32
}

fn has_collage_seams(image: &image::GrayImage) -> bool {
    if image.width() < 16 || image.height() < 16 {
        return false;
    }
    let baseline = mean_neighbor_difference(image);
    if baseline <= 0.0 {
        return false;
    }
    let vertical_candidates = [0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75];
    let strongest_vertical = vertical_candidates
        .into_iter()
        .map(|fraction| {
            vertical_seam_difference(
                image,
                ((f64::from(image.width()) * fraction) as u32).clamp(1, image.width() - 1),
            )
        })
        .fold(0.0_f32, f32::max);
    let strongest_horizontal = vertical_candidates
        .into_iter()
        .map(|fraction| {
            horizontal_seam_difference(
                image,
                ((f64::from(image.height()) * fraction) as u32).clamp(1, image.height() - 1),
            )
        })
        .fold(0.0_f32, f32::max);
    let strongest = strongest_vertical.max(strongest_horizontal);
    strongest >= 24.0 && strongest >= baseline * 3.0
}

fn mean_neighbor_difference(image: &image::GrayImage) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for y in 0..image.height() {
        for x in 1..image.width() {
            sum += pixel_difference(image, x, y, x - 1, y) as f64;
            count += 1;
        }
    }
    for y in 1..image.height() {
        for x in 0..image.width() {
            sum += pixel_difference(image, x, y, x, y - 1) as f64;
            count += 1;
        }
    }
    (sum / count.max(1) as f64) as f32
}

fn vertical_seam_difference(image: &image::GrayImage, x: u32) -> f32 {
    let sum: u64 = (0..image.height())
        .map(|y| u64::from(pixel_difference(image, x, y, x - 1, y)))
        .sum();
    (sum as f64 / f64::from(image.height())) as f32
}

fn horizontal_seam_difference(image: &image::GrayImage, y: u32) -> f32 {
    let sum: u64 = (0..image.width())
        .map(|x| u64::from(pixel_difference(image, x, y, x, y - 1)))
        .sum();
    (sum as f64 / f64::from(image.width())) as f32
}

fn pixel_difference(
    image: &image::GrayImage,
    left_x: u32,
    left_y: u32,
    right_x: u32,
    right_y: u32,
) -> u8 {
    image.get_pixel(left_x, left_y)[0].abs_diff(image.get_pixel(right_x, right_y)[0])
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use image::{DynamicImage, GrayImage, Luma, Rgba, RgbaImage};

    use super::{
        avif_dimensions, has_collage_seams, laplacian_variance, scan_dataset, technical_issues,
        DatasetMode, TechnicalIssue, MIN_IMAGE_SIDE,
    };

    #[test]
    fn mode_ranges_match_the_owner_defaults() {
        assert!(DatasetMode::Simple.validate_count(9).is_err());
        assert!(DatasetMode::Simple.validate_count(10).is_ok());
        assert!(DatasetMode::Expert.validate_count(5).is_ok());
        assert!(DatasetMode::Expert.validate_count(500).is_ok());
        assert!(DatasetMode::Expert.validate_count(501).is_err());
    }

    #[test]
    fn technical_checks_report_small_blurry_and_duplicate_images() {
        let image =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(128, 128, Rgba([120, 120, 120, 255])));
        let issues = technical_issues(&image);
        assert!(issues.contains(&TechnicalIssue::TooSmall));
        assert!(issues.contains(&TechnicalIssue::Blurry));
        assert_eq!(MIN_IMAGE_SIDE, 512);
    }

    #[test]
    fn scanner_keeps_every_photo_and_marks_duplicates() {
        let directory = tempfile::tempdir().expect("temporary directory");
        for index in 0..4 {
            let image = RgbaImage::from_fn(512, 512, |x, y| {
                Rgba([(x % 255) as u8, (y % 255) as u8, index * 20, 255])
            });
            image
                .save(directory.path().join(format!("{index}.png")))
                .expect("test image");
        }
        fs::copy(
            directory.path().join("0.png"),
            directory.path().join("duplicate.png"),
        )
        .expect("duplicate image");
        let manifest = scan_dataset(directory.path(), DatasetMode::Expert).expect("dataset scan");
        assert_eq!(manifest.entries.len(), 5);
        assert_eq!(manifest.training_images().count(), 5);
        assert_eq!(manifest.issue_count(TechnicalIssue::DuplicateHash), 1);
    }

    #[test]
    fn scanner_discovers_avif_images_alongside_png_jpeg_and_webp() {
        use image::codecs::avif::AvifEncoder;
        use image::ImageEncoder;

        let directory = tempfile::tempdir().expect("temporary directory");
        for (index, (size, name)) in [
            (512, "0.avif"),
            (128, "1.avif"),
            (128, "2.AVIF"),
            (128, "3.avif"),
            (128, "4.avif"),
        ]
        .into_iter()
        .enumerate()
        {
            let image = RgbaImage::from_fn(size, size, |x, y| {
                Rgba([
                    ((x + index as u32) % 251) as u8,
                    (y % 239) as u8,
                    (x ^ y) as u8,
                    255,
                ])
            });
            let mut encoded = Vec::new();
            AvifEncoder::new_with_speed_quality(&mut encoded, 10, 80)
                .write_image(image.as_raw(), size, size, image::ExtendedColorType::Rgba8)
                .expect("AVIF encoding");
            assert_eq!(
                avif_dimensions(&encoded).expect("AVIF dimensions"),
                (size, size)
            );
            fs::write(directory.path().join(name), encoded).expect("write AVIF");
        }
        RgbaImage::new(600, 600)
            .save(directory.path().join("extra.png"))
            .expect("PNG image");
        DynamicImage::ImageRgba8(RgbaImage::new(600, 600))
            .to_rgb8()
            .save(directory.path().join("extra.jpg"))
            .expect("JPEG image");
        RgbaImage::new(600, 600)
            .save(directory.path().join("extra.webp"))
            .expect("WebP image");
        fs::write(directory.path().join("notes.txt"), b"not an image").expect("text file");

        let manifest = scan_dataset(directory.path(), DatasetMode::Expert).expect("dataset scan");
        assert_eq!(manifest.entries.len(), 8);
        let avif_entries: Vec<_> = manifest
            .entries
            .iter()
            .filter(|entry| {
                entry
                    .relative_path
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|value| value.eq_ignore_ascii_case("avif"))
            })
            .collect();
        assert_eq!(avif_entries.len(), 5);
        let large = avif_entries
            .iter()
            .find(|entry| entry.relative_path == Path::new("0.avif"))
            .copied()
            .expect("large AVIF entry");
        for entry in avif_entries
            .iter()
            .filter(|entry| entry.relative_path != Path::new("0.avif"))
        {
            assert!(entry.has_issue(TechnicalIssue::TooSmall));
        }
        assert_eq!((large.width, large.height), (512, 512));
        assert!(!large.has_issue(TechnicalIssue::TooSmall));
        assert_eq!(large.sha256.len(), 64);
    }

    #[test]
    fn flat_images_have_zero_laplacian_variance() {
        let image = GrayImage::from_pixel(16, 16, Luma([100]));
        assert_eq!(laplacian_variance(&image), 0.0);
        assert!(!has_collage_seams(&image));
    }
}
