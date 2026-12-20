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
                || !entry
                    .sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit())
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
        let reader = ImageReader::open(&path)
            .map_err(|error| ImagesError::io(format!("opening {}", path.display()), error))?
            .with_guessed_format()?;
        let (width, height) = reader.into_dimensions()?;
        let decoded = image::open(&path)?;
        let mut technical_issues = technical_issues(&decoded);
        if hashes.insert(sha256.clone(), path.clone()).is_some() {
            technical_issues.push(TechnicalIssue::DuplicateHash);
        }
        entries.push(DatasetEntry {
            relative_path: path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_path_buf(),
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

fn is_supported_image(path: &Path) -> bool {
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

    use image::{DynamicImage, GrayImage, Luma, Rgba, RgbaImage};

    use super::{
        has_collage_seams, laplacian_variance, scan_dataset, technical_issues, DatasetMode,
        TechnicalIssue, MIN_IMAGE_SIDE,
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
        let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            128,
            128,
            Rgba([120, 120, 120, 255]),
        ));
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
    fn flat_images_have_zero_laplacian_variance() {
        let image = GrayImage::from_pixel(16, 16, Luma([100]));
        assert_eq!(laplacian_variance(&image), 0.0);
        assert!(!has_collage_seams(&image));
    }
}
