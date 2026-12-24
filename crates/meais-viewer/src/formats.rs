use std::fs::File;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

use image::codecs::avif::AvifEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::webp::WebPEncoder;
use image::{DynamicImage, ExtendedColorType, ImageEncoder, ImageFormat};
use serde::{Deserialize, Serialize};

use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaFormat {
    Avif,
    Jxl,
    Webp,
    Png,
    Jpeg,
    Gif,
    Bmp,
    Tiff,
    Svg,
    Mp4,
    Mkv,
    Webm,
    Mov,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaClass {
    RasterImage,
    VectorImage,
    Video,
}

impl MediaFormat {
    pub const ALL: [Self; 13] = [
        Self::Avif,
        Self::Jxl,
        Self::Webp,
        Self::Png,
        Self::Jpeg,
        Self::Gif,
        Self::Bmp,
        Self::Tiff,
        Self::Svg,
        Self::Mp4,
        Self::Mkv,
        Self::Webm,
        Self::Mov,
    ];

    pub fn class(self) -> MediaClass {
        match self {
            Self::Svg => MediaClass::VectorImage,
            Self::Mp4 | Self::Mkv | Self::Webm | Self::Mov => MediaClass::Video,
            _ => MediaClass::RasterImage,
        }
    }

    pub fn is_image(self) -> bool {
        self.class() != MediaClass::Video
    }

    pub fn is_video(self) -> bool {
        self.class() == MediaClass::Video
    }

    pub fn canonical_extension(self) -> &'static str {
        match self {
            Self::Avif => "avif",
            Self::Jxl => "jxl",
            Self::Webp => "webp",
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Gif => "gif",
            Self::Bmp => "bmp",
            Self::Tiff => "tiff",
            Self::Svg => "svg",
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
            Self::Webm => "webm",
            Self::Mov => "mov",
        }
    }

    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Avif => "image/avif",
            Self::Jxl => "image/jxl",
            Self::Webp => "image/webp",
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Gif => "image/gif",
            Self::Bmp => "image/bmp",
            Self::Tiff => "image/tiff",
            Self::Svg => "image/svg+xml",
            Self::Mp4 => "video/mp4",
            Self::Mkv => "video/x-matroska",
            Self::Webm => "video/webm",
            Self::Mov => "video/quicktime",
        }
    }

    pub fn from_extension(extension: &str) -> Option<Self> {
        let extension = extension.trim_start_matches('.').to_ascii_lowercase();
        match extension.as_str() {
            "avif" | "avifs" => Some(Self::Avif),
            "jxl" => Some(Self::Jxl),
            "webp" => Some(Self::Webp),
            "png" => Some(Self::Png),
            "jpg" | "jpeg" | "jpe" | "jfif" => Some(Self::Jpeg),
            "gif" => Some(Self::Gif),
            "bmp" | "dib" => Some(Self::Bmp),
            "tif" | "tiff" => Some(Self::Tiff),
            "svg" | "svgz" => Some(Self::Svg),
            "mp4" | "m4v" => Some(Self::Mp4),
            "mkv" => Some(Self::Mkv),
            "webm" => Some(Self::Webm),
            "mov" | "qt" => Some(Self::Mov),
            _ => None,
        }
    }

    pub fn from_path(path: impl AsRef<Path>) -> Option<Self> {
        path.as_ref()
            .extension()
            .and_then(|extension| extension.to_str())
            .and_then(Self::from_extension)
    }

    pub fn supports_native_decode(self) -> bool {
        matches!(
            self,
            Self::Avif | Self::Webp | Self::Png | Self::Jpeg | Self::Gif | Self::Bmp | Self::Tiff
        )
    }

    pub fn supports_native_encode(self) -> bool {
        self.supports_native_decode()
    }

    pub fn supports_alpha(self) -> bool {
        matches!(
            self,
            Self::Avif
                | Self::Jxl
                | Self::Webp
                | Self::Png
                | Self::Gif
                | Self::Bmp
                | Self::Tiff
                | Self::Svg
        )
    }

    pub fn image_format(self) -> Option<ImageFormat> {
        match self {
            Self::Avif => Some(ImageFormat::Avif),
            Self::Webp => Some(ImageFormat::WebP),
            Self::Png => Some(ImageFormat::Png),
            Self::Jpeg => Some(ImageFormat::Jpeg),
            Self::Gif => Some(ImageFormat::Gif),
            Self::Bmp => Some(ImageFormat::Bmp),
            Self::Tiff => Some(ImageFormat::Tiff),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct ImageDimensions {
    pub width: u32,
    pub height: u32,
}

impl ImageDimensions {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ViewerError::invalid_input(
                "image dimensions",
                "width and height must be greater than zero",
            ));
        }
        Ok(Self { width, height })
    }

    pub fn aspect_ratio(self) -> Option<f32> {
        (self.width > 0 && self.height > 0).then_some(self.width as f32 / self.height as f32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormatDetectionSource {
    MagicBytes,
    Extension,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatDetection {
    pub format: MediaFormat,
    pub source: FormatDetectionSource,
}

pub fn detect_magic(bytes: &[u8]) -> Option<MediaFormat> {
    if bytes.starts_with(&[
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a,
    ]) || bytes.starts_with(&[0xff, 0x0a])
    {
        return Some(MediaFormat::Jxl);
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some(MediaFormat::Png);
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return Some(MediaFormat::Jpeg);
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some(MediaFormat::Gif);
    }
    if bytes.starts_with(b"BM") {
        return Some(MediaFormat::Bmp);
    }
    if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        return Some(MediaFormat::Tiff);
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return Some(MediaFormat::Webp);
    }
    if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        let probe = &bytes[..bytes.len().min(4096)];
        return if contains_ascii_case_insensitive(probe, b"webm") {
            Some(MediaFormat::Webm)
        } else {
            Some(MediaFormat::Mkv)
        };
    }
    if let Some(brand) = iso_base_media_brand(bytes) {
        return match brand.as_slice() {
            b"avif" | b"avis" => Some(MediaFormat::Avif),
            b"qt  " => Some(MediaFormat::Mov),
            b"M4V " | b"M4A " => Some(MediaFormat::Mp4),
            _ if brand == b"isom" || brand == b"iso2" || brand == b"mp41" || brand == b"mp42" => {
                Some(MediaFormat::Mp4)
            }
            _ => None,
        };
    }
    if looks_like_svg(bytes) {
        return Some(MediaFormat::Svg);
    }
    None
}

pub fn detect_format(path: impl AsRef<Path>, bytes: &[u8]) -> Option<FormatDetection> {
    if let Some(format) = detect_magic(bytes) {
        return Some(FormatDetection {
            format,
            source: FormatDetectionSource::MagicBytes,
        });
    }
    MediaFormat::from_path(path).map(|format| FormatDetection {
        format,
        source: FormatDetectionSource::Extension,
    })
}

pub fn detect_file_format(path: impl AsRef<Path>) -> Result<Option<FormatDetection>> {
    let path = path.as_ref();
    let mut file = File::open(path)
        .map_err(|error| ViewerError::io(format!("opening {}", path.display()), error))?;
    let mut bytes = vec![0; 4096];
    let count = file
        .read(&mut bytes)
        .map_err(|error| ViewerError::io(format!("reading {}", path.display()), error))?;
    bytes.truncate(count);
    Ok(detect_format(path, &bytes))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodeOptions {
    pub format: MediaFormat,
    pub jpeg_quality: u8,
    pub avif_quality: u8,
    pub avif_speed: u8,
}

impl EncodeOptions {
    pub fn new(format: MediaFormat) -> Self {
        Self {
            format,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.format.supports_native_encode() {
            return Err(ViewerError::UnsupportedFormat(format!(
                "native {} encoding is unavailable",
                self.format.canonical_extension()
            )));
        }
        if !(1..=100).contains(&self.jpeg_quality) || !(1..=100).contains(&self.avif_quality) {
            return Err(ViewerError::invalid_input(
                "encoder quality",
                "JPEG and AVIF quality must be between one and one hundred",
            ));
        }
        if !(1..=10).contains(&self.avif_speed) {
            return Err(ViewerError::invalid_input(
                "AVIF speed",
                "speed must be between one and ten",
            ));
        }
        Ok(())
    }
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            format: MediaFormat::Webp,
            jpeg_quality: 90,
            avif_quality: 80,
            avif_speed: 6,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncoderPlan {
    pub source: MediaFormat,
    pub target: MediaFormat,
    pub output_extension: String,
    pub preserves_alpha: bool,
    pub drops_animation: bool,
}

impl EncoderPlan {
    pub fn new(source: MediaFormat, target: MediaFormat, source_is_animated: bool) -> Result<Self> {
        if !target.supports_native_encode() {
            return Err(ViewerError::UnsupportedFormat(format!(
                "native {} encoding is unavailable",
                target.canonical_extension()
            )));
        }
        Ok(Self {
            source,
            target,
            output_extension: target.canonical_extension().into(),
            preserves_alpha: target.supports_alpha(),
            drops_animation: source_is_animated && target != MediaFormat::Gif,
        })
    }
}

pub fn encode_image(image: &DynamicImage, options: &EncodeOptions) -> Result<Vec<u8>> {
    options.validate()?;
    let mut bytes = Vec::new();
    match options.format {
        MediaFormat::Jpeg => {
            let pixels = image.to_rgb8();
            JpegEncoder::new_with_quality(&mut bytes, options.jpeg_quality).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgb8,
            )?;
        }
        MediaFormat::Webp => {
            let pixels = image.to_rgba8();
            WebPEncoder::new_lossless(&mut bytes).write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgba8,
            )?;
        }
        MediaFormat::Avif => {
            let pixels = image.to_rgba8();
            AvifEncoder::new_with_speed_quality(
                &mut bytes,
                options.avif_speed,
                options.avif_quality,
            )
            .write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgba8,
            )?;
        }
        MediaFormat::Png | MediaFormat::Gif | MediaFormat::Bmp | MediaFormat::Tiff => {
            let format = options
                .format
                .image_format()
                .expect("validated formats have an image format");
            image.write_to(&mut Cursor::new(&mut bytes), format)?;
        }
        other => {
            return Err(ViewerError::UnsupportedFormat(format!(
                "native {} encoding is unavailable",
                other.canonical_extension()
            )))
        }
    }
    Ok(bytes)
}

pub fn conversion_output_path(
    input: impl AsRef<Path>,
    output_directory: impl AsRef<Path>,
    target: MediaFormat,
) -> PathBuf {
    let input = input.as_ref();
    let stem = input
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("image");
    output_directory
        .as_ref()
        .join(format!("{stem}.{}", target.canonical_extension()))
}

fn iso_base_media_brand(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    let brands = bytes[8..]
        .chunks(4)
        .take(16)
        .filter(|brand| brand.len() == 4);
    for brand in brands {
        if matches!(
            brand,
            b"avif" | b"avis" | b"qt  " | b"M4V " | b"M4A " | b"isom" | b"iso2" | b"mp41" | b"mp42"
        ) {
            return Some(brand.to_vec());
        }
    }
    Some(bytes[8..12].to_vec())
}

fn looks_like_svg(bytes: &[u8]) -> bool {
    let prefix = &bytes[..bytes.len().min(4096)];
    let Ok(text) = std::str::from_utf8(prefix) else {
        return false;
    };
    let text = text.trim_start_matches('\u{feff}').trim_start();
    (text.starts_with("<svg") || (text.starts_with("<?xml") && text.contains("<svg")))
        || (text.starts_with("<!--") && text.contains("<svg"))
}

fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.windows(needle.len()).any(|window| {
            window
                .iter()
                .zip(needle)
                .all(|(left, right)| left.eq_ignore_ascii_case(right))
        })
}

pub const DEFAULT_FORMAT: &str = "avif";
pub const DEFAULT_QUALITY: u8 = 60;
pub const OUTPUT_IDS: [&str; 5] = ["avif", "jxl", "webp", "jpeg", "heic"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatChoice {
    pub label: &'static str,
    pub id: &'static str,
}

pub fn choices() -> Vec<FormatChoice> {
    choices_with_heic(crate::heic::detect_encoder().is_some())
}

pub fn choices_with_heic(heic_available: bool) -> Vec<FormatChoice> {
    let mut rows = vec![
        FormatChoice {
            label: "AVIF",
            id: "avif",
        },
        FormatChoice {
            label: "JPEG XL",
            id: "jxl",
        },
        FormatChoice {
            label: "WebP",
            id: "webp",
        },
        FormatChoice {
            label: "JPEG (legacy)",
            id: "jpeg",
        },
    ];
    if heic_available {
        rows.push(FormatChoice {
            label: "HEIC (legacy)",
            id: "heic",
        });
    }
    rows
}

pub fn normalize_format(value: Option<&str>) -> &'static str {
    normalize_format_with_heic(value, crate::heic::detect_encoder().is_some())
}

pub fn normalize_format_with_heic(value: Option<&str>, heic_available: bool) -> &'static str {
    let Some(value) = value else {
        return DEFAULT_FORMAT;
    };
    let key = value.trim().to_ascii_lowercase();
    let key = if key == "jpg" { "jpeg" } else { key.as_str() };
    if OUTPUT_IDS.contains(&key) && (key != "heic" || heic_available) {
        match key {
            "avif" => "avif",
            "jxl" => "jxl",
            "webp" => "webp",
            "jpeg" => "jpeg",
            "heic" => "heic",
            _ => DEFAULT_FORMAT,
        }
    } else {
        DEFAULT_FORMAT
    }
}

pub fn require_output_format(image_format: &str, lossless: bool) -> Result<&'static str> {
    require_output_format_with_heic(
        image_format,
        lossless,
        crate::heic::detect_encoder().is_some(),
    )
}

pub fn require_output_format_with_heic(
    image_format: &str,
    lossless: bool,
    heic_available: bool,
) -> Result<&'static str> {
    let key = image_format.trim().to_ascii_lowercase();
    let key = if key == "jpg" { "jpeg" } else { key.as_str() };
    if key == "png" {
        return Err(ViewerError::UnsupportedFormat(
            "PNG is an input format. Save as AVIF, JPEG XL, or WebP.".into(),
        ));
    }
    let key = match key {
        "avif" => "avif",
        "jxl" => "jxl",
        "webp" => "webp",
        "jpeg" => "jpeg",
        "heic" if heic_available => "heic",
        "heic" => {
            return Err(ViewerError::UnsupportedFormat(
                "HEIC needs a system codec. This app does not bundle one.".into(),
            ))
        }
        _ => {
            return Err(ViewerError::UnsupportedFormat(
                "format must be avif, jxl, webp, jpeg, or heic".into(),
            ))
        }
    };
    if lossless && key != "jxl" {
        return Err(ViewerError::UnsupportedFormat(
            "lossless output is JPEG XL only".into(),
        ));
    }
    Ok(key)
}

pub fn require_enlarge_output_format(
    image_format: &str,
    input: MediaFormat,
    lossless: bool,
    heic_available: bool,
) -> Result<&'static str> {
    if image_format.trim().eq_ignore_ascii_case("png") {
        if input != MediaFormat::Png {
            return Err(ViewerError::UnsupportedFormat(
                "PNG output is allowed only when the input is PNG".into(),
            ));
        }
        return Ok("png");
    }
    require_output_format_with_heic(image_format, lossless, heic_available)
}

pub fn output_extension(image_format: &str) -> Result<&'static str> {
    let key = require_output_format(image_format, false)?;
    Ok(match key {
        "avif" => ".avif",
        "jxl" => ".jxl",
        "webp" => ".webp",
        "jpeg" => ".jpg",
        "heic" => ".heic",
        _ => unreachable!(),
    })
}

pub fn jxl_distance(quality: i32) -> f32 {
    (0.0_f32).max((100 - quality) as f32 / 20.0)
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, Rgba, RgbaImage};

    use super::{
        choices_with_heic, conversion_output_path, detect_format, detect_magic, encode_image,
        jxl_distance, normalize_format_with_heic, output_extension, require_enlarge_output_format,
        require_output_format_with_heic, EncodeOptions, EncoderPlan, FormatDetectionSource,
        MediaFormat,
    };

    fn sample_image() -> DynamicImage {
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(2, 2, Rgba([10, 20, 30, 128])))
    }

    #[test]
    fn detects_modern_and_legacy_signatures() {
        assert_eq!(
            detect_magic(b"\x89PNG\r\n\x1a\nrest"),
            Some(MediaFormat::Png)
        );
        assert_eq!(detect_magic(&[0xff, 0x0a, 0x01]), Some(MediaFormat::Jxl));
        assert_eq!(
            detect_magic(&[0, 0, 0, 0x18, b'f', b't', b'y', b'p', b'a', b'v', b'i', b'f']),
            Some(MediaFormat::Avif)
        );
        assert_eq!(
            detect_magic(b"RIFF\x04\0\0\0WEBPVP8 "),
            Some(MediaFormat::Webp)
        );
        assert_eq!(
            detect_magic(b"  <?xml version=\"1.0\"?><svg></svg>"),
            Some(MediaFormat::Svg)
        );
    }

    #[test]
    fn magic_bytes_take_priority_over_extensions() {
        let detection = detect_format("picture.jpg", b"GIF89a").expect("format");
        assert_eq!(detection.format, MediaFormat::Gif);
        assert_eq!(detection.source, FormatDetectionSource::MagicBytes);
        assert_eq!(
            detect_format("photo.jxl", b"unrecognized")
                .expect("extension")
                .format,
            MediaFormat::Jxl
        );
    }

    #[test]
    fn encoders_produce_recognizable_files() {
        for (format, prefix) in [
            (MediaFormat::Png, &b"\x89PNG"[..]),
            (MediaFormat::Jpeg, &b"\xff\xd8"[..]),
            (MediaFormat::Webp, &b"RIFF"[..]),
            (MediaFormat::Bmp, &b"BM"[..]),
        ] {
            let bytes =
                encode_image(&sample_image(), &EncodeOptions::new(format)).expect("encoded");
            assert!(bytes.starts_with(prefix), "unexpected {format:?} signature");
        }
        let tiff = encode_image(&sample_image(), &EncodeOptions::new(MediaFormat::Tiff))
            .expect("TIFF encoding");
        assert!(tiff.starts_with(b"II*\0") || tiff.starts_with(b"MM\0*"));
    }

    #[test]
    fn encoder_plans_describe_alpha_and_animation_loss() {
        let plan = EncoderPlan::new(MediaFormat::Gif, MediaFormat::Jpeg, true).expect("plan");
        assert!(plan.drops_animation);
        assert!(!plan.preserves_alpha);
        assert!(EncoderPlan::new(MediaFormat::Png, MediaFormat::Jxl, false).is_err());
    }

    #[test]
    fn enlarge_formats_follow_the_legacy_container_rules() {
        let choices = choices_with_heic(false);
        let ids: Vec<&str> = choices.iter().map(|choice| choice.id).collect();
        assert_eq!(ids, ["avif", "jxl", "webp", "jpeg"]);
        assert_eq!(choices_with_heic(true).last().expect("HEIC").id, "heic");
        assert_eq!(normalize_format_with_heic(Some(" PNG "), false), "avif");
        assert_eq!(normalize_format_with_heic(Some("jpg"), false), "jpeg");
        assert_eq!(normalize_format_with_heic(Some("heic"), false), "avif");
        assert_eq!(jxl_distance(100), 0.0);
        assert_eq!(jxl_distance(80), 1.0);
        assert_eq!(jxl_distance(60), 2.0);
        assert!(require_output_format_with_heic("png", false, false).is_err());
        assert!(require_output_format_with_heic("avif", true, false).is_err());
        assert_eq!(
            require_output_format_with_heic("jxl", true, false).expect("JXL"),
            "jxl"
        );
        assert_eq!(output_extension("jpg").expect("extension"), ".jpg");
        assert_eq!(
            require_enlarge_output_format("png", MediaFormat::Png, true, false).expect("PNG copy"),
            "png"
        );
        assert!(require_enlarge_output_format("png", MediaFormat::Jpeg, false, false).is_err());
    }

    #[test]
    fn validates_quality_and_builds_stable_output_names() {
        let mut options = EncodeOptions::new(MediaFormat::Jpeg);
        options.jpeg_quality = 0;
        assert!(options.validate().is_err());
        assert_eq!(
            conversion_output_path("holiday.final.png", "/out", MediaFormat::Webp),
            std::path::PathBuf::from("/out/holiday.final.webp")
        );
    }
}
