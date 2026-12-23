use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use image::ImageReader;
use meais_core::provenance::{MediaKind, ProvenanceRecord};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::formats::{detect_format, ImageDimensions, MediaFormat};
use crate::{Result, ViewerError};

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExifSummary {
    pub fields: BTreeMap<String, String>,
    pub orientation: Option<u16>,
}

impl ExifSummary {
    pub fn get(&self, name: &str) -> Option<&str> {
        self.fields.get(name).map(String::as_str)
    }

    fn insert(&mut self, name: &str, value: String) {
        self.fields.insert(name.into(), value);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorProfileSource {
    JpegIcc,
    PngIcc,
    Exif,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ColorSpaceInfo {
    pub source: Option<ColorProfileSource>,
    pub description: Option<String>,
    pub profile_size_bytes: Option<usize>,
    pub png_color_type: Option<u8>,
    pub icc_profile: Option<Vec<u8>>,
}

impl ColorSpaceInfo {
    pub fn has_profile(&self) -> bool {
        self.source.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoPreviewMetadata {
    pub container: MediaFormat,
    pub requires_video_decoder: bool,
    pub dimensions: Option<ImageDimensions>,
    pub duration_ms: Option<u64>,
    pub codec: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceHashStatus {
    NotDeclared,
    Verified,
    Mismatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceStatus {
    Missing,
    Verified,
    Invalid,
    MediaKindMismatch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceBadge {
    pub status: ProvenanceStatus,
    pub hash_status: ProvenanceHashStatus,
    pub record: Option<ProvenanceRecord>,
    pub sidecar_path: PathBuf,
    pub message: Option<String>,
}

impl ProvenanceBadge {
    pub fn record_id(&self) -> Option<Uuid> {
        self.record.as_ref().map(|record| record.id)
    }

    pub fn is_trustworthy(&self) -> bool {
        self.status == ProvenanceStatus::Verified
            && matches!(
                self.hash_status,
                ProvenanceHashStatus::Verified | ProvenanceHashStatus::NotDeclared
            )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageMetadata {
    pub path: PathBuf,
    pub format: Option<MediaFormat>,
    pub file_size_bytes: u64,
    pub modified: Option<SystemTime>,
    pub dimensions: Option<ImageDimensions>,
    pub exif: ExifSummary,
    pub xmp: Option<String>,
    pub png_text: BTreeMap<String, String>,
    pub color: ColorSpaceInfo,
    pub video: Option<VideoPreviewMetadata>,
}

impl ImageMetadata {
    pub fn inspect(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file_metadata = fs::metadata(path)
            .map_err(|error| ViewerError::io(format!("reading {}", path.display()), error))?;
        let bytes = fs::read(path)
            .map_err(|error| ViewerError::io(format!("reading {}", path.display()), error))?;
        let format = detect_format(path, &bytes).map(|detection| detection.format);
        let mut metadata = Self {
            path: path.to_path_buf(),
            format,
            file_size_bytes: file_metadata.len(),
            modified: file_metadata.modified().ok(),
            dimensions: None,
            exif: ExifSummary::default(),
            xmp: extract_xmp(&bytes),
            png_text: BTreeMap::new(),
            color: ColorSpaceInfo::default(),
            video: None,
        };
        match format {
            Some(MediaFormat::Jpeg) => inspect_jpeg(&bytes, &mut metadata),
            Some(MediaFormat::Png) => inspect_png(&bytes, &mut metadata)?,
            Some(format) if format.supports_native_decode() => {
                metadata.dimensions = ImageReader::open(path)
                    .and_then(ImageReader::with_guessed_format)
                    .map_err(|error| ViewerError::io(format!("opening {}", path.display()), error))?
                    .into_dimensions()
                    .ok()
                    .map(|(width, height)| ImageDimensions { width, height });
            }
            Some(MediaFormat::Svg) => metadata.dimensions = svg_dimensions(&bytes),
            Some(format) if format.is_video() => {
                metadata.video = Some(VideoPreviewMetadata {
                    container: format,
                    requires_video_decoder: true,
                    dimensions: None,
                    duration_ms: None,
                    codec: None,
                });
            }
            _ => {}
        }
        Ok(metadata)
    }
}

pub fn inspect_metadata(path: impl AsRef<Path>) -> Result<ImageMetadata> {
    ImageMetadata::inspect(path)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Histogram {
    pub red: [u64; 256],
    pub green: [u64; 256],
    pub blue: [u64; 256],
    pub luma: [u64; 256],
    pub total_pixels: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            red: [0; 256],
            green: [0; 256],
            blue: [0; 256],
            luma: [0; 256],
            total_pixels: 0,
        }
    }
}

impl Serialize for Histogram {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        #[derive(Serialize)]
        struct HistogramRef<'a> {
            red: &'a [u64],
            green: &'a [u64],
            blue: &'a [u64],
            luma: &'a [u64],
            total_pixels: u64,
        }
        HistogramRef {
            red: &self.red,
            green: &self.green,
            blue: &self.blue,
            luma: &self.luma,
            total_pixels: self.total_pixels,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Histogram {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct HistogramData {
            red: Vec<u64>,
            green: Vec<u64>,
            blue: Vec<u64>,
            luma: Vec<u64>,
            total_pixels: u64,
        }
        fn channel<const N: usize, E>(values: Vec<u64>) -> std::result::Result<[u64; N], E>
        where
            E: serde::de::Error,
        {
            let actual = values.len();
            values.try_into().map_err(|_| {
                E::custom(format!(
                    "a histogram channel must contain {N} bins, got {actual}"
                ))
            })
        }
        let data = HistogramData::deserialize(deserializer)?;
        Ok(Self {
            red: channel(data.red)?,
            green: channel(data.green)?,
            blue: channel(data.blue)?,
            luma: channel(data.luma)?,
            total_pixels: data.total_pixels,
        })
    }
}

impl Histogram {
    pub fn from_rgba8(width: u32, height: u32, pixels: &[u8]) -> Result<Self> {
        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|count| count.checked_mul(4))
            .ok_or_else(|| ViewerError::invalid_input("pixel buffer", "dimensions overflow"))?;
        if expected != pixels.len() as u64 {
            return Err(ViewerError::invalid_input(
                "pixel buffer",
                format!("expected {expected} RGBA bytes, received {}", pixels.len()),
            ));
        }
        let mut histogram = Self::default();
        for pixel in pixels.as_chunks::<4>().0 {
            let red = pixel[0];
            let green = pixel[1];
            let blue = pixel[2];
            let luma = ((u32::from(red) * 19_595
                + u32::from(green) * 38_470
                + u32::from(blue) * 7_471
                + 32_768)
                >> 16) as usize;
            histogram.red[red as usize] += 1;
            histogram.green[green as usize] += 1;
            histogram.blue[blue as usize] += 1;
            histogram.luma[luma] += 1;
            histogram.total_pixels += 1;
        }
        Ok(histogram)
    }

    pub fn from_rgba_image(image: &image::RgbaImage) -> Self {
        Self::from_rgba8(image.width(), image.height(), image.as_raw())
            .expect("an RGBA image always has a complete pixel buffer")
    }

    pub fn normalized(channel: &[u64; 256]) -> [f32; 256] {
        let peak = channel.iter().copied().max().unwrap_or(0);
        let mut normalized = [0.0; 256];
        if peak > 0 {
            for (output, value) in normalized.iter_mut().zip(channel) {
                *output = *value as f32 / peak as f32;
            }
        }
        normalized
    }
}

pub fn read_provenance_badge(path: impl AsRef<Path>) -> Result<ProvenanceBadge> {
    let path = path.as_ref();
    let sidecar_path = ProvenanceRecord::sidecar_path(path);
    if !sidecar_path.exists() {
        return Ok(ProvenanceBadge {
            status: ProvenanceStatus::Missing,
            hash_status: ProvenanceHashStatus::NotDeclared,
            record: None,
            sidecar_path,
            message: None,
        });
    }
    let record = match ProvenanceRecord::read_sidecar(path) {
        Ok(record) => record,
        Err(error) => {
            return Ok(ProvenanceBadge {
                status: ProvenanceStatus::Invalid,
                hash_status: ProvenanceHashStatus::NotDeclared,
                record: None,
                sidecar_path,
                message: Some(error.to_string()),
            })
        }
    };
    if record.media_kind != MediaKind::Image {
        return Ok(ProvenanceBadge {
            status: ProvenanceStatus::MediaKindMismatch,
            hash_status: ProvenanceHashStatus::NotDeclared,
            record: Some(record),
            sidecar_path,
            message: Some("the provenance record does not describe an image".into()),
        });
    }
    if record.app_version.trim().is_empty()
        || record.tab.trim().is_empty()
        || record.model_id.trim().is_empty()
        || record.model_sha256.trim().is_empty()
    {
        return Ok(ProvenanceBadge {
            status: ProvenanceStatus::Invalid,
            hash_status: ProvenanceHashStatus::NotDeclared,
            record: Some(record),
            sidecar_path,
            message: Some("the provenance record is missing required identity fields".into()),
        });
    }
    let declared_hash = ["output_sha256", "content_sha256"]
        .into_iter()
        .find_map(|key| record.source_hashes.get(key));
    let hash_status = if let Some(expected) = declared_hash {
        let bytes = fs::read(path)
            .map_err(|error| ViewerError::io(format!("reading {}", path.display()), error))?;
        let actual = hex::encode(Sha256::digest(&bytes));
        if actual.eq_ignore_ascii_case(expected) {
            ProvenanceHashStatus::Verified
        } else {
            ProvenanceHashStatus::Mismatch
        }
    } else {
        ProvenanceHashStatus::NotDeclared
    };
    let status = if hash_status == ProvenanceHashStatus::Mismatch {
        ProvenanceStatus::Invalid
    } else {
        ProvenanceStatus::Verified
    };
    let message = (status == ProvenanceStatus::Invalid)
        .then(|| "the image hash does not match its provenance record".into());
    Ok(ProvenanceBadge {
        status,
        hash_status,
        record: Some(record),
        sidecar_path,
        message,
    })
}

fn inspect_jpeg(bytes: &[u8], metadata: &mut ImageMetadata) {
    if bytes.starts_with(&[0xff, 0xd8]) {
        let mut offset = 2;
        let mut icc_chunks = BTreeMap::<u8, Vec<u8>>::new();
        let mut icc_count = 0;
        while offset + 4 <= bytes.len() {
            if bytes[offset] != 0xff {
                break;
            }
            while offset < bytes.len() && bytes[offset] == 0xff {
                offset += 1;
            }
            let Some(marker) = bytes.get(offset).copied() else {
                break;
            };
            offset += 1;
            if marker == 0xda || marker == 0xd9 {
                break;
            }
            if matches!(marker, 0x01 | 0xd0..=0xd7) {
                continue;
            }
            let Some(length_bytes) = bytes.get(offset..offset + 2) else {
                break;
            };
            let length = u16::from_be_bytes([length_bytes[0], length_bytes[1]]) as usize;
            if length < 2 || offset + length > bytes.len() {
                break;
            }
            let payload = &bytes[offset + 2..offset + length];
            match marker {
                0xe1 if payload.starts_with(b"Exif\0\0") => {
                    metadata.exif = parse_exif(&payload[6..]);
                }
                0xe2 if payload.starts_with(b"ICC_PROFILE\0") && payload.len() >= 14 => {
                    icc_count = icc_count.max(payload[13]);
                    icc_chunks.insert(payload[12], payload[14..].to_vec());
                }
                0xe0 if payload.starts_with(b"JFIF\0") && payload.len() >= 12 => {
                    metadata.exif.insert(
                        "DensityUnit",
                        match payload[7] {
                            1 => "dpi",
                            2 => "dpcm",
                            _ => "aspect_ratio",
                        }
                        .into(),
                    );
                }
                0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf if payload.len() >= 5 => {
                    metadata.dimensions = Some(ImageDimensions {
                        height: u16::from_be_bytes([payload[1], payload[2]]) as u32,
                        width: u16::from_be_bytes([payload[3], payload[4]]) as u32,
                    });
                }
                _ => {}
            }
            offset += length;
        }
        if !icc_chunks.is_empty() && icc_chunks.len() == icc_count as usize {
            let profile: Vec<u8> = (1..=icc_count)
                .filter_map(|index| icc_chunks.get(&index))
                .flat_map(|chunk| chunk.iter().copied())
                .collect();
            metadata.color.source = Some(ColorProfileSource::JpegIcc);
            metadata.color.description = icc_description(&profile);
            metadata.color.profile_size_bytes = Some(profile.len());
            metadata.color.icc_profile = Some(profile);
        }
    }
    if metadata.dimensions.is_none() {
        metadata.dimensions = ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .ok()
            .and_then(|reader| reader.into_dimensions().ok())
            .map(|(width, height)| ImageDimensions { width, height });
    }
}

fn inspect_png(bytes: &[u8], metadata: &mut ImageMetadata) -> Result<()> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err(ViewerError::Metadata("invalid PNG signature".into()));
    }
    let mut offset = 8;
    while offset + 12 <= bytes.len() {
        let length = u32::from_be_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let end = offset
            .checked_add(12)
            .and_then(|value| value.checked_add(length))
            .ok_or_else(|| ViewerError::Metadata("PNG chunk length overflow".into()))?;
        if end > bytes.len() {
            return Err(ViewerError::Metadata("truncated PNG chunk".into()));
        }
        let kind = &bytes[offset + 4..offset + 8];
        let data = &bytes[offset + 8..offset + 8 + length];
        match kind {
            b"IHDR" if data.len() >= 13 => {
                metadata.dimensions = Some(ImageDimensions {
                    width: u32::from_be_bytes([data[0], data[1], data[2], data[3]]),
                    height: u32::from_be_bytes([data[4], data[5], data[6], data[7]]),
                });
                metadata.color.png_color_type = Some(data[9]);
            }
            b"tEXt" => {
                if let Some(separator) = data.iter().position(|byte| *byte == 0) {
                    let key = String::from_utf8_lossy(&data[..separator]).into_owned();
                    let value = String::from_utf8_lossy(&data[separator + 1..]).into_owned();
                    metadata.png_text.insert(key, value);
                }
            }
            b"iTXt" => parse_itxt(data, metadata),
            b"iCCP" => {
                if let Some(separator) = data.iter().position(|byte| *byte == 0) {
                    let name = String::from_utf8_lossy(&data[..separator]).into_owned();
                    let compressed_size = data.len().saturating_sub(separator + 3);
                    metadata.color.source = Some(ColorProfileSource::PngIcc);
                    metadata.color.description = Some(name);
                    metadata.color.profile_size_bytes = Some(compressed_size);
                }
            }
            b"eXIf" => metadata.exif = parse_exif(data),
            b"IEND" => break,
            _ => {}
        }
        offset = end;
    }
    Ok(())
}

fn parse_itxt(data: &[u8], metadata: &mut ImageMetadata) {
    let Some(keyword_end) = data.iter().position(|byte| *byte == 0) else {
        return;
    };
    let keyword = String::from_utf8_lossy(&data[..keyword_end]).into_owned();
    if data.len() <= keyword_end + 2 || data[keyword_end + 1] != 0 {
        return;
    }
    let mut cursor = keyword_end + 3;
    let Some(language_end) = data[cursor..].iter().position(|byte| *byte == 0) else {
        return;
    };
    cursor += language_end + 1;
    let Some(translated_end) = data[cursor..].iter().position(|byte| *byte == 0) else {
        return;
    };
    cursor += translated_end + 1;
    if cursor > data.len() {
        return;
    }
    let value = String::from_utf8_lossy(&data[cursor..]).into_owned();
    if keyword == "XML:com.adobe.xmp" {
        metadata.xmp = Some(value);
    } else {
        metadata.png_text.insert(keyword, value);
    }
}

fn extract_xmp(bytes: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(bytes);
    let start = text.find("<x:xmpmeta")?;
    let end_marker = "</x:xmpmeta>";
    let end = text[start..].find(end_marker)? + start + end_marker.len();
    Some(text[start..end].to_string())
}

fn svg_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    let text = String::from_utf8_lossy(bytes);
    let start = text.find("<svg")?;
    let end = text[start..].find('>')? + start;
    let tag = &text[start..end];
    let width = svg_attribute(tag, "width").and_then(parse_svg_length)?;
    let height = svg_attribute(tag, "height").and_then(parse_svg_length)?;
    Some(ImageDimensions { width, height })
}

fn svg_attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("{name}=");
    let start = tag.find(&needle)? + needle.len();
    let value = &tag[start..].trim_start();
    let quote = value.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let end = value[1..].find(quote)? + 1;
    Some(&value[1..end])
}

fn parse_svg_length(value: &str) -> Option<u32> {
    let number = value.trim().trim_end_matches("px").parse::<f32>().ok()?;
    (number.is_finite() && number > 0.0).then(|| number.round().min(u32::MAX as f32) as u32)
}

fn icc_description(profile: &[u8]) -> Option<String> {
    let count = read_u32_be(profile, 128)? as usize;
    let table = 132usize;
    for index in 0..count {
        let entry = table.checked_add(index.checked_mul(12)?)?;
        if profile.get(entry..entry + 4)? != b"desc" {
            continue;
        }
        let offset = read_u32_be(profile, entry + 4)? as usize;
        let length = read_u32_be(profile, entry + 8)? as usize;
        let tag = profile.get(offset..offset.checked_add(length)?)?;
        if tag.starts_with(b"desc") && tag.len() >= 12 {
            let text_length = read_u32_be(tag, 8)? as usize;
            let end = 12usize.checked_add(text_length)?.min(tag.len());
            return Some(
                String::from_utf8_lossy(&tag[12..end])
                    .trim_end_matches('\0')
                    .into(),
            );
        }
        if tag.starts_with(b"mluc") && tag.len() >= 28 {
            let text_length = read_u32_be(tag, 20)? as usize;
            let text_offset = read_u32_be(tag, 24)? as usize;
            let text = tag.get(text_offset..text_offset.checked_add(text_length)?)?;
            let units: Vec<u16> = text
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_be_bytes(*pair))
                .collect();
            return String::from_utf16(&units).ok();
        }
    }
    None
}

fn parse_exif(bytes: &[u8]) -> ExifSummary {
    let mut summary = ExifSummary::default();
    let Some(endian) = Endian::from_tiff(bytes) else {
        return summary;
    };
    if endian.u16(bytes, 2) != Some(42) {
        return summary;
    }
    if let Some(offset) = endian.u32(bytes, 4).map(|offset| offset as usize) {
        parse_ifd(bytes, offset, endian, IfdKind::Base, &mut summary, 0);
    }
    summary
}

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn from_tiff(bytes: &[u8]) -> Option<Self> {
        match bytes.get(..2)? {
            b"II" => Some(Self::Little),
            b"MM" => Some(Self::Big),
            _ => None,
        }
    }

    fn u16(self, bytes: &[u8], offset: usize) -> Option<u16> {
        let bytes: [u8; 2] = bytes.get(offset..offset + 2)?.try_into().ok()?;
        Some(match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        })
    }

    fn u32(self, bytes: &[u8], offset: usize) -> Option<u32> {
        let bytes: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
        Some(match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IfdKind {
    Base,
    Exif,
}

fn parse_ifd(
    bytes: &[u8],
    offset: usize,
    endian: Endian,
    kind: IfdKind,
    summary: &mut ExifSummary,
    depth: usize,
) {
    if depth > 2 {
        return;
    }
    let Some(count) = endian.u16(bytes, offset).map(|count| count as usize) else {
        return;
    };
    for index in 0..count.min(512) {
        let Some(entry) = (offset + 2).checked_add(index * 12) else {
            return;
        };
        let Some(tag) = endian.u16(bytes, entry) else {
            return;
        };
        let Some(field_type) = endian.u16(bytes, entry + 2) else {
            return;
        };
        let Some(count) = endian.u32(bytes, entry + 4) else {
            return;
        };
        if kind == IfdKind::Base && tag == 0x8769 {
            if let Some(pointer) = endian.u32(bytes, entry + 8) {
                parse_ifd(
                    bytes,
                    pointer as usize,
                    endian,
                    IfdKind::Exif,
                    summary,
                    depth + 1,
                );
            }
            continue;
        }
        let Some(value) = tiff_value(bytes, entry, field_type, count, endian) else {
            continue;
        };
        let name = match (kind, tag) {
            (IfdKind::Base, 0x010f) => "Make",
            (IfdKind::Base, 0x0110) => "Model",
            (IfdKind::Base, 0x0112) => "Orientation",
            (IfdKind::Base, 0x0132) => "DateTime",
            (IfdKind::Base, 0x013b) => "Artist",
            (IfdKind::Exif, 0x829a) => "ExposureTime",
            (IfdKind::Exif, 0x829d) => "FNumber",
            (IfdKind::Exif, 0x8827) => "IsoSpeed",
            (IfdKind::Exif, 0x9003) => "DateTimeOriginal",
            (IfdKind::Exif, 0x920a) => "FocalLength",
            _ => continue,
        };
        if tag == 0x0112 {
            summary.orientation = value.parse().ok();
        }
        summary.insert(name, value);
    }
}

fn tiff_value(
    bytes: &[u8],
    entry: usize,
    field_type: u16,
    count: u32,
    endian: Endian,
) -> Option<String> {
    let unit_size = match field_type {
        1 | 2 | 7 => 1,
        3 => 2,
        4 => 4,
        5 => 8,
        _ => return None,
    };
    let length = (count as usize).checked_mul(unit_size)?;
    let offset = if length <= 4 {
        entry + 8
    } else {
        endian.u32(bytes, entry + 8)? as usize
    };
    let data = bytes.get(offset..offset.checked_add(length)?)?;
    match field_type {
        2 => Some(
            String::from_utf8_lossy(data)
                .trim_end_matches('\0')
                .trim()
                .into(),
        ),
        3 => endian.u16(data, 0).map(|value| value.to_string()),
        4 => endian.u32(data, 0).map(|value| value.to_string()),
        5 if data.len() >= 8 => {
            let numerator = endian.u32(data, 0)?;
            let denominator = endian.u32(data, 4)?;
            Some(if denominator == 0 {
                "0/0".into()
            } else {
                format!("{numerator}/{denominator}")
            })
        }
        1 | 7 => Some(data[0].to_string()),
        _ => None,
    }
}

fn read_u32_be(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    use meais_core::mdl::LicenseInfo;
    use meais_core::provenance::{MediaKind, ProvenanceRecord};
    use sha2::Digest;

    use super::{
        inspect_metadata, parse_exif, read_provenance_badge, Histogram, MediaFormat,
        ProvenanceHashStatus, ProvenanceStatus,
    };

    fn record() -> ProvenanceRecord {
        ProvenanceRecord::new(
            "0.1.0",
            "viewer",
            MediaKind::Image,
            "model-id",
            "model-hash",
            "prompt-hash",
            BTreeMap::new(),
            BTreeMap::new(),
            LicenseInfo {
                spdx: "Apache-2.0".into(),
                name: None,
                url: None,
            },
        )
    }

    #[test]
    fn histogram_counts_rgb_and_luma_bins() {
        let pixels = [255, 0, 0, 255, 0, 255, 0, 128];
        let histogram = Histogram::from_rgba8(2, 1, &pixels).expect("histogram");
        assert_eq!(histogram.red[255], 1);
        assert_eq!(histogram.green[255], 1);
        assert_eq!(histogram.luma[76], 1);
        assert_eq!(histogram.luma[150], 1);
        assert_eq!(histogram.total_pixels, 2);
        assert!(Histogram::from_rgba8(2, 2, &pixels).is_err());
        let json = serde_json::to_string(&histogram).expect("histogram JSON");
        let restored: Histogram = serde_json::from_str(&json).expect("histogram round trip");
        assert_eq!(restored, histogram);
        let mut invalid = serde_json::to_value(&histogram).expect("histogram JSON value");
        invalid["red"] = serde_json::Value::Array(Vec::new());
        assert!(serde_json::from_value::<Histogram>(invalid).is_err());
    }

    #[test]
    fn reads_png_dimensions_and_text() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("metadata.png");
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut header = vec![0, 0, 0, 2, 0, 0, 0, 3, 8, 6, 0, 0, 0];
        let mut chunk = (header.len() as u32).to_be_bytes().to_vec();
        chunk.extend_from_slice(b"IHDR");
        chunk.append(&mut header);
        chunk.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&chunk);
        let text = b"Description\0A test image";
        let mut chunk = (text.len() as u32).to_be_bytes().to_vec();
        chunk.extend_from_slice(b"tEXt");
        chunk.extend_from_slice(text);
        chunk.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&chunk);
        fs::write(&path, bytes).expect("PNG bytes");
        let metadata = inspect_metadata(&path).expect("metadata");
        assert_eq!(metadata.format, Some(MediaFormat::Png));
        assert_eq!(metadata.dimensions.expect("dimensions").width, 2);
        assert_eq!(metadata.png_text["Description"], "A test image");
    }

    #[test]
    fn parses_little_endian_exif_orientation() {
        let mut exif = b"II*\0\x08\0\0\0\x01\0".to_vec();
        exif.extend_from_slice(&[0x12, 0x01, 0x03, 0x00, 0x01, 0, 0, 0, 0x06, 0, 0, 0]);
        exif.extend_from_slice(&[0; 4]);
        let summary = parse_exif(&exif);
        assert_eq!(summary.orientation, Some(6));
        assert_eq!(summary.get("Orientation"), Some("6"));
    }

    #[test]
    fn provenance_badges_verify_optional_output_hashes() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("result.png");
        fs::write(&path, b"image content").expect("image");
        let missing = read_provenance_badge(&path).expect("missing badge");
        assert_eq!(missing.status, ProvenanceStatus::Missing);

        let mut provenance = record();
        provenance.source_hashes.insert(
            "output_sha256".into(),
            hex::encode(sha2::Sha256::digest(b"image content")),
        );
        provenance.write_sidecar(&path).expect("provenance");
        let verified = read_provenance_badge(&path).expect("verified badge");
        assert_eq!(verified.status, ProvenanceStatus::Verified);
        assert_eq!(verified.hash_status, ProvenanceHashStatus::Verified);

        fs::write(&path, b"changed").expect("changed image");
        let mismatch = read_provenance_badge(&path).expect("mismatch badge");
        assert_eq!(mismatch.status, ProvenanceStatus::Invalid);
        assert_eq!(mismatch.hash_status, ProvenanceHashStatus::Mismatch);
    }
}
