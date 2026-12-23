use serde::{Deserialize, Serialize};

use crate::canvas::spec::{CanvasJobSpec, GenerationMode, LoraStackEntry, OutputFormat};
use crate::{ImagesError, Result};

const XMP_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const GENERATION_ATTRIBUTE: &str = "meais:generation=\"";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasPictureMetadata {
    pub prompt: String,
    pub negative_prompt: String,
    pub seed: u64,
    pub sampler: String,
    pub steps: u32,
    pub cfg: f32,
    pub width: u32,
    pub height: u32,
    pub base_model_id: String,
    pub loras: Vec<LoraStackEntry>,
    pub mode: GenerationMode,
}

impl CanvasPictureMetadata {
    pub fn from_job(job: &CanvasJobSpec) -> Self {
        Self {
            prompt: job.prompt.clone(),
            negative_prompt: job.negative_prompt.clone(),
            seed: job.seed,
            sampler: job.sampler.sampler_name.clone(),
            steps: job.sampler.steps,
            cfg: job.sampler.guidance_scale,
            width: job.width,
            height: job.height,
            base_model_id: job.base_model_id.clone(),
            loras: job.loras.clone(),
            mode: job.mode,
        }
    }
}

pub fn embed_canvas_metadata(
    encoded: &[u8],
    format: OutputFormat,
    metadata: &CanvasPictureMetadata,
) -> Result<Vec<u8>> {
    let packet = xmp_packet(metadata)?;
    match format {
        OutputFormat::Jpeg => insert_jpeg_xmp(encoded, packet.as_bytes()),
        OutputFormat::Webp => insert_webp_xmp(encoded, packet.as_bytes()),
    }
}

pub fn parse_canvas_metadata(bytes: &[u8]) -> Option<CanvasPictureMetadata> {
    let packet = if bytes.starts_with(&[0xff, 0xd8]) {
        jpeg_xmp(bytes)
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        webp_xmp(bytes)
    } else {
        None
    }?;
    let text = std::str::from_utf8(packet).ok()?;
    let start = text.find(GENERATION_ATTRIBUTE)? + GENERATION_ATTRIBUTE.len();
    let end = text[start..].find('"')? + start;
    let generation = xml_unescape(&text[start..end]);
    serde_json::from_str(&generation).ok()
}

fn xmp_packet(metadata: &CanvasPictureMetadata) -> Result<String> {
    let generation = xml_escape(&serde_json::to_string(metadata)?);
    let prompt = xml_escape(&metadata.prompt);
    Ok(format!(
        concat!(
            "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>",
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
            "<rdf:Description rdf:about=\"\" ",
            "xmlns:dc=\"http://purl.org/dc/elements/1.1/\" ",
            "xmlns:aux=\"http://ns.adobe.com/exif/1.0/aux/\" ",
            "xmlns:meais=\"https://meais.chat/ns/canvas/1.0/\" ",
            "aux:SerialNumber=\"{}\" meais:generation=\"{}\">",
            "<dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">{}</rdf:li>",
            "</rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>",
            "<?xpacket end=\"w\"?>"
        ),
        metadata.seed, generation, prompt
    ))
}

fn insert_jpeg_xmp(encoded: &[u8], packet: &[u8]) -> Result<Vec<u8>> {
    if !encoded.starts_with(&[0xff, 0xd8]) {
        return Err(ImagesError::invalid_input(
            "JPEG metadata",
            "the encoded image has no JPEG start-of-image marker",
        ));
    }
    let payload_length = XMP_HEADER.len().checked_add(packet.len()).ok_or_else(|| {
        ImagesError::invalid_input("JPEG metadata", "the XMP packet is too large")
    })?;
    let segment_length = payload_length.checked_add(2).ok_or_else(|| {
        ImagesError::invalid_input("JPEG metadata", "the XMP packet is too large")
    })?;
    let segment_length = u16::try_from(segment_length).map_err(|_| {
        ImagesError::invalid_input(
            "JPEG metadata",
            "the XMP packet exceeds the APP1 size limit",
        )
    })?;
    let mut output = Vec::with_capacity(encoded.len() + payload_length + 4);
    output.extend_from_slice(&encoded[..2]);
    output.extend_from_slice(&[0xff, 0xe1]);
    output.extend_from_slice(&segment_length.to_be_bytes());
    output.extend_from_slice(XMP_HEADER);
    output.extend_from_slice(packet);
    output.extend_from_slice(&encoded[2..]);
    Ok(output)
}

fn jpeg_xmp(mut bytes: &[u8]) -> Option<&[u8]> {
    if !bytes.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    bytes = &bytes[2..];
    while bytes.len() >= 4 {
        if bytes[0] != 0xff {
            return None;
        }
        let marker = bytes[1];
        if marker == 0xda || marker == 0xd9 {
            return None;
        }
        if marker == 0x01 || (0xd0..=0xd7).contains(&marker) {
            bytes = &bytes[2..];
            continue;
        }
        let length = usize::from(u16::from_be_bytes([bytes[2], bytes[3]]));
        if length < 2 || length + 2 > bytes.len() {
            return None;
        }
        let payload = &bytes[4..length + 2];
        if marker == 0xe1 && payload.starts_with(XMP_HEADER) {
            return Some(&payload[XMP_HEADER.len()..]);
        }
        bytes = &bytes[length + 2..];
    }
    None
}

fn insert_webp_xmp(encoded: &[u8], packet: &[u8]) -> Result<Vec<u8>> {
    let chunks = riff_chunks(encoded).ok_or_else(|| {
        ImagesError::invalid_input(
            "WebP metadata",
            "the encoded image is not a complete WebP file",
        )
    })?;
    let mut flags = 0x04_u8;
    let mut dimensions = None;
    let mut retained = Vec::new();
    for (name, payload) in chunks {
        match &name {
            b"VP8X" => {
                if payload.len() < 10 {
                    return Err(ImagesError::invalid_input(
                        "WebP metadata",
                        "the VP8X chunk is truncated",
                    ));
                }
                flags |= payload[0];
                dimensions = Some((1 + read_u24(&payload[4..7]), 1 + read_u24(&payload[7..10])));
            }
            b"XMP " => {}
            b"VP8L" if dimensions.is_none() => {
                dimensions = vp8l_dimensions(payload);
                retained.push((name, payload));
            }
            b"VP8 " if dimensions.is_none() => {
                dimensions = vp8_dimensions(payload);
                retained.push((name, payload));
            }
            _ => retained.push((name, payload)),
        }
    }
    let (width, height) = dimensions.ok_or_else(|| {
        ImagesError::invalid_input(
            "WebP metadata",
            "the WebP image dimensions could not be read",
        )
    })?;
    if width == 0 || height == 0 || width > 16_777_216 || height > 16_777_216 {
        return Err(ImagesError::invalid_input(
            "WebP metadata",
            "the WebP dimensions are outside the VP8X range",
        ));
    }

    let mut body = Vec::new();
    body.extend_from_slice(b"WEBP");
    let mut vp8x = Vec::with_capacity(10);
    vp8x.push(flags);
    vp8x.extend_from_slice(&[0, 0, 0]);
    vp8x.extend_from_slice(&(width - 1).to_le_bytes()[..3]);
    vp8x.extend_from_slice(&(height - 1).to_le_bytes()[..3]);
    push_riff_chunk(&mut body, *b"VP8X", &vp8x);
    for (name, payload) in retained {
        push_riff_chunk(&mut body, name, payload);
    }
    push_riff_chunk(&mut body, *b"XMP ", packet);
    let riff_size = u32::try_from(body.len()).map_err(|_| {
        ImagesError::invalid_input("WebP metadata", "the extended WebP file is too large")
    })?;
    let mut output = Vec::with_capacity(body.len() + 8);
    output.extend_from_slice(b"RIFF");
    output.extend_from_slice(&riff_size.to_le_bytes());
    output.extend_from_slice(&body);
    Ok(output)
}

fn webp_xmp(bytes: &[u8]) -> Option<&[u8]> {
    riff_chunks(bytes)?
        .into_iter()
        .find_map(|(name, payload)| (name == *b"XMP ").then_some(payload))
}

fn riff_chunks(mut bytes: &[u8]) -> Option<Vec<([u8; 4], &[u8])>> {
    if bytes.len() < 12 || !bytes.starts_with(b"RIFF") || &bytes[8..12] != b"WEBP" {
        return None;
    }
    let declared = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().ok()?)).ok()?;
    if declared.checked_add(8)? > bytes.len() {
        return None;
    }
    bytes = &bytes[12..declared + 8];
    let mut chunks = Vec::new();
    while !bytes.is_empty() {
        if bytes.len() < 8 {
            return None;
        }
        let name: [u8; 4] = bytes[..4].try_into().ok()?;
        let length = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().ok()?)).ok()?;
        let end = 8_usize.checked_add(length)?;
        if end > bytes.len() {
            return None;
        }
        chunks.push((name, &bytes[8..end]));
        let padded = end.checked_add(length % 2)?;
        if padded > bytes.len() {
            return None;
        }
        bytes = &bytes[padded..];
    }
    Some(chunks)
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

fn push_riff_chunk(output: &mut Vec<u8>, name: [u8; 4], payload: &[u8]) {
    output.extend_from_slice(&name);
    output.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    output.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        output.push(0);
    }
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn xml_unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, GenericImageView, Rgba, RgbaImage};

    use super::{embed_canvas_metadata, parse_canvas_metadata, CanvasPictureMetadata};
    use crate::canvas::output::encode_canvas_image;
    use crate::canvas::spec::{CanvasJobSpec, GenerationMode, LoraStackEntry, OutputFormat};

    fn metadata() -> CanvasPictureMetadata {
        let mut job = CanvasJobSpec::new("A <portrait> & \"landscape\"");
        job.negative_prompt = "blur & noise".into();
        job.seed = 42;
        job.mode = GenerationMode::Restyle;
        job.loras = vec![LoraStackEntry::new("portrait-style", 0.75)];
        CanvasPictureMetadata::from_job(&job)
    }

    #[test]
    fn jpeg_metadata_round_trips_and_preserves_decoding() {
        let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(19, 11, Rgba([1, 2, 3, 255])));
        let encoded = encode_canvas_image(&image, OutputFormat::Jpeg, 90).expect("JPEG");
        let embedded = embed_canvas_metadata(&encoded, OutputFormat::Jpeg, &metadata())
            .expect("JPEG metadata");
        assert_eq!(parse_canvas_metadata(&embedded), Some(metadata()));
        let decoded = image::load_from_memory(&embedded).expect("decodable JPEG");
        assert_eq!(decoded.dimensions(), (19, 11));
    }

    #[test]
    fn webp_metadata_builds_a_decodable_extended_container() {
        let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(23, 17, Rgba([4, 5, 6, 255])));
        let encoded = encode_canvas_image(&image, OutputFormat::Webp, 90).expect("WebP");
        let embedded = embed_canvas_metadata(&encoded, OutputFormat::Webp, &metadata())
            .expect("WebP metadata");
        assert_eq!(parse_canvas_metadata(&embedded), Some(metadata()));
        assert!(embedded.windows(4).any(|window| window == b"VP8X"));
        let decoded = image::load_from_memory(&embedded).expect("decodable WebP");
        assert_eq!(decoded.dimensions(), (23, 17));
    }

    #[test]
    fn images_without_xmp_have_no_canvas_metadata() {
        let image = DynamicImage::ImageRgba8(RgbaImage::new(2, 3));
        let encoded = encode_canvas_image(&image, OutputFormat::Webp, 90).expect("WebP");
        assert_eq!(parse_canvas_metadata(&encoded), None);
    }
}
