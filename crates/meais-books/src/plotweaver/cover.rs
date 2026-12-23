use std::io::Cursor;
use std::path::Path;

use image::{DynamicImage, ImageFormat};

use crate::{BooksError, Result};

/// Read existing project covers. Conversion does not change the user's files.
pub fn detect_cover(directory: &Path) -> Result<Option<(Vec<u8>, String)>> {
    for extension in ["webp", "avif", "jpg", "jpeg", "png"] {
        let path = directory.join(format!("cover.{extension}"));
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            continue;
        }
        let bytes = std::fs::read(&path)
            .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
        // Validate, even when VXBook retains AVIF or JPEG in its original form.
        decode_cover(&bytes)?;
        return Ok(Some((bytes, extension.to_owned())));
    }
    Ok(None)
}

pub fn decode_cover(bytes: &[u8]) -> Result<DynamicImage> {
    if bytes.len() > 20 * 1024 * 1024 {
        return Err(BooksError::invalid_input(
            "book cover",
            "image exceeds 20 MiB",
        ));
    }
    let mut reader = image::ImageReader::new(Cursor::new(bytes));
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(20_000);
    limits.max_image_height = Some(20_000);
    limits.max_alloc = Some(512 * 1024 * 1024);
    reader.limits(limits);
    let reader = reader.with_guessed_format().map_err(|error| {
        BooksError::invalid_input("book cover", format!("cannot identify image: {error}"))
    })?;
    if !matches!(
        reader.format(),
        Some(ImageFormat::WebP | ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::Avif)
    ) {
        return Err(BooksError::invalid_input(
            "book cover",
            "expected WebP, AVIF, PNG, or JPEG",
        ));
    }
    reader
        .decode()
        .map_err(|error| BooksError::invalid_input("book cover", error.to_string()))
}

pub fn default_cover() -> Result<Vec<u8>> {
    let image = image::RgbImage::from_pixel(1200, 1600, image::Rgb([31, 40, 60]));
    let mut output = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut output, ImageFormat::WebP)
        .map_err(|error| {
            BooksError::InvalidState(format!("encoding default WebP cover: {error}"))
        })?;
    Ok(output.into_inner())
}

pub fn cover_for_epub(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut output = Cursor::new(Vec::new());
    decode_cover(bytes)?
        .write_to(&mut output, ImageFormat::WebP)
        .map_err(|error| BooksError::InvalidState(format!("encoding WebP book cover: {error}")))?;
    Ok(output.into_inner())
}

/// FB2 keeps existing PNG/JPEG bytes. Other supported images become JPEG.
pub fn cover_for_fb2(bytes: &[u8]) -> Result<(Vec<u8>, &'static str)> {
    let image = decode_cover(bytes)?;
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok((bytes.to_vec(), "image/png"));
    }
    if bytes.starts_with(b"\xff\xd8\xff") {
        return Ok((bytes.to_vec(), "image/jpeg"));
    }
    let mut output = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut output, 88);
    let rgb = image.to_rgb8();
    encoder
        .encode(
            &rgb,
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|error| BooksError::InvalidState(format!("encoding FB2 JPEG cover: {error}")))?;
    Ok((output, "image/jpeg"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn cover_formats_support_webp_epub_and_fb2_fallback() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(8, 12, Rgb([30, 80, 120])));
        for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let mut bytes = Cursor::new(Vec::new());
            image.write_to(&mut bytes, format).unwrap();
            decode_cover(bytes.get_ref()).unwrap();
            let webp = cover_for_epub(bytes.get_ref()).unwrap();
            assert!(webp.starts_with(b"RIFF"));
            assert!(decode_cover(&webp).is_ok());
            let (jpeg, mime) = cover_for_fb2(bytes.get_ref()).unwrap();
            assert!(
                bytes.get_ref().starts_with(b"\xff\xd8")
                    || bytes.get_ref().starts_with(b"\x89PNG")
                    || jpeg.starts_with(b"\xff\xd8")
            );
            assert!(matches!(mime, "image/png" | "image/jpeg"));
        }
        assert!(decode_cover(b"not an image").is_err());
    }
}
