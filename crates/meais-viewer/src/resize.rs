use image::{imageops::FilterType, DynamicImage, Rgb, RgbImage};

use crate::tile::FloatImage;

use crate::{Result, ViewerError};

pub const MAX_OUTPUT_PIXELS: u64 = 80_000_000;

pub fn output_scale(scale: u32, double: bool) -> Result<u32> {
    if !matches!(scale, 2 | 4) {
        return Err(ViewerError::invalid_input("scale", "scale must be 2 or 4"));
    }
    let factor = if double { scale * scale } else { scale };
    if factor > 16 {
        return Err(ViewerError::invalid_input("scale", "scale is too large"));
    }
    Ok(factor)
}

pub fn lanczos_resize(image: &DynamicImage, scale: u32, double: bool) -> Result<DynamicImage> {
    let factor = output_scale(scale, double)?;
    let width = image
        .width()
        .checked_mul(factor)
        .ok_or_else(|| ViewerError::invalid_input("output size", "scale is too large"))?;
    let height = image
        .height()
        .checked_mul(factor)
        .ok_or_else(|| ViewerError::invalid_input("output size", "scale is too large"))?;
    if width == 0 || height == 0 || width as u64 * height as u64 > MAX_OUTPUT_PIXELS {
        return Err(ViewerError::invalid_input(
            "output size",
            "output would be empty or larger than 80 million pixels",
        ));
    }
    Ok(image.resize_exact(width, height, FilterType::Lanczos3))
}

/// How many native network passes are needed so the result is at least `factor`.
pub fn network_passes(factor: u32, native: u32) -> u32 {
    if native <= 1 {
        return 1;
    }
    let mut passes = 1;
    let mut produced = native;
    while produced < factor && passes < 4 {
        passes += 1;
        produced = produced.saturating_mul(native);
    }
    passes
}

/// Lanczos3 down to an exact size when a native pass overshot (4x network, 2x asked).
///
/// Values are treated as 0..1 floats, rounded to 8-bit for the resample like the legacy path.
pub fn lanczos_land(image: &FloatImage, width: u32, height: u32) -> Result<FloatImage> {
    if width == 0 || height == 0 || width as u64 * height as u64 > MAX_OUTPUT_PIXELS {
        return Err(ViewerError::invalid_input(
            "output size",
            "output would be empty or larger than 80 million pixels",
        ));
    }
    if image.channels != 3 {
        return Err(ViewerError::invalid_input(
            "image",
            "landing resize expects 3 channels",
        ));
    }
    if image.width == width && image.height == height {
        return Ok(image.clone());
    }
    let mut rgb = RgbImage::new(image.width, image.height);
    for y in 0..image.height {
        for x in 0..image.width {
            let base = ((y * image.width + x) * 3) as usize;
            let mut px = [0u8; 3];
            for (c, slot) in px.iter_mut().enumerate() {
                let v = image.data[base + c];
                *slot = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            rgb.put_pixel(x, y, Rgb(px));
        }
    }
    let resized = image::imageops::resize(&rgb, width, height, FilterType::Lanczos3);
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    for pixel in resized.pixels() {
        for c in pixel.0 {
            data.push(c as f32 / 255.0);
        }
    }
    FloatImage::new(width, height, 3, data)
}

/// Run `passes` native tiled passes through `infer`, then land on `factor` when overshot.
pub fn upscale_with_landing<F>(
    image: &FloatImage,
    mut infer: F,
    tile: u32,
    overlap: u32,
    native: u32,
    factor: u32,
) -> Result<FloatImage>
where
    F: FnMut(&FloatImage) -> Result<FloatImage>,
{
    if factor == 0 || native == 0 {
        return Err(ViewerError::invalid_input("scale", "scale must be >= 1"));
    }
    let passes = network_passes(factor, native);
    let mut produced = image.clone();
    let mut grown: u32 = 1;
    for _ in 0..passes {
        produced = crate::tile::upscale_tiled(&produced, &mut infer, tile, overlap, native)?;
        grown = grown.saturating_mul(native);
    }
    if grown != factor {
        let width = image
            .width
            .checked_mul(factor)
            .ok_or_else(|| ViewerError::invalid_input("output size", "the output is too large"))?;
        let height = image
            .height
            .checked_mul(factor)
            .ok_or_else(|| ViewerError::invalid_input("output size", "the output is too large"))?;
        produced = lanczos_land(&produced, width, height)?;
    }
    Ok(produced)
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, Rgba, RgbaImage};

    use super::{lanczos_land, lanczos_resize, network_passes, output_scale, upscale_with_landing};
    use crate::tile::FloatImage;

    #[test]
    fn output_scale_keeps_the_network_rule() {
        assert_eq!(output_scale(2, false).expect("2x"), 2);
        assert_eq!(output_scale(4, false).expect("4x"), 4);
        assert_eq!(output_scale(2, true).expect("double 2x"), 4);
        assert_eq!(output_scale(4, true).expect("double 4x"), 16);
        assert!(output_scale(3, false).is_err());
        assert!(output_scale(8, true).is_err());
    }

    #[test]
    fn lanczos_preserves_aspect_and_exact_dimensions() {
        let source = DynamicImage::ImageRgba8(RgbaImage::from_pixel(7, 3, Rgba([20, 40, 60, 255])));
        let output = lanczos_resize(&source, 2, true).expect("resize");
        assert_eq!((output.width(), output.height()), (28, 12));
    }

    #[test]
    fn passes_cover_the_requested_factor() {
        assert_eq!(network_passes(2, 4), 1);
        assert_eq!(network_passes(4, 4), 1);
        assert_eq!(network_passes(16, 4), 2);
        assert_eq!(network_passes(2, 2), 1);
        assert_eq!(network_passes(4, 2), 2);
    }

    #[test]
    fn four_x_network_lands_on_two_x() {
        let (w, h) = (10u32, 6u32);
        let data: Vec<f32> = (0..w * h * 3).map(|i| (i % 17) as f32 / 17.0).collect();
        let source = FloatImage::new(w, h, 3, data).expect("source");
        let out = upscale_with_landing(
            &source,
            |tile| {
                let (tw, th) = (tile.width * 4, tile.height * 4);
                let mut data = Vec::with_capacity((tw * th * 3) as usize);
                for y in 0..th {
                    for x in 0..tw {
                        let base = (((y / 4) * tile.width + x / 4) * 3) as usize;
                        data.extend_from_slice(&tile.data[base..base + 3]);
                    }
                }
                FloatImage::new(tw, th, 3, data)
            },
            8,
            0,
            4,
            2,
        )
        .expect("landing");
        assert_eq!((out.width, out.height), (20, 12));
        let same = upscale_with_landing(
            &source,
            |tile| {
                let (tw, th) = (tile.width * 4, tile.height * 4);
                let mut data = Vec::with_capacity((tw * th * 3) as usize);
                for y in 0..th {
                    for x in 0..tw {
                        let base = (((y / 4) * tile.width + x / 4) * 3) as usize;
                        data.extend_from_slice(&tile.data[base..base + 3]);
                    }
                }
                FloatImage::new(tw, th, 3, data)
            },
            8,
            0,
            4,
            4,
        )
        .expect("4x");
        assert_eq!((same.width, same.height), (40, 24));
    }

    #[test]
    fn landing_is_identity_at_target_size() {
        let image = FloatImage::new(2, 1, 3, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).expect("img");
        let landed = lanczos_land(&image, 2, 1).expect("land");
        assert_eq!(landed, image);
    }
}
