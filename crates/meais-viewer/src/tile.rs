use serde::{Deserialize, Serialize};

use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FloatImage {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub data: Vec<f32>,
}

impl FloatImage {
    pub fn new(width: u32, height: u32, channels: u32, data: Vec<f32>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|size| size.checked_mul(channels as usize))
            .ok_or_else(|| ViewerError::invalid_input("image", "the image is too large"))?;
        if width == 0 || height == 0 || channels == 0 {
            return Err(ViewerError::invalid_input("image", "the image is empty"));
        }
        if data.len() != expected {
            return Err(ViewerError::invalid_input(
                "image",
                format!("the buffer has {} values, expected {expected}", data.len()),
            ));
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    pub fn from_pixel(width: u32, height: u32, channels: u32, value: f32) -> Result<Self> {
        let size = (width as usize)
            .checked_mul(height as usize)
            .and_then(|size| size.checked_mul(channels as usize))
            .ok_or_else(|| ViewerError::invalid_input("image", "the image is too large"))?;
        Self::new(width, height, channels, vec![value; size])
    }

    fn pixel(&self, x: u32, y: u32, channel: u32) -> f32 {
        self.data[((y * self.width + x) * self.channels + channel) as usize]
    }

    fn set(&mut self, x: u32, y: u32, channel: u32, value: f32) {
        let index = ((y * self.width + x) * self.channels + channel) as usize;
        self.data[index] = value;
    }
}

pub type BlendPiece = (u32, u32, FloatImage, Vec<f32>);

pub fn plan_tiles(width: u32, height: u32, tile: u32, overlap: u32) -> Result<Vec<TileBox>> {
    if width == 0 || height == 0 {
        return Err(ViewerError::invalid_input("image", "the image is empty"));
    }
    if tile == 0 {
        return Err(ViewerError::invalid_input("tile", "tile must be positive"));
    }
    let overlap = overlap.min(tile / 2);
    let stride = (tile - overlap).max(1);
    let xs = starts(width, tile, stride);
    let ys = starts(height, tile, stride);
    let mut boxes = Vec::with_capacity(xs.len().saturating_mul(ys.len()));
    for y in ys {
        for &x in &xs {
            boxes.push(TileBox {
                x,
                y,
                width: tile.min(width - x),
                height: tile.min(height - y),
            });
        }
    }
    Ok(boxes)
}

fn starts(length: u32, tile: u32, stride: u32) -> Vec<u32> {
    if length <= tile {
        return vec![0];
    }
    let last = length - tile;
    let mut values: Vec<u32> = (0..=last).step_by(stride as usize).collect();
    if values.last() != Some(&last) {
        values.push(last);
    }
    values
}

pub fn feather_axis(length: u32, overlap: u32, fade_start: bool, fade_end: bool) -> Vec<f32> {
    let mut weights = vec![1.0; length as usize];
    if overlap > 0 && overlap <= length {
        for index in 0..overlap as usize {
            let ramp = (index as f32 + 0.5) / overlap as f32;
            if fade_start {
                weights[index] *= ramp;
            }
            if fade_end {
                weights[length as usize - 1 - index] *= ramp;
            }
        }
    }
    weights
}

#[allow(clippy::too_many_arguments)]
pub fn feather(
    height: u32,
    width: u32,
    overlap: u32,
    fade_left: bool,
    fade_right: bool,
    fade_top: bool,
    fade_bottom: bool,
) -> Vec<f32> {
    let ys = feather_axis(height, overlap, fade_top, fade_bottom);
    let xs = feather_axis(width, overlap, fade_left, fade_right);
    let mut output = vec![0.0; height as usize * width as usize];
    for y in 0..height as usize {
        for x in 0..width as usize {
            output[y * width as usize + x] = ys[y] * xs[x];
        }
    }
    output
}

pub fn blend(height: u32, width: u32, channels: u32, pieces: &[BlendPiece]) -> Result<FloatImage> {
    let size = (height as usize)
        .checked_mul(width as usize)
        .and_then(|size| size.checked_mul(channels as usize))
        .ok_or_else(|| ViewerError::invalid_input("blend", "the output is too large"))?;
    let mut accumulated = vec![0.0; size];
    let mut coverage = vec![0.0; height as usize * width as usize];
    for (y, x, image, weight) in pieces {
        if image.channels != channels || weight.len() != (image.width * image.height) as usize {
            return Err(ViewerError::invalid_input(
                "blend",
                "piece dimensions do not match",
            ));
        }
        if x.checked_add(image.width).is_none_or(|right| right > width)
            || y.checked_add(image.height)
                .is_none_or(|bottom| bottom > height)
        {
            return Err(ViewerError::invalid_input(
                "blend",
                "a piece lies outside the canvas",
            ));
        }
        for tile_y in 0..image.height {
            for tile_x in 0..image.width {
                let source_pixel = (tile_y * image.width + tile_x) as usize;
                let output_pixel = ((tile_y + *y) * width + tile_x + *x) as usize;
                let weight = weight[source_pixel];
                coverage[output_pixel] += weight;
                for channel in 0..channels as usize {
                    accumulated[output_pixel * channels as usize + channel] +=
                        image.data[source_pixel * channels as usize + channel] * weight;
                }
            }
        }
    }
    for (index, value) in accumulated.iter_mut().enumerate() {
        *value /= coverage[index / channels as usize].max(1e-6);
    }
    FloatImage::new(width, height, channels, accumulated)
}

pub fn upscale_tiled<F>(
    image: &FloatImage,
    mut infer: F,
    tile: u32,
    overlap: u32,
    scale: u32,
) -> Result<FloatImage>
where
    F: FnMut(&FloatImage) -> Result<FloatImage>,
{
    if scale == 0 {
        return Err(ViewerError::invalid_input("scale", "scale must be >= 1"));
    }
    let boxes = plan_tiles(image.width, image.height, tile, overlap)?;
    let out_width = image
        .width
        .checked_mul(scale)
        .ok_or_else(|| ViewerError::invalid_input("scale", "the output is too large"))?;
    let out_height = image
        .height
        .checked_mul(scale)
        .ok_or_else(|| ViewerError::invalid_input("scale", "the output is too large"))?;
    let mut pieces = Vec::with_capacity(boxes.len());
    for tile_box in boxes {
        let padded = crop_padded(image, tile_box, tile, tile)?;
        let produced = infer(&padded)?;
        let expected_width = padded.width * scale;
        let expected_height = padded.height * scale;
        if produced.width != expected_width
            || produced.height != expected_height
            || produced.channels != image.channels
        {
            return Err(ViewerError::invalid_input(
                "network output",
                format!(
                    "the network returned {}x{}x{}, expected {}x{}x{}",
                    produced.width,
                    produced.height,
                    produced.channels,
                    expected_width,
                    expected_height,
                    image.channels
                ),
            ));
        }
        let crop_width = tile_box.width * scale;
        let crop_height = tile_box.height * scale;
        let produced = crop_padded(
            &produced,
            TileBox {
                x: 0,
                y: 0,
                width: crop_width,
                height: crop_height,
            },
            crop_width,
            crop_height,
        )?;
        let weight = feather(
            produced.height,
            produced.width,
            overlap.saturating_mul(scale),
            tile_box.x > 0,
            tile_box.x + tile_box.width < image.width,
            tile_box.y > 0,
            tile_box.y + tile_box.height < image.height,
        );
        pieces.push((tile_box.y * scale, tile_box.x * scale, produced, weight));
    }
    let mut output = blend(out_height, out_width, image.channels, &pieces)?;
    for value in &mut output.data {
        *value = value.clamp(0.0, 1.0);
    }
    Ok(output)
}

fn crop_padded(
    image: &FloatImage,
    tile_box: TileBox,
    target_width: u32,
    target_height: u32,
) -> Result<FloatImage> {
    let size = (target_width as usize)
        .checked_mul(target_height as usize)
        .and_then(|size| size.checked_mul(image.channels as usize))
        .ok_or_else(|| ViewerError::invalid_input("tile", "the tile is too large"))?;
    let mut output = FloatImage::new(target_width, target_height, image.channels, vec![0.0; size])?;
    for y in 0..target_height {
        let source_y = (tile_box.y + y.min(tile_box.height - 1)).min(image.height - 1);
        for x in 0..target_width {
            let source_x = (tile_box.x + x.min(tile_box.width - 1)).min(image.width - 1);
            for channel in 0..image.channels {
                let value = image.pixel(source_x, source_y, channel);
                output.set(x, y, channel, value);
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{blend, feather, plan_tiles, upscale_tiled, FloatImage};

    #[test]
    fn tiles_cover_every_pixel_and_stay_inside() {
        let boxes = plan_tiles(100, 40, 32, 8).expect("tile plan");
        let mut covered = vec![false; 100 * 40];
        for tile in boxes {
            assert!(tile.x + tile.width <= 100 && tile.y + tile.height <= 40);
            for y in tile.y..tile.y + tile.height {
                for x in tile.x..tile.x + tile.width {
                    covered[(y * 100 + x) as usize] = true;
                }
            }
        }
        assert!(covered.into_iter().all(|pixel| pixel));
    }

    #[test]
    fn shared_feather_edges_sum_to_one() {
        let left = feather(16, 32, 8, false, true, false, false);
        let right = feather(16, 32, 8, true, false, false, false);
        for y in 0..16 {
            for x in 0..8 {
                let a = left[y * 32 + 24 + x];
                let b = right[y * 32 + x];
                assert!((a + b - 1.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn identity_reconstructs_and_constant_scales() {
        let image = FloatImage::new(
            30,
            20,
            3,
            (0..30 * 20 * 3)
                .map(|value| value as f32 / 1800.0)
                .collect(),
        )
        .expect("image");
        let output = upscale_tiled(&image, |tile| Ok(tile.clone()), 16, 4, 1).expect("identity");
        assert!(output
            .data
            .iter()
            .zip(&image.data)
            .all(|(a, b)| (a - b).abs() < 1e-5));

        let flat = FloatImage::from_pixel(8, 8, 3, 0.5).expect("flat image");
        let scaled = upscale_tiled(
            &flat,
            |tile| {
                let mut data = Vec::new();
                for y in 0..tile.height {
                    for _ in 0..2 {
                        for x in 0..tile.width {
                            for _ in 0..2 {
                                let start = ((y * tile.width + x) * tile.channels) as usize;
                                data.extend_from_slice(&tile.data[start..start + 3]);
                            }
                        }
                    }
                }
                FloatImage::new(tile.width * 2, tile.height * 2, 3, data)
            },
            8,
            0,
            2,
        )
        .expect("scaled");
        assert_eq!((scaled.width, scaled.height), (16, 16));
        assert!(scaled.data.iter().all(|value| (*value - 0.5).abs() < 1e-6));
    }

    #[test]
    fn one_full_weight_piece_is_unchanged() {
        let image = FloatImage::from_pixel(4, 4, 3, 0.25).expect("image");
        let merged = blend(4, 4, 3, &[(0, 0, image.clone(), vec![1.0; 16])]).expect("blend");
        assert_eq!(merged, image);
    }
}
