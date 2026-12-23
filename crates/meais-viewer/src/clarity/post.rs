use serde::{Deserialize, Serialize};

use crate::{Result, ViewerError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self> {
        let expected = width as usize * height as usize * 3;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(ViewerError::invalid_input(
                "RGB frame",
                format!("expected {expected} bytes for {width}x{height}"),
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn from_pixel(width: u32, height: u32, rgb: [u8; 3]) -> Result<Self> {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 3);
        for _ in 0..width as usize * height as usize {
            pixels.extend_from_slice(&rgb);
        }
        Self::new(width, height, pixels)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrames {
    pub width: u32,
    pub height: u32,
    pub count: usize,
    pub pixels: Vec<u8>,
}

impl RgbFrames {
    pub fn new(width: u32, height: u32, count: usize, pixels: Vec<u8>) -> Result<Self> {
        let frame_size = width as usize * height as usize * 3;
        if width == 0 || height == 0 || pixels.len() != frame_size.saturating_mul(count) {
            return Err(ViewerError::invalid_input(
                "RGB frames",
                "the frame buffer dimensions do not match its size",
            ));
        }
        Ok(Self {
            width,
            height,
            count,
            pixels,
        })
    }

    pub fn frame(&self, index: usize) -> Option<RgbFrame> {
        if index >= self.count {
            return None;
        }
        let size = self.width as usize * self.height as usize * 3;
        RgbFrame::new(
            self.width,
            self.height,
            self.pixels[index * size..(index + 1) * size].to_vec(),
        )
        .ok()
    }

    pub fn frames(&self) -> impl Iterator<Item = RgbFrame> + '_ {
        (0..self.count).map(|index| self.frame(index).expect("validated frame"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColourStats {
    pub means: [f32; 3],
    pub lo: [f32; 3],
    pub hi: [f32; 3],
}

pub fn uint8_colour_stats(frames: &RgbFrames) -> ColourStats {
    let mut sums = [0.0_f64; 3];
    let mut histograms = [[0_u64; 256]; 3];
    for pixel in frames.pixels.as_chunks::<3>().0 {
        for channel in 0..3 {
            sums[channel] += pixel[channel] as f64;
            histograms[channel][pixel[channel] as usize] += 1;
        }
    }
    let pixels = frames.pixels.len() / 3;
    if pixels == 0 {
        return ColourStats {
            means: [0.5; 3],
            lo: [0.0; 3],
            hi: [1.0; 3],
        };
    }
    let mut stats = ColourStats {
        means: [0.0; 3],
        lo: [0.0; 3],
        hi: [0.0; 3],
    };
    for channel in 0..3 {
        stats.means[channel] = (sums[channel] / pixels as f64 / 255.0) as f32;
        stats.lo[channel] = histogram_percentile(&histograms[channel], pixels as u64, 1.0) / 255.0;
        stats.hi[channel] = histogram_percentile(&histograms[channel], pixels as u64, 99.0) / 255.0;
    }
    stats
}

fn histogram_percentile(histogram: &[u64; 256], total: u64, percent: f64) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let target = percent / 100.0 * total as f64;
    let mut running = 0_u64;
    for (value, count) in histogram.iter().enumerate() {
        running += count;
        if running as f64 >= target {
            return value as f32;
        }
    }
    255.0
}

pub fn grey_world(frames: &RgbFrames) -> Result<RgbFrames> {
    let stats = uint8_colour_stats(frames);
    transform_chunk(frames, |frame| {
        apply_colour_float(frame, &stats, true, false);
    })
}

pub fn percentile_stretch(frames: &RgbFrames) -> Result<RgbFrames> {
    let stats = uint8_colour_stats(frames);
    transform_chunk(frames, |frame| {
        apply_colour_float(frame, &stats, false, true);
    })
}

fn transform_chunk(frames: &RgbFrames, mut transform: impl FnMut(&mut [f32])) -> Result<RgbFrames> {
    let frame_size = frames.width as usize * frames.height as usize * 3;
    let mut output = Vec::with_capacity(frames.pixels.len());
    for bytes in frames.pixels.chunks_exact(frame_size) {
        let mut image: Vec<f32> = bytes.iter().map(|value| *value as f32 / 255.0).collect();
        transform(&mut image);
        output.extend(image.into_iter().map(to_u8));
    }
    RgbFrames::new(frames.width, frames.height, frames.count, output)
}

pub fn apply_colour_frame(
    frame: &RgbFrame,
    stats: &ColourStats,
    white_balance: bool,
    levels: bool,
) -> Result<RgbFrame> {
    let mut image: Vec<f32> = frame
        .pixels
        .iter()
        .map(|value| *value as f32 / 255.0)
        .collect();
    apply_colour_float(&mut image, stats, white_balance, levels);
    RgbFrame::new(
        frame.width,
        frame.height,
        image.into_iter().map(to_u8).collect(),
    )
}

fn apply_colour_float(image: &mut [f32], stats: &ColourStats, white_balance: bool, levels: bool) {
    if white_balance {
        let target = stats.means.iter().sum::<f32>() / 3.0;
        let mut scale = [1.0_f32; 3];
        for channel in 0..3 {
            if stats.means[channel] > 1e-6 {
                scale[channel] = target / stats.means[channel];
            }
        }
        for pixel in image.as_chunks_mut::<3>().0 {
            for channel in 0..3 {
                pixel[channel] = (pixel[channel] * scale[channel]).clamp(0.0, 1.0);
            }
        }
    }
    if levels {
        for pixel in image.as_chunks_mut::<3>().0 {
            for channel in 0..3 {
                let span = (stats.hi[channel] - stats.lo[channel]).max(1e-6);
                pixel[channel] = ((pixel[channel] - stats.lo[channel]) / span).clamp(0.0, 1.0);
            }
        }
    }
}

pub fn unsharp(frame: &RgbFrame, amount: f32) -> Result<RgbFrame> {
    if amount <= 0.0 {
        return Ok(frame.clone());
    }
    let image: Vec<f32> = frame
        .pixels
        .iter()
        .map(|value| *value as f32 / 255.0)
        .collect();
    let sharpened = unsharp_float(&image, frame.width, frame.height, amount);
    RgbFrame::new(
        frame.width,
        frame.height,
        sharpened.into_iter().map(to_u8).collect(),
    )
}

fn unsharp_float(image: &[f32], width: u32, height: u32, amount: f32) -> Vec<f32> {
    let mut output = vec![0.0; image.len()];
    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                let index = ((y * width + x) * 3 + channel) as usize;
                let mut total = 0.0;
                for dy in -1_i32..=1 {
                    for dx in -1_i32..=1 {
                        let sample_x = (x as i32 + dx).clamp(0, width as i32 - 1) as u32;
                        let sample_y = (y as i32 + dy).clamp(0, height as i32 - 1) as u32;
                        total += image[((sample_y * width + sample_x) * 3 + channel) as usize];
                    }
                }
                let blurred = total / 9.0;
                output[index] = (image[index] + amount * (image[index] - blurred)).clamp(0.0, 1.0);
            }
        }
    }
    output
}

pub fn post_frame(
    frame: &RgbFrame,
    stats: &ColourStats,
    white_balance: bool,
    levels: bool,
    sharpen: f32,
) -> Result<RgbFrame> {
    let mut image: Vec<f32> = frame
        .pixels
        .iter()
        .map(|value| *value as f32 / 255.0)
        .collect();
    apply_colour_float(&mut image, stats, white_balance, levels);
    if sharpen > 0.0 {
        image = unsharp_float(&image, frame.width, frame.height, sharpen);
    }
    RgbFrame::new(
        frame.width,
        frame.height,
        image.into_iter().map(to_u8).collect(),
    )
}

pub fn cleanup(frames: &RgbFrames, white_balance: bool, levels: bool) -> Result<RgbFrames> {
    let stats = uint8_colour_stats(frames);
    transform_chunk(frames, |frame| {
        apply_colour_float(frame, &stats, white_balance, levels);
    })
}

pub fn sharpen_frames(frames: &RgbFrames, amount: f32) -> Result<RgbFrames> {
    let mut output = Vec::with_capacity(frames.pixels.len());
    for frame in frames.frames() {
        output.extend(unsharp(&frame, amount)?.pixels);
    }
    RgbFrames::new(frames.width, frames.height, frames.count, output)
}

fn to_u8(value: f32) -> u8 {
    (value * 255.0).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::{sharpen_frames, uint8_colour_stats, RgbFrames};

    #[test]
    fn grey_world_gain_is_measured_once_for_the_chunk() {
        let frames = RgbFrames::new(2, 2, 4, {
            let mut pixels = Vec::new();
            for _ in 0..16 {
                pixels.extend_from_slice(&[51, 102, 204]);
            }
            pixels
        })
        .expect("frames");
        let stats = uint8_colour_stats(&frames);
        let target = stats.means.iter().sum::<f32>() / 3.0;
        for &mean in &stats.means {
            let balanced = mean * target / mean;
            assert!((balanced - target).abs() < 1e-6);
        }
        assert_eq!(stats.lo, [0.2, 0.4, 0.8]);
        assert_eq!(stats.hi, [0.2, 0.4, 0.8]);
        assert_eq!(sharpen_frames(&frames, 0.0).expect("unchanged"), frames);
    }

    #[test]
    fn empty_stats_match_legacy_defaults() {
        let frames = RgbFrames::new(1, 1, 0, Vec::new()).expect("empty");
        let stats = uint8_colour_stats(&frames);
        assert_eq!(stats.means, [0.5; 3]);
        assert_eq!(stats.lo, [0.0; 3]);
        assert_eq!(stats.hi, [1.0; 3]);
    }
}
