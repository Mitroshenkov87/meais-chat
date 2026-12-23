use serde::{Deserialize, Serialize};

use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Condition {
    None,
    Deblock,
    Sigma,
}

pub fn deblock_level(quality_factor: f32) -> f32 {
    (100.0 - quality_factor.clamp(0.0, 100.0)) / 100.0
}

pub fn sigma_level(sigma: f32) -> f32 {
    sigma.clamp(0.0, 255.0) / 255.0
}

pub fn noise_map(count: usize, height: u32, width: u32, level: f32) -> Result<Vec<f32>> {
    if count == 0 || height == 0 || width == 0 {
        return Err(ViewerError::invalid_input(
            "noise map",
            "the noise map needs a positive batch and size",
        ));
    }
    let size = count
        .checked_mul(height as usize)
        .and_then(|size| size.checked_mul(width as usize))
        .ok_or_else(|| ViewerError::invalid_input("noise map", "the noise map is too large"))?;
    Ok(vec![level; size])
}

pub fn condition_nchw(
    frames_nhwc: &[f32],
    count: usize,
    height: u32,
    width: u32,
    condition: Condition,
    quality_factor: f32,
    sigma: f32,
) -> Result<Vec<f32>> {
    let pixels = count
        .checked_mul(height as usize)
        .and_then(|size| size.checked_mul(width as usize))
        .ok_or_else(|| ViewerError::invalid_input("frames", "the frame batch is too large"))?;
    if count == 0 || height == 0 || width == 0 || frames_nhwc.len() != pixels * 3 {
        return Err(ViewerError::invalid_input("frames", "expected NHWC RGB"));
    }
    let plane = height as usize * width as usize;
    let input_channels = if condition == Condition::None { 3 } else { 4 };
    let mut output = vec![0.0; pixels * input_channels];
    for frame in 0..count {
        for channel in 0..3 {
            for pixel in 0..plane {
                output[frame * input_channels * plane + channel * plane + pixel] =
                    frames_nhwc[(frame * plane + pixel) * 3 + channel];
            }
        }
        if condition != Condition::None {
            let level = match condition {
                Condition::Deblock => deblock_level(quality_factor),
                Condition::Sigma => sigma_level(sigma),
                Condition::None => unreachable!(),
            };
            let start = (frame * input_channels + 3) * plane;
            output[start..start + plane].fill(level);
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{condition_nchw, deblock_level, noise_map, sigma_level, Condition};

    #[test]
    fn levels_and_noise_map_match_model_contract() {
        assert!((deblock_level(40.0) - 0.6).abs() < 1e-6);
        assert!((sigma_level(15.0) - 15.0 / 255.0).abs() < 1e-6);
        let map = noise_map(2, 8, 8, 0.6).expect("map");
        assert_eq!(map.len(), 128);
        assert_eq!(map[0], map[64]);
        assert!(noise_map(0, 8, 8, 0.6).is_err());
    }

    #[test]
    fn condition_channel_matches_each_batch_row() {
        let output = condition_nchw(
            &vec![0.0; 2 * 8 * 8 * 3],
            2,
            8,
            8,
            Condition::Deblock,
            40.0,
            15.0,
        )
        .expect("conditioned");
        assert_eq!(output.len(), 2 * 4 * 8 * 8);
        assert_eq!(output[3 * 64], output[7 * 64]);
        assert!((output[3 * 64] - 0.6).abs() < 1e-6);
    }
}
