use serde::{Deserialize, Serialize};

use crate::audiobook::audio::AudioBuffer;
use crate::{BooksError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WsolaConfig {
    pub window_ms: f32,
    pub overlap: f32,
    pub search_ms: f32,
}

impl Default for WsolaConfig {
    fn default() -> Self {
        Self {
            window_ms: 32.0,
            overlap: 0.5,
            search_ms: 12.0,
        }
    }
}

impl WsolaConfig {
    fn validate(self, sample_rate: u32) -> Result<(usize, usize, usize)> {
        if sample_rate == 0
            || !self.window_ms.is_finite()
            || !self.overlap.is_finite()
            || !self.search_ms.is_finite()
            || self.window_ms < 4.0
            || !(0.1..0.9).contains(&self.overlap)
            || self.search_ms < 0.0
        {
            return Err(BooksError::invalid_input(
                "WSOLA configuration",
                "window must be at least 4 ms, overlap between 0.1 and 0.9, and search nonnegative",
            ));
        }
        let window = ((self.window_ms * sample_rate as f32 / 1_000.0) as usize).max(4) / 2 * 2;
        let hop = ((window as f32 * (1.0 - self.overlap)).round() as usize).clamp(1, window - 1);
        let search = (self.search_ms * sample_rate as f32 / 1_000.0) as usize;
        Ok((window, hop, search))
    }
}

pub fn adjust_speed(samples: &[f32], sample_rate: u32, speed: f32) -> Result<Vec<f32>> {
    wsola(samples, sample_rate, speed, WsolaConfig::default())
}

pub fn wsola(
    samples: &[f32],
    sample_rate: u32,
    speed: f32,
    config: WsolaConfig,
) -> Result<Vec<f32>> {
    if !speed.is_finite() || !(0.5..=2.0).contains(&speed) {
        return Err(BooksError::invalid_input(
            "speaking pace",
            "speed must be between 0.5 and 2.0",
        ));
    }
    let (window, hop, search) = config.validate(sample_rate)?;
    if (speed - 1.0).abs() < f32::EPSILON || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let wanted = (samples.len() as f64 / f64::from(speed)).round() as usize;
    if samples.len() < window {
        return Ok(linear_duration(samples, wanted));
    }
    let padded = [&vec![0.0; search], samples, &vec![0.0; window + search * 2]].concat();
    let window_shape: Vec<f32> = (0..window)
        .map(|index| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * index as f32 / window as f32).cos())
        .collect();
    let frame_count = if wanted > window {
        (wanted - window).div_ceil(hop) + 1
    } else {
        1
    };
    let output_capacity = wanted + window + hop;
    let mut output = vec![0.0; output_capacity];
    let mut normalization = vec![0.0; output_capacity];
    let input_hop = hop as f64 * f64::from(speed);
    let mut previous = search;
    for frame_index in 0..frame_count {
        let target = (frame_index as f64 * input_hop).round() as usize + search;
        let position = if frame_index == 0 {
            target.min(padded.len() - window)
        } else {
            let natural_start = (previous + hop).min(padded.len() - window);
            let natural = &padded[natural_start..natural_start + window];
            let low = target.saturating_sub(search);
            let high = (target + search).min(padded.len() - window);
            let mut best_position = target.min(high);
            let mut best_score = f32::NEG_INFINITY;
            for candidate in low..=high {
                let segment = &padded[candidate..candidate + window];
                let mut score = 0.0;
                let mut energy = 0.0;
                for (left, right) in segment.iter().zip(natural) {
                    score += left * right;
                    energy += left * left;
                }
                score /= energy.sqrt().max(1e-6);
                if score > best_score {
                    best_score = score;
                    best_position = candidate;
                }
            }
            best_position
        };
        let output_start = frame_index * hop;
        if output_start >= wanted {
            break;
        }
        for index in 0..window {
            let destination = output_start + index;
            if destination >= output_capacity {
                break;
            }
            let weight = window_shape[index];
            output[destination] += padded[position + index] * weight;
            normalization[destination] += weight;
        }
        previous = position;
    }
    output.truncate(wanted);
    normalization.truncate(wanted);
    for (sample, weight) in output.iter_mut().zip(normalization) {
        if weight > 1e-6 {
            *sample /= weight;
        }
        *sample = sample.clamp(-1.0, 1.0);
    }
    Ok(output)
}

fn linear_duration(samples: &[f32], wanted: usize) -> Vec<f32> {
    if wanted == 0 || samples.is_empty() {
        return Vec::new();
    }
    (0..wanted)
        .map(|index| {
            let position = index as f64 * samples.len() as f64 / wanted as f64;
            let left = (position.floor() as usize).min(samples.len() - 1);
            let right = (left + 1).min(samples.len() - 1);
            let fraction = (position - left as f64) as f32;
            samples[left] + (samples[right] - samples[left]) * fraction
        })
        .collect()
}

pub fn adjust_buffer_speed(audio: &AudioBuffer, speed: f32) -> Result<AudioBuffer> {
    audio.validate()?;
    let channels = usize::from(audio.channels);
    let mut per_channel = Vec::with_capacity(channels);
    for channel in 0..channels {
        let samples: Vec<f32> = audio
            .samples
            .chunks_exact(channels)
            .map(|frame| frame[channel])
            .collect();
        per_channel.push(adjust_speed(&samples, audio.sample_rate, speed)?);
    }
    let frames = per_channel.first().map_or(0, Vec::len);
    let mut samples = Vec::with_capacity(frames * channels);
    for frame in 0..frames {
        for channel in &per_channel {
            samples.push(channel[frame]);
        }
    }
    AudioBuffer::new(samples, audio.sample_rate, audio.channels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wsola_scales_duration_without_resampling_pitch() {
        let rate = 16_000;
        let samples: Vec<f32> = (0..rate)
            .map(|index| {
                (index as f32 * 2.0 * std::f32::consts::PI * 220.0 / rate as f32).sin() * 0.4
            })
            .collect();
        for speed in [0.5, 1.25, 2.0] {
            let adjusted = adjust_speed(&samples, rate, speed).unwrap();
            let expected = (samples.len() as f32 / speed).round() as usize;
            assert_eq!(adjusted.len(), expected);
            assert!(adjusted.iter().all(|sample| sample.abs() <= 1.0));
        }
        assert_eq!(adjust_speed(&samples, rate, 1.0).unwrap(), samples);
    }

    #[test]
    fn multichannel_buffers_keep_interleaving() {
        let audio = AudioBuffer::new(
            (0..8_000)
                .flat_map(|index| {
                    let value = (index as f32 * 0.1).sin() * 0.2;
                    [value, value]
                })
                .collect(),
            16_000,
            2,
        )
        .unwrap();
        let adjusted = adjust_buffer_speed(&audio, 2.0).unwrap();
        assert_eq!(adjusted.channels, 2);
        assert_eq!(adjusted.frame_count(), 4_000);
    }
}
