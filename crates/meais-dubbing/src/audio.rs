use std::{fs, path::Path};

use rubato::{
    audioadapter_buffers::direct::InterleavedSlice, Async, FixedAsync, Resampler,
    SincInterpolationParameters,
};
use serde::{Deserialize, Serialize};

use crate::{DubbingError, Result};

const RUBATO_CHUNK_SIZE: usize = 1_024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavSampleFormat {
    Pcm16,
    Float32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WavAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl WavAudio {
    pub fn new(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Result<Self> {
        let audio = Self {
            samples,
            sample_rate,
            channels,
        };
        audio.validate()?;
        Ok(audio)
    }

    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0
            || !matches!(self.channels, 1 | 2)
            || !self
                .samples
                .len()
                .is_multiple_of(usize::from(self.channels))
        {
            return Err(DubbingError::invalid_input(
                "WAV audio",
                "audio requires a positive sample rate, one or two channels, and complete frames",
            ));
        }
        Ok(())
    }

    pub fn frame_count(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    pub fn duration_sec(&self) -> f64 {
        self.frame_count() as f64 / f64::from(self.sample_rate.max(1))
    }

    pub fn mono_samples(&self) -> Vec<f32> {
        if self.channels == 1 {
            return self.samples.clone();
        }
        self.samples
            .chunks_exact(usize::from(self.channels))
            .map(|frame| frame.iter().sum::<f32>() / f32::from(self.channels))
            .collect()
    }

    pub fn slice_frames(&self, start: usize, end: usize) -> Self {
        let channels = usize::from(self.channels);
        let start = start.min(self.frame_count());
        let end = end.min(self.frame_count()).max(start);
        Self {
            samples: self.samples[start * channels..end * channels].to_vec(),
            sample_rate: self.sample_rate,
            channels: self.channels,
        }
    }

    pub fn range(&self, start_sec: f64, end_sec: f64) -> Self {
        let start = (start_sec.max(0.0) * f64::from(self.sample_rate)) as usize;
        let end = (end_sec.max(0.0) * f64::from(self.sample_rate)).max(start as f64) as usize;
        let channels = usize::from(self.channels);
        let mut samples = Vec::with_capacity((end - start) * channels);
        for frame in start..end {
            if frame < self.frame_count() {
                samples.extend_from_slice(&self.samples[frame * channels..(frame + 1) * channels]);
            } else {
                samples.resize(samples.len() + channels, 0.0);
            }
        }
        Self {
            samples,
            sample_rate: self.sample_rate,
            channels: self.channels,
        }
    }

    fn linear_resampled(&self, target_rate: u32) -> Result<Self> {
        self.validate()?;
        if target_rate == 0 {
            return Err(DubbingError::invalid_input(
                "audio resampling",
                "the target sample rate must be positive",
            ));
        }
        if target_rate == self.sample_rate || self.frame_count() == 0 {
            let mut output = self.clone();
            output.sample_rate = target_rate;
            return Ok(output);
        }
        let frames = self.frame_count() * target_rate as usize / self.sample_rate as usize;
        let channels = usize::from(self.channels);
        let mut samples = vec![0.0; frames * channels];
        for frame in 0..frames {
            let position = if frames <= 1 {
                0.0
            } else {
                frame as f64 * (self.frame_count() - 1) as f64 / (frames - 1) as f64
            };
            let left = position.floor() as usize;
            let right = (left + 1).min(self.frame_count() - 1);
            let fraction = (position - left as f64) as f32;
            for channel in 0..channels {
                let a = self.samples[left * channels + channel];
                let b = self.samples[right * channels + channel];
                samples[frame * channels + channel] = a + (b - a) * fraction;
            }
        }
        Ok(Self {
            samples,
            sample_rate: target_rate,
            channels: self.channels,
        })
    }

    pub fn resampled(&self, target_rate: u32) -> Result<Self> {
        self.validate()?;
        if target_rate == 0 {
            return Err(DubbingError::invalid_input(
                "audio resampling",
                "the target sample rate must be positive",
            ));
        }
        if target_rate == self.sample_rate || self.frame_count() == 0 {
            let mut output = self.clone();
            output.sample_rate = target_rate;
            return Ok(output);
        }

        let channels = usize::from(self.channels);
        let parameters = SincInterpolationParameters::default();
        let mut resampler = Async::<f32>::new_sinc(
            f64::from(target_rate) / f64::from(self.sample_rate),
            1.0,
            &parameters,
            RUBATO_CHUNK_SIZE,
            channels,
            FixedAsync::Input,
        )
        .map_err(|error| {
            DubbingError::invalid_input(
                "audio resampling",
                format!("failed to initialize rubato: {error}"),
            )
        })?;
        if self.frame_count() < resampler.input_frames_next() {
            return self.linear_resampled(target_rate);
        }

        let input = InterleavedSlice::new(&self.samples, channels, self.frame_count()).map_err(
            |error| {
                DubbingError::invalid_input(
                    "audio resampling",
                    format!("failed to prepare rubato input: {error}"),
                )
            },
        )?;
        let output = resampler
            .process_all(&input, self.frame_count(), None)
            .map_err(|error| {
                DubbingError::invalid_input(
                    "audio resampling",
                    format!("rubato processing failed: {error}"),
                )
            })?;
        Ok(Self {
            samples: output.take_data(),
            sample_rate: target_rate,
            channels: self.channels,
        })
    }
}

/// Decode a generated FLAC or a legacy WAV checkpoint without requiring an
/// external decoder
pub fn read_audio(path: impl AsRef<Path>) -> Result<WavAudio> {
    let path = path.as_ref();
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("flac"))
    {
        read_flac(path)
    } else {
        read_wav(path)
    }
}

pub fn read_flac(path: impl AsRef<Path>) -> Result<WavAudio> {
    let path = path.as_ref();
    let mut reader = claxon::FlacReader::open(path)
        .map_err(|error| DubbingError::FlacDecode(format!("{}: {error}", path.display())))?;
    let info = reader.streaminfo();
    let bits = info.bits_per_sample;
    if bits == 0 || bits > 32 {
        return Err(DubbingError::FlacDecode(format!(
            "unsupported {bits}-bit FLAC"
        )));
    }
    let channels = u16::try_from(info.channels)
        .map_err(|_| DubbingError::FlacDecode("invalid channel count".to_owned()))?;
    let scale = (1_u64 << (bits - 1)) as f64;
    let samples = reader
        .samples()
        .map(|sample| {
            sample
                .map(|value| (value as f64 / scale) as f32)
                .map_err(|error| DubbingError::FlacDecode(error.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(WavAudio {
        samples,
        sample_rate: info.sample_rate,
        channels,
    })
}

pub fn read_wav(path: impl AsRef<Path>) -> Result<WavAudio> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
    read_wav_bytes(&bytes)
}

pub fn read_wav_bytes(bytes: &[u8]) -> Result<WavAudio> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(DubbingError::parse("WAV audio", "missing RIFF/WAVE header"));
    }
    let mut format = None;
    let mut data = None;
    let mut offset = 12;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(
            bytes[offset + 4..offset + 8]
                .try_into()
                .expect("four bytes"),
        ) as usize;
        let start = offset + 8;
        let end = start
            .checked_add(size)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| {
                DubbingError::parse("WAV audio", "a chunk extends past the end of the file")
            })?;
        if id == b"fmt " {
            if size < 16 {
                return Err(DubbingError::parse(
                    "WAV audio",
                    "the format chunk is too short",
                ));
            }
            let mut encoding =
                u16::from_le_bytes(bytes[start..start + 2].try_into().expect("two bytes"));
            if encoding == 0xfffe && size >= 40 {
                encoding = u16::from_le_bytes(
                    bytes[start + 24..start + 26].try_into().expect("two bytes"),
                );
            }
            let channels =
                u16::from_le_bytes(bytes[start + 2..start + 4].try_into().expect("two bytes"));
            let sample_rate =
                u32::from_le_bytes(bytes[start + 4..start + 8].try_into().expect("four bytes"));
            let bits =
                u16::from_le_bytes(bytes[start + 14..start + 16].try_into().expect("two bytes"));
            format = Some((encoding, channels, sample_rate, bits));
        } else if id == b"data" {
            data = Some(&bytes[start..end]);
        }
        offset = end + size % 2;
    }
    let (encoding, channels, sample_rate, bits) =
        format.ok_or_else(|| DubbingError::parse("WAV audio", "missing format chunk"))?;
    let data = data.ok_or_else(|| DubbingError::parse("WAV audio", "missing sample data"))?;
    if !matches!(channels, 1 | 2) || sample_rate == 0 {
        return Err(DubbingError::parse(
            "WAV audio",
            "only nonempty mono or stereo audio is supported",
        ));
    }
    let samples = match (encoding, bits) {
        (1, 16) => {
            if data.len() % 2 != 0 {
                return Err(DubbingError::parse("WAV audio", "truncated 16-bit sample"));
            }
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|sample| f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32_768.0)
                .collect()
        }
        (3, 32) => {
            if data.len() % 4 != 0 {
                return Err(DubbingError::parse("WAV audio", "truncated 32-bit sample"));
            }
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|sample| f32::from_le_bytes(*sample))
                .collect()
        }
        _ => {
            return Err(DubbingError::parse(
                "WAV audio",
                "only 16-bit integer PCM and 32-bit floating-point PCM are supported",
            ))
        }
    };
    WavAudio::new(samples, sample_rate, channels)
}

pub fn write_wav(path: impl AsRef<Path>, audio: &WavAudio) -> Result<()> {
    write_wav_with_format(path, audio, WavSampleFormat::Pcm16)
}

pub fn write_wav_with_format(
    path: impl AsRef<Path>,
    audio: &WavAudio,
    format: WavSampleFormat,
) -> Result<()> {
    audio.validate()?;
    let path = path.as_ref();
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|error| DubbingError::io(format!("creating {}", parent.display()), error))?;
    }
    let (encoding, bits, bytes_per_sample) = match format {
        WavSampleFormat::Pcm16 => (1_u16, 16_u16, 2_usize),
        WavSampleFormat::Float32 => (3_u16, 32_u16, 4_usize),
    };
    let data_size = audio
        .samples
        .len()
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| DubbingError::invalid_input("WAV audio", "the audio is too large"))?;
    let data_size = u32::try_from(data_size).map_err(|_| {
        DubbingError::invalid_input("WAV audio", "the audio exceeds RIFF size limits")
    })?;
    let block_align = audio.channels * (bits / 8);
    let mut bytes = Vec::with_capacity(data_size as usize + 44);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36_u32.saturating_add(data_size)).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&encoding.to_le_bytes());
    bytes.extend_from_slice(&audio.channels.to_le_bytes());
    bytes.extend_from_slice(&audio.sample_rate.to_le_bytes());
    bytes.extend_from_slice(
        &(audio.sample_rate.saturating_mul(u32::from(block_align))).to_le_bytes(),
    );
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&bits.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_size.to_le_bytes());
    match format {
        WavSampleFormat::Pcm16 => {
            for sample in &audio.samples {
                let value = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        WavSampleFormat::Float32 => {
            for sample in &audio.samples {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
    }
    fs::write(path, bytes)
        .map_err(|error| DubbingError::io(format!("writing {}", path.display()), error))
}

pub fn read_audio_range(path: impl AsRef<Path>, start_sec: f64, end_sec: f64) -> Result<WavAudio> {
    Ok(read_audio(path)?.range(start_sec, end_sec))
}

pub fn read_wav_range(path: impl AsRef<Path>, start_sec: f64, end_sec: f64) -> Result<WavAudio> {
    Ok(read_wav(path)?.range(start_sec, end_sec))
}

pub fn linear_resample(samples: &[f32], source_rate: u32, target_rate: u32) -> Result<Vec<f32>> {
    Ok(WavAudio::new(samples.to_vec(), source_rate, 1)?
        .linear_resampled(target_rate)?
        .samples)
}

pub fn peak(samples: &[f32]) -> f32 {
    samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        0.0
    } else {
        (samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32).sqrt()
    }
}

pub fn loudness_match_gain(dub: &[f32], reference: &[f32]) -> f32 {
    let dub = rms(dub);
    let reference = rms(reference);
    if dub < 1e-6 || reference < 1e-6 {
        0.0
    } else {
        (20.0 * (reference / dub).log10()).clamp(-12.0, 12.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadConfig {
    pub frame_sec: f64,
    pub threshold_db: f32,
    pub min_speech_sec: f64,
    pub min_silence_sec: f64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_sec: 0.03,
            threshold_db: -38.0,
            min_speech_sec: 0.25,
            min_silence_sec: 0.3,
        }
    }
}

pub fn detect_speech_windows(samples: &[f32], sample_rate: u32) -> Vec<(f64, f64)> {
    detect_speech_windows_with_config(samples, sample_rate, &VadConfig::default())
}

pub fn detect_speech_windows_with_config(
    samples: &[f32],
    sample_rate: u32,
    config: &VadConfig,
) -> Vec<(f64, f64)> {
    if sample_rate == 0 || config.frame_sec <= 0.0 {
        return Vec::new();
    }
    let frame_size = (config.frame_sec * f64::from(sample_rate)) as usize;
    let frame_size = frame_size.max(1);
    let frames = samples.len() / frame_size;
    if frames == 0 {
        return Vec::new();
    }
    let db: Vec<f32> = samples[..frames * frame_size]
        .chunks_exact(frame_size)
        .map(|frame| 20.0 * (rms(frame) + 1e-12).log10())
        .collect();
    let mut sorted = db.clone();
    sorted.sort_by(f32::total_cmp);
    let reference = sorted[((frames - 1) as f64 * 0.95).round() as usize];
    if reference <= -60.0 {
        return Vec::new();
    }
    let threshold = reference + config.threshold_db / 2.0;
    let mut regions = Vec::new();
    let mut start = None;
    for (index, value) in db.iter().enumerate() {
        if *value > threshold {
            start.get_or_insert(index);
        } else if let Some(first) = start.take() {
            regions.push((
                first as f64 * config.frame_sec,
                index as f64 * config.frame_sec,
            ));
        }
    }
    if let Some(first) = start {
        regions.push((
            first as f64 * config.frame_sec,
            frames as f64 * config.frame_sec,
        ));
    }
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for region in regions {
        if let Some(previous) = merged.last_mut() {
            if region.0 - previous.1 < config.min_silence_sec {
                previous.1 = region.1;
                continue;
            }
        }
        merged.push(region);
    }
    merged.retain(|(start, end)| end - start >= config.min_speech_sec);
    for (start, end) in &mut merged {
        *start = (*start * 1_000.0).round() / 1_000.0;
        *end = (*end * 1_000.0).round() / 1_000.0;
    }
    merged
}

pub fn trim_silence(
    samples: &[f32],
    sample_rate: u32,
    threshold_db: f32,
    pad_sec: f64,
) -> Vec<f32> {
    let Some((start, end)) = silence_bounds(samples, sample_rate, threshold_db, pad_sec) else {
        return if 20.0 * (rms(samples) + 1e-9).log10() <= threshold_db && !samples.is_empty() {
            Vec::new()
        } else {
            samples.to_vec()
        };
    };
    samples[start..end].to_vec()
}

fn silence_bounds(
    samples: &[f32],
    sample_rate: u32,
    threshold_db: f32,
    pad_sec: f64,
) -> Option<(usize, usize)> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let frame_size = ((f64::from(sample_rate) * 0.01) as usize).max(1);
    let frames = samples.len() / frame_size;
    if frames == 0 {
        return None;
    }
    let mut active = samples[..frames * frame_size]
        .chunks_exact(frame_size)
        .enumerate()
        .filter(|(_, frame)| 20.0 * (rms(frame) + 1e-9).log10() > threshold_db)
        .map(|(index, _)| index);
    let first = active.next()?;
    let last = active.next_back().unwrap_or(first);
    let pad = (pad_sec.max(0.0) * f64::from(sample_rate)) as usize;
    let start = first.saturating_mul(frame_size).saturating_sub(pad);
    let end = ((last + 1) * frame_size + pad).min(samples.len());
    Some((start, end))
}

pub fn trim_wav_silence(audio: &WavAudio, threshold_db: f32, pad_sec: f64) -> WavAudio {
    let mono = audio.mono_samples();
    if let Some((start, end)) = silence_bounds(&mono, audio.sample_rate, threshold_db, pad_sec) {
        audio.slice_frames(start, end)
    } else if !mono.is_empty() && 20.0 * (rms(&mono) + 1e-9).log10() <= threshold_db {
        audio.slice_frames(0, 0)
    } else {
        audio.clone()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DialogueMixWindow {
    pub start_sec: f64,
    pub end_sec: f64,
}

impl DialogueMixWindow {
    pub fn new(start_sec: f64, end_sec: f64) -> Self {
        Self { start_sec, end_sec }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DubbedLineAudio {
    pub id: usize,
    pub placement_sec: f64,
    pub keep_original: bool,
    pub audio: WavAudio,
}

impl DubbedLineAudio {
    pub fn new(id: usize, placement_sec: f64, audio: WavAudio) -> Self {
        Self {
            id,
            placement_sec,
            keep_original: false,
            audio,
        }
    }
}

pub fn compute_ducking_envelope(
    frame_count: usize,
    sample_rate: u32,
    windows: &[DialogueMixWindow],
    range_start_sec: f64,
) -> Vec<f32> {
    let mut envelope = vec![0.0_f32; frame_count];
    if sample_rate == 0 {
        return envelope;
    }
    let ramp = (0.08 * f64::from(sample_rate)) as isize;
    let ramp = ramp.max(1);
    for window in windows {
        let a = ((window.start_sec - range_start_sec) * f64::from(sample_rate)) as isize;
        let b = ((window.end_sec - range_start_sec) * f64::from(sample_rate)) as isize;
        if b <= 0 || a >= frame_count as isize {
            continue;
        }
        for index in a.max(0)..b.min(frame_count as isize) {
            envelope[index as usize] = 1.0;
        }
        for step in 0..ramp {
            let before = a - ramp + step;
            if before >= 0 && before < frame_count as isize {
                envelope[before as usize] =
                    envelope[before as usize].max(step as f32 / ramp as f32);
            }
            let after = b + step;
            if after >= 0 && after < frame_count as isize {
                envelope[after as usize] =
                    envelope[after as usize].max(1.0 - step as f32 / ramp as f32);
            }
        }
    }
    envelope
}

pub fn mix_dialogue_windows(
    original: &WavAudio,
    windows: &[DialogueMixWindow],
    lines: &[DubbedLineAudio],
    original_volume: f32,
    dub_gain_db: f32,
) -> Result<WavAudio> {
    original.validate()?;
    let active_windows: Vec<_> = windows
        .iter()
        .copied()
        .filter(|window| {
            !lines.iter().any(|line| {
                if !line.keep_original {
                    return false;
                }
                let overlap = window
                    .end_sec
                    .min(line.placement_sec + line.audio.duration_sec())
                    - window.start_sec.max(line.placement_sec);
                overlap > 0.5 * (window.end_sec - window.start_sec)
            })
        })
        .collect();
    let envelope = compute_ducking_envelope(
        original.frame_count(),
        original.sample_rate,
        &active_windows,
        0.0,
    );
    let channels = usize::from(original.channels);
    let duck = original_volume.max(0.12);
    let mut mixed = original.clone();
    for frame in 0..original.frame_count() {
        let gain = 1.0 - envelope[frame] + duck * envelope[frame];
        for channel in 0..channels {
            mixed.samples[frame * channels + channel] *= gain;
        }
    }
    let dub_gain = 10_f32.powf(dub_gain_db / 20.0);
    for line in lines {
        if line.keep_original {
            continue;
        }
        line.audio.validate()?;
        let audio = if line.audio.sample_rate == original.sample_rate {
            line.audio.clone()
        } else {
            line.audio.resampled(original.sample_rate)?
        };
        let start = (line.placement_sec * f64::from(original.sample_rate)) as isize;
        let source_channels = usize::from(audio.channels);
        for (frame_index, frame) in audio.samples.chunks_exact(source_channels).enumerate() {
            let target = start + frame_index as isize;
            if target < 0 || target >= original.frame_count() as isize {
                continue;
            }
            for channel in 0..channels {
                let sample = if source_channels == 1 {
                    frame[0]
                } else {
                    frame[channel]
                };
                mixed.samples[target as usize * channels + channel] += sample * dub_gain;
            }
        }
    }
    let audio_peak = peak(&mixed.samples);
    if audio_peak > 0.98 {
        let gain = 0.98 / audio_peak;
        for sample in &mut mixed.samples {
            *sample *= gain;
        }
    }
    Ok(mixed)
}

pub fn compute_chunk_bounds(total_sec: f64, chunk_sec: f64) -> Vec<(f64, f64)> {
    if total_sec <= 0.0 || chunk_sec <= 0.0 || !total_sec.is_finite() || !chunk_sec.is_finite() {
        return Vec::new();
    }
    let mut output = Vec::new();
    let mut start = 0.0;
    while start < total_sec - 1e-6 {
        output.push((start, total_sec.min(start + chunk_sec)));
        start += chunk_sec;
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rubato_resampling_preserves_sine_quality() {
        let source_rate = 48_000;
        let target_rate = 44_100;
        let frequency = 440.0_f64;
        let samples = (0..source_rate as usize)
            .map(|index| {
                (2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(source_rate))
                    .sin() as f32
            })
            .collect();
        let audio = WavAudio::new(samples, source_rate, 1).expect("source audio");
        let output = audio.resampled(target_rate).expect("rubato resampling");
        assert_eq!(output.sample_rate, target_rate);
        assert_eq!(output.frame_count(), target_rate as usize);
        let measured = output
            .samples
            .iter()
            .enumerate()
            .skip(1_024)
            .take(40_000)
            .map(|(index, sample)| {
                // The 256-tap filter has 117.5 output frames of delay at this
                // ratio; process_all can only trim the 117 whole-frame portion.
                let expected = (2.0 * std::f64::consts::PI * frequency * (index as f64 + 0.5)
                    / f64::from(target_rate))
                .sin() as f32;
                f64::from((sample - expected).powi(2))
            })
            .sum::<f64>();
        let error = (measured / 40_000.0).sqrt();
        assert!(error < 0.005, "sine-wave RMSE was {error}");
    }

    #[test]
    fn rubato_resampling_preserves_stereo_channels() {
        let mono_samples: Vec<f32> = (0..2_048)
            .map(|index| (index as f32 * 0.05).sin())
            .collect();
        let stereo_samples = mono_samples
            .iter()
            .flat_map(|sample| [*sample, -*sample])
            .collect();
        let stereo = WavAudio::new(stereo_samples, 48_000, 2).expect("stereo audio");
        let mono = WavAudio::new(mono_samples, 48_000, 1).expect("mono audio");
        let stereo_output = stereo.resampled(32_000).expect("stereo resampling");
        let mono_output = mono.resampled(32_000).expect("mono resampling");
        assert_eq!(stereo_output.channels, 2);
        assert_eq!(stereo_output.frame_count(), mono_output.frame_count());
        for (frame, expected) in stereo_output
            .samples
            .as_chunks::<2>()
            .0
            .iter()
            .zip(mono_output.samples)
        {
            assert!((frame[0] - expected).abs() < 1e-6);
            assert!((frame[1] + expected).abs() < 1e-6);
        }
    }

    #[test]
    fn short_buffer_resampling_falls_back_to_linear_interpolation() {
        let empty = WavAudio::new(Vec::new(), 48_000, 1).expect("empty audio");
        assert!(empty
            .resampled(16_000)
            .expect("empty resampling")
            .samples
            .is_empty());
        let single = WavAudio::new(vec![0.75], 4, 1).expect("single-frame audio");
        assert_eq!(
            single
                .resampled(8)
                .expect("single-frame resampling")
                .samples,
            vec![0.75, 0.75]
        );
        assert_eq!(
            linear_resample(&[0.0, 1.0], 2, 4).expect("linear compatibility"),
            vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
        );
    }

    #[test]
    fn pcm16_and_float_wavs_round_trip_mono_and_stereo() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mono = WavAudio::new(vec![-1.0, -0.25, 0.0, 0.5, 1.0], 16_000, 1).expect("audio");
        let pcm = directory.path().join("mono.wav");
        write_wav(&pcm, &mono).expect("write PCM");
        let decoded = read_wav(&pcm).expect("read PCM");
        assert_eq!(decoded.channels, 1);
        assert!(decoded
            .samples
            .iter()
            .zip(&mono.samples)
            .all(|(a, b)| (a - b).abs() < 0.0001));
        let stereo = WavAudio::new(vec![0.1, -0.1, 0.2, -0.2], 48_000, 2).expect("audio");
        let float = directory.path().join("stereo.wav");
        write_wav_with_format(&float, &stereo, WavSampleFormat::Float32).expect("write float");
        assert_eq!(read_wav(float).expect("read float"), stereo);
    }

    #[test]
    fn ffmpeg_flac_intermediates_and_legacy_wavs_are_decoded() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            return;
        }
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("legacy.wav");
        let flac = directory.path().join("intermediate.flac");
        let audio = WavAudio::new(vec![0.0, 0.25, -0.5, 1.0], 16_000, 1).expect("audio");
        write_wav(&source, &audio).expect("legacy WAV");
        let conversion = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i"])
            .arg(&source)
            .args(["-c:a", "flac"])
            .arg(&flac)
            .output()
            .expect("generate FLAC");
        assert!(conversion.status.success(), "{:?}", conversion.stderr);
        let legacy = read_audio(&source).expect("legacy WAV");
        assert_eq!(legacy.channels, audio.channels);
        assert_eq!(legacy.sample_rate, audio.sample_rate);
        assert!(legacy
            .samples
            .iter()
            .zip(&audio.samples)
            .all(|(actual, expected)| (actual - expected).abs() < 0.0001));
        let decoded = read_audio(&flac).expect("read FLAC");
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.frame_count(), audio.frame_count());
        assert!(decoded
            .samples
            .iter()
            .zip(audio.samples)
            .all(|(actual, expected)| (actual - expected).abs() < 0.0001));
    }

    #[test]
    fn rejects_invalid_wav_data() {
        assert!(read_wav_bytes(b"not wave").is_err());
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("bad.wav");
        let audio = WavAudio::new(vec![0.0], 8_000, 1).expect("audio");
        write_wav(&path, &audio).expect("write");
        let mut bytes = fs::read(path).expect("bytes");
        bytes[20] = 2;
        bytes[21] = 0;
        assert!(read_wav_bytes(&bytes).is_err());
    }

    #[test]
    fn range_slices_and_zero_pads_and_resampling_is_linear() {
        let audio = WavAudio::new(vec![0.0, 0.5, 1.0], 2, 1).expect("audio");
        let range = audio.range(0.5, 2.5);
        assert_eq!(range.samples, vec![0.5, 1.0, 0.0, 0.0]);
        let resampled = linear_resample(&[0.0, 1.0], 2, 4).expect("resampling");
        assert_eq!(resampled, vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]);
        let stereo = WavAudio::new(vec![0.0, 1.0, 1.0, 0.0], 2, 2).expect("stereo");
        assert_eq!(stereo.resampled(4).expect("resampling").frame_count(), 4);
    }

    #[test]
    fn measurements_and_loudness_gain_are_bounded() {
        assert_eq!(peak(&[-0.5, 0.25]), 0.5);
        assert!((rms(&[0.5, 0.5]) - 0.5).abs() < 1e-6);
        assert_eq!(loudness_match_gain(&[0.1, 0.1], &[0.2, 0.2]), 6.0206003);
        assert_eq!(loudness_match_gain(&[], &[0.2]), 0.0);
        assert_eq!(loudness_match_gain(&[0.001, 0.001], &[1.0, 1.0]), 12.0);
    }

    #[test]
    fn energy_vad_detects_and_merges_speech() {
        let rate = 1_000;
        let mut samples = vec![0.0; rate];
        samples.extend(vec![0.5; 400]);
        samples.extend(vec![0.0; 100]);
        samples.extend(vec![0.4; 400]);
        samples.extend(vec![0.0; 600]);
        let windows = detect_speech_windows(&samples, rate as u32);
        assert_eq!(windows, vec![(0.99, 1.92)]);
        assert!(detect_speech_windows(&[0.0; 1_000], rate as u32).is_empty());
    }

    #[test]
    fn silence_trimming_keeps_padding_and_handles_all_silence() {
        let mut samples = vec![0.0; 200];
        samples.extend(vec![0.5; 200]);
        samples.extend(vec![0.0; 200]);
        let trimmed = trim_silence(&samples, 1_000, -45.0, 0.04);
        assert_eq!(trimmed.len(), 280);
        assert!(trim_silence(&samples[..200], 1_000, -45.0, 0.04).is_empty());
        let stereo = WavAudio::new(
            samples
                .into_iter()
                .flat_map(|sample| [sample, sample])
                .collect(),
            1_000,
            2,
        )
        .expect("stereo");
        assert_eq!(trim_wav_silence(&stereo, -45.0, 0.04).frame_count(), 280);
    }

    #[test]
    fn envelope_ramps_and_mix_preserves_audio_outside_windows() {
        let rate = 100;
        let original = WavAudio::new(vec![0.2; 400], rate, 1).expect("original");
        let line =
            DubbedLineAudio::new(1, 1.0, WavAudio::new(vec![0.3; 50], rate, 1).expect("line"));
        let mixed = mix_dialogue_windows(
            &original,
            &[DialogueMixWindow::new(1.0, 2.0)],
            &[line],
            0.0,
            0.0,
        )
        .expect("mix");
        assert_eq!(&mixed.samples[..50], &original.samples[..50]);
        assert!(mixed.samples[110] > 0.3);
        assert_eq!(&mixed.samples[320..], &original.samples[320..]);
        let envelope =
            compute_ducking_envelope(400, rate, &[DialogueMixWindow::new(1.0, 2.0)], 0.0);
        assert_eq!(envelope[50], 0.0);
        assert_eq!(envelope[110], 1.0);
        assert!(envelope[95] > 0.0 && envelope[95] < 1.0);
    }

    #[test]
    fn mixing_converts_channels_limits_peaks_and_computes_chunks() {
        let original = WavAudio::new([0.4, -0.4].repeat(100), 100, 2).expect("original");
        let line =
            DubbedLineAudio::new(1, 0.0, WavAudio::new(vec![0.9; 100], 100, 1).expect("line"));
        let mixed = mix_dialogue_windows(&original, &[], &[line], 0.0, 0.0).expect("mix");
        assert!(peak(&mixed.samples) <= 0.98);
        assert_eq!(
            compute_chunk_bounds(65.0, 30.0),
            vec![(0.0, 30.0), (30.0, 60.0), (60.0, 65.0)]
        );
        assert!(compute_chunk_bounds(0.0, 30.0).is_empty());
    }

    #[test]
    fn keep_original_lines_disable_overlapping_ducking_windows() {
        let original = WavAudio::new(vec![0.2; 200], 100, 1).expect("original");
        let mut song =
            DubbedLineAudio::new(1, 0.0, WavAudio::new(vec![0.8; 200], 100, 1).expect("song"));
        song.keep_original = true;
        let mixed = mix_dialogue_windows(
            &original,
            &[DialogueMixWindow::new(0.0, 1.0)],
            &[song],
            0.0,
            0.0,
        )
        .expect("mix");
        assert_eq!(mixed, original);
    }
}
