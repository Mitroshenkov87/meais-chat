use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use flacenc::{component::BitRepr, error::Verify};
use rubato::{
    audioadapter_buffers::direct::InterleavedSlice, Async, FixedAsync, Resampler,
    SincInterpolationParameters,
};
use serde::{Deserialize, Serialize};

use crate::{BooksError, Result};

const RUBATO_CHUNK_SIZE: usize = 1_024;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioBuffer {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl AudioBuffer {
    pub fn new(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Result<Self> {
        if sample_rate == 0 || channels == 0 {
            return Err(BooksError::invalid_input(
                "audio buffer",
                "sample rate and channel count must be positive",
            ));
        }
        if !samples.len().is_multiple_of(usize::from(channels)) {
            return Err(BooksError::invalid_input(
                "audio buffer",
                "interleaved samples do not contain a whole number of frames",
            ));
        }
        Ok(Self {
            samples,
            sample_rate,
            channels,
        })
    }

    pub fn silence(frames: usize, sample_rate: u32, channels: u16) -> Self {
        Self {
            samples: vec![0.0; frames.saturating_mul(usize::from(channels))],
            sample_rate,
            channels,
        }
    }

    pub fn frame_count(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    pub fn duration_seconds(&self) -> f64 {
        self.frame_count() as f64 / f64::from(self.sample_rate.max(1))
    }

    pub fn duration_ms(&self) -> u64 {
        (self.duration_seconds() * 1_000.0).round() as u64
    }

    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 || self.channels == 0 {
            return Err(BooksError::invalid_input(
                "audio buffer",
                "sample rate and channel count must be positive",
            ));
        }
        if !self
            .samples
            .len()
            .is_multiple_of(usize::from(self.channels))
        {
            return Err(BooksError::invalid_input(
                "audio buffer",
                "interleaved samples do not contain a whole number of frames",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioEncoding {
    Pcm16,
    Pcm24,
    Pcm32,
    Float32,
    Flac,
    Opus,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioMetadata {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
    pub duration_ms: u64,
    pub encoding: AudioEncoding,
}

fn parse_error(message: impl Into<String>) -> BooksError {
    BooksError::parse("WAV audio", message)
}

fn u16_at(bytes: &[u8], offset: usize) -> Result<u16> {
    let data = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| parse_error("unexpected end of file"))?;
    Ok(u16::from_le_bytes([data[0], data[1]]))
}

fn u32_at(bytes: &[u8], offset: usize) -> Result<u32> {
    let data = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| parse_error("unexpected end of file"))?;
    Ok(u32::from_le_bytes([data[0], data[1], data[2], data[3]]))
}

pub fn read_flac(path: impl AsRef<Path>) -> Result<AudioBuffer> {
    let path = path.as_ref();
    let mut reader = claxon::FlacReader::open(path)
        .map_err(|error| BooksError::parse("FLAC audio", format!("{}: {error}", path.display())))?;
    let info = reader.streaminfo();
    if info.bits_per_sample == 0 || info.bits_per_sample > 32 {
        return Err(BooksError::parse(
            "FLAC audio",
            format!("unsupported {}-bit sample depth", info.bits_per_sample),
        ));
    }
    let channels = u16::try_from(info.channels).map_err(|_| {
        BooksError::parse(
            "FLAC audio",
            format!("{}: invalid channel count", path.display()),
        )
    })?;
    let scale = (1_u64 << (info.bits_per_sample - 1)) as f64;
    let samples = reader
        .samples()
        .map(|sample| {
            sample
                .map(|value| (value as f64 / scale) as f32)
                .map_err(|error| {
                    BooksError::parse("FLAC audio", format!("{}: {error}", path.display()))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let audio = AudioBuffer {
        sample_rate: info.sample_rate,
        channels,
        samples,
    };
    audio.validate()?;
    Ok(audio)
}

/// Read generated FLAC intermediates or existing WAV narration clips.
pub fn read_audio(path: impl AsRef<Path>) -> Result<AudioBuffer> {
    let path = path.as_ref();
    fs::metadata(path)
        .map_err(|error| BooksError::io(format!("input audio file {}", path.display()), error))?;
    match path.extension().and_then(|extension| extension.to_str()) {
        Some(extension) if extension.eq_ignore_ascii_case("flac") => read_flac(path),
        Some(extension) if extension.eq_ignore_ascii_case("wav") => read_wav(path),
        Some(extension) if extension.eq_ignore_ascii_case("opus") => decode_opus(path),
        _ => Err(BooksError::invalid_input(
            "intermediate audio",
            format!("{} must be a FLAC, WAV, or Opus file", path.display()),
        )),
    }
}

/// Voice datasets may use Opus references. Decode those lossy source clips
/// through the already-required FFmpeg backend; generated intermediates remain FLAC.
fn decode_opus(path: &Path) -> Result<AudioBuffer> {
    let ffmpeg = crate::audiobook::export_run::discover_ffmpeg().ok_or_else(|| {
        BooksError::InvalidState("FFmpeg is required to read Opus voice clips".into())
    })?;
    let output = Command::new(&ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-",
        ])
        .output()
        .map_err(|error| BooksError::io("running FFmpeg Opus decoder", error))?;
    if !output.status.success() {
        return Err(BooksError::parse(
            "Opus audio",
            format!(
                "{}: {}",
                path.display(),
                String::from_utf8_lossy(&output.stderr)
            ),
        ));
    }
    let samples = output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    if samples.is_empty() || samples.len() * 4 != output.stdout.len() {
        return Err(BooksError::parse(
            "Opus audio",
            "no complete decoded samples",
        ));
    }
    let audio = AudioBuffer {
        sample_rate: 24_000,
        channels: 1,
        samples,
    };
    audio.validate()?;
    Ok(audio)
}

pub fn read_wav(path: impl AsRef<Path>) -> Result<AudioBuffer> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| BooksError::io(format!("reading WAV {}", path.display()), error))?;
    read_wav_bytes(&bytes)
        .map_err(|error| BooksError::parse("WAV audio", format!("{}: {error}", path.display())))
}

pub fn read_wav_bytes(bytes: &[u8]) -> Result<AudioBuffer> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(parse_error("missing RIFF/WAVE header"));
    }
    let mut format = None;
    let mut audio_data = None;
    let mut cursor = 12;
    while cursor + 8 <= bytes.len() {
        let id = &bytes[cursor..cursor + 4];
        let length = u32_at(bytes, cursor + 4)? as usize;
        let start = cursor + 8;
        let end = start
            .checked_add(length)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| parse_error("a RIFF chunk extends beyond the file"))?;
        if id == b"fmt " {
            format = Some(&bytes[start..end]);
        } else if id == b"data" {
            audio_data = Some(&bytes[start..end]);
        }
        cursor = end + (length & 1);
    }
    let format = format.ok_or_else(|| parse_error("missing fmt chunk"))?;
    let data = audio_data.ok_or_else(|| parse_error("missing data chunk"))?;
    if format.len() < 16 {
        return Err(parse_error("fmt chunk is too short"));
    }
    let mut encoding_tag = u16_at(format, 0)?;
    let channels = u16_at(format, 2)?;
    let sample_rate = u32_at(format, 4)?;
    let block_align = usize::from(u16_at(format, 12)?);
    let bits = u16_at(format, 14)?;
    if encoding_tag == 0xfffe && format.len() >= 40 {
        encoding_tag = u16_at(format, 24)?;
    }
    if channels == 0 || sample_rate == 0 || block_align == 0 {
        return Err(parse_error(
            "invalid sample rate, channel count, or block alignment",
        ));
    }
    let frame_bytes = usize::from(channels) * usize::from(bits.div_ceil(8));
    if frame_bytes == 0 || block_align < frame_bytes {
        return Err(parse_error("unsupported WAV block alignment"));
    }
    let complete_len = data.len() / block_align * block_align;
    let mut samples = Vec::with_capacity(complete_len / block_align * usize::from(channels));
    for frame in data[..complete_len].chunks_exact(block_align) {
        for channel in 0..usize::from(channels) {
            let offset = channel * usize::from(bits.div_ceil(8));
            let value = match (encoding_tag, bits) {
                (1, 8) => (f32::from(frame[offset]) - 128.0) / 128.0,
                (1, 16) => {
                    f32::from(i16::from_le_bytes([frame[offset], frame[offset + 1]])) / 32_768.0
                }
                (1, 24) => {
                    let raw = u32::from(frame[offset])
                        | (u32::from(frame[offset + 1]) << 8)
                        | (u32::from(frame[offset + 2]) << 16);
                    let signed = if raw & 0x80_0000 != 0 {
                        (raw | 0xff00_0000) as i32
                    } else {
                        raw as i32
                    };
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => {
                    let raw = i32::from_le_bytes([
                        frame[offset],
                        frame[offset + 1],
                        frame[offset + 2],
                        frame[offset + 3],
                    ]);
                    raw as f32 / 2_147_483_648.0
                }
                (3, 32) => {
                    let value = f32::from_le_bytes([
                        frame[offset],
                        frame[offset + 1],
                        frame[offset + 2],
                        frame[offset + 3],
                    ]);
                    if value.is_finite() {
                        value
                    } else {
                        0.0
                    }
                }
                (1, bits) => {
                    return Err(parse_error(format!(
                        "unsupported {bits}-bit integer PCM encoding"
                    )))
                }
                (3, bits) => {
                    return Err(parse_error(format!(
                        "unsupported {bits}-bit floating-point encoding"
                    )))
                }
                (tag, _) => return Err(parse_error(format!("unsupported WAV format tag {tag}"))),
            };
            samples.push(value);
        }
    }
    AudioBuffer::new(samples, sample_rate, channels)
}

pub fn pcm16_bytes(audio: &AudioBuffer) -> Result<Vec<u8>> {
    audio.validate()?;
    let data_len = audio
        .samples
        .len()
        .checked_mul(2)
        .and_then(|length| u32::try_from(length).ok())
        .ok_or_else(|| {
            BooksError::invalid_input("WAV output", "audio exceeds the RIFF size limit")
        })?;
    let riff_len = 36_u32.checked_add(data_len).ok_or_else(|| {
        BooksError::invalid_input("WAV output", "audio exceeds the RIFF size limit")
    })?;
    let mut output = Vec::with_capacity(riff_len as usize + 8);
    output.extend_from_slice(b"RIFF");
    output.extend_from_slice(&riff_len.to_le_bytes());
    output.extend_from_slice(b"WAVEfmt ");
    output.extend_from_slice(&16_u32.to_le_bytes());
    output.extend_from_slice(&1_u16.to_le_bytes());
    output.extend_from_slice(&audio.channels.to_le_bytes());
    output.extend_from_slice(&audio.sample_rate.to_le_bytes());
    let byte_rate = audio
        .sample_rate
        .checked_mul(u32::from(audio.channels))
        .and_then(|rate| rate.checked_mul(2))
        .ok_or_else(|| BooksError::invalid_input("WAV output", "byte rate overflow"))?;
    output.extend_from_slice(&byte_rate.to_le_bytes());
    output.extend_from_slice(&(audio.channels * 2).to_le_bytes());
    output.extend_from_slice(&16_u16.to_le_bytes());
    output.extend_from_slice(b"data");
    output.extend_from_slice(&data_len.to_le_bytes());
    for sample in &audio.samples {
        let sample = if sample.is_finite() { *sample } else { 0.0 };
        let encoded = (sample.clamp(-1.0, 1.0) * 32_768.0)
            .round()
            .clamp(-32_768.0, 32_767.0) as i16;
        output.extend_from_slice(&encoded.to_le_bytes());
    }
    Ok(output)
}

pub fn write_wav(path: impl AsRef<Path>, audio: &AudioBuffer) -> Result<()> {
    write_pcm16_wav(path, audio)
}

/// Write narration intermediates losslessly. WAV remains available for legacy
/// integration and final FLAC export, while new intermediates choose FLAC.
pub fn write_audio(path: impl AsRef<Path>, audio: &AudioBuffer) -> Result<()> {
    let path = path.as_ref();
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("flac"))
    {
        write_flac(path, audio)
    } else {
        write_wav(path, audio)
    }
}

pub fn write_flac(path: impl AsRef<Path>, audio: &AudioBuffer) -> Result<()> {
    let path = path.as_ref();
    audio.validate()?;
    let pcm = audio
        .samples
        .iter()
        .map(|sample| {
            let bounded = sample.clamp(-1.0, 1.0);
            if bounded >= 0.0 {
                (bounded * 32_767.0).round() as i32
            } else {
                (bounded * 32_768.0).round() as i32
            }
        })
        .collect::<Vec<_>>();
    let source = flacenc::source::MemSource::from_samples(
        &pcm,
        usize::from(audio.channels),
        16,
        audio.sample_rate as usize,
    );
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|error| {
            BooksError::InvalidState(format!("invalid FLAC encoder config: {error:?}"))
        })?;
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|error| BooksError::InvalidState(format!("encoding FLAC audio: {error}")))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|error| BooksError::InvalidState(format!("writing FLAC audio: {error}")))?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    }
    fs::write(path, sink.into_inner())
        .map_err(|error| BooksError::io(format!("writing FLAC {}", path.display()), error))
}

pub fn write_pcm16_wav(path: impl AsRef<Path>, audio: &AudioBuffer) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    }
    let bytes = pcm16_bytes(audio)?;
    let temporary = path.with_extension(format!("{}.tmp.wav", uuid::Uuid::new_v4()));
    fs::write(&temporary, bytes)
        .map_err(|error| BooksError::io(format!("writing WAV {}", temporary.display()), error))?;
    fs::rename(&temporary, path).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        BooksError::io(format!("publishing WAV {}", path.display()), error)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrimConfig {
    pub threshold_dbfs: f32,
    pub padding_ms: u64,
    pub frame_ms: u64,
    pub fade_ms: u64,
}

impl Default for TrimConfig {
    fn default() -> Self {
        Self {
            threshold_dbfs: -54.0,
            padding_ms: 85,
            frame_ms: 10,
            fade_ms: 25,
        }
    }
}

fn apply_raised_cosine_fades(
    samples: &mut [f32],
    channels: usize,
    sample_rate: u32,
    fade_in_ms: u64,
    fade_out_ms: u64,
) {
    if channels == 0 || sample_rate == 0 {
        return;
    }
    let frames = samples.len() / channels;
    if frames < 4 {
        return;
    }
    let fade_in = ((sample_rate as u64 * fade_in_ms / 1_000) as usize).min(frames / 2);
    let fade_out = ((sample_rate as u64 * fade_out_ms / 1_000) as usize).min(frames / 2);
    for index in 0..fade_in {
        let phase = std::f32::consts::PI * index as f32 / fade_in.max(1) as f32;
        let gain = 0.5 * (1.0 - phase.cos());
        for channel in 0..channels {
            samples[index * channels + channel] *= gain;
        }
    }
    for index in 0..fade_out {
        let phase = std::f32::consts::PI * index as f32 / fade_out.max(1) as f32;
        let gain = 0.5 * (1.0 - phase.cos());
        for channel in 0..channels {
            samples[(frames - 1 - index) * channels + channel] *= gain;
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrimmedAudio {
    pub audio: AudioBuffer,
    pub leading_frames: usize,
    pub trailing_frames: usize,
}

pub fn rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mean = samples
        .iter()
        .map(|sample| f64::from(*sample) * f64::from(*sample))
        .sum::<f64>()
        / samples.len() as f64;
    (20.0 * mean.sqrt().max(1e-12).log10()) as f32
}

pub fn peak_dbfs(samples: &[f32]) -> f32 {
    let peak = samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    20.0 * peak.max(1e-12).log10()
}

pub fn trim_silence(audio: &AudioBuffer, config: TrimConfig) -> Result<AudioBuffer> {
    Ok(trim_silence_detailed(audio, config)?.audio)
}

pub fn trim_silence_detailed(audio: &AudioBuffer, config: TrimConfig) -> Result<TrimmedAudio> {
    audio.validate()?;
    if !config.threshold_dbfs.is_finite() || config.frame_ms == 0 {
        return Err(BooksError::invalid_input(
            "silence trimming",
            "threshold must be finite and frame duration must be positive",
        ));
    }
    let channels = usize::from(audio.channels);
    let frames = audio.frame_count();
    let analysis = (audio.sample_rate as u64 * config.frame_ms / 1_000).max(1) as usize;
    let threshold = 10_f32.powf(config.threshold_dbfs / 20.0);
    let loud = |start: usize| {
        let end = (start + analysis).min(frames);
        if end <= start {
            return false;
        }
        let values = &audio.samples[start * channels..end * channels];
        let rms =
            (values.iter().map(|sample| sample * sample).sum::<f32>() / values.len() as f32).sqrt();
        rms > threshold
    };
    let first = (0..frames).step_by(analysis).find(|start| loud(*start));
    let last = (0..frames)
        .step_by(analysis)
        .rev()
        .find(|start| loud(*start));
    let (Some(first), Some(last)) = (first, last) else {
        return Ok(TrimmedAudio {
            audio: audio.clone(),
            leading_frames: 0,
            trailing_frames: 0,
        });
    };
    let padding = (audio.sample_rate as u64 * config.padding_ms / 1_000) as usize;
    let speech_end = (last + analysis).min(frames);
    let start = first.saturating_sub(padding);
    let end = (speech_end + padding).min(frames);
    let mut samples = audio.samples[start * channels..end * channels].to_vec();
    apply_raised_cosine_fades(
        &mut samples,
        channels,
        audio.sample_rate,
        config.fade_ms,
        config.fade_ms,
    );
    Ok(TrimmedAudio {
        audio: AudioBuffer {
            samples,
            sample_rate: audio.sample_rate,
            channels: audio.channels,
        },
        leading_frames: first - start,
        trailing_frames: end - speech_end,
    })
}

fn gain_for_db(dbfs: f32) -> f32 {
    10_f32.powf(dbfs / 20.0)
}

fn apply_gain(audio: &AudioBuffer, gain: f32, ceiling_dbfs: f32) -> AudioBuffer {
    let ceiling = gain_for_db(ceiling_dbfs.min(0.0));
    let mut output = audio.clone();
    for sample in &mut output.samples {
        *sample = (*sample * gain).clamp(-ceiling, ceiling);
    }
    output
}

pub fn normalize_peak(audio: &AudioBuffer, target_dbfs: f32) -> AudioBuffer {
    if !target_dbfs.is_finite() {
        return audio.clone();
    }
    let peak = audio
        .samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    if peak <= f32::EPSILON {
        return audio.clone();
    }
    let gain = gain_for_db(target_dbfs.clamp(-120.0, -1.0)) / peak;
    apply_gain(audio, gain, -1.0)
}

pub fn normalize_rms(audio: &AudioBuffer, target_dbfs: f32) -> AudioBuffer {
    if !target_dbfs.is_finite() {
        return audio.clone();
    }
    let rms = (audio
        .samples
        .iter()
        .map(|sample| sample * sample)
        .sum::<f32>()
        / audio.samples.len().max(1) as f32)
        .sqrt();
    if rms <= f32::EPSILON {
        return audio.clone();
    }
    let target = gain_for_db(target_dbfs);
    let current_peak = audio
        .samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    let gain = (target / rms).min(gain_for_db(-1.0) / current_peak.max(f32::EPSILON));
    apply_gain(audio, gain, -1.0)
}

pub fn normalize_loudness(audio: &AudioBuffer, target_lufs: f32) -> AudioBuffer {
    normalize_rms(audio, target_lufs)
}

pub fn convert_channels(audio: &AudioBuffer, channels: u16) -> Result<AudioBuffer> {
    if channels == 0 || channels > 2 {
        return Err(BooksError::invalid_input(
            "audio conversion",
            "output channels must be one or two",
        ));
    }
    if audio.channels == channels {
        return Ok(audio.clone());
    }
    let source_channels = usize::from(audio.channels);
    let target_channels = usize::from(channels);
    let mut samples = Vec::with_capacity(audio.frame_count() * target_channels);
    for frame in audio.samples.chunks_exact(source_channels) {
        if target_channels == 1 {
            samples.push(frame.iter().sum::<f32>() / source_channels as f32);
        } else if source_channels == 1 {
            samples.extend([frame[0], frame[0]]);
        } else {
            samples.extend([frame[0], frame[1]]);
        }
    }
    AudioBuffer::new(samples, audio.sample_rate, channels)
}

pub fn resample_linear(audio: &AudioBuffer, sample_rate: u32) -> Result<AudioBuffer> {
    if sample_rate == 0 {
        return Err(BooksError::invalid_input(
            "audio resampling",
            "sample rate must be positive",
        ));
    }
    if sample_rate == audio.sample_rate || audio.frame_count() == 0 {
        let mut output = audio.clone();
        output.sample_rate = sample_rate;
        return Ok(output);
    }
    let source_frames = audio.frame_count();
    let output_frames = ((source_frames as u128 * u128::from(sample_rate)
        + u128::from(audio.sample_rate) / 2)
        / u128::from(audio.sample_rate)) as usize;
    let channels = usize::from(audio.channels);
    let mut samples = vec![0.0; output_frames * channels];
    for output_index in 0..output_frames {
        let position = output_index as f64 * f64::from(audio.sample_rate) / f64::from(sample_rate);
        let left = (position.floor() as usize).min(source_frames - 1);
        let right = (left + 1).min(source_frames - 1);
        let fraction = (position - left as f64) as f32;
        for channel in 0..channels {
            let a = audio.samples[left * channels + channel];
            let b = audio.samples[right * channels + channel];
            samples[output_index * channels + channel] = a + (b - a) * fraction;
        }
    }
    AudioBuffer::new(samples, sample_rate, audio.channels)
}

pub fn resample_audio(audio: &AudioBuffer, sample_rate: u32) -> Result<AudioBuffer> {
    if sample_rate == 0 || sample_rate == audio.sample_rate || audio.frame_count() == 0 {
        return resample_linear(audio, sample_rate);
    }

    audio.validate()?;
    let channels = usize::from(audio.channels);
    let parameters = SincInterpolationParameters::default();
    let mut resampler = Async::<f32>::new_sinc(
        f64::from(sample_rate) / f64::from(audio.sample_rate),
        1.0,
        &parameters,
        RUBATO_CHUNK_SIZE,
        channels,
        FixedAsync::Input,
    )
    .map_err(|error| {
        BooksError::invalid_input(
            "audio resampling",
            format!("failed to initialize rubato: {error}"),
        )
    })?;
    if audio.frame_count() < resampler.input_frames_next() {
        return resample_linear(audio, sample_rate);
    }

    let input =
        InterleavedSlice::new(&audio.samples, channels, audio.frame_count()).map_err(|error| {
            BooksError::invalid_input(
                "audio resampling",
                format!("failed to prepare rubato input: {error}"),
            )
        })?;
    let output = resampler
        .process_all(&input, audio.frame_count(), None)
        .map_err(|error| {
            BooksError::invalid_input(
                "audio resampling",
                format!("rubato processing failed: {error}"),
            )
        })?;
    AudioBuffer::new(output.take_data(), sample_rate, audio.channels)
}

pub fn convert_audio(audio: &AudioBuffer, sample_rate: u32, channels: u16) -> Result<AudioBuffer> {
    resample_audio(&convert_channels(audio, channels)?, sample_rate)
}

pub fn silence_ms(duration_ms: u64, sample_rate: u32, channels: u16) -> AudioBuffer {
    let frames = (u128::from(sample_rate) * u128::from(duration_ms) / 1_000) as usize;
    AudioBuffer::silence(frames, sample_rate, channels)
}

pub fn concat_buffers(
    buffers: &[AudioBuffer],
    gaps_ms: &[u64],
    sample_rate: u32,
    channels: u16,
) -> Result<AudioBuffer> {
    if buffers.is_empty() {
        return Err(BooksError::invalid_input(
            "audio concatenation",
            "at least one input buffer is required",
        ));
    }
    let mut samples = Vec::new();
    for (index, buffer) in buffers.iter().enumerate() {
        if index > 0 {
            let gap = gaps_ms
                .get(index - 1)
                .or_else(|| gaps_ms.last())
                .copied()
                .unwrap_or(0);
            samples.extend(silence_ms(gap, sample_rate, channels).samples);
        }
        let mut converted = convert_audio(buffer, sample_rate, channels)?;
        if converted.frame_count() >= 64 {
            apply_raised_cosine_fades(
                &mut converted.samples,
                usize::from(channels),
                sample_rate,
                10,
                20,
            );
        }
        samples.extend(converted.samples);
    }
    AudioBuffer::new(samples, sample_rate, channels)
}

pub fn concat_wavs(
    paths: &[PathBuf],
    output: impl AsRef<Path>,
    gaps_ms: &[u64],
    sample_rate: u32,
    channels: u16,
) -> Result<AudioBuffer> {
    let buffers = paths.iter().map(read_audio).collect::<Result<Vec<_>>>()?;
    let joined = concat_buffers(&buffers, gaps_ms, sample_rate, channels)?;
    write_audio(output, &joined)?;
    Ok(joined)
}

pub fn join_chunks(
    paths: &[PathBuf],
    output: impl AsRef<Path>,
    pauses_ms: &[u64],
    trim_config: TrimConfig,
) -> Result<AudioBuffer> {
    if paths.is_empty() {
        return Err(BooksError::invalid_input(
            "chunk joining",
            "at least one WAV input is required",
        ));
    }
    let first = read_audio(&paths[0])?;
    let rate = first.sample_rate;
    let channels = first.channels;
    let mut joined = AudioBuffer::silence(0, rate, channels);
    let mut trailing_frames = 0;
    for (index, path) in paths.iter().enumerate() {
        let converted = convert_audio(&read_audio(path)?, rate, channels)?;
        let trimmed = trim_silence_detailed(&converted, trim_config)?;
        if index > 0 {
            let pause_ms = pauses_ms
                .get(index - 1)
                .or_else(|| pauses_ms.last())
                .copied()
                .unwrap_or(0);
            let desired = (u128::from(rate) * u128::from(pause_ms) / 1_000) as usize;
            let extra = desired.saturating_sub(trailing_frames + trimmed.leading_frames);
            joined
                .samples
                .resize(joined.samples.len() + extra * usize::from(channels), 0.0);
        }
        trailing_frames = trimmed.trailing_frames;
        joined.samples.extend(trimmed.audio.samples);
    }
    write_audio(output, &joined)?;
    Ok(joined)
}

pub fn is_flac_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(b"fLaC")
}

pub fn is_flac(path: impl AsRef<Path>) -> Result<bool> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
    Ok(is_flac_bytes(&bytes))
}

pub fn inspect_audio(path: impl AsRef<Path>) -> Result<AudioMetadata> {
    let path = path.as_ref();
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("opus"))
    {
        let audio = decode_opus(path)?;
        return Ok(AudioMetadata {
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            frames: audio.frame_count() as u64,
            duration_ms: audio.duration_ms(),
            encoding: AudioEncoding::Opus,
        });
    }
    let bytes = fs::read(path)
        .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
    if is_flac_bytes(&bytes) {
        return inspect_flac_bytes(&bytes);
    }
    let audio = read_wav_bytes(&bytes)?;
    let encoding = wav_encoding(&bytes).unwrap_or(AudioEncoding::Pcm16);
    Ok(AudioMetadata {
        sample_rate: audio.sample_rate,
        channels: audio.channels,
        frames: audio.frame_count() as u64,
        duration_ms: audio.duration_ms(),
        encoding,
    })
}

fn wav_encoding(bytes: &[u8]) -> Option<AudioEncoding> {
    let mut cursor = 12;
    while cursor + 8 <= bytes.len() {
        let length = u32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().ok()?) as usize;
        let start = cursor + 8;
        if &bytes[cursor..cursor + 4] == b"fmt " && start + 16 <= bytes.len() {
            let tag = u16::from_le_bytes(bytes[start..start + 2].try_into().ok()?);
            let bits = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().ok()?);
            return match (tag, bits) {
                (3, 32) => Some(AudioEncoding::Float32),
                (1, 24) => Some(AudioEncoding::Pcm24),
                (1, 32) => Some(AudioEncoding::Pcm32),
                _ => Some(AudioEncoding::Pcm16),
            };
        }
        cursor = start.checked_add(length + (length & 1))?;
    }
    None
}

pub fn inspect_flac_bytes(bytes: &[u8]) -> Result<AudioMetadata> {
    if !is_flac_bytes(bytes) || bytes.len() < 42 {
        return Err(BooksError::parse(
            "FLAC audio",
            "missing FLAC STREAMINFO header",
        ));
    }
    let mut cursor = 4;
    let streaminfo = loop {
        if cursor + 4 > bytes.len() {
            return Err(BooksError::parse("FLAC audio", "missing STREAMINFO block"));
        }
        let block_type = bytes[cursor] & 0x7f;
        let length = (usize::from(bytes[cursor + 1]) << 16)
            | (usize::from(bytes[cursor + 2]) << 8)
            | usize::from(bytes[cursor + 3]);
        let start = cursor + 4;
        let end = start
            .checked_add(length)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| BooksError::parse("FLAC audio", "invalid metadata block length"))?;
        if block_type == 0 {
            if length < 34 {
                return Err(BooksError::parse(
                    "FLAC audio",
                    "STREAMINFO block is too short",
                ));
            }
            break &bytes[start..end];
        }
        cursor = end;
    };
    let packed = streaminfo[10..18]
        .iter()
        .fold(0_u64, |value, byte| (value << 8) | u64::from(*byte));
    let sample_rate = (packed >> 44) as u32;
    let channels = ((packed >> 41) & 0x7) as u16 + 1;
    let frames = packed & 0x0f_ffff_ffff;
    if sample_rate == 0 {
        return Err(BooksError::parse("FLAC audio", "sample rate is zero"));
    }
    Ok(AudioMetadata {
        sample_rate,
        channels,
        frames,
        duration_ms: (frames as u128 * 1_000 / u128::from(sample_rate)) as u64,
        encoding: AudioEncoding::Flac,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frames: usize, rate: u32, channels: u16) -> AudioBuffer {
        let mut samples = Vec::with_capacity(frames * usize::from(channels));
        for index in 0..frames {
            let value = (index as f32 * 0.07).sin() * 0.25;
            for _ in 0..channels {
                samples.push(value);
            }
        }
        AudioBuffer::new(samples, rate, channels).unwrap()
    }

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
        let audio = AudioBuffer::new(samples, source_rate, 1).expect("source audio");
        let output = resample_audio(&audio, target_rate).expect("rubato resampling");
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
        let stereo = AudioBuffer::new(stereo_samples, 48_000, 2).expect("stereo audio");
        let mono = AudioBuffer::new(mono_samples, 48_000, 1).expect("mono audio");
        let stereo_output = resample_audio(&stereo, 32_000).expect("stereo resampling");
        let mono_output = resample_audio(&mono, 32_000).expect("mono resampling");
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
    fn short_buffer_resampling_uses_linear_fallback() {
        let empty = AudioBuffer::new(Vec::new(), 48_000, 1).expect("empty audio");
        assert!(resample_audio(&empty, 16_000)
            .expect("empty resampling")
            .samples
            .is_empty());
        let short = AudioBuffer::new(vec![0.0, 1.0], 2, 1).expect("short audio");
        assert_eq!(
            resample_audio(&short, 4).expect("short resampling"),
            resample_linear(&short, 4).expect("linear compatibility")
        );
        let single = AudioBuffer::new(vec![0.75], 4, 1).expect("single-frame audio");
        assert_eq!(
            resample_audio(&single, 8)
                .expect("single-frame resampling")
                .samples,
            vec![0.75, 0.75]
        );
    }

    #[test]
    fn wav_round_trip_and_format_decoding() {
        let original = tone(1_000, 24_000, 2);
        let bytes = pcm16_bytes(&original).unwrap();
        let decoded = read_wav_bytes(&bytes).unwrap();
        assert_eq!(decoded.sample_rate, 24_000);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.frame_count(), 1_000);
        assert!(decoded
            .samples
            .iter()
            .zip(&original.samples)
            .all(|(a, b)| (a - b).abs() < 0.00004));

        let mut float = Vec::from(&bytes[..20]);
        float.extend_from_slice(&3_u16.to_le_bytes());
        float.extend_from_slice(&1_u16.to_le_bytes());
        float.extend_from_slice(&24_000_u32.to_le_bytes());
        float.extend_from_slice(&96_000_u32.to_le_bytes());
        float.extend_from_slice(&4_u16.to_le_bytes());
        float.extend_from_slice(&32_u16.to_le_bytes());
        float.extend_from_slice(b"data");
        float.extend_from_slice(&16_u32.to_le_bytes());
        for value in [0.0_f32, 0.5, -0.5, 1.0] {
            float.extend_from_slice(&value.to_le_bytes());
        }
        let float_size = float.len() as u32 - 8;
        float[4..8].copy_from_slice(&float_size.to_le_bytes());
        assert_eq!(
            read_wav_bytes(&float).unwrap().samples,
            vec![0.0, 0.5, -0.5, 1.0]
        );
    }

    #[test]
    fn decodes_24_bit_pcm() {
        let mut bytes = Vec::from(&pcm16_bytes(&AudioBuffer::silence(0, 8_000, 1)).unwrap()[..20]);
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&8_000_u32.to_le_bytes());
        bytes.extend_from_slice(&24_000_u32.to_le_bytes());
        bytes.extend_from_slice(&3_u16.to_le_bytes());
        bytes.extend_from_slice(&24_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&6_u32.to_le_bytes());
        bytes.extend_from_slice(&[0, 0, 64, 0, 0, 192]);
        let size = bytes.len() as u32 - 8;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        let decoded = read_wav_bytes(&bytes).unwrap();
        assert!((decoded.samples[0] - 0.5).abs() < 1e-6);
        assert!((decoded.samples[1] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn trims_and_normalizes_audio() {
        let mut samples = vec![0.0; 2_400];
        samples.extend(tone(24_000, 24_000, 1).samples);
        samples.extend(vec![0.0; 4_800]);
        let audio = AudioBuffer::new(samples, 24_000, 1).unwrap();
        let trimmed = trim_silence(&audio, TrimConfig::default()).unwrap();
        assert!(trimmed.frame_count() >= 24_000);
        assert!(trimmed.frame_count() < 29_000);
        let normalized = normalize_peak(&trimmed, -3.0);
        assert!((peak_dbfs(&normalized.samples) + 3.0).abs() < 0.01);
        let rms = normalize_rms(&trimmed, -18.0);
        assert!(peak_dbfs(&rms.samples) <= -0.99);
    }

    #[test]
    fn concatenates_with_gaps_resampling_and_channel_conversion() {
        let a = tone(8_000, 8_000, 1);
        let b = tone(12_000, 24_000, 2);
        let joined = concat_buffers(&[a, b], &[500], 16_000, 2).unwrap();
        assert_eq!(joined.sample_rate, 16_000);
        assert_eq!(joined.channels, 2);
        assert!((joined.duration_seconds() - 2.0).abs() < 0.002);
        assert_eq!(joined.samples[16_000 * 2], 0.0);
        // Edge fade-out prevents abrupt "valve-shut" cutoff before the gap.
        let last_before_gap = joined.samples[16_000 * 2 - 1].abs();
        assert!(
            last_before_gap < 0.01,
            "expected smooth fade-out before gap, got {last_before_gap}"
        );
    }

    #[test]
    fn flac_streaminfo_is_inspected() {
        let mut bytes = Vec::from(b"fLaC");
        bytes.extend_from_slice(&[0x80, 0, 0, 34]);
        bytes.extend_from_slice(&[0; 34]);
        let packed = (24_000_u64 << 44) | (1_u64 << 41) | (15_u64 << 36) | 48_000_u64;
        for index in 0..8 {
            bytes[18 + index] = (packed >> (56 - index * 8)) as u8;
        }
        let info = inspect_flac_bytes(&bytes).unwrap();
        assert_eq!(info.sample_rate, 24_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.duration_ms, 2_000);
        assert!(is_flac_bytes(&bytes));
    }
}
