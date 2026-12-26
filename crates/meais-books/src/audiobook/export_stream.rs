//! Bounded-memory audiobook assembly and export.
//!
//! A 48 kHz stereo f32 audiobook is 691 MB per hour. Keep the complete book
//! on disk instead: one converted source clip and small I/O buffers are the
//! only substantial allocations made while assembling it.

use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::Command,
};

use uuid::Uuid;

use crate::audiobook::{
    assembly::{ffmpeg_loudness_filter, ChapterMarker},
    audio::{convert_audio, read_audio, AudioBuffer},
    model::ExportFormat,
};
use crate::{BooksError, Result};

use super::{ExportChapter, ExportOptions};

struct StreamingPcm {
    writer: BufWriter<File>,
    sample_rate: u32,
    channels: u16,
    frames: u64,
}

impl StreamingPcm {
    fn create(path: &Path, options: &ExportOptions) -> Result<Self> {
        let file = File::create(path)
            .map_err(|error| BooksError::io(format!("creating {}", path.display()), error))?;
        Ok(Self {
            writer: BufWriter::new(file),
            sample_rate: options.sample_rate,
            channels: options.channels,
            frames: 0,
        })
    }

    fn duration_ms(&self) -> u64 {
        self.frames.saturating_mul(1_000) / u64::from(self.sample_rate)
    }

    fn write_audio(&mut self, audio: AudioBuffer) -> Result<()> {
        audio.validate()?;
        let converted = convert_audio(&audio, self.sample_rate, self.channels)?;
        self.write_samples(&converted.samples)
    }

    fn write_silence(&mut self, samples: u64) -> Result<()> {
        let silence = [0_u8; 8 * 1_024 * 4];
        let mut remaining = samples;
        while remaining > 0 {
            let count = usize::try_from(remaining.min(8 * 1_024)).unwrap_or(8 * 1_024);
            self.write_raw(&silence[..count * 4], count)?;
            remaining -= count as u64;
        }
        Ok(())
    }

    fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        self.write_raw(bytemuck::cast_slice(samples), samples.len())
    }

    fn write_raw(&mut self, bytes: &[u8], samples: usize) -> Result<()> {
        self.writer
            .write_all(bytes)
            .map_err(|error| BooksError::io("writing streamed audiobook PCM", error))?;
        self.frames = self
            .frames
            .checked_add(samples as u64 / u64::from(self.channels))
            .ok_or_else(|| BooksError::InvalidState("audiobook sample count overflow".into()))?;
        Ok(())
    }
}

/// Decode and convert each clip once, writing it directly to the staging
/// stream. Chapter marks use the actual number of frames written, not encoder
/// metadata, so they are identical for every output format.
pub(super) fn assemble_chapters(
    chapters: &[ExportChapter],
    directory: &Path,
    options: &ExportOptions,
) -> Result<(PathBuf, Vec<ChapterMarker>, u64)> {
    let raw_path = directory.join("book.f32le");
    let mut output = StreamingPcm::create(&raw_path, options)?;
    let mut markers = Vec::with_capacity(chapters.len());
    for (chapter_index, chapter) in chapters.iter().enumerate() {
        if chapter.wav_files.is_empty() {
            return Err(BooksError::invalid_input(
                "audio export",
                format!("chapter `{}` has no audio", chapter.title),
            ));
        }
        let start_ms = output.duration_ms();
        for (index, path) in chapter.wav_files.iter().enumerate() {
            if !path.is_file() {
                return Err(BooksError::NotFound {
                    kind: "input audio file".into(),
                    id: path.display().to_string(),
                });
            }
            let audio = read_audio(path).or_else(|error| {
                let legacy = path.with_extension("wav");
                if path
                    .extension()
                    .is_some_and(|extension| extension == "flac")
                    && legacy.is_file()
                {
                    read_audio(legacy)
                } else {
                    Err(error)
                }
            })?;
            // Decode + resample/channel conversion, then append. There is no
            // intermediate encode and no concatenation AudioBuffer here.
            output.write_audio(audio)?;
            if index + 1 < chapter.wav_files.len() {
                let frames = options
                    .paragraph_silence_ms
                    .saturating_mul(u64::from(options.sample_rate))
                    / 1_000;
                output.write_silence(frames.saturating_mul(u64::from(options.channels)))?;
            }
        }
        markers.push(ChapterMarker {
            chapter_id: Uuid::new_v4(),
            title: chapter.title.clone(),
            start_ms,
            end_ms: output.duration_ms(),
        });
        if chapter_index + 1 < chapters.len() {
            let frames = options
                .chapter_silence_ms
                .saturating_mul(u64::from(options.sample_rate))
                / 1_000;
            output.write_silence(frames.saturating_mul(u64::from(options.channels)))?;
        }
    }
    output
        .writer
        .flush()
        .map_err(|error| BooksError::io("flushing streamed audiobook PCM", error))?;
    let duration_ms = output.duration_ms();
    Ok((raw_path, markers, duration_ms))
}

pub(super) fn write_wav(
    raw: &Path,
    output: &Path,
    options: &ExportOptions,
    duration_ms: u64,
) -> Result<()> {
    if options.normalize {
        normalize_pcm_inplace(raw, options)?;
    }
    let reader = BufReader::new(
        File::open(raw)
            .map_err(|error| BooksError::io(format!("opening {}", raw.display()), error))?,
    );
    let data_bytes = reader
        .get_ref()
        .metadata()
        .map_err(|error| BooksError::io(format!("inspecting {}", raw.display()), error))?
        .len();
    let bytes_per_frame = u64::from(options.channels) * 4;
    if data_bytes % bytes_per_frame != 0
        || (data_bytes / bytes_per_frame).saturating_mul(1_000) / u64::from(options.sample_rate)
            != duration_ms
    {
        return Err(BooksError::InvalidState(
            "streamed audiobook PCM length does not match its chapter markers".into(),
        ));
    }
    let data_bytes = data_bytes / 2;
    if data_bytes > u64::from(u32::MAX) - 36 {
        return write_rf64(reader, output, options, data_bytes);
    }
    // Preserve the original 16-bit WAV format using bounded conversion chunks.
    let data_len = u32::try_from(data_bytes)
        .map_err(|_| BooksError::InvalidState("WAV data exceeds 32-bit RIFF length".into()))?;
    let file = File::create(output)
        .map_err(|error| BooksError::io(format!("creating {}", output.display()), error))?;
    let mut writer = BufWriter::new(file);
    let byte_rate = options
        .sample_rate
        .saturating_mul(u32::from(options.channels) * 2);
    writer
        .write_all(b"RIFF")
        .and_then(|()| writer.write_all(&(data_len + 36).to_le_bytes()))
        .and_then(|()| writer.write_all(b"WAVEfmt "))
        .and_then(|()| writer.write_all(&16_u32.to_le_bytes()))
        .and_then(|()| writer.write_all(&1_u16.to_le_bytes()))
        .and_then(|()| writer.write_all(&options.channels.to_le_bytes()))
        .and_then(|()| writer.write_all(&options.sample_rate.to_le_bytes()))
        .and_then(|()| writer.write_all(&byte_rate.to_le_bytes()))
        .and_then(|()| writer.write_all(&(options.channels * 2).to_le_bytes()))
        .and_then(|()| writer.write_all(&16_u16.to_le_bytes()))
        .and_then(|()| writer.write_all(b"data"))
        .and_then(|()| writer.write_all(&data_len.to_le_bytes()))
        .map_err(|error| BooksError::io("writing streaming WAV header", error))?;
    copy_raw_as_pcm16(reader, &mut writer, data_bytes)?;
    writer
        .flush()
        .map_err(|error| BooksError::io("flushing streaming WAV", error))
}

/// RF64 handles WAVs whose data exceeds the ordinary 32-bit RIFF length.
fn write_rf64(
    reader: BufReader<File>,
    output: &Path,
    options: &ExportOptions,
    data_bytes: u64,
) -> Result<()> {
    let riff_size = 80 + data_bytes + data_bytes % 2;
    let sample_frames = data_bytes / (u64::from(options.channels) * 2);
    let mut header = Vec::with_capacity(80);
    header.extend_from_slice(b"RF64");
    header.extend_from_slice(&u32::MAX.to_le_bytes());
    header.extend_from_slice(b"WAVEds64");
    header.extend_from_slice(&28_u32.to_le_bytes());
    header.extend_from_slice(&riff_size.to_le_bytes());
    header.extend_from_slice(&data_bytes.to_le_bytes());
    header.extend_from_slice(&sample_frames.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&16_u32.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes());
    header.extend_from_slice(&options.channels.to_le_bytes());
    header.extend_from_slice(&options.sample_rate.to_le_bytes());
    header.extend_from_slice(
        &(options
            .sample_rate
            .saturating_mul(u32::from(options.channels) * 2))
        .to_le_bytes(),
    );
    header.extend_from_slice(&(options.channels * 2).to_le_bytes());
    header.extend_from_slice(&16_u16.to_le_bytes());
    header.extend_from_slice(b"data");
    header.extend_from_slice(&u32::MAX.to_le_bytes());
    let file = File::create(output)
        .map_err(|error| BooksError::io(format!("creating {}", output.display()), error))?;
    let mut writer = BufWriter::new(file);
    writer
        .write_all(&header)
        .map_err(|error| BooksError::io("writing RF64 header", error))?;
    copy_raw_as_pcm16(reader, &mut writer, data_bytes)?;
    writer
        .flush()
        .map_err(|error| BooksError::io("flushing RF64 audiobook", error))
}

fn copy_raw_as_pcm16(
    mut reader: impl Read,
    writer: &mut impl Write,
    mut data_bytes: u64,
) -> Result<()> {
    let mut samples = vec![0.0_f32; 8_192];
    let mut encoded = Vec::with_capacity(samples.len() * 2);
    while data_bytes > 0 {
        let count = (samples.len() * 4).min(usize::try_from(data_bytes * 2).unwrap_or(usize::MAX));
        reader
            .read_exact(&mut bytemuck::cast_slice_mut(&mut samples)[..count])
            .map_err(|error| BooksError::io("reading streaming WAV PCM", error))?;
        encoded.extend(
            samples[..count / 4]
                .iter()
                .map(|sample| {
                    let sample = if sample.is_finite() { *sample } else { 0.0 };
                    (sample.clamp(-1.0, 1.0) * 32_768.0)
                        .round()
                        .clamp(-32_768.0, 32_767.0) as i16
                })
                .map(i16::to_le_bytes),
        );
        writer
            .write_all(bytemuck::cast_slice(encoded.as_slice()))
            .map_err(|error| BooksError::io("writing streaming WAV PCM", error))?;
        encoded.clear();
        data_bytes -= (count / 2) as u64;
    }
    Ok(())
}

pub(super) fn run_ffmpeg(
    ffmpeg: &Path,
    parent: &Path,
    raw_audio: &Path,
    markers: &[ChapterMarker],
    output: &Path,
    format: ExportFormat,
    options: &ExportOptions,
) -> Result<()> {
    let metadata = parent.join(format!(".meais-export-{}.ffmeta", Uuid::new_v4()));
    fs::write(&metadata, super::ffmetadata(markers))
        .map_err(|error| BooksError::io(format!("writing {}", metadata.display()), error))?;
    let mut command = Command::new(ffmpeg);
    command.args(["-y", "-hide_banner", "-loglevel", "error"]);
    // Consume the existing f32 stream directly. Do not encode a temporary
    // FLAC and decode it again before producing the requested audiobook.
    command
        .args(["-f", "f32le", "-ar"])
        .arg(options.sample_rate.to_string())
        .args(["-ac"])
        .arg(options.channels.to_string())
        .arg("-i")
        .arg(raw_audio)
        .args(["-f", "ffmetadata", "-i"])
        .arg(&metadata)
        .args(["-map", "0:a:0", "-map_metadata", "1", "-map_chapters", "1"]);
    if options.normalize {
        command.args(normalization_arguments(format, options));
    }
    command.args(encoding_arguments(format, options));
    let result = command.arg(output).output();
    let process = result
        .map_err(|error| BooksError::io(format!("running ffmpeg {}", ffmpeg.display()), error))?;
    if !process.status.success() {
        let _ = fs::remove_file(output);
        return Err(BooksError::InvalidState(format!(
            "ffmpeg failed with status {}: {}",
            process.status,
            String::from_utf8_lossy(&process.stderr).trim()
        )));
    }
    if !output.is_file() {
        return Err(BooksError::InvalidState(
            "ffmpeg completed without creating the output file".into(),
        ));
    }
    Ok(())
}

pub(super) fn normalization_arguments(
    format: ExportFormat,
    options: &ExportOptions,
) -> Vec<String> {
    if options.use_loudnorm {
        vec![
            "-af".into(),
            ffmpeg_loudness_filter(options.loudness_target_lufs, format),
        ]
    } else {
        Vec::new()
    }
}

pub(super) fn encoding_arguments(format: ExportFormat, options: &ExportOptions) -> Vec<String> {
    let mut arguments = Vec::new();
    if matches!(format, ExportFormat::M4b | ExportFormat::Opus) {
        arguments.extend([
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            options.channels.to_string(),
        ]);
    }
    match format {
        ExportFormat::Mp3 => arguments.extend([
            "-c:a".into(),
            "libmp3lame".into(),
            "-q:a".into(),
            "2".into(),
        ]),
        ExportFormat::Opus => {
            arguments.extend(["-c:a".into(), "libopus".into(), "-b:a".into(), "96k".into()])
        }
        ExportFormat::Flac => arguments.extend(["-c:a".into(), "flac".into()]),
        ExportFormat::M4b => arguments.extend([
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "128k".into(),
            "-f".into(),
            "ipod".into(),
            "-movflags".into(),
            "+faststart".into(),
        ]),
        ExportFormat::Wav => unreachable!("WAV export does not invoke ffmpeg"),
    }
    arguments
}

/// Two fixed-memory passes preserve the original RMS/peak-limited
/// normalization without holding the full audiobook in an AudioBuffer.
fn normalize_pcm_inplace(path: &Path, options: &ExportOptions) -> Result<()> {
    let mut reader = BufReader::new(
        File::open(path)
            .map_err(|error| BooksError::io(format!("opening {}", path.display()), error))?,
    );
    let mut samples = vec![0.0_f32; 8_192];
    let mut sum_squares = 0.0_f64;
    let mut count = 0_u64;
    let mut peak = 0.0_f32;
    loop {
        let (bytes_read, is_last) = {
            let bytes = bytemuck::cast_slice_mut(&mut samples);
            let mut bytes_read = 0;
            while bytes_read < bytes.len() {
                let read = reader
                    .read(&mut bytes[bytes_read..])
                    .map_err(|error| BooksError::io("reading streamed normalization", error))?;
                if read == 0 {
                    break;
                }
                bytes_read += read;
            }
            (bytes_read, bytes_read < bytes.len())
        };
        if bytes_read % 4 != 0 {
            return Err(BooksError::InvalidState(
                "partial sample in streamed audiobook PCM".into(),
            ));
        }
        for &sample in &samples[..bytes_read / 4] {
            sum_squares += f64::from(sample).powi(2);
            peak = peak.max(sample.abs());
        }
        count += (bytes_read / 4) as u64;
        if is_last {
            break;
        }
    }
    let rms = (sum_squares as f32 / count.max(1) as f32).sqrt();
    let target = 10_f32.powf(options.loudness_target_lufs / 20.0);
    let gain =
        (target / rms.max(f32::EPSILON)).min(10_f32.powf(-1.0 / 20.0) / peak.max(f32::EPSILON));
    let mut reader = BufReader::new(
        File::open(path)
            .map_err(|error| BooksError::io(format!("opening {}", path.display()), error))?,
    );
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|error| BooksError::io(format!("opening {}", path.display()), error))?,
    );
    let mut samples = vec![0.0_f32; 8_192];
    let mut offset = 0_u64;
    loop {
        let bytes = bytemuck::cast_slice_mut(&mut samples);
        let mut count = 0;
        while count < bytes.len() {
            let read = reader
                .read(&mut bytes[count..])
                .map_err(|error| BooksError::io("reading streamed normalization", error))?;
            if read == 0 {
                break;
            }
            count += read;
        }
        if count == 0 {
            break;
        }
        if count % 4 != 0 {
            return Err(BooksError::InvalidState(
                "partial sample in streamed audiobook PCM".into(),
            ));
        }
        for sample in &mut samples[..count / 4] {
            *sample = (*sample * gain).clamp(-1.0, 1.0);
        }
        writer
            .seek(SeekFrom::Start(offset))
            .and_then(|_| writer.write_all(bytemuck::cast_slice(&samples[..count / 4])))
            .map_err(|error| BooksError::io("writing streamed normalization", error))?;
        offset += count as u64;
        if count < samples.len() * size_of::<f32>() {
            break;
        }
    }
    writer
        .flush()
        .map_err(|error| BooksError::io("flushing streamed normalization", error))
}
