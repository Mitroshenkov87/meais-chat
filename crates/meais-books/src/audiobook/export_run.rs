#[path = "export_stream.rs"]
mod export_stream;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
#[cfg(test)]
use uuid::Uuid;

use crate::audiobook::assembly::{AssemblyPlanner, AssemblySpec, ChapterMarker};
use crate::audiobook::cleanup::IntermediateLease;
use crate::audiobook::model::ExportFormat;
use crate::{BooksError, Result};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportOptions {
    pub sample_rate: u32,
    pub channels: u16,
    pub paragraph_silence_ms: u64,
    pub chapter_silence_ms: u64,
    pub normalize: bool,
    pub loudness_target_lufs: f32,
    pub use_loudnorm: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
            paragraph_silence_ms: 850,
            chapter_silence_ms: 1_800,
            normalize: true,
            loudness_target_lufs: -16.0,
            use_loudnorm: true,
        }
    }
}

impl ExportOptions {
    pub fn from_spec(spec: &AssemblySpec) -> Self {
        Self {
            sample_rate: spec.sample_rate,
            channels: spec.channels,
            paragraph_silence_ms: spec.paragraph_silence_ms,
            chapter_silence_ms: spec.chapter_silence_ms,
            normalize: true,
            loudness_target_lufs: spec.loudness_target_lufs,
            use_loudnorm: true,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.sample_rate < 8_000
            || self.channels == 0
            || self.channels > 2
            || !self.loudness_target_lufs.is_finite()
            || !(-40.0..=-5.0).contains(&self.loudness_target_lufs)
        {
            return Err(BooksError::invalid_input(
                "export options",
                "sample rate must be at least 8000 Hz, channels one or two, and loudness target between -40 and -5 LUFS",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportChapter {
    pub title: String,
    pub wav_files: Vec<PathBuf>,
}

impl ExportChapter {
    pub fn new(title: impl Into<String>, wav_files: Vec<PathBuf>) -> Self {
        Self {
            title: title.into(),
            wav_files,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportRunResult {
    pub output_path: PathBuf,
    pub format: ExportFormat,
    pub duration_ms: u64,
    pub bytes_written: u64,
    pub chapter_count: usize,
    pub used_ffmpeg: bool,
}

pub fn discover_ffmpeg() -> Option<PathBuf> {
    let program = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    if let Some(path) = env::var_os("PATH") {
        for directory in env::split_paths(&path) {
            let candidate = directory.join(program);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let common: &[&str] = if cfg!(windows) {
        &["C:\\ffmpeg\\bin\\ffmpeg.exe"]
    } else {
        &[
            "/usr/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "/opt/homebrew/bin/ffmpeg",
            "/snap/bin/ffmpeg",
        ]
    };
    common
        .iter()
        .map(PathBuf::from)
        .find(|candidate| candidate.is_file())
}

pub fn execute_export(spec: &AssemblySpec) -> Result<ExportRunResult> {
    AssemblyPlanner::plan(spec.clone())?;
    let mut chapters: Vec<_> = spec.chapters.iter().collect();
    chapters.sort_by_key(|chapter| chapter.index);
    let inputs = chapters
        .into_iter()
        .map(|chapter| {
            let wav_files = if let Some(audio) = &chapter.chapter_audio {
                vec![audio.path.clone()]
            } else {
                chapter
                    .paragraphs
                    .iter()
                    .map(|paragraph| paragraph.path.clone())
                    .collect()
            };
            ExportChapter::new(chapter.title.clone(), wav_files)
        })
        .collect::<Vec<_>>();
    execute_chapter_export(
        &inputs,
        &spec.output_path,
        spec.format,
        ExportOptions::from_spec(spec),
    )
}

pub fn execute_chapter_export(
    chapters: &[ExportChapter],
    output: impl AsRef<Path>,
    format: ExportFormat,
    options: ExportOptions,
) -> Result<ExportRunResult> {
    execute_chapter_export_with_ffmpeg(chapters, output, format, options, None)
}

fn execute_chapter_export_with_ffmpeg(
    chapters: &[ExportChapter],
    output: impl AsRef<Path>,
    format: ExportFormat,
    options: ExportOptions,
    ffmpeg_override: Option<PathBuf>,
) -> Result<ExportRunResult> {
    options.validate()?;
    let output = output.as_ref();
    if output.as_os_str().is_empty() {
        return Err(BooksError::invalid_input(
            "audio export",
            "output path is required",
        ));
    }
    if chapters.is_empty() {
        return Err(BooksError::invalid_input(
            "audio export",
            "at least one chapter is required",
        ));
    }
    let staging = IntermediateLease::create(output)?;
    // Each source clip is decoded and converted exactly once into a raw PCM
    // staging file. No per-clip re-encoding and no whole-book AudioBuffer.
    let (raw_audio, markers, duration_ms) =
        export_stream::assemble_chapters(chapters, staging.directory(), &options)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    }
    let used_ffmpeg = format != ExportFormat::Wav;
    if format == ExportFormat::Wav {
        export_stream::write_wav(&raw_audio, output, &options, duration_ms)?;
    } else {
        let ffmpeg = ffmpeg_override.or_else(discover_ffmpeg).ok_or_else(|| {
            BooksError::InvalidState(format!(
                "ffmpeg is required for {} export but was not found on PATH or in common install locations",
                format.extension()
            ))
        })?;
        export_stream::run_ffmpeg(
            &ffmpeg,
            staging.directory(),
            &raw_audio,
            &markers,
            output,
            format,
            &options,
        )?;
    }
    staging.finish()?;
    let bytes_written = fs::metadata(output)
        .map_err(|error| BooksError::io(format!("inspecting {}", output.display()), error))?
        .len();
    Ok(ExportRunResult {
        output_path: output.to_path_buf(),
        format,
        duration_ms,
        bytes_written,
        chapter_count: chapters.len(),
        used_ffmpeg,
    })
}

pub fn execute_wav_files(
    paths: &[PathBuf],
    titles: &[String],
    output: impl AsRef<Path>,
    format: ExportFormat,
    mut options: ExportOptions,
) -> Result<ExportRunResult> {
    options.paragraph_silence_ms = 0;
    let chapters = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            ExportChapter::new(
                titles
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("Chapter {}", index + 1)),
                vec![path.clone()],
            )
        })
        .collect::<Vec<_>>();
    execute_chapter_export(&chapters, output, format, options)
}

pub fn ffmetadata(markers: &[ChapterMarker]) -> String {
    let mut output = String::from(";FFMETADATA1\n");
    for marker in markers {
        output.push_str("[CHAPTER]\nTIMEBASE=1/1000\n");
        output.push_str(&format!(
            "START={}\nEND={}\n",
            marker.start_ms, marker.end_ms
        ));
        output.push_str(&format!("title={}\n", escape_ffmetadata(&marker.title)));
    }
    output
}

fn escape_ffmetadata(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for character in value.chars() {
        if matches!(character, '=' | ';' | '#' | '\\' | '\n' | '\r') {
            output.push('\\');
        }
        if !matches!(character, '\n' | '\r') {
            output.push(character);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::export_stream::{encoding_arguments, normalization_arguments};
    use super::*;
    use crate::audiobook::assembly::ChapterAssembly;
    use crate::audiobook::audio::AudioBuffer;
    use crate::audiobook::audio::{read_flac, read_wav, write_flac, write_wav};
    use crate::audiobook::cleanup::{cleanup_intermediate_files, IntermediateLease};
    use crate::audiobook::model::AudioSegmentRef;

    fn test_directory(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("meais-export-{name}-{}", Uuid::new_v4()))
    }

    fn tone(duration_seconds: f32) -> AudioBuffer {
        let frames = (8_000.0 * duration_seconds) as usize;
        AudioBuffer::new(
            (0..frames)
                .map(|index| (index as f32 * 0.1).sin() * 0.2)
                .collect(),
            8_000,
            1,
        )
        .unwrap()
    }

    #[test]
    fn flac_export_cleans_staging_and_success_guard_removes_intermediates() {
        let Some(_ffmpeg) = discover_ffmpeg() else {
            return;
        };
        let directory = test_directory("flac-cleanup");
        let clip = directory.join("chapter.wav");
        write_wav(&clip, &tone(0.05)).unwrap();
        let intermediate = directory.join(format!("{}.flac", Uuid::new_v4()));
        write_flac(&intermediate, &tone(0.05)).unwrap();
        let output = directory.join("book.flac");
        let _guard = IntermediateLease::create(&output).unwrap();
        let result = execute_chapter_export(
            &[ExportChapter::new("One", vec![clip.clone()])],
            &output,
            ExportFormat::Flac,
            ExportOptions {
                normalize: false,
                use_loudnorm: false,
                ..ExportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.format, ExportFormat::Flac);
        assert!(read_flac(&output).unwrap().duration_seconds() > 0.0);
        cleanup_intermediate_files(
            &directory,
            std::slice::from_ref(&intermediate),
            std::slice::from_ref(&output),
        )
        .unwrap();
        assert!(clip.is_file());
        assert!(!intermediate.exists());
        assert!(output.is_file());
        assert!(!directory.read_dir().unwrap().any(|entry| entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".meais-books-")));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn dropped_export_stage_never_deletes_unowned_paths() {
        let directory = test_directory("drop-cleanup");
        fs::create_dir_all(&directory).unwrap();
        let output = directory.join("book.opus");
        let stage = IntermediateLease::create(&output).unwrap();
        let owned = stage.directory().join("tta.flac");
        crate::audiobook::audio::write_flac(&owned, &tone(0.05)).unwrap();
        drop(stage);
        let stage = IntermediateLease::create(&output).unwrap();
        let owned = stage.directory().join("tta.flac");
        crate::audiobook::audio::write_flac(&owned, &tone(0.05)).unwrap();
        let outside = directory.join("user.flac");
        crate::audiobook::audio::write_flac(&outside, &tone(0.05)).unwrap();
        stage.finish().unwrap();
        assert!(outside.is_file());
        assert!(!owned.exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn ffmpeg_opus_export_removes_owned_staging_and_preserves_sources() {
        let Some(_ffmpeg) = discover_ffmpeg() else {
            return;
        };
        let directory = test_directory("opus-export");
        fs::create_dir_all(&directory).unwrap();
        let source = directory.join("source.wav");
        write_wav(&source, &tone(0.1)).unwrap();
        let output = directory.join("book.opus");
        let result = execute_chapter_export(
            &[ExportChapter::new("One", vec![source.clone()])],
            &output,
            ExportFormat::Opus,
            ExportOptions {
                normalize: false,
                use_loudnorm: false,
                ..ExportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.format, ExportFormat::Opus);
        assert!(output.is_file());
        assert!(source.is_file());
        assert!(!directory.read_dir().unwrap().any(|entry| {
            let name = entry.unwrap().file_name();
            let name = name.to_string_lossy();
            name.starts_with(".meais-books-") || name.starts_with(".meais-export-")
        }));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn failed_export_retains_staging_and_sources() {
        let directory = test_directory("failed-export");
        fs::create_dir_all(&directory).unwrap();
        let source = directory.join("source.wav");
        write_wav(&source, &tone(0.1)).unwrap();
        let output = directory.join("book.opus");
        let ffmpeg = directory.join("ffmpeg");
        fs::write(&ffmpeg, b"not an executable backend").unwrap();
        assert!(execute_chapter_export_with_ffmpeg(
            &[ExportChapter::new("One", vec![source.clone()])],
            &output,
            ExportFormat::Opus,
            ExportOptions::default(),
            Some(ffmpeg),
        )
        .is_err());
        assert!(source.is_file());
        let staging = fs::read_dir(&directory)
            .unwrap()
            .filter_map(|entry| {
                let path = entry.unwrap().path();
                path.file_name()?
                    .to_str()?
                    .starts_with(".meais-export-inputs-")
                    .then_some(path)
            })
            .collect::<Vec<_>>();
        assert_eq!(staging.len(), 1, "an unsuccessful export keeps its lease");
        assert!(staging[0].join("book.f32le").is_file());
        assert!(fs::read_dir(&staging[0]).unwrap().any(|entry| {
            entry
                .unwrap()
                .path()
                .extension()
                .is_some_and(|extension| extension == "ffmeta")
        }));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn pure_rust_wav_export_runs_end_to_end() {
        let directory = test_directory("wav");
        fs::create_dir_all(&directory).unwrap();
        let first = directory.join("one.wav");
        let second = directory.join("two.wav");
        write_wav(&first, &tone(0.25)).unwrap();
        write_wav(&second, &tone(0.5)).unwrap();
        let output = directory.join("book.wav");
        let result = execute_wav_files(
            &[first, second],
            &["One = start".into(), "Two".into()],
            &output,
            ExportFormat::Wav,
            ExportOptions {
                sample_rate: 8_000,
                channels: 1,
                chapter_silence_ms: 200,
                loudness_target_lufs: -20.0,
                ..ExportOptions::default()
            },
        )
        .unwrap();
        assert!(!result.used_ffmpeg);
        assert_eq!(result.chapter_count, 2);
        assert_eq!(result.duration_ms, 950);
        assert_eq!(result.bytes_written, fs::metadata(&output).unwrap().len());
        assert!((read_wav(&output).unwrap().duration_seconds() - 0.95).abs() < 0.002);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn assembly_spec_executes_real_paragraph_inputs() {
        let directory = test_directory("assembly");
        fs::create_dir_all(&directory).unwrap();
        let clip = directory.join("clip.wav");
        write_wav(&clip, &tone(0.1)).unwrap();
        let spec = AssemblySpec {
            project_id: Uuid::new_v4(),
            output_path: directory.join("out.wav"),
            format: ExportFormat::Wav,
            sample_rate: 8_000,
            channels: 1,
            loudness_target_lufs: -16.0,
            paragraph_silence_ms: 100,
            chapter_silence_ms: 0,
            chapters: vec![ChapterAssembly {
                id: Uuid::new_v4(),
                title: "One".into(),
                index: 0,
                chapter_audio: None,
                paragraphs: vec![
                    AudioSegmentRef::new(&clip, 100, 8_000, 1),
                    AudioSegmentRef::new(&clip, 100, 8_000, 1),
                ],
            }],
        };
        let result = execute_export(&spec).unwrap();
        assert_eq!(result.duration_ms, 300);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn missing_input_is_a_clean_error() {
        let directory = test_directory("missing");
        let error = execute_wav_files(
            &[directory.join("missing.wav")],
            &[],
            directory.join("out.wav"),
            ExportFormat::Wav,
            ExportOptions::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("input audio file"));
    }

    #[test]
    fn lossy_export_loudness_filter_protects_true_peak_before_resampling() {
        let options = ExportOptions::default();
        for format in [ExportFormat::M4b, ExportFormat::Opus] {
            let arguments = normalization_arguments(format, &options);
            assert_eq!(arguments[0], "-af");
            let filter = &arguments[1];
            assert!(filter.starts_with("loudnorm=I=-16:TP=-2.0:LRA=11"));
            assert!(filter.contains("alimiter=limit=0.84:level=false:asc=true"));
            assert!(filter.find("loudnorm").unwrap() < filter.find("alimiter").unwrap());
        }
        assert!(normalization_arguments(
            ExportFormat::Opus,
            &ExportOptions {
                use_loudnorm: false,
                ..options
            }
        )
        .is_empty());
    }

    #[test]
    fn assembly_lossy_filter_orders_limiter_before_48_khz_resampling() {
        for format in [ExportFormat::M4b, ExportFormat::Opus] {
            let spec = AssemblySpec {
                project_id: Uuid::nil(),
                output_path: PathBuf::from(format!("book.{}", format.extension())),
                format,
                sample_rate: 48_000,
                channels: 2,
                loudness_target_lufs: -16.0,
                paragraph_silence_ms: 850,
                chapter_silence_ms: 1_800,
                chapters: vec![ChapterAssembly {
                    id: Uuid::nil(),
                    title: "One".into(),
                    index: 0,
                    chapter_audio: None,
                    paragraphs: vec![AudioSegmentRef::new("one.flac", 1_000, 24_000, 1)],
                }],
            };
            let plan = AssemblyPlanner::plan(spec).unwrap();
            let command = crate::audiobook::assembly::ffmpeg_export_command(&plan).unwrap();
            let filter = &command.args[command
                .args
                .iter()
                .position(|argument| argument == "-filter_complex")
                .unwrap()
                + 1];
            let loudnorm = filter.find("loudnorm").unwrap();
            let limiter = filter.find("alimiter").unwrap();
            let resampling = filter.rfind("aresample=48000").unwrap();
            assert!(loudnorm < limiter && limiter < resampling);
            assert!(filter.contains("TP=-2.0"));
            assert!(filter.contains("alimiter=limit=0.84:level=false:asc=true"));
            assert!(command.args.windows(2).any(|pair| pair == ["-ar", "48000"]));
        }
    }

    #[test]
    fn m4b_and_opus_encoding_forces_48_khz_and_configured_channels() {
        let options = ExportOptions {
            channels: 1,
            ..ExportOptions::default()
        };
        for format in [ExportFormat::M4b, ExportFormat::Opus] {
            let arguments = encoding_arguments(format, &options);
            assert!(arguments.windows(2).any(|pair| pair == ["-ar", "48000"]));
            assert!(arguments.windows(2).any(|pair| pair == ["-ac", "1"]));
            let rate = arguments
                .iter()
                .position(|argument| argument == "-ar")
                .unwrap();
            let codec = arguments
                .iter()
                .position(|argument| argument == "-c:a")
                .unwrap();
            assert!(
                rate < codec,
                "resampling must follow loudnorm and precede encoding"
            );
        }
    }

    #[test]
    fn streamed_multichapter_export_preserves_samples_gaps_and_markers() {
        let directory = test_directory("streaming-equivalence");
        let mut clips = Vec::new();
        for index in 0..3_u16 {
            let path = directory.join(format!("clip-{index}.wav"));
            let audio =
                AudioBuffer::new(vec![0.1 * f32::from(index + 1); 160], 8_000, 1).expect("clip");
            write_wav(&path, &audio).expect("WAV");
            clips.push(path);
        }
        let chapters = vec![
            ExportChapter::new("One", clips[..2].to_vec()),
            ExportChapter::new("Two", vec![clips[2].clone()]),
        ];
        let options = ExportOptions {
            sample_rate: 8_000,
            channels: 2,
            paragraph_silence_ms: 10,
            chapter_silence_ms: 20,
            normalize: false,
            use_loudnorm: false,
            ..ExportOptions::default()
        };
        let output = directory.join("book.wav");
        let lease = IntermediateLease::create(&output).expect("staging");
        let (raw, markers, duration_ms) =
            export_stream::assemble_chapters(&chapters, lease.directory(), &options)
                .expect("stream chapters");
        assert_eq!(duration_ms, 90);
        assert_eq!(markers.len(), 2);
        assert_eq!((markers[0].start_ms, markers[0].end_ms), (0, 50));
        assert_eq!((markers[1].start_ms, markers[1].end_ms), (70, 90));
        let metadata = ffmetadata(&markers);
        assert!(metadata.contains("title=One"));
        assert!(metadata.contains("title=Two"));
        assert!(metadata.contains("START=70"));
        let staged_bytes = fs::read(&raw).expect("raw audio");
        let staged: &[f32] = bytemuck::cast_slice(&staged_bytes);
        let expected: Vec<f32> = clips
            .iter()
            .enumerate()
            .flat_map(|(index, path)| {
                let mut samples = Vec::new();
                if index == 1 {
                    samples.extend(vec![0.0; 80 * 2]);
                } else if index == 2 {
                    samples.extend(vec![0.0; 160 * 2]);
                }
                samples.extend(
                    read_wav(path)
                        .expect("decoded clip")
                        .samples
                        .into_iter()
                        .flat_map(|sample| [sample, sample]),
                );
                samples
            })
            .collect();
        assert_eq!(staged.len(), expected.len());
        assert_eq!(
            staged
                .iter()
                .zip(expected.iter())
                .position(|(actual, expected)| actual != expected),
            None,
            "staging stream differs at {:?}",
            staged
                .iter()
                .zip(expected.iter())
                .position(|(actual, expected)| actual != expected)
                .map(|index| (index, staged[index], expected[index]))
        );
        lease.finish().expect("staging cleanup");

        let result = execute_chapter_export(&chapters, &output, ExportFormat::Wav, options)
            .expect("WAV export");
        assert_eq!(result.duration_ms, 90);
        assert_eq!(result.chapter_count, 2);
        assert!(!result.used_ffmpeg);
        let actual = read_wav(&output).expect("read output");
        assert_eq!(actual.samples.len(), expected.len());
        assert_eq!(
            actual
                .samples
                .iter()
                .zip(expected.iter())
                .position(|(actual, expected)| actual != expected),
            None,
            "WAV PCM differs from the staged PCM"
        );
        fs::remove_dir_all(directory).expect("test cleanup");
    }

    #[test]
    fn metadata_escapes_special_characters() {
        let markers = vec![ChapterMarker {
            chapter_id: Uuid::nil(),
            title: "a=b;c#d\\e".into(),
            start_ms: 0,
            end_ms: 1,
        }];
        assert!(ffmetadata(&markers).contains("title=a\\=b\\;c\\#d\\\\e"));
    }
}
