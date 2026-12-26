use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::Stdio,
};

use meais_chat_engine::CancellationToken;
use serde::{Deserialize, Serialize};
use tokio::{io::AsyncReadExt, process::Command};

use crate::{
    audio::{compute_ducking_envelope, read_audio, DialogueMixWindow},
    config::{AudioTrackSelector, LanguageCode, MixConfig, SubtitleFormat},
    segments::AlignedSegment,
    subtitles_in::{load_subtitles_file, SubtitleCue},
    DubbingError, Result,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaProbeResult {
    pub duration_ms: u64,
    #[serde(default)]
    pub video_streams: Vec<VideoStreamInfo>,
    #[serde(default)]
    pub audio_streams: Vec<AudioStreamInfo>,
    #[serde(default)]
    pub subtitle_streams: Vec<SubtitleStreamInfo>,
}

impl MediaProbeResult {
    pub fn validate_for_dubbing(&self) -> Result<()> {
        if self.video_streams.is_empty() {
            return Err(DubbingError::invalid_input(
                "media probe",
                "the source contains no video stream",
            ));
        }
        if self.audio_streams.is_empty() {
            return Err(DubbingError::invalid_input(
                "media probe",
                "the source contains no audio stream",
            ));
        }
        Ok(())
    }

    pub fn selected_audio(&self, selector: &AudioTrackSelector) -> Result<&AudioStreamInfo> {
        match selector {
            AudioTrackSelector::First => self.audio_streams.first().ok_or_else(|| {
                DubbingError::invalid_input("audio track selector", "no audio stream is available")
            }),
            AudioTrackSelector::Index(index) => self
                .audio_streams
                .iter()
                .find(|stream| stream.index == *index)
                .ok_or_else(|| {
                    DubbingError::invalid_input(
                        "audio track selector",
                        format!("audio stream {index} does not exist"),
                    )
                }),
            AudioTrackSelector::Language(language) => {
                self.audio_streams
                    .iter()
                    .find(|stream| {
                        stream.language.as_deref().is_some_and(|candidate| {
                            candidate.eq_ignore_ascii_case(language.as_str())
                        })
                    })
                    .ok_or_else(|| {
                        DubbingError::invalid_input(
                            "audio track selector",
                            format!("no audio stream uses language `{language}`"),
                        )
                    })
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoStreamInfo {
    pub index: u32,
    pub codec_name: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frame_rate: Option<String>,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioStreamInfo {
    pub index: u32,
    pub codec_name: String,
    pub channels: u16,
    pub channel_layout: Option<String>,
    pub sample_rate: Option<u32>,
    pub language: Option<String>,
    pub title: Option<String>,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleStreamInfo {
    pub index: u32,
    pub codec_name: String,
    pub language: Option<String>,
    pub title: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    pub program: PathBuf,
    pub argv: Vec<OsString>,
}

impl CommandSpec {
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            argv: Vec::new(),
        }
    }

    pub fn display_command(&self) -> String {
        std::iter::once(self.program.as_os_str())
            .chain(self.argv.iter().map(OsString::as_os_str))
            .map(|part| part.to_string_lossy())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    pub status: std::process::ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct WireProbe {
    #[serde(default)]
    streams: Vec<WireStream>,
    #[serde(default)]
    format: WireFormat,
}

#[derive(Debug, Default, Deserialize)]
struct WireFormat {
    duration: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WireStream {
    index: u32,
    codec_type: String,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    sample_rate: Option<String>,
    channels: Option<u16>,
    channel_layout: Option<String>,
    duration: Option<String>,
    #[serde(default)]
    tags: BTreeMap<String, String>,
}

pub fn parse_ffprobe_json(json: &str) -> Result<MediaProbeResult> {
    let probe: WireProbe = serde_json::from_str(json)?;
    let mut result = MediaProbeResult {
        duration_ms: parse_duration_ms(probe.format.duration.as_deref())?.unwrap_or(0),
        video_streams: Vec::new(),
        audio_streams: Vec::new(),
        subtitle_streams: Vec::new(),
    };

    for stream in probe.streams {
        let duration_ms = parse_duration_ms(stream.duration.as_deref())?;
        let language = stream.tags.get("language").cloned();
        let title = stream.tags.get("title").cloned();
        match stream.codec_type.as_str() {
            "video" if stream.codec_name.as_deref() != Some("attached_pic") => {
                result.video_streams.push(VideoStreamInfo {
                    index: stream.index,
                    codec_name: stream.codec_name.unwrap_or_else(|| "unknown".into()),
                    width: stream.width,
                    height: stream.height,
                    frame_rate: stream.avg_frame_rate,
                    duration_ms,
                });
            }
            "audio" => {
                let sample_rate = stream
                    .sample_rate
                    .as_deref()
                    .map(|value| {
                        value.parse::<u32>().map_err(|error| {
                            DubbingError::parse(
                                "ffprobe output",
                                format!("invalid sample rate `{value}`: {error}"),
                            )
                        })
                    })
                    .transpose()?;
                result.audio_streams.push(AudioStreamInfo {
                    index: stream.index,
                    codec_name: stream.codec_name.unwrap_or_else(|| "unknown".into()),
                    channels: stream.channels.unwrap_or(0),
                    channel_layout: stream.channel_layout,
                    sample_rate,
                    language,
                    title,
                    duration_ms,
                });
            }
            "subtitle" => result.subtitle_streams.push(SubtitleStreamInfo {
                index: stream.index,
                codec_name: stream.codec_name.unwrap_or_else(|| "unknown".into()),
                language,
                title,
            }),
            _ => {}
        }
    }

    if result.duration_ms == 0 {
        result.duration_ms = result
            .video_streams
            .iter()
            .map(|stream| stream.duration_ms)
            .chain(result.audio_streams.iter().map(|stream| stream.duration_ms))
            .flatten()
            .max()
            .unwrap_or(0);
    }
    Ok(result)
}

pub fn ffprobe_command(program: impl Into<PathBuf>, input: impl AsRef<Path>) -> CommandSpec {
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-v".into(),
        "error".into(),
        "-show_format".into(),
        "-show_streams".into(),
        "-of".into(),
        "json".into(),
        input.as_ref().as_os_str().into(),
    ];
    command
}

pub async fn inspect_media(
    program: impl Into<PathBuf>,
    input: impl AsRef<Path>,
    cancellation: CancellationToken,
) -> Result<MediaProbeResult> {
    let output = run_command(ffprobe_command(program, input), cancellation).await?;
    let json = std::str::from_utf8(&output.stdout).map_err(|error| {
        DubbingError::parse("ffprobe output", format!("output is not UTF-8: {error}"))
    })?;
    parse_ffprobe_json(json)
}

pub fn audio_extraction_command(
    program: impl Into<PathBuf>,
    input: impl AsRef<Path>,
    stream_index: u32,
    output: impl AsRef<Path>,
    channels: u16,
) -> Result<CommandSpec> {
    if !matches!(channels, 1 | 2) {
        return Err(DubbingError::invalid_input(
            "audio extraction",
            "output channels must be one or two",
        ));
    }
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        input.as_ref().as_os_str().into(),
        "-map".into(),
        format!("0:{stream_index}").into(),
        "-vn".into(),
        "-sn".into(),
        "-dn".into(),
        "-ar".into(),
        "48000".into(),
        "-ac".into(),
        channels.to_string().into(),
        "-c:a".into(),
        "flac".into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
}

pub fn stem_mix_command(
    program: impl Into<PathBuf>,
    dubbed_dialogue: impl AsRef<Path>,
    accompaniment: impl AsRef<Path>,
    output: impl AsRef<Path>,
    mix: MixConfig,
) -> Result<CommandSpec> {
    mix.validate()?;
    let threshold = 10_f64.powf(-f64::from(mix.ducking_db) / 20.0);
    let filter = format!(
        "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[dialogue];\
         [1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,volume={}[bed];\
         [dialogue]asplit=2[dialogue_mix][dialogue_key];\
         [bed][dialogue_key]sidechaincompress=threshold={threshold:.6}:ratio=8:attack=20:release=300[ducked];\
         [ducked][dialogue_mix]amix=inputs=2:duration=first:normalize=0,loudnorm=I={}:TP=-1.5:LRA=11[output]",
        mix.accompaniment_gain, mix.target_lufs
    );
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        dubbed_dialogue.as_ref().as_os_str().into(),
        "-i".into(),
        accompaniment.as_ref().as_os_str().into(),
        "-filter_complex".into(),
        filter.into(),
        "-map".into(),
        "[output]".into(),
        "-ar".into(),
        "48000".into(),
        "-ac".into(),
        "2".into(),
        "-c:a".into(),
        "flac".into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
}

#[derive(Debug, Clone, Copy)]
struct MuxContainer {
    mp4_family: bool,
    faststart: bool,
}

impl MuxContainer {
    fn for_output(output: &Path) -> Self {
        let extension = output
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        let mp4_family = matches!(
            extension.to_ascii_lowercase().as_str(),
            "mp4" | "m4v" | "mov"
        );
        let faststart =
            extension.eq_ignore_ascii_case("mp4") || extension.eq_ignore_ascii_case("m4v");
        Self {
            mp4_family,
            faststart,
        }
    }
}

fn mux_codec_arguments(
    container: MuxContainer,
    dubbed_subtitle: Option<(usize, &str)>,
) -> Vec<OsString> {
    let mut arguments = if container.mp4_family {
        // Transcode both the dub and original tracks. FLAC and some source codecs
        // cannot be stream-copied into the MP4 family.
        vec![
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "192k".into(),
            "-c:a:0".into(),
            "aac".into(),
            "-b:a:0".into(),
            "192k".into(),
            "-c:s".into(),
            "mov_text".into(),
        ]
    } else {
        vec![
            "-c:a".into(),
            "copy".into(),
            "-c:a:0".into(),
            "flac".into(),
            "-c:s".into(),
            "copy".into(),
        ]
    };
    if let Some((index, subtitle_codec)) = dubbed_subtitle {
        arguments.extend([
            format!("-c:s:{index}").into(),
            if container.mp4_family {
                "mov_text"
            } else {
                subtitle_codec
            }
            .into(),
        ]);
    }
    arguments
}

#[allow(clippy::too_many_arguments)]
pub fn mkv_mux_command(
    program: impl Into<PathBuf>,
    source: impl AsRef<Path>,
    mixed_audio: impl AsRef<Path>,
    subtitles: impl AsRef<Path>,
    output: impl AsRef<Path>,
    probe: &MediaProbeResult,
    target_language: &LanguageCode,
    dubbed_audio_title: &str,
    subtitle_format: SubtitleFormat,
) -> Result<CommandSpec> {
    probe.validate_for_dubbing()?;
    if dubbed_audio_title.trim().is_empty() {
        return Err(DubbingError::invalid_input(
            "MKV muxing",
            "the dubbed audio title must not be empty",
        ));
    }
    let original_audio_count = probe.audio_streams.len();
    let dubbed_subtitle_index = probe.subtitle_streams.len();
    let container = MuxContainer::for_output(output.as_ref());
    let duration = format!("{:.3}", probe.duration_ms as f64 / 1_000.0);
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        source.as_ref().as_os_str().into(),
        "-i".into(),
        mixed_audio.as_ref().as_os_str().into(),
        "-i".into(),
        subtitles.as_ref().as_os_str().into(),
        "-map".into(),
        "0:v".into(),
        "-map".into(),
        "1:a:0".into(),
        "-map".into(),
        "0:a?".into(),
        "-map".into(),
        "0:s?".into(),
        "-map".into(),
        "2:s:0".into(),
        "-map_metadata".into(),
        "0".into(),
        "-map_chapters".into(),
        "0".into(),
        "-c:v".into(),
        "copy".into(),
    ];
    command.argv.extend(mux_codec_arguments(
        container,
        Some((dubbed_subtitle_index, subtitle_format.ffmpeg_codec())),
    ));
    command.argv.extend([
        "-metadata:s:a:0".into(),
        format!("language={}", target_language.as_str()).into(),
        "-metadata:s:a:0".into(),
        format!("title={dubbed_audio_title}").into(),
        "-disposition:a:0".into(),
        "default".into(),
        format!("-metadata:s:s:{dubbed_subtitle_index}").into(),
        format!("language={}", target_language.as_str()).into(),
        format!("-metadata:s:s:{dubbed_subtitle_index}").into(),
        format!("title={dubbed_audio_title}").into(),
    ]);
    for index in 0..original_audio_count {
        let output_index = index + 1;
        command.argv.extend([
            format!("-metadata:s:a:{output_index}").into(),
            "title=Original".into(),
            format!("-disposition:a:{output_index}").into(),
            "0".into(),
        ]);
    }
    if container.faststart {
        command
            .argv
            .extend(["-movflags".into(), "+faststart".into()]);
    }
    command.argv.extend([
        "-t".into(),
        duration.into(),
        output.as_ref().as_os_str().into(),
    ]);
    Ok(command)
}

pub fn find_embedded_subtitle_stream<'a>(
    probe: &'a MediaProbeResult,
    language: &str,
) -> Option<&'a SubtitleStreamInfo> {
    probe
        .subtitle_streams
        .iter()
        .filter(|stream| is_text_subtitle_codec(&stream.codec_name))
        .filter(|stream| {
            stream.language.as_deref().is_some_and(|candidate| {
                normalized_language(candidate) == normalized_language(language)
            })
        })
        .min_by_key(|stream| {
            let title = stream.title.as_deref().unwrap_or_default().to_lowercase();
            (
                title.contains("forced"),
                title.contains("sdh"),
                stream.index,
            )
        })
}

fn is_text_subtitle_codec(codec: &str) -> bool {
    matches!(
        codec.to_ascii_lowercase().as_str(),
        "subrip" | "srt" | "ass" | "ssa" | "mov_text" | "webvtt" | "text"
    )
}

fn normalized_language(language: &str) -> String {
    match language.to_ascii_lowercase().as_str() {
        "rus" => "ru".into(),
        "eng" => "en".into(),
        "deu" | "ger" => "de".into(),
        other => other.into(),
    }
}

pub fn extract_subtitle_command(
    program: impl Into<PathBuf>,
    input: impl AsRef<Path>,
    stream: &SubtitleStreamInfo,
    output: impl AsRef<Path>,
) -> Result<CommandSpec> {
    if !is_text_subtitle_codec(&stream.codec_name) {
        return Err(DubbingError::invalid_input(
            "subtitle extraction",
            format!("codec `{}` is not a text subtitle codec", stream.codec_name),
        ));
    }
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        input.as_ref().as_os_str().into(),
        "-map".into(),
        format!("0:{}", stream.index).into(),
        "-vn".into(),
        "-an".into(),
        "-c:s".into(),
        "srt".into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
}

pub async fn extract_subtitle(
    program: impl Into<PathBuf>,
    input: impl AsRef<Path>,
    stream: &SubtitleStreamInfo,
    output: impl AsRef<Path>,
    cancellation: CancellationToken,
) -> Result<Vec<SubtitleCue>> {
    let output = output.as_ref();
    run_command(
        extract_subtitle_command(program, input, stream, output)?,
        cancellation,
    )
    .await?;
    load_subtitles_file(output)
}

pub fn pick_original_audio_track(probe: &MediaProbeResult, target_language: &str) -> Option<u32> {
    probe
        .audio_streams
        .iter()
        .min_by_key(|stream| {
            let title = stream.title.as_deref().unwrap_or_default().to_lowercase();
            let undesirable = ["comment", "коммент", "description", "описани", "director"]
                .iter()
                .any(|word| title.contains(word));
            let target = !target_language.is_empty()
                && stream.language.as_deref().is_some_and(|language| {
                    normalized_language(language) == normalized_language(target_language)
                });
            let original = title.contains("original") || title.contains("оригинал");
            (undesirable, target, !original, stream.index)
        })
        .map(|stream| stream.index)
}

const STREAMING_MIX_SAMPLE_RATE: u32 = 48_000;
const STREAMING_MIX_CHANNELS: usize = 2;
const STREAMING_MIX_CHUNK_FRAMES: usize = 4_096;

struct PcmScratch {
    path: PathBuf,
}

impl PcmScratch {
    fn new(output: &Path, kind: &str) -> Self {
        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        Self {
            path: parent.join(format!(".meais-{kind}-{}.f32le", uuid::Uuid::new_v4())),
        }
    }
}

impl Drop for PcmScratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn open_pcm_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|error| DubbingError::io(format!("opening {}", path.display()), error))
}

fn create_pcm_file(path: &Path) -> Result<File> {
    OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|error| DubbingError::io(format!("creating {}", path.display()), error))
}

fn pcm_io(context: &str, error: std::io::Error) -> DubbingError {
    DubbingError::io(context, error)
}

fn decode_f32_command(
    program: impl Into<PathBuf>,
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
) -> CommandSpec {
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        input.as_ref().as_os_str().into(),
        "-map".into(),
        "0:a:0".into(),
        "-vn".into(),
        "-ar".into(),
        STREAMING_MIX_SAMPLE_RATE.to_string().into(),
        "-ac".into(),
        STREAMING_MIX_CHANNELS.to_string().into(),
        "-f".into(),
        "f32le".into(),
        "-acodec".into(),
        "pcm_f32le".into(),
        output.as_ref().as_os_str().into(),
    ];
    command
}

fn encode_f32_flac_command(
    program: impl Into<PathBuf>,
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    filter: Option<&str>,
) -> CommandSpec {
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-f".into(),
        "f32le".into(),
        "-ar".into(),
        STREAMING_MIX_SAMPLE_RATE.to_string().into(),
        "-ac".into(),
        STREAMING_MIX_CHANNELS.to_string().into(),
        "-i".into(),
        input.as_ref().as_os_str().into(),
    ];
    if let Some(filter) = filter {
        command.argv.extend(["-af".into(), filter.into()]);
    }
    command.argv.extend([
        "-ar".into(),
        STREAMING_MIX_SAMPLE_RATE.to_string().into(),
        "-ac".into(),
        STREAMING_MIX_CHANNELS.to_string().into(),
        "-c:a".into(),
        "flac".into(),
        output.as_ref().as_os_str().into(),
    ]);
    command
}

/// Place clips on a file-backed timeline. Only one clip is resident at once;
/// existing PCM is read back only where the next clip actually overlaps it.
pub fn write_dialogue_timeline(
    segments: &[AlignedSegment],
    raw_output: impl AsRef<Path>,
    source_duration_ms: u64,
) -> Result<u64> {
    if segments.is_empty() {
        return Err(DubbingError::invalid_input(
            "dialogue timeline",
            "at least one aligned segment is required",
        ));
    }
    if source_duration_ms == 0 {
        return Err(DubbingError::invalid_input(
            "dialogue timeline",
            "the output duration must be positive",
        ));
    }
    let total_frames = source_duration_ms
        .checked_mul(u64::from(STREAMING_MIX_SAMPLE_RATE))
        .ok_or_else(|| DubbingError::invalid_input("dialogue timeline", "duration overflow"))?
        / 1_000;
    let bytes_per_frame = (STREAMING_MIX_CHANNELS * size_of::<f32>()) as u64;
    let total_bytes = total_frames
        .checked_mul(bytes_per_frame)
        .ok_or_else(|| DubbingError::invalid_input("dialogue timeline", "file size overflow"))?;
    let mut timeline = create_pcm_file(raw_output.as_ref())?;
    timeline
        .set_len(total_bytes)
        .map_err(|error| pcm_io("allocating dialogue timeline", error))?;
    let mut previous = Vec::new();
    for segment in segments {
        segment.validate()?;
        let audio = read_audio(&segment.audio_path)?;
        let audio = if audio.sample_rate == STREAMING_MIX_SAMPLE_RATE {
            audio
        } else {
            audio.resampled(STREAMING_MIX_SAMPLE_RATE)?
        };
        audio.validate()?;
        let start_ms = segment.start_ms.min(source_duration_ms);
        let start_u64 = start_ms * u64::from(STREAMING_MIX_SAMPLE_RATE) / 1_000;
        if start_u64 >= total_frames {
            continue;
        }
        let available = usize::try_from(total_frames - start_u64).unwrap_or(usize::MAX);
        let frame_count = audio.frame_count().min(available);
        if frame_count == 0 {
            continue;
        }
        let byte_offset = start_u64 * bytes_per_frame;
        timeline
            .seek(SeekFrom::Start(byte_offset))
            .map_err(|error| pcm_io("seeking dialogue timeline", error))?;
        previous.resize(frame_count * STREAMING_MIX_CHANNELS, 0.0);
        timeline
            .read_exact(bytemuck::cast_slice_mut(&mut previous))
            .map_err(|error| pcm_io("reading dialogue overlap", error))?;
        timeline
            .seek(SeekFrom::Start(byte_offset))
            .map_err(|error| pcm_io("seeking dialogue timeline", error))?;
        let source_channels = usize::from(audio.channels);
        for frame in 0..frame_count {
            for channel in 0..STREAMING_MIX_CHANNELS {
                let source_index = frame * source_channels + channel.min(source_channels - 1);
                previous[frame * STREAMING_MIX_CHANNELS + channel] += audio.samples[source_index];
            }
        }
        timeline
            .write_all(bytemuck::cast_slice(&previous))
            .map_err(|error| pcm_io("mixing dialogue segment", error))?;
    }
    timeline
        .flush()
        .map_err(|error| pcm_io("flushing dialogue timeline", error))?;
    Ok(total_frames)
}

pub async fn assemble_dialogue_timeline(
    program: impl Into<PathBuf>,
    segments: &[AlignedSegment],
    output: impl AsRef<Path>,
    source_duration_ms: u64,
    cancellation: CancellationToken,
) -> Result<()> {
    let program = program.into();
    let output = output.as_ref().to_path_buf();
    let scratch = PcmScratch::new(&output, "dialogue");
    let raw_path = scratch.path.clone();
    let segments = segments.to_vec();
    let write_path = raw_path.clone();
    tokio::task::spawn_blocking(move || {
        write_dialogue_timeline(&segments, write_path, source_duration_ms)
    })
    .await??;
    run_command(
        encode_f32_flac_command(program, raw_path, output, None),
        cancellation,
    )
    .await?;
    Ok(())
}

fn read_f32_chunk(reader: &mut BufReader<File>, samples: &mut Vec<f32>) -> Result<usize> {
    let frame_size = size_of::<f32>() * STREAMING_MIX_CHANNELS;
    samples.resize(STREAMING_MIX_CHUNK_FRAMES * STREAMING_MIX_CHANNELS, 0.0);
    let bytes = bytemuck::cast_slice_mut(samples);
    let mut read = 0;
    while read < bytes.len() {
        let count = reader
            .read(&mut bytes[read..])
            .map_err(|error| pcm_io("reading streaming PCM", error))?;
        if count == 0 {
            break;
        }
        read += count;
    }
    if read == 0 {
        return Ok(0);
    }
    if !read.is_multiple_of(frame_size) {
        return Err(DubbingError::parse(
            "streaming PCM",
            "the input ended in an incomplete stereo frame",
        ));
    }
    let sample_count = read / size_of::<f32>();
    Ok(sample_count / STREAMING_MIX_CHANNELS)
}

fn mix_ducked_pcm(
    background: &Path,
    dialogue: &Path,
    output: &Path,
    windows: &[DialogueMixWindow],
    mix: MixConfig,
    cancellation: CancellationToken,
) -> Result<()> {
    mix.validate()?;
    if windows.iter().any(|window| {
        !window.start_sec.is_finite()
            || !window.end_sec.is_finite()
            || window.start_sec < 0.0
            || window.end_sec <= window.start_sec
    }) {
        return Err(DubbingError::invalid_input(
            "dialogue mixing",
            "every dialogue window must have finite, positive duration",
        ));
    }
    let windows = windows.to_vec();
    let mut background_reader = BufReader::new(open_pcm_file(background)?);
    let mut dialogue_reader = BufReader::new(open_pcm_file(dialogue)?);
    let mut writer = BufWriter::new(create_pcm_file(output)?);
    let mut background_samples = Vec::new();
    let mut dialogue_samples = Vec::new();
    let duck = 10_f64.powf(-f64::from(mix.ducking_db) / 20.0) as f32;
    let dub_gain = 10_f32.powf(mix.accompaniment_gain / 20.0);
    let mut range_start_frames = 0_u64;
    loop {
        if cancellation.is_cancelled() {
            return Err(DubbingError::Cancelled);
        }
        let frame_count = read_f32_chunk(&mut background_reader, &mut background_samples)?;
        if frame_count == 0 {
            break;
        }
        read_f32_chunk(&mut dialogue_reader, &mut dialogue_samples)?;
        dialogue_samples.resize(frame_count * STREAMING_MIX_CHANNELS, 0.0);
        let range_start_sec = range_start_frames as f64 / f64::from(STREAMING_MIX_SAMPLE_RATE);
        let envelope = compute_ducking_envelope(
            frame_count,
            STREAMING_MIX_SAMPLE_RATE,
            &windows,
            range_start_sec,
        );
        for (frame, envelope_gain) in envelope.iter().copied().enumerate() {
            let gain = 1.0 - envelope_gain + duck * envelope_gain;
            for channel in 0..STREAMING_MIX_CHANNELS {
                let index = frame * STREAMING_MIX_CHANNELS + channel;
                background_samples[index] =
                    background_samples[index] * gain + dialogue_samples[index] * dub_gain;
            }
        }
        let samples = &background_samples[..frame_count * STREAMING_MIX_CHANNELS];
        writer
            .write_all(bytemuck::cast_slice(samples))
            .map_err(|error| pcm_io("writing ducked dialogue mix", error))?;
        range_start_frames += frame_count as u64;
    }
    writer
        .flush()
        .map_err(|error| pcm_io("flushing ducked dialogue mix", error))
}

pub async fn mix_ducked_dialogue(
    program: impl Into<PathBuf>,
    original: impl AsRef<Path>,
    dialogue: impl AsRef<Path>,
    windows: &[DialogueMixWindow],
    output: impl AsRef<Path>,
    mix: MixConfig,
    cancellation: CancellationToken,
) -> Result<()> {
    mix.validate()?;
    let program = program.into();
    let output = output.as_ref().to_path_buf();
    let background = PcmScratch::new(&output, "background");
    let dialogue_pcm = PcmScratch::new(&output, "dialogue-input");
    run_command(
        decode_f32_command(program.clone(), original.as_ref(), &background.path),
        cancellation.clone(),
    )
    .await?;
    run_command(
        decode_f32_command(program.clone(), dialogue.as_ref(), &dialogue_pcm.path),
        cancellation.clone(),
    )
    .await?;
    let mixed = PcmScratch::new(&output, "mixed");
    let background_path = background.path.clone();
    let dialogue_path = dialogue_pcm.path.clone();
    let mixed_path = mixed.path.clone();
    let blocking_mixed_path = mixed_path.clone();
    let windows = windows.to_vec();
    let blocking_cancellation = cancellation.clone();
    tokio::task::spawn_blocking(move || {
        mix_ducked_pcm(
            &background_path,
            &dialogue_path,
            &blocking_mixed_path,
            &windows,
            mix,
            blocking_cancellation,
        )
    })
    .await??;
    let filter = format!(
        "alimiter=limit=0.98,loudnorm=I={}:TP=-1.5:LRA=11",
        mix.target_lufs
    );
    run_command(
        encode_f32_flac_command(program, mixed_path, output, Some(&filter)),
        cancellation,
    )
    .await?;
    Ok(())
}

pub fn mux_dub_command(
    program: impl Into<PathBuf>,
    source: impl AsRef<Path>,
    dubbed_audio: impl AsRef<Path>,
    output: impl AsRef<Path>,
    probe: &MediaProbeResult,
    target_language: &LanguageCode,
    title: &str,
) -> Result<CommandSpec> {
    probe.validate_for_dubbing()?;
    if title.trim().is_empty() {
        return Err(DubbingError::invalid_input(
            "muxing",
            "the audio title must not be empty",
        ));
    }
    let original_audio_count = probe.audio_streams.len();
    let container = MuxContainer::for_output(output.as_ref());
    let duration = format!("{:.3}", probe.duration_ms as f64 / 1_000.0);
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        source.as_ref().as_os_str().into(),
        "-i".into(),
        dubbed_audio.as_ref().as_os_str().into(),
        "-map".into(),
        "0:v".into(),
        "-map".into(),
        "1:a:0".into(),
        "-map".into(),
        "0:a?".into(),
        "-map".into(),
        "0:s?".into(),
        "-map_metadata".into(),
        "0".into(),
        "-c:v".into(),
        "copy".into(),
    ];
    command.argv.extend(mux_codec_arguments(container, None));
    command.argv.extend([
        "-metadata:s:a:0".into(),
        format!("language={}", target_language.as_str()).into(),
        "-metadata:s:a:0".into(),
        format!("title={title}").into(),
        "-disposition:a:0".into(),
        "default".into(),
    ]);
    for index in 0..original_audio_count {
        let output_index = index + 1;
        command.argv.extend([
            format!("-metadata:s:a:{output_index}").into(),
            "title=Original".into(),
            format!("-disposition:a:{output_index}").into(),
            "0".into(),
        ]);
    }
    if container.faststart {
        command
            .argv
            .extend(["-movflags".into(), "+faststart".into()]);
    }
    command.argv.extend([
        "-t".into(),
        duration.into(),
        output.as_ref().as_os_str().into(),
    ]);
    Ok(command)
}

pub fn preview_clip_command(
    program: impl Into<PathBuf>,
    source: impl AsRef<Path>,
    start_sec: f64,
    length_sec: f64,
    dubbed_audio: impl AsRef<Path>,
    output: impl AsRef<Path>,
) -> Result<CommandSpec> {
    if !start_sec.is_finite() || start_sec < 0.0 || !length_sec.is_finite() || length_sec <= 0.0 {
        return Err(DubbingError::invalid_input(
            "preview clip",
            "start must be nonnegative and length must be positive",
        ));
    }
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-ss".into(),
        format!("{start_sec:.3}").into(),
        "-t".into(),
        format!("{length_sec:.3}").into(),
        "-i".into(),
        source.as_ref().as_os_str().into(),
        "-i".into(),
        dubbed_audio.as_ref().as_os_str().into(),
        "-map".into(),
        "0:v:0".into(),
        "-map".into(),
        "1:a:0".into(),
        "-c:v".into(),
        "mpeg4".into(),
        "-q:v".into(),
        "4".into(),
        "-c:a".into(),
        "aac".into(),
        "-b:a".into(),
        "192k".into(),
        "-shortest".into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
}

pub fn poster_frame_command(
    program: impl Into<PathBuf>,
    source: impl AsRef<Path>,
    at_sec: f64,
    output: impl AsRef<Path>,
) -> CommandSpec {
    let at_sec = if at_sec.is_finite() {
        at_sec.max(0.0)
    } else {
        0.0
    };
    let mut command = CommandSpec::new(program);
    command.argv = vec![
        "-nostdin".into(),
        "-y".into(),
        "-ss".into(),
        format!("{at_sec:.3}").into(),
        "-i".into(),
        source.as_ref().as_os_str().into(),
        "-frames:v".into(),
        "1".into(),
        "-q:v".into(),
        "2".into(),
        output.as_ref().as_os_str().into(),
    ];
    command
}

pub async fn run_command(
    spec: CommandSpec,
    cancellation: CancellationToken,
) -> Result<CommandOutput> {
    if cancellation.is_cancelled() {
        return Err(DubbingError::Cancelled);
    }
    let display = spec.display_command();
    let program_name = spec.program.display().to_string();
    let mut child = Command::new(&spec.program)
        .args(&spec.argv)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|error| DubbingError::io(format!("spawning {display}"), error))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| DubbingError::Media("media command standard output was not piped".into()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| DubbingError::Media("media command standard error was not piped".into()))?;
    let stdout_task = tokio::spawn(read_all(stdout));
    let stderr_task = tokio::spawn(read_all(stderr));

    let status = tokio::select! {
        _ = cancellation.cancelled() => {
            child.kill().await.map_err(|error| {
                DubbingError::io(format!("killing {display}"), error)
            })?;
            let _ = child.wait().await;
            return Err(DubbingError::Cancelled);
        }
        status = child.wait() => {
            status.map_err(|error| {
                DubbingError::io(format!("waiting for {display}"), error)
            })?
        }
    };
    let stdout = stdout_task.await??;
    let stderr = stderr_task.await??;
    if !status.success() {
        return Err(DubbingError::ExternalCommand {
            program: program_name,
            status: status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "terminated by signal".into()),
            stderr: String::from_utf8_lossy(&stderr).trim().to_owned(),
        });
    }
    Ok(CommandOutput {
        status,
        stdout,
        stderr,
    })
}

async fn read_all<R>(mut reader: R) -> std::io::Result<Vec<u8>>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).await?;
    Ok(bytes)
}

fn parse_duration_ms(value: Option<&str>) -> Result<Option<u64>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.eq_ignore_ascii_case("n/a") || value.trim().is_empty() {
        return Ok(None);
    }
    let seconds = value.parse::<f64>().map_err(|error| {
        DubbingError::parse(
            "ffprobe output",
            format!("invalid duration `{value}`: {error}"),
        )
    })?;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(DubbingError::parse(
            "ffprobe output",
            format!("duration `{value}` must be finite and nonnegative"),
        ));
    }
    Ok(Some((seconds * 1_000.0).round() as u64))
}

#[cfg(test)]
mod tests {
    use super::{
        assemble_dialogue_timeline, audio_extraction_command, encode_f32_flac_command,
        extract_subtitle_command, find_embedded_subtitle_stream, mix_ducked_pcm, mkv_mux_command,
        mux_dub_command, parse_ffprobe_json, pick_original_audio_track, poster_frame_command,
        preview_clip_command, stem_mix_command, write_dialogue_timeline, SubtitleStreamInfo,
    };
    use crate::{
        audio::{DialogueMixWindow, WavAudio},
        config::{AudioTrackSelector, LanguageCode, MixConfig, SubtitleFormat},
        segments::{AlignedSegment, SpeakerId},
    };
    use meais_chat_engine::CancellationToken;
    use std::fs;
    use uuid::Uuid;

    fn probe() -> super::MediaProbeResult {
        parse_ffprobe_json(
            r#"{
                "format":{"duration":"12.500"},
                "streams":[
                    {"index":0,"codec_type":"video","codec_name":"h264","width":1920,"height":1080,"avg_frame_rate":"24/1"},
                    {"index":1,"codec_type":"audio","codec_name":"aac","channels":2,"sample_rate":"48000","tags":{"language":"en","title":"Original"}},
                    {"index":2,"codec_type":"audio","codec_name":"ac3","channels":6,"sample_rate":"48000","tags":{"language":"ru"}},
                    {"index":3,"codec_type":"subtitle","codec_name":"subrip","tags":{"language":"en"}}
                ]
            }"#,
        )
        .expect("probe")
    }

    #[test]
    fn probe_parser_retains_stream_metadata() {
        let probe = probe();
        assert_eq!(probe.duration_ms, 12_500);
        assert_eq!(probe.video_streams[0].width, Some(1920));
        assert_eq!(probe.audio_streams[1].channels, 6);
        assert_eq!(probe.subtitle_streams[0].language.as_deref(), Some("en"));
        let selected = probe
            .selected_audio(&AudioTrackSelector::Language(
                LanguageCode::new("ru").expect("language"),
            ))
            .expect("selected stream");
        assert_eq!(selected.index, 2);
    }

    #[test]
    fn probe_parser_rejects_invalid_numeric_values() {
        let input = r#"{"format":{"duration":"bad"},"streams":[]}"#;
        assert!(parse_ffprobe_json(input).is_err());
        let input = r#"{"format":{},"streams":[{"index":1,"codec_type":"audio","codec_name":"aac","sample_rate":"fast"}]}"#;
        assert!(parse_ffprobe_json(input).is_err());
    }

    #[test]
    fn extraction_selects_the_original_stream_and_flac_format() {
        let command =
            audio_extraction_command("ffmpeg", "film.mkv", 4, "source.wav", 2).expect("command");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|value| value.to_string_lossy())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-map", "0:4"]));
        assert!(args.windows(2).any(|pair| pair == ["-ar", "48000"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:a", "flac"]));
    }

    #[test]
    fn mixing_applies_ducking_and_loudness() {
        let command = stem_mix_command(
            "ffmpeg",
            "dialogue.wav",
            "accompaniment.wav",
            "mix.wav",
            MixConfig::default(),
        )
        .expect("command");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|value| value.to_string_lossy())
            .collect();
        let filter = args
            .windows(2)
            .find(|pair| pair[0] == "-filter_complex")
            .expect("filter")[1]
            .as_ref();
        assert!(filter.contains("sidechaincompress"));
        assert!(filter.contains("loudnorm=I=-16"));
        assert!(filter.contains("volume=1"));
        assert!(args.windows(2).any(|pair| pair == ["-ar", "48000"]));
        assert!(args.windows(2).any(|pair| pair == ["-ac", "2"]));
    }

    #[test]
    fn muxing_copies_video_and_original_audio_and_adds_metadata() {
        let command = mkv_mux_command(
            "ffmpeg",
            "source.mkv",
            "mix.wav",
            "dubbed.ass",
            "output.mkv",
            &probe(),
            &LanguageCode::new("ru").expect("language"),
            "Dubbed dialogue",
            SubtitleFormat::Ass,
        )
        .expect("command");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|value| value.to_string_lossy())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-c:v", "copy"]));
        assert!(!args.windows(2).any(|pair| pair == ["-c:v", "mpeg4"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:a", "copy"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:a:0", "flac"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:s:1", "ass"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-disposition:a:0", "default"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-disposition:a:1", "0"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-disposition:a:2", "0"]));
        assert!(args.windows(2).any(|pair| pair == ["-t", "12.500"]));
        assert!(args.iter().any(|arg| arg == "title=Original"));
        assert!(!args.iter().any(|arg| arg == "title=Dubbed Dubbed dialogue"));
        let maps = args
            .windows(2)
            .filter(|pair| pair[0] == "-map")
            .map(|pair| pair[1].as_ref())
            .collect::<Vec<_>>();
        assert_eq!(maps, ["0:v", "1:a:0", "0:a?", "0:s?", "2:s:0"]);
        assert!(args.iter().any(|arg| arg == "language=ru"));
        assert!(args.iter().any(|arg| arg == "title=Dubbed dialogue"));
        assert_eq!(args.last().map(AsRef::as_ref), Some("output.mkv"));
    }

    #[test]
    fn mp4_muxing_uses_compatible_codecs_and_case_insensitive_faststart() {
        for output in ["output.mp4", "output.MP4", "output.m4v"] {
            let command = mkv_mux_command(
                "ffmpeg",
                "source.mkv",
                "mix.wav",
                "dubbed.srt",
                output,
                &probe(),
                &LanguageCode::new("ru").expect("language"),
                "Dubbed dialogue",
                SubtitleFormat::Srt,
            )
            .expect("command");
            let args: Vec<_> = command
                .argv
                .iter()
                .map(|value| value.to_string_lossy())
                .collect();
            assert!(args.windows(2).any(|pair| pair == ["-c:a:0", "aac"]));
            assert!(args.windows(2).any(|pair| pair == ["-b:a:0", "192k"]));
            assert!(args.windows(2).any(|pair| pair == ["-c:a", "aac"]));
            assert!(args.windows(2).any(|pair| pair == ["-b:a", "192k"]));
            assert!(args.windows(2).any(|pair| pair == ["-c:s", "mov_text"]));
            assert!(args.windows(2).any(|pair| pair == ["-c:s:1", "mov_text"]));
            assert!(args
                .windows(2)
                .any(|pair| pair == ["-movflags", "+faststart"]));
            assert!(!args.iter().any(|argument| argument == "flac"));
            assert!(!args.iter().any(|argument| argument == "subrip"));
        }
    }

    #[test]
    fn mov_muxing_uses_mov_text_without_faststart() {
        let command = mux_dub_command(
            "ffmpeg",
            "source.mkv",
            "dub.wav",
            "output.mov",
            &probe(),
            &LanguageCode::new("ru").expect("language"),
            "Dubbed dialogue",
        )
        .expect("mux");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|value| value.to_string_lossy())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-c:a:0", "aac"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:s", "mov_text"]));
        assert!(!args.iter().any(|argument| argument == "-movflags"));
    }

    #[test]
    fn embedded_subtitles_prefer_matching_non_forced_text_streams() {
        let mut probe = probe();
        probe.subtitle_streams.push(SubtitleStreamInfo {
            index: 4,
            codec_name: "hdmv_pgs_subtitle".into(),
            language: Some("eng".into()),
            title: None,
        });
        probe.subtitle_streams.push(SubtitleStreamInfo {
            index: 5,
            codec_name: "ass".into(),
            language: Some("eng".into()),
            title: Some("Forced".into()),
        });
        probe.subtitle_streams.push(SubtitleStreamInfo {
            index: 6,
            codec_name: "subrip".into(),
            language: Some("en".into()),
            title: Some("Full".into()),
        });
        let selected = find_embedded_subtitle_stream(&probe, "en").expect("subtitle");
        assert_eq!(selected.index, 3);
        let command = extract_subtitle_command("ffmpeg", "film.mkv", selected, "captions.srt")
            .expect("command");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|arg| arg.to_string_lossy())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-map", "0:3"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:s", "srt"]));
        let picture = SubtitleStreamInfo {
            index: 4,
            codec_name: "hdmv_pgs_subtitle".into(),
            language: None,
            title: None,
        };
        assert!(extract_subtitle_command("ffmpeg", "film.mkv", &picture, "out.srt").is_err());
    }

    #[test]
    fn original_track_selection_skips_target_language_and_commentary() {
        let mut probe = probe();
        assert_eq!(pick_original_audio_track(&probe, "ru"), Some(1));
        probe.audio_streams[0].title = Some("Commentary".into());
        probe.audio_streams[0].language = Some("en".into());
        probe.audio_streams.push(crate::media::AudioStreamInfo {
            index: 4,
            codec_name: "aac".into(),
            channels: 2,
            channel_layout: None,
            sample_rate: Some(48_000),
            language: Some("eng".into()),
            title: None,
            duration_ms: None,
        });
        assert_eq!(pick_original_audio_track(&probe, "ru"), Some(4));
    }

    fn aligned(id: Uuid) -> AlignedSegment {
        AlignedSegment {
            source_segment_id: id,
            speaker: SpeakerId::new("speaker-a").expect("speaker"),
            target_start_ms: 1_000,
            target_end_ms: 2_000,
            start_ms: 1_000,
            end_ms: 2_000,
            audio_path: "line.wav".into(),
            stretch_rate: 1.0,
            shift_ms: 0,
            translated_text: "Hello".into(),
        }
    }

    #[test]
    fn timeline_mixes_hundreds_of_overlapping_clips_without_n_input_ffmpeg() {
        let directory = std::env::temp_dir().join(format!("meais-timeline-{}", Uuid::new_v4()));
        let clips = (0..250)
            .map(|index| {
                let path = directory.join(format!("line-{index:03}.wav"));
                let audio =
                    WavAudio::new(vec![(index + 1) as f32 * 0.001; 288], 48_000, 1).expect("clip");
                crate::audio::write_wav(&path, &audio).expect("WAV");
                let decoded = crate::audio::read_audio(&path).expect("decoded fixture");
                let mut segment = aligned(Uuid::new_v4());
                segment.start_ms = index * 4;
                segment.end_ms = segment.start_ms + 6;
                segment.audio_path = path;
                (segment, decoded)
            })
            .collect::<Vec<_>>();
        let segments = clips
            .iter()
            .map(|(segment, _)| segment.clone())
            .collect::<Vec<_>>();
        let raw = directory.join("timeline.f32le");
        let frames = write_dialogue_timeline(&segments, &raw, 2_000).expect("streamed timeline");
        assert_eq!(frames, 96_000);
        let bytes = fs::read(&raw).expect("raw timeline");
        let samples: &[f32] = bytemuck::cast_slice(&bytes);
        for index in 0..250_u64 {
            let start = (index * 192 + 48) as usize;
            let expected = clips[index as usize].1.samples[48]
                + if index == 0 {
                    0.0
                } else {
                    clips[(index - 1) as usize].1.samples[240]
                };
            assert!((samples[start * 2] - expected).abs() < 0.000_002);
            assert!((samples[start * 2 + 1] - expected).abs() < 0.000_002);
        }
        assert!(samples[samples.len() - 2_000..samples.len() - 1_998]
            .iter()
            .all(|sample| *sample == 0.0));
        let last_clip = 249 * 192;
        let last_frame = last_clip + clips[249].1.frame_count() - 1;
        assert_eq!(
            samples[last_frame * 2],
            clips[249].1.samples[clips[249].1.frame_count() - 1]
        );

        let command = encode_f32_flac_command("ffmpeg", raw, directory.join("timeline.flac"), None);
        assert_eq!(command.argv.iter().filter(|arg| *arg == "-i").count(), 1);
        assert!(command
            .argv
            .iter()
            .all(|arg| !arg.to_string_lossy().contains("amix")));
        assert!(
            command
                .argv
                .iter()
                .map(|arg| arg.to_string_lossy().len())
                .sum::<usize>()
                < 2_000
        );
        fs::remove_dir_all(directory).expect("test cleanup");
    }

    #[tokio::test]
    async fn timeline_encoder_produces_the_expected_flac_contract() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            return;
        }
        let directory =
            std::env::temp_dir().join(format!("meais-timeline-flac-{}", Uuid::new_v4()));
        let mut segment = aligned(Uuid::new_v4());
        segment.start_ms = 100;
        segment.end_ms = 110;
        segment.audio_path = directory.join("line.wav");
        crate::audio::write_wav(
            &segment.audio_path,
            &WavAudio::new(vec![0.25; 480], 48_000, 1).expect("audio"),
        )
        .expect("WAV");
        let output = directory.join("dialogue.flac");
        assemble_dialogue_timeline(
            "ffmpeg",
            &[segment],
            &output,
            1_000,
            CancellationToken::new(),
        )
        .await
        .expect("FLAC");
        let audio = crate::audio::read_audio(&output).expect("read FLAC");
        assert_eq!(audio.sample_rate, 48_000);
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.frame_count(), 48_000);
        assert!(audio.samples[4_800 * 2..5_280 * 2]
            .iter()
            .all(|sample| (*sample - 0.25).abs() < 0.000_1));
        fs::remove_dir_all(directory).expect("test cleanup");
    }

    #[test]
    fn rust_ducking_is_smooth_and_bounded_across_many_intervals_and_chunks() {
        let directory = std::env::temp_dir().join(format!("meais-ducking-{}", Uuid::new_v4()));
        let background = directory.join("background.f32le");
        let dialogue = directory.join("dialogue.f32le");
        let output = directory.join("mixed.f32le");
        fs::create_dir_all(&directory).expect("fixture directory");
        let frame_count = 200_000;
        let samples: Vec<u8> = (0..frame_count * 2)
            .flat_map(|_| 1.0_f32.to_le_bytes())
            .collect();
        fs::write(&background, samples)
            .and_then(|()| fs::write(&dialogue, vec![0; frame_count * 8]))
            .expect("fixtures");
        let mut windows = vec![DialogueMixWindow::new(0.1, 0.2)];
        for index in 0..300 {
            let start = 3.0 + index as f64 * 0.02;
            windows.push(DialogueMixWindow::new(start, start + 0.01));
        }
        let mix = MixConfig {
            ducking_db: 12.0,
            ..MixConfig::default()
        };
        mix_ducked_pcm(
            &background,
            &dialogue,
            &output,
            &windows,
            mix,
            CancellationToken::new(),
        )
        .expect("streamed ducking");
        let bytes = fs::read(output).expect("mixed audio");
        assert_eq!(bytes.len(), frame_count * 2 * size_of::<f32>());
        let samples: &[f32] = bytemuck::cast_slice(&bytes);
        let duck = 10_f64.powf(-12.0 / 20.0) as f32;
        for first in (0..frame_count).step_by(4_096) {
            let last = (first + 4_096).min(frame_count);
            let range_start = first as f64 / 48_000.0;
            let envelope =
                crate::audio::compute_ducking_envelope(last - first, 48_000, &windows, range_start);
            for frame in first..last {
                let expected = 1.0 - envelope[frame - first] + duck * envelope[frame - first];
                assert!(
                    (samples[frame * 2] - expected).abs() < 0.000_001,
                    "frame {frame}"
                );
                assert!(
                    (samples[frame * 2 + 1] - expected).abs() < 0.000_001,
                    "frame {frame}"
                );
            }
        }
        let envelope = crate::audio::compute_ducking_envelope(frame_count, 48_000, &windows, 0.0);
        let start = (0.1 * 48_000.0) as usize;
        let end = (0.2 * 48_000.0) as usize;
        assert!(envelope[start..end].iter().all(|mask| *mask == 1.0));
        assert!(envelope[start - 100] > 0.0 && envelope[start - 100] < 1.0);
        assert!(envelope[start - 100..start]
            .windows(2)
            .all(|pair| pair[1] >= pair[0]));
        assert!(envelope[end - 1..end + 100]
            .windows(2)
            .all(|pair| pair[1] <= pair[0]));
        for window in windows.iter().skip(1) {
            let start = ((window.start_sec * 48_000.0) as usize).min(frame_count);
            let end = ((window.end_sec * 48_000.0) as usize).min(frame_count);
            assert!(envelope[start..end].iter().all(|mask| *mask == 1.0));
        }
        fs::remove_dir_all(directory).expect("test cleanup");
    }

    #[test]
    fn dub_mux_preview_and_poster_commands_cover_delivery_paths() {
        let probe = probe();
        let mux = mux_dub_command(
            "ffmpeg",
            "source.mkv",
            "dub.wav",
            "out.mkv",
            &probe,
            &LanguageCode::new("ru").expect("language"),
            "Dubbed dialogue",
        )
        .expect("mux");
        let args: Vec<_> = mux.argv.iter().map(|arg| arg.to_string_lossy()).collect();
        assert!(args.windows(2).any(|pair| pair == ["-c:v", "copy"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:a", "copy"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:a:0", "flac"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-disposition:a:0", "default"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-disposition:a:1", "0"]));
        assert!(args.iter().any(|arg| arg == "title=Original"));
        assert!(args.windows(2).any(|pair| pair == ["-t", "12.500"]));

        let preview =
            preview_clip_command("ffmpeg", "source.mkv", 1.0, 10.0, "dub.wav", "preview.mp4")
                .expect("preview");
        let args: Vec<_> = preview
            .argv
            .iter()
            .map(|arg| arg.to_string_lossy())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-ss", "1.000"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:v", "mpeg4"]));
        assert!(
            preview_clip_command("ffmpeg", "source.mkv", 0.0, 0.0, "dub.wav", "bad.mp4").is_err()
        );

        let poster = poster_frame_command("ffmpeg", "source.mkv", -2.0, "poster.jpg");
        let args: Vec<_> = poster
            .argv
            .iter()
            .map(|arg| arg.to_string_lossy())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-ss", "0.000"]));
        assert!(args.windows(2).any(|pair| pair == ["-frames:v", "1"]));
    }
}
