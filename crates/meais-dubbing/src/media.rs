use std::{
    collections::BTreeMap,
    ffi::OsString,
    path::{Path, PathBuf},
    process::Stdio,
};

use meais_chat_engine::CancellationToken;
use serde::{Deserialize, Serialize};
use tokio::{io::AsyncReadExt, process::Command};

use crate::{
    config::{AudioTrackSelector, LanguageCode, MixConfig, SubtitleFormat},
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
            AudioTrackSelector::Language(language) => self
                .audio_streams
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
                }),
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
        "pcm_s24le".into(),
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
        "pcm_s24le".into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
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
    let dubbed_audio_index = probe.audio_streams.len();
    let dubbed_subtitle_index = probe.subtitle_streams.len();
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
        "0:a?".into(),
        "-map".into(),
        "1:a:0".into(),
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
        "-c:a".into(),
        "copy".into(),
        format!("-c:a:{dubbed_audio_index}").into(),
        "flac".into(),
        "-c:s".into(),
        "copy".into(),
        format!("-c:s:{dubbed_subtitle_index}").into(),
        subtitle_format.ffmpeg_codec().into(),
        format!("-metadata:s:a:{dubbed_audio_index}").into(),
        format!("language={}", target_language.as_str()).into(),
        format!("-metadata:s:a:{dubbed_audio_index}").into(),
        format!("title={dubbed_audio_title}").into(),
        format!("-disposition:a:{dubbed_audio_index}").into(),
        "0".into(),
        format!("-metadata:s:s:{dubbed_subtitle_index}").into(),
        format!("language={}", target_language.as_str()).into(),
        format!("-metadata:s:s:{dubbed_subtitle_index}").into(),
        format!("title=Dubbed {dubbed_audio_title}").into(),
        output.as_ref().as_os_str().into(),
    ];
    Ok(command)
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
    let stdout = child.stdout.take().ok_or_else(|| {
        DubbingError::Media("media command standard output was not piped".into())
    })?;
    let stderr = child.stderr.take().ok_or_else(|| {
        DubbingError::Media("media command standard error was not piped".into())
    })?;
    let stdout_task = tokio::spawn(read_all(stdout));
    let stderr_task = tokio::spawn(read_all(stderr));

    let status = loop {
        tokio::select! {
            _ = cancellation.cancelled() => {
                child.kill().await.map_err(|error| {
                    DubbingError::io(format!("killing {display}"), error)
                })?;
                let _ = child.wait().await;
                return Err(DubbingError::Cancelled);
            }
            status = child.wait() => {
                break status.map_err(|error| {
                    DubbingError::io(format!("waiting for {display}"), error)
                })?;
            }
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
        audio_extraction_command, mkv_mux_command, parse_ffprobe_json, stem_mix_command,
    };
    use crate::config::{AudioTrackSelector, LanguageCode, MixConfig, SubtitleFormat};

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
    fn extraction_selects_the_original_stream_and_pcm_format() {
        let command = audio_extraction_command("ffmpeg", "film.mkv", 4, "source.wav", 2)
            .expect("command");
        let args: Vec<_> = command
            .argv
            .iter()
            .map(|value| value.to_string_lossy())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-map", "0:4"]));
        assert!(args.windows(2).any(|pair| pair == ["-ar", "48000"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:a", "pcm_s24le"]));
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
        assert!(args.windows(2).any(|pair| pair == ["-c:a", "copy"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:a:2", "flac"]));
        assert!(args.windows(2).any(|pair| pair == ["-c:s:1", "ass"]));
        assert!(args.iter().any(|arg| arg == "language=ru"));
        assert!(args.iter().any(|arg| arg == "title=Dubbed dialogue"));
        assert_eq!(args.last().map(AsRef::as_ref), Some("output.mkv"));
    }
}
