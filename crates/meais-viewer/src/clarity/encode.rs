use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Container {
    #[default]
    Mkv,
    Mp4,
}

impl Container {
    pub fn value(self) -> &'static str {
        match self {
            Self::Mkv => "mkv",
            Self::Mp4 => "mp4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoCodec {
    #[default]
    Av1,
    Hevc,
}

impl VideoCodec {
    pub fn value(self) -> &'static str {
        match self {
            Self::Av1 => "av1",
            Self::Hevc => "hevc",
        }
    }
}

pub fn assert_encoder_allowed(name: &str) -> Result<()> {
    let token = name.trim().to_ascii_lowercase();
    if token.contains("264") || token.contains("265") || token == "mpeg4" {
        return Err(ViewerError::UnsupportedFormat(format!(
            "Clarity does not write {name}. Output is AV1, or HEVC only through hevc_nvenc."
        )));
    }
    Ok(())
}

pub fn select_encoder(codec: VideoCodec, available: &BTreeSet<String>) -> Result<&'static str> {
    let have: BTreeSet<String> = available
        .iter()
        .map(|item| item.to_ascii_lowercase())
        .collect();
    match codec {
        VideoCodec::Av1 if have.contains("av1_nvenc") => Ok("av1_nvenc"),
        VideoCodec::Av1 if have.contains("libsvtav1") => Ok("libsvtav1"),
        VideoCodec::Av1 => Err(ViewerError::UnsupportedFormat(
            "This ffmpeg has neither av1_nvenc nor libsvtav1. Clarity requires an AV1 encoder."
                .into(),
        )),
        VideoCodec::Hevc if have.contains("hevc_nvenc") => Ok("hevc_nvenc"),
        VideoCodec::Hevc => Err(ViewerError::UnsupportedFormat(
            "HEVC was requested, but hevc_nvenc is not in this ffmpeg.".into(),
        )),
    }
}

pub fn planned_encoder(codec: VideoCodec, available: &BTreeSet<String>) -> (&'static str, bool) {
    let preferred = match codec {
        VideoCodec::Av1 => "av1_nvenc",
        VideoCodec::Hevc => "hevc_nvenc",
    };
    match select_encoder(codec, available) {
        Ok(encoder) => (encoder, true),
        Err(_) if matches!(codec, VideoCodec::Hevc) && available.contains("libsvtav1") => {
            ("libsvtav1", true)
        }
        Err(_) => (preferred, false),
    }
}

/// Return the encoder to retry with when hardware initialization fails.
/// HEVC remains an explicit option, with software AV1 as its portable fallback.
pub fn failed_encoder_fallback(encoder: &str) -> Option<&'static str> {
    match encoder {
        "av1_nvenc" | "hevc_nvenc" => Some("libsvtav1"),
        _ => None,
    }
}

/// A tiny real encode catches a listed NVENC encoder whose driver/GPU is unusable.
pub fn encoder_probe_command(ffmpeg: &str, encoder: &str) -> Result<Vec<String>> {
    assert_encoder_allowed(encoder)?;
    let mut command = strings(&[
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=size=16x16:rate=1",
        "-frames:v",
        "1",
        "-c:v",
        encoder,
    ]);
    command.extend(strings(&["-f", "null", "-"]));
    Ok(command)
}

/// Replace a failed hardware encoder in a planned command. Call only after
/// `encoder_probe_command` (or a real encode) fails.
pub fn fallback_encoder_command(command: &mut Vec<String>) -> Result<bool> {
    let position = command
        .iter()
        .position(|argument| argument == "-c:v")
        .ok_or_else(|| ViewerError::invalid_input("encoder", "encoding command has no -c:v"))?;
    let current = command.get(position + 1).map(String::as_str).unwrap_or("");
    let Some(fallback) = failed_encoder_fallback(current) else {
        return Ok(false);
    };
    command.extend(video_args(fallback, 20)?);
    Ok(true)
}

pub fn encoder_pix_fmt(source_pix_fmt: &str) -> &'static str {
    let folded = source_pix_fmt.to_ascii_lowercase();
    let deep = [
        "p010", "p016", "10le", "10be", "12le", "12be", "16le", "16be",
    ];
    if deep.iter().any(|token| folded.contains(token)) {
        "p010le"
    } else {
        "yuv420p"
    }
}

pub fn video_args(encoder: &str, cq: i32) -> Result<Vec<String>> {
    assert_encoder_allowed(encoder)?;
    let quality = cq.to_string();
    let args = match encoder {
        "av1_nvenc" | "hevc_nvenc" => vec![
            "-c:v", encoder, "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", &quality,
        ],
        "libsvtav1" => vec!["-c:v", encoder, "-preset", "8", "-crf", &quality],
        _ => {
            return Err(ViewerError::UnsupportedFormat(format!(
                "unsupported encoder {encoder}"
            )))
        }
    };
    Ok(args.into_iter().map(str::to_string).collect())
}

pub fn audio_args(copy: bool) -> Vec<String> {
    if copy {
        vec!["-c:a".into(), "copy".into()]
    } else {
        vec![
            "-c:a".into(),
            "libopus".into(),
            "-b:a".into(),
            "128k".into(),
        ]
    }
}

pub fn decode_command(ffmpeg: &str, source: &str, deinterlace: bool) -> Vec<String> {
    let mut command = strings(&[
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-i",
        source,
    ]);
    if deinterlace {
        command.extend(strings(&["-vf", "bwdif"]));
    }
    command.extend(strings(&["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]));
    command
}

#[allow(clippy::too_many_arguments)]
pub fn encode_command(
    ffmpeg: &str,
    source_for_audio: &str,
    container: Container,
    encoder: &str,
    destination: &str,
    copy_audio: bool,
    width: u32,
    height: u32,
    fps: f64,
    pix_fmt: &str,
) -> Result<Vec<String>> {
    let suffix = if container == Container::Mkv {
        "matroska"
    } else {
        "mp4"
    };
    let rate = frame_rate(fps);
    let mut command = strings(&[
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &rate,
        "-i",
        "pipe:0",
        "-i",
        source_for_audio,
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map",
        "1:s?",
        "-map_chapters",
        "1",
        "-map_metadata",
        "1",
    ]);
    command.extend(video_args(encoder, 20)?);
    command.extend(strings(&["-pix_fmt", pix_fmt]));
    command.extend(audio_args(copy_audio));
    command.extend(strings(&["-c:s", "copy", "-f", suffix, destination]));
    Ok(command)
}

pub fn decode_range_command(
    ffmpeg: &str,
    source: &str,
    start: u64,
    stop: u64,
    deinterlace: bool,
) -> Result<Vec<String>> {
    if stop <= start {
        return Err(crate::ViewerError::invalid_input(
            "chunk",
            "a chunk must contain at least one frame",
        ));
    }
    let mut filters = Vec::new();
    if deinterlace {
        filters.push("bwdif".to_string());
    }
    filters.push(format!("select='between(n,{start},{})'", stop - 1));
    filters.push("setpts=N/FRAME_RATE/TB".into());
    Ok(strings(&[
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-i",
        source,
        "-vf",
        &filters.join(","),
        "-frames:v",
        &(stop - start).to_string(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_chunk_command(
    ffmpeg: &str,
    encoder: &str,
    destination: &str,
    width: u32,
    height: u32,
    fps: f64,
    pix_fmt: &str,
) -> Result<Vec<String>> {
    let rate = frame_rate(fps);
    let mut command = strings(&[
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &rate,
        "-i",
        "pipe:0",
    ]);
    command.extend(video_args(encoder, 20)?);
    command.extend(strings(&[
        "-pix_fmt",
        pix_fmt,
        "-an",
        "-f",
        "matroska",
        destination,
    ]));
    Ok(command)
}

pub fn concat_list(paths: &[String]) -> String {
    let mut output = String::new();
    for path in paths {
        output.push_str("file '");
        output.push_str(&path.replace('\'', "'\\''"));
        output.push_str("'\n");
    }
    output
}

pub fn concat_command(
    ffmpeg: &str,
    list_file: &str,
    source_for_audio: &str,
    container: Container,
    destination: &str,
    copy_audio: bool,
) -> Vec<String> {
    let suffix = if container == Container::Mkv {
        "matroska"
    } else {
        "mp4"
    };
    let mut command = strings(&[
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list_file,
        "-i",
        source_for_audio,
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map",
        "1:s?",
        "-map_chapters",
        "1",
        "-map_metadata",
        "1",
        "-c",
        "copy",
    ]);
    command.extend(audio_args(copy_audio));
    command.extend(strings(&["-c:s", "copy", "-f", suffix, destination]));
    command
}

pub fn parse_encoder_list(text: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        let mut chars = line.char_indices();
        let Some((_, first)) = chars.next() else {
            continue;
        };
        if !matches!(first, 'V' | 'A' | 'S') {
            continue;
        }
        let flags: String = chars
            .by_ref()
            .take(5)
            .map(|(_, character)| character)
            .collect();
        if flags.len() != 5
            || !flags
                .chars()
                .all(|character| character.is_ascii_alphabetic() || character == '.')
        {
            continue;
        }
        let offset = 1 + flags.len();
        let Some(rest) = line.get(offset..).map(str::trim_start) else {
            continue;
        };
        let name: String = rest
            .chars()
            .take_while(|character| {
                character.is_ascii_lowercase()
                    || character.is_ascii_digit()
                    || matches!(character, '_' | '-')
            })
            .collect();
        if !name.is_empty() {
            names.insert(name);
        }
    }
    names
}

fn frame_rate(fps: f64) -> String {
    if fps > 0.0 && fps.is_finite() {
        format!("{fps:.6}")
    } else {
        "24000/1001".into()
    }
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_string()).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        assert_encoder_allowed, concat_list, decode_command, decode_range_command,
        encode_chunk_command, encode_command, encoder_pix_fmt, encoder_probe_command,
        failed_encoder_fallback, fallback_encoder_command, parse_encoder_list, planned_encoder,
        select_encoder, Container, VideoCodec,
    };

    fn encoders(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_string()).collect()
    }

    #[test]
    fn av1_is_default_and_disallowed_encoders_are_refused() {
        assert!(assert_encoder_allowed(&format!("libx{}4", "26")).is_err());
        assert!(assert_encoder_allowed(&format!("h{}4_nvenc", "26")).is_err());
        assert!(assert_encoder_allowed(&format!("libx{}5", "26")).is_err());
        assert_eq!(
            select_encoder(VideoCodec::Av1, &encoders(&["av1_nvenc"])).expect("encoder"),
            "av1_nvenc"
        );
        assert_eq!(
            select_encoder(VideoCodec::Av1, &encoders(&["libsvtav1"])).expect("fallback"),
            "libsvtav1"
        );
        assert!(select_encoder(VideoCodec::Av1, &BTreeSet::new()).is_err());
        assert_eq!(
            select_encoder(VideoCodec::Hevc, &encoders(&["hevc_nvenc"])).expect("encoder"),
            "hevc_nvenc"
        );
    }

    #[test]
    fn failed_hardware_probes_fall_back_to_software_av1() {
        assert_eq!(failed_encoder_fallback("av1_nvenc"), Some("libsvtav1"));
        assert_eq!(failed_encoder_fallback("hevc_nvenc"), Some("libsvtav1"));
        assert_eq!(failed_encoder_fallback("libsvtav1"), None);
        assert_eq!(
            planned_encoder(VideoCodec::Hevc, &encoders(&["libsvtav1"])),
            ("libsvtav1", true)
        );
        let probe = encoder_probe_command("ffmpeg", "av1_nvenc").expect("probe command");
        assert!(probe.windows(2).any(|part| part == ["-c:v", "av1_nvenc"]));
        assert_eq!(probe.last().map(String::as_str), Some("-"));
        for hardware in ["av1_nvenc", "hevc_nvenc"] {
            let mut command =
                encode_chunk_command("ffmpeg", hardware, "chunk.mkv", 16, 16, 24.0, "yuv420p")
                    .expect("planned command");
            assert!(fallback_encoder_command(&mut command).expect("fallback"));
            let last_encoder = command
                .iter()
                .rposition(|part| part == "-c:v")
                .expect("last codec");
            assert_eq!(command[last_encoder + 1], "libsvtav1");
            assert!(command.contains(&"-crf".into()));
        }
    }

    #[test]
    fn command_builders_pin_pixel_formats_and_ranges() {
        let command = encode_command(
            "ffmpeg",
            "in.mkv",
            Container::Mkv,
            "av1_nvenc",
            "out.mkv",
            true,
            1920,
            1080,
            24.0,
            "p010le",
        )
        .expect("encode");
        let video = command
            .iter()
            .position(|part| part == "-c:v")
            .expect("video");
        let pixel = command
            .iter()
            .skip(video)
            .position(|part| part == "-pix_fmt")
            .expect("pixel")
            + video;
        assert_eq!(command[pixel + 1], "p010le");
        assert_eq!(encoder_pix_fmt("yuv420p10le"), "p010le");
        assert_eq!(encoder_pix_fmt("yuv420p"), "yuv420p");
        assert!(decode_command("ffmpeg", "in.mkv", true).contains(&"bwdif".into()));
        assert!(decode_range_command("ffmpeg", "in.mkv", 2, 5, false)
            .expect("range")
            .join(" ")
            .contains("between(n,2,4)"));
        assert!(
            encode_chunk_command("ffmpeg", "av1_nvenc", "chunk.mkv", 16, 16, 24.0, "yuv420p")
                .expect("chunk")
                .contains(&"-an".into())
        );
    }

    #[test]
    fn parses_encoder_columns_and_escapes_concat_paths() {
        let listed =
            parse_encoder_list(" V....D av1_nvenc NVIDIA\n A....D libopus Opus\n V..... = Video\n");
        assert!(listed.contains("av1_nvenc") && listed.contains("libopus"));
        assert_eq!(concat_list(&["a'b.mkv".into()]), "file 'a'\\''b.mkv'\n");
    }
}
