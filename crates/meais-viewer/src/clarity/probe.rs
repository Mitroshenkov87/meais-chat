use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Rational {
    pub numerator: i64,
    pub denominator: i64,
}

impl Rational {
    pub fn new(numerator: i64, denominator: i64) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    pub fn as_f64(self) -> f64 {
        if self.denominator == 0 {
            0.0
        } else {
            self.numerator as f64 / self.denominator as f64
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub pix_fmt: String,
    pub fps: Rational,
    pub frames: u64,
    pub color_transfer: String,
    pub color_space: String,
    pub color_primaries: String,
    pub color_range: String,
    pub field_order: String,
    pub audio_codecs: Vec<String>,
    pub has_subtitles: bool,
    pub hdr: bool,
    pub dolby_vision: bool,
    pub side_data: Vec<String>,
}

impl Probe {
    pub fn fps_value(&self) -> f64 {
        self.fps.as_f64()
    }

    pub fn interlaced(&self) -> bool {
        !matches!(
            self.field_order.to_ascii_lowercase().as_str(),
            "" | "progressive" | "unknown"
        )
    }
}

pub fn parse_probe_json(text: &str) -> Result<Probe> {
    let data: Value = serde_json::from_str(text)?;
    parse_probe(&data)
}

pub fn parse_probe(data: &Value) -> Result<Probe> {
    let streams = data
        .get("streams")
        .and_then(Value::as_array)
        .ok_or_else(|| ViewerError::invalid_input("ffprobe", "ffprobe did not return streams"))?;
    let mut video = None;
    let mut audio = Vec::new();
    let mut subtitles = false;
    for stream in streams {
        let Some(stream) = stream.as_object() else {
            continue;
        };
        match text(stream.get("codec_type")).as_str() {
            "video" if video.is_none() => video = Some(stream),
            "audio" => audio.push(text(stream.get("codec_name"))),
            "subtitle" => subtitles = true,
            _ => {}
        }
    }
    let video = video
        .ok_or_else(|| ViewerError::invalid_input("ffprobe", "the file has no video stream"))?;
    let side_data = video
        .get("side_data_list")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_object)
                .map(|item| text(item.get("side_data_type")))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let transfer = text(video.get("color_transfer"));
    let hdr_transfer = matches!(
        transfer.to_ascii_lowercase().as_str(),
        "smpte2084" | "arib-std-b67" | "smpte428"
    );
    let hdr_metadata = side_data
        .iter()
        .any(|name| name.contains("Mastering display") || name.contains("Content light"));
    let dolby_vision = side_data
        .iter()
        .any(|name| name.to_ascii_uppercase().contains("DOVI") || name.contains("Dolby Vision"));
    let fps = rational(video.get("avg_frame_rate"));
    Ok(Probe {
        codec: text(video.get("codec_name")),
        width: integer(video.get("width")).max(0) as u32,
        height: integer(video.get("height")).max(0) as u32,
        pix_fmt: text(video.get("pix_fmt")),
        fps,
        frames: frame_count(video, data, fps),
        color_transfer: transfer,
        color_space: text(video.get("color_space")),
        color_primaries: text(video.get("color_primaries")),
        color_range: text(video.get("color_range")),
        field_order: video
            .get("field_order")
            .map(|value| text(Some(value)))
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| "progressive".into()),
        audio_codecs: audio,
        has_subtitles: subtitles,
        hdr: hdr_transfer || hdr_metadata || dolby_vision,
        dolby_vision,
        side_data,
    })
}

fn frame_count(video: &serde_json::Map<String, Value>, data: &Value, fps: Rational) -> u64 {
    for key in ["nb_frames", "nb_read_frames"] {
        if let Some(value) = video.get(key).and_then(Value::as_str) {
            if value.bytes().all(|byte| byte.is_ascii_digit()) {
                if let Ok(count) = value.parse::<u64>() {
                    if count > 0 {
                        return count;
                    }
                }
            }
        }
    }
    let mut duration = number(video.get("duration"));
    if duration <= 0.0 {
        duration = data
            .get("format")
            .and_then(Value::as_object)
            .map(|format| number(format.get("duration")))
            .unwrap_or(0.0);
    }
    let fps = fps.as_f64();
    if fps > 0.0 && duration > 0.0 {
        ((duration * fps).round() as u64).max(1)
    } else {
        0
    }
}

pub fn require_sdr(probe: &Probe) -> Result<()> {
    if probe.dolby_vision {
        return Err(ViewerError::UnsupportedFormat(
            "This file is Dolby Vision. Clarity restores SDR only, and a Dolby Vision RPU would be dropped."
                .into(),
        ));
    }
    if probe.hdr {
        return Err(ViewerError::UnsupportedFormat(
            "This file is HDR. Clarity restores SDR only. HDR10 is a later version.".into(),
        ));
    }
    if probe.width == 0 || probe.height == 0 {
        return Err(ViewerError::invalid_input(
            "video size",
            "the video size could not be read",
        ));
    }
    Ok(())
}

pub fn probe_command(ffprobe: &str, source: &Path) -> Vec<String> {
    [
        ffprobe.into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-print_format".into(),
        "json".into(),
        "-show_streams".into(),
        "-show_format".into(),
        "-show_chapters".into(),
        source.to_string_lossy().into_owned(),
    ]
    .into()
}

pub fn run_probe(ffprobe: &str, source: &Path) -> Result<Probe> {
    let command = probe_command(ffprobe, source);
    let output = Command::new(&command[0])
        .args(&command[1..])
        .output()
        .map_err(|error| ViewerError::io("starting ffprobe", error))?;
    if !output.status.success() {
        return Err(ViewerError::Worker(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    parse_probe_json(&String::from_utf8_lossy(&output.stdout))
}

fn text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Number(value)) => value.to_string(),
        Some(Value::Bool(value)) => value.to_string(),
        _ => String::new(),
    }
}

fn integer(value: Option<&Value>) -> i64 {
    value
        .and_then(Value::as_i64)
        .or_else(|| {
            value
                .and_then(Value::as_str)
                .and_then(|text| text.parse().ok())
        })
        .unwrap_or(0)
}

fn number(value: Option<&Value>) -> f64 {
    value
        .and_then(Value::as_f64)
        .or_else(|| {
            value.and_then(Value::as_str).and_then(|text| {
                if let Some((numerator, denominator)) = text.split_once('/') {
                    match (numerator.parse::<f64>(), denominator.parse::<f64>()) {
                        (Ok(numerator), Ok(denominator)) if denominator != 0.0 => {
                            Some(numerator / denominator)
                        }
                        _ => None,
                    }
                } else {
                    text.parse().ok()
                }
            })
        })
        .unwrap_or(0.0)
}

fn rational(value: Option<&Value>) -> Rational {
    if let Some(text) = value.and_then(Value::as_str) {
        if let Some((numerator, denominator)) = text.split_once('/') {
            if let (Ok(numerator), Ok(denominator)) =
                (numerator.trim().parse(), denominator.trim().parse())
            {
                return Rational::new(numerator, denominator);
            }
        }
    }
    let value = number(value);
    if value.is_finite() && value > 0.0 {
        Rational::new((value * 1_000_000.0).round() as i64, 1_000_000)
    } else {
        Rational::default()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{parse_probe, probe_command, require_sdr};
    use std::path::Path;

    #[test]
    fn parses_rational_fps_fallback_frames_and_stream_facts() {
        let probe = parse_probe(&json!({
            "streams": [
                {"codec_type":"video", "codec_name":"av1", "width":1920, "height":"1080",
                 "pix_fmt":"yuv420p", "avg_frame_rate":"24000/1001", "duration":"2.002"},
                {"codec_type":"audio", "codec_name":"aac"},
                {"codec_type":"subtitle", "codec_name":"subrip"}
            ]
        }))
        .expect("probe");
        assert_eq!(probe.frames, 48);
        assert!((probe.fps_value() - 24.0 / 1.001).abs() < 1e-9);
        assert!(probe.has_subtitles);
        assert_eq!(probe.audio_codecs, ["aac"]);
        require_sdr(&probe).expect("SDR");
    }

    #[test]
    fn refuses_hdr_dolby_vision_and_bad_sizes() {
        let hdr = parse_probe(&json!({"streams":[{"codec_type":"video", "width":10,
            "height":10, "color_transfer":"smpte2084", "nb_frames":"1"}]}))
        .expect("HDR probe");
        assert!(require_sdr(&hdr).is_err());
        let dolby = parse_probe(&json!({"streams":[{"codec_type":"video", "width":10,
            "height":10, "side_data_list":[{"side_data_type":"DOVI configuration record"}]}]}))
        .expect("Dolby probe");
        assert!(dolby.dolby_vision && dolby.hdr);
        assert!(require_sdr(&dolby).is_err());
    }

    #[test]
    fn command_uses_argument_vectors() {
        let command = probe_command("ffprobe", Path::new("a file.mkv"));
        assert_eq!(command.last().expect("source"), "a file.mkv");
        assert!(command.contains(&"-show_chapters".to_string()));
    }
}
