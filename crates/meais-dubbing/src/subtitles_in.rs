use std::{
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{DubbingError, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubtitleCue {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
}

impl SubtitleCue {
    pub fn new(start_sec: f64, end_sec: f64, text: impl Into<String>) -> Self {
        Self {
            start_sec,
            end_sec,
            text: text.into(),
        }
    }

    pub fn duration_sec(&self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

pub fn parse_srt(text: &str) -> Vec<SubtitleCue> {
    static BLOCKS: OnceLock<Regex> = OnceLock::new();
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let blocks = BLOCKS.get_or_init(|| Regex::new(r"\n\s*\n").expect("subtitle block regex"));
    blocks
        .split(
            normalized.trim_matches(|character: char| {
                character == '\u{feff}' || character.is_whitespace()
            }),
        )
        .filter_map(|block| {
            let lines: Vec<_> = block
                .lines()
                .filter(|line| !line.trim().is_empty())
                .collect();
            let timing = lines.iter().position(|line| line.contains("-->"))?;
            let (start, end) = lines[timing].split_once("-->")?;
            let start_sec = parse_timestamp(start).ok()?;
            let end_sec = parse_timestamp(end).ok()?;
            let body = lines[timing + 1..].join("\n").trim().to_owned();
            Some(SubtitleCue::new(start_sec, end_sec, body))
        })
        .collect()
}

pub fn parse_vtt(text: &str) -> Vec<SubtitleCue> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let text = normalized.trim_start_matches('\u{feff}');
    let body = if let Some(rest) = text.strip_prefix("WEBVTT") {
        rest.split_once('\n').map_or("", |(_, body)| body)
    } else {
        text
    };
    body.split("\n\n")
        .filter(|block| {
            let uppercase = block.trim_start().to_ascii_uppercase();
            !uppercase.starts_with("NOTE")
                && !uppercase.starts_with("STYLE")
                && !uppercase.starts_with("REGION")
        })
        .flat_map(parse_srt)
        .collect()
}

pub fn parse_ass(text: &str) -> Vec<SubtitleCue> {
    let mut format = Vec::new();
    let mut cues = Vec::new();
    for line in text.replace('\r', "").lines() {
        let line = line.trim_start_matches('\u{feff}');
        if let Some(value) = line.strip_prefix("Format:") {
            let candidate: Vec<_> = value
                .split(',')
                .map(|part| part.trim().to_ascii_lowercase())
                .collect();
            if candidate.iter().any(|part| part == "start")
                && candidate.iter().any(|part| part == "end")
                && candidate.iter().any(|part| part == "text")
            {
                format = candidate;
            }
        } else if let Some(value) = line.strip_prefix("Dialogue:") {
            if format.is_empty() {
                continue;
            }
            let parts: Vec<_> = value.trim_start().splitn(format.len(), ',').collect();
            if parts.len() != format.len() {
                continue;
            }
            let field = |name: &str| {
                format
                    .iter()
                    .position(|candidate| candidate == name)
                    .map(|index| parts[index].trim())
            };
            let (Some(start), Some(end), Some(body)) =
                (field("start"), field("end"), field("text"))
            else {
                continue;
            };
            let (Ok(start_sec), Ok(end_sec)) = (parse_timestamp(start), parse_timestamp(end))
            else {
                continue;
            };
            let body = strip_ass_overrides(body)
                .replace("\\N", "\n")
                .replace("\\n", "\n")
                .replace("\\h", " ")
                .trim()
                .to_owned();
            if end_sec > start_sec && !body.is_empty() {
                cues.push(SubtitleCue::new(start_sec, end_sec, body));
            }
        }
    }
    cues.sort_by(|left, right| left.start_sec.total_cmp(&right.start_sec));
    cues
}

pub fn parse_subtitles(text: &str, name: &str) -> Vec<SubtitleCue> {
    let lowercase = name.to_ascii_lowercase();
    let prefix = text.get(..2000).unwrap_or(text);
    if lowercase.ends_with(".ass")
        || lowercase.ends_with(".ssa")
        || prefix.contains("[Script Info]")
        || prefix.contains("[Events]")
    {
        parse_ass(text)
    } else if lowercase.ends_with(".vtt")
        || text.trim_start_matches('\u{feff}').starts_with("WEBVTT")
    {
        parse_vtt(text)
    } else {
        parse_srt(text)
    }
}

pub fn load_subtitles_file(path: impl AsRef<Path>) -> Result<Vec<SubtitleCue>> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
    Ok(parse_subtitles(
        &decode_subtitle_bytes(&bytes),
        &path.to_string_lossy(),
    ))
}

pub fn decode_subtitle_bytes(data: &[u8]) -> String {
    if let Some(rest) = data.strip_prefix(&[0xef, 0xbb, 0xbf]) {
        return String::from_utf8_lossy(rest).into_owned();
    }
    if let Some(rest) = data.strip_prefix(&[0xff, 0xfe]) {
        return decode_utf16(rest, true);
    }
    if let Some(rest) = data.strip_prefix(&[0xfe, 0xff]) {
        return decode_utf16(rest, false);
    }
    if let Ok(text) = std::str::from_utf8(data) {
        return text.to_owned();
    }
    if let Some(text) = decode_cp1251(data) {
        return text;
    }
    data.iter().map(|byte| char::from(*byte)).collect()
}

fn decode_utf16(data: &[u8], little_endian: bool) -> String {
    let units = data.as_chunks::<2>().0.iter().map(|pair| {
        if little_endian {
            u16::from_le_bytes([pair[0], pair[1]])
        } else {
            u16::from_be_bytes([pair[0], pair[1]])
        }
    });
    char::decode_utf16(units)
        .map(|result| result.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

fn decode_cp1251(data: &[u8]) -> Option<String> {
    data.iter().map(|byte| cp1251_char(*byte)).collect()
}

fn cp1251_char(byte: u8) -> Option<char> {
    let code = match byte {
        0x00..=0x7f | 0xc0..=0xff => {
            return char::from_u32(u32::from(byte) + if byte >= 0xc0 { 0x350 } else { 0 })
        }
        0x80 => 0x0402,
        0x81 => 0x0403,
        0x82 => 0x201a,
        0x83 => 0x0453,
        0x84 => 0x201e,
        0x85 => 0x2026,
        0x86 => 0x2020,
        0x87 => 0x2021,
        0x88 => 0x20ac,
        0x89 => 0x2030,
        0x8a => 0x0409,
        0x8b => 0x2039,
        0x8c => 0x040a,
        0x8d => 0x040c,
        0x8e => 0x040b,
        0x8f => 0x040f,
        0x90 => 0x0452,
        0x91 => 0x2018,
        0x92 => 0x2019,
        0x93 => 0x201c,
        0x94 => 0x201d,
        0x95 => 0x2022,
        0x96 => 0x2013,
        0x97 => 0x2014,
        0x98 => return None,
        0x99 => 0x2122,
        0x9a => 0x0459,
        0x9b => 0x203a,
        0x9c => 0x045a,
        0x9d => 0x045c,
        0x9e => 0x045b,
        0x9f => 0x045f,
        0xa0 => 0x00a0,
        0xa1 => 0x040e,
        0xa2 => 0x045e,
        0xa3 => 0x0408,
        0xa4 => 0x00a4,
        0xa5 => 0x0490,
        0xa6 => 0x00a6,
        0xa7 => 0x00a7,
        0xa8 => 0x0401,
        0xa9 => 0x00a9,
        0xaa => 0x0404,
        0xab => 0x00ab,
        0xac => 0x00ac,
        0xad => 0x00ad,
        0xae => 0x00ae,
        0xaf => 0x0407,
        0xb0 => 0x00b0,
        0xb1 => 0x00b1,
        0xb2 => 0x0406,
        0xb3 => 0x0456,
        0xb4 => 0x0491,
        0xb5 => 0x00b5,
        0xb6 => 0x00b6,
        0xb7 => 0x00b7,
        0xb8 => 0x0451,
        0xb9 => 0x2116,
        0xba => 0x0454,
        0xbb => 0x00bb,
        0xbc => 0x0458,
        0xbd => 0x0405,
        0xbe => 0x0455,
        0xbf => 0x0457,
    };
    char::from_u32(code)
}

fn parse_timestamp(value: &str) -> Result<f64> {
    static TIMESTAMP: OnceLock<Regex> = OnceLock::new();
    let regex = TIMESTAMP.get_or_init(|| {
        Regex::new(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})").expect("timestamp regex")
    });
    let captures = regex.captures(value.trim()).ok_or_else(|| {
        DubbingError::parse(
            "subtitle timestamp",
            format!("invalid timestamp `{}`", value.trim()),
        )
    })?;
    let number = |index| {
        captures
            .get(index)
            .map(|value| value.as_str())
            .unwrap_or("0")
            .parse::<f64>()
            .map_err(|error| DubbingError::parse("subtitle timestamp", error.to_string()))
    };
    let hours = number(1)?;
    let minutes = number(2)?;
    let seconds = number(3)?;
    if minutes >= 60.0 || seconds >= 60.0 {
        return Err(DubbingError::parse(
            "subtitle timestamp",
            format!("invalid timestamp `{}`", value.trim()),
        ));
    }
    let fraction = captures.get(4).map_or("", |value| value.as_str());
    let milliseconds = format!("{fraction:0<3}")
        .parse::<f64>()
        .map_err(|error| DubbingError::parse("subtitle timestamp", error.to_string()))?;
    Ok(hours * 3_600.0 + minutes * 60.0 + seconds + milliseconds / 1_000.0)
}

fn tags_regex() -> &'static Regex {
    static TAGS: OnceLock<Regex> = OnceLock::new();
    TAGS.get_or_init(|| {
        Regex::new(r"(?s)</?[a-zA-Z][^>]*>|\{\\[^}]*\}|\{[^}]*\}").expect("tag regex")
    })
}

fn strip_ass_overrides(text: &str) -> String {
    static OVERRIDES: OnceLock<Regex> = OnceLock::new();
    OVERRIDES
        .get_or_init(|| Regex::new(r"(?s)\{[^}]*\}").expect("override regex"))
        .replace_all(text, "")
        .into_owned()
}

fn sdh_regex() -> &'static Regex {
    static SDH: OnceLock<Regex> = OnceLock::new();
    SDH.get_or_init(|| Regex::new(r"[\[(][^\])]{1,60}[\])]").expect("SDH regex"))
}

fn speaker_regex() -> &'static Regex {
    static SPEAKER: OnceLock<Regex> = OnceLock::new();
    SPEAKER.get_or_init(|| {
        Regex::new(r"^\s*(?:[\[(]([[:alpha:]][[:alpha:] .'-]{0,24})[\])]|([[:upper:]А-ЯЁ][[:upper:]А-ЯЁ .'-]{1,24}))\s*:\s*").expect("speaker regex")
    })
}

pub fn sdh_speaker(text: &str) -> Option<String> {
    let text = tags_regex().replace_all(text, "");
    let captures = speaker_regex().captures(&text)?;
    captures
        .get(1)
        .or_else(|| captures.get(2))
        .map(|value| value.as_str().trim().to_owned())
}

pub fn clean_text(text: &str) -> String {
    let text = tags_regex().replace_all(text, "");
    let mut lines: Vec<String> = Vec::new();
    for line in text.lines() {
        let line = speaker_regex().replace(line, "");
        let line = sdh_regex().replace_all(&line, "");
        let line = line.trim_start();
        let line = line
            .strip_prefix(['-', '–', '—'])
            .map_or(line, str::trim_start)
            .trim();
        if !line.is_empty() {
            lines.push(line.to_owned());
        }
    }
    whitespace_regex()
        .replace_all(&lines.join(" "), " ")
        .trim()
        .to_owned()
}

fn whitespace_regex() -> &'static Regex {
    static WHITESPACE: OnceLock<Regex> = OnceLock::new();
    WHITESPACE.get_or_init(|| Regex::new(r"\s+").expect("whitespace regex"))
}

pub fn is_music(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.contains(['♪', '♫', '♬']) {
        return true;
    }
    static MUSIC: OnceLock<Regex> = OnceLock::new();
    MUSIC
        .get_or_init(|| {
            Regex::new(r"(?i)^\W*[\[(](music|song|singing|sings|music playing|музыка|песня|поёт|поет|musik|gesang)[^\])]*[\])]\W*$").expect("music regex")
        })
        .is_match(trimmed)
}

pub fn estimate_subtitle_offset(
    cues: &[SubtitleCue],
    speech_windows: &[(f64, f64)],
    search_sec: f64,
    step_sec: f64,
) -> f64 {
    if cues.is_empty() || speech_windows.is_empty() || search_sec <= 0.0 || step_sec <= 0.0 {
        return 0.0;
    }
    let baseline = alignment_score(cues, speech_windows, 0.0);
    let mut best_score = baseline;
    let mut best_offset = 0.0;
    let steps = (search_sec / step_sec).floor() as i32;
    for index in -steps..=steps {
        let offset = f64::from(index) * step_sec;
        let score = alignment_score(cues, speech_windows, offset);
        if score > best_score * 1.02 {
            best_score = score;
            best_offset = offset;
        }
    }
    (best_offset * 100.0).round() / 100.0
}

fn alignment_score(cues: &[SubtitleCue], windows: &[(f64, f64)], offset: f64) -> f64 {
    cues.iter()
        .map(|cue| {
            windows
                .iter()
                .map(|(start, end)| {
                    (cue.end_sec + offset).min(*end) - (cue.start_sec + offset).max(*start)
                })
                .map(|overlap| overlap.max(0.0))
                .sum::<f64>()
        })
        .sum()
}

pub fn shift_subtitles(cues: &[SubtitleCue], offset_sec: f64) -> Vec<SubtitleCue> {
    cues.iter()
        .map(|cue| {
            SubtitleCue::new(
                (cue.start_sec + offset_sec).max(0.0),
                (cue.end_sec + offset_sec).max(0.0),
                cue.text.clone(),
            )
        })
        .collect()
}

pub fn find_sidecar_subtitles(video: impl AsRef<Path>, language: &str) -> Vec<PathBuf> {
    let video = video.as_ref();
    let Some(parent) = video.parent() else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for folder in std::iter::once(parent.to_path_buf()).chain(
        ["Subs", "subs", "Subtitles", "subtitles"]
            .iter()
            .map(|name| parent.join(name)),
    ) {
        let Ok(entries) = fs::read_dir(folder) else {
            continue;
        };
        files.extend(
            entries
                .filter_map(std::result::Result::ok)
                .filter_map(|entry| {
                    let path = entry.path();
                    let subtitle = path
                        .extension()
                        .and_then(|extension| extension.to_str())
                        .is_some_and(|extension| {
                            matches!(
                                extension.to_ascii_lowercase().as_str(),
                                "srt" | "vtt" | "ass" | "ssa"
                            )
                        });
                    (subtitle && path.is_file()).then_some(path)
                }),
        );
    }
    let stem = video
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default()
        .to_lowercase();
    files.retain(|path| {
        let candidate = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_default();
        language_matches(candidate, language) || candidate.to_lowercase() == stem
    });
    files.sort_by(|left, right| {
        let rank = |path: &Path| {
            let candidate = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or_default();
            (
                !language_matches(candidate, language),
                !candidate.to_lowercase().starts_with(&stem),
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_lowercase(),
            )
        };
        rank(left).cmp(&rank(right))
    });
    files.dedup();
    files
}

pub fn language_matches(name: &str, language: &str) -> bool {
    let aliases: &[&str] = match language.to_ascii_lowercase().as_str() {
        "ru" => &["ru", "rus", "russian", "рус"],
        "en" => &["en", "eng", "english"],
        "de" => &["de", "ger", "deu", "german"],
        _ => &[language],
    };
    name.to_lowercase()
        .split([' ', '.', '_', '-', '[', ']', '(', ')'])
        .any(|token| {
            aliases
                .iter()
                .any(|alias| token.eq_ignore_ascii_case(alias))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: &str = "1\n00:00:00,800 --> 00:00:04,300\nGood evening.\n\n2\n00:00:04,750 --> 00:00:09,310\nI almost stayed home.\n";

    #[test]
    fn parses_srt_and_skips_bad_blocks() {
        let spaced = SRT.replace("\n\n", "\n \n");
        let input = format!("bad block\n\nnot a time\n\n{spaced}");
        let cues = parse_srt(&input);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start_sec, 0.8);
        assert_eq!(cues[1].end_sec, 9.31);
    }

    #[test]
    fn parses_vtt_without_metadata_or_notes() {
        let input = "WEBVTT - test\n\nNOTE ignore this\n\n00:01.000 --> 00:02.500 align:start\n<i>Hi</i> there\n".replace('\n', "\r\n");
        let cues = parse_vtt(&input);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].start_sec, 1.0);
        assert_eq!(cues[1 - 1].end_sec, 2.5);
        assert_eq!(cues[0].text, "<i>Hi</i> there");
    }

    #[test]
    fn parses_ass_fields_commas_and_overrides() {
        let cues = parse_ass("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.50,0:00:03.00,Default,,0,0,0,,{\\i1}Hello,{\\i0} world\\Nagain\n");
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].start_sec, 1.5);
        assert_eq!(cues[0].text, "Hello, world\nagain");
    }

    #[test]
    fn detects_format_from_name_or_contents() {
        assert_eq!(parse_subtitles(SRT, "captions.vtt").len(), 2);
        assert_eq!(
            parse_subtitles(
                "[Events]\nFormat: Start, End, Text\nDialogue: 0:00:00.00,0:00:01.00,Hi\n",
                ""
            )
            .len(),
            1
        );
    }

    #[test]
    fn decodes_boms_utf16_and_cp1251() {
        assert_eq!(decode_subtitle_bytes(&[0xef, 0xbb, 0xbf, b'H', b'i']), "Hi");
        let utf16: Vec<u8> = "Привет".encode_utf16().flat_map(u16::to_le_bytes).collect();
        let mut le = vec![0xff, 0xfe];
        le.extend(utf16);
        assert_eq!(decode_subtitle_bytes(&le), "Привет");
        let utf16: Vec<u8> = "Hi".encode_utf16().flat_map(u16::to_be_bytes).collect();
        let mut be = vec![0xfe, 0xff];
        be.extend(utf16);
        assert_eq!(decode_subtitle_bytes(&be), "Hi");
        assert_eq!(
            decode_subtitle_bytes(&[0xcf, 0xf0, 0xe8, 0xe2, 0xe5, 0xf2]),
            "Привет"
        );
        assert_eq!(decode_subtitle_bytes(&[0x98, 0xe9]), "\u{98}é");
    }

    #[test]
    fn cleans_sdh_and_extracts_bracketed_or_uppercase_speakers() {
        assert_eq!(
            clean_text("JOHN: [door slams] <i>Hello!</i>\n- Bye."),
            "Hello! Bye."
        );
        assert_eq!(clean_text("[John]: Hello"), "Hello");
        assert_eq!(sdh_speaker("MARY: hi").as_deref(), Some("MARY"));
        assert_eq!(sdh_speaker("{\\i1}[John]: hi").as_deref(), Some("John"));
        assert_eq!(sdh_speaker("John: hi"), None);
    }

    #[test]
    fn detects_music_and_lyrics_without_matching_normal_dialogue() {
        assert!(is_music("♪ la la la ♪"));
        assert!(is_music("[MUSIC PLAYING]"));
        assert!(is_music("(песня)"));
        assert!(!is_music("Music is life"));
    }

    #[test]
    fn estimates_and_applies_a_constant_offset() {
        let windows = [(1.0, 3.0), (5.0, 7.0), (10.0, 12.0), (15.0, 16.0)];
        let cues: Vec<_> = windows
            .iter()
            .map(|(start, end)| SubtitleCue::new(start + 2.0, end + 2.0, "x"))
            .collect();
        assert!((estimate_subtitle_offset(&cues, &windows, 8.0, 0.1) + 2.0).abs() < 0.11);
        assert_eq!(shift_subtitles(&cues[..1], -2.0)[0].start_sec, 1.0);
        assert_eq!(estimate_subtitle_offset(&[], &windows, 8.0, 0.1), 0.0);
    }

    #[test]
    fn discovers_ranked_sidecars_and_loads_files() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let video = directory.path().join("The.Movie.2019.1080p.mkv");
        fs::write(&video, []).expect("video");
        let english = directory.path().join("The.Movie.2019.1080p.en.srt");
        let russian = directory.path().join("The.Movie.2019.1080p.ru.srt");
        fs::write(&english, SRT).expect("English subtitles");
        fs::write(&russian, SRT).expect("Russian subtitles");
        fs::create_dir(directory.path().join("Subs")).expect("subtitle directory");
        fs::write(directory.path().join("Subs/other.ru.ass"), "[Events]\n")
            .expect("other subtitles");
        let found = find_sidecar_subtitles(&video, "ru");
        assert_eq!(found[0], russian);
        assert_eq!(load_subtitles_file(&english).expect("subtitles").len(), 2);
        assert!(!find_sidecar_subtitles(&video, "ru").contains(&english));
    }
}
