use std::path::Path;

use crate::{Result, ViewerError};

pub fn scene_command(ffmpeg: &str, source: &Path, threshold: f64) -> Vec<String> {
    vec![
        ffmpeg.into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-i".into(),
        source.to_string_lossy().into_owned(),
        "-an".into(),
        "-vf".into(),
        format!("select='gt(scene,{threshold:.4})',metadata=print:file=-"),
        "-f".into(),
        "null".into(),
        "-".into(),
    ]
}

pub fn parse_scene_cuts(text: &str, fps: f64) -> Vec<u64> {
    if fps <= 0.0 || !fps.is_finite() {
        return Vec::new();
    }
    let mut pending_time = None;
    let mut cuts = Vec::new();
    for line in text.lines() {
        if let Some(time) = field_number(line, "pts_time:") {
            pending_time = Some(time);
            continue;
        }
        if field_number(line, "lavfi.scene_score=").is_some() {
            if let Some(time) = pending_time.take() {
                let frame = (time * fps).round();
                if frame > 0.0 && frame <= u64::MAX as f64 {
                    cuts.push(frame as u64);
                }
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

fn field_number(line: &str, field: &str) -> Option<f64> {
    let start = line.find(field)? + field.len();
    let tail = &line[start..];
    let end = tail
        .char_indices()
        .take_while(|(_, character)| character.is_ascii_digit() || *character == '.')
        .map(|(index, character)| index + character.len_utf8())
        .last()
        .unwrap_or(0);
    tail[..end].parse().ok()
}

pub fn plan_chunks(frame_count: u64, cuts: &[u64], max_frames: u64) -> Result<Vec<(u64, u64)>> {
    if frame_count == 0 {
        return Err(ViewerError::invalid_input(
            "frame_count",
            "frame_count must be positive",
        ));
    }
    if max_frames == 0 {
        return Err(ViewerError::invalid_input(
            "max_frames",
            "max_frames must be positive",
        ));
    }
    let mut bounds = vec![0];
    bounds.extend(
        cuts.iter()
            .copied()
            .filter(|cut| *cut > 0 && *cut < frame_count),
    );
    bounds.push(frame_count);
    bounds.sort_unstable();
    bounds.dedup();
    let mut ranges = Vec::new();
    for pair in bounds.windows(2) {
        let (start, stop) = (pair[0], pair[1]);
        let mut cursor = start;
        while cursor < stop {
            ranges.push((cursor, stop.min(cursor + max_frames)));
            cursor += max_frames;
        }
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::{parse_scene_cuts, plan_chunks};

    #[test]
    fn chunks_reset_at_cuts_and_split_long_scenes() {
        assert_eq!(
            plan_chunks(10, &[4], 100).expect("chunks"),
            [(0, 4), (4, 10)]
        );
        assert_eq!(
            plan_chunks(2500, &[], 1000).expect("chunks"),
            [(0, 1000), (1000, 2000), (2000, 2500)]
        );
        let text = "frame:0 pts_time:0\nlavfi.scene_score=0.2\nframe:1 pts_time:1.0\nlavfi.scene_score=0.9\n";
        assert_eq!(parse_scene_cuts(text, 24.0), [24]);
        assert!(parse_scene_cuts(text, 0.0).is_empty());
    }

    #[test]
    fn metadata_print_pts_time_is_paired_with_its_score() {
        let text =
            "[Parsed_metadata_1] frame:0 pts_time:2.5\n[Parsed_metadata_1] lavfi.scene_score=0.8\n";
        assert_eq!(parse_scene_cuts(text, 10.0), [25]);
    }
}
