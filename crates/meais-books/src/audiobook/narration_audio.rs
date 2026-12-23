//! Encoding for newly synthesized narration intermediates. The worker's
//! existing IPC audio format is intentionally unchanged.

#[cfg(test)]
use std::fs;

use std::path::{Path, PathBuf};

use crate::audiobook::audio::{read_audio, write_flac, AudioBuffer};
use crate::{BooksError, Result};

pub fn write_narration(path: impl AsRef<Path>, audio: &AudioBuffer) -> Result<PathBuf> {
    let path = path.as_ref().with_extension("flac");
    write_flac(&path, audio)?;
    Ok(path)
}

pub fn read_narration(path: impl AsRef<Path>) -> Result<AudioBuffer> {
    read_audio(path).map_err(|error| {
        BooksError::InvalidState(format!("reading narration intermediate: {error}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flac_narration_round_trip_is_lossless_pcm16() {
        let directory =
            std::env::temp_dir().join(format!("meais-narration-{}", uuid::Uuid::new_v4()));
        let input = AudioBuffer::new(
            (0..1_024)
                .map(|index| (index as f32 * 0.07).sin() * 0.25)
                .collect(),
            24_000,
            1,
        )
        .unwrap();
        let path = write_narration(directory.join("chunk.wav"), &input).unwrap();
        assert_eq!(
            path.extension().and_then(|value| value.to_str()),
            Some("flac")
        );
        assert_eq!(&fs::read(&path).unwrap()[..4], b"fLaC");
        let decoded = read_narration(&path).unwrap();
        assert_eq!(decoded.sample_rate, 24_000);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.frame_count(), input.frame_count());
        for (actual, expected) in decoded.samples.iter().zip(&input.samples) {
            assert!((actual - expected).abs() <= 0.00004);
        }
        fs::remove_dir_all(directory).unwrap();
    }
}
