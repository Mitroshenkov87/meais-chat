use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{BooksError, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookProject {
    pub id: Uuid,
    pub metadata: BookMetadata,
    pub chapters: Vec<Chapter>,
    #[serde(default)]
    pub speakers: Vec<SpeakerProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl BookProject {
    pub fn new(metadata: BookMetadata) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            metadata,
            chapters: Vec::new(),
            speakers: Vec::new(),
            source_path: None,
            source_sha256: None,
            created_at: now,
            updated_at: now,
        }
    }

    pub fn reindex(&mut self) {
        for (chapter_index, chapter) in self.chapters.iter_mut().enumerate() {
            chapter.index = chapter_index;
            for (paragraph_index, paragraph) in chapter.paragraphs.iter_mut().enumerate() {
                paragraph.index = paragraph_index;
            }
        }
        self.updated_at = Utc::now();
    }

    pub fn validate(&self) -> Result<()> {
        if self.metadata.title.trim().is_empty() {
            return Err(BooksError::invalid_input(
                "book metadata",
                "the title must not be empty",
            ));
        }
        for chapter in &self.chapters {
            for paragraph in &chapter.paragraphs {
                paragraph.validate(&paragraph.text)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BookMetadata {
    pub title: String,
    pub authors: Vec<String>,
    pub language: String,
    pub description: Option<String>,
    pub publisher: Option<String>,
    pub identifier: Option<String>,
    pub series: Option<String>,
    pub cover_path: Option<PathBuf>,
}

pub fn detect_text_language(text: &str) -> &'static str {
    let cyrillic = text
        .chars()
        .filter(|character| matches!(*character, '\u{0400}'..='\u{052f}'))
        .count();
    let latin = text
        .chars()
        .filter(|character| character.is_ascii_alphabetic())
        .count();
    if cyrillic > latin {
        "ru"
    } else {
        "en"
    }
}

impl Default for BookMetadata {
    fn default() -> Self {
        Self {
            title: "Untitled book".into(),
            authors: Vec::new(),
            language: String::new(),
            description: None,
            publisher: None,
            identifier: None,
            series: None,
            cover_path: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chapter {
    pub id: Uuid,
    pub title: String,
    pub index: usize,
    pub paragraphs: Vec<Paragraph>,
    pub narration: NarrationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioSegmentRef>,
}

impl Chapter {
    pub fn new(title: impl Into<String>, paragraphs: Vec<Paragraph>) -> Self {
        let mut chapter = Self {
            id: Uuid::new_v4(),
            title: title.into(),
            index: 0,
            paragraphs,
            narration: NarrationStatus::Pending,
            audio: None,
        };
        for (index, paragraph) in chapter.paragraphs.iter_mut().enumerate() {
            paragraph.index = index;
        }
        chapter
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Paragraph {
    pub id: Uuid,
    pub index: usize,
    pub text: String,
    #[serde(default)]
    pub speaker_spans: Vec<SpeakerSpan>,
    pub narration: NarrationStatus,
    #[serde(default)]
    pub audio_segments: Vec<AudioSegmentRef>,
}

impl Paragraph {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            id: Uuid::new_v4(),
            index: 0,
            text: text.into(),
            speaker_spans: Vec::new(),
            narration: NarrationStatus::Pending,
            audio_segments: Vec::new(),
        }
    }

    pub fn validate(&self, text: &str) -> Result<()> {
        for span in &self.speaker_spans {
            span.validate(text)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerSpan {
    pub speaker_id: Uuid,
    pub start_char: usize,
    pub end_char: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

impl SpeakerSpan {
    pub fn new(speaker_id: Uuid, start_char: usize, end_char: usize) -> Self {
        Self {
            speaker_id,
            start_char,
            end_char,
            speaker_name: None,
            confidence: None,
        }
    }

    pub fn validate(&self, text: &str) -> Result<()> {
        let length = text.chars().count();
        if self.start_char >= self.end_char || self.end_char > length {
            return Err(BooksError::invalid_input(
                "speaker span",
                format!(
                    "character range {}..{} is invalid for {length} characters",
                    self.start_char, self.end_char
                ),
            ));
        }
        if self
            .confidence
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(BooksError::invalid_input(
                "speaker span",
                "confidence must be between zero and one",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeakerProfile {
    pub id: Uuid,
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_id: Option<Uuid>,
    pub is_narrator: bool,
    #[serde(default)]
    pub notes: String,
}

impl SpeakerProfile {
    pub fn new(name: impl Into<String>, is_narrator: bool) -> Self {
        Self {
            id: Uuid::new_v4(),
            name: name.into(),
            aliases: Vec::new(),
            voice_id: None,
            is_narrator,
            notes: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrationStatus {
    #[default]
    Pending,
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioSegmentRef {
    pub id: Uuid,
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapter_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paragraph_id: Option<Uuid>,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

impl AudioSegmentRef {
    pub fn new(
        path: impl Into<PathBuf>,
        duration_ms: u64,
        sample_rate: u32,
        channels: u16,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            path: path.into(),
            chapter_id: None,
            paragraph_id: None,
            duration_ms,
            sample_rate,
            channels,
            voice_id: None,
            sha256: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Mp3,
    Opus,
    Flac,
    M4b,
    Wav,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Opus => "opus",
            Self::Flac => "flac",
            Self::M4b => "m4b",
            Self::Wav => "wav",
        }
    }

    pub fn media_type(self) -> &'static str {
        match self {
            Self::Mp3 => "audio/mpeg",
            Self::Opus => "audio/ogg",
            Self::Flac => "audio/flac",
            Self::M4b => "audio/mp4",
            Self::Wav => "audio/wav",
        }
    }
}
