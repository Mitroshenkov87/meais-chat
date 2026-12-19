use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::audiobook::model::BookProject;
use crate::{BooksError, Result};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaybackStatus {
    #[default]
    Stopped,
    Playing,
    Paused,
    Buffering,
    Ended,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChapterPosition {
    pub chapter_id: Uuid,
    pub paragraph_id: Option<Uuid>,
    pub position_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaybackBookmark {
    pub id: Uuid,
    pub position: ChapterPosition,
    pub label: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaybackParagraph {
    pub id: Uuid,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaybackChapter {
    pub id: Uuid,
    pub title: String,
    pub duration_ms: u64,
    pub paragraphs: Vec<PlaybackParagraph>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaybackState {
    pub project_id: Uuid,
    pub status: PlaybackStatus,
    pub position: ChapterPosition,
    pub speed: f32,
    pub volume: f32,
    pub chapters: Vec<PlaybackChapter>,
    pub bookmarks: Vec<PlaybackBookmark>,
}

impl PlaybackState {
    pub fn new(project: &BookProject) -> Result<Self> {
        let first = project.chapters.first().ok_or_else(|| {
            BooksError::invalid_input("playback project", "the book has no chapters")
        })?;
        let chapters = project
            .chapters
            .iter()
            .map(|chapter| {
                let paragraphs: Vec<_> = chapter
                    .paragraphs
                    .iter()
                    .map(|paragraph| PlaybackParagraph {
                        id: paragraph.id,
                        duration_ms: paragraph
                            .audio_segments
                            .iter()
                            .map(|segment| segment.duration_ms)
                            .sum(),
                    })
                    .collect();
                let paragraph_duration = paragraphs.iter().map(|item| item.duration_ms).sum();
                PlaybackChapter {
                    id: chapter.id,
                    title: chapter.title.clone(),
                    duration_ms: chapter
                        .audio
                        .as_ref()
                        .map(|audio| audio.duration_ms)
                        .unwrap_or(paragraph_duration),
                    paragraphs,
                }
            })
            .collect();
        Ok(Self {
            project_id: project.id,
            status: PlaybackStatus::Stopped,
            position: ChapterPosition {
                chapter_id: first.id,
                paragraph_id: first.paragraphs.first().map(|paragraph| paragraph.id),
                position_ms: 0,
            },
            speed: 1.0,
            volume: 1.0,
            chapters,
            bookmarks: Vec::new(),
        })
    }

    pub fn play(&mut self) {
        if self.status == PlaybackStatus::Ended {
            self.position.position_ms = 0;
        }
        self.status = PlaybackStatus::Playing;
    }

    pub fn pause(&mut self) {
        if matches!(self.status, PlaybackStatus::Playing | PlaybackStatus::Buffering) {
            self.status = PlaybackStatus::Paused;
        }
    }

    pub fn stop(&mut self) {
        self.status = PlaybackStatus::Stopped;
        self.position.position_ms = 0;
        if let Some(chapter) = self.current_chapter() {
            self.position.paragraph_id = chapter.paragraphs.first().map(|paragraph| paragraph.id);
        }
    }

    pub fn set_buffering(&mut self, buffering: bool) {
        if buffering && self.status == PlaybackStatus::Playing {
            self.status = PlaybackStatus::Buffering;
        } else if !buffering && self.status == PlaybackStatus::Buffering {
            self.status = PlaybackStatus::Playing;
        }
    }

    pub fn set_speed(&mut self, speed: f32) -> Result<()> {
        if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
            return Err(BooksError::invalid_input(
                "playback speed",
                "speed must be between 0.25 and 4.0",
            ));
        }
        self.speed = speed;
        Ok(())
    }

    pub fn set_volume(&mut self, volume: f32) -> Result<()> {
        if !volume.is_finite() || !(0.0..=1.0).contains(&volume) {
            return Err(BooksError::invalid_input(
                "playback volume",
                "volume must be between zero and one",
            ));
        }
        self.volume = volume;
        Ok(())
    }

    pub fn jump_to_chapter(&mut self, chapter_id: Uuid) -> Result<()> {
        let chapter = self
            .chapters
            .iter()
            .find(|chapter| chapter.id == chapter_id)
            .ok_or_else(|| BooksError::not_found("playback chapter", chapter_id))?;
        self.position = ChapterPosition {
            chapter_id,
            paragraph_id: chapter.paragraphs.first().map(|paragraph| paragraph.id),
            position_ms: 0,
        };
        if self.status == PlaybackStatus::Ended {
            self.status = PlaybackStatus::Paused;
        }
        Ok(())
    }

    pub fn jump_to_paragraph(
        &mut self,
        chapter_id: Uuid,
        paragraph_id: Uuid,
    ) -> Result<()> {
        let chapter = self
            .chapters
            .iter()
            .find(|chapter| chapter.id == chapter_id)
            .ok_or_else(|| BooksError::not_found("playback chapter", chapter_id))?;
        let paragraph_index = chapter
            .paragraphs
            .iter()
            .position(|paragraph| paragraph.id == paragraph_id)
            .ok_or_else(|| BooksError::not_found("playback paragraph", paragraph_id))?;
        let position_ms = chapter.paragraphs[..paragraph_index]
            .iter()
            .map(|paragraph| paragraph.duration_ms)
            .sum();
        self.position = ChapterPosition {
            chapter_id,
            paragraph_id: Some(paragraph_id),
            position_ms,
        };
        if self.status == PlaybackStatus::Ended {
            self.status = PlaybackStatus::Paused;
        }
        Ok(())
    }

    pub fn next_chapter(&mut self) -> Result<bool> {
        self.step_chapter(true)
    }

    pub fn previous_chapter(&mut self) -> Result<bool> {
        if self.position.position_ms > 3_000 {
            self.position.position_ms = 0;
            return Ok(true);
        }
        self.step_chapter(false)
    }

    pub fn add_bookmark(&mut self, label: impl Into<String>) -> PlaybackBookmark {
        let bookmark = PlaybackBookmark {
            id: Uuid::new_v4(),
            position: self.position.clone(),
            label: label.into(),
            created_at: Utc::now(),
        };
        self.bookmarks.push(bookmark.clone());
        self.bookmarks
            .sort_by_key(|bookmark| bookmark.created_at);
        bookmark
    }

    pub fn remove_bookmark(&mut self, bookmark_id: Uuid) -> Result<PlaybackBookmark> {
        let index = self
            .bookmarks
            .iter()
            .position(|bookmark| bookmark.id == bookmark_id)
            .ok_or_else(|| BooksError::not_found("playback bookmark", bookmark_id))?;
        Ok(self.bookmarks.remove(index))
    }

    pub fn jump_to_bookmark(&mut self, bookmark_id: Uuid) -> Result<()> {
        let bookmark = self
            .bookmarks
            .iter()
            .find(|bookmark| bookmark.id == bookmark_id)
            .cloned()
            .ok_or_else(|| BooksError::not_found("playback bookmark", bookmark_id))?;
        if let Some(paragraph_id) = bookmark.position.paragraph_id {
            self.jump_to_paragraph(bookmark.position.chapter_id, paragraph_id)?;
        } else {
            self.jump_to_chapter(bookmark.position.chapter_id)?;
        }
        self.position.position_ms = bookmark
            .position
            .position_ms
            .min(self.current_chapter_duration());
        Ok(())
    }

    pub fn tick(&mut self, elapsed_ms: u64) {
        if self.status != PlaybackStatus::Playing {
            return;
        }
        let adjusted = (elapsed_ms as f64 * self.speed as f64).round() as u64;
        self.position.position_ms = self.position.position_ms.saturating_add(adjusted);
        let duration = self.current_chapter_duration();
        if duration > 0 && self.position.position_ms >= duration {
            let index = self.current_chapter_index().unwrap_or(0);
            if index + 1 < self.chapters.len() {
                let next = self.chapters[index + 1].id;
                let _ = self.jump_to_chapter(next);
            } else {
                self.position.position_ms = duration;
                self.status = PlaybackStatus::Ended;
            }
        }
    }

    fn step_chapter(&mut self, forward: bool) -> Result<bool> {
        let index = self
            .current_chapter_index()
            .ok_or_else(|| BooksError::InvalidState("the current chapter is missing".into()))?;
        let next = if forward {
            index.checked_add(1)
        } else {
            index.checked_sub(1)
        };
        let Some(next) = next.filter(|next| *next < self.chapters.len()) else {
            return Ok(false);
        };
        self.jump_to_chapter(self.chapters[next].id)?;
        Ok(true)
    }

    fn current_chapter(&self) -> Option<&PlaybackChapter> {
        self.chapters
            .iter()
            .find(|chapter| chapter.id == self.position.chapter_id)
    }

    fn current_chapter_index(&self) -> Option<usize> {
        self.chapters
            .iter()
            .position(|chapter| chapter.id == self.position.chapter_id)
    }

    fn current_chapter_duration(&self) -> u64 {
        self.current_chapter()
            .map(|chapter| chapter.duration_ms)
            .unwrap_or(0)
    }
}
