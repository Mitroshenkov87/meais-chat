use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use meais_core::MeaisPaths;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::plotweaver::workflow::{
    ChapterDraft, OutlineNode, RevisionEntry, SceneCard,
};
use crate::{BooksError, Result};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StoryBible {
    #[serde(default)]
    pub characters: Vec<CharacterSheet>,
    #[serde(default)]
    pub world: Vec<WorldEntry>,
    #[serde(default)]
    pub timeline: Vec<TimelineEvent>,
    #[serde(default)]
    pub facts: Vec<ContinuityFact>,
}

impl StoryBible {
    pub fn character(&self, id: Uuid) -> Option<&CharacterSheet> {
        self.characters.iter().find(|character| character.id == id)
    }

    pub fn character_named(&self, name: &str) -> Option<&CharacterSheet> {
        let name = name.trim().to_lowercase();
        self.characters.iter().find(|character| {
            character.name.to_lowercase() == name
                || character
                    .aliases
                    .iter()
                    .any(|alias| alias.to_lowercase() == name)
        })
    }

    pub fn world_entry(&self, id: Uuid) -> Option<&WorldEntry> {
        self.world.iter().find(|entry| entry.id == id)
    }

    pub fn timeline_event(&self, id: Uuid) -> Option<&TimelineEvent> {
        self.timeline.iter().find(|event| event.id == id)
    }

    pub fn ordered_timeline(&self) -> Vec<&TimelineEvent> {
        let mut events: Vec<_> = self.timeline.iter().collect();
        events.sort_by_key(|event| event.order);
        events
    }

    pub fn summary(&self) -> String {
        let mut output = String::new();
        output.push_str("Characters:\n");
        for character in &self.characters {
            output.push_str(&format!(
                "- {} ({}): {}\n",
                character.name, character.role, character.description
            ));
            for (key, value) in &character.attributes {
                output.push_str(&format!("  {key}: {value}\n"));
            }
        }
        output.push_str("World:\n");
        for entry in &self.world {
            output.push_str(&format!(
                "- {} [{}]: {}\n",
                entry.name, entry.category, entry.description
            ));
        }
        output.push_str("Timeline:\n");
        for event in self.ordered_timeline() {
            output.push_str(&format!(
                "- Order {}: {}. {}\n",
                event.order, event.title, event.description
            ));
        }
        output.push_str("Facts:\n");
        for fact in &self.facts {
            output.push_str(&format!(
                "- {} {} = {}",
                fact.subject, fact.predicate, fact.value
            ));
            if let Some(source) = &fact.source {
                output.push_str(&format!(" (source: {source})"));
            }
            output.push('\n');
        }
        output
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterSheet {
    pub id: Uuid,
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub role: String,
    pub description: String,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_appearance_order: Option<i64>,
    #[serde(default)]
    pub notes: String,
}

impl CharacterSheet {
    pub fn new(name: impl Into<String>, role: impl Into<String>) -> Self {
        Self {
            id: Uuid::new_v4(),
            name: name.into(),
            aliases: Vec::new(),
            role: role.into(),
            description: String::new(),
            attributes: BTreeMap::new(),
            first_appearance_order: None,
            notes: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldEntry {
    pub id: Uuid,
    pub name: String,
    pub category: String,
    pub description: String,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
}

impl WorldEntry {
    pub fn new(
        name: impl Into<String>,
        category: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            name: name.into(),
            category: category.into(),
            description: description.into(),
            attributes: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineEvent {
    pub id: Uuid,
    pub title: String,
    pub description: String,
    pub order: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub story_day: Option<i32>,
    #[serde(default)]
    pub character_ids: Vec<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location_id: Option<Uuid>,
}

impl TimelineEvent {
    pub fn new(
        title: impl Into<String>,
        description: impl Into<String>,
        order: i64,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            title: title.into(),
            description: description.into(),
            order,
            story_day: None,
            character_ids: Vec::new(),
            location_id: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuityFact {
    pub id: Uuid,
    pub subject: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_id: Option<Uuid>,
    pub predicate: String,
    pub value: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_order: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_to_order: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub authoritative: bool,
}

impl ContinuityFact {
    pub fn new(
        subject: impl Into<String>,
        predicate: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            subject: subject.into(),
            subject_id: None,
            predicate: predicate.into(),
            value: value.into(),
            valid_from_order: None,
            valid_to_order: None,
            source: None,
            authoritative: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlotProject {
    pub id: Uuid,
    pub title: String,
    pub premise: String,
    pub genre: String,
    pub language: String,
    pub bible: StoryBible,
    #[serde(default)]
    pub outline: Vec<OutlineNode>,
    #[serde(default)]
    pub scenes: Vec<SceneCard>,
    #[serde(default)]
    pub drafts: Vec<ChapterDraft>,
    #[serde(default)]
    pub revisions: Vec<RevisionEntry>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl PlotProject {
    pub fn new(title: impl Into<String>, premise: impl Into<String>) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            title: title.into(),
            premise: premise.into(),
            genre: String::new(),
            language: "ru".into(),
            bible: StoryBible::default(),
            outline: Vec::new(),
            scenes: Vec::new(),
            drafts: Vec::new(),
            revisions: Vec::new(),
            created_at: now,
            updated_at: now,
        }
    }

    pub fn storage_dir(paths: &MeaisPaths) -> PathBuf {
        paths.state().join("books/plotweaver")
    }

    pub fn project_path(paths: &MeaisPaths, id: Uuid) -> PathBuf {
        Self::storage_dir(paths).join(format!("{id}.json"))
    }

    pub fn validate(&self) -> Result<()> {
        if self.title.trim().is_empty() {
            return Err(BooksError::invalid_input(
                "plot project",
                "the title must not be empty",
            ));
        }
        for event in &self.bible.timeline {
            for character_id in &event.character_ids {
                if self.bible.character(*character_id).is_none() {
                    return Err(BooksError::invalid_input(
                        "timeline event",
                        format!("event `{}` references an unknown character", event.title),
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn save(&mut self, paths: &MeaisPaths) -> Result<PathBuf> {
        self.validate()?;
        self.updated_at = Utc::now();
        let path = Self::project_path(paths, self.id);
        self.save_to(&path)?;
        Ok(path)
    }

    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                BooksError::io(format!("creating {}", parent.display()), error)
            })?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(path, bytes)
            .map_err(|error| BooksError::io(format!("writing {}", path.display()), error))
    }

    pub fn load(paths: &MeaisPaths, id: Uuid) -> Result<Self> {
        Self::load_from(Self::project_path(paths, id))
    }

    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
        let project: Self = serde_json::from_slice(&bytes)?;
        project.validate()?;
        Ok(project)
    }

    pub fn list(paths: &MeaisPaths) -> Result<Vec<PlotProjectSummary>> {
        let directory = Self::storage_dir(paths);
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => {
                return Err(BooksError::io(
                    format!("reading {}", directory.display()),
                    error,
                ))
            }
        };
        let mut projects = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| {
                BooksError::io(format!("reading {}", directory.display()), error)
            })?;
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) != Some("json") {
                continue;
            }
            let project = Self::load_from(&path)?;
            projects.push(PlotProjectSummary {
                id: project.id,
                title: project.title,
                genre: project.genre,
                updated_at: project.updated_at,
                chapter_count: project.drafts.len(),
            });
        }
        projects.sort_by(|left, right| right.updated_at.cmp(&left.updated_at));
        Ok(projects)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlotProjectSummary {
    pub id: Uuid,
    pub title: String,
    pub genre: String,
    pub updated_at: DateTime<Utc>,
    pub chapter_count: usize,
}
