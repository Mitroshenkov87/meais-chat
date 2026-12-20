use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::plotweaver::domain::BookRequest;
use crate::{BooksError, Result};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    #[serde(default)]
    pub finished: Vec<String>,
    #[serde(skip)]
    path: PathBuf,
}

impl Checkpoint {
    pub fn load(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if !path.is_file() {
            return Ok(Self {
                finished: Vec::new(),
                path,
            });
        }
        let mut checkpoint: Self = read_json(&path)?;
        checkpoint.path = path;
        Ok(checkpoint)
    }

    pub fn done(&self, step_id: &str) -> bool {
        self.finished.iter().any(|finished| finished == step_id)
    }

    pub fn mark(&mut self, step_id: &str) -> Result<()> {
        if !self.done(step_id) {
            self.finished.push(step_id.into());
        }
        self.save()
    }

    pub fn save(&self) -> Result<()> {
        write_json(&self.path, self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectStatus {
    pub state: String,
    pub gate: Option<String>,
    #[serde(default)]
    pub approved: Vec<String>,
}

impl Default for ProjectStatus {
    fn default() -> Self {
        Self {
            state: "created".into(),
            gate: None,
            approved: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Project {
    pub root: PathBuf,
}

impl Project {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn open_or_create(root: impl Into<PathBuf>, request: &BookRequest) -> Result<Self> {
        let project = Self::new(root);
        fs::create_dir_all(&project.root).map_err(|error| {
            BooksError::io(format!("creating {}", project.root.display()), error)
        })?;
        if !project.request_path().is_file() {
            project.save_request(request)?;
            project.set_status("created", None)?;
        }
        Ok(project)
    }

    pub fn request_path(&self) -> PathBuf {
        self.root.join("project.json")
    }

    pub fn artefacts(&self) -> PathBuf {
        self.root.join("artefacts")
    }

    pub fn export_dir(&self) -> PathBuf {
        self.root.join("export")
    }

    pub fn request(&self) -> Result<BookRequest> {
        read_json(self.request_path())
    }

    pub fn save_request(&self, request: &BookRequest) -> Result<()> {
        write_json(self.request_path(), request)
    }

    pub fn checkpoint(&self) -> Result<Checkpoint> {
        Checkpoint::load(self.root.join("checkpoint.json"))
    }

    pub fn status(&self) -> Result<ProjectStatus> {
        let path = self.root.join("status.json");
        if path.is_file() {
            read_json(path)
        } else {
            Ok(ProjectStatus::default())
        }
    }

    pub fn set_status(&self, state: &str, gate: Option<&str>) -> Result<()> {
        let mut status = self.status()?;
        status.state = state.into();
        status.gate = gate.map(str::to_owned);
        write_json(self.root.join("status.json"), &status)
    }

    pub fn approved_gates(&self) -> Result<BTreeSet<String>> {
        Ok(self.status()?.approved.into_iter().collect())
    }

    pub fn approve_gate(&self, gate: &str) -> Result<()> {
        let mut status = self.status()?;
        if !status.approved.iter().any(|approved| approved == gate) {
            status.approved.push(gate.into());
        }
        write_json(self.root.join("status.json"), &status)
    }

    pub fn write_artefact<T: Serialize>(&self, relative: &str, payload: &T) -> Result<()> {
        let path = self.artefact_path(relative)?;
        write_json(path, payload)
    }

    pub fn read_artefact(&self, relative: &str) -> Result<Value> {
        read_json(self.artefact_path(relative)?)
    }

    pub fn has_artefact(&self, relative: &str) -> bool {
        self.artefact_path(relative)
            .is_ok_and(|path| path.is_file())
    }

    pub fn artefact_path(&self, relative: &str) -> Result<PathBuf> {
        let path = Path::new(relative);
        if path.is_absolute()
            || path
                .components()
                .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
        {
            return Err(BooksError::invalid_input(
                "artefact path",
                "the path must stay inside the project artefacts folder",
            ));
        }
        Ok(self.artefacts().join(path))
    }

    pub fn write_raw(&self, step_id: &str, text: &str) -> Result<()> {
        let path = self
            .root
            .join("raw")
            .join(format!("{}.txt", step_id.replace(':', "-")));
        write_text(&path, text)
    }

    pub fn canon(&self) -> Result<Canon> {
        Canon::load(self.root.join("canon.json"))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonCharacter {
    pub name: String,
    #[serde(default)]
    pub gender: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub goals: String,
    #[serde(default)]
    pub secrets: String,
    #[serde(default)]
    pub voice: String,
    #[serde(default)]
    pub arc: String,
    #[serde(default)]
    pub pronunciation: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub age_group: String,
    #[serde(default)]
    pub age: Option<Value>,
    #[serde(default)]
    pub voice_hints: Option<Value>,
    #[serde(default)]
    pub aliases: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonFact {
    pub id: usize,
    pub text: String,
    pub chapter_id: String,
    pub paragraph: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonEvent {
    pub id: usize,
    pub chapter_id: String,
    pub description: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonThread {
    pub id: usize,
    pub chapter_id: String,
    pub description: String,
    pub status: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonKnowledge {
    pub id: usize,
    pub chapter_id: String,
    pub character_name: String,
    pub fact: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Canon {
    #[serde(default)]
    characters: Vec<CanonCharacter>,
    #[serde(default)]
    facts: Vec<CanonFact>,
    #[serde(default)]
    timeline: Vec<CanonEvent>,
    #[serde(default)]
    threads: Vec<CanonThread>,
    #[serde(default)]
    knowledge: Vec<CanonKnowledge>,
    #[serde(skip)]
    path: PathBuf,
}

impl Canon {
    pub fn load(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if path.is_file() {
            let mut canon: Self = read_json(&path)?;
            canon.path = path;
            Ok(canon)
        } else {
            Ok(Self {
                path,
                ..Self::default()
            })
        }
    }

    pub fn save(&self) -> Result<()> {
        write_json(&self.path, self)
    }

    pub fn seed_characters(&mut self, characters: &[Value], source: &str) -> Result<()> {
        for character in characters.iter().filter_map(Value::as_object) {
            let name = string(character.get("name"));
            if name.trim().is_empty() {
                continue;
            }
            let stored = CanonCharacter {
                name: name.trim().into(),
                gender: string(character.get("gender")),
                role: string(character.get("role")),
                goals: string(character.get("goals")),
                secrets: string(character.get("secrets")),
                voice: string(character.get("voice")),
                arc: string(character.get("arc")),
                pronunciation: string(character.get("pronunciation")),
                source: source.into(),
                age_group: string(character.get("age_group")),
                age: character.get("age").cloned(),
                voice_hints: character.get("voice_hints").cloned(),
                aliases: character
                    .get("aliases")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect(),
            };
            if let Some(existing) = self
                .characters
                .iter_mut()
                .find(|existing| existing.name == stored.name)
            {
                *existing = stored;
            } else {
                self.characters.push(stored);
            }
        }
        self.save()
    }

    pub fn names(&self) -> Vec<String> {
        let mut names = self
            .characters
            .iter()
            .map(|character| character.name.clone())
            .collect::<Vec<_>>();
        names.sort();
        names
    }

    pub fn pronunciations(&self) -> Vec<(String, String)> {
        let mut pairs = Vec::new();
        for character in &self.characters {
            if character.pronunciation.is_empty() {
                continue;
            }
            pairs.push((character.name.clone(), character.pronunciation.clone()));
            let given = character.name.split_whitespace().next().unwrap_or("");
            let spoken_given = character
                .pronunciation
                .split_whitespace()
                .next()
                .unwrap_or("");
            if !given.is_empty() && !spoken_given.is_empty() && given != spoken_given {
                pairs.push((given.into(), spoken_given.into()));
            }
        }
        pairs.sort_by_key(|(surface, _)| std::cmp::Reverse(surface.chars().count()));
        pairs
    }

    pub fn characters(&self) -> &[CanonCharacter] {
        &self.characters
    }

    pub fn facts(&self) -> &[CanonFact] {
        &self.facts
    }

    pub fn timeline(&self) -> &[CanonEvent] {
        &self.timeline
    }

    pub fn threads(&self) -> &[CanonThread] {
        &self.threads
    }

    pub fn knowledge(&self) -> &[CanonKnowledge] {
        &self.knowledge
    }

    pub fn commit_extraction(&mut self, chapter_id: &str, payload: &Value) -> Result<()> {
        for fact in objects(payload.get("facts")) {
            let id = self.facts.len() + 1;
            self.facts.push(CanonFact {
                id,
                text: string(fact.get("text")),
                chapter_id: chapter_id.into(),
                paragraph: fact.get("paragraph").and_then(Value::as_u64).unwrap_or(0) as usize,
            });
        }
        for event in objects(payload.get("timeline")) {
            let id = self.timeline.len() + 1;
            self.timeline.push(CanonEvent {
                id,
                chapter_id: chapter_id.into(),
                description: string(event.get("description")),
            });
        }
        for thread in objects(payload.get("threads")) {
            let id = self.threads.len() + 1;
            let status = string(thread.get("status"));
            self.threads.push(CanonThread {
                id,
                chapter_id: chapter_id.into(),
                description: string(thread.get("description")),
                status: if status.is_empty() {
                    "open".into()
                } else {
                    status
                },
            });
        }
        for item in objects(payload.get("knowledge")) {
            let id = self.knowledge.len() + 1;
            self.knowledge.push(CanonKnowledge {
                id,
                chapter_id: chapter_id.into(),
                character_name: string(item.get("character")),
                fact: string(item.get("fact")),
            });
        }
        self.save()
    }
}

pub fn read_json<T: for<'de> Deserialize<'de>>(path: impl AsRef<Path>) -> Result<T> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
    serde_json::from_slice(&bytes).map_err(Into::into)
}

pub fn write_json<T: Serialize>(path: impl AsRef<Path>, payload: &T) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(payload)?;
    bytes.push(b'\n');
    write_bytes(path.as_ref(), &bytes)
}

pub fn write_text(path: impl AsRef<Path>, text: &str) -> Result<()> {
    write_bytes(path.as_ref(), text.as_bytes())
}

fn write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        BooksError::invalid_input("output path", "the path must have a parent directory")
    })?;
    fs::create_dir_all(parent)
        .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("artefact");
    let temporary = parent.join(format!(".{filename}.tmp-{}", std::process::id()));
    fs::write(&temporary, bytes)
        .map_err(|error| BooksError::io(format!("writing {}", temporary.display()), error))?;
    fs::rename(&temporary, path)
        .map_err(|error| BooksError::io(format!("replacing {}", path.display()), error))
}

fn objects(value: Option<&Value>) -> Vec<&serde_json::Map<String, Value>> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .collect()
}

fn string(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(value) => value.to_string(),
    }
}

pub fn default_continuity() -> Value {
    json!({"story_so_far": "", "chapters": []})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plotweaver::domain::Language;

    fn temp_dir(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "meais-books-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        ));
        fs::create_dir_all(&path).expect("temporary directory");
        path
    }

    #[test]
    fn checkpoint_and_gates_survive_reopening() {
        let root = temp_dir("store");
        let project =
            Project::open_or_create(&root, &BookRequest::new("Book", Language::En, "Synopsis"))
                .expect("project");
        let mut checkpoint = project.checkpoint().expect("checkpoint");
        checkpoint.mark("bible").expect("mark");
        checkpoint.mark("bible").expect("idempotent mark");
        assert!(project.checkpoint().expect("reload").done("bible"));
        assert_eq!(project.checkpoint().expect("reload").finished.len(), 1);
        project.approve_gate("outline").expect("approve");
        assert!(project.approved_gates().expect("gates").contains("outline"));
        fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn canon_upserts_characters_and_keeps_chapter_provenance() {
        let root = temp_dir("canon");
        let mut canon = Canon::load(root.join("canon.json")).expect("canon");
        canon
            .seed_characters(
                &[json!({"name": "Илья Воронов", "gender": "male", "pronunciation": "Илья\u{301} Воронов"})],
                "bible",
            )
            .expect("seed");
        canon
            .commit_extraction(
                "ch01",
                &json!({"facts": [{"text": "The seal holds.", "paragraph": 2}], "timeline": [{"description": "Morning"}]}),
            )
            .expect("extract");
        let loaded = Canon::load(root.join("canon.json")).expect("reload");
        assert_eq!(loaded.names(), vec!["Илья Воронов"]);
        assert_eq!(loaded.facts()[0].chapter_id, "ch01");
        assert_eq!(loaded.facts()[0].paragraph, 2);
        fs::remove_dir_all(root).expect("cleanup");
    }
}
