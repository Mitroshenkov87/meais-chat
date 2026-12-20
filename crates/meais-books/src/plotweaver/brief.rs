use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

use crate::plotweaver::domain::{BookRequest, Language};
use crate::plotweaver::length::{chapter_count_for, plan_shape};

pub const BRIEF_VERSION: u32 = 1;
pub const DEFAULT_WORDS_PER_PAGE: usize = 250;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldError {
    pub field: String,
    pub code: String,
}

impl FieldError {
    pub fn new(field: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            code: code.into(),
        }
    }

    pub fn message(&self) -> String {
        match self.code.as_str() {
            "required" => format!("{} is required.", self.field),
            "language" => "language must be en or ru.".into(),
            "gender" => format!("{} must be male, female, or unspecified.", self.field),
            "positive" => format!("{} must be a positive number.", self.field),
            "bool" => "dark themes must be yes or no.".into(),
            "version" => "brief version must be 1.".into(),
            "target" => "target words must equal pages times words per page.".into(),
            "json" => "the brief is not valid JSON.".into(),
            "characters" => "each character needs a name, role, description, and gender.".into(),
            "list" => format!("{} must be a list.", self.field),
            "type" => format!("{} has the wrong type.", self.field),
            other => format!("{}: {other}", self.field),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct BriefError {
    pub errors: Vec<FieldError>,
    message: String,
}

impl BriefError {
    pub fn new(errors: Vec<FieldError>) -> Self {
        let message = errors
            .iter()
            .map(FieldError::message)
            .collect::<Vec<_>>()
            .join("\n");
        Self { errors, message }
    }

    fn one(field: &str, code: &str) -> Self {
        Self::new(vec![FieldError::new(field, code)])
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BriefCharacter {
    pub name: String,
    pub role: String,
    pub description: String,
    pub gender: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookBrief {
    #[serde(default = "brief_version")]
    pub version: u32,
    pub title: String,
    pub language: String,
    pub pages: usize,
    pub words_per_page: usize,
    pub genre: String,
    pub subgenre: String,
    pub tone: String,
    pub pov: String,
    pub tense: String,
    pub audience: String,
    pub setting: String,
    pub characters: Vec<BriefCharacter>,
    pub plot_points: Vec<String>,
    pub ending_type: String,
    pub style_references: Vec<String>,
    pub dark_themes: bool,
    pub synopsis: String,
    pub guessed: Vec<String>,
    pub chapter_count: Option<usize>,
    pub scenes_per_chapter: Option<usize>,
}

impl BookBrief {
    pub fn target_words(&self) -> usize {
        self.pages * self.words_per_page
    }

    pub fn derived_chapters(&self) -> usize {
        self.chapter_count
            .filter(|count| *count > 0)
            .unwrap_or_else(|| chapter_count_for(self.target_words()))
    }

    pub fn derived_scenes(&self) -> usize {
        plan_shape(
            self.target_words(),
            if self.language.is_empty() {
                "en"
            } else {
                &self.language
            },
            self.chapter_count,
            self.scenes_per_chapter,
            None,
        )
        .1
    }

    pub fn to_value(&self) -> Value {
        json!({
            "version": self.version,
            "title": self.title,
            "language": self.language,
            "pages": self.pages,
            "words_per_page": self.words_per_page,
            "target_words": self.target_words(),
            "chapter_count": self.chapter_count,
            "scenes_per_chapter": self.scenes_per_chapter,
            "genre": self.genre,
            "subgenre": self.subgenre,
            "tone": self.tone,
            "pov": self.pov,
            "tense": self.tense,
            "audience": self.audience,
            "setting": self.setting,
            "characters": self.characters,
            "plot_points": self.plot_points,
            "ending_type": self.ending_type,
            "style_references": self.style_references,
            "dark_themes": self.dark_themes,
            "synopsis": self.synopsis,
            "guessed": self.guessed,
        })
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.to_value()).expect("a brief is serializable")
    }
}

pub fn parse_brief(text: &str) -> std::result::Result<BookBrief, BriefError> {
    let stripped = text.trim();
    if stripped.is_empty() {
        return Err(BriefError::one("brief", "required"));
    }
    if stripped.starts_with('{') {
        let value: Value =
            serde_json::from_str(stripped).map_err(|_| BriefError::one("brief", "json"))?;
        let Value::Object(payload) = value else {
            return Err(BriefError::one("brief", "json"));
        };
        brief_from_map(&payload, true)
    } else {
        parse_markdown(stripped)
    }
}

pub fn brief_from_value(
    payload: &Value,
    strict: bool,
) -> std::result::Result<BookBrief, BriefError> {
    let Value::Object(payload) = payload else {
        return Err(BriefError::one("brief", "json"));
    };
    brief_from_map(payload, strict)
}

pub fn brief_from_map(
    payload: &Map<String, Value>,
    strict: bool,
) -> std::result::Result<BookBrief, BriefError> {
    let mut errors = Vec::new();
    if payload
        .get("version")
        .and_then(Value::as_u64)
        .unwrap_or(BRIEF_VERSION as u64)
        != BRIEF_VERSION as u64
    {
        errors.push(FieldError::new("version", "version"));
    }
    let title = text(payload.get("title"));
    let language = text(payload.get("language")).to_lowercase();
    let pages = positive(payload.get("pages"), "pages", &mut errors);
    let words_per_page = positive(payload.get("words_per_page"), "words_per_page", &mut errors);
    if payload
        .get("target_words")
        .is_some_and(|value| !value.is_null() && value.as_str() != Some(""))
    {
        let stated = positive(payload.get("target_words"), "target_words", &mut errors);
        if pages > 0 && words_per_page > 0 && stated > 0 && stated != pages * words_per_page {
            errors.push(FieldError::new("target_words", "target"));
        }
    }
    let dark_themes = boolean(payload.get("dark_themes"), &mut errors);
    let characters = characters(payload.get("characters"), &mut errors);
    let plot_points = string_list(payload.get("plot_points"), "plot_points", &mut errors);
    let style_references = string_list(
        payload.get("style_references"),
        "style_references",
        &mut errors,
    );
    let guessed = string_list(payload.get("guessed"), "guessed", &mut errors);
    let chapter_count =
        optional_positive(payload.get("chapter_count"), "chapter_count", &mut errors);
    let scenes_per_chapter = optional_positive(
        payload.get("scenes_per_chapter"),
        "scenes_per_chapter",
        &mut errors,
    );
    if language.is_empty() {
        if strict {
            errors.push(FieldError::new("language", "required"));
        }
    } else if !matches!(language.as_str(), "en" | "ru") {
        errors.push(FieldError::new("language", "language"));
    }
    if strict {
        for (name, value) in [
            ("title", title.clone()),
            ("genre", text(payload.get("genre"))),
            ("pov", text(payload.get("pov"))),
            ("tense", text(payload.get("tense"))),
            ("synopsis", text(payload.get("synopsis"))),
        ] {
            if value.is_empty() {
                errors.push(FieldError::new(name, "required"));
            }
        }
        if characters.is_empty() {
            errors.push(FieldError::new("characters", "required"));
        }
    }
    if !errors.is_empty() {
        return Err(BriefError::new(errors));
    }
    Ok(BookBrief {
        version: BRIEF_VERSION,
        title,
        language,
        pages: pages.max(1),
        words_per_page: if words_per_page == 0 {
            DEFAULT_WORDS_PER_PAGE
        } else {
            words_per_page
        },
        genre: text(payload.get("genre")),
        subgenre: text(payload.get("subgenre")),
        tone: text(payload.get("tone")),
        pov: text(payload.get("pov")),
        tense: text(payload.get("tense")),
        audience: text(payload.get("audience")),
        setting: text(payload.get("setting")),
        characters,
        plot_points,
        ending_type: text(payload.get("ending_type")),
        style_references,
        dark_themes,
        synopsis: text(payload.get("synopsis")),
        guessed,
        chapter_count,
        scenes_per_chapter,
    })
}

pub fn brief_from_payload(
    payload: &Map<String, Value>,
    idea: &str,
    language: Language,
) -> std::result::Result<BookBrief, BriefError> {
    let mut data = payload.clone();
    data.insert("version".into(), json!(BRIEF_VERSION));
    data.insert("language".into(), json!(language.as_str()));
    let mut guessed = string_list(payload.get("guessed"), "guessed", &mut Vec::new());
    let title = idea
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(|line| line.chars().take(80).collect::<String>())
        .filter(|line| !line.is_empty())
        .unwrap_or_else(|| "Untitled".into());
    let synopsis = if idea.trim().is_empty() {
        "A story."
    } else {
        idea.trim()
    };
    let defaults = json!({
        "title": title,
        "pages": 80,
        "words_per_page": DEFAULT_WORDS_PER_PAGE,
        "genre": "fiction",
        "subgenre": "",
        "tone": "plain",
        "pov": "third-person limited",
        "tense": "past",
        "audience": "adult",
        "setting": "",
        "ending_type": "closed",
        "synopsis": synopsis,
        "dark_themes": false,
        "plot_points": [],
        "style_references": [],
        "characters": [{"name": "Protagonist", "role": "protagonist", "description": "The person the notes follow.", "gender": "unspecified"}]
    });
    let Value::Object(defaults) = defaults else {
        unreachable!("the defaults are an object")
    };
    for (key, value) in defaults {
        let empty = data.get(&key).is_none_or(|value| {
            value.is_null()
                || value.as_str() == Some("")
                || value.as_array().is_some_and(Vec::is_empty)
                || value.as_object().is_some_and(Map::is_empty)
        });
        if empty {
            data.insert(key.clone(), value);
            if !guessed.contains(&key) {
                guessed.push(key);
            }
        }
    }
    data.insert("guessed".into(), json!(guessed));
    data.remove("target_words");
    brief_from_map(&data, false)
}

pub fn compile_brief(brief: &BookBrief) -> String {
    let people = brief
        .characters
        .iter()
        .map(|item| {
            format!(
                "{} ({}), {}: {}",
                item.name, item.gender, item.role, item.description
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let chapters = brief.derived_chapters();
    let scenes = brief.derived_scenes();
    let chapter_note = if brief.chapter_count.is_some() {
        "set by the brief"
    } else {
        "derived from the length"
    };
    let scene_note = match brief.scenes_per_chapter {
        None => "derived from the length",
        Some(value) if scenes != value => "raised so each scene fits the draft",
        Some(_) => "set by the brief",
    };
    format!(
        "BOOK BRIEF (binding):\ntitle: {}\nlanguage: {}\npages: {}\nwords_per_page: {}\ntarget_words: {}\nchapter_count: {} ({})\nscenes_per_chapter: {} ({})\ngenre: {}\nsubgenre: {}\ntone: {}\npov: {}\ntense: {}\naudience: {}\nsetting: {}\nending_type: {}\ndark_themes: {}\ncharacters: {}\nplot_points: {}\nstyle_references: {}\nUse these fields as given. Do not infer a different point of view, tense, genre, cast, ending, or audience from the synopsis.",
        brief.title,
        brief.language,
        brief.pages,
        brief.words_per_page,
        brief.target_words(),
        chapters,
        chapter_note,
        scenes,
        scene_note,
        brief.genre,
        brief.subgenre,
        brief.tone,
        brief.pov,
        brief.tense,
        brief.audience,
        brief.setting,
        brief.ending_type,
        brief.dark_themes,
        people,
        brief.plot_points.join("; "),
        brief.style_references.join("; "),
    )
}

pub fn attach_context(request: &mut BookRequest) {
    if !request.prompt_override.trim().is_empty() {
        request.generation_context = request.prompt_override.trim().into();
        return;
    }
    request.generation_context = request
        .brief
        .as_ref()
        .filter(|brief| !brief.is_empty())
        .and_then(|brief| brief_from_map(brief, false).ok())
        .map(|brief| compile_brief(&brief))
        .unwrap_or_default();
}

pub fn apply_brief(request: &mut BookRequest, brief: &BookBrief) {
    if !brief.title.is_empty() {
        request.title = brief.title.clone();
    }
    if let Ok(language) = brief.language.parse() {
        request.language = language;
    }
    request.synopsis = brief.synopsis.clone();
    request.genre = brief.genre.clone();
    request.target_words = brief.target_words();
    request.chapter_count = brief.chapter_count;
    request.scenes_per_chapter = brief.derived_scenes();
    if !brief.pov.is_empty() {
        request.pov = brief.pov.clone();
    }
    if !brief.tense.is_empty() {
        request.tense = brief.tense.clone();
    }
    request.dark_themes = brief.dark_themes;
    request.brief = brief.to_value().as_object().cloned();
    attach_context(request);
}

pub fn markdown_template() -> String {
    let brief = BookBrief {
        version: BRIEF_VERSION,
        title: String::new(),
        language: "en".into(),
        pages: 80,
        words_per_page: DEFAULT_WORDS_PER_PAGE,
        genre: String::new(),
        subgenre: String::new(),
        tone: String::new(),
        pov: "third-person limited".into(),
        tense: "past".into(),
        audience: "adult".into(),
        setting: String::new(),
        characters: vec![BriefCharacter {
            gender: "unspecified".into(),
            ..BriefCharacter::default()
        }],
        plot_points: Vec::new(),
        ending_type: String::new(),
        style_references: Vec::new(),
        dark_themes: false,
        synopsis: String::new(),
        guessed: Vec::new(),
        chapter_count: None,
        scenes_per_chapter: None,
    };
    render_markdown(&brief)
}

pub fn render_markdown(brief: &BookBrief) -> String {
    let people = if brief.characters.is_empty() {
        "- name:\n  role:\n  description:\n  gender: unspecified".into()
    } else {
        brief
            .characters
            .iter()
            .map(|item| {
                format!(
                    "- name: {}\n  role: {}\n  description: {}\n  gender: {}",
                    item.name, item.role, item.description, item.gender
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let bullets = |items: &[String]| {
        if items.is_empty() {
            "- ".into()
        } else {
            items
                .iter()
                .map(|item| format!("- {item}"))
                .collect::<Vec<_>>()
                .join("\n")
        }
    };
    let sections = [
        ("Title", brief.title.clone()),
        ("Language", brief.language.clone()),
        (
            "Length",
            format!(
                "pages: {}\nwords_per_page: {}\nchapters: {}\nscenes_per_chapter: {}",
                brief.pages,
                brief.words_per_page,
                brief
                    .chapter_count
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                brief
                    .scenes_per_chapter
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
            ),
        ),
        ("Genre", brief.genre.clone()),
        ("Subgenre", brief.subgenre.clone()),
        ("Tone", brief.tone.clone()),
        ("Point of view", brief.pov.clone()),
        ("Tense", brief.tense.clone()),
        ("Audience", brief.audience.clone()),
        ("Setting", brief.setting.clone()),
        ("Characters", people),
        ("Plot points", bullets(&brief.plot_points)),
        ("Ending", brief.ending_type.clone()),
        ("Style references", bullets(&brief.style_references)),
        (
            "Dark themes",
            if brief.dark_themes { "yes" } else { "no" }.into(),
        ),
        ("Synopsis", brief.synopsis.clone()),
        ("Guessed", bullets(&brief.guessed)),
    ];
    let mut parts = vec![
        "# Book brief".into(),
        String::new(),
        "version: 1".into(),
        String::new(),
    ];
    for (heading, body) in sections {
        parts.extend([format!("## {heading}"), String::new(), body, String::new()]);
    }
    parts.join("\n").trim_end().to_owned() + "\n"
}

pub fn chat_prompt(language: &str) -> String {
    format!(
        "You fill a book brief for a novel. The reader will paste a rough idea after these instructions. Return only the Markdown brief, with the headings exactly as in the template. Write the prose values in the book language ({language}). Keep every heading in English. Leave chapters and scenes_per_chapter empty when you want them derived from the length. Under ## Guessed, list every field you chose because the idea did not say it. Do not add a preamble or a code fence.\n\n{}",
        markdown_template()
    )
}

fn parse_markdown(text: &str) -> std::result::Result<BookBrief, BriefError> {
    for line in text.lines() {
        if line.to_lowercase().starts_with("version:") {
            let raw = line
                .split_once(':')
                .map(|(_, value)| value.trim())
                .unwrap_or("");
            if !raw.is_empty() && raw != "1" {
                return Err(BriefError::one("version", "version"));
            }
        }
    }
    let sections = markdown_sections(text);
    let length = pairs(sections.get("length").map_or("", String::as_str));
    let mut payload = Map::new();
    for key in [
        "title",
        "language",
        "genre",
        "subgenre",
        "tone",
        "pov",
        "tense",
        "audience",
        "setting",
        "ending_type",
        "dark_themes",
        "synopsis",
    ] {
        payload.insert(
            key.into(),
            json!(sections.get(key).map_or("", String::as_str).trim()),
        );
    }
    for key in ["pages", "words_per_page"] {
        payload.insert(
            key.into(),
            json!(length.get(key).map_or("", String::as_str)),
        );
    }
    for key in ["chapters", "scenes_per_chapter"] {
        let field = if key == "chapters" {
            "chapter_count"
        } else {
            key
        };
        let value = length.get(key).map_or("", String::as_str);
        payload.insert(
            field.into(),
            if value.is_empty() {
                Value::Null
            } else {
                json!(value)
            },
        );
    }
    payload.insert(
        "characters".into(),
        json!(character_blocks(
            sections.get("characters").map_or("", String::as_str)
        )),
    );
    for (section, field) in [
        ("plot_points", "plot_points"),
        ("style_references", "style_references"),
        ("guessed", "guessed"),
    ] {
        payload.insert(
            field.into(),
            json!(bullets(sections.get(section).map_or("", String::as_str))),
        );
    }
    brief_from_map(&payload, true)
}

fn markdown_sections(text: &str) -> BTreeMap<String, String> {
    let mut current = String::new();
    let mut buckets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in text.lines() {
        if let Some(heading) = line.strip_prefix("## ") {
            current = match heading.trim().to_lowercase().as_str() {
                "point of view" => "pov".into(),
                "ending" => "ending_type".into(),
                other => other.replace(' ', "_"),
            };
            buckets.entry(current.clone()).or_default();
            continue;
        }
        if !current.is_empty() {
            buckets
                .entry(current.clone())
                .or_default()
                .push(line.into());
        }
    }
    buckets
        .into_iter()
        .filter(|(key, _)| !key.is_empty())
        .map(|(key, lines)| (key, lines.join("\n").trim().to_owned()))
        .collect()
}

fn pairs(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|line| line.split_once(':'))
        .map(|(key, value)| (key.trim().into(), value.trim().into()))
        .collect()
}

fn bullets(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.trim().strip_prefix("- "))
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_owned)
        .collect()
}

fn character_blocks(text: &str) -> Vec<Value> {
    let mut people = Vec::new();
    let mut current: Option<Map<String, Value>> = None;
    for line in text.lines() {
        let stripped = line.trim();
        if let Some(name) = stripped.strip_prefix("- name:") {
            if let Some(person) = current.take() {
                if person
                    .get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|name| !name.is_empty())
                {
                    people.push(Value::Object(person));
                }
            }
            current = Some(Map::from_iter([
                ("name".into(), json!(name.trim())),
                ("role".into(), json!("")),
                ("description".into(), json!("")),
                ("gender".into(), json!("unspecified")),
            ]));
            continue;
        }
        let Some(person) = current.as_mut() else {
            continue;
        };
        if let Some((key, value)) = stripped.split_once(':') {
            if matches!(key.trim(), "role" | "description" | "gender") {
                person.insert(key.trim().into(), json!(value.trim()));
            }
        }
    }
    if let Some(person) = current {
        if person
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| !name.is_empty())
        {
            people.push(Value::Object(person));
        }
    }
    people
}

fn text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(value)) => value.trim().into(),
        Some(value) => value.to_string(),
    }
}

fn positive(value: Option<&Value>, name: &str, errors: &mut Vec<FieldError>) -> usize {
    let Some(value) = value.filter(|value| !value.is_null() && value.as_str() != Some("")) else {
        errors.push(FieldError::new(name, "required"));
        return 0;
    };
    let parsed = match value {
        Value::Number(number) => number
            .as_u64()
            .and_then(|value| usize::try_from(value).ok()),
        Value::String(value) => value.trim().parse::<usize>().ok(),
        _ => None,
    };
    match parsed.filter(|number| *number > 0) {
        Some(number) => number,
        None => {
            errors.push(FieldError::new(name, "positive"));
            0
        }
    }
}

fn optional_positive(
    value: Option<&Value>,
    name: &str,
    errors: &mut Vec<FieldError>,
) -> Option<usize> {
    if value.is_none_or(|value| value.is_null() || value.as_str() == Some("")) {
        return None;
    }
    let parsed = positive(value, name, errors);
    (parsed > 0).then_some(parsed)
}

fn boolean(value: Option<&Value>, errors: &mut Vec<FieldError>) -> bool {
    match value {
        Some(Value::Bool(value)) => *value,
        Some(Value::String(value)) => match value.trim().to_lowercase().as_str() {
            "yes" | "true" | "1" => true,
            "no" | "false" | "0" | "" => false,
            _ => {
                errors.push(FieldError::new("dark_themes", "bool"));
                false
            }
        },
        None | Some(Value::Null) => false,
        _ => {
            errors.push(FieldError::new("dark_themes", "bool"));
            false
        }
    }
}

fn characters(value: Option<&Value>, errors: &mut Vec<FieldError>) -> Vec<BriefCharacter> {
    let Some(value) = value.filter(|value| !value.is_null() && value.as_str() != Some("")) else {
        return Vec::new();
    };
    let Some(items) = value.as_array() else {
        errors.push(FieldError::new("characters", "list"));
        return Vec::new();
    };
    let mut people = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let Some(item) = item.as_object() else {
            errors.push(FieldError::new(
                format!("characters[{index}]"),
                "characters",
            ));
            continue;
        };
        let name = text(item.get("name"));
        let gender = {
            let value = text(item.get("gender")).to_lowercase();
            if value.is_empty() {
                "unspecified".into()
            } else {
                value
            }
        };
        if name.is_empty() {
            errors.push(FieldError::new(
                format!("characters[{index}].name"),
                "required",
            ));
            continue;
        }
        if !matches!(gender.as_str(), "male" | "female" | "unspecified") {
            errors.push(FieldError::new(
                format!("characters[{index}].gender"),
                "gender",
            ));
            continue;
        }
        people.push(BriefCharacter {
            name,
            role: text(item.get("role")),
            description: text(item.get("description")),
            gender,
        });
    }
    people
}

fn string_list(value: Option<&Value>, name: &str, errors: &mut Vec<FieldError>) -> Vec<String> {
    let Some(value) = value.filter(|value| !value.is_null() && value.as_str() != Some("")) else {
        return Vec::new();
    };
    let Some(items) = value.as_array() else {
        errors.push(FieldError::new(name, "list"));
        return Vec::new();
    };
    items
        .iter()
        .map(|item| text(Some(item)))
        .filter(|item| !item.is_empty())
        .collect()
}

fn brief_version() -> u32 {
    BRIEF_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"# Book brief

version: 1

## Title

Station

## Language

en

## Length

pages: 4
words_per_page: 200
chapters: 1
scenes_per_chapter: 2

## Genre

science fiction

## Subgenre

expedition

## Tone

dry

## Point of view

third-person limited

## Tense

past

## Audience

adult

## Setting

a research station

## Characters

- name: Ilya
  role: commander
  description: Short orders.
  gender: male

## Plot points

- The seal fails.

## Ending

bittersweet

## Style references

- a field log

## Dark themes

no

## Synopsis

The seal fails. The crew stays.

## Guessed

- tone
"#;

    #[test]
    fn markdown_and_json_round_trip() {
        let brief = parse_brief(SAMPLE).expect("valid brief");
        assert_eq!(brief.target_words(), 800);
        assert_eq!(brief.chapter_count, Some(1));
        assert_eq!(brief.characters[0].gender, "male");
        let again = parse_brief(&render_markdown(&brief)).expect("round trip");
        assert_eq!(again.to_value(), brief.to_value());
        assert_eq!(parse_brief(&brief.to_json()).expect("JSON"), brief);
    }

    #[test]
    fn validation_names_fields() {
        let error = parse_brief(r#"{"version":1,"language":"en"}"#).expect_err("missing fields");
        assert!(error
            .errors
            .iter()
            .any(|error| error.field == "title" && error.code == "required"));
        let mut value = parse_brief(SAMPLE).expect("sample").to_value();
        value["target_words"] = json!(10);
        let error = parse_brief(&value.to_string()).expect_err("target mismatch");
        assert_eq!(error.errors[0].code, "target");
    }

    #[test]
    fn context_is_binding_and_preview_wins() {
        let brief = parse_brief(SAMPLE).expect("sample");
        let mut request = BookRequest::new("Station", Language::En, &brief.synopsis);
        request.brief = brief.to_value().as_object().cloned();
        attach_context(&mut request);
        assert!(request.generation_context.contains("BOOK BRIEF (binding)"));
        request.prompt_override = "Use the edited preview.".into();
        attach_context(&mut request);
        assert_eq!(request.generation_context, "Use the edited preview.");
    }
}
