use serde::{Deserialize, Serialize};

use crate::plotweaver::length::plan_shape;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    #[default]
    Ru,
    En,
}

impl Language {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ru => "ru",
            Self::En => "en",
        }
    }
}

impl std::fmt::Display for Language {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl std::str::FromStr for Language {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_lowercase().as_str() {
            "ru" => Ok(Self::Ru),
            "en" => Ok(Self::En),
            _ => Err("language must be en or ru".into()),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BookMode {
    #[default]
    Autopilot,
    Copilot,
    Manual,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelTier {
    #[default]
    #[serde(rename = "standard")]
    Standard,
    #[serde(rename = "least-censored", alias = "low-refusal")]
    LeastCensored,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Gender {
    Male,
    Female,
    #[default]
    Unspecified,
}

impl Gender {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Male => "male",
            Self::Female => "female",
            Self::Unspecified => "unspecified",
        }
    }
}

pub fn parse_gender(value: &str) -> Gender {
    match value.trim().to_lowercase().as_str() {
        "male" => Gender::Male,
        "female" => Gender::Female,
        _ => Gender::Unspecified,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportFormat {
    #[serde(rename = "epub")]
    Epub,
    #[serde(rename = "fb2")]
    Fb2,
    #[serde(rename = "docx")]
    Docx,
    #[serde(rename = "markdown")]
    Markdown,
    #[serde(rename = "speaker-marks")]
    SpeakerMarks,
}

impl ExportFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Epub => "epub",
            Self::Fb2 => "fb2",
            Self::Docx => "docx",
            Self::Markdown => "markdown",
            Self::SpeakerMarks => "speaker-marks",
        }
    }
}

impl std::str::FromStr for ExportFormat {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "epub" => Ok(Self::Epub),
            "fb2" => Ok(Self::Fb2),
            "docx" => Ok(Self::Docx),
            "markdown" => Ok(Self::Markdown),
            "speaker-marks" => Ok(Self::SpeakerMarks),
            _ => Err(format!("unknown export format: {value}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Bible,
    Outline,
    Beats,
    Draft,
    Extract,
    Rewrite,
    Fill,
    Proofread,
    Style,
    Judge,
    Sound,
    Probe,
    Brief,
}

impl Task {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bible => "bible",
            Self::Outline => "outline",
            Self::Beats => "beats",
            Self::Draft => "draft",
            Self::Extract => "extract",
            Self::Rewrite => "rewrite",
            Self::Fill => "fill",
            Self::Proofread => "proofread",
            Self::Style => "style",
            Self::Judge => "judge",
            Self::Sound => "sound",
            Self::Probe => "probe",
            Self::Brief => "brief",
        }
    }
}

impl std::str::FromStr for Task {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "bible" => Ok(Self::Bible),
            "outline" => Ok(Self::Outline),
            "beats" => Ok(Self::Beats),
            "draft" => Ok(Self::Draft),
            "extract" => Ok(Self::Extract),
            "rewrite" => Ok(Self::Rewrite),
            "fill" => Ok(Self::Fill),
            "proofread" => Ok(Self::Proofread),
            "style" => Ok(Self::Style),
            "judge" => Ok(Self::Judge),
            "sound" => Ok(Self::Sound),
            "probe" => Ok(Self::Probe),
            "brief" => Ok(Self::Brief),
            _ => Err(format!("unknown task: {value}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookRequest {
    pub title: String,
    #[serde(default)]
    pub language: Language,
    #[serde(default)]
    pub synopsis: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default = "default_target_words")]
    pub target_words: usize,
    #[serde(default)]
    pub chapter_count: Option<usize>,
    #[serde(default = "default_scenes_per_chapter")]
    pub scenes_per_chapter: usize,
    #[serde(default = "default_pov")]
    pub pov: String,
    #[serde(default = "default_tense")]
    pub tense: String,
    #[serde(default)]
    pub dark_themes: bool,
    #[serde(default)]
    pub tier: ModelTier,
    #[serde(default)]
    pub mode: BookMode,
    #[serde(default)]
    pub reference_paths: Vec<String>,
    #[serde(default)]
    pub main_model_id: String,
    #[serde(default, alias = "low_refusal_model_id")]
    pub least_censored_model_id: String,
    #[serde(default)]
    pub main_gguf: String,
    #[serde(default, alias = "low_refusal_gguf")]
    pub least_censored_gguf: String,
    #[serde(default)]
    pub scene_words: Option<usize>,
    #[serde(default)]
    pub author: String,
    #[serde(default = "default_export_formats")]
    pub export_formats: Vec<ExportFormat>,
    #[serde(default)]
    pub created: String,
    #[serde(default)]
    pub sound_markup: bool,
    #[serde(default)]
    pub brief: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub prompt_override: String,
    #[serde(default)]
    pub generation_context: String,
}

impl BookRequest {
    pub fn new(title: impl Into<String>, language: Language, synopsis: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            language,
            synopsis: synopsis.into(),
            ..Self::default()
        }
    }

    pub fn shape(&self) -> (usize, usize, usize) {
        plan_shape(
            self.target_words,
            self.language.as_str(),
            self.chapter_count,
            Some(self.scenes_per_chapter),
            self.scene_words,
        )
    }

    pub fn normalized_formats(&self) -> Vec<ExportFormat> {
        normalize_formats(self.export_formats.iter().copied())
    }
}

impl Default for BookRequest {
    fn default() -> Self {
        Self {
            title: "Untitled".into(),
            language: Language::Ru,
            synopsis: String::new(),
            genre: String::new(),
            target_words: default_target_words(),
            chapter_count: None,
            scenes_per_chapter: default_scenes_per_chapter(),
            pov: default_pov(),
            tense: default_tense(),
            dark_themes: false,
            tier: ModelTier::Standard,
            mode: BookMode::Autopilot,
            reference_paths: Vec::new(),
            main_model_id: String::new(),
            least_censored_model_id: String::new(),
            main_gguf: String::new(),
            least_censored_gguf: String::new(),
            scene_words: None,
            author: String::new(),
            export_formats: default_export_formats(),
            created: String::new(),
            sound_markup: false,
            brief: None,
            prompt_override: String::new(),
            generation_context: String::new(),
        }
    }
}

pub fn normalize_formats(formats: impl IntoIterator<Item = ExportFormat>) -> Vec<ExportFormat> {
    let mut chosen = vec![ExportFormat::Epub];
    for format in formats {
        if !chosen.contains(&format) {
            chosen.push(format);
        }
    }
    chosen
}

fn default_target_words() -> usize {
    80_000
}

fn default_scenes_per_chapter() -> usize {
    2
}

fn default_pov() -> String {
    "third-person limited".into()
}

fn default_tense() -> String {
    "past".into()
}

fn default_export_formats() -> Vec<ExportFormat> {
    vec![ExportFormat::Epub]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epub_is_always_first_and_duplicates_are_removed() {
        assert_eq!(normalize_formats([]), vec![ExportFormat::Epub]);
        assert_eq!(
            normalize_formats([ExportFormat::Docx, ExportFormat::Epub, ExportFormat::Fb2]),
            vec![ExportFormat::Epub, ExportFormat::Docx, ExportFormat::Fb2]
        );
    }
}
