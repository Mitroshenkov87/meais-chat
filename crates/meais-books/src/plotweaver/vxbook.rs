use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::LazyLock;

use chrono::{DateTime, Datelike, Timelike, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::plotweaver::textutil::restore_yo;
use crate::{BooksError, Result};

pub const MIME: &str = concat!("application/vnd.", "vox", "print.book+zip");
pub const FORMAT_VERSION: &str = "1.0";
pub const APP_NAME: &str = "MEAIS";
const MAX_ENTRIES: usize = 1000;
const MAX_TOTAL: usize = 512 * 1024 * 1024;
const MAX_BOOK: u64 = 64 * 1024 * 1024;
const MAX_JSON: u64 = 4 * 1024 * 1024;
const MAX_COVER: u64 = 20 * 1024 * 1024;
const MAX_NOTE: u64 = 8 * 1024 * 1024;
const MAX_PARAGRAPH: usize = 20_000;

static NEWLINE_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^\S\n]*\n[^\S\n]*").expect("newline expression"));
static ENTITY_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"&(?:#x[0-9A-Fa-f]+|#\d+|[A-Za-z][A-Za-z0-9]+);").expect("entity expression")
});
static ORDERED_LIST_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d{1,9})([.)]) ").expect("ordered-list expression"));
static UNORDERED_LIST_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[-+*] ").expect("list expression"));
static LANGUAGE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$").expect("language expression")
});
static DIRECTIVE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^<!-- vx:([a-z][a-z0-9_]*)((?: [a-z][a-z0-9_]*="[^"<>]*")*) -->$"#)
        .expect("directive expression")
});
static ATTRIBUTE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#" ([a-z][a-z0-9_]*)="([^"<>]*)""#).expect("attribute expression")
});
static LIST_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[-+*] |^\d{1,9}[.)] ").expect("list expression"));
static OPEN_SPAN_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"<span data-vx-speaker="([^"]*)"(?: data-vx-src="([^"]*)")?(?: data-vx-conf="([^"]*)")?>"#)
        .expect("span expression")
});
static STRIP_SPAN_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"</?span(?: data-vx-[a-z]+="[^"]*")*>"#).expect("span strip expression")
});
static DOMINANT_SPAN_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"<span data-vx-speaker="([^"]+)"[^>]*>(.*?)</span>"#).expect("span expression")
});
static CONFIDENCE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:0(?:\.\d{1,2})?|1(?:\.0{1,2})?)$").expect("confidence expression")
});

type ArchiveRead = (BTreeMap<String, Vec<u8>>, Vec<VxbookIssue>, usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VxbookIssue {
    pub severity: Severity,
    pub message: String,
}

impl VxbookIssue {
    fn error(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            message: message.into(),
        }
    }

    fn warning(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlockKind {
    Paragraph,
    Quote,
    Scene,
    Subhead,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VxPart {
    pub text: String,
    pub speaker_id: Option<String>,
    pub src: Option<String>,
}

impl VxPart {
    pub fn new(text: impl Into<String>, speaker_id: Option<String>, src: Option<String>) -> Self {
        Self {
            text: text.into(),
            speaker_id,
            src,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VxBlock {
    pub kind: BlockKind,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub speaker_id: Option<String>,
    #[serde(default)]
    pub src: Option<String>,
    #[serde(default)]
    pub conf: Option<String>,
    #[serde(default)]
    pub parts: Vec<VxPart>,
}

impl VxBlock {
    pub fn new(kind: BlockKind, text: impl Into<String>) -> Self {
        Self {
            kind,
            text: text.into(),
            speaker_id: None,
            src: None,
            conf: None,
            parts: Vec::new(),
        }
    }

    pub fn paragraph(text: impl Into<String>) -> Self {
        Self::new(BlockKind::Paragraph, text)
    }

    pub fn scene() -> Self {
        Self::new(BlockKind::Scene, "")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VxChapter {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub blocks: Vec<VxBlock>,
}

impl VxChapter {
    pub fn new(id: impl Into<String>, title: impl Into<String>, blocks: Vec<VxBlock>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            blocks,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VxSpeaker {
    pub id: String,
    pub role: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "unspecified")]
    pub gender: String,
    #[serde(default = "unspecified")]
    pub age_group: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub voice_hints: Option<BTreeMap<String, String>>,
}

impl VxSpeaker {
    pub fn new(id: impl Into<String>, role: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            role: role.into(),
            name: String::new(),
            gender: "unspecified".into(),
            age_group: "unspecified".into(),
            aliases: Vec::new(),
            voice_hints: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vxbook {
    pub title: String,
    pub author: String,
    pub language: String,
    pub chapters: Vec<VxChapter>,
    pub speakers: Vec<VxSpeaker>,
    pub created: String,
    pub synopsis: String,
    pub cover: Option<Vec<u8>>,
}

impl Vxbook {
    pub fn new(title: impl Into<String>, language: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            author: String::new(),
            language: language.into(),
            chapters: Vec::new(),
            speakers: Vec::new(),
            created: String::new(),
            synopsis: String::new(),
            cover: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VxParagraph {
    pub index: usize,
    pub chapter: String,
    pub raw_line: String,
    pub plain: String,
    pub scene_start: bool,
    pub mirrors: Vec<String>,
    pub speaker_id: Option<String>,
    pub spans: Vec<(String, usize)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ParsedBook {
    pub paragraphs: Vec<VxParagraph>,
    pub plain_blocks: Vec<String>,
    pub chapters: Vec<ParsedChapter>,
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedChapter {
    pub id: String,
    pub title: String,
    pub offset: usize,
}

pub fn even_utc_now() -> String {
    let now = Utc::now().timestamp();
    let even = now - now.rem_euclid(2);
    DateTime::<Utc>::from_timestamp(even, 0)
        .expect("the current Unix timestamp is valid")
        .format("%Y-%m-%dT%H:%M:%SZ")
        .to_string()
}

pub fn display_name(name: &str) -> String {
    name.chars()
        .filter(|character| *character != '\u{301}' && !is_control_or_format(*character))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn name_key(value: &str) -> String {
    display_name(value).to_lowercase()
}

pub fn speaker_slug(name: &str) -> String {
    let mut slug = String::new();
    for character in display_name(name).to_lowercase().chars() {
        let mapped = match character {
            'а' => "a",
            'б' => "b",
            'в' => "v",
            'г' => "g",
            'д' => "d",
            'е' => "e",
            'ё' => "yo",
            'ж' => "zh",
            'з' => "z",
            'и' => "i",
            'й' => "y",
            'к' => "k",
            'л' => "l",
            'м' => "m",
            'н' => "n",
            'о' => "o",
            'п' => "p",
            'р' => "r",
            'с' => "s",
            'т' => "t",
            'у' => "u",
            'ф' => "f",
            'х' => "kh",
            'ц' => "ts",
            'ч' => "ch",
            'ш' => "sh",
            'щ' => "shch",
            'ъ' | 'ь' => "",
            'ы' => "y",
            'э' => "e",
            'ю' => "yu",
            'я' => "ya",
            character if character.is_ascii_alphanumeric() => {
                slug.push(character);
                continue;
            }
            character if character.is_whitespace() || matches!(character, '-' | '_') => "-",
            _ => "",
        };
        slug.push_str(mapped);
    }
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    slug = slug.trim_matches(['-', '_']).chars().take(64).collect();
    if valid_id(&slug) {
        slug
    } else {
        String::new()
    }
}

pub fn narrator_speaker() -> VxSpeaker {
    VxSpeaker::new("narrator", "narrator")
}

pub fn coerce_age_group(value: Option<&Value>, age: Option<&Value>) -> String {
    if let Some(value) = value
        .and_then(Value::as_str)
        .filter(|value| valid_age(value))
    {
        return value.into();
    }
    let years = match age {
        Some(Value::Number(number)) => number.as_i64(),
        Some(Value::String(value)) => value.trim().parse().ok(),
        _ => None,
    };
    match years {
        Some(value) if value < 13 => "child",
        Some(value) if value < 18 => "teen",
        Some(value) if value < 26 => "young_adult",
        Some(value) if value < 65 => "adult",
        Some(_) => "elderly",
        None => "unspecified",
    }
    .into()
}

pub fn coerce_hints(value: Option<&Value>, voice: &str) -> Option<BTreeMap<String, String>> {
    let mut hints = BTreeMap::new();
    if let Some(value) = value.and_then(Value::as_object) {
        for (key, allowed) in [
            ("pitch", &["low", "medium", "high"][..]),
            ("pace", &["slow", "normal", "fast"][..]),
        ] {
            if let Some(text) = value
                .get(key)
                .and_then(Value::as_str)
                .filter(|text| allowed.contains(text))
            {
                hints.insert(key.into(), text.into());
            }
        }
        for key in ["timbre", "notes"] {
            if let Some(text) = value
                .get(key)
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
            {
                hints.insert(key.into(), text.trim().into());
            }
        }
    }
    if !hints.contains_key("notes") && !voice.trim().is_empty() {
        hints.insert("notes".into(), voice.trim().into());
    }
    (!hints.is_empty()).then_some(hints)
}

pub fn make_character(
    name: &str,
    gender: &str,
    used: &mut BTreeSet<String>,
    age_group: &str,
    aliases: Vec<String>,
    voice_hints: Option<BTreeMap<String, String>>,
) -> VxSpeaker {
    let cleaned = display_name(name);
    let gender = if valid_gender(gender) {
        gender
    } else {
        "unspecified"
    };
    let mut base = speaker_slug(&cleaned);
    if base.is_empty() {
        let serial = 1 + used
            .iter()
            .filter(|id| id.starts_with(&format!("{gender}_")))
            .count();
        base = format!("{gender}_{serial}");
    }
    VxSpeaker {
        id: unique_id(&base, used, false),
        role: "character".into(),
        name: cleaned,
        gender: gender.into(),
        age_group: if valid_age(age_group) {
            age_group.into()
        } else {
            "unspecified".into()
        },
        aliases,
        voice_hints,
    }
}

pub fn with_given_aliases(speakers: &[VxSpeaker]) -> Vec<VxSpeaker> {
    let mut counts = BTreeMap::new();
    for speaker in speakers {
        let parts = speaker.name.split_whitespace().collect::<Vec<_>>();
        if speaker.role == "character" && parts.len() >= 2 {
            *counts.entry(name_key(parts[0])).or_insert(0) += 1;
        }
    }
    speakers
        .iter()
        .map(|speaker| {
            let mut speaker = speaker.clone();
            let parts = speaker.name.split_whitespace().collect::<Vec<_>>();
            if speaker.role == "character" && parts.len() >= 2 {
                let given = parts[0];
                let key = name_key(given);
                if counts.get(&key) == Some(&1)
                    && !speaker.aliases.iter().any(|alias| name_key(alias) == key)
                {
                    speaker.aliases.push(given.into());
                }
            }
            speaker
        })
        .collect()
}

pub fn build_character_speakers(rows: &[Value]) -> Vec<VxSpeaker> {
    let mut used = BTreeSet::from(["narrator".into()]);
    let mut speakers = Vec::new();
    for row in rows.iter().filter_map(Value::as_object) {
        let name = value_text(row.get("name"));
        if name.trim().is_empty() {
            continue;
        }
        let aliases = row
            .get("aliases")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(display_name)
            .filter(|alias| !alias.is_empty())
            .collect();
        let age = coerce_age_group(row.get("age_group"), row.get("age"));
        let hints = coerce_hints(row.get("voice_hints"), &value_text(row.get("voice")));
        speakers.push(make_character(
            name.trim(),
            &value_text(row.get("gender")),
            &mut used,
            &age,
            aliases,
            hints,
        ));
    }
    with_given_aliases(&speakers)
}

pub fn write_vxbook(path: impl AsRef<Path>, document: &Vxbook) -> Result<()> {
    let path = path.as_ref();
    let prepared = prepare_chapters(&document.chapters);
    let mut people = document.speakers.clone();
    if !people.iter().any(|speaker| speaker.id == "narrator") {
        people.insert(0, narrator_speaker());
    }
    let (book, chapter_meta) = render_book(&prepared, &document.language);
    let mut members = vec![
        ("book.md".into(), book.into_bytes()),
        ("speakers.json".into(), render_speakers(&people)),
    ];
    let detected_cover;
    let cover = if let Some(cover) = &document.cover {
        Some(cover.as_slice())
    } else {
        detected_cover =
            super::cover::detect_cover(path.parent().unwrap_or_else(|| Path::new(".")))?;
        detected_cover.as_ref().map(|(bytes, _)| bytes.as_slice())
    };
    let note = render_note(&document.synopsis);
    if let Some(note) = &note {
        members.push(("notes/synopsis.md".into(), note.clone()));
    }
    let webp_cover = cover
        .filter(|cover| !cover.is_empty())
        .map(crate::plotweaver::cover::cover_for_epub)
        .transpose()?;
    if let Some(cover) = &webp_cover {
        members.push(("cover.webp".into(), cover.clone()));
    }
    let created = if document.created.is_empty() {
        even_utc_now()
    } else {
        document.created.clone()
    };
    let mut manifest = json!({
        "format_version": FORMAT_VERSION,
        "title": nonempty_line(&document.title, "Untitled"),
        "author": one_line(&document.author),
        "language": if document.language.is_empty() { "ru" } else { &document.language },
        "created_by": {"app": APP_NAME, "version": env!("CARGO_PKG_VERSION")},
        "generator": {"app": APP_NAME, "version": env!("CARGO_PKG_VERSION")},
        "created": created,
        "source": {"format": "plotweaver"},
        "book": "book.md",
        "speakers": "speakers.json",
        "chapters": chapter_meta.iter().map(|chapter| json!({"id": chapter.id, "title": chapter.title, "anchor": chapter.id, "offset": chapter.offset})).collect::<Vec<_>>(),
    });
    if note.is_some() {
        manifest["notes"] = json!(["notes/synopsis.md"]);
    }
    if webp_cover.is_some() {
        manifest["cover"] = json!("cover.webp");
    }
    pack_vxbook(path, &manifest, &members)?;
    let errors = validate_vxbook(path)
        .into_iter()
        .filter(|issue| issue.severity == Severity::Error)
        .map(|issue| issue.message)
        .collect::<Vec<_>>();
    if !errors.is_empty() {
        let _ = fs::remove_file(path);
        return Err(BooksError::InvalidState(format!(
            "vxbook validation failed:\n{}",
            errors.join("\n")
        )));
    }
    Ok(())
}

pub fn pack_vxbook(
    path: impl AsRef<Path>,
    manifest: &Value,
    members: &[(String, Vec<u8>)],
) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    }
    let ordered = order_members(members);
    let mut document = manifest.clone();
    let files = ordered
        .iter()
        .map(|(name, bytes)| {
            (
                name.clone(),
                json!({"sha256": hex::encode(Sha256::digest(bytes)), "size": bytes.len()}),
            )
        })
        .collect::<Map<_, _>>();
    document["files"] = Value::Object(files);
    let mut payload = serde_json::to_vec_pretty(&document)?;
    payload.push(b'\n');
    let stamp = zip_stamp(
        document
            .get("created")
            .and_then(Value::as_str)
            .unwrap_or(""),
    );
    let file = fs::File::create(path)
        .map_err(|error| BooksError::io(format!("creating {}", path.display()), error))?;
    let mut archive = ZipWriter::new(file);
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .last_modified_time(stamp)
        .unix_permissions(0o644);
    archive.start_file("mimetype", options)?;
    archive.write_all(MIME.as_bytes())?;
    archive.start_file("manifest.json", options)?;
    archive.write_all(&payload)?;
    for (name, bytes) in ordered {
        archive.start_file(name, options)?;
        archive.write_all(&bytes)?;
    }
    archive.finish()?;
    Ok(())
}

pub fn read_archive(path: impl AsRef<Path>) -> Result<(Value, BTreeMap<String, Vec<u8>>)> {
    let path = path.as_ref();
    let (members, issues, _) = read_members(path)?;
    if let Some(issue) = issues
        .into_iter()
        .find(|issue| issue.severity == Severity::Error)
    {
        return Err(BooksError::InvalidState(issue.message));
    }
    let manifest = members
        .get("manifest.json")
        .ok_or_else(|| BooksError::InvalidState("manifest.json is missing".into()))?;
    let manifest = serde_json::from_slice(manifest)?;
    Ok((manifest, members))
}

pub fn validate_vxbook(path: impl AsRef<Path>) -> Vec<VxbookIssue> {
    let path = path.as_ref();
    if !path.is_file() {
        return vec![VxbookIssue::error(format!(
            "not a file: {}",
            path.display()
        ))];
    }
    let mut issues = Vec::new();
    let head = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => return vec![VxbookIssue::error(format!("ZIP does not open: {error}"))],
    };
    if !head.starts_with(b"PK\x03\x04") {
        return vec![VxbookIssue::error(
            "ZIP does not start with a local file header",
        )];
    }
    if head.len() < 71 || &head[30..38] != b"mimetype" || &head[38..71] != MIME.as_bytes() {
        issues.push(VxbookIssue::error(format!(
            "mimetype is not the stored media type {MIME}"
        )));
    }
    let (members, mut read_issues, total) = match read_members(path) {
        Ok(result) => result,
        Err(error) => return vec![VxbookIssue::error(error.to_string())],
    };
    issues.append(&mut read_issues);
    if total > MAX_TOTAL {
        issues.push(VxbookIssue::error("uncompressed size exceeds 512 MiB"));
    }
    if members
        .get("mimetype")
        .is_some_and(|bytes| bytes != MIME.as_bytes())
    {
        issues.push(VxbookIssue::error(format!(
            "mimetype content is not {MIME}"
        )));
    }
    if issues.iter().any(|issue| issue.severity == Severity::Error)
        && !members.contains_key("book.md")
    {
        return issues;
    }
    let (Some(manifest_bytes), Some(book_bytes), Some(speakers_bytes)) = (
        members.get("manifest.json"),
        members.get("book.md"),
        members.get("speakers.json"),
    ) else {
        issues.push(VxbookIssue::error(
            "manifest.json, book.md, and speakers.json are required",
        ));
        return issues;
    };
    check_listed(&members, &mut issues);
    let manifest = match load_json(manifest_bytes, "manifest.json", &mut issues) {
        Some(value) => value,
        None => return issues,
    };
    let Some(version) = manifest
        .get("format_version")
        .and_then(Value::as_str)
        .and_then(version_pair)
    else {
        issues.push(VxbookIssue::error("made by a newer MEAIS, please update"));
        return issues;
    };
    if version.0 != 1 {
        issues.push(VxbookIssue::error("made by a newer MEAIS, please update"));
        return issues;
    }
    let speakers_doc = match load_json(speakers_bytes, "speakers.json", &mut issues) {
        Some(value) => value,
        None => return issues,
    };
    if speakers_doc.get("format_version") != manifest.get("format_version") {
        issues.push(VxbookIssue::error(
            "manifest and speakers format_version differ",
        ));
    }
    check_manifest_shape(&manifest, &members, &mut issues);
    let people = check_speakers(&speakers_doc, &mut issues);
    let book = match decode_book(book_bytes, &mut issues) {
        Some(book) => book,
        None => return issues,
    };
    let language = manifest
        .get("language")
        .and_then(Value::as_str)
        .unwrap_or("");
    issues.extend(stress_issues(&book, language, "book.md"));
    let stacked = version >= (1, 1);
    check_extensions(&manifest, stacked, &mut issues);
    let parsed = parse_book(&book, &mut issues, stacked);
    check_chapters(&manifest, &parsed, &mut issues);
    check_spans_and_ids(&parsed, &people, &mut issues);
    check_notes_and_cast(&manifest, &members, &people, language, &mut issues);
    issues.extend(crate::plotweaver::sound::check_sound(
        &manifest,
        &members,
        &parsed.paragraphs,
    ));
    let (_, marks, warnings) = section7(&parsed, &people);
    issues.extend(warnings.into_iter().map(VxbookIssue::warning));
    if marks.lines().count() != parsed.paragraphs.len() {
        issues.push(VxbookIssue::error(
            "speaker marks do not have one line per paragraph",
        ));
    }
    issues
}

pub fn legacy_pair(path: impl AsRef<Path>) -> Result<(String, String)> {
    let (_, members) = read_archive(path)?;
    let book = members
        .get("book.md")
        .ok_or_else(|| BooksError::InvalidState("vxbook is missing book.md".into()))?;
    let speakers = members
        .get("speakers.json")
        .ok_or_else(|| BooksError::InvalidState("vxbook is missing speakers.json".into()))?;
    let book = String::from_utf8(book.clone())
        .map_err(|error| BooksError::parse("book.md", error.to_string()))?;
    let speakers: Value = serde_json::from_slice(speakers)?;
    let people = people(speakers.get("speakers"));
    let mut issues = Vec::new();
    let parsed = parse_book(&book, &mut issues, true);
    let (plain, marks, _) = section7(&parsed, &people);
    Ok((plain, marks))
}

pub fn paragraph_map(text: &str) -> Vec<VxParagraph> {
    parse_book(text, &mut Vec::new(), true).paragraphs
}

pub fn emitted_chapter_id(raw: &str, index: usize, count: usize) -> String {
    crate::plotweaver::outline::emitted_chapter_id(raw, index, count)
}

fn prepare_chapters(chapters: &[VxChapter]) -> Vec<VxChapter> {
    let source = if chapters.is_empty() {
        vec![VxChapter::new("ch01", "Chapter", Vec::new())]
    } else {
        chapters.to_vec()
    };
    let mut used = BTreeSet::new();
    let count = source.len();
    source
        .into_iter()
        .enumerate()
        .map(|(position, chapter)| VxChapter {
            id: unique_id(
                &emitted_chapter_id(&chapter.id, position + 1, count),
                &mut used,
                true,
            ),
            title: nonempty_line(&chapter.title, "Chapter"),
            blocks: chapter.blocks,
        })
        .collect()
}

fn render_book(chapters: &[VxChapter], language: &str) -> (String, Vec<ParsedChapter>) {
    let mut output = String::new();
    let mut metadata = Vec::new();
    for chapter in chapters {
        if !output.is_empty() {
            output.push_str("\n\n");
        }
        let offset = output.len();
        output.push_str(&format!(
            "<!-- vx:chapter id=\"{}\" -->\n# {}",
            chapter.id, chapter.title
        ));
        metadata.push(ParsedChapter {
            id: chapter.id.clone(),
            title: chapter.title.clone(),
            offset,
        });
        for block in &chapter.blocks {
            let rendered = render_block(block, language);
            let rendered = rendered.trim_end();
            if rendered.is_empty() {
                continue;
            }
            output.push_str("\n\n");
            output.push_str(rendered);
        }
    }
    output.push('\n');
    (output, metadata)
}

fn render_block(block: &VxBlock, language: &str) -> String {
    match block.kind {
        BlockKind::Scene => "* * *".into(),
        BlockKind::Subhead => format!("## {}", nonempty_line(&block.text, "Section")),
        BlockKind::Paragraph | BlockKind::Quote => {
            let body = render_inline(block, language);
            if body.is_empty() {
                return String::new();
            }
            let line = if block.kind == BlockKind::Quote {
                format!("> {body}")
            } else {
                body
            };
            if block
                .speaker_id
                .as_deref()
                .is_some_and(|id| id != "narrator")
            {
                let mut directive = format!(
                    "<!-- vx:speaker id=\"{}\"",
                    block.speaker_id.as_deref().unwrap_or("")
                );
                if block
                    .src
                    .as_deref()
                    .is_some_and(|src| matches!(src, "auto" | "user"))
                {
                    directive.push_str(&format!(" src=\"{}\"", block.src.as_deref().unwrap_or("")));
                }
                if block.conf.as_deref().is_some_and(valid_conf) {
                    directive.push_str(&format!(
                        " conf=\"{}\"",
                        block.conf.as_deref().unwrap_or("")
                    ));
                }
                directive.push_str(" -->");
                format!("{directive}\n{line}")
            } else {
                line
            }
        }
    }
}

fn render_inline(block: &VxBlock, language: &str) -> String {
    if block.parts.is_empty() {
        return escape_text(&sanitize_prose(&block.text, language, true), true);
    }
    let mut output = String::new();
    for (index, part) in block.parts.iter().enumerate() {
        let inner = escape_text(
            &sanitize_prose(&part.text, language, false),
            index == 0 && part.speaker_id.is_none(),
        );
        if let Some(speaker) = part
            .speaker_id
            .as_deref()
            .filter(|_| inner.chars().any(char::is_alphabetic))
        {
            output.push_str(&format!("<span data-vx-speaker=\"{speaker}\""));
            if part
                .src
                .as_deref()
                .is_some_and(|src| matches!(src, "auto" | "user"))
            {
                output.push_str(&format!(
                    " data-vx-src=\"{}\"",
                    part.src.as_deref().unwrap_or("")
                ));
            }
            output.push('>');
            output.push_str(&inner);
            output.push_str("</span>");
        } else {
            output.push_str(&inner);
        }
    }
    output
}

fn sanitize_prose(text: &str, language: &str, strip: bool) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let flattened = NEWLINE_REGEX.replace_all(&normalized, " ");
    let flattened = if language == "ru" {
        restore_yo(&flattened)
    } else {
        flattened.into_owned()
    };
    let cleaned = keep_legal_marks(&flattened, language)
        .chars()
        .map(|character| if character == '\t' { ' ' } else { character })
        .filter(|character| {
            !is_control_or_format(*character) || matches!(character, '\u{a0}' | '\u{2009}')
        })
        .collect::<String>();
    if strip {
        cleaned.trim().into()
    } else {
        cleaned
    }
}

fn keep_legal_marks(text: &str, language: &str) -> String {
    let mut output = String::new();
    let mut marks = 0;
    let mut in_word = false;
    let mut previous = '\0';
    for character in text.chars() {
        if character == '\u{301}' {
            if is_stress_vowel(previous) && marks == 0 {
                output.push(character);
                marks += 1;
            }
            previous = character;
            continue;
        }
        if is_combining_mark(character) {
            if language != "ru" {
                output.push(character);
            }
            previous = character;
            continue;
        }
        if character.is_alphabetic() {
            if !in_word {
                in_word = true;
                marks = 0;
            }
        } else {
            in_word = false;
            marks = 0;
        }
        output.push(character);
        previous = character;
    }
    output
}

fn escape_text(text: &str, leading: bool) -> String {
    let entity = &*ENTITY_REGEX;
    let mut output = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        let character = chars[index];
        match character {
            '\\' => output.push_str("\\\\"),
            '<' | '`' | '[' => {
                output.push('\\');
                output.push(character);
            }
            '&' => {
                let tail = chars[index..].iter().collect::<String>();
                if entity.is_match(&tail)
                    && entity.find(&tail).is_some_and(|found| found.start() == 0)
                {
                    output.push('\\');
                }
                output.push('&');
            }
            _ => output.push(character),
        }
        index += 1;
    }
    if !leading || output.is_empty() {
        return output;
    }
    let ordered = &*ORDERED_LIST_REGEX;
    if let Some(captures) = ordered.captures(&output) {
        let found = captures.get(0).expect("whole match");
        let number = captures.get(1).expect("number").as_str();
        let punctuation = captures.get(2).expect("punctuation").as_str();
        return format!("{number}\\{punctuation}{}", &output[found.end() - 1..]);
    }
    if needs_leading_escape(&output) {
        output.insert(0, '\\');
    }
    output
}

fn needs_leading_escape(line: &str) -> bool {
    [
        "    ", ">", "`", "~", "# ", "## ", "### ", "#### ", "##### ", "###### ",
    ]
    .iter()
    .any(|prefix| line.starts_with(prefix))
        || UNORDERED_LIST_REGEX.is_match(line)
        || {
            let compact = line.replace(' ', "");
            !compact.is_empty()
                && compact
                    .chars()
                    .all(|character| matches!(character, '-' | '*' | '_'))
                && compact.chars().next().is_some_and(|first| {
                    compact.chars().filter(|c| *c == first).count() == compact.chars().count()
                        && compact.chars().count() >= 3
                })
        }
}

fn render_speakers(speakers: &[VxSpeaker]) -> Vec<u8> {
    let rows = speakers
        .iter()
        .map(|speaker| {
            let mut row = json!({
                "id": speaker.id,
                "role": speaker.role,
                "gender": if valid_gender(&speaker.gender) { &speaker.gender } else { "unspecified" },
                "age_group": if valid_age(&speaker.age_group) { &speaker.age_group } else { "unspecified" },
            });
            if !speaker.name.is_empty() {
                row["name"] = json!(speaker.name);
            }
            if !speaker.aliases.is_empty() {
                row["aliases"] = json!(speaker.aliases);
            }
            if let Some(hints) = &speaker.voice_hints {
                row["voice_hints"] = json!(hints);
            }
            row
        })
        .collect::<Vec<_>>();
    let mut bytes =
        serde_json::to_vec_pretty(&json!({"format_version": FORMAT_VERSION, "speakers": rows}))
            .expect("speaker records are serializable");
    bytes.push(b'\n');
    bytes
}

fn render_note(synopsis: &str) -> Option<Vec<u8>> {
    let cleaned = synopsis
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\t', " ")
        .chars()
        .filter(|character| {
            *character == '\n'
                || matches!(character, '\u{a0}' | '\u{2009}')
                || !is_control_or_format(*character)
        })
        .collect::<String>()
        .trim()
        .to_owned();
    if cleaned.is_empty() {
        None
    } else {
        Some(format!("{cleaned}\n").into_bytes())
    }
}

fn order_members(members: &[(String, Vec<u8>)]) -> Vec<(String, Vec<u8>)> {
    let mut members = members
        .iter()
        .filter(|(name, _)| !matches!(name.as_str(), "mimetype" | "manifest.json"))
        .cloned()
        .collect::<Vec<_>>();
    members.sort_by(|(left, _), (right, _)| member_rank(left).cmp(&member_rank(right)));
    members
}

fn member_rank(name: &str) -> (usize, &str) {
    match name {
        "book.md" => (2, name),
        "speakers.json" => (3, name),
        "cast.json" => (4, name),
        "sound.json" => (5, name),
        "sound-cast.json" => (6, name),
        "cover.webp" | "cover.avif" | "cover.jpg" | "cover.png" => (7, name),
        name if name.starts_with("notes/") => (8, name),
        "narration.json" => (10, name),
        _ => (9, name),
    }
}

fn zip_stamp(created: &str) -> zip::DateTime {
    DateTime::parse_from_rfc3339(created)
        .ok()
        .and_then(|date| {
            zip::DateTime::from_date_and_time(
                date.date_naive().year() as u16,
                date.date_naive().month() as u8,
                date.date_naive().day() as u8,
                date.time().hour() as u8,
                date.time().minute() as u8,
                (date.time().second() - date.time().second() % 2) as u8,
            )
            .ok()
        })
        .unwrap_or_default()
}

fn read_members(path: &Path) -> Result<ArchiveRead> {
    let file = fs::File::open(path)
        .map_err(|error| BooksError::io(format!("opening {}", path.display()), error))?;
    let mut archive = ZipArchive::new(file)?;
    let mut members = BTreeMap::new();
    let mut issues = Vec::new();
    let mut seen = BTreeSet::new();
    let mut total = 0_usize;
    if archive.len() > MAX_ENTRIES {
        return Ok((
            members,
            vec![VxbookIssue::error("archive has more than 1000 entries")],
            0,
        ));
    }
    for index in 0..archive.len() {
        let entry = archive.by_index(index)?;
        let name = entry.name()?.into_owned();
        let folded = name.to_lowercase();
        if !seen.insert(folded) {
            issues.push(VxbookIssue::error(format!("duplicate entry name {name}")));
            continue;
        }
        if entry.enclosed_name().is_none()
            || name.starts_with('/')
            || name.contains('\\')
            || name.contains('\0')
        {
            issues.push(VxbookIssue::error(format!("unsafe entry name {name:?}")));
            continue;
        }
        if !matches!(
            entry.compression(),
            CompressionMethod::Stored | CompressionMethod::Deflated
        ) {
            issues.push(VxbookIssue::error(format!(
                "compression method {} is not allowed",
                entry.compression()
            )));
            continue;
        }
        if entry
            .unix_mode()
            .is_some_and(|mode| mode & 0o170000 == 0o120000)
        {
            issues.push(VxbookIssue::error(format!("special file {name}")));
            continue;
        }
        if index == 0 && (name != "mimetype" || entry.compression() != CompressionMethod::Stored) {
            issues.push(VxbookIssue::error(
                "the first entry must be stored mimetype, unencrypted, with no extra field",
            ));
        }
        if entry.is_dir() {
            continue;
        }
        let cap = entry_cap(&name);
        let ratio_cap = if entry.compression() == CompressionMethod::Deflated {
            cap.min(entry.compressed_size().max(1).saturating_mul(100))
        } else {
            cap
        };
        if entry.size() > cap || entry.size() > ratio_cap {
            issues.push(VxbookIssue::error(format!(
                "{name} exceeds the size or compression-ratio limit"
            )));
            continue;
        }
        let mut bytes = Vec::new();
        entry
            .take(cap + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| BooksError::io(format!("reading ZIP entry {name}"), error))?;
        if bytes.len() as u64 > cap || bytes.len() as u64 > ratio_cap {
            issues.push(VxbookIssue::error(format!(
                "{name} exceeds the size or compression-ratio limit"
            )));
            continue;
        }
        total = total.saturating_add(bytes.len());
        if total > MAX_TOTAL {
            issues.push(VxbookIssue::error("uncompressed size exceeds 512 MiB"));
            break;
        }
        members.insert(name, bytes);
    }
    Ok((members, issues, total))
}

fn entry_cap(name: &str) -> u64 {
    match name {
        "book.md" => MAX_BOOK,
        "cover.webp" | "cover.avif" | "cover.jpg" | "cover.png" => MAX_COVER,
        name if name.starts_with("notes/") && name.ends_with(".md") => MAX_NOTE,
        name if name.ends_with(".json") => MAX_JSON,
        _ => MAX_BOOK,
    }
}

fn check_listed(members: &BTreeMap<String, Vec<u8>>, issues: &mut Vec<VxbookIssue>) {
    let Some(manifest) = members
        .get("manifest.json")
        .and_then(|bytes| serde_json::from_slice::<Value>(bytes).ok())
    else {
        return;
    };
    let empty = Map::new();
    let listed = manifest
        .get("files")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    for (name, bytes) in members {
        if matches!(name.as_str(), "mimetype" | "manifest.json") {
            if listed.contains_key(name) {
                issues.push(VxbookIssue::error(format!(
                    "{name} must not be listed in files"
                )));
            }
            continue;
        }
        let Some(record) = listed.get(name) else {
            issues.push(VxbookIssue::error(format!("{name} is missing from files")));
            continue;
        };
        if record.get("sha256").and_then(Value::as_str) != Some(&hex::encode(Sha256::digest(bytes)))
            || record.get("size").and_then(Value::as_u64) != Some(bytes.len() as u64)
        {
            issues.push(VxbookIssue::error(format!(
                "files entry for {name} does not match the bytes"
            )));
        }
    }
    for name in listed.keys() {
        if !members.contains_key(name) {
            issues.push(VxbookIssue::error(format!(
                "files lists missing entry {name}"
            )));
        }
    }
}

fn load_json(data: &[u8], label: &str, issues: &mut Vec<VxbookIssue>) -> Option<Value> {
    if data.starts_with(&[0xef, 0xbb, 0xbf]) {
        issues.push(VxbookIssue::error(format!("{label} has a BOM")));
        return None;
    }
    if data.len() as u64 > MAX_JSON {
        issues.push(VxbookIssue::error(format!("{label} exceeds 4 MiB")));
        return None;
    }
    match serde_json::from_slice::<Value>(data) {
        Ok(value) if json_depth(&value) <= 32 => Some(value),
        Ok(_) => {
            issues.push(VxbookIssue::error(format!(
                "{label} is nested deeper than 32 levels"
            )));
            None
        }
        Err(error) => {
            issues.push(VxbookIssue::error(format!(
                "{label} is not UTF-8 JSON: {error}"
            )));
            None
        }
    }
}

pub(crate) fn json_depth(value: &Value) -> usize {
    match value {
        Value::Array(values) => 1 + values.iter().map(json_depth).max().unwrap_or(0),
        Value::Object(values) => 1 + values.values().map(json_depth).max().unwrap_or(0),
        _ => 0,
    }
}

fn check_extensions(manifest: &Value, stacked: bool, issues: &mut Vec<VxbookIssue>) {
    let Some(extensions) = manifest.get("extensions") else {
        return;
    };
    if !stacked {
        issues.push(VxbookIssue::error("extensions require format_version 1.1"));
    }
    if !extensions
        .as_array()
        .is_some_and(|items| items.iter().all(Value::is_string))
    {
        issues.push(VxbookIssue::error("extensions must be an array of strings"));
    }
}

fn check_manifest_shape(
    manifest: &Value,
    members: &BTreeMap<String, Vec<u8>>,
    issues: &mut Vec<VxbookIssue>,
) {
    if !manifest
        .get("title")
        .and_then(Value::as_str)
        .is_some_and(|title| !title.contains(['\n', '\r']))
    {
        issues.push(VxbookIssue::error("title must be an NFC string"));
    }
    if !manifest.get("author").is_some_and(Value::is_string) {
        issues.push(VxbookIssue::error("author must be a string"));
    }
    let language = manifest
        .get("language")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !LANGUAGE_REGEX.is_match(language) {
        issues.push(VxbookIssue::error("language must be a BCP 47 tag"));
    }
    for key in ["created_by", "generator"] {
        if key == "generator" && manifest.get(key).is_none() {
            continue;
        }
        let block = manifest.get(key);
        if !block.is_some_and(|block| {
            block.get("app").is_some_and(Value::is_string)
                && block.get("version").is_some_and(Value::is_string)
        }) {
            issues.push(VxbookIssue::error(format!(
                "{key} must be an object with app and version"
            )));
        }
    }
    if manifest.get("book").and_then(Value::as_str) != Some("book.md")
        || manifest.get("speakers").and_then(Value::as_str) != Some("speakers.json")
    {
        issues.push(VxbookIssue::error(
            "book must be book.md and speakers must be speakers.json",
        ));
    }
    match manifest.get("created").and_then(Value::as_str) {
        None => issues.push(VxbookIssue::warning("created is missing")),
        Some(created)
            if DateTime::parse_from_rfc3339(created).is_err() || !created.ends_with('Z') =>
        {
            issues.push(VxbookIssue::warning(
                "created is not an ISO-8601 UTC timestamp",
            ));
        }
        _ => {}
    }
    if let Some(source) = manifest.get("source") {
        let allowed = ["fb2", "epub", "txt", "md", "plotweaver", "vxbook"];
        if !source
            .get("format")
            .and_then(Value::as_str)
            .is_some_and(|format| allowed.contains(&format))
        {
            issues.push(VxbookIssue::error(
                "source.format is not one of the listed values",
            ));
        }
        if source
            .get("filename")
            .and_then(Value::as_str)
            .is_some_and(|name| name.contains(['/', '\\']))
        {
            issues.push(VxbookIssue::error(
                "source.filename must be a name with no path",
            ));
        }
    }
    if !manifest
        .get("chapters")
        .and_then(Value::as_array)
        .is_some_and(|chapters| !chapters.is_empty())
    {
        issues.push(VxbookIssue::error(
            "chapters must list at least one chapter",
        ));
    }
    let covers = ["cover.webp", "cover.avif", "cover.jpg", "cover.png"]
        .into_iter()
        .filter(|name| members.contains_key(*name))
        .collect::<Vec<_>>();
    if covers.len() > 1 {
        issues.push(VxbookIssue::error("a book has at most one cover"));
    }
    if let Some(cover) = covers.first() {
        if manifest.get("cover").and_then(Value::as_str) != Some(cover) {
            issues.push(VxbookIssue::error(
                "manifest.cover must name the cover entry",
            ));
        }
    }
    if let Some(cover) = manifest.get("cover").and_then(Value::as_str) {
        if !members.contains_key(cover) {
            issues.push(VxbookIssue::error("manifest.cover does not match an entry"));
        }
    }
    let note_entries = members
        .keys()
        .filter(|name| name.starts_with("notes/") && name.ends_with(".md"))
        .cloned()
        .collect::<BTreeSet<_>>();
    let listed = manifest
        .get("notes")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    if manifest.get("notes").is_none() && !note_entries.is_empty() {
        issues.push(VxbookIssue::error(
            "notes entries must be listed in manifest.notes",
        ));
    } else if manifest.get("notes").is_some() && listed != note_entries {
        issues.push(VxbookIssue::error(
            "manifest.notes must list the notes entries",
        ));
    }
}

fn check_speakers(document: &Value, issues: &mut Vec<VxbookIssue>) -> BTreeMap<String, Value> {
    let Some(rows) = document.get("speakers").and_then(Value::as_array) else {
        issues.push(VxbookIssue::error("speakers must be an array"));
        return BTreeMap::new();
    };
    let people = people(Some(&Value::Array(rows.clone())));
    let narrators = people
        .values()
        .filter(|person| {
            person.get("id").and_then(Value::as_str) == Some("narrator")
                || person.get("role").and_then(Value::as_str) == Some("narrator")
        })
        .count();
    if narrators != 1
        || people
            .get("narrator")
            .and_then(|person| person.get("role"))
            .and_then(Value::as_str)
            != Some("narrator")
    {
        issues.push(VxbookIssue::error(
            "speakers.json needs exactly one narrator entry",
        ));
    }
    let mut seen = BTreeSet::new();
    for row in rows {
        let Some(row) = row.as_object() else {
            issues.push(VxbookIssue::error("each speaker must be an object"));
            continue;
        };
        let id = value_text(row.get("id"));
        if !valid_id(&id) {
            issues.push(VxbookIssue::error("speaker id does not match the grammar"));
            continue;
        }
        if !seen.insert(id.clone()) {
            issues.push(VxbookIssue::error(format!("duplicate speaker id {id}")));
        }
        if !row
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| matches!(role, "narrator" | "character"))
        {
            issues.push(VxbookIssue::error(format!(
                "speaker {id} role must be narrator or character"
            )));
        }
        if !row
            .get("gender")
            .and_then(Value::as_str)
            .is_some_and(valid_gender)
        {
            issues.push(VxbookIssue::error(format!(
                "speaker {id} gender must be male, female, or unspecified"
            )));
        }
        if !row
            .get("age_group")
            .and_then(Value::as_str)
            .is_some_and(valid_age)
        {
            issues.push(VxbookIssue::error(format!(
                "speaker {id} age_group is not a known value"
            )));
        }
        if let Some(hints) = row.get("voice_hints") {
            if !hints.is_object() {
                issues.push(VxbookIssue::error(format!(
                    "speaker {id} voice_hints must be an object"
                )));
            } else {
                if hints
                    .get("pitch")
                    .and_then(Value::as_str)
                    .is_some_and(|pitch| !["low", "medium", "high"].contains(&pitch))
                {
                    issues.push(VxbookIssue::error(format!(
                        "speaker {id} pitch is not low, medium, or high"
                    )));
                }
                if hints
                    .get("pace")
                    .and_then(Value::as_str)
                    .is_some_and(|pace| !["slow", "normal", "fast"].contains(&pace))
                {
                    issues.push(VxbookIssue::error(format!(
                        "speaker {id} pace is not slow, normal, or fast"
                    )));
                }
            }
        }
    }
    people
}

fn people(rows: Option<&Value>) -> BTreeMap<String, Value> {
    rows.and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|row| row.get("id").is_some_and(Value::is_string))
        .map(|row| (value_text(row.get("id")), row.clone()))
        .collect()
}

fn decode_book(data: &[u8], issues: &mut Vec<VxbookIssue>) -> Option<String> {
    if data.starts_with(&[0xef, 0xbb, 0xbf]) {
        issues.push(VxbookIssue::error("book.md has a BOM"));
        return None;
    }
    let text = match String::from_utf8(data.to_vec()) {
        Ok(text) => text,
        Err(error) => {
            issues.push(VxbookIssue::error(format!("book.md is not UTF-8: {error}")));
            return None;
        }
    };
    if text.contains('\r') {
        issues.push(VxbookIssue::error("book.md must use LF line endings"));
    }
    if !text.ends_with('\n') || text.ends_with("\n\n") {
        issues.push(VxbookIssue::error(
            "book.md must end with exactly one newline",
        ));
    }
    if text.chars().any(|character| {
        character != '\n'
            && !matches!(character, '\u{a0}' | '\u{2009}')
            && is_control_or_format(character)
    }) {
        issues.push(VxbookIssue::error("book.md contains a forbidden character"));
    }
    Some(text)
}

pub(crate) fn stress_issues(text: &str, language: &str, label: &str) -> Vec<VxbookIssue> {
    let mut marks = 0;
    let mut in_word = false;
    let mut previous = '\0';
    for character in text.chars() {
        if character == '\u{301}' {
            if !is_stress_vowel(previous) || marks >= 1 {
                return vec![VxbookIssue::error(format!(
                    "{label} has a stress mark that is not on one allowed vowel"
                ))];
            }
            marks += 1;
            previous = character;
            continue;
        }
        if is_combining_mark(character) {
            if language == "ru" {
                return vec![VxbookIssue::error(format!(
                    "{label} has a combining mark other than U+0301"
                ))];
            }
            previous = character;
            continue;
        }
        if character.is_alphabetic() {
            if !in_word {
                in_word = true;
                marks = 0;
            }
        } else {
            in_word = false;
            marks = 0;
        }
        previous = character;
    }
    Vec::new()
}

pub(crate) fn parse_book(text: &str, issues: &mut Vec<VxbookIssue>, stacked: bool) -> ParsedBook {
    let mut parsed = ParsedBook::default();
    let lines = text
        .strip_suffix('\n')
        .unwrap_or(text)
        .split('\n')
        .collect::<Vec<_>>();
    let mut index = 0;
    let mut chapter = String::new();
    let mut scene_pending = true;
    let mut offset = 0;
    while index < lines.len() {
        let start = index;
        let block_offset = offset;
        let mut block = Vec::new();
        while index < lines.len() && !lines[index].is_empty() {
            if lines[index].ends_with([' ', '\t']) {
                issues.push(VxbookIssue::error("book.md line has trailing spaces"));
            }
            block.push(lines[index]);
            offset += lines[index].len() + 1;
            index += 1;
        }
        if block.is_empty() {
            if start > 0 {
                issues.push(VxbookIssue::error(
                    "book.md has a blank line in the wrong place",
                ));
            }
            index += 1;
            offset += 1;
            continue;
        }
        if index < lines.len() {
            index += 1;
            offset += 1;
            if index < lines.len() && lines[index].is_empty() {
                issues.push(VxbookIssue::error(
                    "book.md has more than one blank line between blocks",
                ));
            }
        }
        let mut directives = Vec::new();
        let mut body_start = 0;
        for line in &block {
            if let Some(directive) = parse_directive(line) {
                directives.push(directive);
                body_start += 1;
            } else {
                break;
            }
        }
        let body = &block[body_start..];
        if directives.is_empty() {
            if block[0].starts_with("<!--") {
                issues.push(VxbookIssue::error("malformed directive"));
            } else if block.len() != 1 {
                issues.push(VxbookIssue::error(
                    "a block must be one line, or a directive plus one line",
                ));
            } else if block[0] == "* * *" {
                scene_pending = true;
                parsed.plain_blocks.push(block[0].into());
            } else if block[0].starts_with("## ") && !block[0].starts_with("###") {
                parsed.plain_blocks.push(block[0].into());
            } else {
                add_paragraph(
                    &mut parsed,
                    block[0],
                    None,
                    &Map::new(),
                    &chapter,
                    &mut scene_pending,
                    Vec::new(),
                    issues,
                );
            }
            continue;
        }
        if !stacked && directives.len() > 1 {
            issues.push(VxbookIssue::error(
                "stacked directives require format_version 1.1",
            ));
        }
        if body.len() != 1 {
            issues.push(VxbookIssue::error(
                "a block must be one line, or a directive plus one line",
            ));
            continue;
        }
        let content = body[0];
        let mut mirrors = Vec::new();
        for (name, attrs) in &directives[..directives.len() - 1] {
            leading_directive(name, attrs, &mut mirrors, issues);
        }
        let (name, attrs) = &directives[directives.len() - 1];
        match name.as_str() {
            "chapter" if content.starts_with("# ") && !content.starts_with("##") => {
                let id = value_text(attrs.get("id"));
                if !valid_id(&id) {
                    issues.push(VxbookIssue::error(
                        "vx:chapter id does not match the grammar",
                    ));
                }
                if parsed.chapters.iter().any(|chapter| chapter.id == id) {
                    issues.push(VxbookIssue::error(format!("duplicate chapter id {id}")));
                }
                let title = content[2..].to_owned();
                if title.trim().is_empty() {
                    issues.push(VxbookIssue::error("chapter heading is empty"));
                }
                parsed.chapters.push(ParsedChapter {
                    id: id.clone(),
                    title: title.clone(),
                    offset: block_offset,
                });
                parsed.plain_blocks.push(content.into());
                chapter = id;
                scene_pending = true;
            }
            "chapter" => issues.push(VxbookIssue::error(
                "vx:chapter is not attached to the following block",
            )),
            "speaker" => {
                let id = value_text(attrs.get("id"));
                if !valid_id(&id) {
                    issues.push(VxbookIssue::error(
                        "vx:speaker id does not match the grammar",
                    ));
                }
                add_paragraph(
                    &mut parsed,
                    content,
                    Some(id),
                    attrs,
                    &chapter,
                    &mut scene_pending,
                    mirrors,
                    issues,
                );
            }
            _ => {
                leading_directive(name, attrs, &mut mirrors, issues);
                add_paragraph(
                    &mut parsed,
                    content,
                    None,
                    &Map::new(),
                    &chapter,
                    &mut scene_pending,
                    mirrors,
                    issues,
                );
            }
        }
    }
    if parsed.chapters.is_empty() {
        issues.push(VxbookIssue::error(
            "book.md must start with a vx:chapter directive",
        ));
    }
    parsed
}

#[allow(clippy::too_many_arguments)]
fn add_paragraph(
    parsed: &mut ParsedBook,
    line: &str,
    speaker_id: Option<String>,
    attrs: &Map<String, Value>,
    chapter: &str,
    scene_pending: &mut bool,
    mirrors: Vec<String>,
    issues: &mut Vec<VxbookIssue>,
) {
    if line.trim().is_empty() {
        issues.push(VxbookIssue::error("empty paragraph"));
        return;
    }
    if line.chars().count() > MAX_PARAGRAPH {
        issues.push(VxbookIssue::error("paragraph exceeds 20000 characters"));
    }
    if let Some(reason) = forbidden_line(line) {
        issues.push(VxbookIssue::error(format!("book.md contains {reason}")));
    }
    check_attrs(attrs, issues);
    let spans = scan_spans(line, issues);
    let plain = strip_spans(line);
    let plain_block = plain.strip_prefix("> ").unwrap_or(&plain);
    if plain_block.trim().is_empty() {
        issues.push(VxbookIssue::error("empty paragraph"));
        return;
    }
    parsed.paragraphs.push(VxParagraph {
        index: parsed.paragraphs.len() + 1,
        chapter: chapter.into(),
        raw_line: line.into(),
        plain: at_text_plain(line),
        scene_start: *scene_pending,
        mirrors,
        speaker_id,
        spans,
    });
    *scene_pending = false;
    parsed.plain_blocks.push(plain_block.into());
}

fn leading_directive(
    name: &str,
    attrs: &Map<String, Value>,
    mirrors: &mut Vec<String>,
    issues: &mut Vec<VxbookIssue>,
) {
    match name {
        "sound" => {
            let cue = value_text(attrs.get("cue"));
            if valid_id(&cue) {
                mirrors.push(cue);
            } else {
                issues.push(VxbookIssue::warning(
                    "vx:sound cue does not match the grammar",
                ));
            }
        }
        "speaker" => issues.push(VxbookIssue::error(
            "vx:speaker must be the last directive before a paragraph",
        )),
        "chapter" => issues.push(VxbookIssue::error(
            "vx:chapter must be the last directive before a heading",
        )),
        _ => issues.push(VxbookIssue::warning(format!(
            "ignored unknown directive vx:{name}"
        ))),
    }
}

fn parse_directive(line: &str) -> Option<(String, Map<String, Value>)> {
    let captures = DIRECTIVE_REGEX.captures(line)?;
    let attrs = ATTRIBUTE_REGEX
        .captures_iter(captures.get(2).map_or("", |value| value.as_str()))
        .map(|captures| {
            (
                captures.get(1).expect("key").as_str().into(),
                Value::String(captures.get(2).expect("value").as_str().into()),
            )
        })
        .collect();
    Some((captures.get(1).expect("name").as_str().into(), attrs))
}

fn forbidden_line(line: &str) -> Option<&'static str> {
    if line.starts_with(['\\']) || line.starts_with("> ") || line.starts_with("<span ") {
        return None;
    }
    if line.starts_with("###") {
        return Some("a heading above level 2");
    }
    if line.starts_with("```") || line.starts_with("~~~") || line.starts_with("    ") {
        return Some("a code block");
    }
    if LIST_REGEX.is_match(line) {
        return Some("a list");
    }
    if line.starts_with('#') {
        return Some("a heading that is not attached to vx:chapter");
    }
    let compact = line.replace(' ', "");
    if compact.chars().count() >= 3 && compact.chars().all(|c| matches!(c, '-' | '*' | '_')) {
        return Some("a thematic break other than * * *");
    }
    None
}

fn check_attrs(attrs: &Map<String, Value>, issues: &mut Vec<VxbookIssue>) {
    if attrs
        .get("src")
        .and_then(Value::as_str)
        .is_some_and(|src| !matches!(src, "auto" | "user"))
    {
        issues.push(VxbookIssue::error("src must be \"auto\" or \"user\""));
    }
    if attrs
        .get("conf")
        .and_then(Value::as_str)
        .is_some_and(|conf| !valid_conf(conf))
    {
        issues.push(VxbookIssue::error(
            "conf must be from 0 to 1 with at most two decimals",
        ));
    }
    for (key, value) in attrs {
        if !matches!(key.as_str(), "id" | "src" | "conf") {
            issues.push(VxbookIssue::warning(format!(
                "ignored unknown directive key {key}"
            )));
        }
        if value.as_str().is_some_and(|value| value.contains("--")) {
            issues.push(VxbookIssue::error("a directive value contains --"));
        }
    }
}

fn scan_spans(line: &str, issues: &mut Vec<VxbookIssue>) -> Vec<(String, usize)> {
    let mut spans = Vec::new();
    let mut rest = line;
    let open_span = &*OPEN_SPAN_REGEX;
    while let Some(start) = rest.find("<span") {
        if rest[..start].contains('<') {
            issues.push(VxbookIssue::error(
                "HTML other than a speaker span is not allowed",
            ));
            return spans;
        }
        let Some(open_end) = rest[start..].find('>').map(|end| start + end) else {
            issues.push(VxbookIssue::error("span is not well-formed"));
            return spans;
        };
        let tag = &rest[start..=open_end];
        let captures = open_span.captures(tag);
        let Some(captures) = captures else {
            issues.push(VxbookIssue::error("span is not well-formed"));
            return spans;
        };
        let speaker = captures.get(1).expect("speaker").as_str().to_owned();
        if !valid_id(&speaker) {
            issues.push(VxbookIssue::error(
                "span speaker id does not match the grammar",
            ));
        }
        if captures
            .get(2)
            .is_some_and(|src| !matches!(src.as_str(), "auto" | "user"))
        {
            issues.push(VxbookIssue::error("span src must be \"auto\" or \"user\""));
        }
        if captures
            .get(3)
            .is_some_and(|conf| !valid_conf(conf.as_str()))
        {
            issues.push(VxbookIssue::error(
                "span conf must be from 0 to 1 with at most two decimals",
            ));
        }
        let inner_start = open_end + 1;
        let Some(relative_end) = rest[inner_start..].find("</span>") else {
            issues.push(VxbookIssue::error("span is not closed"));
            return spans;
        };
        let end = inner_start + relative_end;
        let inner = &rest[inner_start..end];
        if inner.contains("<span") {
            issues.push(VxbookIssue::error("spans must not nest"));
            return spans;
        }
        if !inner.chars().any(char::is_alphabetic) {
            issues.push(VxbookIssue::error("span must contain a letter"));
        }
        spans.push((speaker, inner.len()));
        rest = &rest[end + 7..];
    }
    if rest.contains('<') {
        issues.push(VxbookIssue::error(
            "HTML other than a speaker span is not allowed",
        ));
    }
    let mut escaped = false;
    for character in line.chars() {
        if escaped {
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else if matches!(character, '`' | '[') {
            issues.push(VxbookIssue::error("code spans and links are not allowed"));
            break;
        }
    }
    spans
}

fn strip_spans(line: &str) -> String {
    STRIP_SPAN_REGEX.replace_all(line, "").into_owned()
}

fn at_text_plain(line: &str) -> String {
    let text = line.strip_prefix("> ").unwrap_or(line);
    let text = strip_spans(text);
    let mut output = String::new();
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        if character == '\\' {
            if let Some(next) = chars.next() {
                output.push(next);
            }
        } else if character != '*' {
            output.push(character);
        }
    }
    output.replace('\u{301}', "")
}

fn check_chapters(manifest: &Value, parsed: &ParsedBook, issues: &mut Vec<VxbookIssue>) {
    let Some(rows) = manifest.get("chapters").and_then(Value::as_array) else {
        return;
    };
    if rows.len() != parsed.chapters.len() {
        issues.push(VxbookIssue::error("manifest chapters do not match book.md"));
    }
    for (expected, found) in rows.iter().zip(&parsed.chapters) {
        if expected.get("id").and_then(Value::as_str) != Some(&found.id)
            || expected.get("anchor").and_then(Value::as_str) != Some(&found.id)
        {
            issues.push(VxbookIssue::error(format!(
                "chapter {} does not match its manifest id and anchor",
                found.id
            )));
        }
        if expected.get("title").and_then(Value::as_str) != Some(&found.title) {
            issues.push(VxbookIssue::error(format!(
                "chapter {} title does not match the heading",
                found.id
            )));
        }
        match expected.get("offset").and_then(Value::as_u64) {
            None => issues.push(VxbookIssue::warning(format!(
                "chapter {} offset is missing",
                found.id
            ))),
            Some(offset) if offset != found.offset as u64 => {
                issues.push(VxbookIssue::warning(format!(
                    "chapter {} offset {offset} does not match byte {}",
                    found.id, found.offset
                )))
            }
            _ => {}
        }
    }
}

fn check_spans_and_ids(
    parsed: &ParsedBook,
    people: &BTreeMap<String, Value>,
    issues: &mut Vec<VxbookIssue>,
) {
    for paragraph in &parsed.paragraphs {
        if let Some(speaker) = &paragraph.speaker_id {
            if !people.contains_key(speaker) {
                issues.push(VxbookIssue::error(format!(
                    "speaker {speaker} is not listed"
                )));
            }
        }
        for (speaker, _) in &paragraph.spans {
            if !people.contains_key(speaker) {
                issues.push(VxbookIssue::error(format!(
                    "speaker {speaker} is not listed"
                )));
            }
        }
    }
}

fn check_notes_and_cast(
    manifest: &Value,
    members: &BTreeMap<String, Vec<u8>>,
    people: &BTreeMap<String, Value>,
    language: &str,
    issues: &mut Vec<VxbookIssue>,
) {
    for (name, data) in members {
        if name.starts_with("notes/") && name.ends_with(".md") {
            match String::from_utf8(data.clone()) {
                Ok(text) => {
                    if !text.ends_with('\n')
                        || text.contains('\r')
                        || data.starts_with(&[0xef, 0xbb, 0xbf])
                    {
                        issues.push(VxbookIssue::error(format!(
                            "{name} must be UTF-8 with LF and a final newline"
                        )));
                    }
                    issues.extend(stress_issues(&text, language, name));
                }
                Err(_) => issues.push(VxbookIssue::error(format!("{name} is not UTF-8"))),
            }
        }
    }
    if manifest.get("chapters").is_none() {
        return;
    }
    if let Some(cast) = members.get("cast.json") {
        if let Some(document) = load_json(cast, "cast.json", issues) {
            let Some(cast) = document.get("cast").and_then(Value::as_object) else {
                issues.push(VxbookIssue::error("cast.json needs a cast object"));
                return;
            };
            let legacy_library = concat!("vox", "print");
            for (key, value) in cast {
                if !people.contains_key(key) {
                    issues.push(VxbookIssue::error(format!(
                        "cast key {key} is not a speaker id"
                    )));
                } else if value.get("library").and_then(Value::as_str) != Some(legacy_library)
                    && value.get("library").and_then(Value::as_str) != Some("meais")
                {
                    issues.push(VxbookIssue::error(format!(
                        "cast entry {key} must use the MEAIS library"
                    )));
                }
            }
        }
    }
}

fn section7(
    parsed: &ParsedBook,
    people: &BTreeMap<String, Value>,
) -> (String, String, Vec<String>) {
    let mut marks = Vec::new();
    let mut warnings = Vec::new();
    for paragraph in &parsed.paragraphs {
        let speaker = paragraph
            .speaker_id
            .clone()
            .or_else(|| dominant_span_speaker(&paragraph.raw_line))
            .unwrap_or_else(|| "narrator".into());
        let (mark, warning) = mark_for(&speaker, people);
        if let Some(warning) = warning {
            warnings.push(warning);
        }
        marks.push(format!("{}. {mark}", paragraph.index));
    }
    let plain = if parsed.plain_blocks.is_empty() {
        String::new()
    } else {
        parsed.plain_blocks.join("\n\n") + "\n"
    };
    let marks = if marks.is_empty() {
        String::new()
    } else {
        marks.join("\n") + "\n"
    };
    (plain, marks, warnings)
}

fn dominant_span_speaker(line: &str) -> Option<String> {
    let mut lengths = HashMap::<String, usize>::new();
    let regex = &*DOMINANT_SPAN_REGEX;
    for captures in regex.captures_iter(line) {
        *lengths
            .entry(captures.get(1).expect("id").as_str().into())
            .or_insert(0) += captures.get(2).expect("text").as_str().len();
    }
    lengths
        .into_iter()
        .max_by(|(left_id, left), (right_id, right)| {
            left.cmp(right).then_with(|| right_id.cmp(left_id))
        })
        .map(|(id, _)| id)
}

fn mark_for(speaker: &str, people: &BTreeMap<String, Value>) -> (String, Option<String>) {
    if speaker == "narrator" {
        return ("NARRATOR".into(), None);
    }
    let person = people.get(speaker);
    let gender = person
        .map(|person| value_text(person.get("gender")))
        .unwrap_or_default();
    let name = person
        .map(|person| value_text(person.get("name")))
        .unwrap_or_default();
    match gender.as_str() {
        "male" => (
            if name.trim().is_empty() {
                "MALE".into()
            } else {
                format!("MALE: {name}")
            },
            None,
        ),
        "female" => (
            if name.trim().is_empty() {
                "FEMALE".into()
            } else {
                format!("FEMALE: {name}")
            },
            None,
        ),
        _ => (
            "NARRATOR".into(),
            Some(format!(
                "speaker {speaker} has gender unspecified; the mark is NARRATOR"
            )),
        ),
    }
}

fn unique_id(base: &str, used: &mut BTreeSet<String>, emitted: bool) -> String {
    let mut candidate = base.chars().take(64).collect::<String>();
    let mut number = 2;
    while used.contains(&candidate)
        || !(if emitted {
            valid_emitted_id(&candidate)
        } else {
            valid_id(&candidate)
        })
    {
        let suffix = if emitted {
            format!("_{number}")
        } else {
            format!("-{number}")
        };
        candidate = format!(
            "{}{}",
            base.chars().take(64 - suffix.len()).collect::<String>(),
            suffix
        );
        number += 1;
    }
    used.insert(candidate.clone());
    candidate
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-'))
}

fn valid_emitted_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.chars().next().is_some_and(|c| c.is_ascii_lowercase())
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn valid_gender(gender: &str) -> bool {
    matches!(gender, "male" | "female" | "unspecified")
}

fn valid_age(age: &str) -> bool {
    matches!(
        age,
        "child" | "teen" | "young_adult" | "adult" | "elderly" | "unspecified"
    )
}

fn valid_conf(conf: &str) -> bool {
    CONFIDENCE_REGEX.is_match(conf)
}

fn version_pair(version: &str) -> Option<(u32, u32)> {
    let (major, minor) = version.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn one_line(text: &str) -> String {
    text.chars()
        .map(|character| {
            if character == '\n'
                || character == '\r'
                || character == '\t'
                || is_control_or_format(character)
            {
                ' '
            } else {
                character
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn nonempty_line(text: &str, default: &str) -> String {
    let text = one_line(text);
    if text.is_empty() {
        default.into()
    } else {
        text
    }
}

fn unspecified() -> String {
    "unspecified".into()
}

fn value_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(value) => value.to_string(),
    }
}

fn is_stress_vowel(character: char) -> bool {
    "аеиоуыэюяАЕИОУЫЭЮЯ".contains(character)
}

fn is_combining_mark(character: char) -> bool {
    matches!(character as u32, 0x0300..=0x036f | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0x20d0..=0x20ff | 0xfe20..=0xfe2f)
}

fn is_control_or_format(character: char) -> bool {
    character.is_control()
        || matches!(character as u32, 0x00ad | 0x0600..=0x0605 | 0x061c | 0x06dd | 0x070f | 0x0890..=0x0891 | 0x08e2 | 0x180e | 0x200b..=0x200f | 0x202a..=0x202e | 0x2060..=0x2064 | 0x2066..=0x206f | 0xfeff | 0xfff9..=0xfffb)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "meais-vxbook-{label}-{}-{}.vxbook",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ))
    }

    #[test]
    fn speaker_slugs_and_aliases_are_stable() {
        assert_eq!(speaker_slug("Илья Воронов"), "ilya-voronov");
        let mut used = BTreeSet::from(["narrator".into()]);
        let speaker = make_character("Илья Воронов", "male", &mut used, "adult", Vec::new(), None);
        assert_eq!(speaker.id, "ilya-voronov");
        let aliased = with_given_aliases(&[speaker]);
        assert_eq!(aliased[0].aliases, vec!["Илья"]);
    }

    #[test]
    fn writer_is_reproducible_and_legacy_marks_align() {
        let first = temp_path("first");
        let second = temp_path("second");
        let mut document = Vxbook::new("Пыль", "ru");
        document.author = "Илья Воронов".into();
        document.created = "2026-10-10T08:00:00Z".into();
        document.synopsis = "Короткий синопсис.".into();
        document.chapters = vec![VxChapter::new(
            "1",
            "Глава",
            vec![
                VxBlock::paragraph("Еще не все сказано, и Илья\u{301} молчит."),
                VxBlock {
                    kind: BlockKind::Paragraph,
                    text: "1. Мы остаёмся.".into(),
                    speaker_id: Some("ilya-voronov".into()),
                    src: Some("auto".into()),
                    conf: None,
                    parts: Vec::new(),
                },
            ],
        )];
        document.speakers = vec![VxSpeaker {
            id: "ilya-voronov".into(),
            role: "character".into(),
            name: "Илья Воронов".into(),
            gender: "male".into(),
            age_group: "adult".into(),
            aliases: Vec::new(),
            voice_hints: None,
        }];
        write_vxbook(&first, &document).expect("first book");
        write_vxbook(&second, &document).expect("second book");
        assert_eq!(
            fs::read(&first).expect("bytes"),
            fs::read(&second).expect("bytes")
        );
        assert!(!validate_vxbook(&first)
            .iter()
            .any(|issue| issue.severity == Severity::Error));
        let (_, members) = read_archive(&first).expect("archive");
        let book = String::from_utf8(members["book.md"].clone()).expect("book text");
        assert!(book.to_lowercase().contains("ещё"));
        assert!(book.contains("1\\. "));
        let (_, marks) = legacy_pair(&first).expect("legacy marks");
        assert!(marks.contains("1. NARRATOR"));
        assert!(marks.contains("2. MALE: Илья Воронов"));
        fs::remove_file(first).expect("cleanup");
        fs::remove_file(second).expect("cleanup");
    }

    #[test]
    fn legacy_text_fixture_packs_and_validates() {
        let path = temp_path("fixture");
        let manifest: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/vxbook/manifest.json"))
                .expect("fixture manifest");
        let members = vec![
            (
                "book.md".into(),
                include_str!("../../tests/fixtures/vxbook/book.md")
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .into_bytes(),
            ),
            (
                "speakers.json".into(),
                include_str!("../../tests/fixtures/vxbook/speakers.json")
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .into_bytes(),
            ),
            (
                "cast.json".into(),
                include_str!("../../tests/fixtures/vxbook/cast.json")
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .into_bytes(),
            ),
            (
                "notes/author.md".into(),
                include_str!("../../tests/fixtures/vxbook/notes/author.md")
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .into_bytes(),
            ),
        ];
        pack_vxbook(&path, &manifest, &members).expect("fixture archive");
        let issues = validate_vxbook(&path);
        assert!(
            issues.iter().all(|issue| issue.severity != Severity::Error),
            "{issues:?}"
        );
        assert!(
            issues
                .iter()
                .all(|issue| issue.severity != Severity::Warning),
            "{issues:?}"
        );
        let (plain, marks) = legacy_pair(&path).expect("legacy output");
        assert!(plain.starts_with("# Глава 1"));
        assert!(plain.contains("Я не боюсь"));
        assert_eq!(
            marks.lines().collect::<Vec<_>>(),
            vec![
                "1. NARRATOR",
                "2. FEMALE: Анна",
                "3. MALE: Пётр",
                "4. FEMALE: Анна",
                "5. NARRATOR",
                "6. NARRATOR",
            ]
        );
        fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn validator_rejects_invalid_gender_and_newer_version() {
        let path = temp_path("broken");
        let mut document = Vxbook::new("Rooms", "en");
        document.created = "2026-10-10T08:00:00Z".into();
        document.chapters = vec![VxChapter::new(
            "ch01",
            "One",
            vec![VxBlock::paragraph("Quiet.")],
        )];
        write_vxbook(&path, &document).expect("book");
        let (mut manifest, members) = read_archive(&path).expect("archive");
        manifest["format_version"] = json!("2.0");
        let entries = members
            .into_iter()
            .filter(|(name, _)| name != "manifest.json" && name != "mimetype")
            .collect::<Vec<_>>();
        pack_vxbook(&path, &manifest, &entries).expect("repack");
        assert!(validate_vxbook(&path)
            .iter()
            .any(|issue| issue.message.contains("newer MEAIS")));
        fs::remove_file(path).expect("cleanup");
    }
}
