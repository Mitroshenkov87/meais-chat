use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::plotweaver::llm_json::{complete_json, GenerationRequest, TextGenerator};
use crate::plotweaver::vxbook::{
    json_depth, pack_vxbook, paragraph_map, read_archive, validate_vxbook, Severity, VxParagraph,
    VxbookIssue, APP_NAME,
};
use crate::{BooksError, Result};

pub const EXTENSION: &str = "sound/1";
pub const SOUND_VERSION: &str = "1.0";
pub const FORMAT_VERSION: &str = "1.1";
const MOODS: &[&str] = &[
    "neutral",
    "calm",
    "warm",
    "joyful",
    "playful",
    "romantic",
    "melancholic",
    "mysterious",
    "tense",
    "ominous",
    "horror",
    "action",
    "triumphant",
];
const KINDS: &[&str] = &["bed", "accent", "transition", "sfx"];
const LAYERS: &[&str] = &["music", "ambience"];
const POSITIONS: &[&str] = &["before", "after", "at_text"];
const BREAKS: &[&str] = &["chapter_start", "scene_break", "chapter_end"];

pub fn defaults() -> Map<String, Value> {
    Map::from_iter([
        ("bed_gain_db".into(), json!(-22)),
        ("accent_gain_db".into(), json!(-18)),
        ("sfx_gain_db".into(), json!(-16)),
        ("transition_gain_db".into(), json!(-16)),
        ("duck_db".into(), json!(8)),
    ])
}

pub fn sound_prompt(paragraphs: &[VxParagraph], locked: &Value) -> String {
    let data = json!({
        "paragraphs": paragraphs.iter().map(|row| json!({
            "index": row.index,
            "chapter": row.chapter,
            "scene_start": row.scene_start,
            "plain": row.plain,
        })).collect::<Vec<_>>(),
        "locked_scenes": locked.get("scenes").cloned().unwrap_or_else(|| json!([])),
        "locked_cues": locked.get("cues").cloned().unwrap_or_else(|| json!([])),
    });
    format!("TASK: sound\nDATA: {data}\n\nReturn one JSON object with keys scenes and cues. This is sound extension v1: every cue is generated from its English prompt. Do not emit an asset or library id. Cover every paragraph with contiguous scenes that never cross a chapter. Start a new scene at each scene_start paragraph. Each scene needs id, chapter, start_paragraph, end_paragraph, mood, intensity, src, and conf. mood is one of: {}. intensity and conf are 0 to 1. Give every scene a music bed (layer music) and put a transition at each chapter start and scene break after the first paragraph. Accents mark important beats. sfx is best effort and must not carry story meaning; prefer a bed or an accent. Say no vocals in every prompt, and no music on sfx. Do not name copyrighted works or real artists. at_text is optional and only a sentence-level hint. Bed length is a hint: the reader loops a 30-60 second segment. Copy locked_scenes and locked_cues unchanged, including their ids and src user. Do not invent inline directives.", MOODS.join(", "))
}

pub fn resolve_vxbook(path: impl AsRef<Path>) -> Result<PathBuf> {
    let path = path.as_ref();
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    for candidate in [path.join("book.vxbook"), path.join("export/book.vxbook")] {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(BooksError::not_found("vxbook", path.display().to_string()))
}

pub async fn add_sound<G: TextGenerator + ?Sized>(
    source: impl AsRef<Path>,
    dest: impl AsRef<Path>,
    generator: &G,
    mirror: bool,
) -> Result<Vec<String>> {
    let source = resolve_vxbook(source)?;
    let dest = dest.as_ref();
    if source == dest {
        return Err(BooksError::invalid_input(
            "sound output",
            "sound markup writes a new file and leaves the original in place",
        ));
    }
    let original = fs::read(&source)
        .map_err(|error| BooksError::io(format!("reading {}", source.display()), error))?;
    let (manifest, members) = read_archive(&source)?;
    let book = members
        .get("book.md")
        .ok_or_else(|| BooksError::InvalidState("vxbook is missing book.md".into()))?;
    let text = String::from_utf8(book.clone())
        .map_err(|error| BooksError::parse("book.md", error.to_string()))?;
    let paragraphs = paragraph_map(&text);
    let previous = members
        .get("sound.json")
        .and_then(|bytes| serde_json::from_slice::<Value>(bytes).ok());
    let locked = locked(previous.as_ref());
    let proposed = complete_json(
        generator,
        GenerationRequest::new(
            vec![meais_chat_engine::client::ChatRequestMessage::new(
                meais_chat_engine::client::ChatRole::User,
                sound_prompt(&paragraphs, &locked),
            )],
            0.2,
            4096,
        )
        .json(),
    )
    .await?;
    let (document, mut warnings) =
        assemble(&paragraphs, &Value::Object(proposed), previous.as_ref());
    let updated_book = if mirror {
        with_mirrors(&text, document.get("cues")).into_bytes()
    } else {
        book.clone()
    };
    let (updated_manifest, packed) = pack_members(
        &manifest,
        &members,
        updated_book,
        &document,
        &original,
        source
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("book.vxbook"),
        &mut warnings,
    );
    pack_vxbook(dest, &updated_manifest, &packed)?;
    let after = fs::read(&source)
        .map_err(|error| BooksError::io(format!("reading {}", source.display()), error))?;
    if after != original {
        let _ = fs::remove_file(dest);
        return Err(BooksError::InvalidState(
            "sound markup must leave the original file unchanged".into(),
        ));
    }
    let issues = validate_vxbook(dest);
    let errors = issues
        .iter()
        .filter(|issue| issue.severity == Severity::Error)
        .map(|issue| issue.message.clone())
        .collect::<Vec<_>>();
    if !errors.is_empty() {
        let _ = fs::remove_file(dest);
        return Err(BooksError::InvalidState(format!(
            "sound markup failed validation:\n{}",
            errors.join("\n")
        )));
    }
    warnings.extend(
        issues
            .into_iter()
            .filter(|issue| issue.severity == Severity::Warning)
            .map(|issue| issue.message),
    );
    Ok(warnings)
}

pub fn assemble(
    paragraphs: &[VxParagraph],
    proposed: &Value,
    previous: Option<&Value>,
) -> (Value, Vec<String>) {
    let locked_scenes = locked_rows(previous, "scenes");
    let locked_cues = locked_rows(previous, "cues");
    let scenes = merge_scenes(
        paragraphs,
        mapping_list(proposed.get("scenes")),
        locked_scenes,
    );
    let mut cues = merge_cues(paragraphs, mapping_list(proposed.get("cues")), locked_cues);
    ensure_beds(paragraphs, &scenes, &mut cues);
    ensure_transitions(paragraphs, &scenes, &mut cues);
    cues.sort_by_key(cue_sort);
    (
        json!({
            "extension": EXTENSION,
            "version": SOUND_VERSION,
            "defaults": defaults(),
            "scenes": scenes,
            "cues": cues,
        }),
        Vec::new(),
    )
}

pub(crate) fn check_sound(
    manifest: &Value,
    members: &BTreeMap<String, Vec<u8>>,
    paragraphs: &[VxParagraph],
) -> Vec<VxbookIssue> {
    let mut issues = Vec::new();
    let has_sound = members.contains_key("sound.json");
    let extensions = manifest.get("extensions").and_then(Value::as_array);
    let declared =
        extensions.is_some_and(|items| items.iter().any(|item| item.as_str() == Some(EXTENSION)));
    if !has_sound && !declared && !members.contains_key("sound-cast.json") {
        return issues;
    }
    let version = manifest
        .get("format_version")
        .and_then(Value::as_str)
        .and_then(version_pair);
    if version.is_none_or(|version| version < (1, 1)) {
        error(
            &mut issues,
            "sound extension v1 requires format_version 1.1",
        );
    }
    if extensions.is_some_and(|items| {
        items
            .iter()
            .filter(|item| item.as_str() == Some(EXTENSION))
            .count()
            > 1
    }) {
        error(&mut issues, "extensions lists sound/1 more than once");
    }
    if declared != has_sound {
        error(
            &mut issues,
            "extensions lists sound/1 exactly when sound.json exists",
        );
    }
    if members.contains_key("sound-cast.json") && !has_sound {
        error(&mut issues, "sound-cast.json requires sound.json");
    }
    let Some(sound) = members.get("sound.json") else {
        return issues;
    };
    let Some(document) = load_object(sound, "sound.json", &mut issues) else {
        return issues;
    };
    if document.get("extension").and_then(Value::as_str) != Some(EXTENSION) {
        error(&mut issues, "sound.json extension must be \"sound/1\"");
    }
    if document
        .get("version")
        .and_then(Value::as_str)
        .and_then(version_pair)
        .is_none_or(|version| version.0 != 1)
    {
        error(&mut issues, "sound.json version is not supported");
        return issues;
    }
    check_defaults(document.get("defaults"), &mut issues);
    check_scenes(document.get("scenes"), paragraphs, &mut issues);
    let cues = check_cues(document.get("cues"), paragraphs, &mut issues);
    check_layers(&cues, paragraphs, &mut issues);
    check_mirrors(paragraphs, &cues, &mut issues);
    if let Some(cast) = members.get("sound-cast.json") {
        check_cast(cast, &cues, &mut issues);
    }
    issues
}

fn check_defaults(value: Option<&Value>, issues: &mut Vec<VxbookIssue>) {
    let Some(value) = value else { return };
    let Some(value) = value.as_object() else {
        error(issues, "defaults must be an object");
        return;
    };
    for (key, low, high) in [
        ("bed_gain_db", -60.0, 0.0),
        ("accent_gain_db", -60.0, 0.0),
        ("sfx_gain_db", -60.0, 0.0),
        ("transition_gain_db", -60.0, 0.0),
        ("duck_db", 0.0, 30.0),
    ] {
        if value
            .get(key)
            .is_some_and(|value| !in_range(value, low, high))
        {
            error(issues, format!("defaults.{key} is outside {low}..{high}"));
        }
    }
}

fn check_scenes(value: Option<&Value>, paragraphs: &[VxParagraph], issues: &mut Vec<VxbookIssue>) {
    let Some(rows) = value
        .and_then(Value::as_array)
        .filter(|rows| !rows.is_empty())
    else {
        error(issues, "scenes must cover the book");
        return;
    };
    let mut scenes = Vec::new();
    let mut seen = BTreeSet::new();
    for item in rows.iter().filter_map(Value::as_object) {
        let id = text(item.get("id"));
        if !valid_id(&id) || !seen.insert(id.clone()) {
            error(issues, "scene id is missing, duplicate, or not the grammar");
            continue;
        }
        check_mood(item.get("mood"), &format!("scene {id}"), true, issues);
        check_unit(
            item.get("intensity"),
            &format!("scene {id} intensity"),
            true,
            issues,
        );
        check_provenance(item, &format!("scene {id}"), issues);
        let start = as_usize(item.get("start_paragraph"));
        let end = as_usize(item.get("end_paragraph"));
        if start < 1 || end < start || end > paragraphs.len() {
            error(issues, format!("scene {id} range is outside the book"));
            continue;
        }
        let chapters = paragraphs[start - 1..end]
            .iter()
            .map(|row| row.chapter.as_str())
            .collect::<BTreeSet<_>>();
        if chapters.len() != 1
            || item
                .get("chapter")
                .and_then(Value::as_str)
                .is_some_and(|chapter| !chapters.contains(chapter))
        {
            error(issues, format!("scene {id} must stay inside one chapter"));
        }
        scenes.push(item);
    }
    scenes.sort_by_key(|scene| as_usize(scene.get("start_paragraph")));
    let mut expect = 1;
    for scene in &scenes {
        if as_usize(scene.get("start_paragraph")) != expect {
            error(issues, "scenes must be contiguous and non-overlapping");
            break;
        }
        expect = as_usize(scene.get("end_paragraph")) + 1;
    }
    if expect != paragraphs.len() + 1 {
        error(issues, "scenes must cover every paragraph");
    }
    let starts = scenes
        .iter()
        .map(|scene| as_usize(scene.get("start_paragraph")))
        .collect::<BTreeSet<_>>();
    for row in paragraphs.iter().filter(|row| row.scene_start) {
        if !starts.contains(&row.index) {
            error(
                issues,
                format!("a scene must start at paragraph {}", row.index),
            );
        }
    }
}

fn check_cues(
    value: Option<&Value>,
    paragraphs: &[VxParagraph],
    issues: &mut Vec<VxbookIssue>,
) -> Vec<Map<String, Value>> {
    let Some(rows) = value.and_then(Value::as_array) else {
        error(issues, "cues must be an array");
        return Vec::new();
    };
    let mut cues = Vec::new();
    let mut seen = BTreeSet::new();
    let cyrillic = Regex::new(r"[А-Яа-яЁё]").expect("Cyrillic expression");
    for item in rows.iter().filter_map(Value::as_object) {
        let id = text(item.get("id"));
        let kind = text(item.get("kind"));
        if !valid_id(&id) || !seen.insert(id.clone()) {
            error(issues, "cue id is missing, duplicate, or not the grammar");
            continue;
        }
        if !KINDS.contains(&kind.as_str()) {
            error(issues, format!("cue {id} kind is not known"));
            continue;
        }
        let prompt = text(item.get("prompt"));
        if prompt.trim().is_empty() || prompt.chars().count() > 300 {
            error(
                issues,
                format!("cue {id} needs an English prompt of at most 300 characters"),
            );
        } else if cyrillic.is_match(&prompt) {
            error(issues, format!("cue {id} prompt must be English"));
        }
        check_mood(item.get("mood"), &format!("cue {id}"), false, issues);
        check_unit(
            item.get("intensity"),
            &format!("cue {id} intensity"),
            false,
            issues,
        );
        check_unit(item.get("conf"), &format!("cue {id} conf"), false, issues);
        check_provenance(item, &format!("cue {id}"), issues);
        let start = as_usize(item.get("start_paragraph"));
        if start < 1 || start > paragraphs.len() {
            error(
                issues,
                format!("cue {id} start_paragraph is outside the book"),
            );
            continue;
        }
        if kind == "bed" {
            check_bed(item, &id, start, paragraphs, issues);
        } else {
            check_oneshot(item, &id, &paragraphs[start - 1], issues);
        }
        check_anchor(item, &id, &paragraphs[start - 1], issues);
        cues.push(item.clone());
    }
    cues
}

fn check_bed(
    item: &Map<String, Value>,
    id: &str,
    start: usize,
    paragraphs: &[VxParagraph],
    issues: &mut Vec<VxbookIssue>,
) {
    if !item
        .get("layer")
        .and_then(Value::as_str)
        .is_some_and(|layer| LAYERS.contains(&layer))
    {
        error(issues, format!("cue {id} layer must be music or ambience"));
    }
    let end = as_usize(item.get("end_paragraph"));
    if end < start || end > paragraphs.len() {
        error(issues, format!("cue {id} end_paragraph is outside the bed"));
        return;
    }
    if paragraphs[start - 1].chapter != paragraphs[end - 1].chapter {
        error(issues, format!("cue {id} must stay inside one chapter"));
    }
    if item
        .get("end_para_fp")
        .and_then(Value::as_str)
        .is_some_and(|found| found != fingerprint(&paragraphs[end - 1].raw_line))
    {
        warning(
            issues,
            format!("cue {id} end_para_fp does not match paragraph {end}"),
        );
    }
    check_span_numbers(item, id, issues);
}

fn check_oneshot(
    item: &Map<String, Value>,
    id: &str,
    paragraph: &VxParagraph,
    issues: &mut Vec<VxbookIssue>,
) {
    let position = text(item.get("position"));
    if !POSITIONS.contains(&position.as_str()) {
        error(
            issues,
            format!("cue {id} position must be before, after, or at_text"),
        );
        return;
    }
    if position == "at_text" {
        let snippet = text(item.get("at_text"));
        if !(3..=60).contains(&snippet.chars().count()) || !paragraph.plain.contains(&snippet) {
            error(issues, format!("cue {id} at_text is not in the paragraph"));
        }
    }
    if item.get("kind").and_then(Value::as_str) == Some("transition")
        && !item
            .get("at")
            .and_then(Value::as_str)
            .is_some_and(|at| BREAKS.contains(&at))
    {
        error(
            issues,
            format!("cue {id} at must be chapter_start, scene_break, or chapter_end"),
        );
    }
    check_span_numbers(item, id, issues);
}

fn check_span_numbers(item: &Map<String, Value>, id: &str, issues: &mut Vec<VxbookIssue>) {
    for (key, low, high) in [
        ("gain_db", -60.0, 0.0),
        ("duck_db", 0.0, 30.0),
        ("fade_in_ms", 0.0, 600_000.0),
        ("fade_out_ms", 0.0, 600_000.0),
        ("crossfade_ms", 0.0, 600_000.0),
    ] {
        if item
            .get(key)
            .is_some_and(|value| !in_range(value, low, high))
        {
            error(issues, format!("cue {id} {key} is outside {low}..{high}"));
        }
    }
    if item.get("loop").is_some_and(|value| !value.is_boolean()) {
        error(issues, format!("cue {id} loop must be true or false"));
    }
    if let Some(music) = item.get("music") {
        if !music.is_object() {
            error(issues, format!("cue {id} music must be an object"));
        } else if music
            .get("tempo")
            .and_then(Value::as_str)
            .is_some_and(|tempo| !["slow", "medium", "fast"].contains(&tempo))
        {
            error(
                issues,
                format!("cue {id} tempo must be slow, medium, or fast"),
            );
        }
    }
}

fn check_anchor(
    item: &Map<String, Value>,
    id: &str,
    paragraph: &VxParagraph,
    issues: &mut Vec<VxbookIssue>,
) {
    if item
        .get("chapter")
        .and_then(Value::as_str)
        .is_some_and(|chapter| chapter != paragraph.chapter)
    {
        warning(issues, format!("cue {id} chapter does not match paragraph"));
    }
    if item
        .get("para_fp")
        .and_then(Value::as_str)
        .is_some_and(|found| found != fingerprint(&paragraph.raw_line))
    {
        warning(
            issues,
            format!("cue {id} para_fp does not match the paragraph"),
        );
    }
}

fn check_layers(
    cues: &[Map<String, Value>],
    paragraphs: &[VxParagraph],
    issues: &mut Vec<VxbookIssue>,
) {
    if cues.len() > 5000 {
        error(issues, "a book has at most 5000 cues");
    }
    let mut per_chapter = BTreeMap::<&str, usize>::new();
    for cue in cues {
        let start = as_usize(cue.get("start_paragraph"));
        if (1..=paragraphs.len()).contains(&start) {
            *per_chapter
                .entry(&paragraphs[start - 1].chapter)
                .or_insert(0) += 1;
        }
    }
    for index in 1..=paragraphs.len() {
        let mut music = 0;
        let mut ambience = 0;
        let mut shots = Vec::new();
        for cue in cues {
            let start = as_usize(cue.get("start_paragraph"));
            if cue.get("kind").and_then(Value::as_str) == Some("bed") {
                let end = as_usize(cue.get("end_paragraph"));
                if start <= index && index <= end {
                    match cue.get("layer").and_then(Value::as_str) {
                        Some("music") => music += 1,
                        Some("ambience") => ambience += 1,
                        _ => {}
                    }
                }
            } else if start == index {
                if let Some(position) = cue.get("position").and_then(Value::as_str) {
                    shots.push(position);
                }
            }
        }
        if music > 1 || ambience > 1 {
            error(
                issues,
                format!("paragraph {index} has more than one bed on a layer"),
            );
            return;
        }
        let unique = shots.iter().collect::<BTreeSet<_>>().len();
        if shots.len() > 2 || unique != shots.len() {
            error(issues, format!("paragraph {index} has too many one-shots"));
            return;
        }
    }
    let mut transitions = BTreeSet::new();
    for cue in cues
        .iter()
        .filter(|cue| cue.get("kind").and_then(Value::as_str) == Some("transition"))
    {
        if !transitions.insert((text(cue.get("at")), as_usize(cue.get("start_paragraph")))) {
            error(issues, "a break has more than one transition");
            return;
        }
    }
    if per_chapter.values().any(|count| *count > 200) {
        error(issues, "a chapter has more than 200 cues");
    }
}

fn check_mirrors(
    paragraphs: &[VxParagraph],
    cues: &[Map<String, Value>],
    issues: &mut Vec<VxbookIssue>,
) {
    let by_id = cues
        .iter()
        .map(|cue| (text(cue.get("id")), cue))
        .collect::<HashMap<_, _>>();
    for row in paragraphs {
        for cue_id in &row.mirrors {
            if by_id
                .get(cue_id)
                .is_none_or(|cue| as_usize(cue.get("start_paragraph")) != row.index)
            {
                warning(
                    issues,
                    format!(
                        "vx:sound {cue_id} does not match a cue at paragraph {}",
                        row.index
                    ),
                );
            }
        }
    }
}

fn check_cast(data: &[u8], cues: &[Map<String, Value>], issues: &mut Vec<VxbookIssue>) {
    let Some(document) = load_object(data, "sound-cast.json", issues) else {
        return;
    };
    if document
        .get("version")
        .and_then(Value::as_str)
        .and_then(version_pair)
        .is_none_or(|version| version.0 != 1)
    {
        error(issues, "sound-cast.json version is not supported");
    }
    if document
        .get("enabled")
        .is_some_and(|value| !value.is_boolean())
    {
        error(issues, "sound-cast enabled must be true or false");
    }
    if document
        .get("master_gain_db")
        .is_some_and(|value| !in_range(value, -60.0, 6.0))
    {
        error(issues, "sound-cast master_gain_db must be from -60 to 6");
    }
    let Some(overrides) = document.get("cues").and_then(Value::as_object) else {
        error(issues, "sound-cast cues must be an object");
        return;
    };
    let cue_ids = cues
        .iter()
        .map(|cue| text(cue.get("id")))
        .collect::<BTreeSet<_>>();
    for (key, value) in overrides {
        if !cue_ids.contains(key) {
            error(issues, format!("sound-cast key {key} is not a cue id"));
            continue;
        }
        if !value.is_object() {
            error(issues, format!("sound-cast entry {key} must be an object"));
            continue;
        }
        if value
            .get("gain_db")
            .is_some_and(|gain| !in_range(gain, -60.0, 6.0))
        {
            error(
                issues,
                format!("sound-cast {key} gain_db must be from -60 to 6"),
            );
        }
        if value
            .get("disabled")
            .is_some_and(|disabled| !disabled.is_boolean())
        {
            error(
                issues,
                format!("sound-cast {key} disabled must be true or false"),
            );
        }
        if value
            .get("prompt")
            .and_then(Value::as_str)
            .is_some_and(|prompt| prompt.chars().count() > 300)
        {
            error(
                issues,
                format!("sound-cast {key} prompt must be at most 300 characters"),
            );
        }
    }
}

fn merge_scenes(
    paragraphs: &[VxParagraph],
    proposed: Vec<Map<String, Value>>,
    locked: Vec<Map<String, Value>>,
) -> Vec<Value> {
    let mut occupied = BTreeSet::new();
    let mut scenes = locked.clone();
    let mut used = locked
        .iter()
        .map(|item| text(item.get("id")))
        .collect::<BTreeSet<_>>();
    for item in &locked {
        for index in as_usize(item.get("start_paragraph"))..=as_usize(item.get("end_paragraph")) {
            occupied.insert(index);
        }
    }
    for item in proposed {
        if used.contains(&text(item.get("id"))) {
            continue;
        }
        let start = as_usize(item.get("start_paragraph"));
        let end = as_usize(item.get("end_paragraph"));
        if !range_free(paragraphs, &occupied, start, end) {
            continue;
        }
        if let Some(scene) = normalize_scene(&item, paragraphs, &used) {
            used.insert(text(scene.get("id")));
            for index in start..=end {
                occupied.insert(index);
            }
            scenes.push(scene);
        }
    }
    for (start, end) in gaps(paragraphs, &occupied) {
        let scene = fresh_scene(start, end, paragraphs, &used);
        used.insert(text(scene.get("id")));
        scenes.push(scene);
    }
    scenes.sort_by_key(|scene| as_usize(scene.get("start_paragraph")));
    scenes.into_iter().map(Value::Object).collect()
}

fn range_free(
    paragraphs: &[VxParagraph],
    occupied: &BTreeSet<usize>,
    start: usize,
    end: usize,
) -> bool {
    if start < 1 || end < start || end > paragraphs.len() {
        return false;
    }
    if (start..=end).any(|index| occupied.contains(&index)) {
        return false;
    }
    if paragraphs[start - 1..end]
        .iter()
        .any(|row| row.index > start && row.scene_start)
    {
        return false;
    }
    paragraphs[start - 1..end]
        .iter()
        .map(|row| &row.chapter)
        .collect::<BTreeSet<_>>()
        .len()
        == 1
}

fn normalize_scene(
    item: &Map<String, Value>,
    paragraphs: &[VxParagraph],
    used: &BTreeSet<String>,
) -> Option<Map<String, Value>> {
    let start = as_usize(item.get("start_paragraph"));
    let end = as_usize(item.get("end_paragraph"));
    if !range_free(paragraphs, &BTreeSet::new(), start, end) {
        return None;
    }
    let mut scene = Map::from_iter([
        (
            "id".into(),
            json!(fresh_id(&text(item.get("id")), "s", used)),
        ),
        ("chapter".into(), json!(paragraphs[start - 1].chapter)),
        ("start_paragraph".into(), json!(start)),
        ("end_paragraph".into(), json!(end)),
        (
            "mood".into(),
            json!(item
                .get("mood")
                .and_then(Value::as_str)
                .filter(|mood| MOODS.contains(mood))
                .unwrap_or("neutral")),
        ),
        (
            "intensity".into(),
            item.get("intensity")
                .filter(|value| in_unit(value))
                .cloned()
                .unwrap_or(json!(0.4)),
        ),
        ("src".into(), json!("auto")),
        (
            "conf".into(),
            item.get("conf")
                .filter(|value| in_unit(value))
                .cloned()
                .unwrap_or(json!(0.75)),
        ),
    ]);
    if let Some(hint) = item
        .get("hint")
        .and_then(Value::as_str)
        .filter(|hint| !hint.trim().is_empty())
    {
        scene.insert(
            "hint".into(),
            json!(hint.trim().chars().take(200).collect::<String>()),
        );
    }
    Some(scene)
}

fn fresh_scene(
    start: usize,
    end: usize,
    paragraphs: &[VxParagraph],
    used: &BTreeSet<String>,
) -> Map<String, Value> {
    Map::from_iter([
        ("id".into(), json!(fresh_id("", "s", used))),
        ("chapter".into(), json!(paragraphs[start - 1].chapter)),
        ("start_paragraph".into(), json!(start)),
        ("end_paragraph".into(), json!(end)),
        ("mood".into(), json!("neutral")),
        ("intensity".into(), json!(0.3)),
        ("src".into(), json!("auto")),
        ("conf".into(), json!(0.5)),
    ])
}

fn gaps(paragraphs: &[VxParagraph], occupied: &BTreeSet<usize>) -> Vec<(usize, usize)> {
    let mut gaps = Vec::new();
    let mut start = None;
    for row in paragraphs {
        if occupied.contains(&row.index) {
            if let Some(start) = start.take() {
                gaps.push((start, row.index - 1));
            }
            continue;
        }
        if start.is_none() || row.scene_start {
            if let Some(previous) = start.replace(row.index) {
                gaps.push((previous, row.index - 1));
            }
        }
    }
    if let (Some(start), Some(last)) = (start, paragraphs.last()) {
        gaps.push((start, last.index));
    }
    gaps
}

fn merge_cues(
    paragraphs: &[VxParagraph],
    proposed: Vec<Map<String, Value>>,
    locked: Vec<Map<String, Value>>,
) -> Vec<Value> {
    let mut cues = locked.into_iter().map(Value::Object).collect::<Vec<_>>();
    let mut used = cues
        .iter()
        .map(|cue| text(cue.get("id")))
        .collect::<BTreeSet<_>>();
    let mut proposed = proposed;
    proposed.sort_by(|left, right| {
        confidence(right)
            .total_cmp(&confidence(left))
            .then_with(|| text(left.get("id")).cmp(&text(right.get("id"))))
    });
    for item in proposed {
        if used.contains(&text(item.get("id")))
            || item.get("src").and_then(Value::as_str) == Some("user")
        {
            continue;
        }
        let Some(cue) = normalize_cue(&item, paragraphs, &used) else {
            continue;
        };
        let mut trial = cues.clone();
        trial.push(Value::Object(cue.clone()));
        if !fits(&trial, paragraphs) {
            continue;
        }
        used.insert(text(cue.get("id")));
        cues.push(Value::Object(cue));
    }
    cues
}

fn normalize_cue(
    item: &Map<String, Value>,
    paragraphs: &[VxParagraph],
    used: &BTreeSet<String>,
) -> Option<Map<String, Value>> {
    let kind = text(item.get("kind"));
    if !KINDS.contains(&kind.as_str()) {
        return None;
    }
    let start = as_usize(item.get("start_paragraph"));
    if start < 1 || start > paragraphs.len() {
        return None;
    }
    let prompt = text(item.get("prompt"));
    if Regex::new(r"[А-Яа-яЁё]")
        .expect("Cyrillic expression")
        .is_match(&prompt)
    {
        return None;
    }
    let prompt = fit_prompt(
        &prompt,
        if kind == "sfx" {
            "no music"
        } else {
            "no vocals"
        },
    );
    if prompt.is_empty() {
        return None;
    }
    let paragraph = &paragraphs[start - 1];
    let default_gain = match kind.as_str() {
        "bed" => -22,
        "accent" => -18,
        "sfx" | "transition" => -16,
        _ => -16,
    };
    let mut cue = Map::from_iter([
        (
            "id".into(),
            json!(fresh_id(&text(item.get("id")), "c", used)),
        ),
        ("kind".into(), json!(kind)),
        ("prompt".into(), json!(prompt)),
        ("start_paragraph".into(), json!(start)),
        ("chapter".into(), json!(paragraph.chapter)),
        ("para_fp".into(), json!(fingerprint(&paragraph.raw_line))),
        ("src".into(), json!("auto")),
        (
            "conf".into(),
            item.get("conf")
                .filter(|value| in_unit(value))
                .cloned()
                .unwrap_or(json!(0.75)),
        ),
        (
            "gain_db".into(),
            item.get("gain_db")
                .filter(|value| in_range(value, -60.0, 0.0))
                .cloned()
                .unwrap_or(json!(default_gain)),
        ),
    ]);
    if let Some(mood) = item
        .get("mood")
        .and_then(Value::as_str)
        .filter(|mood| MOODS.contains(mood))
    {
        cue.insert("mood".into(), json!(mood));
    }
    if let Some(intensity) = item.get("intensity").filter(|value| in_unit(value)) {
        cue.insert("intensity".into(), intensity.clone());
    }
    if kind == "bed" {
        let end = as_usize(item.get("end_paragraph"));
        if end < start || end > paragraphs.len() || paragraphs[end - 1].chapter != paragraph.chapter
        {
            return None;
        }
        cue.insert(
            "layer".into(),
            json!(item
                .get("layer")
                .and_then(Value::as_str)
                .filter(|layer| LAYERS.contains(layer))
                .unwrap_or("music")),
        );
        cue.insert("end_paragraph".into(), json!(end));
        cue.insert(
            "end_para_fp".into(),
            json!(fingerprint(&paragraphs[end - 1].raw_line)),
        );
        cue.insert("loop".into(), json!(true));
        cue.insert(
            "duck_db".into(),
            item.get("duck_db")
                .filter(|value| in_range(value, 0.0, 30.0))
                .cloned()
                .unwrap_or(json!(8)),
        );
        cue.insert("fade_in_ms".into(), json!(2000));
        cue.insert("fade_out_ms".into(), json!(3000));
        cue.insert("crossfade_ms".into(), json!(2000));
        return Some(cue);
    }
    cue.insert(
        "position".into(),
        json!(item
            .get("position")
            .and_then(Value::as_str)
            .filter(|position| POSITIONS.contains(position))
            .unwrap_or("before")),
    );
    if kind == "transition" {
        cue.insert(
            "at".into(),
            json!(item
                .get("at")
                .and_then(Value::as_str)
                .filter(|at| BREAKS.contains(at))
                .unwrap_or("scene_break")),
        );
    }
    if cue.get("position").and_then(Value::as_str) == Some("at_text") {
        let snippet = text(item.get("at_text"));
        if (3..=60).contains(&snippet.chars().count()) && paragraph.plain.contains(&snippet) {
            cue.insert("at_text".into(), json!(snippet));
        } else {
            cue.insert("position".into(), json!("before"));
        }
    }
    Some(cue)
}

fn ensure_beds(paragraphs: &[VxParagraph], scenes: &[Value], cues: &mut Vec<Value>) {
    for scene in scenes {
        let start = as_usize(scene.get("start_paragraph"));
        let end = as_usize(scene.get("end_paragraph"));
        let mut run = None;
        for index in start..=end {
            let covered = bed_covers(cues, index, "music");
            if !covered && run.is_none() {
                run = Some(index);
            } else if covered {
                if let Some(run_start) = run.take() {
                    add_bed(cues, paragraphs, scene, run_start, index - 1);
                }
            }
        }
        if let Some(run_start) = run {
            add_bed(cues, paragraphs, scene, run_start, end);
        }
    }
}

fn add_bed(
    cues: &mut Vec<Value>,
    paragraphs: &[VxParagraph],
    scene: &Value,
    start: usize,
    end: usize,
) {
    let used = cues
        .iter()
        .map(|cue| text(cue.get("id")))
        .collect::<BTreeSet<_>>();
    let mood = scene
        .get("mood")
        .and_then(Value::as_str)
        .filter(|mood| MOODS.contains(mood))
        .unwrap_or("neutral");
    let item = json!({
        "id": format!("bed-{start}"), "kind": "bed", "layer": "music",
        "prompt": format!("soft {mood} ambient music bed, no percussion, no vocals"),
        "mood": mood, "intensity": scene.get("intensity").cloned().unwrap_or(json!(0.3)),
        "start_paragraph": start, "end_paragraph": end, "src": "auto", "conf": 0.55
    });
    if let Some(cue) = normalize_cue(item.as_object().expect("bed object"), paragraphs, &used) {
        let mut trial = cues.clone();
        trial.push(Value::Object(cue.clone()));
        if fits(&trial, paragraphs) {
            cues.push(Value::Object(cue));
        }
    }
}

fn ensure_transitions(paragraphs: &[VxParagraph], scenes: &[Value], cues: &mut Vec<Value>) {
    let mut firsts = BTreeMap::new();
    for row in paragraphs {
        firsts.entry(row.chapter.clone()).or_insert(row.index);
    }
    for scene in scenes {
        let start = as_usize(scene.get("start_paragraph"));
        if start <= 1
            || cues.iter().any(|cue| {
                cue.get("kind").and_then(Value::as_str) == Some("transition")
                    && as_usize(cue.get("start_paragraph")) == start
            })
        {
            continue;
        }
        let chapter = text(scene.get("chapter"));
        let at = if firsts.get(&chapter) == Some(&start) {
            "chapter_start"
        } else {
            "scene_break"
        };
        let used = cues
            .iter()
            .map(|cue| text(cue.get("id")))
            .collect::<BTreeSet<_>>();
        let item = json!({
            "id": format!("tr-{start}"), "kind": "transition", "at": at,
            "prompt": "short warm musical cadence for a scene change, no vocals",
            "mood": scene.get("mood").cloned().unwrap_or(json!("neutral")), "intensity": 0.3,
            "start_paragraph": start, "position": "before", "src": "auto", "conf": 0.6
        });
        if let Some(cue) = normalize_cue(
            item.as_object().expect("transition object"),
            paragraphs,
            &used,
        ) {
            let mut trial = cues.clone();
            trial.push(Value::Object(cue.clone()));
            if fits(&trial, paragraphs) {
                cues.push(Value::Object(cue));
            }
        }
    }
}

fn fits(cues: &[Value], paragraphs: &[VxParagraph]) -> bool {
    let objects = cues
        .iter()
        .filter_map(Value::as_object)
        .cloned()
        .collect::<Vec<_>>();
    let mut issues = Vec::new();
    check_layers(&objects, paragraphs, &mut issues);
    !issues.iter().any(|issue| issue.severity == Severity::Error)
}

fn bed_covers(cues: &[Value], index: usize, layer: &str) -> bool {
    cues.iter().any(|cue| {
        cue.get("kind").and_then(Value::as_str) == Some("bed")
            && cue.get("layer").and_then(Value::as_str) == Some(layer)
            && as_usize(cue.get("start_paragraph")) <= index
            && index <= as_usize(cue.get("end_paragraph"))
    })
}

fn cue_sort(cue: &Value) -> (usize, usize, String) {
    let kind = text(cue.get("kind"));
    let rank = match kind.as_str() {
        "bed" => 0,
        "transition" => 1,
        "accent" => 2,
        "sfx" => 3,
        _ => 9,
    };
    (
        as_usize(cue.get("start_paragraph")),
        rank,
        text(cue.get("id")),
    )
}

fn fresh_id(preferred: &str, prefix: &str, used: &BTreeSet<String>) -> String {
    if valid_id(preferred) && !used.contains(preferred) {
        return preferred.into();
    }
    for number in 1.. {
        let candidate = format!("{prefix}{number}");
        if !used.contains(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

fn with_mirrors(text: &str, cues: Option<&Value>) -> String {
    let mut wanted = BTreeMap::<usize, Vec<String>>::new();
    for cue in cues.and_then(Value::as_array).into_iter().flatten() {
        let start = as_usize(cue.get("start_paragraph"));
        let id = text_value(cue.get("id"));
        if start > 0 && !id.is_empty() {
            wanted.entry(start).or_default().push(id);
        }
    }
    let blocks = text
        .trim_end_matches('\n')
        .split("\n\n")
        .collect::<Vec<_>>();
    let mut paragraph = 0;
    let mut rebuilt = Vec::new();
    for block in blocks {
        let lines = block.lines().collect::<Vec<_>>();
        let split = lines
            .iter()
            .take_while(|line| line.starts_with("<!-- vx:"))
            .count();
        let directives = &lines[..split];
        let body = &lines[split..];
        if directives
            .iter()
            .any(|line| line.starts_with("<!-- vx:chapter "))
            || body == ["* * *"]
            || (directives.is_empty() && body.first().is_some_and(|line| line.starts_with("## ")))
            || body.is_empty()
        {
            rebuilt.push(block.to_owned());
            continue;
        }
        paragraph += 1;
        let mut sound = directives
            .iter()
            .filter(|line| line.starts_with("<!-- vx:sound "))
            .map(|line| (*line).to_owned())
            .collect::<Vec<_>>();
        let other = directives
            .iter()
            .filter(|line| !line.starts_with("<!-- vx:sound "));
        for cue_id in wanted.get(&paragraph).into_iter().flatten() {
            let line = format!("<!-- vx:sound cue=\"{cue_id}\" -->");
            if !sound.contains(&line) {
                sound.push(line);
            }
        }
        let mut lines = sound;
        lines.extend(other.map(|line| (*line).to_owned()));
        lines.extend(body.iter().map(|line| (*line).to_owned()));
        rebuilt.push(lines.join("\n"));
    }
    rebuilt.join("\n\n") + "\n"
}

fn pack_members(
    manifest: &Value,
    members: &BTreeMap<String, Vec<u8>>,
    book: Vec<u8>,
    document: &Value,
    original: &[u8],
    filename: &str,
    warnings: &mut Vec<String>,
) -> (Value, Vec<(String, Vec<u8>)>) {
    let speakers = members
        .get("speakers.json")
        .and_then(|bytes| serde_json::from_slice::<Value>(bytes).ok())
        .map(|mut speakers| {
            speakers["format_version"] = json!(FORMAT_VERSION);
            let mut bytes = serde_json::to_vec_pretty(&speakers).expect("speakers serialize");
            bytes.push(b'\n');
            bytes
        })
        .unwrap_or_else(|| members.get("speakers.json").cloned().unwrap_or_default());
    let mut sound = serde_json::to_vec_pretty(document).expect("sound document serializes");
    sound.push(b'\n');
    let cue_ids = document
        .get("cues")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|cue| text(cue.get("id")))
        .collect::<BTreeSet<_>>();
    let cast = prune_cast(members.get("sound-cast.json"), &cue_ids, warnings);
    let mut chapters = manifest
        .get("chapters")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if Some(&book) != members.get("book.md") {
        if let Ok(text) = String::from_utf8(book.clone()) {
            for chapter in &mut chapters {
                let needle = format!(
                    "<!-- vx:chapter id=\"{}\" -->",
                    text_value(chapter.get("id"))
                );
                if let Some(offset) = text.find(&needle) {
                    chapter["offset"] = json!(offset);
                }
            }
        }
    }
    let mut extensions = manifest
        .get("extensions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if !extensions.iter().any(|name| name == EXTENSION) {
        extensions.push(EXTENSION.into());
    }
    extensions.dedup();
    let updated = json!({
        "format_version": FORMAT_VERSION,
        "title": manifest.get("title").and_then(Value::as_str).unwrap_or("Untitled"),
        "author": manifest.get("author").and_then(Value::as_str).unwrap_or(""),
        "language": manifest.get("language").and_then(Value::as_str).unwrap_or("ru"),
        "created_by": manifest.get("created_by").cloned().unwrap_or_else(|| json!({"app": APP_NAME, "version": env!("CARGO_PKG_VERSION")})),
        "generator": {"app": APP_NAME, "version": env!("CARGO_PKG_VERSION")},
        "created": manifest.get("created").and_then(Value::as_str).unwrap_or(""),
        "source": {"format": "vxbook", "filename": Path::new(filename).file_name().and_then(|name| name.to_str()).unwrap_or("book.vxbook"), "sha256": hex::encode(Sha256::digest(original))},
        "extensions": extensions,
        "book": "book.md",
        "speakers": "speakers.json",
        "chapters": chapters,
        "notes": manifest.get("notes").cloned(),
        "cover": manifest.get("cover").cloned(),
    });
    let mut packed = vec![("book.md".into(), book), ("speakers.json".into(), speakers)];
    for (name, data) in members {
        if !matches!(
            name.as_str(),
            "mimetype"
                | "manifest.json"
                | "sound.json"
                | "sound-cast.json"
                | "speakers.json"
                | "book.md"
        ) {
            packed.push((name.clone(), data.clone()));
        }
    }
    packed.push(("sound.json".into(), sound));
    if let Some(cast) = cast {
        packed.push(("sound-cast.json".into(), cast));
    }
    (updated, packed)
}

fn prune_cast(
    data: Option<&Vec<u8>>,
    cue_ids: &BTreeSet<String>,
    warnings: &mut Vec<String>,
) -> Option<Vec<u8>> {
    let data = data?;
    let Ok(mut parsed) = serde_json::from_slice::<Value>(data) else {
        warnings.push("sound-cast.json was not JSON and was left unchanged".into());
        return Some(data.clone());
    };
    let Some(cues) = parsed.get("cues").and_then(Value::as_object).cloned() else {
        return Some(data.clone());
    };
    let mut kept = Map::new();
    let mut changed = false;
    for (key, value) in cues {
        if cue_ids.contains(&key) {
            kept.insert(key, value);
        } else {
            changed = true;
            warnings.push(format!("dropped sound-cast override for missing cue {key}"));
        }
    }
    if !changed {
        return Some(data.clone());
    }
    parsed["cues"] = Value::Object(kept);
    let mut bytes = serde_json::to_vec_pretty(&parsed).ok()?;
    bytes.push(b'\n');
    Some(bytes)
}

fn locked(previous: Option<&Value>) -> Value {
    json!({"scenes": locked_rows(previous, "scenes"), "cues": locked_rows(previous, "cues")})
}

fn locked_rows(previous: Option<&Value>, key: &str) -> Vec<Map<String, Value>> {
    previous
        .and_then(|previous| previous.get(key))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter(|item| item.get("src").and_then(Value::as_str) == Some("user"))
        .cloned()
        .collect()
}

fn mapping_list(value: Option<&Value>) -> Vec<Map<String, Value>> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .cloned()
        .collect()
}

fn load_object(data: &[u8], label: &str, issues: &mut Vec<VxbookIssue>) -> Option<Value> {
    if data.starts_with(&[0xef, 0xbb, 0xbf]) {
        error(issues, format!("{label} has a BOM"));
        return None;
    }
    match serde_json::from_slice::<Value>(data) {
        Ok(value) if !value.is_object() => {
            error(issues, format!("{label} must be an object"));
            None
        }
        Ok(value) if json_depth(&value) > 32 => {
            error(issues, format!("{label} is nested deeper than 32 levels"));
            None
        }
        Ok(value) => Some(value),
        Err(error_value) => {
            error(issues, format!("{label} is not UTF-8 JSON: {error_value}"));
            None
        }
    }
}

fn check_mood(value: Option<&Value>, label: &str, required: bool, issues: &mut Vec<VxbookIssue>) {
    if value.is_none() && !required {
        return;
    }
    if !value
        .and_then(Value::as_str)
        .is_some_and(|mood| MOODS.contains(&mood))
    {
        error(
            issues,
            format!("{label} mood is not in the sound/1 vocabulary"),
        );
    }
}

fn check_unit(value: Option<&Value>, label: &str, required: bool, issues: &mut Vec<VxbookIssue>) {
    if value.is_none() && !required {
        return;
    }
    if !value.is_some_and(in_unit) {
        error(
            issues,
            format!("{label} must be from 0 to 1 with at most two decimals"),
        );
    }
}

fn check_provenance(item: &Map<String, Value>, label: &str, issues: &mut Vec<VxbookIssue>) {
    if item
        .get("src")
        .and_then(Value::as_str)
        .is_some_and(|src| !matches!(src, "auto" | "user"))
    {
        error(issues, format!("{label} src must be auto or user"));
    }
    if item.contains_key("conf") {
        check_unit(item.get("conf"), &format!("{label} conf"), true, issues);
    }
}

pub fn fingerprint(raw_line: &str) -> String {
    hex::encode(Sha256::digest(raw_line.as_bytes()))[..12].into()
}

fn in_unit(value: &Value) -> bool {
    let Some(value) = value.as_f64() else {
        return false;
    };
    (0.0..=1.0).contains(&value) && ((value * 100.0) - (value * 100.0).round()).abs() < 1e-6
}

fn in_range(value: &Value, low: f64, high: f64) -> bool {
    value
        .as_f64()
        .is_some_and(|value| low <= value && value <= high)
}

fn as_usize(value: Option<&Value>) -> usize {
    value
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0)
}

fn text(value: Option<&Value>) -> String {
    text_value(value)
}

fn text_value(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(value) => value.to_string(),
    }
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

fn version_pair(version: &str) -> Option<(u32, u32)> {
    let (major, minor) = version.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn fit_prompt(text: &str, extra: &str) -> String {
    let mut cleaned = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if !cleaned.to_lowercase().contains(extra) {
        let joined = format!("{cleaned}, {extra}");
        if joined.chars().count() <= 300 {
            cleaned = joined;
        }
    }
    cleaned.chars().take(300).collect::<String>().trim().into()
}

fn confidence(item: &Map<String, Value>) -> f64 {
    item.get("conf").and_then(Value::as_f64).unwrap_or(0.0)
}

fn error(issues: &mut Vec<VxbookIssue>, message: impl Into<String>) {
    issues.push(VxbookIssue {
        severity: Severity::Error,
        message: message.into(),
    });
}

fn warning(issues: &mut Vec<VxbookIssue>, message: impl Into<String>) {
    issues.push(VxbookIssue {
        severity: Severity::Warning,
        message: message.into(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paragraphs() -> Vec<VxParagraph> {
        vec![
            VxParagraph {
                index: 1,
                chapter: "ch01".into(),
                raw_line: "One.".into(),
                plain: "One.".into(),
                scene_start: true,
                mirrors: Vec::new(),
                speaker_id: None,
                spans: Vec::new(),
            },
            VxParagraph {
                index: 2,
                chapter: "ch01".into(),
                raw_line: "Two.".into(),
                plain: "Two.".into(),
                scene_start: false,
                mirrors: Vec::new(),
                speaker_id: None,
                spans: Vec::new(),
            },
            VxParagraph {
                index: 3,
                chapter: "ch01".into(),
                raw_line: "Three.".into(),
                plain: "Three.".into(),
                scene_start: true,
                mirrors: Vec::new(),
                speaker_id: None,
                spans: Vec::new(),
            },
        ]
    }

    #[test]
    fn assembly_fills_coverage_beds_and_transitions() {
        let (document, _) = assemble(&paragraphs(), &json!({"scenes": [], "cues": []}), None);
        assert_eq!(document["scenes"].as_array().expect("scenes").len(), 2);
        let cues = document["cues"].as_array().expect("cues");
        assert!(cues.iter().any(|cue| cue["kind"] == "bed"
            && cue["prompt"]
                .as_str()
                .expect("prompt")
                .contains("no vocals")));
        assert!(cues
            .iter()
            .any(|cue| cue["kind"] == "transition" && cue["start_paragraph"] == 3));
        let manifest = json!({"format_version": "1.1", "extensions": ["sound/1"]});
        let members = BTreeMap::from([(
            "sound.json".into(),
            serde_json::to_vec(&document).expect("sound"),
        )]);
        assert!(!check_sound(&manifest, &members, &paragraphs())
            .iter()
            .any(|issue| issue.severity == Severity::Error));
    }

    #[test]
    fn user_markup_is_preserved() {
        let previous = json!({
            "scenes": [{"id": "s-user", "chapter": "ch01", "start_paragraph": 1, "end_paragraph": 2, "mood": "calm", "intensity": 0.2, "src": "user", "conf": 1.0, "hint": "KEEP"}],
            "cues": [{"id": "c-user", "kind": "bed", "layer": "music", "prompt": "KEEP, no vocals", "start_paragraph": 1, "end_paragraph": 2, "src": "user", "conf": 1.0}]
        });
        let (document, _) = assemble(
            &paragraphs(),
            &json!({"scenes": [], "cues": []}),
            Some(&previous),
        );
        assert_eq!(document["scenes"][0]["hint"], "KEEP");
        assert_eq!(document["cues"][0]["prompt"], "KEEP, no vocals");
    }

    #[test]
    fn duplicate_beds_are_rejected() {
        let cues = json!([
            {"id": "a", "kind": "bed", "layer": "music", "prompt": "one, no vocals", "start_paragraph": 1, "end_paragraph": 2, "src": "auto", "conf": 0.4},
            {"id": "b", "kind": "bed", "layer": "music", "prompt": "two, no vocals", "start_paragraph": 1, "end_paragraph": 2, "src": "auto", "conf": 0.4}
        ]);
        let rows = cues
            .as_array()
            .expect("cues")
            .iter()
            .filter_map(Value::as_object)
            .cloned()
            .collect::<Vec<_>>();
        let mut issues = Vec::new();
        check_layers(&rows, &paragraphs(), &mut issues);
        assert!(issues
            .iter()
            .any(|issue| issue.message.contains("more than one bed")));
    }
}
