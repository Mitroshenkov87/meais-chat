use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use chrono::{SecondsFormat, Utc};
use image::ImageFormat;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::{Result, ViewerError};

use super::pipeline::Settings;
use super::resume;

pub const FORMAT_VERSION: &str = "1.0";
pub const FORMAT_MAJOR: u64 = 1;
pub const MIME: &str = "application/vnd.meais.clarity+zip";
pub const SUFFIX: &str = ".vxclarity";
pub const MIB: u64 = 1024 * 1024;
pub const RECENT_LIMIT: usize = 8;
const MAX_ENTRIES: usize = 1000;
const MAX_TOTAL: u64 = 512 * MIB;
const MAX_JSON: usize = 4 * MIB as usize;
const MAX_RATIO: u64 = 100;
const MAX_DEPTH: usize = 32;
const MANIFEST: &str = "manifest.json";
const SETTINGS: &str = "settings.json";
const RESUME: &str = "resume.json";
const THUMB: &str = "thumb.webp";
const LEGACY_THUMB: &str = "thumb.png";
const MIME_NAME: &str = "mimetype";

#[derive(Debug, Clone)]
pub struct Project {
    pub path: PathBuf,
    pub manifest: Value,
    pub settings_raw: Value,
    pub resume: Value,
    pub settings: Settings,
    pub destination: Option<PathBuf>,
    pub source: Option<PathBuf>,
    pub thumb: Option<Vec<u8>>,
    pub extras: BTreeMap<String, Vec<u8>>,
}

pub fn parse_format_version(value: &Value) -> Result<(u64, u64)> {
    if let Some(major) = value.as_u64() {
        return Ok((major, 0));
    }
    if let Some(text) = value.as_str() {
        let text = text.trim();
        if let Some((major, minor)) = text.split_once('.') {
            if !major.is_empty()
                && !minor.is_empty()
                && major.bytes().all(|byte| byte.is_ascii_digit())
                && minor.bytes().all(|byte| byte.is_ascii_digit())
            {
                if let (Ok(major), Ok(minor)) = (major.parse(), minor.parse()) {
                    return Ok((major, minor));
                }
            }
        }
    }
    Err(project_error(format!(
        "format_version {value} must be MAJOR.MINOR"
    )))
}

fn require_supported(value: &Value) -> Result<(u64, u64)> {
    let version = parse_format_version(value)?;
    if version.0 != FORMAT_MAJOR {
        return Err(project_error(format!(
            "This project is format version {value}. Clarity reads major version {FORMAT_MAJOR}."
        )));
    }
    Ok(version)
}

fn stamp() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true)
}

fn sha256(payload: &[u8]) -> String {
    hex::encode(Sha256::digest(payload))
}

pub fn fingerprint(path: &Path, project: Option<&Path>, full: bool) -> Result<Value> {
    let size = path.metadata()?.len();
    let mut file = File::open(path)?;
    let mut head = vec![0; MIB as usize];
    let mut head_size = 0;
    while head_size < head.len() {
        let count = file.read(&mut head[head_size..])?;
        if count == 0 {
            break;
        }
        head_size += count;
    }
    head.truncate(head_size);
    let tail = if size > MIB {
        file.seek(SeekFrom::End(-(MIB as i64)))?;
        let mut tail = vec![0; MIB as usize];
        file.read_exact(&mut tail)?;
        tail
    } else {
        head.clone()
    };
    let digest = if full {
        resume::file_sha256(path)?
    } else {
        String::new()
    };
    let absolute = path.canonicalize()?;
    let relative = project
        .and_then(|project| {
            let parent = project.canonicalize().ok()?.parent()?.to_path_buf();
            absolute
                .strip_prefix(parent)
                .ok()
                .map(|path| path.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        });
    Ok(serde_json::json!({
        "absolute": absolute.to_string_lossy(),
        "relative": relative,
        "size": size,
        "head_sha256": sha256(&head),
        "tail_sha256": sha256(&tail),
        "sha256": digest,
    }))
}

fn matches_fingerprint(path: &Path, source: &Value) -> bool {
    if !path.is_file() {
        return false;
    }
    if source
        .get("size")
        .and_then(Value::as_u64)
        .is_some_and(|size| path.metadata().map(|meta| meta.len()).ok() != Some(size))
    {
        return false;
    }
    let Ok(found) = fingerprint(path, None, false) else {
        return false;
    };
    for key in ["head_sha256", "tail_sha256"] {
        if let Some(expected) = source
            .get(key)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            if found.get(key).and_then(Value::as_str) != Some(expected) {
                return false;
            }
        }
    }
    true
}

pub fn resolve_source(project: &Path, source: &Value) -> Option<PathBuf> {
    let absolute = source
        .get("absolute")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let relative = source
        .get("relative")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(|value| project.parent().unwrap_or(Path::new(".")).join(value));
    for path in [absolute.as_ref(), relative.as_ref()].into_iter().flatten() {
        if matches_fingerprint(path, source) {
            return Some(path.clone());
        }
    }
    [absolute, relative]
        .into_iter()
        .flatten()
        .find(|path| path.is_file())
}

pub fn video_fingerprint(manifest: &Value) -> Value {
    manifest
        .get("x_clarity")
        .and_then(|extra| extra.get("video"))
        .filter(|value| value.is_object())
        .cloned()
        .or_else(|| {
            manifest
                .get("source")
                .filter(|source| {
                    source.get("head_sha256").is_some() || source.get("absolute").is_some()
                })
                .cloned()
        })
        .unwrap_or_else(|| Value::Object(Map::new()))
}

fn read_json_object(payload: &[u8], name: &str) -> Result<Value> {
    if payload.len() > MAX_JSON {
        return Err(project_error(format!("{name} is larger than 4 MiB")));
    }
    let text =
        std::str::from_utf8(payload).map_err(|_| project_error(format!("{name} is not UTF-8")))?;
    if text.starts_with('\u{feff}') {
        return Err(project_error(format!("{name} must not start with a BOM")));
    }
    let strict = serde_json::from_str::<StrictValue>(text)
        .map_err(|_| project_error(format!("{name} is not JSON or contains duplicate keys")))?;
    if !strict.0.is_object() {
        return Err(project_error(format!("{name} must be an object")));
    }
    check_depth(&strict.0, 1)?;
    Ok(strict.0)
}

fn check_depth(value: &Value, level: usize) -> Result<()> {
    if level > MAX_DEPTH {
        return Err(project_error("JSON nesting is deeper than 32"));
    }
    match value {
        Value::Object(map) => {
            for value in map.values() {
                check_depth(value, level + 1)?;
            }
        }
        Value::Array(items) => {
            for value in items {
                check_depth(value, level + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn safe_entry_name(name: &str) -> Result<()> {
    if name.is_empty() || matches!(name, "." | "./") {
        return Err(project_error("an archive entry has an empty name"));
    }
    if name.contains('\\')
        || name.contains('\0')
        || name.chars().any(|character| (character as u32) < 32)
        || name.starts_with('/')
        || name.as_bytes().get(1) == Some(&b':')
        || name.split('/').any(|part| part == "..")
    {
        return Err(project_error(format!("unsafe archive entry {name:?}")));
    }
    Ok(())
}

#[derive(Debug)]
struct EntryInfo {
    name: String,
    size: u64,
    compressed_size: u64,
    compression: CompressionMethod,
    extra_empty: bool,
}

fn archive_entries<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<Vec<EntryInfo>> {
    if archive.len() > MAX_ENTRIES {
        return Err(project_error("the project has too many entries"));
    }
    let mut entries = Vec::with_capacity(archive.len());
    let mut folded = HashSet::new();
    let mut claimed = 0_u64;
    for index in 0..archive.len() {
        let info = archive.by_index(index).map_err(zip_error)?;
        let name = info.name().map_err(zip_error)?;
        safe_entry_name(&name)?;
        if !folded.insert(name.to_ascii_lowercase()) {
            return Err(project_error("archive entry names are not unique"));
        }
        if info.encrypted() {
            return Err(project_error(format!("{name} is encrypted")));
        }
        if !matches!(
            info.compression(),
            CompressionMethod::Stored | CompressionMethod::Deflated
        ) {
            return Err(project_error(format!(
                "{name} uses an unsupported compression method"
            )));
        }
        let kind = info.unix_mode().unwrap_or(0) & 0o170000;
        if !matches!(kind, 0 | 0o100000 | 0o040000) {
            return Err(project_error(format!("{name} is not a regular file")));
        }
        claimed = claimed.saturating_add(info.size());
        if claimed > MAX_TOTAL {
            return Err(project_error(
                "the project is larger than 512 MiB uncompressed",
            ));
        }
        if info.size() > 0
            && (info.compressed_size() == 0
                || info.size() > info.compressed_size().saturating_mul(MAX_RATIO))
        {
            return Err(project_error(format!(
                "{name} expands more than {MAX_RATIO}:1"
            )));
        }
        entries.push(EntryInfo {
            name: name.into_owned(),
            size: info.size(),
            compressed_size: info.compressed_size(),
            compression: info.compression(),
            extra_empty: info.extra_data().is_none_or(|extra| extra.is_empty()),
        });
    }
    if entries.first().map(|entry| entry.name.as_str()) != Some(MIME_NAME) {
        return Err(project_error("mimetype must be the first entry"));
    }
    if entries[0].compression != CompressionMethod::Stored {
        return Err(project_error("mimetype must be stored uncompressed"));
    }
    if !entries[0].extra_empty {
        return Err(project_error("mimetype extra field must be empty"));
    }
    Ok(entries)
}

fn read_member<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    index: usize,
    info: &EntryInfo,
    budget: &mut u64,
) -> Result<Vec<u8>> {
    let room = MAX_TOTAL.saturating_sub(*budget);
    let ratio_room = if info.size == 0 {
        0
    } else {
        info.compressed_size.saturating_mul(MAX_RATIO)
    };
    let limit = room.min(ratio_room);
    let mut payload = Vec::with_capacity(info.size.min(MAX_TOTAL) as usize);
    let read = archive
        .by_index(index)
        .map_err(zip_error)?
        .take(limit.saturating_add(1))
        .read_to_end(&mut payload)
        .map_err(|_| project_error(format!("{} could not be read", info.name)))?;
    if read as u64 > room {
        return Err(project_error(
            "the project is larger than 512 MiB uncompressed",
        ));
    }
    if read as u64 > ratio_room && read > 0 {
        return Err(project_error(format!(
            "{} expands more than {MAX_RATIO}:1",
            info.name
        )));
    }
    *budget += read as u64;
    Ok(payload)
}

fn file_record(payload: &[u8]) -> Value {
    serde_json::json!({"sha256": sha256(payload), "size": payload.len()})
}

fn verify_files(
    payloads: &BTreeMap<String, Vec<u8>>,
    manifest: &Value,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let listed = manifest
        .get("files")
        .and_then(Value::as_object)
        .ok_or_else(|| project_error("files is missing"))?;
    let mut checked = BTreeMap::new();
    for (name, meta) in listed {
        safe_entry_name(name)?;
        let digest = meta.get("sha256").and_then(Value::as_str).unwrap_or("");
        let valid_digest = digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
        let size = meta.get("size").and_then(Value::as_u64);
        if !valid_digest || size.is_none() {
            return Err(project_error(format!(
                "files[{name}] must contain sha256 and size"
            )));
        }
        let payload = payloads.get(name).ok_or_else(|| {
            project_error(format!(
                "{name} is listed in files but missing from the archive"
            ))
        })?;
        if payload.len() as u64 != size.unwrap_or(0) || sha256(payload) != digest {
            return Err(project_error(format!(
                "{name} does not match the files checksum"
            )));
        }
        checked.insert(name.clone(), payload.clone());
    }
    for required in [SETTINGS, RESUME] {
        if !payloads.contains_key(required) {
            return Err(project_error(format!("{required} is missing")));
        }
        if !listed.contains_key(required) {
            return Err(project_error(format!("{required} is not listed in files")));
        }
    }
    Ok(checked)
}

fn require_actor(value: Option<&Value>, label: &str) -> Result<()> {
    let actor = value
        .and_then(Value::as_object)
        .ok_or_else(|| project_error(format!("{label} must be an object with app and version")))?;
    for field in ["app", "version"] {
        if actor
            .get(field)
            .and_then(Value::as_str)
            .is_none_or(|value| value.trim().is_empty())
        {
            return Err(project_error(format!("{label}.{field} is missing")));
        }
    }
    Ok(())
}

fn check_source(value: &Value) -> Result<()> {
    let source = value
        .as_object()
        .ok_or_else(|| project_error("source must be an object"))?;
    if source
        .get("format")
        .and_then(Value::as_str)
        .is_none_or(|value| value.trim().is_empty())
    {
        return Err(project_error("source.format is missing"));
    }
    if source.get("filename").is_some_and(|filename| {
        filename
            .as_str()
            .is_none_or(|name| name.is_empty() || name.contains('/') || name.contains('\\'))
    }) {
        return Err(project_error("source.filename must be a file name"));
    }
    if let Some(digest) = source.get("sha256") {
        let valid = digest.as_str().is_some_and(|digest| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        });
        if !valid {
            return Err(project_error("source.sha256 must be 64 lowercase hex"));
        }
    }
    Ok(())
}

pub fn work_dir_for(project: &Path, resume: &Value) -> PathBuf {
    resume
        .get("work")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
        .unwrap_or_else(|| {
            project.with_file_name(format!(
                "{}.work",
                project.file_name().unwrap_or_default().to_string_lossy()
            ))
        })
}

pub fn resume_from_work(work: &Path) -> Value {
    let plan = resume::load_plan(&work.join("plan.json")).unwrap_or_else(|| serde_json::json!({}));
    let done = resume::load_done(&work.join("journal.jsonl"));
    let journal: Vec<Value> = done
        .values()
        .map(|record| serde_json::to_value(record).unwrap_or(Value::Null))
        .collect();
    serde_json::json!({
        "work": work.to_string_lossy(),
        "ranges": plan.get("ranges").cloned().unwrap_or_else(|| serde_json::json!([])),
        "cuts": plan.get("cuts").cloned().unwrap_or_else(|| serde_json::json!([])),
        "settings_sha256": plan.get("settings_sha256").cloned().unwrap_or_else(|| serde_json::json!("")),
        "source": plan.get("source").cloned().unwrap_or_else(|| serde_json::json!("")),
        "journal": journal,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn save_project(
    path: &Path,
    source: &Path,
    settings: &Settings,
    destination: Option<&Path>,
    resume_value: Option<&Value>,
    thumb: Option<&[u8]>,
    full_hash: bool,
    previous: Option<&Project>,
) -> Result<Project> {
    let path = if path
        .extension()
        .and_then(|value| value.to_str())
        .is_none_or(|suffix| !suffix.eq_ignore_ascii_case("vxclarity"))
    {
        path.with_extension("vxclarity")
    } else {
        path.to_path_buf()
    };
    if !source.is_file() {
        return Err(project_error("the source video was not found"));
    }
    let mut manifest = previous
        .map(|project| project.manifest.as_object().cloned().unwrap_or_default())
        .unwrap_or_default();
    let mut settings_raw = previous
        .map(|project| {
            project
                .settings_raw
                .as_object()
                .cloned()
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let mut resume_raw = previous
        .map(|project| project.resume.as_object().cloned().unwrap_or_default())
        .unwrap_or_default();
    let created = manifest
        .get("created")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(stamp);
    let video = fingerprint(source, Some(&path), full_hash)?;
    let kind = source
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("video")
        .to_ascii_lowercase();
    let mut suite_source = Map::new();
    suite_source.insert("format".into(), Value::String(kind));
    suite_source.insert(
        "filename".into(),
        Value::String(
            source
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        ),
    );
    if let Some(digest) = video
        .get("sha256")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        suite_source.insert("sha256".into(), Value::String(digest.into()));
    }
    let mut clarity = manifest
        .get("x_clarity")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    clarity.insert("product".into(), Value::String("vxclarity".into()));
    clarity.insert("modified".into(), Value::String(stamp()));
    clarity.insert("video".into(), video);
    for key in ["format", "app", "app_version", "modified", "files"] {
        manifest.remove(key);
    }
    manifest.insert(
        "format_version".into(),
        Value::String(FORMAT_VERSION.into()),
    );
    manifest.insert("created_by".into(), creator(previous));
    manifest.insert("generator".into(), actor());
    manifest.insert("created".into(), Value::String(created));
    manifest.insert("source".into(), Value::Object(suite_source));
    manifest.insert("x_clarity".into(), Value::Object(clarity));
    require_supported(manifest.get("format_version").unwrap_or(&Value::Null))?;
    require_actor(manifest.get("created_by"), "created_by")?;
    require_actor(manifest.get("generator"), "generator")?;
    check_source(manifest.get("source").unwrap_or(&Value::Null))?;
    for (key, value) in settings
        .digest_payload()
        .as_object()
        .cloned()
        .unwrap_or_default()
    {
        settings_raw.insert(key, value);
    }
    if let Some(destination) = destination {
        settings_raw.insert(
            "destination".into(),
            Value::String(destination.to_string_lossy().into_owned()),
        );
    }
    if let Some(resume_value) = resume_value.and_then(Value::as_object) {
        for (key, value) in resume_value {
            resume_raw.insert(key.clone(), value.clone());
        }
    }
    let settings_bytes = dump(&Value::Object(settings_raw))?;
    let resume_bytes = dump(&Value::Object(resume_raw))?;
    let stored_thumb = thumb
        .or_else(|| previous.and_then(|project| project.thumb.as_deref()))
        .map(|bytes| encode_thumbnail(bytes).map_err(|error| error.to_string()))
        .transpose()
        .map_err(project_error)?;
    let extras = previous
        .map(|project| project.extras.clone())
        .unwrap_or_default();
    let mut files = Map::new();
    files.insert(SETTINGS.into(), file_record(&settings_bytes));
    files.insert(RESUME.into(), file_record(&resume_bytes));
    if let Some(thumb) = &stored_thumb {
        files.insert(THUMB.into(), file_record(thumb));
    }
    for (name, payload) in &extras {
        if !reserved(name) {
            safe_entry_name(name)?;
            files.insert(name.clone(), file_record(payload));
        }
    }
    manifest.insert("files".into(), Value::Object(files));
    let manifest_bytes = dump(&Value::Object(manifest))?;
    let mut entries = vec![
        (MIME_NAME.to_string(), MIME.as_bytes().to_vec(), true),
        (MANIFEST.to_string(), manifest_bytes, false),
        (SETTINGS.to_string(), settings_bytes, false),
        (RESUME.to_string(), resume_bytes, false),
    ];
    if let Some(thumb) = stored_thumb {
        entries.push((THUMB.to_string(), thumb, false));
    }
    for (name, payload) in extras {
        if !reserved(&name) {
            entries.push((name, payload, false));
        }
    }
    write_archive(&path, &entries)?;
    load_project(&path)
}

fn encode_thumbnail(bytes: &[u8]) -> image::ImageResult<Vec<u8>> {
    let mut encoded = Cursor::new(Vec::new());
    image::load_from_memory(bytes)?.write_to(&mut encoded, ImageFormat::WebP)?;
    Ok(encoded.into_inner())
}

fn creator(previous: Option<&Project>) -> Value {
    previous
        .and_then(|project| project.manifest.get("created_by"))
        .filter(|value| {
            value.get("app").and_then(Value::as_str).is_some()
                && value.get("version").and_then(Value::as_str).is_some()
        })
        .cloned()
        .unwrap_or_else(actor)
}

fn actor() -> Value {
    serde_json::json!({"app":"MEAIS Clarity", "version":env!("CARGO_PKG_VERSION")})
}

fn dump(value: &Value) -> Result<Vec<u8>> {
    let mut output = serde_json::to_vec_pretty(value)?;
    output.push(b'\n');
    Ok(output)
}

fn reserved(name: &str) -> bool {
    matches!(
        name,
        MIME_NAME | MANIFEST | SETTINGS | RESUME | THUMB | LEGACY_THUMB
    )
}

fn write_archive(path: &Path, entries: &[(String, Vec<u8>, bool)]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let partial = path.with_file_name(format!(
        "{}.partial",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let file = File::create(&partial)?;
    let mut archive = ZipWriter::new(file);
    for (name, payload, stored) in entries {
        let options = SimpleFileOptions::default()
            .compression_method(if *stored {
                CompressionMethod::Stored
            } else {
                CompressionMethod::Deflated
            })
            .unix_permissions(0o644);
        archive.start_file(name, options).map_err(zip_error)?;
        archive.write_all(payload)?;
    }
    archive.finish().map_err(zip_error)?;
    fs::rename(partial, path)?;
    Ok(())
}

pub fn load_project(path: &Path) -> Result<Project> {
    if !path.is_file() {
        return Err(project_error("the project file was not found"));
    }
    let file = File::open(path)?;
    let mut archive =
        ZipArchive::new(file).map_err(|_| project_error("the project is not a zip file"))?;
    let entries = archive_entries(&mut archive)?;
    let mut budget = 0;
    let mut payloads = BTreeMap::new();
    for (index, info) in entries.iter().enumerate() {
        let payload = read_member(&mut archive, index, info, &mut budget)?;
        payloads.insert(info.name.clone(), payload);
    }
    if payloads.get(MIME_NAME).map(Vec::as_slice) != Some(MIME.as_bytes()) {
        return Err(project_error("mimetype is not a Clarity project"));
    }
    let manifest = read_json_object(
        payloads
            .get(MANIFEST)
            .ok_or_else(|| project_error("manifest.json is missing"))?,
        MANIFEST,
    )?;
    require_supported(manifest.get("format_version").unwrap_or(&Value::Null))?;
    require_actor(manifest.get("created_by"), "created_by")?;
    if manifest.get("generator").is_some() {
        require_actor(manifest.get("generator"), "generator")?;
    }
    if let Some(source) = manifest.get("source") {
        check_source(source)?;
    }
    let checked = verify_files(&payloads, &manifest)?;
    let settings_raw = read_json_object(&checked[SETTINGS], SETTINGS)?;
    let resume_value = read_json_object(&checked[RESUME], RESUME)?;
    let settings: Settings = serde_json::from_value(settings_raw.clone())
        .map_err(|error| project_error(format!("invalid settings: {error}")))?;
    settings.validate()?;
    let destination = settings_raw
        .get("destination")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let thumb_name = if payloads.contains_key(THUMB) {
        Some(THUMB)
    } else {
        payloads.contains_key(LEGACY_THUMB).then_some(LEGACY_THUMB)
    };
    let thumb = thumb_name.and_then(|name| checked.get(name).cloned());
    let extras = checked
        .into_iter()
        .filter(|(name, _)| !reserved(name))
        .collect();
    let source_record = video_fingerprint(&manifest);
    let source = if source_record
        .as_object()
        .is_some_and(|source| !source.is_empty())
    {
        resolve_source(path, &source_record)
    } else {
        None
    };
    Ok(Project {
        path: path.to_path_buf(),
        manifest,
        settings_raw,
        resume: resume_value,
        settings,
        destination,
        source,
        thumb,
        extras,
    })
}

pub fn sync_resume(path: &Path, work: &Path) -> Result<Project> {
    let current = load_project(path)?;
    let source = current
        .source
        .as_deref()
        .filter(|source| source.is_file())
        .ok_or_else(|| project_error("the source video was not found"))?;
    let mut snapshot = current.resume.as_object().cloned().unwrap_or_default();
    for (key, value) in resume_from_work(work)
        .as_object()
        .cloned()
        .unwrap_or_default()
    {
        snapshot.insert(key, value);
    }
    save_project(
        path,
        source,
        &current.settings,
        current.destination.as_deref(),
        Some(&Value::Object(snapshot)),
        current.thumb.as_deref(),
        false,
        Some(&current),
    )
}

pub fn state_dir() -> PathBuf {
    if let Some(override_path) =
        std::env::var_os("MEAIS_CLARITY_STATE").filter(|value| !value.is_empty())
    {
        return PathBuf::from(override_path);
    }
    if cfg!(windows) {
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("."));
        base.join("MEAIS").join("Clarity")
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share"))
            })
            .unwrap_or_else(|| PathBuf::from("."))
            .join("meais")
            .join("clarity")
    }
}

pub fn recent_file(folder: Option<&Path>) -> PathBuf {
    folder
        .map(Path::to_path_buf)
        .unwrap_or_else(state_dir)
        .join("recent.json")
}

pub fn load_recent(folder: Option<&Path>) -> Vec<String> {
    fs::read(recent_file(folder))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|value| value.get("paths").and_then(Value::as_array).cloned())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|value| value.as_str().map(str::to_string))
        .collect()
}

pub fn remember_recent(path: &Path, folder: Option<&Path>) -> Result<Vec<String>> {
    let text = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let mut paths: Vec<String> = load_recent(folder)
        .into_iter()
        .filter(|item| *item != text)
        .collect();
    paths.insert(0, text);
    paths.truncate(RECENT_LIMIT);
    let target = recent_file(folder);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(target, dump(&serde_json::json!({"paths": paths}))?)?;
    Ok(paths)
}

fn project_error(message: impl Into<String>) -> ViewerError {
    ViewerError::invalid_input("Clarity project", message)
}

fn zip_error(error: zip::result::ZipError) -> ViewerError {
    project_error(error.to_string())
}

struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictVisitor)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = StrictValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(value.into()))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(value.into()))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::from(value)))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(StrictValue(Value::String(value.into())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::String(value)))
    }

    fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }

    fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        StrictValue::deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(value) = sequence.next_element::<StrictValue>()? {
            values.push(value.0);
        }
        Ok(StrictValue(Value::Array(values)))
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut values = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if values.contains_key(&key) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key {key}"
                )));
            }
            let value = map.next_value::<StrictValue>()?;
            values.insert(key, value.0);
        }
        Ok(StrictValue(Value::Object(values)))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        load_project, load_recent, parse_format_version, read_json_object, remember_recent,
        safe_entry_name, save_project, LEGACY_THUMB, MIME, THUMB,
    };
    use crate::clarity::pipeline::Settings;
    use serde_json::json;
    use std::io::Write;

    #[test]
    fn project_round_trip_preserves_unknown_fields() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("in.mkv");
        std::fs::write(&source, b"frame-bytes").expect("source");
        let destination = directory.path().join("out.mkv");
        let path = directory.path().join("job.vxclarity");
        let settings = Settings {
            mode: "strong".into(),
            sharpen: 0.1,
            ..Settings::default()
        };
        let thumbnail = {
            let image = image::RgbaImage::from_pixel(2, 2, image::Rgba([32, 64, 128, 255]));
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgba8(image)
                .write_to(&mut bytes, image::ImageFormat::Png)
                .expect("thumbnail");
            bytes.into_inner()
        };
        let mut first = save_project(
            &path,
            &source,
            &settings,
            Some(&destination),
            None,
            Some(&thumbnail),
            false,
            None,
        )
        .expect("save");
        first.manifest["editor_note"] = json!("keep me");
        first.settings_raw["custom"] = json!({"keep":true});
        first.resume["note"] = json!("journal");
        let loaded = save_project(
            &path,
            &source,
            &Settings::default(),
            Some(&destination),
            Some(&json!({"work":directory.path().join("work"), "note":"journal"})),
            None,
            false,
            Some(&first),
        )
        .expect("resave");
        assert_eq!(loaded.manifest["editor_note"], "keep me");
        assert_eq!(loaded.manifest["format_version"], "1.0");
        assert_eq!(loaded.manifest["created_by"]["app"], "MEAIS Clarity");
        assert_eq!(loaded.settings_raw["custom"]["keep"], true);
        assert_eq!(loaded.resume["note"], "journal");
        assert_eq!(loaded.thumb.as_deref(), first.thumb.as_deref());
        assert_eq!(&loaded.thumb.as_deref().expect("thumbnail")[..4], b"RIFF");
        assert!(loaded.manifest["files"]["thumb.webp"]["size"].is_u64());

        // A legacy archive remains readable and is migrated on the next save.
        let legacy_path = directory.path().join("legacy.vxclarity");
        let mut source_archive =
            zip::ZipArchive::new(std::fs::File::open(&path).expect("open current archive"))
                .expect("current archive");
        let mut legacy_archive = zip::ZipWriter::new(
            std::fs::File::create(&legacy_path).expect("create legacy archive"),
        );
        let mut legacy_manifest = loaded.manifest.clone();
        legacy_manifest["files"]
            .as_object_mut()
            .expect("file manifest")
            .remove(THUMB)
            .expect("WebP manifest entry");
        legacy_manifest["files"][LEGACY_THUMB] = serde_json::json!({
            "sha256": super::sha256(&thumbnail),
            "size": thumbnail.len(),
        });
        let mut manifest_bytes = Vec::new();
        serde_json::to_writer_pretty(&mut manifest_bytes, &legacy_manifest)
            .expect("serialize legacy manifest");
        for index in 0..source_archive.len() {
            let mut member = source_archive.by_index(index).expect("archive member");
            let member_name = member.name().expect("legacy member name").into_owned();
            let name = if member_name == THUMB {
                LEGACY_THUMB
            } else {
                &member_name
            };
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(member.compression())
                .unix_permissions(0o644);
            legacy_archive.start_file(name, options).expect("copy name");
            if member_name == "manifest.json" {
                legacy_archive
                    .write_all(&manifest_bytes)
                    .expect("legacy manifest");
            } else if member_name == THUMB {
                legacy_archive
                    .write_all(&thumbnail)
                    .expect("legacy PNG thumbnail");
            } else {
                std::io::copy(&mut member, &mut legacy_archive).expect("copy member");
            }
        }
        legacy_archive.finish().expect("finish legacy archive");
        std::fs::rename(&legacy_path, &path).expect("legacy archive");
        let migrated = load_project(&path).expect("legacy thumbnail");
        assert_eq!(
            migrated.thumb.as_deref().expect("thumbnail").get(..4),
            Some(b"\x89PNG".as_slice())
        );
        let resaved = save_project(
            &path,
            &source,
            &migrated.settings,
            migrated.destination.as_deref(),
            Some(&migrated.resume),
            None,
            false,
            Some(&migrated),
        )
        .expect("migrate legacy thumbnail");
        assert!(resaved.manifest["files"].get("thumb.webp").is_some());
        assert!(resaved.manifest["files"].get("thumb.png").is_none());
        assert_eq!(loaded.source, source.canonicalize().ok());
        assert!(loaded.manifest["x_clarity"]["video"]["head_sha256"]
            .as_str()
            .is_some());
    }

    #[test]
    fn versions_paths_and_recent_list_are_checked() {
        assert_eq!(parse_format_version(&json!(1)).expect("major"), (1, 0));
        assert!(parse_format_version(&json!(true)).is_err());
        for name in [
            "../escape",
            "/absolute",
            "C:/escape",
            "a\\..\\escape",
            "a\x00b",
        ] {
            assert!(safe_entry_name(name).is_err(), "accepted {name}");
        }
        safe_entry_name("notes/valid.txt").expect("safe name");
        assert_eq!(MIME, "application/vnd.meais.clarity+zip");
        let directory = tempfile::tempdir().expect("temporary directory");
        let first = directory.path().join("a.vxclarity");
        let second = directory.path().join("b.vxclarity");
        std::fs::write(&first, b"a").expect("first");
        std::fs::write(&second, b"b").expect("second");
        remember_recent(&first, Some(directory.path())).expect("remember");
        let found = remember_recent(&second, Some(directory.path())).expect("remember");
        assert_eq!(
            found[0],
            second.canonicalize().expect("canonical").to_string_lossy()
        );
        assert_eq!(load_recent(Some(directory.path())).len(), 2);
    }

    #[test]
    fn duplicate_json_keys_are_rejected() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("in.mkv");
        std::fs::write(&source, b"video").expect("source");
        let path = directory.path().join("job.vxclarity");
        save_project(
            &path,
            &source,
            &Settings::default(),
            None,
            None,
            None,
            false,
            None,
        )
        .expect("save");
        assert!(load_project(&path).is_ok());
        assert!(read_json_object(br#"{"a":1,"a":2}"#, "duplicate.json").is_err());
        assert!(read_json_object(b"{\"a\":1}", "valid.json").is_ok());
    }
}
