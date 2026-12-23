use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;
use zip::{read::ZipArchive, write::SimpleFileOptions, CompressionMethod, ZipWriter};

use crate::{DubbingError, Result};

pub const DUB_ARCHIVE_SCHEMA: u32 = 1;
pub const DUB_ARCHIVE_EXTENSION: &str = ".meaisdub";
pub const LEGACY_DUB_ARCHIVE_EXTENSION: &str = ".vxdub";
pub const DUB_ARCHIVE_MIME: &str = "application/vnd.meais.dub+zip";
pub const DUB_ARCHIVE_APP_ID: &str = "meais-dub";
pub const DUB_ARCHIVE_APP_NAME: &str = "MEAIS";
pub const FINGERPRINT_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ARCHIVE_MEMBER_BYTES: u64 = 1 << 30;
pub const MAX_JSON_MEMBER_BYTES: u64 = 64 * 1024 * 1024;

const MIMETYPE_MEMBER: &str = "mimetype";
const JSON_MEMBERS: [&str; 5] = [
    "manifest.json",
    "transcript.json",
    "translation.json",
    "voices.json",
    "job.json",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DubArchiveApp {
    pub id: String,
    pub name: String,
    pub version: String,
}

impl Default for DubArchiveApp {
    fn default() -> Self {
        Self {
            id: DUB_ARCHIVE_APP_ID.into(),
            name: DUB_ARCHIVE_APP_NAME.into(),
            version: env!("CARGO_PKG_VERSION").into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubArchiveManifest {
    pub schema: u32,
    pub app: DubArchiveApp,
    pub created: String,
    pub modified: String,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for DubArchiveManifest {
    fn default() -> Self {
        let now = archive_timestamp();
        Self {
            schema: DUB_ARCHIVE_SCHEMA,
            app: DubArchiveApp::default(),
            created: now.clone(),
            modified: now,
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubArchive {
    pub manifest: DubArchiveManifest,
    pub transcript: Value,
    pub translation: Value,
    pub voices: Value,
    pub job: Value,
    #[serde(default)]
    pub assets: BTreeMap<String, Vec<u8>>,
    #[serde(default)]
    pub extras: BTreeMap<String, Vec<u8>>,
}

impl DubArchive {
    pub fn new(manifest: DubArchiveManifest) -> Self {
        Self {
            manifest,
            transcript: empty_object(),
            translation: empty_object(),
            voices: empty_object(),
            job: empty_object(),
            assets: BTreeMap::new(),
            extras: BTreeMap::new(),
        }
    }

    pub fn add_asset(&mut self, name: impl Into<String>, bytes: Vec<u8>) -> Result<()> {
        let name = name.into();
        if !name.starts_with("assets/") {
            return Err(DubbingError::invalid_input(
                "dub archive asset",
                "asset members must be under assets/",
            ));
        }
        validate_archive_member_path(&name)?;
        self.assets.insert(name, bytes);
        Ok(())
    }

    pub fn asset_fingerprints(&self) -> BTreeMap<String, String> {
        self.assets
            .iter()
            .map(|(name, bytes)| (name.clone(), sha256_bytes(bytes)))
            .collect()
    }

    fn validate(&self) -> Result<()> {
        check_schema(self.manifest.schema)?;
        for (kind, value) in [
            ("transcript.json", &self.transcript),
            ("translation.json", &self.translation),
            ("voices.json", &self.voices),
            ("job.json", &self.job),
        ] {
            if !value.is_object() {
                return Err(DubbingError::invalid_input(
                    "dub archive",
                    format!("{kind} must contain a JSON object"),
                ));
            }
        }
        for name in self.assets.keys().chain(self.extras.keys()) {
            validate_archive_member_path(name)?;
            if name == MIMETYPE_MEMBER || JSON_MEMBERS.contains(&name.as_str()) {
                return Err(DubbingError::invalid_input(
                    "dub archive member",
                    format!("reserved member name `{name}`"),
                ));
            }
        }
        if self.assets.keys().any(|name| !name.starts_with("assets/")) {
            return Err(DubbingError::invalid_input(
                "dub archive asset",
                "asset members must be under assets/",
            ));
        }
        if self
            .assets
            .keys()
            .any(|name| self.extras.contains_key(name))
        {
            return Err(DubbingError::invalid_input(
                "dub archive",
                "an asset and an extra member have the same name",
            ));
        }
        Ok(())
    }
}

impl Default for DubArchive {
    fn default() -> Self {
        Self::new(DubArchiveManifest::default())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DubArchiveEntry {
    pub name: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubArchiveInspection {
    pub manifest: DubArchiveManifest,
    pub entries: Vec<DubArchiveEntry>,
    pub asset_count: usize,
    pub total_uncompressed_bytes: u64,
    pub archive_sha256: String,
}

pub fn is_dub_archive_path(path: impl AsRef<Path>) -> bool {
    path.as_ref()
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("meaisdub") || extension.eq_ignore_ascii_case("vxdub")
        })
}

pub fn validate_archive_member_path(name: &str) -> Result<PathBuf> {
    let invalid = |message: &str| {
        DubbingError::invalid_input("dub archive member path", format!("`{name}`: {message}"))
    };
    if name.is_empty()
        || name.starts_with(['/', '\\'])
        || name.as_bytes().get(1) == Some(&b':')
        || name.contains(['\\', '\0'])
        || name.chars().any(char::is_control)
    {
        return Err(invalid(
            "absolute paths, prefixes, backslashes, and controls are forbidden",
        ));
    }
    if name.split('/').any(|part| matches!(part, "." | "..")) {
        return Err(invalid(
            "current and parent directory components are forbidden",
        ));
    }
    let path = Path::new(name);
    if path.is_absolute() {
        return Err(invalid("absolute paths are forbidden"));
    }
    let mut components = path.components();
    let Some(first) = components.next() else {
        return Err(invalid("the path is empty"));
    };
    if !matches!(first, Component::Normal(_))
        || components.any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(invalid("only normal relative path components are allowed"));
    }
    if name.split('/').any(str::is_empty) {
        return Err(invalid("empty path components are forbidden"));
    }
    Ok(path.to_path_buf())
}

pub fn fingerprint_asset(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let mut file = File::open(path)
        .map_err(|error| DubbingError::io(format!("opening {}", path.display()), error))?;
    let size = file
        .metadata()
        .map_err(|error| {
            DubbingError::io(format!("reading metadata for {}", path.display()), error)
        })?
        .len();
    let mut digest = Sha256::new();
    let chunk = FINGERPRINT_CHUNK_BYTES.min(size);
    let mut head = vec![0_u8; chunk as usize];
    file.read_exact(&mut head)
        .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
    digest.update(&head);
    if size > FINGERPRINT_CHUNK_BYTES {
        file.seek(SeekFrom::Start(size - FINGERPRINT_CHUNK_BYTES))
            .map_err(|error| DubbingError::io(format!("seeking {}", path.display()), error))?;
        let mut tail = vec![0_u8; FINGERPRINT_CHUNK_BYTES as usize];
        file.read_exact(&mut tail)
            .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
        digest.update(&tail);
    } else {
        digest.update(&head);
    }
    digest.update(size.to_be_bytes());
    Ok(hex::encode(digest.finalize()))
}

pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let mut file = File::open(path)
        .map_err(|error| DubbingError::io(format!("opening {}", path.display()), error))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex::encode(digest.finalize()))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn pack_dub_archive(
    document: &DubArchive,
    destination: impl AsRef<Path>,
) -> Result<DubArchiveInspection> {
    document.validate()?;
    let destination = destination.as_ref();
    require_archive_extension(destination, true)?;
    if destination.is_file() {
        if let Ok(schema) = read_existing_schema(destination) {
            if schema > DUB_ARCHIVE_SCHEMA {
                return Err(schema_too_new(schema));
            }
        }
    }
    if let Some(parent) = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|error| DubbingError::io(format!("creating {}", parent.display()), error))?;
    }
    let temporary = destination.with_file_name(format!(
        ".{}.{}.tmp",
        destination
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("project.meaisdub"),
        Uuid::new_v4().simple()
    ));
    let write_result = write_archive(&temporary, document);
    if let Err(error) = write_result.and_then(|_| {
        fs::rename(&temporary, destination).map_err(|error| {
            DubbingError::io(format!("publishing {}", destination.display()), error)
        })
    }) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    inspect_dub_archive(destination)
}

pub fn inspect_dub_archive(path: impl AsRef<Path>) -> Result<DubArchiveInspection> {
    let path = path.as_ref();
    require_archive_extension(path, false)?;
    let (document, entries, total_uncompressed_bytes) = read_archive(path)?;
    let manifest = document.manifest;
    Ok(DubArchiveInspection {
        manifest,
        asset_count: entries
            .iter()
            .filter(|entry| entry.name.starts_with("assets/"))
            .count(),
        entries,
        total_uncompressed_bytes,
        archive_sha256: sha256_file(path)?,
    })
}

pub fn unpack_dub_archive(
    source: impl AsRef<Path>,
    destination_directory: impl AsRef<Path>,
) -> Result<DubArchive> {
    let source = source.as_ref();
    require_archive_extension(source, false)?;
    let (document, _, _) = read_archive(source)?;
    let destination_directory = destination_directory.as_ref();
    fs::create_dir_all(destination_directory).map_err(|error| {
        DubbingError::io(
            format!("creating {}", destination_directory.display()),
            error,
        )
    })?;
    let root = fs::canonicalize(destination_directory).map_err(|error| {
        DubbingError::io(
            format!("resolving {}", destination_directory.display()),
            error,
        )
    })?;
    safe_write(
        &root,
        Path::new(MIMETYPE_MEMBER),
        DUB_ARCHIVE_MIME.as_bytes(),
    )?;
    for (name, payload) in archive_json_members(&document)? {
        safe_write(&root, Path::new(name), &payload)?;
    }
    for (name, bytes) in document.assets.iter().chain(&document.extras) {
        let relative = validate_archive_member_path(name)?;
        safe_write(&root, &relative, bytes)?;
    }
    Ok(document)
}

fn read_archive(path: &Path) -> Result<(DubArchive, Vec<DubArchiveEntry>, u64)> {
    let file = File::open(path)
        .map_err(|error| DubbingError::io(format!("opening {}", path.display()), error))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
    if archive.is_empty() {
        return Err(DubbingError::parse("dub archive", "the archive is empty"));
    }
    let mut names = BTreeSet::new();
    for index in 0..archive.len() {
        let member = archive
            .by_index(index)
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
        let name = member
            .name()
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?
            .into_owned();
        if member.is_dir() {
            validate_archive_member_path(name.trim_end_matches('/'))?;
            continue;
        }
        validate_archive_member_path(&name)?;
        if !names.insert(name.clone()) {
            return Err(DubbingError::parse(
                "dub archive",
                format!("duplicate member `{name}`"),
            ));
        }
        if member.size() > MAX_ARCHIVE_MEMBER_BYTES {
            return Err(DubbingError::parse(
                "dub archive",
                format!("member `{name}` is too large"),
            ));
        }
    }
    {
        let mut mime = archive
            .by_index(0)
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
        let mime_name = mime
            .name()
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
        if mime_name != MIMETYPE_MEMBER || mime.compression() != CompressionMethod::Stored {
            return Err(DubbingError::parse(
                "dub archive",
                "mimetype must be the first member and stored uncompressed",
            ));
        }
        let mut bytes = Vec::new();
        mime.read_to_end(&mut bytes)
            .map_err(|error| DubbingError::io("reading archive mimetype", error))?;
        if bytes != DUB_ARCHIVE_MIME.as_bytes() {
            return Err(DubbingError::parse("dub archive", "incorrect mimetype"));
        }
    }
    if !names.contains("manifest.json") {
        return Err(DubbingError::parse(
            "dub archive",
            "manifest.json is missing",
        ));
    }
    let manifest: DubArchiveManifest = read_json_member(&mut archive, "manifest.json")?
        .ok_or_else(|| DubbingError::parse("dub archive", "manifest.json is missing"))?;
    check_schema(manifest.schema)?;
    let transcript =
        read_json_member::<Value>(&mut archive, "transcript.json")?.unwrap_or_else(empty_object);
    let translation =
        read_json_member::<Value>(&mut archive, "translation.json")?.unwrap_or_else(empty_object);
    let voices =
        read_json_member::<Value>(&mut archive, "voices.json")?.unwrap_or_else(empty_object);
    let job = read_json_member::<Value>(&mut archive, "job.json")?.unwrap_or_else(empty_object);
    for (name, value) in [
        ("transcript.json", &transcript),
        ("translation.json", &translation),
        ("voices.json", &voices),
        ("job.json", &job),
    ] {
        if !value.is_object() {
            return Err(DubbingError::parse(
                "dub archive",
                format!("{name} must be a JSON object"),
            ));
        }
    }
    let mut document = DubArchive {
        manifest,
        transcript,
        translation,
        voices,
        job,
        assets: BTreeMap::new(),
        extras: BTreeMap::new(),
    };
    let mut entries = Vec::new();
    let mut total = 0_u64;
    for index in 0..archive.len() {
        let member = archive
            .by_index(index)
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
        if member.is_dir() {
            continue;
        }
        let name = member
            .name()
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?
            .into_owned();
        let limit = if JSON_MEMBERS.contains(&name.as_str()) {
            MAX_JSON_MEMBER_BYTES
        } else {
            MAX_ARCHIVE_MEMBER_BYTES
        };
        let mut bytes = Vec::with_capacity(member.size().min(16 * 1024 * 1024) as usize);
        member
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| DubbingError::io(format!("reading archive member {name}"), error))?;
        if bytes.len() as u64 > limit {
            return Err(DubbingError::parse(
                "dub archive",
                format!("member `{name}` exceeds its size limit"),
            ));
        }
        total = total.saturating_add(bytes.len() as u64);
        entries.push(DubArchiveEntry {
            name: name.clone(),
            size_bytes: bytes.len() as u64,
            sha256: sha256_bytes(&bytes),
        });
        if name.starts_with("assets/") {
            document.assets.insert(name, bytes);
        } else if name != MIMETYPE_MEMBER && !JSON_MEMBERS.contains(&name.as_str()) {
            document.extras.insert(name, bytes);
        }
    }
    Ok((document, entries, total))
}

fn read_json_member<T: DeserializeOwned>(
    archive: &mut ZipArchive<File>,
    name: &str,
) -> Result<Option<T>> {
    let mut names = BTreeSet::new();
    for index in 0..archive.len() {
        let member = archive
            .by_index(index)
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
        let member_name = member
            .name()
            .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
        names.insert(member_name.into_owned());
    }
    if !names.contains(name) {
        return Ok(None);
    }
    let member = archive
        .by_name(name)
        .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
    if member.size() > MAX_JSON_MEMBER_BYTES {
        return Err(DubbingError::parse(
            "dub archive",
            format!("{name} is too large"),
        ));
    }
    let mut bytes = Vec::new();
    member
        .take(MAX_JSON_MEMBER_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| DubbingError::io(format!("reading {name}"), error))?;
    if bytes.is_empty() {
        return Ok(None);
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| DubbingError::parse("dub archive JSON", format!("{name}: {error}")))
}

fn read_existing_schema(path: &Path) -> Result<u32> {
    let file = File::open(path)
        .map_err(|error| DubbingError::io(format!("opening {}", path.display()), error))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
    let member = archive
        .by_name("manifest.json")
        .map_err(|error| DubbingError::parse("dub archive", error.to_string()))?;
    let mut bytes = Vec::new();
    member
        .take(MAX_JSON_MEMBER_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| DubbingError::io("reading existing archive manifest", error))?;
    let manifest: Value = serde_json::from_slice(&bytes)?;
    let schema = manifest
        .get("schema")
        .and_then(Value::as_u64)
        .and_then(|schema| u32::try_from(schema).ok())
        .ok_or_else(|| DubbingError::parse("dub archive schema", "missing numeric schema"))?;
    Ok(schema)
}

fn write_archive(path: &Path, document: &DubArchive) -> Result<()> {
    let file = File::create(path)
        .map_err(|error| DubbingError::io(format!("creating {}", path.display()), error))?;
    let mut archive = ZipWriter::new(file);
    let stored = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .unix_permissions(0o644);
    let deflated = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .unix_permissions(0o644);
    archive
        .start_file(MIMETYPE_MEMBER, stored)
        .map_err(|error| DubbingError::invalid_input("dub archive", error.to_string()))?;
    archive
        .write_all(DUB_ARCHIVE_MIME.as_bytes())
        .map_err(|error| DubbingError::io("writing archive mimetype", error))?;
    for (name, payload) in archive_json_members(document)? {
        archive
            .start_file(name, deflated)
            .map_err(|error| DubbingError::invalid_input("dub archive", error.to_string()))?;
        archive
            .write_all(&payload)
            .map_err(|error| DubbingError::io(format!("writing archive member {name}"), error))?;
    }
    for (name, bytes) in document.assets.iter().chain(&document.extras) {
        archive
            .start_file(name, deflated)
            .map_err(|error| DubbingError::invalid_input("dub archive", error.to_string()))?;
        archive
            .write_all(bytes)
            .map_err(|error| DubbingError::io(format!("writing archive member {name}"), error))?;
    }
    archive
        .finish()
        .map_err(|error| DubbingError::invalid_input("dub archive", error.to_string()))?;
    Ok(())
}

fn archive_json_members(document: &DubArchive) -> Result<Vec<(&'static str, Vec<u8>)>> {
    Ok(vec![
        ("manifest.json", json_bytes(&document.manifest)?),
        ("transcript.json", json_bytes(&document.transcript)?),
        ("translation.json", json_bytes(&document.translation)?),
        ("voices.json", json_bytes(&document.voices)?),
        ("job.json", json_bytes(&document.job)?),
    ])
}

fn json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn safe_write(root: &Path, relative: &Path, bytes: &[u8]) -> Result<()> {
    let relative = validate_archive_member_path(&relative.to_string_lossy())?;
    let destination = root.join(relative);
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| DubbingError::io(format!("creating {}", parent.display()), error))?;
        let resolved = fs::canonicalize(parent)
            .map_err(|error| DubbingError::io(format!("resolving {}", parent.display()), error))?;
        if !resolved.starts_with(root) {
            return Err(DubbingError::invalid_input(
                "dub archive extraction",
                "a member resolves outside the destination directory",
            ));
        }
    }
    let temporary = destination.with_file_name(format!(
        ".{}.{}.tmp",
        destination
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("asset"),
        Uuid::new_v4().simple()
    ));
    fs::write(&temporary, bytes)
        .map_err(|error| DubbingError::io(format!("writing {}", temporary.display()), error))?;
    if let Err(error) = fs::rename(&temporary, &destination) {
        let _ = fs::remove_file(&temporary);
        return Err(DubbingError::io(
            format!("publishing {}", destination.display()),
            error,
        ));
    }
    Ok(())
}

fn check_schema(schema: u32) -> Result<()> {
    if schema > DUB_ARCHIVE_SCHEMA {
        return Err(schema_too_new(schema));
    }
    if schema != DUB_ARCHIVE_SCHEMA {
        return Err(DubbingError::parse(
            "dub archive schema",
            format!("unsupported version {schema}; expected {DUB_ARCHIVE_SCHEMA}"),
        ));
    }
    Ok(())
}

fn schema_too_new(schema: u32) -> DubbingError {
    DubbingError::parse(
        "dub archive schema",
        format!(
            "version {schema} is newer than supported version {DUB_ARCHIVE_SCHEMA}; update MEAIS"
        ),
    )
}

fn require_archive_extension(path: &Path, writing: bool) -> Result<()> {
    let valid = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("meaisdub")
                || (!writing && extension.eq_ignore_ascii_case("vxdub"))
        });
    if valid {
        Ok(())
    } else if writing {
        Err(DubbingError::invalid_input(
            "dub archive path",
            format!("the destination must use the {DUB_ARCHIVE_EXTENSION} extension"),
        ))
    } else {
        Err(DubbingError::invalid_input(
            "dub archive path",
            "the file must have a supported dub-archive extension",
        ))
    }
}

fn archive_timestamp() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

fn empty_object() -> Value {
    Value::Object(serde_json::Map::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document() -> DubArchive {
        let mut document = DubArchive::default();
        document
            .manifest
            .extra
            .insert("target_language".into(), Value::String("ru".into()));
        document.transcript = serde_json::json!({"lines": [{"id": 1, "text": "Hello"}]});
        document.translation = serde_json::json!({"lines": [{"id": 1, "translation": "Привет"}]});
        document
            .add_asset("assets/voices/speaker.wav", b"reference audio".to_vec())
            .expect("asset");
        document
            .extras
            .insert("notes/readme.txt".into(), b"keep me".to_vec());
        document
    }

    #[test]
    fn fingerprint_hashes_head_tail_and_size() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("small.bin");
        fs::write(&path, b"abcdefghij").expect("small file");
        let mut expected = Sha256::new();
        expected.update(b"abcdefghij");
        expected.update(b"abcdefghij");
        expected.update(10_u64.to_be_bytes());
        assert_eq!(
            fingerprint_asset(&path).expect("fingerprint"),
            hex::encode(expected.finalize())
        );
        assert_eq!(
            sha256_file(&path).expect("full hash"),
            sha256_bytes(b"abcdefghij")
        );

        let large = directory.path().join("large.bin");
        let mut bytes = vec![0_u8; FINGERPRINT_CHUNK_BYTES as usize + 5];
        bytes[0] = 1;
        *bytes.last_mut().expect("nonempty") = 2;
        fs::write(&large, &bytes).expect("large file");
        let mut expected = Sha256::new();
        expected.update(&bytes[..FINGERPRINT_CHUNK_BYTES as usize]);
        expected.update(&bytes[5..]);
        expected.update((bytes.len() as u64).to_be_bytes());
        assert_eq!(
            fingerprint_asset(large).expect("large fingerprint"),
            hex::encode(expected.finalize())
        );
    }

    #[test]
    fn archive_round_trip_preserves_documents_assets_and_metadata() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("project.meaisdub");
        let original = document();
        let inspection = pack_dub_archive(&original, &path).expect("pack");
        assert_eq!(inspection.manifest.app.id, DUB_ARCHIVE_APP_ID);
        assert_eq!(inspection.manifest.app.name, DUB_ARCHIVE_APP_NAME);
        assert_eq!(inspection.asset_count, 1);
        let asset = inspection
            .entries
            .iter()
            .find(|entry| entry.name == "assets/voices/speaker.wav")
            .expect("asset entry");
        assert_eq!(asset.sha256, sha256_bytes(b"reference audio"));
        let raw = fs::read(&path).expect("archive bytes");
        assert_eq!(&raw[..4], b"PK\x03\x04");
        assert_eq!(&raw[8..10], b"\x00\x00");
        let file = File::open(&path).expect("archive");
        let mut zip = ZipArchive::new(file).expect("ZIP");
        assert_eq!(
            zip.by_index(0).expect("mimetype").compression(),
            CompressionMethod::Stored
        );
        let output = directory.path().join("unpacked");
        let unpacked = unpack_dub_archive(&path, &output).expect("unpack");
        assert_eq!(unpacked, original);
        assert_eq!(
            fs::read(output.join("assets/voices/speaker.wav")).expect("asset"),
            b"reference audio"
        );
        assert_eq!(
            fs::read(output.join("notes/readme.txt")).expect("extra"),
            b"keep me"
        );
        assert!(fs::read_to_string(output.join("manifest.json"))
            .expect("manifest")
            .contains("meais-dub"));
    }

    #[test]
    fn legacy_extension_is_accepted_for_reads() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let primary = directory.path().join("project.meaisdub");
        pack_dub_archive(&document(), &primary).expect("pack");
        let legacy = directory.path().join("project.vxdub");
        fs::rename(primary, &legacy).expect("rename");
        assert!(is_dub_archive_path(&legacy));
        assert_eq!(
            inspect_dub_archive(&legacy).expect("inspect").asset_count,
            1
        );
        assert!(pack_dub_archive(&document(), directory.path().join("new.vxdub")).is_err());
        assert!(pack_dub_archive(&document(), directory.path().join("new.zip")).is_err());
    }

    #[test]
    fn unsafe_member_paths_are_rejected_before_writing() {
        for path in [
            "../outside.txt",
            "assets/../../outside.txt",
            "/absolute.txt",
            "C:/absolute.txt",
            "assets\\..\\outside.txt",
            "assets/./file.wav",
        ] {
            assert!(
                validate_archive_member_path(path).is_err(),
                "accepted {path}"
            );
        }
        assert!(validate_archive_member_path("assets/voice/ref.wav").is_ok());
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut unsafe_document = document();
        unsafe_document
            .assets
            .insert("assets/../../outside.txt".into(), b"bad".to_vec());
        assert!(pack_dub_archive(&unsafe_document, directory.path().join("bad.meaisdub")).is_err());
        assert!(!directory.path().join("outside.txt").exists());
    }

    #[test]
    fn crafted_zip_slip_archive_is_rejected_on_unpack() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("crafted.meaisdub");
        write_raw_archive(&path, 1, Some(("assets/../../escaped.txt", b"bad")));
        let output = directory.path().join("output");
        assert!(unpack_dub_archive(&path, &output).is_err());
        assert!(!directory.path().join("escaped.txt").exists());
    }

    #[test]
    fn newer_and_older_schemas_are_rejected_without_overwrite() {
        let directory = tempfile::tempdir().expect("temporary directory");
        for schema in [0, 2] {
            let path = directory.path().join(format!("schema-{schema}.meaisdub"));
            write_raw_archive(&path, schema, None);
            let before = fs::read(&path).expect("raw archive");
            let error = inspect_dub_archive(&path)
                .expect_err("invalid schema")
                .to_string();
            assert!(error.contains(&format!("{schema}")));
            assert!(pack_dub_archive(&document(), &path).is_err() || schema == 0);
            if schema == 2 {
                assert_eq!(fs::read(&path).expect("archive"), before);
            }
        }
    }

    #[test]
    fn mimetype_must_be_first_stored_and_correct() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("wrong.meaisdub");
        let file = File::create(&path).expect("archive");
        let mut writer = ZipWriter::new(file);
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        writer
            .start_file(MIMETYPE_MEMBER, options)
            .expect("mimetype");
        writer
            .write_all(DUB_ARCHIVE_MIME.as_bytes())
            .expect("write");
        writer
            .start_file("manifest.json", options)
            .expect("manifest");
        writer
            .write_all(
                serde_json::to_string(&DubArchiveManifest::default())
                    .expect("JSON")
                    .as_bytes(),
            )
            .expect("write");
        writer.finish().expect("finish");
        assert!(inspect_dub_archive(path)
            .expect_err("compressed MIME")
            .to_string()
            .contains("uncompressed"));
    }

    fn write_raw_archive(path: &Path, schema: u32, extra: Option<(&str, &[u8])>) {
        let file = File::create(path).expect("archive");
        let mut writer = ZipWriter::new(file);
        let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        writer
            .start_file(MIMETYPE_MEMBER, stored)
            .expect("mimetype");
        writer
            .write_all(DUB_ARCHIVE_MIME.as_bytes())
            .expect("write MIME");
        let manifest = DubArchiveManifest {
            schema,
            ..DubArchiveManifest::default()
        };
        writer
            .start_file("manifest.json", stored)
            .expect("manifest");
        writer
            .write_all(serde_json::to_string(&manifest).expect("JSON").as_bytes())
            .expect("write manifest");
        if let Some((name, bytes)) = extra {
            writer.start_file(name, stored).expect("extra");
            writer.write_all(bytes).expect("write extra");
        }
        writer.finish().expect("finish");
    }
}
