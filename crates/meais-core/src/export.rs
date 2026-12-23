use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Component, Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use walkdir::WalkDir;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::persistence::replace_file;
use crate::MeaisPaths;

pub const PROJECT_EXPORT_SCHEMA: &str = "meais-project-export/1";
pub const METADATA_FILE_NAME: &str = "metadata.json";

#[derive(Debug, Error)]
pub enum ExportError {
    #[error("Nothing is available to export. Add finished book, image, or dubbing outputs and try again.")]
    NothingToExport,
    #[error("The project export was cancelled")]
    Cancelled,
    #[error("Unsafe archive member name `{0}`; use a relative, Windows-safe path without `..`")]
    UnsafeMemberName(String),
    #[error("Duplicate archive member name `{0}` refers to different output files")]
    DuplicateMemberName(String),
    #[error("Invalid project export output path: {0}")]
    InvalidOutputPath(String),
    #[error("I/O error while {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: io::Error,
    },
    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("Unable to serialize project export metadata: {0}")]
    Json(#[from] serde_json::Error),
}

impl ExportError {
    fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportKind {
    Book,
    Image,
    Dubbing,
}

impl ExportKind {
    pub const ALL: [Self; 3] = [Self::Book, Self::Image, Self::Dubbing];

    pub fn directory(self) -> &'static str {
        match self {
            Self::Book => "books",
            Self::Image => "images",
            Self::Dubbing => "dubbing",
        }
    }

    fn accepts(self, path: &Path) -> bool {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let extensions: &[&str] = match self {
            Self::Book => &[
                "epub", "pdf", "txt", "docx", "md", "fb2", "m4b", "mp3", "wav", "flac", "ogg",
                "aac", "m4a", "opus",
            ],
            Self::Image => &[
                "png", "jpg", "jpeg", "webp", "avif", "gif", "bmp", "tiff", "tif",
            ],
            Self::Dubbing => &[
                "mkv", "mp4", "webm", "mov", "avi", "m4v", "mp3", "wav", "m4a", "m4b", "aac",
                "flac", "ogg", "opus",
            ],
        };
        extensions.contains(&extension.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportFile {
    pub path: PathBuf,
    pub kind: ExportKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_name: Option<String>,
}

impl ExportFile {
    pub fn new(path: impl Into<PathBuf>, kind: ExportKind) -> Self {
        Self {
            path: path.into(),
            kind,
            archive_name: None,
        }
    }

    pub fn with_archive_name(mut self, archive_name: impl Into<String>) -> Self {
        self.archive_name = Some(archive_name.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportProjectRequest {
    pub output: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub books_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dubbing_dir: Option<PathBuf>,
    #[serde(default)]
    pub files: Vec<ExportFile>,
    #[serde(default)]
    pub models_used: Vec<String>,
    #[serde(default)]
    pub settings: Value,
    #[serde(default = "default_language")]
    pub language: String,
}

impl ExportProjectRequest {
    pub fn new(output: impl Into<PathBuf>) -> Self {
        Self {
            output: output.into(),
            books_dir: None,
            images_dir: None,
            dubbing_dir: None,
            files: Vec::new(),
            models_used: Vec::new(),
            settings: Value::Null,
            language: default_language(),
        }
    }

    pub fn with_default_directories(paths: &MeaisPaths, output: impl Into<PathBuf>) -> Self {
        let outputs = paths.home().join("outputs");
        let mut request = Self::new(output);
        request.books_dir = Some(outputs.join("books"));
        request.images_dir = Some(outputs.join("images"));
        request.dubbing_dir = Some(outputs.join("dubbing"));
        request
    }

    pub fn add_file(&mut self, path: impl Into<PathBuf>, kind: ExportKind) {
        self.files.push(ExportFile::new(path, kind));
    }
}

fn default_language() -> String {
    "en".into()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedFileMetadata {
    pub path: String,
    pub kind: ExportKind,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportMetadata {
    pub schema: String,
    pub meais_version: String,
    pub exported_at: DateTime<Utc>,
    pub included_files: Vec<ExportedFileMetadata>,
    pub absent: Vec<ExportKind>,
    pub models_used: Vec<String>,
    pub settings: Value,
    pub language: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportReport {
    pub output: PathBuf,
    pub metadata: ExportMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportProgress {
    pub completed: usize,
    pub total: usize,
    pub member: Option<String>,
}

#[derive(Debug)]
struct PendingFile {
    source: PathBuf,
    member: String,
    kind: ExportKind,
    size: u64,
}

pub fn export_project(request: &ExportProjectRequest) -> Result<ExportReport, ExportError> {
    export_project_with_progress(request, |_| Ok(()))
}

pub fn export_project_with_progress<F>(
    request: &ExportProjectRequest,
    mut progress: F,
) -> Result<ExportReport, ExportError>
where
    F: FnMut(ExportProgress) -> Result<(), ExportError>,
{
    validate_output_path(&request.output)?;
    let files = collect_files(request)?;
    if files.is_empty() {
        return Err(ExportError::NothingToExport);
    }

    progress(ExportProgress {
        completed: 0,
        total: files.len(),
        member: None,
    })?;

    let included_files = files
        .iter()
        .map(|file| ExportedFileMetadata {
            path: file.member.clone(),
            kind: file.kind,
            size: file.size,
        })
        .collect::<Vec<_>>();
    let present = files.iter().map(|file| file.kind).collect::<BTreeSet<_>>();
    let absent = ExportKind::ALL
        .into_iter()
        .filter(|kind| !present.contains(kind))
        .collect();
    let models_used = request
        .models_used
        .iter()
        .map(|model| model.trim())
        .filter(|model| !model.is_empty())
        .map(str::to_owned)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let metadata = ExportMetadata {
        schema: PROJECT_EXPORT_SCHEMA.into(),
        meais_version: env!("CARGO_PKG_VERSION").into(),
        exported_at: Utc::now(),
        included_files,
        absent,
        models_used,
        settings: request.settings.clone(),
        language: request.language.clone(),
    };
    let metadata_bytes = serde_json::to_vec_pretty(&metadata)?;

    let parent = request
        .output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|error| {
        ExportError::io(
            format!("creating export directory {}", parent.display()),
            error,
        )
    })?;
    let temporary = parent.join(format!(
        ".meais-export-{}-{}.tmp",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let mut cleanup = TemporaryFileCleanup(Some(temporary.clone()));
    let result = (|| {
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| {
                ExportError::io(
                    format!("creating temporary archive {}", temporary.display()),
                    error,
                )
            })?;
        let mut archive = ZipWriter::new(BufWriter::new(file));
        let options = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Deflated)
            .unix_permissions(0o644);
        for (index, file) in files.iter().enumerate() {
            archive.start_file(&file.member, options)?;
            let mut source = File::open(&file.source).map_err(|error| {
                ExportError::io(format!("reading output {}", file.source.display()), error)
            })?;
            io::copy(&mut source, &mut archive).map_err(|error| {
                ExportError::io(
                    format!("adding {} to the project archive", file.source.display()),
                    error,
                )
            })?;
            progress(ExportProgress {
                completed: index + 1,
                total: files.len(),
                member: Some(file.member.clone()),
            })?;
        }
        archive.start_file(METADATA_FILE_NAME, options)?;
        archive.write_all(&metadata_bytes).map_err(|error| {
            ExportError::io("adding metadata.json to the project archive", error)
        })?;
        let mut output = archive.finish()?;
        output.flush().map_err(|error| {
            ExportError::io(
                format!("flushing temporary archive {}", temporary.display()),
                error,
            )
        })?;
        output.get_ref().sync_all().map_err(|error| {
            ExportError::io(
                format!("syncing temporary archive {}", temporary.display()),
                error,
            )
        })?;
        drop(output);
        replace_file(&temporary, &request.output)
            .map_err(|error| ExportError::io("replacing the project archive", error))?;
        cleanup.0 = None;
        sync_parent(parent)
    })();
    result.map(|()| ExportReport {
        output: request.output.clone(),
        metadata,
    })
}

struct TemporaryFileCleanup(Option<PathBuf>);

impl Drop for TemporaryFileCleanup {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

fn collect_files(request: &ExportProjectRequest) -> Result<Vec<PendingFile>, ExportError> {
    let mut files = BTreeMap::<String, PendingFile>::new();
    for (kind, directory) in [
        (ExportKind::Book, request.books_dir.as_deref()),
        (ExportKind::Image, request.images_dir.as_deref()),
        (ExportKind::Dubbing, request.dubbing_dir.as_deref()),
    ] {
        if let Some(directory) = directory {
            collect_directory(kind, directory, &request.output, &mut files)?;
        }
    }
    for file in &request.files {
        collect_explicit_file(file, &request.output, &mut files)?;
    }
    Ok(files.into_values().collect())
}

fn collect_directory(
    kind: ExportKind,
    directory: &Path,
    output: &Path,
    files: &mut BTreeMap<String, PendingFile>,
) -> Result<(), ExportError> {
    if directory.as_os_str().is_empty() || !directory.exists() {
        return Ok(());
    }
    for entry in WalkDir::new(directory).follow_links(false) {
        let entry = entry.map_err(|error| {
            ExportError::io(
                format!("scanning output directory {}", directory.display()),
                match error.into_io_error() {
                    Some(error) => error,
                    None => io::Error::other("directory traversal failed"),
                },
            )
        })?;
        if !entry.file_type().is_file() || !kind.accepts(entry.path()) {
            continue;
        }
        if paths_match(entry.path(), output) {
            continue;
        }
        let relative = entry.path().strip_prefix(directory).map_err(|error| {
            ExportError::io(
                format!("relativizing output {}", entry.path().display()),
                io::Error::other(error),
            )
        })?;
        let member = member_from_relative(kind, relative)?;
        insert_file(entry.path().to_path_buf(), member, kind, files)?;
    }
    Ok(())
}

fn collect_explicit_file(
    file: &ExportFile,
    output: &Path,
    files: &mut BTreeMap<String, PendingFile>,
) -> Result<(), ExportError> {
    if file.path.as_os_str().is_empty() || paths_match(&file.path, output) {
        return Ok(());
    }
    let metadata = match fs::symlink_metadata(&file.path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(ExportError::io(
                format!("inspecting output {}", file.path.display()),
                error,
            ));
        }
    };
    if !metadata.is_file() || !file.kind.accepts(&file.path) {
        return Ok(());
    }
    let member = match &file.archive_name {
        Some(name) => sanitize_archive_member_name(name)?,
        None => member_from_relative(
            file.kind,
            file.path.file_name().map(Path::new).ok_or_else(|| {
                ExportError::UnsafeMemberName(file.path.to_string_lossy().into_owned())
            })?,
        )?,
    };
    insert_file(file.path.clone(), member, file.kind, files)
}

fn insert_file(
    source: PathBuf,
    member: String,
    kind: ExportKind,
    files: &mut BTreeMap<String, PendingFile>,
) -> Result<(), ExportError> {
    let size = fs::symlink_metadata(&source)
        .map_err(|error| ExportError::io(format!("sizing output {}", source.display()), error))?
        .len();
    if let Some(existing) = files.get(&member) {
        if paths_match(&existing.source, &source) {
            return Ok(());
        }
        return Err(ExportError::DuplicateMemberName(member));
    }
    files.insert(
        member.clone(),
        PendingFile {
            source,
            member,
            kind,
            size,
        },
    );
    Ok(())
}

fn member_from_relative(kind: ExportKind, relative: &Path) -> Result<String, ExportError> {
    let mut member = kind.directory().to_owned();
    for component in relative.components() {
        match component {
            Component::Normal(component) => {
                let component = component.to_str().ok_or_else(|| {
                    ExportError::UnsafeMemberName(relative.to_string_lossy().into_owned())
                })?;
                member.push('/');
                member.push_str(component);
            }
            _ => {
                return Err(ExportError::UnsafeMemberName(
                    relative.to_string_lossy().into_owned(),
                ));
            }
        }
    }
    sanitize_archive_member_name(&member)
}

pub fn sanitize_archive_member_name(name: &str) -> Result<String, ExportError> {
    let invalid = name.is_empty()
        || name.starts_with('/')
        || name.contains('\\')
        || name.contains(':')
        || name.chars().any(|character| {
            character.is_control() || matches!(character, '<' | '>' | '"' | '|' | '?' | '*')
        });
    if invalid {
        return Err(ExportError::UnsafeMemberName(name.into()));
    }
    for component in name.split('/') {
        let stem = component
            .split('.')
            .next()
            .unwrap_or_default()
            .to_ascii_uppercase();
        let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || (stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && matches!(stem.as_bytes()[3], b'1'..=b'9'));
        if component.is_empty()
            || component == "."
            || component == ".."
            || component.ends_with(['.', ' '])
            || reserved
        {
            return Err(ExportError::UnsafeMemberName(name.into()));
        }
    }
    Ok(name.into())
}

fn validate_output_path(output: &Path) -> Result<(), ExportError> {
    if output.as_os_str().is_empty() || output.file_name().is_none() {
        return Err(ExportError::InvalidOutputPath(
            "choose an archive file name".into(),
        ));
    }
    if output.is_dir() {
        return Err(ExportError::InvalidOutputPath(format!(
            "{} is a directory",
            output.display()
        )));
    }
    Ok(())
}

fn paths_match(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }
    match (fs::canonicalize(left), fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => absolute_path(left) == absolute_path(right),
    }
}

fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    }
}

#[cfg(unix)]
fn sync_parent(parent: &Path) -> Result<(), ExportError> {
    File::open(parent)
        .and_then(|directory| directory.sync_all())
        .map_err(|error| {
            ExportError::io(
                format!("syncing export directory {}", parent.display()),
                error,
            )
        })
}

#[cfg(not(unix))]
fn sync_parent(_parent: &Path) -> Result<(), ExportError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use serde_json::json;
    use zip::ZipArchive;

    use super::*;

    fn request(output: &Path) -> ExportProjectRequest {
        let mut request = ExportProjectRequest::new(output);
        request.models_used = vec!["image-model".into(), "chat-model".into()];
        request.settings = json!({"canvas": {"width": 1024}});
        request.language = "ru".into();
        request
    }

    fn metadata(archive: &mut ZipArchive<File>) -> ExportMetadata {
        let mut bytes = Vec::new();
        archive
            .by_name(METADATA_FILE_NAME)
            .expect("metadata member")
            .read_to_end(&mut bytes)
            .expect("read metadata");
        serde_json::from_slice(&bytes).expect("decode metadata")
    }

    #[test]
    fn archive_contains_finished_outputs_and_complete_metadata() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let books = directory.path().join("books");
        let images = directory.path().join("images");
        let dubbing = directory.path().join("dubbing");
        fs::create_dir_all(books.join("nested")).unwrap();
        fs::create_dir_all(&images).unwrap();
        fs::create_dir_all(&dubbing).unwrap();
        fs::write(books.join("nested/book.epub"), b"epub").unwrap();
        fs::write(books.join("project.json"), b"not a finished book").unwrap();
        fs::write(images.join("cover.PNG"), b"png").unwrap();
        fs::write(images.join("notes.txt"), b"not an image").unwrap();
        fs::write(dubbing.join("dubbed.mkv"), b"video").unwrap();
        fs::write(dubbing.join("dubbed.wav"), b"audio").unwrap();
        let output = directory.path().join("result.zip");
        let mut request = request(&output);
        request.books_dir = Some(books);
        request.images_dir = Some(images);
        request.dubbing_dir = Some(dubbing);

        let report = export_project(&request).expect("export project");
        let mut archive = ZipArchive::new(File::open(&output).expect("open archive")).unwrap();
        let mut names = (0..archive.len())
            .map(|index| {
                archive
                    .by_index(index)
                    .unwrap()
                    .name()
                    .unwrap()
                    .into_owned()
            })
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(
            names,
            vec![
                "books/nested/book.epub",
                "dubbing/dubbed.mkv",
                "dubbing/dubbed.wav",
                "images/cover.PNG",
                "metadata.json",
            ]
        );
        assert_eq!(report.metadata.schema, PROJECT_EXPORT_SCHEMA);
        assert_eq!(report.metadata.meais_version, env!("CARGO_PKG_VERSION"));
        assert_eq!(report.metadata.language, "ru");
        assert_eq!(
            report.metadata.models_used,
            vec!["chat-model", "image-model"]
        );
        assert_eq!(report.metadata.settings["canvas"]["width"], 1024);
        assert!(report.metadata.absent.is_empty());
        assert_eq!(report.metadata.included_files.len(), 4);
        assert!(report
            .metadata
            .included_files
            .iter()
            .any(|file| file.path == "books/nested/book.epub"
                && file.kind == ExportKind::Book
                && file.size == 4));
        assert_eq!(metadata(&mut archive), report.metadata);
    }

    #[test]
    fn subset_export_omits_and_marks_missing_sections() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let image = directory.path().join("image.png");
        fs::write(&image, b"image").unwrap();
        let output = directory.path().join("images-only.zip");
        let mut request = request(&output);
        request.add_file(&image, ExportKind::Image);

        let report = export_project(&request).expect("image-only export");
        assert_eq!(
            report.metadata.absent,
            vec![ExportKind::Book, ExportKind::Dubbing]
        );
        assert_eq!(report.metadata.included_files.len(), 1);
        let mut archive = ZipArchive::new(File::open(output).unwrap()).unwrap();
        assert!(archive.by_name("images/image.png").is_ok());
        assert_eq!(archive.len(), 2);
    }

    #[test]
    fn empty_export_fails_without_creating_an_archive() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let output = directory.path().join("empty.zip");
        let error = export_project(&request(&output)).expect_err("empty export must fail");
        assert!(matches!(error, ExportError::NothingToExport));
        assert!(error.to_string().contains("Nothing is available"));
        assert!(!output.exists());
    }

    #[test]
    fn atomic_export_replaces_output_and_preserves_it_on_validation_failure() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let output = directory.path().join("project.zip");
        fs::write(&output, b"previous archive").unwrap();
        let mut invalid = request(&output);
        invalid.add_file(directory.path().join("missing.png"), ExportKind::Image);
        invalid.files[0].archive_name = Some("../escape.png".into());
        assert!(export_project(&invalid).is_err());
        assert_eq!(fs::read(&output).unwrap(), b"previous archive");

        let image = directory.path().join("image.png");
        fs::write(&image, b"new image").unwrap();
        let mut valid = request(&output);
        valid.add_file(image, ExportKind::Image);
        export_project(&valid).expect("replace archive");
        assert!(ZipArchive::new(File::open(&output).unwrap()).is_ok());
        let temporary_files = fs::read_dir(directory.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp"))
            .count();
        assert_eq!(temporary_files, 0);
    }

    #[test]
    fn unsafe_and_windows_specific_member_names_are_rejected() {
        for name in [
            "/absolute.png",
            "../escape.png",
            "images/../../escape.png",
            "images//empty.png",
            "images/./image.png",
            r"C:\outputs\image.png",
            r"images\image.png",
            "images/bad?.png",
            "images/CON.png",
            "images/com1",
            "images/trailing.",
            "images/trailing ",
            "images/colon:name.png",
        ] {
            assert!(
                sanitize_archive_member_name(name).is_err(),
                "accepted unsafe name {name}"
            );
        }
    }

    #[test]
    fn portable_member_names_work_on_every_host_platform() {
        for name in [
            "books/Книга.epub",
            "images/result 1.png",
            "dubbing/final-dub.mkv",
        ] {
            assert_eq!(sanitize_archive_member_name(name).unwrap(), name);
        }
        assert!(sanitize_archive_member_name("images/COM10.png").is_ok());
        assert!(sanitize_archive_member_name("images/normal.txt").is_ok());
    }

    #[test]
    fn progress_reports_every_included_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let image = directory.path().join("image.png");
        fs::write(&image, b"image").unwrap();
        let output = directory.path().join("progress.zip");
        let mut request = request(&output);
        request.add_file(image, ExportKind::Image);
        let mut events = Vec::new();
        export_project_with_progress(&request, |event| {
            events.push(event);
            Ok(())
        })
        .expect("export with progress");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].completed, 0);
        assert_eq!(events[0].total, 1);
        assert_eq!(events[1].completed, 1);
        assert_eq!(events[1].member.as_deref(), Some("images/image.png"));
    }
}
