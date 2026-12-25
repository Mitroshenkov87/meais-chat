use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use meais_core::mdl::LicenseInfo;
use meais_core::provenance::{MediaKind, ProvenanceRecord};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::audiobook::model::{AudioSegmentRef, BookProject, ExportFormat};
use crate::{BooksError, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssemblySpec {
    pub project_id: Uuid,
    pub output_path: PathBuf,
    pub format: ExportFormat,
    pub sample_rate: u32,
    pub channels: u16,
    pub loudness_target_lufs: f32,
    pub paragraph_silence_ms: u64,
    pub chapter_silence_ms: u64,
    pub chapters: Vec<ChapterAssembly>,
}

impl AssemblySpec {
    pub fn from_project(
        project: &BookProject,
        output_path: impl Into<PathBuf>,
        format: ExportFormat,
    ) -> Self {
        Self {
            project_id: project.id,
            output_path: output_path.into(),
            format,
            sample_rate: 48_000,
            channels: 2,
            loudness_target_lufs: -16.0,
            paragraph_silence_ms: 850,
            chapter_silence_ms: 1_800,
            chapters: project
                .chapters
                .iter()
                .map(|chapter| ChapterAssembly {
                    id: chapter.id,
                    title: chapter.title.clone(),
                    index: chapter.index,
                    chapter_audio: chapter.audio.clone(),
                    paragraphs: chapter
                        .paragraphs
                        .iter()
                        .flat_map(|paragraph| paragraph.audio_segments.clone())
                        .collect(),
                })
                .collect(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.output_path.as_os_str().is_empty() {
            return Err(BooksError::invalid_input(
                "assembly specification",
                "an output path is required",
            ));
        }
        if self.sample_rate < 8_000 || self.channels == 0 || self.channels > 2 {
            return Err(BooksError::invalid_input(
                "assembly specification",
                "sample rate must be at least 8000 Hz and channels must be one or two",
            ));
        }
        if !self.loudness_target_lufs.is_finite()
            || !(-40.0..=-5.0).contains(&self.loudness_target_lufs)
        {
            return Err(BooksError::invalid_input(
                "assembly specification",
                "loudness target must be between -40 and -5 LUFS",
            ));
        }
        if self.chapters.is_empty() {
            return Err(BooksError::invalid_input(
                "assembly specification",
                "at least one chapter is required",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChapterAssembly {
    pub id: Uuid,
    pub title: String,
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapter_audio: Option<AudioSegmentRef>,
    #[serde(default)]
    pub paragraphs: Vec<AudioSegmentRef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
pub enum AssemblyItem {
    Audio(AudioSegmentRef),
    Silence { duration_ms: u64 },
}

impl AssemblyItem {
    pub fn duration_ms(&self) -> u64 {
        match self {
            Self::Audio(audio) => audio.duration_ms,
            Self::Silence { duration_ms } => *duration_ms,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChapterMarker {
    pub chapter_id: Uuid,
    pub title: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssemblyPlan {
    pub spec: AssemblySpec,
    pub items: Vec<AssemblyItem>,
    pub markers: Vec<ChapterMarker>,
    pub total_duration_ms: u64,
}

#[derive(Debug, Clone, Default)]
pub struct AssemblyPlanner;

impl AssemblyPlanner {
    pub fn plan_chapters(
        project: &BookProject,
        output_directory: impl AsRef<Path>,
        format: ExportFormat,
    ) -> Result<Vec<AssemblyPlan>> {
        let output_directory = output_directory.as_ref();
        let mut plans = Vec::with_capacity(project.chapters.len());
        for chapter in &project.chapters {
            let mut spec = AssemblySpec::from_project(project, PathBuf::new(), format);
            spec.chapters.retain(|item| item.id == chapter.id);
            spec.output_path = output_directory.join(format!(
                "{:03}-{}.{}",
                chapter.index + 1,
                safe_filename(&chapter.title),
                format.extension()
            ));
            plans.push(Self::plan(spec)?);
        }
        Ok(plans)
    }

    pub fn plan(spec: AssemblySpec) -> Result<AssemblyPlan> {
        spec.validate()?;
        let mut chapters: Vec<_> = spec.chapters.clone();
        chapters.sort_by_key(|chapter| chapter.index);
        let mut items = Vec::new();
        let mut markers = Vec::new();
        let mut cursor = 0_u64;

        for (chapter_position, chapter) in chapters.iter().enumerate() {
            let clips: Vec<AudioSegmentRef> = if let Some(audio) = &chapter.chapter_audio {
                vec![audio.clone()]
            } else {
                chapter.paragraphs.clone()
            };
            if clips.is_empty() {
                return Err(BooksError::InvalidState(format!(
                    "chapter `{}` has no narrated audio",
                    chapter.title
                )));
            }
            let start_ms = cursor;
            let clip_count = clips.len();
            for (clip_index, clip) in clips.into_iter().enumerate() {
                if clip.duration_ms == 0 {
                    return Err(BooksError::invalid_input(
                        "audio segment",
                        format!("{} has zero duration", clip.path.display()),
                    ));
                }
                cursor = cursor.saturating_add(clip.duration_ms);
                items.push(AssemblyItem::Audio(clip));
                if clip_index + 1 < clip_count && chapter.chapter_audio.is_none() {
                    cursor = cursor.saturating_add(spec.paragraph_silence_ms);
                    items.push(AssemblyItem::Silence {
                        duration_ms: spec.paragraph_silence_ms,
                    });
                }
            }
            markers.push(ChapterMarker {
                chapter_id: chapter.id,
                title: chapter.title.clone(),
                start_ms,
                end_ms: cursor,
            });
            if chapter_position + 1 < chapters.len() {
                cursor = cursor.saturating_add(spec.chapter_silence_ms);
                items.push(AssemblyItem::Silence {
                    duration_ms: spec.chapter_silence_ms,
                });
            }
        }
        Ok(AssemblyPlan {
            spec,
            items,
            markers,
            total_duration_ms: cursor,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportFileSpec {
    pub path: PathBuf,
    pub contents: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportCommandSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub output_path: PathBuf,
    pub support_files: Vec<ExportFileSpec>,
}

impl ExportCommandSpec {
    pub fn write_support_files(&self) -> Result<()> {
        for file in &self.support_files {
            if let Some(parent) = file.path.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    BooksError::io(format!("creating {}", parent.display()), error)
                })?;
            }
            fs::write(&file.path, &file.contents).map_err(|error| {
                BooksError::io(format!("writing {}", file.path.display()), error)
            })?;
        }
        Ok(())
    }
}

pub(crate) fn ffmpeg_loudness_filter(loudness_target_lufs: f32, format: ExportFormat) -> String {
    if matches!(format, ExportFormat::M4b | ExportFormat::Opus) {
        // Leave headroom for lossy reconstruction and clamp inter-sample peaks
        // before the encoder; loudnorm's -1.5 dBTP ceiling alone was exceeded
        // by Opus in the live RTX 4090 export.
        format!(
            "loudnorm=I={loudness_target_lufs}:TP=-2.0:LRA=11,alimiter=limit=0.84:level=false:asc=true"
        )
    } else {
        format!("loudnorm=I={loudness_target_lufs}:TP=-1.5:LRA=11")
    }
}

pub fn ffmpeg_export_command(plan: &AssemblyPlan) -> Result<ExportCommandSpec> {
    if plan.items.is_empty() {
        return Err(BooksError::InvalidState(
            "the assembly plan is empty".into(),
        ));
    }
    let spec = &plan.spec;
    let mut args = vec!["-y".into()];
    let mut input_labels = Vec::new();
    let channel_layout = if spec.channels == 1 { "mono" } else { "stereo" };

    for (index, item) in plan.items.iter().enumerate() {
        match item {
            AssemblyItem::Audio(audio) => {
                args.push("-i".into());
                args.push(audio.path.to_string_lossy().into_owned());
            }
            AssemblyItem::Silence { .. } => {
                args.extend([
                    "-f".into(),
                    "lavfi".into(),
                    "-i".into(),
                    format!("anullsrc=r={}:cl={channel_layout}", spec.sample_rate),
                ]);
            }
        }
        input_labels.push(format!("[segment{index}]"));
    }

    let metadata_path = PathBuf::from(format!(
        "{}.chapters.ffmeta",
        spec.output_path.to_string_lossy()
    ));
    let metadata_index = plan.items.len();
    args.extend([
        "-f".into(),
        "ffmetadata".into(),
        "-i".into(),
        metadata_path.to_string_lossy().into_owned(),
    ]);

    let mut filters = Vec::new();
    for (index, item) in plan.items.iter().enumerate() {
        let duration_filter = match item {
            AssemblyItem::Silence { duration_ms } => {
                format!(",atrim=duration={}", *duration_ms as f64 / 1_000.0)
            }
            AssemblyItem::Audio(_) => String::new(),
        };
        filters.push(format!(
            "[{index}:a]aresample={},aformat=sample_fmts=fltp:channel_layouts={channel_layout}{duration_filter}[segment{index}]",
            spec.sample_rate
        ));
    }
    let loudness = ffmpeg_loudness_filter(spec.loudness_target_lufs, spec.format);
    filters.push(format!(
        "{}concat=n={}:v=0:a=1,{loudness},aresample=48000[output]",
        input_labels.concat(),
        plan.items.len(),
    ));
    args.extend([
        "-filter_complex".into(),
        filters.join(";"),
        "-map".into(),
        "[output]".into(),
        "-map_metadata".into(),
        metadata_index.to_string(),
        "-map_chapters".into(),
        metadata_index.to_string(),
    ]);
    args.extend([
        "-ar".into(),
        "48000".into(),
        "-ac".into(),
        spec.channels.to_string(),
    ]);
    args.extend(codec_arguments(spec.format));
    args.push(spec.output_path.to_string_lossy().into_owned());

    Ok(ExportCommandSpec {
        program: PathBuf::from("ffmpeg"),
        args,
        output_path: spec.output_path.clone(),
        support_files: vec![ExportFileSpec {
            path: metadata_path,
            contents: ffmetadata(&plan.markers),
        }],
    })
}

#[derive(Debug, Clone)]
pub struct AssemblyProvenance {
    pub app_version: String,
    pub model_id: String,
    pub model_sha256: String,
    pub prompt_hash: String,
    pub license: LicenseInfo,
}

pub fn generate_provenance(
    plan: &AssemblyPlan,
    provenance: &AssemblyProvenance,
) -> Result<ProvenanceRecord> {
    let mut source_hashes = BTreeMap::new();
    for item in &plan.items {
        let AssemblyItem::Audio(audio) = item else {
            continue;
        };
        let hash = match &audio.sha256 {
            Some(hash) => hash.clone(),
            None => {
                let bytes = fs::read(&audio.path).map_err(|error| {
                    BooksError::io(
                        format!("reading audio segment {}", audio.path.display()),
                        error,
                    )
                })?;
                hex::encode(Sha256::digest(&bytes))
            }
        };
        source_hashes.insert(audio.path.to_string_lossy().into_owned(), hash);
    }
    let mut parameters = BTreeMap::<String, Value>::new();
    parameters.insert("format".into(), json!(plan.spec.format));
    parameters.insert("sample_rate".into(), json!(plan.spec.sample_rate));
    parameters.insert("channels".into(), json!(plan.spec.channels));
    parameters.insert(
        "loudness_target_lufs".into(),
        json!(plan.spec.loudness_target_lufs),
    );
    parameters.insert(
        "paragraph_silence_ms".into(),
        json!(plan.spec.paragraph_silence_ms),
    );
    parameters.insert(
        "chapter_silence_ms".into(),
        json!(plan.spec.chapter_silence_ms),
    );
    parameters.insert("total_duration_ms".into(), json!(plan.total_duration_ms));
    Ok(ProvenanceRecord::new(
        provenance.app_version.clone(),
        "books",
        MediaKind::Audio,
        provenance.model_id.clone(),
        provenance.model_sha256.clone(),
        provenance.prompt_hash.clone(),
        parameters,
        source_hashes,
        provenance.license.clone(),
    ))
}

pub fn write_provenance_sidecar(
    path: impl AsRef<Path>,
    record: &ProvenanceRecord,
) -> Result<PathBuf> {
    Ok(record.write_sidecar(path)?)
}

fn codec_arguments(format: ExportFormat) -> Vec<String> {
    match format {
        ExportFormat::Mp3 => vec![
            "-c:a".into(),
            "libmp3lame".into(),
            "-q:a".into(),
            "2".into(),
        ],
        ExportFormat::Opus => vec!["-c:a".into(), "libopus".into(), "-b:a".into(), "96k".into()],
        ExportFormat::Flac => vec!["-c:a".into(), "flac".into()],
        ExportFormat::M4b => vec![
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "128k".into(),
            "-movflags".into(),
            "+faststart".into(),
        ],
        ExportFormat::Wav => vec!["-c:a".into(), "pcm_s16le".into()],
    }
}

fn ffmetadata(markers: &[ChapterMarker]) -> String {
    let mut output = String::from(";FFMETADATA1\n");
    for marker in markers {
        output.push_str("[CHAPTER]\nTIMEBASE=1/1000\n");
        output.push_str(&format!(
            "START={}\nEND={}\n",
            marker.start_ms, marker.end_ms
        ));
        output.push_str(&format!("title={}\n", escape_ffmetadata(&marker.title)));
    }
    output
}

fn safe_filename(value: &str) -> String {
    let value: String = value
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else if character.is_whitespace() {
                '-'
            } else {
                '_'
            }
        })
        .collect();
    let value = value.trim_matches(['-', '_']);
    if value.is_empty() {
        "chapter".into()
    } else {
        value.into()
    }
}

fn escape_ffmetadata(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        if matches!(character, '=' | ';' | '#' | '\\' | '\n' | '\r') {
            escaped.push('\\');
        }
        if !matches!(character, '\n' | '\r') {
            escaped.push(character);
        }
    }
    escaped
}
