use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_books::audiobook::assembly::{AssemblyPlanner, AssemblySpec};
use meais_books::audiobook::audio::inspect_audio;
use meais_books::audiobook::cleanup::cleanup_intermediate_files;
use meais_books::audiobook::export_run::{
    execute_export, execute_wav_files, ExportOptions, ExportRunResult,
};
use meais_books::audiobook::ingest::ingest_book;
use meais_books::audiobook::model::{AudioSegmentRef, BookProject, Chapter, ExportFormat};
use meais_books::audiobook::russian::StressDictionary;
use meais_books::plotweaver::bible::PlotProject;
use meais_books::plotweaver::continuity::ContinuityChecker;
use meais_books::plotweaver::export::render_markdown;
use meais_books::plotweaver::workflow::build_outline_prompt;
use meais_core::MeaisPaths;
use serde_json::json;

use crate::output::emit;

#[derive(Debug, Args)]
pub struct BooksArgs {
    #[command(subcommand)]
    command: BooksCommand,
}

#[derive(Debug, Subcommand)]
enum BooksCommand {
    Audiobook {
        path: Option<PathBuf>,
        #[arg(long, default_value = "audiobook.m4b")]
        output: PathBuf,
        #[arg(long, default_value = "m4b")]
        format: String,
        #[arg(long)]
        russian_stress: bool,
        #[arg(long, help = "Execute audio export instead of only planning it")]
        execute: bool,
        #[arg(
            long = "input-wavs",
            visible_alias = "input-wav",
            value_delimiter = ',',
            num_args = 1..,
            help = "Chapter WAV files to export, in reading order"
        )]
        input_wavs: Vec<PathBuf>,
        #[arg(
            long,
            help = "Load a saved BookProject JSON containing audio references"
        )]
        project: Option<PathBuf>,
        #[arg(
            long = "chapter-title",
            help = "Title for each input WAV, in reading order"
        )]
        chapter_titles: Vec<String>,
        #[arg(long, help = "Disable the ffmpeg loudnorm pass for compressed exports")]
        no_loudnorm: bool,
    },
    Plotweaver {
        #[arg(long, help = "Load an existing Plotweaver JSON project")]
        project: Option<PathBuf>,
        #[arg(long, default_value = "Untitled story")]
        title: String,
        #[arg(long, default_value = "")]
        premise: String,
        #[arg(long, default_value_t = 12)]
        desired_chapters: usize,
        #[arg(long, default_value = "markdown")]
        export: String,
    },
}

pub async fn run(args: BooksArgs, paths: &MeaisPaths, json_output: bool) -> Result<()> {
    match args.command {
        BooksCommand::Audiobook {
            path,
            output,
            format,
            russian_stress,
            execute,
            input_wavs,
            project,
            chapter_titles,
            no_loudnorm,
        } => audiobook(
            path,
            output,
            &format,
            russian_stress,
            execute,
            input_wavs,
            project,
            chapter_titles,
            no_loudnorm,
            json_output,
        ),
        BooksCommand::Plotweaver {
            project,
            title,
            premise,
            desired_chapters,
            export,
        } => plotweaver(
            paths,
            project,
            title,
            premise,
            desired_chapters,
            &export,
            json_output,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn audiobook(
    path: Option<PathBuf>,
    output: PathBuf,
    format: &str,
    russian_stress: bool,
    execute: bool,
    mut input_wavs: Vec<PathBuf>,
    project_path: Option<PathBuf>,
    chapter_titles: Vec<String>,
    no_loudnorm: bool,
    json_output: bool,
) -> Result<()> {
    let format = parse_export_format(format)?;
    let direct_wav = path.as_ref().is_some_and(|path| {
        path.extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
    });
    if execute && direct_wav && input_wavs.is_empty() {
        input_wavs.push(path.clone().expect("a direct WAV path was checked"));
    }
    let project = if let Some(project_path) = project_path {
        let bytes = std::fs::read(&project_path)
            .with_context(|| format!("reading project {}", project_path.display()))?;
        serde_json::from_slice::<BookProject>(&bytes)
            .with_context(|| format!("parsing project {}", project_path.display()))?
    } else if let Some(path) = path.filter(|_| !execute || !direct_wav || input_wavs.is_empty()) {
        ingest_book(&path).context("ingesting audiobook source")?
    } else {
        let title = input_wavs
            .first()
            .and_then(|path| path.file_stem())
            .and_then(|stem| stem.to_str())
            .unwrap_or("Audiobook");
        let mut project = BookProject::new(Default::default());
        project.metadata.title = title.to_owned();
        project.chapters = input_wavs
            .iter()
            .enumerate()
            .map(|(index, path)| {
                let metadata = inspect_audio(path)?;
                let mut chapter = Chapter::new(
                    chapter_titles
                        .get(index)
                        .cloned()
                        .unwrap_or_else(|| format!("Chapter {}", index + 1)),
                    Vec::new(),
                );
                chapter.audio = Some(AudioSegmentRef::new(
                    path,
                    metadata.duration_ms,
                    metadata.sample_rate,
                    metadata.channels,
                ));
                anyhow::Ok(chapter)
            })
            .collect::<Result<Vec<_>>>()?;
        project.reindex();
        project
    };
    project.validate().context("validating audiobook project")?;
    let spec = AssemblySpec::from_project(&project, output, format);
    spec.validate().context("validating audiobook assembly")?;
    let assembly = AssemblyPlanner::plan(spec.clone());
    let export_result = if execute {
        Some(if input_wavs.is_empty() {
            let result = execute_export(&spec).context("executing audiobook export")?;
            if let Some(root) = spec.output_path.parent() {
                let candidates = spec
                    .chapters
                    .iter()
                    .flat_map(|chapter| {
                        chapter
                            .chapter_audio
                            .iter()
                            .map(|audio| audio.path.clone())
                            .chain(chapter.paragraphs.iter().map(|p| p.path.clone()))
                    })
                    .collect::<Vec<_>>();
                let _ = cleanup_intermediate_files(
                    root,
                    &candidates,
                    std::slice::from_ref(&result.output_path),
                );
            }
            result
        } else {
            let mut options = ExportOptions::from_spec(&spec);
            options.use_loudnorm = !no_loudnorm;
            let titles = if chapter_titles.is_empty() {
                project
                    .chapters
                    .iter()
                    .map(|chapter| chapter.title.clone())
                    .collect()
            } else {
                chapter_titles
            };
            execute_wav_files(&input_wavs, &titles, &spec.output_path, format, options)
                .context("executing audiobook export")?
        })
    } else {
        None
    };
    let preview = project
        .chapters
        .first()
        .and_then(|chapter| chapter.paragraphs.first())
        .map(|paragraph| {
            if russian_stress {
                StressDictionary::russian_defaults().apply_pronunciation(&paragraph.text)
            } else {
                paragraph.text.clone()
            }
        })
        .unwrap_or_default();
    let paragraphs = project
        .chapters
        .iter()
        .map(|chapter| chapter.paragraphs.len())
        .sum::<usize>();
    let human = audiobook_summary(
        &project,
        paragraphs,
        &spec,
        &assembly,
        export_result.as_ref(),
        execute,
    );
    let value = json!({
        "project": project,
        "assembly_spec": spec,
        "assembly_plan": assembly.as_ref().ok(),
        "assembly_error": assembly.as_ref().err().map(ToString::to_string),
        "paragraph_count": paragraphs,
        "preview": preview,
        "export_result": export_result,
    });
    emit(json_output, "books audiobook", value, human)
}

fn audiobook_summary(
    project: &BookProject,
    paragraphs: usize,
    spec: &AssemblySpec,
    assembly: &meais_books::Result<meais_books::audiobook::assembly::AssemblyPlan>,
    export: Option<&ExportRunResult>,
    execute: bool,
) -> String {
    let mut human = format!(
        "Book: {}\nChapters: {}\nParagraphs: {}\nLanguage: {}\nOutput: {}\nAssembly ready: {}{}",
        project.metadata.title,
        project.chapters.len(),
        paragraphs,
        project.metadata.language,
        spec.output_path.display(),
        assembly.is_ok(),
        assembly
            .as_ref()
            .err()
            .map(|error| format!("\nAssembly note: {error}"))
            .unwrap_or_default()
    );
    if execute {
        if let Some(result) = export {
            human.push_str(&format!(
                "\nExported: {} ({} bytes, {} ms, ffmpeg: {})",
                result.output_path.display(),
                result.bytes_written,
                result.duration_ms,
                result.used_ffmpeg
            ));
        }
    }
    human
}

fn plotweaver(
    paths: &MeaisPaths,
    project_path: Option<PathBuf>,
    title: String,
    premise: String,
    desired_chapters: usize,
    export: &str,
    json_output: bool,
) -> Result<()> {
    let format = match export.trim().to_ascii_lowercase().as_str() {
        "markdown" | "md" => "md",
        "epub" => "epub",
        "docx" => "docx",
        _ => anyhow::bail!("export must be markdown, epub, or docx"),
    };
    let project = match project_path {
        Some(path) => PlotProject::load_from(path).context("loading Plotweaver project")?,
        None => PlotProject::new(title, premise),
    };
    project
        .validate()
        .context("validating Plotweaver project")?;
    let continuity = ContinuityChecker.check_project(&project);
    let outline_request = build_outline_prompt(&project, desired_chapters);
    let markdown = render_markdown(&project);
    let suggested_output = PlotProject::storage_dir(paths).join(format!(
        "{}.{}",
        safe_file_stem(&project.title),
        format
    ));
    let value = json!({
        "project": project,
        "continuity": continuity,
        "outline_request": outline_request,
        "export": {
            "format": format,
            "suggested_output": suggested_output,
            "markdown_preview": markdown,
        }
    });
    let human = format!(
        "Project: {}\nGenre: {}\nCharacters: {}\nLocations: {}\nTimeline events: {}\nDrafts: {}\nContinuity issues: {}\nConsistent: {}\nOutline messages: {}\nSuggested export: {}",
        project.title,
        project.genre,
        project.bible.characters.len(),
        project.bible.world.len(),
        project.bible.timeline.len(),
        project.drafts.len(),
        continuity.issues.len(),
        continuity.is_consistent(),
        outline_request.len(),
        suggested_output.display()
    );
    emit(json_output, "books plotweaver", value, human)
}

fn parse_export_format(value: &str) -> Result<ExportFormat> {
    match value.trim().to_ascii_lowercase().as_str() {
        "mp3" => Ok(ExportFormat::Mp3),
        "opus" => Ok(ExportFormat::Opus),
        "flac" => Ok(ExportFormat::Flac),
        "m4b" => Ok(ExportFormat::M4b),
        "wav" => Ok(ExportFormat::Wav),
        _ => anyhow::bail!("audiobook format must be mp3, opus, flac, m4b, or wav"),
    }
}

fn safe_file_stem(value: &str) -> String {
    let stem = value
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '-'
            }
        })
        .collect::<String>();
    if stem.trim_matches('-').is_empty() {
        "manuscript".into()
    } else {
        stem
    }
}
