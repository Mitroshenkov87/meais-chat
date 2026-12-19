use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_books::audiobook::assembly::{AssemblyPlanner, AssemblySpec};
use meais_books::audiobook::ingest::ingest_book;
use meais_books::audiobook::model::ExportFormat;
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
        path: PathBuf,
        #[arg(long, default_value = "audiobook.m4b")]
        output: PathBuf,
        #[arg(long, default_value = "m4b")]
        format: String,
        #[arg(long)]
        russian_stress: bool,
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
        } => audiobook(path, output, &format, russian_stress, json_output),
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

fn audiobook(
    path: PathBuf,
    output: PathBuf,
    format: &str,
    russian_stress: bool,
    json_output: bool,
) -> Result<()> {
    let format = parse_export_format(format)?;
    let project = ingest_book(&path).context("ingesting audiobook source")?;
    let spec = AssemblySpec::from_project(&project, output, format);
    spec.validate().context("validating audiobook assembly")?;
    let assembly = AssemblyPlanner::plan(spec.clone());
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
    let value = json!({
        "project": project,
        "assembly_spec": spec,
        "assembly_plan": assembly.as_ref().ok(),
        "assembly_error": assembly.as_ref().err().map(ToString::to_string),
        "paragraph_count": paragraphs,
        "preview": preview,
    });
    let human = format!(
        "Book: {}\nChapters: {}\nParagraphs: {}\nLanguage: {}\nOutput: {}\nAssembly ready: {}{}",
        project.metadata.title,
        project.chapters.len(),
        paragraphs,
        project.metadata.language,
        spec.output_path.display(),
        assembly.is_ok(),
        assembly
            .err()
            .map(|error| format!("\nAssembly note: {error}"))
            .unwrap_or_default()
    );
    emit(json_output, "books audiobook", value, human)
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
    project.validate().context("validating Plotweaver project")?;
    let continuity = ContinuityChecker.check_project(&project);
    let outline_request = build_outline_prompt(&project, desired_chapters);
    let markdown = render_markdown(&project);
    let suggested_output = PlotProject::storage_dir(paths)
        .join(format!("{}.{}", safe_file_stem(&project.title), format));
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
