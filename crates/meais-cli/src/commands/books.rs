use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use meais_books::audiobook::assembly::{AssemblyPlanner, AssemblySpec};
use meais_books::audiobook::audio::inspect_audio;
use meais_books::audiobook::cleanup::cleanup_intermediate_files;
use meais_books::audiobook::export_run::{
    execute_chapter_export, execute_export, execute_wav_files, ExportChapter, ExportOptions,
    ExportRunResult,
};
use meais_books::audiobook::ingest::ingest_book;
use meais_books::audiobook::model::{AudioSegmentRef, BookProject, Chapter, ExportFormat};
use meais_books::audiobook::narration::{
    narrate_chapter_with, ChunkSynthesizer, NarrationCache, NarrationRunResult, NarrationSettings,
};
use meais_books::audiobook::russian::{
    from_plus, normalize_explicit_stress, preserve_user_stress, StressDictionary,
};
use meais_books::audiobook::text_prep::{prepare_chapters_with_sidecar, TextPrepOptions};
use meais_books::audiobook::tts_worker::{TtsSynthesisRequest, TtsSynthesisResult};
use meais_books::audiobook::voice_training::{
    is_russian_language, select_voice_tts_model, DEFAULT_ACCENTOR_MODEL, DEFAULT_RUSSIAN_TTS_MODEL,
};
use meais_books::plotweaver::bible::PlotProject;
use meais_books::plotweaver::continuity::ContinuityChecker;
use meais_books::plotweaver::export::render_markdown;
use meais_books::plotweaver::workflow::build_outline_prompt;
use meais_books::BooksError;
use meais_chat_engine::client::CancellationToken;
use meais_core::gpu_lock::GpuLock;
use meais_core::mdl::ModelStore;
use meais_core::worker::{PersistentWorkerPool, WorkerRequest, WorkerSpec};
use meais_core::MeaisPaths;
use serde_json::json;
use uuid::Uuid;

use super::python_worker_spec;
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
        #[arg(long, help = "Disable neural Russian stress marking")]
        no_russian_stress: bool,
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
        #[arg(long, help = "Narrate book text with TTS before exporting")]
        narrate: bool,
        #[arg(long, help = "Registered voice LoRA ID or reference audio path")]
        voice: Option<String>,
        #[arg(long)]
        reference_text: Option<String>,
        #[arg(long)]
        tts_model: Option<String>,
        #[arg(long, default_value = "ru")]
        language: String,
        #[arg(long, help = "Prepare and optionally translate text before narration")]
        prepare_llm: bool,
        #[arg(long, help = "Source language code; defaults to automatic detection")]
        source_lang: Option<String>,
        #[arg(long, default_value = "ru")]
        target_lang: String,
        #[arg(long, default_value = meais_chat_engine::DEFAULT_MODEL_ID)]
        llm_model: String,
        #[arg(long)]
        keep_intermediates: bool,
    },
    PrepareText {
        input: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        source_lang: Option<String>,
        #[arg(long, default_value = "ru")]
        target_lang: String,
        #[arg(long, default_value = meais_chat_engine::DEFAULT_MODEL_ID)]
        llm_model: String,
        #[arg(long)]
        no_clean: bool,
        #[arg(long)]
        no_markup: bool,
        #[arg(long, default_value_t = 2_400)]
        max_chunk_chars: usize,
    },
    Narrate {
        #[arg(long, help = "Saved BookProject JSON path")]
        project: Option<PathBuf>,
        #[arg(long, help = "Book text, EPUB, or FB2 source path")]
        input: Option<PathBuf>,
        #[arg(long, help = "Registered voice LoRA ID or reference audio path")]
        voice: String,
        #[arg(long)]
        reference_text: Option<String>,
        #[arg(long)]
        tts_model: Option<String>,
        #[arg(long, help = "Directory for narrated chapter audio and exports")]
        output_dir: Option<PathBuf>,
        #[arg(long)]
        export_m4b: Option<PathBuf>,
        #[arg(long)]
        export_opus: Option<PathBuf>,
        #[arg(long, default_value = "ru")]
        language: String,
        #[arg(long)]
        russian_stress: bool,
        #[arg(long, help = "Disable neural Russian stress marking")]
        no_russian_stress: bool,
        #[arg(long)]
        keep_intermediates: bool,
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
            no_russian_stress,
            execute,
            input_wavs,
            project,
            chapter_titles,
            no_loudnorm,
            narrate,
            voice,
            reference_text,
            tts_model,
            language,
            prepare_llm,
            source_lang,
            target_lang,
            llm_model,
            keep_intermediates,
        } => {
            audiobook(
                paths,
                AudiobookOptions {
                    path,
                    output,
                    format,
                    russian_stress,
                    no_russian_stress,
                    execute,
                    input_wavs,
                    project,
                    chapter_titles,
                    no_loudnorm,
                    narrate,
                    voice,
                    reference_text,
                    tts_model,
                    language,
                    prepare_llm,
                    source_lang,
                    target_lang,
                    llm_model,
                    keep_intermediates,
                },
                json_output,
            )
            .await
        }
        BooksCommand::PrepareText {
            input,
            output,
            source_lang,
            target_lang,
            llm_model,
            no_clean,
            no_markup,
            max_chunk_chars,
        } => {
            prepare_text(
                paths,
                &input,
                output.as_deref(),
                TextPrepOptions {
                    source_lang,
                    target_lang,
                    model_id: llm_model,
                    clean_formatting: !no_clean,
                    prepare_narration_markup: !no_markup,
                    max_chunk_chars,
                    ..Default::default()
                },
                json_output,
            )
            .await
        }
        BooksCommand::Narrate {
            project,
            input,
            voice,
            reference_text,
            tts_model,
            output_dir,
            export_m4b,
            export_opus,
            language,
            russian_stress,
            no_russian_stress,
            keep_intermediates,
        } => {
            narrate_book(NarrateBookOptions {
                project,
                input,
                voice,
                reference_text,
                tts_model,
                output_dir,
                export_m4b,
                export_opus,
                language,
                russian_stress,
                no_russian_stress,
                keep_intermediates,
                paths,
                json_output,
            })
            .await
        }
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

struct AudiobookOptions {
    path: Option<PathBuf>,
    output: PathBuf,
    format: String,
    russian_stress: bool,
    no_russian_stress: bool,
    execute: bool,
    input_wavs: Vec<PathBuf>,
    project: Option<PathBuf>,
    chapter_titles: Vec<String>,
    no_loudnorm: bool,
    narrate: bool,
    voice: Option<String>,
    reference_text: Option<String>,
    tts_model: Option<String>,
    language: String,
    prepare_llm: bool,
    source_lang: Option<String>,
    target_lang: String,
    llm_model: String,
    keep_intermediates: bool,
}

async fn audiobook(paths: &MeaisPaths, options: AudiobookOptions, json_output: bool) -> Result<()> {
    if !options.narrate {
        return audiobook_existing(options, json_output);
    }
    if !options.execute {
        anyhow::bail!("--narrate requires --execute");
    }
    let voice = options
        .voice
        .clone()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("--voice is required with --narrate"))?;
    let format = parse_export_format(&options.format)?;
    let project = load_book_project(options.project.as_ref(), options.path.as_ref())?;
    project.validate().context("validating book project")?;
    let (project, text_prep) = prepare_project_if_requested(paths, project, &options).await?;
    let narration_language = if options.prepare_llm {
        &options.target_lang
    } else {
        &options.language
    };
    let work_root = paths
        .state()
        .join("audiobooks")
        .join(format!("narration-{}", Uuid::new_v4()));
    let summary = run_book_narration(
        paths,
        &project,
        &voice,
        options.reference_text.clone(),
        options.tts_model.as_deref(),
        narration_language,
        russian_stress_enabled(
            narration_language,
            options.russian_stress,
            options.no_russian_stress,
        ),
        &work_root.join("cache"),
        &work_root.join("chapters"),
    )
    .await?;
    let export_result = execute_chapter_export(
        &summary.export_chapters,
        &options.output,
        format,
        ExportOptions::default(),
    )
    .context("exporting narrated audiobook")?;
    let cleaned_files = if options.keep_intermediates {
        0
    } else {
        remove_owned_dir(&work_root)?
    };
    let paragraphs = project
        .chapters
        .iter()
        .map(|chapter| chapter.paragraphs.len())
        .sum::<usize>();
    let human = format!(
        "Book: {}\nChapters narrated: {}\nChunks synthesized: {}\nDuration: {} ms\nExported: {} ({} bytes)\nCleaned intermediate files: {}",
        project.metadata.title,
        summary.runs.len(),
        summary.runs.iter().map(|run| run.chunk_count).sum::<usize>(),
        export_result.duration_ms,
        export_result.output_path.display(),
        export_result.bytes_written,
        cleaned_files,
    );
    let value = json!({
        "project": project,
        "paragraph_count": paragraphs,
        "narration": summary.runs,
        "chapter_count": summary.runs.len(),
        "export_result": export_result,
        "cleaned_files": cleaned_files,
        "kept_intermediates": options.keep_intermediates,
        "work_dir": work_root,
        "voice": voice,
        "tts_model": summary.tts_model,
        "language": narration_language,
        "text_preparation": text_prep,
    });
    emit(json_output, "books audiobook", value, human)
}

async fn prepare_project_if_requested(
    paths: &MeaisPaths,
    mut project: BookProject,
    options: &AudiobookOptions,
) -> Result<(
    BookProject,
    Option<meais_books::audiobook::text_prep::TextPrepReport>,
)> {
    if !options.prepare_llm {
        return Ok((project, None));
    }
    let prep_options = TextPrepOptions {
        source_lang: options.source_lang.clone(),
        target_lang: options.target_lang.clone(),
        model_id: options.llm_model.clone(),
        ..Default::default()
    };
    // This awaited call stops its sidecar before run_book_narration constructs a pool.
    let (chapters, report) = prepare_chapters_with_sidecar(&project.chapters, &prep_options, paths)
        .await
        .context("preparing audiobook text with the local model")?;
    project.chapters = chapters;
    project.metadata.language = options.target_lang.clone();
    project.reindex();
    project
        .validate()
        .context("validating locally prepared text")?;
    Ok((project, Some(report)))
}

async fn prepare_text(
    paths: &MeaisPaths,
    input: &Path,
    output: Option<&Path>,
    options: TextPrepOptions,
    json_output: bool,
) -> Result<()> {
    let project = ingest_book(input).context("ingesting text-preparation source")?;
    project.validate().context("validating book project")?;
    let mut project = project;
    let (chapters, report) = prepare_chapters_with_sidecar(&project.chapters, &options, paths)
        .await
        .context("preparing text with the local model")?;
    project.chapters = chapters;
    project.metadata.language = options.target_lang.clone();
    project.reindex();
    let output = output.map_or_else(
        || {
            let mut path = input.as_os_str().to_owned();
            path.push(".prepared.txt");
            PathBuf::from(path)
        },
        Path::to_path_buf,
    );
    let as_json = output
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    let bytes = if as_json {
        serde_json::to_vec_pretty(&project).context("serializing prepared project")?
    } else {
        project
            .chapters
            .iter()
            .map(|chapter| {
                format!(
                    "{}\n\n{}",
                    chapter.title,
                    chapter
                        .paragraphs
                        .iter()
                        .map(|paragraph| paragraph.text.as_str())
                        .collect::<Vec<_>>()
                        .join("\n\n")
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n")
            .into_bytes()
    };
    tokio::fs::write(&output, bytes)
        .await
        .with_context(|| format!("writing prepared text to {}", output.display()))?;
    let human = format!(
        "Prepared: {}\nChapters: {}\nChunks: {}\nFallback chunks: {}\nWarnings: {}",
        output.display(),
        report.chapters_processed,
        report.chunks_processed,
        report.fallback_chunks,
        report.warnings.len(),
    );
    emit(
        json_output,
        "books prepare-text",
        json!({"output": output, "report": report}),
        human,
    )
}

fn audiobook_existing(options: AudiobookOptions, json_output: bool) -> Result<()> {
    let AudiobookOptions {
        path,
        output,
        format,
        russian_stress,
        execute,
        mut input_wavs,
        project: project_path,
        chapter_titles,
        no_loudnorm,
        ..
    } = options;
    let format = parse_export_format(&format)?;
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
                from_plus(&normalize_explicit_stress(
                    &StressDictionary::russian_defaults().apply_stress(&paragraph.text),
                ))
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

struct NarrateBookOptions<'a> {
    project: Option<PathBuf>,
    input: Option<PathBuf>,
    voice: String,
    reference_text: Option<String>,
    tts_model: Option<String>,
    output_dir: Option<PathBuf>,
    export_m4b: Option<PathBuf>,
    export_opus: Option<PathBuf>,
    language: String,
    russian_stress: bool,
    no_russian_stress: bool,
    keep_intermediates: bool,
    paths: &'a MeaisPaths,
    json_output: bool,
}

async fn narrate_book(options: NarrateBookOptions<'_>) -> Result<()> {
    if options.project.is_none() && options.input.is_none() {
        anyhow::bail!("either --project or --input is required for books narrate");
    }
    let project = load_book_project(options.project.as_ref(), options.input.as_ref())?;
    project.validate().context("validating book project")?;
    let output_dir = options.output_dir.clone().unwrap_or_else(|| {
        options
            .paths
            .state()
            .join("audiobooks")
            .join(safe_file_stem(&project.metadata.title))
    });
    tokio::fs::create_dir_all(&output_dir)
        .await
        .with_context(|| format!("creating {}", output_dir.display()))?;
    let cache_dir = output_dir.join(".meais-narration-cache");
    let chapters_dir = output_dir.join("chapters");
    let summary = run_book_narration(
        options.paths,
        &project,
        &options.voice,
        options.reference_text.clone(),
        options.tts_model.as_deref(),
        &options.language,
        russian_stress_enabled(
            &options.language,
            options.russian_stress,
            options.no_russian_stress,
        ),
        &cache_dir,
        &chapters_dir,
    )
    .await?;

    let mut exports = Vec::new();
    if let Some(path) = &options.export_m4b {
        exports.push(
            execute_chapter_export(
                &summary.export_chapters,
                path,
                ExportFormat::M4b,
                ExportOptions::default(),
            )
            .with_context(|| format!("exporting M4B to {}", path.display()))?,
        );
    }
    if let Some(path) = &options.export_opus {
        exports.push(
            execute_chapter_export(
                &summary.export_chapters,
                path,
                ExportFormat::Opus,
                ExportOptions::default(),
            )
            .with_context(|| format!("exporting Opus to {}", path.display()))?,
        );
    }
    let cleaned_files = if options.keep_intermediates {
        0
    } else {
        let mut removed = remove_owned_dir(&cache_dir)?;
        if !exports.is_empty() {
            removed += remove_owned_dir(&chapters_dir)?;
        }
        removed
    };
    let chapter_files = summary
        .runs
        .iter()
        .map(|run| run.output_path.clone())
        .collect::<Vec<_>>();
    let chunk_count = summary
        .runs
        .iter()
        .map(|run| run.chunk_count)
        .sum::<usize>();
    let total_duration_ms = summary.runs.iter().map(|run| run.duration_ms).sum::<u64>();
    let mut human = format!(
        "Book: {}\nChapters narrated: {}\nChunks: {}\nDuration: {} ms\nChapter audio directory: {}",
        project.metadata.title,
        summary.runs.len(),
        chunk_count,
        total_duration_ms,
        chapters_dir.display(),
    );
    for export in &exports {
        human.push_str(&format!(
            "\nExported: {} ({} bytes, {} ms)",
            export.output_path.display(),
            export.bytes_written,
            export.duration_ms
        ));
    }
    human.push_str(&format!("\nCleaned intermediate files: {cleaned_files}"));
    let value = json!({
        "title": project.metadata.title,
        "voice": options.voice,
        "tts_model": summary.tts_model,
        "language": options.language,
        "output_dir": output_dir,
        "chapters_dir": chapters_dir,
        "chapter_files": chapter_files,
        "chapter_count": summary.runs.len(),
        "chunk_count": chunk_count,
        "duration_ms": total_duration_ms,
        "narration": summary.runs,
        "exports": exports,
        "export_m4b": options.export_m4b,
        "export_opus": options.export_opus,
        "cleaned_files": cleaned_files,
        "kept_intermediates": options.keep_intermediates,
    });
    emit(options.json_output, "books narrate", value, human)
}

fn load_book_project(project: Option<&PathBuf>, input: Option<&PathBuf>) -> Result<BookProject> {
    if let Some(project_path) = project {
        let bytes = std::fs::read(project_path)
            .with_context(|| format!("reading project {}", project_path.display()))?;
        serde_json::from_slice::<BookProject>(&bytes)
            .with_context(|| format!("parsing project {}", project_path.display()))
    } else if let Some(input) = input {
        ingest_book(input).context("ingesting book source")
    } else {
        anyhow::bail!("either --project or --input is required")
    }
}

struct BookNarrationSummary {
    runs: Vec<NarrationRunResult>,
    export_chapters: Vec<ExportChapter>,
    tts_model: String,
}

struct PoolTtsSynthesizer {
    spec: WorkerSpec,
    model_id: String,
    pool: Arc<PersistentWorkerPool>,
}

impl ChunkSynthesizer for PoolTtsSynthesizer {
    fn synthesize(
        &self,
        request: TtsSynthesisRequest,
        cancellation: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = meais_books::Result<()>> + Send + '_>> {
        Box::pin(async move {
            if cancellation.is_cancelled() {
                return Err(BooksError::Cancelled);
            }
            let mut worker_request = request.worker_request(&self.model_id)?;
            if let Some(object) = worker_request.input.as_object_mut() {
                object.insert("model_id".into(), json!(self.model_id));
                for key in ["voice_model_id", "reference_text"] {
                    if let Some(value) = request.parameters.get(key) {
                        object.insert(key.to_owned(), value.clone());
                    }
                }
            }
            let mut spec = self.spec.clone();
            spec.model_id = Some(self.model_id.clone());
            spec.requires_gpu = true;
            let response = self
                .pool
                .execute(spec, worker_request)
                .await
                .map_err(|error| BooksError::Worker(error.to_string()))?;
            let parsed: TtsSynthesisResult = serde_json::from_value(response.result.output)
                .map_err(|error| {
                    BooksError::Worker(format!("invalid TTS worker response: {error}"))
                })?;
            if parsed.request_id != request.id || !request.output_path.is_file() {
                return Err(BooksError::Worker(format!(
                    "TTS worker did not create {}",
                    request.output_path.display()
                )));
            }
            Ok(())
        })
    }
}

fn russian_stress_enabled(language: &str, legacy_flag: bool, disabled: bool) -> bool {
    !disabled && (legacy_flag || is_russian_language(language))
}

fn dictionary_stress(dictionary: &StressDictionary, text: &str) -> String {
    from_plus(&normalize_explicit_stress(&dictionary.apply_stress(text)))
}

fn accentuation_request(text: &str) -> WorkerRequest {
    WorkerRequest {
        operation: "books.accentuate".into(),
        model_id: Some(DEFAULT_ACCENTOR_MODEL.into()),
        input: json!({"text": text, "model_id": DEFAULT_ACCENTOR_MODEL}),
        parameters: Default::default(),
    }
}

async fn accentuate_russian(
    pool: &PersistentWorkerPool,
    spec: &WorkerSpec,
    text: &str,
) -> Result<String> {
    let mut spec = spec.clone();
    spec.model_id = Some(DEFAULT_ACCENTOR_MODEL.into());
    let response = pool.execute(spec, accentuation_request(text)).await?;
    response
        .result
        .output
        .get("accentuated_text")
        .or_else(|| response.result.output.get("text"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("RUAccent worker returned no accentuated text"))
}

#[allow(clippy::too_many_arguments)]
async fn run_book_narration(
    paths: &MeaisPaths,
    project: &BookProject,
    voice: &str,
    reference_text: Option<String>,
    tts_model: Option<&str>,
    language: &str,
    russian_stress: bool,
    cache_dir: &Path,
    chapters_dir: &Path,
) -> Result<BookNarrationSummary> {
    tokio::fs::create_dir_all(chapters_dir)
        .await
        .with_context(|| format!("creating {}", chapters_dir.display()))?;
    tokio::fs::create_dir_all(cache_dir)
        .await
        .with_context(|| format!("creating {}", cache_dir.display()))?;

    let voice_path = PathBuf::from(voice);
    let store = ModelStore::new(paths.models());
    let (reference_audio, voice_model_id, voice_base_model) = if voice_path.is_file() {
        (vec![voice_path], None, None)
    } else {
        let descriptor = store.read_model(voice).with_context(|| {
            format!(
                "`{voice}` is neither an existing reference audio file nor a registered voice model in {}",
                paths.models().display()
            )
        })?;
        let base_model = descriptor
            .metadata
            .get("base_model")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        (Vec::new(), Some(descriptor.id.clone()), base_model)
    };
    let russian_stress_available = store.read_model(DEFAULT_RUSSIAN_TTS_MODEL).is_ok();
    let tts_model = select_voice_tts_model(
        language,
        tts_model,
        voice_base_model.as_deref(),
        russian_stress_available,
    )?;

    let mut settings = NarrationSettings::new(Uuid::new_v4(), tts_model.clone());
    settings.language = language.to_owned();
    settings.sample_rate = 24_000;
    settings.reference_audio = reference_audio;
    settings.reference_text = reference_text.filter(|text| !text.trim().is_empty());
    settings.voice_model_id = voice_model_id;

    let mut spec = python_worker_spec("books_worker.py");
    spec.tab = "books".into();
    spec.model_id = Some(tts_model.to_owned());
    spec.requires_gpu = true;
    spec.vram_mb = 4_096;
    spec.env.insert(
        "MEAIS_MODELS_DIR".into(),
        paths.models().to_string_lossy().into_owned(),
    );
    spec.env
        .insert("MEAIS_WORKER_KEEP_ALIVE".into(), "1".into());

    let pool = Arc::new(PersistentWorkerPool::new().with_gpu_lock(GpuLock::from_paths(paths)));
    let synthesizer = PoolTtsSynthesizer {
        spec: spec.clone(),
        model_id: tts_model.to_owned(),
        pool: pool.clone(),
    };
    let cache = NarrationCache::new(cache_dir);
    let stress = StressDictionary::russian_defaults();
    let mut use_neural_stress = russian_stress;

    let narration_result: Result<Vec<(String, NarrationRunResult)>> = async {
        let mut results = Vec::new();
        for (index, chapter) in project.chapters.iter().enumerate() {
            let mut chapter = chapter.clone();
            chapter
                .paragraphs
                .retain(|paragraph| !paragraph.text.trim().is_empty());
            if russian_stress {
                for paragraph in &mut chapter.paragraphs {
                    if use_neural_stress {
                        match accentuate_russian(&pool, &spec, &paragraph.text).await {
                            Ok(accentuated) => {
                                paragraph.text = preserve_user_stress(&paragraph.text, &accentuated);
                                continue;
                            }
                            Err(error) => {
                                eprintln!(
                                    "RUAccent is unavailable; using the Russian stress dictionary: {error}"
                                );
                                use_neural_stress = false;
                            }
                        }
                    }
                    paragraph.text = dictionary_stress(&stress, &paragraph.text);
                }
            }
            if chapter.paragraphs.is_empty() {
                continue;
            }
            let output = chapters_dir.join(format!("chapter-{:04}-{}.flac", index + 1, chapter.id));
            let run = narrate_chapter_with(
                &chapter,
                &cache,
                &settings,
                &output,
                &synthesizer,
                CancellationToken::new(),
            )
            .await
            .with_context(|| format!("narrating chapter `{}`", chapter.title))?;
            results.push((chapter.title, run));
        }
        Ok(results)
    }
    .await;
    pool.release_all().await;
    let results = narration_result?;
    if results.is_empty() {
        anyhow::bail!("book contains no chapters with text to narrate");
    }
    let export_chapters = results
        .iter()
        .map(|(title, run)| ExportChapter::new(title.clone(), vec![run.output_path.clone()]))
        .collect();
    let runs = results.into_iter().map(|(_, run)| run).collect();
    Ok(BookNarrationSummary {
        runs,
        export_chapters,
        tts_model,
    })
}

fn remove_owned_dir(directory: &Path) -> Result<usize> {
    if !directory.exists() {
        return Ok(0);
    }
    let mut removed = 0;
    for entry in
        std::fs::read_dir(directory).with_context(|| format!("reading {}", directory.display()))?
    {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let path = entry.path();
        if file_type.is_dir() && !file_type.is_symlink() {
            removed += remove_owned_dir(&path)?;
        } else {
            std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
            removed += 1;
        }
    }
    std::fs::remove_dir(directory).with_context(|| format!("removing {}", directory.display()))?;
    Ok(removed)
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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    #[command(name = "books")]
    struct TestBooksCli {
        #[command(flatten)]
        books: BooksArgs,
    }

    #[test]
    fn prepare_text_flags_and_audiobook_preparation_parse() {
        let args = TestBooksCli::try_parse_from([
            "books",
            "prepare-text",
            "book.epub",
            "--output",
            "prepared.json",
            "--source-lang",
            "en",
            "--target-lang",
            "ru",
            "--llm-model",
            "local-model",
            "--no-clean",
            "--no-markup",
            "--max-chunk-chars",
            "1800",
        ])
        .expect("text preparation command");
        let BooksCommand::PrepareText {
            input,
            output,
            source_lang,
            target_lang,
            llm_model,
            no_clean,
            no_markup,
            max_chunk_chars,
        } = args.books.command
        else {
            panic!("expected text preparation command");
        };
        assert_eq!(input, PathBuf::from("book.epub"));
        assert_eq!(output, Some(PathBuf::from("prepared.json")));
        assert_eq!(source_lang.as_deref(), Some("en"));
        assert_eq!(target_lang, "ru");
        assert_eq!(llm_model, "local-model");
        assert!(no_clean && no_markup);
        assert_eq!(max_chunk_chars, 1800);

        let args = TestBooksCli::try_parse_from([
            "books",
            "audiobook",
            "book.txt",
            "--execute",
            "--narrate",
            "--voice",
            "voice",
            "--prepare-llm",
            "--source-lang",
            "en",
            "--target-lang",
            "ru",
            "--llm-model",
            "local-model",
        ])
        .expect("audiobook preparation flags");
        let BooksCommand::Audiobook {
            prepare_llm,
            source_lang,
            target_lang,
            llm_model,
            ..
        } = args.books.command
        else {
            panic!("expected audiobook command");
        };
        assert!(prepare_llm);
        assert_eq!(source_lang.as_deref(), Some("en"));
        assert_eq!(target_lang, "ru");
        assert_eq!(llm_model, "local-model");
        assert_eq!(TextPrepOptions::default().max_chunk_chars, 2_400);
    }

    #[test]
    fn russian_stress_defaults_on_with_opt_out_and_legacy_flag() {
        assert!(russian_stress_enabled("ru", false, false));
        assert!(russian_stress_enabled("ru-RU", false, false));
        assert!(!russian_stress_enabled("ru", false, true));
        assert!(!russian_stress_enabled("en", false, false));
        assert!(russian_stress_enabled("en", true, false));
    }

    #[test]
    fn ruaccent_request_and_dictionary_fallback_use_combining_acute() {
        let request = accentuation_request("молоко");
        assert_eq!(request.operation, "books.accentuate");
        assert_eq!(request.model_id.as_deref(), Some(DEFAULT_ACCENTOR_MODEL));
        assert_eq!(request.input["model_id"], DEFAULT_ACCENTOR_MODEL);
        let stressed = dictionary_stress(
            &StressDictionary::russian_defaults(),
            "молоко и замо\u{301}к",
        );
        assert_eq!(stressed, "молоко\u{301} и замо\u{301}к");
        let worker = "О\u{301}н сказа\u{301}л замок";
        assert_eq!(
            preserve_user_stress("Он сказал замо\u{301}к", worker),
            "О\u{301}н сказа\u{301}л замо\u{301}к"
        );
    }
}
