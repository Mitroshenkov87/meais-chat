use super::*;
use crate::jobs::{BooksJobRequest, PlaybackCommand, PlaybackParameters};
use meais_books::audiobook::assembly::AssemblySpec;
use meais_books::audiobook::cleanup::cleanup_intermediate_files;
use meais_books::audiobook::export_run::execute_export;
use meais_books::audiobook::playback::PlaybackStatus;
use meais_books::audiobook::russian::RussianStressProcessor;
use meais_books::audiobook::text_prep::{prepare_chapters_with_sidecar, TextPrepOptions};
use meais_books::audiobook::tts_worker::{
    accentuate_russian, NarrationBatchResult, NarrationProgress, NarrationQueue, Qwen3TtsAdapter,
};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

pub(super) struct ActivePlayback {
    pub task: tokio::task::JoinHandle<()>,
    pub commands: std::sync::mpsc::Sender<PlaybackCommand>,
    pub position_ms: Arc<AtomicU64>,
    pub results: std::sync::mpsc::Receiver<Result<(), String>>,
    pub chapter_id: Uuid,
    pub path: PathBuf,
    pub paused: bool,
}

#[derive(Debug)]
pub(super) enum BooksEvent {
    Progress(NarrationProgress),
    Finished(Box<Result<BooksResult, String>>),
}

#[derive(Debug)]
pub(super) enum BooksResult {
    Narrated {
        results: NarrationBatchResult,
        chapter: Box<meais_books::audiobook::model::Chapter>,
        mapping: Vec<(Uuid, Uuid)>,
    },
    Assembled(Arc<AssemblySpec>),
}

impl JobRuntime {
    pub(super) fn start_books(&mut self, state: &mut AppState, runtime: &Runtime) {
        if self.books.is_some() {
            return;
        }
        let Some(request) = state.jobs.books.pending.take() else {
            return;
        };
        let cancellation = state.jobs.books.cancellation.clone().unwrap_or_default();
        let (sender, receiver) = mpsc::unbounded_channel();
        let parameters;
        match request {
            BooksJobRequest::Narration {
                queue,
                model_id,
                chapter,
                russian_stress,
            } => {
                parameters = serde_json::json!({
                    "operation":"narration", "queue_id":queue.id,
                    "chapter_id":chapter.id, "requests":queue.len(),
                });
                let progress_sender = sender.clone();
                let lock = GpuLock::from_paths(&state.paths);
                let voices = state.books.voices.clone();
                let paths = state.paths.clone();
                runtime.spawn(async move {
                    let mut queue = queue;
                    let mut chapter = chapter;
                    let mut mapping = map_segments(&queue);
                    match narration_text_prep(queue.jobs()) {
                        Ok(Some(options)) => {
                            let _ = progress_sender.send(BooksEvent::Progress(NarrationProgress {
                                queue_id: queue.id,
                                request_id: None,
                                chapter_id: Some(chapter.id),
                                paragraph_id: None,
                                completed_requests: 0,
                                total_requests: queue.len(),
                                fraction: 0.0,
                                stage: "llm-text-prep".into(),
                                message: Some(
                                    "Preparing text; TTS will start after the LLM stops".into(),
                                ),
                            }));
                            match prepare_narration_text(&queue, chapter.clone(), &options, &paths)
                                .await
                            {
                                Ok((
                                    prepared_queue,
                                    prepared_chapter,
                                    prepared_mapping,
                                    report,
                                )) => {
                                    queue = prepared_queue;
                                    chapter = prepared_chapter;
                                    mapping = prepared_mapping;
                                    let _ = progress_sender.send(BooksEvent::Progress(
                                        NarrationProgress {
                                            queue_id: queue.id,
                                            request_id: None,
                                            chapter_id: Some(chapter.id),
                                            paragraph_id: None,
                                            completed_requests: 0,
                                            total_requests: queue.len(),
                                            fraction: 0.0,
                                            stage: "text-prep-complete".into(),
                                            message: Some(format!(
                                                "Prepared {} chunks in {} · {} fallbacks retained",
                                                report.chunks_processed,
                                                report.chapters_processed,
                                                report.fallback_chunks
                                            )),
                                        },
                                    ));
                                }
                                Err(error) => {
                                    let _ = sender.send(BooksEvent::Finished(Box::new(Err(error))));
                                    return Ok::<(), String>(());
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let _ = sender.send(BooksEvent::Finished(Box::new(Err(error))));
                            return Ok::<(), String>(());
                        }
                    }
                    // Text preparation has returned and stopped its sidecar; speech worker calls remain.
                    let pool = Arc::new(PersistentWorkerPool::new().with_gpu_lock(lock.clone()));
                    let worker_spec = python_worker_spec("books_worker.py");
                    let bridge = Qwen3TtsAdapter::new(worker_spec.clone(), &model_id, lock, 0)
                        .with_persistent_pool(pool.clone());
                    for job in &mut queue.jobs_mut() {
                        if let Some(voice) =
                            voices.iter().find(|voice| voice.id == job.request.voice_id)
                        {
                            job.request.reference_audio = voice
                                .reference_samples
                                .iter()
                                .map(|sample| sample.path.clone())
                                .collect();
                            job.request.language = voice.language.clone();
                            job.request.parameters.insert(
                                "speaker".into(),
                                Value::String(voice.engine_voice.clone().unwrap_or_default()),
                            );
                            if !voice.description.trim().is_empty() {
                                job.request.parameters.insert(
                                    "ref_text".into(),
                                    Value::String(voice.description.clone()),
                                );
                            }
                        }
                    }
                    if russian_stress {
                        prepare_russian_narration(&mut queue, |text| {
                            accentuate_russian(&pool, &worker_spec, text)
                        })
                        .await;
                    }
                    let (progress, mut updates) = mpsc::unbounded_channel::<NarrationProgress>();
                    tokio::spawn(async move {
                        while let Some(update) = updates.recv().await {
                            let _ = progress_sender.send(BooksEvent::Progress(update));
                        }
                    });
                    let result = bridge
                        .narrate_queue(&mut queue, Some(progress), cancellation)
                        .await;
                    pool.release_all().await;
                    let result = result.map_err(|error| error.to_string());
                    let _ = sender.send(BooksEvent::Finished(Box::new(result.map(|results| {
                        BooksResult::Narrated {
                            results,
                            chapter: Box::new(chapter),
                            mapping,
                        }
                    }))));
                    Ok::<(), String>(())
                });
            }
            BooksJobRequest::Assemble(plan) => {
                parameters = serde_json::json!({
                    "operation":"audiobook_assembly", "output":plan.spec.output_path,
                    "chapters":plan.spec.chapters.len(),
                });
                runtime.spawn_blocking(move || {
                    let result = if cancellation.is_cancelled() {
                        Err("Assembly cancelled".into())
                    } else {
                        match execute_export(&plan.spec) {
                            Ok(_) if cancellation.is_cancelled() => {
                                Err("Assembly cancelled".into())
                            }
                            Ok(_) => Ok(BooksResult::Assembled(plan.spec.clone().into())),
                            Err(error) => Err(error.to_string()),
                        }
                    };
                    let _ = sender.send(BooksEvent::Finished(Box::new(result)));
                });
            }
        }
        self.books = Some(ActiveJob {
            receiver,
            parameters,
        });
    }

    pub(super) fn poll_books(&mut self, state: &mut AppState) {
        let mut finished = false;
        let mut disconnected = false;
        let mut history_outputs = Vec::new();
        let mut history_error = None;
        let parameters = self
            .books
            .as_ref()
            .map(|active| active.parameters.clone())
            .unwrap_or(Value::Null);
        if let Some(active) = self.books.as_mut() {
            loop {
                match active.receiver.try_recv() {
                    Ok(BooksEvent::Progress(update)) => {
                        if let Some(progress) = state.jobs.books.progress.as_mut() {
                            progress.set_fraction(update.fraction);
                            progress.set_step(format!(
                                "Narrated {} of {} segments · {}",
                                update.completed_requests,
                                update.total_requests,
                                update.message.unwrap_or(update.stage)
                            ));
                        }
                    }
                    Ok(BooksEvent::Finished(result)) => {
                        finished = true;
                        match *result {
                            Ok(BooksResult::Narrated {
                                results,
                                chapter,
                                mapping,
                            }) => {
                                let summary = apply_narration_results(
                                    &mut state.books,
                                    &results,
                                    &chapter,
                                    &mapping,
                                );
                                if let Some(progress) = state.jobs.books.progress.as_mut() {
                                    match summary {
                                        Ok(summary) => {
                                            progress.set_step(summary);
                                            progress.complete(Instant::now());
                                        }
                                        Err(error) => {
                                            if results.cancelled {
                                                progress.cancel(Instant::now());
                                            } else {
                                                history_error = Some(error.clone());
                                                state.books.notice = Some(error.clone());
                                                progress.fail(error, Instant::now());
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(BooksResult::Assembled(result)) => {
                                if let Some(root) = result.output_path.parent() {
                                    let paths = result
                                        .chapters
                                        .iter()
                                        .flat_map(|chapter| {
                                            chapter
                                                .chapter_audio
                                                .iter()
                                                .map(|audio| audio.path.clone())
                                                .chain(
                                                    chapter
                                                        .paragraphs
                                                        .iter()
                                                        .map(|paragraph| paragraph.path.clone()),
                                                )
                                        })
                                        .collect::<Vec<_>>();
                                    if let Err(error) = cleanup_intermediate_files(
                                        root,
                                        &paths,
                                        std::slice::from_ref(&result.output_path),
                                    ) {
                                        state.error_toast(format!(
                                            "Audiobook cleanup failed: {error}"
                                        ));
                                    }
                                }
                                history_outputs.push(result.output_path.clone());
                                state.books.assembly =
                                    meais_books::audiobook::assembly::AssemblyPlanner::plan(
                                        (*result).clone(),
                                    )
                                    .ok();
                                state.books.audiobook_output =
                                    result.output_path.to_string_lossy().into_owned();
                                state.books.refresh_playback();
                                if let Some(progress) = state.jobs.books.progress.as_mut() {
                                    progress.set_step(format!(
                                        "Saved {}",
                                        result.output_path.display()
                                    ));
                                    progress.complete(Instant::now());
                                }
                                state.books.notice = Some(format!(
                                    "Audiobook saved · {}",
                                    result.output_path.display()
                                ));
                            }
                            Err(error) => {
                                state.books.notice = Some(error.clone());
                                let cancelled = error.to_ascii_lowercase().contains("cancel");
                                if !cancelled {
                                    history_error = Some(error.clone());
                                }
                                if let Some(progress) = state.jobs.books.progress.as_mut() {
                                    if cancelled {
                                        progress.cancel(Instant::now());
                                    } else {
                                        progress.fail(error, Instant::now());
                                    }
                                }
                            }
                        }
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && !finished {
            history_error = Some("The Books worker disconnected".into());
            if let Some(progress) = state.jobs.books.progress.as_mut() {
                progress.fail("The Books worker disconnected", Instant::now());
            }
        }
        if finished || disconnected {
            if let Some(source) = (!state.books.source_path.trim().is_empty())
                .then(|| PathBuf::from(state.books.source_path.trim()))
            {
                let root = source.parent().unwrap_or_else(|| Path::new("."));
                let paths = state
                    .books
                    .narration_queue
                    .jobs()
                    .map(|job| job.request.output_path.clone())
                    .collect::<Vec<_>>();
                if let Err(error) = cleanup_intermediate_files(root, &paths, &history_outputs) {
                    state.error_toast(format!("Books temporary-file cleanup failed: {error}"));
                }
            }
            record_history(
                state,
                "books",
                state.jobs.books.progress.clone(),
                parameters,
                history_outputs,
                history_error,
            );
            self.books = None;
            state.jobs.books.cancellation = None;
        }
    }

    pub(super) fn start_playback(&mut self, state: &mut AppState, runtime: &Runtime) {
        let Some(parameters) = state.jobs.playback_pending.take() else {
            return;
        };
        self.stop_playback();
        let (commands, receiver) = std::sync::mpsc::channel();
        let position_ms = Arc::new(AtomicU64::new(parameters.start_ms));
        let position = position_ms.clone();
        let (results_tx, results_rx) = std::sync::mpsc::channel();
        let chapter_id = parameters.chapter_id;
        let path = parameters.path.clone();
        let task = runtime.spawn_blocking(move || {
            let result = audio_playback_task(parameters, receiver, position);
            let _ = results_tx.send(result);
        });
        self.playback = Some(ActivePlayback {
            task,
            commands,
            position_ms,
            results: results_rx,
            chapter_id,
            path,
            paused: false,
        });
    }

    fn stop_playback(&mut self) {
        if let Some(active) = self.playback.take() {
            let _ = active.commands.send(PlaybackCommand::Stop);
        }
    }

    pub(super) fn poll_playback(&mut self, state: &mut AppState) {
        let stop_requested = state.books.playback_pending == Some(PlaybackCommand::Stop);
        let Some(active) = self.playback.as_mut() else {
            if stop_requested {
                state.books.playback_pending = None;
            }
            return;
        };
        let changed_chapter = state
            .books
            .playback
            .as_ref()
            .is_some_and(|playback| playback.position.chapter_id != active.chapter_id)
            || state.books.playback_path.as_ref() != Some(&active.path);
        if stop_requested || changed_chapter {
            self.stop_playback();
            state.books.playback_pending = None;
            state.jobs.playback_pending = None;
            return;
        }
        match state.books.playback_pending.take() {
            Some(PlaybackCommand::Pause) => {
                let _ = active.commands.send(PlaybackCommand::Pause);
                active.paused = true;
            }
            Some(PlaybackCommand::Resume) => {
                let _ = active.commands.send(PlaybackCommand::Resume);
                active.paused = false;
            }
            Some(PlaybackCommand::Stop) => unreachable!("stop handled above"),
            None => {}
        }
        let position_ms = active.position_ms.load(AtomicOrdering::Relaxed);
        let result = active.results.try_recv().ok().or_else(|| {
            active
                .task
                .is_finished()
                .then(|| Err("Audio playback stopped unexpectedly".into()))
        });
        if let Some(playback) = state.books.playback.as_mut() {
            playback.position.position_ms = position_ms;
            if result.is_none() {
                if !active.paused && playback.status == PlaybackStatus::Buffering {
                    playback.set_buffering(false);
                }
                return;
            }
        }
        let _ = self.playback.take();
        let result = result.unwrap_or_else(|| Err("Playback has no active book".into()));
        state.books.playback_pending = None;
        state.jobs.playback_pending = None;
        match result {
            Ok(()) => {
                if let Some(playback) = state.books.playback.as_mut() {
                    playback.status = PlaybackStatus::Ended;
                }
                state.books.notice = Some("Playback finished".into());
            }
            Err(error) => {
                if let Some(playback) = state.books.playback.as_mut() {
                    playback.stop();
                }
                state.books.notice = Some(error);
            }
        }
    }
}

pub(super) fn register_trained_voice_lora_mdl(
    models_dir: &Path,
    output: &Value,
    voice_name: &str,
    base_model: &str,
) -> Result<Option<PathBuf>, String> {
    use meais_books::audiobook::voice_training::{register_voice_lora_in_mdl_store, voice_id};

    if output.get("dry_run").and_then(Value::as_bool) == Some(true) {
        return Ok(None);
    }
    if let Some(existing) = output
        .get("mdl_model_dir")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .filter(|dir| dir.join("meais-model.json").is_file())
    {
        return Ok(Some(existing));
    }
    let Some(adapter_dir) = output
        .get("adapter_dir")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .filter(|dir| dir.is_dir())
    else {
        return Ok(None);
    };
    let mut slug = voice_id(voice_name);
    let ascii_valid = !slug.is_empty()
        && slug
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric())
        && slug
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if !ascii_valid {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        voice_name.hash(&mut hasher);
        slug = format!("voice-{:016x}", hasher.finish());
    }
    let dir = register_voice_lora_in_mdl_store(
        models_dir,
        &adapter_dir,
        &slug,
        voice_name,
        None,
        Some(base_model),
    )
    .map_err(|error| error.to_string())?;
    Ok(Some(dir))
}

async fn prepare_russian_narration<F, Fut>(queue: &mut NarrationQueue, mut accentuate: F)
where
    F: FnMut(String) -> Fut,
    Fut: std::future::Future<Output = meais_books::Result<String>> + Send,
{
    let mut stress = RussianStressProcessor::new();
    for job in queue.jobs_mut() {
        let (text, fallback) = stress.apply(&job.request.text, &mut accentuate).await;
        job.request.text = text;
        if let Some(error) = fallback {
            tracing::warn!("RUAccent is unavailable; using the Russian stress dictionary: {error}");
        }
    }
}

fn map_segments(queue: &NarrationQueue) -> Vec<(Uuid, Uuid)> {
    queue
        .jobs()
        .map(|job| (job.request.id, job.request.paragraph_id))
        .collect()
}

fn apply_narration_results(
    books: &mut crate::state::BooksViewState,
    results: &NarrationBatchResult,
    chapter: &meais_books::audiobook::model::Chapter,
    mapping: &[(Uuid, Uuid)],
) -> Result<String, String> {
    use meais_books::audiobook::model::NarrationStatus;

    let mut last_output = None;
    for result in &results.completed {
        last_output = Some(result.audio.path.clone());
        for job in books.narration_queue.jobs_mut() {
            if job.request.id == result.request_id {
                job.result = Some(result.clone());
                job.status = NarrationStatus::Completed;
            }
        }
    }
    let mut assembled = false;
    if let Some(book) = books.book.as_mut() {
        let Some(stored) = book.chapters.iter_mut().find(|item| item.id == chapter.id) else {
            return Err("The narrated book is no longer loaded".into());
        };
        for result in &results.completed {
            if let Some(paragraph) = stored
                .paragraphs
                .iter_mut()
                .find(|paragraph| Some(paragraph.id) == result.audio.paragraph_id)
            {
                paragraph.audio_segments.retain(|segment| {
                    segment.id != result.audio.id || segment.path != result.audio.path
                });
                paragraph.audio_segments.push(result.audio.clone());
                paragraph.narration = NarrationStatus::Completed;
            }
        }
        if !results.cancelled
            && !mapping.is_empty()
            && mapping.iter().all(|(_, paragraph_id)| {
                stored.paragraphs.iter().any(|paragraph| {
                    paragraph.id == *paragraph_id && !paragraph.audio_segments.is_empty()
                })
            })
        {
            stored.audio = Some(merge_chapter_audio(stored)?);
            stored.narration = NarrationStatus::Completed;
            assembled = true;
        }
    } else {
        return Err("The narrated book is no longer loaded".into());
    }
    if results.cancelled && assembled {
        return Err("Narration completed but was reported as cancelled".into());
    }
    if !results.cancelled && results.completed.len() == mapping.len() {
        books.narration_queue = Default::default();
    }
    let summary = if results.cancelled {
        format!(
            "Narration cancelled · {} segments generated · resume with Resume narration",
            results.completed.len()
        )
    } else {
        last_output.as_ref().map_or_else(
            || "No non-empty text segments available".into(),
            |path| {
                format!(
                    "Narrated {} segments · {}",
                    results.completed.len(),
                    path.display()
                )
            },
        )
    };
    books.notice = Some(summary.clone());
    books.refresh_playback();
    Ok(summary)
}

fn merge_chapter_audio(
    chapter: &meais_books::audiobook::model::Chapter,
) -> Result<meais_books::audiobook::model::AudioSegmentRef, String> {
    use meais_books::audiobook::audio::{read_audio, write_audio, AudioBuffer};

    let parts: Vec<_> = chapter
        .paragraphs
        .iter()
        .flat_map(|paragraph| &paragraph.audio_segments)
        .collect();
    let Some(first) = parts.first() else {
        return Err("Narration produced no audio".into());
    };
    if parts.len() == 1 {
        return Ok((**first).clone());
    }
    let first = (**parts.first().expect("nonempty checked above")).clone();
    let mut sample_rate = None;
    let mut channels = None;
    let mut samples = Vec::new();
    let mut duration_ms: u64 = 0;
    for part in parts {
        let audio = read_audio(&part.path).map_err(|error| error.to_string())?;
        if sample_rate.is_some_and(|rate| rate != part.sample_rate) {
            return Err("Narration produced inconsistent sample rates".into());
        }
        if channels.is_some_and(|count| count != part.channels) {
            return Err("Narration produced inconsistent channel counts".into());
        }
        sample_rate = Some(part.sample_rate);
        channels = Some(part.channels);
        samples.extend(audio.samples);
        duration_ms = duration_ms.saturating_add(part.duration_ms);
    }
    let path = first
        .path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{}-chapter.flac", chapter.id));
    write_audio(
        &path,
        &AudioBuffer {
            samples,
            sample_rate: sample_rate.unwrap_or(24_000),
            channels: channels.unwrap_or(1),
        },
    )
    .map_err(|error| error.to_string())?;
    let mut reference = first;
    reference.path = path;
    reference.chapter_id = Some(chapter.id);
    reference.paragraph_id = None;
    reference.duration_ms = duration_ms;
    reference.sample_rate = sample_rate.unwrap_or(24_000);
    reference.channels = channels.unwrap_or(1);
    reference.sha256 = None;
    Ok(reference)
}

fn narration_text_prep<'a>(
    jobs: impl Iterator<Item = &'a meais_books::audiobook::tts_worker::NarrationJob>,
) -> Result<Option<TextPrepOptions>, String> {
    let mut options = None;
    for job in jobs {
        let Some(encoded) = job.request.parameters.get("text_prep") else {
            continue;
        };
        let decoded: TextPrepOptions =
            serde_json::from_value(encoded.clone()).map_err(|error| error.to_string())?;
        if options.as_ref().is_some_and(|current| current != &decoded) {
            return Err("Narration jobs contain inconsistent text preparation settings".into());
        }
        options = Some(decoded);
    }
    Ok(options)
}

async fn prepare_narration_text(
    queue: &NarrationQueue,
    chapter: meais_books::audiobook::model::Chapter,
    options: &TextPrepOptions,
    paths: &meais_core::MeaisPaths,
) -> Result<
    (
        NarrationQueue,
        meais_books::audiobook::model::Chapter,
        Vec<(Uuid, Uuid)>,
        meais_books::audiobook::text_prep::TextPrepReport,
    ),
    String,
> {
    let (chapters, report) =
        prepare_chapters_with_sidecar(std::slice::from_ref(&chapter), options, paths)
            .await
            .map_err(|error| format!("Local text preparation failed: {error}"))?;
    let chapter = chapters
        .into_iter()
        .next()
        .ok_or_else(|| "Text preparation did not return a chapter".to_owned())?;
    let mut prepared_queue = NarrationQueue::new();
    let mut mapping = Vec::new();
    for job in queue.jobs() {
        let paragraph = chapter
            .paragraphs
            .iter()
            .find(|paragraph| paragraph.id == job.request.paragraph_id)
            .ok_or_else(|| "Prepared narration is missing a paragraph".to_owned())?;
        let mut request = job.request.clone();
        request.id = Uuid::new_v4();
        request.text = paragraph.text.clone();
        request.parameters.remove("text_prep");
        mapping.push((request.id, paragraph.id));
        prepared_queue
            .enqueue(request)
            .map_err(|error| error.to_string())?;
    }
    if report.fallback_chunks > 0 {
        tracing::warn!(
            fallback = report.fallback_chunks,
            "Text preparation retained original chunks"
        );
    }
    Ok((prepared_queue, chapter, mapping, report))
}

fn stop_audio_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn audio_playback_task(
    parameters: PlaybackParameters,
    commands: Receiver<PlaybackCommand>,
    position_ms: Arc<AtomicU64>,
) -> Result<(), String> {
    let mut position = parameters.start_ms;
    let mut started = Instant::now();
    let mut child = spawn_audio(
        &parameters.path,
        position,
        parameters.speed,
        parameters.volume,
    )?;
    loop {
        match commands.recv_timeout(Duration::from_millis(25)) {
            Ok(PlaybackCommand::Stop) => {
                stop_audio_child(&mut child);
                return Ok(());
            }
            Ok(PlaybackCommand::Pause) => {
                position += (started.elapsed().as_secs_f64()
                    * f64::from(parameters.speed)
                    * 1_000.0) as u64;
                position_ms.store(position, AtomicOrdering::Relaxed);
                stop_audio_child(&mut child);
                let resume = match commands.recv() {
                    Ok(PlaybackCommand::Resume) => true,
                    Ok(PlaybackCommand::Stop | PlaybackCommand::Pause) | Err(_) => false,
                };
                if resume {
                    child = spawn_audio(
                        &parameters.path,
                        position,
                        parameters.speed,
                        parameters.volume,
                    )?;
                    started = Instant::now();
                } else {
                    return Ok(());
                }
            }
            Ok(PlaybackCommand::Resume) => {}
            Err(RecvTimeoutError::Disconnected) => {
                stop_audio_child(&mut child);
                return Err("Audio playback control disconnected".into());
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
        match child.try_wait().map_err(|error| error.to_string())? {
            Some(status) if status.success() => return Ok(()),
            Some(status) => return Err(format!("ffplay exited with {status}")),
            None => position_ms.store(
                position
                    + (started.elapsed().as_secs_f64() * f64::from(parameters.speed) * 1_000.0)
                        as u64,
                AtomicOrdering::Relaxed,
            ),
        }
    }
}

fn spawn_audio(
    path: &std::path::Path,
    start_ms: u64,
    speed: f32,
    volume: f32,
) -> Result<Child, String> {
    if !path.is_file() {
        return Err(format!("Audio file does not exist: {}", path.display()));
    }
    Command::new("ffplay")
        .args(["-nodisp", "-autoexit", "-loglevel", "error"])
        .args(["-ss", &(start_ms as f64 / 1000.0).to_string()])
        .args(["-af", &audio_filter(speed, volume)])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("Install ffmpeg/ffplay to preview audiobook audio: {error}"))
}

fn audio_filter(speed: f32, volume: f32) -> String {
    let mut speed = if speed.is_finite() && speed > 0.0 {
        speed
    } else {
        1.0
    };
    let volume = if volume.is_finite() {
        volume.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut filters = Vec::new();
    while speed < 0.5 {
        filters.push("atempo=0.5".to_owned());
        speed /= 0.5;
    }
    while speed > 2.0 {
        filters.push("atempo=2".to_owned());
        speed /= 2.0;
    }
    filters.push(format!("atempo={speed},volume={volume}"));
    filters.join(",")
}

#[cfg(test)]
mod tests {
    use super::{
        apply_narration_results, audio_filter, map_segments, prepare_russian_narration, JobRuntime,
    };
    use crate::jobs::{BooksJobRequest, JobsState};
    use crate::state::{AppState, BooksViewState};
    use meais_books::audiobook::assembly::{AssemblyPlanner, AssemblySpec};
    use meais_books::audiobook::audio::{write_wav, AudioBuffer};
    use meais_books::audiobook::model::{
        AudioSegmentRef, BookMetadata, BookProject, Chapter, ExportFormat, Paragraph,
    };
    use meais_books::audiobook::playback::PlaybackStatus;
    use meais_books::audiobook::tts_worker::{
        NarrationBatchResult, NarrationQueue, TtsSynthesisResult,
    };
    use std::path::Path;
    use std::time::Duration;
    use uuid::Uuid;

    fn write_sample(path: &Path) -> AudioSegmentRef {
        write_wav(path, &AudioBuffer::silence(100, 16_000, 1)).expect("write WAV");
        AudioSegmentRef::new(path, 100, 16_000, 1)
    }

    fn fixture(
        directory: &Path,
    ) -> (
        BookProject,
        Chapter,
        NarrationQueue,
        Vec<TtsSynthesisResult>,
    ) {
        let chapter = Chapter::new(
            "Chapter 1",
            vec![
                Paragraph::new("Hello narration."),
                Paragraph::new("A second paragraph."),
            ],
        );
        let mut queue = NarrationQueue::new();
        queue
            .enqueue_chapter(&chapter, Uuid::new_v4(), "en", directory)
            .expect("queue narration");
        let mut results = Vec::new();
        for job in queue.clone().jobs_mut() {
            let path = directory.join(format!("{}.wav", job.request.paragraph_id));
            let mut audio = write_sample(&path);
            audio.chapter_id = Some(chapter.id);
            audio.paragraph_id = Some(job.request.paragraph_id);
            results.push(TtsSynthesisResult {
                request_id: job.request.id,
                audio,
                worker_duration_ms: None,
            });
        }
        let mut book = BookProject::new(BookMetadata {
            title: "Live book".into(),
            language: "en".into(),
            ..BookMetadata::default()
        });
        book.chapters.push(chapter.clone());
        (book, chapter, queue, results)
    }

    #[test]
    fn playback_filter_supports_the_full_speed_range() {
        assert_eq!(audio_filter(1.0, 0.8), "atempo=1,volume=0.8");
        assert_eq!(audio_filter(0.25, 1.0), "atempo=0.5,atempo=0.5,volume=1");
        assert_eq!(audio_filter(4.0, 1.0), "atempo=2,atempo=2,volume=1");
        assert_eq!(audio_filter(f32::NAN, 2.0), "atempo=1,volume=1");
    }

    #[test]
    fn playback_missing_file_is_an_error_not_a_narration_failure() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let (book, chapter, _queue, _results) = fixture(directory.path());
        let mut state = AppState::new(meais_core::MeaisPaths::from_home(directory.path()));
        state.books.book = Some(book);
        state.books.book.as_mut().unwrap().chapters[0].audio = Some(AudioSegmentRef::new(
            directory.path().join("missing.wav"),
            100,
            16_000,
            1,
        ));
        assert_eq!(
            state.books.book.as_ref().unwrap().chapters[0].id,
            chapter.id
        );
        state.books.refresh_playback();
        state.jobs.playback_pending = state.books.playback_parameters();
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let mut worker = JobRuntime::default();
        {
            let _guard = runtime.enter();
            worker.start_playback(&mut state, &runtime);
        }
        for _ in 0..100 {
            worker.poll_playback(&mut state);
            if worker.playback.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(worker.playback.is_none());
        assert!(state
            .books
            .notice
            .as_deref()
            .is_some_and(|notice| notice.contains("Audio file does not exist")));
        assert_eq!(
            state
                .books
                .playback
                .as_ref()
                .map(|playback| playback.status),
            Some(PlaybackStatus::Stopped)
        );
        assert!(state.jobs.books.progress.is_none());
    }

    #[test]
    fn narration_completion_writes_chapter_audio_and_resume_queue() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let (book, chapter, queue, results) = fixture(directory.path());
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = BooksViewState::new(&paths);
        state.book = Some(book);
        state.narration_queue = queue;
        let batch = NarrationBatchResult {
            completed: results,
            cancelled: false,
        };
        let mapping = map_segments(&state.narration_queue);
        apply_narration_results(&mut state, &batch, &chapter, &mapping).expect("apply narration");
        let chapter = &state.book.as_ref().unwrap().chapters[0];
        let output = chapter.audio.as_ref().expect("chapter audio");
        assert!(output.path.is_file(), "generated chapter WAV must exist");
        assert_eq!(output.duration_ms, 200);
        assert_eq!(chapter.paragraphs.len(), 2);
        assert!(chapter
            .paragraphs
            .iter()
            .all(|paragraph| paragraph.audio_segments.len() == 1));
        assert!(state.narration_queue.is_empty());
    }

    #[test]
    fn cancelled_narration_keeps_only_finished_audio_and_can_resume() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let (book, chapter, queue, results) = fixture(directory.path());
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = BooksViewState::new(&paths);
        state.book = Some(book);
        state.narration_queue = queue.clone();
        let batch = NarrationBatchResult {
            completed: results.clone().into_iter().take(1).collect(),
            cancelled: true,
        };
        let summary = apply_narration_results(&mut state, &batch, &chapter, &map_segments(&queue))
            .expect("keep partial narration");
        assert!(summary.contains("Narration cancelled"));
        let paragraph_id = state.book.as_ref().unwrap().chapters[0].paragraphs[0].id;
        let chapter = &state.book.as_ref().unwrap().chapters[0];
        assert_eq!(chapter.paragraphs[0].audio_segments.len(), 1);
        assert_eq!(
            chapter.paragraphs[0].audio_segments[0].paragraph_id,
            Some(paragraph_id)
        );
        assert!(chapter.paragraphs[1].audio_segments.is_empty());
        assert!(
            chapter.audio.is_none(),
            "partial narration is not exportable"
        );
        state.selected_voice = Some(Uuid::new_v4());
        let mut jobs = JobsState::default();
        state.resume_queue(&mut jobs);
        assert!(jobs.books.is_running());
        assert_eq!(state.narration_queue.len(), 1);
        let Some(crate::jobs::BooksJobRequest::Narration { queue, chapter, .. }) =
            jobs.books.pending.clone()
        else {
            panic!("resume should queue narration");
        };
        let batch = NarrationBatchResult {
            completed: results.into_iter().skip(1).collect(),
            cancelled: false,
        };
        apply_narration_results(&mut state, &batch, &chapter, &map_segments(&queue))
            .expect("merge completed and resumed audio");
        let chapter = &state.book.as_ref().unwrap().chapters[0];
        assert!(chapter.audio.is_some());
        assert_eq!(chapter.audio.as_ref().unwrap().duration_ms, 200);
        assert!(state.narration_queue.is_empty());
    }

    #[test]
    fn a_different_chapter_cannot_consume_a_cancelled_resume_queue() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let (mut book, _chapter, queue, _results) = fixture(directory.path());
        book.chapters.push(Chapter::new(
            "Chapter 2",
            vec![Paragraph::new("Other text.")],
        ));
        let mut state = BooksViewState::new(&meais_core::MeaisPaths::from_home(directory.path()));
        state.book = Some(book);
        state.selected_voice = Some(Uuid::new_v4());
        state.narration_queue = queue;
        state.selected_chapter = 1;
        let mut jobs = JobsState::default();
        state.resume_queue(&mut jobs);
        assert!(!jobs.books.is_running());
        assert!(state.notice.as_deref().is_some_and(
            |notice| notice.contains("Select the chapter whose narration was cancelled")
        ));
    }

    #[tokio::test]
    async fn gui_russian_queue_uses_shared_neural_stress_and_dictionary_fallback() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let chapter = Chapter::new(
            "Русская глава",
            vec![
                Paragraph::new("Он сказал замо\u{301}к"),
                Paragraph::new("молоко и звонит"),
            ],
        );
        let mut queue = NarrationQueue::new();
        queue
            .enqueue_chapter(&chapter, Uuid::new_v4(), "ru", directory.path())
            .expect("queue Russian narration");

        prepare_russian_narration(&mut queue, |text| async move {
            Ok(if text.starts_with("Он") {
                "О\u{301}н сказа\u{301}л замок".into()
            } else {
                "Молоко\u{301} и звони\u{301}т".into()
            })
        })
        .await;
        let texts = queue
            .jobs()
            .map(|job| job.request.text.as_str())
            .collect::<Vec<_>>();
        assert_eq!(texts[0], "О\u{301}н сказа\u{301}л замо\u{301}к");
        assert!(texts[1].contains("Молоко\u{301}"));

        let mut fallback_queue = NarrationQueue::new();
        fallback_queue
            .enqueue_chapter(&chapter, Uuid::new_v4(), "ru", directory.path())
            .expect("queue fallback narration");
        let mut calls = 0;
        prepare_russian_narration(&mut fallback_queue, |_text| {
            calls += 1;
            async {
                Err(meais_books::BooksError::Worker(
                    "accentuator unavailable".into(),
                ))
            }
        })
        .await;
        assert_eq!(calls, 1);
        let texts = fallback_queue
            .jobs()
            .map(|job| job.request.text.as_str())
            .collect::<Vec<_>>();
        assert_eq!(texts[0], "Он сказал замо\u{301}к");
        assert_eq!(texts[1], "молоко\u{301} и звони\u{301}т");
    }

    #[test]
    fn assembly_executes_export_on_blocking_task_and_revokes_requests() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let book = BookProject::new(BookMetadata {
            title: "Export".into(),
            ..BookMetadata::default()
        });
        let mut chapter = Chapter::new("Chapter 1", vec![Paragraph::new("Export me.")]);
        chapter.audio = Some(write_sample(&directory.path().join("chapter.wav")));
        let mut book = book;
        book.chapters.push(chapter);
        let output = directory.path().join("audiobook.wav");
        let plan = AssemblyPlanner::plan(AssemblySpec::from_project(
            &book,
            output.clone(),
            ExportFormat::Wav,
        ))
        .expect("assembly plan");
        let mut jobs = JobsState::default();
        jobs.start_books(BooksJobRequest::Assemble(plan))
            .expect("export request");
        let mut state = AppState::new(meais_core::MeaisPaths::from_home(directory.path()));
        state.books.book = Some(book);
        state.jobs = jobs;
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let mut jobs_runtime = JobRuntime::default();
        {
            let _guard = runtime.enter();
            jobs_runtime.start_books(&mut state, &runtime);
        }
        for _ in 0..200 {
            jobs_runtime.poll_books(&mut state);
            if state
                .jobs
                .books
                .progress
                .as_ref()
                .is_some_and(|progress| !progress.is_running())
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(output.is_file(), "an actual audiobook must be written");
        assert_eq!(
            state
                .jobs
                .books
                .progress
                .as_ref()
                .map(|progress| progress.status),
            Some(crate::ui::JobStatus::Completed)
        );
        assert_eq!(state.books.audiobook_output, output.to_string_lossy());
        assert!(state.jobs.books.pending.is_none());
    }
}
