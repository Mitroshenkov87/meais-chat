use crate::state::QualityPreset;
use meais_books::audiobook::assembly::AssemblyPlan;
use meais_books::audiobook::assembly::AssemblyPlanner;
use meais_books::audiobook::assembly::AssemblySpec;
use meais_books::audiobook::ingest::ingest_book;
use meais_books::audiobook::model::BookProject;
use meais_books::audiobook::model::ExportFormat;
use meais_books::audiobook::playback::PlaybackState;
use meais_books::audiobook::playback::PlaybackStatus;
use meais_books::audiobook::russian::dictionary_stress;
use meais_books::audiobook::russian::russian_stress_enabled;
use meais_books::audiobook::tts_worker::NarrationQueue;
use meais_books::audiobook::voice_training::default_tts_model_for_language;
use meais_books::audiobook::voices::VoiceProfile;
use meais_books::audiobook::voices::VoiceRegistry;
use meais_books::plotweaver::bible::CharacterSheet;
use meais_books::plotweaver::bible::PlotProject;
use meais_books::plotweaver::bible::TimelineEvent;
use meais_books::plotweaver::bible::WorldEntry;
use meais_books::plotweaver::continuity::ContinuityChecker;
use meais_books::plotweaver::continuity::ContinuityReport;
use meais_books::plotweaver::export::ManuscriptExporter;
use meais_books::plotweaver::export::ManuscriptFormat;
use meais_books::plotweaver::export::ManuscriptProvenance;
use meais_books::plotweaver::workflow::ChapterDraft;
use meais_books::plotweaver::workflow::OutlineNode;
use meais_chat_engine::DEFAULT_MODEL_ID;
use meais_core::MeaisPaths;
use meais_dubbing::media::ffprobe_command;
use meais_dubbing::media::parse_ffprobe_json;
use meais_dubbing::media::CommandSpec;
use meais_dubbing::media::MediaProbeResult;
use meais_dubbing::segments::DiarizedTranscript;
use meais_dubbing::segments::SpeakerId;
use meais_dubbing::segments::TranscriptSegment;
use meais_dubbing::DubbingJobConfig;
use meais_dubbing::DubbingJobState;
use meais_dubbing::DubbingPipeline;
use meais_dubbing::LanguageCode;
use meais_dubbing::PipelineStage;
use meais_dubbing::DEFAULT_CHECKPOINT_FILE;
use meais_dubbing::PIPELINE_STAGES;
use serde::Deserialize;
use serde::Serialize;
use std::path::Path;
use std::path::PathBuf;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BooksMode {
    Audiobook,
    Plotweaver,
}

pub struct BooksViewState {
    pub mode: BooksMode,
    pub source_path: String,
    pub book: Option<BookProject>,
    pub selected_chapter: usize,
    pub incoming_text: String,
    pub voices: Vec<VoiceProfile>,
    pub selected_voice: Option<Uuid>,
    pub apply_russian_stress: bool,
    pub normalize_text: bool,
    pub prepare_with_llm: bool,
    pub prep_source_lang: String,
    pub prep_target_lang: String,
    pub narration_queue: NarrationQueue,
    pub playback: Option<PlaybackState>,
    pub playback_pending: Option<crate::jobs::PlaybackCommand>,
    pub audiobook_output: String,
    pub audiobook_format: ExportFormat,
    pub playback_path: Option<PathBuf>,
    pub assembly: Option<AssemblyPlan>,
    pub plot: Option<PlotProject>,
    pub plot_path: String,
    pub plot_title: String,
    pub plot_premise: String,
    pub plot_genre: String,
    pub entity_name: String,
    pub entity_role: String,
    pub entity_description: String,
    pub draft_title: String,
    pub draft_content: String,
    pub continuity: Option<ContinuityReport>,
    pub manuscript_format: ManuscriptFormat,
    pub manuscript_output: String,
    pub notice: Option<String>,
}

impl BooksViewState {
    pub fn new(paths: &MeaisPaths) -> Self {
        let voices = VoiceRegistry::load(paths)
            .map(|registry| registry.list().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        let selected_voice = voices.first().map(|voice| voice.id);
        Self {
            mode: BooksMode::Audiobook,
            source_path: String::new(),
            book: None,
            selected_chapter: 0,
            incoming_text: String::new(),
            voices,
            selected_voice,
            apply_russian_stress: true,
            normalize_text: true,
            prepare_with_llm: false,
            prep_source_lang: String::new(),
            prep_target_lang: "ru".into(),
            narration_queue: NarrationQueue::new(),
            playback: None,
            playback_pending: None,
            audiobook_output: paths
                .home()
                .join("exports")
                .join("audiobooks")
                .join("audiobook.m4b")
                .to_string_lossy()
                .into_owned(),
            audiobook_format: ExportFormat::M4b,
            playback_path: None,
            assembly: None,
            plot: None,
            plot_path: paths
                .home()
                .join("exports")
                .join("plotweaver")
                .join("plot-project.json")
                .to_string_lossy()
                .into_owned(),
            plot_title: "Untitled story".into(),
            plot_premise: String::new(),
            plot_genre: String::new(),
            entity_name: String::new(),
            entity_role: "Character".into(),
            entity_description: String::new(),
            draft_title: String::new(),
            draft_content: String::new(),
            continuity: None,
            manuscript_format: ManuscriptFormat::Markdown,
            manuscript_output: paths
                .home()
                .join("exports")
                .join("manuscripts")
                .join("manuscript.md")
                .to_string_lossy()
                .into_owned(),
            notice: None,
        }
    }

    pub fn load_book(&mut self) {
        match ingest_book(self.source_path.trim()) {
            Ok(book) => {
                self.clear_playback();
                self.book = Some(book);
                self.selected_chapter = 0;
                self.refresh_playback();
                self.narration_queue = NarrationQueue::new();
                self.assembly = None;
                self.notice = Some("Book ingested".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn selected_chapter(&self) -> Option<&meais_books::audiobook::model::Chapter> {
        let book = self.book.as_ref()?;
        let index = self
            .selected_chapter
            .min(book.chapters.len().saturating_sub(1));
        book.chapters.get(index)
    }

    pub fn normalized_preview(&self) -> String {
        let text = self
            .selected_chapter()
            .and_then(|chapter| chapter.paragraphs.first())
            .map(|paragraph| paragraph.text.as_str())
            .unwrap_or(&self.incoming_text);
        let text = if self.normalize_text {
            meais_books::audiobook::ingest::normalize_unicode(text)
        } else {
            text.to_owned()
        };
        if self.apply_russian_stress {
            dictionary_stress(&text)
        } else {
            text
        }
    }

    pub fn start_queue_chapter(&mut self, jobs: &mut crate::jobs::JobsState) {
        self.start_narration(jobs, false);
    }

    pub fn resume_queue(&mut self, jobs: &mut crate::jobs::JobsState) {
        self.start_narration(jobs, true);
    }

    fn start_narration(&mut self, jobs: &mut crate::jobs::JobsState, resume: bool) {
        if jobs.books.is_running() {
            self.notice = Some("A Books narration or assembly job is already running".into());
            return;
        }
        if self.selected_voice.is_none() {
            self.notice = Some("Create a voice profile before queuing narration".into());
            return;
        }
        let Some(chapter) = self.selected_chapter().cloned() else {
            self.notice = Some("Load a book and select a chapter before narration".into());
            return;
        };
        if resume
            && self
                .narration_queue
                .jobs()
                .any(|job| job.request.chapter_id != chapter.id)
        {
            self.notice = Some(
                "Select the chapter whose narration was cancelled, or start a new narration".into(),
            );
            return;
        }
        let mut queue = NarrationQueue::new();
        let count = if resume {
            for job in self.narration_queue.jobs() {
                if job.status == meais_books::audiobook::model::NarrationStatus::Completed
                    && job.result.is_some()
                {
                    continue;
                }
                if let Err(error) = queue.enqueue(job.request.clone()) {
                    self.notice = Some(error.to_string());
                    return;
                }
            }
            queue.len()
        } else {
            let Some(book) = &self.book else {
                return;
            };
            let output = PathBuf::from(&self.audiobook_output)
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("segments");
            match queue.enqueue_chapter(
                &chapter,
                self.selected_voice.expect("voice checked above"),
                &book.metadata.language,
                output,
            ) {
                Ok(count) => count,
                Err(error) => {
                    self.notice = Some(error.to_string());
                    return;
                }
            }
        };
        if count == 0 {
            self.notice = Some("No unfinished text to narrate".into());
            return;
        }
        if self.prepare_with_llm {
            let source_lang = Some(self.prep_source_lang.trim())
                .filter(|lang| !lang.is_empty())
                .map(str::to_owned);
            let prep = meais_books::audiobook::text_prep::TextPrepOptions {
                source_lang,
                target_lang: self.prep_target_lang.trim().into(),
                ..Default::default()
            };
            let encoded = match serde_json::to_value(prep) {
                Ok(encoded) => encoded,
                Err(error) => {
                    self.notice = Some(error.to_string());
                    return;
                }
            };
            for job in queue.jobs_mut() {
                job.request
                    .parameters
                    .insert("text_prep".into(), encoded.clone());
            }
        }
        let chapter_id = chapter.id;
        let language = self
            .book
            .as_ref()
            .map(|book| book.metadata.language.as_str())
            .unwrap_or_default();
        let model_id = default_tts_model_for_language(language).to_owned();
        let russian_stress = russian_stress_enabled(language, false, !self.apply_russian_stress);
        match jobs.start_books(crate::jobs::BooksJobRequest::Narration {
            queue: queue.clone(),
            model_id,
            chapter,
            russian_stress,
        }) {
            Ok(_) => {
                if !resume {
                    self.stop_playback();
                    if let Some(stored) = self.book.as_mut().and_then(|book| {
                        book.chapters.iter_mut().find(|item| item.id == chapter_id)
                    }) {
                        stored.audio = None;
                        stored.narration = meais_books::audiobook::model::NarrationStatus::Queued;
                        for paragraph in &mut stored.paragraphs {
                            paragraph.audio_segments.clear();
                            if !paragraph.text.trim().is_empty() {
                                paragraph.narration =
                                    meais_books::audiobook::model::NarrationStatus::Queued;
                            }
                        }
                    }
                    self.refresh_playback();
                }
                self.narration_queue = queue;
                self.notice = Some(format!("Narration queued · {count} segments"));
            }
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn start_assembly(&mut self, jobs: &mut crate::jobs::JobsState) {
        if jobs.books.is_running() {
            self.notice = Some("A Books narration or assembly job is already running".into());
            return;
        }
        let Some(book) = &self.book else {
            self.notice = Some("Load a book before assembly".into());
            return;
        };
        if book.chapters.is_empty() {
            self.notice = Some("The book has no chapters".into());
            return;
        }
        if book.chapters.iter().any(|chapter| chapter.audio.is_none()) {
            self.notice = Some("Narrate every chapter before assembling the audiobook".into());
            return;
        }
        let spec =
            AssemblySpec::from_project(book, self.audiobook_output.clone(), self.audiobook_format);
        match AssemblyPlanner::plan(spec) {
            Ok(plan) => {
                match jobs.start_books(crate::jobs::BooksJobRequest::Assemble(plan.clone())) {
                    Ok(_) => {
                        self.notice = Some(format!(
                            "Audiobook assembly queued · {}",
                            self.audiobook_output
                        ));
                        self.assembly = Some(plan);
                    }
                    Err(error) => self.notice = Some(error),
                }
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn preview_audio_path(&self) -> Option<PathBuf> {
        let chapter = self.selected_chapter()?;
        chapter
            .audio
            .as_ref()
            .map(|audio| audio.path.clone())
            .or_else(|| {
                chapter
                    .paragraphs
                    .first()?
                    .audio_segments
                    .first()
                    .map(|audio| audio.path.clone())
            })
    }

    pub fn refresh_playback(&mut self) -> bool {
        self.playback_path = self.preview_audio_path();
        let previous = self.playback.take();
        let selected = self.selected_chapter().map(|chapter| chapter.id);
        self.playback = self
            .book
            .as_ref()
            .and_then(|book| PlaybackState::new(book).ok());
        if let (Some(playback), Some(previous)) = (self.playback.as_mut(), previous) {
            playback.speed = previous.speed;
            playback.volume = previous.volume;
            if previous.project_id == playback.project_id {
                if let Some(chapter_id) = selected {
                    let _ = playback.jump_to_chapter(chapter_id);
                    if previous.position.chapter_id == chapter_id {
                        playback.position = previous.position;
                        playback.status = previous.status;
                    }
                }
            } else if let Some(chapter_id) = selected {
                let _ = playback.jump_to_chapter(chapter_id);
            }
        }
        self.playback_path.is_some()
    }

    pub fn select_chapter(&mut self, index: usize) {
        if self.selected_chapter == index
            || self
                .book
                .as_ref()
                .is_none_or(|book| index >= book.chapters.len())
        {
            return;
        }
        self.stop_playback();
        self.selected_chapter = index;
        self.refresh_playback();
    }

    pub fn playback_parameters(&self) -> Option<crate::jobs::PlaybackParameters> {
        let playback = self.playback.as_ref()?;
        Some(crate::jobs::PlaybackParameters {
            path: self.playback_path.clone()?,
            chapter_id: playback.position.chapter_id,
            start_ms: playback.position.position_ms,
            speed: playback.speed,
            volume: playback.volume,
        })
    }

    pub fn toggle_playback(&mut self) -> Option<crate::jobs::PlaybackCommand> {
        if self.playback_path.is_none() {
            self.notice = Some("Narrate the selected chapter first to create preview audio".into());
            return None;
        }
        let playback = self.playback.as_mut()?;
        match playback.status {
            PlaybackStatus::Playing | PlaybackStatus::Buffering => {
                playback.pause();
                Some(crate::jobs::PlaybackCommand::Pause)
            }
            PlaybackStatus::Paused => {
                playback.play();
                Some(crate::jobs::PlaybackCommand::Resume)
            }
            PlaybackStatus::Stopped | PlaybackStatus::Ended => {
                playback.play();
                None
            }
        }
    }

    pub fn stop_playback(&mut self) {
        if let Some(playback) = self.playback.as_mut() {
            playback.stop();
        }
        self.playback_pending = Some(crate::jobs::PlaybackCommand::Stop);
    }

    pub fn clear_playback(&mut self) {
        if let Some(playback) = self.playback.as_mut() {
            playback.stop();
        }
        self.playback_path = None;
        self.playback_pending = Some(crate::jobs::PlaybackCommand::Stop);
    }

    pub fn create_plot(&mut self) {
        let mut plot = PlotProject::new(self.plot_title.clone(), self.plot_premise.clone());
        plot.genre = self.plot_genre.clone();
        self.plot = Some(plot);
        self.continuity = None;
        self.notice = Some("Plotweaver project created".into());
    }

    pub fn load_plot(&mut self) {
        match PlotProject::load_from(self.plot_path.trim()) {
            Ok(plot) => {
                self.plot_title = plot.title.clone();
                self.plot_premise = plot.premise.clone();
                self.plot_genre = plot.genre.clone();
                self.plot = Some(plot);
                self.notice = Some("Plotweaver project loaded".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn save_plot(&mut self) {
        let Some(plot) = &mut self.plot else {
            return;
        };
        let result = if self.plot_path.trim().is_empty() {
            None
        } else if let Err(error) = ensure_parent_directory(&self.plot_path) {
            self.notice = Some(error.to_string());
            return;
        } else {
            Some(plot.save_to(self.plot_path.trim()))
        };
        match result {
            Some(Ok(())) => self.notice = Some("Plotweaver project saved".into()),
            Some(Err(error)) => self.notice = Some(error.to_string()),
            None => self.notice = Some("Choose a project JSON path before saving".into()),
        }
    }

    pub fn append_outline(&mut self, text: &str) {
        let plot = self.plot.get_or_insert_with(|| {
            PlotProject::new("Handoff story", "Created from a Chat handoff")
        });
        let order = plot.outline.len();
        plot.outline.push(OutlineNode::new(
            format!("Outline {}", order + 1),
            text,
            order,
        ));
    }

    pub fn add_entity(&mut self) {
        let Some(plot) = &mut self.plot else {
            self.notice = Some("Create a Plotweaver project first".into());
            return;
        };
        if self.entity_name.trim().is_empty() {
            return;
        }
        match self.entity_role.as_str() {
            "Location" => {
                plot.bible.world.push(WorldEntry::new(
                    self.entity_name.clone(),
                    "Location",
                    self.entity_description.clone(),
                ));
            }
            "Timeline event" => {
                let order = plot.bible.timeline.len() as i64;
                plot.bible.timeline.push(TimelineEvent::new(
                    self.entity_name.clone(),
                    self.entity_description.clone(),
                    order,
                ));
            }
            _ => {
                plot.bible.characters.push(CharacterSheet::new(
                    self.entity_name.clone(),
                    self.entity_role.clone(),
                ));
                if let Some(character) = plot.bible.characters.last_mut() {
                    character.description = self.entity_description.clone();
                }
            }
        }
        self.entity_name.clear();
        self.entity_description.clear();
    }

    pub fn add_draft(&mut self) {
        let Some(plot) = &mut self.plot else {
            return;
        };
        if self.draft_title.trim().is_empty() {
            return;
        }
        let order = plot.drafts.len();
        plot.drafts.push(ChapterDraft::new(
            self.draft_title.clone(),
            self.draft_content.clone(),
            order,
        ));
        self.draft_title.clear();
        self.draft_content.clear();
    }

    pub fn check_continuity(&mut self) {
        if let Some(plot) = &self.plot {
            self.continuity = Some(ContinuityChecker.check_project(plot));
        }
    }

    pub fn export_manuscript(&mut self) {
        let Some(plot) = &self.plot else {
            return;
        };
        let exporter = ManuscriptExporter::new(ManuscriptProvenance {
            app_version: env!("CARGO_PKG_VERSION").into(),
            model_id: DEFAULT_MODEL_ID.into(),
            model_sha256: "unavailable".into(),
            license: meais_core::mdl::LicenseInfo {
                spdx: "NOASSERTION".into(),
                name: None,
                url: None,
            },
        });
        if let Err(error) = ensure_parent_directory(&self.manuscript_output) {
            self.notice = Some(error.to_string());
            return;
        }
        match exporter.export(plot, self.manuscript_format, self.manuscript_output.trim()) {
            Ok(export) => {
                self.notice = Some(format!("Exported {}", export.output_path.display()));
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }
}

fn ensure_parent_directory(path: &str) -> std::io::Result<()> {
    if let Some(parent) = Path::new(path.trim())
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

pub struct DubbingViewState {
    pub input_path: String,
    pub output_path: String,
    pub work_dir: String,
    pub source_language: String,
    pub target_language: String,
    pub probe: Option<MediaProbeResult>,
    pub transcript_draft: Option<DiarizedTranscript>,
    pub probe_json_path: String,
    pub state: Option<DubbingJobState>,
    pub selected_stage: PipelineStage,
    pub checkpoint_path: String,
    pub translation_options: meais_dubbing::TranslationOptions,
    pub notice: Option<String>,
}

impl Default for DubbingViewState {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: "dubbed.mkv".into(),
            work_dir: "dubbing-work".into(),
            source_language: String::new(),
            target_language: "ru".into(),
            probe: None,
            transcript_draft: None,
            probe_json_path: String::new(),
            state: None,
            selected_stage: PipelineStage::Probe,
            checkpoint_path: format!("dubbing-work/{DEFAULT_CHECKPOINT_FILE}"),
            translation_options: meais_dubbing::TranslationOptions::default(),
            notice: None,
        }
    }
}

impl DubbingViewState {
    pub fn set_input_path(&mut self, path: PathBuf) {
        if self.input_path.trim() != path.to_string_lossy().trim() {
            self.state = None;
        }
        self.input_path = path.to_string_lossy().into_owned();
        self.probe = None;
    }

    pub fn set_project_path(&mut self, path: PathBuf) {
        self.checkpoint_path = path.to_string_lossy().into_owned();
    }

    pub fn apply_quality_preset(&mut self, preset: QualityPreset) {
        let (context_tokens, max_output_tokens, max_segments_per_batch) = match preset {
            QualityPreset::Low => (8_192, 1_024, 4),
            QualityPreset::Medium => (12_288, 1_536, 8),
            QualityPreset::Optimal => (16_384, 2_048, 12),
            QualityPreset::High => (16_384, 2_048, 6),
        };
        self.translation_options.context_tokens = context_tokens;
        self.translation_options.max_output_tokens = max_output_tokens;
        self.translation_options.max_segments_per_batch = max_segments_per_batch;
    }

    pub fn build_config(&self) -> Result<DubbingJobConfig, String> {
        let target =
            LanguageCode::new(self.target_language.clone()).map_err(|error| error.to_string())?;
        let mut config = DubbingJobConfig::new(
            self.input_path.trim(),
            self.output_path.trim(),
            self.work_dir.trim(),
            target,
        );
        config.source_language = if self.source_language.trim().is_empty() {
            None
        } else {
            Some(
                LanguageCode::new(self.source_language.clone())
                    .map_err(|error| error.to_string())?,
            )
        };
        config.validate().map_err(|error| error.to_string())?;
        Ok(config)
    }

    pub fn probe_command(&self) -> CommandSpec {
        ffprobe_command("ffprobe", self.input_path.trim())
    }

    pub fn load_probe_json(&mut self) {
        let result = std::fs::read_to_string(self.probe_json_path.trim())
            .map_err(|error| error.to_string())
            .and_then(|json| parse_ffprobe_json(&json).map_err(|error| error.to_string()));
        match result {
            Ok(probe) => {
                if let Err(error) = probe.validate_for_dubbing() {
                    self.notice = Some(error.to_string());
                } else {
                    self.notice = Some("Media probe loaded".into());
                }
                self.probe = Some(probe);
            }
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn create_job(&mut self) {
        match self
            .build_config()
            .and_then(|config| DubbingJobState::new(config).map_err(|error| error.to_string()))
        {
            Ok(mut state) => {
                self.checkpoint_path = DubbingPipeline::checkpoint_path(&state.config)
                    .to_string_lossy()
                    .into_owned();
                if let Some(transcript) = self.transcript_draft.take() {
                    if let Some(record) = state
                        .stages
                        .iter_mut()
                        .find(|record| record.stage == PipelineStage::AsrAndDiarization)
                    {
                        record.artifacts.transcript = Some(transcript);
                    }
                }
                self.state = Some(state);
                self.notice = Some(format!("Created {} pipeline stages", PIPELINE_STAGES.len()));
            }
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn load_checkpoint(&mut self) {
        match DubbingJobState::load(self.checkpoint_path.trim()) {
            Ok(state) => {
                self.probe = state
                    .record(PipelineStage::Probe)
                    .and_then(|record| record.artifacts.probe.clone());
                self.state = Some(state);
                self.notice = Some("Checkpoint loaded".into());
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn save_checkpoint(&mut self) {
        match self.persist_checkpoint() {
            Ok(_) => self.notice = Some("Checkpoint saved".into()),
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn persist_checkpoint(&self) -> Result<PathBuf, String> {
        let job = self
            .state
            .as_ref()
            .ok_or_else(|| "Create or load a dubbing job first".to_owned())?;
        let path = PathBuf::from(self.checkpoint_path.trim());
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        job.save(&path).map_err(|error| error.to_string())?;
        Ok(path)
    }

    pub fn start_pipeline(&mut self, jobs: &mut crate::jobs::JobsState) -> Result<String, String> {
        if self.state.is_none() {
            self.create_job();
        }
        let Some(job_id) = self.state.as_ref().map(|job| job.job_id) else {
            return Err(self
                .notice
                .clone()
                .unwrap_or_else(|| "Create or load a dubbing job first".into()));
        };
        self.persist_checkpoint()
            .and_then(|checkpoint| jobs.start_dubbing(checkpoint, job_id))?;
        self.notice = Some("Dub Studio pipeline started".into());
        Ok(job_id.to_string())
    }

    pub fn resume_stage(&self) -> Option<PipelineStage> {
        self.state.as_ref()?.next_pending_stage()
    }

    pub fn select_stage(&mut self, stage: PipelineStage) {
        self.selected_stage = stage;
    }

    pub fn apply_incoming_translation(&mut self, text: &str) {
        if text.trim().is_empty() {
            return;
        }
        let speaker = SpeakerId::new("chat-handoff")
            .unwrap_or_else(|_| SpeakerId::new("speaker").expect("valid speaker"));
        let segment = TranscriptSegment::new(speaker.clone(), 0, 4_000, text);
        let transcript = DiarizedTranscript {
            source_language: LanguageCode::new(self.source_language.clone()).ok(),
            speakers: vec![meais_dubbing::SpeakerProfile::new(speaker)],
            segments: vec![segment],
        };
        if let Some(state) = &mut self.state {
            if let Some(record) = state
                .stages
                .iter_mut()
                .find(|record| record.stage == PipelineStage::AsrAndDiarization)
            {
                record.artifacts.transcript = Some(transcript);
            }
        } else {
            self.transcript_draft = Some(transcript);
        }
        self.notice = Some("Translation handoff added to the transcript editor".into());
    }
}

#[cfg(test)]
mod live_execution_tests {
    use super::*;
    use meais_books::audiobook::model::{BookMetadata, Chapter, Paragraph};

    fn book() -> BookProject {
        let mut book = BookProject::new(BookMetadata {
            title: "Live narration".into(),
            language: "en".into(),
            ..BookMetadata::default()
        });
        book.chapters = vec![Chapter::new(
            "Chapter 1",
            vec![Paragraph::new("Hello narration.")],
        )];
        book
    }

    #[test]
    fn narration_and_assembly_are_live_exclusive_jobs() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let mut state = BooksViewState::new(&paths);
        let mut jobs = crate::jobs::JobsState::default();
        state.book = Some(book());
        state.selected_voice = Some(Uuid::new_v4());
        state.audiobook_output = directory
            .path()
            .join("book.m4b")
            .to_string_lossy()
            .into_owned();
        state.start_queue_chapter(&mut jobs);
        assert!(jobs.books.is_running());
        assert!(matches!(
            jobs.books.pending,
            Some(crate::jobs::BooksJobRequest::Narration { .. })
        ));
        state.start_assembly(&mut jobs);
        assert_eq!(
            state.notice.as_deref(),
            Some("A Books narration or assembly job is already running")
        );
        jobs.cancel_books();
        assert!(jobs
            .books
            .cancellation
            .as_ref()
            .is_some_and(|token| token.is_cancelled()));
    }

    #[test]
    fn russian_narration_request_uses_shared_model_and_stress_wiring() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let mut state = BooksViewState::new(&paths);
        let mut russian_book = book();
        russian_book.metadata.language = "ru-RU".into();
        russian_book.chapters[0].paragraphs[0].text = "молоко и звонит".into();
        state.book = Some(russian_book);
        state.selected_voice = Some(Uuid::new_v4());
        let mut jobs = crate::jobs::JobsState::default();

        state.start_queue_chapter(&mut jobs);

        let Some(crate::jobs::BooksJobRequest::Narration {
            queue,
            model_id,
            russian_stress,
            ..
        }) = jobs.books.pending.as_ref()
        else {
            panic!("expected narration request");
        };
        assert_eq!(
            model_id,
            meais_books::audiobook::voice_training::DEFAULT_RUSSIAN_TTS_MODEL
        );
        assert!(*russian_stress);
        assert_eq!(queue.jobs().next().unwrap().request.text, "молоко и звонит");
        assert_eq!(state.normalized_preview(), "молоко\u{301} и звони\u{301}т");
        jobs.cancel_books();
    }

    #[test]
    fn dubbing_launch_persists_a_new_job_before_execution() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut state = DubbingViewState {
            input_path: directory.path().join("source.mkv").display().to_string(),
            output_path: directory.path().join("dubbed.mkv").display().to_string(),
            work_dir: directory.path().join("work").display().to_string(),
            ..DubbingViewState::default()
        };
        let mut jobs = crate::jobs::JobsState::default();
        let id = state
            .start_pipeline(&mut jobs)
            .expect("start real pipeline");
        assert!(jobs
            .dubbing
            .progress
            .as_ref()
            .is_some_and(crate::ui::JobProgress::is_running));
        assert_eq!(
            state
                .state
                .as_ref()
                .map(|job| job.job_id.to_string())
                .as_deref(),
            Some(id.as_str())
        );
        assert!(state.start_pipeline(&mut jobs).is_err());
        jobs.cancel_dubbing();
        assert!(jobs
            .dubbing
            .cancellation
            .as_ref()
            .is_some_and(|token| token.is_cancelled()));
    }

    #[test]
    fn playback_starts_only_with_generated_or_chapter_audio() {
        let paths = MeaisPaths::from_home("tests");
        let mut state = BooksViewState::new(&paths);
        state.book = Some(book());
        assert!(!state.refresh_playback());
        assert_eq!(state.toggle_playback(), None);
        assert_eq!(
            state.playback.as_ref().map(|playback| playback.status),
            Some(PlaybackStatus::Stopped)
        );
        let audio =
            meais_books::audiobook::model::AudioSegmentRef::new("chapter.wav", 100, 24_000, 1);
        state.book.as_mut().unwrap().chapters[0].audio = Some(audio);
        assert!(state.refresh_playback());
        assert_eq!(state.toggle_playback(), None);
        let parameters = state.playback_parameters().expect("playback request");
        assert_eq!(parameters.path, PathBuf::from("chapter.wav"));
        assert_eq!(parameters.start_ms, 0);
        assert_eq!(
            state.playback.as_ref().map(|playback| playback.status),
            Some(PlaybackStatus::Playing)
        );
        assert_eq!(
            state.toggle_playback(),
            Some(crate::jobs::PlaybackCommand::Pause)
        );
        assert_eq!(
            state.playback.as_ref().map(|playback| playback.status),
            Some(PlaybackStatus::Paused)
        );
        assert_eq!(
            state.toggle_playback(),
            Some(crate::jobs::PlaybackCommand::Resume)
        );
        state.clear_playback();
        assert!(state.playback_path.is_none());
        assert_eq!(
            state.playback_pending,
            Some(crate::jobs::PlaybackCommand::Stop)
        );
    }
}

#[cfg(test)]
mod model_default_tests {
    use meais_books::audiobook::voice_training::{
        default_tts_model_for_language, DEFAULT_RUSSIAN_TTS_MODEL,
    };

    #[test]
    fn narration_uses_the_shared_russian_stress_clone_default() {
        assert_eq!(
            default_tts_model_for_language("ru"),
            DEFAULT_RUSSIAN_TTS_MODEL
        );
        assert!(!default_tts_model_for_language("ru").contains("0.6b"));
    }
}
