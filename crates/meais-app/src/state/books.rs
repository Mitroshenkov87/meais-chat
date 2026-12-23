use meais_books::audiobook::assembly::AssemblyPlan;
use meais_books::audiobook::assembly::AssemblyPlanner;
use meais_books::audiobook::assembly::AssemblySpec;
use meais_books::audiobook::ingest::ingest_book;
use meais_books::audiobook::model::BookProject;
use meais_books::audiobook::model::ExportFormat;
use meais_books::audiobook::playback::PlaybackState;
use meais_books::audiobook::playback::PlaybackStatus;
use meais_books::audiobook::russian::normalize_explicit_stress;
use meais_books::audiobook::russian::StressDictionary;
use meais_books::audiobook::tts_worker::NarrationQueue;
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
    pub narration_queue: NarrationQueue,
    pub playback: Option<PlaybackState>,
    pub audiobook_output: String,
    pub audiobook_format: ExportFormat,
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
            narration_queue: NarrationQueue::new(),
            playback: None,
            audiobook_output: "audiobook.m4b".into(),
            audiobook_format: ExportFormat::M4b,
            assembly: None,
            plot: None,
            plot_path: String::new(),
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
            manuscript_output: "manuscript.md".into(),
            notice: None,
        }
    }

    pub fn load_book(&mut self) {
        match ingest_book(self.source_path.trim()) {
            Ok(book) => {
                self.playback = PlaybackState::new(&book).ok();
                self.book = Some(book);
                self.selected_chapter = 0;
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
            normalize_explicit_stress(&StressDictionary::russian_defaults().apply_stress(&text))
        } else {
            text
        }
    }

    pub fn queue_chapter(&mut self) {
        let Some(voice_id) = self.selected_voice else {
            self.notice = Some("Create a voice profile before queuing narration".into());
            return;
        };
        let Some(book) = &self.book else {
            return;
        };
        let Some(chapter) = book.chapters.get(self.selected_chapter) else {
            return;
        };
        let output = PathBuf::from(&self.audiobook_output)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("segments");
        match self.narration_queue.enqueue_chapter(
            chapter,
            voice_id,
            &book.metadata.language,
            output,
        ) {
            Ok(count) => {
                self.notice = Some(format!(
                    "Narration plan preview only (no audio generated): {count} segments"
                ))
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn plan_assembly(&mut self) {
        let Some(book) = &self.book else {
            return;
        };
        let spec =
            AssemblySpec::from_project(book, self.audiobook_output.clone(), self.audiobook_format);
        match AssemblyPlanner::plan(spec) {
            Ok(plan) => {
                self.notice = Some(format!(
                    "Assembly plan preview only (no audiobook file written): {:.1} minutes",
                    plan.total_duration_ms as f64 / 60_000.0
                ));
                self.assembly = Some(plan);
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    pub fn toggle_playback(&mut self) {
        if let Some(playback) = &mut self.playback {
            if playback.status == PlaybackStatus::Playing {
                playback.pause();
            } else {
                playback.play();
            }
        }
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
        match exporter.export(plot, self.manuscript_format, self.manuscript_output.trim()) {
            Ok(export) => {
                self.notice = Some(format!("Exported {}", export.output_path.display()));
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }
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
        self.input_path = path.to_string_lossy().into_owned();
        self.probe = None;
    }

    pub fn set_project_path(&mut self, path: PathBuf) {
        self.checkpoint_path = path.to_string_lossy().into_owned();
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
        let Some(state) = &self.state else {
            return;
        };
        match state.save(self.checkpoint_path.trim()) {
            Ok(()) => self.notice = Some("Checkpoint saved".into()),
            Err(error) => self.notice = Some(error.to_string()),
        }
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
