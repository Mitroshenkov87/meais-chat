use std::path::PathBuf;

use crate::i18n::{message, t, Language};
use crate::shortcuts::ShortcutId;
use crate::state::{AppState, ChatControl, LoraStudioTab, Overlay, StudioTab};
use crate::ui::JobProgress;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppAction {
    SelectStudio(StudioTab),
    NewChat,
    OpenViewerFolder,
    ExportProject,
    ToggleModels,
    ToggleJobLog,
    ToggleSettings,
    ToggleReduceMotion,
    ToggleSidebar,
    ToggleSetupGuide,
    ShowShortcuts,
    StartChatServer,
    StopChatServer,
    CancelChat,
    StartCanvas,
    CancelCanvas,
    StartLora,
    CancelLora,
    StartVoice,
    CancelVoice,
    StartDubbing,
    CancelDubbing,
    StartDownload,
    CancelDownloads,
}

#[derive(Debug, Clone)]
pub struct Command {
    pub action: AppAction,
    pub title: String,
    pub group: &'static str,
    pub keywords: &'static str,
    pub shortcut: Option<ShortcutId>,
}

impl Command {
    fn new(
        action: AppAction,
        title: impl Into<String>,
        group: &'static str,
        keywords: &'static str,
    ) -> Self {
        Self {
            action,
            title: title.into(),
            group,
            keywords,
            shortcut: None,
        }
    }

    fn shortcut(mut self, shortcut: ShortcutId) -> Self {
        self.shortcut = Some(shortcut);
        self
    }
}

pub fn available_commands(state: &AppState) -> Vec<Command> {
    let mut commands = StudioTab::ALL
        .into_iter()
        .map(|tab| {
            Command::new(
                AppAction::SelectStudio(tab),
                format!("Open {}", tab.title(Language::English)),
                "Studios",
                "tab studio navigate",
            )
            .shortcut(crate::shortcuts::studio_shortcut(tab))
        })
        .collect::<Vec<_>>();
    commands.extend([
        Command::new(
            AppAction::NewChat,
            "New chat",
            "Actions",
            "create conversation",
        ),
        Command::new(
            AppAction::OpenViewerFolder,
            "Open viewer folder",
            "Actions",
            "browse images scan path",
        ),
        Command::new(
            AppAction::ExportProject,
            "Export project archive",
            "Actions",
            "export zip book images dubbing archive",
        ),
        Command::new(
            AppAction::ToggleModels,
            "Toggle Model Manager",
            "Panels",
            "models download install",
        )
        .shortcut(ShortcutId::Models),
        Command::new(
            AppAction::ToggleJobLog,
            "Open Job log",
            "Jobs",
            "history retry errors outputs",
        ),
        Command::new(
            AppAction::ToggleSettings,
            "Open Theme & Settings",
            "Settings",
            "preferences appearance hardware",
        )
        .shortcut(ShortcutId::Settings),
        Command::new(
            AppAction::ToggleReduceMotion,
            if state.reduce_motion() {
                "Turn reduced motion off"
            } else {
                "Turn reduced motion on"
            },
            "Settings",
            "accessibility animation motion",
        ),
        Command::new(
            AppAction::ToggleSidebar,
            "Toggle navigation sidebar",
            "Panels",
            "collapse navigation",
        )
        .shortcut(ShortcutId::ToggleSidebar),
        Command::new(
            AppAction::ToggleSetupGuide,
            "Toggle Setup guide",
            "Panels",
            "right models hardware",
        )
        .shortcut(ShortcutId::ToggleSetupGuide),
        Command::new(
            AppAction::ShowShortcuts,
            "Show keyboard shortcuts",
            "Actions",
            "help keys keycaps",
        )
        .shortcut(ShortcutId::Shortcuts),
    ]);
    match state.chat.sidecar_status {
        meais_chat_engine::SidecarStatus::Ready | meais_chat_engine::SidecarStatus::Starting => {
            commands.push(Command::new(
                AppAction::StopChatServer,
                "Unload chat model",
                "Chat jobs",
                "sidecar stop",
            ));
        }
        _ => commands.push(Command::new(
            AppAction::StartChatServer,
            "Load chat model",
            "Chat jobs",
            "sidecar start",
        )),
    }
    if state.chat.generating {
        commands.push(Command::new(
            AppAction::CancelChat,
            "Cancel chat generation",
            "Chat jobs",
            "stop response",
        ));
    }
    match state.active_tab {
        StudioTab::CanvasStudio => {
            if is_running(state.jobs.canvas.progress.as_ref()) {
                commands.push(Command::new(
                    AppAction::CancelCanvas,
                    "Cancel image generation",
                    "Current studio",
                    "stop job",
                ));
            } else {
                commands.push(Command::new(
                    AppAction::StartCanvas,
                    "Start image generation",
                    "Current studio",
                    "generate canvas job",
                ));
            }
        }
        StudioTab::LoraStudio if state.images.lora_studio_tab == LoraStudioTab::Image => {
            if is_running(state.jobs.lora.progress.as_ref()) {
                commands.push(Command::new(
                    AppAction::CancelLora,
                    "Cancel LoRA training",
                    "Current studio",
                    "stop job",
                ));
            } else {
                commands.push(Command::new(
                    AppAction::StartLora,
                    "Start LoRA training",
                    "Current studio",
                    "train LoRA Studio job",
                ));
            }
        }
        StudioTab::LoraStudio => {
            if is_running(state.jobs.voice.progress.as_ref()) {
                commands.push(Command::new(
                    AppAction::CancelVoice,
                    "Cancel voice training",
                    "Current studio",
                    "stop job",
                ));
            } else {
                commands.push(Command::new(
                    AppAction::StartVoice,
                    "Start voice training",
                    "Current studio",
                    "train voice job",
                ));
            }
        }
        StudioTab::DubStudio => {
            if is_running(state.jobs.dubbing.progress.as_ref()) {
                commands.push(Command::new(
                    AppAction::CancelDubbing,
                    "Cancel dubbing pipeline",
                    "Current studio",
                    "stop job",
                ));
            } else if state.dubbing.state.is_some() {
                commands.push(Command::new(
                    AppAction::StartDubbing,
                    "Start dubbing pipeline",
                    "Current studio",
                    "resume run job",
                ));
            }
        }
        _ => {}
    }
    if state
        .jobs
        .downloads
        .values()
        .any(|download| download.progress.is_running())
    {
        commands.push(Command::new(
            AppAction::CancelDownloads,
            "Cancel all model downloads",
            "Model jobs",
            "stop transfers",
        ));
    } else if !state.jobs.download_form.model_id.trim().is_empty() {
        commands.push(Command::new(
            AppAction::StartDownload,
            "Start configured model download",
            "Model jobs",
            "transfer weights",
        ));
    }
    let language = state.settings.language;
    for command in &mut commands {
        command.title = message(language, &command.title);
        command.group = t(language, command.group);
    }
    commands
}

fn is_running(progress: Option<&JobProgress>) -> bool {
    progress.is_some_and(JobProgress::is_running)
}

pub fn filter_commands<'a>(commands: &'a [Command], query: &str) -> Vec<&'a Command> {
    let mut matches = commands
        .iter()
        .filter_map(|command| {
            search_score(
                query,
                &format!("{} {} {}", command.group, command.title, command.keywords),
            )
            .map(|score| (score, command))
        })
        .collect::<Vec<_>>();
    matches.sort_by(|(left_score, left), (right_score, right)| {
        left_score
            .cmp(right_score)
            .then_with(|| left.title.cmp(&right.title))
    });
    matches.into_iter().map(|(_, command)| command).collect()
}

pub fn search_score(query: &str, candidate: &str) -> Option<usize> {
    let query = query.trim().to_lowercase();
    if query.is_empty() {
        return Some(0);
    }
    let candidate = candidate.to_lowercase();
    query.split_whitespace().try_fold(0_usize, |total, term| {
        if let Some(position) = candidate.find(term) {
            return Some(total + position);
        }
        let mut start = 0;
        let mut span = 0;
        let mut gaps = 0;
        for character in term.chars() {
            let relative = candidate.get(start..)?.find(character)?;
            if span > 0 {
                gaps += relative;
            }
            span += relative + 1;
            start += relative + character.len_utf8();
        }
        Some(total + 100 + gaps + span)
    })
}

impl AppState {
    pub fn open_command_palette(&mut self) {
        self.settings.command_query.clear();
        self.settings.command_selection = 0;
        self.overlay = Some(Overlay::CommandPalette);
    }

    pub fn show_shortcuts(&mut self) {
        self.overlay = Some(Overlay::Shortcuts);
    }

    pub fn move_command_selection(&mut self, delta: isize, count: usize) {
        if count == 0 {
            self.settings.command_selection = 0;
            return;
        }
        self.settings.command_selection =
            (self.settings.command_selection as isize + delta).rem_euclid(count as isize) as usize;
    }

    pub fn start_lora_training(&mut self) -> Result<uuid::Uuid, String> {
        if self
            .jobs
            .lora
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running)
        {
            return Err("LoRA training is already running".into());
        }
        let job = self
            .images
            .prepare_training_job_with_models(&self.paths)
            .ok_or_else(|| {
                self.images
                    .notice
                    .clone()
                    .unwrap_or_else(|| "LoRA training validation failed".into())
            })?;
        let id = job.id;
        self.jobs.start_lora(job);
        Ok(id)
    }

    pub fn start_project_export(&mut self, output: Option<PathBuf>) -> Result<String, String> {
        let output =
            output.unwrap_or_else(|| PathBuf::from(self.settings.project_export_output.trim()));
        if output.as_os_str().is_empty() {
            return Err("Choose a project archive output path".into());
        }
        self.settings.project_export_output = output.to_string_lossy().into_owned();
        let mut request =
            meais_core::export::ExportProjectRequest::with_default_directories(&self.paths, output);
        request.language = self.settings.language.as_str().into();
        for path in [
            self.books.audiobook_output.trim(),
            self.books.manuscript_output.trim(),
        ] {
            if !path.is_empty() {
                request.add_file(path, meais_core::export::ExportKind::Book);
            }
        }
        for path in &self.images.gallery {
            request.add_file(path, meais_core::export::ExportKind::Image);
        }
        if !self.dubbing.output_path.trim().is_empty() {
            request.add_file(
                self.dubbing.output_path.trim(),
                meais_core::export::ExportKind::Dubbing,
            );
        }
        if let Some(job) = &self.dubbing.state {
            request.add_file(
                &job.config.output_path,
                meais_core::export::ExportKind::Dubbing,
            );
            for stage in &job.stages {
                for path in [
                    stage.artifacts.mixed_audio.as_ref(),
                    stage.artifacts.dubbed_dialogue.as_ref(),
                    stage.artifacts.output.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    request.add_file(path, meais_core::export::ExportKind::Dubbing);
                }
            }
        }
        request.models_used = vec![
            self.images.job.base_model_id.clone(),
            self.images.training.base_model.model_id().into(),
            self.voices.config.base_model_id.clone(),
        ];
        if let Some(session) = &self.chat.session {
            request.models_used.push(session.metadata.model_id.clone());
        }
        if let Some(job) = &self.dubbing.state {
            request.models_used.extend([
                job.config.models.separation.clone(),
                job.config.models.asr.clone(),
                job.config.models.diarization.clone(),
                job.config.models.tts.clone(),
                job.config.models.translation.clone(),
            ]);
        }
        request.settings = serde_json::json!({
            "books": {
                "audiobook_format": self.books.audiobook_format.extension(),
                "manuscript_format": self.books.manuscript_format.extension(),
                "normalize_text": self.books.normalize_text,
                "russian_stress": self.books.apply_russian_stress,
            },
            "canvas": {
                "base_model_id": self.images.job.base_model_id,
                "width": self.images.job.width,
                "height": self.images.job.height,
                "output_format": self.images.job.output_format.extension(),
            },
            "dubbing": {
                "source_language": self.dubbing.source_language,
                "target_language": self.dubbing.target_language,
                "models": self.dubbing.state.as_ref().map(|job| &job.config.models),
            }
        });
        self.jobs.start_export(request)
    }

    pub fn retry_job(&mut self, id: &str) -> Result<String, String> {
        let entry = self
            .jobs
            .history_entry(id)
            .cloned()
            .ok_or_else(|| format!("Unknown job history entry: {id}"))?;
        match entry.kind.as_str() {
            "canvas" => {
                if is_running(self.jobs.canvas.progress.as_ref()) {
                    return Err("Image generation is already running".into());
                }
                let mut job: meais_images::canvas::CanvasJobSpec = parse_job_parameters(&entry)?;
                job.id = uuid::Uuid::new_v4();
                self.images.job = job;
                self.images.seed_input = self.images.job.seed_display();
                let job = self.images.prepare_canvas_job().ok_or_else(|| {
                    self.images
                        .notice
                        .clone()
                        .unwrap_or_else(|| "Image generation validation failed".into())
                })?;
                let id = job.id.to_string();
                self.images.last_canvas_plan = Some(job.clone());
                self.jobs.start_canvas(job);
                self.active_tab = StudioTab::CanvasStudio;
                Ok(id)
            }
            "lora" => {
                self.images.training = parse_job_parameters(&entry)?;
                self.images.model_age_input = self
                    .images
                    .training
                    .model_age
                    .map(|age| age.to_string())
                    .unwrap_or_default();
                self.images.sync_model_age_input();
                if !self.images.training.dataset_root.as_os_str().is_empty() {
                    self.images.scan_lora_studio_dataset_blocking();
                }
                let id = self.start_lora_training()?.to_string();
                self.active_tab = StudioTab::LoraStudio;
                Ok(id)
            }
            "voice" => {
                if is_running(self.jobs.voice.progress.as_ref()) {
                    return Err("Voice training is already running".into());
                }
                let parameters: crate::jobs::VoiceJobParameters = parse_job_parameters(&entry)?;
                self.voices.config = parameters.config;
                self.jobs
                    .start_voice(self.voices.config.clone(), parameters.output_root)?;
                let id = self
                    .jobs
                    .voice
                    .progress
                    .as_ref()
                    .map(|progress| progress.id.clone())
                    .ok_or_else(|| "Voice training was not accepted".to_owned())?;
                self.active_tab = StudioTab::LoraStudio;
                self.images.lora_studio_tab = LoraStudioTab::Voice;
                Ok(id)
            }
            "dubbing" => {
                if is_running(self.jobs.dubbing.progress.as_ref()) {
                    return Err("Dub Studio is already running".into());
                }
                let parameters: crate::jobs::DubbingJobParameters = parse_job_parameters(&entry)?;
                self.dubbing.checkpoint_path =
                    parameters.checkpoint_path.to_string_lossy().into_owned();
                self.dubbing.state = None;
                self.dubbing.load_checkpoint();
                if self.dubbing.state.is_none() {
                    return Err(self
                        .dubbing
                        .notice
                        .clone()
                        .unwrap_or_else(|| "Dub Studio checkpoint could not be loaded".into()));
                }
                let id = uuid::Uuid::new_v4();
                self.jobs
                    .start_dubbing(PathBuf::from(self.dubbing.checkpoint_path.trim()), id)?;
                self.active_tab = StudioTab::DubStudio;
                Ok(id.to_string())
            }
            "export" => {
                let request: meais_core::export::ExportProjectRequest =
                    parse_job_parameters(&entry)?;
                self.settings.project_export_output = request.output.to_string_lossy().into_owned();
                self.jobs.start_export(request)
            }
            "ffmpeg" => {
                let parameters: crate::jobs::FfmpegJobParameters = parse_job_parameters(&entry)?;
                let id = self.jobs.start_ffmpeg(parameters.tools)?.to_string();
                Ok(id)
            }
            "download" => {
                let parameters: crate::jobs::DownloadJobParameters = parse_job_parameters(&entry)?;
                self.jobs.download_form.model_id = parameters.model_id;
                self.jobs.download_form.url = parameters.url;
                self.jobs.download_form.destination =
                    parameters.destination.to_string_lossy().into_owned();
                self.jobs.download_form.sha256 = parameters.sha256;
                self.jobs.download_form.expected_size = parameters
                    .expected_size
                    .map(|size| size.to_string())
                    .unwrap_or_default();
                let id = self.jobs.start_download()?.to_string();
                Ok(id)
            }
            kind => Err(format!("Job kind `{kind}` does not support retry")),
        }
    }

    pub fn run_action(&mut self, action: AppAction) {
        self.overlay = None;
        match action {
            AppAction::SelectStudio(tab) => self.select_tab(tab),
            AppAction::NewChat => {
                self.active_tab = StudioTab::Chat;
                self.chat.create(&self.chat_store);
            }
            AppAction::OpenViewerFolder => {
                self.active_tab = StudioTab::Viewer;
                if self.viewer.folder_path.trim().is_empty() {
                    self.viewer.notice =
                        Some("Enter an image folder path, then run Open folder".into());
                } else {
                    self.viewer.scan();
                }
            }
            AppAction::ExportProject => self.overlay = Some(Overlay::Settings),
            AppAction::ToggleModels => self.toggle_overlay(Overlay::Models),
            AppAction::ToggleJobLog => self.toggle_overlay(Overlay::JobLog),
            AppAction::ToggleSettings => self.toggle_overlay(Overlay::Settings),
            AppAction::ToggleReduceMotion => {
                self.set_reduce_motion(!self.reduce_motion());
            }
            AppAction::ToggleSidebar => self.toggle_sidebar(),
            AppAction::ToggleSetupGuide => {
                let collapsed = self.right_panel.collapsed;
                self.set_right_panel_collapsed(!collapsed);
            }
            AppAction::ShowShortcuts => self.show_shortcuts(),
            AppAction::StartChatServer => {
                self.chat.pending_control = Some(ChatControl::StartSidecar)
            }
            AppAction::StopChatServer => self.chat.pending_control = Some(ChatControl::StopSidecar),
            AppAction::CancelChat => self.chat.cancel(),
            AppAction::StartCanvas => {
                if let Some(job) = self.images.prepare_canvas_job() {
                    self.images.last_canvas_plan = Some(job.clone());
                    self.jobs.start_canvas(job);
                }
            }
            AppAction::CancelCanvas => self.jobs.cancel_canvas(),
            AppAction::StartLora => {
                let _ = self.start_lora_training();
            }
            AppAction::CancelLora => self.jobs.cancel_lora(),
            AppAction::StartVoice => {
                let output = self.paths.state().join("voice-training");
                if let Err(error) = self.jobs.start_voice(self.voices.config.clone(), output) {
                    self.voices.error = Some(error);
                }
            }
            AppAction::CancelVoice => self.jobs.cancel_voice(),
            AppAction::StartDubbing => {
                if let Err(error) = self.dubbing.start_pipeline(&mut self.jobs) {
                    self.dubbing.notice = Some(error);
                }
            }
            AppAction::CancelDubbing => self.jobs.cancel_dubbing(),
            AppAction::StartDownload => match self.jobs.start_download() {
                Ok(_) => self.models.notice = Some("Model download queued".into()),
                Err(error) => self.models.notice = Some(error),
            },
            AppAction::CancelDownloads => {
                let ids = self
                    .jobs
                    .downloads
                    .values()
                    .filter(|download| download.progress.is_running())
                    .map(|download| download.job.id)
                    .collect::<Vec<_>>();
                for id in ids {
                    self.jobs.cancel_download(id);
                }
            }
        }
    }
}

fn parse_job_parameters<T: serde::de::DeserializeOwned>(
    entry: &meais_core::job_history::JobHistoryEntry,
) -> Result<T, String> {
    serde_json::from_value(entry.parameters.clone()).map_err(|error| {
        format!(
            "Saved parameters for job `{}` are invalid: {error}",
            entry.id
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_keeps_unrelated_commands_out_of_results() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let state = AppState::new(meais_core::MeaisPaths::from_home(directory.path()));
        let commands = available_commands(&state);
        let filtered = filter_commands(&commands, "model manager");
        assert!(!filtered.is_empty());
        assert!(filtered
            .iter()
            .all(|command| command.action == AppAction::ToggleModels));
    }

    #[test]
    fn lora_studio_retry_uses_the_existing_age_validation() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        let config = meais_images::forge::LoraTrainingConfig {
            mode: meais_images::forge::LoraTrainingMode::Continue,
            output_directory: directory.path().join("output"),
            adult_context: meais_images::policy::AdultContext::Sexual,
            nsfw_enabled: true,
            model_age: None,
            ..Default::default()
        };
        let mut entry = meais_core::job_history::JobHistoryEntry::new(
            "restricted-job",
            "lora",
            "LoRA training",
            meais_core::job_history::JobHistoryStatus::Failed,
            chrono::Utc::now(),
            serde_json::to_value(config).expect("serialize config"),
        );
        entry.error = Some("training stopped".into());
        state.jobs.history.push(entry);

        let error = state.retry_job("restricted-job").expect_err("age gate");
        assert!(error.contains("NSFW LoRA requires Model age 18 or more"));
        assert!(state.jobs.lora.pending.is_none());
    }

    #[test]
    fn download_retry_reuses_parameters_with_a_new_job_id() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        let parameters = crate::jobs::DownloadJobParameters {
            model_id: "model".into(),
            url: "https://huggingface.co/example/model.bin".into(),
            destination: PathBuf::from(r"C:\MEAIS\models\model.bin"),
            sha256: "ab".repeat(32),
            expected_size: Some(42),
        };
        state
            .jobs
            .history
            .push(meais_core::job_history::JobHistoryEntry::new(
                "old-download",
                "download",
                "Downloading model",
                meais_core::job_history::JobHistoryStatus::Failed,
                chrono::Utc::now(),
                serde_json::to_value(parameters).expect("serialize parameters"),
            ));

        let new_id = state.retry_job("old-download").expect("retry download");
        assert_ne!(new_id, "old-download");
        assert_eq!(state.jobs.download_form.expected_size, "42");
        assert_eq!(state.jobs.pending_downloads.len(), 1);
        assert_eq!(
            state.jobs.pending_downloads[0].destination,
            PathBuf::from(r"C:\MEAIS\models\model.bin")
        );
    }

    #[test]
    fn export_retry_reuses_all_saved_paths_with_a_new_job_id() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        let mut request =
            meais_core::export::ExportProjectRequest::new(directory.path().join("archive.zip"));
        request.images_dir = Some(directory.path().join("images"));
        request.add_file(
            directory.path().join("book.epub"),
            meais_core::export::ExportKind::Book,
        );
        request.models_used = vec!["canvas-model".into()];
        state
            .jobs
            .history
            .push(meais_core::job_history::JobHistoryEntry::new(
                "old-export",
                "export",
                "Project archive export",
                meais_core::job_history::JobHistoryStatus::Failed,
                chrono::Utc::now(),
                serde_json::to_value(&request).expect("serialize request"),
            ));

        let new_id = state.retry_job("old-export").expect("retry export");
        assert_ne!(new_id, "old-export");
        assert_eq!(state.jobs.export.pending, Some(request));
        assert!(state
            .jobs
            .export
            .progress
            .as_ref()
            .is_some_and(JobProgress::is_running));
    }

    #[test]
    fn command_search_supports_substrings_fuzzy_terms_and_rejections() {
        assert!(search_score("lora studio", "Open LoRA Studio").is_some());
        assert!(search_score("lors", "Open LoRA Studio").is_some());
        assert!(search_score("motion settings", "Settings motion accessibility").is_some());
        assert_eq!(search_score("xyz", "New chat"), None);
        assert!(search_score("настройки", "Настройки · внешний вид").is_some());
        assert!(
            search_score("chat", "Open Chat").unwrap()
                < search_score("chat", "Model for chat").unwrap()
        );
    }
}
