use std::path::PathBuf;

use crate::shortcuts::ShortcutId;
use crate::state::{AppState, ChatControl, ModelForgeTab, Overlay, StudioTab};
use crate::ui::JobProgress;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppAction {
    SelectStudio(StudioTab),
    NewChat,
    OpenViewerFolder,
    ToggleModels,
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
                format!("Open {}", tab.title()),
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
            AppAction::ToggleModels,
            "Toggle Model Manager",
            "Panels",
            "models download install",
        )
        .shortcut(ShortcutId::Models),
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
                "Stop local chat server",
                "Chat jobs",
                "sidecar stop",
            ));
        }
        _ => commands.push(Command::new(
            AppAction::StartChatServer,
            "Start local chat server",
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
        StudioTab::ModelForge if state.images.forge_tab == ModelForgeTab::ImageLora => {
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
                    "train forge job",
                ));
            }
        }
        StudioTab::ModelForge => {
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
        StudioTab::Dubbing => {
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
    let query = query.trim().to_ascii_lowercase();
    if query.is_empty() {
        return Some(0);
    }
    let candidate = candidate.to_ascii_lowercase();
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
        let job = self.images.prepare_training_job().ok_or_else(|| {
            self.images
                .notice
                .clone()
                .unwrap_or_else(|| "LoRA training validation failed".into())
        })?;
        let id = job.id;
        self.jobs.start_lora(job);
        Ok(id)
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
            AppAction::ToggleModels => self.toggle_overlay(Overlay::Models),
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
                if let Some(job) = &self.dubbing.state {
                    self.jobs.start_dubbing(
                        PathBuf::from(self.dubbing.checkpoint_path.trim()),
                        job.job_id,
                    );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_search_supports_substrings_fuzzy_terms_and_rejections() {
        assert!(search_score("model", "Open Model Forge").is_some());
        assert!(search_score("omf", "Open Model Forge").is_some());
        assert!(search_score("motion settings", "Settings motion accessibility").is_some());
        assert_eq!(search_score("xyz", "New chat"), None);
        assert!(
            search_score("chat", "Open Chat").unwrap()
                < search_score("chat", "Start local chat server").unwrap()
        );
    }
}
