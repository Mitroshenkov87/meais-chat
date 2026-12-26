use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use eframe::egui;
use egui::{Align, Key, Layout, RichText, Vec2};
use meais_chat_engine::{LlamaSidecar, LocalChatClient, SidecarStatus, DEFAULT_MODEL_ID};
use meais_core::MeaisPaths;
use tokio::runtime::Runtime;

use crate::control::{ControlServer, PendingControl};
use crate::i18n::{message, t};
use crate::icons::{icon_button, icon_button_with_shortcut, paint_icon, OrbIcon};
use crate::job_runtime::JobRuntime;
use crate::session::SessionManager;
use crate::setup_wizard::WizardNotice;
use crate::shortcuts::{shortcut_tooltip, ShortcutId, SHORTCUTS};
use crate::state::{
    AppState, BackgroundTask, ChatControl, ChatSendRequest, Overlay, StudioTab, TaskPoll,
};
use crate::theme::{
    apply_theme, nested_panel_frame, paint_focus_ring, pill, show_card, CANVAS, ELEVATED, PANEL,
    RIGHT_PANEL_MAX_WIDTH, RIGHT_PANEL_MIN_WIDTH, RIGHT_PANEL_WIDTH, SIDEBAR_COLLAPSED_WIDTH,
    SIDEBAR_ROW_HEIGHT, SIDEBAR_WIDTH, SPACE_2, SPACE_3, SPACE_4, SPACE_6, TEXT_PRIMARY,
    TEXT_SECONDARY,
};
use crate::ui::motion::{Fade, Motion, OverlayFade, TAB_CHANGE};
use crate::views;

pub struct MeaisApp {
    pub state: AppState,
    runtime: Runtime,
    sidecar: Option<LlamaSidecar>,
    sidecar_op: Option<SidecarOperation>,
    active_chat: Option<ActiveChat>,
    job_runtime: JobRuntime,
    pub(crate) session: SessionManager,
    last_status_refresh: Instant,
    last_active_tab: StudioTab,
    tab_fade: Fade,
    overlay_fade: OverlayFade<Overlay>,
    last_overlay: Option<Overlay>,
    control_receiver: Receiver<PendingControl>,
    _control_server: ControlServer,
}

enum SidecarOperation {
    Starting {
        task: Box<BackgroundTask<Result<LlamaSidecar, String>>>,
        stop_after_start: bool,
    },
    Stopping {
        task: BackgroundTask<Result<(), String>>,
    },
}

struct ActiveChat {
    request: ChatSendRequest,
    receiver: Receiver<ChatEvent>,
}

enum ChatEvent {
    Delta(String),
    TokensPerSecond(f64),
    Finished(Result<String, String>),
}

fn sync_nsfw_mode(state: &mut AppState) {
    let enabled = state.settings.nsfw_enabled;
    state.images.set_nsfw_enabled(enabled);
}

impl MeaisApp {
    pub fn new(
        creation: &eframe::CreationContext<'_>,
        paths: MeaisPaths,
    ) -> Result<Self, std::io::Error> {
        apply_theme(&creation.egui_ctx);
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("meais-app")
            .build()?;
        let (control_server, control_receiver) =
            ControlServer::start(paths.clone(), creation.egui_ctx.clone())?;
        let mut state = AppState::new(paths);
        let session = SessionManager::initialize(&state.paths.clone(), &mut state)?;
        sync_nsfw_mode(&mut state);
        let now = Instant::now();
        let last_active_tab = state.active_tab;
        Ok(Self {
            state,
            runtime,
            sidecar: None,
            sidecar_op: None,
            active_chat: None,
            job_runtime: JobRuntime::default(),
            session,
            last_status_refresh: now,
            last_active_tab,
            tab_fade: Fade::finished(now, TAB_CHANGE),
            overlay_fade: OverlayFade::new(now),
            last_overlay: None,
            control_receiver,
            _control_server: control_server,
        })
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        for shortcut in SHORTCUTS {
            if matches!(shortcut.id, ShortcutId::SendChat | ShortcutId::CloseOverlay) {
                continue;
            }
            let Some(key) = shortcut.key else {
                continue;
            };
            if !ctx.input_mut(|input| input.consume_key(shortcut.modifiers, key)) {
                continue;
            }
            match shortcut.id {
                ShortcutId::StudioChat
                | ShortcutId::StudioBooks
                | ShortcutId::StudioCanvas
                | ShortcutId::StudioLoraStudio
                | ShortcutId::StudioDubStudio
                | ShortcutId::StudioViewer => {
                    let index = SHORTCUTS
                        .iter()
                        .take_while(|entry| entry.id != shortcut.id)
                        .count();
                    self.state.select_tab(StudioTab::ALL[index]);
                }
                ShortcutId::Models => self.state.toggle_overlay(Overlay::Models),
                ShortcutId::Settings => self.state.toggle_overlay(Overlay::Settings),
                ShortcutId::CommandPalette => self.state.open_command_palette(),
                ShortcutId::Shortcuts => self.state.show_shortcuts(),
                ShortcutId::ToggleSidebar => self.state.toggle_sidebar(),
                ShortcutId::ToggleSetupGuide => {
                    let collapsed = self.state.right_panel.collapsed;
                    self.state.set_right_panel_collapsed(!collapsed);
                }
                ShortcutId::SendChat | ShortcutId::CloseOverlay => {}
            }
        }
        if !ctx.egui_wants_keyboard_input()
            && ctx.input(|input| {
                input
                    .events
                    .iter()
                    .any(|event| matches!(event, egui::Event::Text(text) if text == "?"))
            })
        {
            self.state.show_shortcuts();
        }
        if ctx.input(|input| input.key_pressed(Key::Escape))
            && self.state.overlay.is_some()
            && self.state.overlay != Some(Overlay::SetupWizard)
        {
            self.state.close_overlay();
        }
    }

    fn navigation(&mut self, ui: &mut egui::Ui) {
        let language = self.state.settings.language;
        let ctx = ui.ctx().clone();
        let collapsed = self.state.sidebar_collapsed;
        let motion = Motion::new(self.state.reduce_motion());
        let openness = motion.openness(
            &ctx,
            egui::Id::unique(egui::IdSalt::new("sidebar-collapse")),
            !collapsed,
        );
        let width = motion.width(SIDEBAR_COLLAPSED_WIDTH, SIDEBAR_WIDTH, openness);
        egui::Panel::left("graphite-navigation")
            .resizable(false)
            .exact_size(width)
            .frame(egui::Frame::new().fill(CANVAS).inner_margin(SPACE_3))
            .show(ui, |ui| {
                if collapsed {
                    ui.vertical_centered(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::splat(40.0), egui::Sense::hover());
                        paint_icon(ui.painter(), rect, OrbIcon::AppLogo, true);
                        ui.add_space(SPACE_2);
                        if icon_button_with_shortcut(
                            ui,
                            OrbIcon::Expand,
                            t(language, "Expand sidebar"),
                            false,
                            ShortcutId::ToggleSidebar,
                        )
                        .clicked()
                        {
                            self.state.toggle_sidebar();
                        }
                    });
                } else {
                    ui.horizontal(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::splat(40.0), egui::Sense::hover());
                        paint_icon(ui.painter(), rect, OrbIcon::AppLogo, true);
                        ui.label(
                            RichText::new("MEAIS Chat")
                                .size(19.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_button_with_shortcut(
                                ui,
                                OrbIcon::Collapse,
                                t(language, "Collapse sidebar"),
                                false,
                                ShortcutId::ToggleSidebar,
                            )
                            .clicked()
                            {
                                self.state.toggle_sidebar();
                            }
                        });
                    });
                }
                ui.add_space(SPACE_6);
                for tab in StudioTab::ALL {
                    let active = self.state.active_tab == tab && self.state.overlay.is_none();
                    if navigation_item(
                        ui,
                        tab_icon(tab),
                        tab.title(language),
                        tab.title(language),
                        Some(crate::shortcuts::studio_shortcut(tab)),
                        active,
                        collapsed,
                    ) {
                        self.state.select_tab(tab);
                    }
                    ui.add_space(SPACE_2);
                }
                let footer_height = if collapsed { 176.0 } else { 224.0 };
                let footer_space =
                    ctx.content_rect().bottom() - SPACE_3 - ui.cursor().top() - footer_height;
                ui.add_space(footer_space.max(0.0));
                if navigation_item(
                    ui,
                    OrbIcon::Info,
                    t(language, "Job log"),
                    t(language, "Job log"),
                    None,
                    self.state.overlay == Some(Overlay::JobLog),
                    collapsed,
                ) {
                    self.state.toggle_overlay(Overlay::JobLog);
                }
                ui.add_space(SPACE_2);
                if navigation_item(
                    ui,
                    OrbIcon::Models,
                    t(language, "Model Manager"),
                    t(language, "Model Manager"),
                    Some(ShortcutId::Models),
                    self.state.overlay == Some(Overlay::Models),
                    collapsed,
                ) {
                    self.state.toggle_overlay(Overlay::Models);
                }
                ui.add_space(SPACE_2);
                if navigation_item(
                    ui,
                    OrbIcon::Settings,
                    t(language, "Settings"),
                    t(language, "Theme & Settings"),
                    Some(ShortcutId::Settings),
                    self.state.overlay == Some(Overlay::Settings),
                    collapsed,
                ) {
                    self.state.toggle_overlay(Overlay::Settings);
                }
                ui.add_space(SPACE_2);
                let full_gpu_name = self.state.hardware.summary(language);
                let gpu_tooltip =
                    format!("{}\n{}", self.state.gpu_lock.label(language), full_gpu_name);
                if collapsed {
                    ui.vertical_centered(|ui| {
                        icon_button(
                            ui,
                            OrbIcon::GpuLock,
                            &gpu_tooltip,
                            self.state.gpu_lock.state.is_some(),
                        );
                    });
                } else {
                    show_card(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (rect, response) =
                                ui.allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover());
                            paint_icon(
                                ui.painter(),
                                rect,
                                OrbIcon::GpuLock,
                                self.state.gpu_lock.state.is_some(),
                            );
                            response.on_hover_text(&gpu_tooltip);
                            ui.vertical(|ui| {
                                ui.label(
                                    RichText::new(self.state.gpu_lock.label(language)).size(11.0),
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&full_gpu_name).small().color(TEXT_SECONDARY),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(full_gpu_name);
                            });
                        });
                    });
                }
            });
    }

    fn right_panel(&mut self, ui: &mut egui::Ui) {
        sync_nsfw_mode(&mut self.state);
        if self.state.right_panel.collapsed {
            return;
        }
        let ctx = ui.ctx().clone();
        let max_width = RIGHT_PANEL_MAX_WIDTH
            .min((ctx.content_rect().width() - 360.0).max(RIGHT_PANEL_MIN_WIDTH));
        let nsfw_enabled = self.state.settings.nsfw_enabled;
        egui::Panel::right("graphite-setup-guide")
            .resizable(true)
            .default_size(RIGHT_PANEL_WIDTH)
            .min_size(RIGHT_PANEL_MIN_WIDTH)
            .max_size(max_width)
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(egui::Margin::same(SPACE_3 as i8)),
            )
            .show(ui, |ui| {
                views::right_panel::show(
                    ui,
                    self.state.settings.language,
                    &mut self.state.right_panel,
                    &self.state.hardware,
                    &self.state.chat,
                    self.state.active_tab,
                    self.state.images.lora_studio_tab,
                    &self.state.images,
                    &self.state.voices,
                    &self.state.models.installed,
                    &mut self.state.settings.nsfw_enabled,
                    &mut self.state.jobs,
                    self.state.settings.reduce_motion,
                    &self.runtime,
                );
            });
        if self.state.settings.nsfw_enabled != nsfw_enabled {
            self.state
                .images
                .set_nsfw_enabled(self.state.settings.nsfw_enabled);
        }
        if self.state.right_panel.hf_needs_repaint() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn context_bar(&mut self, ui: &mut egui::Ui) {
        let language = self.state.settings.language;
        egui::Panel::top("graphite-context")
            .exact_size(62.0)
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(egui::Margin::symmetric(SPACE_4 as i8, SPACE_2 as i8)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.set_min_height(44.0);
                    let row_width = ui.available_width();
                    let title_width = (row_width * 0.3).clamp(120.0, 300.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(title_width, 44.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.add(
                                egui::Label::new(
                                    RichText::new(self.state.active_tab.title(language))
                                        .size(18.0)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                )
                                .truncate(),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(self.state.active_tab.subtitle(language))
                                        .size(11.0)
                                        .color(TEXT_SECONDARY),
                                )
                                .truncate(),
                            );
                        },
                    );
                    if row_width >= 480.0 {
                        ui.separator();
                    }
                    let command = if row_width >= 1000.0 {
                        crate::icons::icon_text_button(
                            ui,
                            OrbIcon::Search,
                            t(language, "Quick command"),
                        )
                    } else {
                        icon_button(ui, OrbIcon::Search, t(language, "Quick command"), false)
                    };
                    if shortcut_tooltip(
                        command,
                        t(language, "Search studios, settings, and actions"),
                        ShortcutId::CommandPalette,
                    )
                    .clicked()
                    {
                        self.state.open_command_palette();
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if row_width >= 980.0 {
                            if crate::icons::icon_text_button(
                                ui,
                                OrbIcon::Info,
                                t(language, "About"),
                            )
                            .clicked()
                            {
                                self.state.toggle_overlay(Overlay::About);
                            }
                        } else if icon_button(ui, OrbIcon::Info, t(language, "About"), false)
                            .clicked()
                        {
                            self.state.toggle_overlay(Overlay::About);
                        }
                        let open = !self.state.right_panel.collapsed;
                        if icon_button_with_shortcut(
                            ui,
                            OrbIcon::PanelRight,
                            if open {
                                t(language, "Collapse setup guide")
                            } else {
                                t(language, "Open setup guide")
                            },
                            open,
                            ShortcutId::ToggleSetupGuide,
                        )
                        .clicked()
                        {
                            self.state.set_right_panel_collapsed(open);
                        }
                        let expert = self.state.right_panel.manual_settings;
                        let expert_button = egui::Button::new(
                            RichText::new(t(language, "Expert Mode"))
                                .color(if expert { CANVAS } else { TEXT_PRIMARY })
                                .strong(),
                        )
                        .fill(if expert {
                            crate::theme::HONEY
                        } else {
                            ELEVATED
                        })
                        .stroke(egui::Stroke::new(
                            1.0_f32,
                            if expert {
                                crate::theme::HONEY_HOVER
                            } else {
                                crate::theme::BORDER
                            },
                        ))
                        .min_size(Vec2::new(40.0, 32.0));
                        if ui
                            .add(expert_button)
                            .on_hover_text(t(
                                language,
                                "Show advanced technical settings and paths",
                            ))
                            .clicked()
                        {
                            self.state.set_expert_mode(!expert);
                        }
                        if expert {
                            pill(
                                ui,
                                message(
                                    language,
                                    &format!("{} handoffs", self.state.cross_tab.dispatched.len()),
                                ),
                            );
                        }
                        let status_key = match self.state.chat.sidecar_status {
                            SidecarStatus::Ready => "Model ready",
                            SidecarStatus::Starting => "Loading model...",
                            SidecarStatus::Stopped | SidecarStatus::Failed => "Model not loaded",
                        };
                        let status_label = t(language, status_key);
                        pill(ui, status_label).on_hover_text(format!(
                            "{} · {}",
                            DEFAULT_MODEL_ID,
                            self.state
                                .chat
                                .sidecar_error
                                .as_deref()
                                .unwrap_or(status_label)
                        ));
                    });
                });
            });
    }

    fn central(&mut self, ui: &mut egui::Ui) {
        let now = Instant::now();
        if self.last_active_tab != self.state.active_tab {
            self.last_active_tab = self.state.active_tab;
            self.tab_fade.restart(now);
        }
        let reduced = self.state.reduce_motion();
        let opacity = self.tab_fade.alpha_at(now, reduced);
        if self.tab_fade.is_animating(now, reduced) {
            ui.ctx().request_repaint();
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(CANVAS).inner_margin(SPACE_4))
            .show(ui, |ui| {
                ui.set_opacity(opacity);
                match self.state.active_tab {
                    StudioTab::Chat => {
                        let commands = views::chat::show(
                            ui,
                            self.state.settings.language,
                            &mut self.state.chat,
                            &self.state.chat_store,
                            reduced,
                            self.state.right_panel.manual_settings,
                        );
                        for command in commands {
                            self.state.dispatch(command);
                        }
                    }
                    StudioTab::Books => views::books::show(
                        ui,
                        self.state.settings.language,
                        &mut self.state.books,
                        &mut self.state.jobs,
                        reduced,
                        &mut self.state.quality_preset,
                        self.state.right_panel.manual_settings,
                    ),
                    StudioTab::CanvasStudio => {
                        if let Some(command) = views::images::show_canvas(
                            ui,
                            self.state.settings.language,
                            &mut self.state.images,
                            &mut self.state.jobs,
                            &mut self.state.cross_tab,
                            &mut self.state.thumbnails,
                            self.state.right_panel.manual_settings,
                            reduced,
                            self.state.settings.nsfw_enabled,
                        ) {
                            self.state.dispatch(command);
                        }
                    }
                    StudioTab::LoraStudio => {
                        let output = views::images::show_lora_studio(
                            ui,
                            self.state.settings.language,
                            &mut self.state.images,
                            &mut self.state.voices,
                            &mut self.state.jobs,
                            &self.state.paths,
                            &mut self.state.thumbnails,
                            self.state.right_panel.manual_settings,
                            reduced,
                            &self.runtime,
                            self.state.settings.nsfw_enabled,
                        );
                        if let Some(command) = output.command {
                            self.state.dispatch(command);
                        }
                        if let Some(profile) = output.registered_voice {
                            self.state.books.selected_voice = Some(profile.id);
                            self.state.books.voices.push(profile);
                        }
                    }
                    StudioTab::DubStudio => views::dubbing::show(
                        ui,
                        self.state.settings.language,
                        &mut self.state.dubbing,
                        &mut self.state.jobs,
                        reduced,
                        &mut self.state.quality_preset,
                        self.state.right_panel.manual_settings,
                    ),
                    StudioTab::Viewer => views::viewer::show(
                        ui,
                        self.state.settings.language,
                        &mut self.state.viewer,
                        &mut self.state.cross_tab,
                        &mut self.state.thumbnails,
                        &mut self.state.jobs,
                        reduced,
                        &mut self.state.quality_preset,
                        self.state.right_panel.manual_settings,
                    ),
                }
            });
        views::lora_merge::poll(&mut self.state.images);
        if self.state.images.merge.task.is_some() {
            ui.ctx().request_repaint();
        }
    }

    fn overlays(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let reduced = self.state.reduce_motion();
        let Some((overlay, opacity)) = self.overlay_fade.update(self.state.overlay, now, reduced)
        else {
            return;
        };
        if opacity < 1.0 {
            ctx.request_repaint();
        }
        match overlay {
            Overlay::CommandPalette => {
                views::command_palette::show(ctx, &mut self.state, opacity);
                return;
            }
            Overlay::Shortcuts => {
                crate::shortcuts::show_overlay(ctx, &mut self.state, opacity);
                return;
            }
            Overlay::SetupWizard => {
                let actions = views::setup_wizard::show(ctx, &mut self.state, opacity);
                self.apply_wizard_actions(actions);
                return;
            }
            Overlay::Models | Overlay::JobLog | Overlay::Settings | Overlay::About => {}
        }
        let language = self.state.settings.language;
        if overlay == Overlay::Models
            && (self.last_overlay != Some(Overlay::Models)
                || self.state.models.trained_lora_last_nsfw
                    != Some(self.state.settings.nsfw_enabled))
        {
            self.state
                .models
                .trained_loras
                .refresh(&self.state.paths, self.state.settings.nsfw_enabled);
            self.state.models.trained_lora_last_nsfw = Some(self.state.settings.nsfw_enabled);
        }
        self.last_overlay = Some(overlay);
        let mut open = true;
        let title = match overlay {
            Overlay::Models => t(language, "Model Manager"),
            Overlay::JobLog => t(language, "Job log"),
            Overlay::Settings => t(language, "Settings"),
            Overlay::About => t(language, "About"),
            Overlay::CommandPalette | Overlay::Shortcuts | Overlay::SetupWizard => unreachable!(),
        };
        let screen = ctx.content_rect();
        let max_size = (screen.size() - Vec2::splat(64.0)).max(Vec2::new(320.0, 240.0));
        let (default_size, min_size) = match overlay {
            Overlay::About => (
                Vec2::new(500.0, 300.0).min(max_size),
                Vec2::new(440.0, 260.0).min(max_size),
            ),
            _ => (
                (screen.size() * 0.8).min(max_size),
                Vec2::new(700.0, 480.0).min(max_size),
            ),
        };
        let reduced_motion = self.state.settings.reduce_motion;
        let manual_settings = self.state.right_panel.manual_settings;
        let mut frame = nested_panel_frame();
        frame.fill = frame.fill.gamma_multiply(opacity);
        egui::Window::new(RichText::new(title).color(TEXT_PRIMARY.gamma_multiply(opacity)))
            .open(&mut open)
            .frame(frame)
            .collapsible(false)
            .resizable(true)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .constrain(true)
            .default_size(default_size)
            .min_size(min_size)
            .max_size(max_size)
            .scroll([false, true])
            .show(ctx, |ui| {
                ui.set_opacity(opacity);
                match overlay {
                    Overlay::Models => views::models::show_with_p2p(
                        ui,
                        &mut self.state,
                        reduced_motion,
                        manual_settings,
                        &self.runtime,
                    ),
                    Overlay::JobLog => views::job_log::show(ui, &mut self.state),
                    Overlay::Settings => {
                        if let Some(action) = views::settings::show(ui, &mut self.state) {
                            self.apply_settings_action(action);
                        }
                    }
                    Overlay::About => views::about::show(ui, language),
                    Overlay::CommandPalette | Overlay::Shortcuts | Overlay::SetupWizard => {
                        unreachable!()
                    }
                }
            });
        if !open {
            self.state.close_overlay();
        }
    }

    fn apply_wizard_actions(&mut self, actions: Vec<views::setup_wizard::WizardUiAction>) {
        use views::setup_wizard::WizardUiAction;

        for action in actions {
            let result = match action {
                WizardUiAction::Back => {
                    self.state.wizard_back();
                    Ok(None)
                }
                WizardUiAction::Next => {
                    self.state.wizard_next();
                    Ok(None)
                }
                WizardUiAction::Skip => self
                    .state
                    .skip_setup_wizard()
                    .map(|()| Some("Setup skipped"))
                    .map_err(|error| error.to_string()),
                WizardUiAction::Finish => self
                    .state
                    .finish_setup_wizard()
                    .map(|()| Some("Setup completed"))
                    .map_err(|error| error.to_string()),
                WizardUiAction::RefreshHardware => {
                    self.state.refresh_runtime_status();
                    self.state
                        .wizard
                        .reopen(&self.state.paths, &self.state.hardware);
                    Ok(None)
                }
                WizardUiAction::CheckPython => {
                    self.state.wizard.python.start_probe();
                    Ok(None)
                }
                WizardUiAction::InstallPython => {
                    self.state.wizard.python.start_install().map(|()| None)
                }
                WizardUiAction::DownloadModel(model_id) => self
                    .state
                    .confirm_wizard_model_download(&model_id)
                    .map(|_| Some("Model download queued")),
                WizardUiAction::DownloadFfmpeg => self
                    .state
                    .confirm_wizard_ffmpeg_download()
                    .map(|_| Some("ffmpeg installation queued")),
                WizardUiAction::CancelDownload(id) => {
                    self.state.jobs.cancel_download(id);
                    Ok(None)
                }
                WizardUiAction::CancelFfmpeg => {
                    self.state.jobs.cancel_ffmpeg();
                    Ok(None)
                }
                WizardUiAction::Example(example) => {
                    self.state.open_wizard_example(example).map(|()| None)
                }
                WizardUiAction::RetryRuntime(component, worker) => {
                    self.state.wizard.retry_runtime_component(
                        component,
                        worker,
                        &self.state.paths,
                        &mut self.state.jobs,
                        &self.runtime,
                        self.state.hardware.profile.as_ref(),
                    );
                    Ok(None)
                }
            };
            match result {
                Ok(Some(message)) => self.state.success_toast(message),
                Ok(None) => {}
                Err(error) => self.state.error_toast(error),
            }
        }
    }

    fn apply_settings_action(&mut self, action: views::settings::SettingsAction) {
        use views::settings::SettingsAction;

        let result = match action {
            SettingsAction::SaveSession => self
                .session
                .save_now(&mut self.state)
                .map(|_| ())
                .map_err(|error| error.to_string()),
            SettingsAction::RestoreSession if self.state.jobs.has_running_jobs() => {
                Err("Wait for running jobs to finish before restoring a session".into())
            }
            SettingsAction::RestoreSession => self.session.restore_now(&mut self.state).map(|_| ()),
            SettingsAction::DiscardRestore => self.session.discard(&mut self.state).map(|_| ()),
            SettingsAction::ExportProject => self.state.start_project_export(None).map(|_| ()),
        };
        match result {
            Ok(()) => match action {
                SettingsAction::SaveSession => self.state.success_toast("Session saved"),
                SettingsAction::ExportProject => self.state.success_toast("Project export queued"),
                SettingsAction::RestoreSession | SettingsAction::DiscardRestore => {}
            },
            Err(error) => self.state.error_toast(error),
        }
    }

    fn process_control(&mut self, ctx: &egui::Context) {
        while let Ok(pending) = self.control_receiver.try_recv() {
            self.state.mark_session_dirty();
            crate::control::handle_pending(self, pending, ctx);
        }
    }

    fn begin_sidecar_stop(&mut self, mut sidecar: LlamaSidecar) {
        let task = BackgroundTask::from_runtime(&self.runtime, async move {
            sidecar.stop().await.map_err(|error| error.to_string())
        });
        self.sidecar_op = Some(SidecarOperation::Stopping { task });
    }

    fn poll_sidecar_operation(&mut self) {
        let mut finished_start: Option<(Result<LlamaSidecar, String>, bool)> = None;
        let mut finished_stop: Option<Result<(), String>> = None;
        match &self.sidecar_op {
            Some(SidecarOperation::Starting {
                task,
                stop_after_start,
            }) => match task.poll() {
                TaskPoll::Ready(result) => finished_start = Some((result, *stop_after_start)),
                TaskPoll::Disconnected => {
                    finished_start = Some((Err("Model loading task disconnected".into()), false))
                }
                TaskPoll::Pending => {}
            },
            Some(SidecarOperation::Stopping { task }) => match task.poll() {
                TaskPoll::Ready(result) => finished_stop = Some(result),
                TaskPoll::Disconnected => {
                    finished_stop = Some(Err("Model unload task disconnected".into()))
                }
                TaskPoll::Pending => {}
            },
            None => {}
        }

        if let Some((result, stop_after_start)) = finished_start {
            self.sidecar_op = None;
            match result {
                Ok(sidecar) if stop_after_start => {
                    self.state.chat.sidecar_stopped();
                    self.state.chat.sidecar_status = SidecarStatus::Stopped;
                    self.begin_sidecar_stop(sidecar);
                }
                Ok(sidecar) => {
                    self.state.chat.sidecar_status = SidecarStatus::Ready;
                    self.state.chat.sidecar_started(
                        sidecar.thinking_capable(),
                        sidecar.server_plan().cloned(),
                    );
                    self.sidecar = Some(sidecar);
                    self.state.success_toast("Model ready");
                }
                Err(error) => {
                    self.state.chat.sidecar_stopped();
                    self.state.chat.sidecar_status = SidecarStatus::Failed;
                    self.state.chat.sidecar_error = Some(error.clone());
                    if self.state.chat.pending_send.take().is_some() {
                        self.state.chat.generating = false;
                        self.state.chat.cancellation = None;
                    }
                    self.state.chat.notice = Some(format!("Model load failed: {error}"));
                    self.state
                        .error_toast(format!("Model load failed: {error}"));
                }
            }
        } else if let Some(result) = finished_stop {
            self.sidecar_op = None;
            self.sidecar = None;
            self.state.chat.sidecar_stopped();
            self.state.chat.sidecar_status = SidecarStatus::Stopped;
            match result {
                Ok(()) => self.state.toast("Model unloaded"),
                Err(error) => {
                    self.state.chat.sidecar_error = Some(error.clone());
                    self.state
                        .error_toast(format!("Model unload failed: {error}"));
                }
            }
        }
    }

    fn start_model_loading(&mut self) {
        if self.sidecar_op.is_none() && self.state.chat.sidecar_status != SidecarStatus::Ready {
            self.state.chat.sidecar_status = SidecarStatus::Starting;
            self.state.chat.sidecar_error = None;
            let paths = self.state.paths.clone();
            let config = self.state.chat.sidecar_config.clone();
            let mut sidecar = self
                .sidecar
                .take()
                .unwrap_or_else(|| LlamaSidecar::new(paths, config));
            let task = BackgroundTask::from_runtime(&self.runtime, async move {
                sidecar
                    .start(DEFAULT_MODEL_ID)
                    .await
                    .map(|()| sidecar)
                    .map_err(|error| error.to_string())
            });
            self.sidecar_op = Some(SidecarOperation::Starting {
                task: Box::new(task),
                stop_after_start: false,
            });
        }
    }

    fn process_chat(&mut self) {
        if let Some(control) = self.state.chat.pending_control.take() {
            match control {
                ChatControl::StartSidecar => self.start_model_loading(),
                ChatControl::StopSidecar => match &mut self.sidecar_op {
                    Some(SidecarOperation::Starting {
                        stop_after_start, ..
                    }) => {
                        *stop_after_start = true;
                    }
                    Some(SidecarOperation::Stopping { .. }) => {}
                    None => {
                        if let Some(sidecar) = self.sidecar.take() {
                            self.begin_sidecar_stop(sidecar);
                        } else {
                            self.state.chat.sidecar_stopped();
                            self.state.chat.sidecar_status = SidecarStatus::Stopped;
                            self.state.toast("Model unloaded");
                        }
                    }
                },
            }
        }
        self.poll_sidecar_operation();

        let pending_cancelled = self
            .state
            .chat
            .pending_send
            .as_ref()
            .is_some_and(|request| request.cancellation.is_cancelled());
        let needs_model = self.state.chat.pending_send.is_some()
            && (self.state.chat.sidecar_status != SidecarStatus::Ready
                || self.sidecar.is_none()
                || self.sidecar_op.is_some());
        if pending_cancelled {
            self.state.chat.pending_send = None;
            self.state.chat.generating = false;
            self.state.chat.cancellation = None;
            self.state.chat.streaming_text.clear();
        } else if needs_model {
            self.start_model_loading();
        }
        if self.state.chat.sidecar_status == SidecarStatus::Ready
            && self.sidecar.is_some()
            && self.sidecar_op.is_none()
        {
            let pending_request = self.state.chat.pending_send.take();
            if let Some(request) = pending_request {
                if self.active_chat.is_none() {
                    let client = LocalChatClient::new(
                        format!(
                            "http://{}:{}",
                            self.state.chat.sidecar_config.host,
                            self.state.chat.sidecar_config.port
                        ),
                        request.model_id.clone(),
                    );
                    let paths = self.state.paths.clone();
                    let sidecar_config = self.state.chat.sidecar_config.clone();
                    let task_request = request.clone();
                    let (sender, receiver) = mpsc::channel();
                    self.runtime.spawn(async move {
                        let result = async {
                            let gpu_guard = tokio::select! {
                                _ = task_request.cancellation.cancelled() => {
                                    return Err("chat request was cancelled".to_owned());
                                }
                                result = LlamaSidecar::acquire_inference_lock(
                                    &paths,
                                    &sidecar_config,
                                    &task_request.model_id,
                                    Duration::from_secs(30),
                                ) => result.map_err(|error| error.to_string())?,
                            };
                            let stream_started = Instant::now();
                            let mut stream = client
                                .stream_chat_with_cancellation_and_reasoning(
                                    task_request.messages.clone(),
                                    task_request.sampling.clone(),
                                    task_request.cancellation.clone(),
                                    task_request.reasoning_effort,
                                )
                                .await
                                .map_err(|error| error.to_string())?;
                            let mut content = String::new();
                            while let Some(chunk) = stream.recv().await {
                                let chunk = chunk.map_err(|error| error.to_string())?;
                                if let Some(tokens_per_second) =
                                    chunk.tokens_per_second(stream_started.elapsed())
                                {
                                    let _ =
                                        sender.send(ChatEvent::TokensPerSecond(tokens_per_second));
                                }
                                let delta = chunk.delta;
                                content.push_str(&delta);
                                if sender.send(ChatEvent::Delta(delta)).is_err() {
                                    break;
                                }
                            }
                            drop(gpu_guard);
                            Ok(content)
                        }
                        .await;
                        let _ = sender.send(ChatEvent::Finished(result));
                    });
                    self.active_chat = Some(ActiveChat { request, receiver });
                } else {
                    self.state.chat.pending_send = Some(request);
                }
            }
        }

        let mut completed = None;
        let mut disconnected = false;
        if let Some(active) = &mut self.active_chat {
            loop {
                match active.receiver.try_recv() {
                    Ok(ChatEvent::Delta(delta)) => self.state.chat.append_stream_delta(&delta),
                    Ok(ChatEvent::TokensPerSecond(value)) => {
                        self.state.chat.update_tokens_per_second(Some(value));
                    }
                    Ok(ChatEvent::Finished(result)) => {
                        completed = Some(result);
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected && completed.is_none() {
            completed = Some(Err("The chat worker disconnected unexpectedly".into()));
        }
        if let Some(result) = completed {
            self.state.mark_session_dirty();
            if let Some(active) = self.active_chat.take() {
                self.state
                    .chat
                    .finish_response(&self.state.chat_store, &active.request, result);
            }
        }
    }
}

impl eframe::App for MeaisApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        // Persistent fields are edited throughout the view/input handlers. The
        // event-level revision avoids traversing/cloning them every idle second.
        if ctx.input(|input| !input.events.is_empty()) {
            self.state.mark_session_dirty();
        }
        self.handle_shortcuts(&ctx);
        self.process_control(&ctx);
        self.state.poll_cross_tab();
        self.state
            .chat
            .poll_live_gpu(self.state.active_tab == StudioTab::Chat || self.state.chat.generating);
        self.state.chat.poll_persistence();
        self.process_chat();
        let background_busy = self.state.poll_background_tasks(&self.runtime);
        for notice in std::mem::take(&mut self.state.wizard.notices) {
            match notice {
                WizardNotice::Success(message) => self.state.success_toast(message),
                WizardNotice::Error(message) => self.state.error_toast(message),
            }
        }
        self.job_runtime.poll(&mut self.state, &self.runtime);
        if self.state.wizard.begin_automatic_provisioning() {
            self.state.wizard.start_automatic_runtime_setup(
                &self.state.paths,
                &mut self.state.jobs,
                &self.runtime,
                self.state.hardware.profile.as_ref(),
            );
            self.state
                .wizard
                .queue_missing_full_models(&mut self.state.jobs);
        }
        if matches!(self.state.overlay, Some(Overlay::SetupWizard))
            || self.state.wizard.should_show()
        {
            self.state
                .wizard
                .sync_runtime_components(&self.state.paths, &self.state.jobs);
        }
        self.state.apply_automatic_mode();
        if self.last_status_refresh.elapsed() >= Duration::from_secs(2) {
            self.state.gpu_lock = crate::state::GpuLockSnapshot::read(&self.state.paths);
            self.state.poll_p2p(
                &self.runtime,
                self.active_chat.is_some() || self.state.chat.generating,
            );
            self.last_status_refresh = Instant::now();
        }
        let clean_modal_background = matches!(
            self.state.overlay,
            Some(Overlay::Models | Overlay::JobLog | Overlay::Settings | Overlay::About)
        );
        if clean_modal_background {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(CANVAS))
                .show(ui, |_ui| {});
        } else {
            self.navigation(ui);
            self.right_panel(ui);
            self.context_bar(ui);
            self.central(ui);
        }
        self.overlays(&ctx);
        self.state.toasts.show(
            &ctx,
            self.state.settings.language,
            self.state.reduce_motion(),
        );
        self.session.poll(&mut self.state);
        paint_focus_ring(&ctx);
        ctx.request_repaint_after(
            if self.active_chat.is_some()
                || self.sidecar_op.is_some()
                || background_busy
                || self.job_runtime.is_active()
                || self.state.thumbnails.has_pending()
            {
                Duration::from_millis(80)
            } else {
                Duration::from_millis(500)
            },
        );
    }
}

impl Drop for MeaisApp {
    fn drop(&mut self) {
        self.session.clean_shutdown(&mut self.state);
    }
}

fn navigation_item(
    ui: &mut egui::Ui,
    icon: OrbIcon,
    label: &str,
    tooltip: &str,
    shortcut: Option<ShortcutId>,
    active: bool,
    collapsed: bool,
) -> bool {
    if collapsed {
        return ui
            .vertical_centered(|ui| {
                if let Some(shortcut) = shortcut {
                    icon_button_with_shortcut(ui, icon, tooltip, active, shortcut).clicked()
                } else {
                    icon_button(ui, icon, tooltip, active).clicked()
                }
            })
            .inner;
    }
    let width = ui.available_width();
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, SIDEBAR_ROW_HEIGHT), egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = response.hovered();
        ui.painter().rect(
            rect,
            crate::theme::RADIUS,
            if active || hovered { ELEVATED } else { CANVAS },
            egui::Stroke::new(
                1.0_f32,
                if active {
                    crate::theme::HONEY
                } else {
                    egui::Color32::TRANSPARENT
                },
            ),
            egui::StrokeKind::Inside,
        );
        let icon_rect = egui::Rect::from_center_size(
            egui::Pos2::new(rect.left() + 20.0, rect.center().y),
            Vec2::splat(22.0),
        );
        paint_icon(ui.painter(), icon_rect, icon, active || hovered);
        let galley = ui.painter().layout_no_wrap(
            label.to_owned(),
            egui::FontId::proportional(14.0),
            TEXT_PRIMARY,
        );
        ui.painter().galley(
            egui::Pos2::new(rect.left() + 40.0, rect.center().y - galley.size().y / 2.0),
            galley,
            TEXT_PRIMARY,
        );
    }
    response.widget_info(|| egui::WidgetInfo::labeled(egui::accesskit::Role::Button, true, label));
    let response = if let Some(shortcut) = shortcut {
        shortcut_tooltip(response, tooltip, shortcut)
    } else {
        response.on_hover_text(tooltip)
    };
    response.clicked()
}

fn tab_icon(tab: StudioTab) -> OrbIcon {
    match tab {
        StudioTab::Chat => OrbIcon::Chat,
        StudioTab::Books => OrbIcon::Books,
        StudioTab::CanvasStudio => OrbIcon::Images,
        StudioTab::LoraStudio => OrbIcon::LoraStudio,
        StudioTab::DubStudio => OrbIcon::Dubbing,
        StudioTab::Viewer => OrbIcon::Viewer,
    }
}
