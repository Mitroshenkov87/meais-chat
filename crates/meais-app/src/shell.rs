use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use eframe::egui;
use egui::{Align, Key, Layout, Modifiers, RichText, Vec2};
use meais_chat_engine::{LlamaSidecar, LocalChatClient, SidecarStatus, DEFAULT_MODEL_ID};
use meais_core::mdl::{verify_file_sha256, ModelStore};
use meais_core::MeaisPaths;
use tokio::runtime::Runtime;

use crate::icons::{icon_button, paint_icon, OrbIcon};
use crate::state::{AppState, ChatControl, ChatSendRequest, Overlay, StudioTab};
use crate::theme::{
    apply_theme, nested_panel_frame, pill, show_card, CANVAS, ELEVATED,
    ERROR, PANEL, RIGHT_PANEL_COLLAPSED_WIDTH, RIGHT_PANEL_MAX_WIDTH, RIGHT_PANEL_MIN_WIDTH,
    RIGHT_PANEL_WIDTH, SIDEBAR_COLLAPSED_WIDTH, SIDEBAR_ROW_HEIGHT, SIDEBAR_WIDTH, SPACE_1,
    SPACE_2, SPACE_3, SPACE_4, SPACE_6, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::views;

pub struct MeaisApp {
    pub state: AppState,
    runtime: Runtime,
    sidecar: Option<LlamaSidecar>,
    active_chat: Option<ActiveChat>,
    last_status_refresh: Instant,
}

struct ActiveChat {
    request: ChatSendRequest,
    receiver: Receiver<Result<String, String>>,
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
        let state = AppState::new(paths);
        Ok(Self {
            state,
            runtime,
            sidecar: None,
            active_chat: None,
            last_status_refresh: Instant::now(),
        })
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        for tab in StudioTab::ALL {
            let key = match tab.shortcut_index() {
                1 => Key::Num1,
                2 => Key::Num2,
                3 => Key::Num3,
                4 => Key::Num4,
                5 => Key::Num5,
                6 => Key::Num6,
                _ => unreachable!("studio shortcuts are numbered 1 through 6"),
            };
            if ctx.input_mut(|input| input.consume_key(Modifiers::CTRL, key)) {
                self.state.active_tab = tab;
                self.state.overlay = None;
            }
        }
        if ctx.input_mut(|input| input.consume_key(Modifiers::CTRL, Key::M)) {
            self.state.overlay = match self.state.overlay {
                Some(Overlay::Models) => None,
                _ => Some(Overlay::Models),
            };
        }
        if ctx.input_mut(|input| input.consume_key(Modifiers::CTRL, Key::Comma)) {
            self.state.overlay = match self.state.overlay {
                Some(Overlay::Settings) => None,
                _ => Some(Overlay::Settings),
            };
        }
        if ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Escape)) {
            self.state.overlay = None;
        }
    }

    fn navigation(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let collapsed = self.state.sidebar_collapsed;
        let width = if collapsed { SIDEBAR_COLLAPSED_WIDTH } else { SIDEBAR_WIDTH };
        egui::Panel::left("graphite-navigation")
            .resizable(false)
            .exact_size(width)
            .frame(egui::Frame::new().fill(CANVAS).inner_margin(SPACE_3))
            .show(ui, |ui| {
                if collapsed {
                    ui.vertical_centered(|ui| {
                        let (rect, _) = ui.allocate_exact_size(Vec2::splat(40.0), egui::Sense::hover());
                        paint_icon(ui.painter(), rect, OrbIcon::AppLogo, true);
                        ui.add_space(SPACE_2);
                        if icon_button(ui, OrbIcon::Expand, "Expand sidebar", false).clicked() {
                            self.state.sidebar_collapsed = false;
                        }
                    });
                } else {
                    ui.horizontal(|ui| {
                        let (rect, _) = ui.allocate_exact_size(Vec2::splat(40.0), egui::Sense::hover());
                        paint_icon(ui.painter(), rect, OrbIcon::AppLogo, true);
                        ui.label(RichText::new("MEAIS Chat").size(19.0).strong().color(TEXT_PRIMARY));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_button(ui, OrbIcon::Collapse, "Collapse sidebar", false).clicked() {
                                self.state.sidebar_collapsed = true;
                            }
                        });
                    });
                }
                ui.add_space(SPACE_6);
                for tab in StudioTab::ALL {
                    let active = self.state.active_tab == tab && self.state.overlay.is_none();
                    let tooltip = format!("{} · Ctrl+{}", tab.title(), tab.shortcut_index());
                    if navigation_item(ui, tab_icon(tab), tab.title(), &tooltip, active, collapsed) {
                        self.state.active_tab = tab;
                        self.state.overlay = None;
                    }
                    ui.add_space(SPACE_2);
                }
                let footer_height = if collapsed { 128.0 } else { 176.0 };
                let footer_space = ctx.content_rect().bottom() - SPACE_3 - ui.cursor().top() - footer_height;
                ui.add_space(footer_space.max(0.0));
                if navigation_item(ui, OrbIcon::Models, "Model Manager", "Model Manager · Ctrl+M", self.state.overlay == Some(Overlay::Models), collapsed) {
                    self.state.overlay = match self.state.overlay {
                        Some(Overlay::Models) => None,
                        _ => Some(Overlay::Models),
                    };
                }
                ui.add_space(SPACE_2);
                if navigation_item(ui, OrbIcon::Settings, "Theme", "Theme & Settings · Ctrl+,", self.state.overlay == Some(Overlay::Settings), collapsed) {
                    self.state.overlay = match self.state.overlay {
                        Some(Overlay::Settings) => None,
                        _ => Some(Overlay::Settings),
                    };
                }
                ui.add_space(SPACE_2);
                let gpu_tooltip = format!("{}\n{}", self.state.gpu_lock.label(), self.state.hardware.summary());
                if collapsed {
                    ui.vertical_centered(|ui| {
                        icon_button(ui, OrbIcon::GpuLock, &gpu_tooltip, self.state.gpu_lock.state.is_some());
                    });
                } else {
                    show_card(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (rect, response) = ui.allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover());
                            paint_icon(ui.painter(), rect, OrbIcon::GpuLock, self.state.gpu_lock.state.is_some());
                            response.on_hover_text(&gpu_tooltip);
                            ui.vertical(|ui| {
                                ui.label(RichText::new(self.state.gpu_lock.label()).size(11.0));
                                ui.label(RichText::new(self.state.hardware.summary()).small().color(TEXT_SECONDARY));
                            });
                        });
                    });
                }
            });
    }

    fn right_panel(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if self.state.right_panel.collapsed {
            egui::Panel::right("graphite-setup-guide")
                .resizable(false)
                .exact_size(RIGHT_PANEL_COLLAPSED_WIDTH)
                .frame(egui::Frame::new().fill(PANEL).inner_margin(SPACE_2))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        if icon_button(ui, OrbIcon::Expand, "Open setup guide", false).clicked() {
                            self.state.right_panel.collapsed = false;
                        }
                        ui.add_space(SPACE_2);
                        if icon_button(ui, OrbIcon::Models, "Open model sources", true).clicked() {
                            self.state.right_panel.collapsed = false;
                        }
                    });
                });
            return;
        }
        let max_width = RIGHT_PANEL_MAX_WIDTH
            .min((ctx.content_rect().width() - 360.0).max(RIGHT_PANEL_MIN_WIDTH));
        egui::Panel::right("graphite-setup-guide")
            .resizable(true)
            .default_size(RIGHT_PANEL_WIDTH)
            .min_size(RIGHT_PANEL_MIN_WIDTH)
            .max_size(max_width)
            .frame(egui::Frame::new().fill(PANEL).inner_margin(SPACE_3))
            .show(ui, |ui| {
                views::right_panel::show(
                    ui,
                    &mut self.state.right_panel,
                    &self.state.hardware,
                    self.state.active_tab,
                    self.state.images.forge_tab,
                    &self.state.images,
                    &self.state.voices,
                    &self.state.models.installed,
                    &self.runtime,
                );
            });
        if self.state.right_panel.hf_needs_repaint() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn context_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("graphite-context")
            .exact_size(56.0)
            .frame(egui::Frame::new().fill(PANEL).inner_margin(egui::Margin::symmetric(SPACE_4 as i8, SPACE_2 as i8)))
            .show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    let (title_rect, _) = ui.allocate_exact_size(Vec2::new(320.0, 40.0), egui::Sense::hover());
                    ui.painter().text(
                        title_rect.left_top(),
                        egui::Align2::LEFT_TOP,
                        self.state.active_tab.title(),
                        egui::FontId::proportional(16.0),
                        TEXT_PRIMARY,
                    );
                    ui.painter().text(
                        title_rect.left_top() + Vec2::new(0.0, 24.0),
                        egui::Align2::LEFT_TOP,
                        self.state.active_tab.subtitle(),
                        egui::FontId::proportional(12.0),
                        TEXT_SECONDARY,
                    );
                    ui.separator();
                    ui.label(RichText::new("Quick command  Ctrl+1…6").color(TEXT_SECONDARY));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let open = !self.state.right_panel.collapsed;
                        if icon_button(
                            ui,
                            OrbIcon::PanelRight,
                            if open { "Collapse setup guide" } else { "Open setup guide" },
                            open,
                        )
                        .clicked()
                        {
                            self.state.right_panel.collapsed = open;
                        }
                        pill(ui, format!("{} · {:?}", DEFAULT_MODEL_ID, self.state.chat.sidecar_status));
                        pill(ui, format!("{} handoffs", self.state.cross_tab.dispatched.len()));
                    });
                });
                let now = Instant::now();
                self.state.toasts.retain(|toast| now.duration_since(toast.created_at) < Duration::from_secs(7));
                if let Some(toast) = self.state.toasts.last() {
                    ui.label(RichText::new(&toast.text).small().color(if toast.is_error { ERROR } else { SUCCESS }));
                }
            });
    }

    fn central(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(CANVAS).inner_margin(SPACE_4))
            .show(ui, |ui| match self.state.active_tab {
                StudioTab::Chat => {
                    let commands = views::chat::show(ui, &mut self.state.chat, &self.state.chat_store);
                    for command in commands {
                        self.state.dispatch(command);
                    }
                }
                StudioTab::Books => views::books::show(ui, &mut self.state.books),
                StudioTab::CanvasStudio => {
                    if let Some(command) = views::images::show_canvas(
                        ui,
                        &mut self.state.images,
                        self.state.right_panel.manual_settings,
                    ) {
                        self.state.dispatch(command);
                    }
                }
                StudioTab::ModelForge => {
                    let output = views::images::show_forge(
                        ui,
                        &mut self.state.images,
                        &mut self.state.voices,
                        &self.state.paths,
                        self.state.right_panel.manual_settings,
                    );
                    if let Some(command) = output.command {
                        self.state.dispatch(command);
                    }
                    if let Some(profile) = output.registered_voice {
                        self.state.books.selected_voice = Some(profile.id);
                        self.state.books.voices.push(profile);
                    }
                }
                StudioTab::Dubbing => views::dubbing::show(ui, &mut self.state.dubbing),
                StudioTab::Viewer => views::viewer::show(
                    ui,
                    &mut self.state.viewer,
                    &mut self.state.cross_tab,
                ),
            });
    }

    fn overlays(&mut self, ctx: &egui::Context) {
        let Some(overlay) = self.state.overlay else {
            return;
        };
        let mut open = true;
        let title = match overlay {
            Overlay::Models => "Model Manager · MDL",
            Overlay::Settings => "Theme & Settings",
        };
        let screen = ctx.content_rect();
        let max_size = (screen.size() - Vec2::splat(64.0)).max(Vec2::new(320.0, 240.0));
        let default_size = (screen.size() * 0.8).min(max_size);
        let min_size = Vec2::new(700.0, 480.0).min(max_size);
        egui::Window::new(title)
            .open(&mut open)
            .frame(nested_panel_frame())
            .collapsible(false)
            .resizable(true)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .constrain(true)
            .default_size(default_size)
            .min_size(min_size)
            .max_size(max_size)
            .scroll([false, true])
            .show(ctx, |ui| match overlay {
                Overlay::Models => {
                    views::models::show(ui, &mut self.state.models, &self.state.paths)
                }
                Overlay::Settings => views::settings::show(ui, &mut self.state),
            });
        if !open {
            self.state.overlay = None;
        }
    }

    fn process_chat(&mut self) {
        if let Some(control) = self.state.chat.pending_control.take() {
            match control {
                ChatControl::StartSidecar => {
                    self.state.chat.sidecar_status = SidecarStatus::Starting;
                    self.state.chat.sidecar_error = None;
                    let mut sidecar = LlamaSidecar::new(
                        self.state.paths.clone(),
                        self.state.chat.sidecar_config.clone(),
                    );
                    let result = self.runtime.block_on(sidecar.start(DEFAULT_MODEL_ID));
                    match result {
                        Ok(()) => {
                            self.state.chat.sidecar_status = SidecarStatus::Ready;
                            self.sidecar = Some(sidecar);
                            self.state.toast("Local chat sidecar is ready");
                        }
                        Err(error) => {
                            self.state.chat.sidecar_status = SidecarStatus::Failed;
                            self.state.chat.sidecar_error = Some(error.to_string());
                            self.state.error_toast(format!("Sidecar start failed: {error}"));
                        }
                    }
                }
                ChatControl::StopSidecar => {
                    let result = match &mut self.sidecar {
                        Some(sidecar) => self.runtime.block_on(sidecar.stop()),
                        None => Ok(()),
                    };
                    self.sidecar = None;
                    self.state.chat.sidecar_status = SidecarStatus::Stopped;
                    if let Err(error) = result {
                        self.state.chat.sidecar_error = Some(error.to_string());
                    } else {
                        self.state.toast("Local chat sidecar stopped");
                    }
                }
            }
        }

        if let Some(request) = self.state.chat.pending_send.take() {
            if self.active_chat.is_none() {
                let client = LocalChatClient::new(
                    format!(
                        "http://{}:{}",
                        self.state.chat.sidecar_config.host, self.state.chat.sidecar_config.port
                    ),
                    request.model_id.clone(),
                );
                let task_request = request.clone();
                let (sender, receiver) = mpsc::channel();
                self.runtime.spawn(async move {
                    let result = async {
                        let mut stream = client
                            .stream_chat_with_cancellation(
                                task_request.messages.clone(),
                                task_request.sampling.clone(),
                                task_request.cancellation.clone(),
                            )
                            .await
                            .map_err(|error| error.to_string())?;
                        let mut content = String::new();
                        while let Some(chunk) = stream.recv().await {
                            content.push_str(&chunk.map_err(|error| error.to_string())?.delta);
                        }
                        Ok(content)
                    }
                    .await;
                    let _ = sender.send(result);
                });
                self.active_chat = Some(ActiveChat { request, receiver });
            } else {
                self.state.chat.pending_send = Some(request);
            }
        }

        let completed = match self.active_chat.as_ref() {
            Some(active) => match active.receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => {
                    Some(Err("The chat worker disconnected unexpectedly".into()))
                }
            },
            None => None,
        };
        if let Some(result) = completed {
            if let Some(active) = self.active_chat.take() {
                self.state.chat.finish_response(
                    &self.state.chat_store,
                    &active.request,
                    result,
                );
            }
        }
    }

    fn process_model_verification(&mut self) {
        let Some(model_id) = self.state.models.verify_requested.take() else {
            return;
        };
        let store = ModelStore::new(self.state.paths.models());
        let result = (|| {
            let descriptor = store.read_model(&model_id).map_err(|error| error.to_string())?;
            descriptor.validate().map_err(|error| error.to_string())?;
            let root = store.resolve_model_path(&model_id).map_err(|error| error.to_string())?;
            let required = descriptor.required_files().cloned().collect::<Vec<_>>();
            self.runtime.block_on(async move {
                let mut verified = 0_usize;
                for file in required {
                    let path = root.join(&file.path);
                    if verify_file_sha256(&path, &file.sha256)
                        .await
                        .map_err(|error| error.to_string())?
                    {
                        verified += 1;
                    } else {
                        return Err(format!("Checksum mismatch: {}", path.display()));
                    }
                }
                Ok(format!("Manifest valid · {verified} required checksums verified"))
            })
        })();
        self.state.models.verification.insert(
            model_id,
            match result {
                Ok(message) => message,
                Err(error) => format!("Verification failed: {error}"),
            },
        );
    }
}

impl eframe::App for MeaisApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_shortcuts(&ctx);
        self.state.poll_cross_tab();
        self.process_chat();
        self.process_model_verification();
        self.state.apply_automatic_mode();
        if self.last_status_refresh.elapsed() >= Duration::from_secs(2) {
            self.state.gpu_lock = crate::state::GpuLockSnapshot::read(&self.state.paths);
            self.last_status_refresh = Instant::now();
        }
        self.navigation(ui);
        self.right_panel(ui);
        self.context_bar(ui);
        self.central(ui);
        self.overlays(&ctx);
        ctx.request_repaint_after(if self.active_chat.is_some() {
            Duration::from_millis(80)
        } else {
            Duration::from_millis(500)
        });
    }
}

fn navigation_item(
    ui: &mut egui::Ui,
    icon: OrbIcon,
    label: &str,
    tooltip: &str,
    active: bool,
    collapsed: bool,
) -> bool {
    if collapsed {
        return ui
            .vertical_centered(|ui| icon_button(ui, icon, tooltip, active).clicked())
            .inner;
    }
    ui.allocate_ui_with_layout(
        Vec2::new(ui.available_width(), SIDEBAR_ROW_HEIGHT),
        Layout::left_to_right(Align::Center),
        |ui| {
            egui::Frame::new()
                .fill(if active { ELEVATED } else { CANVAS })
                .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS as u8))
                .inner_margin(egui::Margin::symmetric(SPACE_1 as i8, 0))
                .show(ui, |ui| {
                    let mut clicked = icon_button(ui, icon, tooltip, active).clicked();
                    clicked |= ui
                        .selectable_label(active, RichText::new(label).size(14.0))
                        .on_hover_text(tooltip)
                        .clicked();
                    clicked
                })
                .inner
        },
    )
    .inner
}

fn tab_icon(tab: StudioTab) -> OrbIcon {
    match tab {
        StudioTab::Chat => OrbIcon::Chat,
        StudioTab::Books => OrbIcon::Books,
        StudioTab::CanvasStudio => OrbIcon::Images,
        StudioTab::ModelForge => OrbIcon::Forge,
        StudioTab::Dubbing => OrbIcon::Dubbing,
        StudioTab::Viewer => OrbIcon::Viewer,
    }
}
