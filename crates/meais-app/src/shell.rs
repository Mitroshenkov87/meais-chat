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
use crate::theme::{apply_orb_core_theme, card_frame, cyan_pill, gold_badge, CANVAS, ERROR, GOLD, PANEL, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY};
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
        apply_orb_core_theme(&creation.egui_ctx);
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
                _ => Key::Num5,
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

    fn navigation(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("orb-navigation")
            .resizable(false)
            .exact_width(210.0)
            .frame(egui::Frame::none().fill(CANVAS).inner_margin(12.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(42.0), egui::Sense::hover());
                    paint_icon(ui.painter(), rect, OrbIcon::AppLogo, true);
                    ui.vertical(|ui| {
                        ui.label(RichText::new("MEAIS Chat").size(19.0).strong().color(TEXT_PRIMARY));
                        ui.label(RichText::new("ORB CORE").strong().size(9.0).color(GOLD));
                    });
                });
                ui.add_space(24.0);
                for tab in StudioTab::ALL {
                    let active = self.state.active_tab == tab && self.state.overlay.is_none();
                    let response = ui
                        .allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), 48.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), egui::Sense::hover());
                                paint_icon(ui.painter(), rect, tab_icon(tab), active);
                                ui.selectable_label(active, RichText::new(tab.title()).size(14.0))
                            },
                        )
                        .inner;
                    if response.clicked() {
                        self.state.active_tab = tab;
                        self.state.overlay = None;
                    }
                    if active {
                        ui.label(RichText::new(format!("Ctrl+{}", tab.shortcut_index())).small().color(TEXT_SECONDARY));
                    }
                    ui.add_space(4.0);
                }
                ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                    ui.add_space(4.0);
                    card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (rect, _) = ui.allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover());
                            paint_icon(ui.painter(), rect, OrbIcon::GpuLock, self.state.gpu_lock.state.is_some());
                            ui.vertical(|ui| {
                                ui.label(RichText::new(self.state.gpu_lock.label()).size(11.0));
                                ui.label(RichText::new(self.state.hardware.summary()).small().color(TEXT_SECONDARY));
                            });
                        });
                    });
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if icon_button(ui, OrbIcon::Settings, "Settings · Ctrl+,", self.state.overlay == Some(Overlay::Settings)).clicked() {
                            self.state.overlay = match self.state.overlay {
                                Some(Overlay::Settings) => None,
                                _ => Some(Overlay::Settings),
                            };
                        }
                        if ui.selectable_label(self.state.overlay == Some(Overlay::Settings), "Settings").clicked() {
                            self.state.overlay = Some(Overlay::Settings);
                        }
                    });
                    ui.horizontal(|ui| {
                        if icon_button(ui, OrbIcon::Models, "Model Manager · Ctrl+M", self.state.overlay == Some(Overlay::Models)).clicked() {
                            self.state.overlay = match self.state.overlay {
                                Some(Overlay::Models) => None,
                                _ => Some(Overlay::Models),
                            };
                        }
                        if ui.selectable_label(self.state.overlay == Some(Overlay::Models), "Model Manager").clicked() {
                            self.state.overlay = Some(Overlay::Models);
                        }
                    });
                });
            });
    }

    fn context_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("orb-context")
            .exact_height(54.0)
            .frame(egui::Frame::none().fill(PANEL).inner_margin(egui::Margin::symmetric(16.0, 8.0)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new(self.state.active_tab.title()).strong().size(16.0));
                        ui.label(RichText::new(self.state.active_tab.subtitle()).small().color(TEXT_SECONDARY));
                    });
                    ui.separator();
                    ui.label(RichText::new("Quick command  Ctrl+1…5").color(TEXT_SECONDARY));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        cyan_pill(ui, format!("{} · {:?}", DEFAULT_MODEL_ID, self.state.chat.sidecar_status));
                        gold_badge(ui, format!("{} handoffs", self.state.cross_tab.dispatched.len()));
                    });
                });
                let now = Instant::now();
                self.state.toasts.retain(|toast| now.duration_since(toast.created_at) < Duration::from_secs(7));
                if let Some(toast) = self.state.toasts.last() {
                    ui.label(RichText::new(&toast.text).small().color(if toast.is_error { ERROR } else { SUCCESS }));
                }
            });
    }

    fn central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(CANVAS).inner_margin(16.0))
            .show(ctx, |ui| match self.state.active_tab {
                StudioTab::Chat => {
                    let commands = views::chat::show(ui, &mut self.state.chat, &self.state.chat_store);
                    for command in commands {
                        self.state.dispatch(command);
                    }
                }
                StudioTab::Books => views::books::show(ui, &mut self.state.books),
                StudioTab::Images => {
                    if let Some(command) = views::images::show(ui, &mut self.state.images) {
                        self.state.dispatch(command);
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
            Overlay::Settings => "Settings · Orb Core",
        };
        egui::Window::new(title)
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([1080.0, 720.0])
            .min_size([700.0, 480.0])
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
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_shortcuts(ctx);
        self.state.poll_cross_tab();
        self.process_chat();
        self.process_model_verification();
        if self.last_status_refresh.elapsed() >= Duration::from_secs(2) {
            self.state.gpu_lock = crate::state::GpuLockSnapshot::read(&self.state.paths);
            self.last_status_refresh = Instant::now();
        }
        self.navigation(ctx);
        self.context_bar(ctx);
        self.central(ctx);
        self.overlays(ctx);
        ctx.request_repaint_after(if self.active_chat.is_some() {
            Duration::from_millis(80)
        } else {
            Duration::from_millis(500)
        });
    }
}

fn tab_icon(tab: StudioTab) -> OrbIcon {
    match tab {
        StudioTab::Chat => OrbIcon::Chat,
        StudioTab::Books => OrbIcon::Books,
        StudioTab::Images => OrbIcon::Images,
        StudioTab::Dubbing => OrbIcon::Dubbing,
        StudioTab::Viewer => OrbIcon::Viewer,
    }
}
