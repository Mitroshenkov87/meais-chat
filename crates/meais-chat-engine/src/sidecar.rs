use std::{path::PathBuf, process::Stdio, sync::Arc, time::Duration};

use meais_core::{
    gpu_lock::{GpuLockGuard, GpuLockMetadata},
    hardware::{ModelPark, ModelReservation},
    mdl::ModelStore,
    MeaisPaths,
};
use tokio::{
    process::{Child, Command},
    sync::Mutex,
    time::{sleep, Instant},
};

use crate::{
    config::SidecarConfig,
    error::{ChatEngineError, Result},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarStatus {
    Stopped,
    Starting,
    Ready,
    Failed,
}

#[derive(Debug)]
struct ParkReservation {
    model_id: String,
    previous: Option<ModelReservation>,
}

#[derive(Debug)]
pub struct LlamaSidecar {
    paths: MeaisPaths,
    model_store: ModelStore,
    config: SidecarConfig,
    model_park: Option<Arc<Mutex<ModelPark>>>,
    child: Option<Child>,
    gpu_lock: Option<GpuLockGuard>,
    park_reservation: Option<ParkReservation>,
    status: SidecarStatus,
    active_model_id: Option<String>,
    last_error: Option<String>,
}

impl LlamaSidecar {
    pub fn new(paths: MeaisPaths, config: SidecarConfig) -> Self {
        let model_store = ModelStore::new(paths.models());
        Self {
            paths,
            model_store,
            config,
            model_park: None,
            child: None,
            gpu_lock: None,
            park_reservation: None,
            status: SidecarStatus::Stopped,
            active_model_id: None,
            last_error: None,
        }
    }

    pub fn with_model_park(mut self, model_park: Arc<Mutex<ModelPark>>) -> Self {
        self.model_park = Some(model_park);
        self
    }

    pub fn config(&self) -> &SidecarConfig {
        &self.config
    }

    pub fn status(&self) -> SidecarStatus {
        self.status
    }

    pub fn active_model_id(&self) -> Option<&str> {
        self.active_model_id.as_deref()
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.config.host, self.config.port)
    }

    pub async fn start(&mut self, model_id: &str) -> Result<()> {
        if self.status == SidecarStatus::Ready
            && self.active_model_id.as_deref() == Some(model_id)
        {
            return Ok(());
        }

        self.stop().await?;
        self.status = SidecarStatus::Starting;
        self.active_model_id = Some(model_id.into());

        match self.start_inner(model_id).await {
            Ok(()) => {
                self.status = SidecarStatus::Ready;
                Ok(())
            }
            Err(error) => {
                let message = error.to_string();
                let _ = self.stop().await;
                self.status = SidecarStatus::Failed;
                self.last_error = Some(message);
                Err(error)
            }
        }
    }

    async fn start_inner(&mut self, model_id: &str) -> Result<()> {
        let model_root = self.model_store.resolve_model_path(model_id)?;
        let descriptor = self.model_store.read_model(model_id)?;
        let model_file = descriptor
            .required_files()
            .find(|file| is_gguf(&file.path))
            .or_else(|| descriptor.files.iter().find(|file| is_gguf(&file.path)))
            .ok_or_else(|| {
                ChatEngineError::SidecarLifecycle(format!(
                    "model `{model_id}` has no GGUF file in its descriptor"
                ))
            })?;
        let model_path = model_root.join(&model_file.path);
        if !model_path.is_file() {
            return Err(ChatEngineError::SidecarLifecycle(format!(
                "GGUF model file {} is not installed",
                model_path.display()
            )));
        }

        self.reserve_vram(model_id).await?;
        let metadata = GpuLockMetadata::new(
            "meais-chat",
            "chat",
            model_id,
            self.config.vram_estimate_mb,
            50,
        );
        self.gpu_lock = Some(
            GpuLockGuard::acquire(
                self.paths.gpu_lock_file(),
                metadata,
                self.config.startup_timeout,
            )
            .await?,
        );

        let mut command = Command::new(&self.config.binary_path);
        command
            .arg("--model")
            .arg(&model_path)
            .arg("--host")
            .arg(&self.config.host)
            .arg("--port")
            .arg(self.config.port.to_string())
            .arg("--ctx-size")
            .arg(self.config.ctx_size.to_string())
            .arg("--n-gpu-layers")
            .arg(self.config.gpu_layers.to_string())
            .arg("--threads")
            .arg(self.config.threads.to_string())
            .arg("--batch-size")
            .arg(self.config.batch_size.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if self.config.flash_attn {
            command.arg("--flash-attn");
        }

        self.child = Some(command.spawn().map_err(|error| {
            ChatEngineError::io(
                format!("spawning {}", self.config.binary_path.display()),
                error,
            )
        })?);
        self.wait_until_ready().await
    }

    async fn reserve_vram(&mut self, model_id: &str) -> Result<()> {
        let Some(model_park) = &self.model_park else {
            return Ok(());
        };
        let previous = {
            let mut park = model_park.lock().await;
            let previous = park.reservation(model_id).cloned();
            park.reserve(
                model_id,
                self.config.vram_estimate_mb,
                50,
            )?;
            previous
        };
        self.park_reservation = Some(ParkReservation {
            model_id: model_id.into(),
            previous,
        });
        Ok(())
    }

    async fn wait_until_ready(&mut self) -> Result<()> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(1))
            .timeout(Duration::from_secs(1))
            .build()?;
        let health_url = format!("{}/health", self.base_url());
        let deadline = Instant::now() + self.config.startup_timeout;

        loop {
            if let Some(child) = self.child.as_mut() {
                if let Some(status) = child.try_wait().map_err(|error| {
                    ChatEngineError::io("checking the local server process", error)
                })? {
                    return Err(ChatEngineError::SidecarLifecycle(format!(
                        "local server exited during startup with status {status}"
                    )));
                }
            }

            if Instant::now() >= deadline {
                return Err(ChatEngineError::SidecarLifecycle(format!(
                    "local server did not become ready within {:?}",
                    self.config.startup_timeout
                )));
            }

            if let Ok(response) = client.get(&health_url).send().await {
                if response.status().is_success() {
                    return Ok(());
                }
            }
            sleep(Duration::from_millis(100).min(deadline.saturating_duration_since(Instant::now())))
                .await;
        }
    }

    pub async fn stop(&mut self) -> Result<()> {
        let stop_error = match self.child.take() {
            Some(mut child) => child.kill().await.err(),
            None => None,
        };
        drop(self.gpu_lock.take());
        self.release_vram().await;
        self.status = SidecarStatus::Stopped;
        self.active_model_id = None;
        self.last_error = None;

        if let Some(error) = stop_error {
            return Err(ChatEngineError::io("stopping the local server", error));
        }
        Ok(())
    }

    async fn release_vram(&mut self) {
        let Some(reservation) = self.park_reservation.take() else {
            return;
        };
        let Some(model_park) = &self.model_park else {
            return;
        };
        let mut park = model_park.lock().await;
        restore_reservation(&mut park, reservation);
    }
}

impl Drop for LlamaSidecar {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.start_kill();
        }
        drop(self.gpu_lock.take());
        if let (Some(reservation), Some(model_park)) =
            (self.park_reservation.take(), self.model_park.as_ref())
        {
            if let Ok(mut park) = model_park.try_lock() {
                restore_reservation(&mut park, reservation);
            }
        }
    }
}

fn restore_reservation(park: &mut ModelPark, reservation: ParkReservation) {
    match reservation.previous {
        Some(previous) => {
            let _ = park.reserve(
                previous.model_id.clone(),
                previous.vram_mb,
                previous.priority,
            );
            park.set_pinned(&previous.model_id, previous.pinned);
        }
        None => {
            park.release(&reservation.model_id);
        }
    }
}

fn is_gguf(path: &str) -> bool {
    PathBuf::from(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}
