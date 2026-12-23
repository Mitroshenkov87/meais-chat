use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use meais_core::{
    gpu_lock::{GpuLockGuard, GpuLockMetadata},
    hardware::{gpu_probe, ModelPark, ModelReservation},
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
    gguf_meta::block_and_experts,
    vram_plan::{plan_server, vram_budget_gb, ServerPlan},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramCapacity {
    pub free_gb: f64,
    pub total_gb: f64,
}

pub fn resolve_server_plan(
    config: &SidecarConfig,
    weight_gb: f64,
    vram: Option<VramCapacity>,
    block_count: usize,
    expert_count: usize,
) -> Option<ServerPlan> {
    if !config.auto_vram_plan {
        return None;
    }
    let vram = vram.filter(|vram| vram.total_gb > 0.0)?;
    let budget_gb = vram_budget_gb(
        vram.free_gb,
        vram.total_gb,
        config
            .vram_budget_percent
            .map(|percent| f64::from(percent) / 100.0),
    );
    Some(plan_server(
        weight_gb,
        budget_gb,
        vram.total_gb,
        block_count,
        expert_count,
        config.ctx_size_override.unwrap_or(config.ctx_size),
    ))
}

pub fn llama_server_args(
    config: &SidecarConfig,
    model_path: &Path,
    plan: Option<&ServerPlan>,
) -> Vec<String> {
    let batch = config.batch_size_override.unwrap_or_else(|| {
        plan.map_or(
            if config.batch_size == 512 {
                2048
            } else {
                config.batch_size
            },
            |plan| plan.batch,
        )
    });
    let ubatch = config
        .ubatch_size_override
        .unwrap_or_else(|| plan.map_or_else(|| config.batch_size.min(512), |plan| plan.ubatch))
        .min(batch);

    let mut args = vec![
        "--model".into(),
        model_path.to_string_lossy().into_owned(),
        "--host".into(),
        config.host.clone(),
        "--port".into(),
        config.port.to_string(),
        "--ctx-size".into(),
        config
            .ctx_size_override
            .unwrap_or_else(|| plan.map_or(config.ctx_size, |plan| plan.context))
            .to_string(),
        "--n-gpu-layers".into(),
        config.gpu_layers_override.map_or_else(
            || {
                plan.map_or(config.gpu_layers, |plan| plan.n_gpu_layers as i32)
                    .to_string()
            },
            |layers| layers.to_string(),
        ),
        "--threads".into(),
        config.threads.to_string(),
        "--batch-size".into(),
        batch.to_string(),
    ];

    args.extend(["--ubatch-size".into(), ubatch.to_string()]);
    args.extend(["--parallel".into(), "1".into()]);

    let cache_type = config
        .cache_type_override
        .as_deref()
        .filter(|cache_type| !cache_type.trim().is_empty())
        .or_else(|| {
            if config.flash_attn {
                Some(plan.map_or("q8_0", |plan| plan.cache_type.as_str()))
            } else {
                None
            }
        })
        .filter(|cache_type| !cache_type.trim().is_empty());
    if let Some(cache_type) = cache_type {
        args.push("--cache-type-k".into());
        args.push(cache_type.into());
        args.push("--cache-type-v".into());
        args.push(cache_type.into());
    }

    let n_cpu_moe = config
        .cpu_moe_override
        .or_else(|| plan.map(|plan| plan.n_cpu_moe))
        .unwrap_or(0);
    if n_cpu_moe > 0 {
        args.push("--n-cpu-moe".into());
        args.push(n_cpu_moe.to_string());
    }

    if config.flash_attn {
        args.extend(["--flash-attn".into(), "on".into()]);
    }
    args
}

pub fn model_weight_gb(model_path: &Path, fallback_vram_mb: u64) -> f64 {
    std::fs::metadata(model_path)
        .ok()
        .filter(|metadata| metadata.is_file() && metadata.len() > 0)
        .map(|metadata| metadata.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(fallback_vram_mb as f64 / 1024.0)
}

async fn detect_vram_capacity(config: &SidecarConfig) -> Option<VramCapacity> {
    if let Some(total_mb) = config.vram_total_mb.filter(|total_mb| *total_mb > 0) {
        let free_mb = config.vram_free_mb.unwrap_or(total_mb).min(total_mb);
        return Some(VramCapacity {
            free_gb: free_mb as f64 / 1024.0,
            total_gb: total_mb as f64 / 1024.0,
        });
    }
    let config_free_mb = config.vram_free_mb;
    let probed = tokio::task::spawn_blocking(gpu_probe)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    let gpu = probed.into_iter().max_by_key(|gpu| gpu.total_vram_mb)?;
    if gpu.total_vram_mb == 0 {
        return None;
    }
    let free_mb = config_free_mb
        .unwrap_or(gpu.free_vram_mb)
        .min(gpu.total_vram_mb);
    Some(VramCapacity {
        free_gb: free_mb as f64 / 1024.0,
        total_gb: gpu.total_vram_mb as f64 / 1024.0,
    })
}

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
    server_plan: Option<ServerPlan>,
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
            server_plan: None,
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

    pub fn server_plan(&self) -> Option<&ServerPlan> {
        self.server_plan.as_ref()
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.config.host, self.config.port)
    }

    pub async fn start(&mut self, model_id: &str) -> Result<()> {
        if self.status == SidecarStatus::Ready && self.active_model_id.as_deref() == Some(model_id)
        {
            return Ok(());
        }

        self.stop().await?;
        self.status = SidecarStatus::Starting;
        self.active_model_id = Some(model_id.into());

        match self.start_inner(model_id).await {
            Ok(()) => {
                self.status = SidecarStatus::Ready;
                self.release_idle_gpu_lock();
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

        let vram = detect_vram_capacity(&self.config).await;
        let weight_gb = model_weight_gb(&model_path, self.config.vram_estimate_mb);
        let (block_count, expert_count) = block_and_experts(&model_path);
        let plan = resolve_server_plan(&self.config, weight_gb, vram, block_count, expert_count);
        if let Some(plan) = &plan {
            tracing::info!(
                model_id,
                weight_gb,
                ?plan,
                "computed llama-server VRAM plan"
            );
        }
        let args = llama_server_args(&self.config, &model_path, plan.as_ref());
        self.server_plan = plan;

        let mut command = Command::new(&self.config.binary_path);
        command
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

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
            park.reserve(model_id, self.config.vram_estimate_mb, 50)?;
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
            sleep(
                Duration::from_millis(100).min(deadline.saturating_duration_since(Instant::now())),
            )
            .await;
        }
    }

    pub fn holds_gpu_lock(&self) -> bool {
        self.gpu_lock.is_some()
    }

    pub fn release_idle_gpu_lock(&mut self) {
        self.gpu_lock = None;
    }

    pub async fn acquire_inference_lock(
        paths: &MeaisPaths,
        config: &SidecarConfig,
        model_id: &str,
        timeout: Duration,
    ) -> Result<GpuLockGuard> {
        let metadata =
            GpuLockMetadata::new("meais-chat", "chat", model_id, config.vram_estimate_mb, 50);
        Ok(GpuLockGuard::acquire(paths.gpu_lock_file(), metadata, timeout).await?)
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
        self.server_plan = None;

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

#[cfg(test)]
mod tests {
    use super::*;
    use meais_core::gpu_lock::GpuLock;

    struct TempHome(PathBuf);

    impl Drop for TempHome {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test]
    async fn idle_sidecar_releases_gpu_lock_and_inference_reacquires_it() {
        let dir = TempHome(std::env::temp_dir().join(format!(
            "meais-sidecar-lock-test-{}",
            uuid::Uuid::new_v4().simple()
        )));
        std::fs::create_dir_all(&dir.0).expect("create temp home");
        let paths = MeaisPaths::from_home(dir.0.join("data"));
        let config = SidecarConfig::default();
        let mut sidecar = LlamaSidecar::new(paths.clone(), config.clone());

        let startup_lock = GpuLock::from_paths(&paths);
        sidecar.gpu_lock = Some(
            startup_lock
                .acquire(
                    GpuLockMetadata::new(
                        "meais-chat",
                        "chat",
                        "chat-model",
                        config.vram_estimate_mb,
                        50,
                    ),
                    Duration::from_millis(100),
                )
                .await
                .expect("startup lock"),
        );
        assert!(sidecar.holds_gpu_lock());

        let busy = GpuLock::from_paths(&paths)
            .acquire(
                GpuLockMetadata::new("meais-images", "images", "img-model", 8192, 80),
                Duration::from_millis(60),
            )
            .await;
        assert!(busy.is_err(), "lock held by startup should exclude others");

        sidecar.release_idle_gpu_lock();
        assert!(!sidecar.holds_gpu_lock());
        let other_job_guard = GpuLock::from_paths(&paths)
            .acquire(
                GpuLockMetadata::new("meais-images", "images", "img-model", 8192, 80),
                Duration::from_millis(200),
            )
            .await
            .expect("idle sidecar must not starve another GPU lock acquirer");

        let timed_out = LlamaSidecar::acquire_inference_lock(
            &paths,
            &config,
            "chat-model",
            Duration::from_millis(60),
        )
        .await;
        assert!(timed_out.is_err(), "active image job holds exclusive lock");

        drop(other_job_guard);
        let inference_guard = LlamaSidecar::acquire_inference_lock(
            &paths,
            &config,
            "chat-model",
            Duration::from_millis(500),
        )
        .await
        .expect("inference acquires lock once free");
        assert_eq!(inference_guard.metadata().app, "meais-chat");
        drop(inference_guard);

        assert!(startup_lock.state().expect("state").is_none());
        assert_eq!(sidecar.status(), SidecarStatus::Stopped);
    }

    fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.iter()
            .position(|arg| arg == flag)
            .and_then(|index| args.get(index + 1))
            .map(String::as_str)
    }

    #[test]
    fn sixteen_gb_gpu_spills_large_dense_model_args() {
        let config = SidecarConfig::default();
        let vram = Some(VramCapacity {
            free_gb: 14.5,
            total_gb: 16.0,
        });
        let plan = resolve_server_plan(&config, 22.0, vram, 64, 0).expect("plan");
        assert!(plan.spilled);
        assert!(plan.n_gpu_layers < 64);
        assert!(plan.context < config.ctx_size);

        let args = llama_server_args(&config, Path::new("/models/large.gguf"), Some(&plan));
        assert_eq!(
            flag_value(&args, "--n-gpu-layers"),
            Some(plan.n_gpu_layers.to_string().as_str())
        );
        assert_eq!(
            flag_value(&args, "--ctx-size"),
            Some(plan.context.to_string().as_str())
        );
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q4_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q4_0"));
        assert_eq!(flag_value(&args, "--batch-size"), Some("256"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("128"));
        assert_eq!(flag_value(&args, "--parallel"), Some("1"));
        assert!(!args.iter().any(|arg| arg == "--n-cpu-moe"));
    }

    #[test]
    fn twenty_four_gb_gpu_keeps_eight_gb_model_fully_resident() {
        let config = SidecarConfig::default();
        let vram = Some(VramCapacity {
            free_gb: 23.0,
            total_gb: 24.0,
        });
        let plan = resolve_server_plan(&config, 8.0, vram, 32, 0).expect("plan");
        assert!(!plan.spilled);

        let args = llama_server_args(&config, Path::new("/models/model.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--n-gpu-layers"), Some("999"));
        assert_eq!(flag_value(&args, "--ctx-size"), Some("16384"));
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--batch-size"), Some("2048"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("512"));
        assert_eq!(flag_value(&args, "--flash-attn"), Some("on"));
        assert_eq!(flag_value(&args, "--parallel"), Some("1"));
        assert!(!args.iter().any(|arg| arg == "--n-cpu-moe"));
    }

    #[test]
    fn flash_attn_off_skips_quantized_cache_unless_overridden() {
        let mut config = SidecarConfig {
            flash_attn: false,
            ..SidecarConfig::default()
        };
        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert!(!args.iter().any(|arg| arg == "--flash-attn"));
        assert!(!args.iter().any(|arg| arg == "--cache-type-k"));
        assert_eq!(flag_value(&args, "--parallel"), Some("1"));
        assert_eq!(flag_value(&args, "--batch-size"), Some("2048"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("512"));

        let vram = Some(VramCapacity {
            free_gb: 23.0,
            total_gb: 24.0,
        });
        let plan = resolve_server_plan(&config, 8.0, vram, 32, 0).expect("plan");
        let args = llama_server_args(&config, Path::new("model.gguf"), Some(&plan));
        assert!(!args.iter().any(|arg| arg == "--cache-type-k"));

        config.cache_type_override = Some("q4_0".into());
        let args = llama_server_args(&config, Path::new("model.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q4_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q4_0"));
    }

    #[test]
    fn no_plan_custom_batch_and_ubatch_clamping() {
        let mut config = SidecarConfig {
            batch_size: 1024,
            ..SidecarConfig::default()
        };
        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert_eq!(flag_value(&args, "--batch-size"), Some("1024"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("512"));

        config.batch_size = 256;
        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert_eq!(flag_value(&args, "--batch-size"), Some("256"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("256"));

        config.batch_size_override = Some(64);
        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert_eq!(flag_value(&args, "--batch-size"), Some("64"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("64"));
    }

    #[test]
    fn moe_spill_and_manual_overrides_control_cli_flags() {
        let mut config = SidecarConfig::default();
        let vram = Some(VramCapacity {
            free_gb: 14.5,
            total_gb: 16.0,
        });
        let plan = resolve_server_plan(&config, 20.0, vram, 48, 8).expect("plan");
        assert_eq!(plan.n_cpu_moe, 48);
        let args = llama_server_args(&config, Path::new("moe.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--n-cpu-moe"), Some("48"));
        assert_eq!(flag_value(&args, "--n-gpu-layers"), Some("999"));

        config.ctx_size_override = Some(4096);
        config.gpu_layers_override = Some(12);
        config.batch_size_override = Some(64);
        config.ubatch_size_override = Some(32);
        config.cache_type_override = Some("q8_0".into());
        config.cpu_moe_override = Some(0);
        let args = llama_server_args(&config, Path::new("moe.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--ctx-size"), Some("4096"));
        assert_eq!(flag_value(&args, "--n-gpu-layers"), Some("12"));
        assert_eq!(flag_value(&args, "--batch-size"), Some("64"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("32"));
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q8_0"));
        assert!(!args.iter().any(|arg| arg == "--n-cpu-moe"));
    }

    #[test]
    fn missing_vram_and_bad_gguf_metadata_fall_back_safely() {
        let config = SidecarConfig::default();
        assert!(resolve_server_plan(&config, 20.0, None, 64, 0).is_none());
        assert!(resolve_server_plan(
            &config,
            20.0,
            Some(VramCapacity {
                free_gb: 0.0,
                total_gb: 0.0,
            }),
            64,
            0,
        )
        .is_none());

        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert_eq!(flag_value(&args, "--n-gpu-layers"), Some("99"));
        assert_eq!(flag_value(&args, "--ctx-size"), Some("16384"));
        assert_eq!(flag_value(&args, "--batch-size"), Some("2048"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("512"));
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--flash-attn"), Some("on"));
        assert_eq!(flag_value(&args, "--parallel"), Some("1"));

        let dir = TempHome(std::env::temp_dir().join(format!(
            "meais-sidecar-gguf-test-{}",
            uuid::Uuid::new_v4().simple()
        )));
        std::fs::create_dir_all(&dir.0).expect("create temp dir");
        let gguf_path = dir.0.join("model.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&21_u64.to_le_bytes());
        bytes.extend_from_slice(b"general.architecture");
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        bytes.extend_from_slice(&5_u64.to_le_bytes());
        bytes.extend_from_slice(b"llama");
        std::fs::write(&gguf_path, &bytes).expect("write gguf");
        assert_eq!(
            model_weight_gb(&gguf_path, 9216),
            bytes.len() as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        assert_eq!(block_and_experts(&gguf_path), (0, 0));
        assert_eq!(model_weight_gb(&dir.0.join("missing.gguf"), 8192), 8.0);
        let _ = std::fs::remove_dir_all(&dir.0);
    }
}
