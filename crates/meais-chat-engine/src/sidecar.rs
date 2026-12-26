use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

#[cfg(target_os = "linux")]
use std::sync::OnceLock;
#[cfg(any(target_os = "linux", test))]
use std::{collections::HashMap, sync::Mutex as StdMutex, time::SystemTime};

use meais_core::{
    gpu_lock::{GpuLockGuard, GpuLockMetadata},
    hardware::{gpu_probe, ram_probe, ModelPark, ModelReservation},
    mdl::ModelStore,
    MeaisPaths,
};
use tokio::{
    process::{Child, Command},
    sync::Mutex,
    time::{sleep, Instant},
};

use crate::{
    config::{model_supports_thinking, MoeOffloadMode, SidecarConfig},
    error::{ChatEngineError, Result},
    gguf_meta::{architecture_from_fields, block_and_experts_from_fields, read_planner_fields},
    vram_plan::{plan_server, preflight_memory_with_cache_type, vram_budget_gb, ServerPlan},
};

#[cfg(target_os = "linux")]
fn glibc_requirement(stderr: &str) -> Option<String> {
    let start = stderr.find("GLIBC_")?;
    let version = stderr[start..]
        .split(|character: char| character.is_whitespace() || character == '`' || character == '\'')
        .next()
        .unwrap_or("GLIBC_");
    Some(version.to_string())
}

#[cfg(any(target_os = "linux", test))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BinaryFingerprint {
    path: PathBuf,
    mtime: SystemTime,
    size: u64,
}

#[cfg(any(target_os = "linux", test))]
impl BinaryFingerprint {
    fn for_path(binary_path: &Path) -> Option<Self> {
        let metadata = std::fs::metadata(binary_path).ok()?;
        Some(Self {
            path: binary_path.to_path_buf(),
            mtime: metadata.modified().ok()?,
            size: metadata.len(),
        })
    }
}

#[cfg(any(target_os = "linux", test))]
#[derive(Debug, Clone)]
enum CachedCompatibility {
    Compatible,
    Incompatible(String),
}

#[cfg(any(target_os = "linux", test))]
enum ProbeOutcome {
    Completed(Result<()>),
    TransientFailure,
}

#[cfg(any(target_os = "linux", test))]
#[derive(Default)]
struct CompatibilityCache {
    entries: StdMutex<HashMap<BinaryFingerprint, CachedCompatibility>>,
}

#[cfg(any(target_os = "linux", test))]
impl CompatibilityCache {
    async fn check_with<F, Fut>(&self, binary_path: &Path, run: F) -> Result<()>
    where
        F: FnOnce(PathBuf) -> Fut,
        Fut: std::future::Future<Output = ProbeOutcome>,
    {
        let fingerprint = BinaryFingerprint::for_path(binary_path);
        if let Some(key) = &fingerprint {
            let cached = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(key)
                .cloned();
            if let Some(cached) = cached {
                return match cached {
                    CachedCompatibility::Compatible => Ok(()),
                    CachedCompatibility::Incompatible(message) => {
                        Err(ChatEngineError::SidecarLifecycle(message))
                    }
                };
            }
        }

        // Completed outcomes (including GLIBC incompatibility) are cached; timeouts
        // and spawn failures are not, so a transient problem does not stick.
        let outcome = run(binary_path.to_path_buf()).await;
        if let Some(key) = fingerprint {
            let entry = match &outcome {
                ProbeOutcome::Completed(Ok(())) => Some(CachedCompatibility::Compatible),
                ProbeOutcome::Completed(Err(ChatEngineError::SidecarLifecycle(message))) => {
                    Some(CachedCompatibility::Incompatible(message.clone()))
                }
                ProbeOutcome::Completed(Err(_)) | ProbeOutcome::TransientFailure => None,
            };
            if let Some(entry) = entry {
                self.entries
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(key, entry);
            }
        }

        match outcome {
            ProbeOutcome::Completed(result) => result,
            ProbeOutcome::TransientFailure => Ok(()),
        }
    }
}

#[cfg(target_os = "linux")]
async fn probe_llama_server_compatibility(binary_path: &Path) -> Result<()> {
    static CACHE: OnceLock<CompatibilityCache> = OnceLock::new();
    CACHE
        .get_or_init(CompatibilityCache::default)
        .check_with(binary_path, run_llama_server_version_probe)
        .await
}

#[cfg(target_os = "linux")]
async fn run_llama_server_version_probe(binary_path: PathBuf) -> ProbeOutcome {
    let mut command = Command::new(&binary_path);
    command
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let result = tokio::time::timeout(Duration::from_secs(3), command.output()).await;
    match result {
        Ok(Ok(output)) if !output.status.success() => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if let Some(requirement) = glibc_requirement(&stderr) {
                return ProbeOutcome::Completed(Err(ChatEngineError::SidecarLifecycle(format!(
                    "llama-server at {} cannot run on this system: it requires a newer GLIBC ({requirement} not found). Install a build compatible with this distribution or build llama.cpp from source.",
                    binary_path.display()
                ))));
            }
            tracing::warn!(
                status = ?output.status.code(),
                stderr = %stderr.trim(),
                "llama-server --version failed; continuing with startup"
            );
            ProbeOutcome::Completed(Ok(()))
        }
        Ok(Err(error)) => {
            tracing::warn!(%error, "could not run llama-server --version; continuing with startup");
            ProbeOutcome::TransientFailure
        }
        Err(_) => {
            tracing::warn!("llama-server --version timed out; continuing with startup");
            ProbeOutcome::TransientFailure
        }
        Ok(Ok(_)) => ProbeOutcome::Completed(Ok(())),
    }
}

#[cfg(not(target_os = "linux"))]
async fn probe_llama_server_compatibility(_binary_path: &Path) -> Result<()> {
    Ok(())
}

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
    // An unknown RAM amount uses the safe default: llama.cpp already defaults to mmap.
    // Runtime startup supplies a probe so automatic mode can avoid exhausting system RAM.
    llama_server_args_with_ram(config, model_path, plan, None, None)
}

fn llama_server_args_with_ram(
    config: &SidecarConfig,
    model_path: &Path,
    plan: Option<&ServerPlan>,
    launch_ctx_size: Option<u32>,
    available_ram_mb: Option<u64>,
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
        launch_ctx_size
            .or(config.ctx_size_override)
            .or_else(|| plan.map(|plan| plan.context))
            .unwrap_or(config.ctx_size)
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

    let tensor_override = config
        .tensor_override
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if let Some(tensor_override) = tensor_override {
        args.extend(["-ot".into(), tensor_override.into()]);
    } else {
        let n_cpu_moe = config
            .cpu_moe_override
            .or_else(|| plan.map(|plan| plan.n_cpu_moe))
            .unwrap_or(0);
        if n_cpu_moe > 0 {
            match config.moe_offload_mode {
                MoeOffloadMode::NCpuMoe => {
                    args.extend(["--n-cpu-moe".into(), n_cpu_moe.to_string()]);
                }
                MoeOffloadMode::TensorOverride => {
                    args.extend(["-ot".into(), "ffn_.*_exps=CPU".into()]);
                }
            }
        }
    }

    if config.flash_attn {
        args.extend(["--flash-attn".into(), "on".into()]);
    }

    if should_prefer_mmap(config, model_path, available_ram_mb) {
        args.extend(["--load-mode".into(), "mmap".into()]);
    }

    if let Some(draft_model) = config
        .draft_model_path
        .as_ref()
        .filter(|path| !path.as_os_str().is_empty())
    {
        args.extend([
            "--model-draft".into(),
            draft_model.to_string_lossy().into_owned(),
        ]);
        if let Some(draft_max) = config.draft_max {
            args.extend(["--spec-draft-n-max".into(), draft_max.to_string()]);
        }
    }

    if config.fit {
        if let Some(plan) = plan {
            args.extend(["--fit".into(), "on".into()]);
            args.extend(["--fit-target".into(), plan.fit_target_mib.to_string()]);
        }
    }

    args
}

fn should_prefer_mmap(
    config: &SidecarConfig,
    model_path: &Path,
    available_ram_mb: Option<u64>,
) -> bool {
    match config.mmap {
        Some(enabled) => enabled,
        None => {
            const MMAP_RAM_MARGIN_MIB: u64 = 1024;
            const BYTES_PER_MIB: u64 = 1024 * 1024;
            let Some(available_ram_mb) = available_ram_mb else {
                return true;
            };
            let model_size_mb = std::fs::metadata(model_path)
                .ok()
                .filter(|metadata| metadata.is_file() && metadata.len() > 0)
                .map(|metadata| {
                    let bytes = metadata.len();
                    bytes / BYTES_PER_MIB + u64::from(bytes % BYTES_PER_MIB != 0)
                })
                .unwrap_or(config.vram_estimate_mb);
            available_ram_mb >= model_size_mb.saturating_add(MMAP_RAM_MARGIN_MIB)
        }
    }
}

fn preflight_enabled(config: &SidecarConfig) -> bool {
    config.memory_preflight
        && !std::env::var("MEAIS_SKIP_MEMORY_PREFLIGHT").is_ok_and(|value| {
            value == "1" || value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("yes")
        })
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
    thinking_capable: bool,
}

impl LlamaSidecar {
    pub fn new(paths: MeaisPaths, mut config: SidecarConfig) -> Self {
        let bare_server = config.binary_path.components().count() == 1
            && matches!(
                config
                    .binary_path
                    .file_name()
                    .and_then(|name| name.to_str()),
                Some("llama-server" | "llama-server.exe")
            );
        if bare_server {
            if let Some(managed) =
                meais_core::llama_server::discover_managed_llama_server(&paths.tools())
            {
                config.binary_path = managed;
            }
        }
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
            thinking_capable: false,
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

    pub fn thinking_capable(&self) -> bool {
        self.thinking_capable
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

        let fallback_vram_mb = self.config.vram_estimate_mb;
        let gguf_probe_path = model_path.clone();
        let (compat_result, vram, gguf_result, ram_result) = tokio::join!(
            probe_llama_server_compatibility(&self.config.binary_path),
            detect_vram_capacity(&self.config),
            tokio::task::spawn_blocking(move || {
                let weight_gb = model_weight_gb(&gguf_probe_path, fallback_vram_mb);
                let fields = read_planner_fields(&gguf_probe_path).unwrap_or_default();
                (weight_gb, fields)
            }),
            tokio::task::spawn_blocking(ram_probe),
        );
        compat_result?;
        let (weight_gb, fields) = gguf_result.unwrap_or_else(|_| {
            (
                model_weight_gb(&model_path, fallback_vram_mb),
                Default::default(),
            )
        });
        let (block_count, expert_count) = block_and_experts_from_fields(&fields);
        self.thinking_capable = model_supports_thinking(
            model_id,
            &model_path.to_string_lossy(),
            architecture_from_fields(&fields),
        );
        let mut plan =
            resolve_server_plan(&self.config, weight_gb, vram, block_count, expert_count);
        let ram = ram_result.unwrap_or_else(|_| ram_probe());
        let available_ram_mb = Some(ram.available_mb).filter(|available| *available > 0);
        let mut launch_ctx_size = None;
        if preflight_enabled(&self.config) {
            let planned_context = self
                .config
                .ctx_size_override
                .or_else(|| plan.as_ref().map(|plan| plan.context))
                .unwrap_or(self.config.ctx_size);
            let model_mib = (weight_gb * 1024.0).round() as u64;
            if let Some(decision) = preflight_memory_with_cache_type(
                model_mib,
                planned_context,
                vram.map(|vram| (vram.free_gb * 1024.0).round() as u64),
                available_ram_mb,
                self.config
                    .cache_type_override
                    .as_deref()
                    .filter(|cache_type| !cache_type.trim().is_empty())
                    .or_else(|| plan.as_ref().map(|plan| plan.cache_type.as_str()))
                    .unwrap_or("q8_0"),
            )? {
                if decision.context < planned_context && self.config.ctx_size_override.is_none() {
                    if let Some(plan) = &mut plan {
                        plan.context = decision.context;
                    } else {
                        launch_ctx_size = Some(decision.context);
                    }
                    tracing::warn!(
                        required_mib = decision.required_mib,
                        available_mib = decision.available_mib,
                        context = decision.context,
                        "reduced chat context to fit the available RAM+VRAM"
                    );
                }
            }
        }
        if let Some(plan) = &mut plan {
            let manual_tensor_override = self
                .config
                .tensor_override
                .as_deref()
                .filter(|value| !value.trim().is_empty());
            let automatic_tensor_override = (manual_tensor_override.is_none()
                && self.config.moe_offload_mode == MoeOffloadMode::TensorOverride
                && self.config.cpu_moe_override.unwrap_or(plan.n_cpu_moe) > 0)
                .then_some("ffn_.*_exps=CPU");
            let tensor_override = manual_tensor_override
                .or(automatic_tensor_override)
                .unwrap_or("");
            let all_experts_on_cpu = tensor_override.contains("exps")
                && tensor_override.to_ascii_lowercase().contains("cpu");
            let cpu_layers = if tensor_override.is_empty() {
                self.config.cpu_moe_override.unwrap_or(plan.n_cpu_moe)
            } else {
                0
            };
            plan.account_moe_ram(
                (weight_gb * 1024.0).round() as u64,
                cpu_layers,
                all_experts_on_cpu,
                available_ram_mb,
                block_count,
            );
        }
        if let Some(plan) = &plan {
            tracing::info!(
                model_id,
                weight_gb,
                ?plan,
                "computed llama-server VRAM plan"
            );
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

        let args = llama_server_args_with_ram(
            &self.config,
            &model_path,
            plan.as_ref(),
            launch_ctx_size,
            available_ram_mb,
        );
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
        self.thinking_capable = false;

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
    use crate::gguf_meta::block_and_experts;
    use meais_core::gpu_lock::GpuLock;

    struct TempHome(PathBuf);

    impl Drop for TempHome {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn default_bare_binary_path_uses_managed_llama_server_when_installed() {
        let home = TempHome(std::env::temp_dir().join(format!(
            "meais-sidecar-managed-test-{}",
            uuid::Uuid::new_v4().simple()
        )));
        std::fs::create_dir_all(&home.0).expect("create temp home");
        let paths = MeaisPaths::from_home(home.0.join("data"));
        let managed_dir = meais_core::llama_server::managed_llama_server_dir(&paths.tools());
        std::fs::create_dir_all(&managed_dir).expect("managed llama dir");
        let managed = managed_dir.join(meais_core::llama_server::llama_server_program());
        std::fs::write(&managed, b"fixture binary").expect("managed binary");

        let sidecar = LlamaSidecar::new(paths.clone(), SidecarConfig::default());
        assert_eq!(sidecar.config.binary_path, managed);

        let custom = PathBuf::from("/custom/llama-server");
        let custom_config = SidecarConfig {
            binary_path: custom.clone(),
            ..SidecarConfig::default()
        };
        let custom_sidecar = LlamaSidecar::new(paths, custom_config);
        assert_eq!(custom_sidecar.config.binary_path, custom);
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

    #[cfg(target_os = "linux")]
    #[test]
    fn glibc_version_probe_classifies_incompatible_and_normal_output() {
        assert_eq!(
            glibc_requirement("/lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found")
                .as_deref(),
            Some("GLIBC_2.38")
        );
        assert_eq!(glibc_requirement("version: 1.0.0\nllama.cpp b11476"), None);
    }

    fn temp_test_dir(prefix: &str) -> TempHome {
        let dir = TempHome(
            std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4().simple())),
        );
        std::fs::create_dir_all(&dir.0).expect("create temp dir");
        dir
    }

    #[tokio::test]
    async fn version_probe_cache_hits_and_invalidates_on_fingerprint_changes() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };
        use std::time::UNIX_EPOCH;

        let dir = temp_test_dir("meais-sidecar-version-cache");
        let binary = dir.0.join("llama-server");
        std::fs::write(&binary, b"binary-v1").expect("write binary");

        async fn check(
            cache: &CompatibilityCache,
            binary: &Path,
            calls: &Arc<AtomicUsize>,
        ) -> Result<()> {
            let calls = Arc::clone(calls);
            cache
                .check_with(binary, move |_| async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    ProbeOutcome::Completed(Ok(()))
                })
                .await
        }

        let cache = CompatibilityCache::default();
        let calls = Arc::new(AtomicUsize::new(0));
        assert!(check(&cache, &binary, &calls).await.is_ok());
        assert!(check(&cache, &binary, &calls).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 1, "unchanged binary is a hit");

        std::fs::write(&binary, b"binary-v1-longer").expect("grow binary");
        assert!(check(&cache, &binary, &calls).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 2, "size change invalidates");

        let file = std::fs::File::options()
            .write(true)
            .open(&binary)
            .expect("open binary");
        file.set_times(
            std::fs::FileTimes::new().set_modified(UNIX_EPOCH + Duration::from_secs(2_000_000_000)),
        )
        .expect("set mtime");
        drop(file);
        assert!(check(&cache, &binary, &calls).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 3, "mtime change invalidates");
        assert!(check(&cache, &binary, &calls).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 3, "new mtime is now cached");

        let moved = dir.0.join("llama-server-copy");
        std::fs::copy(&binary, &moved).expect("copy binary");
        assert!(check(&cache, &moved, &calls).await.is_ok());
        assert_eq!(
            calls.load(Ordering::SeqCst),
            4,
            "different path misses existing entry"
        );
        assert!(check(&cache, &moved, &calls).await.is_ok());
        assert!(check(&cache, &binary, &calls).await.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 4, "both paths now cached");
    }

    #[tokio::test]
    async fn version_probe_cache_reuses_glibc_failure_and_skips_transient_caching() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = temp_test_dir("meais-sidecar-glibc-cache");
        let binary = dir.0.join("llama-server");
        std::fs::write(&binary, b"binary").expect("write binary");
        let cache = CompatibilityCache::default();

        let glibc_calls = AtomicUsize::new(0);
        let glibc_probe = || async {
            glibc_calls.fetch_add(1, Ordering::SeqCst);
            ProbeOutcome::Completed(Err(ChatEngineError::SidecarLifecycle(
                "requires a newer GLIBC (GLIBC_2.99 not found)".into(),
            )))
        };
        let first = cache.check_with(&binary, |_| glibc_probe()).await;
        let second = cache.check_with(&binary, |_| glibc_probe()).await;
        assert_eq!(glibc_calls.load(Ordering::SeqCst), 1);
        assert!(
            matches!(first, Err(ChatEngineError::SidecarLifecycle(ref m)) if m.contains("GLIBC_2.99"))
        );
        assert_eq!(
            first.unwrap_err().to_string(),
            second.unwrap_err().to_string()
        );

        let other_binary = dir.0.join("llama-server-transient");
        std::fs::write(&other_binary, b"binary").expect("write second binary");
        let transient_calls = AtomicUsize::new(0);
        for _ in 0..2 {
            cache
                .check_with(&other_binary, |_| async {
                    transient_calls.fetch_add(1, Ordering::SeqCst);
                    ProbeOutcome::TransientFailure
                })
                .await
                .expect("transient failure still warns and continues");
        }
        assert_eq!(transient_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn independent_startup_probes_run_concurrently() {
        use std::sync::Barrier;

        let barrier = Arc::new(Barrier::new(4));
        let probes = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(
                tokio::task::spawn_blocking({
                    let barrier = Arc::clone(&barrier);
                    move || {
                        barrier.wait();
                        1u32
                    }
                }),
                tokio::task::spawn_blocking({
                    let barrier = Arc::clone(&barrier);
                    move || {
                        barrier.wait();
                        "gpu".to_string()
                    }
                }),
                tokio::task::spawn_blocking({
                    let barrier = Arc::clone(&barrier);
                    move || {
                        barrier.wait();
                        vec![32usize, 0]
                    }
                }),
                tokio::task::spawn_blocking({
                    let barrier = Arc::clone(&barrier);
                    move || {
                        barrier.wait();
                        64_000u64
                    }
                }),
            )
        })
        .await
        .expect("blocking probes must overlap rather than wait sequentially");

        assert_eq!(probes.0.unwrap(), 1);
        assert_eq!(probes.1.as_deref().unwrap(), "gpu");
        assert_eq!(probes.2.as_deref().unwrap(), &[32, 0]);
        assert_eq!(probes.3.unwrap(), 64_000);
    }

    #[test]
    fn preflight_can_be_explicitly_disabled() {
        let config = SidecarConfig {
            memory_preflight: false,
            ..SidecarConfig::default()
        };
        assert!(!preflight_enabled(&config));
    }

    fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.iter()
            .position(|arg| arg == flag)
            .and_then(|index| args.get(index + 1))
            .map(String::as_str)
    }

    #[test]
    fn launch_context_override_does_not_mutate_config() {
        let config = SidecarConfig {
            ctx_size: 16_384,
            ..SidecarConfig::default()
        };
        let args =
            llama_server_args_with_ram(&config, Path::new("model.gguf"), None, Some(4_096), None);
        assert_eq!(flag_value(&args, "--ctx-size"), Some("4096"));
        assert_eq!(config.ctx_size, 16_384);

        let config = SidecarConfig {
            ctx_size_override: Some(16_384),
            ..config
        };
        let args =
            llama_server_args_with_ram(&config, Path::new("model.gguf"), None, Some(4_096), None);
        assert_eq!(flag_value(&args, "--ctx-size"), Some("4096"));
        assert_eq!(config.ctx_size_override, Some(16_384));
    }

    #[test]
    fn eight_gb_older_gpu_uses_flash_q8_and_mmap() {
        let config = SidecarConfig::default();
        let plan = resolve_server_plan(
            &config,
            5.0,
            Some(VramCapacity {
                free_gb: 7.5,
                total_gb: 8.0,
            }),
            32,
            0,
        )
        .expect("plan");
        assert_eq!(plan.vram_tier, crate::vram_plan::VramTier::OlderSmall);

        let args = llama_server_args_with_ram(
            &config,
            Path::new("/models/rtx-2070.gguf"),
            Some(&plan),
            None,
            Some(32 * 1024),
        );
        assert_eq!(flag_value(&args, "--flash-attn"), Some("on"));
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--load-mode"), Some("mmap"));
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
        assert_eq!(plan.vram_tier, crate::vram_plan::VramTier::Primary16);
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
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q8_0"));
        assert_eq!(flag_value(&args, "--load-mode"), Some("mmap"));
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
        assert_eq!(plan.vram_tier, crate::vram_plan::VramTier::Large24);

        let args = llama_server_args(&config, Path::new("/models/model.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--n-gpu-layers"), Some("999"));
        assert_eq!(flag_value(&args, "--ctx-size"), Some("16384"));
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("f16"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("f16"));
        assert_eq!(flag_value(&args, "--batch-size"), Some("2048"));
        assert_eq!(flag_value(&args, "--ubatch-size"), Some("512"));
        assert_eq!(flag_value(&args, "--flash-attn"), Some("on"));
        assert_eq!(flag_value(&args, "--load-mode"), Some("mmap"));
        assert_eq!(flag_value(&args, "--parallel"), Some("1"));
        assert!(!args.iter().any(|arg| arg == "--n-cpu-moe"));
    }

    #[test]
    fn twenty_four_gb_cache_override_takes_precedence() {
        let config = SidecarConfig {
            cache_type_override: Some("q4_0".into()),
            ..SidecarConfig::default()
        };
        let plan = resolve_server_plan(
            &config,
            8.0,
            Some(VramCapacity {
                free_gb: 23.0,
                total_gb: 24.0,
            }),
            32,
            0,
        )
        .expect("plan");
        let args = llama_server_args(&config, Path::new("model.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--cache-type-k"), Some("q4_0"));
        assert_eq!(flag_value(&args, "--cache-type-v"), Some("q4_0"));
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
        assert_eq!(plan.n_cpu_moe, 22);
        let args = llama_server_args(&config, Path::new("moe.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--n-cpu-moe"), Some("22"));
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
    fn moe_tensor_override_mode_uses_cpu_expert_pattern() {
        let mut config = SidecarConfig {
            moe_offload_mode: MoeOffloadMode::TensorOverride,
            ..SidecarConfig::default()
        };
        let plan = resolve_server_plan(
            &config,
            20.0,
            Some(VramCapacity {
                free_gb: 14.5,
                total_gb: 16.0,
            }),
            48,
            8,
        )
        .expect("plan");

        let args = llama_server_args(&config, Path::new("moe.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "-ot"), Some("ffn_.*_exps=CPU"));
        assert!(!args.iter().any(|arg| arg == "--n-cpu-moe"));

        config.tensor_override = Some("custom_.*=CPU".into());
        let args = llama_server_args(&config, Path::new("moe.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "-ot"), Some("custom_.*=CPU"));
        assert_eq!(args.iter().filter(|arg| *arg == "-ot").count(), 1);
        assert!(!args.iter().any(|arg| arg == "--n-cpu-moe"));
    }

    #[test]
    fn speculative_draft_uses_b11476_flag_names() {
        let mut config = SidecarConfig {
            draft_model_path: Some(PathBuf::from("/models/draft.gguf")),
            draft_max: Some(5),
            ..SidecarConfig::default()
        };
        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert_eq!(
            flag_value(&args, "--model-draft"),
            Some("/models/draft.gguf")
        );
        assert_eq!(flag_value(&args, "--spec-draft-n-max"), Some("5"));
        assert!(!args.iter().any(|arg| arg == "--draft-max"));

        config.draft_model_path = None;
        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert!(!args.iter().any(|arg| arg == "--spec-draft-n-max"));
        assert!(!args.iter().any(|arg| arg == "--draft-max"));
    }

    #[test]
    fn fit_is_opt_in_and_requires_a_gpu_plan() {
        let mut config = SidecarConfig::default();
        let plan = resolve_server_plan(
            &config,
            8.0,
            Some(VramCapacity {
                free_gb: 14.5,
                total_gb: 16.0,
            }),
            32,
            0,
        )
        .expect("plan");
        let args = llama_server_args(&config, Path::new("model.gguf"), Some(&plan));
        assert!(!args.iter().any(|arg| arg == "--fit"));
        assert!(!args.iter().any(|arg| arg == "--fit-target"));

        config.fit = true;
        let args = llama_server_args(&config, Path::new("model.gguf"), Some(&plan));
        assert_eq!(flag_value(&args, "--fit"), Some("on"));
        assert_eq!(
            flag_value(&args, "--fit-target"),
            Some(plan.fit_target_mib.to_string().as_str())
        );

        let args = llama_server_args(&config, Path::new("model.gguf"), None);
        assert!(!args.iter().any(|arg| arg == "--fit"));
        assert!(!args.iter().any(|arg| arg == "--fit-target"));
    }

    #[test]
    fn auto_mmap_skips_critically_tight_ram_without_dio() {
        let mut config = SidecarConfig {
            vram_estimate_mb: 8192,
            ..SidecarConfig::default()
        };
        let model = Path::new("model.gguf");
        let args = llama_server_args_with_ram(&config, model, None, None, Some(9000));
        assert!(!args.iter().any(|arg| arg == "--load-mode"));
        assert!(!args.iter().any(|arg| arg == "dio"));

        let args = llama_server_args_with_ram(&config, model, None, None, Some(9216));
        assert_eq!(flag_value(&args, "--load-mode"), Some("mmap"));

        config.mmap = Some(false);
        let args = llama_server_args_with_ram(&config, model, None, None, Some(64 * 1024));
        assert!(!args.iter().any(|arg| arg == "--load-mode"));
        assert!(!args.iter().any(|arg| arg == "dio"));
    }

    #[test]
    fn cpu_only_fallback_keeps_args_valid() {
        let config = SidecarConfig {
            fit: true,
            ..SidecarConfig::default()
        };
        let args = llama_server_args_with_ram(
            &config,
            Path::new("model.gguf"),
            None,
            None,
            Some(64 * 1024),
        );
        assert_eq!(flag_value(&args, "--n-gpu-layers"), Some("99"));
        assert_eq!(flag_value(&args, "--load-mode"), Some("mmap"));
        assert!(!args.iter().any(|arg| arg == "--fit"));
        assert!(!args.iter().any(|arg| arg == "--n-cpu-moe"));
        assert!(!args.iter().any(|arg| arg == "-ot"));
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
