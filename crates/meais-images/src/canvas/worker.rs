use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use meais_core::gpu_lock::{GpuLock, GpuLockMetadata};
use meais_core::worker::{
    WorkerEnvelope, WorkerEvent, WorkerExitCode, WorkerLog, WorkerLogLevel, WorkerMessage,
    WorkerProgress, WorkerRequest, WorkerSpec, WorkerSupervisor,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc, Mutex};
use uuid::Uuid;

use crate::canvas::spec::{CanvasJobSpec, GenerationMode, OutputFormat};
use crate::policy::{ensure_image_allowed, AdultContext, AgeEstimator};
use crate::sd_cpp::{run_sd_cpp_cancellable, SdCppPlan};
use crate::{CancellationToken, ImagesError, Result};

pub const CANVAS_OPERATION: &str = "forgecraft.canvas.generate";
pub const IMAGE_BACKEND_ENV: &str = "MEAIS_IMAGE_BACKEND";

// A process-wide failure cache also serializes concurrent provisioning.
static SD_CLI_PROVISION_FAILED: OnceLock<Mutex<bool>> = OnceLock::new();

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageBackend {
    SdCpp {
        binary: PathBuf,
        model_path: PathBuf,
    },
    Python,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasProgressEvent {
    pub job_id: Uuid,
    pub request_id: Uuid,
    pub fraction: f32,
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl CanvasProgressEvent {
    fn from_worker(job_id: Uuid, request_id: Uuid, progress: WorkerProgress) -> Self {
        Self {
            job_id,
            request_id,
            fraction: progress.fraction.clamp(0.0, 1.0),
            stage: progress.stage.unwrap_or_else(|| "generating".into()),
            message: progress.message,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasJobResult {
    pub job_id: Uuid,
    pub request_id: Uuid,
    pub output: Value,
    pub artifacts: Vec<PathBuf>,
}

struct SdCppRun {
    request_id: Uuid,
    binary: PathBuf,
    model_path: PathBuf,
    progress: Option<mpsc::UnboundedSender<CanvasProgressEvent>>,
}

pub struct CanvasWorkerBridge {
    supervisor: WorkerSupervisor,
    model_id: String,
    gpu_lock: GpuLock,
    vram_mb: u64,
    gpu_lock_timeout: Duration,
    gpu_priority: i32,
    age_estimator: Arc<dyn AgeEstimator>,
}

impl fmt::Debug for CanvasWorkerBridge {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CanvasWorkerBridge")
            .field("model_id", &self.model_id)
            .finish_non_exhaustive()
    }
}

impl CanvasWorkerBridge {
    pub fn new(
        mut spec: WorkerSpec,
        model_id: impl Into<String>,
        gpu_lock: GpuLock,
        age_estimator: Arc<dyn AgeEstimator>,
    ) -> Self {
        let model_id = model_id.into();
        spec.app = "meais-chat".into();
        spec.tab = "images/canvas".into();
        spec.model_id = Some(model_id.clone());
        spec.requires_gpu = true;
        if spec.vram_mb == 0 {
            spec.vram_mb = 12_288;
        }
        if spec.kill_timeout == Duration::ZERO {
            spec.kill_timeout = Duration::from_secs(5);
        }
        Self {
            supervisor: WorkerSupervisor::new(spec.clone()).with_gpu_lock(gpu_lock.clone()),
            model_id,
            gpu_lock,
            vram_mb: spec.vram_mb,
            gpu_lock_timeout: spec.gpu_lock_timeout,
            gpu_priority: spec.gpu_priority,
            age_estimator,
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn worker_request(&self, job: &CanvasJobSpec) -> Result<WorkerRequest> {
        job.validate()?;
        let expanded = job.with_expanded_lora_aliases();
        let mut input = serde_json::to_value(&expanded)?;
        let mut parameters = expanded.parameters.clone();
        let explicit_output_path = parameters
            .get("output_path")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty());
        if !explicit_output_path {
            let configured = ["output_directory", "output_dir"]
                .into_iter()
                .find_map(|key| parameters.get(key).and_then(Value::as_str))
                .filter(|value| !value.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(default_output_directory);
            let resolved = absolute_path(configured).to_string_lossy().into_owned();
            parameters.insert("output_directory".into(), Value::String(resolved.clone()));
            if let Some(object) = input.as_object_mut() {
                object.insert("output_directory".into(), Value::String(resolved));
            }
        }
        Ok(WorkerRequest {
            operation: CANVAS_OPERATION.into(),
            model_id: Some(self.model_id.clone()),
            input,
            parameters,
        })
    }

    pub async fn run_job(
        &self,
        job: &CanvasJobSpec,
        progress: Option<mpsc::UnboundedSender<CanvasProgressEvent>>,
        cancellation: CancellationToken,
    ) -> Result<CanvasJobResult> {
        if cancellation.is_cancelled() {
            return Err(ImagesError::Cancelled);
        }
        self.check_job_inputs(job)?;
        let request = self.worker_request(job)?;
        let envelope = WorkerEnvelope::request(request);
        let request_id = envelope.request_id;
        let forced_python = std::env::var(IMAGE_BACKEND_ENV)
            .is_ok_and(|value| value.eq_ignore_ascii_case("python"));
        if !forced_python {
            let paths = meais_core::MeaisPaths::resolve().ok();
            let tools = paths.as_ref().map(|paths| paths.tools());
            let models_dir = paths.as_ref().map(|paths| paths.models());
            if let Some(model_path) = sd_cpp_model_for_job(job, models_dir) {
                let binary = crate::sd_cpp::detect_sd_cli_at(None, tools.as_deref());
                let binary = match binary {
                    Some(binary) => Some(binary),
                    None => match tools {
                        Some(tools) => provision_sd_cli(tools, cancellation.clone()).await?,
                        None => {
                            tracing::warn!(
                                target: "meais_images::canvas",
                                "sd-cli is unavailable and MEAIS paths could not be resolved; using the Python worker"
                            );
                            None
                        }
                    },
                };
                if let Some(binary) = binary {
                    let WorkerMessage::Request(request) = &envelope.message else {
                        unreachable!("worker request envelope contains a request");
                    };
                    let run = SdCppRun {
                        request_id,
                        binary,
                        model_path,
                        progress: progress.clone(),
                    };
                    match self
                        .run_sd_cpp_generation(job, &request.parameters, &run, cancellation.clone())
                        .await
                    {
                        Ok(result) => {
                            self.check_images(job.adult_context, &result.artifacts)?;
                            return Ok(result);
                        }
                        Err(ImagesError::Cancelled) => return Err(ImagesError::Cancelled),
                        Err(error) => {
                            tracing::warn!(
                                target: "meais_images::canvas",
                                error = %error,
                                "sd-cli generation failed; falling back to the Python worker"
                            );
                        }
                    }
                }
            }
        }

        let mut handle = self.supervisor.spawn(envelope).await?;
        let mut result = None;

        loop {
            let event = tokio::select! {
                _ = cancellation.cancelled() => {
                    let _ = handle.cancel_and_wait().await?;
                    return Err(ImagesError::Cancelled);
                }
                event = handle.recv() => event,
            };
            match event {
                Some(WorkerEvent::Message(envelope)) => match envelope.message {
                    WorkerMessage::Progress(worker_progress) => {
                        send_progress(
                            &progress,
                            CanvasProgressEvent::from_worker(job.id, request_id, worker_progress),
                        );
                    }
                    WorkerMessage::Log(log) => emit_log(log),
                    WorkerMessage::Result(worker_result) => {
                        result = Some((worker_result.output, worker_result.artifacts));
                    }
                    WorkerMessage::Error(error) => {
                        return Err(ImagesError::Worker(format!(
                            "{}: {}",
                            error.code, error.message
                        )));
                    }
                    WorkerMessage::Cancel(cancel) => {
                        return Err(ImagesError::Worker(
                            cancel
                                .reason
                                .unwrap_or_else(|| "the worker cancelled the request".into()),
                        ));
                    }
                    WorkerMessage::Request(_) => {
                        return Err(ImagesError::Worker(
                            "the worker emitted an unexpected request".into(),
                        ));
                    }
                },
                Some(WorkerEvent::Exited(code)) => match code {
                    WorkerExitCode::Ok => {
                        let (output, artifacts) = result.ok_or_else(|| {
                            ImagesError::Worker("the worker exited without a result".into())
                        })?;
                        if artifacts.is_empty() {
                            return Err(ImagesError::Worker(
                                "the Canvas worker returned no image artifacts".into(),
                            ));
                        }
                        self.check_images(job.adult_context, &artifacts)?;
                        return Ok(CanvasJobResult {
                            job_id: job.id,
                            request_id,
                            output,
                            artifacts,
                        });
                    }
                    WorkerExitCode::Cancelled => return Err(ImagesError::Cancelled),
                    code => {
                        return Err(ImagesError::Worker(format!(
                            "the worker exited with code {}",
                            code.code()
                        )));
                    }
                },
                None => {
                    return Err(ImagesError::Worker(
                        "the worker event stream ended unexpectedly".into(),
                    ));
                }
            }
        }
    }

    async fn run_sd_cpp_generation(
        &self,
        job: &CanvasJobSpec,
        parameters: &std::collections::BTreeMap<String, Value>,
        run: &SdCppRun,
        cancellation: CancellationToken,
    ) -> Result<CanvasJobResult> {
        let SdCppRun {
            request_id,
            binary,
            model_path,
            progress,
        } = run;
        let output_path = sd_cpp_output_path(job, parameters);
        let output_format = sd_cpp_output_format(job, parameters);
        let temporary_png =
            (output_format != OutputFormat::Png).then(|| TemporaryPng::new(&output_path));
        let process_output_path = temporary_png
            .as_ref()
            .map(|temporary| temporary.path.clone())
            .unwrap_or_else(|| output_path.clone());
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| {
                ImagesError::io(format!("creating {}", parent.display()), error)
            })?;
        }
        let vram_mb = sd_cpp_vram_mb(job, self.vram_mb);
        let expanded = job.with_expanded_lora_aliases();
        let plan = build_sd_cpp_plan(&expanded, model_path.clone(), process_output_path, vram_mb);
        let gpu_guard = tokio::select! {
            _ = cancellation.cancelled() => return Err(ImagesError::Cancelled),
            guard = self.gpu_lock.acquire(
                GpuLockMetadata::new(
                    "meais-chat",
                    "images/canvas",
                    self.model_id.clone(),
                    self.vram_mb,
                    self.gpu_priority,
                ),
                self.gpu_lock_timeout,
            ) => guard?,
        };
        let _gpu_guard = gpu_guard;
        if cancellation.is_cancelled() {
            return Err(ImagesError::Cancelled);
        }
        send_progress(
            progress,
            CanvasProgressEvent {
                job_id: job.id,
                request_id: *request_id,
                fraction: 0.05,
                stage: "generating".into(),
                message: Some(format!("sd-cli: {}", binary.display())),
            },
        );
        let process_output_path = plan.output_path.clone();
        run_sd_cpp_cancellable(Some(binary.to_path_buf()), plan, cancellation.clone()).await?;
        if cancellation.is_cancelled() {
            return Err(ImagesError::Cancelled);
        }
        if !process_output_path.is_file() {
            return Err(ImagesError::Worker(format!(
                "sd-cli succeeded without writing {}",
                process_output_path.display()
            )));
        }
        if let Some(temporary) = temporary_png {
            let output_path = output_path.clone();
            let format = output_format;
            tokio::task::spawn_blocking(move || {
                convert_sd_cli_output(&temporary.path, &output_path, format)
            })
            .await
            .map_err(|error| {
                ImagesError::Worker(format!("sd-cli image conversion failed: {error}"))
            })??;
        }
        if !output_path.is_file() {
            return Err(ImagesError::Worker(format!(
                "sd-cli output is missing after conversion: {}",
                output_path.display()
            )));
        }
        send_progress(
            progress,
            CanvasProgressEvent {
                job_id: job.id,
                request_id: *request_id,
                fraction: 1.0,
                stage: "complete".into(),
                message: None,
            },
        );
        Ok(CanvasJobResult {
            job_id: job.id,
            request_id: *request_id,
            output: json!({
                "job_id": job.id,
                "output_path": output_path,
                "width": job.width,
                "height": job.height,
                "seed": job.seed,
                "fallback_mode": "sd_cpp",
                "runtime": "sd_cpp",
                "provider": "sd-cli",
                "model_id": job.base_model_id,
            }),
            artifacts: vec![output_path],
        })
    }

    fn check_job_inputs(&self, job: &CanvasJobSpec) -> Result<()> {
        job.validate()?;
        if !job.adult_context.is_sexual() {
            return Ok(());
        }
        for path in [job.source_image.as_deref(), job.mask_image.as_deref()]
            .into_iter()
            .flatten()
        {
            ensure_image_allowed(job.adult_context, path, self.age_estimator.as_ref(), None)?;
        }
        Ok(())
    }

    fn check_images(&self, context: AdultContext, paths: &[PathBuf]) -> Result<()> {
        if !context.is_sexual() {
            return Ok(());
        }
        for path in paths {
            ensure_image_allowed(context, path, self.age_estimator.as_ref(), None)?;
        }
        Ok(())
    }
}

struct TemporaryPng {
    path: PathBuf,
}

impl TemporaryPng {
    fn new(final_path: &Path) -> Self {
        let path = final_path.with_extension("sd-cli.png");
        Self {
            path: if path.exists() {
                final_path.with_extension(format!("sd-cli-{}.png", Uuid::new_v4()))
            } else {
                path
            },
        }
    }
}

impl Drop for TemporaryPng {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_file(&self.path) {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(
                    target: "meais_images::canvas",
                    path = %self.path.display(),
                    %error,
                    "could not remove temporary sd-cli PNG"
                );
            }
        }
    }
}

fn convert_sd_cli_output(source: &Path, destination: &Path, format: OutputFormat) -> Result<()> {
    let image_format = match format {
        OutputFormat::Webp => image::ImageFormat::WebP,
        OutputFormat::Jpeg => image::ImageFormat::Jpeg,
        _ => {
            return Err(ImagesError::Worker(format!(
                "sd-cli cannot produce {} directly or through PNG conversion",
                format.extension()
            )));
        }
    };
    let image = image::open(source)?;
    if format == OutputFormat::Jpeg {
        image
            .to_rgb8()
            .save_with_format(destination, image_format)?;
    } else {
        image.save_with_format(destination, image_format)?;
    }
    Ok(())
}

async fn provision_sd_cli(
    tools: PathBuf,
    cancellation: CancellationToken,
) -> Result<Option<PathBuf>> {
    let failed = SD_CLI_PROVISION_FAILED.get_or_init(|| Mutex::new(false));
    let download_cancellation = cancellation.clone();
    provision_sd_cli_with(failed, &cancellation, move || async move {
        meais_core::sd_cli::ensure_sd_cli(
            tools.clone(),
            meais_core::sd_cli::SdCliBackend::Vulkan,
            download_cancellation.cancelled(),
        )
        .await?;
        crate::sd_cpp::detect_sd_cli_at(None, Some(&tools)).ok_or_else(|| {
            meais_core::MeaisError::Download(
                "sd-cli provisioning completed but detection still found no executable".into(),
            )
        })
    })
    .await
}

async fn provision_sd_cli_with<F, Fut, E>(
    failed: &Mutex<bool>,
    cancellation: &CancellationToken,
    provision: F,
) -> Result<Option<PathBuf>>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = std::result::Result<PathBuf, E>>,
    E: std::fmt::Display,
{
    let mut failed = tokio::select! {
        _ = cancellation.cancelled() => return Err(ImagesError::Cancelled),
        failed = failed.lock() => failed,
    };
    if *failed {
        return Ok(None);
    }
    let result = tokio::select! {
        biased;
        _ = cancellation.cancelled() => return Err(ImagesError::Cancelled),
        result = provision() => result,
    };
    match result {
        Ok(binary) => Ok(Some(binary)),
        Err(error) => {
            *failed = true;
            tracing::warn!(
                target: "meais_images::canvas",
                %error,
                "automatic sd-cli provisioning failed; using the Python worker for this process"
            );
            Ok(None)
        }
    }
}

/// Select sd-cli only for an unambiguous local diffusion GGUF and a supported
/// text-to-image job. Provisioning is deliberately not part of this pure policy check.
pub fn select_image_backend(
    job: &CanvasJobSpec,
    sd_cli: Option<PathBuf>,
    models_dir: Option<&Path>,
) -> ImageBackend {
    let Some(binary) = sd_cli.filter(|path| path.is_file()) else {
        return ImageBackend::Python;
    };
    let Some(model_path) = sd_cpp_model_for_job(job, models_dir) else {
        return ImageBackend::Python;
    };
    ImageBackend::SdCpp { binary, model_path }
}

/// Resolve a GGUF without requiring sd-cli to already be installed. This is
/// used to decide whether on-demand provisioning is necessary.
fn sd_cpp_model_for_job(job: &CanvasJobSpec, models_dir: Option<&Path>) -> Option<PathBuf> {
    if job.mode != GenerationMode::TextToImage
        || job.source_image.is_some()
        || job.mask_image.is_some()
        || job.region_refine.is_some()
        || job.restyle_strength_percent.is_some()
        || job.outpaint_target_size.is_some()
        || job.metadata
        || !matches!(
            job.output_format,
            OutputFormat::Png | OutputFormat::Webp | OutputFormat::Jpeg
        )
        || !job.loras.is_empty()
        || job.base_lora_path.is_some()
    {
        return None;
    }
    if let Some(mode) = job.parameters.get("mode").and_then(Value::as_str) {
        if !matches!(mode, "text_to_image" | "text2img") {
            return None;
        }
    }
    if [
        "source_image",
        "mask_image",
        "region_refine",
        "region_mask",
        "outpaint",
        "outpaint_target_size",
    ]
    .into_iter()
    .any(|key| {
        job.parameters
            .get(key)
            .is_some_and(|value| !value.is_null())
    }) {
        return None;
    }
    if job
        .parameters
        .get("restyle_strength_percent")
        .and_then(Value::as_f64)
        .is_some_and(|value| value != 0.0)
    {
        return None;
    }
    if let Some(output) = job.parameters.get("output_path").and_then(Value::as_str) {
        if !output.trim().is_empty()
            && !Path::new(output)
                .extension()
                .and_then(|extension| extension.to_str())
                .is_none_or(supported_sd_cli_extension)
        {
            return None;
        }
    }
    resolve_gguf_checkpoint(job, models_dir)
}

fn supported_sd_cli_extension(extension: &str) -> bool {
    ["png", "webp", "jpg", "jpeg"]
        .into_iter()
        .any(|supported| extension.eq_ignore_ascii_case(supported))
}

fn resolve_gguf_checkpoint(job: &CanvasJobSpec, models_dir: Option<&Path>) -> Option<PathBuf> {
    for key in ["model_path", "checkpoint_path", "gguf_path"] {
        if let Some(path) = job
            .parameters
            .get(key)
            .and_then(Value::as_str)
            .filter(|value| is_gguf_name(value))
            .map(PathBuf::from)
            .filter(|path| path.is_file())
        {
            return Some(path);
        }
    }
    if is_gguf_name(&job.base_model_id) {
        let path = PathBuf::from(&job.base_model_id);
        if path.is_file() {
            return Some(path);
        }
        if let Some(models_dir) = models_dir {
            if let Some(file_name) = path.file_name() {
                let managed = models_dir.join(file_name);
                if managed.is_file() && is_diffusion_gguf(&managed) {
                    return Some(managed);
                }
            }
        }
    }
    let models_dir = models_dir?;
    let adjacent = models_dir.join(format!("{}.gguf", job.base_model_id));
    if adjacent.is_file() && is_diffusion_gguf(&adjacent) {
        return Some(adjacent);
    }
    let directory = models_dir.join(&job.base_model_id);
    let mut candidates = std::fs::read_dir(directory)
        .ok()?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && is_gguf_path(path) && is_diffusion_gguf(path))
        .collect::<Vec<_>>();
    candidates.sort();
    (candidates.len() == 1).then(|| candidates.remove(0))
}

fn is_gguf_name(value: &str) -> bool {
    value.to_ascii_lowercase().ends_with(".gguf")
}

fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

fn is_diffusion_gguf(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    ![
        "ae.",
        "vae",
        "qwen",
        "t5",
        "clip",
        "llm",
        "text_encoder",
        "text-encoder",
    ]
    .into_iter()
    .any(|excluded| name.contains(excluded))
}

fn sd_cpp_output_path(
    job: &CanvasJobSpec,
    parameters: &std::collections::BTreeMap<String, Value>,
) -> PathBuf {
    if let Some(path) = parameters
        .get("output_path")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
    {
        return PathBuf::from(path);
    }
    let directory = ["output_directory", "output_dir"]
        .into_iter()
        .find_map(|key| parameters.get(key).and_then(Value::as_str))
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_output_directory);
    job.output_path(absolute_path(directory))
}

fn sd_cpp_output_format(
    job: &CanvasJobSpec,
    parameters: &std::collections::BTreeMap<String, Value>,
) -> OutputFormat {
    let explicit = parameters
        .get("output_path")
        .and_then(Value::as_str)
        .and_then(|path| Path::new(path).extension())
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();
    if explicit.eq_ignore_ascii_case("png") {
        OutputFormat::Png
    } else if explicit.eq_ignore_ascii_case("jpg") || explicit.eq_ignore_ascii_case("jpeg") {
        OutputFormat::Jpeg
    } else if explicit.eq_ignore_ascii_case("webp") {
        OutputFormat::Webp
    } else {
        job.output_format
    }
}

fn sd_cpp_vram_mb(job: &CanvasJobSpec, default_vram_mb: u64) -> u32 {
    let override_mb = ["vram_mb", "vram_override_mb"]
        .into_iter()
        .find_map(|key| job.parameters.get(key).and_then(Value::as_u64));
    let probed_mb = meais_core::hardware::gpu_probe()
        .ok()
        .and_then(|gpus| gpus.into_iter().map(|gpu| gpu.total_vram_mb).max());
    u32::try_from(override_mb.or(probed_mb).unwrap_or(default_vram_mb)).unwrap_or(u32::MAX)
}

fn build_sd_cpp_plan(
    job: &CanvasJobSpec,
    model_path: PathBuf,
    output_path: PathBuf,
    vram_mb: u32,
) -> SdCppPlan {
    let mut prompt = job.prompt.clone();
    let mut lora_dir = None;
    if let Some(lora_path) = &job.lora_path {
        lora_dir = Some(
            lora_path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf(),
        );
        let stem = lora_path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_default();
        let scale = job.lora_scale.unwrap_or(1.0);
        let existing_prefix = format!("<lora:{stem}:");
        if !stem.is_empty()
            && !prompt
                .to_ascii_lowercase()
                .contains(&existing_prefix.to_ascii_lowercase())
        {
            prompt.push_str(&format!(" <lora:{stem}:{scale}>"));
        }
    }
    SdCppPlan {
        vram_mb,
        model_path,
        prompt,
        negative_prompt: job.negative_prompt.clone(),
        width: job.width,
        height: job.height,
        steps: job.sampler.steps,
        cfg_scale: job.sampler.guidance_scale,
        // sd-cli reserves negative seed values. Keep the familiar nonnegative
        // range deterministic for every u64 seed generated by Canvas.
        seed: i64::try_from(job.seed & (i64::MAX as u64)).expect("masked seed fits i64"),
        lora_dir,
        output_path,
    }
}

fn default_output_directory() -> PathBuf {
    meais_core::MeaisPaths::resolve()
        .map(|paths| paths.home().join("outputs").join("images"))
        .map(absolute_path)
        .unwrap_or_else(|_| absolute_path(PathBuf::from("outputs").join("images")))
}

fn absolute_path(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(&path))
            .unwrap_or(path)
    }
}

fn send_progress(
    sender: &Option<mpsc::UnboundedSender<CanvasProgressEvent>>,
    progress: CanvasProgressEvent,
) {
    if let Some(sender) = sender {
        let _ = sender.send(progress);
    }
}

fn emit_log(log: WorkerLog) {
    match log.level {
        WorkerLogLevel::Trace => tracing::trace!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Debug => tracing::debug!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Info => tracing::info!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Warn => tracing::warn!(target: "meais_images::canvas", "{}", log.message),
        WorkerLogLevel::Error => tracing::error!(target: "meais_images::canvas", "{}", log.message),
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use meais_core::gpu_lock::GpuLock;
    use meais_core::worker::{WorkerProgress, WorkerSpec};
    use uuid::Uuid;

    use super::{
        build_sd_cpp_plan, convert_sd_cli_output, provision_sd_cli_with, select_image_backend,
        CanvasProgressEvent, CanvasWorkerBridge, ImageBackend, TemporaryPng, CANVAS_OPERATION,
    };
    use crate::canvas::spec::{CanvasJobSpec, GenerationMode, ImageSize, OutputFormat};
    use crate::policy::{AdultContext, AgeEstimator, ImageAgeAssessment};
    use crate::Result;

    struct FixedAgeEstimator(f32);

    impl AgeEstimator for FixedAgeEstimator {
        fn assess_image(&self, _image_path: &Path) -> Result<ImageAgeAssessment> {
            Ok(ImageAgeAssessment::person(self.0, 0.95))
        }
    }

    fn bridge(age: f32) -> CanvasWorkerBridge {
        CanvasWorkerBridge::new(
            WorkerSpec::new("canvas-worker"),
            "z-image-turbo-fp8",
            GpuLock::new("unused-gpu.lock"),
            Arc::new(FixedAgeEstimator(age)),
        )
    }

    #[test]
    fn worker_request_uses_the_json_lines_contract() {
        let job = CanvasJobSpec::new("a portrait");
        let request = bridge(30.0).worker_request(&job).expect("worker request");
        assert_eq!(request.operation, CANVAS_OPERATION);
        assert_eq!(request.model_id.as_deref(), Some("z-image-turbo-fp8"));
        assert_eq!(request.input["seed"].as_u64(), Some(job.seed));
        assert_eq!(request.input["nsfw_enabled"].as_bool(), Some(false));

        let mut nsfw_job = CanvasJobSpec::new("an unrestricted portrait");
        nsfw_job.nsfw_enabled = true;
        let request = bridge(30.0)
            .worker_request(&nsfw_job)
            .expect("NSFW worker request");
        assert_eq!(request.input["nsfw_enabled"].as_bool(), Some(true));
    }

    #[test]
    fn outbound_worker_prompt_expands_aliases_without_mutating_the_editor() {
        use crate::canvas::spec::LoraStackEntry;
        let mut job = CanvasJobSpec::new("Portrait @anna, me@anna.com");
        job.loras = vec![LoraStackEntry {
            model_id: "anna-model".into(),
            strength: 1.0,
            trigger_word: Some("ann4".into()),
            alias: "anna".into(),
            ..LoraStackEntry::new("anna-model", 1.0)
        }];
        let request = bridge(30.0).worker_request(&job).expect("worker request");
        assert_eq!(request.input["prompt"], "Portrait ann4, me@anna.com");
        assert_eq!(job.prompt, "Portrait @anna, me@anna.com");
        let expanded = job.with_expanded_lora_aliases();
        let plan = build_sd_cpp_plan(
            &expanded,
            PathBuf::from("z-image.gguf"),
            PathBuf::from("out.png"),
            1024,
        );
        assert_eq!(plan.prompt, "Portrait ann4, me@anna.com");
    }

    #[test]
    fn unified_vram_tiers_produce_optimized_worker_precision_and_offload() {
        use meais_core::automode::{
            classify_hardware, generation_preset, HardwareTier, BF16_RAM_MIN_MB, TURBO_16GB_MODEL,
            TURBO_BF16_MODEL, VRAM_16_GIB_MB, VRAM_24_MIN_MB,
        };
        use meais_core::setup::{recommend_for_vram, VramTier};

        for (vram_mb, ram_mb, budget_gib, expected_tier) in [
            (12 * 1024, 32 * 1024, 12.0, VramTier::Below16),
            (VRAM_16_GIB_MB, 64 * 1024, 16.0, VramTier::From16To23),
            (VRAM_24_MIN_MB - 1, 64 * 1024, 22.0, VramTier::From16To23),
            (
                VRAM_24_MIN_MB,
                BF16_RAM_MIN_MB - 1,
                22.5,
                VramTier::AtLeast24,
            ),
            (24 * 1024, BF16_RAM_MIN_MB, 24.0, VramTier::AtLeast24),
        ] {
            let recommendation = recommend_for_vram(vram_mb, ram_mb);
            assert_eq!(recommendation.tier, expected_tier);
            let hw_tier = classify_hardware(vram_mb, ram_mb);
            let automatic = generation_preset(hw_tier, budget_gib, ram_mb as f64 / 1024.0, &[]);
            assert_eq!(recommendation.image_model_id, automatic.model_id);
            assert_eq!(recommendation.image_precision, automatic.precision);
            assert!(!matches!(
                recommendation.image_precision.as_str(),
                "fp32" | "float32"
            ));

            let mut job = CanvasJobSpec::new("a portrait");
            job.base_model_id = recommendation.image_model_id.clone();
            job.parameters.insert(
                "precision".into(),
                serde_json::Value::String(recommendation.image_precision.clone()),
            );
            job.parameters.insert(
                "cpu_offload".into(),
                serde_json::Value::Bool(recommendation.cpu_offload),
            );
            let request = bridge(30.0).worker_request(&job).expect("worker request");
            assert_eq!(
                request.parameters["precision"].as_str(),
                Some(recommendation.image_precision.as_str())
            );
            assert_eq!(
                request.parameters["cpu_offload"].as_bool(),
                Some(recommendation.cpu_offload)
            );
        }

        let sixteen = recommend_for_vram(VRAM_16_GIB_MB, 64 * 1024);
        assert_eq!(sixteen.image_model_id, TURBO_16GB_MODEL);
        assert_eq!(sixteen.image_precision, "fp8");
        assert!(!sixteen.cpu_offload);
        assert_eq!(
            classify_hardware(VRAM_16_GIB_MB, 64 * 1024),
            HardwareTier::Vram16
        );
        let twenty_four_bf16 = recommend_for_vram(24 * 1024, BF16_RAM_MIN_MB);
        assert_eq!(twenty_four_bf16.image_model_id, TURBO_BF16_MODEL);
        assert_eq!(twenty_four_bf16.image_precision, "bf16");
        let twenty_four_fp8 = recommend_for_vram(24 * 1024, BF16_RAM_MIN_MB - 1);
        assert_eq!(twenty_four_fp8.image_model_id, TURBO_16GB_MODEL);
        assert_eq!(twenty_four_fp8.image_precision, "fp8");
    }

    #[test]
    fn canvas_worker_request_uses_absolute_output_directories() {
        let mut job = CanvasJobSpec::new("a portrait");
        let default_request = bridge(30.0).worker_request(&job).expect("worker request");
        let default_dir = default_request.parameters["output_directory"]
            .as_str()
            .expect("default output directory");
        assert!(PathBuf::from(default_dir).is_absolute());
        assert_eq!(
            default_request.input["output_directory"].as_str(),
            Some(default_dir)
        );
        assert_eq!(
            default_request.input["output_format"].as_str(),
            Some("webp")
        );

        job.parameters.insert(
            "output_directory".into(),
            serde_json::Value::String("relative/canvas-out".into()),
        );
        let request = bridge(30.0).worker_request(&job).expect("worker request");
        let directory = request.parameters["output_directory"]
            .as_str()
            .expect("explicit output directory");
        assert!(PathBuf::from(directory).is_absolute());
        assert!(directory.ends_with("relative/canvas-out"));
    }

    #[test]
    fn restyle_and_outpaint_parameters_reach_the_worker_json() {
        let restyle = CanvasJobSpec::for_restyle("pencil drawing", "source.webp", 65);
        let request = bridge(30.0)
            .worker_request(&restyle)
            .expect("restyle request");
        assert_eq!(request.input["mode"].as_str(), Some("restyle"));
        assert_eq!(request.input["restyle_strength_percent"].as_u64(), Some(65));

        let outpaint = CanvasJobSpec::for_outpaint(
            "extend the scene",
            "source.webp",
            ImageSize::new(1536, 1024),
        );
        let request = bridge(30.0)
            .worker_request(&outpaint)
            .expect("outpaint request");
        assert_eq!(request.input["mode"].as_str(), Some("outpaint"));
        assert_eq!(
            request.input["outpaint_target_size"]["width"].as_u64(),
            Some(1536)
        );
        assert_eq!(
            request.input["outpaint_target_size"]["height"].as_u64(),
            Some(1024)
        );
    }

    #[test]
    fn sd_cli_temporary_png_converts_to_webp_and_jpeg() {
        let directory = tempfile::tempdir().expect("temporary directory");
        for (format, extension) in [(OutputFormat::Webp, "webp"), (OutputFormat::Jpeg, "jpg")] {
            let destination = directory.path().join(format!("tiny.{extension}"));
            let temporary = TemporaryPng::new(&destination);
            image::RgbaImage::from_pixel(2, 3, image::Rgba([16, 32, 48, 255]))
                .save(&temporary.path)
                .expect("generate test PNG");
            convert_sd_cli_output(&temporary.path, &destination, format).expect("convert PNG");
            let converted = image::open(&destination).expect("decode converted image");
            assert_eq!((converted.width(), converted.height()), (2, 3));
            assert!(temporary.path.exists());
            drop(temporary);
            assert!(!destination.with_extension("sd-cli.png").exists());
        }
    }

    #[tokio::test]
    async fn failed_canvas_provisioning_is_cached_for_the_process() {
        let failed = tokio::sync::Mutex::new(false);
        let cancellation = crate::CancellationToken::new();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        for _ in 0..2 {
            let attempts = attempts.clone();
            assert_eq!(
                provision_sd_cli_with(&failed, &cancellation, move || {
                    attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    async { Err::<PathBuf, _>("offline") }
                })
                .await
                .expect("provisioning failure falls back to Python"),
                None
            );
        }
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);

        // A cancelled wait for the process cache lock must not poison the next job.
        let cancellation = crate::CancellationToken::new();
        let failed = tokio::sync::Mutex::new(false);
        let held = failed.lock().await;
        cancellation.cancel();
        let result = provision_sd_cli_with(&failed, &cancellation, || async {
            Ok::<_, &str>(PathBuf::from("sd-cli"))
        })
        .await;
        drop(held);
        assert!(matches!(result, Err(crate::ImagesError::Cancelled)));
        assert!(!*failed.lock().await);
    }

    #[test]
    fn adult_source_images_are_checked_before_dispatch() {
        let mut job = CanvasJobSpec::new("edit a portrait");
        job.mode = crate::canvas::spec::GenerationMode::Img2Img;
        job.source_image = Some(PathBuf::from("source.webp"));
        job.adult_context = AdultContext::Sexual;
        bridge(30.0)
            .check_job_inputs(&job)
            .expect("adult source accepted");
        bridge(17.0)
            .check_job_inputs(&job)
            .expect("seventeen-year-old estimate accepted");
        assert!(bridge(14.0).check_job_inputs(&job).is_err());
    }

    #[test]
    fn routing_uses_sd_cli_for_png_webp_and_jpeg_gguf_jobs() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let model = directory.path().join("Diffusion.GGUF");
        let binary = directory.path().join("sd-cli");
        std::fs::write(&model, b"gguf").expect("model fixture");
        std::fs::write(&binary, b"cli").expect("binary fixture");
        let mut job = CanvasJobSpec::new("a mountain");
        job.output_format = OutputFormat::Png;
        job.parameters.insert(
            "model_path".into(),
            serde_json::Value::String(model.to_string_lossy().into_owned()),
        );
        assert_eq!(
            select_image_backend(&job, Some(binary.clone()), None),
            ImageBackend::SdCpp {
                binary: binary.clone(),
                model_path: model,
            }
        );
        assert_eq!(
            select_image_backend(&job, None, None),
            ImageBackend::Python,
            "missing sd-cli"
        );
        for format in [OutputFormat::Png, OutputFormat::Webp, OutputFormat::Jpeg] {
            job.output_format = format;
            assert!(matches!(
                select_image_backend(&job, Some(binary.clone()), None),
                ImageBackend::SdCpp { .. }
            ));
            assert_eq!(
                select_image_backend(&job, None, None),
                ImageBackend::Python,
                "selection without a detected sd-cli stays side-effect free"
            );
        }
        job.output_format = OutputFormat::Avif;
        assert_eq!(
            select_image_backend(&job, Some(binary.clone()), None),
            ImageBackend::Python,
            "AVIF stays on Python"
        );
        job.output_format = OutputFormat::Png;
        job.metadata = true;
        assert_eq!(
            select_image_backend(&job, Some(binary.clone()), None),
            ImageBackend::Python,
            "signed provenance stays on Python"
        );
        job.metadata = false;
        job.mode = GenerationMode::Img2Img;
        assert_eq!(
            select_image_backend(&job, Some(binary.clone()), None),
            ImageBackend::Python,
            "editing is Python-only"
        );
        job.mode = GenerationMode::TextToImage;
    }

    #[test]
    fn explicit_output_extensions_are_supported_conservatively() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let model = directory.path().join("Diffusion.GGUF");
        let binary = directory.path().join("sd-cli");
        std::fs::write(&model, b"gguf").expect("model fixture");
        std::fs::write(&binary, b"cli").expect("binary fixture");
        for (extension, supported) in [
            ("png", true),
            ("WEBP", true),
            ("jpeg", true),
            ("jpg", true),
            ("avif", false),
            ("bmp", false),
        ] {
            let mut job = CanvasJobSpec::new("a mountain");
            job.parameters.insert(
                "model_path".into(),
                serde_json::Value::String(model.to_string_lossy().into_owned()),
            );
            job.parameters.insert(
                "output_path".into(),
                serde_json::Value::String(
                    directory
                        .path()
                        .join(format!("result.{extension}"))
                        .to_string_lossy()
                        .into_owned(),
                ),
            );
            assert_eq!(
                matches!(
                    select_image_backend(&job, Some(binary.clone()), None),
                    ImageBackend::SdCpp { .. }
                ),
                supported,
                "output extension {extension}"
            );
        }
    }

    #[test]
    fn model_directory_requires_one_unambiguous_diffusion_gguf() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let models = directory.path();
        let model_dir = models.join("z-image");
        std::fs::create_dir(&model_dir).expect("model directory");
        let binary = models.join("sd-cli");
        std::fs::write(&binary, b"cli").expect("binary fixture");
        let diffusion = model_dir.join("z-image-Q8_0.gguf");
        std::fs::write(&diffusion, b"gguf").expect("diffusion fixture");
        std::fs::write(model_dir.join("qwen_3_4b.gguf"), b"gguf").expect("encoder");
        std::fs::write(model_dir.join("ae.safetensors.gguf"), b"gguf").expect("VAE");
        let mut job = CanvasJobSpec::new("a mountain");
        job.base_model_id = "z-image".into();
        job.output_format = OutputFormat::Png;
        assert_eq!(
            select_image_backend(&job, Some(binary.clone()), Some(models)),
            ImageBackend::SdCpp {
                binary: binary.clone(),
                model_path: diffusion.clone(),
            }
        );
        std::fs::write(model_dir.join("z-image-Q4.gguf"), b"gguf").expect("second diffusion");
        assert_eq!(
            select_image_backend(&job, Some(binary), Some(models)),
            ImageBackend::Python,
            "ambiguous diffusion choices are not routed"
        );
    }

    #[test]
    fn routes_all_gguf_aliases_and_a_local_base_model_path() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let models = directory.path().join("models");
        std::fs::create_dir(&models).expect("models directory");
        let model = models.join("diffusion.gguf");
        let binary = directory.path().join("sd-cli");
        std::fs::write(&model, b"gguf").expect("model fixture");
        std::fs::write(&binary, b"cli").expect("binary fixture");
        for key in ["model_path", "checkpoint_path", "gguf_path"] {
            let mut job = CanvasJobSpec::new("a mountain");
            job.output_format = OutputFormat::Png;
            job.parameters.insert(
                key.into(),
                serde_json::Value::String(model.to_string_lossy().into_owned()),
            );
            assert!(matches!(
                select_image_backend(&job, Some(binary.clone()), Some(&models)),
                ImageBackend::SdCpp { .. }
            ));
        }
        let mut from_base = CanvasJobSpec::new("a mountain");
        from_base.base_model_id = model.to_string_lossy().into_owned();
        from_base.output_format = OutputFormat::Png;
        assert_eq!(
            select_image_backend(&from_base, Some(binary), Some(&models)),
            ImageBackend::SdCpp {
                binary: models.parent().expect("models parent").join("sd-cli"),
                model_path: model,
            }
        );
    }

    #[test]
    fn worker_only_edit_flags_and_unsupported_output_paths_stay_on_python() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let model = directory.path().join("diffusion.gguf");
        let binary = directory.path().join("sd-cli");
        std::fs::write(&model, b"gguf").expect("model fixture");
        std::fs::write(&binary, b"cli").expect("binary fixture");
        for (key, value) in [
            ("mode", "img2img".into()),
            ("outpaint_target_size", serde_json::json!({"width": 1024})),
            ("region_refine", serde_json::json!({"x": 0})),
            ("source_image", "source.png".into()),
            ("mask_image", "mask.png".into()),
        ] {
            let mut job = CanvasJobSpec::new("a mountain");
            job.output_format = OutputFormat::Png;
            job.base_model_id = model.to_string_lossy().into_owned();
            job.parameters.insert(key.into(), value);
            assert_eq!(
                select_image_backend(&job, Some(binary.clone()), None),
                ImageBackend::Python,
                "{key} must use Python"
            );
        }
        for output in ["out.webp", "out.jpg", "out.png"] {
            let mut job = CanvasJobSpec::new("a mountain");
            job.output_format = OutputFormat::Png;
            job.base_model_id = model.to_string_lossy().into_owned();
            job.parameters.insert("output_path".into(), output.into());
            assert!(matches!(
                select_image_backend(&job, Some(binary.clone()), None),
                ImageBackend::SdCpp { .. }
            ));
        }
        let mut job = CanvasJobSpec::new("a mountain");
        job.output_format = OutputFormat::Png;
        job.base_model_id = model.to_string_lossy().into_owned();
        job.parameters
            .insert("output_path".into(), "out.avif".into());
        assert_eq!(
            select_image_backend(&job, Some(binary), None),
            ImageBackend::Python
        );
    }

    #[test]
    fn every_canvas_seed_maps_to_a_nonnegative_sd_cli_seed() {
        for seed in [0, 42, i64::MAX as u64, i64::MAX as u64 + 1, u64::MAX] {
            let mut job = CanvasJobSpec::new("a mountain");
            job.seed = seed;
            let plan = build_sd_cpp_plan(
                &job,
                PathBuf::from("models/diffusion.gguf"),
                PathBuf::from("output.png"),
                8_192,
            );
            assert!(plan.seed >= 0);
            assert_eq!(plan.seed as u64, seed & i64::MAX as u64);
        }
    }

    #[test]
    fn sd_cpp_plan_adds_one_lora_tag_and_uses_sampler_parameters() {
        let mut job = CanvasJobSpec::new("a portrait");
        job.seed = 42;
        job.sampler.steps = 23;
        job.sampler.guidance_scale = 3.5;
        job.lora_path = Some(PathBuf::from("models/loras/painter.safetensors"));
        job.lora_scale = Some(0.75);
        let plan = build_sd_cpp_plan(
            &job,
            PathBuf::from("models/diffusion.gguf"),
            PathBuf::from("output.png"),
            6_144,
        );
        assert_eq!(plan.prompt, "a portrait <lora:painter:0.75>");
        assert_eq!(plan.lora_dir, Some(PathBuf::from("models/loras")));
        assert_eq!(plan.seed, 42);
        assert_eq!(plan.steps, 23);
        assert_eq!(plan.cfg_scale, 3.5);
        assert_eq!(plan.vram_mb, 6_144);
        job.prompt = "a portrait <lora:painter:1.0>".into();
        let existing = build_sd_cpp_plan(
            &job,
            PathBuf::from("models/diffusion.gguf"),
            PathBuf::from("output.png"),
            8_192,
        );
        assert_eq!(existing.prompt.matches("<lora:painter:").count(), 1);
    }

    #[test]
    fn progress_preserves_job_and_request_ids() {
        let job_id = Uuid::new_v4();
        let request_id = Uuid::new_v4();
        let event = CanvasProgressEvent::from_worker(
            job_id,
            request_id,
            WorkerProgress {
                fraction: 0.5,
                stage: None,
                message: Some("halfway".into()),
            },
        );
        assert_eq!(event.job_id, job_id);
        assert_eq!(event.request_id, request_id);
        assert_eq!(event.stage, "generating");
        assert_eq!(event.fraction, 0.5);
    }
}
