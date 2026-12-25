use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

use crate::{ImagesError, Result};

pub const SD_CLI_PATH_ENV: &str = "MEAIS_SD_CLI_PATH";
pub const PRIMARY_VRAM_MB: u32 = 16_384;
pub const TIGHT_VRAM_MB: u32 = 12_288;
pub const ULTRA_LOW_VRAM_MB: u32 = 6_144;
pub const HIGH_RES_CLIP_OFFLOAD_PIXELS: u64 = 1024 * 1024;

const SD_CLI_NAMES: [&str; 2] = ["sd-cli", "sd-cli.exe"];

/// A generation request expressed using stable-diffusion.cpp's sd-cli options.
#[derive(Debug, Clone, PartialEq)]
pub struct SdCppPlan {
    pub vram_mb: u32,
    pub model_path: PathBuf,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub seed: i64,
    pub lora_dir: Option<PathBuf>,
    pub output_path: PathBuf,
}

/// Locate sd-cli using explicit values, without reading or modifying process state.
///
/// An environment or configured path is used only when it names an existing file.
/// Otherwise, the managed `<tools>/sd-cpp` directory and then PATH are searched
/// for both `sd-cli` and `sd-cli.exe`.
pub fn detect_sd_cli_with(
    env_value: Option<&OsStr>,
    configured_path: Option<&Path>,
    tools: Option<&Path>,
    path_value: Option<&OsStr>,
) -> Option<PathBuf> {
    env_value
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| {
            configured_path
                .filter(|path| path.is_file())
                .map(Path::to_path_buf)
        })
        .or_else(|| tools.and_then(meais_core::sd_cli::discover_managed_sd_cli))
        .or_else(|| {
            let path_value = path_value?;
            std::env::split_paths(path_value).find_map(|directory| {
                SD_CLI_NAMES
                    .iter()
                    .map(|name| directory.join(name))
                    .find(|path| path.is_file())
            })
        })
}

/// Locate an optional sd-cli installation using the real process environment.
pub fn detect_sd_cli(configured_path: Option<&Path>) -> Option<PathBuf> {
    let tools = meais_core::MeaisPaths::resolve()
        .ok()
        .map(|paths| paths.tools());
    detect_sd_cli_at(configured_path, tools.as_deref())
}

/// Locate sd-cli for a specific MEAIS tools directory.
pub fn detect_sd_cli_at(configured_path: Option<&Path>, tools: Option<&Path>) -> Option<PathBuf> {
    let env_value = std::env::var_os(SD_CLI_PATH_ENV);
    let path_value = std::env::var_os("PATH");
    detect_sd_cli_with(
        env_value.as_deref(),
        configured_path,
        tools,
        path_value.as_deref(),
    )
}

/// Build portable sd-cli arguments, including memory-saving defaults for every tier.
pub fn build_sd_cpp_args(plan: &SdCppPlan) -> Vec<OsString> {
    let mut args = vec![
        "--mmap".into(),
        "--diffusion-fa".into(),
        "--model".into(),
        plan.model_path.as_os_str().into(),
        "--prompt".into(),
        plan.prompt.as_str().into(),
        "--negative-prompt".into(),
        plan.negative_prompt.as_str().into(),
        "--width".into(),
        plan.width.to_string().into(),
        "--height".into(),
        plan.height.to_string().into(),
        "--steps".into(),
        plan.steps.to_string().into(),
        "--cfg-scale".into(),
        plan.cfg_scale.to_string().into(),
        "--seed".into(),
        plan.seed.to_string().into(),
        "--output".into(),
        plan.output_path.as_os_str().into(),
    ];

    if let Some(lora_dir) = &plan.lora_dir {
        args.push("--lora-model-dir".into());
        args.push(lora_dir.as_os_str().into());
    }
    let pixels = u64::from(plan.width) * u64::from(plan.height);
    if plan.vram_mb <= TIGHT_VRAM_MB {
        args.push("--vae-tiling".into());
        args.push("--offload-to-cpu".into());
        args.push("--clip-on-cpu".into());
    } else if plan.vram_mb <= PRIMARY_VRAM_MB && pixels >= HIGH_RES_CLIP_OFFLOAD_PIXELS {
        args.push("--clip-on-cpu".into());
    }
    args
}

/// Construct a command without spawning it.
pub fn sd_cpp_command(binary: &Path, plan: &SdCppPlan) -> Command {
    let mut command = Command::new(binary);
    command.args(build_sd_cpp_args(plan));
    command
}

/// Run sd-cli on a blocking worker, killing the child if cancellation is requested.
pub async fn run_sd_cpp_cancellable(
    binary: Option<PathBuf>,
    plan: SdCppPlan,
    cancellation: crate::CancellationToken,
) -> Result<Output> {
    tokio::task::spawn_blocking(move || {
        run_sd_cpp_cancellable_blocking(binary.as_deref(), &plan, cancellation)
    })
    .await
    .map_err(|error| ImagesError::Worker(format!("sd-cli task failed: {error}")))?
}

fn run_sd_cpp_cancellable_blocking(
    binary: Option<&Path>,
    plan: &SdCppPlan,
    cancellation: crate::CancellationToken,
) -> Result<Output> {
    let binary = binary.ok_or_else(|| {
        ImagesError::Worker(format!(
            "sd-cli is unavailable; set {SD_CLI_PATH_ENV} or use the default Python worker"
        ))
    })?;
    let mut child = sd_cpp_command(binary, plan)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| ImagesError::io(format!("launching {}", binary.display()), error))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| ImagesError::Worker("sd-cli stdout was not piped".into()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| ImagesError::Worker("sd-cli stderr was not piped".into()))?;
    let stdout_reader = std::thread::spawn(move || read_output(stdout));
    let stderr_reader = std::thread::spawn(move || read_output(stderr));

    let (status, cancelled) = loop {
        match child.try_wait() {
            Ok(Some(status)) => break (status, false),
            Ok(None) if cancellation.is_cancelled() => {
                child.kill().map_err(|error| {
                    ImagesError::io(format!("killing {}", binary.display()), error)
                })?;
                let status = child.wait().map_err(|error| {
                    ImagesError::io(format!("waiting for {}", binary.display()), error)
                })?;
                break (status, true);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ImagesError::io(
                    format!("waiting for {}", binary.display()),
                    error,
                ));
            }
        }
    };
    let stdout = join_reader(stdout_reader)?;
    let stderr = join_reader(stderr_reader)?;
    let output = Output {
        status,
        stdout,
        stderr,
    };
    if cancelled || cancellation.is_cancelled() {
        return Err(ImagesError::Cancelled);
    }
    check_sd_cpp_output(output)
}

fn read_output(mut reader: impl Read) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn join_reader(reader: std::thread::JoinHandle<std::io::Result<Vec<u8>>>) -> Result<Vec<u8>> {
    reader
        .join()
        .map_err(|_| ImagesError::Worker("an sd-cli output reader panicked".into()))?
        .map_err(|error| ImagesError::io("reading sd-cli process output", error))
}

/// Run an optionally detected sd-cli binary and preserve successful process output.
pub fn run_sd_cpp(binary: Option<&Path>, plan: &SdCppPlan) -> Result<Output> {
    let binary = binary.ok_or_else(|| {
        ImagesError::Worker(format!(
            "sd-cli is unavailable; set {SD_CLI_PATH_ENV} or use the default Python worker"
        ))
    })?;
    let output = sd_cpp_command(binary, plan)
        .output()
        .map_err(|error| ImagesError::io(format!("launching {}", binary.display()), error))?;
    check_sd_cpp_output(output)
}

fn check_sd_cpp_output(output: Output) -> Result<Output> {
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stderr = stderr.trim();
        let detail = if stderr.is_empty() {
            String::new()
        } else {
            format!(": {stderr}")
        };
        return Err(ImagesError::Worker(format!(
            "sd-cli exited with {}{detail}",
            output.status
        )));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use std::ffi::{OsStr, OsString};
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::{
        build_sd_cpp_args, detect_sd_cli_with, run_sd_cpp, sd_cpp_command, SdCppPlan,
        SD_CLI_PATH_ENV,
    };
    #[cfg(unix)]
    use super::{run_sd_cpp_cancellable, run_sd_cpp_cancellable_blocking};

    fn plan(vram_mb: u32) -> SdCppPlan {
        SdCppPlan {
            vram_mb,
            model_path: PathBuf::from("models/image.gguf"),
            prompt: "a mountain at sunrise".into(),
            negative_prompt: "blurry".into(),
            width: 1024,
            height: 768,
            steps: 20,
            cfg_scale: 7.5,
            seed: 42,
            lora_dir: None,
            output_path: PathBuf::from("outputs/mountain.png"),
        }
    }

    fn has_flag(args: &[OsString], flag: &str) -> bool {
        args.iter().any(|arg| arg == flag)
    }

    fn value_after<'a>(args: &'a [OsString], flag: &str) -> &'a OsStr {
        let index = args
            .iter()
            .position(|arg| arg == flag)
            .expect("flag is present");
        args[index + 1].as_os_str()
    }

    fn touch(path: &Path) {
        fs::write(path, []).expect("create test binary placeholder");
    }

    #[test]
    fn four_gb_uses_ultra_low_vram_memory_flags() {
        let args = build_sd_cpp_args(&plan(4 * 1024));
        assert!(has_flag(&args, "--vae-tiling"));
        assert!(has_flag(&args, "--offload-to-cpu"));
        assert!(has_flag(&args, "--clip-on-cpu"));
    }

    #[test]
    fn eight_gb_offloads_model_and_text_encoder_to_cpu() {
        let args = build_sd_cpp_args(&plan(8 * 1024));
        assert!(has_flag(&args, "--vae-tiling"));
        assert!(has_flag(&args, "--offload-to-cpu"));
        assert!(has_flag(&args, "--clip-on-cpu"));
    }

    #[test]
    fn sixteen_and_twenty_four_gb_avoid_low_vram_memory_flags_at_standard_res() {
        for vram_mb in [16 * 1024, 24 * 1024] {
            let args = build_sd_cpp_args(&plan(vram_mb));
            assert!(!has_flag(&args, "--vae-tiling"), "{vram_mb} MB");
            assert!(!has_flag(&args, "--offload-to-cpu"), "{vram_mb} MB");
            assert!(!has_flag(&args, "--clip-on-cpu"), "{vram_mb} MB");
        }
    }

    #[test]
    fn sixteen_gb_offloads_text_encoder_on_high_res_images() {
        let mut high_res = plan(16 * 1024);
        high_res.width = 1024;
        high_res.height = 1024;
        let args = build_sd_cpp_args(&high_res);
        assert!(has_flag(&args, "--clip-on-cpu"));
        assert!(!has_flag(&args, "--offload-to-cpu"));

        let mut large_24 = plan(24 * 1024);
        large_24.width = 1024;
        large_24.height = 1024;
        assert!(!has_flag(&build_sd_cpp_args(&large_24), "--clip-on-cpu"));
    }

    #[test]
    fn exact_vram_thresholds_receive_their_tier_flags() {
        let tight = build_sd_cpp_args(&plan(12_288));
        assert!(has_flag(&tight, "--vae-tiling"));
        assert!(has_flag(&tight, "--offload-to-cpu"));
        assert!(has_flag(&tight, "--clip-on-cpu"));

        let ultra_low = build_sd_cpp_args(&plan(6_144));
        assert!(has_flag(&ultra_low, "--clip-on-cpu"));
    }

    #[test]
    fn constructs_all_generation_and_lora_arguments_without_spawning() {
        let mut plan = plan(16 * 1024);
        plan.lora_dir = Some(PathBuf::from("models/loras"));
        let args = build_sd_cpp_args(&plan);
        assert_eq!(args[0], "--mmap");
        assert_eq!(args[1], "--diffusion-fa");
        assert_eq!(
            value_after(&args, "--model"),
            OsStr::new("models/image.gguf")
        );
        assert_eq!(
            value_after(&args, "--prompt"),
            OsStr::new("a mountain at sunrise")
        );
        assert_eq!(
            value_after(&args, "--negative-prompt"),
            OsStr::new("blurry")
        );
        assert_eq!(value_after(&args, "--width"), OsStr::new("1024"));
        assert_eq!(value_after(&args, "--height"), OsStr::new("768"));
        assert_eq!(value_after(&args, "--steps"), OsStr::new("20"));
        assert_eq!(value_after(&args, "--cfg-scale"), OsStr::new("7.5"));
        assert_eq!(value_after(&args, "--seed"), OsStr::new("42"));
        assert_eq!(
            value_after(&args, "--output"),
            OsStr::new("outputs/mountain.png")
        );
        assert_eq!(
            value_after(&args, "--lora-model-dir"),
            OsStr::new("models/loras")
        );

        let binary = Path::new("tools/sd-cli");
        let command = sd_cpp_command(binary, &plan);
        assert_eq!(command.get_program(), binary.as_os_str());
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            args.iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn environment_file_takes_precedence_over_configuration_and_path() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let env_binary = directory.path().join("env-sd-cli");
        let configured_binary = directory.path().join("configured-sd-cli");
        let path_directory = directory.path().join("bin");
        fs::create_dir(&path_directory).expect("PATH directory");
        let path_binary = path_directory.join("sd-cli");
        for path in [&env_binary, &configured_binary, &path_binary] {
            touch(path);
        }

        let path = std::env::join_paths([&path_directory]).expect("test PATH");
        assert_eq!(
            detect_sd_cli_with(
                Some(env_binary.as_os_str()),
                Some(&configured_binary),
                None,
                Some(&path),
            ),
            Some(env_binary)
        );
        assert_eq!(
            detect_sd_cli_with(None, Some(&configured_binary), None, Some(&path)),
            Some(configured_binary)
        );
        assert_eq!(
            detect_sd_cli_with(None, None, None, Some(&path)),
            Some(path_binary)
        );
    }

    #[test]
    fn invalid_explicit_paths_fall_back_and_absence_is_graceful() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let missing = directory.path().join("missing-sd-cli");
        let configured_binary = directory.path().join("configured-sd-cli");
        touch(&configured_binary);

        assert_eq!(
            detect_sd_cli_with(
                Some(missing.as_os_str()),
                Some(&configured_binary),
                None,
                None,
            ),
            Some(configured_binary)
        );

        let not_a_file = directory.path();
        assert_eq!(
            detect_sd_cli_with(Some(not_a_file.as_os_str()), Some(not_a_file), None, None),
            None
        );
        assert_eq!(detect_sd_cli_with(None, None, None, None), None);
        let empty_path = std::env::join_paths([directory.path()]).expect("empty test PATH");
        assert_eq!(
            detect_sd_cli_with(None, None, None, Some(&empty_path)),
            None
        );
    }

    #[test]
    fn managed_install_precedes_path_detection() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let tools = directory.path().join("tools");
        let managed = tools.join("sd-cpp");
        let path_directory = directory.path().join("bin");
        fs::create_dir_all(&managed).expect("managed directory");
        fs::create_dir(&path_directory).expect("PATH directory");
        let managed_binary = managed.join("sd-cli");
        let path_binary = path_directory.join("sd-cli");
        touch(&managed_binary);
        touch(&path_binary);
        let path = std::env::join_paths([&path_directory]).expect("test PATH");
        assert_eq!(
            detect_sd_cli_with(None, None, Some(&tools), Some(&path)),
            Some(managed_binary)
        );
    }

    #[test]
    fn windows_binary_name_is_found_on_managed_install_and_path() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let binary = directory.path().join("sd-cli.exe");
        touch(&binary);
        let path = std::env::join_paths([directory.path()]).expect("test PATH");
        assert_eq!(
            detect_sd_cli_with(None, None, None, Some(&path)),
            Some(binary)
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancellation_kills_a_running_sd_cli_process() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let directory = tempfile::tempdir().expect("temporary directory");
        let binary = directory.path().join("sd-cli");
        fs::write(&binary, "#!/bin/sh\nwhile :; do :; done\n").expect("test sd-cli");
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755))
            .expect("executable test sd-cli");
        let cancellation = crate::CancellationToken::new();
        let trigger = cancellation.clone();
        let cancel_after_start = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            trigger.cancel();
        });
        let error = tokio::time::timeout(
            Duration::from_secs(5),
            run_sd_cpp_cancellable(Some(binary), plan(8 * 1024), cancellation),
        )
        .await
        .expect("cancellation must not leave sd-cli running")
        .expect_err("cancelled");
        assert!(matches!(error, crate::ImagesError::Cancelled));
        cancel_after_start.await.expect("cancellation task");
    }

    #[cfg(unix)]
    #[test]
    fn sd_cli_returns_its_stdout_and_stderr() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().expect("temporary directory");
        let binary = directory.path().join("sd-cli");
        fs::write(
            &binary,
            "#!/bin/sh\nprintf 'generated'\nprintf 'warning' >&2\n",
        )
        .expect("test sd-cli");
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755))
            .expect("executable test sd-cli");
        let cancellation = crate::CancellationToken::new();
        let output = run_sd_cpp_cancellable_blocking(Some(&binary), &plan(8 * 1024), cancellation)
            .expect("successful sd-cli");
        assert_eq!(output.stdout, b"generated");
        assert_eq!(output.stderr, b"warning");
    }

    #[test]
    fn missing_runner_binary_is_a_clear_error() {
        let error = run_sd_cpp(None, &plan(8 * 1024)).expect_err("missing sd-cli");
        let message = error.to_string();
        assert!(message.contains("sd-cli is unavailable"));
        assert!(message.contains(SD_CLI_PATH_ENV));
        assert!(message.contains("Python worker"));
    }
}
