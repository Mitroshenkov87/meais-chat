use std::{
    fs,
    future::Future,
    io::Read,
    path::{Path, PathBuf},
    str::FromStr,
    sync::OnceLock,
    time::Duration,
};

use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::{MeaisError, Result};

pub const SD_CPP_RELEASE: &str = "master-1307-0a45f1e";
pub const SD_CPP_BASE_URL: &str =
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1307-0a45f1e/";
pub const SD_CPP_MARKER_FILE: &str = "install.json";

static INSTALL_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SdCliBackend {
    #[default]
    Vulkan,
    Cpu,
    Cuda12,
}

impl SdCliBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
            Self::Cuda12 => "cuda12",
        }
    }
}

impl std::fmt::Display for SdCliBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for SdCliBackend {
    type Err = MeaisError;

    fn from_str(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "vulkan" => Ok(Self::Vulkan),
            "cpu" => Ok(Self::Cpu),
            "cuda12" => Ok(Self::Cuda12),
            _ => Err(MeaisError::InvalidModelSelection(format!(
                "unknown sd-cli backend `{value}`; expected vulkan, cpu, or cuda12"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdCliAsset {
    pub archive_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub archive_bytes: u64,
}

/// Select a verified archive for Rust's `std::env::consts::OS` and `ARCH` values.
/// CUDA 12 archives are intentionally supported only on Windows x86_64.
pub fn select_sd_cli_asset(os: &str, arch: &str, backend: SdCliBackend) -> Result<SdCliAsset> {
    let archive_name = match (os, arch, backend) {
        ("windows", "x86_64", SdCliBackend::Vulkan) => "sd-master-0a45f1e-bin-win-vulkan-x64.zip",
        ("windows", "x86_64", SdCliBackend::Cpu) => "sd-master-0a45f1e-bin-win-cpu-x64.zip",
        ("windows", "x86_64", SdCliBackend::Cuda12) => "sd-master-0a45f1e-bin-win-cuda12-x64.zip",
        ("linux", "x86_64", SdCliBackend::Vulkan) => {
            "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
        }
        ("linux", "x86_64", SdCliBackend::Cpu) => {
            "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64.zip"
        }
        ("macos", "aarch64", SdCliBackend::Vulkan | SdCliBackend::Cpu) => {
            "sd-master-0a45f1e-bin-Darwin-macOS-26.7.3-arm64.zip"
        }
        (_, _, SdCliBackend::Cuda12) => {
            return Err(MeaisError::InvalidModelSelection(
                "sd-cli CUDA 12 provisioning is available only on Windows x86_64; select vulkan or cpu"
                    .into(),
            ));
        }
        _ => {
            return Err(MeaisError::InvalidModelSelection(format!(
                "automatic sd-cli {} provisioning is unavailable for {os} {arch}; install sd-cli on PATH or set MEAIS_SD_CLI_PATH",
                backend.as_str()
            )));
        }
    };
    let sha256 = match archive_name {
        "sd-master-0a45f1e-bin-win-vulkan-x64.zip" => {
            "c5243240d92027d2b59e835e8e863d83bfad5494b2ba551707189767ef56b8f8"
        }
        "sd-master-0a45f1e-bin-win-cpu-x64.zip" => {
            "c607a9bff99c0c654561e666a26d95d266e559fca16b997b6eae28b244c137d8"
        }
        "sd-master-0a45f1e-bin-win-cuda12-x64.zip" => {
            "b5af0f0f6ef5e758646ff217bada1ac2a922890c9ffab1871120efcd1a9f51c7"
        }
        "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip" => {
            "1ad5020b26750e9002e33926f6bcf2f9b94e9c5c3c0e83c04da697ddec0c31e8"
        }
        "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64.zip" => {
            "f260e334c67355a7b40f97121d188c55a683cdb94571ff79c7d8b64293bf99d1"
        }
        "sd-master-0a45f1e-bin-Darwin-macOS-26.7.3-arm64.zip" => {
            "01c76ce533a1b1071a6e9c790de6a48f0cbdf254b19f039948e4b94caa6b3b11"
        }
        _ => unreachable!("every selected archive has a pinned digest"),
    };
    let archive_bytes = match archive_name {
        "sd-master-0a45f1e-bin-win-vulkan-x64.zip" => 32_977_078,
        "sd-master-0a45f1e-bin-win-cpu-x64.zip" => 20_744_200,
        "sd-master-0a45f1e-bin-win-cuda12-x64.zip" => 450_331_959,
        "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip" => 48_913_075,
        "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64.zip" => 35_524_661,
        "sd-master-0a45f1e-bin-Darwin-macOS-26.7.3-arm64.zip" => 48_843_882,
        _ => unreachable!("every selected archive has release metadata"),
    };
    Ok(SdCliAsset {
        archive_name,
        archive_bytes,
        url: match archive_name {
            "sd-master-0a45f1e-bin-win-vulkan-x64.zip" => concat!(
                "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1307-0a45f1e/",
                "sd-master-0a45f1e-bin-win-vulkan-x64.zip"
            ),
            "sd-master-0a45f1e-bin-win-cpu-x64.zip" => concat!(
                "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1307-0a45f1e/",
                "sd-master-0a45f1e-bin-win-cpu-x64.zip"
            ),
            "sd-master-0a45f1e-bin-win-cuda12-x64.zip" => concat!(
                "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1307-0a45f1e/",
                "sd-master-0a45f1e-bin-win-cuda12-x64.zip"
            ),
            "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip" => concat!(
                "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1307-0a45f1e/",
                "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
            ),
            "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64.zip" => concat!(
                "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1307-0a45f1e/",
                "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64.zip"
            ),
            "sd-master-0a45f1e-bin-Darwin-macOS-26.7.3-arm64.zip" => concat!(
                "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1307-0a45f1e/",
                "sd-master-0a45f1e-bin-Darwin-macOS-26.7.3-arm64.zip"
            ),
            _ => unreachable!("every selected archive has a pinned URL"),
        },
        sha256,
    })
}

pub fn current_sd_cli_asset(backend: SdCliBackend) -> Result<SdCliAsset> {
    select_sd_cli_asset(std::env::consts::OS, std::env::consts::ARCH, backend)
}

pub fn managed_sd_cli_dir(tools: &Path) -> PathBuf {
    tools.join("sd-cpp")
}

pub fn discover_managed_sd_cli(tools: &Path) -> Option<PathBuf> {
    discover_sd_cli_in(&managed_sd_cli_dir(tools))
}

fn discover_sd_cli_in(directory: &Path) -> Option<PathBuf> {
    ["sd-cli", "sd-cli.exe"]
        .into_iter()
        .map(|name| directory.join(name))
        .find(|path| path.is_file())
}

/// Return an existing managed installation, or download and verify the pinned release.
///
/// Cancellation is a future so callers can pass either engine token's `cancelled()`
/// method without adding a dependency from meais-core to a higher-level crate.
pub async fn ensure_sd_cli(
    tools: PathBuf,
    backend: SdCliBackend,
    cancellation: impl Future<Output = ()> + Send,
) -> Result<PathBuf> {
    ensure_sd_cli_with_force(tools, backend, cancellation, false).await
}

/// Variant used by `setup sd-cli --force`; an existing install is still returned
/// without any download unless `force` is true.
pub async fn ensure_sd_cli_with_force(
    tools: PathBuf,
    backend: SdCliBackend,
    cancellation: impl Future<Output = ()> + Send,
    force: bool,
) -> Result<PathBuf> {
    if !force {
        if let Some(installed) = discover_managed_sd_cli(&tools) {
            return Ok(installed);
        }
    }
    tokio::pin!(cancellation);
    let install = ensure_sd_cli_inner(tools, backend, force);
    tokio::select! {
        biased;
        _ = &mut cancellation => Err(MeaisError::DownloadCancelled("sd-cli".into())),
        result = install => result,
    }
}

async fn ensure_sd_cli_inner(
    tools: PathBuf,
    backend: SdCliBackend,
    force: bool,
) -> Result<PathBuf> {
    let lock = INSTALL_LOCK.get_or_init(|| tokio::sync::Mutex::new(()));
    let _guard = lock.lock().await;
    if !force {
        if let Some(installed) = discover_managed_sd_cli(&tools) {
            return Ok(installed);
        }
    }

    let client = reqwest::Client::builder()
        .user_agent(concat!("meais-chat/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(MeaisError::from)?;
    let primary = current_sd_cli_asset(backend)?;
    match download_and_install(&client, &tools, primary, backend, force).await {
        Ok(installed) => {
            tracing::info!(
                release = SD_CPP_RELEASE,
                backend = backend.as_str(),
                path = %installed.display(),
                "Provisioned MIT stable-diffusion.cpp"
            );
            Ok(installed)
        }
        Err(primary_error) if backend == SdCliBackend::Vulkan => {
            let cpu = current_sd_cli_asset(SdCliBackend::Cpu)?;
            tracing::warn!(error = %primary_error, "Vulkan sd-cli download failed; trying CPU");
            let installed =
                download_and_install(&client, &tools, cpu, SdCliBackend::Cpu, force).await?;
            tracing::info!(
                release = SD_CPP_RELEASE,
                backend = "cpu",
                path = %installed.display(),
                "Provisioned MIT stable-diffusion.cpp CPU fallback"
            );
            Ok(installed)
        }
        Err(error) => Err(error),
    }
}

async fn download_and_install(
    client: &reqwest::Client,
    tools: &Path,
    asset: SdCliAsset,
    backend: SdCliBackend,
    force: bool,
) -> Result<PathBuf> {
    tokio::fs::create_dir_all(tools)
        .await
        .map_err(|error| MeaisError::io(format!("creating {}", tools.display()), error))?;
    let unique = Uuid::new_v4();
    let archive = tools.join(format!(".{}-{unique}.download", asset.archive_name));
    let staging = tools.join(format!(".sd-cpp-install-{unique}"));
    let cleanup = TemporaryInstall { archive, staging };

    download_archive(client, asset, &cleanup.archive).await?;
    let verify_archive = cleanup.archive.clone();
    let install_staging = cleanup.staging.clone();
    tokio::task::spawn_blocking(move || {
        verify_sha256(&verify_archive, asset.sha256)?;
        install_archive(&verify_archive, &install_staging, backend)
    })
    .await??;

    let destination = managed_sd_cli_dir(tools);
    if force || discover_sd_cli_in(&destination).is_none() {
        match tokio::fs::remove_dir_all(&destination).await {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(MeaisError::io(
                    format!("removing {}", destination.display()),
                    error,
                ));
            }
        }
    } else {
        return Ok(discover_sd_cli_in(&destination).expect("checked managed sd-cli"));
    }
    tokio::fs::rename(&cleanup.staging, &destination)
        .await
        .map_err(|error| {
            MeaisError::io(
                format!(
                    "installing sd-cli from {} to {}",
                    cleanup.staging.display(),
                    destination.display()
                ),
                error,
            )
        })?;
    discover_managed_sd_cli(tools)
        .ok_or_else(|| MeaisError::Download("the installed archive did not contain sd-cli".into()))
}

struct TemporaryInstall {
    archive: PathBuf,
    staging: PathBuf,
}

impl Drop for TemporaryInstall {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.archive);
        let _ = fs::remove_dir_all(&self.staging);
    }
}

async fn download_archive(
    client: &reqwest::Client,
    asset: SdCliAsset,
    destination: &Path,
) -> Result<()> {
    tracing::info!(
        url = asset.url,
        backend_archive = asset.archive_name,
        "Downloading sd-cli"
    );
    let response = client.get(asset.url).send().await?.error_for_status()?;
    let mut response = response;
    let mut file = tokio::fs::File::create(destination)
        .await
        .map_err(|error| {
            MeaisError::io(
                format!("creating sd-cli download {}", destination.display()),
                error,
            )
        })?;
    while let Some(chunk) = response.chunk().await? {
        file.write_all(&chunk).await.map_err(|error| {
            MeaisError::io(
                format!("writing sd-cli download {}", destination.display()),
                error,
            )
        })?;
    }
    file.flush().await.map_err(|error| {
        MeaisError::io(
            format!("flushing sd-cli download {}", destination.display()),
            error,
        )
    })?;
    Ok(())
}

fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    let mut file = fs::File::open(path)
        .map_err(|error| MeaisError::io(format!("opening {}", path.display()), error))?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let actual = hex::encode(digest.finalize());
    if actual != expected {
        return Err(MeaisError::HashMismatch {
            path: path.display().to_string(),
            expected: expected.into(),
            actual,
        });
    }
    Ok(())
}

fn install_archive(archive: &Path, staging: &Path, backend: SdCliBackend) -> Result<PathBuf> {
    fs::create_dir_all(staging)
        .map_err(|error| MeaisError::io(format!("creating {}", staging.display()), error))?;
    let file = fs::File::open(archive)
        .map_err(|error| MeaisError::io(format!("opening {}", archive.display()), error))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|error| {
        MeaisError::Download(format!(
            "could not read sd-cli ZIP archive {}: {error}",
            archive.display()
        ))
    })?;
    for index in 0..zip.len() {
        let mut entry = zip
            .by_index(index)
            .map_err(|error| MeaisError::Download(format!("invalid sd-cli ZIP member: {error}")))?;
        let enclosed = entry
            .enclosed_name()
            .ok_or_else(|| MeaisError::Download("sd-cli archive contains an unsafe path".into()))?;
        if entry.is_dir() {
            continue;
        }
        let Some(file_name) = enclosed.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !should_extract(file_name) {
            continue;
        }
        let destination = staging.join(file_name);
        let mut output = fs::File::create(&destination).map_err(|error| {
            MeaisError::io(format!("creating {}", destination.display()), error)
        })?;
        std::io::copy(&mut entry, &mut output).map_err(|error| {
            MeaisError::io(format!("unpacking {}", destination.display()), error)
        })?;
    }
    let binary = discover_sd_cli_in(staging).ok_or_else(|| {
        MeaisError::Download("the sd-cli archive contains no sd-cli binary".into())
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).map_err(|error| {
            MeaisError::io(format!("making {} executable", binary.display()), error)
        })?;
    }
    let marker = serde_json::json!({
        "release": SD_CPP_RELEASE,
        "backend": backend.as_str(),
    });
    fs::write(
        staging.join(SD_CPP_MARKER_FILE),
        format!("{}\n", serde_json::to_string_pretty(&marker)?),
    )
    .map_err(|error| MeaisError::io("writing the sd-cli installation marker", error))?;
    Ok(binary)
}

fn should_extract(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    lower == "sd-cli"
        || lower == "sd-cli.exe"
        || lower.ends_with(".dll")
        || lower.ends_with(".dylib")
        || lower.ends_with(".so")
        || lower.contains(".so.")
        || lower.ends_with(".txt")
}

#[cfg(test)]
mod tests {
    use std::{io::Write, time::Duration};

    use super::{
        ensure_sd_cli, install_archive, select_sd_cli_asset, verify_sha256, SdCliBackend,
        SD_CPP_MARKER_FILE,
    };

    #[test]
    fn selects_all_supported_assets_without_network_access() {
        for (os, arch, backend, suffix, digest_prefix, archive_bytes) in [
            (
                "windows",
                "x86_64",
                SdCliBackend::Vulkan,
                "win-vulkan-x64.zip",
                "c5243240",
                32_977_078,
            ),
            (
                "windows",
                "x86_64",
                SdCliBackend::Cpu,
                "win-cpu-x64.zip",
                "c607a9bf",
                20_744_200,
            ),
            (
                "windows",
                "x86_64",
                SdCliBackend::Cuda12,
                "win-cuda12-x64.zip",
                "b5af0f0f",
                450_331_959,
            ),
            (
                "linux",
                "x86_64",
                SdCliBackend::Vulkan,
                "x86_64-vulkan.zip",
                "1ad5020b",
                48_913_075,
            ),
            (
                "linux",
                "x86_64",
                SdCliBackend::Cpu,
                "Ubuntu-24.04-x86_64.zip",
                "f260e334",
                35_524_661,
            ),
            (
                "macos",
                "aarch64",
                SdCliBackend::Vulkan,
                "arm64.zip",
                "01c76ce5",
                48_843_882,
            ),
        ] {
            let asset = select_sd_cli_asset(os, arch, backend).expect("supported archive");
            assert!(asset.archive_name.ends_with(suffix));
            assert!(asset.sha256.starts_with(digest_prefix));
            assert_eq!(asset.sha256.len(), 64);
            assert_eq!(asset.archive_bytes, archive_bytes);
            assert!(asset.url.ends_with(asset.archive_name));
        }
    }

    #[test]
    fn unsupported_platforms_and_non_windows_cuda_are_clear_errors() {
        for (os, arch) in [("linux", "x86_64"), ("macos", "aarch64")] {
            let error = select_sd_cli_asset(os, arch, SdCliBackend::Cuda12)
                .expect_err("unsupported CUDA asset");
            assert!(error.to_string().contains("only on Windows x86_64"));
        }
        assert_eq!(
            select_sd_cli_asset("macos", "aarch64", SdCliBackend::Vulkan)
                .expect("Darwin Vulkan asset"),
            select_sd_cli_asset("macos", "aarch64", SdCliBackend::Cpu)
                .expect("Darwin uses one published archive")
        );
        assert!(select_sd_cli_asset("linux", "aarch64", SdCliBackend::Vulkan).is_err());
        assert!(select_sd_cli_asset("windows", "aarch64", SdCliBackend::Vulkan).is_err());
    }

    #[test]
    fn manager_returns_existing_binary_without_polling_cancellation_or_network() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let managed = directory.path().join("sd-cpp");
        std::fs::create_dir_all(&managed).expect("managed directory");
        let binary = managed.join(if cfg!(windows) {
            "sd-cli.exe"
        } else {
            "sd-cli"
        });
        std::fs::write(&binary, b"fixture").expect("binary fixture");
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let installed = runtime
            .block_on(ensure_sd_cli(
                directory.path().to_path_buf(),
                SdCliBackend::Vulkan,
                std::future::pending(),
            ))
            .expect("existing install");
        assert_eq!(installed, binary);
    }

    #[test]
    fn ready_cancellation_does_not_fall_back_or_start_a_download() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let error = runtime
            .block_on(async {
                tokio::time::timeout(
                    Duration::from_secs(1),
                    ensure_sd_cli(
                        directory.path().to_path_buf(),
                        SdCliBackend::Vulkan,
                        std::future::ready(()),
                    ),
                )
                .await
                .expect("immediate cancellation")
            })
            .expect_err("cancelled");
        assert!(error.to_string().contains("cancelled"));
        assert!(!directory.path().join("sd-cpp").exists());
    }

    #[test]
    fn verifies_the_sha256() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let archive = directory.path().join("archive.zip");
        std::fs::write(&archive, b"abc").expect("archive fixture");
        verify_sha256(
            &archive,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        .expect("matching digest");
        assert!(verify_sha256(&archive, &"0".repeat(64)).is_err());
    }

    #[test]
    fn extracts_only_runtime_and_license_files_and_flattens_safely() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let archive = directory.path().join("archive.zip");
        let file = std::fs::File::create(&archive).expect("archive file");
        let mut writer = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default();
        for (name, bytes) in [
            ("sd-cli", b"cli".as_slice()),
            ("sd-server", b"server".as_slice()),
            ("libstable-diffusion.so", b"stable".as_slice()),
            ("nested/libggml.so.0", b"ggml".as_slice()),
            ("libwebp.dll", b"webp".as_slice()),
            ("libstable-diffusion.dylib", b"dylib".as_slice()),
            ("LICENSE.txt", b"MIT".as_slice()),
            ("start-server.sh", b"script".as_slice()),
        ] {
            writer.start_file(name, options).expect("ZIP member");
            writer.write_all(bytes).expect("ZIP contents");
        }
        writer
            .start_file("../escape.dll", options)
            .expect("unsafe member");
        writer.write_all(b"unsafe").expect("unsafe contents");
        writer.finish().expect("finish ZIP");

        let error = install_archive(
            &archive,
            &directory.path().join("rejected"),
            SdCliBackend::Cpu,
        )
        .expect_err("zip slip rejected");
        assert!(error.to_string().contains("unsafe path"));
        assert!(!directory.path().join("escape.dll").exists());

        std::fs::write(&archive, useful_archive()).expect("safe archive fixture");
        let staging = directory.path().join("staging");
        install_archive(&archive, &staging, SdCliBackend::Cpu).expect("safe install");
        for name in [
            "sd-cli",
            "libstable-diffusion.so",
            "libggml.so.0",
            "libwebp.dll",
            "libstable-diffusion.dylib",
            "LICENSE.txt",
            SD_CPP_MARKER_FILE,
        ] {
            assert!(staging.join(name).is_file(), "missing {name}");
        }
        for name in ["sd-server", "start-server.sh"] {
            assert!(!staging.join(name).exists());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(staging.join("sd-cli"))
                    .expect("binary metadata")
                    .permissions()
                    .mode()
                    & 0o111,
                0o111
            );
        }
        let marker = std::fs::read_to_string(staging.join(SD_CPP_MARKER_FILE)).expect("marker");
        assert!(marker.contains("master-1307-0a45f1e"));
        assert!(marker.contains("cpu"));
    }

    fn useful_archive() -> Vec<u8> {
        let mut cursor = std::io::Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(&mut cursor);
        let options = zip::write::SimpleFileOptions::default();
        for (name, bytes) in [
            ("sd-cli", b"cli".as_slice()),
            ("sd-server", b"server".as_slice()),
            ("libstable-diffusion.so", b"stable".as_slice()),
            ("nested/libggml.so.0", b"ggml".as_slice()),
            ("libwebp.dll", b"webp".as_slice()),
            ("libstable-diffusion.dylib", b"dylib".as_slice()),
            ("LICENSE.txt", b"MIT".as_slice()),
            ("start-server.sh", b"script".as_slice()),
        ] {
            writer.start_file(name, options).expect("ZIP member");
            writer.write_all(bytes).expect("ZIP contents");
        }
        writer.finish().expect("finish ZIP");
        cursor.into_inner()
    }
}
