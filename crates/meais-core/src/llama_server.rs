use std::{
    collections::BTreeMap,
    fs,
    future::Future,
    io::Read,
    path::{Component, Path, PathBuf},
    process::Stdio,
    sync::OnceLock,
    time::Duration,
};

use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::{sd_cli::SdCliBackend, setup::ManagedRuntimeStore, MeaisError, Result};

pub const LLAMA_CPP_RELEASE: &str = "b13721";
pub const LLAMA_SERVER_MARKER_FILE: &str = "install.json";
const RELEASE_BASE: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13721/";
static INSTALL_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaArchiveKind {
    Zip,
    TarGz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaServerAsset {
    pub archive_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub archive_bytes: u64,
    pub kind: LlamaArchiveKind,
}

pub fn select_llama_server_asset(
    os: &str,
    arch: &str,
    backend: SdCliBackend,
) -> Result<LlamaServerAsset> {
    let (archive_name, sha256, archive_bytes, kind) = match (os, arch, backend) {
        ("windows", "x86_64", SdCliBackend::Cpu) => (
            "llama-b13721-bin-win-cpu-x64.zip",
            "70a96c31253011ed1950834ecb530e59a69054539a57d09ac87f83ca1ceea9a4",
            27_791_359,
            LlamaArchiveKind::Zip,
        ),
        ("windows", "x86_64", SdCliBackend::Vulkan) => (
            "llama-b13721-bin-win-vulkan-x64.zip",
            "3f70ff3e095674ff18579206c09eaf1a19f662b59fdea535fca6d7a589bdc2f5",
            31_191_694,
            LlamaArchiveKind::Zip,
        ),
        ("windows", "x86_64", SdCliBackend::Cuda12) => (
            "llama-b13721-bin-win-cuda-12.4-x64.zip",
            "c68e38aee54703a93b327d2bccf7b2ca6cb10218a5f003310459ff83c7f1fa45",
            392_403_157,
            LlamaArchiveKind::Zip,
        ),
        ("linux", "x86_64", SdCliBackend::Cpu) => (
            "llama-b13721-bin-ubuntu-x64.tar.gz",
            "c88b424a2f51751706c078811b5927c11c2d7d22b720678470d06caf86cad8ac",
            24_831_642,
            LlamaArchiveKind::TarGz,
        ),
        ("linux", "x86_64", SdCliBackend::Vulkan) => (
            "llama-b13721-bin-ubuntu-vulkan-x64.tar.gz",
            "ccf4c5691d82352832cb7db4f019e2dac875ad92654ce5b706ad89db42bb3e01",
            29_524_397,
            LlamaArchiveKind::TarGz,
        ),
        ("linux", "x86_64", SdCliBackend::Cuda12) => (
            "llama-b13721-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "e83d6a49e4b885151b1c6c144d679e3362d7cc3992bb914f928811daf39ec141",
            244_413_633,
            LlamaArchiveKind::TarGz,
        ),
        ("macos", "aarch64", SdCliBackend::Cpu | SdCliBackend::Vulkan) => (
            "llama-b13721-bin-macos-arm64.tar.gz",
            "0eda63d9a9d1753cde83c7441f32f4dab3d63b7834a1c58cfa5655a7eebfeb3b",
            17_924_526,
            LlamaArchiveKind::TarGz,
        ),
        (_, _, SdCliBackend::Cuda12) => {
            return Err(MeaisError::InvalidModelSelection(format!(
                "llama-server CUDA provisioning is available only on Windows/Linux x86_64; {os} {arch} uses CPU or the platform GPU backend"
            )));
        }
        _ => {
            return Err(MeaisError::InvalidModelSelection(format!(
                "automatic llama-server {} provisioning is unavailable for {os} {arch}; install llama-server on PATH",
                backend.as_str()
            )));
        }
    };
    let url = match archive_name {
        "llama-b13721-bin-win-cpu-x64.zip" => concat!(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13721/",
            "llama-b13721-bin-win-cpu-x64.zip"
        ),
        "llama-b13721-bin-win-vulkan-x64.zip" => concat!(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13721/",
            "llama-b13721-bin-win-vulkan-x64.zip"
        ),
        "llama-b13721-bin-win-cuda-12.4-x64.zip" => concat!(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13721/",
            "llama-b13721-bin-win-cuda-12.4-x64.zip"
        ),
        "llama-b13721-bin-ubuntu-x64.tar.gz" => concat!(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13721/",
            "llama-b13721-bin-ubuntu-x64.tar.gz"
        ),
        "llama-b13721-bin-ubuntu-vulkan-x64.tar.gz" => concat!(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13721/",
            "llama-b13721-bin-ubuntu-vulkan-x64.tar.gz"
        ),
        "llama-b13721-bin-ubuntu-cuda-12.8-x64.tar.gz" => concat!(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13721/",
            "llama-b13721-bin-ubuntu-cuda-12.8-x64.tar.gz"
        ),
        "llama-b13721-bin-macos-arm64.tar.gz" => concat!(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13721/",
            "llama-b13721-bin-macos-arm64.tar.gz"
        ),
        _ => unreachable!("every selected archive has a pinned URL"),
    };
    debug_assert_eq!(url, format!("{RELEASE_BASE}{archive_name}"));
    Ok(LlamaServerAsset {
        archive_name,
        url,
        sha256,
        archive_bytes,
        kind,
    })
}

pub fn current_llama_server_asset(backend: SdCliBackend) -> Result<LlamaServerAsset> {
    select_llama_server_asset(std::env::consts::OS, std::env::consts::ARCH, backend)
}

pub fn managed_llama_server_dir(tools: &Path) -> PathBuf {
    tools.join("llama-cpp")
}

pub fn llama_server_program() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

pub fn discover_managed_llama_server(tools: &Path) -> Option<PathBuf> {
    discover_llama_server_in(&managed_llama_server_dir(tools))
}

fn discover_llama_server_in(directory: &Path) -> Option<PathBuf> {
    ["llama-server", "llama-server.exe"]
        .into_iter()
        .map(|name| directory.join(name))
        .find(|path| path.is_file())
}

pub fn discover_llama_server(tools: &Path) -> Option<PathBuf> {
    discover_managed_llama_server(tools)
        .or_else(|| {
            let legacy = tools.join(llama_server_program());
            legacy.is_file().then_some(legacy)
        })
        .or_else(|| {
            std::env::var_os("PATH").and_then(|path| {
                std::env::split_paths(&path)
                    .map(|directory| directory.join(llama_server_program()))
                    .find(|candidate| candidate.is_file())
            })
        })
}

pub async fn ensure_llama_server(
    tools: PathBuf,
    backend: SdCliBackend,
    cancellation: impl Future<Output = ()> + Send,
) -> Result<PathBuf> {
    ensure_llama_server_with_force(tools, backend, cancellation, false).await
}

pub async fn ensure_llama_server_with_force(
    tools: PathBuf,
    backend: SdCliBackend,
    cancellation: impl Future<Output = ()> + Send,
    force: bool,
) -> Result<PathBuf> {
    if !force {
        if let Some(installed) = discover_managed_llama_server(&tools) {
            return Ok(installed);
        }
    }
    tokio::pin!(cancellation);
    let install = ensure_llama_server_inner(tools, backend, force);
    tokio::select! {
        biased;
        _ = &mut cancellation => Err(MeaisError::DownloadCancelled("llama-server".into())),
        result = install => result,
    }
}

async fn ensure_llama_server_inner(
    tools: PathBuf,
    backend: SdCliBackend,
    force: bool,
) -> Result<PathBuf> {
    let lock = INSTALL_LOCK.get_or_init(|| tokio::sync::Mutex::new(()));
    let _guard = lock.lock().await;
    if !force {
        if let Some(installed) = discover_managed_llama_server(&tools) {
            return Ok(installed);
        }
    }
    let client = reqwest::Client::builder()
        .user_agent(concat!("meais-chat/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(600))
        .build()?;
    let asset = current_llama_server_asset(backend)?;
    match download_and_install(&client, &tools, asset, backend, force).await {
        Ok(installed) => {
            tracing::info!(release = LLAMA_CPP_RELEASE, backend = backend.as_str(), path = %installed.display(), "Provisioned MIT llama.cpp");
            Ok(installed)
        }
        Err(primary_error) if backend == SdCliBackend::Vulkan => {
            tracing::warn!(error = %primary_error, "Vulkan llama-server installation failed; trying CPU");
            let cpu = current_llama_server_asset(SdCliBackend::Cpu)?;
            download_and_install(&client, &tools, cpu, SdCliBackend::Cpu, force).await
        }
        Err(error) => Err(error),
    }
}

async fn download_and_install(
    client: &reqwest::Client,
    tools: &Path,
    asset: LlamaServerAsset,
    backend: SdCliBackend,
    force: bool,
) -> Result<PathBuf> {
    tokio::fs::create_dir_all(tools)
        .await
        .map_err(|error| MeaisError::io(format!("creating {}", tools.display()), error))?;
    let unique = Uuid::new_v4();
    let archive = tools.join(format!(".{}-{unique}.download", asset.archive_name));
    let staging = tools.join(format!(".llama-cpp-install-{unique}"));
    let cleanup = TemporaryInstall { archive, staging };
    download_archive(client, asset, &cleanup.archive).await?;
    let verify_archive = cleanup.archive.clone();
    let install_staging = cleanup.staging.clone();
    tokio::task::spawn_blocking(move || {
        verify_archive_sha256(&verify_archive, asset)?;
        install_archive(&verify_archive, &install_staging, asset, backend)
    })
    .await??;

    let destination = managed_llama_server_dir(tools);
    if force || discover_llama_server_in(&destination).is_none() {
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
        return Ok(discover_llama_server_in(&destination).expect("checked managed llama-server"));
    }
    tokio::fs::rename(&cleanup.staging, &destination)
        .await
        .map_err(|error| {
            MeaisError::io(
                format!(
                    "installing llama-server from {} to {}",
                    cleanup.staging.display(),
                    destination.display()
                ),
                error,
            )
        })?;
    let installed = discover_managed_llama_server(tools).ok_or_else(|| {
        MeaisError::Download("the installed archive did not contain llama-server".into())
    })?;
    ManagedRuntimeStore::from_tools(tools)
        .record(
            "llama-server",
            installed.clone(),
            Some(backend.as_str().into()),
            BTreeMap::from([
                ("release".into(), LLAMA_CPP_RELEASE.into()),
                ("archive_sha256".into(), asset.sha256.into()),
            ]),
        )
        .map_err(|error| MeaisError::io("recording managed llama-server state", error))?;
    Ok(installed)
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
    asset: LlamaServerAsset,
    destination: &Path,
) -> Result<()> {
    tracing::info!(
        url = asset.url,
        archive = asset.archive_name,
        "Downloading llama-server"
    );
    let response = client.get(asset.url).send().await?.error_for_status()?;
    let mut response = response;
    let mut file = tokio::fs::File::create(destination)
        .await
        .map_err(|error| MeaisError::io(format!("creating {}", destination.display()), error))?;
    while let Some(chunk) = response.chunk().await? {
        file.write_all(&chunk)
            .await
            .map_err(|error| MeaisError::io(format!("writing {}", destination.display()), error))?;
    }
    file.flush()
        .await
        .map_err(|error| MeaisError::io(format!("flushing {}", destination.display()), error))?;
    Ok(())
}

fn verify_archive_sha256(path: &Path, asset: LlamaServerAsset) -> Result<()> {
    let mut file = fs::File::open(path)
        .map_err(|error| MeaisError::io(format!("opening {}", path.display()), error))?;
    let mut digest = Sha256::new();
    let mut size = 0_u64;
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
        if read == 0 {
            break;
        }
        size += read as u64;
        digest.update(&buffer[..read]);
    }
    if size != asset.archive_bytes {
        return Err(MeaisError::Download(format!(
            "llama-server archive size mismatch for {}: expected {}, got {size}",
            path.display(),
            asset.archive_bytes
        )));
    }
    let actual = hex::encode(digest.finalize());
    if actual != asset.sha256 {
        return Err(MeaisError::HashMismatch {
            path: path.display().to_string(),
            expected: asset.sha256.into(),
            actual,
        });
    }
    Ok(())
}

fn install_archive(
    archive: &Path,
    staging: &Path,
    asset: LlamaServerAsset,
    backend: SdCliBackend,
) -> Result<PathBuf> {
    fs::create_dir_all(staging)
        .map_err(|error| MeaisError::io(format!("creating {}", staging.display()), error))?;
    match asset.kind {
        LlamaArchiveKind::Zip => extract_zip(archive, staging)?,
        LlamaArchiveKind::TarGz => extract_tar_gz(archive, staging)?,
    }
    let binary = discover_llama_server_in(staging).ok_or_else(|| {
        MeaisError::Download("the llama.cpp archive contains no llama-server binary".into())
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).map_err(|error| {
            MeaisError::io(format!("making {} executable", binary.display()), error)
        })?;
    }
    let marker = serde_json::json!({
        "managed": true,
        "release": LLAMA_CPP_RELEASE,
        "backend": backend.as_str(),
        "archive_sha256": asset.sha256,
    });
    fs::write(
        staging.join(LLAMA_SERVER_MARKER_FILE),
        format!("{}\n", serde_json::to_string_pretty(&marker)?),
    )
    .map_err(|error| MeaisError::io("writing the llama-server installation marker", error))?;
    Ok(binary)
}

fn extract_zip(archive: &Path, staging: &Path) -> Result<()> {
    let file = fs::File::open(archive)
        .map_err(|error| MeaisError::io(format!("opening {}", archive.display()), error))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|error| {
        MeaisError::Download(format!(
            "could not read llama-server ZIP archive {}: {error}",
            archive.display()
        ))
    })?;
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index).map_err(|error| {
            MeaisError::Download(format!("invalid llama-server ZIP member: {error}"))
        })?;
        let enclosed = entry.enclosed_name().ok_or_else(|| {
            MeaisError::Download("llama-server archive contains an unsafe path".into())
        })?;
        if entry.is_dir() {
            continue;
        }
        let Some(file_name) = enclosed.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if should_extract(file_name) {
            extract_file(&mut entry, staging, file_name)?;
        }
    }
    Ok(())
}

fn extract_tar_gz(archive: &Path, staging: &Path) -> Result<()> {
    let listing = std::process::Command::new("tar")
        .args(["-tzf"])
        .arg(archive)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| MeaisError::io("listing the llama-server tar.gz archive", error))?;
    if !listing.status.success() {
        return Err(MeaisError::Download(format!(
            "could not list llama-server tar.gz archive: {}",
            String::from_utf8_lossy(&listing.stderr).trim()
        )));
    }
    for line in String::from_utf8_lossy(&listing.stdout).lines() {
        let path = Path::new(line);
        if path.is_absolute()
            || path
                .components()
                .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
        {
            return Err(MeaisError::Download(format!(
                "llama-server archive contains an unsafe path: {line}"
            )));
        }
    }
    let extracted = staging.join("archive");
    fs::create_dir_all(&extracted)
        .map_err(|error| MeaisError::io(format!("creating {}", extracted.display()), error))?;
    let output = std::process::Command::new("tar")
        .args(["-xzf"])
        .arg(archive)
        .arg("-C")
        .arg(&extracted)
        .args(["--no-same-owner", "--no-same-permissions"])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| MeaisError::io("unpacking the llama-server tar.gz archive", error))?;
    if !output.status.success() {
        return Err(MeaisError::Download(format!(
            "could not unpack llama-server tar.gz archive: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    for entry in walkdir::WalkDir::new(&extracted)
        .into_iter()
        .filter_map(std::result::Result::ok)
        .filter(|entry| entry.file_type().is_file())
    {
        let Some(file_name) = entry.path().file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if should_extract(file_name) {
            let destination = staging.join(file_name);
            if destination.exists() {
                return Err(MeaisError::Download(format!(
                    "llama-server archive contains duplicate runtime file: {file_name}"
                )));
            }
            fs::copy(entry.path(), &destination).map_err(|error| {
                MeaisError::io(format!("copying {}", destination.display()), error)
            })?;
        }
    }
    fs::remove_dir_all(&extracted)
        .map_err(|error| MeaisError::io("removing extracted llama-server directories", error))?;
    Ok(())
}

fn extract_file(reader: &mut impl std::io::Read, staging: &Path, file_name: &str) -> Result<()> {
    let destination = staging.join(file_name);
    if destination.exists() {
        return Err(MeaisError::Download(format!(
            "llama-server archive contains duplicate runtime file: {file_name}"
        )));
    }
    let mut output = fs::File::create(&destination)
        .map_err(|error| MeaisError::io(format!("creating {}", destination.display()), error))?;
    std::io::copy(reader, &mut output)
        .map_err(|error| MeaisError::io(format!("unpacking {}", destination.display()), error))?;
    Ok(())
}

fn should_extract(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    lower == "llama-server"
        || lower == "llama-server.exe"
        || lower.ends_with(".dll")
        || lower.ends_with(".dylib")
        || lower.ends_with(".so")
        || lower.contains(".so.")
        || lower == "license"
        || lower == "license.txt"
        || lower == "license.md"
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn fixture_asset(kind: LlamaArchiveKind) -> LlamaServerAsset {
        LlamaServerAsset {
            archive_name: "fixture",
            url: "file:///never-used",
            sha256: "unused",
            archive_bytes: 0,
            kind,
        }
    }

    #[test]
    fn selects_official_assets_for_every_os_and_backend() {
        for (os, backend, expected) in [
            ("windows", SdCliBackend::Cpu, "win-cpu-x64.zip"),
            ("windows", SdCliBackend::Vulkan, "win-vulkan-x64.zip"),
            ("windows", SdCliBackend::Cuda12, "win-cuda-12.4-x64.zip"),
            ("linux", SdCliBackend::Cpu, "ubuntu-x64.tar.gz"),
            ("linux", SdCliBackend::Vulkan, "ubuntu-vulkan-x64.tar.gz"),
            ("linux", SdCliBackend::Cuda12, "ubuntu-cuda-12.8-x64.tar.gz"),
            ("macos", SdCliBackend::Cpu, "macos-arm64.tar.gz"),
            ("macos", SdCliBackend::Vulkan, "macos-arm64.tar.gz"),
        ] {
            let arch = if os == "macos" { "aarch64" } else { "x86_64" };
            let asset = select_llama_server_asset(os, arch, backend).expect("supported asset");
            assert!(asset.archive_name.ends_with(expected));
            assert_eq!(asset.sha256.len(), 64);
            assert!(asset.archive_bytes > 0);
            assert!(asset.url.starts_with(RELEASE_BASE));
            assert!(!asset.archive_name.to_ascii_lowercase().contains("fp32"));
        }
        assert!(select_llama_server_asset("macos", "aarch64", SdCliBackend::Cuda12).is_err());
        assert!(select_llama_server_asset("linux", "aarch64", SdCliBackend::Cpu).is_err());
    }

    #[test]
    fn checksum_and_size_are_verified_before_extraction() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let archive = directory.path().join("fixture.zip");
        fs::write(&archive, b"abc").expect("archive");
        let asset = LlamaServerAsset {
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            archive_bytes: 3,
            ..fixture_asset(LlamaArchiveKind::Zip)
        };
        verify_archive_sha256(&archive, asset).expect("matching fixture");
        assert!(verify_archive_sha256(
            &archive,
            LlamaServerAsset {
                archive_bytes: 4,
                ..asset
            }
        )
        .is_err());
        assert!(verify_archive_sha256(
            &archive,
            LlamaServerAsset {
                sha256: "0000000000000000000000000000000000000000000000000000000000000000",
                ..asset
            }
        )
        .is_err());
        assert!(!directory.path().join("llama-cpp").exists());
    }

    #[test]
    fn zip_extraction_keeps_server_shared_libraries_and_managed_marker() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let archive = directory.path().join("fixture.zip");
        let file = fs::File::create(&archive).expect("archive");
        let mut writer = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default();
        for (name, bytes) in [
            ("bin/llama-server.exe", b"server".as_slice()),
            ("bin/ggml.dll", b"ggml".as_slice()),
            ("bin/llama.dll", b"llama".as_slice()),
            ("LICENSE.txt", b"MIT".as_slice()),
            ("bin/llama-cli.exe", b"ignored".as_slice()),
        ] {
            writer.start_file(name, options).expect("ZIP member");
            writer.write_all(bytes).expect("ZIP contents");
        }
        writer.finish().expect("ZIP");
        let staging = directory.path().join("staging");
        install_archive(
            &archive,
            &staging,
            fixture_asset(LlamaArchiveKind::Zip),
            SdCliBackend::Cuda12,
        )
        .expect("ZIP install");
        for name in [
            "llama-server.exe",
            "ggml.dll",
            "llama.dll",
            "LICENSE.txt",
            LLAMA_SERVER_MARKER_FILE,
        ] {
            assert!(staging.join(name).is_file(), "missing {name}");
        }
        assert!(!staging.join("llama-cli.exe").exists());
        let marker = fs::read_to_string(staging.join(LLAMA_SERVER_MARKER_FILE)).expect("marker");
        assert!(marker.contains("\"managed\": true"));
        assert!(marker.contains("cuda12"));
    }

    #[cfg(unix)]
    #[test]
    fn tar_gz_extraction_flattens_server_and_shared_libraries() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let input = directory.path().join("input/build/bin");
        fs::create_dir_all(&input).expect("input directory");
        fs::write(input.join("llama-server"), b"server").expect("server");
        fs::write(input.join("libggml.so.0"), b"ggml").expect("library");
        fs::write(input.join("llama-cli"), b"ignored").expect("other tool");
        fs::write(directory.path().join("input/LICENSE"), b"MIT").expect("license");
        let archive = directory.path().join("fixture.tar.gz");
        let status = std::process::Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(directory.path().join("input"))
            .arg(".")
            .status()
            .expect("tar fixture");
        assert!(status.success());
        let staging = directory.path().join("staging");
        install_archive(
            &archive,
            &staging,
            fixture_asset(LlamaArchiveKind::TarGz),
            SdCliBackend::Cpu,
        )
        .expect("tar install");
        assert!(staging.join("llama-server").is_file());
        assert!(staging.join("libggml.so.0").is_file());
        assert!(staging.join("LICENSE").is_file());
        assert!(!staging.join("llama-cli").exists());
        assert!(!staging.join("archive").exists());
    }

    #[test]
    fn existing_managed_server_skips_network_and_preserves_managed_state() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let tools = directory.path().join("tools");
        let managed = managed_llama_server_dir(&tools);
        fs::create_dir_all(&managed).expect("managed directory");
        let server = managed.join(llama_server_program());
        fs::write(&server, b"fixture").expect("server fixture");
        ManagedRuntimeStore::from_tools(&tools)
            .record(
                "llama-server",
                server.clone(),
                Some("cpu".into()),
                BTreeMap::new(),
            )
            .expect("managed state");
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let installed = runtime
            .block_on(ensure_llama_server(
                tools.clone(),
                SdCliBackend::Cpu,
                std::future::pending(),
            ))
            .expect("existing server");
        assert_eq!(installed, server);
        let state = ManagedRuntimeStore::from_tools(&tools)
            .load()
            .expect("reload state");
        assert!(state.components["llama-server"].managed);
    }

    #[test]
    fn managed_directory_is_preferred_and_legacy_tools_layout_is_found() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let tools = directory.path().join("tools");
        let legacy = tools.join(llama_server_program());
        fs::create_dir_all(&tools).expect("tools directory");
        fs::write(&legacy, b"legacy").expect("legacy binary");
        assert_eq!(discover_managed_llama_server(&tools), None);
        assert_eq!(
            discover_llama_server(&tools),
            Some(legacy.clone()),
            "legacy binary in tools is still discovered offline"
        );
        let managed_dir = managed_llama_server_dir(&tools);
        fs::create_dir_all(&managed_dir).expect("managed directory");
        let managed = managed_dir.join(llama_server_program());
        fs::write(&managed, b"managed").expect("managed binary");
        assert_eq!(discover_managed_llama_server(&tools), Some(managed.clone()));
        assert_eq!(discover_llama_server(&tools), Some(managed));
    }
}
