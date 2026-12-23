use std::{
    env,
    ffi::OsStr,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Duration,
};

use meais_chat_engine::CancellationToken;
use meais_core::MeaisPaths;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::{DubbingError, Result};

const FFMPEG_VERSION: &str = "n8.1.3-1018-g945159fc5b";
static INSTALL_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

#[derive(Debug, Clone, Copy)]
struct FfmpegAsset {
    archive_name: &'static str,
    archive_root: &'static str,
    url: &'static str,
    sha256: &'static str,
}

pub async fn ensure_ffmpeg(cancellation: CancellationToken) -> Result<PathBuf> {
    let paths = MeaisPaths::resolve()?;
    ensure_ffmpeg_at(paths.tools(), cancellation).await
}

pub async fn ensure_ffmpeg_at(tools: PathBuf, cancellation: CancellationToken) -> Result<PathBuf> {
    if let Some(program) = discover_ffmpeg(&tools).filter(|_| discover_ffprobe(&tools).is_some()) {
        return Ok(program);
    }
    let lock = INSTALL_LOCK.get_or_init(|| tokio::sync::Mutex::new(()));
    let _guard = lock.lock().await;
    if let Some(program) = discover_ffmpeg(&tools).filter(|_| discover_ffprobe(&tools).is_some()) {
        return Ok(program);
    }
    if cancellation.is_cancelled() {
        return Err(DubbingError::Cancelled);
    }
    let asset = current_asset()?;
    tokio::fs::create_dir_all(&tools)
        .await
        .map_err(|error| DubbingError::io(format!("creating {}", tools.display()), error))?;
    let unique = Uuid::new_v4();
    let archive = tools.join(format!(".{}-{unique}.download", asset.archive_name));
    let staging = tools.join(format!(".ffmpeg-install-{unique}"));
    let client = reqwest::Client::builder()
        .user_agent(concat!("meais-chat/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|error| {
            DubbingError::Media(format!("could not initialize the ffmpeg download: {error}"))
        })?;
    let download_result = tokio::select! {
        _ = cancellation.cancelled() => {
            cleanup_download(&archive, &staging).await;
            return Err(DubbingError::Cancelled);
        }
        result = download_archive(&client, asset.url, &archive) => result,
    };
    if let Err(error) = download_result {
        cleanup_download(&archive, &staging).await;
        return Err(error);
    }

    let verify_archive = archive.clone();
    let install_staging = staging.clone();
    let install_tools = tools.clone();
    let result = tokio::task::spawn_blocking(move || {
        verify_sha256(&verify_archive, asset.sha256)?;
        install_archive(&verify_archive, &install_staging, &install_tools, asset)
    })
    .await;
    cleanup_download(&archive, &staging).await;
    let installed = result??;
    tracing::info!(
        version = FFMPEG_VERSION,
        path = %installed.display(),
        "Provisioned LGPL ffmpeg"
    );
    Ok(installed)
}

pub fn discover_ffmpeg(tools: &Path) -> Option<PathBuf> {
    let path = env::var_os("PATH");
    discover_ffmpeg_with(tools, path.as_deref(), &common_ffmpeg_paths())
}

pub fn discover_ffprobe(tools: &Path) -> Option<PathBuf> {
    let path = env::var_os("PATH");
    let common = common_ffmpeg_paths()
        .into_iter()
        .map(|mut path| {
            path.set_file_name(ffprobe_program());
            path
        })
        .collect::<Vec<_>>();
    discover_program_with(tools, path.as_deref(), &common, ffprobe_program())
}

fn discover_ffmpeg_with(tools: &Path, path: Option<&OsStr>, common: &[PathBuf]) -> Option<PathBuf> {
    discover_program_with(tools, path, common, ffmpeg_program())
}

fn discover_program_with(
    tools: &Path,
    path: Option<&OsStr>,
    common: &[PathBuf],
    program: &str,
) -> Option<PathBuf> {
    let installed = tools.join(program);
    if installed.is_file() {
        return Some(installed);
    }
    if let Some(path) = path {
        for directory in env::split_paths(path) {
            let candidate = directory.join(program);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    common.iter().find(|candidate| candidate.is_file()).cloned()
}

fn common_ffmpeg_paths() -> Vec<PathBuf> {
    if cfg!(windows) {
        vec![PathBuf::from("C:\\ffmpeg\\bin\\ffmpeg.exe")]
    } else {
        [
            "/usr/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "/opt/homebrew/bin/ffmpeg",
            "/snap/bin/ffmpeg",
        ]
        .into_iter()
        .map(PathBuf::from)
        .collect()
    }
}

fn ffmpeg_program() -> &'static str {
    if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

fn ffprobe_program() -> &'static str {
    if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    }
}

async fn download_archive(client: &reqwest::Client, url: &str, destination: &Path) -> Result<()> {
    let response = client.get(url).send().await.map_err(|error| {
        DubbingError::Media(format!("could not download ffmpeg from {url}: {error}"))
    })?;
    let mut response = response.error_for_status().map_err(|error| {
        DubbingError::Media(format!("could not download ffmpeg from {url}: {error}"))
    })?;
    let mut file = tokio::fs::File::create(destination)
        .await
        .map_err(|error| {
            DubbingError::io(
                format!("creating ffmpeg download {}", destination.display()),
                error,
            )
        })?;
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        DubbingError::Media(format!("could not download ffmpeg from {url}: {error}"))
    })? {
        file.write_all(&chunk).await.map_err(|error| {
            DubbingError::io(
                format!("writing ffmpeg download {}", destination.display()),
                error,
            )
        })?;
    }
    file.flush().await.map_err(|error| {
        DubbingError::io(
            format!("flushing ffmpeg download {}", destination.display()),
            error,
        )
    })?;
    Ok(())
}

fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    let mut file = fs::File::open(path)
        .map_err(|error| DubbingError::io(format!("opening {}", path.display()), error))?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let actual = hex::encode(digest.finalize());
    if actual != expected {
        return Err(DubbingError::Media(format!(
            "ffmpeg download SHA-256 mismatch for {}: expected {expected}, got {actual}",
            path.display()
        )));
    }
    Ok(())
}

fn install_archive(
    archive: &Path,
    staging: &Path,
    tools: &Path,
    asset: FfmpegAsset,
) -> Result<PathBuf> {
    fs::create_dir_all(staging)
        .map_err(|error| DubbingError::io(format!("creating {}", staging.display()), error))?;
    extract_archive(archive, staging, asset)?;
    let root = staging.join(asset.archive_root);
    for program in [ffmpeg_program(), ffprobe_program()] {
        let source_binary = root.join("bin").join(program);
        let staged_binary = staging.join(program);
        copy_file(&source_binary, &staged_binary)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&staged_binary, fs::Permissions::from_mode(0o755)).map_err(
                |error| {
                    DubbingError::io(
                        format!("making {} executable", staged_binary.display()),
                        error,
                    )
                },
            )?;
        }
        let installed = tools.join(program);
        if !installed.is_file() {
            fs::rename(&staged_binary, &installed).map_err(|error| {
                DubbingError::io(
                    format!(
                        "installing media tool from {} to {}",
                        staged_binary.display(),
                        installed.display()
                    ),
                    error,
                )
            })?;
        }
    }
    let source_license = root.join("LICENSE.txt");
    copy_file(&source_license, &tools.join("ffmpeg-LICENSE.txt"))?;
    Ok(tools.join(ffmpeg_program()))
}

fn copy_file(source: &Path, destination: &Path) -> Result<()> {
    fs::copy(source, destination).map_err(|error| {
        DubbingError::io(
            format!("copying {} to {}", source.display(), destination.display()),
            error,
        )
    })?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn extract_archive(archive: &Path, staging: &Path, asset: FfmpegAsset) -> Result<()> {
    let output = std::process::Command::new("tar")
        .arg("-xJf")
        .arg(archive)
        .arg("-C")
        .arg(staging)
        .arg(format!("{}/bin/ffmpeg", asset.archive_root))
        .arg(format!("{}/bin/ffprobe", asset.archive_root))
        .arg(format!("{}/LICENSE.txt", asset.archive_root))
        .output()
        .map_err(|error| DubbingError::io("running tar to unpack the ffmpeg download", error))?;
    if !output.status.success() {
        return Err(DubbingError::Media(format!(
            "could not unpack the verified ffmpeg archive {}: {}",
            archive.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn extract_archive(archive: &Path, staging: &Path, asset: FfmpegAsset) -> Result<()> {
    use std::io::Write;

    let file = fs::File::open(archive)
        .map_err(|error| DubbingError::io(format!("opening {}", archive.display()), error))?;
    let mut zip = zip::ZipArchive::new(file)
        .map_err(|error| DubbingError::parse("ffmpeg ZIP archive", error.to_string()))?;
    let binary_members = [
        format!("{}/bin/ffmpeg.exe", asset.archive_root),
        format!("{}/bin/ffprobe.exe", asset.archive_root),
    ];
    let license_member = format!("{}/LICENSE.txt", asset.archive_root);
    for index in 0..zip.len() {
        let mut entry = zip
            .by_index(index)
            .map_err(|error| DubbingError::parse("ffmpeg ZIP archive", error.to_string()))?;
        let name = entry
            .name()
            .map_err(|error| DubbingError::parse("ffmpeg ZIP archive", error.to_string()))?
            .replace('\\', "/");
        if !binary_members.contains(&name) && name != license_member {
            continue;
        }
        let destination = staging.join(name);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                DubbingError::io(format!("creating {}", parent.display()), error)
            })?;
        }
        let mut output = fs::File::create(&destination).map_err(|error| {
            DubbingError::io(format!("creating {}", destination.display()), error)
        })?;
        std::io::copy(&mut entry, &mut output).map_err(|error| {
            DubbingError::io(format!("unpacking {}", destination.display()), error)
        })?;
        output.flush().map_err(|error| {
            DubbingError::io(format!("flushing {}", destination.display()), error)
        })?;
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn current_asset() -> Result<FfmpegAsset> {
    Ok(FfmpegAsset {
        archive_name: "ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-8.1.tar.xz",
        archive_root: "ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-8.1",
        url: "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-8.1.tar.xz",
        sha256: "254dbd9798cfd2248168239121a3385f06c6d41919051ebe11a5317c2ac2af5e",
    })
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn current_asset() -> Result<FfmpegAsset> {
    Ok(FfmpegAsset {
        archive_name: "ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-8.1.zip",
        archive_root: "ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-8.1",
        url: "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-8.1.zip",
        sha256: "a38f0e8a61686838186ac51e7b81afe3e23a5950b5e9346b38114689da8e02bc",
    })
}

#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
)))]
fn current_asset() -> Result<FfmpegAsset> {
    Err(DubbingError::Media(format!(
        "automatic ffmpeg provisioning is unavailable for {} {}; install ffmpeg on PATH",
        std::env::consts::OS,
        std::env::consts::ARCH
    )))
}

async fn cleanup_download(archive: &Path, staging: &Path) {
    let _ = tokio::fs::remove_file(archive).await;
    let _ = tokio::fs::remove_dir_all(staging).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_uses_tools_path_and_common_locations_in_order() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let tools = directory.path().join("tools");
        let path_dir = directory.path().join("path");
        let common_dir = directory.path().join("common");
        for folder in [&tools, &path_dir, &common_dir] {
            fs::create_dir_all(folder).expect("directory");
        }
        let in_tools = tools.join(ffmpeg_program());
        let in_path = path_dir.join(ffmpeg_program());
        let in_common = common_dir.join(ffmpeg_program());
        for program in [&in_tools, &in_path, &in_common] {
            fs::write(program, b"fixture").expect("program fixture");
        }
        let path = env::join_paths([path_dir.as_os_str()]).expect("PATH");
        let common = vec![in_common.clone()];
        assert_eq!(
            discover_ffmpeg_with(&tools, Some(&path), &common),
            Some(in_tools.clone())
        );
        fs::remove_file(in_tools).expect("remove tools fixture");
        assert_eq!(
            discover_ffmpeg_with(&tools, Some(&path), &common),
            Some(in_path.clone())
        );
        fs::remove_file(in_path).expect("remove PATH fixture");
        assert_eq!(
            discover_ffmpeg_with(&tools, Some(&path), &common),
            Some(in_common)
        );
    }

    #[test]
    fn sha256_verification_rejects_a_mismatched_download() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let archive = directory.path().join("ffmpeg.tar.xz");
        fs::write(&archive, b"not the expected archive").expect("archive fixture");
        let error = verify_sha256(&archive, &"0".repeat(64)).expect_err("hash mismatch");
        assert!(error
            .to_string()
            .contains("ffmpeg download SHA-256 mismatch"));
        assert!(!directory.path().join("ffmpeg").exists());
    }

    #[test]
    fn sha256_verification_accepts_the_pinned_digest() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let archive = directory.path().join("ffmpeg.tar.xz");
        fs::write(&archive, b"abc").expect("archive fixture");
        verify_sha256(
            &archive,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        .expect("matching hash");
    }
}
