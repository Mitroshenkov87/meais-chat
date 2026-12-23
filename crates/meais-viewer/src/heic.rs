use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use image::DynamicImage;

use crate::{Result, ViewerError};

const BRANDS: [&[u8; 4]; 6] = [b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeicBackend {
    HeifConvert,
    Magick,
    HeifEnc,
}

impl HeicBackend {
    pub fn executable(self) -> &'static str {
        match self {
            Self::HeifConvert => "heif-convert",
            Self::Magick => "magick",
            Self::HeifEnc => "heif-enc",
        }
    }

    pub fn decodes(self) -> bool {
        matches!(self, Self::HeifConvert | Self::Magick)
    }
}

pub fn is_heic(bytes: &[u8]) -> bool {
    heic_brands(bytes).is_some()
}

pub fn heic_brands(bytes: &[u8]) -> Option<Vec<[u8; 4]>> {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    let declared = u32::from_be_bytes(bytes[0..4].try_into().ok()?) as usize;
    if declared < 16 {
        return None;
    }
    let end = declared.min(bytes.len());
    let mut found = Vec::new();
    for chunk in bytes[8..end].as_chunks::<4>().0 {
        let brand: &[u8; 4] = chunk;
        if BRANDS.contains(&brand) && !found.contains(brand) {
            found.push(*brand);
        }
    }
    (!found.is_empty()).then_some(found)
}

pub fn detect_backend() -> Option<HeicBackend> {
    [HeicBackend::HeifConvert, HeicBackend::Magick]
        .into_iter()
        .find(|backend| executable_path(backend.executable()).is_some())
}

pub fn detect_encoder() -> Option<HeicBackend> {
    executable_path(HeicBackend::HeifEnc.executable()).map(|_| HeicBackend::HeifEnc)
}

pub fn decode(path: impl AsRef<Path>) -> Result<DynamicImage> {
    let path = path.as_ref();
    let backend = detect_backend().ok_or_else(|| {
        ViewerError::UnsupportedFormat(
            "HEIC/HEIF decoding needs heif-convert or ImageMagick magick on PATH".into(),
        )
    })?;
    decode_with_backend(path, backend)
}

pub fn decode_with_backend(path: &Path, backend: HeicBackend) -> Result<DynamicImage> {
    if !backend.decodes() {
        return Err(ViewerError::UnsupportedFormat(
            "the selected HEIC backend cannot decode images".into(),
        ));
    }
    let executable = executable_path(backend.executable()).ok_or_else(|| {
        ViewerError::UnsupportedFormat(format!("{} is not available on PATH", backend.executable()))
    })?;
    let temporary = TempDirectory::new("meais-heic-decode")?;
    let output = temporary.path.join("frame.png");
    let status = match backend {
        HeicBackend::HeifConvert => Command::new(executable).arg(path).arg(&output).output(),
        HeicBackend::Magick => Command::new(executable).arg(path).arg(&output).output(),
        HeicBackend::HeifEnc => unreachable!(),
    }
    .map_err(|error| ViewerError::io("starting the HEIC decoder", error))?;
    if !status.status.success() || !output.is_file() {
        return Err(ViewerError::UnsupportedFormat(format!(
            "HEIC decoding failed: {}",
            command_detail(&status.stderr, &status.stdout)
        )));
    }
    image::open(&output).map_err(ViewerError::from)
}

pub fn encode(image: &DynamicImage, destination: impl AsRef<Path>, quality: u8) -> Result<()> {
    if !(1..=100).contains(&quality) {
        return Err(ViewerError::invalid_input(
            "HEIC quality",
            "quality must be from 1 to 100",
        ));
    }
    let executable = executable_path(HeicBackend::HeifEnc.executable()).ok_or_else(|| {
        ViewerError::UnsupportedFormat("HEIC encoding needs heif-enc on PATH".into())
    })?;
    let destination = destination.as_ref();
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| ViewerError::io("creating HEIC output directory", error))?;
    }
    let temporary = TempDirectory::new("meais-heic-encode")?;
    let source = temporary.path.join("frame.png");
    image.to_rgb8().save(&source).map_err(ViewerError::from)?;
    let status = Command::new(executable)
        .arg("-q")
        .arg(quality.to_string())
        .arg("-o")
        .arg(destination)
        .arg(&source)
        .output()
        .map_err(|error| ViewerError::io("starting the HEIC encoder", error))?;
    if !status.status.success() || !destination.is_file() {
        return Err(ViewerError::UnsupportedFormat(format!(
            "HEIC encoding failed: {}",
            command_detail(&status.stderr, &status.stdout)
        )));
    }
    Ok(())
}

fn command_detail(stderr: &[u8], stdout: &[u8]) -> String {
    let detail = if stderr.is_empty() { stdout } else { stderr };
    let detail = String::from_utf8_lossy(detail);
    let detail = detail.trim();
    if detail.is_empty() {
        "the external codec returned an error".into()
    } else {
        detail.chars().take(2000).collect()
    }
}

fn executable_path(name: &str) -> Option<PathBuf> {
    if name.contains(std::path::MAIN_SEPARATOR) {
        return Path::new(name).is_file().then(|| PathBuf::from(name));
    }
    let path = std::env::var_os("PATH")?;
    let extensions: Vec<OsString> = if cfg!(windows) {
        std::env::var_os("PATHEXT")
            .map(|value| {
                std::env::split_paths(&value)
                    .map(|path| path.into_os_string())
                    .collect()
            })
            .unwrap_or_else(|| vec![".exe".into(), ".cmd".into(), ".bat".into()])
    } else {
        vec![OsString::new()]
    };
    for folder in std::env::split_paths(&path) {
        for extension in &extensions {
            let mut candidate_name = OsString::from(name);
            candidate_name.push(extension);
            let candidate = folder.join(candidate_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

struct TempDirectory {
    path: PathBuf,
}

impl TempDirectory {
    fn new(prefix: &str) -> Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
        fs::create_dir(&path)
            .map_err(|error| ViewerError::io("creating a HEIC temporary directory", error))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::{detect_backend, heic_brands, is_heic};

    fn container(major: &[u8; 4], compatible: &[u8; 4]) -> Vec<u8> {
        let mut bytes = vec![0, 0, 0, 20, b'f', b't', b'y', b'p'];
        bytes.extend_from_slice(major);
        bytes.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(compatible);
        bytes
    }

    #[test]
    fn sniffs_major_and_compatible_brands() {
        assert!(is_heic(&container(b"heic", b"mif1")));
        assert!(is_heic(&container(b"mif1", b"heix")));
        assert!(is_heic(&container(b"hevc", b"msf1")));
        assert!(is_heic(&container(b"avif", b"mif1")));
        assert!(!is_heic(&container(b"avif", b"avis")));
        assert!(!is_heic(b"not a container"));
        assert_eq!(
            heic_brands(&container(b"heic", b"heic"))
                .expect("brands")
                .len(),
            1
        );
    }

    #[test]
    fn backend_detection_is_optional() {
        let _ = detect_backend();
    }
}
