use std::collections::BTreeMap;
use std::time::Duration;

use reqwest::header::LINK;
use serde::Deserialize;

use crate::mdl::safety::SafetyPolicy;
use crate::mdl::suite_index::{SuiteMirror, SuiteMirrorKind, SuiteModelDescriptor, SuiteModelFile};
use crate::mdl::types::validate_relative_path;
use crate::MeaisError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteRemoteFile {
    pub path: String,
    pub size: u64,
    pub lfs_oid: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<HfLfs>,
}

#[derive(Debug, Deserialize)]
struct HfLfs {
    oid: String,
}

pub struct SuiteSourceResolver {
    client: reqwest::blocking::Client,
    safety: SafetyPolicy,
    trees: BTreeMap<String, Result<Vec<SuiteRemoteFile>, String>>,
}

impl Default for SuiteSourceResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl SuiteSourceResolver {
    pub fn new() -> Self {
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("meais-chat/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(20))
            .build()
            .expect("the suite metadata client configuration is valid");
        Self {
            client,
            safety: SafetyPolicy::default(),
            trees: BTreeMap::new(),
        }
    }

    pub fn resolve_file(
        &mut self,
        descriptor: &SuiteModelDescriptor,
        file: &SuiteModelFile,
    ) -> Result<String, String> {
        resolve_suite_file_with(descriptor, file, |source| self.hf_tree(source))
    }

    fn hf_tree(&mut self, source: &SuiteMirror) -> Result<Vec<SuiteRemoteFile>, String> {
        let revision = source.revision.as_deref().unwrap_or("").trim();
        let revision = if revision.is_empty() {
            "main"
        } else {
            revision
        };
        let key = format!("{}@{revision}", source.reference);
        if !self.trees.contains_key(&key) {
            let result = self.fetch_hf_tree(&source.reference, revision);
            self.trees.insert(key.clone(), result);
        }
        self.trees[&key].clone()
    }

    fn fetch_hf_tree(&self, repo: &str, revision: &str) -> Result<Vec<SuiteRemoteFile>, String> {
        let mut url = format!(
            "https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true&limit=1000"
        );
        let mut files = Vec::new();
        for _ in 0..100 {
            let checked = self.safety.check(&url).map_err(|error| error.to_string())?;
            let response = self
                .client
                .get(checked)
                .send()
                .and_then(reqwest::blocking::Response::error_for_status)
                .map_err(|error| {
                    format!("reading Hugging Face tree for {repo}@{revision}: {error}")
                })?;
            let next = response
                .headers()
                .get(LINK)
                .and_then(|value| value.to_str().ok())
                .and_then(next_link);
            let entries = response.json::<Vec<HfTreeEntry>>().map_err(|error| {
                format!("parsing Hugging Face tree for {repo}@{revision}: {error}")
            })?;
            files.extend(
                entries
                    .into_iter()
                    .filter(|entry| entry.kind == "file")
                    .map(|entry| SuiteRemoteFile {
                        path: entry.path,
                        size: entry.size,
                        lfs_oid: entry.lfs.map(|lfs| lfs.oid),
                    }),
            );
            if let Some(next) = next {
                url = next;
            } else {
                return Ok(files);
            }
        }
        Err(format!(
            "Hugging Face tree for {repo}@{revision} has too many pages"
        ))
    }
}

pub fn resolve_suite_file_with<F>(
    descriptor: &SuiteModelDescriptor,
    file: &SuiteModelFile,
    mut tree: F,
) -> Result<String, String>
where
    F: FnMut(&SuiteMirror) -> Result<Vec<SuiteRemoteFile>, String>,
{
    let sources = if file.sources.is_empty() {
        &descriptor.mirrors
    } else {
        &file.sources
    };
    let mut errors = Vec::new();
    for source in sources {
        if source.kind == SuiteMirrorKind::P2p {
            // P2P uses its magnetic identity and only runs after normal HTTP
            // sources fail (DownloadQueue); it's not a remote HTTP URL.
            continue;
        }
        // Never use the upstream full-precision Z-Image-Turbo files as a fallback.
        if source
            .reference
            .eq_ignore_ascii_case("Tongyi-MAI/Z-Image-Turbo")
        {
            errors.push(format!(
                "{}: upstream full-precision source is not used",
                source.reference
            ));
            continue;
        }
        let remote_path = source.path.as_deref().unwrap_or(&file.path);
        let url = if source.kind == SuiteMirrorKind::Hf {
            match tree(source).and_then(|entries| {
                let path = resolve_hf_remote_path(file, source.path.as_deref(), &entries)?;
                validate_z_image_remote_path(file, &path, &source.reference)?;
                Ok(path)
            }) {
                Ok(path) => source.download_url(&path),
                Err(error) => {
                    errors.push(format!("{}: {error}", source.reference));
                    None
                }
            }
        } else {
            match validate_z_image_remote_path(file, remote_path, &source.reference) {
                Ok(()) => source.download_url(remote_path),
                Err(error) => {
                    errors.push(format!("{}: {error}", source.reference));
                    None
                }
            }
        };
        if let Some(url) = url {
            return Ok(url);
        }
    }
    if errors.is_empty() {
        errors.push("no downloadable sources are declared".into());
    }
    Err(format!(
        "file `{}` is unavailable: {}; no unverified root-path fallback was used",
        file.path,
        errors.join("; ")
    ))
}

pub fn resolve_hf_remote_path(
    file: &SuiteModelFile,
    requested_path: Option<&str>,
    entries: &[SuiteRemoteFile],
) -> Result<String, String> {
    if let Some(path) = requested_path {
        let entry = entries
            .iter()
            .find(|entry| entry.path == path)
            .ok_or_else(|| format!("remote path `{path}` does not exist"))?;
        validate_candidate(file, entry)?;
        validate_relative_path(&entry.path).map_err(|error| error.to_string())?;
        return Ok(entry.path.clone());
    }

    let mut matches = entries
        .iter()
        .filter(|entry| {
            entry.size == file.size
                && entry
                    .lfs_oid
                    .as_deref()
                    .is_some_and(|oid| oid.eq_ignore_ascii_case(&file.sha256))
        })
        .collect::<Vec<_>>();
    matches.sort_by(|left, right| left.path.cmp(&right.path));
    if let Some(entry) = matches.first() {
        validate_relative_path(&entry.path).map_err(|error| error.to_string())?;
        return Ok(entry.path.clone());
    }

    let plain = entries.iter().find(|entry| {
        entry.path == file.path && entry.size == file.size && entry.lfs_oid.is_none()
    });
    // A declared root path is not a fallback guess. Prefer it when its remote
    // size matches, even if another variant has the same unhashed size. The
    // download queue still verifies the descriptor's SHA-256.
    if let Some(entry) = plain {
        validate_relative_path(&entry.path).map_err(|error| error.to_string())?;
        return Ok(entry.path.clone());
    }

    let plain_matches = entries
        .iter()
        .filter(|entry| entry.size == file.size && entry.lfs_oid.is_none())
        .collect::<Vec<_>>();
    let alternate_plain = plain_matches
        .iter()
        .filter(|entry| entry.path != file.path)
        .copied()
        .collect::<Vec<_>>();
    let plain = match (plain_matches.as_slice(), alternate_plain.as_slice()) {
        ([entry], _) | (_, [entry]) => Some(*entry),
        ([], _) => None,
        _ => {
            return Err(format!(
                "multiple plain remote files have expected size {}; SHA-256 cannot disambiguate them from tree metadata",
                file.size
            ));
        }
    };
    if let Some(entry) = plain {
        validate_relative_path(&entry.path).map_err(|error| error.to_string())?;
        return Ok(entry.path.clone());
    }

    if let Some(entry) = entries.iter().find(|entry| entry.path == file.path) {
        return Err(format!(
            "candidate `{}` has size {} and LFS SHA `{}`, expected size {} and SHA `{}`",
            entry.path,
            entry.size,
            entry.lfs_oid.as_deref().unwrap_or("not LFS"),
            file.size,
            file.sha256
        ));
    }
    Err(format!(
        "no remote file has expected size {} and SHA-256 {}",
        file.size, file.sha256
    ))
}

fn validate_candidate(file: &SuiteModelFile, candidate: &SuiteRemoteFile) -> Result<(), String> {
    if candidate.size != file.size {
        return Err(format!(
            "candidate `{}` has size {}, expected {}",
            candidate.path, candidate.size, file.size
        ));
    }
    if let Some(oid) = &candidate.lfs_oid {
        if !oid.eq_ignore_ascii_case(&file.sha256) {
            return Err(format!(
                "candidate `{}` has LFS SHA `{oid}`, expected `{}`",
                candidate.path, file.sha256
            ));
        }
    }
    Ok(())
}

fn next_link(link: &str) -> Option<String> {
    link.split(',').find_map(|part| {
        let mut sections = part.trim().split(';');
        let target = sections.next()?.trim();
        if sections.any(|section| section.trim() == "rel=\"next\"")
            && target.starts_with('<')
            && target.ends_with('>')
        {
            Some(target[1..target.len() - 1].to_owned())
        } else {
            None
        }
    })
}

/// Sources for a single catalog file, resolved in download order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SuiteFileSource {
    Http(String),
    P2p(crate::mdl::P2pFallbackSpec),
}

/// Without a signed descriptor, callers are never given an untrusted magnet.
pub fn suite_file_sources(
    descriptor: &crate::mdl::SuiteModelDescriptor,
    relative_file: &str,
) -> crate::Result<Vec<SuiteFileSource>> {
    let mut resolver = SuiteSourceResolver::new();
    suite_file_sources_with(descriptor, relative_file, |source| resolver.hf_tree(source))
}

/// Build every source with the same remote verification used by the setup
/// planner. In particular, never use a nominal root path for an FP8 shard.
pub fn suite_file_sources_with<F>(
    descriptor: &crate::mdl::SuiteModelDescriptor,
    relative_file: &str,
    mut tree: F,
) -> crate::Result<Vec<SuiteFileSource>>
where
    F: FnMut(&SuiteMirror) -> Result<Vec<SuiteRemoteFile>, String>,
{
    let file = descriptor
        .files
        .iter()
        .find(|file| file.path == relative_file)
        .ok_or_else(|| {
            MeaisError::InvalidModelSelection(format!(
                "missing signed suite file `{relative_file}`"
            ))
        })?;
    let mut sources = Vec::new();
    let mirrors = if file.sources.is_empty() {
        &descriptor.mirrors
    } else {
        &file.sources
    };
    let mut errors = Vec::new();
    for mirror in mirrors {
        if mirror.kind == SuiteMirrorKind::P2p
            || mirror
                .reference
                .eq_ignore_ascii_case("Tongyi-MAI/Z-Image-Turbo")
        {
            continue;
        }
        let path = if mirror.kind == SuiteMirrorKind::Hf {
            tree(mirror)
                .and_then(|entries| resolve_hf_remote_path(file, mirror.path.as_deref(), &entries))
        } else {
            Ok(mirror
                .path
                .clone()
                .unwrap_or_else(|| relative_file.to_owned()))
        }
        .and_then(|path| {
            validate_z_image_remote_path(file, &path, &mirror.reference)?;
            Ok(path)
        });
        match path {
            Ok(path) => {
                if let Some(url) = mirror.download_url(&path) {
                    sources.push(SuiteFileSource::Http(url));
                }
            }
            Err(error) => errors.push(format!("{}: {error}", mirror.reference)),
        }
    }
    if sources.is_empty() && !errors.is_empty() {
        return Err(MeaisError::InvalidModelSelection(format!(
            "file `{relative_file}` has no verified sources: {}",
            errors.join("; ")
        )));
    }
    if let Some(spec) = crate::mdl::P2pFallbackSpec::from_signed_file(descriptor, relative_file)? {
        sources.push(SuiteFileSource::P2p(spec));
    }
    Ok(sources)
}

fn validate_z_image_remote_path(
    file: &SuiteModelFile,
    path: &str,
    source: &str,
) -> Result<(), String> {
    // The shared quantized mirror stores FP32 weights at the transformer and
    // text-encoder roots. Its fp8 tree is the only permissible weight source.
    // Dedicated BF16 mirrors still use root weights, verified by size and SHA.
    if source.eq_ignore_ascii_case("Mitroshenkov87/meais-mirror-z-image-turbo")
        && (file.path.starts_with("transformer/") || file.path.starts_with("text_encoder/"))
        && file.path.ends_with(".safetensors")
        && path == file.path
    {
        return Err(format!(
            "refusing full-precision root candidate `{path}` from source `{source}`"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file() -> SuiteModelFile {
        SuiteModelFile {
            path: "transformer/weights.safetensors".into(),
            size: 100,
            sha256: "ab".repeat(32),
            sources: Vec::new(),
        }
    }

    #[test]
    fn lfs_sha_selects_quantized_path_instead_of_full_precision_root() {
        let entries = vec![
            SuiteRemoteFile {
                path: file().path,
                size: 400,
                lfs_oid: Some("cd".repeat(32)),
            },
            SuiteRemoteFile {
                path: format!("fp8/{}", file().path),
                size: 100,
                lfs_oid: Some("ab".repeat(32)),
            },
        ];
        assert_eq!(
            resolve_hf_remote_path(&file(), None, &entries).as_deref(),
            Ok("fp8/transformer/weights.safetensors")
        );
    }

    #[test]
    fn size_and_sha_mismatch_never_falls_back_to_root() {
        let entries = vec![SuiteRemoteFile {
            path: file().path,
            size: 400,
            lfs_oid: Some("cd".repeat(32)),
        }];
        let error = resolve_hf_remote_path(&file(), None, &entries).expect_err("wrong root file");
        assert!(error.contains("expected size 100"));
        assert!(error.contains(&file().sha256));
    }

    #[test]
    fn quantized_plain_file_wins_over_same_size_root_candidate() {
        let entries = vec![
            SuiteRemoteFile {
                path: file().path,
                size: 400,
                lfs_oid: None,
            },
            SuiteRemoteFile {
                path: format!("fp8/{}", file().path),
                size: 100,
                lfs_oid: None,
            },
        ];
        assert_eq!(
            resolve_hf_remote_path(&file(), None, &entries).as_deref(),
            Ok("fp8/transformer/weights.safetensors")
        );
    }

    #[test]
    fn matching_declared_plain_path_wins_over_an_ambiguous_variant() {
        let entries = vec![
            SuiteRemoteFile {
                path: file().path,
                size: 100,
                lfs_oid: None,
            },
            SuiteRemoteFile {
                path: "voice/weights.safetensors".into(),
                size: 100,
                lfs_oid: None,
            },
        ];
        assert_eq!(
            resolve_hf_remote_path(&file(), None, &entries).as_deref(),
            Ok(file().path.as_str())
        );
    }

    #[test]
    fn same_size_lfs_file_with_wrong_sha_is_rejected() {
        let entries = vec![SuiteRemoteFile {
            path: file().path,
            size: 100,
            lfs_oid: Some("cd".repeat(32)),
        }];
        assert!(resolve_hf_remote_path(&file(), None, &entries).is_err());
    }

    #[test]
    fn plain_declared_path_requires_expected_size() {
        let entries = vec![SuiteRemoteFile {
            path: file().path,
            size: 100,
            lfs_oid: None,
        }];
        assert_eq!(
            resolve_hf_remote_path(&file(), None, &entries).as_deref(),
            Ok(file().path.as_str())
        );
        let wrong = vec![SuiteRemoteFile {
            size: 101,
            ..entries[0].clone()
        }];
        assert!(resolve_hf_remote_path(&file(), None, &wrong).is_err());
    }

    #[test]
    fn turbo_16gb_suite_files_only_resolve_verified_fp8_paths() {
        let catalog = crate::mdl::SuiteCatalog::bundled().expect("bundled catalog");
        let descriptor = catalog
            .model("z-image-turbo-bf16-16gb")
            .expect("16 GB descriptor");
        let transformer = descriptor
            .files
            .iter()
            .find(|file| {
                file.path == "transformer/diffusion_pytorch_model-00001-of-00003.safetensors"
            })
            .expect("transformer file");
        let text_encoder = descriptor
            .files
            .iter()
            .find(|file| file.path == "text_encoder/model-00001-of-00003.safetensors")
            .expect("text encoder file");
        for file in [transformer.clone(), text_encoder.clone()] {
            let entries = vec![
                SuiteRemoteFile {
                    path: file.path.clone(),
                    size: file.size.saturating_add(1),
                    lfs_oid: Some("cd".repeat(32)),
                },
                SuiteRemoteFile {
                    path: format!("fp8/{}", file.path),
                    size: file.size,
                    lfs_oid: Some(file.sha256.clone()),
                },
            ];
            let url = resolve_suite_file_with(descriptor, &file, |_| Ok(entries.clone()))
                .expect("verified quantized source");
            assert!(url.contains("/fp8/"), "must use fp8 path: {url}");
            let sources = suite_file_sources_with(descriptor, &file.path, |_| Ok(entries.clone()))
                .expect("download queue source");
            assert!(sources.iter().any(|source| matches!(source,
                SuiteFileSource::Http(url) if url.contains("/fp8/"))));
        }
    }

    #[test]
    fn quantized_z_image_rejects_even_a_same_hash_root_candidate() {
        let descriptor: SuiteModelDescriptor = serde_json::from_value(serde_json::json!({
            "schema": "meais-model/1", "id": "z-image-turbo-bf16",
            "display_name": "Z Image", "task": "text-to-image", "license": "apache-2.0",
            "mirrors": [{"kind": "hf", "ref": "Mitroshenkov87/meais-mirror-z-image-turbo"}],
            "tier": {"min_vram_gib": 16, "recommended_vram_gib": 16, "gpu_min_cc": 80},
            "files": [file()]
        }))
        .expect("quantized descriptor");
        let root = vec![SuiteRemoteFile {
            path: file().path,
            size: file().size,
            lfs_oid: Some("ab".repeat(32)),
        }];
        let error = resolve_suite_file_with(&descriptor, &file(), |_| Ok(root.clone()))
            .expect_err("the root transformer weights must not be used");
        assert!(error.contains("full-precision root"));
    }

    #[test]
    fn suite_file_sources_keep_http_before_a_signed_p2p_fallback() {
        let mut descriptor: SuiteModelDescriptor = serde_json::from_value(serde_json::json!({
            "schema": "meais-model/1",
            "id": "test-model",
            "display_name": "Test",
            "task": "chat",
            "license": "MIT",
            "tier": {"min_vram_gib": 0, "recommended_vram_gib": 0, "gpu_min_cc": 0},
            "mirrors": [
                {"kind": "hf", "ref": "example/model"},
                {"kind": "p2p", "ref": "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567"}
            ],
            "files": [{"path": "weights.gguf", "size": 6, "sha256": "ab".repeat(32), "sources": []}]
        }))
        .unwrap();
        let sources = suite_file_sources_with(&descriptor, "weights.gguf", |_| {
            Ok(vec![SuiteRemoteFile {
                path: "weights.gguf".into(),
                size: 6,
                lfs_oid: Some("ab".repeat(32)),
            }])
        })
        .unwrap();
        assert_eq!(sources.len(), 2);
        assert!(matches!(sources[0], SuiteFileSource::Http(_)));
        assert!(matches!(sources[1], SuiteFileSource::P2p(_)));

        descriptor.mirrors.remove(0);
        let sources = suite_file_sources_with(&descriptor, "weights.gguf", |_| {
            Ok(vec![SuiteRemoteFile {
                path: "weights.gguf".into(),
                size: 6,
                lfs_oid: Some("ab".repeat(32)),
            }])
        })
        .unwrap();
        assert!(matches!(sources.as_slice(), [SuiteFileSource::P2p(_)]));
    }
}
