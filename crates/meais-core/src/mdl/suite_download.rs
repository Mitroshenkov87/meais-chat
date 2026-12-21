use std::collections::BTreeMap;
use std::time::Duration;

use reqwest::header::LINK;
use serde::Deserialize;

use crate::mdl::safety::SafetyPolicy;
use crate::mdl::suite_index::{SuiteMirror, SuiteMirrorKind, SuiteModelDescriptor, SuiteModelFile};
use crate::mdl::types::validate_relative_path;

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
            match tree(source)
                .and_then(|entries| resolve_hf_remote_path(file, source.path.as_deref(), &entries))
            {
                Ok(path) => source.download_url(&path),
                Err(error) => {
                    errors.push(format!("{}: {error}", source.reference));
                    None
                }
            }
        } else {
            source.download_url(remote_path)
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
                size: 100,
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
}
