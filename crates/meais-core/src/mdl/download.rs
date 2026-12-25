use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use reqwest::header::{LOCATION, RANGE};
use reqwest::{StatusCode, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::fs::{File, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{mpsc, Mutex};
use uuid::Uuid;

use crate::mdl::safety::SafetyPolicy;
use crate::{MeaisError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJob {
    pub id: Uuid,
    pub model_id: String,
    pub url: String,
    pub destination: PathBuf,
    pub sha256: String,
    pub expected_size: Option<u64>,
    /// Only populated from a previously Ed25519-verified suite descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p2p_fallback: Option<crate::mdl::P2pFallbackSpec>,
    pub downloaded_bytes: u64,
    pub status: DownloadStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub error: Option<String>,
}

impl DownloadJob {
    pub fn new(
        model_id: impl Into<String>,
        url: impl Into<String>,
        destination: impl Into<PathBuf>,
        sha256: impl Into<String>,
        expected_size: Option<u64>,
    ) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            model_id: model_id.into(),
            url: url.into(),
            destination: destination.into(),
            sha256: sha256.into().to_ascii_lowercase(),
            expected_size,
            p2p_fallback: None,
            downloaded_bytes: 0,
            status: DownloadStatus::Queued,
            created_at: now,
            updated_at: now,
            error: None,
        }
    }

    #[must_use]
    pub fn with_p2p_fallback(mut self, fallback: Option<crate::mdl::P2pFallbackSpec>) -> Self {
        self.p2p_fallback = fallback;
        self
    }

    pub fn try_with_suite_source(
        self,
        descriptor: &crate::mdl::SuiteModelDescriptor,
        relative_file: &str,
    ) -> crate::Result<Self> {
        Ok(
            self.with_p2p_fallback(crate::mdl::P2pFallbackSpec::from_signed_file(
                descriptor,
                relative_file,
            )?),
        )
    }

    pub fn partial_path(&self) -> PathBuf {
        let mut name: OsString = self
            .destination
            .file_name()
            .unwrap_or_else(|| "download".as_ref())
            .into();
        name.push(".part");
        self.destination.with_file_name(name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub job_id: Uuid,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

#[derive(Clone)]
pub struct DownloadQueue {
    client: reqwest::Client,
    safety: SafetyPolicy,
    jobs: Arc<Mutex<BTreeMap<Uuid, DownloadJob>>>,
    cancellations: Arc<Mutex<BTreeSet<Uuid>>>,
    p2p_config: crate::mdl::P2pConfig,
}

impl Default for DownloadQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl DownloadQueue {
    pub fn new() -> Self {
        Self::with_safety_policy(SafetyPolicy::default())
    }

    pub fn with_client(client: reqwest::Client) -> Self {
        Self::with_client_and_safety_policy(client, SafetyPolicy::default())
    }

    pub fn with_safety_policy(safety: SafetyPolicy) -> Self {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("the default HTTP client configuration is valid");
        Self::with_client_and_safety_policy(client, safety)
    }

    pub fn with_client_and_safety_policy(client: reqwest::Client, safety: SafetyPolicy) -> Self {
        Self {
            client,
            safety,
            jobs: Arc::new(Mutex::new(BTreeMap::new())),
            cancellations: Arc::new(Mutex::new(BTreeSet::new())),
            p2p_config: crate::mdl::P2pConfig::default(),
        }
    }

    pub fn allow_insecure_local_for_tests() -> Self {
        Self::with_safety_policy(SafetyPolicy::loopback())
    }

    pub fn set_p2p_config(&mut self, config: crate::mdl::P2pConfig) {
        self.p2p_config = config;
    }

    pub fn safety_policy(&self) -> &SafetyPolicy {
        &self.safety
    }

    pub async fn enqueue(&self, mut job: DownloadJob) -> Uuid {
        job.status = DownloadStatus::Queued;
        job.error = None;
        job.updated_at = Utc::now();
        let id = job.id;
        self.jobs.lock().await.insert(id, job);
        id
    }

    pub async fn jobs(&self) -> Vec<DownloadJob> {
        self.jobs.lock().await.values().cloned().collect()
    }

    pub async fn job(&self, id: Uuid) -> Option<DownloadJob> {
        self.jobs.lock().await.get(&id).cloned()
    }

    pub async fn cancel(&self, id: Uuid) -> Result<()> {
        if !self.jobs.lock().await.contains_key(&id) {
            return Err(MeaisError::DownloadNotFound(id.to_string()));
        }
        self.cancellations.lock().await.insert(id);
        Ok(())
    }

    pub async fn run(
        &self,
        id: Uuid,
        progress: Option<mpsc::Sender<DownloadProgress>>,
    ) -> Result<DownloadJob> {
        let mut job = self
            .job(id)
            .await
            .ok_or_else(|| MeaisError::DownloadNotFound(id.to_string()))?;
        if job.status == DownloadStatus::Running {
            return Err(MeaisError::Download(format!(
                "job `{id}` is already running"
            )));
        }
        if self.cancellations.lock().await.remove(&id) {
            job.status = DownloadStatus::Cancelled;
            job.updated_at = Utc::now();
            job.error = Some("cancelled before download started".into());
            self.save_job(job).await;
            return Err(MeaisError::DownloadCancelled(id.to_string()));
        }
        job.status = DownloadStatus::Running;
        job.error = None;
        job.updated_at = Utc::now();
        self.save_job(job.clone()).await;

        let result = self.download(&mut job, progress).await;
        match result {
            Ok(()) => {
                self.cancellations.lock().await.remove(&id);
                job.status = DownloadStatus::Completed;
                job.downloaded_bytes = job.expected_size.unwrap_or(job.downloaded_bytes);
                job.error = None;
            }
            Err(error) => {
                let cancelled = self.cancellations.lock().await.remove(&id);
                job.status = if cancelled {
                    DownloadStatus::Cancelled
                } else {
                    DownloadStatus::Failed
                };
                job.error = Some(error.to_string());
                self.save_job(job.clone()).await;
                return Err(error);
            }
        }
        job.updated_at = Utc::now();
        self.save_job(job.clone()).await;
        Ok(job)
    }

    async fn save_job(&self, job: DownloadJob) {
        self.jobs.lock().await.insert(job.id, job);
    }

    async fn download(
        &self,
        job: &mut DownloadJob,
        progress: Option<mpsc::Sender<DownloadProgress>>,
    ) -> Result<()> {
        let http_result = self.download_http(job, progress).await;
        if let Err(http_error) = http_result {
            if should_fallback_to_p2p(job, &self.p2p_config, &http_error) {
                return self.download_p2p(job).await.map_err(|p2p_error| {
                    MeaisError::Download(format!("{http_error}; P2P fallback failed: {p2p_error}"))
                });
            }
            return Err(http_error);
        }
        Ok(())
    }

    async fn download_p2p(&self, job: &DownloadJob) -> Result<()> {
        let spec = job.p2p_fallback.as_ref().ok_or_else(|| {
            MeaisError::Download("a magnet from a signed suite descriptor is required".into())
        })?;
        if !spec.expected_sha256.eq_ignore_ascii_case(&job.sha256)
            || job
                .expected_size
                .is_some_and(|size| Some(size) != spec.expected_size)
        {
            return Err(MeaisError::Download(
                "P2P metadata does not match the signed download plan".into(),
            ));
        }
        if self.cancellations.lock().await.contains(&job.id) {
            return Err(MeaisError::DownloadCancelled(job.id.to_string()));
        }
        crate::mdl::P2pFallbackDownloader::new(self.p2p_config.clone())
            .download_file_inner(
                spec,
                &job.destination,
                Some(crate::mdl::p2p::QueueCancellation {
                    cancellations: self.cancellations.clone(),
                    job_id: job.id,
                }),
            )
            .await
    }

    async fn download_http(
        &self,
        job: &mut DownloadJob,
        progress: Option<mpsc::Sender<DownloadProgress>>,
    ) -> Result<()> {
        validate_digest(&job.sha256)?;
        let initial_url = self.safety.check(&job.url)?;
        let parent = job.destination.parent().ok_or_else(|| {
            MeaisError::Download("the destination must have a parent directory".into())
        })?;
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|error| MeaisError::io(format!("creating {}", parent.display()), error))?;

        if tokio::fs::try_exists(&job.destination)
            .await
            .map_err(|error| {
                MeaisError::io(format!("checking {}", job.destination.display()), error)
            })?
        {
            let actual = if let Some(expected_size) = job.expected_size {
                let actual_size = tokio::fs::metadata(&job.destination).await?.len();
                if actual_size != expected_size {
                    return Err(MeaisError::Download(format!(
                        "existing file size mismatch for {}: {actual_size} bytes, expected {expected_size}",
                        job.destination.display()
                    )));
                }
                job.downloaded_bytes = actual_size;
                verify_file_sha256(&job.destination, &job.sha256).await?
            } else {
                job.downloaded_bytes = file_len(&job.destination).await?;
                verify_file_sha256(&job.destination, &job.sha256).await?
            };
            send_progress(progress.as_ref(), job, None).await;
            return if actual {
                Ok(())
            } else {
                Err(MeaisError::Download(format!(
                    "existing destination {} does not match the requested digest",
                    job.destination.display()
                )))
            };
        }

        let partial = job.partial_path();
        let mut offset = file_len(&partial).await?;
        if job.expected_size.is_some_and(|size| offset > size) {
            tokio::fs::remove_file(&partial).await.map_err(|error| {
                MeaisError::io(
                    format!(
                        "discarding oversized partial download {}",
                        partial.display()
                    ),
                    error,
                )
            })?;
            offset = 0;
        }
        let mut hasher = hash_prefix(&partial).await?;
        let mut url = initial_url;
        let mut redirects = 0_u8;
        let response = loop {
            let mut request = self.client.get(url.clone());
            if offset > 0 {
                request = request.header(RANGE, format!("bytes={offset}-"));
            }
            let response = request.send().await?;
            if matches!(
                response.status(),
                StatusCode::MOVED_PERMANENTLY
                    | StatusCode::FOUND
                    | StatusCode::SEE_OTHER
                    | StatusCode::TEMPORARY_REDIRECT
                    | StatusCode::PERMANENT_REDIRECT
            ) {
                if redirects >= 10 {
                    return Err(MeaisError::Download(format!(
                        "too many redirects while downloading {url}"
                    )));
                }
                let location = response
                    .headers()
                    .get(LOCATION)
                    .and_then(|value| value.to_str().ok())
                    .ok_or_else(|| {
                        MeaisError::Download(format!("redirect from {url} has no location"))
                    })?;
                let target = redirect_url(&url, location)?;
                url = self.safety.check(target.as_str())?;
                redirects += 1;
                continue;
            }
            break response;
        };
        let append = match response.status() {
            StatusCode::PARTIAL_CONTENT if offset > 0 => true,
            StatusCode::OK => false,
            status => {
                return Err(MeaisError::DownloadStatus {
                    url: job.url.clone(),
                    status: status.as_u16(),
                })
            }
        };
        if !append {
            offset = 0;
            hasher = Sha256::new();
        }
        let total_bytes = job.expected_size.or_else(|| {
            response
                .content_length()
                .map(|content_length| content_length + offset)
        });
        let mut file = if append {
            OpenOptions::new().append(true).open(&partial).await
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&partial)
                .await
        }
        .map_err(|error| MeaisError::io(format!("opening {}", partial.display()), error))?;

        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            if self.cancellations.lock().await.contains(&job.id) {
                file.flush().await.map_err(|error| {
                    MeaisError::io(format!("flushing {}", partial.display()), error)
                })?;
                return Err(MeaisError::DownloadCancelled(job.id.to_string()));
            }
            let chunk = chunk?;
            file.write_all(&chunk)
                .await
                .map_err(|error| MeaisError::io(format!("writing {}", partial.display()), error))?;
            hasher.update(&chunk);
            offset += chunk.len() as u64;
            job.downloaded_bytes = offset;
            job.updated_at = Utc::now();
            send_progress(progress.as_ref(), job, total_bytes).await;
        }
        file.flush()
            .await
            .map_err(|error| MeaisError::io(format!("flushing {}", partial.display()), error))?;
        file.sync_all()
            .await
            .map_err(|error| MeaisError::io(format!("syncing {}", partial.display()), error))?;
        drop(file);

        if let Some(expected_size) = job.expected_size {
            if offset != expected_size {
                return Err(MeaisError::Download(format!(
                    "expected {expected_size} bytes but downloaded {offset}"
                )));
            }
        }
        let actual = hex::encode(hasher.finalize());
        if actual != job.sha256 {
            return Err(MeaisError::HashMismatch {
                path: partial.display().to_string(),
                expected: job.sha256.clone(),
                actual,
            });
        }
        atomic_replace_with_retry(&partial, &job.destination).await?;
        job.downloaded_bytes = offset;
        job.expected_size = Some(offset);
        Ok(())
    }
}

fn redirect_url(base: &Url, location: &str) -> Result<Url> {
    base.join(location)
        .map_err(|error| MeaisError::UnsafeUrl(format!("invalid redirect target: {error}")))
}

pub async fn verify_file_sha256(path: impl AsRef<Path>, expected: &str) -> Result<bool> {
    validate_digest(expected)?;
    let path = path.as_ref();
    let mut file = File::open(path)
        .await
        .map_err(|error| MeaisError::io(format!("opening {}", path.display()), error))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .await
            .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex::encode(hasher.finalize()).eq_ignore_ascii_case(expected))
}

pub async fn atomic_replace_hash_cache(target: impl AsRef<Path>, contents: &[u8]) -> Result<()> {
    let target = target.as_ref();
    let parent = target.parent().ok_or_else(|| {
        MeaisError::Download("the hash cache path must have a parent directory".into())
    })?;
    tokio::fs::create_dir_all(parent)
        .await
        .map_err(|error| MeaisError::io(format!("creating {}", parent.display()), error))?;
    let file_name = target
        .file_name()
        .unwrap_or_else(|| "hash-cache".as_ref())
        .to_string_lossy();
    let temporary = parent.join(format!(".{file_name}.{}.tmp", Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)
        .await
        .map_err(|error| MeaisError::io(format!("creating {}", temporary.display()), error))?;
    file.write_all(contents)
        .await
        .map_err(|error| MeaisError::io(format!("writing {}", temporary.display()), error))?;
    file.flush()
        .await
        .map_err(|error| MeaisError::io(format!("flushing {}", temporary.display()), error))?;
    file.sync_all()
        .await
        .map_err(|error| MeaisError::io(format!("syncing {}", temporary.display()), error))?;
    drop(file);
    if let Err(error) = atomic_replace_with_retry(&temporary, target).await {
        let _ = tokio::fs::remove_file(&temporary).await;
        return Err(error);
    }
    Ok(())
}

pub(crate) async fn atomic_replace_with_retry(source: &Path, target: &Path) -> Result<()> {
    const ATTEMPTS: usize = 10;
    let mut last_error = None;
    for attempt in 0..ATTEMPTS {
        match tokio::fs::rename(source, target).await {
            Ok(()) => return Ok(()),
            Err(error) => {
                let retryable = error.kind() == std::io::ErrorKind::PermissionDenied
                    || error.kind() == std::io::ErrorKind::AlreadyExists
                    || matches!(error.raw_os_error(), Some(5 | 32 | 33));
                last_error = Some(error);
                if !retryable || attempt + 1 == ATTEMPTS {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50 * (attempt as u64 + 1))).await;
            }
        }
    }
    Err(MeaisError::io(
        format!("replacing {} with {}", target.display(), source.display()),
        last_error.unwrap_or_else(|| std::io::Error::other("atomic replace failed")),
    ))
}

async fn hash_prefix(path: &Path) -> Result<Sha256> {
    let mut hasher = Sha256::new();
    if !path.exists() {
        return Ok(hasher);
    }
    let mut file = File::open(path)
        .await
        .map_err(|error| MeaisError::io(format!("opening {}", path.display()), error))?;
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .await
            .map_err(|error| MeaisError::io(format!("reading {}", path.display()), error))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher)
}

async fn file_len(path: &Path) -> Result<u64> {
    match tokio::fs::metadata(path).await {
        Ok(metadata) => Ok(metadata.len()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(MeaisError::io(
            format!("reading metadata for {}", path.display()),
            error,
        )),
    }
}

fn validate_digest(digest: &str) -> Result<()> {
    if digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err(MeaisError::Download(
            "the expected SHA-256 digest must contain 64 hexadecimal characters".into(),
        ))
    }
}

async fn send_progress(
    sender: Option<&mpsc::Sender<DownloadProgress>>,
    job: &DownloadJob,
    total_bytes: Option<u64>,
) {
    if let Some(sender) = sender {
        let _ = sender
            .send(DownloadProgress {
                job_id: job.id,
                downloaded_bytes: job.downloaded_bytes,
                total_bytes,
            })
            .await;
    }
}

pub(crate) fn should_fallback_to_p2p(
    job: &DownloadJob,
    config: &crate::mdl::P2pConfig,
    error: &MeaisError,
) -> bool {
    config.fallback_enabled
        && job.p2p_fallback.is_some()
        && !matches!(error, MeaisError::DownloadCancelled(_))
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::{DownloadJob, DownloadQueue};

    async fn redirect_server(payload: &'static [u8]) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("test server");
        let address = listener.local_addr().expect("server address");
        let task = tokio::spawn(async move {
            for redirected in [false, true] {
                let (mut stream, _) = listener.accept().await.expect("accepted request");
                let mut request = vec![0_u8; 2048];
                let _ = stream.read(&mut request).await.expect("request bytes");
                if redirected {
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    stream
                        .write_all(response.as_bytes())
                        .await
                        .expect("headers");
                    stream.write_all(payload).await.expect("payload");
                } else {
                    let location = format!("http://{address}/final.bin");
                    let response = format!(
                        "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    stream
                        .write_all(response.as_bytes())
                        .await
                        .expect("redirect");
                }
            }
        });
        (format!("http://{address}/model.bin"), task)
    }

    #[tokio::test]
    async fn guarded_redirects_are_followed_and_downloaded() {
        let payload = b"guarded model bytes";
        let (url, server) = redirect_server(payload).await;
        let directory = tempfile::tempdir().expect("temporary directory");
        let destination = directory.path().join("model.bin");
        let queue = DownloadQueue::allow_insecure_local_for_tests();
        let job = DownloadJob::new(
            "model",
            url,
            &destination,
            hex::encode(Sha256::digest(payload)),
            Some(payload.len() as u64),
        );
        let id = queue.enqueue(job).await;
        let completed = queue.run(id, None).await.expect("download");
        assert_eq!(completed.downloaded_bytes, payload.len() as u64);
        assert_eq!(tokio::fs::read(destination).await.expect("model"), payload);
        server.await.expect("server task");
    }

    #[tokio::test]
    async fn oversized_partial_file_is_discarded_and_restarted() {
        let payload = b"verified replacement";
        let (url, server) = redirect_server(payload).await;
        let directory = tempfile::tempdir().expect("temporary directory");
        let destination = directory.path().join("model.bin");
        let job = DownloadJob::new(
            "model",
            url,
            &destination,
            hex::encode(Sha256::digest(payload)),
            Some(payload.len() as u64),
        );
        tokio::fs::write(job.partial_path(), vec![0_u8; payload.len() + 100])
            .await
            .expect("oversized partial fixture");
        let queue = DownloadQueue::allow_insecure_local_for_tests();
        let id = queue.enqueue(job).await;
        queue.run(id, None).await.expect("restarted download");
        assert_eq!(tokio::fs::read(destination).await.expect("model"), payload);
        server.await.expect("server task");
    }

    #[tokio::test]
    async fn existing_wrong_size_is_rejected_without_opening_the_url() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let destination = directory.path().join("model.bin");
        let wrong = b"full precision replacement";
        tokio::fs::write(&destination, wrong)
            .await
            .expect("wrong destination");
        let job = DownloadJob::new(
            "model",
            "https://127.0.0.1:9/must-not-connect.bin",
            &destination,
            hex::encode(Sha256::digest(b"declared bytes")),
            Some(14),
        );
        let partial = job.partial_path();
        tokio::fs::write(&partial, b"partial")
            .await
            .expect("partial fixture");
        let queue = DownloadQueue::allow_insecure_local_for_tests();
        let id = queue.enqueue(job).await;
        let error = queue.run(id, None).await.expect_err("size mismatch");
        assert!(error.to_string().contains("existing file size"));
        assert_eq!(
            tokio::fs::read(destination).await.expect("unchanged"),
            wrong
        );
        assert!(tokio::fs::try_exists(partial).await.expect("partial"));
    }

    #[test]
    fn p2p_fallback_decision_handles_http_404_disabled_and_cancelled_jobs() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let job = DownloadJob::new(
            "signed-model",
            "https://huggingface.co/example/model/resolve/main/model.bin",
            directory.path().join("model.bin"),
            hex::encode(Sha256::digest(b"trusted bytes")),
            Some(13),
        );
        let spec = crate::mdl::P2pFallbackSpec {
            magnet: "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567".to_owned(),
            relative_file: "model.bin".into(),
            expected_sha256: job.sha256.clone(),
            expected_size: job.expected_size,
        };
        let job = job.with_p2p_fallback(Some(spec));
        let missing = crate::MeaisError::DownloadStatus {
            status: 404,
            url: job.url.clone(),
        };
        assert!(super::should_fallback_to_p2p(
            &job,
            &crate::mdl::P2pConfig::default(),
            &missing
        ));
        assert!(!super::should_fallback_to_p2p(
            &job,
            &crate::mdl::P2pConfig {
                fallback_enabled: false,
                ..Default::default()
            },
            &missing,
        ));
        assert!(!super::should_fallback_to_p2p(
            &job,
            &crate::mdl::P2pConfig::default(),
            &crate::MeaisError::DownloadCancelled(job.id.to_string()),
        ));
        let without_magnet = DownloadJob::new(
            "http-only",
            "https://huggingface.co/example/model/resolve/main/model.bin",
            directory.path().join("http.bin"),
            hex::encode(Sha256::digest(b"trusted bytes")),
            None,
        );
        assert!(!super::should_fallback_to_p2p(
            &without_magnet,
            &crate::mdl::P2pConfig::default(),
            &missing
        ));
    }
    #[tokio::test]
    async fn strict_policy_refuses_loopback_before_requesting() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let destination = directory.path().join("model.bin");
        let queue = DownloadQueue::new();
        let job = DownloadJob::new(
            "model",
            "http://127.0.0.1:9/model.bin",
            destination,
            hex::encode(Sha256::digest(b"model")),
            Some(5),
        );
        let id = queue.enqueue(job).await;
        let error = queue.run(id, None).await.expect_err("unsafe URL");
        assert!(error.to_string().contains("HTTPS"));
    }
}
