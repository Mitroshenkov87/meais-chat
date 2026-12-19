use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use reqwest::header::RANGE;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::fs::{File, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{mpsc, Mutex};
use uuid::Uuid;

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
            downloaded_bytes: 0,
            status: DownloadStatus::Queued,
            created_at: now,
            updated_at: now,
            error: None,
        }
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
    jobs: Arc<Mutex<BTreeMap<Uuid, DownloadJob>>>,
    cancellations: Arc<Mutex<BTreeSet<Uuid>>>,
}

impl Default for DownloadQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl DownloadQueue {
    pub fn new() -> Self {
        Self::with_client(reqwest::Client::new())
    }

    pub fn with_client(client: reqwest::Client) -> Self {
        Self {
            client,
            jobs: Arc::new(Mutex::new(BTreeMap::new())),
            cancellations: Arc::new(Mutex::new(BTreeSet::new())),
        }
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
        let mut job = self.job(id).await.ok_or_else(|| {
            MeaisError::DownloadNotFound(id.to_string())
        })?;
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
        validate_digest(&job.sha256)?;
        let parent = job.destination.parent().ok_or_else(|| {
            MeaisError::Download("the destination must have a parent directory".into())
        })?;
        tokio::fs::create_dir_all(parent).await.map_err(|error| {
            MeaisError::io(format!("creating {}", parent.display()), error)
        })?;

        if tokio::fs::try_exists(&job.destination).await.map_err(|error| {
            MeaisError::io(
                format!("checking {}", job.destination.display()),
                error,
            )
        })? {
            let actual = verify_file_sha256(&job.destination, &job.sha256).await?;
            job.downloaded_bytes = file_len(&job.destination).await?;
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
            return Err(MeaisError::Download(format!(
                "partial file {} is larger than the expected model file",
                partial.display()
            )));
        }
        let mut hasher = hash_prefix(&partial).await?;
        let mut request = self.client.get(&job.url);
        if offset > 0 {
            request = request.header(RANGE, format!("bytes={offset}-"));
        }
        let response = request.send().await?;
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
        .map_err(|error| {
            MeaisError::io(format!("opening {}", partial.display()), error)
        })?;

        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            if self.cancellations.lock().await.contains(&job.id) {
                file.flush().await.map_err(|error| {
                    MeaisError::io(format!("flushing {}", partial.display()), error)
                })?;
                return Err(MeaisError::DownloadCancelled(job.id.to_string()));
            }
            let chunk = chunk?;
            file.write_all(&chunk).await.map_err(|error| {
                MeaisError::io(format!("writing {}", partial.display()), error)
            })?;
            hasher.update(&chunk);
            offset += chunk.len() as u64;
            job.downloaded_bytes = offset;
            job.updated_at = Utc::now();
            send_progress(progress.as_ref(), job, total_bytes).await;
        }
        file.flush().await.map_err(|error| {
            MeaisError::io(format!("flushing {}", partial.display()), error)
        })?;
        file.sync_all().await.map_err(|error| {
            MeaisError::io(format!("syncing {}", partial.display()), error)
        })?;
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

pub async fn verify_file_sha256(path: impl AsRef<Path>, expected: &str) -> Result<bool> {
    validate_digest(expected)?;
    let path = path.as_ref();
    let mut file = File::open(path).await.map_err(|error| {
        MeaisError::io(format!("opening {}", path.display()), error)
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).await.map_err(|error| {
            MeaisError::io(format!("reading {}", path.display()), error)
        })?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex::encode(hasher.finalize()).eq_ignore_ascii_case(expected))
}

pub async fn atomic_replace_hash_cache(
    target: impl AsRef<Path>,
    contents: &[u8],
) -> Result<()> {
    let target = target.as_ref();
    let parent = target.parent().ok_or_else(|| {
        MeaisError::Download("the hash cache path must have a parent directory".into())
    })?;
    tokio::fs::create_dir_all(parent).await.map_err(|error| {
        MeaisError::io(format!("creating {}", parent.display()), error)
    })?;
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
        .map_err(|error| {
            MeaisError::io(format!("creating {}", temporary.display()), error)
        })?;
    file.write_all(contents).await.map_err(|error| {
        MeaisError::io(format!("writing {}", temporary.display()), error)
    })?;
    file.flush().await.map_err(|error| {
        MeaisError::io(format!("flushing {}", temporary.display()), error)
    })?;
    file.sync_all().await.map_err(|error| {
        MeaisError::io(format!("syncing {}", temporary.display()), error)
    })?;
    drop(file);
    if let Err(error) = atomic_replace_with_retry(&temporary, target).await {
        let _ = tokio::fs::remove_file(&temporary).await;
        return Err(error);
    }
    Ok(())
}

async fn atomic_replace_with_retry(source: &Path, target: &Path) -> Result<()> {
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
        last_error.unwrap_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Other, "atomic replace failed")
        }),
    ))
}

async fn hash_prefix(path: &Path) -> Result<Sha256> {
    let mut hasher = Sha256::new();
    if !path.exists() {
        return Ok(hasher);
    }
    let mut file = File::open(path).await.map_err(|error| {
        MeaisError::io(format!("opening {}", path.display()), error)
    })?;
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).await.map_err(|error| {
            MeaisError::io(format!("reading {}", path.display()), error)
        })?;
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
