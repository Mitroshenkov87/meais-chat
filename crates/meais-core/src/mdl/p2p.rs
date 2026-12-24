//! Pirate Face / BitTorrent transport and strictly opt-in seeding.
//!
//! A magnet identifies content; it is not an authenticity proof. The application
//! only obtains magnets from [`SuiteCatalog::from_signed_parts`]. No staged file
//! is accepted until its signed per-file SHA-256 and byte size match.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use librqbit::{
    api::TorrentIdOrHash, limits::LimitsConfig, AddTorrent, AddTorrentOptions, AddTorrentResponse,
    Api, ManagedTorrent as ManagedTorrentType, Session, SessionOptions,
};

type ManagedTorrentHandle = Arc<ManagedTorrentType>;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex as TokioMutex;
use uuid::Uuid;

use crate::{
    mdl::{types::validate_relative_path, SuiteCatalog, SuiteModelDescriptor},
    MeaisError, Result,
};

pub const DEFAULT_UPLOAD_LIMIT_KIB_S: u64 = 2048;

#[derive(Clone)]
pub(crate) struct QueueCancellation {
    pub cancellations: Arc<TokioMutex<BTreeSet<Uuid>>>,
    pub job_id: Uuid,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct P2pConfig {
    pub fallback_enabled: bool,
    pub seeding_enabled: bool,
    /// A positive KiB/s limit; `None` intentionally means unlimited.
    pub upload_limit_kib_s: Option<u64>,
    pub pause_during_gpu_work: bool,
}

impl Default for P2pConfig {
    fn default() -> Self {
        Self {
            fallback_enabled: true,
            seeding_enabled: false,
            upload_limit_kib_s: Some(DEFAULT_UPLOAD_LIMIT_KIB_S),
            pause_during_gpu_work: true,
        }
    }
}

fn p2p_error(error: impl Into<String>) -> MeaisError {
    MeaisError::Download(format!("P2P: {}", error.into()))
}

impl P2pConfig {
    fn upload_bytes_per_second(&self) -> Result<Option<NonZeroU32>> {
        self.upload_limit_kib_s
            .map(|kib| {
                let bytes = kib
                    .checked_mul(1024)
                    .and_then(|bytes| u32::try_from(bytes).ok())
                    .ok_or_else(|| p2p_error("upload limit exceeds the supported range"))?;
                NonZeroU32::new(bytes)
                    .ok_or_else(|| p2p_error("zero KiB/s is invalid; choose unlimited instead"))
            })
            .transpose()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct P2pFallbackSpec {
    pub magnet: String,
    pub relative_file: String,
    pub expected_sha256: String,
    pub expected_size: Option<u64>,
}

impl P2pFallbackSpec {
    pub fn from_signed_file(
        descriptor: &SuiteModelDescriptor,
        relative_file: &str,
    ) -> Result<Option<Self>> {
        validate_relative_path(relative_file)?;
        let file = descriptor
            .files
            .iter()
            .find(|file| file.path == relative_file)
            .ok_or_else(|| {
                p2p_error(format!(
                    "{relative_file} is not declared in {}",
                    descriptor.id
                ))
            })?;
        let Some(magnet) = descriptor.magnet_for_file(file) else {
            return Ok(None);
        };
        Ok(Some(Self {
            magnet: magnet.to_owned(),
            relative_file: relative_file.to_owned(),
            expected_sha256: file.sha256.clone(),
            expected_size: Some(file.size),
        }))
    }
}

#[derive(Debug, Clone)]
pub struct P2pFallbackDownloader {
    config: P2pConfig,
}

impl Default for P2pFallbackDownloader {
    fn default() -> Self {
        Self::new(P2pConfig::default())
    }
}

/// A testable decision that covers 404/deleted sources, transport errors, and
/// exhausted mirror resolution. The caller must provide a *validated* magnet.
pub fn should_use_p2p_fallback(
    config: &P2pConfig,
    magnet: Option<&str>,
    http_error: Option<&str>,
) -> bool {
    config.fallback_enabled
        && http_error.is_some()
        && magnet.is_some_and(|magnet| crate::mdl::types::validate_magnet_uri(magnet).is_ok())
}

impl P2pFallbackDownloader {
    pub fn new(config: P2pConfig) -> Self {
        Self { config }
    }

    /// The only catalog constructor used by P2P queueing and seeding. Signature
    /// and descriptor hashes are verified before any magnet is returned.
    pub fn catalog_from_signed_parts(
        index_bytes: &[u8],
        signature_base64: &str,
        public_key_pem: &str,
        descriptors: &[(&str, &str)],
    ) -> Result<SuiteCatalog> {
        SuiteCatalog::from_signed_parts(index_bytes, signature_base64, public_key_pem, descriptors)
    }

    pub fn download_spec(
        &self,
        catalog: &SuiteCatalog,
        model_id: &str,
        relative_file: &str,
    ) -> Result<Option<P2pFallbackSpec>> {
        let descriptor = catalog
            .model(model_id)
            .ok_or_else(|| MeaisError::InvalidIndex(format!("unknown model `{model_id}`")))?;
        P2pFallbackSpec::from_signed_file(descriptor, relative_file)
    }

    /// This entry point is for non-async workers; async callers should use
    /// [`Self::download_file`]. It creates a private Tokio runtime and no weights
    /// are downloaded before magnet and expected-digest validation.
    pub fn download_file_blocking(&self, spec: &P2pFallbackSpec, destination: &Path) -> Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| p2p_error(format!("starting Tokio runtime: {error}")))?;
        runtime.block_on(self.download_file(spec, destination))
    }

    /// Downloads only the requested file, into a unique sibling staging folder.
    /// The destination is never opened by librqbit and is atomically replaced
    /// only after the signed size and per-file SHA-256 have been checked.
    pub async fn download_file(&self, spec: &P2pFallbackSpec, destination: &Path) -> Result<()> {
        self.download_file_inner(spec, destination, None).await
    }

    pub(crate) async fn download_file_inner(
        &self,
        spec: &P2pFallbackSpec,
        destination: &Path,
        cancelled: Option<QueueCancellation>,
    ) -> Result<()> {
        crate::mdl::types::validate_magnet_uri(&spec.magnet)?;
        if !self.config.fallback_enabled {
            return Err(p2p_error("fallback is disabled"));
        }
        if spec.expected_sha256.len() != 64
            || !spec
                .expected_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(p2p_error("a valid signed per-file SHA-256 is required"));
        }
        validate_relative_path(&spec.relative_file)?;
        let parent = destination
            .parent()
            .ok_or_else(|| p2p_error("destination has no parent"))?;
        let staging = create_staging_dir(parent).await?;
        let result = tokio::time::timeout(
            Duration::from_secs(6 * 60 * 60),
            self.transfer(spec, &staging, destination, cancelled),
        )
        .await
        .map_err(|_| p2p_error("P2P transfer timed out after six hours"))?;
        let _ = tokio::fs::remove_dir_all(&staging).await;
        result
    }

    async fn transfer(
        &self,
        spec: &P2pFallbackSpec,
        staging: &Path,
        destination: &Path,
        cancelled: Option<QueueCancellation>,
    ) -> Result<()> {
        let session = new_session(staging, &self.config).await?;
        if let Some(cancel) = &cancelled {
            ensure_not_cancelled(cancel).await?;
        }
        let cancellation = cancelled.clone();
        let response = tokio::select! {
            result = session.add_torrent(
                AddTorrent::from_url(spec.magnet.clone()),
                Some(AddTorrentOptions {
                    list_only: true,
                    ..Default::default()
                }),
            ) => result.map_err(|error| p2p_error(format!("retrieving magnet metadata: {error}")))?,
            () = cancelled_signal(cancellation) => {
                session.stop().await;
                return Err(cancellation_error(&cancelled));
            }
        };
        let AddTorrentResponse::ListOnly(list) = response else {
            return Err(p2p_error(
                "metadata-only request unexpectedly started a transfer",
            ));
        };
        let files: Vec<TorrentFile> = list
            .info
            .iter_file_details()
            .map(|file| TorrentFile {
                name: file.filename.to_string(),
                size: file.len,
            })
            .collect();
        let selected = select_torrent_files(&files, &spec.relative_file, spec.expected_size)?;
        if let Some(cancel) = &cancelled {
            ensure_not_cancelled(cancel).await?;
        }
        let cancellation = cancelled.clone();
        let response = tokio::select! {
            result = session.add_torrent(
                AddTorrent::from_url(spec.magnet.clone()),
                Some(AddTorrentOptions {
                    output_folder: Some(staging.to_string_lossy().into_owned()),
                    only_files: Some(selected),
                    overwrite: true,
                    ..Default::default()
                }),
            ) => result.map_err(|error| p2p_error(format!("starting magnet download: {error}")))?,
            () = cancelled_signal(cancellation) => {
                session.stop().await;
                return Err(cancellation_error(&cancelled));
            }
        };
        let (id, handle) = response
            .into_handle()
            .map(|handle| (handle.id(), handle))
            .ok_or_else(|| p2p_error("download was not registered"))?;
        let api = Api::new(session.clone(), None);
        let mut wait = std::pin::pin!(handle.wait_until_completed());
        let transfer_result = loop {
            tokio::select! {
                result = &mut wait => break result.map_err(|error| p2p_error(format!("transfer failed: {error}"))),
                () = tokio::time::sleep(Duration::from_millis(250)) => {
                    if let Some(cancel) = &cancelled {
                        if cancel.cancellations.lock().await.contains(&cancel.job_id) {
                            break Err(MeaisError::DownloadCancelled(cancel.job_id.to_string()));
                        }
                    }
                    let error = api.api_torrent_details(TorrentIdOrHash::Id(id)).ok().and_then(|details| details.stats).and_then(|stats| stats.error);
                    if let Some(error) = error {
                        break Err(p2p_error(error));
                    }
                }
            }
        };
        let _ = session.delete(TorrentIdOrHash::Id(id), false).await;
        session.stop().await;
        transfer_result?;
        let mut candidates = Vec::new();
        for file in list
            .info
            .iter_file_details()
            .filter(|file| path_matches(&file.filename.to_string(), &spec.relative_file))
        {
            let path = staging.join(path_from_components(&file.filename.to_vec())?);
            if path.is_file() {
                candidates.push(path);
            }
        }
        accept_verified_candidates(
            &candidates,
            destination,
            &spec.expected_sha256,
            spec.expected_size,
        )
        .await
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TorrentFile {
    name: String,
    size: u64,
}

fn path_matches(filename: &str, requested: &str) -> bool {
    filename == requested || filename.ends_with(&format!("/{requested}"))
}

fn select_torrent_files(
    files: &[TorrentFile],
    requested: &str,
    expected_size: Option<u64>,
) -> Result<Vec<usize>> {
    let indices: Vec<usize> = files
        .iter()
        .enumerate()
        .filter(|(_, file)| {
            path_matches(&file.name, requested)
                && expected_size.is_none_or(|size| file.size == size)
        })
        .map(|(index, _)| index)
        .collect();
    match indices.as_slice() {
        [] => Err(p2p_error(format!(
            "the magnet does not declare `{requested}` with the signed size"
        ))),
        [index] => Ok(vec![*index]),
        _ => Err(p2p_error(format!(
            "the magnet contains ambiguous `{requested}` entries"
        ))),
    }
}

fn path_from_components(components: &[String]) -> Result<PathBuf> {
    let mut path = PathBuf::new();
    for component in components {
        if component.is_empty()
            || matches!(component.as_str(), "." | ".." | "/" | "\\")
            || component.contains(['/', '\\'])
        {
            return Err(p2p_error("the magnet contains an unsafe file path"));
        }
        path.push(component);
    }
    if path.as_os_str().is_empty() {
        return Err(p2p_error("the magnet contains an empty file path"));
    }
    Ok(path)
}

async fn create_staging_dir(parent: &Path) -> Result<PathBuf> {
    tokio::fs::create_dir_all(parent).await?;
    for _ in 0..32 {
        let staging = parent.join(format!(".p2p-staging-{}", Uuid::new_v4()));
        match tokio::fs::create_dir(&staging).await {
            Ok(()) => return Ok(staging),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(p2p_error("could not allocate a unique staging directory"))
}

async fn accept_verified_candidates(
    candidates: &[PathBuf],
    destination: &Path,
    expected_sha256: &str,
    expected_size: Option<u64>,
) -> Result<()> {
    for candidate in candidates {
        if tokio::fs::metadata(candidate).await?.len() != expected_size.unwrap_or(0) {
            continue;
        }
        if crate::mdl::verify_file_sha256(candidate, expected_sha256).await?
            && tokio::fs::metadata(candidate).await?.len() == expected_size.unwrap_or(0)
        {
            return super::download::atomic_replace_with_retry(candidate, destination).await;
        }
    }
    Err(MeaisError::HashMismatch {
        path: candidates.first().map_or_else(
            || "missing P2P output".into(),
            |path| path.display().to_string(),
        ),
        expected: expected_sha256.to_owned(),
        actual: "no candidate matched the signed size and digest".into(),
    })
}

async fn ensure_not_cancelled(cancel: &QueueCancellation) -> Result<()> {
    if cancel.cancellations.lock().await.contains(&cancel.job_id) {
        Err(MeaisError::DownloadCancelled(cancel.job_id.to_string()))
    } else {
        Ok(())
    }
}

async fn cancelled_signal(cancelled: Option<QueueCancellation>) {
    let Some(cancel) = cancelled else {
        return std::future::pending().await;
    };
    loop {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if cancel.cancellations.lock().await.contains(&cancel.job_id) {
            break;
        }
    }
}

fn cancellation_error(cancelled: &Option<QueueCancellation>) -> MeaisError {
    MeaisError::DownloadCancelled(
        cancelled
            .as_ref()
            .expect("only a cancelled transfer reaches this branch")
            .job_id
            .to_string(),
    )
}

async fn new_session(folder: &Path, config: &P2pConfig) -> Result<Arc<Session>> {
    Session::new_with_opts(
        folder.to_owned(),
        SessionOptions {
            ratelimits: LimitsConfig {
                upload_bps: config.upload_bytes_per_second()?,
                download_bps: None,
            },
            persistence: None,
            fastresume: false,
            listen: Some(librqbit::ListenerOptions {
                enable_upnp_port_forwarding: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .await
    .map_err(|error| p2p_error(format!("starting librqbit session: {error}")))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pSeedModel {
    pub magnet: String,
    pub path: PathBuf,
    pub relative_file: String,
    pub expected_sha256: String,
    pub expected_size: u64,
}

impl P2pSeedModel {
    pub fn from_signed_file(
        catalog: &SuiteCatalog,
        model_id: &str,
        model_root: &Path,
        relative_file: &str,
    ) -> Result<Option<Self>> {
        let spec = P2pFallbackDownloader::new(P2pConfig::default()).download_spec(
            catalog,
            model_id,
            relative_file,
        )?;
        Ok(spec.map(|spec| Self {
            magnet: spec.magnet,
            path: model_root.join(relative_file),
            relative_file: spec.relative_file,
            expected_sha256: spec.expected_sha256,
            expected_size: spec.expected_size.unwrap_or(0),
        }))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeederState {
    #[default]
    Disabled,
    Idle,
    Seeding,
    PausedForGpu,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct P2pSeederStatus {
    pub state: SeederState,
    pub upload_limit_kib_s: Option<u64>,
    pub model_count: usize,
    pub uploaded_bytes: u64,
    pub upload_speed_bytes_per_sec: u64,
    pub peers: usize,
    pub last_error: Option<String>,
}

impl Default for P2pSeederStatus {
    fn default() -> Self {
        Self {
            state: SeederState::Disabled,
            upload_limit_kib_s: Some(DEFAULT_UPLOAD_LIMIT_KIB_S),
            model_count: 0,
            uploaded_bytes: 0,
            upload_speed_bytes_per_sec: 0,
            peers: 0,
            last_error: None,
        }
    }
}
enum SeederCommand {
    Configure(P2pConfig, Vec<P2pSeedModel>),
    GpuBusy(bool),
    Synchronize(tokio::sync::oneshot::Sender<()>),
    Stop(Option<tokio::sync::oneshot::Sender<()>>),
}

#[derive(Clone)]
pub struct P2pSeederManager {
    commands: Arc<Mutex<Option<tokio::sync::mpsc::UnboundedSender<SeederCommand>>>>,
    status: Arc<Mutex<P2pSeederStatus>>,
    config: Arc<Mutex<P2pConfig>>,
    models: Arc<Mutex<Vec<P2pSeedModel>>>,
    gpu_busy: Arc<Mutex<bool>>,
}

impl Default for P2pSeederManager {
    fn default() -> Self {
        Self::new(P2pConfig::default())
    }
}

impl P2pSeederManager {
    pub fn new(config: P2pConfig) -> Self {
        Self {
            commands: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new(P2pSeederStatus {
                state: requested_state(&config, false, 0),
                upload_limit_kib_s: config.upload_limit_kib_s,
                ..Default::default()
            })),
            config: Arc::new(Mutex::new(config.clone())),
            models: Arc::new(Mutex::new(Vec::new())),
            gpu_busy: Arc::new(Mutex::new(false)),
        }
    }

    pub fn status(&self) -> P2pSeederStatus {
        self.lock(&self.status).clone()
    }
    pub fn config(&self) -> P2pConfig {
        self.lock(&self.config).clone()
    }

    pub async fn set_config(&self, config: P2pConfig, models: Vec<P2pSeedModel>) -> Result<()> {
        config.upload_bytes_per_second()?;
        let enabled = config.seeding_enabled;
        *self.lock(&self.config) = config.clone();
        *self.lock(&self.models) = models.clone();
        self.update_requested_state();
        self.lock(&self.status).upload_limit_kib_s = config.upload_limit_kib_s;
        if enabled {
            self.send(SeederCommand::Configure(config, models))?;
            let (sender, receiver) = tokio::sync::oneshot::channel();
            self.send(SeederCommand::Synchronize(sender))?;
            tokio::time::timeout(Duration::from_secs(30), receiver)
                .await
                .map_err(|_| p2p_error("timed out configuring the P2P seeder"))?
                .map_err(|_| p2p_error("seeder worker stopped during configuration"))?;
        } else {
            let sender = {
                let guard = self.lock(&self.commands);
                guard.clone()
            };
            if let Some(sender) = sender {
                let (stopped, result) = tokio::sync::oneshot::channel();
                sender
                    .send(SeederCommand::Stop(Some(stopped)))
                    .map_err(|_| p2p_error("seeder worker stopped during shutdown"))?;
                tokio::time::timeout(Duration::from_secs(30), result)
                    .await
                    .map_err(|_| p2p_error("timed out stopping the P2P seeder"))?
                    .map_err(|_| p2p_error("seeder worker stopped during shutdown"))?;
                self.lock(&self.commands).take();
                let mut status = self.lock(&self.status);
                status.last_error = None;
                status.state = SeederState::Disabled;
                status.upload_speed_bytes_per_sec = 0;
                status.peers = 0;
                status.model_count = 0;
            }
        }
        Ok(())
    }

    pub async fn set_seeding_enabled(&self, enabled: bool) -> Result<()> {
        let mut config = self.config();
        config.seeding_enabled = enabled;
        let models = self.lock(&self.models).clone();
        self.set_config(config, models).await
    }

    pub async fn set_upload_limit(&self, upload_limit_kib_s: Option<u64>) -> Result<()> {
        let mut config = self.config();
        config.upload_limit_kib_s = upload_limit_kib_s;
        let models = self.lock(&self.models).clone();
        self.set_config(config, models).await
    }

    pub async fn start_seeding(&self, models: Vec<P2pSeedModel>) -> Result<()> {
        let mut config = self.config();
        config.seeding_enabled = true;
        self.set_config(config, models).await
    }

    pub async fn stop_seeding(&self) -> Result<()> {
        self.set_seeding_enabled(false).await
    }

    pub fn set_gpu_busy(&self, busy: bool) {
        let mut guard = self.lock(&self.gpu_busy);
        if *guard == busy {
            return;
        }
        *guard = busy;
        drop(guard);
        self.update_requested_state();
        if self.lock(&self.commands).is_some() {
            let _ = self.send(SeederCommand::GpuBusy(busy));
        }
    }
    pub fn pause_for_gpu_work(&self) {
        self.set_gpu_busy(true);
    }
    pub fn resume_after_gpu_work(&self) {
        self.set_gpu_busy(false);
    }

    fn update_requested_state(&self) {
        let config = self.config();
        let count = self.lock(&self.models).len();
        self.lock(&self.status).state = requested_state(&config, *self.lock(&self.gpu_busy), count);
    }

    fn send(&self, command: SeederCommand) -> Result<()> {
        let mut guard = self.lock(&self.commands);
        if guard.is_none() {
            let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
            let thread = SeedThread {
                status: Arc::clone(&self.status),
                receiver,
                config: self.config(),
                models: self.lock(&self.models).clone(),
                gpu_busy: *self.lock(&self.gpu_busy),
            };
            std::thread::Builder::new()
                .name("meais-p2p-seeder".into())
                .spawn(move || thread.run())
                .map_err(|error| p2p_error(format!("starting seeder worker: {error}")))?;
            *guard = Some(sender);
        }
        guard
            .as_ref()
            .expect("sender initialized")
            .send(command)
            .map_err(|_| p2p_error("seeder worker has stopped"))
    }

    fn lock<'a, T>(&self, mutex: &'a Mutex<T>) -> std::sync::MutexGuard<'a, T> {
        mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

fn requested_state(config: &P2pConfig, gpu_busy: bool, model_count: usize) -> SeederState {
    if !config.seeding_enabled {
        SeederState::Disabled
    } else if model_count == 0 {
        SeederState::Idle
    } else if config.pause_during_gpu_work && gpu_busy {
        SeederState::PausedForGpu
    } else {
        SeederState::Seeding
    }
}

impl Drop for P2pSeederManager {
    fn drop(&mut self) {
        if Arc::strong_count(&self.commands) == 1 {
            if let Some(sender) = self.lock(&self.commands).take() {
                let _ = sender.send(SeederCommand::Stop(None));
            }
        }
    }
}

struct SeedThread {
    status: Arc<Mutex<P2pSeederStatus>>,
    receiver: tokio::sync::mpsc::UnboundedReceiver<SeederCommand>,
    config: P2pConfig,
    models: Vec<P2pSeedModel>,
    gpu_busy: bool,
}

struct SeedSession {
    session: Arc<Session>,
    handles: Vec<ManagedTorrentHandle>,
    count: usize,
}

impl SeedThread {
    fn run(mut self) -> Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut session: Option<SeedSession> = None;
            let mut epoch: Option<Vec<P2pSeedModel>> = None;
            let mut stopping = None;
            if self.config.seeding_enabled && !self.models.is_empty() {
                session = self
                    .start()
                    .await
                    .inspect_err(|error| self.set_error(error.to_string()))
                    .ok();
                if session.is_some() {
                    epoch = Some(self.models.clone());
                }
            }
            self.paint(session.as_ref());
            loop {
                let command = match tokio::time::timeout(
                    Duration::from_secs(1),
                    self.receiver.recv(),
                )
                .await
                {
                    Ok(Some(command)) => command,
                    Ok(None) => break,
                    Err(_) => {
                        self.paint(session.as_ref());
                        continue;
                    }
                };
                match command {
                    SeederCommand::Stop(sender) => {
                        stopping = sender;
                        break;
                    }
                    SeederCommand::Configure(config, models) => {
                        self.clear_error();
                        self.config = config;
                        self.models = models;
                        if !self.config.seeding_enabled {
                            break;
                        }
                        self.update_limit(session.as_ref())?;
                        if self.models.is_empty() {
                            self.stop_session(session.take()).await;
                        } else if !epoch.as_ref().is_some_and(|old| *old == self.models) {
                            self.stop_session(session.take()).await;
                            session = self
                                .start()
                                .await
                                .inspect_err(|error| self.set_error(error.to_string()))
                                .ok();
                            if session.is_some() {
                                epoch = Some(self.models.clone());
                            }
                        } else if let Some(session) = &session {
                            self.apply_gpu(session).await;
                        }
                        if session.is_none() {
                            self.set_error(
                                "P2P seeding could not start; check model files and metadata"
                                    .into(),
                            );
                        }
                    }
                    SeederCommand::GpuBusy(busy) => {
                        self.gpu_busy = busy;
                        if let Some(session) = &session {
                            self.apply_gpu(session).await;
                        }
                    }
                    SeederCommand::Synchronize(sender) => {
                        let _ = sender.send(());
                    }
                }
                self.paint(session.as_ref());
            }
            self.stop_session(session).await;
            set_status(&self.status, |status| {
                status.state = SeederState::Disabled;
                status.model_count = 0;
                status.upload_speed_bytes_per_sec = 0;
                status.peers = 0;
            });
            if let Some(stopped) = stopping {
                let _ = stopped.send(());
            }
            self.clear_error();
            Ok(())
        })
    }

    async fn start(&self) -> Result<SeedSession> {
        if self.models.is_empty() {
            return Err(p2p_error("no verified downloaded models to seed"));
        }
        self.clear_error();
        for model in &self.models {
            crate::mdl::types::validate_magnet_uri(&model.magnet)?;
            if !crate::mdl::verify_file_sha256(&model.path, &model.expected_sha256).await? {
                return Err(p2p_error(format!(
                    "refusing to seed unverified {}",
                    model.path.display()
                )));
            }
            if tokio::fs::metadata(&model.path).await?.len() != model.expected_size {
                return Err(p2p_error(format!(
                    "refusing to seed wrong-sized {}",
                    model.path.display()
                )));
            }
        }
        let mut metadata = BTreeMap::new();
        for model in &self.models {
            if metadata.contains_key(&model.magnet) {
                continue;
            }
            let bytes = self.fetch_metadata(&model.magnet).await?;
            metadata.insert(model.magnet.clone(), bytes);
        }
        let shared_root = self
            .models
            .first()
            .and_then(|model| model.path.parent())
            .ok_or_else(|| p2p_error("no local models to seed"))?;
        let session = new_session(shared_root, &self.config).await?;
        let mut handles = Vec::new();
        let mut count = 0;
        for (magnet, bytes) in &metadata {
            let models_in_torrent: Vec<_> = self
                .models
                .iter()
                .filter(|model| &model.magnet == magnet)
                .collect();
            let root = models_in_torrent
                .iter()
                .filter_map(|model| model.path.parent())
                .try_fold(None, |root: Option<PathBuf>, path| {
                    Ok::<_, MeaisError>(Some(match root {
                        None => path.to_owned(),
                        Some(root) => common_parent(&root, path)
                            .ok_or_else(|| p2p_error("seeded files must share a model root"))?,
                    }))
                })?
                .ok_or_else(|| p2p_error("no local models to seed"))?;
            let files: Vec<TorrentFile> = self
                .list_only(&session, bytes)
                .await?
                .info
                .iter_file_details()
                .map(|file| TorrentFile {
                    name: file.filename.to_string(),
                    size: file.len,
                })
                .collect();
            let mut selected = HashSet::new();
            for model in models_in_torrent {
                selected.extend(select_torrent_files(
                    &files,
                    &model.relative_file,
                    Some(model.expected_size),
                )?);
            }
            let mut indices: Vec<_> = selected.into_iter().collect();
            indices.sort_unstable();
            if indices.len() != files.len() {
                return Err(p2p_error(
                    "refusing to seed a torrent containing files outside the verified descriptor",
                ));
            }
            let response = session
                .add_torrent(
                    AddTorrent::from_bytes(bytes.clone()),
                    Some(AddTorrentOptions {
                        paused: true,
                        overwrite: true,
                        only_files: Some(indices),
                        output_folder: Some(root.to_string_lossy().into_owned()),
                        ..Default::default()
                    }),
                )
                .await
                .map_err(|error| p2p_error(format!("registering local torrent: {error}")))?;
            if let Some(handle) = response.into_handle() {
                count += 1;
                handles.push(handle);
            }
        }
        let result = SeedSession {
            session,
            handles,
            count,
        };
        self.paint(Some(&result));
        self.apply_gpu(&result).await;
        Ok(result)
    }

    async fn fetch_metadata(&self, magnet: &str) -> Result<Vec<u8>> {
        crate::mdl::types::validate_magnet_uri(magnet)?;
        let root = std::env::temp_dir();
        let staging = root.join(format!(".meais-p2p-metadata-{}", Uuid::new_v4()));
        tokio::fs::create_dir(&staging).await?;
        let result = async {
            let session = new_session(&staging, &self.config).await?;
            let response = session
                .add_torrent(
                    AddTorrent::from_url(magnet),
                    Some(AddTorrentOptions {
                        paused: true,
                        list_only: true,
                        ..Default::default()
                    }),
                )
                .await
                .map_err(|error| {
                    p2p_error(format!("retrieving metadata before seeding: {error}"))
                })?;
            let AddTorrentResponse::ListOnly(list) = response else {
                return Err(p2p_error("metadata request unexpectedly started seeding"));
            };
            session.stop().await;
            Ok(list.torrent_bytes.to_vec())
        }
        .await;
        let _ = tokio::fs::remove_dir_all(staging).await;
        result
    }

    async fn list_only(
        &self,
        session: &Arc<Session>,
        bytes: &[u8],
    ) -> Result<librqbit::ListOnlyResponse> {
        match session
            .add_torrent(
                AddTorrent::from_bytes(bytes.to_vec()),
                Some(AddTorrentOptions {
                    list_only: true,
                    ..Default::default()
                }),
            )
            .await
            .map_err(|error| p2p_error(error.to_string()))?
        {
            AddTorrentResponse::ListOnly(list) => Ok(list),
            _ => Err(p2p_error(
                "local metadata request unexpectedly started seeding",
            )),
        }
    }

    async fn apply_gpu(&self, seed: &SeedSession) {
        let pause = self.config.pause_during_gpu_work && self.gpu_busy;
        for handle in &seed.handles {
            let result = if pause {
                seed.session.pause(handle).await
            } else {
                seed.session.unpause(handle).await
            };
            if let Err(error) = result {
                self.set_error(format!("P2P pause/resume: {error}"));
            }
        }
    }

    fn update_limit(&self, seed: Option<&SeedSession>) -> Result<()> {
        if let Some(seed) = seed {
            seed.session
                .ratelimits
                .set_upload_bps(self.config.upload_bytes_per_second()?);
        }
        Ok(())
    }

    async fn stop_session(&self, session: Option<SeedSession>) {
        if let Some(session) = session {
            for handle in &session.handles {
                let _ = session
                    .session
                    .delete(TorrentIdOrHash::Id(handle.id()), false)
                    .await;
            }
            session.session.stop().await;
        }
    }

    fn paint(&self, session: Option<&SeedSession>) {
        set_status(&self.status, |status| {
            status.model_count = session.map_or(0, |session| session.count);
            status.state = if !self.config.seeding_enabled {
                SeederState::Disabled
            } else if session.is_none() {
                SeederState::Idle
            } else if self.config.pause_during_gpu_work && self.gpu_busy {
                SeederState::PausedForGpu
            } else {
                SeederState::Seeding
            };
            status.upload_limit_kib_s = self.config.upload_limit_kib_s;
            if let Some(seed) = session {
                let stats = seed.session.stats_snapshot();
                status.uploaded_bytes = stats.counters.uploaded_bytes;
                status.upload_speed_bytes_per_sec = stats.upload_speed.as_bytes();
                status.peers = (stats.peers.live_tcp + stats.peers.live_utp) as usize;
            }
        });
    }

    fn set_error(&self, message: String) {
        set_status(&self.status, |status| status.last_error = Some(message));
    }
    fn clear_error(&self) {
        set_status(&self.status, |status| status.last_error = None);
    }
}

fn common_parent(left: &Path, right: &Path) -> Option<PathBuf> {
    left.ancestors()
        .find(|ancestor| right.starts_with(ancestor))
        .map(Path::to_owned)
}

fn set_status(status: &Mutex<P2pSeederStatus>, update: impl FnOnce(&mut P2pSeederStatus)) {
    update(
        &mut status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
}

#[cfg(test)]
#[path = "p2p_tests.rs"]
mod tests;
