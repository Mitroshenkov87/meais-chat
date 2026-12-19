pub mod download;
pub mod store;
pub mod types;
pub mod verify;

pub use download::{
    atomic_replace_hash_cache, verify_file_sha256, DownloadJob, DownloadProgress, DownloadQueue,
    DownloadStatus,
};
pub use store::{InstalledModel, ModelCatalog, ModelFolderView, ModelStore};
pub use types::{
    AppModelsManifest, LicenseInfo, ModelDescriptor, ModelFile, ModelKind, ModelRequirement,
    SignedIndex,
};
pub use verify::{read_verified_index_with_key, verify_signed_index};
