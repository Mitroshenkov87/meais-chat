pub mod adopt;
pub mod base_models;
pub mod download;
pub mod hf_search;
pub mod onnx_prebuilt;
pub mod p2p;
pub mod repair;
pub mod safety;
pub mod store;
pub mod suite_download;
pub mod suite_index;
pub mod types;
pub mod users;
pub mod verify;

pub use adopt::{
    adopt_descriptors, adopt_local_files, adopt_local_files_with_options, blob_path, AdoptEntry,
    AdoptFile, AdoptMethod, AdoptOptions, AdoptReport, AdoptState, DuplicateBlob,
};
pub use base_models::{
    default_model, list_models, lora_base_matches, model_peak_gb, normalize_base, select_quant,
    select_quant_for_mode, ModelMode, ModelSpec, MEMORY_BUDGET_GB, MODELS, QUANT_ORDER,
};
pub use download::{
    atomic_replace_hash_cache, verify_file_sha256, DownloadJob, DownloadProgress, DownloadQueue,
    DownloadStatus,
};
pub use hf_search::{
    huggingface_search_url, parse_huggingface_models, HuggingFaceModel, HF_SEARCH_ENDPOINT,
    HF_SEARCH_LIMIT,
};
pub use onnx_prebuilt::{
    parse_opset_from_name, select_prebuilt, stale_reason, version_matches, OnnxPrebuilt,
    OnnxRuntime,
};
pub use p2p::{
    P2pConfig, P2pFallbackDownloader, P2pFallbackSpec, P2pSeedModel, P2pSeederManager,
    P2pSeederStatus, SeederState,
};
pub use repair::{
    cleanup_store, repair_store, verify_installed_files, CleanupEntry, CleanupKind, CleanupOptions,
    CleanupReport, InstalledFileReport, InstalledFileState, RepairFile, RepairOptions,
    RepairReport, RepairState,
};
pub use safety::{validate_download_url, SafetyPolicy, UrlGuard, DEFAULT_HOST_SUFFIXES};
pub use store::{InstalledModel, ModelCatalog, ModelFolderView, ModelStore};
pub use suite_download::{
    resolve_hf_remote_path, resolve_suite_file_with, SuiteRemoteFile, SuiteSourceResolver,
};
pub use suite_index::{
    model_fit, ModelFit, SuiteCatalog, SuiteIndex, SuiteIndexEntry, SuiteMirror, SuiteMirrorKind,
    SuiteModel, SuiteModelDescriptor, SuiteModelFile, SuiteTier,
};
pub use types::validate_magnet_uri;
pub use types::{
    AppModelsManifest, LicenseInfo, ModelDescriptor, ModelFile, ModelKind, ModelRequirement,
    SignedIndex,
};
pub use users::{
    add_user, blocks_delete, entry_blocks, list_users, load_users, remove_user, user_count,
    users_file, ModelUsers,
};
pub use verify::{read_verified_index_with_key, verify_signed_index};
