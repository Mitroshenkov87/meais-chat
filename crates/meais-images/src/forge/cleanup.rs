use std::fs;
use std::path::{Path, PathBuf};

pub const PREPARED_DATASET_TEMP_PREFIX: &str = "meais-prepared-dataset-";
pub const LORA_CHECKPOINTS_TEMP_PREFIX: &str = "meais-lora-checkpoints-";
pub const LORA_MERGE_TEMP_PREFIX: &str = "meais-lora-merge-";
pub const LORA_TRAIN_TEMP_PREFIX: &str = "meais-lora-train-";

pub const MANAGED_LORA_TEMP_PREFIXES: &[&str] = &[
    PREPARED_DATASET_TEMP_PREFIX,
    LORA_CHECKPOINTS_TEMP_PREFIX,
    LORA_MERGE_TEMP_PREFIX,
    LORA_TRAIN_TEMP_PREFIX,
];

pub fn is_managed_temp_dir_name(name: &str) -> bool {
    MANAGED_LORA_TEMP_PREFIXES
        .iter()
        .any(|prefix| name.len() > prefix.len() && name.starts_with(prefix))
}

fn is_under_roots(canonical_parent: &Path, canonical_roots: &[PathBuf]) -> bool {
    canonical_roots
        .iter()
        .any(|root| canonical_parent.starts_with(root))
}

pub fn is_managed_temp_dir(path: &Path, extra_roots: &[PathBuf]) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if !is_managed_temp_dir_name(name) {
        return false;
    }
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return false;
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Ok(canonical_parent) = fs::canonicalize(parent) else {
        return false;
    };
    let mut canonical_roots: Vec<PathBuf> = std::iter::once(std::env::temp_dir())
        .chain(extra_roots.iter().cloned())
        .filter_map(|root| fs::canonicalize(root).ok())
        .collect();
    canonical_roots.dedup();
    is_under_roots(&canonical_parent, &canonical_roots)
}

pub fn remove_managed_temp_dir(path: &Path, extra_roots: &[PathBuf]) -> bool {
    if fs::symlink_metadata(path).is_err() {
        return true;
    }
    if !is_managed_temp_dir(path, extra_roots) {
        return false;
    }
    fs::remove_dir_all(path).is_ok()
}

pub fn remove_managed_temp_dir_in_temp(path: &Path) -> bool {
    remove_managed_temp_dir(path, &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn managed_temp_names_require_prefix_and_suffix() {
        assert!(is_managed_temp_dir_name("meais-prepared-dataset-abc"));
        assert!(is_managed_temp_dir_name("meais-lora-checkpoints-1"));
        assert!(is_managed_temp_dir_name("meais-lora-merge-xyz"));
        assert!(!is_managed_temp_dir_name("meais-prepared-dataset-"));
        assert!(!is_managed_temp_dir_name("meais-lora-checkpoints-"));
        assert!(!is_managed_temp_dir_name("my-dataset"));
        assert!(!is_managed_temp_dir_name("meais-model-download-1"));
    }

    #[test]
    fn root_containment_rejects_escape_paths() {
        let roots = vec![PathBuf::from("/allowed/temp")];
        assert!(is_under_roots(Path::new("/allowed/temp"), &roots));
        assert!(is_under_roots(Path::new("/allowed/temp/nested"), &roots));
        assert!(!is_under_roots(Path::new("/allowed/temp-other"), &roots));
        assert!(!is_under_roots(Path::new("/elsewhere"), &roots));
    }

    #[test]
    fn removes_only_managed_prefixed_dirs_and_never_user_dirs() {
        let user_root = tempfile::tempdir().expect("user root in temp");
        let unmanaged = user_root.path().join("user-photos");
        fs::create_dir_all(&unmanaged).expect("unmanaged dir");
        fs::write(unmanaged.join("keep.txt"), b"keep").expect("file");

        let managed = user_root.path().join("meais-lora-merge-scratch");
        fs::create_dir_all(&managed).expect("managed dir");
        assert!(remove_managed_temp_dir_in_temp(&managed));
        assert!(!managed.exists());
        assert!(user_root.path().exists());
        assert!(unmanaged.join("keep.txt").is_file());

        let directly_in_temp = std::env::temp_dir().join(format!(
            "meais-lora-checkpoints-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&directly_in_temp).expect("direct temp scratch");
        assert!(is_managed_temp_dir(&directly_in_temp, &[]));
        assert!(remove_managed_temp_dir_in_temp(&directly_in_temp));
        assert!(!directly_in_temp.exists());
    }

    #[test]
    fn refuses_symlinks_and_non_directories() {
        let regular_file = std::env::temp_dir().join(format!(
            "meais-prepared-dataset-file-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::write(&regular_file, b"not a dir").expect("file fixture");
        assert!(!is_managed_temp_dir(&regular_file, &[]));
        assert!(!remove_managed_temp_dir_in_temp(&regular_file));
        fs::remove_file(&regular_file).expect("cleanup file fixture");

        #[cfg(unix)]
        {
            let user_data = tempfile::tempdir().expect("user data");
            fs::write(user_data.path().join("photo.txt"), b"photo").expect("photo");
            let link = std::env::temp_dir().join(format!(
                "meais-prepared-dataset-symlink-{}",
                uuid::Uuid::new_v4().simple()
            ));
            std::os::unix::fs::symlink(user_data.path(), &link).expect("symlink");
            assert!(!is_managed_temp_dir(&link, &[]));
            assert!(!remove_managed_temp_dir_in_temp(&link));
            assert!(fs::symlink_metadata(&link).is_ok());
            assert!(user_data.path().join("photo.txt").is_file());
            fs::remove_file(&link).expect("remove test symlink");
        }
    }
}
