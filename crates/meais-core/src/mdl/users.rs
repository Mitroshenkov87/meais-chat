use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::mdl::adopt::atomic_write;
use crate::{MeaisError, Result};

pub const USERS_FILE: &str = ".users.json";

#[derive(Debug, Clone)]
pub struct ModelUsers {
    path: PathBuf,
}

impl ModelUsers {
    pub fn new(models_dir: impl AsRef<Path>) -> Self {
        Self {
            path: users_file(models_dir),
        }
    }

    pub fn from_file(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> BTreeMap<String, Value> {
        load_users(&self.path)
    }

    pub fn register(&self, model_id: &str, app: &str) -> Result<()> {
        add_user(model_id, app, &self.path)
    }

    pub fn unregister(&self, model_id: &str, app: &str) -> Result<()> {
        remove_user(model_id, app, &self.path)
    }

    pub fn users(&self, model_id: &str) -> Vec<String> {
        list_users(model_id, &self.path)
    }

    pub fn count(&self, model_id: &str) -> usize {
        user_count(model_id, &self.path)
    }

    pub fn blocks_delete(&self, model_ids: &[&str]) -> bool {
        blocks_delete(model_ids, &self.path)
    }
}

pub fn users_file(models_dir: impl AsRef<Path>) -> PathBuf {
    models_dir.as_ref().join(USERS_FILE)
}

pub fn load_users(path: impl AsRef<Path>) -> BTreeMap<String, Value> {
    let Ok(bytes) = fs::read(path) else {
        return BTreeMap::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

pub fn add_user(model_id: &str, app: &str, path: impl AsRef<Path>) -> Result<()> {
    let (model_id, app) = validate_names(model_id, app)?;
    let path = path.as_ref();
    let mut document = load_users(path);
    let value = document.remove(model_id).unwrap_or(Value::Null);
    document.insert(model_id.into(), with_app(value, app));
    write_users(path, &document)
}

pub fn remove_user(model_id: &str, app: &str, path: impl AsRef<Path>) -> Result<()> {
    let (model_id, app) = validate_names(model_id, app)?;
    let path = path.as_ref();
    if !path.is_file() {
        return Ok(());
    }
    let mut document = load_users(path);
    let Some(value) = document.remove(model_id) else {
        return Ok(());
    };
    document.insert(model_id.into(), without_app(value, app));
    write_users(path, &document)
}

pub fn list_users(model_id: &str, path: impl AsRef<Path>) -> Vec<String> {
    let document = load_users(path);
    document
        .get(model_id)
        .map(apps_for_value)
        .unwrap_or_default()
}

pub fn user_count(model_id: &str, path: impl AsRef<Path>) -> usize {
    let document = load_users(path);
    document
        .get(model_id)
        .map(|value| {
            let count = apps_for_value(value).len();
            if count == 0 && entry_blocks(value) {
                1
            } else {
                count
            }
        })
        .unwrap_or(0)
}

pub fn blocks_delete(model_ids: &[&str], path: impl AsRef<Path>) -> bool {
    let document = load_users(path);
    model_ids.iter().any(|model_id| {
        document
            .get(*model_id)
            .is_some_and(|value| entry_blocks(value))
    })
}

pub fn entry_blocks(value: &Value) -> bool {
    match value {
        Value::Bool(blocks) => *blocks,
        Value::Array(apps) => apps
            .iter()
            .any(|app| app.as_str().is_some_and(|app| !app.trim().is_empty())),
        Value::Object(object) => {
            object.get("legacy") == Some(&Value::Bool(true))
                || object.get("refs").is_some_and(entry_blocks)
        }
        Value::Null => false,
        _ => true,
    }
}

fn apps_for_value(value: &Value) -> Vec<String> {
    let refs = match value {
        Value::Array(refs) => refs.clone(),
        Value::Object(object) => object
            .get("refs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        _ => return Vec::new(),
    };
    refs.iter()
        .filter_map(Value::as_str)
        .filter(|app| !app.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

fn with_app(value: Value, app: &str) -> Value {
    match value {
        Value::Array(values) => {
            let mut apps = apps_for_value(&Value::Array(values));
            if !apps.iter().any(|name| name == app) {
                apps.push(app.into());
            }
            serde_json::to_value(apps).expect("string arrays serialize")
        }
        Value::Object(mut object) => {
            let refs = object.get("refs").cloned();
            let mut apps = refs.as_ref().map(apps_for_value).unwrap_or_default();
            if !apps.iter().any(|name| name == app) {
                apps.push(app.into());
            }
            if !matches!(refs, Some(Value::Array(_))) {
                object.insert("legacy".into(), Value::Bool(true));
            }
            object.insert(
                "refs".into(),
                serde_json::to_value(apps).expect("string arrays serialize"),
            );
            Value::Object(object)
        }
        Value::Bool(true) => {
            let mut object = Map::new();
            object.insert("legacy".into(), Value::Bool(true));
            object.insert("refs".into(), Value::Array(vec![Value::String(app.into())]));
            Value::Object(object)
        }
        _ => Value::Array(vec![Value::String(app.into())]),
    }
}

fn without_app(value: Value, app: &str) -> Value {
    match value {
        Value::Array(values) => Value::Array(
            values
                .into_iter()
                .filter(|value| value.as_str() != Some(app))
                .collect(),
        ),
        Value::Object(mut object) => {
            if let Some(refs) = object.get_mut("refs").and_then(Value::as_array_mut) {
                refs.retain(|value| value.as_str() != Some(app));
            }
            Value::Object(object)
        }
        other => other,
    }
}

fn write_users(path: &Path, document: &BTreeMap<String, Value>) -> Result<()> {
    atomic_write(path, &serde_json::to_vec_pretty(document)?)
}

fn validate_names<'a>(model_id: &'a str, app: &'a str) -> Result<(&'a str, &'a str)> {
    let model_id = model_id.trim();
    let app = app.trim();
    if model_id.is_empty() || app.is_empty() {
        return Err(MeaisError::InvalidDescriptor(
            "model id and app are required".into(),
        ));
    }
    Ok((model_id, app))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{blocks_delete, entry_blocks, list_users, load_users, ModelUsers};

    #[test]
    fn registration_merges_legacy_shapes_and_preserves_unknown_keys() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join(".users.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({
                "model": ["first-app"],
                "legacy": true,
                "other": {"refs": ["viewer"], "vendor": "keep"}
            }))
            .expect("users JSON"),
        )
        .expect("users file");
        let users = ModelUsers::from_file(&path);
        users.register("model", "second-app").expect("register");
        users
            .register("legacy", "new-app")
            .expect("legacy register");
        users.register("other", "canvas").expect("object register");
        assert_eq!(users.users("model"), vec!["first-app", "second-app"]);
        assert_eq!(users.count("legacy"), 1);
        let saved = load_users(&path);
        assert_eq!(saved["other"]["vendor"], "keep");
        assert_eq!(saved["legacy"]["legacy"], true);
        users.unregister("model", "first-app").expect("unregister");
        assert_eq!(users.users("model"), vec!["second-app"]);
        users
            .unregister("legacy", "new-app")
            .expect("legacy unregister");
        assert_eq!(load_users(&path)["legacy"]["legacy"], true);
        assert_eq!(users.count("legacy"), 1);
    }

    #[test]
    fn missing_and_corrupt_files_are_tolerated() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join(".users.json");
        assert!(load_users(&path).is_empty());
        std::fs::write(&path, b"not JSON").expect("corrupt users");
        assert!(load_users(&path).is_empty());
        let users = ModelUsers::from_file(&path);
        users.register("model", "canvas").expect("rewrite users");
        assert_eq!(list_users("model", &path), vec!["canvas"]);
    }

    #[test]
    fn delete_checks_use_legacy_and_modern_refcounts() {
        assert!(entry_blocks(&json!(true)));
        assert!(entry_blocks(&json!(["app"])));
        assert!(!entry_blocks(&json!([])));
        assert!(entry_blocks(&json!({"legacy": true, "refs": []})));
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join(".users.json");
        let users = ModelUsers::from_file(path);
        users.register("model", "canvas").expect("register");
        assert!(users.blocks_delete(&["model"]));
        users.unregister("model", "canvas").expect("unregister");
        assert!(!blocks_delete(&["model"], users.path()));
    }
}
