use std::io;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::persistence::{
    backup_path, read_json_with_backup, remove_with_backup, write_json_with_backup,
};
use crate::MeaisPaths;

pub const JOB_HISTORY_SCHEMA: &str = "meais-job-history/1";
pub const JOB_HISTORY_LIMIT: usize = 500;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobHistoryStatus {
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobHistoryEntry {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub status: JobHistoryStatus,
    pub started_at: DateTime<Utc>,
    pub ended_at: DateTime<Utc>,
    #[serde(default)]
    pub parameters: Value,
    #[serde(default)]
    pub output_paths: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl JobHistoryEntry {
    pub fn new(
        id: impl Into<String>,
        kind: impl Into<String>,
        title: impl Into<String>,
        status: JobHistoryStatus,
        started_at: DateTime<Utc>,
        parameters: Value,
    ) -> Self {
        Self {
            id: id.into(),
            kind: kind.into(),
            title: title.into(),
            status,
            started_at,
            ended_at: Utc::now(),
            parameters,
            output_paths: Vec::new(),
            error: None,
            hint: None,
        }
    }

    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        let error = error.into();
        self.hint = Some(fix_hint(&self.kind, &error));
        self.error = Some(error);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobHistory {
    pub schema: String,
    #[serde(default)]
    pub entries: Vec<JobHistoryEntry>,
}

impl Default for JobHistory {
    fn default() -> Self {
        Self {
            schema: JOB_HISTORY_SCHEMA.into(),
            entries: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct JobHistoryStore {
    path: PathBuf,
}

impl JobHistoryStore {
    pub fn new(paths: &MeaisPaths) -> Self {
        Self::from_path(paths.home().join("jobs").join("history.json"))
    }

    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn backup_path(&self) -> PathBuf {
        backup_path(&self.path)
    }

    pub fn load(&self) -> io::Result<JobHistory> {
        match read_json_with_backup::<JobHistory>(&self.path) {
            Ok(recovered) => {
                if recovered.value.schema != JOB_HISTORY_SCHEMA {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "unsupported job history schema `{}`",
                            recovered.value.schema
                        ),
                    ));
                }
                Ok(recovered.value)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(JobHistory::default()),
            Err(error) => Err(error),
        }
    }

    pub fn record(&self, entry: JobHistoryEntry) -> io::Result<JobHistory> {
        let mut history = self.load()?;
        if let Some(existing) = history
            .entries
            .iter_mut()
            .find(|existing| existing.id == entry.id)
        {
            *existing = entry;
        } else {
            history.entries.insert(0, entry);
        }
        history.entries.sort_by(|left, right| {
            right
                .ended_at
                .cmp(&left.ended_at)
                .then_with(|| left.id.cmp(&right.id))
        });
        history.entries.truncate(JOB_HISTORY_LIMIT);
        write_json_with_backup(&self.path, &history)?;
        Ok(history)
    }

    pub fn get(&self, id: &str) -> io::Result<Option<JobHistoryEntry>> {
        Ok(self
            .load()?
            .entries
            .into_iter()
            .find(|entry| entry.id == id))
    }

    pub fn clear(&self) -> io::Result<()> {
        remove_with_backup(&self.path)
    }
}

pub fn fix_hint(kind: &str, error: &str) -> String {
    let normalized = error.to_ascii_lowercase();
    if normalized.contains("cancel") {
        return "Use Retry when you are ready to run the job again.".into();
    }
    if normalized.contains("out of memory")
        || normalized.contains("vram")
        || normalized.contains("cuda")
    {
        return "Free GPU memory, close other GPU workloads, or choose smaller image, batch, and model settings that fit 16 GB before retrying.".into();
    }
    if normalized.contains("sha")
        || normalized.contains("checksum")
        || normalized.contains("digest")
    {
        return "Verify the source URL and the expected SHA-256, then remove or replace the mismatched destination or partial download before retrying.".into();
    }
    if normalized.contains("http")
        || normalized.contains("network")
        || normalized.contains("connection")
        || normalized.contains("dns")
    {
        return "Check the network connection and source URL, then retry the download.".into();
    }
    if normalized.contains("not found")
        || normalized.contains("no such file")
        || normalized.contains("does not exist")
    {
        return "Check that the saved input, model, dataset, and output paths exist and are accessible, then retry.".into();
    }
    if kind == "lora" || normalized.contains("model age") || normalized.contains("dataset") {
        return "Open Model Forge and correct the validation errors, including Model age, dataset, and training paths, before retrying.".into();
    }
    if normalized.contains("worker") || normalized.contains("python") {
        return "Check that Python, the MEAIS worker scripts, and the selected model are installed, then retry.".into();
    }
    "Review the error and the saved input paths, correct the local environment, and then use Retry."
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, ended_at: DateTime<Utc>) -> JobHistoryEntry {
        JobHistoryEntry {
            id: id.into(),
            kind: "canvas".into(),
            title: "Image generation".into(),
            status: JobHistoryStatus::Completed,
            started_at: ended_at,
            ended_at,
            parameters: serde_json::json!({"prompt": "test"}),
            output_paths: vec![PathBuf::from("output.png")],
            error: None,
            hint: None,
        }
    }

    #[test]
    fn history_is_bounded_and_survives_reopening() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let store = JobHistoryStore::from_path(directory.path().join("history.json"));
        let start = Utc::now();
        for index in 0..(JOB_HISTORY_LIMIT + 3) {
            let timestamp = start + chrono::Duration::seconds(index as i64);
            store
                .record(entry(&format!("job-{index}"), timestamp))
                .expect("record job");
        }
        let history = store.load().expect("reload history");
        assert_eq!(history.entries.len(), JOB_HISTORY_LIMIT);
        assert_eq!(
            history.entries[0].id,
            format!("job-{}", JOB_HISTORY_LIMIT + 2)
        );
        assert!(!history.entries.iter().any(|entry| entry.id == "job-0"));
    }

    #[test]
    fn failures_have_readable_errors_and_specific_hints() {
        let entry = entry("failed", Utc::now())
            .with_error("CUDA out of memory while allocating the image tensor");
        assert_eq!(
            entry.error.as_deref(),
            Some("CUDA out of memory while allocating the image tensor")
        );
        assert!(entry.hint.as_deref().unwrap_or_default().contains("16 GB"));
        assert!(fix_hint("download", "checksum mismatch").contains("SHA-256"));
    }

    #[test]
    fn corrupt_main_history_falls_back_to_the_previous_write() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("history.json");
        let store = JobHistoryStore::from_path(&path);
        store
            .record(entry("first", Utc::now()))
            .expect("first record");
        store
            .record(entry("second", Utc::now()))
            .expect("second record");
        std::fs::write(&path, b"invalid").expect("corrupt main history");
        let history = store.load().expect("backup history");
        assert_eq!(history.entries.len(), 1);
        assert_eq!(history.entries[0].id, "first");
    }
}
