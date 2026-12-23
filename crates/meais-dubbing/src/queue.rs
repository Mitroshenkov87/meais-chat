use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{DubbingError, Result};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DubQueueStatus {
    #[default]
    Queued,
    Running,
    Paused,
    #[serde(rename = "done", alias = "completed")]
    Completed,
    Failed,
    Cancelled,
}

impl DubQueueStatus {
    pub fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Running | Self::Paused)
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubQueueItem {
    pub id: String,
    pub path: PathBuf,
    #[serde(default)]
    pub output_path: Option<PathBuf>,
    #[serde(default)]
    pub status: DubQueueStatus,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

impl DubQueueItem {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let now = timestamp();
        Self {
            id: Uuid::new_v4().to_string(),
            path: path.into(),
            output_path: None,
            status: DubQueueStatus::Queued,
            attempts: 0,
            error: None,
            created_at: now.clone(),
            updated_at: now,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueueSummary {
    pub total: usize,
    pub queued: usize,
    pub running: usize,
    pub paused: usize,
    pub completed: usize,
    pub failed: usize,
    pub cancelled: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DubJobQueue {
    #[serde(default)]
    pub items: Vec<DubQueueItem>,
    #[serde(default)]
    pub paused: bool,
    #[serde(skip)]
    persistence_path: Option<PathBuf>,
}

impl DubJobQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        Self::load(&path).unwrap_or_else(|_| Self {
            items: Vec::new(),
            paused: false,
            persistence_path: Some(path),
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .map_err(|error| DubbingError::io(format!("reading {}", path.display()), error))?;
        let mut queue: Self = serde_json::from_str(&text)?;
        queue.persistence_path = Some(path.to_path_buf());
        queue.normalize();
        Ok(queue)
    }

    pub fn save(&self) -> Result<()> {
        let path = self.persistence_path.as_ref().ok_or_else(|| {
            DubbingError::invalid_input("dub queue", "no persistence path has been configured")
        })?;
        self.save_as(path)
    }

    pub fn save_as(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| {
                DubbingError::io(format!("creating {}", parent.display()), error)
            })?;
        }
        let temporary = path.with_file_name(format!(
            ".{}.{}.tmp",
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("dub-queue.json"),
            Uuid::new_v4().simple()
        ));
        let payload = serde_json::to_string_pretty(self)? + "\n";
        fs::write(&temporary, payload)
            .map_err(|error| DubbingError::io(format!("writing {}", temporary.display()), error))?;
        if let Err(error) = fs::rename(&temporary, path) {
            let _ = fs::remove_file(&temporary);
            return Err(DubbingError::io(
                format!("publishing {}", path.display()),
                error,
            ));
        }
        Ok(())
    }

    pub fn items(&self) -> &[DubQueueItem] {
        &self.items
    }

    pub fn add(&mut self, path: impl Into<PathBuf>) -> bool {
        self.add_with_output(path, None)
    }

    pub fn add_with_output(
        &mut self,
        path: impl Into<PathBuf>,
        output_path: Option<PathBuf>,
    ) -> bool {
        let path = absolute_path(path.into());
        if self
            .items
            .iter()
            .any(|item| item.path == path && item.status.is_active())
        {
            return false;
        }
        let mut item = DubQueueItem::new(path);
        item.output_path = output_path;
        self.items.push(item);
        true
    }

    pub fn remove(&mut self, id_or_path: &str) -> bool {
        let before = self.items.len();
        self.items.retain(|item| {
            item.status == DubQueueStatus::Running || !matches_item(item, id_or_path)
        });
        before != self.items.len()
    }

    pub fn reorder(&mut self, id_or_path: &str, new_index: usize) -> bool {
        let Some(index) = self
            .items
            .iter()
            .position(|item| matches_item(item, id_or_path))
        else {
            return false;
        };
        let item = self.items.remove(index);
        self.items.insert(new_index.min(self.items.len()), item);
        true
    }

    pub fn pause(&mut self) {
        self.paused = true;
    }

    pub fn resume(&mut self) {
        self.paused = false;
        for item in &mut self.items {
            if item.status == DubQueueStatus::Paused {
                item.status = DubQueueStatus::Queued;
                item.updated_at = timestamp();
            }
        }
    }

    pub fn pause_item(&mut self, id_or_path: &str) -> bool {
        self.mutate_active(id_or_path, |item| {
            if item.status == DubQueueStatus::Running {
                item.status = DubQueueStatus::Paused;
                true
            } else {
                false
            }
        })
    }

    pub fn resume_item(&mut self, id_or_path: &str) -> bool {
        self.mutate_active(id_or_path, |item| {
            if item.status == DubQueueStatus::Paused {
                item.status = DubQueueStatus::Queued;
                true
            } else {
                false
            }
        })
    }

    pub fn start_next(&mut self) -> Option<String> {
        if self.paused || self.running().is_some() {
            return None;
        }
        let item = self
            .items
            .iter_mut()
            .find(|item| item.status == DubQueueStatus::Queued)?;
        item.status = DubQueueStatus::Running;
        item.attempts = item.attempts.saturating_add(1);
        item.error = None;
        item.updated_at = timestamp();
        Some(item.id.clone())
    }

    pub fn running(&self) -> Option<&DubQueueItem> {
        self.items
            .iter()
            .find(|item| item.status == DubQueueStatus::Running)
    }

    pub fn mark_complete(&mut self, id_or_path: &str) -> bool {
        self.mutate_active(id_or_path, |item| {
            if matches!(
                item.status,
                DubQueueStatus::Running | DubQueueStatus::Paused
            ) {
                item.status = DubQueueStatus::Completed;
                item.error = None;
                true
            } else {
                false
            }
        })
    }

    pub fn mark_failed(&mut self, id_or_path: &str, error: impl Into<String>) -> bool {
        let error = error.into();
        self.mutate_active(id_or_path, |item| {
            if matches!(
                item.status,
                DubQueueStatus::Running | DubQueueStatus::Paused
            ) {
                item.status = DubQueueStatus::Failed;
                item.error = Some(error);
                true
            } else {
                false
            }
        })
    }

    pub fn cancel(&mut self, id_or_path: &str) -> bool {
        self.mutate_active(id_or_path, |item| {
            if item.status.is_active() {
                item.status = DubQueueStatus::Cancelled;
                true
            } else {
                false
            }
        })
    }

    pub fn retry(&mut self, id_or_path: &str) -> bool {
        let Some(item) = self
            .items
            .iter_mut()
            .find(|item| matches_item(item, id_or_path))
        else {
            return false;
        };
        if !matches!(
            item.status,
            DubQueueStatus::Failed | DubQueueStatus::Cancelled
        ) {
            return false;
        }
        item.status = DubQueueStatus::Queued;
        item.error = None;
        item.updated_at = timestamp();
        true
    }

    pub fn waiting(&self) -> usize {
        self.items
            .iter()
            .filter(|item| item.status == DubQueueStatus::Queued)
            .count()
    }

    pub fn summary(&self) -> QueueSummary {
        let mut summary = QueueSummary {
            total: self.items.len(),
            ..QueueSummary::default()
        };
        for item in &self.items {
            match item.status {
                DubQueueStatus::Queued => summary.queued += 1,
                DubQueueStatus::Running => summary.running += 1,
                DubQueueStatus::Paused => summary.paused += 1,
                DubQueueStatus::Completed => summary.completed += 1,
                DubQueueStatus::Failed => summary.failed += 1,
                DubQueueStatus::Cancelled => summary.cancelled += 1,
            }
        }
        summary
    }

    fn mutate_active(
        &mut self,
        id_or_path: &str,
        mutate: impl FnOnce(&mut DubQueueItem) -> bool,
    ) -> bool {
        let Some(item) = self
            .items
            .iter_mut()
            .find(|item| matches_item(item, id_or_path))
        else {
            return false;
        };
        let changed = mutate(item);
        if changed {
            item.updated_at = timestamp();
        }
        changed
    }

    fn normalize(&mut self) {
        let mut running = false;
        self.items
            .retain(|item| !item.id.is_empty() && !item.path.as_os_str().is_empty());
        for item in &mut self.items {
            if item.status == DubQueueStatus::Running {
                if running {
                    item.status = DubQueueStatus::Queued;
                }
                running = true;
            }
        }
    }
}

fn matches_item(item: &DubQueueItem, id_or_path: &str) -> bool {
    item.id == id_or_path || item.path.to_string_lossy() == id_or_path
}

fn absolute_path(path: PathBuf) -> PathBuf {
    fs::canonicalize(&path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path
        } else {
            std::env::current_dir()
                .map(|directory| directory.join(&path))
                .unwrap_or(path)
        }
    })
}

fn timestamp() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_runs_one_job_and_supports_completion_failure_and_retry() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let first = directory.path().join("one.mkv");
        let second = directory.path().join("two.mkv");
        fs::write(&first, b"one").expect("first film");
        fs::write(&second, b"two").expect("second film");
        let mut queue = DubJobQueue::new();
        assert!(queue.add(&first));
        assert!(queue.add(&second));
        assert!(!queue.add(&first));
        assert_eq!(queue.waiting(), 2);
        let first_id = queue.items[0].id.clone();
        let second_id = queue.items[1].id.clone();
        assert_eq!(queue.start_next().as_deref(), Some(first_id.as_str()));
        assert!(queue.start_next().is_none());
        assert_eq!(
            queue.running().expect("running").path,
            fs::canonicalize(&first).expect("canonical first")
        );
        assert!(queue.mark_failed(&first_id, "decode failed"));
        assert_eq!(queue.items[0].error.as_deref(), Some("decode failed"));
        assert!(queue.retry(&first_id));
        assert_eq!(queue.start_next().as_deref(), Some(first_id.as_str()));
        assert!(queue.mark_complete(&first_id));
        assert_eq!(queue.start_next().as_deref(), Some(second_id.as_str()));
        assert_eq!(queue.summary().completed, 1);
        assert_eq!(queue.summary().running, 1);
    }

    #[test]
    fn remove_reorder_pause_and_resume_follow_queue_rules() {
        let mut queue = DubJobQueue::new();
        assert!(queue.add("one.mkv"));
        assert!(queue.add("two.mkv"));
        assert!(queue.add("three.mkv"));
        let second = queue.items[1].id.clone();
        let third = queue.items[2].id.clone();
        assert!(queue.reorder(&third, 0));
        assert_eq!(queue.items[0].id, third);
        queue.pause();
        assert!(queue.start_next().is_none());
        queue.resume();
        assert_eq!(queue.start_next().as_deref(), Some(third.as_str()));
        assert!(!queue.remove(&third));
        assert!(queue.remove(&second));
        assert!(!queue.remove("missing"));
        assert!(queue.pause_item(&third));
        assert!(queue.running().is_none());
        assert!(queue.resume_item(&third));
        assert_eq!(queue.start_next().as_deref(), Some(third.as_str()));
    }

    #[test]
    fn persistence_round_trip_preserves_items_and_summary() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("state").join("dub-queue.json");
        let mut queue = DubJobQueue::open(&path);
        assert!(queue.add("film.mkv"));
        assert!(queue.add("other.mkv"));
        let first = queue.items[0].id.clone();
        queue.start_next();
        queue.save().expect("save queue");
        let loaded = DubJobQueue::load(&path).expect("load queue");
        assert_eq!(loaded.items, queue.items);
        assert_eq!(loaded.running().expect("running").id, first);
        assert_eq!(loaded.summary().queued, 1);
        let reopened = DubJobQueue::open(&path);
        assert_eq!(reopened.items.len(), 2);
    }

    #[test]
    fn broken_file_starts_empty_and_load_reports_an_error() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("queue.json");
        fs::write(&path, "{").expect("broken JSON");
        assert!(DubJobQueue::open(&path).items.is_empty());
        assert!(DubJobQueue::load(&path).is_err());
    }

    #[test]
    fn loading_repairs_multiple_running_rows() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("queue.json");
        let mut first = DubQueueItem::new("one.mkv");
        first.status = DubQueueStatus::Running;
        let mut second = DubQueueItem::new("two.mkv");
        second.status = DubQueueStatus::Running;
        let queue = DubJobQueue {
            items: vec![first, second],
            paused: false,
            persistence_path: None,
        };
        fs::write(&path, serde_json::to_string(&queue).expect("JSON")).expect("queue file");
        let loaded = DubJobQueue::load(path).expect("load");
        assert_eq!(loaded.items[0].status, DubQueueStatus::Running);
        assert_eq!(loaded.items[1].status, DubQueueStatus::Queued);
    }
}
