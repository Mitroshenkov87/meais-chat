use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::Result;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub index: usize,
    pub start: u64,
    pub stop: u64,
    pub sha256: String,
}

pub fn settings_digest<T: Serialize>(payload: &T) -> Result<String> {
    let value = serde_json::to_value(payload)?;
    Ok(hex::encode(Sha256::digest(serde_json::to_vec(&value)?)))
}

pub fn write_json_atomic<T: Serialize>(path: &Path, payload: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let partial = append_suffix(path, ".partial");
    let mut output = serde_json::to_vec_pretty(payload)?;
    output.push(b'\n');
    fs::write(&partial, output)?;
    fs::rename(partial, path)?;
    Ok(())
}

pub fn write_plan(path: &Path, plan: &Value) -> Result<()> {
    write_json_atomic(path, plan)
}

pub fn append_journal(path: &Path, record: &ChunkRecord) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut journal = OpenOptions::new().create(true).append(true).open(path)?;
    serde_json::to_writer(&mut journal, record)?;
    journal.write_all(b"\n")?;
    Ok(())
}

pub fn load_done(path: &Path) -> BTreeMap<usize, ChunkRecord> {
    let Ok(file) = File::open(path) else {
        return BTreeMap::new();
    };
    let mut done = BTreeMap::new();
    for line in BufReader::new(file).lines() {
        let Ok(line) = line else {
            continue;
        };
        let Ok(record) = serde_json::from_str::<ChunkRecord>(line.trim()) else {
            continue;
        };
        done.insert(record.index, record);
    }
    done
}

pub fn pending(
    ranges: &[(u64, u64)],
    done: &BTreeMap<usize, ChunkRecord>,
) -> Vec<(usize, u64, u64)> {
    ranges
        .iter()
        .enumerate()
        .filter_map(|(index, (start, stop))| {
            let complete = done.get(&index).is_some_and(|record| {
                record.start == *start && record.stop == *stop && !record.sha256.is_empty()
            });
            (!complete).then_some((index, *start, *stop))
        })
        .collect()
}

pub fn chunk_path(folder: &Path, index: usize) -> PathBuf {
    folder.join(format!("{index:05}.mkv"))
}

pub fn publish_chunk(partial: &Path, final_path: &Path) -> Result<()> {
    if let Some(parent) = final_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(partial, final_path)?;
    Ok(())
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex::encode(digest.finalize()))
}

pub fn load_plan(path: &Path) -> Option<Value> {
    serde_json::from_slice::<Value>(&fs::read(path).ok()?)
        .ok()
        .filter(Value::is_object)
}

pub fn plan_matches(plan: &Value, digest: &str, source: &str, ranges: &[(u64, u64)]) -> bool {
    let expected = Value::Array(
        ranges
            .iter()
            .map(|(start, stop)| serde_json::json!([start, stop]))
            .collect(),
    );
    plan.get("settings_sha256").and_then(Value::as_str) == Some(digest)
        && plan.get("source").and_then(Value::as_str) == Some(source)
        && plan.get("ranges") == Some(&expected)
}

pub fn finished_records(
    journal: &Path,
    folder: &Path,
    ranges: &[(u64, u64)],
) -> BTreeMap<usize, ChunkRecord> {
    let done = load_done(journal);
    let mut usable = BTreeMap::new();
    for (index, (start, stop)) in ranges.iter().enumerate() {
        let Some(record) = done.get(&index) else {
            continue;
        };
        if record.start != *start || record.stop != *stop || record.sha256.is_empty() {
            continue;
        }
        let path = chunk_path(folder, index);
        if path.is_file() && file_sha256(&path).ok().as_deref() == Some(&record.sha256) {
            usable.insert(index, record.clone());
        }
    }
    usable
}

pub fn reset_chunks(folder: &Path) -> Result<()> {
    match fs::remove_file(folder.join("journal.jsonl")) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let chunks = folder.join("chunks");
    if !chunks.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(chunks)? {
        let path = entry?.path();
        if path.is_file()
            && (path.extension().and_then(|value| value.to_str()) == Some("mkv")
                || path
                    .file_name()
                    .and_then(|value| value.to_str())
                    .is_some_and(|name| name.ends_with(".partial")))
        {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        append_journal, chunk_path, file_sha256, load_done, pending, plan_matches, publish_chunk,
        settings_digest, write_plan, ChunkRecord,
    };

    #[test]
    fn resume_skips_finished_chunks_and_ignores_torn_lines() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let plan = directory.path().join("plan.json");
        write_plan(&plan, &json!({"chunks":2})).expect("plan");
        let journal = directory.path().join("journal.jsonl");
        append_journal(
            &journal,
            &ChunkRecord {
                index: 0,
                start: 0,
                stop: 10,
                sha256: "abc".into(),
            },
        )
        .expect("journal");
        std::fs::write(
            &journal,
            format!("{}{{torn", std::fs::read_to_string(&journal).expect("read")),
        )
        .expect("torn line");
        let done = load_done(&journal);
        assert_eq!(pending(&[(0, 10), (10, 20)], &done), [(1, 10, 20)]);
        let partial = directory.path().join("chunks/00001.mkv.partial");
        std::fs::create_dir_all(partial.parent().expect("parent")).expect("chunks");
        std::fs::write(&partial, b"ok").expect("partial");
        let final_path = chunk_path(&directory.path().join("chunks"), 1);
        publish_chunk(&partial, &final_path).expect("publish");
        assert_eq!(file_sha256(&final_path).expect("hash").len(), 64);
    }

    #[test]
    fn settings_digest_is_key_order_independent() {
        let left = json!({"b":2, "a":1});
        let right = json!({"a":1, "b":2});
        assert_eq!(
            settings_digest(&left).expect("digest"),
            settings_digest(&right).expect("digest")
        );
        let plan = json!({"settings_sha256":"d", "source":"in", "ranges":[[0,10]]});
        assert!(plan_matches(&plan, "d", "in", &[(0, 10)]));
    }
}
