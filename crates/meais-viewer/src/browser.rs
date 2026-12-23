use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use image::ImageReader;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::formats::{detect_file_format, ImageDimensions, MediaClass, MediaFormat};
use crate::{Result, ViewerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortOrder {
    Name,
    NaturalName,
    ModifiedTime,
    Size,
    Dimensions,
    Extension,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortDirection {
    Ascending,
    Descending,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderFilter {
    pub text: String,
    #[serde(default)]
    pub formats: BTreeSet<MediaFormat>,
    pub min_size_bytes: Option<u64>,
    pub max_size_bytes: Option<u64>,
}

impl FolderFilter {
    pub fn matches(&self, entry: &FolderEntry) -> bool {
        let text_matches = self.text.trim().is_empty()
            || entry
                .file_name
                .to_ascii_lowercase()
                .contains(&self.text.trim().to_ascii_lowercase());
        let format_matches = self.formats.is_empty()
            || entry
                .format
                .is_some_and(|format| self.formats.contains(&format));
        let min_matches = self
            .min_size_bytes
            .is_none_or(|minimum| entry.size_bytes >= minimum);
        let max_matches = self
            .max_size_bytes
            .is_none_or(|maximum| entry.size_bytes <= maximum);
        text_matches && format_matches && min_matches && max_matches
    }

    pub fn validate(&self) -> Result<()> {
        if self
            .min_size_bytes
            .zip(self.max_size_bytes)
            .is_some_and(|(minimum, maximum)| minimum > maximum)
        {
            return Err(ViewerError::invalid_input(
                "folder filter",
                "minimum size must not exceed maximum size",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderEntry {
    pub path: PathBuf,
    pub file_name: String,
    pub extension: String,
    pub format: Option<MediaFormat>,
    pub size_bytes: u64,
    pub modified: Option<SystemTime>,
    pub dimensions: Option<ImageDimensions>,
}

impl FolderEntry {
    pub fn from_path(path: impl Into<PathBuf>, read_dimensions: bool) -> Result<Self> {
        let path = path.into();
        let metadata = fs::metadata(&path)
            .map_err(|error| ViewerError::io(format!("reading {}", path.display()), error))?;
        let detection = detect_file_format(&path)?;
        let dimensions = if read_dimensions
            && detection
                .as_ref()
                .is_some_and(|detected| detected.format.supports_native_decode())
        {
            ImageReader::open(&path)
                .and_then(ImageReader::with_guessed_format)
                .ok()
                .and_then(|reader| reader.into_dimensions().ok())
                .map(|(width, height)| ImageDimensions { width, height })
        } else {
            None
        };
        Ok(Self {
            file_name: path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .into(),
            extension: path
                .extension()
                .and_then(|extension| extension.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase(),
            format: detection.map(|detected| detected.format),
            path,
            size_bytes: metadata.len(),
            modified: metadata.modified().ok(),
            dimensions,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderScanOptions {
    pub recursive: bool,
    pub include_hidden: bool,
    pub include_videos: bool,
    pub read_dimensions: bool,
}

impl Default for FolderScanOptions {
    fn default() -> Self {
        Self {
            recursive: false,
            include_hidden: false,
            include_videos: true,
            read_dimensions: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThumbnailWindow {
    pub start: usize,
    pub end: usize,
    pub indices: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderIndex {
    pub root: PathBuf,
    entries: Vec<FolderEntry>,
    visible: Vec<usize>,
    selected: Option<usize>,
    pub sort_order: SortOrder,
    pub sort_direction: SortDirection,
    pub filter: FolderFilter,
}

impl FolderIndex {
    pub fn scan(root: impl AsRef<Path>) -> Result<Self> {
        Self::scan_with_options(root, FolderScanOptions::default())
    }

    pub fn scan_with_options(root: impl AsRef<Path>, options: FolderScanOptions) -> Result<Self> {
        let root = root.as_ref();
        if !root.is_dir() {
            return Err(ViewerError::invalid_input(
                "folder",
                format!("{} is not a directory", root.display()),
            ));
        }
        let mut entries = Vec::new();
        let walker = WalkDir::new(root)
            .max_depth(if options.recursive { usize::MAX } else { 1 })
            .follow_links(false)
            .sort_by_file_name();
        for item in walker.into_iter().filter_entry(|entry| {
            options.include_hidden
                || entry.depth() == 0
                || !entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with('.'))
        }) {
            let item = item?;
            if !item.file_type().is_file() {
                continue;
            }
            let extension_format = MediaFormat::from_path(item.path());
            if extension_format.is_none() {
                continue;
            }
            if !options.include_videos
                && extension_format.is_some_and(|format| format.class() == MediaClass::Video)
            {
                continue;
            }
            match FolderEntry::from_path(item.path().to_path_buf(), options.read_dimensions) {
                Ok(entry) => {
                    if options.include_videos
                        || entry
                            .format
                            .is_none_or(|format| format.class() != MediaClass::Video)
                    {
                        entries.push(entry);
                    }
                }
                Err(error) => {
                    tracing::debug!(path = %item.path().display(), %error, "Skipping unreadable folder entry");
                }
            }
        }
        let mut index = Self::from_entries(root.to_path_buf(), entries);
        index.sort()?;
        Ok(index)
    }

    pub fn from_entries(root: impl Into<PathBuf>, entries: Vec<FolderEntry>) -> Self {
        let visible = (0..entries.len()).collect();
        Self {
            root: root.into(),
            entries,
            visible,
            selected: None,
            sort_order: SortOrder::NaturalName,
            sort_direction: SortDirection::Ascending,
            filter: FolderFilter::default(),
        }
    }

    pub fn entries(&self) -> &[FolderEntry] {
        &self.entries
    }

    pub fn visible_len(&self) -> usize {
        self.visible.len()
    }

    pub fn is_empty(&self) -> bool {
        self.visible.is_empty()
    }

    pub fn visible_entries(&self) -> impl Iterator<Item = &FolderEntry> {
        self.visible
            .iter()
            .filter_map(|index| self.entries.get(*index))
    }

    pub fn entry(&self, visible_index: usize) -> Option<&FolderEntry> {
        self.entries.get(*self.visible.get(visible_index)?)
    }

    pub fn selected_index(&self) -> Option<usize> {
        self.selected
    }

    pub fn selected(&self) -> Option<&FolderEntry> {
        self.entry(self.selected?)
    }

    pub fn set_sort(&mut self, order: SortOrder, direction: SortDirection) -> Result<()> {
        self.sort_order = order;
        self.sort_direction = direction;
        self.sort()
    }

    pub fn set_filter(&mut self, filter: FolderFilter) -> Result<()> {
        filter.validate()?;
        self.filter = filter;
        self.rebuild_visible();
        Ok(())
    }

    pub fn clear_filter(&mut self) {
        self.filter = FolderFilter::default();
        self.rebuild_visible();
    }

    pub fn select(&mut self, visible_index: usize) -> Option<&FolderEntry> {
        if visible_index < self.visible.len() {
            self.selected = Some(visible_index);
        }
        self.selected()
    }

    pub fn select_path(&mut self, path: impl AsRef<Path>) -> Option<&FolderEntry> {
        let path = path.as_ref();
        self.selected = self.visible.iter().position(|index| {
            self.entries
                .get(*index)
                .is_some_and(|entry| entry.path == path)
        });
        self.selected()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<&FolderEntry> {
        self.step(1)
    }

    pub fn previous(&mut self) -> Option<&FolderEntry> {
        self.step(-1)
    }

    pub fn first(&mut self) -> Option<&FolderEntry> {
        if self.visible.is_empty() {
            self.selected = None;
        } else {
            self.selected = Some(0);
        }
        self.selected()
    }

    pub fn last(&mut self) -> Option<&FolderEntry> {
        self.selected = self.visible.len().checked_sub(1);
        self.selected()
    }

    pub fn thumbnail_window(&self, visible_items: usize) -> ThumbnailWindow {
        if self.visible.is_empty() || visible_items == 0 {
            return ThumbnailWindow {
                start: 0,
                end: 0,
                indices: Vec::new(),
            };
        }
        let count = visible_items.min(self.visible.len());
        let center = self.selected.unwrap_or(0).min(self.visible.len() - 1);
        let mut start = center.saturating_sub(count / 2);
        if start + count > self.visible.len() {
            start = self.visible.len() - count;
        }
        let end = start + count;
        ThumbnailWindow {
            start,
            end,
            indices: (start..end).collect(),
        }
    }

    fn step(&mut self, direction: isize) -> Option<&FolderEntry> {
        let length = self.visible.len();
        if length == 0 {
            self.selected = None;
            return None;
        }
        self.selected = Some(match self.selected {
            Some(selected) if direction >= 0 => (selected + 1) % length,
            Some(selected) => (selected + length - 1) % length,
            None if direction >= 0 => 0,
            None => length - 1,
        });
        self.selected()
    }

    fn sort(&mut self) -> Result<()> {
        let selected_path = self.selected().map(|entry| entry.path.clone());
        let order = self.sort_order;
        let direction = self.sort_direction;
        self.entries.sort_by(|left, right| {
            let ordering = compare_entries(left, right, order)
                .then_with(|| natural_cmp(&left.file_name, &right.file_name))
                .then_with(|| left.path.cmp(&right.path));
            match direction {
                SortDirection::Ascending => ordering,
                SortDirection::Descending => ordering.reverse(),
            }
        });
        self.rebuild_visible();
        if let Some(path) = selected_path {
            self.select_path(path);
        }
        Ok(())
    }

    fn rebuild_visible(&mut self) {
        let selected_path = self.selected().map(|entry| entry.path.clone());
        self.visible = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| self.filter.matches(entry))
            .map(|(index, _)| index)
            .collect();
        self.selected = selected_path.and_then(|path| {
            self.visible.iter().position(|index| {
                self.entries
                    .get(*index)
                    .is_some_and(|entry| entry.path == path)
            })
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThumbnailRequest {
    pub width: u32,
    pub height: u32,
    pub preserve_aspect_ratio: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThumbnailCacheKey {
    pub digest: String,
}

impl ThumbnailCacheKey {
    pub fn for_file(path: impl AsRef<Path>, request: ThumbnailRequest) -> Result<Self> {
        let path = path.as_ref();
        if request.width == 0 || request.height == 0 {
            return Err(ViewerError::invalid_input(
                "thumbnail size",
                "width and height must be greater than zero",
            ));
        }
        let metadata = fs::metadata(path)
            .map_err(|error| ViewerError::io(format!("reading {}", path.display()), error))?;
        let modified = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|duration| duration.as_nanos())
            .unwrap_or_default();
        let identity = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut hasher = Sha256::new();
        hasher.update(identity.to_string_lossy().as_bytes());
        hasher.update(metadata.len().to_le_bytes());
        hasher.update(modified.to_le_bytes());
        hasher.update(request.width.to_le_bytes());
        hasher.update(request.height.to_le_bytes());
        hasher.update([request.preserve_aspect_ratio as u8]);
        Ok(Self {
            digest: hex::encode(hasher.finalize()),
        })
    }

    pub fn disk_path(&self, cache_root: impl AsRef<Path>) -> PathBuf {
        cache_root
            .as_ref()
            .join("viewcraft-thumbnails-v1")
            .join(self.digest.get(..2).unwrap_or("other"))
            .join(format!("{}.rgba", self.digest))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedThumbnail {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

#[derive(Debug)]
pub struct ThumbnailCache {
    capacity: usize,
    entries: HashMap<ThumbnailCacheKey, CachedThumbnail>,
    recency: VecDeque<ThumbnailCacheKey>,
}

impl ThumbnailCache {
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(ViewerError::invalid_input(
                "thumbnail cache",
                "capacity must be greater than zero",
            ));
        }
        Ok(Self {
            capacity,
            entries: HashMap::new(),
            recency: VecDeque::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&mut self, key: &ThumbnailCacheKey) -> Option<&CachedThumbnail> {
        if !self.entries.contains_key(key) {
            return None;
        }
        self.touch(key);
        self.entries.get(key)
    }

    pub fn insert(&mut self, key: ThumbnailCacheKey, thumbnail: CachedThumbnail) {
        if self.entries.insert(key.clone(), thumbnail).is_some() {
            self.touch(&key);
            return;
        }
        self.touch(&key);
        while self.entries.len() > self.capacity {
            if let Some(oldest) = self.recency.pop_front() {
                self.entries.remove(&oldest);
            }
        }
    }

    pub fn remove(&mut self, key: &ThumbnailCacheKey) -> Option<CachedThumbnail> {
        self.recency.retain(|candidate| candidate != key);
        self.entries.remove(key)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.recency.clear();
    }

    fn touch(&mut self, key: &ThumbnailCacheKey) {
        self.recency.retain(|candidate| candidate != key);
        self.recency.push_back(key.clone());
    }
}

fn compare_entries(left: &FolderEntry, right: &FolderEntry, order: SortOrder) -> Ordering {
    match order {
        SortOrder::Name => left
            .file_name
            .to_ascii_lowercase()
            .cmp(&right.file_name.to_ascii_lowercase()),
        SortOrder::NaturalName => natural_cmp(&left.file_name, &right.file_name),
        SortOrder::ModifiedTime => left.modified.cmp(&right.modified),
        SortOrder::Size => left.size_bytes.cmp(&right.size_bytes),
        SortOrder::Dimensions => left
            .dimensions
            .map(|dimensions| u64::from(dimensions.width) * u64::from(dimensions.height))
            .cmp(
                &right
                    .dimensions
                    .map(|dimensions| u64::from(dimensions.width) * u64::from(dimensions.height)),
            )
            .then_with(|| left.dimensions.cmp(&right.dimensions)),
        SortOrder::Extension => left.extension.cmp(&right.extension),
    }
}

fn natural_cmp(left: &str, right: &str) -> Ordering {
    let left = left.as_bytes();
    let right = right.as_bytes();
    let mut left_index = 0;
    let mut right_index = 0;
    while left_index < left.len() && right_index < right.len() {
        if left[left_index].is_ascii_digit() && right[right_index].is_ascii_digit() {
            let left_end = digit_run_end(left, left_index);
            let right_end = digit_run_end(right, right_index);
            let left_digits = trim_leading_zeroes(&left[left_index..left_end]);
            let right_digits = trim_leading_zeroes(&right[right_index..right_end]);
            let ordering = left_digits
                .len()
                .cmp(&right_digits.len())
                .then_with(|| left_digits.cmp(right_digits))
                .then_with(|| (left_end - left_index).cmp(&(right_end - right_index)));
            if ordering != Ordering::Equal {
                return ordering;
            }
            left_index = left_end;
            right_index = right_end;
        } else {
            let left_character = left[left_index].to_ascii_lowercase();
            let right_character = right[right_index].to_ascii_lowercase();
            let ordering = left_character.cmp(&right_character);
            if ordering != Ordering::Equal {
                return ordering;
            }
            left_index += 1;
            right_index += 1;
        }
    }
    left.len().cmp(&right.len())
}

fn digit_run_end(bytes: &[u8], start: usize) -> usize {
    bytes[start..]
        .iter()
        .position(|byte| !byte.is_ascii_digit())
        .map(|offset| start + offset)
        .unwrap_or(bytes.len())
}

fn trim_leading_zeroes(mut digits: &[u8]) -> &[u8] {
    while digits.len() > 1 && digits[0] == b'0' {
        digits = &digits[1..];
    }
    digits
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{
        FolderEntry, FolderFilter, FolderIndex, SortDirection, SortOrder, ThumbnailCache,
        ThumbnailCacheKey, ThumbnailRequest,
    };
    use crate::formats::MediaFormat;

    fn entry(name: &str, size: u64) -> FolderEntry {
        FolderEntry {
            path: name.into(),
            file_name: name.into(),
            extension: "png".into(),
            format: Some(MediaFormat::Png),
            size_bytes: size,
            modified: None,
            dimensions: None,
        }
    }

    #[test]
    fn natural_sort_handles_numeric_runs() {
        let mut index = FolderIndex::from_entries(
            ".",
            vec![
                entry("image10.png", 1),
                entry("image2.png", 2),
                entry("image1.png", 3),
            ],
        );
        index.sort().expect("sorting");
        let names: Vec<_> = index
            .visible_entries()
            .map(|entry| entry.file_name.as_str())
            .collect();
        assert_eq!(names, ["image1.png", "image2.png", "image10.png"]);
    }

    #[test]
    fn navigation_wraps_and_filtering_preserves_all_entries() {
        let mut index = FolderIndex::from_entries(
            ".",
            vec![entry("a.png", 1), entry("b.png", 20), entry("c.png", 3)],
        );
        index
            .set_filter(FolderFilter {
                min_size_bytes: Some(2),
                ..FolderFilter::default()
            })
            .expect("filter");
        assert_eq!(index.visible_len(), 2);
        assert_eq!(
            index.previous().map(|entry| entry.file_name.as_str()),
            Some("c.png")
        );
        assert_eq!(
            index.previous().map(|entry| entry.file_name.as_str()),
            Some("b.png")
        );
        assert_eq!(
            index.next().map(|entry| entry.file_name.as_str()),
            Some("c.png")
        );
        index.clear_filter();
        assert_eq!(index.visible_len(), 3);
    }

    #[test]
    fn sorting_and_windows_keep_selection_stable() {
        let mut index = FolderIndex::from_entries(
            ".",
            (0..10)
                .map(|number| entry(&format!("{number}.png"), number))
                .collect(),
        );
        index.select_path("5.png");
        index
            .set_sort(SortOrder::Size, SortDirection::Descending)
            .expect("sort");
        assert_eq!(
            index.selected().map(|entry| entry.file_name.as_str()),
            Some("5.png")
        );
        let window = index.thumbnail_window(4);
        assert_eq!(window.indices.len(), 4);
        assert!(window
            .indices
            .contains(&index.selected_index().expect("selection")));
    }

    #[test]
    fn thumbnail_cache_evicts_the_least_recently_used_item() {
        let key = |name: &str| ThumbnailCacheKey {
            digest: name.into(),
        };
        let thumbnail = || super::CachedThumbnail {
            width: 1,
            height: 1,
            rgba8: vec![0, 0, 0, 255],
        };
        let mut cache = ThumbnailCache::new(2).expect("cache");
        cache.insert(key("aa"), thumbnail());
        cache.insert(key("bb"), thumbnail());
        cache.get(&key("aa")).expect("cached thumbnail");
        cache.insert(key("cc"), thumbnail());
        assert!(cache.get(&key("bb")).is_none());
        assert!(cache.get(&key("aa")).is_some());
    }

    #[test]
    fn cache_keys_track_file_identity_and_requested_size() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("image.png");
        fs::write(&path, b"first").expect("image bytes");
        let small = ThumbnailCacheKey::for_file(
            &path,
            ThumbnailRequest {
                width: 64,
                height: 64,
                preserve_aspect_ratio: true,
            },
        )
        .expect("small key");
        let large = ThumbnailCacheKey::for_file(
            &path,
            ThumbnailRequest {
                width: 128,
                height: 128,
                preserve_aspect_ratio: true,
            },
        )
        .expect("large key");
        assert_ne!(small, large);
        assert!(small
            .disk_path(directory.path())
            .ends_with(format!("{}.rgba", small.digest)));
    }
}
