use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant, SystemTime};

use crate::i18n::{message, t, Language};
use egui::{
    Color32, ColorImage, Rect, Response, Sense, Stroke, StrokeKind, TextureHandle, Ui, Vec2,
};

use crate::icons::{paint_icon, OrbIcon};
use crate::theme::{BORDER, CANVAS, ELEVATED, HONEY, TEXT_SECONDARY};

const DEFAULT_MAX_ENTRIES: usize = 160;
const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECODE_DIMENSION: u32 = 16_384;
const MAX_IN_FLIGHT: usize = 8;
const FAILED_RETRY_BASE_DELAY: Duration = Duration::from_millis(500);
const FAILED_RETRY_MAX_DELAY: Duration = Duration::from_secs(10);
const PENDING_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ThumbnailKey {
    path: PathBuf,
    max_dimension: u32,
    size: u64,
    modified: Option<SystemTime>,
}

struct DecodeRequest {
    key: ThumbnailKey,
}

struct DecodeResult {
    key: ThumbnailKey,
    result: Result<ColorImage, String>,
}

enum CachedImage {
    Ready(TextureHandle, usize),
    Failed {
        error: String,
        failed_at: Instant,
        attempts: u32,
    },
}

struct CacheEntry {
    image: CachedImage,
    last_used: u64,
}

pub enum Thumbnail {
    Loading,
    Ready(TextureHandle),
    Failed(String),
}

pub struct ThumbnailCache {
    sender: Sender<DecodeResult>,
    receiver: Receiver<DecodeResult>,
    entries: HashMap<ThumbnailKey, CacheEntry>,
    pending: HashMap<ThumbnailKey, Instant>,
    max_entries: usize,
    max_bytes: usize,
    bytes: usize,
    clock: u64,
    failed_retry_base_delay: Duration,
}

impl Default for ThumbnailCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_ENTRIES, DEFAULT_MAX_BYTES)
    }
}

impl ThumbnailCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            sender,
            receiver,
            entries: HashMap::new(),
            pending: HashMap::new(),
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            bytes: 0,
            clock: 0,
            failed_retry_base_delay: FAILED_RETRY_BASE_DELAY,
        }
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn get(&mut self, ctx: &egui::Context, path: &Path, max_dimension: u32) -> Thumbnail {
        self.poll(ctx);
        let (size, modified) = file_stamp(path);
        let key = ThumbnailKey {
            path: path.to_path_buf(),
            max_dimension: max_dimension.max(16),
            size,
            modified,
        };
        self.clock = self.clock.wrapping_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = self.clock;
            match &entry.image {
                CachedImage::Ready(texture, _) => return Thumbnail::Ready(texture.clone()),
                CachedImage::Failed {
                    error,
                    failed_at,
                    attempts,
                } => {
                    let delay = retry_delay(self.failed_retry_base_delay, *attempts);
                    let remaining = delay.saturating_sub(failed_at.elapsed());
                    if !remaining.is_zero() {
                        ctx.request_repaint_after(remaining.max(Duration::from_millis(10)));
                        return Thumbnail::Failed(error.clone());
                    }
                }
            }
        }
        if self.pending.len() < MAX_IN_FLIGHT && !self.pending.contains_key(&key) {
            self.pending.insert(key.clone(), Instant::now());
            let sender = self.sender.clone();
            let request = DecodeRequest { key: key.clone() };
            if let Err(error) = std::thread::Builder::new()
                .name("meais-thumbnail".into())
                .spawn(move || decode_request(request, sender))
            {
                self.pending.remove(&key);
                self.insert(
                    ctx,
                    key.clone(),
                    Err(format!("Could not start image decoder: {error}")),
                );
            }
            ctx.request_repaint_after(Duration::from_millis(60));
        }
        Thumbnail::Loading
    }

    fn poll(&mut self, ctx: &egui::Context) {
        loop {
            match self.receiver.try_recv() {
                Ok(result) => {
                    self.pending.remove(&result.key);
                    self.insert(ctx, result.key, result.result);
                    ctx.request_repaint();
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }
        let expired: Vec<ThumbnailKey> = self
            .pending
            .iter()
            .filter(|(_, started)| started.elapsed() >= PENDING_TIMEOUT)
            .map(|(key, _)| key.clone())
            .collect();
        for key in expired {
            self.pending.remove(&key);
            self.insert(ctx, key, Err("Image decoding timed out".into()));
        }
    }

    fn remove_entry(&mut self, key: &ThumbnailKey) {
        if let Some(previous) = self.entries.remove(key) {
            if let CachedImage::Ready(_, bytes) = previous.image {
                self.bytes = self.bytes.saturating_sub(bytes);
            }
        }
    }

    fn insert(
        &mut self,
        ctx: &egui::Context,
        key: ThumbnailKey,
        result: Result<ColorImage, String>,
    ) {
        self.clock = self.clock.wrapping_add(1);
        let image = match result {
            Ok(image) => {
                let bytes = std::mem::size_of_val(image.pixels());
                let name = format!("{} · {}px", key.path.display(), key.max_dimension);
                let texture = ctx.load_texture(name, image, egui::TextureOptions::LINEAR);
                CachedImage::Ready(texture, bytes)
            }
            Err(error) => {
                let attempts = self
                    .entries
                    .get(&key)
                    .and_then(|entry| match &entry.image {
                        CachedImage::Failed { attempts, .. } => Some(*attempts),
                        CachedImage::Ready(_, _) => None,
                    })
                    .unwrap_or(0)
                    .saturating_add(1);
                CachedImage::Failed {
                    error,
                    failed_at: Instant::now(),
                    attempts,
                }
            }
        };
        let stale: Vec<ThumbnailKey> = self
            .entries
            .keys()
            .filter(|existing| {
                existing.path == key.path
                    && existing.max_dimension == key.max_dimension
                    && **existing != key
            })
            .cloned()
            .collect();
        for old_key in stale {
            self.remove_entry(&old_key);
        }
        self.remove_entry(&key);
        if let CachedImage::Ready(_, bytes) = &image {
            self.bytes = self.bytes.saturating_add(*bytes);
        }
        self.entries.insert(
            key,
            CacheEntry {
                image,
                last_used: self.clock,
            },
        );
        self.evict_least_recently_used();
    }

    fn evict_least_recently_used(&mut self) {
        while self.entries.len() > self.max_entries || self.bytes > self.max_bytes {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            self.remove_entry(&oldest);
        }
    }
}

fn file_stamp(path: &Path) -> (u64, Option<SystemTime>) {
    match std::fs::metadata(path) {
        Ok(metadata) => (metadata.len(), metadata.modified().ok()),
        Err(_) => (0, None),
    }
}

fn retry_delay(base: Duration, attempts: u32) -> Duration {
    let shift = attempts.saturating_sub(1).min(10);
    base.checked_mul(1_u32 << shift)
        .unwrap_or(FAILED_RETRY_MAX_DELAY)
        .min(FAILED_RETRY_MAX_DELAY)
}

fn decode_request(request: DecodeRequest, sender: Sender<DecodeResult>) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        decode_thumbnail(&request.key.path, request.key.max_dimension)
    }))
    .unwrap_or_else(|panic| {
        let detail = panic
            .downcast_ref::<&str>()
            .map(|text| (*text).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".into());
        Err(format!("Image decoder panicked: {detail}"))
    });
    let _ = sender.send(DecodeResult {
        key: request.key,
        result,
    });
}

fn decode_thumbnail(path: &Path, max_dimension: u32) -> Result<ColorImage, String> {
    let mut reader = image::ImageReader::open(path)
        .map_err(|error| format!("Could not open {}: {error}", path.display()))?
        .with_guessed_format()
        .map_err(|error| format!("Could not detect {}: {error}", path.display()))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIMENSION);
    limits.max_image_height = Some(MAX_DECODE_DIMENSION);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let image = reader
        .decode()
        .map_err(|error| format!("Could not decode {}: {error}", path.display()))?;
    let image = image.thumbnail(max_dimension, max_dimension).into_rgba8();
    let (width, height) = image.dimensions();
    Ok(ColorImage::from_rgba_unmultiplied(
        [width as usize, height as usize],
        image.as_raw(),
    ))
}

pub fn thumbnail_tile(
    ui: &mut Ui,
    language: Language,
    cache: &mut ThumbnailCache,
    path: &Path,
    size: Vec2,
    selected: bool,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let mut load_error = None;
    if ui.is_rect_visible(rect) {
        let fill = if response.is_pointer_button_down_on() || selected {
            ELEVATED
        } else {
            CANVAS
        };
        let border = if selected || response.hovered() {
            HONEY
        } else {
            BORDER
        };
        ui.painter().rect(
            rect,
            crate::theme::RADIUS_SMALL,
            fill,
            Stroke::new(if selected { 2.0 } else { 1.0 }, border),
            StrokeKind::Inside,
        );
        let image_rect = rect.shrink(3.0);
        match cache.get(ui.ctx(), path, size.max_elem().ceil() as u32) {
            Thumbnail::Loading => {
                paint_icon(
                    ui.painter(),
                    Rect::from_center_size(rect.center(), Vec2::splat(size.min_elem() * 0.42)),
                    OrbIcon::Images,
                    false,
                );
                ui.painter().text(
                    egui::pos2(rect.center().x, rect.bottom() - 12.0),
                    egui::Align2::CENTER_CENTER,
                    t(language, "Loading"),
                    egui::FontId::proportional(10.0),
                    TEXT_SECONDARY,
                );
            }
            Thumbnail::Ready(texture) => {
                ui.painter().image(
                    texture.id(),
                    fit_rect(image_rect, texture.resolution_vec2()),
                    Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            Thumbnail::Failed(error) => {
                paint_icon(
                    ui.painter(),
                    Rect::from_center_size(rect.center(), Vec2::splat(size.min_elem() * 0.42)),
                    OrbIcon::Error,
                    false,
                );
                load_error = Some(error);
            }
        }
    }
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::accesskit::Role::Button,
            ui.is_enabled(),
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        )
    });
    if let Some(error) = load_error {
        response.on_hover_text(message(language, &error))
    } else {
        response.on_hover_text(path.display().to_string())
    }
}

fn fit_rect(bounds: Rect, image_size: Vec2) -> Rect {
    if image_size.x <= 0.0 || image_size.y <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / image_size.x)
        .min(bounds.height() / image_size.y)
        .max(0.0);
    Rect::from_center_size(bounds.center(), image_size * scale)
}

pub fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "avif" | "gif" | "bmp" | "tif" | "tiff"
            )
        })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TEST_FILE_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn fitted_images_keep_aspect_ratio_and_stay_inside_the_tile() {
        let bounds = Rect::from_min_size(egui::pos2(10.0, 20.0), Vec2::new(200.0, 100.0));
        let fitted = fit_rect(bounds, Vec2::new(400.0, 100.0));
        assert_eq!(fitted.size(), Vec2::new(200.0, 50.0));
        assert_eq!(fitted.center(), bounds.center());
        assert!(bounds.contains_rect(fitted));
    }

    #[test]
    fn decoder_downscales_on_the_worker_side() {
        let path = std::env::temp_dir().join(format!(
            "meais-thumbnail-test-{}-{}.png",
            std::process::id(),
            NEXT_TEST_FILE_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let image = image::RgbaImage::from_pixel(320, 160, image::Rgba([20, 40, 60, 255]));
        image.save(&path).expect("save test image");
        let decoded = decode_thumbnail(&path, 64).expect("decode test image");
        let _ = std::fs::remove_file(path);
        assert_eq!(decoded.resolution(), [64, 32]);
    }

    fn write_png(path: &Path, width: u32, height: u32, rgb: [u8; 3]) {
        let image =
            image::RgbaImage::from_pixel(width, height, image::Rgba([rgb[0], rgb[1], rgb[2], 255]));
        image.save(path).expect("save test png");
    }

    fn wait_for_decode(cache: &mut ThumbnailCache, ctx: &egui::Context) {
        for _ in 0..400 {
            cache.poll(ctx);
            if cache.pending.is_empty() {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("thumbnail decode did not finish in time");
    }

    #[test]
    fn failed_thumbnails_back_off_and_retry_after_transient_errors() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("locked-or-missing.png");
        let ctx = egui::Context::default();
        let mut cache = ThumbnailCache::new(16, 16 * 1024 * 1024);

        assert!(matches!(cache.get(&ctx, &path, 64), Thumbnail::Loading));
        wait_for_decode(&mut cache, &ctx);
        assert!(matches!(cache.get(&ctx, &path, 64), Thumbnail::Failed(_)));

        // Within the backoff TTL a failure is cached and no decode is respawned.
        assert!(matches!(cache.get(&ctx, &path, 64), Thumbnail::Failed(_)));
        assert!(!cache.has_pending());

        // Backdate the failure timestamp to simulate expiry of the retry TTL.
        for entry in cache.entries.values_mut() {
            if let CachedImage::Failed {
                failed_at,
                attempts,
                ..
            } = &mut entry.image
            {
                assert_eq!(*attempts, 1);
                *failed_at = Instant::now() - retry_delay(cache.failed_retry_base_delay, *attempts);
            }
        }
        assert!(matches!(cache.get(&ctx, &path, 64), Thumbnail::Loading));
        assert!(cache.has_pending());
        wait_for_decode(&mut cache, &ctx);
        let mut saw_second_attempt = false;
        for entry in cache.entries.values() {
            if let CachedImage::Failed { attempts, .. } = &entry.image {
                assert_eq!(*attempts, 2);
                saw_second_attempt = true;
            }
        }
        assert!(saw_second_attempt);

        // Once the file appears, a fresh key loads it without waiting on stale backoff.
        write_png(&path, 80, 40, [200, 10, 10]);
        assert!(matches!(cache.get(&ctx, &path, 64), Thumbnail::Loading));
        wait_for_decode(&mut cache, &ctx);
        match cache.get(&ctx, &path, 64) {
            Thumbnail::Ready(texture) => {
                assert_eq!(texture.resolution(), [64, 32]);
            }
            Thumbnail::Failed(error) => panic!("expected ready thumbnail, got {error}"),
            Thumbnail::Loading => panic!("expected ready thumbnail after retry, still loading"),
        }
    }

    #[test]
    fn overwritten_thumbnails_reload_when_size_or_mtime_changes() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("overwrite.png");
        let ctx = egui::Context::default();
        let mut cache = ThumbnailCache::new(16, 16 * 1024 * 1024);

        write_png(&path, 64, 64, [255, 0, 0]);
        assert!(matches!(cache.get(&ctx, &path, 64), Thumbnail::Loading));
        wait_for_decode(&mut cache, &ctx);
        match cache.get(&ctx, &path, 64) {
            Thumbnail::Ready(texture) => assert_eq!(texture.resolution(), [64, 64]),
            _ => panic!("initial thumbnail should be ready"),
        }

        // Overwrite with a different size and force a distinct mtime for coarse filesystems.
        write_png(&path, 128, 64, [0, 0, 255]);
        let later = SystemTime::now() + Duration::from_secs(2);
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_modified(later).unwrap();
        drop(file);

        assert!(matches!(cache.get(&ctx, &path, 64), Thumbnail::Loading));
        wait_for_decode(&mut cache, &ctx);
        match cache.get(&ctx, &path, 64) {
            Thumbnail::Ready(texture) => assert_eq!(texture.resolution(), [64, 32]),
            Thumbnail::Failed(error) => panic!("expected reloaded thumbnail, got {error}"),
            Thumbnail::Loading => panic!("expected reloaded thumbnail to be ready"),
        }
        assert_eq!(
            cache.entries.len(),
            1,
            "stale stamp entry should be evicted"
        );
    }

    #[test]
    fn stale_pending_entries_expire_instead_of_sticking_forever() {
        let ctx = egui::Context::default();
        let mut cache = ThumbnailCache::new(4, 1024 * 1024);
        let key = ThumbnailKey {
            path: PathBuf::from("/never-decoded.png"),
            max_dimension: 64,
            size: 1,
            modified: None,
        };
        cache.pending.insert(
            key,
            Instant::now() - PENDING_TIMEOUT - Duration::from_secs(1),
        );
        assert!(cache.has_pending());
        cache.poll(&ctx);
        assert!(!cache.has_pending());
        assert_eq!(cache.entries.len(), 1);
    }

    #[test]
    fn image_filter_is_case_insensitive() {
        assert!(is_supported_image(Path::new("sample.WEBP")));
        assert!(is_supported_image(Path::new("sample.png")));
        assert!(!is_supported_image(Path::new("notes.txt")));
    }
}
