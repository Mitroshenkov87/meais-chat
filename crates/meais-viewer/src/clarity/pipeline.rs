use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::workers::{ClarityMediaKind, ClarityRequest};
use crate::{Result, ViewerError};

use super::encode::{
    concat_command, concat_list, decode_range_command, encode_chunk_command, encoder_pix_fmt,
    Container, VideoCodec,
};
use super::post::{self, RgbFrames};
use super::probe::{require_sdr, Probe};
use super::resume::{self, ChunkRecord};

pub const SPILL_BYTES: u64 = 256 * 1024 * 1024;
pub const HOST_BUDGET_BYTES: u64 = 512 * 1024 * 1024;
pub const THERMAL_FULL_SPEED_SECONDS: f64 = 2.5 * 60.0 * 60.0;
pub const THERMAL_PAUSE_C: f32 = 83.0;
pub const THERMAL_RESUME_C: f32 = 75.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub mode: String,
    pub upscale: bool,
    pub anime: bool,
    pub upscale_strength: f32,
    pub sharpen: f32,
    pub white_balance: bool,
    pub levels: bool,
    pub quality_factor: f32,
    pub sigma: f32,
    pub tile: u32,
    pub batch: u32,
    pub overlap: u32,
    pub container: Container,
    pub codec: VideoCodec,
    pub copy_audio: bool,
    pub max_frames: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: "clean".into(),
            upscale: false,
            anime: false,
            upscale_strength: 0.0,
            sharpen: 0.35,
            white_balance: true,
            levels: true,
            quality_factor: 40.0,
            sigma: 15.0,
            tile: 0,
            batch: 2,
            overlap: 16,
            container: Container::Mkv,
            codec: VideoCodec::Av1,
            copy_audio: true,
            max_frames: 1000,
        }
    }
}

impl Settings {
    pub fn digest_payload(&self) -> Value {
        json!({
            "mode": self.mode,
            "upscale": self.upscale,
            "anime": self.anime,
            "upscale_strength": self.upscale_strength,
            "sharpen": self.sharpen,
            "white_balance": self.white_balance,
            "levels": self.levels,
            "quality_factor": self.quality_factor,
            "sigma": self.sigma,
            "tile": self.tile,
            "batch": self.batch,
            "container": self.container.value(),
            "codec": self.codec.value(),
            "copy_audio": self.copy_audio,
            "overlap": self.overlap,
            "max_frames": self.max_frames,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if !matches!(self.mode.as_str(), "clean" | "strong") {
            return Err(ViewerError::invalid_input(
                "Clarity mode",
                "mode must be clean or strong",
            ));
        }
        if self.max_frames == 0 {
            return Err(ViewerError::invalid_input(
                "Clarity chunks",
                "max_frames must be positive",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct JobSpec {
    pub source: PathBuf,
    pub destination: PathBuf,
    pub settings: Settings,
    pub model_id: String,
    pub ffmpeg: String,
    pub ffprobe: String,
    pub work: Option<PathBuf>,
    pub scene_threshold: f64,
}

impl JobSpec {
    pub fn new(source: PathBuf, destination: PathBuf, settings: Settings) -> Self {
        Self {
            source,
            destination,
            settings,
            model_id: "viewcraft-clarity".into(),
            ffmpeg: "ffmpeg".into(),
            ffprobe: "ffprobe".into(),
            work: None,
            scene_threshold: 0.4,
        }
    }

    pub fn clarity_request(&self) -> ClarityRequest {
        let mut request = ClarityRequest::new(
            self.model_id.clone(),
            self.source.clone(),
            self.destination.clone(),
            ClarityMediaKind::Video,
        );
        request.deblock_strength = (100.0 - self.settings.quality_factor.clamp(0.0, 100.0)) / 100.0;
        request.denoise_strength = self.settings.sigma.clamp(0.0, 255.0) / 255.0;
        request.sharpen_strength = self.settings.sharpen.clamp(0.0, 0.5);
        request
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestoreBatchRequest {
    #[serde(flatten)]
    pub clarity: ClarityRequest,
    pub id: String,
    pub frames_path: PathBuf,
    pub restored_path: PathBuf,
    pub chunk_index: usize,
    pub frame_start: u64,
    pub tile: u32,
    pub overlap: u32,
    pub batch: u32,
    pub scale: u32,
    pub length: u32,
    pub window_overlap: u32,
    pub in_channels: u32,
}

impl RestoreBatchRequest {
    pub fn operation(&self) -> &'static str {
        "restore_batch"
    }

    pub fn owner(&self) -> &'static str {
        "clarity"
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestoreBatchResponse {
    pub id: String,
    pub frames: usize,
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub restored_path: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalWindow {
    pub index: usize,
    pub input_start: i64,
    pub length: u32,
    pub overlap: u32,
    pub pad_left: u32,
    pub pad_right: u32,
    pub keep_start: u32,
    pub keep_stop: u32,
    pub frame_count: u64,
}

pub fn temporal_windows(
    frame_count: u64,
    length: u32,
    overlap: u32,
) -> Result<Vec<TemporalWindow>> {
    if frame_count == 0 {
        return Err(ViewerError::invalid_input(
            "frame_count",
            "frame_count must be positive",
        ));
    }
    if length == 0 {
        return Err(ViewerError::invalid_input(
            "length",
            "length must be positive",
        ));
    }
    if overlap >= length {
        return Err(ViewerError::invalid_input(
            "overlap",
            "overlap must be >= 0 and < length",
        ));
    }
    let step = (length - overlap) as u64;
    let mut windows = Vec::new();
    let mut emit = 0_u64;
    while emit < frame_count {
        let stop = frame_count.min(emit + step);
        let input_start = emit as i64 - overlap as i64;
        let pad_left = (-input_start).max(0) as u32;
        let pad_right = (input_start + length as i64 - frame_count as i64).max(0) as u32;
        let keep_start = overlap;
        let keep_stop = keep_start + (stop - emit) as u32;
        if keep_stop > length - pad_right {
            return Err(ViewerError::invalid_input(
                "window",
                "window keep range ran into padding",
            ));
        }
        windows.push(TemporalWindow {
            index: windows.len(),
            input_start,
            length,
            overlap,
            pad_left,
            pad_right,
            keep_start,
            keep_stop,
            frame_count,
        });
        emit = stop;
    }
    Ok(windows)
}

pub fn gather_window_indices(window: &TemporalWindow) -> Vec<u64> {
    (0..window.length)
        .map(|slot| {
            (window.input_start + slot as i64).clamp(0, window.frame_count as i64 - 1) as u64
        })
        .collect()
}

pub fn downscale_half(frames: &RgbFrames) -> Result<RgbFrames> {
    if frames.width < 2 || frames.height < 2 {
        return Err(ViewerError::invalid_input(
            "downscale",
            "a 2x downscale needs width and height of at least two",
        ));
    }
    let width = frames.width / 2;
    let height = frames.height / 2;
    let source_stride = frames.width as usize * 3;
    let frame_size = frames.width as usize * frames.height as usize * 3;
    let mut pixels = Vec::with_capacity(frames.count * width as usize * height as usize * 3);
    for frame in 0..frames.count {
        let base = frame * frame_size;
        for y in 0..height {
            for x in 0..width {
                for channel in 0..3 {
                    let top =
                        base + (y * 2) as usize * source_stride + (x * 2) as usize * 3 + channel;
                    let bottom = top + source_stride;
                    let mean = (frames.pixels[top] as u16
                        + frames.pixels[top + 3] as u16
                        + frames.pixels[bottom] as u16
                        + frames.pixels[bottom + 3] as u16) as f32
                        / 4.0;
                    pixels.push(mean.round() as u8);
                }
            }
        }
    }
    RgbFrames::new(width, height, frames.count, pixels)
}

pub fn host_batch_count(height: u32, width: u32, model_scale: u32) -> usize {
    let pixels = (height as u64)
        .max(1)
        .saturating_mul(model_scale as u64)
        .saturating_mul((width as u64).max(1))
        .saturating_mul(model_scale as u64);
    let per_frame = pixels.saturating_mul(3 * 4 * 3).max(1);
    (HOST_BUDGET_BYTES / per_frame).max(1) as usize
}

pub fn sysmem_spill(shared_now: Option<u64>, shared_baseline: Option<u64>) -> bool {
    sysmem_spill_with_threshold(shared_now, shared_baseline, SPILL_BYTES)
}

pub fn sysmem_spill_with_threshold(
    shared_now: Option<u64>,
    shared_baseline: Option<u64>,
    threshold: u64,
) -> bool {
    match (shared_now, shared_baseline) {
        (Some(now), Some(baseline)) => now.saturating_sub(baseline) > threshold && now > baseline,
        _ => false,
    }
}

pub fn parse_shared_usage(text: &str) -> Option<u64> {
    let mut found = None;
    for line in text.lines() {
        let cleaned = line.trim().trim_matches('"');
        let digits: String = cleaned
            .chars()
            .rev()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if !digits.is_empty() {
            found = digits.parse().ok().or(found);
        }
    }
    found
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalAction {
    Run,
    Pause,
    Resume,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ThermalDecision {
    pub action: ThermalAction,
    pub reason: &'static str,
}

pub fn thermal_decide(
    elapsed_s: f64,
    median_c: Option<f32>,
    throttling_s: f64,
    paused: bool,
) -> ThermalDecision {
    if paused {
        if median_c.is_some_and(|temperature| temperature <= THERMAL_RESUME_C)
            && throttling_s <= 0.0
        {
            ThermalDecision {
                action: ThermalAction::Resume,
                reason: "cool",
            }
        } else {
            ThermalDecision {
                action: ThermalAction::Pause,
                reason: "hot",
            }
        }
    } else if elapsed_s >= THERMAL_FULL_SPEED_SECONDS
        && (median_c.is_some_and(|temperature| temperature >= THERMAL_PAUSE_C)
            || throttling_s > 0.0)
    {
        ThermalDecision {
            action: ThermalAction::Pause,
            reason: "thermal limit",
        }
    } else {
        ThermalDecision {
            action: ThermalAction::Run,
            reason: "ok",
        }
    }
}

pub fn ensure_spill_capacity(required_bytes: u64, available_bytes: u64) -> Result<()> {
    if required_bytes > available_bytes {
        return Err(ViewerError::Worker(format!(
            "insufficient disk space for frame spill: need {required_bytes} bytes, have {available_bytes}"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkPlan {
    pub index: usize,
    pub start: u64,
    pub stop: u64,
    pub done: bool,
    pub decode: Vec<String>,
    pub encode: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestorePlan {
    pub source: PathBuf,
    pub destination: PathBuf,
    pub mode: String,
    pub upscale: bool,
    pub container: Container,
    pub codec: VideoCodec,
    pub encoder: String,
    pub encoder_available: bool,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frames: u64,
    pub output_width: u32,
    pub output_height: u32,
    pub cuts: Vec<u64>,
    pub chunks: Vec<ChunkPlan>,
    pub concat_list: PathBuf,
    pub concat: Vec<String>,
    pub executed: bool,
    pub gpu_used: bool,
}

pub fn work_dir_for(spec: &JobSpec) -> PathBuf {
    spec.work.clone().unwrap_or_else(|| {
        spec.destination.with_file_name(format!(
            "{}.work",
            spec.destination
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        ))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn build_restore_plan(
    spec: &JobSpec,
    probe: &Probe,
    encoder: &str,
    cuts: &[u64],
    ranges: &[(u64, u64)],
    work: &Path,
    done: &BTreeMap<usize, ChunkRecord>,
    encoder_available: bool,
) -> Result<RestorePlan> {
    require_sdr(probe)?;
    spec.settings.validate()?;
    let multiplier = if spec.settings.upscale { 2 } else { 1 };
    let output_width = probe.width.saturating_mul(multiplier);
    let output_height = probe.height.saturating_mul(multiplier);
    let chunks_dir = work.join("chunks");
    let mut chunks = Vec::new();
    for (index, (start, stop)) in ranges.iter().copied().enumerate() {
        let final_path = resume::chunk_path(&chunks_dir, index);
        let partial = final_path.with_file_name(format!(
            "{}.partial",
            final_path.file_name().unwrap_or_default().to_string_lossy()
        ));
        chunks.push(ChunkPlan {
            index,
            start,
            stop,
            done: done.contains_key(&index),
            decode: decode_range_command(
                &spec.ffmpeg,
                &spec.source.to_string_lossy(),
                start,
                stop,
                probe.interlaced(),
            )?,
            encode: encode_chunk_command(
                &spec.ffmpeg,
                encoder,
                &partial.to_string_lossy(),
                output_width,
                output_height,
                probe.fps_value(),
                encoder_pix_fmt(&probe.pix_fmt),
            )?,
        });
    }
    let list_path = work.join("concat.txt");
    let partial_out = spec.destination.with_file_name(format!(
        "{}.partial",
        spec.destination
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
    ));
    Ok(RestorePlan {
        source: spec.source.clone(),
        destination: spec.destination.clone(),
        mode: spec.settings.mode.clone(),
        upscale: spec.settings.upscale,
        container: spec.settings.container,
        codec: spec.settings.codec,
        encoder: encoder.into(),
        encoder_available,
        width: probe.width,
        height: probe.height,
        fps: probe.fps_value(),
        frames: probe.frames,
        output_width,
        output_height,
        cuts: cuts.to_vec(),
        chunks,
        concat_list: list_path.clone(),
        concat: concat_command(
            &spec.ffmpeg,
            &list_path.to_string_lossy(),
            &spec.source.to_string_lossy(),
            spec.settings.container,
            &partial_out.to_string_lossy(),
            spec.settings.copy_audio,
        ),
        executed: false,
        gpu_used: false,
    })
}

#[derive(Debug, Clone, Default)]
pub struct Cancellation {
    flag: Arc<AtomicBool>,
}

impl Cancellation {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(ViewerError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkPhase {
    Pending,
    Decode,
    Restore,
    Post,
    Encode,
    Publish,
    Complete,
    Skipped,
}

pub trait ChunkExecutor {
    fn decode(&mut self, chunk: &ChunkPlan) -> Result<RgbFrames>;
    fn restore_batch(
        &mut self,
        request: &RestoreBatchRequest,
        frames: RgbFrames,
    ) -> Result<RgbFrames>;
    fn encode(&mut self, chunk: &ChunkPlan, frames: &RgbFrames) -> Result<()>;
    fn concat(&mut self, plan: &RestorePlan) -> Result<()>;
    fn thermal_sample(&mut self) -> (Option<f32>, f64) {
        (None, 0.0)
    }
    fn shared_usage(&mut self) -> Option<u64> {
        None
    }
    fn sleep(&mut self, seconds: f64) {
        std::thread::sleep(std::time::Duration::from_secs_f64(seconds));
    }
    fn available_disk(&mut self, _path: &Path) -> Option<u64> {
        None
    }
}

pub fn run_chunk_loop<E: ChunkExecutor>(
    spec: &JobSpec,
    plan: &mut RestorePlan,
    work: &Path,
    executor: &mut E,
    cancellation: &Cancellation,
) -> Result<Vec<ChunkRecord>> {
    let chunks_dir = work.join("chunks");
    fs::create_dir_all(&chunks_dir)?;
    let journal = work.join("journal.jsonl");
    let mut records = Vec::new();
    let mut paused = false;
    let started = std::time::Instant::now();
    let mut baseline = executor.shared_usage();
    let mut batch = spec.settings.batch.max(1);
    for chunk in &plan.chunks {
        cancellation.check()?;
        if chunk.done {
            continue;
        }
        paused = wait_for_thermal(
            executor,
            paused,
            started.elapsed().as_secs_f64(),
            cancellation,
        )?;
        let mut tile = if spec.settings.tile > 0 {
            spec.settings.tile
        } else {
            512
        };
        let usage = executor.shared_usage();
        if sysmem_spill(usage, baseline) {
            batch = (batch / 2).max(1);
            if tile > 32 {
                tile /= 2;
            }
            baseline = usage;
        } else if baseline.is_none() {
            baseline = usage;
        }
        let frame_count = chunk.stop - chunk.start;
        let required = frame_count
            .saturating_mul(plan.output_width as u64)
            .saturating_mul(plan.output_height as u64)
            .saturating_mul(3);
        if let Some(available) = executor.available_disk(work) {
            ensure_spill_capacity(required, available)?;
        }
        let decoded = executor.decode(chunk)?;
        if decoded.count as u64 != frame_count {
            return Err(ViewerError::Worker(format!(
                "decoded {} frames, expected {frame_count}",
                decoded.count
            )));
        }
        let request = RestoreBatchRequest {
            clarity: spec.clarity_request(),
            id: format!("chunk-{}", chunk.index),
            frames_path: work.join(format!("frames-{:05}.raw", chunk.index)),
            restored_path: work.join(format!("restored-{:05}.raw", chunk.index)),
            chunk_index: chunk.index,
            frame_start: chunk.start,
            tile,
            overlap: spec.settings.overlap,
            batch,
            scale: if spec.settings.upscale { 4 } else { 1 },
            length: 1,
            window_overlap: 0,
            in_channels: if spec.settings.mode == "clean" { 4 } else { 3 },
        };
        let restored = executor.restore_batch(&request, decoded)?;
        let restored = if spec.settings.upscale {
            downscale_half(&restored)?
        } else {
            restored
        };
        if restored.count as u64 != frame_count
            || restored.width != plan.output_width
            || restored.height != plan.output_height
        {
            return Err(ViewerError::Worker(
                "the worker returned unexpected restored frame dimensions".into(),
            ));
        }
        cancellation.check()?;
        let stats = post::uint8_colour_stats(&restored);
        let mut processed = Vec::with_capacity(restored.pixels.len());
        for frame in restored.frames() {
            cancellation.check()?;
            processed.extend(
                post::post_frame(
                    &frame,
                    &stats,
                    spec.settings.white_balance,
                    spec.settings.levels,
                    spec.settings.sharpen,
                )?
                .pixels,
            );
        }
        let processed = RgbFrames::new(restored.width, restored.height, restored.count, processed)?;
        executor.encode(chunk, &processed)?;
        cancellation.check()?;
        let final_path = resume::chunk_path(&chunks_dir, chunk.index);
        let partial = PathBuf::from(chunk.encode.last().ok_or_else(|| {
            ViewerError::Worker("the chunk encode command has no destination".into())
        })?);
        resume::publish_chunk(&partial, &final_path)?;
        let record = ChunkRecord {
            index: chunk.index,
            start: chunk.start,
            stop: chunk.stop,
            sha256: resume::file_sha256(&final_path)?,
        };
        resume::append_journal(&journal, &record)?;
        records.push(record);
    }
    cancellation.check()?;
    let paths: Vec<String> = (0..plan.chunks.len())
        .map(|index| {
            resume::chunk_path(&chunks_dir, index)
                .canonicalize()
                .unwrap_or_else(|_| resume::chunk_path(&chunks_dir, index))
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    if let Some(parent) = plan.concat_list.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&plan.concat_list, concat_list(&paths))?;
    executor.concat(plan)?;
    let partial = PathBuf::from(
        plan.concat
            .last()
            .ok_or_else(|| ViewerError::Worker("the concat command has no destination".into()))?,
    );
    if let Some(parent) = plan.destination.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(partial, &plan.destination)?;
    plan.executed = true;
    Ok(records)
}

fn wait_for_thermal<E: ChunkExecutor>(
    executor: &mut E,
    mut paused: bool,
    elapsed_s: f64,
    cancellation: &Cancellation,
) -> Result<bool> {
    for _ in 0..1000 {
        cancellation.check()?;
        let (median, throttle) = executor.thermal_sample();
        let decision = thermal_decide(elapsed_s, median, throttle, paused);
        match decision.action {
            ThermalAction::Run | ThermalAction::Resume => return Ok(false),
            ThermalAction::Pause => {
                paused = true;
                executor.sleep(1.0);
            }
        }
    }
    Err(ViewerError::Worker(
        "the GPU stayed above the thermal limit".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        gather_window_indices, host_batch_count, parse_shared_usage, sysmem_spill,
        temporal_windows, thermal_decide, ThermalAction, SPILL_BYTES,
    };

    #[test]
    fn temporal_windows_emit_each_frame_once_and_pad_edges() {
        for (count, length, overlap) in [(4, 1, 0), (5, 3, 1), (2, 4, 2), (4, 3, 2), (7, 4, 1)] {
            let windows = temporal_windows(count, length, overlap).expect("windows");
            let sources: Vec<i64> = windows
                .iter()
                .flat_map(|window| {
                    (window.keep_start..window.keep_stop)
                        .map(|slot| window.input_start + slot as i64)
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(sources, (0..count as i64).collect::<Vec<_>>());
        }
        let first = temporal_windows(3, 3, 1).expect("windows").remove(0);
        assert_eq!(gather_window_indices(&first), [0, 0, 1]);
        assert!(temporal_windows(0, 1, 0).is_err());
        assert!(temporal_windows(4, 3, 3).is_err());
    }

    #[test]
    fn memory_budget_spill_and_counter_parsing_match() {
        assert_eq!(host_batch_count(720, 1280, 4), 1);
        assert!(!sysmem_spill(None, Some(0)));
        assert!(!sysmem_spill(Some(SPILL_BYTES), Some(0)));
        assert!(sysmem_spill(Some(SPILL_BYTES + 1), Some(0)));
        assert_eq!(
            parse_shared_usage("\"stamp\",\"10\"\n\"date\",\"4096\"\n"),
            Some(4096)
        );
    }

    #[test]
    fn thermal_rule_has_hysteresis() {
        assert_eq!(
            thermal_decide(0.0, Some(90.0), 0.0, false).action,
            ThermalAction::Run
        );
        assert_eq!(
            thermal_decide(9000.0, Some(83.0), 0.0, false).action,
            ThermalAction::Pause
        );
        assert_eq!(
            thermal_decide(9000.0, Some(80.0), 0.0, true).action,
            ThermalAction::Pause
        );
        assert_eq!(
            thermal_decide(9000.0, Some(75.0), 0.0, true).action,
            ThermalAction::Resume
        );
    }

    #[test]
    fn chunk_loop_decodes_restores_posts_publishes_and_concatenates() {
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        use crate::clarity::post::RgbFrames;
        use crate::clarity::probe::{Probe, Rational};

        use super::{
            build_restore_plan, run_chunk_loop, Cancellation, ChunkExecutor, ChunkPlan, JobSpec,
            RestoreBatchRequest, RestorePlan, Settings,
        };

        struct Fake {
            encoded: usize,
        }

        impl ChunkExecutor for Fake {
            fn decode(&mut self, _chunk: &ChunkPlan) -> crate::Result<RgbFrames> {
                RgbFrames::new(2, 2, 1, vec![40; 12])
            }

            fn restore_batch(
                &mut self,
                request: &RestoreBatchRequest,
                frames: RgbFrames,
            ) -> crate::Result<RgbFrames> {
                assert_eq!(request.operation(), "restore_batch");
                assert_eq!(request.owner(), "clarity");
                Ok(frames)
            }

            fn encode(&mut self, chunk: &ChunkPlan, frames: &RgbFrames) -> crate::Result<()> {
                assert_eq!(frames.pixels, vec![40; 12]);
                let destination = chunk.encode.last().expect("destination");
                std::fs::create_dir_all(PathBuf::from(destination).parent().expect("parent"))?;
                std::fs::write(destination, b"chunk")?;
                self.encoded += 1;
                Ok(())
            }

            fn concat(&mut self, plan: &RestorePlan) -> crate::Result<()> {
                std::fs::write(plan.concat.last().expect("destination"), b"joined")?;
                Ok(())
            }

            fn sleep(&mut self, _seconds: f64) {}

            fn available_disk(&mut self, _path: &std::path::Path) -> Option<u64> {
                Some(1024)
            }
        }

        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("in.mkv");
        std::fs::write(&source, b"video").expect("source");
        let destination = directory.path().join("out.mkv");
        let settings = Settings {
            mode: "strong".into(),
            sharpen: 0.0,
            white_balance: false,
            levels: false,
            tile: 2,
            overlap: 0,
            ..Settings::default()
        };
        let spec = JobSpec::new(source, destination.clone(), settings);
        let probe = Probe {
            codec: "av1".into(),
            width: 2,
            height: 2,
            pix_fmt: "yuv420p".into(),
            fps: Rational::new(24, 1),
            frames: 2,
            color_transfer: "bt709".into(),
            color_space: String::new(),
            color_primaries: String::new(),
            color_range: String::new(),
            field_order: "progressive".into(),
            audio_codecs: Vec::new(),
            has_subtitles: false,
            hdr: false,
            dolby_vision: false,
            side_data: Vec::new(),
        };
        let work = directory.path().join("work");
        let mut plan = build_restore_plan(
            &spec,
            &probe,
            "av1_nvenc",
            &[],
            &[(0, 1), (1, 2)],
            &work,
            &BTreeMap::new(),
            true,
        )
        .expect("plan");
        let mut fake = Fake { encoded: 0 };
        let records = run_chunk_loop(&spec, &mut plan, &work, &mut fake, &Cancellation::default())
            .expect("pipeline");
        assert_eq!(records.len(), 2);
        assert_eq!(fake.encoded, 2);
        assert_eq!(std::fs::read(destination).expect("output"), b"joined");
        assert!(plan.executed);
        assert!(work.join("journal.jsonl").is_file());
    }
}
