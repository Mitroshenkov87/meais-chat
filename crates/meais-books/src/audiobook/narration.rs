use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use meais_chat_engine::client::CancellationToken;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::audiobook::audio::{
    inspect_audio, inspect_flac_bytes, is_flac_bytes, read_audio, trim_silence_detailed,
    write_audio, AudioBuffer, TrimConfig,
};
use crate::audiobook::chunking::{chunk_paragraphs_with_limits, ChunkLimits, PauseSettings};
use crate::audiobook::model::{detect_text_language, Chapter};
use crate::audiobook::tts_worker::{Qwen3TtsAdapter, TtsSynthesisRequest};
use crate::{BooksError, Result};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NarrationSettings {
    pub voice_id: Uuid,
    pub model_id: String,
    pub language: String,
    pub speed: f32,
    pub sample_rate: u32,
    pub limits: ChunkLimits,
    pub pauses: PauseSettings,
    #[serde(default)]
    pub reference_audio: Vec<PathBuf>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub voice_model_id: Option<String>,
}

impl NarrationSettings {
    pub fn new(voice_id: Uuid, model_id: impl Into<String>) -> Self {
        Self {
            voice_id,
            model_id: model_id.into(),
            language: String::new(),
            speed: 1.0,
            sample_rate: 24_000,
            limits: ChunkLimits::default(),
            pauses: PauseSettings::default(),
            reference_audio: Vec::new(),
            reference_text: None,
            voice_model_id: None,
        }
    }

    pub fn for_text(voice_id: Uuid, model_id: impl Into<String>, text: &str) -> Self {
        let mut settings = Self::new(voice_id, model_id);
        settings.language = detect_text_language(text).into();
        settings
    }

    fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if self.model_id.trim().is_empty()
            || !self.speed.is_finite()
            || !(0.25..=4.0).contains(&self.speed)
            || self.sample_rate == 0
        {
            return Err(BooksError::invalid_input(
                "narration settings",
                "model must be populated, speed between 0.25 and 4, and sample rate positive",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CacheManifest {
    pub version: u32,
    pub key: String,
    pub text_sha256: String,
    pub voice_id: Uuid,
    pub model_id: String,
    pub speed: f32,
    pub sample_rate: u32,
    pub wav_sha256: String,
    pub duration_ms: u64,
    pub channels: u16,
}

#[derive(Clone, Debug)]
pub struct NarrationCache {
    root: PathBuf,
}

impl NarrationCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn key(text: &str, settings: &NarrationSettings) -> String {
        let mut hasher = Sha256::new();
        for part in [
            text.to_owned(),
            settings.voice_id.to_string(),
            settings.model_id.clone(),
            format!("{:.5}", settings.speed),
            settings.sample_rate.to_string(),
        ] {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part.as_bytes());
        }
        hex::encode(hasher.finalize())
    }

    pub fn path(&self, key: &str) -> PathBuf {
        self.root.join("chunks").join(format!("{key}.flac"))
    }

    pub fn manifest_path(&self, key: &str) -> PathBuf {
        self.root.join("manifests").join(format!("{key}.json"))
    }

    fn entry_path(&self, key: &str) -> PathBuf {
        let path = self.path(key);
        let legacy = path.with_extension("wav");
        if !legacy.is_file()
            || (path.is_file() && fs::read(&path).is_ok_and(|bytes| is_flac_bytes(&bytes)))
            || !fs::read(&legacy).is_ok_and(|bytes| {
                bytes.get(..4) == Some(b"RIFF") && bytes.get(8..12) == Some(b"WAVE")
            })
        {
            path
        } else {
            legacy
        }
    }

    pub fn get(&self, text: &str, settings: &NarrationSettings) -> Option<PathBuf> {
        let key = Self::key(text, settings);
        self.valid_entry(&key).map(|_| self.entry_path(&key))
    }

    pub fn valid_entry(&self, key: &str) -> Option<CacheManifest> {
        let manifest: CacheManifest =
            serde_json::from_slice(&fs::read(self.manifest_path(key)).ok()?).ok()?;
        if manifest.version != 1 || manifest.key != key {
            return None;
        }
        let path = self.entry_path(key);
        let bytes = fs::read(&path).ok()?;
        if hex::encode(Sha256::digest(&bytes)) != manifest.wav_sha256 {
            return None;
        }
        // Hash and inspect one byte buffer: FLAC STREAMINFO is sufficient for
        // cache validation and does not require decoding the entire sample.
        let (frames, sample_rate, channels) = if is_flac_bytes(&bytes) {
            let metadata = inspect_flac_bytes(&bytes).ok()?;
            (metadata.frames, metadata.sample_rate, metadata.channels)
        } else {
            let audio = read_audio(&path).ok()?;
            (
                audio.frame_count() as u64,
                audio.sample_rate,
                audio.channels,
            )
        };
        if frames == 0 || sample_rate != manifest.sample_rate || channels != manifest.channels {
            return None;
        }
        Some(manifest)
    }

    pub fn store(&self, text: &str, settings: &NarrationSettings, wav: &Path) -> Result<PathBuf> {
        let key = Self::key(text, settings);
        let destination = self.path(&key);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
        }
        if wav.extension().is_some_and(|extension| extension == "wav") && wav != destination {
            let audio = read_audio(wav)?;
            write_audio(&destination, &audio)?;
        } else if wav != destination {
            fs::copy(wav, &destination).map_err(|error| {
                BooksError::io(format!("caching {}", destination.display()), error)
            })?;
        }
        let bytes = fs::read(&destination)
            .map_err(|error| BooksError::io(format!("reading {}", destination.display()), error))?;
        let metadata = if is_flac_bytes(&bytes) {
            inspect_flac_bytes(&bytes)?
        } else {
            inspect_audio(&destination)?
        };
        let manifest = CacheManifest {
            version: 1,
            key: key.clone(),
            text_sha256: hex::encode(Sha256::digest(text.as_bytes())),
            voice_id: settings.voice_id,
            model_id: settings.model_id.clone(),
            speed: settings.speed,
            sample_rate: settings.sample_rate,
            wav_sha256: hex::encode(Sha256::digest(&bytes)),
            duration_ms: metadata.duration_ms,
            channels: metadata.channels,
        };
        let manifest_path = self.manifest_path(&key);
        if let Some(parent) = manifest_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
        }
        fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?).map_err(|error| {
            BooksError::io(format!("writing {}", manifest_path.display()), error)
        })?;
        Ok(destination)
    }
}

pub trait ChunkSynthesizer {
    fn synthesize(
        &self,
        request: TtsSynthesisRequest,
        cancellation: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>>;
}

impl ChunkSynthesizer for Qwen3TtsAdapter {
    fn synthesize(
        &self,
        request: TtsSynthesisRequest,
        cancellation: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
        Box::pin(async move {
            let output = request.output_path.clone();
            self.synthesize(&request, cancellation).await?;
            if !output.is_file() {
                return Err(BooksError::Worker(format!(
                    "the worker did not create {}",
                    output.display()
                )));
            }
            Ok(())
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NarrationRunResult {
    pub output_path: PathBuf,
    pub chunk_count: usize,
    pub cached_chunks: usize,
    pub synthesized_chunks: usize,
    pub duration_ms: u64,
}

pub async fn narrate_chapter(
    chapter: &Chapter,
    cache: &NarrationCache,
    settings: &NarrationSettings,
    output: impl AsRef<Path>,
    adapter: &Qwen3TtsAdapter,
    cancellation: CancellationToken,
) -> Result<NarrationRunResult> {
    narrate_chapter_with(chapter, cache, settings, output, adapter, cancellation).await
}

pub async fn narrate_chapter_with<S: ChunkSynthesizer + ?Sized>(
    chapter: &Chapter,
    cache: &NarrationCache,
    settings: &NarrationSettings,
    output: impl AsRef<Path>,
    synthesizer: &S,
    cancellation: CancellationToken,
) -> Result<NarrationRunResult> {
    let text = chapter
        .paragraphs
        .iter()
        .map(|paragraph| paragraph.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut settings = settings.clone();
    if settings.language.trim().is_empty() {
        settings.language = detect_text_language(&text).into();
    }
    settings.validate()?;
    let chunks = chunk_paragraphs_with_limits(&text, settings.limits);
    if chunks.is_empty() {
        return Err(BooksError::invalid_input(
            "chapter narration",
            "chapter has no text",
        ));
    }
    let mut paths = Vec::with_capacity(chunks.len());
    let mut cached = 0;
    for chunk in &chunks {
        if cancellation.is_cancelled() {
            return Err(BooksError::Cancelled);
        }
        let key = NarrationCache::key(&chunk.text, &settings);
        if let Some(path) = cache.get(&chunk.text, &settings) {
            cached += 1;
            paths.push(path);
            continue;
        }
        let path = cache.path(&key);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
        }
        let mut parameters = std::collections::BTreeMap::new();
        parameters.insert("model_id".to_owned(), serde_json::json!(settings.model_id));
        if let Some(ref_text) = settings
            .reference_text
            .as_ref()
            .filter(|v| !v.trim().is_empty())
        {
            parameters.insert("reference_text".to_owned(), serde_json::json!(ref_text));
        }
        if let Some(voice_model_id) = settings
            .voice_model_id
            .as_ref()
            .filter(|v| !v.trim().is_empty())
        {
            parameters.insert(
                "voice_model_id".to_owned(),
                serde_json::json!(voice_model_id),
            );
        }
        let request = TtsSynthesisRequest {
            id: Uuid::new_v4(),
            chapter_id: chapter.id,
            paragraph_id: chapter
                .paragraphs
                .first()
                .map_or(Uuid::nil(), |paragraph| paragraph.id),
            text: chunk.text.clone(),
            voice_id: settings.voice_id,
            reference_audio: settings.reference_audio.clone(),
            language: settings.language.clone(),
            speed: settings.speed,
            sample_rate: settings.sample_rate,
            output_path: path.clone(),
            parameters,
        };
        request.validate()?;
        synthesizer
            .synthesize(request, cancellation.clone())
            .await?;
        cache.store(&chunk.text, &settings, &path)?;
        paths.push(path);
    }
    let pauses = chunks
        .iter()
        .map(|chunk| u64::from(chunk.pause_ms(settings.pauses)))
        .collect::<Vec<_>>();
    let joined = join_narration_chunks(&paths, &pauses, output.as_ref())?;
    Ok(NarrationRunResult {
        output_path: output.as_ref().to_path_buf(),
        chunk_count: chunks.len(),
        cached_chunks: cached,
        synthesized_chunks: chunks.len() - cached,
        duration_ms: joined.duration_ms(),
    })
}

fn join_narration_chunks(paths: &[PathBuf], pauses: &[u64], output: &Path) -> Result<AudioBuffer> {
    let decoded = paths.iter().map(read_audio).collect::<Result<Vec<_>>>()?;
    let first = &decoded[0];
    let sample_rate = first.sample_rate;
    let channels = first.channels;
    let mut output_audio = AudioBuffer::silence(0, sample_rate, channels);
    let mut trailing_frames = 0;
    for (index, audio) in decoded.iter().enumerate() {
        let cached = trim_silence_detailed(audio, TrimConfig::default())?;
        let trimmed = cached;
        if index > 0 {
            let wanted = (u128::from(sample_rate) * u128::from(pauses[index - 1]) / 1_000) as usize;
            let missing = wanted.saturating_sub(trailing_frames + trimmed.leading_frames);
            output_audio.samples.resize(
                output_audio.samples.len() + missing * usize::from(channels),
                0.0,
            );
        }
        trailing_frames = trimmed.trailing_frames;
        output_audio.samples.extend(trimmed.audio.samples);
    }
    write_audio(output, &output_audio)?;
    Ok(output_audio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audiobook::model::Paragraph;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeSynthesizer {
        calls: AtomicUsize,
    }

    impl ChunkSynthesizer for FakeSynthesizer {
        fn synthesize(
            &self,
            request: TtsSynthesisRequest,
            _cancellation: CancellationToken,
        ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                let frames = request.sample_rate as usize / 10;
                let audio = AudioBuffer::new(
                    (0..frames)
                        .map(|index| (index as f32 * 0.1).sin() * 0.2)
                        .collect(),
                    request.sample_rate,
                    1,
                )?;
                write_audio(request.output_path, &audio)
            })
        }
    }

    #[tokio::test]
    async fn cache_resumes_without_repeating_synthesis() {
        let directory = std::env::temp_dir().join(format!("meais-narration-{}", Uuid::new_v4()));
        let cache = NarrationCache::new(directory.join("cache"));
        let settings = NarrationSettings::new(Uuid::new_v4(), "test-model");
        let chapter = Chapter::new(
            "One",
            vec![Paragraph::new("First sentence. Second sentence.")],
        );
        let fake = FakeSynthesizer {
            calls: AtomicUsize::new(0),
        };
        let output = directory.join("chapter.flac");
        let first = narrate_chapter_with(
            &chapter,
            &cache,
            &settings,
            &output,
            &fake,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(first.synthesized_chunks, 1);
        let calls = fake.calls.load(Ordering::SeqCst);
        let second = narrate_chapter_with(
            &chapter,
            &cache,
            &settings,
            &output,
            &fake,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(second.cached_chunks, first.chunk_count);
        assert_eq!(second.synthesized_chunks, 0);
        assert_eq!(fake.calls.load(Ordering::SeqCst), calls);
        assert!(read_audio(&output).unwrap().frame_count() > 0);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn cache_resumes_valid_legacy_wav_chunks() {
        let directory =
            std::env::temp_dir().join(format!("meais-narration-legacy-{}", Uuid::new_v4()));
        let cache = NarrationCache::new(directory.join("cache"));
        let settings = NarrationSettings::new(Uuid::new_v4(), "test-model");
        let key = NarrationCache::key("A paragraph.", &settings);
        let chunk = directory.join("chunk.wav");
        crate::audiobook::audio::write_wav(&chunk, &AudioBuffer::silence(100, 24_000, 1)).unwrap();
        cache.store("A paragraph.", &settings, &chunk).unwrap();
        let stored = cache.path(&key);
        let legacy = stored.with_extension("wav");
        let bytes = fs::read(&stored).unwrap();
        fs::remove_file(&stored).unwrap();
        fs::write(&legacy, &bytes).unwrap();
        let manifest_path = cache.manifest_path(&key);
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        manifest["wav_sha256"] = serde_json::Value::String(hex::encode(Sha256::digest(&bytes)));
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        assert!(
            cache.valid_entry(&key).is_none(),
            "a WAV header cannot masquerade as FLAC"
        );
        fs::remove_file(&legacy).unwrap();
        crate::audiobook::audio::write_wav(&legacy, &AudioBuffer::silence(100, 24_000, 1)).unwrap();
        assert!(
            cache.valid_entry(&key).is_none(),
            "a stale checksum must still be checked"
        );
        manifest["wav_sha256"] =
            serde_json::Value::String(hex::encode(Sha256::digest(fs::read(&legacy).unwrap())));
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        assert_eq!(cache.get("A paragraph.", &settings).unwrap(), legacy);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn narration_language_is_detected_and_explicit_values_win() {
        let voice = Uuid::new_v4();
        assert_eq!(
            NarrationSettings::for_text(voice, "model", "An English chapter").language,
            "en"
        );
        assert_eq!(
            NarrationSettings::for_text(voice, "model", "Русская глава").language,
            "ru"
        );
        let mut explicit = NarrationSettings::for_text(voice, "model", "English text");
        explicit.language = "ru".into();
        assert_eq!(explicit.language, "ru");
    }

    #[test]
    fn key_changes_with_every_synthesis_setting() {
        let settings = NarrationSettings::new(Uuid::new_v4(), "model");
        let key = NarrationCache::key("text", &settings);
        assert_eq!(key.len(), 64);
        let mut changed = settings.clone();
        changed.speed = 1.1;
        assert_ne!(key, NarrationCache::key("text", &changed));
    }
}
