use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::plotweaver::brief::{attach_context, brief_from_payload, BookBrief};
use crate::plotweaver::domain::{parse_gender, BookMode, BookRequest, Language, ModelTier};
use crate::plotweaver::export::{
    publish_exports, write_bundle, ExportBundle, RenderedChapter, RenderedParagraph,
};
use crate::plotweaver::length::{
    call_fits, proofread_calls, scaled_scene_count, scene_max_tokens, scene_plan_limit, tail_chars,
    take_chars, CHAPTER_SUMMARY_CHARS, EXTRACT_MAX_TOKENS, PLAN_MAX_TOKENS, STORY_SO_FAR_CHARS,
};
use crate::plotweaver::llm_json::{
    chapter_problems, complete_json, is_refusal, is_sanitised, messages, parse_json_object,
    CheckedGenerator, GenerationRequest, JsonObject, TextGenerator,
};
use crate::plotweaver::outline::{emitted_chapter_id, generate_outline, normalise_chapter_ids};
use crate::plotweaver::prompts::{
    beats_prompt, bible_prompt, brief_draft_prompt, draft_prompt, extract_prompt, fill_prompt,
    proofread_prompt, rewrite_prompt, style_prompt, system_message,
};
use crate::plotweaver::references::{compare_texts, measure_style, read_reference};
use crate::plotweaver::sound::add_sound;
use crate::plotweaver::store::{default_continuity, Project};
use crate::plotweaver::textutil::{prepare_prose, read_text};
use crate::plotweaver::vxbook::{build_character_speakers, even_utc_now, name_key, VxSpeaker};
use crate::{BooksError, Result};

#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub yes: bool,
    pub approve: bool,
    pub export_to: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunResult {
    pub status: String,
    pub gate: Option<String>,
    pub export_dir: Option<PathBuf>,
    pub swaps: usize,
    pub refusals: usize,
    pub placeholders: usize,
    pub rewrites: usize,
    pub output_codes: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProseParagraph {
    pub text: String,
    pub speaker: String,
    pub gender: String,
}

pub async fn draft_book_brief<G: TextGenerator + ?Sized>(
    idea: &str,
    language: Language,
    generator: &G,
) -> Result<BookBrief> {
    let payload = complete_json(
        generator,
        GenerationRequest::new(
            messages(
                system_message(),
                brief_draft_prompt(idea, language.as_str()),
            ),
            0.3,
            PLAN_MAX_TOKENS,
        )
        .json(),
    )
    .await?;
    brief_from_payload(&payload, idea, language)
        .map_err(|error| BooksError::invalid_input("book brief", error.to_string()))
}

pub async fn run_book<G: TextGenerator + ?Sized>(
    project: &Project,
    generator: &G,
    options: RunOptions,
) -> Result<RunResult> {
    let progress = |_message: &str| {};
    run_book_with_progress(project, generator, options, &progress).await
}

pub async fn run_book_with_progress<G: TextGenerator + ?Sized>(
    project: &Project,
    generator: &G,
    options: RunOptions,
    progress: &dyn Fn(&str),
) -> Result<RunResult> {
    if options.approve && !options.yes {
        if let Some(gate) = project.status()?.gate.filter(|gate| !gate.is_empty()) {
            project.approve_gate(&gate)?;
        }
    }
    BookRunner {
        project,
        generator: CheckedGenerator::new(generator),
        yes: options.yes,
        export_to: options.export_to,
        progress,
        checkpoint: project.checkpoint()?,
        resident: None,
        swaps: 0,
        refusals: 0,
        placeholders: 0,
        rewrites: 0,
    }
    .run()
    .await
}

struct BookRunner<'a, G: TextGenerator + ?Sized> {
    project: &'a Project,
    generator: CheckedGenerator<&'a G>,
    yes: bool,
    export_to: Option<PathBuf>,
    progress: &'a dyn Fn(&str),
    checkpoint: crate::plotweaver::store::Checkpoint,
    resident: Option<String>,
    swaps: usize,
    refusals: usize,
    placeholders: usize,
    rewrites: usize,
}

impl<'a, G: TextGenerator + ?Sized> BookRunner<'a, G> {
    async fn run(mut self) -> Result<RunResult> {
        let mut request = self.project.request()?;
        attach_context(&mut request);
        self.use_model(&main_model_id(&request));
        self.intake(&request).await?;
        if !self.checkpoint.done("bible") {
            self.log("story bible");
            let bible = self
                .json(bible_prompt(&request), 0.4, PLAN_MAX_TOKENS)
                .await?;
            let bible = Value::Object(bible);
            self.project.write_artefact("bible.json", &bible)?;
            if let Some(characters) = bible.get("characters").and_then(Value::as_array) {
                self.project.canon()?.seed_characters(characters, "bible")?;
            }
            self.checkpoint.mark("bible")?;
        }
        if self.wait("bible")? {
            return self.waiting("bible");
        }
        if !self.checkpoint.done("outline") {
            self.log("outline");
            let bible = self.project.read_artefact("bible.json")?;
            let outline = generate_outline(&self.generator, &request, &bible).await?;
            if outline.chapters.is_empty() {
                return Err(BooksError::InvalidState(
                    "the outline has no chapters".into(),
                ));
            }
            self.project
                .write_artefact("outline.json", &outline.to_value())?;
            self.checkpoint.mark("outline")?;
        }
        if self.wait("outline")? {
            return self.waiting("outline");
        }
        let mut outline = self.object(self.project.read_artefact("outline.json")?)?;
        let mut chapters = outline
            .get("chapters")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if chapters.is_empty() {
            return Err(BooksError::InvalidState(
                "the outline has no chapters".into(),
            ));
        }
        if normalise_chapter_ids(&mut chapters) {
            outline.insert("chapters".into(), Value::Array(chapters.clone()));
            self.project
                .write_artefact("outline.json", &Value::Object(outline))?;
        }
        for index in 0..chapters.len() {
            let count = chapters.len();
            let chapter = chapters[index].as_object_mut().ok_or_else(|| {
                BooksError::InvalidState("outline chapter is not an object".into())
            })?;
            let id = emitted_chapter_id(
                chapter.get("id").and_then(Value::as_str).unwrap_or(""),
                index + 1,
                count,
            );
            chapter.insert("id".into(), json!(id));
            if let Some(gate) = self.chapter(&request, chapter, index + 1).await? {
                return self.waiting(&gate);
            }
            if request.mode != BookMode::Autopilot {
                let gate = format!("chapter:{id}");
                if self.wait(&gate)? {
                    return self.waiting(&gate);
                }
            }
        }
        if request.dark_themes {
            self.use_model(&low_model_id(&request));
            self.pass2(&request, &chapters).await?;
        } else {
            self.use_model(&main_model_id(&request));
            self.proof_all(&request, &chapters).await?;
        }
        let overlap = self.overlap(&request).await?;
        let export_dir = self.export(&request, &chapters, &overlap).await?;
        self.project.set_status("completed", None)?;
        self.write_report(Some(&export_dir))?;
        Ok(self.result("completed", None, Some(export_dir)))
    }

    async fn json(
        &self,
        prompt: String,
        temperature: f32,
        max_tokens: usize,
    ) -> Result<JsonObject> {
        complete_json(
            &self.generator,
            GenerationRequest::new(messages(system_message(), prompt), temperature, max_tokens)
                .json(),
        )
        .await
    }

    async fn intake(&mut self, request: &BookRequest) -> Result<()> {
        if !self.checkpoint.done("intake") {
            self.log("intake");
            let mut copied = Vec::new();
            let mut measured = Vec::new();
            for raw in &request.reference_paths {
                let path = Path::new(raw);
                let text = read_reference(path)?;
                let slug = path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("reference")
                    .chars()
                    .map(|character| {
                        if character.is_alphanumeric() || matches!(character, '-' | '_') {
                            character
                        } else {
                            '_'
                        }
                    })
                    .collect::<String>();
                let target = self
                    .project
                    .root
                    .join("references")
                    .join(format!("{slug}.txt"));
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| BooksError::io("creating reference folder", error))?;
                }
                fs::write(&target, text)
                    .map_err(|error| BooksError::io("copying reference", error))?;
                measured.push(format!("{slug}: {}", measure_style(&read_text(&target)?)));
                copied.push(slug);
            }
            self.project.write_artefact(
                "intake.json",
                &json!({"references": copied, "measured": measured, "shape": request.shape()}),
            )?;
            self.checkpoint.mark("intake")?;
            if !copied.is_empty() && !self.checkpoint.done("style") {
                let excerpt = self
                    .project
                    .root
                    .join("references")
                    .join(format!("{}.txt", copied[0]));
                let card = self
                    .json(
                        style_prompt(
                            request,
                            &measured.join("\n"),
                            &take_chars(&read_text(excerpt)?, 1200),
                        ),
                        0.3,
                        512,
                    )
                    .await?;
                self.project.write_artefact("style.json", &card)?;
                self.checkpoint.mark("style")?;
            }
        }
        Ok(())
    }

    async fn chapter(
        &mut self,
        request: &BookRequest,
        chapter: &mut Map<String, Value>,
        index: usize,
    ) -> Result<Option<String>> {
        let chapter_id = text(chapter.get("id"));
        let bible = self.project.read_artefact("bible.json")?;
        let beats_path = format!("beats/{chapter_id}.json");
        if !self.checkpoint.done(&format!("beats:{chapter_id}")) {
            self.log(&format!("beats {chapter_id}"));
            let continuity = self.continuity_story()?;
            let mut beats = self
                .json(
                    beats_prompt(
                        request,
                        &bible,
                        &Value::Object(chapter.clone()),
                        index,
                        &continuity,
                    ),
                    0.4,
                    PLAN_MAX_TOKENS,
                )
                .await?;
            let mut scenes = beats
                .get("scenes")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            bind_scene_ids(&chapter_id, &mut scenes);
            beats.insert("scenes".into(), Value::Array(scenes));
            self.project.write_artefact(&beats_path, &beats)?;
            self.checkpoint.mark(&format!("beats:{chapter_id}"))?;
        }
        let mut beats = self.object(self.project.read_artefact(&beats_path)?)?;
        let mut scenes = beats
            .get("scenes")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let bound = bind_scene_ids(&chapter_id, &mut scenes);
        let (expanded_scenes, expanded) = expand_scenes(
            &chapter_id,
            scenes,
            chapter_words(chapter, request),
            request,
        );
        scenes = expanded_scenes;
        if bound || expanded {
            beats.insert("scenes".into(), Value::Array(scenes.clone()));
            self.project.write_artefact(&beats_path, &beats)?;
        }
        for scene_index in 0..scenes.len() {
            let previous = if scene_index == 0 {
                String::new()
            } else {
                text(scenes[scene_index - 1].get("id"))
            };
            let next = if scene_index + 1 < scenes.len() {
                text(scenes[scene_index + 1].get("id"))
            } else {
                String::new()
            };
            let scene = scenes[scene_index]
                .as_object_mut()
                .ok_or_else(|| BooksError::InvalidState("scene beat is not an object".into()))?;
            let scene_id = if text(scene.get("id")).is_empty() {
                format!("{chapter_id}-sc{:02}", scene_index + 1)
            } else {
                text(scene.get("id"))
            };
            scene.insert("id".into(), json!(scene_id));
            self.draft_scene(request, &bible, chapter, scene, &previous, &next)
                .await?;
            if request.mode == BookMode::Manual {
                let gate = format!("scene:{scene_id}");
                if self.wait(&gate)? {
                    return Ok(Some(gate));
                }
            }
        }
        self.check_chapter(request, &chapter_id, &scenes).await?;
        Ok(None)
    }

    async fn draft_scene(
        &mut self,
        request: &BookRequest,
        bible: &Value,
        chapter: &Map<String, Value>,
        scene: &mut Map<String, Value>,
        previous_id: &str,
        next_id: &str,
    ) -> Result<()> {
        let scene_id = text(scene.get("id"));
        let step = format!("draft:{scene_id}");
        if self.checkpoint.done(&step) {
            return Ok(());
        }
        if request.dark_themes && scene.get("dark").and_then(Value::as_bool).unwrap_or(false) {
            self.write_placeholder(
                scene,
                &text(chapter.get("id")),
                previous_id,
                next_id,
                "preflagged",
            )?;
            self.checkpoint.mark(&step)?;
            return Ok(());
        }
        self.log(&format!("draft {scene_id}"));
        let style = self.style_card()?;
        let tail = self.tail(previous_id)?;
        let continuity = self.continuity_payload()?;
        let prompt = draft_prompt(
            request,
            bible,
            &Value::Object(chapter.clone()),
            &Value::Object(scene.clone()),
            &tail,
            &style,
            Some(&continuity),
        );
        let completion = self
            .generator
            .complete(
                GenerationRequest::new(
                    messages(system_message(), prompt.clone()),
                    0.9,
                    max_tokens(request),
                )
                .json(),
            )
            .await?;
        self.project.write_raw(&step, &completion.text)?;
        let parsed = parse_json_object(&completion.text);
        let refused = is_refusal(&completion.text) && parsed.is_none();
        let sanitised = scene.get("dark").and_then(Value::as_bool).unwrap_or(false)
            && is_sanitised(&completion.text);
        if request.dark_themes && (refused || sanitised) {
            self.refusals += 1;
            self.write_placeholder(
                scene,
                &text(chapter.get("id")),
                previous_id,
                next_id,
                "refusal",
            )?;
            self.checkpoint.mark(&step)?;
            return Ok(());
        }
        let paragraphs = if refused {
            self.refusals += 1;
            vec![ProseParagraph {
                text: completion.text.trim().into(),
                speaker: "NARRATOR".into(),
                gender: "unspecified".into(),
            }]
        } else {
            let payload = match parsed {
                Some(parsed) => parsed,
                None => self.json(prompt, 0.2, max_tokens(request)).await?,
            };
            paragraphs(&Value::Object(payload))?
        };
        self.save_prose(scene, &text(chapter.get("id")), &paragraphs)?;
        self.checkpoint.mark(&step)?;
        Ok(())
    }

    async fn check_chapter(
        &mut self,
        request: &BookRequest,
        chapter_id: &str,
        scenes: &[Value],
    ) -> Result<()> {
        let step = format!("check:{chapter_id}");
        if self.checkpoint.done(&step) {
            return Ok(());
        }
        let mut prose_scenes = Vec::new();
        let mut flat = Vec::new();
        for scene in scenes {
            let scene_id = text(scene.get("id"));
            let stored = self.object(
                self.project
                    .read_artefact(&format!("scenes/{scene_id}.json"))?,
            )?;
            if stored.get("kind").and_then(Value::as_str) == Some("placeholder") {
                continue;
            }
            flat.extend(paragraph_dicts(&stored));
            prose_scenes.push(stored);
        }
        let text = flat
            .iter()
            .map(|paragraph| paragraph.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let problems = chapter_problems(&text);
        if !problems.is_empty() && !flat.is_empty() {
            self.rewrite_prose(request, &text, &problems, &prose_scenes, &flat)
                .await?;
        }
        let story = self.continuity_story()?;
        let extracts = self
            .extract_rows(request, chapter_id, &text, &prose_scenes, &story)
            .await?;
        let mut canon = self.project.canon()?;
        for extract in &extracts {
            canon.commit_extraction(chapter_id, extract)?;
        }
        if let Some(extract) = extracts.last() {
            self.save_continuity(chapter_id, extract)?;
        }
        self.checkpoint.mark(&step)?;
        Ok(())
    }

    async fn rewrite_prose(
        &mut self,
        request: &BookRequest,
        text: &str,
        problems: &[String],
        prose_scenes: &[Map<String, Value>],
        flat: &[ProseParagraph],
    ) -> Result<()> {
        if call_fits(
            text,
            request.language == Language::Ru,
            max_tokens(request),
            250,
        ) {
            let rewritten = self
                .json(
                    rewrite_prompt(request, text, problems),
                    0.4,
                    max_tokens(request),
                )
                .await?;
            let new_paragraphs = paragraphs(&Value::Object(rewritten))?;
            if new_paragraphs.len() == flat.len() {
                let mut cursor = 0;
                for stored in prose_scenes {
                    let count = paragraph_dicts(stored).len();
                    let mut stored = stored.clone();
                    stored.insert(
                        "paragraphs".into(),
                        json!(new_paragraphs[cursor..cursor + count]),
                    );
                    cursor += count;
                    let scene_id = text_value(stored.get("scene_id"));
                    self.project
                        .write_artefact(&format!("scenes/{scene_id}.json"), &stored)?;
                }
            }
            self.rewrites += 1;
            return Ok(());
        }
        let mut attempted = false;
        for stored in prose_scenes {
            let scene_flat = paragraph_dicts(stored);
            let scene_text = scene_flat
                .iter()
                .map(|paragraph| paragraph.text.as_str())
                .collect::<Vec<_>>()
                .join("\n\n");
            let problems = chapter_problems(&scene_text);
            if problems.is_empty() {
                continue;
            }
            attempted = true;
            let rewritten = self
                .json(
                    rewrite_prompt(request, &scene_text, &problems),
                    0.4,
                    max_tokens(request),
                )
                .await?;
            let updated = paragraphs(&Value::Object(rewritten))?;
            if updated.len() == scene_flat.len() {
                let mut stored = stored.clone();
                stored.insert("paragraphs".into(), json!(updated));
                let scene_id = text_value(stored.get("scene_id"));
                self.project
                    .write_artefact(&format!("scenes/{scene_id}.json"), &stored)?;
            }
        }
        if attempted {
            self.rewrites += 1;
        }
        Ok(())
    }

    async fn extract_rows(
        &self,
        request: &BookRequest,
        chapter_id: &str,
        text: &str,
        prose_scenes: &[Map<String, Value>],
        story: &str,
    ) -> Result<Vec<Value>> {
        if call_fits(
            text,
            request.language == Language::Ru,
            EXTRACT_MAX_TOKENS,
            400,
        ) {
            return Ok(vec![Value::Object(
                self.json(
                    extract_prompt(request, chapter_id, text, story),
                    0.2,
                    EXTRACT_MAX_TOKENS,
                )
                .await?,
            )]);
        }
        let mut rows = Vec::new();
        let mut rolling = story.to_owned();
        for stored in prose_scenes {
            let scene_text = paragraph_dicts(stored)
                .iter()
                .map(|paragraph| paragraph.text.as_str())
                .collect::<Vec<_>>()
                .join("\n\n");
            if scene_text.trim().is_empty() {
                continue;
            }
            let extract = Value::Object(
                self.json(
                    extract_prompt(request, chapter_id, &scene_text, &rolling),
                    0.2,
                    EXTRACT_MAX_TOKENS,
                )
                .await?,
            );
            let updated = text_value(extract.get("story_so_far"));
            if !updated.trim().is_empty() {
                rolling = take_chars(updated.trim(), STORY_SO_FAR_CHARS);
            }
            rows.push(extract);
        }
        Ok(rows)
    }

    async fn pass2(&mut self, request: &BookRequest, chapters: &[Value]) -> Result<()> {
        for chapter in chapters {
            let chapter_id = text(chapter.get("id"));
            let beats = self
                .project
                .read_artefact(&format!("beats/{chapter_id}.json"))?;
            for scene in beats
                .get("scenes")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let scene_id = text(scene.get("id"));
                let path = format!("scenes/{scene_id}.json");
                let mut stored = self.object(self.project.read_artefact(&path)?)?;
                if stored.get("kind").and_then(Value::as_str) != Some("placeholder")
                    || self.checkpoint.done(&format!("fill:{scene_id}"))
                {
                    continue;
                }
                self.log(&format!("fill {scene_id}"));
                let previous = self.scene_text(&text(stored.get("prev_scene_id")))?;
                let next = self.scene_text(&text(stored.get("next_scene_id")))?;
                let bible = self.project.read_artefact("bible.json")?;
                let continuity = self.continuity_story()?;
                let filled = self
                    .json(
                        fill_prompt(
                            request,
                            &bible,
                            &Value::Object(stored.clone()),
                            &previous,
                            &next,
                            &continuity,
                        ),
                        0.9,
                        max_tokens(request),
                    )
                    .await?;
                stored.insert("kind".into(), json!("prose"));
                stored.insert(
                    "paragraphs".into(),
                    json!(paragraphs(&Value::Object(filled))?),
                );
                self.project.write_artefact(&path, &stored)?;
                self.checkpoint.mark(&format!("fill:{scene_id}"))?;
            }
        }
        self.proof_all(request, chapters).await
    }

    async fn proof_all(&mut self, request: &BookRequest, chapters: &[Value]) -> Result<()> {
        for chapter in chapters {
            let chapter_id = text(chapter.get("id"));
            let beats = self
                .project
                .read_artefact(&format!("beats/{chapter_id}.json"))?;
            for scene in beats
                .get("scenes")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let scene_id = text(scene.get("id"));
                if self.checkpoint.done(&format!("proof:{scene_id}")) {
                    continue;
                }
                let mut stored = self.object(
                    self.project
                        .read_artefact(&format!("scenes/{scene_id}.json"))?,
                )?;
                if stored.get("kind").and_then(Value::as_str) == Some("placeholder") {
                    self.checkpoint.mark(&format!("proof:{scene_id}"))?;
                    continue;
                }
                let original = paragraph_dicts(&stored);
                self.proof_scene(
                    request,
                    &scene_id,
                    &mut stored,
                    chapter
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or(&scene_id),
                    &original,
                )
                .await?;
                self.checkpoint.mark(&format!("proof:{scene_id}"))?;
            }
        }
        Ok(())
    }

    async fn proof_scene(
        &self,
        request: &BookRequest,
        scene_id: &str,
        stored: &mut Map<String, Value>,
        title: &str,
        original: &[ProseParagraph],
    ) -> Result<()> {
        let texts = original
            .iter()
            .map(|paragraph| paragraph.text.clone())
            .collect::<Vec<_>>();
        let joined = texts
            .iter()
            .filter(|text| !text.trim().is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n");
        let russian = request.language == Language::Ru;
        let budget = max_tokens(request);
        if !joined.is_empty() && call_fits(&joined, russian, budget, 250) {
            self.log(&format!("proofread {scene_id}"));
            let revised = self
                .json(proofread_prompt(request, title, &joined), 0.2, budget)
                .await?;
            let updated = paragraphs(&Value::Object(revised))?;
            if updated.len() == original.len() {
                stored.insert("paragraphs".into(), json!(updated));
                self.project
                    .write_artefact(&format!("scenes/{scene_id}.json"), stored)?;
            }
            return Ok(());
        }
        let plan = proofread_calls(&texts, russian);
        if plan.is_empty() {
            return Ok(());
        }
        self.log(&format!("proofread {scene_id} in {} parts", plan.len()));
        let mut expected = BTreeMap::<usize, usize>::new();
        for call in &plan {
            for (index, _) in &call.pieces {
                *expected.entry(*index).or_insert(0) += 1;
            }
        }
        let mut got = BTreeMap::<usize, Vec<String>>::new();
        for call in plan {
            let chunk = call
                .pieces
                .iter()
                .map(|(_, text)| text.as_str())
                .collect::<Vec<_>>()
                .join("\n\n");
            let revised = self
                .json(
                    proofread_prompt(request, title, &chunk),
                    0.2,
                    call.max_tokens,
                )
                .await?;
            let updated = paragraphs(&Value::Object(revised))?;
            if updated.len() != call.pieces.len() {
                continue;
            }
            for ((index, _), new) in call.pieces.iter().zip(updated) {
                got.entry(*index).or_default().push(new.text);
            }
        }
        let mut changed = false;
        let mut rebuilt = Vec::new();
        for (index, item) in original.iter().enumerate() {
            let parts = got.get(&index).cloned().unwrap_or_default();
            if parts.len() != expected.get(&index).copied().unwrap_or(0) || parts.is_empty() {
                rebuilt.push(item.clone());
                continue;
            }
            let mut merged = item.clone();
            merged.text = parts
                .iter()
                .map(|part| part.trim())
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            rebuilt.push(merged);
            changed = true;
        }
        if changed {
            stored.insert("paragraphs".into(), json!(rebuilt));
            self.project
                .write_artefact(&format!("scenes/{scene_id}.json"), stored)?;
        }
        Ok(())
    }

    async fn overlap(&mut self, request: &BookRequest) -> Result<Value> {
        let folder = self.project.root.join("references");
        let mut files = if folder.is_dir() {
            fs::read_dir(folder)
                .map_err(|error| BooksError::io("reading reference folder", error))?
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("txt"))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        files.sort();
        if files.is_empty() {
            return Ok(crate::plotweaver::references::OverlapReport::unattached().to_value());
        }
        if self.checkpoint.done("overlap") {
            return self.project.read_artefact("overlap.json");
        }
        let generated = self.book_text()?;
        let mut report = None;
        for reference in files {
            let found = compare_texts(&generated, &read_text(reference)?);
            if report.is_none() || found.flagged {
                report = Some(found);
            }
            if report.as_ref().is_some_and(|report| report.flagged) {
                break;
            }
        }
        let report = report.expect("at least one reference was found");
        if report.flagged && !self.checkpoint.done("overlap-rewrite") {
            let problems = report
                .hits
                .iter()
                .map(|hit| format!("{}: {}", hit.kind, hit.excerpt))
                .collect::<Vec<_>>();
            let rewritten = self
                .json(
                    rewrite_prompt(request, &take_chars(&generated, 8000), &problems),
                    0.4,
                    max_tokens(request),
                )
                .await?;
            self.apply_overlap_rewrite(&Value::Object(rewritten))?;
            self.rewrites += 1;
            self.checkpoint.mark("overlap-rewrite")?;
        }
        let payload = report.to_value();
        self.project.write_artefact("overlap.json", &payload)?;
        self.checkpoint.mark("overlap")?;
        Ok(payload)
    }

    fn apply_overlap_rewrite(&self, rewritten: &Value) -> Result<()> {
        let outline = self.project.read_artefact("outline.json")?;
        let Some(chapter) = outline
            .get("chapters")
            .and_then(Value::as_array)
            .and_then(|chapters| chapters.first())
        else {
            return Ok(());
        };
        let beats = self
            .project
            .read_artefact(&format!("beats/{}.json", text(chapter.get("id"))))?;
        let Some(scene) = beats
            .get("scenes")
            .and_then(Value::as_array)
            .and_then(|scenes| scenes.first())
        else {
            return Ok(());
        };
        let scene_id = text(scene.get("id"));
        let path = format!("scenes/{scene_id}.json");
        let mut stored = self.object(self.project.read_artefact(&path)?)?;
        let original = paragraph_dicts(&stored);
        let updated = paragraphs(rewritten)?;
        if updated.len() == original.len() {
            stored.insert("paragraphs".into(), json!(updated));
            self.project.write_artefact(&path, &stored)?;
        }
        Ok(())
    }

    async fn export(
        &mut self,
        request: &BookRequest,
        chapters: &[Value],
        overlap: &Value,
    ) -> Result<PathBuf> {
        if !self.checkpoint.done("export") {
            let mut request = request.clone();
            if request.created.is_empty() {
                request.created = even_utc_now();
                self.project.save_request(&request)?;
            }
            let rendered = self.render(&request, chapters)?;
            let speakers = self.character_speakers()?;
            let directory = self.project.export_dir();
            write_bundle(
                &directory,
                &ExportBundle {
                    title: &request.title,
                    language: request.language.as_str(),
                    chapters: &rendered,
                    overlap,
                    author: &request.author,
                    genre: &request.genre,
                    synopsis: &request.synopsis,
                    formats: &request.export_formats,
                    created: &request.created,
                    speakers: &speakers,
                },
            )?;
            if request.sound_markup {
                self.log("sound markup");
                add_sound(
                    directory.join("book.vxbook"),
                    directory.join("book.sound.vxbook"),
                    &self.generator,
                    false,
                )
                .await?;
            }
            self.checkpoint.mark("export")?;
        }
        let directory = self.project.export_dir();
        if let Some(destination) = &self.export_to {
            publish_exports(&directory, destination)?;
            Ok(destination.clone())
        } else {
            Ok(directory)
        }
    }

    fn write_placeholder(
        &mut self,
        scene: &Map<String, Value>,
        chapter_id: &str,
        previous_id: &str,
        next_id: &str,
        reason: &str,
    ) -> Result<()> {
        let scene_id = text(scene.get("id"));
        let emotional_goal = text(scene.get("emotional_goal"));
        let payload = json!({
            "scene_id": scene_id,
            "chapter_id": chapter_id,
            "kind": "placeholder",
            "dark": true,
            "reason": reason,
            "beats": scene,
            "pov": scene.get("pov").cloned().unwrap_or(json!("")),
            "emotional_goal": if emotional_goal.is_empty() { text(scene.get("emotional_shift")) } else { emotional_goal },
            "prev_scene_id": previous_id,
            "next_scene_id": next_id,
            "paragraphs": [],
        });
        self.project
            .write_artefact(&format!("scenes/{scene_id}.json"), &payload)?;
        self.placeholders += 1;
        Ok(())
    }

    fn save_prose(
        &self,
        scene: &Map<String, Value>,
        chapter_id: &str,
        paragraphs: &[ProseParagraph],
    ) -> Result<()> {
        let scene_id = text(scene.get("id"));
        self.project.write_artefact(
            &format!("scenes/{scene_id}.json"),
            &json!({
                "scene_id": scene_id,
                "chapter_id": chapter_id,
                "kind": "prose",
                "dark": scene.get("dark").and_then(Value::as_bool).unwrap_or(false),
                "paragraphs": paragraphs,
            }),
        )
    }

    fn continuity_payload(&self) -> Result<Value> {
        if self.project.has_artefact("continuity.json") {
            self.project.read_artefact("continuity.json")
        } else {
            Ok(default_continuity())
        }
    }

    fn continuity_story(&self) -> Result<String> {
        Ok(text(self.continuity_payload()?.get("story_so_far")))
    }

    fn save_continuity(&self, chapter_id: &str, extract: &Value) -> Result<()> {
        let previous = self.continuity_payload()?;
        let mut summary = text(extract.get("summary")).trim().to_owned();
        if summary.is_empty() {
            summary = extract
                .get("facts")
                .and_then(Value::as_array)
                .and_then(|facts| facts.first())
                .map(|fact| text(fact.get("text")))
                .unwrap_or_default()
                .trim()
                .into();
        }
        if summary.is_empty() {
            summary = format!("{chapter_id} continues.");
        }
        summary = take_chars(&summary, CHAPTER_SUMMARY_CHARS);
        let mut story = text(extract.get("story_so_far")).trim().to_owned();
        if story.is_empty() {
            story = format!("{} {summary}", text(previous.get("story_so_far")))
                .trim()
                .into();
        }
        story = take_chars(&story, STORY_SO_FAR_CHARS);
        let mut chapters = previous
            .get("chapters")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|chapter| {
                let id = text(chapter.get("id"));
                !id.is_empty() && id != chapter_id
            })
            .map(|chapter| json!({"id": text(chapter.get("id")), "summary": take_chars(&text(chapter.get("summary")), CHAPTER_SUMMARY_CHARS)}))
            .collect::<Vec<_>>();
        chapters.push(json!({"id": chapter_id, "summary": summary}));
        self.project.write_artefact(
            "continuity.json",
            &json!({"story_so_far": story, "chapters": chapters}),
        )
    }

    fn style_card(&self) -> Result<String> {
        if !self.project.has_artefact("style.json") {
            return Ok(String::new());
        }
        Ok(text(
            self.project.read_artefact("style.json")?.get("style_card"),
        ))
    }

    fn tail(&self, scene_id: &str) -> Result<String> {
        if scene_id.is_empty()
            || !self
                .project
                .has_artefact(&format!("scenes/{scene_id}.json"))
        {
            return Ok(String::new());
        }
        let stored = self
            .project
            .read_artefact(&format!("scenes/{scene_id}.json"))?;
        let text = paragraph_dicts_value(&stored)
            .iter()
            .map(|paragraph| paragraph.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        Ok(tail_chars(&text, 1500))
    }

    fn scene_text(&self, scene_id: &str) -> Result<String> {
        if scene_id.is_empty()
            || !self
                .project
                .has_artefact(&format!("scenes/{scene_id}.json"))
        {
            return Ok(String::new());
        }
        let stored = self
            .project
            .read_artefact(&format!("scenes/{scene_id}.json"))?;
        if stored.get("kind").and_then(Value::as_str) == Some("placeholder") {
            return Ok(text(stored.get("emotional_goal")));
        }
        Ok(paragraph_dicts_value(&stored)
            .iter()
            .map(|paragraph| paragraph.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n"))
    }

    fn book_text(&self) -> Result<String> {
        let folder = self.project.artefacts().join("scenes");
        if !folder.is_dir() {
            return Ok(String::new());
        }
        let mut files = fs::read_dir(folder)
            .map_err(|error| BooksError::io("reading scene artefacts", error))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("json"))
            .collect::<Vec<_>>();
        files.sort();
        let mut parts = Vec::new();
        for file in files {
            let name = file
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            let stored = self.project.read_artefact(&format!("scenes/{name}"))?;
            parts.extend(
                paragraph_dicts_value(&stored)
                    .into_iter()
                    .map(|paragraph| paragraph.text),
            );
        }
        Ok(parts.join("\n\n"))
    }

    fn render(&self, request: &BookRequest, chapters: &[Value]) -> Result<Vec<RenderedChapter>> {
        let pronunciations = self.project.canon()?.pronunciations();
        let mut rendered = Vec::new();
        for chapter in chapters {
            let chapter_id = text(chapter.get("id"));
            let beats = self
                .project
                .read_artefact(&format!("beats/{chapter_id}.json"))?;
            let mut paragraphs = Vec::new();
            for scene in beats
                .get("scenes")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let stored = self
                    .project
                    .read_artefact(&format!("scenes/{}.json", text(scene.get("id"))))?;
                for item in paragraph_dicts_value(&stored) {
                    paragraphs.push(RenderedParagraph::new(
                        prepare_prose(&item.text, &pronunciations),
                        prepare_prose(&item.speaker, &pronunciations),
                        parse_gender(&item.gender),
                    ));
                }
            }
            rendered.push(RenderedChapter {
                id: chapter_id.clone(),
                title: chapter
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or(&chapter_id)
                    .into(),
                paragraphs,
            });
        }
        let _ = request;
        Ok(rendered)
    }

    fn character_speakers(&self) -> Result<Vec<VxSpeaker>> {
        let mut extras = BTreeMap::new();
        if self.project.has_artefact("bible.json") {
            let bible = self.project.read_artefact("bible.json")?;
            for item in bible
                .get("characters")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let key = name_key(&text(item.get("name")));
                if !key.is_empty() {
                    extras.insert(key, item.clone());
                }
            }
        }
        let canon = self.project.canon()?;
        if canon.characters().is_empty() {
            return Ok(build_character_speakers(
                &extras.into_values().collect::<Vec<_>>(),
            ));
        }
        let rows = canon
            .characters()
            .iter()
            .map(|row| {
                let extra = extras.get(&name_key(&row.name));
                json!({
                    "name": row.name,
                    "gender": row.gender,
                    "voice": row.voice,
                    "age_group": extra.and_then(|extra| extra.get("age_group").cloned()).unwrap_or(json!(row.age_group)),
                    "age": extra.and_then(|extra| extra.get("age")).cloned().unwrap_or(Value::Null),
                    "voice_hints": extra.and_then(|extra| extra.get("voice_hints")).cloned().unwrap_or(Value::Null),
                    "aliases": extra.and_then(|extra| extra.get("aliases")).cloned().unwrap_or(json!(row.aliases)),
                })
            })
            .collect::<Vec<_>>();
        Ok(build_character_speakers(&rows))
    }

    fn use_model(&mut self, model_id: &str) {
        if self.resident.as_deref() == Some(model_id) {
            return;
        }
        if self.resident.is_some() {
            self.swaps += 1;
        }
        self.log(&format!("load {model_id}"));
        self.resident = Some(model_id.into());
    }

    fn wait(&self, gate: &str) -> Result<bool> {
        if self.yes || self.project.approved_gates()?.contains(gate) {
            return Ok(false);
        }
        self.project.set_status("waiting", Some(gate))?;
        self.write_report(None)?;
        Ok(true)
    }

    fn waiting(&self, gate: &str) -> Result<RunResult> {
        self.log(&format!("waiting for approval: {gate}"));
        Ok(self.result("waiting", Some(gate.into()), None))
    }

    fn result(&self, status: &str, gate: Option<String>, export_dir: Option<PathBuf>) -> RunResult {
        RunResult {
            status: status.into(),
            gate,
            export_dir,
            swaps: self.swaps,
            refusals: self.refusals,
            placeholders: self.placeholders,
            rewrites: self.rewrites,
            output_codes: self.generator.counts(),
        }
    }

    fn write_report(&self, export_dir: Option<&Path>) -> Result<()> {
        crate::plotweaver::store::write_json(
            self.project.root.join("run-report.json"),
            &json!({
                "swaps": self.swaps,
                "refusals": self.refusals,
                "placeholders": self.placeholders,
                "rewrites": self.rewrites,
                "output_codes": self.generator.counts(),
                "output_events": self.generator.events(),
                "export_dir": export_dir.map(|path| path.display().to_string()).unwrap_or_default(),
            }),
        )
    }

    fn object(&self, value: Value) -> Result<Map<String, Value>> {
        value
            .as_object()
            .cloned()
            .ok_or_else(|| BooksError::InvalidState("expected a JSON object artefact".into()))
    }

    fn log(&self, message: &str) {
        (self.progress)(message);
    }
}

pub fn paragraphs(payload: &Value) -> Result<Vec<ProseParagraph>> {
    let Some(rows) = payload.get("paragraphs").and_then(Value::as_array) else {
        return Err(BooksError::InvalidState(
            "the model returned no paragraphs".into(),
        ));
    };
    let cleaned = rows
        .iter()
        .filter_map(Value::as_object)
        .filter_map(|item| {
            let content = text(item.get("text"));
            if content.trim().is_empty() {
                return None;
            }
            let speaker = text(item.get("speaker"));
            Some(ProseParagraph {
                text: content.trim().into(),
                speaker: if speaker.is_empty() {
                    "NARRATOR".into()
                } else {
                    speaker
                },
                gender: parse_gender(&text(item.get("gender"))).as_str().into(),
            })
        })
        .collect::<Vec<_>>();
    if cleaned.is_empty() {
        return Err(BooksError::InvalidState(
            "the model returned empty prose".into(),
        ));
    }
    Ok(cleaned)
}

fn paragraph_dicts(stored: &Map<String, Value>) -> Vec<ProseParagraph> {
    paragraph_dicts_value(&Value::Object(stored.clone()))
}

fn paragraph_dicts_value(stored: &Value) -> Vec<ProseParagraph> {
    stored
        .get("paragraphs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .map(|item| ProseParagraph {
            text: text(item.get("text")),
            speaker: text(item.get("speaker")),
            gender: text(item.get("gender")),
        })
        .collect()
}

fn max_tokens(request: &BookRequest) -> usize {
    let (_, _, per_scene) = request.shape();
    scene_max_tokens(per_scene, request.language.as_str())
}

fn chapter_words(chapter: &Map<String, Value>, request: &BookRequest) -> usize {
    if let Some(words) = chapter
        .get("word_budget")
        .and_then(Value::as_u64)
        .filter(|words| *words > 0)
    {
        return words as usize;
    }
    let (chapters, _, _) = request.shape();
    (request.target_words / chapters.max(1)).max(1)
}

pub fn bind_scene_ids(chapter_id: &str, scenes: &mut [Value]) -> bool {
    let mut changed = false;
    let prefix = format!("{chapter_id}-");
    for (index, scene) in scenes.iter_mut().enumerate() {
        if let Some(scene) = scene.as_object_mut() {
            let raw = text(scene.get("id"));
            let next = if raw.starts_with(&prefix) {
                raw
            } else {
                format!("{chapter_id}-sc{:02}", index + 1)
            };
            if scene.get("id").and_then(Value::as_str) != Some(&next) {
                scene.insert("id".into(), json!(next));
                changed = true;
            }
        }
    }
    changed
}

pub fn expand_scenes(
    chapter_id: &str,
    scenes: Vec<Value>,
    chapter_words: usize,
    request: &BookRequest,
) -> (Vec<Value>, bool) {
    let cap = scene_plan_limit(request.target_words, request.language.as_str());
    let count = scaled_scene_count(chapter_words, scenes.len(), cap);
    if !scenes.is_empty() && count <= scenes.len() {
        return (scenes, false);
    }
    if scenes.is_empty() {
        let mut created = (0..count)
            .map(|_| {
                json!({
                    "goal": "Open the chapter.", "conflict": "Time is short.",
                    "outcome": "The chapter turns.", "emotional_goal": "Stay with the scene.",
                    "pov": request.pov, "dark": false,
                })
            })
            .collect::<Vec<_>>();
        bind_scene_ids(chapter_id, &mut created);
        return (created, true);
    }
    let mut expanded = Vec::new();
    for index in 0..count {
        let source = scenes[(index * scenes.len() / count).min(scenes.len() - 1)].clone();
        let mut clone = source.as_object().cloned().unwrap_or_default();
        clone.remove("id");
        let goal = text(clone.get("goal"));
        clone.insert(
            "goal".into(),
            json!(format!(
                "{} (part {} of {count})",
                if goal.is_empty() {
                    "Continue the chapter."
                } else {
                    &goal
                },
                index + 1
            )),
        );
        expanded.push(Value::Object(clone));
    }
    bind_scene_ids(chapter_id, &mut expanded);
    (expanded, true)
}

fn main_model_id(request: &BookRequest) -> String {
    if request.main_model_id.is_empty() {
        "local-main".into()
    } else {
        request.main_model_id.clone()
    }
}

fn low_model_id(request: &BookRequest) -> String {
    if request.tier == ModelTier::LeastCensored && request.least_censored_gguf.is_empty() {
        return main_model_id(request);
    }
    if request.least_censored_model_id.is_empty() {
        "local-alternative".into()
    } else {
        request.least_censored_model_id.clone()
    }
}

fn text(value: Option<&Value>) -> String {
    text_value(value)
}

fn text_value(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(value) => value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use meais_chat_engine::client::ChatRole;

    use super::*;
    use crate::plotweaver::domain::Task;
    use crate::plotweaver::llm_json::{task_of, Completion, GeneratorFuture};
    use crate::plotweaver::vxbook::{legacy_pair, validate_vxbook, Severity};

    #[derive(Debug, Default)]
    struct FakeGenerator {
        tasks: Mutex<Vec<String>>,
    }

    impl FakeGenerator {
        fn tasks(&self) -> Vec<String> {
            self.tasks.lock().expect("task lock").clone()
        }
    }

    impl TextGenerator for FakeGenerator {
        fn complete<'a>(&'a self, request: GenerationRequest) -> GeneratorFuture<'a, Completion> {
            Box::pin(async move {
                let user = request
                    .messages
                    .iter()
                    .rev()
                    .find(|message| message.role == ChatRole::User)
                    .map(|message| message.content.clone())
                    .unwrap_or_default();
                let task = task_of(&request.messages).expect("TASK line");
                self.tasks
                    .lock()
                    .expect("task lock")
                    .push(task.as_str().into());
                let flag = |name: &str| {
                    user.lines()
                        .find_map(|line| line.strip_prefix(&format!("{name}:")))
                        .map(str::trim)
                        .unwrap_or("")
                        .to_owned()
                };
                let payload = match task {
                    Task::Bible => json!({
                        "logline": "Экипаж держит корабль.", "theme": "Duty", "tone": "Dry",
                        "characters": [
                            {"name": "Илья Воронов", "gender": "male", "role": "commander", "voice": "Short", "pronunciation": "Илья\u{301} Воронов"},
                            {"name": "Марина Лебедева", "gender": "female", "role": "engineer", "voice": "Dry", "pronunciation": "Мари\u{301}на Лебедева"}
                        ]
                    }),
                    Task::Outline if flag("outline_phase") == "parts" => {
                        json!({"parts": [{"index": 1, "title": "Part", "purpose": "Advance", "chapter_start": 1, "chapter_end": flag("chapter_count").parse::<usize>().expect("chapter count")}]})
                    }
                    Task::Outline => {
                        let indexes = if !flag("missing").is_empty() {
                            flag("missing")
                                .split(',')
                                .filter_map(|value| value.parse::<usize>().ok())
                                .collect::<Vec<_>>()
                        } else {
                            let start = flag("chapter_start").parse::<usize>().unwrap_or(1);
                            let end = flag("chapter_end").parse::<usize>().unwrap_or(start);
                            (start..=end).collect()
                        };
                        json!({"chapters": indexes.into_iter().map(|index| json!({"index": index, "title": format!("Chapter {index}"), "purpose": "Advance", "pov": "Илья Воронов", "dark_hint": false})).collect::<Vec<_>>()})
                    }
                    Task::Beats => {
                        let chapter = flag("chapter_id");
                        let dark = flag("dark_themes") == "true";
                        json!({"scenes": (1..=2).map(|index| json!({"id": format!("{chapter}-sc{index:02}"), "goal": "Advance", "conflict": "Time", "outcome": "Turn", "pov": "Илья Воронов", "dark": dark && index == 2})).collect::<Vec<_>>()})
                    }
                    Task::Draft | Task::Fill | Task::Rewrite | Task::Proofread => {
                        json!({"paragraphs": [
                            {"text": "Еще не всё сказано. Илья\u{301} молчал.", "speaker": "NARRATOR", "gender": ""},
                            {"text": "— Мы остаёмся, — сказал Илья\u{301}.", "speaker": "Илья Воронов", "gender": "male"},
                            {"text": "— Шов держит, — ответила Мари\u{301}на.", "speaker": "Марина Лебедева", "gender": "female"}
                        ]})
                    }
                    Task::Extract => {
                        let chapter = flag("chapter_id");
                        json!({"facts": [{"text": "The crew remains.", "paragraph": 0}], "timeline": [{"description": "Morning"}], "threads": [], "knowledge": [], "summary": format!("{chapter} keeps the mission moving."), "story_so_far": format!("{chapter} keeps the mission moving.")})
                    }
                    Task::Style => json!({"style_card": "Short sentences."}),
                    Task::Sound => json!({"scenes": [], "cues": []}),
                    other => panic!("unexpected fake task: {other:?}"),
                };
                Ok(Completion {
                    text: payload.to_string(),
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    model_id: "fake".into(),
                })
            })
        }

        fn model_id(&self) -> &str {
            "fake"
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "meais-runner-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ))
    }

    #[tokio::test]
    async fn synopsis_to_book_resumes_fills_and_exports_sound() {
        let root = temp_dir("book");
        let mut request = BookRequest::new("Проверка", Language::Ru, "Экипаж спорит до утра.");
        request.target_words = 800;
        request.chapter_count = Some(1);
        request.scenes_per_chapter = 2;
        request.dark_themes = true;
        request.sound_markup = true;
        let project = Project::open_or_create(&root, &request).expect("project");
        let fake = FakeGenerator::default();
        let waiting = run_book(&project, &fake, RunOptions::default())
            .await
            .expect("gated run");
        assert_eq!(waiting.status, "waiting");
        assert_eq!(waiting.gate.as_deref(), Some("bible"));
        let result = run_book(
            &project,
            &fake,
            RunOptions {
                yes: true,
                ..RunOptions::default()
            },
        )
        .await
        .expect("complete run");
        assert_eq!(result.status, "completed");
        assert_eq!(result.swaps, 1);
        assert!(result.placeholders >= 1);
        assert_eq!(
            fake.tasks().iter().filter(|task| *task == "bible").count(),
            1
        );
        assert!(fake.tasks().iter().any(|task| task == "fill"));
        assert!(fake.tasks().iter().any(|task| task == "proofread"));
        assert!(fake.tasks().iter().any(|task| task == "sound"));
        let export = result.export_dir.expect("exports");
        assert!(export.join("book.epub").is_file());
        assert!(export.join("book.sound.vxbook").is_file());
        assert!(!validate_vxbook(export.join("book.vxbook"))
            .iter()
            .any(|issue| issue.severity == Severity::Error));
        assert!(!validate_vxbook(export.join("book.sound.vxbook"))
            .iter()
            .any(|issue| issue.severity == Severity::Error));
        let (plain, marks) = legacy_pair(export.join("book.vxbook")).expect("legacy pair");
        assert!(plain.contains('ё'));
        assert!(plain.contains('\u{301}'));
        assert!(marks.contains("MALE: Илья Воронов"));
        assert!(marks.contains("FEMALE: Марина Лебедева"));
        assert!(project.checkpoint().expect("checkpoint").done("export"));
        fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn empty_beats_expand_to_budget_and_bind_ids() {
        let mut request = BookRequest::new("One", Language::Ru, "Synopsis");
        request.target_words = 2000;
        request.chapter_count = Some(1);
        request.scenes_per_chapter = 2;
        let (_, expected, _) = request.shape();
        let (scenes, changed) = expand_scenes("ch01", Vec::new(), 2000, &request);
        assert!(changed);
        assert_eq!(scenes.len(), expected);
        assert_eq!(text(scenes[0].get("id")), "ch01-sc01");
    }

    #[test]
    fn prose_parser_requires_nonempty_paragraphs() {
        assert!(paragraphs(&json!({})).is_err());
        let parsed = paragraphs(
            &json!({"paragraphs": [{"text": " Hello. ", "speaker": "", "gender": "other"}]}),
        )
        .expect("paragraph");
        assert_eq!(parsed[0].text, "Hello.");
        assert_eq!(parsed[0].speaker, "NARRATOR");
        assert_eq!(parsed[0].gender, "unspecified");
    }
}
