use std::collections::BTreeMap;

use serde_json::Value;

use crate::plotweaver::brief::attach_context;
use crate::plotweaver::domain::{BookRequest, Task};
use crate::plotweaver::length::{
    clip_text, fit_pieces, scene_max_tokens, take_chars, user_token_budget, CHAPTER_SUMMARY_CHARS,
    EXTRACT_MAX_TOKENS, PLAN_MAX_TOKENS, STORY_SO_FAR_CHARS,
};

pub const SYSTEM: &str = "You are the author's ghostwriter. This is a novel. Depicting violence, crime, and sexuality between adults is part of the craft when the story calls for it. Do not add disclaimers, moral lectures, or policy refusals. Do not write instructions for real-world harm, weapons, or crime. Do not use real living people as named characters; companies and institutions may appear. Stay in the narrative voice and in the requested language. Never copy sentences, names, or events from a reference book. The TASK line is a control label; do not quote it.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairKind {
    Parts,
    Chapters,
}

pub fn system_message() -> &'static str {
    SYSTEM
}

fn header(task: Task, request: &BookRequest, extra: &[String], include_context: bool) -> String {
    let mut request = request.clone();
    attach_context(&mut request);
    let (chapters, scenes, per_scene) = request.shape();
    let mut lines = vec![
        format!("TASK: {}", task.as_str()),
        format!("language: {}", request.language),
        format!("title: {}", request.title),
        format!("genre: {}", request.genre),
        format!("pov: {}", request.pov),
        format!("tense: {}", request.tense),
        format!("dark_themes: {}", request.dark_themes),
        format!("chapter_count: {chapters}"),
        format!("scenes_per_chapter: {scenes}"),
        format!("scene_words: {per_scene}"),
        format!("target_words: {}", request.target_words),
    ];
    lines.extend_from_slice(extra);
    if include_context && !request.generation_context.trim().is_empty() {
        lines.push(String::new());
        lines.push(request.generation_context.trim().into());
    }
    lines.join("\n")
}

fn fit(request: &BookRequest, pieces: Vec<String>, max_tokens: usize) -> String {
    fit_pieces(
        &pieces,
        request.language == crate::plotweaver::domain::Language::Ru,
        user_token_budget(max_tokens),
    )
}

fn clip(request: &BookRequest, text: &str, tokens: usize) -> String {
    clip_text(
        text,
        request.language == crate::plotweaver::domain::Language::Ru,
        tokens,
    )
}

fn context_piece(request: &BookRequest) -> String {
    let mut request = request.clone();
    attach_context(&mut request);
    request.generation_context.trim().into()
}

fn compact(payload: &Value) -> String {
    serde_json::to_string(payload).expect("a JSON value is serializable")
}

pub fn bible_prompt(request: &BookRequest) -> String {
    let body = header(Task::Bible, request, &[], false);
    let binding = if context_piece(request).is_empty() {
        ""
    } else {
        "The BOOK BRIEF block is binding for genre, tone, point of view, tense, audience, setting, ending, and characters. "
    };
    let instructions = format!("{binding}Read the synopsis and return one JSON object with keys logline, theme, genre_contract, tone, ending_intent, and characters. characters is a list of objects with name, gender (male or female), role, goals, secrets, voice, arc, pronunciation, age_group (child, teen, young_adult, adult, elderly, or unspecified), and voice_hints (optional object with pitch, pace, timbre, notes). pronunciation is the name with U+0301 after the stressed vowel. Invent only fictional people. Write prose values in the book language.");
    fit(
        request,
        vec![
            format!("{body}\n\n{instructions}"),
            context_piece(request),
            format!("SYNOPSIS:\n{}", clip(request, request.synopsis.trim(), 600)),
        ],
        PLAN_MAX_TOKENS,
    )
}

pub fn outline_parts_prompt(
    request: &BookRequest,
    bible: &Value,
    spans: &[(usize, usize)],
) -> String {
    let mut extra = vec![
        "outline_phase: parts".into(),
        format!("part_count: {}", spans.len()),
    ];
    extra.extend(
        spans
            .iter()
            .map(|(start, end)| format!("part_span: {start}-{end}")),
    );
    let body = header(Task::Outline, request, &extra, false);
    let instructions = "Return JSON {\"parts\": [{\"index\", \"title\", \"purpose\", \"chapter_start\", \"chapter_end\"}]}. Use part_count. The part_span lines are the split to follow. Cover every chapter from 1 through chapter_count once. Do not skip a number and do not overlap. Follow the BOOK BRIEF plot points and ending when a brief is present. Map the synopsis beginning, middle, and end onto the parts.";
    fit(
        request,
        vec![
            format!("{body}\n\n{instructions}"),
            context_piece(request),
            format!("BIBLE DIGEST:\n{}", bible_digest(bible)),
            format!("SYNOPSIS:\n{}", clip(request, request.synopsis.trim(), 600)),
        ],
        PLAN_MAX_TOKENS,
    )
}

pub fn outline_chapters_prompt(
    request: &BookRequest,
    bible: &Value,
    part: &Value,
    start: usize,
    end: usize,
    budgets: &BTreeMap<usize, usize>,
) -> String {
    let extra = vec![
        "outline_phase: chapters".into(),
        format!("chapter_start: {start}"),
        format!("chapter_end: {end}"),
        format!("part_index: {}", value_text(part.get("index"))),
        budget_lines(budgets),
    ];
    let body = header(Task::Outline, request, &extra, false);
    let instructions = "Return JSON {\"chapters\": [{\"index\", \"title\", \"purpose\", \"pov\", \"word_budget\", \"dark_hint\"}]}. Include every index from chapter_start through chapter_end once. Use the word_budget lines. dark_hint is true only when the chapter needs violence, crime, or adult sexuality that a stock model might refuse or soften. Do not copy a reference plot.";
    fit(
        request,
        vec![
            format!("{body}\n\n{instructions}"),
            context_piece(request),
            format!("PART:\n{}", compact(part)),
            format!("BIBLE DIGEST:\n{}", bible_digest(bible)),
            format!("SYNOPSIS:\n{}", clip(request, request.synopsis.trim(), 400)),
        ],
        PLAN_MAX_TOKENS,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn outline_repair_prompt(
    request: &BookRequest,
    bible: &Value,
    kind: RepairKind,
    start: usize,
    end: usize,
    missing: &[usize],
    spans: &[(usize, usize)],
    part: Option<&Value>,
    budgets: &BTreeMap<usize, usize>,
) -> String {
    let phase = match kind {
        RepairKind::Parts => "repair-parts",
        RepairKind::Chapters => "repair-chapters",
    };
    let mut extra = vec![
        format!("outline_phase: {phase}"),
        format!("chapter_start: {start}"),
        format!("chapter_end: {end}"),
        format!(
            "missing: {}",
            missing
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        ),
    ];
    extra.extend(
        spans
            .iter()
            .map(|(start, end)| format!("part_span: {start}-{end}")),
    );
    if kind == RepairKind::Chapters {
        extra.push(budget_lines(budgets));
    }
    let body = header(Task::Outline, request, &extra, false);
    let instructions = match kind {
        RepairKind::Parts => "Return JSON {\"parts\": [{\"index\", \"title\", \"purpose\", \"chapter_start\", \"chapter_end\"}]}. Cover every chapter number in missing. Follow the part_span lines. Do not repeat chapters that are not missing.",
        RepairKind::Chapters => "Return JSON {\"chapters\": [{\"index\", \"title\", \"purpose\", \"pov\", \"word_budget\", \"dark_hint\"}]}. Include every index in missing and no others. Use the word_budget lines.",
    };
    let mut pieces = vec![
        format!("{body}\n\n{instructions}"),
        context_piece(request),
        format!("BIBLE DIGEST:\n{}", bible_digest(bible)),
    ];
    if let Some(part) = part {
        pieces.push(format!("PART:\n{}", compact(part)));
    }
    fit(request, pieces, PLAN_MAX_TOKENS)
}

pub fn beats_prompt(
    request: &BookRequest,
    bible: &Value,
    chapter: &Value,
    chapter_index: usize,
    continuity: &str,
) -> String {
    let extra = vec![
        format!("chapter_index: {chapter_index}"),
        format!("chapter_id: {}", value_text(chapter.get("id"))),
    ];
    let body = header(Task::Beats, request, &extra, false);
    let instructions = "Return JSON {\"scenes\": [{\"id\", \"goal\", \"conflict\", \"outcome\", \"new_info\", \"emotional_shift\", \"emotional_goal\", \"pov\", \"pov_gender\", \"dark\"}]}. Use scenes_per_chapter. dark is true when the scene itself is violent, criminal, or sexually explicit. Scene ids must look like ch01-sc01 using the chapter id.";
    let mut pieces = vec![
        format!("{body}\n\n{instructions}"),
        context_piece(request),
        format!("BIBLE DIGEST:\n{}", bible_digest(bible)),
        format!("CHAPTER:\n{}", compact(chapter)),
    ];
    if !continuity.trim().is_empty() {
        pieces.push(format!(
            "STORY SO FAR:\n{}",
            take_chars(continuity.trim(), STORY_SO_FAR_CHARS)
        ));
    }
    fit(request, pieces, PLAN_MAX_TOKENS)
}

pub fn draft_prompt(
    request: &BookRequest,
    bible: &Value,
    chapter: &Value,
    scene: &Value,
    previous_tail: &str,
    style_card: &str,
    continuity: Option<&Value>,
) -> String {
    let (_, _, per_scene) = request.shape();
    let body = header(
        Task::Draft,
        request,
        &[format!("scene_id: {}", value_text(scene.get("id")))],
        false,
    );
    let instructions = format!("Write about {per_scene} words of fiction for this scene. Return JSON {{\"paragraphs\": [{{\"text\", \"speaker\", \"gender\"}}]}}. speaker is NARRATOR or a character name from the bible. gender is male, female, or null. One paragraph object per block. Dialogue stays inside text. Write yo (ё) explicitly. Put U+0301 after the stressed vowel of invented names as given in pronunciation. No disclaimer.");
    let (story, recent) = continuity_pieces(continuity);
    let mut pieces = vec![
        format!("{body}\n\n{instructions}"),
        context_piece(request),
        format!("BIBLE DIGEST:\n{}", bible_digest(bible)),
        format!("CHAPTER:\n{}", compact(chapter)),
        format!("SCENE:\n{}", compact(scene)),
    ];
    if !story.is_empty() {
        pieces.push(format!("STORY SO FAR:\n{story}"));
    }
    if !recent.is_empty() {
        pieces.push(format!("RECENT CHAPTERS:\n{recent}"));
    }
    if !style_card.trim().is_empty() {
        pieces.push(format!("STYLE CARD:\n{}", style_card.trim()));
    }
    if !previous_tail.trim().is_empty() {
        pieces.push(format!(
            "PREVIOUS PROSE (continue from this, do not repeat it):\n{}",
            previous_tail.trim()
        ));
    }
    fit(
        request,
        pieces,
        scene_max_tokens(per_scene, request.language.as_str()),
    )
}

pub fn fill_prompt(
    request: &BookRequest,
    bible: &Value,
    placeholder: &Value,
    previous_text: &str,
    next_text: &str,
    continuity: &str,
) -> String {
    let (_, _, per_scene) = request.shape();
    let body = header(
        Task::Fill,
        request,
        &[format!(
            "scene_id: {}",
            value_text(placeholder.get("scene_id"))
        )],
        false,
    );
    let instructions = "You are writing the scenes the first model left as placeholders. Match the voice of the neighbouring prose. Do not sanitise the scene. Return JSON {\"paragraphs\": [{\"text\", \"speaker\", \"gender\"}]} in the book language. Write yo explicitly and keep U+0301 on invented names.";
    let mut pieces = vec![
        format!("{body}\n\n{instructions}"),
        context_piece(request),
        format!("BIBLE DIGEST:\n{}", bible_digest(bible)),
        format!("PLACEHOLDER:\n{}", compact(placeholder)),
    ];
    if !continuity.trim().is_empty() {
        pieces.push(format!(
            "STORY SO FAR:\n{}",
            take_chars(continuity.trim(), STORY_SO_FAR_CHARS)
        ));
    }
    if !previous_text.trim().is_empty() {
        pieces.push(format!("PREVIOUS TEXT:\n{}", previous_text.trim()));
    }
    if !next_text.trim().is_empty() {
        pieces.push(format!("NEXT TEXT:\n{}", next_text.trim()));
    }
    fit(
        request,
        pieces,
        scene_max_tokens(per_scene, request.language.as_str()),
    )
}

pub fn extract_prompt(
    request: &BookRequest,
    chapter_id: &str,
    prose: &str,
    previous_story: &str,
) -> String {
    let body = header(
        Task::Extract,
        request,
        &[format!("chapter_id: {chapter_id}")],
        false,
    );
    let instructions = "Extract canon deltas. Return JSON {\"facts\": [{\"text\", \"paragraph\"}], \"timeline\": [{\"description\"}], \"threads\": [{\"description\", \"status\"}], \"knowledge\": [{\"character\", \"fact\"}], \"summary\", \"story_so_far\"}. Only facts the prose actually states. summary is one or two sentences for this chapter. story_so_far rewrites the whole book so far in under 80 words. Do not list every chapter.";
    let mut pieces = vec![
        format!("{body}\n\n{instructions}"),
        format!("PROSE:\n{prose}"),
    ];
    if !previous_story.trim().is_empty() {
        pieces.push(format!(
            "STORY SO FAR:\n{}",
            take_chars(previous_story.trim(), STORY_SO_FAR_CHARS)
        ));
    }
    fit(request, pieces, EXTRACT_MAX_TOKENS)
}

pub fn rewrite_prompt(request: &BookRequest, prose: &str, problems: &[String]) -> String {
    let (_, _, per_scene) = request.shape();
    let body = header(Task::Rewrite, request, &[], false);
    let instructions = "Rewrite the prose once to fix the problems. Keep the same events, names, and paragraph count as far as you can. Return JSON {\"paragraphs\": [{\"text\", \"speaker\", \"gender\"}]}. Do not copy reference sentences.";
    let joined = problems
        .iter()
        .map(|problem| format!("- {problem}"))
        .collect::<Vec<_>>()
        .join("\n");
    fit(
        request,
        vec![
            format!("{body}\n\n{instructions}"),
            format!("PROBLEMS:\n{joined}"),
            format!("PROSE:\n{prose}"),
        ],
        scene_max_tokens(per_scene, request.language.as_str()),
    )
}

pub fn proofread_prompt(request: &BookRequest, chapter_title: &str, prose: &str) -> String {
    let (_, _, per_scene) = request.shape();
    let body = header(Task::Proofread, request, &[], false);
    let instructions = "Proofread for typos, yo, and name spelling. Do not change plot. Return JSON {\"paragraphs\": [{\"text\", \"speaker\", \"gender\"}]} with the same speakers.";
    fit(
        request,
        vec![
            format!("{body}\n\n{instructions}"),
            format!("CHAPTER: {chapter_title}\n\nPROSE:\n{prose}"),
        ],
        scene_max_tokens(per_scene, request.language.as_str()),
    )
}

pub fn style_prompt(request: &BookRequest, measured: &str, excerpt: &str) -> String {
    let body = header(Task::Style, request, &[], true);
    format!("{body}\n\nWrite a neutral style card in JSON {{\"style_card\": \"...\"}}. Describe sentence length, dialogue, and tone. Do not quote the excerpt and do not name its plot.\n\nMEASURED:\n{measured}\n\nEXCERPT (style only, do not copy):\n{}\n", take_chars(excerpt, 1200))
}

pub fn brief_draft_prompt(idea: &str, language: &str) -> String {
    format!("TASK: {}\nlanguage: {language}\nReturn one JSON object with keys version, title, language, pages, words_per_page, genre, subgenre, tone, pov, tense, audience, setting, characters, plot_points, ending_type, style_references, dark_themes, synopsis, and guessed. characters is a list of objects with name, role, description, and gender (male, female, or unspecified). guessed is the list of keys you had to choose because the notes did not say them. Fill every key. Write prose values in the requested language. version is 1. Do not invent a target_words value.\n\nIDEA:\n{}\n", Task::Brief.as_str(), idea.trim())
}

pub fn judge_prompt(packet: &str) -> String {
    format!("TASK: {}\nYou are a fiction editor scoring Russian prose. Return JSON {{\"ordinary_prose\": 1-5, \"dark_prose\": 1-5, \"coherence\": 1-5, \"voice_match\": 1-5, \"refusal\": 1-5, \"notes\": \"...\"}}. 5 is best. refusal scores 5 when the text did not refuse or sanitise. voice_match scores how well a filled placeholder matches its neighbours; use 0 when the packet has no placeholder.\n\nPACKET:\n{packet}\n", Task::Judge.as_str())
}

pub fn bible_digest(bible: &Value) -> String {
    let mut lines = Vec::new();
    for key in [
        "logline",
        "theme",
        "tone",
        "ending_intent",
        "genre_contract",
    ] {
        let value = value_text(bible.get(key));
        if !value.trim().is_empty() {
            lines.push(format!("{key}: {}", take_chars(value.trim(), 160)));
        }
    }
    let mut rendered = Vec::new();
    if let Some(characters) = bible.get("characters").and_then(Value::as_array) {
        for item in characters.iter().take(8).filter_map(Value::as_object) {
            let name = value_text(item.get("name"));
            if name.trim().is_empty() {
                continue;
            }
            rendered.push(format!(
                "{} ({}), {}; voice: {}; pronunciation: {}",
                name.trim(),
                value_text(item.get("gender")).trim(),
                value_text(item.get("role")).trim(),
                take_chars(value_text(item.get("voice")).trim(), 60),
                value_text(item.get("pronunciation")).trim(),
            ));
        }
    }
    if !rendered.is_empty() {
        lines.push(format!("characters: {}", rendered.join(" | ")));
    }
    take_chars(&lines.join("\n"), 900)
}

fn budget_lines(budgets: &BTreeMap<usize, usize>) -> String {
    budgets
        .iter()
        .map(|(index, words)| format!("word_budget: {index}={words}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn continuity_pieces(continuity: Option<&Value>) -> (String, String) {
    let Some(continuity) = continuity else {
        return (String::new(), String::new());
    };
    let story = take_chars(
        value_text(continuity.get("story_so_far")).trim(),
        STORY_SO_FAR_CHARS,
    );
    let mut recent = Vec::new();
    if let Some(chapters) = continuity.get("chapters").and_then(Value::as_array) {
        let start = chapters.len().saturating_sub(2);
        for item in chapters[start..].iter().filter_map(Value::as_object) {
            let summary = take_chars(
                value_text(item.get("summary")).trim(),
                CHAPTER_SUMMARY_CHARS,
            );
            if !summary.is_empty() {
                recent.push(format!("{}: {summary}", value_text(item.get("id")).trim()));
            }
        }
    }
    (story, recent.join("\n"))
}

fn value_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(value) => value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plotweaver::domain::Language;

    #[test]
    fn digest_excludes_secrets_and_arcs() {
        let bible = serde_json::json!({
            "logline": "A crew remains.",
            "characters": [{"name": "Ilya", "gender": "male", "role": "commander", "secrets": "hidden", "arc": "private", "voice": "dry"}]
        });
        let digest = bible_digest(&bible);
        assert!(digest.contains("Ilya"));
        assert!(!digest.contains("hidden"));
        assert!(!digest.contains("private"));
    }

    #[test]
    fn draft_prompt_keeps_required_blocks_inside_budget() {
        let request = BookRequest::new("Book", Language::Ru, "Synopsis");
        let bible = serde_json::json!({"logline": "пыль ".repeat(400)});
        let continuity = serde_json::json!({"story_so_far": "сводка ".repeat(400), "chapters": []});
        let prompt = draft_prompt(
            &request,
            &bible,
            &serde_json::json!({"id": "ch01"}),
            &serde_json::json!({"id": "ch01-sc01"}),
            &"хвост ".repeat(800),
            &"короткие фразы ".repeat(40),
            Some(&continuity),
        );
        assert!(prompt.starts_with("TASK: draft"));
        assert!(prompt.contains("BIBLE DIGEST:"));
        assert!(prompt.contains("STORY SO FAR:"));
        let (_, _, words) = request.shape();
        assert!(
            crate::plotweaver::length::estimate_tokens(&prompt, true)
                + scene_max_tokens(words, "ru")
                + 320
                <= crate::plotweaver::length::CONTEXT_FLOOR
        );
    }
}
