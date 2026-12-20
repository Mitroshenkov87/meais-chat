use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::plotweaver::domain::BookRequest;
use crate::plotweaver::length::{chapter_word_budgets, chapters_per_outline_call, PLAN_MAX_TOKENS};
use crate::plotweaver::llm_json::{
    complete_json, messages, GenerationRequest, JsonObject, TextGenerator,
};
use crate::plotweaver::prompts::{
    outline_chapters_prompt, outline_parts_prompt, outline_repair_prompt, system_message,
    RepairKind,
};
use crate::Result;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutlinePart {
    pub index: usize,
    pub title: String,
    pub purpose: String,
    pub chapter_start: usize,
    pub chapter_end: usize,
}

impl OutlinePart {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).expect("an outline part is serializable")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutlineChapter {
    pub index: usize,
    pub id: String,
    pub title: String,
    pub purpose: String,
    pub pov: String,
    pub word_budget: usize,
    pub dark_hint: bool,
    pub part_index: usize,
}

impl OutlineChapter {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).expect("an outline chapter is serializable")
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HierarchicalOutline {
    pub parts: Vec<OutlinePart>,
    pub chapters: Vec<OutlineChapter>,
}

impl HierarchicalOutline {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).expect("an outline is serializable")
    }

    pub fn from_value(value: &Value) -> Result<Self> {
        Ok(serde_json::from_value(value.clone())?)
    }
}

pub async fn generate_outline<G: TextGenerator + ?Sized>(
    generator: &G,
    request: &BookRequest,
    bible: &Value,
) -> Result<HierarchicalOutline> {
    let (chapter_count, _, _) = request.shape();
    let budgets = chapter_word_budgets(request.target_words, chapter_count);
    let spans = batch_spans(1, chapter_count, chapters_per_outline_call());
    let parts = resolve_parts(generator, request, bible, &spans, chapter_count).await?;
    let mut rows = Vec::with_capacity(chapter_count);
    for part in &parts {
        for (start, end) in batch_spans(
            part.chapter_start,
            part.chapter_end,
            chapters_per_outline_call(),
        ) {
            let found =
                collect_batch(generator, request, bible, part, start, end, &budgets).await?;
            for index in start..=end {
                if let Some(chapter) = found.get(&index) {
                    rows.push(chapter.clone());
                }
            }
        }
    }
    let total = rows.len();
    for (position, row) in rows.iter_mut().enumerate() {
        row.id = emitted_chapter_id("", position + 1, total);
        row.word_budget = budgets.get(position).copied().unwrap_or(0);
    }
    Ok(HierarchicalOutline {
        parts,
        chapters: rows,
    })
}

async fn complete_outline<G: TextGenerator + ?Sized>(
    generator: &G,
    prompt: String,
) -> Result<JsonObject> {
    complete_json(
        generator,
        GenerationRequest::new(messages(system_message(), prompt), 0.4, PLAN_MAX_TOKENS).json(),
    )
    .await
}

async fn resolve_parts<G: TextGenerator + ?Sized>(
    generator: &G,
    request: &BookRequest,
    bible: &Value,
    spans: &[(usize, usize)],
    chapter_count: usize,
) -> Result<Vec<OutlinePart>> {
    let payload = complete_outline(generator, outline_parts_prompt(request, bible, spans)).await?;
    let mut parts = parts_from_payload(&Value::Object(payload), chapter_count);
    let mut missing = missing_numbers(&covered(&parts), chapter_count);
    if !missing.is_empty() {
        let gap_spans = batch_spans_for(&missing, chapters_per_outline_call());
        let repaired = complete_outline(
            generator,
            outline_repair_prompt(
                request,
                bible,
                RepairKind::Parts,
                missing[0],
                missing[missing.len() - 1],
                &missing,
                &gap_spans,
                None,
                &BTreeMap::new(),
            ),
        )
        .await?;
        parts = merge_parts(
            parts,
            parts_from_payload(&Value::Object(repaired), chapter_count),
            chapter_count,
        );
        missing = missing_numbers(&covered(&parts), chapter_count);
    }
    if !missing.is_empty() {
        parts = merge_parts(parts, synthetic_parts(&missing), chapter_count);
    }
    reindex(parts)
}

async fn collect_batch<G: TextGenerator + ?Sized>(
    generator: &G,
    request: &BookRequest,
    bible: &Value,
    part: &OutlinePart,
    start: usize,
    end: usize,
    budgets: &[usize],
) -> Result<BTreeMap<usize, OutlineChapter>> {
    let budget_map = (start..=end)
        .map(|index| (index, budgets.get(index - 1).copied().unwrap_or(0)))
        .collect::<BTreeMap<_, _>>();
    let part_value = part.to_value();
    let payload = complete_outline(
        generator,
        outline_chapters_prompt(request, bible, &part_value, start, end, &budget_map),
    )
    .await?;
    let mut found = chapters_from_payload(&Value::Object(payload), start, end, request);
    for row in found.values_mut() {
        row.part_index = part.index;
    }
    let mut missing = (start..=end)
        .filter(|index| !found.contains_key(index))
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        let repaired = complete_outline(
            generator,
            outline_repair_prompt(
                request,
                bible,
                RepairKind::Chapters,
                start,
                end,
                &missing,
                &[(start, end)],
                Some(&part_value),
                &budget_map,
            ),
        )
        .await?;
        let extra = chapters_from_payload(&Value::Object(repaired), start, end, request);
        for index in &missing {
            if let Some(mut row) = extra.get(index).cloned() {
                row.part_index = part.index;
                found.insert(*index, row);
            }
        }
        missing.retain(|index| !found.contains_key(index));
    }
    for index in missing {
        found.insert(index, synthetic_chapter(index, request, part));
    }
    Ok(found)
}

pub fn batch_spans(start: usize, end: usize, size: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut cursor = start;
    let step = size.max(1);
    while cursor <= end {
        let batch_end = end.min(cursor + step - 1);
        spans.push((cursor, batch_end));
        cursor = batch_end + 1;
    }
    spans
}

pub fn batch_spans_for(numbers: &[usize], size: usize) -> Vec<(usize, usize)> {
    let ordered = numbers.iter().copied().collect::<BTreeSet<_>>();
    let mut runs = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for number in ordered {
        match run {
            Some((start, previous)) if number == previous + 1 => run = Some((start, number)),
            Some((start, previous)) => {
                runs.push((start, previous));
                run = Some((number, number));
            }
            None => run = Some((number, number)),
        }
    }
    if let Some(run) = run {
        runs.push(run);
    }
    runs.into_iter()
        .flat_map(|(start, end)| batch_spans(start, end, size))
        .collect()
}

pub fn parts_from_payload(payload: &Value, chapter_count: usize) -> Vec<OutlinePart> {
    let mut parts = Vec::new();
    for item in payload
        .get("parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        let (Some(start), Some(end)) = (
            as_usize(item.get("chapter_start")),
            as_usize(item.get("chapter_end")),
        ) else {
            continue;
        };
        let start = start.clamp(1, chapter_count.max(1));
        let end = end.clamp(1, chapter_count.max(1));
        if end < start {
            continue;
        }
        let index = as_usize(item.get("index")).unwrap_or(parts.len() + 1);
        parts.push(OutlinePart {
            index,
            title: nonempty(item.get("title"), &format!("Part {index}")),
            purpose: nonempty(item.get("purpose"), "Advance the story."),
            chapter_start: start,
            chapter_end: end,
        });
    }
    without_overlaps(parts, chapter_count)
}

pub fn without_overlaps(parts: Vec<OutlinePart>, chapter_count: usize) -> Vec<OutlinePart> {
    let mut owner = BTreeMap::new();
    for (position, part) in parts.iter().enumerate() {
        for number in part.chapter_start..=part.chapter_end {
            if (1..=chapter_count).contains(&number) {
                owner.entry(number).or_insert(position);
            }
        }
    }
    let mut resolved = Vec::new();
    for (position, part) in parts.iter().enumerate() {
        let numbers = owner
            .iter()
            .filter(|(_, who)| **who == position)
            .map(|(number, _)| *number)
            .collect::<Vec<_>>();
        for (start, end) in runs(&numbers) {
            resolved.push(OutlinePart {
                chapter_start: start,
                chapter_end: end,
                ..part.clone()
            });
        }
    }
    resolved.sort_by_key(|part| part.chapter_start);
    resolved
}

fn merge_parts(
    mut current: Vec<OutlinePart>,
    extra: Vec<OutlinePart>,
    chapter_count: usize,
) -> Vec<OutlinePart> {
    current.extend(extra);
    without_overlaps(current, chapter_count)
}

fn synthetic_parts(missing: &[usize]) -> Vec<OutlinePart> {
    batch_spans_for(missing, chapters_per_outline_call())
        .into_iter()
        .enumerate()
        .map(|(index, (start, end))| OutlinePart {
            index: index + 1,
            title: format!("Part {start}"),
            purpose: format!("Cover chapters {start} through {end}."),
            chapter_start: start,
            chapter_end: end,
        })
        .collect()
}

fn reindex(mut parts: Vec<OutlinePart>) -> Result<Vec<OutlinePart>> {
    parts.sort_by_key(|part| part.chapter_start);
    for (index, part) in parts.iter_mut().enumerate() {
        part.index = index + 1;
    }
    Ok(parts)
}

fn covered(parts: &[OutlinePart]) -> BTreeSet<usize> {
    parts
        .iter()
        .flat_map(|part| part.chapter_start..=part.chapter_end)
        .collect()
}

fn missing_numbers(covered: &BTreeSet<usize>, chapter_count: usize) -> Vec<usize> {
    (1..=chapter_count)
        .filter(|number| !covered.contains(number))
        .collect()
}

pub fn chapters_from_payload(
    payload: &Value,
    start: usize,
    end: usize,
    request: &BookRequest,
) -> BTreeMap<usize, OutlineChapter> {
    let mut found = BTreeMap::new();
    for item in payload
        .get("chapters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        let Some(index) = chapter_index(item) else {
            continue;
        };
        if index < start || index > end || found.contains_key(&index) {
            continue;
        }
        found.insert(index, clean_chapter(item, index, request));
    }
    found
}

fn clean_chapter(item: &Map<String, Value>, index: usize, request: &BookRequest) -> OutlineChapter {
    OutlineChapter {
        index,
        id: String::new(),
        title: nonempty(item.get("title"), &format!("Chapter {index}")),
        purpose: nonempty(item.get("purpose"), "Carry the story forward."),
        pov: nonempty(item.get("pov"), &request.pov),
        word_budget: 0,
        dark_hint: item
            .get("dark_hint")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        part_index: 0,
    }
}

fn synthetic_chapter(index: usize, request: &BookRequest, part: &OutlinePart) -> OutlineChapter {
    OutlineChapter {
        index,
        id: String::new(),
        title: format!("Chapter {index}"),
        purpose: "Carry the story forward without a jump.".into(),
        pov: request.pov.clone(),
        word_budget: 0,
        dark_hint: false,
        part_index: part.index,
    }
}

fn chapter_index(item: &Map<String, Value>) -> Option<usize> {
    if let Some(index) = as_usize(item.get("index")) {
        return Some(index);
    }
    let raw = value_text(item.get("id")).trim().to_lowercase();
    if let Some(digits) = raw.strip_prefix("ch") {
        if !digits.is_empty() && digits.chars().all(|character| character.is_ascii_digit()) {
            return digits.parse().ok();
        }
    }
    raw.parse().ok()
}

fn as_usize(value: Option<&Value>) -> Option<usize> {
    match value {
        Some(Value::Number(number)) => number
            .as_u64()
            .and_then(|value| usize::try_from(value).ok()),
        Some(Value::String(value)) => value.trim().parse().ok(),
        _ => None,
    }
}

fn nonempty(value: Option<&Value>, default: &str) -> String {
    let text = value_text(value);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        default.into()
    } else {
        trimmed.into()
    }
}

fn value_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(value) => value.to_string(),
    }
}

fn runs(numbers: &[usize]) -> Vec<(usize, usize)> {
    let mut output = Vec::new();
    let mut current: Option<(usize, usize)> = None;
    for number in numbers {
        match current {
            Some((start, previous)) if *number == previous + 1 => current = Some((start, *number)),
            Some(run) => {
                output.push(run);
                current = Some((*number, *number));
            }
            None => current = Some((*number, *number)),
        }
    }
    if let Some(run) = current {
        output.push(run);
    }
    output
}

pub fn emitted_chapter_id(raw: &str, index: usize, count: usize) -> String {
    let cleaned = raw.trim().to_lowercase();
    let valid = !cleaned.is_empty()
        && cleaned.len() <= 64
        && cleaned
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase())
        && cleaned.chars().all(|character| {
            character.is_ascii_lowercase() || character.is_ascii_digit() || character == '_'
        });
    if valid {
        return cleaned;
    }
    let width = if count > 99 { 3 } else { 2 };
    format!("ch{index:0width$}")
}

pub fn normalise_chapter_ids(chapters: &mut [Value]) -> bool {
    let count = chapters.len();
    let mut changed = false;
    for (position, chapter) in chapters.iter_mut().enumerate() {
        if let Some(chapter) = chapter.as_object_mut() {
            let current = value_text(chapter.get("id"));
            let next = emitted_chapter_id(&current, position + 1, count);
            if next != current {
                chapter.insert("id".into(), json!(next));
                changed = true;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_resolution_splits_parts_and_reindexes() {
        let payload = json!({"parts": [
            {"index": 1, "title": "One", "chapter_start": 1, "chapter_end": 4},
            {"index": 2, "title": "Two", "chapter_start": 3, "chapter_end": 5}
        ]});
        let parts = parts_from_payload(&payload, 5);
        assert_eq!(
            parts
                .iter()
                .map(|part| (part.chapter_start, part.chapter_end))
                .collect::<Vec<_>>(),
            vec![(1, 4), (5, 5)]
        );
    }

    #[test]
    fn gap_batches_keep_separate_runs() {
        assert_eq!(
            batch_spans_for(&[1, 2, 5, 6, 7], 2),
            vec![(1, 2), (5, 6), (7, 7)]
        );
    }

    #[test]
    fn numeric_chapter_ids_are_replaced() {
        assert_eq!(emitted_chapter_id("1", 1, 2), "ch01");
        assert_eq!(emitted_chapter_id("", 100, 100), "ch100");
        assert_eq!(emitted_chapter_id("valid_id", 3, 3), "valid_id");
    }
}
