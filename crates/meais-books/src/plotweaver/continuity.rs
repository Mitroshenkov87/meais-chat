use std::collections::{BTreeMap, HashSet};

use chrono::{DateTime, Utc};
use meais_chat_engine::client::{ChatRequestMessage, ChatRole, LocalChatClient};
use meais_chat_engine::config::{SamplingParams, SamplingPreset};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::plotweaver::bible::{ContinuityFact, PlotProject};
use crate::plotweaver::workflow::ChapterDraft;
use crate::{BooksError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuitySeverity {
    Info,
    Warning,
    Error,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuityIssueKind {
    TimelineOrder,
    DuplicateTimelineOrder,
    MissingCharacter,
    MissingLocation,
    MissingTimelineEvent,
    FactConflict,
    CharacterAppearance,
    DraftOrder,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuityIssue {
    pub id: Uuid,
    pub severity: ContinuitySeverity,
    pub kind: ContinuityIssueKind,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapter_id: Option<Uuid>,
    #[serde(default)]
    pub entity_ids: Vec<Uuid>,
    #[serde(default)]
    pub evidence: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

impl ContinuityIssue {
    pub fn new(
        severity: ContinuitySeverity,
        kind: ContinuityIssueKind,
        message: impl Into<String>,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            severity,
            kind,
            message: message.into(),
            chapter_id: None,
            entity_ids: Vec::new(),
            evidence: String::new(),
            suggestion: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuityReport {
    pub project_id: Uuid,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapter_id: Option<Uuid>,
    pub checked_at: DateTime<Utc>,
    pub issues: Vec<ContinuityIssue>,
    pub checked_by: Vec<String>,
}

impl ContinuityReport {
    pub fn new(project_id: Uuid) -> Self {
        Self {
            project_id,
            chapter_id: None,
            checked_at: Utc::now(),
            issues: Vec::new(),
            checked_by: vec!["deterministic".into()],
        }
    }

    pub fn is_consistent(&self) -> bool {
        !self.issues.iter().any(|issue| {
            matches!(
                issue.severity,
                ContinuitySeverity::Error | ContinuitySeverity::Critical
            )
        })
    }

    pub fn severity_counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for issue in &self.issues {
            let name = match issue.severity {
                ContinuitySeverity::Info => "info",
                ContinuitySeverity::Warning => "warning",
                ContinuitySeverity::Error => "error",
                ContinuitySeverity::Critical => "critical",
            };
            *counts.entry(name).or_insert(0) += 1;
        }
        counts
    }

    pub fn sort(&mut self) {
        self.issues.sort_by(|left, right| {
            right
                .severity
                .cmp(&left.severity)
                .then_with(|| left.message.cmp(&right.message))
        });
    }
}

#[derive(Debug, Clone, Default)]
pub struct ContinuityChecker;

impl ContinuityChecker {
    pub fn check_project(&self, project: &PlotProject) -> ContinuityReport {
        let mut report = ContinuityReport::new(project.id);
        check_timeline(project, &mut report);
        check_facts(project, &mut report);
        check_scenes(project, &mut report);
        check_draft_order(project, &mut report);
        report.sort();
        report
    }

    pub async fn check_with_llm(
        &self,
        client: &LocalChatClient,
        project: &PlotProject,
        draft: &ChapterDraft,
    ) -> Result<ContinuityReport> {
        let mut report = self.check_project(project);
        report.chapter_id = Some(draft.id);
        let messages = build_continuity_prompt(project, draft);
        let response = client
            .complete_chat(
                messages,
                SamplingParams::for_preset(SamplingPreset::Precise),
            )
            .await?;
        let content = response.content().ok_or_else(|| {
            BooksError::InvalidState("the continuity model returned no content".into())
        })?;
        let parsed: LlmContinuityResponse = serde_json::from_str(strip_code_fence(content.trim()))?;
        for issue in parsed.issues {
            if issue.message.trim().is_empty() {
                continue;
            }
            let mut issue = ContinuityIssue {
                id: Uuid::new_v4(),
                severity: issue.severity,
                kind: issue.kind,
                message: issue.message,
                chapter_id: Some(draft.id),
                entity_ids: issue.entity_ids,
                evidence: issue.evidence,
                suggestion: issue.suggestion,
            };
            if issue.evidence.is_empty() {
                issue.evidence = "Reported by local model review".into();
            }
            report.issues.push(issue);
        }
        report.checked_by.push(client.model_id().into());
        report.issues.sort_by(|left, right| {
            right
                .severity
                .cmp(&left.severity)
                .then_with(|| left.message.cmp(&right.message))
        });
        Ok(report)
    }
}

fn check_timeline(project: &PlotProject, report: &mut ContinuityReport) {
    let character_names: HashSet<Uuid> = project
        .bible
        .characters
        .iter()
        .map(|character| character.id)
        .collect();
    let world_ids: HashSet<Uuid> = project.bible.world.iter().map(|entry| entry.id).collect();
    let mut events = project.bible.ordered_timeline();
    events.sort_by_key(|event| event.order);

    for pair in events.windows(2) {
        if pair[0].order == pair[1].order {
            let mut issue = ContinuityIssue::new(
                ContinuitySeverity::Warning,
                ContinuityIssueKind::DuplicateTimelineOrder,
                format!(
                    "Timeline events `{}` and `{}` share order {}",
                    pair[0].title, pair[1].title, pair[0].order
                ),
            );
            issue.entity_ids = vec![pair[0].id, pair[1].id];
            issue.suggestion = Some(
                "Assign unique ordering values or record an explicit simultaneous-events rule."
                    .into(),
            );
            report.issues.push(issue);
        }
        if let (Some(previous_day), Some(next_day)) = (pair[0].story_day, pair[1].story_day) {
            if next_day < previous_day {
                let mut issue = ContinuityIssue::new(
                    ContinuitySeverity::Error,
                    ContinuityIssueKind::TimelineOrder,
                    format!("Timeline order moves from story day {previous_day} to {next_day}"),
                );
                issue.entity_ids = vec![pair[0].id, pair[1].id];
                issue.evidence = format!("{} precedes {}", pair[0].title, pair[1].title);
                report.issues.push(issue);
            }
        }
    }

    for event in &project.bible.timeline {
        for character_id in &event.character_ids {
            if !character_names.contains(character_id) {
                let mut issue = ContinuityIssue::new(
                    ContinuitySeverity::Error,
                    ContinuityIssueKind::MissingCharacter,
                    format!(
                        "Timeline event `{}` references missing character {character_id}",
                        event.title
                    ),
                );
                issue.entity_ids = vec![event.id, *character_id];
                report.issues.push(issue);
                continue;
            }
            if let Some(character) = project.bible.character(*character_id) {
                if character
                    .first_appearance_order
                    .is_some_and(|first| event.order < first)
                {
                    let mut issue = ContinuityIssue::new(
                        ContinuitySeverity::Error,
                        ContinuityIssueKind::CharacterAppearance,
                        format!(
                            "Character `{}` appears before the recorded first appearance",
                            character.name
                        ),
                    );
                    issue.entity_ids = vec![event.id, character.id];
                    issue.evidence = format!("Event order: {}", event.order);
                    report.issues.push(issue);
                }
            }
        }
        if event
            .location_id
            .is_some_and(|location_id| !world_ids.contains(&location_id))
        {
            let mut issue = ContinuityIssue::new(
                ContinuitySeverity::Error,
                ContinuityIssueKind::MissingLocation,
                format!(
                    "Timeline event `{}` references a missing location",
                    event.title
                ),
            );
            issue.entity_ids.push(event.id);
            if let Some(location_id) = event.location_id {
                issue.entity_ids.push(location_id);
            }
            report.issues.push(issue);
        }
    }
}

fn check_facts(project: &PlotProject, report: &mut ContinuityReport) {
    for (index, left) in project.bible.facts.iter().enumerate() {
        for right in project.bible.facts.iter().skip(index + 1) {
            if !left.authoritative
                || !right.authoritative
                || !same_fact_subject(left, right)
                || left.value.trim().eq_ignore_ascii_case(right.value.trim())
                || !fact_ranges_overlap(left, right)
            {
                continue;
            }
            let mut issue = ContinuityIssue::new(
                ContinuitySeverity::Error,
                ContinuityIssueKind::FactConflict,
                format!(
                    "Conflicting authoritative facts for {} {}: `{}` and `{}`",
                    left.subject, left.predicate, left.value, right.value
                ),
            );
            issue.entity_ids = vec![left.id, right.id];
            issue.evidence = format!(
                "Validity ranges: {}..{} and {}..{}",
                format_bound(left.valid_from_order),
                format_bound(left.valid_to_order),
                format_bound(right.valid_from_order),
                format_bound(right.valid_to_order)
            );
            issue.suggestion = Some(
                "Make validity ranges disjoint or mark the superseded fact as non-authoritative."
                    .into(),
            );
            report.issues.push(issue);
        }
    }
}

fn check_scenes(project: &PlotProject, report: &mut ContinuityReport) {
    for scene in &project.scenes {
        if scene
            .pov_character_id
            .is_some_and(|id| project.bible.character(id).is_none())
        {
            let mut issue = ContinuityIssue::new(
                ContinuitySeverity::Error,
                ContinuityIssueKind::MissingCharacter,
                format!(
                    "Scene `{}` references a missing point-of-view character",
                    scene.title
                ),
            );
            issue.entity_ids.push(scene.id);
            if let Some(id) = scene.pov_character_id {
                issue.entity_ids.push(id);
            }
            report.issues.push(issue);
        }
        if scene
            .location_id
            .is_some_and(|id| project.bible.world_entry(id).is_none())
        {
            let mut issue = ContinuityIssue::new(
                ContinuitySeverity::Error,
                ContinuityIssueKind::MissingLocation,
                format!("Scene `{}` references a missing location", scene.title),
            );
            issue.entity_ids.push(scene.id);
            report.issues.push(issue);
        }
        if scene
            .timeline_event_id
            .is_some_and(|id| project.bible.timeline_event(id).is_none())
        {
            let mut issue = ContinuityIssue::new(
                ContinuitySeverity::Error,
                ContinuityIssueKind::MissingTimelineEvent,
                format!(
                    "Scene `{}` references a missing timeline event",
                    scene.title
                ),
            );
            issue.entity_ids.push(scene.id);
            report.issues.push(issue);
        }
    }
}

fn check_draft_order(project: &PlotProject, report: &mut ContinuityReport) {
    let mut drafts: Vec<_> = project.drafts.iter().collect();
    drafts.sort_by_key(|draft| draft.order);
    for pair in drafts.windows(2) {
        if let (Some(previous), Some(next)) = (pair[0].timeline_order, pair[1].timeline_order) {
            if next < previous {
                let mut issue = ContinuityIssue::new(
                    ContinuitySeverity::Error,
                    ContinuityIssueKind::DraftOrder,
                    format!(
                        "Chapter `{}` moves backward in story time after `{}`",
                        pair[1].title, pair[0].title
                    ),
                );
                issue.chapter_id = Some(pair[1].id);
                issue.entity_ids = vec![pair[0].id, pair[1].id];
                issue.evidence = format!("Timeline orders: {previous}, {next}");
                report.issues.push(issue);
            }
        }
    }
}

fn same_fact_subject(left: &ContinuityFact, right: &ContinuityFact) -> bool {
    left.subject
        .trim()
        .eq_ignore_ascii_case(right.subject.trim())
        && left
            .predicate
            .trim()
            .eq_ignore_ascii_case(right.predicate.trim())
}

fn fact_ranges_overlap(left: &ContinuityFact, right: &ContinuityFact) -> bool {
    let left_from = left.valid_from_order.unwrap_or(i64::MIN);
    let left_to = left.valid_to_order.unwrap_or(i64::MAX);
    let right_from = right.valid_from_order.unwrap_or(i64::MIN);
    let right_to = right.valid_to_order.unwrap_or(i64::MAX);
    left_from <= right_to && right_from <= left_to
}

fn format_bound(bound: Option<i64>) -> String {
    bound
        .map(|value| value.to_string())
        .unwrap_or_else(|| "unbounded".into())
}

pub fn build_continuity_prompt(
    project: &PlotProject,
    draft: &ChapterDraft,
) -> Vec<ChatRequestMessage> {
    vec![
        ChatRequestMessage::new(
            ChatRole::System,
            "You are a continuity editor. Compare the chapter with the story bible and timeline. Report only concrete inconsistencies. Return only JSON with an `issues` array. Each issue must have severity (`info`, `warning`, `error`, or `critical`), kind (`timeline_order`, `duplicate_timeline_order`, `missing_character`, `missing_location`, `missing_timeline_event`, `fact_conflict`, `character_appearance`, `draft_order`, or `other`), message, entity_ids, evidence, and suggestion. Use an empty entity_ids array when no ID applies. Do not rewrite the chapter.",
        ),
        ChatRequestMessage::new(
            ChatRole::User,
            format!(
                "Story language: {}\nStory bible:\n{}\n\nChapter title: {}\nChapter timeline order: {:?}\nChapter text:\n{}",
                project.language,
                project.bible.summary(),
                draft.title,
                draft.timeline_order,
                draft.content
            ),
        ),
    ]
}

#[derive(Debug, Deserialize)]
struct LlmContinuityResponse {
    #[serde(default)]
    issues: Vec<LlmContinuityIssue>,
}

#[derive(Debug, Deserialize)]
struct LlmContinuityIssue {
    severity: ContinuitySeverity,
    #[serde(default = "default_issue_kind")]
    kind: ContinuityIssueKind,
    message: String,
    #[serde(default)]
    entity_ids: Vec<Uuid>,
    #[serde(default)]
    evidence: String,
    #[serde(default)]
    suggestion: Option<String>,
}

fn default_issue_kind() -> ContinuityIssueKind {
    ContinuityIssueKind::Other
}

fn strip_code_fence(content: &str) -> &str {
    let Some(rest) = content.strip_prefix("```") else {
        return content;
    };
    let rest = rest.strip_prefix("json").unwrap_or(rest).trim_start();
    rest.strip_suffix("```").unwrap_or(rest).trim_end()
}
