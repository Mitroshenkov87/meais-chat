use chrono::{DateTime, Utc};
use meais_chat_engine::client::{ChatCompletionResponse, ChatRequestMessage, ChatRole, LocalChatClient};
use meais_chat_engine::config::{
    SamplingParams, SamplingPreset, DEFAULT_MODEL_ID,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::plotweaver::bible::{PlotProject, StoryBible};
use crate::{BooksError, Result};

pub const PLOTWEAVER_MODEL_ID: &str = DEFAULT_MODEL_ID;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutlineNode {
    pub id: Uuid,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<Uuid>,
    pub title: String,
    pub summary: String,
    pub order: usize,
    #[serde(default)]
    pub scene_ids: Vec<Uuid>,
}

impl OutlineNode {
    pub fn new(title: impl Into<String>, summary: impl Into<String>, order: usize) -> Self {
        Self {
            id: Uuid::new_v4(),
            parent_id: None,
            title: title.into(),
            summary: summary.into(),
            order,
            scene_ids: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneCard {
    pub id: Uuid,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline_id: Option<Uuid>,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pov_character_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline_event_id: Option<Uuid>,
    pub setting: String,
    pub goal: String,
    pub conflict: String,
    pub outcome: String,
    pub order: usize,
}

impl SceneCard {
    pub fn new(title: impl Into<String>, order: usize) -> Self {
        Self {
            id: Uuid::new_v4(),
            outline_id: None,
            title: title.into(),
            pov_character_id: None,
            location_id: None,
            timeline_event_id: None,
            setting: String::new(),
            goal: String::new(),
            conflict: String::new(),
            outcome: String::new(),
            order,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChapterDraft {
    pub id: Uuid,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub scene_ids: Vec<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline_order: Option<i64>,
    pub order: usize,
    pub version: u32,
    pub updated_at: DateTime<Utc>,
}

impl ChapterDraft {
    pub fn new(title: impl Into<String>, content: impl Into<String>, order: usize) -> Self {
        Self {
            id: Uuid::new_v4(),
            title: title.into(),
            content: content.into(),
            scene_ids: Vec::new(),
            timeline_order: None,
            order,
            version: 1,
            updated_at: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionEntry {
    pub id: Uuid,
    pub chapter_id: Uuid,
    pub previous_version: u32,
    pub new_version: u32,
    pub previous_content: String,
    pub new_content: String,
    pub instruction: String,
    pub model_id: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub struct DraftingEngine {
    client: LocalChatClient,
    sampling: SamplingParams,
}

impl DraftingEngine {
    pub fn new(client: LocalChatClient) -> Self {
        Self {
            client,
            sampling: SamplingParams::for_preset(SamplingPreset::Drafting),
        }
    }

    pub fn for_local_default(base_url: impl Into<String>) -> Self {
        Self::new(LocalChatClient::new(base_url, PLOTWEAVER_MODEL_ID))
    }

    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn client(&self) -> &LocalChatClient {
        &self.client
    }

    pub async fn generate_outline(
        &self,
        project: &PlotProject,
        desired_chapters: usize,
    ) -> Result<String> {
        let messages = build_outline_prompt(project, desired_chapters);
        self.complete(messages).await
    }

    pub async fn expand_scene(
        &self,
        project: &PlotProject,
        scene: &SceneCard,
    ) -> Result<ChapterDraft> {
        let messages = build_scene_expansion_prompt(project, scene);
        let content = self.complete(messages).await?;
        let mut draft = ChapterDraft::new(scene.title.clone(), content, scene.order);
        draft.scene_ids.push(scene.id);
        draft.timeline_order = scene
            .timeline_event_id
            .and_then(|id| project.bible.timeline_event(id))
            .map(|event| event.order);
        Ok(draft)
    }

    pub async fn rewrite_chapter(
        &self,
        project: &PlotProject,
        draft: &ChapterDraft,
        instruction: &str,
    ) -> Result<(ChapterDraft, RevisionEntry)> {
        if instruction.trim().is_empty() {
            return Err(BooksError::invalid_input(
                "revision instruction",
                "the instruction must not be empty",
            ));
        }
        let messages = build_rewrite_prompt(project, draft, instruction);
        let content = self.complete(messages).await?;
        let mut revised = draft.clone();
        revised.content = content.clone();
        revised.version = draft.version.saturating_add(1);
        revised.updated_at = Utc::now();
        let revision = RevisionEntry {
            id: Uuid::new_v4(),
            chapter_id: draft.id,
            previous_version: draft.version,
            new_version: revised.version,
            previous_content: draft.content.clone(),
            new_content: content,
            instruction: instruction.into(),
            model_id: self.client.model_id().into(),
            created_at: Utc::now(),
        };
        Ok((revised, revision))
    }

    async fn complete(&self, messages: Vec<ChatRequestMessage>) -> Result<String> {
        let response: ChatCompletionResponse = self
            .client
            .complete_chat(messages, self.sampling.clone())
            .await?;
        let content = response
            .content()
            .map(str::trim)
            .filter(|content| !content.is_empty())
            .ok_or_else(|| {
                BooksError::InvalidState("the local drafting model returned no content".into())
            })?;
        Ok(content.to_owned())
    }
}

pub fn build_outline_prompt(
    project: &PlotProject,
    desired_chapters: usize,
) -> Vec<ChatRequestMessage> {
    let chapters = desired_chapters.max(1);
    vec![
        ChatRequestMessage::new(
            ChatRole::System,
            format!(
                "You are the Plotweaver outlining assistant. Write in {}. Produce a structured outline with exactly {} numbered chapters. Each chapter needs a title, purpose, major turns, participating characters, and timeline position. Preserve established facts and leave room for later drafting.",
                project.language, chapters
            ),
        ),
        ChatRequestMessage::new(
            ChatRole::User,
            format!(
                "Title: {}\nGenre: {}\nPremise: {}\n\nStory bible:\n{}",
                project.title,
                project.genre,
                project.premise,
                project.bible.summary()
            ),
        ),
    ]
}

pub fn build_scene_expansion_prompt(
    project: &PlotProject,
    scene: &SceneCard,
) -> Vec<ChatRequestMessage> {
    let point_of_view = scene
        .pov_character_id
        .and_then(|id| project.bible.character(id))
        .map(|character| character.name.as_str())
        .unwrap_or("Not specified");
    let timeline = scene
        .timeline_event_id
        .and_then(|id| project.bible.timeline_event(id))
        .map(|event| format!("{} (order {})", event.title, event.order))
        .unwrap_or_else(|| "Not specified".into());
    vec![
        ChatRequestMessage::new(
            ChatRole::System,
            format!(
                "You are the Plotweaver scene writer. Write polished fiction in {}. Expand the scene card into complete prose with concrete action, sensory detail, and natural dialogue. Follow the story bible exactly. Return only the manuscript text without headings or commentary.",
                project.language
            ),
        ),
        ChatRequestMessage::new(
            ChatRole::User,
            format!(
                "Project: {}\nPremise: {}\nScene: {}\nPoint of view: {}\nTimeline: {}\nSetting: {}\nGoal: {}\nConflict: {}\nOutcome: {}\n\nStory bible:\n{}",
                project.title,
                project.premise,
                scene.title,
                point_of_view,
                timeline,
                scene.setting,
                scene.goal,
                scene.conflict,
                scene.outcome,
                project.bible.summary()
            ),
        ),
    ]
}

pub fn build_rewrite_prompt(
    project: &PlotProject,
    draft: &ChapterDraft,
    instruction: &str,
) -> Vec<ChatRequestMessage> {
    vec![
        ChatRequestMessage::new(
            ChatRole::System,
            format!(
                "You are the Plotweaver revision editor. Rewrite the supplied chapter in {} according to the instruction while preserving its established events and all story-bible facts unless the instruction explicitly changes them. Return only the complete revised chapter without commentary.",
                project.language
            ),
        ),
        ChatRequestMessage::new(
            ChatRole::User,
            format!(
                "Project: {}\nRevision instruction: {}\n\nStory bible:\n{}\n\nChapter: {}\n\n{}",
                project.title,
                instruction,
                project.bible.summary(),
                draft.title,
                draft.content
            ),
        ),
    ]
}

pub fn bible_context(bible: &StoryBible) -> String {
    bible.summary()
}
