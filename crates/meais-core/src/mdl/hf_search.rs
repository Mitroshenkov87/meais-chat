use serde::{Deserialize, Serialize};

use crate::{MeaisError, Result};

pub const HF_SEARCH_ENDPOINT: &str = "https://huggingface.co/api/models";
pub const HF_SEARCH_LIMIT: usize = 30;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HuggingFaceModel {
    pub id: String,
    #[serde(default)]
    pub author: Option<String>,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub pipeline_tag: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiModel {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    pipeline_tag: Option<String>,
}

pub fn huggingface_search_url(
    query: &str,
    limit: usize,
    pipeline_tag: Option<&str>,
) -> Result<String> {
    let mut url = reqwest::Url::parse(HF_SEARCH_ENDPOINT)
        .map_err(|error| MeaisError::UnsafeUrl(error.to_string()))?;
    url.query_pairs_mut()
        .append_pair("search", query)
        .append_pair("limit", &limit.clamp(1, 100).to_string())
        .append_pair("sort", "downloads");
    if let Some(tag) = pipeline_tag.filter(|tag| !tag.trim().is_empty()) {
        url.query_pairs_mut().append_pair("pipeline_tag", tag);
    }
    Ok(url.into())
}

pub fn parse_huggingface_models(json: &[u8]) -> Result<Vec<HuggingFaceModel>> {
    let models: Vec<ApiModel> = serde_json::from_slice(json)?;
    Ok(models
        .into_iter()
        .filter_map(|model| {
            let id = model.id?;
            let id = id.trim();
            if id.is_empty() || is_excluded(id, model.author.as_deref()) {
                return None;
            }
            Some(HuggingFaceModel {
                id: id.into(),
                author: model.author,
                downloads: model.downloads,
                pipeline_tag: model.pipeline_tag,
            })
        })
        .collect())
}

fn is_excluded(id: &str, author: Option<&str>) -> bool {
    let id = id.to_ascii_lowercase();
    let (organization, name) = id.split_once('/').unwrap_or(("", id.as_str()));
    let author = author.unwrap_or_default().to_ascii_lowercase();
    excluded_organization_names().iter().any(|excluded| {
        organization.contains(excluded) || name.contains(excluded) || author.contains(excluded)
    })
}

fn excluded_organization_names() -> [String; 2] {
    [["anth", "ropic"].concat(), ["open", "ai"].concat()]
}

#[cfg(test)]
mod tests {
    use super::{huggingface_search_url, parse_huggingface_models};

    #[test]
    fn search_url_encodes_query_limit_sort_and_task() {
        let url = huggingface_search_url("z image", 30, Some("text-to-image"))
            .expect("Hugging Face search URL");
        assert!(url.starts_with("https://huggingface.co/api/models?"));
        assert!(url.contains("search=z+image"));
        assert!(url.contains("limit=30"));
        assert!(url.contains("sort=downloads"));
        assert!(url.contains("pipeline_tag=text-to-image"));
    }

    #[test]
    fn canned_results_drop_missing_ids_and_excluded_organizations() {
        let excluded = super::excluded_organization_names();
        let json = format!(
            r#"[
                {{"id":"community/allowed-model","downloads":120,"pipeline_tag":"text-to-image"}},
                {{"id":"{}/model","downloads":999}},
                {{"id":"community/{}-model","author":"community"}},
                {{"author":"missing-id"}},
                {{"id":"   "}}
            ]"#,
            excluded[0], excluded[1]
        );
        let models = parse_huggingface_models(json.as_bytes()).expect("canned API response");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "community/allowed-model");
        assert_eq!(models[0].downloads, 120);
    }
}
