use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The editable prompt name and resolved trigger for one attached Canvas LoRA.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasLoraAlias {
    #[serde(default)]
    pub alias: String,
    #[serde(default)]
    pub trigger: String,
}

impl CanvasLoraAlias {
    pub fn new(alias: impl Into<String>, trigger: impl Into<String>) -> Self {
        Self {
            alias: alias.into(),
            trigger: trigger.into(),
        }
    }
}

/// Read the conventional trigger fields without treating arbitrary safetensors
/// metadata as prompt text. Sidecars cover bundled and signed/merged LoRAs.
pub fn lora_trigger_token(path: impl AsRef<Path>) -> Option<String> {
    let path = path.as_ref();
    let mut documents = Vec::new();
    if path
        .extension()
        .is_some_and(|extension| extension == "safetensors")
    {
        documents.extend(safetensors_metadata(path));
    }
    for sidecar in [
        PathBuf::from(format!("{}.meais-model.json", path.display())),
        path.with_extension("meais-model.json"),
        path.with_extension("lora-manifest.json"),
    ] {
        documents.extend(
            std::fs::read(sidecar)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()),
        );
    }
    documents.iter().find_map(|document| {
        ["trigger_word", "trigger_token"]
            .into_iter()
            .find_map(|key| {
                document
                    .get(key)
                    .or_else(|| {
                        document
                            .get("metadata")
                            .and_then(|metadata| metadata.get(key))
                    })
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|trigger| !trigger.is_empty())
                    .map(str::to_owned)
            })
    })
}

fn safetensors_metadata(path: &Path) -> Option<Value> {
    let mut file = File::open(path).ok()?;
    let mut size = [0u8; 8];
    file.read_exact(&mut size).ok()?;
    let size = u64::from_le_bytes(size);
    if size > 64 * 1024 * 1024 {
        return None;
    }
    let mut header = vec![0; usize::try_from(size).ok()?];
    file.read_exact(&mut header).ok()?;
    serde_json::from_slice::<Value>(&header)
        .ok()?
        .get("__metadata__")
        .cloned()
}

/// Converts a model name into a short, lowercase prompt alias.
///
/// Canvas aliases deliberately use ASCII words so they are easy to type in
/// prompts. Cyrillic names are transliterated before slugging; other scripts
/// use `lora` plus numeric suffixes when necessary.
pub fn default_lora_alias(name: &str, used: &HashSet<String>) -> String {
    let mut slug = String::new();
    let mut in_word = false;
    let name = name.chars().fold(String::new(), |mut slug, character| {
        slug.push_str(&alias_slug_character(character));
        slug
    });
    for character in name.trim().chars() {
        if character.is_ascii_alphanumeric() {
            let character = character.to_ascii_lowercase();
            if !in_word && character.is_ascii_digit() && slug.is_empty() {
                slug.push_str("lora");
            }
            slug.push(character);
            in_word = true;
        } else {
            in_word = false;
            if !slug.is_empty() && !slug.ends_with('-') {
                slug.push('-');
            }
        }
        if slug.trim_end_matches('-').len() >= 24 {
            break;
        }
    }
    let slug = slug.trim_matches('-');
    let base = if slug.is_empty() { "lora" } else { slug };
    let base = &base[..base.floor_char_boundary(24)];
    let base = base.trim_end_matches('-');
    let base = if base.is_empty() { "lora" } else { base };
    if !used.contains(base) {
        return base.to_owned();
    }
    (2u32..)
        .map(|suffix| format!("{base}{suffix}"))
        .find(|candidate| !used.contains(candidate))
        .expect("the unbounded alias suffix space cannot be exhausted")
}

fn alias_slug_character(character: char) -> String {
    if character.is_ascii_alphanumeric() {
        return character.to_string();
    }
    let transliterated = match character {
        'а' | 'А' => "a",
        'б' | 'Б' => "b",
        'в' | 'В' => "v",
        'г' | 'Г' => "g",
        'д' | 'Д' => "d",
        'е' | 'Е' => "e",
        'ё' | 'Ё' => "yo",
        'ж' | 'Ж' => "zh",
        'з' | 'З' => "z",
        'и' | 'И' => "i",
        'й' | 'Й' => "y",
        'к' | 'К' => "k",
        'л' | 'Л' => "l",
        'м' | 'М' => "m",
        'н' | 'Н' => "n",
        'о' | 'О' => "o",
        'п' | 'П' => "p",
        'р' | 'Р' => "r",
        'с' | 'С' => "s",
        'т' | 'Т' => "t",
        'у' | 'У' => "u",
        'ф' | 'Ф' => "f",
        'х' | 'Х' => "kh",
        'ц' | 'Ц' => "ts",
        'ч' | 'Ч' => "ch",
        'ш' | 'Ш' => "sh",
        'щ' | 'Щ' => "shch",
        'ы' | 'Ы' => "y",
        'э' | 'Э' => "e",
        'ю' | 'Ю' => "yu",
        'я' | 'Я' => "ya",
        'ъ' | 'Ъ' | 'ь' | 'Ь' | '\'' => "",
        _ => return character.to_string(),
    };
    transliterated.to_owned()
}

/// Local UI state. Keys are stable LoRA paths/manifest ids, not display names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CanvasLoraAliasState {
    entries: Vec<(String, String)>,
}

impl CanvasLoraAliasState {
    pub fn alias_for(&mut self, key: &str, name: &str) -> String {
        let used: HashSet<String> = self
            .entries
            .iter()
            .map(|(_, alias)| alias.clone())
            .collect();
        if let Some((_, alias)) = self
            .entries
            .iter_mut()
            .find(|(entry_key, _)| entry_key == key)
        {
            if alias.trim().is_empty() {
                *alias = default_lora_alias(name, &used);
            }
            return alias.clone();
        }
        let alias = default_lora_alias(name, &used);
        self.entries.push((key.to_owned(), alias.clone()));
        alias
    }

    pub fn set_alias(&mut self, key: &str, alias: &str) {
        let alias = normalize_edited_alias(alias);
        if let Some((_, current)) = self
            .entries
            .iter_mut()
            .find(|(entry_key, _)| entry_key == key)
        {
            *current = alias;
        } else {
            self.entries.push((key.to_owned(), alias));
        }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|(entry_key, _)| entry_key == key)
            .map(|(_, alias)| alias.as_str())
    }

    pub fn retain(&mut self, keys: &HashSet<String>) {
        self.entries.retain(|(key, _)| keys.contains(key));
    }

    /// Disambiguates edits and resets transient empty fields to stable names.
    pub fn reconcile(&mut self, attachments: &[(String, String)]) {
        self.retain(&attachments.iter().map(|(key, _)| key.clone()).collect());
        let old = attachments
            .iter()
            .map(|(key, name)| {
                (
                    key.clone(),
                    self.get(key).unwrap_or("").to_owned(),
                    name.clone(),
                )
            })
            .collect::<Vec<_>>();
        self.entries.clear();
        for (key, previous, name) in old {
            let used = self
                .entries
                .iter()
                .map(|(_, alias): &(String, String)| alias.clone())
                .collect();
            let edited = normalize_edited_alias(&previous);
            let alias = if edited.is_empty() {
                default_lora_alias(&name, &used)
            } else if used.contains(&edited) {
                default_lora_alias(&edited, &used)
            } else {
                edited
            };
            self.entries.push((key, alias));
        }
    }
}

fn normalize_edited_alias(alias: &str) -> String {
    let alias = alias.trim().trim_start_matches('@');
    let mut normalized = String::new();
    for character in alias.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '_' | '-') {
            normalized.push(character.to_ascii_lowercase());
        } else if character.is_whitespace() || matches!(character, '.' | '/' | '\\') {
            normalized.push('-');
        }
    }
    normalized.trim_matches('-').chars().take(24).collect()
}

/// Expands whole-word `@aliases`, never the domain part of an email address.
/// Empty aliases/triggers are ignored. Existing triggers suppress their alias,
/// preventing duplicate trigger phrases.
pub fn expand_lora_aliases(prompt: &str, aliases: &[CanvasLoraAlias]) -> String {
    let mut replacements = aliases
        .iter()
        .filter_map(|entry| {
            let alias = entry.alias.trim().trim_start_matches('@');
            let trigger = entry.trigger.trim();
            (!alias.is_empty() && !trigger.is_empty())
                .then_some((alias.to_owned(), trigger.to_owned()))
        })
        .collect::<Vec<_>>();
    replacements.sort_by_key(|(alias, _)| std::cmp::Reverse(alias.len()));
    let mut expanded = String::with_capacity(prompt.len());
    let mut inserted_triggers = HashSet::new();
    let mut removed_alias = false;
    let mut cursor = 0;
    while let Some(relative) = prompt[cursor..].find('@') {
        let at = cursor + relative;
        expanded.push_str(&prompt[cursor..at]);
        let previous = prompt[..at].chars().next_back();
        if previous.is_some_and(is_email_local_character) {
            expanded.push('@');
            cursor = at + 1;
            continue;
        }
        let suffix = &prompt[at + 1..];
        let matched = replacements.iter().find(|(alias, _)| {
            suffix
                .get(..alias.len())
                .is_some_and(|candidate| candidate.eq_ignore_ascii_case(alias))
                && suffix[alias.len()..]
                    .chars()
                    .next()
                    .is_none_or(|next| !is_alias_word(next))
        });
        if let Some((alias, trigger)) = matched {
            let after_alias = at + 1 + alias.len();
            if contains_word_case_insensitive(prompt, trigger)
                || inserted_triggers.contains(&trigger.to_lowercase())
            {
                cursor = after_alias + removed_alias_spacing(&mut expanded, &prompt[after_alias..]);
                removed_alias = true;
            } else {
                expanded.push_str(trigger);
                inserted_triggers.insert(trigger.to_lowercase());
                cursor = after_alias;
            }
        } else {
            expanded.push('@');
            cursor = at + 1;
        }
    }
    expanded.push_str(&prompt[cursor..]);
    if removed_alias {
        expanded.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        expanded
    }
}

/// Remove one side of duplicate punctuation and trim around a removed alias.
fn removed_alias_spacing(left: &mut String, right: &str) -> usize {
    let trimmed = left.trim_end();
    if trimmed.ends_with('(') && right.starts_with(')') {
        left.truncate(trimmed[..trimmed.len() - 1].trim_end().len());
        let after_paren = &right[1..];
        return 1 + after_paren.len() - after_paren.trim_start().len();
    }
    if trimmed.ends_with(',') && right.starts_with(',') {
        left.truncate(trimmed.trim_end_matches(',').len());
    }
    left.truncate(left.trim_end().len());
    if left.is_empty() && right.starts_with(',') {
        let after_comma = &right[1..];
        1 + after_comma.len() - after_comma.trim_start().len()
    } else {
        0
    }
}

fn is_alias_word(character: char) -> bool {
    character.is_alphanumeric() || matches!(character, '_' | '-')
}

fn is_email_local_character(character: char) -> bool {
    character.is_alphanumeric() || matches!(character, '.' | '_' | '%' | '+' | '-')
}

fn contains_word_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let folded_haystack = haystack.to_lowercase();
    let folded_needle = needle.to_lowercase();
    folded_haystack
        .match_indices(&folded_needle)
        .any(|(index, matched)| {
            let before = folded_haystack[..index].chars().next_back();
            let after = folded_haystack[index + matched.len()..].chars().next();
            before.is_none_or(|character| !is_alias_word(character))
                && after.is_none_or(|character| !is_alias_word(character))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(names: &[&str]) -> Vec<String> {
        let mut used = HashSet::new();
        names
            .iter()
            .map(|name| {
                let alias = default_lora_alias(name, &used);
                used.insert(alias.clone());
                alias
            })
            .collect()
    }

    #[test]
    fn trigger_metadata_is_optional_and_sidecar_aware() {
        assert_eq!(super::lora_trigger_token("not-installed.safetensors"), None);
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("anna.safetensors");
        std::fs::write(&path, []).expect("placeholder model");
        std::fs::write(
            path.with_extension("meais-model.json"),
            br#"{"metadata":{"trigger_word":"ann4"}}"#,
        )
        .expect("trigger sidecar");
        assert_eq!(super::lora_trigger_token(path).as_deref(), Some("ann4"));
    }

    #[test]
    fn generates_clean_aliases_and_disambiguates_collisions() {
        assert_eq!(
            names(&["Anna", "anna", "ANNA", "Maraquia Style"]),
            ["anna", "anna2", "anna3", "maraquia-style"]
        );
        assert_eq!(
            default_lora_alias("4 Anna / Portrait", &HashSet::new()),
            "lora4-anna-portrait"
        );
    }

    #[test]
    fn transliterates_cyrillic_names_for_default_aliases() {
        assert_eq!(names(&["Анна", "Маракия"]), ["anna", "marakiya"]);
    }

    #[test]
    fn alias_state_tracks_attachment_ids_and_reconciles_edits() {
        let mut state = CanvasLoraAliasState::default();
        assert_eq!(state.alias_for("a", "Anna"), "anna");
        assert_eq!(state.alias_for("b", "Anna"), "anna2");
        state.set_alias("a", " @Hero portrait ");
        state.reconcile(&[
            ("a".into(), "Anna".into()),
            ("b".into(), "Anna".into()),
            ("c".into(), "Hero Portrait".into()),
        ]);
        assert_eq!(state.get("a"), Some("hero-portrait"));
        assert_eq!(state.get("b"), Some("anna2"));
        assert_eq!(state.get("c"), Some("hero-portrait2"));
        state.set_alias("c", "");
        state.reconcile(&[("c".into(), "Маракия".into())]);
        assert_eq!(state.get("c"), Some("marakiya"));
    }

    #[test]
    fn expands_multiple_loras_in_english_and_russian() {
        let aliases = [
            CanvasLoraAlias::new("anna", "ann4"),
            CanvasLoraAlias::new("maraquia", "maraquia_style"),
        ];
        assert_eq!(
            expand_lora_aliases("@Anna in Moscow, @MARAQUIA lighting", &aliases),
            "ann4 in Moscow, maraquia_style lighting"
        );
        assert_eq!(
            expand_lora_aliases("Портрет @anna, свет @maraquia, лицо крупно", &aliases),
            "Портрет ann4, свет maraquia_style, лицо крупно"
        );
    }

    #[test]
    fn preserves_emails_unknown_aliases_and_existing_triggers() {
        let aliases = [
            CanvasLoraAlias::new("anna", "ann4"),
            CanvasLoraAlias::new("maraquia", "maraquia style"),
            CanvasLoraAlias::new("empty", ""),
        ];
        assert_eq!(
            expand_lora_aliases("me@anna.com or @anna", &aliases),
            "me@anna.com or ann4"
        );
        assert_eq!(
            expand_lora_aliases("ann4, @anna, me@anna.com", &aliases),
            "ann4, me@anna.com"
        );
        assert_eq!(
            expand_lora_aliases("@maraquia portrait", &aliases),
            "maraquia style portrait"
        );
        assert_eq!(
            expand_lora_aliases("@maraquia2 portrait", &aliases),
            "@maraquia2 portrait"
        );
        assert_eq!(
            expand_lora_aliases("@unknown @empty", &aliases),
            "@unknown @empty"
        );
    }

    #[test]
    fn repeated_aliases_are_removed() {
        assert_eq!(
            expand_lora_aliases("@anna or @ANNA", &[CanvasLoraAlias::new("anna", "ann4")]),
            "ann4 or"
        );
    }

    #[test]
    fn alias_boundaries_do_not_damage_words() {
        let aliases = [CanvasLoraAlias::new("an", "trigger")];
        assert_eq!(
            expand_lora_aliases("@an @anna @an2 (@AN), x@an", &aliases),
            "trigger @anna @an2, x@an"
        );
    }
}
