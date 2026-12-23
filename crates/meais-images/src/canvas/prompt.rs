const EN_SUFFIX: &str = "clean composition, cinematic lighting, rich detail, natural textures, sharp focus, high quality";
const RU_SUFFIX: &str = "выразительная композиция, кинематографичный свет, богатые детали, естественные текстуры, резкий фокус, высокое качество";

pub fn enhance_prompt(prompt: &str, russian: bool) -> String {
    let trimmed = prompt.trim().trim_end_matches('.').trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let suffix = if russian { RU_SUFFIX } else { EN_SUFFIX };
    let marker = suffix.split(',').next().unwrap_or(suffix);
    if trimmed.to_lowercase().contains(&marker.to_lowercase()) {
        return trimmed.to_owned();
    }
    format!("{trimmed}, {suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enhancer_expands_prompt_and_is_idempotent_offline() {
        let enhanced = enhance_prompt("A cat on a windowsill.", false);
        assert!(enhanced.starts_with("A cat on a windowsill,"));
        assert!(enhanced.contains("cinematic lighting"));
        assert_eq!(enhance_prompt(&enhanced, false), enhanced);
        assert_eq!(enhance_prompt("   ", false), "");
        let ru = enhance_prompt("Кот на подоконнике", true);
        assert!(ru.contains("кинематографичный свет"));
    }
}
