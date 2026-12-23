use std::{fmt, str::FromStr, sync::OnceLock};

use regex::{Captures, Regex};
use serde::{Deserialize, Serialize};

use crate::{DubbingError, Result};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfanityMode {
    #[default]
    Keep,
    Soften,
}

impl fmt::Display for ProfanityMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Keep => "keep",
            Self::Soften => "soften",
        })
    }
}

impl FromStr for ProfanityMode {
    type Err = DubbingError;

    fn from_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "keep" => Ok(Self::Keep),
            "soften" => Ok(Self::Soften),
            _ => Err(DubbingError::invalid_input(
                "profanity mode",
                format!("unknown mode `{value}`"),
            )),
        }
    }
}

pub fn apply_profanity_policy(text: &str, mode: ProfanityMode, language: &str) -> String {
    match mode {
        ProfanityMode::Keep => text.to_owned(),
        ProfanityMode::Soften => soften_profanity(text, language),
    }
}

pub fn soften_profanity(text: &str, language: &str) -> String {
    match base_language(language).as_str() {
        "en" => soften_english(text),
        "ru" => soften_russian(text),
        _ => text.to_owned(),
    }
}

pub fn contains_profanity(text: &str, language: &str) -> bool {
    soften_profanity(text, language) != text
}

fn base_language(language: &str) -> String {
    language
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

fn soften_english(text: &str) -> String {
    static PHRASES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    static WORDS: OnceLock<Regex> = OnceLock::new();
    let mut output = text.to_owned();
    for (pattern, replacement) in PHRASES.get_or_init(|| {
        vec![
            (english_pattern(r"what\s+the\s+fuck"), "what the heck"),
            (
                english_pattern(r"for\s+fuck'?s\s+sake"),
                "for goodness' sake",
            ),
            (english_pattern(r"holy\s+shit"), "holy cow"),
            (english_pattern(r"god\s*damn(?:it)?"), "darn"),
        ]
    }) {
        output = pattern
            .replace_all(&output, |captures: &Captures<'_>| {
                case_like(&captures[0], replacement)
            })
            .into_owned();
    }
    WORDS
        .get_or_init(|| Regex::new(r"(?i)[a-z]+(?:'[a-z]+)?").expect("English word regex"))
        .replace_all(&output, |captures: &Captures<'_>| {
            let source = &captures[0];
            let key = source.to_ascii_lowercase();
            let replacement = match key.as_str() {
                "fuck" => "heck",
                "fucking" => "freaking",
                "fucked" => "messed up",
                "fucker" | "fuckers" => "jerk",
                "motherfucker" | "motherfuckers" => "jerk",
                "shit" => "crap",
                "shits" => "crap",
                "shitting" => "messing",
                "bullshit" => "nonsense",
                "bitch" | "bitches" => "jerk",
                "bitching" => "complaining",
                "bastard" | "bastards" => "jerk",
                "asshole" | "assholes" => "jerk",
                "dumbass" => "fool",
                "dick" | "dicks" => "jerk",
                "cunt" | "cunts" => "jerk",
                "goddamn" | "goddamned" => "darn",
                "damn" | "damned" => "darn",
                _ => return source.to_owned(),
            };
            if key.ends_with('s')
                && matches!(
                    key.as_str(),
                    "fuckers"
                        | "motherfuckers"
                        | "bastards"
                        | "assholes"
                        | "dicks"
                        | "cunts"
                        | "bitches"
                )
            {
                case_like(source, &format!("{replacement}s"))
            } else {
                case_like(source, replacement)
            }
        })
        .into_owned()
}

fn english_pattern(pattern: &str) -> Regex {
    Regex::new(&format!(r"(?i)\b(?:{pattern})\b")).expect("English profanity regex")
}

fn soften_russian(text: &str) -> String {
    static SEND_AWAY: OnceLock<Regex> = OnceLock::new();
    static PHRASES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    static WORDS: OnceLock<Regex> = OnceLock::new();
    static ROOT: OnceLock<Regex> = OnceLock::new();
    let send_away = SEND_AWAY.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?P<v>иди|пошёл|пошел|пошла|пошли|идите)\s+(?:на\s*хуй|нахуй|в\s+пизду|нахер)\b",
        )
        .expect("Russian phrase regex")
    });
    let mut output = send_away
        .replace_all(text, |captures: &Captures<'_>| {
            format!("{} к чёрту", &captures["v"])
        })
        .into_owned();
    for (pattern, replacement) in PHRASES.get_or_init(|| {
        [
            (r"(?:ё|е)б\s+тво(?:ю\s+мать|я\s+мать|ю)", "чёрт побери"),
            (r"на\s*хуй|нахуй", "к чёрту"),
            (r"в\s+пизду", "к чёрту"),
            (r"ни\s*хуя", "ни фига"),
            (r"до\s*хуя", "до фига"),
            (r"по\s*хуй", "плевать"),
            (r"на\s*хуя", "на фига"),
        ]
        .into_iter()
        .map(|(pattern, replacement)| {
            (
                Regex::new(&format!(r"(?i)\b(?:{pattern})\b")).expect("Russian phrase regex"),
                replacement,
            )
        })
        .collect()
    }) {
        output = pattern
            .replace_all(&output, |captures: &Captures<'_>| {
                case_like(&captures[0], replacement)
            })
            .into_owned();
    }
    let root = ROOT.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:на|по|ни|за|от|отъ|о|об|рас|раз|разъ|до|при|у|вы|пере|недо|под|подъ|въ|съ|вз|рос)?(?:ху[йеёяию]|пизд|еб|ёб|бляд|блят)",
        )
        .expect("Russian root regex")
    });
    WORDS
        .get_or_init(|| Regex::new(r"[а-яёА-ЯЁ]+").expect("Russian word regex"))
        .replace_all(&output, |captures: &Captures<'_>| {
            let source = &captures[0];
            let key = source.to_lowercase().replace('ё', "е");
            if let Some(replacement) = russian_replacement(&key) {
                return case_like(source, replacement);
            }
            if matches!(key.as_str(), "ебола" | "хуан" | "хуанита" | "хулиган")
                || !root.is_match(source)
            {
                return source.to_owned();
            }
            case_like(source, russian_fallback(&key))
        })
        .into_owned()
}

fn russian_replacement(word: &str) -> Option<&'static str> {
    Some(match word {
        "бля" | "блядь" | "блять" => "чёрт",
        "блядина" => "дрянь",
        "блядский" => "чёртов",
        "блядская" => "чёртова",
        "блядское" => "чёртово",
        "блядские" => "чёртовы",
        "блядство" => "безобразие",
        "хуй" => "чёрт",
        "хуя" => "фига",
        "хуе" => "фиге",
        "хуем" => "фигом",
        "хуйня" => "фигня",
        "хуйню" => "фигню",
        "хуйни" => "фигни",
        "хуево" => "хреново",
        "хуевый" => "хреновый",
        "хуевая" => "хреновая",
        "хуевое" => "хреновое",
        "хуевые" => "хреновые",
        "охуеть" => "обалдеть",
        "охуел" => "обалдел",
        "охуела" => "обалдела",
        "охуели" => "обалдели",
        "охуенно" => "офигенно",
        "охуенный" => "офигенный",
        "охуенная" => "офигенная",
        "охуенное" => "офигенное",
        "охуенные" => "офигенные",
        "охуительно" => "офигительно",
        "нихуя" => "ни фига",
        "дохуя" => "до фига",
        "похуй" => "плевать",
        "нахуя" => "на фига",
        "хуесос" | "хуило" | "хуила" => "урод",
        "пиздец" => "капец",
        "пиздеца" => "капеца",
        "пизда" => "хана",
        "пизде" => "хане",
        "пизду" => "хану",
        "пиздато" => "классно",
        "пиздатый" => "классный",
        "пиздатая" => "классная",
        "пиздеть" => "трепаться",
        "пиздит" => "врёт",
        "пиздишь" => "врёшь",
        "пиздят" => "врут",
        "пиздел" => "трепался",
        "пиздела" => "трепалась",
        "спиздил" => "стащил",
        "спиздила" => "стащила",
        "спиздили" => "стащили",
        "спиздить" => "стащить",
        "распиздяй" => "разгильдяй",
        "распиздяйство" => "разгильдяйство",
        "пиздюлей" => "люлей",
        "пиздобол" => "трепло",
        "ебать" => "чёрт",
        "ебаный" => "долбаный",
        "ебаная" => "долбаная",
        "ебаное" => "долбаное",
        "ебаные" => "долбаные",
        "ебаного" => "долбаного",
        "ебаной" => "долбаной",
        "ебаным" => "долбаным",
        "ебанутый" => "долбанутый",
        "ебанутая" => "долбанутая",
        "ебанулся" => "свихнулся",
        "ебанулась" => "свихнулась",
        "ебало" | "ебальник" => "рожа",
        "ебет" => "волнует",
        "ебут" => "волнуют",
        "заебал" => "достал",
        "заебала" => "достала",
        "заебали" => "достали",
        "заебало" => "достало",
        "заебись" => "отлично",
        "заебался" => "замотался",
        "заебалась" => "замоталась",
        "наебал" => "надул",
        "наебала" => "надула",
        "наебали" => "надули",
        "наебать" => "надуть",
        "уебок" => "урод",
        "уебки" => "уроды",
        "уебать" | "въебать" => "врезать",
        "уебал" | "въебал" => "врезал",
        "отъебись" => "отвяжись",
        "отъебитесь" => "отвяжитесь",
        "съебись" => "проваливай",
        "съебался" => "смылся",
        "съебалась" => "смылась",
        "съебались" => "смылись",
        "выебываться" => "выпендриваться",
        "выебывается" => "выпендривается",
        "выебываешься" => "выпендриваешься",
        "долбоеб" => "придурок",
        "долбоебы" => "придурки",
        "пидор" | "пидорас" | "пидоры" | "пидарас" => "урод",
        "мудозвон" => "трепло",
        "залупа" => "ерунда",
        _ => return None,
    })
}

fn russian_fallback(word: &str) -> &'static str {
    for (ending, replacement) in [
        ("ые", "долбаные"),
        ("ый", "долбаный"),
        ("ий", "долбаный"),
        ("ая", "долбаная"),
        ("ое", "долбаное"),
        ("ого", "долбаного"),
        ("ой", "долбаной"),
    ] {
        if word.ends_with(ending) && word.chars().count() > 5 {
            return replacement;
        }
    }
    "чёрт"
}

fn case_like(source: &str, replacement: &str) -> String {
    let letters: Vec<char> = source
        .chars()
        .filter(|character| character.is_alphabetic())
        .collect();
    if letters.len() > 1 && letters.iter().all(|character| character.is_uppercase()) {
        return replacement.to_uppercase();
    }
    if source.chars().next().is_some_and(char::is_uppercase) {
        let mut characters = replacement.chars();
        if let Some(first) = characters.next() {
            return first.to_uppercase().chain(characters).collect();
        }
    }
    replacement.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_softening_preserves_case_punctuation_and_safe_words() {
        assert_eq!(
            soften_profanity("What the FUCK! This is bullshit, FUCKER.", "en-US"),
            "What the heck! This is nonsense, JERK."
        );
        assert_eq!(soften_profanity("Holy shit...", "en"), "Holy cow...");
        assert_eq!(
            soften_profanity("Classic Scunthorpe story.", "en"),
            "Classic Scunthorpe story."
        );
        assert_eq!(soften_profanity("Fucked", "en"), "Messed up");
    }

    #[test]
    fn russian_softening_handles_words_phrases_and_capitalization() {
        assert_eq!(soften_profanity("Пиздец!", "ru"), "Капец!");
        assert_eq!(soften_profanity("ОХУЕЛ?", "ru"), "ОБАЛДЕЛ?");
        assert_eq!(soften_profanity("Иди на хуй.", "ru"), "Иди к чёрту.");
        assert_eq!(soften_profanity("Ни хуя, блядь!", "ru"), "Ни фига, чёрт!");
        assert_eq!(soften_profanity("Хулиган и Эбола", "ru"), "Хулиган и Эбола");
        assert_eq!(soften_profanity("хуёвый", "ru"), "хреновый");
    }

    #[test]
    fn mode_detection_and_unknown_languages_are_stable() {
        assert_eq!(ProfanityMode::default(), ProfanityMode::Keep);
        assert_eq!(
            "soften".parse::<ProfanityMode>().expect("mode"),
            ProfanityMode::Soften
        );
        assert!("other".parse::<ProfanityMode>().is_err());
        assert_eq!(
            apply_profanity_policy("fuck", ProfanityMode::Keep, "en"),
            "fuck"
        );
        assert_eq!(
            apply_profanity_policy("fuck", ProfanityMode::Soften, "en"),
            "heck"
        );
        assert!(!contains_profanity(" Scheiße ", "de"));
        assert_eq!(soften_profanity("fuck", "de"), "fuck");
        assert!(!contains_profanity("ordinary text", "en"));
    }
}
