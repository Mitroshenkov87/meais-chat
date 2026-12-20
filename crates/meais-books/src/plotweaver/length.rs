pub const PLAN_MAX_TOKENS: usize = 2048;
pub const SCENE_MAX_TOKENS: usize = 4096;
pub const EXTRACT_MAX_TOKENS: usize = 1024;
pub const CONTEXT_FLOOR: usize = 4096;
pub const SYSTEM_TOKEN_RESERVE: usize = 320;
pub const PROOF_INSTRUCTION_TOKENS: usize = 250;
pub const STRUCTURAL_MAX_PAGES: usize = 2000;
pub const MIN_CHAPTERS: usize = 8;
pub const MIN_WORDS_PER_CHAPTER: usize = 2500;
pub const MAX_WORDS_PER_CHAPTER: usize = 4000;
pub const TARGET_WORDS_PER_CHAPTER: usize = 3200;
pub const SAFETY_CHAPTER_CEILING: usize = 400;
pub const RU_TOKENS_PER_WORD: usize = 4;
pub const EN_TOKENS_PER_WORD: usize = 2;
pub const OUTLINE_TOKENS_PER_CHAPTER: usize = 180;
pub const OUTLINE_USABLE_TOKENS: usize = 1600;
pub const STORY_SO_FAR_CHARS: usize = 700;
pub const CHAPTER_SUMMARY_CHARS: usize = 240;
pub const NORMAL_BOOK_WORDS: usize = 150_000;
pub const SCENE_TARGET_WORDS: usize = 1500;
pub const DRAFT_PROMPT_FLOOR: usize = 1280;

const COMPLETION_PAD: usize = 48;

pub fn tokens_per_word(language: &str) -> usize {
    if language == "en" {
        EN_TOKENS_PER_WORD
    } else {
        RU_TOKENS_PER_WORD
    }
}

pub fn estimate_tokens(text: &str, russian: bool) -> usize {
    if text.is_empty() {
        return 0;
    }
    let divisor = if russian { 2 } else { 4 };
    text.chars().count().div_ceil(divisor)
}

pub fn chapter_count_for(target_words: usize) -> usize {
    let words = target_words;
    let mut count = words.div_ceil(TARGET_WORDS_PER_CHAPTER).max(MIN_CHAPTERS);
    if words / TARGET_WORDS_PER_CHAPTER * TARGET_WORDS_PER_CHAPTER != words
        && words % TARGET_WORDS_PER_CHAPTER < TARGET_WORDS_PER_CHAPTER / 2
    {
        count = count.saturating_sub(1).max(MIN_CHAPTERS);
    }
    count = grow_to_band(words, count);
    while count > MIN_CHAPTERS && words_each(words, count) < MIN_WORDS_PER_CHAPTER {
        count -= 1;
    }
    grow_to_band(words, count)
}

pub fn chapters_per_outline_call() -> usize {
    (OUTLINE_USABLE_TOKENS / OUTLINE_TOKENS_PER_CHAPTER).max(1)
}

pub fn scene_word_cap(language: &str) -> usize {
    let rate = tokens_per_word(language);
    let completion_room = (CONTEXT_FLOOR - SYSTEM_TOKEN_RESERVE - DRAFT_PROMPT_FLOOR).max(512);
    let usable = completion_room.saturating_sub(COMPLETION_PAD);
    if usable == 0 {
        return 200;
    }
    ((usable * 4) / (rate * 5)).max(200)
}

pub fn scene_plan_limit(target_words: usize, language: &str) -> usize {
    if target_words <= NORMAL_BOOK_WORDS {
        SCENE_TARGET_WORDS
    } else {
        SCENE_TARGET_WORDS.min(scene_word_cap(language))
    }
}

pub fn scene_max_tokens(words: usize, language: &str) -> usize {
    let rate = tokens_per_word(language);
    let needed = words.max(1) * rate * 5 / 4 + COMPLETION_PAD;
    let room = (CONTEXT_FLOOR - SYSTEM_TOKEN_RESERVE - DRAFT_PROMPT_FLOOR).max(512);
    SCENE_MAX_TOKENS.min(needed.max(512)).min(room)
}

pub fn user_token_budget(max_tokens: usize) -> usize {
    let completion = max_tokens.min(CONTEXT_FLOOR);
    (CONTEXT_FLOOR - SYSTEM_TOKEN_RESERVE - completion).max(256)
}

pub fn plan_shape(
    target_words: usize,
    language: &str,
    chapter_count: Option<usize>,
    scenes_per_chapter: Option<usize>,
    scene_words: Option<usize>,
) -> (usize, usize, usize) {
    let words = target_words.max(1);
    let chapters = chapter_count
        .filter(|count| *count > 0)
        .unwrap_or_else(|| chapter_count_for(words));
    let minimum = scenes_per_chapter.map_or(2, |count| count.max(1));
    let limit = scene_plan_limit(words, language);
    if let Some(scene_words) = scene_words.filter(|words| *words > 0) {
        return (chapters, minimum, scene_words.min(scene_word_cap(language)));
    }
    let per_chapter = (words / chapters).max(1);
    let needed = per_chapter.div_ceil(limit).max(1);
    let mut scenes = minimum.max(needed);
    let mut per_scene = (words / (chapters * scenes)).max(1);
    while per_scene > limit {
        scenes += 1;
        per_scene = (words / (chapters * scenes)).max(1);
    }
    (chapters, scenes, per_scene)
}

pub fn chapter_word_budgets(target_words: usize, chapters: usize) -> Vec<usize> {
    let count = chapters.max(1);
    let base = target_words / count;
    let extra = target_words % count;
    (0..count)
        .map(|index| base + usize::from(index < extra))
        .collect()
}

pub fn scaled_scene_count(chapter_words: usize, existing: usize, word_cap: usize) -> usize {
    if word_cap == 0 {
        return existing.max(1);
    }
    existing.max(chapter_words.max(1).div_ceil(word_cap)).max(1)
}

pub fn clip_text(text: &str, russian: bool, tokens: usize) -> String {
    if tokens == 0 || text.is_empty() {
        return String::new();
    }
    if estimate_tokens(text, russian) <= tokens {
        return text.into();
    }
    let divisor = if russian { 2 } else { 4 };
    let mut clipped = take_chars(text, tokens * divisor).trim_end().to_owned();
    while !clipped.is_empty() && estimate_tokens(&clipped, russian) > tokens {
        let length = clipped.chars().count().saturating_sub(divisor);
        clipped = take_chars(&clipped, length).trim_end().to_owned();
    }
    clipped
}

pub fn fit_pieces(pieces: &[String], russian: bool, budget: usize) -> String {
    if pieces.is_empty() {
        return String::new();
    }
    let required = pieces[0].clone();
    let mut rest = pieces[1..].to_vec();
    let total = |parts: &[String]| {
        let body = std::iter::once(&required)
            .chain(parts.iter())
            .filter(|piece| !piece.trim().is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n");
        estimate_tokens(&body, russian)
    };
    while !rest.is_empty() && total(&rest) > budget {
        let last = rest.last().cloned().unwrap_or_default();
        if last.chars().count() <= 48 {
            rest.pop();
            continue;
        }
        let shortened = take_chars(&last, (last.chars().count() / 2).max(48));
        if let Some(slot) = rest.last_mut() {
            *slot = shortened.trim_end().to_owned();
        }
    }
    std::iter::once(required)
        .chain(rest)
        .filter(|piece| !piece.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub fn call_fits(text: &str, russian: bool, max_tokens: usize, instruction_tokens: usize) -> bool {
    let prompt = SYSTEM_TOKEN_RESERVE + instruction_tokens + estimate_tokens(text, russian);
    prompt + max_tokens <= CONTEXT_FLOOR
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofreadCall {
    pub max_tokens: usize,
    pub pieces: Vec<(usize, String)>,
}

pub fn proofread_calls(paragraphs: &[String], russian: bool) -> Vec<ProofreadCall> {
    let pieces = proof_pieces(paragraphs, russian);
    if pieces.is_empty() {
        return Vec::new();
    }
    let mut groups: Vec<Vec<(usize, String)>> = Vec::new();
    let mut current = Vec::new();
    for piece in pieces {
        let mut trial = current.clone();
        trial.push(piece.clone());
        if !current.is_empty() && !proof_fits(&join_pieces(&trial), russian) {
            groups.push(current);
            current = vec![piece];
        } else {
            current.push(piece);
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
        .into_iter()
        .map(|pieces| {
            let text = join_pieces(&pieces);
            ProofreadCall {
                max_tokens: proof_max_tokens(&text, russian),
                pieces,
            }
        })
        .collect()
}

fn proof_pieces(paragraphs: &[String], russian: bool) -> Vec<(usize, String)> {
    let mut pieces = Vec::new();
    for (index, paragraph) in paragraphs.iter().enumerate() {
        let text = paragraph.trim();
        if text.is_empty() {
            continue;
        }
        let mut rest = text.to_owned();
        while !rest.is_empty() {
            let mut piece = if proof_fits(&rest, russian) {
                rest.clone()
            } else {
                proof_prefix(&rest, russian)
            };
            if piece.is_empty() {
                piece = take_chars(&rest, 1);
            }
            let consumed = piece.len();
            pieces.push((index, piece.clone()));
            if piece == rest {
                break;
            }
            rest = rest[consumed..].trim_start().to_owned();
        }
    }
    pieces
}

fn proof_prefix(text: &str, russian: bool) -> String {
    let mut low = 1;
    let mut high = text.chars().count();
    let mut best = String::new();
    while low <= high {
        let middle = (low + high) / 2;
        let piece = take_chars(text, middle).trim_end().to_owned();
        if !piece.is_empty() && proof_fits(&piece, russian) {
            best = piece;
            low = middle + 1;
        } else if middle == 0 {
            break;
        } else {
            high = middle - 1;
        }
    }
    if best.is_empty() {
        return take_chars(text, 1);
    }
    if best.chars().count() < text.chars().count() {
        if let Some(cut) = best.rfind(' ') {
            if cut >= (best.chars().count() / 2).max(1) {
                return best[..cut].to_owned();
            }
        }
    }
    best
}

fn join_pieces(pieces: &[(usize, String)]) -> String {
    pieces
        .iter()
        .map(|(_, text)| text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn proof_room(text: &str, russian: bool) -> isize {
    CONTEXT_FLOOR as isize
        - SYSTEM_TOKEN_RESERVE as isize
        - PROOF_INSTRUCTION_TOKENS as isize
        - estimate_tokens(text, russian) as isize
}

fn proof_max_tokens(text: &str, russian: bool) -> usize {
    let text_tokens = estimate_tokens(text, russian);
    let room = proof_room(text, russian).max(0) as usize;
    let needed = text_tokens + COMPLETION_PAD;
    SCENE_MAX_TOKENS.min(needed.min(room).max(256))
}

fn proof_fits(text: &str, russian: bool) -> bool {
    let text_tokens = estimate_tokens(text, russian);
    let needed = text_tokens + COMPLETION_PAD;
    if proof_room(text, russian) < needed as isize {
        return false;
    }
    call_fits(text, russian, needed, PROOF_INSTRUCTION_TOKENS)
}

fn words_each(words: usize, count: usize) -> usize {
    words.checked_div(count).unwrap_or(words)
}

fn grow_to_band(words: usize, mut count: usize) -> usize {
    while count < SAFETY_CHAPTER_CEILING && words_each(words, count) > MAX_WORDS_PER_CHAPTER {
        count += 1;
    }
    count
}

pub fn take_chars(text: &str, count: usize) -> String {
    text.chars().take(count).collect()
}

pub fn tail_chars(text: &str, count: usize) -> String {
    let length = text.chars().count();
    text.chars().skip(length.saturating_sub(count)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_targets_match_legacy_budgets() {
        for (pages, chapters, scenes, words) in [
            (25, 8, 2, 390),
            (250, 20, 3, 1041),
            (550, 43, 3, 1065),
            (2000, 156, 7, 457),
        ] {
            assert_eq!(
                plan_shape(pages * 250, "ru", None, Some(2), None),
                (chapters, scenes, words)
            );
        }
    }

    #[test]
    fn explicit_scene_words_do_not_add_scenes() {
        assert_eq!(
            plan_shape(20_000, "ru", Some(8), Some(2), Some(5000)),
            (8, 2, scene_word_cap("ru"))
        );
    }

    #[test]
    fn chapter_budgets_keep_every_word() {
        assert_eq!(chapter_word_budgets(10, 3), vec![4, 3, 3]);
    }

    #[test]
    fn long_paragraph_is_split_without_losing_words() {
        let prose = vec!["шов"; 1041].join(" ");
        let calls = proofread_calls(std::slice::from_ref(&prose), true);
        assert!(calls.len() > 1);
        let covered = calls
            .iter()
            .flat_map(|call| call.pieces.iter().map(|(_, text)| text.as_str()))
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(covered, prose);
        for call in calls {
            let text = join_pieces(&call.pieces);
            assert!(call_fits(
                &text,
                true,
                call.max_tokens,
                PROOF_INSTRUCTION_TOKENS
            ));
        }
    }
}
