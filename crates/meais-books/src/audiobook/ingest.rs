use std::collections::HashMap;
use std::fs;
use std::io::{Cursor, Read, Seek};
use std::path::{Component, Path, PathBuf};

use quick_xml::events::Event;
use quick_xml::Reader;
use regex::Regex;
use sha2::{Digest, Sha256};
use zip::ZipArchive;

use crate::audiobook::model::{detect_text_language, BookMetadata, BookProject, Chapter, Paragraph};
use crate::{BooksError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BookFormat {
    Txt,
    Fb2,
    Epub,
    Docx,
}

impl BookFormat {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let extension = path
            .as_ref()
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_lowercase();
        match extension.as_str() {
            "txt" => Ok(Self::Txt),
            "fb2" => Ok(Self::Fb2),
            "epub" => Ok(Self::Epub),
            "docx" => Ok(Self::Docx),
            _ => Err(BooksError::UnsupportedFormat(extension)),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct IngestOptions {
    pub metadata: BookMetadata,
    pub format: Option<BookFormat>,
}

#[derive(Debug, Clone, Default)]
pub struct BookIngestor {
    pub options: IngestOptions,
}

impl BookIngestor {
    pub fn new(options: IngestOptions) -> Self {
        Self { options }
    }

    pub fn ingest_path(&self, path: impl AsRef<Path>) -> Result<BookProject> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
        let format = match self.options.format {
            Some(format) => format,
            None => BookFormat::from_path(path)?,
        };
        let mut project = self.ingest_bytes(&bytes, format)?;
        project.source_path = Some(path.to_path_buf());
        project.source_sha256 = Some(hex::encode(Sha256::digest(&bytes)));
        if self.options.metadata.title == BookMetadata::default().title {
            if let Some(stem) = path.file_stem().and_then(|value| value.to_str()) {
                if project.metadata.title == BookMetadata::default().title {
                    project.metadata.title = stem.replace(['_', '-'], " ");
                }
            }
        }
        project.validate()?;
        Ok(project)
    }

    pub fn ingest_bytes(&self, bytes: &[u8], format: BookFormat) -> Result<BookProject> {
        let mut raw = match format {
            BookFormat::Txt => parse_txt(bytes)?,
            BookFormat::Fb2 => parse_fb2(bytes)?,
            BookFormat::Epub => parse_epub(bytes)?,
            BookFormat::Docx => parse_docx(bytes)?,
        };
        apply_metadata_overrides(&mut raw.metadata, &self.options.metadata);
        if raw.metadata.language.trim().is_empty() {
            let text = raw
                .chapters
                .iter()
                .flat_map(|chapter| chapter.paragraphs.iter())
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join("\n");
            raw.metadata.language = detect_text_language(&text).into();
        }
        if raw.chapters.is_empty() {
            return Err(BooksError::parse(
                "book",
                "no chapters with readable text were found",
            ));
        }
        let mut project = BookProject::new(raw.metadata);
        project.chapters = raw
            .chapters
            .into_iter()
            .map(|chapter| {
                Chapter::new(
                    chapter.title,
                    chapter
                        .paragraphs
                        .into_iter()
                        .map(Paragraph::new)
                        .collect(),
                )
            })
            .collect();
        project.reindex();
        project.validate()?;
        Ok(project)
    }
}

pub fn ingest_book(path: impl AsRef<Path>) -> Result<BookProject> {
    BookIngestor::default().ingest_path(path)
}

pub fn normalize_unicode(input: &str) -> String {
    let input = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut output = String::with_capacity(input.len());
    let mut previous_space = false;
    let mut at_line_start = true;

    for character in input.chars() {
        let character = match character {
            '\u{feff}' | '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{2060}' => continue,
            '\u{00a0}' | '\u{2007}' | '\u{202f}' => ' ',
            character => character,
        };
        if character == '\n' {
            while output.ends_with(' ') || output.ends_with('\t') {
                output.pop();
            }
            output.push('\n');
            previous_space = false;
            at_line_start = true;
            continue;
        }
        if character.is_control() && character != '\t' {
            continue;
        }
        if character == ' ' || character == '\t' || (character.is_whitespace() && character != '\n') {
            if at_line_start || previous_space {
                continue;
            }
            output.push(' ');
            previous_space = true;
            continue;
        }
        output.push(character);
        previous_space = false;
        at_line_start = false;
    }

    output
        .lines()
        .map(str::trim)
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

#[derive(Debug, Default)]
struct RawBook {
    metadata: BookMetadata,
    chapters: Vec<RawChapter>,
}

#[derive(Debug)]
struct RawChapter {
    title: String,
    paragraphs: Vec<String>,
}

#[derive(Debug)]
enum TextBlock {
    Heading { level: u8, text: String },
    Paragraph(String),
}

fn parse_txt(bytes: &[u8]) -> Result<RawBook> {
    let text = std::str::from_utf8(bytes).map_err(|error| {
        BooksError::parse("TXT", format!("the input must be UTF-8 text: {error}"))
    })?;
    let text = normalize_unicode(text);
    let heading = Regex::new(
        r"(?i)^(?:chapter|part|prologue|epilogue|introduction|глава|часть|пролог|эпилог|введение)(?:\s+|[.:!?]|$).*$",
    )
    .map_err(|error| BooksError::parse("TXT chapter expression", error.to_string()))?;
    let mut blocks = Vec::new();
    for paragraph in split_paragraphs(&text) {
        let trimmed = paragraph.trim();
        if trimmed.lines().count() == 1 && heading.is_match(trimmed) {
            blocks.push(TextBlock::Heading {
                level: 1,
                text: trimmed.to_owned(),
            });
        } else {
            blocks.push(TextBlock::Paragraph(normalize_inline(trimmed)));
        }
    }
    raw_book_from_blocks(blocks, BookMetadata::default())
}

fn parse_fb2(bytes: &[u8]) -> Result<RawBook> {
    let text = xml_text(bytes, "FB2")?;
    let mut reader = Reader::from_str(&text);
    reader.config_mut().trim_text(false);
    let mut metadata = BookMetadata::default();
    let mut chapters = Vec::new();
    let mut current: Option<RawChapter> = None;
    let mut in_title = false;
    let mut in_paragraph = false;
    let mut paragraph_in_title = false;
    let mut buffer = String::new();
    let mut title_parts = Vec::new();
    let mut metadata_field: Option<String> = None;

    loop {
        match reader.read_event()? {
            Event::Start(event) => {
                let name = local_name(event.name().as_ref());
                match name.as_str() {
                    "section" => {
                        finish_raw_chapter(&mut current, &mut chapters);
                        current = Some(RawChapter {
                            title: String::new(),
                            paragraphs: Vec::new(),
                        });
                    }
                    "title" => in_title = true,
                    "p" => {
                        in_paragraph = true;
                        paragraph_in_title = in_title;
                        buffer.clear();
                    }
                    "book-title" | "first-name" | "last-name" => {
                        metadata_field = Some(name);
                        buffer.clear();
                    }
                    _ => {}
                }
            }
            Event::Text(event) => {
                if in_paragraph || metadata_field.is_some() {
                    buffer.push_str(text_value(&event)?.as_ref());
                }
            }
            Event::CData(event) => {
                if in_paragraph || metadata_field.is_some() {
                    buffer.push_str(event.as_ref());
                }
            }
            Event::End(event) => {
                let name = local_name(event.name().as_ref());
                match name.as_str() {
                    "p" if in_paragraph => {
                        let value = normalize_inline(&buffer);
                        if paragraph_in_title {
                            if !value.is_empty() {
                                title_parts.push(value);
                            }
                        } else if !value.is_empty() {
                            current
                                .get_or_insert_with(|| RawChapter {
                                    title: String::new(),
                                    paragraphs: Vec::new(),
                                })
                                .paragraphs
                                .push(value);
                        }
                        buffer.clear();
                        in_paragraph = false;
                    }
                    "title" => {
                        in_title = false;
                        if let Some(chapter) = &mut current {
                            chapter.title = title_parts.join(" ");
                        }
                        title_parts.clear();
                    }
                    "section" => finish_raw_chapter(&mut current, &mut chapters),
                    "book-title" => {
                        metadata.title = normalize_inline(&buffer);
                        metadata_field = None;
                        buffer.clear();
                    }
                    "first-name" | "last-name" => {
                        let value = normalize_inline(&buffer);
                        if !value.is_empty() {
                            if let Some(author) = metadata.authors.last_mut() {
                                if !author.is_empty() {
                                    author.push(' ');
                                }
                                author.push_str(&value);
                            } else {
                                metadata.authors.push(value);
                            }
                        }
                        metadata_field = None;
                        buffer.clear();
                    }
                    _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    finish_raw_chapter(&mut current, &mut chapters);
    if metadata.title.trim().is_empty() {
        metadata.title = BookMetadata::default().title;
    }
    Ok(RawBook { metadata, chapters })
}

fn parse_epub(bytes: &[u8]) -> Result<RawBook> {
    let cursor = Cursor::new(bytes);
    let mut archive = ZipArchive::new(cursor)?;
    let container = read_zip_entry(&mut archive, "META-INF/container.xml")?;
    let container = String::from_utf8(container).map_err(|error| {
        BooksError::parse("EPUB container", format!("container.xml is not UTF-8: {error}"))
    })?;
    let opf_path = epub_rootfile(&container)?;
    let opf_bytes = read_zip_entry(&mut archive, &opf_path)?;
    let opf_text = String::from_utf8(opf_bytes)
        .map_err(|error| BooksError::parse("EPUB package", error.to_string()))?;
    let package = parse_epub_package(&opf_text)?;
    let base = Path::new(&opf_path)
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .to_path_buf();
    let mut chapters = Vec::new();

    for item_id in &package.spine {
        let Some(href) = package.manifest.get(item_id) else {
            return Err(BooksError::parse(
                "EPUB spine",
                format!("manifest item `{item_id}` is missing"),
            ));
        };
        let entry_path = resolve_zip_path(&base, href)?;
        let document = read_zip_entry(&mut archive, &entry_path)?;
        let document = String::from_utf8(document).map_err(|error| {
            BooksError::parse(
                "EPUB document",
                format!("{entry_path} is not UTF-8: {error}"),
            )
        })?;
        let blocks = parse_xhtml_blocks(&document)?;
        let raw = raw_book_from_blocks(blocks, package.metadata.clone())?;
        chapters.extend(raw.chapters);
    }

    Ok(RawBook {
        metadata: package.metadata,
        chapters,
    })
}

fn epub_rootfile(container: &str) -> Result<String> {
    let mut reader = Reader::from_str(container);
    reader.config_mut().trim_text(true);
    loop {
        match reader.read_event()? {
            Event::Empty(event) | Event::Start(event)
                if local_name(event.name().as_ref()) == "rootfile" =>
            {
                for attribute in event.attributes() {
                    let attribute = attribute.map_err(|error| {
                        BooksError::parse("EPUB container attribute", error.to_string())
                    })?;
                    if local_name(attribute.key.as_ref()) == "full-path" {
                        return Ok(attribute
                            .normalized_value(quick_xml::XmlVersion::Implicit1_0)?
                            .into_owned());
                    }
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Err(BooksError::parse(
        "EPUB container",
        "the package rootfile is missing",
    ))
}

#[derive(Debug)]
struct EpubPackage {
    metadata: BookMetadata,
    manifest: HashMap<String, String>,
    spine: Vec<String>,
}

fn parse_epub_package(xml: &str) -> Result<EpubPackage> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);
    let mut package = EpubPackage {
        metadata: BookMetadata::default(),
        manifest: HashMap::new(),
        spine: Vec::new(),
    };
    let mut text_field: Option<String> = None;
    let mut buffer = String::new();

    loop {
        match reader.read_event()? {
            Event::Start(event) => {
                let name = local_name(event.name().as_ref());
                match name.as_str() {
                    "item" => read_epub_manifest_item(&event, &mut package.manifest)?,
                    "itemref" => {
                        if let Some(id) = attribute_value(&event, "idref")? {
                            package.spine.push(id);
                        }
                    }
                    "title" | "creator" | "language" => {
                        text_field = Some(name);
                        buffer.clear();
                    }
                    _ => {}
                }
            }
            Event::Empty(event) => match local_name(event.name().as_ref()).as_str() {
                "item" => read_epub_manifest_item(&event, &mut package.manifest)?,
                "itemref" => {
                    if let Some(id) = attribute_value(&event, "idref")? {
                        package.spine.push(id);
                    }
                }
                _ => {}
            },
            Event::Text(event) if text_field.is_some() => buffer.push_str(text_value(&event)?.as_ref()),
            Event::CData(event) if text_field.is_some() => {
                buffer.push_str(event.as_ref())
            }
            Event::End(event) => {
                let name = local_name(event.name().as_ref());
                if text_field.as_deref() == Some(name.as_str()) {
                    let value = normalize_inline(&buffer);
                    match name.as_str() {
                        "title" if !value.is_empty() => package.metadata.title = value,
                        "creator" if !value.is_empty() => package.metadata.authors.push(value),
                        "language" if !value.is_empty() => package.metadata.language = value,
                        _ => {}
                    }
                    text_field = None;
                    buffer.clear();
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    if package.spine.is_empty() {
        return Err(BooksError::parse("EPUB package", "the spine is empty"));
    }
    Ok(package)
}

fn read_epub_manifest_item(
    event: &quick_xml::events::BytesStart<'_>,
    manifest: &mut HashMap<String, String>,
) -> Result<()> {
    let id = attribute_value(event, "id")?;
    let href = attribute_value(event, "href")?;
    let media_type = attribute_value(event, "media-type")?;
    if let (Some(id), Some(href)) = (id, href) {
        if media_type
            .as_deref()
            .is_some_and(|value| value == "application/xhtml+xml")
        {
            manifest.insert(id, href);
        }
    }
    Ok(())
}

fn parse_xhtml_blocks(xml: &str) -> Result<Vec<TextBlock>> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);
    let mut blocks = Vec::new();
    let mut current_tag: Option<String> = None;
    let mut buffer = String::new();

    loop {
        match reader.read_event()? {
            Event::Start(event) => {
                let name = local_name(event.name().as_ref());
                if is_text_block(&name) {
                    current_tag = Some(name);
                    buffer.clear();
                } else if name == "br" && current_tag.is_some() {
                    buffer.push('\n');
                }
            }
            Event::Empty(event) => {
                if local_name(event.name().as_ref()) == "br" && current_tag.is_some() {
                    buffer.push('\n');
                }
            }
            Event::Text(event) if current_tag.is_some() => buffer.push_str(text_value(&event)?.as_ref()),
            Event::CData(event) if current_tag.is_some() => {
                buffer.push_str(event.as_ref())
            }
            Event::End(event) => {
                let name = local_name(event.name().as_ref());
                if current_tag.as_deref() == Some(name.as_str()) {
                    let value = normalize_inline(&buffer);
                    if !value.is_empty() {
                        if let Some(level) = heading_level(&name) {
                            blocks.push(TextBlock::Heading { level, text: value });
                        } else {
                            blocks.push(TextBlock::Paragraph(value));
                        }
                    }
                    current_tag = None;
                    buffer.clear();
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(blocks)
}

fn parse_docx(bytes: &[u8]) -> Result<RawBook> {
    let cursor = Cursor::new(bytes);
    let mut archive = ZipArchive::new(cursor)?;
    let document = read_zip_entry(&mut archive, "word/document.xml")?;
    let document = String::from_utf8(document)
        .map_err(|error| BooksError::parse("DOCX document", error.to_string()))?;
    let mut reader = Reader::from_str(&document);
    reader.config_mut().trim_text(false);
    let mut blocks = Vec::new();
    let mut in_paragraph = false;
    let mut in_text = false;
    let mut paragraph_style: Option<String> = None;
    let mut buffer = String::new();

    loop {
        match reader.read_event()? {
            Event::Start(event) => {
                match local_name(event.name().as_ref()).as_str() {
                    "p" => {
                        in_paragraph = true;
                        paragraph_style = None;
                        buffer.clear();
                    }
                    "t" if in_paragraph => in_text = true,
                    "tab" if in_paragraph => buffer.push(' '),
                    "br" | "cr" if in_paragraph => buffer.push('\n'),
                    "pStyle" if in_paragraph => {
                        paragraph_style = attribute_value(&event, "val")?;
                    }
                    _ => {}
                }
            }
            Event::Empty(event) if in_paragraph => {
                match local_name(event.name().as_ref()).as_str() {
                    "tab" => buffer.push(' '),
                    "br" | "cr" => buffer.push('\n'),
                    "pStyle" => paragraph_style = attribute_value(&event, "val")?,
                    _ => {}
                }
            }
            Event::Text(event) if in_text => buffer.push_str(text_value(&event)?.as_ref()),
            Event::CData(event) if in_text => {
                buffer.push_str(event.as_ref())
            }
            Event::End(event) => match local_name(event.name().as_ref()).as_str() {
                "t" => in_text = false,
                "p" if in_paragraph => {
                    let value = normalize_inline(&buffer);
                    let is_heading = paragraph_style.as_deref().is_some_and(|style| {
                        let style = style.to_lowercase();
                        style.starts_with("heading") || style.starts_with("заголовок")
                    });
                    if !value.is_empty() {
                        if is_heading {
                            let level = paragraph_style
                                .as_deref()
                                .and_then(|style| style.chars().last())
                                .and_then(|value| value.to_digit(10))
                                .unwrap_or(1) as u8;
                            blocks.push(TextBlock::Heading { level, text: value });
                        } else {
                            blocks.push(TextBlock::Paragraph(value));
                        }
                    }
                    in_paragraph = false;
                    in_text = false;
                    buffer.clear();
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
    }
    raw_book_from_blocks(blocks, BookMetadata::default())
}

fn raw_book_from_blocks(blocks: Vec<TextBlock>, mut metadata: BookMetadata) -> Result<RawBook> {
    let mut chapters = Vec::new();
    let mut current: Option<RawChapter> = None;

    for block in blocks {
        match block {
            TextBlock::Heading { level, text } => {
                if level <= 2 || current.is_none() {
                    finish_raw_chapter(&mut current, &mut chapters);
                    current = Some(RawChapter {
                        title: text.clone(),
                        paragraphs: Vec::new(),
                    });
                    if chapters.is_empty() && metadata.title == BookMetadata::default().title {
                        metadata.title = text;
                    }
                } else if !text.is_empty() {
                    current
                        .get_or_insert_with(|| RawChapter {
                            title: text.clone(),
                            paragraphs: Vec::new(),
                        })
                        .paragraphs
                        .push(text);
                }
            }
            TextBlock::Paragraph(text) if !text.is_empty() => {
                current
                    .get_or_insert_with(|| RawChapter {
                        title: BookMetadata::default().title,
                        paragraphs: Vec::new(),
                    })
                    .paragraphs
                    .push(text);
            }
            _ => {}
        }
    }
    finish_raw_chapter(&mut current, &mut chapters);
    Ok(RawBook { metadata, chapters })
}

fn finish_raw_chapter(current: &mut Option<RawChapter>, chapters: &mut Vec<RawChapter>) {
    let Some(mut chapter) = current.take() else {
        return;
    };
    chapter.paragraphs.retain(|text| !text.trim().is_empty());
    if chapter.paragraphs.is_empty() {
        return;
    }
    if chapter.title.trim().is_empty() {
        chapter.title = format!("Chapter {}", chapters.len() + 1);
    }
    chapters.push(chapter);
}

fn apply_metadata_overrides(metadata: &mut BookMetadata, overrides: &BookMetadata) {
    let defaults = BookMetadata::default();
    if overrides.title != defaults.title {
        metadata.title = overrides.title.clone();
    }
    if !overrides.authors.is_empty() {
        metadata.authors = overrides.authors.clone();
    }
    if overrides.language != defaults.language {
        metadata.language = overrides.language.clone();
    }
    if overrides.description.is_some() {
        metadata.description = overrides.description.clone();
    }
    if overrides.publisher.is_some() {
        metadata.publisher = overrides.publisher.clone();
    }
    if overrides.identifier.is_some() {
        metadata.identifier = overrides.identifier.clone();
    }
    if overrides.series.is_some() {
        metadata.series = overrides.series.clone();
    }
    if overrides.cover_path.is_some() {
        metadata.cover_path = overrides.cover_path.clone();
    }
}

fn split_paragraphs(text: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();
    let mut current = Vec::new();
    let mut previous_blank = false;

    for line in text.lines() {
        let blank = line.trim().is_empty();
        if blank {
            if !previous_blank && !current.is_empty() {
                paragraphs.push(current.join("\n"));
                current.clear();
            }
        } else {
            current.push(line.trim());
        }
        previous_blank = blank;
    }
    if !current.is_empty() {
        paragraphs.push(current.join("\n"));
    }
    paragraphs
}

fn normalize_inline(text: &str) -> String {
    normalize_unicode(text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn xml_text(bytes: &[u8], kind: &str) -> Result<String> {
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    std::str::from_utf8(bytes)
        .map(normalize_unicode)
        .map_err(|error| BooksError::parse(kind, format!("XML must be UTF-8: {error}")))
}

fn local_name(name: &str) -> String {
    name.rsplit(':').next().unwrap_or(name).to_owned()
}

fn text_value<'a>(event: &'a quick_xml::events::BytesText<'_>) -> Result<std::borrow::Cow<'a, str>> {
    quick_xml::escape::unescape(event)
        .map_err(quick_xml::Error::from)
        .map_err(BooksError::from)
}

fn attribute_value(
    event: &quick_xml::events::BytesStart<'_>,
    expected_name: &str,
) -> Result<Option<String>> {
    for attribute in event.attributes() {
        let attribute = attribute
            .map_err(|error| BooksError::parse("XML attribute", error.to_string()))?;
        if local_name(attribute.key.as_ref()) == expected_name {
            return Ok(Some(
                attribute
                    .normalized_value(quick_xml::XmlVersion::Implicit1_0)?
                    .into_owned(),
            ));
        }
    }
    Ok(None)
}

fn is_text_block(name: &str) -> bool {
    heading_level(name).is_some() || matches!(name, "p" | "li" | "blockquote")
}

fn heading_level(name: &str) -> Option<u8> {
    let rest = name.strip_prefix('h')?;
    match rest.parse::<u8>() {
        Ok(level @ 1..=6) => Some(level),
        _ => None,
    }
}

fn read_zip_entry<R>(archive: &mut ZipArchive<R>, name: &str) -> Result<Vec<u8>>
where
    R: Read + Seek,
{
    let mut entry = archive.by_name(name).map_err(|error| {
        BooksError::parse("ZIP container", format!("cannot open `{name}`: {error}"))
    })?;
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes).map_err(|error| {
        BooksError::io(format!("reading ZIP entry `{name}`"), error)
    })?;
    Ok(bytes)
}

fn resolve_zip_path(base: &Path, href: &str) -> Result<String> {
    let href = href.split('#').next().unwrap_or(href);
    if href.is_empty() {
        return Err(BooksError::parse("EPUB manifest", "an item href is empty"));
    }
    let path = if href.starts_with('/') {
        PathBuf::from(href.trim_start_matches('/'))
    } else {
        base.join(href)
    };
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(value) => normalized.push(value),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(BooksError::parse(
                        "EPUB manifest",
                        format!("path `{href}` escapes the container"),
                    ));
                }
            }
            _ => {
                return Err(BooksError::parse(
                    "EPUB manifest",
                    format!("path `{href}` is invalid"),
                ))
            }
        }
    }
    Ok(normalized.to_string_lossy().replace('\\', "/"))
}


#[cfg(test)]
mod language_tests {
    use super::{BookFormat, BookIngestor, BookMetadata, IngestOptions};

    #[test]
    fn undeclared_book_language_is_detected_from_text() {
        let ingestor = BookIngestor::default();
        let english = ingestor
            .ingest_bytes(b"Chapter 1\n\nThis is an English audiobook.", BookFormat::Txt)
            .expect("English book");
        let russian = ingestor
            .ingest_bytes("Глава 1\n\nЭто русская аудиокнига.".as_bytes(), BookFormat::Txt)
            .expect("Russian book");
        assert_eq!(english.metadata.language, "en");
        assert_eq!(russian.metadata.language, "ru");
    }

    #[test]
    fn explicit_user_language_wins_over_detected_script() {
        let ingestor = BookIngestor::new(IngestOptions {
            metadata: BookMetadata {
                language: "en".into(),
                ..BookMetadata::default()
            },
            format: None,
        });
        let book = ingestor
            .ingest_bytes("Глава 1\n\nРусский текст с явно английской настройкой.".as_bytes(), BookFormat::Txt)
            .expect("book");
        assert_eq!(book.metadata.language, "en");
    }
}
