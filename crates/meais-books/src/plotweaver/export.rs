use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use chrono::Utc;
use meais_core::mdl::LicenseInfo;
use meais_core::provenance::{MediaKind, ProvenanceRecord};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::plotweaver::bible::PlotProject;
use crate::plotweaver::cover::{cover_for_epub, cover_for_fb2, default_cover, detect_cover};
use crate::plotweaver::workflow::ChapterDraft;
use crate::{BooksError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManuscriptFormat {
    Markdown,
    Epub,
    Docx,
    Fb2,
}

impl ManuscriptFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Epub => "epub",
            Self::Docx => "docx",
            Self::Fb2 => "fb2",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManuscriptExport {
    pub output_path: PathBuf,
    pub provenance_path: PathBuf,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct ManuscriptProvenance {
    pub app_version: String,
    pub model_id: String,
    pub model_sha256: String,
    pub license: LicenseInfo,
}

#[derive(Debug, Clone)]
pub struct ManuscriptExporter {
    provenance: ManuscriptProvenance,
}

impl ManuscriptExporter {
    pub fn new(provenance: ManuscriptProvenance) -> Self {
        Self { provenance }
    }

    pub fn export(
        &self,
        project: &PlotProject,
        format: ManuscriptFormat,
        output_path: impl AsRef<Path>,
    ) -> Result<ManuscriptExport> {
        match format {
            ManuscriptFormat::Markdown => self.export_markdown(project, output_path),
            ManuscriptFormat::Epub => self.export_epub(project, output_path),
            ManuscriptFormat::Docx => self.export_docx(project, output_path),
            ManuscriptFormat::Fb2 => self.export_fb2(project, output_path),
        }
    }

    pub fn export_markdown(
        &self,
        project: &PlotProject,
        output_path: impl AsRef<Path>,
    ) -> Result<ManuscriptExport> {
        let markdown = render_markdown(project);
        self.finish_export(
            project,
            output_path.as_ref(),
            markdown.into_bytes(),
            ManuscriptFormat::Markdown,
        )
    }

    pub fn export_epub(
        &self,
        project: &PlotProject,
        output_path: impl AsRef<Path>,
    ) -> Result<ManuscriptExport> {
        let path = output_path.as_ref();
        prepare_output(path)?;
        let file = File::create(path)
            .map_err(|error| BooksError::io(format!("creating {}", path.display()), error))?;
        let mut zip = ZipWriter::new(file);
        let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        zip.start_file("mimetype", stored)?;
        zip.write_all(b"application/epub+zip")
            .map_err(|error| BooksError::io("writing EPUB mimetype", error))?;
        zip.start_file("META-INF/container.xml", deflated)?;
        zip.write_all(EPUB_CONTAINER.as_bytes())
            .map_err(|error| BooksError::io("writing EPUB container", error))?;

        let cover = match detect_cover(path.parent().unwrap_or_else(|| Path::new(".")))? {
            Some((bytes, _)) => cover_for_epub(&bytes)?,
            None => default_cover()?,
        };
        zip.start_file("OEBPS/cover.webp", deflated)?;
        zip.write_all(&cover)?;
        zip.start_file("OEBPS/cover.xhtml", deflated)?;
        zip.write_all(b"<?xml version=\"1.0\" encoding=\"utf-8\"?><html xmlns=\"http://www.w3.org/1999/xhtml\"><head><title>Cover</title></head><body><img src=\"cover.webp\" alt=\"Cover\"/></body></html>")?;
        let drafts = ordered_drafts(project);
        zip.start_file("OEBPS/content.opf", deflated)?;
        zip.write_all(epub_package(project, &drafts).as_bytes())
            .map_err(|error| BooksError::io("writing EPUB package", error))?;
        zip.start_file("OEBPS/nav.xhtml", deflated)?;
        zip.write_all(epub_navigation(project, &drafts).as_bytes())
            .map_err(|error| BooksError::io("writing EPUB navigation", error))?;
        for (index, draft) in drafts.iter().enumerate() {
            zip.start_file(format!("OEBPS/chapter-{}.xhtml", index + 1), deflated)?;
            zip.write_all(xhtml_chapter(project, draft).as_bytes())
                .map_err(|error| BooksError::io("writing EPUB chapter", error))?;
        }
        zip.finish()?;
        let bytes = fs::read(path)
            .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
        self.write_provenance(project, path, &bytes, ManuscriptFormat::Epub)
    }

    pub fn export_docx(
        &self,
        project: &PlotProject,
        output_path: impl AsRef<Path>,
    ) -> Result<ManuscriptExport> {
        let path = output_path.as_ref();
        prepare_output(path)?;
        let file = File::create(path)
            .map_err(|error| BooksError::io(format!("creating {}", path.display()), error))?;
        let mut zip = ZipWriter::new(file);
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, contents) in [
            ("[Content_Types].xml", DOCX_CONTENT_TYPES.to_owned()),
            ("_rels/.rels", DOCX_RELATIONSHIPS.to_owned()),
            ("docProps/core.xml", docx_core_properties(project)),
            ("word/document.xml", docx_document(project)),
            ("word/styles.xml", DOCX_STYLES.to_owned()),
            (
                "word/_rels/document.xml.rels",
                DOCX_DOCUMENT_RELATIONSHIPS.to_owned(),
            ),
        ] {
            zip.start_file(name, options)?;
            zip.write_all(contents.as_bytes()).map_err(|error| {
                BooksError::io(format!("writing DOCX package entry `{name}`"), error)
            })?;
        }
        zip.finish()?;
        let bytes = fs::read(path)
            .map_err(|error| BooksError::io(format!("reading {}", path.display()), error))?;
        self.write_provenance(project, path, &bytes, ManuscriptFormat::Docx)
    }

    pub fn export_fb2(
        &self,
        project: &PlotProject,
        output_path: impl AsRef<Path>,
    ) -> Result<ManuscriptExport> {
        let chapters = rendered_from_project(project);
        let cover_storage = detect_cover(
            output_path
                .as_ref()
                .parent()
                .unwrap_or_else(|| Path::new(".")),
        )?
        .map(|(bytes, _)| bytes);
        let document = Fb2Book {
            title: &project.title,
            language: &project.language,
            author: "",
            genre: &project.genre,
            synopsis: &project.premise,
            chapters: &chapters,
            cover: cover_storage.as_deref(),
        };
        let bytes = render_fb2(&document);
        self.finish_export(
            project,
            output_path.as_ref(),
            bytes.into_bytes(),
            ManuscriptFormat::Fb2,
        )
    }

    fn finish_export(
        &self,
        project: &PlotProject,
        path: &Path,
        bytes: Vec<u8>,
        format: ManuscriptFormat,
    ) -> Result<ManuscriptExport> {
        prepare_output(path)?;
        fs::write(path, &bytes)
            .map_err(|error| BooksError::io(format!("writing {}", path.display()), error))?;
        self.write_provenance(project, path, &bytes, format)
    }

    fn write_provenance(
        &self,
        project: &PlotProject,
        path: &Path,
        bytes: &[u8],
        format: ManuscriptFormat,
    ) -> Result<ManuscriptExport> {
        let sha256 = hex::encode(Sha256::digest(bytes));
        let project_bytes = serde_json::to_vec(project)?;
        let mut source_hashes = BTreeMap::new();
        source_hashes.insert(
            "plot_project".into(),
            hex::encode(Sha256::digest(&project_bytes)),
        );
        let mut parameters = BTreeMap::<String, Value>::new();
        parameters.insert("format".into(), json!(format));
        parameters.insert("project_id".into(), json!(project.id));
        parameters.insert("chapter_count".into(), json!(project.drafts.len()));
        parameters.insert("language".into(), json!(project.language));
        let record = ProvenanceRecord::new(
            self.provenance.app_version.clone(),
            "books",
            MediaKind::Document,
            self.provenance.model_id.clone(),
            self.provenance.model_sha256.clone(),
            hex::encode(Sha256::digest(project.premise.as_bytes())),
            parameters,
            source_hashes,
            self.provenance.license.clone(),
        );
        let provenance_path = record.write_sidecar(path)?;
        Ok(ManuscriptExport {
            output_path: path.to_path_buf(),
            provenance_path,
            sha256,
        })
    }
}

pub fn render_markdown(project: &PlotProject) -> String {
    let mut output = format!("# {}\n", project.title.trim());
    if !project.genre.trim().is_empty() {
        output.push_str(&format!("\n*{}*\n", project.genre.trim()));
    }
    for draft in ordered_drafts(project) {
        output.push_str(&format!("\n## {}\n\n", draft.title.trim()));
        output.push_str(draft.content.trim());
        output.push('\n');
    }
    output
}

fn ordered_drafts(project: &PlotProject) -> Vec<&ChapterDraft> {
    let mut drafts: Vec<_> = project.drafts.iter().collect();
    drafts.sort_by_key(|draft| draft.order);
    drafts
}

fn epub_package(project: &PlotProject, drafts: &[&ChapterDraft]) -> String {
    let mut manifest = String::new();
    let mut spine = String::new();
    for index in 0..drafts.len() {
        let id = format!("chapter{}", index + 1);
        manifest.push_str(&format!(
            "<item id=\"{id}\" href=\"chapter-{}.xhtml\" media-type=\"application/xhtml+xml\"/>\n",
            index + 1
        ));
        spine.push_str(&format!("<itemref idref=\"{id}\"/>\n"));
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<package xmlns=\"http://www.idpf.org/2007/opf\" version=\"3.0\" unique-identifier=\"book-id\" xml:lang=\"{language}\"><metadata xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:identifier id=\"book-id\">urn:uuid:{id}</dc:identifier><dc:title>{title}</dc:title><dc:language>{language}</dc:language><dc:creator>Unknown</dc:creator><meta property=\"dcterms:modified\">{modified}</meta></metadata><manifest><item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/><item id=\"cover-image\" href=\"cover.webp\" media-type=\"image/webp\" properties=\"cover-image\"/><item id=\"cover-page\" href=\"cover.xhtml\" media-type=\"application/xhtml+xml\"/>\n{manifest}</manifest><spine>{spine}<itemref idref=\"cover-page\"/></spine></package>",
        id = project.id,
        title = xml_escape(&project.title),
        language = xml_escape(&project.language),
        modified = Utc::now().format("%Y-%m-%dT%H:%M:%SZ"),
    )
}

fn epub_navigation(project: &PlotProject, drafts: &[&ChapterDraft]) -> String {
    let mut items = String::new();
    for (index, draft) in drafts.iter().enumerate() {
        items.push_str(&format!(
            "<li><a href=\"chapter-{}.xhtml\">{}</a></li>",
            index + 1,
            xml_escape(&draft.title)
        ));
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<html xmlns=\"http://www.w3.org/1999/xhtml\" xmlns:epub=\"http://www.idpf.org/2007/ops\" lang=\"{language}\" xml:lang=\"{language}\"><head><title>{title}</title></head><body><nav epub:type=\"toc\"><h1>{title}</h1><ol>{items}</ol></nav></body></html>",
        title = xml_escape(&project.title),
        language = xml_escape(&project.language),
    )
}

fn xhtml_chapter(project: &PlotProject, draft: &ChapterDraft) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<html xmlns=\"http://www.w3.org/1999/xhtml\" lang=\"{language}\" xml:lang=\"{language}\"><head><title>{title}</title></head><body><section><h1>{title}</h1>{content}</section></body></html>",
        language = xml_escape(&project.language),
        title = xml_escape(&draft.title),
        content = xhtml_content(&draft.content),
    )
}

fn xhtml_content(content: &str) -> String {
    manuscript_paragraphs(content)
        .into_iter()
        .map(|paragraph| format!("<p>{}</p>", xhtml_lines(&paragraph)))
        .collect()
}

fn xhtml_lines(text: &str) -> String {
    text.lines()
        .map(xml_escape)
        .collect::<Vec<_>>()
        .join("<br/>")
}

fn docx_document(project: &PlotProject) -> String {
    let mut body = format!(
        "<w:p><w:pPr><w:pStyle w:val=\"Title\"/></w:pPr><w:r><w:t>{}</w:t></w:r></w:p>",
        xml_escape(&project.title)
    );
    for draft in ordered_drafts(project) {
        body.push_str(&format!(
            "<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr><w:r><w:t>{}</w:t></w:r></w:p>",
            xml_escape(&draft.title)
        ));
        for paragraph in manuscript_paragraphs(&draft.content) {
            body.push_str("<w:p>");
            for (index, line) in paragraph.lines().enumerate() {
                if index > 0 {
                    body.push_str("<w:r><w:br/></w:r>");
                }
                body.push_str(&format!(
                    "<w:r><w:t xml:space=\"preserve\">{}</w:t></w:r>",
                    xml_escape(line)
                ));
            }
            body.push_str("</w:p>");
        }
    }
    body.push_str("<w:sectPr><w:pgSz w:w=\"11906\" w:h=\"16838\"/><w:pgMar w:top=\"1440\" w:right=\"1440\" w:bottom=\"1440\" w:left=\"1440\"/></w:sectPr>");
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>{body}</w:body></w:document>"
    )
}

fn docx_core_properties(project: &PlotProject) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><cp:coreProperties xmlns:cp=\"http://schemas.openxmlformats.org/package/2006/metadata/core-properties\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\" xmlns:dcterms=\"http://purl.org/dc/terms/\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"><dc:title>{}</dc:title><dc:language>{}</dc:language><dcterms:modified xsi:type=\"dcterms:W3CDTF\">{}</dcterms:modified></cp:coreProperties>",
        xml_escape(&project.title),
        xml_escape(&project.language),
        Utc::now().to_rfc3339()
    )
}

fn manuscript_paragraphs(content: &str) -> Vec<String> {
    let normalized = content.replace("\r\n", "\n").replace('\r', "\n");
    let mut paragraphs = Vec::new();
    let mut current = Vec::new();
    for line in normalized.lines() {
        if line.trim().is_empty() {
            if !current.is_empty() {
                paragraphs.push(current.join("\n"));
                current.clear();
            }
        } else {
            current.push(line.trim());
        }
    }
    if !current.is_empty() {
        paragraphs.push(current.join("\n"));
    }
    paragraphs
}

fn xml_escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn prepare_output(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Err(BooksError::invalid_input(
            "manuscript output",
            "the output path is empty",
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| BooksError::io(format!("creating {}", parent.display()), error))?;
    }
    Ok(())
}

const EPUB_CONTAINER: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><container version=\"1.0\" xmlns=\"urn:oasis:names:tc:opendocument:xmlns:container\"><rootfiles><rootfile full-path=\"OEBPS/content.opf\" media-type=\"application/oebps-package+xml\"/></rootfiles></container>";

const DOCX_CONTENT_TYPES: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\"><Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/><Default Extension=\"xml\" ContentType=\"application/xml\"/><Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/><Override PartName=\"/word/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml\"/><Override PartName=\"/docProps/core.xml\" ContentType=\"application/vnd.openxmlformats-package.core-properties+xml\"/></Types>";

const DOCX_RELATIONSHIPS: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/><Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties\" Target=\"docProps/core.xml\"/></Relationships>";

const DOCX_DOCUMENT_RELATIONSHIPS: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/></Relationships>";

const DOCX_STYLES: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:styles xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:style w:type=\"paragraph\" w:default=\"1\" w:styleId=\"Normal\"><w:name w:val=\"Normal\"/></w:style><w:style w:type=\"paragraph\" w:styleId=\"Title\"><w:name w:val=\"Title\"/><w:basedOn w:val=\"Normal\"/><w:pPr><w:jc w:val=\"center\"/></w:pPr><w:rPr><w:b/><w:sz w:val=\"36\"/></w:rPr></w:style><w:style w:type=\"paragraph\" w:styleId=\"Heading1\"><w:name w:val=\"heading 1\"/><w:basedOn w:val=\"Normal\"/><w:next w:val=\"Normal\"/><w:pPr><w:outlineLvl w:val=\"0\"/></w:pPr><w:rPr><w:b/><w:sz w:val=\"28\"/></w:rPr></w:style></w:styles>";

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use uuid::Uuid;

use crate::plotweaver::domain::{normalize_formats, ExportFormat, Gender};
use crate::plotweaver::vxbook::{
    even_utc_now, legacy_pair, make_character, name_key, narrator_speaker, with_given_aliases,
    write_vxbook, BlockKind, VxBlock, VxChapter, VxPart, VxSpeaker, Vxbook,
};

const FB2_NAMESPACE: &str = "http://www.gribuser.ru/xml/fictionbook/2.0";
const XLINK_NAMESPACE: &str = "http://www.w3.org/1999/xlink";
const FALLBACK_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4,
    0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xfc, 0xcf, 0xc0, 0x50,
    0x0f, 0x00, 0x04, 0x85, 0x01, 0x80, 0x90, 0xa9, 0x8c, 0x10, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedPart {
    pub speaker: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedParagraph {
    pub text: String,
    pub speaker: String,
    pub gender: Gender,
    #[serde(default)]
    pub parts: Vec<RenderedPart>,
}

impl RenderedParagraph {
    pub fn new(text: impl Into<String>, speaker: impl Into<String>, gender: Gender) -> Self {
        Self {
            text: text.into(),
            speaker: speaker.into(),
            gender,
            parts: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedChapter {
    pub id: String,
    pub title: String,
    pub paragraphs: Vec<RenderedParagraph>,
}

impl RenderedChapter {
    pub fn new(title: impl Into<String>, paragraphs: Vec<RenderedParagraph>) -> Self {
        Self {
            id: String::new(),
            title: title.into(),
            paragraphs,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Fb2Book<'a> {
    pub title: &'a str,
    pub language: &'a str,
    pub author: &'a str,
    pub genre: &'a str,
    pub synopsis: &'a str,
    pub chapters: &'a [RenderedChapter],
    pub cover: Option<&'a [u8]>,
}

#[derive(Debug, Clone)]
pub struct ExportBundle<'a> {
    pub title: &'a str,
    pub language: &'a str,
    pub chapters: &'a [RenderedChapter],
    pub overlap: &'a Value,
    pub author: &'a str,
    pub genre: &'a str,
    pub synopsis: &'a str,
    pub formats: &'a [ExportFormat],
    pub created: &'a str,
    pub speakers: &'a [VxSpeaker],
}

pub fn speaker_mark(speaker: &str, gender: Gender) -> String {
    if speaker.trim().is_empty() || speaker.trim().eq_ignore_ascii_case("NARRATOR") {
        return "NARRATOR".into();
    }
    match gender {
        Gender::Male => format!("MALE: {speaker}"),
        Gender::Female => format!("FEMALE: {speaker}"),
        Gender::Unspecified => "NARRATOR".into(),
    }
}

pub fn render_book_markdown(chapters: &[RenderedChapter]) -> (String, String) {
    let mut blocks = Vec::new();
    let mut marks = Vec::new();
    for chapter in chapters {
        blocks.push(format!(
            "# {}",
            if chapter.title.trim().is_empty() {
                "Chapter"
            } else {
                chapter.title.trim()
            }
        ));
        for paragraph in &chapter.paragraphs {
            let text = paragraph.text.trim();
            if text.is_empty() {
                continue;
            }
            blocks.push(text.into());
            marks.push(format!(
                "{}. {}",
                marks.len() + 1,
                speaker_mark(&paragraph.speaker, paragraph.gender)
            ));
        }
    }
    let markdown = blocks.join("\n\n") + "\n";
    let marks = if marks.is_empty() {
        String::new()
    } else {
        marks.join("\n") + "\n"
    };
    (markdown, marks)
}

pub fn fb2_genre(raw: &str, language: &str) -> String {
    let key = raw
        .replace('_', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let underscored = key.replace(' ', "_");
    if is_fb2_code(&underscored) {
        return underscored;
    }
    if matches!(key.as_str(), "fantasy" | "фэнтези") {
        return if language == "ru" {
            "russian_fantasy"
        } else {
            "foreign_fantasy"
        }
        .into();
    }
    let aliases = [
        ("science fiction", "sf"),
        ("sci-fi", "sf"),
        ("scifi", "sf"),
        ("фантастика", "sf"),
        ("научная фантастика", "sf"),
        ("space", "sf_space"),
        ("space opera", "sf_space"),
        ("космос", "sf_space"),
        ("космическая фантастика", "sf_space"),
        ("horror", "sf_horror"),
        ("ужасы", "sf_horror"),
        ("detective", "detective"),
        ("mystery", "detective"),
        ("детектив", "detective"),
        ("thriller", "thriller"),
        ("триллер", "thriller"),
        ("romance", "love_contemporary"),
        ("humor", "humor_prose"),
        ("humour", "humor_prose"),
        ("юмор", "humor_prose"),
        ("history", "prose_history"),
        ("historical", "prose_history"),
        ("история", "prose_history"),
        ("short story", "short_story"),
        ("adventure", "adventure"),
        ("приключения", "adventure"),
    ];
    if let Some((_, code)) = aliases.iter().find(|(alias, _)| *alias == key) {
        return (*code).into();
    }
    for (token, code) in [
        ("sf_space", "sf_space"),
        ("space", "sf_space"),
        ("космос", "sf_space"),
        ("марс", "sf_space"),
        ("mars", "sf_space"),
        ("horror", "sf_horror"),
        ("ужас", "sf_horror"),
        ("detective", "detective"),
        ("детектив", "detective"),
        ("thriller", "thriller"),
        (
            "fantasy",
            if language == "ru" {
                "russian_fantasy"
            } else {
                "foreign_fantasy"
            },
        ),
        ("фэнтези", "russian_fantasy"),
        ("science", "sf"),
        ("фантаст", "sf"),
        ("humor", "humor_prose"),
        ("юмор", "humor_prose"),
        ("romance", "love_contemporary"),
        ("histori", "prose_history"),
        ("истор", "prose_history"),
    ] {
        if key.contains(token) {
            return code.into();
        }
    }
    "narrative".into()
}

fn is_fb2_code(code: &str) -> bool {
    matches!(
        code,
        "sf" | "sf_space"
            | "sf_horror"
            | "sf_action"
            | "sf_epic"
            | "sf_heroic"
            | "sf_detective"
            | "sf_cyberpunk"
            | "sf_social"
            | "russian_fantasy"
            | "foreign_fantasy"
            | "detective"
            | "thriller"
            | "love_contemporary"
            | "humor_prose"
            | "prose_history"
            | "short_story"
            | "adventure"
            | "narrative"
    )
}

pub fn write_fb2(path: impl AsRef<Path>, book: &Fb2Book<'_>) -> Result<()> {
    let path = path.as_ref();
    prepare_output(path)?;
    fs::write(path, render_fb2(book))
        .map_err(|error| BooksError::io(format!("writing {}", path.display()), error))
}

pub fn render_fb2(book: &Fb2Book<'_>) -> String {
    let title = xml_text(book.title);
    let title = if title.is_empty() {
        "Untitled".into()
    } else {
        title
    };
    let mut output = format!("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<FictionBook xmlns=\"{FB2_NAMESPACE}\" xmlns:l=\"{XLINK_NAMESPACE}\">\n  <description>\n    <title-info>\n      <genre>{}</genre>\n", fb2_genre(book.genre, book.language));
    output.push_str(&fb2_author(book.author, 6));
    output.push_str(&format!(
        "\n      <book-title>{}</book-title>\n",
        xml_escape(&title)
    ));
    let annotations = annotation_paragraphs(book.synopsis);
    if !annotations.is_empty() {
        output.push_str("      <annotation>\n");
        for paragraph in annotations {
            output.push_str(&format!("        <p>{}</p>\n", xml_escape(&paragraph)));
        }
        output.push_str("      </annotation>\n");
    }
    output.push_str("      <coverpage><image l:type=\"simple\" l:href=\"#cover\"/></coverpage>\n");
    output.push_str(&format!(
        "      <lang>{}</lang>\n    </title-info>\n    <document-info>\n",
        xml_escape(if book.language.is_empty() {
            "ru"
        } else {
            book.language
        })
    ));
    output.push_str("      <author><nickname>MEAIS</nickname></author>\n");
    output.push_str(&format!(
        "      <program-used>MEAIS {}</program-used>\n",
        env!("CARGO_PKG_VERSION")
    ));
    let today = Utc::now().date_naive();
    output.push_str(&format!("      <date value=\"{today}\">{today}</date>\n      <id>{}</id>\n      <version>1.0</version>\n    </document-info>\n  </description>\n  <body>\n", Uuid::new_v4()));
    if book.chapters.is_empty() {
        output.push_str("    <section><title><p>Chapter</p></title><empty-line/></section>\n");
    } else {
        for chapter in book.chapters {
            output.push_str(&format!(
                "    <section>\n      <title><p>{}</p></title>\n",
                xml_escape(&nonempty_xml(&chapter.title, "Chapter"))
            ));
            let mut any = false;
            for paragraph in &chapter.paragraphs {
                let text = xml_text(&paragraph.text);
                if !text.is_empty() {
                    any = true;
                    output.push_str(&format!("      <p>{}</p>\n", xml_escape(&text)));
                }
            }
            if !any {
                output.push_str("      <empty-line/>\n");
            }
            output.push_str("    </section>\n");
        }
    }
    let (cover, mime) = fb2_cover(book.cover);
    let encoded = BASE64.encode(cover);
    output.push_str(&format!(
        "  </body>\n  <binary id=\"cover\" content-type=\"{mime}\">\n"
    ));
    for chunk in encoded.as_bytes().chunks(76) {
        output.push_str("    ");
        output.push_str(std::str::from_utf8(chunk).expect("base64 is ASCII"));
        output.push('\n');
    }
    output.push_str("  </binary>\n</FictionBook>\n");
    output
}

fn fb2_cover(cover: Option<&[u8]>) -> (Vec<u8>, &'static str) {
    match cover {
        Some(bytes) => {
            cover_for_fb2(bytes).unwrap_or_else(|_| (FALLBACK_PNG.to_vec(), "image/png"))
        }
        None => (FALLBACK_PNG.to_vec(), "image/png"),
    }
}

fn fb2_author(author: &str, indent: usize) -> String {
    let author = xml_text(author);
    let words = if author.is_empty() {
        vec!["MEAIS".into()]
    } else {
        author.split_whitespace().map(str::to_owned).collect()
    };
    let pad = " ".repeat(indent);
    match words.len() {
        2 => format!("{pad}<author><first-name>{}</first-name><last-name>{}</last-name></author>", xml_escape(&words[0]), xml_escape(&words[1])),
        3 => format!("{pad}<author><first-name>{}</first-name><middle-name>{}</middle-name><last-name>{}</last-name></author>", xml_escape(&words[0]), xml_escape(&words[1]), xml_escape(&words[2])),
        _ => format!("{pad}<author><nickname>{}</nickname></author>", xml_escape(&words.join(" "))),
    }
}

fn annotation_paragraphs(synopsis: &str) -> Vec<String> {
    synopsis
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .trim()
        .split("\n\n")
        .filter_map(|block| {
            let text = block
                .lines()
                .map(|line| line.trim().trim_start_matches('#').trim())
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let text = xml_text(&text);
            (!text.is_empty()).then_some(text)
        })
        .collect()
}

pub fn write_epub(
    path: impl AsRef<Path>,
    title: &str,
    language: &str,
    chapters: &[RenderedChapter],
    author: &str,
) -> Result<()> {
    let path = path.as_ref();
    prepare_output(path)?;
    let file = File::create(path)
        .map_err(|error| BooksError::io(format!("creating {}", path.display()), error))?;
    let mut zip = ZipWriter::new(file);
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    zip.start_file("mimetype", stored)?;
    zip.write_all(b"application/epub+zip")?;
    zip.start_file("META-INF/container.xml", deflated)?;
    zip.write_all(br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="EPUB/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#)?;
    let mut manifest = String::new();
    let mut spine = String::new();
    let mut navigation = String::new();
    let effective = if chapters.is_empty() {
        vec![RenderedChapter::new("Chapter", Vec::new())]
    } else {
        chapters.to_vec()
    };
    for (index, chapter) in effective.iter().enumerate() {
        let filename = format!("ch{:02}.xhtml", index + 1);
        manifest.push_str(&format!(
            "<item id=\"ch{}\" href=\"{}\" media-type=\"application/xhtml+xml\"/>",
            index + 1,
            filename
        ));
        spine.push_str(&format!("<itemref idref=\"ch{}\"/>", index + 1));
        navigation.push_str(&format!(
            "<li><a href=\"{}\">{}</a></li>",
            filename,
            xml_escape(&chapter.title)
        ));
        zip.start_file(format!("EPUB/{filename}"), deflated)?;
        let body = chapter
            .paragraphs
            .iter()
            .filter(|paragraph| !paragraph.text.trim().is_empty())
            .map(|paragraph| format!("<p>{}</p>", xml_escape(&xml_text(&paragraph.text))))
            .collect::<String>();
        zip.write_all(format!("<?xml version=\"1.0\" encoding=\"utf-8\"?><html xmlns=\"http://www.w3.org/1999/xhtml\" lang=\"{language}\"><head><title>{}</title></head><body><h1>{}</h1>{body}</body></html>", xml_escape(&chapter.title), xml_escape(&chapter.title)).as_bytes())?;
    }
    zip.start_file("EPUB/cover.webp", deflated)?;
    let cover = match detect_cover(path.parent().unwrap_or_else(|| Path::new(".")))? {
        Some((bytes, _)) => cover_for_epub(&bytes)?,
        None => default_cover()?,
    };
    zip.write_all(&cover)?;
    zip.start_file("EPUB/nav.xhtml", deflated)?;
    zip.write_all(format!("<?xml version=\"1.0\" encoding=\"utf-8\"?><html xmlns=\"http://www.w3.org/1999/xhtml\" xmlns:epub=\"http://www.idpf.org/2007/ops\" lang=\"{language}\"><head><title>{}</title></head><body><nav epub:type=\"toc\"><h1>{}</h1><ol>{navigation}</ol></nav></body></html>", xml_escape(title), xml_escape(title)).as_bytes())?;
    zip.start_file("EPUB/content.opf", deflated)?;
    zip.write_all(format!("<?xml version=\"1.0\" encoding=\"utf-8\"?><package xmlns=\"http://www.idpf.org/2007/opf\" version=\"3.0\" unique-identifier=\"book-id\"><metadata xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:identifier id=\"book-id\">urn:uuid:{}</dc:identifier><dc:title>{}</dc:title><dc:language>{}</dc:language><dc:creator>{}</dc:creator><meta property=\"dcterms:modified\">{}</meta></metadata><manifest><item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/><item id=\"cover\" href=\"cover.webp\" media-type=\"image/webp\" properties=\"cover-image\"/>{manifest}</manifest><spine>{spine}</spine></package>", Uuid::new_v4(), xml_escape(title), xml_escape(language), xml_escape(if author.trim().is_empty() { "MEAIS" } else { author }), Utc::now().format("%Y-%m-%dT%H:%M:%SZ")).as_bytes())?;
    zip.finish()?;
    Ok(())
}

pub fn write_docx(path: impl AsRef<Path>, chapters: &[RenderedChapter]) -> Result<()> {
    let path = path.as_ref();
    prepare_output(path)?;
    let file = File::create(path)
        .map_err(|error| BooksError::io(format!("creating {}", path.display()), error))?;
    let mut zip = ZipWriter::new(file);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    let mut body = String::new();
    for chapter in chapters {
        body.push_str(&format!(
            "<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr><w:r><w:t>{}</w:t></w:r></w:p>",
            xml_escape(&chapter.title)
        ));
        for paragraph in &chapter.paragraphs {
            if !paragraph.text.trim().is_empty() {
                body.push_str(&format!(
                    "<w:p><w:r><w:t xml:space=\"preserve\">{}</w:t></w:r></w:p>",
                    xml_escape(&xml_text(&paragraph.text))
                ));
            }
        }
    }
    for (name, contents) in [
        ("[Content_Types].xml", DOCX_CONTENT_TYPES),
        ("_rels/.rels", DOCX_RELATIONSHIPS),
        ("word/styles.xml", DOCX_STYLES),
        ("word/_rels/document.xml.rels", DOCX_DOCUMENT_RELATIONSHIPS),
    ] {
        zip.start_file(name, options)?;
        zip.write_all(contents.as_bytes())?;
    }
    zip.start_file("word/document.xml", options)?;
    zip.write_all(format!("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>{body}<w:sectPr/></w:body></w:document>").as_bytes())?;
    zip.finish()?;
    Ok(())
}

pub fn bind_rendered(
    chapters: &[RenderedChapter],
    cards: &[VxSpeaker],
) -> (Vec<VxChapter>, Vec<VxSpeaker>) {
    let people = std::iter::once(narrator_speaker())
        .chain(cards.iter().cloned())
        .collect::<Vec<_>>();
    let mut by_key = BTreeMap::new();
    for speaker in &people {
        if !speaker.name.is_empty() {
            by_key
                .entry(name_key(&speaker.name))
                .or_insert_with(|| speaker.clone());
        }
        for alias in &speaker.aliases {
            by_key
                .entry(name_key(alias))
                .or_insert_with(|| speaker.clone());
        }
    }
    let mut used = people
        .iter()
        .map(|speaker| speaker.id.clone())
        .collect::<std::collections::BTreeSet<_>>();
    let mut extras = Vec::new();
    let mut resolve = |name: &str, gender: Gender| -> Option<String> {
        let key = name_key(name);
        if key.is_empty() || key == "narrator" || name.trim().eq_ignore_ascii_case("NARRATOR") {
            return None;
        }
        if let Some(found) = by_key.get(&key) {
            return Some(found.id.clone());
        }
        let created = make_character(
            name,
            match gender {
                Gender::Male => "male",
                Gender::Female => "female",
                Gender::Unspecified => "unspecified",
            },
            &mut used,
            "unspecified",
            Vec::new(),
            None,
        );
        let id = created.id.clone();
        by_key.insert(name_key(&created.name), created.clone());
        extras.push(created);
        Some(id)
    };
    let mut vx_chapters = Vec::new();
    for (index, chapter) in chapters.iter().enumerate() {
        let mut blocks = Vec::new();
        for paragraph in &chapter.paragraphs {
            let parts = paragraph
                .parts
                .iter()
                .map(|part| {
                    VxPart::new(
                        &part.text,
                        part.speaker
                            .as_deref()
                            .map(|speaker| resolve(speaker, Gender::Unspecified))
                            .unwrap_or(None),
                        part.speaker.as_ref().map(|_| "auto".into()),
                    )
                })
                .collect::<Vec<_>>();
            if paragraph.text.trim().is_empty() && parts.is_empty() {
                continue;
            }
            let speaker_id = resolve(&paragraph.speaker, paragraph.gender);
            blocks.push(VxBlock {
                kind: BlockKind::Paragraph,
                text: paragraph.text.clone(),
                speaker_id: speaker_id.clone(),
                src: speaker_id.map(|_| "auto".into()),
                conf: None,
                parts,
            });
        }
        vx_chapters.push(VxChapter::new(
            if chapter.id.is_empty() {
                format!("ch{:02}", index + 1)
            } else {
                chapter.id.clone()
            },
            &chapter.title,
            blocks,
        ));
    }
    drop(resolve);
    (
        vx_chapters,
        with_given_aliases(&people.into_iter().chain(extras).collect::<Vec<_>>()),
    )
}

pub fn write_bundle(
    directory: impl AsRef<Path>,
    bundle: &ExportBundle<'_>,
) -> Result<(String, String)> {
    let directory = directory.as_ref();
    fs::create_dir_all(directory)
        .map_err(|error| BooksError::io(format!("creating {}", directory.display()), error))?;
    let stamp = if bundle.created.is_empty() {
        even_utc_now()
    } else {
        bundle.created.into()
    };
    let (vx_chapters, vx_speakers) = bind_rendered(bundle.chapters, bundle.speakers);
    let document = Vxbook {
        title: bundle.title.into(),
        author: bundle.author.into(),
        language: bundle.language.into(),
        chapters: vx_chapters,
        speakers: vx_speakers,
        created: stamp,
        synopsis: bundle.synopsis.into(),
        cover: None,
    };
    write_vxbook(directory.join("book.vxbook"), &document)?;
    let (markdown, _) = render_book_markdown(bundle.chapters);
    let selected = normalize_formats(bundle.formats.iter().copied());
    for format in selected {
        match format {
            ExportFormat::Epub => write_epub(
                directory.join("book.epub"),
                bundle.title,
                bundle.language,
                bundle.chapters,
                bundle.author,
            )?,
            ExportFormat::Fb2 => write_fb2(
                directory.join("book.fb2"),
                &Fb2Book {
                    title: bundle.title,
                    language: bundle.language,
                    author: bundle.author,
                    genre: bundle.genre,
                    synopsis: bundle.synopsis,
                    chapters: bundle.chapters,
                    cover: detect_cover(directory)?
                        .as_ref()
                        .map(|(bytes, _)| bytes.as_slice()),
                },
            )?,
            ExportFormat::Docx => write_docx(directory.join("book.docx"), bundle.chapters)?,
            ExportFormat::Markdown => fs::write(directory.join("book.md"), &markdown)
                .map_err(|error| BooksError::io("writing Markdown export", error))?,
            ExportFormat::SpeakerMarks => {
                let (plain, marks) = legacy_pair(directory.join("book.vxbook"))?;
                let audio = directory.join("audiobook");
                fs::create_dir_all(&audio)
                    .map_err(|error| BooksError::io("creating audiobook export", error))?;
                fs::write(audio.join("book.md"), plain)
                    .map_err(|error| BooksError::io("writing audiobook text", error))?;
                fs::write(audio.join("speaker-marks.txt"), marks)
                    .map_err(|error| BooksError::io("writing speaker marks", error))?;
            }
        }
    }
    let mut overlap = serde_json::to_vec_pretty(bundle.overlap)?;
    overlap.push(b'\n');
    fs::write(directory.join("overlap-report.json"), overlap)
        .map_err(|error| BooksError::io("writing overlap report", error))?;
    let marks = if bundle.formats.contains(&ExportFormat::SpeakerMarks) {
        legacy_pair(directory.join("book.vxbook"))?.1
    } else {
        String::new()
    };
    Ok((markdown, marks))
}

pub fn publish_exports(source: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<()> {
    let source = source.as_ref();
    let dest = dest.as_ref();
    if source == dest {
        return Ok(());
    }
    fs::create_dir_all(dest)
        .map_err(|error| BooksError::io("creating export destination", error))?;
    for name in [
        "book.md",
        "book.docx",
        "book.epub",
        "book.fb2",
        "book.vxbook",
        "book.sound.vxbook",
        "overlap-report.json",
    ] {
        let item = source.join(name);
        if item.is_file() {
            fs::copy(&item, dest.join(name))
                .map_err(|error| BooksError::io(format!("publishing {name}"), error))?;
        }
    }
    let audio = source.join("audiobook");
    if audio.is_dir() {
        let target = dest.join("audiobook");
        fs::create_dir_all(&target)
            .map_err(|error| BooksError::io("creating audiobook destination", error))?;
        for entry in fs::read_dir(audio)
            .map_err(|error| BooksError::io("reading audiobook exports", error))?
        {
            let entry =
                entry.map_err(|error| BooksError::io("reading audiobook exports", error))?;
            if entry.path().is_file() {
                fs::copy(entry.path(), target.join(entry.file_name()))
                    .map_err(|error| BooksError::io("publishing audiobook export", error))?;
            }
        }
    }
    Ok(())
}

pub fn export_output_names(formats: &[ExportFormat], sound: bool) -> Vec<String> {
    let mut names = vec!["book.vxbook".into(), "overlap-report.json".into()];
    for format in normalize_formats(formats.iter().copied()) {
        names.extend(match format {
            ExportFormat::Epub => vec!["book.epub".into()],
            ExportFormat::Fb2 => vec!["book.fb2".into()],
            ExportFormat::Docx => vec!["book.docx".into()],
            ExportFormat::Markdown => vec!["book.md".into()],
            ExportFormat::SpeakerMarks => vec![
                "audiobook/book.md".into(),
                "audiobook/speaker-marks.txt".into(),
            ],
        });
    }
    if sound {
        names.push("book.sound.vxbook".into());
    }
    names
}

fn rendered_from_project(project: &PlotProject) -> Vec<RenderedChapter> {
    ordered_drafts(project)
        .into_iter()
        .map(|draft| RenderedChapter {
            id: format!("ch{:02}", draft.order + 1),
            title: draft.title.clone(),
            paragraphs: vec![RenderedParagraph::new(
                &draft.content,
                "NARRATOR",
                Gender::Unspecified,
            )],
        })
        .collect()
}

fn xml_text(text: &str) -> String {
    text.chars()
        .filter(|character| !matches!(*character as u32, 0x00..=0x08 | 0x0b | 0x0c | 0x0e..=0x1f))
        .collect::<String>()
        .trim()
        .into()
}

fn nonempty_xml(text: &str, default: &str) -> String {
    let text = xml_text(text);
    if text.is_empty() {
        default.into()
    } else {
        text
    }
}

#[cfg(test)]
mod export_depth_tests {
    use super::*;
    use crate::plotweaver::vxbook::{write_vxbook, Vxbook};

    #[test]
    fn epub_and_vxbook_discover_webp_covers() {
        let root = std::env::temp_dir().join(format!("meais-cover-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let cover = default_cover().unwrap();
        let path = root.join("cover.webp");
        std::fs::write(&path, cover).unwrap();
        let output = root.join("book.epub");
        write_epub(&output, "Cover", "en", &[], "Author").unwrap();
        let mut zip = zip::ZipArchive::new(File::open(&output).unwrap()).unwrap();
        assert!(zip.by_name("EPUB/cover.webp").is_ok());
        let mut document = Vxbook::new("Cover", "en");
        document.author = "Author".into();
        let vxbook = root.join("book.vxbook");
        write_vxbook(&vxbook, &document).unwrap();
        let mut zip = zip::ZipArchive::new(File::open(&vxbook).unwrap()).unwrap();
        assert!(zip.by_name("cover.webp").is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn plotweaver_epub_manifest_includes_a_webp_cover() {
        let package = epub_package(&PlotProject::new("Test", "Premise"), &[]);
        assert!(package.contains("href=\"cover.webp\" media-type=\"image/webp\""));
        assert!(package.contains("<itemref idref=\"cover-page\"/>"));
        assert!(package.ends_with("</package>"));
    }

    #[test]
    fn genre_codes_and_speaker_marks_match_legacy() {
        assert_eq!(fb2_genre("science fiction", "ru"), "sf");
        assert_eq!(fb2_genre("sf_space", "en"), "sf_space");
        assert_eq!(fb2_genre("fantasy", "ru"), "russian_fantasy");
        assert_eq!(fb2_genre("fantasy", "en"), "foreign_fantasy");
        assert_eq!(fb2_genre("", "ru"), "narrative");
        assert_eq!(speaker_mark("Илья", Gender::Male), "MALE: Илья");
        assert_eq!(speaker_mark("Анна", Gender::Female), "FEMALE: Анна");
        assert_eq!(speaker_mark("NARRATOR", Gender::Unspecified), "NARRATOR");
    }

    #[test]
    fn fb2_has_metadata_annotation_sections_and_cover() {
        let chapters = vec![
            RenderedChapter::new(
                "Глава 1",
                vec![RenderedParagraph::new(
                    "Корабль стоял.",
                    "NARRATOR",
                    Gender::Unspecified,
                )],
            ),
            RenderedChapter::new("Пустая", Vec::new()),
        ];
        let xml = render_fb2(&Fb2Book {
            title: "Пыль",
            language: "ru",
            author: "Илья Воронов",
            genre: "science fiction",
            synopsis: "# Заголовок\n\nСинопсис.",
            chapters: &chapters,
            cover: None,
        });
        assert!(xml.contains("<genre>sf</genre>"));
        assert!(xml.contains("<first-name>Илья</first-name>"));
        assert!(xml.contains("<last-name>Воронов</last-name>"));
        assert!(xml.contains("<annotation>"));
        assert!(xml.contains("l:href=\"#cover\""));
        assert!(xml.contains("<empty-line/>"));
        assert!(xml.contains("<binary id=\"cover\""));
    }
}
