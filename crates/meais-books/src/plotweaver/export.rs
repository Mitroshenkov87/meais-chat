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
use crate::plotweaver::workflow::ChapterDraft;
use crate::{BooksError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManuscriptFormat {
    Markdown,
    Epub,
    Docx,
}

impl ManuscriptFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Epub => "epub",
            Self::Docx => "docx",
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
            ("word/_rels/document.xml.rels", DOCX_DOCUMENT_RELATIONSHIPS.to_owned()),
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
        source_hashes.insert("plot_project".into(), hex::encode(Sha256::digest(&project_bytes)));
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
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<package xmlns=\"http://www.idpf.org/2007/opf\" version=\"3.0\" unique-identifier=\"book-id\" xml:lang=\"{language}\"><metadata xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:identifier id=\"book-id\">urn:uuid:{id}</dc:identifier><dc:title>{title}</dc:title><dc:language>{language}</dc:language><dc:creator>Unknown</dc:creator><meta property=\"dcterms:modified\">{modified}</meta></metadata><manifest><item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n{manifest}</manifest><spine>{spine}</spine></package>",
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
        fs::create_dir_all(parent).map_err(|error| {
            BooksError::io(format!("creating {}", parent.display()), error)
        })?;
    }
    Ok(())
}

const EPUB_CONTAINER: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><container version=\"1.0\" xmlns=\"urn:oasis:names:tc:opendocument:xmlns:container\"><rootfiles><rootfile full-path=\"OEBPS/content.opf\" media-type=\"application/oebps-package+xml\"/></rootfiles></container>";

const DOCX_CONTENT_TYPES: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\"><Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/><Default Extension=\"xml\" ContentType=\"application/xml\"/><Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/><Override PartName=\"/word/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml\"/><Override PartName=\"/docProps/core.xml\" ContentType=\"application/vnd.openxmlformats-package.core-properties+xml\"/></Types>";

const DOCX_RELATIONSHIPS: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/><Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties\" Target=\"docProps/core.xml\"/></Relationships>";

const DOCX_DOCUMENT_RELATIONSHIPS: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/></Relationships>";

const DOCX_STYLES: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:styles xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:style w:type=\"paragraph\" w:default=\"1\" w:styleId=\"Normal\"><w:name w:val=\"Normal\"/></w:style><w:style w:type=\"paragraph\" w:styleId=\"Title\"><w:name w:val=\"Title\"/><w:basedOn w:val=\"Normal\"/><w:pPr><w:jc w:val=\"center\"/></w:pPr><w:rPr><w:b/><w:sz w:val=\"36\"/></w:rPr></w:style><w:style w:type=\"paragraph\" w:styleId=\"Heading1\"><w:name w:val=\"heading 1\"/><w:basedOn w:val=\"Normal\"/><w:next w:val=\"Normal\"/><w:pPr><w:outlineLvl w:val=\"0\"/></w:pPr><w:rPr><w:b/><w:sz w:val=\"28\"/></w:rPr></w:style></w:styles>";
