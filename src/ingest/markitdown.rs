//! Pure-`std` Universal Document-to-Markdown Pipeline (`microsoft/markitdown`-inspired,
//! 0 external crates, `#![forbid(unsafe_code)]`).
//!
//! Normalizes input metadata into [`StreamInfo`], routes raw byte streams through a priority-sorted
//! registry of [`DocumentConverter`] plugins (custom overrides supported via
//! [`MarkItDown::register_converter`]), and emits clean, LLM-ready [`DocumentConverterResult`]
//! Markdown across 10+ real-world formats:
//! - **Office & Publishing (via pure-`std` ZIP + XML):** `.docx`, `.xlsx`, `.pptx`, `.epub`, `.odt`/`.ods`/`.odp`
//! - **PDF Text-Stream Extractor:** `.pdf` (raw & `/FlateDecode` `zlib` streams, `BT..ET`, `ToUnicode` `CMap`, `/Info` metadata)
//! - **Web, Tabular, Feeds, Email & Archives:** `.html`/`.htm`, `.csv`/`.tsv`, `.xml`/`.rss`/`.atom`, `.eml` (MIME + Base64 + Quoted-Printable), and recursive `.zip` (depth/bomb-guarded).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::ingest::deflate_zip::{ZipArchive, ZipSafetyLimits, inflate_zlib, is_zip_magic};

/// High-priority tier for specific structured formats (lower numerical value = evaluated first).
pub const PRIORITY_SPECIFIC_FILE_FORMAT: i32 = 10;
/// Lower-priority tier for generic container or fallback converters (e.g., generic `.zip`).
pub const PRIORITY_GENERIC_FILE_FORMAT: i32 = 100;

/// Maximum recursive nesting depth for `.zip` archives.
const MAX_ZIP_RECURSION_DEPTH: usize = 2;

/// Normalized input metadata envelope (mirrors `microsoft/markitdown` `StreamInfo`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamInfo {
    /// Lowercase extension without leading dot (e.g., `"docx"`, `"pdf"`, `"html"`).
    pub extension: Option<String>,
    /// Optional MIME type (e.g., `"application/pdf"`, `"text/html"`).
    pub mimetype: Option<String>,
    /// Optional base filename (e.g., `"architecture.docx"`).
    pub filename: Option<String>,
    /// Optional local filesystem path.
    pub local_path: Option<String>,
    /// Optional source URL.
    pub url: Option<String>,
}

impl StreamInfo {
    /// Derives [`StreamInfo`] cleanly from a filesystem path.
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
            .filter(|e| !e.is_empty());
        let filename = path
            .file_name()
            .and_then(|f| f.to_str())
            .map(ToString::to_string);
        Self {
            extension,
            mimetype: None,
            filename,
            local_path: Some(path.to_string_lossy().replace('\\', "/")),
            url: None,
        }
    }

    /// Creates a [`StreamInfo`] from an explicit extension string (e.g., `"docx"` or `".pdf"`).
    #[must_use]
    pub fn from_extension(ext: &str) -> Self {
        let norm = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        Self {
            extension: if norm.is_empty() { None } else { Some(norm) },
            ..Self::default()
        }
    }

    fn ext_matches(&self, candidates: &[&str]) -> bool {
        self.extension
            .as_deref()
            .is_some_and(|e| candidates.iter().any(|c| e.eq_ignore_ascii_case(c)))
    }

    fn default_title(&self) -> String {
        if let Some(ref f) = self.filename {
            if let Some((stem, _)) = f.rsplit_once('.')
                && !stem.trim().is_empty()
            {
                return stem.replace(['_', '-'], " ");
            }
            return f.clone();
        }
        "Converted Document".to_string()
    }
}

/// Standardized Markdown + metadata result returned by every [`DocumentConverter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentConverterResult {
    /// Extracted or derived document title.
    pub title: String,
    /// Clean, LLM-ready Markdown content.
    pub markdown: String,
    /// Canonical detected format identifier (`"docx"`, `"xlsx"`, `"pptx"`, `"pdf"`, `"html"`, `"csv"`, `"eml"`, `"epub"`, `"xml"`, `"rss"`, `"odf"`, `"zip"`).
    pub format: String,
    /// Structured extracted metadata (`author`, `date`, `sheets`, `slides`, `pages`, `rows`, etc.).
    pub metadata: BTreeMap<String, String>,
    /// Non-fatal conversion diagnostics (e.g., scanned image-only PDF notice).
    pub warnings: Vec<String>,
}

/// Extensible plugin trait mirroring `microsoft/markitdown`'s `DocumentConverter` contract.
pub trait DocumentConverter: Send + Sync {
    /// Human-readable converter name.
    fn name(&self) -> &'static str;
    /// Evaluation priority (lower numbers run first; custom overrides can use negative priorities).
    fn priority(&self) -> i32;
    /// Returns `true` if this converter can handle `bytes` given `info`.
    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool;
    /// Converts `bytes` into clean structured Markdown.
    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        engine: &MarkItDown,
        depth: usize,
    ) -> Result<DocumentConverterResult>;
}

/// Priority-sorted universal document converter registry (pure `std` Rust).
pub struct MarkItDown {
    converters: Vec<Box<dyn DocumentConverter>>,
}

impl std::fmt::Debug for MarkItDown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.converters.iter().map(|c| c.name()).collect();
        f.debug_struct("MarkItDown")
            .field("converters", &names)
            .finish()
    }
}

impl Default for MarkItDown {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkItDown {
    /// Creates a [`MarkItDown`] engine pre-populated with all 11 built-in pure-`std` converters.
    #[must_use]
    pub fn new() -> Self {
        let mut engine = Self {
            converters: Vec::new(),
        };
        engine.register_converter(Box::new(DocxConverter));
        engine.register_converter(Box::new(XlsxConverter));
        engine.register_converter(Box::new(PptxConverter));
        engine.register_converter(Box::new(EpubConverter));
        engine.register_converter(Box::new(OdfConverter));
        engine.register_converter(Box::new(PdfConverter));
        engine.register_converter(Box::new(HtmlConverter));
        engine.register_converter(Box::new(CsvConverter));
        engine.register_converter(Box::new(EmlConverter));
        engine.register_converter(Box::new(XmlRssConverter));
        engine.register_converter(Box::new(ZipArchiveConverter));
        engine
    }

    /// Registers a custom [`DocumentConverter`] and keeps the registry sorted by `priority()`.
    pub fn register_converter(&mut self, converter: Box<dyn DocumentConverter>) {
        self.converters.push(converter);
        self.converters.sort_by_key(|c| c.priority());
    }

    /// Converts a local filesystem file to clean Markdown.
    pub fn convert_path(&self, path: &Path) -> Result<DocumentConverterResult> {
        let bytes = fs::read(path)?;
        let info = StreamInfo::from_path(path);
        self.convert_bytes(&bytes, &info)
    }

    /// Converts raw bytes with [`StreamInfo`] via the highest-priority accepting converter.
    pub fn convert_bytes(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
    ) -> Result<DocumentConverterResult> {
        self.convert_bytes_with_depth(bytes, info, 0)
    }

    fn convert_bytes_with_depth(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        depth: usize,
    ) -> Result<DocumentConverterResult> {
        for conv in &self.converters {
            if conv.accepts(bytes, info) {
                return conv.convert(bytes, info, self, depth);
            }
        }
        Err(WikiError::Parse(format!(
            "no MarkItDown converter matched extension={:?} filename={:?}",
            info.extension, info.filename
        )))
    }
}

/// Returns `true` when `path` has an extension handled natively by [`MarkItDown`] during `sync`.
#[must_use]
pub fn is_markitdown_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "docx"
            | "xlsx"
            | "pptx"
            | "pdf"
            | "html"
            | "htm"
            | "xhtml"
            | "csv"
            | "tsv"
            | "xml"
            | "rss"
            | "atom"
            | "eml"
            | "epub"
            | "odt"
            | "ods"
            | "odp"
    )
}

// ---------------------------------------------------------------------------
// 1. DOCX Converter (ZIP + word/document.xml + docProps/core.xml)
// ---------------------------------------------------------------------------

struct DocxConverter;

impl DocumentConverter for DocxConverter {
    fn name(&self) -> &'static str {
        "docx"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        if info.ext_matches(&["docx"]) {
            return is_zip_magic(bytes);
        }
        is_zip_magic(bytes)
            && ZipArchive::parse(bytes, ZipSafetyLimits::default())
                .is_ok_and(|z| z.contains("word/document.xml"))
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let zip = ZipArchive::parse(bytes, ZipSafetyLimits::default())?;
        let doc_xml = zip.read_entry_string("word/document.xml")?;
        let mut metadata = BTreeMap::new();
        let mut title = info.default_title();

        if zip.contains("docProps/core.xml")
            && let Ok(core) = zip.read_entry_string("docProps/core.xml")
        {
            if let Some(t) = extract_xml_tag_text(&core, "dc:title")
                .or_else(|| extract_xml_tag_text(&core, "title"))
                && !t.trim().is_empty()
            {
                title = t.trim().to_string();
                metadata.insert("title".to_string(), title.clone());
            }
            if let Some(a) = extract_xml_tag_text(&core, "dc:creator")
                && !a.trim().is_empty()
            {
                metadata.insert("author".to_string(), a.trim().to_string());
            }
        }

        let mut md = format!("# {title}\n\n");
        let body_md = parse_docx_xml(&doc_xml);
        md.push_str(body_md.trim());
        md.push('\n');

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "docx".to_string(),
            metadata,
            warnings: Vec::new(),
        })
    }
}

fn parse_docx_xml(xml: &str) -> String {
    let mut out = String::new();
    let mut cursor = 0_usize;

    while cursor < xml.len() {
        let next_tbl = find_open_tag(xml, cursor, "w:tbl");
        let next_p = find_open_tag(xml, cursor, "w:p");

        match (next_tbl, next_p) {
            (Some(t_start), None) => {
                if let Some((inner, end)) = extract_balanced_block(xml, t_start, "w:tbl") {
                    let table_md = parse_docx_table(inner);
                    if !table_md.is_empty() {
                        out.push_str(&table_md);
                        out.push('\n');
                    }
                    cursor = end;
                } else {
                    break;
                }
            }
            (Some(t_start), Some(p_start)) if t_start < p_start => {
                if let Some((inner, end)) = extract_balanced_block(xml, t_start, "w:tbl") {
                    let table_md = parse_docx_table(inner);
                    if !table_md.is_empty() {
                        out.push_str(&table_md);
                        out.push('\n');
                    }
                    cursor = end;
                } else {
                    break;
                }
            }
            (_, Some(p_start)) => {
                if let Some((inner, end)) = extract_balanced_block(xml, p_start, "w:p") {
                    let line = parse_docx_paragraph(inner);
                    if !line.is_empty() {
                        out.push_str(&line);
                        out.push_str("\n\n");
                    }
                    cursor = end;
                } else {
                    break;
                }
            }
            (None, None) => break,
        }
    }
    out
}

fn parse_docx_paragraph(inner: &str) -> String {
    let mut heading_level = 0_usize;
    if let Some(style_pos) = inner.find("w:pStyle")
        && let Some(val) = extract_attr_value(&inner[style_pos..], "w:val")
    {
        let low = val.to_ascii_lowercase();
        if low == "title" {
            heading_level = 1;
        } else if let Some(rest) = low.strip_prefix("heading")
            && let Ok(lvl) = rest.trim().parse::<usize>()
        {
            heading_level = lvl.clamp(1, 6);
        }
    }
    let is_list = inner.contains("<w:numPr");
    let text = collect_docx_text_runs(inner);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if heading_level > 0 {
        format!("{} {trimmed}", "#".repeat(heading_level))
    } else if is_list {
        format!("- {trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn parse_docx_table(inner: &str) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut pos = 0_usize;
    while let Some(r_start) = find_open_tag(inner, pos, "w:tr") {
        let Some((row_inner, r_end)) = extract_balanced_block(inner, r_start, "w:tr") else {
            break;
        };
        let mut cells = Vec::new();
        let mut cpos = 0_usize;
        while let Some(c_start) = find_open_tag(row_inner, cpos, "w:tc") {
            let Some((cell_inner, c_end)) = extract_balanced_block(row_inner, c_start, "w:tc")
            else {
                break;
            };
            cells.push(collect_docx_text_runs(cell_inner).trim().replace('\n', " "));
            cpos = c_end;
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
        pos = r_end;
    }
    render_gfm_table(&rows)
}

fn collect_docx_text_runs(xml: &str) -> String {
    let mut out = String::new();
    let mut pos = 0_usize;
    while pos < xml.len() {
        let next_t = find_open_tag(xml, pos, "w:t");
        let next_br = xml[pos..].find("<w:br").map(|i| pos + i);
        let next_tab = xml[pos..].find("<w:tab").map(|i| pos + i);

        let earliest = [next_t, next_br, next_tab].into_iter().flatten().min();
        let Some(hit) = earliest else {
            break;
        };
        if next_br == Some(hit) {
            out.push('\n');
            pos = xml[hit..].find('>').map_or(xml.len(), |i| hit + i + 1);
        } else if next_tab == Some(hit) {
            out.push(' ');
            pos = xml[hit..].find('>').map_or(xml.len(), |i| hit + i + 1);
        } else if let Some((inner, end)) = extract_balanced_block(xml, hit, "w:t") {
            out.push_str(&decode_xml_entities(inner));
            pos = end;
        } else {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 2. XLSX Converter (ZIP + sharedStrings.xml + workbook.xml + worksheets)
// ---------------------------------------------------------------------------

struct XlsxConverter;

impl DocumentConverter for XlsxConverter {
    fn name(&self) -> &'static str {
        "xlsx"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        if info.ext_matches(&["xlsx"]) {
            return is_zip_magic(bytes);
        }
        is_zip_magic(bytes)
            && ZipArchive::parse(bytes, ZipSafetyLimits::default())
                .is_ok_and(|z| z.contains("xl/workbook.xml"))
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let zip = ZipArchive::parse(bytes, ZipSafetyLimits::default())?;
        let shared_strings = if zip.contains("xl/sharedStrings.xml") {
            zip.read_entry_string("xl/sharedStrings.xml")
                .map_or_default(|s| parse_xlsx_shared_strings(&s))
        } else {
            Vec::new()
        };

        let sheet_names = if zip.contains("xl/workbook.xml") {
            zip.read_entry_string("xl/workbook.xml")
                .map_or_default(|s| parse_xlsx_sheet_names(&s))
        } else {
            Vec::new()
        };

        let mut sheet_paths: Vec<(usize, String)> = zip
            .entry_names()
            .into_iter()
            .filter(|n| {
                n.starts_with("xl/worksheets/sheet")
                    && Path::new(n)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("xml"))
            })
            .map(|n| (extract_trailing_number(n), n.to_string()))
            .collect();
        sheet_paths.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let title = info.default_title();
        let mut md = format!("# {title}\n\n");
        let mut total_rows = 0_usize;

        for (idx, (_, spath)) in sheet_paths.iter().enumerate() {
            let sname = sheet_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("Sheet{}", idx + 1));
            let xml = zip.read_entry_string(spath)?;
            let rows = parse_xlsx_sheet_rows(&xml, &shared_strings);
            total_rows += rows.len();
            let _ = writeln!(md, "## {sname}\n");
            if rows.is_empty() {
                md.push_str("_(empty sheet)_\n\n");
            } else {
                md.push_str(&render_gfm_table(&rows));
                md.push('\n');
            }
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("sheets".to_string(), sheet_paths.len().to_string());
        metadata.insert("rows".to_string(), total_rows.to_string());

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "xlsx".to_string(),
            metadata,
            warnings: Vec::new(),
        })
    }
}

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut pos = 0_usize;
    while let Some(start) = find_open_tag(xml, pos, "si") {
        let Some((inner, end)) = extract_balanced_block(xml, start, "si") else {
            break;
        };
        let mut buf = String::new();
        let mut tpos = 0_usize;
        while let Some(ts) = find_open_tag(inner, tpos, "t") {
            let Some((t_inner, te)) = extract_balanced_block(inner, ts, "t") else {
                break;
            };
            buf.push_str(&decode_xml_entities(t_inner));
            tpos = te;
        }
        out.push(buf);
        pos = end;
    }
    out
}

fn parse_xlsx_sheet_names(xml: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut pos = 0_usize;
    while let Some(idx) = find_open_tag(xml, pos, "sheet") {
        let tag_end = xml[idx..].find('>').map_or(xml.len(), |i| idx + i + 1);
        let tag = &xml[idx..tag_end];
        if let Some(name) = extract_attr_value(tag, "name") {
            names.push(decode_xml_entities(&name));
        }
        pos = tag_end;
    }
    names
}

fn parse_xlsx_sheet_rows(xml: &str, shared: &[String]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut pos = 0_usize;
    while let Some(r_start) = find_open_tag(xml, pos, "row") {
        let Some((row_inner, r_end)) = extract_balanced_block(xml, r_start, "row") else {
            break;
        };
        let mut cells_by_col: BTreeMap<usize, String> = BTreeMap::new();
        let mut fallback_col = 0_usize;
        let mut cpos = 0_usize;
        while let Some(c_start) = find_open_tag(row_inner, cpos, "c") {
            let tag_end = row_inner[c_start..]
                .find('>')
                .map_or(row_inner.len(), |i| c_start + i + 1);
            let open_tag = &row_inner[c_start..tag_end];
            let self_closing = open_tag.trim_end().ends_with("/>");
            let col_idx = extract_attr_value(open_tag, "r")
                .and_then(|r| xlsx_col_index(&r))
                .unwrap_or(fallback_col);
            fallback_col = col_idx + 1;

            if self_closing {
                cpos = tag_end;
                continue;
            }
            let Some((cell_inner, c_end)) = extract_balanced_block(row_inner, c_start, "c") else {
                break;
            };
            let cell_type = extract_attr_value(open_tag, "t").unwrap_or_default();
            let val = if cell_type == "s" {
                extract_xml_tag_text(cell_inner, "v")
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .and_then(|i| shared.get(i).cloned())
                    .unwrap_or_default()
            } else if cell_type == "inlineStr" {
                extract_xml_tag_text(cell_inner, "t").unwrap_or_default()
            } else {
                extract_xml_tag_text(cell_inner, "v")
                    .or_else(|| extract_xml_tag_text(cell_inner, "t"))
                    .unwrap_or_default()
            };
            cells_by_col.insert(col_idx, val.trim().replace('\n', " "));
            cpos = c_end;
        }
        if let Some(&max_col) = cells_by_col.keys().next_back() {
            let mut row = vec![String::new(); max_col + 1];
            for (c, v) in cells_by_col {
                row[c] = v;
            }
            if row.iter().any(|s| !s.is_empty()) {
                rows.push(row);
            }
        }
        pos = r_end;
    }
    rows
}

fn xlsx_col_index(cell_ref: &str) -> Option<usize> {
    let mut col = 0_usize;
    let mut seen = false;
    for b in cell_ref.bytes() {
        if b.is_ascii_alphabetic() {
            col = col * 26 + usize::from(b.to_ascii_uppercase() - b'A') + 1;
            seen = true;
        } else {
            break;
        }
    }
    if seen && col > 0 { Some(col - 1) } else { None }
}

// ---------------------------------------------------------------------------
// 3. PPTX Converter (ZIP + ppt/slides/slideN.xml + notesSlides)
// ---------------------------------------------------------------------------

struct PptxConverter;

impl DocumentConverter for PptxConverter {
    fn name(&self) -> &'static str {
        "pptx"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        if info.ext_matches(&["pptx"]) {
            return is_zip_magic(bytes);
        }
        is_zip_magic(bytes)
            && ZipArchive::parse(bytes, ZipSafetyLimits::default()).is_ok_and(|z| {
                z.entry_names()
                    .iter()
                    .any(|n| n.starts_with("ppt/slides/slide"))
            })
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let zip = ZipArchive::parse(bytes, ZipSafetyLimits::default())?;
        let mut slides: Vec<(usize, String)> = zip
            .entry_names()
            .into_iter()
            .filter(|n| {
                n.starts_with("ppt/slides/slide")
                    && Path::new(n)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("xml"))
            })
            .map(|n| (extract_trailing_number(n), n.to_string()))
            .collect();
        slides.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let title = info.default_title();
        let mut md = format!("# {title}\n\n");

        for (slide_num, spath) in &slides {
            let xml = zip.read_entry_string(spath)?;
            let lines = collect_xml_paragraphs(&xml, "a:p", "a:t");
            let _ = writeln!(md, "## Slide {slide_num}\n");
            for (idx, line) in lines.iter().enumerate() {
                if idx == 0 {
                    let _ = writeln!(md, "### {line}\n");
                } else {
                    let _ = writeln!(md, "- {line}");
                }
            }
            if lines.len() > 1 {
                md.push('\n');
            }
            let notes_path = format!("ppt/notesSlides/notesSlide{slide_num}.xml");
            if zip.contains(&notes_path)
                && let Ok(nxml) = zip.read_entry_string(&notes_path)
            {
                let notes = collect_xml_paragraphs(&nxml, "a:p", "a:t");
                if !notes.is_empty() {
                    let _ = writeln!(md, "> **Notes:** {}\n", notes.join(" "));
                }
            }
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("slides".to_string(), slides.len().to_string());

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "pptx".to_string(),
            metadata,
            warnings: Vec::new(),
        })
    }
}

fn collect_xml_paragraphs(xml: &str, p_tag: &str, t_tag: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut pos = 0_usize;
    while let Some(ps) = find_open_tag(xml, pos, p_tag) {
        let Some((p_inner, pe)) = extract_balanced_block(xml, ps, p_tag) else {
            break;
        };
        let mut buf = String::new();
        let mut tpos = 0_usize;
        while let Some(ts) = find_open_tag(p_inner, tpos, t_tag) {
            let Some((t_inner, te)) = extract_balanced_block(p_inner, ts, t_tag) else {
                break;
            };
            buf.push_str(&decode_xml_entities(t_inner));
            tpos = te;
        }
        let cleaned = buf.trim().to_string();
        if !cleaned.is_empty() {
            lines.push(cleaned);
        }
        pos = pe;
    }
    lines
}

// ---------------------------------------------------------------------------
// 4. EPUB Converter (ZIP + container.xml + OPF spine + XHTML chapters)
// ---------------------------------------------------------------------------

struct EpubConverter;

impl DocumentConverter for EpubConverter {
    fn name(&self) -> &'static str {
        "epub"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        if info.ext_matches(&["epub"]) {
            return is_zip_magic(bytes);
        }
        is_zip_magic(bytes)
            && ZipArchive::parse(bytes, ZipSafetyLimits::default())
                .is_ok_and(|z| z.contains("META-INF/container.xml"))
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let zip = ZipArchive::parse(bytes, ZipSafetyLimits::default())?;
        let mut title = info.default_title();
        let mut metadata = BTreeMap::new();
        let mut chapter_paths: Vec<String> = Vec::new();

        if zip.contains("META-INF/container.xml")
            && let Ok(cont) = zip.read_entry_string("META-INF/container.xml")
            && let Some(opf_path) = extract_attr_value(&cont, "full-path")
            && zip.contains(&opf_path)
            && let Ok(opf) = zip.read_entry_string(&opf_path)
        {
            if let Some(t) = extract_xml_tag_text(&opf, "dc:title")
                && !t.trim().is_empty()
            {
                title = t.trim().to_string();
            }
            if let Some(a) = extract_xml_tag_text(&opf, "dc:creator")
                && !a.trim().is_empty()
            {
                metadata.insert("author".to_string(), a.trim().to_string());
            }
            let opf_dir = opf_path.rsplit_once('/').map_or("", |(d, _)| d);

            let mut manifest: BTreeMap<String, String> = BTreeMap::new();
            let mut mpos = 0_usize;
            while let Some(is) = find_open_tag(&opf, mpos, "item") {
                let tend = opf[is..].find('>').map_or(opf.len(), |i| is + i + 1);
                let tag = &opf[is..tend];
                if let (Some(id), Some(href)) = (
                    extract_attr_value(tag, "id"),
                    extract_attr_value(tag, "href"),
                ) {
                    let resolved = if opf_dir.is_empty() {
                        href
                    } else {
                        format!("{opf_dir}/{href}")
                    };
                    manifest.insert(id, resolved);
                }
                mpos = tend;
            }
            let mut spos = 0_usize;
            while let Some(rs) = find_open_tag(&opf, spos, "itemref") {
                let tend = opf[rs..].find('>').map_or(opf.len(), |i| rs + i + 1);
                let tag = &opf[rs..tend];
                if let Some(idref) = extract_attr_value(tag, "idref")
                    && let Some(path) = manifest.get(&idref)
                {
                    chapter_paths.push(path.clone());
                }
                spos = tend;
            }
        }

        if chapter_paths.is_empty() {
            chapter_paths = zip
                .entry_names()
                .into_iter()
                .filter(|n| {
                    Path::new(n).extension().is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("xhtml")
                            || ext.eq_ignore_ascii_case("html")
                            || ext.eq_ignore_ascii_case("htm")
                    })
                })
                .map(ToString::to_string)
                .collect();
        }

        let mut md = format!("# {title}\n\n");
        let mut rendered = 0_usize;
        for cpath in &chapter_paths {
            if let Ok(xhtml) = zip.read_entry_string(cpath) {
                let (_, chapter_md) = html_to_markdown(&xhtml);
                let trimmed = chapter_md.trim();
                if !trimmed.is_empty() {
                    rendered += 1;
                    md.push_str(trimmed);
                    md.push_str("\n\n");
                }
            }
        }
        metadata.insert("chapters".to_string(), rendered.to_string());

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "epub".to_string(),
            metadata,
            warnings: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// 5. OpenDocument (ODT / ODS / ODP) Converter
// ---------------------------------------------------------------------------

struct OdfConverter;

impl DocumentConverter for OdfConverter {
    fn name(&self) -> &'static str {
        "odf"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT + 5
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        if info.ext_matches(&["odt", "ods", "odp"]) {
            return is_zip_magic(bytes);
        }
        is_zip_magic(bytes)
            && ZipArchive::parse(bytes, ZipSafetyLimits::default()).is_ok_and(|z| {
                z.contains("content.xml")
                    && z.read_entry_string("mimetype")
                        .is_ok_and(|m| m.contains("opendocument"))
            })
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let zip = ZipArchive::parse(bytes, ZipSafetyLimits::default())?;
        let xml = zip.read_entry_string("content.xml")?;
        let title = info.default_title();
        let mut md = format!("# {title}\n\n");

        let mut pos = 0_usize;
        while pos < xml.len() {
            let nh = find_open_tag(&xml, pos, "text:h");
            let np = find_open_tag(&xml, pos, "text:p");
            let choose_h = match (nh, np) {
                (Some(hs), None) => Some(hs),
                (Some(hs), Some(ps)) if hs < ps => Some(hs),
                _ => None,
            };
            if let Some(hs) = choose_h {
                if let Some((inner, end)) = extract_balanced_block(&xml, hs, "text:h") {
                    let lvl = extract_attr_value(&xml[hs..end], "text:outline-level")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(2)
                        .clamp(1, 6);
                    let txt = strip_xml_tags(inner);
                    if !txt.is_empty() {
                        let _ = writeln!(md, "{} {txt}\n", "#".repeat(lvl));
                    }
                    pos = end;
                } else {
                    break;
                }
            } else if let Some(ps) = np {
                if let Some((inner, end)) = extract_balanced_block(&xml, ps, "text:p") {
                    let txt = strip_xml_tags(inner);
                    if !txt.is_empty() {
                        let _ = writeln!(md, "{txt}\n");
                    }
                    pos = end;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "odf".to_string(),
            metadata: BTreeMap::new(),
            warnings: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// 6. Pure-Std PDF Text-Stream Extractor (raw & /FlateDecode + ToUnicode CMap)
// ---------------------------------------------------------------------------

struct PdfConverter;

impl DocumentConverter for PdfConverter {
    fn name(&self) -> &'static str {
        "pdf"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT + 5
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        info.ext_matches(&["pdf"]) || bytes.starts_with(b"%PDF-")
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let mut metadata = BTreeMap::new();
        let raw_latin = String::from_utf8_lossy(bytes);
        let title = extract_pdf_info_field(&raw_latin, "/Title")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| info.default_title());
        if let Some(author) = extract_pdf_info_field(&raw_latin, "/Author")
            && !author.trim().is_empty()
        {
            metadata.insert("author".to_string(), author);
        }

        // Pass 1: Extract streams, decompressing `/FlateDecode` via pure-std RFC 1950 `inflate_zlib`.
        let streams = extract_pdf_streams(bytes);

        // Pass 2: Build global ToUnicode CMap table from any CMap streams.
        let mut cmap: BTreeMap<u32, String> = BTreeMap::new();
        for s in &streams {
            let txt = String::from_utf8_lossy(s);
            if txt.contains("beginbfchar") || txt.contains("beginbfrange") {
                parse_tounicode_cmap(&txt, &mut cmap);
            }
        }

        // Pass 3: Parse `BT ... ET` text objects across content streams.
        let mut pages_md = Vec::new();
        for s in &streams {
            let txt = String::from_utf8_lossy(s);
            if !txt.contains("BT") || txt.contains("beginbfchar") {
                continue;
            }
            let extracted = extract_pdf_bt_et_text(&txt, &cmap);
            let cleaned = extracted.trim();
            if !cleaned.is_empty() {
                pages_md.push(cleaned.to_string());
            }
        }

        let mut warnings = Vec::new();
        let mut md = format!("# {title}\n\n");
        if pages_md.is_empty() {
            metadata.insert("ocr_required".to_string(), "true".to_string());
            warnings.push(
                "PDF contained no extractable embedded text streams (likely scanned image-only OCR PDF)."
                    .to_string(),
            );
            md.push_str("_(No embedded text layer detected; scanned/image PDF requires OCR.)_\n");
        } else {
            metadata.insert("pages".to_string(), pages_md.len().to_string());
            for (idx, p) in pages_md.iter().enumerate() {
                let _ = writeln!(md, "## Page {}\n\n{p}\n", idx + 1);
            }
        }

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "pdf".to_string(),
            metadata,
            warnings,
        })
    }
}

fn extract_pdf_info_field(raw: &str, key: &str) -> Option<String> {
    let idx = raw.find(key)?;
    let rest = raw[idx + key.len()..].trim_start();
    if let Some(after) = rest.strip_prefix('(') {
        let (decoded, _) = parse_pdf_literal_string(after);
        Some(decoded)
    } else if let Some(after) = rest.strip_prefix('<') {
        let end = after.find('>')?;
        Some(decode_pdf_hex_string(&after[..end], &BTreeMap::new()))
    } else {
        None
    }
}

fn extract_pdf_streams(bytes: &[u8]) -> Vec<Vec<u8>> {
    const STREAM_KW: &[u8] = b"stream";
    const ENDSTREAM_KW: &[u8] = b"endstream";
    const MAX_PDF_STREAM_BYTES: usize = 4 * 1024 * 1024;

    let mut out = Vec::new();
    let mut pos = 0_usize;

    while let Some(rel) = find_bytes(&bytes[pos..], STREAM_KW) {
        let kw_pos = pos + rel;
        let after_kw = kw_pos + STREAM_KW.len();
        if after_kw >= bytes.len() {
            break;
        }
        // Must be followed by `\r\n` or `\n` (not e.g. `endstream`).
        let data_start = if bytes[after_kw] == b'\n' {
            after_kw + 1
        } else if after_kw + 1 < bytes.len()
            && bytes[after_kw] == b'\r'
            && bytes[after_kw + 1] == b'\n'
        {
            after_kw + 2
        } else {
            pos = after_kw;
            continue;
        };

        let Some(end_rel) = find_bytes(&bytes[data_start..], ENDSTREAM_KW) else {
            break;
        };
        let mut data_end = data_start + end_rel;
        while data_end > data_start
            && (bytes[data_end - 1] == b'\n' || bytes[data_end - 1] == b'\r')
        {
            data_end -= 1;
        }

        // Inspect dictionary slice right before `stream` to detect `/FlateDecode` and skip `/Image`.
        let dict_start = kw_pos.saturating_sub(512);
        let dict_str = String::from_utf8_lossy(&bytes[dict_start..kw_pos]);
        let is_image = dict_str.contains("/Subtype /Image") || dict_str.contains("/Subtype/Image");
        let is_flate = dict_str.contains("/FlateDecode");

        if !is_image && data_end > data_start {
            let slice = &bytes[data_start..data_end];
            if is_flate {
                if let Ok(inflated) = inflate_zlib(slice, MAX_PDF_STREAM_BYTES) {
                    out.push(inflated);
                }
            } else if slice.len() <= MAX_PDF_STREAM_BYTES {
                out.push(slice.to_vec());
            }
        }
        pos = data_start + end_rel + ENDSTREAM_KW.len();
    }
    out
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_tounicode_cmap(txt: &str, cmap: &mut BTreeMap<u32, String>) {
    // Parse `beginbfchar ... endbfchar`
    let mut pos = 0_usize;
    while let Some(s) = txt[pos..].find("beginbfchar") {
        let start = pos + s + "beginbfchar".len();
        let Some(e) = txt[start..].find("endbfchar") else {
            break;
        };
        for line in txt[start..start + e].lines() {
            let hexes = extract_angle_hex_tokens(line);
            if hexes.len() >= 2
                && let Ok(code) = u32::from_str_radix(&hexes[0], 16)
            {
                cmap.insert(code, decode_utf16be_hex(&hexes[1]));
            }
        }
        pos = start + e + "endbfchar".len();
    }
    // Parse `beginbfrange ... endbfrange`
    pos = 0;
    while let Some(s) = txt[pos..].find("beginbfrange") {
        let start = pos + s + "beginbfrange".len();
        let Some(e) = txt[start..].find("endbfrange") else {
            break;
        };
        for line in txt[start..start + e].lines() {
            let hexes = extract_angle_hex_tokens(line);
            if hexes.len() >= 3
                && let (Ok(lo), Ok(hi), Ok(dst_base)) = (
                    u32::from_str_radix(&hexes[0], 16),
                    u32::from_str_radix(&hexes[1], 16),
                    u32::from_str_radix(&hexes[2], 16),
                )
            {
                let span = hi.saturating_sub(lo).min(512);
                for offset in 0..=span {
                    if let Some(ch) = char::from_u32(dst_base + offset) {
                        cmap.insert(lo + offset, ch.to_string());
                    }
                }
            }
        }
        pos = start + e + "endbfrange".len();
    }
}

fn extract_angle_hex_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(s) = rest.find('<') {
        rest = &rest[s + 1..];
        let Some(e) = rest.find('>') else { break };
        out.push(rest[..e].trim().to_string());
        rest = &rest[e + 1..];
    }
    out
}

fn decode_utf16be_hex(hex: &str) -> String {
    let bytes = hex_to_bytes(hex);
    if bytes.len() >= 2 && bytes.len().is_multiple_of(2) {
        let u16s: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_be_bytes(c))
            .collect();
        String::from_utf16_lossy(&u16s)
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn extract_pdf_bt_et_text(stream: &str, cmap: &BTreeMap<u32, String>) -> String {
    let mut out = String::new();
    let mut pos = 0_usize;

    while let Some(bt_rel) = find_pdf_keyword(&stream[pos..], "BT") {
        let bt_end = pos + bt_rel + 2;
        let Some(et_rel) = find_pdf_keyword(&stream[bt_end..], "ET") else {
            break;
        };
        let block = &stream[bt_end..bt_end + et_rel];
        let block_text = parse_pdf_text_block(block, cmap);
        let trimmed = block_text.trim();
        if !trimmed.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(trimmed);
        }
        pos = bt_end + et_rel + 2;
    }
    out
}

fn find_pdf_keyword(s: &str, kw: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut start = 0_usize;
    while let Some(rel) = s[start..].find(kw) {
        let idx = start + rel;
        let before_ok = idx == 0 || bytes[idx - 1].is_ascii_whitespace();
        let after_idx = idx + kw.len();
        let after_ok = after_idx >= bytes.len() || bytes[after_idx].is_ascii_whitespace();
        if before_ok && after_ok {
            return Some(idx);
        }
        start = idx + 1;
    }
    None
}

fn parse_pdf_text_block(block: &str, cmap: &BTreeMap<u32, String>) -> String {
    let bytes = block.as_bytes();
    let mut out = String::new();
    let mut pending_strings: Vec<String> = Vec::new();
    let mut i = 0_usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'(' {
            let (s, consumed) = parse_pdf_literal_string(&block[i + 1..]);
            pending_strings.push(s);
            i += 1 + consumed;
            continue;
        }
        if b == b'<'
            && i + 1 < bytes.len()
            && bytes[i + 1] != b'<'
            && let Some(end) = block[i + 1..].find('>')
        {
            let hex = &block[i + 1..i + 1 + end];
            pending_strings.push(decode_pdf_hex_string(hex, cmap));
            i = i + 2 + end;
            continue;
        }
        if b == b'[' {
            // TJ array `[ (Hel) -150 (lo) ]`
            let mut arr_buf = String::new();
            i += 1;
            while i < bytes.len() && bytes[i] != b']' {
                if bytes[i] == b'(' {
                    let (s, consumed) = parse_pdf_literal_string(&block[i + 1..]);
                    arr_buf.push_str(&s);
                    i += 1 + consumed;
                } else if bytes[i] == b'<' && i + 1 < bytes.len() && bytes[i + 1] != b'<' {
                    if let Some(end) = block[i + 1..].find('>') {
                        arr_buf.push_str(&decode_pdf_hex_string(&block[i + 1..i + 1 + end], cmap));
                        i = i + 2 + end;
                    } else {
                        break;
                    }
                } else if bytes[i] == b'-' || bytes[i].is_ascii_digit() {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                        i += 1;
                    }
                    if let Ok(kern) = block[start..i].parse::<f64>()
                        && kern < -120.0
                        && !arr_buf.ends_with(' ')
                    {
                        arr_buf.push(' ');
                    }
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() && bytes[i] == b']' {
                i += 1;
            }
            pending_strings.push(arr_buf);
            continue;
        }
        // Operator token
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'(' | b')' | b'<' | b'>' | b'[' | b']')
        {
            i += 1;
        }
        let op = &block[start..i];
        match op {
            "Tj" | "TJ" => {
                if let Some(txt) = pending_strings.pop() {
                    out.push_str(&txt);
                }
                pending_strings.clear();
            }
            "'" | "\"" => {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                if let Some(txt) = pending_strings.pop() {
                    out.push_str(&txt);
                }
                pending_strings.clear();
            }
            "T*" | "Td" | "TD" if !out.is_empty() && !out.ends_with('\n') => {
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

fn parse_pdf_literal_string(input: &str) -> (String, usize) {
    let bytes = input.as_bytes();
    let mut out = String::new();
    let mut depth = 1_usize;
    let mut i = 0_usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'(' | b')' | b'\\' => out.push(char::from(bytes[i])),
                b'0'..=b'7' => {
                    let mut val = u32::from(bytes[i] - b'0');
                    for _ in 0..2 {
                        if i + 1 < bytes.len() && (b'0'..=b'7').contains(&bytes[i + 1]) {
                            i += 1;
                            val = (val << 3) | u32::from(bytes[i] - b'0');
                        } else {
                            break;
                        }
                    }
                    if let Some(ch) = char::from_u32(val) {
                        out.push(ch);
                    }
                }
                other => out.push(char::from(other)),
            }
            i += 1;
            continue;
        }
        if b == b'(' {
            depth += 1;
            out.push('(');
            i += 1;
        } else if b == b')' {
            depth -= 1;
            i += 1;
            if depth == 0 {
                break;
            }
            out.push(')');
        } else {
            out.push(char::from(b));
            i += 1;
        }
    }
    (out, i)
}

fn decode_pdf_hex_string(hex: &str, cmap: &BTreeMap<u32, String>) -> String {
    let bytes = hex_to_bytes(hex);
    if !cmap.is_empty() {
        // Try 2-byte big-endian glyph codes first, then 1-byte codes.
        if bytes.len() >= 2 && bytes.len().is_multiple_of(2) {
            let mut mapped = String::new();
            let mut hits = 0_usize;
            for &c in bytes.as_chunks::<2>().0 {
                let code = u32::from(u16::from_be_bytes(c));
                if let Some(s) = cmap.get(&code) {
                    mapped.push_str(s);
                    hits += 1;
                }
            }
            if hits > 0 {
                return mapped;
            }
        }
        let mut mapped = String::new();
        let mut hits = 0_usize;
        for &b in &bytes {
            if let Some(s) = cmap.get(&u32::from(b)) {
                mapped.push_str(s);
                hits += 1;
            } else if b.is_ascii_graphic() || b == b' ' {
                mapped.push(char::from(b));
            }
        }
        if hits > 0 {
            return mapped;
        }
    }
    // UTF-16BE BOM (`FE FF`)
    if bytes.len() >= 2 && bytes[0] == 0xfe && bytes[1] == 0xff {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_be_bytes(c))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    let nibbles: Vec<u8> = hex
        .bytes()
        .filter_map(|b| match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        })
        .collect();
    let mut out = Vec::with_capacity(nibbles.len().div_ceil(2));
    for chunk in nibbles.chunks(2) {
        let hi = chunk[0];
        let lo = chunk.get(1).copied().unwrap_or(0);
        out.push((hi << 4) | lo);
    }
    out
}

// ---------------------------------------------------------------------------
// 7. HTML / XHTML Converter
// ---------------------------------------------------------------------------

struct HtmlConverter;

impl DocumentConverter for HtmlConverter {
    fn name(&self) -> &'static str {
        "html"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT + 10
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        if info.ext_matches(&["html", "htm", "xhtml"]) {
            return true;
        }
        let head = String::from_utf8_lossy(&bytes[..bytes.len().min(256)]).to_ascii_lowercase();
        let trimmed = head.trim_start();
        trimmed.starts_with("<!doctype html") || trimmed.starts_with("<html")
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let raw = String::from_utf8_lossy(bytes);
        let (extracted_title, md) = html_to_markdown(&raw);
        let title = extracted_title
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| info.default_title());
        let final_md = if md.trim_start().starts_with("# ") {
            md
        } else {
            format!("# {title}\n\n{}", md.trim())
        };
        Ok(DocumentConverterResult {
            title,
            markdown: final_md,
            format: "html".to_string(),
            metadata: BTreeMap::new(),
            warnings: Vec::new(),
        })
    }
}

/// Converts HTML/XHTML to clean LLM-ready Markdown, stripping scripts/styles/nav chrome and
/// preserving headings, paragraphs, lists, GFM tables, links, and code blocks.
#[must_use]
pub fn html_to_markdown(html: &str) -> (Option<String>, String) {
    let title = extract_html_tag_inner(html, "title").map(|t| decode_xml_entities(t.trim()));

    // Remove noise subtrees (`script`, `style`, `noscript`, `svg`, `head`, `nav`, `footer`).
    let mut cleaned = html.to_string();
    for drop_tag in [
        "script", "style", "noscript", "svg", "head", "nav", "footer",
    ] {
        cleaned = strip_html_blocks(&cleaned, drop_tag);
    }

    // Replace HTML tables with GFM Markdown tables cleanly before linear tag rendering.
    let mut with_tables = String::new();
    let mut pos = 0_usize;
    while let Some((t_start, inner, t_end)) = find_html_block(&cleaned, pos, "table") {
        with_tables.push_str(&cleaned[pos..t_start]);
        let gfm = parse_html_table(inner);
        if !gfm.is_empty() {
            with_tables.push_str("\n\n");
            with_tables.push_str(&gfm);
            with_tables.push_str("\n\n");
        }
        pos = t_end;
    }
    with_tables.push_str(&cleaned[pos..]);

    // Linear tag-to-Markdown renderer preserving structure.
    let mut out = String::new();
    let bytes = with_tables.as_bytes();
    let mut i = 0_usize;
    let mut in_pre = false;
    let mut link_href: Option<String> = None;
    let mut link_text = String::new();

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(end_rel) = with_tables[i..].find('>') else {
                break;
            };
            let tag_raw = &with_tables[i + 1..i + end_rel];
            let tag_trim = tag_raw.trim();
            let is_close = tag_trim.starts_with('/');
            let name = tag_trim
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();

            match (name.as_str(), is_close) {
                ("h1" | "h2" | "h3" | "h4" | "h5" | "h6", false) => {
                    let lvl = name[1..].parse::<usize>().unwrap_or(1);
                    push_blank_line(&mut out);
                    out.push_str(&"#".repeat(lvl));
                    out.push(' ');
                }
                (
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "div" | "section" | "article",
                    true,
                ) => {
                    push_blank_line(&mut out);
                }
                ("br", false) => out.push('\n'),
                ("li", false) => {
                    if !out.ends_with('\n') && !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str("- ");
                }
                ("li", true) => {
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                }
                ("blockquote", false) => {
                    push_blank_line(&mut out);
                    out.push_str("> ");
                }
                ("pre", false) => {
                    in_pre = true;
                    push_blank_line(&mut out);
                    out.push_str("```\n");
                }
                ("pre", true) => {
                    in_pre = false;
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str("```\n\n");
                }
                ("code", false | true) if !in_pre => out.push('`'),
                ("a", false) => {
                    link_href = extract_attr_value(tag_raw, "href");
                    link_text.clear();
                }
                ("a", true) => {
                    let label = link_text.trim();
                    if let Some(href) = link_href.take() {
                        if !label.is_empty() {
                            let _ = write!(out, "[{label}]({href})");
                        }
                    } else if !label.is_empty() {
                        out.push_str(label);
                    }
                    link_text.clear();
                }
                ("img", false) => {
                    if let Some(alt) = extract_attr_value(tag_raw, "alt")
                        && !alt.trim().is_empty()
                    {
                        let _ = write!(out, "[image: {}]", decode_xml_entities(alt.trim()));
                    }
                }
                _ => {}
            }
            i += end_rel + 1;
        } else {
            let next_tag = with_tables[i..].find('<').map_or(bytes.len(), |r| i + r);
            let raw_text = &with_tables[i..next_tag];
            let decoded = decode_xml_entities(raw_text);
            let target = if link_href.is_some() {
                &mut link_text
            } else {
                &mut out
            };
            if in_pre {
                target.push_str(&decoded);
            } else {
                append_collapsed_whitespace(target, &decoded);
            }
            i = next_tag;
        }
    }

    (title, collapse_excess_blank_lines(&out))
}

fn parse_html_table(inner: &str) -> String {
    let mut rows = Vec::new();
    let mut pos = 0_usize;
    while let Some((_, row_inner, r_end)) = find_html_block(inner, pos, "tr") {
        let mut cells = Vec::new();
        let mut cpos = 0_usize;
        while cpos < row_inner.len() {
            let th = find_html_block(row_inner, cpos, "th");
            let td = find_html_block(row_inner, cpos, "td");
            let chosen = match (th, td) {
                (Some(a), Some(b)) => {
                    if a.0 <= b.0 {
                        Some(a)
                    } else {
                        Some(b)
                    }
                }
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let Some((_, cell_html, c_end)) = chosen else {
                break;
            };
            cells.push(strip_xml_tags(cell_html).replace('\n', " "));
            cpos = c_end;
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
        pos = r_end;
    }
    render_gfm_table(&rows)
}

// ---------------------------------------------------------------------------
// 8. CSV / TSV Converter (RFC 4180 -> GFM Markdown table)
// ---------------------------------------------------------------------------

struct CsvConverter;

impl DocumentConverter for CsvConverter {
    fn name(&self) -> &'static str {
        "csv"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT + 15
    }

    fn accepts(&self, _bytes: &[u8], info: &StreamInfo) -> bool {
        info.ext_matches(&["csv", "tsv"])
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let raw = String::from_utf8_lossy(bytes);
        let delim = if info.ext_matches(&["tsv"]) {
            b'\t'
        } else {
            b','
        };
        let rows = parse_rfc4180_csv(&raw, delim);
        let title = info.default_title();
        let total_rows = rows.len().saturating_sub(1);
        let cols = rows.first().map_or(0, Vec::len);

        let mut metadata = BTreeMap::new();
        metadata.insert("rows".to_string(), total_rows.to_string());
        metadata.insert("columns".to_string(), cols.to_string());

        let mut md = format!("# {title}\n\n");
        let display_rows = if rows.len() > 251 {
            &rows[..251]
        } else {
            &rows[..]
        };
        md.push_str(&render_gfm_table(display_rows));
        if rows.len() > 251 {
            let _ = writeln!(
                md,
                "\n_(Showing first 250 of {total_rows} data rows across {cols} columns.)_"
            );
        }

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: if delim == b'\t' { "tsv" } else { "csv" }.to_string(),
            metadata,
            warnings: Vec::new(),
        })
    }
}

fn parse_rfc4180_csv(input: &str, delim: u8) -> Vec<Vec<String>> {
    let bytes = input.as_bytes();
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut i = 0_usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    field.push('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    i += 1;
                }
            } else {
                field.push(char::from(b));
                i += 1;
            }
        } else if b == b'"' && field.is_empty() {
            in_quotes = true;
            i += 1;
        } else if b == delim {
            row.push(field.trim().to_string());
            field.clear();
            i += 1;
        } else if b == b'\r' || b == b'\n' {
            row.push(field.trim().to_string());
            field.clear();
            if row.iter().any(|c| !c.is_empty()) {
                rows.push(std::mem::take(&mut row));
            } else {
                row.clear();
            }
            if b == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
        } else {
            field.push(char::from(b));
            i += 1;
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field.trim().to_string());
        if row.iter().any(|c| !c.is_empty()) {
            rows.push(row);
        }
    }
    rows
}

// ---------------------------------------------------------------------------
// 9. EML Email Converter (RFC 5322 + MIME multipart + Base64 + Quoted-Printable)
// ---------------------------------------------------------------------------

struct EmlConverter;

impl DocumentConverter for EmlConverter {
    fn name(&self) -> &'static str {
        "eml"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT + 15
    }

    fn accepts(&self, _bytes: &[u8], info: &StreamInfo) -> bool {
        info.ext_matches(&["eml"])
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let raw = String::from_utf8_lossy(bytes).replace("\r\n", "\n");
        let (header_block, body_block) = raw.split_once("\n\n").unwrap_or((&raw, ""));
        let headers = parse_rfc5322_headers(header_block);

        let subject = headers
            .get("subject")
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| info.default_title());

        let mut metadata = BTreeMap::new();
        for key in ["from", "to", "date", "message-id", "in-reply-to"] {
            if let Some(v) = headers.get(key) {
                metadata.insert(key.to_string(), v.clone());
            }
        }

        let content_type = headers
            .get("content-type")
            .cloned()
            .unwrap_or_else(|| "text/plain".to_string());
        let encoding = headers
            .get("content-transfer-encoding")
            .cloned()
            .unwrap_or_default();

        let body_md = if let Some(boundary) = extract_mime_boundary(&content_type) {
            extract_mime_multipart_body(body_block, &boundary)
        } else {
            let decoded = decode_mime_transfer(body_block, &encoding);
            if content_type.to_ascii_lowercase().contains("text/html") {
                html_to_markdown(&decoded).1
            } else {
                decoded
            }
        };

        let mut md = format!("# {subject}\n\n");
        if let Some(from) = headers.get("from") {
            let _ = writeln!(md, "- **From:** {from}");
        }
        if let Some(to) = headers.get("to") {
            let _ = writeln!(md, "- **To:** {to}");
        }
        if let Some(date) = headers.get("date") {
            let _ = writeln!(md, "- **Date:** {date}");
        }
        md.push('\n');
        md.push_str(body_md.trim());
        md.push('\n');

        Ok(DocumentConverterResult {
            title: subject,
            markdown: md,
            format: "eml".to_string(),
            metadata,
            warnings: Vec::new(),
        })
    }
}

fn parse_rfc5322_headers(block: &str) -> BTreeMap<String, String> {
    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    let mut cur_key: Option<String> = None;
    for line in block.lines() {
        if (line.starts_with(' ') || line.starts_with('\t'))
            && let Some(ref k) = cur_key
        {
            if let Some(v) = headers.get_mut(k) {
                v.push(' ');
                v.push_str(line.trim());
            }
        } else if let Some((k, v)) = line.split_once(':') {
            let norm_k = k.trim().to_ascii_lowercase();
            headers.insert(norm_k.clone(), v.trim().to_string());
            cur_key = Some(norm_k);
        }
    }
    headers
}

fn extract_mime_boundary(content_type: &str) -> Option<String> {
    let low = content_type.to_ascii_lowercase();
    let idx = low.find("boundary=")?;
    let rest = content_type[idx + "boundary=".len()..].trim();
    if let Some(after) = rest.strip_prefix('"') {
        let end = after.find('"')?;
        Some(after[..end].to_string())
    } else {
        Some(
            rest.split([';', ' ', '\t'])
                .next()
                .unwrap_or("")
                .trim()
                .to_string(),
        )
        .filter(|s| !s.is_empty())
    }
}

fn extract_mime_multipart_body(body: &str, boundary: &str) -> String {
    let delim = format!("--{boundary}");
    let mut plain_parts = Vec::new();
    let mut html_parts = Vec::new();

    for part in body.split(&delim).skip(1) {
        let trimmed = part.trim_start_matches('\n');
        if trimmed.starts_with("--") || trimmed.trim().is_empty() {
            continue;
        }
        let (ph, pb) = trimmed.split_once("\n\n").unwrap_or(("", trimmed));
        let headers = parse_rfc5322_headers(ph);
        let ctype = headers
            .get("content-type")
            .map_or("text/plain", String::as_str)
            .to_ascii_lowercase();
        let enc = headers
            .get("content-transfer-encoding")
            .map_or("", String::as_str);
        let decoded = decode_mime_transfer(pb.trim(), enc);
        if ctype.contains("text/plain") {
            plain_parts.push(decoded);
        } else if ctype.contains("text/html") {
            html_parts.push(html_to_markdown(&decoded).1);
        }
    }
    if plain_parts.is_empty() {
        html_parts.join("\n\n")
    } else {
        plain_parts.join("\n\n")
    }
}

fn decode_mime_transfer(input: &str, encoding: &str) -> String {
    let low = encoding.trim().to_ascii_lowercase();
    if low == "base64" {
        let bytes = decode_base64(input);
        String::from_utf8_lossy(&bytes).into_owned()
    } else if low == "quoted-printable" {
        decode_quoted_printable(input)
    } else {
        input.to_string()
    }
}

fn decode_base64(input: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = 0_u32;
    let mut bits = 0_u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out
}

fn decode_quoted_printable(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'=' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
                continue;
            }
            if i + 2 < bytes.len()
                && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
            {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 10. XML / RSS / Atom Feed Converter
// ---------------------------------------------------------------------------

struct XmlRssConverter;

impl DocumentConverter for XmlRssConverter {
    fn name(&self) -> &'static str {
        "xml"
    }

    fn priority(&self) -> i32 {
        PRIORITY_SPECIFIC_FILE_FORMAT + 20
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        if info.ext_matches(&["xml", "rss", "atom"]) {
            return true;
        }
        let head = String::from_utf8_lossy(&bytes[..bytes.len().min(128)]);
        head.trim_start().starts_with("<?xml")
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        _engine: &MarkItDown,
        _depth: usize,
    ) -> Result<DocumentConverterResult> {
        let raw = String::from_utf8_lossy(bytes);
        let is_rss = raw.contains("<rss") || raw.contains("<channel>");
        let is_atom = raw.contains("<feed");

        if is_rss || is_atom {
            let feed_title = extract_xml_tag_text(&raw, "title")
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| info.default_title());
            let mut md = format!("# {feed_title}\n\n");
            let item_tag = if is_rss { "item" } else { "entry" };
            let mut pos = 0_usize;
            let mut count = 0_usize;
            while let Some(s) = find_open_tag(&raw, pos, item_tag) {
                let Some((inner, e)) = extract_balanced_block(&raw, s, item_tag) else {
                    break;
                };
                count += 1;
                let ititle =
                    extract_xml_tag_text(inner, "title").unwrap_or_else(|| format!("Item {count}"));
                let ilink = extract_xml_tag_text(inner, "link").or_else(|| {
                    find_open_tag(inner, 0, "link")
                        .and_then(|ls| extract_attr_value(&inner[ls..], "href"))
                });
                let idate = extract_xml_tag_text(inner, "pubDate")
                    .or_else(|| extract_xml_tag_text(inner, "updated"));
                let idesc = extract_xml_tag_text(inner, "description")
                    .or_else(|| extract_xml_tag_text(inner, "summary"))
                    .unwrap_or_default();

                let _ = writeln!(md, "## {ititle}");
                if let Some(link) = ilink {
                    let _ = writeln!(md, "- **Link:** {link}");
                }
                if let Some(date) = idate {
                    let _ = writeln!(md, "- **Date:** {date}");
                }
                let clean_desc = strip_xml_tags(&idesc);
                if !clean_desc.is_empty() {
                    let _ = writeln!(md, "\n{clean_desc}");
                }
                md.push('\n');
                pos = e;
            }
            let mut metadata = BTreeMap::new();
            metadata.insert("items".to_string(), count.to_string());
            return Ok(DocumentConverterResult {
                title: feed_title,
                markdown: md,
                format: if is_rss { "rss" } else { "atom" }.to_string(),
                metadata,
                warnings: Vec::new(),
            });
        }

        // Generic structured XML outline.
        let title = info.default_title();
        let md = format!("# {title}\n\n{}\n", xml_to_markdown_outline(&raw));
        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "xml".to_string(),
            metadata: BTreeMap::new(),
            warnings: Vec::new(),
        })
    }
}

fn xml_to_markdown_outline(xml: &str) -> String {
    let mut out = String::new();
    let mut stack: Vec<String> = Vec::new();
    let bytes = xml.as_bytes();
    let mut i = 0_usize;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(end_rel) = xml[i..].find('>') else {
                break;
            };
            let tag = xml[i + 1..i + end_rel].trim();
            if tag.starts_with('?') || tag.starts_with('!') {
                i += end_rel + 1;
                continue;
            }
            if tag.starts_with('/') {
                let _ = stack.pop();
            } else {
                let self_closing = tag.ends_with('/');
                let name = tag
                    .trim_end_matches('/')
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                if !self_closing && !name.is_empty() {
                    stack.push(name);
                }
            }
            i += end_rel + 1;
        } else {
            let next = xml[i..].find('<').map_or(bytes.len(), |r| i + r);
            let txt = decode_xml_entities(xml[i..next].trim());
            if !txt.is_empty() {
                let key = stack.last().map_or("text", String::as_str);
                let indent = "  ".repeat(stack.len().saturating_sub(1).min(4));
                let _ = writeln!(out, "{indent}- **{key}:** {txt}");
            }
            i = next;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 11. Generic Recursive ZIP Archive Converter (Lower Priority = 100)
// ---------------------------------------------------------------------------

struct ZipArchiveConverter;

impl DocumentConverter for ZipArchiveConverter {
    fn name(&self) -> &'static str {
        "zip"
    }

    fn priority(&self) -> i32 {
        PRIORITY_GENERIC_FILE_FORMAT
    }

    fn accepts(&self, bytes: &[u8], info: &StreamInfo) -> bool {
        info.ext_matches(&["zip"]) || is_zip_magic(bytes)
    }

    fn convert(
        &self,
        bytes: &[u8],
        info: &StreamInfo,
        engine: &MarkItDown,
        depth: usize,
    ) -> Result<DocumentConverterResult> {
        if depth >= MAX_ZIP_RECURSION_DEPTH {
            return Err(WikiError::Parse(
                "ZIP archive exceeded maximum safe recursion depth".to_string(),
            ));
        }
        let zip = ZipArchive::parse(bytes, ZipSafetyLimits::default())?;
        let title = info.default_title();
        let mut md = format!("# {title} (Archive)\n\n");
        let mut converted_count = 0_usize;

        for name in zip.entry_names().into_iter().take(64) {
            let Ok(entry_bytes) = zip.read_entry(name) else {
                continue;
            };
            let child_info = StreamInfo::from_path(Path::new(name));
            if let Ok(sub) = engine.convert_bytes_with_depth(&entry_bytes, &child_info, depth + 1) {
                converted_count += 1;
                let _ = writeln!(
                    md,
                    "## Archive Entry: `{name}`\n\n{}\n",
                    sub.markdown.trim()
                );
            } else if let Ok(txt) = String::from_utf8(entry_bytes)
                && !txt.trim().is_empty()
            {
                converted_count += 1;
                let _ = writeln!(md, "## Archive Entry: `{name}`\n\n{}\n", txt.trim());
            }
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("archive_entries".to_string(), converted_count.to_string());

        Ok(DocumentConverterResult {
            title,
            markdown: md,
            format: "zip".to_string(),
            metadata,
            warnings: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// Shared XML / HTML / GFM Table helpers (100% pure std)
// ---------------------------------------------------------------------------

fn render_gfm_table(rows: &[Vec<String>]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if cols == 0 {
        return String::new();
    }
    let mut out = String::new();
    for (r_idx, row) in rows.iter().enumerate() {
        out.push('|');
        for c in 0..cols {
            let cell = row
                .get(c)
                .map_or("", String::as_str)
                .replace('|', "\\|")
                .replace('\n', " ");
            let _ = write!(out, " {} |", cell.trim());
        }
        out.push('\n');
        if r_idx == 0 {
            out.push('|');
            for _ in 0..cols {
                out.push_str(" --- |");
            }
            out.push('\n');
        }
    }
    out
}

fn find_open_tag(xml: &str, from: usize, tag: &str) -> Option<usize> {
    let needle = format!("<{tag}");
    let mut pos = from;
    while let Some(rel) = xml[pos..].find(&needle) {
        let idx = pos + rel;
        let after = idx + needle.len();
        if after < xml.len() {
            let next_b = xml.as_bytes()[after];
            if next_b == b'>' || next_b == b'/' || next_b.is_ascii_whitespace() {
                return Some(idx);
            }
        }
        pos = idx + 1;
    }
    None
}

fn extract_balanced_block<'a>(
    xml: &'a str,
    open_pos: usize,
    tag: &str,
) -> Option<(&'a str, usize)> {
    let open_end = xml[open_pos..].find('>')? + open_pos + 1;
    if xml[open_pos..open_end].trim_end().ends_with("/>") {
        return Some(("", open_end));
    }
    let close_pat = format!("</{tag}>");
    let open_pat = format!("<{tag}");
    let mut depth = 1_usize;
    let mut cur = open_end;

    while cur < xml.len() {
        let next_open = find_open_tag(xml, cur, tag);
        let next_close = xml[cur..].find(&close_pat).map(|r| cur + r);
        match (next_open, next_close) {
            (Some(o), Some(c)) if o < c => {
                let oe = xml[o..].find('>')? + o + 1;
                if !xml[o..oe].trim_end().ends_with("/>") && xml[o..].starts_with(&open_pat) {
                    depth += 1;
                }
                cur = oe;
            }
            (_, Some(c)) => {
                depth -= 1;
                if depth == 0 {
                    return Some((&xml[open_end..c], c + close_pat.len()));
                }
                cur = c + close_pat.len();
            }
            (_, None) => return None,
        }
    }
    None
}

fn extract_xml_tag_text(xml: &str, tag: &str) -> Option<String> {
    let start = find_open_tag(xml, 0, tag)?;
    let (inner, _) = extract_balanced_block(xml, start, tag)?;
    Some(decode_xml_entities(inner.trim()))
}

fn extract_attr_value(tag_slice: &str, attr: &str) -> Option<String> {
    let low_slice = tag_slice.to_ascii_lowercase();
    let needle = format!("{}=", attr.to_ascii_lowercase());
    let mut pos = 0_usize;
    while let Some(rel) = low_slice[pos..].find(&needle) {
        let idx = pos + rel;
        let boundary_ok = idx == 0 || !low_slice.as_bytes()[idx - 1].is_ascii_alphanumeric();
        if boundary_ok {
            let rest = tag_slice[idx + needle.len()..].trim_start();
            if let Some(after) = rest.strip_prefix('"') {
                let end = after.find('"')?;
                return Some(after[..end].to_string());
            }
            if let Some(after) = rest.strip_prefix('\'') {
                let end = after.find('\'')?;
                return Some(after[..end].to_string());
            }
            let end = rest
                .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
                .unwrap_or(rest.len());
            return Some(rest[..end].to_string());
        }
        pos = idx + 1;
    }
    None
}

fn strip_xml_tags(raw: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    decode_xml_entities(&out)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn decode_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        if let Some(semi) = rest.find(';')
            && semi <= 12
        {
            let entity = &rest[..semi];
            let replacement = match entity {
                "amp" => Some("&".to_string()),
                "lt" => Some("<".to_string()),
                "gt" => Some(">".to_string()),
                "quot" => Some("\"".to_string()),
                "apos" => Some("'".to_string()),
                "nbsp" => Some(" ".to_string()),
                "mdash" => Some("—".to_string()),
                "ndash" => Some("–".to_string()),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string())
                }
                _ if entity.starts_with('#') => entity[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ => None,
            };
            if let Some(rep) = replacement {
                out.push_str(&rep);
                rest = &rest[semi + 1..];
                continue;
            }
        }
        out.push('&');
    }
    out.push_str(rest);
    out
}

fn extract_trailing_number(path: &str) -> usize {
    let stem = path.rsplit('/').next().unwrap_or(path);
    let digits: String = stem.chars().filter(char::is_ascii_digit).collect();
    digits.parse::<usize>().unwrap_or(usize::MAX)
}

fn extract_html_tag_inner<'a>(html: &'a str, tag: &str) -> Option<&'a str> {
    let (_, inner, _) = find_html_block(html, 0, tag)?;
    Some(inner)
}

fn find_html_block<'a>(html: &'a str, from: usize, tag: &str) -> Option<(usize, &'a str, usize)> {
    let low = html.to_ascii_lowercase();
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    let mut pos = from;
    while let Some(rel) = low[pos..].find(&open_pat) {
        let start = pos + rel;
        let after = start + open_pat.len();
        if after < low.len() {
            let nb = low.as_bytes()[after];
            if nb != b'>' && nb != b'/' && !nb.is_ascii_whitespace() {
                pos = start + 1;
                continue;
            }
        }
        let open_end = low[start..].find('>')? + start + 1;
        let close_rel = low[open_end..].find(&close_pat)?;
        let close_start = open_end + close_rel;
        return Some((
            start,
            &html[open_end..close_start],
            close_start + close_pat.len(),
        ));
    }
    None
}

fn strip_html_blocks(html: &str, tag: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut pos = 0_usize;
    while let Some((start, _, end)) = find_html_block(html, pos, tag) {
        out.push_str(&html[pos..start]);
        pos = end;
    }
    out.push_str(&html[pos..]);
    out
}

fn push_blank_line(out: &mut String) {
    if out.is_empty() {
        return;
    }
    if !out.ends_with("\n\n") {
        if out.ends_with('\n') {
            out.push('\n');
        } else {
            out.push_str("\n\n");
        }
    }
}

fn append_collapsed_whitespace(out: &mut String, text: &str) {
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !out.is_empty() && !out.ends_with([' ', '\n']) {
                out.push(' ');
            }
        } else {
            out.push(ch);
        }
    }
}

fn collapse_excess_blank_lines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut blank_run = 0_usize;
    for line in input.lines() {
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::deflate_zip::{build_stored_zip, zlib_encode_stored};

    #[test]
    fn markitdown_converts_docx_xlsx_pptx_pdf_html_csv_eml_rss_epub_zip_and_custom_priority() {
        let mut md = MarkItDown::new();

        // 1. DOCX
        let docx = build_stored_zip(&[
            (
                "docProps/core.xml",
                b"<cp:coreProperties><dc:title>Storage RFC</dc:title><dc:creator>Aswin</dc:creator></cp:coreProperties>",
            ),
            (
                "word/document.xml",
                b"<w:document><w:body><w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr><w:r><w:t>Architecture</w:t></w:r></w:p><w:p><w:r><w:t>CRC32C checksums protect WAL frames.</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Layer</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Latency</w:t></w:r></w:p></w:tc></w:tr><w:tr><w:tc><w:p><w:r><w:t>CSR</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>25us</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>",
            ),
        ]);
        let r_docx = md
            .convert_bytes(&docx, &StreamInfo::from_extension("docx"))
            .expect("docx");
        assert_eq!(r_docx.format, "docx");
        assert_eq!(r_docx.title, "Storage RFC");
        assert!(r_docx.markdown.contains("# Architecture"));
        assert!(r_docx.markdown.contains("| Layer | Latency |"));
        assert!(r_docx.markdown.contains("| CSR | 25us |"));

        // 2. XLSX
        let xlsx = build_stored_zip(&[
            (
                "xl/workbook.xml",
                b"<workbook><sheets><sheet name=\"Benchmarks\" sheetId=\"1\"/></sheets></workbook>",
            ),
            (
                "xl/sharedStrings.xml",
                b"<sst><si><t>Engine</t></si><si><t>Recall</t></si><si><t>AgentWiki</t></si></sst>",
            ),
            (
                "xl/worksheets/sheet1.xml",
                b"<worksheet><sheetData><row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"B1\" t=\"s\"><v>1</v></c></row><row r=\"2\"><c r=\"A2\" t=\"s\"><v>2</v></c><c r=\"B2\"><v>0.98</v></c></row></sheetData></worksheet>",
            ),
        ]);
        let r_xlsx = md
            .convert_bytes(&xlsx, &StreamInfo::from_extension("xlsx"))
            .expect("xlsx");
        assert_eq!(r_xlsx.format, "xlsx");
        assert!(r_xlsx.markdown.contains("## Benchmarks"));
        assert!(r_xlsx.markdown.contains("| AgentWiki | 0.98 |"));

        // 3. PPTX
        let pptx = build_stored_zip(&[
            (
                "ppt/slides/slide1.xml",
                b"<p:sld><a:p><a:r><a:t>LEANN Overview</a:t></a:r></a:p><a:p><a:r><a:t>Zero stored dense vectors</a:t></a:r></a:p></p:sld>",
            ),
            (
                "ppt/notesSlides/notesSlide1.xml",
                b"<p:notes><a:p><a:r><a:t>Explain CSR pruning ratio.</a:t></a:r></a:p></p:notes>",
            ),
        ]);
        let r_pptx = md
            .convert_bytes(&pptx, &StreamInfo::from_extension("pptx"))
            .expect("pptx");
        assert_eq!(r_pptx.format, "pptx");
        assert!(r_pptx.markdown.contains("## Slide 1"));
        assert!(r_pptx.markdown.contains("Zero stored dense vectors"));
        assert!(r_pptx.markdown.contains("Explain CSR pruning ratio."));

        // 4. PDF with `/FlateDecode` zlib stream!
        let pdf_stream = zlib_encode_stored(b"BT /F1 12 Tf (Pure-std PDF FlateDecode extraction works!) Tj T* (Port 7443 verified.) Tj ET");
        let mut pdf_bytes = b"%PDF-1.4\n1 0 obj << /Title (Design Paper) >> endobj\n2 0 obj << /Filter /FlateDecode >>\nstream\n".to_vec();
        pdf_bytes.extend_from_slice(&pdf_stream);
        pdf_bytes.extend_from_slice(b"\nendstream\nendobj\n%%EOF");
        let r_pdf = md
            .convert_bytes(&pdf_bytes, &StreamInfo::from_extension("pdf"))
            .expect("pdf");
        assert_eq!(r_pdf.format, "pdf");
        assert_eq!(r_pdf.title, "Design Paper");
        assert!(
            r_pdf
                .markdown
                .contains("Pure-std PDF FlateDecode extraction works!")
        );
        assert!(r_pdf.markdown.contains("Port 7443 verified."));

        // 5. HTML + CSV + EML (Base64 multipart) + RSS + EPUB + Recursive ZIP
        let html = b"<!DOCTYPE html><html><head><title>API Guide</title><script>alert(1)</script></head><body><h1>Endpoints</h1><p>Call <a href=\"https://example.org/v1\">/v1/query</a>.</p><table><tr><th>Method</th><th>Path</th></tr><tr><td>GET</td><td>/api/leann</td></tr></table></body></html>";
        let r_html = md
            .convert_bytes(html, &StreamInfo::from_extension("html"))
            .expect("html");
        assert_eq!(r_html.title, "API Guide");
        assert!(!r_html.markdown.contains("alert(1)"));
        assert!(
            r_html
                .markdown
                .contains("[/v1/query](https://example.org/v1)")
        );
        assert!(r_html.markdown.contains("| GET | /api/leann |"));

        let csv = b"model,ram_mb,notes\npotion-8m,4.51,\"4-bit, pure std\"\n";
        let r_csv = md
            .convert_bytes(csv, &StreamInfo::from_extension("csv"))
            .expect("csv");
        assert!(
            r_csv
                .markdown
                .contains("| potion-8m | 4.51 | 4-bit, pure std |")
        );

        let eml = b"From: alice@example.org\nTo: bob@example.org\nSubject: Release v0.9.0\nDate: Mon, 21 Dec 2026 10:00:00 +0000\nContent-Type: multipart/alternative; boundary=\"bnd42\"\n\n--bnd42\nContent-Type: text/plain\nContent-Transfer-Encoding: base64\n\nTUVSS0xFIFNZTkMgT0s=\n--bnd42--\n";
        let r_eml = md
            .convert_bytes(eml, &StreamInfo::from_extension("eml"))
            .expect("eml");
        assert_eq!(r_eml.title, "Release v0.9.0");
        assert!(r_eml.markdown.contains("MERKLE SYNC OK"));

        let rss = b"<?xml version=\"1.0\"?><rss><channel><title>Rust News</title><item><title>v0.9.0 Ships</title><link>https://example.org/v09</link><description>Zero deps!</description></item></channel></rss>";
        let r_rss = md
            .convert_bytes(rss, &StreamInfo::from_extension("rss"))
            .expect("rss");
        assert_eq!(r_rss.format, "rss");
        assert!(r_rss.markdown.contains("## v0.9.0 Ships"));

        let epub = build_stored_zip(&[
            (
                "META-INF/container.xml",
                b"<container><rootfiles><rootfile full-path=\"OEBPS/content.opf\"/></rootfiles></container>",
            ),
            (
                "OEBPS/content.opf",
                b"<package><metadata><dc:title>Hypergraph Book</dc:title></metadata><manifest><item id=\"c1\" href=\"ch1.xhtml\"/></manifest><spine><itemref idref=\"c1\"/></spine></package>",
            ),
            (
                "OEBPS/ch1.xhtml",
                b"<html><body><h2>Chapter 1</h2><p>Bi-temporal truth.</p></body></html>",
            ),
        ]);
        let r_epub = md
            .convert_bytes(&epub, &StreamInfo::from_extension("epub"))
            .expect("epub");
        assert_eq!(r_epub.format, "epub");
        assert_eq!(r_epub.title, "Hypergraph Book");
        assert!(r_epub.markdown.contains("## Chapter 1"));

        let outer_zip = build_stored_zip(&[("report.csv", csv), ("notes.html", html)]);
        let r_zip = md
            .convert_bytes(&outer_zip, &StreamInfo::from_extension("zip"))
            .expect("zip");
        assert_eq!(r_zip.format, "zip");
        assert!(r_zip.markdown.contains("Archive Entry: `report.csv`"));
        assert!(r_zip.markdown.contains("Archive Entry: `notes.html`"));

        // 6. Custom high-priority plugin override
        md.register_converter(Box::new(CustomOverride));
        let overridden = md
            .convert_bytes(csv, &StreamInfo::from_extension("csv"))
            .expect("custom override");
        assert_eq!(overridden.markdown, "CUSTOM_CSV_OVERRIDE");
    }

    struct CustomOverride;
    impl DocumentConverter for CustomOverride {
        fn name(&self) -> &'static str {
            "custom-csv"
        }
        fn priority(&self) -> i32 {
            -5
        }
        fn accepts(&self, _bytes: &[u8], info: &StreamInfo) -> bool {
            info.ext_matches(&["csv"])
        }
        fn convert(
            &self,
            _bytes: &[u8],
            _info: &StreamInfo,
            _engine: &MarkItDown,
            _depth: usize,
        ) -> Result<DocumentConverterResult> {
            Ok(DocumentConverterResult {
                title: "Custom Override".to_string(),
                markdown: "CUSTOM_CSV_OVERRIDE".to_string(),
                format: "custom-csv".to_string(),
                metadata: BTreeMap::new(),
                warnings: Vec::new(),
            })
        }
    }
}
