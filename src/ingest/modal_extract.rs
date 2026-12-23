//! `HKUDS/RAG-Anything`-Inspired Context-Aware Structural Modality Extraction
//! (`TableModalProcessor`, `EquationModalProcessor`, `DiagramModalProcessor`, `ContextExtractor`,
//! 100% pure-`std` safe Rust, zero external crates).
//!
//! Instead of flattening tables, mathematical formulas, and diagrams into undifferentiated prose
//! chunks, decomposes rich Markdown / `MarkItDown` documents into **first-class multimodal
//! entity nodes** (`modality=table|equation|diagram|figure`) bound to their parent document and
//! surrounding `±1` explanatory narrative paragraphs via `"belongs_to"` & `"context_of"` hyperedges.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, Opinion, Participant, ParticipantRole,
    SourceTrust, Timestamp,
};

/// Structural modality tag assigned to extracted non-prose document artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContentModality {
    /// Standard prose passage.
    Text,
    /// Structured Markdown / CSV / Excel tabular matrix.
    Table,
    /// Display or significant inline LaTeX mathematical formula.
    Equation,
    /// Fenced architectural/graph diagram (`mermaid`, `dot`, `plantuml`, `d2`).
    Diagram,
    /// Image or chart figure reference (`![caption](path)`).
    Figure,
}

impl ContentModality {
    /// Canonical lowercase modality slug used in `extra_frontmatter["modality"]` and filters.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Table => "table",
            Self::Equation => "equation",
            Self::Diagram => "diagram",
            Self::Figure => "figure",
        }
    }

    /// Parses a modality string (case-insensitive).
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "table" | "tables" => Self::Table,
            "equation" | "equations" | "math" | "formula" => Self::Equation,
            "diagram" | "diagrams" | "mermaid" | "chart" => Self::Diagram,
            "figure" | "figures" | "image" | "images" => Self::Figure,
            _ => Self::Text,
        }
    }
}

/// Summary statistics computed for a numeric column inside a [`ParsedTable`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnNumericStats {
    /// Number of valid numeric cells observed.
    pub count: usize,
    /// Minimum numeric value.
    pub min: f64,
    /// Maximum numeric value.
    pub max: f64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Column sum.
    pub sum: f64,
}

/// Structured representation extracted by `TableModalProcessor`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedTable {
    /// Active section heading above this table (if any).
    pub section_heading: String,
    /// Column header labels.
    pub headers: Vec<String>,
    /// Data rows aligned to `headers`.
    pub rows: Vec<Vec<String>>,
    /// Per-column numeric summary stats for columns with >= 1 numeric cell.
    pub numeric_stats: BTreeMap<String, ColumnNumericStats>,
    /// Surrounding `±1` narrative context extracted by `ContextExtractor`.
    pub surrounding_context: String,
    /// 1-indexed starting line inside source Markdown.
    pub line_start: usize,
}

/// Structured representation extracted by `EquationModalProcessor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEquation {
    /// Active section heading above this equation.
    pub section_heading: String,
    /// Raw LaTeX expression body.
    pub raw_latex: String,
    /// Distinct mathematical symbols, Greek macros, and variable identifiers.
    pub symbols: Vec<String>,
    /// `true` for display block equations (`$$...$$`, `\[...\]`, `\begin{equation}`), `false` for inline.
    pub is_display: bool,
    /// Surrounding `±1` explanatory prose defining variables/parameters.
    pub surrounding_context: String,
    /// 1-indexed starting line inside source Markdown.
    pub line_start: usize,
}

/// Structured representation extracted by `DiagramModalProcessor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDiagram {
    /// Active section heading above this diagram or figure.
    pub section_heading: String,
    /// Modality (`Diagram` for fenced blocks, `Figure` for `![caption](uri)`).
    pub modality: ContentModality,
    /// Diagram format (`mermaid`, `dot`, `plantuml`, `d2`, `image`).
    pub format: String,
    /// Caption or title extracted from image alt-text or diagram header.
    pub caption: String,
    /// Extracted node labels / entity identifiers parsed from Mermaid or DOT syntax.
    pub extracted_labels: Vec<String>,
    /// Number of directed/undirected edges detected in diagram source.
    pub edges_detected: usize,
    /// Raw source block or image target URI.
    pub raw_source: String,
    /// Surrounding `±1` narrative context.
    pub surrounding_context: String,
    /// 1-indexed starting line inside source Markdown.
    pub line_start: usize,
}

/// Report returned by [`extract_modal_entities_from_markdown`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModalExtractionReport {
    /// Parent document node ID linked via `"belongs_to"`.
    pub parent_node: NodeId,
    /// Extracted & persisted table nodes.
    pub table_nodes: Vec<NodeId>,
    /// Extracted & persisted equation nodes.
    pub equation_nodes: Vec<NodeId>,
    /// Extracted & persisted diagram & figure nodes.
    pub diagram_nodes: Vec<NodeId>,
    /// Total cross-modal hyperedges wired (`belongs_to` + `context_of` + entity mentions).
    pub cross_modal_edges_wired: usize,
    /// Parsed structured tables (for downstream analytical/ReWOO inspection).
    pub tables: Vec<ParsedTable>,
    /// Parsed structured equations.
    pub equations: Vec<ParsedEquation>,
    /// Parsed structured diagrams & figures.
    pub diagrams: Vec<ParsedDiagram>,
}

impl ModalExtractionReport {
    /// Returns all created modal entity node IDs (tables, equations, diagrams/figures).
    #[must_use]
    pub fn created_nodes(&self) -> Vec<NodeId> {
        let mut all = Vec::with_capacity(
            self.table_nodes.len() + self.equation_nodes.len() + self.diagram_nodes.len(),
        );
        all.extend_from_slice(&self.table_nodes);
        all.extend_from_slice(&self.equation_nodes);
        all.extend_from_slice(&self.diagram_nodes);
        all
    }

    /// Number of fenced code diagrams (`mermaid`/`dot`/`plantuml`/`d2`).
    #[must_use]
    pub fn diagram_count(&self) -> usize {
        self.diagrams
            .iter()
            .filter(|d| d.modality == ContentModality::Diagram)
            .count()
    }

    /// Number of image/figure embeds (`![caption](uri)`).
    #[must_use]
    pub fn figure_count(&self) -> usize {
        self.diagrams
            .iter()
            .filter(|d| d.modality == ContentModality::Figure)
            .count()
    }
}

/// Parses all Markdown pipe tables along with `ContextExtractor` surrounding prose and numeric
/// column statistics (`TableModalProcessor`).
#[must_use]
pub fn parse_markdown_tables(markdown: &str) -> Vec<ParsedTable> {
    let lines: Vec<&str> = markdown.lines().collect();
    let mut tables = Vec::new();
    let mut heading = String::new();
    let mut in_fence = false;
    let mut i = 0_usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            i += 1;
            continue;
        }
        if !in_fence && trimmed.starts_with('#') {
            heading = trimmed.trim_start_matches('#').trim().to_string();
            i += 1;
            continue;
        }
        if !in_fence
            && i + 1 < lines.len()
            && looks_like_table_row(trimmed)
            && is_table_separator(lines[i + 1].trim())
        {
            let start_idx = i;
            let headers = split_table_cells(trimmed);
            let mut rows = Vec::new();
            i += 2;
            while i < lines.len() && looks_like_table_row(lines[i].trim()) {
                let mut cells = split_table_cells(lines[i].trim());
                cells.resize(headers.len(), String::new());
                rows.push(cells);
                i += 1;
            }
            if !headers.is_empty() && !rows.is_empty() {
                let numeric_stats = compute_table_numeric_stats(&headers, &rows);
                let surrounding_context = extract_surrounding_context(&lines, start_idx, i);
                tables.push(ParsedTable {
                    section_heading: heading.clone(),
                    headers,
                    rows,
                    numeric_stats,
                    surrounding_context,
                    line_start: start_idx + 1,
                });
            }
            continue;
        }
        i += 1;
    }
    tables
}

/// Parses display (`$$...$$`, `\[...\]`, `\begin{equation}`) and significant inline (`$...$`)
/// mathematical equations along with symbols and `ContextExtractor` prose (`EquationModalProcessor`).
#[must_use]
pub fn parse_markdown_equations(markdown: &str) -> Vec<ParsedEquation> {
    let lines: Vec<&str> = markdown.lines().collect();
    let mut out = Vec::new();
    let mut heading = String::new();
    let mut in_fence = false;
    let mut i = 0_usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            i += 1;
            continue;
        }
        if !in_fence && trimmed.starts_with('#') {
            heading = trimmed.trim_start_matches('#').trim().to_string();
            i += 1;
            continue;
        }
        if in_fence {
            i += 1;
            continue;
        }

        // 1. Single-line or multi-line `$$ ... $$` display block
        if let Some(after_open) = trimmed.strip_prefix("$$") {
            let start_idx = i;
            let raw = if let Some(inner) = after_open.strip_suffix("$$")
                && !after_open.is_empty()
            {
                i += 1;
                inner.trim().to_string()
            } else {
                let mut acc = Vec::new();
                if !after_open.trim().is_empty() {
                    acc.push(after_open.trim().to_string());
                }
                i += 1;
                while i < lines.len() {
                    let lt = lines[i].trim();
                    if let Some(before_close) = lt.strip_suffix("$$") {
                        if !before_close.trim().is_empty() {
                            acc.push(before_close.trim().to_string());
                        }
                        i += 1;
                        break;
                    }
                    acc.push(lt.to_string());
                    i += 1;
                }
                acc.join(" ")
            };
            if !raw.is_empty() {
                let symbols = extract_latex_symbols(&raw);
                let ctx = extract_surrounding_context(&lines, start_idx, i);
                out.push(ParsedEquation {
                    section_heading: heading.clone(),
                    raw_latex: raw,
                    symbols,
                    is_display: true,
                    surrounding_context: ctx,
                    line_start: start_idx + 1,
                });
            }
            continue;
        }

        // 2. `\begin{equation} ... \end{equation}` or `\[ ... \]`
        if trimmed.starts_with("\\begin{equation") || trimmed.starts_with("\\[") {
            let start_idx = i;
            let is_bracket = trimmed.starts_with("\\[");
            let mut acc = Vec::new();
            let first = if is_bracket {
                trimmed.trim_start_matches("\\[").trim_end_matches("\\]")
            } else {
                trimmed
            };
            if !first.trim().is_empty() && is_bracket {
                acc.push(first.trim().to_string());
            }
            if is_bracket && trimmed.ends_with("\\]") && trimmed.len() > 4 {
                i += 1;
            } else {
                i += 1;
                while i < lines.len() {
                    let lt = lines[i].trim();
                    if (!is_bracket && lt.contains("\\end{equation"))
                        || (is_bracket && lt.ends_with("\\]"))
                    {
                        if is_bracket {
                            let pre = lt.trim_end_matches("\\]").trim();
                            if !pre.is_empty() {
                                acc.push(pre.to_string());
                            }
                        }
                        i += 1;
                        break;
                    }
                    acc.push(lt.to_string());
                    i += 1;
                }
            }
            let raw = acc.join(" ").trim().to_string();
            if !raw.is_empty() {
                let symbols = extract_latex_symbols(&raw);
                let ctx = extract_surrounding_context(&lines, start_idx, i);
                out.push(ParsedEquation {
                    section_heading: heading.clone(),
                    raw_latex: raw,
                    symbols,
                    is_display: true,
                    surrounding_context: ctx,
                    line_start: start_idx + 1,
                });
            }
            continue;
        }

        // 3. Significant inline `$ ... $` formulas (avoiding currency like `$100`)
        for expr in extract_inline_latex(trimmed) {
            if is_significant_math_expr(&expr) {
                let symbols = extract_latex_symbols(&expr);
                let ctx = extract_surrounding_context(&lines, i, i + 1);
                out.push(ParsedEquation {
                    section_heading: heading.clone(),
                    raw_latex: expr,
                    symbols,
                    is_display: false,
                    surrounding_context: ctx,
                    line_start: i + 1,
                });
            }
        }
        i += 1;
    }
    out
}

/// Parses fenced diagrams (`mermaid`, `dot`, `graphviz`, `plantuml`, `d2`) and Markdown image
/// figures (`![caption](uri)`) along with extracted node labels and surrounding prose
/// (`DiagramModalProcessor`).
#[must_use]
pub fn parse_markdown_diagrams(markdown: &str) -> Vec<ParsedDiagram> {
    let lines: Vec<&str> = markdown.lines().collect();
    let mut out = Vec::new();
    let mut heading = String::new();
    let mut i = 0_usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with('#') {
            heading = trimmed.trim_start_matches('#').trim().to_string();
            i += 1;
            continue;
        }
        if let Some(lang_raw) = trimmed.strip_prefix("```") {
            let lang = lang_raw
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let start_idx = i;
            let mut body = Vec::new();
            i += 1;
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                body.push(lines[i]);
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            if matches!(
                lang.as_str(),
                "mermaid" | "dot" | "graphviz" | "plantuml" | "d2"
            ) {
                let raw_src = body.join("\n");
                let (labels, edges) = extract_diagram_labels_and_edges(&raw_src);
                let caption = if heading.is_empty() {
                    format!("{lang} diagram")
                } else {
                    format!("{heading} ({lang} diagram)")
                };
                let ctx = extract_surrounding_context(&lines, start_idx, i);
                out.push(ParsedDiagram {
                    section_heading: heading.clone(),
                    modality: ContentModality::Diagram,
                    format: lang,
                    caption,
                    extracted_labels: labels,
                    edges_detected: edges,
                    raw_source: raw_src,
                    surrounding_context: ctx,
                    line_start: start_idx + 1,
                });
            }
            continue;
        }

        // Markdown image/figure `![caption](uri)`
        if let Some((caption, uri)) = parse_markdown_image(trimmed) {
            let ctx = extract_surrounding_context(&lines, i, i + 1);
            let labels: Vec<String> = caption
                .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .filter(|w| w.len() >= 3)
                .map(ToString::to_string)
                .collect();
            out.push(ParsedDiagram {
                section_heading: heading.clone(),
                modality: ContentModality::Figure,
                format: "image".to_string(),
                caption,
                extracted_labels: labels,
                edges_detected: 0,
                raw_source: uri,
                surrounding_context: ctx,
                line_start: i + 1,
            });
        }
        i += 1;
    }
    out
}

/// Runs all three `RAG-Anything` modality processors (`Table`, `Equation`, `Diagram`/`Figure`)
/// with `ContextExtractor` surrounding prose, retains each artifact as a first-class entity node
/// in `store`, and wires `"belongs_to"` cross-modal hyperedges back to `parent_node` and any
/// existing matching entity nodes in `store`.
pub fn extract_modal_entities_from_markdown(
    store: &mut HypergraphStore,
    parent_node: NodeId,
    doc_title: &str,
    markdown: &str,
    now: Timestamp,
) -> ModalExtractionReport {
    let tables = parse_markdown_tables(markdown);
    let equations = parse_markdown_equations(markdown);
    let diagrams = parse_markdown_diagrams(markdown);

    let mut table_nodes = Vec::new();
    let mut equation_nodes = Vec::new();
    let mut diagram_nodes = Vec::new();
    let mut cross_modal_edges_wired = 0_usize;

    // Collect existing active entity titles for deterministic cross-modal entity linking.
    let existing_entities: Vec<(String, NodeId)> = store
        .nodes()
        .filter(|n| n.id != parent_node && n.status == crate::model::NodeStatus::Active)
        .filter(|n| n.title.len() >= 4)
        .map(|n| (n.title.to_ascii_lowercase(), n.id))
        .collect();

    // 1. Retain parsed tables
    for (idx, tbl) in tables.iter().enumerate() {
        let title = if tbl.section_heading.is_empty() {
            format!("{doc_title} — Table #{}", idx + 1)
        } else {
            format!("{} — Table #{}", tbl.section_heading, idx + 1)
        };
        let mut stats_summary = String::new();
        for (col, st) in &tbl.numeric_stats {
            let _ = write!(
                stats_summary,
                "{col}[min={:.2}, max={:.2}, mean={:.2}, sum={:.2}]; ",
                st.min, st.max, st.mean, st.sum
            );
        }
        let digest = format!(
            "Table ({} cols x {} rows): headers=[{}] {}{}",
            tbl.headers.len(),
            tbl.rows.len(),
            tbl.headers.join(", "),
            if stats_summary.is_empty() {
                String::new()
            } else {
                format!("| stats: {stats_summary}")
            },
            if tbl.surrounding_context.is_empty() {
                String::new()
            } else {
                format!(
                    "| context: {}",
                    truncate_chars(&tbl.surrounding_context, 140)
                )
            }
        );
        let mut body = format!(
            "Section: {}\nColumns: {}\nRows ({}):\n",
            tbl.section_heading,
            tbl.headers.join(" | "),
            tbl.rows.len()
        );
        for row in &tbl.rows {
            let _ = writeln!(body, "| {} |", row.join(" | "));
        }
        if !stats_summary.is_empty() {
            let _ = writeln!(body, "\nNumeric Summary: {stats_summary}");
        }
        if !tbl.surrounding_context.is_empty() {
            let _ = writeln!(body, "\nSurrounding Context:\n{}", tbl.surrounding_context);
        }

        let nid = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, title, body.clone(), now)
                .with_digest(digest)
                .with_tags(["modality:table", "table"])
                .with_trust(SourceTrust::CuratedWiki, 0.92),
        );
        if let Some(n) = store.node_mut(nid) {
            n.okf_type = Some("Table".to_string());
            n.extra_frontmatter.insert(
                "modality".to_string(),
                ContentModality::Table.as_str().to_string(),
            );
            n.extra_frontmatter
                .insert("columns".to_string(), tbl.headers.join(","));
            n.extra_frontmatter
                .insert("row_count".to_string(), tbl.rows.len().to_string());
            n.extra_frontmatter
                .insert("line_start".to_string(), tbl.line_start.to_string());
        }
        table_nodes.push(nid);
        cross_modal_edges_wired +=
            wire_cross_modal_links(store, parent_node, nid, &body, &existing_entities, now);
    }

    // 2. Retain parsed equations
    for (idx, eq) in equations.iter().enumerate() {
        let title = if eq.section_heading.is_empty() {
            format!("{doc_title} — Equation #{}", idx + 1)
        } else {
            format!("{} — Equation #{}", eq.section_heading, idx + 1)
        };
        let digest = format!(
            "Equation: {} | symbols=[{}] | context: {}",
            truncate_chars(&eq.raw_latex, 100),
            eq.symbols.join(", "),
            truncate_chars(&eq.surrounding_context, 120)
        );
        let body = format!(
            "Section: {}\nLaTeX: {}\nSymbols: {}\nSurrounding Context:\n{}",
            eq.section_heading,
            eq.raw_latex,
            eq.symbols.join(", "),
            eq.surrounding_context
        );
        let nid = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, title, body.clone(), now)
                .with_digest(digest)
                .with_tags(["modality:equation", "equation", "math"])
                .with_trust(SourceTrust::CuratedWiki, 0.92),
        );
        if let Some(n) = store.node_mut(nid) {
            n.okf_type = Some("Equation".to_string());
            n.extra_frontmatter.insert(
                "modality".to_string(),
                ContentModality::Equation.as_str().to_string(),
            );
            n.extra_frontmatter
                .insert("symbols".to_string(), eq.symbols.join(","));
            n.extra_frontmatter
                .insert("line_start".to_string(), eq.line_start.to_string());
        }
        equation_nodes.push(nid);
        cross_modal_edges_wired +=
            wire_cross_modal_links(store, parent_node, nid, &body, &existing_entities, now);
    }

    // 3. Retain parsed diagrams & figures
    for (idx, dg) in diagrams.iter().enumerate() {
        let title = if dg.caption.is_empty() {
            format!("{doc_title} — Diagram #{}", idx + 1)
        } else {
            dg.caption.clone()
        };
        let digest = format!(
            "{} ({}, {} edges): labels=[{}] | context: {}",
            dg.modality.as_str(),
            dg.format,
            dg.edges_detected,
            dg.extracted_labels.join(", "),
            truncate_chars(&dg.surrounding_context, 120)
        );
        let body = format!(
            "Section: {}\nFormat: {}\nCaption: {}\nLabels: {}\nEdges: {}\nSource:\n{}\nSurrounding Context:\n{}",
            dg.section_heading,
            dg.format,
            dg.caption,
            dg.extracted_labels.join(", "),
            dg.edges_detected,
            dg.raw_source,
            dg.surrounding_context
        );
        let mod_tag = format!("modality:{}", dg.modality.as_str());
        let nid = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, title, body.clone(), now)
                .with_digest(digest)
                .with_tags([mod_tag.as_str(), dg.modality.as_str(), dg.format.as_str()])
                .with_trust(SourceTrust::CuratedWiki, 0.90),
        );
        if let Some(n) = store.node_mut(nid) {
            n.okf_type = Some(
                if dg.modality == ContentModality::Figure {
                    "Figure"
                } else {
                    "Diagram"
                }
                .to_string(),
            );
            n.extra_frontmatter
                .insert("modality".to_string(), dg.modality.as_str().to_string());
            n.extra_frontmatter
                .insert("diagram_format".to_string(), dg.format.clone());
            n.extra_frontmatter
                .insert("line_start".to_string(), dg.line_start.to_string());
        }
        diagram_nodes.push(nid);
        cross_modal_edges_wired +=
            wire_cross_modal_links(store, parent_node, nid, &body, &existing_entities, now);
    }

    ModalExtractionReport {
        parent_node,
        table_nodes,
        equation_nodes,
        diagram_nodes,
        cross_modal_edges_wired,
        tables,
        equations,
        diagrams,
    }
}

fn wire_cross_modal_links(
    store: &mut HypergraphStore,
    parent_node: NodeId,
    modal_node: NodeId,
    body: &str,
    existing_entities: &[(String, NodeId)],
    now: Timestamp,
) -> usize {
    let mut wired = 0_usize;
    let op = Opinion::from_source(SourceTrust::CuratedWiki, 0.92);

    // 1. Hierarchical `belongs_to` link to parent document
    if store.node(parent_node).is_some()
        && store
            .add_hyperedge(
                EdgeKind::ContainsPassage,
                "belongs_to",
                vec![
                    Participant::new(parent_node, ParticipantRole::Source),
                    Participant::new(modal_node, ParticipantRole::Object),
                ],
                1.25,
                op,
                BiTemporal::at(now),
            )
            .is_ok()
    {
        wired += 1;
    }

    // 2. N-ary cross-modal `MentionsEntity` link to matching existing entities (bounded to top 8)
    let low = body.to_ascii_lowercase();
    let mut matched = Vec::new();
    for (etitle, eid) in existing_entities {
        if *eid != modal_node && low.contains(etitle.as_str()) {
            matched.push(*eid);
            if matched.len() >= 8 {
                break;
            }
        }
    }
    if !matched.is_empty() {
        let mut parts = vec![Participant::new(modal_node, ParticipantRole::Source)];
        for eid in matched {
            parts.push(Participant::new(eid, ParticipantRole::Object));
        }
        if store
            .add_hyperedge(
                EdgeKind::MentionsEntity,
                "cross_modal_mentions",
                parts,
                1.20,
                op,
                BiTemporal::at(now),
            )
            .is_ok()
        {
            wired += 1;
        }
    }
    wired
}

fn looks_like_table_row(line: &str) -> bool {
    let pipe_count = line.chars().filter(|&c| c == '|').count();
    pipe_count >= 2 && !line.starts_with('#')
}

fn is_table_separator(line: &str) -> bool {
    if !line.contains('-') || !line.contains('|') {
        return false;
    }
    line.chars()
        .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

fn split_table_cells(line: &str) -> Vec<String> {
    let trimmed = line.trim().trim_start_matches('|').trim_end_matches('|');
    trimmed
        .split('|')
        .map(|cell| cell.trim().to_string())
        .collect()
}

fn parse_cell_number(raw: &str) -> Option<f64> {
    let cleaned: String = raw
        .trim()
        .trim_matches('*')
        .trim_matches('`')
        .replace([',', '$', '€', '£', '%', '×'], "");
    let first_tok = cleaned.split_whitespace().next()?;
    let stripped = first_tok.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    if stripped.is_empty() {
        return None;
    }
    stripped.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn compute_table_numeric_stats(
    headers: &[String],
    rows: &[Vec<String>],
) -> BTreeMap<String, ColumnNumericStats> {
    let mut stats = BTreeMap::new();
    for (ci, header) in headers.iter().enumerate() {
        if header.trim().is_empty() {
            continue;
        }
        let nums: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.get(ci).and_then(|c| parse_cell_number(c)))
            .collect();
        if !nums.is_empty() {
            let min = nums.iter().copied().fold(f64::INFINITY, f64::min);
            let max = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = nums.iter().sum();
            let mean = sum / nums.len() as f64;
            stats.insert(
                header.clone(),
                ColumnNumericStats {
                    count: nums.len(),
                    min,
                    max,
                    mean,
                    sum,
                },
            );
        }
    }
    stats
}

fn extract_surrounding_context(lines: &[&str], start: usize, end: usize) -> String {
    let mut parts = Vec::new();
    // Up to 2 non-empty narrative lines before the artifact
    let mut prev = Vec::new();
    let mut j = start;
    while j > 0 && prev.len() < 2 {
        j -= 1;
        let t = lines[j].trim();
        if t.is_empty() || t.starts_with("```") || looks_like_table_row(t) {
            if !prev.is_empty() {
                break;
            }
            continue;
        }
        prev.push(t.to_string());
    }
    prev.reverse();
    parts.extend(prev);

    // Up to 2 non-empty narrative lines after the artifact
    let mut next_cnt = 0_usize;
    let mut k = end;
    while k < lines.len() && next_cnt < 2 {
        let t = lines[k].trim();
        k += 1;
        if t.is_empty() || t.starts_with("```") || looks_like_table_row(t) {
            if next_cnt > 0 {
                break;
            }
            continue;
        }
        parts.push(t.to_string());
        next_cnt += 1;
    }
    parts.join(" ")
}

fn extract_inline_latex(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'$' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'$' {
                i += 2;
                continue;
            }
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b'$' {
                end += 1;
            }
            if end < bytes.len() && end > start {
                let inner = line[start..end].trim();
                if !inner.is_empty() {
                    out.push(inner.to_string());
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn is_significant_math_expr(expr: &str) -> bool {
    expr.len() >= 4
        && (expr.contains('=')
            || expr.contains('\\')
            || expr.contains('^')
            || expr.contains('_')
            || expr.contains('/'))
        && !expr
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == ',')
}

fn extract_latex_symbols(latex: &str) -> Vec<String> {
    let mut syms = BTreeSet::new();
    let chars: Vec<char> = latex.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        if chars[i] == '\\' {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            if i > start + 1 {
                let cmd: String = chars[start..i].iter().collect();
                if !matches!(
                    cmd.as_str(),
                    "\\left" | "\\right" | "\\text" | "\\mathrm" | "\\mathbf" | "\\begin" | "\\end"
                ) {
                    syms.insert(cmd);
                }
            }
            continue;
        }
        if chars[i].is_ascii_alphabetic() {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if ident.len() >= 2 || matches!(ident.as_str(), "x" | "y" | "z" | "k" | "n" | "q" | "t")
            {
                syms.insert(ident);
            }
            continue;
        }
        i += 1;
    }
    syms.into_iter().take(24).collect()
}

fn extract_diagram_labels_and_edges(src: &str) -> (Vec<String>, usize) {
    let mut labels = BTreeSet::new();
    let mut edges = 0_usize;
    for line in src.lines() {
        let t = line.trim();
        if t.is_empty()
            || t.starts_with("%%")
            || t.starts_with("//")
            || t.starts_with("flowchart")
            || t.starts_with("graph ")
            || t.starts_with("sequenceDiagram")
            || t.starts_with("digraph")
        {
            continue;
        }
        if t.contains("-->") || t.contains("->") || t.contains("--") || t.contains("==>") {
            edges += 1;
        }
        // Extract bracketed Mermaid labels `["Label"]` / `[Label]` / `(Label)` and quoted DOT labels
        for (open, close) in [('[', ']'), ('(', ')'), ('"', '"')] {
            let mut rest = t;
            while let Some(s) = rest.find(open) {
                let after = &rest[s + 1..];
                if let Some(e) = after.find(close) {
                    let cand = after[..e].trim().trim_matches('"').trim();
                    if cand.len() >= 2 && cand.len() <= 64 && !cand.contains("-->") {
                        labels.insert(cand.to_string());
                    }
                    rest = &after[e + 1..];
                } else {
                    break;
                }
            }
        }
    }
    (labels.into_iter().take(32).collect(), edges)
}

fn parse_markdown_image(line: &str) -> Option<(String, String)> {
    let start = line.find("![")?;
    let after_bang = &line[start + 2..];
    let close_alt = after_bang.find("](")?;
    let caption = after_bang[..close_alt].trim().to_string();
    let after_paren = &after_bang[close_alt + 2..];
    let close_uri = after_paren.find(')')?;
    let uri = after_paren[..close_uri].trim().to_string();
    if caption.is_empty() && uri.is_empty() {
        None
    } else {
        Some((caption, uri))
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max).collect();
        format!("{cut}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::MetadataFilter;

    #[test]
    fn extracts_tables_equations_and_diagrams_with_belongs_to_edges_and_modality_filter() {
        let md = r"# Retrieval Architecture

The ACT-R base-level activation decays with a power law over time.

$$B_i(t) = \ln \sum_{j} (t - t_j)^{-d}$$

Here $d = 0.5$ controls forgetting speed across retrieval traces.

## Latency Benchmarks

Measured release query latencies across index sizes:

| Index | Nodes | LatencyMs | Recall |
| --- | --- | --- | --- |
| FlatBM25 | 5000 | 4.2 | 44.4% |
| AgentWiki | 5000 | 1.08 | 100.0% |

AgentWiki achieves sub-2ms search even at 5,000 nodes.

## Pipeline Diagram

```mermaid
flowchart LR
    Query[User Query] --> BM25[BM25+ Index]
    BM25 --> Hypergraph[Hypergraph PPR]
```

![Latency Scaling Chart](charts/latency.png)
";
        let mut store = HypergraphStore::new();
        let now = Timestamp(500);
        let parent = store.insert_raw_node(NodeDraft::new(
            NodeKind::WikiPage,
            "Retrieval Architecture",
            md,
            now,
        ));
        let _entity = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "AgentWiki",
            "Hypergraph engine",
            now,
        ));

        let rep = extract_modal_entities_from_markdown(
            &mut store,
            parent,
            "Retrieval Architecture",
            md,
            now,
        );
        assert_eq!(rep.table_nodes.len(), 1);
        assert_eq!(rep.equation_nodes.len(), 2); // display $$...$$ + inline $d = 0.5$
        assert_eq!(rep.diagram_nodes.len(), 2); // mermaid + figure
        assert!(rep.cross_modal_edges_wired >= 5);

        let tbl = &rep.tables[0];
        assert_eq!(tbl.headers, vec!["Index", "Nodes", "LatencyMs", "Recall"]);
        assert_eq!(tbl.rows.len(), 2);
        let lat_stats = &tbl.numeric_stats["LatencyMs"];
        assert!((lat_stats.min - 1.08).abs() < 1e-6);
        assert!((lat_stats.max - 4.2).abs() < 1e-6);
        assert!(tbl.surrounding_context.contains("sub-2ms"));

        let eq = &rep.equations[0];
        assert!(eq.is_display);
        assert!(eq.symbols.iter().any(|s| s == "\\ln" || s == "\\sum"));
        assert!(eq.surrounding_context.contains("power law"));

        let flt_tbl = MetadataFilter::parse_expr("modality==table").expect("flt");
        let tbl_node = store.node(rep.table_nodes[0]).expect("tbl node");
        assert!(flt_tbl.matches(tbl_node));
        let parent_n = store.node(parent).expect("parent");
        assert!(!flt_tbl.matches(parent_n));
    }
}
