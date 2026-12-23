//! `iwe-org/iwe`-Inspired Depth-Limited Graph `squash`, Structural Markdown Refactoring
//! (`extract`, `inline`, `normalize`), and Graphviz `export dot` (100% pure-`std` safe Rust,
//! 0 external crates).
//!
//! - **Cycle-Safe Heading-Shifting `squash`:** Collapses a multi-document hypergraph subtree
//!   into a single coherent linear Markdown document up to `--depth N` and `--max-tokens`,
//!   automatically shifting ATX headings (`# -> ## -> ###`, clamped to `H6`) outside fenced code
//!   blocks while preventing infinite loops on circular links.
//! - **Structural Refactoring (`extract` & `inline`):** Moves a Markdown section out into a new
//!   file (promoting its headings & inserting a clean link), or pulls a linked file back inline
//!   (shifting its headings under the enclosing parent heading).
//! - **Workspace `normalize`:** Repairs skipped heading levels (`H1 -> H4` -> `H1 -> H2`) and
//!   refreshes stale `[Old Title](target.md)` link text against each target's live `# H1` title.
//! - **Graphviz `DOT` Export:** Deterministic `digraph AgentWiki` output for visualization.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Result, WikiError};
use crate::graph::{HypergraphStore, is_node_set_anchor};
use crate::model::node::estimate_tokens;
use crate::model::{EdgeKind, NodeId, NodeKind, NodeStatus};

// =============================================================================
// 1. Depth-Limited Cycle-Safe Graph `squash`
// =============================================================================

/// Configuration for [`squash_node_graph`].
#[derive(Debug, Clone)]
pub struct SquashConfig {
    /// Maximum hop depth to recursively transclude (`0` = root node only).
    pub max_depth: usize,
    /// Hard approximate token budget across the squashed Markdown output.
    pub max_tokens: usize,
    /// Optional edge-kind allowlist (empty = follow `WikiLink`, `SkillRequires`, `ContainsPassage`,
    /// `WorkflowStep`, `Supports`, `FactRelation`, `CodeDefines`).
    pub edge_kinds: Vec<EdgeKind>,
    /// Include compact `<!-- node: nX depth: d -->` provenance comments above transcluded sections.
    pub include_provenance: bool,
}

impl Default for SquashConfig {
    fn default() -> Self {
        Self {
            max_depth: 2,
            max_tokens: 4_000,
            edge_kinds: Vec::new(),
            include_provenance: true,
        }
    }
}

/// Output produced by [`squash_node_graph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SquashReport {
    /// Starting root node ID.
    pub root_id: NodeId,
    /// Ordered list of nodes transcluded into the squashed document.
    pub included_nodes: Vec<NodeId>,
    /// Maximum depth actually expanded.
    pub max_depth_reached: usize,
    /// Number of back-edges / circular references skipped cleanly.
    pub cycles_avoided: usize,
    /// Approximate token count of [`Self::markdown`].
    pub total_tokens: usize,
    /// Single linear heading-shifted Markdown document.
    pub markdown: String,
}

/// Recursively squashes a hypergraph subtree starting at `root_id` into one coherent linear
/// Markdown document with automatic ATX heading-level shifting and deterministic cycle protection.
pub fn squash_node_graph(
    store: &HypergraphStore,
    root_id: NodeId,
    cfg: &SquashConfig,
) -> Result<SquashReport> {
    if store.node(root_id).is_none() {
        return Err(WikiError::NodeNotFound(root_id));
    }

    let mut visited = BTreeSet::new();
    let mut included = Vec::new();
    let mut out = String::new();
    let mut max_depth_reached = 0_usize;
    let mut cycles_avoided = 0_usize;

    squash_dfs(
        store,
        root_id,
        0,
        cfg,
        &mut visited,
        &mut included,
        &mut max_depth_reached,
        &mut cycles_avoided,
        &mut out,
    );

    let total_tokens = estimate_tokens(&out);
    Ok(SquashReport {
        root_id,
        included_nodes: included,
        max_depth_reached,
        cycles_avoided,
        total_tokens,
        markdown: out,
    })
}

#[allow(clippy::too_many_arguments)]
fn squash_dfs(
    store: &HypergraphStore,
    nid: NodeId,
    depth: usize,
    cfg: &SquashConfig,
    visited: &mut BTreeSet<NodeId>,
    included: &mut Vec<NodeId>,
    max_depth_reached: &mut usize,
    cycles_avoided: &mut usize,
    out: &mut String,
) {
    if !visited.insert(nid) {
        *cycles_avoided += 1;
        return;
    }
    let Some(node) = store.node(nid) else {
        return;
    };
    if node.status != NodeStatus::Active || is_node_set_anchor(node) {
        return;
    }

    let heading_level = (depth + 1).min(6);
    let hashes = "#".repeat(heading_level);
    let shifted_body = shift_markdown_headings(&node.content.full, depth + 1);
    let mut section = String::new();
    if cfg.include_provenance {
        let _ = writeln!(section, "<!-- node: {nid} depth: {depth} -->");
    }
    let _ = writeln!(section, "{hashes} {}", node.title);
    if let Some(ref loc) = node.source_loc {
        let _ = writeln!(section, "_Source: `{loc}`_");
    }
    section.push('\n');
    section.push_str(shifted_body.trim());
    section.push_str("\n\n");

    let next_tokens = estimate_tokens(out) + estimate_tokens(&section);
    if !included.is_empty() && next_tokens > cfg.max_tokens {
        return;
    }

    out.push_str(&section);
    included.push(nid);
    if depth > *max_depth_reached {
        *max_depth_reached = depth;
    }

    if depth >= cfg.max_depth {
        return;
    }

    // Collect deterministic outgoing / neighbor children along allowed edges.
    let mut children = Vec::new();
    for &eid in store.incident_edges(nid) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.temporal.valid_to.is_some() {
            continue;
        }
        let kind_allowed = if cfg.edge_kinds.is_empty() {
            matches!(
                edge.kind,
                EdgeKind::WikiLink
                    | EdgeKind::SkillRequires
                    | EdgeKind::ContainsPassage
                    | EdgeKind::WorkflowStep
                    | EdgeKind::Supports
                    | EdgeKind::FactRelation
                    | EdgeKind::CodeDefines
            )
        } else {
            cfg.edge_kinds.contains(&edge.kind)
        };
        if !kind_allowed {
            continue;
        }
        for p in &edge.participants {
            if p.node != nid && !children.contains(&p.node) {
                children.push(p.node);
            }
        }
    }
    children.sort();
    for child in children {
        if visited.contains(&child) {
            *cycles_avoided += 1;
            continue;
        }
        squash_dfs(
            store,
            child,
            depth + 1,
            cfg,
            visited,
            included,
            max_depth_reached,
            cycles_avoided,
            out,
        );
    }
}

/// Shifts every ATX heading (`#`..`######`) in `markdown` by `delta` levels (clamped to `1..=6`),
/// strictly skipping lines inside fenced code blocks.
#[must_use]
pub fn shift_markdown_headings(markdown: &str, delta: usize) -> String {
    if delta == 0 {
        return markdown.to_string();
    }
    let mut out = String::with_capacity(markdown.len() + 32);
    let mut in_fence = false;
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if !in_fence && let Some((lvl, title)) = parse_atx(trimmed) {
            let new_lvl = (usize::from(lvl) + delta).min(6);
            let _ = writeln!(out, "{} {title}", "#".repeat(new_lvl));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Adjusts ATX headings by a signed shift (`promote` negative or `demote` positive), clamped to `1..=6`.
#[must_use]
pub fn adjust_markdown_headings(markdown: &str, signed_delta: isize) -> String {
    if signed_delta == 0 {
        return markdown.to_string();
    }
    let mut out = String::with_capacity(markdown.len() + 32);
    let mut in_fence = false;
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if !in_fence && let Some((lvl, title)) = parse_atx(trimmed) {
            let shifted = (isize::from(lvl) + signed_delta).clamp(1, 6) as usize;
            let _ = writeln!(out, "{} {title}", "#".repeat(shifted));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

// =============================================================================
// 2. Structural Markdown Refactoring (`extract`, `inline`, `normalize`)
// =============================================================================

/// Result of [`extract_section_to_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractReport {
    /// Original source Markdown path.
    pub source_file: String,
    /// Newly written extracted file path.
    pub extracted_file: String,
    /// Heading title extracted.
    pub extracted_title: String,
    /// Line count moved into the new file.
    pub lines_extracted: usize,
    /// Link inserted into `source_file`.
    pub inserted_link: String,
}

/// Extracts a matching ATX heading section (plus its nested sub-sections) from `source_path`
/// into a new Markdown file at `new_rel_path` (relative to `source_path`'s directory), promoting
/// headings cleanly so the extracted file starts at `# H1` and leaving a `[Title](rel)` link.
pub fn extract_section_to_file(
    source_path: impl AsRef<Path>,
    heading_query: &str,
    new_rel_path: &str,
) -> Result<ExtractReport> {
    let src = source_path.as_ref();
    let raw = fs::read_to_string(src)?;
    let lines: Vec<&str> = raw.lines().collect();
    let q_low = heading_query.trim().to_ascii_lowercase();
    if q_low.is_empty() {
        return Err(WikiError::InvalidInput(
            "heading_query cannot be empty".to_string(),
        ));
    }

    let mut in_fence = false;
    let mut start_idx: Option<(usize, u8, String)> = None;
    for (idx, &line) in lines.iter().enumerate() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && let Some((lvl, title)) = parse_atx(t) {
            let tl = title.to_ascii_lowercase();
            if tl == q_low || tl.contains(&q_low) {
                start_idx = Some((idx, lvl, title.to_string()));
                break;
            }
        }
    }

    let Some((start, base_lvl, title)) = start_idx else {
        return Err(WikiError::InvalidInput(format!(
            "section matching '{heading_query}' not found in {}",
            src.display()
        )));
    };

    // Find exclusive end of section (next heading with level <= base_lvl outside code fences).
    let mut end = lines.len();
    let mut fence = false;
    for (idx, &line) in lines.iter().enumerate().skip(start + 1) {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            fence = !fence;
            continue;
        }
        if !fence
            && let Some((lvl, _)) = parse_atx(t)
            && lvl <= base_lvl
        {
            end = idx;
            break;
        }
    }

    let extracted_raw = lines[start..end].join("\n");
    let promote_delta = 1_isize - isize::from(base_lvl);
    let extracted_promoted = adjust_markdown_headings(&extracted_raw, promote_delta);

    let target_abs = src
        .parent()
        .map_or_else(|| PathBuf::from(new_rel_path), |p| p.join(new_rel_path));
    if let Some(parent) = target_abs.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&target_abs, &extracted_promoted)?;

    let link = format!("[{title}]({new_rel_path})");
    let mut updated_lines = Vec::with_capacity(lines.len());
    updated_lines.extend_from_slice(&lines[..start]);
    updated_lines.push(link.as_str());
    if end < lines.len() {
        updated_lines.push("");
        updated_lines.extend_from_slice(&lines[end..]);
    }
    let mut new_src = updated_lines.join("\n");
    new_src.push('\n');
    fs::write(src, new_src)?;

    Ok(ExtractReport {
        source_file: src.to_string_lossy().to_string(),
        extracted_file: target_abs.to_string_lossy().to_string(),
        extracted_title: title,
        lines_extracted: end - start,
        inserted_link: link,
    })
}

/// Result of [`inline_markdown_link`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineReport {
    /// Updated parent Markdown file path.
    pub source_file: String,
    /// Target child Markdown file that was inlined.
    pub inlined_file: String,
    /// Whether the dissolved child file was removed.
    pub child_removed: bool,
    /// Number of lines inlined into `source_file`.
    pub lines_inlined: usize,
}

/// Inlines a referenced Markdown link `[Title](target_rel_path)` inside `source_path`,
/// shifting the child document's headings cleanly underneath the enclosing parent heading level.
pub fn inline_markdown_link(
    source_path: impl AsRef<Path>,
    target_rel_path: &str,
    remove_target: bool,
) -> Result<InlineReport> {
    let src = source_path.as_ref();
    let raw = fs::read_to_string(src)?;
    let target_abs = src.parent().map_or_else(
        || PathBuf::from(target_rel_path),
        |p| p.join(target_rel_path),
    );
    let child_raw = fs::read_to_string(&target_abs)?;

    let needle = format!("({target_rel_path})");
    let mut out_lines: Vec<String> = Vec::new();
    let mut current_heading_lvl: u8 = 1;
    let mut in_fence = false;
    let mut inlined = false;
    let mut lines_inlined = 0_usize;

    for line in raw.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            out_lines.push(line.to_string());
            continue;
        }
        if !in_fence && let Some((lvl, _)) = parse_atx(t) {
            current_heading_lvl = lvl;
        }
        if !in_fence && !inlined && line.contains(&needle) {
            let shifted = adjust_markdown_headings(&child_raw, isize::from(current_heading_lvl));
            let trimmed = shifted.trim_end();
            lines_inlined = trimmed.lines().count();
            out_lines.push(trimmed.to_string());
            inlined = true;
        } else {
            out_lines.push(line.to_string());
        }
    }

    if !inlined {
        return Err(WikiError::InvalidInput(format!(
            "markdown link to '{target_rel_path}' not found in {}",
            src.display()
        )));
    }

    let mut updated = out_lines.join("\n");
    updated.push('\n');
    fs::write(src, updated)?;
    let child_removed = remove_target && fs::remove_file(&target_abs).is_ok();

    Ok(InlineReport {
        source_file: src.to_string_lossy().to_string(),
        inlined_file: target_abs.to_string_lossy().to_string(),
        child_removed,
        lines_inlined,
    })
}

/// Summary of [`normalize_markdown_workspace`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NormalizeReport {
    /// Total `.md` files scanned.
    pub files_scanned: usize,
    /// Number of `.md` files modified on disk.
    pub files_modified: usize,
    /// Number of skipped heading levels normalized (e.g., `H1 -> H4` -> `H1 -> H2`).
    pub headings_normalized: usize,
    /// Number of stale `[Old Title](target.md)` link titles refreshed from live `# H1` headers.
    pub links_refreshed: usize,
}

/// Normalizes a Markdown workspace directory (`iwe normalize`-style): fixes skipped ATX heading
/// depths outside fenced code blocks and refreshes stale relative Markdown link titles.
pub fn normalize_markdown_workspace(dir: impl AsRef<Path>) -> Result<NormalizeReport> {
    let root = dir.as_ref();
    let mut md_files = Vec::new();
    collect_md_files(root, &mut md_files)?;
    md_files.sort();

    // First pass: collect live `# H1` title for every relative Markdown path.
    let mut live_titles: BTreeMap<String, String> = BTreeMap::new();
    for path in &md_files {
        if let Ok(raw) = fs::read_to_string(path)
            && let Some(h1) = extract_first_h1(&raw)
        {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            live_titles.insert(rel.clone(), h1.clone());
            if let Some(fname) = path.file_name().and_then(|f| f.to_str()) {
                live_titles.entry(fname.to_string()).or_insert(h1);
            }
        }
    }

    let mut report = NormalizeReport {
        files_scanned: md_files.len(),
        ..NormalizeReport::default()
    };

    for path in md_files {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let mut out = String::with_capacity(raw.len());
        let mut in_fence = false;
        let mut prev_lvl: u8 = 0;
        let mut changed = false;

        for line in raw.lines() {
            let trimmed_end = line.trim_end();
            let t = trimmed_end.trim_start();
            if t.starts_with("```") || t.starts_with("~~~") {
                in_fence = !in_fence;
                out.push_str(trimmed_end);
                out.push('\n');
                continue;
            }
            if !in_fence && let Some((lvl, title)) = parse_atx(t) {
                let norm_lvl = if prev_lvl > 0 && lvl > prev_lvl + 1 {
                    report.headings_normalized += 1;
                    changed = true;
                    prev_lvl + 1
                } else {
                    lvl
                };
                prev_lvl = norm_lvl;
                let _ = writeln!(out, "{} {title}", "#".repeat(usize::from(norm_lvl)));
                continue;
            }
            if in_fence {
                out.push_str(trimmed_end);
                out.push('\n');
            } else {
                let (refreshed, count) = refresh_markdown_link_titles(trimmed_end, &live_titles);
                if count > 0 {
                    report.links_refreshed += count;
                    changed = true;
                }
                if refreshed != line {
                    changed = true;
                }
                out.push_str(&refreshed);
                out.push('\n');
            }
        }
        if changed && out != raw {
            fs::write(&path, out)?;
            report.files_modified += 1;
        }
    }

    Ok(report)
}

// =============================================================================
// 3. Deterministic Graphviz `DOT` Export (`iwe export dot`)
// =============================================================================

/// Exports up to `max_nodes` active hypergraph nodes & their incident edges as deterministic
/// Graphviz `DOT` (`digraph AgentWiki { ... }`).
#[must_use]
pub fn export_graph_dot(store: &HypergraphStore, max_nodes: usize) -> String {
    let mut out = String::from(
        "digraph AgentWiki {\n  rankdir=LR;\n  node [fontname=\"Inter\", fontsize=10];\n",
    );
    let mut selected = BTreeSet::new();

    for node in store.nodes() {
        if selected.len() >= max_nodes.max(1) {
            break;
        }
        if node.status != NodeStatus::Active || node.kind == NodeKind::Episode {
            continue;
        }
        selected.insert(node.id);
        let (shape, color) = match node.kind {
            NodeKind::Skill | NodeKind::Workflow => ("box", "#2563EB"),
            NodeKind::Entity => ("ellipse", "#059669"),
            NodeKind::WikiPage => ("note", "#7C3AED"),
            NodeKind::Fact => ("diamond", "#D97706"),
            NodeKind::RawSource | NodeKind::Episode => ("plaintext", "#64748B"),
        };
        let label = node
            .title
            .replace('"', "\\\"")
            .chars()
            .take(42)
            .collect::<String>();
        let _ = writeln!(
            out,
            "  {} [label=\"{} ({})\", shape={shape}, color=\"{color}\"];",
            node.id,
            label,
            node.kind.as_str()
        );
    }

    let mut seen_pairs = BTreeSet::new();
    for edge in store.edges() {
        if edge.temporal.valid_to.is_some() || edge.participants.len() < 2 {
            continue;
        }
        let a = edge.participants[0].node;
        for p in edge.participants.iter().skip(1) {
            let b = p.node;
            if a == b || !selected.contains(&a) || !selected.contains(&b) {
                continue;
            }
            if !seen_pairs.insert((a, b, edge.kind)) {
                continue;
            }
            let style = match edge.kind {
                EdgeKind::Contradicts | EdgeKind::SkillFailsUnder => "dashed, color=\"#DC2626\"",
                EdgeKind::Supersedes => "bold, color=\"#D97706\"",
                EdgeKind::BelongsToSet => "dotted, color=\"#7C3AED\"",
                EdgeKind::MemoryExtends => "solid, color=\"#059669\"",
                EdgeKind::Derives => "dashed, color=\"#2563EB\"",
                _ => "solid, color=\"#475569\"",
            };
            let _ = writeln!(
                out,
                "  {a} -> {b} [label=\"{}\", style={style}];",
                edge.kind.as_str()
            );
        }
    }

    out.push_str("}\n");
    out
}

fn parse_atx(trimmed: &str) -> Option<(u8, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = trimmed[hashes..].strip_prefix(' ')?;
    let title = rest.trim().trim_end_matches('#').trim();
    (!title.is_empty()).then_some((hashes as u8, title))
}

fn extract_first_h1(raw: &str) -> Option<String> {
    let mut in_fence = false;
    for line in raw.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && let Some((1, title)) = parse_atx(t) {
            return Some(title.to_string());
        }
    }
    None
}

fn refresh_markdown_link_titles(
    line: &str,
    live_titles: &BTreeMap<String, String>,
) -> (String, usize) {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    let mut refreshed = 0_usize;

    while let Some(lb) = rest.find('[') {
        out.push_str(&rest[..lb]);
        let after_lb = &rest[lb + 1..];
        if let Some(rb) = after_lb.find("](") {
            let link_text = &after_lb[..rb];
            let after_mid = &after_lb[rb + 2..];
            if let Some(rp) = after_mid.find(')') {
                let target = &after_mid[..rp];
                let clean_target = target.trim().trim_start_matches("./");
                if let Some(live) = live_titles.get(clean_target)
                    && live != link_text
                {
                    let _ = write!(out, "[{live}]({target})");
                    refreshed += 1;
                } else {
                    let _ = write!(out, "[{link_text}]({target})");
                }
                rest = &after_mid[rp + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after_lb;
    }
    out.push_str(rest);
    (out, refreshed)
}

fn collect_md_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            collect_md_files(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("md") {
            out.push(p);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeDraft, Opinion, Participant, ParticipantRole, SourceTrust};

    #[test]
    fn iwe_squash_extract_inline_normalize_and_dot_work_end_to_end() {
        let mut store = HypergraphStore::new();
        let now = crate::model::Timestamp(100);
        let root = store.insert_raw_node(NodeDraft::new(
            NodeKind::WikiPage,
            "System Overview",
            "# Intro\nRoot overview.\n```bash\n# shell comment\n```",
            now,
        ));
        let child = store.insert_raw_node(NodeDraft::new(
            NodeKind::WikiPage,
            "WAL Subsystem",
            "# Durability\nUses FNV-1a checksums.",
            now,
        ));
        let _ = store.add_hyperedge(
            EdgeKind::WikiLink,
            "links",
            vec![
                Participant::new(root, ParticipantRole::Subject),
                Participant::new(child, ParticipantRole::Object),
            ],
            1.0,
            Opinion::from_source(SourceTrust::HumanSpec, 0.9),
            BiTemporal::new(now, now),
        );
        // Add a back-edge cycle `child -> root` to verify cycle guard!
        let _ = store.add_hyperedge(
            EdgeKind::WikiLink,
            "backlink",
            vec![
                Participant::new(child, ParticipantRole::Subject),
                Participant::new(root, ParticipantRole::Object),
            ],
            1.0,
            Opinion::from_source(SourceTrust::HumanSpec, 0.9),
            BiTemporal::new(now, now),
        );

        let sq = squash_node_graph(&store, root, &SquashConfig::default()).expect("squash");
        assert_eq!(sq.included_nodes, vec![root, child]);
        assert!(sq.cycles_avoided >= 1);
        assert!(sq.markdown.contains("## WAL Subsystem"));
        assert!(sq.markdown.contains("### Durability"));
        assert!(sq.markdown.contains("# shell comment"));

        let dot = export_graph_dot(&store, 20);
        assert!(dot.starts_with("digraph AgentWiki"));
        assert!(dot.contains("System Overview"));
        assert!(dot.contains("->"));

        // Structural extract -> normalize -> inline roundtrip on temp workspace!
        let tmp = std::env::temp_dir().join(format!("agent_wiki_iwe_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        let main_md = tmp.join("index.md");
        fs::write(
            &main_md,
            "# Architecture\n\n#### Skipped Level\nText.\n\n## Locking\nUses optimistic CAS.\n### Retries\nExponential backoff.\n",
        )
        .expect("w");

        let ex = extract_section_to_file(&main_md, "Locking", "locking.md").expect("extract");
        assert_eq!(ex.extracted_title, "Locking");
        let extracted_body = fs::read_to_string(tmp.join("locking.md")).expect("r lock");
        assert!(extracted_body.starts_with("# Locking"));
        assert!(extracted_body.contains("## Retries"));

        // Rename H1 in `locking.md` then run `normalize_markdown_workspace`!
        fs::write(
            tmp.join("locking.md"),
            extracted_body.replace("# Locking", "# Optimistic Locking"),
        )
        .expect("w2");
        let norm = normalize_markdown_workspace(&tmp).expect("norm");
        assert!(norm.headings_normalized >= 1);
        assert!(norm.links_refreshed >= 1);
        let updated_idx = fs::read_to_string(&main_md).expect("r idx");
        assert!(updated_idx.contains("## Skipped Level"));
        assert!(updated_idx.contains("[Optimistic Locking](locking.md)"));

        // Inline back and remove `locking.md`!
        let inl = inline_markdown_link(&main_md, "locking.md", true).expect("inline");
        assert!(inl.child_removed);
        let final_idx = fs::read_to_string(&main_md).expect("r final");
        assert!(final_idx.contains("Uses optimistic CAS."));

        let _ = fs::remove_dir_all(&tmp);
    }
}
