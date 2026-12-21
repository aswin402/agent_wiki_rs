//! `PageIndex` Vectorless Hierarchical Document Tree Retrieval (`VectifyAI`-inspired,
//! pure `std` Rust, zero external crates).
//!
//! Treats structured Markdown/RFC/specification documents like a human reading a Table of
//! Contents: builds a nested `H1 -> H2 -> H3 -> H4` section tree preserving exact line spans
//! (`Lstart-Lend`), code-block integrity, extractive section summaries, and entity tags, then
//! navigates top-down via beam-pruned scoring to retrieve exact grounded sections without
//! destructive flat chunk-boundary splitting.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::{HypergraphStore, is_node_set_anchor, node_sets_of};
use crate::model::node::estimate_tokens;
use crate::model::{NodeId, NodeKind, NodeStatus};
use crate::retrieval::tokenizer::tokenize;

/// Single hierarchical section node inside a [`PageIndexTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageSectionNode {
    /// Deterministic tree node index (`0` = document root).
    pub id: usize,
    /// Parent node index (`None` for root).
    pub parent: Option<usize>,
    /// Markdown heading level (`0` = root, `1..=6` = `#..######`).
    pub level: u8,
    /// Section heading title.
    pub title: String,
    /// Breadcrumb path (`Doc Title > Architecture > Locking`).
    pub breadcrumb: String,
    /// 1-indexed inclusive start line in the source document.
    pub start_line: usize,
    /// 1-indexed inclusive end line in the source document.
    pub end_line: usize,
    /// Exact verbatim section body (preserving fenced code blocks & tables intact).
    pub body: String,
    /// Concise extractive summary (`<= 240` chars) used for top-down tree navigation.
    pub summary: String,
    /// Estimated token cost of `body`.
    pub tokens: usize,
    /// Tokenized keywords aggregated bottom-up from this section AND all descendants.
    pub subtree_terms: BTreeSet<String>,
    /// Direct child section IDs.
    pub children: Vec<usize>,
}

/// Hierarchical vectorless document index (`PageIndex`).
#[derive(Debug, Clone)]
pub struct PageIndexTree {
    /// Source document title or file path.
    pub doc_title: String,
    /// Arena of section nodes (`nodes[0]` is always the document root).
    pub nodes: Vec<PageSectionNode>,
}

/// Ranked section hit returned by [`PageIndexTree::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct PageIndexHit {
    /// Matched section node ID.
    pub section_id: usize,
    /// Full hierarchical breadcrumb path.
    pub breadcrumb: String,
    /// Exact 1-indexed source line span (`start_line`, `end_line`).
    pub line_span: (usize, usize),
    /// Relevance score combining local match + ancestor breadcrumb coherence.
    pub score: f64,
    /// Estimated token cost of this section.
    pub tokens: usize,
    /// Verbatim section content.
    pub body: String,
}

/// Auditable top-down tree reasoning trace returned by [`PageIndexTree::search`].
#[derive(Debug, Clone)]
pub struct PageIndexSearchResult {
    /// Top grounded sections under the requested budget/top-k.
    pub hits: Vec<PageIndexHit>,
    /// Number of tree nodes inspected during beam-pruned descent.
    pub nodes_visited: usize,
    /// Number of subtrees pruned early (zero token overlap with subtree signature).
    pub subtrees_pruned: usize,
    /// Rendered grounded Markdown excerpt with `breadcrumb [Lstart-Lend]` citations.
    pub rendered: String,
}

impl PageIndexTree {
    /// Builds a hierarchical [`PageIndexTree`] from Markdown text without breaking fenced code blocks.
    #[must_use]
    pub fn from_markdown(doc_title: impl Into<String>, markdown: &str) -> Self {
        let doc_title = doc_title.into();
        let lines: Vec<&str> = markdown.lines().collect();
        let total_lines = lines.len().max(1);

        let mut nodes: Vec<PageSectionNode> = vec![PageSectionNode {
            id: 0,
            parent: None,
            level: 0,
            title: doc_title.clone(),
            breadcrumb: doc_title.clone(),
            start_line: 1,
            end_line: total_lines,
            body: String::new(),
            summary: String::new(),
            tokens: 0,
            subtree_terms: BTreeSet::new(),
            children: Vec::new(),
        }];

        // Stack of `(node_id, level)` representing the active heading ancestry.
        let mut stack: Vec<(usize, u8)> = vec![(0, 0)];
        let mut in_fence = false;

        for (zero_idx, &line) in lines.iter().enumerate() {
            let line_no = zero_idx + 1;
            let trimmed = line.trim_start();
            if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                in_fence = !in_fence;
            }
            if !in_fence && let Some((lvl, heading_title)) = parse_atx_heading(trimmed) {
                // Pop any stack entries at depth >= lvl and close their `end_line`.
                while stack.len() > 1 && stack.last().is_some_and(|&(_, l)| l >= lvl) {
                    if let Some((closed_id, _)) = stack.pop() {
                        nodes[closed_id].end_line =
                            line_no.saturating_sub(1).max(nodes[closed_id].start_line);
                    }
                }
                let parent_id = stack.last().map_or(0, |&(id, _)| id);
                let new_id = nodes.len();
                let breadcrumb = format!("{} > {}", nodes[parent_id].breadcrumb, heading_title);
                nodes.push(PageSectionNode {
                    id: new_id,
                    parent: Some(parent_id),
                    level: lvl,
                    title: heading_title.to_string(),
                    breadcrumb,
                    start_line: line_no,
                    end_line: total_lines,
                    body: String::new(),
                    summary: String::new(),
                    tokens: 0,
                    subtree_terms: BTreeSet::new(),
                    children: Vec::new(),
                });
                nodes[parent_id].children.push(new_id);
                stack.push((new_id, lvl));
                continue;
            }

            let cur_id = stack.last().map_or(0, |&(id, _)| id);
            if !nodes[cur_id].body.is_empty() {
                nodes[cur_id].body.push('\n');
            }
            nodes[cur_id].body.push_str(line);
        }

        // Compute summaries, token counts, and bottom-up `subtree_terms` signatures.
        for node in &mut nodes {
            node.body = node.body.trim().to_string();
            node.tokens = estimate_tokens(&node.body).max(4);
            node.summary = build_section_summary(&node.title, &node.body);
            for tok in tokenize(&node.title)
                .into_iter()
                .chain(tokenize(&node.body))
            {
                node.subtree_terms.insert(tok);
            }
        }
        // Bottom-up propagation (reverse creation order guarantees children before parents).
        for idx in (1..nodes.len()).rev() {
            if let Some(pid) = nodes[idx].parent {
                let child_terms: Vec<String> = nodes[idx].subtree_terms.iter().cloned().collect();
                for t in child_terms {
                    nodes[pid].subtree_terms.insert(t);
                }
            }
        }

        Self { doc_title, nodes }
    }

    /// Renders a compact Table-of-Contents outline of the tree for agent inspection.
    #[must_use]
    pub fn render_toc(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# PageIndex ToC: {} ({} sections)\n",
            self.doc_title,
            self.nodes.len()
        );
        self.render_toc_rec(0, 0, &mut out);
        out
    }

    fn render_toc_rec(&self, id: usize, depth: usize, out: &mut String) {
        let node = &self.nodes[id];
        let indent = "  ".repeat(depth);
        let _ = writeln!(
            out,
            "{}- [s{}] {} (L{}-L{}, ~{}t): {}",
            indent, node.id, node.title, node.start_line, node.end_line, node.tokens, node.summary
        );
        for &ch in &node.children {
            self.render_toc_rec(ch, depth + 1, out);
        }
    }

    /// Top-down beam-pruned tree reasoning search returning exact grounded sections under `token_budget`.
    #[must_use]
    pub fn search(&self, query: &str, top_k: usize, token_budget: usize) -> PageIndexSearchResult {
        let q_toks: BTreeSet<String> = tokenize(query).into_iter().collect();
        if q_toks.is_empty() || self.nodes.is_empty() {
            return PageIndexSearchResult {
                hits: Vec::new(),
                nodes_visited: 0,
                subtrees_pruned: 0,
                rendered: String::new(),
            };
        }

        let mut nodes_visited = 0_usize;
        let mut subtrees_pruned = 0_usize;
        let mut scored: Vec<(usize, f64)> = Vec::new();
        let mut frontier: Vec<usize> = vec![0];
        let beam_width = top_k.max(4) * 2;

        while !frontier.is_empty() {
            let mut next_candidates: Vec<(usize, f64)> = Vec::new();
            for &nid in &frontier {
                nodes_visited += 1;
                let node = &self.nodes[nid];
                let local_score = score_section_local(node, &q_toks);
                if local_score > 0.05 && (!node.body.is_empty() || node.children.is_empty()) {
                    scored.push((nid, local_score));
                }

                for &ch_id in &node.children {
                    let ch = &self.nodes[ch_id];
                    let overlap = q_toks
                        .iter()
                        .filter(|t| ch.subtree_terms.contains(*t))
                        .count();
                    if overlap == 0 {
                        subtrees_pruned += 1;
                        continue;
                    }
                    let subtree_score = overlap as f64 / q_toks.len() as f64;
                    let title_overlap = tokenize(&ch.title)
                        .iter()
                        .filter(|t| q_toks.contains(*t))
                        .count() as f64
                        / q_toks.len() as f64;
                    next_candidates.push((ch_id, 0.65 * subtree_score + 0.35 * title_overlap));
                }
            }
            next_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if next_candidates.len() > beam_width {
                subtrees_pruned += next_candidates.len() - beam_width;
                next_candidates.truncate(beam_width);
            }
            frontier = next_candidates.into_iter().map(|(id, _)| id).collect();
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut hits = Vec::new();
        let mut used_tokens = 0_usize;
        for (nid, score) in scored {
            if hits.len() >= top_k.max(1) {
                break;
            }
            let node = &self.nodes[nid];
            if token_budget > 0 && !hits.is_empty() && used_tokens + node.tokens > token_budget {
                continue;
            }
            used_tokens += node.tokens;
            hits.push(PageIndexHit {
                section_id: nid,
                breadcrumb: node.breadcrumb.clone(),
                line_span: (node.start_line, node.end_line),
                score,
                tokens: node.tokens,
                body: node.body.clone(),
            });
        }

        let mut rendered = String::new();
        let _ = writeln!(
            rendered,
            "# PageIndex Retrieval: {} (visited={}, pruned={}, hits={})\n",
            self.doc_title,
            nodes_visited,
            subtrees_pruned,
            hits.len()
        );
        for h in &hits {
            let _ = writeln!(
                rendered,
                "## {} [L{}-L{}, score={:.3}, ~{}t]\n{}\n",
                h.breadcrumb, h.line_span.0, h.line_span.1, h.score, h.tokens, h.body
            );
        }

        PageIndexSearchResult {
            hits,
            nodes_visited,
            subtrees_pruned,
            rendered,
        }
    }
}

/// Single indexed document inside a corpus-wide [`PageIndexForest`].
#[derive(Debug, Clone)]
pub struct ForestDocumentEntry {
    /// Optional backing hypergraph [`NodeId`].
    pub node_id: Option<NodeId>,
    /// Stable document identifier (e.g., node ID or file path).
    pub doc_id: String,
    /// Built hierarchical [`PageIndexTree`] for this document.
    pub tree: PageIndexTree,
}

/// Ranked cross-document hierarchical section hit returned by [`PageIndexForest::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct ForestHit {
    /// Optional backing hypergraph [`NodeId`].
    pub node_id: Option<NodeId>,
    /// Stable document identifier.
    pub doc_id: String,
    /// Source document title.
    pub doc_title: String,
    /// Matched section node ID within the document's tree.
    pub section_id: usize,
    /// Full hierarchical breadcrumb path (`Doc Title > Section > Subsection`).
    pub breadcrumb: String,
    /// Exact 1-indexed line span `(start_line, end_line)`.
    pub line_span: (usize, usize),
    /// Stage-1 corpus document relevance score.
    pub doc_score: f64,
    /// Stage-2 intra-document section score.
    pub section_score: f64,
    /// Combined Stage-1 + Stage-2 ranking score.
    pub combined_score: f64,
    /// Estimated token cost of this section.
    pub tokens: usize,
    /// Verbatim section content.
    pub body: String,
}

/// Auditable two-stage multi-document tree search report returned by [`PageIndexForest::search`].
#[derive(Debug, Clone)]
pub struct ForestSearchResult {
    /// Globally ranked cross-document section hits packed within `token_budget`.
    pub hits: Vec<ForestHit>,
    /// Total documents indexed in the forest.
    pub docs_total: usize,
    /// Documents selected by Stage-1 beam routing for tree descent.
    pub docs_selected: usize,
    /// Documents pruned at Stage 1 without descending their section trees.
    pub docs_pruned: usize,
    /// Total tree nodes inspected across all Stage-2 descents.
    pub total_nodes_visited: usize,
    /// Total intra-document subtrees pruned across all Stage-2 descents.
    pub total_subtrees_pruned: usize,
    /// Grounded Markdown synthesis with verifiable `[doc > breadcrumb Lstart-Lend]` citations.
    pub rendered: String,
}

/// Corpus-wide multi-document vectorless hierarchical index (`VectifyAI/OpenKB`-inspired).
///
/// Extends single-document [`PageIndexTree`] into a two-stage beam-pruned forest:
/// 1. **Stage 1 (Document Beam Routing):** IDF-weighted root-term & title overlap prunes
///    irrelevant documents in $O(|D| \cdot |Q|)$ without touching their internal section trees.
/// 2. **Stage 2 (Intra-Document Tree Descent):** Beam-pruned top-down navigation inside the
///    surviving top-`top_docs` trees packs exact line-cited sections under a strict token budget.
#[derive(Debug, Clone, Default)]
pub struct PageIndexForest {
    /// Indexed documents in deterministic insertion order.
    pub documents: Vec<ForestDocumentEntry>,
}

impl PageIndexForest {
    /// Creates an empty [`PageIndexForest`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of indexed documents.
    #[must_use]
    pub fn len(&self) -> usize {
        self.documents.len()
    }

    /// Returns `true` when the forest contains no documents.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// Parses `markdown` into a [`PageIndexTree`] and registers it in the forest.
    pub fn add_document(
        &mut self,
        doc_id: impl Into<String>,
        node_id: Option<NodeId>,
        doc_title: impl Into<String>,
        markdown: &str,
    ) {
        let tree = PageIndexTree::from_markdown(doc_title, markdown);
        self.documents.push(ForestDocumentEntry {
            node_id,
            doc_id: doc_id.into(),
            tree,
        });
    }

    /// Builds a [`PageIndexForest`] directly from all active structured documents in `store`,
    /// optionally scoped to `project_scope` and/or a `NodeSet`.
    #[must_use]
    pub fn from_store(
        store: &HypergraphStore,
        project_scope: Option<&str>,
        node_set: Option<&str>,
    ) -> Self {
        let mut forest = Self::new();
        let norm_proj = project_scope
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty());
        let norm_set = node_set
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        for node in store.nodes() {
            if node.status != NodeStatus::Active || is_node_set_anchor(node) {
                continue;
            }
            if !matches!(
                node.kind,
                NodeKind::WikiPage
                    | NodeKind::RawSource
                    | NodeKind::Skill
                    | NodeKind::Workflow
                    | NodeKind::Fact
            ) {
                continue;
            }
            if let Some(ref p) = norm_proj
                && node
                    .project_scope
                    .as_deref()
                    .is_some_and(|np| np.to_ascii_lowercase() != *p)
            {
                continue;
            }
            if let Some(ref ns) = norm_set {
                let sets = node_sets_of(store, node.id);
                if !sets.iter().any(|s| s.eq_ignore_ascii_case(ns)) {
                    continue;
                }
            }
            if node.content.full.trim().is_empty() {
                continue;
            }
            let doc_id = node
                .source_loc
                .clone()
                .unwrap_or_else(|| format!("{}", node.id));
            forest.add_document(doc_id, Some(node.id), &node.title, &node.content.full);
        }
        forest
    }

    /// Runs two-stage beam-pruned vectorless tree search across the entire document forest.
    #[must_use]
    pub fn search(
        &self,
        query: &str,
        top_docs: usize,
        top_k: usize,
        token_budget: usize,
    ) -> ForestSearchResult {
        let q_toks: BTreeSet<String> = tokenize(query).into_iter().collect();
        let docs_total = self.documents.len();
        if q_toks.is_empty() || docs_total == 0 {
            return ForestSearchResult {
                hits: Vec::new(),
                docs_total,
                docs_selected: 0,
                docs_pruned: docs_total,
                total_nodes_visited: 0,
                total_subtrees_pruned: 0,
                rendered: String::new(),
            };
        }

        // Compute forest-wide IDF weights for query tokens so specific terms outrank boilerplate.
        let mut df: BTreeMap<&str, usize> = BTreeMap::new();
        for tok in &q_toks {
            let count = self
                .documents
                .iter()
                .filter(|d| {
                    d.tree
                        .nodes
                        .first()
                        .is_some_and(|root| root.subtree_terms.contains(tok))
                })
                .count();
            df.insert(tok.as_str(), count);
        }
        let n_docs = docs_total as f64;
        let idf_total: f64 = q_toks
            .iter()
            .map(|t| {
                let d = df.get(t.as_str()).copied().unwrap_or(0) as f64;
                ((n_docs + 1.0) / (d + 1.0)).ln() + 1.0
            })
            .sum::<f64>()
            .max(1e-9);

        // Stage 1: Score document roots via IDF-weighted subtree_terms + title overlap.
        let mut ranked_docs: Vec<(usize, f64)> = Vec::new();
        for (idx, doc) in self.documents.iter().enumerate() {
            let Some(root) = doc.tree.nodes.first() else {
                continue;
            };
            let title_toks: BTreeSet<String> = tokenize(&doc.tree.doc_title).into_iter().collect();
            let mut matched_idf = 0.0;
            let mut title_idf = 0.0;
            for tok in &q_toks {
                let d = df.get(tok.as_str()).copied().unwrap_or(0) as f64;
                let w = ((n_docs + 1.0) / (d + 1.0)).ln() + 1.0;
                if root.subtree_terms.contains(tok) {
                    matched_idf += w;
                }
                if title_toks.contains(tok) {
                    title_idf += w;
                }
            }
            if matched_idf <= 0.0 && title_idf <= 0.0 {
                continue;
            }
            let doc_score =
                (0.72 * (matched_idf / idf_total) + 0.28 * (title_idf / idf_total)).clamp(0.0, 1.0);
            ranked_docs.push((idx, doc_score));
        }

        ranked_docs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let beam = top_docs.max(1).min(ranked_docs.len());
        ranked_docs.truncate(beam);

        let docs_selected = ranked_docs.len();
        let docs_pruned = docs_total.saturating_sub(docs_selected);

        // Stage 2: Descend surviving document trees and merge globally.
        let mut total_nodes_visited = 0_usize;
        let mut total_subtrees_pruned = 0_usize;
        let mut candidates: Vec<ForestHit> = Vec::new();
        let per_doc_k = top_k.max(2);

        for (doc_idx, doc_score) in ranked_docs {
            let entry = &self.documents[doc_idx];
            let res = entry.tree.search(query, per_doc_k, 0);
            total_nodes_visited += res.nodes_visited;
            total_subtrees_pruned += res.subtrees_pruned;
            for hit in res.hits {
                let combined_score = (0.35 * doc_score + 0.65 * hit.score).clamp(0.0, 1.0);
                candidates.push(ForestHit {
                    node_id: entry.node_id,
                    doc_id: entry.doc_id.clone(),
                    doc_title: entry.tree.doc_title.clone(),
                    section_id: hit.section_id,
                    breadcrumb: hit.breadcrumb,
                    line_span: hit.line_span,
                    doc_score,
                    section_score: hit.score,
                    combined_score,
                    tokens: hit.tokens,
                    body: hit.body,
                });
            }
        }

        candidates.sort_by(|a, b| {
            b.combined_score
                .total_cmp(&a.combined_score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
                .then_with(|| a.section_id.cmp(&b.section_id))
        });

        let mut hits = Vec::new();
        let mut used_tokens = 0_usize;
        for cand in candidates {
            if hits.len() >= top_k.max(1) {
                break;
            }
            if token_budget > 0 && !hits.is_empty() && used_tokens + cand.tokens > token_budget {
                continue;
            }
            used_tokens += cand.tokens;
            hits.push(cand);
        }

        let mut rendered = String::new();
        let _ = writeln!(
            rendered,
            "# PageIndexForest Retrieval (docs={docs_selected}/{docs_total}, pruned_docs={docs_pruned}, visited={total_nodes_visited}, hits={})\n",
            hits.len()
        );
        for h in &hits {
            let _ = writeln!(
                rendered,
                "## [{} | L{}-L{}, score={:.3}, ~{}t]\n{}\n",
                h.breadcrumb, h.line_span.0, h.line_span.1, h.combined_score, h.tokens, h.body
            );
        }

        ForestSearchResult {
            hits,
            docs_total,
            docs_selected,
            docs_pruned,
            total_nodes_visited,
            total_subtrees_pruned,
            rendered,
        }
    }
}

fn score_section_local(node: &PageSectionNode, q_toks: &BTreeSet<String>) -> f64 {
    let title_toks: BTreeSet<String> = tokenize(&node.title).into_iter().collect();
    let crumb_toks: BTreeSet<String> = tokenize(&node.breadcrumb).into_iter().collect();
    let body_toks: BTreeSet<String> = tokenize(&node.body).into_iter().collect();

    let denom = q_toks.len().max(1) as f64;
    let t_hit = q_toks.iter().filter(|t| title_toks.contains(*t)).count() as f64 / denom;
    let c_hit = q_toks.iter().filter(|t| crumb_toks.contains(*t)).count() as f64 / denom;
    let b_hit = q_toks.iter().filter(|t| body_toks.contains(*t)).count() as f64 / denom;
    let leaf_bonus = if node.children.is_empty() { 1.08 } else { 1.0 };
    ((0.40 * t_hit + 0.20 * c_hit + 0.40 * b_hit) * leaf_bonus).clamp(0.0, 1.0)
}

fn parse_atx_heading(trimmed: &str) -> Option<(u8, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = trimmed[hashes..].strip_prefix(' ')?;
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        None
    } else {
        Some((hashes as u8, title))
    }
}

fn build_section_summary(title: &str, body: &str) -> String {
    let first_prose = body
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("```") && !l.starts_with("---"))
        .unwrap_or(title);
    if first_prose.chars().count() <= 140 {
        first_prose.to_string()
    } else {
        let mut s: String = first_prose.chars().take(137).collect();
        s.push_str("...");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pageindex_navigates_hierarchy_prunes_irrelevant_branches_and_preserves_code_fences() {
        let doc = "\
# Storage Engine Spec
Overview of durable storage components.

## Networking
TCP keepalive and TLS cipher suites.

### gRPC Multiplexing
HTTP/2 stream multiplexing settings.

## Crash Recovery
Atomic durability guarantees.

### Write-Ahead Log Checksums
Each WAL frame uses FNV-1a 64-bit checksums to detect torn writes:
```rust
# not a heading inside code fence
const FNV_PRIME: u64 = 0x0100_0000_01b3;
```
Corrupted tail records are skipped safely on startup.
";
        let tree = PageIndexTree::from_markdown("storage_spec.md", doc);
        let res = tree.search("WAL frame FNV checksum torn writes", 3, 500);
        let top = res.hits.first().expect("expected top PageIndex hit");
        assert!(
            top.breadcrumb.contains("Write-Ahead Log Checksums"),
            "unexpected top hit: {top:?}"
        );
        assert!(top.body.contains("FNV_PRIME"));
        assert!(
            res.subtrees_pruned >= 1,
            "should prune irrelevant Networking subtree"
        );
    }

    #[test]
    fn pageindex_forest_routes_across_documents_and_prunes_unrelated_docs() {
        let mut forest = PageIndexForest::new();
        forest.add_document(
            "docs/billing.md",
            None,
            "Billing Guide",
            "# Billing\n## Invoices\nMonthly Stripe invoice settlement cadence.\n",
        );
        forest.add_document(
            "docs/storage.md",
            None,
            "Storage Architecture",
            "# Storage\n## WAL Durability\n### Group Commit\nFsync batches WAL frames every 5ms using CRC64 checksums.\n",
        );
        forest.add_document(
            "docs/frontend.md",
            None,
            "UI Theme Guide",
            "# UI\n## Colors\nTailwind slate palette and spacing tokens.\n",
        );

        let res = forest.search("fsync WAL frames CRC64 group commit", 2, 3, 600);
        assert_eq!(res.docs_total, 3);
        assert!(
            res.docs_pruned >= 2,
            "expected billing & frontend docs pruned"
        );
        let top = res.hits.first().expect("expected forest top hit");
        assert_eq!(top.doc_id, "docs/storage.md");
        assert!(top.breadcrumb.contains("Group Commit"));
        assert!(top.body.contains("CRC64"));
    }
}
