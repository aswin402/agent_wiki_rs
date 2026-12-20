//! `PageIndex` Vectorless Hierarchical Document Tree Retrieval (`VectifyAI`-inspired,
//! pure `std` Rust, zero external crates).
//!
//! Treats structured Markdown/RFC/specification documents like a human reading a Table of
//! Contents: builds a nested `H1 -> H2 -> H3 -> H4` section tree preserving exact line spans
//! (`Lstart-Lend`), code-block integrity, extractive section summaries, and entity tags, then
//! navigates top-down via beam-pruned scoring to retrieve exact grounded sections without
//! destructive flat chunk-boundary splitting.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::model::node::estimate_tokens;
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
}
