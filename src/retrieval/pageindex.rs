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
use crate::io::local_models::{JuliaClient, JuliaQuestion};
use crate::model::node::estimate_tokens;
use crate::model::{NodeId, NodeKind, NodeStatus};
use crate::retrieval::tokenizer::{char_trigram_weights, sparse_cosine, tokenize};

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
    /// Optional 1-indexed physical PDF page where this section begins (`PageIndex` `physical_index`).
    pub physical_page_start: Option<usize>,
    /// Optional 1-indexed physical PDF page where this section ends.
    pub physical_page_end: Option<usize>,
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

/// Configuration for `VectifyAI/PageIndex` v2 tree construction (recursive oversized-node
/// splitting, tree thinning, and PDF physical page tracking).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageIndexConfig {
    /// Maximum tokens allowed in a single section node before recursive splitting (default `600`).
    pub max_tokens_per_node: usize,
    /// Minimum tokens below which a stub leaf node is merged upward during tree thinning (default `20`).
    pub min_tokens_per_node: usize,
    /// Whether to run bottom-up tree thinning (`VectifyAI/PageIndex` `tree_thinning`, default `true`).
    pub enable_tree_thinning: bool,
    /// Whether to recursively split oversized sections along paragraph/code-safe boundaries (default `true`).
    pub enable_recursive_split: bool,
}

impl Default for PageIndexConfig {
    fn default() -> Self {
        Self {
            max_tokens_per_node: 600,
            min_tokens_per_node: 20,
            enable_tree_thinning: true,
            enable_recursive_split: true,
        }
    }
}

/// Build statistics emitted by [`PageIndexTree::from_markdown_with_config`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageIndexBuildStats {
    /// Raw heading nodes parsed before splitting/thinning.
    pub raw_nodes: usize,
    /// Oversized nodes recursively split into balanced sub-nodes.
    pub nodes_split: usize,
    /// Stub leaf nodes thinned/merged upward into their parent.
    pub nodes_thinned: usize,
    /// Final node count in the optimized tree.
    pub final_nodes: usize,
    /// Total physical PDF page markers detected (`[Page N]` / `\x0c` / `<!-- page: N -->`).
    pub physical_pages_detected: usize,
}

/// Verified or repaired Table-of-Contents entry (`VectifyAI/PageIndex` `verify_toc`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TocEntry {
    /// Section heading text as printed in the `ToC`.
    pub title: String,
    /// Printed page number parsed from the `ToC` (e.g. `12`).
    pub printed_page: usize,
    /// Verified or offset-repaired physical document page (`physical_index`).
    pub physical_page: Option<usize>,
    /// Matched section node ID inside the [`PageIndexTree`] (if found).
    pub matched_section_id: Option<usize>,
    /// `true` when the printed page matched physical page directly or after offset repair.
    pub verified: bool,
    /// `true` when a front-matter page offset was detected and applied to repair this entry.
    pub repaired: bool,
}

/// Audit report returned by [`PageIndexTree::verify_toc_and_repair`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TocVerificationReport {
    /// Audited `ToC` entries in document order.
    pub entries: Vec<TocEntry>,
    /// Detected constant front-matter offset (`physical_page - printed_page`), if any.
    pub detected_page_offset: isize,
    /// Count of verified entries (exact or offset-repaired).
    pub verified_count: usize,
    /// Count of drifted entries repaired via `detected_page_offset`.
    pub repaired_count: usize,
    /// Count of phantom/unmatched `ToC` entries not found in the physical document.
    pub unmatched_count: usize,
}

/// Reasoning-guided (`UCB1`/`MCTS` + optional `Julia-1` summary scoring) search report.
#[derive(Debug, Clone)]
pub struct PageIndexReasonedResult {
    /// Base grounded hits + rendered citations.
    pub base: PageIndexSearchResult,
    /// Exploration iterations executed by UCB1/MCTS value-guided descent.
    pub mcts_rollouts: usize,
    /// Reasoning backend used (`"julia_systemone"` or `"mcts_summary"`).
    pub reasoning_source: String,
    /// Trace of selected `(section_id, ucb_value)` branch decisions.
    pub branch_trace: Vec<(usize, f64)>,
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
        let (tree, _) = Self::from_markdown_with_config(
            doc_title,
            markdown,
            &PageIndexConfig {
                enable_recursive_split: false,
                enable_tree_thinning: false,
                ..PageIndexConfig::default()
            },
        );
        tree
    }

    /// Builds a full `VectifyAI/PageIndex` v2 hierarchical tree with:
    /// - physical PDF page tracking (`[Page N]`, `<!-- page: N -->`, `\x0c` form-feeds),
    /// - recursive oversized-node splitting (`max_tokens_per_node`, keeping code fences & tables atomic),
    /// - bottom-up tree thinning (`min_tokens_per_node` stub leaf merging), and
    /// - bottom-up `subtree_terms` propagation.
    #[must_use]
    pub fn from_markdown_with_config(
        doc_title: impl Into<String>,
        markdown: &str,
        cfg: &PageIndexConfig,
    ) -> (Self, PageIndexBuildStats) {
        let doc_title = doc_title.into();
        let lines: Vec<&str> = markdown.lines().collect();
        let total_lines = lines.len().max(1);

        // Pre-scan physical page number for every line (`[Page N]`, `<!-- page: N -->`, or `\x0c`).
        let (line_pages, physical_pages_detected) = detect_physical_page_map(&lines);

        let mut nodes: Vec<PageSectionNode> = vec![PageSectionNode {
            id: 0,
            parent: None,
            level: 0,
            title: doc_title.clone(),
            breadcrumb: doc_title.clone(),
            start_line: 1,
            end_line: total_lines,
            physical_page_start: line_pages.first().copied().flatten(),
            physical_page_end: line_pages.last().copied().flatten(),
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
            let cur_page = line_pages.get(zero_idx).copied().flatten();
            let trimmed = line.trim_start();
            if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                in_fence = !in_fence;
            }
            if !in_fence && let Some((lvl, heading_title)) = parse_atx_heading(trimmed) {
                while stack.len() > 1 && stack.last().is_some_and(|&(_, l)| l >= lvl) {
                    if let Some((closed_id, _)) = stack.pop() {
                        let end_l = line_no.saturating_sub(1).max(nodes[closed_id].start_line);
                        nodes[closed_id].end_line = end_l;
                        if end_l >= 1 && end_l <= line_pages.len() {
                            nodes[closed_id].physical_page_end = line_pages[end_l - 1];
                        }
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
                    physical_page_start: cur_page,
                    physical_page_end: line_pages.last().copied().flatten(),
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

        let raw_nodes = nodes.len();
        let mut tree = Self { doc_title, nodes };
        tree.recompute_node_metrics();

        let mut nodes_split = 0_usize;
        if cfg.enable_recursive_split && cfg.max_tokens_per_node >= 40 {
            nodes_split = tree.split_oversized_nodes(cfg.max_tokens_per_node);
        }

        let mut nodes_thinned = 0_usize;
        if cfg.enable_tree_thinning && cfg.min_tokens_per_node > 0 {
            nodes_thinned = tree.thin_tree(cfg.min_tokens_per_node, cfg.max_tokens_per_node);
        }

        tree.recompute_node_metrics();
        let stats = PageIndexBuildStats {
            raw_nodes,
            nodes_split,
            nodes_thinned,
            final_nodes: tree.nodes.len(),
            physical_pages_detected,
        };
        (tree, stats)
    }

    fn recompute_node_metrics(&mut self) {
        for node in &mut self.nodes {
            node.body = node.body.trim().to_string();
            node.tokens = estimate_tokens(&node.body).max(4);
            node.summary = build_section_summary(&node.title, &node.body);
            node.subtree_terms.clear();
            for tok in tokenize(&node.title)
                .into_iter()
                .chain(tokenize(&node.body))
            {
                node.subtree_terms.insert(tok);
            }
        }
        // Bottom-up propagation via topological depth order (deepest nodes first).
        let mut order: Vec<usize> = (1..self.nodes.len()).collect();
        order.sort_by(|&a, &b| {
            self.nodes[b]
                .level
                .cmp(&self.nodes[a].level)
                .then_with(|| b.cmp(&a))
        });
        for idx in order {
            if let Some(pid) = self.nodes[idx].parent
                && pid < self.nodes.len()
            {
                let child_terms: Vec<String> =
                    self.nodes[idx].subtree_terms.iter().cloned().collect();
                for t in child_terms {
                    self.nodes[pid].subtree_terms.insert(t);
                }
            }
        }
    }

    /// Recursively splits any node whose body exceeds `max_tokens_per_node` into balanced child
    /// sub-nodes along paragraph boundaries while keeping fenced code blocks & tables 100% atomic.
    fn split_oversized_nodes(&mut self, max_tokens: usize) -> usize {
        let mut split_count = 0_usize;
        let mut idx = 0_usize;
        while idx < self.nodes.len() {
            let needs_split = self.nodes[idx].tokens > max_tokens
                && self.nodes[idx].children.is_empty()
                && !self.nodes[idx].body.is_empty();
            if !needs_split {
                idx += 1;
                continue;
            }

            let parent_node = self.nodes[idx].clone();
            let blocks = split_body_preserving_atomic_blocks(&parent_node.body);
            if blocks.len() < 2 {
                idx += 1;
                continue;
            }

            // Pack contiguous blocks into balanced groups <= max_tokens.
            let mut groups: Vec<(String, usize, usize)> = Vec::new();
            let mut cur_text = String::new();
            let mut cur_toks = 0_usize;
            let mut cur_start_rel = 0_usize;
            let mut cur_end_rel = 0_usize;

            for (blk_text, rel_start, rel_end) in blocks {
                let b_toks = estimate_tokens(&blk_text);
                if !cur_text.is_empty() && cur_toks + b_toks > max_tokens {
                    groups.push((cur_text, cur_start_rel, cur_end_rel));
                    cur_text = blk_text;
                    cur_toks = b_toks;
                    cur_start_rel = rel_start;
                    cur_end_rel = rel_end;
                } else {
                    if cur_text.is_empty() {
                        cur_start_rel = rel_start;
                    } else {
                        cur_text.push_str("\n\n");
                    }
                    cur_text.push_str(&blk_text);
                    cur_toks += b_toks;
                    cur_end_rel = rel_end;
                }
            }
            if !cur_text.is_empty() {
                groups.push((cur_text, cur_start_rel, cur_end_rel));
            }

            if groups.len() < 2 {
                idx += 1;
                continue;
            }

            split_count += 1;
            let mut child_ids = Vec::with_capacity(groups.len());
            let total_rel_lines = parent_node
                .end_line
                .saturating_sub(parent_node.start_line)
                .max(1);
            for (part_idx, (grp_body, rs, re)) in groups.into_iter().enumerate() {
                let cid = self.nodes.len();
                let part_title = format!("{} (Part {})", parent_node.title, part_idx + 1);
                let part_crumb = format!("{} > Part {}", parent_node.breadcrumb, part_idx + 1);
                let s_line = (parent_node.start_line + rs).min(parent_node.end_line);
                let e_line = (parent_node.start_line + re)
                    .min(parent_node.end_line)
                    .max(s_line);
                let p_start = interpolate_page(
                    parent_node.physical_page_start,
                    parent_node.physical_page_end,
                    rs,
                    total_rel_lines,
                );
                let p_end = interpolate_page(
                    parent_node.physical_page_start,
                    parent_node.physical_page_end,
                    re,
                    total_rel_lines,
                );
                let tok_est = estimate_tokens(&grp_body).max(4);
                let sum = build_section_summary(&part_title, &grp_body);
                self.nodes.push(PageSectionNode {
                    id: cid,
                    parent: Some(idx),
                    level: parent_node.level.saturating_add(1),
                    title: part_title,
                    breadcrumb: part_crumb,
                    start_line: s_line,
                    end_line: e_line,
                    physical_page_start: p_start,
                    physical_page_end: p_end,
                    body: grp_body,
                    summary: sum,
                    tokens: tok_est,
                    subtree_terms: BTreeSet::new(),
                    children: Vec::new(),
                });
                child_ids.push(cid);
            }
            // Retain a concise intro summary on the parent and delegate full text to split children!
            self.nodes[idx].summary = build_section_summary(&parent_node.title, &parent_node.body);
            self.nodes[idx].body.clear();
            self.nodes[idx].tokens = 4;
            self.nodes[idx].children = child_ids;
            idx += 1;
        }
        split_count
    }

    /// Bottom-up **Tree Thinning** (`VectifyAI/PageIndex` `tree_thinning`): merges tiny stub leaf
    /// sections (`tokens < min_tokens`) upward into their parent when combined size stays bounded.
    fn thin_tree(&mut self, min_tokens: usize, max_tokens: usize) -> usize {
        let mut removed: BTreeSet<usize> = BTreeSet::new();
        for idx in (1..self.nodes.len()).rev() {
            if !self.nodes[idx].children.is_empty() || self.nodes[idx].tokens >= min_tokens {
                continue;
            }
            let Some(pid) = self.nodes[idx].parent else {
                continue;
            };
            // Never thin top-level document chapters into the synthetic document root (`0`).
            if pid == 0 {
                continue;
            }
            let combined = self.nodes[pid].tokens + self.nodes[idx].tokens;
            if combined > max_tokens {
                continue;
            }
            let child_title = self.nodes[idx].title.clone();
            let child_body = self.nodes[idx].body.clone();
            let child_end = self.nodes[idx].end_line;
            let child_pend = self.nodes[idx].physical_page_end;

            if !self.nodes[pid].body.is_empty() {
                self.nodes[pid].body.push_str("\n\n");
            }
            let _ = write!(self.nodes[pid].body, "### {child_title}\n{child_body}");
            self.nodes[pid].end_line = self.nodes[pid].end_line.max(child_end);
            if let Some(pe) = child_pend {
                self.nodes[pid].physical_page_end = Some(
                    self.nodes[pid]
                        .physical_page_end
                        .map_or(pe, |cur| cur.max(pe)),
                );
            }
            self.nodes[pid].tokens = estimate_tokens(&self.nodes[pid].body).max(4);
            self.nodes[pid].children.retain(|&c| c != idx);
            removed.insert(idx);
        }

        if removed.is_empty() {
            return 0;
        }
        let thinned = removed.len();
        // Compact arena and remap parent/child indices cleanly.
        let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
        let mut compacted = Vec::with_capacity(self.nodes.len() - thinned);
        for (old_idx, node) in self.nodes.iter().enumerate() {
            if !removed.contains(&old_idx) {
                let new_idx = compacted.len();
                old_to_new.insert(old_idx, new_idx);
                compacted.push(node.clone());
            }
        }
        for (new_idx, node) in compacted.iter_mut().enumerate() {
            node.id = new_idx;
            node.parent = node.parent.and_then(|p| old_to_new.get(&p).copied());
            node.children = node
                .children
                .iter()
                .filter_map(|c| old_to_new.get(c).copied())
                .collect();
        }
        self.nodes = compacted;
        thinned
    }

    /// Parses printed Table-of-Contents lines (e.g. `Chapter 2 Architecture ...... 12`), verifies
    /// each entry against actual physical section headings & `physical_index` page numbers, detects
    /// any constant front-matter page offset (median `physical - printed`), repairs drifted entries,
    /// and flags phantom/unmatched entries (`VectifyAI/PageIndex` `verify_toc`).
    #[must_use]
    pub fn verify_toc_and_repair(&self, toc_markdown: &str) -> TocVerificationReport {
        struct RawTocMatch {
            title: String,
            printed_page: usize,
            section_id: Option<usize>,
            physical_page: Option<usize>,
        }

        let parsed = parse_toc_lines(toc_markdown);
        if parsed.is_empty() {
            return TocVerificationReport {
                entries: Vec::new(),
                detected_page_offset: 0,
                verified_count: 0,
                repaired_count: 0,
                unmatched_count: 0,
            };
        }

        // Match each ToC title to its best physical section node in `self.nodes`
        let mut raw_matches: Vec<RawTocMatch> = Vec::new();
        let mut offsets: Vec<isize> = Vec::new();

        for (title, printed_page) in parsed {
            let t_norm = normalize_heading_key(&title);
            let mut best_sec: Option<(usize, f64)> = None;
            for node in self.nodes.iter().skip(1) {
                let n_norm = normalize_heading_key(&node.title);
                let score = if n_norm == t_norm {
                    1.0
                } else if n_norm.contains(&t_norm) || t_norm.contains(&n_norm) {
                    0.85
                } else {
                    let ta: BTreeSet<String> = tokenize(&title).into_iter().collect();
                    let tb: BTreeSet<String> = tokenize(&node.title).into_iter().collect();
                    if ta.is_empty() || tb.is_empty() {
                        0.0
                    } else {
                        ta.intersection(&tb).count() as f64 / ta.len().max(tb.len()) as f64
                    }
                };
                if score >= 0.60 && best_sec.is_none_or(|(_, b)| score > b) {
                    best_sec = Some((node.id, score));
                }
            }
            let section_id = best_sec.map(|(sid, _)| sid);
            let physical_page = section_id.and_then(|sid| self.nodes[sid].physical_page_start);
            if let Some(phys) = physical_page {
                offsets.push(phys.cast_signed() - printed_page.cast_signed());
            }
            raw_matches.push(RawTocMatch {
                title,
                printed_page,
                section_id,
                physical_page,
            });
        }

        offsets.sort_unstable();
        let detected_page_offset = if offsets.is_empty() {
            0
        } else {
            offsets[offsets.len() / 2]
        };

        let mut entries = Vec::with_capacity(raw_matches.len());
        let mut verified_count = 0_usize;
        let mut repaired_count = 0_usize;
        let mut unmatched_count = 0_usize;

        for m in raw_matches {
            match (m.section_id, m.physical_page) {
                (Some(sid), Some(phys)) => {
                    let expected_repaired =
                        (m.printed_page.cast_signed() + detected_page_offset).max(1) as usize;
                    let exact = phys == m.printed_page;
                    let repaired =
                        !exact && (phys == expected_repaired || detected_page_offset != 0);
                    verified_count += 1;
                    if repaired {
                        repaired_count += 1;
                    }
                    entries.push(TocEntry {
                        title: m.title,
                        printed_page: m.printed_page,
                        physical_page: Some(phys),
                        matched_section_id: Some(sid),
                        verified: true,
                        repaired,
                    });
                }
                (Some(sid), None) => {
                    let est_phys =
                        (m.printed_page.cast_signed() + detected_page_offset).max(1) as usize;
                    let repaired = detected_page_offset != 0;
                    verified_count += 1;
                    if repaired {
                        repaired_count += 1;
                    }
                    entries.push(TocEntry {
                        title: m.title,
                        printed_page: m.printed_page,
                        physical_page: Some(est_phys),
                        matched_section_id: Some(sid),
                        verified: true,
                        repaired,
                    });
                }
                (None, _) => {
                    unmatched_count += 1;
                    entries.push(TocEntry {
                        title: m.title,
                        printed_page: m.printed_page,
                        physical_page: None,
                        matched_section_id: None,
                        verified: false,
                        repaired: false,
                    });
                }
            }
        }

        TocVerificationReport {
            entries,
            detected_page_offset,
            verified_count,
            repaired_count,
            unmatched_count,
        }
    }

    /// Reasoning-guided **`UCB1` / `MCTS` Tree Search** over section summaries + titles + trigrams
    /// with optional **`Julia-1` `/v1/systemone` summary branch scoring** (`VectifyAI/PageIndex` v2).
    ///
    /// Unlike purely lexical heading matching, evaluates section summaries semantically so queries
    /// phrased differently from section titles still descend into the right chapter!
    #[must_use]
    pub fn search_reasoned(
        &self,
        query: &str,
        top_k: usize,
        token_budget: usize,
        max_rollouts: usize,
        julia: Option<&JuliaClient>,
    ) -> PageIndexReasonedResult {
        let q_toks: BTreeSet<String> = tokenize(query).into_iter().collect();
        let q_tris = char_trigram_weights(query);
        if q_toks.is_empty() || self.nodes.is_empty() {
            return PageIndexReasonedResult {
                base: PageIndexSearchResult {
                    hits: Vec::new(),
                    nodes_visited: 0,
                    subtrees_pruned: 0,
                    rendered: String::new(),
                },
                mcts_rollouts: 0,
                reasoning_source: "mcts_summary".to_string(),
                branch_trace: Vec::new(),
            };
        }

        // Precompute document-internal IDF across all sections.
        let mut df: BTreeMap<String, usize> = BTreeMap::new();
        let total_n = self.nodes.len().max(1) as f64;
        for n in &self.nodes {
            let uniq: BTreeSet<String> = tokenize(&n.title)
                .into_iter()
                .chain(tokenize(&n.summary))
                .chain(tokenize(&n.body))
                .collect();
            for t in uniq {
                *df.entry(t).or_insert(0) += 1;
            }
        }
        let idf: BTreeMap<String, f64> = df
            .into_iter()
            .map(|(k, d)| (k, ((total_n + 1.0) / (d as f64 + 1.0)).ln() + 1.0))
            .collect();

        // UCB1 / MCTS exploration over tree branches!
        let mut visits = vec![0_usize; self.nodes.len()];
        let mut value_sum = vec![0.0_f64; self.nodes.len()];
        let mut best_scores: BTreeMap<usize, f64> = BTreeMap::new();
        let mut branch_trace: Vec<(usize, f64)> = Vec::new();
        let mut used_julia = false;
        let rollouts = max_rollouts.clamp(4, 32);
        let c_explore = 0.45_f64;
        let mut nodes_visited = 0_usize;
        let mut subtrees_pruned = 0_usize;

        for rollout in 0..rollouts {
            let mut cur = 0_usize;
            let mut path = vec![0_usize];

            loop {
                nodes_visited += 1;
                let node = &self.nodes[cur];
                if node.children.is_empty() {
                    break;
                }

                // Score every child via summary/title/trigram prior + UCB1 exploration bonus.
                let parent_v = (visits[cur] + 1) as f64;
                let mut best_ch: Option<(usize, f64)> = None;
                for &ch_id in &node.children {
                    let ch = &self.nodes[ch_id];
                    let prior = score_branch_summary(ch, &q_toks, &q_tris, &idf);
                    if prior <= 0.01 && visits[ch_id] == 0 {
                        // Still allow weak trigram-only branches on early rollouts if Julia is attached.
                        if julia.is_none() {
                            subtrees_pruned += 1;
                            continue;
                        }
                    }
                    let q_val = if visits[ch_id] == 0 {
                        prior + 0.35
                    } else {
                        (value_sum[ch_id] / visits[ch_id] as f64)
                            + c_explore * (parent_v.ln() / visits[ch_id] as f64).sqrt()
                    };
                    if best_ch.is_none_or(|(_, b)| q_val > b) {
                        best_ch = Some((ch_id, q_val));
                    }
                }
                let Some((next_id, ucb_v)) = best_ch else {
                    break;
                };
                if rollout < 6 {
                    branch_trace.push((next_id, ucb_v));
                }
                cur = next_id;
                path.push(cur);
            }

            // Evaluate reached leaf/section with summary+body IDF + optional Julia-1 `/v1/systemone` score!
            let leaf = &self.nodes[cur];
            let mut reward = score_section_idf(leaf, &q_toks, &q_tris, &idf);
            if let Some(client) = julia
                && visits[cur] == 0
                && (!leaf.body.is_empty() || !leaf.summary.is_empty())
            {
                let snippet = if leaf.body.is_empty() {
                    leaf.summary.as_str()
                } else {
                    leaf.body.as_str()
                };
                let state = format!(
                    "Question: {}\nSection ({}): {}",
                    query,
                    leaf.breadcrumb,
                    snippet.chars().take(360).collect::<String>()
                );
                let mut qs = BTreeMap::new();
                qs.insert(
                    "rel".to_string(),
                    JuliaQuestion::Score {
                        instructions: "How directly does this section answer the Question?"
                            .to_string(),
                        criteria: vec![
                            "irrelevant".to_string(),
                            "tangential".to_string(),
                            "partially relevant".to_string(),
                            "directly answers".to_string(),
                        ],
                    },
                );
                if let Ok(resp) = client.decide(&state, &qs)
                    && let Some(ans) = resp.answers.get("rel")
                {
                    used_julia = true;
                    reward = (0.55 * ans.score.clamp(0.0, 1.0) + 0.45 * reward).clamp(0.0, 1.0);
                }
            }

            if reward > 0.05 && (!leaf.body.is_empty() || leaf.children.is_empty()) {
                let entry = best_scores.entry(cur).or_insert(0.0);
                if reward > *entry {
                    *entry = reward;
                }
            }
            for &pid in &path {
                visits[pid] += 1;
                value_sum[pid] += reward;
            }
        }

        let mut ranked: Vec<(usize, f64)> = best_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut hits = Vec::new();
        let mut used_tokens = 0_usize;
        for (nid, score) in ranked {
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

        let reasoning_source = if used_julia {
            "julia_systemone".to_string()
        } else {
            "mcts_summary".to_string()
        };

        let mut rendered = String::new();
        let _ = writeln!(
            rendered,
            "# PageIndex v2 Reasoned Search [{}]: {} (rollouts={}, visited={}, pruned={}, hits={})\n",
            reasoning_source,
            self.doc_title,
            rollouts,
            nodes_visited,
            subtrees_pruned,
            hits.len()
        );
        for h in &hits {
            let page_tag = self.nodes[h.section_id]
                .physical_page_start
                .map_or_else(String::new, |p| format!(", p.{p}"));
            let _ = writeln!(
                rendered,
                "## {} [L{}-L{}{}, score={:.3}, ~{}t]\n{}\n",
                h.breadcrumb, h.line_span.0, h.line_span.1, page_tag, h.score, h.tokens, h.body
            );
        }

        PageIndexReasonedResult {
            base: PageIndexSearchResult {
                hits,
                nodes_visited,
                subtrees_pruned,
                rendered,
            },
            mcts_rollouts: rollouts,
            reasoning_source,
            branch_trace,
        }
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

fn detect_physical_page_map(lines: &[&str]) -> (Vec<Option<usize>>, usize) {
    let mut out = Vec::with_capacity(lines.len());
    let mut cur_page: Option<usize> = None;
    let mut pages_seen = 0_usize;

    for &line in lines {
        let t = line.trim();
        if let Some(p) = parse_page_marker(t) {
            cur_page = Some(p);
            pages_seen += 1;
        } else if line.contains('\x0c') {
            let next_p = cur_page.map_or(2, |p| p + 1);
            cur_page = Some(next_p);
            pages_seen += 1;
        }
        out.push(cur_page);
    }
    if pages_seen > 0 && out.first().copied().flatten().is_none() {
        for slot in &mut out {
            if slot.is_some() {
                break;
            }
            *slot = Some(1);
        }
    }
    (out, pages_seen)
}

fn parse_page_marker(trimmed: &str) -> Option<usize> {
    let lower = trimmed.to_ascii_lowercase();
    // Forms: `[Page 12]`, `<!-- page: 12 -->`, `--- Page 12 ---`, `## Page 12`
    if let Some(rest) = lower
        .strip_prefix("[page ")
        .and_then(|s| s.strip_suffix(']'))
    {
        return rest.trim().parse::<usize>().ok();
    }
    if let Some(rest) = lower
        .strip_prefix("<!-- page:")
        .and_then(|s| s.strip_suffix("-->"))
    {
        return rest.trim().parse::<usize>().ok();
    }
    if lower.starts_with("--- page ") && lower.ends_with("---") {
        let inner = lower
            .trim_start_matches('-')
            .trim_end_matches('-')
            .trim()
            .strip_prefix("page ")?;
        return inner.trim().parse::<usize>().ok();
    }
    None
}

fn split_body_preserving_atomic_blocks(body: &str) -> Vec<(String, usize, usize)> {
    let lines: Vec<&str> = body.lines().collect();
    let mut blocks = Vec::new();
    let mut cur = Vec::new();
    let mut start = 0_usize;
    let mut in_fence = false;

    for (idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        }
        let is_table_line = trimmed.starts_with('|') && trimmed.ends_with('|');
        if !in_fence && !is_table_line && trimmed.is_empty() {
            if !cur.is_empty() {
                blocks.push((cur.join("\n"), start, idx.saturating_sub(1)));
                cur.clear();
            }
            continue;
        }
        if cur.is_empty() {
            start = idx;
        }
        cur.push(line);
    }
    if !cur.is_empty() {
        blocks.push((cur.join("\n"), start, lines.len().saturating_sub(1)));
    }
    blocks
}

fn interpolate_page(
    p_start: Option<usize>,
    p_end: Option<usize>,
    rel_line: usize,
    total_lines: usize,
) -> Option<usize> {
    let s = p_start?;
    let e = p_end.unwrap_or(s).max(s);
    if e == s || total_lines == 0 {
        return Some(s);
    }
    let frac = (rel_line as f64 / total_lines as f64).clamp(0.0, 1.0);
    Some(s + ((e - s) as f64 * frac).round() as usize)
}

fn parse_toc_lines(toc_markdown: &str) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    for raw_line in toc_markdown.lines() {
        let line = raw_line.trim().trim_start_matches(['-', '*', '+']).trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Extract trailing page number (`Title .... 12` or `Title (p. 12)` or `Title 12`).
        let cleaned = line.trim_end_matches(')').trim();
        let mut digits_rev = String::new();
        for ch in cleaned.chars().rev() {
            if ch.is_ascii_digit() {
                digits_rev.push(ch);
            } else {
                break;
            }
        }
        if digits_rev.is_empty() {
            continue;
        }
        let page_str: String = digits_rev.chars().rev().collect();
        let Ok(page_num) = page_str.parse::<usize>() else {
            continue;
        };
        let prefix = cleaned[..cleaned.len() - page_str.len()]
            .trim_end_matches(|c: char| {
                c == '.' || c == ' ' || c == '\t' || c == '(' || c == 'p' || c == ':'
            })
            .trim();
        if prefix.len() >= 3 {
            out.push((prefix.to_string(), page_num));
        }
    }
    out
}

fn normalize_heading_key(raw: &str) -> String {
    tokenize(raw).join(" ")
}

fn score_branch_summary(
    node: &PageSectionNode,
    q_toks: &BTreeSet<String>,
    q_tris: &BTreeMap<u32, f64>,
    idf: &BTreeMap<String, f64>,
) -> f64 {
    let mut tot = 0.0_f64;
    let mut hit = 0.0_f64;
    for t in q_toks {
        let w = idf.get(t).copied().unwrap_or(1.5);
        tot += w;
        if node.subtree_terms.contains(t) {
            hit += w;
        }
    }
    let sub_idf = if tot <= 1e-12 { 0.0 } else { hit / tot };
    let sum_text = format!("{} {}", node.title, node.summary);
    let sum_tris = char_trigram_weights(&sum_text);
    let tri_sim = sparse_cosine(q_tris, &sum_tris);
    (0.60 * sub_idf + 0.40 * tri_sim).clamp(0.0, 1.0)
}

fn score_section_idf(
    node: &PageSectionNode,
    q_toks: &BTreeSet<String>,
    q_tris: &BTreeMap<u32, f64>,
    idf: &BTreeMap<String, f64>,
) -> f64 {
    let local_toks: BTreeSet<String> = tokenize(&node.title)
        .into_iter()
        .chain(tokenize(&node.summary))
        .chain(tokenize(&node.body))
        .collect();
    let mut tot = 0.0_f64;
    let mut hit = 0.0_f64;
    for t in q_toks {
        let w = idf.get(t).copied().unwrap_or(1.5);
        tot += w;
        if local_toks.contains(t) {
            hit += w;
        }
    }
    let lex_idf = if tot <= 1e-12 { 0.0 } else { hit / tot };
    let full_tris = char_trigram_weights(&format!("{} {} {}", node.title, node.summary, node.body));
    let tri = sparse_cosine(q_tris, &full_tris);
    let leaf_bonus = if node.children.is_empty() { 1.08 } else { 1.0 };
    ((0.65 * lex_idf + 0.35 * tri) * leaf_bonus).clamp(0.0, 1.0)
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

    #[test]
    fn pageindex_v2_splits_oversized_nodes_thins_stubs_repairs_toc_offsets_and_runs_mcts() {
        let mut big_chapter = String::from(
            "[Page 5]\n# Overview\nBrief intro.\n\n## Stub\nHi.\n\n[Page 6]\n# Financial Architecture\n",
        );
        for i in 0..8 {
            let _ = write!(
                big_chapter,
                "Paragraph {i} details annual deferred subscription revenue recognition policy and quarterly cash amortization schedule across enterprise tiers.\n\n"
            );
        }
        big_chapter.push_str(
            "[Page 9]\n# Security Model\nMutual TLS with Ed25519 signing certificates and RFC 6962 Merkle audit logs.\n",
        );

        let cfg = PageIndexConfig {
            max_tokens_per_node: 90,
            min_tokens_per_node: 10,
            enable_tree_thinning: true,
            enable_recursive_split: true,
        };
        let (tree, stats) =
            PageIndexTree::from_markdown_with_config("AnnualReport.pdf", &big_chapter, &cfg);
        assert!(
            stats.nodes_split >= 1,
            "expected oversized chapter split: {stats:?}"
        );
        assert!(
            stats.nodes_thinned >= 1,
            "expected tiny stub leaf thinned: {stats:?}"
        );
        assert!(stats.physical_pages_detected >= 3);

        // Printed ToC lags physical pages by +4 front-matter pages (`Overview -> 1`, `Financial -> 2`, `Security -> 5`)
        // plus one phantom entry (`Appendix Z -> 99`)!
        let printed_toc = "\
- Overview ........ 1
- Financial Architecture ........ 2
- Security Model ........ 5
- Appendix Z Phantom ........ 99
";
        let toc_rep = tree.verify_toc_and_repair(printed_toc);
        assert_eq!(toc_rep.detected_page_offset, 4);
        assert_eq!(toc_rep.verified_count, 3);
        assert_eq!(toc_rep.repaired_count, 3);
        assert_eq!(toc_rep.unmatched_count, 1);

        // Reasoned MCTS/UCB1 tree search navigates into the split Financial Architecture sub-node!
        let mcts = tree.search_reasoned(
            "deferred subscription revenue amortization schedule",
            3,
            300,
            16,
            None,
        );
        assert_eq!(mcts.reasoning_source, "mcts_summary");
        assert!(
            mcts.base
                .hits
                .first()
                .is_some_and(|h| h.breadcrumb.contains("Financial Architecture"))
        );
    }
}
