//! Advanced Post-Retrieval & Analytical Search Pipeline (`LlamaIndex` + `pgContext` inspired,
//! 100% pure-`std` safe Rust, zero external crates):
//!
//! 1. **`SentenceWindow` Read-Time Expansion (`expand_sentence_windows`):** Walks `±window_radius`
//!    adjacent `NextPassage` sibling chunks around each matched passage (enforcing live RBAC ACL,
//!    TTL, and non-revocation on every neighbor) so search indexes stay razor-sharp while prompt
//!    context stays rich.
//! 2. **`AutoMerging` Hierarchical Parent Consolidation (`auto_merge_parent_sections`):** When a
//!    critical mass (`>= merge_ratio`, default `0.50`) of a parent `WikiPage`'s child passages
//!    (`ContainsPassage`) appear in the candidate list, automatically merges them upward into the
//!    single coherent parent section.
//! 3. **`pgContext` Facets, Generalized `Group-By`, and Keyset Cursor `Scroll`:** Single-pass
//!    analytical facet counts, arbitrary-field top-$N$-per-group deduplication, and deterministic
//!    zero-drift `(score_bits, NodeId)` cursor pagination.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::{HypergraphStore, node_sets_of};
use crate::model::{EdgeKind, Node, NodeId, NodeStatus, Timestamp};
use crate::retrieval::cognitive::ScoredNode;
use crate::retrieval::working_canvas::can_agent_read_node_rbac;

// =============================================================================
// 1. `LlamaIndex` Sentence-Window Read-Time Expansion
// =============================================================================

/// Expanded passage context combining `before` siblings + core matched node + `after` siblings.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedSentenceWindow {
    /// Core matched node ID.
    pub core_node_id: NodeId,
    /// Retrieval score of the core match.
    pub score: f64,
    /// Ordered neighbor IDs prepended before `core_node_id`.
    pub before_ids: Vec<NodeId>,
    /// Ordered neighbor IDs appended after `core_node_id`.
    pub after_ids: Vec<NodeId>,
    /// Concatenated readable window text (`before + core + after`).
    pub expanded_text: String,
}

/// Expands each hit in `hits` by up to `window_radius` preceding and following `EdgeKind::NextPassage`
/// sibling chunks while enforcing live `AccessPolicy` + `TeamRegistry` RBAC, TTL, and revocation.
#[must_use]
pub fn expand_sentence_windows(
    store: &HypergraphStore,
    hits: &[ScoredNode],
    window_radius: usize,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Vec<ExpandedSentenceWindow> {
    let mut out = Vec::with_capacity(hits.len());
    for hit in hits {
        let Some(core) = store.node(hit.node_id) else {
            continue;
        };
        if !node_readable(store, core, agent_id, now) {
            continue;
        }

        // Walk backward along incoming `NextPassage` (`prev -> cur`).
        let mut before_ids = Vec::new();
        let mut cur = hit.node_id;
        let mut seen = BTreeSet::new();
        seen.insert(cur);
        for _ in 0..window_radius {
            let prev = find_next_passage_neighbor(store, cur, false);
            let Some(pid) = prev else {
                break;
            };
            if !seen.insert(pid) {
                break;
            }
            if let Some(pnode) = store.node(pid)
                && node_readable(store, pnode, agent_id, now)
            {
                before_ids.push(pid);
                cur = pid;
            } else {
                break;
            }
        }
        before_ids.reverse();

        // Walk forward along outgoing `NextPassage` (`cur -> next`).
        let mut after_ids = Vec::new();
        cur = hit.node_id;
        for _ in 0..window_radius {
            let next = find_next_passage_neighbor(store, cur, true);
            let Some(nid) = next else {
                break;
            };
            if !seen.insert(nid) {
                break;
            }
            if let Some(nnode) = store.node(nid)
                && node_readable(store, nnode, agent_id, now)
            {
                after_ids.push(nid);
                cur = nid;
            } else {
                break;
            }
        }

        let mut parts: Vec<&str> = Vec::with_capacity(before_ids.len() + 1 + after_ids.len());
        for &id in &before_ids {
            if let Some(n) = store.node(id) {
                parts.push(n.content.full.trim());
            }
        }
        parts.push(core.content.full.trim());
        for &id in &after_ids {
            if let Some(n) = store.node(id) {
                parts.push(n.content.full.trim());
            }
        }

        out.push(ExpandedSentenceWindow {
            core_node_id: hit.node_id,
            score: hit.score,
            before_ids,
            after_ids,
            expanded_text: parts.join("\n\n"),
        });
    }
    out
}

fn find_next_passage_neighbor(
    store: &HypergraphStore,
    node_id: NodeId,
    forward: bool,
) -> Option<NodeId> {
    for &eid in store.incident_edges(node_id) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.kind != EdgeKind::NextPassage || edge.temporal.valid_to.is_some() {
            continue;
        }
        if edge.participants.len() >= 2 {
            let src = edge.participants[0].node;
            let dst = edge.participants[1].node;
            if forward && src == node_id && dst != node_id {
                return Some(dst);
            }
            if !forward && dst == node_id && src != node_id {
                return Some(src);
            }
        }
    }
    None
}

fn node_readable(
    store: &HypergraphStore,
    node: &Node,
    agent_id: Option<&str>,
    now: Timestamp,
) -> bool {
    node.status == NodeStatus::Active
        && !node.is_expired_at(now)
        && !store.governance().is_node_revoked(node.id)
        && can_agent_read_node_rbac(store, store.teams(), agent_id, node)
}

// =============================================================================
// 2. `LlamaIndex` Hierarchical `AutoMergingRetriever` (Leaf -> Parent Merge)
// =============================================================================

/// Result of hierarchical child-to-parent auto-merging over retrieved hits.
#[derive(Debug, Clone)]
pub struct AutoMergeReport {
    /// Post-merge ranked hits (merged child sets replaced by their coherent parent section).
    pub hits: Vec<ScoredNode>,
    /// Number of parent nodes synthesized via child consolidation.
    pub parents_merged: usize,
    /// Total child leaf hits absorbed into parent sections.
    pub children_absorbed: usize,
    /// Mapping `parent_node_id -> absorbed_child_ids` for full provenance transparency.
    pub merged_groups: BTreeMap<NodeId, Vec<NodeId>>,
}

/// Consolidates sibling leaf passage hits (`EdgeKind::ContainsPassage`) upward into their parent
/// section/page whenever `matched_children / total_children >= merge_ratio` AND
/// `matched_children >= min_children` (respecting live RBAC ACL, TTL & revocation on the parent).
#[must_use]
pub fn auto_merge_parent_sections(
    store: &HypergraphStore,
    hits: &[ScoredNode],
    merge_ratio: f64,
    min_children: usize,
    agent_id: Option<&str>,
    now: Timestamp,
) -> AutoMergeReport {
    let min_c = min_children.max(2);
    let ratio_thresh = merge_ratio.clamp(0.1, 1.0);

    // Map each hit child node to its parent via `EdgeKind::ContainsPassage` (`parent -> child`).
    let mut parent_to_hits: BTreeMap<NodeId, Vec<&ScoredNode>> = BTreeMap::new();
    for hit in hits {
        if let Some(parent_id) = find_parent_of_passage(store, hit.node_id) {
            parent_to_hits.entry(parent_id).or_default().push(hit);
        }
    }

    let mut absorbed_children: BTreeSet<NodeId> = BTreeSet::new();
    let mut promoted_parents: Vec<ScoredNode> = Vec::new();
    let mut merged_groups: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();

    for (parent_id, child_hits) in parent_to_hits {
        if child_hits.len() < min_c {
            continue;
        }
        let Some(parent_node) = store.node(parent_id) else {
            continue;
        };
        if !node_readable(store, parent_node, agent_id, now) {
            continue;
        }
        let total_children = count_children_of_parent(store, parent_id).max(child_hits.len());
        let ratio = child_hits.len() as f64 / total_children as f64;
        if ratio + 1e-9 < ratio_thresh {
            continue;
        }

        // Promote parent with best child's score (plus small coverage bonus for cohesive match)!
        let mut best_score = 0.0_f64;
        let mut best_lex = 0.0_f64;
        let mut best_ppr = 0.0_f64;
        let mut child_ids = Vec::with_capacity(child_hits.len());
        for ch in &child_hits {
            if ch.score > best_score {
                best_score = ch.score;
            }
            if ch.lexical_score > best_lex {
                best_lex = ch.lexical_score;
            }
            if ch.ppr_score > best_ppr {
                best_ppr = ch.ppr_score;
            }
            absorbed_children.insert(ch.node_id);
            child_ids.push(ch.node_id);
        }
        promoted_parents.push(ScoredNode {
            node_id: parent_id,
            kind: parent_node.kind,
            score: best_score * (1.0 + 0.05 * ratio),
            lexical_score: best_lex,
            ppr_score: best_ppr,
            actr_score: parent_node.cognitive_activation(now),
            belief_score: parent_node.opinion.projected_probability(),
            bandit_score: 1.0,
            pitfall_warnings: Vec::new(),
        });
        merged_groups.insert(parent_id, child_ids);
    }

    let promoted_ids: BTreeSet<NodeId> = promoted_parents.iter().map(|p| p.node_id).collect();
    let mut final_hits: Vec<ScoredNode> = hits
        .iter()
        .filter(|h| !absorbed_children.contains(&h.node_id) && !promoted_ids.contains(&h.node_id))
        .cloned()
        .collect();
    final_hits.extend(promoted_parents);
    final_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    AutoMergeReport {
        hits: final_hits,
        parents_merged: merged_groups.len(),
        children_absorbed: absorbed_children.len(),
        merged_groups,
    }
}

fn find_parent_of_passage(store: &HypergraphStore, child_id: NodeId) -> Option<NodeId> {
    for &eid in store.incident_edges(child_id) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.kind == EdgeKind::ContainsPassage
            && edge.temporal.valid_to.is_none()
            && edge.participants.len() >= 2
            && edge.participants[1].node == child_id
            && edge.participants[0].node != child_id
        {
            return Some(edge.participants[0].node);
        }
    }
    None
}

fn count_children_of_parent(store: &HypergraphStore, parent_id: NodeId) -> usize {
    let mut children = BTreeSet::new();
    for &eid in store.incident_edges(parent_id) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.kind == EdgeKind::ContainsPassage
            && edge.temporal.valid_to.is_none()
            && edge.participants.len() >= 2
            && edge.participants[0].node == parent_id
        {
            children.insert(edge.participants[1].node);
        }
    }
    children.len()
}

// =============================================================================
// 3. `pgContext` Faceted Aggregations, Generalized Group-By & Keyset Scroll
// =============================================================================

/// Target attribute for faceted aggregation or group-by deduplication (`evokoa/pgcontext`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FacetField {
    /// `NodeKind` (`wiki`, `fact`, `entity`, `skill`, `workflow`, `raw`, `episode`).
    Kind,
    /// `project_scope` (or `"global"` when unset).
    ProjectScope,
    /// `MemoryTier` (`working_l1`, `long_term_l2`, `activation_l3`).
    MemoryTier,
    /// `custom_category` (or `"uncategorized"`).
    CustomCategory,
    /// Source file path (stripped of `:line`).
    SourceFile,
    /// `OKF` `okf_type` (or `"none"`).
    OkfType,
    /// Materialized `NodeSet` memberships (multi-valued facet).
    NodeSet,
    /// Arbitrary `extra_frontmatter[key]`.
    Frontmatter(String),
}

impl FacetField {
    /// Parses a CLI/API facet field specification (e.g., `"kind"`, `"project"`, `"tier"`,
    /// `"category"`, `"source"`, `"okf_type"`, `"nodeset"`, `"fm:env"`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        let trimmed = raw.trim();
        if let Some(fm) = trimmed
            .strip_prefix("fm:")
            .or_else(|| trimmed.strip_prefix("frontmatter:"))
        {
            return Self::Frontmatter(fm.trim().to_string());
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "project" | "project_scope" => Self::ProjectScope,
            "tier" | "memory_tier" => Self::MemoryTier,
            "category" | "custom_category" => Self::CustomCategory,
            "source" | "source_file" | "file" => Self::SourceFile,
            "okf" | "okf_type" => Self::OkfType,
            "nodeset" | "node_set" | "set" => Self::NodeSet,
            "kind" => Self::Kind,
            other => Self::Frontmatter(other.to_string()),
        }
    }

    /// Canonical field name for JSON/Markdown rendering.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Kind => "kind".to_string(),
            Self::ProjectScope => "project_scope".to_string(),
            Self::MemoryTier => "memory_tier".to_string(),
            Self::CustomCategory => "custom_category".to_string(),
            Self::SourceFile => "source_file".to_string(),
            Self::OkfType => "okf_type".to_string(),
            Self::NodeSet => "node_set".to_string(),
            Self::Frontmatter(k) => format!("fm:{k}"),
        }
    }
}

fn extract_facet_values(store: &HypergraphStore, node: &Node, field: &FacetField) -> Vec<String> {
    match field {
        FacetField::Kind => vec![node.kind.as_str().to_string()],
        FacetField::ProjectScope => vec![
            node.project_scope
                .clone()
                .unwrap_or_else(|| "global".to_string()),
        ],
        FacetField::MemoryTier => vec![node.memory_tier.as_str().to_string()],
        FacetField::CustomCategory => vec![
            node.custom_category
                .clone()
                .unwrap_or_else(|| "uncategorized".to_string()),
        ],
        FacetField::SourceFile => vec![node.source_loc.as_deref().map_or_else(
            || "inline".to_string(),
            |loc| loc.split(':').next().unwrap_or(loc).to_string(),
        )],
        FacetField::OkfType => vec![node.okf_type.clone().unwrap_or_else(|| "none".to_string())],
        FacetField::NodeSet => {
            let sets = node_sets_of(store, node.id);
            if sets.is_empty() {
                vec!["unassigned".to_string()]
            } else {
                sets
            }
        }
        FacetField::Frontmatter(k) => vec![
            node.extra_frontmatter
                .get(k)
                .cloned()
                .unwrap_or_else(|| "unset".to_string()),
        ],
    }
}

/// Faceted count table returned by [`compute_facets`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FacetReport {
    /// Total hits scanned.
    pub total_hits: usize,
    /// `field_label -> (bucket_value -> count)` deterministically ordered.
    pub buckets: BTreeMap<String, BTreeMap<String, usize>>,
}

/// Computes single-pass deterministic facet aggregations across `hits` for each field in `fields`.
#[must_use]
pub fn compute_facets(
    store: &HypergraphStore,
    hits: &[ScoredNode],
    fields: &[FacetField],
) -> FacetReport {
    let mut buckets: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for field in fields {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for hit in hits {
            if let Some(node) = store.node(hit.node_id) {
                for val in extract_facet_values(store, node, field) {
                    *counts.entry(val).or_insert(0) += 1;
                }
            }
        }
        buckets.insert(field.label(), counts);
    }
    FacetReport {
        total_hits: hits.len(),
        buckets,
    }
}

/// Single group bucket emitted by [`group_hits_by`].
#[derive(Debug, Clone)]
pub struct GroupBucket {
    /// Group key value (e.g., `"payments"`, `"src/io/wal.rs"`).
    pub group_key: String,
    /// Highest score inside this group.
    pub top_score: f64,
    /// Total hits belonging to this group before capping.
    pub total_in_group: usize,
    /// Retained top hits (`<= max_per_group`).
    pub hits: Vec<ScoredNode>,
}

/// Generalized `Group-By` aggregation & deduplication over ranked hits (`pgContext`).
#[must_use]
pub fn group_hits_by(
    store: &HypergraphStore,
    hits: &[ScoredNode],
    field: &FacetField,
    max_per_group: usize,
) -> Vec<GroupBucket> {
    let cap = max_per_group.max(1);
    let mut groups: BTreeMap<String, GroupBucket> = BTreeMap::new();
    for hit in hits {
        let key = store
            .node(hit.node_id)
            .and_then(|n| extract_facet_values(store, n, field).into_iter().next())
            .unwrap_or_else(|| "unknown".to_string());
        let entry = groups.entry(key.clone()).or_insert_with(|| GroupBucket {
            group_key: key,
            top_score: hit.score,
            total_in_group: 0,
            hits: Vec::new(),
        });
        entry.total_in_group += 1;
        if hit.score > entry.top_score {
            entry.top_score = hit.score;
        }
        if entry.hits.len() < cap {
            entry.hits.push(hit.clone());
        }
    }
    let mut out: Vec<GroupBucket> = groups.into_values().collect();
    out.sort_by(|a, b| {
        b.top_score
            .total_cmp(&a.top_score)
            .then_with(|| a.group_key.cmp(&b.group_key))
    });
    out
}

/// Deterministic zero-drift keyset pagination cursor (`score_bits:node_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrollCursor {
    /// IEEE-754 bit representation of the last returned item's score.
    pub last_score_bits: u64,
    /// Raw `NodeId` tie-breaker of the last returned item.
    pub last_node_id: u64,
}

impl ScrollCursor {
    /// Encodes this cursor as a compact lowercase hex token (`<16-hex>_<node_id>`).
    #[must_use]
    pub fn encode(self) -> String {
        format!("{:016x}_{}", self.last_score_bits, self.last_node_id)
    }

    /// Parses an encoded cursor token.
    #[must_use]
    pub fn decode(raw: &str) -> Option<Self> {
        let (s_hex, n_str) = raw.trim().split_once('_')?;
        let last_score_bits = u64::from_str_radix(s_hex, 16).ok()?;
        let last_node_id = n_str.parse::<u64>().ok()?;
        Some(Self {
            last_score_bits,
            last_node_id,
        })
    }
}

/// Single page returned by [`scroll_search_page`].
#[derive(Debug, Clone)]
pub struct ScrollPage {
    /// Items on this page (`<= page_size`).
    pub items: Vec<ScoredNode>,
    /// Next keyset cursor (`None` when this page reached the end).
    pub next_cursor: Option<ScrollCursor>,
    /// Number of remaining matching items strictly after this page.
    pub total_remaining: usize,
}

/// Paginates deterministically sorted `hits` (descending score, ascending `NodeId`) using a
/// zero-drift keyset [`ScrollCursor`] (`pgContext` `scroll` API).
#[must_use]
pub fn scroll_search_page(
    hits: &[ScoredNode],
    cursor: Option<ScrollCursor>,
    page_size: usize,
) -> ScrollPage {
    let limit = page_size.max(1);
    let mut after: Vec<ScoredNode> = match cursor {
        None => hits.to_vec(),
        Some(c) => {
            let last_score = f64::from_bits(c.last_score_bits);
            hits.iter()
                .filter(|h| match h.score.total_cmp(&last_score) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Equal => h.node_id.raw() > c.last_node_id,
                    std::cmp::Ordering::Greater => false,
                })
                .cloned()
                .collect()
        }
    };

    let total_after = after.len();
    let total_remaining = total_after.saturating_sub(limit);
    after.truncate(limit);
    let next_cursor = if total_remaining > 0 {
        after.last().map(|last| ScrollCursor {
            last_score_bits: last.score.to_bits(),
            last_node_id: last.node_id.raw(),
        })
    } else {
        None
    };

    ScrollPage {
        items: after,
        next_cursor,
        total_remaining,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::retain_node;
    use crate::model::{
        BiTemporal, NodeDraft, NodeKind, Opinion, Participant, ParticipantRole, SourceTrust,
    };

    #[test]
    fn sentence_window_auto_merge_facets_group_by_and_keyset_scroll_work_end_to_end() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(5_000);
        let parent = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::WikiPage,
                "Consensus Spec",
                "# Consensus Spec\nFull parent document describing Raft PreVote & Log Compaction.",
                now,
            )
            .with_project_scope("core")
            .with_trust(SourceTrust::HumanSpec, 0.95),
        )
        .expect("parent")
        .node_id;

        let mut children = Vec::new();
        for i in 0..3_usize {
            let cid = retain_node(
                &mut store,
                NodeDraft::new(
                    NodeKind::RawSource,
                    format!("Passage {i}"),
                    format!("Sentence chunk {i} covering Raft step {i}."),
                    now,
                )
                .with_project_scope("core")
                .with_source_loc(format!("docs/consensus.md:{}", i * 10 + 1)),
            )
            .expect("child")
            .node_id;
            let _ = store.add_hyperedge(
                EdgeKind::ContainsPassage,
                "contains",
                vec![
                    Participant::new(parent, ParticipantRole::Subject),
                    Participant::new(cid, ParticipantRole::Object),
                ],
                1.0,
                Opinion::default(),
                BiTemporal::at(now),
            );
            children.push(cid);
        }
        for pair in children.windows(2) {
            let _ = store.add_hyperedge(
                EdgeKind::NextPassage,
                "next",
                vec![
                    Participant::new(pair[0], ParticipantRole::Subject),
                    Participant::new(pair[1], ParticipantRole::Object),
                ],
                1.0,
                Opinion::default(),
                BiTemporal::at(now),
            );
        }

        let make_hit = |nid: NodeId, score: f64| ScoredNode {
            node_id: nid,
            kind: NodeKind::RawSource,
            score,
            lexical_score: score,
            ppr_score: 0.0,
            actr_score: 0.5,
            belief_score: 0.9,
            bandit_score: 1.0,
            pitfall_warnings: Vec::new(),
        };

        // 1. SentenceWindow expansion around middle child `children[1]` pulls both `children[0]` and `children[2]`!
        let wins = expand_sentence_windows(&store, &[make_hit(children[1], 0.9)], 1, None, now);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].before_ids, vec![children[0]]);
        assert_eq!(wins[0].after_ids, vec![children[2]]);
        assert!(wins[0].expanded_text.contains("Sentence chunk 0"));
        assert!(wins[0].expanded_text.contains("Sentence chunk 2"));

        // 2. AutoMerging consolidates 2/3 (>50%) sibling children into `parent`!
        let hits = vec![make_hit(children[0], 0.90), make_hit(children[1], 0.85)];
        let merged = auto_merge_parent_sections(&store, &hits, 0.50, 2, None, now);
        assert_eq!(merged.parents_merged, 1);
        assert_eq!(merged.children_absorbed, 2);
        assert_eq!(merged.hits.len(), 1);
        assert_eq!(merged.hits[0].node_id, parent);

        // 3. Facets, Group-By, and deterministic Keyset Scroll pagination!
        let all_hits = vec![
            make_hit(children[0], 0.95),
            make_hit(children[1], 0.85),
            make_hit(children[2], 0.75),
        ];
        let facets = compute_facets(
            &store,
            &all_hits,
            &[FacetField::Kind, FacetField::ProjectScope],
        );
        assert_eq!(facets.buckets["kind"]["raw"], 3);
        assert_eq!(facets.buckets["project_scope"]["core"], 3);

        let grouped = group_hits_by(&store, &all_hits, &FacetField::SourceFile, 1);
        assert_eq!(grouped.len(), 1);
        assert_eq!(grouped[0].total_in_group, 3);
        assert_eq!(grouped[0].hits.len(), 1);

        let p1 = scroll_search_page(&all_hits, None, 2);
        assert_eq!(p1.items.len(), 2);
        assert_eq!(p1.total_remaining, 1);
        let tok = p1.next_cursor.expect("cursor").encode();
        let p2 = scroll_search_page(&all_hits, ScrollCursor::decode(&tok), 2);
        assert_eq!(p2.items.len(), 1);
        assert_eq!(p2.items[0].node_id, children[2]);
        assert!(p2.next_cursor.is_none());
    }
}
