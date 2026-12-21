//! `Cognee`-Inspired Materialized Graph `NodeSet`s (`EdgeKind::BelongsToSet`), Typed
//! `DataPoint` Field-Selective Indexing (`index_fields`), and `memify` / `improve()` Rule
//! Enrichment (100% pure-`std` safe Rust, 0 external crates).
//!
//! - **Materialized `NodeSet`s:** First-class graph anchor nodes (`NodeSet::<name>`) connected to
//!   member nodes via [`EdgeKind::BelongsToSet`], supporting overlapping multi-membership scoping
//!   (`All` intersection, `Any` union, `Exclude` difference) without restricting nodes to a single
//!   `project_scope`.
//! - **`DataPoint` Typed Struct Ingestion (`index_fields`):** Retains structured JSON/key-value
//!   records declaring *which exact fields* enter lexical/trigram retrieval while preserving noisy
//!   fields (`trace_id`, `request_uuid`, raw timestamps) losslessly on `extra_frontmatter` for
//!   exact `MetadataFilter` queries without diluting BM25+ recall.
//! - **`memify` / `improve()` Enrichment:** Distills repeated episode failure notes and `SkillFailsUnder`
//!   pitfalls into deduplicated actionable coding rules materialized inside the `"coding_rules"`
//!   `NodeSet` and prunes dead low-feedback `CoAccessed` edges.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::graph::{EpisodeOutcome, HypergraphStore, RetainOutcome, retain_node};
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

/// Internal tag marking synthetic materialized `NodeSet` anchor nodes.
pub const NODESET_ANCHOR_TAG: &str = "__nodeset__";

/// Set-algebra matching semantics when filtering retrieval by [`QueryRequest::node_sets`](crate::retrieval::QueryRequest::node_sets).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeSetMatchMode {
    /// Node must belong to **at least one** listed `NodeSet` (union).
    #[default]
    Any,
    /// Node must belong to **every** listed `NodeSet` (intersection).
    All,
    /// Node must belong to **none** of the listed `NodeSet`s (difference / exclusion).
    Exclude,
}

impl NodeSetMatchMode {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::All => "all",
            Self::Exclude => "exclude",
        }
    }

    /// Parses a match mode string (`"any"` / `"all"` / `"exclude"`).
    #[must_use]
    pub fn parse_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" | "and" | "intersect" | "intersection" => Self::All,
            "exclude" | "not" | "diff" | "difference" => Self::Exclude,
            _ => Self::Any,
        }
    }
}

/// Summary entry describing one materialized `NodeSet` in the hypergraph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeSetSummary {
    /// Canonical lowercase `NodeSet` name (e.g., `"payments"`, `"coding_rules"`).
    pub name: String,
    /// Anchor `NodeId` representing this set in the hypergraph.
    pub anchor_id: NodeId,
    /// Number of active member nodes linked via `EdgeKind::BelongsToSet`.
    pub member_count: usize,
}

/// Canonicalizes a `NodeSet` name (`lowercase`, trimmed, internal whitespace -> `-`).
#[must_use]
pub fn canonicalize_node_set_name(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("-")
}

/// Returns `true` if `node` is a synthetic materialized `NodeSet` anchor node.
#[must_use]
pub fn is_node_set_anchor(node: &crate::model::Node) -> bool {
    node.tags.iter().any(|t| t == NODESET_ANCHOR_TAG)
        && node.extra_frontmatter.contains_key("nodeset")
}

/// Looks up an existing active `NodeSet` anchor by name.
#[must_use]
pub fn find_node_set_anchor(store: &HypergraphStore, set_name: &str) -> Option<NodeId> {
    let canon = canonicalize_node_set_name(set_name);
    if canon.is_empty() {
        return None;
    }
    store.nodes().find_map(|n| {
        if n.status == NodeStatus::Active
            && is_node_set_anchor(n)
            && n.extra_frontmatter.get("nodeset").map(String::as_str) == Some(canon.as_str())
        {
            Some(n.id)
        } else {
            None
        }
    })
}

/// Ensures a materialized `NodeSet` anchor exists in `store` and returns its `NodeId`.
pub fn ensure_node_set(
    store: &mut HypergraphStore,
    set_name: &str,
    now: Timestamp,
) -> Result<NodeId> {
    let canon = canonicalize_node_set_name(set_name);
    if canon.is_empty() {
        return Err(WikiError::InvalidInput(
            "NodeSet name cannot be empty".to_string(),
        ));
    }
    if let Some(existing) = find_node_set_anchor(store, &canon) {
        return Ok(existing);
    }
    let mut extra = BTreeMap::new();
    extra.insert("nodeset".to_string(), canon.clone());
    let draft = NodeDraft::new(
        NodeKind::Entity,
        format!("NodeSet::{canon}"),
        format!("Materialized NodeSet anchor `{canon}` grouping related knowledge nodes."),
        now,
    )
    .with_tags(vec![NODESET_ANCHOR_TAG.to_string(), format!("set:{canon}")])
    .with_extra_frontmatter(extra)
    .with_trust(SourceTrust::CuratedWiki, 0.95);
    Ok(store.insert_raw_node(draft))
}

/// Idempotently attaches `node_id` to every materialized `NodeSet` in `sets` via
/// [`EdgeKind::BelongsToSet`], returning the number of newly created membership edges.
pub fn add_to_node_sets(
    store: &mut HypergraphStore,
    node_id: NodeId,
    sets: &[String],
    now: Timestamp,
) -> Result<usize> {
    if store.node(node_id).is_none() {
        return Err(WikiError::NodeNotFound(node_id));
    }
    let mut created = 0_usize;
    let mut seen = BTreeSet::new();
    for raw in sets {
        let canon = canonicalize_node_set_name(raw);
        if canon.is_empty() || !seen.insert(canon.clone()) {
            continue;
        }
        let anchor = ensure_node_set(store, &canon, now)?;
        if anchor == node_id {
            continue;
        }
        let already = store.incident_edges(node_id).iter().any(|&eid| {
            store.edge(eid).is_some_and(|e| {
                e.kind == EdgeKind::BelongsToSet
                    && e.temporal.valid_to.is_none()
                    && e.participants
                        .iter()
                        .any(|p| p.node == node_id && p.role == ParticipantRole::Subject)
                    && e.participants
                        .iter()
                        .any(|p| p.node == anchor && p.role == ParticipantRole::Object)
            })
        });
        if !already {
            let _ = store.add_hyperedge(
                EdgeKind::BelongsToSet,
                format!("belongs_to_set:{canon}"),
                vec![
                    Participant::new(node_id, ParticipantRole::Subject),
                    Participant::new(anchor, ParticipantRole::Object),
                ],
                1.0,
                Opinion::from_source(SourceTrust::CuratedWiki, 0.95),
                BiTemporal::new(now, now),
            )?;
            created += 1;
        }
    }
    Ok(created)
}

/// Returns all active member `NodeId`s attached to `set_name`.
#[must_use]
pub fn nodes_in_set(store: &HypergraphStore, set_name: &str) -> BTreeSet<NodeId> {
    let Some(anchor) = find_node_set_anchor(store, set_name) else {
        return BTreeSet::new();
    };
    let mut out = BTreeSet::new();
    for &eid in store.incident_edges(anchor) {
        if let Some(edge) = store.edge(eid)
            && edge.kind == EdgeKind::BelongsToSet
            && edge.temporal.valid_to.is_none()
        {
            for p in &edge.participants {
                if p.role == ParticipantRole::Subject
                    && p.node != anchor
                    && store
                        .node(p.node)
                        .is_some_and(|n| n.status == NodeStatus::Active)
                {
                    out.insert(p.node);
                }
            }
        }
    }
    out
}

/// Lists all canonical `NodeSet` names that `node_id` currently belongs to.
#[must_use]
pub fn node_sets_of(store: &HypergraphStore, node_id: NodeId) -> Vec<String> {
    let mut names = BTreeSet::new();
    for &eid in store.incident_edges(node_id) {
        if let Some(edge) = store.edge(eid)
            && edge.kind == EdgeKind::BelongsToSet
            && edge.temporal.valid_to.is_none()
        {
            for p in &edge.participants {
                if p.role == ParticipantRole::Object
                    && let Some(anchor) = store.node(p.node)
                    && is_node_set_anchor(anchor)
                    && let Some(name) = anchor.extra_frontmatter.get("nodeset")
                {
                    names.insert(name.clone());
                }
            }
        }
    }
    names.into_iter().collect()
}

/// Lists all active materialized `NodeSet`s in deterministic alphabetical order.
#[must_use]
pub fn list_node_sets(store: &HypergraphStore) -> Vec<NodeSetSummary> {
    let mut rows = Vec::new();
    for node in store.nodes() {
        if node.status == NodeStatus::Active
            && is_node_set_anchor(node)
            && let Some(name) = node.extra_frontmatter.get("nodeset")
        {
            let count = nodes_in_set(store, name).len();
            rows.push(NodeSetSummary {
                name: name.clone(),
                anchor_id: node.id,
                member_count: count,
            });
        }
    }
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    rows
}

/// Evaluates whether `node_id` satisfies a `NodeSet` filter `(sets, mode)`.
#[must_use]
pub fn matches_node_set_filter(
    store: &HypergraphStore,
    node_id: NodeId,
    sets: &[String],
    mode: NodeSetMatchMode,
) -> bool {
    if sets.is_empty() {
        return true;
    }
    let canon_sets: Vec<String> = sets
        .iter()
        .map(|s| canonicalize_node_set_name(s))
        .filter(|s| !s.is_empty())
        .collect();
    if canon_sets.is_empty() {
        return true;
    }
    let member_sets: BTreeSet<String> = node_sets_of(store, node_id).into_iter().collect();
    match mode {
        NodeSetMatchMode::Any => canon_sets.iter().any(|s| member_sets.contains(s)),
        NodeSetMatchMode::All => canon_sets.iter().all(|s| member_sets.contains(s)),
        NodeSetMatchMode::Exclude => canon_sets.iter().all(|s| !member_sets.contains(s)),
    }
}

// =============================================================================
// `Cognee`-Style Typed `DataPoint` Ingestion with Field-Selective `index_fields`
// =============================================================================

/// Typed structured record (`Cognee` `DataPoint`) declaring which fields enter lexical/trigram
/// search (`index_fields`) while keeping all structured metadata stored losslessly on the node.
#[derive(Debug, Clone)]
pub struct DataPointDraft {
    /// Domain schema type name (e.g., `"Incident"`, `"ApiContract"`, `"CodingRule"`).
    pub type_name: String,
    /// Human-readable title for the data point.
    pub title: String,
    /// Arbitrary structured key-value fields stored losslessly in `extra_frontmatter`.
    pub fields: BTreeMap<String, String>,
    /// Whitelist of `fields` keys indexed into BM25+ & character trigrams.
    /// Non-whitelisted keys (e.g., `trace_id`, `raw_uuid`) stay queryable via `MetadataFilter`
    /// without diluting semantic/lexical search!
    pub index_fields: Vec<String>,
    /// Materialized `NodeSet`s to attach via `EdgeKind::BelongsToSet`.
    pub node_sets: Vec<String>,
    /// Additional semantic tags.
    pub tags: Vec<String>,
    /// Optional project scope isolation.
    pub project_scope: Option<String>,
    /// Source trust tier.
    pub trust: SourceTrust,
    /// Self-reported confidence in `(0, 1]`.
    pub confidence: f64,
}

impl DataPointDraft {
    /// Creates a new `DataPointDraft` with sensible defaults.
    #[must_use]
    pub fn new(type_name: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            title: title.into(),
            fields: BTreeMap::new(),
            index_fields: Vec::new(),
            node_sets: Vec::new(),
            tags: Vec::new(),
            project_scope: None,
            trust: SourceTrust::CuratedWiki,
            confidence: 0.90,
        }
    }
}

/// Retains a typed `DataPoint` with field-selective `index_fields` and attaches it to
/// materialized `NodeSet`s via `EdgeKind::BelongsToSet`.
pub fn retain_data_point(
    store: &mut HypergraphStore,
    dp: DataPointDraft,
    now: Timestamp,
) -> Result<(RetainOutcome, usize)> {
    let type_clean = dp.type_name.trim();
    if type_clean.is_empty() || dp.title.trim().is_empty() {
        return Err(WikiError::InvalidInput(
            "DataPoint requires non-empty type_name and title".to_string(),
        ));
    }
    let mut extra = dp.fields.clone();
    extra.insert("datapoint_type".to_string(), type_clean.to_string());

    let mut body = format!("# {} ({type_clean})\n\n", dp.title.trim());
    for (k, v) in &dp.fields {
        let _ = writeln!(body, "- **{k}:** {v}");
    }

    let digest_src: Vec<String> = if dp.index_fields.is_empty() {
        dp.fields
            .iter()
            .take(3)
            .map(|(k, v)| format!("{k}={v}"))
            .collect()
    } else {
        dp.index_fields
            .iter()
            .filter_map(|k| dp.fields.get(k).map(|v| format!("{k}: {v}")))
            .collect()
    };
    let digest: String = digest_src.join(" | ").chars().take(240).collect();

    let mut tags = dp.tags;
    tags.push(format!("dp:{}", type_clean.to_ascii_lowercase()));
    tags.sort();
    tags.dedup();

    let mut draft = NodeDraft::new(NodeKind::Fact, dp.title.trim(), body, now)
        .with_digest(digest)
        .with_tags(tags)
        .with_extra_frontmatter(extra)
        .with_index_fields(dp.index_fields)
        .with_trust(dp.trust, dp.confidence);
    if let Some(proj) = dp.project_scope {
        draft = draft.with_project_scope(proj);
    }

    let outcome = retain_node(store, draft)?;
    let sets_linked = if dp.node_sets.is_empty() {
        0
    } else {
        add_to_node_sets(store, outcome.node_id, &dp.node_sets, now)?
    };
    Ok((outcome, sets_linked))
}

// =============================================================================
// `Cognee` `memify` / `improve()` Graph Enrichment & CodingRules Distillation
// =============================================================================

/// Configuration for [`run_memify_enrichment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemifyConfig {
    /// Minimum identical/recurring failure error observations before distilling a `CodingRule`.
    pub min_error_occurrences: usize,
    /// `CoAccessed` edges with `feedback_weight < prune_below_feedback` are closed as stale.
    pub prune_below_feedback: f64,
    /// Maximum new coding rules synthesized per `memify` pass.
    pub max_new_rules: usize,
}

impl Default for MemifyConfig {
    fn default() -> Self {
        Self {
            min_error_occurrences: 2,
            prune_below_feedback: 0.40,
            max_new_rules: 8,
        }
    }
}

/// Summary report returned by [`run_memify_enrichment`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemifyReport {
    /// New `CodingRule` nodes distilled into the `"coding_rules"` `NodeSet`.
    pub coding_rules_distilled: Vec<NodeId>,
    /// Existing rule/invariant nodes attached to the `"coding_rules"` `NodeSet`.
    pub rules_linked_to_set: usize,
    /// Low-feedback `CoAccessed` edges closed as dead trails.
    pub weak_edges_pruned: usize,
    /// High-feedback paths whose belief was gently strengthened.
    pub strong_edges_reinforced: usize,
    /// Human-readable Markdown summary.
    pub rendered: String,
}

/// Runs `Cognee`-style post-ingestion `memify` / `improve()` enrichment on an existing hypergraph:
/// 1. Distills recurring failure `error_note`s from recorded episodes into deduplicated
///    `CodingRule` `Fact` nodes materialized in the `"coding_rules"` `NodeSet`.
/// 2. Links existing `DOX` / hard-invariant `immutable` nodes into `"coding_rules"`.
/// 3. Prunes dead low-feedback `CoAccessed` edges (`feedback_weight < cfg.prune_below_feedback`)
///    while gently boosting consistently helpful high-feedback edges.
pub fn run_memify_enrichment(
    store: &mut HypergraphStore,
    cfg: &MemifyConfig,
    now: Timestamp,
) -> Result<MemifyReport> {
    let mut report = MemifyReport::default();

    // 1. Mine recurring failure notes from episode history!
    let mut err_counts: BTreeMap<String, (String, usize, BTreeSet<NodeId>)> = BTreeMap::new();
    for ep in store.episodes() {
        if ep.outcome != EpisodeOutcome::Success
            && let Some(ref note) = ep.error_note
        {
            let trimmed = note.trim();
            if trimmed.len() >= 8 {
                let key = trimmed.to_ascii_lowercase();
                let entry = err_counts
                    .entry(key)
                    .or_insert_with(|| (trimmed.to_string(), 0, BTreeSet::new()));
                entry.1 += 1;
                entry.2.extend(ep.invoked_procedures.iter().copied());
            }
        }
    }

    let existing_rule_keys: BTreeSet<String> = nodes_in_set(store, "coding_rules")
        .into_iter()
        .filter_map(|nid| {
            store
                .node(nid)
                .and_then(|n| n.extra_frontmatter.get("rule_fingerprint").cloned())
        })
        .collect();

    let mut ranked_errs: Vec<(String, String, usize, BTreeSet<NodeId>)> = err_counts
        .into_iter()
        .filter(|(k, (_, cnt, _))| {
            *cnt >= cfg.min_error_occurrences.max(1) && !existing_rule_keys.contains(k)
        })
        .map(|(k, (orig, cnt, procs))| (k, orig, cnt, procs))
        .collect();
    ranked_errs.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    for (fp, orig_note, count, procs) in ranked_errs.into_iter().take(cfg.max_new_rules) {
        let mut dp = DataPointDraft::new(
            "CodingRule",
            format!(
                "Coding Rule: {}",
                orig_note.chars().take(64).collect::<String>()
            ),
        );
        dp.fields.insert("rule".to_string(), orig_note.clone());
        dp.fields
            .insert("observed_failures".to_string(), count.to_string());
        dp.fields.insert("rule_fingerprint".to_string(), fp);
        dp.index_fields = vec!["rule".to_string()];
        dp.node_sets = vec!["coding_rules".to_string()];
        dp.tags = vec!["coding-rule".to_string(), "memify".to_string()];
        dp.trust = SourceTrust::VerifiedTest;
        dp.confidence = 0.88;

        let (outcome, linked) = retain_data_point(store, dp, now)?;
        let rule_id = outcome.node_id;
        report.coding_rules_distilled.push(rule_id);
        report.rules_linked_to_set += linked;

        for proc_id in procs {
            if store.node(proc_id).is_some() {
                let _ = store.add_hyperedge(
                    EdgeKind::Supports,
                    "memify_rule_guards_skill",
                    vec![
                        Participant::new(rule_id, ParticipantRole::Subject),
                        Participant::new(proc_id, ParticipantRole::Procedure),
                    ],
                    1.15,
                    Opinion::from_source(SourceTrust::VerifiedTest, 0.88),
                    BiTemporal::new(now, now),
                );
            }
        }
    }

    // 2. Link existing immutable / DOX constraint facts into `coding_rules`.
    let candidate_invariants: Vec<NodeId> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && !is_node_set_anchor(n)
                && (n.immutable
                    || n.tags
                        .iter()
                        .any(|t| t == "dox-contract" || t == "coding-rule"))
        })
        .map(|n| n.id)
        .collect();
    for nid in candidate_invariants {
        report.rules_linked_to_set +=
            add_to_node_sets(store, nid, &["coding_rules".to_string()], now)?;
    }

    // 3. Prune dead low-feedback `CoAccessed` trails & gently reinforce proven strong paths.
    let edge_ids: Vec<_> = store.edges().map(|e| e.id).collect();
    for eid in edge_ids {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.temporal.valid_to.is_some() {
            continue;
        }
        if edge.kind == EdgeKind::CoAccessed && edge.feedback_weight < cfg.prune_below_feedback {
            if let Some(em) = store.edge_mut(eid) {
                em.temporal.close_valid(now);
            }
            report.weak_edges_pruned += 1;
        } else if edge.feedback_weight >= 1.55 {
            if let Some(em) = store.edge_mut(eid) {
                em.base_weight = (em.base_weight * 1.05).min(2.5);
            }
            report.strong_edges_reinforced += 1;
        }
    }

    let mut md = String::from("# Cognee `memify` / `improve()` Enrichment Report\n\n");
    let _ = writeln!(
        md,
        "- **Coding Rules Distilled:** {} | **Linked to `coding_rules` Set:** {} | **Weak Edges Pruned:** {} | **Strong Paths Reinforced:** {}",
        report.coding_rules_distilled.len(),
        report.rules_linked_to_set,
        report.weak_edges_pruned,
        report.strong_edges_reinforced
    );
    report.rendered = md;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evolve::{EpisodeFeedback, record_episode_feedback};
    use crate::retrieval::{QueryRequest, RetrievalEngine};

    #[test]
    fn materialized_nodesets_datapoint_index_fields_and_memify_work_end_to_end() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);

        // 1. Typed `DataPoint` with field-selective `index_fields`: `raw_uuid` MUST NOT match lexical search!
        let mut dp = DataPointDraft::new("Incident", "Shard Failover Policy");
        dp.fields.insert(
            "symptom".to_string(),
            "quorum stall during primary election".to_string(),
        );
        dp.fields.insert(
            "resolution".to_string(),
            "drain leader lease and promote warm replica".to_string(),
        );
        dp.fields.insert(
            "raw_uuid".to_string(),
            "zxq99182-invisible-noise-token".to_string(),
        );
        dp.index_fields = vec!["symptom".to_string(), "resolution".to_string()];
        dp.node_sets = vec!["payments".to_string(), "prod".to_string()];
        let (out1, linked1) = retain_data_point(&mut store, dp, now).expect("dp1");
        assert_eq!(linked1, 2);

        let mut dp2 = DataPointDraft::new("Incident", "Staging Cache Reset");
        dp2.fields.insert(
            "symptom".to_string(),
            "quorum stall in staging sandbox".to_string(),
        );
        dp2.index_fields = vec!["symptom".to_string()];
        dp2.node_sets = vec!["payments".to_string(), "staging".to_string()];
        let (out2, _) = retain_data_point(&mut store, dp2, Timestamp(105)).expect("dp2");

        let mut engine = RetrievalEngine::default();
        // Indexed field `symptom` matches cleanly!
        let hits = engine.search(
            &store,
            &QueryRequest::current("quorum stall leader lease", Timestamp(110)),
        );
        assert!(hits.ranked.iter().any(|h| h.node_id == out1.node_id));

        // Non-indexed `raw_uuid` field MUST NOT pollute lexical search!
        let noise_hits = engine.search(
            &store,
            &QueryRequest::current("zxq99182 invisible noise token", Timestamp(110)),
        );
        assert!(
            !noise_hits.ranked.iter().any(|h| h.node_id == out1.node_id),
            "non-indexed DataPoint field must not pollute BM25+"
        );

        // Materialized `NodeSet` intersection (`payments` AND `prod`) returns ONLY `out1`!
        let scoped = engine.search(
            &store,
            &QueryRequest::current("quorum stall", Timestamp(110)).with_node_sets(
                vec!["payments".to_string(), "prod".to_string()],
                NodeSetMatchMode::All,
            ),
        );
        assert!(scoped.ranked.iter().any(|h| h.node_id == out1.node_id));
        assert!(!scoped.ranked.iter().any(|h| h.node_id == out2.node_id));

        // 2. `memify` distills recurring episode errors into `coding_rules` `NodeSet`!
        for t in [120, 130] {
            let _ = record_episode_feedback(
                &mut store,
                EpisodeFeedback {
                    timestamp: Timestamp(t),
                    query: "run build".to_string(),
                    context_tags: vec!["rust".to_string()],
                    retrieved_nodes: vec![out1.node_id],
                    useful_nodes: Vec::new(),
                    action_sequence: vec!["cargo test".to_string()],
                    invoked_procedures: Vec::new(),
                    outcome: EpisodeOutcome::Failure,
                    efficiency: 0.3,
                    error_note: Some(
                        "Always run forge instead of cargo in this workspace".to_string(),
                    ),
                    failure_context_nodes: Vec::new(),
                },
            )
            .expect("fb");
        }
        let mrep = run_memify_enrichment(&mut store, &MemifyConfig::default(), Timestamp(150))
            .expect("memify");
        assert_eq!(mrep.coding_rules_distilled.len(), 1);
        assert!(nodes_in_set(&store, "coding_rules").contains(&mrep.coding_rules_distilled[0]));
    }
}
