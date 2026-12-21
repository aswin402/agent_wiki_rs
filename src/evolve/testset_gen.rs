//! Zero-LLM Knowledge-Graph Synthetic Eval Testset Generator (`vibrantlabsai/ragas`-inspired).
//!
//! Automatically synthesizes an executable `wiki_eval.json` regression suite directly from the
//! live hypergraph — covering single-hop specific lookups, multi-hop graph/overlap-bridge
//! reasoning, community-level macro abstract synthesis, and calibrated out-of-domain
//! counterfactual abstention probes, with zero LLM calls and zero domain hardcoding.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::evolve::eval_harness::EvalCase;
use crate::evolve::ragas_metrics::extract_atomic_claims;
use crate::graph::{CommunityConfig, HypergraphStore, build_attributed_community_hierarchy};
use crate::io::json::JsonValue;
use crate::model::{Node, NodeId, NodeKind, NodeStatus, Timestamp};
use crate::retrieval::tokenizer::tokenize;

/// Archetype of a synthesized evaluation case (mirrors `Ragas` query synthesizers + abstention).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SyntheticQueryKind {
    /// Focused lookup targeting one concrete active knowledge node and its key entities/claims.
    SingleHopSpecific,
    /// Two- or three-hop relational query spanning an explicit hyperedge or `OverlapScoreBuilder` bridge.
    MultiHopSpecific,
    /// High-level thematic/architectural synthesis query derived from a `CommunityReport`.
    MultiHopAbstract,
    /// Calibrated counterfactual / out-of-domain probe guaranteed to have zero corpus overlap (`expect_abstain = true`).
    CounterfactualAbstain,
}

impl std::fmt::Display for SyntheticQueryKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SingleHopSpecific => f.write_str("single_hop_specific"),
            Self::MultiHopSpecific => f.write_str("multi_hop_specific"),
            Self::MultiHopAbstract => f.write_str("multi_hop_abstract"),
            Self::CounterfactualAbstain => f.write_str("counterfactual_abstain"),
        }
    }
}

/// Configuration for [`generate_eval_testset`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TestsetGenConfig {
    /// Maximum total synthetic cases generated (default `16`).
    pub max_cases: usize,
    /// Minimum Jaccard overlap over top-IDF terms to emit an [`OverlapBridge`] (default `0.20`).
    pub min_overlap_jaccard: f64,
    /// Whether to synthesize `MultiHopAbstract` cases from attributed communities (default `true`).
    pub include_abstract: bool,
    /// Whether to include `CounterfactualAbstain` out-of-domain probes (default `true`).
    pub include_counterfactual: bool,
    /// Default `top_k` embedded into generated [`EvalCase`]s (default `5`).
    pub top_k: usize,
}

impl Default for TestsetGenConfig {
    fn default() -> Self {
        Self {
            max_cases: 16,
            min_overlap_jaccard: 0.20,
            include_abstract: true,
            include_counterfactual: true,
            top_k: 5,
        }
    }
}

/// Semantic bridge discovered by [`build_overlap_bridges`] (`Ragas` `OverlapScoreBuilder` /
/// `JaccardSimilarityBuilder`).
#[derive(Debug, Clone, PartialEq)]
pub struct OverlapBridge {
    /// First node ID (canonical `a < b`).
    pub a: NodeId,
    /// Second node ID.
    pub b: NodeId,
    /// Jaccard similarity over the pair's top-IDF distinctive token sets in `[0.0, 1.0]`.
    pub jaccard: f64,
    /// Distinctive shared terms bridging `a` and `b`.
    pub shared_terms: Vec<String>,
}

/// Single synthetic evaluation test case grounded in hypergraph nodes & witness paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticEvalCase {
    /// Deterministic case identifier (e.g. `"syn_single_1"`).
    pub id: String,
    /// Query archetype.
    pub kind: SyntheticQueryKind,
    /// Synthesized natural-language evaluation query.
    pub query: String,
    /// Extractive gold reference answer derived directly from the grounded nodes.
    pub reference_answer: String,
    /// Ground-truth relevant node IDs expected in the retrieval set.
    pub expected_nodes: Vec<NodeId>,
    /// Ground-truth `must_include` assertions for [`crate::evolve::run_eval_suite`].
    pub expected_terms: Vec<String>,
    /// Whether the retrieval engine must abstain (`true` for `CounterfactualAbstain`).
    pub expect_abstain: bool,
    /// Effective reasoning hop count (`0` = abstain, `1` = single-hop, `2+` = multi-hop).
    pub hop_count: usize,
    /// Witness node path in the hypergraph supporting this question.
    pub witness_path: Vec<NodeId>,
    /// Optional project scope inherited when all witness nodes share one scope.
    pub project_scope: Option<String>,
}

impl SyntheticEvalCase {
    /// Converts this synthetic case directly into an executable declarative [`EvalCase`].
    #[must_use]
    pub fn to_eval_case(&self, top_k: usize) -> EvalCase {
        EvalCase {
            name: format!("[{}] {}", self.kind, self.id),
            query: self.query.clone(),
            project_scope: self.project_scope.clone(),
            tags: Vec::new(),
            top_k: top_k.max(1),
            must_include: self.expected_terms.clone(),
            must_exclude: Vec::new(),
            expect_abstain: Some(self.expect_abstain),
        }
    }
}

/// Complete synthetic evaluation suite produced by [`generate_eval_testset`].
#[derive(Debug, Clone, Default)]
pub struct GeneratedTestset {
    /// Synthesized cases across all requested archetypes.
    pub cases: Vec<SyntheticEvalCase>,
    /// Total cross-node semantic bridges discovered via [`build_overlap_bridges`].
    pub overlap_bridges_discovered: usize,
    /// Count of `SingleHopSpecific` cases.
    pub single_hop_count: usize,
    /// Count of `MultiHopSpecific` cases.
    pub multi_hop_specific_count: usize,
    /// Count of `MultiHopAbstract` cases.
    pub multi_hop_abstract_count: usize,
    /// Count of `CounterfactualAbstain` cases.
    pub counterfactual_count: usize,
}

impl GeneratedTestset {
    /// Exports every synthetic case as an executable [`EvalCase`] ready for [`crate::evolve::run_eval_suite`].
    #[must_use]
    pub fn to_eval_cases(&self, top_k: usize) -> Vec<EvalCase> {
        self.cases.iter().map(|c| c.to_eval_case(top_k)).collect()
    }

    /// Serializes the testset to a deterministic `wiki_eval.json` document compatible with
    /// [`crate::evolve::parse_eval_suite_json`].
    #[must_use]
    pub fn to_json_string(&self, top_k: usize) -> String {
        let cases_json: Vec<JsonValue> = self
            .cases
            .iter()
            .map(|c| {
                let mut entries: Vec<(&str, JsonValue)> = vec![
                    ("name", JsonValue::String(format!("[{}] {}", c.kind, c.id))),
                    ("kind", JsonValue::String(c.kind.to_string())),
                    ("query", JsonValue::String(c.query.clone())),
                    (
                        "reference_answer",
                        JsonValue::String(c.reference_answer.clone()),
                    ),
                    ("top_k", JsonValue::Number(top_k.max(1) as f64)),
                    ("hop_count", JsonValue::Number(c.hop_count as f64)),
                    ("expect_abstain", JsonValue::Bool(c.expect_abstain)),
                    (
                        "must_include",
                        JsonValue::Array(
                            c.expected_terms
                                .iter()
                                .map(|t| JsonValue::String(t.clone()))
                                .collect(),
                        ),
                    ),
                    ("must_exclude", JsonValue::Array(Vec::new())),
                    (
                        "expected_nodes",
                        JsonValue::Array(
                            c.expected_nodes
                                .iter()
                                .map(|id| JsonValue::String(id.to_string()))
                                .collect(),
                        ),
                    ),
                    (
                        "witness_path",
                        JsonValue::Array(
                            c.witness_path
                                .iter()
                                .map(|id| JsonValue::String(id.to_string()))
                                .collect(),
                        ),
                    ),
                ];
                if let Some(ref scope) = c.project_scope {
                    entries.push(("project_scope", JsonValue::String(scope.clone())));
                }
                JsonValue::object(entries)
            })
            .collect();

        let root = JsonValue::object(vec![
            (
                "overlap_bridges_discovered",
                JsonValue::Number(self.overlap_bridges_discovered as f64),
            ),
            (
                "single_hop_count",
                JsonValue::Number(self.single_hop_count as f64),
            ),
            (
                "multi_hop_specific_count",
                JsonValue::Number(self.multi_hop_specific_count as f64),
            ),
            (
                "multi_hop_abstract_count",
                JsonValue::Number(self.multi_hop_abstract_count as f64),
            ),
            (
                "counterfactual_count",
                JsonValue::Number(self.counterfactual_count as f64),
            ),
            ("cases", JsonValue::Array(cases_json)),
        ]);
        root.to_json_string()
    }

    /// Renders a human-readable Markdown preview of the synthesized evaluation suite.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "# Synthetic Knowledge-Graph Eval Testset\n\n\
             - **Total Cases:** {} (SingleHop={}, MultiHopSpecific={}, MultiHopAbstract={}, Counterfactual={})\n\
             - **OverlapScoreBuilder Bridges Discovered:** {}\n\n",
            self.cases.len(),
            self.single_hop_count,
            self.multi_hop_specific_count,
            self.multi_hop_abstract_count,
            self.counterfactual_count,
            self.overlap_bridges_discovered
        );
        for c in &self.cases {
            let _ = writeln!(
                out,
                "- **{}** [`{}` | hops={} | abstain={}]: {}",
                c.id, c.kind, c.hop_count, c.expect_abstain, c.query
            );
            if !c.expected_terms.is_empty() {
                let _ = writeln!(out, "  - `must_include`: {:?}", c.expected_terms);
            }
        }
        out
    }
}

/// Discovers semantic bridges between active nodes sharing high-IDF concepts (`Ragas`
/// `OverlapScoreBuilder` / `JaccardSimilarityBuilder`).
#[must_use]
pub fn build_overlap_bridges(
    store: &HypergraphStore,
    now: Timestamp,
    min_jaccard: f64,
) -> Vec<OverlapBridge> {
    const MAX_CANDIDATES: usize = 256;
    const TOP_IDF_TERMS: usize = 12;

    let active = collect_eligible_nodes(store, now, MAX_CANDIDATES);
    if active.len() < 2 {
        return Vec::new();
    }

    let idf = compute_corpus_idf(&active);
    let max_df_cutoff = ((active.len() as f64) * 0.55).ceil() as usize;
    let mut df_counts: BTreeMap<String, usize> = BTreeMap::new();
    for node in &active {
        let uniq: BTreeSet<String> = node_tokens(node).into_iter().collect();
        for tok in uniq {
            *df_counts.entry(tok).or_insert(0) += 1;
        }
    }

    let node_term_sets: Vec<(NodeId, Option<&str>, BTreeSet<String>)> = active
        .iter()
        .map(|node| {
            let mut scored: Vec<(String, f64)> = node_tokens(node)
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .filter(|t| {
                    t.len() >= 3
                        && (active.len() < 6
                            || df_counts.get(t).copied().unwrap_or(0) <= max_df_cutoff)
                })
                .map(|t| {
                    let w = idf.get(&t).copied().unwrap_or(1.0);
                    (t, w)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_set: BTreeSet<String> = scored
                .into_iter()
                .take(TOP_IDF_TERMS)
                .map(|(t, _)| t)
                .collect();
            (node.id, node.project_scope.as_deref(), top_set)
        })
        .collect();

    let mut bridges = Vec::new();
    for i in 0..node_term_sets.len() {
        let (id_a, scope_a, set_a) = &node_term_sets[i];
        if set_a.len() < 2 {
            continue;
        }
        for (id_b, scope_b, set_b) in node_term_sets.iter().skip(i + 1) {
            if set_b.len() < 2 || scope_a != scope_b {
                continue;
            }
            let shared: Vec<String> = set_a.intersection(set_b).cloned().collect();
            if shared.len() < 2 {
                continue;
            }
            let union_len = set_a.len() + set_b.len() - shared.len();
            if union_len == 0 {
                continue;
            }
            let jaccard = shared.len() as f64 / union_len as f64;
            if jaccard >= min_jaccard && jaccard < 0.92 {
                let (lo, hi) = if id_a <= id_b {
                    (*id_a, *id_b)
                } else {
                    (*id_b, *id_a)
                };
                bridges.push(OverlapBridge {
                    a: lo,
                    b: hi,
                    jaccard,
                    shared_terms: shared,
                });
            }
        }
    }

    bridges.sort_by(|x, y| {
        y.jaccard
            .total_cmp(&x.jaccard)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
    });
    bridges
}

/// Synthesizes a multi-category evaluation suite directly from `store` without any LLM calls.
#[must_use]
pub fn generate_eval_testset(
    store: &HypergraphStore,
    now: Timestamp,
    cfg: TestsetGenConfig,
) -> GeneratedTestset {
    let target_total = cfg.max_cases.max(1);
    let active = collect_eligible_nodes(store, now, 256);
    if active.is_empty() {
        return GeneratedTestset::default();
    }

    let idf = compute_corpus_idf(&active);
    let bridges = build_overlap_bridges(store, now, cfg.min_overlap_jaccard);
    let overlap_bridges_discovered = bridges.len();

    // Allocate balanced quotas across the 4 query archetypes based on `max_cases`.
    let cf_quota = if cfg.include_counterfactual {
        (target_total / 5).clamp(1, 3)
    } else {
        0
    };
    let abs_quota = if cfg.include_abstract {
        (target_total / 4).clamp(1, 4)
    } else {
        0
    };
    let remaining = target_total.saturating_sub(cf_quota + abs_quota);
    let single_quota = remaining.div_ceil(2).max(1);
    let multi_quota = remaining
        .saturating_sub(single_quota)
        .max(usize::from(target_total >= 4));

    let mut cases = Vec::with_capacity(target_total);

    // 1. SingleHopSpecific cases: pick top-information-density distinct active nodes.
    // Deduplicate by tokenized title signature so numbered sibling nodes with identical
    // searchable stems never generate ambiguous near-duplicate queries.
    let mut single_hop_count = 0_usize;
    let mut used_single_sigs: BTreeSet<Vec<String>> = BTreeSet::new();
    for node in &active {
        if single_hop_count >= single_quota || cases.len() >= target_total {
            break;
        }
        let clean_title = node.title.trim();
        let title_sig = tokenize(clean_title);
        if clean_title.len() < 3 || title_sig.is_empty() || !used_single_sigs.insert(title_sig) {
            continue;
        }
        let top_kws = top_distinctive_terms(node, &idf, 3);
        let query = if top_kws.is_empty() {
            format!("What are the exact details for {clean_title}?")
        } else {
            format!(
                "What are the details of {clean_title} regarding {}?",
                top_kws.join(" and ")
            )
        };
        single_hop_count += 1;
        cases.push(SyntheticEvalCase {
            id: format!("syn_single_{single_hop_count}"),
            kind: SyntheticQueryKind::SingleHopSpecific,
            query,
            reference_answer: node_reference_excerpt(node),
            expected_nodes: vec![node.id],
            expected_terms: vec![clean_title.to_string()],
            expect_abstain: false,
            hop_count: 1,
            witness_path: vec![node.id],
            project_scope: node.project_scope.clone(),
        });
    }

    // 2. MultiHopSpecific cases: combine explicit hyperedge pairs AND OverlapScoreBuilder bridges!
    let mut multi_hop_specific_count = 0_usize;
    let mut used_pairs: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();

    // 2a. Candidate pairs from explicit hyperedges (1-hop & 2-hop).
    let mut multi_candidates: Vec<MultiHopCandidate> = Vec::new();
    for node in &active {
        for &eid in store.incident_edges(node.id) {
            let Some(edge) = store.edge(eid) else {
                continue;
            };
            if !edge.temporal.is_valid_at(now) {
                continue;
            }
            for part in &edge.participants {
                if part.node == node.id {
                    continue;
                }
                let Some(other) = store.node(part.node) else {
                    continue;
                };
                if !is_eligible_node(other, now) || node.project_scope != other.project_scope {
                    continue;
                }
                if node.title.eq_ignore_ascii_case(&other.title) {
                    continue;
                }
                let pair = if node.id <= other.id {
                    (node.id, other.id)
                } else {
                    (other.id, node.id)
                };
                if used_pairs.insert(pair) {
                    let bridge_terms = if edge.label.trim().is_empty() {
                        Vec::new()
                    } else {
                        vec![edge.label.clone()]
                    };
                    multi_candidates.push(MultiHopCandidate {
                        id_a: pair.0,
                        id_b: pair.1,
                        path: vec![pair.0, pair.1],
                        bridge_terms,
                        score: edge.base_weight + 1.0,
                    });
                }
            }
        }
    }

    // 2b. Candidate pairs from OverlapScoreBuilder bridges!
    for br in &bridges {
        if used_pairs.insert((br.a, br.b)) {
            multi_candidates.push(MultiHopCandidate {
                id_a: br.a,
                id_b: br.b,
                path: vec![br.a, br.b],
                bridge_terms: br.shared_terms.iter().take(2).cloned().collect(),
                score: br.jaccard + 0.5,
            });
        }
    }

    multi_candidates.sort_by(|x, y| {
        y.score
            .total_cmp(&x.score)
            .then_with(|| x.id_a.cmp(&y.id_a))
            .then_with(|| x.id_b.cmp(&y.id_b))
    });

    for cand in multi_candidates {
        let MultiHopCandidate {
            id_a,
            id_b,
            path,
            bridge_terms,
            ..
        } = cand;
        if multi_hop_specific_count >= multi_quota || cases.len() >= target_total {
            break;
        }
        let (Some(na), Some(nb)) = (store.node(id_a), store.node(id_b)) else {
            continue;
        };
        let ta = na.title.trim();
        let tb = nb.title.trim();
        let sig_a = tokenize(ta);
        let sig_b = tokenize(tb);
        if ta.len() < 3 || tb.len() < 3 || sig_a.is_empty() || sig_b.is_empty() || sig_a == sig_b {
            continue;
        }
        let query = if bridge_terms.is_empty() {
            format!("How do {ta} and {tb} interact or relate?")
        } else {
            format!(
                "How do {ta} and {tb} connect through {}?",
                bridge_terms.join(" and ")
            )
        };
        let reference = format!(
            "{} {}",
            node_reference_excerpt(na),
            node_reference_excerpt(nb)
        );
        multi_hop_specific_count += 1;
        cases.push(SyntheticEvalCase {
            id: format!("syn_multihop_{multi_hop_specific_count}"),
            kind: SyntheticQueryKind::MultiHopSpecific,
            query,
            reference_answer: reference,
            expected_nodes: vec![id_a, id_b],
            expected_terms: vec![ta.to_string(), tb.to_string()],
            expect_abstain: false,
            hop_count: path.len().max(2),
            witness_path: path,
            project_scope: na.project_scope.clone(),
        });
    }

    // 3. MultiHopAbstract cases: derived from Level-1 (or Level-0) attributed communities!
    let mut multi_hop_abstract_count = 0_usize;
    if abs_quota > 0 && cases.len() < target_total {
        let hierarchy =
            build_attributed_community_hierarchy(store, None, now, CommunityConfig::default());
        let mut community_reports = hierarchy.reports_at_level(1);
        if community_reports.is_empty() {
            community_reports = hierarchy.reports_at_level(0);
        }

        for rep in community_reports {
            if multi_hop_abstract_count >= abs_quota || cases.len() >= target_total {
                break;
            }
            let anchors: Vec<(NodeId, String)> = if rep.key_entities.is_empty() {
                let mut members: Vec<&Node> = rep
                    .member_ids
                    .iter()
                    .filter_map(|&mid| store.node(mid))
                    .filter(|n| is_eligible_node(n, now) && n.title.trim().len() >= 3)
                    .collect();
                members.sort_by(|a, b| {
                    node_richness(store, b)
                        .total_cmp(&node_richness(store, a))
                        .then_with(|| a.id.cmp(&b.id))
                });
                members
                    .into_iter()
                    .take(3)
                    .map(|n| (n.id, n.title.clone()))
                    .collect()
            } else {
                rep.key_entities.iter().take(3).cloned().collect()
            };
            if anchors.is_empty() {
                continue;
            }
            let kw_list: Vec<String> = rep.top_keywords.iter().take(4).cloned().collect();
            let (anchor_id, anchor_title) = &anchors[0];
            if anchor_title.trim().len() < 3 {
                continue;
            }
            let query = if kw_list.is_empty() {
                format!(
                    "Summarize the architecture and key principles of {} including {}.",
                    rep.title, anchor_title
                )
            } else {
                format!(
                    "Summarize the architecture and key themes across {} ({}) involving {}.",
                    rep.title,
                    kw_list.join(", "),
                    anchor_title
                )
            };
            let expected_nodes: Vec<NodeId> = anchors.iter().map(|(nid, _)| *nid).collect();
            let shared_scope = common_project_scope(store, &expected_nodes);
            multi_hop_abstract_count += 1;
            cases.push(SyntheticEvalCase {
                id: format!("syn_abstract_{multi_hop_abstract_count}"),
                kind: SyntheticQueryKind::MultiHopAbstract,
                query,
                reference_answer: rep.summary.clone(),
                expected_nodes,
                expected_terms: vec![anchor_title.clone()],
                expect_abstain: false,
                hop_count: 2,
                witness_path: vec![*anchor_id],
                project_scope: shared_scope,
            });
        }
    }

    // 4. CounterfactualAbstain cases: strictly zero-overlap synthetic probes verifying abstention!
    let mut counterfactual_count = 0_usize;
    if cf_quota > 0 && cases.len() < target_total {
        let corpus_vocab = collect_corpus_vocabulary(store);
        let probes = synthesize_zero_overlap_probes(&corpus_vocab, cf_quota);
        for probe in probes {
            if cases.len() >= target_total {
                break;
            }
            counterfactual_count += 1;
            cases.push(SyntheticEvalCase {
                id: format!("syn_abstain_{counterfactual_count}"),
                kind: SyntheticQueryKind::CounterfactualAbstain,
                query: probe,
                reference_answer: "Insufficient evidence in knowledge base; abstain.".to_string(),
                expected_nodes: Vec::new(),
                expected_terms: Vec::new(),
                expect_abstain: true,
                hop_count: 0,
                witness_path: Vec::new(),
                project_scope: None,
            });
        }
    }

    GeneratedTestset {
        cases,
        overlap_bridges_discovered,
        single_hop_count,
        multi_hop_specific_count,
        multi_hop_abstract_count,
        counterfactual_count,
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct MultiHopCandidate {
    id_a: NodeId,
    id_b: NodeId,
    path: Vec<NodeId>,
    bridge_terms: Vec<String>,
    score: f64,
}

fn is_eligible_node(node: &Node, now: Timestamp) -> bool {
    if node.status != NodeStatus::Active || node.is_expired_at(now) {
        return false;
    }
    if !node.temporal.is_valid_at(now) {
        return false;
    }
    !matches!(node.kind, NodeKind::Episode)
}

fn collect_eligible_nodes(store: &HypergraphStore, now: Timestamp, limit: usize) -> Vec<&Node> {
    let mut nodes: Vec<&Node> = store
        .nodes()
        .filter(|n| is_eligible_node(n, now) && !n.title.trim().is_empty())
        .collect();

    // Rank by information richness: degree + trust + non-trivial content length.
    nodes.sort_by(|a, b| {
        let score_a = node_richness(store, a);
        let score_b = node_richness(store, b);
        score_b.total_cmp(&score_a).then_with(|| a.id.cmp(&b.id))
    });
    nodes.truncate(limit);
    nodes
}

fn node_richness(store: &HypergraphStore, node: &Node) -> f64 {
    let deg = store.incident_edges(node.id).len() as f64;
    let body_len = node.content.full.len().min(600) as f64 / 200.0;
    let kind_bonus = match node.kind {
        NodeKind::Fact | NodeKind::Skill | NodeKind::WikiPage | NodeKind::Workflow => 1.2,
        NodeKind::Entity | NodeKind::RawSource => 0.9,
        NodeKind::Episode => 0.1,
    };
    deg * 0.7 + body_len + kind_bonus + node.opinion.projected_probability()
}

fn node_tokens(node: &Node) -> Vec<String> {
    let mut text = format!(
        "{} {} {}",
        node.title, node.content.digest, node.content.full
    );
    for tag in &node.tags {
        text.push(' ');
        text.push_str(tag);
    }
    tokenize(&text)
}

fn compute_corpus_idf(nodes: &[&Node]) -> BTreeMap<String, f64> {
    let mut df: BTreeMap<String, usize> = BTreeMap::new();
    for node in nodes {
        let uniq: BTreeSet<String> = node_tokens(node).into_iter().collect();
        for tok in uniq {
            *df.entry(tok).or_insert(0) += 1;
        }
    }
    let total = nodes.len() as f64;
    df.into_iter()
        .map(|(k, c)| (k, ((total + 1.0) / (c as f64 + 1.0)).ln() + 1.0))
        .collect()
}

fn top_distinctive_terms(node: &Node, idf: &BTreeMap<String, f64>, limit: usize) -> Vec<String> {
    let title_toks: BTreeSet<String> = tokenize(&node.title).into_iter().collect();
    let body_toks: BTreeSet<String> =
        tokenize(&format!("{} {}", node.content.digest, node.content.full))
            .into_iter()
            .collect();
    let mut ranked: Vec<(String, f64)> = body_toks
        .into_iter()
        .filter(|t| t.len() >= 4 && !title_toks.contains(t))
        .map(|t| {
            let w = idf.get(&t).copied().unwrap_or(1.0);
            (t, w)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(limit).map(|(t, _)| t).collect()
}

fn node_reference_excerpt(node: &Node) -> String {
    let digest = node.content.digest.trim();
    if !digest.is_empty() && digest.len() >= 15 {
        return digest.to_string();
    }
    let claims = extract_atomic_claims(&node.content.full);
    if let Some(first) = claims.first() {
        return format!("{first}.");
    }
    let full = node.content.full.trim();
    let preview: String = full.chars().take(200).collect();
    if preview.is_empty() {
        node.title.clone()
    } else {
        preview
    }
}

fn common_project_scope(store: &HypergraphStore, ids: &[NodeId]) -> Option<String> {
    let mut first: Option<&Option<String>> = None;
    for &id in ids {
        let Some(node) = store.node(id) else {
            continue;
        };
        match first {
            None => first = Some(&node.project_scope),
            Some(existing) => {
                if existing != &node.project_scope {
                    return None;
                }
            }
        }
    }
    first.and_then(Clone::clone)
}

fn collect_corpus_vocabulary(store: &HypergraphStore) -> BTreeSet<String> {
    let mut vocab = BTreeSet::new();
    for node in store.nodes() {
        vocab.extend(tokenize(&node.title));
        vocab.extend(tokenize(&node.content.digest));
        vocab.extend(tokenize(&node.content.full));
    }
    vocab
}

/// Generates `count` deterministic synthetic counterfactual queries guaranteed to share ZERO
/// tokens with `corpus_vocab` so `expect_abstain = true` is mathematically sound on any corpus.
fn synthesize_zero_overlap_probes(corpus_vocab: &BTreeSet<String>, count: usize) -> Vec<String> {
    const SYLLABLES_A: &[&str] = &[
        "zephyrium",
        "noctiluca",
        "quasarith",
        "velorix",
        "kalymnos",
        "tridactyl",
    ];
    const SYLLABLES_B: &[&str] = &[
        "cryovalve",
        "helioflux",
        "photolith",
        "barocline",
        "thermodisk",
        "pyroclast",
    ];

    const SYLLABLES_C: &[&str] = &[
        "monadix",
        "stratovex",
        "xenolith",
        "corundum",
        "pelagix",
        "isobaric",
    ];

    let mut out = Vec::with_capacity(count);
    let mut salt = 71_317_u64;
    let mut idx = 0_usize;
    while out.len() < count && idx < count * 8 + 16 {
        let sa = SYLLABLES_A[idx % SYLLABLES_A.len()];
        let sb = SYLLABLES_B[(idx / SYLLABLES_A.len() + idx) % SYLLABLES_B.len()];
        let sc = SYLLABLES_C[(idx + 2) % SYLLABLES_C.len()];
        salt = salt.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let code = 10_000 + (salt % 89_999);
        let tok_a = format!("{sa}{code}");
        let tok_b = format!("{sb}{}", code + 7);
        let tok_c = format!("{sc}{}", code + 13);
        // Use stopword-only question framing so every indexed token is strictly synthetic and
        // guaranteed to have zero overlap with any corpus (even when dogfooding this file).
        let candidate = format!("What is {tok_a} for {tok_b} with {tok_c}?");
        let toks = tokenize(&candidate);
        let overlap = toks.iter().any(|t| corpus_vocab.contains(t));
        if !overlap {
            out.push(candidate);
        }
        idx += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentWiki;
    use crate::evolve::{parse_eval_suite_json, run_eval_suite};
    use crate::model::{
        BiTemporal, EdgeKind, NodeDraft, Opinion, Participant, ParticipantRole, SourceTrust,
    };

    #[test]
    fn generates_all_four_synthetic_archetypes_and_executes_cleanly_in_eval_harness() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp(100);

        let n1 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "WalWriter Durability Frame",
                    "WalWriter appends CRC32C checksummed frames to disk before acknowledging commits.",
                    now,
                )
                .with_tags(["storage", "wal"])
                .with_trust(SourceTrust::HumanSpec, 0.95),
            )
            .expect("n1")
            .node_id;

        let n2 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "SnapshotCompactor Recovery",
                    "SnapshotCompactor replays CRC32C checksummed frames during crash recovery checkpoints.",
                    now,
                )
                .with_tags(["storage", "wal"])
                .with_trust(SourceTrust::HumanSpec, 0.95),
            )
            .expect("n2")
            .node_id;

        let n3 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    "WalRecovery Playbook",
                    "Verify CRC32C frame headers and SnapshotCompactor checkpoints before promoting replicas.",
                    now,
                )
                .with_tags(["storage", "wal"])
                .with_trust(SourceTrust::CuratedWiki, 0.92),
            )
            .expect("n3")
            .node_id;

        let _ = wiki.store.add_hyperedge(
            EdgeKind::FactRelation,
            "replays_frames_from".to_string(),
            vec![
                Participant::new(n2, ParticipantRole::Subject),
                Participant::new(n1, ParticipantRole::Object),
            ],
            1.2,
            Opinion::from_source(SourceTrust::HumanSpec, 0.95),
            BiTemporal::at(now),
        );
        let _ = wiki.store.add_hyperedge(
            EdgeKind::Supports,
            "audits_checkpoint".to_string(),
            vec![
                Participant::new(n3, ParticipantRole::Subject),
                Participant::new(n2, ParticipantRole::Object),
            ],
            1.1,
            Opinion::from_source(SourceTrust::CuratedWiki, 0.90),
            BiTemporal::at(now),
        );

        let generated =
            generate_eval_testset(&wiki.store, Timestamp(110), TestsetGenConfig::default());
        assert!(generated.overlap_bridges_discovered >= 1);
        assert!(generated.single_hop_count >= 1);
        assert!(generated.multi_hop_specific_count >= 1);
        assert!(generated.multi_hop_abstract_count >= 1);
        assert!(generated.counterfactual_count >= 1);

        // Round-trip through declarative `wiki_eval.json` parser AND execute live!
        let json = generated.to_json_string(5);
        let parsed = parse_eval_suite_json(&json).expect("parse generated eval json");
        assert_eq!(parsed.len(), generated.cases.len());

        let report = run_eval_suite(&mut wiki, &parsed, Timestamp(120));
        assert_eq!(
            report.failed,
            0,
            "synthetic eval suite had failures:\n{}",
            report.to_markdown()
        );
    }

    #[test]
    fn generates_and_passes_on_multi_community_15_node_graph() {
        const STORAGE_SPECS: [(&str, &str); 7] = [
            (
                "WalWriter Engine",
                "Appends CRC32C checksummed write-ahead log frames to durable storage.",
            ),
            (
                "WalReader Scanner",
                "Scans CRC32C write-ahead log segments sequentially during startup.",
            ),
            (
                "FrameChecksum Verifier",
                "Validates CRC32C frame checksums and rejects corrupted tail records.",
            ),
            (
                "SegmentRotator Policy",
                "Rotates write-ahead log segments once byte threshold triggers compaction.",
            ),
            (
                "SnapshotCompactor Worker",
                "Compacts write-ahead log segments into atomic v7 JSON snapshots.",
            ),
            (
                "RecoveryReplay Pipeline",
                "Replays write-ahead log segments into memory state after crash.",
            ),
            (
                "DurabilityFsync Barrier",
                "Flushes write-ahead log segments with fsync durability guarantees.",
            ),
        ];
        const AUTH_SPECS: [(&str, &str); 7] = [
            (
                "OAuthBroker Service",
                "Coordinates OAuth PKCE authorization flows and JWT session grants.",
            ),
            (
                "PkceVerifier Guard",
                "Validates OAuth PKCE code verifiers before issuing JWT tokens.",
            ),
            (
                "JwtSigner Authority",
                "Signs OAuth JWT session tokens with rotating Ed25519 keys.",
            ),
            (
                "KeyRotator Daemon",
                "Rotates OAuth JWT signing keys on scheduled security epochs.",
            ),
            (
                "SessionRevoker Index",
                "Invalidates compromised OAuth JWT sessions across edge gateways.",
            ),
            (
                "TokenIntrospect Endpoint",
                "Verifies OAuth JWT session claims and active scopes.",
            ),
            (
                "ScopePolicy Evaluator",
                "Enforces RBAC scopes on OAuth JWT session tokens.",
            ),
        ];
        let mut wiki = AgentWiki::new();
        let now = Timestamp(5_000);
        let mut sids = Vec::new();
        let mut aids = Vec::new();
        for (t, b) in STORAGE_SPECS {
            sids.push(
                wiki.retain(
                    NodeDraft::new(NodeKind::Fact, t, b, now)
                        .with_tags(["storage", "wal"])
                        .with_trust(SourceTrust::HumanSpec, 0.95),
                )
                .unwrap()
                .node_id,
            );
        }
        for (t, b) in AUTH_SPECS {
            aids.push(
                wiki.retain(
                    NodeDraft::new(NodeKind::Fact, t, b, now)
                        .with_tags(["auth", "oauth"])
                        .with_trust(SourceTrust::HumanSpec, 0.95),
                )
                .unwrap()
                .node_id,
            );
        }
        for w in sids.windows(2) {
            let _ = wiki.store.add_hyperedge(
                EdgeKind::FactRelation,
                "wal_chain".to_string(),
                vec![
                    Participant::new(w[0], ParticipantRole::Subject),
                    Participant::new(w[1], ParticipantRole::Object),
                ],
                1.4,
                Opinion::from_source(SourceTrust::HumanSpec, 0.95),
                BiTemporal::at(now),
            );
        }
        for w in aids.windows(2) {
            let _ = wiki.store.add_hyperedge(
                EdgeKind::FactRelation,
                "auth_chain".to_string(),
                vec![
                    Participant::new(w[0], ParticipantRole::Subject),
                    Participant::new(w[1], ParticipantRole::Object),
                ],
                1.4,
                Opinion::from_source(SourceTrust::HumanSpec, 0.95),
                BiTemporal::at(now),
            );
        }
        let generated =
            generate_eval_testset(&wiki.store, Timestamp(5_020), TestsetGenConfig::default());
        assert!(generated.overlap_bridges_discovered >= 1, "bridges=0");
        assert!(generated.single_hop_count >= 1, "single=0");
        assert!(generated.multi_hop_specific_count >= 1, "multihop=0");
        assert!(generated.multi_hop_abstract_count >= 1, "abstract=0");
        assert!(generated.counterfactual_count >= 1, "cf=0");
        let parsed = parse_eval_suite_json(&generated.to_json_string(5)).unwrap();
        let report = run_eval_suite(&mut wiki, &parsed, Timestamp(5_030));
        assert_eq!(report.failed, 0, "{}", report.to_markdown());
    }
}
