//! Temporal-Consistent Causal Chain Analyzer & Symbolic Anchoring
//! (`automataIA/graphrag-rs`-inspired, 100% pure-`std` safe Rust).
//!
//! Combines three formal mechanisms:
//! 1. **Multi-Hop Causal Chain Tracing:** Explores directed causal/dependency/supersession
//!    transitions across hyperedges up to `max_depth` with cycle prevention.
//! 2. **Allen-13 Temporal Consistency Verification:** Uses [`crate::model::BiTemporal::allen_relation`]
//!    on every hop `(cause -> effect)` to prove `t_cause <= t_effect` (`Before | Meets | Overlaps |
//!    Contains | FinishedBy`, plus `Starts | Equals` when `allow_simultaneous = true`) and
//!    **deterministically prunes anachronistic backwards-in-time hops** (`After | MetBy |
//!    OverlappedBy | During | Finishes | StartedBy`)!
//! 3. **Symbolic Anchoring:** Resolves abstract `WikiPage` / `Fact` concepts down to concrete
//!    grounded code symbols (`source_loc`), SQL tables (`SchemaReferences`), and external
//!    resources (`resource_uri`) within 1–2 hops.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::evolve::{DispositionProfile, verify_execution_receipt};
use crate::graph::HypergraphStore;
use crate::model::{
    AllenRelation, EdgeId, EdgeKind, Hyperedge, NodeId, NodeKind, NodeStatus, ParticipantRole,
    Timestamp,
};

/// Configuration for [`trace_causal_chains`].
#[derive(Debug, Clone, PartialEq)]
pub struct CausalChainConfig {
    /// Maximum causal hops per chain (default `5`).
    pub max_depth: usize,
    /// Maximum ranked causal chains returned (default `16`).
    pub max_chains: usize,
    /// When `true` (default), enforces Allen-13 temporal monotonicity on every hop and prunes
    /// anachronistic backwards-in-time paths.
    pub require_temporal_consistency: bool,
    /// When `true` (default), permits same-start simultaneous causal triggers (`Starts`/`Equals`).
    pub allow_simultaneous: bool,
    /// Minimum Subjective Logic projected edge belief required to traverse a hop (default `0.15`).
    pub min_edge_belief: f64,
    /// Optional `CARA` epistemic disposition filtering candidate nodes along causal chains.
    pub disposition: Option<DispositionProfile>,
    /// Reference timestamp for `CARA` evaluation & TTL checks.
    pub now: Timestamp,
}

impl Default for CausalChainConfig {
    fn default() -> Self {
        Self {
            max_depth: 5,
            max_chains: 16,
            require_temporal_consistency: true,
            allow_simultaneous: true,
            min_edge_belief: 0.15,
            disposition: None,
            now: Timestamp(0),
        }
    }
}

/// A single directed hop inside a traced [`CausalChain`].
#[derive(Debug, Clone, PartialEq)]
pub struct CausalHop {
    /// Upstream cause node.
    pub from: NodeId,
    /// Downstream effect node.
    pub to: NodeId,
    /// Backing hyperedge ID.
    pub edge_id: EdgeId,
    /// Typed hyperedge kind.
    pub edge_kind: EdgeKind,
    /// Human-readable hyperedge label.
    pub label: String,
    /// Exact canonical Allen-13 interval relation between `from.temporal` and `to.temporal`.
    pub allen_relation: AllenRelation,
    /// Whether this hop obeys temporal causality (`t_cause <= t_effect`).
    pub temporally_consistent: bool,
    /// Subjective Logic projected belief of the hop.
    pub belief: f64,
}

/// A concrete grounded symbol/asset anchoring an abstract concept (`graphrag-rs` Symbolic Anchoring).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SymbolicAnchor {
    /// Grounded node ID.
    pub node_id: NodeId,
    /// Canonical title of the symbol/table/resource.
    pub title: String,
    /// Concrete anchor string (`file:line`, `resource_uri`, or `table:<name>`).
    pub anchor: String,
    /// Hop distance from the queried abstract node (`0` = self-grounded, `1` = direct edge, `2` = 2-hop).
    pub hop_distance: usize,
}

/// A complete ranked multi-hop causal chain from `source_node` toward downstream effects.
#[derive(Debug, Clone, PartialEq)]
pub struct CausalChain {
    /// Ordered sequence of nodes `[n_0, n_1, ..., n_k]`.
    pub nodes: Vec<NodeId>,
    /// Directed hops linking consecutive nodes.
    pub hops: Vec<CausalHop>,
    /// Combined plausibility score in `(0, 1]` (geometric belief × temporal coherence × depth decay).
    pub total_score: f64,
    /// `true` iff every hop in this chain is Allen-13 temporally consistent.
    pub temporally_valid: bool,
    /// Concrete grounded code/schema/resource anchors attached to nodes in this chain.
    pub anchored_symbols: Vec<SymbolicAnchor>,
}

/// Structured output returned by [`trace_causal_chains`].
#[derive(Debug, Clone, PartialEq)]
pub struct CausalAnalysisReport {
    /// Starting cause node ID.
    pub source_node: NodeId,
    /// Optional target effect node ID (when tracing chains strictly between two nodes).
    pub target_node: Option<NodeId>,
    /// Ranked causal chains sorted by `total_score` descending.
    pub chains: Vec<CausalChain>,
    /// Count of backwards-in-time anachronistic hops rejected by the Allen-13 guard.
    pub pruned_anachronistic_hops: usize,
    /// Count of cyclic transitions pruned.
    pub pruned_cycles: usize,
    /// Grounded symbolic anchors for `source_node` and reached chain nodes.
    pub symbolic_anchors: Vec<SymbolicAnchor>,
}

/// Returns `true` if `rel` satisfies temporal causal monotonicity (`cause` did not start strictly
/// after `effect`!).
#[must_use]
pub const fn is_temporally_causal_relation(rel: AllenRelation, allow_simultaneous: bool) -> bool {
    match rel {
        AllenRelation::Before
        | AllenRelation::Meets
        | AllenRelation::Overlaps
        | AllenRelation::Contains
        | AllenRelation::FinishedBy => true,
        AllenRelation::Starts | AllenRelation::Equals => allow_simultaneous,
        AllenRelation::After
        | AllenRelation::MetBy
        | AllenRelation::OverlappedBy
        | AllenRelation::During
        | AllenRelation::Finishes
        | AllenRelation::StartedBy => false,
    }
}

/// Traces temporally consistent multi-hop causal chains starting at `source_node` (optionally
/// filtered to chains reaching `target_node`), verifying every hop with Allen-13 interval algebra
/// and attaching concrete [`SymbolicAnchor`]s.
#[must_use]
pub fn trace_causal_chains(
    store: &HypergraphStore,
    source_node: NodeId,
    target_node: Option<NodeId>,
    cfg: &CausalChainConfig,
) -> CausalAnalysisReport {
    let mut report = CausalAnalysisReport {
        source_node,
        target_node,
        chains: Vec::new(),
        pruned_anachronistic_hops: 0,
        pruned_cycles: 0,
        symbolic_anchors: Vec::new(),
    };
    let Some(src) = store.node(source_node) else {
        return report;
    };
    if src.status == NodeStatus::Archived {
        return report;
    }

    let max_depth = cfg.max_depth.clamp(1, 10);
    let max_chains = cfg.max_chains.clamp(1, 64);

    let mut visited = BTreeSet::from([source_node]);
    let mut path_nodes = vec![source_node];
    let mut path_hops: Vec<CausalHop> = Vec::new();
    let mut raw_chains: Vec<CausalChain> = Vec::new();

    dfs_causal(
        store,
        source_node,
        target_node,
        max_depth,
        cfg,
        &mut visited,
        &mut path_nodes,
        &mut path_hops,
        &mut raw_chains,
        &mut report.pruned_anachronistic_hops,
        &mut report.pruned_cycles,
    );

    // Deterministic sort: highest score first, shorter chains on ties, canonical NodeId order.
    raw_chains.sort_by(|a, b| {
        b.total_score
            .total_cmp(&a.total_score)
            .then_with(|| a.nodes.len().cmp(&b.nodes.len()))
            .then_with(|| a.nodes.cmp(&b.nodes))
    });
    raw_chains.truncate(max_chains);

    let mut all_chain_nodes = BTreeSet::from([source_node]);
    for chain in &mut raw_chains {
        for &nid in &chain.nodes {
            all_chain_nodes.insert(nid);
        }
        chain.anchored_symbols = find_symbolic_anchors(store, &chain.nodes, 2);
    }

    let anchor_seeds: Vec<NodeId> = all_chain_nodes.into_iter().collect();
    report.symbolic_anchors = find_symbolic_anchors(store, &anchor_seeds, 2);
    report.chains = raw_chains;
    report
}

/// **Symbolic Anchoring (`graphrag-rs`-inspired):** walks up to `max_hops` from abstract nodes
/// along grounding edges (`CodeDefines`, `CodeCalls`, `CodeImports`, `SchemaReferences`,
/// `Evidence`, `MentionsEntity`, `FactRelation`, `Supports`, `WikiLink`) to locate concrete
/// `source_loc`, `resource_uri`, or SQL table anchors.
#[must_use]
pub fn find_symbolic_anchors(
    store: &HypergraphStore,
    seed_nodes: &[NodeId],
    max_hops: usize,
) -> Vec<SymbolicAnchor> {
    let mut best_dist: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut queue: VecDeque<(NodeId, usize)> = VecDeque::new();
    for &nid in seed_nodes {
        if store.node(nid).is_some() && !best_dist.contains_key(&nid) {
            best_dist.insert(nid, 0);
            queue.push_back((nid, 0));
        }
    }

    let mut anchors: BTreeMap<NodeId, SymbolicAnchor> = BTreeMap::new();

    while let Some((curr, dist)) = queue.pop_front() {
        if let Some(node) = store.node(curr)
            && let Some(anchor_str) = extract_concrete_anchor(node)
        {
            anchors
                .entry(curr)
                .and_modify(|existing| {
                    if dist < existing.hop_distance {
                        existing.hop_distance = dist;
                    }
                })
                .or_insert(SymbolicAnchor {
                    node_id: curr,
                    title: node.title.clone(),
                    anchor: anchor_str,
                    hop_distance: dist,
                });
        }
        if dist >= max_hops {
            continue;
        }
        for &eid in store.incident_edges(curr) {
            let Some(edge) = store.edge(eid) else {
                continue;
            };
            if !matches!(
                edge.kind,
                EdgeKind::CodeDefines
                    | EdgeKind::CodeCalls
                    | EdgeKind::CodeImports
                    | EdgeKind::CodeExtends
                    | EdgeKind::SchemaReferences
                    | EdgeKind::Evidence
                    | EdgeKind::MentionsEntity
                    | EdgeKind::FactRelation
                    | EdgeKind::Supports
                    | EdgeKind::WikiLink
            ) {
                continue;
            }
            for p in &edge.participants {
                if p.node == curr {
                    continue;
                }
                if let std::collections::btree_map::Entry::Vacant(e) = best_dist.entry(p.node) {
                    e.insert(dist + 1);
                    queue.push_back((p.node, dist + 1));
                }
            }
        }
    }

    let mut out: Vec<SymbolicAnchor> = anchors.into_values().collect();
    out.sort_by(|a, b| {
        a.hop_distance
            .cmp(&b.hop_distance)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn dfs_causal(
    store: &HypergraphStore,
    curr: NodeId,
    target_node: Option<NodeId>,
    max_depth: usize,
    cfg: &CausalChainConfig,
    visited: &mut BTreeSet<NodeId>,
    path_nodes: &mut Vec<NodeId>,
    path_hops: &mut Vec<CausalHop>,
    out_chains: &mut Vec<CausalChain>,
    pruned_anachronistic: &mut usize,
    pruned_cycles: &mut usize,
) {
    if out_chains.len() >= 256 {
        return;
    }

    let reached_target = target_node.is_some_and(|t| t == curr && !path_hops.is_empty());
    if reached_target {
        out_chains.push(build_causal_chain(path_nodes, path_hops));
        return;
    }

    if path_hops.len() >= max_depth {
        if target_node.is_none() && !path_hops.is_empty() {
            out_chains.push(build_causal_chain(path_nodes, path_hops));
        }
        return;
    }

    let Some(curr_node) = store.node(curr) else {
        return;
    };

    let mut candidates: Vec<(NodeId, &Hyperedge)> = Vec::new();
    for &eid in store.incident_edges(curr) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        let edge_belief = edge.opinion.projected_probability();
        if edge_belief < cfg.min_edge_belief {
            continue;
        }
        for dst in directed_causal_targets(edge, curr) {
            candidates.push((dst, edge));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));

    let mut expanded_any = false;
    for (next_id, edge) in candidates {
        if visited.contains(&next_id) {
            *pruned_cycles += 1;
            continue;
        }
        let Some(next_node) = store.node(next_id) else {
            continue;
        };
        if matches!(
            next_node.status,
            NodeStatus::Archived | NodeStatus::Disputed
        ) {
            continue;
        }
        if let Some(ref disp) = cfg.disposition {
            let has_receipt = next_node
                .extra_frontmatter
                .get("poem_receipt_id")
                .and_then(|rid| store.execution_receipt(rid))
                .is_some_and(|r| r.exit_code == 0 && verify_execution_receipt(store, r));
            if disp
                .evaluate_node_multiplier(next_node, has_receipt, false, cfg.now)
                .is_none()
            {
                continue;
            }
        }

        let allen = curr_node.temporal.allen_relation(&next_node.temporal);
        let temp_ok = is_temporally_causal_relation(allen, cfg.allow_simultaneous);
        if cfg.require_temporal_consistency && !temp_ok {
            *pruned_anachronistic += 1;
            continue;
        }

        let hop_belief = (edge.opinion.projected_probability()
            * next_node.opinion.projected_probability())
        .sqrt();
        let hop = CausalHop {
            from: curr,
            to: next_id,
            edge_id: edge.id,
            edge_kind: edge.kind,
            label: edge.label.clone(),
            allen_relation: allen,
            temporally_consistent: temp_ok,
            belief: hop_belief,
        };

        expanded_any = true;
        visited.insert(next_id);
        path_nodes.push(next_id);
        path_hops.push(hop);

        dfs_causal(
            store,
            next_id,
            target_node,
            max_depth,
            cfg,
            visited,
            path_nodes,
            path_hops,
            out_chains,
            pruned_anachronistic,
            pruned_cycles,
        );

        path_hops.pop();
        path_nodes.pop();
        visited.remove(&next_id);
    }

    // Record maximal open-ended chain if no target was specified and no further hop could expand.
    if target_node.is_none() && !expanded_any && !path_hops.is_empty() {
        out_chains.push(build_causal_chain(path_nodes, path_hops));
    }
}

fn build_causal_chain(nodes: &[NodeId], hops: &[CausalHop]) -> CausalChain {
    let k = hops.len().max(1) as f64;
    let prod_belief: f64 = hops.iter().map(|h| h.belief.clamp(0.01, 1.0)).product();
    let geo_belief = prod_belief.powf(1.0 / k);
    let temp_valid = hops.iter().all(|h| h.temporally_consistent);
    let temp_mult = if temp_valid { 1.0 } else { 0.45 };
    let depth_exp = i32::try_from(hops.len().saturating_sub(1)).unwrap_or(i32::MAX);
    let depth_decay = 0.92_f64.powi(depth_exp);
    CausalChain {
        nodes: nodes.to_vec(),
        hops: hops.to_vec(),
        total_score: (geo_belief * temp_mult * depth_decay).clamp(0.0, 1.0),
        temporally_valid: temp_valid,
        anchored_symbols: Vec::new(),
    }
}

/// Resolves directed outgoing causal neighbors of `curr` across typed hyperedge roles.
fn directed_causal_targets(edge: &Hyperedge, curr: NodeId) -> Vec<NodeId> {
    let mut targets = Vec::new();
    let my_roles: Vec<ParticipantRole> = edge
        .participants
        .iter()
        .filter(|p| p.node == curr)
        .map(|p| p.role)
        .collect();
    if my_roles.is_empty() {
        return targets;
    }

    let push_matching = |out: &mut Vec<NodeId>, allowed: &[ParticipantRole]| {
        for p in &edge.participants {
            if p.node != curr && allowed.contains(&p.role) && !out.contains(&p.node) {
                out.push(p.node);
            }
        }
    };

    match edge.kind {
        EdgeKind::Supersedes => {
            if my_roles.contains(&ParticipantRole::Older) {
                push_matching(&mut targets, &[ParticipantRole::Newer]);
            }
        }
        EdgeKind::CodeCalls
        | EdgeKind::CodeImports
        | EdgeKind::CodeExtends
        | EdgeKind::SchemaReferences
        | EdgeKind::NextPassage => {
            if my_roles.contains(&ParticipantRole::Subject) {
                push_matching(
                    &mut targets,
                    &[ParticipantRole::Object, ParticipantRole::Output],
                );
            }
        }
        EdgeKind::SkillRequires | EdgeKind::SkillAppliesTo | EdgeKind::SkillFailsUnder => {
            if my_roles.contains(&ParticipantRole::Precondition)
                || my_roles.contains(&ParticipantRole::Context)
                || my_roles.contains(&ParticipantRole::Subject)
            {
                push_matching(
                    &mut targets,
                    &[ParticipantRole::Procedure, ParticipantRole::Output],
                );
            }
        }
        EdgeKind::WorkflowStep => {
            if my_roles.contains(&ParticipantRole::Precondition)
                || my_roles.contains(&ParticipantRole::Context)
            {
                push_matching(
                    &mut targets,
                    &[ParticipantRole::Procedure, ParticipantRole::Output],
                );
            } else if my_roles.contains(&ParticipantRole::Procedure) {
                push_matching(
                    &mut targets,
                    &[ParticipantRole::Output, ParticipantRole::Object],
                );
            }
        }
        EdgeKind::FactRelation | EdgeKind::Supports | EdgeKind::Evidence
            if my_roles.contains(&ParticipantRole::Precondition)
                || my_roles.contains(&ParticipantRole::Source)
                || my_roles.contains(&ParticipantRole::Subject) =>
        {
            push_matching(
                &mut targets,
                &[
                    ParticipantRole::Object,
                    ParticipantRole::Output,
                    ParticipantRole::Procedure,
                ],
            );
        }
        _ => {}
    }

    targets
}

fn extract_concrete_anchor(node: &crate::model::Node) -> Option<String> {
    if let Some(ref loc) = node.source_loc
        && !loc.trim().is_empty()
    {
        return Some(loc.clone());
    }
    if let Some(ref uri) = node.resource_uri
        && !uri.trim().is_empty()
    {
        return Some(uri.clone());
    }
    if node.kind == NodeKind::Entity
        && node.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("table")
                || t.eq_ignore_ascii_case("sql")
                || t.eq_ignore_ascii_case("symbol")
        })
    {
        return Some(format!("entity:{}", node.title));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeDraft, Opinion, Participant, SourceTrust};

    #[test]
    fn allen13_causal_analyzer_keeps_forward_chains_and_prunes_anachronistic_traps() {
        let mut store = HypergraphStore::new();
        let n1 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Config Rollout Bug",
                "Timeout misconfiguration deployed at t=100",
                Timestamp(100),
            )
            .with_source_loc("config/pool.toml:12")
            .with_trust(SourceTrust::VerifiedTest, 0.95),
        );
        // Close valid window at t=150 so n1 strictly precedes n2!
        if let Some(node) = store.node_mut(n1) {
            node.temporal.close_valid(Timestamp(150));
        }
        let n2 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Connection Pool Exhausted",
                "Pool hit 100% saturation at t=200",
                Timestamp(200),
            )
            .with_trust(SourceTrust::VerifiedTest, 0.94),
        );
        if let Some(node) = store.node_mut(n2) {
            node.temporal.close_valid(Timestamp(250));
        }
        let n3 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Checkout 503 Outage",
                "Payments checkout failed with 503 at t=300",
                Timestamp(300),
            )
            .with_source_loc("src/payments/checkout.rs:88")
            .with_trust(SourceTrust::VerifiedTest, 0.96),
        );
        // Anachronistic trap: occurred BEFORE n1 (t=20..50) yet erroneously linked as effect of n1!
        let anachronistic = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Older Unrelated Alert",
                "Alert from last week at t=20..50",
                Timestamp(20),
            )
            .with_trust(SourceTrust::AgentObserved, 0.90),
        );
        if let Some(node) = store.node_mut(anachronistic) {
            node.temporal.close_valid(Timestamp(50));
        }

        let op = Opinion::from_source(SourceTrust::VerifiedTest, 0.95);
        store
            .add_hyperedge(
                EdgeKind::FactRelation,
                "causes",
                vec![
                    Participant::new(n1, ParticipantRole::Subject),
                    Participant::new(n2, ParticipantRole::Object),
                ],
                1.2,
                op,
                BiTemporal::at(Timestamp(200)),
            )
            .expect("e1");
        store
            .add_hyperedge(
                EdgeKind::FactRelation,
                "triggers",
                vec![
                    Participant::new(n2, ParticipantRole::Subject),
                    Participant::new(n3, ParticipantRole::Object),
                ],
                1.2,
                op,
                BiTemporal::at(Timestamp(300)),
            )
            .expect("e2");
        store
            .add_hyperedge(
                EdgeKind::FactRelation,
                "spurious_causes",
                vec![
                    Participant::new(n1, ParticipantRole::Subject),
                    Participant::new(anachronistic, ParticipantRole::Object),
                ],
                1.2,
                op,
                BiTemporal::at(Timestamp(200)),
            )
            .expect("e_bad");

        let cfg = CausalChainConfig {
            now: Timestamp(350),
            ..CausalChainConfig::default()
        };
        let rep = trace_causal_chains(&store, n1, None, &cfg);
        assert_eq!(rep.pruned_anachronistic_hops, 1);
        assert_eq!(rep.chains.len(), 1);
        assert_eq!(rep.chains[0].nodes, vec![n1, n2, n3]);
        assert!(rep.chains[0].temporally_valid);
        assert_eq!(rep.chains[0].hops[0].allen_relation, AllenRelation::Before);
        assert!(
            rep.symbolic_anchors
                .iter()
                .any(|a| a.anchor == "src/payments/checkout.rs:88")
        );
    }
}
