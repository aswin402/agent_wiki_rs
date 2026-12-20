//! `G-Retriever` Prize-Collecting Steiner Tree (`PCST`) Connected Subgraph Extractor &
//! `PathRAG` Flow-Based Relational Path Pruner (pure `std` Rust).
//!
//! Solves two major weaknesses of flat node-list retrieval and naive 1-hop `GraphRAG`:
//! 1. **PCST Connected Subgraph (`G-Retriever`, `NeurIPS` 2024/2025):** Recovers zero-overlap
//!    intermediate bridge nodes connecting distant high-prize query hits while maximizing
//!    $\sum_{v \in T} \text{prize}(v) - \sum_{e \in T} \text{cost}(e)$ and pruning low-value
//!    leaves — strictly respecting active bi-temporal truth, RBAC ACL, and TTL expiry.
//! 2. **Flow-Based Path Pruning (`PathRAG`, AAAI/arXiv 2025):** Propagates degree-damped
//!    resource flow across typed hyperedges, prunes redundant overlapping paths, and emits
//!    concise typed reasoning chains (`A --[relation]--> B --[relation]--> C`) sorted in
//!    **ascending reliability order** to defeat LLM "lost-in-the-middle" degradation.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{EdgeId, EdgeKind, NodeId, NodeStatus, Timestamp};

/// Configuration for [`extract_pcst_and_paths`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubgraphConfig {
    /// Maximum seed terminals considered as PCST prize anchors (default `10`).
    pub max_terminals: usize,
    /// Maximum hop distance explored when bridging terminals (default `3`).
    pub max_hops: usize,
    /// Maximum total nodes kept inside the extracted Steiner subgraph (default `16`).
    pub max_subgraph_nodes: usize,
    /// Base traversal cost multiplier for edges (default `0.18`).
    pub edge_cost_scale: f64,
    /// Minimum flow threshold for `PathRAG` branch pruning (default `0.06`).
    pub min_path_flow: f64,
    /// Maximum non-redundant relational paths returned (default `6`).
    pub max_paths: usize,
}

impl Default for SubgraphConfig {
    fn default() -> Self {
        Self {
            max_terminals: 10,
            max_hops: 3,
            max_subgraph_nodes: 16,
            edge_cost_scale: 0.18,
            min_path_flow: 0.06,
            max_paths: 6,
        }
    }
}

/// One typed hop inside a relational path or Steiner subgraph.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedEdgeHop {
    /// Source node ID.
    pub from: NodeId,
    /// Destination node ID.
    pub to: NodeId,
    /// Underlying hyperedge ID.
    pub edge_id: EdgeId,
    /// Semantic hyperedge kind.
    pub kind: EdgeKind,
    /// Short edge label (e.g. `mentions:Retry Policy`).
    pub label: String,
    /// Edge traversal cost (lower = stronger evidence).
    pub cost: f64,
}

/// One flow-pruned relational reasoning path connecting query-relevant nodes (`PathRAG`).
#[derive(Debug, Clone, PartialEq)]
pub struct RelationalPath {
    /// Ordered node sequence `[v_0, v_1, ..., v_k]`.
    pub nodes: Vec<NodeId>,
    /// Ordered node titles matching `nodes`.
    pub titles: Vec<String>,
    /// Ordered typed hops connecting consecutive nodes (`len == nodes.len() - 1`).
    pub hops: Vec<TypedEdgeHop>,
    /// Flow-pruned reliability score in `(0.0, 1.0+]`.
    pub reliability: f64,
}

/// Combined `PCST` connected subgraph & `PathRAG` pruned relational path output.
#[derive(Debug, Clone, Default)]
pub struct SubgraphExtraction {
    /// Selected nodes in the Prize-Collecting Steiner Tree (terminals + recruited bridges).
    pub selected_nodes: Vec<NodeId>,
    /// Intermediate bridge nodes (`prize == 0`) recruited solely to connect distant terminals!
    pub bridge_nodes: Vec<NodeId>,
    /// Selected typed edges forming the connected Steiner subgraph.
    pub selected_edges: Vec<TypedEdgeHop>,
    /// PCST net objective value `sum(prizes) - sum(edge_costs)`.
    pub pcst_objective: f64,
    /// Flow-pruned non-redundant relational paths sorted **ascending by reliability** (`PathRAG`).
    pub paths: Vec<RelationalPath>,
    /// Number of noisy candidate neighbors pruned compared to naive 1-hop neighborhood dump.
    pub neighbors_pruned: usize,
}

impl SubgraphExtraction {
    /// Renders `PathRAG` relational reasoning paths in ascending reliability order (highest
    /// reliability placed last for maximum LLM recency attention).
    #[must_use]
    pub fn render_paths_markdown(&self) -> String {
        if self.paths.is_empty() {
            return String::new();
        }
        let mut out = String::from("## Relational Reasoning Paths (Ascending Reliability)\n");
        for (i, path) in self.paths.iter().enumerate() {
            let _ = write!(out, "{}. [rel={:.2}] ", i + 1, path.reliability);
            for (idx, title) in path.titles.iter().enumerate() {
                if idx > 0
                    && let Some(hop) = path.hops.get(idx - 1)
                {
                    let _ = write!(out, " --[{}]--> ", hop.kind.as_str());
                }
                let _ = write!(out, "`{title}`");
            }
            out.push('\n');
        }
        out
    }
}

type ShortestPathTree = (BTreeMap<NodeId, f64>, BTreeMap<NodeId, (NodeId, AdjStep)>);
type PathEdges = Vec<(NodeId, AdjStep)>;
type TerminalBridgeChoice = (f64, NodeId, PathEdges);

#[derive(Debug, Clone)]
struct AdjStep {
    to: NodeId,
    edge_id: EdgeId,
    kind: EdgeKind,
    label: String,
    cost: f64,
    weight: f64,
}

#[derive(Debug, Clone, Copy)]
struct DijkState {
    cost: f64,
    hops: usize,
    node: NodeId,
}

impl PartialEq for DijkState {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node && self.cost.to_bits() == other.cost.to_bits()
    }
}

impl Eq for DijkState {}

impl PartialOrd for DijkState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DijkState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.hops.cmp(&self.hops))
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Runs **Prize-Collecting Steiner Tree (`PCST`)** connected subgraph extraction and
/// **`PathRAG` flow-based relational path pruning** over `store` starting from `seed_prizes`.
///
/// Strictly enforces active bi-temporal status (`NodeStatus::Active`), RBAC ACL (`agent_id`),
/// and TTL (`now`) so superseded, disputed, expired, or unauthorized nodes are never traversed.
#[must_use]
pub fn extract_pcst_and_paths(
    store: &HypergraphStore,
    seed_prizes: &BTreeMap<NodeId, f64>,
    agent_id: Option<&str>,
    now: Timestamp,
    cfg: SubgraphConfig,
) -> SubgraphExtraction {
    // 1. Filter and rank seed terminals by descending relevance prize.
    let mut terminals: Vec<(NodeId, f64)> = seed_prizes
        .iter()
        .filter(|&(&nid, &p)| p > 0.0 && is_visible_active(store, nid, agent_id, now))
        .map(|(&nid, &p)| (nid, p))
        .collect();
    terminals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    terminals.truncate(cfg.max_terminals.max(2));
    if terminals.is_empty() {
        return SubgraphExtraction::default();
    }

    let prize_map: BTreeMap<NodeId, f64> = terminals.iter().copied().collect();

    // 2. Build bounded local adjacency map around terminals (within `max_hops`) & count naive 1-hop neighbors.
    let mut local_adj: BTreeMap<NodeId, Vec<AdjStep>> = BTreeMap::new();
    let mut frontier: Vec<NodeId> = terminals.iter().map(|&(id, _)| id).collect();
    let mut expanded: BTreeSet<NodeId> = BTreeSet::new();
    let mut naive_1hop_neighbors: BTreeSet<NodeId> = BTreeSet::new();

    for hop_depth in 0..cfg.max_hops.max(1) {
        let mut next_frontier: Vec<NodeId> = Vec::new();
        for u in frontier {
            if !expanded.insert(u) {
                continue;
            }
            let steps = active_neighbors_of(store, u, agent_id, now, cfg.edge_cost_scale);
            for step in &steps {
                if hop_depth == 0 {
                    naive_1hop_neighbors.insert(step.to);
                }
                if !expanded.contains(&step.to) {
                    next_frontier.push(step.to);
                }
            }
            local_adj.insert(u, steps);
            if expanded.len() >= 1_200 {
                break;
            }
        }
        next_frontier.sort();
        next_frontier.dedup();
        frontier = next_frontier;
        if frontier.is_empty() || expanded.len() >= 1_200 {
            break;
        }
    }

    // 3. Multi-terminal shortest-path Dijkstra for PCST Steiner bridging!
    //    For each terminal `t`, store `parent[v] = (prev_node, AdjStep)` and `dist[v]`.
    let mut sp_trees: BTreeMap<NodeId, ShortestPathTree> = BTreeMap::new();
    for &(src, _) in &terminals {
        sp_trees.insert(src, run_bounded_dijkstra(&local_adj, src, cfg.max_hops));
    }

    // 4. Greedy Prize-Collecting Steiner Tree growth starting from the highest-prize root terminal.
    let root = terminals[0].0;
    let mut tree_nodes: BTreeSet<NodeId> = BTreeSet::new();
    let mut tree_edges: Vec<TypedEdgeHop> = Vec::new();
    let mut tree_edge_keys: BTreeSet<(NodeId, NodeId, EdgeId)> = BTreeSet::new();
    tree_nodes.insert(root);

    let mut connected_terminals: BTreeSet<NodeId> = BTreeSet::new();
    connected_terminals.insert(root);

    loop {
        if tree_nodes.len() >= cfg.max_subgraph_nodes {
            break;
        }
        // Find best unconnected terminal attachable to any already-connected terminal via shortest path.
        let mut best_choice: Option<TerminalBridgeChoice> = None;

        for &(cand_t, cand_prize) in &terminals {
            if connected_terminals.contains(&cand_t) {
                continue;
            }
            // Pick cheapest path from any already-connected terminal to `cand_t`.
            let mut best_path_for_cand: Option<(f64, PathEdges)> = None;
            for &src in &connected_terminals {
                if let Some((dists, parents)) = sp_trees.get(&src)
                    && let Some(&path_cost) = dists.get(&cand_t)
                    && best_path_for_cand
                        .as_ref()
                        .is_none_or(|(bc, _)| path_cost < *bc)
                {
                    let path = reconstruct_path(src, cand_t, parents);
                    if !path.is_empty() {
                        best_path_for_cand = Some((path_cost, path));
                    }
                }
            }
            if let Some((_, path)) = best_path_for_cand {
                let mut added_nodes = BTreeSet::new();
                let mut incremental_prize = 0.0_f64;
                let mut incremental_cost = 0.0_f64;
                for (from, step) in &path {
                    let key = canonical_edge_key(*from, step.to, step.edge_id);
                    if !tree_edge_keys.contains(&key) {
                        incremental_cost += step.cost;
                    }
                    if !tree_nodes.contains(&step.to) && added_nodes.insert(step.to) {
                        incremental_prize += prize_map.get(&step.to).copied().unwrap_or(0.0);
                    }
                }
                if incremental_prize <= 0.0 {
                    incremental_prize = cand_prize;
                }
                if tree_nodes.len() + added_nodes.len() > cfg.max_subgraph_nodes {
                    continue;
                }
                let net_gain = incremental_prize - incremental_cost;
                // Accept bridges whenever net prize-minus-cost beats `-0.08` (allows high-value
                // 2-3 hop semantic bridges between two relevant terminals).
                if net_gain > -0.08 && best_choice.as_ref().is_none_or(|(bg, _, _)| net_gain > *bg)
                {
                    best_choice = Some((net_gain, cand_t, path));
                }
            }
        }

        let Some((_, chosen_t, path)) = best_choice else {
            break;
        };
        connected_terminals.insert(chosen_t);
        for (from, step) in path {
            tree_nodes.insert(from);
            tree_nodes.insert(step.to);
            let key = canonical_edge_key(from, step.to, step.edge_id);
            if tree_edge_keys.insert(key) {
                tree_edges.push(TypedEdgeHop {
                    from,
                    to: step.to,
                    edge_id: step.edge_id,
                    kind: step.kind,
                    label: step.label,
                    cost: step.cost,
                });
            }
        }
    }

    // Also include disconnected top terminals with strong standalone prize (disconnected forest support).
    for &(tid, p) in &terminals {
        if tree_nodes.len() >= cfg.max_subgraph_nodes {
            break;
        }
        if !tree_nodes.contains(&tid) && p >= 0.35 {
            tree_nodes.insert(tid);
        }
    }

    // 5. Strong Leaf Pruning: drop any non-terminal leaf `v` whose `prize(v) < incident_cost`.
    loop {
        let mut deg_map: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
        for (idx, e) in tree_edges.iter().enumerate() {
            deg_map.entry(e.from).or_default().push(idx);
            deg_map.entry(e.to).or_default().push(idx);
        }
        let mut pruned_any = false;
        let mut drop_edge_indices: BTreeSet<usize> = BTreeSet::new();
        let mut drop_nodes: BTreeSet<NodeId> = BTreeSet::new();
        for (&nid, eidxs) in &deg_map {
            if eidxs.len() == 1 {
                let p = prize_map.get(&nid).copied().unwrap_or(0.0);
                let c = tree_edges[eidxs[0]].cost;
                if p < c {
                    drop_edge_indices.insert(eidxs[0]);
                    drop_nodes.insert(nid);
                    pruned_any = true;
                }
            }
        }
        if !pruned_any {
            break;
        }
        for dn in drop_nodes {
            tree_nodes.remove(&dn);
        }
        tree_edges = tree_edges
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !drop_edge_indices.contains(i))
            .map(|(_, e)| e)
            .collect();
    }

    let selected_nodes: Vec<NodeId> = tree_nodes.iter().copied().collect();
    let bridge_nodes: Vec<NodeId> = selected_nodes
        .iter()
        .copied()
        .filter(|id| !prize_map.contains_key(id))
        .collect();
    let total_prize: f64 = selected_nodes
        .iter()
        .map(|id| prize_map.get(id).copied().unwrap_or(0.0))
        .sum();
    let total_cost: f64 = tree_edges.iter().map(|e| e.cost).sum();
    let pcst_objective = total_prize - total_cost;

    // 6. PathRAG Flow-Based Relational Path Pruning!
    let paths = extract_flow_pruned_paths(store, &local_adj, &terminals, &prize_map, cfg);
    let neighbors_pruned = naive_1hop_neighbors.difference(&tree_nodes).count();

    SubgraphExtraction {
        selected_nodes,
        bridge_nodes,
        selected_edges: tree_edges,
        pcst_objective,
        paths,
        neighbors_pruned,
    }
}

fn extract_flow_pruned_paths(
    store: &HypergraphStore,
    local_adj: &BTreeMap<NodeId, Vec<AdjStep>>,
    terminals: &[(NodeId, f64)],
    prize_map: &BTreeMap<NodeId, f64>,
    cfg: SubgraphConfig,
) -> Vec<RelationalPath> {
    let mut candidate_paths: Vec<RelationalPath> = Vec::new();
    let top_sources = terminals.len().min(6);
    let decay = 0.78_f64;

    for &(src, src_prize) in terminals.iter().take(top_sources) {
        // Bounded DFS with resource-flow pruning (PathRAG Algorithm 1).
        let mut stack: Vec<(NodeId, f64, Vec<NodeId>, Vec<TypedEdgeHop>)> =
            vec![(src, src_prize.clamp(0.15, 1.0), vec![src], Vec::new())];
        let mut explored = 0_usize;

        while let Some((u, flow, nodes, hops)) = stack.pop() {
            explored += 1;
            if explored > 160 {
                break;
            }
            if !hops.is_empty() {
                let dst_prize = prize_map.get(&u).copied().unwrap_or(0.0);
                // Record a path whenever it connects to another seed terminal OR carries strong flow into a rich anchor.
                if (dst_prize > 0.0 && u != src)
                    || (hops.len() == 1 && flow >= cfg.min_path_flow * 2.5)
                {
                    let reliability = (flow * (1.0 + 0.65 * dst_prize)).clamp(0.0, 2.0);
                    let titles: Vec<String> = nodes
                        .iter()
                        .map(|&id| {
                            store
                                .node(id)
                                .map_or_else(|| id.to_string(), |n| n.title.clone())
                        })
                        .collect();
                    candidate_paths.push(RelationalPath {
                        nodes: nodes.clone(),
                        titles,
                        hops: hops.clone(),
                        reliability,
                    });
                }
            }
            if hops.len() >= cfg.max_hops {
                continue;
            }
            let Some(steps) = local_adj.get(&u) else {
                continue;
            };
            let deg_norm = (steps.len().max(1) as f64).powf(0.55);
            for step in steps.iter().take(12) {
                if nodes.contains(&step.to) {
                    continue;
                }
                let next_flow = flow * decay * (step.weight / (step.weight + 0.45)) / deg_norm;
                if next_flow < cfg.min_path_flow {
                    continue;
                }
                let mut next_nodes = nodes.clone();
                next_nodes.push(step.to);
                let mut next_hops = hops.clone();
                next_hops.push(TypedEdgeHop {
                    from: u,
                    to: step.to,
                    edge_id: step.edge_id,
                    kind: step.kind,
                    label: step.label.clone(),
                    cost: step.cost,
                });
                stack.push((step.to, next_flow, next_nodes, next_hops));
            }
        }
    }

    // Deduplicate reverse/overlapping paths keeping highest reliability first.
    candidate_paths.sort_by(|a, b| {
        b.reliability
            .total_cmp(&a.reliability)
            .then_with(|| a.nodes.len().cmp(&b.nodes.len()))
            .then_with(|| a.nodes.cmp(&b.nodes))
    });

    let mut kept: Vec<RelationalPath> = Vec::new();
    let mut kept_edge_sets: Vec<BTreeSet<EdgeId>> = Vec::new();
    let mut seen_endpoints: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();

    for path in candidate_paths {
        if kept.len() >= cfg.max_paths {
            break;
        }
        let (first, last) = (path.nodes[0], *path.nodes.last().unwrap_or(&path.nodes[0]));
        let ep_key = if first < last {
            (first, last)
        } else {
            (last, first)
        };
        let edge_set: BTreeSet<EdgeId> = path.hops.iter().map(|h| h.edge_id).collect();
        let redundant = kept_edge_sets.iter().any(|es| {
            let inter = es.intersection(&edge_set).count();
            let union = es.union(&edge_set).count().max(1);
            (inter as f64 / union as f64) > 0.70
        });
        if redundant || !seen_endpoints.insert(ep_key) {
            continue;
        }
        kept_edge_sets.push(edge_set);
        kept.push(path);
    }

    // PathRAG Ascending-Reliability Ordering: place the highest-reliability path LAST
    // so LLM recency attention weights the strongest evidence highest!
    kept.sort_by(|a, b| {
        a.reliability
            .total_cmp(&b.reliability)
            .then_with(|| a.nodes.cmp(&b.nodes))
    });
    kept
}

fn run_bounded_dijkstra(
    adj: &BTreeMap<NodeId, Vec<AdjStep>>,
    src: NodeId,
    max_hops: usize,
) -> (BTreeMap<NodeId, f64>, BTreeMap<NodeId, (NodeId, AdjStep)>) {
    let mut dist: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut parent: BTreeMap<NodeId, (NodeId, AdjStep)> = BTreeMap::new();
    let mut heap: BinaryHeap<DijkState> = BinaryHeap::new();

    dist.insert(src, 0.0);
    heap.push(DijkState {
        cost: 0.0,
        hops: 0,
        node: src,
    });

    while let Some(DijkState { cost, hops, node }) = heap.pop() {
        if cost > dist.get(&node).copied().unwrap_or(f64::INFINITY) + 1e-12 {
            continue;
        }
        if hops >= max_hops {
            continue;
        }
        let Some(steps) = adj.get(&node) else {
            continue;
        };
        for step in steps {
            let next_cost = cost + step.cost;
            if next_cost + 1e-12 < dist.get(&step.to).copied().unwrap_or(f64::INFINITY) {
                dist.insert(step.to, next_cost);
                parent.insert(step.to, (node, step.clone()));
                heap.push(DijkState {
                    cost: next_cost,
                    hops: hops + 1,
                    node: step.to,
                });
            }
        }
    }

    (dist, parent)
}

fn reconstruct_path(
    src: NodeId,
    dst: NodeId,
    parents: &BTreeMap<NodeId, (NodeId, AdjStep)>,
) -> Vec<(NodeId, AdjStep)> {
    let mut rev: Vec<(NodeId, AdjStep)> = Vec::new();
    let mut cur = dst;
    let mut guard = 0_usize;
    while cur != src && guard < 16 {
        guard += 1;
        let Some((prev, step)) = parents.get(&cur) else {
            return Vec::new();
        };
        rev.push((*prev, step.clone()));
        cur = *prev;
    }
    if cur != src {
        return Vec::new();
    }
    rev.reverse();
    rev
}

fn active_neighbors_of(
    store: &HypergraphStore,
    u: NodeId,
    agent_id: Option<&str>,
    now: Timestamp,
    edge_cost_scale: f64,
) -> Vec<AdjStep> {
    let mut best_by_neighbor: BTreeMap<NodeId, AdjStep> = BTreeMap::new();
    let incident = store.incident_edges(u);
    let hub_penalty = (1.0 + (incident.len() as f64).ln_1p() * 0.22).min(2.5);

    for &eid in incident {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if matches!(
            edge.kind,
            EdgeKind::Community | EdgeKind::Supersedes | EdgeKind::Contradicts
        ) {
            continue;
        }
        let belief = edge.opinion.projected_probability().clamp(0.25, 1.0);
        let weight = (edge.kind.default_ppr_weight() * edge.hebbian_weight * belief).max(0.15);
        let cost = (edge_cost_scale * hub_penalty / weight).clamp(0.03, 1.5);

        for p in &edge.participants {
            if p.node == u || !is_visible_active(store, p.node, agent_id, now) {
                continue;
            }
            let cand = AdjStep {
                to: p.node,
                edge_id: eid,
                kind: edge.kind,
                label: edge.label.clone(),
                cost,
                weight,
            };
            match best_by_neighbor.get(&p.node) {
                Some(existing) if existing.cost <= cand.cost => {}
                _ => {
                    best_by_neighbor.insert(p.node, cand);
                }
            }
        }
    }

    let mut out: Vec<AdjStep> = best_by_neighbor.into_values().collect();
    out.sort_by(|a, b| a.cost.total_cmp(&b.cost).then_with(|| a.to.cmp(&b.to)));
    out
}

fn is_visible_active(
    store: &HypergraphStore,
    nid: NodeId,
    agent_id: Option<&str>,
    now: Timestamp,
) -> bool {
    store.node(nid).is_some_and(|n| {
        n.status == NodeStatus::Active && !n.is_expired_at(now) && n.access.can_read(agent_id)
    })
}

fn canonical_edge_key(a: NodeId, b: NodeId, eid: EdgeId) -> (NodeId, NodeId, EdgeId) {
    if a <= b { (a, b, eid) } else { (b, a, eid) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BiTemporal, NodeDraft, NodeKind, Opinion, Participant, ParticipantRole, SourceTrust,
    };

    #[test]
    fn pcst_discovers_zero_prize_bridge_and_pathrag_orders_paths_ascending() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);

        let a = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "CheckoutAPI",
            "Public checkout endpoint.",
            now,
        ));
        let bridge = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "IdempotencyStore",
            "Intermediate shard router connecting checkout to ledger.",
            now,
        ));
        let b = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Ledger Deadlock Incident",
            "Outage caused by lock ordering inversion.",
            now,
        ));
        // Attach 8 noisy distractor leaves onto `a` to test pruning!
        for i in 0..8 {
            let noise = store.insert_raw_node(NodeDraft::new(
                NodeKind::WikiPage,
                format!("Unrelated Note {i}"),
                "Noise neighbor.",
                now,
            ));
            let _ = store.add_hyperedge(
                EdgeKind::WikiLink,
                "noise",
                vec![
                    Participant::new(a, ParticipantRole::Subject),
                    Participant::new(noise, ParticipantRole::Object),
                ],
                1.0,
                Opinion::from_source(SourceTrust::HumanSpec, 0.8),
                BiTemporal::at(now),
            );
        }

        let _ = store.add_hyperedge(
            EdgeKind::CodeCalls,
            "calls",
            vec![
                Participant::new(a, ParticipantRole::Subject),
                Participant::new(bridge, ParticipantRole::Object),
            ],
            1.2,
            Opinion::from_source(SourceTrust::VerifiedTest, 0.95),
            BiTemporal::at(now),
        );
        let _ = store.add_hyperedge(
            EdgeKind::FactRelation,
            "causes",
            vec![
                Participant::new(bridge, ParticipantRole::Subject),
                Participant::new(b, ParticipantRole::Object),
            ],
            1.25,
            Opinion::from_source(SourceTrust::VerifiedTest, 0.95),
            BiTemporal::at(now),
        );

        let mut prizes = BTreeMap::new();
        prizes.insert(a, 0.92);
        prizes.insert(b, 0.88);

        let res = extract_pcst_and_paths(&store, &prizes, None, now, SubgraphConfig::default());
        assert!(
            res.bridge_nodes.contains(&bridge),
            "expected PCST to recruit zero-prize bridge IdempotencyStore, got {:?}",
            res.bridge_nodes
        );
        assert!(
            res.neighbors_pruned >= 8,
            "expected >=8 noisy distractor neighbors pruned, got {}",
            res.neighbors_pruned
        );
        assert_ne!(res.paths.len(), 0);
        // Verify ascending reliability order!
        for win in res.paths.windows(2) {
            assert!(win[0].reliability <= win[1].reliability + 1e-12);
        }
        let md = res.render_paths_markdown();
        assert!(md.contains("CheckoutAPI"));
        assert!(md.contains("IdempotencyStore"));
        assert!(md.contains("Ledger Deadlock Incident"));
    }
}
