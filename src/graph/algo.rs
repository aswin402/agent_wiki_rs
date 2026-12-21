//! Pure-`std` `petgraph`-Grade Graph Algorithms over [`HypergraphStore`]
//! (0 external crates, `#![forbid(unsafe_code)]`, 100% deterministic).
//!
//! Brings four high-leverage structural & explanatory graph algorithms directly onto
//! typed bi-temporal hyperedges:
//! 1. **Cooper–Harvey–Kennedy Dominators (`compute_dominators`):** Computes exact immediate
//!    dominators (`idom`) and dominated subtrees from one or more entry points — pinpointing
//!    architectural choke-points through which 100% of execution or dependency paths must flow.
//! 2. **Tarjan Articulation Points (Cut Vertices) & Bridge Edges (`find_spof`):** Identifies
//!    Single Points of Failure whose removal splits the codebase or knowledge graph into
//!    disconnected components.
//! 3. **Bidirectional Belief-Weighted Dijkstra (`why_connected`):** Finds the shortest,
//!    highest-Subjective-Logic-trust provenance chain between any two nodes in $O(b^{d/2})$
//!    with explicit hyperedge witnesses.
//! 4. **SCC Condensation DAG & Minimal Cycle-Breaker Edges (`condensation_and_cycle_breakers`):**
//!    Collapses strongly connected components into a DAG and identifies minimal feedback edges
//!    to sever circular dependencies cleanly.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{EdgeId, EdgeKind, NodeId, NodeStatus, ParticipantRole};

// =============================================================================
// 1. Dominators (Cooper-Harvey-Kennedy Iterative Algorithm)
// =============================================================================

/// Ranked architectural choke-point dominating multiple downstream nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChokePoint {
    /// Dominating node ID.
    pub node_id: NodeId,
    /// Human-readable node title.
    pub title: String,
    /// Number of strictly dominated downstream nodes (excluding self).
    pub strictly_dominated_count: usize,
    /// Sorted IDs of strictly dominated nodes.
    pub dominated_nodes: Vec<NodeId>,
}

/// Complete Dominator Tree computed from one or more roots.
#[derive(Debug, Clone, Default)]
pub struct DominatorTree {
    /// Entry roots from which reachability was computed.
    pub roots: Vec<NodeId>,
    /// Immediate dominator map `node -> idom(node)` (`None` for root-level nodes directly under virtual super-root).
    pub idom: BTreeMap<NodeId, Option<NodeId>>,
    /// Children in the dominator tree (`parent -> sorted direct children`).
    pub tree_children: BTreeMap<NodeId, Vec<NodeId>>,
    /// Ranked choke-points sorted by descending `strictly_dominated_count`.
    pub choke_points: Vec<ChokePoint>,
    /// Markdown summary.
    pub rendered: String,
}

impl DominatorTree {
    /// Returns `true` iff `dom` dominates `target` (`dom == target` or `dom` is an ancestor of `target` in the dominator tree).
    #[must_use]
    pub fn dominates(&self, dom: NodeId, target: NodeId) -> bool {
        if !self.idom.contains_key(&target) {
            return false;
        }
        let mut cur = target;
        loop {
            if cur == dom {
                return true;
            }
            match self.idom.get(&cur).copied().flatten() {
                Some(parent) if parent != cur => cur = parent,
                _ => return false,
            }
        }
    }

    /// Returns all nodes strictly dominated by `dom` (deterministic sorted order).
    #[must_use]
    pub fn dominated_subtree(&self, dom: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut queue = VecDeque::new();
        if let Some(children) = self.tree_children.get(&dom) {
            for &c in children {
                queue.push_back(c);
            }
        }
        while let Some(u) = queue.pop_front() {
            out.push(u);
            if let Some(children) = self.tree_children.get(&u) {
                for &c in children {
                    queue.push_back(c);
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }
}

/// Computes the exact Dominator Tree from `roots` following directed hyperedges matching
/// `edge_kinds` (empty = all non-contradiction directed structural edges).
///
/// Uses a virtual super-root connected to every node in `roots` so multi-entry systems
/// (e.g. CLI + MCP + HTTP server) produce a single unified dominator tree!
#[must_use]
pub fn compute_dominators(
    store: &HypergraphStore,
    roots: &[NodeId],
    edge_kinds: &[EdgeKind],
) -> DominatorTree {
    let (adj, _rev) = build_directed_projection(store, edge_kinds);
    let mut valid_roots: Vec<NodeId> = roots
        .iter()
        .copied()
        .filter(|id| store.node(*id).is_some_and(is_live_node))
        .collect();
    valid_roots.sort();
    valid_roots.dedup();
    if valid_roots.is_empty() {
        return DominatorTree {
            rendered: "# Dominator Tree\n\nNo reachable entry roots found.\n".to_string(),
            ..DominatorTree::default()
        };
    }

    // Virtual super-root = index 0; real reachable nodes = indices 1..=R in reverse postorder!
    let mut visited: BTreeSet<NodeId> = BTreeSet::new();
    let mut postorder: Vec<NodeId> = Vec::new();

    // Iterative DFS to compute deterministic postorder without stack overflow.
    for &r in &valid_roots {
        if !visited.insert(r) {
            continue;
        }
        let mut stack: Vec<(NodeId, usize)> = vec![(r, 0)];
        while let Some((u, idx)) = stack.last_mut() {
            let cur = *u;
            let next_opt = adj.get(&cur).and_then(|nbs| nbs.get(*idx).copied());
            if let Some(v) = next_opt {
                *idx += 1;
                if visited.insert(v) {
                    stack.push((v, 0));
                }
            } else {
                stack.pop();
                postorder.push(cur);
            }
        }
    }

    // Reverse postorder: index 0 is virtual root, indices 1..=n are real nodes.
    postorder.reverse();
    let n = postorder.len();
    let mut node_to_rpo: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (i, &nid) in postorder.iter().enumerate() {
        node_to_rpo.insert(nid, i + 1);
    }

    // Build predecessors in RPO space (virtual root 0 -> each entry root).
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for &r in &valid_roots {
        if let Some(&r_idx) = node_to_rpo.get(&r) {
            preds[r_idx].push(0);
        }
    }
    for (i, &u) in postorder.iter().enumerate() {
        let u_idx = i + 1;
        if let Some(nbs) = adj.get(&u) {
            for &v in nbs {
                if let Some(&v_idx) = node_to_rpo.get(&v) {
                    preds[v_idx].push(u_idx);
                }
            }
        }
    }
    for p in &mut preds {
        p.sort_unstable();
        p.dedup();
    }

    // Cooper-Harvey-Kennedy iterative dominator fixed point.
    let undef = usize::MAX;
    let mut doms: Vec<usize> = vec![undef; n + 1];
    doms[0] = 0;

    let intersect = |mut b1: usize, mut b2: usize, doms: &[usize]| -> usize {
        while b1 != b2 {
            while b1 > b2 {
                b1 = doms[b1];
            }
            while b2 > b1 {
                b2 = doms[b2];
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..=n {
            let mut new_idom = undef;
            for &p in &preds[b] {
                if doms[p] != undef {
                    if new_idom == undef {
                        new_idom = p;
                    } else {
                        new_idom = intersect(p, new_idom, &doms);
                    }
                }
            }
            if new_idom != undef && doms[b] != new_idom {
                doms[b] = new_idom;
                changed = true;
            }
        }
    }

    let mut idom: BTreeMap<NodeId, Option<NodeId>> = BTreeMap::new();
    let mut tree_children: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for (i, &nid) in postorder.iter().enumerate() {
        let idx = i + 1;
        let d = doms[idx];
        if d == 0 || d == undef {
            idom.insert(nid, None);
        } else {
            let parent_id = postorder[d - 1];
            idom.insert(nid, Some(parent_id));
            tree_children.entry(parent_id).or_default().push(nid);
        }
    }
    for kids in tree_children.values_mut() {
        kids.sort();
        kids.dedup();
    }

    let mut tree = DominatorTree {
        roots: valid_roots,
        idom,
        tree_children,
        choke_points: Vec::new(),
        rendered: String::new(),
    };

    // Rank choke-points by size of strictly dominated subtree.
    let mut choke_points: Vec<ChokePoint> = Vec::new();
    for &nid in &postorder {
        let sub = tree.dominated_subtree(nid);
        if !sub.is_empty() {
            let title = store
                .node(nid)
                .map_or_else(|| nid.to_string(), |nd| nd.title.clone());
            choke_points.push(ChokePoint {
                node_id: nid,
                title,
                strictly_dominated_count: sub.len(),
                dominated_nodes: sub,
            });
        }
    }
    choke_points.sort_by(|a, b| {
        b.strictly_dominated_count
            .cmp(&a.strictly_dominated_count)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let mut md = String::from("# Dominator Tree & Architectural Choke-Points\n\n");
    let _ = writeln!(
        md,
        "- **Entry Roots:** {} | **Reachable Nodes:** {} | **Choke-Points:** {}\n",
        tree.roots.len(),
        postorder.len(),
        choke_points.len()
    );
    for cp in choke_points.iter().take(15) {
        let _ = writeln!(
            md,
            "- **{}** (`{}`) strictly dominates **{}** downstream nodes",
            cp.title, cp.node_id, cp.strictly_dominated_count
        );
    }
    tree.choke_points = choke_points;
    tree.rendered = md;
    tree
}

// =============================================================================
// 2. Tarjan Articulation Points (Cut Vertices) & Bridge Edges (SPOF Analysis)
// =============================================================================

/// An undirected cut-edge whose removal disconnects the graph into additional components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeEdge {
    /// First endpoint (normalized `u < v`).
    pub u: NodeId,
    /// Second endpoint.
    pub v: NodeId,
    /// Title of `u`.
    pub u_title: String,
    /// Title of `v`.
    pub v_title: String,
    /// Underlying hyperedge IDs witnessing this bridge.
    pub edge_ids: Vec<EdgeId>,
}

/// An articulation point (cut vertex) whose removal increases connected components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArticulationNode {
    /// Cut-vertex node ID.
    pub node_id: NodeId,
    /// Human-readable title.
    pub title: String,
    /// Undirected degree in the active projection.
    pub degree: usize,
    /// Number of biconnected branches separated if this node is removed.
    pub separated_branches: usize,
}

/// Complete Single Point of Failure (SPOF) structural report.
#[derive(Debug, Clone, Default)]
pub struct SpofReport {
    /// Total live nodes analyzed.
    pub total_nodes: usize,
    /// Total undirected edges analyzed.
    pub total_undirected_edges: usize,
    /// Connected components in the undirected projection.
    pub connected_components: usize,
    /// Cut vertices sorted by descending `(separated_branches, degree)`.
    pub articulation_points: Vec<ArticulationNode>,
    /// Cut edges sorted deterministically.
    pub bridges: Vec<BridgeEdge>,
    /// Markdown summary.
    pub rendered: String,
}

#[derive(Debug)]
struct SpofDfsFrame {
    u: NodeId,
    neighbors: Vec<NodeId>,
    idx: usize,
    root_children: usize,
    child_splits: usize,
}

/// Finds all Tarjan **Articulation Points (Cut Vertices)** and **Bridge Edges** over
/// active hyperedges matching `edge_kinds` (empty = all non-contradiction edges).
#[must_use]
pub fn find_spof(store: &HypergraphStore, edge_kinds: &[EdgeKind]) -> SpofReport {
    let mut adj: BTreeMap<NodeId, BTreeMap<NodeId, Vec<EdgeId>>> = BTreeMap::new();
    for node in store.nodes() {
        if is_live_node(node) {
            adj.entry(node.id).or_default();
        }
    }

    for edge in store.edges() {
        if !edge_allowed(edge.kind, edge_kinds) {
            continue;
        }
        let participants: Vec<NodeId> = edge
            .participants
            .iter()
            .map(|p| p.node)
            .filter(|id| adj.contains_key(id))
            .collect();
        // Project n-ary hyperedge to undirected adjacency pairs (skip super-hub cliques > 24).
        if participants.len() < 2 || participants.len() > 24 {
            continue;
        }
        for i in 0..participants.len() {
            for j in (i + 1)..participants.len() {
                let u = participants[i];
                let v = participants[j];
                if u == v {
                    continue;
                }
                adj.entry(u)
                    .or_default()
                    .entry(v)
                    .or_default()
                    .push(edge.id);
                adj.entry(v)
                    .or_default()
                    .entry(u)
                    .or_default()
                    .push(edge.id);
            }
        }
    }

    let nodes: Vec<NodeId> = adj.keys().copied().collect();
    let total_nodes = nodes.len();
    let total_undirected_edges: usize = adj.values().map(BTreeMap::len).sum::<usize>() / 2;

    let mut disc: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut low: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut parent: BTreeMap<NodeId, Option<NodeId>> = BTreeMap::new();
    let mut art_branches: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut bridge_pairs: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();
    let mut timer = 0_usize;
    let mut components = 0_usize;

    // Iterative Tarjan DFS for articulation points and bridges (stack-overflow-safe on 25K+ graphs!).
    for &start in &nodes {
        if disc.contains_key(&start) {
            continue;
        }
        components += 1;
        timer += 1;
        disc.insert(start, timer);
        low.insert(start, timer);
        parent.insert(start, None);
        let init_nbs: Vec<NodeId> = adj
            .get(&start)
            .map_or_default(|m| m.keys().copied().collect());
        let mut stack = vec![SpofDfsFrame {
            u: start,
            neighbors: init_nbs,
            idx: 0,
            root_children: 0,
            child_splits: 0,
        }];

        while let Some(top) = stack.last_mut() {
            let u = top.u;
            if top.idx < top.neighbors.len() {
                let v = top.neighbors[top.idx];
                top.idx += 1;

                if let std::collections::btree_map::Entry::Vacant(entry) = disc.entry(v) {
                    top.root_children += 1;
                    timer += 1;
                    entry.insert(timer);
                    low.insert(v, timer);
                    parent.insert(v, Some(u));
                    let vnbs: Vec<NodeId> =
                        adj.get(&v).map_or_default(|m| m.keys().copied().collect());
                    stack.push(SpofDfsFrame {
                        u: v,
                        neighbors: vnbs,
                        idx: 0,
                        root_children: 0,
                        child_splits: 0,
                    });
                } else if parent.get(&u).copied().flatten() != Some(v) {
                    let dv = disc[&v];
                    let lu = low[&u];
                    if dv < lu {
                        low.insert(u, dv);
                    }
                }
            } else {
                let finished = stack.pop().expect("non-empty frame");
                let fu = finished.u;
                let is_root = parent.get(&fu).copied().flatten().is_none();
                if is_root {
                    if finished.root_children > 1 {
                        art_branches.insert(fu, finished.root_children);
                    }
                } else if finished.child_splits > 0 {
                    art_branches.insert(fu, finished.child_splits + 1);
                }

                if let Some(p_frame) = stack.last_mut() {
                    let pu = p_frame.u;
                    let low_fu = low[&fu];
                    let disc_pu = disc[&pu];
                    if low_fu < low[&pu] {
                        low.insert(pu, low_fu);
                    }
                    if low_fu >= disc_pu {
                        p_frame.child_splits += 1;
                    }
                    if low_fu > disc_pu {
                        let pair = if pu < fu { (pu, fu) } else { (fu, pu) };
                        bridge_pairs.insert(pair);
                    }
                }
            }
        }
    }

    let mut articulation_points: Vec<ArticulationNode> = art_branches
        .into_iter()
        .map(|(nid, branches)| {
            let title = store
                .node(nid)
                .map_or_else(|| nid.to_string(), |n| n.title.clone());
            let degree = adj.get(&nid).map_or(0, BTreeMap::len);
            ArticulationNode {
                node_id: nid,
                title,
                degree,
                separated_branches: branches,
            }
        })
        .collect();
    articulation_points.sort_by(|a, b| {
        b.separated_branches
            .cmp(&a.separated_branches)
            .then_with(|| b.degree.cmp(&a.degree))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let bridges: Vec<BridgeEdge> = bridge_pairs
        .into_iter()
        .map(|(u, v)| {
            let u_title = store
                .node(u)
                .map_or_else(|| u.to_string(), |n| n.title.clone());
            let v_title = store
                .node(v)
                .map_or_else(|| v.to_string(), |n| n.title.clone());
            let mut edge_ids = adj
                .get(&u)
                .and_then(|m| m.get(&v))
                .cloned()
                .unwrap_or_default();
            edge_ids.sort();
            edge_ids.dedup();
            BridgeEdge {
                u,
                v,
                u_title,
                v_title,
                edge_ids,
            }
        })
        .collect();

    let mut md = String::from("# Single Points of Failure (Articulation Points & Bridges)\n\n");
    let _ = writeln!(
        md,
        "- **Nodes:** {total_nodes} | **Undirected Edges:** {total_undirected_edges} | **Components:** {components}"
    );
    let _ = writeln!(
        md,
        "- **Articulation Points (Cut Vertices):** {} | **Bridge Edges:** {}\n",
        articulation_points.len(),
        bridges.len()
    );
    if !articulation_points.is_empty() {
        md.push_str("## Articulation Points\n");
        for ap in articulation_points.iter().take(15) {
            let _ = writeln!(
                md,
                "- **{}** (`{}`) — degree {}, splits into {} branches",
                ap.title, ap.node_id, ap.degree, ap.separated_branches
            );
        }
        md.push('\n');
    }
    if !bridges.is_empty() {
        md.push_str("## Bridge Edges\n");
        for b in bridges.iter().take(15) {
            let _ = writeln!(
                md,
                "- **{}** (`{}`) <-> **{}** (`{}`)",
                b.u_title, b.u, b.v_title, b.v
            );
        }
    }

    SpofReport {
        total_nodes,
        total_undirected_edges,
        connected_components: components,
        articulation_points,
        bridges,
        rendered: md,
    }
}

// =============================================================================
// 3. Bidirectional Belief-Weighted Dijkstra (`why_connected`)
// =============================================================================

/// Single grounded step along a shortest belief-weighted path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathHop {
    /// Departure node.
    pub from: NodeId,
    /// Arrival node.
    pub to: NodeId,
    /// Witness hyperedge ID.
    pub edge_id: EdgeId,
    /// Witness hyperedge kind.
    pub edge_kind: EdgeKind,
    /// Hop traversal cost (`lower = higher trust / stronger relation`).
    pub step_cost: f64,
    /// Projected Subjective Logic trust in `[0, 1]` for this step.
    pub trust: f64,
}

/// Result of [`why_connected`] explaining how two nodes connect with highest epistemic trust.
#[derive(Debug, Clone, Default)]
pub struct PathExplanation {
    /// Whether a connecting path was discovered.
    pub found: bool,
    /// Ordered node IDs from `source` to `target`.
    pub nodes: Vec<NodeId>,
    /// Grounded hyperedge hops linking consecutive nodes.
    pub hops: Vec<PathHop>,
    /// Cumulative path cost (`0.0` when `source == target`).
    pub total_cost: f64,
    /// Bottleneck (minimum) Subjective Logic trust along the path.
    pub min_trust: f64,
    /// Total frontier pops performed by bidirectional search.
    pub nodes_expanded: usize,
    /// Human- and agent-readable Markdown explanation.
    pub rendered: String,
}

#[derive(Debug, Clone, Copy)]
struct HeapItem {
    cost: f64,
    node: NodeId,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by cost, tie-break by NodeId.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Runs **Bidirectional Belief-Weighted Dijkstra** between `source` and `target` over
/// [`HypergraphStore`]. When `directed` is `false`, traverses hyperedge co-participation
/// symmetrically; when `directed` is `true`, respects hyperedge participant directionality.
#[must_use]
pub fn why_connected(
    store: &HypergraphStore,
    source: NodeId,
    target: NodeId,
    directed: bool,
    edge_kinds: &[EdgeKind],
) -> PathExplanation {
    if store.node(source).is_none() || store.node(target).is_none() {
        return PathExplanation {
            found: false,
            rendered: format!("No path: missing source `{source}` or target `{target}`.\n"),
            ..PathExplanation::default()
        };
    }
    if source == target {
        let trust = store
            .node(source)
            .map_or(1.0, |n| n.opinion.projected_probability());
        return PathExplanation {
            found: true,
            nodes: vec![source],
            hops: Vec::new(),
            total_cost: 0.0,
            min_trust: trust,
            nodes_expanded: 1,
            rendered: format!("`{source}` is identical to target `{target}` (0 hops).\n"),
        };
    }

    // Build weighted forward & reverse adjacency maps.
    let (fwd, rev) = build_weighted_projection(store, directed, edge_kinds);

    let mut dist_f: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut dist_b: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut prev_f: BTreeMap<NodeId, (NodeId, EdgeId, EdgeKind, f64, f64)> = BTreeMap::new();
    let mut next_b: BTreeMap<NodeId, (NodeId, EdgeId, EdgeKind, f64, f64)> = BTreeMap::new();
    let mut settled_f: BTreeSet<NodeId> = BTreeSet::new();
    let mut settled_b: BTreeSet<NodeId> = BTreeSet::new();

    let mut heap_f: BinaryHeap<HeapItem> = BinaryHeap::new();
    let mut heap_b: BinaryHeap<HeapItem> = BinaryHeap::new();

    dist_f.insert(source, 0.0);
    dist_b.insert(target, 0.0);
    heap_f.push(HeapItem {
        cost: 0.0,
        node: source,
    });
    heap_b.push(HeapItem {
        cost: 0.0,
        node: target,
    });

    let mut best_cost = f64::INFINITY;
    let mut meet_node: Option<NodeId> = None;
    let mut nodes_expanded = 0_usize;

    while !heap_f.is_empty() && !heap_b.is_empty() {
        let top_f = heap_f.peek().map_or(f64::INFINITY, |h| h.cost);
        let top_b = heap_b.peek().map_or(f64::INFINITY, |h| h.cost);
        if top_f + top_b >= best_cost {
            break;
        }

        if top_f <= top_b {
            let Some(HeapItem { cost: du, node: u }) = heap_f.pop() else {
                break;
            };
            if du > dist_f.get(&u).copied().unwrap_or(f64::INFINITY) {
                continue;
            }
            settled_f.insert(u);
            nodes_expanded += 1;

            if let Some(nbs) = fwd.get(&u) {
                for &(v, eid, ekind, w, tr) in nbs {
                    let cand = du + w;
                    if cand < dist_f.get(&v).copied().unwrap_or(f64::INFINITY) {
                        dist_f.insert(v, cand);
                        prev_f.insert(v, (u, eid, ekind, w, tr));
                        heap_f.push(HeapItem {
                            cost: cand,
                            node: v,
                        });
                        if let Some(&db) = dist_b.get(&v) {
                            let total = cand + db;
                            if total < best_cost {
                                best_cost = total;
                                meet_node = Some(v);
                            }
                        }
                    }
                }
            }
        } else {
            let Some(HeapItem { cost: du, node: u }) = heap_b.pop() else {
                break;
            };
            if du > dist_b.get(&u).copied().unwrap_or(f64::INFINITY) {
                continue;
            }
            settled_b.insert(u);
            nodes_expanded += 1;

            if let Some(nbs) = rev.get(&u) {
                for &(v, eid, ekind, w, tr) in nbs {
                    let cand = du + w;
                    if cand < dist_b.get(&v).copied().unwrap_or(f64::INFINITY) {
                        dist_b.insert(v, cand);
                        next_b.insert(v, (u, eid, ekind, w, tr));
                        heap_b.push(HeapItem {
                            cost: cand,
                            node: v,
                        });
                        if let Some(&df) = dist_f.get(&v) {
                            let total = df + cand;
                            if total < best_cost {
                                best_cost = total;
                                meet_node = Some(v);
                            }
                        }
                    }
                }
            }
        }
    }

    let Some(meet) = meet_node else {
        return PathExplanation {
            found: false,
            nodes_expanded,
            rendered: format!(
                "No path found between `{source}` and `{target}` (expanded {nodes_expanded} frontier nodes).\n"
            ),
            ..PathExplanation::default()
        };
    };

    // Reconstruct forward half: source -> ... -> meet.
    let mut left_hops: Vec<PathHop> = Vec::new();
    let mut cur = meet;
    while cur != source {
        let Some(&(p, eid, ekind, w, tr)) = prev_f.get(&cur) else {
            break;
        };
        left_hops.push(PathHop {
            from: p,
            to: cur,
            edge_id: eid,
            edge_kind: ekind,
            step_cost: w,
            trust: tr,
        });
        cur = p;
    }
    left_hops.reverse();

    // Reconstruct backward half: meet -> ... -> target.
    let mut right_hops: Vec<PathHop> = Vec::new();
    let mut cur = meet;
    while cur != target {
        let Some(&(nxt, eid, ekind, w, tr)) = next_b.get(&cur) else {
            break;
        };
        right_hops.push(PathHop {
            from: cur,
            to: nxt,
            edge_id: eid,
            edge_kind: ekind,
            step_cost: w,
            trust: tr,
        });
        cur = nxt;
    }

    let mut hops = left_hops;
    hops.extend(right_hops);
    let mut nodes = vec![source];
    let mut min_trust = 1.0_f64;
    for h in &hops {
        nodes.push(h.to);
        if h.trust < min_trust {
            min_trust = h.trust;
        }
    }

    let mut md = String::from("# Bidirectional Shortest Belief-Weighted Path\n\n");
    let _ = writeln!(
        md,
        "- **Hops:** {} | **Total Cost:** {:.3} | **Min Trust:** {:.2} | **Expanded:** {}\n",
        hops.len(),
        best_cost,
        min_trust,
        nodes_expanded
    );
    for (i, h) in hops.iter().enumerate() {
        let ft = store
            .node(h.from)
            .map_or_else(|| h.from.to_string(), |n| n.title.clone());
        let tt = store
            .node(h.to)
            .map_or_else(|| h.to.to_string(), |n| n.title.clone());
        let _ = writeln!(
            md,
            "{}. **{}** (`{}`) --[`{:?}` / `{}` | trust {:.2}]--> **{}** (`{}`)",
            i + 1,
            ft,
            h.from,
            h.edge_kind,
            h.edge_id,
            h.trust,
            tt,
            h.to
        );
    }

    PathExplanation {
        found: true,
        nodes,
        hops,
        total_cost: best_cost,
        min_trust,
        nodes_expanded,
        rendered: md,
    }
}

// =============================================================================
// 4. SCC Condensation DAG & Minimal Cycle-Breaker Feedback Edges
// =============================================================================

/// Recommended edge to remove to break a circular dependency cycle cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CycleBreakerEdge {
    /// Source node inside the cyclic SCC.
    pub from: NodeId,
    /// Target node inside the cyclic SCC.
    pub to: NodeId,
    /// Source title.
    pub from_title: String,
    /// Target title.
    pub to_title: String,
    /// Underlying hyperedge IDs.
    pub edge_ids: Vec<EdgeId>,
    /// Index of the cyclic SCC in `CondensationReport::sccs`.
    pub scc_index: usize,
}

/// SCC Condensation DAG + minimal cycle-breaking feedback arc set.
#[derive(Debug, Clone, Default)]
pub struct CondensationReport {
    /// Strongly connected components (each sorted by `NodeId`).
    pub sccs: Vec<Vec<NodeId>>,
    /// Directed DAG edges between distinct SCC indices `(src_scc, dst_scc)`.
    pub condensation_edges: Vec<(usize, usize)>,
    /// Number of non-trivial cyclic SCCs (`len >= 2`).
    pub cyclic_scc_count: usize,
    /// Minimal feedback edges whose removal makes the directed graph acyclic (DAG).
    pub cycle_breakers: Vec<CycleBreakerEdge>,
    /// Markdown summary.
    pub rendered: String,
}

/// Computes the SCC Condensation DAG and a greedy minimal **Feedback Arc Set** (`cycle_breakers`)
/// identifying the exact back-edges to sever to turn every cyclic SCC into a clean DAG!
#[must_use]
pub fn condensation_and_cycle_breakers(
    store: &HypergraphStore,
    edge_kinds: &[EdgeKind],
) -> CondensationReport {
    let (adj, edge_lookup) = build_directed_with_edges(store, edge_kinds);
    let all_nodes: Vec<NodeId> = adj.keys().copied().collect();

    // Tarjan SCC (iterative for stack safety).
    let mut index_counter = 0_usize;
    let mut indices: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut lowlink: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut on_stack: BTreeSet<NodeId> = BTreeSet::new();
    let mut tarjan_stack: Vec<NodeId> = Vec::new();
    let mut sccs: Vec<Vec<NodeId>> = Vec::new();

    for &start in &all_nodes {
        if indices.contains_key(&start) {
            continue;
        }
        let mut dfs: Vec<(NodeId, usize)> = vec![(start, 0)];
        indices.insert(start, index_counter);
        lowlink.insert(start, index_counter);
        index_counter += 1;
        tarjan_stack.push(start);
        on_stack.insert(start);

        while let Some((u, idx)) = dfs.last_mut() {
            let cur = *u;
            let nbs = adj.get(&cur).map_or(&[][..], Vec::as_slice);
            if *idx < nbs.len() {
                let v = nbs[*idx];
                *idx += 1;
                if let std::collections::btree_map::Entry::Vacant(entry) = indices.entry(v) {
                    entry.insert(index_counter);
                    lowlink.insert(v, index_counter);
                    index_counter += 1;
                    tarjan_stack.push(v);
                    on_stack.insert(v);
                    dfs.push((v, 0));
                } else if on_stack.contains(&v) {
                    let iv = indices[&v];
                    if iv < lowlink[&cur] {
                        lowlink.insert(cur, iv);
                    }
                }
            } else {
                let finished = dfs.pop().expect("non-empty").0;
                if let Some(&(parent, _)) = dfs.last() {
                    let lf = lowlink[&finished];
                    if lf < lowlink[&parent] {
                        lowlink.insert(parent, lf);
                    }
                }
                if lowlink[&finished] == indices[&finished] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack.remove(&w);
                        comp.push(w);
                        if w == finished {
                            break;
                        }
                    }
                    comp.sort();
                    sccs.push(comp);
                }
            }
        }
    }

    // Sort SCCs deterministically by smallest node ID.
    sccs.sort_by(|a, b| a.first().cmp(&b.first()));
    let mut node_to_scc: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (idx, comp) in sccs.iter().enumerate() {
        for &nid in comp {
            node_to_scc.insert(nid, idx);
        }
    }

    let mut cond_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (&u, nbs) in &adj {
        let su = node_to_scc[&u];
        for &v in nbs {
            let sv = node_to_scc[&v];
            if su != sv {
                cond_edges.insert((su, sv));
            }
        }
    }

    // For each cyclic SCC (size >= 2), compute Eades-Lin-Smyth greedy linear arrangement
    // (maximizing forward edges -> minimizing backward feedback edges to cut!).
    let mut cyclic_scc_count = 0_usize;
    let mut cycle_breakers: Vec<CycleBreakerEdge> = Vec::new();
    for (scc_idx, comp) in sccs.iter().enumerate() {
        if comp.len() < 2 {
            continue;
        }
        cyclic_scc_count += 1;
        let comp_set: BTreeSet<NodeId> = comp.iter().copied().collect();
        let mut remaining: BTreeSet<NodeId> = comp_set.clone();
        let mut left_order: Vec<NodeId> = Vec::new();
        let mut right_order: Vec<NodeId> = Vec::new();

        // Build internal adjacency within SCC.
        let mut in_deg: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut out_deg: BTreeMap<NodeId, usize> = BTreeMap::new();
        for &u in comp {
            in_deg.insert(u, 0);
            out_deg.insert(u, 0);
        }
        for &u in comp {
            if let Some(nbs) = adj.get(&u) {
                for &v in nbs {
                    if comp_set.contains(&v) && u != v {
                        *out_deg.entry(u).or_insert(0) += 1;
                        *in_deg.entry(v).or_insert(0) += 1;
                    }
                }
            }
        }

        // Eades-Lin-Smyth greedy feedback arc heuristic.
        while !remaining.is_empty() {
            // Pull sinks to right_order, sources to left_order, else max (out - in) to left_order.
            if let Some(&sink) = remaining.iter().find(|u| out_deg[u] == 0) {
                remaining.remove(&sink);
                right_order.push(sink);
                adjust_degrees(sink, &remaining, &adj, &mut in_deg, &mut out_deg);
            } else if let Some(&src) = remaining.iter().find(|u| in_deg[u] == 0) {
                remaining.remove(&src);
                left_order.push(src);
                adjust_degrees(src, &remaining, &adj, &mut in_deg, &mut out_deg);
            } else {
                let best = remaining
                    .iter()
                    .copied()
                    .max_by(|a, b| {
                        let da = out_deg[a].cast_signed() - in_deg[a].cast_signed();
                        let db = out_deg[b].cast_signed() - in_deg[b].cast_signed();
                        da.cmp(&db).then_with(|| b.cmp(a))
                    })
                    .expect("non-empty");
                remaining.remove(&best);
                left_order.push(best);
                adjust_degrees(best, &remaining, &adj, &mut in_deg, &mut out_deg);
            }
        }
        right_order.reverse();
        left_order.extend(right_order);

        let pos: BTreeMap<NodeId, usize> = left_order
            .iter()
            .enumerate()
            .map(|(i, &u)| (u, i))
            .collect();

        // Any edge (u -> v) with pos[u] >= pos[v] is a backward feedback edge!
        for &u in comp {
            if let Some(nbs) = adj.get(&u) {
                for &v in nbs {
                    if comp_set.contains(&v) && pos[&u] >= pos[&v] {
                        let from_title = store
                            .node(u)
                            .map_or_else(|| u.to_string(), |n| n.title.clone());
                        let to_title = store
                            .node(v)
                            .map_or_else(|| v.to_string(), |n| n.title.clone());
                        let edge_ids = edge_lookup.get(&(u, v)).cloned().unwrap_or_default();
                        cycle_breakers.push(CycleBreakerEdge {
                            from: u,
                            to: v,
                            from_title,
                            to_title,
                            edge_ids,
                            scc_index: scc_idx,
                        });
                    }
                }
            }
        }
    }

    let mut md = String::from("# SCC Condensation DAG & Minimal Cycle-Breakers\n\n");
    let _ = writeln!(
        md,
        "- **Total SCCs:** {} | **Cyclic SCCs:** {} | **Condensation DAG Edges:** {} | **Recommended Cycle-Breaker Cuts:** {}\n",
        sccs.len(),
        cyclic_scc_count,
        cond_edges.len(),
        cycle_breakers.len()
    );
    for cb in &cycle_breakers {
        let _ = writeln!(
            md,
            "- Cut **{}** (`{}`) -> **{}** (`{}`) [SCC #{}]",
            cb.from_title, cb.from, cb.to_title, cb.to, cb.scc_index
        );
    }

    CondensationReport {
        sccs,
        condensation_edges: cond_edges.into_iter().collect(),
        cyclic_scc_count,
        cycle_breakers,
        rendered: md,
    }
}

fn adjust_degrees(
    removed: NodeId,
    remaining: &BTreeSet<NodeId>,
    adj: &BTreeMap<NodeId, Vec<NodeId>>,
    in_deg: &mut BTreeMap<NodeId, usize>,
    out_deg: &mut BTreeMap<NodeId, usize>,
) {
    if let Some(nbs) = adj.get(&removed) {
        for &v in nbs {
            if remaining.contains(&v)
                && let Some(d) = in_deg.get_mut(&v)
            {
                *d = d.saturating_sub(1);
            }
        }
    }
    for &u in remaining {
        if adj.get(&u).is_some_and(|nbs| nbs.contains(&removed))
            && let Some(d) = out_deg.get_mut(&u)
        {
            *d = d.saturating_sub(1);
        }
    }
}

// =============================================================================
// Shared Projection Helpers over Typed Bi-Temporal Hyperedges
// =============================================================================

fn is_live_node(n: &crate::model::Node) -> bool {
    matches!(n.status, NodeStatus::Active | NodeStatus::Disputed)
}

fn edge_allowed(kind: EdgeKind, filter: &[EdgeKind]) -> bool {
    if !filter.is_empty() {
        return filter.contains(&kind);
    }
    !matches!(kind, EdgeKind::Contradicts | EdgeKind::SkillFailsUnder)
}

fn is_source_role(role: ParticipantRole) -> bool {
    matches!(
        role,
        ParticipantRole::Subject
            | ParticipantRole::Source
            | ParticipantRole::Procedure
            | ParticipantRole::Newer
    )
}

fn is_target_role(role: ParticipantRole) -> bool {
    matches!(
        role,
        ParticipantRole::Object
            | ParticipantRole::Precondition
            | ParticipantRole::Context
            | ParticipantRole::Output
            | ParticipantRole::Older
    )
}

fn directed_pairs_of_edge(
    edge: &crate::model::Hyperedge,
    live: &BTreeSet<NodeId>,
) -> Vec<(NodeId, NodeId)> {
    let mut sources: Vec<NodeId> = Vec::new();
    let mut targets: Vec<NodeId> = Vec::new();
    for p in &edge.participants {
        if !live.contains(&p.node) {
            continue;
        }
        if is_source_role(p.role) {
            sources.push(p.node);
        } else if is_target_role(p.role) {
            targets.push(p.node);
        }
    }
    let mut pairs = Vec::new();
    if !sources.is_empty() && !targets.is_empty() {
        for &s in &sources {
            for &t in &targets {
                if s != t {
                    pairs.push((s, t));
                }
            }
        }
    } else {
        // Fallback for symmetric/unroled edges: chain consecutive participants.
        let ids: Vec<NodeId> = edge
            .participants
            .iter()
            .map(|p| p.node)
            .filter(|id| live.contains(id))
            .collect();
        for w in ids.windows(2) {
            if w[0] != w[1] {
                pairs.push((w[0], w[1]));
            }
        }
    }
    pairs
}

type AdjMap = BTreeMap<NodeId, Vec<NodeId>>;

fn build_directed_projection(store: &HypergraphStore, edge_kinds: &[EdgeKind]) -> (AdjMap, AdjMap) {
    let mut live: BTreeSet<NodeId> = BTreeSet::new();
    let mut fwd: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    let mut rev: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    for n in store.nodes() {
        if is_live_node(n) {
            live.insert(n.id);
            fwd.entry(n.id).or_default();
            rev.entry(n.id).or_default();
        }
    }
    for edge in store.edges() {
        if !edge_allowed(edge.kind, edge_kinds) {
            continue;
        }
        for (u, v) in directed_pairs_of_edge(edge, &live) {
            fwd.entry(u).or_default().insert(v);
            rev.entry(v).or_default().insert(u);
        }
    }
    (
        fwd.into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        rev.into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
    )
}

fn build_directed_with_edges(
    store: &HypergraphStore,
    edge_kinds: &[EdgeKind],
) -> (AdjMap, BTreeMap<(NodeId, NodeId), Vec<EdgeId>>) {
    let mut live: BTreeSet<NodeId> = BTreeSet::new();
    let mut fwd: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    let mut lookup: BTreeMap<(NodeId, NodeId), Vec<EdgeId>> = BTreeMap::new();
    for n in store.nodes() {
        if is_live_node(n) {
            live.insert(n.id);
            fwd.entry(n.id).or_default();
        }
    }
    for edge in store.edges() {
        if !edge_allowed(edge.kind, edge_kinds) {
            continue;
        }
        for (u, v) in directed_pairs_of_edge(edge, &live) {
            fwd.entry(u).or_default().insert(v);
            lookup.entry((u, v)).or_default().push(edge.id);
        }
    }
    for eids in lookup.values_mut() {
        eids.sort();
        eids.dedup();
    }
    (
        fwd.into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        lookup,
    )
}

type WeightedAdj = BTreeMap<NodeId, Vec<(NodeId, EdgeId, EdgeKind, f64, f64)>>;

fn build_weighted_projection(
    store: &HypergraphStore,
    directed: bool,
    edge_kinds: &[EdgeKind],
) -> (WeightedAdj, WeightedAdj) {
    let mut live: BTreeSet<NodeId> = BTreeSet::new();
    let mut trusts: BTreeMap<NodeId, f64> = BTreeMap::new();
    for n in store.nodes() {
        if is_live_node(n) {
            live.insert(n.id);
            trusts.insert(n.id, n.opinion.projected_probability().clamp(0.05, 1.0));
        }
    }

    let mut fwd: WeightedAdj = BTreeMap::new();
    let mut rev: WeightedAdj = BTreeMap::new();

    for edge in store.edges() {
        if !edge_allowed(edge.kind, edge_kinds) {
            continue;
        }
        let edge_trust = edge.opinion.projected_probability().clamp(0.05, 1.0);
        if directed {
            for (u, v) in directed_pairs_of_edge(edge, &live) {
                let tu = trusts.get(&u).copied().unwrap_or(0.5);
                let tv = trusts.get(&v).copied().unwrap_or(0.5);
                let step_trust = (edge_trust * (tu * tv).sqrt()).clamp(0.05, 1.0);
                // Strictly positive cost in [0.45, 2.0]: higher trust = lower traversal cost!
                let cost = (1.55 - 1.10 * step_trust).max(0.25);
                fwd.entry(u)
                    .or_default()
                    .push((v, edge.id, edge.kind, cost, step_trust));
                rev.entry(v)
                    .or_default()
                    .push((u, edge.id, edge.kind, cost, step_trust));
            }
        } else {
            let parts: Vec<NodeId> = edge
                .participants
                .iter()
                .map(|p| p.node)
                .filter(|id| live.contains(id))
                .collect();
            if parts.len() < 2 || parts.len() > 32 {
                continue;
            }
            for i in 0..parts.len() {
                for j in (i + 1)..parts.len() {
                    let u = parts[i];
                    let v = parts[j];
                    if u == v {
                        continue;
                    }
                    let tu = trusts.get(&u).copied().unwrap_or(0.5);
                    let tv = trusts.get(&v).copied().unwrap_or(0.5);
                    let step_trust = (edge_trust * (tu * tv).sqrt()).clamp(0.05, 1.0);
                    let cost = (1.55 - 1.10 * step_trust).max(0.25);
                    fwd.entry(u)
                        .or_default()
                        .push((v, edge.id, edge.kind, cost, step_trust));
                    fwd.entry(v)
                        .or_default()
                        .push((u, edge.id, edge.kind, cost, step_trust));
                    rev.entry(v)
                        .or_default()
                        .push((u, edge.id, edge.kind, cost, step_trust));
                    rev.entry(u)
                        .or_default()
                        .push((v, edge.id, edge.kind, cost, step_trust));
                }
            }
        }
    }
    (fwd, rev)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BiTemporal, NodeDraft, NodeKind, Opinion, Participant, SourceTrust, Timestamp,
    };

    fn add_entity(store: &mut HypergraphStore, title: &str, trust: SourceTrust) -> NodeId {
        let now = Timestamp(100);
        store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, title, title, now).with_trust(trust, 0.9),
        )
    }

    fn link(store: &mut HypergraphStore, u: NodeId, v: NodeId, kind: EdgeKind, op: Opinion) {
        let now = Timestamp(100);
        let _ = store.add_hyperedge(
            kind,
            kind.as_str(),
            vec![
                Participant::new(u, ParticipantRole::Subject),
                Participant::new(v, ParticipantRole::Object),
            ],
            1.0,
            op,
            BiTemporal::new(now, now),
        );
    }

    #[test]
    fn dominators_spof_bidirectional_dijkstra_and_cycle_breakers_are_exact() {
        let mut store = HypergraphStore::default();
        let entry = add_entity(&mut store, "EntryRouter", SourceTrust::CuratedWiki);
        let auth = add_entity(&mut store, "AuthGuard", SourceTrust::VerifiedTest);
        let svc_a = add_entity(&mut store, "BillingSvc", SourceTrust::VerifiedTest);
        let svc_b = add_entity(&mut store, "LegacySvc", SourceTrust::Unverified);
        let db = add_entity(&mut store, "PostgresPool", SourceTrust::VerifiedTest);
        let leaf = add_entity(&mut store, "AuditLog", SourceTrust::VerifiedTest);

        let hi = Opinion::from_evidence(10.0, 0.0, 0.5);
        let lo = Opinion::from_evidence(1.0, 5.0, 0.5);

        // Diamond through AuthGuard (strictly dominates svc_a, svc_b, db, leaf!)
        // Bridge: EntryRouter <-> AuthGuard and PostgresPool <-> AuditLog!
        link(&mut store, entry, auth, EdgeKind::CodeCalls, hi);
        link(&mut store, auth, svc_a, EdgeKind::CodeCalls, hi);
        link(&mut store, auth, svc_b, EdgeKind::CodeCalls, lo);
        link(&mut store, svc_a, db, EdgeKind::CodeCalls, hi);
        link(&mut store, svc_b, db, EdgeKind::CodeCalls, lo);
        link(&mut store, db, leaf, EdgeKind::CodeCalls, hi);
        // Add a cycle: db -> svc_a (forming SCC {svc_a, db})!
        link(&mut store, db, svc_a, EdgeKind::CodeCalls, hi);

        // 1. Dominators: AuthGuard MUST strictly dominate svc_a, svc_b, db, and leaf (4 nodes)!
        let dom = compute_dominators(&store, &[entry], &[EdgeKind::CodeCalls]);
        assert!(dom.dominates(auth, db));
        assert!(dom.dominates(auth, leaf));
        assert!(!dom.dominates(svc_a, db)); // svc_b provides alternate route to db!
        assert_eq!(dom.dominated_subtree(auth).len(), 4);

        // 2. Tarjan Articulation Points & Bridges:
        // Removing AuthGuard splits EntryRouter from {svc_a, svc_b, db, leaf};
        // Removing PostgresPool splits AuditLog from the rest!
        let spof = find_spof(&store, &[EdgeKind::CodeCalls]);
        let ap_ids: BTreeSet<NodeId> = spof.articulation_points.iter().map(|a| a.node_id).collect();
        assert!(ap_ids.contains(&auth));
        assert!(ap_ids.contains(&db));
        assert!(!ap_ids.contains(&svc_a)); // redundant via svc_b!
        assert_eq!(spof.bridges.len(), 2); // (entry, auth) and (db, leaf)

        // 3. Bidirectional Belief-Weighted Dijkstra:
        // Must pick high-trust path Entry -> Auth -> BillingSvc -> PostgresPool -> AuditLog
        // instead of low-trust LegacySvc!
        let path = why_connected(&store, entry, leaf, true, &[EdgeKind::CodeCalls]);
        assert!(path.found);
        assert_eq!(path.nodes, vec![entry, auth, svc_a, db, leaf]);

        // 4. Condensation DAG & Cycle-Breakers:
        // Must detect the single cyclic SCC {svc_a, db} and recommend cutting 1 edge!
        let cond = condensation_and_cycle_breakers(&store, &[EdgeKind::CodeCalls]);
        assert_eq!(cond.cyclic_scc_count, 1);
        assert_eq!(cond.cycle_breakers.len(), 1);
    }
}
