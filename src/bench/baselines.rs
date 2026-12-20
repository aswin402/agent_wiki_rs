//! Comparative baseline retrieval & packing systems representing common agent harness architectures:
//! - `FlatBM25`: SQLite FTS5 / flat lexical retrieval + naive L2 budget truncation.
//! - `HybridRRF`: BM25 + subword semantic RRF (QMD-style) + greedy rank packing.
//! - `BinaryGraphPPR`: Vanilla clique-expanded binary graph PPR without AGM revision,
//!   hub dampening, supersession forwarding, skill bandits, or submodular packing.

use std::collections::BTreeMap;

use crate::graph::HypergraphStore;
use crate::model::{NodeId, NodeKind, NodeStatus, ResolutionTier};
use crate::retrieval::lexical::LexicalIndex;
use crate::retrieval::packer::{ContextPacket, PackedEntry};

/// Identifier for a benchmarked retrieval/packing architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaselineKind {
    /// Flat BM25+ across all notes (ignores temporal status, graph hops, bandits).
    FlatBm25,
    /// Hybrid BM25+ + subword trigram RRF (ignores graph hops, AGM, bandits).
    HybridRrf,
    /// Vanilla clique-expanded binary-graph PPR (no hub norm, no supersession forwarding, no bandits).
    BinaryGraphPpr,
}

impl BaselineKind {
    /// Display name for benchmark comparison tables.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FlatBm25 => "FlatBM25 (FTS5-like)",
            Self::HybridRrf => "HybridRRF (QMD-like)",
            Self::BinaryGraphPpr => "BinaryGraphPPR (GraphRAG-like)",
        }
    }
}

/// Runs a baseline search returning ranked `(NodeId, score)` pairs.
#[must_use]
pub fn baseline_search(
    kind: BaselineKind,
    store: &HypergraphStore,
    lexical: &LexicalIndex,
    query: &str,
    tags: &[String],
    kind_filter: &[NodeKind],
    top_k: usize,
) -> Vec<(NodeId, f64)> {
    let signals = lexical.score_query(store, query, tags, None);

    let scores: BTreeMap<NodeId, f64> = match kind {
        BaselineKind::FlatBm25 => signals.into_iter().map(|(id, s)| (id, s.bm25)).collect(),
        BaselineKind::HybridRrf => signals.into_iter().map(|(id, s)| (id, s.fused)).collect(),
        BaselineKind::BinaryGraphPpr => {
            let seeds: BTreeMap<NodeId, f64> =
                signals.iter().map(|(&id, s)| (id, s.bm25)).collect();
            let ppr = run_vanilla_binary_ppr(store, &seeds, 0.80, 16);
            let mut merged = BTreeMap::new();
            for node in store.nodes() {
                let bm = signals.get(&node.id).map_or(0.0, |s| s.bm25);
                let gp = ppr.get(&node.id).copied().unwrap_or(0.0);
                let val = 0.50 * bm + 0.50 * gp;
                if val > 1e-6 {
                    merged.insert(node.id, val);
                }
            }
            merged
        }
    };

    let mut ranked: Vec<(NodeId, f64)> = scores
        .into_iter()
        .filter(|&(id, s)| {
            s > 1e-6
                && store.node(id).is_some_and(|n| {
                    n.status != NodeStatus::Archived
                        && n.kind != NodeKind::Episode
                        && (kind_filter.is_empty() || kind_filter.contains(&n.kind))
                })
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_k);
    ranked
}

/// Naive rank-order context packing (standard RAG top-k truncation under a token budget).
#[must_use]
pub fn baseline_pack(
    kind: BaselineKind,
    store: &HypergraphStore,
    lexical: &LexicalIndex,
    query: &str,
    tags: &[String],
    token_budget: usize,
) -> ContextPacket {
    let ranked = baseline_search(kind, store, lexical, query, tags, &[], 32);
    let mut entries = Vec::new();
    let mut used = 0_usize;

    for (nid, score) in ranked {
        let Some(node) = store.node(nid) else {
            continue;
        };
        let l2_cost = node.content.token_cost(ResolutionTier::L2);
        if used + l2_cost <= token_budget {
            entries.push(PackedEntry {
                node_id: nid,
                kind: node.kind,
                tier: ResolutionTier::L2,
                tokens: l2_cost,
                score,
                text: node.content.text(ResolutionTier::L2).to_string(),
                pitfall_warnings: Vec::new(),
            });
            used += l2_cost;
        } else if kind == BaselineKind::HybridRrf {
            // HybridRRF baseline tries falling back to L1 if L2 doesn't fit.
            let l1_cost = node.content.token_cost(ResolutionTier::L1);
            if used + l1_cost <= token_budget {
                entries.push(PackedEntry {
                    node_id: nid,
                    kind: node.kind,
                    tier: ResolutionTier::L1,
                    tokens: l1_cost,
                    score,
                    text: node.content.text(ResolutionTier::L1).to_string(),
                    pitfall_warnings: Vec::new(),
                });
                used += l1_cost;
            }
        }
    }

    ContextPacket {
        entries,
        total_tokens: used,
        token_budget,
        objective_value: 0.0,
        conflict_alerts: Vec::new(),
        stable_prefix_hash: 0,
        stable_prefix_tokens: 0,
        tokens_saved_by_dedup: 0,
        rendered: String::new(),
    }
}

/// Vanilla clique-expanded binary graph PPR (no hyperedge-size normalization, no hub dampening,
/// no bi-temporal filtering, no supersession directionality).
fn run_vanilla_binary_ppr(
    store: &HypergraphStore,
    seeds: &BTreeMap<NodeId, f64>,
    alpha: f64,
    iterations: usize,
) -> BTreeMap<NodeId, f64> {
    let ids: Vec<NodeId> = store.nodes().map(|n| n.id).collect();
    let n = ids.len();
    if n == 0 || seeds.is_empty() {
        return BTreeMap::new();
    }
    let mut to_idx = BTreeMap::new();
    for (i, &id) in ids.iter().enumerate() {
        to_idx.insert(id, i);
    }

    let mut teleport = vec![0.0_f64; n];
    let mut sum = 0.0;
    for (&id, &s) in seeds {
        if let Some(&i) = to_idx.get(&id)
            && s > 0.0
        {
            teleport[i] = s;
            sum += s;
        }
    }
    if sum <= 1e-12 {
        return BTreeMap::new();
    }
    for v in &mut teleport {
        *v /= sum;
    }

    // Clique-expand every edge uniformly into undirected binary adjacency.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for edge in store.edges() {
        let members: Vec<usize> = edge
            .participants
            .iter()
            .filter_map(|p| to_idx.get(&p.node).copied())
            .collect();
        for &u in &members {
            for &v in &members {
                if u != v {
                    adj[u].push(v);
                }
            }
        }
    }

    let mut pi = teleport.clone();
    let mut next = vec![0.0_f64; n];
    for _ in 0..iterations {
        for i in 0..n {
            next[i] = (1.0 - alpha) * teleport[i];
        }
        for u in 0..n {
            if adj[u].is_empty() {
                for i in 0..n {
                    next[i] += alpha * pi[u] * teleport[i];
                }
            } else {
                let share = alpha * pi[u] / adj[u].len() as f64;
                for &v in &adj[u] {
                    next[v] += share;
                }
            }
        }
        std::mem::swap(&mut pi, &mut next);
    }

    let max_v = pi.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
    ids.into_iter()
        .enumerate()
        .map(|(i, id)| (id, (pi[i] / max_v).clamp(0.0, 1.0)))
        .collect()
}
