//! Pure-`std` Scalar-Quantized `Int8` HNSW (Hierarchical Navigable Small World) Vector Index
//! & Zero-Allocation Generation-Stamped ANN Search (pure `std` Rust, zero external crates).
//!
//! Enables sub-millisecond hybrid **Dense Vector + Hypergraph** retrieval at 25K–100K+ passages:
//! - **4× Memory Compression (`Int8` Quantization):** Symmetric per-vector scalar quantization
//!   on L2-normalized embeddings with tight `i32` dot-product loops that LLVM auto-vectorizes.
//! - **Deterministic Multi-Layer HNSW Graph:** Reproducible `SplitMix64`-seeded level hierarchy,
//!   greedy upper-layer descent, `ef_search` beam exploration at Layer 0, and generation-stamped
//!   `visited` tracking (zero per-query `HashSet` allocations!).
//! - **Tombstone-Safe Upsert/Remove & Store Sync:** Seamlessly indexes external embeddings
//!   (`Ollama` / `OpenAI` / `BGE` / `Jina` stored in `Node::embedding`) OR built-in fast $O(|text|)$
//!   signed random-projection embeddings (`local_dense_embed`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use crate::graph::HypergraphStore;
use crate::model::{NodeId, NodeStatus};
use crate::retrieval::semantic::expand_dev_synonym_terms;
use crate::retrieval::tokenizer::for_each_token;

/// Hyperparameters for [`HnswIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HnswConfig {
    /// Maximum bidirectional neighbors per node on upper layers (`layer >= 1`, default `12`).
    pub m: usize,
    /// Maximum bidirectional neighbors per node on base layer (`layer == 0`, default `24`).
    pub m_max0: usize,
    /// Dynamic candidate beam width during graph construction (default `48`).
    pub ef_construction: usize,
    /// Default dynamic candidate beam width during online search (default `48`).
    pub ef_search: usize,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 12,
            m_max0: 24,
            ef_construction: 48,
            ef_search: 48,
        }
    }
}

/// Scalar-quantized L2-normalized embedding (`4×` smaller than `f32`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedVec {
    /// Quantized signed 8-bit coordinates in `[-127, 127]`.
    pub data: Vec<i8>,
    /// Dequantization scale (`max_abs / 127.0`).
    pub scale: f32,
}

impl QuantizedVec {
    /// L2-normalizes `raw` and quantizes symmetrically into `i8` coordinates.
    #[must_use]
    pub fn from_f32(raw: &[f32]) -> Self {
        let norm_sq: f32 = raw.iter().map(|&v| v * v).sum();
        if norm_sq <= 1e-12 || raw.is_empty() {
            return Self {
                data: vec![0_i8; raw.len()],
                scale: 0.0,
            };
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        let mut max_abs = 0.0_f32;
        for &v in raw {
            let nv = (v * inv_norm).abs();
            if nv > max_abs {
                max_abs = nv;
            }
        }
        if max_abs <= 1e-12 {
            return Self {
                data: vec![0_i8; raw.len()],
                scale: 0.0,
            };
        }
        let scale = max_abs / 127.0;
        let inv_scale = 127.0 / max_abs;
        let data: Vec<i8> = raw
            .iter()
            .map(|&v| {
                let q = (v * inv_norm * inv_scale).round().clamp(-127.0, 127.0);
                q as i8
            })
            .collect();
        Self { data, scale }
    }

    /// Fast approximate cosine similarity via `i32` inner product (LLVM auto-vectorizable).
    #[inline]
    #[must_use]
    pub fn cosine(&self, other: &Self) -> f32 {
        if self.scale == 0.0 || other.scale == 0.0 || self.data.len() != other.data.len() {
            return 0.0;
        }
        let mut dot = 0_i32;
        for (&a, &b) in self.data.iter().zip(other.data.iter()) {
            dot += i32::from(a) * i32::from(b);
        }
        (dot as f32 * self.scale * other.scale).clamp(-1.0, 1.0)
    }

    /// Approximate raw byte footprint of this quantized vector.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len() + std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone)]
struct HnswNode {
    node_id: NodeId,
    vec: QuantizedVec,
    /// `neighbors[layer]` holds internal slot indices sorted descending by similarity.
    neighbors: Vec<Vec<usize>>,
    deleted: bool,
}

#[derive(Debug, Clone, Copy)]
struct ScoredSlot {
    sim: f32,
    slot: usize,
}

impl PartialEq for ScoredSlot {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.sim.to_bits() == other.sim.to_bits()
    }
}

impl Eq for ScoredSlot {}

impl PartialOrd for ScoredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Max-heap ordering by highest similarity (deterministic tie-break by lower slot index).
impl Ord for ScoredSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sim
            .total_cmp(&other.sim)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

/// Min-heap wrapper (lowest similarity popped first to maintain top-`ef` result set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MinScoredSlot(ScoredSlot);

impl PartialOrd for MinScoredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinScoredSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0)
    }
}

/// Pure-Rust multi-layer `Int8`-quantized HNSW Approximate Nearest Neighbor index.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    cfg: HnswConfig,
    dim: usize,
    nodes: Vec<HnswNode>,
    id_to_slot: BTreeMap<NodeId, usize>,
    entry_point: Option<usize>,
    max_layer: usize,
    active_count: usize,
    /// Revision watermark when synced against a [`HypergraphStore`].
    synced_revision: Option<u64>,
    /// Reusable visited-stamp array (eliminates per-query `HashSet` heap allocations).
    visited: Vec<u32>,
    visit_epoch: u32,
}

impl Default for HnswIndex {
    fn default() -> Self {
        Self::new(HnswConfig::default())
    }
}

impl HnswIndex {
    /// Creates an empty HNSW index with the given hyperparameters.
    #[must_use]
    pub fn new(cfg: HnswConfig) -> Self {
        Self {
            cfg,
            dim: 0,
            nodes: Vec::new(),
            id_to_slot: BTreeMap::new(),
            entry_point: None,
            max_layer: 0,
            active_count: 0,
            synced_revision: None,
            visited: Vec::new(),
            visit_epoch: 0,
        }
    }

    /// Number of active (non-deleted) vectors currently indexed.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.active_count
    }

    /// Returns `true` when no active vectors are indexed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    /// Vector dimensionality (`0` until first vector is inserted).
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Total quantized vector payload bytes across active nodes.
    #[must_use]
    pub fn quantized_payload_bytes(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| n.vec.bytes())
            .sum()
    }

    /// Clears all indexed vectors and graph layers.
    pub fn clear(&mut self) {
        self.dim = 0;
        self.nodes.clear();
        self.id_to_slot.clear();
        self.entry_point = None;
        self.max_layer = 0;
        self.active_count = 0;
        self.synced_revision = None;
        self.visited.clear();
        self.visit_epoch = 0;
    }

    /// Synchronizes all active nodes carrying explicit `node.embedding` vectors from `store`.
    pub fn sync_store_embeddings(&mut self, store: &HypergraphStore) {
        let rev = store.revision();
        if self.synced_revision == Some(rev) {
            return;
        }
        self.clear();
        for node in store.nodes() {
            if node.status == NodeStatus::Active
                && let Some(ref emb) = node.embedding
                && !emb.is_empty()
            {
                self.upsert(node.id, emb);
            }
        }
        self.synced_revision = Some(rev);
    }

    /// Inserts or replaces the vector associated with `node_id`.
    pub fn upsert(&mut self, node_id: NodeId, raw: &[f32]) {
        if raw.is_empty() {
            return;
        }
        if self.dim == 0 {
            self.dim = raw.len();
        } else if raw.len() != self.dim {
            return;
        }

        if let Some(old_slot) = self.id_to_slot.remove(&node_id)
            && !self.nodes[old_slot].deleted
        {
            self.nodes[old_slot].deleted = true;
            self.active_count = self.active_count.saturating_sub(1);
        }

        let qvec = QuantizedVec::from_f32(raw);
        let level = deterministic_level(node_id.0, self.cfg.m.max(2));
        let new_slot = self.nodes.len();
        self.nodes.push(HnswNode {
            node_id,
            vec: qvec,
            neighbors: vec![Vec::new(); level + 1],
            deleted: false,
        });
        self.visited.push(0);
        self.id_to_slot.insert(node_id, new_slot);
        self.active_count += 1;

        let Some(mut cur_ep) = self.entry_point else {
            self.entry_point = Some(new_slot);
            self.max_layer = level;
            return;
        };

        let target_vec = self.nodes[new_slot].vec.clone();
        let top_layer = self.max_layer;

        // 1. Greedy descent from `top_layer` down to `level + 1` (`ef = 1`).
        for lc in ((level + 1)..=top_layer).rev() {
            cur_ep = self.greedy_search_layer(&target_vec, cur_ep, lc);
        }

        // 2. Bidirectional linking from `min(level, top_layer)` down to layer `0`.
        let connect_top = level.min(top_layer);
        for lc in (0..=connect_top).rev() {
            let candidates =
                self.search_layer(&target_vec, cur_ep, self.cfg.ef_construction.max(8), lc);
            if let Some(best) = candidates.first() {
                cur_ep = best.slot;
            }
            let max_deg = if lc == 0 { self.cfg.m_max0 } else { self.cfg.m };

            let chosen: Vec<usize> = select_neighbors_heuristic(&self.nodes, &candidates, max_deg);
            self.nodes[new_slot].neighbors[lc].clone_from(&chosen);

            for (nb_rank, &nb) in chosen.iter().enumerate() {
                if lc >= self.nodes[nb].neighbors.len() {
                    continue;
                }
                if !self.nodes[nb].neighbors[lc].contains(&new_slot) {
                    self.nodes[nb].neighbors[lc].push(new_slot);
                }
                if self.nodes[nb].neighbors[lc].len() > max_deg {
                    let nb_vec = self.nodes[nb].vec.clone();
                    let mut scored: Vec<ScoredSlot> = self.nodes[nb].neighbors[lc]
                        .iter()
                        .map(|&s| ScoredSlot {
                            sim: nb_vec.cosine(&self.nodes[s].vec),
                            slot: s,
                        })
                        .collect();
                    scored.sort_by(|a, b| b.cmp(a));
                    let mut pruned = select_neighbors_heuristic(&self.nodes, &scored, max_deg);
                    // Guarantee reachability for outlier inserts: keep reverse edge on top-2 closest hosts.
                    if nb_rank < 2 && !pruned.contains(&new_slot) && !pruned.is_empty() {
                        let last = pruned.len() - 1;
                        pruned[last] = new_slot;
                    }
                    self.nodes[nb].neighbors[lc] = pruned;
                }
            }
        }

        if level > self.max_layer {
            self.entry_point = Some(new_slot);
            self.max_layer = level;
        }
    }

    /// Lazily deletes `node_id` from search results.
    pub fn remove(&mut self, node_id: NodeId) -> bool {
        if let Some(slot) = self.id_to_slot.remove(&node_id)
            && !self.nodes[slot].deleted
        {
            self.nodes[slot].deleted = true;
            self.active_count = self.active_count.saturating_sub(1);
            return true;
        }
        false
    }

    /// Runs approximate nearest neighbor search returning up to `top_k` `(NodeId, cosine_sim)` pairs.
    #[must_use]
    pub fn search(
        &mut self,
        query: &[f32],
        top_k: usize,
        ef_override: Option<usize>,
    ) -> Vec<(NodeId, f32)> {
        if self.active_count == 0 || top_k == 0 || query.len() != self.dim {
            return Vec::new();
        }
        let Some(mut cur_ep) = self.entry_point else {
            return Vec::new();
        };
        let qvec = QuantizedVec::from_f32(query);
        if qvec.scale == 0.0 {
            return Vec::new();
        }

        for lc in (1..=self.max_layer).rev() {
            cur_ep = self.greedy_search_layer(&qvec, cur_ep, lc);
        }

        let base_ef = ef_override
            .unwrap_or(self.cfg.ef_search)
            .max(top_k.saturating_mul(2))
            .max(16);
        // Dynamically widen `ef` under heavy tombstone churn so high delete ratios still return `top_k` live hits!
        let churn_mult = (self.nodes.len() / self.active_count.max(1)).clamp(1, 4);
        let ef = base_ef.saturating_mul(churn_mult);
        let candidates = self.search_layer(&qvec, cur_ep, ef, 0);

        let mut results: Vec<(NodeId, f32)> = candidates
            .into_iter()
            .filter_map(|c| {
                let n = &self.nodes[c.slot];
                (!n.deleted).then_some((n.node_id, c.sim))
            })
            .collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(top_k);
        results
    }

    /// Exact brute-force scan over quantized vectors (useful for benchmarking recall vs HNSW).
    #[must_use]
    pub fn search_exact(&self, query: &[f32], top_k: usize) -> Vec<(NodeId, f32)> {
        if self.active_count == 0 || top_k == 0 || query.len() != self.dim {
            return Vec::new();
        }
        let qvec = QuantizedVec::from_f32(query);
        if qvec.scale == 0.0 {
            return Vec::new();
        }
        let mut results: Vec<(NodeId, f32)> = self
            .nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| (n.node_id, qvec.cosine(&n.vec)))
            .collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(top_k);
        results
    }

    fn next_epoch(&mut self) -> u32 {
        self.visit_epoch = self.visit_epoch.wrapping_add(1);
        if self.visit_epoch == 0 {
            self.visited.fill(0);
            self.visit_epoch = 1;
        }
        self.visit_epoch
    }

    fn greedy_search_layer(&self, query: &QuantizedVec, mut cur: usize, layer: usize) -> usize {
        let mut cur_sim = query.cosine(&self.nodes[cur].vec);
        loop {
            let mut improved = false;
            if layer < self.nodes[cur].neighbors.len() {
                for &nb in &self.nodes[cur].neighbors[layer] {
                    let s = query.cosine(&self.nodes[nb].vec);
                    if s > cur_sim {
                        cur_sim = s;
                        cur = nb;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        cur
    }

    fn search_layer(
        &mut self,
        query: &QuantizedVec,
        entry: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<ScoredSlot> {
        let epoch = self.next_epoch();
        self.visited[entry] = epoch;
        let ep_sim = query.cosine(&self.nodes[entry].vec);
        let ep_item = ScoredSlot {
            sim: ep_sim,
            slot: entry,
        };

        let mut candidates: BinaryHeap<ScoredSlot> = BinaryHeap::with_capacity(ef + 4);
        let mut top_results: BinaryHeap<MinScoredSlot> = BinaryHeap::with_capacity(ef + 4);
        candidates.push(ep_item);
        top_results.push(MinScoredSlot(ep_item));

        while let Some(best) = candidates.pop() {
            let worst_res = top_results.peek().map_or(f32::NEG_INFINITY, |w| w.0.sim);
            if best.sim < worst_res && top_results.len() >= ef {
                break;
            }
            if layer >= self.nodes[best.slot].neighbors.len() {
                continue;
            }
            let nb_len = self.nodes[best.slot].neighbors[layer].len();
            for i in 0..nb_len {
                let nb = self.nodes[best.slot].neighbors[layer][i];
                if self.visited[nb] == epoch {
                    continue;
                }
                self.visited[nb] = epoch;
                let s = query.cosine(&self.nodes[nb].vec);
                let worst = top_results.peek().map_or(f32::NEG_INFINITY, |w| w.0.sim);
                if s > worst || top_results.len() < ef {
                    let item = ScoredSlot { sim: s, slot: nb };
                    candidates.push(item);
                    top_results.push(MinScoredSlot(item));
                    if top_results.len() > ef {
                        let _ = top_results.pop();
                    }
                }
            }
        }

        let mut out: Vec<ScoredSlot> = top_results.into_iter().map(|m| m.0).collect();
        out.sort_by(|a, b| b.cmp(a));
        out
    }
}

/// Diverse neighbor selection heuristic (HNSW Algorithm 4): favors neighbors that expand
/// angular coverage rather than clustering redundantly around one already-selected neighbor.
fn select_neighbors_heuristic(
    nodes: &[HnswNode],
    candidates: &[ScoredSlot],
    max_deg: usize,
) -> Vec<usize> {
    let mut selected: Vec<usize> = Vec::with_capacity(max_deg);
    let mut discarded: Vec<usize> = Vec::new();

    for cand in candidates {
        if selected.len() >= max_deg {
            break;
        }
        let c_vec = &nodes[cand.slot].vec;
        let dominated = selected
            .iter()
            .any(|&s| c_vec.cosine(&nodes[s].vec) > cand.sim);
        if dominated {
            discarded.push(cand.slot);
        } else {
            selected.push(cand.slot);
        }
    }

    for slot in discarded {
        if selected.len() >= max_deg {
            break;
        }
        selected.push(slot);
    }
    selected
}

/// Fast deterministic $O(|text|)$ signed random-projection + synonym-subspace local embedder.
///
/// Produces an L2-normalized `dim`-dimensional vector with zero corpus pre-training, allowing
/// [`HnswIndex`] to operate immediately out-of-the-box without external embedding APIs.
#[must_use]
pub fn local_dense_embed(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut vec = vec![0.0_f32; dim];

    for_each_token(text, |tok| {
        inject_token_projection(&mut vec, tok, 1.0);
        // Subword trigrams preserve morphological similarity (`retries` <-> `retrying`).
        let bytes = tok.as_bytes();
        if bytes.len() >= 4 {
            for win in bytes.windows(3) {
                let mut h = fnv1a_64(win) ^ 0x9e37_79b9_7f4a_7c15;
                h = splitmix64(h);
                let idx = (h as usize) % dim;
                let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                vec[idx] += sign * 0.25;
            }
        }
    });

    // Inject lightweight technical synonym subspace for zero-overlap recall inside HNSW.
    for syn in expand_dev_synonym_terms(text).into_iter().take(6) {
        inject_token_projection(&mut vec, &syn, 0.35);
    }

    let norm = vec.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

fn inject_token_projection(vec: &mut [f32], tok: &str, weight: f32) {
    let dim = vec.len();
    let mut h = fnv1a_64(tok.as_bytes());
    for _ in 0..4 {
        h = splitmix64(h);
        let idx = (h as usize) % dim;
        let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
        vec[idx] += sign * weight;
    }
}

fn deterministic_level(seed: u64, m: usize) -> usize {
    let h = splitmix64(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1));
    // Map to uniform float in (1e-6, 1.0].
    let u = ((h >> 11) as f64 / ((1_u64 << 53) as f64)).clamp(1e-6, 1.0);
    let m_l = 1.0 / (m as f64).ln().max(0.5);
    ((-u.ln()) * m_l).floor().clamp(0.0, 10.0) as usize
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_vec(seed: u64, dim: usize) -> Vec<f32> {
        let mut s = seed.wrapping_add(1);
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            s = splitmix64(s);
            let f = ((s >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
            v.push(f);
        }
        v
    }

    #[test]
    fn quantized_hnsw_achieves_high_recall_over_exact_scan_and_handles_upsert_remove() {
        let dim = 64;
        let mut index = HnswIndex::new(HnswConfig {
            m: 16,
            m_max0: 32,
            ef_construction: 64,
            ef_search: 64,
        });

        // Build 1,200 vectors clustered around 12 topic centers so ANN structure is realistic.
        let centers: Vec<Vec<f32>> = (0..12).map(|c| synthetic_vec(c * 997 + 11, dim)).collect();
        for i in 1..=1_200_u64 {
            let center = &centers[(i as usize) % centers.len()];
            let noise = synthetic_vec(i * 7_919, dim);
            let v: Vec<f32> = center
                .iter()
                .zip(noise.iter())
                .map(|(&c, &n)| c + 0.35 * n)
                .collect();
            index.upsert(NodeId(i), &v);
        }

        // Verify 4x memory compression vs f32.
        let raw_f32_bytes = 1_200 * dim * std::mem::size_of::<f32>();
        assert!(index.quantized_payload_bytes() * 3 < raw_f32_bytes);

        let mut total_recall = 0.0;
        for q in 0..20_u64 {
            let center = &centers[(q as usize) % centers.len()];
            let noise = synthetic_vec(q * 31_337 + 5, dim);
            let qv: Vec<f32> = center
                .iter()
                .zip(noise.iter())
                .map(|(&c, &n)| c + 0.25 * n)
                .collect();
            let exact = index.search_exact(&qv, 10);
            let approx = index.search(&qv, 10, Some(64));
            let hits = approx
                .iter()
                .filter(|(id, _)| exact.iter().any(|(eid, _)| eid == id))
                .count();
            total_recall += hits as f64 / 10.0;
        }
        let mean_recall = total_recall / 20.0;
        assert!(
            mean_recall >= 0.90,
            "expected HNSW Recall@10 >= 0.90, got {mean_recall:.3}"
        );

        // Verify remove & upsert tombstone correctness!
        let target = NodeId(42);
        let qv = synthetic_vec(77_777, dim);
        index.upsert(target, &qv);
        let top1 = index.search(&qv, 1, Some(64));
        assert_eq!(top1.first().map(|x| x.0), Some(target));
        assert!(index.remove(target));
        let after_rm = index.search(&qv, 5, Some(64));
        assert!(after_rm.iter().all(|(id, _)| *id != target));
    }
}
