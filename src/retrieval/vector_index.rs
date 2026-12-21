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
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::error::{Result, WikiError};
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

// ============================================================================
// Extended RaBitQ-4bit (WHT Orthogonal Rotation + 1-Bit POPCNT + 4-Bit Codes)
// ============================================================================

/// Fast $O(P \log P)$ randomized Walsh-Hadamard orthogonal transform (`H * D_sign * x`).
///
/// Exactly preserves Euclidean norms and inner products (`<P(x), P(y)> = <x, y>`) while
/// spreading coordinate outliers uniformly across dimensions so 4-bit quantization attains
/// near-optimal distortion (`> 0.996` cosine fidelity vs `f32`).
#[must_use]
pub fn wht_orthogonal_rotate(unit_vec: &[f32]) -> Vec<f32> {
    if unit_vec.is_empty() {
        return Vec::new();
    }
    let p = unit_vec.len().next_power_of_two();
    let mut buf = vec![0.0_f32; p];
    // Deterministic Rademacher diagonal sign matrix `D_sign` (`±1`).
    let mut rng = 0x517C_C1B7_2722_0A95_u64 ^ (p as u64);
    for (i, &v) in unit_vec.iter().enumerate() {
        rng = splitmix64(rng);
        let sign = if (rng & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        buf[i] = v * sign;
    }

    // In-place butterfly Fast Walsh-Hadamard Transform.
    let mut len = 1_usize;
    while len < p {
        let step = len * 2;
        for base in (0..p).step_by(step) {
            for j in 0..len {
                let a = buf[base + j];
                let b = buf[base + j + len];
                buf[base + j] = a + b;
                buf[base + j + len] = a - b;
            }
        }
        len = step;
    }
    let inv_sqrt_p = 1.0_f32 / (p as f32).sqrt();
    for x in &mut buf {
        *x *= inv_sqrt_p;
    }
    buf
}

/// Pre-rotated query representation for ultra-fast [`Quantized4BitVec`] scoring.
#[derive(Debug, Clone)]
pub struct Rabitq4BitQuery {
    rotated: Vec<f32>,
    sum_q: f32,
    sign_bits: Vec<u64>,
    padded_dim: usize,
}

impl Rabitq4BitQuery {
    /// Normalizes and WHT-rotates `raw` once per query.
    #[must_use]
    pub fn from_f32(raw: &[f32]) -> Self {
        let mut unit = raw.to_vec();
        let norm = unit.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for v in &mut unit {
                *v *= inv;
            }
        }
        let rotated = wht_orthogonal_rotate(&unit);
        let padded_dim = rotated.len();
        let sum_q: f32 = rotated.iter().sum();
        let sign_bits = pack_sign_bits(&rotated);
        Self {
            rotated,
            sum_q,
            sign_bits,
            padded_dim,
        }
    }
}

/// Extended `RaBitQ-4bit` vector: WHT-rotated 4-bit packed nibbles (`2 dims / byte`) +
/// 1-bit hardware-POPCNT sign mask (`~7.1×` RAM compression vs `f32`, `~2×` smaller than `Int8`).
#[derive(Debug, Clone, PartialEq)]
pub struct Quantized4BitVec {
    /// Packed unsigned 4-bit levels (`0..=15`, 2 dims per byte).
    pub nibbles: Vec<u8>,
    /// 1-bit sign words (`u64::count_ones` hardware POPCNT coarse prefilter).
    pub sign_bits: Vec<u64>,
    /// Minimum rotated coordinate (`lo`).
    pub lo: f32,
    /// Quantization step `(hi - lo) / 15.0`.
    pub delta: f32,
    /// Calibration rescaling factor `1 / ||r_hat||_2` for unbiased inner products.
    pub inv_norm: f32,
    /// Power-of-two padded WHT dimension.
    pub padded_dim: usize,
}

impl Quantized4BitVec {
    /// L2-normalizes, WHT-rotates, and quantizes `raw` into Extended `RaBitQ-4bit`.
    #[must_use]
    pub fn from_f32(raw: &[f32]) -> Self {
        let norm = raw.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let p = raw.len().max(1).next_power_of_two();
        if norm <= 1e-12 || raw.is_empty() {
            return Self {
                nibbles: vec![0_u8; p.div_ceil(2)],
                sign_bits: vec![0_u64; p.div_ceil(64)],
                lo: 0.0,
                delta: 0.0,
                inv_norm: 0.0,
                padded_dim: p,
            };
        }
        let inv = 1.0 / norm;
        let unit: Vec<f32> = raw.iter().map(|&v| v * inv).collect();
        let rot = wht_orthogonal_rotate(&unit);
        let sign_bits = pack_sign_bits(&rot);

        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &rot {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        let span = (hi - lo).max(1e-12);
        let delta = span / 15.0;
        let inv_delta = 15.0 / span;

        let mut nibbles = vec![0_u8; rot.len().div_ceil(2)];
        let mut recon_norm_sq = 0.0_f32;
        for (pair_idx, pair) in rot.chunks(2).enumerate() {
            let c0 = ((pair[0] - lo) * inv_delta).round().clamp(0.0, 15.0) as u8;
            let r0 = lo + f32::from(c0) * delta;
            recon_norm_sq += r0 * r0;

            let c1 = if pair.len() > 1 {
                let c = ((pair[1] - lo) * inv_delta).round().clamp(0.0, 15.0) as u8;
                let r1 = lo + f32::from(c) * delta;
                recon_norm_sq += r1 * r1;
                c
            } else {
                0
            };
            nibbles[pair_idx] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
        }
        let inv_norm = if recon_norm_sq > 1e-12 {
            1.0 / recon_norm_sq.sqrt()
        } else {
            0.0
        };

        Self {
            nibbles,
            sign_bits,
            lo,
            delta,
            inv_norm,
            padded_dim: rot.len(),
        }
    }

    /// Ultra-fast 1-bit Hamming/POPCNT coarse cosine estimate in `[-1, 1]`.
    #[must_use]
    pub fn coarse_1bit_cosine(&self, query: &Rabitq4BitQuery) -> f32 {
        if self.padded_dim == 0 || self.padded_dim != query.padded_dim {
            return 0.0;
        }
        let mut diff_bits = 0_u32;
        for (&a, &b) in self.sign_bits.iter().zip(query.sign_bits.iter()) {
            diff_bits += (a ^ b).count_ones();
        }
        let p = self.padded_dim as f32;
        let agree_frac = (p - diff_bits as f32) / p;
        // Exact arcsin-law angular estimate: cos(pi * (1 - agree_frac)).
        ((1.0 - agree_frac) * std::f32::consts::PI).cos()
    }

    /// Unbiased 4-bit inner product against a pre-rotated [`Rabitq4BitQuery`].
    #[must_use]
    pub fn cosine_query(&self, query: &Rabitq4BitQuery) -> f32 {
        if self.padded_dim == 0 || self.padded_dim != query.padded_dim || self.inv_norm == 0.0 {
            return 0.0;
        }
        let q = &query.rotated;
        let mut code_dot = 0.0_f32;
        let mut d = 0_usize;
        for &byte in &self.nibbles {
            let c0 = f32::from(byte & 0x0F);
            let c1 = f32::from((byte >> 4) & 0x0F);
            code_dot += c0 * q[d] + c1 * q[d + 1];
            d += 2;
        }
        let est = self.inv_norm * (self.lo * query.sum_q + self.delta * code_dot);
        est.clamp(-1.0, 1.0)
    }

    /// Approximate cosine similarity between two 4-bit quantized vectors (for HNSW graph construction).
    #[must_use]
    pub fn cosine_pair(&self, other: &Self) -> f32 {
        if self.padded_dim == 0 || self.padded_dim != other.padded_dim {
            return 0.0;
        }
        let mut dot = 0.0_f32;
        for (&ba, &bb) in self.nibbles.iter().zip(other.nibbles.iter()) {
            let a0 = self.lo + f32::from(ba & 0x0F) * self.delta;
            let a1 = self.lo + f32::from((ba >> 4) & 0x0F) * self.delta;
            let b0 = other.lo + f32::from(bb & 0x0F) * other.delta;
            let b1 = other.lo + f32::from((bb >> 4) & 0x0F) * other.delta;
            dot += a0 * b0 + a1 * b1;
        }
        (dot * self.inv_norm * other.inv_norm).clamp(-1.0, 1.0)
    }

    /// Payload footprint in bytes (4-bit nibbles + 1-bit sign mask + 12 bytes metadata).
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.nibbles.len() + self.sign_bits.len() * 8 + 12
    }
}

fn pack_sign_bits(rot: &[f32]) -> Vec<u64> {
    let words = rot.len().div_ceil(64);
    let mut out = vec![0_u64; words];
    for (i, &v) in rot.iter().enumerate() {
        if v >= 0.0 {
            out[i / 64] |= 1_u64 << (i % 64);
        }
    }
    out
}

#[derive(Debug, Clone)]
struct RabitqHnswNode {
    node_id: NodeId,
    vec: Quantized4BitVec,
    neighbors: Vec<Vec<usize>>,
    deleted: bool,
}

/// Pure-`std` Extended `RaBitQ-4bit` Multi-Layer HNSW Approximate Nearest Neighbor Index.
///
/// Combines WHT randomized orthogonal rotation, packed 4-bit residual codes (`~2×` smaller than
/// `Int8`, `~6–7×` smaller than `f32`), 1-bit POPCNT coarse signals, and generation-stamped HNSW.
#[derive(Debug, Clone)]
pub struct Rabitq4BitHnswIndex {
    cfg: HnswConfig,
    dim: usize,
    nodes: Vec<RabitqHnswNode>,
    id_to_slot: BTreeMap<NodeId, usize>,
    entry_point: Option<usize>,
    max_layer: usize,
    active_count: usize,
    visited: Vec<u32>,
    visit_epoch: u32,
}

impl Default for Rabitq4BitHnswIndex {
    fn default() -> Self {
        Self::new(HnswConfig::default())
    }
}

impl Rabitq4BitHnswIndex {
    /// Creates an empty 4-bit `RaBitQ` HNSW index.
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
            visited: Vec::new(),
            visit_epoch: 0,
        }
    }

    /// Number of active vectors currently indexed.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.active_count
    }

    /// Returns `true` when empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    /// Vector dimensionality (`0` until first vector is inserted).
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Clears all indexed 4-bit vectors and HNSW layers.
    pub fn clear(&mut self) {
        self.dim = 0;
        self.nodes.clear();
        self.id_to_slot.clear();
        self.entry_point = None;
        self.max_layer = 0;
        self.active_count = 0;
        self.visited.clear();
        self.visit_epoch = 0;
    }

    /// Total 4-bit quantized payload bytes across active nodes.
    #[must_use]
    pub fn quantized_payload_bytes(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| n.vec.bytes())
            .sum()
    }

    /// Inserts or replaces a vector using Extended `RaBitQ-4bit` quantization.
    pub fn upsert(&mut self, node_id: NodeId, raw: &[f32]) {
        if raw.is_empty() {
            return;
        }
        if self.dim == 0 {
            self.dim = raw.len();
        } else if raw.len() != self.dim {
            return;
        }
        if let Some(old) = self.id_to_slot.remove(&node_id)
            && !self.nodes[old].deleted
        {
            self.nodes[old].deleted = true;
            self.active_count = self.active_count.saturating_sub(1);
        }

        let qvec = Quantized4BitVec::from_f32(raw);
        let level = deterministic_level(node_id.0, self.cfg.m.max(2));
        let new_slot = self.nodes.len();
        self.nodes.push(RabitqHnswNode {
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
        for lc in ((level + 1)..=top_layer).rev() {
            cur_ep = self.greedy_search_layer_pair(&target_vec, cur_ep, lc);
        }
        for lc in (0..=level.min(top_layer)).rev() {
            let max_conn = if lc == 0 {
                self.cfg.m_max0.max(4)
            } else {
                self.cfg.m.max(2)
            };
            let candidates = self.search_layer_pair(
                &target_vec,
                cur_ep,
                self.cfg.ef_construction.max(max_conn),
                lc,
            );
            if let Some(&(best, _)) = candidates.first() {
                cur_ep = best;
            }
            let selected = self.select_neighbors(&candidates, max_conn);
            self.nodes[new_slot].neighbors[lc].clone_from(&selected);
            for (nb_rank, &nb) in selected.iter().enumerate() {
                if nb == new_slot || lc >= self.nodes[nb].neighbors.len() {
                    continue;
                }
                if !self.nodes[nb].neighbors[lc].contains(&new_slot) {
                    self.nodes[nb].neighbors[lc].push(new_slot);
                    if self.nodes[nb].neighbors[lc].len() > max_conn {
                        let nb_vec = self.nodes[nb].vec.clone();
                        let mut scored: Vec<(usize, f32)> = self.nodes[nb].neighbors[lc]
                            .iter()
                            .copied()
                            .filter(|&x| !self.nodes[x].deleted)
                            .map(|x| (x, nb_vec.cosine_pair(&self.nodes[x].vec)))
                            .collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let mut pruned = self.select_neighbors(&scored, max_conn);
                        if nb_rank < 2 && !pruned.contains(&new_slot) && !pruned.is_empty() {
                            let last = pruned.len() - 1;
                            pruned[last] = new_slot;
                        }
                        self.nodes[nb].neighbors[lc] = pruned;
                    }
                }
            }
        }
        if level > self.max_layer {
            self.entry_point = Some(new_slot);
            self.max_layer = level;
        }
    }

    /// Removes `node_id` via tombstone.
    pub fn remove(&mut self, node_id: NodeId) -> bool {
        let Some(slot) = self.id_to_slot.remove(&node_id) else {
            return false;
        };
        if self.nodes[slot].deleted {
            return false;
        }
        self.nodes[slot].deleted = true;
        self.active_count = self.active_count.saturating_sub(1);
        if self.entry_point == Some(slot) {
            self.entry_point = self
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| !n.deleted)
                .max_by_key(|(_, n)| n.neighbors.len())
                .map(|(i, _)| i);
            self.max_layer = self
                .entry_point
                .map_or(0, |ep| self.nodes[ep].neighbors.len().saturating_sub(1));
        }
        true
    }

    /// Searches top-`k` nearest neighbors using WHT-rotated Extended `RaBitQ-4bit` scoring.
    pub fn search(
        &mut self,
        raw_query: &[f32],
        top_k: usize,
        ef: Option<usize>,
    ) -> Vec<(NodeId, f32)> {
        if self.active_count == 0 || top_k == 0 || raw_query.len() != self.dim {
            return Vec::new();
        }
        let Some(mut cur_ep) = self.entry_point else {
            return Vec::new();
        };
        let q = Rabitq4BitQuery::from_f32(raw_query);

        for lc in (1..=self.max_layer).rev() {
            cur_ep = self.greedy_search_layer_query(&q, cur_ep, lc);
        }
        let base_ef = ef.unwrap_or(self.cfg.ef_search).max(top_k);
        let dead_ratio = self.nodes.len().saturating_sub(self.active_count) as f64
            / self.nodes.len().max(1) as f64;
        let eff_ef = if dead_ratio > 0.25 {
            ((base_ef as f64) * (1.0 + 3.0 * dead_ratio)) as usize
        } else {
            base_ef
        };
        let cands = self.search_layer_query(&q, cur_ep, eff_ef, 0);
        let mut out: Vec<(NodeId, f32)> = cands
            .into_iter()
            .filter(|&(slot, _)| !self.nodes[slot].deleted)
            .map(|(slot, sim)| (self.nodes[slot].node_id, sim))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(top_k);
        out
    }

    /// Exact brute-force 2-stage scan (1-bit POPCNT prefilter -> 4-bit `RaBitQ` exact rescore).
    #[must_use]
    pub fn search_exact_two_stage(&self, raw_query: &[f32], top_k: usize) -> Vec<(NodeId, f32)> {
        if self.active_count == 0 || top_k == 0 || raw_query.len() != self.dim {
            return Vec::new();
        }
        let q = Rabitq4BitQuery::from_f32(raw_query);
        // Stage 1: hardware POPCNT 1-bit coarse scan across all active nodes.
        let mut coarse: Vec<(usize, f32)> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.deleted)
            .map(|(slot, n)| (slot, n.vec.coarse_1bit_cosine(&q)))
            .collect();
        let rerank_pool = (top_k * 8).clamp(32, coarse.len());
        coarse.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        coarse.truncate(rerank_pool);

        // Stage 2: 4-bit unbiased RaBitQ rescoring on top coarse candidates.
        let mut refined: Vec<(NodeId, f32)> = coarse
            .into_iter()
            .map(|(slot, _)| {
                (
                    self.nodes[slot].node_id,
                    self.nodes[slot].vec.cosine_query(&q),
                )
            })
            .collect();
        refined.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        refined.truncate(top_k);
        refined
    }

    /// Exact full 4-bit scan (reference for Recall@k measurement).
    #[must_use]
    pub fn search_exact(&self, raw_query: &[f32], top_k: usize) -> Vec<(NodeId, f32)> {
        if self.active_count == 0 || top_k == 0 || raw_query.len() != self.dim {
            return Vec::new();
        }
        let q = Rabitq4BitQuery::from_f32(raw_query);
        let mut scored: Vec<(NodeId, f32)> = self
            .nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| (n.node_id, n.vec.cosine_query(&q)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    fn next_epoch(&mut self) -> u32 {
        self.visit_epoch = self.visit_epoch.wrapping_add(1);
        if self.visit_epoch == 0 {
            self.visited.fill(0);
            self.visit_epoch = 1;
        }
        self.visit_epoch
    }

    fn greedy_search_layer_pair(
        &self,
        target: &Quantized4BitVec,
        mut cur: usize,
        layer: usize,
    ) -> usize {
        let mut best_sim = target.cosine_pair(&self.nodes[cur].vec);
        loop {
            let mut improved = false;
            if let Some(nbs) = self.nodes[cur].neighbors.get(layer) {
                for &nb in nbs {
                    let sim = target.cosine_pair(&self.nodes[nb].vec);
                    if sim > best_sim {
                        best_sim = sim;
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

    fn greedy_search_layer_query(
        &self,
        q: &Rabitq4BitQuery,
        mut cur: usize,
        layer: usize,
    ) -> usize {
        let mut best_sim = self.nodes[cur].vec.cosine_query(q);
        loop {
            let mut improved = false;
            if let Some(nbs) = self.nodes[cur].neighbors.get(layer) {
                for &nb in nbs {
                    let sim = self.nodes[nb].vec.cosine_query(q);
                    if sim > best_sim {
                        best_sim = sim;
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

    fn search_layer_pair(
        &mut self,
        target: &Quantized4BitVec,
        ep: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<(usize, f32)> {
        let epoch = self.next_epoch();
        self.visited[ep] = epoch;
        let ep_sim = target.cosine_pair(&self.nodes[ep].vec);

        let mut cands = BinaryHeap::new();
        let mut results = BinaryHeap::new();
        cands.push(ScoredSlot {
            sim: ep_sim,
            slot: ep,
        });
        results.push(MinScoredSlot(ScoredSlot {
            sim: ep_sim,
            slot: ep,
        }));

        while let Some(cur) = cands.pop() {
            if let Some(worst) = results.peek()
                && results.len() >= ef
                && cur.sim < worst.0.sim
            {
                break;
            }
            let nbs_len = self.nodes[cur.slot]
                .neighbors
                .get(layer)
                .map_or(0, Vec::len);
            for i in 0..nbs_len {
                let nb = self.nodes[cur.slot].neighbors[layer][i];
                if self.visited[nb] == epoch {
                    continue;
                }
                self.visited[nb] = epoch;
                let sim = target.cosine_pair(&self.nodes[nb].vec);
                let accept = results.len() < ef || results.peek().is_none_or(|w| sim > w.0.sim);
                if accept {
                    let item = ScoredSlot { sim, slot: nb };
                    cands.push(item);
                    results.push(MinScoredSlot(item));
                    if results.len() > ef {
                        let _ = results.pop();
                    }
                }
            }
        }
        let mut out: Vec<(usize, f32)> = results.into_iter().map(|m| (m.0.slot, m.0.sim)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    fn search_layer_query(
        &mut self,
        q: &Rabitq4BitQuery,
        ep: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<(usize, f32)> {
        let epoch = self.next_epoch();
        self.visited[ep] = epoch;
        let ep_sim = self.nodes[ep].vec.cosine_query(q);

        let mut cands = BinaryHeap::new();
        let mut results = BinaryHeap::new();
        cands.push(ScoredSlot {
            sim: ep_sim,
            slot: ep,
        });
        results.push(MinScoredSlot(ScoredSlot {
            sim: ep_sim,
            slot: ep,
        }));

        while let Some(cur) = cands.pop() {
            if let Some(worst) = results.peek()
                && results.len() >= ef
                && cur.sim < worst.0.sim
            {
                break;
            }
            let nbs_len = self.nodes[cur.slot]
                .neighbors
                .get(layer)
                .map_or(0, Vec::len);
            for i in 0..nbs_len {
                let nb = self.nodes[cur.slot].neighbors[layer][i];
                if self.visited[nb] == epoch {
                    continue;
                }
                self.visited[nb] = epoch;
                let sim = self.nodes[nb].vec.cosine_query(q);
                let accept = results.len() < ef || results.peek().is_none_or(|w| sim > w.0.sim);
                if accept {
                    let item = ScoredSlot { sim, slot: nb };
                    cands.push(item);
                    results.push(MinScoredSlot(item));
                    if results.len() > ef {
                        let _ = results.pop();
                    }
                }
            }
        }
        let mut out: Vec<(usize, f32)> = results.into_iter().map(|m| (m.0.slot, m.0.sim)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    fn select_neighbors(&self, candidates: &[(usize, f32)], max_conn: usize) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(max_conn);
        let mut fallback: Vec<usize> = Vec::new();
        for &(slot, sim_to_target) in candidates {
            if self.nodes[slot].deleted {
                continue;
            }
            let dominated = selected.iter().any(|&kept| {
                self.nodes[slot].vec.cosine_pair(&self.nodes[kept].vec) > sim_to_target
            });
            if dominated {
                fallback.push(slot);
            } else {
                selected.push(slot);
                if selected.len() >= max_conn {
                    break;
                }
            }
        }
        for slot in fallback {
            if selected.len() >= max_conn {
                break;
            }
            selected.push(slot);
        }
        selected
    }

    /// Atomically persists the 4-bit `RaBitQ` HNSW graph and quantized vectors to a compact
    /// `.rq4` binary cache file (magic `RQ4H`, version `1`) for `< 5 ms` cold startup.
    pub fn save_rq4(&self, path: &Path, store_revision: u64, model_fingerprint: u64) -> Result<()> {
        const RQ4_MAGIC: &[u8; 4] = b"RQ4H";
        const RQ4_VERSION: u16 = 1;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("rq4.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp_path)?);
            w.write_all(RQ4_MAGIC)?;
            w.write_all(&RQ4_VERSION.to_le_bytes())?;
            w.write_all(&store_revision.to_le_bytes())?;
            w.write_all(&model_fingerprint.to_le_bytes())?;
            w.write_all(&(self.cfg.m as u32).to_le_bytes())?;
            w.write_all(&(self.cfg.m_max0 as u32).to_le_bytes())?;
            w.write_all(&(self.cfg.ef_construction as u32).to_le_bytes())?;
            w.write_all(&(self.cfg.ef_search as u32).to_le_bytes())?;
            w.write_all(&(self.dim as u32).to_le_bytes())?;
            w.write_all(&(self.max_layer as u32).to_le_bytes())?;
            let ep_raw = self.entry_point.map_or(u32::MAX, |e| e as u32);
            w.write_all(&ep_raw.to_le_bytes())?;
            w.write_all(&(self.active_count as u32).to_le_bytes())?;
            w.write_all(&(self.nodes.len() as u32).to_le_bytes())?;

            for node in &self.nodes {
                w.write_all(&node.node_id.0.to_le_bytes())?;
                w.write_all(&[u8::from(node.deleted)])?;
                w.write_all(&(node.vec.padded_dim as u32).to_le_bytes())?;
                w.write_all(&node.vec.lo.to_le_bytes())?;
                w.write_all(&node.vec.delta.to_le_bytes())?;
                w.write_all(&node.vec.inv_norm.to_le_bytes())?;
                w.write_all(&(node.vec.nibbles.len() as u32).to_le_bytes())?;
                w.write_all(&node.vec.nibbles)?;
                w.write_all(&(node.vec.sign_bits.len() as u32).to_le_bytes())?;
                for &word in &node.vec.sign_bits {
                    w.write_all(&word.to_le_bytes())?;
                }
                w.write_all(&(node.neighbors.len() as u8).to_le_bytes())?;
                for layer in &node.neighbors {
                    w.write_all(&(layer.len() as u16).to_le_bytes())?;
                    for &nb in layer {
                        w.write_all(&(nb as u32).to_le_bytes())?;
                    }
                }
            }
            w.flush()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Loads a persisted `.rq4` binary cache file, returning `(index, store_revision, model_fingerprint)`.
    pub fn load_rq4(path: &Path) -> Result<(Self, u64, u64)> {
        const RQ4_MAGIC: &[u8; 4] = b"RQ4H";
        const RQ4_VERSION: u16 = 1;

        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0_u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != RQ4_MAGIC {
            return Err(WikiError::InvalidInput(
                "invalid .rq4 magic header".to_string(),
            ));
        }
        let version = rq4_read_u16(&mut r)?;
        if version != RQ4_VERSION {
            return Err(WikiError::InvalidInput(format!(
                "unsupported .rq4 version {version}"
            )));
        }
        let store_revision = rq4_read_u64(&mut r)?;
        let model_fingerprint = rq4_read_u64(&mut r)?;
        let cfg = HnswConfig {
            m: rq4_read_u32(&mut r)? as usize,
            m_max0: rq4_read_u32(&mut r)? as usize,
            ef_construction: rq4_read_u32(&mut r)? as usize,
            ef_search: rq4_read_u32(&mut r)? as usize,
        };
        let dim = rq4_read_u32(&mut r)? as usize;
        let max_layer = rq4_read_u32(&mut r)? as usize;
        let ep_raw = rq4_read_u32(&mut r)?;
        let entry_point = if ep_raw == u32::MAX {
            None
        } else {
            Some(ep_raw as usize)
        };
        let active_count = rq4_read_u32(&mut r)? as usize;
        let n_nodes = rq4_read_u32(&mut r)? as usize;

        let mut nodes = Vec::with_capacity(n_nodes);
        let mut id_to_slot = BTreeMap::new();
        for slot in 0..n_nodes {
            let node_id = NodeId(rq4_read_u64(&mut r)?);
            let mut del_b = [0_u8; 1];
            r.read_exact(&mut del_b)?;
            let deleted = del_b[0] != 0;
            let padded_dim = rq4_read_u32(&mut r)? as usize;
            let lo = rq4_read_f32(&mut r)?;
            let delta = rq4_read_f32(&mut r)?;
            let inv_norm = rq4_read_f32(&mut r)?;
            let nib_len = rq4_read_u32(&mut r)? as usize;
            let mut nibbles = vec![0_u8; nib_len];
            r.read_exact(&mut nibbles)?;
            let sb_len = rq4_read_u32(&mut r)? as usize;
            let mut sign_bits = Vec::with_capacity(sb_len);
            for _ in 0..sb_len {
                sign_bits.push(rq4_read_u64(&mut r)?);
            }
            let mut n_layers_b = [0_u8; 1];
            r.read_exact(&mut n_layers_b)?;
            let n_layers = usize::from(n_layers_b[0]);
            let mut neighbors = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                let deg = usize::from(rq4_read_u16(&mut r)?);
                let mut layer = Vec::with_capacity(deg);
                for _ in 0..deg {
                    layer.push(rq4_read_u32(&mut r)? as usize);
                }
                neighbors.push(layer);
            }
            if !deleted {
                id_to_slot.insert(node_id, slot);
            }
            nodes.push(RabitqHnswNode {
                node_id,
                vec: Quantized4BitVec {
                    nibbles,
                    sign_bits,
                    lo,
                    delta,
                    inv_norm,
                    padded_dim,
                },
                neighbors,
                deleted,
            });
        }

        Ok((
            Self {
                cfg,
                dim,
                nodes,
                id_to_slot,
                entry_point,
                max_layer,
                active_count,
                visited: vec![0_u32; n_nodes],
                visit_epoch: 0,
            },
            store_revision,
            model_fingerprint,
        ))
    }
}

fn rq4_read_u16(r: &mut impl Read) -> Result<u16> {
    let mut b = [0_u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn rq4_read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn rq4_read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn rq4_read_f32(r: &mut impl Read) -> Result<f32> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

// ============================================================================
// Google MUVERA: Fixed-Dimensional Encodings (ColBERT Multi-Vector -> Single HNSW)
// ============================================================================

/// Configuration for [`MuveraEncoder`] (Google Research, `NeurIPS` 2024/2025).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuveraConfig {
    /// Independent `SimHash` spatial-partition repetitions (`R`, default `4`).
    pub num_reps: usize,
    /// `SimHash` hyperplane bits per repetition (`2^k` buckets/rep; default `4` -> `16` buckets).
    pub k_sim: usize,
    /// Random-projection coordinates per bucket (`d_proj`, default `4` -> `4 * 16 * 4 = 256d`).
    pub proj_dim: usize,
}

impl Default for MuveraConfig {
    fn default() -> Self {
        Self {
            num_reps: 4,
            k_sim: 4,
            proj_dim: 4,
        }
    }
}

/// Collapses variable-length `ColBERT` multi-vector token embeddings `[e(t_1)..e(t_m)]` into a
/// single Fixed-Dimensional Encoding (FDE) searchable in $O(\log N)$ via [`Rabitq4BitHnswIndex`].
#[derive(Debug, Clone)]
pub struct MuveraEncoder {
    cfg: MuveraConfig,
    input_dim: usize,
    /// Hyperplane signs: `[rep][bit][input_dim]`.
    hyperplanes: Vec<Vec<Vec<f32>>>,
    /// Bucket projection signs: `[rep][proj_dim][input_dim]`.
    proj_mats: Vec<Vec<Vec<f32>>>,
}

impl MuveraEncoder {
    /// Constructs a deterministic `MUVERA` encoder for token vectors of dimension `input_dim`.
    #[must_use]
    pub fn new(input_dim: usize, cfg: MuveraConfig) -> Self {
        let d = input_dim.max(1);
        let scale = 1.0_f32 / (d as f32).sqrt();
        let mut rng = 0x243F_6A88_85A3_08D3_u64 ^ (d as u64);

        let mut hyperplanes = Vec::with_capacity(cfg.num_reps);
        let mut proj_mats = Vec::with_capacity(cfg.num_reps);
        for _ in 0..cfg.num_reps {
            let mut h_rep = Vec::with_capacity(cfg.k_sim);
            for _ in 0..cfg.k_sim {
                let mut plane = Vec::with_capacity(d);
                for _ in 0..d {
                    rng = splitmix64(rng);
                    plane.push(if (rng & 1) == 0 { 1.0 } else { -1.0 });
                }
                h_rep.push(plane);
            }
            hyperplanes.push(h_rep);

            let mut p_rep = Vec::with_capacity(cfg.proj_dim);
            for _ in 0..cfg.proj_dim {
                let mut row = Vec::with_capacity(d);
                for _ in 0..d {
                    rng = splitmix64(rng);
                    row.push(if (rng & 1) == 0 { scale } else { -scale });
                }
                p_rep.push(row);
            }
            proj_mats.push(p_rep);
        }

        Self {
            cfg,
            input_dim: d,
            hyperplanes,
            proj_mats,
        }
    }

    /// Output FDE vector dimensionality (`num_reps * 2^k_sim * proj_dim`).
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.cfg.num_reps * (1_usize << self.cfg.k_sim) * self.cfg.proj_dim
    }

    /// Encodes a document's token embeddings via `SimHash` partition averaging + empty-bucket fill.
    #[must_use]
    pub fn encode_document(&self, tokens: &[Vec<f32>]) -> Vec<f32> {
        let out_dim = self.output_dim();
        let mut fde = vec![0.0_f32; out_dim];
        if tokens.is_empty() {
            return fde;
        }
        let n_buckets = 1_usize << self.cfg.k_sim;
        let rep_stride = n_buckets * self.cfg.proj_dim;

        for rep in 0..self.cfg.num_reps {
            let mut bucket_sums = vec![vec![0.0_f32; self.cfg.proj_dim]; n_buckets];
            let mut bucket_cnts = vec![0_usize; n_buckets];
            let mut tok_hashes: Vec<(usize, Vec<f32>)> = Vec::with_capacity(tokens.len());

            for tv in tokens {
                if tv.len() != self.input_dim {
                    continue;
                }
                let code = self.simhash_code(rep, tv);
                let proj = self.project_token(rep, tv);
                for (p_i, &pv) in proj.iter().enumerate() {
                    bucket_sums[code][p_i] += pv;
                }
                bucket_cnts[code] += 1;
                tok_hashes.push((code, proj));
            }
            if tok_hashes.is_empty() {
                continue;
            }
            for b in 0..n_buckets {
                let off = rep * rep_stride + b * self.cfg.proj_dim;
                if bucket_cnts[b] > 0 {
                    let inv = 1.0_f32 / bucket_cnts[b] as f32;
                    for p_i in 0..self.cfg.proj_dim {
                        fde[off + p_i] = bucket_sums[b][p_i] * inv;
                    }
                } else {
                    // MUVERA empty-partition fill: borrow the nearest Hamming-distance token!
                    let best = tok_hashes
                        .iter()
                        .min_by_key(|(c, _)| (c ^ b).count_ones())
                        .expect("non-empty tok_hashes");
                    for p_i in 0..self.cfg.proj_dim {
                        fde[off + p_i] = best.1[p_i] * 0.5;
                    }
                }
            }
        }
        let norm = fde.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for x in &mut fde {
                *x *= inv;
            }
        }
        fde
    }

    /// Encodes a query's token embeddings via `SimHash` partition summation (`dot(D, Q) ~ MaxSim`).
    #[must_use]
    pub fn encode_query(&self, tokens: &[Vec<f32>]) -> Vec<f32> {
        let out_dim = self.output_dim();
        let mut fde = vec![0.0_f32; out_dim];
        if tokens.is_empty() {
            return fde;
        }
        let n_buckets = 1_usize << self.cfg.k_sim;
        let rep_stride = n_buckets * self.cfg.proj_dim;

        for rep in 0..self.cfg.num_reps {
            for tv in tokens {
                if tv.len() != self.input_dim {
                    continue;
                }
                let code = self.simhash_code(rep, tv);
                let proj = self.project_token(rep, tv);
                let off = rep * rep_stride + code * self.cfg.proj_dim;
                for (p_i, &pv) in proj.iter().enumerate() {
                    fde[off + p_i] += pv;
                }
            }
        }
        let norm = fde.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for x in &mut fde {
                *x *= inv;
            }
        }
        fde
    }

    fn simhash_code(&self, rep: usize, v: &[f32]) -> usize {
        let mut code = 0_usize;
        for (bit, plane) in self.hyperplanes[rep].iter().enumerate() {
            let dot: f32 = plane.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            if dot >= 0.0 {
                code |= 1_usize << bit;
            }
        }
        code
    }

    fn project_token(&self, rep: usize, v: &[f32]) -> Vec<f32> {
        self.proj_mats[rep]
            .iter()
            .map(|row| row.iter().zip(v.iter()).map(|(a, b)| a * b).sum())
            .collect()
    }
}

// =============================================================================
// 5. `pgContext` Two-Phase Exact-Score Re-Checking + Live MVCC/ACL Verification
// =============================================================================

/// Exact FP32 similarity/distance metric used during `pgContext`-style Phase-2 verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExactDistanceMetric {
    /// Cosine similarity (`[-1, 1]`, higher = closer).
    #[default]
    Cosine,
    /// Raw dot-product inner product (higher = closer).
    InnerProduct,
    /// Negated Euclidean distance (`-L2`, higher = closer).
    L2,
    /// Negated Manhattan distance (`-L1`, higher = closer).
    L1,
}

impl ExactDistanceMetric {
    /// Parses a metric name (`cosine`, `ip`/`dot`, `l2`/`euclidean`, `l1`/`manhattan`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ip" | "dot" | "inner_product" => Self::InnerProduct,
            "l2" | "euclidean" => Self::L2,
            "l1" | "manhattan" => Self::L1,
            _ => Self::Cosine,
        }
    }
}

/// Computes exact higher-is-better FP32 score between `q` and `v` under `metric`.
#[must_use]
pub fn exact_distance_score(q: &[f32], v: &[f32], metric: ExactDistanceMetric) -> f32 {
    if q.len() != v.len() || q.is_empty() {
        return f32::NEG_INFINITY;
    }
    match metric {
        ExactDistanceMetric::Cosine => {
            let mut dot = 0.0_f32;
            let mut qn = 0.0_f32;
            let mut vn = 0.0_f32;
            for (&a, &b) in q.iter().zip(v.iter()) {
                dot += a * b;
                qn += a * a;
                vn += b * b;
            }
            let denom = (qn * vn).sqrt();
            if denom > 1e-12 { dot / denom } else { 0.0 }
        }
        ExactDistanceMetric::InnerProduct => q.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum(),
        ExactDistanceMetric::L2 => {
            let sum_sq: f32 = q
                .iter()
                .zip(v.iter())
                .map(|(&a, &b)| {
                    let d = a - b;
                    d * d
                })
                .sum();
            -sum_sq.sqrt()
        }
        ExactDistanceMetric::L1 => {
            let sum_abs: f32 = q.iter().zip(v.iter()).map(|(&a, &b)| (a - b).abs()).sum();
            -sum_abs
        }
    }
}

/// Verified hit emitted by Phase-2 exact re-scoring (`pgContext` pattern).
#[derive(Debug, Clone, PartialEq)]
pub struct ExactVerifiedHit {
    /// Verified live node ID.
    pub node_id: NodeId,
    /// Exact FP32 score under the selected [`ExactDistanceMetric`].
    pub exact_score: f32,
    /// Original Phase-1 approximate quantized ANN score.
    pub approx_score: f32,
}

/// Summary report returned by [`exact_verify_ann_candidates`] / [`HnswIndex::search_exact_verified`].
#[derive(Debug, Clone)]
pub struct ExactVerifyReport {
    /// Total approximate ANN candidates inspected in Phase 2.
    pub candidates_fetched: usize,
    /// Number of stale, revoked, expired, ACL-denied, or filter-rejected candidates removed in Phase 2.
    pub live_filtered_out: usize,
    /// Top-`k` exact-verified, live-ACL-safe hits ordered descending by `exact_score`.
    pub hits: Vec<ExactVerifiedHit>,
}

/// Phase-2 exact re-scorer & live MVCC/ACL/TTL/Signet verifier (`evokoa/pgcontext` pattern).
///
/// Takes fast approximate ANN candidates `(NodeId, approx_score)` from `HnswIndex`, `RaBitQ-4bit`,
/// or `TurboQuant`, re-verifies every candidate against live [`crate::graph::HypergraphStore`]
/// visibility (`Active`, valid time, TTL, `Signet` revocation, `AccessPolicy` + `TeamRegistry` RBAC,
/// and optional `MetadataFilter`), and re-scores exact FP32 vectors under `metric`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn exact_verify_ann_candidates<F>(
    store: &crate::graph::HypergraphStore,
    query_vec: &[f32],
    approx_candidates: &[(NodeId, f32)],
    metric: ExactDistanceMetric,
    top_k: usize,
    agent_id: Option<&str>,
    filter: Option<&crate::retrieval::MetadataFilter>,
    now: crate::model::Timestamp,
    mut resolve_live_vec: F,
) -> ExactVerifyReport
where
    F: FnMut(&crate::model::Node) -> Vec<f32>,
{
    let mut live_filtered_out = 0_usize;
    let mut verified = Vec::with_capacity(approx_candidates.len());

    for &(nid, approx_score) in approx_candidates {
        let Some(node) = store.node(nid) else {
            live_filtered_out += 1;
            continue;
        };
        if node.status != crate::model::NodeStatus::Active
            || !node.temporal.is_valid_at(now)
            || node.is_expired_at(now)
            || store.governance().is_node_revoked(nid)
            || !crate::retrieval::can_agent_read_node_rbac(store, store.teams(), agent_id, node)
            || filter.is_some_and(|flt| !flt.matches(node))
        {
            live_filtered_out += 1;
            continue;
        }
        let live_vec = node
            .embedding
            .clone()
            .unwrap_or_else(|| resolve_live_vec(node));
        let exact_score = exact_distance_score(query_vec, &live_vec, metric);
        if exact_score.is_finite() {
            verified.push(ExactVerifiedHit {
                node_id: nid,
                exact_score,
                approx_score,
            });
        }
    }

    verified.sort_by(|a, b| {
        b.exact_score
            .total_cmp(&a.exact_score)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    verified.truncate(top_k);

    ExactVerifyReport {
        candidates_fetched: approx_candidates.len(),
        live_filtered_out,
        hits: verified,
    }
}

impl HnswIndex {
    /// Two-phase `pgContext`-style search: fetches `oversample * top_k` approximate Int8 HNSW
    /// candidates, then re-verifies live ACL/TTL/revocation/filter state and re-scores exact FP32!
    #[allow(clippy::too_many_arguments)]
    pub fn search_exact_verified<F>(
        &mut self,
        store: &crate::graph::HypergraphStore,
        query_vec: &[f32],
        metric: ExactDistanceMetric,
        top_k: usize,
        oversample: usize,
        agent_id: Option<&str>,
        filter: Option<&crate::retrieval::MetadataFilter>,
        now: crate::model::Timestamp,
        resolve_live_vec: F,
    ) -> ExactVerifyReport
    where
        F: FnMut(&crate::model::Node) -> Vec<f32>,
    {
        let fetch_k = top_k
            .saturating_mul(oversample.max(2))
            .max(top_k.saturating_add(12));
        let approx = self.search(query_vec, fetch_k, Some(fetch_k.max(32)));
        exact_verify_ann_candidates(
            store,
            query_vec,
            &approx,
            metric,
            top_k,
            agent_id,
            filter,
            now,
            resolve_live_vec,
        )
    }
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

    #[test]
    fn rabitq_4bit_hnsw_achieves_high_recall_at_half_int8_memory_and_muvera_approximates_maxsim() {
        let dim = 128;
        let mut idx4 = Rabitq4BitHnswIndex::new(HnswConfig {
            m: 16,
            m_max0: 32,
            ef_construction: 64,
            ef_search: 64,
        });
        let centers: Vec<Vec<f32>> = (0..10).map(|c| synthetic_vec(c * 1_009 + 7, dim)).collect();
        for i in 1..=800_u64 {
            let c = &centers[(i as usize) % centers.len()];
            let n = synthetic_vec(i * 4_999, dim);
            let v: Vec<f32> = c
                .iter()
                .zip(n.iter())
                .map(|(&a, &b)| a + 0.30 * b)
                .collect();
            idx4.upsert(NodeId(i), &v);
        }

        // Verify >5x memory compression vs f32 (each 128d vector is 64B nibbles + 16B signs + 12B meta = 92B vs 512B f32!).
        let f32_bytes = 800 * dim * 4;
        assert!(
            idx4.quantized_payload_bytes() * 5 < f32_bytes,
            "expected >5x compression vs fp32: {} vs {f32_bytes}",
            idx4.quantized_payload_bytes()
        );

        // Verify cosine estimation RMSE < 0.03 against exact f32.
        let mut sq_err = 0.0_f64;
        let mut recall_sum = 0.0_f64;
        for q in 0..15_u64 {
            let c = &centers[(q as usize) % centers.len()];
            let n = synthetic_vec(q * 19_333 + 3, dim);
            let qv: Vec<f32> = c
                .iter()
                .zip(n.iter())
                .map(|(&a, &b)| a + 0.25 * b)
                .collect();
            let q_rot = Rabitq4BitQuery::from_f32(&qv);
            let q4_self = Quantized4BitVec::from_f32(&qv);
            let self_cos = q4_self.cosine_query(&q_rot);
            sq_err += f64::from((1.0 - self_cos).powi(2));

            let exact = idx4.search_exact(&qv, 10);
            let approx = idx4.search(&qv, 10, Some(64));
            let hits = approx
                .iter()
                .filter(|(id, _)| exact.iter().any(|(eid, _)| eid == id))
                .count();
            recall_sum += hits as f64 / 10.0;
        }
        assert!((sq_err / 15.0).sqrt() < 0.03);
        assert!(
            recall_sum / 15.0 >= 0.90,
            "expected RaBitQ-4bit HNSW Recall@10 >= 0.90, got {:.3}",
            recall_sum / 15.0
        );

        // Persistent `.rq4` binary cache round-trip must return bit-identical search results!
        let rq4_tmp = std::env::temp_dir().join("agent_wiki_rabitq_roundtrip.rq4");
        idx4.save_rq4(&rq4_tmp, 42, 0xDEAD_BEEF).expect("save rq4");
        let (mut loaded, rev, fp) = Rabitq4BitHnswIndex::load_rq4(&rq4_tmp).expect("load rq4");
        let _ = fs::remove_file(&rq4_tmp);
        assert_eq!(rev, 42);
        assert_eq!(fp, 0xDEAD_BEEF);
        assert_eq!(loaded.len(), idx4.len());
        let probe = synthetic_vec(777, dim);
        assert_eq!(
            loaded.search(&probe, 10, Some(64)),
            idx4.search(&probe, 10, Some(64))
        );

        // Verify MUVERA collapses multi-vector token sets into a single 4-bit HNSW searchable FDE!
        let enc = MuveraEncoder::new(64, MuveraConfig::default());
        let t_a = synthetic_vec(101, 64);
        let t_b = synthetic_vec(202, 64);
        let t_c = synthetic_vec(303, 64);
        let t_d = synthetic_vec(404, 64);
        let doc_match = enc.encode_document(&[t_a.clone(), t_b.clone()]);
        let doc_noise = enc.encode_document(&[t_c, t_d]);
        let q_fde = enc.encode_query(&[t_a]);

        let dot_match: f32 = doc_match.iter().zip(q_fde.iter()).map(|(x, y)| x * y).sum();
        let dot_noise: f32 = doc_noise.iter().zip(q_fde.iter()).map(|(x, y)| x * y).sum();
        assert!(
            dot_match > dot_noise + 0.25,
            "MUVERA FDE should rank matching token set far above noise ({dot_match:.3} vs {dot_noise:.3})"
        );
    }
}
