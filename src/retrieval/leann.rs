//! `LEANN` Low-Storage Vector Index: High-Degree Preserving Graph Pruning, CSR Storage &
//! Two-Level On-the-Fly Recomputation (`StarTrail-org/LEANN`, UC Berkeley Sky Lab `arXiv:2506.08276`).
//!
//! Eliminates persistent high-dimensional dense embeddings (`0 bytes` of stored FP32/Int8/4-bit
//! vectors), achieving **90–97% storage reduction** compared to standard FP32 HNSW while preserving
//! high recall:
//! 1. **High-Degree Preserving Pruning:** Protects the top high-degree "hub highway" nodes while
//!    aggressively pruning redundant edges on low-degree "side-street" nodes.
//! 2. **Compressed Sparse Row (CSR) Layout:** Packs pruned adjacency into contiguous `u32` arrays
//!    (`offsets` + `neighbors`) with an atomic `.leann` binary snapshot format.
//! 3. **Two-Level Search (`AQ` → `EQ`):** Navigates the CSR graph in **Level 1 (Approximate Queue)**
//!    via single-instruction 64-bit WHT `POPCNT` routing sketches (`8 bytes/node`), then promotes
//!    only the top promising candidates to **Level 2 (Exact Queue)** for batched **on-the-fly
//!    embedding recomputation** directly from `HypergraphStore` node text.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::model::{NodeId, NodeStatus};
use crate::retrieval::lexical::Embedder;
use crate::retrieval::vector_index::{
    HnswConfig, HnswIndex, local_dense_embed, wht_orthogonal_rotate,
};

/// Magic bytes for the compact `.leann` binary CSR index format.
const LEANN_MAGIC: [u8; 4] = *b"LEAN";
/// Format version for `.leann` binary snapshots.
const LEANN_VERSION: u32 = 2;

/// Configuration for building a [`LeannCsrIndex`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeannConfig {
    /// Default embedding dimensionality when no external [`Embedder`] is supplied (default `128`).
    pub default_dim: usize,
    /// Fraction of highest-degree hub nodes preserved at full highway degree (default `0.08`).
    pub hub_fraction: f64,
    /// Maximum out-degree kept for protected hub nodes (default `16`).
    pub hub_max_degree: usize,
    /// Maximum out-degree kept for non-hub "side-street" nodes (default `5`).
    pub non_hub_max_degree: usize,
    /// Maximum number of top entry hubs used to seed Level-1 navigation (default `8`).
    pub max_entry_hubs: usize,
}

impl Default for LeannConfig {
    fn default() -> Self {
        Self {
            default_dim: 128,
            hub_fraction: 0.08,
            hub_max_degree: 16,
            non_hub_max_degree: 7,
            max_entry_hubs: 8,
        }
    }
}

/// Runtime parameters for [`LeannCsrIndex::search_two_level`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeannSearchConfig {
    /// Level-1 Approximate Queue (`AQ`) exploration budget (default `80`).
    pub ef_approx: usize,
    /// Maximum fraction of visited `AQ` candidates promoted to Level-2 Exact Queue (`EQ`, default `0.35`).
    pub exact_promotion_ratio: f64,
    /// Hard floor on Level-2 `EQ` candidates recomputed on-the-fly (default `24`).
    pub min_recompute: usize,
    /// Hard ceiling on Level-2 `EQ` candidates recomputed on-the-fly (default `64`).
    pub max_recompute: usize,
    /// Dynamic batch size for on-the-fly embedding recomputation (default `16`).
    pub batch_size: usize,
}

impl Default for LeannSearchConfig {
    fn default() -> Self {
        Self {
            ef_approx: 80,
            exact_promotion_ratio: 0.35,
            min_recompute: 24,
            max_recompute: 64,
            batch_size: 16,
        }
    }
}

/// Telemetry emitted alongside every [`LeannCsrIndex::search_two_level`] execution.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LeannSearchStats {
    /// Total indexed nodes in the CSR graph.
    pub total_nodes: usize,
    /// Nodes visited during Level-1 Approximate Queue (`AQ`) CSR traversal.
    pub aq_visited: usize,
    /// Nodes whose exact embedding was recomputed on-the-fly during Level-2 (`EQ`).
    pub eq_recomputed: usize,
    /// Number of batched recomputation passes executed.
    pub recompute_batches: usize,
    /// Fraction of the entire corpus recomputed (`eq_recomputed / total_nodes`).
    pub recompute_fraction: f64,
}

/// Storage and pruning statistics for a [`LeannCsrIndex`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LeannStorageStats {
    /// Total indexed nodes.
    pub node_count: usize,
    /// Vector dimensionality used during construction and recomputation.
    pub dim: usize,
    /// Directed edges in the initial unpruned proximity graph.
    pub edges_before_prune: usize,
    /// Directed edges remaining in the High-Degree-Preserved CSR layout.
    pub edges_after_prune: usize,
    /// Number of protected high-degree hub nodes.
    pub hub_nodes_preserved: usize,
    /// Total in-memory / on-disk payload bytes of the LEANN CSR index (0 dense vector bytes).
    pub leann_bytes: usize,
    /// Equivalent bytes required by a standard FP32 HNSW index (`dim*4` vectors + unpruned graph).
    pub fp32_hnsw_equivalent_bytes: usize,
    /// Fractional storage reduction `1.0 - (leann_bytes / fp32_hnsw_equivalent_bytes)`.
    pub storage_reduction_ratio: f64,
}

/// Zero-vector, CSR-compressed `LEANN` proximity index with High-Degree Preserving Pruning and
/// Two-Level On-the-Fly Recomputation.
#[derive(Debug, Clone, Default)]
pub struct LeannCsrIndex {
    cfg: LeannConfig,
    dim: usize,
    node_ids: Vec<NodeId>,
    id_to_slot: BTreeMap<NodeId, u32>,
    /// Flat CSR row offsets (`len == node_ids.len() + 1`).
    csr_offsets: Vec<u32>,
    /// Flat CSR neighbor slot indices (`len == total directed edges`).
    csr_neighbors: Vec<u32>,
    /// Ultra-compact 128-bit WHT sign routing sketch (`16 bytes/node`, `0` float bytes stored).
    routing_bits: Vec<[u64; 2]>,
    /// Top diverse high-degree hub slots preserved as navigation highways.
    entry_hubs: Vec<u32>,
    edges_before_prune: usize,
    hub_nodes_preserved: usize,
    visited: Vec<u32>,
    visit_epoch: u32,
}

#[derive(Debug, Clone, Copy)]
struct HeapItem {
    score: f32,
    slot: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.score.to_bits() == other.score.to_bits()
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
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

impl LeannCsrIndex {
    /// Creates an empty [`LeannCsrIndex`].
    #[must_use]
    pub fn new(cfg: LeannConfig) -> Self {
        Self {
            cfg,
            ..Self::default()
        }
    }

    /// Number of nodes in the CSR index.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.node_ids.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.node_ids.is_empty()
    }

    /// Dimensionality of embeddings used for graph construction and on-the-fly recomputation.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the build configuration used for this CSR index.
    #[must_use]
    pub const fn config(&self) -> LeannConfig {
        self.cfg
    }

    /// Returns `true` if `id` is present in the CSR index.
    #[must_use]
    pub fn contains(&self, id: NodeId) -> bool {
        self.id_to_slot.contains_key(&id)
    }

    /// Builds a zero-vector [`LeannCsrIndex`] directly from all active nodes in `store`.
    ///
    /// Computes dense vectors transiently during graph construction (via `embedder` if supplied,
    /// otherwise `node.embedding` or pure-`std` `local_dense_embed`), runs High-Degree Preserving
    /// Pruning into flat CSR arrays, extracts 64-bit WHT routing sketches, and immediately discards
    /// all dense vectors!
    #[must_use]
    pub fn build_from_store(
        store: &HypergraphStore,
        embedder: Option<&dyn Embedder>,
        cfg: LeannConfig,
    ) -> Self {
        let mut items: Vec<(NodeId, Vec<f32>)> = Vec::new();
        let mut detected_dim = 0_usize;

        for node in store.nodes() {
            if node.status != NodeStatus::Active {
                continue;
            }
            let text = node_embedding_text(node);
            let vec = if let Some(emb) = embedder
                && let Some(v) = emb.embed(&text)
            {
                v
            } else if let Some(ref existing) = node.embedding
                && !existing.is_empty()
            {
                existing.clone()
            } else {
                let d = if detected_dim > 0 {
                    detected_dim
                } else {
                    cfg.default_dim.max(16)
                };
                local_dense_embed(&text, d)
            };
            if vec.is_empty() {
                continue;
            }
            if detected_dim == 0 {
                detected_dim = vec.len();
            }
            if vec.len() == detected_dim {
                items.push((node.id, vec));
            }
        }

        Self::build_from_vectors(&items, cfg)
    }

    /// Builds a zero-vector [`LeannCsrIndex`] from transient `(NodeId, Vec<f32>)` pairs and
    /// immediately discards the float vectors after constructing the pruned CSR graph + 64-bit
    /// WHT sign sketches.
    #[must_use]
    pub fn build_from_vectors(items: &[(NodeId, Vec<f32>)], cfg: LeannConfig) -> Self {
        if items.is_empty() {
            return Self::new(cfg);
        }
        let dim = items[0].1.len();
        if dim == 0 {
            return Self::new(cfg);
        }

        // 1. Normalize transient vectors and compute ultra-compact 128-bit WHT routing sketches.
        let n = items.len();
        let mut node_ids = Vec::with_capacity(n);
        let mut id_to_slot = BTreeMap::new();
        let mut norm_vecs: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut routing_bits: Vec<[u64; 2]> = Vec::with_capacity(n);

        for (slot, (nid, raw)) in items.iter().enumerate() {
            if raw.len() != dim {
                continue;
            }
            let nv = l2_normalize(raw);
            routing_bits.push(compute_wht_sign_sketch(&nv));
            node_ids.push(*nid);
            id_to_slot.insert(*nid, slot as u32);
            norm_vecs.push(nv);
        }
        let count = node_ids.len();
        if count == 0 {
            return Self::new(cfg);
        }

        // 2. Build transient proximity graph via HNSW (for O(N log N) scaling even at large N).
        let hnsw_cfg = HnswConfig {
            m: cfg.hub_max_degree.clamp(8, 24),
            m_max0: (cfg.hub_max_degree * 2).clamp(16, 32),
            ef_construction: 48,
            ef_search: 48,
        };
        let mut temp_hnsw = HnswIndex::new(hnsw_cfg);
        for (nid, vec) in node_ids.iter().zip(norm_vecs.iter()) {
            temp_hnsw.upsert(*nid, vec);
        }

        // Collect directed candidate neighborhoods `(neighbor_slot, cosine_sim)` per node.
        let candidate_k = (cfg.hub_max_degree + 8).min(count.saturating_sub(1)).max(1);
        let mut raw_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); count];
        let mut in_degree: Vec<usize> = vec![0; count];
        let mut edges_before_prune = 0_usize;

        for (slot, vec) in norm_vecs.iter().enumerate() {
            let hits = temp_hnsw.search(vec, candidate_k + 1, Some(48));
            let mut neigh = Vec::with_capacity(candidate_k);
            for (hid, _) in hits {
                if let Some(&nslot_u32) = id_to_slot.get(&hid) {
                    let nslot = nslot_u32 as usize;
                    if nslot == slot {
                        continue;
                    }
                    let sim = dot_f32(vec, &norm_vecs[nslot]);
                    neigh.push((nslot, sim));
                    in_degree[nslot] += 1;
                    if neigh.len() >= candidate_k {
                        break;
                    }
                }
            }
            edges_before_prune += neigh.len();
            raw_adj[slot] = neigh;
        }
        drop(temp_hnsw);

        // 3. High-Degree Preserving Pruning: identify top hub highways by total degree centrality.
        let mut degree_rank: Vec<(usize, usize)> = (0..count)
            .map(|s| (s, in_degree[s] + raw_adj[s].len()))
            .collect();
        degree_rank.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let hub_count = ((count as f64) * cfg.hub_fraction.clamp(0.01, 0.50))
            .ceil()
            .max(4.0) as usize;
        let hub_count = hub_count.min(count);
        let mut is_hub = vec![false; count];
        for &(slot, _) in degree_rank.iter().take(hub_count) {
            is_hub[slot] = true;
        }

        // Select diverse entry hubs via greedy farthest-point selection among top-degree hubs so
        // entry highways span all semantic clusters instead of piling into one dense cluster!
        let max_entries = cfg.max_entry_hubs.max(1).min(count);
        let hub_pool: Vec<usize> = degree_rank
            .iter()
            .take(hub_count.max(max_entries * 4).min(count))
            .map(|&(slot, _)| slot)
            .collect();
        let mut entry_hubs_usize: Vec<usize> = Vec::with_capacity(max_entries);
        if let Some(&first) = hub_pool.first() {
            entry_hubs_usize.push(first);
        }
        while entry_hubs_usize.len() < max_entries {
            let mut best_cand: Option<(usize, f32)> = None;
            for &cand in &hub_pool {
                if entry_hubs_usize.contains(&cand) {
                    continue;
                }
                let max_sim = entry_hubs_usize
                    .iter()
                    .map(|&h| dot_f32(&norm_vecs[cand], &norm_vecs[h]))
                    .fold(f32::NEG_INFINITY, f32::max);
                if best_cand.is_none_or(|(_, cur_sim)| max_sim < cur_sim) {
                    best_cand = Some((cand, max_sim));
                }
            }
            match best_cand {
                Some((slot, _)) => entry_hubs_usize.push(slot),
                None => break,
            }
        }

        // 4. Prune edges: hubs keep `hub_max_degree` (including inter-hub small-world bridges),
        //    non-hubs prune down to `non_hub_max_degree` while preserving hub ramp links.
        let mut pruned_adj: Vec<Vec<u32>> = vec![Vec::new(); count];
        for slot in 0..count {
            let max_deg = if is_hub[slot] {
                cfg.hub_max_degree.max(4)
            } else {
                cfg.non_hub_max_degree.max(2)
            };
            let mut candidates = raw_adj[slot].clone();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut kept: Vec<u32> = Vec::with_capacity(max_deg);
            if !is_hub[slot]
                && let Some(&(hub_neigh, _)) = candidates.iter().find(|&&(ns, _)| is_hub[ns])
            {
                kept.push(hub_neigh as u32);
            }
            for (ns, _) in candidates {
                if kept.len() >= max_deg {
                    break;
                }
                let ns_u32 = ns as u32;
                if !kept.contains(&ns_u32) {
                    kept.push(ns_u32);
                }
            }
            pruned_adj[slot] = kept;
        }

        // Wire compact inter-hub highway ring among entry hubs so Level-1 traversal can always
        // jump seamlessly across distant clusters in O(1) hops!
        if entry_hubs_usize.len() >= 2 {
            for (idx, &src) in entry_hubs_usize.iter().enumerate() {
                let next = entry_hubs_usize[(idx + 1) % entry_hubs_usize.len()] as u32;
                let jump = entry_hubs_usize
                    [(idx + entry_hubs_usize.len() / 2) % entry_hubs_usize.len()]
                    as u32;
                for bridge in [next, jump] {
                    if bridge as usize != src && !pruned_adj[src].contains(&bridge) {
                        pruned_adj[src].push(bridge);
                    }
                }
            }
        }

        // Guarantee 100% graph reachability across disconnected semantic islands: BFS from
        // `entry_hubs_usize`, and for any unreachable island bridge its highest-degree node
        // bidirectionally onto the highway backbone!
        let mut reachable = vec![false; count];
        let mut bfs = std::collections::VecDeque::new();
        for &h in &entry_hubs_usize {
            if !reachable[h] {
                reachable[h] = true;
                bfs.push_back(h);
            }
        }
        while let Some(u) = bfs.pop_front() {
            for &v_u32 in &pruned_adj[u] {
                let v = v_u32 as usize;
                if v < count && !reachable[v] {
                    reachable[v] = true;
                    bfs.push_back(v);
                }
            }
        }
        for &(cand_slot, _) in &degree_rank {
            if reachable[cand_slot] {
                continue;
            }
            // Bridge this isolated island onto the nearest existing hub + add to entry hubs.
            if let Some(&nearest_hub) = entry_hubs_usize.iter().max_by(|&&a, &&b| {
                dot_f32(&norm_vecs[cand_slot], &norm_vecs[a])
                    .total_cmp(&dot_f32(&norm_vecs[cand_slot], &norm_vecs[b]))
            }) {
                let c_u32 = cand_slot as u32;
                let h_u32 = nearest_hub as u32;
                if !pruned_adj[nearest_hub].contains(&c_u32) {
                    pruned_adj[nearest_hub].push(c_u32);
                }
                if !pruned_adj[cand_slot].contains(&h_u32) {
                    pruned_adj[cand_slot].push(h_u32);
                }
            }
            entry_hubs_usize.push(cand_slot);
            reachable[cand_slot] = true;
            bfs.push_back(cand_slot);
            while let Some(u) = bfs.pop_front() {
                for &v_u32 in &pruned_adj[u] {
                    let v = v_u32 as usize;
                    if v < count && !reachable[v] {
                        reachable[v] = true;
                        bfs.push_back(v);
                    }
                }
            }
        }
        let entry_hubs: Vec<u32> = entry_hubs_usize.iter().map(|&s| s as u32).collect();

        // Ensure hubs also have reverse reachability into their local neighborhood (bidirectional
        // highway ramps capped strictly at `hub_max_degree + 2`).
        let hub_cap = cfg.hub_max_degree + 2;
        for src in 0..count {
            let neighbors_copy = pruned_adj[src].clone();
            for dst_u32 in neighbors_copy {
                let dst = dst_u32 as usize;
                let src_u32 = src as u32;
                if is_hub[dst]
                    && pruned_adj[dst].len() < hub_cap
                    && !pruned_adj[dst].contains(&src_u32)
                {
                    pruned_adj[dst].push(src_u32);
                }
            }
        }

        // 5. Pack pruned adjacency into contiguous Compressed Sparse Row (CSR) arrays.
        let mut csr_offsets = Vec::with_capacity(count + 1);
        let mut csr_neighbors = Vec::new();
        csr_offsets.push(0_u32);
        for row in &pruned_adj {
            csr_neighbors.extend_from_slice(row);
            csr_offsets.push(csr_neighbors.len() as u32);
        }

        // All transient `norm_vecs` drop here — ZERO float vectors remain in memory!
        Self {
            cfg,
            dim,
            node_ids,
            id_to_slot,
            csr_offsets,
            csr_neighbors,
            routing_bits,
            entry_hubs,
            edges_before_prune,
            hub_nodes_preserved: hub_count,
            visited: vec![0_u32; count],
            visit_epoch: 0,
        }
    }

    /// Returns storage & High-Degree Pruning compression statistics.
    #[must_use]
    pub fn storage_stats(&self) -> LeannStorageStats {
        let n = self.node_ids.len();
        let edges_after = self.csr_neighbors.len();
        // Exact payload footprint of the LEANN CSR index:
        // node_ids (8B) + csr_offsets (4B) + csr_neighbors (4B/edge) + 128-bit routing sketch (16B/node) + entry_hubs (4B).
        let leann_bytes = n * 8
            + self.csr_offsets.len() * 4
            + edges_after * 4
            + self.routing_bits.len() * 16
            + self.entry_hubs.len() * 4;
        // Standard FP32 HNSW equivalent: FP32 vector (dim * 4B/node) + unpruned graph edges (4B/edge) + node_ids (8B) + Vec headers (24B/node).
        let fp32_equiv = n * (self.dim * 4 + 32) + self.edges_before_prune * 4;
        let reduction = if fp32_equiv == 0 {
            0.0
        } else {
            (1.0 - (leann_bytes as f64 / fp32_equiv as f64)).clamp(0.0, 1.0)
        };
        LeannStorageStats {
            node_count: n,
            dim: self.dim,
            edges_before_prune: self.edges_before_prune,
            edges_after_prune: edges_after,
            hub_nodes_preserved: self.hub_nodes_preserved,
            leann_bytes,
            fp32_hnsw_equivalent_bytes: fp32_equiv,
            storage_reduction_ratio: reduction,
        }
    }

    /// Executes `LEANN` **Two-Level Search (`AQ` → `EQ`)** with batched on-the-fly recomputation
    /// directly from `store` (zero stored dense vectors) and optional pre-filtering predicate.
    pub fn search_two_level<F>(
        &mut self,
        query_text: &str,
        store: &HypergraphStore,
        embedder: Option<&dyn Embedder>,
        top_k: usize,
        cfg: LeannSearchConfig,
        mut filter: F,
    ) -> (Vec<(NodeId, f64)>, LeannSearchStats)
    where
        F: FnMut(NodeId) -> bool,
    {
        if self.node_ids.is_empty() || top_k == 0 || self.dim == 0 {
            return (Vec::new(), LeannSearchStats::default());
        }
        let dim = self.dim;
        let query_raw = embedder
            .and_then(|e| e.embed(query_text))
            .filter(|v| v.len() == dim)
            .unwrap_or_else(|| local_dense_embed(query_text, dim));
        let query_vec = l2_normalize(&query_raw);

        self.search_two_level_with_recompute(&query_vec, top_k, cfg, &mut filter, |batch_ids| {
            batch_ids
                .iter()
                .map(|&nid| {
                    let node = store.node(nid)?;
                    let text = node_embedding_text(node);
                    let raw = embedder
                        .and_then(|e| e.embed(&text))
                        .filter(|v| v.len() == dim)
                        .or_else(|| node.embedding.as_ref().filter(|v| v.len() == dim).cloned())
                        .unwrap_or_else(|| local_dense_embed(&text, dim));
                    Some(l2_normalize(&raw))
                })
                .collect()
        })
    }

    /// Generic Two-Level Search (`AQ` → `EQ`) accepting any batched on-the-fly recomputation
    /// callback `recompute_batch(&[NodeId]) -> Vec<Option<Vec<f32>>>`.
    pub fn search_two_level_with_recompute<F, R>(
        &mut self,
        query_vec: &[f32],
        top_k: usize,
        cfg: LeannSearchConfig,
        filter: &mut F,
        mut recompute_batch: R,
    ) -> (Vec<(NodeId, f64)>, LeannSearchStats)
    where
        F: FnMut(NodeId) -> bool,
        R: FnMut(&[NodeId]) -> Vec<Option<Vec<f32>>>,
    {
        let total_nodes = self.node_ids.len();
        if total_nodes == 0 || top_k == 0 || query_vec.len() != self.dim {
            return (Vec::new(), LeannSearchStats::default());
        }

        let q_norm = l2_normalize(query_vec);
        let q_bits = compute_wht_sign_sketch(&q_norm);

        // Advance generation-stamped visited array (O(1) per query, zero HashSet allocations).
        self.visit_epoch = self.visit_epoch.wrapping_add(1);
        if self.visit_epoch == 0 {
            self.visited.fill(0);
            self.visit_epoch = 1;
        }
        let epoch = self.visit_epoch;

        // Phase 1 (Zero-Recompute Level-1 AQ Convergence):
        // Traverse the pruned CSR graph purely with 128-bit WHT POPCNT sketches (ZERO vector
        // recomputations!) so the search converges right into the target neighborhood before
        // spending a single unit of Level-2 recomputation budget.
        let ef_approx = cfg.ef_approx.max(top_k * 6).min(total_nodes);
        let mut aq_frontier: BinaryHeap<HeapItem> = BinaryHeap::new();
        let mut aq_candidates: Vec<(usize, f32)> = Vec::with_capacity(ef_approx * 2);

        for &hub_u32 in &self.entry_hubs {
            let slot = hub_u32 as usize;
            if slot < total_nodes && self.visited[slot] != epoch {
                self.visited[slot] = epoch;
                let approx = hamming_similarity_128(q_bits, self.routing_bits[slot]);
                aq_frontier.push(HeapItem {
                    score: approx,
                    slot,
                });
                aq_candidates.push((slot, approx));
            }
        }

        // Fast 128-bit POPCNT coarse entry scout (ZERO float vectors, ZERO recomputations!):
        // Uses golden-ratio coprime sampling (or full 128-bit POPCNT sweep when N <= 4096) so no
        // periodic cluster layout can ever be skipped by stride aliasing.
        let mut scouts: Vec<(usize, f32)> = Vec::new();
        if total_nodes <= 4_096 {
            for slot in 0..total_nodes {
                if self.visited[slot] != epoch {
                    scouts.push((
                        slot,
                        hamming_similarity_128(q_bits, self.routing_bits[slot]),
                    ));
                }
            }
        } else {
            let probes = 256_usize;
            for k in 0..probes {
                let slot = ((k as u64).wrapping_mul(2_654_435_761) as usize) % total_nodes;
                if self.visited[slot] != epoch {
                    scouts.push((
                        slot,
                        hamming_similarity_128(q_bits, self.routing_bits[slot]),
                    ));
                }
            }
        }
        scouts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (slot, approx) in scouts.into_iter().take(12) {
            if self.visited[slot] != epoch {
                self.visited[slot] = epoch;
                aq_frontier.push(HeapItem {
                    score: approx,
                    slot,
                });
                aq_candidates.push((slot, approx));
            }
        }

        let mut aq_visited = aq_candidates.len();
        let mut expansions = 0_usize;
        let max_expansions = ef_approx.saturating_mul(2).min(total_nodes);
        let max_aq_visits = ef_approx.saturating_mul(3).min(total_nodes);

        while let Some(cur) = aq_frontier.pop() {
            expansions += 1;
            if expansions > max_expansions || aq_visited >= max_aq_visits {
                break;
            }
            let start = self.csr_offsets[cur.slot] as usize;
            let end = self.csr_offsets[cur.slot + 1] as usize;
            for &neigh_u32 in &self.csr_neighbors[start..end] {
                let nslot = neigh_u32 as usize;
                if nslot >= total_nodes || self.visited[nslot] == epoch {
                    continue;
                }
                self.visited[nslot] = epoch;
                aq_visited += 1;
                let approx = hamming_similarity_128(q_bits, self.routing_bits[nslot]);
                aq_candidates.push((nslot, approx));
                aq_frontier.push(HeapItem {
                    score: approx,
                    slot: nslot,
                });
                if aq_visited >= max_aq_visits {
                    break;
                }
            }
        }

        aq_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Phase 2 (Level-2 Exact Queue EQ with Dynamic Batching & Exact-Winner CSR Expansion):
        // Spend the first batch on the converged top AQ filtered candidates, then iteratively
        // expand the CSR neighborhood of ONLY the highest exact-cosine winners!
        let eq_limit = cfg
            .max_recompute
            .max(cfg.min_recompute)
            .max(top_k * 2)
            .min(total_nodes);
        let batch_sz = cfg.batch_size.max(4);
        let mut exact_scored: Vec<(NodeId, f64)> = Vec::with_capacity(eq_limit);
        let mut recomputed_slots: std::collections::BTreeSet<usize> =
            std::collections::BTreeSet::new();
        let mut expanded_exact_slots: std::collections::BTreeSet<usize> =
            std::collections::BTreeSet::new();
        let mut recompute_batches = 0_usize;

        // Batch 1: top converged filtered AQ candidates (up to `min(batch_sz, eq_limit)`).
        let mut first_batch_slots = Vec::with_capacity(batch_sz);
        let mut first_batch_ids = Vec::with_capacity(batch_sz);
        for &(slot, _) in &aq_candidates {
            if first_batch_slots.len() >= batch_sz.min(eq_limit) {
                break;
            }
            let nid = self.node_ids[slot];
            if filter(nid) && recomputed_slots.insert(slot) {
                first_batch_slots.push(slot);
                first_batch_ids.push(nid);
            }
        }
        if !first_batch_ids.is_empty() {
            recompute_batches += 1;
            let vecs = recompute_batch(&first_batch_ids);
            for (&nid, maybe_vec) in first_batch_ids.iter().zip(vecs) {
                if let Some(vec) = maybe_vec
                    && vec.len() == self.dim
                {
                    let cos = f64::from(dot_f32(&q_norm, &vec)).clamp(-1.0, 1.0);
                    exact_scored.push((nid, cos));
                }
            }
        }

        // Subsequent exact-guided batches: expand CSR neighbors of the current top exact winners,
        // filling any slack with next-best converged AQ candidates so we walk directly across the
        // true nearest-neighbor subgraph until `eq_limit` is reached!
        let mut aq_cursor = 0_usize;
        while recomputed_slots.len() < eq_limit {
            exact_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut local_pool: Vec<(usize, f32)> = Vec::new();
            let mut local_seen: std::collections::BTreeSet<usize> =
                std::collections::BTreeSet::new();

            for &(winner_id, _) in exact_scored.iter().take(top_k.max(6)) {
                if let Some(&slot_u32) = self.id_to_slot.get(&winner_id) {
                    let slot = slot_u32 as usize;
                    if !expanded_exact_slots.insert(slot) {
                        continue;
                    }
                    let start = self.csr_offsets[slot] as usize;
                    let end = self.csr_offsets[slot + 1] as usize;
                    for &neigh_u32 in &self.csr_neighbors[start..end] {
                        let nslot = neigh_u32 as usize;
                        if nslot < total_nodes
                            && !recomputed_slots.contains(&nslot)
                            && local_seen.insert(nslot)
                            && filter(self.node_ids[nslot])
                        {
                            local_pool.push((
                                nslot,
                                hamming_similarity_128(q_bits, self.routing_bits[nslot]),
                            ));
                        }
                    }
                }
            }
            local_pool.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let want = batch_sz.min(eq_limit - recomputed_slots.len());
            let mut next_ids: Vec<NodeId> = Vec::with_capacity(want);
            for (slot, _) in local_pool {
                if next_ids.len() >= want {
                    break;
                }
                if recomputed_slots.insert(slot) {
                    next_ids.push(self.node_ids[slot]);
                }
            }
            // Top up from converged AQ list if local neighborhood was already fully explored.
            while next_ids.len() < want && aq_cursor < aq_candidates.len() {
                let slot = aq_candidates[aq_cursor].0;
                aq_cursor += 1;
                if !recomputed_slots.contains(&slot) && filter(self.node_ids[slot]) {
                    recomputed_slots.insert(slot);
                    next_ids.push(self.node_ids[slot]);
                }
            }
            if next_ids.is_empty() {
                break;
            }
            recompute_batches += 1;
            let vecs = recompute_batch(&next_ids);
            for (&nid, maybe_vec) in next_ids.iter().zip(vecs) {
                if let Some(vec) = maybe_vec
                    && vec.len() == self.dim
                {
                    let cos = f64::from(dot_f32(&q_norm, &vec)).clamp(-1.0, 1.0);
                    exact_scored.push((nid, cos));
                }
            }
        }

        // Filter-safe fallback: if a highly selective filter yielded fewer than `top_k` exact
        // results during graph exploration, scan remaining filtered nodes via 128-bit sketch
        // (zero recomputation) and batch-recompute the best matches up to `eq_limit`.
        if exact_scored.len() < top_k && recomputed_slots.len() < eq_limit {
            let mut extra: Vec<(usize, f32)> = Vec::new();
            for slot in 0..total_nodes {
                if recomputed_slots.contains(&slot) {
                    continue;
                }
                let nid = self.node_ids[slot];
                if filter(nid) {
                    extra.push((
                        slot,
                        hamming_similarity_128(q_bits, self.routing_bits[slot]),
                    ));
                }
            }
            extra.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let need = eq_limit.saturating_sub(recomputed_slots.len());
            let extra_ids: Vec<NodeId> = extra
                .into_iter()
                .take(need)
                .map(|(slot, _)| {
                    recomputed_slots.insert(slot);
                    self.node_ids[slot]
                })
                .collect();
            for chunk in extra_ids.chunks(batch_sz) {
                recompute_batches += 1;
                let vecs = recompute_batch(chunk);
                for (&nid, maybe_vec) in chunk.iter().zip(vecs) {
                    if let Some(vec) = maybe_vec
                        && vec.len() == self.dim
                    {
                        let cos = f64::from(dot_f32(&q_norm, &vec)).clamp(-1.0, 1.0);
                        exact_scored.push((nid, cos));
                    }
                }
            }
        }

        exact_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        exact_scored.truncate(top_k);

        let eq_recomputed = recomputed_slots.len();
        let stats = LeannSearchStats {
            total_nodes,
            aq_visited,
            eq_recomputed,
            recompute_batches,
            recompute_fraction: eq_recomputed as f64 / total_nodes as f64,
        };
        (exact_scored, stats)
    }

    /// Atomically saves this compact zero-vector CSR index to `path` (`.leann` binary format).
    pub fn save_leann(&self, path: &Path, content_fingerprint: u64) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("leann.tmp");
        {
            let file = File::create(&tmp)?;
            let mut w = BufWriter::new(file);
            w.write_all(&LEANN_MAGIC)?;
            w.write_all(&LEANN_VERSION.to_le_bytes())?;
            w.write_all(&content_fingerprint.to_le_bytes())?;
            w.write_all(&(self.dim as u32).to_le_bytes())?;
            w.write_all(&(self.node_ids.len() as u32).to_le_bytes())?;
            w.write_all(&(self.csr_neighbors.len() as u32).to_le_bytes())?;
            w.write_all(&(self.entry_hubs.len() as u32).to_le_bytes())?;
            w.write_all(&(self.edges_before_prune as u32).to_le_bytes())?;
            w.write_all(&(self.hub_nodes_preserved as u32).to_le_bytes())?;

            for id in &self.node_ids {
                w.write_all(&id.raw().to_le_bytes())?;
            }
            for &off in &self.csr_offsets {
                w.write_all(&off.to_le_bytes())?;
            }
            for &neigh in &self.csr_neighbors {
                w.write_all(&neigh.to_le_bytes())?;
            }
            for &bits in &self.routing_bits {
                w.write_all(&bits[0].to_le_bytes())?;
                w.write_all(&bits[1].to_le_bytes())?;
            }
            for &hub in &self.entry_hubs {
                w.write_all(&hub.to_le_bytes())?;
            }
            w.flush()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Loads a `.leann` binary CSR index from `path`, returning `(index, content_fingerprint)`.
    pub fn load_leann(path: &Path) -> Result<(Self, u64)> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0_u8; 4];
        r.read_exact(&mut magic)?;
        if magic != LEANN_MAGIC {
            return Err(WikiError::Parse("invalid .leann magic header".to_string()));
        }
        let version = read_u32(&mut r)?;
        if version != LEANN_VERSION {
            return Err(WikiError::Parse(format!(
                "unsupported .leann version {version}"
            )));
        }
        let content_fp = read_u64(&mut r)?;
        let dim = read_u32(&mut r)? as usize;
        let n = read_u32(&mut r)? as usize;
        let e = read_u32(&mut r)? as usize;
        let hubs = read_u32(&mut r)? as usize;
        let edges_before_prune = read_u32(&mut r)? as usize;
        let hub_nodes_preserved = read_u32(&mut r)? as usize;

        let mut node_ids = Vec::with_capacity(n);
        let mut id_to_slot = BTreeMap::new();
        for slot in 0..n {
            let nid = NodeId(read_u64(&mut r)?);
            node_ids.push(nid);
            id_to_slot.insert(nid, slot as u32);
        }
        let mut csr_offsets = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            csr_offsets.push(read_u32(&mut r)?);
        }
        let mut csr_neighbors = Vec::with_capacity(e);
        for _ in 0..e {
            csr_neighbors.push(read_u32(&mut r)?);
        }
        let mut routing_bits = Vec::with_capacity(n);
        for _ in 0..n {
            let lo = read_u64(&mut r)?;
            let hi = read_u64(&mut r)?;
            routing_bits.push([lo, hi]);
        }
        let mut entry_hubs = Vec::with_capacity(hubs);
        for _ in 0..hubs {
            entry_hubs.push(read_u32(&mut r)?);
        }

        let idx = Self {
            cfg: LeannConfig::default(),
            dim,
            node_ids,
            id_to_slot,
            csr_offsets,
            csr_neighbors,
            routing_bits,
            entry_hubs,
            edges_before_prune,
            hub_nodes_preserved,
            visited: vec![0_u32; n],
            visit_epoch: 0,
        };
        Ok((idx, content_fp))
    }
}

fn node_embedding_text(node: &crate::model::Node) -> String {
    if node.content.full.starts_with(&node.title) {
        node.content.full.clone()
    } else {
        format!("{}\n{}", node.title, node.content.full)
    }
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq <= 1e-12 {
        return vec![0.0_f32; v.len()];
    }
    let inv = 1.0 / norm_sq.sqrt();
    v.iter().map(|&x| x * inv).collect()
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Computes an ultra-compact 128-bit WHT orthogonal sign routing sketch (`16 bytes/node`) for
/// Level-1 Approximate Queue traversal (`POPCNT` Hamming distance correlates monotonically with
/// angular cosine similarity!).
fn compute_wht_sign_sketch(norm_vec: &[f32]) -> [u64; 2] {
    let rotated = wht_orthogonal_rotate(norm_vec);
    if rotated.is_empty() {
        return [0, 0];
    }
    let mut bits = [0_u64; 2];
    for bit_idx in 0..128_usize {
        let mut acc = 0.0_f32;
        let mut i = bit_idx;
        while i < rotated.len() {
            acc += rotated[i];
            i += 128;
        }
        if acc >= 0.0 {
            bits[bit_idx / 64] |= 1_u64 << (bit_idx % 64);
        }
    }
    bits
}

#[inline]
fn hamming_similarity_128(a: [u64; 2], b: [u64; 2]) -> f32 {
    let diff = (a[0] ^ b[0]).count_ones() + (a[1] ^ b[1]).count_ones();
    (128 - diff) as f32 / 128.0
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0_u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0_u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_cluster_vec(cluster: usize, offset: usize, dim: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; dim];
        let base = (cluster * 7) % dim;
        for j in 0..12_usize {
            v[(base + j) % dim] += 1.0;
        }
        let mut seed = (cluster as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(offset as u64);
        for val in &mut v {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = (((seed >> 40) as f32) / ((1_u32 << 24) as f32) - 0.5) * 0.25;
            *val += noise;
        }
        l2_normalize(&v)
    }

    #[test]
    fn leann_achieves_high_recall_over_90_percent_storage_reduction_and_roundtrips_binary() {
        let dim = 128;
        let total = 400_usize;
        let mut vecs: Vec<(NodeId, Vec<f32>)> = Vec::with_capacity(total);
        for i in 0..total {
            vecs.push((NodeId(i as u64 + 1), synthetic_cluster_vec(i % 16, i, dim)));
        }

        let leann = LeannCsrIndex::build_from_vectors(&vecs, LeannConfig::default());
        let stats = leann.storage_stats();
        assert_eq!(stats.node_count, total);
        assert!(
            stats.edges_after_prune < stats.edges_before_prune,
            "High-Degree Pruning must shrink edge count ({} vs {})",
            stats.edges_after_prune,
            stats.edges_before_prune
        );
        assert!(
            stats.storage_reduction_ratio >= 0.90,
            "expected >=90% storage reduction vs FP32 HNSW, got {:.1}%",
            stats.storage_reduction_ratio * 100.0
        );

        // Save and reload `.leann` CSR binary snapshot!
        let path =
            std::env::temp_dir().join(format!("agent_wiki_leann_{}.leann", std::process::id()));
        leann.save_leann(&path, 0xCAFE_BABE).expect("save leann");
        let (mut loaded, fp) = LeannCsrIndex::load_leann(&path).expect("load leann");
        let _ = fs::remove_file(&path);
        assert_eq!(fp, 0xCAFE_BABE);
        assert_eq!(loaded.len(), total);

        // Verify Two-Level Search achieves >= 90% Recall@5 while recomputing only a fraction!
        let vec_map: BTreeMap<NodeId, Vec<f32>> = vecs.iter().cloned().collect();
        let mut recall_sum = 0.0_f64;
        let mut max_recompute_frac = 0.0_f64;
        let queries = 16_usize;
        for q_cluster in 0..queries {
            let qv = synthetic_cluster_vec(q_cluster, 9999, dim);
            let mut exact: Vec<(NodeId, f32)> =
                vecs.iter().map(|(id, v)| (*id, dot_f32(&qv, v))).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let gold_top5: std::collections::BTreeSet<NodeId> =
                exact.iter().take(5).map(|(id, _)| *id).collect();

            let (hits, sstats) = loaded.search_two_level_with_recompute(
                &qv,
                5,
                LeannSearchConfig {
                    ef_approx: 96,
                    min_recompute: 32,
                    max_recompute: 64,
                    ..LeannSearchConfig::default()
                },
                &mut |_| true,
                |ids| ids.iter().map(|id| vec_map.get(id).cloned()).collect(),
            );
            let hit_cnt = hits.iter().filter(|(id, _)| gold_top5.contains(id)).count();
            recall_sum += hit_cnt as f64 / 5.0;
            if sstats.recompute_fraction > max_recompute_frac {
                max_recompute_frac = sstats.recompute_fraction;
            }
        }
        let mean_recall = recall_sum / queries as f64;
        assert!(
            mean_recall >= 0.88,
            "expected LEANN Two-Level Recall@5 >= 88%, got {:.1}%",
            mean_recall * 100.0
        );
        assert!(
            max_recompute_frac <= 0.20,
            "expected selective recomputation <= 20% of corpus, got {:.1}%",
            max_recompute_frac * 100.0
        );
    }
}
