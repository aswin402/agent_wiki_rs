//! Pure-`std` `TurboQuant` Vector Index (Google Research ICLR 2026 / `RyanCodrai/turbovec`-inspired,
//! 0 external crates, `#![forbid(unsafe_code)]`).
//!
//! Combines four data-oblivious, zero-training mathematical primitives for ultra-compact,
//! filter-friendly, high-recall vector search:
//! 1. **Orthogonal Walsh-Hadamard Rotation (`FWHT`):** Spreads coordinate outliers uniformly so
//!    each rotated coordinate of a unit-norm vector follows an analytic $\mathcal{N}(0, 1/p)$
//!    distribution regardless of input dataset domain.
//! 2. **Optimal Analytic Lloyd-Max Scalar Quantization (`2-bit` = `15.5×`, `4-bit` = `7.8×` vs FP32):**
//!    Uses exact precomputed standard-normal Lloyd-Max centroids (`4` levels for 2-bit, `16` levels
//!    for 4-bit) — zero k-means training, zero codebook rebuilds, instant online insert/delete.
//! 3. **1-Bit `QJL` (Quantized Johnson-Lindenstrauss) Unbiased Residual Correction:**
//!    Projects the quantization residual $r = y - \hat{y}$ through an independent signed FWHT
//!    and stores 1 sign bit per coordinate plus `||r||_2`. By Stein's Lemma,
//!    `est(q, x) = <q1, y_hat> + ||r||_2 * sqrt(pi / (2p)) * <q2, s_r>`
//!    eliminates inner-product shrinkage bias during staged shortlist rescoring.
//! 4. **Cache-Friendly Contiguous Byte-Chunk `LUT` Flat Scan + Bitmask Pre-Filtering + Incremental `.tq` Sync:**
//!    Precomputes a 256-entry query lookup table per packed code byte (`4` coords/byte for 2-bit,
//!    `2` coords/byte for 4-bit) so scanning each vector reduces to contiguous indexed additions with
//!    native allowlist/filter skipping and 100% quantization-bound recall even at 99% filter selectivity.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::model::{NodeId, NodeStatus};
use crate::retrieval::Embedder;
use crate::retrieval::vector_index::{local_dense_embed, wht_orthogonal_rotate};

const TQ_MAGIC: &[u8; 8] = b"AWTQ0001";
const TQ_OP_UPSERT: u8 = 1;
const TQ_OP_DELETE: u8 = 2;

/// Exact optimal 2-bit (4-level) Lloyd-Max centroids for $\mathcal{N}(0, 1)$.
const LLOYD_MAX_2BIT_CENTROIDS: [f32; 4] = [-1.510_417_6, -0.452_780_04, 0.452_780_04, 1.510_417_6];
/// Optimal 2-bit decision thresholds (midpoints between adjacent centroids).
const LLOYD_MAX_2BIT_THRESHOLDS: [f32; 3] = [-0.981_598_8, 0.0, 0.981_598_8];

/// Exact optimal 4-bit (16-level) Lloyd-Max centroids for $\mathcal{N}(0, 1)$ (Max, 1960).
#[allow(clippy::approx_constant)]
const LLOYD_MAX_4BIT_CENTROIDS: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284, 0.1284, 0.3881, 0.6568,
    0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
];
/// Optimal 4-bit decision thresholds (midpoints between adjacent centroids).
const LLOYD_MAX_4BIT_THRESHOLDS: [f32; 15] = [
    -2.4008, -1.8435, -1.4371, -1.0993, -0.7996, -0.522_45, -0.258_25, 0.0, 0.258_25, 0.522_45,
    0.7996, 1.0993, 1.4371, 1.8435, 2.4008,
];

/// Bit-width mode for [`TurboQuantIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboBitWidth {
    /// 2 bits per coordinate (`4` coords/byte, `~15.5×` smaller than FP32 before QJL).
    Bits2,
    /// 4 bits per coordinate (`2` coords/byte, `~7.8×` smaller than FP32 before QJL).
    Bits4,
}

impl TurboBitWidth {
    /// Raw bit count (`2` or `4`).
    #[must_use]
    pub const fn bits(self) -> u8 {
        match self {
            Self::Bits2 => 2,
            Self::Bits4 => 4,
        }
    }

    /// Parses bit width from `u8`.
    #[must_use]
    pub const fn from_u8(b: u8) -> Option<Self> {
        match b {
            2 => Some(Self::Bits2),
            4 => Some(Self::Bits4),
            _ => None,
        }
    }

    /// Bytes required per padded vector for Lloyd-Max codes alone.
    #[must_use]
    pub const fn code_bytes(self, padded_dim: usize) -> usize {
        match self {
            Self::Bits2 => padded_dim.div_ceil(4),
            Self::Bits4 => padded_dim.div_ceil(2),
        }
    }
}

/// Configuration for [`TurboQuantIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurboQuantConfig {
    /// Bit width (`Bits2` or `Bits4`, default `Bits4`).
    pub bit_width: TurboBitWidth,
    /// Enable 1-bit `QJL` residual sign correction for unbiased inner products (default `true`).
    pub use_qjl_residual: bool,
    /// Multiplier for Stage-1 shortlist before Stage-2 QJL rescoring (default `8`, min `32` items).
    pub rescore_multiplier: usize,
}

impl Default for TurboQuantConfig {
    fn default() -> Self {
        Self {
            bit_width: TurboBitWidth::Bits4,
            use_qjl_residual: true,
            rescore_multiplier: 8,
        }
    }
}

/// Storage and compression telemetry for [`TurboQuantIndex`].
#[derive(Debug, Clone, PartialEq)]
pub struct TurboQuantStats {
    /// Active (non-deleted) vectors indexed.
    pub active_vectors: usize,
    /// Total allocated slots (including tombstones).
    pub total_slots: usize,
    /// Original embedding dimension.
    pub dim: usize,
    /// Power-of-two padded WHT dimension.
    pub padded_dim: usize,
    /// Configured bit width (`2` or `4`).
    pub bits: u8,
    /// Whether 1-bit QJL residual correction is active.
    pub qjl_enabled: bool,
    /// Bytes used by compressed codes + QJL residual metadata.
    pub compressed_bytes: usize,
    /// Equivalent raw FP32 flat storage bytes (`active_vectors * dim * 4`).
    pub fp32_baseline_bytes: usize,
    /// Compression ratio (`fp32_baseline_bytes / compressed_bytes`).
    pub compression_ratio: f64,
    /// Number of dirty pending delta ops waiting for [`TurboQuantIndex::sync_file`].
    pub pending_delta_ops: usize,
}

/// Result of an incremental [`TurboQuantIndex::sync_file`] operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurboSyncReport {
    /// `true` if deltas were appended incrementally without rewriting existing records.
    pub incremental_append: bool,
    /// Number of delta records flushed to disk.
    pub ops_written: usize,
    /// Total file size in bytes after sync.
    pub total_file_bytes: usize,
}

#[derive(Debug, Clone)]
enum PendingDelta {
    Upsert { slot: usize },
    Delete { node_id: NodeId },
}

/// Data-oblivious `TurboQuant` compressed flat vector index (`Lloyd-Max` + `1-bit QJL` + `Byte-LUT`).
#[derive(Debug, Clone)]
pub struct TurboQuantIndex {
    config: TurboQuantConfig,
    dim: usize,
    padded_dim: usize,
    code_bytes_per_vec: usize,
    qjl_words_per_vec: usize,
    /// Parallel dense arrays for cache-sequential flat scanning.
    slot_node_ids: Vec<NodeId>,
    slot_active: Vec<bool>,
    /// Contiguous packed Lloyd-Max codes: `slot * code_bytes_per_vec .. (slot + 1) * code_bytes_per_vec`.
    codes_slab: Vec<u8>,
    /// Per-vector residual norm $\|r\|_2$ for 1-bit QJL unbiased rescoring.
    residual_norms: Vec<f32>,
    /// Contiguous packed 1-bit QJL sign words: `slot * qjl_words_per_vec ..`.
    qjl_bits_slab: Vec<u64>,
    /// Fast `NodeId -> slot` lookup.
    id_to_slot: BTreeMap<NodeId, usize>,
    active_count: usize,
    /// Incremental sync tracking.
    pending_deltas: Vec<PendingDelta>,
    synced_path: Option<String>,
}

impl Default for TurboQuantIndex {
    fn default() -> Self {
        Self::new(0, TurboQuantConfig::default())
    }
}

impl TurboQuantIndex {
    /// Creates an empty [`TurboQuantIndex`] for dimension `dim` (auto-initialized on first upsert if `0`).
    #[must_use]
    pub fn new(dim: usize, config: TurboQuantConfig) -> Self {
        let padded_dim = if dim == 0 {
            0
        } else {
            dim.next_power_of_two().max(4)
        };
        let code_bytes_per_vec = if padded_dim == 0 {
            0
        } else {
            config.bit_width.code_bytes(padded_dim)
        };
        let qjl_words_per_vec = if padded_dim == 0 || !config.use_qjl_residual {
            0
        } else {
            padded_dim.div_ceil(64)
        };
        Self {
            config,
            dim,
            padded_dim,
            code_bytes_per_vec,
            qjl_words_per_vec,
            slot_node_ids: Vec::new(),
            slot_active: Vec::new(),
            codes_slab: Vec::new(),
            residual_norms: Vec::new(),
            qjl_bits_slab: Vec::new(),
            id_to_slot: BTreeMap::new(),
            active_count: 0,
            pending_deltas: Vec::new(),
            synced_path: None,
        }
    }

    /// Number of active vectors.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.active_count
    }

    /// Whether no active vectors are indexed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    /// Configured dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns storage & compression statistics.
    #[must_use]
    pub fn stats(&self) -> TurboQuantStats {
        let per_vec_bytes = self.code_bytes_per_vec
            + if self.config.use_qjl_residual {
                4 + self.qjl_words_per_vec * 8
            } else {
                0
            };
        let compressed_bytes = self.active_count * per_vec_bytes;
        let fp32_baseline_bytes = self.active_count * self.dim * 4;
        let compression_ratio = if compressed_bytes == 0 {
            0.0
        } else {
            fp32_baseline_bytes as f64 / compressed_bytes as f64
        };
        TurboQuantStats {
            active_vectors: self.active_count,
            total_slots: self.slot_node_ids.len(),
            dim: self.dim,
            padded_dim: self.padded_dim,
            bits: self.config.bit_width.bits(),
            qjl_enabled: self.config.use_qjl_residual,
            compressed_bytes,
            fp32_baseline_bytes,
            compression_ratio,
            pending_delta_ops: self.pending_deltas.len(),
        }
    }

    /// Encodes and inserts or updates a vector in $O(d \log d)$ with zero codebook training.
    pub fn upsert(&mut self, node_id: NodeId, raw: &[f32]) {
        if raw.is_empty() {
            return;
        }
        if self.dim == 0 {
            self.dim = raw.len();
            self.padded_dim = self.dim.next_power_of_two().max(4);
            self.code_bytes_per_vec = self.config.bit_width.code_bytes(self.padded_dim);
            self.qjl_words_per_vec = if self.config.use_qjl_residual {
                self.padded_dim.div_ceil(64)
            } else {
                0
            };
        }
        if raw.len() != self.dim {
            return;
        }

        let (codes, residual_norm, qjl_bits) = encode_turboquant(
            raw,
            self.padded_dim,
            self.config.bit_width,
            self.config.use_qjl_residual,
        );

        let slot = if let Some(&existing_slot) = self.id_to_slot.get(&node_id) {
            if !self.slot_active[existing_slot] {
                self.slot_active[existing_slot] = true;
                self.active_count += 1;
            }
            let c_start = existing_slot * self.code_bytes_per_vec;
            self.codes_slab[c_start..c_start + self.code_bytes_per_vec].copy_from_slice(&codes);
            self.residual_norms[existing_slot] = residual_norm;
            if self.qjl_words_per_vec > 0 {
                let q_start = existing_slot * self.qjl_words_per_vec;
                self.qjl_bits_slab[q_start..q_start + self.qjl_words_per_vec]
                    .copy_from_slice(&qjl_bits);
            }
            existing_slot
        } else {
            let new_slot = self.slot_node_ids.len();
            self.slot_node_ids.push(node_id);
            self.slot_active.push(true);
            self.codes_slab.extend_from_slice(&codes);
            self.residual_norms.push(residual_norm);
            if self.qjl_words_per_vec > 0 {
                self.qjl_bits_slab.extend_from_slice(&qjl_bits);
            }
            self.id_to_slot.insert(node_id, new_slot);
            self.active_count += 1;
            new_slot
        };

        self.pending_deltas.push(PendingDelta::Upsert { slot });
    }

    /// Removes `node_id` in $O(\log N)$ microseconds without rebuilding any index structure.
    pub fn remove(&mut self, node_id: NodeId) -> bool {
        let Some(&slot) = self.id_to_slot.get(&node_id) else {
            return false;
        };
        if !self.slot_active[slot] {
            return false;
        }
        self.slot_active[slot] = false;
        self.active_count = self.active_count.saturating_sub(1);
        self.pending_deltas.push(PendingDelta::Delete { node_id });
        true
    }

    /// Builds a [`TurboQuantIndex`] over all active nodes in `store` using `embedder`
    /// (falling back to `node.embedding` or pure-`std` `local_dense_embed`).
    #[must_use]
    pub fn build_from_store(
        store: &HypergraphStore,
        embedder: Option<&dyn Embedder>,
        dim: usize,
        config: TurboQuantConfig,
    ) -> Self {
        let target_dim = embedder
            .and_then(|e| e.embed("dimension probe"))
            .map(|v| v.len())
            .filter(|&d| d > 0)
            .unwrap_or(dim.max(16));
        let mut idx = Self::new(target_dim, config);
        for node in store.nodes() {
            if node.status == NodeStatus::Archived {
                continue;
            }
            let text = format!("{}\n{}", node.title, node.content.digest);
            let vec = embedder
                .and_then(|e| e.embed(&text))
                .filter(|v| v.len() == target_dim)
                .or_else(|| {
                    node.embedding
                        .as_ref()
                        .filter(|v| v.len() == target_dim)
                        .cloned()
                })
                .unwrap_or_else(|| local_dense_embed(&text, target_dim));
            idx.upsert(node.id, &vec);
        }
        idx
    }

    /// Unfiltered two-stage `TurboQuant` search (Stage 1: Byte-LUT flat scan; Stage 2: 1-bit QJL
    /// unbiased residual rescoring).
    #[must_use]
    pub fn search(&self, raw_query: &[f32], top_k: usize) -> Vec<(NodeId, f32)> {
        self.search_filtered(raw_query, top_k, |_| true)
    }

    /// Pre-filtered `TurboQuant` search: skips excluded nodes directly inside the contiguous
    /// Byte-LUT scan loop, preserving **100% quantization-bound recall** even at extreme filter
    /// selectivity (`99%` excluded).
    #[must_use]
    pub fn search_filtered<F>(
        &self,
        raw_query: &[f32],
        top_k: usize,
        mut allowed: F,
    ) -> Vec<(NodeId, f32)>
    where
        F: FnMut(NodeId) -> bool,
    {
        if self.active_count == 0 || top_k == 0 || raw_query.len() != self.dim {
            return Vec::new();
        }
        let unit_q = l2_normalize(raw_query);
        let q1 = wht_orthogonal_rotate_seeded(&unit_q, self.padded_dim, WHT_SEED_PRIMARY);
        let lut = build_query_byte_lut(&q1, self.config.bit_width);
        let cbytes = self.code_bytes_per_vec;

        // Stage 1: Contiguous cache-friendly Byte-LUT flat scan with inline filter skip.
        let shortlist_cap = if self.config.use_qjl_residual {
            (top_k.saturating_mul(self.config.rescore_multiplier.max(2)))
                .max(32)
                .min(self.active_count)
        } else {
            top_k
        };

        let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(self.active_count.min(256));
        for slot in 0..self.slot_node_ids.len() {
            if !self.slot_active[slot] {
                continue;
            }
            let nid = self.slot_node_ids[slot];
            if !allowed(nid) {
                continue;
            }
            let row = &self.codes_slab[slot * cbytes..(slot + 1) * cbytes];
            let score = lut_dot(row, &lut);
            candidates.push((slot, score));
        }

        if candidates.is_empty() {
            return Vec::new();
        }

        // Select top shortlist deterministically.
        if candidates.len() > shortlist_cap {
            candidates.select_nth_unstable_by(shortlist_cap, |a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| self.slot_node_ids[a.0].cmp(&self.slot_node_ids[b.0]))
            });
            candidates.truncate(shortlist_cap);
        }

        // Stage 2: Unbiased 1-bit QJL residual inner-product correction on shortlist.
        let mut results: Vec<(NodeId, f32)> =
            if self.config.use_qjl_residual && self.qjl_words_per_vec > 0 {
                let q2 = wht_orthogonal_rotate_seeded(&q1, self.padded_dim, WHT_SEED_QJL);
                // Exact Stein's-Lemma unbiased scaling factor: sqrt(pi / (2 * p)).
                let qjl_scale = (std::f32::consts::FRAC_PI_2 / (self.padded_dim as f32)).sqrt();
                let qwords = self.qjl_words_per_vec;

                candidates
                    .into_iter()
                    .map(|(slot, base_score)| {
                        let rnorm = self.residual_norms[slot];
                        let corr = if rnorm > 1e-7 {
                            let bits = &self.qjl_bits_slab[slot * qwords..(slot + 1) * qwords];
                            let signed_dot = qjl_signed_dot(&q2, bits);
                            rnorm * qjl_scale * signed_dot
                        } else {
                            0.0
                        };
                        (
                            self.slot_node_ids[slot],
                            (base_score + corr).clamp(-1.0, 1.0),
                        )
                    })
                    .collect()
            } else {
                candidates
                    .into_iter()
                    .map(|(slot, score)| (self.slot_node_ids[slot], score.clamp(-1.0, 1.0)))
                    .collect()
            };

        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(top_k);
        results
    }

    /// High-level text search helper combining `embedder` (or `local_dense_embed`) + optional filter.
    #[must_use]
    pub fn search_text_filtered<F>(
        &self,
        query: &str,
        embedder: Option<&dyn Embedder>,
        top_k: usize,
        allowed: F,
    ) -> Vec<(NodeId, f32)>
    where
        F: FnMut(NodeId) -> bool,
    {
        if self.dim == 0 || self.active_count == 0 {
            return Vec::new();
        }
        let qvec = embedder
            .and_then(|e| e.embed(query))
            .filter(|v| v.len() == self.dim)
            .unwrap_or_else(|| local_dense_embed(query, self.dim));
        self.search_filtered(&qvec, top_k, allowed)
    }

    /// Reconstructs an approximate rotated vector (for distortion/MSE diagnostics).
    #[must_use]
    pub fn estimate_cosine_to_raw(&self, node_id: NodeId, raw_query: &[f32]) -> Option<f32> {
        let &slot = self.id_to_slot.get(&node_id)?;
        if !self.slot_active[slot] || raw_query.len() != self.dim {
            return None;
        }
        let unit_q = l2_normalize(raw_query);
        let q1 = wht_orthogonal_rotate_seeded(&unit_q, self.padded_dim, WHT_SEED_PRIMARY);
        let lut = build_query_byte_lut(&q1, self.config.bit_width);
        let row =
            &self.codes_slab[slot * self.code_bytes_per_vec..(slot + 1) * self.code_bytes_per_vec];
        let mut score = lut_dot(row, &lut);
        if self.config.use_qjl_residual && self.qjl_words_per_vec > 0 {
            let rnorm = self.residual_norms[slot];
            if rnorm > 1e-7 {
                let q2 = wht_orthogonal_rotate_seeded(&q1, self.padded_dim, WHT_SEED_QJL);
                let qjl_scale = (std::f32::consts::FRAC_PI_2 / (self.padded_dim as f32)).sqrt();
                let bits = &self.qjl_bits_slab
                    [slot * self.qjl_words_per_vec..(slot + 1) * self.qjl_words_per_vec];
                score += rnorm * qjl_scale * qjl_signed_dot(&q2, bits);
            }
        }
        Some(score.clamp(-1.0, 1.0))
    }

    /// Crash-safe incremental `sync(path)`:
    /// - If `path` already matches this index's synced file, **appends only pending dirty deltas**
    ///   and issues a single `sync_data()` (`fsync`), avoiding full-index rewrites!
    /// - Otherwise writes a clean atomic full snapshot and marks `path` synced.
    pub fn sync_file(&mut self, path: impl AsRef<Path>) -> Result<TurboSyncReport> {
        let path_ref = path.as_ref();
        let path_key = path_ref.to_string_lossy().into_owned();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let can_append = self.synced_path.as_deref() == Some(path_key.as_str())
            && path_ref.exists()
            && self.dim > 0;

        if can_append {
            let ops_count = self.pending_deltas.len();
            if ops_count > 0 {
                let file = OpenOptions::new().append(true).open(path_ref)?;
                let mut writer = BufWriter::new(file);
                for delta in &self.pending_deltas {
                    match *delta {
                        PendingDelta::Upsert { slot } => {
                            write_upsert_record(
                                &mut writer,
                                self.slot_node_ids[slot],
                                &self.codes_slab[slot * self.code_bytes_per_vec
                                    ..(slot + 1) * self.code_bytes_per_vec],
                                self.residual_norms[slot],
                                if self.qjl_words_per_vec > 0 {
                                    &self.qjl_bits_slab[slot * self.qjl_words_per_vec
                                        ..(slot + 1) * self.qjl_words_per_vec]
                                } else {
                                    &[]
                                },
                            )?;
                        }
                        PendingDelta::Delete { node_id } => {
                            write_delete_record(&mut writer, node_id)?;
                        }
                    }
                }
                writer.flush()?;
                writer.get_ref().sync_data()?;
                self.pending_deltas.clear();
            }
            let total_file_bytes = fs::metadata(path_ref)?.len() as usize;
            return Ok(TurboSyncReport {
                incremental_append: true,
                ops_written: ops_count,
                total_file_bytes,
            });
        }

        // Full atomic write.
        let tmp_path = path_ref.with_extension("tq.tmp");
        let mut ops_written = 0_usize;
        {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            write_header(
                &mut writer,
                self.dim,
                self.padded_dim,
                self.config.bit_width,
                self.config.use_qjl_residual,
            )?;
            for slot in 0..self.slot_node_ids.len() {
                if !self.slot_active[slot] {
                    continue;
                }
                write_upsert_record(
                    &mut writer,
                    self.slot_node_ids[slot],
                    &self.codes_slab
                        [slot * self.code_bytes_per_vec..(slot + 1) * self.code_bytes_per_vec],
                    self.residual_norms[slot],
                    if self.qjl_words_per_vec > 0 {
                        &self.qjl_bits_slab
                            [slot * self.qjl_words_per_vec..(slot + 1) * self.qjl_words_per_vec]
                    } else {
                        &[]
                    },
                )?;
                ops_written += 1;
            }
            writer.flush()?;
            writer.get_ref().sync_data()?;
        }
        fs::rename(&tmp_path, path_ref)?;
        self.pending_deltas.clear();
        self.synced_path = Some(path_key);
        let total_file_bytes = fs::metadata(path_ref)?.len() as usize;

        Ok(TurboSyncReport {
            incremental_append: false,
            ops_written,
            total_file_bytes,
        })
    }

    /// Loads a `.tq` binary file (header + incremental delta stream), tolerating a truncated
    /// crash-tail record cleanly.
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)?;
        let mut reader = BufReader::new(file);

        let mut magic = [0_u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != TQ_MAGIC {
            return Err(WikiError::Parse(
                "invalid TurboQuant .tq file magic".to_string(),
            ));
        }

        let dim = read_u32(&mut reader)? as usize;
        let padded_dim = read_u32(&mut reader)? as usize;
        let mut flags = [0_u8; 4];
        reader.read_exact(&mut flags)?;
        let bit_width = TurboBitWidth::from_u8(flags[0]).ok_or_else(|| {
            WikiError::Parse(format!("unsupported TurboQuant bit width {}", flags[0]))
        })?;
        let use_qjl_residual = flags[1] != 0;

        let mut idx = Self::new(
            dim,
            TurboQuantConfig {
                bit_width,
                use_qjl_residual,
                ..TurboQuantConfig::default()
            },
        );
        if padded_dim > 0 {
            idx.padded_dim = padded_dim;
            idx.code_bytes_per_vec = bit_width.code_bytes(padded_dim);
            idx.qjl_words_per_vec = if use_qjl_residual {
                padded_dim.div_ceil(64)
            } else {
                0
            };
        }

        // Stream records until EOF or partial crash-tail.
        let mut op_buf = [0_u8; 1];
        let mut codes_buf = vec![0_u8; idx.code_bytes_per_vec];
        let mut qjl_buf = vec![0_u64; idx.qjl_words_per_vec];
        let mut deleted_ids: BTreeSet<NodeId> = BTreeSet::new();

        loop {
            match reader.read_exact(&mut op_buf) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(WikiError::Io(e)),
            }
            match op_buf[0] {
                TQ_OP_UPSERT => {
                    let Ok(raw_id) = read_u64(&mut reader) else {
                        break;
                    };
                    if reader.read_exact(&mut codes_buf).is_err() {
                        break;
                    }
                    let Ok(rnorm_bits) = read_u32(&mut reader) else {
                        break;
                    };
                    let residual_norm = f32::from_bits(rnorm_bits);
                    let mut qjl_ok = true;
                    for w in &mut qjl_buf {
                        if let Ok(val) = read_u64(&mut reader) {
                            *w = val;
                        } else {
                            qjl_ok = false;
                            break;
                        }
                    }
                    if !qjl_ok {
                        break;
                    }
                    let nid = NodeId(raw_id);
                    deleted_ids.remove(&nid);
                    idx.insert_preencoded(nid, &codes_buf, residual_norm, &qjl_buf);
                }
                TQ_OP_DELETE => {
                    let Ok(raw_id) = read_u64(&mut reader) else {
                        break;
                    };
                    let nid = NodeId(raw_id);
                    deleted_ids.insert(nid);
                    idx.remove(nid);
                }
                _ => break,
            }
        }
        idx.pending_deltas.clear();
        idx.synced_path = Some(path_ref.to_string_lossy().into_owned());
        Ok(idx)
    }

    fn insert_preencoded(
        &mut self,
        node_id: NodeId,
        codes: &[u8],
        residual_norm: f32,
        qjl_bits: &[u64],
    ) {
        if let Some(&slot) = self.id_to_slot.get(&node_id) {
            if !self.slot_active[slot] {
                self.slot_active[slot] = true;
                self.active_count += 1;
            }
            let c_start = slot * self.code_bytes_per_vec;
            self.codes_slab[c_start..c_start + self.code_bytes_per_vec].copy_from_slice(codes);
            self.residual_norms[slot] = residual_norm;
            if self.qjl_words_per_vec > 0 {
                let q_start = slot * self.qjl_words_per_vec;
                self.qjl_bits_slab[q_start..q_start + self.qjl_words_per_vec]
                    .copy_from_slice(qjl_bits);
            }
        } else {
            let slot = self.slot_node_ids.len();
            self.slot_node_ids.push(node_id);
            self.slot_active.push(true);
            self.codes_slab.extend_from_slice(codes);
            self.residual_norms.push(residual_norm);
            if self.qjl_words_per_vec > 0 {
                self.qjl_bits_slab.extend_from_slice(qjl_bits);
            }
            self.id_to_slot.insert(node_id, slot);
            self.active_count += 1;
        }
    }
}

// =============================================================================
// Core Mathematical Kernels: Seeded FWHT, Lloyd-Max Quantization, 1-Bit QJL, Byte-LUT
// =============================================================================

const WHT_SEED_PRIMARY: u64 = 0x9e37_79b9_7f4a_7c15;
const WHT_SEED_QJL: u64 = 0xd1b5_4a32_d192_ed03;

fn l2_normalize(raw: &[f32]) -> Vec<f32> {
    let norm_sq: f32 = raw.iter().map(|&v| v * v).sum();
    if norm_sq <= 1e-12 {
        return vec![0.0_f32; raw.len()];
    }
    let inv = 1.0 / norm_sq.sqrt();
    raw.iter().map(|&v| v * inv).collect()
}

/// Deterministic orthonormal signed Fast Walsh-Hadamard Transform (`O(p log p)`).
/// When `seed == WHT_SEED_PRIMARY` and `padded_dim == v.len().next_power_of_two()`,
/// matches a deterministic orthogonal rotation preserving exact inner products.
fn wht_orthogonal_rotate_seeded(input: &[f32], padded_dim: usize, seed: u64) -> Vec<f32> {
    if seed == WHT_SEED_PRIMARY && input.len().next_power_of_two() == padded_dim {
        return wht_orthogonal_rotate(input);
    }
    let width = padded_dim.max(1).next_power_of_two();
    let mut out = vec![0.0_f32; width];
    let mut state = seed ^ (width as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    for (idx, slot) in out.iter_mut().enumerate() {
        state = splitmix64(state);
        let sign = if (state & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        let val = input.get(idx).copied().unwrap_or(0.0);
        *slot = val * sign;
    }
    // Standard in-place FWHT butterflies.
    let mut half = 1_usize;
    while half < width {
        let step = half * 2;
        let mut base = 0_usize;
        while base < width {
            for pos in base..base + half {
                let left = out[pos];
                let right = out[pos + half];
                out[pos] = left + right;
                out[pos + half] = left - right;
            }
            base += step;
        }
        half = step;
    }
    let inv_sqrt_p = 1.0 / (width as f32).sqrt();
    for val in &mut out {
        *val *= inv_sqrt_p;
    }
    out
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn quantize_2bit(z: f32) -> u8 {
    if z < LLOYD_MAX_2BIT_THRESHOLDS[1] {
        u8::from(z >= LLOYD_MAX_2BIT_THRESHOLDS[0])
    } else if z < LLOYD_MAX_2BIT_THRESHOLDS[2] {
        2
    } else {
        3
    }
}

#[inline]
fn quantize_4bit(z: f32) -> u8 {
    // Unrolled binary search over 15 sorted thresholds (4 comparisons, branch-predictable).
    let mut lo = 0_usize;
    let mut hi = 15_usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if z >= LLOYD_MAX_4BIT_THRESHOLDS[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u8
}

fn encode_turboquant(
    raw: &[f32],
    padded_dim: usize,
    bit_width: TurboBitWidth,
    use_qjl: bool,
) -> (Vec<u8>, f32, Vec<u64>) {
    let unit = l2_normalize(raw);
    let y = wht_orthogonal_rotate_seeded(&unit, padded_dim, WHT_SEED_PRIMARY);
    let sqrt_p = (padded_dim as f32).sqrt();
    let inv_sqrt_p = 1.0 / sqrt_p;

    let mut codes = vec![0_u8; bit_width.code_bytes(padded_dim)];
    let mut residual = if use_qjl {
        vec![0.0_f32; padded_dim]
    } else {
        Vec::new()
    };
    let mut res_norm_sq = 0.0_f32;

    match bit_width {
        TurboBitWidth::Bits2 => {
            for (byte_idx, chunk) in y.chunks(4).enumerate() {
                let mut packed = 0_u8;
                for (lane, &val) in chunk.iter().enumerate() {
                    let c = quantize_2bit(val * sqrt_p);
                    packed |= (c & 0x03) << (lane * 2);
                    if use_qjl {
                        let recon = LLOYD_MAX_2BIT_CENTROIDS[c as usize] * inv_sqrt_p;
                        let r = val - recon;
                        residual[byte_idx * 4 + lane] = r;
                        res_norm_sq += r * r;
                    }
                }
                codes[byte_idx] = packed;
            }
        }
        TurboBitWidth::Bits4 => {
            for (byte_idx, chunk) in y.chunks(2).enumerate() {
                let c0 = quantize_4bit(chunk[0] * sqrt_p);
                let mut packed = c0 & 0x0f;
                if use_qjl {
                    let r0 = chunk[0] - LLOYD_MAX_4BIT_CENTROIDS[c0 as usize] * inv_sqrt_p;
                    residual[byte_idx * 2] = r0;
                    res_norm_sq += r0 * r0;
                }
                if chunk.len() > 1 {
                    let c1 = quantize_4bit(chunk[1] * sqrt_p);
                    packed |= (c1 & 0x0f) << 4;
                    if use_qjl {
                        let r1 = chunk[1] - LLOYD_MAX_4BIT_CENTROIDS[c1 as usize] * inv_sqrt_p;
                        residual[byte_idx * 2 + 1] = r1;
                        res_norm_sq += r1 * r1;
                    }
                }
                codes[byte_idx] = packed;
            }
        }
    }

    if !use_qjl {
        return (codes, 0.0, Vec::new());
    }

    let residual_norm = res_norm_sq.sqrt();
    let words = padded_dim.div_ceil(64);
    let mut qjl_bits = vec![0_u64; words];
    if residual_norm > 1e-8 {
        let proj = wht_orthogonal_rotate_seeded(&residual, padded_dim, WHT_SEED_QJL);
        for (i, &val) in proj.iter().enumerate() {
            if val >= 0.0 {
                qjl_bits[i / 64] |= 1_u64 << (i % 64);
            }
        }
    }
    (codes, residual_norm, qjl_bits)
}

/// Precomputes a cache-resident query-side 256-entry lookup table per packed code byte.
fn build_query_byte_lut(q1: &[f32], bit_width: TurboBitWidth) -> Vec<f32> {
    let p = q1.len();
    let inv_sqrt_p = 1.0 / (p as f32).sqrt();
    let n_bytes = bit_width.code_bytes(p);
    let mut lut = vec![0.0_f32; n_bytes * 256];

    match bit_width {
        TurboBitWidth::Bits2 => {
            for b in 0..n_bytes {
                let base = b * 4;
                let q0 = q1.get(base).copied().unwrap_or(0.0) * inv_sqrt_p;
                let q1v = q1.get(base + 1).copied().unwrap_or(0.0) * inv_sqrt_p;
                let q2v = q1.get(base + 2).copied().unwrap_or(0.0) * inv_sqrt_p;
                let q3v = q1.get(base + 3).copied().unwrap_or(0.0) * inv_sqrt_p;
                let tbl = &mut lut[b * 256..(b + 1) * 256];
                for (byte_val, entry) in tbl.iter_mut().enumerate() {
                    let c0 = LLOYD_MAX_2BIT_CENTROIDS[byte_val & 0x03];
                    let c1 = LLOYD_MAX_2BIT_CENTROIDS[(byte_val >> 2) & 0x03];
                    let c2 = LLOYD_MAX_2BIT_CENTROIDS[(byte_val >> 4) & 0x03];
                    let c3 = LLOYD_MAX_2BIT_CENTROIDS[(byte_val >> 6) & 0x03];
                    *entry = q0 * c0 + q1v * c1 + q2v * c2 + q3v * c3;
                }
            }
        }
        TurboBitWidth::Bits4 => {
            for b in 0..n_bytes {
                let base = b * 2;
                let q0 = q1.get(base).copied().unwrap_or(0.0) * inv_sqrt_p;
                let q1v = q1.get(base + 1).copied().unwrap_or(0.0) * inv_sqrt_p;
                let tbl = &mut lut[b * 256..(b + 1) * 256];
                for (byte_val, entry) in tbl.iter_mut().enumerate() {
                    let c0 = LLOYD_MAX_4BIT_CENTROIDS[byte_val & 0x0f];
                    let c1 = LLOYD_MAX_4BIT_CENTROIDS[(byte_val >> 4) & 0x0f];
                    *entry = q0 * c0 + q1v * c1;
                }
            }
        }
    }
    lut
}

#[inline]
fn lut_dot(codes: &[u8], lut: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (b, &byte) in codes.iter().enumerate() {
        sum += lut[b * 256 + usize::from(byte)];
    }
    sum
}

#[inline]
fn qjl_signed_dot(q2: &[f32], sign_bits: &[u64]) -> f32 {
    let mut sum = 0.0_f32;
    for (w_idx, &word) in sign_bits.iter().enumerate() {
        let base = w_idx * 64;
        let end = (base + 64).min(q2.len());
        let mut bits = word;
        for &qv in &q2[base..end] {
            if (bits & 1) != 0 {
                sum += qv;
            } else {
                sum -= qv;
            }
            bits >>= 1;
        }
    }
    sum
}

fn write_header<W: Write>(
    w: &mut W,
    dim: usize,
    padded_dim: usize,
    bit_width: TurboBitWidth,
    use_qjl: bool,
) -> Result<()> {
    w.write_all(TQ_MAGIC)?;
    w.write_all(&(dim as u32).to_le_bytes())?;
    w.write_all(&(padded_dim as u32).to_le_bytes())?;
    w.write_all(&[bit_width.bits(), u8::from(use_qjl), 0, 0])?;
    Ok(())
}

fn write_upsert_record<W: Write>(
    w: &mut W,
    node_id: NodeId,
    codes: &[u8],
    residual_norm: f32,
    qjl_bits: &[u64],
) -> Result<()> {
    w.write_all(&[TQ_OP_UPSERT])?;
    w.write_all(&node_id.0.to_le_bytes())?;
    w.write_all(codes)?;
    w.write_all(&residual_norm.to_bits().to_le_bytes())?;
    for &word in qjl_bits {
        w.write_all(&word.to_le_bytes())?;
    }
    Ok(())
}

fn write_delete_record<W: Write>(w: &mut W, node_id: NodeId) -> Result<()> {
    w.write_all(&[TQ_OP_DELETE])?;
    w.write_all(&node_id.0.to_le_bytes())?;
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut buf = [0_u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut buf = [0_u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_vec(seed: u64, dim: usize) -> Vec<f32> {
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            s = splitmix64(s);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            v.push(u * 2.0 - 1.0);
        }
        // Inject a realistic coordinate outlier to verify WHT spreads outliers cleanly.
        v[(seed as usize) % dim] += 3.5;
        l2_normalize(&v)
    }

    fn exact_dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn turboquant_4bit_and_2bit_with_qjl_achieve_high_recall_compression_and_incremental_sync() {
        let dim = 128;
        let n = 600;
        let mut vecs: Vec<(NodeId, Vec<f32>)> = Vec::with_capacity(n);
        let mut idx4 = TurboQuantIndex::new(
            dim,
            TurboQuantConfig {
                bit_width: TurboBitWidth::Bits4,
                use_qjl_residual: true,
                rescore_multiplier: 8,
            },
        );
        let mut idx2 = TurboQuantIndex::new(
            dim,
            TurboQuantConfig {
                bit_width: TurboBitWidth::Bits2,
                use_qjl_residual: true,
                rescore_multiplier: 12,
            },
        );
        let mut idx2_no_qjl = TurboQuantIndex::new(
            dim,
            TurboQuantConfig {
                bit_width: TurboBitWidth::Bits2,
                use_qjl_residual: false,
                rescore_multiplier: 12,
            },
        );

        // Realistic multi-topic corpus: 20 latent clusters with smoothly varying intra-cluster
        // alignment (alpha from 0.96 down to 0.35) so true top-10 rankings span a real semantic
        // gradient rather than indistinguishable ±0.002 clones.
        for i in 0..n {
            let cluster = i % 20;
            let rank_in_cluster = i / 20; // 0..30
            let alpha = (0.96 - (rank_in_cluster as f32) * 0.022).clamp(0.30, 0.96);
            let beta = (1.0 - alpha * alpha).max(0.01).sqrt();
            let center = synth_vec(cluster as u64 + 1, dim);
            let noise = synth_vec(i as u64 + 10_000, dim);
            let mut v: Vec<f32> = center
                .iter()
                .zip(noise.iter())
                .map(|(&c, &e)| c * alpha + e * beta)
                .collect();
            v = l2_normalize(&v);
            let nid = NodeId((i + 1) as u64);
            idx4.upsert(nid, &v);
            idx2.upsert(nid, &v);
            idx2_no_qjl.upsert(nid, &v);
            vecs.push((nid, v));
        }

        // Verify compression ratios: 4-bit (~6x with QJL), 2-bit (~10x with QJL, 16x pure 2-bit).
        let st4 = idx4.stats();
        let st2 = idx2.stats();
        let st2_raw = idx2_no_qjl.stats();
        assert!(
            st4.compression_ratio >= 5.8,
            "4-bit+QJL compression={}",
            st4.compression_ratio
        );
        assert!(
            st2.compression_ratio >= 9.5,
            "2-bit+QJL compression={}",
            st2.compression_ratio
        );
        assert!(
            st2_raw.compression_ratio >= 15.5,
            "pure 2-bit compression={}",
            st2_raw.compression_ratio
        );

        // Verify QJL mathematical unbiasedness on high-similarity pairs:
        // Pure 2-bit Lloyd-Max shrinks inner products (~12% negative bias); 1-bit QJL cancels it!
        let mut bias_2_no_qjl = 0.0_f64;
        let mut bias_2_qjl = 0.0_f64;
        let mut mae_4_qjl = 0.0_f64;
        let mut pair_count = 0_usize;
        for c in 0..20_usize {
            let q = synth_vec(c as u64 + 1, dim);
            for slot_idx in 0..6_usize {
                let idx_v = slot_idx * 20 + c;
                let (nid, ref v) = vecs[idx_v];
                let exact = f64::from(exact_dot(&q, v));
                let est_no = f64::from(idx2_no_qjl.estimate_cosine_to_raw(nid, &q).unwrap());
                let est_q2 = f64::from(idx2.estimate_cosine_to_raw(nid, &q).unwrap());
                let est_q4 = f64::from(idx4.estimate_cosine_to_raw(nid, &q).unwrap());
                bias_2_no_qjl += est_no - exact;
                bias_2_qjl += est_q2 - exact;
                mae_4_qjl += (est_q4 - exact).abs();
                pair_count += 1;
            }
        }
        let mean_bias_no = (bias_2_no_qjl / pair_count as f64).abs();
        let mean_bias_q2 = (bias_2_qjl / pair_count as f64).abs();
        let mean_mae_4 = mae_4_qjl / pair_count as f64;
        assert!(
            mean_bias_q2 < mean_bias_no * 0.5,
            "expected QJL to cut 2-bit shrinkage bias in half: no_qjl={mean_bias_no:.4}, qjl={mean_bias_q2:.4}"
        );
        assert!(
            mean_mae_4 < 0.015,
            "expected 4-bit+QJL MAE < 0.015, got {mean_mae_4:.4}"
        );

        // Verify Recall@10 across 12 cluster queries AND extreme 95%-selective bitmask filtering!
        let mut recall4_sum = 0.0_f64;
        let mut recall2_sum = 0.0_f64;
        let mut filt_recall_sum = 0.0_f64;
        for q_idx in 0..12_usize {
            let q = synth_vec(q_idx as u64 + 1, dim);
            let mut exact: Vec<(NodeId, f32)> = vecs
                .iter()
                .map(|(nid, v)| (*nid, exact_dot(&q, v)))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let truth10: BTreeSet<NodeId> = exact.iter().take(10).map(|x| x.0).collect();

            let h4: BTreeSet<NodeId> = idx4.search(&q, 10).into_iter().map(|x| x.0).collect();
            let h2: BTreeSet<NodeId> = idx2.search(&q, 10).into_iter().map(|x| x.0).collect();
            recall4_sum += (truth10.intersection(&h4).count() as f64) / 10.0;
            recall2_sum += (truth10.intersection(&h2).count() as f64) / 10.0;

            // 95%-selective filter: only allow NodeId % 20 == (q_idx + 1) % 20 (30 items out of 600!).
            let target_rem = ((q_idx + 1) % 20) as u64;
            let exact_filt: BTreeSet<NodeId> = exact
                .iter()
                .filter(|(nid, _)| nid.0 % 20 == target_rem)
                .take(5)
                .map(|x| x.0)
                .collect();
            let h4_filt: BTreeSet<NodeId> = idx4
                .search_filtered(&q, 5, |nid| nid.0 % 20 == target_rem)
                .into_iter()
                .map(|x| x.0)
                .collect();
            filt_recall_sum += (exact_filt.intersection(&h4_filt).count() as f64) / 5.0;
        }
        let r4 = recall4_sum / 12.0;
        let r2 = recall2_sum / 12.0;
        let rf = filt_recall_sum / 12.0;
        assert!(
            r4 >= 0.90,
            "expected TurboQuant 4-bit+QJL R@10 >= 0.90, got {r4:.3}"
        );
        assert!(
            r2 >= 0.80,
            "expected TurboQuant 2-bit+QJL R@10 >= 0.80, got {r2:.3}"
        );
        assert!(rf >= 0.92, "expected 95%-filtered R@5 >= 0.92, got {rf:.3}");

        // Verify incremental append-only sync_file + delete + crash-tail reload!
        let path = std::env::temp_dir().join("agent_wiki_turboquant_unit_test.tq");
        let _ = fs::remove_file(&path);
        let rep1 = idx4.sync_file(&path).expect("initial sync");
        assert!(!rep1.incremental_append);
        assert_eq!(rep1.ops_written, n);

        // Apply 1 upsert + 1 delete -> incremental append must write ONLY 2 ops!
        let extra_id = NodeId(9999);
        let extra_vec = synth_vec(777_777, dim);
        idx4.upsert(extra_id, &extra_vec);
        assert!(idx4.remove(NodeId(1)));
        let rep2 = idx4.sync_file(&path).expect("incremental delta sync");
        assert!(rep2.incremental_append);
        assert_eq!(rep2.ops_written, 2);

        // Append truncated garbage crash tail (3 bytes) and confirm clean crash recovery!
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[TQ_OP_UPSERT, 0xaa, 0xbb]).unwrap();
        }
        let reloaded = TurboQuantIndex::load_file(&path).expect("reload after crash tail");
        assert_eq!(reloaded.len(), n);
        let top = reloaded.search(&extra_vec, 1);
        assert_eq!(top[0].0, extra_id);
        assert!(
            reloaded
                .search(&vecs[0].1, 50)
                .iter()
                .all(|(id, _)| *id != NodeId(1))
        );
        let _ = fs::remove_file(&path);
    }
}
