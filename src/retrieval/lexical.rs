//! Flat-array interned BM25+, df-pruned inverted subword character-trigram cosine over a
//! contiguous flat trigram arena, `O(delta)` incremental delta sync, optional dense embeddings,
//! and Reciprocal Rank Fusion (RRF) seed generation.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use crate::graph::HypergraphStore;
use crate::model::{Node, NodeId};
use crate::retrieval::tokenizer::{
    char_trigram_weights, char_trigram_weights_vec, for_each_token, tokenize,
};

/// Fast pure-`std` non-cryptographic integer hasher (`FxHash` 64-bit) for internal `u32`/`NodeId` maps.
#[derive(Default)]
struct FastIntHasher(u64);

impl Hasher for FastIntHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(5) ^ u64::from(b);
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastIntMap<K, V> = HashMap<K, V, BuildHasherDefault<FastIntHasher>>;

/// BM25+ saturation parameter `k1`.
const BM25_K1: f64 = 1.4;
/// BM25+ length normalization parameter `b`.
const BM25_B: f64 = 0.65;
/// BM25+ lower-bound shift `delta`.
const BM25_DELTA: f64 = 0.5;
/// RRF smoothing constant `k`.
const RRF_K: f64 = 35.0;

/// Optional external dense vector embedder trait (e.g., 4-bit `Model2Vec`, `jina-embeddings-v5-text-nano`,
/// `embeddinggemma-300m`, `Qwen3-Embedding-0.6B`, `mdbr-leaf-ir`, BGE, `OpenAI`).
pub trait Embedder: Send + Sync {
    /// Embeds raw `text` into a dense float vector, or `None` if unavailable.
    fn embed(&self, text: &str) -> Option<Vec<f32>>;

    /// Embeds a search query using any model-specific asymmetric query prefix
    /// (e.g. `EmbeddingGemma` `task: search result | query: ...`, `Qwen3` `Instruct: ...\nQuery: ...`).
    fn embed_query(&self, query: &str) -> Option<Vec<f32>> {
        self.embed(query)
    }

    /// Embeds an indexed document/passage using any model-specific asymmetric document prefix
    /// (e.g. `EmbeddingGemma` `title: <title> | text: <body...>`).
    fn embed_document(&self, title: Option<&str>, text: &str) -> Option<Vec<f32>> {
        match title {
            Some(t) if !t.trim().is_empty() => self.embed(&format!("{t}\n{text}")),
            _ => self.embed(text),
        }
    }

    /// Batch-embeds multiple `(optional_title, text)` documents in a single round-trip when
    /// supported by the backend (`llama-server` `/v1/embeddings`, Ollama `/api/embed`).
    fn embed_documents_batch(&self, docs: &[(Option<&str>, &str)]) -> Vec<Option<Vec<f32>>> {
        docs.iter()
            .map(|&(title, text)| self.embed_document(title, text))
            .collect()
    }

    /// Deterministic 64-bit fingerprint identifying model + preset + MRL dimension so persistent
    /// `.rq4` / `.tq` vector caches auto-invalidate when switching models.
    fn embedder_fingerprint(&self) -> u64 {
        0
    }

    /// Optional expected output vector dimension (after MRL truncation, if configured).
    fn embedder_dim_hint(&self) -> Option<usize> {
        None
    }

    /// Optional token-level late-interaction (`ColBERT MaxSim`) scoring over a top-K rerank pool.
    /// Returns `Some(scores)` in `[0, 1]` aligned 1:1 with `docs` when supported.
    fn maxsim_batch(&self, _query: &str, _docs: &[&str]) -> Option<Vec<f64>> {
        None
    }
}

/// Default zero-dependency embedder that defers to BM25+ and subword trigram vectors.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopEmbedder;

impl Embedder for NoopEmbedder {
    fn embed(&self, _text: &str) -> Option<Vec<f32>> {
        None
    }
}

/// Indexed document metadata stored in a contiguous flat `Vec` indexed by dense doc index.
/// Trigram weights live in one contiguous `trigram_arena` slice `(trigram_start, trigram_len)`
/// to eliminate per-document heap `BTreeMap` allocations.
#[derive(Debug, Clone, Copy)]
struct IndexedDoc {
    id: NodeId,
    weighted_len: f64,
    trigram_start: u32,
    trigram_len: u32,
    trigger_len: usize,
}

/// Fixed posting-block size for `Block-Max WAND` dynamic pruning.
const BMW_BLOCK_SIZE: usize = 64;

/// Metadata summary for one 64-document posting block in `Block-Max WAND`.
#[derive(Debug, Clone, Copy)]
struct PostingBlock {
    /// Highest dense `doc_idx` inside this block.
    max_doc_idx: usize,
    /// Exact upper bound on `idf * tf_sat` achievable by any document in this block.
    max_score: f64,
    /// Inclusive start offset into `postings[term_id]`.
    start: usize,
    /// Exclusive end offset into `postings[term_id]`.
    end: usize,
}

/// Cursor state over a single term's posting list during `Block-Max WAND` evaluation.
struct BmwTermCursor<'a> {
    postings: &'a [(u32, f32)],
    blocks: &'a [PostingBlock],
    idf: f64,
    q_boost: f64,
    max_upper: f64,
    pos: usize,
    blk_idx: usize,
}

impl BmwTermCursor<'_> {
    fn cur_doc(&self) -> usize {
        self.postings
            .get(self.pos)
            .map_or(usize::MAX, |p| p.0 as usize)
    }

    fn advance_to(&mut self, target_doc: usize, blocks_skipped: &mut usize) {
        while self.blk_idx < self.blocks.len() && self.blocks[self.blk_idx].max_doc_idx < target_doc
        {
            self.blk_idx += 1;
            *blocks_skipped += 1;
        }
        if self.blk_idx >= self.blocks.len() {
            self.pos = self.postings.len();
            return;
        }
        let blk = self.blocks[self.blk_idx];
        let lo = self.pos.max(blk.start);
        let slice = &self.postings[lo..blk.end];
        let rel = slice.partition_point(|&(d, _)| (d as usize) < target_doc);
        self.pos = lo + rel;
        if self.pos >= blk.end {
            self.blk_idx += 1;
        }
    }
}

/// Zero-hash hot-path lexical & subword inverted index with `TermId(u32)` string interning,
/// contiguous flat trigram arena, and `O(delta)` incremental sync against [`HypergraphStore`].
#[derive(Debug, Clone, Default)]
pub struct LexicalIndex {
    built_revision: u64,
    doc_count: usize,
    total_weighted_len: f64,
    avg_doc_len: f64,
    /// Average document length at the last full `Block-Max WAND` build (guards drift < 2%).
    bmw_ref_avg_len: f64,
    /// Telemetry counters for incremental delta sync vs full rebuilds.
    incremental_syncs: usize,
    full_rebuilds: usize,
    /// Dense doc index lookup (`NodeId -> doc_idx`).
    id_to_idx: FastIntMap<NodeId, usize>,
    /// Contiguous per-document metadata.
    docs: Vec<IndexedDoc>,
    /// Single flat contiguous sorted `(trigram_id, weight)` arena shared by all documents.
    trigram_arena: Vec<(u32, f32)>,
    /// String interning table mapping every unique normalized token once to compact `TermId(u32)`.
    term_to_id: HashMap<String, u32>,
    /// Interned term postings indexed by `TermId`: `term_id -> Vec<(doc_idx, weighted_tf)>` (`8 B/entry`).
    postings: Vec<Vec<(u32, f32)>>,
    /// `Block-Max WAND` 64-doc block upper-bound summaries indexed by `TermId`.
    block_max: Vec<Vec<PostingBlock>>,
    /// Global per-term maximum BM25+ contribution indexed by `TermId`.
    term_max_score: Vec<f64>,
    /// Interned trigger postings indexed by `TermId`: `term_id -> Vec<doc_idx>` (`4 B/entry`).
    trigger_postings: Vec<Vec<u32>>,
    /// Inverted character-trigram postings using dense doc indices: `trigram -> Vec<(doc_idx, weight)>` (`8 B/entry`).
    trigram_postings: FastIntMap<u32, Vec<(u32, f32)>>,
    /// Dense doc indices of nodes carrying external embeddings.
    dense_docs: Vec<usize>,
    // Pre-allocated O(touched) reusable scratchpad arrays (eliminates O(N) zeroing & per-query HashMaps!).
    scratch_bm25: Vec<f64>,
    scratch_term_hits: Vec<u16>,
    scratch_tri: Vec<f64>,
    scratch_trig: Vec<f64>,
    scratch_trig_hits: Vec<usize>,
    scratch_dense: Vec<f64>,
    scratch_rrf: Vec<f64>,
    scratch_touched: Vec<bool>,
    // Pre-allocated O(touched) reusable index lists (zero per-query Vec allocations).
    scratch_touched_list: Vec<usize>,
    scratch_bm25_list: Vec<usize>,
    scratch_tri_list: Vec<usize>,
    scratch_trig_list: Vec<usize>,
    scratch_dense_list: Vec<usize>,
    scratch_q_trigrams: Vec<(u32, f64)>,
}

/// Min-heap element for `O(log K)` `Block-Max WAND` top-k tracking (worst score pops first).
#[derive(Debug, Clone, Copy)]
struct BmwHeapEntry {
    doc_idx: usize,
    node_id: NodeId,
    score: f64,
    matched: usize,
}

impl PartialEq for BmwHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.doc_idx == other.doc_idx && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for BmwHeapEntry {}

impl PartialOrd for BmwHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BmwHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed score order so `BinaryHeap` pops the LOWEST score (tie-break: highest NodeId pops first).
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.node_id.cmp(&other.node_id))
    }
}

/// Per-node seed signals produced by the multi-signal lexical/semantic scorer.
#[derive(Debug, Clone, Copy, Default)]
pub struct SeedSignals {
    /// Normalized field-weighted BM25+ score in `[0, 1]`.
    pub bm25: f64,
    /// Unnormalized raw BM25+ magnitude (used for abstention confidence calibration).
    pub raw_bm25: f64,
    /// Fraction of unique query tokens matched in this document (`[0, 1]`).
    pub term_coverage: f64,
    /// Subword character-trigram cosine similarity in `[0, 1]`.
    pub trigram: f64,
    /// Optional dense vector cosine similarity in `[0, 1]`.
    pub dense: f64,
    /// Exact trigger phrase overlap bonus in `[0, 1]`.
    pub trigger_hit: f64,
    /// Combined RRF + calibrated seed score in `[0, 1]`.
    pub fused: f64,
}

impl LexicalIndex {
    /// Creates an empty index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `(incremental_syncs, full_rebuilds)` telemetry counters.
    #[must_use]
    pub const fn sync_stats(&self) -> (usize, usize) {
        (self.incremental_syncs, self.full_rebuilds)
    }

    /// Returns the number of uniquely interned vocabulary terms (`TermId` table size).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.term_to_id.len()
    }

    /// Returns the total `(trigram, weight)` entries stored inside the flat contiguous arena.
    #[must_use]
    pub fn trigram_arena_len(&self) -> usize {
        self.trigram_arena.len()
    }

    fn intern_term(&mut self, term: &str) -> usize {
        if let Some(&tid) = self.term_to_id.get(term) {
            return tid as usize;
        }
        let tid = self.postings.len();
        self.term_to_id.insert(term.to_string(), tid as u32);
        self.postings.push(Vec::new());
        self.block_max.push(Vec::new());
        self.term_max_score.push(0.0);
        self.trigger_postings.push(Vec::new());
        tid
    }

    #[inline]
    fn lookup_term(&self, term: &str) -> Option<usize> {
        self.term_to_id.get(term).map(|&id| id as usize)
    }

    /// Synchronizes the index with `store`, automatically taking the `O(delta)` incremental
    /// fast path when only a small batch of newly appended nodes (or non-node mutations like
    /// edges/episodes/teams) changed since the previous sync.
    pub fn sync(&mut self, store: &HypergraphStore) {
        let store_rev = store.revision();
        if self.built_revision == store_rev && self.doc_count == store.node_count() {
            return;
        }

        // Attempt O(delta) incremental sync when an index already exists and the store dirty ring covers it!
        if self.built_revision > 0
            && self.doc_count > 0
            && store.node_count() >= self.doc_count
            && let Some(dirty_ids) = store.dirty_nodes_since(self.built_revision)
        {
            if dirty_ids.is_empty() && store.node_count() == self.doc_count {
                // Only edges, episodes, teams, or metadata outside node text mutated -> O(1) skip!
                self.built_revision = store_rev;
                self.incremental_syncs += 1;
                return;
            }
            let can_append = dirty_ids.len() <= 64
                && self.doc_count + dirty_ids.len() == store.node_count()
                && dirty_ids
                    .iter()
                    .all(|nid| !self.id_to_idx.contains_key(nid) && store.node(*nid).is_some());
            if can_append && self.try_incremental_append(store, &dirty_ids, store_rev) {
                self.incremental_syncs += 1;
                return;
            }
        }

        self.rebuild_full(store);
    }

    fn try_incremental_append(
        &mut self,
        store: &HypergraphStore,
        new_ids: &[NodeId],
        store_rev: u64,
    ) -> bool {
        let mut sorted_ids = new_ids.to_vec();
        sorted_ids.sort();
        let mut touched_terms: Vec<usize> = Vec::with_capacity(new_ids.len() * 16);

        for nid in sorted_ids {
            let Some(node) = store.node(nid) else {
                return false;
            };
            self.index_single_node(node, Some(&mut touched_terms));
        }

        self.doc_count = self.docs.len();
        self.avg_doc_len = if self.doc_count == 0 {
            1.0
        } else {
            (self.total_weighted_len / self.doc_count as f64).max(1.0)
        };

        // If avg_doc_len drifted > 2% from the Block-Max WAND reference length, fall back to a
        // fresh full rebuild so every 64-doc upper bound remains 100% score-exact!
        let rel_drift =
            (self.avg_doc_len - self.bmw_ref_avg_len).abs() / self.bmw_ref_avg_len.max(1.0);
        if rel_drift > 0.02 {
            return false;
        }

        // Recompute Block-Max WAND blocks ONLY for the touched TermIds!
        touched_terms.sort_unstable();
        touched_terms.dedup();
        let n_docs = self.doc_count as f64;
        for tid in touched_terms {
            self.rebuild_term_blocks(tid, n_docs);
        }

        // Grow reusable O(touched) scratch arrays without reallocating untouched prefixes.
        self.resize_scratch(self.doc_count);
        self.built_revision = store_rev;
        true
    }

    fn rebuild_full(&mut self, store: &HypergraphStore) {
        self.id_to_idx.clear();
        self.docs.clear();
        self.trigram_arena.clear();
        self.term_to_id.clear();
        self.postings.clear();
        self.block_max.clear();
        self.term_max_score.clear();
        self.trigram_postings.clear();
        self.trigger_postings.clear();
        self.dense_docs.clear();
        self.total_weighted_len = 0.0;
        self.doc_count = store.node_count();
        self.docs.reserve(self.doc_count);
        self.id_to_idx.reserve(self.doc_count);

        for node in store.nodes() {
            self.index_single_node(node, None);
        }

        self.avg_doc_len = if self.doc_count == 0 {
            1.0
        } else {
            (self.total_weighted_len / self.doc_count as f64).max(1.0)
        };
        self.bmw_ref_avg_len = self.avg_doc_len;

        // Precompute exact 64-doc `Block-Max WAND` upper bounds per interned TermId.
        let n_docs = self.doc_count as f64;
        for tid in 0..self.postings.len() {
            self.rebuild_term_blocks(tid, n_docs);
        }

        self.resize_scratch(self.doc_count);
        self.built_revision = store.revision();
        self.full_rebuilds += 1;
    }

    fn index_single_node(&mut self, node: &Node, mut touched_terms: Option<&mut Vec<usize>>) {
        let doc_idx = self.docs.len();
        self.id_to_idx.insert(node.id, doc_idx);

        let mut tf: HashMap<String, f64> = HashMap::new();
        accumulate_field(&mut tf, &node.title, 3.0);
        for trig in &node.triggers {
            accumulate_field(&mut tf, trig, 3.2);
        }
        for tag in &node.tags {
            accumulate_field(&mut tf, tag, 2.4);
        }
        let combined_text = if node.index_fields.is_empty() {
            accumulate_field(&mut tf, &node.content.digest, 1.5);
            accumulate_field(&mut tf, &node.content.full, 1.0);
            if let Some(ref claim) = node.claim_key {
                accumulate_field(&mut tf, &claim.subject, 2.6);
                accumulate_field(&mut tf, &claim.predicate, 2.2);
                accumulate_field(&mut tf, &claim.value, 2.2);
            }
            for step in &node.workflow_steps {
                accumulate_field(&mut tf, step, 1.8);
            }
            format!(
                "{} {} {} {}",
                node.title,
                node.tags.join(" "),
                node.triggers.join(" "),
                node.content.digest
            )
        } else {
            // `Cognee` `DataPoint` field-selective indexing: ONLY whitelisted `extra_frontmatter`
            // keys enter BM25+ & trigrams, preventing noisy metadata fields from diluting recall!
            let mut selective_parts = vec![node.title.clone(), node.tags.join(" ")];
            for key in &node.index_fields {
                if let Some(val) = node.extra_frontmatter.get(key) {
                    accumulate_field(&mut tf, val, 2.0);
                    selective_parts.push(val.clone());
                }
            }
            selective_parts.join(" ")
        };

        let weighted_len: f64 = tf.values().sum::<f64>().max(1.0);
        self.total_weighted_len += weighted_len;

        for (term, weight) in tf {
            let tid = self.intern_term(&term);
            self.postings[tid].push((doc_idx as u32, weight as f32));
            if let Some(ref mut touched) = touched_terms {
                touched.push(tid);
            }
        }

        let mut trigrams = std::mem::take(&mut self.scratch_q_trigrams);
        char_trigram_weights_vec(&combined_text, &mut trigrams);
        let trigram_start = self.trigram_arena.len() as u32;
        for &(tg, w) in &trigrams {
            let wf = w as f32;
            self.trigram_arena.push((tg, wf));
            self.trigram_postings
                .entry(tg)
                .or_default()
                .push((doc_idx as u32, wf));
        }
        self.scratch_q_trigrams = trigrams;
        let trigram_len = self.trigram_arena.len() as u32 - trigram_start;

        let mut trigger_tokens: Vec<String> =
            node.triggers.iter().flat_map(|t| tokenize(t)).collect();
        trigger_tokens.sort();
        trigger_tokens.dedup();
        let trigger_len = trigger_tokens.len();
        for tok in trigger_tokens {
            let tid = self.intern_term(&tok);
            self.trigger_postings[tid].push(doc_idx as u32);
        }

        if node.embedding.is_some() {
            self.dense_docs.push(doc_idx);
        }

        self.docs.push(IndexedDoc {
            id: node.id,
            weighted_len,
            trigram_start,
            trigram_len,
            trigger_len,
        });
    }

    fn rebuild_term_blocks(&mut self, tid: usize, n_docs: f64) {
        let list = &self.postings[tid];
        if list.is_empty() {
            self.block_max[tid].clear();
            self.term_max_score[tid] = 0.0;
            return;
        }
        let df = list.len() as f64;
        let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15);
        let mut blocks = Vec::with_capacity(list.len().div_ceil(BMW_BLOCK_SIZE));
        let mut global_max = 0.0_f64;
        let mut start = 0_usize;
        while start < list.len() {
            let end = (start + BMW_BLOCK_SIZE).min(list.len());
            let mut blk_max = 0.0_f64;
            for &(doc_u32, tf_f32) in &list[start..end] {
                let doc_idx = doc_u32 as usize;
                let tf = f64::from(tf_f32);
                let doc_len = self.docs[doc_idx].weighted_len;
                let norm = 1.0 - BM25_B + BM25_B * (doc_len / self.avg_doc_len);
                let tf_sat = ((tf * (BM25_K1 + 1.0)) / (tf + BM25_K1 * norm)) + BM25_DELTA;
                let sc = idf * tf_sat;
                if sc > blk_max {
                    blk_max = sc;
                }
            }
            if blk_max > global_max {
                global_max = blk_max;
            }
            blocks.push(PostingBlock {
                max_doc_idx: list[end - 1].0 as usize,
                max_score: blk_max,
                start,
                end,
            });
            start = end;
        }
        self.term_max_score[tid] = global_max;
        self.block_max[tid] = blocks;
    }

    fn resize_scratch(&mut self, n: usize) {
        self.scratch_bm25.resize(n, 0.0);
        self.scratch_term_hits.resize(n, 0);
        self.scratch_tri.resize(n, 0.0);
        self.scratch_trig.resize(n, 0.0);
        self.scratch_trig_hits.resize(n, 0);
        self.scratch_dense.resize(n, 0.0);
        self.scratch_rrf.resize(n, 0.0);
        self.scratch_touched.resize(n, false);
    }

    /// Returns precomputed sorted `(trigram_id, weight)` slice from the flat contiguous arena
    /// (used by submodular Facility Location packer with zero per-doc heap allocations).
    #[must_use]
    pub fn node_trigrams(&self, id: NodeId) -> Option<&[(u32, f32)]> {
        let &idx = self.id_to_idx.get(&id)?;
        let doc = self.docs.get(idx)?;
        let start = doc.trigram_start as usize;
        let end = start + doc.trigram_len as usize;
        self.trigram_arena.get(start..end)
    }

    /// Zero-allocation O(touched) hot-path scorer reusing pre-allocated flat scratch buffers.
    pub fn score_query_fast(
        &mut self,
        store: &HypergraphStore,
        query: &str,
        query_tags: &[String],
        query_embedding: Option<&[f32]>,
    ) -> BTreeMap<NodeId, SeedSignals> {
        let n = self.docs.len();
        if n == 0 {
            return BTreeMap::new();
        }
        // Stream normalized query tokens directly into interned TermIds + unique-token hashes
        // with ZERO per-token `String` heap allocations!
        let mut raw_tids: Vec<usize> = Vec::with_capacity(16);
        let mut unique_hashes: Vec<u64> = Vec::with_capacity(16);
        let term_map = &self.term_to_id;
        let mut push_tok = |tok: &str| {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in tok.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            if !unique_hashes.contains(&h) {
                unique_hashes.push(h);
            }
            if let Some(&tid) = term_map.get(tok) {
                raw_tids.push(tid as usize);
            }
        };
        for_each_token(query, &mut push_tok);
        for tag in query_tags {
            for_each_token(tag, &mut push_tok);
        }
        if unique_hashes.is_empty() {
            return BTreeMap::new();
        }

        let n_docs = n as f64;
        raw_tids.sort_unstable();
        let mut query_ids: Vec<(usize, usize)> = Vec::with_capacity(raw_tids.len());
        for tid in raw_tids {
            if let Some(last) = query_ids.last_mut()
                && last.0 == tid
            {
                last.1 += 1;
            } else {
                query_ids.push((tid, 1));
            }
        }

        let mut touched = std::mem::take(&mut self.scratch_touched_list);
        touched.clear();
        let mut bm25_touched = std::mem::take(&mut self.scratch_bm25_list);
        bm25_touched.clear();
        let mut tri_touched = std::mem::take(&mut self.scratch_tri_list);
        tri_touched.clear();
        let mut trig_touched = std::mem::take(&mut self.scratch_trig_list);
        trig_touched.clear();
        let mut dense_touched = std::mem::take(&mut self.scratch_dense_list);
        dense_touched.clear();
        let unique_q_terms = unique_hashes.len().max(1) as f64;
        let inv_avg_len = 1.0 / self.avg_doc_len.max(1e-9);
        let one_minus_b = 1.0 - BM25_B;
        let k1_plus_1 = BM25_K1 + 1.0;

        // 1. Inverted BM25+ scoring with exact term-coverage counts (zero HashMaps!).
        if self.doc_count >= 1_024 && query_ids.len() >= 2 {
            let bmw_hits = self.bmw_top_k_indices(&query_ids, 160);
            for (doc_idx, score, hits) in bmw_hits {
                self.scratch_bm25[doc_idx] = score;
                self.scratch_term_hits[doc_idx] = hits.min(usize::from(u16::MAX)) as u16;
                bm25_touched.push(doc_idx);
                if !self.scratch_touched[doc_idx] {
                    self.scratch_touched[doc_idx] = true;
                    touched.push(doc_idx);
                }
            }
        } else {
            for &(tid, q_count) in &query_ids {
                let postings = &self.postings[tid];
                if postings.is_empty() {
                    continue;
                }
                let df = postings.len() as f64;
                let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15);
                let q_boost = 1.0 + (q_count.saturating_sub(1) as f64 * 0.25);
                let idf_boost = idf * q_boost;

                for &(doc_u32, tf_f32) in postings {
                    let doc_idx = doc_u32 as usize;
                    let tf = f64::from(tf_f32);
                    let doc_len = self.docs[doc_idx].weighted_len;
                    let norm = one_minus_b + BM25_B * (doc_len * inv_avg_len);
                    let tf_sat = ((tf * k1_plus_1) / (tf + BM25_K1 * norm)) + BM25_DELTA;
                    if self.scratch_bm25[doc_idx] == 0.0 {
                        bm25_touched.push(doc_idx);
                        if !self.scratch_touched[doc_idx] {
                            self.scratch_touched[doc_idx] = true;
                            touched.push(doc_idx);
                        }
                    }
                    self.scratch_bm25[doc_idx] += idf_boost * tf_sat;
                    self.scratch_term_hits[doc_idx] =
                        self.scratch_term_hits[doc_idx].saturating_add(1);
                }
            }
        }

        // 2. Inverted sparse trigram dot-product with stop-trigram DF pruning (zero BTreeMap!).
        let mut q_trigrams = std::mem::take(&mut self.scratch_q_trigrams);
        if query_tags.is_empty() {
            char_trigram_weights_vec(query, &mut q_trigrams);
        } else {
            char_trigram_weights_vec(
                &format!("{query} {}", query_tags.join(" ")),
                &mut q_trigrams,
            );
        }
        let max_tg_df = ((n_docs * 0.22) as usize).clamp(80, 350);
        for &(tg, qw) in &q_trigrams {
            if let Some(postings) = self.trigram_postings.get(&tg)
                && postings.len() <= max_tg_df
            {
                for &(doc_u32, dw_f32) in postings {
                    let doc_idx = doc_u32 as usize;
                    if self.scratch_tri[doc_idx] == 0.0 {
                        tri_touched.push(doc_idx);
                    }
                    self.scratch_tri[doc_idx] += qw * f64::from(dw_f32);
                }
            }
        }
        self.scratch_q_trigrams = q_trigrams;
        tri_touched.retain(|&idx| {
            if self.scratch_tri[idx] > 0.08 {
                if !self.scratch_touched[idx] {
                    self.scratch_touched[idx] = true;
                    touched.push(idx);
                }
                true
            } else {
                self.scratch_tri[idx] = 0.0;
                false
            }
        });

        // 3. Inverted trigger hits (flat `TermId` indexing!).
        for &(tid, _) in &query_ids {
            let docs = &self.trigger_postings[tid];
            for &doc_u32 in docs {
                let doc_idx = doc_u32 as usize;
                if self.scratch_trig_hits[doc_idx] == 0 {
                    trig_touched.push(doc_idx);
                }
                self.scratch_trig_hits[doc_idx] += 1;
            }
        }
        for &doc_idx in &trig_touched {
            let denom = self.docs[doc_idx].trigger_len;
            if denom > 0 {
                self.scratch_trig[doc_idx] =
                    (self.scratch_trig_hits[doc_idx] as f64 / denom as f64).clamp(0.0, 1.0);
                if !self.scratch_touched[doc_idx] {
                    self.scratch_touched[doc_idx] = true;
                    touched.push(doc_idx);
                }
            }
            self.scratch_trig_hits[doc_idx] = 0;
        }

        // 4. Optional external dense vector cosine.
        if let Some(q_emb) = query_embedding {
            for &doc_idx in &self.dense_docs {
                if let Some(node) = store.node(self.docs[doc_idx].id)
                    && let Some(ref n_emb) = node.embedding
                {
                    let dsim = dense_cosine(q_emb, n_emb);
                    if dsim > 0.05 {
                        self.scratch_dense[doc_idx] = dsim;
                        dense_touched.push(doc_idx);
                        if !self.scratch_touched[doc_idx] {
                            self.scratch_touched[doc_idx] = true;
                            touched.push(doc_idx);
                        }
                    }
                }
            }
        }

        if touched.is_empty() {
            self.scratch_touched_list = touched;
            self.scratch_bm25_list = bm25_touched;
            self.scratch_tri_list = tri_touched;
            self.scratch_trig_list = trig_touched;
            self.scratch_dense_list = dense_touched;
            return BTreeMap::new();
        }

        let max_bm25 = bm25_touched
            .iter()
            .map(|&i| self.scratch_bm25[i])
            .fold(0.0_f64, f64::max)
            .max(1e-9);

        add_rrf_ranks(
            &mut bm25_touched,
            &self.scratch_bm25,
            1.0,
            &mut self.scratch_rrf,
            &self.docs,
        );
        add_rrf_ranks(
            &mut tri_touched,
            &self.scratch_tri,
            0.65,
            &mut self.scratch_rrf,
            &self.docs,
        );
        let has_dense = !dense_touched.is_empty();
        if has_dense {
            add_rrf_ranks(
                &mut dense_touched,
                &self.scratch_dense,
                1.0,
                &mut self.scratch_rrf,
                &self.docs,
            );
        }

        let max_rrf = touched
            .iter()
            .map(|&i| self.scratch_rrf[i])
            .fold(0.0_f64, f64::max)
            .max(1e-9);

        let mut scored_pairs: Vec<(usize, SeedSignals)> = Vec::with_capacity(touched.len());
        for &idx in &touched {
            let raw_b = self.scratch_bm25[idx];
            let bm25_n = raw_b / max_bm25;
            let cov = f64::from(self.scratch_term_hits[idx]) / unique_q_terms;
            let tri = self.scratch_tri[idx].min(1.0);
            let den = self.scratch_dense[idx];
            let trig_hit = self.scratch_trig[idx];
            let rrf_n = self.scratch_rrf[idx] / max_rrf;

            // Clear scratch entries in O(touched) so next query starts cleanly with zero allocations!
            self.scratch_bm25[idx] = 0.0;
            self.scratch_term_hits[idx] = 0;
            self.scratch_tri[idx] = 0.0;
            self.scratch_trig[idx] = 0.0;
            self.scratch_dense[idx] = 0.0;
            self.scratch_rrf[idx] = 0.0;
            self.scratch_touched[idx] = false;

            let direct = if has_dense {
                0.42 * bm25_n + 0.18 * tri + 0.30 * den + 0.10 * trig_hit
            } else {
                0.58 * bm25_n + 0.28 * tri + 0.14 * trig_hit
            };
            let fused = (0.72 * direct + 0.28 * rrf_n * direct.sqrt()).clamp(0.0, 1.0);
            scored_pairs.push((
                idx,
                SeedSignals {
                    bm25: bm25_n,
                    raw_bm25: raw_b,
                    term_coverage: cov,
                    trigram: tri,
                    dense: den,
                    trigger_hit: trig_hit,
                    fused,
                },
            ));
        }

        if scored_pairs.len() > 96 {
            let docs = &self.docs;
            scored_pairs.select_nth_unstable_by(96, |a, b| {
                b.1.fused
                    .total_cmp(&a.1.fused)
                    .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
            });
            scored_pairs.truncate(96);
        }

        self.scratch_touched_list = touched;
        self.scratch_bm25_list = bm25_touched;
        self.scratch_tri_list = tri_touched;
        self.scratch_trig_list = trig_touched;
        self.scratch_dense_list = dense_touched;

        let mut out = BTreeMap::new();
        for (idx, sig) in scored_pairs {
            out.insert(self.docs[idx].id, sig);
        }
        out
    }

    /// Computes multi-signal seed scores using immutable borrow (convenience wrapper for baselines).
    #[must_use]
    pub fn score_query(
        &self,
        store: &HypergraphStore,
        query: &str,
        query_tags: &[String],
        query_embedding: Option<&[f32]>,
    ) -> BTreeMap<NodeId, SeedSignals> {
        let mut q_tokens = tokenize(query);
        for tag in query_tags {
            q_tokens.extend(tokenize(tag));
        }
        let n = self.docs.len();
        if q_tokens.is_empty() || n == 0 {
            return BTreeMap::new();
        }

        let n_docs = n as f64;
        let mut query_tf: Vec<(String, usize)> = Vec::new();
        q_tokens.sort();
        for tok in q_tokens {
            if let Some(last) = query_tf.last_mut()
                && last.0 == tok
            {
                last.1 += 1;
            } else {
                query_tf.push((tok, 1));
            }
        }
        let query_ids: Vec<(usize, usize)> = query_tf
            .iter()
            .filter_map(|(term, cnt)| self.lookup_term(term).map(|tid| (tid, *cnt)))
            .collect();

        let mut bm25_arr = vec![0.0_f64; n];
        let mut tri_arr = vec![0.0_f64; n];
        let mut trig_arr = vec![0.0_f64; n];
        let mut dense_arr = vec![0.0_f64; n];
        let mut touched_flag = vec![false; n];
        let mut touched: Vec<usize> = Vec::with_capacity(64);

        let mut bm25_touched: Vec<usize> = Vec::with_capacity(64);
        for &(tid, q_count) in &query_ids {
            let postings = &self.postings[tid];
            if postings.is_empty() {
                continue;
            }
            let df = postings.len() as f64;
            let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15);
            let q_boost = 1.0 + (q_count.saturating_sub(1) as f64 * 0.25);

            for &(doc_u32, tf_f32) in postings {
                let doc_idx = doc_u32 as usize;
                let tf = f64::from(tf_f32);
                let doc_len = self.docs[doc_idx].weighted_len;
                let norm = 1.0 - BM25_B + BM25_B * (doc_len / self.avg_doc_len);
                let tf_sat = ((tf * (BM25_K1 + 1.0)) / (tf + BM25_K1 * norm)) + BM25_DELTA;
                if bm25_arr[doc_idx] == 0.0 {
                    bm25_touched.push(doc_idx);
                    if !touched_flag[doc_idx] {
                        touched_flag[doc_idx] = true;
                        touched.push(doc_idx);
                    }
                }
                bm25_arr[doc_idx] += idf * tf_sat * q_boost;
            }
        }

        let q_trigrams = char_trigram_weights(&format!("{query} {}", query_tags.join(" ")));
        let max_tg_df = ((n_docs * 0.22) as usize).clamp(80, 350);
        let mut tri_touched: Vec<usize> = Vec::with_capacity(64);
        for (&tg, &qw) in &q_trigrams {
            if let Some(postings) = self.trigram_postings.get(&tg)
                && postings.len() <= max_tg_df
            {
                for &(doc_u32, dw_f32) in postings {
                    let doc_idx = doc_u32 as usize;
                    if tri_arr[doc_idx] == 0.0 {
                        tri_touched.push(doc_idx);
                    }
                    tri_arr[doc_idx] += qw * f64::from(dw_f32);
                }
            }
        }
        tri_touched.retain(|&idx| {
            if tri_arr[idx] > 0.08 {
                if !touched_flag[idx] {
                    touched_flag[idx] = true;
                    touched.push(idx);
                }
                true
            } else {
                tri_arr[idx] = 0.0;
                false
            }
        });

        let mut trig_hits = vec![0_usize; n];
        let mut trig_touched = Vec::new();
        for &(tid, _) in &query_ids {
            for &doc_u32 in &self.trigger_postings[tid] {
                let doc_idx = doc_u32 as usize;
                if trig_hits[doc_idx] == 0 {
                    trig_touched.push(doc_idx);
                }
                trig_hits[doc_idx] += 1;
            }
        }
        for doc_idx in trig_touched {
            let denom = self.docs[doc_idx].trigger_len;
            if denom > 0 {
                trig_arr[doc_idx] = (trig_hits[doc_idx] as f64 / denom as f64).clamp(0.0, 1.0);
                if !touched_flag[doc_idx] {
                    touched_flag[doc_idx] = true;
                    touched.push(doc_idx);
                }
            }
        }

        let mut dense_touched = Vec::new();
        if let Some(q_emb) = query_embedding {
            for &doc_idx in &self.dense_docs {
                if let Some(node) = store.node(self.docs[doc_idx].id)
                    && let Some(ref n_emb) = node.embedding
                {
                    let dsim = dense_cosine(q_emb, n_emb);
                    if dsim > 0.05 {
                        dense_arr[doc_idx] = dsim;
                        dense_touched.push(doc_idx);
                        if !touched_flag[doc_idx] {
                            touched_flag[doc_idx] = true;
                            touched.push(doc_idx);
                        }
                    }
                }
            }
        }

        if touched.is_empty() {
            return BTreeMap::new();
        }

        let max_bm25 = bm25_touched
            .iter()
            .map(|&i| bm25_arr[i])
            .fold(0.0_f64, f64::max)
            .max(1e-9);

        let mut rrf_arr = vec![0.0_f64; n];
        add_rrf_ranks(&mut bm25_touched, &bm25_arr, 1.0, &mut rrf_arr, &self.docs);
        add_rrf_ranks(&mut tri_touched, &tri_arr, 0.65, &mut rrf_arr, &self.docs);
        let has_dense = !dense_touched.is_empty();
        if has_dense {
            add_rrf_ranks(
                &mut dense_touched,
                &dense_arr,
                1.0,
                &mut rrf_arr,
                &self.docs,
            );
        }

        let max_rrf = touched
            .iter()
            .map(|&i| rrf_arr[i])
            .fold(0.0_f64, f64::max)
            .max(1e-9);

        let mut scored_pairs: Vec<(usize, SeedSignals)> = Vec::with_capacity(touched.len());
        for idx in touched {
            let raw_b = bm25_arr[idx];
            let bm25_n = raw_b / max_bm25;
            let tri = tri_arr[idx].min(1.0);
            let den = dense_arr[idx];
            let trig_hit = trig_arr[idx];
            let rrf_n = rrf_arr[idx] / max_rrf;

            let direct = if has_dense {
                0.42 * bm25_n + 0.18 * tri + 0.30 * den + 0.10 * trig_hit
            } else {
                0.58 * bm25_n + 0.28 * tri + 0.14 * trig_hit
            };
            let fused = (0.72 * direct + 0.28 * rrf_n * direct.sqrt()).clamp(0.0, 1.0);
            scored_pairs.push((
                idx,
                SeedSignals {
                    bm25: bm25_n,
                    raw_bm25: raw_b,
                    term_coverage: if raw_b > 0.0 { 0.5 } else { 0.0 },
                    trigram: tri,
                    dense: den,
                    trigger_hit: trig_hit,
                    fused,
                },
            ));
        }

        if scored_pairs.len() > 96 {
            let docs = &self.docs;
            scored_pairs.select_nth_unstable_by(96, |a, b| {
                b.1.fused
                    .total_cmp(&a.1.fused)
                    .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
            });
            scored_pairs.truncate(96);
        }

        let mut out = BTreeMap::new();
        for (idx, sig) in scored_pairs {
            out.insert(self.docs[idx].id, sig);
        }
        out
    }

    /// Score-exact `Block-Max WAND` top-`k` BM25+ retrieval returning `(top_k_hits, blocks_skipped)`.
    #[must_use]
    pub fn score_bm25_block_max_wand(
        &self,
        query: &str,
        top_k: usize,
    ) -> (Vec<(NodeId, f64)>, usize) {
        let mut q_tokens = tokenize(query);
        let n = self.docs.len();
        if q_tokens.is_empty() || n == 0 || top_k == 0 {
            return (Vec::new(), 0);
        }
        q_tokens.sort();
        let mut query_tf: Vec<(String, usize)> = Vec::new();
        for tok in q_tokens {
            if let Some(last) = query_tf.last_mut()
                && last.0 == tok
            {
                last.1 += 1;
            } else {
                query_tf.push((tok, 1));
            }
        }

        let n_docs = n as f64;
        let mut cursors: Vec<BmwTermCursor<'_>> = Vec::new();
        for (term, q_count) in &query_tf {
            if let Some(tid) = self.lookup_term(term) {
                let postings = &self.postings[tid];
                if !postings.is_empty() {
                    let blocks = &self.block_max[tid];
                    let gmax = self.term_max_score[tid];
                    let idf = ((n_docs + 1.0) / (postings.len() as f64 + 0.5))
                        .ln()
                        .max(0.15);
                    let q_boost = 1.0 + (q_count.saturating_sub(1) as f64 * 0.25);
                    cursors.push(BmwTermCursor {
                        postings,
                        blocks,
                        idf,
                        q_boost,
                        max_upper: gmax * q_boost,
                        pos: 0,
                        blk_idx: 0,
                    });
                }
            }
        }
        if cursors.is_empty() {
            return (Vec::new(), 0);
        }

        let mut heap: BinaryHeap<BmwHeapEntry> = BinaryHeap::with_capacity(top_k + 1);
        let mut threshold = 0.0_f64;
        let mut blocks_skipped = 0_usize;
        let inv_avg_len = 1.0 / self.avg_doc_len.max(1e-9);
        let one_minus_b = 1.0 - BM25_B;
        let k1_plus_1 = BM25_K1 + 1.0;

        loop {
            // Fast insertion sort on the tiny cursor slice (typically 2-8 elements).
            for i in 1..cursors.len() {
                let mut j = i;
                while j > 0 && cursors[j - 1].cur_doc() > cursors[j].cur_doc() {
                    cursors.swap(j - 1, j);
                    j -= 1;
                }
            }
            if cursors[0].cur_doc() == usize::MAX {
                break;
            }
            let mut acc_ub = 0.0_f64;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                if c.cur_doc() == usize::MAX {
                    break;
                }
                acc_ub += c.max_upper;
                if acc_ub > threshold {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p_idx) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p_idx].cur_doc();

            let mut blk_ub = 0.0_f64;
            let mut min_blk_end = usize::MAX;
            for c in &mut cursors {
                if c.cur_doc() > pivot_doc {
                    break;
                }
                let mut b = c.blk_idx;
                while b < c.blocks.len() && c.blocks[b].max_doc_idx < pivot_doc {
                    b += 1;
                }
                if b < c.blocks.len() {
                    blk_ub += c.blocks[b].max_score * c.q_boost;
                    min_blk_end = min_blk_end.min(c.blocks[b].max_doc_idx);
                }
            }

            if blk_ub <= threshold {
                let next_doc = min_blk_end
                    .saturating_add(1)
                    .max(pivot_doc.saturating_add(1));
                for c in &mut cursors {
                    if c.cur_doc() < next_doc {
                        c.advance_to(next_doc, &mut blocks_skipped);
                    }
                }
                continue;
            }

            if cursors[0].cur_doc() == pivot_doc {
                let mut score = 0.0_f64;
                let doc_len = self.docs[pivot_doc].weighted_len;
                let k1_norm = BM25_K1 * (one_minus_b + BM25_B * (doc_len * inv_avg_len));
                for c in &mut cursors {
                    if c.cur_doc() == pivot_doc {
                        let tf = f64::from(c.postings[c.pos].1);
                        let tf_sat = ((tf * k1_plus_1) / (tf + k1_norm)) + BM25_DELTA;
                        score += c.idf * tf_sat * c.q_boost;
                        c.pos += 1;
                        while c.blk_idx < c.blocks.len() && c.pos >= c.blocks[c.blk_idx].end {
                            c.blk_idx += 1;
                        }
                    } else if c.cur_doc() > pivot_doc {
                        break;
                    }
                }
                if score > threshold || heap.len() < top_k {
                    heap.push(BmwHeapEntry {
                        doc_idx: pivot_doc,
                        node_id: self.docs[pivot_doc].id,
                        score,
                        matched: 0,
                    });
                    if heap.len() > top_k {
                        let _ = heap.pop();
                    }
                    if heap.len() == top_k
                        && let Some(min_entry) = heap.peek()
                    {
                        threshold = min_entry.score;
                    }
                }
            } else {
                cursors[0].advance_to(pivot_doc, &mut blocks_skipped);
            }
        }

        let mut entries: Vec<BmwHeapEntry> = heap.into_vec();
        entries.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });
        let results = entries.into_iter().map(|e| (e.node_id, e.score)).collect();
        (results, blocks_skipped)
    }

    /// Score-exact `Block-Max WAND` internal hot path over interned `(TermId, q_count)` pairs
    /// with `O(log K)` min-heap top-k maintenance and insertion-sorted cursor slices.
    fn bmw_top_k_indices(
        &self,
        query_ids: &[(usize, usize)],
        top_k: usize,
    ) -> Vec<(usize, f64, usize)> {
        let n_docs = self.docs.len() as f64;
        let mut cursors: Vec<BmwTermCursor<'_>> = Vec::with_capacity(query_ids.len());
        for &(tid, q_count) in query_ids {
            let postings = &self.postings[tid];
            if !postings.is_empty() {
                let blocks = &self.block_max[tid];
                let gmax = self.term_max_score[tid];
                let idf = ((n_docs + 1.0) / (postings.len() as f64 + 0.5))
                    .ln()
                    .max(0.15);
                let q_boost = 1.0 + (q_count.saturating_sub(1) as f64 * 0.25);
                cursors.push(BmwTermCursor {
                    postings,
                    blocks,
                    idf,
                    q_boost,
                    max_upper: gmax * q_boost,
                    pos: 0,
                    blk_idx: 0,
                });
            }
        }
        if cursors.is_empty() || top_k == 0 {
            return Vec::new();
        }

        let mut heap: BinaryHeap<BmwHeapEntry> = BinaryHeap::with_capacity(top_k + 1);
        let mut threshold = 0.0_f64;
        let mut blocks_skipped = 0_usize;
        let inv_avg_len = 1.0 / self.avg_doc_len.max(1e-9);
        let one_minus_b = 1.0 - BM25_B;
        let k1_plus_1 = BM25_K1 + 1.0;

        loop {
            for i in 1..cursors.len() {
                let mut j = i;
                while j > 0 && cursors[j - 1].cur_doc() > cursors[j].cur_doc() {
                    cursors.swap(j - 1, j);
                    j -= 1;
                }
            }
            if cursors[0].cur_doc() == usize::MAX {
                break;
            }
            let mut acc_ub = 0.0_f64;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                if c.cur_doc() == usize::MAX {
                    break;
                }
                acc_ub += c.max_upper;
                if acc_ub > threshold {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p_idx) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p_idx].cur_doc();

            let mut blk_ub = 0.0_f64;
            let mut min_blk_end = usize::MAX;
            for c in &mut cursors {
                if c.cur_doc() > pivot_doc {
                    break;
                }
                let mut b = c.blk_idx;
                while b < c.blocks.len() && c.blocks[b].max_doc_idx < pivot_doc {
                    b += 1;
                }
                if b < c.blocks.len() {
                    blk_ub += c.blocks[b].max_score * c.q_boost;
                    min_blk_end = min_blk_end.min(c.blocks[b].max_doc_idx);
                }
            }

            if blk_ub <= threshold {
                let next_doc = min_blk_end
                    .saturating_add(1)
                    .max(pivot_doc.saturating_add(1));
                for c in &mut cursors {
                    if c.cur_doc() < next_doc {
                        c.advance_to(next_doc, &mut blocks_skipped);
                    }
                }
                continue;
            }

            if cursors[0].cur_doc() == pivot_doc {
                let mut score = 0.0_f64;
                let mut matched = 0_usize;
                let doc_len = self.docs[pivot_doc].weighted_len;
                let k1_norm = BM25_K1 * (one_minus_b + BM25_B * (doc_len * inv_avg_len));
                for c in &mut cursors {
                    if c.cur_doc() == pivot_doc {
                        let tf = f64::from(c.postings[c.pos].1);
                        let tf_sat = ((tf * k1_plus_1) / (tf + k1_norm)) + BM25_DELTA;
                        score += c.idf * tf_sat * c.q_boost;
                        matched += 1;
                        c.pos += 1;
                        while c.blk_idx < c.blocks.len() && c.pos >= c.blocks[c.blk_idx].end {
                            c.blk_idx += 1;
                        }
                    } else if c.cur_doc() > pivot_doc {
                        break;
                    }
                }
                if score > threshold || heap.len() < top_k {
                    heap.push(BmwHeapEntry {
                        doc_idx: pivot_doc,
                        node_id: self.docs[pivot_doc].id,
                        score,
                        matched,
                    });
                    if heap.len() > top_k {
                        let _ = heap.pop();
                    }
                    if heap.len() == top_k
                        && let Some(min_entry) = heap.peek()
                    {
                        threshold = min_entry.score;
                    }
                }
            } else {
                cursors[0].advance_to(pivot_doc, &mut blocks_skipped);
            }
        }
        heap.into_iter()
            .map(|e| (e.doc_idx, e.score, e.matched))
            .collect()
    }
}

/// Computes exact cosine similarity over two sorted `(trigram_id, l2_weight)` slices in `O(|a| + |b|)`
/// with zero heap allocations.
#[must_use]
pub fn trigram_slice_cosine(a: &[(u32, f32)], b: &[(u32, f32)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j) = (0_usize, 0_usize);
    let mut dot = 0.0_f64;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                dot += f64::from(a[i].1) * f64::from(b[j].1);
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    dot.clamp(0.0, 1.0)
}

fn add_rrf_ranks(
    indices: &mut [usize],
    scores: &[f64],
    weight: f64,
    rrf_arr: &mut [f64],
    docs: &[IndexedDoc],
) {
    const RRF_CUTOFF: usize = 128;
    let cmp = |&a: &usize, &b: &usize| {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| docs[a].id.cmp(&docs[b].id))
    };
    let head = if indices.len() > RRF_CUTOFF {
        let (left, _, _) = indices.select_nth_unstable_by(RRF_CUTOFF, cmp);
        left.sort_by(cmp);
        left
    } else {
        indices.sort_by(cmp);
        indices
    };
    for (rank, &idx) in head.iter().enumerate() {
        rrf_arr[idx] += weight / (RRF_K + (rank + 1) as f64);
    }
}

fn accumulate_field(tf: &mut HashMap<String, f64>, text: &str, field_weight: f64) {
    for_each_token(text, |tok| {
        if let Some(v) = tf.get_mut(tok) {
            *v += field_weight;
        } else {
            tf.insert(tok.to_string(), field_weight);
        }
    });
}

/// Computes cosine similarity clamped to `[0, 1]` for dense float vectors.
#[must_use]
pub fn dense_cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BiTemporal, EdgeKind, NodeDraft, NodeKind, Opinion, Participant, ParticipantRole, Timestamp,
    };

    #[test]
    fn incremental_interned_lexical_sync_matches_full_rebuild_and_skips_non_node_writes() {
        let mut store = HypergraphStore::new();
        let now = Timestamp::new(100);
        let mut ids = Vec::new();
        for i in 0..300 {
            let id = store.insert_raw_node(NodeDraft::new(
                NodeKind::Fact,
                format!("Shard Node #{i}"),
                format!("Distributed Raft consensus shard {i} stores WAL frames."),
                now,
            ));
            ids.push(id);
        }

        let mut inc = LexicalIndex::new();
        inc.sync(&store);
        assert_eq!(inc.sync_stats(), (0, 1));
        assert!(inc.vocab_size() > 5);
        assert!(inc.trigram_arena_len() > 100);

        // Non-node mutation (adding an edge) must take the O(1) incremental skip path!
        let _ = store.add_hyperedge(
            EdgeKind::WikiLink,
            "link",
            vec![
                Participant::new(ids[0], ParticipantRole::Subject),
                Participant::new(ids[1], ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::new(now, now),
        );
        inc.sync(&store);
        assert_eq!(inc.sync_stats(), (1, 1));

        // Appending a brand-new node must take the O(delta) incremental append path!
        let needle_id = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Quorum Lease Expiry",
            "BGP route flap triggered quorum lease expiry on shard 999.",
            Timestamp::new(120),
        ));
        inc.sync(&store);
        assert_eq!(inc.sync_stats(), (2, 1));

        // Score parity against a fresh full rebuild!
        let mut fresh = LexicalIndex::new();
        fresh.sync(&store);
        let s_inc = inc.score_query_fast(&store, "BGP route flap quorum lease expiry", &[], None);
        let s_full =
            fresh.score_query_fast(&store, "BGP route flap quorum lease expiry", &[], None);
        assert!(s_inc.contains_key(&needle_id));
        let d_inc = s_inc[&needle_id].raw_bm25;
        let d_full = s_full[&needle_id].raw_bm25;
        assert!(
            (d_inc - d_full).abs() < 1e-6,
            "inc={d_inc} vs full={d_full}"
        );
    }
}
