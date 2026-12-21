//! Flat-array indexed BM25+, df-pruned inverted subword character-trigram cosine,
//! optional dense embeddings, and Reciprocal Rank Fusion (RRF) seed generation.

use std::collections::{BTreeMap, HashMap};

use crate::graph::HypergraphStore;
use crate::model::NodeId;
use crate::retrieval::tokenizer::{char_trigram_weights, tokenize};

/// BM25+ saturation parameter `k1`.
const BM25_K1: f64 = 1.4;
/// BM25+ length normalization parameter `b`.
const BM25_B: f64 = 0.65;
/// BM25+ lower-bound shift `delta`.
const BM25_DELTA: f64 = 0.5;
/// RRF smoothing constant `k`.
const RRF_K: f64 = 35.0;

/// Optional external dense vector embedder trait (e.g., 4-bit `Model2Vec`, `embeddinggemma`, BGE, `OpenAI`).
pub trait Embedder: Send + Sync {
    /// Embeds `text` into a dense float vector, or `None` if unavailable.
    fn embed(&self, text: &str) -> Option<Vec<f32>>;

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
#[derive(Debug, Clone)]
struct IndexedDoc {
    id: NodeId,
    weighted_len: f64,
    trigrams: BTreeMap<u32, f64>,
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
    /// Inclusive start offset into `postings[term]`.
    start: usize,
    /// Exclusive end offset into `postings[term]`.
    end: usize,
}

/// Cursor state over a single term's posting list during `Block-Max WAND` evaluation.
struct BmwTermCursor<'a> {
    postings: &'a [(usize, f64)],
    blocks: &'a [PostingBlock],
    idf: f64,
    q_boost: f64,
    max_upper: f64,
    pos: usize,
    blk_idx: usize,
}

impl BmwTermCursor<'_> {
    fn cur_doc(&self) -> usize {
        self.postings.get(self.pos).map_or(usize::MAX, |p| p.0)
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
        let rel = slice.partition_point(|&(d, _)| d < target_doc);
        self.pos = lo + rel;
        if self.pos >= blk.end {
            self.blk_idx += 1;
        }
    }
}

/// Zero-hash hot-path lexical & subword inverted index synchronized with [`HypergraphStore::revision`].
#[derive(Debug, Clone, Default)]
pub struct LexicalIndex {
    built_revision: u64,
    doc_count: usize,
    avg_doc_len: f64,
    /// Dense doc index lookup (`NodeId -> doc_idx`).
    id_to_idx: HashMap<NodeId, usize>,
    /// Contiguous per-document metadata.
    docs: Vec<IndexedDoc>,
    /// Inverted term postings using dense doc indices: `term -> Vec<(doc_idx, weighted_tf)>`.
    postings: HashMap<String, Vec<(usize, f64)>>,
    /// `Block-Max WAND` 64-doc block upper-bound summaries per term.
    block_max: HashMap<String, Vec<PostingBlock>>,
    /// Global per-term maximum BM25+ contribution across all blocks.
    term_max_score: HashMap<String, f64>,
    /// Inverted character-trigram postings using dense doc indices: `trigram -> Vec<(doc_idx, weight)>`.
    trigram_postings: HashMap<u32, Vec<(usize, f64)>>,
    /// Inverted trigger postings using dense doc indices: `token -> Vec<doc_idx>`.
    trigger_postings: HashMap<String, Vec<usize>>,
    /// Dense doc indices of nodes carrying external embeddings.
    dense_docs: Vec<usize>,
    // Pre-allocated O(touched) reusable scratchpad arrays (eliminates O(N) zeroing per query!).
    scratch_bm25: Vec<f64>,
    scratch_tri: Vec<f64>,
    scratch_trig: Vec<f64>,
    scratch_trig_hits: Vec<usize>,
    scratch_dense: Vec<f64>,
    scratch_rrf: Vec<f64>,
    scratch_touched: Vec<bool>,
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

    /// Rebuilds the index if the hypergraph has mutated since the last sync.
    pub fn sync(&mut self, store: &HypergraphStore) {
        if self.built_revision == store.revision() && self.doc_count == store.node_count() {
            return;
        }
        self.id_to_idx.clear();
        self.docs.clear();
        self.postings.clear();
        self.block_max.clear();
        self.term_max_score.clear();
        self.trigram_postings.clear();
        self.trigger_postings.clear();
        self.dense_docs.clear();
        self.doc_count = store.node_count();
        self.docs.reserve(self.doc_count);
        self.id_to_idx.reserve(self.doc_count);

        let mut total_len = 0.0;
        for node in store.nodes() {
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
            total_len += weighted_len;

            for (term, weight) in tf {
                self.postings
                    .entry(term)
                    .or_default()
                    .push((doc_idx, weight));
            }

            let trigrams = char_trigram_weights(&combined_text);
            for (&tg, &w) in &trigrams {
                self.trigram_postings
                    .entry(tg)
                    .or_default()
                    .push((doc_idx, w));
            }

            let mut trigger_tokens: Vec<String> =
                node.triggers.iter().flat_map(|t| tokenize(t)).collect();
            trigger_tokens.sort();
            trigger_tokens.dedup();
            let trigger_len = trigger_tokens.len();
            for tok in trigger_tokens {
                self.trigger_postings.entry(tok).or_default().push(doc_idx);
            }

            if node.embedding.is_some() {
                self.dense_docs.push(doc_idx);
            }

            self.docs.push(IndexedDoc {
                id: node.id,
                weighted_len,
                trigrams,
                trigger_len,
            });
        }

        self.avg_doc_len = if self.doc_count == 0 {
            1.0
        } else {
            (total_len / self.doc_count as f64).max(1.0)
        };
        // Precompute exact 64-doc `Block-Max WAND` upper bounds per term for dynamic pruning.
        let n_docs = self.doc_count as f64;
        for (term, list) in &self.postings {
            let df = list.len() as f64;
            let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15);
            let mut blocks = Vec::with_capacity(list.len().div_ceil(BMW_BLOCK_SIZE));
            let mut global_max = 0.0_f64;
            let mut start = 0_usize;
            while start < list.len() {
                let end = (start + BMW_BLOCK_SIZE).min(list.len());
                let mut blk_max = 0.0_f64;
                for &(doc_idx, tf) in &list[start..end] {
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
                    max_doc_idx: list[end - 1].0,
                    max_score: blk_max,
                    start,
                    end,
                });
                start = end;
            }
            self.term_max_score.insert(term.clone(), global_max);
            self.block_max.insert(term.clone(), blocks);
        }
        // Size reusable O(touched) query scratch buffers once per corpus mutation.
        self.scratch_bm25.clear();
        self.scratch_bm25.resize(self.doc_count, 0.0);
        self.scratch_tri.clear();
        self.scratch_tri.resize(self.doc_count, 0.0);
        self.scratch_trig.clear();
        self.scratch_trig.resize(self.doc_count, 0.0);
        self.scratch_trig_hits.clear();
        self.scratch_trig_hits.resize(self.doc_count, 0);
        self.scratch_dense.clear();
        self.scratch_dense.resize(self.doc_count, 0.0);
        self.scratch_rrf.clear();
        self.scratch_rrf.resize(self.doc_count, 0.0);
        self.scratch_touched.clear();
        self.scratch_touched.resize(self.doc_count, false);
        self.built_revision = store.revision();
    }

    /// Returns precomputed trigram vector for a node (used by submodular Facility Location packer).
    #[must_use]
    pub fn node_trigrams(&self, id: NodeId) -> Option<&BTreeMap<u32, f64>> {
        self.id_to_idx
            .get(&id)
            .and_then(|&idx| self.docs.get(idx))
            .map(|d| &d.trigrams)
    }

    /// Zero-allocation O(touched) hot-path scorer reusing pre-allocated scratch buffers.
    pub fn score_query_fast(
        &mut self,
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

        let mut touched: Vec<usize> = Vec::with_capacity(64);
        let mut bm25_touched: Vec<usize> = Vec::with_capacity(64);
        let mut term_hits: HashMap<usize, usize> = HashMap::with_capacity(64);
        let unique_q_terms = query_tf.len().max(1) as f64;

        // 1. Inverted BM25+ scoring with exact term-coverage counts.
        //    On large corpora (>= 2,048 docs, multi-term queries), dynamically engage score-exact
        //    64-doc `Block-Max WAND` pruning to skip non-competitive blocks in O(skipped << N)!
        if self.doc_count >= 2_048 && query_tf.len() >= 2 {
            let bmw_hits = self.bmw_top_k_indices(&query_tf, 160);
            for (doc_idx, score, hits) in bmw_hits {
                self.scratch_bm25[doc_idx] = score;
                bm25_touched.push(doc_idx);
                if !self.scratch_touched[doc_idx] {
                    self.scratch_touched[doc_idx] = true;
                    touched.push(doc_idx);
                }
                term_hits.insert(doc_idx, hits);
            }
        } else {
            for (term, q_count) in &query_tf {
                let Some(postings) = self.postings.get(term) else {
                    continue;
                };
                let df = postings.len() as f64;
                let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15);
                let q_boost = 1.0 + (q_count.saturating_sub(1) as f64 * 0.25);

                for &(doc_idx, tf) in postings {
                    let doc_len = self.docs[doc_idx].weighted_len;
                    let norm = 1.0 - BM25_B + BM25_B * (doc_len / self.avg_doc_len);
                    let tf_sat = ((tf * (BM25_K1 + 1.0)) / (tf + BM25_K1 * norm)) + BM25_DELTA;
                    if self.scratch_bm25[doc_idx] == 0.0 {
                        bm25_touched.push(doc_idx);
                        if !self.scratch_touched[doc_idx] {
                            self.scratch_touched[doc_idx] = true;
                            touched.push(doc_idx);
                        }
                    }
                    self.scratch_bm25[doc_idx] += idf * tf_sat * q_boost;
                    *term_hits.entry(doc_idx).or_insert(0) += 1;
                }
            }
        }

        // 2. Inverted sparse trigram dot-product with stop-trigram DF pruning.
        let q_trigrams = char_trigram_weights(&format!("{query} {}", query_tags.join(" ")));
        let max_tg_df = ((n_docs * 0.22) as usize).clamp(80, 350);
        let mut tri_touched: Vec<usize> = Vec::with_capacity(64);
        for (&tg, &qw) in &q_trigrams {
            if let Some(postings) = self.trigram_postings.get(&tg)
                && postings.len() <= max_tg_df
            {
                for &(doc_idx, dw) in postings {
                    if self.scratch_tri[doc_idx] == 0.0 {
                        tri_touched.push(doc_idx);
                    }
                    self.scratch_tri[doc_idx] += qw * dw;
                }
            }
        }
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

        // 3. Inverted trigger hits.
        let mut trig_touched = Vec::new();
        for (term, _) in &query_tf {
            if let Some(docs) = self.trigger_postings.get(term) {
                for &doc_idx in docs {
                    if self.scratch_trig_hits[doc_idx] == 0 {
                        trig_touched.push(doc_idx);
                    }
                    self.scratch_trig_hits[doc_idx] += 1;
                }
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
        let mut dense_touched = Vec::new();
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
            let cov = term_hits.get(&idx).copied().unwrap_or(0) as f64 / unique_q_terms;
            let tri = self.scratch_tri[idx].min(1.0);
            let den = self.scratch_dense[idx];
            let trig_hit = self.scratch_trig[idx];
            let rrf_n = self.scratch_rrf[idx] / max_rrf;

            // Clear scratch entries in O(touched) so next query starts cleanly with zero allocations!
            self.scratch_bm25[idx] = 0.0;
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
            scored_pairs.sort_by(|a, b| {
                b.1.fused
                    .total_cmp(&a.1.fused)
                    .then_with(|| self.docs[a.0].id.cmp(&self.docs[b.0].id))
            });
            scored_pairs.truncate(96);
        }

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

        // Flat array accumulators with touched-index tracking for O(touched) post-processing.
        let mut bm25_arr = vec![0.0_f64; n];
        let mut tri_arr = vec![0.0_f64; n];
        let mut trig_arr = vec![0.0_f64; n];
        let mut dense_arr = vec![0.0_f64; n];
        let mut touched_flag = vec![false; n];
        let mut touched: Vec<usize> = Vec::with_capacity(64);

        // 1. Inverted BM25+ scoring.
        let mut bm25_touched: Vec<usize> = Vec::with_capacity(64);
        for (term, q_count) in &query_tf {
            let Some(postings) = self.postings.get(term) else {
                continue;
            };
            let df = postings.len() as f64;
            let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15);
            let q_boost = 1.0 + (q_count.saturating_sub(1) as f64 * 0.25);

            for &(doc_idx, tf) in postings {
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

        // 2. Inverted sparse trigram dot-product with aggressive stop-trigram DF pruning!
        let q_trigrams = char_trigram_weights(&format!("{query} {}", query_tags.join(" ")));
        let max_tg_df = ((n_docs * 0.22) as usize).clamp(80, 350);
        let mut tri_touched: Vec<usize> = Vec::with_capacity(64);
        for (&tg, &qw) in &q_trigrams {
            if let Some(postings) = self.trigram_postings.get(&tg)
                && postings.len() <= max_tg_df
            {
                for &(doc_idx, dw) in postings {
                    if tri_arr[doc_idx] == 0.0 {
                        tri_touched.push(doc_idx);
                    }
                    tri_arr[doc_idx] += qw * dw;
                }
            }
        }
        // Filter weak trigram noise and mark survivors as touched.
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

        // 3. Inverted trigger hits.
        let mut trig_hits = vec![0_usize; n];
        let mut trig_touched = Vec::new();
        for (term, _) in &query_tf {
            if let Some(docs) = self.trigger_postings.get(term) {
                for &doc_idx in docs {
                    if trig_hits[doc_idx] == 0 {
                        trig_touched.push(doc_idx);
                    }
                    trig_hits[doc_idx] += 1;
                }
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

        // 4. Optional external dense vector cosine.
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

        // Compute RRF ranks using flat arrays (zero HashMaps!).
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

        // Keep top-96 lexical/subword seeds so downstream cognitive scoring stays O(1) even on huge corpora!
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
            scored_pairs.sort_by(|a, b| {
                b.1.fused
                    .total_cmp(&a.1.fused)
                    .then_with(|| self.docs[a.0].id.cmp(&self.docs[b.0].id))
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
    ///
    /// Dynamically skips entire 64-document posting blocks whose exact upper-bound BM25+ sum
    /// cannot beat the current `k`-th best score threshold, matching exhaustive BM25+ rankings
    /// identically while avoiding unnecessary posting scans on large corpora.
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
            if let (Some(postings), Some(blocks), Some(&gmax)) = (
                self.postings.get(term),
                self.block_max.get(term),
                self.term_max_score.get(term),
            ) && !postings.is_empty()
            {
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
        if cursors.is_empty() {
            return (Vec::new(), 0);
        }

        let mut top: Vec<(usize, f64)> = Vec::with_capacity(top_k + 1);
        let mut threshold = 0.0_f64;
        let mut blocks_skipped = 0_usize;

        loop {
            cursors.sort_by_key(BmwTermCursor::cur_doc);
            if cursors[0].cur_doc() == usize::MAX {
                break;
            }
            // Find pivot term where cumulative global upper bound exceeds current threshold.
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

            // Block-Max refinement: verify tight block-level upper bound at `pivot_doc`.
            let mut blk_ub = 0.0_f64;
            let mut min_blk_end = usize::MAX;
            for c in &mut cursors {
                if c.cur_doc() > pivot_doc {
                    break;
                }
                // Peek block containing `pivot_doc` without losing exact evaluation.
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
                // Entire block window up to `min_blk_end` cannot enter top-k — skip forward!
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
                // Evaluate exact BM25+ score for `pivot_doc`.
                let mut score = 0.0_f64;
                for c in &mut cursors {
                    if c.cur_doc() == pivot_doc {
                        let tf = c.postings[c.pos].1;
                        let doc_len = self.docs[pivot_doc].weighted_len;
                        let norm = 1.0 - BM25_B + BM25_B * (doc_len / self.avg_doc_len);
                        let tf_sat = ((tf * (BM25_K1 + 1.0)) / (tf + BM25_K1 * norm)) + BM25_DELTA;
                        score += c.idf * tf_sat * c.q_boost;
                        c.pos += 1;
                        while c.blk_idx < c.blocks.len() && c.pos >= c.blocks[c.blk_idx].end {
                            c.blk_idx += 1;
                        }
                    } else if c.cur_doc() > pivot_doc {
                        break;
                    }
                }
                if score > threshold || top.len() < top_k {
                    top.push((pivot_doc, score));
                    top.sort_by(|a, b| {
                        b.1.total_cmp(&a.1)
                            .then_with(|| self.docs[a.0].id.cmp(&self.docs[b.0].id))
                    });
                    if top.len() > top_k {
                        top.truncate(top_k);
                    }
                    if top.len() == top_k {
                        threshold = top[top_k - 1].1;
                    }
                }
            } else {
                // Advance leading cursor directly to `pivot_doc` (skipping intervening blocks!).
                cursors[0].advance_to(pivot_doc, &mut blocks_skipped);
            }
        }

        let results = top
            .into_iter()
            .map(|(idx, sc)| (self.docs[idx].id, sc))
            .collect();
        (results, blocks_skipped)
    }

    /// Score-exact `Block-Max WAND` internal hot path returning `(doc_idx, bm25_score, matched_terms)`.
    fn bmw_top_k_indices(
        &self,
        query_tf: &[(String, usize)],
        top_k: usize,
    ) -> Vec<(usize, f64, usize)> {
        let n_docs = self.docs.len() as f64;
        let mut cursors: Vec<BmwTermCursor<'_>> = Vec::with_capacity(query_tf.len());
        for (term, q_count) in query_tf {
            if let (Some(postings), Some(blocks), Some(&gmax)) = (
                self.postings.get(term),
                self.block_max.get(term),
                self.term_max_score.get(term),
            ) && !postings.is_empty()
            {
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

        let mut top: Vec<(usize, f64, usize)> = Vec::with_capacity(top_k + 1);
        let mut threshold = 0.0_f64;
        let mut blocks_skipped = 0_usize;

        loop {
            cursors.sort_by_key(BmwTermCursor::cur_doc);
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
                for c in &mut cursors {
                    if c.cur_doc() == pivot_doc {
                        let tf = c.postings[c.pos].1;
                        let doc_len = self.docs[pivot_doc].weighted_len;
                        let norm = 1.0 - BM25_B + BM25_B * (doc_len / self.avg_doc_len);
                        let tf_sat = ((tf * (BM25_K1 + 1.0)) / (tf + BM25_K1 * norm)) + BM25_DELTA;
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
                if score > threshold || top.len() < top_k {
                    top.push((pivot_doc, score, matched));
                    top.sort_by(|a, b| {
                        b.1.total_cmp(&a.1)
                            .then_with(|| self.docs[a.0].id.cmp(&self.docs[b.0].id))
                    });
                    if top.len() > top_k {
                        top.truncate(top_k);
                    }
                    if top.len() == top_k {
                        threshold = top[top_k - 1].1;
                    }
                }
            } else {
                cursors[0].advance_to(pivot_doc, &mut blocks_skipped);
            }
        }
        top
    }
}

fn add_rrf_ranks(
    indices: &mut [usize],
    scores: &[f64],
    weight: f64,
    rrf_arr: &mut [f64],
    docs: &[IndexedDoc],
) {
    indices.sort_by(|&a, &b| {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| docs[a].id.cmp(&docs[b].id))
    });
    for (rank, &idx) in indices.iter().enumerate() {
        rrf_arr[idx] += weight / (RRF_K + (rank + 1) as f64);
    }
}

fn accumulate_field(tf: &mut HashMap<String, f64>, text: &str, field_weight: f64) {
    for tok in tokenize(text) {
        *tf.entry(tok).or_insert(0.0) += field_weight;
    }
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
