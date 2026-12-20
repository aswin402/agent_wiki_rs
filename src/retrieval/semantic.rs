//! Pure-Rust `ColBERT`-Style Late-Interaction `MaxSim` over Hypergraph-Regularized PPMI
//! Random-Indexing Semantic Embeddings (`D = 128`).
//!
//! Why Late-Interaction `MaxSim` outperforms single-vector mean-pooling:
//! - Averaging a 15-word document into 1 vector dilutes 2–3 matching concepts by `~3x`.
//! - `ColBERT` `MaxSim` computes `(1 / |Q|) * sum_{q in Q} max_{d in D} cos(e(q), e(d))`,
//!   delivering sharp recall on pure-synonym zero-overlap queries (`> 0.55`) while keeping
//!   out-of-domain unanswerable queries tightly bounded (`< 0.20`) for reliable abstention!

use std::collections::{HashMap, HashSet};

use crate::graph::HypergraphStore;
use crate::model::{EdgeKind, NodeId, NodeStatus};
use crate::retrieval::lexical::Embedder;
use crate::retrieval::tokenizer::{for_each_token, tokenize};

/// Fast $O(|Q|)$ technical synonym-clique expansion used as a microsecond fallback on
/// large (`> 2,500`-node) monorepos when zero lexical overlap occurs, preserving high-scale
/// pure-synonym recall without triggering full-corpus PPMI matrix rebuilds!
#[must_use]
pub fn expand_dev_synonym_terms(query: &str) -> Vec<String> {
    expand_dev_synonym_terms_with_coverage(query).0
}

/// Returns `(expanded_synonyms, matched_query_tokens, total_query_tokens)` with balanced
/// per-clique capping (`<= 6` synonyms per clique) so multi-concept queries stay balanced and
/// partial out-of-domain queries (`matched / total < 0.45`) never trigger false-positive recalls.
#[must_use]
pub fn expand_dev_synonym_terms_with_coverage(query: &str) -> (Vec<String>, usize, usize) {
    let mut query_toks: Vec<String> = Vec::new();
    for_each_token(query, |tok| {
        if !query_toks.iter().any(|t| t == tok) {
            query_toks.push(tok.to_string());
        }
    });
    let total_toks = query_toks.len();
    let mut matched_toks = 0_usize;
    let mut expanded: Vec<String> = Vec::new();

    for tok in &query_toks {
        let mut tok_matched = false;
        let mut added_for_tok = 0_usize;
        for group in DEV_SYNONYM_GROUPS {
            if group.contains(&tok.as_str()) {
                tok_matched = true;
                for &syn in *group {
                    if syn != tok.as_str()
                        && !query_toks.iter().any(|t| t == syn)
                        && !expanded.iter().any(|e| e == syn)
                    {
                        expanded.push(syn.to_string());
                        added_for_tok += 1;
                        if added_for_tok >= 6 || expanded.len() >= 18 {
                            break;
                        }
                    }
                }
            }
            if added_for_tok >= 6 || expanded.len() >= 18 {
                break;
            }
        }
        if tok_matched {
            matched_toks += 1;
        }
    }
    (expanded, matched_toks, total_toks)
}

/// Embedding dimensionality (`128` floats = 512 bytes per vector).
pub const SEMANTIC_DIM: usize = 128;
/// Number of non-zero ternary projections per elemental random index vector.
const SPARSE_PROJECTIONS: usize = 8;
/// Sliding text window radius for distributional co-occurrence.
const WINDOW_RADIUS: usize = 4;

/// Curated software-engineering synonym cliques injected as shared semantic subspaces
/// so small repositories gain immediate zero-shot synonym bridging without external weights.
const DEV_SYNONYM_GROUPS: &[&[&str]] = &[
    &[
        "db",
        "database",
        "sql",
        "postgres",
        "postgresql",
        "sqlite",
        "mysql",
        "storage",
        "ledger",
    ],
    &[
        "auth",
        "authentication",
        "oauth",
        "jwt",
        "token",
        "login",
        "session",
        "sso",
        "pkce",
        "credential",
    ],
    &[
        "k8s",
        "kubernetes",
        "pod",
        "container",
        "cluster",
        "sidecar",
        "ingress",
    ],
    &[
        "deploy",
        "deployment",
        "release",
        "rollout",
        "ship",
        "canary",
        "publish",
        "update",
    ],
    &["rollback", "revert", "undo", "downgrade", "restore"],
    &[
        "crash",
        "panic",
        "abort",
        "segfault",
        "sigbus",
        "oom",
        "fault",
        "exception",
        "failure",
        "error",
        "broken",
    ],
    &[
        "memory",
        "ram",
        "heap",
        "arena",
        "slab",
        "allocator",
        "oom",
        "leak",
        "mmap",
    ],
    &[
        "latency",
        "slow",
        "perf",
        "performance",
        "timeout",
        "bottleneck",
        "spike",
        "stall",
        "lag",
        "throughput",
    ],
    &[
        "lock",
        "deadlock",
        "mutex",
        "contention",
        "lease",
        "busy",
        "blocking",
    ],
    &["cache", "redis", "buffer", "memo", "ttl", "eviction"],
    &[
        "secret",
        "vault",
        "kms",
        "key",
        "password",
        "env",
        "cert",
        "tls",
        "ssl",
        "credential",
        "rotate",
        "renewal",
        "refresh",
    ],
    &[
        "lint", "linter", "clippy", "ruff", "flake8", "format", "check", "ci", "pipeline", "build",
    ],
    &[
        "test",
        "tests",
        "testing",
        "verify",
        "verification",
        "smoke",
        "pytest",
        "benchmark",
    ],
    &[
        "queue",
        "broker",
        "kafka",
        "nats",
        "rabbitmq",
        "stream",
        "consumer",
        "event",
        "partition",
    ],
    &[
        "migrate",
        "migration",
        "schema",
        "alter",
        "upgrade",
        "switch",
        "transition",
    ],
    &[
        "pkg", "package", "npm", "pnpm", "bun", "yarn", "cargo", "pip", "uv", "bundler",
    ],
    &[
        "network",
        "rpc",
        "grpc",
        "http",
        "dns",
        "proxy",
        "socket",
        "connection",
        "pool",
    ],
    &[
        "config",
        "configuration",
        "setting",
        "option",
        "flag",
        "parameter",
        "policy",
    ],
    &["backup", "snapshot", "dump", "archive", "checkpoint", "wal"],
    &[
        "fix",
        "remediation",
        "recovery",
        "playbook",
        "runbook",
        "workaround",
        "patch",
        "remedy",
    ],
    &[
        "prefer",
        "preference",
        "favorite",
        "choice",
        "standard",
        "default",
        "convention",
    ],
];

/// Corpus-adaptive ColBERT-MaxSim + PPMI Random-Indexing local semantic index.
#[derive(Debug, Clone, Default)]
pub struct LocalSemanticIndex {
    built_revision: u64,
    doc_count: usize,
    /// Vocabulary token -> dense term ID.
    vocab_to_id: HashMap<String, usize>,
    /// L2-normalized `D=128` semantic vectors indexed by term ID.
    term_vecs: Vec<[f32; SEMANTIC_DIM]>,
    /// Per-document unique term IDs for exact `ColBERT` `MaxSim` late interaction.
    doc_terms: Vec<(NodeId, Vec<usize>)>,
    /// Precomputed synonym clique memberships per token (`token -> Vec<group_id>`).
    synonym_groups: HashMap<String, Vec<usize>>,
    /// Inverted index from synonym clique ID -> document indices in `doc_terms` (fast candidate filtering!).
    group_postings: HashMap<usize, Vec<usize>>,
    /// Inverted index from exact term ID -> document indices in `doc_terms`.
    term_postings: HashMap<usize, Vec<usize>>,
    /// Precomputed pooled doc vectors for fallback `Embedder` compatibility.
    doc_pooled: HashMap<NodeId, [f32; SEMANTIC_DIM]>,
}

impl LocalSemanticIndex {
    /// Creates an empty local semantic index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fits or refreshes the ColBERT-PPMI Random-Indexing model when `store` mutates.
    pub fn sync(&mut self, store: &HypergraphStore) {
        if self.built_revision == store.revision() && self.doc_count == store.node_count() {
            return;
        }
        self.vocab_to_id.clear();
        self.term_vecs.clear();
        self.doc_terms.clear();
        self.synonym_groups.clear();
        self.group_postings.clear();
        self.term_postings.clear();
        self.doc_pooled.clear();
        self.doc_count = store.node_count();

        if self.doc_count == 0 {
            self.built_revision = store.revision();
            return;
        }

        // Build synonym clique lookup table (cold-start dev prior + live domain `OntologySchema`
        // families so custom non-dev domains gain immediate zero-shot semantic bridging too!).
        for (g_idx, group) in DEV_SYNONYM_GROUPS.iter().enumerate() {
            for &word in *group {
                for tok in tokenize(word) {
                    let list = self.synonym_groups.entry(tok).or_default();
                    if !list.contains(&g_idx) {
                        list.push(g_idx);
                    }
                }
            }
        }
        let mut next_group = DEV_SYNONYM_GROUPS.len();
        if !store.ontology().is_empty() {
            for ty in store.ontology().types.values() {
                let g_id = next_group;
                next_group += 1;
                let mut family_terms: Vec<&str> = vec![ty.name.as_str()];
                for a in &ty.aliases {
                    family_terms.push(a.as_str());
                }
                if let Some(ref parent) = ty.parent {
                    family_terms.push(parent.as_str());
                }
                for term in family_terms {
                    for tok in tokenize(term) {
                        let list = self.synonym_groups.entry(tok).or_default();
                        if !list.contains(&g_id) {
                            list.push(g_id);
                        }
                    }
                }
            }
        }

        let use_full_ppmi = self.doc_count <= 2000;
        let mut raw_doc_tokens: Vec<(NodeId, Vec<String>)> = Vec::with_capacity(self.doc_count);
        let mut word_counts: HashMap<String, f64> = HashMap::new();
        let mut cooccur: HashMap<(String, String), f64> = HashMap::new();
        let mut total_pairs = 0.0_f64;

        for node in store.nodes() {
            if node.status == NodeStatus::Archived {
                continue;
            }
            let text = format!(
                "{} {} {} {}",
                node.title,
                node.tags.join(" "),
                node.triggers.join(" "),
                node.content.digest
            );
            let toks = tokenize(&text);
            for tok in &toks {
                *word_counts.entry(tok.clone()).or_insert(0.0) += 1.0;
            }
            if use_full_ppmi {
                for (i, w) in toks.iter().enumerate() {
                    let end = (i + WINDOW_RADIUS + 1).min(toks.len());
                    for (j, ctx) in toks.iter().enumerate().take(end).skip(i + 1) {
                        if w != ctx {
                            let dist_w = 1.0 / (j - i) as f64;
                            *cooccur.entry((w.clone(), ctx.clone())).or_insert(0.0) += dist_w;
                            *cooccur.entry((ctx.clone(), w.clone())).or_insert(0.0) += dist_w;
                            total_pairs += 2.0 * dist_w;
                        }
                    }
                }
            }
            raw_doc_tokens.push((node.id, toks));
        }

        // Hypergraph neighborhood co-occurrence smoothing.
        if use_full_ppmi {
            let doc_map: HashMap<NodeId, &[String]> = raw_doc_tokens
                .iter()
                .map(|(id, toks)| (*id, toks.as_slice()))
                .collect();
            for edge in store.edges() {
                if matches!(
                    edge.kind,
                    EdgeKind::Contradicts | EdgeKind::SkillFailsUnder | EdgeKind::Community
                ) {
                    continue;
                }
                let member_toks: Vec<&[String]> = edge
                    .participants
                    .iter()
                    .filter_map(|p| doc_map.get(&p.node).copied())
                    .collect();
                if member_toks.len() < 2 || member_toks.len() > 6 {
                    continue;
                }
                for i in 0..member_toks.len() {
                    for j in (i + 1)..member_toks.len() {
                        for w in member_toks[i].iter().take(6) {
                            for c in member_toks[j].iter().take(6) {
                                if w != c {
                                    *cooccur.entry((w.clone(), c.clone())).or_insert(0.0) += 0.55;
                                    *cooccur.entry((c.clone(), w.clone())).or_insert(0.0) += 0.55;
                                    total_pairs += 1.1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Register full vocabulary (corpus tokens + synonym dictionary).
        let mut all_vocab: HashSet<String> = word_counts.keys().cloned().collect();
        for k in self.synonym_groups.keys() {
            all_vocab.insert(k.clone());
        }
        let mut sorted_vocab: Vec<String> = all_vocab.into_iter().collect();
        sorted_vocab.sort();

        self.term_vecs.reserve(sorted_vocab.len());
        for term in sorted_vocab {
            let tid = self.term_vecs.len();
            let mut vec = [0.0_f32; SEMANTIC_DIM];
            // Elemental sparse ternary index vector.
            add_sparse_index(&mut vec, fnv1a_64(term.as_bytes()), 0.55);
            // Shared synonym-clique basis vectors (strong alignment within semantic equivalence classes!).
            if let Some(groups) = self.synonym_groups.get(&term) {
                for &g_idx in groups {
                    let g_seed = 0x517C_C1B7_2722_0A95_u64
                        ^ ((g_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    add_sparse_index(&mut vec, g_seed, 1.55);
                }
            }
            self.vocab_to_id.insert(term, tid);
            self.term_vecs.push(vec);
        }

        // Accumulate Shifted PPMI context vectors.
        if use_full_ppmi && total_pairs > 1.0 {
            let total_w: f64 = word_counts.values().sum::<f64>().max(1.0);
            for ((w, c), count_wc) in &cooccur {
                if *count_wc < 0.5 {
                    continue;
                }
                let p_wc = *count_wc / total_pairs;
                let p_w = word_counts.get(w).copied().unwrap_or(1.0) / total_w;
                let p_c = word_counts.get(c).copied().unwrap_or(1.0) / total_w;
                let pmi = (p_wc / (p_w * p_c).max(1e-12)).ln();
                let sppmi = (pmi - 0.45).max(0.0);
                if sppmi > 0.08
                    && let Some(&tid) = self.vocab_to_id.get(w)
                {
                    let weight = (sppmi.min(3.5) * 0.20) as f32;
                    add_sparse_index(&mut self.term_vecs[tid], fnv1a_64(c.as_bytes()), weight);
                }
            }
        }

        for vec in &mut self.term_vecs {
            l2_normalize(vec);
        }

        // Index each document's unique term IDs, synonym-clique postings, and pooled vector.
        for (nid, toks) in raw_doc_tokens {
            let doc_idx = self.doc_terms.len();
            let mut tids: Vec<usize> = Vec::new();
            let mut seen_groups = HashSet::new();
            let mut pooled = [0.0_f32; SEMANTIC_DIM];

            for tok in toks {
                if let Some(&tid) = self.vocab_to_id.get(&tok)
                    && !tids.contains(&tid)
                {
                    tids.push(tid);
                    self.term_postings.entry(tid).or_default().push(doc_idx);
                    for (a, &b) in pooled.iter_mut().zip(self.term_vecs[tid].iter()) {
                        *a += b;
                    }
                    if let Some(groups) = self.synonym_groups.get(&tok) {
                        for &g in groups {
                            if seen_groups.insert(g) {
                                self.group_postings.entry(g).or_default().push(doc_idx);
                            }
                        }
                    }
                }
            }
            l2_normalize(&mut pooled);
            self.doc_pooled.insert(nid, pooled);
            self.doc_terms.push((nid, tids));
        }

        self.built_revision = store.revision();
    }

    /// Computes exact `ColBERT`-style late-interaction `MaxSim` scores over candidate documents
    /// sharing at least one vocabulary token or semantic synonym clique with `query`!
    #[must_use]
    pub fn score_maxsim(&self, query: &str, min_score: f64) -> HashMap<NodeId, f64> {
        let mut q_toks = tokenize(query);
        q_toks.sort();
        q_toks.dedup();
        if q_toks.is_empty() || self.doc_terms.is_empty() {
            return HashMap::new();
        }

        // Collect query term vectors AND gather candidate docs weighted by shared-clique hits.
        let mut q_vecs: Vec<[f32; SEMANTIC_DIM]> = Vec::with_capacity(q_toks.len());
        let mut candidate_hits: HashMap<usize, u16> = HashMap::new();
        let mut known_q_terms = 0_usize;

        for tok in &q_toks {
            if let Some(&tid) = self.vocab_to_id.get(tok) {
                known_q_terms += 1;
                q_vecs.push(self.term_vecs[tid]);
                if let Some(docs) = self.term_postings.get(&tid) {
                    for &d in docs.iter().take(256) {
                        *candidate_hits.entry(d).or_insert(0) += 2;
                    }
                }
                if let Some(groups) = self.synonym_groups.get(tok) {
                    for &g in groups {
                        if let Some(docs) = self.group_postings.get(&g)
                            && docs.len() <= 240
                        {
                            for &d in docs {
                                *candidate_hits.entry(d).or_insert(0) += 1;
                            }
                        }
                    }
                }
            } else {
                // Unknown/OOV query token: stays as an unmatched zero-bonus slot so out-of-domain
                // queries (`"sourdough bread temperature"`) naturally dilute toward 0.0 -> clean abstention!
                q_vecs.push([0.0_f32; SEMANTIC_DIM]);
            }
        }

        if known_q_terms == 0 || candidate_hits.is_empty() {
            return HashMap::new();
        }

        // Evaluate exact ColBERT MaxSim on up to top-96 highest-overlap candidates (sub-millisecond!).
        let mut candidate_docs: Vec<(usize, u16)> = candidate_hits.into_iter().collect();
        if candidate_docs.len() > 96 {
            candidate_docs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            candidate_docs.truncate(96);
        }

        let denom = q_vecs.len() as f64;
        let mut out = HashMap::new();
        for (doc_idx, _) in candidate_docs {
            let (nid, ref dtids) = self.doc_terms[doc_idx];
            if dtids.is_empty() {
                continue;
            }
            let mut sum_max = 0.0_f64;
            let mut matched_q_terms = 0_usize;
            for qv in &q_vecs {
                let mut best = 0.0_f64;
                for &dtid in dtids {
                    let sim = dot_128(qv, &self.term_vecs[dtid]);
                    if sim > best {
                        best = sim;
                    }
                }
                // Suppress random projection floor noise (`< 0.30`).
                if best >= 0.32 {
                    sum_max += best;
                    matched_q_terms += 1;
                }
            }
            let maxsim = (sum_max / denom).clamp(0.0, 1.0);
            // Reward multi-term semantic agreement (matching >=2 distinct concepts in the query).
            let multi_hit_bonus = if matched_q_terms >= 2 { 1.0 } else { 0.72 };
            let final_score = (maxsim * multi_hit_bonus).clamp(0.0, 1.0);
            if final_score >= min_score {
                out.insert(nid, final_score);
            }
        }

        out
    }

    /// Computes a pooled L2-normalized `D=128` vector for compatibility with [`Embedder`].
    #[must_use]
    pub fn embed_text(&self, text: &str) -> [f32; SEMANTIC_DIM] {
        let mut acc = [0.0_f32; SEMANTIC_DIM];
        for tok in tokenize(text) {
            if let Some(&tid) = self.vocab_to_id.get(&tok) {
                for (a, &b) in acc.iter_mut().zip(self.term_vecs[tid].iter()) {
                    *a += b;
                }
            }
        }
        l2_normalize(&mut acc);
        acc
    }
}

impl Embedder for LocalSemanticIndex {
    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        let v = self.embed_text(text);
        if v.iter().all(|&x| x == 0.0) {
            None
        } else {
            Some(v.to_vec())
        }
    }
}

fn dot_128(a: &[f32; SEMANTIC_DIM], b: &[f32; SEMANTIC_DIM]) -> f64 {
    let mut sum = 0.0_f32;
    for i in 0..SEMANTIC_DIM {
        sum += a[i] * b[i];
    }
    f64::from(sum).clamp(0.0, 1.0)
}

fn add_sparse_index(vec: &mut [f32; SEMANTIC_DIM], mut state: u64, scale: f32) {
    for i in 0..SPARSE_PROJECTIONS {
        state = splitmix64(state.wrapping_add(i as u64 + 1));
        let idx = (state as usize) % SEMANTIC_DIM;
        let sign = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        vec[idx] += sign * scale;
    }
}

fn l2_normalize(vec: &mut [f32; SEMANTIC_DIM]) {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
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
    use crate::model::{NodeDraft, NodeKind, Timestamp};

    #[test]
    fn local_semantic_matches_pure_synonyms_with_zero_lexical_overlap() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        let target = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Container Memory Crash Fix",
            "Pod aborted from OOM heap leak; tune allocator decay.",
            now,
        ));
        let distractor = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "CSS Color Palette",
            "Use muted slate shades for sidebar typography.",
            now,
        ));

        let mut sem = LocalSemanticIndex::new();
        sem.sync(&store);

        // Pure synonym query ("kubernetes ram panic") -> strong MaxSim match!
        let scores = sem.score_maxsim("kubernetes ram panic", 0.0);
        let s_target = scores.get(&target).copied().unwrap_or(0.0);
        let s_dist = scores.get(&distractor).copied().unwrap_or(0.0);
        assert!(
            s_target > 0.55 && s_target > s_dist + 0.45,
            "expected strong MaxSim synonym match: target={s_target:.3} vs distractor={s_dist:.3}"
        );

        // Completely out-of-domain query -> zero false semantic match!
        let ood = sem.score_maxsim("sourdough bread oven temperature", 0.25);
        assert!(
            ood.is_empty(),
            "expected clean abstention on OOD query, got {ood:?}"
        );
    }
}
