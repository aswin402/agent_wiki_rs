//! `Memorilla`-Inspired Query-Conditioned Fixed-$K$ Orthogonal Semantic Bottleneck
//! (`snap-stanford/memorilla`, `arXiv:2610.21375`, 100% pure-`std` safe Rust).
//!
//! While the original `PyTorch` `Memorilla` model projects a frozen embedding store into 16
//! continuous soft-token vectors inside an open-weight decoder, black-box API LLMs and standard
//! text harnesses accept text context. This module brings `Memorilla`'s core **2-stage
//! query-conditioned cross-attention bottleneck** to pure-`std` Rust:
//! 1. **Stage 1 — Query-Conditioned Multi-Facet & Bridge Slot Seeding:** Seeds slot `0` with the
//!    query vector and iteratively derives subsequent probes via **Modified Gram–Schmidt
//!    orthogonalization** against already-covered slot vectors plus **1-hop hypergraph bridge
//!    centroids** from prior attended peaks.
//! 2. **Stage 2 — Corpus-Wide Softmax Cross-Attention & Distillation:** Each slot attends across
//!    the full eligible corpus (respecting RBAC, TTL, soft-forget, and project scope) via
//!    temperature-scaled softmax attention $\alpha_{s,i} = \text{softmax}(z_{s,i}/\tau)$, emitting
//!    at most $K$ (`8..=16`) single-line evidence slots with `[N<id>]` provenance tags — pulling in
//!    zero-keyword-overlap multi-hop bridge facts in a tiny fixed token budget!
//!
//! Also provides [`export_memorilla_corpus_jsonl`] to export active node embeddings and optional
//! `FactKG`-style `(query, expected_answer, supporting_node_ids)` verification triples in JSONL for
//! interoperability with external `Memorilla` continuous-memory pipelines.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::node::estimate_tokens;
use crate::model::{EdgeKind, NodeId, NodeKind, NodeStatus, Timestamp};
use crate::retrieval::tokenizer::tokenize;
use crate::retrieval::vector_index::local_dense_embed;

/// Fixed pure-`std` embedding dimension used for Memorilla slot cross-attention.
pub const MEMORILLA_EMBED_DIM: usize = 96;

/// Configuration for [`compress_to_semantic_slots`].
#[derive(Debug, Clone)]
pub struct MemorillaConfig {
    /// Target fixed number of orthogonal semantic slots `K` (default `12`, clamped `2..=32`).
    pub num_slots: usize,
    /// Softmax cross-attention temperature $\tau$ (default `0.18`).
    pub temperature: f64,
    /// Modified Gram–Schmidt orthogonalization strength $\alpha \in [0.0, 1.0]$ (default `0.88`).
    pub orthogonal_strength: f64,
    /// Maximum characters per distilled single-line slot summary (default `180`).
    pub max_slot_chars: usize,
    /// Maximum supporting evidence nodes cited per slot (default `2`).
    pub max_evidence_nodes_per_slot: usize,
    /// Optional project scope filter.
    pub project_scope: Option<String>,
    /// Optional RBAC requesting agent ID.
    pub agent_id: Option<String>,
}

impl Default for MemorillaConfig {
    fn default() -> Self {
        Self {
            num_slots: 12,
            temperature: 0.18,
            orthogonal_strength: 0.88,
            max_slot_chars: 180,
            max_evidence_nodes_per_slot: 2,
            project_scope: None,
            agent_id: None,
        }
    }
}

/// Single distilled orthogonal semantic memory slot.
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticSlot {
    /// Zero-based slot index `0..K`.
    pub slot_index: usize,
    /// Algorithmic slot role (`"primary_anchor"`, `"bridge_hop"`, `"facet_residual"`).
    pub role_hint: String,
    /// Shannon entropy of the softmax cross-attention distribution over candidate nodes.
    pub attention_entropy: f64,
    /// Peak softmax attention weight on the winning node.
    pub peak_attention: f64,
    /// Primary and secondary supporting hypergraph node IDs.
    pub supporting_nodes: Vec<NodeId>,
    /// `true` when this slot surfaced a multi-hop hypergraph bridge node with low direct lexical overlap.
    pub is_bridge_hop: bool,
    /// Crisp single-line distilled evidence brief.
    pub summary_line: String,
}

impl SemanticSlot {
    /// Serializes this slot to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("slot_index", JsonValue::Number(self.slot_index as f64)),
            ("role_hint", JsonValue::String(self.role_hint.clone())),
            (
                "attention_entropy",
                JsonValue::Number(self.attention_entropy),
            ),
            ("peak_attention", JsonValue::Number(self.peak_attention)),
            (
                "supporting_nodes",
                JsonValue::Array(
                    self.supporting_nodes
                        .iter()
                        .map(|id| JsonValue::Number(id.raw() as f64))
                        .collect(),
                ),
            ),
            ("is_bridge_hop", JsonValue::Bool(self.is_bridge_hop)),
            ("summary_line", JsonValue::String(self.summary_line.clone())),
        ])
    }
}

/// Complete fixed-budget semantic bottleneck packet produced by [`compress_to_semantic_slots`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemorillaSlotPacket {
    /// Original query that conditioned all `K` slots.
    pub query: String,
    /// Extracted orthogonal semantic slots (`len <= cfg.num_slots`).
    pub slots: Vec<SemanticSlot>,
    /// Compact fixed-budget prompt block ready for direct LLM injection.
    pub rendered_prompt: String,
    /// Total eligible corpus L2 tokens scanned.
    pub raw_corpus_tokens: usize,
    /// Total L2 tokens of an equivalent raw top-`K` full-body chunk dump.
    pub raw_topk_tokens: usize,
    /// Estimated token cost of [`Self::rendered_prompt`].
    pub compressed_tokens: usize,
    /// Compression ratio `raw_topk_tokens / compressed_tokens` (values `> 1.0` save tokens).
    pub compression_ratio: f64,
    /// Number of unique hypergraph nodes covered across all slots.
    pub unique_nodes_covered: usize,
    /// Number of slots that bridged multi-hop graph facts with low/zero direct query keyword overlap.
    pub multi_hop_bridge_slots: usize,
}

impl MemorillaSlotPacket {
    /// Serializes this packet to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("query", JsonValue::String(self.query.clone())),
            (
                "slots",
                JsonValue::Array(self.slots.iter().map(SemanticSlot::to_json).collect()),
            ),
            (
                "rendered_prompt",
                JsonValue::String(self.rendered_prompt.clone()),
            ),
            (
                "raw_corpus_tokens",
                JsonValue::Number(self.raw_corpus_tokens as f64),
            ),
            (
                "raw_topk_tokens",
                JsonValue::Number(self.raw_topk_tokens as f64),
            ),
            (
                "compressed_tokens",
                JsonValue::Number(self.compressed_tokens as f64),
            ),
            (
                "compression_ratio",
                JsonValue::Number(self.compression_ratio),
            ),
            (
                "unique_nodes_covered",
                JsonValue::Number(self.unique_nodes_covered as f64),
            ),
            (
                "multi_hop_bridge_slots",
                JsonValue::Number(self.multi_hop_bridge_slots as f64),
            ),
        ])
    }
}

/// Optional `FactKG`-style verification triple bundled into [`export_memorilla_corpus_jsonl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorillaVerificationSample {
    /// Verification or multi-hop query.
    pub query: String,
    /// Ground-truth verified answer or verdict.
    pub expected_answer: String,
    /// Supporting hypergraph node IDs.
    pub supporting_nodes: Vec<NodeId>,
}

/// Summary report returned by [`export_memorilla_corpus_jsonl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorillaExportReport {
    /// Number of active node embedding records exported.
    pub node_records: usize,
    /// Number of verification triple records exported.
    pub verification_records: usize,
    /// Embedding vector dimension.
    pub embedding_dim: usize,
    /// Complete deterministic JSONL payload.
    pub jsonl: String,
}

struct CorpusItem {
    id: NodeId,
    vec: Vec<f64>,
    tokens: BTreeSet<String>,
    l2_tokens: usize,
    belief: f64,
}

/// Runs the 2-stage query-conditioned $K$-slot orthogonal cross-attention bottleneck over `store`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn compress_to_semantic_slots(
    store: &HypergraphStore,
    query: &str,
    now: Timestamp,
    cfg: &MemorillaConfig,
) -> MemorillaSlotPacket {
    let k_slots = cfg.num_slots.clamp(2, 32);
    let temp = cfg.temperature.clamp(0.05, 1.0);
    let ortho = cfg.orthogonal_strength.clamp(0.0, 1.0);
    let max_chars = cfg.max_slot_chars.clamp(48, 512);
    let max_ev = cfg.max_evidence_nodes_per_slot.clamp(1, 4);

    let q_trimmed = query.trim();
    if q_trimmed.is_empty() {
        return empty_packet(q_trimmed);
    }

    // 1. Collect all eligible active nodes respecting RBAC, TTL, soft-forget, and project scope.
    let mut items: Vec<CorpusItem> = Vec::new();
    let mut raw_corpus_tokens = 0_usize;
    let mut df: BTreeMap<String, usize> = BTreeMap::new();

    for node in store.nodes() {
        if node.status != NodeStatus::Active {
            continue;
        }
        if !node.temporal.is_valid_at(now) || node.temporal.tx_to.is_some() {
            continue;
        }
        if node.is_expired_at(now) || node.is_forgotten_at(now) {
            continue;
        }
        if !node.access.can_read(cfg.agent_id.as_deref()) {
            continue;
        }
        if let Some(ref active_proj) = cfg.project_scope
            && let Some(ref np) = node.project_scope
            && np != active_proj
        {
            continue;
        }
        if node.kind == NodeKind::Episode {
            continue;
        }
        let compact_text = format!("{} {}", node.title, node.content.digest);
        let raw_vec = if let Some(ref emb) = node.embedding
            && emb.len() == MEMORILLA_EMBED_DIM
        {
            emb.iter().map(|&x| f64::from(x)).collect()
        } else {
            local_dense_embed(&compact_text, MEMORILLA_EMBED_DIM)
                .into_iter()
                .map(f64::from)
                .collect()
        };
        let vec = l2_normalize(raw_vec);
        let tokens: BTreeSet<String> = tokenize(&compact_text)
            .into_iter()
            .filter(|t| t.len() >= 2)
            .collect();
        for tok in &tokens {
            *df.entry(tok.clone()).or_insert(0) += 1;
        }
        raw_corpus_tokens += node.content.tokens_l2;
        items.push(CorpusItem {
            id: node.id,
            vec,
            tokens,
            l2_tokens: node.content.tokens_l2,
            belief: node.opinion.projected_probability(),
        });
    }

    if items.is_empty() {
        return empty_packet(q_trimmed);
    }

    let n_docs = items.len() as f64;
    let id_to_idx: BTreeMap<NodeId, usize> = items
        .iter()
        .enumerate()
        .map(|(idx, it)| (it.id, idx))
        .collect();

    let q_vec = l2_normalize(
        local_dense_embed(q_trimmed, MEMORILLA_EMBED_DIM)
            .into_iter()
            .map(f64::from)
            .collect(),
    );
    let q_tokens: Vec<String> = tokenize(q_trimmed)
        .into_iter()
        .filter(|t| t.len() >= 2 && !is_query_stopword(t))
        .collect();
    let q_idf_weights: Vec<(String, f64)> = q_tokens
        .iter()
        .map(|t| {
            let doc_f = *df.get(t).unwrap_or(&0) as f64;
            let idf = ((n_docs + 1.0) / (doc_f + 1.0)).ln() + 1.0;
            (t.clone(), idf)
        })
        .collect();
    let q_idf_total: f64 = q_idf_weights.iter().map(|(_, w)| *w).sum::<f64>().max(1e-6);

    // Precompute direct query IDF overlap for every node (used both for slot 0 and bridge detection).
    let direct_lex: Vec<f64> = items
        .iter()
        .map(|it| {
            let matched: f64 = q_idf_weights
                .iter()
                .filter(|(t, _)| it.tokens.contains(t))
                .map(|(_, w)| *w)
                .sum();
            (matched / q_idf_total).clamp(0.0, 1.0)
        })
        .collect();

    // Baseline top-K raw L2 token footprint (for fair compression_ratio measurement).
    let mut base_rank: Vec<(usize, f64)> = items
        .iter()
        .enumerate()
        .map(|(i, it)| (i, 0.55 * dot(&q_vec, &it.vec) + 0.45 * direct_lex[i]))
        .collect();
    base_rank.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let raw_topk_tokens: usize = base_rank
        .iter()
        .take(k_slots.min(items.len()))
        .map(|&(i, _)| items[i].l2_tokens)
        .sum();

    // Iterative K-slot query-conditioned cross-attention with Modified Gram–Schmidt orthogonalization
    // and hypergraph bridge-frontier expansion.
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k_slots);
    let mut covered: BTreeSet<usize> = BTreeSet::new();
    let mut bridge_frontier: BTreeMap<usize, f64> = BTreeMap::new();
    let mut slots: Vec<SemanticSlot> = Vec::with_capacity(k_slots);
    let mut unique_nodes: BTreeSet<NodeId> = BTreeSet::new();
    let mut multi_hop_bridge_slots = 0_usize;

    // Pre-sort distinct informative query terms by IDF descending for facet seeding.
    let mut facet_terms = q_idf_weights.clone();
    facet_terms.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for slot_idx in 0..k_slots {
        // Select probe vector for this slot.
        let use_bridge = slot_idx > 0
            && !bridge_frontier.is_empty()
            && (slot_idx % 2 == 1
                || bridge_frontier.values().copied().fold(0.0_f64, f64::max) >= 0.45);

        let raw_probe = if slot_idx == 0 {
            q_vec.clone()
        } else if use_bridge {
            // Centroid of top uncovered 1-hop hypergraph bridge neighbors blended with query.
            let mut b_acc = vec![0.0_f64; MEMORILLA_EMBED_DIM];
            let mut w_sum = 0.0_f64;
            for (&idx, &bw) in &bridge_frontier {
                if !covered.contains(&idx) {
                    for (acc, &v) in b_acc.iter_mut().zip(&items[idx].vec) {
                        *acc += bw * v;
                    }
                    w_sum += bw;
                }
            }
            if w_sum > 1e-6 {
                let b_norm = l2_normalize(b_acc);
                blend_vecs(&q_vec, 0.30, &b_norm, 0.70)
            } else {
                q_vec.clone()
            }
        } else if let Some((term, _)) = facet_terms.get(slot_idx / 2) {
            let t_vec = l2_normalize(
                local_dense_embed(term, MEMORILLA_EMBED_DIM)
                    .into_iter()
                    .map(f64::from)
                    .collect(),
            );
            blend_vecs(&q_vec, 0.55, &t_vec, 0.45)
        } else {
            q_vec.clone()
        };

        // Modified Gram–Schmidt orthogonalization against previously extracted slot vectors.
        let probe = orthogonalize_against(&raw_probe, &basis, ortho);

        // Compute logits across the ENTIRE eligible corpus.
        let mut logits: Vec<(usize, f64)> = Vec::with_capacity(items.len());
        for (idx, it) in items.iter().enumerate() {
            if covered.contains(&idx) {
                continue;
            }
            let cos = dot(&probe, &it.vec).max(0.0);
            let lex = direct_lex[idx];
            let bridge_w = bridge_frontier.get(&idx).copied().unwrap_or(0.0).min(1.0);
            let belief_factor = 0.85 + 0.15 * it.belief;
            let raw_logit = if slot_idx == 0 {
                (0.50 * cos + 0.50 * lex) * belief_factor
            } else if use_bridge {
                (0.38 * cos + 0.17 * lex + 0.45 * bridge_w) * belief_factor
            } else {
                (0.52 * cos + 0.30 * lex + 0.18 * bridge_w) * belief_factor
            };
            logits.push((idx, raw_logit));
        }

        if logits.is_empty() {
            break;
        }
        logits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let best_logit = logits[0].1;
        // Stop cleanly when no uncovered node has meaningful query or bridge relevance.
        if slot_idx > 0 && best_logit < 0.08 {
            break;
        }

        // Numerically stable temperature-scaled softmax over top-64 candidate logits.
        let attn_pool = logits.len().min(64);
        let max_z = logits[0].1;
        let mut weights: Vec<(usize, f64)> = Vec::with_capacity(attn_pool);
        let mut z_sum = 0.0_f64;
        for &(idx, z) in &logits[..attn_pool] {
            let e = ((z - max_z) / temp).exp();
            weights.push((idx, e));
            z_sum += e;
        }
        let mut entropy = 0.0_f64;
        let mut attended_vec = vec![0.0_f64; MEMORILLA_EMBED_DIM];
        for (idx, w) in &mut weights {
            *w /= z_sum.max(1e-12);
            if *w > 1e-12 {
                entropy -= *w * w.ln();
            }
            for (acc, &v) in attended_vec.iter_mut().zip(&items[*idx].vec) {
                *acc += *w * v;
            }
        }

        let peak_idx = weights[0].0;
        let peak_attention = weights[0].1;
        covered.insert(peak_idx);

        let mut supporting_nodes = vec![items[peak_idx].id];
        unique_nodes.insert(items[peak_idx].id);
        for &(sec_idx, sec_w) in weights.iter().skip(1) {
            if supporting_nodes.len() >= max_ev {
                break;
            }
            if sec_w >= 0.45 * peak_attention && !covered.contains(&sec_idx) {
                supporting_nodes.push(items[sec_idx].id);
                unique_nodes.insert(items[sec_idx].id);
            }
        }

        let peak_bridge_w = bridge_frontier.get(&peak_idx).copied().unwrap_or(0.0);
        let is_bridge_hop = slot_idx > 0 && peak_bridge_w >= 0.25 && direct_lex[peak_idx] < 0.35;
        if is_bridge_hop {
            multi_hop_bridge_slots += 1;
        }

        let role_hint = if slot_idx == 0 {
            "primary_anchor".to_string()
        } else if is_bridge_hop {
            "bridge_hop".to_string()
        } else {
            format!("facet_residual_{slot_idx}")
        };

        let summary_line = distill_slot_line(store, &supporting_nodes, &q_idf_weights, max_chars);

        slots.push(SemanticSlot {
            slot_index: slot_idx,
            role_hint,
            attention_entropy: entropy,
            peak_attention,
            supporting_nodes,
            is_bridge_hop,
            summary_line,
        });

        // Push orthonormalized attended slot vector into the Gram–Schmidt basis.
        let ortho_ctx = orthogonalize_against(&l2_normalize(attended_vec), &basis, 1.0);
        if l2_norm(&ortho_ctx) > 1e-6 {
            basis.push(ortho_ctx);
        }

        // Expand 1-hop hypergraph bridge frontier from the newly attended peak node(s).
        expand_bridge_frontier(
            store,
            items[peak_idx].id,
            &id_to_idx,
            &covered,
            &mut bridge_frontier,
        );
        bridge_frontier.remove(&peak_idx);
    }

    let rendered_prompt = render_slot_packet(q_trimmed, &slots);
    let compressed_tokens = estimate_tokens(&rendered_prompt);
    let compression_ratio = if compressed_tokens == 0 {
        1.0
    } else {
        raw_topk_tokens as f64 / compressed_tokens as f64
    };

    MemorillaSlotPacket {
        query: q_trimmed.to_string(),
        slots,
        rendered_prompt,
        raw_corpus_tokens,
        raw_topk_tokens,
        compressed_tokens,
        compression_ratio,
        unique_nodes_covered: unique_nodes.len(),
        multi_hop_bridge_slots,
    }
}

/// Exports active node embeddings + optional `FactKG`-style verification triples in deterministic
/// JSONL format compatible with external `Memorilla` continuous-memory training/eval pipelines.
#[must_use]
pub fn export_memorilla_corpus_jsonl(
    store: &HypergraphStore,
    samples: &[MemorillaVerificationSample],
    now: Timestamp,
    project_scope: Option<&str>,
) -> MemorillaExportReport {
    let mut lines: Vec<String> = Vec::new();
    let mut node_records = 0_usize;

    for node in store.nodes() {
        if node.status != NodeStatus::Active
            || !node.temporal.is_valid_at(now)
            || node.is_expired_at(now)
            || node.is_forgotten_at(now)
            || node.kind == NodeKind::Episode
        {
            continue;
        }
        if let Some(ps) = project_scope
            && let Some(ref np) = node.project_scope
            && np != ps
        {
            continue;
        }
        let compact = format!("{} {}", node.title, node.content.digest);
        let emb = if let Some(ref e) = node.embedding
            && e.len() == MEMORILLA_EMBED_DIM
        {
            e.clone()
        } else {
            local_dense_embed(&compact, MEMORILLA_EMBED_DIM)
        };
        let obj = JsonValue::object(vec![
            ("record_type", JsonValue::String("corpus_node".to_string())),
            ("node_id", JsonValue::Number(node.id.raw() as f64)),
            ("kind", JsonValue::String(node.kind.as_str().to_string())),
            ("title", JsonValue::String(node.title.clone())),
            ("digest", JsonValue::String(node.content.digest.clone())),
            (
                "embedding",
                JsonValue::Array(
                    emb.into_iter()
                        .map(|v| JsonValue::Number(f64::from(v)))
                        .collect(),
                ),
            ),
        ]);
        lines.push(obj.to_json_string());
        node_records += 1;
    }

    let mut verification_records = 0_usize;
    for s in samples {
        let obj = JsonValue::object(vec![
            (
                "record_type",
                JsonValue::String("verification_triple".to_string()),
            ),
            ("query", JsonValue::String(s.query.clone())),
            (
                "expected_answer",
                JsonValue::String(s.expected_answer.clone()),
            ),
            (
                "supporting_nodes",
                JsonValue::Array(
                    s.supporting_nodes
                        .iter()
                        .map(|id| JsonValue::Number(id.raw() as f64))
                        .collect(),
                ),
            ),
        ]);
        lines.push(obj.to_json_string());
        verification_records += 1;
    }

    MemorillaExportReport {
        node_records,
        verification_records,
        embedding_dim: MEMORILLA_EMBED_DIM,
        jsonl: lines.join("\n"),
    }
}

fn expand_bridge_frontier(
    store: &HypergraphStore,
    anchor: NodeId,
    id_to_idx: &BTreeMap<NodeId, usize>,
    covered: &BTreeSet<usize>,
    frontier: &mut BTreeMap<usize, f64>,
) {
    for &eid in store.incident_edges(anchor) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.temporal.valid_to.is_some() {
            continue;
        }
        let kind_w = match edge.kind {
            EdgeKind::FactRelation
            | EdgeKind::MemoryExtends
            | EdgeKind::Derives
            | EdgeKind::Supports
            | EdgeKind::Evidence
            | EdgeKind::Supersedes => 0.92,
            EdgeKind::CodeCalls
            | EdgeKind::CodeImports
            | EdgeKind::CodeDefines
            | EdgeKind::CodeExtends
            | EdgeKind::SchemaReferences
            | EdgeKind::SkillRequires
            | EdgeKind::WorkflowStep
            | EdgeKind::SkillAppliesTo
            | EdgeKind::Demonstrates => 0.85,
            EdgeKind::WikiLink | EdgeKind::MentionsEntity | EdgeKind::CoAccessed => 0.72,
            EdgeKind::ContainsPassage | EdgeKind::NextPassage => 0.60,
            EdgeKind::Contradicts | EdgeKind::SkillFailsUnder | EdgeKind::DocDriftsFrom => 0.65,
            EdgeKind::Community | EdgeKind::BelongsToSet | EdgeKind::EpisodeTrace => 0.35,
        };
        let eff_w =
            (kind_w * edge.base_weight.min(1.5) * edge.feedback_weight.clamp(0.5, 1.5)).min(1.0);
        for p in &edge.participants {
            if p.node == anchor {
                continue;
            }
            if let Some(&n_idx) = id_to_idx.get(&p.node)
                && !covered.contains(&n_idx)
            {
                let entry = frontier.entry(n_idx).or_insert(0.0);
                if eff_w > *entry {
                    *entry = eff_w;
                }
            }
        }
    }
}

fn distill_slot_line(
    store: &HypergraphStore,
    nodes: &[NodeId],
    q_idf: &[(String, f64)],
    max_chars: usize,
) -> String {
    let Some(&primary_id) = nodes.first() else {
        return String::new();
    };
    let Some(node) = store.node(primary_id) else {
        return String::new();
    };

    // Pick the highest-information sentence from full body (or digest fallback).
    let best_sentence = best_aligned_sentence(&node.content.full, q_idf)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| node.content.digest.trim().to_string());

    let title = node.title.trim();
    let combined = if best_sentence.is_empty()
        || best_sentence
            .to_ascii_lowercase()
            .starts_with(&title.to_ascii_lowercase())
    {
        if best_sentence.is_empty() {
            title.to_string()
        } else {
            best_sentence
        }
    } else {
        format!("{title}: {best_sentence}")
    };

    let collapsed: String = combined.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let mut cut: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(3))
            .collect();
        cut.push_str("...");
        cut
    }
}

fn best_aligned_sentence(body: &str, q_idf: &[(String, f64)]) -> Option<String> {
    let mut best: Option<(f64, String)> = None;
    for raw_line in body.lines() {
        let trimmed = raw_line
            .trim()
            .trim_start_matches(['#', '-', '*', '>', ' '])
            .trim();
        if trimmed.len() < 12 {
            continue;
        }
        for sent in trimmed.split(". ") {
            let s = sent.trim();
            if s.len() < 12 {
                continue;
            }
            let toks: BTreeSet<String> = tokenize(s).into_iter().collect();
            let idf_hit: f64 = q_idf
                .iter()
                .filter(|(t, _)| toks.contains(t))
                .map(|(_, w)| *w)
                .sum();
            let info_bonus = (toks.len().min(18) as f64) * 0.04;
            let score = idf_hit + info_bonus;
            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, s.to_string()));
            }
        }
    }
    best.map(|(_, s)| s)
}

fn render_slot_packet(query: &str, slots: &[SemanticSlot]) -> String {
    if slots.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "[SEMANTIC MEMORY SLOTS (K={}) for \"{}\"]\n",
        slots.len(),
        query
    );
    for slot in slots {
        let cites: String = slot
            .supporting_nodes
            .iter()
            .map(|id| format!("N{}", id.raw()))
            .collect::<Vec<_>>()
            .join(",");
        let _ = writeln!(
            out,
            "S{:02} ({}) [{}]: {}",
            slot.slot_index + 1,
            slot.role_hint,
            cites,
            slot.summary_line
        );
    }
    out
}

fn empty_packet(query: &str) -> MemorillaSlotPacket {
    MemorillaSlotPacket {
        query: query.to_string(),
        slots: Vec::new(),
        rendered_prompt: String::new(),
        raw_corpus_tokens: 0,
        raw_topk_tokens: 0,
        compressed_tokens: 0,
        compression_ratio: 1.0,
        unique_nodes_covered: 0,
        multi_hop_bridge_slots: 0,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn l2_normalize(mut v: Vec<f64>) -> Vec<f64> {
    let n = l2_norm(&v);
    if n > 1e-12 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

fn blend_vecs(a: &[f64], wa: f64, b: &[f64], wb: f64) -> Vec<f64> {
    l2_normalize(a.iter().zip(b).map(|(&x, &y)| wa * x + wb * y).collect())
}

fn orthogonalize_against(v: &[f64], basis: &[Vec<f64>], strength: f64) -> Vec<f64> {
    let mut out = v.to_vec();
    for u in basis {
        let proj = dot(&out, u) * strength;
        for (o, &ui) in out.iter_mut().zip(u) {
            *o -= proj * ui;
        }
    }
    l2_normalize(out)
}

fn is_query_stopword(t: &str) -> bool {
    matches!(
        t,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "to"
            | "of"
            | "in"
            | "on"
            | "for"
            | "with"
            | "how"
            | "what"
            | "why"
            | "when"
            | "where"
            | "which"
            | "does"
            | "do"
            | "did"
            | "and"
            | "or"
            | "from"
            | "into"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeDraft, Opinion, Participant, ParticipantRole, SourceTrust};

    #[test]
    fn k_slot_bottleneck_pulls_zero_overlap_bridge_fact_under_tight_budget() {
        let mut store = HypergraphStore::new();
        let n1 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Order Service Gateway",
                "Order Service Gateway routes checkout requests through CheckoutRouter with verbose trace logs and legacy retry middleware details spanning many paragraphs of operational notes.",
                Timestamp(100),
            )
            .with_trust(SourceTrust::HumanSpec, 0.95),
        );
        // Zero direct lexical overlap with "Order Service Gateway" — linked ONLY via hyperedge!
        let n2 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Ledger Quorum Constraint",
                "CheckoutRouter enforces a strict 3-node Raft quorum write timeout of 120ms before committing financial settlements.",
                Timestamp(100),
            )
            .with_trust(SourceTrust::VerifiedTest, 0.97),
        );
        store
            .add_hyperedge(
                EdgeKind::FactRelation,
                "depends_on",
                vec![
                    Participant::new(n1, ParticipantRole::Subject),
                    Participant::new(n2, ParticipantRole::Object),
                ],
                1.2,
                Opinion::default(),
                BiTemporal::at(Timestamp(100)),
            )
            .expect("link");

        let pkt = compress_to_semantic_slots(
            &store,
            "Order Service Gateway",
            Timestamp(200),
            &MemorillaConfig {
                num_slots: 4,
                ..MemorillaConfig::default()
            },
        );
        assert!(pkt.slots.len() >= 2);
        assert!(pkt.slots[0].supporting_nodes.contains(&n1));
        assert!(
            pkt.slots.iter().any(|s| s.supporting_nodes.contains(&n2)),
            "2-hop bridge node n2 must be captured by orthogonal bridge slot"
        );
        assert!(pkt.multi_hop_bridge_slots >= 1);
    }
}
