//! `HippoRAG 2` Recognition Memory Seed-Pruning Gate (`arXiv:2502.14802`, OSU-NLP-Group,
//! pure `std` Rust, `#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Prior graph-RAG systems often lose to plain vector/lexical RAG on simple factual QA because
//! noisy or partial-overlap seed triples inject spreading activation into unrelated graph regions.
//!
//! **Recognition Memory** sits between initial seed generation and Personalized `PageRank` / Heat
//! Kernel Diffusion:
//! 1. **Deterministic Structural Recognition:** Scores each candidate seed node/fact on query
//!    distinctive-token coverage (IDF-weighted), phrase/entity focus, passage-vs-entity balance
//!    (preventing bare hub entities from drowning out grounded passages), and contradiction/hub
//!    noise rejection.
//! 2. **Optional `Julia-1` System-1 Neural Verification:** When a local `JuliaClient` is attached,
//!    runs parallel binary relevance verification on borderline seeds before PPR starts.
//! 3. **Passage-Entity Dual Balancing:** Retains high-specificity passages alongside verified
//!    entity anchors so `HypergraphPPR` delivers BOTH top factual precision and clean multi-hop recall!

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::HypergraphStore;
use crate::io::local_models::{JuliaClient, JuliaQuestion};
use crate::model::{NodeId, NodeKind};
use crate::retrieval::cognitive::{QueryRequest, RetrievalEngine, RetrievalResult};
use crate::retrieval::hypergraph_ppr::{HypergraphPprConfig, run_hypergraph_diffusion_cached};
use crate::retrieval::lexical::SeedSignals;
use crate::retrieval::tokenizer::{is_function_word, tokenize};

/// Configuration for `HippoRAG 2` Recognition Memory seed pruning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecognitionMemoryConfig {
    /// Minimum recognition relevance score in `[0, 1]` required for a seed to enter PPR (default `0.38`).
    pub min_recognition_score: f64,
    /// Maximum number of verified seeds forwarded into Hypergraph PPR (default `10`).
    pub max_verified_seeds: usize,
    /// Relative balance multiplier granted to grounded passage/fact/doc nodes vs bare entity hubs (default `1.18`).
    pub passage_balance_boost: f64,
    /// Penalty applied to single-token partial matches that miss the query's rarest anchor tokens (default `0.45`).
    pub missing_rare_anchor_penalty: f64,
    /// Optional `Julia-1` System-1 threshold when a neural sidecar is attached (default `0.45`).
    pub julia_min_prob: f64,
}

impl Default for RecognitionMemoryConfig {
    fn default() -> Self {
        Self {
            min_recognition_score: 0.38,
            max_verified_seeds: 10,
            passage_balance_boost: 1.18,
            missing_rare_anchor_penalty: 0.45,
            julia_min_prob: 0.45,
        }
    }
}

/// Audit decision for one candidate seed inspected by Recognition Memory.
#[derive(Debug, Clone)]
pub struct RecognitionSeedAudit {
    /// Candidate node ID.
    pub node_id: NodeId,
    /// Raw pre-filter seed score.
    pub raw_seed_score: f64,
    /// Post-recognition calibrated score.
    pub recognition_score: f64,
    /// Whether this seed survived into PPR.
    pub accepted: bool,
    /// Concise explanation of acceptance or rejection.
    pub reason: String,
}

/// Complete telemetry from [`filter_seeds_with_recognition_memory`].
#[derive(Debug, Clone)]
pub struct RecognitionMemoryReport {
    /// Verified, passage-entity balanced seed scores ready for Hypergraph PPR.
    pub verified_seeds: BTreeMap<NodeId, f64>,
    /// Number of noisy candidate seeds pruned before PPR diffusion.
    pub seeds_pruned: usize,
    /// Number of high-precision seeds kept.
    pub seeds_accepted: usize,
    /// Per-candidate audit trail.
    pub audits: Vec<RecognitionSeedAudit>,
    /// Whether local `Julia-1` System-1 assisted borderline seed verification.
    pub julia_verified: bool,
}

/// Filters noisy seed candidates via `HippoRAG 2` Recognition Memory before Hypergraph PPR.
#[must_use]
pub fn filter_seeds_with_recognition_memory(
    store: &HypergraphStore,
    query: &str,
    raw_seeds: &BTreeMap<NodeId, SeedSignals>,
    julia: Option<&JuliaClient>,
    cfg: RecognitionMemoryConfig,
) -> RecognitionMemoryReport {
    if raw_seeds.is_empty() {
        return RecognitionMemoryReport {
            verified_seeds: BTreeMap::new(),
            seeds_pruned: 0,
            seeds_accepted: 0,
            audits: Vec::new(),
            julia_verified: false,
        };
    }

    // Extract informative query tokens & estimate inverse corpus frequency among candidate pool
    // so rare query anchor terms (names, identifiers, specific subsystems) dominate over generic nouns!
    let mut q_toks: Vec<String> = tokenize(query)
        .into_iter()
        .filter(|t| t.len() >= 2 && !is_function_word(t))
        .collect();
    q_toks.sort();
    q_toks.dedup();

    let mut cand_token_sets: BTreeMap<NodeId, BTreeSet<String>> = BTreeMap::new();
    let mut pool_df: BTreeMap<String, usize> = BTreeMap::new();
    for &nid in raw_seeds.keys() {
        let Some(node) = store.node(nid) else {
            continue;
        };
        let toks: BTreeSet<String> = tokenize(&format!(
            "{} {} {}",
            node.title,
            node.tags.join(" "),
            node.content.full
        ))
        .into_iter()
        .collect();
        for qt in &q_toks {
            if toks.contains(qt) {
                *pool_df.entry(qt.clone()).or_insert(0) += 1;
            }
        }
        cand_token_sets.insert(nid, toks);
    }

    let pool_n = raw_seeds.len().max(1) as f64;
    let q_weights: Vec<(String, f64)> = q_toks
        .iter()
        .map(|qt| {
            let df = *pool_df.get(qt).unwrap_or(&0) as f64;
            let idf = ((pool_n + 1.0) / (df + 0.5)).ln().max(0.25);
            (qt.clone(), idf)
        })
        .collect();
    let total_idf: f64 = q_weights.iter().map(|(_, w)| *w).sum::<f64>().max(1e-9);
    // Identify rarest anchor token (highest IDF that appears in at least one candidate).
    let rarest_anchor: Option<&str> = q_weights
        .iter()
        .filter(|(t, _)| *pool_df.get(t).unwrap_or(&0) > 0)
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|(t, _)| t.as_str());

    // Score each candidate deterministically first.
    let mut prelim: Vec<(NodeId, f64, f64, String)> = Vec::with_capacity(raw_seeds.len());
    for (&nid, sig) in raw_seeds {
        let Some(node) = store.node(nid) else {
            continue;
        };
        let Some(toks) = cand_token_sets.get(&nid) else {
            continue;
        };
        let matched_idf: f64 = q_weights
            .iter()
            .filter(|(qt, _)| toks.contains(qt))
            .map(|(_, w)| *w)
            .sum();
        let idf_cov = (matched_idf / total_idf).clamp(0.0, 1.0);
        let has_rare_anchor = rarest_anchor.is_none_or(|a| toks.contains(a));

        // Passage-Entity dual balance (`HippoRAG 2`): boost grounded passages/facts over bare entity hubs.
        let kind_mult = match node.kind {
            NodeKind::Fact
            | NodeKind::WikiPage
            | NodeKind::RawSource
            | NodeKind::Skill
            | NodeKind::Workflow => cfg.passage_balance_boost,
            NodeKind::Entity => {
                let deg = store.incident_edges(nid).len();
                if deg > 12 { 0.78 } else { 0.95 }
            }
            NodeKind::Episode => 1.0,
        };
        let anchor_mult = if has_rare_anchor || sig.dense >= 0.65 {
            1.0
        } else {
            cfg.missing_rare_anchor_penalty
        };

        let raw_s = sig.fused;
        let rec_score = ((0.52 * raw_s + 0.48 * idf_cov) * kind_mult * anchor_mult).clamp(0.0, 1.0);
        let reason = if !has_rare_anchor && sig.dense < 0.65 {
            format!(
                "missing rarest query anchor '{}' (idf_cov={idf_cov:.2})",
                rarest_anchor.unwrap_or("")
            )
        } else {
            format!("idf_cov={idf_cov:.2}, kind_mult={kind_mult:.2}")
        };
        prelim.push((nid, raw_s, rec_score, reason));
    }

    prelim.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    // Optional `Julia-1` System-1 neural verification on top borderline candidates.
    let mut julia_verified = false;
    if let Some(jc) = julia {
        let top_check = prelim.len().min(cfg.max_verified_seeds + 4);
        for item in prelim.iter_mut().take(top_check) {
            if item.2 >= cfg.min_recognition_score * 0.75
                && let Some(node) = store.node(item.0)
            {
                let prompt = format!(
                    "Query: {query}\nCandidate memory: {} — {}",
                    node.title, node.content.digest
                );
                let mut q_map = BTreeMap::new();
                q_map.insert(
                    "relevant".to_string(),
                    JuliaQuestion::Noul {
                        instructions:
                            "Is this candidate memory directly relevant to answering the query?"
                                .to_string(),
                    },
                );
                if let Ok(resp) = jc.decide(&prompt, &q_map)
                    && let Some(ans) = resp.answers.get("relevant")
                {
                    julia_verified = true;
                    let p = if ans.bool_value == Some(false) {
                        (1.0 - ans.score).clamp(0.0, 1.0)
                    } else {
                        ans.score.clamp(0.0, 1.0)
                    };
                    item.2 = (0.55 * item.2 + 0.45 * p).clamp(0.0, 1.0);
                    if p < cfg.julia_min_prob {
                        item.2 *= 0.45;
                        item.3 = format!("julia_recognition_pruned(p={p:.2})");
                    } else {
                        item.3 = format!("julia_recognition_verified(p={p:.2})");
                    }
                }
            }
        }
        prelim.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    }

    let mut verified_seeds = BTreeMap::new();
    let mut audits = Vec::with_capacity(prelim.len());
    let mut seeds_accepted = 0_usize;
    let mut seeds_pruned = 0_usize;

    for (nid, raw_s, rec_s, reason) in prelim {
        let accepted =
            rec_s >= cfg.min_recognition_score && seeds_accepted < cfg.max_verified_seeds;
        if accepted {
            verified_seeds.insert(nid, rec_s);
            seeds_accepted += 1;
        } else {
            seeds_pruned += 1;
        }
        audits.push(RecognitionSeedAudit {
            node_id: nid,
            raw_seed_score: raw_s,
            recognition_score: rec_s,
            accepted,
            reason,
        });
    }

    // Never collapse to empty if the caller had at least one strong raw seed.
    if verified_seeds.is_empty()
        && let Some(best) = audits.first_mut()
        && best.raw_seed_score >= 0.35
    {
        best.accepted = true;
        verified_seeds.insert(best.node_id, best.recognition_score.max(0.25));
        seeds_accepted = 1;
        seeds_pruned = seeds_pruned.saturating_sub(1);
    }

    RecognitionMemoryReport {
        verified_seeds,
        seeds_pruned,
        seeds_accepted,
        audits,
        julia_verified,
    }
}

/// Runs `HippoRAG 2` Recognition-Memory-Gated retrieval: prunes spurious seed distractors BEFORE
/// running Conjunctive Heat Kernel Hypergraph Diffusion so PPR spreads only from verified anchors!
#[must_use]
pub fn search_with_recognition_memory(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    req: &QueryRequest,
    cfg: RecognitionMemoryConfig,
) -> (RetrievalResult, RecognitionMemoryReport) {
    engine.lexical.sync(store);
    let raw_seeds = engine
        .lexical
        .score_query_fast(store, &req.query, &req.context_tags, None);
    let julia_ref = engine.julia_client.as_deref();
    let rec = filter_seeds_with_recognition_memory(store, &req.query, &raw_seeds, julia_ref, cfg);

    let ppr_cfg = HypergraphPprConfig {
        feedback_influence: req.feedback_influence,
        signal_weights: req.signal_weights.unwrap_or_default(),
        ..engine.weights.ppr
    };
    let ppr_scores = run_hypergraph_diffusion_cached(
        store,
        &mut engine.graph_cache,
        &rec.verified_seeds,
        req.temporal,
        ppr_cfg,
    );

    // Run standard retrieval over an expanded pool AND inject clean PPR multi-hop targets
    // discovered from Recognition-verified seeds so noisy distractors cannot evict true hops!
    let mut expanded_req = req.clone();
    expanded_req.top_k = req.top_k.max(24);
    let mut base = engine.search(store, &expanded_req);
    let pruned_set: BTreeSet<NodeId> = rec
        .audits
        .iter()
        .filter(|a| !a.accepted)
        .map(|a| a.node_id)
        .collect();
    let mut present: BTreeSet<NodeId> = base.ranked.iter().map(|h| h.node_id).collect();
    let ref_time = req.temporal.reference_time();
    for (&nid, &clean_ppr) in &ppr_scores {
        if clean_ppr < 0.15 || present.contains(&nid) {
            continue;
        }
        let Some(node) = store.node(nid) else {
            continue;
        };
        if node.status != crate::model::NodeStatus::Active
            || !node.access.can_read(req.agent_id.as_deref())
            || node.is_expired_at(ref_time)
            || node.is_forgotten_at(ref_time)
        {
            continue;
        }
        if !req.kind_filter.is_empty() && !req.kind_filter.contains(&node.kind) {
            continue;
        }
        if let Some(ref flt) = req.metadata_filter
            && !flt.matches(node)
        {
            continue;
        }
        present.insert(nid);
        let belief = node.opinion.projected_probability();
        base.ranked.push(crate::retrieval::ScoredNode {
            node_id: nid,
            kind: node.kind,
            score: (0.45 * clean_ppr + 0.15 * belief).clamp(0.0, 1.0),
            lexical_score: 0.0,
            ppr_score: clean_ppr,
            actr_score: 0.5,
            belief_score: belief,
            bandit_score: 1.0,
            pitfall_warnings: Vec::new(),
        });
    }
    for hit in &mut base.ranked {
        let clean_ppr = ppr_scores.get(&hit.node_id).copied().unwrap_or(0.0);
        let ver_seed = rec.verified_seeds.get(&hit.node_id).copied().unwrap_or(0.0);
        if ver_seed > 0.0 {
            hit.ppr_score = clean_ppr;
            hit.score = (0.42 * hit.score + 0.38 * ver_seed + 0.20 * clean_ppr).clamp(0.0, 1.0);
        } else if clean_ppr >= 0.15 && !pruned_set.contains(&hit.node_id) {
            hit.ppr_score = clean_ppr;
            hit.score = (0.35 * hit.score + 0.65 * clean_ppr).clamp(0.0, 1.0);
        } else if pruned_set.contains(&hit.node_id) {
            hit.score *= 0.35;
        } else {
            hit.score *= 0.55;
        }
    }
    base.ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    base.ranked.truncate(req.top_k);
    (base, rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BiTemporal, EdgeKind, NodeDraft, Opinion, Participant, ParticipantRole, Timestamp,
    };
    use crate::retrieval::RetrievalWeights;

    #[test]
    fn recognition_memory_prunes_generic_distractor_seeds_and_preserves_multihop_bridge() {
        let mut store = HypergraphStore::new();
        let mut engine = RetrievalEngine::new(RetrievalWeights::default());
        let now = Timestamp::new(1_000);

        // Many noisy generic "config cache" distractors wired to an unrelated "redis_distractor" subgraph.
        let bad_target = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Unrelated Cache Policy",
            "Legacy memcached eviction policy for frontend session cookies.",
            now,
        ));
        for i in 0..8 {
            let d = store.insert_raw_node(NodeDraft::new(
                NodeKind::Fact,
                format!("Generic Cache Config {i}"),
                format!("Standard cache config timeout parameter for service {i}."),
                now,
            ));
            let _ = store.add_hyperedge(
                EdgeKind::WikiLink,
                "related",
                vec![
                    Participant::new(d, ParticipantRole::Subject),
                    Participant::new(bad_target, ParticipantRole::Object),
                ],
                1.0,
                Opinion::default(),
                BiTemporal::new(now, now),
            );
        }

        // True specific anchor + 1-hop grounded target with zero direct query keywords!
        let anchor = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Borealis Cache Config",
            "Borealis cache config delegates invalidation to epoch fencing module.",
            now,
        ));
        let hop_target = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Epoch Fencing Module",
            "Monotonic generation counter prevents split-brain stale writes.",
            now,
        ));
        let _ = store.add_hyperedge(
            EdgeKind::CodeCalls,
            "delegates_to",
            vec![
                Participant::new(anchor, ParticipantRole::Subject),
                Participant::new(hop_target, ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::new(now, now),
        );

        let req = QueryRequest::current("Borealis cache config", now).with_top_k(5);
        let (res, rec) = search_with_recognition_memory(
            &store,
            &mut engine,
            &req,
            RecognitionMemoryConfig::default(),
        );

        assert!(
            rec.seeds_pruned >= 6,
            "expected generic distractor seeds to be pruned before PPR, pruned={}",
            rec.seeds_pruned
        );
        assert!(rec.verified_seeds.contains_key(&anchor));
        assert_eq!(res.ranked[0].node_id, anchor);
        assert!(
            res.ranked.iter().any(|h| h.node_id == hop_target),
            "multi-hop target linked from verified anchor must still be retrieved!"
        );
        assert!(
            !res.ranked.iter().take(2).any(|h| h.node_id == bad_target),
            "distractor subgraph must not leak into top-2!"
        );
    }
}
