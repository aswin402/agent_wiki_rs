//! Held-Out Replay Validation Gate & MemEvolve-Style Bilevel Meta-Optimization.
//!
//! Ensures self-improvement NEVER suffers from catastrophic forgetting or context collapse:
//! - Staged `Candidate` workflows/skills are promoted to `Active` ONLY under Pareto non-regression.
//! - Retrieval hyperparameters (`RetrievalWeights`) are meta-tuned on training episodes and
//!   accepted ONLY if held-out replay improves strictly without regressing solved cases.

use std::collections::BTreeSet;

use crate::graph::HypergraphStore;
use crate::model::{NodeId, NodeStatus, RoutingMode, TemporalQuery};
use crate::retrieval::{QueryRequest, RetrievalEngine, RetrievalWeights};

/// A single replay verification case used for held-out validation gates and meta-tuning.
#[derive(Debug, Clone)]
pub struct ReplayCase {
    /// Query text to replay.
    pub query: String,
    /// Domain/context tags.
    pub context_tags: Vec<String>,
    /// Ground-truth target node IDs that should appear in the top results.
    pub expected_nodes: Vec<NodeId>,
    /// Superseded, disputed, or broken trap node IDs that MUST NOT rank in top results.
    pub forbidden_nodes: Vec<NodeId>,
    /// Temporal evaluation lens.
    pub temporal: TemporalQuery,
}

/// Aggregate held-out evaluation metrics across a replay suite.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayMetrics {
    /// Mean Recall@5 over `expected_nodes`.
    pub recall_at_5: f64,
    /// Mean Reciprocal Rank of first expected node.
    pub mrr: f64,
    /// Fraction of cases free of any forbidden node in top-3.
    pub clean_rate: f64,
    /// Composite quality score in `[0, 1]`.
    pub composite: f64,
    /// Per-case binary pass flags (used to enforce strict Pareto non-regression).
    pub passed_cases: Vec<bool>,
}

/// Promotion decision emitted by [`validate_and_promote_candidates`].
#[derive(Debug, Clone, PartialEq)]
pub struct GateDecision {
    /// Evaluated candidate node ID.
    pub candidate_id: NodeId,
    /// Whether the candidate passed Pareto non-regression and was promoted to `Active`.
    pub promoted: bool,
    /// Quality delta (`after - before`) on held-out replay.
    pub delta_composite: f64,
    /// Number of previously solved cases that regressed (`0` required for promotion).
    pub regressions: usize,
}

/// Summary of a `MemEvolve` bilevel hyperparameter meta-tuning pass.
#[derive(Debug, Clone, PartialEq)]
pub struct MetaTuneReport {
    /// Whether tuned weights passed the held-out Pareto gate and were adopted.
    pub accepted: bool,
    /// Held-out composite score before tuning.
    pub before_held_out: f64,
    /// Held-out composite score after tuning.
    pub after_held_out: f64,
    /// Number of candidate weight configurations explored.
    pub trials_evaluated: usize,
    /// Resulting active weights.
    pub final_weights: RetrievalWeights,
}

/// Evaluates `engine` on a suite of [`ReplayCase`]s.
#[must_use]
pub fn evaluate_replay(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    cases: &[ReplayCase],
) -> ReplayMetrics {
    if cases.is_empty() {
        return ReplayMetrics {
            recall_at_5: 0.0,
            mrr: 0.0,
            clean_rate: 1.0,
            composite: 0.0,
            passed_cases: Vec::new(),
        };
    }

    let mut recall_sum = 0.0;
    let mut mrr_sum = 0.0;
    let mut clean_sum = 0.0;
    let mut passed_cases = Vec::with_capacity(cases.len());

    for case in cases {
        let req = QueryRequest::current(&case.query, case.temporal.reference_time())
            .with_tags(case.context_tags.clone())
            .with_temporal(case.temporal)
            .with_routing(RoutingMode::Exploit)
            .with_top_k(10);
        let res = engine.search(store, &req);

        let top5: BTreeSet<NodeId> = res.ranked.iter().take(5).map(|s| s.node_id).collect();
        let top3: BTreeSet<NodeId> = res.ranked.iter().take(3).map(|s| s.node_id).collect();

        let hits = case
            .expected_nodes
            .iter()
            .filter(|id| top5.contains(id))
            .count();
        let recall = if case.expected_nodes.is_empty() {
            1.0
        } else {
            hits as f64 / case.expected_nodes.len() as f64
        };

        let rr = res
            .ranked
            .iter()
            .position(|s| case.expected_nodes.contains(&s.node_id))
            .map_or(0.0, |idx| 1.0 / (idx + 1) as f64);

        let leaked = case.forbidden_nodes.iter().any(|id| top3.contains(id));
        let clean = if leaked { 0.0 } else { 1.0 };

        recall_sum += recall;
        mrr_sum += rr;
        clean_sum += clean;
        passed_cases.push(recall >= 0.5 && !leaked);
    }

    let n = cases.len() as f64;
    let recall_at_5 = recall_sum / n;
    let mrr = mrr_sum / n;
    let clean_rate = clean_sum / n;
    let composite = 0.45 * recall_at_5 + 0.35 * mrr + 0.20 * clean_rate;

    ReplayMetrics {
        recall_at_5,
        mrr,
        clean_rate,
        composite,
        passed_cases,
    }
}

/// Validates staged `Candidate` nodes against held-out replay cases under a strict
/// Pareto non-regression gate (`0` regressions on previously solved cases).
pub fn validate_and_promote_candidates(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    held_out: &[ReplayCase],
) -> Vec<GateDecision> {
    let candidates: Vec<NodeId> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Candidate)
        .map(|n| n.id)
        .collect();

    let mut decisions = Vec::with_capacity(candidates.len());
    for cid in candidates {
        let baseline = evaluate_replay(store, engine, held_out);

        // Temporarily activate candidate to test held-out impact.
        if let Some(node) = store.node_mut(cid) {
            node.status = NodeStatus::Active;
        }
        let trial = evaluate_replay(store, engine, held_out);

        let regressions = baseline
            .passed_cases
            .iter()
            .zip(trial.passed_cases.iter())
            .filter(|&(&before, &after)| before && !after)
            .count();

        let delta = trial.composite - baseline.composite;
        // Promote if zero regressions AND non-negative held-out impact (for workflows, also saves steps).
        let promoted = regressions == 0 && delta >= -1e-6;
        if !promoted && let Some(node) = store.node_mut(cid) {
            node.status = NodeStatus::Candidate;
        }

        decisions.push(GateDecision {
            candidate_id: cid,
            promoted,
            delta_composite: delta,
            regressions,
        });
    }

    decisions
}

/// Bilevel meta-optimization over [`RetrievalWeights`] using deterministic coordinate ascent
/// on `train_cases`, strictly gated by Pareto non-regression on `held_out_cases`.
pub fn meta_tune_weights(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    train_cases: &[ReplayCase],
    held_out_cases: &[ReplayCase],
) -> MetaTuneReport {
    let original_weights = engine.weights;
    let baseline_held = evaluate_replay(store, engine, held_out_cases);
    let mut best_weights = original_weights;
    let mut best_train = evaluate_replay(store, engine, train_cases).composite;
    let mut trials_evaluated = 1_usize;

    // Coordinate search grid over key cognitive-spectral weights.
    let mut candidates_to_try: Vec<RetrievalWeights> = Vec::new();
    for &(w_lex, w_ppr) in &[(0.32, 0.46), (0.48, 0.30), (0.38, 0.42), (0.28, 0.50)] {
        let mut w = original_weights;
        w.w_lexical = w_lex;
        w.w_ppr = w_ppr;
        candidates_to_try.push(w);
    }
    for &alpha in &[0.62, 0.78, 0.85] {
        let mut w = original_weights;
        w.ppr.alpha = alpha;
        candidates_to_try.push(w);
    }
    for &hub in &[0.15, 0.40, 0.55] {
        let mut w = original_weights;
        w.ppr.hub_dampening = hub;
        candidates_to_try.push(w);
    }
    for &w_bandit in &[0.40, 0.68, 0.78] {
        let mut w = original_weights;
        w.w_bandit = w_bandit;
        candidates_to_try.push(w);
    }

    // Round 1: pick best single-axis improvement on training replay.
    for trial_w in candidates_to_try {
        engine.weights = trial_w;
        let train_score = evaluate_replay(store, engine, train_cases).composite;
        trials_evaluated += 1;
        if train_score > best_train + 1e-6 {
            best_train = train_score;
            best_weights = trial_w;
        }
    }

    // Round 2: joint refinement around the best found point.
    for &alpha in &[0.70, 0.80, 0.86] {
        for &w_ppr in &[0.36, 0.44, 0.50] {
            let mut trial_w = best_weights;
            trial_w.ppr.alpha = alpha;
            trial_w.w_ppr = w_ppr;
            trial_w.w_lexical = (0.78 - w_ppr).max(0.20);
            engine.weights = trial_w;
            let train_score = evaluate_replay(store, engine, train_cases).composite;
            trials_evaluated += 1;
            if train_score > best_train + 1e-6 {
                best_train = train_score;
                best_weights = trial_w;
            }
        }
    }

    // Held-out Pareto validation gate!
    engine.weights = best_weights;
    let tuned_held = evaluate_replay(store, engine, held_out_cases);
    let regressions = baseline_held
        .passed_cases
        .iter()
        .zip(tuned_held.passed_cases.iter())
        .filter(|&(&b, &a)| b && !a)
        .count();

    let accepted = regressions == 0 && tuned_held.composite > baseline_held.composite + 1e-5;
    if !accepted {
        engine.weights = original_weights;
    }

    MetaTuneReport {
        accepted,
        before_held_out: baseline_held.composite,
        after_held_out: if accepted {
            tuned_held.composite
        } else {
            baseline_held.composite
        },
        trials_evaluated,
        final_weights: engine.weights,
    }
}
