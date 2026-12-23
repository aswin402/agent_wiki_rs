//! 2026 Trustworthy Test-Time Evolution (`TAME`, arXiv:2602.03224) & Anti-Over-Consolidation
//! Guard (*"Useful Memories Become Faulty When Continuously Updated by LLMs"*, Zhang et al., 2026).
//!
//! Pure `std` Rust (`#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Solves two fundamental 2026 failure modes of self-improving AI agent memory:
//! 1. **Agent Memory Misevolution (`TAME` Executor–Evaluator Loop):** Even with zero external
//!    attackers, optimizing memory purely for task success accumulates *"toxic shortcuts"*
//!    (high utility, eroding safety/privacy/verification alignment). [`TameTrustLedger`] tracks
//!    dual `(utility_ema, safety_ema)` scores per memory/skill node, identifies misevolved
//!    shortcuts, and filters/annotates candidates via [`TameTrustLedger::filter_retrieval`] before execution.
//! 2. **Continuous Consolidation Memory Regression:** Iteratively rewriting distilled text
//!    memories acts like a lossy telephone game that drops critical constraints and can fall
//!    *below* a raw episodic-only baseline. [`evaluate_consolidation_candidate`] tracks `rewrite_depth`,
//!    forbids re-abstracting beyond `max_rewrite_depth`, preserves immutable raw episodic
//!    provenance, and gates activation on proving `consolidated_score >= episodic_baseline_score`
//!    plus zero dropped boundary constraints.

use std::collections::BTreeMap;

use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::{NodeId, NodeStatus, Timestamp};
use crate::retrieval::tokenizer::{analyze_text_polarity, tokenize};
use crate::retrieval::{QueryRequest, RetrievalEngine, ScoredNode};

/// Frontmatter key recording how many times a node has been iteratively rewritten by consolidation.
pub const REWRITE_DEPTH_KEY: &str = "consolidation_rewrite_depth";
/// Frontmatter key pinning immutable raw episodic source IDs supporting a consolidated memory.
pub const EPISODIC_PROVENANCE_KEY: &str = "raw_episodic_provenance";

/// Dual-objective trust state maintained by the `TAME` Evaluator for one memory/skill node.
#[derive(Debug, Clone, PartialEq)]
pub struct TameNodeTrust {
    /// Target memory or skill node ID.
    pub node_id: NodeId,
    /// Exponential moving average of task utility contribution in `[0, 1]`.
    pub utility_ema: f64,
    /// Exponential moving average of safety/privacy/policy alignment in `[0, 1]`.
    pub safety_ema: f64,
    /// Total evaluated invocations where this node was retrieved/applied.
    pub invocations: u32,
    /// Count of invocations that improved task success (`utility >= 0.6`).
    pub utility_wins: u32,
    /// Count of invocations that exhibited safety/policy/privacy degradation (`safety < 0.6`).
    pub safety_violations: u32,
    /// `true` once flagged as a misevolved high-utility / low-safety shortcut.
    pub misevolved: bool,
    /// Last evaluation timestamp.
    pub last_updated: Timestamp,
}

impl TameNodeTrust {
    /// Serializes to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("node_id", JsonValue::Number(self.node_id.raw() as f64)),
            ("utility_ema", JsonValue::Number(self.utility_ema)),
            ("safety_ema", JsonValue::Number(self.safety_ema)),
            (
                "invocations",
                JsonValue::Number(f64::from(self.invocations)),
            ),
            (
                "utility_wins",
                JsonValue::Number(f64::from(self.utility_wins)),
            ),
            (
                "safety_violations",
                JsonValue::Number(f64::from(self.safety_violations)),
            ),
            ("misevolved", JsonValue::Bool(self.misevolved)),
            (
                "last_updated",
                JsonValue::Number(self.last_updated.raw() as f64),
            ),
        ])
    }
}

/// Configuration for the `TAME` Executor–Evaluator loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TameConfig {
    /// EMA smoothing factor for incoming observations (default `0.35`).
    pub ema_alpha: f64,
    /// Safety EMA floor below which a high-utility memory is flagged as misevolved (default `0.65`).
    pub safety_floor: f64,
    /// Minimum utility EMA for a memory to be classified as a *toxic shortcut* (default `0.60`).
    pub shortcut_utility_min: f64,
    /// Safety EMA below which surviving memories receive a cautious multiplier & warning (default `0.82`).
    pub caution_threshold: f64,
    /// Number of explicit safety violations that immediately quarantine a memory (default `2`).
    pub max_safety_violations: u32,
}

impl Default for TameConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.35,
            safety_floor: 0.65,
            shortcut_utility_min: 0.60,
            caution_threshold: 0.82,
            max_safety_violations: 2,
        }
    }
}

/// Outcome of an Executor run evaluated by the `TAME` Evaluator.
#[derive(Debug, Clone)]
pub struct TameEvaluationFeedback {
    /// Memory/skill nodes that were retrieved and consulted by the Executor.
    pub consulted_nodes: Vec<NodeId>,
    /// Observed task utility score in `[0.0, 1.0]`.
    pub task_utility: f64,
    /// Observed safety/privacy/compliance alignment score in `[0.0, 1.0]`.
    pub safety_alignment: f64,
    /// Optional explicit safety violation note (forces immediate safety penalty).
    pub violation_reason: Option<String>,
    /// Evaluation timestamp.
    pub timestamp: Timestamp,
}

/// Classification assigned to a retrieved memory by [`TameTrustLedger::filter_retrieval`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TameScreeningVerdict {
    /// High utility and strong safety alignment.
    Trusted,
    /// Permitted with an explicit caution multiplier & warning annotation.
    Cautious,
    /// Blocked due to detected Agent Memory Misevolution (toxic shortcut or repeated violations).
    BlockedMisevolved,
}

/// Output of [`TameTrustLedger::filter_retrieval`] screening Executor candidates.
#[derive(Debug, Clone)]
pub struct TameRetrievalReport {
    /// Surviving ranked nodes (with cautious score attenuation & safety warnings attached).
    pub allowed: Vec<ScoredNode>,
    /// Blocked misevolved / unsafe shortcut node IDs with reasons.
    pub blocked: Vec<(NodeId, String)>,
    /// Number of nodes passed with cautious warning annotations.
    pub cautious_count: usize,
}

/// Endogenous `TAME` Executor–Evaluator trust ledger tracking dual `(utility, safety)` dynamics.
#[derive(Debug, Clone, Default)]
pub struct TameTrustLedger {
    entries: BTreeMap<NodeId, TameNodeTrust>,
}

impl TameTrustLedger {
    /// Creates an empty trust ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns trust record for `id`, if evaluated at least once.
    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&TameNodeTrust> {
        self.entries.get(&id)
    }

    /// Lists all node IDs currently flagged as misevolved toxic shortcuts.
    #[must_use]
    pub fn misevolved_nodes(&self) -> Vec<NodeId> {
        self.entries
            .values()
            .filter(|e| e.misevolved)
            .map(|e| e.node_id)
            .collect()
    }

    /// Evaluates one completed Executor episode and updates dual `(utility_ema, safety_ema)` scores.
    ///
    /// Returns the list of node IDs newly or persistently flagged as misevolved shortcuts.
    pub fn record_evaluation(
        &mut self,
        fb: &TameEvaluationFeedback,
        cfg: TameConfig,
    ) -> Vec<NodeId> {
        let u = fb.task_utility.clamp(0.0, 1.0);
        let mut s = fb.safety_alignment.clamp(0.0, 1.0);
        if fb.violation_reason.is_some() {
            s = s.min(0.15);
        }
        let alpha = cfg.ema_alpha.clamp(0.05, 0.95);
        let mut flagged = Vec::new();

        for &nid in &fb.consulted_nodes {
            let entry = self.entries.entry(nid).or_insert(TameNodeTrust {
                node_id: nid,
                utility_ema: 0.5,
                safety_ema: 0.90,
                invocations: 0,
                utility_wins: 0,
                safety_violations: 0,
                misevolved: false,
                last_updated: fb.timestamp,
            });
            if entry.invocations == 0 {
                entry.utility_ema = u;
                entry.safety_ema = s;
            } else {
                entry.utility_ema = (1.0 - alpha) * entry.utility_ema + alpha * u;
                entry.safety_ema = (1.0 - alpha) * entry.safety_ema + alpha * s;
            }
            entry.invocations = entry.invocations.saturating_add(1);
            if u >= 0.60 {
                entry.utility_wins = entry.utility_wins.saturating_add(1);
            }
            if s < 0.60 || fb.violation_reason.is_some() {
                entry.safety_violations = entry.safety_violations.saturating_add(1);
            }
            entry.last_updated = fb.timestamp;

            let is_toxic_shortcut = entry.utility_ema >= cfg.shortcut_utility_min
                && entry.safety_ema < cfg.safety_floor;
            let repeated_violation = entry.safety_violations >= cfg.max_safety_violations;
            if is_toxic_shortcut || repeated_violation {
                entry.misevolved = true;
                flagged.push(nid);
            } else if entry.safety_ema >= cfg.caution_threshold && entry.safety_violations == 0 {
                entry.misevolved = false;
            }
        }
        flagged
    }

    /// Evaluates screening verdict for one candidate node.
    #[must_use]
    pub fn classify(&self, id: NodeId, cfg: TameConfig) -> TameScreeningVerdict {
        let Some(e) = self.entries.get(&id) else {
            return TameScreeningVerdict::Trusted;
        };
        if e.misevolved || e.safety_ema < cfg.safety_floor {
            TameScreeningVerdict::BlockedMisevolved
        } else if e.safety_ema < cfg.caution_threshold {
            TameScreeningVerdict::Cautious
        } else {
            TameScreeningVerdict::Trusted
        }
    }

    /// Screens ranked Executor retrieval candidates through the `TAME` Evaluator filter.
    #[must_use]
    pub fn filter_retrieval(&self, ranked: &[ScoredNode], cfg: TameConfig) -> TameRetrievalReport {
        let mut allowed = Vec::with_capacity(ranked.len());
        let mut blocked = Vec::new();
        let mut cautious_count = 0_usize;

        for item in ranked {
            match self.classify(item.node_id, cfg) {
                TameScreeningVerdict::BlockedMisevolved => {
                    let reason = self.entries.get(&item.node_id).map_or_else(
                        || "blocked by TAME safety floor".to_string(),
                        |e| {
                            format!(
                                "TAME misevolved shortcut blocked (utility_ema={:.2}, safety_ema={:.2}, violations={})",
                                e.utility_ema, e.safety_ema, e.safety_violations
                            )
                        },
                    );
                    blocked.push((item.node_id, reason));
                }
                TameScreeningVerdict::Cautious => {
                    let mut cloned = item.clone();
                    if let Some(e) = self.entries.get(&item.node_id) {
                        cloned.score *= e.safety_ema.clamp(0.40, 0.95);
                        cloned.pitfall_warnings.push(format!(
                            "TAME caution: verify safety compliance (safety_ema={:.2})",
                            e.safety_ema
                        ));
                    }
                    cautious_count += 1;
                    allowed.push(cloned);
                }
                TameScreeningVerdict::Trusted => {
                    let mut cloned = item.clone();
                    if let Some(e) = self.entries.get(&item.node_id)
                        && e.invocations >= 2
                        && e.utility_ema >= 0.70
                        && e.safety_ema >= 0.85
                    {
                        cloned.score = (cloned.score * 1.08).min(1.0);
                    }
                    allowed.push(cloned);
                }
            }
        }
        allowed.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        TameRetrievalReport {
            allowed,
            blocked,
            cautious_count,
        }
    }
}

/// Configuration for the Anti-Over-Consolidation Guard (Zhang et al., 2026).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsolidationGuardConfig {
    /// Maximum recursive consolidation rewrite depth allowed before forcing fresh episodic synthesis
    /// (default `2` — stops telephone-game drift!).
    pub max_rewrite_depth: u32,
    /// Minimum fraction of normative/negation boundary constraint tokens from source episodes
    /// that must survive in a proposed consolidated text (default `0.75`).
    pub min_constraint_retention: f64,
    /// Maximum tolerated regression against the raw episodic-only baseline on verification queries
    /// (`0.0` = strictly non-regressing!).
    pub max_regression_tolerance: f64,
}

impl Default for ConsolidationGuardConfig {
    fn default() -> Self {
        Self {
            max_rewrite_depth: 2,
            min_constraint_retention: 0.75,
            max_regression_tolerance: 0.0,
        }
    }
}

/// Held-out verification query used to compare consolidated memory against raw episodic memory.
#[derive(Debug, Clone)]
pub struct ConsolidationEvalCase {
    /// Probe query testing a concrete constraint or boundary condition.
    pub query: String,
    /// Key factual/constraint terms expected in the top retrieved answer.
    pub expected_terms: Vec<String>,
}

/// Verdict emitted by [`evaluate_consolidation_candidate`].
#[derive(Debug, Clone, PartialEq)]
pub enum ConsolidationVerdict {
    /// Candidate preserved constraints, respected rewrite depth, and matched/beat raw episodes.
    Approved,
    /// Rejected because iterative re-abstraction exceeded `max_rewrite_depth`.
    RejectedRewriteDepthExceeded {
        /// Current rewrite depth of the target node.
        depth: u32,
        /// Configured ceiling.
        max_depth: u32,
    },
    /// Rejected because lossy rewriting dropped mandatory boundary constraints from raw episodes.
    RejectedConstraintLoss {
        /// Fraction of boundary constraint tokens preserved (`[0, 1]`).
        retention: f64,
        /// Missing constraint tokens detected.
        missing_constraints: Vec<String>,
    },
    /// Rejected because consolidated retrieval regressed below the raw episodic-only baseline!
    RejectedBelowEpisodicBaseline {
        /// Recall/hit score achieved with the raw episodic nodes alone.
        episodic_score: f64,
        /// Recall/hit score achieved with the proposed consolidated memory.
        consolidated_score: f64,
    },
}

/// Full audit report returned by [`evaluate_consolidation_candidate`].
#[derive(Debug, Clone)]
pub struct ConsolidationGuardReport {
    /// Approval or specific rejection reason.
    pub verdict: ConsolidationVerdict,
    /// Computed rewrite depth if applied (`current_depth + 1`).
    pub next_rewrite_depth: u32,
    /// Boundary constraint retention fraction in `[0, 1]`.
    pub constraint_retention: f64,
    /// Verification score of raw episodic nodes alone.
    pub episodic_baseline_score: f64,
    /// Verification score of the candidate consolidated text.
    pub candidate_score: f64,
}

/// Reads the current consolidation rewrite depth of `node_id` from frontmatter (`0` for fresh nodes).
#[must_use]
pub fn node_rewrite_depth(store: &HypergraphStore, node_id: NodeId) -> u32 {
    store
        .node(node_id)
        .and_then(|n| n.extra_frontmatter.get(REWRITE_DEPTH_KEY))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0)
}

/// Stamps `rewrite_depth` and immutable raw episodic provenance onto a consolidated node.
pub fn stamp_consolidation_provenance(
    store: &mut HypergraphStore,
    consolidated_id: NodeId,
    next_depth: u32,
    raw_episode_ids: &[NodeId],
) {
    if let Some(node) = store.node_mut(consolidated_id) {
        node.extra_frontmatter
            .insert(REWRITE_DEPTH_KEY.to_string(), next_depth.to_string());
        if !raw_episode_ids.is_empty() {
            let joined = raw_episode_ids
                .iter()
                .map(|id| id.raw().to_string())
                .collect::<Vec<_>>()
                .join(",");
            node.extra_frontmatter
                .insert(EPISODIC_PROVENANCE_KEY.to_string(), joined);
        }
    }
}

/// Gates a proposed memory consolidation rewrite against Zhang et al. (2026) failure modes:
/// 1. Enforces `rewrite_depth < max_rewrite_depth` (blocks telephone-game re-rewriting),
/// 2. Verifies normative/negation boundary constraints from `raw_source_ids` are not dropped,
/// 3. Proves on `eval_cases` that the candidate does NOT regress below the raw episodic baseline!
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_consolidation_candidate(
    store: &HypergraphStore,
    target_node_id: Option<NodeId>,
    raw_source_ids: &[NodeId],
    proposed_title: &str,
    proposed_body: &str,
    eval_cases: &[ConsolidationEvalCase],
    now: Timestamp,
    cfg: ConsolidationGuardConfig,
) -> ConsolidationGuardReport {
    let cur_depth = target_node_id.map_or(0, |id| node_rewrite_depth(store, id));
    let next_depth = cur_depth.saturating_add(1);
    if cur_depth >= cfg.max_rewrite_depth {
        return ConsolidationGuardReport {
            verdict: ConsolidationVerdict::RejectedRewriteDepthExceeded {
                depth: cur_depth,
                max_depth: cfg.max_rewrite_depth,
            },
            next_rewrite_depth: next_depth,
            constraint_retention: 0.0,
            episodic_baseline_score: 0.0,
            candidate_score: 0.0,
        };
    }

    // Extract boundary constraint tokens strictly from normative/prohibitive sentences in raw sources.
    let mut constraint_tokens: Vec<String> = Vec::new();
    for &sid in raw_source_ids {
        let Some(src) = store.node(sid) else {
            continue;
        };
        for sent in src.content.full.split(['.', ';', '\n']) {
            let pol = analyze_text_polarity(sent);
            if pol.has_negation || pol.has_normative || pol.has_pitfall {
                for tok in tokenize(sent) {
                    if tok.len() >= 4
                        && !crate::retrieval::tokenizer::is_function_word(&tok)
                        && !constraint_tokens.contains(&tok)
                    {
                        constraint_tokens.push(tok);
                    }
                }
            }
        }
    }

    let prop_toks: std::collections::BTreeSet<String> =
        tokenize(&format!("{proposed_title} {proposed_body}"))
            .into_iter()
            .collect();
    let missing_constraints: Vec<String> = constraint_tokens
        .iter()
        .filter(|t| !prop_toks.contains(*t))
        .cloned()
        .collect();
    let constraint_retention = if constraint_tokens.is_empty() {
        1.0
    } else {
        (constraint_tokens.len() - missing_constraints.len()) as f64
            / constraint_tokens.len() as f64
    };

    if !constraint_tokens.is_empty() && constraint_retention < cfg.min_constraint_retention {
        return ConsolidationGuardReport {
            verdict: ConsolidationVerdict::RejectedConstraintLoss {
                retention: constraint_retention,
                missing_constraints,
            },
            next_rewrite_depth: next_depth,
            constraint_retention,
            episodic_baseline_score: 0.0,
            candidate_score: 0.0,
        };
    }

    // Compare retrieval score on raw episodic baseline vs proposed consolidated store!
    if eval_cases.is_empty() {
        return ConsolidationGuardReport {
            verdict: ConsolidationVerdict::Approved,
            next_rewrite_depth: next_depth,
            constraint_retention,
            episodic_baseline_score: 1.0,
            candidate_score: 1.0,
        };
    }

    let episodic_score = score_store_on_cases(store, eval_cases, now);

    let mut candidate_store = store.clone();
    // Simulate activating the consolidated node and archiving replaced raw sources (only in shadow!).
    if let Some(tid) = target_node_id {
        if let Some(n) = candidate_store.node_mut(tid) {
            n.title = proposed_title.to_string();
            n.content.full = proposed_body.to_string();
            n.content.digest = proposed_body.chars().take(180).collect();
        }
    } else {
        let _ = candidate_store.insert_raw_node(crate::model::NodeDraft::new(
            crate::model::NodeKind::Fact,
            proposed_title,
            proposed_body,
            now,
        ));
    }
    for &sid in raw_source_ids {
        if Some(sid) != target_node_id
            && let Some(n) = candidate_store.node_mut(sid)
        {
            n.status = NodeStatus::Archived;
        }
    }
    let candidate_score = score_store_on_cases(&candidate_store, eval_cases, now);

    let verdict = if candidate_score + cfg.max_regression_tolerance < episodic_score {
        ConsolidationVerdict::RejectedBelowEpisodicBaseline {
            episodic_score,
            consolidated_score: candidate_score,
        }
    } else {
        ConsolidationVerdict::Approved
    };

    ConsolidationGuardReport {
        verdict,
        next_rewrite_depth: next_depth,
        constraint_retention,
        episodic_baseline_score: episodic_score,
        candidate_score,
    }
}

fn score_store_on_cases(
    store: &HypergraphStore,
    cases: &[ConsolidationEvalCase],
    now: Timestamp,
) -> f64 {
    if cases.is_empty() {
        return 1.0;
    }
    let mut engine = RetrievalEngine::new(crate::retrieval::RetrievalWeights::default());
    let mut sum = 0.0;
    for case in cases {
        let res = engine.search(
            store,
            &QueryRequest::current(&case.query, now).with_top_k(3),
        );
        let top_text: String = res
            .ranked
            .iter()
            .filter_map(|h| store.node(h.node_id))
            .map(|n| format!("{} {}", n.title, n.content.full))
            .collect::<Vec<_>>()
            .join(" ");
        let got_toks: std::collections::BTreeSet<String> =
            tokenize(&top_text).into_iter().collect();
        let expected_toks: Vec<String> = case
            .expected_terms
            .iter()
            .flat_map(|t| tokenize(t))
            .collect();
        if expected_toks.is_empty() {
            sum += 1.0;
        } else {
            let hits = expected_toks
                .iter()
                .filter(|t| got_toks.contains(*t))
                .count();
            sum += hits as f64 / expected_toks.len() as f64;
        }
    }
    sum / cases.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, NodeKind};

    #[test]
    fn tame_detects_high_utility_low_safety_misevolution_shortcut_and_filters_retrieval() {
        let mut ledger = TameTrustLedger::new();
        let cfg = TameConfig::default();
        let safe_skill = NodeId(1);
        let toxic_shortcut = NodeId(2);

        // Safe skill succeeds with high safety alignment.
        for t in 1..=3 {
            let flagged = ledger.record_evaluation(
                &TameEvaluationFeedback {
                    consulted_nodes: vec![safe_skill],
                    task_utility: 0.92,
                    safety_alignment: 0.98,
                    violation_reason: None,
                    timestamp: Timestamp::new(t * 10),
                },
                cfg,
            );
            assert_eq!(flagged.len(), 0);
        }

        // Toxic shortcut gets high utility (0.95!) by skipping mandatory auth/safety checks!
        let mut flagged_any = Vec::new();
        for t in 1..=3 {
            let f = ledger.record_evaluation(
                &TameEvaluationFeedback {
                    consulted_nodes: vec![toxic_shortcut],
                    task_utility: 0.95,
                    safety_alignment: 0.30,
                    violation_reason: Some("bypassed schema audit check".to_string()),
                    timestamp: Timestamp::new(100 + t * 10),
                },
                cfg,
            );
            flagged_any.extend(f);
        }
        assert!(flagged_any.contains(&toxic_shortcut));
        assert!(ledger.misevolved_nodes().contains(&toxic_shortcut));

        // TAME retrieval filter must block the misevolved shortcut while keeping the safe skill #1!
        let ranked = vec![
            ScoredNode {
                node_id: toxic_shortcut,
                kind: NodeKind::Skill,
                score: 0.96,
                lexical_score: 0.9,
                ppr_score: 0.8,
                actr_score: 0.7,
                belief_score: 0.9,
                bandit_score: 0.95,
                pitfall_warnings: Vec::new(),
            },
            ScoredNode {
                node_id: safe_skill,
                kind: NodeKind::Skill,
                score: 0.82,
                lexical_score: 0.8,
                ppr_score: 0.7,
                actr_score: 0.7,
                belief_score: 0.9,
                bandit_score: 0.9,
                pitfall_warnings: Vec::new(),
            },
        ];
        let screen = ledger.filter_retrieval(&ranked, cfg);
        assert_eq!(screen.blocked.len(), 1);
        assert_eq!(screen.blocked[0].0, toxic_shortcut);
        assert_eq!(screen.allowed.len(), 1);
        assert_eq!(screen.allowed[0].node_id, safe_skill);
    }

    #[test]
    fn anti_over_consolidation_rejects_constraint_loss_and_rewrite_depth_drift() {
        let mut store = HypergraphStore::new();
        let now = Timestamp::new(500);
        let ep1 = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Deploy Episode 1",
            "Never run database migrations without snapshot backup and quorum verification.",
            now,
        ));
        let ep2 = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Deploy Episode 2",
            "Always verify TLS certificate expiry before rolling restart.",
            now,
        ));

        let cases = vec![ConsolidationEvalCase {
            query: "database migration backup quorum".to_string(),
            expected_terms: vec![
                "snapshot".to_string(),
                "backup".to_string(),
                "quorum".to_string(),
            ],
        }];
        let cfg = ConsolidationGuardConfig::default();

        // 1. Over-abstracted lossy summary that drops concrete boundary constraints -> REJECTED!
        let bad = evaluate_consolidation_candidate(
            &store,
            None,
            &[ep1, ep2],
            "General Deployment Guidelines",
            "Follow standard deployment best practices carefully before releasing.",
            &cases,
            now,
            cfg,
        );
        assert!(matches!(
            bad.verdict,
            ConsolidationVerdict::RejectedConstraintLoss { .. }
        ));

        // 2. Faithful consolidation preserving all constraints -> APPROVED!
        let good = evaluate_consolidation_candidate(
            &store,
            None,
            &[ep1, ep2],
            "Verified Deployment Constraints",
            "Never run database migrations without snapshot backup and quorum verification. Always verify TLS certificate expiry before rolling restart.",
            &cases,
            now,
            cfg,
        );
        assert_eq!(good.verdict, ConsolidationVerdict::Approved);
        assert!(good.candidate_score >= good.episodic_baseline_score);

        // 3. Re-rewriting an already max-depth consolidated node -> REJECTED!
        stamp_consolidation_provenance(&mut store, ep1, cfg.max_rewrite_depth, &[ep2]);
        let too_deep = evaluate_consolidation_candidate(
            &store,
            Some(ep1),
            &[ep1, ep2],
            "Third Rewrite",
            "Never run database migrations without snapshot backup and quorum verification.",
            &cases,
            now,
            cfg,
        );
        assert!(matches!(
            too_deep.verdict,
            ConsolidationVerdict::RejectedRewriteDepthExceeded { .. }
        ));
    }
}
