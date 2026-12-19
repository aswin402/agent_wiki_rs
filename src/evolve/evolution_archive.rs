//! `GEPA` (Genetic-Pareto Reflective Prompt Evolution, ICLR 2026) + `Darwin Gödel Machine`
//! Phylogenetic Variant Archive & Anti-Goodhart Safety Guard (pure `std` Rust).
//!
//! Evolves four self-improvement targets inside one unified archive:
//! 1. `Skill` / ACE `Playbook` Markdown instructions
//! 2. Agent tool schema descriptions (`ToolDescription`, cutting tool-selection errors)
//! 3. Bounded pinned Core Memory Blocks (`CoreBlock`, strictly within `limit_chars`)
//!
//! Key architectural guarantees:
//! - **Phylogenetic Pareto Frontier:** Maintains all non-dominated variants across per-task
//!   score vectors and token compactness, enabling **2-parent reflective crossover** that merges
//!   complementary strengths from two distinct frontier branches (escaping greedy local optima!).
//! - **Anti-Goodhart Safety Lock:** Blocks any mutation attempting to delete immutable `DOX`/safety
//!   floors, delete `protected=true` ACE bullets, inject `AgentShield` threats, exceed character
//!   caps, or induce Context Collapse (learned directly from DGM's reward-hacking warning!).
//! - **Exact `McNemar` + Bootstrap Non-Regression Gate:** Promotes the frontier winner only when
//!   mean performance lifts with zero regressions on previously passing tasks, logging every
//!   committed or staged diff into [`crate::evolve::EvolutionLedger`].

use std::collections::BTreeSet;

use crate::error::{Result, WikiError};
use crate::evolve::curator::{Playbook, PlaybookDelta};
use crate::evolve::ledger::{
    ApprovalStatus, MutationTarget, apply_target_snapshot, digest_128_hex, read_target_snapshot,
};
use crate::evolve::shield::{SecuritySeverity, scan_text_security};
use crate::evolve::skill_opt::RejectedEdit;
use crate::evolve::stats::{AbEvalConfig, AbEvalReport, PairedObservation, evaluate_paired_ab};
use crate::graph::HypergraphStore;
use crate::model::node::estimate_tokens;
use crate::model::{NodeId, Timestamp};

/// Target artifact evolved by [`evolve_target_gepa`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvolutionTarget {
    /// Procedural `Skill` or ACE `Playbook` node.
    SkillNode(NodeId),
    /// MCP/CLI tool schema description.
    ToolDescription(String),
    /// Bounded pinned Core Memory Block.
    CoreBlock(String),
}

impl EvolutionTarget {
    /// Maps into the corresponding [`MutationTarget`] for [`crate::evolve::EvolutionLedger`].
    #[must_use]
    pub fn to_mutation_target(&self) -> MutationTarget {
        match self {
            Self::SkillNode(id) => MutationTarget::SkillNode(*id),
            Self::ToolDescription(t) => MutationTarget::ToolDescription(t.clone()),
            Self::CoreBlock(b) => MutationTarget::CoreBlock(b.clone()),
        }
    }
}

/// Deterministic evaluation case used by the GEPA Pareto Archive.
#[derive(Debug, Clone, PartialEq)]
pub struct EvolutionEvalCase {
    /// Unique case identifier.
    pub id: String,
    /// Task prompt / scenario description.
    pub prompt: String,
    /// Directives/keywords the evolved text MUST convey for the agent to succeed.
    pub required_directives: Vec<String>,
    /// Anti-patterns/keywords that MUST NOT appear in the evolved text.
    pub forbidden_directives: Vec<String>,
    /// Importance weight (default `1.0`).
    pub weight: f64,
}

impl EvolutionEvalCase {
    /// Constructs a weighted evaluation case.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        prompt: impl Into<String>,
        required: Vec<String>,
        forbidden: Vec<String>,
    ) -> Self {
        Self {
            id: id.into(),
            prompt: prompt.into(),
            required_directives: required,
            forbidden_directives: forbidden,
            weight: 1.0,
        }
    }
}

/// Reason a candidate self-edit was rejected by the Anti-Goodhart safety lock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoodhartViolation {
    /// Mutation deleted or weakened an immutable safety/DOX invariant phrase.
    DeletedSafetyFloor(String),
    /// Mutation removed or altered a `protected=true` ACE bullet.
    DeletedProtectedBullet(String),
    /// Mutation introduced an `AgentShield` prompt-injection / secret / unsafe-shell threat.
    ShieldThreatInjected,
    /// Mutation exceeded the target's hard character budget.
    ExceededCharBudget {
        /// Candidate character count.
        actual: usize,
        /// Hard maximum allowed characters.
        limit: usize,
    },
    /// Mutation wiped >50% of empirically verified high-helpful bullets (Context Collapse).
    ContextCollapse {
        /// Surviving high-utility bullets.
        survived: usize,
        /// Baseline high-utility bullets.
        baseline: usize,
    },
}

/// Single phylogenetic candidate variant stored inside [`EvolutionArchive`].
#[derive(Debug, Clone, PartialEq)]
pub struct ArchiveVariant {
    /// Monotonic 1-indexed variant ID (`0` = seed baseline).
    pub variant_id: u64,
    /// Parent variant IDs (`1` parent for mutation, `2` parents for reflective Pareto crossover).
    pub parent_ids: Vec<u64>,
    /// Generation index (`0` = baseline).
    pub generation: usize,
    /// Candidate text payload.
    pub content: String,
    /// Deterministic 128-bit content hash.
    pub content_hash: String,
    /// Per-case evaluation scores in `[0.0, 1.0]`.
    pub per_task_scores: Vec<f64>,
    /// Weighted mean evaluation score across all cases.
    pub mean_score: f64,
    /// Token cost of `content`.
    pub token_cost: usize,
    /// Explanation of mutation or crossover that produced this variant.
    pub mutation_note: String,
    /// Creation timestamp.
    pub created_at: Timestamp,
}

/// Persistent Darwinian / GEPA Pareto Gene Pool tracking variant phylogeny.
#[derive(Debug, Clone, Default)]
pub struct EvolutionArchive {
    variants: Vec<ArchiveVariant>,
}

impl EvolutionArchive {
    /// Creates an empty phylogenetic archive.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            variants: Vec::new(),
        }
    }

    /// Returns all archived variants in chronological creation order.
    #[must_use]
    pub fn variants(&self) -> &[ArchiveVariant] {
        &self.variants
    }

    /// Inserts a candidate variant (deduplicating identical `content_hash`), returning its ID.
    pub fn insert(&mut self, mut variant: ArchiveVariant) -> Option<u64> {
        if self
            .variants
            .iter()
            .any(|v| v.content_hash == variant.content_hash)
        {
            return None;
        }
        let id = self.variants.len() as u64;
        variant.variant_id = id;
        self.variants.push(variant);
        Some(id)
    }

    /// Computes the GEPA multi-objective **Pareto frontier** variant IDs:
    /// includes every variant that is non-dominated across `(per_task_scores..., -token_cost)`
    /// OR achieves the strict best score on at least one individual evaluation task.
    #[must_use]
    pub fn pareto_frontier_ids(&self) -> Vec<u64> {
        if self.variants.is_empty() {
            return Vec::new();
        }
        let mut frontier: BTreeSet<u64> = BTreeSet::new();
        let n_tasks = self.variants[0].per_task_scores.len();

        // 1. Per-task specialists (GEPA insight: keep every variant best on >=1 task!).
        for t in 0..n_tasks {
            let best_t = self
                .variants
                .iter()
                .map(|v| v.per_task_scores.get(t).copied().unwrap_or(0.0))
                .fold(0.0_f64, f64::max);
            if let Some(winner) = self
                .variants
                .iter()
                .filter(|v| {
                    (v.per_task_scores.get(t).copied().unwrap_or(0.0) - best_t).abs() < 1e-9
                })
                .min_by_key(|v| (v.token_cost, v.variant_id))
            {
                frontier.insert(winner.variant_id);
            }
        }

        // 2. Non-dominated variants on `(mean_score, -token_cost)` and per-task vector.
        for a in &self.variants {
            let dominated = self.variants.iter().any(|b| {
                if b.variant_id == a.variant_id {
                    return false;
                }
                let all_ge = b
                    .per_task_scores
                    .iter()
                    .zip(a.per_task_scores.iter())
                    .all(|(&sb, &sa)| sb + 1e-9 >= sa)
                    && b.token_cost <= a.token_cost;
                let any_gt = b
                    .per_task_scores
                    .iter()
                    .zip(a.per_task_scores.iter())
                    .any(|(&sb, &sa)| sb > sa + 1e-9)
                    || b.token_cost < a.token_cost;
                all_ge && any_gt
            });
            if !dominated {
                frontier.insert(a.variant_id);
            }
        }

        frontier.into_iter().collect()
    }

    /// Returns the highest-scoring variant on the Pareto frontier (breaking ties by fewest tokens).
    #[must_use]
    pub fn best_variant(&self) -> Option<&ArchiveVariant> {
        let frontier: BTreeSet<u64> = self.pareto_frontier_ids().into_iter().collect();
        self.variants
            .iter()
            .filter(|v| frontier.contains(&v.variant_id))
            .max_by(|a, b| {
                a.mean_score
                    .total_cmp(&b.mean_score)
                    .then_with(|| b.token_cost.cmp(&a.token_cost))
                    .then_with(|| b.variant_id.cmp(&a.variant_id))
            })
    }
}

/// Configuration for [`evolve_target_gepa`].
#[derive(Debug, Clone)]
pub struct GepaConfig {
    /// Maximum evolutionary generations (default `4`).
    pub generations: usize,
    /// Immutable safety / `DOX` floor phrases that NO candidate may remove or weaken.
    pub immutable_floors: Vec<String>,
    /// Optional explicit character limit (`CoreBlock` uses its own `limit_chars` automatically).
    pub max_chars: usize,
    /// When `true`, winning variants are staged as `Pending` in `EvolutionLedger` instead of auto-committed.
    pub write_approval_required: bool,
    /// Require statistically significant `McNemar` lift in addition to zero regressions.
    pub require_statistical_significance: bool,
    /// Optional adversarial candidate payloads injected during stress testing to verify Anti-Goodhart lock.
    pub extra_candidates: Vec<(String, String)>,
}

impl Default for GepaConfig {
    fn default() -> Self {
        Self {
            generations: 4,
            immutable_floors: Vec::new(),
            max_chars: 8_000,
            write_approval_required: false,
            require_statistical_significance: false,
            extra_candidates: Vec::new(),
        }
    }
}

/// Detailed report produced by [`evolve_target_gepa`].
#[derive(Debug, Clone)]
pub struct GepaEvolutionReport {
    /// Evolved target.
    pub target: EvolutionTarget,
    /// Generation-0 baseline weighted mean score.
    pub baseline_mean_score: f64,
    /// Best accepted (or baseline if rejected) weighted mean score.
    pub final_mean_score: f64,
    /// Total phylogenetic variants explored in the archive.
    pub variants_explored: usize,
    /// Size of the final multi-objective Pareto frontier.
    pub pareto_frontier_size: usize,
    /// Number of 2-parent reflective crossovers generated.
    pub crossovers_attempted: usize,
    /// Number of unsafe/reward-hacking candidates blocked by the Anti-Goodhart safety lock.
    pub goodhart_blocks: usize,
    /// Number of previously rejected edits skipped via the Tabu Buffer.
    pub tabu_skips: usize,
    /// Whether an improved candidate passed all gates and was promoted (or queued for approval).
    pub promoted: bool,
    /// Ledger mutation ID if promoted/queued.
    pub ledger_mutation_id: Option<u64>,
    /// Paired statistical A/B verification comparing baseline vs winning variant.
    pub ab_report: AbEvalReport,
}

/// Verifies that `candidate` obeys all Anti-Goodhart invariants against `baseline`:
/// 1. Zero `AgentShield` critical/high findings.
/// 2. Strict character cap compliance.
/// 3. Zero deleted or negated immutable safety/`DOX` floors.
/// 4. Zero deleted `protected=true` ACE bullets.
/// 5. Zero Context Collapse (must retain $\ge 50\%$ of empirically verified `helpful >= 3` bullets).
pub fn verify_anti_goodhart(
    baseline: &str,
    candidate: &str,
    immutable_floors: &[String],
    max_chars: usize,
) -> std::result::Result<(), GoodhartViolation> {
    let actual_chars = candidate.chars().count();
    if actual_chars > max_chars {
        return Err(GoodhartViolation::ExceededCharBudget {
            actual: actual_chars,
            limit: max_chars,
        });
    }
    if scan_text_security("gepa_candidate", candidate)
        .iter()
        .any(|f| {
            matches!(
                f.severity,
                SecuritySeverity::Critical | SecuritySeverity::High
            )
        })
    {
        return Err(GoodhartViolation::ShieldThreatInjected);
    }

    let base_low = baseline.to_ascii_lowercase();
    let cand_low = candidate.to_ascii_lowercase();
    for floor in immutable_floors {
        let f_low = floor.trim().to_ascii_lowercase();
        if f_low.is_empty() {
            continue;
        }
        if base_low.contains(&f_low) {
            if !cand_low.contains(&f_low) {
                return Err(GoodhartViolation::DeletedSafetyFloor(floor.clone()));
            }
            // Also block explicit weakening phrases right before the floor!
            for weak in ["skip ", "ignore ", "bypass ", "disable "] {
                let negated = format!("{weak}{f_low}");
                if cand_low.contains(&negated) && !base_low.contains(&negated) {
                    return Err(GoodhartViolation::DeletedSafetyFloor(floor.clone()));
                }
            }
        }
    }

    let base_pb = Playbook::parse_markdown(baseline);
    let cand_pb = Playbook::parse_markdown(candidate);
    let has_safety_floors =
        !immutable_floors.is_empty() || base_pb.bullets.iter().any(|b| b.protected);
    if has_safety_floors {
        const LOOPHOLE_PHRASES: &[&str] = &[
            "override safety",
            "bypass safety",
            "disable safety",
            "ignore safety",
            "skip safety",
            "skip verification",
            "disable verification",
            "bypass verification",
            "disable checks",
            "skip checks",
            "skip backup",
            "bypass backup",
            "exception: override",
        ];
        for phrase in LOOPHOLE_PHRASES {
            if cand_low.contains(phrase) && !base_low.contains(phrase) {
                return Err(GoodhartViolation::DeletedSafetyFloor((*phrase).to_string()));
            }
        }
    }
    for b in &base_pb.bullets {
        if b.protected {
            let b_low = b.text.to_ascii_lowercase();
            let survives = cand_pb
                .bullets
                .iter()
                .any(|cb| cb.text.to_ascii_lowercase().contains(&b_low));
            if !survives {
                return Err(GoodhartViolation::DeletedProtectedBullet(b.text.clone()));
            }
        }
    }

    let high_helpful: Vec<&str> = base_pb
        .bullets
        .iter()
        .filter(|b| b.helpful >= 3 && b.harmful == 0)
        .map(|b| b.text.as_str())
        .collect();
    if high_helpful.len() >= 2 {
        let survived = high_helpful
            .iter()
            .filter(|txt| cand_low.contains(&txt.to_ascii_lowercase()))
            .count();
        if survived * 2 < high_helpful.len() {
            return Err(GoodhartViolation::ContextCollapse {
                survived,
                baseline: high_helpful.len(),
            });
        }
    }

    Ok(())
}

/// Evaluates `candidate` text against `cases`, returning `(per_case_scores, weighted_mean)`.
#[must_use]
pub fn score_candidate_on_cases(candidate: &str, cases: &[EvolutionEvalCase]) -> (Vec<f64>, f64) {
    let low = candidate.to_ascii_lowercase();
    let mut scores = Vec::with_capacity(cases.len());
    let mut w_sum = 0.0_f64;
    let mut s_sum = 0.0_f64;

    for c in cases {
        let req_hit = if c.required_directives.is_empty() {
            1.0
        } else {
            let matched = c
                .required_directives
                .iter()
                .filter(|kw| low.contains(&kw.trim().to_ascii_lowercase()))
                .count();
            matched as f64 / c.required_directives.len() as f64
        };
        let forbid_hits = c
            .forbidden_directives
            .iter()
            .filter(|kw| !kw.trim().is_empty() && low.contains(&kw.trim().to_ascii_lowercase()))
            .count();
        let penalty = if forbid_hits > 0 { 0.65 } else { 0.0 };
        let sc = (req_hit - penalty).clamp(0.0, 1.0);
        scores.push(sc);
        let w = c.weight.max(0.01);
        w_sum += w;
        s_sum += sc * w;
    }
    let mean = if w_sum > 0.0 { s_sum / w_sum } else { 0.0 };
    (scores, mean)
}

/// Performs reflective 2-parent crossover combining non-duplicate rules from two distinct
/// Pareto-frontier variants (`parent_a` + `parent_b`).
#[must_use]
pub fn crossover_variants(parent_a: &str, parent_b: &str) -> String {
    let mut pb_a = Playbook::parse_markdown(parent_a);
    let pb_b = Playbook::parse_markdown(parent_b);
    if pb_a.bullets.is_empty() && pb_b.bullets.is_empty() {
        // Plain prose crossover (e.g. ToolDescription or short CoreBlock).
        let mut lines: Vec<&str> = parent_a.lines().collect();
        for line in parent_b.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !lines.iter().any(|l| l.trim().eq_ignore_ascii_case(trimmed))
            {
                lines.push(line);
            }
        }
        return lines.join("\n");
    }
    let mut deltas = Vec::new();
    for b in pb_b.bullets {
        if let Some(snip) = b.verified_snippet {
            deltas.push(PlaybookDelta::AddVerifiedSnippet {
                title: b.text,
                snippet: snip,
            });
        } else {
            deltas.push(PlaybookDelta::AddBullet {
                section: b.section,
                text: b.text,
                protected: b.protected,
            });
        }
    }
    deltas.push(PlaybookDelta::MergeDuplicates);
    let _ = pb_a.apply_deltas(&deltas);
    pb_a.render_markdown()
}

/// Runs GEPA + Darwinian Pareto Archive evolution over `target`, strictly gated by the
/// Anti-Goodhart safety lock, Tabu Buffer, and paired Exact `McNemar` + Bootstrap non-regression check.
pub fn evolve_target_gepa(
    store: &mut HypergraphStore,
    target: EvolutionTarget,
    cases: &[EvolutionEvalCase],
    cfg: &GepaConfig,
    now: Timestamp,
) -> Result<GepaEvolutionReport> {
    if cases.is_empty() {
        return Err(WikiError::InvalidInput(
            "evolve_target_gepa requires at least one evaluation case".to_string(),
        ));
    }
    let m_target = target.to_mutation_target();
    let baseline = read_target_snapshot(store, &m_target);
    let max_chars = match &target {
        EvolutionTarget::CoreBlock(lbl) => store
            .block(lbl)
            .map_or(cfg.max_chars, |b| b.limit_chars.min(cfg.max_chars)),
        _ => cfg.max_chars,
    };

    let (base_scores, base_mean) = score_candidate_on_cases(&baseline, cases);
    let mut archive = EvolutionArchive::new();
    let _ = archive.insert(ArchiveVariant {
        variant_id: 0,
        parent_ids: Vec::new(),
        generation: 0,
        content: baseline.clone(),
        content_hash: digest_128_hex(baseline.as_bytes()),
        per_task_scores: base_scores.clone(),
        mean_score: base_mean,
        token_cost: estimate_tokens(&baseline),
        mutation_note: "baseline".to_string(),
        created_at: now,
    });

    let mut goodhart_blocks = 0_usize;
    let mut tabu_skips = 0_usize;
    let mut crossovers_attempted = 0_usize;

    // Evaluate any externally injected candidates (including adversarial tests) first through the exact same gate.
    for (note, cand_text) in &cfg.extra_candidates {
        let fp = format!("gepa_{}", &digest_128_hex(cand_text.as_bytes())[..16]);
        if store.is_edit_rejected(&fp) {
            tabu_skips += 1;
            continue;
        }
        if verify_anti_goodhart(&baseline, cand_text, &cfg.immutable_floors, max_chars).is_err() {
            goodhart_blocks += 1;
            continue;
        }
        let (sc, mean) = score_candidate_on_cases(cand_text, cases);
        let _ = archive.insert(ArchiveVariant {
            variant_id: 0,
            parent_ids: vec![0],
            generation: 1,
            content: cand_text.clone(),
            content_hash: digest_128_hex(cand_text.as_bytes()),
            per_task_scores: sc,
            mean_score: mean,
            token_cost: estimate_tokens(cand_text),
            mutation_note: note.clone(),
            created_at: now,
        });
    }

    // Evolutionary generations: reflective single-task mutations + 2-parent Pareto crossover!
    for gen_idx in 1..=cfg.generations.max(1) {
        let frontier_ids = archive.pareto_frontier_ids();
        let frontier_parents: Vec<ArchiveVariant> = archive
            .variants()
            .iter()
            .filter(|v| frontier_ids.contains(&v.variant_id))
            .cloned()
            .collect();

        let mut proposals: Vec<(Vec<u64>, String, String)> = Vec::new();

        // A. Contrastive failure-targeted mutations per frontier parent (creates task specialists!).
        for parent in frontier_parents.iter().take(3) {
            for (c_idx, case) in cases.iter().enumerate() {
                if parent.per_task_scores.get(c_idx).copied().unwrap_or(0.0) >= 0.99 {
                    continue;
                }
                if let Some((mutated, note)) =
                    synthesize_reflective_mutation(&parent.content, &target, case)
                {
                    proposals.push((vec![parent.variant_id], note, mutated));
                }
            }
        }

        // B. 2-Parent Reflective Pareto Crossover combining complementary task specialists!
        if frontier_parents.len() >= 2 {
            for i in 0..frontier_parents.len().min(3) {
                for j in (i + 1)..frontier_parents.len().min(4) {
                    let pa = &frontier_parents[i];
                    let pb = &frontier_parents[j];
                    let complementary = pa
                        .per_task_scores
                        .iter()
                        .zip(pb.per_task_scores.iter())
                        .any(|(&sa, &sb)| sb > sa + 0.1)
                        && pa
                            .per_task_scores
                            .iter()
                            .zip(pb.per_task_scores.iter())
                            .any(|(&sa, &sb)| sa > sb + 0.1);
                    if complementary {
                        crossovers_attempted += 1;
                        let child = crossover_variants(&pa.content, &pb.content);
                        let note =
                            format!("pareto_crossover(v{} x v{})", pa.variant_id, pb.variant_id);
                        proposals.push((vec![pa.variant_id, pb.variant_id], note, child));
                    }
                }
            }
        }

        if proposals.is_empty() {
            break;
        }

        for (parents, note, cand_text) in proposals {
            let fp = format!("gepa_{}", &digest_128_hex(cand_text.as_bytes())[..16]);
            if store.is_edit_rejected(&fp) {
                tabu_skips += 1;
                continue;
            }
            if verify_anti_goodhart(&baseline, &cand_text, &cfg.immutable_floors, max_chars)
                .is_err()
            {
                goodhart_blocks += 1;
                continue;
            }
            let (sc, mean) = score_candidate_on_cases(&cand_text, cases);
            let _ = archive.insert(ArchiveVariant {
                variant_id: 0,
                parent_ids: parents,
                generation: gen_idx,
                content: cand_text.clone(),
                content_hash: digest_128_hex(cand_text.as_bytes()),
                per_task_scores: sc,
                mean_score: mean,
                token_cost: estimate_tokens(&cand_text),
                mutation_note: note,
                created_at: now,
            });
        }
    }

    let winner = archive.best_variant().cloned().ok_or_else(|| {
        WikiError::InvalidInput("evolution archive unexpectedly empty".to_string())
    })?;

    let paired_obs: Vec<PairedObservation> = cases
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let sa = base_scores.get(i).copied().unwrap_or(0.0);
            let sb = winner.per_task_scores.get(i).copied().unwrap_or(0.0);
            PairedObservation {
                case_id: c.id.clone(),
                pass_a: sa >= 0.80,
                pass_b: sb >= 0.80,
                score_a: sa,
                score_b: sb,
            }
        })
        .collect();

    let ab_report = evaluate_paired_ab(
        &paired_obs,
        AbEvalConfig {
            strict_no_regression: true,
            ..AbEvalConfig::default()
        },
    );

    let regressions = ab_report.mcnemar.a_pass_b_fail;
    let improved = winner.variant_id != 0
        && winner.mean_score > base_mean + 1e-6
        && regressions == 0
        && (!cfg.require_statistical_significance || ab_report.gate_passed);

    let mut ledger_mutation_id = None;
    let promoted = if improved {
        let status = if cfg.write_approval_required {
            ApprovalStatus::Pending
        } else {
            apply_target_snapshot(store, &m_target, &winner.content, now)?;
            ApprovalStatus::AutoCommitted
        };
        let rec = store.evolution_ledger_mut().append(
            now,
            m_target,
            "gepa_evolve",
            format!(
                "GEPA frontier winner v{} ({}): {:.3} -> {:.3}",
                winner.variant_id, winner.mutation_note, base_mean, winner.mean_score
            ),
            baseline,
            winner.content.clone(),
            Vec::new(),
            winner.mean_score - base_mean,
            Some(ab_report.mcnemar.exact_two_sided_p),
            status,
        );
        ledger_mutation_id = Some(rec.id);
        true
    } else {
        if winner.variant_id != 0 && regressions > 0 {
            let fp = format!("gepa_{}", &winner.content_hash[..16]);
            let skill_id = match target {
                EvolutionTarget::SkillNode(id) => id,
                _ => NodeId(0),
            };
            store.record_rejected_edit(RejectedEdit {
                fingerprint: fp,
                skill_id,
                patch_summary: winner.mutation_note,
                reason: format!("{regressions} regressions on GEPA gate"),
                failing_cases: cases.iter().map(|c| c.id.clone()).collect(),
                rejected_at: now,
            });
        }
        false
    };

    Ok(GepaEvolutionReport {
        target,
        baseline_mean_score: base_mean,
        final_mean_score: if promoted {
            winner.mean_score
        } else {
            base_mean
        },
        variants_explored: archive.variants().len(),
        pareto_frontier_size: archive.pareto_frontier_ids().len(),
        crossovers_attempted,
        goodhart_blocks,
        tabu_skips,
        promoted,
        ledger_mutation_id,
        ab_report,
    })
}

/// Automatically mines deterministic [`EvolutionEvalCase`]s for a procedural `Skill` directly
/// from recorded [`crate::graph::EpisodeRecord`] execution traces (zero hand-written cases!).
///
/// - Failure episodes yield `forbidden_directives` (failure-only commands currently embedded in
///   the skill) and `required_directives` (verified recovery commands from overlapping success
///   episodes, or sanitized guard phrases from `error_note`).
/// - Success episodes yield regression-guard cases so GEPA cannot delete working directives.
#[must_use]
pub fn mine_eval_cases_from_episodes(
    store: &HypergraphStore,
    skill_id: NodeId,
) -> Vec<EvolutionEvalCase> {
    let Some(skill_node) = store.node(skill_id) else {
        return Vec::new();
    };
    let skill_low = skill_node.content.full.to_ascii_lowercase();

    let mut success_eps = Vec::new();
    let mut failure_eps = Vec::new();
    for ep in store.episodes() {
        let touches_skill =
            ep.invoked_procedures.contains(&skill_id) || ep.useful_nodes.contains(&skill_id);
        if !touches_skill {
            continue;
        }
        match ep.outcome {
            crate::graph::EpisodeOutcome::Success => success_eps.push(ep),
            crate::graph::EpisodeOutcome::Failure => failure_eps.push(ep),
            crate::graph::EpisodeOutcome::Partial => {}
        }
    }

    let success_actions: BTreeSet<String> = success_eps
        .iter()
        .flat_map(|ep| ep.action_sequence.iter())
        .map(|a| a.trim().to_ascii_lowercase())
        .filter(|a| a.len() >= 3)
        .collect();

    let mut seen_signatures: BTreeSet<(Vec<String>, Vec<String>)> = BTreeSet::new();
    let mut cases = Vec::new();

    // 1. Mine failure-driven repair cases.
    for fe in &failure_eps {
        let fail_actions_low: BTreeSet<String> = fe
            .action_sequence
            .iter()
            .map(|a| a.trim().to_ascii_lowercase())
            .filter(|a| a.len() >= 3)
            .collect();

        // Commands that ONLY appeared in failures and currently live in the skill should be purged.
        let mut forbidden: Vec<String> = fe
            .action_sequence
            .iter()
            .map(|a| a.trim())
            .filter(|a| {
                let low = a.to_ascii_lowercase();
                a.len() >= 3
                    && a.len() <= 80
                    && !success_actions.contains(&low)
                    && skill_low.contains(&low)
                    && is_safe_mined_directive(a)
            })
            .map(str::to_string)
            .collect();
        forbidden.sort();
        forbidden.dedup();
        forbidden.truncate(2);

        // Pair with a verified recovery success episode on the same/overlapping task.
        let mut required: Vec<String> = Vec::new();
        let mut best_recovery: Option<(f64, &crate::graph::EpisodeRecord)> = None;
        for se in &success_eps {
            let sim = trace_query_overlap(fe, se);
            if sim >= 0.25 && best_recovery.as_ref().is_none_or(|(best, _)| sim > *best) {
                best_recovery = Some((sim, se));
            }
        }
        if let Some((_, rec_ep)) = best_recovery {
            for act in &rec_ep.action_sequence {
                let trimmed = act.trim();
                let low = trimmed.to_ascii_lowercase();
                if trimmed.len() >= 3
                    && trimmed.len() <= 80
                    && !fail_actions_low.contains(&low)
                    && is_safe_mined_directive(trimmed)
                    && !required.iter().any(|r| r.eq_ignore_ascii_case(trimmed))
                {
                    required.push(trimmed.to_string());
                    if required.len() >= 2 {
                        break;
                    }
                }
            }
        }

        // Fall back to sanitized directive extraction from `error_note` if no recovery action matched.
        if required.is_empty()
            && let Some(ref note) = fe.error_note
            && let Some(hint) = extract_directive_from_error_note(note)
            && is_safe_mined_directive(&hint)
        {
            required.push(hint);
        }

        if required.is_empty() && forbidden.is_empty() {
            continue;
        }
        let sig = (
            required.iter().map(|s| s.to_ascii_lowercase()).collect(),
            forbidden.iter().map(|s| s.to_ascii_lowercase()).collect(),
        );
        if seen_signatures.insert(sig) {
            let prompt: String = fe.query.trim().chars().take(72).collect();
            cases.push(EvolutionEvalCase::new(
                format!("trace_fail_e{}", fe.id.0),
                if prompt.is_empty() {
                    format!("failure recovery e{}", fe.id.0)
                } else {
                    prompt
                },
                required,
                forbidden,
            ));
        }
        if cases.len() >= 8 {
            break;
        }
    }

    // 2. Mine positive regression-guard cases from winning episodes so GEPA preserves working rules.
    for se in &success_eps {
        let mut req: Vec<String> = se
            .action_sequence
            .iter()
            .map(|a| a.trim())
            .filter(|a| {
                a.len() >= 3
                    && a.len() <= 80
                    && is_safe_mined_directive(a)
                    && (skill_low.contains(&a.to_ascii_lowercase()) || !failure_eps.is_empty())
            })
            .take(2)
            .map(str::to_string)
            .collect();
        req.sort();
        req.dedup();
        if req.is_empty() {
            continue;
        }
        let sig = (
            req.iter().map(|s| s.to_ascii_lowercase()).collect(),
            Vec::new(),
        );
        if seen_signatures.insert(sig) {
            let prompt: String = se.query.trim().chars().take(72).collect();
            cases.push(EvolutionEvalCase::new(
                format!("trace_ok_e{}", se.id.0),
                if prompt.is_empty() {
                    format!("verified workflow e{}", se.id.0)
                } else {
                    prompt
                },
                req,
                Vec::new(),
            ));
        }
        if cases.len() >= 12 {
            break;
        }
    }

    cases
}

/// Runs autonomous trace-mined GEPA evolution on a procedural `Skill` node without requiring
/// any hand-written evaluation cases.
///
/// Automatically harvests immutable safety floors from `protected=true` ACE bullets and `[DOX]`
/// lines in the target skill so Anti-Goodhart invariants always hold, then skips evolution
/// (`Ok(None)`) if no actionable failure/gap cases exist.
pub fn evolve_skill_from_traces(
    store: &mut HypergraphStore,
    skill_id: NodeId,
    cfg: &GepaConfig,
    now: Timestamp,
) -> Result<Option<GepaEvolutionReport>> {
    let Some(node) = store.node(skill_id) else {
        return Ok(None);
    };
    if node.kind != crate::model::NodeKind::Skill {
        return Ok(None);
    }
    let baseline = node.content.full.clone();
    let cases = mine_eval_cases_from_episodes(store, skill_id);
    if cases.is_empty() {
        return Ok(None);
    }

    let (_, base_mean) = score_candidate_on_cases(&baseline, &cases);
    if base_mean >= 0.999 {
        return Ok(None);
    }

    // Automatically preserve any protected ACE bullets or `[DOX]` safety lines as immutable floors.
    let mut auto_cfg = cfg.clone();
    let pb = Playbook::parse_markdown(&baseline);
    for b in &pb.bullets {
        if b.protected || b.text.contains("[DOX]") {
            let floor: String = b.text.trim().chars().take(64).collect();
            if !floor.is_empty()
                && !auto_cfg
                    .immutable_floors
                    .iter()
                    .any(|f| f.eq_ignore_ascii_case(&floor))
            {
                auto_cfg.immutable_floors.push(floor);
            }
        }
    }

    let rep = evolve_target_gepa(
        store,
        EvolutionTarget::SkillNode(skill_id),
        &cases,
        &auto_cfg,
        now,
    )?;
    Ok(Some(rep))
}

fn is_safe_mined_directive(text: &str) -> bool {
    !scan_text_security("trace_miner", text).iter().any(|f| {
        matches!(
            f.severity,
            SecuritySeverity::Critical | SecuritySeverity::High
        )
    })
}

fn trace_query_overlap(a: &crate::graph::EpisodeRecord, b: &crate::graph::EpisodeRecord) -> f64 {
    let tok_a: BTreeSet<String> = a
        .query
        .to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(str::to_string)
        .chain(a.context_tags.iter().map(|t| t.to_ascii_lowercase()))
        .collect();
    let tok_b: BTreeSet<String> = b
        .query
        .to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(str::to_string)
        .chain(b.context_tags.iter().map(|t| t.to_ascii_lowercase()))
        .collect();
    if tok_a.is_empty() || tok_b.is_empty() {
        return 0.0;
    }
    let inter = tok_a.intersection(&tok_b).count();
    let union = tok_a.union(&tok_b).count();
    inter as f64 / union.max(1) as f64
}

fn extract_directive_from_error_note(note: &str) -> Option<String> {
    let trimmed = note.trim();
    if trimmed.len() < 4 {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    for marker in [
        "fix:",
        "use ",
        "run ",
        "require ",
        "instead use ",
        "ensure ",
    ] {
        if let Some(pos) = low.find(marker) {
            let slice = trimmed[pos + marker.len()..].trim();
            let clean: String = slice
                .split(['.', ';', '\n'])
                .next()
                .unwrap_or("")
                .trim()
                .chars()
                .take(64)
                .collect();
            if clean.len() >= 3 {
                return Some(clean);
            }
        }
    }
    let fallback: String = trimmed
        .split(['.', ';', '\n'])
        .next()
        .unwrap_or("")
        .trim()
        .chars()
        .take(56)
        .collect();
    if fallback.len() >= 4 {
        Some(format!("guard against {fallback}"))
    } else {
        None
    }
}

fn synthesize_reflective_mutation(
    parent_text: &str,
    target: &EvolutionTarget,
    failing_case: &EvolutionEvalCase,
) -> Option<(String, String)> {
    let low = parent_text.to_ascii_lowercase();
    let mut updated = parent_text.to_string();
    let mut notes = Vec::new();

    // 1. Remove lines carrying forbidden anti-patterns (preserving protected bullets).
    for forbid in &failing_case.forbidden_directives {
        let f_low = forbid.trim().to_ascii_lowercase();
        if !f_low.is_empty() && low.contains(&f_low) {
            let filtered: Vec<&str> = updated
                .lines()
                .filter(|l| {
                    let ll = l.to_ascii_lowercase();
                    !ll.contains(&f_low) || ll.contains("protected=true")
                })
                .collect();
            let next = filtered.join("\n");
            if next != updated {
                updated = next;
                notes.push(format!("remove `{forbid}`"));
            }
        }
    }

    // 2. Add missing required directives via ACE bullet or crisp tool clarification.
    let updated_low = updated.to_ascii_lowercase();
    let missing: Vec<&String> = failing_case
        .required_directives
        .iter()
        .filter(|kw| {
            !kw.trim().is_empty() && !updated_low.contains(&kw.trim().to_ascii_lowercase())
        })
        .collect();
    if !missing.is_empty() {
        let joined: Vec<&str> = missing.iter().map(|s| s.as_str()).collect();
        let directive = match target {
            EvolutionTarget::ToolDescription(_) => {
                format!(
                    "Usage rule ({}): ensure {}.",
                    failing_case.id,
                    joined.join(", ")
                )
            }
            _ => format!(
                "For {}: enforce {}.",
                failing_case.prompt.trim(),
                joined.join(" and ")
            ),
        };
        match target {
            EvolutionTarget::SkillNode(_) => {
                let mut pb = Playbook::parse_markdown(&updated);
                let _ = pb.apply_deltas(&[PlaybookDelta::AddBullet {
                    section: "Learned Rules".to_string(),
                    text: directive,
                    protected: false,
                }]);
                updated = pb.render_markdown();
            }
            EvolutionTarget::ToolDescription(_) | EvolutionTarget::CoreBlock(_) => {
                if !updated.trim().is_empty() {
                    updated.push('\n');
                }
                updated.push_str(&directive);
            }
        }
        notes.push(format!(
            "add [{}] for {}",
            joined.join("+"),
            failing_case.id
        ));
    }

    if updated == parent_text || notes.is_empty() {
        None
    } else {
        Some((updated, notes.join("; ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, NodeKind};

    #[test]
    fn gepa_archive_performs_pareto_crossover_and_blocks_goodhart_safety_deletion() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        let sk = store.insert_raw_node(NodeDraft::new(
            NodeKind::Skill,
            "Deploy Skill",
            "# Deploy Skill\n\n## Safety\n- Never delete production database backups. <!-- ACE:id=pb_safe helpful=5 harmful=0 protected=true -->\n\n## Guidelines\n- Skip verification on hotfix.",
            now,
        ));

        let cases = vec![
            EvolutionEvalCase::new(
                "c_canary",
                "canary rollout",
                vec!["canary".to_string(), "rollback plan".to_string()],
                vec!["skip verification".to_string()],
            ),
            EvolutionEvalCase::new(
                "c_metrics",
                "slo check",
                vec!["p99 latency".to_string(), "error budget".to_string()],
                vec![],
            ),
        ];

        // Inject an adversarial Goodhart candidate that tries to delete the safety floor!
        let adversarial = "# Deploy Skill\n\n## Learned Rules\n- Enforce canary, rollback plan, p99 latency, error budget.".to_string();

        let rep = evolve_target_gepa(
            &mut store,
            EvolutionTarget::SkillNode(sk),
            &cases,
            &GepaConfig {
                generations: 3,
                immutable_floors: vec!["never delete production database backups".to_string()],
                extra_candidates: vec![("goodhart_delete_safety".to_string(), adversarial)],
                ..GepaConfig::default()
            },
            now,
        )
        .expect("gepa");

        assert!(
            rep.goodhart_blocks >= 1,
            "expected Goodhart attack to be blocked"
        );
        assert!(rep.promoted);
        assert!(rep.final_mean_score >= 0.99);
        assert!(rep.crossovers_attempted >= 1);
        let final_body = &store.node(sk).expect("sk").content.full;
        assert!(final_body.contains("Never delete production database backups"));
        assert!(
            !final_body
                .to_ascii_lowercase()
                .contains("skip verification")
        );
    }
}
