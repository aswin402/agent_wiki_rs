//! `SkillOpt`-Inspired Bounded Text-Space Skill Optimization Engine (pure `std` Rust).
//!
//! Treats each `Skill` node's Markdown rules as trainable discrete text parameters:
//! - **Contrastive Trajectory Mining**: diffs `Success` vs. `Failure` episodes, pitfalls,
//!   confirmed domain instincts, and house-rule preferences to synthesize targeted patches.
//! - **Bounded Patch Algebra (`AddRule` / `ReplaceRule` / `DeleteRule` / `CompactDuplicates`)**
//!   clipped by a decaying **textual learning-rate (`lr`)** edit budget per epoch.
//! - **Persistent Rejected-Edit Tabu Buffer**: gate-rejected patches are fingerprinted and
//!   stored on [`HypergraphStore`] so subsequent optimization cycles never repeat harmful edits.
//! - **Paired Statistical Gating**: evaluates baseline vs. patched skill on held-out
//!   [`SkillEvalCase`] manifests via Exact `McNemar`'s test + deterministic paired Bootstrap 95% CI.
//! - **Slow Epoch-End Consolidation**: compacts redundant bullets cleanly without drift.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::evolve::instincts::active_instincts_for_project;
use crate::evolve::stats::{AbEvalConfig, AbEvalReport, PairedObservation, evaluate_paired_ab};
use crate::graph::{EpisodeOutcome, HypergraphStore};
use crate::model::{NodeId, NodeKind, NodeStatus, RoutingMode, TemporalQuery, Timestamp};
use crate::retrieval::{QueryRequest, RetrievalEngine};

/// Atomic text-space edit operation applied to a `Skill` node's Markdown body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillEditOp {
    /// Append a concise rule bullet under `section` (creating `## <section>` if absent).
    AddRule {
        /// Target section heading (e.g. `"Guidelines"`, `"Pitfalls"`, `"Verification"`).
        section: String,
        /// Rule directive text.
        rule: String,
    },
    /// Replace an existing rule/line matching `old_rule` with `new_rule`.
    ReplaceRule {
        /// Substring or line to replace.
        old_rule: String,
        /// Replacement rule text.
        new_rule: String,
    },
    /// Remove an obsolete or harmful rule line matching `target_rule`.
    DeleteRule {
        /// Substring identifying the rule line to remove.
        target_rule: String,
    },
    /// Slow epoch-end macro-consolidation: deduplicate identical/subsumed bullets and trim clutter.
    CompactDuplicates,
}

impl SkillEditOp {
    /// Canonical operation tag.
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::AddRule { .. } => "add_rule",
            Self::ReplaceRule { .. } => "replace_rule",
            Self::DeleteRule { .. } => "delete_rule",
            Self::CompactDuplicates => "compact_duplicates",
        }
    }

    /// Concise human-readable description of this edit operation.
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            Self::AddRule { section, rule } => format!("+[{section}] {rule}"),
            Self::ReplaceRule { old_rule, new_rule } => format!("~[{old_rule}] -> [{new_rule}]"),
            Self::DeleteRule { target_rule } => format!("-[{target_rule}]"),
            Self::CompactDuplicates => "compact duplicate rules".to_string(),
        }
    }

    /// Applies this bounded text operation deterministically to `markdown`.
    #[must_use]
    pub fn apply(&self, markdown: &str) -> String {
        match self {
            Self::AddRule { section, rule } => {
                let norm_rule = normalize_bullet(rule);
                let norm_cmp = canonical_text(&norm_rule);
                // Avoid duplicate insertion if equivalent rule already exists.
                if markdown
                    .lines()
                    .any(|l| canonical_text(l).contains(&norm_cmp) && !norm_cmp.is_empty())
                {
                    return markdown.to_string();
                }

                let heading = format!("## {}", section.trim());
                let heading_low = heading.to_ascii_lowercase();
                let mut lines: Vec<String> = markdown.lines().map(ToString::to_string).collect();

                if let Some(sec_idx) = lines
                    .iter()
                    .position(|l| l.trim().to_ascii_lowercase() == heading_low)
                {
                    // Insert at end of this section (before the next `## ` heading).
                    let mut insert_at = sec_idx + 1;
                    while insert_at < lines.len()
                        && !lines[insert_at].trim_start().starts_with("## ")
                    {
                        insert_at += 1;
                    }
                    // Keep trailing blank line neat.
                    while insert_at > sec_idx + 1 && lines[insert_at - 1].trim().is_empty() {
                        insert_at -= 1;
                    }
                    lines.insert(insert_at, format!("- {norm_rule}"));
                    lines.join("\n")
                } else {
                    let mut out = markdown.trim_end().to_string();
                    if !out.is_empty() {
                        out.push_str("\n\n");
                    }
                    let _ = write!(out, "{heading}\n- {norm_rule}");
                    out
                }
            }
            Self::ReplaceRule { old_rule, new_rule } => {
                let needle = old_rule.trim().to_ascii_lowercase();
                if needle.is_empty() {
                    return markdown.to_string();
                }
                let replacement = format!("- {}", normalize_bullet(new_rule));
                let mut replaced = false;
                let lines: Vec<String> = markdown
                    .lines()
                    .map(|line| {
                        if !replaced && line.to_ascii_lowercase().contains(&needle) {
                            replaced = true;
                            replacement.clone()
                        } else {
                            line.to_string()
                        }
                    })
                    .collect();
                lines.join("\n")
            }
            Self::DeleteRule { target_rule } => {
                let needle = target_rule.trim().to_ascii_lowercase();
                if needle.is_empty() {
                    return markdown.to_string();
                }
                let lines: Vec<&str> = markdown
                    .lines()
                    .filter(|line| !line.to_ascii_lowercase().contains(&needle))
                    .collect();
                lines.join("\n")
            }
            Self::CompactDuplicates => compact_markdown_rules(markdown),
        }
    }
}

/// A scored candidate text-space patch proposed for a specific `Skill` node.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillPatch {
    /// Target skill node ID.
    pub skill_id: NodeId,
    /// Atomic text edit operation.
    pub op: SkillEditOp,
    /// Optional additional trigger phrase to register if accepted.
    pub add_trigger: Option<String>,
    /// Contrastive lift / priority score used for learning-rate clipping.
    pub priority: f64,
    /// Evidence rationale explaining why this edit was proposed.
    pub rationale: String,
}

impl SkillPatch {
    /// Deterministic canonical fingerprint used by the Rejected-Edit Tabu Buffer.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        let payload = format!(
            "{}::{}::{}",
            self.skill_id.raw(),
            self.op.tag(),
            canonical_text(&self.op.summary())
        );
        format!("patch_{:016x}", fnv1a_64(payload.as_bytes()))
    }
}

/// Persistent tabu entry recording a gate-rejected edit so future runs never oscillate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedEdit {
    /// Canonical patch fingerprint (`patch_<hex>`).
    pub fingerprint: String,
    /// Skill node for which the edit was rejected.
    pub skill_id: NodeId,
    /// Concise summary of the rejected edit.
    pub patch_summary: String,
    /// Reason the validation gate rejected it.
    pub reason: String,
    /// Failing/regressed case IDs observed during rejection.
    pub failing_cases: Vec<String>,
    /// Timestamp of rejection.
    pub rejected_at: Timestamp,
}

/// Held-out task case for evaluating a `Skill` node's retrieval & directive quality.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillEvalCase {
    /// Stable task identifier.
    pub case_id: String,
    /// Agent task query string.
    pub query: String,
    /// Context/domain tags.
    pub context_tags: Vec<String>,
    /// Expected tokens/directives that the target skill's text MUST cover to solve this task.
    pub required_directives: Vec<String>,
    /// Anti-pattern/trap phrases that MUST NOT appear in the target skill's text.
    pub forbidden_phrases: Vec<String>,
    /// Whether the target skill must also rank inside top-`rank_cutoff` retrieval results.
    pub require_top_rank: bool,
    /// Retrieval rank cutoff (default `5`).
    pub rank_cutoff: usize,
    /// Evaluation timestamp.
    pub now: Timestamp,
}

impl SkillEvalCase {
    /// Creates a standard held-out skill evaluation case.
    #[must_use]
    pub fn new(case_id: impl Into<String>, query: impl Into<String>, now: Timestamp) -> Self {
        Self {
            case_id: case_id.into(),
            query: query.into(),
            context_tags: Vec::new(),
            required_directives: Vec::new(),
            forbidden_phrases: Vec::new(),
            require_top_rank: true,
            rank_cutoff: 5,
            now,
        }
    }

    /// Adds context tags.
    #[must_use]
    pub fn with_tags(mut self, tags: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.context_tags = tags.into_iter().map(Into::into).collect();
        self
    }

    /// Sets required directive phrases expected in the skill text.
    #[must_use]
    pub fn with_required(mut self, req: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.required_directives = req.into_iter().map(Into::into).collect();
        self
    }

    /// Sets forbidden anti-pattern phrases that penalize the skill if present.
    #[must_use]
    pub fn with_forbidden(mut self, forb: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.forbidden_phrases = forb.into_iter().map(Into::into).collect();
        self
    }
}

/// Configuration for [`optimize_skill_text`].
#[derive(Debug, Clone, PartialEq)]
pub struct SkillOptConfig {
    /// Number of optimization epochs (default `3`).
    pub epochs: usize,
    /// Initial textual learning rate: max bounded patches applied per epoch (default `3`).
    pub initial_lr_edits: usize,
    /// Multiplicative learning-rate decay per epoch (default `0.7`, clamped to `>= 1` edit).
    pub lr_decay: f64,
    /// Run slow epoch-end duplicate compaction pass (default `true`).
    pub slow_consolidate_on_epoch_end: bool,
    /// Statistical A/B gating configuration (`McNemar` + Bootstrap CI + zero-regression).
    pub ab_config: AbEvalConfig,
    /// Optional project scope for pulling matured domain instincts.
    pub project_scope: Option<String>,
    /// Optional user house-rule preferences injected as candidate directives.
    pub preferences: Vec<String>,
    /// If `true`, keeps live `store` unchanged and returns the optimized text as a proposed draft.
    pub dry_run_stage_only: bool,
}

impl Default for SkillOptConfig {
    fn default() -> Self {
        Self {
            epochs: 3,
            initial_lr_edits: 3,
            lr_decay: 0.7,
            slow_consolidate_on_epoch_end: true,
            ab_config: AbEvalConfig::default(),
            project_scope: None,
            preferences: Vec::new(),
            dry_run_stage_only: false,
        }
    }
}

/// Detailed audit trail returned by [`optimize_skill_text`].
#[derive(Debug, Clone)]
pub struct SkillOptReport {
    /// Target skill node ID.
    pub skill_id: NodeId,
    /// Skill title.
    pub skill_title: String,
    /// Number of epochs executed.
    pub epochs_run: usize,
    /// Patches accepted by the validation gate.
    pub accepted_patches: Vec<SkillPatch>,
    /// Patches rejected by the validation gate (and added to tabu buffer).
    pub rejected_patches: Vec<SkillPatch>,
    /// Candidate patches automatically skipped because they hit the Rejected-Edit Tabu Buffer!
    pub tabu_skipped: usize,
    /// Whether slow epoch-end compaction was accepted.
    pub slow_compacted: bool,
    /// Final paired A/B evaluation comparing original baseline skill vs final optimized skill.
    pub final_ab: AbEvalReport,
    /// Original Markdown body before optimization.
    pub original_body: String,
    /// Resulting Markdown body after optimization.
    pub optimized_body: String,
    /// Unified line diff (`original_body` -> `optimized_body`).
    pub unified_diff: String,
}

/// Deterministically proposes bounded text patches for `skill_id` using contrastive episode
/// mining (Success vs Failure lift), linked `SkillFailsUnder` pitfalls, confirmed instincts,
/// and user preferences.
#[must_use]
pub fn propose_contrastive_patches(
    store: &HypergraphStore,
    skill_id: NodeId,
    project_scope: Option<&str>,
    preferences: &[String],
) -> Vec<SkillPatch> {
    let Some(skill) = store.node(skill_id) else {
        return Vec::new();
    };
    let body_low = skill.content.full.to_ascii_lowercase();
    let skill_tags: BTreeSet<String> = skill.tags.iter().cloned().collect();
    let mut proposals = Vec::new();

    // 1. Mine contrastive patterns across episodes touching this skill or its domain tags.
    let mut succ_notes: BTreeMap<String, usize> = BTreeMap::new();
    let mut fail_errors: BTreeMap<String, usize> = BTreeMap::new();
    let mut succ_actions: BTreeMap<String, usize> = BTreeMap::new();
    let mut fail_actions: BTreeMap<String, usize> = BTreeMap::new();
    let mut n_succ = 0_usize;
    let mut n_fail = 0_usize;

    for ep in store.episodes() {
        let touches_skill = ep.invoked_procedures.contains(&skill_id)
            || ep.retrieved_nodes.contains(&skill_id)
            || ep.context_tags.iter().any(|t| skill_tags.contains(t));
        if !touches_skill {
            continue;
        }
        match ep.outcome {
            EpisodeOutcome::Success => {
                n_succ += 1;
                for act in &ep.action_sequence {
                    let clean = act.trim();
                    if clean.len() >= 3 {
                        *succ_actions.entry(clean.to_string()).or_default() += 1;
                    }
                }
                for &uid in &ep.useful_nodes {
                    if uid != skill_id
                        && let Some(un) = store.node(uid)
                        && matches!(un.kind, NodeKind::Fact | NodeKind::WikiPage)
                    {
                        let digest = un.content.digest.trim();
                        if digest.len() >= 8 {
                            *succ_notes.entry(digest.to_string()).or_default() += 1;
                        }
                    }
                }
            }
            EpisodeOutcome::Failure | EpisodeOutcome::Partial => {
                n_fail += 1;
                if let Some(ref err) = ep.error_note {
                    let clean = err.trim();
                    if clean.len() >= 5 {
                        *fail_errors.entry(clean.to_string()).or_default() += 1;
                    }
                }
                for act in &ep.action_sequence {
                    let clean = act.trim();
                    if clean.len() >= 3 {
                        *fail_actions.entry(clean.to_string()).or_default() += 1;
                    }
                }
            }
        }
    }

    // 1a. Failure error-notes -> Pitfall guard rules!
    for (err, count) in fail_errors {
        let needle = canonical_text(&err);
        if !needle.is_empty() && !canonical_text(&body_low).contains(&needle) {
            let rule = format!("Guard against observed failure: {err}");
            proposals.push(SkillPatch {
                skill_id,
                op: SkillEditOp::AddRule {
                    section: "Pitfalls & Guards".to_string(),
                    rule,
                },
                add_trigger: None,
                priority: 1.4 + 0.35 * count as f64,
                rationale: format!("Observed in {count} failing episode(s)"),
            });
        }
    }

    // 1b. Contrastive winning actions (higher frequency in Success than Failure) -> Guidelines.
    for (act, &s_cnt) in &succ_actions {
        let f_cnt = fail_actions.get(act).copied().unwrap_or(0);
        let p_succ = (s_cnt as f64 + 0.5) / (n_succ as f64 + 1.0);
        let p_fail = (f_cnt as f64 + 0.5) / (n_fail as f64 + 1.0);
        let lift = p_succ / p_fail;
        if lift >= 1.35 && !body_low.contains(&act.to_ascii_lowercase()) {
            proposals.push(SkillPatch {
                skill_id,
                op: SkillEditOp::AddRule {
                    section: "Verified Strategy".to_string(),
                    rule: format!("Prefer proven step `{act}` (contrastive lift {lift:.2}x)."),
                },
                add_trigger: Some(act.clone()),
                priority: 1.0 + lift * 0.4,
                rationale: format!("Contrastive success={s_cnt} vs fail={f_cnt} (lift={lift:.2}x)"),
            });
        }
    }

    // 1c. Failure-only actions explicitly present in skill text -> Delete harmful rule!
    for (act, f_cnt) in fail_actions {
        let s_cnt = succ_actions.get(&act).copied().unwrap_or(0);
        if f_cnt >= 2 && s_cnt == 0 && body_low.contains(&act.to_ascii_lowercase()) {
            proposals.push(SkillPatch {
                skill_id,
                op: SkillEditOp::DeleteRule {
                    target_rule: act.clone(),
                },
                add_trigger: None,
                priority: 1.6 + 0.25 * f_cnt as f64,
                rationale: format!("Action `{act}` failed {f_cnt}x with 0 successes"),
            });
        }
    }

    // 1d. Helpful co-cited facts in successful episodes.
    for (note, count) in succ_notes {
        if count >= 1 && !canonical_text(&body_low).contains(&canonical_text(&note)) {
            proposals.push(SkillPatch {
                skill_id,
                op: SkillEditOp::AddRule {
                    section: "Grounded Knowledge".to_string(),
                    rule: note.clone(),
                },
                add_trigger: None,
                priority: 0.9 + 0.2 * count as f64,
                rationale: format!("Co-cited in {count} successful episode(s)"),
            });
        }
    }

    // 2. Linked `SkillFailsUnder` pitfall nodes missing from body.
    for pit_id in store.pitfalls_of(skill_id) {
        if let Some(pit) = store.node(pit_id) {
            let pit_text = pit.content.digest.trim();
            if !pit_text.is_empty()
                && !canonical_text(&body_low).contains(&canonical_text(pit_text))
            {
                proposals.push(SkillPatch {
                    skill_id,
                    op: SkillEditOp::AddRule {
                        section: "Pitfalls & Guards".to_string(),
                        rule: format!("Avoid failure condition: {pit_text}"),
                    },
                    add_trigger: None,
                    priority: 1.5,
                    rationale: format!("Linked SkillFailsUnder node {pit_id}"),
                });
            }
        }
    }

    // 3. Matured atomic instincts matching skill domain/tags.
    let scope = project_scope.or(skill.project_scope.as_deref());
    for inst in active_instincts_for_project(store, scope) {
        if inst.confidence >= 0.65
            && (skill_tags.contains(&inst.domain)
                || skill.title.to_ascii_lowercase().contains(&inst.domain))
            && !canonical_text(&body_low).contains(&canonical_text(&inst.action))
        {
            proposals.push(SkillPatch {
                skill_id,
                op: SkillEditOp::AddRule {
                    section: "Learned Instincts".to_string(),
                    rule: format!("When {}: {}", inst.trigger, inst.action),
                },
                add_trigger: Some(inst.trigger.clone()),
                priority: 1.1 + inst.confidence * 0.5,
                rationale: format!(
                    "Matured instinct `{}` (conf={:.2})",
                    inst.id, inst.confidence
                ),
            });
        }
    }

    // 4. User reflection preferences (house rules).
    for pref in preferences {
        let clean = pref.trim();
        if !clean.is_empty() && !canonical_text(&body_low).contains(&canonical_text(clean)) {
            proposals.push(SkillPatch {
                skill_id,
                op: SkillEditOp::AddRule {
                    section: "House Rules".to_string(),
                    rule: clean.to_string(),
                },
                add_trigger: None,
                priority: 1.25,
                rationale: "User preference prior".to_string(),
            });
        }
    }

    // Sort deterministically by descending priority, then fingerprint.
    proposals.sort_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| a.fingerprint().cmp(&b.fingerprint()))
    });
    proposals
}

/// Evaluates how well `skill_id` currently satisfies `cases`, returning per-case `(score, pass)`.
#[must_use]
pub fn evaluate_skill_cases(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    skill_id: NodeId,
    cases: &[SkillEvalCase],
) -> Vec<(String, f64, bool)> {
    let Some(skill) = store.node(skill_id) else {
        return Vec::new();
    };
    let text_low = format!(
        "{}\n{}\n{}\n{}",
        skill.title,
        skill.content.digest,
        skill.content.full,
        skill.triggers.join(" ")
    )
    .to_ascii_lowercase();

    let mut out = Vec::with_capacity(cases.len());
    for case in cases {
        let req_score = if case.required_directives.is_empty() {
            1.0
        } else {
            let hits = case
                .required_directives
                .iter()
                .filter(|d| text_low.contains(&d.to_ascii_lowercase()))
                .count();
            hits as f64 / case.required_directives.len() as f64
        };

        let forbidden_hit = case
            .forbidden_phrases
            .iter()
            .any(|f| !f.trim().is_empty() && text_low.contains(&f.to_ascii_lowercase()));
        let safety_score = if forbidden_hit { 0.0 } else { 1.0 };

        let rank_score = if case.require_top_rank {
            let req = QueryRequest::current(&case.query, case.now)
                .with_tags(case.context_tags.clone())
                .with_kinds(vec![NodeKind::Skill])
                .with_temporal(TemporalQuery::Current(case.now))
                .with_routing(RoutingMode::Exploit)
                .with_top_k(case.rank_cutoff.max(1));
            let res = engine.search(store, &req);
            res.ranked
                .iter()
                .position(|r| r.node_id == skill_id)
                .map_or(0.0, |pos| 1.0 / (pos as f64 + 1.0))
        } else {
            1.0
        };

        let score = if case.require_top_rank {
            0.50 * req_score + 0.25 * safety_score + 0.25 * rank_score
        } else {
            0.70 * req_score + 0.30 * safety_score
        };
        let passed =
            req_score >= 0.999 && !forbidden_hit && (!case.require_top_rank || rank_score > 0.0);
        out.push((case.case_id.clone(), score, passed));
    }
    out
}

/// Runs multi-epoch `SkillOpt` bounded text-space optimization on `skill_id` using `extra_patches`
/// plus automatically mined contrastive patches, gated by Exact `McNemar` + Bootstrap CI and
/// protected by the persistent Rejected-Edit Tabu Buffer.
pub fn optimize_skill_text(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    skill_id: NodeId,
    held_out: &[SkillEvalCase],
    extra_patches: &[SkillPatch],
    cfg: &SkillOptConfig,
    now: Timestamp,
) -> Result<SkillOptReport> {
    let (skill_title, original_body, original_digest, original_triggers, original_version) = {
        let Some(node) = store.node(skill_id) else {
            return Err(WikiError::NodeNotFound(skill_id));
        };
        if node.kind != NodeKind::Skill || node.status != NodeStatus::Active {
            return Err(WikiError::InvalidInput(format!(
                "node {skill_id} must be an Active Skill to optimize"
            )));
        }
        (
            node.title.clone(),
            node.content.full.clone(),
            node.content.digest.clone(),
            node.triggers.clone(),
            node.version,
        )
    };

    let original_eval = evaluate_skill_cases(store, engine, skill_id, held_out);
    let mut accepted_patches = Vec::new();
    let mut rejected_patches = Vec::new();
    let mut tabu_skipped = 0_usize;
    let mut slow_compacted = false;

    let epochs = cfg.epochs.max(1);
    for epoch in 0..epochs {
        // Textual learning-rate schedule (exponential decay floored at 1 edit/epoch).
        let lr_f = (cfg.initial_lr_edits.max(1) as f64)
            * cfg
                .lr_decay
                .clamp(0.2, 1.0)
                .powi(i32::try_from(epoch).unwrap_or(i32::MAX));
        let epoch_budget = (lr_f.round() as usize).max(1);

        let mut pool = Vec::new();
        for p in extra_patches {
            if p.skill_id == skill_id {
                pool.push(p.clone());
            }
        }
        pool.extend(propose_contrastive_patches(
            store,
            skill_id,
            cfg.project_scope.as_deref(),
            &cfg.preferences,
        ));
        pool.sort_by(|a, b| {
            b.priority
                .total_cmp(&a.priority)
                .then_with(|| a.fingerprint().cmp(&b.fingerprint()))
        });

        let mut seen_in_epoch = BTreeSet::new();
        let mut applied_this_epoch = 0_usize;

        for patch in pool {
            if applied_this_epoch >= epoch_budget {
                break;
            }
            let fp = patch.fingerprint();
            if !seen_in_epoch.insert(fp.clone()) {
                continue;
            }
            // Check persistent Rejected-Edit Tabu Buffer!
            if store.is_edit_rejected(&fp) {
                tabu_skipped += 1;
                continue;
            }

            let before_body = store
                .node(skill_id)
                .map(|n| n.content.full.clone())
                .unwrap_or_default();
            let candidate_body = patch.op.apply(&before_body);
            if candidate_body == before_body {
                continue;
            }

            let before_eval = evaluate_skill_cases(store, engine, skill_id, held_out);
            let before_triggers = store
                .node(skill_id)
                .map(|n| n.triggers.clone())
                .unwrap_or_default();

            apply_body_to_skill(
                store,
                skill_id,
                &candidate_body,
                patch.add_trigger.as_deref(),
            );
            let after_eval = evaluate_skill_cases(store, engine, skill_id, held_out);
            let obs = zip_eval_observations(&before_eval, &after_eval);

            // Require strictly positive improvement for single-patch step OR non-regressing positive delta.
            let mut step_cfg = cfg.ab_config;
            if step_cfg.min_delta <= 0.0 {
                step_cfg.min_delta = 1e-4;
            }
            let step_ab = evaluate_paired_ab(&obs, step_cfg);

            if step_ab.gate_passed {
                applied_this_epoch += 1;
                accepted_patches.push(patch);
            } else {
                // Revert skill state AND record in persistent Rejected-Edit Tabu Buffer!
                restore_skill_content(
                    store,
                    skill_id,
                    &before_body,
                    &original_digest,
                    &before_triggers,
                );
                store.record_rejected_edit(RejectedEdit {
                    fingerprint: fp,
                    skill_id,
                    patch_summary: patch.op.summary(),
                    reason: step_ab.verdict_reason,
                    failing_cases: step_ab.regressed_cases,
                    rejected_at: now,
                });
                rejected_patches.push(patch);
            }
        }

        // Slow epoch-end macro-consolidation (dedup & tidy rules under strict zero-regression).
        if cfg.slow_consolidate_on_epoch_end {
            let before_body = store
                .node(skill_id)
                .map(|n| n.content.full.clone())
                .unwrap_or_default();
            let compacted = SkillEditOp::CompactDuplicates.apply(&before_body);
            if compacted != before_body && compacted.len() < before_body.len() {
                let before_eval = evaluate_skill_cases(store, engine, skill_id, held_out);
                let before_triggers = store
                    .node(skill_id)
                    .map(|n| n.triggers.clone())
                    .unwrap_or_default();
                apply_body_to_skill(store, skill_id, &compacted, None);
                let after_eval = evaluate_skill_cases(store, engine, skill_id, held_out);
                let obs = zip_eval_observations(&before_eval, &after_eval);
                let compact_cfg = AbEvalConfig {
                    min_delta: -1e-9,
                    strict_no_regression: true,
                    require_significance: false,
                    ..cfg.ab_config
                };
                if evaluate_paired_ab(&obs, compact_cfg).gate_passed {
                    slow_compacted = true;
                } else {
                    restore_skill_content(
                        store,
                        skill_id,
                        &before_body,
                        &original_digest,
                        &before_triggers,
                    );
                }
            }
        }
    }

    let final_eval = evaluate_skill_cases(store, engine, skill_id, held_out);
    let final_obs = zip_eval_observations(&original_eval, &final_eval);
    let final_ab = evaluate_paired_ab(&final_obs, cfg.ab_config);
    let optimized_body = store
        .node(skill_id)
        .map_or_else(|| original_body.clone(), |n| n.content.full.clone());

    if cfg.dry_run_stage_only || (!final_ab.gate_passed && !accepted_patches.is_empty()) {
        // Restore live node cleanly (tabu entries remain recorded so we remember rejected paths!).
        restore_skill_content(
            store,
            skill_id,
            &original_body,
            &original_digest,
            &original_triggers,
        );
        if let Some(node) = store.node_mut(skill_id) {
            node.version = original_version;
        }
    } else if !accepted_patches.is_empty() || slow_compacted {
        if let Some(node) = store.node_mut(skill_id) {
            node.version = original_version.saturating_add(1);
        }
        store.record_log(
            now,
            "skill-opt",
            &skill_title,
            format!(
                "accepted={} rejected={} tabu_skipped={} delta={:+.4} p={:.4}",
                accepted_patches.len(),
                rejected_patches.len(),
                tabu_skipped,
                final_ab.bootstrap.mean_delta,
                final_ab.mcnemar.exact_one_sided_p
            ),
        );
    }

    let unified_diff = render_unified_diff(&original_body, &optimized_body, &skill_title);

    Ok(SkillOptReport {
        skill_id,
        skill_title,
        epochs_run: epochs,
        accepted_patches,
        rejected_patches,
        tabu_skipped,
        slow_compacted,
        final_ab,
        original_body,
        optimized_body,
        unified_diff,
    })
}

/// Renders a deterministic unified line diff between `before` and `after`.
#[must_use]
pub fn render_unified_diff(before: &str, after: &str, label: &str) -> String {
    if before == after {
        return format!("--- a/{label}\n+++ b/{label}\n(no changes)\n");
    }
    let old_lines: Vec<&str> = before.lines().collect();
    let new_lines: Vec<&str> = after.lines().collect();
    let old_set: BTreeSet<&str> = old_lines.iter().copied().collect();
    let new_set: BTreeSet<&str> = new_lines.iter().copied().collect();

    let mut out = format!(
        "--- a/{label}\n+++ b/{label}\n@@ -1,{} +1,{} @@\n",
        old_lines.len(),
        new_lines.len()
    );
    for line in &old_lines {
        if new_set.contains(line) {
            let _ = writeln!(out, " {line}");
        } else {
            let _ = writeln!(out, "-{line}");
        }
    }
    for line in &new_lines {
        if !old_set.contains(line) {
            let _ = writeln!(out, "+{line}");
        }
    }
    out
}

fn apply_body_to_skill(
    store: &mut HypergraphStore,
    skill_id: NodeId,
    new_body: &str,
    add_trigger: Option<&str>,
) {
    if let Some(node) = store.node_mut(skill_id) {
        if let Some(trig) = add_trigger {
            let clean = trig.trim().to_string();
            if !clean.is_empty() && !node.triggers.iter().any(|t| t.eq_ignore_ascii_case(&clean)) {
                node.triggers.push(clean);
            }
        }
        let title = node.title.clone();
        let tags = node.tags.clone();
        // Re-derive fresh L1 digest from `new_body` so deleted/replaced rules never linger in L1!
        node.content = crate::model::TierContent::new(
            node.kind,
            &title,
            &tags,
            String::new(),
            new_body.to_string(),
        );
    }
}

fn restore_skill_content(
    store: &mut HypergraphStore,
    skill_id: NodeId,
    body: &str,
    digest: &str,
    triggers: &[String],
) {
    if let Some(node) = store.node_mut(skill_id) {
        node.triggers = triggers.to_vec();
        let title = node.title.clone();
        let tags = node.tags.clone();
        node.content = crate::model::TierContent::new(
            node.kind,
            &title,
            &tags,
            digest.to_string(),
            body.to_string(),
        );
    }
}

fn zip_eval_observations(
    before: &[(String, f64, bool)],
    after: &[(String, f64, bool)],
) -> Vec<PairedObservation> {
    before
        .iter()
        .zip(after.iter())
        .map(|((id, sa, pa), (_, sb, pb))| PairedObservation {
            case_id: id.clone(),
            score_a: *sa,
            score_b: *sb,
            pass_a: *pa,
            pass_b: *pb,
        })
        .collect()
}

fn compact_markdown_rules(markdown: &str) -> String {
    let mut seen_bullets: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    let mut prev_blank = false;

    for line in markdown.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !prev_blank {
                out.push(String::new());
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;
        if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
            let key = canonical_text(trimmed);
            if !key.is_empty() && !seen_bullets.insert(key) {
                continue;
            }
        }
        out.push(line.to_string());
    }
    // Also drop trailing empty lines.
    while out.last().is_some_and(String::is_empty) {
        out.pop();
    }
    out.join("\n")
}

fn normalize_bullet(raw: &str) -> String {
    raw.trim()
        .trim_start_matches("- ")
        .trim_start_matches("* ")
        .trim()
        .to_string()
}

fn canonical_text(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
