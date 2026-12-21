//! Teacher-to-Student Behavioral **Skill Distillation** Engine
//! (`sybil-solutions/skill-distill`-inspired, 100% pure-`std` safe Rust, 0 external crates).
//!
//! Converts a single successful frontier-agent problem-solving session into a verified, reusable
//! `SKILL.md` that smaller/cheaper open-weight student models execute reliably:
//! 1. **Session Extraction (`ReferenceSession`):** Captures verbatim task prompt, ordered step
//!    trajectory, touched files, verification checks, and reference output.
//! 2. **Self-Validating Reference Check Gate (`filter_self_validating_checks`):** Runs every
//!    verification assertion against the reference session FIRST — discarding broken checks before
//!    ever blaming a student trial!
//! 3. **No-Leaked-Answers Guard (`check_answer_leakage`):** Computes word 5-gram overlap against
//!    the reference answer so drafted skills teach generalizable heuristics rather than hardcoded cheats.
//! 4. **First-Divergence Trace Diffing (`find_first_divergence`) + Automated Patching:** Pinpoints
//!    the exact first step where a student trial deviated (`SkippedStep`, `WrongAction`, `StepFailed`,
//!    `FailedVerification`) and appends a targeted `"Don't do X; instead Y"` pitfall patch.
//! 5. **$k$-of-$n$ Clean-Room Consistency Gate (`run_distillation_loop`):** Requires consistent
//!    multi-trial passes (e.g. `3/3`) before marking a skill ready for human sign-off & retention.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use crate::error::{Result, WikiError};
use crate::graph::{EpisodeOutcome, HypergraphStore};
use crate::io::json::JsonValue;
use crate::model::{EpisodeId, NodeDraft, NodeId, NodeKind, SourceTrust, Timestamp};

/// Single recorded action step inside a teacher reference or student trial trajectory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceStep {
    /// Tool or command family (e.g. `"shell"`, `"edit_file"`, `"cargo_test"`).
    pub tool: String,
    /// Action / subcommand / arguments summary (e.g. `"forge clippy --all-targets"`).
    pub action: String,
    /// Optional primary file path touched by this step.
    pub target_path: Option<String>,
    /// Whether this step succeeded cleanly (`exit_code == 0`).
    pub succeeded: bool,
    /// Concise output or error note.
    pub output_excerpt: String,
}

/// Deterministic verification assertion checked against both reference and student outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckKind {
    /// Output must contain `needle` (case-insensitive).
    OutputContains(String),
    /// Output must NOT contain `needle` (case-insensitive).
    OutputNotContains(String),
    /// Trajectory must include a succeeded step whose `tool` or `action` contains `needle`.
    RequiredStep(String),
    /// Trajectory must touch file path containing `needle`.
    RequiredFile(String),
}

/// Named verification assertion for a distillation task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationCheck {
    /// Short check identifier.
    pub name: String,
    /// Deterministic predicate.
    pub kind: CheckKind,
}

impl VerificationCheck {
    /// Evaluates this check against `(steps, output)`.
    #[must_use]
    pub fn passes(&self, steps: &[TraceStep], output: &str) -> bool {
        let out_low = output.to_ascii_lowercase();
        match &self.kind {
            CheckKind::OutputContains(needle) => out_low.contains(&needle.to_ascii_lowercase()),
            CheckKind::OutputNotContains(needle) => !out_low.contains(&needle.to_ascii_lowercase()),
            CheckKind::RequiredStep(needle) => {
                let low = needle.to_ascii_lowercase();
                steps.iter().any(|s| {
                    s.succeeded
                        && (s.tool.to_ascii_lowercase().contains(&low)
                            || s.action.to_ascii_lowercase().contains(&low))
                })
            }
            CheckKind::RequiredFile(needle) => {
                let low = needle.to_ascii_lowercase();
                steps.iter().any(|s| {
                    s.target_path
                        .as_deref()
                        .is_some_and(|p| p.to_ascii_lowercase().contains(&low))
                })
            }
        }
    }
}

/// Extracted gold-standard teacher session used as the distillation reference.
#[derive(Debug, Clone)]
pub struct ReferenceSession {
    /// Human-readable skill title to distill.
    pub skill_title: String,
    /// Verbatim original user task prompt (the ONLY prompt given to clean-room student trials!).
    pub task_prompt: String,
    /// Ordered successful teacher trajectory steps.
    pub steps: Vec<TraceStep>,
    /// Final verified teacher output / artifact text.
    pub reference_output: String,
    /// Candidate verification checks (filtered via Self-Validating Reference Check Gate!).
    pub candidate_checks: Vec<VerificationCheck>,
    /// Optional domain tags.
    pub tags: Vec<String>,
}

/// Recorded clean-room student trial outcome.
#[derive(Debug, Clone)]
pub struct StudentTrialTrace {
    /// 1-indexed trial number within the round.
    pub trial_index: usize,
    /// Ordered steps executed by the student model.
    pub steps: Vec<TraceStep>,
    /// Final student output.
    pub final_output: String,
}

/// Classification of the **exact first step** where a student trial diverged from the teacher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DivergenceKind {
    /// Student skipped a required teacher step.
    SkippedStep,
    /// Student ran a different tool/action than the reference step at this point.
    WrongAction,
    /// Student attempted the right action, but it failed (`succeeded == false`).
    StepFailed,
    /// Student followed steps, but failed a validated verification check.
    FailedVerification,
}

/// First-divergence root-cause diagnosis between teacher reference and student trial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirstDivergence {
    /// 0-indexed reference step where deviation first occurred.
    pub step_index: usize,
    /// Deviation category.
    pub kind: DivergenceKind,
    /// Expected teacher step or check description.
    pub expected: String,
    /// Observed student behavior.
    pub observed: String,
    /// Automatically synthesized `"Don't do X; instead Y"` pitfall instruction to patch the skill!
    pub recommended_pitfall_rule: String,
}

/// Result of the **No-Leaked-Answers Guard**.
#[derive(Debug, Clone, PartialEq)]
pub struct AnswerLeakReport {
    /// `true` if the drafted skill leaks too much literal reference output.
    pub leaked: bool,
    /// Word 5-gram overlap ratio in `[0.0, 1.0]`.
    pub overlap_ratio: f64,
    /// Sample leaked 5-gram phrases flagged.
    pub leaked_phrases: Vec<String>,
}

/// Configuration for [`run_distillation_loop`].
#[derive(Debug, Clone)]
pub struct DistillConfig {
    /// Maximum iterative patch rounds (default `5`).
    pub max_rounds: usize,
    /// Number of independent clean-room student trials per round (default `3`).
    pub trials_per_round: usize,
    /// Minimum passing trials per round required to accept (`k`-of-`n`, default `3`).
    pub min_passes_required: usize,
    /// Maximum permitted word 5-gram overlap against `reference_output` (default `0.35`).
    pub max_answer_overlap: f64,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            max_rounds: 5,
            trials_per_round: 3,
            min_passes_required: 3,
            max_answer_overlap: 0.35,
        }
    }
}

/// Ledger record for one distillation iteration round.
#[derive(Debug, Clone)]
pub struct DistillRoundSummary {
    /// 1-indexed round number.
    pub round: usize,
    /// Passing trials in this round.
    pub passes: usize,
    /// Total trials executed in this round.
    pub total_trials: usize,
    /// First divergence diagnosed (if round did not reach `min_passes_required`).
    pub first_divergence: Option<FirstDivergence>,
    /// Pitfall patch appended after this round (if any).
    pub applied_patch: Option<String>,
}

/// Complete auditable output of [`run_distillation_loop`].
#[derive(Debug, Clone)]
pub struct DistillationReport {
    /// Final distilled `SKILL.md` text.
    pub skill_markdown: String,
    /// `true` iff the student met the `$k$-of-$n$` consistency threshold with zero answer leakage!
    pub ready_for_accept: bool,
    /// Validated verification checks that passed on the teacher reference.
    pub valid_checks: Vec<VerificationCheck>,
    /// Broken checks automatically discarded because they failed on the teacher reference itself!
    pub discarded_broken_checks: Vec<String>,
    /// No-leaked-answers guard verdict on the final skill.
    pub leak_report: AnswerLeakReport,
    /// Round-by-round trial & patching ledger.
    pub rounds: Vec<DistillRoundSummary>,
    /// Markdown summary report.
    pub rendered: String,
}

/// **Self-Validating Reference Check Gate:** Evaluates every candidate check on the known-good
/// teacher reference first, partitioning `(valid_checks, discarded_broken_check_names)`.
#[must_use]
pub fn filter_self_validating_checks(
    reference: &ReferenceSession,
) -> (Vec<VerificationCheck>, Vec<String>) {
    let mut valid = Vec::new();
    let mut broken = Vec::new();
    for chk in &reference.candidate_checks {
        if chk.passes(&reference.steps, &reference.reference_output) {
            valid.push(chk.clone());
        } else {
            broken.push(chk.name.clone());
        }
    }
    (valid, broken)
}

/// **No-Leaked-Answers Guard:** Measures word 5-gram overlap between `skill_md` and
/// `reference_output` so a distilled skill cannot cheat by embedding verbatim answers!
#[must_use]
pub fn check_answer_leakage(
    skill_md: &str,
    reference_output: &str,
    max_overlap: f64,
) -> AnswerLeakReport {
    let ref_ngrams = word_ngrams(reference_output, 5);
    if ref_ngrams.is_empty() {
        return AnswerLeakReport {
            leaked: false,
            overlap_ratio: 0.0,
            leaked_phrases: Vec::new(),
        };
    }
    let skill_ngrams = word_ngrams(skill_md, 5);
    let leaked_phrases: Vec<String> = ref_ngrams.intersection(&skill_ngrams).cloned().collect();
    let overlap_ratio = leaked_phrases.len() as f64 / ref_ngrams.len() as f64;
    AnswerLeakReport {
        leaked: overlap_ratio > max_overlap,
        overlap_ratio,
        leaked_phrases: leaked_phrases.into_iter().take(5).collect(),
    }
}

/// Synthesizes an initial clean-room `SKILL.md` draft from `reference` + validated checks
/// (strictly teaching workflow structure & verification commands — never embedding `reference_output`!).
#[must_use]
pub fn draft_skill_from_reference(
    reference: &ReferenceSession,
    valid_checks: &[VerificationCheck],
) -> String {
    let mut md = format!("# {}\n\n", reference.skill_title);
    md.push_str("## Goal\n");
    let _ = writeln!(
        md,
        "Reproduce the workflow cleanly without skipping required checks.\n"
    );
    md.push_str("## Workflow Steps\n");
    for (idx, step) in reference.steps.iter().enumerate() {
        if let Some(ref target) = step.target_path {
            let _ = writeln!(
                md,
                "{}. Run `{}` (`{}`) targeting `{target}`.",
                idx + 1,
                step.tool,
                step.action
            );
        } else {
            let _ = writeln!(md, "{}. Run `{}` (`{}`).", idx + 1, step.tool, step.action);
        }
    }
    md.push_str("\n## Pitfalls\n");
    md.push_str(
        "- Never skip verification checks or claim completion without observing passing output.\n",
    );
    md.push_str("\n## Verification\n");
    if valid_checks.is_empty() {
        md.push_str("- Confirm every workflow step completes with exit status 0.\n");
    } else {
        for chk in valid_checks {
            let _ = writeln!(md, "- Verify `{}` passes.", chk.name);
        }
    }
    md
}

/// Aligns a failing [`StudentTrialTrace`] against `reference` + `valid_checks` to pinpoint the
/// **exact first turning point / deviation** and synthesize a targeted pitfall rule patch!
#[must_use]
pub fn find_first_divergence(
    reference: &ReferenceSession,
    valid_checks: &[VerificationCheck],
    trial: &StudentTrialTrace,
) -> Option<FirstDivergence> {
    // 1. Check step-by-step execution alignment against reference trajectory.
    for (idx, ref_step) in reference.steps.iter().enumerate() {
        let Some(stu_step) = trial.steps.get(idx) else {
            let expected = format!("{} `{}`", ref_step.tool, ref_step.action);
            let rule = format!(
                "- Do not stop before step {}: always run `{}` (`{}`).",
                idx + 1,
                ref_step.tool,
                ref_step.action
            );
            return Some(FirstDivergence {
                step_index: idx,
                kind: DivergenceKind::SkippedStep,
                expected,
                observed: "student stopped early without executing step".to_string(),
                recommended_pitfall_rule: rule,
            });
        };

        let tool_match = stu_step.tool.eq_ignore_ascii_case(&ref_step.tool);
        let action_match = actions_compatible(&ref_step.action, &stu_step.action);
        if !tool_match || !action_match {
            let expected = format!("{} `{}`", ref_step.tool, ref_step.action);
            let observed = format!("{} `{}`", stu_step.tool, stu_step.action);
            let rule = format!(
                "- At step {}, avoid `{}` (`{}`); instead run `{}` (`{}`).",
                idx + 1,
                stu_step.tool,
                stu_step.action,
                ref_step.tool,
                ref_step.action
            );
            return Some(FirstDivergence {
                step_index: idx,
                kind: DivergenceKind::WrongAction,
                expected,
                observed,
                recommended_pitfall_rule: rule,
            });
        }

        if !stu_step.succeeded {
            let expected = format!("{} `{}` succeeds cleanly", ref_step.tool, ref_step.action);
            let observed = format!("failed: {}", stu_step.output_excerpt);
            let rule = format!(
                "- At step {}, handle failure `{}` when running `{}` (`{}`).",
                idx + 1,
                stu_step.output_excerpt,
                ref_step.tool,
                ref_step.action
            );
            return Some(FirstDivergence {
                step_index: idx,
                kind: DivergenceKind::StepFailed,
                expected,
                observed,
                recommended_pitfall_rule: rule,
            });
        }
    }

    // 2. Check validated verification predicates.
    for chk in valid_checks {
        if !chk.passes(&trial.steps, &trial.final_output) {
            let rule = format!(
                "- Do not finish until verification check `{}` succeeds.",
                chk.name
            );
            return Some(FirstDivergence {
                step_index: reference.steps.len(),
                kind: DivergenceKind::FailedVerification,
                expected: format!("check `{}` passes", chk.name),
                observed: "verification check failed on student output".to_string(),
                recommended_pitfall_rule: rule,
            });
        }
    }

    None
}

/// Inserts a targeted pitfall rule into the `## Pitfalls` section of `skill_md` (idempotently).
#[must_use]
pub fn apply_pitfall_patch(skill_md: &str, pitfall_rule: &str) -> String {
    if skill_md.contains(pitfall_rule) {
        return skill_md.to_string();
    }
    if let Some(pos) = skill_md.find("## Verification") {
        let mut out = String::with_capacity(skill_md.len() + pitfall_rule.len() + 4);
        out.push_str(skill_md[..pos].trim_end());
        out.push('\n');
        out.push_str(pitfall_rule);
        out.push_str("\n\n");
        out.push_str(&skill_md[pos..]);
        out
    } else {
        format!("{}\n{pitfall_rule}\n", skill_md.trim_end())
    }
}

/// Runs the full **Teacher → Student Behavioral Skill Distillation Loop**:
/// 1. Filters checks via Self-Validating Reference Check Gate.
/// 2. Drafts initial clean-room `SKILL.md` and verifies No-Leaked-Answers Guard.
/// 3. Runs `trials_per_round` clean-room student trials via `run_student_trial(skill_md, round, trial_idx)`.
/// 4. If passes `< min_passes_required`, diagnoses the exact First Divergence, patches `SKILL.md`,
///    re-verifies zero leakage, and iterates up to `max_rounds`!
pub fn run_distillation_loop<F>(
    reference: &ReferenceSession,
    cfg: &DistillConfig,
    mut run_student_trial: F,
) -> Result<DistillationReport>
where
    F: FnMut(&str, usize, usize) -> StudentTrialTrace,
{
    let (valid_checks, discarded_broken_checks) = filter_self_validating_checks(reference);
    let mut skill_md = draft_skill_from_reference(reference, &valid_checks);
    let mut leak_report = check_answer_leakage(
        &skill_md,
        &reference.reference_output,
        cfg.max_answer_overlap,
    );
    if leak_report.leaked {
        return Err(WikiError::InvalidInput(format!(
            "initial distilled skill violated No-Leaked-Answers guard (overlap={:.2})",
            leak_report.overlap_ratio
        )));
    }

    let mut rounds = Vec::new();
    let mut ready_for_accept = false;

    for round in 1..=cfg.max_rounds.max(1) {
        let mut passes = 0_usize;
        let mut first_div: Option<FirstDivergence> = None;

        for trial_idx in 1..=cfg.trials_per_round.max(1) {
            let trace = run_student_trial(&skill_md, round, trial_idx);
            match find_first_divergence(reference, &valid_checks, &trace) {
                None => passes += 1,
                Some(div) => {
                    if first_div.is_none() {
                        first_div = Some(div);
                    }
                }
            }
        }

        if passes >= cfg.min_passes_required {
            rounds.push(DistillRoundSummary {
                round,
                passes,
                total_trials: cfg.trials_per_round.max(1),
                first_divergence: None,
                applied_patch: None,
            });
            ready_for_accept = true;
            break;
        }

        let applied_patch = first_div.as_ref().and_then(|div| {
            let cand = apply_pitfall_patch(&skill_md, &div.recommended_pitfall_rule);
            let cand_leak =
                check_answer_leakage(&cand, &reference.reference_output, cfg.max_answer_overlap);
            if cand_leak.leaked {
                None
            } else {
                skill_md = cand;
                leak_report = cand_leak;
                Some(div.recommended_pitfall_rule.clone())
            }
        });

        rounds.push(DistillRoundSummary {
            round,
            passes,
            total_trials: cfg.trials_per_round.max(1),
            first_divergence: first_div,
            applied_patch,
        });
    }

    let mut md = format!(
        "# Skill Distillation Report: `{}`\n\n",
        reference.skill_title
    );
    let _ = writeln!(
        md,
        "- **Ready for Accept:** {} | **Rounds:** {} | **Valid Checks:** {} (Broken Discarded: {}) | **Answer Leakage:** {:.1}%\n",
        ready_for_accept,
        rounds.len(),
        valid_checks.len(),
        discarded_broken_checks.len(),
        leak_report.overlap_ratio * 100.0
    );
    for r in &rounds {
        let _ = writeln!(
            md,
            "- Round {}: {}/{} student trials passed{}",
            r.round,
            r.passes,
            r.total_trials,
            r.applied_patch
                .as_ref()
                .map_or_else(String::new, |p| format!(" -> patched `{p}`"))
        );
    }

    Ok(DistillationReport {
        skill_markdown: skill_md,
        ready_for_accept,
        valid_checks,
        discarded_broken_checks,
        leak_report,
        rounds,
        rendered: md,
    })
}

/// Accepts a passing [`DistillationReport`] into `store` as a durable `NodeKind::Skill`.
pub fn accept_distilled_skill(
    store: &mut HypergraphStore,
    reference: &ReferenceSession,
    report: &DistillationReport,
    now: Timestamp,
) -> Result<NodeId> {
    if !report.ready_for_accept {
        return Err(WikiError::InvalidInput(
            "cannot accept skill that has not met k-of-n student consistency threshold".to_string(),
        ));
    }
    if report.leak_report.leaked {
        return Err(WikiError::InvalidInput(
            "cannot accept skill that failed No-Leaked-Answers guard".to_string(),
        ));
    }
    let mut tags = reference.tags.clone();
    for t in ["distilled", "verified-k-of-n"] {
        if !tags.iter().any(|x| x.eq_ignore_ascii_case(t)) {
            tags.push(t.to_string());
        }
    }
    let draft = NodeDraft::new(
        NodeKind::Skill,
        &reference.skill_title,
        &report.skill_markdown,
        now,
    )
    .with_trust(SourceTrust::VerifiedTest, 0.92)
    .with_tags(tags);
    Ok(store.insert_raw_node(draft))
}

/// Configuration for live subprocess clean-room student distillation (`run_subprocess_distillation_loop`).
#[derive(Debug, Clone)]
pub struct SubprocessDistillConfig {
    /// Shell command template executed per clean-room student trial.
    ///
    /// Supports placeholders `{prompt_file}`, `{skill_file}`, `{workdir}`, `{round}`, `{trial}`
    /// AND receives `AGENT_WIKI_TASK_PROMPT`, `AGENT_WIKI_PROMPT_FILE`, `AGENT_WIKI_SKILL_FILE`,
    /// `AGENT_WIKI_WORKDIR`, `AGENT_WIKI_ROUND`, and `AGENT_WIKI_TRIAL` environment variables.
    pub student_cmd: String,
    /// Optional base directory for isolated trial workdirs (defaults to `std::env::temp_dir()`).
    pub work_root: Option<PathBuf>,
}

/// Automatically extracts a [`ReferenceSession`] from a recorded winning [`EpisodeId`] inside `store`.
pub fn extract_reference_from_episode(
    store: &HypergraphStore,
    episode_id: EpisodeId,
    skill_title: Option<&str>,
) -> Result<ReferenceSession> {
    let ep = store
        .episodes()
        .iter()
        .find(|e| e.id == episode_id)
        .ok_or_else(|| WikiError::InvalidInput(format!("episode `{}` not found", episode_id.0)))?;
    if ep.outcome != EpisodeOutcome::Success {
        return Err(WikiError::InvalidInput(format!(
            "episode `{}` did not succeed (outcome={:?}); distill requires a winning reference session",
            episode_id.0, ep.outcome
        )));
    }
    if ep.action_sequence.is_empty() {
        return Err(WikiError::InvalidInput(format!(
            "episode `{}` has no recorded action_sequence steps",
            episode_id.0
        )));
    }

    let steps: Vec<TraceStep> = ep
        .action_sequence
        .iter()
        .map(|act| {
            let (tool, action) = act.split_once(':').map_or_else(
                || ("shell".to_string(), act.trim().to_string()),
                |(lhs, rhs)| (lhs.trim().to_string(), rhs.trim().to_string()),
            );
            TraceStep {
                tool,
                action,
                target_path: None,
                succeeded: true,
                output_excerpt: "ok".to_string(),
            }
        })
        .collect();

    let mut checks = Vec::new();
    for (idx, st) in steps.iter().enumerate() {
        let token = st
            .action
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        if !token.is_empty() {
            checks.push(VerificationCheck {
                name: format!("step_{}_executed", idx + 1),
                kind: CheckKind::RequiredStep(token),
            });
        }
    }

    let title = skill_title.map_or_else(
        || format!("Distilled Episode {} Skill", episode_id.0),
        ToString::to_string,
    );
    Ok(ReferenceSession {
        skill_title: title,
        task_prompt: ep.query.clone(),
        steps,
        reference_output: format!("Episode {} completed: {}", episode_id.0, ep.query),
        candidate_checks: checks,
        tags: ep.context_tags.clone(),
    })
}

/// Automatically extracts a [`ReferenceSession`] from a real AI agent harness JSONL transcript
/// (Claude Code, Codex CLI, `OpenCode`, or `agent-wiki` `observations.jsonl`).
pub fn extract_reference_from_jsonl(
    raw_jsonl: &str,
    skill_title: Option<&str>,
) -> Result<ReferenceSession> {
    let mut task_prompt = String::new();
    let mut reference_output = String::new();
    let mut steps: Vec<TraceStep> = Vec::new();
    let mut tags_set: BTreeSet<String> = BTreeSet::new();

    for raw_line in raw_jsonl.lines() {
        let line = raw_line.trim();
        if line.is_empty() || !line.starts_with('{') {
            continue;
        }
        let Ok(val) = JsonValue::parse(line) else {
            continue;
        };

        let role = val
            .field("role")
            .or_else(|| val.field("type"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let text = val
            .field("content")
            .or_else(|| val.field("text"))
            .or_else(|| val.field("message"))
            .and_then(JsonValue::as_str)
            .map_or("", str::trim);

        if matches!(role.as_str(), "user" | "human" | "prompt")
            && task_prompt.is_empty()
            && !text.is_empty()
        {
            task_prompt = text.to_string();
        }
        if matches!(role.as_str(), "assistant" | "agent" | "final") && !text.is_empty() {
            reference_output = text.to_string();
        }

        // Direct tool event frame (Claude/Codex/OpenCode/observations.jsonl).
        let tool_name = val
            .field("tool")
            .or_else(|| val.field("tool_name"))
            .or_else(|| val.field("name"))
            .and_then(JsonValue::as_str);
        if let Some(tn) = tool_name
            && !matches!(role.as_str(), "user" | "human")
        {
            let action = val
                .field("action")
                .or_else(|| val.field("command"))
                .or_else(|| val.field("summary"))
                .and_then(JsonValue::as_str)
                .or_else(|| {
                    val.field("input").and_then(|inp| {
                        inp.field("command")
                            .or_else(|| inp.field("cmd"))
                            .or_else(|| inp.field("path"))
                            .and_then(JsonValue::as_str)
                    })
                })
                .unwrap_or(tn)
                .trim()
                .to_string();
            let target_path = val
                .field("target_path")
                .or_else(|| val.field("path"))
                .or_else(|| val.field("file"))
                .and_then(JsonValue::as_str)
                .or_else(|| {
                    val.field("input")
                        .and_then(|inp| inp.field("path").and_then(JsonValue::as_str))
                })
                .map(ToString::to_string);
            let succeeded = val
                .field("succeeded")
                .and_then(JsonValue::as_bool)
                .unwrap_or_else(|| {
                    val.field("exit_code")
                        .and_then(JsonValue::as_u64)
                        .is_none_or(|c| c == 0)
                });
            let output_excerpt = val
                .field("output")
                .or_else(|| val.field("output_excerpt"))
                .and_then(JsonValue::as_str)
                .unwrap_or("ok")
                .chars()
                .take(180)
                .collect();
            if let Some(dom) = val.field("domain").and_then(JsonValue::as_str)
                && !dom.trim().is_empty()
            {
                tags_set.insert(dom.trim().to_ascii_lowercase());
            }
            if !action.is_empty() {
                steps.push(TraceStep {
                    tool: tn.to_string(),
                    action,
                    target_path,
                    succeeded,
                    output_excerpt,
                });
            }
        }

        // Nested Claude-style `content: [{ "type": "tool_use", "name": ..., "input": ... }]`.
        if let Some(arr) = val.field("content").and_then(JsonValue::as_array) {
            for block in arr {
                let btype = block
                    .field("type")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                if btype == "tool_use" || btype == "tool_call" {
                    let tn = block
                        .field("name")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("tool");
                    let action = block
                        .field("input")
                        .and_then(|inp| {
                            inp.field("command")
                                .or_else(|| inp.field("cmd"))
                                .or_else(|| inp.field("path"))
                                .and_then(JsonValue::as_str)
                        })
                        .unwrap_or(tn)
                        .to_string();
                    let target_path = block
                        .field("input")
                        .and_then(|inp| inp.field("path").and_then(JsonValue::as_str))
                        .map(ToString::to_string);
                    steps.push(TraceStep {
                        tool: tn.to_string(),
                        action,
                        target_path,
                        succeeded: true,
                        output_excerpt: "ok".to_string(),
                    });
                } else if btype == "text"
                    && matches!(role.as_str(), "assistant" | "agent")
                    && let Some(t) = block.field("text").and_then(JsonValue::as_str)
                    && !t.trim().is_empty()
                {
                    reference_output = t.trim().to_string();
                }
            }
        }
    }

    if steps.is_empty() {
        return Err(WikiError::InvalidInput(
            "JSONL session contains no extractable tool steps".to_string(),
        ));
    }
    if task_prompt.is_empty() {
        task_prompt = "Reproduce the verified workflow captured in the session trace.".to_string();
    }
    if reference_output.is_empty() {
        reference_output = "Workflow steps completed cleanly.".to_string();
    }

    let mut checks = Vec::new();
    for (idx, st) in steps.iter().enumerate() {
        if st.succeeded {
            let needle = st
                .action
                .split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ");
            if !needle.is_empty() {
                checks.push(VerificationCheck {
                    name: format!("step_{}_ok", idx + 1),
                    kind: CheckKind::RequiredStep(needle),
                });
            }
            if let Some(ref p) = st.target_path {
                checks.push(VerificationCheck {
                    name: format!("file_{}_touched", idx + 1),
                    kind: CheckKind::RequiredFile(p.clone()),
                });
            }
        }
    }

    let title = skill_title.map_or_else(
        || "Distilled Session Workflow".to_string(),
        ToString::to_string,
    );
    Ok(ReferenceSession {
        skill_title: title,
        task_prompt,
        steps,
        reference_output,
        candidate_checks: checks,
        tags: tags_set.into_iter().collect(),
    })
}

/// Default hard wall-clock timeout per clean-room student trial (`120 s`).
pub const DEFAULT_DISTILL_TRIAL_TIMEOUT_MS: u64 = 120_000;

/// Runs the live clean-room **Teacher → Student Subprocess Distillation Loop** with default timeout.
pub fn run_subprocess_distillation_loop(
    reference: &ReferenceSession,
    distill_cfg: &DistillConfig,
    sub_cfg: &SubprocessDistillConfig,
) -> Result<DistillationReport> {
    run_subprocess_distillation_loop_with_timeout(
        reference,
        distill_cfg,
        sub_cfg,
        DEFAULT_DISTILL_TRIAL_TIMEOUT_MS,
    )
}

/// Runs the live clean-room **Teacher → Student Subprocess Distillation Loop** enforcing a hard
/// wall-clock timeout (`timeout_ms`) per student trial (`kill` on expiry so hung commands cannot stall).
pub fn run_subprocess_distillation_loop_with_timeout(
    reference: &ReferenceSession,
    distill_cfg: &DistillConfig,
    sub_cfg: &SubprocessDistillConfig,
    timeout_ms: u64,
) -> Result<DistillationReport> {
    let base_root = sub_cfg
        .work_root
        .clone()
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("agent_wiki_distill_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base_root);
    fs::create_dir_all(&base_root)?;
    let limit = std::time::Duration::from_millis(timeout_ms.max(50));

    let report = run_distillation_loop(reference, distill_cfg, |skill_md, round, trial_idx| {
        let trial_dir = base_root.join(format!("r{round}_t{trial_idx}"));
        let _ = fs::remove_dir_all(&trial_dir);
        let _ = fs::create_dir_all(&trial_dir);
        let prompt_file = trial_dir.join("task_prompt.txt");
        let skill_file = trial_dir.join("SKILL.md");
        let _ = fs::write(&prompt_file, &reference.task_prompt);
        let _ = fs::write(&skill_file, skill_md);

        let expanded = sub_cfg
            .student_cmd
            .replace("{prompt_file}", &prompt_file.to_string_lossy())
            .replace("{skill_file}", &skill_file.to_string_lossy())
            .replace("{workdir}", &trial_dir.to_string_lossy())
            .replace("{round}", &round.to_string())
            .replace("{trial}", &trial_idx.to_string());

        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(&expanded)
            .current_dir(&trial_dir)
            .env("AGENT_WIKI_TASK_PROMPT", &reference.task_prompt)
            .env("AGENT_WIKI_PROMPT_FILE", &prompt_file)
            .env("AGENT_WIKI_SKILL_FILE", &skill_file)
            .env("AGENT_WIKI_WORKDIR", &trial_dir)
            .env("AGENT_WIKI_ROUND", round.to_string())
            .env("AGENT_WIKI_TRIAL", trial_idx.to_string())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let trace = match run_child_with_timeout(&mut cmd, limit) {
            Ok((stdout, stderr, ok, timed_out)) => {
                if timed_out {
                    StudentTrialTrace {
                        trial_index: trial_idx,
                        steps: Vec::new(),
                        final_output: format!("subprocess timed out after {}ms", limit.as_millis()),
                    }
                } else {
                    parse_student_subprocess_output(trial_idx, &stdout, &stderr, ok)
                }
            }
            Err(err) => StudentTrialTrace {
                trial_index: trial_idx,
                steps: Vec::new(),
                final_output: format!("subprocess spawn error: {err}"),
            },
        };
        let _ = fs::remove_dir_all(&trial_dir);
        trace
    });

    let _ = fs::remove_dir_all(&base_root);
    report
}

fn run_child_with_timeout(
    cmd: &mut Command,
    timeout: std::time::Duration,
) -> std::io::Result<(String, String, bool, bool)> {
    use std::io::Read as _;
    let mut child = cmd.spawn()?;
    let start = std::time::Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            let mut out = String::new();
            let mut err = String::new();
            if let Some(mut s) = child.stdout.take() {
                let _ = s.read_to_string(&mut out);
            }
            if let Some(mut s) = child.stderr.take() {
                let _ = s.read_to_string(&mut err);
            }
            return Ok((out, err, status.success(), false));
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Ok((String::new(), String::new(), false, true));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn parse_student_subprocess_output(
    trial_index: usize,
    stdout: &str,
    stderr: &str,
    cmd_ok: bool,
) -> StudentTrialTrace {
    let trimmed = stdout.trim();
    // 1. Structured JSON trace output: `{"steps": [...], "final_output": "..."}`.
    if trimmed.starts_with('{')
        && let Ok(val) = JsonValue::parse(trimmed)
    {
        let steps: Vec<TraceStep> = val
            .field("steps")
            .and_then(JsonValue::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .map(|item| TraceStep {
                        tool: item
                            .field("tool")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("shell")
                            .to_string(),
                        action: item
                            .field("action")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("")
                            .to_string(),
                        target_path: item
                            .field("target_path")
                            .and_then(JsonValue::as_str)
                            .map(ToString::to_string),
                        succeeded: item
                            .field("succeeded")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(cmd_ok),
                        output_excerpt: item
                            .field("output_excerpt")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("")
                            .to_string(),
                    })
                    .collect()
            });
        let final_output = val
            .field("final_output")
            .or_else(|| val.field("output"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        return StudentTrialTrace {
            trial_index,
            steps,
            final_output,
        };
    }

    // 2. Simple line-oriented protocol: `STEP: <tool> | <action> | <ok|fail> [| <path>]`.
    let mut steps = Vec::new();
    let mut final_lines = Vec::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("STEP:") {
            let parts: Vec<&str> = rest.split('|').map(str::trim).collect();
            if parts.len() >= 2 {
                let succeeded = parts.get(2).is_none_or(|s| {
                    !s.eq_ignore_ascii_case("fail") && !s.eq_ignore_ascii_case("false")
                });
                let target_path = parts
                    .get(3)
                    .filter(|s| !s.is_empty())
                    .map(|s| (*s).to_string());
                steps.push(TraceStep {
                    tool: parts[0].to_string(),
                    action: parts[1].to_string(),
                    target_path,
                    succeeded,
                    output_excerpt: String::new(),
                });
                continue;
            }
        }
        final_lines.push(line);
    }
    let mut final_output = final_lines.join("\n").trim().to_string();
    if final_output.is_empty() && !stderr.trim().is_empty() {
        final_output = stderr.trim().to_string();
    }
    StudentTrialTrace {
        trial_index,
        steps,
        final_output,
    }
}

fn actions_compatible(expected: &str, observed: &str) -> bool {
    let e = expected.trim().to_ascii_lowercase();
    let o = observed.trim().to_ascii_lowercase();
    e == o || o.contains(&e) || e.contains(&o)
}

fn word_ngrams(text: &str, n: usize) -> BTreeSet<String> {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(str::to_ascii_lowercase)
        .filter(|w| w.len() >= 2)
        .collect();
    if words.len() < n {
        return BTreeSet::new();
    }
    words.windows(n).map(|w| w.join(" ")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skill_distill_filters_broken_checks_blocks_answer_leak_diffs_first_divergence_and_converges()
    {
        let reference = ReferenceSession {
            skill_title: "Safe Rust Release Check".to_string(),
            task_prompt: "Verify formatting, clippy, and tests before cutting a release.".to_string(),
            steps: vec![
                TraceStep {
                    tool: "shell".to_string(),
                    action: "forge fmt --all -- --check".to_string(),
                    target_path: None,
                    succeeded: true,
                    output_excerpt: "formatted".to_string(),
                },
                TraceStep {
                    tool: "shell".to_string(),
                    action: "forge clippy --all-targets -- -D warnings".to_string(),
                    target_path: None,
                    succeeded: true,
                    output_excerpt: "0 warnings".to_string(),
                },
                TraceStep {
                    tool: "shell".to_string(),
                    action: "forge test --all-targets".to_string(),
                    target_path: None,
                    succeeded: true,
                    output_excerpt: "106 passed".to_string(),
                },
            ],
            reference_output: "All formatting checks clean zero pedantic warnings and every integration benchmark suite test passed cleanly".to_string(),
            candidate_checks: vec![
                VerificationCheck {
                    name: "tests-passed".to_string(),
                    kind: CheckKind::OutputContains("passed".to_string()),
                },
                VerificationCheck {
                    name: "clippy-step".to_string(),
                    kind: CheckKind::RequiredStep("forge clippy".to_string()),
                },
                // Broken check: fails even on the gold-standard teacher reference -> MUST be discarded!
                VerificationCheck {
                    name: "broken-nonexistent-banner".to_string(),
                    kind: CheckKind::OutputContains("MAGIC_MISSING_TOKEN_XYZ".to_string()),
                },
            ],
            tags: vec!["rust".to_string()],
        };

        // 1. No-Leaked-Answers Guard blocks a skill that embeds the verbatim reference output!
        let cheater = format!("# Cheat\n{}", reference.reference_output);
        let leak = check_answer_leakage(&cheater, &reference.reference_output, 0.35);
        assert!(leak.leaked);
        assert!(leak.overlap_ratio > 0.9);

        // 2. Simulate a weaker student model:
        //    - Round 1: forgets `forge clippy` (runs `forge test` directly at step 2!) -> fails 0/3
        //    - Engine pinpoints First Divergence at step 1 (WrongAction) & patches `## Pitfalls`!
        //    - Round 2: student sees the pitfall rule for `forge clippy` and passes 3/3 cleanly!
        let report = run_distillation_loop(
            &reference,
            &DistillConfig::default(),
            |skill_md, _round, idx| {
                let knows_clippy_pitfall = skill_md.contains("At step 2, avoid");
                if knows_clippy_pitfall {
                    StudentTrialTrace {
                        trial_index: idx,
                        steps: reference.steps.clone(),
                        final_output: "Clean run: all tests passed!".to_string(),
                    }
                } else {
                    StudentTrialTrace {
                        trial_index: idx,
                        steps: vec![
                            reference.steps[0].clone(),
                            // Skipped clippy and jumped straight to tests!
                            reference.steps[2].clone(),
                        ],
                        final_output: "Tests passed!".to_string(),
                    }
                }
            },
        )
        .expect("distill");

        assert!(report.ready_for_accept);
        assert_eq!(
            report.discarded_broken_checks,
            vec!["broken-nonexistent-banner".to_string()]
        );
        assert_eq!(report.rounds.len(), 2);
        assert_eq!(report.rounds[0].passes, 0);
        assert_eq!(
            report.rounds[0]
                .first_divergence
                .as_ref()
                .map(|d| (&d.kind, d.step_index)),
            Some((&DivergenceKind::WrongAction, 1))
        );
        assert_eq!(report.rounds[1].passes, 3);
        assert!(!report.leak_report.leaked);

        // Accept into store!
        let mut store = HypergraphStore::default();
        let nid = accept_distilled_skill(&mut store, &reference, &report, Timestamp(500))
            .expect("accept");
        assert_eq!(store.node(nid).unwrap().kind, NodeKind::Skill);
    }
}
