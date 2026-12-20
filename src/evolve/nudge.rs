//! Online Friction Detector, Proactive `memory_nudge` / `skill_nudge` Engine &
//! 14-Day Stale / 30-Day Archive Skill Lifecycle (`Hermes` + `ReMem` Think-Act-Refine, pure `std` Rust).
//!
//! Eliminates the #1 failure mode of manual knowledge bases — agents forgetting to save lessons —
//! by automatically scanning completed turns and tool traces for 5 high-signal learning triggers:
//! 1. **Tool Retry-Then-Succeed Workarounds** ($\ge 2$ failures followed by a winning call)
//! 2. **Explicit User Corrections** (`"no, don't..."`, `"always..."`, `"never..."`, `"instead of..."`)
//! 3. **Complex Unguided Multi-Step Wins** ($\ge 5$ tool calls with no active `SKILL.md`)
//! 4. **Tool Mis-Selection Errors** (repeated invalid-arg / wrong-tool errors → tool schema refinement)
//! 5. **Unused Agent-Created Skill Lifecycle** (Hermes-style 14d stale warning / 30d archival)

use std::collections::{BTreeMap, BTreeSet};

use crate::error::Result;
use crate::evolve::curator::{PlaybookDelta, curate_node_playbook};
use crate::evolve::instincts::{InstinctConfig, observe_instinct};
use crate::evolve::ledger::{ApprovalStatus, MutationTarget};
use crate::evolve::shield::{SecuritySeverity, scan_text_security};
use crate::graph::{EpisodeOutcome, HypergraphStore, retain_node};
use crate::model::{NodeDraft, NodeId, NodeKind, NodeStatus, SourceTrust, Timestamp};
use crate::retrieval::tokenizer::token_jaccard;

/// Single tool invocation observed during an agent turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallTrace {
    /// Tool identifier (e.g. `"run_command"`, `"wiki_search"`, `"edit_file"`).
    pub tool_name: String,
    /// Concise summary of command or arguments used.
    pub args_summary: String,
    /// Whether this invocation succeeded.
    pub succeeded: bool,
    /// Optional error message emitted on failure.
    pub error_message: Option<String>,
    /// Approximate token overhead of this tool call.
    pub tokens: usize,
}

/// Completed interactive agent turn submitted to [`review_turn_and_nudge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnObservation {
    /// Session identifier.
    pub session_id: String,
    /// Active project/repo scope (`"global"` if cross-project).
    pub project_id: String,
    /// User prompt or feedback message for this turn.
    pub user_message: String,
    /// Concise summary of what the agent accomplished or encountered.
    pub agent_summary: String,
    /// Ordered sequence of tool invocations executed in this turn.
    pub tool_calls: Vec<ToolCallTrace>,
    /// Any existing `Skill` / `Workflow` nodes active during this turn.
    pub used_skills: Vec<NodeId>,
    /// Final outcome of the turn.
    pub outcome: EpisodeOutcome,
    /// Logical turn timestamp.
    pub timestamp: Timestamp,
}

/// Category of proactive self-improvement nudge detected by [`review_turn_and_nudge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NudgeKind {
    /// Distill a novel multi-step successful workflow into a reusable `SKILL.md` candidate.
    CreateSkill,
    /// Append a targeted rule/lesson into an existing skill's ACE playbook.
    PatchSkillBullet,
    /// Record a pitfall / workaround discovered after a retry loop.
    RecordPitfall,
    /// Save a verified command/code snippet into `## Dynamic Cheatsheet`.
    AddCheatsheetSnippet,
    /// Update the dialectic user/environment preference model from an explicit user correction.
    UpdateUserModel,
    /// Refine a tool's description after repeated tool mis-selection / schema errors.
    UpdateToolDescription,
    /// Archive an unused stale agent-authored skill.
    ArchiveStaleSkill,
}

impl NudgeKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CreateSkill => "create_skill",
            Self::PatchSkillBullet => "patch_skill_bullet",
            Self::RecordPitfall => "record_pitfall",
            Self::AddCheatsheetSnippet => "add_cheatsheet_snippet",
            Self::UpdateUserModel => "update_user_model",
            Self::UpdateToolDescription => "update_tool_description",
            Self::ArchiveStaleSkill => "archive_stale_skill",
        }
    }
}

/// Structured self-improvement proposal produced by the friction detector.
#[derive(Debug, Clone, PartialEq)]
pub struct ProposedNudge {
    /// Nudge category.
    pub kind: NudgeKind,
    /// Heuristic confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Short descriptive title.
    pub title: String,
    /// Root-cause explanation of why this nudge fired.
    pub rationale: String,
    /// Optional target node ID.
    pub target_node: Option<NodeId>,
    /// Optional target tool name (for `UpdateToolDescription`).
    pub target_tool: Option<String>,
    /// Proposed rule text, lesson, or skill body.
    pub content: String,
    /// Optional verified command/snippet for `Dynamic Cheatsheet`.
    pub verified_snippet: Option<String>,
    /// Ledger mutation ID if committed or queued as `Pending`.
    pub ledger_mutation_id: Option<u64>,
    /// Whether this nudge was committed immediately (`true`) or queued pending approval (`false`).
    pub auto_applied: bool,
}

/// Configuration for [`review_turn_and_nudge`] and [`sweep_stale_skills`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NudgeConfig {
    /// When `true` (`Hermes` `write_approval` mode), mutations are queued in `EvolutionLedger` as `Pending`.
    pub write_approval_required: bool,
    /// Minimum successful tool calls without an active skill to propose creating a new `SKILL.md`.
    pub min_steps_for_new_skill: usize,
    /// Minimum failed calls before a succeeding workaround to trigger a retry-loop pitfall + cheatsheet.
    pub retry_loop_threshold: usize,
    /// Logical ticks before an unused agent-created skill is marked stale (default `14 * 86_400`).
    pub stale_after_ticks: u64,
    /// Logical ticks before an unused agent-created skill is archived (default `30 * 86_400`).
    pub archive_after_ticks: u64,
}

impl Default for NudgeConfig {
    fn default() -> Self {
        Self {
            write_approval_required: false,
            min_steps_for_new_skill: 5,
            retry_loop_threshold: 2,
            stale_after_ticks: 14 * 86_400,
            archive_after_ticks: 30 * 86_400,
        }
    }
}

/// Summary returned by [`review_turn_and_nudge`].
#[derive(Debug, Clone, Default)]
pub struct TurnReviewReport {
    /// All nudges detected during this turn review.
    pub nudges: Vec<ProposedNudge>,
    /// Count of nudges automatically applied to the hypergraph.
    pub auto_applied: usize,
    /// Count of nudges queued in the `Pending` approval queue.
    pub queued_pending: usize,
    /// Count of unsafe proposals blocked by `AgentShield`.
    pub security_blocked: usize,
}

/// Summary returned by [`sweep_stale_skills`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillLifecycleReport {
    /// Unused agent-authored skills past `stale_after_ticks` (warning tier).
    pub stale_warnings: Vec<NodeId>,
    /// Unused agent-authored skills past `archive_after_ticks` automatically archived.
    pub archived_skills: Vec<NodeId>,
}

/// Inspects a completed agent turn for friction, user corrections, retry workarounds, tool schema
/// errors, and novel multi-step successes — emitting and applying/queuing structured nudges.
pub fn review_turn_and_nudge(
    store: &mut HypergraphStore,
    obs: &TurnObservation,
    cfg: NudgeConfig,
) -> Result<TurnReviewReport> {
    let mut report = TurnReviewReport::default();
    let mut detected: Vec<ProposedNudge> = Vec::new();

    // 1. Explicit User Correction Detection -> Dialectic User Model + Skill Patch!
    if let Some(correction) = extract_user_correction(&obs.user_message) {
        let target_skill = obs.used_skills.first().copied();
        detected.push(ProposedNudge {
            kind: NudgeKind::UpdateUserModel,
            confidence: 0.94,
            title: "User Correction Preference".to_string(),
            rationale: "Explicit user correction detected in turn message".to_string(),
            target_node: target_skill,
            target_tool: None,
            content: correction.clone(),
            verified_snippet: None,
            ledger_mutation_id: None,
            auto_applied: false,
        });
        if let Some(sk_id) = target_skill {
            detected.push(ProposedNudge {
                kind: NudgeKind::PatchSkillBullet,
                confidence: 0.90,
                title: "Patch Skill From User Correction".to_string(),
                rationale: "Active skill contradicted user preference; adding ACE rule".to_string(),
                target_node: Some(sk_id),
                target_tool: None,
                content: correction,
                verified_snippet: None,
                ledger_mutation_id: None,
                auto_applied: false,
            });
        }
    }

    // 2. Retry-Then-Succeed Workaround Detection -> RecordPitfall + Dynamic Cheatsheet!
    let failed_calls: Vec<&ToolCallTrace> =
        obs.tool_calls.iter().filter(|t| !t.succeeded).collect();
    let last_success = obs.tool_calls.iter().rev().find(|t| t.succeeded);
    if failed_calls.len() >= cfg.retry_loop_threshold
        && obs.outcome == EpisodeOutcome::Success
        && let Some(winner) = last_success
    {
        let err_sig = failed_calls
            .first()
            .and_then(|f| f.error_message.as_deref())
            .unwrap_or("repeated tool failure");
        let pitfall_rule = format!(
            "Avoid `{}` failing with `{}`; use verified `{}: {}` instead.",
            failed_calls[0].args_summary, err_sig, winner.tool_name, winner.args_summary
        );
        detected.push(ProposedNudge {
            kind: NudgeKind::RecordPitfall,
            confidence: 0.91,
            title: format!("Workaround for {}", winner.tool_name),
            rationale: format!(
                "Detected {}-failure retry loop resolved by `{}`",
                failed_calls.len(),
                winner.args_summary
            ),
            target_node: obs.used_skills.first().copied(),
            target_tool: Some(winner.tool_name.clone()),
            content: pitfall_rule,
            verified_snippet: Some(winner.args_summary.clone()),
            ledger_mutation_id: None,
            auto_applied: false,
        });
        detected.push(ProposedNudge {
            kind: NudgeKind::AddCheatsheetSnippet,
            confidence: 0.89,
            title: format!("Verified {} workaround", winner.tool_name),
            rationale: "Verified command succeeded after retry loop".to_string(),
            target_node: obs.used_skills.first().copied(),
            target_tool: Some(winner.tool_name.clone()),
            content: format!("Verified working command after error `{err_sig}`"),
            verified_snippet: Some(winner.args_summary.clone()),
            ledger_mutation_id: None,
            auto_applied: false,
        });
    }

    // 3. Tool Mis-Selection / Invalid-Argument Detection -> UpdateToolDescription!
    let mut tool_schema_errs: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for tc in &failed_calls {
        if let Some(ref msg) = tc.error_message {
            let low = msg.to_ascii_lowercase();
            if low.contains("invalid")
                || low.contains("missing")
                || low.contains("unknown flag")
                || low.contains("usage:")
                || low.contains("schema")
                || low.contains("expected ")
            {
                tool_schema_errs
                    .entry(tc.tool_name.as_str())
                    .or_default()
                    .push(msg.as_str());
            }
        }
    }
    for (tool, errs) in tool_schema_errs {
        if errs.len() >= cfg.retry_loop_threshold {
            let hint = format!(
                "Clarification: avoid `{}` (observed {}x).",
                errs[0],
                errs.len()
            );
            detected.push(ProposedNudge {
                kind: NudgeKind::UpdateToolDescription,
                confidence: 0.87,
                title: format!("Refine tool description for `{tool}`"),
                rationale: format!(
                    "Repeated schema/argument failures ({}x) on tool `{tool}`",
                    errs.len()
                ),
                target_node: None,
                target_tool: Some(tool.to_string()),
                content: hint,
                verified_snippet: None,
                ledger_mutation_id: None,
                auto_applied: false,
            });
        }
    }

    // 4. Complex Unguided Multi-Step Win -> Propose New Reusable SKILL.md!
    let success_calls: Vec<&ToolCallTrace> =
        obs.tool_calls.iter().filter(|t| t.succeeded).collect();
    if obs.outcome == EpisodeOutcome::Success
        && obs.used_skills.is_empty()
        && success_calls.len() >= cfg.min_steps_for_new_skill
    {
        let steps_md: Vec<String> = success_calls
            .iter()
            .enumerate()
            .map(|(i, tc)| format!("- Step {}: `{}` — {}", i + 1, tc.tool_name, tc.args_summary))
            .collect();
        let body = format!(
            "# Learned Skill: {}\n\n## Procedure\n{}",
            obs.agent_summary.trim(),
            steps_md.join("\n")
        );
        detected.push(ProposedNudge {
            kind: NudgeKind::CreateSkill,
            confidence: 0.86,
            title: format!("Learned: {}", compact_title(&obs.agent_summary)),
            rationale: format!(
                "Complex {}-step unguided success with no active skill",
                success_calls.len()
            ),
            target_node: None,
            target_tool: None,
            content: body,
            verified_snippet: success_calls.last().map(|s| s.args_summary.clone()),
            ledger_mutation_id: None,
            auto_applied: false,
        });
    }

    // Apply or queue each detected nudge behind AgentShield!
    for mut nudge in detected {
        if is_unsafe_nudge(&nudge) {
            report.security_blocked += 1;
            continue;
        }
        apply_or_queue_nudge(store, obs, &mut nudge, cfg.write_approval_required)?;
        if nudge.auto_applied {
            report.auto_applied += 1;
        } else if nudge.ledger_mutation_id.is_some() {
            report.queued_pending += 1;
        }
        report.nudges.push(nudge);
    }

    Ok(report)
}

/// Enforces `Hermes`-style unused skill lifecycle: flags unused agent-authored skills older than
/// `stale_after_ticks` (14d) and archives those older than `archive_after_ticks` (30d).
pub fn sweep_stale_skills(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: NudgeConfig,
) -> SkillLifecycleReport {
    let mut rep = SkillLifecycleReport::default();
    let mut to_archive: Vec<(NodeId, String)> = Vec::new();

    for node in store.nodes() {
        if node.kind != NodeKind::Skill || node.status != NodeStatus::Active {
            continue;
        }
        // Protect human-authored specs and verified-test golden skills from auto-archival.
        if matches!(
            node.source_trust,
            SourceTrust::HumanSpec | SourceTrust::VerifiedTest
        ) {
            continue;
        }
        let last_activity = node
            .actr
            .accesses
            .last()
            .copied()
            .unwrap_or(node.temporal.tx_from);
        let idle = now.raw().saturating_sub(last_activity.raw());
        if idle >= cfg.archive_after_ticks {
            to_archive.push((node.id, node.content.full.clone()));
        } else if idle >= cfg.stale_after_ticks {
            rep.stale_warnings.push(node.id);
        }
    }

    for (nid, prev_body) in to_archive {
        if let Some(n) = store.node_mut(nid) {
            n.status = NodeStatus::Archived;
            n.temporal.close_valid(now);
        }
        let _ = store.evolution_ledger_mut().append(
            now,
            MutationTarget::SkillNode(nid),
            "archive_stale_skill",
            format!(
                "Archived unused agent-created skill after {} ticks idle",
                cfg.archive_after_ticks
            ),
            prev_body,
            String::new(),
            Vec::new(),
            0.0,
            None,
            ApprovalStatus::AutoCommitted,
        );
        rep.archived_skills.push(nid);
    }

    rep
}

fn apply_or_queue_nudge(
    store: &mut HypergraphStore,
    obs: &TurnObservation,
    nudge: &mut ProposedNudge,
    require_approval: bool,
) -> Result<()> {
    match nudge.kind {
        NudgeKind::UpdateUserModel => {
            let slot = infer_preference_slot(store, &nudge.content);
            let target = MutationTarget::UserModel(slot.clone());
            if require_approval
                && store
                    .evolution_ledger()
                    .has_identical_pending(&target, &nudge.content)
            {
                return Ok(());
            }
            let before = store
                .dialectic_model()
                .get_statement(&slot)
                .unwrap_or_default()
                .to_string();
            let status = if require_approval {
                ApprovalStatus::Pending
            } else {
                store.dialectic_model_mut().observe_user_preference(
                    &slot,
                    &nudge.content,
                    SourceTrust::HumanSpec,
                    true,
                    obs.timestamp,
                );
                let _ = observe_instinct(
                    store,
                    &obs.project_id,
                    "user_preference",
                    &slot,
                    &nudge.content,
                    obs.timestamp,
                    InstinctConfig::default(),
                );
                nudge.auto_applied = true;
                ApprovalStatus::AutoCommitted
            };
            let rec = store.evolution_ledger_mut().append(
                obs.timestamp,
                target,
                "nudge_user_model",
                nudge.rationale.clone(),
                before,
                nudge.content.clone(),
                Vec::new(),
                0.0,
                None,
                status,
            );
            nudge.ledger_mutation_id = Some(rec.id);
        }
        NudgeKind::PatchSkillBullet
        | NudgeKind::RecordPitfall
        | NudgeKind::AddCheatsheetSnippet => {
            if let Some(target_id) = nudge.target_node {
                let delta = match nudge.kind {
                    NudgeKind::AddCheatsheetSnippet => PlaybookDelta::AddVerifiedSnippet {
                        title: nudge.title.clone(),
                        snippet: nudge
                            .verified_snippet
                            .clone()
                            .unwrap_or_else(|| nudge.content.clone()),
                    },
                    NudgeKind::RecordPitfall => PlaybookDelta::AddBullet {
                        section: "Pitfalls".to_string(),
                        text: nudge.content.clone(),
                        protected: false,
                    },
                    _ => PlaybookDelta::AddBullet {
                        section: "Guidelines".to_string(),
                        text: nudge.content.clone(),
                        protected: false,
                    },
                };
                let (_, mid) = curate_node_playbook(
                    store,
                    target_id,
                    &[delta],
                    nudge.rationale.clone(),
                    Vec::new(),
                    require_approval,
                    obs.timestamp,
                )?;
                nudge.ledger_mutation_id = mid;
                nudge.auto_applied = !require_approval && mid.is_some();
            } else if !require_approval {
                // No active skill yet -> capture as a project-scoped instinct!
                let _ = observe_instinct(
                    store,
                    &obs.project_id,
                    "workaround",
                    &nudge.title,
                    &nudge.content,
                    obs.timestamp,
                    InstinctConfig::default(),
                );
                nudge.auto_applied = true;
            }
        }
        NudgeKind::UpdateToolDescription => {
            if let Some(ref tool) = nudge.target_tool {
                let before = store.tool_description(tool).unwrap_or_default().to_string();
                let after = if before.is_empty() {
                    nudge.content.clone()
                } else if before.contains(&nudge.content) {
                    before.clone()
                } else {
                    format!("{before} {}", nudge.content)
                };
                if after != before {
                    let target = MutationTarget::ToolDescription(tool.clone());
                    if require_approval
                        && store
                            .evolution_ledger()
                            .has_identical_pending(&target, &after)
                    {
                        return Ok(());
                    }
                    let status = if require_approval {
                        ApprovalStatus::Pending
                    } else {
                        store.set_tool_description(tool.clone(), after.clone());
                        nudge.auto_applied = true;
                        ApprovalStatus::AutoCommitted
                    };
                    let rec = store.evolution_ledger_mut().append(
                        obs.timestamp,
                        target,
                        "nudge_tool_desc",
                        nudge.rationale.clone(),
                        before,
                        after,
                        Vec::new(),
                        0.0,
                        None,
                        status,
                    );
                    nudge.ledger_mutation_id = Some(rec.id);
                }
            }
        }
        NudgeKind::CreateSkill => {
            // Deduplicate against existing active/candidate skills so repeated wins reinforce
            // instead of spawning duplicate `Learned:` skill nodes!
            let norm_proj = obs.project_id.trim().to_ascii_lowercase();
            let existing_skill = store
                .nodes()
                .find(|n| {
                    n.kind == NodeKind::Skill
                        && matches!(n.status, NodeStatus::Active | NodeStatus::Candidate)
                        && (n.project_scope.as_deref().unwrap_or("global") == norm_proj
                            || norm_proj == "global")
                        && (n.title.eq_ignore_ascii_case(&nudge.title)
                            || token_jaccard(&n.title, &nudge.title) >= 0.72)
                })
                .map(|n| n.id);

            if let Some(existing_id) = existing_skill {
                nudge.target_node = Some(existing_id);
                let mut deltas = vec![PlaybookDelta::MergeDuplicates];
                if let Some(ref snip) = nudge.verified_snippet {
                    deltas.insert(
                        0,
                        PlaybookDelta::AddVerifiedSnippet {
                            title: nudge.title.clone(),
                            snippet: snip.clone(),
                        },
                    );
                }
                let (_, mid) = curate_node_playbook(
                    store,
                    existing_id,
                    &deltas,
                    "Reinforced existing learned skill on repeated multi-step success",
                    Vec::new(),
                    require_approval,
                    obs.timestamp,
                )?;
                nudge.ledger_mutation_id = mid;
                nudge.auto_applied = !require_approval;
                return Ok(());
            }

            let status_node = if require_approval {
                NodeStatus::Candidate
            } else {
                NodeStatus::Active
            };
            let draft = NodeDraft::new(
                NodeKind::Skill,
                nudge.title.clone(),
                nudge.content.clone(),
                obs.timestamp,
            )
            .with_status(status_node)
            .with_project_scope(&obs.project_id)
            .with_tags(["auto_learned", "nudge"])
            .with_trust(SourceTrust::AgentObserved, 0.80);
            let out = retain_node(store, draft)?;
            nudge.target_node = Some(out.node_id);
            let ledger_status = if require_approval {
                ApprovalStatus::Pending
            } else {
                nudge.auto_applied = true;
                ApprovalStatus::AutoCommitted
            };
            let rec = store.evolution_ledger_mut().append(
                obs.timestamp,
                MutationTarget::SkillNode(out.node_id),
                "nudge_create_skill",
                nudge.rationale.clone(),
                String::new(),
                nudge.content.clone(),
                Vec::new(),
                0.0,
                None,
                ledger_status,
            );
            nudge.ledger_mutation_id = Some(rec.id);
        }
        NudgeKind::ArchiveStaleSkill => {}
    }
    Ok(())
}

fn extract_user_correction(msg: &str) -> Option<String> {
    let trimmed = msg.trim();
    if trimmed.len() < 8 {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();

    // 1. Explicit imperatives, negations, migrations, and reproach cues.
    let explicit_markers = [
        "no, don't ",
        "no, do not ",
        "don't use ",
        "do not use ",
        "never use ",
        "always use ",
        "always run ",
        "stop using ",
        "instead of ",
        "rather than ",
        "prefer ",
        "actually, ",
        "from now on",
        "switched from ",
        "switched to ",
        "migrated from ",
        "migrated to ",
        "moved from ",
        "in favor of ",
        "why did you ",
        "why didn't you ",
        "why did you not ",
        "you forgot to ",
        "you skipped ",
        "you should have ",
        "that's wrong",
        "that is wrong",
        "this repo uses ",
        "this project uses ",
        "remember to ",
        "make sure to ",
    ];
    if explicit_markers.iter().any(|m| low.contains(m)) {
        return Some(trimmed.chars().take(220).collect());
    }

    // 2. Implicit contrastive corrections: "use bun, not npm", "postgres, not mysql",
    //    "we replaced X with Y", or declarative "we use X".
    let imperative_always_never = low.starts_with("always ")
        || low.starts_with("never ")
        || low.contains(", always ")
        || low.contains(", never ")
        || low.contains("please always ")
        || low.contains("please never ");
    let contrastive_comma = low.contains(", not ")
        && !low.starts_with("if ")
        && !low.starts_with("when ")
        && !low.starts_with("while ");
    let contrastive_verb = (low.starts_with("use ")
        || low.starts_with("run ")
        || low.starts_with("keep ")
        || low.starts_with("write "))
        && low.contains(" not ");
    let replaced_with = low.contains("replaced ") && low.contains(" with ");
    let declarative_stack = low.contains("we use ")
        && !low.contains("can we use ")
        && !low.contains("should we use ")
        && !low.contains("could we use ")
        && !low.contains("do we use ");

    if imperative_always_never
        || contrastive_comma
        || contrastive_verb
        || replaced_with
        || declarative_stack
    {
        Some(trimmed.chars().take(220).collect())
    } else {
        None
    }
}

/// Domain-agnostic preference slot inference combining:
/// 1. **Live `OntologySchema` Subsumption:** If a token maps to an ontology type with a parent
///    (e.g., `amiodarone is_a cardiology`, `zig is_a language`), emits `<parent>::<type>`.
/// 2. **Existing `DialecticModel` Slot Continuity:** Reuses an existing user/env slot when token
///    Jaccard + char-trigram cosine exceeds `0.32` so follow-up corrections update the same slot.
/// 3. **Weighted Canonical Workspace Prototypes** (highest-overlap wins instead of ordered if/else).
/// 4. **Corpus-IDF Highest-Specificity Noun Fallback:** Picks the rarest, highest-IDF domain term
///    rather than grabbing an arbitrary first word.
fn infer_preference_slot(store: &HypergraphStore, text: &str) -> String {
    const FILLER: &[&str] = &[
        "always", "never", "dont", "instead", "prefer", "actually", "please", "switched",
        "migrated", "moved", "replaced", "forgot", "skipped", "should", "wrong", "from", "with",
        "that", "this", "use", "using", "run", "keep", "write", "the", "and", "for", "not", "our",
        "your", "when", "into", "over", "only", "make", "sure",
    ];
    const SLOT_PROTOTYPES: &[(&str, &[&str])] = &[
        (
            "tooling::package_manager",
            &[
                "bun", "npm", "pnpm", "yarn", "cargo", "uv", "pip", "poetry", "conda", "brew",
            ],
        ),
        (
            "workflow::verification",
            &[
                "test",
                "tests",
                "pytest",
                "jest",
                "vitest",
                "clippy",
                "lint",
                "fmt",
                "format",
                "typecheck",
                "mypy",
                "ruff",
                "eslint",
                "prettier",
                "ci",
            ],
        ),
        (
            "architecture::database",
            &[
                "postgres",
                "postgresql",
                "sqlite",
                "mysql",
                "redis",
                "dragonfly",
                "valkey",
                "mongo",
                "mongodb",
                "dynamodb",
                "firestore",
                "supabase",
                "database",
                "sql",
            ],
        ),
        (
            "workflow::git",
            &[
                "commit",
                "commits",
                "branch",
                "rebase",
                "merge",
                "squash",
                "pr",
                "push",
                "git",
                "changelog",
                "tag",
                "pull",
            ],
        ),
        (
            "style::communication",
            &[
                "brief", "concise", "verbose", "markdown", "emoji", "bullet", "summary", "terse",
                "caveman",
            ],
        ),
        (
            "security::policy",
            &[
                "secret",
                "secrets",
                "token",
                "auth",
                "oauth",
                "jwt",
                "tls",
                "https",
                "sanitize",
                "rbac",
                "backup",
                "backups",
                "production",
                "prod",
            ],
        ),
        (
            "ops::deployment",
            &[
                "deploy",
                "canary",
                "rollback",
                "staging",
                "terraform",
                "helm",
                "aws",
                "gcp",
                "vercel",
                "cloudflare",
                "nginx",
            ],
        ),
        (
            "architecture::api",
            &[
                "rest",
                "graphql",
                "grpc",
                "trpc",
                "websocket",
                "http",
                "fastapi",
                "axum",
                "actix",
                "express",
                "nextjs",
                "endpoint",
                "port",
            ],
        ),
        (
            "tooling::runtime",
            &[
                "node",
                "deno",
                "python",
                "rust",
                "tokio",
                "docker",
                "podman",
                "kubernetes",
                "k8s",
                "vite",
                "webpack",
                "turbopack",
                "esbuild",
            ],
        ),
        (
            "style::code",
            &[
                "btreemap",
                "hashmap",
                "unsafe",
                "unwrap",
                "async",
                "sync",
                "typing",
                "types",
                "snake_case",
                "camelcase",
                "docstring",
            ],
        ),
    ];

    let low = text.to_ascii_lowercase();
    let words_vec: Vec<&str> = low
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .collect();
    let words: BTreeSet<&str> = words_vec.iter().copied().collect();

    // 1. Live `OntologySchema` subsumption (`child is_a parent` -> `parent::child`).
    if !store.ontology().is_empty() {
        for &w in &words_vec {
            if w.len() >= 3
                && !FILLER.contains(&w)
                && let Some(canon) = store.ontology().canonicalize(w)
            {
                if let Some(ty) = store.ontology().types.get(&canon)
                    && let Some(ref parent) = ty.parent
                {
                    let p_key = parent.trim().to_ascii_lowercase().replace(' ', "_");
                    if !p_key.is_empty() {
                        return format!("{p_key}::{canon}");
                    }
                }
                return format!("domain::{canon}");
            }
        }
    }

    // 2. Existing `DialecticModel` slot continuity via token overlap + char-trigram cosine.
    let mut best_existing: Option<(String, f64)> = None;
    let q_tri = crate::retrieval::tokenizer::char_trigram_weights(&low);
    for entry in store.dialectic_model().entries() {
        let e_low = format!("{} {}", entry.slot, entry.statement).to_ascii_lowercase();
        let e_words: BTreeSet<&str> = e_low
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|w| w.len() >= 3 && !FILLER.contains(w))
            .collect();
        let q_clean: BTreeSet<&str> = words
            .iter()
            .copied()
            .filter(|w| w.len() >= 3 && !FILLER.contains(w))
            .collect();
        let jaccard = if q_clean.is_empty() || e_words.is_empty() {
            0.0
        } else {
            q_clean.intersection(&e_words).count() as f64
                / q_clean.union(&e_words).count().max(1) as f64
        };
        let e_tri = crate::retrieval::tokenizer::char_trigram_weights(&e_low);
        let tri_cos = crate::retrieval::tokenizer::sparse_cosine(&q_tri, &e_tri);
        let sim = 0.55 * jaccard + 0.45 * tri_cos;
        if sim >= 0.34 && best_existing.as_ref().is_none_or(|(_, s)| sim > *s) {
            best_existing = Some((entry.slot.clone(), sim));
        }
    }
    if let Some((slot, _)) = best_existing {
        return slot;
    }

    // 3. Weighted canonical workspace prototypes (highest match density wins!).
    let mut best_proto: Option<(&str, usize)> = None;
    for &(slot_name, proto_words) in SLOT_PROTOTYPES {
        let hits = proto_words.iter().filter(|k| words.contains(*k)).count();
        if hits > 0 && best_proto.is_none_or(|(_, best_h)| hits > best_h) {
            best_proto = Some((slot_name, hits));
        }
    }
    if let Some((slot_name, _)) = best_proto {
        return slot_name.to_string();
    }

    // 4. Corpus-IDF fallback: pick the highest-specificity (rarest) domain noun across `store`!
    let total_nodes = (store.node_count().max(1) as f64) + 1.0;
    let mut best_idf_word: Option<(&str, f64)> = None;
    for &w in &words_vec {
        if w.len() < 3 || FILLER.contains(&w) || w.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let mut df = 0_usize;
        for node in store.nodes() {
            if node.title.to_ascii_lowercase().contains(w)
                || node.tags.iter().any(|t| t.eq_ignore_ascii_case(w))
            {
                df += 1;
            }
        }
        let score =
            (total_nodes / (df as f64 + 1.0)).ln().max(0.1) + (w.len().min(14) as f64) * 0.04;
        if best_idf_word.is_none_or(|(_, best_s)| score > best_s) {
            best_idf_word = Some((w, score));
        }
    }

    match best_idf_word {
        Some((kw, _)) => format!("preference::{kw}"),
        None => "preference::general".to_string(),
    }
}

fn compact_title(s: &str) -> String {
    let clean: String = s.trim().chars().take(48).collect();
    if clean.is_empty() {
        "Automated Workflow".to_string()
    } else {
        clean
    }
}

fn is_unsafe_nudge(nudge: &ProposedNudge) -> bool {
    let snippet = nudge.verified_snippet.as_deref().unwrap_or("");
    let combined = format!("{}\n{}", nudge.content, snippet);
    scan_text_security("nudge_engine", &combined)
        .iter()
        .any(|f| {
            matches!(
                f.severity,
                SecuritySeverity::Critical | SecuritySeverity::High
            )
        })
}
