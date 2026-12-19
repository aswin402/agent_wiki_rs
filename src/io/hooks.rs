//! Deterministic Harness Lifecycle Hooks, `observations.jsonl` Pipeline, Strategic `PreCompact`
//! Checkpointing & Config Generator (inspired by `affaan-m/ecc`).
//!
//! Turns `agent_wiki_rs` from a passive tool into an always-on sub-millisecond memory layer wired
//! directly into **Claude Code**, **Codex CLI**, and **`OpenCode`** lifecycle events:
//! - `SessionStart` → compact project + global instinct & active-invariant startup brief
//! - `PreToolUse` / `PostToolUse` (`observe`) → `observations.jsonl` append + atomic instinct distillation
//! - `PreCompact` (`strategic-compact`) → persists active decisions, errors & Git blast radius + resume brief
//! - `SessionEnd` → instinct decay, cross-project/domain evolution, Dream consolidation & `AgentShield` sweep

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;

use crate::AgentWiki;
use crate::error::Result;
use crate::evolve::{
    DreamConfig, InstinctConfig, active_instincts_for_project, decay_and_prune_instincts,
    enforce_shield_quarantine, evolve_instincts_to_skills, observe_instinct,
};
use crate::graph::active_conflicts;
use crate::io::json::JsonValue;
use crate::model::{NodeDraft, NodeId, NodeKind, SourceTrust, Timestamp};
use crate::retrieval::QueryRequest;

/// Supported AI coding agent harnesses for automated hook config generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarnessTarget {
    /// Anthropic Claude Code (`.claude/settings.json`).
    ClaudeCode,
    /// `OpenAI` Codex CLI (`.codex/hooks.json`).
    CodexCli,
    /// `OpenCode` (`.opencode/hooks.json`).
    OpenCode,
}

impl HarnessTarget {
    /// Parses a CLI target label (`claude`, `codex`, `opencode`).
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "codex" | "codex-cli" => Self::CodexCli,
            "opencode" | "open-code" => Self::OpenCode,
            _ => Self::ClaudeCode,
        }
    }
}

/// Structured tool-execution event captured by `PreToolUse` / `PostToolUse` hooks.
#[derive(Debug, Clone)]
pub struct ToolObservation {
    /// Event timestamp.
    pub timestamp: Timestamp,
    /// Active repository/project identifier.
    pub project_id: String,
    /// Lifecycle hook phase (`"PreToolUse"` or `"PostToolUse"`).
    pub event: String,
    /// Tool invoked (e.g., `"Bash"`, `"Edit"`, `"Read"`, `"Test"`).
    pub tool_name: String,
    /// Concise pattern/command summary (e.g., `"cargo clippy --all-targets"`).
    pub summary: String,
    /// Domain hint (e.g., `"rust"`, `"testing"`, `"git"`).
    pub domain: String,
    /// Whether execution succeeded.
    pub succeeded: bool,
    /// Optional error message if failed.
    pub error_note: Option<String>,
}

/// Result returned by [`hook_observe`].
#[derive(Debug, Clone)]
pub struct ObservationOutcome {
    /// Whether the event was appended to `observations.jsonl`.
    pub logged_jsonl: bool,
    /// Canonical instinct ID updated if the observation distilled a reusable pattern.
    pub instinct_id: Option<String>,
    /// Updated instinct confidence if distilled.
    pub instinct_confidence: Option<f64>,
    /// Whether this observation triggered cross-project global promotion.
    pub promoted_to_global: bool,
}

/// Result returned by [`hook_pre_compact`] (`strategic-compact`).
#[derive(Debug, Clone)]
pub struct PreCompactReport {
    /// Persisted checkpoint `WikiPage` node ID.
    pub checkpoint_node_id: NodeId,
    /// Number of downstream artifacts flagged in live Git blast radius (when `repo_root` is given).
    pub git_impacted_count: usize,
    /// Token-budgeted Markdown resume brief ready to inject after compaction.
    pub resume_brief: String,
}

/// Result returned by [`hook_session_end`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionEndReport {
    /// Number of stale instincts pruned by confidence decay.
    pub instincts_pruned: usize,
    /// Number of new `Skill` candidates evolved from mature instinct clusters.
    pub skills_evolved: usize,
    /// Number of duplicate nodes fused during Dream consolidation.
    pub duplicates_merged: usize,
    /// Number of unsafe/poisoned nodes quarantined by `AgentShield`.
    pub nodes_quarantined: usize,
}

/// Emits a lean `SessionStart` context brief (scoped instincts + active conflicts + top L0/L1 packet).
#[must_use]
pub fn hook_session_start(
    wiki: &mut AgentWiki,
    project_id: &str,
    now: Timestamp,
    token_budget: usize,
) -> String {
    let mut out = format!(
        "# AgentWiki Session Brief (project: `{}`)\n\n\
         - **Store:** {} nodes, {} hyperedges\n",
        project_id,
        wiki.store.node_count(),
        wiki.store.edge_count()
    );

    let instincts = active_instincts_for_project(&wiki.store, Some(project_id));
    if !instincts.is_empty() {
        out.push_str("\n## Active Instincts (Project + Global)\n");
        for inst in instincts.iter().take(8) {
            let _ = writeln!(
                out,
                "- [{} | {:.2}] **When:** {} → **Do:** {}",
                inst.scope.as_key(),
                inst.confidence,
                inst.trigger,
                inst.action
            );
        }
    }

    let conflicts = active_conflicts(&wiki.store, now);
    if !conflicts.is_empty() {
        out.push_str("\n## Active Epistemic Conflicts\n");
        for c in conflicts.iter().take(4) {
            let _ = writeln!(out, "- [score {:.2}] {}", c.conflict_score, c.summary);
        }
    }

    if wiki.store.node_count() > 0 && token_budget >= 64 {
        let req =
            QueryRequest::current(format!("{project_id} rules architecture conventions"), now)
                .with_project_scope(project_id);
        let pkt = wiki.pack(&req, token_budget);
        if !pkt.entries.is_empty() {
            let _ = writeln!(
                out,
                "\n## Priority Context ({}/{} tokens)\n{}",
                pkt.total_tokens, pkt.token_budget, pkt.rendered
            );
        }
    }

    out
}

/// Records a `PreToolUse` / `PostToolUse` observation to `observations.jsonl` and distills atomic instincts.
pub fn hook_observe(
    wiki: &mut AgentWiki,
    obs: &ToolObservation,
    jsonl_path: Option<&Path>,
) -> Result<ObservationOutcome> {
    let mut logged_jsonl = false;
    if let Some(path) = jsonl_path {
        append_observation_jsonl(path, obs)?;
        logged_jsonl = true;
    }

    let domain = if obs.domain.trim().is_empty() {
        obs.tool_name.to_ascii_lowercase()
    } else {
        obs.domain.to_ascii_lowercase()
    };

    if obs.succeeded && !obs.summary.trim().is_empty() {
        let trigger = format!("using {} for {}", obs.tool_name, domain);
        let out = observe_instinct(
            &mut wiki.store,
            &obs.project_id,
            &domain,
            &trigger,
            &obs.summary,
            obs.timestamp,
            InstinctConfig::default(),
        );
        return Ok(ObservationOutcome {
            logged_jsonl,
            instinct_id: Some(out.instinct_id),
            instinct_confidence: Some(out.confidence),
            promoted_to_global: out.promoted_to_global,
        });
    }

    Ok(ObservationOutcome {
        logged_jsonl,
        instinct_id: None,
        instinct_confidence: None,
        promoted_to_global: false,
    })
}

/// Input payload for [`hook_pre_compact`] (`strategic-compact` checkpoint).
#[derive(Debug, Clone)]
pub struct PreCompactRequest<'a> {
    /// Active repository/project identifier.
    pub project_id: &'a str,
    /// Active task description being preserved across compaction.
    pub active_task: &'a str,
    /// Key architectural decisions made during the session.
    pub decisions: &'a [String],
    /// Unresolved errors or blockers to carry over.
    pub unresolved_errors: &'a [String],
    /// Optional repo root for live Git blast-radius capture.
    pub repo_root: Option<&'a Path>,
    /// Checkpoint timestamp.
    pub timestamp: Timestamp,
    /// Hard token budget for the post-compaction Resume Brief.
    pub token_budget: usize,
}

/// Strategic `PreCompact` checkpoint: saves active task state, key decisions, unresolved errors,
/// and live Git blast radius into a scoped `WikiPage` and returns a compact Resume Brief.
pub fn hook_pre_compact(
    wiki: &mut AgentWiki,
    req: &PreCompactRequest<'_>,
) -> Result<PreCompactReport> {
    let project_id = req.project_id;
    let active_task = req.active_task;
    let decisions = req.decisions;
    let unresolved_errors = req.unresolved_errors;
    let now = req.timestamp;
    let token_budget = req.token_budget;
    let git_impact = req.repo_root.map(|r| wiki.impact_from_git(r, 4));
    let git_impacted_count = git_impact
        .as_ref()
        .map_or(0, crate::graph::ImpactReport::total_impacted);

    let mut body = format!(
        "Strategic PreCompact checkpoint for project `{project_id}`.\n\n\
         ## Active Task\n{active_task}\n"
    );
    if !decisions.is_empty() {
        body.push_str("\n## Architectural Decisions Preserved\n");
        for d in decisions {
            let _ = writeln!(body, "- {d}");
        }
    }
    if !unresolved_errors.is_empty() {
        body.push_str("\n## Unresolved Errors & Blockers\n");
        for e in unresolved_errors {
            let _ = writeln!(body, "- {e}");
        }
    }
    if let Some(ref imp) = git_impact
        && !imp.targets.is_empty()
    {
        let _ = writeln!(
            body,
            "\n## Modified Files Blast Radius ({} impacted)\n- Files: {}",
            imp.total_impacted(),
            imp.targets.join(", ")
        );
    }

    let title = format!("Checkpoint: {}", truncate(active_task, 52));
    let draft = NodeDraft::new(NodeKind::WikiPage, title, body, now)
        .with_digest(format!(
            "PreCompact state for '{active_task}': {} decisions, {} blockers, {} impacted artifacts.",
            decisions.len(),
            unresolved_errors.len(),
            git_impacted_count
        ))
        .with_tags(["checkpoint", "pre-compact", project_id])
        .with_triggers([active_task.to_string()])
        .with_trust(SourceTrust::CuratedWiki, 0.92)
        .with_project_scope(project_id);

    let checkpoint_node_id = wiki.store.insert_raw_node(draft);
    wiki.store.record_log(
        now,
        "pre-compact",
        format!("Saved strategic checkpoint {checkpoint_node_id}"),
        format!(
            "project={project_id}, decisions={}, errors={}, git_impacted={git_impacted_count}",
            decisions.len(),
            unresolved_errors.len()
        ),
    );

    // Pack an ultra-focused Resume Brief strictly under `token_budget`!
    let req = QueryRequest::current(active_task, now).with_project_scope(project_id);
    let pkt = wiki.pack(&req, token_budget.max(120));
    let mut resume_brief = format!(
        "# Strategic Compact Resume Brief (`{checkpoint_node_id}`)\n\n\
         - **Project:** `{project_id}` | **Active Task:** {active_task}\n\
         - **Preserved Decisions:** {} | **Open Blockers:** {} | **Git Blast Radius:** {git_impacted_count}\n\n{}",
        decisions.len(),
        unresolved_errors.len(),
        pkt.rendered
    );
    let instincts = active_instincts_for_project(&wiki.store, Some(project_id));
    if !instincts.is_empty() {
        resume_brief.push_str("\n## Key Project/Global Instincts\n");
        for inst in instincts.iter().take(4) {
            let _ = writeln!(
                resume_brief,
                "- [{}] {} → {}",
                inst.scope.as_key(),
                inst.trigger,
                inst.action
            );
        }
    }

    Ok(PreCompactReport {
        checkpoint_node_id,
        git_impacted_count,
        resume_brief,
    })
}

/// Runs end-of-session consolidation: instinct decay, skill evolution, Dream dedup, and `AgentShield`.
pub fn hook_session_end(
    wiki: &mut AgentWiki,
    project_id: &str,
    now: Timestamp,
) -> SessionEndReport {
    let cfg = InstinctConfig::default();
    let decay = decay_and_prune_instincts(&mut wiki.store, now, cfg);
    let evolved = evolve_instincts_to_skills(&mut wiki.store, Some(project_id), now, cfg, false);
    let dream = wiki.dream(now, DreamConfig::default());
    let shield = enforce_shield_quarantine(&mut wiki.store, now);

    SessionEndReport {
        instincts_pruned: decay.pruned.len(),
        skills_evolved: evolved.created_skills.len(),
        duplicates_merged: dream.duplicates_merged,
        nodes_quarantined: shield.quarantined_nodes.len(),
    }
}

/// Appends one deterministic JSON line to `.agent_wiki/observations.jsonl`.
pub fn append_observation_jsonl(path: &Path, obs: &ToolObservation) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut fields = vec![
        ("timestamp", JsonValue::Number(obs.timestamp.raw() as f64)),
        ("project_id", JsonValue::String(obs.project_id.clone())),
        ("event", JsonValue::String(obs.event.clone())),
        ("tool", JsonValue::String(obs.tool_name.clone())),
        ("domain", JsonValue::String(obs.domain.clone())),
        ("summary", JsonValue::String(obs.summary.clone())),
        ("succeeded", JsonValue::Bool(obs.succeeded)),
    ];
    if let Some(ref err) = obs.error_note {
        fields.push(("error_note", JsonValue::String(err.clone())));
    }
    let line = JsonValue::object(fields).to_json_string();
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{line}")?;
    Ok(())
}

/// Generates ready-to-paste harness lifecycle hook configuration JSON for Claude Code, Codex, or `OpenCode`.
#[must_use]
pub fn generate_harness_hooks_config(
    target: HarnessTarget,
    binary_path: &str,
    project_id: &str,
) -> String {
    let hook_entry = |cmd: String| {
        JsonValue::Array(vec![JsonValue::object(vec![(
            "hooks",
            JsonValue::Array(vec![JsonValue::object(vec![
                ("type", JsonValue::String("command".to_string())),
                ("command", JsonValue::String(cmd)),
            ])]),
        )])])
    };

    let start_cmd = format!("{binary_path} hook session-start {project_id} 400");
    let obs_cmd = format!("{binary_path} hook observe {project_id} PostToolUse tool general");
    let compact_cmd = format!("{binary_path} hook pre-compact {project_id} active-session");
    let end_cmd = format!("{binary_path} hook session-end {project_id}");

    let end_key = match target {
        HarnessTarget::ClaudeCode => "Stop",
        HarnessTarget::CodexCli | HarnessTarget::OpenCode => "SessionEnd",
    };

    JsonValue::object(vec![(
        "hooks",
        JsonValue::object(vec![
            ("SessionStart", hook_entry(start_cmd)),
            ("PostToolUse", hook_entry(obs_cmd)),
            ("PreCompact", hook_entry(compact_cmd)),
            (end_key, hook_entry(end_cmd)),
        ]),
    )])
    .to_json_string()
}

fn truncate(s: &str, max: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_hooks_observe_checkpoint_and_generate_config() {
        let dir =
            std::env::temp_dir().join(format!("agent_wiki_rs_hooks_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let jsonl = dir.join("observations.jsonl");

        let mut wiki = AgentWiki::new();
        let obs = ToolObservation {
            timestamp: Timestamp(100),
            project_id: "rust_api".to_string(),
            event: "PostToolUse".to_string(),
            tool_name: "Bash".to_string(),
            summary: "cargo test --workspace".to_string(),
            domain: "testing".to_string(),
            succeeded: true,
            error_note: None,
        };
        let out = hook_observe(&mut wiki, &obs, Some(&jsonl)).expect("observe");
        assert!(out.logged_jsonl);
        assert!(out.instinct_id.is_some());
        assert!(jsonl.exists());

        let cp = hook_pre_compact(
            &mut wiki,
            &PreCompactRequest {
                project_id: "rust_api",
                active_task: "Migrate WAL snapshot serializer to v3",
                decisions: &["Keep schema backwards compatible with v2".to_string()],
                unresolved_errors: &["Pending clippy warning in web.rs".to_string()],
                repo_root: None,
                timestamp: Timestamp(120),
                token_budget: 300,
            },
        )
        .expect("pre-compact");
        assert!(
            cp.resume_brief
                .contains("Migrate WAL snapshot serializer to v3")
        );

        let start = hook_session_start(&mut wiki, "rust_api", Timestamp(130), 300);
        assert!(start.contains("cargo test --workspace"));

        let cfg =
            generate_harness_hooks_config(HarnessTarget::ClaudeCode, "agent-wiki", "rust_api");
        assert!(cfg.contains("PreCompact"));
        assert!(cfg.contains("SessionStart"));

        let _ = fs::remove_dir_all(&dir);
    }
}
