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
    InstinctConfig, NudgeConfig, PrivacyConfig, SleepCycleConfig, ToolCallTrace, TurnObservation,
    active_instincts_for_project, observe_instinct, sanitize_for_memory,
};
use crate::graph::{EpisodeOutcome, active_conflicts};
use crate::io::json::JsonValue;
use crate::model::{NodeDraft, NodeId, NodeKind, SourceTrust, Timestamp};
use crate::retrieval::QueryRequest;

/// Supported AI coding agent harnesses for automated hook & MCP config generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarnessTarget {
    /// Anthropic Claude Code (`.claude/settings.json`).
    ClaudeCode,
    /// `OpenAI` Codex CLI (`.codex/hooks.json`).
    CodexCli,
    /// `OpenCode` (`.opencode/hooks.json`).
    OpenCode,
    /// Cursor IDE (`.cursor/hooks.json` & `.cursor/mcp.json`).
    Cursor,
}

impl HarnessTarget {
    /// Parses a CLI target label (`claude`, `codex`, `opencode`, `cursor`).
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "codex" | "codex-cli" => Self::CodexCli,
            "opencode" | "open-code" => Self::OpenCode,
            "cursor" => Self::Cursor,
            _ => Self::ClaudeCode,
        }
    }

    /// Canonical lowercase target name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude",
            Self::CodexCli => "codex",
            Self::OpenCode => "opencode",
            Self::Cursor => "cursor",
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

/// Result returned by [`hook_session_end`] and [`hook_session_end_with_observations`].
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
    /// Number of tool observations replayed from `observations.jsonl` into the friction detector.
    pub observations_replayed: usize,
    /// Number of proactive nudges (pitfalls, cheatsheets, tool refinements, learned skills) applied.
    pub nudges_applied: usize,
    /// Number of empirically harmful ACE playbook bullets automatically pruned.
    pub harmful_bullets_pruned: usize,
    /// Number of next-turn hot candidates pre-warmed into `prefetch/hot_context`.
    pub hot_prefetched: usize,
}

/// Emits a KV-cache-friendly `SessionStart` context brief combining the `Hermes`-style
/// `FrozenSessionSnapshot` (`user_model`, `env_model`, `prefetch/hot_context`, pinned policies),
/// scoped instincts, active conflicts, and top L0/L1/L2 priority context.
#[must_use]
pub fn hook_session_start(
    wiki: &mut AgentWiki,
    project_id: &str,
    now: Timestamp,
    token_budget: usize,
) -> String {
    let frozen = wiki.begin_session_snapshot(None, now);
    let mut out = format!(
        "# AgentWiki Session Brief (project: `{}`)\n\n\
         - **Store:** {} nodes, {} hyperedges | **Frozen Session Snapshot KV Hash:** `{}`\n",
        project_id,
        wiki.store.node_count(),
        wiki.store.edge_count(),
        &frozen.prefix_hash[..12.min(frozen.prefix_hash.len())]
    );

    if !frozen.frozen_prefix.is_empty() {
        out.push('\n');
        out.push_str(frozen.frozen_prefix.trim_end());
        out.push('\n');
    }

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
/// Automatically strips `<private>...</private>` blocks and redacts leaked credentials before persistence.
pub fn hook_observe(
    wiki: &mut AgentWiki,
    obs: &ToolObservation,
    jsonl_path: Option<&Path>,
) -> Result<ObservationOutcome> {
    let privacy = PrivacyConfig::default();
    let mut clean_obs = obs.clone();
    clean_obs.summary = sanitize_for_memory(&obs.summary, &privacy).cleaned;
    if let Some(ref err) = obs.error_note {
        clean_obs.error_note = Some(sanitize_for_memory(err, &privacy).cleaned);
    }

    let mut logged_jsonl = false;
    if let Some(path) = jsonl_path {
        append_observation_jsonl(path, &clean_obs)?;
        logged_jsonl = true;
    }

    let domain = if clean_obs.domain.trim().is_empty() {
        clean_obs.tool_name.to_ascii_lowercase()
    } else {
        clean_obs.domain.to_ascii_lowercase()
    };

    if clean_obs.succeeded && !clean_obs.summary.trim().is_empty() {
        let trigger = format!("using {} for {}", clean_obs.tool_name, domain);
        let out = observe_instinct(
            &mut wiki.store,
            &clean_obs.project_id,
            &domain,
            &trigger,
            &clean_obs.summary,
            clean_obs.timestamp,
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

/// Runs autonomous end-of-session consolidation via the unified 6-phase `Sleep-Time Compute`
/// pipeline (instinct decay + `SkillRL` evolution + ACE harmful bullet pruning + Dialectic sync +
/// Dream dedup + `AgentShield` + `MemScheduler` hot-block pre-warming).
pub fn hook_session_end(
    wiki: &mut AgentWiki,
    project_id: &str,
    now: Timestamp,
) -> SessionEndReport {
    hook_session_end_with_observations(wiki, project_id, None, now)
}

/// Autonomous `SessionEnd` hook that first replays captured `observations.jsonl` tool traces
/// through the online friction detector (`review_turn`) and then executes the unified 6-phase
/// `Sleep-Time Compute` self-improvement cycle.
pub fn hook_session_end_with_observations(
    wiki: &mut AgentWiki,
    project_id: &str,
    observations_jsonl: Option<&Path>,
    now: Timestamp,
) -> SessionEndReport {
    let mut observations_replayed = 0_usize;
    let mut nudges_applied = 0_usize;

    if let Some(path) = observations_jsonl
        && let Ok(all_obs) = read_observations_jsonl(path, Some(project_id))
    {
        // Idempotent watermark: never re-replay observations already processed in an earlier SessionEnd!
        let watermark = latest_observation_watermark(&wiki.store, project_id);
        let obs_list: Vec<ToolObservation> = all_obs
            .into_iter()
            .filter(|o| o.timestamp.raw() > watermark)
            .collect();
        if !obs_list.is_empty() {
            observations_replayed = obs_list.len();
            let max_ts = obs_list
                .iter()
                .map(|o| o.timestamp.raw())
                .max()
                .unwrap_or(watermark);
            let any_succeeded = obs_list.iter().any(|o| o.succeeded);
            let traces: Vec<ToolCallTrace> = obs_list
                .iter()
                .map(|o| ToolCallTrace {
                    tool_name: o.tool_name.clone(),
                    args_summary: o.summary.clone(),
                    succeeded: o.succeeded,
                    error_message: o.error_note.clone(),
                    tokens: 60,
                })
                .collect();
            let summary = obs_list
                .last()
                .map_or_else(|| format!("Session {project_id}"), |o| o.summary.clone());
            let turn_obs = TurnObservation {
                session_id: format!("hook_{}", now.raw()),
                project_id: project_id.to_string(),
                user_message: String::new(),
                agent_summary: summary,
                tool_calls: traces,
                used_skills: Vec::new(),
                outcome: if any_succeeded {
                    EpisodeOutcome::Success
                } else {
                    EpisodeOutcome::Failure
                },
                timestamp: now,
            };
            if let Ok(rev) = wiki.review_turn(&turn_obs, NudgeConfig::default()) {
                nudges_applied = rev.auto_applied;
            }
            wiki.store.record_log(
                now,
                "hook-obs-replay",
                project_id,
                format!("watermark={max_ts} replayed={observations_replayed}"),
            );
        }
    }

    let sleep_cfg = SleepCycleConfig {
        project_id: project_id.to_string(),
        ..SleepCycleConfig::default()
    };
    match wiki.run_sleep_cycle(now, &sleep_cfg) {
        Ok(rep) => SessionEndReport {
            instincts_pruned: rep.instincts_pruned,
            skills_evolved: rep.skills_evolved_from_instincts,
            duplicates_merged: rep.dream.duplicates_merged,
            nodes_quarantined: rep.shield.quarantined_nodes.len(),
            observations_replayed,
            nudges_applied,
            harmful_bullets_pruned: rep.harmful_bullets_pruned,
            hot_prefetched: rep.hot_candidates_prewarmed,
        },
        Err(_) => SessionEndReport {
            observations_replayed,
            nudges_applied,
            ..SessionEndReport::default()
        },
    }
}

/// Parses previously recorded [`ToolObservation`]s from `.agent_wiki/observations.jsonl`.
pub fn read_observations_jsonl(
    path: &Path,
    project_filter: Option<&str>,
) -> Result<Vec<ToolObservation>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(path)?;
    let filter_low = project_filter.map(|p| p.trim().to_ascii_lowercase());
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = JsonValue::parse(trimmed) else {
            continue;
        };
        let proj = val
            .field("project_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("global")
            .to_string();
        if let Some(ref f) = filter_low
            && !f.is_empty()
            && proj.to_ascii_lowercase() != *f
        {
            continue;
        }
        out.push(ToolObservation {
            timestamp: Timestamp(
                val.field("timestamp")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            ),
            project_id: proj,
            event: val
                .field("event")
                .and_then(JsonValue::as_str)
                .unwrap_or("PostToolUse")
                .to_string(),
            tool_name: val
                .field("tool")
                .and_then(JsonValue::as_str)
                .unwrap_or("tool")
                .to_string(),
            summary: val
                .field("summary")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            domain: val
                .field("domain")
                .and_then(JsonValue::as_str)
                .unwrap_or("general")
                .to_string(),
            succeeded: val
                .field("succeeded")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true),
            error_note: val
                .field("error_note")
                .and_then(JsonValue::as_str)
                .map(ToString::to_string),
        });
    }
    Ok(out)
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
        HarnessTarget::ClaudeCode | HarnessTarget::Cursor => "Stop",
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

/// Generates a ready-to-paste MCP server configuration JSON block for Claude Code, Codex,
/// `OpenCode`, or Cursor wiring `agent-wiki mcp` with store and optional 4-bit `.m2v4` model paths.
#[must_use]
pub fn generate_mcp_server_config(
    binary_path: &str,
    db_path: &str,
    model_path: Option<&str>,
) -> String {
    let mut env_fields = vec![("AGENT_WIKI_DB", JsonValue::String(db_path.to_string()))];
    if let Some(m) = model_path {
        env_fields.push(("AGENT_WIKI_M2V", JsonValue::String(m.to_string())));
    }
    JsonValue::object(vec![(
        "mcpServers",
        JsonValue::object(vec![(
            "agent-wiki",
            JsonValue::object(vec![
                ("command", JsonValue::String(binary_path.to_string())),
                (
                    "args",
                    JsonValue::Array(vec![JsonValue::String("mcp".to_string())]),
                ),
                ("env", JsonValue::object(env_fields)),
            ]),
        )]),
    )])
    .to_json_string()
}

fn latest_observation_watermark(store: &crate::graph::HypergraphStore, project_id: &str) -> u64 {
    let proj_low = project_id.trim().to_ascii_lowercase();
    store
        .operation_log()
        .iter()
        .rev()
        .find(|e| e.op == "hook-obs-replay" && e.title.trim().to_ascii_lowercase() == proj_low)
        .and_then(|e| {
            e.summary
                .split_whitespace()
                .find_map(|tok| tok.strip_prefix("watermark="))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .unwrap_or(0)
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
