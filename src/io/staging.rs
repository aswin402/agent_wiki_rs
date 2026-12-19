//! `SkillOpt-Sleep`-Inspired Non-Destructive Proposal Staging, Atomic Backup/Adopt/Rollback,
//! and Read-Only Multi-Harness Session Harvesting (pure `std` Rust).
//!
//! Guarantees that automated `sleep` / `skill-opt` evolution NEVER mutates live workspace
//! `SKILL.md` or `AGENTS.md` files without explicit review and atomic rollback protection:
//! 1. **Harvest** (read-only): scans local JSONL logs from `.agent_wiki/observations.jsonl`,
//!    Claude Code (`~/.claude/projects/*/*.jsonl`), Codex, and `OpenCode` into `HarvestedTask`s.
//! 2. **Stage**: writes `proposed/<rel_path>`, `diff.patch`, `report.md`, and `manifest.json`
//!    under `.agent_wiki/staging/<run_id>/`. Live workspace files remain completely untouched!
//! 3. **Adopt**: verifies `gate_passed` (unless forced), backs up every existing live target
//!    into `.agent_wiki/backups/<run_id>/`, and copies staged proposals into the live workspace.
//! 4. **Rollback**: restores the exact pre-adoption backup and deletes newly created files,
//!    recovering byte-identical workspace state.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Result, WikiError};
use crate::evolve::{
    EpisodeFeedback, InstinctConfig, SecuritySeverity, SkillOptReport, observe_instinct,
    record_episode_feedback, render_unified_diff, scan_text_security,
};
use crate::graph::{EpisodeOutcome, HypergraphStore};
use crate::io::json::JsonValue;
use crate::model::Timestamp;

/// One proposed live-file replacement produced by a `sleep` or `skill-opt` run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedFile {
    /// Target path relative to the workspace root (e.g. `skills/deploy/SKILL.md` or `AGENTS.md`).
    pub target_rel_path: String,
    /// Full proposed UTF-8 file contents.
    pub proposed_content: String,
    /// Unified line diff against the current live file (or empty file if new).
    pub unified_diff: String,
}

/// Summary manifest of a staged proposal run stored in `.agent_wiki/staging/<run_id>/manifest.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct StagedProposalManifest {
    /// Unique deterministic run identifier (e.g. `run_1700000000`).
    pub run_id: String,
    /// Creation timestamp.
    pub created_at: Timestamp,
    /// Current lifecycle status (`staged`, `adopted`, `rolled_back`, `rejected`).
    pub status: String,
    /// Whether the held-out statistical gate passed.
    pub gate_passed: bool,
    /// Held-out mean score delta (`B - A`).
    pub mean_delta: f64,
    /// One-sided exact `McNemar` p-value.
    pub mcnemar_p: f64,
    /// Bootstrap CI lower bound.
    pub bootstrap_ci_low: f64,
    /// Target relative paths included in this proposal.
    pub target_files: Vec<String>,
    /// Files that did NOT exist in workspace prior to adoption (removed on rollback).
    pub newly_created_on_adopt: Vec<String>,
    /// Directory where this staging bundle resides.
    pub staging_dir: PathBuf,
}

/// Result returned by [`adopt_staged_proposal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdoptReport {
    /// Adopted run identifier.
    pub run_id: String,
    /// Workspace-relative files written.
    pub files_adopted: Vec<String>,
    /// Backup directory storing pre-adoption copies.
    pub backup_dir: PathBuf,
}

/// Result returned by [`rollback_staged_proposal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollbackReport {
    /// Rolled-back run identifier.
    pub run_id: String,
    /// Pre-existing files restored from backup.
    pub files_restored: Vec<String>,
    /// Newly created files removed during rollback.
    pub files_removed: Vec<String>,
}

/// A structured task/trajectory record harvested read-only from harness session JSONL logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarvestedTask {
    /// Harness source format (`observations`, `claude`, `codex`, `opencode`).
    pub source: String,
    /// Source JSONL filename or session ID.
    pub session_id: String,
    /// Project identifier.
    pub project: String,
    /// User intent or tool sequence summary.
    pub intent: String,
    /// Ordered tools/commands invoked.
    pub tools_used: Vec<String>,
    /// Whether the trajectory succeeded cleanly.
    pub succeeded: bool,
    /// Observed error signature if any.
    pub error_note: Option<String>,
    /// Secret/injection findings flagged during redaction check.
    pub redacted_secrets: usize,
}

/// Summary returned by [`harvest_harness_sessions`].
#[derive(Debug, Clone, Default)]
pub struct HarvestReport {
    /// Number of JSONL log files inspected (read-only).
    pub files_scanned: usize,
    /// Number of structured tasks extracted.
    pub tasks: Vec<HarvestedTask>,
    /// Number of episodes recorded into the store.
    pub episodes_ingested: usize,
    /// Number of project-scoped instincts reinforced.
    pub instincts_updated: usize,
    /// Number of sensitive secret lines scrubbed before ingestion.
    pub lines_redacted: usize,
}

/// Writes proposed file updates into `<state_root>/staging/<run_id>/` without modifying any live
/// file in `workspace_root`.
pub fn stage_proposals(
    state_root: impl AsRef<Path>,
    workspace_root: impl AsRef<Path>,
    run_id: &str,
    files: &[StagedFile],
    opt_report: Option<&SkillOptReport>,
    gate_passed: bool,
    now: Timestamp,
) -> Result<StagedProposalManifest> {
    let run_dir = state_root.as_ref().join("staging").join(run_id);
    let proposed_root = run_dir.join("proposed");
    fs::create_dir_all(&proposed_root)?;

    let mut target_files = Vec::with_capacity(files.len());
    let mut combined_diff = String::new();

    for sf in files {
        let rel = sanitize_rel_path(&sf.target_rel_path)?;
        let out_path = proposed_root.join(&rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_path, &sf.proposed_content)?;

        let live_path = workspace_root.as_ref().join(&rel);
        let live_text = fs::read_to_string(&live_path).unwrap_or_default();
        let diff = if sf.unified_diff.is_empty() {
            render_unified_diff(&live_text, &sf.proposed_content, &rel)
        } else {
            sf.unified_diff.clone()
        };
        combined_diff.push_str(&diff);
        combined_diff.push('\n');
        target_files.push(rel);
    }

    fs::write(run_dir.join("diff.patch"), &combined_diff)?;

    let (mean_delta, mcnemar_p, ci_low) = opt_report.map_or((0.0, 1.0, 0.0), |r| {
        (
            r.final_ab.bootstrap.mean_delta,
            r.final_ab.mcnemar.exact_one_sided_p,
            r.final_ab.bootstrap.ci_low,
        )
    });

    let status = if gate_passed { "staged" } else { "rejected" }.to_string();
    let manifest = StagedProposalManifest {
        run_id: run_id.to_string(),
        created_at: now,
        status,
        gate_passed,
        mean_delta,
        mcnemar_p,
        bootstrap_ci_low: ci_low,
        target_files,
        newly_created_on_adopt: Vec::new(),
        staging_dir: run_dir.clone(),
    };

    write_manifest(&run_dir.join("manifest.json"), &manifest)?;

    // Write human-auditable Markdown report.
    let mut md = format!(
        "# AgentWiki Staged Proposal `{run_id}`\n\n\
         - **Status:** {}\n\
         - **Gate Passed:** {}\n\
         - **Mean Score Delta:** {:+.4} | **One-Sided McNemar p:** {:.5} | **Bootstrap CI Low:** {:+.4}\n\
         - **Target Files ({}):** {}\n",
        manifest.status,
        manifest.gate_passed,
        manifest.mean_delta,
        manifest.mcnemar_p,
        manifest.bootstrap_ci_low,
        manifest.target_files.len(),
        manifest.target_files.join(", "),
    );
    if let Some(rep) = opt_report {
        let _ = writeln!(md, "\n{}\n", rep.final_ab.to_markdown());
        if !rep.rejected_patches.is_empty() {
            md.push_str("## Rejected Edits (Recorded in Tabu Buffer)\n");
            for p in &rep.rejected_patches {
                let _ = writeln!(md, "- `{}` — {}", p.op.summary(), p.rationale);
            }
        }
    }
    let _ = writeln!(md, "\n## Unified Diff\n\n```diff\n{combined_diff}```\n");
    fs::write(run_dir.join("report.md"), md)?;

    Ok(manifest)
}

/// Adopts a staged proposal into `workspace_root`, atomically backing up all existing live targets
/// under `<state_root>/backups/<run_id>/` BEFORE overwriting anything.
pub fn adopt_staged_proposal(
    state_root: impl AsRef<Path>,
    workspace_root: impl AsRef<Path>,
    run_id: &str,
    force: bool,
) -> Result<AdoptReport> {
    let run_dir = state_root.as_ref().join("staging").join(run_id);
    let manifest_path = run_dir.join("manifest.json");
    let mut manifest = read_manifest(&manifest_path, &run_dir)?;

    if !manifest.gate_passed && !force {
        return Err(WikiError::InvalidInput(format!(
            "staged run `{run_id}` failed the held-out gate; pass force=true to override"
        )));
    }

    let backup_dir = state_root.as_ref().join("backups").join(run_id);
    fs::create_dir_all(&backup_dir)?;

    let proposed_root = run_dir.join("proposed");
    let mut files_adopted = Vec::new();
    let mut newly_created = Vec::new();

    for rel in &manifest.target_files {
        let safe_rel = sanitize_rel_path(rel)?;
        let staged_file = proposed_root.join(&safe_rel);
        let live_file = workspace_root.as_ref().join(&safe_rel);

        if live_file.exists() {
            let bak_file = backup_dir.join(&safe_rel);
            if let Some(parent) = bak_file.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(&live_file, &bak_file)?;
        } else {
            newly_created.push(safe_rel.clone());
        }

        if let Some(parent) = live_file.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(&staged_file, &live_file)?;
        files_adopted.push(safe_rel);
    }

    manifest.status = "adopted".to_string();
    manifest.newly_created_on_adopt = newly_created;
    write_manifest(&manifest_path, &manifest)?;

    Ok(AdoptReport {
        run_id: run_id.to_string(),
        files_adopted,
        backup_dir,
    })
}

/// Rolls back a previously adopted run, restoring exact backed-up files and deleting any files
/// newly created during adoption.
pub fn rollback_staged_proposal(
    state_root: impl AsRef<Path>,
    workspace_root: impl AsRef<Path>,
    run_id: &str,
) -> Result<RollbackReport> {
    let run_dir = state_root.as_ref().join("staging").join(run_id);
    let manifest_path = run_dir.join("manifest.json");
    let mut manifest = read_manifest(&manifest_path, &run_dir)?;
    let backup_dir = state_root.as_ref().join("backups").join(run_id);

    let mut files_restored = Vec::new();
    let mut files_removed = Vec::new();

    for rel in &manifest.target_files {
        let safe_rel = sanitize_rel_path(rel)?;
        let live_file = workspace_root.as_ref().join(&safe_rel);
        if manifest.newly_created_on_adopt.contains(&safe_rel) {
            if live_file.exists() {
                fs::remove_file(&live_file)?;
                files_removed.push(safe_rel);
            }
        } else {
            let bak_file = backup_dir.join(&safe_rel);
            if bak_file.exists() {
                if let Some(parent) = live_file.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::copy(&bak_file, &live_file)?;
                files_restored.push(safe_rel);
            }
        }
    }

    manifest.status = "rolled_back".to_string();
    write_manifest(&manifest_path, &manifest)?;

    Ok(RollbackReport {
        run_id: run_id.to_string(),
        files_restored,
        files_removed,
    })
}

/// Lists all staged proposal manifests under `<state_root>/staging/` in deterministic order.
pub fn list_staged_proposals(state_root: impl AsRef<Path>) -> Result<Vec<StagedProposalManifest>> {
    let root = state_root.as_ref().join("staging");
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(&root)?
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();

    let mut out = Vec::new();
    for dir in entries {
        let mpath = dir.join("manifest.json");
        if mpath.exists()
            && let Ok(m) = read_manifest(&mpath, &dir)
        {
            out.push(m);
        }
    }
    Ok(out)
}

/// Read-only multi-harness JSONL session harvester (`observations.jsonl`, Claude Code, Codex, `OpenCode`).
/// Automatically scans lines with `AgentShield` to redact secrets before ingesting into `store`.
pub fn harvest_harness_sessions(
    store: &mut HypergraphStore,
    logs_dir: impl AsRef<Path>,
    default_project: &str,
    now: Timestamp,
) -> Result<HarvestReport> {
    let dir = logs_dir.as_ref();
    if !dir.exists() {
        return Ok(HarvestReport::default());
    }

    let mut files = Vec::new();
    collect_jsonl_files(dir, &mut files)?;
    files.sort();

    let mut report = HarvestReport {
        files_scanned: files.len(),
        ..HarvestReport::default()
    };

    for path in files {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let session_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("session")
            .to_string();

        let mut source = "observations".to_string();
        let mut project = default_project.to_string();
        let mut intent = String::new();
        let mut tools_used: Vec<String> = Vec::new();
        let mut errors: Vec<String> = Vec::new();
        let mut redacted_secrets = 0_usize;
        let mut saw_success = false;
        let mut saw_failure = false;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            // Secret & prompt-injection check via AgentShield before ingestion!
            let sec = scan_text_security(&session_id, trimmed);
            if sec.iter().any(|f| {
                matches!(
                    f.severity,
                    SecuritySeverity::Critical | SecuritySeverity::High
                )
            }) {
                redacted_secrets += 1;
                report.lines_redacted += 1;
                continue;
            }
            let Ok(obj) = JsonValue::parse(trimmed) else {
                continue;
            };

            if let Some(p) = obj.field("project").and_then(JsonValue::as_str)
                && !p.is_empty()
            {
                project = p.to_string();
            }

            // Format A: `.agent_wiki/observations.jsonl`
            if let Some(tool) = obj.field("tool").and_then(JsonValue::as_str) {
                if !tools_used.iter().any(|t| t == tool) {
                    tools_used.push(tool.to_string());
                }
                if let Some(ok) = obj.field("succeeded").and_then(JsonValue::as_bool) {
                    if ok {
                        saw_success = true;
                    } else {
                        saw_failure = true;
                    }
                }
                if let Some(sum) = obj.field("output_summary").and_then(JsonValue::as_str)
                    && saw_failure
                    && !sum.trim().is_empty()
                {
                    errors.push(sum.trim().chars().take(120).collect());
                }
                if intent.is_empty()
                    && let Some(inp) = obj.field("input_summary").and_then(JsonValue::as_str)
                {
                    intent = inp.trim().chars().take(120).collect();
                }
                continue;
            }

            // Format B: Claude Code / Codex / OpenCode JSONL (`type` or `role` + `content`)
            let ev_type = obj
                .field("type")
                .or_else(|| obj.field("role"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            if ev_type == "user" {
                source = "claude".to_string();
                if intent.is_empty()
                    && let Some(c) = obj
                        .field("content")
                        .or_else(|| obj.field("message").and_then(|m| m.field("content")))
                        .and_then(JsonValue::as_str)
                {
                    intent = c.trim().chars().take(120).collect();
                }
            } else if ev_type == "tool_use" || ev_type == "function_call" {
                source = if ev_type == "function_call" {
                    "codex".to_string()
                } else {
                    "claude".to_string()
                };
                if let Some(name) = obj.field("name").and_then(JsonValue::as_str)
                    && !tools_used.iter().any(|t| t == name)
                {
                    tools_used.push(name.to_string());
                }
            } else if ev_type == "tool_result" || ev_type == "function_call_output" {
                let is_err = obj
                    .field("is_error")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false)
                    || obj
                        .field("exit_code")
                        .and_then(JsonValue::as_f64)
                        .is_some_and(|c| c as i64 != 0);
                if is_err {
                    saw_failure = true;
                    if let Some(c) = obj
                        .field("content")
                        .or_else(|| obj.field("output"))
                        .and_then(JsonValue::as_str)
                    {
                        errors.push(c.trim().chars().take(120).collect());
                    }
                } else {
                    saw_success = true;
                }
            }
        }

        if intent.is_empty() && tools_used.is_empty() {
            continue;
        }
        if intent.is_empty() {
            intent = format!("workflow: {}", tools_used.join(" -> "));
        }
        let succeeded = saw_success && !saw_failure;
        let error_note = errors.last().cloned();

        let task = HarvestedTask {
            source,
            session_id,
            project: project.clone(),
            intent: intent.clone(),
            tools_used: tools_used.clone(),
            succeeded,
            error_note: error_note.clone(),
            redacted_secrets,
        };

        // Feed harvested trajectory into store episode log & instinct engine!
        let outcome = if succeeded {
            EpisodeOutcome::Success
        } else if saw_success && saw_failure {
            EpisodeOutcome::Partial
        } else {
            EpisodeOutcome::Failure
        };
        if record_episode_feedback(
            store,
            EpisodeFeedback {
                timestamp: now,
                query: intent.clone(),
                context_tags: vec![project.clone(), "harvested".to_string()],
                retrieved_nodes: Vec::new(),
                useful_nodes: Vec::new(),
                action_sequence: tools_used.clone(),
                invoked_procedures: Vec::new(),
                outcome,
                efficiency: if succeeded { 0.85 } else { 0.35 },
                error_note: error_note.clone(),
                failure_context_nodes: Vec::new(),
            },
        )
        .is_ok()
        {
            report.episodes_ingested += 1;
        }

        // If failure was followed by a successful tool recovery in the same session, record an instinct!
        if saw_failure && saw_success && tools_used.len() >= 2 {
            let trigger = error_note.unwrap_or_else(|| intent.clone());
            let action = format!("Recover using sequence {}", tools_used.join(" -> "));
            let _ = observe_instinct(
                store,
                &project,
                "workflow",
                &trigger,
                &action,
                now,
                InstinctConfig::default(),
            );
            report.instincts_updated += 1;
        }

        report.tasks.push(task);
    }

    if !report.tasks.is_empty() {
        store.record_log(
            now,
            "harvest",
            default_project,
            format!(
                "files={} tasks={} episodes={} instincts={} redacted={}",
                report.files_scanned,
                report.tasks.len(),
                report.episodes_ingested,
                report.instincts_updated,
                report.lines_redacted
            ),
        );
    }

    Ok(report)
}

fn collect_jsonl_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_jsonl_files(&path, out)?;
        } else if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn sanitize_rel_path(rel: &str) -> Result<String> {
    let norm = rel.replace('\\', "/");
    let trimmed = norm.trim_start_matches('/');
    if trimmed.is_empty() || trimmed.split('/').any(|seg| seg == ".." || seg.is_empty()) {
        return Err(WikiError::InvalidInput(format!(
            "unsafe staged target relative path: `{rel}`"
        )));
    }
    Ok(trimmed.to_string())
}

fn write_manifest(path: &Path, m: &StagedProposalManifest) -> Result<()> {
    let val = JsonValue::object(vec![
        ("run_id", JsonValue::String(m.run_id.clone())),
        ("created_at", JsonValue::Number(m.created_at.raw() as f64)),
        ("status", JsonValue::String(m.status.clone())),
        ("gate_passed", JsonValue::Bool(m.gate_passed)),
        ("mean_delta", JsonValue::Number(m.mean_delta)),
        ("mcnemar_p", JsonValue::Number(m.mcnemar_p)),
        ("bootstrap_ci_low", JsonValue::Number(m.bootstrap_ci_low)),
        (
            "target_files",
            JsonValue::Array(
                m.target_files
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        ),
        (
            "newly_created_on_adopt",
            JsonValue::Array(
                m.newly_created_on_adopt
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        ),
    ]);
    fs::write(path, val.to_json_string())?;
    Ok(())
}

fn read_manifest(path: &Path, run_dir: &Path) -> Result<StagedProposalManifest> {
    let raw = fs::read_to_string(path)?;
    let obj = JsonValue::parse(&raw)?;
    let get_vec = |key: &str| -> Vec<String> {
        obj.field(key)
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };

    Ok(StagedProposalManifest {
        run_id: obj
            .field("run_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_string(),
        created_at: Timestamp(
            obj.field("created_at")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0) as u64,
        ),
        status: obj
            .field("status")
            .and_then(JsonValue::as_str)
            .unwrap_or("staged")
            .to_string(),
        gate_passed: obj
            .field("gate_passed")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        mean_delta: obj
            .field("mean_delta")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0),
        mcnemar_p: obj
            .field("mcnemar_p")
            .and_then(JsonValue::as_f64)
            .unwrap_or(1.0),
        bootstrap_ci_low: obj
            .field("bootstrap_ci_low")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0),
        target_files: get_vec("target_files"),
        newly_created_on_adopt: get_vec("newly_created_on_adopt"),
        staging_dir: run_dir.to_path_buf(),
    })
}
