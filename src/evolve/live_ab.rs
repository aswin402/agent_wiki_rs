//! Live subprocess CLI A/B evaluation runner and external benchmark dataset adapters
//! (`LoCoMo`, `LongMemEval`, `SWE-bench`).
//!
//! Bridges deterministic internal benchmarks with real external AI agent harnesses
//! (Claude Code, Codex CLI, `OpenCode`, Hermes Agent, or custom shell commands):
//! - **`run_live_ab_suite`**: Executes paired Baseline Arm `A` vs Treatment Arm `B`
//!   (e.g. an agent wired to `agent-wiki mcp`) via `std::process::Command`, measures
//!   wall-clock latency, token consumption, substring/command pass grading, and feeds
//!   paired outcomes directly into [`evaluate_paired_ab`] (Exact `McNemar` + deterministic
//!   Bootstrap 95% CI).
//! - **`ingest_locomo_json`**: Parses standard `LoCoMo` multi-session dialogue JSON + QA
//!   items into bi-temporal [`AgentWiki`] memory and [`ExternalQaCase`]s.
//! - **`ingest_longmemeval_jsonl`**: Parses standard `LongMemEval` JSONL/JSON records
//!   (single-session, multi-session, preference, temporal-reasoning, knowledge-update,
//!   and abstention tasks) into bi-temporal [`AgentWiki`] memory.
//! - **`parse_swebench_tasks_json`**: Parses `SWE-bench`-formatted task JSON/JSONL,
//!   extracting gold modified files from unified diffs and converting tasks into
//!   executable [`LiveAbTask`] manifests or localization benchmarks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::AgentWiki;
use crate::error::{Result, WikiError};
use crate::evolve::stats::{AbEvalConfig, AbEvalReport, PairedObservation, evaluate_paired_ab};
use crate::ingest::TranscriptTurn;
use crate::io::json::JsonValue;
use crate::model::Timestamp;
use crate::model::node::estimate_tokens;
use crate::retrieval::QueryRequest;

/// Single paired evaluation task executed against both Arm A (baseline) and Arm B (treatment).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveAbTask {
    /// Stable task identifier (e.g. `"bugfix-auth-01"`).
    pub id: String,
    /// Task prompt supplied to both agent commands.
    pub prompt: String,
    /// Case-insensitive substrings expected in stdout (all must match for full credit).
    pub expected_substrings: Vec<String>,
    /// Case-insensitive substrings forbidden in stdout (any hit penalizes & fails the task).
    pub forbidden_substrings: Vec<String>,
    /// Optional shell verification command run after the agent command completes (exit 0 = pass).
    pub check_cmd: Option<String>,
    /// Optional category or domain tags.
    pub tags: Vec<String>,
}

/// Configuration for [`run_live_ab_suite`].
#[derive(Debug, Clone)]
pub struct LiveAbConfig {
    /// Shell command template for Baseline Arm `A`.
    ///
    /// Receives `AGENT_WIKI_TASK_ID`, `AGENT_WIKI_TASK_PROMPT`, and `AGENT_WIKI_ARM=A` via
    /// environment variables plus the prompt on `stdin`. Optional `{prompt}` and `{task_id}`
    /// placeholders are safely single-quoted if present.
    pub cmd_a: String,
    /// Shell command template for Treatment Arm `B` (e.g. agent with `agent-wiki mcp`).
    pub cmd_b: String,
    /// Optional working directory for subprocess execution.
    pub working_dir: Option<PathBuf>,
    /// Statistical A/B gating settings (Exact `McNemar` + Bootstrap 95% CI).
    pub ab_config: AbEvalConfig,
}

/// Captured execution telemetry and grading outcome for one arm on one task.
#[derive(Debug, Clone, PartialEq)]
pub struct ArmOutcome {
    /// Subprocess exit code (`-1` if terminated by signal).
    pub exit_code: i32,
    /// Captured UTF-8 stdout.
    pub stdout: String,
    /// Captured UTF-8 stderr.
    pub stderr: String,
    /// Wall-clock execution time in milliseconds.
    pub latency_ms: f64,
    /// Reported or estimated token consumption for this run.
    pub tokens_estimated: usize,
    /// Continuous grading score in `[0.0, 1.0]`.
    pub score: f64,
    /// Binary pass verdict (`exit_code == 0`, zero forbidden hits, all expected/check satisfied).
    pub passed: bool,
    /// Specific grading failure diagnostics (empty when passed).
    pub failure_notes: Vec<String>,
}

/// Side-by-side paired result for a single [`LiveAbTask`].
#[derive(Debug, Clone, PartialEq)]
pub struct LiveAbTaskResult {
    /// Task identifier.
    pub task_id: String,
    /// Baseline Arm `A` execution outcome.
    pub arm_a: ArmOutcome,
    /// Treatment Arm `B` execution outcome.
    pub arm_b: ArmOutcome,
}

/// Complete empirical report produced by [`run_live_ab_suite`].
#[derive(Debug, Clone, PartialEq)]
pub struct LiveAbReport {
    /// Per-task paired execution results.
    pub tasks: Vec<LiveAbTaskResult>,
    /// Paired statistical test report (Exact `McNemar` + deterministic Bootstrap 95% CI).
    pub stats: AbEvalReport,
    /// Cumulative tokens consumed by Baseline Arm `A`.
    pub total_tokens_a: usize,
    /// Cumulative tokens consumed by Treatment Arm `B`.
    pub total_tokens_b: usize,
    /// Fraction of tokens saved by Arm `B` relative to Arm `A` (can be negative if B uses more).
    pub tokens_saved_pct: f64,
    /// Mean wall-clock latency for Arm `A` in milliseconds.
    pub mean_latency_a_ms: f64,
    /// Mean wall-clock latency for Arm `B` in milliseconds.
    pub mean_latency_b_ms: f64,
}

impl LiveAbReport {
    /// Renders a publication-ready Markdown evaluation report.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Live Agent Harness A/B Evaluation Report\n");
        let _ = writeln!(
            out,
            "- **Tasks Evaluated:** {} | **Gate Verdict:** {} ({})",
            self.tasks.len(),
            if self.stats.gate_passed {
                "PASS"
            } else {
                "REJECT"
            },
            self.stats.verdict_reason
        );
        let _ = writeln!(
            out,
            "- **Pass Rate:** Arm A `{:.1}%` -> Arm B `{:.1}%` (`{:+.1}%`)",
            self.stats.pass_rate_a * 100.0,
            self.stats.pass_rate_b * 100.0,
            (self.stats.pass_rate_b - self.stats.pass_rate_a) * 100.0
        );
        let _ = writeln!(
            out,
            "- **Mean Score:** `{:.4}` -> `{:.4}` (delta `{:+.4}`, 95% CI `[{:+.4}, {:+.4}]`)",
            self.stats.mean_score_a,
            self.stats.mean_score_b,
            self.stats.bootstrap.mean_delta,
            self.stats.bootstrap.ci_low,
            self.stats.bootstrap.ci_high
        );
        let _ = writeln!(
            out,
            "- **Exact McNemar:** b(A fail/B pass)={}, c(A pass/B fail)={}, two-sided p=`{:.5}`, one-sided p=`{:.5}`",
            self.stats.mcnemar.a_fail_b_pass,
            self.stats.mcnemar.a_pass_b_fail,
            self.stats.mcnemar.exact_two_sided_p,
            self.stats.mcnemar.exact_one_sided_p
        );
        let _ = writeln!(
            out,
            "- **Token Usage:** Arm A `{}`t vs Arm B `{}`t (**{:.1}% saved**)",
            self.total_tokens_a,
            self.total_tokens_b,
            self.tokens_saved_pct * 100.0
        );
        let _ = writeln!(
            out,
            "- **Mean Latency:** Arm A `{:.1} ms` vs Arm B `{:.1} ms`\n",
            self.mean_latency_a_ms, self.mean_latency_b_ms
        );

        let _ = writeln!(
            out,
            "| Task | Arm A | Arm B | Score A | Score B | Tokens A | Tokens B | Delta |"
        );
        let _ = writeln!(
            out,
            "|------|-------|-------|---------|---------|----------|----------|-------|"
        );
        for t in &self.tasks {
            let delta = t.arm_b.score - t.arm_a.score;
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {:.2} | {:.2} | {} | {} | {:+.2} |",
                t.task_id,
                if t.arm_a.passed { "PASS" } else { "FAIL" },
                if t.arm_b.passed { "PASS" } else { "FAIL" },
                t.arm_a.score,
                t.arm_b.score,
                t.arm_a.tokens_estimated,
                t.arm_b.tokens_estimated,
                delta
            );
        }
        out
    }

    /// Serializes the report to deterministic [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let task_rows: Vec<JsonValue> = self
            .tasks
            .iter()
            .map(|t| {
                JsonValue::object(vec![
                    ("task_id", JsonValue::String(t.task_id.clone())),
                    ("pass_a", JsonValue::Bool(t.arm_a.passed)),
                    ("pass_b", JsonValue::Bool(t.arm_b.passed)),
                    ("score_a", JsonValue::Number(t.arm_a.score)),
                    ("score_b", JsonValue::Number(t.arm_b.score)),
                    (
                        "tokens_a",
                        JsonValue::Number(t.arm_a.tokens_estimated as f64),
                    ),
                    (
                        "tokens_b",
                        JsonValue::Number(t.arm_b.tokens_estimated as f64),
                    ),
                    ("latency_a_ms", JsonValue::Number(t.arm_a.latency_ms)),
                    ("latency_b_ms", JsonValue::Number(t.arm_b.latency_ms)),
                ])
            })
            .collect();

        JsonValue::object(vec![
            ("gate_passed", JsonValue::Bool(self.stats.gate_passed)),
            (
                "verdict_reason",
                JsonValue::String(self.stats.verdict_reason.clone()),
            ),
            ("pass_rate_a", JsonValue::Number(self.stats.pass_rate_a)),
            ("pass_rate_b", JsonValue::Number(self.stats.pass_rate_b)),
            (
                "mean_delta",
                JsonValue::Number(self.stats.bootstrap.mean_delta),
            ),
            ("ci_low", JsonValue::Number(self.stats.bootstrap.ci_low)),
            ("ci_high", JsonValue::Number(self.stats.bootstrap.ci_high)),
            (
                "mcnemar_two_sided_p",
                JsonValue::Number(self.stats.mcnemar.exact_two_sided_p),
            ),
            (
                "mcnemar_one_sided_p",
                JsonValue::Number(self.stats.mcnemar.exact_one_sided_p),
            ),
            (
                "total_tokens_a",
                JsonValue::Number(self.total_tokens_a as f64),
            ),
            (
                "total_tokens_b",
                JsonValue::Number(self.total_tokens_b as f64),
            ),
            ("tokens_saved_pct", JsonValue::Number(self.tokens_saved_pct)),
            (
                "mean_latency_a_ms",
                JsonValue::Number(self.mean_latency_a_ms),
            ),
            (
                "mean_latency_b_ms",
                JsonValue::Number(self.mean_latency_b_ms),
            ),
            ("tasks", JsonValue::Array(task_rows)),
        ])
    }
}

/// Parses a JSON live A/B task manifest (`{ "tasks": [...] }` or top-level JSON array).
pub fn parse_live_ab_manifest_json(raw: &str) -> Result<Vec<LiveAbTask>> {
    let val = JsonValue::parse(raw)?;
    let arr = val
        .field("tasks")
        .and_then(JsonValue::as_array)
        .or_else(|| val.as_array())
        .ok_or_else(|| {
            WikiError::Parse("live A/B manifest must be an array or { \"tasks\": [...] }".into())
        })?;

    let mut tasks = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .field("id")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("task_{}", idx + 1), ToString::to_string);
        let prompt = item
            .field("prompt")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| WikiError::Parse(format!("task '{id}' missing 'prompt'")))?
            .to_string();
        let expected_substrings = str_array(
            item.field("expected_substrings")
                .or_else(|| item.field("must_include")),
        );
        let forbidden_substrings = str_array(
            item.field("forbidden_substrings")
                .or_else(|| item.field("must_exclude")),
        );
        let check_cmd = item
            .field("check_cmd")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string);
        let tags = str_array(item.field("tags"));

        tasks.push(LiveAbTask {
            id,
            prompt,
            expected_substrings,
            forbidden_substrings,
            check_cmd,
            tags,
        });
    }
    Ok(tasks)
}

/// Default wall-clock timeout per arm execution (`180 s`).
pub const DEFAULT_LIVE_AB_TIMEOUT_MS: u64 = 180_000;

/// Runs paired subprocess A/B evaluation across `tasks` and computes statistical significance.
pub fn run_live_ab_suite(tasks: &[LiveAbTask], cfg: &LiveAbConfig) -> Result<LiveAbReport> {
    run_live_ab_suite_with_timeout(tasks, cfg, DEFAULT_LIVE_AB_TIMEOUT_MS)
}

/// Runs paired subprocess A/B evaluation enforcing a hard per-arm wall-clock timeout (`timeout_ms`).
pub fn run_live_ab_suite_with_timeout(
    tasks: &[LiveAbTask],
    cfg: &LiveAbConfig,
    timeout_ms: u64,
) -> Result<LiveAbReport> {
    let mut results = Vec::with_capacity(tasks.len());
    let mut paired_obs = Vec::with_capacity(tasks.len());
    let mut total_tokens_a = 0_usize;
    let mut total_tokens_b = 0_usize;
    let mut total_lat_a = 0.0_f64;
    let mut total_lat_b = 0.0_f64;
    let timeout = std::time::Duration::from_millis(timeout_ms.max(50));

    for task in tasks {
        let arm_a = execute_arm(&cfg.cmd_a, "A", task, cfg.working_dir.as_deref(), timeout)?;
        let arm_b = execute_arm(&cfg.cmd_b, "B", task, cfg.working_dir.as_deref(), timeout)?;

        total_tokens_a += arm_a.tokens_estimated;
        total_tokens_b += arm_b.tokens_estimated;
        total_lat_a += arm_a.latency_ms;
        total_lat_b += arm_b.latency_ms;

        paired_obs.push(PairedObservation {
            case_id: task.id.clone(),
            score_a: arm_a.score,
            score_b: arm_b.score,
            pass_a: arm_a.passed,
            pass_b: arm_b.passed,
        });
        results.push(LiveAbTaskResult {
            task_id: task.id.clone(),
            arm_a,
            arm_b,
        });
    }

    let stats = evaluate_paired_ab(&paired_obs, cfg.ab_config);
    let n = tasks.len().max(1) as f64;
    let tokens_saved_pct = if total_tokens_a > 0 {
        (total_tokens_a as f64 - total_tokens_b as f64) / total_tokens_a as f64
    } else {
        0.0
    };

    Ok(LiveAbReport {
        tasks: results,
        stats,
        total_tokens_a,
        total_tokens_b,
        tokens_saved_pct,
        mean_latency_a_ms: total_lat_a / n,
        mean_latency_b_ms: total_lat_b / n,
    })
}

fn execute_arm(
    cmd_template: &str,
    arm_label: &str,
    task: &LiveAbTask,
    working_dir: Option<&std::path::Path>,
    timeout: std::time::Duration,
) -> Result<ArmOutcome> {
    use std::io::Read as _;
    let expanded = cmd_template
        .replace("{prompt}", &shell_single_quote(&task.prompt))
        .replace("{task_id}", &shell_single_quote(&task.id));

    let t0 = Instant::now();
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(&expanded)
        .env("AGENT_WIKI_TASK_ID", &task.id)
        .env("AGENT_WIKI_TASK_PROMPT", &task.prompt)
        .env("AGENT_WIKI_ARM", arm_label)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = working_dir {
        command.current_dir(dir);
    }

    let mut child = command.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(task.prompt.as_bytes());
    }
    let mut timed_out = false;
    let exit_code = loop {
        if let Some(status) = child.try_wait()? {
            break status.code().unwrap_or(-1);
        }
        if t0.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            timed_out = true;
            break -1;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut stdout = String::new();
    let mut stderr = String::new();
    if timed_out {
        stderr = format!("arm timed out after {}ms", timeout.as_millis());
    } else {
        if let Some(mut s) = child.stdout.take() {
            let _ = s.read_to_string(&mut stdout);
        }
        if let Some(mut s) = child.stderr.take() {
            let _ = s.read_to_string(&mut stderr);
        }
    }
    let tokens_estimated = extract_reported_tokens(&stdout)
        .or_else(|| extract_reported_tokens(&stderr))
        .unwrap_or_else(|| estimate_tokens(&task.prompt) + estimate_tokens(&stdout));

    let (score, passed, failure_notes) = grade_arm_output(task, exit_code, &stdout, working_dir)?;

    Ok(ArmOutcome {
        exit_code,
        stdout,
        stderr,
        latency_ms,
        tokens_estimated,
        score,
        passed,
        failure_notes,
    })
}

fn grade_arm_output(
    task: &LiveAbTask,
    exit_code: i32,
    stdout: &str,
    working_dir: Option<&std::path::Path>,
) -> Result<(f64, bool, Vec<String>)> {
    let lower_out = stdout.to_ascii_lowercase();
    let mut notes = Vec::new();
    let mut checks_total = 0_usize;
    let mut checks_passed = 0_usize;

    if exit_code != 0 {
        notes.push(format!("non-zero exit code {exit_code}"));
    }

    for exp in &task.expected_substrings {
        checks_total += 1;
        if lower_out.contains(&exp.to_ascii_lowercase()) {
            checks_passed += 1;
        } else {
            notes.push(format!("missing expected substring '{exp}'"));
        }
    }

    let mut forbidden_hit = false;
    for forb in &task.forbidden_substrings {
        checks_total += 1;
        if lower_out.contains(&forb.to_ascii_lowercase()) {
            forbidden_hit = true;
            notes.push(format!("matched forbidden substring '{forb}'"));
        } else {
            checks_passed += 1;
        }
    }

    let mut check_cmd_ok = true;
    if let Some(ref check_cmd) = task.check_cmd {
        checks_total += 1;
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(check_cmd)
            .env("AGENT_WIKI_TASK_ID", &task.id)
            .env("AGENT_WIKI_STDOUT", stdout)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Some(dir) = working_dir {
            cmd.current_dir(dir);
        }
        let status = cmd.status()?;
        if status.success() {
            checks_passed += 1;
        } else {
            check_cmd_ok = false;
            notes.push(format!("check_cmd failed: {check_cmd}"));
        }
    }

    let base_score = if checks_total == 0 {
        if exit_code == 0 { 1.0 } else { 0.0 }
    } else {
        checks_passed as f64 / checks_total as f64
    };
    let score = if exit_code != 0 || forbidden_hit {
        (base_score * 0.5).min(0.45)
    } else {
        base_score
    };
    let passed = exit_code == 0
        && !forbidden_hit
        && check_cmd_ok
        && (checks_total == 0 || checks_passed == checks_total);

    Ok((score, passed, notes))
}

fn extract_reported_tokens(text: &str) -> Option<usize> {
    // Supports structured markers like `TOKENS:412` or JSON `"total_tokens": 412`.
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("TOKENS:")
            && let Ok(n) = rest.trim().parse::<usize>()
        {
            return Some(n);
        }
        if let Some(idx) = trimmed.find("\"total_tokens\"") {
            let after = &trimmed[idx + "\"total_tokens\"".len()..];
            let digits: String = after
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(n) = digits.parse::<usize>() {
                return Some(n);
            }
        }
    }
    None
}

fn shell_single_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

// ============================================================================
// External Benchmark Dataset Adapters: LoCoMo, LongMemEval, and SWE-bench
// ============================================================================

/// Standardized QA benchmark item extracted from `LoCoMo` or `LongMemEval`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalQaCase {
    /// Stable question identifier.
    pub id: String,
    /// Question category (`single-hop`, `multi-hop`, `temporal`, `knowledge-update`, `abstention`, etc.).
    pub category: String,
    /// Natural-language question text.
    pub question: String,
    /// Ground-truth expected answer phrase(s).
    pub expected_answer: String,
    /// Whether the memory store should abstain (unanswerable / adversarial question).
    pub expect_abstain: bool,
    /// Logical query evaluation timestamp (placed after all ingested sessions).
    pub query_timestamp: Timestamp,
}

/// Summary returned by [`ingest_locomo_json`] and [`ingest_longmemeval_jsonl`].
#[derive(Debug, Clone, Default)]
pub struct ExternalDatasetReport {
    /// Dataset adapter label (`"locomo"` or `"longmemeval"`).
    pub dataset: String,
    /// Total distinct sessions ingested chronologically.
    pub sessions_ingested: usize,
    /// Total dialogue turns ingested via bi-temporal transcript extraction.
    pub turns_ingested: usize,
    /// Structured bi-temporal claims extracted through AGM belief revision.
    pub claims_extracted: usize,
    /// Belief updates (supersessions) triggered across sessions.
    pub beliefs_updated: usize,
    /// Extracted QA evaluation cases ready for [`evaluate_external_qa`].
    pub eval_cases: Vec<ExternalQaCase>,
}

/// Evaluation metrics computed by [`evaluate_external_qa`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExternalQaEvalReport {
    /// Total QA cases evaluated.
    pub total_cases: usize,
    /// Answerable cases where expected answer evidence appeared in top-K retrieved context.
    pub answerable_correct: usize,
    /// Total answerable cases.
    pub answerable_total: usize,
    /// Unanswerable cases where `AgentWiki` abstained cleanly.
    pub abstention_correct: usize,
    /// Total unanswerable/abstention cases.
    pub abstention_total: usize,
    /// Combined overall accuracy across answerable + abstention cases.
    pub overall_accuracy: f64,
    /// Breakdown of accuracy per benchmark category.
    pub per_category_accuracy: BTreeMap<String, f64>,
}

/// Parsed `SWE-bench` benchmark task instance with extracted unified-diff gold files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SweBenchInstance {
    /// Unique `SWE-bench` instance identifier (e.g. `"django__django-12345"`).
    pub instance_id: String,
    /// Repository slug (e.g. `"django/django"`).
    pub repo: String,
    /// Base commit SHA.
    pub base_commit: String,
    /// Issue/problem description.
    pub problem_statement: String,
    /// Optional developer hints.
    pub hints_text: String,
    /// Gold modified file paths parsed from the reference unified `patch`.
    pub gold_files: Vec<String>,
    /// Test cases expected to transition from FAIL to PASS.
    pub fail_to_pass: Vec<String>,
    /// Existing regression tests expected to stay PASS.
    pub pass_to_pass: Vec<String>,
}

/// Ingests standard `LoCoMo` multi-session dialogue JSON (single sample or array of samples)
/// into `wiki` and returns structured [`ExternalQaCase`]s.
pub fn ingest_locomo_json(
    wiki: &mut AgentWiki,
    raw_json: &str,
    base_ts: Timestamp,
) -> Result<ExternalDatasetReport> {
    let root = JsonValue::parse(raw_json)?;
    let samples: Vec<&JsonValue> = match &root {
        JsonValue::Array(arr) => arr.iter().collect(),
        JsonValue::Object(_) => vec![&root],
        _ => {
            return Err(WikiError::Parse(
                "LoCoMo JSON must be an object or array of sample objects".to_string(),
            ));
        }
    };

    let mut report = ExternalDatasetReport {
        dataset: "locomo".to_string(),
        ..ExternalDatasetReport::default()
    };
    let mut current_ts = base_ts.raw().max(100);
    let mut turns = Vec::new();

    for (sample_idx, sample) in samples.iter().enumerate() {
        let sample_tag = sample
            .field("sample_id")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("sample_{sample_idx}"), ToString::to_string);

        if let Some(JsonValue::Object(conv)) = sample.field("conversation") {
            let mut session_nums: Vec<usize> = conv
                .keys()
                .filter_map(|k| k.strip_prefix("session_"))
                .filter(|rest| rest.chars().all(|c| c.is_ascii_digit()))
                .filter_map(|rest| rest.parse::<usize>().ok())
                .collect();
            session_nums.sort_unstable();
            session_nums.dedup();

            for s_num in session_nums {
                let sess_key = format!("session_{s_num}");
                let date_key = format!("session_{s_num}_date_time");
                let sess_date = conv
                    .get(&date_key)
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let Some(arr) = conv.get(&sess_key).and_then(JsonValue::as_array) else {
                    continue;
                };
                report.sessions_ingested += 1;
                current_ts += 100;

                for (turn_idx, turn) in arr.iter().enumerate() {
                    let speaker = turn
                        .field("speaker")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("user")
                        .to_string();
                    let text = turn
                        .field("text")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .trim();
                    if text.is_empty() {
                        continue;
                    }
                    let dia_id = turn
                        .field("dia_id")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let mut tags = vec![
                        "locomo".to_string(),
                        sample_tag.to_ascii_lowercase(),
                        speaker.to_ascii_lowercase(),
                    ];
                    if !dia_id.is_empty() {
                        tags.push(dia_id.to_ascii_lowercase());
                    }
                    let full_text = if sess_date.is_empty() {
                        text.to_string()
                    } else {
                        format!("[{sess_date}] {text}")
                    };
                    turns.push(TranscriptTurn {
                        timestamp: Timestamp(current_ts + turn_idx as u64),
                        speaker,
                        text: full_text,
                        tags,
                    });
                }
            }
        }

        let qa_ts = Timestamp(current_ts + 500);
        if let Some(qa_arr) = sample.field("qa").and_then(JsonValue::as_array) {
            for (q_idx, qa) in qa_arr.iter().enumerate() {
                let question = qa
                    .field("question")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if question.is_empty() {
                    continue;
                }
                let answer = qa
                    .field("answer")
                    .or_else(|| qa.field("adversarial_answer"))
                    .map_or_default(json_value_to_plain_string);
                let cat_num = qa.field("category").and_then(JsonValue::as_u64);
                let cat_str = qa.field("category").and_then(JsonValue::as_str);
                let (category, expect_abstain) = match (cat_num, cat_str) {
                    (Some(1), _) => ("multi-hop".to_string(), false),
                    (Some(2), _) => ("temporal".to_string(), false),
                    (Some(3), _) => ("open-domain".to_string(), false),
                    (Some(4), _) => ("single-hop".to_string(), false),
                    (Some(5), _) => ("adversarial-abstention".to_string(), true),
                    (_, Some(s)) => {
                        let low = s.to_ascii_lowercase();
                        let abs = low.contains("adversarial") || low.contains("abstain");
                        (low, abs)
                    }
                    _ => ("general".to_string(), is_abstention_answer(&answer)),
                };
                report.eval_cases.push(ExternalQaCase {
                    id: format!("{sample_tag}_q{}", q_idx + 1),
                    category,
                    question,
                    expected_answer: answer,
                    expect_abstain,
                    query_timestamp: qa_ts,
                });
            }
        }
    }

    report.turns_ingested = turns.len();
    let ing = wiki.ingest_turns(&turns)?;
    report.claims_extracted = ing.claims_extracted;
    report.beliefs_updated = ing.beliefs_updated;
    Ok(report)
}

/// Ingests standard `LongMemEval` JSONL (or JSON array) records into `wiki` and returns
/// structured [`ExternalQaCase`]s across single-session, multi-session, preference,
/// temporal-reasoning, knowledge-update, and abstention splits.
pub fn ingest_longmemeval_jsonl(
    wiki: &mut AgentWiki,
    raw_jsonl: &str,
    base_ts: Timestamp,
) -> Result<ExternalDatasetReport> {
    let records = parse_json_or_jsonl(raw_jsonl)?;
    let mut report = ExternalDatasetReport {
        dataset: "longmemeval".to_string(),
        ..ExternalDatasetReport::default()
    };
    let mut current_ts = base_ts.raw().max(100);
    let mut turns = Vec::new();

    for (rec_idx, rec) in records.iter().enumerate() {
        let qid = rec
            .field("question_id")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("lme_{}", rec_idx + 1), ToString::to_string);
        let qtype = rec
            .field("question_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("single-session-user")
            .to_string();
        let dates = str_array(rec.field("haystack_dates"));

        if let Some(sessions) = rec.field("haystack_sessions").and_then(JsonValue::as_array) {
            for (s_idx, sess_val) in sessions.iter().enumerate() {
                let Some(sess_turns) = sess_val.as_array() else {
                    continue;
                };
                report.sessions_ingested += 1;
                current_ts += 100;
                let date_label = dates.get(s_idx).map_or("", String::as_str);

                for (t_idx, msg) in sess_turns.iter().enumerate() {
                    let role = msg
                        .field("role")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("user");
                    let content = msg
                        .field("content")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .trim();
                    if content.is_empty() {
                        continue;
                    }
                    let tags = vec!["longmemeval".to_string(), qtype.to_ascii_lowercase()];
                    let full_text = if date_label.is_empty() {
                        content.to_string()
                    } else {
                        format!("[{date_label}] {content}")
                    };
                    turns.push(TranscriptTurn {
                        timestamp: Timestamp(current_ts + t_idx as u64),
                        speaker: role.to_string(),
                        text: full_text,
                        tags,
                    });
                }
            }
        }

        if let Some(question) = rec.field("question").and_then(JsonValue::as_str) {
            let answer = rec
                .field("answer")
                .map_or_default(json_value_to_plain_string);
            let expect_abstain = qid.ends_with("_abs")
                || qtype.to_ascii_lowercase().contains("abstain")
                || is_abstention_answer(&answer);
            report.eval_cases.push(ExternalQaCase {
                id: qid,
                category: qtype,
                question: question.to_string(),
                expected_answer: answer,
                expect_abstain,
                query_timestamp: Timestamp(current_ts + 500),
            });
        }
    }

    report.turns_ingested = turns.len();
    let ing = wiki.ingest_turns(&turns)?;
    report.claims_extracted = ing.claims_extracted;
    report.beliefs_updated = ing.beliefs_updated;
    Ok(report)
}

/// Evaluates [`ExternalQaCase`]s against `wiki` using 5-stage retrieval + abstention checking.
#[must_use]
pub fn evaluate_external_qa(
    wiki: &mut AgentWiki,
    cases: &[ExternalQaCase],
    top_k: usize,
) -> ExternalQaEvalReport {
    let mut rep = ExternalQaEvalReport {
        total_cases: cases.len(),
        ..ExternalQaEvalReport::default()
    };
    let mut cat_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for case in cases {
        let req =
            QueryRequest::current(&case.question, case.query_timestamp).with_top_k(top_k.max(1));
        let res = wiki.search(&req);

        let passed = if case.expect_abstain {
            rep.abstention_total += 1;
            let ok = res.abstained;
            if ok {
                rep.abstention_correct += 1;
            }
            ok
        } else {
            rep.answerable_total += 1;
            let expected_low = case.expected_answer.trim().to_ascii_lowercase();
            let ok = !res.abstained
                && !expected_low.is_empty()
                && res.ranked.iter().take(top_k.max(1)).any(|s| {
                    wiki.store.node(s.node_id).is_some_and(|node| {
                        let hay = format!(
                            "{} {} {} {}",
                            node.title, node.content.handle, node.content.digest, node.content.full
                        )
                        .to_ascii_lowercase();
                        hay.contains(&expected_low)
                    })
                });
            if ok {
                rep.answerable_correct += 1;
            }
            ok
        };

        let entry = cat_counts.entry(case.category.clone()).or_insert((0, 0));
        entry.1 += 1;
        if passed {
            entry.0 += 1;
        }
    }

    let total_correct = rep.answerable_correct + rep.abstention_correct;
    rep.overall_accuracy = if rep.total_cases > 0 {
        total_correct as f64 / rep.total_cases as f64
    } else {
        1.0
    };
    for (cat, (hits, total)) in cat_counts {
        rep.per_category_accuracy.insert(
            cat,
            if total > 0 {
                hits as f64 / total as f64
            } else {
                0.0
            },
        );
    }
    rep
}

/// Parses `SWE-bench`-formatted JSON array, `{ "instances": [...] }`, or JSONL into
/// [`SweBenchInstance`] records with gold modified file paths extracted from unified diffs.
pub fn parse_swebench_tasks_json(raw: &str) -> Result<Vec<SweBenchInstance>> {
    let items = if let Ok(val) = JsonValue::parse(raw) {
        if let Some(arr) = val
            .field("instances")
            .or_else(|| val.field("tasks"))
            .and_then(JsonValue::as_array)
        {
            arr.to_vec()
        } else if let Some(arr) = val.as_array() {
            arr.to_vec()
        } else {
            vec![val]
        }
    } else {
        parse_json_or_jsonl(raw)?
    };

    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let instance_id = item
            .field("instance_id")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("swebench_{}", idx + 1), ToString::to_string);
        let repo = item
            .field("repo")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown/repo")
            .to_string();
        let base_commit = item
            .field("base_commit")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let problem_statement = item
            .field("problem_statement")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let hints_text = item
            .field("hints_text")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let patch = item
            .field("patch")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let gold_files = extract_patch_files(patch);
        let fail_to_pass = str_array(
            item.field("FAIL_TO_PASS")
                .or_else(|| item.field("fail_to_pass")),
        );
        let pass_to_pass = str_array(
            item.field("PASS_TO_PASS")
                .or_else(|| item.field("pass_to_pass")),
        );

        out.push(SweBenchInstance {
            instance_id,
            repo,
            base_commit,
            problem_statement,
            hints_text,
            gold_files,
            fail_to_pass,
            pass_to_pass,
        });
    }
    Ok(out)
}

/// Converts parsed `SWE-bench` instances into executable [`LiveAbTask`] entries whose
/// expected substrings check localization of the gold patch files.
#[must_use]
pub fn swebench_to_live_ab_tasks(instances: &[SweBenchInstance]) -> Vec<LiveAbTask> {
    instances
        .iter()
        .map(|inst| {
            let prompt = if inst.hints_text.is_empty() {
                format!(
                    "Repository: {}\nIssue:\n{}\nIdentify the exact files to modify and summarize the fix.",
                    inst.repo, inst.problem_statement
                )
            } else {
                format!(
                    "Repository: {}\nIssue:\n{}\nHints:\n{}\nIdentify the exact files to modify and summarize the fix.",
                    inst.repo, inst.problem_statement, inst.hints_text
                )
            };
            LiveAbTask {
                id: inst.instance_id.clone(),
                prompt,
                expected_substrings: inst.gold_files.clone(),
                forbidden_substrings: Vec::new(),
                check_cmd: None,
                tags: vec!["swebench".to_string(), inst.repo.clone()],
            }
        })
        .collect()
}

/// Extracts unique relative file paths modified by a unified diff (`diff --git` / `+++ b/`).
#[must_use]
pub fn extract_patch_files(patch: &str) -> Vec<String> {
    let mut files = BTreeSet::new();
    for line in patch.lines() {
        if let Some(rest) = line.strip_prefix("+++ b/") {
            let clean = rest.trim();
            if !clean.is_empty() && clean != "/dev/null" {
                files.insert(clean.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("diff --git ")
            && let Some(b_part) = rest.split_whitespace().nth(1)
            && let Some(clean) = b_part.strip_prefix("b/")
            && !clean.is_empty()
        {
            files.insert(clean.to_string());
        }
    }
    files.into_iter().collect()
}

fn parse_json_or_jsonl(raw: &str) -> Result<Vec<JsonValue>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[')
        && let Ok(JsonValue::Array(arr)) = JsonValue::parse(trimmed)
    {
        return Ok(arr);
    }
    if trimmed.starts_with('{')
        && !trimmed.contains('\n')
        && let Ok(obj) = JsonValue::parse(trimmed)
    {
        return Ok(vec![obj]);
    }
    let mut records = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let val = JsonValue::parse(l)
            .map_err(|e| WikiError::Parse(format!("invalid JSONL on line {}: {e}", idx + 1)))?;
        records.push(val);
    }
    Ok(records)
}

fn json_value_to_plain_string(val: &JsonValue) -> String {
    match val {
        JsonValue::String(s) => s.clone(),
        JsonValue::Number(n) => {
            if n.fract() == 0.0 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        JsonValue::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

fn is_abstention_answer(answer: &str) -> bool {
    let low = answer.trim().to_ascii_lowercase();
    low.is_empty()
        || low.contains("unanswerable")
        || low.contains("no information")
        || low.contains("not mentioned")
        || low.contains("i don't know")
        || low.contains("cannot be determined")
}

fn str_array(val: Option<&JsonValue>) -> Vec<String> {
    val.and_then(JsonValue::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_ab_subprocess_runner_measures_lift_and_token_savings() {
        let manifest = r#"{
            "tasks": [
                {
                    "id": "t1",
                    "prompt": "Find the cache key format",
                    "expected_substrings": ["ccr_"],
                    "forbidden_substrings": ["legacy_cache"]
                },
                {
                    "id": "t2",
                    "prompt": "Find the WAL companion suffix",
                    "expected_substrings": [".wal.jsonl"]
                },
                {
                    "id": "t3",
                    "prompt": "Find the DOX verification rule",
                    "expected_substrings": ["ConstraintWeakening"]
                }
            ]
        }"#;
        let tasks = parse_live_ab_manifest_json(manifest).expect("parse manifest");
        let cfg = LiveAbConfig {
            cmd_a: "printf 'TOKENS:1200\\nI guess legacy_cache or unknown format\\n'".to_string(),
            cmd_b: "printf 'TOKENS:320\\nUses ccr_ keys, .wal.jsonl companion, and ConstraintWeakening guard\\n'".to_string(),
            working_dir: None,
            ab_config: AbEvalConfig {
                strict_no_regression: true,
                require_significance: false,
                ..AbEvalConfig::default()
            },
        };
        let rep = run_live_ab_suite(&tasks, &cfg).expect("run live ab");
        assert_eq!(rep.tasks.len(), 3);
        assert!(rep.stats.gate_passed);
        assert!((rep.stats.pass_rate_a - 0.0).abs() < 1e-9);
        assert!((rep.stats.pass_rate_b - 1.0).abs() < 1e-9);
        assert!(rep.tokens_saved_pct > 0.70);
        assert!(rep.to_markdown().contains("Live Agent Harness A/B"));
    }

    #[test]
    fn locomo_longmemeval_and_swebench_adapters_ingest_and_evaluate() {
        let locomo_json = r#"{
            "sample_id": "conv_demo",
            "conversation": {
                "session_1_date_time": "7 May 2023",
                "session_1": [
                    { "speaker": "Alice", "dia_id": "D1:1", "text": "We use PostgreSQL for analytics_db." },
                    { "speaker": "Bob", "dia_id": "D1:2", "text": "Alice visited Kyoto Botanical Gardens during spring break." }
                ],
                "session_2_date_time": "14 June 2023",
                "session_2": [
                    { "speaker": "Alice", "dia_id": "D2:1", "text": "We switched analytics_db to ClickHouse for faster rollups." }
                ]
            },
            "qa": [
                { "question": "What database does analytics_db use now?", "answer": "ClickHouse", "category": 2 },
                { "question": "Where did Alice visit during spring break?", "answer": "Kyoto Botanical Gardens", "category": 1 },
                { "question": "What quantum superconductor alloy did Carol invent in Mars colony?", "answer": "unanswerable", "category": 5 }
            ]
        }"#;

        let mut wiki = AgentWiki::new();
        let rep = ingest_locomo_json(&mut wiki, locomo_json, Timestamp(1_000)).expect("locomo");
        assert_eq!(rep.sessions_ingested, 2);
        assert_eq!(rep.turns_ingested, 3);
        let qa = evaluate_external_qa(&mut wiki, &rep.eval_cases, 5);
        assert!(
            qa.overall_accuracy >= 0.99,
            "expected 100% LoCoMo QA accuracy, got {qa:?}"
        );

        let lme_jsonl = concat!(
            r#"{"question_id":"lme_pref_1","question_type":"knowledge-update","question":"What editor do we use for modal Rust editing now?","answer":"Helix","haystack_dates":["2024-01-05","2024-03-18"],"haystack_sessions":[[{"role":"user","content":"We use VSCode for editor."}],[{"role":"user","content":"We switched editor to Helix for modal Rust editing."}]]}"#,
            "\n",
            r#"{"question_id":"lme_single_2","question_type":"single-session-user","question":"Which profiler did we run on the Rust retrieval engine on Linux?","answer":"samply","haystack_dates":["2024-02-11"],"haystack_sessions":[[{"role":"user","content":"I profiled the Rust retrieval engine with samply on Linux to inspect cache misses."}]]}"#,
            "\n",
            r#"{"question_id":"lme_abs_3_abs","question_type":"single-session-user","question":"What vintage violin luthier built Marco's cello in Cremona?","answer":"unanswerable","haystack_dates":["2024-02-12"],"haystack_sessions":[[{"role":"user","content":"We deployed the Prometheus metrics collector to staging."}]]}"#
        );
        let mut lme_wiki = AgentWiki::new();
        let lme_rep = ingest_longmemeval_jsonl(&mut lme_wiki, lme_jsonl, Timestamp(2_000))
            .expect("longmemeval");
        let lme_qa = evaluate_external_qa(&mut lme_wiki, &lme_rep.eval_cases, 5);
        assert!(
            lme_qa.overall_accuracy >= 0.99,
            "expected 100% LongMemEval QA accuracy, got {lme_qa:?}"
        );

        let swe_json = r#"[{
            "instance_id": "acme__core-42",
            "repo": "acme/core",
            "base_commit": "abc1234",
            "problem_statement": "Fix WAL checksum panic on empty line",
            "patch": "diff --git a/src/io/wal.rs b/src/io/wal.rs\n--- a/src/io/wal.rs\n+++ b/src/io/wal.rs\n@@ -1 +1 @@\n-old\n+new\n",
            "FAIL_TO_PASS": ["tests::wal_empty_line"]
        }]"#;
        let insts = parse_swebench_tasks_json(swe_json).expect("swebench");
        assert_eq!(insts.len(), 1);
        assert_eq!(insts[0].gold_files, vec!["src/io/wal.rs".to_string()]);
        let ab_tasks = swebench_to_live_ab_tasks(&insts);
        assert_eq!(ab_tasks[0].expected_substrings, vec!["src/io/wal.rs"]);
    }
}
