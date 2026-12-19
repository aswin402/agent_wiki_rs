//! Declarative Knowledge, Skill & Security Regression Eval Harness (inspired by `affaan-m/ecc`).
//!
//! Enables any repository to ship a `wiki_eval.json` regression test suite gating `SKILL.md`,
//! `AGENTS.md`, project-scope isolation, and abstention guarantees inside CI pipelines —
//! completely deterministic with zero LLM API calls required.

use std::fmt::Write as _;

use crate::AgentWiki;
use crate::error::{Result, WikiError};
use crate::io::json::JsonValue;
use crate::model::Timestamp;
use crate::retrieval::QueryRequest;

/// Single declarative knowledge/skill regression test case.
#[derive(Debug, Clone)]
pub struct EvalCase {
    /// Human-readable test case name.
    pub name: String,
    /// Query to execute against the wiki.
    pub query: String,
    /// Optional project scope isolation (`Some("proj")` tests zero cross-project leakage).
    pub project_scope: Option<String>,
    /// Optional context/domain tags.
    pub tags: Vec<String>,
    /// Maximum ranked results inspected (`default = 5`).
    pub top_k: usize,
    /// Substrings (case-insensitive) that MUST appear in `title/body/source_loc` of top-k results.
    pub must_include: Vec<String>,
    /// Substrings (case-insensitive) that MUST NOT appear in top-k results (e.g., stale/poisoned/other-project).
    pub must_exclude: Vec<String>,
    /// Optional assertion on calibrated out-of-domain abstention (`Some(true)` = must abstain).
    pub expect_abstain: Option<bool>,
}

/// Execution outcome for one [`EvalCase`].
#[derive(Debug, Clone)]
pub struct EvalCaseResult {
    /// Case name.
    pub name: String,
    /// Whether every assertion passed.
    pub passed: bool,
    /// Detailed failure messages (empty when `passed == true`).
    pub failures: Vec<String>,
    /// Top ranked titles returned for diagnostics.
    pub top_titles: Vec<String>,
    /// Whether the engine abstained.
    pub abstained: bool,
}

/// Aggregate CI report returned by [`run_eval_suite`].
#[derive(Debug, Clone, Default)]
pub struct EvalSuiteReport {
    /// Total cases executed.
    pub total: usize,
    /// Passing cases.
    pub passed: usize,
    /// Failing cases.
    pub failed: usize,
    /// Per-case breakdown.
    pub results: Vec<EvalCaseResult>,
}

impl EvalSuiteReport {
    /// Fraction of eval cases passing (`1.0` = 100% pass).
    #[must_use]
    pub fn pass_rate(&self) -> f64 {
        if self.total == 0 {
            1.0
        } else {
            self.passed as f64 / self.total as f64
        }
    }

    /// Renders a clean CI-friendly Markdown report.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "# AgentWiki Eval Suite Report\n\n\
             - **Result:** {}/{} passed ({:.1}%)\n\n",
            self.passed,
            self.total,
            self.pass_rate() * 100.0
        );
        for r in &self.results {
            let status = if r.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "- **[{status}]** {} (abstained={}, top={:?})",
                r.name, r.abstained, r.top_titles
            );
            for f in &r.failures {
                let _ = writeln!(out, "  - {f}");
            }
        }
        out
    }
}

/// Parses a declarative `wiki_eval.json` array (or `{ "cases": [...] }` object) into [`EvalCase`]s.
pub fn parse_eval_suite_json(raw: &str) -> Result<Vec<EvalCase>> {
    let val = JsonValue::parse(raw)?;
    let arr = val
        .as_array()
        .or_else(|| val.field("cases").and_then(JsonValue::as_array))
        .ok_or_else(|| {
            WikiError::Parse("eval suite JSON must be an array or object with `cases`".to_string())
        })?;

    let mut cases = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let name = item
            .field("name")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("case_{}", idx + 1), ToString::to_string);
        let query = item
            .field("query")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let project_scope = item
            .field("project_scope")
            .and_then(JsonValue::as_str)
            .map(ToString::to_string);
        let top_k = item.field("top_k").and_then(JsonValue::as_u64).unwrap_or(5) as usize;
        let expect_abstain = item.field("expect_abstain").and_then(JsonValue::as_bool);

        cases.push(EvalCase {
            name,
            query,
            project_scope,
            tags: str_arr(item.field("tags")),
            top_k: top_k.max(1),
            must_include: str_arr(item.field("must_include")),
            must_exclude: str_arr(item.field("must_exclude")),
            expect_abstain,
        });
    }
    Ok(cases)
}

/// Executes every [`EvalCase`] deterministically against `wiki` at timestamp `now`.
#[must_use]
pub fn run_eval_suite(wiki: &mut AgentWiki, cases: &[EvalCase], now: Timestamp) -> EvalSuiteReport {
    let mut results = Vec::with_capacity(cases.len());
    let mut passed_cnt = 0_usize;

    for case in cases {
        let mut req = QueryRequest::current(&case.query, now)
            .with_tags(case.tags.clone())
            .with_top_k(case.top_k);
        if let Some(ref scope) = case.project_scope {
            req = req.with_project_scope(scope);
        }
        let res = wiki.search(&req);

        let mut haystacks = Vec::new();
        let mut top_titles = Vec::new();
        for item in &res.ranked {
            if let Some(node) = wiki.store.node(item.node_id) {
                top_titles.push(node.title.clone());
                let mut h = format!(
                    "{} {} {}",
                    node.title, node.content.digest, node.content.full
                );
                if let Some(ref loc) = node.source_loc {
                    h.push(' ');
                    h.push_str(loc);
                }
                haystacks.push(h.to_ascii_lowercase());
            }
        }

        let mut failures = Vec::new();
        if let Some(exp_abs) = case.expect_abstain
            && res.abstained != exp_abs
        {
            failures.push(format!(
                "expected abstained={exp_abs}, got {}",
                res.abstained
            ));
        }

        for req_sub in &case.must_include {
            let needle = req_sub.to_ascii_lowercase();
            if !haystacks.iter().any(|h| h.contains(&needle)) {
                failures.push(format!(
                    "missing required substring `{req_sub}` in top-{}",
                    case.top_k
                ));
            }
        }
        for bad_sub in &case.must_exclude {
            let needle = bad_sub.to_ascii_lowercase();
            if haystacks.iter().any(|h| h.contains(&needle)) {
                failures.push(format!(
                    "forbidden substring `{bad_sub}` appeared in top-{}",
                    case.top_k
                ));
            }
        }

        let passed = failures.is_empty();
        if passed {
            passed_cnt += 1;
        }
        results.push(EvalCaseResult {
            name: case.name.clone(),
            passed,
            failures,
            top_titles,
            abstained: res.abstained,
        });
    }

    let total = results.len();
    EvalSuiteReport {
        total,
        passed: passed_cnt,
        failed: total.saturating_sub(passed_cnt),
        results,
    }
}

fn str_arr(val: Option<&JsonValue>) -> Vec<String> {
    val.and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, NodeKind, SourceTrust};

    #[test]
    fn parses_and_executes_declarative_eval_suite_with_scope_and_abstention() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp(100);
        let _ = wiki.retain(
            NodeDraft::new(
                NodeKind::Skill,
                "Rust Lint Gate",
                "Run cargo clippy --all-targets -- -D warnings",
                now,
            )
            .with_trust(SourceTrust::HumanSpec, 0.95)
            .with_project_scope("rust_api"),
        );
        let _ = wiki.retain(
            NodeDraft::new(
                NodeKind::Skill,
                "React Eslint Gate",
                "Run pnpm eslint --max-warnings=0",
                now,
            )
            .with_trust(SourceTrust::HumanSpec, 0.95)
            .with_project_scope("react_ui"),
        );

        let raw = r#"{
            "cases": [
                {
                    "name": "rust project stays isolated from react skills",
                    "query": "lint gate warnings",
                    "project_scope": "rust_api",
                    "must_include": ["Rust Lint Gate"],
                    "must_exclude": ["React Eslint Gate"],
                    "expect_abstain": false
                },
                {
                    "name": "out of domain abstains cleanly",
                    "query": "bake chocolate croissants oven temperature",
                    "expect_abstain": true
                }
            ]
        }"#;
        let cases = parse_eval_suite_json(raw).expect("parse suite");
        let rep = run_eval_suite(&mut wiki, &cases, Timestamp(120));
        assert_eq!(rep.total, 2);
        assert_eq!(rep.passed, 2);
        assert_eq!(rep.failed, 0);
    }
}
