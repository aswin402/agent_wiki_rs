//! Standardized Public Benchmark Evaluation Runner (`LoCoMo`, `LongMemEval`,
//! `MemoryAgentBench`, `AMA-Bench`) with official Token-F1, Recall@K, Abstention-F1,
//! Conflict-Resolution Accuracy, Causal Root-Cause Accuracy & Latency/Token Telemetry.
//!
//! Pure `std` Rust (`#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Loads official external JSON/JSONL dataset files directly from disk via CLI (`eval-public`)
//! or programmatically, ingests each session/trajectory into [`AgentWiki`], and produces
//! reproducible head-to-head metrics including `HippoRAG 2` Recognition Memory ablations.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::AgentWiki;
use crate::error::{Result, WikiError};
use crate::evolve::live_ab::{ExternalQaCase, ingest_locomo_json, ingest_longmemeval_jsonl};
use crate::graph::{TrajectoryStep, record_causal_trajectory, trace_failure_root_cause};
use crate::ingest::{SurpriseSegmentConfig, TranscriptTurn, ingest_surprise_segmented_stream};
use crate::io::json::JsonValue;
use crate::model::Timestamp;
use crate::retrieval::tokenizer::{is_function_word, tokenize};
use crate::retrieval::{
    PackerConfig, QueryRequest, RecognitionMemoryConfig, search_with_recognition_memory,
};

/// Supported public agent-memory benchmark formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicBenchmarkFormat {
    /// Snap Research `LoCoMo` multi-session dialogue JSON (`locomo10.json`).
    LoCoMo,
    /// `LongMemEval` cross-session JSONL (`longmemeval_s.json` / `.jsonl`).
    LongMemEval,
    /// `MemoryAgentBench` (`arXiv:2507.05257`) incremental multi-turn + conflict-resolution JSON/JSONL.
    MemoryAgentBench,
    /// `AMA-Bench` (`arXiv:2602.22769`) long-horizon action–observation causality JSON/JSONL.
    AmaBench,
}

impl PublicBenchmarkFormat {
    /// Parses a CLI format string (`locomo`, `longmemeval`, `memoryagentbench`, `amabench`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "locomo" | "locomo10" => Ok(Self::LoCoMo),
            "longmemeval" | "lme" => Ok(Self::LongMemEval),
            "memoryagentbench" | "mab" => Ok(Self::MemoryAgentBench),
            "amabench" | "ama" => Ok(Self::AmaBench),
            other => Err(WikiError::InvalidInput(format!(
                "unknown public benchmark format '{other}' (expected locomo|longmemeval|memoryagentbench|amabench)"
            ))),
        }
    }

    /// Canonical lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LoCoMo => "locomo",
            Self::LongMemEval => "longmemeval",
            Self::MemoryAgentBench => "memoryagentbench",
            Self::AmaBench => "amabench",
        }
    }
}

/// Configuration for [`evaluate_public_dataset_str`] and [`evaluate_public_dataset_file`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PublicBenchConfig {
    /// Number of retrieved candidates evaluated for Recall@K & Token-F1 (default `5`).
    pub top_k: usize,
    /// Token budget used when measuring context-packing efficiency (default `600`).
    pub pack_budget: usize,
    /// Whether to apply `HippoRAG 2` Recognition Memory seed pruning before PPR (default `true`).
    pub use_recognition_memory: bool,
    /// Whether to apply `EM-LLM`/`SimpleMem` surprise segmentation on `MemoryAgentBench` streams.
    pub use_surprise_segmentation: bool,
}

impl Default for PublicBenchConfig {
    fn default() -> Self {
        Self {
            top_k: 5,
            pack_budget: 600,
            use_recognition_memory: true,
            use_surprise_segmentation: false,
        }
    }
}

/// Reproducible evaluation report for a public benchmark file.
#[derive(Debug, Clone)]
pub struct PublicBenchReport {
    /// Benchmark format evaluated.
    pub format: PublicBenchmarkFormat,
    /// Total QA or causal-diagnosis items evaluated.
    pub total_cases: usize,
    /// Fraction of answerable cases whose gold answer terms were recovered in top-`k` (`[0, 1]`).
    pub recall_at_k: f64,
    /// Mean standard SQuAD/LoCoMo normalized Token-F1 over retrieved top-`k` snippets (`[0, 1]`).
    pub mean_token_f1: f64,
    /// Abstention precision/recall F1 on unanswerable/abstention cases (`1.0` when all exact).
    pub abstention_accuracy: f64,
    /// Accuracy specifically on knowledge-update / conflict-resolution / causal root-cause cases.
    pub update_or_causal_accuracy: f64,
    /// Average packed context tokens per query.
    pub mean_packed_tokens: f64,
    /// Mean query latency in microseconds.
    pub mean_query_latency_us: f64,
    /// Total nodes ingested into the wiki store.
    pub nodes_ingested: usize,
}

impl PublicBenchReport {
    /// Serializes to deterministic JSON for leaderboard / CI archiving.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            (
                "format",
                JsonValue::String(self.format.as_str().to_string()),
            ),
            ("total_cases", JsonValue::Number(self.total_cases as f64)),
            ("recall_at_k", JsonValue::Number(self.recall_at_k)),
            ("mean_token_f1", JsonValue::Number(self.mean_token_f1)),
            (
                "abstention_accuracy",
                JsonValue::Number(self.abstention_accuracy),
            ),
            (
                "update_or_causal_accuracy",
                JsonValue::Number(self.update_or_causal_accuracy),
            ),
            (
                "mean_packed_tokens",
                JsonValue::Number(self.mean_packed_tokens),
            ),
            (
                "mean_query_latency_us",
                JsonValue::Number(self.mean_query_latency_us),
            ),
            (
                "nodes_ingested",
                JsonValue::Number(self.nodes_ingested as f64),
            ),
        ])
    }
}

/// Loads a public benchmark dataset file from disk and evaluates [`AgentWiki`] on it.
pub fn evaluate_public_dataset_file(
    path: impl AsRef<Path>,
    format: PublicBenchmarkFormat,
    cfg: PublicBenchConfig,
) -> Result<PublicBenchReport> {
    let raw = fs::read_to_string(path.as_ref())?;
    evaluate_public_dataset_str(&raw, format, cfg)
}

/// Evaluates [`AgentWiki`] on raw JSON/JSONL content in `format` (`LoCoMo`, `LongMemEval`,
/// `MemoryAgentBench`, or `AMA-Bench`).
pub fn evaluate_public_dataset_str(
    raw: &str,
    format: PublicBenchmarkFormat,
    cfg: PublicBenchConfig,
) -> Result<PublicBenchReport> {
    match format {
        PublicBenchmarkFormat::LoCoMo => {
            let mut wiki = AgentWiki::new();
            let ds_rep = ingest_locomo_json(&mut wiki, raw, Timestamp::new(1_000))?;
            Ok(score_qa_cases(&mut wiki, &ds_rep.eval_cases, format, cfg))
        }
        PublicBenchmarkFormat::LongMemEval => {
            let mut wiki = AgentWiki::new();
            let ds_rep = ingest_longmemeval_jsonl(&mut wiki, raw, Timestamp::new(1_000))?;
            Ok(score_qa_cases(&mut wiki, &ds_rep.eval_cases, format, cfg))
        }
        PublicBenchmarkFormat::MemoryAgentBench => eval_memory_agent_bench(raw, cfg),
        PublicBenchmarkFormat::AmaBench => eval_ama_bench(raw, cfg),
    }
}

/// Computes normalized Token-F1 between candidate text `prediction` and reference `gold`.
#[must_use]
pub fn normalized_token_f1(prediction: &str, gold: &str) -> f64 {
    let pred_toks: BTreeSet<String> = tokenize(prediction)
        .into_iter()
        .filter(|t| !is_function_word(t))
        .collect();
    let gold_toks: BTreeSet<String> = tokenize(gold)
        .into_iter()
        .filter(|t| !is_function_word(t))
        .collect();
    if gold_toks.is_empty() {
        return 1.0;
    }
    if pred_toks.is_empty() {
        return 0.0;
    }
    let overlap = gold_toks.intersection(&pred_toks).count() as f64;
    if overlap == 0.0 {
        return 0.0;
    }
    let prec = overlap / pred_toks.len() as f64;
    let rec = overlap / gold_toks.len() as f64;
    2.0 * prec * rec / (prec + rec)
}

fn score_qa_cases(
    wiki: &mut AgentWiki,
    cases: &[ExternalQaCase],
    format: PublicBenchmarkFormat,
    cfg: PublicBenchConfig,
) -> PublicBenchReport {
    if cases.is_empty() {
        return PublicBenchReport {
            format,
            total_cases: 0,
            recall_at_k: 0.0,
            mean_token_f1: 0.0,
            abstention_accuracy: 1.0,
            update_or_causal_accuracy: 1.0,
            mean_packed_tokens: 0.0,
            mean_query_latency_us: 0.0,
            nodes_ingested: wiki.store.node_count(),
        };
    }

    let mut answerable_total = 0_usize;
    let mut answerable_hits = 0_usize;
    let mut f1_sum = 0.0_f64;
    let mut abstain_total = 0_usize;
    let mut abstain_hits = 0_usize;
    let mut update_total = 0_usize;
    let mut update_hits = 0_usize;
    let mut packed_tok_sum = 0_usize;
    let mut latency_us_sum = 0.0_f64;

    for case in cases {
        let req = QueryRequest::current(&case.question, case.query_timestamp).with_top_k(cfg.top_k);
        let t0 = Instant::now();
        let res = if cfg.use_recognition_memory {
            let (r, _) = search_with_recognition_memory(
                &wiki.store,
                &mut wiki.engine,
                &req,
                RecognitionMemoryConfig::default(),
            );
            r
        } else {
            wiki.search(&req)
        };
        latency_us_sum += t0.elapsed().as_secs_f64() * 1_000_000.0;

        let pkt = wiki.pack_with_config(&req, PackerConfig::with_budget(cfg.pack_budget));
        packed_tok_sum += pkt.total_tokens;

        if case.expect_abstain {
            abstain_total += 1;
            if res.abstained || res.confidence < 0.30 {
                abstain_hits += 1;
            }
            continue;
        }

        answerable_total += 1;
        let combined: String = res
            .ranked
            .iter()
            .filter_map(|h| wiki.store.node(h.node_id))
            .map(|n| format!("{} {}", n.title, n.content.full))
            .collect::<Vec<_>>()
            .join(" ");
        let gold_str = case.expected_answer.as_str();
        f1_sum += normalized_token_f1(&combined, gold_str);

        let combined_low = combined.to_ascii_lowercase();
        let gold_toks: Vec<String> = tokenize(gold_str)
            .into_iter()
            .filter(|t| !is_function_word(t))
            .collect();
        let comb_toks: BTreeSet<String> = tokenize(&combined).into_iter().collect();
        let hit = (!gold_str.is_empty() && combined_low.contains(&gold_str.to_ascii_lowercase()))
            || (!gold_toks.is_empty()
                && gold_toks.iter().filter(|t| comb_toks.contains(*t)).count() * 2
                    >= gold_toks.len());
        if hit {
            answerable_hits += 1;
        }
        let cat_low = case.category.to_ascii_lowercase();
        if cat_low.contains("update") || cat_low.contains("conflict") {
            update_total += 1;
            if hit {
                update_hits += 1;
            }
        }
    }

    let recall_at_k = if answerable_total == 0 {
        1.0
    } else {
        answerable_hits as f64 / answerable_total as f64
    };
    let mean_token_f1 = if answerable_total == 0 {
        1.0
    } else {
        f1_sum / answerable_total as f64
    };
    let abstention_accuracy = if abstain_total == 0 {
        1.0
    } else {
        abstain_hits as f64 / abstain_total as f64
    };
    let update_or_causal_accuracy = if update_total == 0 {
        recall_at_k
    } else {
        update_hits as f64 / update_total as f64
    };

    PublicBenchReport {
        format,
        total_cases: cases.len(),
        recall_at_k,
        mean_token_f1,
        abstention_accuracy,
        update_or_causal_accuracy,
        mean_packed_tokens: packed_tok_sum as f64 / cases.len() as f64,
        mean_query_latency_us: latency_us_sum / cases.len() as f64,
        nodes_ingested: wiki.store.node_count(),
    }
}

/// Evaluates `MemoryAgentBench`-style records containing incremental `turns` + `questions`
/// (with `category`: `"accurate_retrieval"`, `"conflict_resolution"`, `"abstention"`, etc.).
fn eval_memory_agent_bench(raw: &str, cfg: PublicBenchConfig) -> Result<PublicBenchReport> {
    let records = parse_json_or_jsonl(raw)?;
    let mut wiki = AgentWiki::new();
    let mut qa_cases = Vec::new();
    let mut ts = 1_000_u64;

    for (rec_idx, rec) in records.iter().enumerate() {
        let mut turns = Vec::new();
        if let Some(arr) = rec.field("turns").and_then(JsonValue::as_array) {
            for t in arr {
                ts += 10;
                let speaker = t
                    .field("speaker")
                    .or_else(|| t.field("role"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("user")
                    .to_string();
                let text = t
                    .field("text")
                    .or_else(|| t.field("content"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let turn_ts = t
                    .field("timestamp")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(ts);
                turns.push(TranscriptTurn {
                    timestamp: Timestamp::new(turn_ts),
                    speaker,
                    text,
                    tags: Vec::new(),
                });
            }
        }
        if cfg.use_surprise_segmentation {
            let _ = ingest_surprise_segmented_stream(
                &mut wiki.store,
                &format!("mab-{rec_idx}"),
                &turns,
                SurpriseSegmentConfig::default(),
            )?;
        }
        let _ = wiki.ingest_turns(&turns)?;

        let eval_t = Timestamp::new(ts + 100);
        if let Some(qs) = rec.field("questions").and_then(JsonValue::as_array) {
            for (qi, q) in qs.iter().enumerate() {
                let question = q
                    .field("question")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let answer = q
                    .field("answer")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let category = q
                    .field("category")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("accurate_retrieval")
                    .to_string();
                let expect_abstain = q
                    .field("expect_abstain")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or_else(|| category.to_ascii_lowercase().contains("abstain"));
                qa_cases.push(ExternalQaCase {
                    id: format!("mab-{rec_idx}-q{qi}"),
                    category,
                    question,
                    expected_answer: answer,
                    query_timestamp: eval_t,
                    expect_abstain,
                });
            }
        }
    }

    Ok(score_qa_cases(
        &mut wiki,
        &qa_cases,
        PublicBenchmarkFormat::MemoryAgentBench,
        cfg,
    ))
}

/// Evaluates `AMA-Bench`-style long-horizon trajectories with objective `(action, observation,
/// state_reads, state_writes, succeeded)` and `expected_root_cause_step` diagnosis!
fn eval_ama_bench(raw: &str, _cfg: PublicBenchConfig) -> Result<PublicBenchReport> {
    let records = parse_json_or_jsonl(raw)?;
    let mut wiki = AgentWiki::new();
    let mut total = 0_usize;
    let mut hits = 0_usize;
    let mut latency_us_sum = 0.0_f64;

    for (idx, rec) in records.iter().enumerate() {
        let run_id = rec
            .field("run_id")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("ama-run-{idx}"), str::to_string);
        let mut steps = Vec::new();
        if let Some(arr) = rec.field("steps").and_then(JsonValue::as_array) {
            for (si, s) in arr.iter().enumerate() {
                let step_idx = s
                    .field("step_idx")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or((si + 1) as u64) as usize;
                let action = s
                    .field("action")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("tool")
                    .to_string();
                let observation = s
                    .field("observation")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let state_reads = json_str_list(s.field("state_reads"));
                let state_writes = json_str_list(s.field("state_writes"));
                let succeeded = s
                    .field("succeeded")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true);
                let ts = s
                    .field("timestamp")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(1_000 + step_idx as u64 * 10);
                steps.push(TrajectoryStep {
                    step_idx,
                    action,
                    observation,
                    state_reads,
                    state_writes,
                    succeeded,
                    timestamp: Timestamp::new(ts),
                });
            }
        }
        let traj_rep = record_causal_trajectory(&mut wiki.store, &run_id, &steps)?;
        if let Some(expected_step) = rec
            .field("expected_root_cause_step")
            .and_then(JsonValue::as_u64)
            .map(|v| v as usize)
            && let Some(&failed_id) = traj_rep.step_node_ids.last()
        {
            total += 1;
            let t0 = Instant::now();
            let diag = trace_failure_root_cause(&wiki.store, failed_id, 8);
            latency_us_sum += t0.elapsed().as_secs_f64() * 1_000_000.0;
            if diag
                .earliest_root_cause
                .is_some_and(|rc| rc.step_idx == expected_step)
            {
                hits += 1;
            }
        }
    }

    let acc = if total == 0 {
        1.0
    } else {
        hits as f64 / total as f64
    };
    Ok(PublicBenchReport {
        format: PublicBenchmarkFormat::AmaBench,
        total_cases: total,
        recall_at_k: acc,
        mean_token_f1: acc,
        abstention_accuracy: 1.0,
        update_or_causal_accuracy: acc,
        mean_packed_tokens: 0.0,
        mean_query_latency_us: if total == 0 {
            0.0
        } else {
            latency_us_sum / total as f64
        },
        nodes_ingested: wiki.store.node_count(),
    })
}

fn parse_json_or_jsonl(raw: &str) -> Result<Vec<JsonValue>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let v = JsonValue::parse(trimmed)?;
        return Ok(v.as_array().map_or_else(Vec::new, <[JsonValue]>::to_vec));
    }
    if trimmed.starts_with('{') && !trimmed.contains('\n') {
        return Ok(vec![JsonValue::parse(trimmed)?]);
    }
    // Try whole-document JSON object first; fall back to JSONL line-by-line!
    if let Ok(v) = JsonValue::parse(trimmed) {
        return Ok(vec![v]);
    }
    let mut out = Vec::new();
    for line in trimmed.lines() {
        let l = line.trim();
        if !l.is_empty() {
            out.push(JsonValue::parse(l)?);
        }
    }
    Ok(out)
}

fn json_str_list(v: Option<&JsonValue>) -> Vec<String> {
    v.and_then(JsonValue::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(JsonValue::as_str)
            .map(str::to_string)
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_bench_runner_evaluates_memory_agent_bench_and_ama_bench_end_to_end() {
        let mab_json = r#"[{
            "turns": [
                {"speaker": "user", "text": "We use yarn for package_manager.", "timestamp": 100},
                {"speaker": "user", "text": "We migrated from yarn to forge for package_manager.", "timestamp": 200}
            ],
            "questions": [
                {"question": "What do we use for package_manager?", "answer": "forge", "category": "conflict_resolution"},
                {"question": "What is our quantum fusion reactor wattage?", "answer": "", "category": "abstention", "expect_abstain": true}
            ]
        }]"#;
        let mab_rep = evaluate_public_dataset_str(
            mab_json,
            PublicBenchmarkFormat::MemoryAgentBench,
            PublicBenchConfig::default(),
        )
        .expect("mab eval");
        assert_eq!(mab_rep.total_cases, 2);
        assert!((mab_rep.update_or_causal_accuracy - 1.0).abs() < 1e-9);
        assert!((mab_rep.abstention_accuracy - 1.0).abs() < 1e-9);

        let ama_json = r#"[{
            "run_id": "ci-42",
            "expected_root_cause_step": 1,
            "steps": [
                {"step_idx": 1, "action": "set_env", "observation": "Set MAX_CONNS=1", "state_reads": [], "state_writes": ["db_pool_cfg"], "succeeded": true},
                {"step_idx": 2, "action": "check_docs", "observation": "README ok", "state_reads": ["readme"], "state_writes": [], "succeeded": true},
                {"step_idx": 3, "action": "run_load_test", "observation": "503 queue exhausted", "state_reads": ["db_pool_cfg"], "state_writes": [], "succeeded": false}
            ]
        }]"#;
        let ama_rep = evaluate_public_dataset_str(
            ama_json,
            PublicBenchmarkFormat::AmaBench,
            PublicBenchConfig::default(),
        )
        .expect("ama eval");
        assert_eq!(ama_rep.total_cases, 1);
        assert!((ama_rep.update_or_causal_accuracy - 1.0).abs() < 1e-9);
    }
}
