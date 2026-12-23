//! `Code Mode` Deterministic In-Process Pipeline Engine (`wiki_pipe`, Cloudflare/Anthropic
//! Code-Mode inspired, pure `std`, `#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Instead of forcing an AI agent to execute 4–6 sequential MCP tool calls (streaming bulky
//! intermediate JSON payloads back and forth through the LLM context window on every hop),
//! `wiki_pipe` executes a bounded, declarative multi-step query pipeline entirely inside Rust RAM
//! and returns ONLY the final distilled projection or token-budgeted context packet!
//!
//! Supported pipeline stages (`max_steps = 12`):
//! 1. **`search`**: Cognitive-spectral search (`query`, `top_k`, `filter`, `agent_id`, `project`, `score_threshold`).
//! 2. **`filter`**: Post-filtering by [`MetadataFilter`], `min_score`, `kinds`, `max_per_source`, or `limit`.
//! 3. **`expand_neighbors`**: 1-hop typed hypergraph expansion (causal/structural/dependency neighbors, ACL-safe).
//! 4. **`causal`**: Allen-13 temporal-consistent causal chain tracing from the top working node.
//! 5. **`pack`**: Submodular `L0`/`L1`/`L2` token-budgeted context packing strictly over the surviving working set.
//! 6. **`project`**: Ultra-compact field projection (`id`, `title`, `kind`, `score`, `digest`, `source_loc`).

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Result, WikiError};
use crate::graph::{CausalChainConfig, HypergraphStore, trace_causal_chains};
use crate::io::json::JsonValue;
use crate::io::persistence::parse_kind;
use crate::model::node::estimate_tokens;
use crate::model::{NodeId, NodeKind, Timestamp};
use crate::retrieval::{
    MetadataFilter, PackerConfig, QueryRequest, RetrievalEngine, RetrievalResult, ScoredNode,
    pack_context_for_agent,
};

/// Maximum stages permitted in a single `wiki_pipe` invocation (`DoS` / infinite-loop cap).
pub const MAX_PIPE_STEPS: usize = 12;

/// Structured telemetry and distilled output from executing a [`execute_wiki_pipeline`] plan.
#[derive(Debug, Clone)]
pub struct PipeExecutionReport {
    /// Number of stages executed.
    pub steps_executed: usize,
    /// Per-stage compact audit trail (`"search -> 14 hits"`, `"filter -> 4 hits"`, etc.).
    pub stage_trace: Vec<String>,
    /// Final surviving node IDs in ranked order.
    pub final_node_ids: Vec<NodeId>,
    /// Final distilled output (compact JSON projection or packed Markdown packet).
    pub output_text: String,
    /// Estimated total bytes of intermediate payloads kept in RAM (avoided LLM context bloat).
    pub intermediate_bytes_avoided: usize,
    /// Estimated final output tokens returned to the agent.
    pub output_tokens: usize,
    /// Fraction of tokens saved compared to returning raw intermediate payloads across turns.
    pub token_savings_fraction: f64,
}

impl PipeExecutionReport {
    /// Serializes the pipeline result into a compact JSON payload for MCP / daemon callers.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            (
                "steps_executed",
                JsonValue::Number(self.steps_executed as f64),
            ),
            (
                "stage_trace",
                JsonValue::Array(
                    self.stage_trace
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "final_node_ids",
                JsonValue::Array(
                    self.final_node_ids
                        .iter()
                        .map(|id| JsonValue::Number(id.raw() as f64))
                        .collect(),
                ),
            ),
            ("output", JsonValue::String(self.output_text.clone())),
            (
                "output_tokens",
                JsonValue::Number(self.output_tokens as f64),
            ),
            (
                "intermediate_bytes_avoided",
                JsonValue::Number(self.intermediate_bytes_avoided as f64),
            ),
            (
                "token_savings_fraction",
                JsonValue::Number(self.token_savings_fraction),
            ),
        ])
    }
}

/// Executes a declarative multi-step JSON pipeline array in-process over `(store, engine)`.
pub fn execute_wiki_pipeline(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    steps: &[JsonValue],
    default_agent_id: Option<&str>,
    now: Timestamp,
) -> Result<PipeExecutionReport> {
    if steps.is_empty() {
        return Err(WikiError::InvalidInput(
            "wiki_pipe requires a non-empty `steps` array".to_string(),
        ));
    }
    if steps.len() > MAX_PIPE_STEPS {
        return Err(WikiError::InvalidInput(format!(
            "wiki_pipe supports at most {MAX_PIPE_STEPS} steps (got {})",
            steps.len()
        )));
    }

    let mut working: Vec<ScoredNode> = Vec::new();
    let mut stage_trace: Vec<String> = Vec::with_capacity(steps.len());
    let mut intermediate_bytes_avoided = 0_usize;
    let mut final_output: Option<String> = None;
    let mut active_agent: Option<String> = default_agent_id.map(str::to_string);

    for (step_idx, step) in steps.iter().enumerate() {
        let op = step
            .field("op")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                WikiError::InvalidInput(format!("wiki_pipe step {step_idx} missing `op` string"))
            })?;

        match op {
            "search" => {
                let query = step
                    .field("query")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let top_k = step
                    .field("top_k")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(20)
                    .min(100) as usize;
                let mut req = QueryRequest::current(query, now).with_top_k(top_k);
                let eff_agent = step
                    .field("agent_id")
                    .and_then(JsonValue::as_str)
                    .map(str::to_string)
                    .or_else(|| active_agent.clone());
                if let Some(a) = eff_agent {
                    req = req.with_agent_id(&a);
                    active_agent = Some(a);
                }
                if let Some(p) = step.field("project").and_then(JsonValue::as_str) {
                    req = req.with_project_scope(p);
                }
                if let Some(f_str) = step.field("filter").and_then(JsonValue::as_str) {
                    let flt = MetadataFilter::parse_expr(f_str)?;
                    req = req.with_filter(flt);
                }
                if let Some(th) = step.field("score_threshold").and_then(JsonValue::as_f64) {
                    req = req.with_score_threshold(th);
                }
                let res = engine.search_cached(store, &req);
                working = res.ranked;
                if step_idx + 1 < steps.len() {
                    intermediate_bytes_avoided += estimate_working_payload_bytes(store, &working);
                }
                stage_trace.push(format!("search('{query}') -> {} hits", working.len()));
            }
            "filter" => {
                let before = working.len();
                if let Some(f_str) = step.field("filter").and_then(JsonValue::as_str) {
                    let flt = MetadataFilter::parse_expr(f_str)?;
                    working.retain(|s| store.node(s.node_id).is_some_and(|n| flt.matches(n)));
                }
                if let Some(min_s) = step.field("min_score").and_then(JsonValue::as_f64) {
                    working.retain(|s| s.score >= min_s);
                }
                if let Some(kinds_arr) = step.field("kinds").and_then(JsonValue::as_array) {
                    let allowed: Vec<NodeKind> = kinds_arr
                        .iter()
                        .filter_map(JsonValue::as_str)
                        .map(parse_kind)
                        .collect();
                    if !allowed.is_empty() {
                        working.retain(|s| allowed.contains(&s.kind));
                    }
                }
                if let Some(cap) = step.field("max_per_source").and_then(JsonValue::as_u64) {
                    let cap = cap as usize;
                    if cap > 0 {
                        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                        working.retain(|s| {
                            let src = store
                                .node(s.node_id)
                                .and_then(|n| n.source_loc.as_deref())
                                .map_or_else(
                                    || format!("node:{}", s.node_id.raw()),
                                    str::to_string,
                                );
                            let c = counts.entry(src).or_insert(0);
                            if *c < cap {
                                *c += 1;
                                true
                            } else {
                                false
                            }
                        });
                    }
                }
                if let Some(lim) = step.field("limit").and_then(JsonValue::as_u64) {
                    working.truncate(lim as usize);
                }
                if step_idx + 1 < steps.len() {
                    intermediate_bytes_avoided += estimate_working_payload_bytes(store, &working);
                }
                stage_trace.push(format!("filter -> {before} -> {} hits", working.len()));
            }
            "expand_neighbors" => {
                let max_add = step
                    .field("max_add")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(8)
                    .min(40) as usize;
                let seed_limit = step
                    .field("from_top")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(4) as usize;
                let mut seen: BTreeSet<NodeId> = working.iter().map(|s| s.node_id).collect();
                let mut added = Vec::new();
                for seed in working.iter().take(seed_limit) {
                    for &eid in store.incident_edges(seed.node_id) {
                        let Some(edge) = store.edge(eid) else {
                            continue;
                        };
                        for p in &edge.participants {
                            if seen.contains(&p.node) {
                                continue;
                            }
                            let Some(nb) = store.node(p.node) else {
                                continue;
                            };
                            if !nb.access.can_read(active_agent.as_deref())
                                || nb.is_expired_at(now)
                                || nb.is_forgotten_at(now)
                            {
                                continue;
                            }
                            seen.insert(p.node);
                            added.push(ScoredNode {
                                node_id: p.node,
                                kind: nb.kind,
                                score: (seed.score * 0.72).clamp(0.05, 0.95),
                                lexical_score: 0.0,
                                ppr_score: seed.score * 0.72,
                                actr_score: 0.5,
                                belief_score: nb.opinion.projected_probability(),
                                bandit_score: 1.0,
                                pitfall_warnings: Vec::new(),
                            });
                            if added.len() >= max_add {
                                break;
                            }
                        }
                        if added.len() >= max_add {
                            break;
                        }
                    }
                    if added.len() >= max_add {
                        break;
                    }
                }
                let n_added = added.len();
                working.extend(added);
                if step_idx + 1 < steps.len() {
                    intermediate_bytes_avoided += estimate_working_payload_bytes(store, &working);
                }
                stage_trace.push(format!(
                    "expand_neighbors -> +{n_added} ({} total)",
                    working.len()
                ));
            }
            "causal" => {
                let max_depth = step
                    .field("max_depth")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(3)
                    .min(6) as usize;
                let mut added_nodes = 0_usize;
                if let Some(root) = working.first().map(|s| s.node_id) {
                    let cfg = CausalChainConfig {
                        max_depth,
                        ..CausalChainConfig::default()
                    };
                    let rep = trace_causal_chains(store, root, None, &cfg);
                    let mut seen: BTreeSet<NodeId> = working.iter().map(|s| s.node_id).collect();
                    for chain in &rep.chains {
                        for hop in &chain.hops {
                            for &nid in &[hop.from, hop.to] {
                                if seen.contains(&nid) {
                                    continue;
                                }
                                if let Some(n) = store.node(nid)
                                    && n.access.can_read(active_agent.as_deref())
                                {
                                    seen.insert(nid);
                                    working.push(ScoredNode {
                                        node_id: nid,
                                        kind: n.kind,
                                        score: 0.65,
                                        lexical_score: 0.0,
                                        ppr_score: 0.65,
                                        actr_score: 0.5,
                                        belief_score: n.opinion.projected_probability(),
                                        bandit_score: 1.0,
                                        pitfall_warnings: Vec::new(),
                                    });
                                    added_nodes += 1;
                                }
                            }
                        }
                    }
                    stage_trace.push(format!(
                        "causal(root=#{}, depth={max_depth}) -> {} chains (+{added_nodes} nodes)",
                        root.raw(),
                        rep.chains.len()
                    ));
                } else {
                    stage_trace.push("causal -> skipped (empty working set)".to_string());
                }
                if step_idx + 1 < steps.len() {
                    intermediate_bytes_avoided += estimate_working_payload_bytes(store, &working);
                }
            }
            "pack" => {
                let budget = step
                    .field("budget")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(600) as usize;
                let mut pcfg = if step
                    .field("cache_aligned")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false)
                {
                    PackerConfig::with_budget_cache_aligned(budget)
                } else {
                    PackerConfig::with_budget(budget)
                };
                if step
                    .field("long_context_reorder")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false)
                {
                    pcfg.long_context_reorder = true;
                }
                let synthetic_res = RetrievalResult {
                    ranked: working.clone(),
                    conflict_alerts: Vec::new(),
                    confidence: working.first().map_or(0.0, |s| s.score),
                    abstained: working.is_empty(),
                };
                let pkt = pack_context_for_agent(
                    store,
                    &engine.lexical,
                    &synthetic_res,
                    pcfg,
                    active_agent.as_deref(),
                );
                stage_trace.push(format!(
                    "pack(budget={budget}t) -> {} entries ({}t)",
                    pkt.entries.len(),
                    pkt.total_tokens
                ));
                final_output = Some(pkt.rendered);
            }
            "project" => {
                let limit = step
                    .field("limit")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(10) as usize;
                let fields: Vec<String> = step
                    .field("fields")
                    .and_then(JsonValue::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(JsonValue::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .filter(|v: &Vec<String>| !v.is_empty())
                    .unwrap_or_else(|| {
                        vec![
                            "id".to_string(),
                            "title".to_string(),
                            "score".to_string(),
                            "digest".to_string(),
                        ]
                    });
                let rows: Vec<JsonValue> = working
                    .iter()
                    .take(limit)
                    .filter_map(|s| {
                        let node = store.node(s.node_id)?;
                        let mut cols: Vec<(&str, JsonValue)> = Vec::with_capacity(fields.len());
                        for f in &fields {
                            match f.as_str() {
                                "id" => {
                                    cols.push(("id", JsonValue::Number(s.node_id.raw() as f64)));
                                }
                                "title" => {
                                    cols.push(("title", JsonValue::String(node.title.clone())));
                                }
                                "kind" => {
                                    cols.push((
                                        "kind",
                                        JsonValue::String(format!("{:?}", node.kind)),
                                    ));
                                }
                                "score" => cols.push(("score", JsonValue::Number(s.score))),
                                "digest" => cols.push((
                                    "digest",
                                    JsonValue::String(node.content.digest.clone()),
                                )),
                                "source_loc" => cols.push((
                                    "source_loc",
                                    node.source_loc
                                        .clone()
                                        .map_or(JsonValue::Null, JsonValue::String),
                                )),
                                _ => {}
                            }
                        }
                        Some(JsonValue::object(cols))
                    })
                    .collect();
                let rendered = JsonValue::Array(rows).to_json_string();
                stage_trace.push(format!(
                    "project(limit={limit}, {} fields) -> {} bytes",
                    fields.len(),
                    rendered.len()
                ));
                final_output = Some(rendered);
            }
            other => {
                return Err(WikiError::InvalidInput(format!(
                    "unknown wiki_pipe op '{other}' (expected search|filter|expand_neighbors|causal|pack|project)"
                )));
            }
        }
    }

    let output_text = final_output.unwrap_or_else(|| {
        let rows: Vec<JsonValue> = working
            .iter()
            .take(10)
            .filter_map(|s| {
                let n = store.node(s.node_id)?;
                Some(JsonValue::object(vec![
                    ("id", JsonValue::Number(s.node_id.raw() as f64)),
                    ("title", JsonValue::String(n.title.clone())),
                    ("score", JsonValue::Number(s.score)),
                ]))
            })
            .collect();
        JsonValue::Array(rows).to_json_string()
    });
    let output_tokens = estimate_tokens(&output_text);
    let naive_tokens = output_tokens + (intermediate_bytes_avoided / 4);
    let token_savings_fraction = if naive_tokens == 0 {
        0.0
    } else {
        (1.0 - (output_tokens as f64 / naive_tokens as f64)).clamp(0.0, 1.0)
    };

    Ok(PipeExecutionReport {
        steps_executed: steps.len(),
        stage_trace,
        final_node_ids: working.iter().map(|s| s.node_id).collect(),
        output_text,
        intermediate_bytes_avoided,
        output_tokens,
        token_savings_fraction,
    })
}

fn estimate_working_payload_bytes(store: &HypergraphStore, hits: &[ScoredNode]) -> usize {
    hits.iter()
        .filter_map(|s| store.node(s.node_id))
        .map(|n| 120 + n.title.len() + n.content.digest.len() + n.content.full.len())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, EdgeKind, NodeDraft, Opinion, Participant, ParticipantRole};

    #[test]
    fn wiki_pipe_chains_search_filter_expand_and_project_in_one_call_saving_over_80_pct_tokens() {
        let mut store = HypergraphStore::new();
        let mut engine = RetrievalEngine::new(crate::retrieval::RetrievalWeights::default());
        let now = Timestamp::new(1_000);

        let mut root_id = NodeId(0);
        for i in 0..20 {
            let body = format!(
                "Runbook #{i}: postgres vacuum tuning details {}",
                "checkpoint_timeout shared_buffers wal_level ".repeat(35)
            );
            let id = store.insert_raw_node(
                NodeDraft::new(NodeKind::Fact, format!("Postgres Runbook {i}"), body, now)
                    .with_digest(format!("Postgres vacuum runbook #{i}")),
            );
            if i == 0 {
                root_id = id;
            }
        }
        let target_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Skill,
                "Emergency Autovacuum Recovery",
                "Run VACUUM FREEZE on bloated tables to prevent XID wraparound.",
                now,
            )
            .with_digest("VACUUM FREEZE recovery for XID wraparound"),
        );
        let _ = store.add_hyperedge(
            EdgeKind::CodeCalls,
            "mitigates_via",
            vec![
                Participant::new(root_id, ParticipantRole::Subject),
                Participant::new(target_id, ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::new(now, now),
        );

        let pipe_json = JsonValue::parse(
            r#"[
                {"op": "search", "query": "postgres vacuum tuning", "top_k": 20},
                {"op": "expand_neighbors", "from_top": 3, "max_add": 5},
                {"op": "filter", "kinds": ["skill"], "limit": 3},
                {"op": "project", "fields": ["id", "title", "digest"], "limit": 2}
            ]"#,
        )
        .expect("parse pipe");
        let steps = pipe_json.as_array().expect("steps");
        let rep = execute_wiki_pipeline(&store, &mut engine, steps, None, now).expect("run pipe");

        assert_eq!(rep.steps_executed, 4);
        assert!(rep.final_node_ids.contains(&target_id));
        assert!(rep.output_text.contains("Emergency Autovacuum Recovery"));
        assert!(
            rep.token_savings_fraction >= 0.80,
            "expected >=80% token savings vs multi-turn intermediate JSON, got {:.1}%",
            rep.token_savings_fraction * 100.0
        );
    }
}
