//! Stdio Model Context Protocol (MCP) JSON-RPC 2.0 server for AI agent harnesses
//! (Claude Code, Codex CLI, `OpenCode`, Hermes Agent, Oh My Pi, Mercury Agent, Prime Agent).

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::Result;
use crate::evolve::{
    DreamConfig, EpisodeFeedback, FileBackRequest, LintConfig, file_back_synthesis,
    record_episode_feedback, run_dream_cycle, run_structural_lint,
};
use crate::graph::{
    DEFAULT_COMPLEXITY_THRESHOLD, EpisodeOutcome, HypergraphStore, analyze_impact,
    analyze_topology, retain_node,
};
use crate::ingest::{SyncManifest, ingest_transcript_text, sync_directory};
use crate::io::compile_wiki::{WikiVerbosity, compile_wiki_tree};
use crate::io::json::JsonValue;
use crate::io::persistence::{parse_kind, parse_node_id, parse_trust, save_full_snapshot};
use crate::model::{ClaimKey, NodeDraft, Timestamp};
use crate::retrieval::{
    DeepResearchConfig, PackerConfig, QueryRequest, RetrievalEngine, run_deep_research,
};

/// Runs a line-delimited JSON-RPC 2.0 MCP server over `stdin`/`stdout`.
pub fn run_mcp_stdio(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    manifest: &mut SyncManifest,
    snapshot_path: Option<&Path>,
) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = JsonValue::parse(trimmed) else {
            let err = rpc_error(JsonValue::Null, -32700, "parse error");
            writeln!(out, "{}", err.to_json_string())?;
            out.flush()?;
            continue;
        };

        let id = req.field("id").cloned().unwrap_or(JsonValue::Null);
        let method = req
            .field("method")
            .and_then(JsonValue::as_str)
            .unwrap_or("");

        // Notifications without an id do not expect a response.
        if method.starts_with("notifications/") {
            continue;
        }

        let response = match method {
            "initialize" => rpc_result(
                id,
                JsonValue::object(vec![
                    (
                        "protocolVersion",
                        JsonValue::String("2024-11-05".to_string()),
                    ),
                    (
                        "capabilities",
                        JsonValue::object(vec![("tools", JsonValue::object(vec![]))]),
                    ),
                    (
                        "serverInfo",
                        JsonValue::object(vec![
                            ("name", JsonValue::String("agent-wiki-rs".to_string())),
                            ("version", JsonValue::String("0.0.3".to_string())),
                        ]),
                    ),
                ]),
            ),
            "tools/list" => rpc_result(id, tool_manifest()),
            "tools/call" => {
                let params = req.field("params");
                let tool = params
                    .and_then(|p| p.field("name"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let args = params.and_then(|p| p.field("arguments"));
                let resp = handle_tool_call(store, engine, manifest, snapshot_path, tool, args);
                rpc_result(id, resp)
            }
            _ => rpc_error(id, -32601, "method not found"),
        };

        writeln!(out, "{}", response.to_json_string())?;
        out.flush()?;
    }

    Ok(())
}

fn handle_tool_call(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    manifest: &mut SyncManifest,
    snapshot_path: Option<&Path>,
    tool: &str,
    args: Option<&JsonValue>,
) -> JsonValue {
    let now = current_timestamp();
    let result_text = match tool {
        "wiki_pack" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(1200) as usize;
            let tags = str_list(args.and_then(|a| a.field("tags")));
            let req = QueryRequest::current(query, now).with_tags(tags);
            let packet = engine.pack(store, &req, PackerConfig::with_budget(budget));
            packet.rendered
        }
        "wiki_search" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(8) as usize;
            let tags = str_list(args.and_then(|a| a.field("tags")));
            let req = QueryRequest::current(query, now)
                .with_tags(tags)
                .with_top_k(top_k);
            let res = engine.search(store, &req);
            let rows: Vec<JsonValue> = res
                .ranked
                .iter()
                .filter_map(|s| {
                    let node = store.node(s.node_id)?;
                    Some(JsonValue::object(vec![
                        ("id", JsonValue::String(s.node_id.to_string())),
                        ("kind", JsonValue::String(node.kind.as_str().to_string())),
                        ("title", JsonValue::String(node.title.clone())),
                        ("digest", JsonValue::String(node.content.digest.clone())),
                        ("score", JsonValue::Number(s.score)),
                        ("ppr", JsonValue::Number(s.ppr_score)),
                        ("bandit", JsonValue::Number(s.bandit_score)),
                    ]))
                })
                .collect();
            JsonValue::object(vec![
                ("confidence", JsonValue::Number(res.confidence)),
                ("abstained", JsonValue::Bool(res.abstained)),
                ("results", JsonValue::Array(rows)),
            ])
            .to_json_string()
        }
        "wiki_sync" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or(".");
            match sync_directory(store, manifest, dir, now) {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "synced dir='{}': scanned={}, synced={} (code={}, symbols={}), skipped={}, claims={}, edges={}, unresolved={}",
                        dir,
                        rep.files_scanned,
                        rep.files_synced,
                        rep.code_files_synced,
                        rep.symbols_extracted,
                        rep.files_skipped,
                        rep.claims_extracted,
                        rep.edges_wired,
                        rep.unresolved_links_recorded
                    )
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "wiki_ingest_transcript" => {
            let raw = args
                .and_then(|a| a.field("transcript"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            match ingest_transcript_text(store, raw, now) {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "ingested turns={}, claims={}, beliefs_updated={}, quarantined={}, edges={}",
                        rep.turns_processed,
                        rep.claims_extracted,
                        rep.beliefs_updated,
                        rep.claims_quarantined,
                        rep.hyperedges_wired
                    )
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "wiki_retain" => {
            let kind = parse_kind(
                args.and_then(|a| a.field("kind"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("fact"),
            );
            let title = args
                .and_then(|a| a.field("title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Untitled");
            let body = args
                .and_then(|a| a.field("body"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let trust = parse_trust(
                args.and_then(|a| a.field("trust"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("agent_observed"),
            );
            let mut draft = NodeDraft::new(kind, title, body, now)
                .with_trust(trust, 0.85)
                .with_tags(str_list(args.and_then(|a| a.field("tags"))))
                .with_triggers(str_list(args.and_then(|a| a.field("triggers"))));

            if let (Some(sub), Some(pred), Some(val)) = (
                args.and_then(|a| a.field("subject"))
                    .and_then(JsonValue::as_str),
                args.and_then(|a| a.field("predicate"))
                    .and_then(JsonValue::as_str),
                args.and_then(|a| a.field("value"))
                    .and_then(JsonValue::as_str),
            ) {
                let scope = args
                    .and_then(|a| a.field("scope"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("global");
                draft = draft.with_claim(ClaimKey::new(sub, pred, scope, val));
            }

            match retain_node(store, draft) {
                Ok(outcome) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "retained {} (action={:?}, superseded={:?}, conflict={})",
                        outcome.node_id,
                        outcome.action,
                        outcome.superseded_nodes,
                        outcome.conflict.is_some()
                    )
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "wiki_feedback" => {
            let outcome_str = args
                .and_then(|a| a.field("outcome"))
                .and_then(JsonValue::as_str)
                .unwrap_or("success");
            let outcome = match outcome_str {
                "failure" => EpisodeOutcome::Failure,
                "partial" => EpisodeOutcome::Partial,
                _ => EpisodeOutcome::Success,
            };
            let fb = EpisodeFeedback {
                timestamp: now,
                query: args
                    .and_then(|a| a.field("query"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                context_tags: str_list(args.and_then(|a| a.field("tags"))),
                retrieved_nodes: id_list(args.and_then(|a| a.field("retrieved_nodes"))),
                useful_nodes: id_list(args.and_then(|a| a.field("useful_nodes"))),
                action_sequence: str_list(args.and_then(|a| a.field("action_sequence"))),
                invoked_procedures: id_list(args.and_then(|a| a.field("invoked_procedures"))),
                outcome,
                efficiency: args
                    .and_then(|a| a.field("efficiency"))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.8),
                error_note: args
                    .and_then(|a| a.field("error_note"))
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
                failure_context_nodes: id_list(args.and_then(|a| a.field("failure_context_nodes"))),
            };
            match record_episode_feedback(store, fb) {
                Ok(sum) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "recorded {} (procedures={}, reinforced={}, edges={})",
                        sum.episode_id,
                        sum.procedures_updated,
                        sum.nodes_reinforced,
                        sum.edges_adjusted
                    )
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "wiki_reflect" => {
            let report = run_dream_cycle(store, now, DreamConfig::default());
            if let Some(p) = snapshot_path {
                let _ = save_full_snapshot(store, manifest, p);
            }
            format!(
                "dream complete: merged={} ({}t freed), archived_skills={}, communities={}, wiki_hubs={}, induced_workflows={}, conflicts={}",
                report.duplicates_merged,
                report.tokens_compacted,
                report.archived_procedures.len(),
                report.communities_detected,
                report.synthesized_wiki_pages.len(),
                report.induced_workflows.len(),
                report.unresolved_conflicts.len()
            )
        }
        "wiki_lint" => {
            let report = run_structural_lint(store, now, LintConfig::default());
            report.to_markdown(store)
        }
        "wiki_file_back" => {
            let title = args
                .and_then(|a| a.field("title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Filed Synthesis")
                .to_string();
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let synthesis = args
                .and_then(|a| a.field("synthesis"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let digest = args
                .and_then(|a| a.field("digest"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let req = FileBackRequest {
                title,
                query,
                digest,
                synthesis,
                cited_nodes: id_list(args.and_then(|a| a.field("cited_nodes"))),
                tags: str_list(args.and_then(|a| a.field("tags"))),
                timestamp: now,
            };
            match file_back_synthesis(store, req) {
                Ok(out) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "filed back {} grounded in {} evidence links",
                        out.wiki_node_id, out.evidence_links
                    )
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "wiki_research" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(900) as usize;
            let file_back = args
                .and_then(|a| a.field("file_back"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let tags = str_list(args.and_then(|a| a.field("tags")));
            let cfg = DeepResearchConfig {
                max_iterations: 3,
                token_budget: budget,
                file_back,
            };
            match run_deep_research(store, engine, query, &tags, now, cfg) {
                Ok(dossier) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    dossier.markdown
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "wiki_compile_wiki" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or("./wiki_compiled");
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("comprehensive");
            let verbosity = if mode.eq_ignore_ascii_case("concise") {
                WikiVerbosity::Concise
            } else {
                WikiVerbosity::Comprehensive
            };
            match compile_wiki_tree(store, dir, verbosity, now) {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "compiled {:?} wiki to '{}': pages={}, diagrams={}, health={}%",
                        verbosity,
                        dir,
                        rep.pages_written,
                        rep.diagrams_generated,
                        rep.lint_health_pct
                    )
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "wiki_inspect" => {
            let kinds: Vec<JsonValue> = store
                .kind_counts()
                .into_iter()
                .map(|(k, c)| {
                    JsonValue::object(vec![
                        ("kind", JsonValue::String(k.as_str().to_string())),
                        ("count", JsonValue::Number(c as f64)),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("nodes", JsonValue::Number(store.node_count() as f64)),
                ("edges", JsonValue::Number(store.edge_count() as f64)),
                ("episodes", JsonValue::Number(store.episodes().len() as f64)),
                ("breakdown", JsonValue::Array(kinds)),
            ])
            .to_json_string()
        }
        "wiki_topology" => {
            let topo = analyze_topology(store, DEFAULT_COMPLEXITY_THRESHOLD);
            let entries: Vec<JsonValue> = topo
                .entry_points
                .iter()
                .filter_map(|&id| store.node(id).map(|n| JsonValue::String(n.title.clone())))
                .collect();
            let subs: Vec<JsonValue> = topo
                .subsystems
                .iter()
                .map(|(k, v)| {
                    JsonValue::object(vec![
                        ("subsystem", JsonValue::String(k.clone())),
                        ("modules", JsonValue::Number(v.len() as f64)),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("modules", JsonValue::Number(topo.modules.len() as f64)),
                ("entry_points", JsonValue::Array(entries)),
                (
                    "leaf_primitives",
                    JsonValue::Number(topo.leaf_primitives.len() as f64),
                ),
                (
                    "dependency_cycles",
                    JsonValue::Number(topo.dependency_cycles.len() as f64),
                ),
                (
                    "high_complexity_modules",
                    JsonValue::Number(topo.high_complexity_modules.len() as f64),
                ),
                ("subsystems", JsonValue::Array(subs)),
            ])
            .to_json_string()
        }
        "wiki_impact" => {
            let mut targets = str_list(args.and_then(|a| a.field("targets")));
            if let Some(single) = args
                .and_then(|a| a.field("target"))
                .and_then(JsonValue::as_str)
            {
                targets.push(single.to_string());
            }
            let max_hops = args
                .and_then(|a| a.field("max_hops"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(6) as usize;
            let report = analyze_impact(store, &targets, max_hops);
            report.to_markdown(store)
        }
        _ => format!("unknown tool: {tool}"),
    };

    JsonValue::object(vec![(
        "content",
        JsonValue::Array(vec![JsonValue::object(vec![
            ("type", JsonValue::String("text".to_string())),
            ("text", JsonValue::String(result_text)),
        ])]),
    )])
}

fn tool_manifest() -> JsonValue {
    let tools = vec![
        tool_def(
            "wiki_pack",
            "Pack optimal L0/L1/L2 knowledge, skills, and workflows under a token budget using submodular CELF knapsack.",
        ),
        tool_def(
            "wiki_search",
            "Hybrid BM25+ / Hypergraph PPR / ACT-R / Bandit retrieval with explainable score decomposition.",
        ),
        tool_def(
            "wiki_retain",
            "Retain a fact, wiki page, entity, skill, or workflow with bi-temporal AGM belief revision and Subjective Logic.",
        ),
        tool_def(
            "wiki_feedback",
            "Record episode outcomes to update discounted skill bandits, ACT-R traces, Hebbian edges, and pitfalls.",
        ),
        tool_def(
            "wiki_reflect",
            "Run offline Dream consolidation: deduplicate via Subjective Logic, prune broken skills, detect communities, and induce MDL workflows.",
        ),
        tool_def(
            "wiki_inspect",
            "Inspect hypergraph counts, structure, and health.",
        ),
        tool_def(
            "wiki_sync",
            "Incrementally ingest Markdown (AGENTS.md, CLAUDE.md, SKILL.md, wiki/) and source code (.rs, .ts, .py, .go) with file:line symbols.",
        ),
        tool_def(
            "wiki_ingest_transcript",
            "Extract bi-temporal claims, entities, remedies, and pitfalls from raw multi-session transcript text.",
        ),
        tool_def(
            "wiki_lint",
            "Run the 7-check structural & architecture linter (orphans, broken links, gaps, cascading AGM staleness, conflicts, Tarjan SCC cycles, complexity hotspots).",
        ),
        tool_def(
            "wiki_file_back",
            "File a synthesized answer or research dossier back into the wiki grounded in Evidence hyperedges.",
        ),
        tool_def(
            "wiki_research",
            "Run 3-pass iterative hypergraph DeepResearch with file:line citations, Mermaid diagram, and optional compounding file_back.",
        ),
        tool_def(
            "wiki_compile_wiki",
            "Auto-compile a C4 + Bottom-Up Hierarchical wiki tree (1_OVERVIEW..6_DATABASE, 4_MODULES/, INDEX.md, GRAPH.md, log.md, LINT_REPORT.md).",
        ),
        tool_def(
            "wiki_topology",
            "Compute Tarjan SCC cycles, topological entry points, foundational leaves, and subsystem layers across indexed code modules.",
        ),
        tool_def(
            "wiki_impact",
            "Compute reverse-dependency blast radius (downstream code modules, callers, wiki syntheses, and SKILL.md procedures) for modified files or symbols.",
        ),
    ];
    JsonValue::object(vec![("tools", JsonValue::Array(tools))])
}

fn tool_def(name: &str, desc: &str) -> JsonValue {
    JsonValue::object(vec![
        ("name", JsonValue::String(name.to_string())),
        ("description", JsonValue::String(desc.to_string())),
        (
            "inputSchema",
            JsonValue::object(vec![("type", JsonValue::String("object".to_string()))]),
        ),
    ])
}

fn rpc_result(id: JsonValue, result: JsonValue) -> JsonValue {
    JsonValue::object(vec![
        ("jsonrpc", JsonValue::String("2.0".to_string())),
        ("id", id),
        ("result", result),
    ])
}

fn rpc_error(id: JsonValue, code: i64, msg: &str) -> JsonValue {
    JsonValue::object(vec![
        ("jsonrpc", JsonValue::String("2.0".to_string())),
        ("id", id),
        (
            "error",
            JsonValue::object(vec![
                ("code", JsonValue::Number(code as f64)),
                ("message", JsonValue::String(msg.to_string())),
            ]),
        ),
    ])
}

fn str_list(v: Option<&JsonValue>) -> Vec<String> {
    v.and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn id_list(v: Option<&JsonValue>) -> Vec<crate::model::NodeId> {
    v.and_then(JsonValue::as_array)
        .map(|arr| arr.iter().filter_map(parse_node_id).collect())
        .unwrap_or_default()
}

fn current_timestamp() -> Timestamp {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Timestamp(secs)
}
