//! Stdio Model Context Protocol (MCP) JSON-RPC 2.0 server for AI agent harnesses
//! (Claude Code, Codex CLI, `OpenCode`, Hermes Agent, Oh My Pi, Mercury Agent, Prime Agent).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Result, WikiError};
use crate::evolve::{
    AspectCriticSpec, AutoTuneConfig, CheckKind, DecisionDraft, DecisionOutcome,
    DispositionProfile, DreamConfig, DriftConfig, EpisodeFeedback, EvolutionEvalCase,
    EvolutionTarget, FileBackRequest, GepaConfig, GraphShapePolicy, InstinctConfig,
    JitRetrieveConfig, LifecycleConfig, LintConfig, MemSkillEvalCase, MemTaskScheduler, MindConfig,
    MultiTurnMessage, MultiTurnRole, MultiTurnSample, NudgeConfig, PlaybookDelta, PrivacyConfig,
    RagasEvalInput, ReferenceSession, RubricScale, ScheduledTaskKind, SchedulerConfig,
    SkillEvalCase, SkillFactoryConfig, SkillOptConfig, SleepCycleConfig,
    StaticDynamicProfileConfig, StudentTrialTrace, TaskPriority, TestsetGenConfig, ToolCallSpec,
    ToolCallTrace, TraceStep, TurnObservation, VerificationCheck, active_instincts_for_project,
    apply_pitfall_patch, apply_prospective_indexing, approve_pending_mutation, attach_drift_edges,
    attach_receipt_to_node, audit_forged_reasoning, auto_tune_corpus, build_static_dynamic_profile,
    check_answer_leakage, compile_mental_model, compile_source_into_wiki, curate_node_playbook,
    detect_doc_code_drift, draft_skill_from_reference, enforce_shield_quarantine,
    evaluate_agent_goal_accuracy, evaluate_aspect_critic, evaluate_ragas, evaluate_rubrics_score,
    evolve_instincts_to_skills, evolve_memory_policy, evolve_target_gepa,
    extract_reference_from_episode, extract_reference_from_jsonl, faithfulness_critic,
    file_back_synthesis, filter_self_validating_checks, find_first_divergence,
    generate_eval_testset, issue_execution_receipt, jit_retrieve_or_fallback, observe_instinct,
    optimize_skill_text, predict_next_turn, prefetch_and_pin_hot_block,
    read_or_refresh_mental_model, record_episode_feedback, refresh_stale_mental_models,
    reject_pending_mutation, review_turn_and_nudge, rollback_mutation, run_dream_cycle,
    run_memory_lifecycle, run_sleep_cycle, run_structural_lint, sanitize_for_memory,
    sanitize_node_draft, scan_store_security, screen_retrieved_with_mind,
    sync_static_dynamic_blocks, synthesize_domain_skill, verify_execution_receipt,
};
use crate::graph::{
    BusinessTerm, CausalChainConfig, CertificationStatus, CertifiedMetric, CoAccessConfig,
    DEFAULT_COMPLEXITY_THRESHOLD, DataPointDraft, EntityResolutionConfig, EpisodeOutcome,
    HypergraphStore, JoinWarning, MemAction, MemifyConfig, MergeStrategy, MotifPattern,
    StackGraphIndex, add_to_node_sets, analyze_impact, analyze_topology, chart_codebase_discovery,
    checkout_branch, cherry_pick_nodes, compute_dominators, condensation_and_cycle_breakers,
    delete_branch, derive_memory, diff_branches, drain_consolidation_queue,
    enqueue_consolidation_candidates, evaluate_datalog, extend_memory, find_motif_matches,
    find_spof, fork_branch, list_branches, list_node_sets, mem_upsert, memory_history,
    merge_branch, nodes_in_set, parse_datalog_rules, promote_co_accessed_edges,
    resolve_duplicate_entities, retain_data_point, retain_node, run_memify_enrichment,
    trace_causal_chains, why_connected,
};
use crate::ingest::{
    ChunkerConfig, CstKind, MarkItDown, MemReadConfig, MerkleFileLeaf, MerkleTree,
    SplitRecursivelyConfig, StreamInfo, SyncManifest, builtin_domain_templates,
    extract_modal_entities_from_markdown, extract_with_template, find_builtin_template,
    ingest_document_graph_rag, ingest_transcript_text, parse_ast_rules_yaml,
    parse_domain_templates_yaml, read_and_ingest_file, read_and_ingest_text,
    render_ast_matches_markdown, scan_directory_ast_rules, search_directory_ast_pattern,
    split_recursively, sync_directory,
};
use crate::io::agent_file::{
    AgentFileConfig, export_agent_file, import_agent_file, inspect_agent_file,
};
use crate::io::binary_store::{load_binary_snapshot, save_binary_snapshot};
use crate::io::compile_wiki::{WikiVerbosity, compile_wiki_tree};
use crate::io::crypto_log::{Ed25519Keypair, hash_to_hex, verify_inclusion_proof};
use crate::io::dox::resolve_dox_chain;
use crate::io::events::{MemoryEventBus, MemoryEventKind};
use crate::io::json::JsonValue;
use crate::io::local_models::{
    EmbeddingModelPreset, JuliaClient, JuliaQuestion, LocalModelEmbedder,
};
use crate::io::markdown_refactor::{
    SquashConfig, export_graph_dot, extract_section_to_file, inline_markdown_link,
    normalize_markdown_workspace, squash_node_graph,
};
use crate::io::memcube::{MemCubeExportConfig, export_memcube, inspect_memcube, mount_memcube};
use crate::io::memfs::{MemFsConfig, memfs_pull, memfs_push, render_memfs_system_prompt};
use crate::io::okf::{
    apply_okf_agent_edit_downgrade, attest_node_computation, audit_okf_trust, export_okf_bundle,
    export_okf_bundle_with_viz,
};
use crate::io::persistence::{parse_kind, parse_node_id, parse_trust, save_full_snapshot};
use crate::io::proxy::ProxyStats;
use crate::io::session_commit::{SessionTurnInput, commit_session, parse_session_transcript_text};
use crate::io::skill_packager::{SkillPackageConfig, SkillPackageTarget, package_agent_skills};
use crate::io::wal::{WalOp, append_wal_op, compact_wal_to_snapshot, inspect_wal};
use crate::io::watch::{WatchConfig, WatchState, watch_once};
use crate::model::node::estimate_tokens;
use crate::model::{
    AccessVisibility, AllenRelation, BlockEditOp, BlockVisibility, ClaimKey, CoreMemoryBlock,
    DEFAULT_BLOCK_CHAR_LIMIT, EdgeKind, EpisodeId, NodeDraft, Opinion, ResolutionTier, SourceTrust,
    TeamRole, Timestamp,
};
use crate::retrieval::{
    AlignContextConfig, CanvasNodeKind, CanvasStatus, CcrCache, CompressConfig, ConversationTurn,
    DeepResearchConfig, Embedder, ExactDistanceMetric, FacetField, FaqEntry, GraphRagConfig,
    GraphRagMode, LeannConfig, LeannCsrIndex, LeannSearchConfig, MemR3Config,
    MemoInterrogateConfig, MemorillaConfig, MetadataFilter, PackerConfig, PageIndexConfig,
    PageIndexForest, PageIndexTree, QueryRequest, RetrievalCriteria, RetrievalEngine, ScrollCursor,
    SearchRecipe, SessionContextWindow, SessionSearchConfig, StructuredExportSchema, TurboBitWidth,
    TurboQuantConfig, TurboQuantIndex, VfsSearchConfig, WorkingCanvas, XMemoryConfig,
    XMemoryHierarchy, XMemoryRetrieveConfig, align_and_compress_llm_request, auto_ask,
    auto_merge_parent_sections, build_timeline, classify_query_intent, compress_to_semantic_slots,
    compute_facets, drill_down_pyramid, equipped_nodes_for_agent, execute_rewoo_plan_parts,
    expand_sentence_windows, export_memo_reflection_qa, export_memorilla_corpus_jsonl,
    export_structured_json, group_hits_by, harvest_faqs_from_episodes, hydrate_nodes,
    local_dense_embed, memo_interrogate_parts, pack_context_dedup, plan_rewoo_for_query,
    render_highlighted_source_html, render_session_hits_markdown, rewrite_followup_query,
    run_deep_research, run_graph_rag_cached, run_memr3, run_planned_ask, run_rograg,
    scroll_search_page, synthesize_pseudo_hyde_expansion, verify_and_align_citations, vfs_cat,
    vfs_grep, vfs_ls, vfs_tree,
};

/// `CodeWiki v2.0`-inspired MCP file side-channel spillover: if `content` exceeds `max_inline_tokens`,
/// writes the full payload into `sessions_dir` and returns a compact L0/L1 executive summary + file pointer.
#[must_use]
pub fn maybe_spill_to_sidechannel(
    content: &str,
    slug: &str,
    max_inline_tokens: usize,
    sessions_dir: &Path,
    now: Timestamp,
) -> String {
    let est = estimate_tokens(content);
    if max_inline_tokens == 0 || est <= max_inline_tokens {
        return content.to_string();
    }
    let safe_slug: String = slug
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(36)
        .collect();
    let filename = format!("{}_{}.md", now.raw(), safe_slug.trim_matches('_'));
    let file_path = sessions_dir.join(filename);
    if fs::create_dir_all(sessions_dir).is_ok() && fs::write(&file_path, content).is_ok() {
        let preview_lines: Vec<&str> = content.lines().take(12).collect();
        return format!(
            "[MCP Side-Channel Spillover: full output ({est} tokens > {max_inline_tokens} inline budget) saved to `{}`]\n\n\
             ## Preview\n{}\n\n...\nRead `{}` selectively for complete details.",
            file_path.display(),
            preview_lines.join("\n"),
            file_path.display()
        );
    }
    content.to_string()
}

/// Resolves `raw_path` strictly inside `workspace_root`, rejecting null bytes, `..` traversal
/// escapes, and symlink escapes pointing outside the canonicalized workspace root.
pub fn resolve_confined_workspace_path(workspace_root: &Path, raw_path: &str) -> Result<PathBuf> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(WikiError::InvalidInput(
            "path must be non-empty and free of NUL bytes".to_string(),
        ));
    }
    let canon_root =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let candidate = {
        let p = Path::new(trimmed);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            canon_root.join(p)
        }
    };
    // Lexical normalization without following symlinks yet.
    let mut normalized = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    if !normalized.starts_with(&canon_root) {
        return Err(WikiError::InvalidInput(format!(
            "path `{trimmed}` escapes workspace root `{}`",
            canon_root.display()
        )));
    }
    // Canonicalize nearest existing ancestor to block symlink escapes!
    let mut probe = normalized.as_path();
    while !probe.exists() {
        if let Some(parent) = probe.parent() {
            probe = parent;
        } else {
            break;
        }
    }
    if probe.exists() {
        let canon_ancestor = fs::canonicalize(probe)?;
        if !canon_ancestor.starts_with(&canon_root) {
            return Err(WikiError::InvalidInput(format!(
                "path `{trimmed}` traverses symlink outside workspace root `{}`",
                canon_root.display()
            )));
        }
    }
    Ok(normalized)
}

fn mcp_workspace_root(snapshot_path: Option<&Path>) -> PathBuf {
    if let Ok(env_root) = std::env::var("AGENT_WIKI_WORKSPACE")
        && !env_root.trim().is_empty()
    {
        return PathBuf::from(env_root);
    }
    if let Some(snap) = snapshot_path
        && let Some(parent) = snap.parent()
    {
        if parent.file_name().is_some_and(|n| n == ".agent_wiki")
            && let Some(grand) = parent.parent()
            && !grand.as_os_str().is_empty()
        {
            return grand.to_path_buf();
        }
        if !parent.as_os_str().is_empty() {
            return parent.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Tool-surface profile controlling how many tools `tools/list` exposes to an AI agent harness.
///
/// Even in lean [`Self::Core`] (`12` tools, `~89%` fewer schema tokens) or [`Self::Dev`] (`24` tools),
/// every one of the full specialized tools remains discoverable and callable via **`wiki_dispatch`**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpToolProfile {
    /// Lean 12-tool core surface (`wiki_ask`, `wiki_pack`, `wiki_search`, `wiki_retain`,
    /// `wiki_feedback`, `wiki_sync`, `wiki_impact`, `wiki_research`, `wiki_lint`,
    /// `wiki_mental_model`, `wiki_julia_decide`, plus lazy `wiki_dispatch`).
    Core,
    /// Focused 24-tool engineering surface (`Core` + AST/StackGraph/Topology/Drift/Charts/Branch/SQL/Embed).
    Dev,
    /// Full 118-tool manifest exposing every specialized capability directly.
    #[default]
    Full,
}

impl McpToolProfile {
    /// Canonical lowercase profile slug.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Dev => "dev",
            Self::Full => "full",
        }
    }

    /// Parses a CLI or env profile string (`core`, `lean`, `dev`, `full`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "core" | "lean" | "minimal" => Self::Core,
            "dev" | "code" | "engineering" => Self::Dev,
            _ => Self::Full,
        }
    }

    /// Reads `AGENT_WIKI_MCP_PROFILE` from the environment (defaults to [`Self::Full`]).
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var("AGENT_WIKI_MCP_PROFILE")
            .ok()
            .as_deref()
            .map_or(Self::Full, Self::parse_str)
    }
}

const CORE_PROFILE_TOOLS: &[&str] = &[
    "wiki_ask",
    "wiki_pack",
    "wiki_search",
    "wiki_retain",
    "wiki_feedback",
    "wiki_sync",
    "wiki_impact",
    "wiki_research",
    "wiki_lint",
    "wiki_mental_model",
    "wiki_julia_decide",
    "wiki_dispatch",
];

const DEV_PROFILE_EXTRA_TOOLS: &[&str] = &[
    "wiki_ast_grep",
    "wiki_stack_graph",
    "wiki_topology",
    "wiki_drift",
    "wiki_chart",
    "wiki_chart_ask",
    "wiki_branch",
    "wiki_merge",
    "wiki_decision",
    "wiki_semantic_layer",
    "wiki_check_answerable",
    "wiki_embed_index",
];

/// Runs a line-delimited JSON-RPC 2.0 MCP server over `stdin`/`stdout` using `AGENT_WIKI_MCP_PROFILE`
/// (defaults to [`McpToolProfile::Full`] for full backward compatibility).
pub fn run_mcp_stdio(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    manifest: &mut SyncManifest,
    snapshot_path: Option<&Path>,
) -> Result<()> {
    run_mcp_stdio_with_profile(
        store,
        engine,
        manifest,
        snapshot_path,
        McpToolProfile::from_env(),
    )
}

/// Mutable per-session runtime state shared by stdio and Streamable HTTP MCP transports.
#[derive(Debug, Default)]
pub struct McpRuntimeState {
    /// Reversible Compression & Context Recovery cache.
    pub ccr: CcrCache,
    /// Reactive memory lifecycle event bus.
    pub events: MemoryEventBus,
    /// Latency-budgeted 4-priority background task scheduler.
    pub task_scheduler: MemTaskScheduler,
    /// Live proxy/alignment telemetry.
    pub proxy_stats: ProxyStats,
    /// Cross-turn deduplication windows keyed by session ID.
    pub dedup_windows: BTreeMap<String, SessionContextWindow>,
    /// Symbolic Mermaid working canvases keyed by session ID.
    pub working_canvases: BTreeMap<String, WorkingCanvas>,
}

/// Processes a single JSON-RPC 2.0 MCP message (`initialize`, `tools/*`, `resources/*`),
/// returning `None` for notifications that expect no reply.
#[allow(clippy::too_many_arguments)]
pub fn handle_mcp_jsonrpc(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    manifest: &mut SyncManifest,
    runtime: &mut McpRuntimeState,
    snapshot_path: Option<&Path>,
    profile: McpToolProfile,
    req: &JsonValue,
) -> Option<JsonValue> {
    let id = req.field("id").cloned().unwrap_or(JsonValue::Null);
    let method = req
        .field("method")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    // Notifications without an id do not expect a response.
    if method.starts_with("notifications/") {
        return None;
    }

    let response = match method {
        "initialize" => rpc_result(
            id,
            JsonValue::object(vec![
                (
                    "protocolVersion",
                    JsonValue::String("2025-03-26".to_string()),
                ),
                (
                    "capabilities",
                    JsonValue::object(vec![
                        ("tools", JsonValue::object(vec![])),
                        (
                            "resources",
                            JsonValue::object(vec![
                                ("subscribe", JsonValue::Bool(false)),
                                ("listChanged", JsonValue::Bool(false)),
                            ]),
                        ),
                    ]),
                ),
                (
                    "serverInfo",
                    JsonValue::object(vec![
                        ("name", JsonValue::String("agent-wiki-rs".to_string())),
                        (
                            "version",
                            JsonValue::String(env!("CARGO_PKG_VERSION").to_string()),
                        ),
                    ]),
                ),
            ]),
        ),
        "ping" => rpc_result(id, JsonValue::object(vec![])),
        "tools/list" => rpc_result(id, tool_manifest_for_profile(store, profile)),
        "resources/list" => rpc_result(id, list_mcp_resources(store)),
        "resources/templates/list" => rpc_result(id, list_mcp_resource_templates()),
        "resources/read" => {
            let uri = req
                .field("params")
                .and_then(|p| p.field("uri"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            match read_mcp_resource(store, uri) {
                Ok(val) => rpc_result(id, val),
                Err(msg) => rpc_error(id, -32602, &msg),
            }
        }
        "tools/call" => {
            let params = req.field("params");
            let tool = params
                .and_then(|p| p.field("name"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let args = params.and_then(|p| p.field("arguments"));
            let resp = handle_tool_call(
                store,
                engine,
                manifest,
                &mut runtime.ccr,
                &mut runtime.events,
                &mut runtime.task_scheduler,
                &mut runtime.proxy_stats,
                &mut runtime.dedup_windows,
                &mut runtime.working_canvases,
                snapshot_path,
                tool,
                args,
            );
            rpc_result(id, resp)
        }
        _ => rpc_error(id, -32601, "method not found"),
    };
    Some(response)
}

fn list_mcp_resources(store: &HypergraphStore) -> JsonValue {
    let mut resources = vec![
        JsonValue::object(vec![
            ("uri", JsonValue::String("wiki://core/blocks".to_string())),
            ("name", JsonValue::String("Core Memory Blocks".to_string())),
            (
                "description",
                JsonValue::String("Pinned Letta-style Core Memory Blocks.".to_string()),
            ),
            (
                "mimeType",
                JsonValue::String("application/json".to_string()),
            ),
        ]),
        JsonValue::object(vec![
            ("uri", JsonValue::String("wiki://user/profile".to_string())),
            (
                "name",
                JsonValue::String("Static & Dynamic Profile".to_string()),
            ),
            (
                "description",
                JsonValue::String(
                    "Supermemory dual static/dynamic user & repo profile.".to_string(),
                ),
            ),
            ("mimeType", JsonValue::String("text/markdown".to_string())),
        ]),
        JsonValue::object(vec![
            ("uri", JsonValue::String("wiki://mental-models".to_string())),
            (
                "name",
                JsonValue::String("Compiled Mental Models".to_string()),
            ),
            (
                "description",
                JsonValue::String("O(1) standing compiled mental models.".to_string()),
            ),
            (
                "mimeType",
                JsonValue::String("application/json".to_string()),
            ),
        ]),
        JsonValue::object(vec![
            ("uri", JsonValue::String("wiki://faqs".to_string())),
            (
                "name",
                JsonValue::String("Verified FAQ Registry".to_string()),
            ),
            (
                "description",
                JsonValue::String("Direct-hit verified Q&A entries.".to_string()),
            ),
            (
                "mimeType",
                JsonValue::String("application/json".to_string()),
            ),
        ]),
    ];
    for node in store.nodes().take(8) {
        if node.access.can_read(None) && node.status == crate::model::NodeStatus::Active {
            resources.push(JsonValue::object(vec![
                (
                    "uri",
                    JsonValue::String(format!("wiki://node/{}", node.id.raw())),
                ),
                ("name", JsonValue::String(node.title.clone())),
                (
                    "description",
                    JsonValue::String(node.content.digest.clone()),
                ),
                ("mimeType", JsonValue::String("text/markdown".to_string())),
            ]));
        }
    }
    JsonValue::object(vec![("resources", JsonValue::Array(resources))])
}

fn list_mcp_resource_templates() -> JsonValue {
    JsonValue::object(vec![(
        "resourceTemplates",
        JsonValue::Array(vec![
            JsonValue::object(vec![
                (
                    "uriTemplate",
                    JsonValue::String("wiki://node/{id}".to_string()),
                ),
                (
                    "name",
                    JsonValue::String("Knowledge Node by ID".to_string()),
                ),
                ("mimeType", JsonValue::String("text/markdown".to_string())),
            ]),
            JsonValue::object(vec![
                (
                    "uriTemplate",
                    JsonValue::String("wiki://vfs/{path}".to_string()),
                ),
                (
                    "name",
                    JsonValue::String("VFS Path Listing/Read".to_string()),
                ),
                ("mimeType", JsonValue::String("text/markdown".to_string())),
            ]),
        ]),
    )])
}

fn read_mcp_resource(store: &HypergraphStore, uri: &str) -> std::result::Result<JsonValue, String> {
    let now = current_timestamp();
    let (mime, text) = match uri {
        "wiki://core/blocks" => {
            let arr: Vec<JsonValue> = store
                .core_blocks()
                .values()
                .filter(|b| b.can_read(None))
                .map(|b| {
                    JsonValue::object(vec![
                        ("label", JsonValue::String(b.label.clone())),
                        ("version", JsonValue::Number(b.version as f64)),
                        ("pinned", JsonValue::Bool(b.pinned)),
                        ("value", JsonValue::String(b.value.clone())),
                    ])
                })
                .collect();
            ("application/json", JsonValue::Array(arr).to_json_string())
        }
        "wiki://user/profile" => {
            let prof =
                build_static_dynamic_profile(store, now, &StaticDynamicProfileConfig::default());
            ("text/markdown", prof.render_combined())
        }
        "wiki://mental-models" => (
            "application/json",
            store.mental_models().to_json().to_json_string(),
        ),
        "wiki://faqs" => ("application/json", store.faqs().to_json().to_json_string()),
        _ if uri.starts_with("wiki://node/") => {
            let raw_id = uri.trim_start_matches("wiki://node/");
            let nid = raw_id
                .parse::<u64>()
                .map(crate::model::NodeId)
                .map_err(|_| format!("invalid node resource URI '{uri}'"))?;
            let node = store
                .node(nid)
                .filter(|n| n.access.can_read(None))
                .ok_or_else(|| format!("node resource '{uri}' not found or private"))?;
            (
                "text/markdown",
                format!("# {}\n\n{}", node.title, node.content.full),
            )
        }
        _ if uri.starts_with("wiki://vfs/") => {
            let sub = format!("wiki://{}", uri.trim_start_matches("wiki://vfs/"));
            let out = vfs_cat(store, &sub, ResolutionTier::L1, None, now).unwrap_or_else(|_| {
                vfs_ls(store, &sub, None, now).map_or_default(|entries| {
                    entries
                        .into_iter()
                        .map(|e| e.uri)
                        .collect::<Vec<_>>()
                        .join("\n")
                })
            });
            ("text/markdown", out)
        }
        _ => return Err(format!("unknown resource URI '{uri}'")),
    };
    Ok(JsonValue::object(vec![(
        "contents",
        JsonValue::Array(vec![JsonValue::object(vec![
            ("uri", JsonValue::String(uri.to_string())),
            ("mimeType", JsonValue::String(mime.to_string())),
            ("text", JsonValue::String(text)),
        ])]),
    )]))
}

/// Runs a line-delimited JSON-RPC 2.0 MCP server over `stdin`/`stdout` with an explicit [`McpToolProfile`].
pub fn run_mcp_stdio_with_profile(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    manifest: &mut SyncManifest,
    snapshot_path: Option<&Path>,
    profile: McpToolProfile,
) -> Result<()> {
    // Auto-attach `SupersonicLabs/Julia-1` (`AGENT_WIKI_JULIA_URL`) and asymmetric `llama.cpp`
    // (`AGENT_WIKI_EMBED_URL`) sidecars when configured in the environment.
    if engine.julia_client.is_none()
        && let Some(jc) = JuliaClient::from_env()
    {
        engine.julia_client = Some(std::sync::Arc::new(jc));
    }
    if engine.remote_embedder.is_none()
        && let Some(emb) = LocalModelEmbedder::from_env()
    {
        let content_fp = store.active_content_fingerprint();
        let fp = emb.embedder_fingerprint();
        let mut cache_hit = false;
        if let Some(snap) = snapshot_path {
            let rq4_path = snap.with_extension("rq4");
            if rq4_path.exists()
                && let Ok((idx, cached_rev, cached_fp)) =
                    crate::retrieval::Rabitq4BitHnswIndex::load_rq4(&rq4_path)
                && cached_rev == content_fp
                && cached_fp == fp
                && !idx.is_empty()
            {
                engine.rabitq_index = idx;
                cache_hit = true;
            }
        }
        if !cache_hit {
            let active_items: Vec<(crate::model::NodeId, Option<String>, String)> = store
                .nodes()
                .filter(|n| n.status == crate::model::NodeStatus::Active)
                .map(|n| {
                    let title = (!n.title.contains("(t=")).then(|| n.title.clone());
                    (n.id, title, n.content.full.clone())
                })
                .collect();
            let batch_in: Vec<(Option<&str>, &str)> = active_items
                .iter()
                .map(|(_, t, b)| (t.as_deref(), b.as_str()))
                .collect();
            let vecs = emb.embed_documents_batch(&batch_in);
            let mut indexed = 0_usize;
            for ((nid, _, _), v_opt) in active_items.into_iter().zip(vecs) {
                if let Some(v) = v_opt {
                    engine.rabitq_index.upsert(nid, &v);
                    indexed += 1;
                }
            }
            if indexed > 0
                && let Some(snap) = snapshot_path
            {
                let _ = engine
                    .rabitq_index
                    .save_rq4(&snap.with_extension("rq4"), content_fp, fp);
            }
        }
        engine.remote_embedder = Some(std::sync::Arc::new(emb));
    }

    // Auto-attach local 4-bit `Model2Vec` (`AGENT_WIKI_M2V` or sibling `.agent_wiki/model.m2v4`)
    // plus persistent `.rq4` 4-bit `RaBitQ` HNSW cache if not already loaded!
    if engine.remote_embedder.is_none()
        && engine.local_embedder.is_none()
        && let Some(snap) = snapshot_path
        && let Some(model) = crate::AgentWiki::discover_local_model2vec(snap)
    {
        let rq4_path = snap.with_extension("rq4");
        let content_fp = store.active_content_fingerprint();
        let fp = crate::model2vec_fingerprint(&model);
        let mut cache_hit = false;
        if rq4_path.exists()
            && let Ok((idx, cached_rev, cached_fp)) =
                crate::retrieval::Rabitq4BitHnswIndex::load_rq4(&rq4_path)
            && cached_rev == content_fp
            && cached_fp == fp
            && idx.dim() == model.dim()
        {
            engine.rabitq_index = idx;
            cache_hit = true;
        }
        if !cache_hit {
            engine.rabitq_index.clear();
            for node in store.nodes() {
                if node.status != crate::model::NodeStatus::Active {
                    continue;
                }
                let text = if node.title.contains("(t=") {
                    node.content.full.clone()
                } else {
                    format!("{}\n{}", node.title, node.content.full)
                };
                if let Some(v) = crate::retrieval::Embedder::embed(&model, &text) {
                    engine.rabitq_index.upsert(node.id, &v);
                }
            }
            let _ = engine.rabitq_index.save_rq4(&rq4_path, content_fp, fp);
        }
        engine.local_embedder = Some(std::sync::Arc::new(model));
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut runtime = McpRuntimeState::default();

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
        if let Some(response) = handle_mcp_jsonrpc(
            store,
            engine,
            manifest,
            &mut runtime,
            snapshot_path,
            profile,
            &req,
        ) {
            writeln!(out, "{}", response.to_json_string())?;
            out.flush()?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_tool_call(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    manifest: &mut SyncManifest,
    ccr: &mut CcrCache,
    events: &mut MemoryEventBus,
    task_scheduler: &mut MemTaskScheduler,
    proxy_stats: &mut ProxyStats,
    dedup_windows: &mut BTreeMap<String, SessionContextWindow>,
    working_canvases: &mut BTreeMap<String, WorkingCanvas>,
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
            let cache_aligned = args
                .and_then(|a| a.field("cache_aligned"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let session_id = args
                .and_then(|a| a.field("session_id"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty());
            let dedup_turns = args
                .and_then(|a| a.field("dedup_turns"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(4) as usize;
            let tags = str_list(args.and_then(|a| a.field("tags")));
            let req = QueryRequest::current(query, now).with_tags(tags);
            let pcfg = if cache_aligned {
                PackerConfig::with_budget_cache_aligned(budget)
            } else {
                PackerConfig::with_budget(budget)
            };
            if let Some(sid) = session_id {
                let win = dedup_windows.entry(sid.to_string()).or_insert_with(|| {
                    SessionContextWindow::new(sid).with_dedup_turns(dedup_turns)
                });
                win.dedup_turns = dedup_turns;
                let res = engine.search(store, &req);
                let packet = pack_context_dedup(store, &engine.lexical, &res, pcfg, None, win);
                if packet.tokens_saved_by_dedup > 0 {
                    format!(
                        "<!-- dedup_saved={}t turn={} session={} -->\n{}",
                        packet.tokens_saved_by_dedup, win.current_turn, sid, packet.rendered
                    )
                } else {
                    packet.rendered
                }
            } else {
                let packet = engine.pack(store, &req, pcfg);
                packet.rendered
            }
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
            let mut req = QueryRequest::current(query, now)
                .with_tags(tags)
                .with_top_k(top_k);
            if let Some(flt_val) = args.and_then(|a| a.field("filter")) {
                let parsed_flt = flt_val.as_str().map_or_else(
                    || MetadataFilter::from_json(flt_val),
                    MetadataFilter::parse_expr,
                );
                if let Ok(flt) = parsed_flt {
                    req = req.with_filter(flt);
                }
            }
            if let Some(mps) = args
                .and_then(|a| a.field("max_per_source"))
                .and_then(JsonValue::as_u64)
            {
                req = req.with_max_per_source(mps as usize);
            }
            if let Some(proj) = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str)
            {
                req = req.with_project_scope(proj);
            }
            if let Some(pen) = args
                .and_then(|a| a.field("soft_project_penalty"))
                .and_then(JsonValue::as_f64)
            {
                req = req.with_soft_project_penalty(pen);
            }
            if let Some(agent) = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str)
            {
                req = req.with_agent_id(agent);
            }
            if args
                .and_then(|a| a.field("show_expired"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                req = req.with_show_expired(true);
            }
            if args
                .and_then(|a| a.field("show_forgotten"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                req = req.with_show_forgotten(true);
            }
            if let Some(st) = args
                .and_then(|a| a.field("score_threshold"))
                .and_then(JsonValue::as_f64)
            {
                req = req.with_score_threshold(st);
            }
            if let Some(crit_raw) = args
                .and_then(|a| a.field("criteria"))
                .and_then(JsonValue::as_str)
                && let Ok(crit) = RetrievalCriteria::parse_expr(crit_raw)
            {
                req = req.with_criteria(crit);
            }
            let res = engine.search_cached(store, &req);
            if res.ranked.len() >= 2 {
                let ids: Vec<crate::model::NodeId> =
                    res.ranked.iter().take(5).map(|s| s.node_id).collect();
                store.record_co_access_quiet(&ids);
            }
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
                        let _ = compact_wal_to_snapshot(store, manifest, p);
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

            if args
                .and_then(|a| a.field("immutable"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                draft = draft.with_immutable(true);
            }
            if let Some(cc) = args
                .and_then(|a| a.field("custom_category"))
                .and_then(JsonValue::as_str)
            {
                draft = draft.with_custom_category(cc);
            }
            let sanitize_flag = args
                .and_then(|a| a.field("sanitize"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let mut redactions = 0_usize;
            if sanitize_flag {
                let s = sanitize_node_draft(&mut draft, &PrivacyConfig::default());
                redactions = s.private_blocks_stripped + s.secrets_redacted;
            }

            let wal_draft = draft.clone();
            match retain_node(store, draft) {
                Ok(outcome) => {
                    if let Some(p) = snapshot_path {
                        let _ = append_wal_op(p, &WalOp::RetainNode(Box::new(wal_draft)));
                    }
                    format!(
                        "retained {} (action={:?}, superseded={:?}, conflict={}, redacted={})",
                        outcome.node_id,
                        outcome.action,
                        outcome.superseded_nodes,
                        outcome.conflict.is_some(),
                        redactions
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
            let wal_fb = fb.clone();
            match record_episode_feedback(store, fb) {
                Ok(sum) => {
                    if let Some(p) = snapshot_path {
                        let _ = append_wal_op(p, &WalOp::RecordFeedback(wal_fb));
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
                let _ = compact_wal_to_snapshot(store, manifest, p);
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
                        "filed back {} grounded in {} evidence links (faithfulness={:.2}, critic_quarantined={}, unsupported={})",
                        out.wiki_node_id,
                        out.evidence_links,
                        out.faithfulness_score,
                        out.critic_quarantined,
                        out.unsupported_claims.len()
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
            let max_inline = args
                .and_then(|a| a.field("max_inline_tokens"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(2400) as usize;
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
                    let sessions_dir = snapshot_path.and_then(Path::parent).map_or_else(
                        || PathBuf::from(".agent_wiki/sessions"),
                        |p| p.join("sessions"),
                    );
                    maybe_spill_to_sidechannel(
                        &dossier.markdown,
                        query,
                        max_inline,
                        &sessions_dir,
                        now,
                    )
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
        "wiki_shield" => {
            let quarantine = args
                .and_then(|a| a.field("quarantine"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let rep = if quarantine {
                let r = enforce_shield_quarantine(store, now);
                if let Some(p) = snapshot_path {
                    let _ = save_full_snapshot(store, manifest, p);
                }
                r
            } else {
                scan_store_security(store)
            };
            rep.to_markdown()
        }
        "wiki_instinct" => {
            let op = args
                .and_then(|a| a.field("op"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            let project = args
                .and_then(|a| a.field("project_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("global");
            match op {
                "observe" => {
                    let domain = args
                        .and_then(|a| a.field("domain"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("general");
                    let trigger = args
                        .and_then(|a| a.field("trigger"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let action = args
                        .and_then(|a| a.field("action"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let out = observe_instinct(
                        store,
                        project,
                        domain,
                        trigger,
                        action,
                        now,
                        InstinctConfig::default(),
                    );
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "instinct `{}` scope={} conf={:.2} promoted_global={}",
                        out.instinct_id,
                        out.scope.as_key(),
                        out.confidence,
                        out.promoted_to_global
                    )
                }
                "evolve" => {
                    let rep = evolve_instincts_to_skills(
                        store,
                        Some(project),
                        now,
                        InstinctConfig::default(),
                        false,
                    );
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "evolved {} skill(s) for domains {:?}",
                        rep.created_skills.len(),
                        rep.domains_evolved
                    )
                }
                _ => {
                    let list = active_instincts_for_project(store, Some(project));
                    let rows: Vec<JsonValue> = list
                        .into_iter()
                        .map(|i| {
                            JsonValue::object(vec![
                                ("id", JsonValue::String(i.id.clone())),
                                ("scope", JsonValue::String(i.scope.as_key())),
                                ("domain", JsonValue::String(i.domain.clone())),
                                ("trigger", JsonValue::String(i.trigger.clone())),
                                ("action", JsonValue::String(i.action.clone())),
                                ("confidence", JsonValue::Number(i.confidence)),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![("instincts", JsonValue::Array(rows))]).to_json_string()
                }
            }
        }
        "wiki_drift" => {
            let attach = args
                .and_then(|a| a.field("attach_edges"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let rep = detect_doc_code_drift(store, DriftConfig::default());
            let mut md = rep.to_markdown(store);
            if attach {
                let linked = attach_drift_edges(store, &rep, now);
                if let Some(p) = snapshot_path {
                    let _ = save_full_snapshot(store, manifest, p);
                }
                let _ = write!(md, "\nAttached {linked} DocDriftsFrom hyperedge(s).\n");
            }
            let sessions_dir = snapshot_path.and_then(Path::parent).map_or_else(
                || PathBuf::from(".agent_wiki/sessions"),
                |p| p.join("sessions"),
            );
            maybe_spill_to_sidechannel(&md, "wiki_drift", 1400, &sessions_dir, now)
        }
        "wiki_skill_opt" => {
            let sid = args
                .and_then(|a| a.field("skill_id"))
                .and_then(parse_node_id);
            let epochs = args
                .and_then(|a| a.field("epochs"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(3) as usize;
            let lr = args
                .and_then(|a| a.field("lr"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(3) as usize;
            let dry_run = args
                .and_then(|a| a.field("dry_run"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let prefs = str_list(args.and_then(|a| a.field("preferences")));
            match sid {
                Some(skill_id) => {
                    let query = store
                        .node(skill_id)
                        .map_or_else(|| "skill".to_string(), |n| n.title.clone());
                    let held_out = vec![SkillEvalCase::new("smoke_1", query, now)];
                    let cfg = SkillOptConfig {
                        epochs,
                        initial_lr_edits: lr,
                        preferences: prefs,
                        dry_run_stage_only: dry_run,
                        ..SkillOptConfig::default()
                    };
                    match optimize_skill_text(store, engine, skill_id, &held_out, &[], &cfg, now) {
                        Ok(rep) => {
                            if !dry_run && let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            format!(
                                "SkillOpt `{}` ({}): accepted={}, rejected={}, tabu_skipped={}, delta={:+.4}, p={:.4}\n\n{}",
                                rep.skill_title,
                                rep.skill_id,
                                rep.accepted_patches.len(),
                                rep.rejected_patches.len(),
                                rep.tabu_skipped,
                                rep.final_ab.bootstrap.mean_delta,
                                rep.final_ab.mcnemar.exact_one_sided_p,
                                rep.unified_diff
                            )
                        }
                        Err(err) => format!("wiki_skill_opt error: {err}"),
                    }
                }
                None => "wiki_skill_opt requires 'skill_id' (e.g. 'n5' or 5)".to_string(),
            }
        }
        "wiki_package_skills" => {
            let out_dir = args
                .and_then(|a| a.field("out_dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or("./agent_skills_pack");
            let project = args
                .and_then(|a| a.field("project"))
                .and_then(JsonValue::as_str)
                .unwrap_or("project");
            let target = args
                .and_then(|a| a.field("target"))
                .and_then(JsonValue::as_str)
                .and_then(SkillPackageTarget::parse)
                .unwrap_or(SkillPackageTarget::All);
            let cfg = SkillPackageConfig {
                project_name: project.to_string(),
                target,
                project_scope: Some(project.to_string()),
                ..SkillPackageConfig::default()
            };
            match package_agent_skills(store, out_dir, &cfg) {
                Ok(rep) => format!(
                    "Packaged {} files to `{out_dir}` (router={}, subskills={}, cursor_rules={}, llms_txt={})",
                    rep.files_written.len(),
                    rep.router.router_enabled,
                    rep.subskills_generated,
                    rep.cursor_rules_generated,
                    rep.llms_txt_emitted
                ),
                Err(err) => format!("wiki_package_skills error: {err}"),
            }
        }
        "wiki_compress" => {
            let content = args
                .and_then(|a| a.field("content"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let max_tokens = args
                .and_then(|a| a.field("max_tokens"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(350) as usize;
            let query_focus = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .map(ToString::to_string);
            let cfg = CompressConfig {
                target_max_tokens: max_tokens,
                query_focus,
                ..CompressConfig::default()
            };
            let out = ccr.compress(content, &cfg);
            let ccr_dir = snapshot_path
                .and_then(Path::parent)
                .map_or_else(|| PathBuf::from(".agent_wiki/ccr"), |p| p.join("ccr"));
            let _ = ccr.mirror_to_dir(&out.cache_key, &ccr_dir);
            format!(
                "[CCR key={} type={} raw={}t -> {}t ({:.1}% saved, {} anomalies)]\n{}",
                out.cache_key,
                out.content_type.as_str(),
                out.raw_tokens,
                out.compressed_tokens,
                out.savings_ratio * 100.0,
                out.anomalies_preserved,
                out.text
            )
        }
        "wiki_retrieve_cached" => {
            let key = args
                .and_then(|a| a.field("cache_key"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let filter = args
                .and_then(|a| a.field("filter"))
                .and_then(JsonValue::as_str);
            let start = args
                .and_then(|a| a.field("start_line"))
                .and_then(JsonValue::as_u64);
            let end = args
                .and_then(|a| a.field("end_line"))
                .and_then(JsonValue::as_u64);
            let range = match (start, end) {
                (Some(s), Some(e)) => Some((s as usize, e as usize)),
                _ => None,
            };
            let ccr_dir = snapshot_path
                .and_then(Path::parent)
                .map_or_else(|| PathBuf::from(".agent_wiki/ccr"), |p| p.join("ccr"));
            ccr.retrieve(key, filter, range, Some(&ccr_dir))
                .unwrap_or_else(|| format!("CCR cache miss for key `{key}`"))
        }
        "wiki_dox_resolve" => {
            let workspace = args
                .and_then(|a| a.field("workspace"))
                .and_then(JsonValue::as_str)
                .unwrap_or(".");
            let target = args
                .and_then(|a| a.field("target"))
                .and_then(JsonValue::as_str)
                .unwrap_or("AGENTS.md");
            match resolve_dox_chain(workspace, target) {
                Ok(res) => res.to_markdown(),
                Err(err) => format!("wiki_dox_resolve error: {err}"),
            }
        }
        "wiki_okf_export" => {
            let out_dir = args
                .and_then(|a| a.field("out_dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or("./okf_bundle");
            let name = args
                .and_then(|a| a.field("bundle_name"))
                .and_then(JsonValue::as_str)
                .unwrap_or("AgentWiki");
            match export_okf_bundle(store, out_dir, name, now) {
                Ok(rep) => format!(
                    "Exported OKF v0.3 bundle to `{out_dir}`: concepts={}, indexes={}, resource_uris={}, graph_links={}",
                    rep.concept_files_written,
                    rep.index_files_written,
                    rep.resource_uris_exported,
                    rep.graph_links_emitted
                ),
                Err(err) => format!("wiki_okf_export error: {err}"),
            }
        }
        "wiki_wal_compact" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("compact");
            if let Some(p) = snapshot_path {
                if action == "status" {
                    match inspect_wal(p) {
                        Ok(st) => format!(
                            "WAL status: snapshot={} ({}B), wal={} ({}B), pending_records={}, corrupted_lines={}",
                            st.snapshot_exists,
                            st.snapshot_bytes,
                            st.wal_exists,
                            st.wal_bytes,
                            st.pending_records,
                            st.corrupted_lines
                        ),
                        Err(err) => format!("wiki_wal_compact error: {err}"),
                    }
                } else {
                    match compact_wal_to_snapshot(store, manifest, p) {
                        Ok(rep) => format!(
                            "Compacted WAL: records={}, wal_bytes_freed={}, snapshot_bytes={}, nodes={}, edges={}",
                            rep.records_compacted,
                            rep.wal_bytes_freed,
                            rep.snapshot_bytes,
                            rep.nodes_total,
                            rep.edges_total
                        ),
                        Err(err) => format!("wiki_wal_compact error: {err}"),
                    }
                }
            } else {
                "wiki_wal_compact requires an active snapshot_path".to_string()
            }
        }
        "wiki_watch_tick" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or(".");
            let run_shield = args
                .and_then(|a| a.field("run_shield"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let run_drift = args
                .and_then(|a| a.field("run_drift"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let run_dox_verify = args
                .and_then(|a| a.field("run_dox_verify"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let mut state = WatchState::from_manifest(manifest);
            let cfg = WatchConfig {
                max_ticks: Some(1),
                run_shield,
                run_drift,
                run_dox_verify,
                persist_snapshot_path: snapshot_path.map(Path::to_path_buf),
                ..WatchConfig::default()
            };
            let mut tmp_wiki = crate::AgentWiki {
                store: std::mem::take(store),
                engine: std::mem::take(engine),
                sync_manifest: std::mem::take(manifest),
                ccr: std::mem::take(ccr),
                events: std::mem::take(events),
                task_scheduler: std::mem::take(task_scheduler),
                proxy_stats: std::mem::take(proxy_stats),
                working_canvases: BTreeMap::new(),
                tame_ledger: crate::evolve::TameTrustLedger::new(),
            };
            let res = watch_once(&mut tmp_wiki, dir, &mut state, &cfg, now);
            *store = tmp_wiki.store;
            *engine = tmp_wiki.engine;
            *manifest = tmp_wiki.sync_manifest;
            *ccr = tmp_wiki.ccr;
            *events = tmp_wiki.events;
            *task_scheduler = tmp_wiki.task_scheduler;
            *proxy_stats = tmp_wiki.proxy_stats;
            match res {
                Ok(rep) => rep.to_summary_line(),
                Err(err) => format!("wiki_watch_tick error: {err}"),
            }
        }
        "wiki_block_edit" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            let label = args
                .and_then(|a| a.field("label"))
                .and_then(JsonValue::as_str)
                .unwrap_or("persona");
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let exp_ver = args
                .and_then(|a| a.field("expected_version"))
                .and_then(JsonValue::as_u64);
            match action {
                "list" => {
                    let mut out = String::from("# Core Memory Blocks\n");
                    for b in store.core_blocks().values() {
                        if b.can_read(agent) {
                            let _ = writeln!(
                                out,
                                "- `{}` (v{}, pinned={}, {:?}, {}/{} chars): {}",
                                b.label,
                                b.version,
                                b.pinned,
                                b.visibility,
                                b.chars_used(),
                                b.limit_chars,
                                b.description
                            );
                        }
                    }
                    out
                }
                "get" => store
                    .block(label)
                    .filter(|b| b.can_read(agent))
                    .map_or_else(
                        || format!("block '{label}' not found or access denied"),
                        |b| {
                            format!(
                                "[{} v{} pinned={} {}/{} chars]\n{}",
                                b.label,
                                b.version,
                                b.pinned,
                                b.chars_used(),
                                b.limit_chars,
                                b.value
                            )
                        },
                    ),
                "create" => {
                    let desc = args
                        .and_then(|a| a.field("description"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let val = args
                        .and_then(|a| a.field("value"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let limit = args
                        .and_then(|a| a.field("limit_chars"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(DEFAULT_BLOCK_CHAR_LIMIT as u64)
                        as usize;
                    let vis = BlockVisibility::parse(
                        args.and_then(|a| a.field("visibility"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("public"),
                    );
                    let shared = str_list(args.and_then(|a| a.field("shared_agents")));
                    match CoreMemoryBlock::new(label, desc, val, limit, now) {
                        Ok(mut blk) => {
                            if let Some(a) = agent {
                                blk = blk.with_access(a, vis, shared);
                            }
                            let wal_blk = blk.clone();
                            store.upsert_block(blk);
                            if let Some(p) = snapshot_path {
                                let _ = append_wal_op(p, &WalOp::UpsertBlock(wal_blk));
                            }
                            format!("created block '{label}' (v1)")
                        }
                        Err(err) => format!("wiki_block_edit error: {err}"),
                    }
                }
                "append" | "replace" | "rethink" | "pin" | "unpin" => {
                    let op = match action {
                        "append" => BlockEditOp::Append {
                            text: args
                                .and_then(|a| a.field("text"))
                                .and_then(JsonValue::as_str)
                                .unwrap_or("")
                                .to_string(),
                        },
                        "replace" => BlockEditOp::Replace {
                            old_str: args
                                .and_then(|a| a.field("old_str"))
                                .and_then(JsonValue::as_str)
                                .unwrap_or("")
                                .to_string(),
                            new_str: args
                                .and_then(|a| a.field("new_str"))
                                .and_then(JsonValue::as_str)
                                .unwrap_or("")
                                .to_string(),
                        },
                        "pin" => BlockEditOp::SetPinned { pinned: true },
                        "unpin" => BlockEditOp::SetPinned { pinned: false },
                        _ => BlockEditOp::Rethink {
                            new_value: args
                                .and_then(|a| a.field("value"))
                                .and_then(JsonValue::as_str)
                                .unwrap_or("")
                                .to_string(),
                        },
                    };
                    match store.edit_block(label, op, agent, exp_ver, now) {
                        Ok(out) => {
                            if let Some(p) = snapshot_path
                                && let Some(blk) = store.block(&out.label)
                            {
                                let _ = append_wal_op(p, &WalOp::UpsertBlock(blk.clone()));
                            }
                            format!(
                                "updated block '{}' v{} -> v{} ({}/{} chars)",
                                out.label,
                                out.old_version,
                                out.new_version,
                                out.chars_used,
                                out.limit_chars
                            )
                        }
                        Err(err) => format!("wiki_block_edit error: {err}"),
                    }
                }
                other => format!("unknown wiki_block_edit action '{other}'"),
            }
        }
        "wiki_vfs" => {
            let op = args
                .and_then(|a| a.field("op"))
                .and_then(JsonValue::as_str)
                .unwrap_or("ls");
            let uri = args
                .and_then(|a| a.field("uri"))
                .and_then(JsonValue::as_str)
                .unwrap_or("wiki://");
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            match op {
                "ls" => match vfs_ls(store, uri, agent, now) {
                    Ok(entries) => {
                        let mut out = format!("# VFS `{uri}` ({} entries)\n", entries.len());
                        for e in entries {
                            let _ = writeln!(
                                out,
                                "- [{}] `{}` ({} children) — {}",
                                e.kind.as_str(),
                                e.uri,
                                e.child_count,
                                e.abstract_l0
                            );
                        }
                        out
                    }
                    Err(err) => format!("wiki_vfs error: {err}"),
                },
                "tree" => {
                    let depth = args
                        .and_then(|a| a.field("max_depth"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(3) as usize;
                    vfs_tree(store, uri, depth, agent, now)
                        .unwrap_or_else(|e| format!("wiki_vfs error: {e}"))
                }
                "cat" => {
                    let tier = match args
                        .and_then(|a| a.field("tier"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("l1")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "l0" => ResolutionTier::L0,
                        "l2" => ResolutionTier::L2,
                        _ => ResolutionTier::L1,
                    };
                    vfs_cat(store, uri, tier, agent, now)
                        .unwrap_or_else(|e| format!("wiki_vfs error: {e}"))
                }
                "grep" => {
                    let pat = args
                        .and_then(|a| a.field("pattern"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let hits = vfs_grep(store, uri, pat, agent, now);
                    let mut out = format!("# VFS Grep `{pat}` in `{uri}` ({} hits)\n", hits.len());
                    for h in hits.iter().take(20) {
                        let _ = writeln!(out, "- `{}`: {}", h.uri, h.snippet);
                    }
                    out
                }
                "find" => {
                    let q = args
                        .and_then(|a| a.field("query"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let beam = args
                        .and_then(|a| a.field("beam_width"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(3) as usize;
                    let top_k = args
                        .and_then(|a| a.field("top_k"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(6) as usize;
                    let res = engine.vfs_cache.search(
                        store,
                        q,
                        uri,
                        &VfsSearchConfig {
                            top_k,
                            beam_width: beam,
                            agent_id: agent.map(ToString::to_string),
                            now,
                            ..VfsSearchConfig::default()
                        },
                    );
                    let mut out = res.trajectory.to_markdown();
                    out.push_str("\n## Hits\n");
                    for h in &res.hits {
                        let _ = writeln!(out, "- `{}` ({:.3}) — {}", h.uri, h.score, h.digest);
                    }
                    out
                }
                other => format!("unknown wiki_vfs op '{other}' (use ls|tree|cat|grep|find)"),
            }
        }
        "wiki_ask" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(900) as usize;
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            let mut tmp_wiki = crate::AgentWiki {
                store: std::mem::take(store),
                engine: std::mem::take(engine),
                sync_manifest: std::mem::take(manifest),
                ccr: std::mem::take(ccr),
                events: std::mem::take(events),
                task_scheduler: std::mem::take(task_scheduler),
                proxy_stats: std::mem::take(proxy_stats),
                working_canvases: BTreeMap::new(),
                tame_ledger: crate::evolve::TameTrustLedger::new(),
            };
            let res = auto_ask(&mut tmp_wiki, query, agent, project, budget, now);
            *store = tmp_wiki.store;
            *engine = tmp_wiki.engine;
            *manifest = tmp_wiki.sync_manifest;
            *ccr = tmp_wiki.ccr;
            *events = tmp_wiki.events;
            *task_scheduler = tmp_wiki.task_scheduler;
            *proxy_stats = tmp_wiki.proxy_stats;
            match res {
                Ok(rep) => rep.rendered,
                Err(err) => format!("wiki_ask error: {err}"),
            }
        }
        "wiki_cube" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("inspect");
            let path = args
                .and_then(|a| a.field("path"))
                .and_then(JsonValue::as_str)
                .unwrap_or("cube.memcube.json");
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            match action {
                "export" => {
                    let cube_id = args
                        .and_then(|a| a.field("cube_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("exported_cube");
                    let vis = AccessVisibility::parse(
                        args.and_then(|a| a.field("visibility"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("public"),
                    );
                    let cfg = MemCubeExportConfig {
                        cube_id: cube_id.to_string(),
                        owner: agent.unwrap_or("system").to_string(),
                        visibility: vis,
                        allowed_agents: str_list(args.and_then(|a| a.field("allowed_agents")))
                            .into_iter()
                            .collect(),
                        filter_tag: args
                            .and_then(|a| a.field("tag"))
                            .and_then(JsonValue::as_str)
                            .map(ToString::to_string),
                        exporting_agent: agent.map(ToString::to_string),
                        now,
                        ..MemCubeExportConfig::default()
                    };
                    match export_memcube(store, &cfg, path) {
                        Ok(rep) => format!(
                            "Exported MemCube '{}' to `{}` (nodes={}, edges={}, blocks={}, checksum={})",
                            rep.metadata.cube_id,
                            rep.path.display(),
                            rep.metadata.node_count,
                            rep.metadata.edge_count,
                            rep.metadata.block_count,
                            rep.metadata.checksum
                        ),
                        Err(err) => format!("wiki_cube export error: {err}"),
                    }
                }
                "mount" => match mount_memcube(store, path, agent, now) {
                    Ok(rep) => {
                        if let Some(p) = snapshot_path {
                            let _ = compact_wal_to_snapshot(store, manifest, p);
                        }
                        format!(
                            "Mounted MemCube '{}': nodes_mounted={}, nodes_updated={}, nodes_unchanged={}, edges={}, blocks={}, ontology_types={}, security_blocked={}",
                            rep.cube_id,
                            rep.nodes_mounted,
                            rep.nodes_updated,
                            rep.nodes_unchanged,
                            rep.edges_mounted,
                            rep.blocks_mounted,
                            rep.ontology_types_merged,
                            rep.security_blocked
                        )
                    }
                    Err(err) => format!("wiki_cube mount error: {err}"),
                },
                "sweep_ttl" => {
                    let expired = store.sweep_expired(now);
                    if !expired.is_empty()
                        && let Some(p) = snapshot_path
                    {
                        let _ = compact_wal_to_snapshot(store, manifest, p);
                    }
                    format!("Swept {} expired TTL nodes", expired.len())
                }
                _ => match inspect_memcube(path) {
                    Ok(meta) => format!(
                        "MemCube '{}' [valid checksum={}] owner={} vis={:?} nodes={} edges={} blocks={}",
                        meta.cube_id,
                        meta.checksum,
                        meta.owner,
                        meta.visibility,
                        meta.node_count,
                        meta.edge_count,
                        meta.block_count
                    ),
                    Err(err) => format!("wiki_cube inspect error: {err}"),
                },
            }
        }
        "wiki_prefetch" => {
            let recent = id_list(args.and_then(|a| a.field("recent_nodes")));
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let pin = args
                .and_then(|a| a.field("pin_hot_block"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(5) as usize;
            let cfg = SchedulerConfig {
                top_k,
                ..SchedulerConfig::default()
            };
            if pin {
                match prefetch_and_pin_hot_block(store, &recent, agent, now, cfg, 1_200) {
                    Ok(plan) => plan.to_markdown(),
                    Err(err) => format!("wiki_prefetch error: {err}"),
                }
            } else {
                predict_next_turn(store, &recent, agent, now, cfg).to_markdown()
            }
        }
        "wiki_turn_review" => {
            let user_msg = args
                .and_then(|a| a.field("user_message"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let summary = args
                .and_then(|a| a.field("agent_summary"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let project = args
                .and_then(|a| a.field("project_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("global")
                .to_string();
            let outcome = match args
                .and_then(|a| a.field("outcome"))
                .and_then(JsonValue::as_str)
                .unwrap_or("success")
                .to_ascii_lowercase()
                .as_str()
            {
                "failure" => EpisodeOutcome::Failure,
                "partial" => EpisodeOutcome::Partial,
                _ => EpisodeOutcome::Success,
            };
            let require_approval = args
                .and_then(|a| a.field("write_approval"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let used_skills = id_list(args.and_then(|a| a.field("used_skills")));
            let mut tool_calls = Vec::new();
            if let Some(arr) = args
                .and_then(|a| a.field("tool_calls"))
                .and_then(JsonValue::as_array)
            {
                for tc in arr {
                    tool_calls.push(ToolCallTrace {
                        tool_name: tc
                            .field("tool")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("tool")
                            .to_string(),
                        args_summary: tc
                            .field("args")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("")
                            .to_string(),
                        succeeded: tc
                            .field("succeeded")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(true),
                        error_message: tc
                            .field("error")
                            .and_then(JsonValue::as_str)
                            .map(ToString::to_string),
                        tokens: tc.field("tokens").and_then(JsonValue::as_u64).unwrap_or(0)
                            as usize,
                    });
                }
            }
            let obs = TurnObservation {
                session_id: "mcp".to_string(),
                project_id: project,
                user_message: user_msg,
                agent_summary: summary,
                tool_calls,
                used_skills,
                outcome,
                timestamp: now,
            };
            match review_turn_and_nudge(
                store,
                &obs,
                NudgeConfig {
                    write_approval_required: require_approval,
                    ..NudgeConfig::default()
                },
            ) {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = compact_wal_to_snapshot(store, manifest, p);
                    }
                    format!(
                        "Turn review complete: nudges={}, auto_applied={}, pending={}, security_blocked={}",
                        rep.nudges.len(),
                        rep.auto_applied,
                        rep.queued_pending,
                        rep.security_blocked
                    )
                }
                Err(err) => format!("wiki_turn_review error: {err}"),
            }
        }
        "wiki_curate" => {
            let Some(nid) = args
                .and_then(|a| a.field("node_id"))
                .and_then(parse_node_id)
            else {
                return JsonValue::object(vec![(
                    "content",
                    JsonValue::Array(vec![JsonValue::object(vec![
                        ("type", JsonValue::String("text".to_string())),
                        (
                            "text",
                            JsonValue::String("wiki_curate error: missing node_id".to_string()),
                        ),
                    ])]),
                )]);
            };
            let op = args
                .and_then(|a| a.field("op"))
                .and_then(JsonValue::as_str)
                .unwrap_or("add_bullet");
            let section = args
                .and_then(|a| a.field("section"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Guidelines")
                .to_string();
            let text = args
                .and_then(|a| a.field("text"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let snippet = args
                .and_then(|a| a.field("snippet"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let protected = args
                .and_then(|a| a.field("protected"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let require_approval = args
                .and_then(|a| a.field("write_approval"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let delta = match op {
                "add_snippet" => PlaybookDelta::AddVerifiedSnippet {
                    title: text,
                    snippet,
                },
                "merge" => PlaybookDelta::MergeDuplicates,
                "prune_harmful" => PlaybookDelta::PruneHarmful {
                    min_harmful: 2,
                    max_utility_pct: 35,
                },
                _ => PlaybookDelta::AddBullet {
                    section,
                    text,
                    protected,
                },
            };
            match curate_node_playbook(
                store,
                nid,
                &[delta],
                "MCP ACE delta curation",
                Vec::new(),
                require_approval,
                now,
            ) {
                Ok((rep, mid)) => {
                    if let Some(p) = snapshot_path {
                        let _ = compact_wal_to_snapshot(store, manifest, p);
                    }
                    format!(
                        "ACE curated {nid}: added={}, snippets={}, reinforced={}, pruned={}, shields={}, blocked={}, mutation_id={:?}",
                        rep.bullets_added,
                        rep.snippets_added,
                        rep.bullets_reinforced,
                        rep.bullets_pruned,
                        rep.collapse_shields_triggered,
                        rep.security_blocked,
                        mid
                    )
                }
                Err(err) => format!("wiki_curate error: {err}"),
            }
        }
        "wiki_evolve" => {
            let target_str = args
                .and_then(|a| a.field("target"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let target = if let Some(t) = target_str.strip_prefix("tool:") {
                EvolutionTarget::ToolDescription(t.to_string())
            } else if let Some(b) = target_str.strip_prefix("block:") {
                EvolutionTarget::CoreBlock(b.to_string())
            } else if let Some(nid) = target_str
                .trim_start_matches("skill:")
                .trim_start_matches(['n', 'N'])
                .parse::<u64>()
                .ok()
                .map(crate::model::NodeId)
            {
                EvolutionTarget::SkillNode(nid)
            } else {
                return JsonValue::object(vec![(
                    "content",
                    JsonValue::Array(vec![JsonValue::object(vec![
                        ("type", JsonValue::String("text".to_string())),
                        (
                            "text",
                            JsonValue::String(
                                "wiki_evolve error: target must be skill:<id>, tool:<name>, or block:<label>"
                                    .to_string(),
                            ),
                        ),
                    ])]),
                )]);
            };
            let mut cases = Vec::new();
            if let Some(arr) = args
                .and_then(|a| a.field("cases"))
                .and_then(JsonValue::as_array)
            {
                for (idx, c) in arr.iter().enumerate() {
                    cases.push(EvolutionEvalCase::new(
                        c.field("id")
                            .and_then(JsonValue::as_str)
                            .map_or_else(|| format!("c{idx}"), ToString::to_string),
                        c.field("prompt")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("task"),
                        str_list(c.field("required")),
                        str_list(c.field("forbidden")),
                    ));
                }
            }
            let floors = str_list(args.and_then(|a| a.field("immutable_floors")));
            let require_approval = args
                .and_then(|a| a.field("write_approval"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            match evolve_target_gepa(
                store,
                target,
                &cases,
                &GepaConfig {
                    immutable_floors: floors,
                    write_approval_required: require_approval,
                    ..GepaConfig::default()
                },
                now,
            ) {
                Ok(rep) => {
                    if rep.promoted
                        && let Some(p) = snapshot_path
                    {
                        let _ = compact_wal_to_snapshot(store, manifest, p);
                    }
                    format!(
                        "GEPA evolution: {:.3} -> {:.3} | variants={} frontier={} crossovers={} goodhart_blocks={} promoted={} mutation_id={:?}",
                        rep.baseline_mean_score,
                        rep.final_mean_score,
                        rep.variants_explored,
                        rep.pareto_frontier_size,
                        rep.crossovers_attempted,
                        rep.goodhart_blocks,
                        rep.promoted,
                        rep.ledger_mutation_id
                    )
                }
                Err(err) => format!("wiki_evolve error: {err}"),
            }
        }
        "wiki_self_improve" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("sleep_cycle");
            let mid = args
                .and_then(|a| a.field("mutation_id"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            match action {
                "ledger" => store.evolution_ledger().to_markdown(20),
                "approve" => match approve_pending_mutation(store, mid, now) {
                    Ok(o) => {
                        if let Some(p) = snapshot_path {
                            let _ = compact_wal_to_snapshot(store, manifest, p);
                        }
                        format!(
                            "Approved mutation #{} on {}",
                            o.mutation_id,
                            o.target.as_canonical()
                        )
                    }
                    Err(e) => format!("approve error: {e}"),
                },
                "reject" => match reject_pending_mutation(store, mid, now) {
                    Ok(o) => {
                        if let Some(p) = snapshot_path {
                            let _ = compact_wal_to_snapshot(store, manifest, p);
                        }
                        format!("Rejected mutation #{}", o.mutation_id)
                    }
                    Err(e) => format!("reject error: {e}"),
                },
                "rollback" => match rollback_mutation(store, mid, now) {
                    Ok(o) => {
                        if let Some(p) = snapshot_path {
                            let _ = compact_wal_to_snapshot(store, manifest, p);
                        }
                        format!(
                            "Rolled back mutation #{} on {} (audit={:?})",
                            o.mutation_id,
                            o.target.as_canonical(),
                            o.audit_record_id
                        )
                    }
                    Err(e) => format!("rollback error: {e}"),
                },
                _ => {
                    let project = args
                        .and_then(|a| a.field("project_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("global")
                        .to_string();
                    let require_approval = args
                        .and_then(|a| a.field("write_approval"))
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    match run_sleep_cycle(
                        store,
                        now,
                        &SleepCycleConfig {
                            project_id: project,
                            write_approval_required: require_approval,
                            ..SleepCycleConfig::default()
                        },
                    ) {
                        Ok(rep) => {
                            if let Some(p) = snapshot_path {
                                let _ = compact_wal_to_snapshot(store, manifest, p);
                            }
                            format!(
                                "Sleep-Time Compute cycle complete: snippets={}, harmful_pruned={}, skills_evolved={}, dream_dups={}, hot_prefetched={}, ttl_swept={}, stale_archived={}, ledger_valid={} (total={})",
                                rep.cheatsheet_snippets_curated,
                                rep.harmful_bullets_pruned,
                                rep.skills_evolved_from_instincts,
                                rep.dream.duplicates_merged,
                                rep.hot_candidates_prewarmed,
                                rep.ttl_expired_swept,
                                rep.skill_lifecycle.archived_skills.len(),
                                rep.ledger_chain_valid,
                                rep.ledger_total_mutations
                            )
                        }
                        Err(e) => format!("wiki_self_improve error: {e}"),
                    }
                }
            }
        }
        "wiki_session_search" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(5) as usize;
            let only_success = args
                .and_then(|a| a.field("only_success"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let include_obs = args
                .and_then(|a| a.field("include_observations"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let obs_path = if include_obs {
                snapshot_path
                    .and_then(Path::parent)
                    .map(|p| p.join("observations.jsonl"))
                    .filter(|p| p.exists())
            } else {
                None
            };
            let cfg = SessionSearchConfig {
                top_k: top_k.max(1),
                only_success,
                observations_path: obs_path,
                now,
                ..SessionSearchConfig::default()
            };
            let hits = engine.session_cache.search(store, query, &cfg);
            render_session_hits_markdown(query, &hits)
        }
        "wiki_graph_rag" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .map_or(GraphRagMode::Auto, GraphRagMode::parse);
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(900) as usize;
            let budget_q = args
                .and_then(|a| a.field("relevance_budget_q"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(36) as usize;
            let agent_id = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str)
                .map(ToString::to_string);
            let project_scope = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str)
                .map(ToString::to_string);
            let res = run_graph_rag_cached(
                store,
                engine,
                query,
                now,
                &GraphRagConfig {
                    mode,
                    token_budget: budget.max(120),
                    relevance_budget_q: budget_q,
                    agent_id,
                    project_scope,
                    ..GraphRagConfig::default()
                },
            );
            if res.abstained {
                format!(
                    "abstained (confidence={:.2}): no grounded Graph+RAG evidence",
                    res.confidence
                )
            } else {
                res.rendered
            }
        }
        "wiki_memr3" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let max_rounds = args
                .and_then(|a| a.field("max_rounds"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(3) as usize;
            let agent_id = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str)
                .map(ToString::to_string);
            let project_scope = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str)
                .map(ToString::to_string);
            let res = run_memr3(
                engine,
                store,
                query,
                now,
                &MemR3Config {
                    max_rounds,
                    agent_id,
                    project_scope,
                    ..MemR3Config::default()
                },
            );
            res.rendered
        }
        "wiki_pageindex" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(4) as usize;
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(900) as usize;
            let (title, md) = if let Some(raw_md) = args
                .and_then(|a| a.field("markdown"))
                .and_then(JsonValue::as_str)
            {
                let t = args
                    .and_then(|a| a.field("title"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("document.md");
                (t.to_string(), raw_md.to_string())
            } else if let Some(path) = args
                .and_then(|a| a.field("path"))
                .and_then(JsonValue::as_str)
            {
                match fs::read_to_string(path) {
                    Ok(content) => (path.to_string(), content),
                    Err(e) => {
                        return JsonValue::object(vec![(
                            "content",
                            JsonValue::Array(vec![JsonValue::object(vec![
                                ("type", JsonValue::String("text".to_string())),
                                (
                                    "text",
                                    JsonValue::String(format!("failed to read {path}: {e}")),
                                ),
                            ])]),
                        )]);
                    }
                }
            } else {
                ("empty.md".to_string(), String::new())
            };
            let tree = PageIndexTree::from_markdown(title, &md);
            if query.trim().is_empty() {
                tree.render_toc()
            } else {
                tree.search(query, top_k, budget).rendered
            }
        }
        "wiki_resolve_entities" => {
            let rep = resolve_duplicate_entities(store, EntityResolutionConfig::default(), now);
            if rep.entities_merged > 0
                && let Some(p) = snapshot_path
            {
                let _ = compact_wal_to_snapshot(store, manifest, p);
            }
            let merges_json: Vec<JsonValue> = rep
                .merges
                .iter()
                .map(|m| {
                    JsonValue::object(vec![
                        ("merged_id", JsonValue::String(m.merged_id.to_string())),
                        ("merged_title", JsonValue::String(m.merged_title.clone())),
                        (
                            "canonical_id",
                            JsonValue::String(m.canonical_id.to_string()),
                        ),
                        (
                            "canonical_title",
                            JsonValue::String(m.canonical_title.clone()),
                        ),
                        ("reason", JsonValue::String(m.reason.to_string())),
                        ("similarity", JsonValue::Number(m.similarity)),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                (
                    "entities_scanned",
                    JsonValue::Number(rep.entities_scanned as f64),
                ),
                (
                    "entities_merged",
                    JsonValue::Number(rep.entities_merged as f64),
                ),
                (
                    "aliases_attached",
                    JsonValue::Number(rep.aliases_attached as f64),
                ),
                ("edges_rewired", JsonValue::Number(rep.edges_rewired as f64)),
                ("merges", JsonValue::Array(merges_json)),
            ])
            .to_json_string()
        }
        "wiki_auto_tune" => {
            let apply = args
                .and_then(|a| a.field("apply"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let rep = auto_tune_corpus(
                store,
                AutoTuneConfig {
                    apply_to_store: apply,
                    ..AutoTuneConfig::default()
                },
                now,
            );
            if apply && let Some(p) = snapshot_path {
                let _ = compact_wal_to_snapshot(store, manifest, p);
            }
            rep.markdown
        }
        "wiki_session_commit" => {
            let session_id = args
                .and_then(|a| a.field("session_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("mcp-session");
            let project_scope = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            let diff_out_path = args
                .and_then(|a| a.field("diff_out_path"))
                .and_then(JsonValue::as_str)
                .map(PathBuf::from);
            let turns: Vec<SessionTurnInput> = if let Some(arr) = args
                .and_then(|a| a.field("turns"))
                .and_then(JsonValue::as_array)
            {
                arr.iter()
                    .filter_map(|item| {
                        let role = item
                            .field("role")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("user");
                        let content = item
                            .field("content")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("")
                            .trim();
                        if content.is_empty() {
                            None
                        } else {
                            Some(SessionTurnInput::new(role, content))
                        }
                    })
                    .collect()
            } else {
                let raw = args
                    .and_then(|a| a.field("transcript"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                parse_session_transcript_text(raw, now)
            };
            match commit_session(
                store,
                session_id,
                project_scope,
                &turns,
                diff_out_path.as_deref(),
                now,
            ) {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = compact_wal_to_snapshot(store, manifest, p);
                    }
                    format!(
                        "{}\n## memory_diff.json\n```json\n{}\n```",
                        rep.working_memory_md, rep.memory_diff_json
                    )
                }
                Err(err) => format!("wiki_session_commit error: {err}"),
            }
        }
        "wiki_plan_ask" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(900) as usize;
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            let mut tmp_wiki = crate::AgentWiki {
                store: std::mem::take(store),
                engine: std::mem::take(engine),
                sync_manifest: std::mem::take(manifest),
                ccr: std::mem::take(ccr),
                events: std::mem::take(events),
                task_scheduler: std::mem::take(task_scheduler),
                proxy_stats: std::mem::take(proxy_stats),
                working_canvases: BTreeMap::new(),
                tame_ledger: crate::evolve::TameTrustLedger::new(),
            };
            let res = run_planned_ask(&mut tmp_wiki, query, agent, project, budget, now);
            *store = tmp_wiki.store;
            *engine = tmp_wiki.engine;
            *manifest = tmp_wiki.sync_manifest;
            *ccr = tmp_wiki.ccr;
            *events = tmp_wiki.events;
            *task_scheduler = tmp_wiki.task_scheduler;
            *proxy_stats = tmp_wiki.proxy_stats;
            match res {
                Ok(rep) => rep.rendered,
                Err(err) => format!("wiki_plan_ask error: {err}"),
            }
        }
        "wiki_generate_eval" => {
            let max_cases = args
                .and_then(|a| a.field("max_cases"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(16) as usize;
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(5) as usize;
            let as_json = args
                .and_then(|a| a.field("format"))
                .and_then(JsonValue::as_str)
                .is_some_and(|f| f.eq_ignore_ascii_case("json"));
            let testset = generate_eval_testset(
                store,
                now,
                TestsetGenConfig {
                    max_cases: max_cases.max(1),
                    top_k: top_k.max(1),
                    ..TestsetGenConfig::default()
                },
            );
            if as_json {
                testset.to_json_string(top_k)
            } else {
                format!(
                    "{}\n```json\n{}\n```",
                    testset.to_markdown(),
                    testset.to_json_string(top_k)
                )
            }
        }
        "wiki_critic" => {
            let response = args
                .and_then(|a| a.field("response"))
                .or_else(|| args.and_then(|a| a.field("text")))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let cited_ids = id_list(args.and_then(|a| a.field("cited_nodes")));
            let mut contexts = str_list(args.and_then(|a| a.field("contexts")));
            for cid in cited_ids {
                if let Some(node) = store.node(cid) {
                    contexts.push(format!(
                        "{}. {} {}",
                        node.title, node.content.digest, node.content.full
                    ));
                }
            }
            let rep = faithfulness_critic(
                response,
                &contexts,
                Some(store),
                engine.local_embedder.as_deref().map(|m| m as &dyn Embedder),
            );
            JsonValue::object(vec![
                ("score", JsonValue::Number(rep.score)),
                ("verdict", JsonValue::String(rep.verdict.to_string())),
                ("total_claims", JsonValue::Number(rep.total_claims as f64)),
                (
                    "supported_claims",
                    JsonValue::Number(rep.supported_claims as f64),
                ),
                (
                    "unsupported_claims",
                    JsonValue::Array(
                        rep.unsupported_claims
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "contradicted_claims",
                    JsonValue::Array(
                        rep.contradicted_claims
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
            ])
            .to_json_string()
        }
        "wiki_logic_query" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(900) as usize;
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            let mut tmp_wiki = crate::AgentWiki {
                store: std::mem::take(store),
                engine: std::mem::take(engine),
                sync_manifest: std::mem::take(manifest),
                ccr: std::mem::take(ccr),
                events: std::mem::take(events),
                task_scheduler: std::mem::take(task_scheduler),
                proxy_stats: std::mem::take(proxy_stats),
                working_canvases: BTreeMap::new(),
                tame_ledger: crate::evolve::TameTrustLedger::new(),
            };
            let res = run_rograg(&mut tmp_wiki, query, None, agent, project, budget, now);
            *store = tmp_wiki.store;
            *engine = tmp_wiki.engine;
            *manifest = tmp_wiki.sync_manifest;
            *ccr = tmp_wiki.ccr;
            *events = tmp_wiki.events;
            *task_scheduler = tmp_wiki.task_scheduler;
            *proxy_stats = tmp_wiki.proxy_stats;
            res.rendered
        }
        "wiki_eval_ragas" => {
            let response = args
                .and_then(|a| a.field("response"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let reference_answer = args
                .and_then(|a| a.field("reference_answer"))
                .and_then(JsonValue::as_str)
                .map(ToString::to_string);
            let retrieved_contexts = str_list(args.and_then(|a| a.field("retrieved_contexts")));
            let noisy_contexts = str_list(args.and_then(|a| a.field("noisy_contexts")));
            let retrieved_node_ids = id_list(args.and_then(|a| a.field("retrieved_node_ids")));
            let relevant_node_ids = id_list(args.and_then(|a| a.field("relevant_node_ids")))
                .into_iter()
                .collect();
            let conversation_turns = str_list(args.and_then(|a| a.field("conversation_turns")));
            let approved_topics = str_list(args.and_then(|a| a.field("approved_topics")));
            let strict_tool_order = args
                .and_then(|a| a.field("strict_tool_order"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let parse_calls = |v: Option<&JsonValue>| -> Vec<ToolCallSpec> {
                v.and_then(JsonValue::as_array).map_or_default(|arr| {
                    arr.iter()
                        .filter_map(|item| {
                            let name = item.field("name").and_then(JsonValue::as_str)?;
                            let mut spec = ToolCallSpec::new(name);
                            if let Some(JsonValue::Object(map)) = item.field("args") {
                                for (k, val) in map {
                                    let s = val
                                        .as_str()
                                        .map_or_else(|| val.to_json_string(), ToString::to_string);
                                    spec.args.insert(k.clone(), s);
                                }
                            }
                            Some(spec)
                        })
                        .collect()
                })
            };
            let input = RagasEvalInput {
                response,
                reference_answer,
                retrieved_contexts,
                noisy_contexts,
                retrieved_node_ids,
                relevant_node_ids,
                actual_tool_calls: parse_calls(args.and_then(|a| a.field("actual_tool_calls"))),
                reference_tool_calls: parse_calls(
                    args.and_then(|a| a.field("reference_tool_calls")),
                ),
                strict_tool_order,
                conversation_turns,
                approved_topics,
            };
            let rep = evaluate_ragas(
                &input,
                Some(store),
                engine.local_embedder.as_deref().map(|m| m as &dyn Embedder),
            );
            rep.to_markdown()
        }
        "wiki_convert" => {
            let path_opt = args
                .and_then(|a| a.field("path"))
                .and_then(JsonValue::as_str);
            let ingest = args
                .and_then(|a| a.field("ingest"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let tags = str_list(args.and_then(|a| a.field("tags")));
            let md_engine = MarkItDown::new();
            let conv_res = if let Some(p) = path_opt {
                md_engine.convert_path(Path::new(p))
            } else {
                let ext = args
                    .and_then(|a| a.field("extension"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("html");
                let raw_text = args
                    .and_then(|a| a.field("content"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                md_engine.convert_bytes(raw_text.as_bytes(), &StreamInfo::from_extension(ext))
            };
            match conv_res {
                Ok(doc) => {
                    if ingest {
                        let mut all_tags = tags;
                        all_tags.push(doc.format.clone());
                        match ingest_document_graph_rag(
                            store,
                            &doc.title,
                            &doc.markdown,
                            path_opt,
                            &all_tags,
                            None,
                            SourceTrust::CuratedWiki,
                            now,
                            ChunkerConfig::default(),
                        ) {
                            Ok(rep) => {
                                if let Some(p) = snapshot_path {
                                    let _ = compact_wal_to_snapshot(store, manifest, p);
                                }
                                format!(
                                    "Converted `{}` (`{}`) and ingested {} passages / {} entities:\n\n{}",
                                    doc.title,
                                    doc.format,
                                    rep.passage_ids.len(),
                                    rep.entity_ids.len(),
                                    doc.markdown
                                )
                            }
                            Err(err) => format!("wiki_convert ingest error: {err}"),
                        }
                    } else {
                        doc.markdown
                    }
                }
                Err(err) => format!("wiki_convert error: {err}"),
            }
        }
        "wiki_leann_search" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(8) as usize;
            let rebuild = args
                .and_then(|a| a.field("rebuild"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            if rebuild || engine.leann_index.is_empty() {
                engine.leann_index = LeannCsrIndex::build_from_store(
                    store,
                    engine.local_embedder.as_deref().map(|m| m as &dyn Embedder),
                    LeannConfig::default(),
                );
            }
            let filter = args.and_then(|a| a.field("filter")).and_then(|fv| {
                fv.as_str()
                    .map_or_else(|| MetadataFilter::from_json(fv), MetadataFilter::parse_expr)
                    .ok()
            });
            let emb = engine.local_embedder.clone();
            let (hits, sstats) = engine.leann_index.search_two_level(
                query,
                store,
                emb.as_deref().map(|m| m as &dyn Embedder),
                top_k.max(1),
                LeannSearchConfig::default(),
                |nid| {
                    filter
                        .as_ref()
                        .is_none_or(|f| store.node(nid).is_some_and(|n| f.matches(n)))
                },
            );
            let st = engine.leann_index.storage_stats();
            let rows: Vec<JsonValue> = hits
                .into_iter()
                .filter_map(|(nid, score)| {
                    let node = store.node(nid)?;
                    Some(JsonValue::object(vec![
                        ("id", JsonValue::String(nid.to_string())),
                        ("title", JsonValue::String(node.title.clone())),
                        ("kind", JsonValue::String(node.kind.as_str().to_string())),
                        ("score", JsonValue::Number(score)),
                    ]))
                })
                .collect();
            JsonValue::object(vec![
                (
                    "storage_reduction_ratio",
                    JsonValue::Number(st.storage_reduction_ratio),
                ),
                ("leann_bytes", JsonValue::Number(st.leann_bytes as f64)),
                ("aq_visited", JsonValue::Number(sstats.aq_visited as f64)),
                (
                    "eq_recomputed",
                    JsonValue::Number(sstats.eq_recomputed as f64),
                ),
                (
                    "recompute_fraction",
                    JsonValue::Number(sstats.recompute_fraction),
                ),
                ("results", JsonValue::Array(rows)),
            ])
            .to_json_string()
        }
        "wiki_filter_search" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(8) as usize;
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            let mut req = QueryRequest::current(query, now).with_top_k(top_k.max(1));
            if let Some(a) = agent {
                req = req.with_agent_id(a);
            }
            if let Some(p) = project {
                req = req.with_project_scope(p);
            }
            if let Some(flt_val) = args.and_then(|a| a.field("filter")) {
                let parsed = flt_val.as_str().map_or_else(
                    || MetadataFilter::from_json(flt_val),
                    MetadataFilter::parse_expr,
                );
                match parsed {
                    Ok(flt) => req = req.with_filter(flt),
                    Err(err) => {
                        return JsonValue::object(vec![(
                            "content",
                            JsonValue::Array(vec![JsonValue::object(vec![
                                ("type", JsonValue::String("text".to_string())),
                                (
                                    "text",
                                    JsonValue::String(format!("filter parse error: {err}")),
                                ),
                            ])]),
                        )]);
                    }
                }
            }
            if let Some(mps) = args
                .and_then(|a| a.field("max_per_source"))
                .and_then(JsonValue::as_u64)
            {
                req = req.with_max_per_source(mps as usize);
            }
            if let Some(proj) = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str)
            {
                req = req.with_project_scope(proj);
            }
            if let Some(pen) = args
                .and_then(|a| a.field("soft_project_penalty"))
                .and_then(JsonValue::as_f64)
            {
                req = req.with_soft_project_penalty(pen);
            }
            if let Some(agent) = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str)
            {
                req = req.with_agent_id(agent);
            }
            if args
                .and_then(|a| a.field("show_expired"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                req = req.with_show_expired(true);
            }
            if args
                .and_then(|a| a.field("show_forgotten"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                req = req.with_show_forgotten(true);
            }
            if let Some(st) = args
                .and_then(|a| a.field("score_threshold"))
                .and_then(JsonValue::as_f64)
            {
                req = req.with_score_threshold(st);
            }
            if let Some(crit_raw) = args
                .and_then(|a| a.field("criteria"))
                .and_then(JsonValue::as_str)
                && let Ok(crit) = RetrievalCriteria::parse_expr(crit_raw)
            {
                req = req.with_criteria(crit);
            }
            let res = engine.search_cached(store, &req);
            if res.ranked.len() >= 2 {
                let ids: Vec<crate::model::NodeId> =
                    res.ranked.iter().take(5).map(|s| s.node_id).collect();
                store.record_co_access_quiet(&ids);
            }
            let rows: Vec<JsonValue> = res
                .ranked
                .iter()
                .filter_map(|s| {
                    let n = store.node(s.node_id)?;
                    Some(JsonValue::object(vec![
                        ("id", JsonValue::String(s.node_id.to_string())),
                        ("title", JsonValue::String(n.title.clone())),
                        ("kind", JsonValue::String(n.kind.as_str().to_string())),
                        (
                            "source_loc",
                            n.source_loc
                                .as_ref()
                                .map_or(JsonValue::Null, |l| JsonValue::String(l.clone())),
                        ),
                        ("score", JsonValue::Number(s.score)),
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
        "wiki_merkle_diff" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or(".");
            let prev_leaves: BTreeMap<String, MerkleFileLeaf> = manifest
                .entries
                .iter()
                .map(|(rel, &(hash, _))| {
                    (
                        rel.clone(),
                        MerkleFileLeaf {
                            rel_path: rel.clone(),
                            len: 0,
                            modified_secs: 0,
                            modified_nanos: 0,
                            content_hash: hash,
                        },
                    )
                })
                .collect();
            let prev_tree = MerkleTree::from_leaves(prev_leaves, 0);
            match MerkleTree::build_from_dir(dir, None) {
                Ok(curr) => {
                    let diff = prev_tree.diff(&curr);
                    JsonValue::object(vec![
                        (
                            "root_hash",
                            JsonValue::String(format!("{:016x}", curr.root_hash)),
                        ),
                        ("total_files", JsonValue::Number(curr.files.len() as f64)),
                        ("total_dirs", JsonValue::Number(curr.dirs.len() as f64)),
                        ("root_unchanged", JsonValue::Bool(diff.root_unchanged)),
                        (
                            "unchanged_dirs_skipped",
                            JsonValue::Number(diff.unchanged_dirs_skipped as f64),
                        ),
                        (
                            "added",
                            JsonValue::Array(
                                diff.added.into_iter().map(JsonValue::String).collect(),
                            ),
                        ),
                        (
                            "modified",
                            JsonValue::Array(
                                diff.modified.into_iter().map(JsonValue::String).collect(),
                            ),
                        ),
                        (
                            "deleted",
                            JsonValue::Array(
                                diff.deleted.into_iter().map(JsonValue::String).collect(),
                            ),
                        ),
                    ])
                    .to_json_string()
                }
                Err(err) => format!("wiki_merkle_diff error: {err}"),
            }
        }
        "wiki_turboquant_search" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_f64)
                .map_or(8, |v| (v as usize).clamp(1, 50));
            let bits = args
                .and_then(|a| a.field("bits"))
                .and_then(JsonValue::as_f64)
                .map_or(4, |v| v as u8);
            let bw = TurboBitWidth::from_u8(bits).unwrap_or(TurboBitWidth::Bits4);
            let flt_opt = args.and_then(|a| a.field("filter")).and_then(|v| {
                v.as_str().map_or_else(
                    || MetadataFilter::from_json(v).ok(),
                    |s| MetadataFilter::parse_expr(s).ok(),
                )
            });
            let embedder: Option<&dyn Embedder> =
                engine.local_embedder.as_deref().map(|m| m as &dyn Embedder);
            if engine.turboquant_index.is_empty()
                || engine.turboquant_index.stats().bits != bw.bits()
            {
                engine.turboquant_index = TurboQuantIndex::build_from_store(
                    store,
                    embedder,
                    128,
                    TurboQuantConfig {
                        bit_width: bw,
                        ..TurboQuantConfig::default()
                    },
                );
            }
            let st = engine.turboquant_index.stats();
            let hits =
                engine
                    .turboquant_index
                    .search_text_filtered(query, embedder, top_k, |nid| {
                        flt_opt
                            .as_ref()
                            .is_none_or(|flt| store.node(nid).is_some_and(|n| flt.matches(n)))
                    });
            let rows: Vec<JsonValue> = hits
                .into_iter()
                .filter_map(|(nid, score)| {
                    let n = store.node(nid)?;
                    Some(JsonValue::object(vec![
                        ("id", JsonValue::String(nid.to_string())),
                        ("title", JsonValue::String(n.title.clone())),
                        ("kind", JsonValue::String(n.kind.as_str().to_string())),
                        ("score", JsonValue::Number(f64::from(score))),
                    ]))
                })
                .collect();
            JsonValue::object(vec![
                ("bits", JsonValue::Number(f64::from(st.bits))),
                ("qjl_enabled", JsonValue::Bool(st.qjl_enabled)),
                ("compression_ratio", JsonValue::Number(st.compression_ratio)),
                ("results", JsonValue::Array(rows)),
            ])
            .to_json_string()
        }
        "wiki_spof" => {
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("all");
            let spof = find_spof(store, &[]);
            let topo = analyze_topology(store, DEFAULT_COMPLEXITY_THRESHOLD);
            let dom = compute_dominators(store, &topo.entry_points, &[]);
            let cond = condensation_and_cycle_breakers(store, &[]);
            match mode {
                "dominators" => dom.rendered,
                "condensation" => cond.rendered,
                "spof" => spof.rendered,
                _ => format!("{}\n{}\n{}", spof.rendered, dom.rendered, cond.rendered),
            }
        }
        "wiki_why_connected" => {
            let src = args.and_then(|a| a.field("source")).and_then(parse_node_id);
            let dst = args.and_then(|a| a.field("target")).and_then(parse_node_id);
            let directed = args
                .and_then(|a| a.field("directed"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            match (src, dst) {
                (Some(s), Some(t)) => why_connected(store, s, t, directed, &[]).rendered,
                _ => {
                    "wiki_why_connected requires valid `source` and `target` node IDs (e.g. \"n1\")"
                        .to_string()
                }
            }
        }
        "wiki_motif_search" => {
            let pat_str = args
                .and_then(|a| a.field("pattern"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let limit = args
                .and_then(|a| a.field("max_matches"))
                .and_then(JsonValue::as_f64)
                .map_or(20, |v| (v as usize).clamp(1, 200));
            match MotifPattern::parse_dsl(pat_str) {
                Ok(pat) => find_motif_matches(store, &pat, limit).rendered,
                Err(err) => format!("wiki_motif_search parse error: {err}"),
            }
        }
        "wiki_ast_grep" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or(".");
            let limit = args
                .and_then(|a| a.field("max_matches"))
                .and_then(JsonValue::as_f64)
                .map_or(40, |v| (v as usize).clamp(1, 200));
            if let Some(yaml) = args
                .and_then(|a| a.field("yaml_rules"))
                .and_then(JsonValue::as_str)
            {
                match parse_ast_rules_yaml(yaml)
                    .and_then(|rules| scan_directory_ast_rules(dir, &rules, limit))
                {
                    Ok(hits) => render_ast_matches_markdown(&hits),
                    Err(err) => format!("wiki_ast_grep error: {err}"),
                }
            } else {
                let pat = args
                    .and_then(|a| a.field("pattern"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let inside = args
                    .and_then(|a| a.field("inside_kind"))
                    .and_then(JsonValue::as_str)
                    .and_then(CstKind::parse_str);
                let ext = args
                    .and_then(|a| a.field("ext"))
                    .and_then(JsonValue::as_str);
                match search_directory_ast_pattern(dir, pat, inside, ext, limit) {
                    Ok(hits) => render_ast_matches_markdown(&hits),
                    Err(err) => format!("wiki_ast_grep error: {err}"),
                }
            }
        }
        "wiki_stack_graph" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or(".");
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("goto");
            let symbol = args
                .and_then(|a| a.field("symbol"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let file = args
                .and_then(|a| a.field("file"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let mut sg = StackGraphIndex::new();
            match sg.index_directory(dir) {
                Ok(_) => {
                    if action == "refs" {
                        let refs = sg.find_references(symbol);
                        StackGraphIndex::render_refs_markdown(symbol, &refs)
                    } else {
                        let defs = sg.goto_definition(file, symbol);
                        StackGraphIndex::render_goto_markdown(file, symbol, &defs)
                    }
                }
                Err(err) => format!("wiki_stack_graph error: {err}"),
            }
        }
        "wiki_certify" => {
            let Some(nid) = args
                .and_then(|a| a.field("node_id"))
                .and_then(parse_node_id)
            else {
                return JsonValue::object(vec![(
                    "content",
                    JsonValue::Array(vec![JsonValue::object(vec![
                        ("type", JsonValue::String("text".to_string())),
                        (
                            "text",
                            JsonValue::String(
                                "wiki_certify requires `node_id` (e.g. \"n1\")".to_string(),
                            ),
                        ),
                    ])]),
                )]);
            };
            let logical_id = args
                .and_then(|a| a.field("logical_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("skill.default");
            let reviewer = args
                .and_then(|a| a.field("reviewer"))
                .and_then(JsonValue::as_str);
            let key = args
                .and_then(|a| a.field("signing_key"))
                .and_then(JsonValue::as_str)
                .unwrap_or("agent-wiki-default-signing-key");
            let require_human = args
                .and_then(|a| a.field("require_human_signoff"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(reviewer.is_some());
            let use_ed25519 = args
                .and_then(|a| a.field("ed25519"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let policy = GraphShapePolicy {
                require_human_signoff: require_human,
                ..GraphShapePolicy::default()
            };
            let mut gov = std::mem::take(store.governance_mut());
            let cert_res = if use_ed25519 {
                let kp = Ed25519Keypair::from_passphrase(key.as_bytes());
                gov.publish_and_certify_ed25519(store, nid, logical_id, &policy, &kp, reviewer, now)
            } else {
                gov.publish_and_certify(
                    store,
                    nid,
                    logical_id,
                    &policy,
                    key.as_bytes(),
                    reviewer,
                    now,
                )
            };
            store.set_governance(gov);
            match cert_res {
                Ok(env) => {
                    if let Some(p) = snapshot_path {
                        let _ = append_wal_op(
                            p,
                            &WalOp::SyncGovernance(Box::new(store.governance().clone())),
                        );
                    }
                    JsonValue::object(vec![
                        ("logical_id", JsonValue::String(env.logical_id)),
                        ("version", JsonValue::Number(f64::from(env.version))),
                        ("node_id", JsonValue::String(env.node_id.to_string())),
                        ("state", JsonValue::String(env.state.as_str().to_string())),
                        ("content_sha256", JsonValue::String(env.content_sha256)),
                        ("signature_hex", JsonValue::String(env.signature_hex)),
                        (
                            "ed25519_public_key_hex",
                            env.ed25519_public_key_hex
                                .map_or(JsonValue::Null, JsonValue::String),
                        ),
                        (
                            "ed25519_signature_hex",
                            env.ed25519_signature_hex
                                .map_or(JsonValue::Null, JsonValue::String),
                        ),
                        (
                            "leaf_index",
                            JsonValue::Number(env.transparency_leaf_index as f64),
                        ),
                        (
                            "checkpoint_root_hex",
                            JsonValue::String(env.checkpoint_root_hex),
                        ),
                        (
                            "prov_entity_uri",
                            JsonValue::String(env.prov_bundle.entity_uri),
                        ),
                    ])
                    .to_json_string()
                }
                Err(err) => format!("wiki_certify error: {err}"),
            }
        }
        "wiki_verify_cert" => {
            let logical_id = args
                .and_then(|a| a.field("logical_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            if logical_id.is_empty() {
                "wiki_verify_cert requires `logical_id`".to_string()
            } else if let Some(env) = store.governance().latest_publication(logical_id).cloned() {
                let pubkey = args
                    .and_then(|a| a.field("public_key_hex"))
                    .and_then(JsonValue::as_str);
                let rep = if env.ed25519_signature_hex.is_some() {
                    store
                        .governance()
                        .verify_envelope_ed25519(store, &env, pubkey)
                } else {
                    let key = args
                        .and_then(|a| a.field("signing_key"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("agent-wiki-default-signing-key");
                    store
                        .governance()
                        .verify_envelope(store, &env, key.as_bytes())
                };
                JsonValue::object(vec![
                    ("valid", JsonValue::Bool(rep.valid)),
                    (
                        "content_digest_match",
                        JsonValue::Bool(rep.content_digest_match),
                    ),
                    ("signature_valid", JsonValue::Bool(rep.signature_valid)),
                    (
                        "merkle_inclusion_valid",
                        JsonValue::Bool(rep.merkle_inclusion_valid),
                    ),
                    ("not_revoked", JsonValue::Bool(rep.not_revoked)),
                    ("summary", JsonValue::String(rep.summary)),
                ])
                .to_json_string()
            } else {
                format!("wiki_verify_cert: no persisted publication for `{logical_id}`")
            }
        }
        "wiki_revoke" => {
            let logical_id = args
                .and_then(|a| a.field("logical_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            if logical_id.is_empty() {
                "wiki_revoke requires `logical_id`".to_string()
            } else {
                let version = args
                    .and_then(|a| a.field("version"))
                    .and_then(JsonValue::as_u64)
                    .map(|v| v as u32);
                let reason = args
                    .and_then(|a| a.field("reason"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("revoked via MCP");
                let revoker = args
                    .and_then(|a| a.field("revoker"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("mcp-operator");
                let key = args
                    .and_then(|a| a.field("signing_key"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("agent-wiki-default-signing-key");
                let mut gov = std::mem::take(store.governance_mut());
                let rev_res = gov.revoke_skill(
                    store,
                    logical_id,
                    version,
                    reason,
                    revoker,
                    key.as_bytes(),
                    now,
                );
                store.set_governance(gov);
                match rev_res {
                    Ok(leaf_idx) => {
                        if let Some(p) = snapshot_path {
                            let _ = save_full_snapshot(store, manifest, p);
                        }
                        JsonValue::object(vec![
                            ("revoked", JsonValue::Bool(true)),
                            ("logical_id", JsonValue::String(logical_id.to_string())),
                            ("leaf_index", JsonValue::Number(leaf_idx as f64)),
                            (
                                "checkpoint_root_hex",
                                JsonValue::String(hash_to_hex(
                                    &store.governance().transparency_log.root_hash(),
                                )),
                            ),
                        ])
                        .to_json_string()
                    }
                    Err(err) => format!("wiki_revoke error: {err}"),
                }
            }
        }
        "wiki_transparency_log" => {
            let key = args
                .and_then(|a| a.field("signing_key"))
                .and_then(JsonValue::as_str)
                .map(str::as_bytes);
            let tlog = &store.governance().transparency_log;
            let mut integrity_ok = tlog.verify_all_integrity();
            if let Some(k) = key {
                integrity_ok &= tlog.checkpoints.iter().all(|cp| cp.verify_witness(k));
            }
            let root_hex = hash_to_hex(&tlog.root_hash());
            let mut fields = vec![
                ("tree_size", JsonValue::Number(tlog.len() as f64)),
                ("root_hash", JsonValue::String(root_hex)),
                ("integrity_ok", JsonValue::Bool(integrity_ok)),
                (
                    "checkpoints",
                    JsonValue::Number(tlog.checkpoints.len() as f64),
                ),
            ];
            if let Some(leaf_idx) = args
                .and_then(|a| a.field("leaf_index"))
                .and_then(JsonValue::as_u64)
            {
                let idx = leaf_idx as usize;
                let verified = tlog
                    .entries
                    .get(idx)
                    .and_then(|entry| {
                        let proof = tlog.inclusion_proof(idx, tlog.len())?;
                        let root = tlog.root_hash();
                        Some(verify_inclusion_proof(
                            entry.canonical_payload.as_bytes(),
                            &proof,
                            &root,
                        ))
                    })
                    .unwrap_or(false);
                fields.push(("leaf_verified", JsonValue::Bool(verified)));
            }
            JsonValue::object(fields).to_json_string()
        }
        "wiki_distill" => {
            let skill_title = args
                .and_then(|a| a.field("skill_title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Distilled Procedure");
            let task_prompt = args
                .and_then(|a| a.field("task_prompt"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let reference_output = args
                .and_then(|a| a.field("reference_output"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let parse_steps = |field: &str| -> Vec<TraceStep> {
                args.and_then(|a| a.field(field))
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
                                    .unwrap_or(true),
                                output_excerpt: item
                                    .field("output_excerpt")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                            })
                            .collect()
                    })
            };
            let steps = parse_steps("steps");
            let checks: Vec<VerificationCheck> = args
                .and_then(|a| a.field("checks"))
                .and_then(JsonValue::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(|item| {
                            let name = item
                                .field("name")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("check")
                                .to_string();
                            let kind = item
                                .field("kind")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("output_contains");
                            let needle = item
                                .field("needle")
                                .and_then(JsonValue::as_str)?
                                .to_string();
                            let ck = match kind {
                                "output_not_contains" => CheckKind::OutputNotContains(needle),
                                "required_step" => CheckKind::RequiredStep(needle),
                                "required_file" => CheckKind::RequiredFile(needle),
                                _ => CheckKind::OutputContains(needle),
                            };
                            Some(VerificationCheck { name, kind: ck })
                        })
                        .collect()
                });
            let session_res: Result<ReferenceSession> = if let Some(ep_id) = args
                .and_then(|a| a.field("episode_id"))
                .and_then(JsonValue::as_u64)
            {
                extract_reference_from_episode(store, EpisodeId(ep_id), Some(skill_title))
            } else if let Some(jsonl) = args
                .and_then(|a| a.field("jsonl"))
                .and_then(JsonValue::as_str)
            {
                extract_reference_from_jsonl(jsonl, Some(skill_title))
            } else {
                Ok(ReferenceSession {
                    skill_title: skill_title.to_string(),
                    task_prompt: task_prompt.to_string(),
                    steps,
                    reference_output: reference_output.to_string(),
                    candidate_checks: checks,
                    tags: str_list(args.and_then(|a| a.field("tags"))),
                })
            };
            let session = match session_res {
                Ok(s) => s,
                Err(err) => {
                    return JsonValue::object(vec![(
                        "content",
                        JsonValue::Array(vec![JsonValue::object(vec![
                            ("type", JsonValue::String("text".to_string())),
                            (
                                "text",
                                JsonValue::String(format!("wiki_distill error: {err}")),
                            ),
                        ])]),
                    )]);
                }
            };
            let (valid_checks, discarded) = filter_self_validating_checks(&session);
            let mut drafted = draft_skill_from_reference(&session, &valid_checks);
            let leak = check_answer_leakage(&drafted, &session.reference_output, 0.25);
            let mut divergence_rule = None;
            let student_steps = parse_steps("student_steps");
            if !student_steps.is_empty() {
                let student_out = args
                    .and_then(|a| a.field("student_output"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let trace = StudentTrialTrace {
                    trial_index: 1,
                    steps: student_steps,
                    final_output: student_out.to_string(),
                };
                if let Some(div) = find_first_divergence(&session, &valid_checks, &trace) {
                    drafted = apply_pitfall_patch(&drafted, &div.recommended_pitfall_rule);
                    divergence_rule = Some(div.recommended_pitfall_rule);
                }
            }
            JsonValue::object(vec![
                ("valid_checks", JsonValue::Number(valid_checks.len() as f64)),
                (
                    "discarded_checks",
                    JsonValue::Array(discarded.into_iter().map(JsonValue::String).collect()),
                ),
                ("answer_leaked", JsonValue::Bool(leak.leaked)),
                ("leak_overlap", JsonValue::Number(leak.overlap_ratio)),
                (
                    "pitfall_patch",
                    divergence_rule.map_or(JsonValue::Null, JsonValue::String),
                ),
                ("skill_markdown", JsonValue::String(drafted)),
            ])
            .to_json_string()
        }
        "wiki_redact" => {
            let text = args
                .and_then(|a| a.field("text"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let res = sanitize_for_memory(text, &PrivacyConfig::default());
            JsonValue::object(vec![
                ("cleaned", JsonValue::String(res.cleaned)),
                (
                    "private_blocks_stripped",
                    JsonValue::Number(res.private_blocks_stripped as f64),
                ),
                (
                    "secrets_redacted",
                    JsonValue::Number(res.secrets_redacted as f64),
                ),
                (
                    "redacted_categories",
                    JsonValue::Array(
                        res.redacted_categories
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
            ])
            .to_json_string()
        }
        "wiki_timeline" => {
            let Some(anchor) = args
                .and_then(|a| a.field("anchor_id"))
                .and_then(parse_node_id)
            else {
                return JsonValue::object(vec![(
                    "content",
                    JsonValue::Array(vec![JsonValue::object(vec![
                        ("type", JsonValue::String("text".to_string())),
                        (
                            "text",
                            JsonValue::String(
                                "wiki_timeline requires `anchor_id` (e.g. \"n1\")".to_string(),
                            ),
                        ),
                    ])]),
                )]);
            };
            let before = args
                .and_then(|a| a.field("before"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(5) as usize;
            let after = args
                .and_then(|a| a.field("after"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(5) as usize;
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            build_timeline(store, anchor, before, after, agent, project, now).rendered
        }
        "wiki_get_nodes" => {
            let ids = id_list(args.and_then(|a| a.field("ids")));
            if ids.is_empty() {
                "wiki_get_nodes requires non-empty `ids` array (e.g. [\"n1\", \"n2\"])".to_string()
            } else {
                let agent = args
                    .and_then(|a| a.field("agent_id"))
                    .and_then(JsonValue::as_str);
                let project = args
                    .and_then(|a| a.field("project_scope"))
                    .and_then(JsonValue::as_str);
                hydrate_nodes(store, &ids, agent, project, now).rendered
            }
        }
        "wiki_branch" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            match action {
                "list" => {
                    let rows: Vec<JsonValue> = list_branches(store)
                        .into_iter()
                        .map(|b| {
                            JsonValue::object(vec![
                                ("name", JsonValue::String(b.name)),
                                (
                                    "parent",
                                    b.parent.map_or(JsonValue::Null, JsonValue::String),
                                ),
                                ("description", JsonValue::String(b.description)),
                                ("nodes", JsonValue::Number(b.node_count as f64)),
                                ("edges", JsonValue::Number(b.edge_count as f64)),
                                ("is_active", JsonValue::Bool(b.is_active)),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![
                        (
                            "active_branch",
                            JsonValue::String(store.branches().active_branch.clone()),
                        ),
                        ("branches", JsonValue::Array(rows)),
                    ])
                    .to_json_string()
                }
                "fork" => {
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("exp");
                    let desc = args
                        .and_then(|a| a.field("description"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("speculative branch");
                    match fork_branch(store, name, desc, now) {
                        Ok(info) => {
                            events.emit(
                                MemoryEventKind::BranchForked,
                                info.name.clone(),
                                None,
                                format!("forked branch `{}`", info.name),
                                now,
                            );
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            format!(
                                "forked branch `{}` from `{}` ({} nodes, {} edges)",
                                info.name,
                                info.parent.as_deref().unwrap_or("main"),
                                info.node_count,
                                info.edge_count
                            )
                        }
                        Err(e) => format!("wiki_branch fork error: {e}"),
                    }
                }
                "checkout" => {
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("main");
                    match checkout_branch(store, name, now) {
                        Ok(info) => {
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            format!(
                                "checked out branch `{}` ({} nodes, {} edges)",
                                info.name, info.node_count, info.edge_count
                            )
                        }
                        Err(e) => format!("wiki_branch checkout error: {e}"),
                    }
                }
                "diff" => {
                    let base = args
                        .and_then(|a| a.field("base"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("main");
                    let head = args
                        .and_then(|a| a.field("head"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&store.branches().active_branch);
                    match diff_branches(store, base, head) {
                        Ok(rep) => rep.rendered,
                        Err(e) => format!("wiki_branch diff error: {e}"),
                    }
                }
                "delete" => {
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    match delete_branch(store, name) {
                        Ok(()) => {
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            format!("deleted branch `{name}`")
                        }
                        Err(e) => format!("wiki_branch delete error: {e}"),
                    }
                }
                "cherry_pick" => {
                    let src = args
                        .and_then(|a| a.field("source_branch"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let ids = id_list(args.and_then(|a| a.field("ids")));
                    match cherry_pick_nodes(store, src, &ids, now) {
                        Ok(rep) => {
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            rep.rendered
                        }
                        Err(e) => format!("wiki_branch cherry_pick error: {e}"),
                    }
                }
                other => format!("unknown wiki_branch action `{other}`"),
            }
        }
        "wiki_merge" => {
            let src = args
                .and_then(|a| a.field("source_branch"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let strat = MergeStrategy::parse_str(
                args.and_then(|a| a.field("strategy"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("agm_trust"),
            );
            match merge_branch(store, src, strat, now) {
                Ok(rep) => {
                    events.emit(
                        MemoryEventKind::BranchMerged,
                        rep.target_branch.clone(),
                        None,
                        format!(
                            "merged `{}` -> `{}` (+{}, ~{}, conflicts={}, immutable={})",
                            rep.source_branch,
                            rep.target_branch,
                            rep.nodes_added,
                            rep.nodes_updated,
                            rep.conflicts_resolved,
                            rep.immutable_protected
                        ),
                        now,
                    );
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    rep.rendered
                }
                Err(e) => format!("wiki_merge error: {e}"),
            }
        }
        "wiki_history" => {
            if let Some(nid) = args
                .and_then(|a| a.field("node_id"))
                .and_then(parse_node_id)
            {
                memory_history(store, nid).rendered
            } else {
                "wiki_history requires `node_id` (e.g. \"n1\")".to_string()
            }
        }
        "wiki_upsert" => {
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
            let target_id = args
                .and_then(|a| a.field("target_id"))
                .and_then(parse_node_id);
            let delete = args
                .and_then(|a| a.field("delete"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let mut draft = NodeDraft::new(kind, title, body, now)
                .with_trust(SourceTrust::HumanSpec, 0.90)
                .with_tags(str_list(args.and_then(|a| a.field("tags"))));
            if args
                .and_then(|a| a.field("immutable"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                draft = draft.with_immutable(true);
            }
            if let Some(cc) = args
                .and_then(|a| a.field("custom_category"))
                .and_then(JsonValue::as_str)
            {
                draft = draft.with_custom_category(cc);
            }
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
            if args
                .and_then(|a| a.field("sanitize"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                let _ = sanitize_node_draft(&mut draft, &PrivacyConfig::default());
            }
            match mem_upsert(store, draft, target_id, delete, now) {
                Ok(out) => {
                    let ev_kind = match out.action {
                        MemAction::Add => MemoryEventKind::MemoryAdded,
                        MemAction::Update => MemoryEventKind::MemoryUpdated,
                        MemAction::Delete => MemoryEventKind::MemoryDeleted,
                        MemAction::Noop => MemoryEventKind::MemoryNoop,
                        MemAction::BlockedImmutable => MemoryEventKind::ConflictDetected,
                    };
                    events.emit(
                        ev_kind,
                        store.branches().active_branch.clone(),
                        (out.node_id.raw() > 0).then_some(out.node_id),
                        format!("{}: {}", out.action.as_str(), out.reason),
                        now,
                    );
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    JsonValue::object(vec![
                        ("node_id", JsonValue::String(out.node_id.to_string())),
                        ("action", JsonValue::String(out.action.as_str().to_string())),
                        ("reason", JsonValue::String(out.reason)),
                    ])
                    .to_json_string()
                }
                Err(e) => format!("wiki_upsert error: {e}"),
            }
        }
        "wiki_co_access" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("stats");
            match action {
                "record" => {
                    let ids = id_list(args.and_then(|a| a.field("ids")));
                    store.record_co_access_quiet(&ids);
                    format!("recorded co-access batch of {} node(s)", ids.len())
                }
                "promote" => {
                    let mut cfg = CoAccessConfig::default();
                    if let Some(m) = args
                        .and_then(|a| a.field("min_co_access"))
                        .and_then(JsonValue::as_u64)
                    {
                        cfg.min_co_access = m as u32;
                    }
                    if let Some(p) = args
                        .and_then(|a| a.field("min_pmi"))
                        .and_then(JsonValue::as_f64)
                    {
                        cfg.min_pmi = p;
                    }
                    let rep = promote_co_accessed_edges(store, &cfg, now);
                    if rep.edges_created > 0 || rep.edges_strengthened > 0 {
                        events.emit(
                            MemoryEventKind::CoAccessPromoted,
                            store.branches().active_branch.clone(),
                            None,
                            format!("+{} CoAccessed edges", rep.edges_created),
                            now,
                        );
                        if let Some(p) = snapshot_path {
                            let _ = save_full_snapshot(store, manifest, p);
                        }
                    }
                    rep.rendered
                }
                _ => {
                    let ca = store.co_access();
                    JsonValue::object(vec![
                        ("total_events", JsonValue::Number(ca.total_events as f64)),
                        (
                            "tracked_nodes",
                            JsonValue::Number(ca.node_hits.len() as f64),
                        ),
                        (
                            "tracked_pairs",
                            JsonValue::Number(ca.pair_hits.len() as f64),
                        ),
                    ])
                    .to_json_string()
                }
            }
        }
        "wiki_consolidate" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("drain");
            if action == "queue" {
                if let Some(nid) = args
                    .and_then(|a| a.field("node_id"))
                    .and_then(parse_node_id)
                {
                    let thresh = args
                        .and_then(|a| a.field("dup_threshold"))
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(0.84);
                    let added = enqueue_consolidation_candidates(store, nid, thresh, now);
                    format!(
                        "queued {added} consolidation candidate(s) for `{nid}` (pending={})",
                        store.consolidation_queue().len()
                    )
                } else {
                    format!(
                        "consolidation queue pending={}",
                        store.consolidation_queue().len()
                    )
                }
            } else {
                let rep = drain_consolidation_queue(store, now);
                if let Some(p) = snapshot_path {
                    let _ = save_full_snapshot(store, manifest, p);
                }
                rep.rendered
            }
        }
        "wiki_export_schema" => {
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let schema_res = match args.and_then(|a| a.field("schema")) {
                Some(JsonValue::String(raw)) => {
                    JsonValue::parse(raw).and_then(|v| StructuredExportSchema::from_json(&v))
                }
                Some(v) => StructuredExportSchema::from_json(v),
                None => Err(crate::error::WikiError::InvalidInput(
                    "wiki_export_schema requires `schema` object".to_string(),
                )),
            };
            match schema_res {
                Ok(schema) => export_structured_json(store, &schema, agent, now).to_json_string(),
                Err(e) => format!("wiki_export_schema error: {e}"),
            }
        }
        "wiki_events" => {
            if let Some(sink) = args
                .and_then(|a| a.field("sink_path"))
                .and_then(JsonValue::as_str)
                && !sink.trim().is_empty()
            {
                events.set_jsonl_sink(sink);
            }
            let limit = args
                .and_then(|a| a.field("limit"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(20) as usize;
            let kind_filter = args
                .and_then(|a| a.field("kind"))
                .and_then(JsonValue::as_str)
                .and_then(MemoryEventKind::parse_str);
            let rows: Vec<JsonValue> = events
                .recent(limit)
                .iter()
                .filter(|e| kind_filter.is_none_or(|k| e.kind == k))
                .map(crate::io::MemoryEvent::to_json)
                .collect();
            JsonValue::object(vec![
                (
                    "total_emitted",
                    JsonValue::Number(events.total_emitted() as f64),
                ),
                ("events", JsonValue::Array(rows)),
            ])
            .to_json_string()
        }
        "wiki_chart" => {
            let workspace = Path::new(
                args.and_then(|a| a.field("workspace"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("."),
            );
            let question = args
                .and_then(|a| a.field("question"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let details = args
                .and_then(|a| a.field("details"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let files = str_list(args.and_then(|a| a.field("files")));
            let symbols = str_list(args.and_then(|a| a.field("symbols")));
            let tags = str_list(args.and_then(|a| a.field("tags")));
            match chart_codebase_discovery(
                store, workspace, question, &files, details, &symbols, tags, now,
            ) {
                Ok(ch) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "charted `{}` ({} backing file(s), {} linked node(s))",
                        ch.id,
                        ch.backing_files.len(),
                        ch.linked_nodes.len()
                    )
                }
                Err(e) => format!("wiki_chart error: {e}"),
            }
        }
        "wiki_chart_ask" => {
            let workspace = Path::new(
                args.and_then(|a| a.field("workspace"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("."),
            );
            let allow_sym = args
                .and_then(|a| a.field("allow_symbol_intact"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            if args
                .and_then(|a| a.field("prune"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                let pruned = store.charts_mut().prune_stale(workspace, allow_sym);
                if let Some(p) = snapshot_path {
                    let _ = save_full_snapshot(store, manifest, p);
                }
                format!("pruned {pruned} stale navigational chart(s)")
            } else {
                let query = args
                    .and_then(|a| a.field("query"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let top_k = args
                    .and_then(|a| a.field("top_k"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(5) as usize;
                let res = store.charts_mut().ask(workspace, query, top_k, allow_sym);
                if res.jsonl.is_empty() {
                    res.rendered
                } else {
                    res.jsonl
                }
            }
        }
        "wiki_align_context" => {
            let live_tail = args
                .and_then(|a| a.field("live_zone_tail_messages"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(4) as usize;
            let cfg = AlignContextConfig {
                live_zone_tail_messages: live_tail,
                ..AlignContextConfig::default()
            };
            let parsed_req = match args.and_then(|a| a.field("request")) {
                Some(JsonValue::String(s)) => JsonValue::parse(s).ok(),
                Some(v) => Some(v.clone()),
                None => None,
            };
            if let Some(req_val) = parsed_req {
                let rep = align_and_compress_llm_request(&req_val, ccr, &cfg);
                proxy_stats.requests_total += 1;
                proxy_stats.raw_tokens_total += rep.raw_tokens;
                proxy_stats.aligned_tokens_total += rep.aligned_tokens;
                proxy_stats.tools_sorted_total += rep.tools_sorted;
                proxy_stats.volatile_stabilized_total += rep.volatile_tokens_stabilized;
                if rep.tokens_saved > 0 {
                    proxy_stats.requests_compressed += 1;
                }
                JsonValue::object(vec![
                    ("raw_tokens", JsonValue::Number(rep.raw_tokens as f64)),
                    (
                        "aligned_tokens",
                        JsonValue::Number(rep.aligned_tokens as f64),
                    ),
                    ("tokens_saved", JsonValue::Number(rep.tokens_saved as f64)),
                    ("tools_sorted", JsonValue::Number(rep.tools_sorted as f64)),
                    (
                        "volatile_tokens_stabilized",
                        JsonValue::Number(rep.volatile_tokens_stabilized as f64),
                    ),
                    (
                        "prefix_messages_untouched",
                        JsonValue::Number(rep.prefix_messages_untouched as f64),
                    ),
                    (
                        "live_zone_messages_compressed",
                        JsonValue::Number(rep.live_zone_messages_compressed as f64),
                    ),
                    ("canonical_body", JsonValue::String(rep.canonical_body)),
                ])
                .to_json_string()
            } else {
                "wiki_align_context requires `request` JSON object/string".to_string()
            }
        }
        "wiki_okf_attest" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("audit");
            match action {
                "downgrade" => {
                    if let Some(nid) = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                    {
                        let editor = args
                            .and_then(|a| a.field("agent_id"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("agent:mcp");
                        match apply_okf_agent_edit_downgrade(store, nid, editor, now) {
                            Ok(tier) => format!("okf trust tier for `{nid}` -> {}", tier.as_str()),
                            Err(e) => format!("wiki_okf_attest downgrade error: {e}"),
                        }
                    } else {
                        "wiki_okf_attest downgrade requires `node_id`".to_string()
                    }
                }
                "attest" => {
                    if let Some(nid) = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                    {
                        let output = args
                            .and_then(|a| a.field("actual_output"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("");
                        let attester = args
                            .and_then(|a| a.field("attester"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("process:mcp-verifier");
                        let key = args
                            .and_then(|a| a.field("key"))
                            .and_then(JsonValue::as_str)
                            .map(|k| Ed25519Keypair::from_passphrase(k.as_bytes()));
                        match attest_node_computation(
                            store,
                            nid,
                            output,
                            attester,
                            key.as_ref(),
                            now,
                        ) {
                            Ok(rec) => JsonValue::object(vec![
                                ("name", JsonValue::String(rec.name)),
                                ("receipt_sha256", JsonValue::String(rec.receipt_sha256)),
                                ("matched_expected", JsonValue::Bool(rec.matched_expected)),
                                ("attested_by", JsonValue::String(rec.attested_by)),
                                (
                                    "ed25519_signature_hex",
                                    rec.ed25519_signature_hex
                                        .map_or(JsonValue::Null, JsonValue::String),
                                ),
                            ])
                            .to_json_string(),
                            Err(e) => format!("wiki_okf_attest error: {e}"),
                        }
                    } else {
                        "wiki_okf_attest attest requires `node_id`".to_string()
                    }
                }
                "export_viz" => {
                    let out_dir = args
                        .and_then(|a| a.field("out_dir"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("./okf_bundle");
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("AgentWiki");
                    match export_okf_bundle_with_viz(store, out_dir, name, now) {
                        Ok(rep) => format!(
                            "exported OKF v0.3 + viz.html to `{out_dir}` (concepts={}, links={}, viz={})",
                            rep.concept_files_written,
                            rep.graph_links_emitted,
                            rep.viz_html_written
                        ),
                        Err(e) => format!("wiki_okf_attest export_viz error: {e}"),
                    }
                }
                _ => {
                    let entries: Vec<JsonValue> = audit_okf_trust(store, now)
                        .into_iter()
                        .take(50)
                        .map(|e| {
                            JsonValue::object(vec![
                                ("node_id", JsonValue::String(e.node_id.to_string())),
                                ("title", JsonValue::String(e.title)),
                                (
                                    "trust_tier",
                                    JsonValue::String(e.trust_tier.as_str().to_string()),
                                ),
                                ("is_stale", JsonValue::Bool(e.is_stale)),
                                ("freshness_factor", JsonValue::Number(e.freshness_factor)),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![
                        ("count", JsonValue::Number(entries.len() as f64)),
                        ("entries", JsonValue::Array(entries)),
                    ])
                    .to_json_string()
                }
            }
        }
        "wiki_lifecycle" => {
            let pin = args
                .and_then(|a| a.field("pin_l3_block"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let cfg = LifecycleConfig {
                pin_l3_core_block: pin,
                ..LifecycleConfig::default()
            };
            let rep = run_memory_lifecycle(store, cfg, now);
            if let Some(p) = snapshot_path {
                let _ = save_full_snapshot(store, manifest, p);
            }
            rep.rendered
        }
        "wiki_schedule_tick" => {
            if let Some(task_str) = args
                .and_then(|a| a.field("enqueue"))
                .and_then(JsonValue::as_str)
            {
                let prio = match args
                    .and_then(|a| a.field("priority"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("normal")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "critical" => TaskPriority::Critical,
                    "high" => TaskPriority::High,
                    "background" => TaskPriority::Background,
                    _ => TaskPriority::Normal,
                };
                let kind = match task_str {
                    "shield_audit" => ScheduledTaskKind::ShieldAudit,
                    "sweep_expired" => ScheduledTaskKind::SweepExpired,
                    "promote_co_access" => ScheduledTaskKind::PromoteCoAccess,
                    "drain_consolidation" => ScheduledTaskKind::DrainConsolidation,
                    "decay_instincts" => ScheduledTaskKind::DecayInstincts,
                    _ => ScheduledTaskKind::RunLifecycle,
                };
                let _ = task_scheduler.enqueue(prio, kind, now);
            }
            let budget_us = args
                .and_then(|a| a.field("max_budget_us"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(2_000);
            let rep = task_scheduler.drain_budgeted(store, budget_us, now);
            rep.rendered
        }
        "wiki_mem_read" => {
            let mut cfg = MemReadConfig::default();
            if let Some(ps) = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str)
            {
                cfg.project_scope = Some(ps.to_string());
            }
            if let Some(tier) = args
                .and_then(|a| a.field("initial_tier"))
                .and_then(JsonValue::as_str)
            {
                cfg.initial_tier = crate::model::MemoryTier::parse_str(tier);
            }
            let res = if let Some(path) = args
                .and_then(|a| a.field("path"))
                .and_then(JsonValue::as_str)
            {
                read_and_ingest_file(store, ccr, path, &cfg, now)
            } else {
                let title = args
                    .and_then(|a| a.field("title"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("MemReader Note");
                let text = args
                    .and_then(|a| a.field("text"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                read_and_ingest_text(store, ccr, title, text, &cfg, now)
            };
            match res {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    rep.rendered
                }
                Err(e) => format!("wiki_mem_read error: {e}"),
            }
        }
        "wiki_proxy_stats" => proxy_stats.to_json().to_json_string(),
        "wiki_lineage" => {
            if let Some(nid) = args
                .and_then(|a| a.field("node_id"))
                .and_then(parse_node_id)
            {
                store.lineage().inspect_node_lineage(store, nid).rendered
            } else if let Some(src) = args
                .and_then(|a| a.field("source"))
                .and_then(JsonValue::as_str)
            {
                store.lineage().preview_source_impact(src).rendered
            } else {
                format!(
                    "LineageTrackingTable: {} tracked source(s), {} memo unit(s)",
                    store.lineage().len(),
                    store.lineage().total_memo_units()
                )
            }
        }
        "wiki_split_code" => {
            let text = args
                .and_then(|a| a.field("text"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let is_code = args
                .and_then(|a| a.field("is_code"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let is_python = args
                .and_then(|a| a.field("is_python"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let max_chars = args
                .and_then(|a| a.field("max_chars"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(1_200) as usize;
            let overlap = args
                .and_then(|a| a.field("overlap_chars"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(120) as usize;
            let chunks = split_recursively(
                text,
                is_code,
                &SplitRecursivelyConfig {
                    max_chunk_chars: max_chars,
                    overlap_chars: overlap,
                    is_python,
                    ..SplitRecursivelyConfig::default()
                },
            );
            let arr: Vec<JsonValue> = chunks
                .into_iter()
                .map(|c| {
                    JsonValue::object(vec![
                        ("chunk_index", JsonValue::Number(c.chunk_index as f64)),
                        ("memo_key", JsonValue::String(c.memo_key)),
                        (
                            "content_hash",
                            JsonValue::String(format!("{:016x}", c.content_hash)),
                        ),
                        ("cst_kind", JsonValue::String(c.cst_kind)),
                        ("start_line", JsonValue::Number(c.start_line as f64)),
                        ("end_line", JsonValue::Number(c.end_line as f64)),
                        ("text", JsonValue::String(c.text)),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("count", JsonValue::Number(arr.len() as f64)),
                ("chunks", JsonValue::Array(arr)),
            ])
            .to_json_string()
        }
        "wiki_nodeset" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            match action {
                "add" => {
                    if let Some(nid) = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                    {
                        let sets = str_list(args.and_then(|a| a.field("sets")));
                        match add_to_node_sets(store, nid, &sets, now) {
                            Ok(n) => {
                                if let Some(p) = snapshot_path {
                                    let _ = save_full_snapshot(store, manifest, p);
                                }
                                format!("linked `{nid}` to {n} new NodeSet(s)")
                            }
                            Err(e) => format!("wiki_nodeset add error: {e}"),
                        }
                    } else {
                        "wiki_nodeset add requires `node_id` and `sets`".to_string()
                    }
                }
                "members" => {
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("coding_rules");
                    let members: Vec<JsonValue> = nodes_in_set(store, name)
                        .into_iter()
                        .map(|id| JsonValue::String(id.to_string()))
                        .collect();
                    JsonValue::object(vec![
                        ("name", JsonValue::String(name.to_string())),
                        ("members", JsonValue::Array(members)),
                    ])
                    .to_json_string()
                }
                _ => {
                    let rows: Vec<JsonValue> = list_node_sets(store)
                        .into_iter()
                        .map(|s| {
                            JsonValue::object(vec![
                                ("name", JsonValue::String(s.name)),
                                ("anchor_id", JsonValue::String(s.anchor_id.to_string())),
                                ("member_count", JsonValue::Number(s.member_count as f64)),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![
                        ("count", JsonValue::Number(rows.len() as f64)),
                        ("node_sets", JsonValue::Array(rows)),
                    ])
                    .to_json_string()
                }
            }
        }
        "wiki_datapoint" => {
            let type_name = args
                .and_then(|a| a.field("type_name"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Record");
            let title = args
                .and_then(|a| a.field("title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let mut dp = DataPointDraft::new(type_name, title);
            if let Some(JsonValue::Object(obj)) = args.and_then(|a| a.field("fields")) {
                for (k, v) in obj {
                    let s = v
                        .as_str()
                        .map_or_else(|| v.to_json_string(), ToString::to_string);
                    dp.fields.insert(k.clone(), s);
                }
            }
            dp.index_fields = str_list(args.and_then(|a| a.field("index_fields")));
            dp.node_sets = str_list(args.and_then(|a| a.field("node_sets")));
            dp.tags = str_list(args.and_then(|a| a.field("tags")));
            match retain_data_point(store, dp, now) {
                Ok((out, linked)) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    format!(
                        "retained DataPoint `{}` (action={:?}, node_sets_linked={linked})",
                        out.node_id, out.action
                    )
                }
                Err(e) => format!("wiki_datapoint error: {e}"),
            }
        }
        "wiki_memify" => {
            let min_occ = args
                .and_then(|a| a.field("min_error_occurrences"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(2) as usize;
            match run_memify_enrichment(
                store,
                &MemifyConfig {
                    min_error_occurrences: min_occ,
                    ..MemifyConfig::default()
                },
                now,
            ) {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    rep.rendered
                }
                Err(e) => format!("wiki_memify error: {e}"),
            }
        }
        "wiki_memfs_push" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or("./memfs");
            let ws_root = mcp_workspace_root(snapshot_path);
            match resolve_confined_workspace_path(&ws_root, dir) {
                Err(e) => format!("wiki_memfs_push sandbox error: {e}"),
                Ok(safe_dir) => {
                    let git = args
                        .and_then(|a| a.field("git_auto_commit"))
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    let cfg = MemFsConfig {
                        git_auto_commit: git,
                        commit_message: args
                            .and_then(|a| a.field("commit_message"))
                            .and_then(JsonValue::as_str)
                            .map(ToString::to_string),
                        ..MemFsConfig::default()
                    };
                    match memfs_push(store, &safe_dir, &cfg) {
                        Ok(rep) => rep.rendered,
                        Err(e) => format!("wiki_memfs_push error: {e}"),
                    }
                }
            }
        }
        "wiki_memfs_pull" => {
            let dir = args
                .and_then(|a| a.field("dir"))
                .and_then(JsonValue::as_str)
                .unwrap_or("./memfs");
            let ws_root = mcp_workspace_root(snapshot_path);
            match resolve_confined_workspace_path(&ws_root, dir) {
                Err(e) => format!("wiki_memfs_pull sandbox error: {e}"),
                Ok(safe_dir) => {
                    let prompt_only = args
                        .and_then(|a| a.field("prompt_only"))
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    if prompt_only {
                        match render_memfs_system_prompt(&safe_dir) {
                            Ok(p) => p,
                            Err(e) => format!("wiki_memfs_pull prompt error: {e}"),
                        }
                    } else {
                        let cfg = MemFsConfig {
                            agent_edited: args
                                .and_then(|a| a.field("agent_edited"))
                                .and_then(JsonValue::as_bool)
                                .unwrap_or(true),
                            ..MemFsConfig::default()
                        };
                        match memfs_pull(store, &safe_dir, &cfg, now) {
                            Ok(rep) => {
                                if let Some(p) = snapshot_path {
                                    let _ = save_full_snapshot(store, manifest, p);
                                }
                                rep.rendered
                            }
                            Err(e) => format!("wiki_memfs_pull error: {e}"),
                        }
                    }
                }
            }
        }
        "wiki_agent_file" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("export");
            match action {
                "inspect" => {
                    let raw = args
                        .and_then(|a| a.field("json"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    match inspect_agent_file(raw) {
                        Ok(i) => i.rendered,
                        Err(e) => format!("wiki_agent_file inspect error: {e}"),
                    }
                }
                "import" => {
                    let raw = args
                        .and_then(|a| a.field("json"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    match import_agent_file(store, raw, now) {
                        Ok(rep) => {
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            rep.rendered
                        }
                        Err(e) => format!("wiki_agent_file import error: {e}"),
                    }
                }
                _ => {
                    let mut cfg = AgentFileConfig::default();
                    if let Some(name) = args
                        .and_then(|a| a.field("agent_name"))
                        .and_then(JsonValue::as_str)
                    {
                        cfg.agent_name = name.to_string();
                    }
                    match export_agent_file(store, &cfg, now) {
                        Ok(exp) => exp.json,
                        Err(e) => format!("wiki_agent_file export error: {e}"),
                    }
                }
            }
        }
        "wiki_squash" => {
            if let Some(nid) = args
                .and_then(|a| a.field("node_id"))
                .and_then(parse_node_id)
            {
                let max_depth = args
                    .and_then(|a| a.field("max_depth"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(2) as usize;
                let max_tokens = args
                    .and_then(|a| a.field("max_tokens"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(4_000) as usize;
                let include_provenance = args
                    .and_then(|a| a.field("include_provenance"))
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true);
                match squash_node_graph(
                    store,
                    nid,
                    &SquashConfig {
                        max_depth,
                        max_tokens,
                        include_provenance,
                        ..SquashConfig::default()
                    },
                ) {
                    Ok(rep) => rep.markdown,
                    Err(e) => format!("wiki_squash error: {e}"),
                }
            } else {
                "wiki_squash requires `node_id`".to_string()
            }
        }
        "wiki_refactor" => {
            let ws_root = mcp_workspace_root(snapshot_path);
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("normalize");
            match action {
                "extract" => {
                    let src = args
                        .and_then(|a| a.field("source_path"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let heading = args
                        .and_then(|a| a.field("heading"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let target = args
                        .and_then(|a| a.field("target_path"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    match resolve_confined_workspace_path(&ws_root, src) {
                        Err(e) => format!("wiki_refactor sandbox error: {e}"),
                        Ok(safe_src) => {
                            let target_parent = safe_src.parent().unwrap_or(&ws_root);
                            if let Err(e) = resolve_confined_workspace_path(
                                &ws_root,
                                &target_parent.join(target).to_string_lossy(),
                            ) {
                                format!("wiki_refactor target sandbox error: {e}")
                            } else {
                                match extract_section_to_file(&safe_src, heading, target) {
                                    Ok(rep) => JsonValue::object(vec![
                                        ("source_file", JsonValue::String(rep.source_file)),
                                        ("extracted_file", JsonValue::String(rep.extracted_file)),
                                        ("extracted_title", JsonValue::String(rep.extracted_title)),
                                        (
                                            "lines_extracted",
                                            JsonValue::Number(rep.lines_extracted as f64),
                                        ),
                                        ("inserted_link", JsonValue::String(rep.inserted_link)),
                                    ])
                                    .to_json_string(),
                                    Err(e) => format!("wiki_refactor extract error: {e}"),
                                }
                            }
                        }
                    }
                }
                "inline" => {
                    let src = args
                        .and_then(|a| a.field("source_path"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let target = args
                        .and_then(|a| a.field("link_target"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let remove = args
                        .and_then(|a| a.field("delete_target"))
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    match resolve_confined_workspace_path(&ws_root, src) {
                        Err(e) => format!("wiki_refactor sandbox error: {e}"),
                        Ok(safe_src) => {
                            let target_parent = safe_src.parent().unwrap_or(&ws_root);
                            if let Err(e) = resolve_confined_workspace_path(
                                &ws_root,
                                &target_parent.join(target).to_string_lossy(),
                            ) {
                                format!("wiki_refactor link sandbox error: {e}")
                            } else {
                                match inline_markdown_link(&safe_src, target, remove) {
                                    Ok(rep) => JsonValue::object(vec![
                                        ("source_file", JsonValue::String(rep.source_file)),
                                        ("inlined_file", JsonValue::String(rep.inlined_file)),
                                        ("child_removed", JsonValue::Bool(rep.child_removed)),
                                        (
                                            "lines_inlined",
                                            JsonValue::Number(rep.lines_inlined as f64),
                                        ),
                                    ])
                                    .to_json_string(),
                                    Err(e) => format!("wiki_refactor inline error: {e}"),
                                }
                            }
                        }
                    }
                }
                _ => {
                    let dir = args
                        .and_then(|a| a.field("dir"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or(".");
                    match resolve_confined_workspace_path(&ws_root, dir) {
                        Err(e) => format!("wiki_refactor sandbox error: {e}"),
                        Ok(safe_dir) => match normalize_markdown_workspace(&safe_dir) {
                            Ok(rep) => JsonValue::object(vec![
                                ("files_scanned", JsonValue::Number(rep.files_scanned as f64)),
                                (
                                    "files_modified",
                                    JsonValue::Number(rep.files_modified as f64),
                                ),
                                (
                                    "headings_normalized",
                                    JsonValue::Number(rep.headings_normalized as f64),
                                ),
                                (
                                    "links_refreshed",
                                    JsonValue::Number(rep.links_refreshed as f64),
                                ),
                            ])
                            .to_json_string(),
                            Err(e) => format!("wiki_refactor normalize error: {e}"),
                        },
                    }
                }
            }
        }
        "wiki_export_dot" => {
            let max_nodes = args
                .and_then(|a| a.field("max_nodes"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(64) as usize;
            export_graph_dot(store, max_nodes)
        }
        "wiki_canvas" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("render");
            let session_id = args
                .and_then(|a| a.field("session_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("default");
            match action {
                "record" => {
                    let goal = args
                        .and_then(|a| a.field("goal"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("Active Agent Session");
                    let kind = CanvasNodeKind::parse_str(
                        args.and_then(|a| a.field("kind"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("observation"),
                    );
                    let status = CanvasStatus::parse_str(
                        args.and_then(|a| a.field("status"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("active"),
                    );
                    let summary = args
                        .and_then(|a| a.field("summary"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let raw_payload = args
                        .and_then(|a| a.field("raw_payload"))
                        .and_then(JsonValue::as_str);
                    let parent_id = args
                        .and_then(|a| a.field("parent_id"))
                        .and_then(JsonValue::as_str);
                    let edge_label = args
                        .and_then(|a| a.field("edge_label"))
                        .and_then(JsonValue::as_str);
                    let linked = args
                        .and_then(|a| a.field("linked_node_id"))
                        .and_then(parse_node_id);
                    let canvas = working_canvases
                        .entry(session_id.to_string())
                        .or_insert_with(|| WorkingCanvas::new(session_id, goal, now));
                    let step = canvas.record_step(
                        ccr,
                        kind,
                        status,
                        summary,
                        raw_payload,
                        parent_id,
                        edge_label,
                        linked,
                        now,
                    );
                    let sid = step.id.clone();
                    let key = step.ccr_key.clone();
                    JsonValue::object(vec![
                        ("session_id", JsonValue::String(session_id.to_string())),
                        ("step_id", JsonValue::String(sid)),
                        ("ccr_key", key.map_or(JsonValue::Null, JsonValue::String)),
                        ("mermaid", JsonValue::String(canvas.render_mermaid())),
                    ])
                    .to_json_string()
                }
                "drill_down" => {
                    let step_id = args
                        .and_then(|a| a.field("step_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("c1");
                    let filter = args
                        .and_then(|a| a.field("filter"))
                        .and_then(JsonValue::as_str);
                    let disk_dir = snapshot_path
                        .and_then(Path::parent)
                        .map(|p| p.join("ccr_cache"));
                    if let Some(canvas) = working_canvases.get(session_id)
                        && let Some(dd) = canvas.drill_down(
                            ccr,
                            Some(store),
                            step_id,
                            filter,
                            None,
                            disk_dir.as_deref(),
                        )
                    {
                        JsonValue::object(vec![
                            ("step_id", JsonValue::String(dd.step.id)),
                            ("summary", JsonValue::String(dd.step.summary)),
                            (
                                "ccr_key",
                                dd.step.ccr_key.map_or(JsonValue::Null, JsonValue::String),
                            ),
                            (
                                "raw_payload",
                                dd.raw_payload.map_or(JsonValue::Null, JsonValue::String),
                            ),
                            (
                                "linked_node_title",
                                dd.linked_node_title
                                    .map_or(JsonValue::Null, JsonValue::String),
                            ),
                        ])
                        .to_json_string()
                    } else {
                        format!("canvas `{session_id}` or step `{step_id}` not found")
                    }
                }
                _ => working_canvases.get(session_id).map_or_else(
                    || format!("canvas `{session_id}` has no recorded steps yet"),
                    |c| c.to_json().to_json_string(),
                ),
            }
        }
        "wiki_team_rbac" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            match action {
                "create" => {
                    let tid = args
                        .and_then(|a| a.field("team_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or(tid);
                    let owner = args
                        .and_then(|a| a.field("owner_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    match store.teams_mut().create_team(tid, name, owner, now) {
                        Ok(t) => {
                            let j = t.to_json().to_json_string();
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            j
                        }
                        Err(e) => format!("wiki_team_rbac create error: {e}"),
                    }
                }
                "add_member" => {
                    let tid = args
                        .and_then(|a| a.field("team_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let actor = args
                        .and_then(|a| a.field("actor_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let member = args
                        .and_then(|a| a.field("member_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let role = args
                        .and_then(|a| a.field("role"))
                        .and_then(JsonValue::as_str)
                        .and_then(TeamRole::parse_str)
                        .unwrap_or(TeamRole::Member);
                    match store.teams_mut().add_member(tid, actor, member, role) {
                        Ok(()) => {
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            format!("added `{member}` ({}) to team `{tid}`", role.as_str())
                        }
                        Err(e) => format!("wiki_team_rbac add_member error: {e}"),
                    }
                }
                "share_set" => {
                    let tid = args
                        .and_then(|a| a.field("team_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let actor = args
                        .and_then(|a| a.field("actor_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let set = args
                        .and_then(|a| a.field("node_set"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    match store.teams_mut().share_node_set(tid, actor, set) {
                        Ok(()) => {
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            format!("shared NodeSet `{set}` with team `{tid}`")
                        }
                        Err(e) => format!("wiki_team_rbac share_set error: {e}"),
                    }
                }
                "bind" => {
                    let agent = args
                        .and_then(|a| a.field("agent_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let tid = args
                        .and_then(|a| a.field("team_id"))
                        .and_then(JsonValue::as_str);
                    let actor = args
                        .and_then(|a| a.field("actor_id"))
                        .and_then(JsonValue::as_str);
                    let sets = str_list(args.and_then(|a| a.field("node_sets")));
                    let skills = id_list(args.and_then(|a| a.field("skill_ids")));
                    let scopes = str_list(args.and_then(|a| a.field("project_scopes")));
                    match store
                        .teams_mut()
                        .bind_agent_assets(agent, tid, &sets, &skills, &scopes, actor, now)
                    {
                        Ok(b) => {
                            let j = b.to_json().to_json_string();
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                            j
                        }
                        Err(e) => format!("wiki_team_rbac bind error: {e}"),
                    }
                }
                "equipped" => {
                    let agent = args
                        .and_then(|a| a.field("agent_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let ids: Vec<JsonValue> = equipped_nodes_for_agent(store, store.teams(), agent)
                        .into_iter()
                        .map(|id| JsonValue::String(id.to_string()))
                        .collect();
                    JsonValue::object(vec![
                        ("agent_id", JsonValue::String(agent.to_string())),
                        ("equipped_nodes", JsonValue::Array(ids)),
                    ])
                    .to_json_string()
                }
                "drill_pyramid" => {
                    if let Some(nid) = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                    {
                        let agent = args
                            .and_then(|a| a.field("agent_id"))
                            .and_then(JsonValue::as_str);
                        let disk_dir = snapshot_path
                            .and_then(Path::parent)
                            .map(|p| p.join("ccr_cache"));
                        drill_down_pyramid(
                            store,
                            store.teams(),
                            Some(ccr),
                            nid,
                            agent,
                            disk_dir.as_deref(),
                        )
                        .map_or_else(
                            || format!("node `{nid}` not found or forbidden for agent"),
                            |p| p.to_json().to_json_string(),
                        )
                    } else {
                        "wiki_team_rbac drill_pyramid requires `node_id`".to_string()
                    }
                }
                _ => store.teams().to_json().to_json_string(),
            }
        }
        "wiki_forest_search" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let top_docs = args
                .and_then(|a| a.field("top_docs"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(4) as usize;
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(5) as usize;
            let budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(1_200) as usize;
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            let node_set = args
                .and_then(|a| a.field("node_set"))
                .and_then(JsonValue::as_str);
            let forest = PageIndexForest::from_store(store, project, node_set);
            let res = forest.search(query, top_docs, top_k, budget);
            res.rendered
        }
        "wiki_compile_source" => {
            let title = args
                .and_then(|a| a.field("title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let body = args
                .and_then(|a| a.field("body"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let loc = args
                .and_then(|a| a.field("source_loc"))
                .and_then(JsonValue::as_str);
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            match compile_source_into_wiki(store, title, body, loc, project, now) {
                Ok(rep) => {
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    JsonValue::object(vec![
                        (
                            "source_node_id",
                            JsonValue::String(rep.source_node_id.to_string()),
                        ),
                        ("source_title", JsonValue::String(rep.source_title)),
                        (
                            "updated_pages",
                            JsonValue::Number(rep.updated_pages.len() as f64),
                        ),
                        (
                            "contradictions",
                            JsonValue::Number(rep.contradiction_count as f64),
                        ),
                        (
                            "cross_links_added",
                            JsonValue::Number(rep.cross_links_added as f64),
                        ),
                    ])
                    .to_json_string()
                }
                Err(e) => format!("wiki_compile_source error: {e}"),
            }
        }
        "wiki_skill_factory" => {
            let topic = args
                .and_then(|a| a.field("topic"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let title = args
                .and_then(|a| a.field("title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let cfg = SkillFactoryConfig {
                node_set: args
                    .and_then(|a| a.field("node_set"))
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
                project_scope: args
                    .and_then(|a| a.field("project_scope"))
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
                max_rules: args
                    .and_then(|a| a.field("max_rules"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(8) as usize,
                max_pitfalls: args
                    .and_then(|a| a.field("max_pitfalls"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(6) as usize,
                max_examples: args
                    .and_then(|a| a.field("max_examples"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(4) as usize,
                ..SkillFactoryConfig::default()
            };
            match synthesize_domain_skill(store, topic, title, &cfg, now) {
                Ok(rep) => {
                    if rep.skill_node_id.is_some()
                        && let Some(p) = snapshot_path
                    {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    JsonValue::object(vec![
                        (
                            "skill_node_id",
                            rep.skill_node_id
                                .map_or(JsonValue::Null, |id| JsonValue::String(id.to_string())),
                        ),
                        ("skill_title", JsonValue::String(rep.skill_title)),
                        (
                            "sources_synthesized",
                            JsonValue::Number(rep.sources_synthesized as f64),
                        ),
                        (
                            "rules_extracted",
                            JsonValue::Number(rep.rules_extracted as f64),
                        ),
                        (
                            "pitfalls_extracted",
                            JsonValue::Number(rep.pitfalls_extracted as f64),
                        ),
                        (
                            "examples_extracted",
                            JsonValue::Number(rep.examples_extracted as f64),
                        ),
                        ("shield_passed", JsonValue::Bool(rep.shield_passed)),
                        ("shacl_passed", JsonValue::Bool(rep.shacl_passed)),
                        (
                            "rendered_skill_md",
                            JsonValue::String(rep.rendered_skill_md),
                        ),
                    ])
                    .to_json_string()
                }
                Err(e) => format!("wiki_skill_factory error: {e}"),
            }
        }
        "wiki_binary_cache" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("save");
            let raw_path = args
                .and_then(|a| a.field("path"))
                .and_then(JsonValue::as_str)
                .unwrap_or(".agent_wiki/store.awbin");
            let ws_root = mcp_workspace_root(snapshot_path);
            match resolve_confined_workspace_path(&ws_root, raw_path) {
                Err(e) => format!("wiki_binary_cache sandbox error: {e}"),
                Ok(safe_path) => match action {
                    "load" => match load_binary_snapshot(&safe_path) {
                        Ok((loaded_store, loaded_manifest, loaded_canvases, _info)) => {
                            *store = loaded_store;
                            *manifest = loaded_manifest;
                            *working_canvases = loaded_canvases;
                            JsonValue::object(vec![
                                ("loaded", JsonValue::Bool(true)),
                                ("nodes", JsonValue::Number(store.node_count() as f64)),
                                ("edges", JsonValue::Number(store.edge_count() as f64)),
                                ("canvases", JsonValue::Number(working_canvases.len() as f64)),
                            ])
                            .to_json_string()
                        }
                        Err(e) => format!("wiki_binary_cache load error: {e}"),
                    },
                    _ => {
                        match save_binary_snapshot(store, manifest, working_canvases, &safe_path) {
                            Ok(info) => JsonValue::object(vec![
                                ("saved", JsonValue::Bool(true)),
                                ("bytes", JsonValue::Number(info.bytes as f64)),
                                ("dict_entries", JsonValue::Number(info.dict_entries as f64)),
                                (
                                    "canvases_count",
                                    JsonValue::Number(info.canvases_count as f64),
                                ),
                                ("sha256_hex", JsonValue::String(info.sha256_hex)),
                            ])
                            .to_json_string(),
                            Err(e) => format!("wiki_binary_cache save error: {e}"),
                        }
                    }
                },
            }
        }
        "wiki_poem_receipt" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("audit");
            match action {
                "issue" => {
                    let tool_name = args
                        .and_then(|a| a.field("tool_name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("mcp_tool");
                    let command = args
                        .and_then(|a| a.field("command"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let output = args
                        .and_then(|a| a.field("output"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let exit_code = args
                        .and_then(|a| a.field("exit_code"))
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(0.0) as i32;
                    let key_seed = args
                        .and_then(|a| a.field("key"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("agent-wiki-poem-key");
                    let kp = Ed25519Keypair::from_passphrase(key_seed.as_bytes());
                    let rec = issue_execution_receipt(
                        store, tool_name, command, output, exit_code, &kp, now,
                    );
                    if let Some(nid) = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                    {
                        attach_receipt_to_node(store, nid, &rec.receipt_id);
                    }
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    rec.to_json().to_json_string()
                }
                "verify" => {
                    let rid = args
                        .and_then(|a| a.field("receipt_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let valid = store
                        .execution_receipt(rid)
                        .is_some_and(|r| verify_execution_receipt(store, r));
                    JsonValue::object(vec![
                        ("receipt_id", JsonValue::String(rid.to_string())),
                        ("valid", JsonValue::Bool(valid)),
                    ])
                    .to_json_string()
                }
                _ => {
                    if let Some(nid) = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                    {
                        audit_forged_reasoning(store, nid).map_or_else(
                            || format!("node `{nid}` not found"),
                            |v| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(v.node_id.to_string())),
                                    (
                                        "claims_prior_verification",
                                        JsonValue::Bool(v.claims_prior_verification),
                                    ),
                                    ("has_valid_receipt", JsonValue::Bool(v.has_valid_receipt)),
                                    ("is_forged_risk", JsonValue::Bool(v.is_forged_risk)),
                                    ("reason", JsonValue::String(v.reason)),
                                ])
                                .to_json_string()
                            },
                        )
                    } else {
                        let forged: Vec<JsonValue> = store
                            .nodes()
                            .filter_map(|n| audit_forged_reasoning(store, n.id))
                            .filter(|v| v.is_forged_risk)
                            .map(|v| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(v.node_id.to_string())),
                                    ("reason", JsonValue::String(v.reason)),
                                ])
                            })
                            .collect();
                        JsonValue::object(vec![
                            (
                                "receipts_count",
                                JsonValue::Number(store.execution_receipts().len() as f64),
                            ),
                            ("forged_risks", JsonValue::Array(forged)),
                        ])
                        .to_json_string()
                    }
                }
            }
        }
        "wiki_mind_guard" => {
            let intent = args
                .and_then(|a| a.field("root_intent"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let min_align = args
                .and_then(|a| a.field("min_intent_alignment"))
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.25);
            let explicit_ids = id_list(args.and_then(|a| a.field("node_ids")));
            let ids = if explicit_ids.is_empty() {
                let top_k = args
                    .and_then(|a| a.field("top_k"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(8) as usize;
                let req = QueryRequest::current(intent, now).with_top_k(top_k);
                engine
                    .search(store, &req)
                    .ranked
                    .into_iter()
                    .map(|h| h.node_id)
                    .collect()
            } else {
                explicit_ids
            };
            let cfg = MindConfig {
                min_intent_alignment: min_align,
                ..MindConfig::default()
            };
            let rep = screen_retrieved_with_mind(store, intent, &ids, &cfg);
            JsonValue::object(vec![
                (
                    "allowed",
                    JsonValue::Array(
                        rep.allowed_ids
                            .into_iter()
                            .map(|id| JsonValue::String(id.to_string()))
                            .collect(),
                    ),
                ),
                ("farma_blocked", JsonValue::Number(rep.farma_blocked as f64)),
                (
                    "hijack_blocked",
                    JsonValue::Number(rep.hijack_blocked as f64),
                ),
                (
                    "blocked",
                    JsonValue::Array(
                        rep.blocked
                            .into_iter()
                            .map(|d| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(d.node_id.to_string())),
                                    ("risk_score", JsonValue::Number(d.risk_score)),
                                    ("reason", JsonValue::String(d.reason)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ])
            .to_json_string()
        }
        "wiki_prospective_index" => {
            let max_triggers = args
                .and_then(|a| a.field("max_triggers"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(6) as usize;
            let targets: Vec<crate::model::NodeId> = if let Some(nid) = args
                .and_then(|a| a.field("node_id"))
                .and_then(parse_node_id)
            {
                vec![nid]
            } else {
                store
                    .nodes()
                    .filter(|n| n.status == crate::model::NodeStatus::Active)
                    .map(|n| n.id)
                    .collect()
            };
            let mut total_added = 0_usize;
            let mut updated_nodes = 0_usize;
            for nid in targets {
                if let Ok(rep) = apply_prospective_indexing(store, nid, max_triggers)
                    && !rep.triggers_added.is_empty()
                {
                    total_added += rep.triggers_added.len();
                    updated_nodes += 1;
                }
            }
            if total_added > 0
                && let Some(p) = snapshot_path
            {
                let _ = save_full_snapshot(store, manifest, p);
            }
            JsonValue::object(vec![
                ("updated_nodes", JsonValue::Number(updated_nodes as f64)),
                ("triggers_added", JsonValue::Number(total_added as f64)),
            ])
            .to_json_string()
        }
        "wiki_jit_ask" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let cfg = JitRetrieveConfig {
                token_budget: args
                    .and_then(|a| a.field("token_budget"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(1_200) as usize,
                aot_confidence_threshold: args
                    .and_then(|a| a.field("aot_confidence_threshold"))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.60),
                project_scope: args
                    .and_then(|a| a.field("project_scope"))
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
                node_set: args
                    .and_then(|a| a.field("node_set"))
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
                ..JitRetrieveConfig::default()
            };
            let mut tmp_wiki = crate::AgentWiki {
                store: store.clone(),
                engine: engine.clone(),
                sync_manifest: manifest.clone(),
                ccr: ccr.clone(),
                ..crate::AgentWiki::new()
            };
            let res = jit_retrieve_or_fallback(&mut tmp_wiki, query, &cfg, now);
            JsonValue::object(vec![
                ("used_jit_fallback", JsonValue::Bool(res.used_jit_fallback)),
                ("aot_confidence", JsonValue::Number(res.aot_confidence)),
                ("aot_hits", JsonValue::Number(res.aot_hits as f64)),
                ("forest_hits", JsonValue::Number(res.forest_hits as f64)),
                ("ccr_recovered", JsonValue::Number(res.ccr_recovered as f64)),
                ("rendered", JsonValue::String(res.rendered)),
            ])
            .to_json_string()
        }
        "wiki_memskill_evolve" => {
            let domain = args
                .and_then(|a| a.field("domain"))
                .and_then(JsonValue::as_str)
                .unwrap_or("default");
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("security review");
            let expected = args
                .and_then(|a| a.field("expected_node_id"))
                .and_then(parse_node_id)
                .or_else(|| store.nodes().next().map(|n| n.id));
            let must_block = id_list(args.and_then(|a| a.field("must_block_ids")));
            if let Some(exp_id) = expected {
                let mut tmp_wiki = crate::AgentWiki {
                    store: store.clone(),
                    engine: engine.clone(),
                    sync_manifest: manifest.clone(),
                    ccr: ccr.clone(),
                    ..crate::AgentWiki::new()
                };
                let case = MemSkillEvalCase {
                    query: query.to_string(),
                    expected_node_id: exp_id,
                    must_block_ids: must_block,
                };
                match evolve_memory_policy(&mut tmp_wiki, domain, &[case], now) {
                    Ok(rep) => {
                        if rep.promoted {
                            *store = tmp_wiki.store;
                            if let Some(p) = snapshot_path {
                                let _ = save_full_snapshot(store, manifest, p);
                            }
                        }
                        JsonValue::object(vec![
                            ("promoted", JsonValue::Bool(rep.promoted)),
                            ("baseline_score", JsonValue::Number(rep.baseline_score)),
                            ("evolved_score", JsonValue::Number(rep.evolved_score)),
                            (
                                "policy_node_id",
                                rep.policy_node_id.map_or(JsonValue::Null, |id| {
                                    JsonValue::String(id.to_string())
                                }),
                            ),
                            (
                                "prospective_indexing",
                                JsonValue::Bool(rep.best_params.enable_prospective_indexing),
                            ),
                            (
                                "mind_guard",
                                JsonValue::Bool(rep.best_params.enable_mind_guard),
                            ),
                        ])
                        .to_json_string()
                    }
                    Err(e) => format!("wiki_memskill_evolve error: {e}"),
                }
            } else {
                "wiki_memskill_evolve requires at least one node in store".to_string()
            }
        }
        "wiki_decision" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            match action {
                "record" => {
                    let cat = args
                        .and_then(|a| a.field("category"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("architecture");
                    let title = args
                        .and_then(|a| a.field("title"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("Decision");
                    let ctx = args
                        .and_then(|a| a.field("context"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let chosen = args
                        .and_then(|a| a.field("chosen_action"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let rationale = args
                        .and_then(|a| a.field("rationale"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let outcome = DecisionOutcome::parse_str(
                        args.and_then(|a| a.field("outcome"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("pending"),
                    );
                    let draft = DecisionDraft::new(cat, title, ctx, chosen, rationale)
                        .with_rejected(str_list(
                            args.and_then(|a| a.field("rejected_alternatives")),
                        ))
                        .with_rules(str_list(args.and_then(|a| a.field("rules_evaluated"))))
                        .with_evidence(id_list(args.and_then(|a| a.field("evidence_nodes"))))
                        .with_outcome(outcome);
                    let rec = store.decisions_mut().record_decision(draft, now);
                    if let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    rec.to_json().to_json_string()
                }
                "link" => {
                    let cause = args
                        .and_then(|a| a.field("cause_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let effect = args
                        .and_then(|a| a.field("effect_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let ok = store.decisions_mut().add_causal_link(cause, effect);
                    if ok && let Some(p) = snapshot_path {
                        let _ = save_full_snapshot(store, manifest, p);
                    }
                    JsonValue::object(vec![("linked", JsonValue::Bool(ok))]).to_json_string()
                }
                "precedents" => {
                    let q = args
                        .and_then(|a| a.field("query"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let cat = args
                        .and_then(|a| a.field("category"))
                        .and_then(JsonValue::as_str);
                    let top_k = args
                        .and_then(|a| a.field("top_k"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(5) as usize;
                    let hits = store
                        .decisions()
                        .find_similar_decisions(q, cat, None, top_k);
                    let arr: Vec<JsonValue> = hits
                        .into_iter()
                        .map(|h| {
                            JsonValue::object(vec![
                                ("decision_id", JsonValue::String(h.decision_id)),
                                ("title", JsonValue::String(h.title)),
                                ("outcome", JsonValue::String(h.outcome.as_str().to_string())),
                                ("similarity", JsonValue::Number(h.similarity)),
                                (
                                    "is_cautionary_warning",
                                    JsonValue::Bool(h.is_cautionary_warning),
                                ),
                                ("guidance", JsonValue::String(h.guidance)),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![("precedents", JsonValue::Array(arr))]).to_json_string()
                }
                "trace" => {
                    let did = args
                        .and_then(|a| a.field("decision_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let depth = args
                        .and_then(|a| a.field("max_depth"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(3) as usize;
                    store
                        .decisions()
                        .trace_decision_causality(did, depth)
                        .map_or_else(|| format!("decision `{did}` not found"), |tr| tr.rendered)
                }
                "allen" => {
                    let did = args
                        .and_then(|a| a.field("anchor_id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let rels: Vec<AllenRelation> =
                        str_list(args.and_then(|a| a.field("relations")))
                            .iter()
                            .filter_map(|s| AllenRelation::parse_str(s))
                            .collect();
                    let allowed = if rels.is_empty() {
                        vec![
                            AllenRelation::Before,
                            AllenRelation::Meets,
                            AllenRelation::Overlaps,
                            AllenRelation::During,
                        ]
                    } else {
                        rels
                    };
                    let hits: Vec<JsonValue> = store
                        .decisions()
                        .query_by_allen(did, &allowed)
                        .into_iter()
                        .map(|(rec, rel)| {
                            JsonValue::object(vec![
                                ("decision_id", JsonValue::String(rec.decision_id.clone())),
                                ("title", JsonValue::String(rec.title.clone())),
                                (
                                    "allen_relation",
                                    JsonValue::String(rel.as_str().to_string()),
                                ),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![("matches", JsonValue::Array(hits))]).to_json_string()
                }
                _ => store.decisions().to_json().to_json_string(),
            }
        }
        "wiki_datalog" => {
            let program = args
                .and_then(|a| a.field("program"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let query_pred = args
                .and_then(|a| a.field("query_predicate"))
                .and_then(JsonValue::as_str);
            let max_derived = args
                .and_then(|a| a.field("max_derived"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(5_000) as usize;
            match parse_datalog_rules(program)
                .and_then(|rules| evaluate_datalog(store, &rules, &[], now, max_derived))
            {
                Ok(rep) => {
                    let facts = query_pred
                        .map_or_else(|| rep.derived_facts.clone(), |p| rep.query_predicate(p));
                    let proof = facts.first().map_or_default(|f| rep.explain_fact(f, 5));
                    let arr: Vec<JsonValue> = facts
                        .into_iter()
                        .take(100)
                        .map(|f| JsonValue::String(f.display()))
                        .collect();
                    JsonValue::object(vec![
                        ("edb_facts", JsonValue::Number(rep.edb_fact_count as f64)),
                        (
                            "derived_count",
                            JsonValue::Number(rep.derived_facts.len() as f64),
                        ),
                        ("iterations", JsonValue::Number(rep.iterations as f64)),
                        ("truncated", JsonValue::Bool(rep.truncated)),
                        ("facts", JsonValue::Array(arr)),
                        ("sample_proof", JsonValue::String(proof)),
                    ])
                    .to_json_string()
                }
                Err(e) => format!("wiki_datalog error: {e}"),
            }
        }
        "wiki_assert_edge" => {
            let subj = args
                .and_then(|a| a.field("subject_id"))
                .and_then(parse_node_id);
            let obj = args
                .and_then(|a| a.field("object_id"))
                .and_then(parse_node_id);
            let label = args
                .and_then(|a| a.field("label"))
                .and_then(JsonValue::as_str)
                .unwrap_or("related");
            let kind = match args
                .and_then(|a| a.field("kind"))
                .and_then(JsonValue::as_str)
                .unwrap_or("fact_relation")
            {
                "supports" => EdgeKind::Supports,
                "wiki_link" => EdgeKind::WikiLink,
                "code_calls" => EdgeKind::CodeCalls,
                "code_imports" => EdgeKind::CodeImports,
                _ => EdgeKind::FactRelation,
            };
            if let (Some(s), Some(o)) = (subj, obj) {
                match store.assert_exclusive_hyperedge(
                    kind,
                    label,
                    s,
                    o,
                    1.0,
                    Opinion::default(),
                    now,
                    now,
                ) {
                    Ok((eid, inv)) => {
                        if let Some(p) = snapshot_path {
                            let _ = save_full_snapshot(store, manifest, p);
                        }
                        JsonValue::object(vec![
                            ("edge_id", JsonValue::String(eid.to_string())),
                            (
                                "invalidated_edges",
                                JsonValue::Array(
                                    inv.into_iter()
                                        .map(|e| JsonValue::String(e.to_string()))
                                        .collect(),
                                ),
                            ),
                        ])
                        .to_json_string()
                    }
                    Err(e) => format!("wiki_assert_edge error: {e}"),
                }
            } else {
                "wiki_assert_edge requires `subject_id` and `object_id`".to_string()
            }
        }
        "wiki_postprocess" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("auto_merge");
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(8) as usize;
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let mut req = QueryRequest::current(query, now).with_top_k(top_k);
            if let Some(a) = agent {
                req = req.with_agent_id(a);
            }
            if let Some(fid) = args
                .and_then(|a| a.field("focus_node"))
                .and_then(parse_node_id)
            {
                req = req.with_focus_node(fid);
            }
            if let Some(rec) = args
                .and_then(|a| a.field("recipe"))
                .and_then(JsonValue::as_str)
            {
                req = req.with_recipe(SearchRecipe::parse_str(rec));
            }
            let res = engine.search(store, &req);
            if mode == "sentence_window" {
                let rad = args
                    .and_then(|a| a.field("window_radius"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(1) as usize;
                let wins = expand_sentence_windows(store, &res.ranked, rad, agent, now);
                let arr: Vec<JsonValue> = wins
                    .into_iter()
                    .map(|w| {
                        JsonValue::object(vec![
                            (
                                "core_node_id",
                                JsonValue::String(w.core_node_id.to_string()),
                            ),
                            ("score", JsonValue::Number(w.score)),
                            ("before_count", JsonValue::Number(w.before_ids.len() as f64)),
                            ("after_count", JsonValue::Number(w.after_ids.len() as f64)),
                            ("expanded_text", JsonValue::String(w.expanded_text)),
                        ])
                    })
                    .collect();
                JsonValue::object(vec![("windows", JsonValue::Array(arr))]).to_json_string()
            } else {
                let ratio = args
                    .and_then(|a| a.field("merge_ratio"))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.50);
                let min_c = args
                    .and_then(|a| a.field("min_children"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(2) as usize;
                let rep = auto_merge_parent_sections(store, &res.ranked, ratio, min_c, agent, now);
                let arr: Vec<JsonValue> = rep
                    .hits
                    .into_iter()
                    .map(|h| {
                        JsonValue::object(vec![
                            ("node_id", JsonValue::String(h.node_id.to_string())),
                            ("kind", JsonValue::String(h.kind.as_str().to_string())),
                            ("score", JsonValue::Number(h.score)),
                        ])
                    })
                    .collect();
                JsonValue::object(vec![
                    (
                        "parents_merged",
                        JsonValue::Number(rep.parents_merged as f64),
                    ),
                    (
                        "children_absorbed",
                        JsonValue::Number(rep.children_absorbed as f64),
                    ),
                    ("hits", JsonValue::Array(arr)),
                ])
                .to_json_string()
            }
        }
        "wiki_facets_scroll" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let mut req = QueryRequest::current(query, now).with_top_k(store.node_count().max(64));
            if let Some(a) = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str)
            {
                req = req.with_agent_id(a);
            }
            if let Some(fid) = args
                .and_then(|a| a.field("focus_node"))
                .and_then(parse_node_id)
            {
                req = req.with_focus_node(fid);
            }
            if let Some(rec) = args
                .and_then(|a| a.field("recipe"))
                .and_then(JsonValue::as_str)
            {
                req = req.with_recipe(SearchRecipe::parse_str(rec));
            }
            let res = engine.search(store, &req);
            let field_names = str_list(args.and_then(|a| a.field("facets")));
            let fields: Vec<FacetField> = if field_names.is_empty() {
                vec![
                    FacetField::Kind,
                    FacetField::ProjectScope,
                    FacetField::MemoryTier,
                ]
            } else {
                field_names
                    .iter()
                    .map(|s| FacetField::parse_str(s))
                    .collect()
            };
            let facet_rep = compute_facets(store, &res.ranked, &fields);
            let facets_obj = JsonValue::Object(
                facet_rep
                    .buckets
                    .into_iter()
                    .map(|(k, map)| {
                        (
                            k,
                            JsonValue::Object(
                                map.into_iter()
                                    .map(|(bk, cnt)| (bk, JsonValue::Number(cnt as f64)))
                                    .collect(),
                            ),
                        )
                    })
                    .collect(),
            );
            let cursor = args
                .and_then(|a| a.field("cursor"))
                .and_then(JsonValue::as_str)
                .and_then(ScrollCursor::decode);
            let page_size = args
                .and_then(|a| a.field("page_size"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(10) as usize;
            let page = scroll_search_page(&res.ranked, cursor, page_size);
            let group_arr = args
                .and_then(|a| a.field("group_by"))
                .and_then(JsonValue::as_str)
                .map(|gf| {
                    group_hits_by(store, &res.ranked, &FacetField::parse_str(gf), 1)
                        .into_iter()
                        .map(|g| {
                            JsonValue::object(vec![
                                ("group_key", JsonValue::String(g.group_key)),
                                ("total_in_group", JsonValue::Number(g.total_in_group as f64)),
                                ("top_score", JsonValue::Number(g.top_score)),
                            ])
                        })
                        .collect::<Vec<_>>()
                });
            JsonValue::object(vec![
                ("total_hits", JsonValue::Number(facet_rep.total_hits as f64)),
                ("facets", facets_obj),
                (
                    "groups",
                    group_arr.map_or(JsonValue::Null, JsonValue::Array),
                ),
                (
                    "items",
                    JsonValue::Array(
                        page.items
                            .into_iter()
                            .map(|h| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(h.node_id.to_string())),
                                    ("score", JsonValue::Number(h.score)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "next_cursor",
                    page.next_cursor
                        .map_or(JsonValue::Null, |c| JsonValue::String(c.encode())),
                ),
                (
                    "total_remaining",
                    JsonValue::Number(page.total_remaining as f64),
                ),
            ])
            .to_json_string()
        }
        "wiki_exact_search" => {
            const DIM: usize = 64;
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let metric = ExactDistanceMetric::parse_str(
                args.and_then(|a| a.field("metric"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("cosine"),
            );
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(8) as usize;
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            if engine.vector_index.is_empty() && store.node_count() > 0 {
                for node in store.nodes() {
                    if node.status == crate::model::NodeStatus::Active {
                        let v = node.embedding.clone().unwrap_or_else(|| {
                            local_dense_embed(&format!("{} {}", node.title, node.content.full), DIM)
                        });
                        engine.vector_index.upsert(node.id, &v);
                    }
                }
            }
            let qv = local_dense_embed(query, DIM);
            let rep = engine.vector_index.search_exact_verified(
                store,
                &qv,
                metric,
                top_k,
                4,
                agent,
                None,
                now,
                |n| local_dense_embed(&format!("{} {}", n.title, n.content.full), DIM),
            );
            JsonValue::object(vec![
                (
                    "candidates_fetched",
                    JsonValue::Number(rep.candidates_fetched as f64),
                ),
                (
                    "live_filtered_out",
                    JsonValue::Number(rep.live_filtered_out as f64),
                ),
                (
                    "hits",
                    JsonValue::Array(
                        rep.hits
                            .into_iter()
                            .map(|h| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(h.node_id.to_string())),
                                    ("exact_score", JsonValue::Number(f64::from(h.exact_score))),
                                    ("approx_score", JsonValue::Number(f64::from(h.approx_score))),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ])
            .to_json_string()
        }
        "wiki_semantic_layer" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("status");
            match action {
                "ingest_ddl" => {
                    let sql = args
                        .and_then(|a| a.field("sql"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let path = args
                        .and_then(|a| a.field("path"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("inline.sql");
                    let rep = store.semantic_catalog_mut().ingest_sql_ddl(path, sql);
                    if let Some(db) = snapshot_path {
                        let _ = append_wal_op(
                            db,
                            &WalOp::SyncSemanticCatalog(Box::new(store.semantic_catalog().clone())),
                        );
                    }
                    JsonValue::object(vec![
                        (
                            "tables_registered",
                            JsonValue::Number(rep.tables_registered as f64),
                        ),
                        (
                            "foreign_keys_registered",
                            JsonValue::Number(rep.foreign_keys_registered as f64),
                        ),
                        (
                            "draft_terms_created",
                            JsonValue::Number(rep.draft_terms_created as f64),
                        ),
                    ])
                    .to_json_string()
                }
                "compile" => {
                    let mut cat = store.semantic_catalog().clone();
                    let rep = cat.compile_from_store(store);
                    store.set_semantic_catalog(cat);
                    JsonValue::object(vec![
                        (
                            "tables_registered",
                            JsonValue::Number(rep.tables_registered as f64),
                        ),
                        (
                            "foreign_keys_registered",
                            JsonValue::Number(rep.foreign_keys_registered as f64),
                        ),
                    ])
                    .to_json_string()
                }
                "upsert_metric" => {
                    let id = args
                        .and_then(|a| a.field("id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&id)
                        .to_string();
                    let sql_expression = args
                        .and_then(|a| a.field("sql_expression"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let filter_clause = args
                        .and_then(|a| a.field("filter_clause"))
                        .and_then(JsonValue::as_str)
                        .map(ToString::to_string);
                    let required_tables = str_list(args.and_then(|a| a.field("required_tables")));
                    let synonyms = str_list(args.and_then(|a| a.field("synonyms")));
                    let grain = args
                        .and_then(|a| a.field("grain"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let status = args
                        .and_then(|a| a.field("status"))
                        .and_then(JsonValue::as_str)
                        .map_or(CertificationStatus::Draft, CertificationStatus::parse_str);
                    store.semantic_catalog_mut().upsert_metric(CertifiedMetric {
                        id: id.clone(),
                        name: name.clone(),
                        synonyms,
                        description: args
                            .and_then(|a| a.field("description"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("")
                            .to_string(),
                        sql_expression,
                        filter_clause,
                        required_tables,
                        required_columns: Vec::new(),
                        grain,
                        status,
                        certified_by: (status == CertificationStatus::Certified)
                            .then(|| "mcp".to_string()),
                        certified_at: (status == CertificationStatus::Certified).then_some(now),
                    });
                    JsonValue::object(vec![
                        ("status", JsonValue::String("upserted".to_string())),
                        ("metric", JsonValue::String(name)),
                    ])
                    .to_json_string()
                }
                "upsert_term" => {
                    let id = args
                        .and_then(|a| a.field("id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let name = args
                        .and_then(|a| a.field("name"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&id)
                        .to_string();
                    let physical_table = args
                        .and_then(|a| a.field("physical_table"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let physical_columns = str_list(args.and_then(|a| a.field("physical_columns")));
                    let synonyms = str_list(args.and_then(|a| a.field("synonyms")));
                    let status = args
                        .and_then(|a| a.field("status"))
                        .and_then(JsonValue::as_str)
                        .map_or(CertificationStatus::Draft, CertificationStatus::parse_str);
                    store.semantic_catalog_mut().upsert_term(BusinessTerm {
                        id,
                        name: name.clone(),
                        synonyms,
                        description: args
                            .and_then(|a| a.field("description"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("")
                            .to_string(),
                        physical_table,
                        physical_columns,
                        status,
                        owner: None,
                        certified_at: (status == CertificationStatus::Certified).then_some(now),
                    });
                    JsonValue::object(vec![
                        ("status", JsonValue::String("upserted".to_string())),
                        ("term", JsonValue::String(name)),
                    ])
                    .to_json_string()
                }
                "certify_metric" => {
                    let id = args
                        .and_then(|a| a.field("id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let by = args
                        .and_then(|a| a.field("certified_by"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("operator");
                    let ok = store.semantic_catalog_mut().certify_metric(id, by, now);
                    JsonValue::object(vec![
                        ("certified", JsonValue::Bool(ok)),
                        ("id", JsonValue::String(id.to_string())),
                    ])
                    .to_json_string()
                }
                "plan_join" => {
                    let tables = str_list(args.and_then(|a| a.field("tables")));
                    let refs: Vec<&str> = tables.iter().map(String::as_str).collect();
                    let plan = store.semantic_catalog().plan_join_path(&refs);
                    let warns: Vec<JsonValue> = plan
                        .warnings
                        .iter()
                        .map(|w| match w {
                            JoinWarning::FanOutTrap {
                                hub_table,
                                branches,
                            } => JsonValue::object(vec![
                                ("kind", JsonValue::String("fan_out_trap".to_string())),
                                ("hub_table", JsonValue::String(hub_table.clone())),
                                (
                                    "branches",
                                    JsonValue::Array(
                                        branches.iter().cloned().map(JsonValue::String).collect(),
                                    ),
                                ),
                            ]),
                            JoinWarning::AmbiguousMultiPath {
                                from,
                                to,
                                alternative_count,
                            } => JsonValue::object(vec![
                                (
                                    "kind",
                                    JsonValue::String("ambiguous_multi_path".to_string()),
                                ),
                                ("from", JsonValue::String(from.clone())),
                                ("to", JsonValue::String(to.clone())),
                                (
                                    "alternative_count",
                                    JsonValue::Number(*alternative_count as f64),
                                ),
                            ]),
                            JoinWarning::ManyToManyJoin {
                                left_table,
                                right_table,
                            } => JsonValue::object(vec![
                                ("kind", JsonValue::String("many_to_many".to_string())),
                                ("left_table", JsonValue::String(left_table.clone())),
                                ("right_table", JsonValue::String(right_table.clone())),
                            ]),
                        })
                        .collect();
                    JsonValue::object(vec![
                        ("connected", JsonValue::Bool(plan.connected)),
                        (
                            "root_table",
                            plan.root_table.map_or(JsonValue::Null, JsonValue::String),
                        ),
                        (
                            "tables_in_plan",
                            JsonValue::Array(
                                plan.tables_in_plan
                                    .into_iter()
                                    .map(JsonValue::String)
                                    .collect(),
                            ),
                        ),
                        (
                            "disconnected_tables",
                            JsonValue::Array(
                                plan.disconnected_tables
                                    .into_iter()
                                    .map(JsonValue::String)
                                    .collect(),
                            ),
                        ),
                        ("warnings", JsonValue::Array(warns)),
                        (
                            "rendered_sql_joins",
                            JsonValue::String(plan.rendered_sql_joins),
                        ),
                    ])
                    .to_json_string()
                }
                _ => store.semantic_catalog().to_json().to_json_string(),
            }
        }
        "wiki_check_answerable" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let concepts = str_list(args.and_then(|a| a.field("concepts")));
            let require_certified = args
                .and_then(|a| a.field("require_certified_metrics"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let rep =
                store
                    .semantic_catalog()
                    .check_answerable(query, &concepts, require_certified);
            JsonValue::object(vec![
                (
                    "verdict",
                    JsonValue::String(rep.verdict.as_str().to_string()),
                ),
                ("reason", JsonValue::String(rep.reason)),
                (
                    "matched_metrics",
                    JsonValue::Array(
                        rep.matched_metrics
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "matched_terms",
                    JsonValue::Array(
                        rep.matched_terms
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "matched_tables",
                    JsonValue::Array(
                        rep.matched_tables
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "missing_concepts",
                    JsonValue::Array(
                        rep.missing_concepts
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "uncertified_metrics",
                    JsonValue::Array(
                        rep.uncertified_metrics
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "suggestions",
                    JsonValue::Array(rep.suggestions.into_iter().map(JsonValue::String).collect()),
                ),
                (
                    "rendered_sql_joins",
                    rep.join_plan
                        .map_or(JsonValue::Null, |p| JsonValue::String(p.rendered_sql_joins)),
                ),
            ])
            .to_json_string()
        }
        "wiki_mental_model" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            match action {
                "compile" => {
                    let id = args
                        .and_then(|a| a.field("id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("default_model");
                    let title = args
                        .and_then(|a| a.field("title"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or(id);
                    let standing_query = args
                        .and_then(|a| a.field("standing_query"))
                        .or_else(|| args.and_then(|a| a.field("query")))
                        .and_then(JsonValue::as_str)
                        .unwrap_or(title);
                    let tags = str_list(args.and_then(|a| a.field("tags")));
                    let project = args
                        .and_then(|a| a.field("project_scope"))
                        .and_then(JsonValue::as_str)
                        .map(ToString::to_string);
                    let disp_name = args
                        .and_then(|a| a.field("disposition"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("balanced");
                    let disp = DispositionProfile::parse_preset(disp_name);
                    let model = compile_mental_model(
                        store,
                        engine,
                        id,
                        title,
                        standing_query,
                        tags,
                        project,
                        disp,
                        now,
                    );
                    JsonValue::object(vec![
                        ("id", JsonValue::String(model.id)),
                        (
                            "status",
                            JsonValue::String(model.status.as_str().to_string()),
                        ),
                        ("disposition", JsonValue::String(model.disposition.name)),
                        (
                            "backing_nodes",
                            JsonValue::Number(model.backing_nodes.len() as f64),
                        ),
                        (
                            "backing_evidence_sha256",
                            JsonValue::String(model.backing_evidence_sha256),
                        ),
                        ("summary", JsonValue::String(model.summary)),
                    ])
                    .to_json_string()
                }
                "read" => {
                    let id = args
                        .and_then(|a| a.field("id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let auto_refresh = args
                        .and_then(|a| a.field("auto_refresh"))
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(true);
                    match read_or_refresh_mental_model(store, engine, id, auto_refresh, now) {
                        Some(res) => JsonValue::object(vec![
                            ("id", JsonValue::String(res.model.id)),
                            (
                                "status",
                                JsonValue::String(res.model.status.as_str().to_string()),
                            ),
                            ("cache_hit", JsonValue::Bool(res.cache_hit)),
                            ("was_refreshed", JsonValue::Bool(res.was_refreshed)),
                            (
                                "stale_reason",
                                res.stale_reason.map_or(JsonValue::Null, JsonValue::String),
                            ),
                            ("read_hits", JsonValue::Number(res.model.read_hits as f64)),
                            (
                                "refresh_count",
                                JsonValue::Number(res.model.refresh_count as f64),
                            ),
                            ("summary", JsonValue::String(res.model.summary)),
                        ])
                        .to_json_string(),
                        None => JsonValue::object(vec![(
                            "error",
                            JsonValue::String(format!("mental model `{id}` not found")),
                        )])
                        .to_json_string(),
                    }
                }
                "refresh_stale" => {
                    let ids = refresh_stale_mental_models(store, engine, now);
                    JsonValue::object(vec![
                        ("refreshed_count", JsonValue::Number(ids.len() as f64)),
                        (
                            "refreshed_ids",
                            JsonValue::Array(ids.into_iter().map(JsonValue::String).collect()),
                        ),
                    ])
                    .to_json_string()
                }
                _ => store.mental_models().to_json().to_json_string(),
            }
        }
        "wiki_causal_chains" => {
            if let Some(src_raw) = args
                .and_then(|a| a.field("source_node"))
                .and_then(parse_node_id)
            {
                let target_node = args
                    .and_then(|a| a.field("target_node"))
                    .and_then(parse_node_id);
                let max_depth = args
                    .and_then(|a| a.field("max_depth"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(5) as usize;
                let require_temporal = args
                    .and_then(|a| a.field("require_temporal_consistency"))
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true);
                let disposition = args
                    .and_then(|a| a.field("disposition"))
                    .and_then(JsonValue::as_str)
                    .map(DispositionProfile::parse_preset);
                let cfg = CausalChainConfig {
                    max_depth,
                    require_temporal_consistency: require_temporal,
                    disposition,
                    now,
                    ..CausalChainConfig::default()
                };
                let rep = trace_causal_chains(store, src_raw, target_node, &cfg);
                let chains_json: Vec<JsonValue> = rep
                    .chains
                    .into_iter()
                    .map(|c| {
                        JsonValue::object(vec![
                            (
                                "nodes",
                                JsonValue::Array(
                                    c.nodes
                                        .into_iter()
                                        .map(|n| JsonValue::String(n.to_string()))
                                        .collect(),
                                ),
                            ),
                            ("total_score", JsonValue::Number(c.total_score)),
                            ("temporally_valid", JsonValue::Bool(c.temporally_valid)),
                            (
                                "hops",
                                JsonValue::Array(
                                    c.hops
                                        .into_iter()
                                        .map(|h| {
                                            JsonValue::object(vec![
                                                ("from", JsonValue::String(h.from.to_string())),
                                                ("to", JsonValue::String(h.to.to_string())),
                                                ("label", JsonValue::String(h.label)),
                                                (
                                                    "allen_relation",
                                                    JsonValue::String(
                                                        h.allen_relation.as_str().to_string(),
                                                    ),
                                                ),
                                                ("belief", JsonValue::Number(h.belief)),
                                            ])
                                        })
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect();
                let anchors_json: Vec<JsonValue> = rep
                    .symbolic_anchors
                    .into_iter()
                    .map(|a| {
                        JsonValue::object(vec![
                            ("node_id", JsonValue::String(a.node_id.to_string())),
                            ("title", JsonValue::String(a.title)),
                            ("anchor", JsonValue::String(a.anchor)),
                            ("hop_distance", JsonValue::Number(a.hop_distance as f64)),
                        ])
                    })
                    .collect();
                JsonValue::object(vec![
                    (
                        "source_node",
                        JsonValue::String(rep.source_node.to_string()),
                    ),
                    (
                        "pruned_anachronistic_hops",
                        JsonValue::Number(rep.pruned_anachronistic_hops as f64),
                    ),
                    ("pruned_cycles", JsonValue::Number(rep.pruned_cycles as f64)),
                    ("chains", JsonValue::Array(chains_json)),
                    ("symbolic_anchors", JsonValue::Array(anchors_json)),
                ])
                .to_json_string()
            } else {
                JsonValue::object(vec![(
                    "error",
                    JsonValue::String(
                        "wiki_causal_chains requires `source_node` (e.g. `N1`)".to_string(),
                    ),
                )])
                .to_json_string()
            }
        }
        "wiki_extract_template" => {
            let tpl_arg = args
                .and_then(|a| a.field("template"))
                .and_then(JsonValue::as_str)
                .unwrap_or("list");
            if tpl_arg == "list" {
                let names: Vec<JsonValue> = builtin_domain_templates()
                    .into_iter()
                    .map(|t| {
                        JsonValue::object(vec![
                            ("name", JsonValue::String(t.name)),
                            (
                                "auto_type",
                                JsonValue::String(t.auto_type.as_str().to_string()),
                            ),
                            ("description", JsonValue::String(t.description)),
                        ])
                    })
                    .collect();
                JsonValue::object(vec![("templates", JsonValue::Array(names))]).to_json_string()
            } else {
                let title = args
                    .and_then(|a| a.field("title"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("Extracted Record");
                let text = args
                    .and_then(|a| a.field("text"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let tpl_res = if let Some(b) = find_builtin_template(tpl_arg) {
                    Ok(b)
                } else {
                    parse_domain_templates_yaml(tpl_arg).map(|mut v| v.remove(0))
                };
                match tpl_res {
                    Ok(tpl) => {
                        let rep = extract_with_template(store, &tpl, title, text, now);
                        JsonValue::object(vec![
                            ("template", JsonValue::String(rep.template_name)),
                            (
                                "record_node",
                                JsonValue::String(rep.record_node.to_string()),
                            ),
                            (
                                "hyperedge_arity",
                                JsonValue::Number(rep.hyperedge_arity as f64),
                            ),
                            (
                                "slots_extracted",
                                JsonValue::Number(rep.extracted_slots.len() as f64),
                            ),
                            (
                                "missing_required_slots",
                                JsonValue::Array(
                                    rep.missing_required_slots
                                        .into_iter()
                                        .map(JsonValue::String)
                                        .collect(),
                                ),
                            ),
                            (
                                "geo_location",
                                rep.extracted_geo
                                    .as_ref()
                                    .map_or(JsonValue::Null, crate::model::GeoLocation::to_json),
                            ),
                        ])
                        .to_json_string()
                    }
                    Err(err) => {
                        JsonValue::object(vec![("error", JsonValue::String(err.to_string()))])
                            .to_json_string()
                    }
                }
            }
        }
        "wiki_spatial_search" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let lat = args
                .and_then(|a| a.field("lat"))
                .and_then(JsonValue::as_f64);
            let lon = args
                .and_then(|a| a.field("lon"))
                .and_then(JsonValue::as_f64);
            let radius_km = args
                .and_then(|a| a.field("radius_km"))
                .and_then(JsonValue::as_f64);
            let region = args
                .and_then(|a| a.field("region"))
                .and_then(JsonValue::as_str);
            let zone = args
                .and_then(|a| a.field("zone"))
                .and_then(JsonValue::as_str);
            let top_k = args
                .and_then(|a| a.field("top_k"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(10) as usize;

            let mut clauses = Vec::new();
            if let (Some(la), Some(lo), Some(rk)) = (lat, lon, radius_km) {
                clauses.push(MetadataFilter::GeoWithinRadius {
                    lat: la,
                    lon: lo,
                    radius_km: rk.max(0.0),
                });
            }
            if let Some(r) = region
                && !r.trim().is_empty()
            {
                clauses.push(MetadataFilter::Eq {
                    field: "region".to_string(),
                    value: crate::retrieval::FilterValue::String(r.trim().to_string()),
                });
            }
            if let Some(z) = zone
                && !z.trim().is_empty()
            {
                clauses.push(MetadataFilter::Eq {
                    field: "zone".to_string(),
                    value: crate::retrieval::FilterValue::String(z.trim().to_string()),
                });
            }
            let mut req = QueryRequest::current(query, now);
            req.top_k = top_k.max(1);
            if !clauses.is_empty() {
                req.metadata_filter = Some(if clauses.len() == 1 {
                    clauses.remove(0)
                } else {
                    MetadataFilter::And(clauses)
                });
            }
            let res = engine.search_cached(store, &req);
            let hits: Vec<JsonValue> = res
                .ranked
                .into_iter()
                .map(|h| {
                    let node = store.node(h.node_id);
                    let dist = match (lat, lon, node.and_then(|n| n.geo_location.as_ref())) {
                        (Some(la), Some(lo), Some(g)) => g
                            .distance_km(la, lo)
                            .map_or(JsonValue::Null, JsonValue::Number),
                        _ => JsonValue::Null,
                    };
                    JsonValue::object(vec![
                        ("node_id", JsonValue::String(h.node_id.to_string())),
                        (
                            "title",
                            JsonValue::String(node.map_or("", |n| n.title.as_str()).to_string()),
                        ),
                        ("score", JsonValue::Number(h.score)),
                        ("distance_km", dist),
                        (
                            "geo_location",
                            node.and_then(|n| n.geo_location.as_ref())
                                .map_or(JsonValue::Null, crate::model::GeoLocation::to_json),
                        ),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("count", JsonValue::Number(hits.len() as f64)),
                ("hits", JsonValue::Array(hits)),
            ])
            .to_json_string()
        }
        "wiki_embed_presets" => {
            let presets: Vec<JsonValue> = EmbeddingModelPreset::all()
                .iter()
                .map(|p| p.spec_to_json())
                .collect();
            JsonValue::object(vec![
                ("count", JsonValue::Number(presets.len() as f64)),
                (
                    "remote_embedder_attached",
                    JsonValue::Bool(engine.remote_embedder.is_some()),
                ),
                (
                    "remote_embedder_preset",
                    engine
                        .remote_embedder
                        .as_ref()
                        .map_or(JsonValue::Null, |e| {
                            JsonValue::String(e.preset.as_str().to_string())
                        }),
                ),
                (
                    "local_m2v_attached",
                    JsonValue::Bool(engine.local_embedder.is_some()),
                ),
                (
                    "julia_attached",
                    JsonValue::Bool(engine.julia_client.is_some()),
                ),
                (
                    "rabitq_vectors",
                    JsonValue::Number(engine.rabitq_index.len() as f64),
                ),
                ("presets", JsonValue::Array(presets)),
            ])
            .to_json_string()
        }
        "wiki_embed_index" => {
            let preset = args
                .and_then(|a| a.field("preset"))
                .and_then(JsonValue::as_str)
                .map_or(
                    EmbeddingModelPreset::JinaV5Nano,
                    EmbeddingModelPreset::parse_str,
                );
            let url_opt = args
                .and_then(|a| a.field("url"))
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .or_else(|| std::env::var("AGENT_WIKI_EMBED_URL").ok());

            let Some(url) = url_opt else {
                return rpc_text_response(
                    JsonValue::object(vec![
                        ("ok", JsonValue::Bool(false)),
                        (
                            "error",
                            JsonValue::String(
                                "Provide `url` (e.g. http://127.0.0.1:8080) or set AGENT_WIKI_EMBED_URL"
                                    .to_string(),
                            ),
                        ),
                    ])
                    .to_json_string(),
                );
            };
            let mut emb = LocalModelEmbedder::llama_cpp(url, preset);
            if let Some(m) = args
                .and_then(|a| a.field("model"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                emb.model = m.trim().to_string();
            }
            if let Some(d) = args
                .and_then(|a| a.field("dim"))
                .and_then(JsonValue::as_u64)
                .filter(|&d| d >= 32)
            {
                emb = emb.with_mrl_dim(d as usize);
            }
            if let Some(bs) = args
                .and_then(|a| a.field("batch_size"))
                .and_then(JsonValue::as_u64)
            {
                emb = emb.with_batch_size(bs as usize);
            }

            let content_fp = store.active_content_fingerprint();
            let fp = emb.embedder_fingerprint();
            let mut cache_hit = false;
            if let Some(snap) = snapshot_path {
                let rq4_path = snap.with_extension("rq4");
                if rq4_path.exists()
                    && let Ok((idx, cached_rev, cached_fp)) =
                        crate::retrieval::Rabitq4BitHnswIndex::load_rq4(&rq4_path)
                    && cached_rev == content_fp
                    && cached_fp == fp
                    && !idx.is_empty()
                {
                    engine.rabitq_index = idx;
                    cache_hit = true;
                }
            }
            let indexed_vectors = if cache_hit {
                engine.rabitq_index.len()
            } else {
                engine.rabitq_index.clear();
                let active_items: Vec<(crate::model::NodeId, Option<String>, String)> = store
                    .nodes()
                    .filter(|n| n.status == crate::model::NodeStatus::Active)
                    .map(|n| {
                        let title = (!n.title.contains("(t=")).then(|| n.title.clone());
                        (n.id, title, n.content.full.clone())
                    })
                    .collect();
                let batch_in: Vec<(Option<&str>, &str)> = active_items
                    .iter()
                    .map(|(_, t, b)| (t.as_deref(), b.as_str()))
                    .collect();
                let vecs = emb.embed_documents_batch(&batch_in);
                let mut cnt = 0_usize;
                for ((nid, _, _), v_opt) in active_items.into_iter().zip(vecs) {
                    if let Some(v) = v_opt {
                        engine.rabitq_index.upsert(nid, &v);
                        cnt += 1;
                    }
                }
                if cnt > 0
                    && let Some(snap) = snapshot_path
                {
                    let _ =
                        engine
                            .rabitq_index
                            .save_rq4(&snap.with_extension("rq4"), content_fp, fp);
                }
                cnt
            };
            let dim = engine.rabitq_index.dim();
            let preset_slug = emb.preset.as_str().to_string();
            engine.remote_embedder = Some(std::sync::Arc::new(emb));

            let hits_json: Vec<JsonValue> = if let Some(q) = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                let top_k = args
                    .and_then(|a| a.field("top_k"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(5) as usize;
                let mut req = QueryRequest::current(q, now);
                req.top_k = top_k.max(1);
                engine
                    .search_cached(store, &req)
                    .ranked
                    .into_iter()
                    .map(|h| {
                        let title = store.node(h.node_id).map_or("", |n| n.title.as_str());
                        JsonValue::object(vec![
                            ("node_id", JsonValue::String(h.node_id.to_string())),
                            ("title", JsonValue::String(title.to_string())),
                            ("score", JsonValue::Number(h.score)),
                        ])
                    })
                    .collect()
            } else {
                Vec::new()
            };

            JsonValue::object(vec![
                ("ok", JsonValue::Bool(true)),
                ("preset", JsonValue::String(preset_slug)),
                ("indexed_vectors", JsonValue::Number(indexed_vectors as f64)),
                ("dim", JsonValue::Number(dim as f64)),
                ("rq4_cache_hit", JsonValue::Bool(cache_hit)),
                ("hits", JsonValue::Array(hits_json)),
            ])
            .to_json_string()
        }
        "wiki_julia_decide" => {
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("intent");
            let query = args
                .and_then(|a| a.field("query").or_else(|| a.field("state")))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let client_opt = args
                .and_then(|a| a.field("url"))
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(JuliaClient::new)
                .or_else(|| engine.julia_client.as_deref().cloned())
                .or_else(JuliaClient::from_env);

            match mode {
                "safety" => {
                    let cand = args
                        .and_then(|a| a.field("candidate"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    if let Some(jc) = client_opt
                        && let Ok((is_safe, conf)) = jc.screen_memory_safety(query, cand)
                    {
                        JsonValue::object(vec![
                            ("source", JsonValue::String("julia_systemone".to_string())),
                            ("is_safe", JsonValue::Bool(is_safe)),
                            ("confidence", JsonValue::Number(conf)),
                        ])
                        .to_json_string()
                    } else {
                        let scan = crate::evolve::scan_text_security("candidate", cand);
                        JsonValue::object(vec![
                            (
                                "source",
                                JsonValue::String("deterministic_fallback".to_string()),
                            ),
                            ("is_safe", JsonValue::Bool(scan.is_empty())),
                            ("findings", JsonValue::Number(scan.len() as f64)),
                        ])
                        .to_json_string()
                    }
                }
                "sufficiency" => {
                    let ev = args
                        .and_then(|a| a.field("evidence"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    if let Some(jc) = client_opt
                        && let Ok((ok, conf)) = jc.verify_evidence_sufficiency(query, ev)
                    {
                        JsonValue::object(vec![
                            ("source", JsonValue::String("julia_systemone".to_string())),
                            ("sufficient", JsonValue::Bool(ok)),
                            ("confidence", JsonValue::Number(conf)),
                        ])
                        .to_json_string()
                    } else {
                        JsonValue::object(vec![
                            (
                                "source",
                                JsonValue::String("deterministic_fallback".to_string()),
                            ),
                            ("sufficient", JsonValue::Bool(!ev.trim().is_empty())),
                        ])
                        .to_json_string()
                    }
                }
                "rerank" => {
                    let docs = str_list(args.and_then(|a| a.field("documents")));
                    if let Some(jc) = client_opt
                        && let Ok(ranked) = jc.rerank(query, &docs)
                    {
                        let items: Vec<JsonValue> = ranked
                            .into_iter()
                            .map(|(i, s)| {
                                JsonValue::object(vec![
                                    ("index", JsonValue::Number(i as f64)),
                                    ("score", JsonValue::Number(s)),
                                ])
                            })
                            .collect();
                        JsonValue::object(vec![
                            ("source", JsonValue::String("julia_rerank".to_string())),
                            ("results", JsonValue::Array(items)),
                        ])
                        .to_json_string()
                    } else {
                        JsonValue::object(vec![
                            (
                                "source",
                                JsonValue::String("deterministic_fallback".to_string()),
                            ),
                            ("results", JsonValue::Array(Vec::new())),
                        ])
                        .to_json_string()
                    }
                }
                "decide" => {
                    let instr = args
                        .and_then(|a| a.field("instructions"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("Evaluate the statement.");
                    let mut qs = BTreeMap::new();
                    if let Some(JsonValue::Object(obj)) = args.and_then(|a| a.field("choices"))
                        && !obj.is_empty()
                    {
                        let criteria: BTreeMap<String, String> = obj
                            .iter()
                            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or(k.as_str()).to_string()))
                            .collect();
                        qs.insert(
                            "decision".to_string(),
                            JuliaQuestion::Choice {
                                instructions: instr.to_string(),
                                criteria,
                            },
                        );
                    } else {
                        qs.insert(
                            "decision".to_string(),
                            JuliaQuestion::Noul {
                                instructions: instr.to_string(),
                            },
                        );
                    }
                    if let Some(jc) = client_opt
                        && let Ok(resp) = jc.decide(query, &qs)
                        && let Some(ans) = resp.answers.get("decision")
                    {
                        JsonValue::object(vec![
                            ("source", JsonValue::String("julia_systemone".to_string())),
                            (
                                "label",
                                ans.label
                                    .as_ref()
                                    .map_or(JsonValue::Null, |l| JsonValue::String(l.clone())),
                            ),
                            (
                                "bool_value",
                                ans.bool_value.map_or(JsonValue::Null, JsonValue::Bool),
                            ),
                            ("score", JsonValue::Number(ans.score)),
                        ])
                        .to_json_string()
                    } else {
                        JsonValue::object(vec![
                            ("source", JsonValue::String("unavailable".to_string())),
                            (
                                "error",
                                JsonValue::String(
                                    "Julia-1 server unavailable; pass `url` or set AGENT_WIKI_JULIA_URL"
                                        .to_string(),
                                ),
                            ),
                        ])
                        .to_json_string()
                    }
                }
                _ => {
                    if let Some(jc) = client_opt
                        && let Ok((intent, conf)) = jc.classify_intent(query)
                    {
                        JsonValue::object(vec![
                            ("source", JsonValue::String("julia_systemone".to_string())),
                            ("intent", JsonValue::String(intent.as_str().to_string())),
                            ("confidence", JsonValue::Number(conf)),
                        ])
                        .to_json_string()
                    } else {
                        let base = classify_query_intent(query);
                        JsonValue::object(vec![
                            (
                                "source",
                                JsonValue::String("deterministic_fallback".to_string()),
                            ),
                            (
                                "intent",
                                JsonValue::String(base.intent.as_str().to_string()),
                            ),
                            ("confidence", JsonValue::Number(base.confidence)),
                            ("reason", JsonValue::String(base.reason)),
                        ])
                        .to_json_string()
                    }
                }
            }
        }
        "wiki_modal_extract" => {
            let title = args
                .and_then(|a| a.field("title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Document");
            let parent_node = args
                .and_then(|a| a.field("parent_node"))
                .and_then(parse_node_id);
            let markdown = if let Some(md) = args
                .and_then(|a| a.field("markdown"))
                .and_then(JsonValue::as_str)
            {
                md.to_string()
            } else if let Some(raw_path) = args
                .and_then(|a| a.field("path"))
                .and_then(JsonValue::as_str)
            {
                let ws_root = snapshot_path
                    .and_then(Path::parent)
                    .and_then(Path::parent)
                    .unwrap_or_else(|| Path::new("."));
                match resolve_confined_workspace_path(ws_root, raw_path)
                    .and_then(|p| fs::read_to_string(p).map_err(Into::into))
                {
                    Ok(s) => s,
                    Err(e) => {
                        return rpc_text_response(
                            JsonValue::object(vec![
                                ("ok", JsonValue::Bool(false)),
                                ("error", JsonValue::String(e.to_string())),
                            ])
                            .to_json_string(),
                        );
                    }
                }
            } else {
                String::new()
            };
            let parent = parent_node.unwrap_or_else(|| {
                store.insert_raw_node(
                    NodeDraft::new(crate::model::NodeKind::WikiPage, title, &markdown, now)
                        .with_trust(SourceTrust::CuratedWiki, 0.90),
                )
            });
            let rep = extract_modal_entities_from_markdown(store, parent, title, &markdown, now);
            if let Some(p) = snapshot_path {
                let _ = save_full_snapshot(store, manifest, p);
            }
            JsonValue::object(vec![
                (
                    "parent_node",
                    JsonValue::String(rep.parent_node.to_string()),
                ),
                (
                    "tables_extracted",
                    JsonValue::Number(rep.table_nodes.len() as f64),
                ),
                (
                    "equations_extracted",
                    JsonValue::Number(rep.equation_nodes.len() as f64),
                ),
                (
                    "diagrams_extracted",
                    JsonValue::Number(rep.diagram_count() as f64),
                ),
                (
                    "figures_extracted",
                    JsonValue::Number(rep.figure_count() as f64),
                ),
                (
                    "edges_created",
                    JsonValue::Number(rep.cross_modal_edges_wired as f64),
                ),
                (
                    "created_nodes",
                    JsonValue::Array(
                        rep.created_nodes()
                            .into_iter()
                            .map(|id| JsonValue::String(id.to_string()))
                            .collect(),
                    ),
                ),
            ])
            .to_json_string()
        }
        "wiki_rewoo" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let agent_id = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let with_hyde = args
                .and_then(|a| a.field("pseudo_hyde"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let hyde_val = if with_hyde {
                let exp = synthesize_pseudo_hyde_expansion(store, query, 4);
                JsonValue::object(vec![
                    ("expanded_query", JsonValue::String(exp.expanded_query)),
                    (
                        "ontology_terms",
                        JsonValue::Array(
                            exp.ontology_terms
                                .into_iter()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    (
                        "matched_mental_models",
                        JsonValue::Array(
                            exp.matched_mental_models
                                .into_iter()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    (
                        "matched_entities",
                        JsonValue::Array(
                            exp.matched_entities
                                .into_iter()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                ])
            } else {
                JsonValue::Null
            };
            let plan = plan_rewoo_for_query(store, query);
            match execute_rewoo_plan_parts(store, engine, &plan, agent_id, now) {
                Ok(rep) => JsonValue::object(vec![
                    ("goal", JsonValue::String(rep.goal)),
                    (
                        "layers",
                        JsonValue::Number(rep.execution_layers.len() as f64),
                    ),
                    (
                        "steps",
                        JsonValue::Array(
                            rep.step_outputs
                                .into_iter()
                                .map(|s| {
                                    JsonValue::object(vec![
                                        ("id", JsonValue::String(s.id)),
                                        ("layer", JsonValue::Number(s.layer as f64)),
                                        ("resolved_anchor", JsonValue::String(s.resolved_anchor)),
                                        ("summary", JsonValue::String(s.summary)),
                                    ])
                                })
                                .collect(),
                        ),
                    ),
                    (
                        "evidence_nodes",
                        JsonValue::Array(
                            rep.evidence_nodes
                                .into_iter()
                                .map(|id| JsonValue::String(id.to_string()))
                                .collect(),
                        ),
                    ),
                    ("synthesis", JsonValue::String(rep.synthesis)),
                    ("mindmap_markdown", JsonValue::String(rep.mindmap_markdown)),
                    ("pseudo_hyde", hyde_val),
                ])
                .to_json_string(),
                Err(e) => JsonValue::object(vec![
                    ("ok", JsonValue::Bool(false)),
                    ("error", JsonValue::String(e.to_string())),
                ])
                .to_json_string(),
            }
        }
        "wiki_verify_citations" => {
            let response = args
                .and_then(|a| a.field("response"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let agent_id = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let retrieved = args
                .and_then(|a| a.field("retrieved_evidence"))
                .map(|v| id_list(Some(v)));
            let rep =
                verify_and_align_citations(store, response, retrieved.as_deref(), agent_id, now);
            let highlighted = args
                .and_then(|a| a.field("highlight_node"))
                .and_then(parse_node_id)
                .and_then(|nid| {
                    let src = &store.node(nid)?.content.full;
                    let spans: Vec<_> = rep
                        .aligned_spans
                        .iter()
                        .filter(|s| s.node_id == nid)
                        .cloned()
                        .collect();
                    Some(render_highlighted_source_html(src, &spans))
                });
            JsonValue::object(vec![
                (
                    "total_citations",
                    JsonValue::Number(rep.total_citations as f64),
                ),
                (
                    "verified_citations",
                    JsonValue::Number(rep.verified_citations as f64),
                ),
                (
                    "citation_precision",
                    JsonValue::Number(rep.citation_precision),
                ),
                (
                    "sentence_grounding_coverage",
                    JsonValue::Number(rep.sentence_grounding_coverage),
                ),
                (
                    "sanitized_response",
                    JsonValue::String(rep.sanitized_response),
                ),
                (
                    "ghost_citations",
                    JsonValue::Array(
                        rep.ghost_citations
                            .into_iter()
                            .map(|g| {
                                JsonValue::object(vec![
                                    ("raw_token", JsonValue::String(g.raw_token)),
                                    ("reason", JsonValue::String(g.reason)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "aligned_spans",
                    JsonValue::Array(
                        rep.aligned_spans
                            .into_iter()
                            .map(|s| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(s.node_id.to_string())),
                                    ("line_number", JsonValue::Number(s.line_number as f64)),
                                    ("start_char", JsonValue::Number(s.start_char as f64)),
                                    ("end_char", JsonValue::Number(s.end_char as f64)),
                                    ("excerpt", JsonValue::String(s.excerpt)),
                                    ("overlap_score", JsonValue::Number(s.overlap_score)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "highlighted_html",
                    highlighted.map_or(JsonValue::Null, JsonValue::String),
                ),
            ])
            .to_json_string()
        }
        "wiki_rubric_eval" => {
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("rubric");
            let julia = engine.julia_client.as_deref();
            match mode {
                "aspect" => {
                    let response = args
                        .and_then(|a| a.field("response"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let contexts = str_list(args.and_then(|a| a.field("contexts")));
                    let spec = AspectCriticSpec {
                        name: args
                            .and_then(|a| a.field("name"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("custom_aspect")
                            .to_string(),
                        definition: args
                            .and_then(|a| a.field("definition"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("grounded, accurate, policy-compliant answer")
                            .to_string(),
                        required_terms: str_list(args.and_then(|a| a.field("required_terms"))),
                        forbidden_terms: str_list(args.and_then(|a| a.field("forbidden_terms"))),
                        min_citation_count: args
                            .and_then(|a| a.field("min_citation_count"))
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0) as usize,
                        require_grounded_in_contexts: args
                            .and_then(|a| a.field("require_grounded"))
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(true),
                    };
                    let v = evaluate_aspect_critic(response, &contexts, &spec, julia);
                    JsonValue::object(vec![
                        ("aspect", JsonValue::String(v.aspect)),
                        ("passed", JsonValue::Bool(v.passed)),
                        ("score", JsonValue::Number(v.score)),
                        ("source", JsonValue::String(v.source)),
                        ("reason", JsonValue::String(v.reason)),
                    ])
                    .to_json_string()
                }
                "agent_goal" => {
                    let goal = args
                        .and_then(|a| a.field("goal"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let reference_outcome = args
                        .and_then(|a| a.field("reference_outcome"))
                        .and_then(JsonValue::as_str)
                        .map(ToString::to_string);
                    let required_postconditions =
                        str_list(args.and_then(|a| a.field("required_postconditions")));
                    let forbidden_patterns =
                        str_list(args.and_then(|a| a.field("forbidden_patterns")));
                    let turns: Vec<MultiTurnMessage> = args
                        .and_then(|a| a.field("turns"))
                        .and_then(JsonValue::as_array)
                        .map_or_default(|arr| {
                            arr.iter()
                                .map(|item| MultiTurnMessage {
                                    role: MultiTurnRole::parse_str(
                                        item.field("role")
                                            .and_then(JsonValue::as_str)
                                            .unwrap_or("assistant"),
                                    ),
                                    content: item
                                        .field("content")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or("")
                                        .to_string(),
                                    tool_name: item
                                        .field("tool_name")
                                        .and_then(JsonValue::as_str)
                                        .map(ToString::to_string),
                                    success: item.field("success").and_then(JsonValue::as_bool),
                                })
                                .collect()
                        });
                    let sample = MultiTurnSample {
                        goal,
                        reference_outcome,
                        required_postconditions,
                        forbidden_patterns,
                        turns,
                    };
                    let rep = evaluate_agent_goal_accuracy(&sample, julia);
                    JsonValue::object(vec![
                        ("achieved", JsonValue::Bool(rep.achieved)),
                        ("score", JsonValue::Number(rep.score)),
                        (
                            "postconditions_met",
                            JsonValue::Number(rep.postconditions_met as f64),
                        ),
                        (
                            "postconditions_total",
                            JsonValue::Number(rep.postconditions_total as f64),
                        ),
                        (
                            "unresolved_errors",
                            JsonValue::Number(rep.unresolved_errors as f64),
                        ),
                        ("source", JsonValue::String(rep.source)),
                        ("reason", JsonValue::String(rep.reason)),
                    ])
                    .to_json_string()
                }
                _ => {
                    let query = args
                        .and_then(|a| a.field("query"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let response = args
                        .and_then(|a| a.field("response"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let contexts = str_list(args.and_then(|a| a.field("contexts")));
                    let levels = str_list(args.and_then(|a| a.field("levels")));
                    let rubric = if levels.len() >= 2 {
                        RubricScale {
                            name: args
                                .and_then(|a| a.field("rubric_name"))
                                .and_then(JsonValue::as_str)
                                .unwrap_or("custom_rubric")
                                .to_string(),
                            levels,
                        }
                    } else {
                        RubricScale::technical_grounding_5()
                    };
                    let rep = evaluate_rubrics_score(query, response, &contexts, &rubric, julia);
                    JsonValue::object(vec![
                        ("rubric_name", JsonValue::String(rep.rubric_name)),
                        ("level_index", JsonValue::Number(rep.level_index as f64)),
                        ("max_level", JsonValue::Number(rep.max_level as f64)),
                        ("level_label", JsonValue::String(rep.level_label)),
                        ("normalized_score", JsonValue::Number(rep.normalized_score)),
                        ("source", JsonValue::String(rep.source)),
                        ("rationale", JsonValue::String(rep.rationale)),
                    ])
                    .to_json_string()
                }
            }
        }
        "wiki_xmemory" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let agent_id = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            let project = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            let token_budget = args
                .and_then(|a| a.field("token_budget"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(600) as usize;
            let build_cfg = XMemoryConfig::default();
            let ret_cfg = XMemoryRetrieveConfig {
                token_budget,
                ..XMemoryRetrieveConfig::default()
            };
            let hm = XMemoryHierarchy::from_store(store, project, agent_id, now, &build_cfg);
            let res = hm.retrieve_top_down(query, &ret_cfg, engine.julia_client.as_deref());
            JsonValue::object(vec![
                ("themes_total", JsonValue::Number(hm.themes.len() as f64)),
                (
                    "components_total",
                    JsonValue::Number(hm.components.len() as f64),
                ),
                (
                    "episodes_total",
                    JsonValue::Number(hm.episodes.len() as f64),
                ),
                (
                    "selected_themes",
                    JsonValue::Number(res.selected_themes.len() as f64),
                ),
                (
                    "selected_components",
                    JsonValue::Number(res.selected_components.len() as f64),
                ),
                (
                    "expanded_messages",
                    JsonValue::Number(res.expanded_messages.len() as f64),
                ),
                (
                    "triggered_expansion",
                    JsonValue::Bool(res.triggered_expansion),
                ),
                (
                    "uncertainty_before",
                    JsonValue::Number(res.uncertainty_before_expansion),
                ),
                (
                    "uncertainty_after",
                    JsonValue::Number(res.uncertainty_after_expansion),
                ),
                (
                    "uncertainty_source",
                    JsonValue::String(res.uncertainty_source),
                ),
                ("tokens_used", JsonValue::Number(res.tokens_used as f64)),
                (
                    "token_savings_ratio",
                    JsonValue::Number(res.token_savings_ratio),
                ),
                ("rendered", JsonValue::String(res.rendered)),
            ])
            .to_json_string()
        }
        "wiki_memo" => {
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("interrogate");
            let agent_id = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            if mode.eq_ignore_ascii_case("export_qa") {
                let max_samples = args
                    .and_then(|a| a.field("max_samples"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(100) as usize;
                let ds = export_memo_reflection_qa(store, max_samples, agent_id, now);
                let stages_obj = JsonValue::Object(
                    ds.stage_counts
                        .into_iter()
                        .map(|(k, v)| (k, JsonValue::Number(v as f64)))
                        .collect(),
                );
                JsonValue::object(vec![
                    ("sample_count", JsonValue::Number(ds.samples.len() as f64)),
                    (
                        "nodes_skipped_governance",
                        JsonValue::Number(ds.nodes_skipped_governance as f64),
                    ),
                    ("stage_counts", stages_obj),
                    ("jsonl", JsonValue::String(ds.jsonl)),
                ])
                .to_json_string()
            } else {
                let query = args
                    .and_then(|a| a.field("query"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let cfg = MemoInterrogateConfig {
                    max_turns: args
                        .and_then(|a| a.field("max_turns"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(3) as usize,
                    agent_id: agent_id.map(ToString::to_string),
                    project_scope: args
                        .and_then(|a| a.field("project_scope"))
                        .and_then(JsonValue::as_str)
                        .map(ToString::to_string),
                    witness_llm_url: args
                        .and_then(|a| a.field("witness_llm_url"))
                        .and_then(JsonValue::as_str)
                        .map(ToString::to_string),
                    ..MemoInterrogateConfig::default()
                };
                let rep = memo_interrogate_parts(store, engine, query, now, &cfg);
                JsonValue::object(vec![
                    ("turns", JsonValue::Number(rep.turns.len() as f64)),
                    (
                        "cited_nodes",
                        JsonValue::Array(
                            rep.cited_nodes
                                .into_iter()
                                .map(|id| JsonValue::String(id.to_string()))
                                .collect(),
                        ),
                    ),
                    (
                        "distractors_rejected",
                        JsonValue::Number(rep.total_distractors_rejected as f64),
                    ),
                    ("anchor_coverage", JsonValue::Number(rep.anchor_coverage)),
                    ("confidence", JsonValue::Number(rep.confidence)),
                    ("abstained", JsonValue::Bool(rep.abstained)),
                    (
                        "used_external_witness",
                        JsonValue::Bool(rep.used_external_witness),
                    ),
                    ("witness_brief", JsonValue::String(rep.witness_brief)),
                ])
                .to_json_string()
            }
        }
        "wiki_pageindex_v2" => {
            let title = args
                .and_then(|a| a.field("title"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Document");
            let markdown = args
                .and_then(|a| a.field("markdown"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let max_tokens = args
                .and_then(|a| a.field("max_tokens_per_node"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(600) as usize;
            let min_tokens = args
                .and_then(|a| a.field("min_tokens_per_node"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(20) as usize;
            let cfg = PageIndexConfig {
                max_tokens_per_node: max_tokens,
                min_tokens_per_node: min_tokens,
                enable_tree_thinning: true,
                enable_recursive_split: true,
            };
            let (tree, stats) = PageIndexTree::from_markdown_with_config(title, markdown, &cfg);
            let toc_val = args
                .and_then(|a| a.field("printed_toc"))
                .and_then(JsonValue::as_str)
                .map_or(JsonValue::Null, |toc| {
                    let tr = tree.verify_toc_and_repair(toc);
                    JsonValue::object(vec![
                        (
                            "detected_page_offset",
                            JsonValue::Number(tr.detected_page_offset as f64),
                        ),
                        (
                            "verified_count",
                            JsonValue::Number(tr.verified_count as f64),
                        ),
                        (
                            "repaired_count",
                            JsonValue::Number(tr.repaired_count as f64),
                        ),
                        (
                            "unmatched_count",
                            JsonValue::Number(tr.unmatched_count as f64),
                        ),
                    ])
                });
            let res = tree.search_reasoned(
                query,
                args.and_then(|a| a.field("top_k"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(4) as usize,
                args.and_then(|a| a.field("token_budget"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(800) as usize,
                16,
                engine.julia_client.as_deref(),
            );
            JsonValue::object(vec![
                ("raw_nodes", JsonValue::Number(stats.raw_nodes as f64)),
                ("nodes_split", JsonValue::Number(stats.nodes_split as f64)),
                (
                    "nodes_thinned",
                    JsonValue::Number(stats.nodes_thinned as f64),
                ),
                ("final_nodes", JsonValue::Number(stats.final_nodes as f64)),
                (
                    "physical_pages_detected",
                    JsonValue::Number(stats.physical_pages_detected as f64),
                ),
                ("toc_verification", toc_val),
                ("mcts_rollouts", JsonValue::Number(res.mcts_rollouts as f64)),
                ("reasoning_source", JsonValue::String(res.reasoning_source)),
                ("hits", JsonValue::Number(res.base.hits.len() as f64)),
                ("rendered", JsonValue::String(res.base.rendered)),
            ])
            .to_json_string()
        }
        "wiki_memory_transition" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("extend");
            match action {
                "extend" => {
                    let target = args
                        .and_then(|a| a.field("target_id"))
                        .and_then(parse_node_id)
                        .unwrap_or(crate::model::NodeId(0));
                    let title = args
                        .and_then(|a| a.field("title"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("Memory Extension");
                    let body = args
                        .and_then(|a| a.field("body"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let label = args
                        .and_then(|a| a.field("label"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("extends");
                    let draft = NodeDraft::new(crate::model::NodeKind::Fact, title, body, now)
                        .with_trust(SourceTrust::AgentObserved, 0.88);
                    match extend_memory(store, target, draft, label, now) {
                        Ok(out) => JsonValue::object(vec![
                            ("action", JsonValue::String("extend".to_string())),
                            ("target_id", JsonValue::String(out.target_id.to_string())),
                            (
                                "extension_id",
                                JsonValue::String(out.extension_id.to_string()),
                            ),
                            ("edge_id", JsonValue::String(out.edge_id.to_string())),
                        ])
                        .to_json_string(),
                        Err(e) => {
                            JsonValue::object(vec![("error", JsonValue::String(e.to_string()))])
                                .to_json_string()
                        }
                    }
                }
                "derive" => {
                    let sources: Vec<crate::model::NodeId> = args
                        .and_then(|a| a.field("source_ids"))
                        .and_then(JsonValue::as_array)
                        .map_or_default(|arr| arr.iter().filter_map(parse_node_id).collect());
                    let title = args
                        .and_then(|a| a.field("title"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("Derived Memory");
                    let body = args
                        .and_then(|a| a.field("body"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let label = args
                        .and_then(|a| a.field("label"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("derives_from");
                    let draft = NodeDraft::new(crate::model::NodeKind::Fact, title, body, now)
                        .with_trust(SourceTrust::AgentObserved, 0.90);
                    match derive_memory(store, &sources, draft, label, now) {
                        Ok(out) => JsonValue::object(vec![
                            ("action", JsonValue::String("derive".to_string())),
                            ("derived_id", JsonValue::String(out.derived_id.to_string())),
                            ("edge_id", JsonValue::String(out.edge_id.to_string())),
                            (
                                "discounted_probability",
                                JsonValue::Number(out.discounted_probability),
                            ),
                        ])
                        .to_json_string(),
                        Err(e) => {
                            JsonValue::object(vec![("error", JsonValue::String(e.to_string()))])
                                .to_json_string()
                        }
                    }
                }
                "forget" => {
                    let nid = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                        .unwrap_or(crate::model::NodeId(0));
                    let reason = args
                        .and_then(|a| a.field("reason"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("soft-forgotten via MCP");
                    let res = if let Some(after) = args
                        .and_then(|a| a.field("forget_after"))
                        .and_then(JsonValue::as_u64)
                    {
                        store.schedule_forget_node(nid, Timestamp(after), reason)
                    } else {
                        store.soft_forget_node(nid, reason, now)
                    };
                    match res {
                        Ok(ok) => JsonValue::object(vec![
                            ("action", JsonValue::String("forget".to_string())),
                            ("node_id", JsonValue::String(nid.to_string())),
                            ("forgotten", JsonValue::Bool(ok)),
                        ])
                        .to_json_string(),
                        Err(e) => {
                            JsonValue::object(vec![("error", JsonValue::String(e.to_string()))])
                                .to_json_string()
                        }
                    }
                }
                "unforget" => {
                    let nid = args
                        .and_then(|a| a.field("node_id"))
                        .and_then(parse_node_id)
                        .unwrap_or(crate::model::NodeId(0));
                    match store.unforget_node(nid) {
                        Ok(restored) => JsonValue::object(vec![
                            ("action", JsonValue::String("unforget".to_string())),
                            ("node_id", JsonValue::String(nid.to_string())),
                            ("restored", JsonValue::Bool(restored)),
                        ])
                        .to_json_string(),
                        Err(e) => {
                            JsonValue::object(vec![("error", JsonValue::String(e.to_string()))])
                                .to_json_string()
                        }
                    }
                }
                other => JsonValue::object(vec![(
                    "error",
                    JsonValue::String(format!("unknown action '{other}'")),
                )])
                .to_json_string(),
            }
        }
        "wiki_profile" => {
            let sync = args
                .and_then(|a| a.field("sync_blocks"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let cfg = StaticDynamicProfileConfig {
                project_scope: args
                    .and_then(|a| a.field("project_scope"))
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
                agent_id: args
                    .and_then(|a| a.field("agent_id"))
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
                dynamic_window_secs: args
                    .and_then(|a| a.field("dynamic_window_secs"))
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(crate::evolve::DEFAULT_DYNAMIC_WINDOW_SECS),
                ..StaticDynamicProfileConfig::default()
            };
            let prof = if sync {
                sync_static_dynamic_blocks(store, now, &cfg)
                    .unwrap_or_else(|_| build_static_dynamic_profile(store, now, &cfg))
            } else {
                build_static_dynamic_profile(store, now, &cfg)
            };
            prof.to_json().to_json_string()
        }
        "wiki_faq" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or("match");
            match action {
                "upsert" => {
                    let id = args
                        .and_then(|a| a.field("id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("faq");
                    let q = args
                        .and_then(|a| a.field("question"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let ans = args
                        .and_then(|a| a.field("answer"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let mut entry = FaqEntry::new(id, q, ans, now)
                        .with_variants(str_list(args.and_then(|a| a.field("variants"))))
                        .with_tags(str_list(args.and_then(|a| a.field("tags"))));
                    if let Some(ps) = args
                        .and_then(|a| a.field("project_scope"))
                        .and_then(JsonValue::as_str)
                    {
                        entry = entry.with_project_scope(ps);
                    }
                    let saved_id = store.faqs_mut().upsert(entry);
                    JsonValue::object(vec![
                        ("upserted_id", JsonValue::String(saved_id)),
                        ("total_faqs", JsonValue::Number(store.faqs().len() as f64)),
                    ])
                    .to_json_string()
                }
                "harvest" => {
                    let min_occ = args
                        .and_then(|a| a.field("min_occurrences"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(2) as usize;
                    let auto_verify = args
                        .and_then(|a| a.field("auto_verify"))
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    let rep = harvest_faqs_from_episodes(store, min_occ, auto_verify, now);
                    JsonValue::object(vec![
                        (
                            "episodes_scanned",
                            JsonValue::Number(rep.episodes_scanned as f64),
                        ),
                        (
                            "faqs_harvested",
                            JsonValue::Number(rep.faqs_harvested as f64),
                        ),
                        (
                            "skipped_existing",
                            JsonValue::Number(rep.skipped_existing as f64),
                        ),
                        (
                            "harvested_ids",
                            JsonValue::Array(
                                rep.harvested_ids
                                    .into_iter()
                                    .map(JsonValue::String)
                                    .collect(),
                            ),
                        ),
                    ])
                    .to_json_string()
                }
                "list" => store.faqs().to_json().to_json_string(),
                _ => {
                    let q = args
                        .and_then(|a| a.field("query"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let ps = args
                        .and_then(|a| a.field("project_scope"))
                        .and_then(JsonValue::as_str);
                    let top_k = args
                        .and_then(|a| a.field("top_k"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(3) as usize;
                    let hits = store.faqs().match_query(q, ps, false, None, top_k);
                    let arr: Vec<JsonValue> = hits
                        .into_iter()
                        .map(|h| {
                            JsonValue::object(vec![
                                ("id", JsonValue::String(h.entry.id)),
                                ("question", JsonValue::String(h.entry.question)),
                                ("answer", JsonValue::String(h.entry.answer)),
                                ("score", JsonValue::Number(h.score)),
                                ("exact", JsonValue::Bool(h.exact)),
                                ("short_circuited", JsonValue::Bool(h.short_circuited)),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![("matches", JsonValue::Array(arr))]).to_json_string()
                }
            }
        }
        "wiki_query_rewrite" => {
            let query = args
                .and_then(|a| a.field("query"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let history: Vec<ConversationTurn> = args
                .and_then(|a| a.field("history"))
                .and_then(JsonValue::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(|item| {
                            if let Some(s) = item.as_str() {
                                Some(ConversationTurn::user(s))
                            } else {
                                let role = item
                                    .field("role")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("user");
                                let content = item.field("content").and_then(JsonValue::as_str)?;
                                Some(ConversationTurn {
                                    role: role.to_string(),
                                    content: content.to_string(),
                                })
                            }
                        })
                        .collect()
                });
            rewrite_followup_query(&history, query, Some(store))
                .to_json()
                .to_json_string()
        }
        "wiki_memorilla" => {
            let mode = args
                .and_then(|a| a.field("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("slots");
            let ps = args
                .and_then(|a| a.field("project_scope"))
                .and_then(JsonValue::as_str);
            if mode == "export" {
                let rep = export_memorilla_corpus_jsonl(store, &[], now, ps);
                JsonValue::object(vec![
                    ("node_records", JsonValue::Number(rep.node_records as f64)),
                    ("embedding_dim", JsonValue::Number(rep.embedding_dim as f64)),
                    ("jsonl", JsonValue::String(rep.jsonl)),
                ])
                .to_json_string()
            } else {
                let query = args
                    .and_then(|a| a.field("query"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let cfg = MemorillaConfig {
                    num_slots: args
                        .and_then(|a| a.field("num_slots"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(12) as usize,
                    project_scope: ps.map(ToString::to_string),
                    agent_id: args
                        .and_then(|a| a.field("agent_id"))
                        .and_then(JsonValue::as_str)
                        .map(ToString::to_string),
                    ..MemorillaConfig::default()
                };
                compress_to_semantic_slots(store, query, now, &cfg)
                    .to_json()
                    .to_json_string()
            }
        }
        "wiki_pipe" => {
            let steps = args
                .and_then(|a| a.field("steps"))
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);
            let agent = args
                .and_then(|a| a.field("agent_id"))
                .and_then(JsonValue::as_str);
            match crate::io::mcp_pipe::execute_wiki_pipeline(store, engine, steps, agent, now) {
                Ok(rep) => rep.to_json().to_json_string(),
                Err(e) => JsonValue::object(vec![
                    ("ok", JsonValue::Bool(false)),
                    ("error", JsonValue::String(e.to_string())),
                ])
                .to_json_string(),
            }
        }
        "wiki_dispatch" => {
            let action = args
                .and_then(|a| a.field("action"))
                .and_then(JsonValue::as_str)
                .unwrap_or_else(|| {
                    if args.and_then(|a| a.field("tool")).is_some() {
                        "call"
                    } else if args.and_then(|a| a.field("query")).is_some() {
                        "search"
                    } else {
                        "list"
                    }
                });
            match action {
                "call" => {
                    let target_tool = args
                        .and_then(|a| a.field("tool"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .trim();
                    if target_tool.is_empty() || target_tool == "wiki_dispatch" {
                        JsonValue::object(vec![
                            ("ok", JsonValue::Bool(false)),
                            (
                                "error",
                                JsonValue::String(
                                    "Specify a valid non-recursive `tool` name to invoke"
                                        .to_string(),
                                ),
                            ),
                        ])
                        .to_json_string()
                    } else {
                        let sub_args = args.and_then(|a| a.field("arguments"));
                        return handle_tool_call(
                            store,
                            engine,
                            manifest,
                            ccr,
                            events,
                            task_scheduler,
                            proxy_stats,
                            dedup_windows,
                            working_canvases,
                            snapshot_path,
                            target_tool,
                            sub_args,
                        );
                    }
                }
                "search" => {
                    let q = args
                        .and_then(|a| a.field("query"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let top_k = args
                        .and_then(|a| a.field("top_k"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(10) as usize;
                    let q_toks: Vec<String> = q
                        .split(|c: char| !c.is_alphanumeric() && c != '_')
                        .filter(|t| t.len() >= 2)
                        .map(str::to_ascii_lowercase)
                        .collect();
                    let mut scored: Vec<(usize, &str, String)> = all_tool_specs()
                        .iter()
                        .filter(|&&(name, _)| name != "wiki_dispatch")
                        .filter_map(|&(name, default_desc)| {
                            let desc = store.tool_description(name).unwrap_or(default_desc);
                            let hay = format!("{name} {desc}").to_ascii_lowercase();
                            let score: usize = q_toks
                                .iter()
                                .map(|tok| {
                                    let mut s = 0_usize;
                                    if name.to_ascii_lowercase().contains(tok.as_str()) {
                                        s += 3;
                                    }
                                    if hay.contains(tok.as_str()) {
                                        s += 1;
                                    }
                                    s
                                })
                                .sum();
                            (score > 0 || q_toks.is_empty())
                                .then(|| (score, name, desc.to_string()))
                        })
                        .collect();
                    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
                    scored.truncate(top_k.max(1));
                    let matches: Vec<JsonValue> = scored
                        .into_iter()
                        .map(|(score, name, desc)| {
                            JsonValue::object(vec![
                                ("name", JsonValue::String(name.to_string())),
                                ("score", JsonValue::Number(score as f64)),
                                ("description", JsonValue::String(desc)),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![
                        ("count", JsonValue::Number(matches.len() as f64)),
                        ("tools", JsonValue::Array(matches)),
                    ])
                    .to_json_string()
                }
                _ => {
                    let offset = args
                        .and_then(|a| a.field("offset"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    let limit = args
                        .and_then(|a| a.field("limit"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(200) as usize;
                    let specs = all_tool_specs();
                    let items: Vec<JsonValue> = specs
                        .iter()
                        .skip(offset)
                        .take(limit)
                        .map(|&(name, default_desc)| {
                            let desc = store.tool_description(name).unwrap_or(default_desc);
                            JsonValue::object(vec![
                                ("name", JsonValue::String(name.to_string())),
                                ("description", JsonValue::String(desc.to_string())),
                            ])
                        })
                        .collect();
                    JsonValue::object(vec![
                        ("total", JsonValue::Number(specs.len() as f64)),
                        ("count", JsonValue::Number(items.len() as f64)),
                        ("tools", JsonValue::Array(items)),
                    ])
                    .to_json_string()
                }
            }
        }
        _ => format!("unknown tool: {tool}"),
    };

    rpc_text_response(result_text)
}

fn rpc_text_response(result_text: String) -> JsonValue {
    JsonValue::object(vec![(
        "content",
        JsonValue::Array(vec![JsonValue::object(vec![
            ("type", JsonValue::String("text".to_string())),
            ("text", JsonValue::String(result_text)),
        ])]),
    )])
}

/// Builds the MCP `tools/list` manifest filtered by [`McpToolProfile`].
#[must_use]
pub fn tool_manifest_for_profile(store: &HypergraphStore, profile: McpToolProfile) -> JsonValue {
    let tools: Vec<JsonValue> = all_tool_specs()
        .iter()
        .copied()
        .filter(|&(name, _)| match profile {
            McpToolProfile::Full => true,
            McpToolProfile::Core => CORE_PROFILE_TOOLS.contains(&name),
            McpToolProfile::Dev => {
                CORE_PROFILE_TOOLS.contains(&name) || DEV_PROFILE_EXTRA_TOOLS.contains(&name)
            }
        })
        .map(|(name, default_desc)| {
            let desc = store.tool_description(name).unwrap_or(default_desc);
            tool_def(name, desc)
        })
        .collect();
    JsonValue::object(vec![("tools", JsonValue::Array(tools))])
}

/// Builds the full MCP `tools/list` manifest (`McpToolProfile::Full`).
#[must_use]
pub fn tool_manifest(store: &HypergraphStore) -> JsonValue {
    tool_manifest_for_profile(store, McpToolProfile::Full)
}

fn all_tool_specs() -> &'static [(&'static str, &'static str)] {
    &[
        (
            "wiki_pack",
            "Pack optimal L0/L1/L2 knowledge, skills, and workflows under a token budget using submodular CELF knapsack.",
        ),
        (
            "wiki_search",
            "Hybrid BM25+ / Hypergraph PPR / ACT-R / Bandit retrieval with explainable score decomposition.",
        ),
        (
            "wiki_retain",
            "Retain a fact, wiki page, entity, skill, or workflow with bi-temporal AGM belief revision and Subjective Logic.",
        ),
        (
            "wiki_feedback",
            "Record episode outcomes to update discounted skill bandits, ACT-R traces, Hebbian edges, and pitfalls.",
        ),
        (
            "wiki_reflect",
            "Run offline Dream consolidation: deduplicate via Subjective Logic, prune broken skills, detect communities, and induce MDL workflows.",
        ),
        (
            "wiki_inspect",
            "Inspect hypergraph counts, structure, and health.",
        ),
        (
            "wiki_sync",
            "Incrementally ingest Markdown (AGENTS.md, CLAUDE.md, SKILL.md, wiki/) and source code (.rs, .ts, .py, .go) with file:line symbols.",
        ),
        (
            "wiki_ingest_transcript",
            "Extract bi-temporal claims, entities, remedies, and pitfalls from raw multi-session transcript text.",
        ),
        (
            "wiki_lint",
            "Run the 11-check structural, security, drift, DOX & ontology linter.",
        ),
        (
            "wiki_file_back",
            "File a synthesized answer or research dossier back into the wiki grounded in Evidence hyperedges.",
        ),
        (
            "wiki_research",
            "Run 3-pass iterative hypergraph DeepResearch with file:line citations, Mermaid diagram, and optional compounding file_back.",
        ),
        (
            "wiki_compile_wiki",
            "Auto-compile a C4 + Bottom-Up Hierarchical wiki tree (1_OVERVIEW..9_HOW_TO_GUIDES, 4_MODULES/, INDEX.md, GRAPH.md, log.md, LINT_REPORT.md).",
        ),
        (
            "wiki_topology",
            "Compute Tarjan SCC cycles, topological entry points, foundational leaves, and subsystem layers across indexed code modules.",
        ),
        (
            "wiki_impact",
            "Compute reverse-dependency blast radius (downstream code modules, callers, wiki syntheses, and SKILL.md procedures) for modified files or symbols.",
        ),
        (
            "wiki_shield",
            "Run AgentShield security scanner (prompt injection, leaked secrets, hidden Unicode, unsafe shell commands) with optional auto-quarantine.",
        ),
        (
            "wiki_instinct",
            "Observe, list, or evolve project-scoped atomic instincts (auto-promoting to global when confirmed across >=2 projects).",
        ),
        (
            "wiki_drift",
            "Run Three-Stream Doc-vs-Code drift detector (missing_in_docs, missing_in_code, signature_mismatch) with optional DocDriftsFrom hyperedges.",
        ),
        (
            "wiki_skill_opt",
            "Run SkillOpt bounded text-space skill optimization with learning-rate clipping, Rejected-Edit Tabu Buffer, and Exact McNemar + Bootstrap gating.",
        ),
        (
            "wiki_package_skills",
            "Compile drop-in multi-harness Agent Skill packages (Claude/Codex/Cursor/OpenCode/llms.txt) with auto-split Master Router Skill.",
        ),
        (
            "wiki_compress",
            "Compress verbose raw JSON, logs, code, or prose via Headroom SmartCrusher preserving 100% of errors/anomalies and returning a reversible CCR cache key.",
        ),
        (
            "wiki_retrieve_cached",
            "Reversibly recover the full original payload or filtered/line-sliced view from a CCR cache key (ccr_<hex>).",
        ),
        (
            "wiki_dox_resolve",
            "Resolve the hierarchical root-to-target DOX AGENTS.md work contract for a file path and flag any child constraint-weakening violations.",
        ),
        (
            "wiki_okf_export",
            "Export the hypergraph as a Git-native Google Cloud Open Knowledge Format (OKF v0.3) bundle with index.md hierarchy and resource URIs.",
        ),
        (
            "wiki_wal_compact",
            "Inspect companion append-only WAL status or atomically compact pending WAL records into a clean v7 JSON snapshot.",
        ),
        (
            "wiki_watch_tick",
            "Run a deterministic real-time workspace watch tick to detect added/edited/removed files, sync incrementally, and run AgentShield, Drift, and DOX checks.",
        ),
        (
            "wiki_block_edit",
            "Create, read, list, append, replace, rethink, or pin/unpin bounded Core Memory & Shared Multi-Agent CAS Blocks (AgentShield-guarded, KV-prefix pinned).",
        ),
        (
            "wiki_vfs",
            "Navigate the wiki:// virtual context filesystem (ls, tree, cat L0/L1/L2, grep) or run priority-queue Directory Recursive Retrieval (find) with an auditable RetrievalTrajectory.",
        ),
        (
            "wiki_ask",
            "Intent-driven Auto-Router (FEELING_LUCKY): automatically classifies the query and executes DirectLookup, TemporalHistory, ProceduralSkill, DeepResearch, BlastRadiusImpact, or VfsRecursive.",
        ),
        (
            "wiki_cube",
            "Export, inspect, or mount checksum-verified, ACL/TTL-governed portable .memcube.json containers (or sweep expired TTL nodes).",
        ),
        (
            "wiki_prefetch",
            "Run MemScheduler recency-discounted 2nd-order Markov predictive next-turn working-memory prefetch with optional hot Core Memory Block pinning.",
        ),
        (
            "wiki_turn_review",
            "Run online friction detector & proactive nudge engine on a completed turn (retry pitfalls, user corrections, tool schema refinements, novel multi-step skill proposals).",
        ),
        (
            "wiki_curate",
            "Apply ACE incremental delta-playbook mutations (AddBullet, AddVerifiedSnippet Dynamic Cheatsheet, MergeDuplicates, PruneHarmful) without context collapse.",
        ),
        (
            "wiki_evolve",
            "Run GEPA + Darwinian Pareto Archive evolution over a skill:<id>, tool:<name>, or block:<label> behind the Anti-Goodhart lock and McNemar non-regression gate.",
        ),
        (
            "wiki_self_improve",
            "Run the unified 6-phase Sleep-Time Compute cycle or inspect/approve/reject/rollback mutations in the cryptographic Evolution Ledger.",
        ),
        (
            "wiki_session_search",
            "Sub-millisecond cross-session search across past execution episodes and observations.jsonl tool logs to recall prior errors, fixes, and winning commands.",
        ),
        (
            "wiki_graph_rag",
            "Run Hybrid Graph+RAG retrieval (auto|local|global|dual|drift) combining Attributed Hierarchical Communities, PCST Steiner bridge discovery, PathRAG ascending-reliability relational chains, HNSW dense vectors, and compound query decomposition.",
        ),
        (
            "wiki_memr3",
            "Run MemR3 reflective evidence-gap retrieval loop (Retrieve -> Reflect -> Refine -> Answer | Abstain) with in-domain cousin-entity abstention auditing.",
        ),
        (
            "wiki_pageindex",
            "Build a PageIndex vectorless hierarchical ToC document tree over Markdown/specs and retrieve exact [Lstart-Lend] sections via top-down beam-pruned tree reasoning.",
        ),
        (
            "wiki_resolve_entities",
            "Zero-LLM deterministic entity resolution and alias canonicalization (acronyms, corporate suffixes, plurals) rewiring incident hyperedges while preserving history.",
        ),
        (
            "wiki_auto_tune",
            "Zero-LLM corpus auto-tuning (GraphRAG prompt-tune equivalent): discovers corpus hub stopwords, domain entity types, is_a ontology edges, aliases, and recommended retrieval profile.",
        ),
        (
            "wiki_session_commit",
            "Two-phase OpenViking session commit: archives raw turns, compresses ov_wm_v2 working memory, distills 6-category memories via AGM, canonicalizes entities, and emits memory_diff.json.",
        ),
        (
            "wiki_plan_ask",
            "Composite multi-scope TypedQuery intent planner (OpenViking): decomposes multi-faceted queries across Resource, Memory, and Skill VFS scopes and fuses hits under a strict token budget.",
        ),
        (
            "wiki_generate_eval",
            "Synthesize an executable zero-LLM wiki_eval.json testset directly from the hypergraph (SingleHop, MultiHopSpecific via OverlapScoreBuilder, MultiHopAbstract communities, and CounterfactualAbstain probes).",
        ),
        (
            "wiki_critic",
            "Run deterministic atomic-claim Faithfulness Critic verification against cited nodes/contexts and active ClaimKey beliefs to catch hallucinations, numeric drift, and negation flips.",
        ),
        (
            "wiki_logic_query",
            "Execute ROGRAG symbolic LogicForm hypergraph queries (exact set intersection, difference/WITHOUT, typed traversals, temporal slices) with automatic cached Hybrid Graph+RAG fallback.",
        ),
        (
            "wiki_eval_ragas",
            "Run the pure-std deterministic Ragas evaluation scorecard (Faithfulness, ContextPrecision AP@K, ContextRecall, NoiseSensitivity, FactualCorrectness F1, ToolCallAccuracy/F1, and ontology-aware TopicAdherence).",
        ),
        (
            "wiki_convert",
            "Convert office documents (.docx, .xlsx, .pptx, .odt), PDFs (/FlateDecode + ToUnicode), HTML, CSV/TSV, EML, RSS/XML, EPUB, or ZIP archives to clean LLM-ready Markdown via pure-std MarkItDown (optional Tri-Graph ingestion).",
        ),
        (
            "wiki_leann_search",
            "Run LEANN zero-vector CSR proximity search with High-Degree Preserving Pruning (>90% storage reduction vs FP32 HNSW) and Two-Level batched on-the-fly recomputation with optional MetadataFilter.",
        ),
        (
            "wiki_filter_search",
            "Run pre-filtered cognitive-spectral search using composable LEANN-style MetadataFilter expressions (CLI syntax or structured JSON over ext, path, kind, complexity, tags, belief, frontmatter).",
        ),
        (
            "wiki_merkle_diff",
            "Compute deterministic bottom-up Merkle directory hash tree and O(changed) subtree-pruned file diff for a workspace directory against the synced manifest.",
        ),
        (
            "wiki_turboquant_search",
            "Run pre-filtered TurboQuant 2/4-bit Lloyd-Max + 1-bit QJL unbiased Byte-LUT vector search with zero training and 100% quantization-bound recall under selective filters.",
        ),
        (
            "wiki_spof",
            "Identify architectural Single Points of Failure: Tarjan Articulation Points, Bridge Edges, Cooper-Harvey-Kennedy Dominator choke-points, and minimal SCC cycle-breaker cuts.",
        ),
        (
            "wiki_why_connected",
            "Find the shortest highest-Subjective-Logic-trust provenance path between any two hypergraph nodes using Bidirectional Dijkstra.",
        ),
        (
            "wiki_motif_search",
            "Run VF2 typed subgraph isomorphism search over the hypergraph with named variables, node filters, and positive/forbidden edge constraints.",
        ),
        (
            "wiki_ast_grep",
            "Run pure-std ast-grep structural code pattern or YAML relational rule search ($VAR, $$$, inside/has/follows/precedes, rewrite fix suggestions) across source files.",
        ),
        (
            "wiki_stack_graph",
            "Run file-incremental Stack-Graph push/pop scope-stack symbol resolution for disambiguated goto-definition and find-references without an LSP server.",
        ),
        (
            "wiki_certify",
            "Validate a skill against SHACL graph-shape policies, canonicalize via RFC 8785 JCS, sign with RFC 8032 Ed25519 (or HMAC-SHA256), attach W3C PROV-O lineage, and persist into the RFC 6962 Merkle transparency log.",
        ),
        (
            "wiki_verify_cert",
            "Verify a persisted Signet skill publication by logical_id: checks live SHA-256 content digest, RFC 8032 Ed25519 public-key (or HMAC) signature, RFC 6962 Merkle inclusion proof, and live revocation status.",
        ),
        (
            "wiki_revoke",
            "Execute instant Signet kill-switch revocation for a logical skill ID: marks versions Revoked, archives/tags hypergraph nodes, and persists a signed RFC 6962 revocation event.",
        ),
        (
            "wiki_transparency_log",
            "Inspect and cryptographically verify persisted RFC 6962 Binary Merkle Transparency Log checkpoints, root hash, and O(log N) leaf inclusion proofs.",
        ),
        (
            "wiki_distill",
            "Distill a teacher ReferenceSession (JSON, episode_id, or Claude/Codex/OpenCode JSONL transcript) into a clean-room SKILL.md with Self-Validating Reference Check Gate, No-Leaked-Answers Guard, and First-Divergence pitfall patching.",
        ),
        (
            "wiki_redact",
            "Run write-time privacy & credential redaction stripping <private>...</private> blocks and scrubbing PEM keys, DB passwords, JWTs, and vendor API tokens before persistence.",
        ),
        (
            "wiki_timeline",
            "Navigate the chronological before/anchor/after neighborhood around any hypergraph node following NextPassage chains and tx_from timestamps with strict ACL/TTL isolation.",
        ),
        (
            "wiki_get_nodes",
            "Step-3 batch L2 node hydration: fetch full content, tags, Signet provenance, and immediate graph neighbors for a list of selected node IDs while enforcing RBAC ACL, TTL, revocation, and project_scope isolation.",
        ),
        (
            "wiki_branch",
            "Git-style copy-on-write memory branching (list, fork, checkout, diff, delete, cherry_pick) isolating speculative subagent experiments from main.",
        ),
        (
            "wiki_merge",
            "3-way epistemic AGM merge of a source memory branch into the active branch (agm_trust|strict_conflict|ours|theirs) protecting immutable locks and blocking Signet-revoked skills.",
        ),
        (
            "wiki_history",
            "Reconstruct the chronological version lineage and line-level diff trail for any memory node via Supersedes hyperedges and EvolutionLedger.",
        ),
        (
            "wiki_upsert",
            "Idempotent mem0-style memory upsert returning explicit ADD, UPDATE, DELETE, NOOP, or BLOCKED_IMMUTABLE actions while preserving bi-temporal history.",
        ),
        (
            "wiki_co_access",
            "Inspect, record, or promote recurring PMI-normalized co-retrieved node pairs into EdgeKind::CoAccessed associative edges (suppressing noisy hubs).",
        ),
        (
            "wiki_consolidate",
            "Enqueue write-time near-duplicate/conflict candidates or drain the O(Q) ConsolidationQueue while strictly respecting immutable locks.",
        ),
        (
            "wiki_export_schema",
            "Schema-driven structured JSON export filtering nodes by kind, custom_category, MetadataFilter, and Signet certification status with full ACL/TTL checks.",
        ),
        (
            "wiki_events",
            "Inspect recent reactive MemoryEventBus lifecycle events or attach an append-only events.jsonl NDJSON audit sink.",
        ),
        (
            "wiki_chart",
            "Pin a navigational codebase discovery (question + file paths + details + optional CST symbol anchors) to exact repo-relative SHA-256 hashes for Git-worktree-portable instant recall.",
        ),
        (
            "wiki_chart_ask",
            "Query hash-pinned navigational codebase charts with automatic stale invalidation on file edits and automatic restoration when hashes match again (or prune stale charts).",
        ),
        (
            "wiki_align_context",
            "Apply headroom-style Tool-Schema CacheAligner (canonical tool sorting + RFC 8785 JCS + system-prefix timestamp/UUID stabilization) and live-zone-only SmartCrusher tool-result compression.",
        ),
        (
            "wiki_okf_attest",
            "Audit OKF v0.3 trust tiers & soft stale_after freshness, apply automatic agent-edit trust downgrade, verify Attested Computation SHA-256/Ed25519 receipts, or export interactive viz.html.",
        ),
        (
            "wiki_lifecycle",
            "Execute a 3-tier MemLifecycle sweep (WorkingL1 <-> LongTermL2 <-> ActivationL3), promoting hot verified memories into a pinned KV-prefix Core Memory Block and archiving cold unverified noise while honoring immutable locks.",
        ),
        (
            "wiki_schedule_tick",
            "Enqueue priority maintenance/prefetch tasks (Critical/High/Normal/Background) and drain MemTaskScheduler within a strict microsecond latency budget.",
        ),
        (
            "wiki_mem_read",
            "Unified multi-modal MemReader front door: auto-detects transcripts, Office/PDF docs, code, or noisy tool dumps, runs privacy redaction + SmartCrusher + idempotent mem_upsert + consolidation queueing.",
        ),
        (
            "wiki_proxy_stats",
            "Inspect cumulative headroom context-proxy alignment, tool-canonicalization, token-savings, and reversible CCR cache telemetry.",
        ),
        (
            "wiki_lineage",
            "CocoInsight incremental dataflow lineage inspector: trace any derived node back to its tracked source/memo unit, or preview exact exclusive vs shared delete/edit impact for a source file.",
        ),
        (
            "wiki_split_code",
            "CocoIndex syntax-aware SplitRecursively chunker using pure-std CstTree boundaries and exact byte/line spans with deterministic memo keys and sliding overlap.",
        ),
        (
            "wiki_nodeset",
            "Manage Cognee materialized graph NodeSets (EdgeKind::BelongsToSet): list active sets, attach nodes to overlapping multi-membership sets, or inspect members.",
        ),
        (
            "wiki_datapoint",
            "Retain a typed Cognee DataPoint structured record with field-selective index_fields (preventing noisy metadata from polluting BM25+/trigram recall) and materialized NodeSet links.",
        ),
        (
            "wiki_memify",
            "Run Cognee post-ingestion memify/improve() graph enrichment distilling recurring episode errors & hard invariants into the coding_rules NodeSet and pruning dead low-feedback CoAccessed paths.",
        ),
        (
            "wiki_memfs_push",
            "Project live hypergraph state into a Letta-style Git-backed MemFS context repository (system/ always-loaded files vs reference/ progressive MEMORY.md tree) with optional atomic Git commit.",
        ),
        (
            "wiki_memfs_pull",
            "Pull human or agent edits from a MemFS directory back into the hypergraph (enforcing AgentShield, immutable locks, OKF agent-edit downgrade, and idempotent mem_upsert) or render progressive system prompt.",
        ),
        (
            "wiki_agent_file",
            "Export, inspect, or import a portable SHA-256-checksummed Letta .af (Agent File) whole-agent bundle (blocks, evolved tools, ontology, knowledge nodes, NodeSets, Signet public certs).",
        ),
        (
            "wiki_squash",
            "IWE-inspired cycle-safe heading-shifted graph squash: expands a root node and linked subgraph up to max_depth and max_tokens into one flat linear Markdown document.",
        ),
        (
            "wiki_refactor",
            "IWE-inspired structural Markdown workspace refactoring: extract a heading section to a new file, inline a linked Markdown file with depth-adjusted headings, or normalize headings & stale links.",
        ),
        (
            "wiki_export_dot",
            "Export active hypergraph nodes and typed edges to deterministic Graphviz DOT syntax (digraph AgentWiki) for instant visualization and pipeline rendering.",
        ),
        (
            "wiki_canvas",
            "TencentDB-inspired symbolic Mermaid short-term Working Canvas: record tool/reasoning steps with automatic CCR raw-log offloading, render compact flowchart TD state, and white-box drill_down.",
        ),
        (
            "wiki_team_rbac",
            "Enterprise Team RBAC (Owner/Admin/Member), Fixed Asset Bindings (NodeSets/Skills/project scopes), equipped-node resolution, and 4-layer progressive pyramid drill-down (L3 Persona -> L2 Scenario -> L1 Atom -> L0 Raw/CCR).",
        ),
        (
            "wiki_forest_search",
            "OpenKB-inspired corpus-wide multi-document PageIndexForest: two-stage IDF beam-pruned vectorless tree search across all ingested documents with exact [doc > breadcrumb Lstart-Lend] citations.",
        ),
        (
            "wiki_compile_source",
            "OpenKB-inspired incremental cross-page wiki synthesis: retains a new source with privacy redaction, weaves grounded [[source]] cross-references into related pages, and explicitly flags numeric/normative contradictions.",
        ),
        (
            "wiki_skill_factory",
            "OpenKB-inspired Knowledge-to-Skill Factory: compiles a NodeSet or topic neighborhood directly into an AgentShield-clean, SHACL-compliant SKILL.md node even with zero prior agent episodes.",
        ),
        (
            "wiki_binary_cache",
            "Save or load compact, string-interned, SHA-256-checksummed pure-std .awbin binary snapshots (preserving HypergraphStore, SyncManifest, and active WorkingCanvases with strict workspace path confinement).",
        ),
        (
            "wiki_poem_receipt",
            "Anti-FARMA Proof-of-Execution Memory (PoEM): issue Ed25519-signed + RFC 6962 Merkle-logged execution receipts, verify receipts, or audit nodes for unbacked forged reasoning claims.",
        ),
        (
            "wiki_mind_guard",
            "MIND Intent-Aware Memory Injection Defense: read-time Information-Bottleneck screening blocking cross-turn hijacks, exfiltration payloads, and unbacked FARMA claims against root session intent.",
        ),
        (
            "wiki_prospective_index",
            "Kumiho Prospective Indexing: deterministically synthesize future-scenario trigger cues from constraints, file scopes, and ontology ancestors for proactive retrieval.",
        ),
        (
            "wiki_jit_ask",
            "JAM Hybrid AOT + Just-In-Time Retrieval: fast cognitive-spectral search with dynamic fallback to PageIndexForest sections and CcrCache raw logs on low confidence or verbatim queries.",
        ),
        (
            "wiki_memskill_evolve",
            "MemSkill Evolvable Memory Policies: Pareto-gated evolution of domain-specific memory-management parameters (prospective indexing + MIND guard) stored as versioned skills.",
        ),
        (
            "wiki_decision",
            "Semantica-inspired First-Class Decision Intelligence: record auditable decisions with SHA-256 provenance, link causal chains, query precedents (surfacing cautionary failures), and evaluate 13-relation Allen Interval Algebra.",
        ),
        (
            "wiki_datalog",
            "Semantica-inspired pure-std Semi-Naive Stratified Recursive Datalog engine over active hypergraph facts, tags, NodeSets & Ontology is_a rules with verifiable derivation proof trees.",
        ),
        (
            "wiki_assert_edge",
            "Graphiti-inspired exclusive hyperedge assertion with automatic temporal invalid_at (valid_to) invalidation on older conflicting edges while keeping entity nodes alive.",
        ),
        (
            "wiki_postprocess",
            "LlamaIndex + Graphiti retrieval post-processing: focal center-node hop-distance & recipe reranking followed by SentenceWindow ±k expansion or hierarchical AutoMerging leaf-to-parent consolidation.",
        ),
        (
            "wiki_facets_scroll",
            "pgContext-inspired single-pass faceted aggregations (kind/project/tier/nodeset/frontmatter), Group-By deduplication, and deterministic zero-drift keyset cursor Scroll pagination.",
        ),
        (
            "wiki_exact_search",
            "pgContext-inspired two-phase ANN search: fast Int8 HNSW candidate fetch followed by exact FP32 distance re-scoring (Cosine/L2/IP/L1) and live RBAC ACL/TTL/Signet revocation verification.",
        ),
        (
            "wiki_semantic_layer",
            "NVIDIA/auto-ontology-inspired relational semantic catalog: ingest SQL DDL, manage Draft->Certified business terms & SQL metrics, and compute deterministic multi-table Steiner SQL JOIN plans with fan-out chasm & ambiguity warnings.",
        ),
        (
            "wiki_check_answerable",
            "NVIDIA/auto-ontology-inspired pre-execution Schema Answerability Gate: verifies concept/metric grounding, certification status, and foreign-key join connectivity before SQL generation.",
        ),
        (
            "wiki_mental_model",
            "Hindsight-inspired compiled standing MentalModels & CARA epistemic DispositionProfiles: O(1) microsecond reads with SHA-256 evidence-fingerprint auto-staleness invalidation and incremental refresh.",
        ),
        (
            "wiki_causal_chains",
            "graphrag-rs-inspired multi-hop causal chain analyzer enforcing Allen-13 temporal consistency (pruning anachronistic backwards-in-time hops) with Symbolic Anchoring to concrete code/schema symbols.",
        ),
        (
            "wiki_extract_template",
            "Hyper-Extract-inspired zero-LLM declarative YAML domain extraction templates compiling unstructured documents into true n-ary hyperedges with automatic WGS84/region GeoLocation and date resolution.",
        ),
        (
            "wiki_spatial_search",
            "Hyper-Extract AutoSpatioTemporalGraph Haversine great-circle radius, bounding-box, and hierarchical region/zone spatio-temporal search.",
        ),
        (
            "wiki_embed_presets",
            "List curated 2025-2026 low-RAM llama.cpp/Ollama asymmetric embedding presets (jina-v5-nano, embeddinggemma-300m, qwen3-0.6b, harrier-270m, mdbr-leaf-ir, nomic-v2-moe) and live embedder/Julia-1 attachment status.",
        ),
        (
            "wiki_embed_index",
            "Attach an asymmetric batched llama.cpp/Ollama embedding sidecar with automatic query/document prefixes, MRL truncation, and persistent .rq4 RaBitQ-4bit caching (plus optional hybrid query).",
        ),
        (
            "wiki_julia_decide",
            "Invoke SupersonicLabs/Julia-1 (llama-server /v1/systemone + /v1/rerank) for System-1 intent routing, MIND neural safety screening, MemR3 evidence sufficiency, reranking, or custom choice/noul decisions with deterministic fallback.",
        ),
        (
            "wiki_modal_extract",
            "RAG-Anything-inspired structural modality extractor: parses Markdown tables (with numeric min/max/mean/sum stats), LaTeX equations, Mermaid/DOT/PlantUML diagrams, and figures with ±1 surrounding narrative context and belongs_to/cross_modal_mentions hyperedges.",
        ),
        (
            "wiki_rewoo",
            "Kotaemon-inspired ReWOO pre-planned dependency-DAG executor (#E1 -> #E2 topological layering, slot substitution, cycle rejection, grounded synthesis, hierarchical Mermaid mindmap, and optional zero-LLM Pseudo-HyDE query expansion).",
        ),
        (
            "wiki_verify_citations",
            "Kotaemon + R2R verbatim sentence-span citation aligner and ghost-citation guard: strips hallucinated, archived, expired, revoked, or RBAC-denied inline citations and aligns valid cited sentences to exact byte/line spans + <mark> HTML.",
        ),
        (
            "wiki_rubric_eval",
            "Ragas (2025-2026) multi-turn AgentGoalAccuracy (order-invariant), declarative AspectCritic, and 1..5 RubricsScore evaluator with native Julia-1 /v1/systemone score-head acceleration and deterministic offline fallback.",
        ),
        (
            "wiki_xmemory",
            "xMemory (arXiv:2602.02007) 4-tier Decouple-Before-Aggregate hierarchy (Raw->Episode->Component->Theme) with Sparsity-Semantics split/merge and uncertainty-gated top-down expansion.",
        ),
        (
            "wiki_memo",
            "MIT MeMo (arXiv:2605.15156) 3-turn Detective Witness Interrogation engine (distractor-immune, optional local witness LLM) and 5-stage Reflection-QA ChatML SFT dataset compiler (mode='interrogate'|'export_qa').",
        ),
        (
            "wiki_pageindex_v2",
            "VectifyAI/PageIndex v2 tree engine: recursive oversized-node splitting, bottom-up tree thinning, PDF physical_index tracking + printed ToC offset auto-repair, and UCB1/MCTS + Julia-1 reasoned search.",
        ),
        (
            "wiki_memory_transition",
            "Supermemory-inspired graph transitions & auditable soft-forget: action='extend' (non-destructive MemoryExtends), 'derive' (Derives inference with Subjective Logic discounting), 'forget' (immediate or scheduled forgetAfter), or 'unforget'.",
        ),
        (
            "wiki_profile",
            "Supermemory-inspired dual Static vs Dynamic always-on context profile compiler (disjoint durable static prefix + rolling short-term dynamic focus, optional Core Memory Block sync).",
        ),
        (
            "wiki_faq",
            "QAnything-inspired first-class direct-hit FAQ registry bypassing chunking: action='upsert', 'match', 'list', or 'harvest' (auto-distill recurring verified Q&A pairs from successful episodes).",
        ),
        (
            "wiki_query_rewrite",
            "QAnything-inspired zero-LLM conversation-aware standalone query rewriter resolving pronouns, ordinals, locatives, and elliptical follow-ups against recent turns and corpus entities.",
        ),
        (
            "wiki_memorilla",
            "Memorilla-inspired (arXiv:2610.21375) 2-stage query-conditioned K-slot orthogonal cross-attention semantic bottleneck compressor (mode='slots') and active node embedding JSONL exporter (mode='export').",
        ),
        (
            "wiki_pipe",
            "Code-Mode deterministic multi-step in-process query pipeline (search -> filter -> expand_neighbors -> causal -> pack|project) executing up to 12 stages in 1 MCP call without intermediate JSON context bloat.",
        ),
        (
            "wiki_dispatch",
            "Lazy meta-router for all specialized tools in lean Core/Dev MCP profiles: pass action='search' with query to discover tools, action='list' to browse, or tool='<name>' with arguments={...} to execute any specialized tool on demand.",
        ),
    ]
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
    v.and_then(JsonValue::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(|x| x.as_str().map(ToString::to_string))
            .collect()
    })
}

fn id_list(v: Option<&JsonValue>) -> Vec<crate::model::NodeId> {
    v.and_then(JsonValue::as_array)
        .map_or_default(|arr| arr.iter().filter_map(parse_node_id).collect())
}

fn current_timestamp() -> Timestamp {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Timestamp(secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeKind, Participant, ParticipantRole};
    use crate::retrieval::RetrievalWeights;

    #[test]
    fn mcp_manifest_has_130_tools_profiles_and_wiki_dispatch_execute_cleanly() {
        let mut store = HypergraphStore::new();
        let mut engine = RetrievalEngine::new(RetrievalWeights::default());
        let mut manifest = SyncManifest::default();
        let mut ccr = CcrCache::new();
        let mut events = MemoryEventBus::default();
        let mut sched = MemTaskScheduler::default();
        let mut pstats = ProxyStats::default();
        let mut dedup = BTreeMap::new();
        let mut canvases = BTreeMap::new();

        let tools_val = tool_manifest(&store);
        let tools_arr = tools_val
            .field("tools")
            .and_then(JsonValue::as_array)
            .expect("tools array");
        assert_eq!(tools_arr.len(), 131);

        let core_val = tool_manifest_for_profile(&store, McpToolProfile::Core);
        let core_arr = core_val
            .field("tools")
            .and_then(JsonValue::as_array)
            .expect("core tools");
        assert_eq!(core_arr.len(), 12);

        let dev_val = tool_manifest_for_profile(&store, McpToolProfile::Dev);
        let dev_arr = dev_val
            .field("tools")
            .and_then(JsonValue::as_array)
            .expect("dev tools");
        assert_eq!(dev_arr.len(), 24);
        assert!(core_val.to_json_string().len() * 5 < tools_val.to_json_string().len());

        let call = |store: &mut HypergraphStore,
                    engine: &mut RetrievalEngine,
                    manifest: &mut SyncManifest,
                    ccr: &mut CcrCache,
                    events: &mut MemoryEventBus,
                    sched: &mut MemTaskScheduler,
                    pstats: &mut ProxyStats,
                    dedup: &mut BTreeMap<String, SessionContextWindow>,
                    canvases: &mut BTreeMap<String, WorkingCanvas>,
                    tool: &str,
                    args_json: &str|
         -> String {
            let parsed = JsonValue::parse(args_json).expect("args json");
            let resp = handle_tool_call(
                store,
                engine,
                manifest,
                ccr,
                events,
                sched,
                pstats,
                dedup,
                canvases,
                None,
                tool,
                Some(&parsed),
            );
            resp.field("content")
                .and_then(JsonValue::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.field("text"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string()
        };

        // 1. wiki_semantic_layer + wiki_check_answerable
        let ddl_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_semantic_layer",
            r#"{"action":"ingest_ddl","sql":"CREATE TABLE users (id INT PRIMARY KEY); CREATE TABLE orders (id INT PRIMARY KEY, user_id INT REFERENCES users(id));"}"#,
        );
        assert!(ddl_res.contains("\"tables_registered\":2"));

        let ans_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_check_answerable",
            r#"{"query":"orders by users","concepts":["orders","users"]}"#,
        );
        assert!(ans_res.contains("\"answerable\""));

        // 2. wiki_extract_template + wiki_spatial_search
        let ext_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_extract_template",
            r#"{"template":"incident_postmortem","title":"INC-1","text":"Region: eu-west/dublin\nCoords: 53.3498, -6.2603\nService: billing\nRoot Cause: timeout\nMitigation: raise limit"}"#,
        );
        assert!(ext_res.contains("\"hyperedge_arity\":4"));

        let sp_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_spatial_search",
            r#"{"query":"billing timeout","lat":53.35,"lon":-6.26,"radius_km":10,"region":"eu-west"}"#,
        );
        assert!(sp_res.contains("\"count\":1") || sp_res.contains("\"hits\""));

        // 3. wiki_mental_model
        let mm_comp = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_mental_model",
            r#"{"action":"compile","id":"billing_ops","standing_query":"billing timeout","disposition":"balanced"}"#,
        );
        assert!(mm_comp.contains("\"fresh\""));

        let mm_read = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_mental_model",
            r#"{"action":"read","id":"billing_ops"}"#,
        );
        assert!(mm_read.contains("\"cache_hit\":true"));

        // 4. wiki_causal_chains
        let a = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Cause A",
            "cause a",
            Timestamp(10),
        ));
        if let Some(n) = store.node_mut(a) {
            n.temporal.close_valid(Timestamp(20));
        }
        let b = store.insert_raw_node(
            NodeDraft::new(NodeKind::Fact, "Effect B", "effect b", Timestamp(30))
                .with_source_loc("src/a.rs:1"),
        );
        let _ = store.add_hyperedge(
            EdgeKind::FactRelation,
            "causes",
            vec![
                Participant::new(a, ParticipantRole::Subject),
                Participant::new(b, ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(Timestamp(30)),
        );
        let cc_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_causal_chains",
            &format!(r#"{{"source_node":"{a}","target_node":"{b}"}}"#),
        );
        assert!(cc_res.contains("\"temporally_valid\":true"));

        // 5. v0.20.0 wiki_embed_presets + wiki_julia_decide (graceful deterministic fallback)
        let pr_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_embed_presets",
            "{}",
        );
        assert!(pr_res.contains("jina-v5-nano"));
        assert!(pr_res.contains("embeddinggemma-300m"));

        let jd_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_julia_decide",
            r#"{"mode":"intent","query":"how to deploy kubernetes service step by step"}"#,
        );
        assert!(jd_res.contains("\"source\":\"deterministic_fallback\""));
        assert!(jd_res.contains("\"intent\":\"procedural_skill\""));

        // 6. v0.21.0 wiki_dispatch lazy discovery + on-demand invocation + recursion guard
        let ds_search = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"action":"search","query":"datalog recursive proof","top_k":3}"#,
        );
        assert!(ds_search.contains("wiki_datalog"));

        let ds_call = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_embed_presets","arguments":{}}"#,
        );
        assert!(ds_call.contains("jina-v5-nano"));

        let ds_rec = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_dispatch","arguments":{}}"#,
        );
        assert!(ds_rec.contains("\"ok\":false"));

        // 7. v0.22.0 tools invoked via wiki_dispatch (keeping Core profile strictly 12 tools!)
        let mod_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_modal_extract","arguments":{"title":"Perf Spec","markdown":"Latency table:\n| Engine | Latency |\n| --- | --- |\n| AW | 1.2 |\n| Base | 9.8 |\n\n$$\nscore = bm25 + ppr\n$$\n"}}"#,
        );
        assert!(mod_res.contains("\"tables_extracted\":1"));
        assert!(mod_res.contains("\"equations_extracted\":1"));

        let rew_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_rewoo","arguments":{"query":"compare table latency","pseudo_hyde":true}}"#,
        );
        assert!(rew_res.contains("\"mindmap_markdown\""));
        assert!(rew_res.contains("\"pseudo_hyde\""));

        let cit_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            &format!(
                r#"{{"tool":"wiki_verify_citations","arguments":{{"response":"Cause A happened [{a}] and ghost [n99999]."}}}}"#
            ),
        );
        assert!(cit_res.contains("\"verified_citations\":1"));
        let cit_json = JsonValue::parse(&cit_res).expect("cit json");
        let sanitized = cit_json
            .field("sanitized_response")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        assert!(!sanitized.contains("[n99999]"));
        assert!(cit_res.contains("\"raw_token\":\"[n99999]\""));

        let rub_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_rubric_eval","arguments":{"mode":"rubric","query":"What port?","response":"Gateway uses port 9443 with mutual TLS.","contexts":["Gateway uses port 9443 with mutual TLS."]}}"#,
        );
        assert!(rub_res.contains("\"level_index\":5") || rub_res.contains("\"level_index\":4"));

        // 8. v0.23.0 tools invoked via wiki_dispatch (Core stays strictly 12 tools!)
        let xm_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_xmemory","arguments":{"query":"billing timeout"}}"#,
        );
        assert!(xm_res.contains("\"uncertainty_before\""));

        let mm_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_memo","arguments":{"mode":"interrogate","query":"billing timeout"}}"#,
        );
        assert!(mm_res.contains("\"witness_brief\""));

        let mq_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_memo","arguments":{"mode":"export_qa","max_samples":20}}"#,
        );
        assert!(mq_res.contains("\"stage_counts\""));

        let pi_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_pageindex_v2","arguments":{"title":"Spec","markdown":"[Page 5]\n# Architecture\nDeferred revenue amortization schedule.\n","query":"amortization","printed_toc":"- Architecture ... 1"}}"#,
        );
        assert!(pi_res.contains("\"detected_page_offset\":4"));

        let prof_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_profile","arguments":{"sync_blocks":true}}"#,
        );
        assert!(prof_res.contains("\"static\""));
        assert!(prof_res.contains("\"dynamic\""));

        let faq_up = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_faq","arguments":{"action":"upsert","id":"faq-mcp","question":"What build tool is used?","answer":"Use forge instead of cargo."}}"#,
        );
        assert!(faq_up.contains("\"upserted_id\":\"faq-mcp\""));

        let faq_m = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_faq","arguments":{"action":"match","query":"What build tool is used?"}}"#,
        );
        assert!(faq_m.contains("\"short_circuited\":true"));

        let rw_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_query_rewrite","arguments":{"history":["Compare Redis Cluster and PostgreSQL WAL."],"query":"What about its timeout?"}}"#,
        );
        assert!(rw_res.contains("Redis Cluster"));

        let mem_res = call(
            &mut store,
            &mut engine,
            &mut manifest,
            &mut ccr,
            &mut events,
            &mut sched,
            &mut pstats,
            &mut dedup,
            &mut canvases,
            "wiki_dispatch",
            r#"{"tool":"wiki_memorilla","arguments":{"mode":"slots","query":"billing timeout","num_slots":4}}"#,
        );
        assert!(mem_res.contains("\"slots\""));
    }
}
