//! Persistence, Karpathy-style Markdown wiki mirroring, deterministic Mermaid diagrams,
//! auto-compiled codebase wikis, local HTTP viewer, deterministic JSON, and MCP server.

pub mod agent_file;
pub mod binary_store;
pub mod body_slab;
pub mod compile_wiki;
pub mod crypto_log;
pub mod daemon;
pub mod dox;
pub mod events;
pub mod hooks;
pub mod http;
pub mod json;
pub mod local_models;
pub mod lock;
pub mod lsp;
pub mod markdown;
pub mod markdown_refactor;
pub mod mcp;
pub mod mcp_http;
pub mod mcp_pipe;
pub mod memcube;
pub mod memfs;
pub mod mermaid;
pub mod okf;
pub mod persistence;
pub mod proxy;
pub mod session_commit;
pub mod skill_packager;
pub mod staging;
pub mod static_site;
pub mod wal;
pub mod watch;
pub mod web;

pub use agent_file::{
    AGENT_FILE_SCHEMA, AgentFileConfig, AgentFileExport, AgentFileImportReport,
    AgentFileInspection, export_agent_file, import_agent_file, inspect_agent_file,
    write_agent_file,
};
pub use binary_store::{
    AWBIN_MAGIC, AWBIN_VERSION, BinarySnapshotInfo, companion_awbin_path, decode_binary_snapshot,
    encode_binary_snapshot, load_binary_snapshot, save_binary_snapshot,
    save_companion_binary_cache, try_load_fresh_companion_binary,
};
pub use body_slab::{
    AWSLAB_MAGIC, AWSLAB_VERSION, BodySlabInfo, BodySlabReader, SlabEntry, companion_slab_path,
    dehydrate_store_bodies, write_body_slab,
};
pub use compile_wiki::{CompileWikiReport, WikiVerbosity, compile_wiki_tree};
pub use crypto_log::{
    Bytes64, Ed25519Keypair, Hash32, LogCheckpoint, MerkleConsistencyProof, MerkleInclusionProof,
    TransparencyEntry, TransparencyLog, bytes_to_hex, ed25519_public_key, ed25519_sign,
    ed25519_verify, hash_to_hex, hex_to_bytes, hex_to_bytes64, hex_to_hash, hmac_sha256,
    hmac_sha256_hex, jcs_canonicalize, rfc6962_leaf_hash, rfc6962_node_hash, sha256, sha256_hex,
    sha512, sign_checkpoint, verify_checkpoint_sig, verify_consistency_proof, verify_ed25519_hex,
    verify_hmac_sha256_hex, verify_inclusion_proof,
};
pub use daemon::{
    DaemonClient, DaemonConfig, DaemonEndpoint, DaemonHandle, DaemonStats, MAX_DAEMON_LINE_BYTES,
    daemon_endpoint_file, discover_running_daemon, start_daemon,
};
pub use dox::{
    DoxCompileReport, DoxComplianceReport, DoxContract, DoxResolution, DoxViolation,
    DoxViolationKind, compile_dox_tree, lint_store_dox_contracts, parse_dox_contract,
    resolve_dox_chain, verify_dox_compliance,
};
pub use events::{
    MemoryEvent, MemoryEventBus, MemoryEventKind, WebhookSubscription, append_event_jsonl,
};
pub use hooks::{
    HarnessTarget, ObservationOutcome, PreCompactReport, PreCompactRequest, SessionEndReport,
    ToolObservation, append_observation_jsonl, generate_harness_hooks_config,
    generate_mcp_server_config, hook_observe, hook_pre_compact, hook_session_end,
    hook_session_end_with_observations, hook_session_start, read_observations_jsonl,
};
pub use http::HttpEmbedder;
pub use json::JsonValue;
pub use local_models::{
    EmbedApiKind, EmbeddingModelPreset, EmbeddingPresetSpec, HttpQueryRewriter, HttpReranker,
    JuliaClient, JuliaDecisionAnswer, JuliaDecisionResponse, JuliaQuestion, LocalModelEmbedder,
};
pub use lock::{FileLockConfig, FileLockGuard, LockAcquireStats, with_store_lock};
pub use lsp::{LspSession, read_lsp_message, run_lsp_stdio, write_lsp_message};
pub use markdown::export_markdown_wiki;
pub use markdown_refactor::{
    ExtractReport, InlineReport, NormalizeReport, SquashConfig, SquashReport,
    adjust_markdown_headings, export_graph_dot, extract_section_to_file, inline_markdown_link,
    normalize_markdown_workspace, shift_markdown_headings, squash_node_graph,
};
pub use mcp::{
    McpRuntimeState, McpToolProfile, handle_mcp_jsonrpc, maybe_spill_to_sidechannel,
    resolve_confined_workspace_path, run_mcp_stdio, run_mcp_stdio_with_profile,
    tool_manifest_for_profile,
};
pub use mcp_http::{
    MAX_MCP_HTTP_BODY_BYTES, MAX_MCP_HTTP_HEADERS, McpHttpConfig, McpHttpHandle,
    serve_mcp_streamable_http_blocking, start_mcp_streamable_http,
};
pub use mcp_pipe::{MAX_PIPE_STEPS, PipeExecutionReport, execute_wiki_pipeline};
pub use memcube::{
    MemCubeExportConfig, MemCubeExportReport, MemCubeMetadata, MemCubeMountReport, export_memcube,
    inspect_memcube, mount_memcube,
};
pub use memfs::{
    MemFsConfig, MemFsPullReport, MemFsPushReport, memfs_pull, memfs_push,
    render_memfs_system_prompt,
};
pub use mermaid::{
    render_architecture_mermaid, render_belief_timeline_mermaid, render_c4_architecture_mermaid,
    render_er_mermaid, render_sequence_mermaid, render_subgraph_mermaid, render_workflow_mermaid,
};
pub use okf::{
    AttestedComputationReceipt, AttestedComputationSpec, OkfExportReport, OkfImportReport,
    OkfIssue, OkfIssueSeverity, OkfTrustAuditEntry, OkfTrustTier, OkfValidationReport,
    apply_okf_agent_edit_downgrade, attest_node_computation, audit_okf_trust,
    derive_okf_trust_tier, export_okf_bundle, export_okf_bundle_with_viz, import_okf_bundle,
    okf_freshness_factor, parse_attested_computation, parse_okf_timestamp, render_okf_viz_html,
    validate_okf_bundle, verify_attested_computation,
};
pub use persistence::{
    decode_full_snapshot_json, decode_snapshot_metadata_json, encode_full_snapshot_json,
    encode_snapshot_metadata_json, load_full_snapshot, load_snapshot, save_full_snapshot,
    save_snapshot,
};
pub use proxy::{
    MAX_PROXY_BODY_BYTES, MAX_PROXY_HEADER_LINE_BYTES, MAX_PROXY_HEADERS, MemoryRouterConfig,
    ProxyAction, ProxyConfig, ProxyStats, process_proxy_request, process_proxy_request_with_wiki,
    serve_context_proxy, serve_memory_router_proxy, validate_upstream_url,
};
pub use session_commit::{
    MemoryDiffOp, SessionCommitReport, SessionTurnInput, commit_session,
    parse_session_transcript_text,
};
pub use skill_packager::{
    RouterManifest, RouterRoute, SkillPackageConfig, SkillPackageReport, SkillPackageTarget,
    package_agent_skills, render_llms_txt_pair, route_query_to_subskills,
};
pub use staging::{
    AdoptReport, HarvestReport, HarvestedTask, RollbackReport, StagedFile, StagedProposalManifest,
    adopt_staged_proposal, harvest_harness_sessions, list_staged_proposals,
    rollback_staged_proposal, stage_proposals,
};
pub use static_site::{StaticSiteReport, export_static_site};
pub use wal::{
    WalCompactionReport, WalOp, WalReplayReport, WalStatus, append_wal_op, compact_wal_to_snapshot,
    inspect_wal, load_full_with_wal, replay_wal_into_store, wal_path_for,
};
pub use watch::{
    FileFingerprint, WatchConfig, WatchDelta, WatchSessionReport, WatchState, WatchTickReport,
    diff_fingerprints, scan_directory_fingerprints, watch_loop, watch_once,
};
pub use web::{
    HttpResponse, constant_time_eq, generate_session_csrf_token, handle_http_request,
    handle_http_request_secured, is_allowed_local_host, is_mutating_api_path, serve_web_ui,
};
