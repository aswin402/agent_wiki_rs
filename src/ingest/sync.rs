//! Incremental workspace & repository Markdown + source-code synchronizer.
//!
//! Ingests BOTH Markdown (`AGENTS.md`, `CLAUDE.md`, `SKILL.md`, `wiki/`, `docs/`, `workflows/`)
//! AND source code (`.rs`, `.ts`, `.tsx`, `.js`, `.jsx`, `.py`, `.go`, `Cargo.toml`, `package.json`),
//! wires cross-file `[[wikilinks]]`, `SkillRequires`, `CodeImports`, and `CodeDefines` (`file:line`),
//! records dangling links for structural linting, and preserves learned bandit posteriors on edit.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::graph::{HypergraphStore, retain_node};
use crate::ingest::artifacts::{is_artifact_file, parse_artifact_file};
use crate::ingest::boundaries::{extract_boundaries, is_sql_file, parse_sql_schema};
use crate::ingest::code_parser::{is_supported_code_file, parse_code_file};
use crate::ingest::examples::{
    extract_test_examples, is_ipynb_file, is_llms_txt_file, is_openapi_file, parse_ipynb,
    parse_llms_txt, parse_openapi_spec,
};
use crate::ingest::graph_stanza::{GraphStanza, apply_stanzas_to_store, parse_stanzas_yaml};
use crate::ingest::lineage::SourceMemoRecord;
use crate::ingest::markdown_parser::parse_markdown_doc;
use crate::ingest::markitdown::{
    DocumentConverterResult, MarkItDown, StreamInfo, is_markitdown_file,
};
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".agent_wiki",
    "dist",
    "build",
    ".next",
    ".venv",
    "__pycache__",
    "wiki_export",
];

/// Skip oversized generated/minified code/text files (> 256 KB).
const MAX_INDEXABLE_BYTES: u64 = 256 * 1024;
/// Allow larger binary/office/PDF documents (up to 8 MiB) via `MarkItDown`.
const MAX_MARKITDOWN_BYTES: u64 = 8 * 1024 * 1024;

/// Persistent manifest mapping relative file paths to `(content_hash, NodeId)` for incremental sync.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncManifest {
    /// `relative_path -> (fnv1a_content_hash, node_id)`
    pub entries: BTreeMap<String, (u64, NodeId)>,
}

/// Summary returned by [`sync_directory`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncReport {
    /// Total Markdown and source-code files scanned.
    pub files_scanned: usize,
    /// Files newly ingested or updated due to content change.
    pub files_synced: usize,
    /// Source-code files ingested with symbol extraction.
    pub code_files_synced: usize,
    /// Grounded public code symbols (`file:line`) extracted.
    pub symbols_extracted: usize,
    /// Symbol-level `CodeCalls` and `CodeExtends` edges wired.
    pub calls_wired: usize,
    /// External boundary interfaces (`CLI`, `HTTP`, `MCP`, `ENV`) extracted.
    pub boundaries_extracted: usize,
    /// SQL database tables extracted from `.sql` schemas.
    pub sql_tables_extracted: usize,
    /// DevOps, CI/CD, container, and build artifacts extracted (`Dockerfile`, workflows, `Makefile`).
    pub artifacts_extracted: usize,
    /// Runnable test-case usage examples extracted (`Demonstrates` hyperedges, C3.2).
    pub test_examples_extracted: usize,
    /// `OpenAPI` / Swagger HTTP endpoints extracted.
    pub openapi_endpoints_extracted: usize,
    /// Jupyter `.ipynb` notebooks ingested.
    pub notebooks_extracted: usize,
    /// Structured links ingested from `llms.txt` manifests.
    pub llms_txt_links_extracted: usize,
    /// Office, PDF, HTML, CSV, EML, EPUB, and XML documents converted via `MarkItDown`.
    pub documents_converted: usize,
    /// Declarative `tree-sitter-graph`-style Stanza edges wired from `.agent_wiki/stanzas.yaml`.
    pub stanza_edges_wired: usize,
    /// Unchanged files skipped via content hash.
    pub files_skipped: usize,
    /// Inline structured claims extracted and retained via AGM.
    pub claims_extracted: usize,
    /// Cross-file `WikiLink`, `SkillRequires`, `CodeImports`, and `CodeDefines` edges wired.
    pub edges_wired: usize,
    /// Unresolved dangling links recorded for structural linting.
    pub unresolved_links_recorded: usize,
    /// Tracked source files deleted from disk and reconciled cleanly via `LineageTrackingTable`.
    pub files_deleted: usize,
    /// Orphaned derived nodes archived by `CocoIndex` incremental delete reconciliation.
    pub orphaned_nodes_archived: usize,
    /// Unchanged memoized units reused inside modified files without redundant churn.
    pub memo_units_reused: usize,
}

struct SyncState<'a> {
    store: &'a mut HypergraphStore,
    manifest: &'a mut SyncManifest,
    now: Timestamp,
    title_or_path_index: BTreeMap<String, NodeId>,
    symbol_index: BTreeMap<String, NodeId>,
    table_index: BTreeMap<String, NodeId>,
    pending_links: Vec<(NodeId, EdgeKind, Vec<String>)>,
    pending_calls: Vec<(NodeId, EdgeKind, String, String)>,
    pending_fks: Vec<(NodeId, String, String)>,
    pending_demos: Vec<(NodeId, Vec<String>)>,
    emitted_by_source: BTreeMap<String, Vec<NodeId>>,
    report: SyncReport,
}

/// Incrementally ingests Markdown docs and source-code files from `root` into `store`.
pub fn sync_directory(
    store: &mut HypergraphStore,
    manifest: &mut SyncManifest,
    root: impl AsRef<Path>,
    now: Timestamp,
) -> Result<SyncReport> {
    let root = root.as_ref();
    let mut files = Vec::new();
    collect_repo_files(root, root, &mut files)?;
    files.sort();

    let mut title_or_path_index: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut symbol_index: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut table_index: BTreeMap<String, NodeId> = BTreeMap::new();

    // Pre-populate resolution index from existing active nodes and synced paths.
    for node in store.nodes() {
        if node.status == NodeStatus::Active {
            let low = node.title.to_ascii_lowercase();
            title_or_path_index.insert(low.clone(), node.id);
            if node.kind == NodeKind::Entity && !node.title.starts_with("Module ") {
                if node.tags.iter().any(|t| t == "sql-table") {
                    let tname = low.strip_prefix("table ").unwrap_or(&low).to_string();
                    table_index.insert(tname, node.id);
                } else {
                    symbol_index.insert(low, node.id);
                }
            }
        }
    }
    for (rel, &(_, nid)) in &manifest.entries {
        if store
            .node(nid)
            .is_some_and(|n| n.status == NodeStatus::Active)
        {
            register_path_keys(&mut title_or_path_index, rel, nid);
        }
    }

    let mut state = SyncState {
        store,
        manifest,
        now,
        title_or_path_index,
        symbol_index,
        table_index,
        pending_links: Vec::new(),
        pending_calls: Vec::new(),
        pending_fks: Vec::new(),
        pending_demos: Vec::new(),
        emitted_by_source: BTreeMap::new(),
        report: SyncReport {
            files_scanned: files.len(),
            ..SyncReport::default()
        },
    };

    // Pass 1A: Read, content-hash, and parse changed files in parallel via pure-`std`
    // `std::thread::scope`, then apply all mutations in exact path-sorted order for 100%
    // bit-for-bit determinism (`NodeId`s, hyperedges, and manifest identical to sequential!).
    let existing_hashes: BTreeMap<String, u64> = state
        .manifest
        .entries
        .iter()
        .filter(|&(_, &(_, nid))| state.store.node(nid).is_some())
        .map(|(rel, &(h, _))| (rel.clone(), h))
        .collect();

    let prepared = parse_files_parallel(&files, &existing_hashes);
    let custom_stanzas: Vec<GraphStanza> =
        fs::read_to_string(root.join(".agent_wiki/stanzas.yaml"))
            .ok()
            .and_then(|yaml| parse_stanzas_yaml(&yaml).ok())
            .unwrap_or_default();

    // Pass 1B: Deterministic sequential mutation in sorted relative-path order.
    let mut synced_source_hashes: Vec<(String, u64)> = Vec::new();
    for work in prepared {
        match work {
            PreparedFileWork::Unreadable => {}
            PreparedFileWork::Skipped => {
                state.report.files_skipped += 1;
            }
            PreparedFileWork::Markdown {
                rel_path,
                raw,
                hash,
            } => {
                sync_markdown_file(&mut state, &rel_path, &raw, hash);
                synced_source_hashes.push((rel_path, hash));
            }
            PreparedFileWork::LlmsTxt {
                rel_path,
                raw,
                hash,
            } => {
                sync_llms_txt_file(&mut state, &rel_path, &raw, hash);
                synced_source_hashes.push((rel_path, hash));
            }
            PreparedFileWork::OpenApi {
                rel_path,
                parsed,
                hash,
            } => {
                sync_openapi_file(&mut state, &rel_path, &parsed, hash);
                synced_source_hashes.push((rel_path, hash));
            }
            PreparedFileWork::Ipynb {
                rel_path,
                parsed,
                hash,
            } => {
                sync_ipynb_file(&mut state, &rel_path, &parsed, hash);
                synced_source_hashes.push((rel_path, hash));
            }
            PreparedFileWork::Sql {
                rel_path,
                raw,
                hash,
            } => {
                sync_sql_file(&mut state, &rel_path, &raw, hash);
                synced_source_hashes.push((rel_path, hash));
            }
            PreparedFileWork::Artifact {
                rel_path,
                parsed,
                hash,
            } => {
                sync_artifact_file(&mut state, &rel_path, &parsed, hash);
                synced_source_hashes.push((rel_path, hash));
            }
            PreparedFileWork::Code {
                rel_path,
                raw,
                parsed,
                boundaries,
                examples,
                hash,
            } => {
                sync_code_file_preparsed(
                    &mut state, &rel_path, &raw, &parsed, boundaries, examples, hash,
                );
                if !custom_stanzas.is_empty()
                    && let Ok(srep) = apply_stanzas_to_store(
                        state.store,
                        &rel_path,
                        &raw,
                        &custom_stanzas,
                        state.now,
                    )
                {
                    state.report.stanza_edges_wired += srep.edges_created;
                    state.report.edges_wired += srep.edges_created;
                }
                synced_source_hashes.push((rel_path, hash));
            }
            PreparedFileWork::ConvertedDoc {
                rel_path,
                converted,
                hash,
            } => {
                sync_converted_doc_file(&mut state, &rel_path, &converted, hash);
                synced_source_hashes.push((rel_path, hash));
            }
        }
    }

    // Pass 2: resolve cross-file `[[wikilinks]]`, relative links, `SkillRequires`, and `CodeImports`.
    let pending_links = std::mem::take(&mut state.pending_links);
    let mut cleared_sources = std::collections::BTreeSet::new();
    for (src_id, edge_kind, targets) in pending_links {
        if cleared_sources.insert(src_id) {
            state.store.clear_unresolved_for(src_id);
        }
        for raw_target in targets {
            let key = raw_target.trim().to_ascii_lowercase();
            let normalized_mod = key.replace('/', "::");
            let stem_key = Path::new(&key)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&key)
                .to_string();
            let tail_key = normalized_mod
                .rsplit("::")
                .next()
                .unwrap_or(&stem_key)
                .to_string();

            let dst = state
                .title_or_path_index
                .get(&key)
                .or_else(|| state.title_or_path_index.get(&normalized_mod))
                .or_else(|| state.title_or_path_index.get(&stem_key))
                .or_else(|| state.title_or_path_index.get(&tail_key))
                .copied();

            if let Some(dst_id) = dst
                && dst_id != src_id
            {
                let (r_src, r_dst) = match edge_kind {
                    EdgeKind::SkillRequires => {
                        (ParticipantRole::Procedure, ParticipantRole::Precondition)
                    }
                    _ => (ParticipantRole::Subject, ParticipantRole::Object),
                };
                if state
                    .store
                    .add_hyperedge(
                        edge_kind,
                        format!("link:{raw_target}"),
                        vec![
                            Participant::new(src_id, r_src),
                            Participant::new(dst_id, r_dst),
                        ],
                        1.15,
                        Opinion::default(),
                        BiTemporal::at(state.now),
                    )
                    .is_ok()
                {
                    state.report.edges_wired += 1;
                }
            } else if matches!(edge_kind, EdgeKind::WikiLink | EdgeKind::SkillRequires) {
                // Record dangling doc/skill links so structural `lint` flags them explicitly!
                state.store.record_unresolved_link(src_id, raw_target);
                state.report.unresolved_links_recorded += 1;
            }
        }
    }

    // Pass 3: resolve symbol-level `CodeCalls` & `CodeExtends` with import-aware disambiguation!
    // Count symbol name frequencies + owning modules so ambiguous short method names (like `parse`,
    // `raw`, `as_str`) never fabricate false cross-module call edges!
    let mut symbol_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut sym_owner: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    for edge in state.store.edges() {
        if edge.kind == EdgeKind::CodeDefines {
            let sub = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Subject)
                .map(|p| p.node);
            let obj = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Object)
                .map(|p| p.node);
            if let (Some(m), Some(s)) = (sub, obj) {
                sym_owner.insert(s, m);
                if let Some(sn) = state.store.node(s) {
                    *symbol_counts
                        .entry(sn.title.to_ascii_lowercase())
                        .or_insert(0) += 1;
                }
            }
        }
    }
    let mut mod_imports: BTreeMap<NodeId, std::collections::BTreeSet<NodeId>> = BTreeMap::new();
    for edge in state.store.edges() {
        if edge.kind == EdgeKind::CodeImports {
            let sub = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Subject)
                .map(|p| p.node);
            let obj = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Object)
                .map(|p| p.node);
            if let (Some(u), Some(v)) = (sub, obj) {
                mod_imports.entry(u).or_default().insert(v);
            }
        }
    }

    let pending_calls = std::mem::take(&mut state.pending_calls);
    let mut seen_call_edges = std::collections::BTreeSet::new();
    for (fallback_mod_id, edge_kind, caller_name, callee_name) in pending_calls {
        let callee_key = callee_name.to_ascii_lowercase();
        let Some(&dst_id) = state.symbol_index.get(&callee_key) else {
            continue;
        };
        let caller_key = caller_name.to_ascii_lowercase();
        let src_id = state
            .symbol_index
            .get(&caller_key)
            .copied()
            .unwrap_or(fallback_mod_id);
        if src_id == dst_id {
            continue;
        }
        // Disambiguate cross-module calls: allow if same module, explicitly imported, or
        // a distinctive unique symbol (`snake_case` / `CamelCase` / `PascalCase`)!
        let dst_mod = sym_owner.get(&dst_id).copied().unwrap_or(dst_id);
        let same_mod = dst_mod == fallback_mod_id;
        let imported = mod_imports
            .get(&fallback_mod_id)
            .is_some_and(|imps| imps.contains(&dst_mod));
        let is_unique = symbol_counts.get(&callee_key).copied().unwrap_or(0) <= 1;
        let is_distinctive =
            callee_name.contains('_') || callee_name.chars().any(char::is_uppercase);
        let allow_call = same_mod || imported || (is_unique && is_distinctive);
        if edge_kind == EdgeKind::CodeCalls && !allow_call {
            continue;
        }
        if !seen_call_edges.insert((src_id, dst_id, edge_kind)) {
            continue;
        }
        if state
            .store
            .add_hyperedge(
                edge_kind,
                format!("{}:{caller_name}->{callee_name}", edge_kind.as_str()),
                vec![
                    Participant::new(src_id, ParticipantRole::Subject),
                    Participant::new(dst_id, ParticipantRole::Object),
                ],
                1.15,
                Opinion::from_source(SourceTrust::VerifiedTest, 0.94),
                BiTemporal::at(state.now),
            )
            .is_ok()
        {
            state.report.edges_wired += 1;
            state.report.calls_wired += 1;
        }
    }

    // Pass 4: resolve SQL foreign-key `SchemaReferences` edges between extracted tables!
    let pending_fks = std::mem::take(&mut state.pending_fks);
    for (src_table_id, col, target_table) in pending_fks {
        let key = target_table.to_ascii_lowercase();
        if let Some(&dst_table_id) = state.table_index.get(&key)
            && dst_table_id != src_table_id
            && state
                .store
                .add_hyperedge(
                    EdgeKind::SchemaReferences,
                    format!("fk:{col}->{target_table}"),
                    vec![
                        Participant::new(src_table_id, ParticipantRole::Subject),
                        Participant::new(dst_table_id, ParticipantRole::Object),
                    ],
                    1.10,
                    Opinion::from_source(SourceTrust::VerifiedTest, 0.96),
                    BiTemporal::at(state.now),
                )
                .is_ok()
        {
            state.report.edges_wired += 1;
        }
    }

    // Pass 5: resolve test-driven usage examples into `Demonstrates` hyperedges!
    let pending_demos = std::mem::take(&mut state.pending_demos);
    for (example_id, symbols) in pending_demos {
        let mut linked = std::collections::BTreeSet::new();
        for sym in symbols {
            let key = sym.to_ascii_lowercase();
            if let Some(&sym_id) = state.symbol_index.get(&key)
                && sym_id != example_id
                && linked.insert(sym_id)
                && state
                    .store
                    .add_hyperedge(
                        EdgeKind::Demonstrates,
                        format!("demonstrates:{sym}"),
                        vec![
                            Participant::new(example_id, ParticipantRole::Subject),
                            Participant::new(sym_id, ParticipantRole::Object),
                        ],
                        1.15,
                        Opinion::from_source(SourceTrust::VerifiedTest, 0.95),
                        BiTemporal::at(state.now),
                    )
                    .is_ok()
            {
                state.report.edges_wired += 1;
            }
        }
    }

    // Pass 6: `CocoIndex`-style incremental lineage recording & exact cascading orphan deletion!
    {
        let present_sources: std::collections::BTreeSet<String> =
            files.iter().map(|(rel, _)| rel.clone()).collect();
        let mut lineage = state.store.take_lineage();

        for (rel_path, src_hash) in synced_source_hashes {
            let mut memos: BTreeMap<String, SourceMemoRecord> = BTreeMap::new();
            let prefix_colon = format!("{rel_path}:");
            let explicit_ids = state.emitted_by_source.remove(&rel_path);
            let candidate_ids: Vec<NodeId> = if let Some(ids) = explicit_ids {
                ids
            } else {
                state
                    .store
                    .nodes()
                    .filter(|node| {
                        node.status == NodeStatus::Active
                            && (node.source_loc.as_deref().is_some_and(|loc| {
                                loc == rel_path || loc.starts_with(&prefix_colon)
                            }) || state
                                .manifest
                                .entries
                                .get(&rel_path)
                                .is_some_and(|&(_, fid)| fid == node.id))
                    })
                    .map(|n| n.id)
                    .collect()
            };
            for nid in candidate_ids {
                let Some(node) = state.store.node(nid) else {
                    continue;
                };
                if node.status != NodeStatus::Active {
                    continue;
                }
                let is_file = state
                    .manifest
                    .entries
                    .get(&rel_path)
                    .is_some_and(|&(_, fid)| fid == node.id);
                let (memo_key, stage) = if is_file {
                    ("file".to_string(), "file".to_string())
                } else {
                    (
                        format!("{}:{}", node.kind.as_str(), node.title),
                        "derived_node".to_string(),
                    )
                };
                let unit_hash = fnv1a_64(node.content.full.as_bytes());
                let entry = memos
                    .entry(memo_key.clone())
                    .or_insert_with(|| SourceMemoRecord {
                        memo_key,
                        content_hash: unit_hash,
                        transform_stage: stage,
                        target_nodes: Vec::new(),
                        target_edges: Vec::new(),
                    });
                if !entry.target_nodes.contains(&node.id) {
                    entry.target_nodes.push(node.id);
                }
            }
            let r = lineage.record_source_run(state.store, &rel_path, src_hash, memos, state.now);
            state.report.memo_units_reused += r.memo_hits;
            state.report.orphaned_nodes_archived += r.nodes_orphaned_archived;
        }

        let deleted_reports =
            lineage.reconcile_deleted_sources(state.store, &present_sources, state.now);
        for drep in deleted_reports {
            state.manifest.entries.remove(&drep.source_key);
            state.report.files_deleted += 1;
            state.report.orphaned_nodes_archived += drep.nodes_orphaned_archived;
        }
        state.store.set_lineage(lineage);
    }

    if state.report.files_synced > 0 || state.report.files_deleted > 0 {
        state.store.record_log(
            state.now,
            "sync",
            format!("Synced {}", root.display()),
            format!(
                "scanned={}, synced={} (code={}, symbols={}, calls={}, boundaries={}, tables={}), skipped={}, claims={}, edges={}, unresolved={}",
                state.report.files_scanned,
                state.report.files_synced,
                state.report.code_files_synced,
                state.report.symbols_extracted,
                state.report.calls_wired,
                state.report.boundaries_extracted,
                state.report.sql_tables_extracted,
                state.report.files_skipped,
                state.report.claims_extracted,
                state.report.edges_wired,
                state.report.unresolved_links_recorded
            ),
        );
    }

    Ok(state.report)
}

fn sync_markdown_file(state: &mut SyncState<'_>, rel_path: &str, raw: &str, hash: u64) {
    let parsed = parse_markdown_doc(&PathBuf::from(rel_path), raw);
    let mut draft = NodeDraft::new(parsed.kind, parsed.title.clone(), parsed.body, state.now)
        .with_digest(parsed.digest)
        .with_tags(parsed.tags)
        .with_triggers(parsed.triggers)
        .with_trust(parsed.trust, 0.92)
        .with_workflow_steps(parsed.steps)
        .with_source_loc(rel_path)
        .with_extra_frontmatter(parsed.extra_frontmatter);
    if let Some(uri) = parsed.resource_uri {
        draft = draft.with_resource_uri(uri);
    }
    if let Some(ot) = parsed.okf_type {
        draft = draft.with_okf_type(ot);
    }

    let node_id = upsert_synced_node(
        state.store,
        state.manifest,
        rel_path,
        draft,
        parsed.trust,
        state.now,
    );
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, node_id));
    state
        .title_or_path_index
        .insert(parsed.title.to_ascii_lowercase(), node_id);
    register_path_keys(&mut state.title_or_path_index, rel_path, node_id);

    for (sentence, claim) in parsed.inline_claims {
        let fact_draft = NodeDraft::new(
            NodeKind::Fact,
            format!("{} {}", claim.subject, claim.predicate),
            sentence,
            state.now,
        )
        .with_tags([claim.subject.clone(), claim.predicate.clone()])
        .with_trust(parsed.trust, 0.92)
        .with_source_loc(rel_path)
        .with_claim(claim);
        if let Ok(out) = retain_node(state.store, fact_draft) {
            state.report.claims_extracted += 1;
            let _ = state.store.add_hyperedge(
                EdgeKind::Evidence,
                format!("extracted_from:{rel_path}"),
                vec![
                    Participant::new(out.node_id, ParticipantRole::Subject),
                    Participant::new(node_id, ParticipantRole::Source),
                ],
                1.0,
                Opinion::from_source(parsed.trust, 0.92),
                BiTemporal::at(state.now),
            );
            state.report.edges_wired += 1;
        }
    }

    if !parsed.links.is_empty() {
        state
            .pending_links
            .push((node_id, EdgeKind::WikiLink, parsed.links));
    }
    if !parsed.requires.is_empty() {
        state
            .pending_links
            .push((node_id, EdgeKind::SkillRequires, parsed.requires));
    }
    state.report.files_synced += 1;
}

fn sync_code_file_preparsed(
    state: &mut SyncState<'_>,
    rel_path: &str,
    _raw: &str,
    parsed: &crate::ingest::code_parser::ParsedCodeFile,
    boundaries: Vec<crate::ingest::boundaries::BoundaryInterface>,
    examples: Vec<crate::ingest::examples::TestExample>,
    hash: u64,
) {
    let mut body = format!(
        "Source module `{}` ({}, {} lines, complexity {}) at `{rel_path}`.\n",
        parsed.module_name, parsed.language, parsed.line_count, parsed.complexity
    );
    if !parsed.module_doc.is_empty() {
        let _ = writeln!(body, "\n{}\n", parsed.module_doc);
    }
    if !parsed.symbols.is_empty() {
        body.push_str("\n## Public Symbols\n");
        for sym in &parsed.symbols {
            if matches!(sym.kind, "const" | "static") {
                let _ = writeln!(
                    body,
                    "- `{}` `{}` ({rel_path}:{}): `{}`",
                    sym.kind, sym.name, sym.line, sym.signature
                );
            } else {
                let _ = writeln!(
                    body,
                    "- `{}` `{}` ({rel_path}:{})",
                    sym.kind, sym.name, sym.line
                );
            }
        }
    }
    if !parsed.imports.is_empty() {
        let _ = writeln!(body, "\n## Imports\n- {}", parsed.imports.join(", "));
    }

    let sym_names: Vec<&str> = parsed
        .symbols
        .iter()
        .take(6)
        .map(|s| s.name.as_str())
        .collect();
    let digest = if parsed.module_doc.is_empty() {
        format!(
            "{} module `{}` ({rel_path}, {} lines): {}",
            parsed.language,
            parsed.module_name,
            parsed.line_count,
            sym_names.join(", ")
        )
    } else {
        format!("{} ({rel_path}): {}", parsed.module_name, parsed.module_doc)
    };

    let mut tags = vec![parsed.language.to_string(), "code".to_string()];
    for seg in parsed.module_name.split([':', '/']) {
        let clean = seg.trim().to_ascii_lowercase();
        if clean.len() >= 2 && !tags.contains(&clean) {
            tags.push(clean);
        }
    }

    let draft = NodeDraft::new(
        NodeKind::Entity,
        format!("Module {}", parsed.module_name),
        body,
        state.now,
    )
    .with_digest(digest)
    .with_tags(tags.clone())
    .with_trust(SourceTrust::VerifiedTest, 0.96)
    .with_source_loc(format!("{rel_path}:1"))
    .with_complexity(u32::try_from(parsed.complexity).unwrap_or(u32::MAX));

    // Pre-compute grounded public symbols (`file:line`) and identify memo-preserved symbols
    // BEFORE superseding the module node so unchanged functions keep their exact `NodeId` & traces!
    let mut prepared_syms = Vec::new();
    let mut preserved_symbols = std::collections::BTreeSet::new();
    for sym in parsed.symbols.iter().take(24) {
        let loc = format!("{rel_path}:{}", sym.line);
        let code_excerpt = if sym.body.is_empty() {
            sym.signature.as_str()
        } else {
            sym.body.as_str()
        };
        let sym_body = if sym.doc.is_empty() {
            format!(
                "`{}` ({}) defined at `{loc}`:\n```text\n{code_excerpt}\n```",
                sym.name, sym.kind
            )
        } else {
            format!(
                "{}\n\nDefined at `{loc}`:\n```text\n{code_excerpt}\n```",
                sym.doc
            )
        };
        let inline_summary = compact_symbol_summary(sym, 180);
        let sym_digest = if inline_summary.is_empty() {
            format!(
                "{} `{}` at `{loc}`{}",
                sym.kind,
                sym.name,
                if sym.doc.is_empty() {
                    String::new()
                } else {
                    format!(" — {}", sym.doc)
                }
            )
        } else {
            format!("{} `{}` at `{loc}`: {inline_summary}", sym.kind, sym.name)
        };
        let memo_key = format!("entity:{}", sym.name);
        let sym_hash = fnv1a_64(sym_body.as_bytes());
        let memo_hit_id = state
            .store
            .lineage()
            .lookup_memo(state.store, rel_path, &memo_key, sym_hash)
            .and_then(|m| m.target_nodes.first().copied());
        if let Some(id) = memo_hit_id {
            preserved_symbols.insert(id);
        }
        prepared_syms.push((sym, loc, sym_body, sym_digest, memo_hit_id));
    }

    let mod_id = upsert_synced_node_preserving(
        state.store,
        state.manifest,
        rel_path,
        draft,
        SourceTrust::VerifiedTest,
        state.now,
        &preserved_symbols,
    );
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, mod_id));
    state
        .title_or_path_index
        .insert(parsed.module_name.to_ascii_lowercase(), mod_id);
    state.title_or_path_index.insert(
        format!("module {}", parsed.module_name.to_ascii_lowercase()),
        mod_id,
    );
    register_path_keys(&mut state.title_or_path_index, rel_path, mod_id);
    let mut emitted_nodes = vec![mod_id];

    for (sym, loc, sym_body, sym_digest, memo_hit_id) in prepared_syms {
        let sym_id = if let Some(existing_sym_id) = memo_hit_id {
            existing_sym_id
        } else {
            state.store.insert_raw_node(
                NodeDraft::new(NodeKind::Entity, sym.name.clone(), sym_body, state.now)
                    .with_digest(sym_digest)
                    .with_tags(tags.clone())
                    .with_trust(SourceTrust::VerifiedTest, 0.96)
                    .with_source_loc(loc),
            )
        };
        state
            .title_or_path_index
            .entry(sym.name.to_ascii_lowercase())
            .or_insert(sym_id);
        state
            .symbol_index
            .entry(sym.name.to_ascii_lowercase())
            .or_insert(sym_id);

        if state
            .store
            .add_hyperedge(
                EdgeKind::CodeDefines,
                format!("defines:{}", sym.name),
                vec![
                    Participant::new(mod_id, ParticipantRole::Subject),
                    Participant::new(sym_id, ParticipantRole::Object),
                ],
                1.05,
                Opinion::from_source(SourceTrust::VerifiedTest, 0.96),
                BiTemporal::at(state.now),
            )
            .is_ok()
        {
            state.report.edges_wired += 1;
        }
        emitted_nodes.push(sym_id);
        state.report.symbols_extracted += 1;
    }

    // Queue symbol-level `CodeCalls` and `CodeExtends` for cross-file Pass-3 resolution.
    for (caller, callee) in &parsed.calls {
        state
            .pending_calls
            .push((mod_id, EdgeKind::CodeCalls, caller.clone(), callee.clone()));
    }
    for (child, parent) in &parsed.extends {
        state
            .pending_calls
            .push((mod_id, EdgeKind::CodeExtends, child.clone(), parent.clone()));
    }

    // Extract external boundary interfaces (`CLI`, `HTTP`, `MCP`, `ENV`) with `file:line`.
    for boundary in boundaries {
        let b_title = format!("Boundary [{}] {}", boundary.kind.as_str(), boundary.name);
        let b_body = format!(
            "External `{}` boundary `{}` declared at `{}`.\n```text\n{}\n```",
            boundary.kind.as_str(),
            boundary.name,
            boundary.location,
            boundary.detail
        );
        let b_digest = format!(
            "{} boundary `{}` at `{}`",
            boundary.kind.as_str().to_uppercase(),
            boundary.name,
            boundary.location
        );
        let b_id = state.store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, b_title, b_body, state.now)
                .with_digest(b_digest)
                .with_tags(["boundary", boundary.kind.as_str(), parsed.language])
                .with_trust(SourceTrust::VerifiedTest, 0.96)
                .with_source_loc(boundary.location),
        );
        if state
            .store
            .add_hyperedge(
                EdgeKind::CodeDefines,
                format!("exposes:{}", boundary.name),
                vec![
                    Participant::new(mod_id, ParticipantRole::Subject),
                    Participant::new(b_id, ParticipantRole::Object),
                ],
                1.05,
                Opinion::from_source(SourceTrust::VerifiedTest, 0.96),
                BiTemporal::at(state.now),
            )
            .is_ok()
        {
            state.report.edges_wired += 1;
        }
        emitted_nodes.push(b_id);
        state.report.boundaries_extracted += 1;
    }

    // Extract runnable test-case usage examples (`Demonstrates` hyperedges, C3.2).
    for ex in examples.into_iter().take(12) {
        let loc = format!("{}:{}", ex.file, ex.line);
        let mut ex_body = format!("Grounded usage example `{}` from `{loc}`.\n", ex.name);
        if !ex.exercised_symbols.is_empty() {
            let _ = writeln!(ex_body, "Exercises: {}", ex.exercised_symbols.join(", "));
        }
        if !ex.assertions.is_empty() {
            let _ = writeln!(ex_body, "Assertions: {}", ex.assertions.join(" | "));
        }
        let _ = writeln!(ex_body, "\n```{}\n{}\n```", ex.language, ex.snippet);
        let ex_digest = format!(
            "How-To test `{}` at `{loc}` exercising {}",
            ex.name,
            if ex.exercised_symbols.is_empty() {
                parsed.module_name.clone()
            } else {
                ex.exercised_symbols
                    .iter()
                    .take(4)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        let ex_id = state.store.insert_raw_node(
            NodeDraft::new(
                NodeKind::WikiPage,
                format!("Example {}", ex.name),
                ex_body,
                state.now,
            )
            .with_digest(ex_digest)
            .with_tags(["test-example", "how-to", parsed.language])
            .with_trust(SourceTrust::VerifiedTest, 0.95)
            .with_source_loc(loc),
        );
        if state
            .store
            .add_hyperedge(
                EdgeKind::CodeDefines,
                format!("defines_test:{}", ex.name),
                vec![
                    Participant::new(mod_id, ParticipantRole::Subject),
                    Participant::new(ex_id, ParticipantRole::Object),
                ],
                1.0,
                Opinion::from_source(SourceTrust::VerifiedTest, 0.95),
                BiTemporal::at(state.now),
            )
            .is_ok()
        {
            state.report.edges_wired += 1;
        }
        if !ex.exercised_symbols.is_empty() {
            state.pending_demos.push((ex_id, ex.exercised_symbols));
        }
        state.report.test_examples_extracted += 1;
    }

    if !parsed.imports.is_empty() {
        state
            .pending_links
            .push((mod_id, EdgeKind::CodeImports, parsed.imports.clone()));
    }
    state
        .emitted_by_source
        .insert(rel_path.to_string(), emitted_nodes);
    state.report.files_synced += 1;
    state.report.code_files_synced += 1;
}

fn sync_sql_file(state: &mut SyncState<'_>, rel_path: &str, raw: &str, hash: u64) {
    let tables = parse_sql_schema(rel_path, raw);
    let summary_names: Vec<&str> = tables.iter().map(|t| t.name.as_str()).collect();
    let file_draft = NodeDraft::new(
        NodeKind::Entity,
        format!("Schema {rel_path}"),
        format!(
            "SQL schema file `{rel_path}` defining {} tables: {}",
            tables.len(),
            summary_names.join(", ")
        ),
        state.now,
    )
    .with_tags(["sql", "schema", "database"])
    .with_trust(SourceTrust::VerifiedTest, 0.96)
    .with_source_loc(format!("{rel_path}:1"));

    let file_id = upsert_synced_node(
        state.store,
        state.manifest,
        rel_path,
        file_draft,
        SourceTrust::VerifiedTest,
        state.now,
    );
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, file_id));
    register_path_keys(&mut state.title_or_path_index, rel_path, file_id);

    for tbl in tables {
        let mut body = format!(
            "SQL table `{}` defined at `{}`.\n\n## Columns\n",
            tbl.name, tbl.location
        );
        for col in &tbl.columns {
            let pk = if col.is_primary_key { " PK" } else { "" };
            let _ = writeln!(body, "- `{}` {}{pk}", col.name, col.col_type);
        }
        if !tbl.foreign_keys.is_empty() {
            body.push_str("\n## Foreign Keys\n");
            for fk in &tbl.foreign_keys {
                let _ = writeln!(
                    body,
                    "- `{}` -> `{}`.`{}`",
                    fk.column, fk.target_table, fk.target_column
                );
            }
        }
        let digest = format!(
            "SQL table `{}` ({} columns, {} FKs) at `{}`",
            tbl.name,
            tbl.columns.len(),
            tbl.foreign_keys.len(),
            tbl.location
        );
        let tbl_id = state.store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Entity,
                format!("Table {}", tbl.name),
                body,
                state.now,
            )
            .with_digest(digest)
            .with_tags(["sql", "sql-table", "database"])
            .with_trust(SourceTrust::VerifiedTest, 0.96)
            .with_source_loc(tbl.location),
        );
        state
            .table_index
            .insert(tbl.name.to_ascii_lowercase(), tbl_id);
        state
            .title_or_path_index
            .insert(tbl.name.to_ascii_lowercase(), tbl_id);

        if state
            .store
            .add_hyperedge(
                EdgeKind::CodeDefines,
                format!("defines_table:{}", tbl.name),
                vec![
                    Participant::new(file_id, ParticipantRole::Subject),
                    Participant::new(tbl_id, ParticipantRole::Object),
                ],
                1.05,
                Opinion::from_source(SourceTrust::VerifiedTest, 0.96),
                BiTemporal::at(state.now),
            )
            .is_ok()
        {
            state.report.edges_wired += 1;
        }
        for fk in tbl.foreign_keys {
            state.pending_fks.push((tbl_id, fk.column, fk.target_table));
        }
        state.report.sql_tables_extracted += 1;
    }

    state.report.files_synced += 1;
}

fn sync_artifact_file(
    state: &mut SyncState<'_>,
    rel_path: &str,
    parsed: &crate::ingest::artifacts::ParsedArtifact,
    hash: u64,
) {
    let draft = NodeDraft::new(
        NodeKind::Entity,
        parsed.title.clone(),
        parsed.body.clone(),
        state.now,
    )
    .with_digest(parsed.digest.clone())
    .with_tags(["ops", "artifact", parsed.kind.as_str()])
    .with_trust(SourceTrust::HumanSpec, 0.94)
    .with_source_loc(format!("{rel_path}:1"));

    let art_id = upsert_synced_node(
        state.store,
        state.manifest,
        rel_path,
        draft,
        SourceTrust::HumanSpec,
        state.now,
    );
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, art_id));
    state
        .title_or_path_index
        .insert(parsed.title.to_ascii_lowercase(), art_id);
    register_path_keys(&mut state.title_or_path_index, rel_path, art_id);

    if !parsed.references.is_empty() {
        state
            .pending_links
            .push((art_id, EdgeKind::CodeImports, parsed.references.clone()));
    }
    state.report.files_synced += 1;
    state.report.artifacts_extracted += 1;
}

fn sync_llms_txt_file(state: &mut SyncState<'_>, rel_path: &str, raw: &str, hash: u64) {
    let parsed = parse_llms_txt(raw);
    let mut body = format!("# {}\n\n{}\n\n", parsed.title, parsed.summary);
    let mut link_targets = Vec::new();
    for lk in &parsed.links {
        let _ = writeln!(
            body,
            "- [{}] **{}** (`{}`): {}",
            lk.section, lk.title, lk.target, lk.description
        );
        link_targets.push(lk.target.clone());
    }
    let digest = format!(
        "llms.txt index `{}` ({} links): {}",
        parsed.title,
        parsed.links.len(),
        parsed.summary
    );
    let draft = NodeDraft::new(NodeKind::WikiPage, parsed.title.clone(), body, state.now)
        .with_digest(digest)
        .with_tags(["llms-txt", "docs", "index"])
        .with_trust(SourceTrust::HumanSpec, 0.94)
        .with_source_loc(format!("{rel_path}:1"));

    let id = upsert_synced_node(
        state.store,
        state.manifest,
        rel_path,
        draft,
        SourceTrust::HumanSpec,
        state.now,
    );
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, id));
    register_path_keys(&mut state.title_or_path_index, rel_path, id);
    if !link_targets.is_empty() {
        state
            .pending_links
            .push((id, EdgeKind::WikiLink, link_targets));
    }
    state.report.llms_txt_links_extracted += parsed.links.len();
    state.report.files_synced += 1;
}

fn sync_openapi_file(
    state: &mut SyncState<'_>,
    rel_path: &str,
    parsed: &crate::ingest::examples::ParsedOpenApi,
    hash: u64,
) {
    let mut body = format!(
        "OpenAPI Specification `{}` v{} (`{rel_path}`)\n\n## Endpoints ({})\n",
        parsed.title,
        parsed.version,
        parsed.endpoints.len()
    );
    for ep in &parsed.endpoints {
        let _ = writeln!(body, "- `{} {}` — {}", ep.method, ep.path, ep.summary);
    }
    if !parsed.schemas.is_empty() {
        let _ = writeln!(body, "\n## Schemas\n- {}", parsed.schemas.join(", "));
    }
    let spec_draft = NodeDraft::new(
        NodeKind::Entity,
        format!("OpenAPI {}", parsed.title),
        body,
        state.now,
    )
    .with_digest(format!(
        "OpenAPI `{}` v{} ({} endpoints, {} schemas)",
        parsed.title,
        parsed.version,
        parsed.endpoints.len(),
        parsed.schemas.len()
    ))
    .with_tags(["openapi-spec", "api"])
    .with_trust(SourceTrust::HumanSpec, 0.96)
    .with_source_loc(format!("{rel_path}:1"));

    let spec_id = upsert_synced_node(
        state.store,
        state.manifest,
        rel_path,
        spec_draft,
        SourceTrust::HumanSpec,
        state.now,
    );
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, spec_id));
    register_path_keys(&mut state.title_or_path_index, rel_path, spec_id);

    for ep in &parsed.endpoints {
        let ep_name = format!("{} {}", ep.method, ep.path);
        let ep_body = format!(
            "OpenAPI endpoint `{ep_name}` defined in `{rel_path}`.\nSummary: {}\nParameters: {}",
            ep.summary,
            if ep.parameters.is_empty() {
                "none".to_string()
            } else {
                ep.parameters.join(", ")
            }
        );
        let ep_id = state.store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Entity,
                format!("Boundary [http] {ep_name}"),
                ep_body,
                state.now,
            )
            .with_digest(format!("HTTP {ep_name} — {}", ep.summary))
            .with_tags(["boundary", "http", "openapi"])
            .with_trust(SourceTrust::HumanSpec, 0.96)
            .with_source_loc(format!("{rel_path}:1")),
        );
        if state
            .store
            .add_hyperedge(
                EdgeKind::CodeDefines,
                format!("exposes:{ep_name}"),
                vec![
                    Participant::new(spec_id, ParticipantRole::Subject),
                    Participant::new(ep_id, ParticipantRole::Object),
                ],
                1.05,
                Opinion::from_source(SourceTrust::HumanSpec, 0.96),
                BiTemporal::at(state.now),
            )
            .is_ok()
        {
            state.report.edges_wired += 1;
        }
        state.report.openapi_endpoints_extracted += 1;
        state.report.boundaries_extracted += 1;
    }

    for schema in &parsed.schemas {
        let s_id = state.store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Entity,
                schema.clone(),
                format!("OpenAPI schema model `{schema}` declared in `{rel_path}`."),
                state.now,
            )
            .with_digest(format!("OpenAPI schema `{schema}` (`{rel_path}`)"))
            .with_tags(["openapi", "schema", "code"])
            .with_trust(SourceTrust::HumanSpec, 0.94)
            .with_source_loc(format!("{rel_path}:1")),
        );
        state
            .symbol_index
            .entry(schema.to_ascii_lowercase())
            .or_insert(s_id);
        let _ = state.store.add_hyperedge(
            EdgeKind::CodeDefines,
            format!("defines_schema:{schema}"),
            vec![
                Participant::new(spec_id, ParticipantRole::Subject),
                Participant::new(s_id, ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(state.now),
        );
    }

    state.report.files_synced += 1;
}

fn sync_ipynb_file(
    state: &mut SyncState<'_>,
    rel_path: &str,
    parsed: &crate::ingest::examples::ParsedNotebook,
    hash: u64,
) {
    let mut body = format!("# {}\n\n", parsed.title);
    if !parsed.markdown_body.is_empty() {
        body.push_str(&parsed.markdown_body);
        body.push_str("\n\n");
    }
    if !parsed.code_body.is_empty() {
        let _ = writeln!(
            body,
            "## Code Cells\n\n```python\n{}\n```",
            parsed.code_body
        );
    }
    let draft = NodeDraft::new(
        NodeKind::WikiPage,
        format!("Notebook {}", parsed.title),
        body,
        state.now,
    )
    .with_digest(format!(
        "Jupyter notebook `{}` ({} cells, {} symbols) at `{rel_path}`",
        parsed.title,
        parsed.cell_count,
        parsed.code_symbols.len()
    ))
    .with_tags(["notebook", "python", "ipynb"])
    .with_trust(SourceTrust::CuratedWiki, 0.90)
    .with_source_loc(format!("{rel_path}:1"));

    let nb_id = upsert_synced_node(
        state.store,
        state.manifest,
        rel_path,
        draft,
        SourceTrust::CuratedWiki,
        state.now,
    );
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, nb_id));
    register_path_keys(&mut state.title_or_path_index, rel_path, nb_id);

    for sym in &parsed.code_symbols {
        let s_id = state.store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Entity,
                sym.clone(),
                format!("Python symbol `{sym}` defined in Jupyter notebook `{rel_path}`."),
                state.now,
            )
            .with_digest(format!("notebook symbol `{sym}` at `{rel_path}`"))
            .with_tags(["python", "notebook", "code"])
            .with_trust(SourceTrust::CuratedWiki, 0.90)
            .with_source_loc(format!("{rel_path}:1")),
        );
        state
            .symbol_index
            .entry(sym.to_ascii_lowercase())
            .or_insert(s_id);
        let _ = state.store.add_hyperedge(
            EdgeKind::CodeDefines,
            format!("notebook_defines:{sym}"),
            vec![
                Participant::new(nb_id, ParticipantRole::Subject),
                Participant::new(s_id, ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(state.now),
        );
        state.report.symbols_extracted += 1;
    }

    state.report.notebooks_extracted += 1;
    state.report.files_synced += 1;
}

fn upsert_synced_node(
    store: &mut HypergraphStore,
    manifest: &SyncManifest,
    rel_path: &str,
    draft: NodeDraft,
    trust: SourceTrust,
    now: Timestamp,
) -> NodeId {
    upsert_synced_node_preserving(
        store,
        manifest,
        rel_path,
        draft,
        trust,
        now,
        &std::collections::BTreeSet::new(),
    )
}

fn upsert_synced_node_preserving(
    store: &mut HypergraphStore,
    manifest: &SyncManifest,
    rel_path: &str,
    mut draft: NodeDraft,
    trust: SourceTrust,
    now: Timestamp,
    preserved_children: &std::collections::BTreeSet<NodeId>,
) -> NodeId {
    if let Some(&(_, old_id)) = manifest.entries.get(rel_path)
        && let Some(existing) = store.node(old_id).cloned()
    {
        draft.tx_time = now;
        let new_id = store.insert_raw_node(draft);
        if let Some(new_node) = store.node_mut(new_id) {
            new_node.bandit = existing.bandit;
            new_node.actr = existing.actr;
            new_node.actr.record_access(now);
            new_node.version = existing.version.saturating_add(1);
        }
        if let Some(old_node) = store.node_mut(old_id) {
            old_node.status = NodeStatus::Superseded;
            old_node.temporal.close_valid(now);
        }
        // Supersede previous `CodeDefines` symbol nodes owned by `old_id` EXCEPT unchanged
        // memo-preserved symbols (`CocoIndex` chunk/function memoization)!
        let old_symbols: Vec<NodeId> = store
            .incident_edges(old_id)
            .iter()
            .filter_map(|&eid| store.edge(eid))
            .filter(|e| e.kind == EdgeKind::CodeDefines)
            .flat_map(|e| e.participants.iter())
            .filter(|p| {
                p.role == ParticipantRole::Object
                    && p.node != old_id
                    && !preserved_children.contains(&p.node)
            })
            .map(|p| p.node)
            .collect();
        for sym_id in old_symbols {
            if let Some(sym_node) = store.node_mut(sym_id) {
                sym_node.status = NodeStatus::Superseded;
                sym_node.temporal.close_valid(now);
            }
        }
        let _ = store.add_hyperedge(
            EdgeKind::Supersedes,
            format!("sync_update:{rel_path}"),
            vec![
                Participant::new(old_id, ParticipantRole::Older),
                Participant::new(new_id, ParticipantRole::Newer),
            ],
            1.0,
            Opinion::from_source(trust, 0.92),
            BiTemporal::at(now),
        );
        new_id
    } else {
        store.insert_raw_node(draft)
    }
}

pub(crate) fn collect_repo_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if IGNORED_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            collect_repo_files(root, &path, out)?;
        } else {
            let is_md = path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
            let is_mkd = is_markitdown_file(&path);
            let max_bytes = if is_mkd {
                MAX_MARKITDOWN_BYTES
            } else {
                MAX_INDEXABLE_BYTES
            };
            if (is_md
                || is_mkd
                || is_llms_txt_file(&path)
                || is_openapi_file(&path)
                || is_ipynb_file(&path)
                || is_supported_code_file(&path)
                || is_sql_file(&path)
                || is_artifact_file(&path))
                && fs::metadata(&path).is_ok_and(|m| m.len() <= max_bytes)
            {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push((rel, path));
            }
        }
    }
    Ok(())
}

fn register_path_keys(index: &mut BTreeMap<String, NodeId>, rel: &str, id: NodeId) {
    let lower = rel.to_ascii_lowercase();
    index.insert(lower.clone(), id);
    if let Some(fname) = Path::new(&lower).file_name().and_then(|s| s.to_str()) {
        index.entry(fname.to_string()).or_insert(id);
    }
    if let Some(stem) = Path::new(&lower).file_stem().and_then(|s| s.to_str()) {
        index.entry(stem.to_string()).or_insert(id);
    }
}

enum PreparedFileWork {
    Unreadable,
    Skipped,
    Markdown {
        rel_path: String,
        raw: String,
        hash: u64,
    },
    LlmsTxt {
        rel_path: String,
        raw: String,
        hash: u64,
    },
    OpenApi {
        rel_path: String,
        parsed: crate::ingest::examples::ParsedOpenApi,
        hash: u64,
    },
    Ipynb {
        rel_path: String,
        parsed: crate::ingest::examples::ParsedNotebook,
        hash: u64,
    },
    Sql {
        rel_path: String,
        raw: String,
        hash: u64,
    },
    Artifact {
        rel_path: String,
        parsed: crate::ingest::artifacts::ParsedArtifact,
        hash: u64,
    },
    Code {
        rel_path: String,
        raw: String,
        parsed: crate::ingest::code_parser::ParsedCodeFile,
        boundaries: Vec<crate::ingest::boundaries::BoundaryInterface>,
        examples: Vec<crate::ingest::examples::TestExample>,
        hash: u64,
    },
    ConvertedDoc {
        rel_path: String,
        converted: DocumentConverterResult,
        hash: u64,
    },
}

fn parse_one_file(
    rel_path: &str,
    abs_path: &Path,
    existing_hashes: &BTreeMap<String, u64>,
) -> PreparedFileWork {
    let path_ref = Path::new(rel_path);
    if is_markitdown_file(path_ref) {
        let Ok(bytes) = fs::read(abs_path) else {
            return PreparedFileWork::Unreadable;
        };
        let hash = fnv1a_64(&bytes);
        if existing_hashes.get(rel_path).copied() == Some(hash) {
            return PreparedFileWork::Skipped;
        }
        let converter = MarkItDown::new();
        let mut info = StreamInfo::from_path(path_ref);
        info.local_path = Some(rel_path.to_string());
        return match converter.convert_bytes(&bytes, &info) {
            Ok(converted) => PreparedFileWork::ConvertedDoc {
                rel_path: rel_path.to_string(),
                converted,
                hash,
            },
            Err(_) => PreparedFileWork::Unreadable,
        };
    }

    let Ok(raw) = fs::read_to_string(abs_path) else {
        return PreparedFileWork::Unreadable;
    };
    let hash = fnv1a_64(raw.as_bytes());
    if existing_hashes.get(rel_path).copied() == Some(hash) {
        return PreparedFileWork::Skipped;
    }

    let is_markdown = path_ref
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));

    if is_markdown {
        PreparedFileWork::Markdown {
            rel_path: rel_path.to_string(),
            raw,
            hash,
        }
    } else if is_llms_txt_file(path_ref) {
        PreparedFileWork::LlmsTxt {
            rel_path: rel_path.to_string(),
            raw,
            hash,
        }
    } else if is_openapi_file(path_ref) {
        if let Some(parsed) = parse_openapi_spec(rel_path, &raw) {
            PreparedFileWork::OpenApi {
                rel_path: rel_path.to_string(),
                parsed,
                hash,
            }
        } else {
            PreparedFileWork::Unreadable
        }
    } else if is_ipynb_file(path_ref) {
        if let Some(parsed) = parse_ipynb(rel_path, &raw) {
            PreparedFileWork::Ipynb {
                rel_path: rel_path.to_string(),
                parsed,
                hash,
            }
        } else {
            PreparedFileWork::Unreadable
        }
    } else if is_sql_file(path_ref) {
        PreparedFileWork::Sql {
            rel_path: rel_path.to_string(),
            raw,
            hash,
        }
    } else if let Some(parsed) = parse_artifact_file(rel_path, &raw) {
        PreparedFileWork::Artifact {
            rel_path: rel_path.to_string(),
            parsed,
            hash,
        }
    } else if let Some(parsed) = parse_code_file(rel_path, &raw) {
        let boundaries = extract_boundaries(rel_path, &raw);
        let examples = extract_test_examples(rel_path, parsed.language, &raw);
        PreparedFileWork::Code {
            rel_path: rel_path.to_string(),
            raw,
            parsed,
            boundaries,
            examples,
            hash,
        }
    } else {
        PreparedFileWork::Unreadable
    }
}

/// Reads, hashes, and parses all candidate files using pure-`std` `std::thread::scope` workers,
/// returning results in the **exact input order** for 100% deterministic store ingestion.
fn parse_files_parallel(
    files: &[(String, PathBuf)],
    existing_hashes: &BTreeMap<String, u64>,
) -> Vec<PreparedFileWork> {
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 8);
    if workers <= 1 || files.len() < 16 {
        return files
            .iter()
            .map(|(rel, abs)| parse_one_file(rel, abs, existing_hashes))
            .collect();
    }

    let chunk_size = files.len().div_ceil(workers);
    let chunks: Vec<&[(String, PathBuf)]> = files.chunks(chunk_size).collect();
    let chunk_outputs: Vec<Vec<PreparedFileWork>> = std::thread::scope(|s| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .map(|(rel, abs)| parse_one_file(rel, abs, existing_hashes))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut out = Vec::with_capacity(files.len());
    for batch in chunk_outputs {
        out.extend(batch);
    }
    out
}

fn compact_symbol_summary(
    sym: &crate::ingest::code_parser::CodeSymbol,
    max_chars: usize,
) -> String {
    if sym.body.is_empty() {
        return String::new();
    }
    let flat: String = sym
        .body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != "// ...")
        .collect::<Vec<_>>()
        .join(" ");
    let mut out = String::new();
    for (i, ch) in flat.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

fn sync_converted_doc_file(
    state: &mut SyncState<'_>,
    rel_path: &str,
    converted: &DocumentConverterResult,
    hash: u64,
) {
    let mut tags = vec!["converted-doc".to_string(), converted.format.clone()];
    tags.sort();
    tags.dedup();

    let mut extra = converted.metadata.clone();
    extra.insert("format".to_string(), converted.format.clone());

    let digest: String = converted
        .markdown
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
        .take(3)
        .collect::<Vec<_>>()
        .join(" ");
    let digest_preview: String = digest.chars().take(240).collect();

    if let Some(&(_, existing_id)) = state.manifest.entries.get(rel_path)
        && let Some(node) = state.store.node_mut(existing_id)
    {
        node.title.clone_from(&converted.title);
        node.tags = tags;
        node.source_loc = Some(rel_path.to_string());
        node.extra_frontmatter = extra;
        node.content = crate::model::TierContent::new(
            NodeKind::WikiPage,
            &converted.title,
            &node.tags,
            digest_preview,
            converted.markdown.clone(),
        );
        node.status = NodeStatus::Active;
        state
            .manifest
            .entries
            .insert(rel_path.to_string(), (hash, existing_id));
        state.report.files_synced += 1;
        state.report.documents_converted += 1;
        register_path_keys(&mut state.title_or_path_index, rel_path, existing_id);
        return;
    }

    let draft = NodeDraft::new(
        NodeKind::WikiPage,
        converted.title.clone(),
        converted.markdown.clone(),
        state.now,
    )
    .with_digest(digest_preview)
    .with_tags(tags)
    .with_source_loc(rel_path)
    .with_extra_frontmatter(extra)
    .with_trust(SourceTrust::CuratedWiki, 0.90);

    let nid = state.store.insert_raw_node(draft);
    state
        .manifest
        .entries
        .insert(rel_path.to_string(), (hash, nid));
    state.report.files_synced += 1;
    state.report.documents_converted += 1;
    register_path_keys(&mut state.title_or_path_index, rel_path, nid);
}

pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
