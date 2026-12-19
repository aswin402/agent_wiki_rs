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
use crate::ingest::markdown_parser::parse_markdown_doc;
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

/// Skip oversized generated/minified files (> 256 KB).
const MAX_INDEXABLE_BYTES: u64 = 256 * 1024;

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
    /// Unchanged files skipped via content hash.
    pub files_skipped: usize,
    /// Inline structured claims extracted and retained via AGM.
    pub claims_extracted: usize,
    /// Cross-file `WikiLink`, `SkillRequires`, `CodeImports`, and `CodeDefines` edges wired.
    pub edges_wired: usize,
    /// Unresolved dangling links recorded for structural linting.
    pub unresolved_links_recorded: usize,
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
        report: SyncReport {
            files_scanned: files.len(),
            ..SyncReport::default()
        },
    };

    for (rel_path, abs_path) in files {
        let Ok(raw) = fs::read_to_string(&abs_path) else {
            continue;
        };
        let hash = fnv1a_64(raw.as_bytes());
        if let Some(&(prev_hash, existing_id)) = state.manifest.entries.get(&rel_path)
            && prev_hash == hash
            && state.store.node(existing_id).is_some()
        {
            state.report.files_skipped += 1;
            continue;
        }

        let is_markdown = Path::new(&rel_path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));

        if is_markdown {
            sync_markdown_file(&mut state, &rel_path, &raw, hash);
        } else if is_sql_file(Path::new(&rel_path)) {
            sync_sql_file(&mut state, &rel_path, &raw, hash);
        } else if let Some(parsed_art) = parse_artifact_file(&rel_path, &raw) {
            sync_artifact_file(&mut state, &rel_path, &parsed_art, hash);
        } else if let Some(parsed_code) = parse_code_file(&rel_path, &raw) {
            sync_code_file(&mut state, &rel_path, &raw, &parsed_code, hash);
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

    if state.report.files_synced > 0 {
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
    let draft = NodeDraft::new(parsed.kind, parsed.title.clone(), parsed.body, state.now)
        .with_digest(parsed.digest)
        .with_tags(parsed.tags)
        .with_triggers(parsed.triggers)
        .with_trust(parsed.trust, 0.92)
        .with_workflow_steps(parsed.steps)
        .with_source_loc(rel_path);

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

fn sync_code_file(
    state: &mut SyncState<'_>,
    rel_path: &str,
    raw: &str,
    parsed: &crate::ingest::code_parser::ParsedCodeFile,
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
            let _ = writeln!(
                body,
                "- `{}` `{}` ({rel_path}:{})",
                sym.kind, sym.name, sym.line
            );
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

    let mod_id = upsert_synced_node(
        state.store,
        state.manifest,
        rel_path,
        draft,
        SourceTrust::VerifiedTest,
        state.now,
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

    // Materialize grounded public symbols (`file:line`) linked via `CodeDefines` hyperedges.
    for sym in parsed.symbols.iter().take(12) {
        let loc = format!("{rel_path}:{}", sym.line);
        let sym_body = if sym.doc.is_empty() {
            format!(
                "`{}` defined at `{loc}`:\n```text\n{}\n```",
                sym.name, sym.signature
            )
        } else {
            format!(
                "{}\n\nDefined at `{loc}`:\n```text\n{}\n```",
                sym.doc, sym.signature
            )
        };
        let sym_digest = format!(
            "{} `{}` at `{loc}`{}",
            sym.kind,
            sym.name,
            if sym.doc.is_empty() {
                String::new()
            } else {
                format!(" — {}", sym.doc)
            }
        );
        let sym_id = state.store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, sym.name.clone(), sym_body, state.now)
                .with_digest(sym_digest)
                .with_tags(tags.clone())
                .with_trust(SourceTrust::VerifiedTest, 0.96)
                .with_source_loc(loc),
        );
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
    for boundary in extract_boundaries(rel_path, raw) {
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
        state.report.boundaries_extracted += 1;
    }

    if !parsed.imports.is_empty() {
        state
            .pending_links
            .push((mod_id, EdgeKind::CodeImports, parsed.imports.clone()));
    }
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

fn upsert_synced_node(
    store: &mut HypergraphStore,
    manifest: &SyncManifest,
    rel_path: &str,
    mut draft: NodeDraft,
    trust: SourceTrust,
    now: Timestamp,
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
        // Supersede previous `CodeDefines` symbol nodes owned by `old_id` so edited source files
        // never leave behind phantom duplicate symbol definitions!
        let old_symbols: Vec<NodeId> = store
            .incident_edges(old_id)
            .iter()
            .filter_map(|&eid| store.edge(eid))
            .filter(|e| e.kind == EdgeKind::CodeDefines)
            .flat_map(|e| e.participants.iter())
            .filter(|p| p.role == ParticipantRole::Object && p.node != old_id)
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

fn collect_repo_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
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
            if (is_md
                || is_supported_code_file(&path)
                || is_sql_file(&path)
                || is_artifact_file(&path))
                && fs::metadata(&path).is_ok_and(|m| m.len() <= MAX_INDEXABLE_BYTES)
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

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
