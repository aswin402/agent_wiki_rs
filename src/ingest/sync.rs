//! Incremental workspace & repository Markdown/`SKILL.md`/`AGENTS.md` synchronizer.
//!
//! Tracks content hashes per relative file path so repeated syncs skip unchanged files in
//! microseconds, while preserving learned bandit posteriors and wiring cross-file `[[wikilinks]]`,
//! Markdown relative links, and `SkillRequires` hyperedges automatically.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::graph::{HypergraphStore, retain_node};
use crate::ingest::markdown_parser::parse_markdown_doc;
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, Opinion, Participant, ParticipantRole,
    Timestamp,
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
];

/// Persistent manifest mapping relative file paths to `(content_hash, NodeId)` for incremental sync.
#[derive(Debug, Clone, Default)]
pub struct SyncManifest {
    /// `relative_path -> (fnv1a_content_hash, node_id)`
    pub entries: BTreeMap<String, (u64, NodeId)>,
}

/// Summary returned by [`sync_directory`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncReport {
    /// Total Markdown files scanned.
    pub files_scanned: usize,
    /// Files newly ingested or updated due to content change.
    pub files_synced: usize,
    /// Unchanged files skipped via content hash.
    pub files_skipped: usize,
    /// Inline structured claims extracted and retained via AGM.
    pub claims_extracted: usize,
    /// Cross-file `WikiLink` and `SkillRequires` hyperedges wired.
    pub edges_wired: usize,
}

/// Incrementally ingests all `.md` files (`AGENTS.md`, `CLAUDE.md`, `SKILL.md`, `wiki/`, `docs/`, `workflows/`)
/// from `root` into `store`, resolving cross-file links into typed hyperedges.
pub fn sync_directory(
    store: &mut HypergraphStore,
    manifest: &mut SyncManifest,
    root: impl AsRef<Path>,
    now: Timestamp,
) -> Result<SyncReport> {
    let root = root.as_ref();
    let mut md_files = Vec::new();
    collect_markdown_files(root, root, &mut md_files)?;
    md_files.sort();

    let mut report = SyncReport {
        files_scanned: md_files.len(),
        ..SyncReport::default()
    };

    let mut pending_links: Vec<(NodeId, EdgeKind, Vec<String>)> = Vec::new();
    let mut title_or_path_index: BTreeMap<String, NodeId> = BTreeMap::new();

    // Pre-populate resolution index from existing nodes.
    for node in store.nodes() {
        title_or_path_index.insert(node.title.to_ascii_lowercase(), node.id);
    }
    for (rel, &(_, nid)) in &manifest.entries {
        register_path_keys(&mut title_or_path_index, rel, nid);
    }

    for (rel_path, abs_path) in md_files {
        let Ok(raw) = fs::read_to_string(&abs_path) else {
            continue;
        };
        let hash = fnv1a_64(raw.as_bytes());
        if let Some(&(prev_hash, existing_id)) = manifest.entries.get(&rel_path)
            && prev_hash == hash
            && store.node(existing_id).is_some()
        {
            report.files_skipped += 1;
            continue;
        }

        let parsed = parse_markdown_doc(&PathBuf::from(&rel_path), &raw);
        let mut draft = NodeDraft::new(parsed.kind, parsed.title.clone(), parsed.body, now)
            .with_digest(parsed.digest)
            .with_tags(parsed.tags)
            .with_triggers(parsed.triggers)
            .with_trust(parsed.trust, 0.92)
            .with_workflow_steps(parsed.steps);

        // Preserve prior learned bandit & ACT-R traces if updating an already-synced node!
        let node_id = if let Some(&(_, old_id)) = manifest.entries.get(&rel_path)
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
                old_node.status = crate::model::NodeStatus::Superseded;
                old_node.temporal.close_valid(now);
            }
            let _ = store.add_hyperedge(
                EdgeKind::Supersedes,
                format!("sync_update:{rel_path}"),
                vec![
                    Participant::new(old_id, ParticipantRole::Older),
                    Participant::new(new_id, ParticipantRole::Newer),
                ],
                1.0,
                Opinion::from_source(parsed.trust, 0.92),
                BiTemporal::at(now),
            );
            new_id
        } else {
            store.insert_raw_node(draft)
        };

        manifest.entries.insert(rel_path.clone(), (hash, node_id));
        title_or_path_index.insert(parsed.title.to_ascii_lowercase(), node_id);
        register_path_keys(&mut title_or_path_index, &rel_path, node_id);

        // Retain extracted inline claims via AGM belief revision and ground them with `Evidence` hyperedges.
        for (sentence, claim) in parsed.inline_claims {
            let fact_draft = NodeDraft::new(
                NodeKind::Fact,
                format!("{} {}", claim.subject, claim.predicate),
                sentence,
                now,
            )
            .with_tags([claim.subject.clone(), claim.predicate.clone()])
            .with_trust(parsed.trust, 0.92)
            .with_claim(claim);
            if let Ok(out) = retain_node(store, fact_draft) {
                report.claims_extracted += 1;
                let _ = store.add_hyperedge(
                    EdgeKind::Evidence,
                    format!("extracted_from:{rel_path}"),
                    vec![
                        Participant::new(out.node_id, ParticipantRole::Subject),
                        Participant::new(node_id, ParticipantRole::Source),
                    ],
                    1.0,
                    Opinion::from_source(parsed.trust, 0.92),
                    BiTemporal::at(now),
                );
                report.edges_wired += 1;
            }
        }

        if !parsed.links.is_empty() {
            pending_links.push((node_id, EdgeKind::WikiLink, parsed.links));
        }
        if !parsed.requires.is_empty() {
            pending_links.push((node_id, EdgeKind::SkillRequires, parsed.requires));
        }
        report.files_synced += 1;
    }

    // Pass 2: resolve cross-file `[[wikilinks]]`, relative links, and `SkillRequires`.
    for (src_id, edge_kind, targets) in pending_links {
        for raw_target in targets {
            let key = raw_target.trim().to_ascii_lowercase();
            let stem_key = Path::new(&key)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&key)
                .to_string();
            let dst = title_or_path_index
                .get(&key)
                .or_else(|| title_or_path_index.get(&stem_key))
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
                if store
                    .add_hyperedge(
                        edge_kind,
                        format!("link:{raw_target}"),
                        vec![
                            Participant::new(src_id, r_src),
                            Participant::new(dst_id, r_dst),
                        ],
                        1.15,
                        Opinion::default(),
                        BiTemporal::at(now),
                    )
                    .is_ok()
                {
                    report.edges_wired += 1;
                }
            }
        }
    }

    Ok(report)
}

fn collect_markdown_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if IGNORED_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            collect_markdown_files(root, &path, out)?;
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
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
