//! Pure-`std` real-time filesystem polling watcher (`agent-wiki watch`).
//!
//! Tracks workspace additions, edits, and deletions across all indexable repository
//! files (Markdown, 8-language source code, SQL, CI/Docker/Makefile artifacts, `OpenAPI`,
//! `.ipynb`, `llms.txt`) using metadata fast-path stat caching + deterministic FNV-1a
//! content fingerprints.
//!
//! On every detected change tick:
//! 1. Archives deleted file nodes (and any `CodeDefines` child symbols) cleanly.
//! 2. Runs incremental [`AgentWiki::sync_dir`].
//! 3. Optionally audits newly added/modified files with `AgentShield`.
//! 4. Optionally runs Three-Stream Doc-vs-Code `DriftDetector` and `DOX` compliance checks.
//! 5. Records an operation log entry and atomically persists the updated snapshot.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::AgentWiki;
use crate::error::Result;
use crate::evolve::{DriftConfig, SecurityFinding, scan_text_security};
use crate::ingest::SyncManifest;
use crate::ingest::merkle::{MerkleFileLeaf, MerkleTree};
use crate::ingest::sync::{collect_repo_files, fnv1a_64};
use crate::io::dox::verify_dox_compliance;
use crate::io::wal::compact_wal_to_snapshot;
use crate::model::{EdgeKind, NodeId, NodeStatus, ParticipantRole, Timestamp};

/// Deterministic file metadata + content fingerprint for fast change detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileFingerprint {
    /// File length in bytes (`0` when seeded solely from [`SyncManifest`]).
    pub len: u64,
    /// Last modification timestamp seconds since Unix epoch (`0` when seeded from manifest).
    pub modified_secs: u64,
    /// Sub-second nanoseconds component of modification timestamp.
    pub modified_nanos: u32,
    /// 64-bit FNV-1a content hash.
    pub content_hash: u64,
}

/// Persistent watcher state carried across polling ticks.
#[derive(Debug, Clone, Default)]
pub struct WatchState {
    /// Last known fingerprint map (`relative_path -> FileFingerprint`).
    pub fingerprints: BTreeMap<String, FileFingerprint>,
    /// Bottom-up Merkle directory hash tree for $O(1)$ clean root short-circuiting & subtree pruning.
    pub merkle_tree: MerkleTree,
    /// Number of polling ticks completed so far.
    pub ticks_completed: u64,
}

impl WatchState {
    /// Captures the current on-disk fingerprint baseline of `root`.
    pub fn capture(root: impl AsRef<Path>) -> Result<Self> {
        let fingerprints = scan_directory_fingerprints(root, None)?;
        let merkle_tree = merkle_from_fingerprints(&fingerprints);
        Ok(Self {
            fingerprints,
            merkle_tree,
            ticks_completed: 0,
        })
    }

    /// Seeds watcher state from an existing [`SyncManifest`] so the very first tick detects
    /// files added, edited, or removed since the last persisted `sync`.
    #[must_use]
    pub fn from_manifest(manifest: &SyncManifest) -> Self {
        let mut fingerprints = BTreeMap::new();
        for (rel, &(hash, _)) in &manifest.entries {
            fingerprints.insert(
                rel.clone(),
                FileFingerprint {
                    len: 0,
                    modified_secs: 0,
                    modified_nanos: 0,
                    content_hash: hash,
                },
            );
        }
        let merkle_tree = merkle_from_fingerprints(&fingerprints);
        Self {
            fingerprints,
            merkle_tree,
            ticks_completed: 0,
        }
    }
}

/// Configuration for [`watch_once`] and [`watch_loop`].
#[derive(Debug, Clone)]
pub struct WatchConfig {
    /// Polling interval in milliseconds between loop ticks (default `1500`).
    pub interval_ms: u64,
    /// Optional cap on total polling ticks (`None` = run continuously; `Some(1)` = `--once`).
    pub max_ticks: Option<u64>,
    /// Scan newly added/modified files with `AgentShield` on every changed tick.
    pub run_shield: bool,
    /// Run Three-Stream Doc-vs-Code `DriftDetector` after syncing changes.
    pub run_drift: bool,
    /// Run `DOX` post-edit compliance check (`AGENTS.md` contracts) on changed files.
    pub run_dox_verify: bool,
    /// Optional snapshot path to persist atomically whenever changes are synced.
    pub persist_snapshot_path: Option<PathBuf>,
}

impl Default for WatchConfig {
    fn default() -> Self {
        Self {
            interval_ms: 1_500,
            max_ticks: None,
            run_shield: true,
            run_drift: true,
            run_dox_verify: false,
            persist_snapshot_path: None,
        }
    }
}

/// Set of relative workspace file paths that changed between two polling ticks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WatchDelta {
    /// Newly created files.
    pub added: Vec<String>,
    /// Existing files whose content hash changed.
    pub modified: Vec<String>,
    /// Previously indexed files deleted from disk.
    pub removed: Vec<String>,
}

impl WatchDelta {
    /// Returns `true` when no additions, edits, or deletions occurred.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.removed.is_empty()
    }

    /// Total number of added, modified, and removed files.
    #[must_use]
    pub fn total_changes(&self) -> usize {
        self.added.len() + self.modified.len() + self.removed.len()
    }

    /// Returns all changed relative paths (`added` + `modified` + `removed`) in deterministic order.
    #[must_use]
    pub fn changed_paths(&self) -> Vec<String> {
        let mut all = Vec::with_capacity(self.total_changes());
        all.extend(self.added.iter().cloned());
        all.extend(self.modified.iter().cloned());
        all.extend(self.removed.iter().cloned());
        all.sort();
        all.dedup();
        all
    }
}

/// Detailed result of a single watcher polling tick ([`watch_once`]).
#[derive(Debug, Clone)]
pub struct WatchTickReport {
    /// 1-indexed tick sequence number.
    pub tick: u64,
    /// Timestamp when the tick executed.
    pub timestamp: Timestamp,
    /// Detected file additions, edits, and deletions.
    pub delta: WatchDelta,
    /// Number of deleted file nodes archived from the hypergraph.
    pub removed_nodes_archived: usize,
    /// Files newly synced on this tick (`0` when unchanged).
    pub files_synced: usize,
    /// Grounded code symbols extracted on this tick.
    pub symbols_extracted: usize,
    /// `AgentShield` findings triggered by newly added or edited files.
    pub shield_alerts: Vec<SecurityFinding>,
    /// Total Doc-vs-Code drift findings after sync (when `run_drift` enabled).
    pub drift_findings_count: usize,
    /// Total `DOX` compliance violations for changed files (when `run_dox_verify` enabled).
    pub dox_violations_count: usize,
    /// Whether the snapshot was persisted to disk on this tick.
    pub snapshot_saved: bool,
    /// Deterministic bottom-up Merkle root hash of the workspace after this tick.
    pub merkle_root_hash: u64,
    /// Number of unchanged directory subtrees skipped via Merkle pruning on this tick.
    pub unchanged_dirs_skipped: usize,
    /// Wall-clock duration of this tick in milliseconds.
    pub elapsed_ms: f64,
}

impl WatchTickReport {
    /// Renders a concise human-readable status summary for terminal or MCP output.
    #[must_use]
    pub fn to_summary_line(&self) -> String {
        if self.delta.is_empty() {
            return format!(
                "[watch tick #{}] clean (0 changes, {:.2} ms)",
                self.tick, self.elapsed_ms
            );
        }
        let mut out = String::new();
        let _ = write!(
            out,
            "[watch tick #{}] +{} ~{} -{} | synced={} symbols={} archived={} | shield_alerts={} drift={} dox_violations={} saved={} ({:.2} ms)",
            self.tick,
            self.delta.added.len(),
            self.delta.modified.len(),
            self.delta.removed.len(),
            self.files_synced,
            self.symbols_extracted,
            self.removed_nodes_archived,
            self.shield_alerts.len(),
            self.drift_findings_count,
            self.dox_violations_count,
            self.snapshot_saved,
            self.elapsed_ms
        );
        out
    }
}

/// Aggregate summary returned when a bounded [`watch_loop`] finishes.
#[derive(Debug, Clone, Default)]
pub struct WatchSessionReport {
    /// Total polling ticks executed.
    pub ticks_executed: u64,
    /// Number of ticks where at least one file changed.
    pub ticks_with_changes: u64,
    /// Cumulative files synced across all ticks.
    pub total_files_synced: usize,
    /// Cumulative `AgentShield` alerts emitted across changed files.
    pub total_shield_alerts: usize,
    /// Drift findings observed on the most recent changed tick.
    pub last_drift_count: usize,
    /// `DOX` violations observed on the most recent changed tick.
    pub last_dox_violations: usize,
    /// Per-tick detail reports.
    pub ticks: Vec<WatchTickReport>,
}

/// Scans `root` for all indexable files and computes deterministic [`FileFingerprint`]s.
///
/// When `prev` is provided, files whose `(len, modified_secs, modified_nanos)` match a non-zero
/// cached entry skip re-reading bytes, keeping steady-state polling sub-millisecond.
pub fn scan_directory_fingerprints(
    root: impl AsRef<Path>,
    prev: Option<&BTreeMap<String, FileFingerprint>>,
) -> Result<BTreeMap<String, FileFingerprint>> {
    let root = root.as_ref();
    let mut files = Vec::new();
    collect_repo_files(root, root, &mut files)?;
    files.sort();

    let mut out = BTreeMap::new();
    for (rel, abs) in files {
        let Ok(meta) = fs::metadata(&abs) else {
            continue;
        };
        let len = meta.len();
        let (modified_secs, modified_nanos) = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()));

        if let Some(prev_map) = prev
            && let Some(cached) = prev_map.get(&rel)
            && cached.modified_secs > 0
            && cached.len == len
            && cached.modified_secs == modified_secs
            && cached.modified_nanos == modified_nanos
        {
            out.insert(rel, *cached);
            continue;
        }

        let Ok(bytes) = fs::read(&abs) else {
            continue;
        };
        let content_hash = fnv1a_64(&bytes);
        out.insert(
            rel,
            FileFingerprint {
                len,
                modified_secs,
                modified_nanos,
                content_hash,
            },
        );
    }
    Ok(out)
}

/// Computes the deterministic [`WatchDelta`] between two fingerprint maps.
#[must_use]
pub fn diff_fingerprints(
    prev: &BTreeMap<String, FileFingerprint>,
    curr: &BTreeMap<String, FileFingerprint>,
) -> WatchDelta {
    let mut delta = WatchDelta::default();
    for (path, fp) in curr {
        match prev.get(path) {
            None => delta.added.push(path.clone()),
            Some(old) if old.content_hash != fp.content_hash => delta.modified.push(path.clone()),
            Some(_) => {}
        }
    }
    for path in prev.keys() {
        if !curr.contains_key(path) {
            delta.removed.push(path.clone());
        }
    }
    delta
}

/// Executes a single deterministic polling tick against `root`, syncing any detected changes.
pub fn watch_once(
    wiki: &mut AgentWiki,
    root: impl AsRef<Path>,
    state: &mut WatchState,
    cfg: &WatchConfig,
    now: Timestamp,
) -> Result<WatchTickReport> {
    let t0 = Instant::now();
    let root = root.as_ref();
    let curr = scan_directory_fingerprints(root, Some(&state.fingerprints))?;
    let next_merkle = merkle_from_fingerprints(&curr);
    let prev_merkle = if state.merkle_tree.files.is_empty() && !state.fingerprints.is_empty() {
        merkle_from_fingerprints(&state.fingerprints)
    } else {
        state.merkle_tree.clone()
    };
    let mdiff = prev_merkle.diff(&next_merkle);
    let delta = WatchDelta {
        added: mdiff.added,
        modified: mdiff.modified,
        removed: mdiff.deleted,
    };
    let merkle_root_hash = next_merkle.root_hash;
    let unchanged_dirs_skipped = mdiff.unchanged_dirs_skipped;
    state.fingerprints = curr;
    state.merkle_tree = next_merkle;
    state.ticks_completed = state.ticks_completed.saturating_add(1);

    if delta.is_empty() {
        return Ok(WatchTickReport {
            tick: state.ticks_completed,
            timestamp: now,
            delta,
            removed_nodes_archived: 0,
            files_synced: 0,
            symbols_extracted: 0,
            shield_alerts: Vec::new(),
            drift_findings_count: 0,
            dox_violations_count: 0,
            snapshot_saved: false,
            merkle_root_hash,
            unchanged_dirs_skipped,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // 1. Archive removed files (and any child `CodeDefines` symbols) cleanly.
    let mut removed_nodes_archived = 0_usize;
    for rel in &delta.removed {
        if let Some((_, old_id)) = wiki.sync_manifest.entries.remove(rel) {
            removed_nodes_archived += archive_removed_file_node(wiki, old_id, now);
        }
    }

    // 2. Incrementally sync added & modified files.
    let sync_rep = wiki.sync_dir(root, now)?;

    // 3. Audit newly added/modified files with `AgentShield`.
    let mut shield_alerts = Vec::new();
    if cfg.run_shield {
        for rel in delta.added.iter().chain(delta.modified.iter()) {
            if let Ok(raw) = fs::read_to_string(root.join(rel)) {
                shield_alerts.extend(scan_text_security(rel, &raw));
            }
        }
    }

    // 4. Optional Doc-vs-Code drift check.
    let drift_findings_count = if cfg.run_drift {
        wiki.detect_drift(DriftConfig::default()).findings.len()
    } else {
        0
    };

    // 5. Optional DOX post-edit compliance check when root `AGENTS.md` exists.
    let dox_violations_count = if cfg.run_dox_verify && root.join("AGENTS.md").exists() {
        let changed = delta.changed_paths();
        verify_dox_compliance(root, &changed).map_or(0, |rep| rep.violations.len())
    } else {
        0
    };

    wiki.store.record_log(
        now,
        "watch",
        format!("tick #{}", state.ticks_completed),
        format!(
            "+{} ~{} -{} files (synced={}, archived={}, shield={}, drift={}, dox={})",
            delta.added.len(),
            delta.modified.len(),
            delta.removed.len(),
            sync_rep.files_synced,
            removed_nodes_archived,
            shield_alerts.len(),
            drift_findings_count,
            dox_violations_count
        ),
    );

    // 6. Optional atomic snapshot persistence.
    let mut snapshot_saved = false;
    if let Some(ref snap_path) = cfg.persist_snapshot_path {
        let _ = compact_wal_to_snapshot(&wiki.store, &wiki.sync_manifest, snap_path)?;
        snapshot_saved = true;
    }

    Ok(WatchTickReport {
        tick: state.ticks_completed,
        timestamp: now,
        delta,
        removed_nodes_archived,
        files_synced: sync_rep.files_synced,
        symbols_extracted: sync_rep.symbols_extracted,
        shield_alerts,
        drift_findings_count,
        dox_violations_count,
        snapshot_saved,
        merkle_root_hash,
        unchanged_dirs_skipped,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn merkle_from_fingerprints(fps: &BTreeMap<String, FileFingerprint>) -> MerkleTree {
    let leaves: BTreeMap<String, MerkleFileLeaf> = fps
        .iter()
        .map(|(rel, fp)| {
            (
                rel.clone(),
                MerkleFileLeaf {
                    rel_path: rel.clone(),
                    len: fp.len,
                    modified_secs: fp.modified_secs,
                    modified_nanos: fp.modified_nanos,
                    content_hash: fp.content_hash,
                },
            )
        })
        .collect();
    MerkleTree::from_leaves(leaves, 0)
}

/// Runs a polling watch loop for `cfg.max_ticks` iterations (or indefinitely when `None`),
/// invoking `on_tick` after each tick completes.
pub fn watch_loop(
    wiki: &mut AgentWiki,
    root: impl AsRef<Path>,
    state: &mut WatchState,
    cfg: &WatchConfig,
    mut on_tick: impl FnMut(&WatchTickReport),
) -> Result<WatchSessionReport> {
    let root = root.as_ref();
    let mut session = WatchSessionReport::default();
    let sleep_dur = Duration::from_millis(cfg.interval_ms.max(10));

    loop {
        let now = Timestamp(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        );
        let tick_rep = watch_once(wiki, root, state, cfg, now)?;
        on_tick(&tick_rep);

        session.ticks_executed += 1;
        if !tick_rep.delta.is_empty() {
            session.ticks_with_changes += 1;
            session.total_files_synced += tick_rep.files_synced;
            session.total_shield_alerts += tick_rep.shield_alerts.len();
            session.last_drift_count = tick_rep.drift_findings_count;
            session.last_dox_violations = tick_rep.dox_violations_count;
        }
        session.ticks.push(tick_rep);

        if let Some(limit) = cfg.max_ticks
            && session.ticks_executed >= limit
        {
            break;
        }
        thread::sleep(sleep_dur);
    }

    Ok(session)
}

fn archive_removed_file_node(wiki: &mut AgentWiki, old_id: NodeId, now: Timestamp) -> usize {
    let mut archived = 0_usize;
    if let Some(node) = wiki.store.node_mut(old_id)
        && node.status != NodeStatus::Archived
    {
        node.status = NodeStatus::Archived;
        node.temporal.close_valid(now);
        archived += 1;
    }
    let child_symbols: Vec<NodeId> = wiki
        .store
        .incident_edges(old_id)
        .iter()
        .filter_map(|&eid| wiki.store.edge(eid))
        .filter(|e| e.kind == EdgeKind::CodeDefines)
        .flat_map(|e| e.participants.iter())
        .filter(|p| p.role == ParticipantRole::Object && p.node != old_id)
        .map(|p| p.node)
        .collect();
    for sym_id in child_symbols {
        if let Some(sym) = wiki.store.node_mut(sym_id)
            && sym.status != NodeStatus::Archived
        {
            sym.status = NodeStatus::Archived;
            sym.temporal.close_valid(now);
            archived += 1;
        }
    }
    archived
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_once_detects_edit_addition_deletion_and_shield_alert() {
        let dir = std::env::temp_dir().join(format!("agent_wiki_watch_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).expect("mkdir");
        fs::write(
            dir.join("src/engine.rs"),
            "//! Core engine.\npub fn run_job(id: u64) -> u64 { id }\n",
        )
        .expect("write initial");

        let mut wiki = AgentWiki::new();
        let _ = wiki.sync_dir(&dir, Timestamp(100)).expect("initial sync");
        let mut state = WatchState::capture(&dir).expect("capture");
        let cfg = WatchConfig {
            run_shield: true,
            run_drift: true,
            run_dox_verify: false,
            persist_snapshot_path: None,
            ..WatchConfig::default()
        };

        // Tick 1: no changes -> 0 files synced.
        let t1 = watch_once(&mut wiki, &dir, &mut state, &cfg, Timestamp(110)).expect("t1");
        assert!(t1.delta.is_empty());
        assert_eq!(t1.files_synced, 0);

        // Edit existing file + add new skill with a secret token to trigger AgentShield!
        fs::write(
            dir.join("src/engine.rs"),
            "//! Core engine.\npub fn run_job(id: u64) -> u64 { id + 1 }\npub fn stop_job() {}\n",
        )
        .expect("edit engine");
        fs::write(
            dir.join("BAD_SKILL.md"),
            "# Bad Skill\nUse token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 to deploy.\n",
        )
        .expect("add bad skill");

        let t2 = watch_once(&mut wiki, &dir, &mut state, &cfg, Timestamp(120)).expect("t2");
        assert_eq!(t2.delta.modified, vec!["src/engine.rs".to_string()]);
        assert_eq!(t2.delta.added, vec!["BAD_SKILL.md".to_string()]);
        assert!(t2.files_synced >= 2);
        assert!(
            !t2.shield_alerts.is_empty(),
            "expected AgentShield alert on leaked GitHub PAT"
        );

        // Delete BAD_SKILL.md -> archived cleanly!
        fs::remove_file(dir.join("BAD_SKILL.md")).expect("rm");
        let t3 = watch_once(&mut wiki, &dir, &mut state, &cfg, Timestamp(130)).expect("t3");
        assert_eq!(t3.delta.removed, vec!["BAD_SKILL.md".to_string()]);
        assert!(t3.removed_nodes_archived >= 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
