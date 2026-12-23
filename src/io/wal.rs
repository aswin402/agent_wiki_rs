//! Crash-safe append-only Write-Ahead Log (WAL) and atomic snapshot compaction.
//!
//! Enables $O(1)$ microsecond incremental durability on high-frequency mutations
//! (`retain`, `link`, `feedback`, `observe_instinct`, `record_rejected_edit`, `record_log`)
//! instead of re-serializing the entire hypergraph JSON snapshot on every turn.
//!
//! Each WAL entry is stored as a single NDJSON line wrapped with a deterministic
//! 64-bit FNV-1a integrity checksum (`checksum` over the canonical payload JSON).
//! During recovery ([`replay_wal_into_store`]), any truncated or corrupted trailing
//! line left by an abrupt process crash is safely skipped without losing previously
//! committed operations.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use crate::error::{Result, WikiError};
use crate::evolve::{
    ApprovalStatus, EpisodeFeedback, GovernanceRegistry, InstinctConfig, MentalModelRegistry,
    MutationRecord, MutationTarget, RejectedEdit, observe_instinct, record_episode_feedback,
};
use crate::graph::{EpisodeOutcome, HypergraphStore, SemanticCatalog, retain_node};
use crate::ingest::SyncManifest;
use crate::io::json::JsonValue;
use crate::io::lock::{FileLockConfig, with_store_lock};
#[cfg(test)]
use crate::io::persistence::save_full_snapshot;
use crate::io::persistence::{
    extract_str_array, load_full_snapshot, parse_edge_kind, parse_kind, parse_node_id, parse_role,
    parse_status, parse_trust, save_full_snapshot_unlocked,
};
use crate::model::{
    AccessPolicy, AccessVisibility, BiTemporal, BlockVisibility, ClaimKey, CoreMemoryBlock,
    EdgeKind, GeoLocation, NodeDraft, NodeId, OntologySchema, Opinion, Participant, Timestamp,
};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Typed incremental mutation persisted to the append-only WAL.
#[derive(Debug, Clone)]
pub enum WalOp {
    /// Retains a node through formal AGM belief revision & Subjective Logic fusion.
    RetainNode(Box<NodeDraft>),
    /// Adds a typed n-ary bi-temporal hyperedge.
    AddHyperedge {
        /// Typed hyperedge kind.
        kind: EdgeKind,
        /// Human-readable relation label.
        label: String,
        /// Role-tagged node participants (`len >= 2`).
        participants: Vec<Participant>,
        /// Static structural edge weight.
        base_weight: f64,
        /// Real-world validity start timestamp.
        valid_from: Timestamp,
        /// Transaction recording timestamp.
        tx_from: Timestamp,
    },
    /// Applies closed-loop episode feedback (bandits, ACT-R, Hebbian weights, pitfalls).
    RecordFeedback(EpisodeFeedback),
    /// Records or reinforces a project-scoped atomic instinct.
    ObserveInstinct {
        /// Project scope identifier (or `"global"`).
        project_id: String,
        /// Instinct domain (e.g. `"rust"`, `"tdd"`).
        domain: String,
        /// Trigger pattern.
        trigger: String,
        /// Recommended action.
        action: String,
        /// Observation timestamp.
        timestamp: Timestamp,
    },
    /// Records a gate-rejected skill edit into the persistent tabu buffer.
    RecordRejectedEdit(RejectedEdit),
    /// Appends a chronological operation entry (`log.md` backing store).
    RecordLog {
        /// Operation timestamp.
        timestamp: Timestamp,
        /// Operation verb.
        op: String,
        /// Short title.
        title: String,
        /// Concise detail summary.
        summary: String,
    },
    /// Records an unresolved link reference discovered during ingestion.
    RecordUnresolvedLink {
        /// Source node containing the unresolved reference.
        source: NodeId,
        /// Missing target title or path.
        target: String,
    },
    /// Upserts a Core Memory Block state snapshot (append/replace/rethink result).
    UpsertBlock(CoreMemoryBlock),
    /// Replaces the active domain [`OntologySchema`].
    SetOntology(OntologySchema),
    /// Appends a chained self-improvement [`MutationRecord`] to the Evolution Ledger.
    RecordMutation(Box<MutationRecord>),
    /// Updates an evolved agent tool schema description.
    SetToolDescription {
        /// Tool name.
        tool: String,
        /// Refined description text.
        description: String,
    },
    /// Persists an updated `Signet` [`GovernanceRegistry`] (publications, revocations, RFC 6962 log).
    SyncGovernance(Box<GovernanceRegistry>),
    /// Persists an updated compiled relational [`SemanticCatalog`] (tables, terms, certified metrics).
    SyncSemanticCatalog(Box<SemanticCatalog>),
    /// Persists an updated standing [`MentalModelRegistry`] snapshot.
    SyncMentalModels(Box<MentalModelRegistry>),
}

/// Read-only inspection summary of snapshot + WAL files on disk.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalStatus {
    /// Path to the base v5 JSON snapshot.
    pub snapshot_path: PathBuf,
    /// Path to the companion append-only WAL NDJSON file.
    pub wal_path: PathBuf,
    /// Whether the snapshot file exists on disk.
    pub snapshot_exists: bool,
    /// Size of the base snapshot file in bytes (`0` if absent).
    pub snapshot_bytes: u64,
    /// Whether the WAL file currently exists on disk.
    pub wal_exists: bool,
    /// Size of the WAL file in bytes (`0` if absent).
    pub wal_bytes: u64,
    /// Number of valid checksum-verified WAL records pending compaction.
    pub pending_records: usize,
    /// Number of corrupted/truncated lines detected in the WAL.
    pub corrupted_lines: usize,
}

/// Summary returned by [`replay_wal_into_store`] and [`load_full_with_wal`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalReplayReport {
    /// Valid WAL operations successfully replayed onto the hypergraph.
    pub records_replayed: usize,
    /// Truncated or checksum-invalid lines skipped safely during crash recovery.
    pub records_skipped_corrupt: usize,
    /// Total WAL file size read in bytes.
    pub wal_bytes: u64,
}

/// Summary returned by [`compact_wal_to_snapshot`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalCompactionReport {
    /// Pending WAL records folded into the compacted base snapshot.
    pub records_compacted: usize,
    /// WAL bytes reclaimed upon truncation/removal.
    pub wal_bytes_freed: u64,
    /// Resulting compacted snapshot file size in bytes.
    pub snapshot_bytes: u64,
    /// Total nodes present in the compacted snapshot.
    pub nodes_total: usize,
    /// Total hyperedges present in the compacted snapshot.
    pub edges_total: usize,
}

/// Returns the deterministic companion WAL path for `snapshot_path`
/// (e.g. `.agent_wiki/store.json` -> `.agent_wiki/store.wal.jsonl`).
#[must_use]
pub fn wal_path_for(snapshot_path: &Path) -> PathBuf {
    let stem = snapshot_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("store");
    snapshot_path.with_file_name(format!("{stem}.wal.jsonl"))
}

/// Appends a single checksummed [`WalOp`] record to the WAL companion file in $O(1)$ time
/// under an exclusive cross-process atomic file lock.
///
/// Returns the exact number of bytes written (including trailing newline).
pub fn append_wal_op(snapshot_path: impl AsRef<Path>, op: &WalOp) -> Result<usize> {
    let snap = snapshot_path.as_ref();
    let wal_path = wal_path_for(snap);
    if let Some(parent) = wal_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let line = encode_wal_record(op);
    with_store_lock(snap, FileLockConfig::default(), || {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&wal_path)?;
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()?;
        Ok(line.len() + 1)
    })
}

/// Inspects on-disk snapshot and companion WAL statistics without mutating state.
pub fn inspect_wal(snapshot_path: impl AsRef<Path>) -> Result<WalStatus> {
    let snap = snapshot_path.as_ref().to_path_buf();
    let wal = wal_path_for(&snap);

    let (snapshot_exists, snapshot_bytes) = match fs::metadata(&snap) {
        Ok(m) => (true, m.len()),
        Err(_) => (false, 0),
    };
    let (wal_exists, wal_bytes) = match fs::metadata(&wal) {
        Ok(m) => (true, m.len()),
        Err(_) => (false, 0),
    };

    let mut pending_records = 0_usize;
    let mut corrupted_lines = 0_usize;

    if wal_exists {
        let file = fs::File::open(&wal)?;
        for line_res in BufReader::new(file).lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if decode_wal_record(trimmed).is_ok() {
                pending_records += 1;
            } else {
                corrupted_lines += 1;
            }
        }
    }

    Ok(WalStatus {
        snapshot_path: snap,
        wal_path: wal,
        snapshot_exists,
        snapshot_bytes,
        wal_exists,
        wal_bytes,
        pending_records,
        corrupted_lines,
    })
}

/// Replays all checksum-valid records from `wal_path` onto `store` in exact append order.
///
/// Any truncated or checksum-mismatched lines (e.g. partial writes from an unexpected crash)
/// are counted in `records_skipped_corrupt` and safely bypassed.
pub fn replay_wal_into_store(
    store: &mut HypergraphStore,
    wal_path: impl AsRef<Path>,
) -> Result<WalReplayReport> {
    let wal = wal_path.as_ref();
    if !wal.exists() {
        return Ok(WalReplayReport::default());
    }
    let wal_bytes = fs::metadata(wal).map_or(0, |m| m.len());
    let file = fs::File::open(wal)?;
    let mut report = WalReplayReport {
        records_replayed: 0,
        records_skipped_corrupt: 0,
        wal_bytes,
    };

    for line_res in BufReader::new(file).lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match decode_wal_record(trimmed) {
            Ok(op) => {
                apply_wal_op(store, op)?;
                report.records_replayed += 1;
            }
            Err(_) => {
                report.records_skipped_corrupt += 1;
            }
        }
    }

    Ok(report)
}

/// Loads the base snapshot (preferring `.awbin` directly or a fresh SHA-256-verified companion
/// `.awbin` v2 binary cache when its `(size, mtime)` stamp matches `snapshot_path`, falling back
/// cleanly to JSON) and automatically replays any companion WAL records.
pub fn load_full_with_wal(
    snapshot_path: impl AsRef<Path>,
) -> Result<(HypergraphStore, SyncManifest, WalReplayReport)> {
    let snap = snapshot_path.as_ref();
    let (mut store, manifest) = if snap.exists() {
        if snap.extension().is_some_and(|e| e == "awbin") {
            let (s, m, _, _) = crate::io::binary_store::load_binary_snapshot(snap)?;
            (s, m)
        } else if let Ok(Some((s, m, _))) =
            crate::io::binary_store::try_load_fresh_companion_binary(snap)
        {
            (s, m)
        } else {
            load_full_snapshot(snap)?
        }
    } else {
        (HypergraphStore::new(), SyncManifest::default())
    };
    let wal = wal_path_for(snap);
    let replay = replay_wal_into_store(&mut store, &wal)?;
    Ok((store, manifest, replay))
}

/// Atomically writes a fresh compacted v5 snapshot and removes the companion WAL file under
/// an exclusive cross-process atomic file lock.
pub fn compact_wal_to_snapshot(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    snapshot_path: impl AsRef<Path>,
) -> Result<WalCompactionReport> {
    let snap = snapshot_path.as_ref();
    with_store_lock(snap, FileLockConfig::default(), || {
        let before = inspect_wal(snap)?;
        save_full_snapshot_unlocked(store, manifest, snap)?;
        if before.wal_exists {
            fs::remove_file(&before.wal_path)?;
        }
        let snapshot_bytes = fs::metadata(snap).map_or(0, |m| m.len());
        Ok(WalCompactionReport {
            records_compacted: before.pending_records,
            wal_bytes_freed: before.wal_bytes,
            snapshot_bytes,
            nodes_total: store.node_count(),
            edges_total: store.edge_count(),
        })
    })
}

fn apply_wal_op(store: &mut HypergraphStore, op: WalOp) -> Result<()> {
    match op {
        WalOp::RetainNode(draft) => {
            let _ = retain_node(store, *draft)?;
        }
        WalOp::AddHyperedge {
            kind,
            label,
            participants,
            base_weight,
            valid_from,
            tx_from,
        } => {
            if participants.len() >= 2 && participants.iter().all(|p| store.node(p.node).is_some())
            {
                let _ = store.add_hyperedge(
                    kind,
                    label,
                    participants,
                    base_weight,
                    Opinion::default(),
                    BiTemporal::new(valid_from, tx_from),
                )?;
            }
        }
        WalOp::RecordFeedback(fb) => {
            let _ = record_episode_feedback(store, fb)?;
        }
        WalOp::ObserveInstinct {
            project_id,
            domain,
            trigger,
            action,
            timestamp,
        } => {
            let _ = observe_instinct(
                store,
                &project_id,
                &domain,
                &trigger,
                &action,
                timestamp,
                InstinctConfig::default(),
            );
        }
        WalOp::RecordRejectedEdit(edit) => {
            store.record_rejected_edit(edit);
        }
        WalOp::RecordLog {
            timestamp,
            op,
            title,
            summary,
        } => {
            store.record_log(timestamp, op, title, summary);
        }
        WalOp::RecordUnresolvedLink { source, target } => {
            store.record_unresolved_link(source, target);
        }
        WalOp::UpsertBlock(block) => {
            store.upsert_block(block);
        }
        WalOp::SetOntology(ontology) => {
            store.set_ontology(ontology);
        }
        WalOp::RecordMutation(rec) => {
            store.evolution_ledger_mut().push_restored(*rec);
        }
        WalOp::SetToolDescription { tool, description } => {
            store.set_tool_description(tool, description);
        }
        WalOp::SyncGovernance(gov) => {
            store.set_governance(*gov);
        }
        WalOp::SyncSemanticCatalog(cat) => {
            store.set_semantic_catalog(*cat);
        }
        WalOp::SyncMentalModels(reg) => {
            store.set_mental_models(*reg);
        }
    }
    Ok(())
}

fn encode_wal_record(op: &WalOp) -> String {
    let (op_name, payload) = match op {
        WalOp::RetainNode(draft) => ("retain_node", encode_node_draft(draft)),
        WalOp::AddHyperedge {
            kind,
            label,
            participants,
            base_weight,
            valid_from,
            tx_from,
        } => (
            "add_hyperedge",
            JsonValue::object(vec![
                ("kind", JsonValue::String(kind.as_str().to_string())),
                ("label", JsonValue::String(label.clone())),
                (
                    "participants",
                    JsonValue::Array(
                        participants
                            .iter()
                            .map(|p| {
                                JsonValue::object(vec![
                                    ("node", JsonValue::Number(p.node.raw() as f64)),
                                    ("role", JsonValue::String(p.role.as_str().to_string())),
                                    ("weight", JsonValue::Number(p.weight)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                ("base_weight", JsonValue::Number(*base_weight)),
                ("valid_from", JsonValue::Number(valid_from.raw() as f64)),
                ("tx_from", JsonValue::Number(tx_from.raw() as f64)),
            ]),
        ),
        WalOp::RecordFeedback(fb) => ("record_feedback", encode_feedback(fb)),
        WalOp::ObserveInstinct {
            project_id,
            domain,
            trigger,
            action,
            timestamp,
        } => (
            "observe_instinct",
            JsonValue::object(vec![
                ("project_id", JsonValue::String(project_id.clone())),
                ("domain", JsonValue::String(domain.clone())),
                ("trigger", JsonValue::String(trigger.clone())),
                ("action", JsonValue::String(action.clone())),
                ("timestamp", JsonValue::Number(timestamp.raw() as f64)),
            ]),
        ),
        WalOp::RecordRejectedEdit(edit) => (
            "record_rejected_edit",
            JsonValue::object(vec![
                ("fingerprint", JsonValue::String(edit.fingerprint.clone())),
                ("skill_id", JsonValue::Number(edit.skill_id.raw() as f64)),
                (
                    "patch_summary",
                    JsonValue::String(edit.patch_summary.clone()),
                ),
                ("reason", JsonValue::String(edit.reason.clone())),
                (
                    "failing_cases",
                    JsonValue::Array(
                        edit.failing_cases
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "rejected_at",
                    JsonValue::Number(edit.rejected_at.raw() as f64),
                ),
            ]),
        ),
        WalOp::RecordLog {
            timestamp,
            op,
            title,
            summary,
        } => (
            "record_log",
            JsonValue::object(vec![
                ("timestamp", JsonValue::Number(timestamp.raw() as f64)),
                ("op", JsonValue::String(op.clone())),
                ("title", JsonValue::String(title.clone())),
                ("summary", JsonValue::String(summary.clone())),
            ]),
        ),
        WalOp::RecordUnresolvedLink { source, target } => (
            "record_unresolved_link",
            JsonValue::object(vec![
                ("source", JsonValue::Number(source.raw() as f64)),
                ("target", JsonValue::String(target.clone())),
            ]),
        ),
        WalOp::UpsertBlock(b) => (
            "upsert_block",
            JsonValue::object(vec![
                ("label", JsonValue::String(b.label.clone())),
                ("description", JsonValue::String(b.description.clone())),
                ("value", JsonValue::String(b.value.clone())),
                ("limit_chars", JsonValue::Number(b.limit_chars as f64)),
                ("pinned", JsonValue::Bool(b.pinned)),
                ("read_only", JsonValue::Bool(b.read_only)),
                ("owner", JsonValue::String(b.owner.clone())),
                (
                    "visibility",
                    JsonValue::String(b.visibility.as_str().to_string()),
                ),
                (
                    "shared_agents",
                    JsonValue::Array(
                        b.shared_agents
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                ("version", JsonValue::Number(b.version as f64)),
                ("updated_at", JsonValue::Number(b.updated_at.raw() as f64)),
            ]),
        ),
        WalOp::SetOntology(ontology) => ("set_ontology", ontology.to_json()),
        WalOp::RecordMutation(rec) => {
            let mut fields = vec![
                ("id", JsonValue::Number(rec.id as f64)),
                ("timestamp", JsonValue::Number(rec.timestamp.raw() as f64)),
                ("parent_hash", JsonValue::String(rec.parent_hash.clone())),
                ("content_hash", JsonValue::String(rec.content_hash.clone())),
                ("target", JsonValue::String(rec.target.as_canonical())),
                ("kind", JsonValue::String(rec.kind.clone())),
                ("rationale", JsonValue::String(rec.rationale.clone())),
                (
                    "before_snapshot",
                    JsonValue::String(rec.before_snapshot.clone()),
                ),
                (
                    "after_snapshot",
                    JsonValue::String(rec.after_snapshot.clone()),
                ),
                (
                    "triggering_episodes",
                    JsonValue::Array(
                        rec.triggering_episodes
                            .iter()
                            .map(|&e| JsonValue::Number(e as f64))
                            .collect(),
                    ),
                ),
                ("eval_lift", JsonValue::Number(rec.eval_lift)),
                ("status", JsonValue::String(rec.status.as_str().to_string())),
            ];
            if let Some(p) = rec.mcnemar_p {
                fields.push(("mcnemar_p", JsonValue::Number(p)));
            }
            ("record_mutation", JsonValue::object(fields))
        }
        WalOp::SetToolDescription { tool, description } => (
            "set_tool_description",
            JsonValue::object(vec![
                ("tool", JsonValue::String(tool.clone())),
                ("description", JsonValue::String(description.clone())),
            ]),
        ),
        WalOp::SyncGovernance(gov) => ("sync_governance", gov.to_json()),
        WalOp::SyncSemanticCatalog(cat) => ("sync_semantic_catalog", cat.to_json()),
        WalOp::SyncMentalModels(reg) => ("sync_mental_models", reg.to_json()),
    };

    let payload_str = payload.to_json_string();
    let checksum = fnv1a_64_pair(op_name.as_bytes(), payload_str.as_bytes());
    let envelope = JsonValue::object(vec![
        ("v", JsonValue::Number(1.0)),
        ("op", JsonValue::String(op_name.to_string())),
        ("checksum", JsonValue::String(format!("{checksum:016x}"))),
        ("payload", payload),
    ]);
    envelope.to_json_string()
}

fn decode_wal_record(line: &str) -> Result<WalOp> {
    let root = JsonValue::parse(line)?;
    let op_name = root
        .field("op")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| WikiError::Parse("WAL record missing 'op'".to_string()))?;
    let expected_hex = root
        .field("checksum")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| WikiError::Parse("WAL record missing 'checksum'".to_string()))?;
    let payload = root
        .field("payload")
        .ok_or_else(|| WikiError::Parse("WAL record missing 'payload'".to_string()))?;

    let payload_str = payload.to_json_string();
    let actual_hex = format!(
        "{:016x}",
        fnv1a_64_pair(op_name.as_bytes(), payload_str.as_bytes())
    );
    if actual_hex != expected_hex {
        return Err(WikiError::Parse(format!(
            "WAL checksum mismatch: expected {expected_hex}, got {actual_hex}"
        )));
    }

    match op_name {
        "retain_node" => Ok(WalOp::RetainNode(Box::new(decode_node_draft(payload)?))),
        "add_hyperedge" => {
            let kind = parse_edge_kind(
                payload
                    .field("kind")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("wiki_link"),
            );
            let label = payload
                .field("label")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let base_weight = payload
                .field("base_weight")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0);
            let valid_from = Timestamp(
                payload
                    .field("valid_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let tx_from = Timestamp(
                payload
                    .field("tx_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let mut participants = Vec::new();
            if let Some(arr) = payload.field("participants").and_then(JsonValue::as_array) {
                for p in arr {
                    if let Some(nid) = p.field("node").and_then(parse_node_id) {
                        let role = parse_role(
                            p.field("role")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("member"),
                        );
                        let weight = p.field("weight").and_then(JsonValue::as_f64).unwrap_or(1.0);
                        participants.push(Participant::weighted(nid, role, weight));
                    }
                }
            }
            Ok(WalOp::AddHyperedge {
                kind,
                label,
                participants,
                base_weight,
                valid_from,
                tx_from,
            })
        }
        "record_feedback" => Ok(WalOp::RecordFeedback(decode_feedback(payload))),
        "observe_instinct" => Ok(WalOp::ObserveInstinct {
            project_id: payload
                .field("project_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("global")
                .to_string(),
            domain: payload
                .field("domain")
                .and_then(JsonValue::as_str)
                .unwrap_or("general")
                .to_string(),
            trigger: payload
                .field("trigger")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            action: payload
                .field("action")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            timestamp: Timestamp(
                payload
                    .field("timestamp")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            ),
        }),
        "record_rejected_edit" => Ok(WalOp::RecordRejectedEdit(RejectedEdit {
            fingerprint: payload
                .field("fingerprint")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            skill_id: payload
                .field("skill_id")
                .and_then(parse_node_id)
                .unwrap_or(NodeId(0)),
            patch_summary: payload
                .field("patch_summary")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            reason: payload
                .field("reason")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            failing_cases: extract_str_array(payload.field("failing_cases")),
            rejected_at: Timestamp(
                payload
                    .field("rejected_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            ),
        })),
        "record_log" => Ok(WalOp::RecordLog {
            timestamp: Timestamp(
                payload
                    .field("timestamp")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            ),
            op: payload
                .field("op")
                .and_then(JsonValue::as_str)
                .unwrap_or("op")
                .to_string(),
            title: payload
                .field("title")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            summary: payload
                .field("summary")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
        }),
        "record_unresolved_link" => Ok(WalOp::RecordUnresolvedLink {
            source: payload
                .field("source")
                .and_then(parse_node_id)
                .unwrap_or(NodeId(0)),
            target: payload
                .field("target")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
        }),
        "upsert_block" => Ok(WalOp::UpsertBlock(CoreMemoryBlock {
            label: payload
                .field("label")
                .and_then(JsonValue::as_str)
                .unwrap_or("default")
                .to_string(),
            description: payload
                .field("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            value: payload
                .field("value")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            limit_chars: payload
                .field("limit_chars")
                .and_then(JsonValue::as_u64)
                .unwrap_or(2_000) as usize,
            pinned: payload
                .field("pinned")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true),
            read_only: payload
                .field("read_only")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            owner: payload
                .field("owner")
                .and_then(JsonValue::as_str)
                .unwrap_or("system")
                .to_string(),
            visibility: BlockVisibility::parse(
                payload
                    .field("visibility")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("public"),
            ),
            shared_agents: extract_str_array(payload.field("shared_agents"))
                .into_iter()
                .collect(),
            version: payload
                .field("version")
                .and_then(JsonValue::as_u64)
                .unwrap_or(1),
            updated_at: Timestamp(
                payload
                    .field("updated_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            ),
        })),
        "set_ontology" => Ok(WalOp::SetOntology(OntologySchema::from_json(payload)?)),
        "record_mutation" => {
            let triggering_episodes = payload
                .field("triggering_episodes")
                .and_then(JsonValue::as_array)
                .map_or_default(|a| a.iter().filter_map(JsonValue::as_u64).collect());
            Ok(WalOp::RecordMutation(Box::new(MutationRecord {
                id: payload.field("id").and_then(JsonValue::as_u64).unwrap_or(1),
                timestamp: Timestamp(
                    payload
                        .field("timestamp")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                ),
                parent_hash: payload
                    .field("parent_hash")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("genesis")
                    .to_string(),
                content_hash: payload
                    .field("content_hash")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                target: MutationTarget::parse_canonical(
                    payload
                        .field("target")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("retrieval_weights"),
                ),
                kind: payload
                    .field("kind")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("mutation")
                    .to_string(),
                rationale: payload
                    .field("rationale")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                before_snapshot: payload
                    .field("before_snapshot")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                after_snapshot: payload
                    .field("after_snapshot")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                triggering_episodes,
                eval_lift: payload
                    .field("eval_lift")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0),
                mcnemar_p: payload.field("mcnemar_p").and_then(JsonValue::as_f64),
                status: ApprovalStatus::parse(
                    payload
                        .field("status")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("auto_committed"),
                ),
            })))
        }
        "set_tool_description" => Ok(WalOp::SetToolDescription {
            tool: payload
                .field("tool")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            description: payload
                .field("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
        }),
        "sync_governance" => {
            let gov = GovernanceRegistry::from_json(payload).ok_or_else(|| {
                WikiError::Parse("invalid WAL sync_governance payload".to_string())
            })?;
            Ok(WalOp::SyncGovernance(Box::new(gov)))
        }
        "sync_semantic_catalog" => {
            let cat = SemanticCatalog::from_json(payload);
            Ok(WalOp::SyncSemanticCatalog(Box::new(cat)))
        }
        "sync_mental_models" => {
            let reg = MentalModelRegistry::from_json(payload);
            Ok(WalOp::SyncMentalModels(Box::new(reg)))
        }
        other => Err(WikiError::Parse(format!("unknown WAL op '{other}'"))),
    }
}

fn encode_node_draft(d: &NodeDraft) -> JsonValue {
    let mut fields = vec![
        ("kind", JsonValue::String(d.kind.as_str().to_string())),
        ("title", JsonValue::String(d.title.clone())),
        ("digest", JsonValue::String(d.digest.clone())),
        ("body", JsonValue::String(d.body.clone())),
        (
            "tags",
            JsonValue::Array(d.tags.iter().cloned().map(JsonValue::String).collect()),
        ),
        (
            "triggers",
            JsonValue::Array(d.triggers.iter().cloned().map(JsonValue::String).collect()),
        ),
        (
            "trust",
            JsonValue::String(d.source_trust.as_str().to_string()),
        ),
        ("confidence", JsonValue::Number(d.confidence)),
        ("valid_from", JsonValue::Number(d.valid_from.raw() as f64)),
        ("tx_time", JsonValue::Number(d.tx_time.raw() as f64)),
        ("status", JsonValue::String(d.status.as_str().to_string())),
        (
            "workflow_steps",
            JsonValue::Array(
                d.workflow_steps
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        ),
    ];
    if let Some(ref claim) = d.claim_key {
        fields.push((
            "claim",
            JsonValue::object(vec![
                ("subject", JsonValue::String(claim.subject.clone())),
                ("predicate", JsonValue::String(claim.predicate.clone())),
                ("scope", JsonValue::String(claim.scope.clone())),
                ("value", JsonValue::String(claim.value.clone())),
            ]),
        ));
    }
    if let Some(ref loc) = d.source_loc {
        fields.push(("source_loc", JsonValue::String(loc.clone())));
    }
    if d.complexity > 0 {
        fields.push(("complexity", JsonValue::Number(f64::from(d.complexity))));
    }
    if let Some(ref ps) = d.project_scope {
        fields.push(("project_scope", JsonValue::String(ps.clone())));
    }
    if let Some(ref uri) = d.resource_uri {
        fields.push(("resource_uri", JsonValue::String(uri.clone())));
    }
    if let Some(ref ot) = d.okf_type {
        fields.push(("okf_type", JsonValue::String(ot.clone())));
    }
    if !d.extra_frontmatter.is_empty() {
        let map: BTreeMap<String, JsonValue> = d
            .extra_frontmatter
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::String(v.clone())))
            .collect();
        fields.push(("extra_frontmatter", JsonValue::Object(map)));
    }
    if d.access.visibility != AccessVisibility::Public || !d.access.owner.is_empty() {
        fields.push((
            "access",
            JsonValue::object(vec![
                ("owner", JsonValue::String(d.access.owner.clone())),
                (
                    "visibility",
                    JsonValue::String(d.access.visibility.as_str().to_string()),
                ),
                (
                    "allowed_agents",
                    JsonValue::Array(
                        d.access
                            .allowed_agents
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
            ]),
        ));
    }
    if let Some(exp) = d.expires_at {
        fields.push(("expires_at", JsonValue::Number(exp.raw() as f64)));
    }
    if d.immutable {
        fields.push(("immutable", JsonValue::Bool(true)));
    }
    if let Some(ref cc) = d.custom_category {
        fields.push(("custom_category", JsonValue::String(cc.clone())));
    }
    if d.memory_tier != crate::model::MemoryTier::LongTermL2 {
        fields.push((
            "memory_tier",
            JsonValue::String(d.memory_tier.as_str().to_string()),
        ));
    }
    if let Some(ref geo) = d.geo_location {
        fields.push(("geo_location", geo.to_json()));
    }
    JsonValue::object(fields)
}

fn decode_node_draft(item: &JsonValue) -> Result<NodeDraft> {
    let kind = parse_kind(
        item.field("kind")
            .and_then(JsonValue::as_str)
            .unwrap_or("fact"),
    );
    let title = item
        .field("title")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| WikiError::Parse("WAL retain_node missing title".to_string()))?
        .to_string();
    let digest = item
        .field("digest")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let body = item
        .field("body")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let trust = parse_trust(
        item.field("trust")
            .and_then(JsonValue::as_str)
            .unwrap_or("agent_observed"),
    );
    let confidence = item
        .field("confidence")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.85);
    let valid_from = Timestamp(
        item.field("valid_from")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
    );
    let tx_time = Timestamp(
        item.field("tx_time")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
    );
    let status = parse_status(
        item.field("status")
            .and_then(JsonValue::as_str)
            .unwrap_or("active"),
    );

    let mut draft = NodeDraft::new(kind, title, body, tx_time)
        .with_digest(digest)
        .with_valid_from(valid_from)
        .with_trust(trust, confidence)
        .with_status(status)
        .with_tags(extract_str_array(item.field("tags")))
        .with_triggers(extract_str_array(item.field("triggers")))
        .with_workflow_steps(extract_str_array(item.field("workflow_steps")));

    if let Some(claim) = item.field("claim") {
        draft = draft.with_claim(ClaimKey::new(
            claim
                .field("subject")
                .and_then(JsonValue::as_str)
                .unwrap_or(""),
            claim
                .field("predicate")
                .and_then(JsonValue::as_str)
                .unwrap_or(""),
            claim
                .field("scope")
                .and_then(JsonValue::as_str)
                .unwrap_or("global"),
            claim
                .field("value")
                .and_then(JsonValue::as_str)
                .unwrap_or(""),
        ));
    }
    if let Some(loc) = item.field("source_loc").and_then(JsonValue::as_str) {
        draft = draft.with_source_loc(loc);
    }
    if let Some(comp) = item.field("complexity").and_then(JsonValue::as_u64) {
        draft = draft.with_complexity(comp as u32);
    }
    if let Some(ps) = item.field("project_scope").and_then(JsonValue::as_str) {
        draft = draft.with_project_scope(ps);
    }
    if let Some(uri) = item.field("resource_uri").and_then(JsonValue::as_str) {
        draft = draft.with_resource_uri(uri);
    }
    if let Some(ot) = item.field("okf_type").and_then(JsonValue::as_str) {
        draft = draft.with_okf_type(ot);
    }
    if let Some(JsonValue::Object(extra)) = item.field("extra_frontmatter") {
        let mut map = BTreeMap::new();
        for (k, v) in extra {
            if let Some(s) = v.as_str() {
                map.insert(k.clone(), s.to_string());
            }
        }
        draft = draft.with_extra_frontmatter(map);
    }
    if let Some(acc) = item.field("access") {
        let owner = acc
            .field("owner")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let visibility = AccessVisibility::parse(
            acc.field("visibility")
                .and_then(JsonValue::as_str)
                .unwrap_or("public"),
        );
        let allowed_agents: BTreeSet<String> = extract_str_array(acc.field("allowed_agents"))
            .into_iter()
            .collect();
        draft = draft.with_access(AccessPolicy {
            owner,
            visibility,
            allowed_agents,
        });
    }
    if let Some(exp) = item.field("expires_at").and_then(JsonValue::as_u64) {
        draft = draft.with_ttl(Timestamp(exp));
    }
    if item
        .field("immutable")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false)
    {
        draft = draft.with_immutable(true);
    }
    if let Some(cc) = item.field("custom_category").and_then(JsonValue::as_str) {
        draft = draft.with_custom_category(cc);
    }
    if let Some(geo) = item.field("geo_location").and_then(GeoLocation::from_json) {
        draft = draft.with_geo_location(geo);
    }
    if let Some(mt) = item.field("memory_tier").and_then(JsonValue::as_str) {
        draft = draft.with_memory_tier(crate::model::MemoryTier::parse_str(mt));
    }
    Ok(draft)
}

fn encode_feedback(fb: &EpisodeFeedback) -> JsonValue {
    let mut fields = vec![
        ("timestamp", JsonValue::Number(fb.timestamp.raw() as f64)),
        ("query", JsonValue::String(fb.query.clone())),
        (
            "context_tags",
            JsonValue::Array(
                fb.context_tags
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        ),
        (
            "retrieved_nodes",
            JsonValue::Array(
                fb.retrieved_nodes
                    .iter()
                    .map(|id| JsonValue::Number(id.raw() as f64))
                    .collect(),
            ),
        ),
        (
            "useful_nodes",
            JsonValue::Array(
                fb.useful_nodes
                    .iter()
                    .map(|id| JsonValue::Number(id.raw() as f64))
                    .collect(),
            ),
        ),
        (
            "action_sequence",
            JsonValue::Array(
                fb.action_sequence
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        ),
        (
            "invoked_procedures",
            JsonValue::Array(
                fb.invoked_procedures
                    .iter()
                    .map(|id| JsonValue::Number(id.raw() as f64))
                    .collect(),
            ),
        ),
        (
            "outcome",
            JsonValue::String(fb.outcome.as_str().to_string()),
        ),
        ("efficiency", JsonValue::Number(fb.efficiency)),
        (
            "failure_context_nodes",
            JsonValue::Array(
                fb.failure_context_nodes
                    .iter()
                    .map(|id| JsonValue::Number(id.raw() as f64))
                    .collect(),
            ),
        ),
    ];
    if let Some(ref err) = fb.error_note {
        fields.push(("error_note", JsonValue::String(err.clone())));
    }
    JsonValue::object(fields)
}

fn decode_feedback(item: &JsonValue) -> EpisodeFeedback {
    let outcome = match item
        .field("outcome")
        .and_then(JsonValue::as_str)
        .unwrap_or("success")
    {
        "failure" => EpisodeOutcome::Failure,
        "partial" => EpisodeOutcome::Partial,
        _ => EpisodeOutcome::Success,
    };
    EpisodeFeedback {
        timestamp: Timestamp(
            item.field("timestamp")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        ),
        query: item
            .field("query")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        context_tags: extract_str_array(item.field("context_tags")),
        retrieved_nodes: extract_node_id_array(item.field("retrieved_nodes")),
        useful_nodes: extract_node_id_array(item.field("useful_nodes")),
        action_sequence: extract_str_array(item.field("action_sequence")),
        invoked_procedures: extract_node_id_array(item.field("invoked_procedures")),
        outcome,
        efficiency: item
            .field("efficiency")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.8),
        error_note: item
            .field("error_note")
            .and_then(JsonValue::as_str)
            .map(ToString::to_string),
        failure_context_nodes: extract_node_id_array(item.field("failure_context_nodes")),
    }
}

fn extract_node_id_array(val: Option<&JsonValue>) -> Vec<NodeId> {
    val.and_then(JsonValue::as_array)
        .map_or_default(|arr| arr.iter().filter_map(parse_node_id).collect())
}

fn fnv1a_64_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for &byte in a {
        h ^= u64::from(byte);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h ^= u64::from(b':');
    h = h.wrapping_mul(FNV_PRIME);
    for &byte in b {
        h ^= u64::from(byte);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeKind, ParticipantRole, SourceTrust};

    #[test]
    fn wal_append_crash_recovery_and_compaction_roundtrip() {
        let dir = std::env::temp_dir().join(format!("agent_wiki_wal_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let snap = dir.join("store.json");

        let mut store = HypergraphStore::new();
        let manifest = SyncManifest::default();
        let base_id = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Base Fact",
                "Initial baseline",
                Timestamp(10),
            )
            .with_trust(SourceTrust::HumanSpec, 0.95),
        )
        .expect("retain base")
        .node_id;
        save_full_snapshot(&store, &manifest, &snap).expect("save base");

        // Append incremental mutations to WAL without rewriting snapshot.
        let new_draft = NodeDraft::new(
            NodeKind::Skill,
            "Deploy Skill",
            "Run cargo test before deploy.",
            Timestamp(20),
        )
        .with_trust(SourceTrust::VerifiedTest, 0.95)
        .with_okf_type("Skill")
        .with_resource_uri("repo://deploy/skill");
        let new_id = retain_node(&mut store, new_draft.clone())
            .expect("retain skill")
            .node_id;
        append_wal_op(&snap, &WalOp::RetainNode(Box::new(new_draft))).expect("append node");
        append_wal_op(
            &snap,
            &WalOp::AddHyperedge {
                kind: EdgeKind::Supports,
                label: "grounds".to_string(),
                participants: vec![
                    Participant::new(base_id, ParticipantRole::Source),
                    Participant::new(new_id, ParticipantRole::Object),
                ],
                base_weight: 1.2,
                valid_from: Timestamp(20),
                tx_from: Timestamp(20),
            },
        )
        .expect("append edge");
        append_wal_op(
            &snap,
            &WalOp::ObserveInstinct {
                project_id: "proj_a".to_string(),
                domain: "rust".to_string(),
                trigger: "editing wal".to_string(),
                action: "verify checksums".to_string(),
                timestamp: Timestamp(25),
            },
        )
        .expect("append instinct");

        // Simulate a crash leaving a truncated trailing WAL line!
        let wal = wal_path_for(&snap);
        let mut f = OpenOptions::new()
            .append(true)
            .open(&wal)
            .expect("open wal");
        writeln!(f, "{{\"v\":1,\"op\":\"retain_node\",\"checksum\":\"dead").expect("corrupt tail");

        let (recovered, rec_manifest, replay) = load_full_with_wal(&snap).expect("load with wal");
        assert_eq!(replay.records_replayed, 3, "should replay 3 valid records");
        assert_eq!(
            replay.records_skipped_corrupt, 1,
            "should skip 1 truncated crash line"
        );
        assert_eq!(recovered.node_count(), 2);
        assert_eq!(recovered.edge_count(), 1);
        assert_eq!(recovered.instincts().count(), 1);
        assert_eq!(
            recovered
                .node(new_id)
                .and_then(|n| n.resource_uri.as_deref()),
            Some("repo://deploy/skill")
        );

        // Compact WAL atomically into base snapshot!
        let comp = compact_wal_to_snapshot(&recovered, &rec_manifest, &snap).expect("compact wal");
        assert_eq!(comp.records_compacted, 3);
        assert!(!wal.exists(), "WAL file should be removed after compaction");

        let (reloaded, _, replay2) = load_full_with_wal(&snap).expect("reload post compact");
        assert_eq!(replay2.records_replayed, 0);
        assert_eq!(reloaded.node_count(), 2);
        assert_eq!(reloaded.edge_count(), 1);
        assert_eq!(reloaded.instincts().count(), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
