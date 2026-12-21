//! `CocoIndex`-Inspired Incremental Dataflow Lineage Tracking, Chunk/Symbol Memoization &
//! Exact Cascading Orphan-Delete Reconciliation (100% pure-`std` safe Rust, 0 external crates).
//!
//! Implements the state-driven declarative invariant **`Target State = F(Source State)`**:
//! - Tracks every source file (`source_key`) $\rightarrow$ `(source_hash, memo_key -> target NodeIds & EdgeIds)`.
//! - **Function / Chunk Memoization:** When a file is modified, unchanged symbols/chunks keep the
//!   exact same `(memo_key, content_hash)` and reuse their existing `NodeId`s untouched — zero
//!   churn to ACT-R traces, bandit posteriors, or cached embeddings.
//! - **Deterministic Cascading Orphan Deletion:** When a source file is deleted OR shrinks
//!   (e.g., a function, SQL table, or chunk is removed), computes the exact set difference
//!   `orphans = prev_targets \ curr_targets`, preserves shared multi-source entities whose
//!   reference count remains `> 0`, honors `Node::immutable` locks, and archives/closes stale
//!   derived nodes and hyperedges deterministically.
//! - **`CocoInsight`-Style Lineage Inspector:** Traces any derived `NodeId` back to the exact
//!   source file, hash, memo key, and transform stage that created it, and previews downstream
//!   impact before deleting or modifying a source.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::{EdgeId, NodeId, NodeStatus, Timestamp};

/// One memoized transformation unit produced from a source file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceMemoRecord {
    /// Stable per-source transformation unit identifier (e.g., `"file"`, `"sym:verify_sig"`, `"chunk:0"`).
    pub memo_key: String,
    /// Deterministic FNV-1a 64-bit hash of the unit's normalized content/signature.
    pub content_hash: u64,
    /// Pipeline stage label (`"file"`, `"code_symbol"`, `"split_chunk"`, `"sql_table"`, `"boundary"`, `"claim"`, `"test_example"`, `"converted_doc"`).
    pub transform_stage: String,
    /// Derived hypergraph node IDs produced by this memo unit.
    pub target_nodes: Vec<NodeId>,
    /// Derived hypergraph edge IDs produced by this memo unit.
    pub target_edges: Vec<EdgeId>,
}

/// Complete persisted lineage state for one tracked source key (typically a repo-relative file path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLineageEntry {
    /// Canonical repo-relative source key (e.g., `"src/auth.rs"`).
    pub source_key: String,
    /// Whole-source FNV-1a 64-bit content hash at last sync.
    pub source_hash: u64,
    /// Timestamp of the last completed reconciliation for this source.
    pub last_synced: Timestamp,
    /// Ordered map of `memo_key -> SourceMemoRecord`.
    pub memos: BTreeMap<String, SourceMemoRecord>,
}

/// Summary of an incremental lineage reconciliation pass for one source.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LineageReconcileReport {
    /// Reconciled source key.
    pub source_key: String,
    /// Number of memoized units whose content hash matched and skipped reprocessing.
    pub memo_hits: usize,
    /// Number of new or modified memo units computed.
    pub memo_misses: usize,
    /// Number of orphaned derived nodes archived.
    pub nodes_orphaned_archived: usize,
    /// Number of orphaned derived hyperedges closed.
    pub edges_orphaned_closed: usize,
    /// Number of nodes shared with another active source that were preserved.
    pub shared_preserved: usize,
    /// Number of `immutable` nodes shielded from cascading archival.
    pub immutable_protected: usize,
    /// Whether the entire source key was deleted.
    pub source_deleted: bool,
}

/// One provenance hop returned by [`LineageTrackingTable::inspect_node_lineage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineageOrigin {
    /// Source key (e.g., `"src/auth.rs"`).
    pub source_key: String,
    /// Source hash at sync time.
    pub source_hash: u64,
    /// Memo key within that source.
    pub memo_key: String,
    /// Transform stage label.
    pub transform_stage: String,
    /// Content hash of the memoized unit.
    pub unit_hash: u64,
    /// Last sync timestamp.
    pub last_synced: Timestamp,
}

/// `CocoInsight`-style provenance trace for a single hypergraph node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeLineageTrace {
    /// Inspected node ID.
    pub node_id: NodeId,
    /// Node title (if found in store).
    pub title: String,
    /// All source origins currently referencing this node.
    pub origins: Vec<LineageOrigin>,
    /// Human-readable Markdown summary.
    pub rendered: String,
}

/// Preview of downstream nodes/edges owned by a source key (`CocoInsight` delete/edit impact).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLineageImpact {
    /// Inspected source key.
    pub source_key: String,
    /// Whether the source is currently tracked.
    pub tracked: bool,
    /// Total memoized units recorded for this source.
    pub memo_units: usize,
    /// Derived nodes exclusively owned by this source (would be archived if deleted).
    pub exclusive_nodes: Vec<NodeId>,
    /// Derived nodes shared with at least one other tracked source (would survive deletion).
    pub shared_nodes: Vec<NodeId>,
    /// Derived edges exclusively owned by this source.
    pub exclusive_edges: Vec<EdgeId>,
    /// Human-readable Markdown summary.
    pub rendered: String,
}

/// Persistent `CocoIndex`-style incremental dataflow lineage tracking table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LineageTrackingTable {
    /// `source_key -> SourceLineageEntry`.
    pub entries: BTreeMap<String, SourceLineageEntry>,
}

impl LineageTrackingTable {
    /// Creates an empty tracking table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of tracked source keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no sources are tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total number of memoized units tracked across all sources.
    #[must_use]
    pub fn total_memo_units(&self) -> usize {
        self.entries.values().map(|e| e.memos.len()).sum()
    }

    /// Checks whether `(source_key, memo_key)` already has a memoized record matching
    /// `content_hash` whose target nodes are still active in `store`.
    #[must_use]
    pub fn lookup_memo(
        &self,
        store: &HypergraphStore,
        source_key: &str,
        memo_key: &str,
        content_hash: u64,
    ) -> Option<&SourceMemoRecord> {
        let rec = self.entries.get(source_key)?.memos.get(memo_key)?;
        if rec.content_hash != content_hash {
            return None;
        }
        let all_active = !rec.target_nodes.is_empty()
            && rec.target_nodes.iter().all(|&nid| {
                store
                    .node(nid)
                    .is_some_and(|n| n.status == NodeStatus::Active)
            });
        all_active.then_some(rec)
    }

    /// Checks whether a node is referenced by any tracked source OTHER than `excluding_source`.
    #[must_use]
    pub fn is_node_referenced_elsewhere(&self, node_id: NodeId, excluding_source: &str) -> bool {
        self.entries.iter().any(|(src, entry)| {
            src != excluding_source
                && entry
                    .memos
                    .values()
                    .any(|m| m.target_nodes.contains(&node_id))
        })
    }

    /// Checks whether an edge is referenced by any tracked source OTHER than `excluding_source`.
    #[must_use]
    pub fn is_edge_referenced_elsewhere(&self, edge_id: EdgeId, excluding_source: &str) -> bool {
        self.entries.iter().any(|(src, entry)| {
            src != excluding_source
                && entry
                    .memos
                    .values()
                    .any(|m| m.target_edges.contains(&edge_id))
        })
    }

    /// Records the new target set for `source_key` and reconciles any orphaned nodes/edges
    /// that belonged to previous runs of `source_key` but are no longer emitted.
    pub fn record_source_run(
        &mut self,
        store: &mut HypergraphStore,
        source_key: &str,
        source_hash: u64,
        new_memos: BTreeMap<String, SourceMemoRecord>,
        now: Timestamp,
    ) -> LineageReconcileReport {
        let mut report = LineageReconcileReport {
            source_key: source_key.to_string(),
            ..LineageReconcileReport::default()
        };

        let prev_entry = self.entries.get(source_key).cloned();
        let mut prev_nodes = BTreeSet::new();
        let mut prev_edges = BTreeSet::new();

        if let Some(ref old) = prev_entry {
            for (k, new_rec) in &new_memos {
                if old
                    .memos
                    .get(k)
                    .is_some_and(|o| o.content_hash == new_rec.content_hash)
                {
                    report.memo_hits += 1;
                } else {
                    report.memo_misses += 1;
                }
            }
            for rec in old.memos.values() {
                prev_nodes.extend(rec.target_nodes.iter().copied());
                prev_edges.extend(rec.target_edges.iter().copied());
            }
        } else {
            report.memo_misses = new_memos.len();
        }

        let mut curr_nodes = BTreeSet::new();
        let mut curr_edges = BTreeSet::new();
        for rec in new_memos.values() {
            curr_nodes.extend(rec.target_nodes.iter().copied());
            curr_edges.extend(rec.target_edges.iter().copied());
        }

        // Update entry BEFORE reference checks so `is_*_referenced_elsewhere` sees exact state.
        self.entries.insert(
            source_key.to_string(),
            SourceLineageEntry {
                source_key: source_key.to_string(),
                source_hash,
                last_synced: now,
                memos: new_memos,
            },
        );

        // Cascade-archive orphaned nodes (`prev_nodes \ curr_nodes`).
        let mut archived_nodes = BTreeSet::new();
        for nid in prev_nodes.difference(&curr_nodes).copied() {
            if self.is_node_referenced_elsewhere(nid, source_key) {
                report.shared_preserved += 1;
                continue;
            }
            if let Some(node) = store.node(nid) {
                if node.immutable {
                    report.immutable_protected += 1;
                    continue;
                }
                if node.status != NodeStatus::Archived {
                    if let Some(m) = store.node_mut(nid) {
                        m.status = NodeStatus::Archived;
                        m.temporal.close_valid(now);
                    }
                    archived_nodes.insert(nid);
                    report.nodes_orphaned_archived += 1;
                }
            }
        }

        // Cascade-close orphaned edges (`prev_edges \ curr_edges`) + edges incident to archived nodes.
        let mut candidate_edges: BTreeSet<EdgeId> =
            prev_edges.difference(&curr_edges).copied().collect();
        for &nid in &archived_nodes {
            candidate_edges.extend(store.incident_edges(nid).iter().copied());
        }
        for eid in candidate_edges {
            if curr_edges.contains(&eid) || self.is_edge_referenced_elsewhere(eid, source_key) {
                continue;
            }
            if let Some(edge) = store.edge(eid)
                && edge.temporal.valid_to.is_none()
            {
                if let Some(em) = store.edge_mut(eid) {
                    em.temporal.close_valid(now);
                }
                report.edges_orphaned_closed += 1;
            }
        }

        report
    }

    /// Reconciles all tracked sources missing from `present_sources`, cascading deterministic
    /// orphan deletion for every deleted file/source!
    pub fn reconcile_deleted_sources(
        &mut self,
        store: &mut HypergraphStore,
        present_sources: &BTreeSet<String>,
        now: Timestamp,
    ) -> Vec<LineageReconcileReport> {
        let missing: Vec<String> = self
            .entries
            .keys()
            .filter(|k| !present_sources.contains(*k))
            .cloned()
            .collect();

        let mut reports = Vec::with_capacity(missing.len());
        for src in missing {
            let mut rep = self.record_source_run(store, &src, 0, BTreeMap::new(), now);
            rep.source_deleted = true;
            self.entries.remove(&src);
            reports.push(rep);
        }
        reports
    }

    /// `CocoInsight`-style reverse lookup tracing `node_id` back to its generating source(s).
    #[must_use]
    pub fn inspect_node_lineage(
        &self,
        store: &HypergraphStore,
        node_id: NodeId,
    ) -> NodeLineageTrace {
        let title = store
            .node(node_id)
            .map_or_else(|| "<missing>".to_string(), |n| n.title.clone());
        let mut origins = Vec::new();
        for entry in self.entries.values() {
            for rec in entry.memos.values() {
                if rec.target_nodes.contains(&node_id) {
                    origins.push(LineageOrigin {
                        source_key: entry.source_key.clone(),
                        source_hash: entry.source_hash,
                        memo_key: rec.memo_key.clone(),
                        transform_stage: rec.transform_stage.clone(),
                        unit_hash: rec.content_hash,
                        last_synced: entry.last_synced,
                    });
                }
            }
        }

        let mut md = format!("# CocoInsight Lineage: `{node_id}` ({title})\n\n");
        if origins.is_empty() {
            md.push_str("- No tracked incremental source origins (manual or pre-lineage node).\n");
        } else {
            for o in &origins {
                let _ = writeln!(
                    md,
                    "- **{}** [stage=`{}`, memo=`{}`, unit_hash=`{:016x}`, synced=`{}`]",
                    o.source_key, o.transform_stage, o.memo_key, o.unit_hash, o.last_synced
                );
            }
        }

        NodeLineageTrace {
            node_id,
            title,
            origins,
            rendered: md,
        }
    }

    /// `CocoInsight`-style forward lookup previewing every exclusive vs shared target owned by `source_key`.
    #[must_use]
    pub fn preview_source_impact(&self, source_key: &str) -> SourceLineageImpact {
        let Some(entry) = self.entries.get(source_key) else {
            return SourceLineageImpact {
                source_key: source_key.to_string(),
                tracked: false,
                memo_units: 0,
                exclusive_nodes: Vec::new(),
                shared_nodes: Vec::new(),
                exclusive_edges: Vec::new(),
                rendered: format!(
                    "# CocoInsight Source Impact: `{source_key}`\n\n- Not tracked.\n"
                ),
            };
        };

        let mut all_nodes = BTreeSet::new();
        let mut all_edges = BTreeSet::new();
        for rec in entry.memos.values() {
            all_nodes.extend(rec.target_nodes.iter().copied());
            all_edges.extend(rec.target_edges.iter().copied());
        }

        let mut exclusive_nodes = Vec::new();
        let mut shared_nodes = Vec::new();
        for nid in all_nodes {
            if self.is_node_referenced_elsewhere(nid, source_key) {
                shared_nodes.push(nid);
            } else {
                exclusive_nodes.push(nid);
            }
        }
        let exclusive_edges: Vec<EdgeId> = all_edges
            .into_iter()
            .filter(|&eid| !self.is_edge_referenced_elsewhere(eid, source_key))
            .collect();

        let mut md = format!("# CocoInsight Source Impact: `{source_key}`\n\n");
        let _ = writeln!(
            md,
            "- **Memoized Units:** {} | **Exclusive Nodes:** {} | **Shared Nodes:** {} | **Exclusive Edges:** {}",
            entry.memos.len(),
            exclusive_nodes.len(),
            shared_nodes.len(),
            exclusive_edges.len()
        );

        SourceLineageImpact {
            source_key: source_key.to_string(),
            tracked: true,
            memo_units: entry.memos.len(),
            exclusive_nodes,
            shared_nodes,
            exclusive_edges,
            rendered: md,
        }
    }

    /// Serializes this lineage tracking table to deterministic [`JsonValue`] (Schema `v11`).
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let entries_arr: Vec<JsonValue> = self
            .entries
            .values()
            .map(|e| {
                let memos_arr: Vec<JsonValue> = e
                    .memos
                    .values()
                    .map(|m| {
                        JsonValue::object(vec![
                            ("memo_key", JsonValue::String(m.memo_key.clone())),
                            (
                                "content_hash",
                                JsonValue::String(format!("{:016x}", m.content_hash)),
                            ),
                            (
                                "transform_stage",
                                JsonValue::String(m.transform_stage.clone()),
                            ),
                            (
                                "target_nodes",
                                JsonValue::Array(
                                    m.target_nodes
                                        .iter()
                                        .map(|n| JsonValue::Number(n.raw() as f64))
                                        .collect(),
                                ),
                            ),
                            (
                                "target_edges",
                                JsonValue::Array(
                                    m.target_edges
                                        .iter()
                                        .map(|ed| JsonValue::Number(ed.raw() as f64))
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect();
                JsonValue::object(vec![
                    ("source_key", JsonValue::String(e.source_key.clone())),
                    (
                        "source_hash",
                        JsonValue::String(format!("{:016x}", e.source_hash)),
                    ),
                    ("last_synced", JsonValue::Number(e.last_synced.raw() as f64)),
                    ("memos", JsonValue::Array(memos_arr)),
                ])
            })
            .collect();
        JsonValue::object(vec![("entries", JsonValue::Array(entries_arr))])
    }

    /// Decodes a [`LineageTrackingTable`] from deterministic [`JsonValue`] (Schema `v11`).
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Option<Self> {
        let arr = val.field("entries")?.as_array()?;
        let mut table = Self::new();
        for item in arr {
            let source_key = item.field("source_key")?.as_str()?.to_string();
            let source_hash = item
                .field("source_hash")
                .and_then(JsonValue::as_str)
                .and_then(|h| u64::from_str_radix(h, 16).ok())
                .unwrap_or(0);
            let last_synced = Timestamp(
                item.field("last_synced")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let mut memos = BTreeMap::new();
            if let Some(marr) = item.field("memos").and_then(JsonValue::as_array) {
                for mv in marr {
                    let Some(memo_key) = mv.field("memo_key").and_then(JsonValue::as_str) else {
                        continue;
                    };
                    let content_hash = mv
                        .field("content_hash")
                        .and_then(JsonValue::as_str)
                        .and_then(|h| u64::from_str_radix(h, 16).ok())
                        .unwrap_or(0);
                    let transform_stage = mv
                        .field("transform_stage")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("file")
                        .to_string();
                    let target_nodes = mv
                        .field("target_nodes")
                        .and_then(JsonValue::as_array)
                        .map_or_default(|na| {
                            na.iter()
                                .filter_map(JsonValue::as_u64)
                                .map(NodeId)
                                .collect()
                        });
                    let target_edges = mv
                        .field("target_edges")
                        .and_then(JsonValue::as_array)
                        .map_or_default(|ea| {
                            ea.iter()
                                .filter_map(JsonValue::as_u64)
                                .map(EdgeId)
                                .collect()
                        });
                    memos.insert(
                        memo_key.to_string(),
                        SourceMemoRecord {
                            memo_key: memo_key.to_string(),
                            content_hash,
                            transform_stage,
                            target_nodes,
                            target_edges,
                        },
                    );
                }
            }
            table.entries.insert(
                source_key.clone(),
                SourceLineageEntry {
                    source_key,
                    source_hash,
                    last_synced,
                    memos,
                },
            );
        }
        Some(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BiTemporal, EdgeKind, NodeDraft, NodeKind, Opinion, Participant, ParticipantRole,
    };

    #[test]
    fn lineage_table_memoizes_unchanged_units_and_cascades_exact_orphan_deletes() {
        let mut store = HypergraphStore::new();
        let mut table = LineageTrackingTable::new();
        let now = Timestamp(100);

        let fn_a = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "verify_sig",
            "fn verify_sig() -> bool { true }",
            now,
        ));
        let fn_b = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "legacy_hash",
            "fn legacy_hash() -> u64 { 0 }",
            now,
        ));
        let shared = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "AuthError",
            "enum AuthError { Denied }",
            now,
        ));
        let immut = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Audit Invariant",
                "Never disable signature checks.",
                now,
            )
            .with_immutable(true),
        );
        let e_b = store
            .add_hyperedge(
                EdgeKind::CodeDefines,
                "defines",
                vec![
                    Participant::new(shared, ParticipantRole::Subject),
                    Participant::new(fn_b, ParticipantRole::Object),
                ],
                1.0,
                Opinion::from_source(crate::model::SourceTrust::VerifiedTest, 0.9),
                BiTemporal::new(now, now),
            )
            .expect("edge");

        let mut memos_a = BTreeMap::new();
        memos_a.insert(
            "sym:verify_sig".to_string(),
            SourceMemoRecord {
                memo_key: "sym:verify_sig".to_string(),
                content_hash: 111,
                transform_stage: "code_symbol".to_string(),
                target_nodes: vec![fn_a],
                target_edges: Vec::new(),
            },
        );
        memos_a.insert(
            "sym:legacy_hash".to_string(),
            SourceMemoRecord {
                memo_key: "sym:legacy_hash".to_string(),
                content_hash: 222,
                transform_stage: "code_symbol".to_string(),
                target_nodes: vec![fn_b],
                target_edges: vec![e_b],
            },
        );
        memos_a.insert(
            "sym:AuthError".to_string(),
            SourceMemoRecord {
                memo_key: "sym:AuthError".to_string(),
                content_hash: 333,
                transform_stage: "code_symbol".to_string(),
                target_nodes: vec![shared],
                target_edges: Vec::new(),
            },
        );
        memos_a.insert(
            "claim:audit".to_string(),
            SourceMemoRecord {
                memo_key: "claim:audit".to_string(),
                content_hash: 444,
                transform_stage: "claim".to_string(),
                target_nodes: vec![immut],
                target_edges: Vec::new(),
            },
        );
        table.record_source_run(&mut store, "src/auth.rs", 10, memos_a, now);

        // Another file ALSO references `shared`!
        let mut memos_other = BTreeMap::new();
        memos_other.insert(
            "sym:AuthError".to_string(),
            SourceMemoRecord {
                memo_key: "sym:AuthError".to_string(),
                content_hash: 333,
                transform_stage: "code_symbol".to_string(),
                target_nodes: vec![shared],
                target_edges: Vec::new(),
            },
        );
        table.record_source_run(&mut store, "src/errors.rs", 20, memos_other, now);

        // Memoization hit check!
        assert!(
            table
                .lookup_memo(&store, "src/auth.rs", "sym:verify_sig", 111)
                .is_some()
        );
        assert!(
            table
                .lookup_memo(&store, "src/auth.rs", "sym:verify_sig", 999)
                .is_none()
        );

        // Update `src/auth.rs`: keep `verify_sig` identical, REMOVE `legacy_hash`, `AuthError`, and `audit`!
        let mut memos_a2 = BTreeMap::new();
        memos_a2.insert(
            "sym:verify_sig".to_string(),
            SourceMemoRecord {
                memo_key: "sym:verify_sig".to_string(),
                content_hash: 111,
                transform_stage: "code_symbol".to_string(),
                target_nodes: vec![fn_a],
                target_edges: Vec::new(),
            },
        );
        let rep = table.record_source_run(&mut store, "src/auth.rs", 11, memos_a2, Timestamp(200));
        assert_eq!(rep.memo_hits, 1);
        assert_eq!(rep.nodes_orphaned_archived, 1); // `fn_b` archived!
        assert_eq!(rep.edges_orphaned_closed, 1); // `e_b` closed!
        assert_eq!(rep.shared_preserved, 1); // `shared` kept because `src/errors.rs` still references it!
        assert_eq!(rep.immutable_protected, 1); // `immut` shielded!
        assert_eq!(store.node(fn_b).expect("b").status, NodeStatus::Archived);
        assert_eq!(store.node(shared).expect("s").status, NodeStatus::Active);
        assert_eq!(store.node(immut).expect("i").status, NodeStatus::Active);
        assert!(store.edge(e_b).expect("eb").temporal.valid_to.is_some());

        // Inspect lineage (`CocoInsight` reverse + forward)!
        let trace = table.inspect_node_lineage(&store, fn_a);
        assert_eq!(trace.origins.len(), 1);
        assert_eq!(trace.origins[0].source_key, "src/auth.rs");
        let impact = table.preview_source_impact("src/auth.rs");
        assert_eq!(impact.exclusive_nodes, vec![fn_a]);

        // Now delete `src/auth.rs` completely -> `fn_a` gets archived!
        let present: BTreeSet<String> = ["src/errors.rs".to_string()].into_iter().collect();
        let del_reps = table.reconcile_deleted_sources(&mut store, &present, Timestamp(300));
        assert_eq!(del_reps.len(), 1);
        assert!(del_reps[0].source_deleted);
        assert_eq!(store.node(fn_a).expect("a").status, NodeStatus::Archived);
        assert!(!table.entries.contains_key("src/auth.rs"));
    }
}
