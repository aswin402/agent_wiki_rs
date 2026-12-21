//! Implicit PMI-Normalized **`CO_ACCESSED` Associative Graph** & Incremental Write-Time
//! **`ConsolidationQueue`** (`rendro/sediment`-inspired, 100% pure-`std` safe Rust, 0 crates).
//!
//! 1. **PMI-Normalized Co-Access Plasticity (`CoAccessTracker`):** Records co-retrieved node pairs
//!    across ordinary `search`/`get_nodes` calls, scores pairs by Pointwise Mutual Information
//!    $\text{PMI}(A, B) = \ln \frac{P(A,B)}{P(A)P(B)}$ (automatically suppressing noisy ubiquitous
//!    hub nodes!), and promotes recurring genuine pairs into `EdgeKind::CoAccessed` hyperedges
//!    that feed straight into Conjunctive Heat Kernel Diffusion.
//! 2. **Write-Time `ConsolidationQueue`:** Flags near-duplicate and potential-conflict pairs at
//!    write time in $O(k)$ so offline `Dream` / `consolidate` drains queued candidates in $O(Q)$
//!    instead of scanning all $O(N^2)$ pairs while strictly respecting `immutable` locks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::{
    BiTemporal, EdgeKind, NodeId, NodeStatus, Opinion, Participant, ParticipantRole, Timestamp,
};
use crate::retrieval::tokenizer::{char_trigram_weights, sparse_cosine};

const MAX_TRACKED_PAIRS: usize = 8_192;

/// Configuration for [`promote_co_accessed_edges`].
#[derive(Debug, Clone)]
pub struct CoAccessConfig {
    /// Minimum co-retrieval count before promoting a pair into an `EdgeKind::CoAccessed` edge (default `3`).
    pub min_co_access: u32,
    /// Minimum Pointwise Mutual Information $\ln \frac{P(A,B)}{P(A)P(B)}$ to filter out hub noise (default `0.15`).
    pub min_pmi: f64,
    /// Maximum edge weight assigned to a promoted `CoAccessed` edge (default `1.60`).
    pub max_edge_weight: f64,
}

impl Default for CoAccessConfig {
    fn default() -> Self {
        Self {
            min_co_access: 3,
            min_pmi: 0.15,
            max_edge_weight: 1.60,
        }
    }
}

/// Bounded pairwise co-retrieval frequency & PMI tracker stored on [`HypergraphStore`].
#[derive(Debug, Clone, Default)]
pub struct CoAccessTracker {
    /// Total retrieval/hydration batches observed.
    pub total_events: u64,
    /// Individual node appearance counts.
    pub node_hits: BTreeMap<NodeId, u32>,
    /// Canonical unordered pair co-occurrence counts (`min(a, b), max(a, b)`).
    pub pair_hits: BTreeMap<(NodeId, NodeId), u32>,
}

impl CoAccessTracker {
    /// Creates an empty tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no retrieval events have been recorded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_events == 0 && self.pair_hits.is_empty()
    }

    /// Records a batch of co-retrieved or co-hydrated nodes (capped to top 8 unique IDs per event).
    pub fn record_batch(&mut self, ids: &[NodeId]) {
        let mut unique: Vec<NodeId> = Vec::with_capacity(ids.len().min(8));
        for &id in ids {
            if !unique.contains(&id) {
                unique.push(id);
                if unique.len() >= 8 {
                    break;
                }
            }
        }
        if unique.is_empty() {
            return;
        }
        self.total_events = self.total_events.saturating_add(1);
        for &id in &unique {
            *self.node_hits.entry(id).or_insert(0) += 1;
        }
        for i in 0..unique.len() {
            for j in (i + 1)..unique.len() {
                let pair = if unique[i] < unique[j] {
                    (unique[i], unique[j])
                } else {
                    (unique[j], unique[i])
                };
                *self.pair_hits.entry(pair).or_insert(0) += 1;
            }
        }
        // Keep bounded memory footprint on long-running agents.
        if self.pair_hits.len() > MAX_TRACKED_PAIRS {
            let mut entries: Vec<((NodeId, NodeId), u32)> =
                self.pair_hits.iter().map(|(&k, &v)| (k, v)).collect();
            entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            entries.truncate(MAX_TRACKED_PAIRS / 2);
            self.pair_hits = entries.into_iter().collect();
        }
    }

    /// Computes exact Pointwise Mutual Information $\text{PMI}(a, b) = \ln \frac{P(a,b)}{P(a) P(b)}$.
    /// Returns `0.0` when either node or the pair has zero observations.
    #[must_use]
    pub fn pmi(&self, a: NodeId, b: NodeId) -> f64 {
        if self.total_events == 0 || a == b {
            return 0.0;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        let Some(&c_ab) = self.pair_hits.get(&pair) else {
            return 0.0;
        };
        let c_a = self.node_hits.get(&a).copied().unwrap_or(0);
        let c_b = self.node_hits.get(&b).copied().unwrap_or(0);
        if c_ab == 0 || c_a == 0 || c_b == 0 {
            return 0.0;
        }
        let t = self.total_events as f64;
        let num = f64::from(c_ab) * t;
        let den = f64::from(c_a) * f64::from(c_b);
        (num / den).ln()
    }

    /// Serializes this tracker losslessly to [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let hits: Vec<JsonValue> = self
            .node_hits
            .iter()
            .map(|(id, &c)| {
                JsonValue::Array(vec![
                    JsonValue::Number(id.raw() as f64),
                    JsonValue::Number(f64::from(c)),
                ])
            })
            .collect();
        let pairs: Vec<JsonValue> = self
            .pair_hits
            .iter()
            .map(|((a, b), &c)| {
                JsonValue::Array(vec![
                    JsonValue::Number(a.raw() as f64),
                    JsonValue::Number(b.raw() as f64),
                    JsonValue::Number(f64::from(c)),
                ])
            })
            .collect();
        JsonValue::object(vec![
            ("total_events", JsonValue::Number(self.total_events as f64)),
            ("node_hits", JsonValue::Array(hits)),
            ("pair_hits", JsonValue::Array(pairs)),
        ])
    }

    /// Restores a [`CoAccessTracker`] from a persisted [`JsonValue`].
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Option<Self> {
        let total_events = val
            .field("total_events")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let mut node_hits = BTreeMap::new();
        if let Some(arr) = val.field("node_hits").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(a) = item.as_array()
                    && a.len() == 2
                    && let (Some(id), Some(c)) = (a[0].as_u64(), a[1].as_u64())
                {
                    node_hits.insert(NodeId(id), c as u32);
                }
            }
        }
        let mut pair_hits = BTreeMap::new();
        if let Some(arr) = val.field("pair_hits").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(a) = item.as_array()
                    && a.len() == 3
                    && let (Some(x), Some(y), Some(c)) =
                        (a[0].as_u64(), a[1].as_u64(), a[2].as_u64())
                {
                    let (lo, hi) = if x < y { (x, y) } else { (y, x) };
                    pair_hits.insert((NodeId(lo), NodeId(hi)), c as u32);
                }
            }
        }
        Some(Self {
            total_events,
            node_hits,
            pair_hits,
        })
    }
}

/// Summary returned by [`promote_co_accessed_edges`].
#[derive(Debug, Clone)]
pub struct CoAccessPromoteReport {
    /// New `EdgeKind::CoAccessed` edges materialized.
    pub edges_created: usize,
    /// Existing `CoAccessed` edges strengthened.
    pub edges_strengthened: usize,
    /// Pairs suppressed because PMI fell below `cfg.min_pmi` (noisy hubs!).
    pub hub_pairs_suppressed: usize,
    /// Markdown summary.
    pub rendered: String,
}

/// Materializes recurring, PMI-validated co-accessed node pairs into `EdgeKind::CoAccessed`
/// hyperedges so Conjunctive Heat Kernel Diffusion discovers hidden zero-overlap links automatically!
pub fn promote_co_accessed_edges(
    store: &mut HypergraphStore,
    cfg: &CoAccessConfig,
    now: Timestamp,
) -> CoAccessPromoteReport {
    let candidates: Vec<(NodeId, NodeId, u32, f64)> = store
        .co_access()
        .pair_hits
        .iter()
        .filter(|&(_, &cnt)| cnt >= cfg.min_co_access)
        .map(|(&(a, b), &cnt)| (a, b, cnt, store.co_access().pmi(a, b)))
        .collect();

    let mut edges_created = 0_usize;
    let mut edges_strengthened = 0_usize;
    let mut hub_pairs_suppressed = 0_usize;

    for (a, b, cnt, pmi) in candidates {
        if pmi < cfg.min_pmi {
            hub_pairs_suppressed += 1;
            continue;
        }
        let both_active = store.node(a).is_some_and(|n| {
            n.status == NodeStatus::Active && !store.governance().is_node_revoked(a)
        }) && store.node(b).is_some_and(|n| {
            n.status == NodeStatus::Active && !store.governance().is_node_revoked(b)
        });
        if !both_active {
            continue;
        }

        let target_weight = (0.75 + 0.35 * pmi.clamp(0.0, 2.5) + 0.05 * f64::from(cnt))
            .clamp(0.80, cfg.max_edge_weight);

        // Check whether a CoAccessed edge already links (a, b).
        let existing_eid = store.incident_edges(a).iter().copied().find(|&eid| {
            store.edge(eid).is_some_and(|e| {
                e.kind == EdgeKind::CoAccessed
                    && e.participants.len() == 2
                    && e.participants.iter().any(|p| p.node == b)
            })
        });

        if let Some(eid) = existing_eid {
            if let Some(edge) = store.edge_mut(eid)
                && target_weight > edge.base_weight + 1e-6
            {
                edge.base_weight = target_weight;
                edges_strengthened += 1;
            }
        } else if store
            .add_hyperedge(
                EdgeKind::CoAccessed,
                format!("co_accessed:pmi={pmi:.2}"),
                vec![
                    Participant::new(a, ParticipantRole::Member),
                    Participant::new(b, ParticipantRole::Member),
                ],
                target_weight,
                Opinion::default(),
                BiTemporal::at(now),
            )
            .is_ok()
        {
            edges_created += 1;
        }
    }

    let rendered = format!(
        "Co-Access Promotion: +{edges_created} new `CoAccessed` edges, ~{edges_strengthened} strengthened, {hub_pairs_suppressed} low-PMI hub pair(s) suppressed.\n"
    );
    CoAccessPromoteReport {
        edges_created,
        edges_strengthened,
        hub_pairs_suppressed,
        rendered,
    }
}

/// Kind of incremental write-time consolidation candidate queued on insert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsolidationKind {
    /// High trigram similarity suggesting redundant near-duplicate memory.
    NearDuplicate,
    /// Shared active `ClaimKey` slot with incompatible values.
    PotentialConflict,
}

/// Queued pair awaiting $O(Q)$ consolidation in [`drain_consolidation_queue`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConsolidationCandidate {
    /// Newly written node ID.
    pub incoming_id: NodeId,
    /// Matching existing active node ID.
    pub existing_id: NodeId,
    /// Lexical similarity or conflict score in `[0, 1]`.
    pub score: f64,
    /// Candidate classification.
    pub kind: ConsolidationKind,
    /// Timestamp when queued.
    pub queued_at: Timestamp,
}

/// Write-time incremental near-duplicate & conflict candidate queue (`sediment`-inspired).
#[derive(Debug, Clone, Default)]
pub struct ConsolidationQueue {
    /// Pending candidates waiting to be drained.
    pub pending: Vec<ConsolidationCandidate>,
}

impl ConsolidationQueue {
    /// Creates an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of pending consolidation candidates.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.pending.len()
    }

    /// Returns `true` if no candidates are queued.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// Summary returned by [`drain_consolidation_queue`].
#[derive(Debug, Clone)]
pub struct ConsolidationDrainReport {
    /// Pending queue items inspected.
    pub candidates_processed: usize,
    /// Near-duplicate nodes fused via Subjective Logic & superseded.
    pub duplicates_merged: usize,
    /// Potential conflict pairs wired with `Contradicts` hyperedges.
    pub conflicts_flagged: usize,
    /// Pairs skipped because one node was `immutable`, inactive, or revoked.
    pub skipped_protected: usize,
    /// Markdown summary.
    pub rendered: String,
}

/// Scans active peer nodes of the same kind for near-duplicates (`trigram_cosine >= dup_threshold`)
/// or claim conflicts with `new_id` and appends them to `store.consolidation_queue()`.
pub fn enqueue_consolidation_candidates(
    store: &mut HypergraphStore,
    new_id: NodeId,
    dup_threshold: f64,
    now: Timestamp,
) -> usize {
    let Some(new_node) = store.node(new_id).cloned() else {
        return 0;
    };
    if new_node.status != NodeStatus::Active {
        return 0;
    }
    let new_tris = char_trigram_weights(&format!("{} {}", new_node.title, new_node.content.full));
    let mut found = Vec::new();

    for peer in store.nodes() {
        if peer.id == new_id || peer.status != NodeStatus::Active || peer.kind != new_node.kind {
            continue;
        }
        if peer.project_scope != new_node.project_scope {
            continue;
        }
        if let (Some(c1), Some(c2)) = (&new_node.claim_key, &peer.claim_key)
            && c1.conflicts_with(c2)
        {
            found.push(ConsolidationCandidate {
                incoming_id: new_id,
                existing_id: peer.id,
                score: new_node.opinion.opposition_conflict(peer.opinion),
                kind: ConsolidationKind::PotentialConflict,
                queued_at: now,
            });
            continue;
        }
        let peer_tris = char_trigram_weights(&format!("{} {}", peer.title, peer.content.full));
        let sim = sparse_cosine(&new_tris, &peer_tris);
        if sim >= dup_threshold {
            found.push(ConsolidationCandidate {
                incoming_id: new_id,
                existing_id: peer.id,
                score: sim,
                kind: ConsolidationKind::NearDuplicate,
                queued_at: now,
            });
        }
    }

    let q = store.consolidation_queue_mut();
    let existing_pairs: BTreeSet<(NodeId, NodeId)> = q
        .pending
        .iter()
        .map(|c| {
            if c.incoming_id < c.existing_id {
                (c.incoming_id, c.existing_id)
            } else {
                (c.existing_id, c.incoming_id)
            }
        })
        .collect();
    let mut added = 0_usize;
    for cand in found {
        let key = if cand.incoming_id < cand.existing_id {
            (cand.incoming_id, cand.existing_id)
        } else {
            (cand.existing_id, cand.incoming_id)
        };
        if !existing_pairs.contains(&key) {
            q.pending.push(cand);
            added += 1;
        }
    }
    added
}

/// Drains `store.consolidation_queue()` in $O(Q)$ time, fusing near-duplicates via Subjective Logic
/// (always keeping `immutable` / higher-trust nodes intact) and wiring `Contradicts` edges on conflicts!
pub fn drain_consolidation_queue(
    store: &mut HypergraphStore,
    now: Timestamp,
) -> ConsolidationDrainReport {
    let pending = std::mem::take(&mut store.consolidation_queue_mut().pending);
    let candidates_processed = pending.len();
    let mut duplicates_merged = 0_usize;
    let mut conflicts_flagged = 0_usize;
    let mut skipped_protected = 0_usize;

    for cand in pending {
        let (Some(a), Some(b)) = (
            store.node(cand.existing_id).cloned(),
            store.node(cand.incoming_id).cloned(),
        ) else {
            skipped_protected += 1;
            continue;
        };
        if a.status != NodeStatus::Active || b.status != NodeStatus::Active {
            skipped_protected += 1;
            continue;
        }

        match cand.kind {
            ConsolidationKind::NearDuplicate => {
                // Respect immutable lock: never supersede an immutable node!
                if a.immutable && b.immutable {
                    skipped_protected += 1;
                    continue;
                }
                let (keep_id, drop_id, drop_op, drop_tags) = if a.immutable
                    || (!b.immutable
                        && a.opinion.epistemic_strength() >= b.opinion.epistemic_strength())
                {
                    (a.id, b.id, b.opinion, b.tags)
                } else {
                    (b.id, a.id, a.opinion, a.tags)
                };

                if let Some(keeper) = store.node_mut(keep_id) {
                    keeper.opinion = keeper.opinion.cumulative_fuse(drop_op);
                    keeper.actr.record_access(now);
                    for t in drop_tags {
                        if !keeper.tags.contains(&t) {
                            keeper.tags.push(t);
                        }
                    }
                    keeper.version = keeper.version.saturating_add(1);
                }
                if let Some(dropped) = store.node_mut(drop_id) {
                    dropped.status = NodeStatus::Superseded;
                    dropped.temporal.close_tx(now);
                }
                let _ = store.add_hyperedge(
                    EdgeKind::Supersedes,
                    format!("queue_dedup:{drop_id}->{keep_id}"),
                    vec![
                        Participant::new(drop_id, ParticipantRole::Older),
                        Participant::new(keep_id, ParticipantRole::Newer),
                    ],
                    1.0,
                    drop_op,
                    BiTemporal::at(now),
                );
                duplicates_merged += 1;
            }
            ConsolidationKind::PotentialConflict => {
                let already_linked = store.incident_edges(a.id).iter().any(|&eid| {
                    store.edge(eid).is_some_and(|e| {
                        e.kind == EdgeKind::Contradicts
                            && e.participants.iter().any(|p| p.node == b.id)
                    })
                });
                if !already_linked {
                    let _ = store.add_hyperedge(
                        EdgeKind::Contradicts,
                        "queue_conflict",
                        vec![
                            Participant::new(a.id, ParticipantRole::Subject),
                            Participant::new(b.id, ParticipantRole::Object),
                        ],
                        1.0,
                        a.opinion,
                        BiTemporal::at(now),
                    );
                    conflicts_flagged += 1;
                }
            }
        }
    }

    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "Consolidation Queue Drained: processed={candidates_processed}, duplicates_merged={duplicates_merged}, conflicts_flagged={conflicts_flagged}, skipped_protected={skipped_protected}"
    );
    ConsolidationDrainReport {
        candidates_processed,
        duplicates_merged,
        conflicts_flagged,
        skipped_protected,
        rendered,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, NodeKind, SourceTrust};

    #[test]
    fn pmi_promotes_genuine_pair_and_suppresses_ubiquitous_hub() {
        let now = Timestamp(500);
        let mut store = HypergraphStore::new();
        let hub = store.insert_raw_node(NodeDraft::new(
            NodeKind::WikiPage,
            "Global Hub",
            "Index overview",
            now,
        ));
        let a = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Quasar Wire",
            "Binary framing spec",
            now,
        ));
        let b = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Helios Table",
            "Opcode lookup map",
            now,
        ));
        for _ in 0..4 {
            store.record_co_access_quiet(&[hub, a, b]);
        }
        for i in 0..8 {
            let d = store.insert_raw_node(NodeDraft::new(
                NodeKind::Fact,
                format!("Distractor {i}"),
                "Unrelated note",
                now,
            ));
            store.record_co_access_quiet(&[hub, d]);
        }
        assert!(store.co_access().pmi(a, b) > 0.5);
        assert!(store.co_access().pmi(hub, a) <= 0.01);
        let rep = promote_co_accessed_edges(&mut store, &CoAccessConfig::default(), now);
        assert_eq!(rep.edges_created, 1);
        assert!(rep.hub_pairs_suppressed >= 2);
    }

    #[test]
    fn consolidation_queue_merges_duplicate_and_respects_immutable() {
        let now = Timestamp(600);
        let mut store = HypergraphStore::new();
        let a = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "WAL Fsync Rule",
                "Always flush WAL header before reporting durable write.",
                now,
            )
            .with_trust(SourceTrust::AgentObserved, 0.70)
            .with_immutable(true),
        );
        let b = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "WAL Fsync Rule",
                "Always flush WAL header before reporting durable write!",
                Timestamp(610),
            )
            .with_trust(SourceTrust::VerifiedTest, 0.99),
        );
        let queued = enqueue_consolidation_candidates(&mut store, b, 0.80, Timestamp(615));
        assert_eq!(queued, 1);
        let drained = drain_consolidation_queue(&mut store, Timestamp(620));
        assert_eq!(drained.duplicates_merged, 1);
        assert_eq!(store.node(a).map(|n| n.status), Some(NodeStatus::Active));
        assert_eq!(
            store.node(b).map(|n| n.status),
            Some(NodeStatus::Superseded)
        );
    }
}
