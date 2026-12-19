//! Formal Bi-Temporal AGM Belief Revision powered by Subjective Logic.
//!
//! Handles four formal belief operations on structured claims:
//! - **Corroboration**: cumulative belief fusion (`ω_1 ⊕ ω_2`) without duplicate nodes.
//! - **Belief Update** (world changed, `new.valid_from > old.valid_from`): closes old `valid_to`,
//!   adds `Supersedes` hyperedge, preserves full point-in-time historical truth.
//! - **Belief Revision** (overlapping validity, conflicting value): compares Subjective Logic
//!   epistemic strength + source trust authority to either supersede, quarantine (`Disputed`),
//!   or flag an explicit ambiguous [`ConflictAlert`].
//! - **Contraction**: retracts an active belief cleanly at transaction time.

use crate::error::Result;
use crate::graph::HypergraphStore;
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeStatus, Opinion, Participant, ParticipantRole,
    Timestamp,
};

/// Dominance threshold required for one conflicting belief to supersede another outright.
const EPISTEMIC_DOMINANCE_MARGIN: f64 = 0.10;
/// Minimum dominance gap by which an entrenched high-trust fact rejects a low-trust update.
const ANTI_POISON_TRUST_GAP: u8 = 2;

/// Classification of the AGM operation performed during [`retain_node`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetainAction {
    /// Novel node inserted cleanly (`AGM Expand`).
    Expanded,
    /// Identical active claim found; opinions cumulatively fused (`ω_1 ⊕ ω_2`).
    Corroborated,
    /// Real-world state progressed; old claim's `valid_to` closed (`Belief Update`).
    UpdatedTemporal,
    /// Retroactive or stronger evidence overrode conflicting belief (`AGM Revise`).
    RevisedOverride,
    /// Weak conflicting claim quarantined as `Disputed` to protect higher-trust truth.
    QuarantinedDisputed,
    /// Comparable-strength conflict kept active with explicit conflict warning.
    FlaggedConflict,
}

/// Explicit unresolved epistemic conflict surfaced to the agent harness.
#[derive(Debug, Clone, PartialEq)]
pub struct ConflictAlert {
    /// Canonical claim slot `(subject::predicate::scope)`.
    pub slot_id: String,
    /// Existing active claim node.
    pub existing_node: NodeId,
    /// Newly retained conflicting claim node.
    pub incoming_node: NodeId,
    /// Subjective Logic opposition conflict score in `[0, 1]`.
    pub conflict_score: f64,
    /// Human-readable summary of the competing values.
    pub summary: String,
}

/// Result returned by [`retain_node`].
#[derive(Debug, Clone, PartialEq)]
pub struct RetainOutcome {
    /// ID of the created or corroborated node.
    pub node_id: NodeId,
    /// AGM belief operation applied.
    pub action: RetainAction,
    /// IDs of prior nodes closed or superseded by this retention.
    pub superseded_nodes: Vec<NodeId>,
    /// Optional conflict alert if beliefs remain in epistemic tension.
    pub conflict: Option<ConflictAlert>,
}

/// Retains a node into the hypergraph using bi-temporal AGM belief revision and Subjective Logic.
pub fn retain_node(store: &mut HypergraphStore, draft: NodeDraft) -> Result<RetainOutcome> {
    let Some(incoming_claim) = draft.claim_key.clone() else {
        let id = store.insert_raw_node(draft);
        return Ok(RetainOutcome {
            node_id: id,
            action: RetainAction::Expanded,
            superseded_nodes: Vec::new(),
            conflict: None,
        });
    };

    let slot_id = incoming_claim.slot_id();
    let incoming_opinion = Opinion::from_source(draft.source_trust, draft.confidence);
    let incoming_temporal = BiTemporal::new(draft.valid_from, draft.tx_time);

    // Inspect active (non-retracted) claims sharing the exact same canonical slot.
    let existing_ids: Vec<NodeId> = store
        .facts_in_slot(&slot_id)
        .iter()
        .copied()
        .filter(|&id| {
            store
                .node(id)
                .is_some_and(|n| n.status == NodeStatus::Active && n.temporal.tx_to.is_none())
        })
        .collect();

    if existing_ids.is_empty() {
        let id = store.insert_raw_node(draft);
        return Ok(RetainOutcome {
            node_id: id,
            action: RetainAction::Expanded,
            superseded_nodes: Vec::new(),
            conflict: None,
        });
    }

    // Step 1: Check for exact corroboration (same slot & same value with overlapping validity).
    for &eid in &existing_ids {
        let same_value_and_overlaps = store.node(eid).is_some_and(|existing| {
            existing
                .claim_key
                .as_ref()
                .is_some_and(|c| c.corroborates(&incoming_claim))
                && existing.temporal.valid_overlaps(&incoming_temporal)
        });
        if same_value_and_overlaps {
            if let Some(existing) = store.node_mut(eid) {
                existing.opinion = existing.opinion.cumulative_fuse(incoming_opinion);
                existing.actr.record_access(draft.tx_time);
                if draft.source_trust.authority_rank() > existing.source_trust.authority_rank() {
                    existing.source_trust = draft.source_trust;
                }
                existing.version = existing.version.saturating_add(1);
            }
            return Ok(RetainOutcome {
                node_id: eid,
                action: RetainAction::Corroborated,
                superseded_nodes: Vec::new(),
                conflict: None,
            });
        }
    }

    // Step 2: Conflicting value(s) in the same slot — distinguish Belief Update vs Belief Revision.
    let mut superseded_nodes = Vec::new();
    let mut quarantined = false;
    let mut flagged_conflict: Option<(NodeId, f64, String)> = None;
    let mut is_temporal_update = false;

    for &eid in &existing_ids {
        let Some((old_temporal, old_opinion, old_trust, old_val)) = store.node(eid).map(|n| {
            (
                n.temporal,
                n.opinion,
                n.source_trust,
                n.claim_key
                    .as_ref()
                    .map_or_else(String::new, |c| c.value.clone()),
            )
        }) else {
            continue;
        };

        // Case A: World-state temporal progression (new fact starts strictly later than old fact).
        if draft.valid_from.0 > old_temporal.valid_from.0 && old_temporal.valid_to.is_none() {
            // Anti-poisoning guard: prevent low-trust rumors from overwriting authoritative verified truth.
            let trust_gap = old_trust
                .authority_rank()
                .saturating_sub(draft.source_trust.authority_rank());
            if trust_gap >= ANTI_POISON_TRUST_GAP
                && old_opinion.epistemic_strength() > incoming_opinion.epistemic_strength() + 0.25
            {
                quarantined = true;
                let cscore = old_opinion.opposition_conflict(incoming_opinion);
                flagged_conflict = Some((
                    eid,
                    cscore,
                    format!(
                        "{slot_id}: low-trust '{}' quarantined against verified '{}'",
                        incoming_claim.value, old_val
                    ),
                ));
                continue;
            }
            if let Some(old_node) = store.node_mut(eid) {
                old_node.temporal.close_valid(draft.valid_from);
                old_node.status = NodeStatus::Superseded;
            }
            superseded_nodes.push(eid);
            is_temporal_update = true;
            continue;
        }

        // Case B: Simultaneous or retroactive contradiction (overlapping valid time).
        if old_temporal.valid_overlaps(&incoming_temporal) {
            let new_score = incoming_opinion.epistemic_strength()
                + 0.03 * f64::from(draft.source_trust.authority_rank());
            let old_score =
                old_opinion.epistemic_strength() + 0.03 * f64::from(old_trust.authority_rank());

            if new_score > old_score + EPISTEMIC_DOMINANCE_MARGIN {
                // AGM Revision: incoming stronger evidence supersedes old belief.
                if let Some(old_node) = store.node_mut(eid) {
                    old_node.temporal.close_tx(draft.tx_time);
                    old_node.status = NodeStatus::Superseded;
                }
                superseded_nodes.push(eid);
            } else if old_score > new_score + EPISTEMIC_DOMINANCE_MARGIN {
                // Quarantine weaker incoming contradiction.
                quarantined = true;
                let cscore = old_opinion.opposition_conflict(incoming_opinion);
                flagged_conflict = Some((
                    eid,
                    cscore,
                    format!(
                        "{slot_id}: weaker claim '{}' quarantined vs '{}'",
                        incoming_claim.value, old_val
                    ),
                ));
            } else {
                // Genuine epistemic ambiguity: penalize both and surface explicit conflict alert.
                if let Some(old_node) = store.node_mut(eid) {
                    old_node.opinion = old_node.opinion.penalize_contradiction(incoming_opinion);
                }
                let cscore = old_opinion.opposition_conflict(incoming_opinion);
                flagged_conflict = Some((
                    eid,
                    cscore,
                    format!(
                        "{slot_id}: competing claims '{}' vs '{}'",
                        old_val, incoming_claim.value
                    ),
                ));
            }
        }
    }

    let tx_time = draft.tx_time;
    let mut final_draft = draft;
    if quarantined {
        final_draft.status = NodeStatus::Disputed;
    }
    let new_id = store.insert_raw_node(final_draft);

    // If ambiguous conflict, soften the newly inserted node's opinion symmetrically.
    if !quarantined
        && let Some((existing_id, _, _)) = &flagged_conflict
        && let Some(existing_op) = store.node(*existing_id).map(|n| n.opinion)
        && let Some(new_node) = store.node_mut(new_id)
    {
        new_node.opinion = new_node.opinion.penalize_contradiction(existing_op);
    }

    // Wire explicit AGM provenance hyperedges (`Supersedes` and/or `Contradicts`).
    for &old_id in &superseded_nodes {
        let _ = store.add_hyperedge(
            EdgeKind::Supersedes,
            format!("supersedes:{slot_id}"),
            vec![
                Participant::new(old_id, ParticipantRole::Older),
                Participant::new(new_id, ParticipantRole::Newer),
            ],
            1.0,
            incoming_opinion,
            BiTemporal::at(tx_time),
        );
    }

    let mut conflict_alert = None;
    if let Some((existing_id, cscore, summary)) = flagged_conflict {
        let _ = store.add_hyperedge(
            EdgeKind::Contradicts,
            format!("contradicts:{slot_id}"),
            vec![
                Participant::new(existing_id, ParticipantRole::Subject),
                Participant::new(new_id, ParticipantRole::Object),
            ],
            1.0,
            incoming_opinion,
            BiTemporal::at(tx_time),
        );
        conflict_alert = Some(ConflictAlert {
            slot_id,
            existing_node: existing_id,
            incoming_node: new_id,
            conflict_score: cscore,
            summary,
        });
    }

    let action = if quarantined {
        RetainAction::QuarantinedDisputed
    } else if conflict_alert.is_some() {
        RetainAction::FlaggedConflict
    } else if is_temporal_update {
        RetainAction::UpdatedTemporal
    } else if !superseded_nodes.is_empty() {
        RetainAction::RevisedOverride
    } else {
        RetainAction::Expanded
    };

    Ok(RetainOutcome {
        node_id: new_id,
        action,
        superseded_nodes,
        conflict: conflict_alert,
    })
}

/// AGM Contraction: retracts an active belief at transaction time `at`.
pub fn contract_node(store: &mut HypergraphStore, node_id: NodeId, at: Timestamp) -> bool {
    if let Some(node) = store.node_mut(node_id) {
        node.temporal.close_tx(at);
        node.status = NodeStatus::Archived;
        true
    } else {
        false
    }
}

/// Scans all active claim slots and returns any currently unresolved epistemic conflicts.
#[must_use]
pub fn active_conflicts(store: &HypergraphStore, now: Timestamp) -> Vec<ConflictAlert> {
    let mut alerts = Vec::new();
    let mut by_slot: std::collections::BTreeMap<String, Vec<NodeId>> =
        std::collections::BTreeMap::new();

    for node in store.nodes() {
        if node.status == NodeStatus::Active
            && node.temporal.is_valid_at(now)
            && node.temporal.tx_to.is_none()
            && let Some(ref claim) = node.claim_key
        {
            by_slot.entry(claim.slot_id()).or_default().push(node.id);
        }
    }

    for (slot_id, ids) in by_slot {
        if ids.len() < 2 {
            continue;
        }
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let (Some(a), Some(b)) = (store.node(ids[i]), store.node(ids[j])) else {
                    continue;
                };
                if let (Some(ca), Some(cb)) = (&a.claim_key, &b.claim_key)
                    && ca.conflicts_with(cb)
                {
                    alerts.push(ConflictAlert {
                        slot_id: slot_id.clone(),
                        existing_node: a.id,
                        incoming_node: b.id,
                        conflict_score: a.opinion.opposition_conflict(b.opinion),
                        summary: format!("{slot_id}: '{}' vs '{}'", ca.value, cb.value),
                    });
                }
            }
        }
    }
    alerts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ClaimKey, NodeKind, SourceTrust, TemporalQuery};

    #[test]
    fn belief_update_preserves_point_in_time_history() {
        let mut store = HypergraphStore::new();
        let v1 = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "DB Engine v1",
                "Primary database is PostgreSQL 15",
                Timestamp(100),
            )
            .with_trust(SourceTrust::HumanSpec, 0.95)
            .with_claim(ClaimKey::new("app", "database", "prod", "postgres15")),
        )
        .expect("retain v1");
        assert_eq!(v1.action, RetainAction::Expanded);

        let v2 = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "DB Engine v2",
                "Migrated primary database to SQLite WAL",
                Timestamp(200),
            )
            .with_trust(SourceTrust::HumanSpec, 0.95)
            .with_claim(ClaimKey::new("app", "database", "prod", "sqlite_wal")),
        )
        .expect("retain v2");
        assert_eq!(v2.action, RetainAction::UpdatedTemporal);
        assert_eq!(v2.superseded_nodes, vec![v1.node_id]);

        // Current query at t=250 returns ONLY v2.
        let current = store.valid_nodes(TemporalQuery::Current(Timestamp(250)), false);
        assert_eq!(current, vec![v2.node_id]);

        // Historical point-in-time query at t=150 recovers ONLY v1!
        let historical = store.valid_nodes(
            TemporalQuery::PointInTime {
                valid_at: Timestamp(150),
                known_at: Timestamp(250),
            },
            false,
        );
        assert_eq!(historical, vec![v1.node_id]);
    }

    #[test]
    fn low_trust_rumor_is_quarantined_against_verified_test() {
        let mut store = HypergraphStore::new();
        let truth = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Port verified",
                "Service listens on port 8080",
                Timestamp(100),
            )
            .with_trust(SourceTrust::VerifiedTest, 0.98)
            .with_claim(ClaimKey::new("api", "port", "prod", "8080")),
        )
        .expect("retain truth");

        let rumor = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Port rumor",
                "Maybe port is 9090",
                Timestamp(120),
            )
            .with_trust(SourceTrust::Unverified, 0.70)
            .with_claim(ClaimKey::new("api", "port", "prod", "9090")),
        )
        .expect("retain rumor");

        assert_eq!(rumor.action, RetainAction::QuarantinedDisputed);
        assert!(rumor.conflict.is_some());
        let active = store.valid_nodes(TemporalQuery::Current(Timestamp(150)), false);
        assert_eq!(active, vec![truth.node_id]);
    }
}
