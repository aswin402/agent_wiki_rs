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

use std::collections::BTreeSet;
use std::fmt::Write as _;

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
    /// Incoming mutation was blocked because an active conflicting node is locked `immutable`.
    BlockedImmutable,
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

    // Step 1B: Hard `immutable` protection — never overwrite or supersede a human-locked invariant!
    for &eid in &existing_ids {
        if let Some(existing) = store.node(eid)
            && existing.immutable
        {
            let old_val = existing
                .claim_key
                .as_ref()
                .map_or_else(String::new, |c| c.value.clone());
            let cscore = existing.opinion.opposition_conflict(incoming_opinion);
            return Ok(RetainOutcome {
                node_id: eid,
                action: RetainAction::BlockedImmutable,
                superseded_nodes: Vec::new(),
                conflict: Some(ConflictAlert {
                    slot_id,
                    existing_node: eid,
                    incoming_node: eid,
                    conflict_score: cscore,
                    summary: format!(
                        "blocked overwrite of immutable node `{eid}` ('{old_val}' vs incoming '{}')",
                        incoming_claim.value
                    ),
                }),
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

    // Wire explicit AGM provenance hyperedges (`Supersedes` and/or `Contradicts`) +
    // live `StateMem` dependency propagation along downstream `DependsOn`/`DerivedFrom`/`Evidence` edges!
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
        let _ = crate::evolve::propagate_supersession_dependencies(store, old_id, new_id, 3);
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
/// Returns `false` if the node does not exist OR is locked `immutable` (unlock first to retract).
pub fn contract_node(store: &mut HypergraphStore, node_id: NodeId, at: Timestamp) -> bool {
    if let Some(node) = store.node_mut(node_id) {
        if node.immutable {
            return false;
        }
        node.temporal.close_tx(at);
        node.status = NodeStatus::Archived;
        true
    } else {
        false
    }
}

/// Explicitly toggles the `immutable` lock on `node_id` (human/operator override).
pub fn set_node_immutable(store: &mut HypergraphStore, node_id: NodeId, immutable: bool) -> bool {
    if let Some(node) = store.node_mut(node_id) {
        node.immutable = immutable;
        true
    } else {
        false
    }
}

/// Restores an expired or archived node without re-ingesting (optionally setting a new TTL).
pub fn restore_expired_node(
    store: &mut HypergraphStore,
    node_id: NodeId,
    new_expires_at: Option<Timestamp>,
    now: Timestamp,
) -> bool {
    if store.governance().is_node_revoked(node_id) {
        return false;
    }
    if let Some(node) = store.node_mut(node_id) {
        node.expires_at = new_expires_at;
        node.temporal.valid_to = None;
        node.temporal.tx_to = None;
        node.status = NodeStatus::Active;
        node.actr.record_access(now);
        node.version = node.version.saturating_add(1);
        true
    } else {
        false
    }
}

/// Explicit `mem0`-style idempotent lifecycle action returned by [`mem_upsert`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemAction {
    /// New atomic memory added cleanly.
    Add,
    /// Existing memory evolved/updated (preserving bi-temporal history).
    Update,
    /// Existing memory soft-deleted (bi-temporally contracted).
    Delete,
    /// Incoming memory added zero net-new information; skipped without churning the store.
    Noop,
    /// Mutation rejected because target memory is locked `immutable`.
    BlockedImmutable,
}

impl MemAction {
    /// Canonical uppercase label matching `mem0` lifecycle conventions.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "ADD",
            Self::Update => "UPDATE",
            Self::Delete => "DELETE",
            Self::Noop => "NOOP",
            Self::BlockedImmutable => "BLOCKED_IMMUTABLE",
        }
    }
}

/// Result returned by [`mem_upsert`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemUpsertOutcome {
    /// Affected or matched node ID.
    pub node_id: NodeId,
    /// Explicit lifecycle action performed (`ADD`, `UPDATE`, `DELETE`, `NOOP`, `BLOCKED_IMMUTABLE`).
    pub action: MemAction,
    /// Underlying superseded node IDs (if updated).
    pub superseded_nodes: Vec<NodeId>,
    /// Diagnostic explanation.
    pub reason: String,
}

/// Idempotent `mem0`-style memory upsert (`ADD` / `UPDATE` / `DELETE` / `NOOP`) with `immutable`
/// lock enforcement and bi-temporal history preservation.
pub fn mem_upsert(
    store: &mut HypergraphStore,
    draft: NodeDraft,
    target_id: Option<NodeId>,
    delete: bool,
    now: Timestamp,
) -> Result<MemUpsertOutcome> {
    if delete {
        let Some(tid) = target_id else {
            return Ok(MemUpsertOutcome {
                node_id: NodeId(0),
                action: MemAction::Noop,
                superseded_nodes: Vec::new(),
                reason: "delete requested without target_id".to_string(),
            });
        };
        if store.node(tid).is_some_and(|n| n.immutable) {
            return Ok(MemUpsertOutcome {
                node_id: tid,
                action: MemAction::BlockedImmutable,
                superseded_nodes: Vec::new(),
                reason: format!("cannot delete immutable node `{tid}`"),
            });
        }
        return if contract_node(store, tid, now) {
            Ok(MemUpsertOutcome {
                node_id: tid,
                action: MemAction::Delete,
                superseded_nodes: Vec::new(),
                reason: format!("bi-temporally contracted `{tid}`"),
            })
        } else {
            Ok(MemUpsertOutcome {
                node_id: tid,
                action: MemAction::Noop,
                superseded_nodes: Vec::new(),
                reason: format!("node `{tid}` not found"),
            })
        };
    }

    // Explicit in-place versioned update targeting an existing `node_id`!
    if let Some(tid) = target_id
        && let Some(existing) = store.node(tid).cloned()
    {
        if existing.immutable {
            return Ok(MemUpsertOutcome {
                node_id: tid,
                action: MemAction::BlockedImmutable,
                superseded_nodes: Vec::new(),
                reason: format!("cannot update immutable node `{tid}`"),
            });
        }
        if existing
            .title
            .trim()
            .eq_ignore_ascii_case(draft.title.trim())
            && existing.content.full.trim() == draft.body.trim()
        {
            return Ok(MemUpsertOutcome {
                node_id: tid,
                action: MemAction::Noop,
                superseded_nodes: Vec::new(),
                reason: format!("identical content already active on `{tid}`"),
            });
        }
        // Preserve previous revision as a Superseded predecessor linked via `Supersedes`!
        let mut prev_draft = NodeDraft::new(
            existing.kind,
            existing.title.clone(),
            existing.content.full.clone(),
            existing.temporal.valid_from,
        )
        .with_status(NodeStatus::Superseded)
        .with_trust(
            existing.source_trust,
            existing.opinion.projected_probability(),
        )
        .with_tags(existing.tags.clone());
        prev_draft.tx_time = existing.temporal.tx_from;
        let prev_id = store.insert_raw_node(prev_draft);
        if let Some(p) = store.node_mut(prev_id) {
            p.temporal.close_valid(now);
            p.version = existing.version;
        }
        let new_content = crate::model::TierContent::new(
            draft.kind,
            &draft.title,
            &draft.tags,
            draft.digest,
            draft.body,
        );
        if let Some(cur) = store.node_mut(tid) {
            cur.title = draft.title;
            cur.content = new_content;
            cur.temporal.valid_from = now;
            cur.temporal.tx_from = now;
            cur.actr.record_access(now);
            cur.version = cur.version.saturating_add(1);
            if !draft.tags.is_empty() {
                cur.tags = draft.tags;
            }
            if draft.custom_category.is_some() {
                cur.custom_category = draft.custom_category;
            }
        }
        let _ = store.add_hyperedge(
            EdgeKind::Supersedes,
            "mem_update",
            vec![
                Participant::new(prev_id, ParticipantRole::Older),
                Participant::new(tid, ParticipantRole::Newer),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(now),
        );
        return Ok(MemUpsertOutcome {
            node_id: tid,
            action: MemAction::Update,
            superseded_nodes: vec![prev_id],
            reason: format!("updated `{tid}` (archived previous snapshot as `{prev_id}`)"),
        });
    }

    // Check for net-new NOOP before inserting!
    let norm_title = draft.title.trim().to_ascii_lowercase();
    let norm_body = draft.body.trim();
    if let Some(dup) = store.nodes().find(|n| {
        n.status == NodeStatus::Active
            && !n.is_expired_at(now)
            && n.kind == draft.kind
            && n.project_scope == draft.project_scope
            && n.title.trim().eq_ignore_ascii_case(&norm_title)
            && n.content.full.trim() == norm_body
    }) {
        let dup_id = dup.id;
        return Ok(MemUpsertOutcome {
            node_id: dup_id,
            action: MemAction::Noop,
            superseded_nodes: Vec::new(),
            reason: format!("exact active memory already exists at `{dup_id}`"),
        });
    }

    let out = retain_node(store, draft)?;
    let (action, reason) = match out.action {
        RetainAction::Expanded => (MemAction::Add, format!("added new node `{}`", out.node_id)),
        RetainAction::Corroborated => (
            MemAction::Noop,
            format!("corroborated identical active claim `{}`", out.node_id),
        ),
        RetainAction::UpdatedTemporal | RetainAction::RevisedOverride => (
            MemAction::Update,
            format!("evolved claim into `{}`", out.node_id),
        ),
        RetainAction::BlockedImmutable => (
            MemAction::BlockedImmutable,
            format!("blocked by immutable node `{}`", out.node_id),
        ),
        RetainAction::QuarantinedDisputed | RetainAction::FlaggedConflict => (
            MemAction::Add,
            format!(
                "retained conflicting node `{}` ({:?})",
                out.node_id, out.action
            ),
        ),
    };
    Ok(MemUpsertOutcome {
        node_id: out.node_id,
        action,
        superseded_nodes: out.superseded_nodes,
        reason,
    })
}

/// One chronological revision snapshot inside [`MemoryHistoryReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryHistoryEntry {
    /// Snapshot node ID.
    pub node_id: NodeId,
    /// Monotonic version number.
    pub version: u32,
    /// Status at this snapshot (`Active`, `Superseded`, `Archived`, ...).
    pub status: String,
    /// Transaction timestamp.
    pub tx_time: Timestamp,
    /// Validity start timestamp.
    pub valid_from: Timestamp,
    /// Optional validity end timestamp (when superseded).
    pub valid_to: Option<Timestamp>,
    /// Projected Subjective Logic trust in `[0, 1]`.
    pub belief: f64,
    /// Whether locked `immutable`.
    pub immutable: bool,
    /// Snapshot title.
    pub title: String,
    /// Snapshot body text.
    pub body: String,
    /// Concise line-level diff vs the immediately preceding revision (`None` for root).
    pub diff_from_prev: Option<String>,
}

/// Complete per-node version evolution & audit trail (`mem0` `memory_history`-inspired).
#[derive(Debug, Clone)]
pub struct MemoryHistoryReport {
    /// Queried node ID.
    pub target_id: NodeId,
    /// Ordered chronological snapshots from oldest ancestor -> newest descendant.
    pub revisions: Vec<MemoryHistoryEntry>,
    /// Matching `EvolutionLedger` mutation summaries targeting this node.
    pub ledger_events: Vec<String>,
    /// Markdown timeline rendering with line diffs.
    pub rendered: String,
}

/// Reconstructs the complete chronological version lineage & line-level diffs for `node_id`
/// by walking `Supersedes` hyperedges both backward (`Older`) and forward (`Newer`) plus
/// matching `EvolutionLedger` records.
#[must_use]
pub fn memory_history(store: &HypergraphStore, node_id: NodeId) -> MemoryHistoryReport {
    if store.node(node_id).is_none() {
        return MemoryHistoryReport {
            target_id: node_id,
            revisions: Vec::new(),
            ledger_events: Vec::new(),
            rendered: format!("No history found: node `{node_id}` does not exist.\n"),
        };
    }

    // BFS along Supersedes edges in both directions to collect the full lineage component.
    let mut lineage_ids: BTreeSet<NodeId> = BTreeSet::new();
    let mut queue = vec![node_id];
    lineage_ids.insert(node_id);
    while let Some(cur) = queue.pop() {
        for &eid in store.incident_edges(cur) {
            if let Some(edge) = store.edge(eid)
                && edge.kind == EdgeKind::Supersedes
            {
                for p in &edge.participants {
                    if lineage_ids.insert(p.node) {
                        queue.push(p.node);
                    }
                }
            }
        }
    }

    let mut ordered: Vec<&crate::model::Node> = lineage_ids
        .iter()
        .filter_map(|&id| store.node(id))
        .collect();
    ordered.sort_by(|a, b| {
        a.temporal
            .tx_from
            .cmp(&b.temporal.tx_from)
            .then_with(|| a.temporal.valid_from.cmp(&b.temporal.valid_from))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut revisions = Vec::with_capacity(ordered.len());
    let mut prev_body: Option<&str> = None;
    for node in &ordered {
        let diff_from_prev = prev_body.map(|pb| compact_line_diff(pb, &node.content.full));
        revisions.push(MemoryHistoryEntry {
            node_id: node.id,
            version: node.version,
            status: node.status.as_str().to_string(),
            tx_time: node.temporal.tx_from,
            valid_from: node.temporal.valid_from,
            valid_to: node.temporal.valid_to,
            belief: node.opinion.projected_probability(),
            immutable: node.immutable,
            title: node.title.clone(),
            body: node.content.full.clone(),
            diff_from_prev,
        });
        prev_body = Some(&node.content.full);
    }

    let target_needle = format!("skill:{}", node_id.raw());
    let ledger_events: Vec<String> = store
        .evolution_ledger()
        .records()
        .iter()
        .filter(|r| r.target.as_canonical() == target_needle)
        .map(|r| {
            format!(
                "#{} [t={} | {}] {} ({})",
                r.id,
                r.timestamp.raw(),
                r.status.as_str(),
                r.kind,
                r.rationale
            )
        })
        .collect();

    let mut md = format!(
        "# Memory History for `{node_id}` ({} revisions)\n\n",
        revisions.len()
    );
    for (idx, rev) in revisions.iter().enumerate() {
        let lock_badge = if rev.immutable { " [IMMUTABLE]" } else { "" };
        let _ = writeln!(
            md,
            "## Rev {} — `{}` [{} | v{}{lock_badge}] (tx={}, valid={}, belief={:.2})\n**{}**\n{}\n",
            idx + 1,
            rev.node_id,
            rev.status,
            rev.version,
            rev.tx_time.raw(),
            rev.valid_from.raw(),
            rev.belief,
            rev.title,
            rev.body
        );
        if let Some(ref diff) = rev.diff_from_prev {
            let _ = writeln!(md, "```diff\n{diff}\n```\n");
        }
    }
    if !ledger_events.is_empty() {
        md.push_str("## Evolution Ledger Events\n");
        for ev in &ledger_events {
            let _ = writeln!(md, "- {ev}");
        }
    }

    MemoryHistoryReport {
        target_id: node_id,
        revisions,
        ledger_events,
        rendered: md,
    }
}

fn compact_line_diff(before: &str, after: &str) -> String {
    let old_lines: Vec<&str> = before.lines().collect();
    let new_lines: Vec<&str> = after.lines().collect();
    let old_set: BTreeSet<&str> = old_lines.iter().copied().collect();
    let new_set: BTreeSet<&str> = new_lines.iter().copied().collect();
    let mut out = Vec::new();
    for &l in &old_lines {
        if !new_set.contains(l) {
            out.push(format!("- {l}"));
        }
    }
    for &l in &new_lines {
        if !old_set.contains(l) {
            out.push(format!("+ {l}"));
        }
    }
    if out.is_empty() {
        "  (metadata/trust updated; body unchanged)".to_string()
    } else {
        out.join("\n")
    }
}

/// Result of non-destructively enriching an existing memory via [`EdgeKind::MemoryExtends`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryExtendOutcome {
    /// Newly inserted enrichment node ID.
    pub extension_id: NodeId,
    /// Existing target memory node enriched (left active & non-superseded).
    pub target_id: NodeId,
    /// Created [`EdgeKind::MemoryExtends`] hyperedge ID.
    pub edge_id: crate::model::EdgeId,
}

/// Non-destructively enriches `target_id` with additional granular context, examples, or caveats
/// (`Supermemory` `extends` transition). Unlike AGM `Supersedes`, `target_id` stays `Active` and
/// `isLatest`, while the new node links to it via [`EdgeKind::MemoryExtends`].
pub fn extend_memory(
    store: &mut HypergraphStore,
    target_id: NodeId,
    mut draft: NodeDraft,
    label: impl Into<String>,
    now: Timestamp,
) -> Result<MemoryExtendOutcome> {
    let target_scope = {
        let Some(target) = store.node(target_id) else {
            return Err(crate::error::WikiError::NodeNotFound(target_id));
        };
        target.project_scope.clone()
    };
    if draft.project_scope.is_none() {
        draft.project_scope = target_scope;
    }
    let extension_id = store.insert_raw_node(draft);
    let edge_label = {
        let l = label.into();
        if l.trim().is_empty() {
            "extends".to_string()
        } else {
            l
        }
    };
    let edge_id = store.add_hyperedge(
        EdgeKind::MemoryExtends,
        edge_label,
        vec![
            Participant::new(extension_id, ParticipantRole::Subject),
            Participant::new(target_id, ParticipantRole::Object),
        ],
        1.15,
        Opinion::default(),
        BiTemporal::at(now),
    )?;
    if let Some(target_mut) = store.node_mut(target_id) {
        target_mut.actr.record_access(now);
    }
    Ok(MemoryExtendOutcome {
        extension_id,
        target_id,
        edge_id,
    })
}

/// Result of deriving a secondary inferred memory via [`EdgeKind::Derives`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryDeriveOutcome {
    /// Newly inserted derived/inferred memory node ID.
    pub derived_id: NodeId,
    /// Provenance source node IDs grounding the inference.
    pub source_ids: Vec<NodeId>,
    /// Created n-ary [`EdgeKind::Derives`] hyperedge ID.
    pub edge_id: crate::model::EdgeId,
    /// Discounted Subjective Logic projected probability assigned to the derived belief.
    pub discounted_probability: f64,
}

/// Inserts an inferred secondary conclusion (`Supermemory` `derives` transition) grounded in
/// `source_ids` (`len >= 1`) via a single n-ary [`EdgeKind::Derives`] hyperedge.
///
/// Applies conservative Subjective Logic provenance discounting so an inferred belief's certainty
/// can never exceed `0.95 ×` the mean certainty of its supporting evidence sources.
pub fn derive_memory(
    store: &mut HypergraphStore,
    source_ids: &[NodeId],
    mut draft: NodeDraft,
    label: impl Into<String>,
    now: Timestamp,
) -> Result<MemoryDeriveOutcome> {
    if source_ids.is_empty() {
        return Err(crate::error::WikiError::InvalidInput(
            "derive_memory requires at least 1 provenance source node".to_string(),
        ));
    }
    let mut unique_sources = Vec::with_capacity(source_ids.len());
    let mut belief_sum = 0.0_f64;
    let mut uncertainty_sum = 0.0_f64;
    let mut inherited_scope: Option<String> = None;
    for &sid in source_ids {
        let Some(src) = store.node(sid) else {
            return Err(crate::error::WikiError::NodeNotFound(sid));
        };
        if !unique_sources.contains(&sid) {
            unique_sources.push(sid);
            belief_sum += src.opinion.belief;
            uncertainty_sum += src.opinion.uncertainty;
            if inherited_scope.is_none() {
                inherited_scope.clone_from(&src.project_scope);
            }
        }
    }
    let n = unique_sources.len() as f64;
    let avg_belief = (belief_sum / n).clamp(0.05, 0.99);
    let avg_unc = (uncertainty_sum / n).clamp(0.01, 0.95);
    // Conservative provenance discounting: inferred conclusions always have >= 5% epistemic attenuation.
    let discounted_belief = (avg_belief * 0.92).min(draft.confidence.clamp(0.10, 0.95));
    let discounted_uncertainty = (1.0 - discounted_belief)
        .max(avg_unc * 1.05)
        .clamp(0.05, 0.95);
    let discounted_disbelief = (1.0 - discounted_belief - discounted_uncertainty).max(0.0);
    let discounted_opinion = Opinion::new(
        discounted_belief,
        discounted_disbelief,
        discounted_uncertainty,
        0.5,
    );
    if draft.project_scope.is_none() {
        draft.project_scope = inherited_scope;
    }

    let derived_id = store.insert_raw_node(draft);
    if let Some(node) = store.node_mut(derived_id) {
        node.opinion = discounted_opinion;
    }
    let mut participants = Vec::with_capacity(unique_sources.len() + 1);
    participants.push(Participant::new(derived_id, ParticipantRole::Subject));
    for &sid in &unique_sources {
        participants.push(Participant::new(sid, ParticipantRole::Source));
    }
    let edge_label = {
        let l = label.into();
        if l.trim().is_empty() {
            "derives_from".to_string()
        } else {
            l
        }
    };
    let edge_id = store.add_hyperedge(
        EdgeKind::Derives,
        edge_label,
        participants,
        1.10,
        discounted_opinion,
        BiTemporal::at(now),
    )?;
    Ok(MemoryDeriveOutcome {
        derived_id,
        source_ids: unique_sources,
        edge_id,
        discounted_probability: discounted_opinion.projected_probability(),
    })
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

    #[test]
    fn immutable_upsert_history_and_restore_expired() {
        use crate::AgentWiki;
        use crate::retrieval::QueryRequest;

        let now = Timestamp(30_000);
        let mut uwiki = AgentWiki::new();
        let add_out = uwiki
            .mem_upsert(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Deploy Target",
                    "Target region: us-east-1.",
                    now,
                ),
                None,
                false,
                now,
            )
            .expect("add");
        assert_eq!(add_out.action, MemAction::Add);
        let noop_out = uwiki
            .mem_upsert(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Deploy Target",
                    "Target region: us-east-1.",
                    now,
                ),
                Some(add_out.node_id),
                false,
                Timestamp(now.raw() + 5),
            )
            .expect("noop");
        assert_eq!(noop_out.action, MemAction::Noop);
        let upd_out = uwiki
            .mem_upsert(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Deploy Target",
                    "Target region: eu-central-1.",
                    Timestamp(now.raw() + 10),
                ),
                Some(add_out.node_id),
                false,
                Timestamp(now.raw() + 10),
            )
            .expect("update");
        assert_eq!(upd_out.action, MemAction::Update);
        let hist = uwiki.memory_history(add_out.node_id);
        assert_eq!(hist.revisions.len(), 2);
        assert!(
            hist.revisions
                .last()
                .and_then(|r| r.diff_from_prev.as_ref())
                .is_some()
        );
        assert!(uwiki.set_immutable(add_out.node_id, true));
        let blk_upd = uwiki
            .mem_upsert(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Deploy Target",
                    "Tampered.",
                    Timestamp(now.raw() + 20),
                ),
                Some(add_out.node_id),
                false,
                Timestamp(now.raw() + 20),
            )
            .expect("blk upd");
        assert_eq!(blk_upd.action, MemAction::BlockedImmutable);
        let blk_del = uwiki
            .mem_upsert(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Deploy Target",
                    "",
                    Timestamp(now.raw() + 25),
                ),
                Some(add_out.node_id),
                true,
                Timestamp(now.raw() + 25),
            )
            .expect("blk del");
        assert_eq!(blk_del.action, MemAction::BlockedImmutable);
        assert!(!contract_node(
            &mut uwiki.store,
            add_out.node_id,
            Timestamp(now.raw() + 30)
        ));

        let ttl_id = uwiki.store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Ephemeral Canary Token",
                "Canary rollout checkpoint zeta9.",
                now,
            )
            .with_ttl(Timestamp(now.raw() + 50)),
        );
        let t_after = Timestamp(now.raw() + 100);
        let _ = uwiki.store.sweep_expired(t_after);
        let hidden_exp = uwiki.search(&QueryRequest::current(
            "canary rollout checkpoint zeta9",
            t_after,
        ));
        assert!(
            !hidden_exp.ranked.iter().any(|r| r.node_id == ttl_id),
            "expired node must stay hidden by default: {:?}",
            hidden_exp.ranked
        );
        let shown_exp = uwiki.search(
            &QueryRequest::current("canary rollout checkpoint zeta9", t_after)
                .with_show_expired(true),
        );
        assert!(
            shown_exp.ranked.iter().any(|r| r.node_id == ttl_id),
            "shown_exp={:?}",
            shown_exp.ranked
        );
        assert!(uwiki.restore_expired(ttl_id, Some(Timestamp(now.raw() + 500)), t_after));
        let visible_after_restore = uwiki.search(&QueryRequest::current(
            "canary rollout checkpoint zeta9",
            t_after,
        ));
        assert!(
            visible_after_restore
                .ranked
                .iter()
                .any(|r| r.node_id == ttl_id)
        );
    }
}
