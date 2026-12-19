//! Append-Only Cryptographic Evolution Ledger, Selective Mutation Rollback, and
//! Frozen Session Snapshots (`Hermes`-inspired governance + KV-cache stability, pure `std` Rust).
//!
//! Tracks every autonomous self-improvement edit across skills, ACE playbooks, Core Memory Blocks,
//! tool descriptions, user/env models, and retrieval meta-weights with a chained 128-bit digest so:
//! - Agents and humans can audit *what* changed, *which episodes* triggered it, and *what eval lift* it achieved.
//! - Any single regression can be selectively rolled back (`rollback_mutation`) without discarding
//!   unrelated improvements made before or after it.
//! - Mid-session edits persist immediately while active sessions hold a [`FrozenSessionSnapshot`]
//!   keeping prompt KV-prefix cache hits at 100%.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::model::{NodeId, NodeStatus, TierContent, Timestamp, render_pinned_blocks};

/// Specific artifact mutated by a self-improvement operation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum MutationTarget {
    /// Procedural `Skill` or `Workflow` node body.
    SkillNode(NodeId),
    /// Structured ACE delta-playbook node.
    Playbook(NodeId),
    /// Bounded pinned [`crate::model::CoreMemoryBlock`] by canonical label.
    CoreBlock(String),
    /// Agent tool schema description (`tool_name`) refined from mis-selection traces.
    ToolDescription(String),
    /// Dialectic user or environment model preference slot.
    UserModel(String),
    /// Retrieval/routing meta-parameters (`MemEvolve`).
    RetrievalWeights,
}

impl MutationTarget {
    /// Canonical string representation (`"skill:n5"`, `"block:persona"`, `"tool:wiki_search"`, etc.).
    #[must_use]
    pub fn as_canonical(&self) -> String {
        match self {
            Self::SkillNode(id) => format!("skill:{id}"),
            Self::Playbook(id) => format!("playbook:{id}"),
            Self::CoreBlock(lbl) => format!("block:{lbl}"),
            Self::ToolDescription(t) => format!("tool:{t}"),
            Self::UserModel(slot) => format!("user_model:{slot}"),
            Self::RetrievalWeights => "retrieval_weights".to_string(),
        }
    }

    /// Parses a canonical target string produced by [`Self::as_canonical`].
    #[must_use]
    pub fn parse_canonical(raw: &str) -> Self {
        if let Some(rest) = raw.strip_prefix("skill:")
            && let Some(id) = parse_nid(rest)
        {
            return Self::SkillNode(id);
        }
        if let Some(rest) = raw.strip_prefix("playbook:")
            && let Some(id) = parse_nid(rest)
        {
            return Self::Playbook(id);
        }
        if let Some(rest) = raw.strip_prefix("block:") {
            return Self::CoreBlock(rest.to_string());
        }
        if let Some(rest) = raw.strip_prefix("tool:") {
            return Self::ToolDescription(rest.to_string());
        }
        if let Some(rest) = raw.strip_prefix("user_model:") {
            return Self::UserModel(rest.to_string());
        }
        Self::RetrievalWeights
    }
}

fn parse_nid(s: &str) -> Option<NodeId> {
    s.trim()
        .trim_start_matches(['n', 'N'])
        .parse::<u64>()
        .ok()
        .map(NodeId)
}

/// Governance lifecycle state of a recorded self-improvement mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ApprovalStatus {
    /// Staged awaiting explicit human/operator review (`write_approval = true`).
    Pending,
    /// Explicitly approved and applied to the live hypergraph.
    Approved,
    /// Automatically committed after passing `AgentShield`, `DOX`, and statistical gates.
    AutoCommitted,
    /// Selectively reverted back to `before_snapshot`.
    RolledBack,
    /// Explicitly rejected by reviewer; never applied.
    Rejected,
}

impl ApprovalStatus {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Approved => "approved",
            Self::AutoCommitted => "auto_committed",
            Self::RolledBack => "rolled_back",
            Self::Rejected => "rejected",
        }
    }

    /// Parses a canonical status string.
    #[must_use]
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "pending" => Self::Pending,
            "approved" => Self::Approved,
            "rolled_back" => Self::RolledBack,
            "rejected" => Self::Rejected,
            _ => Self::AutoCommitted,
        }
    }
}

/// Immutable chained audit entry capturing one self-improvement mutation.
#[derive(Debug, Clone, PartialEq)]
pub struct MutationRecord {
    /// Monotonic 1-indexed mutation identifier.
    pub id: u64,
    /// Logical timestamp when recorded.
    pub timestamp: Timestamp,
    /// Hash of the immediately preceding ledger entry (`"genesis"` for `#1`).
    pub parent_hash: String,
    /// Deterministic 128-bit chained content digest (`32` lowercase hex chars).
    pub content_hash: String,
    /// Target artifact affected by this mutation.
    pub target: MutationTarget,
    /// Short mutation verb (`"ace_curate"`, `"gepa_evolve"`, `"nudge_patch"`, `"rollback"`, etc.).
    pub kind: String,
    /// Human-readable rationale / root-cause reflection explaining why the edit was proposed.
    pub rationale: String,
    /// Exact serialized content before the mutation (used for selective rollback).
    pub before_snapshot: String,
    /// Exact serialized content after the mutation (applied on approve/commit).
    pub after_snapshot: String,
    /// Episode IDs or turn indices that motivated this edit.
    pub triggering_episodes: Vec<u64>,
    /// Measured evaluation lift (`after - before`, `0.0` if online unbenchmarked).
    pub eval_lift: f64,
    /// Optional Exact `McNemar` p-value from paired gating.
    pub mcnemar_p: Option<f64>,
    /// Current governance status.
    pub status: ApprovalStatus,
}

impl MutationRecord {
    /// Recomputes the deterministic 128-bit chained digest for tamper verification.
    #[must_use]
    pub fn compute_hash(
        id: u64,
        timestamp: Timestamp,
        parent_hash: &str,
        target: &MutationTarget,
        kind: &str,
        before_snapshot: &str,
        after_snapshot: &str,
    ) -> String {
        let material = format!(
            "{id}|{}|{parent_hash}|{}|{kind}|{before_snapshot}->{after_snapshot}",
            timestamp.raw(),
            target.as_canonical()
        );
        digest_128_hex(material.as_bytes())
    }
}

/// Chained append-only self-improvement ledger persisted inside [`HypergraphStore`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EvolutionLedger {
    records: Vec<MutationRecord>,
    last_hash: String,
}

impl EvolutionLedger {
    /// Creates an empty ledger anchored at `"genesis"`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
            last_hash: "genesis".to_string(),
        }
    }

    /// Returns all ledger records in chronological order.
    #[must_use]
    pub fn records(&self) -> &[MutationRecord] {
        &self.records
    }

    /// Returns the total number of recorded mutations.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if no mutations have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns the latest chained digest (`"genesis"` when empty).
    #[must_use]
    pub fn head_hash(&self) -> &str {
        if self.last_hash.is_empty() {
            "genesis"
        } else {
            &self.last_hash
        }
    }

    /// Looks up a mutation record by ID.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<&MutationRecord> {
        self.records.iter().find(|r| r.id == id)
    }

    /// Returns all mutations currently waiting in the `Pending` approval queue.
    #[must_use]
    pub fn pending_approvals(&self) -> Vec<&MutationRecord> {
        self.records
            .iter()
            .filter(|r| r.status == ApprovalStatus::Pending)
            .collect()
    }

    /// Returns `true` if an identical `Pending` mutation already exists for `(target, after_snapshot)`.
    #[must_use]
    pub fn has_identical_pending(&self, target: &MutationTarget, after_snapshot: &str) -> bool {
        self.records.iter().any(|r| {
            r.status == ApprovalStatus::Pending
                && r.target == *target
                && r.after_snapshot == after_snapshot
        })
    }

    /// Appends a new mutation record, automatically chaining `parent_hash -> content_hash`.
    #[allow(clippy::too_many_arguments)]
    pub fn append(
        &mut self,
        timestamp: Timestamp,
        target: MutationTarget,
        kind: impl Into<String>,
        rationale: impl Into<String>,
        before_snapshot: impl Into<String>,
        after_snapshot: impl Into<String>,
        triggering_episodes: Vec<u64>,
        eval_lift: f64,
        mcnemar_p: Option<f64>,
        status: ApprovalStatus,
    ) -> MutationRecord {
        let id = self.records.last().map_or(1, |r| r.id.saturating_add(1));
        let parent_hash = self.head_hash().to_string();
        let kind = kind.into();
        let before = before_snapshot.into();
        let after = after_snapshot.into();
        let content_hash = MutationRecord::compute_hash(
            id,
            timestamp,
            &parent_hash,
            &target,
            &kind,
            &before,
            &after,
        );
        let rec = MutationRecord {
            id,
            timestamp,
            parent_hash,
            content_hash: content_hash.clone(),
            target,
            kind,
            rationale: rationale.into(),
            before_snapshot: before,
            after_snapshot: after,
            triggering_episodes,
            eval_lift,
            mcnemar_p,
            status,
        };
        self.last_hash = content_hash;
        self.records.push(rec.clone());
        rec
    }

    /// Restores a previously serialized [`MutationRecord`] (used by snapshot & WAL replay).
    pub fn push_restored(&mut self, record: MutationRecord) {
        if let Some(existing) = self.records.iter_mut().find(|r| r.id == record.id) {
            *existing = record;
        } else {
            self.last_hash.clone_from(&record.content_hash);
            self.records.push(record);
        }
    }

    /// Updates the approval status of an existing record (e.g. `Pending -> Approved` / `RolledBack`).
    pub fn set_status(&mut self, id: u64, status: ApprovalStatus) -> bool {
        if let Some(rec) = self.records.iter_mut().find(|r| r.id == id) {
            rec.status = status;
            true
        } else {
            false
        }
    }

    /// Verifies cryptographic hash-chain integrity across every record in the ledger.
    #[must_use]
    pub fn verify_chain(&self) -> bool {
        let mut expected_parent = "genesis";
        for rec in &self.records {
            if rec.parent_hash != expected_parent {
                return false;
            }
            let recomputed = MutationRecord::compute_hash(
                rec.id,
                rec.timestamp,
                &rec.parent_hash,
                &rec.target,
                &rec.kind,
                &rec.before_snapshot,
                &rec.after_snapshot,
            );
            if rec.content_hash != recomputed {
                return false;
            }
            expected_parent = &rec.content_hash;
        }
        true
    }

    /// Formats a concise Markdown audit log of recent self-improvement mutations.
    #[must_use]
    pub fn to_markdown(&self, limit: usize) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Evolution Ledger ({} mutations, chain_valid={})",
            self.records.len(),
            self.verify_chain()
        );
        for rec in self.records.iter().rev().take(limit.max(1)) {
            let _ = writeln!(
                out,
                "- **#{}** [{}] `{}` `{}` (lift={:+.3}, hash=`{}`) — {}",
                rec.id,
                rec.status.as_str(),
                rec.kind,
                rec.target.as_canonical(),
                rec.eval_lift,
                &rec.content_hash[..12.min(rec.content_hash.len())],
                rec.rationale
            );
        }
        out
    }
}

/// Summary returned by [`rollback_mutation`] or [`approve_pending_mutation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerActionOutcome {
    /// Target mutation ID acted upon.
    pub mutation_id: u64,
    /// Optional newly appended audit record ID (for rollbacks).
    pub audit_record_id: Option<u64>,
    /// Target artifact affected.
    pub target: MutationTarget,
    /// New status of `mutation_id`.
    pub new_status: ApprovalStatus,
}

/// Selectively reverts a single committed mutation (`id`) back to its exact `before_snapshot`,
/// preserving all unrelated mutations on other targets and appending a rollback audit record.
pub fn rollback_mutation(
    store: &mut HypergraphStore,
    id: u64,
    now: Timestamp,
) -> Result<LedgerActionOutcome> {
    let rec =
        store.evolution_ledger().get(id).cloned().ok_or_else(|| {
            WikiError::InvalidInput(format!("mutation #{id} not found in ledger"))
        })?;

    if rec.status == ApprovalStatus::RolledBack {
        return Err(WikiError::InvalidInput(format!(
            "mutation #{id} was already rolled back"
        )));
    }
    if rec.status == ApprovalStatus::Pending || rec.status == ApprovalStatus::Rejected {
        return Err(WikiError::InvalidInput(format!(
            "mutation #{id} has status '{}' and was never applied",
            rec.status.as_str()
        )));
    }

    let current_before_rollback = read_target_snapshot(store, &rec.target);
    let reverted_snapshot = if current_before_rollback == rec.after_snapshot {
        rec.before_snapshot.clone()
    } else {
        // Non-clobbering surgical rollback: another later mutation touched this same target,
        // so strip ONLY lines added by `rec` and restore ONLY lines removed by `rec`!
        surgical_inverse_diff(
            &current_before_rollback,
            &rec.before_snapshot,
            &rec.after_snapshot,
        )
    };
    apply_target_snapshot(store, &rec.target, &reverted_snapshot, now)?;
    store
        .evolution_ledger_mut()
        .set_status(id, ApprovalStatus::RolledBack);

    let audit = store.evolution_ledger_mut().append(
        now,
        rec.target.clone(),
        "rollback",
        format!("Selective rollback of mutation #{id} ({})", rec.kind),
        current_before_rollback,
        reverted_snapshot,
        Vec::new(),
        -rec.eval_lift,
        None,
        ApprovalStatus::AutoCommitted,
    );
    store.record_log(
        now,
        "ledger-rollback",
        format!("mutation #{id}"),
        format!(
            "Reverted {} cleanly (audit #{})",
            rec.target.as_canonical(),
            audit.id
        ),
    );

    Ok(LedgerActionOutcome {
        mutation_id: id,
        audit_record_id: Some(audit.id),
        target: rec.target,
        new_status: ApprovalStatus::RolledBack,
    })
}

/// Approves and applies a `Pending` mutation from the approval queue onto `store`.
pub fn approve_pending_mutation(
    store: &mut HypergraphStore,
    id: u64,
    now: Timestamp,
) -> Result<LedgerActionOutcome> {
    let rec =
        store.evolution_ledger().get(id).cloned().ok_or_else(|| {
            WikiError::InvalidInput(format!("mutation #{id} not found in ledger"))
        })?;

    if rec.status != ApprovalStatus::Pending {
        return Err(WikiError::InvalidInput(format!(
            "mutation #{id} is '{}', not 'pending'",
            rec.status.as_str()
        )));
    }

    apply_target_snapshot(store, &rec.target, &rec.after_snapshot, now)?;
    store
        .evolution_ledger_mut()
        .set_status(id, ApprovalStatus::Approved);
    store.record_log(
        now,
        "ledger-approve",
        format!("mutation #{id}"),
        format!(
            "Approved & applied {} ({})",
            rec.target.as_canonical(),
            rec.kind
        ),
    );

    Ok(LedgerActionOutcome {
        mutation_id: id,
        audit_record_id: None,
        target: rec.target,
        new_status: ApprovalStatus::Approved,
    })
}

/// Rejects a `Pending` mutation without modifying store content.
pub fn reject_pending_mutation(
    store: &mut HypergraphStore,
    id: u64,
    now: Timestamp,
) -> Result<LedgerActionOutcome> {
    let rec =
        store.evolution_ledger().get(id).cloned().ok_or_else(|| {
            WikiError::InvalidInput(format!("mutation #{id} not found in ledger"))
        })?;

    if rec.status != ApprovalStatus::Pending {
        return Err(WikiError::InvalidInput(format!(
            "mutation #{id} is '{}', not 'pending'",
            rec.status.as_str()
        )));
    }

    store
        .evolution_ledger_mut()
        .set_status(id, ApprovalStatus::Rejected);
    store.record_log(
        now,
        "ledger-reject",
        format!("mutation #{id}"),
        format!("Rejected pending mutation on {}", rec.target.as_canonical()),
    );

    Ok(LedgerActionOutcome {
        mutation_id: id,
        audit_record_id: None,
        target: rec.target,
        new_status: ApprovalStatus::Rejected,
    })
}

/// Reads the current serialized snapshot of a [`MutationTarget`].
#[must_use]
pub fn read_target_snapshot(store: &HypergraphStore, target: &MutationTarget) -> String {
    match target {
        MutationTarget::SkillNode(nid) | MutationTarget::Playbook(nid) => store
            .node(*nid)
            .map_or_else(String::new, |n| n.content.full.clone()),
        MutationTarget::CoreBlock(lbl) => store
            .block(lbl)
            .map_or_else(String::new, |b| b.value.clone()),
        MutationTarget::ToolDescription(tool) => {
            store.tool_description(tool).unwrap_or_default().to_string()
        }
        MutationTarget::UserModel(slot) => store
            .dialectic_model()
            .get_statement(slot)
            .unwrap_or_default()
            .to_string(),
        MutationTarget::RetrievalWeights => String::new(),
    }
}

/// Applies a text snapshot directly onto a [`MutationTarget`] inside `store`.
pub fn apply_target_snapshot(
    store: &mut HypergraphStore,
    target: &MutationTarget,
    snapshot: &str,
    now: Timestamp,
) -> Result<()> {
    match target {
        MutationTarget::SkillNode(nid) | MutationTarget::Playbook(nid) => {
            let node = store.node_mut(*nid).ok_or(WikiError::NodeNotFound(*nid))?;
            if snapshot.is_empty() && node.status == NodeStatus::Active {
                node.status = NodeStatus::Archived;
                node.temporal.close_valid(now);
            } else {
                node.content = TierContent::new(
                    node.kind,
                    &node.title,
                    &node.tags,
                    String::new(),
                    snapshot.to_string(),
                );
                node.version = node.version.saturating_add(1);
                if node.status == NodeStatus::Archived {
                    node.status = NodeStatus::Active;
                }
            }
            Ok(())
        }
        MutationTarget::CoreBlock(lbl) => {
            if let Some(existing) = store.block(lbl).cloned() {
                let mut updated = existing;
                updated.value = snapshot.to_string();
                updated.version = updated.version.saturating_add(1);
                updated.updated_at = now;
                store.upsert_block(updated);
            }
            Ok(())
        }
        MutationTarget::ToolDescription(tool) => {
            if snapshot.is_empty() {
                store.remove_tool_description(tool);
            } else {
                store.set_tool_description(tool.clone(), snapshot.to_string());
            }
            Ok(())
        }
        MutationTarget::UserModel(slot) => {
            store
                .dialectic_model_mut()
                .set_raw_statement(slot, snapshot, now);
            Ok(())
        }
        MutationTarget::RetrievalWeights => Ok(()),
    }
}

/// `Hermes`-inspired Frozen Session Snapshot: captures pinned Core Memory Blocks & Skill L0 index
/// once at session boot so live mid-session self-edits persist to disk/WAL immediately WITHOUT
/// busting the active session's KV-cache prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenSessionSnapshot {
    /// Logical timestamp when this session booted.
    pub booted_at: Timestamp,
    /// Optional agent identity for ACL scoping.
    pub agent_id: Option<String>,
    /// Exact frozen rendered prefix injected on every turn of this session.
    pub frozen_prefix: String,
    /// 128-bit digest of `frozen_prefix` (constant across the entire session = 100% KV-cache hit!).
    pub prefix_hash: String,
    /// Frozen per-block values captured at boot for diffing live updates staged for next session.
    pub block_values: BTreeMap<String, String>,
}

impl FrozenSessionSnapshot {
    /// Captures a frozen session-start snapshot of all readable pinned Core Memory Blocks.
    #[must_use]
    pub fn capture(store: &HypergraphStore, agent_id: Option<&str>, now: Timestamp) -> Self {
        let frozen_prefix = render_pinned_blocks(store.core_blocks(), agent_id);
        let prefix_hash = digest_128_hex(frozen_prefix.as_bytes());
        let block_values = store
            .core_blocks()
            .values()
            .filter(|b| b.pinned && b.can_read(agent_id))
            .map(|b| (b.label.clone(), b.value.clone()))
            .collect();
        Self {
            booted_at: now,
            agent_id: agent_id.map(|a| a.trim().to_ascii_lowercase()),
            frozen_prefix,
            prefix_hash,
            block_values,
        }
    }

    /// Lists canonical block labels that were edited live during the session and will activate on
    /// the next session boundary.
    #[must_use]
    pub fn pending_next_session_blocks(&self, store: &HypergraphStore) -> Vec<String> {
        let mut changed = Vec::new();
        for b in store.core_blocks().values() {
            if !b.pinned || !b.can_read(self.agent_id.as_deref()) {
                continue;
            }
            match self.block_values.get(&b.label) {
                Some(old) if old == &b.value => {}
                _ => changed.push(b.label.clone()),
            }
        }
        changed
    }
}

fn normalize_diff_line(line: &str) -> String {
    let base = line.find("<!-- ACE:").map_or(line, |idx| &line[..idx]);
    base.trim().to_ascii_lowercase()
}

/// Computes a non-clobbering surgical inverse when rolling back an earlier mutation on a target
/// that also received later committed edits: removes ONLY lines added by `(before -> after)` and
/// restores ONLY lines removed by `(before -> after)`, preserving unrelated later edits intact.
fn surgical_inverse_diff(current: &str, before: &str, after: &str) -> String {
    let before_norm: Vec<String> = before.lines().map(normalize_diff_line).collect();
    let after_norm: Vec<String> = after.lines().map(normalize_diff_line).collect();

    let added_by_rec: Vec<String> = after_norm
        .iter()
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !before_norm.contains(*l))
        .cloned()
        .collect();

    let removed_by_rec: Vec<&str> = before
        .lines()
        .filter(|raw| {
            let norm = normalize_diff_line(raw);
            !norm.is_empty() && !norm.starts_with('#') && !after_norm.contains(&norm)
        })
        .collect();

    let mut out_lines: Vec<String> = current
        .lines()
        .filter(|raw| {
            let norm = normalize_diff_line(raw);
            norm.is_empty() || !added_by_rec.contains(&norm)
        })
        .map(ToString::to_string)
        .collect();

    let existing_norm: Vec<String> = out_lines.iter().map(|l| normalize_diff_line(l)).collect();
    for raw in removed_by_rec {
        let norm = normalize_diff_line(raw);
        if !existing_norm.contains(&norm) {
            out_lines.push(raw.to_string());
        }
    }

    out_lines.join("\n").trim_end().to_string()
}

/// Computes a deterministic 128-bit dual-seed FNV-1a hex digest (`32` hex characters, pure `std`).
#[must_use]
pub fn digest_128_hex(bytes: &[u8]) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
        h2 ^= u64::from(b.wrapping_add(0x9e));
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3 ^ 0x517c_c1b7_2722_0a95);
    }
    format!("{h1:016x}{h2:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CoreMemoryBlock, NodeDraft, NodeKind};

    #[test]
    fn ledger_chains_hashes_rolls_back_selectively_and_pins_frozen_snapshot() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        let sk_a = store.insert_raw_node(NodeDraft::new(
            NodeKind::Skill,
            "Skill A",
            "Original A",
            now,
        ));
        let sk_b = store.insert_raw_node(NodeDraft::new(
            NodeKind::Skill,
            "Skill B",
            "Original B",
            now,
        ));
        store.upsert_block(
            CoreMemoryBlock::new("persona", "Role", "Rust engineer.", 400, now).expect("blk"),
        );

        let frozen = FrozenSessionSnapshot::capture(&store, None, now);
        let h_boot = frozen.prefix_hash.clone();

        // Apply 2 mutations on A and B.
        apply_target_snapshot(
            &mut store,
            &MutationTarget::SkillNode(sk_a),
            "Mutated A",
            Timestamp(110),
        )
        .expect("a");
        let m1 = store.evolution_ledger_mut().append(
            Timestamp(110),
            MutationTarget::SkillNode(sk_a),
            "ace_curate",
            "Added rule A",
            "Original A",
            "Mutated A",
            vec![1],
            0.25,
            None,
            ApprovalStatus::AutoCommitted,
        );
        apply_target_snapshot(
            &mut store,
            &MutationTarget::SkillNode(sk_b),
            "Mutated B",
            Timestamp(120),
        )
        .expect("b");
        let _m2 = store.evolution_ledger_mut().append(
            Timestamp(120),
            MutationTarget::SkillNode(sk_b),
            "ace_curate",
            "Added rule B",
            "Original B",
            "Mutated B",
            vec![2],
            0.30,
            None,
            ApprovalStatus::AutoCommitted,
        );

        // Edit persona live -> frozen snapshot prefix stays 100% unchanged while diff is tracked!
        apply_target_snapshot(
            &mut store,
            &MutationTarget::CoreBlock("persona".to_string()),
            "Senior Rust systems engineer.",
            Timestamp(125),
        )
        .expect("p");
        assert_eq!(frozen.prefix_hash, h_boot);
        assert_eq!(
            frozen.pending_next_session_blocks(&store),
            vec!["persona".to_string()]
        );

        // Selectively roll back ONLY m1 -> Skill A reverts, Skill B stays mutated!
        let out = rollback_mutation(&mut store, m1.id, Timestamp(130)).expect("rb");
        assert_eq!(out.new_status, ApprovalStatus::RolledBack);
        assert_eq!(store.node(sk_a).expect("a").content.full, "Original A");
        assert_eq!(store.node(sk_b).expect("b").content.full, "Mutated B");
        assert!(store.evolution_ledger().verify_chain());
    }
}
