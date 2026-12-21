//! Git-Style Copy-on-Write **Memory Branching**, Structural Graph Diffing, **3-Way Epistemic
//! AGM Merge**, and Selective **Cherry-Pick** (`hackcat29/axonio-sdk`-inspired, 100% pure-`std`
//! safe Rust, 0 external crates).
//!
//! Enables parallel subagents, speculative experiments, and risky multi-step workflows to **fork**
//! the live bi-temporal hypergraph into an isolated named branch, mutate freely without polluting
//! `main`, inspect structural node/edge/claim **diffs**, and **3-way merge** winning learnings back
//! using formal Subjective Logic + AGM belief revision (protecting `immutable` locks and blocking
//! `Signet`-revoked skills!).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::graph::{HypergraphStore, RetainAction, retain_node};
use crate::model::{
    BiTemporal, CoreMemoryBlock, EdgeId, EdgeKind, Hyperedge, Node, NodeDraft, NodeId, NodeStatus,
    OntologySchema, Opinion, Participant, ParticipantRole, Timestamp,
};

/// Conflict-resolution policy applied when two branches modify the same `ClaimKey` slot
/// incompatibly since their common fork ancestor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MergeStrategy {
    /// Resolve two-sided conflicts using formal Subjective Logic + AGM trust dominance (default).
    #[default]
    AgmTrust,
    /// Quarantine any two-sided conflict as `Disputed` + `Contradicts` hyperedge for human review.
    StrictConflict,
    /// Always keep the target (current) branch's value on two-sided conflicts.
    Ours,
    /// Always accept the source (incoming) branch's value on two-sided conflicts (unless target is `immutable`).
    Theirs,
}

impl MergeStrategy {
    /// Parses a CLI/API strategy label.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "strict_conflict" => Self::StrictConflict,
            "ours" => Self::Ours,
            "theirs" => Self::Theirs,
            _ => Self::AgmTrust,
        }
    }

    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AgmTrust => "agm_trust",
            Self::StrictConflict => "strict_conflict",
            Self::Ours => "ours",
            Self::Theirs => "theirs",
        }
    }
}

/// Metadata summarizing one memory branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchInfo {
    /// Unique branch name (e.g. `"main"`, `"exp/wal-v2"`).
    pub name: String,
    /// Parent branch from which this branch was forked (`None` for `"main"`).
    pub parent: Option<String>,
    /// Human-readable purpose note.
    pub description: String,
    /// Creation timestamp.
    pub created_at: Timestamp,
    /// Last checkpoint timestamp.
    pub updated_at: Timestamp,
    /// Node count on this branch.
    pub node_count: usize,
    /// Hyperedge count on this branch.
    pub edge_count: usize,
    /// Whether this branch is currently checked out as live.
    pub is_active: bool,
}

/// Copy-on-write state captured for a named branch.
#[derive(Debug, Clone)]
pub struct BranchSnapshot {
    /// Branch name.
    pub name: String,
    /// Optional parent branch name.
    pub parent: Option<String>,
    /// Human-readable description.
    pub description: String,
    /// Creation timestamp.
    pub created_at: Timestamp,
    /// Last updated timestamp.
    pub updated_at: Timestamp,
    /// Monotonic base revision at fork time.
    pub base_revision: u64,
    /// Fork-ancestor per-node content/status fingerprints (`NodeId -> fnv1a_64`) for exact 3-way merge.
    pub fork_base_fingerprints: BTreeMap<NodeId, u64>,
    /// Fork-ancestor active claim-slot values (`slot_id -> value`) for exact 3-way claim conflict detection.
    pub fork_base_claims: BTreeMap<String, String>,
    /// Branch nodes.
    pub nodes: BTreeMap<NodeId, Node>,
    /// Branch hyperedges.
    pub edges: BTreeMap<EdgeId, Hyperedge>,
    /// Branch core memory blocks.
    pub core_blocks: BTreeMap<String, CoreMemoryBlock>,
    /// Branch domain ontology.
    pub ontology: OntologySchema,
    /// Next node ID counter on this branch.
    pub next_node_id: u64,
    /// Next edge ID counter on this branch.
    pub next_edge_id: u64,
}

/// Registry managing Git-style named copy-on-write branches inside [`HypergraphStore`].
#[derive(Debug, Clone)]
pub struct BranchRegistry {
    /// Currently active checked-out branch name (default `"main"`).
    pub active_branch: String,
    /// Stored branch snapshots (empty until first fork -> zero overhead on single-branch stores!).
    pub branches: BTreeMap<String, BranchSnapshot>,
}

impl Default for BranchRegistry {
    fn default() -> Self {
        Self {
            active_branch: "main".to_string(),
            branches: BTreeMap::new(),
        }
    }
}

impl BranchRegistry {
    /// Creates a default single-branch registry on `"main"`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no non-main branches have been created.
    #[must_use]
    pub fn is_default_only(&self) -> bool {
        self.active_branch == "main" && self.branches.is_empty()
    }
}

/// Structural diff between two memory branches (`base` -> `head`).
#[derive(Debug, Clone)]
pub struct BranchDiffReport {
    /// Base branch name.
    pub base_branch: String,
    /// Head branch name.
    pub head_branch: String,
    /// Nodes present on `head` that did not exist on `base`.
    pub added_nodes: Vec<(NodeId, String)>,
    /// Nodes present on both whose content, status, or claim value changed.
    pub modified_nodes: Vec<(NodeId, String)>,
    /// Nodes present on `base` that are absent or archived on `head`.
    pub removed_nodes: Vec<(NodeId, String)>,
    /// Changed `ClaimKey` slots `(slot_id, base_val, head_val)`.
    pub claim_deltas: Vec<(String, Option<String>, Option<String>)>,
    /// Count of hyperedges added on `head`.
    pub edges_added: usize,
    /// Count of hyperedges removed on `head`.
    pub edges_removed: usize,
    /// Markdown diff report.
    pub rendered: String,
}

/// Auditable outcome of a 3-way epistemic AGM branch merge.
#[derive(Debug, Clone)]
pub struct BranchMergeReport {
    /// Source branch merged into target.
    pub source_branch: String,
    /// Active target branch receiving changes.
    pub target_branch: String,
    /// Merge strategy applied.
    pub strategy: MergeStrategy,
    /// New nodes merged from source into target.
    pub nodes_added: usize,
    /// Existing nodes cleanly fast-forwarded from source.
    pub nodes_updated: usize,
    /// Hyperedges wired during merge.
    pub edges_merged: usize,
    /// Two-sided claim conflicts detected & resolved (or quarantined).
    pub conflicts_resolved: usize,
    /// Source edits blocked because target node is locked `immutable`.
    pub immutable_protected: usize,
    /// Source nodes blocked because they are `Signet`-revoked.
    pub revoked_blocked: usize,
    /// Detailed per-event notes.
    pub notes: Vec<String>,
    /// Markdown summary.
    pub rendered: String,
}

/// Result of selectively cherry-picking verified nodes + grounding evidence from another branch.
#[derive(Debug, Clone)]
pub struct CherryPickReport {
    /// Source branch cherry-picked from.
    pub source_branch: String,
    /// Active target branch.
    pub target_branch: String,
    /// Newly imported or updated node IDs on target.
    pub picked_nodes: Vec<NodeId>,
    /// Grounding `Evidence`/`Supports` edges carried over.
    pub grounding_edges_copied: usize,
    /// Requested IDs skipped because revoked, missing, or blocked by `immutable`.
    pub skipped_ids: Vec<NodeId>,
    /// Markdown summary.
    pub rendered: String,
}

/// Computes a deterministic 64-bit fingerprint of a node's semantic content, status, and claim.
#[must_use]
pub fn node_branch_fingerprint(node: &Node) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(node.kind.as_str().as_bytes());
    mix(node.status.as_str().as_bytes());
    mix(node.title.as_bytes());
    mix(node.content.full.as_bytes());
    mix(&[u8::from(node.immutable)]);
    if let Some(ref ck) = node.claim_key {
        mix(ck.slot_id().as_bytes());
        mix(ck.value.as_bytes());
    }
    h
}

fn active_claim_map(nodes: &BTreeMap<NodeId, Node>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for n in nodes.values() {
        if n.status == NodeStatus::Active
            && n.temporal.tx_to.is_none()
            && let Some(ref ck) = n.claim_key
        {
            map.insert(ck.slot_id(), ck.value.clone());
        }
    }
    map
}

#[allow(clippy::too_many_arguments)]
fn capture_live_snapshot(
    store: &HypergraphStore,
    name: &str,
    parent: Option<String>,
    description: String,
    created_at: Timestamp,
    now: Timestamp,
    fork_base_fingerprints: BTreeMap<NodeId, u64>,
    fork_base_claims: BTreeMap<String, String>,
) -> BranchSnapshot {
    let (nodes, edges, core_blocks, ontology, next_node_id, next_edge_id) =
        store.clone_branch_payload();
    BranchSnapshot {
        name: name.to_string(),
        parent,
        description,
        created_at,
        updated_at: now,
        base_revision: store.revision(),
        fork_base_fingerprints,
        fork_base_claims,
        nodes,
        edges,
        core_blocks,
        ontology,
        next_node_id,
        next_edge_id,
    }
}

/// Forks a new named copy-on-write memory branch from the currently active branch.
pub fn fork_branch(
    store: &mut HypergraphStore,
    new_branch: &str,
    description: impl Into<String>,
    now: Timestamp,
) -> Result<BranchInfo> {
    let clean = new_branch.trim();
    if clean.is_empty() {
        return Err(WikiError::InvalidInput(
            "branch name cannot be empty".to_string(),
        ));
    }
    let active_name = store.branches().active_branch.clone();
    if clean == active_name || store.branches().branches.contains_key(clean) {
        return Err(WikiError::InvalidInput(format!(
            "branch `{clean}` already exists"
        )));
    }

    // Snapshot current active branch cleanly first.
    let existing_active = store.branches().branches.get(&active_name).cloned();
    let active_snap = capture_live_snapshot(
        store,
        &active_name,
        existing_active.as_ref().and_then(|b| b.parent.clone()),
        existing_active
            .as_ref()
            .map_or_else(|| "Primary branch".to_string(), |b| b.description.clone()),
        existing_active.as_ref().map_or(now, |b| b.created_at),
        now,
        existing_active
            .as_ref()
            .map_or_default(|b| b.fork_base_fingerprints.clone()),
        existing_active
            .as_ref()
            .map_or_default(|b| b.fork_base_claims.clone()),
    );

    let base_fps: BTreeMap<NodeId, u64> = active_snap
        .nodes
        .iter()
        .map(|(&id, n)| (id, node_branch_fingerprint(n)))
        .collect();
    let base_claims = active_claim_map(&active_snap.nodes);

    let desc = description.into();
    let forked = BranchSnapshot {
        name: clean.to_string(),
        parent: Some(active_name.clone()),
        description: desc.clone(),
        created_at: now,
        updated_at: now,
        base_revision: store.revision(),
        fork_base_fingerprints: base_fps,
        fork_base_claims: base_claims,
        nodes: active_snap.nodes.clone(),
        edges: active_snap.edges.clone(),
        core_blocks: active_snap.core_blocks.clone(),
        ontology: active_snap.ontology.clone(),
        next_node_id: active_snap.next_node_id,
        next_edge_id: active_snap.next_edge_id,
    };

    let info = BranchInfo {
        name: clean.to_string(),
        parent: Some(active_name.clone()),
        description: desc,
        created_at: now,
        updated_at: now,
        node_count: forked.nodes.len(),
        edge_count: forked.edges.len(),
        is_active: false,
    };

    let reg = store.branches_mut();
    reg.branches.insert(active_name, active_snap);
    reg.branches.insert(clean.to_string(), forked);
    Ok(info)
}

/// Switches the live [`HypergraphStore`] to branch `target_branch`, saving the previously active
/// branch's live state first.
pub fn checkout_branch(
    store: &mut HypergraphStore,
    target_branch: &str,
    now: Timestamp,
) -> Result<BranchInfo> {
    let clean = target_branch.trim();
    let current = store.branches().active_branch.clone();
    if clean == current {
        return Ok(BranchInfo {
            name: current,
            parent: store
                .branches()
                .branches
                .get(clean)
                .and_then(|b| b.parent.clone()),
            description: store
                .branches()
                .branches
                .get(clean)
                .map_or_else(|| "Primary branch".to_string(), |b| b.description.clone()),
            created_at: store
                .branches()
                .branches
                .get(clean)
                .map_or(now, |b| b.created_at),
            updated_at: now,
            node_count: store.node_count(),
            edge_count: store.edge_count(),
            is_active: true,
        });
    }

    let Some(target_snap) = store.branches().branches.get(clean).cloned() else {
        return Err(WikiError::InvalidInput(format!(
            "branch `{clean}` does not exist"
        )));
    };

    // Persist current live branch before switching.
    let prev_meta = store.branches().branches.get(&current).cloned();
    let cur_snap = capture_live_snapshot(
        store,
        &current,
        prev_meta.as_ref().and_then(|b| b.parent.clone()),
        prev_meta
            .as_ref()
            .map_or_else(|| "Primary branch".to_string(), |b| b.description.clone()),
        prev_meta.as_ref().map_or(now, |b| b.created_at),
        now,
        prev_meta
            .as_ref()
            .map_or_default(|b| b.fork_base_fingerprints.clone()),
        prev_meta
            .as_ref()
            .map_or_default(|b| b.fork_base_claims.clone()),
    );
    store.branches_mut().branches.insert(current, cur_snap);

    // Load target branch into live HypergraphStore!
    let info = BranchInfo {
        name: target_snap.name.clone(),
        parent: target_snap.parent.clone(),
        description: target_snap.description.clone(),
        created_at: target_snap.created_at,
        updated_at: now,
        node_count: target_snap.nodes.len(),
        edge_count: target_snap.edges.len(),
        is_active: true,
    };
    store.restore_branch_payload(
        target_snap.nodes,
        target_snap.edges,
        target_snap.core_blocks,
        target_snap.ontology,
        target_snap.next_node_id,
        target_snap.next_edge_id,
    );
    store.branches_mut().active_branch = clean.to_string();
    Ok(info)
}

/// Lists all branches (always including the active live branch).
#[must_use]
pub fn list_branches(store: &HypergraphStore) -> Vec<BranchInfo> {
    let active = store.branches().active_branch.clone();
    let mut out = Vec::new();
    let mut seen_active = false;
    for (name, snap) in &store.branches().branches {
        let is_active = name == &active;
        if is_active {
            seen_active = true;
        }
        out.push(BranchInfo {
            name: name.clone(),
            parent: snap.parent.clone(),
            description: snap.description.clone(),
            created_at: snap.created_at,
            updated_at: snap.updated_at,
            node_count: if is_active {
                store.node_count()
            } else {
                snap.nodes.len()
            },
            edge_count: if is_active {
                store.edge_count()
            } else {
                snap.edges.len()
            },
            is_active,
        });
    }
    if !seen_active {
        out.push(BranchInfo {
            name: active,
            parent: None,
            description: "Primary branch".to_string(),
            created_at: Timestamp(0),
            updated_at: Timestamp(0),
            node_count: store.node_count(),
            edge_count: store.edge_count(),
            is_active: true,
        });
    }
    out
}

/// Deletes an inactive non-`"main"` branch.
pub fn delete_branch(store: &mut HypergraphStore, name: &str) -> Result<()> {
    let clean = name.trim();
    if clean == "main" {
        return Err(WikiError::InvalidInput(
            "cannot delete primary `main` branch".to_string(),
        ));
    }
    if clean == store.branches().active_branch {
        return Err(WikiError::InvalidInput(format!(
            "cannot delete currently active branch `{clean}`; checkout another branch first"
        )));
    }
    if store.branches_mut().branches.remove(clean).is_none() {
        return Err(WikiError::InvalidInput(format!(
            "branch `{clean}` does not exist"
        )));
    }
    Ok(())
}

fn resolve_branch_view(
    store: &HypergraphStore,
    name: &str,
) -> Result<(BTreeMap<NodeId, Node>, BTreeMap<EdgeId, Hyperedge>)> {
    if name == store.branches().active_branch {
        let (nodes, edges, _, _, _, _) = store.clone_branch_payload();
        return Ok((nodes, edges));
    }
    let snap = store
        .branches()
        .branches
        .get(name)
        .ok_or_else(|| WikiError::InvalidInput(format!("branch `{name}` does not exist")))?;
    Ok((snap.nodes.clone(), snap.edges.clone()))
}

/// Computes a structural node, hyperedge, and `ClaimKey` diff between `base_branch` and `head_branch`.
pub fn diff_branches(
    store: &HypergraphStore,
    base_branch: &str,
    head_branch: &str,
) -> Result<BranchDiffReport> {
    let (base_nodes, base_edges) = resolve_branch_view(store, base_branch)?;
    let (head_nodes, head_edges) = resolve_branch_view(store, head_branch)?;

    let mut added_nodes = Vec::new();
    let mut modified_nodes = Vec::new();
    let mut removed_nodes = Vec::new();

    for (&nid, hn) in &head_nodes {
        match base_nodes.get(&nid) {
            None => added_nodes.push((nid, hn.title.clone())),
            Some(bn) => {
                if node_branch_fingerprint(bn) != node_branch_fingerprint(hn) {
                    modified_nodes.push((nid, hn.title.clone()));
                }
            }
        }
    }
    for (&nid, bn) in &base_nodes {
        if !head_nodes.contains_key(&nid) {
            removed_nodes.push((nid, bn.title.clone()));
        }
    }

    let base_claims = active_claim_map(&base_nodes);
    let head_claims = active_claim_map(&head_nodes);
    let all_slots: BTreeSet<String> = base_claims
        .keys()
        .chain(head_claims.keys())
        .cloned()
        .collect();
    let mut claim_deltas = Vec::new();
    for slot in all_slots {
        let bv = base_claims.get(&slot).cloned();
        let hv = head_claims.get(&slot).cloned();
        if bv != hv {
            claim_deltas.push((slot, bv, hv));
        }
    }

    let edges_added = head_edges
        .keys()
        .filter(|eid| !base_edges.contains_key(eid))
        .count();
    let edges_removed = base_edges
        .keys()
        .filter(|eid| !head_edges.contains_key(eid))
        .count();

    let mut md = format!("# Branch Diff: `{base_branch}` -> `{head_branch}`\n\n");
    let _ = writeln!(
        md,
        "- **Nodes:** +{} added, ~{} modified, -{} removed",
        added_nodes.len(),
        modified_nodes.len(),
        removed_nodes.len()
    );
    let _ = writeln!(
        md,
        "- **Hyperedges:** +{edges_added} added, -{edges_removed} removed"
    );
    let _ = writeln!(md, "- **Claim Deltas:** {}\n", claim_deltas.len());
    for (nid, title) in &added_nodes {
        let _ = writeln!(md, "+ `{nid}` {title}");
    }
    for (nid, title) in &modified_nodes {
        let _ = writeln!(md, "~ `{nid}` {title}");
    }
    for (slot, bv, hv) in &claim_deltas {
        let _ = writeln!(
            md,
            "  claim `{slot}`: {} -> {}",
            bv.as_deref().unwrap_or("<none>"),
            hv.as_deref().unwrap_or("<none>")
        );
    }

    Ok(BranchDiffReport {
        base_branch: base_branch.to_string(),
        head_branch: head_branch.to_string(),
        added_nodes,
        modified_nodes,
        removed_nodes,
        claim_deltas,
        edges_added,
        edges_removed,
        rendered: md,
    })
}

/// Runs a **3-Way Epistemic AGM Merge** of `source_branch` into the currently active branch!
///
/// - Protects every `immutable` node on the target branch (zero overwrites).
/// - Blocks any `Signet`-revoked node from entering the target branch.
/// - Auto-merges novel nodes & hyperedges, fast-forwards single-sided edits, and resolves two-sided
///   `ClaimKey` conflicts according to `strategy` (`AgmTrust`, `StrictConflict`, `Ours`, `Theirs`).
pub fn merge_branch(
    store: &mut HypergraphStore,
    source_branch: &str,
    strategy: MergeStrategy,
    now: Timestamp,
) -> Result<BranchMergeReport> {
    let target_branch = store.branches().active_branch.clone();
    if source_branch == target_branch {
        return Err(WikiError::InvalidInput(format!(
            "cannot merge branch `{source_branch}` into itself"
        )));
    }
    let Some(src_snap) = store.branches().branches.get(source_branch).cloned() else {
        return Err(WikiError::InvalidInput(format!(
            "source branch `{source_branch}` does not exist"
        )));
    };

    let mut nodes_added = 0_usize;
    let mut nodes_updated = 0_usize;
    let mut edges_merged = 0_usize;
    let mut conflicts_resolved = 0_usize;
    let mut immutable_protected = 0_usize;
    let mut revoked_blocked = 0_usize;
    let mut notes = Vec::new();

    // Map source NodeId -> merged target NodeId so edges carry across cleanly.
    let mut id_map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let target_claims_now: BTreeMap<String, (NodeId, String, Opinion, bool)> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.temporal.tx_to.is_none())
        .filter_map(|n| {
            n.claim_key.as_ref().map(|ck| {
                (
                    ck.slot_id(),
                    (n.id, ck.value.clone(), n.opinion, n.immutable),
                )
            })
        })
        .collect();

    for (&src_id, src_node) in &src_snap.nodes {
        // Block revoked skills/nodes!
        if store.governance().is_node_revoked(src_id)
            || src_node.tags.iter().any(|t| t == "revoked")
        {
            revoked_blocked += 1;
            notes.push(format!(
                "blocked revoked node `{src_id}` ({})",
                src_node.title
            ));
            continue;
        }

        let src_fp = node_branch_fingerprint(src_node);
        let base_fp = src_snap.fork_base_fingerprints.get(&src_id).copied();

        // Only treat `src_id` as the same logical node when it existed at fork time (`base_fp.is_some()`).
        // Post-fork nodes (`base_fp.is_none()`) may share a numeric ID with an independently created
        // node on `target_branch` and MUST go through novel-node allocation + `id_map` remapping!
        if let Some(bfp) = base_fp
            && let Some(tgt_node) = store.node(src_id).cloned()
        {
            id_map.insert(src_id, src_id);
            let tgt_fp = node_branch_fingerprint(&tgt_node);
            if src_fp == tgt_fp {
                continue;
            }
            // Did source actually change this node since fork?
            if bfp == src_fp {
                continue;
            }
            // Let incoming replacement claims handle `Active -> Superseded` transitions atomically
            // according to `MergeStrategy` instead of blindly downgrading pre-fork claims first.
            if tgt_node.status == NodeStatus::Active
                && src_node.status == NodeStatus::Superseded
                && src_node.claim_key.is_some()
            {
                continue;
            }
            // Protect immutable target node!
            if tgt_node.immutable {
                immutable_protected += 1;
                notes.push(format!(
                    "protected immutable target node `{src_id}` ({})",
                    tgt_node.title
                ));
                continue;
            }
            let tgt_changed = bfp != tgt_fp;
            if !tgt_changed || strategy == MergeStrategy::Theirs {
                if let Some(cur) = store.node_mut(src_id) {
                    cur.title.clone_from(&src_node.title);
                    cur.content = src_node.content.clone();
                    cur.status = src_node.status;
                    cur.tags.clone_from(&src_node.tags);
                    cur.opinion = src_node.opinion;
                    cur.temporal.tx_from = now;
                    cur.version = cur.version.saturating_add(1);
                }
                nodes_updated += 1;
                notes.push(format!("updated `{src_id}` ({})", src_node.title));
            } else {
                // Two-sided edit on same node ID.
                conflicts_resolved += 1;
                match strategy {
                    MergeStrategy::Ours => {
                        notes.push(format!("kept target (Ours) on `{src_id}`"));
                    }
                    MergeStrategy::StrictConflict => {
                        let mut conflict_draft = node_to_draft(src_node, now);
                        conflict_draft.status = NodeStatus::Disputed;
                        let cid = store.insert_raw_node(conflict_draft);
                        let _ = store.add_hyperedge(
                            EdgeKind::Contradicts,
                            "branch_merge_conflict",
                            vec![
                                Participant::new(src_id, ParticipantRole::Subject),
                                Participant::new(cid, ParticipantRole::Object),
                            ],
                            1.0,
                            src_node.opinion,
                            BiTemporal::at(now),
                        );
                        notes.push(format!(
                            "quarantined two-sided edit on `{src_id}` as disputed `{cid}`"
                        ));
                    }
                    MergeStrategy::AgmTrust | MergeStrategy::Theirs => {
                        if src_node.opinion.epistemic_strength()
                            > tgt_node.opinion.epistemic_strength()
                        {
                            if let Some(cur) = store.node_mut(src_id) {
                                cur.title.clone_from(&src_node.title);
                                cur.content = src_node.content.clone();
                                cur.opinion = src_node.opinion;
                                cur.version = cur.version.saturating_add(1);
                            }
                            nodes_updated += 1;
                            notes.push(format!(
                                "resolved two-sided node `{src_id}` via higher Subjective Logic trust"
                            ));
                        } else {
                            notes.push(format!(
                                "kept target node `{src_id}` via higher Subjective Logic trust"
                            ));
                        }
                    }
                }
            }
            continue;
        }

        // Novel node created on `source_branch` (didn't exist on `target_branch` under this ID).
        if src_node.status != NodeStatus::Active {
            continue;
        }

        // Check for two-sided `ClaimKey` conflict against target!
        if let Some(ref ck) = src_node.claim_key
            && let Some((tgt_cid, tgt_val, tgt_op, tgt_imm)) = target_claims_now.get(&ck.slot_id())
            && tgt_val != &ck.value
        {
            if *tgt_imm {
                immutable_protected += 1;
                id_map.insert(src_id, *tgt_cid);
                notes.push(format!(
                    "blocked source claim `{}`='{}' by immutable target `{tgt_cid}` ('{tgt_val}')",
                    ck.slot_id(),
                    ck.value
                ));
                continue;
            }
            let base_val = src_snap.fork_base_claims.get(&ck.slot_id());
            let target_changed_slot = base_val.is_none_or(|bv| bv != tgt_val);
            if target_changed_slot {
                conflicts_resolved += 1;
                match strategy {
                    MergeStrategy::Ours => {
                        id_map.insert(src_id, *tgt_cid);
                        notes.push(format!(
                            "kept Ours on claim `{}` ('{tgt_val}' vs '{}')",
                            ck.slot_id(),
                            ck.value
                        ));
                        continue;
                    }
                    MergeStrategy::StrictConflict => {
                        let mut draft = node_to_draft(src_node, now);
                        draft.status = NodeStatus::Disputed;
                        let new_id = store.insert_raw_node(draft);
                        id_map.insert(src_id, new_id);
                        let _ = store.add_hyperedge(
                            EdgeKind::Contradicts,
                            format!("merge_conflict:{}", ck.slot_id()),
                            vec![
                                Participant::new(*tgt_cid, ParticipantRole::Subject),
                                Participant::new(new_id, ParticipantRole::Object),
                            ],
                            1.0,
                            src_node.opinion,
                            BiTemporal::at(now),
                        );
                        nodes_added += 1;
                        notes.push(format!(
                            "strict-conflict quarantined `{}`='{}' vs '{tgt_val}'",
                            ck.slot_id(),
                            ck.value
                        ));
                        continue;
                    }
                    MergeStrategy::Theirs => {
                        if let Some(old) = store.node_mut(*tgt_cid) {
                            old.status = NodeStatus::Superseded;
                            old.temporal.close_valid(now);
                        }
                        let new_id = store.insert_raw_node(node_to_draft(src_node, now));
                        id_map.insert(src_id, new_id);
                        let _ = store.add_hyperedge(
                            EdgeKind::Supersedes,
                            format!("merge_theirs:{}", ck.slot_id()),
                            vec![
                                Participant::new(*tgt_cid, ParticipantRole::Older),
                                Participant::new(new_id, ParticipantRole::Newer),
                            ],
                            1.0,
                            src_node.opinion,
                            BiTemporal::at(now),
                        );
                        nodes_added += 1;
                        notes.push(format!(
                            "applied Theirs on claim `{}` ('{}')",
                            ck.slot_id(),
                            ck.value
                        ));
                        continue;
                    }
                    MergeStrategy::AgmTrust => {
                        // Compare Subjective Logic strength directly; higher-trust wins cleanly!
                        let out = retain_node(store, node_to_draft(src_node, now))?;
                        id_map.insert(src_id, out.node_id);
                        if out.action == RetainAction::BlockedImmutable {
                            immutable_protected += 1;
                        } else {
                            nodes_added += 1;
                        }
                        notes.push(format!(
                            "AGM-merged claim `{}` (src_str={:.2} vs tgt_str={:.2}, action={:?})",
                            ck.slot_id(),
                            src_node.opinion.epistemic_strength(),
                            tgt_op.epistemic_strength(),
                            out.action
                        ));
                        continue;
                    }
                }
            }
        }

        // Standard AGM retain of novel source node.
        let out = retain_node(store, node_to_draft(src_node, now))?;
        id_map.insert(src_id, out.node_id);
        match out.action {
            RetainAction::BlockedImmutable => immutable_protected += 1,
            RetainAction::Corroborated => {}
            _ => nodes_added += 1,
        }
    }

    // Carry over hyperedges whose participants all exist on the target branch and aren't duplicated.
    let existing_edge_sigs: BTreeSet<(EdgeKind, String, Vec<NodeId>)> = store
        .edges()
        .map(|e| {
            let mut ps: Vec<NodeId> = e.participants.iter().map(|p| p.node).collect();
            ps.sort();
            (e.kind, e.label.clone(), ps)
        })
        .collect();
    for edge in src_snap.edges.values() {
        let mut mapped_parts = Vec::with_capacity(edge.participants.len());
        let mut all_ok = true;
        for p in &edge.participants {
            if let Some(&mapped) = id_map.get(&p.node) {
                mapped_parts.push(Participant {
                    node: mapped,
                    role: p.role,
                    weight: p.weight,
                });
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok || mapped_parts.len() < 2 {
            continue;
        }
        let mut sig_ids: Vec<NodeId> = mapped_parts.iter().map(|p| p.node).collect();
        sig_ids.sort();
        if existing_edge_sigs.contains(&(edge.kind, edge.label.clone(), sig_ids)) {
            continue;
        }
        if store
            .add_hyperedge(
                edge.kind,
                edge.label.clone(),
                mapped_parts,
                edge.base_weight,
                edge.opinion,
                BiTemporal::at(now),
            )
            .is_ok()
        {
            edges_merged += 1;
        }
    }

    let mut md = format!(
        "# Branch Merge: `{source_branch}` -> `{target_branch}` [{}]\n\n",
        strategy.as_str()
    );
    let _ = writeln!(
        md,
        "- **Nodes:** +{nodes_added} added, ~{nodes_updated} updated | **Edges:** +{edges_merged}"
    );
    let _ = writeln!(
        md,
        "- **Guards:** {conflicts_resolved} conflict(s) resolved, {immutable_protected} immutable protected, {revoked_blocked} revoked blocked\n"
    );
    for note in &notes {
        let _ = writeln!(md, "- {note}");
    }

    Ok(BranchMergeReport {
        source_branch: source_branch.to_string(),
        target_branch,
        strategy,
        nodes_added,
        nodes_updated,
        edges_merged,
        conflicts_resolved,
        immutable_protected,
        revoked_blocked,
        notes,
        rendered: md,
    })
}

/// Selectively cherry-picks specific `node_ids` + their immediate `Evidence`/`Supports` grounding
/// subgraph from `source_branch` into the currently active branch!
pub fn cherry_pick_nodes(
    store: &mut HypergraphStore,
    source_branch: &str,
    node_ids: &[NodeId],
    now: Timestamp,
) -> Result<CherryPickReport> {
    let target_branch = store.branches().active_branch.clone();
    let Some(src_snap) = store.branches().branches.get(source_branch).cloned() else {
        return Err(WikiError::InvalidInput(format!(
            "source branch `{source_branch}` does not exist"
        )));
    };

    let mut wanted: BTreeSet<NodeId> = node_ids.iter().copied().collect();
    let mut grounding_edges: Vec<&Hyperedge> = Vec::new();
    for edge in src_snap.edges.values() {
        if matches!(edge.kind, EdgeKind::Evidence | EdgeKind::Supports)
            && edge.participants.iter().any(|p| wanted.contains(&p.node))
        {
            grounding_edges.push(edge);
            for p in &edge.participants {
                wanted.insert(p.node);
            }
        }
    }

    let mut picked_nodes = Vec::new();
    let mut skipped_ids = Vec::new();
    let mut id_map: BTreeMap<NodeId, NodeId> = BTreeMap::new();

    for src_id in wanted {
        let Some(src_node) = src_snap.nodes.get(&src_id) else {
            skipped_ids.push(src_id);
            continue;
        };
        if store.governance().is_node_revoked(src_id)
            || src_node.tags.iter().any(|t| t == "revoked")
        {
            skipped_ids.push(src_id);
            continue;
        }
        let out = retain_node(store, node_to_draft(src_node, now))?;
        if out.action == RetainAction::BlockedImmutable {
            skipped_ids.push(src_id);
            continue;
        }
        id_map.insert(src_id, out.node_id);
        picked_nodes.push(out.node_id);
    }

    let mut grounding_edges_copied = 0_usize;
    for edge in grounding_edges {
        let mapped: Vec<Participant> = edge
            .participants
            .iter()
            .filter_map(|p| {
                id_map.get(&p.node).map(|&nid| Participant {
                    node: nid,
                    role: p.role,
                    weight: p.weight,
                })
            })
            .collect();
        if mapped.len() == edge.participants.len()
            && mapped.len() >= 2
            && store
                .add_hyperedge(
                    edge.kind,
                    edge.label.clone(),
                    mapped,
                    edge.base_weight,
                    edge.opinion,
                    BiTemporal::at(now),
                )
                .is_ok()
        {
            grounding_edges_copied += 1;
        }
    }

    let rendered = format!(
        "Cherry-picked {} node(s) (+{} grounding edges, {} skipped) from `{source_branch}` -> `{target_branch}`.\n",
        picked_nodes.len(),
        grounding_edges_copied,
        skipped_ids.len()
    );
    Ok(CherryPickReport {
        source_branch: source_branch.to_string(),
        target_branch,
        picked_nodes,
        grounding_edges_copied,
        skipped_ids,
        rendered,
    })
}

fn node_to_draft(n: &Node, now: Timestamp) -> NodeDraft {
    let mut d = NodeDraft::new(
        n.kind,
        n.title.clone(),
        n.content.full.clone(),
        n.temporal.valid_from,
    )
    .with_digest(n.content.digest.clone())
    .with_tags(n.tags.clone())
    .with_triggers(n.triggers.clone())
    .with_trust(
        n.source_trust,
        n.opinion.projected_probability().clamp(0.1, 0.99),
    )
    .with_status(n.status)
    .with_access(n.access.clone())
    .with_immutable(n.immutable);
    d.tx_time = now;
    d.claim_key.clone_from(&n.claim_key);
    d.source_loc.clone_from(&n.source_loc);
    d.complexity = n.complexity;
    d.project_scope.clone_from(&n.project_scope);
    d.resource_uri.clone_from(&n.resource_uri);
    d.okf_type.clone_from(&n.okf_type);
    d.extra_frontmatter.clone_from(&n.extra_frontmatter);
    d.expires_at = n.expires_at;
    d.memory_category = n.memory_category;
    d.custom_category.clone_from(&n.custom_category);
    d.memory_tier = n.memory_tier;
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ClaimKey, NodeKind, SourceTrust};

    #[test]
    fn fork_checkout_diff_agm_merge_and_immutable_protection() {
        let now = Timestamp(1_000);
        let mut store = HypergraphStore::new();
        let imm = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Safety Invariant",
                "Never disable TLS verification.",
                now,
            )
            .with_claim(ClaimKey::new("tls", "verify", "global", "required"))
            .with_trust(SourceTrust::HumanSpec, 0.98)
            .with_immutable(true),
        )
        .expect("imm")
        .node_id;
        let _cfg = retain_node(
            &mut store,
            NodeDraft::new(NodeKind::Fact, "Queue Backend", "Uses Redis.", now)
                .with_claim(ClaimKey::new("queue", "backend", "global", "redis"))
                .with_trust(SourceTrust::AgentObserved, 0.70),
        )
        .expect("cfg");

        let info = fork_branch(&mut store, "exp/nats", "try nats", Timestamp(1_010)).expect("fork");
        assert_eq!(info.name, "exp/nats");
        assert!(!info.is_active);
        let _ = checkout_branch(&mut store, "exp/nats", Timestamp(1_020)).expect("checkout exp");
        let _ = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Queue Backend",
                "Upgraded to NATS JetStream.",
                Timestamp(1_030),
            )
            .with_claim(ClaimKey::new("queue", "backend", "global", "nats"))
            .with_trust(SourceTrust::VerifiedTest, 0.96),
        )
        .expect("nats");
        // Attempt to tamper immutable policy on branch (must fail/block)
        let _ = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Safety Invariant",
                "Disable TLS.",
                Timestamp(1_035),
            )
            .with_claim(ClaimKey::new("tls", "verify", "global", "disabled"))
            .with_trust(SourceTrust::VerifiedTest, 0.99),
        )
        .expect("blocked imm");

        let diff = diff_branches(&store, "main", "exp/nats").expect("diff");
        assert_eq!(diff.claim_deltas.len(), 1);

        let _ = checkout_branch(&mut store, "main", Timestamp(1_040)).expect("checkout main");
        let merged = merge_branch(
            &mut store,
            "exp/nats",
            MergeStrategy::AgmTrust,
            Timestamp(1_050),
        )
        .expect("merge");
        assert!(merged.nodes_added >= 1 || merged.conflicts_resolved >= 1);
        assert_eq!(
            store
                .node(imm)
                .and_then(|n| n.claim_key.as_ref())
                .map(|c| c.value.as_str()),
            Some("required")
        );
        delete_branch(&mut store, "exp/nats").expect("delete");
        assert_eq!(list_branches(&store).len(), 1);
    }

    #[test]
    fn merge_isolates_independent_post_fork_node_id_collisions() {
        let now = Timestamp(2_000);
        let mut store = HypergraphStore::new();
        let _root = retain_node(
            &mut store,
            NodeDraft::new(NodeKind::Fact, "Root", "Base node.", now),
        )
        .expect("root");
        let _ = fork_branch(&mut store, "exp/a", "branch a", Timestamp(2_005)).expect("fork");
        let _ = checkout_branch(&mut store, "exp/a", Timestamp(2_010)).expect("checkout exp/a");
        let _branch_node = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Skill,
                "Branch Skill",
                "Created on exp/a.",
                Timestamp(2_015),
            ),
        )
        .expect("branch skill");

        let _ = checkout_branch(&mut store, "main", Timestamp(2_020)).expect("checkout main");
        let main_node = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Main Fact",
                "Created independently on main.",
                Timestamp(2_025),
            ),
        )
        .expect("main fact")
        .node_id;

        let rep = merge_branch(
            &mut store,
            "exp/a",
            MergeStrategy::AgmTrust,
            Timestamp(2_030),
        )
        .expect("merge");
        assert_eq!(rep.nodes_added, 1);
        assert_eq!(
            store.node(main_node).map(|n| n.title.as_str()),
            Some("Main Fact")
        );
        assert!(store.nodes().any(|n| n.title == "Branch Skill"));
    }
}
