//! Explicit 3-Tier **`MemLifecycle`** Promotion & Demotion Engine (`MemTensor/MemOS`-inspired,
//! 100% pure-`std` safe Rust, 0 external crates).
//!
//! Unifies memory residency across three explicit OS tiers driven by **ACT-R activation +
//! Subjective Logic epistemic trust + access frequency + PMI co-access degree + `immutable` lock**:
//! - **`WorkingL1`** → short-term, high-churn observations / drafts.
//! - **`LongTermL2`** → durable verified bi-temporal hypergraph knowledge.
//! - **`ActivationL3`** → crystallized high-trust invariants & procedures pinned directly into
//!   a bounded KV-prefix Core Memory Block (`lifecycle/activation_l3`) for zero-latency recall.
//!
//! Cold, low-trust, non-`immutable`, non-`Event`-protected nodes are safely demoted/archived to
//! reclaim active context budget without ever touching locked or historical `Event` memories.

use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{CoreMemoryBlock, MemoryTier, NodeId, NodeKind, NodeStatus, Timestamp};

/// Configuration knobs for [`run_memory_lifecycle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LifecycleConfig {
    /// Minimum Subjective Logic projected belief to promote `WorkingL1 -> LongTermL2` (default `0.72`).
    pub promote_l1_to_l2_min_belief: f64,
    /// Minimum ACT-R access count to promote `WorkingL1 -> LongTermL2` (default `2`).
    pub promote_l1_to_l2_min_accesses: usize,
    /// Minimum Subjective Logic projected belief to promote `LongTermL2 -> ActivationL3` (default `0.85`).
    pub promote_l2_to_l3_min_belief: f64,
    /// Minimum ACT-R access count (or co-access hits) to promote `LongTermL2 -> ActivationL3` (default `4`).
    pub promote_l2_to_l3_min_accesses: usize,
    /// Maximum ACT-R activation below which a low-trust node is considered cold (default `0.25`).
    pub demote_cold_max_actr: f64,
    /// Maximum Subjective Logic belief below which a cold node may be demoted/archived (default `0.55`).
    pub demote_cold_max_belief: f64,
    /// When `true`, synthesizes & pins top `ActivationL3` digests into Core Memory Block `lifecycle/activation_l3`.
    pub pin_l3_core_block: bool,
    /// Maximum number of `ActivationL3` entries pinned into the Core Memory Block (default `12`).
    pub max_l3_pinned: usize,
}

impl Default for LifecycleConfig {
    fn default() -> Self {
        Self {
            promote_l1_to_l2_min_belief: 0.72,
            promote_l1_to_l2_min_accesses: 2,
            promote_l2_to_l3_min_belief: 0.85,
            promote_l2_to_l3_min_accesses: 4,
            demote_cold_max_actr: 0.25,
            demote_cold_max_belief: 0.55,
            pin_l3_core_block: true,
            max_l3_pinned: 12,
        }
    }
}

/// Auditable single-node tier state transition emitted by [`run_memory_lifecycle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierTransition {
    /// Node ID.
    pub node_id: NodeId,
    /// Node title.
    pub title: String,
    /// Previous residence tier.
    pub from_tier: MemoryTier,
    /// New residence tier (or archived).
    pub to_tier: MemoryTier,
    /// `true` when the node was cold-archived during demotion.
    pub archived: bool,
    /// Human-readable trigger explanation.
    pub reason: String,
}

/// Summary returned by [`run_memory_lifecycle`].
#[derive(Debug, Clone, Default)]
pub struct LifecycleReport {
    /// Count of `WorkingL1 -> LongTermL2` promotions.
    pub promoted_l1_to_l2: usize,
    /// Count of `LongTermL2 -> ActivationL3` promotions.
    pub promoted_l2_to_l3: usize,
    /// Count of cold low-trust nodes demoted/archived.
    pub demoted_cold_archived: usize,
    /// Count of nodes protected from demotion by `immutable` lock or Event decay-protection.
    pub protected_from_demotion: usize,
    /// Whether the pinned `lifecycle/activation_l3` Core Memory Block was updated.
    pub l3_pinned_block_updated: bool,
    /// Active node counts per tier `(WorkingL1, LongTermL2, ActivationL3)`.
    pub tier_counts: (usize, usize, usize),
    /// Per-node state transitions applied.
    pub transitions: Vec<TierTransition>,
    /// Markdown report.
    pub rendered: String,
}

/// Executes one deterministic 3-tier `MemLifecycle` promotion/demotion sweep over `store`.
pub fn run_memory_lifecycle(
    store: &mut HypergraphStore,
    cfg: LifecycleConfig,
    now: Timestamp,
) -> LifecycleReport {
    let mut transitions = Vec::new();
    let mut promoted_l1_to_l2 = 0_usize;
    let mut promoted_l2_to_l3 = 0_usize;
    let mut demoted_cold_archived = 0_usize;
    let mut protected_from_demotion = 0_usize;

    let ids: Vec<NodeId> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.kind != NodeKind::Episode)
        .map(|n| n.id)
        .collect();

    for nid in ids {
        let Some(node) = store.node(nid).cloned() else {
            continue;
        };
        if store.governance().is_node_revoked(nid) {
            continue;
        }
        let belief = node.opinion.projected_probability();
        let actr = node.cognitive_activation(now);
        let co_hits = store.co_access().node_hits.get(&nid).copied().unwrap_or(0) as usize;
        let effective_accesses = node.actr.accesses.len().saturating_add(co_hits);
        let decay_protected = node
            .memory_category
            .is_some_and(crate::model::MemoryCategory::is_decay_protected);

        match node.memory_tier {
            MemoryTier::WorkingL1 => {
                if node.immutable
                    || (belief >= cfg.promote_l1_to_l2_min_belief
                        && effective_accesses >= cfg.promote_l1_to_l2_min_accesses)
                {
                    if let Some(m) = store.node_mut(nid) {
                        m.memory_tier = MemoryTier::LongTermL2;
                    }
                    promoted_l1_to_l2 += 1;
                    transitions.push(TierTransition {
                        node_id: nid,
                        title: node.title.clone(),
                        from_tier: MemoryTier::WorkingL1,
                        to_tier: MemoryTier::LongTermL2,
                        archived: false,
                        reason: format!(
                            "promoted L1->L2 (belief={belief:.2}, accesses={effective_accesses}, immutable={})",
                            node.immutable
                        ),
                    });
                } else if actr <= cfg.demote_cold_max_actr && belief <= cfg.demote_cold_max_belief {
                    if node.immutable || decay_protected {
                        protected_from_demotion += 1;
                    } else {
                        if let Some(m) = store.node_mut(nid) {
                            m.status = NodeStatus::Archived;
                            m.temporal.close_valid(now);
                        }
                        demoted_cold_archived += 1;
                        transitions.push(TierTransition {
                            node_id: nid,
                            title: node.title.clone(),
                            from_tier: MemoryTier::WorkingL1,
                            to_tier: MemoryTier::WorkingL1,
                            archived: true,
                            reason: format!(
                                "cold L1 archived (actr={actr:.2}, belief={belief:.2})"
                            ),
                        });
                    }
                }
            }
            MemoryTier::LongTermL2 => {
                if crate::evolve::can_channel_promote_to_l3(&node)
                    && (effective_accesses >= cfg.promote_l2_to_l3_min_accesses || node.immutable)
                    && belief >= cfg.promote_l2_to_l3_min_belief
                {
                    if let Some(m) = store.node_mut(nid) {
                        m.memory_tier = MemoryTier::ActivationL3;
                    }
                    promoted_l2_to_l3 += 1;
                    transitions.push(TierTransition {
                        node_id: nid,
                        title: node.title.clone(),
                        from_tier: MemoryTier::LongTermL2,
                        to_tier: MemoryTier::ActivationL3,
                        archived: false,
                        reason: format!(
                            "crystallized L2->L3 (belief={belief:.2}, accesses={effective_accesses}, immutable={})",
                            node.immutable
                        ),
                    });
                } else if actr <= cfg.demote_cold_max_actr && belief <= cfg.demote_cold_max_belief {
                    if node.immutable || decay_protected {
                        protected_from_demotion += 1;
                    } else {
                        if let Some(m) = store.node_mut(nid) {
                            m.status = NodeStatus::Archived;
                            m.temporal.close_valid(now);
                        }
                        demoted_cold_archived += 1;
                        transitions.push(TierTransition {
                            node_id: nid,
                            title: node.title.clone(),
                            from_tier: MemoryTier::LongTermL2,
                            to_tier: MemoryTier::LongTermL2,
                            archived: true,
                            reason: format!(
                                "cold L2 archived (actr={actr:.2}, belief={belief:.2})"
                            ),
                        });
                    }
                }
            }
            MemoryTier::ActivationL3 => {}
        }
    }

    // Count active tier distribution and collect top L3 nodes for Core Memory Block pinning!
    let mut c_l1 = 0_usize;
    let mut c_l2 = 0_usize;
    let mut c_l3 = 0_usize;
    let mut l3_candidates: Vec<(f64, NodeId, String, String)> = Vec::new();
    for n in store.nodes() {
        if n.status != NodeStatus::Active || n.kind == NodeKind::Episode {
            continue;
        }
        match n.memory_tier {
            MemoryTier::WorkingL1 => c_l1 += 1,
            MemoryTier::LongTermL2 => c_l2 += 1,
            MemoryTier::ActivationL3 => {
                c_l3 += 1;
                let score = n.opinion.projected_probability()
                    + 0.25 * n.cognitive_activation(now)
                    + if n.immutable { 0.35 } else { 0.0 };
                l3_candidates.push((score, n.id, n.title.clone(), n.content.digest.clone()));
            }
        }
    }

    let mut l3_pinned_block_updated = false;
    if cfg.pin_l3_core_block && !l3_candidates.is_empty() {
        l3_candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        l3_candidates.truncate(cfg.max_l3_pinned.max(1));
        let mut val = String::from("Crystallized Activation-L3 Memory:\n");
        for (_, nid, title, digest) in &l3_candidates {
            let line = format!("- [{nid}] {title}: {digest}\n");
            if val.chars().count() + line.chars().count() > 2_000 {
                break;
            }
            val.push_str(&line);
        }
        if let Ok(blk) = CoreMemoryBlock::new(
            "lifecycle/activation_l3",
            "MemOS Activation-L3 crystallized high-trust invariants & procedures",
            val,
            2_048,
            now,
        ) {
            store.upsert_block(blk);
            l3_pinned_block_updated = true;
        }
    }

    let mut md = String::from("# MemLifecycle 3-Tier Sweep\n\n");
    let _ = writeln!(
        md,
        "- **Tiers (active):** WorkingL1={c_l1}, LongTermL2={c_l2}, ActivationL3={c_l3}"
    );
    let _ = writeln!(
        md,
        "- **Transitions:** +{promoted_l1_to_l2} (L1->L2), +{promoted_l2_to_l3} (L2->L3), -{demoted_cold_archived} cold archived, {protected_from_demotion} protected | L3 Block Pinned: {l3_pinned_block_updated}"
    );
    for tr in &transitions {
        let _ = writeln!(
            md,
            "- `{}` **{}**: {} -> {}{} ({})",
            tr.node_id,
            tr.title,
            tr.from_tier.as_str(),
            tr.to_tier.as_str(),
            if tr.archived { " [ARCHIVED]" } else { "" },
            tr.reason
        );
    }

    LifecycleReport {
        promoted_l1_to_l2,
        promoted_l2_to_l3,
        demoted_cold_archived,
        protected_from_demotion,
        l3_pinned_block_updated,
        tier_counts: (c_l1, c_l2, c_l3),
        transitions,
        rendered: md,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, SourceTrust};

    #[test]
    fn mem_lifecycle_promotes_l1_l2_l3_pins_block_and_protects_immutable_on_demotion() {
        let mut store = HypergraphStore::new();
        let t0 = Timestamp(100);
        let t_now = Timestamp(50_000_000);

        // 1. WorkingL1 promoted to LongTermL2 after accesses + strong belief.
        let l1 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Verified Migration Note",
                "Always vacuum WAL.",
                t_now,
            )
            .with_trust(SourceTrust::HumanSpec, 0.90)
            .with_memory_tier(MemoryTier::WorkingL1),
        );
        if let Some(n) = store.node_mut(l1) {
            n.actr.record_access(t_now);
        }

        // 2. LongTermL2 hot invariant promoted to ActivationL3 + pinned into CoreMemoryBlock!
        let l2_hot = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Skill,
                "Release Verification",
                "Run forge clippy and test.",
                t_now,
            )
            .with_trust(SourceTrust::VerifiedTest, 0.97)
            .with_immutable(true),
        );

        // 3. Cold low-trust mutable L1 -> archived.
        let l1_cold = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Stale Rumor",
                "Unverified transient note.",
                t0,
            )
            .with_trust(SourceTrust::Unverified, 0.35)
            .with_memory_tier(MemoryTier::WorkingL1),
        );

        // 4. Cold low-trust IMMUTABLE L2 -> protected!
        let l2_imm = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Historical Mandate",
                "Keep deterministic BTreeMap.",
                t0,
            )
            .with_trust(SourceTrust::Unverified, 0.35)
            .with_immutable(true),
        );

        let rep = run_memory_lifecycle(&mut store, LifecycleConfig::default(), t_now);
        assert_eq!(rep.promoted_l1_to_l2, 1);
        assert_eq!(rep.promoted_l2_to_l3, 1);
        assert_eq!(rep.demoted_cold_archived, 1);
        assert_eq!(rep.protected_from_demotion, 1);
        assert!(rep.l3_pinned_block_updated);
        assert_eq!(
            store.node(l1).map(|n| n.memory_tier),
            Some(MemoryTier::LongTermL2)
        );
        assert_eq!(
            store.node(l2_hot).map(|n| n.memory_tier),
            Some(MemoryTier::ActivationL3)
        );
        assert_eq!(
            store.node(l1_cold).map(|n| n.status),
            Some(NodeStatus::Archived)
        );
        assert_eq!(
            store.node(l2_imm).map(|n| n.status),
            Some(NodeStatus::Active)
        );
        assert!(
            store
                .block("lifecycle/activation_l3")
                .is_some_and(|b| b.value.contains("Release Verification"))
        );
    }
}
