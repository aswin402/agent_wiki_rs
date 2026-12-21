//! Offline "Dream" Consolidation Cycle (inspired by Claude Code Auto Dream, Karpathy LLM Wiki lint,
//! Hindsight `reflect`, and Graphify community clustering).
//!
//! Runs five deterministic passes:
//! 1. Near-duplicate detection & Subjective Logic cumulative opinion fusion
//! 2. Chronic-failure skill/workflow pruning via Beta Upper Confidence Bound
//! 3. Community detection (label propagation over hyperedges) & `WikiPage` cluster synthesis
//! 4. MDL sequential workflow induction (staging `Candidate` workflows)
//! 5. Contradiction & graph health linting

use std::collections::{BTreeMap, BTreeSet};

use crate::evolve::workflow_miner::{InducedWorkflow, MinerConfig, mine_workflows};
use crate::graph::{ConflictAlert, HypergraphStore, active_conflicts};
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

/// Configuration for an offline Dream consolidation cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DreamConfig {
    /// Token Jaccard threshold above which two compatible active notes/facts merge.
    pub dedup_jaccard_threshold: f64,
    /// Minimum trials before a failing skill/workflow can be archived.
    pub prune_min_trials: u64,
    /// Upper confidence bound below which a procedural node is archived as broken.
    pub prune_ucb_threshold: f64,
    /// Minimum community size required to synthesize a `WikiPage` cluster hub.
    pub min_community_size: usize,
    /// Maximum label-propagation iterations for community detection.
    pub community_iterations: usize,
    /// MDL workflow miner parameters.
    pub miner: MinerConfig,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            dedup_jaccard_threshold: 0.72,
            prune_min_trials: 4,
            prune_ucb_threshold: 0.36,
            min_community_size: 4,
            community_iterations: 8,
            miner: MinerConfig::default(),
        }
    }
}

/// Diagnostic summary returned by [`run_dream_cycle`].
#[derive(Debug, Clone)]
pub struct DreamReport {
    /// Number of redundant notes/facts merged via Subjective Logic fusion.
    pub duplicates_merged: usize,
    /// Token savings freed from deduplicating active notes.
    pub tokens_compacted: usize,
    /// IDs of chronically failing procedural nodes archived.
    pub archived_procedures: Vec<NodeId>,
    /// Number of communities discovered.
    pub communities_detected: usize,
    /// Newly synthesized community `WikiPage` hub IDs.
    pub synthesized_wiki_pages: Vec<NodeId>,
    /// Newly induced `Candidate` workflows staged for Pareto gate validation.
    pub induced_workflows: Vec<InducedWorkflow>,
    /// Unresolved epistemic conflict alerts detected by the linter.
    pub unresolved_conflicts: Vec<ConflictAlert>,
}

/// Runs a full offline Dream consolidation cycle on `store`.
pub fn run_dream_cycle(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: DreamConfig,
) -> DreamReport {
    let (duplicates_merged, tokens_compacted) = merge_near_duplicates(store, now, cfg);
    let archived_procedures = prune_broken_procedures(store, now, cfg);
    let (communities_detected, synthesized_wiki_pages) =
        cluster_and_synthesize_wiki(store, now, cfg);
    let induced_workflows = mine_workflows(store, now, cfg.miner);
    let unresolved_conflicts = active_conflicts(store, now);

    DreamReport {
        duplicates_merged,
        tokens_compacted,
        archived_procedures,
        communities_detected,
        synthesized_wiki_pages,
        induced_workflows,
        unresolved_conflicts,
    }
}

/// Merges near-duplicate active `Fact` and `WikiPage` nodes via rare-token inverted blocking
/// (`O(N)` expected time) and Subjective Logic cumulative opinion fusion.
fn merge_near_duplicates(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: DreamConfig,
) -> (usize, usize) {
    use crate::retrieval::tokenizer::tokenize;
    use std::collections::HashMap;

    struct DedupItem {
        id: NodeId,
        kind: NodeKind,
        tokens: Vec<u64>,
        strength: f64,
        l2_tokens: usize,
    }

    let mut items = Vec::new();
    let mut token_df: HashMap<u64, usize> = HashMap::new();

    for n in store.nodes() {
        if n.status != NodeStatus::Active
            || !n.temporal.is_valid_at(now)
            || !matches!(n.kind, NodeKind::Fact | NodeKind::WikiPage)
        {
            continue;
        }
        let mut hashes: Vec<u64> = tokenize(&format!("{} {}", n.title, n.content.full))
            .into_iter()
            .map(|t| fnv1a_64(t.as_bytes()))
            .collect();
        hashes.sort_unstable();
        hashes.dedup();
        for &h in &hashes {
            *token_df.entry(h).or_insert(0) += 1;
        }
        items.push(DedupItem {
            id: n.id,
            kind: n.kind,
            tokens: hashes,
            strength: n.opinion.epistemic_strength(),
            l2_tokens: n.content.tokens_l2,
        });
    }

    // Rare-token inverted prefix blocking (AllPairs / PPJoin principle):
    // Two sets with Jaccard >= t MUST share at least one token among their rarest `ceil((1 - t) * |A|) + 1` tokens!
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    let max_bucket = 64_usize;
    for (idx, item) in items.iter().enumerate() {
        if item.tokens.is_empty() {
            continue;
        }
        let mut ranked: Vec<(usize, u64)> = item
            .tokens
            .iter()
            .map(|&h| (token_df.get(&h).copied().unwrap_or(1), h))
            .collect();
        ranked.sort_unstable();
        let prefix_len =
            (((1.0 - cfg.dedup_jaccard_threshold) * item.tokens.len() as f64).ceil() as usize + 1)
                .clamp(2, 6)
                .min(ranked.len());
        for &(_, h) in ranked.iter().take(prefix_len) {
            let bucket = buckets.entry(h).or_default();
            if bucket.len() < max_bucket {
                bucket.push(idx);
            }
        }
    }

    let mut merged_away = BTreeSet::new();
    let mut merges = Vec::new();
    let mut checked_pairs: std::collections::HashSet<(usize, usize)> =
        std::collections::HashSet::new();

    for bucket in buckets.values() {
        if bucket.len() < 2 {
            continue;
        }
        for a_pos in 0..bucket.len() {
            let i = bucket[a_pos];
            if merged_away.contains(&items[i].id) {
                continue;
            }
            for &j in &bucket[(a_pos + 1)..] {
                if merged_away.contains(&items[j].id) || items[i].kind != items[j].kind {
                    continue;
                }
                let pair = if i < j { (i, j) } else { (j, i) };
                if !checked_pairs.insert(pair) {
                    continue;
                }
                // Length-bound early prune: if min/max < threshold, Jaccard cannot reach threshold!
                let la = items[i].tokens.len();
                let lb = items[j].tokens.len();
                let (min_l, max_l) = if la <= lb { (la, lb) } else { (lb, la) };
                if max_l == 0 || (min_l as f64 / max_l as f64) < cfg.dedup_jaccard_threshold {
                    continue;
                }
                // Never merge incompatible structured claims.
                if let (Some(na), Some(nb)) = (store.node(items[i].id), store.node(items[j].id))
                    && let (Some(ca), Some(cb)) = (&na.claim_key, &nb.claim_key)
                    && ca.conflicts_with(cb)
                {
                    continue;
                }
                let jac = sorted_hash_jaccard(&items[i].tokens, &items[j].tokens);
                if jac >= cfg.dedup_jaccard_threshold {
                    let (keep_idx, drop_idx) = if items[i].strength >= items[j].strength {
                        (i, j)
                    } else {
                        (j, i)
                    };
                    merged_away.insert(items[drop_idx].id);
                    merges.push((
                        items[keep_idx].id,
                        items[drop_idx].id,
                        items[drop_idx].l2_tokens,
                    ));
                }
            }
        }
    }

    let mut tokens_compacted = 0_usize;
    for (keep_id, drop_id, dropped_tokens) in &merges {
        let Some((drop_op, drop_tags, drop_trust, drop_immutable)) = store
            .node(*drop_id)
            .map(|n| (n.opinion, n.tags.clone(), n.source_trust, n.immutable))
        else {
            continue;
        };
        if drop_immutable {
            continue;
        }

        if let Some(keeper) = store.node_mut(*keep_id) {
            keeper.opinion = keeper.opinion.cumulative_fuse(drop_op);
            keeper.actr.record_access(now);
            if drop_trust.authority_rank() > keeper.source_trust.authority_rank() {
                keeper.source_trust = drop_trust;
            }
            for tag in drop_tags {
                if !keeper.tags.contains(&tag) {
                    keeper.tags.push(tag);
                }
            }
            keeper.version = keeper.version.saturating_add(1);
        }

        if let Some(dropped) = store.node_mut(*drop_id) {
            dropped.status = NodeStatus::Superseded;
            dropped.temporal.close_tx(now);
        }

        let _ = store.add_hyperedge(
            EdgeKind::Supersedes,
            format!("dream_dedup:{drop_id}->{keep_id}"),
            vec![
                Participant::new(*drop_id, ParticipantRole::Older),
                Participant::new(*keep_id, ParticipantRole::Newer),
            ],
            1.0,
            drop_op,
            BiTemporal::at(now),
        );
        tokens_compacted += dropped_tokens;
    }

    (merges.len(), tokens_compacted)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn sorted_hash_jaccard(a: &[u64], b: &[u64]) -> f64 {
    let (mut i, mut j, mut inter) = (0, 0, 0_usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

/// Archives chronically failing procedural nodes whose optimistic UCB falls below threshold.
fn prune_broken_procedures(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: DreamConfig,
) -> Vec<NodeId> {
    let to_archive: Vec<NodeId> = store
        .nodes()
        .filter(|n| {
            n.kind.is_procedural()
                && n.status == NodeStatus::Active
                && !n.immutable
                && n.bandit.trials >= cfg.prune_min_trials
                && n.bandit.upper_confidence_bound(&[], 1.5) < cfg.prune_ucb_threshold
        })
        .map(|n| n.id)
        .collect();

    for &nid in &to_archive {
        if let Some(node) = store.node_mut(nid) {
            node.status = NodeStatus::Archived;
            node.temporal.close_valid(now);
        }
    }
    to_archive
}

/// Deterministic weighted label propagation over active hyperedges to cluster communities
/// and synthesize hub `WikiPage` indices for dense multi-node clusters.
fn cluster_and_synthesize_wiki(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: DreamConfig,
) -> (usize, Vec<NodeId>) {
    let active_nodes: Vec<NodeId> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && n.kind != NodeKind::Episode
                && n.temporal.is_valid_at(now)
        })
        .map(|n| n.id)
        .collect();

    if active_nodes.is_empty() {
        return (0, Vec::new());
    }

    let active_set: BTreeSet<NodeId> = active_nodes.iter().copied().collect();
    let mut labels: BTreeMap<NodeId, u64> = active_nodes.iter().map(|&id| (id, id.raw())).collect();

    // Build weighted neighbor lists across hyperedges.
    let mut neighbors: BTreeMap<NodeId, Vec<(NodeId, f64)>> = BTreeMap::new();
    for edge in store.edges() {
        if !edge.temporal.is_valid_at(now)
            || matches!(
                edge.kind,
                EdgeKind::Contradicts | EdgeKind::SkillFailsUnder | EdgeKind::Community
            )
        {
            continue;
        }
        let members: Vec<NodeId> = edge
            .participants
            .iter()
            .map(|p| p.node)
            .filter(|id| active_set.contains(id))
            .collect();
        if members.len() < 2 {
            continue;
        }
        let w = edge.effective_weight() / (members.len() as f64);
        for &u in &members {
            let list = neighbors.entry(u).or_default();
            for &v in &members {
                if u != v {
                    list.push((v, w));
                }
            }
        }
    }

    // Deterministic label propagation.
    for _ in 0..cfg.community_iterations {
        let mut changed = false;
        let prev_labels = labels.clone();
        for &u in &active_nodes {
            let Some(adj) = neighbors.get(&u) else {
                continue;
            };
            if adj.is_empty() {
                continue;
            }
            let mut score_by_label: BTreeMap<u64, f64> = BTreeMap::new();
            for &(v, w) in adj {
                if let Some(&lbl) = prev_labels.get(&v) {
                    *score_by_label.entry(lbl).or_insert(0.0) += w;
                }
            }
            if let Some((&best_lbl, _)) = score_by_label
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
                && prev_labels.get(&u) != Some(&best_lbl)
            {
                labels.insert(u, best_lbl);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Group communities and persist community_id on every clustered node.
    let mut communities: BTreeMap<u64, Vec<NodeId>> = BTreeMap::new();
    for (&nid, &cid) in &labels {
        communities.entry(cid).or_default().push(nid);
        if let Some(node) = store.node_mut(nid) {
            node.community_id = Some(cid);
        }
    }

    let mut synthesized = Vec::new();
    for (cid, members) in &communities {
        if members.len() < cfg.min_community_size {
            continue;
        }
        // Skip synthesis if community already contains an active WikiPage hub.
        let has_wiki_hub = members.iter().any(|&nid| {
            store
                .node(nid)
                .is_some_and(|n| n.kind == NodeKind::WikiPage && n.status == NodeStatus::Active)
        });
        if has_wiki_hub {
            continue;
        }

        // Synthesize a concise hub WikiPage linking the community's concepts, facts, and skills.
        let mut tag_freq: BTreeMap<String, usize> = BTreeMap::new();
        let mut bullets = Vec::new();
        for &nid in members.iter().take(10) {
            if let Some(node) = store.node(nid) {
                for t in &node.tags {
                    *tag_freq.entry(t.clone()).or_insert(0) += 1;
                }
                bullets.push(format!(
                    "- [{}] {}: {}",
                    node.kind, node.title, node.content.digest
                ));
            }
        }
        let mut top_tags: Vec<(String, usize)> = tag_freq.into_iter().collect();
        top_tags.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let tags: Vec<String> = top_tags.into_iter().take(5).map(|(t, _)| t).collect();
        let topic_name = if tags.is_empty() {
            format!("Cluster {cid}")
        } else {
            tags.iter().take(2).cloned().collect::<Vec<_>>().join(" / ")
        };

        let title = format!("Wiki Index: {topic_name}");
        let digest = format!(
            "Synthesized knowledge cluster ({} nodes) covering {}",
            members.len(),
            tags.join(", ")
        );
        let body = format!("# {title}\n\n{}\n", bullets.join("\n"));

        let hub_id = store.insert_raw_node(
            NodeDraft::new(NodeKind::WikiPage, title, body, now)
                .with_digest(digest)
                .with_tags(tags)
                .with_trust(SourceTrust::CuratedWiki, 0.85),
        );
        if let Some(hub) = store.node_mut(hub_id) {
            hub.community_id = Some(*cid);
        }

        let mut participants = vec![Participant::new(hub_id, ParticipantRole::Subject)];
        for &nid in members.iter().take(12) {
            participants.push(Participant::new(nid, ParticipantRole::Member));
        }
        let _ = store.add_hyperedge(
            EdgeKind::Community,
            format!("community:{cid}"),
            participants,
            0.80,
            Opinion::from_source(SourceTrust::CuratedWiki, 0.85),
            BiTemporal::at(now),
        );
        synthesized.push(hub_id);
    }

    (communities.len(), synthesized)
}
