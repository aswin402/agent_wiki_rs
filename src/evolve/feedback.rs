//! Online episode recording, discounted Bayesian credit assignment, Hebbian hyperedge plasticity,
//! and automatic pitfall attachment on failure.

use std::collections::BTreeSet;

use crate::error::Result;
use crate::evolve::curator::attribute_episode_to_playbook_bullets;
use crate::graph::{EpisodeOutcome, EpisodeRecord, HypergraphStore};
use crate::model::{
    BiTemporal, EdgeKind, EpisodeId, NodeDraft, NodeId, NodeKind, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

/// Input describing a completed agent task episode for closed-loop learning.
#[derive(Debug, Clone)]
pub struct EpisodeFeedback {
    /// Timestamp when the episode completed.
    pub timestamp: Timestamp,
    /// Original query or task prompt.
    pub query: String,
    /// Context/domain tags for conditional skill bandit updates.
    pub context_tags: Vec<String>,
    /// Nodes that were placed into working context.
    pub retrieved_nodes: Vec<NodeId>,
    /// Nodes actually cited/useful in solving the task.
    pub useful_nodes: Vec<NodeId>,
    /// Ordered sequence of action/skill names executed during the episode.
    pub action_sequence: Vec<String>,
    /// `Skill` or `Workflow` node IDs invoked during the episode.
    pub invoked_procedures: Vec<NodeId>,
    /// Task outcome (`Success`, `Partial`, `Failure`).
    pub outcome: EpisodeOutcome,
    /// Normalized execution efficiency in `(0, 1]` (higher = fewer wasted steps/tokens).
    pub efficiency: f64,
    /// Optional observed failure pitfall description.
    pub error_note: Option<String>,
    /// Context entity/fact nodes active when a failure occurred (for `SkillFailsUnder` attachment).
    pub failure_context_nodes: Vec<NodeId>,
}

/// Summary of mutations applied by [`record_episode_feedback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedbackSummary {
    /// Recorded episode ID.
    pub episode_id: EpisodeId,
    /// Number of procedural nodes whose discounted Beta bandits were updated.
    pub procedures_updated: usize,
    /// Number of nodes whose ACT-R trace was reinforced.
    pub nodes_reinforced: usize,
    /// Number of hyperedges whose Hebbian weight was adjusted.
    pub edges_adjusted: usize,
    /// Number of hyperedges whose `Cognee`-style `feedback_weight` was reinforced or attenuated.
    pub feedback_edges_updated: usize,
    /// Number of individual ACE playbook bullets credited (`helpful++`) or blamed (`harmful++`).
    pub bullets_attributed: usize,
    /// Optional newly synthesized pitfall node ID created on failure.
    pub pitfall_node: Option<NodeId>,
}

/// Summary of an [`apply_edge_feedback_weights`] reinforcement / distractor-attenuation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EdgeFeedbackReport {
    /// Helpful path edges reinforced toward `2.5`.
    pub reinforced: usize,
    /// Misleading or failed path edges attenuated toward `0.25`.
    pub attenuated: usize,
}

/// Applies `Cognee`-style dynamic retrieval `feedback_weight` updates across traversed hyperedges:
/// - Edges connecting pairs of `useful_nodes` on `Success` are reinforced (`-> 2.5`).
/// - Edges bridging from active context into `retrieved_nodes \ useful_nodes` (misleading
///   distractors) are attenuated (`-> 0.25`), even when the episode ultimately succeeded.
/// - On `Failure`, all edges touching retrieved/useful paths are attenuated.
pub fn apply_edge_feedback_weights(
    store: &mut HypergraphStore,
    useful_nodes: &[NodeId],
    retrieved_nodes: &[NodeId],
    outcome: EpisodeOutcome,
    learning_rate: f64,
) -> EdgeFeedbackReport {
    let lr = learning_rate.clamp(0.05, 0.80);
    let useful: BTreeSet<NodeId> = useful_nodes.iter().copied().collect();
    let retrieved: BTreeSet<NodeId> = retrieved_nodes.iter().copied().collect();
    let distractors: BTreeSet<NodeId> = retrieved.difference(&useful).copied().collect();

    let mut candidate_edges = BTreeSet::new();
    for nid in useful.union(&retrieved) {
        candidate_edges.extend(store.incident_edges(*nid).iter().copied());
    }

    let mut rep = EdgeFeedbackReport::default();
    for eid in candidate_edges {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if matches!(
            edge.kind,
            EdgeKind::BelongsToSet
                | EdgeKind::SkillAppliesTo
                | EdgeKind::SkillRequires
                | EdgeKind::WorkflowStep
                | EdgeKind::SkillFailsUnder
        ) || edge.temporal.valid_to.is_some()
        {
            continue;
        }
        let u_cnt = edge
            .participants
            .iter()
            .filter(|p| useful.contains(&p.node))
            .count();
        let d_cnt = edge
            .participants
            .iter()
            .filter(|p| distractors.contains(&p.node))
            .count();
        let r_cnt = edge
            .participants
            .iter()
            .filter(|p| retrieved.contains(&p.node))
            .count();

        let delta = match outcome {
            EpisodeOutcome::Success => {
                if u_cnt >= 2 {
                    Some((1.0 + lr).min(1.65))
                } else if d_cnt >= 1 && (u_cnt >= 1 || r_cnt >= 2) {
                    Some((1.0 - 0.75 * lr).max(0.55))
                } else {
                    None
                }
            }
            EpisodeOutcome::Partial => {
                if u_cnt >= 2 {
                    Some((1.0 + 0.35 * lr).min(1.30))
                } else if d_cnt >= 1 && r_cnt >= 2 {
                    Some((1.0 - 0.45 * lr).max(0.70))
                } else {
                    None
                }
            }
            EpisodeOutcome::Failure => {
                if r_cnt >= 2 || u_cnt >= 2 || d_cnt >= 1 {
                    Some((1.0 - lr).max(0.50))
                } else {
                    None
                }
            }
        };

        if let Some(mult) = delta
            && let Some(em) = store.edge_mut(eid)
        {
            em.feedback_weight = (em.feedback_weight * mult).clamp(0.25, 2.5);
            if mult >= 1.0 {
                rep.reinforced += 1;
            } else {
                rep.attenuated += 1;
            }
        }
    }
    rep
}

/// Applies online credit assignment from an executed agent episode into the hypergraph.
pub fn record_episode_feedback(
    store: &mut HypergraphStore,
    fb: EpisodeFeedback,
) -> Result<FeedbackSummary> {
    let reward = fb.outcome.reward();
    let eff = fb.efficiency.clamp(0.05, 1.0);

    // 1. Update non-stationary discounted Beta-Bernoulli bandits on invoked Skills/Workflows.
    let mut procedures_updated = 0_usize;
    for &proc_id in &fb.invoked_procedures {
        if let Some(node) = store.node_mut(proc_id) {
            node.bandit.observe(reward, eff, &fb.context_tags);
            if fb.outcome == EpisodeOutcome::Success {
                node.actr.record_access(fb.timestamp);
            }
            procedures_updated += 1;
        }
    }

    // 2. ACT-R reinforcement ONLY on truly useful nodes (not retrieved noise!).
    let mut reinforced_set = BTreeSet::new();
    for &nid in &fb.useful_nodes {
        if let Some(node) = store.node_mut(nid) {
            node.actr.record_access(fb.timestamp);
            reinforced_set.insert(nid);
        }
    }

    // 3. Hebbian hyperedge plasticity: strengthen co-used subgraph on success, weaken dead trails on failure.
    let useful_set: BTreeSet<NodeId> = fb
        .useful_nodes
        .iter()
        .chain(fb.invoked_procedures.iter())
        .copied()
        .collect();
    let mut edges_adjusted = 0_usize;

    if useful_set.len() >= 2 {
        let candidate_edges: BTreeSet<_> = useful_set
            .iter()
            .flat_map(|&nid| store.incident_edges(nid).iter().copied())
            .collect();

        let mut found_existing_coactivation = false;
        for eid in candidate_edges {
            let shared_count = store.edge(eid).map_or(0, |edge| {
                edge.participants
                    .iter()
                    .filter(|p| useful_set.contains(&p.node))
                    .count()
            });
            if shared_count >= 2
                && let Some(edge) = store.edge_mut(eid)
            {
                found_existing_coactivation = true;
                match fb.outcome {
                    EpisodeOutcome::Success => {
                        edge.hebbian_weight = (edge.hebbian_weight * 1.12).min(3.5);
                    }
                    EpisodeOutcome::Partial => {
                        edge.hebbian_weight = (edge.hebbian_weight * 1.03).min(3.5);
                    }
                    EpisodeOutcome::Failure => {
                        edge.hebbian_weight = (edge.hebbian_weight * 0.88).max(0.20);
                    }
                }
                edges_adjusted += 1;
            }
        }

        // On novel successful co-usage, mint an `EpisodeTrace` hyperedge connecting the useful constellation.
        if fb.outcome == EpisodeOutcome::Success && !found_existing_coactivation {
            let participants: Vec<Participant> = useful_set
                .iter()
                .take(8)
                .map(|&nid| {
                    let role = if fb.invoked_procedures.contains(&nid) {
                        ParticipantRole::Procedure
                    } else {
                        ParticipantRole::Context
                    };
                    Participant::new(nid, role)
                })
                .collect();
            if participants.len() >= 2 {
                let _ = store.add_hyperedge(
                    EdgeKind::EpisodeTrace,
                    format!("episode_trace:{}", fb.timestamp.raw()),
                    participants,
                    0.85,
                    Opinion::from_source(SourceTrust::AgentObserved, 0.85),
                    BiTemporal::at(fb.timestamp),
                );
                edges_adjusted += 1;
            }
        }
    }

    // 3B. `Cognee`-style hyperedge `feedback_weight` reinforcement & distractor-path attenuation.
    let useful_for_fb: Vec<NodeId> = useful_set.iter().copied().collect();
    let edge_fb_rep =
        apply_edge_feedback_weights(store, &useful_for_fb, &fb.retrieved_nodes, fb.outcome, 0.25);
    let feedback_edges_updated = edge_fb_rep.reinforced + edge_fb_rep.attenuated;

    // 4. Automatic pitfall synthesis & `SkillFailsUnder` hyperedge attachment on failure.
    let mut pitfall_node = None;
    if fb.outcome == EpisodeOutcome::Failure
        && let Some(ref err_text) = fb.error_note
        && !err_text.trim().is_empty()
        && !fb.invoked_procedures.is_empty()
    {
        let pf_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                format!("Pitfall: {}", truncate_title(err_text, 48)),
                err_text.clone(),
                fb.timestamp,
            )
            .with_tags(fb.context_tags.clone())
            .with_trust(SourceTrust::AgentObserved, 0.88),
        );
        pitfall_node = Some(pf_id);

        for &proc_id in &fb.invoked_procedures {
            let mut participants = vec![
                Participant::new(proc_id, ParticipantRole::Procedure),
                Participant::new(pf_id, ParticipantRole::Context),
            ];
            for &ctx_id in &fb.failure_context_nodes {
                if ctx_id != proc_id && ctx_id != pf_id {
                    participants.push(Participant::new(ctx_id, ParticipantRole::Context));
                }
            }
            let _ = store.add_hyperedge(
                EdgeKind::SkillFailsUnder,
                format!("fails_under:{proc_id}"),
                participants,
                1.0,
                Opinion::from_source(SourceTrust::AgentObserved, 0.88),
                BiTemporal::at(fb.timestamp),
            );
            edges_adjusted += 1;
        }
    }

    // 4B. Bullet-level ACE credit assignment: attribute success/failure to matching playbook bullets!
    let mut bullets_attributed = 0_usize;
    for &proc_id in &fb.invoked_procedures {
        bullets_attributed += attribute_episode_to_playbook_bullets(
            store,
            proc_id,
            fb.outcome,
            &fb.query,
            &fb.action_sequence,
            fb.error_note.as_deref(),
        );
    }

    // 5. Persist structured episode record for MDL workflow mining and held-out replay gates.
    let episode_id = store.push_episode(EpisodeRecord {
        id: EpisodeId(0),
        timestamp: fb.timestamp,
        query: fb.query,
        context_tags: fb.context_tags,
        retrieved_nodes: fb.retrieved_nodes,
        useful_nodes: fb.useful_nodes,
        action_sequence: fb.action_sequence,
        invoked_procedures: fb.invoked_procedures,
        outcome: fb.outcome,
        efficiency: eff,
        error_note: fb.error_note,
    });

    Ok(FeedbackSummary {
        episode_id,
        procedures_updated,
        nodes_reinforced: reinforced_set.len(),
        edges_adjusted,
        feedback_edges_updated,
        bullets_attributed,
        pitfall_node,
    })
}

fn truncate_title(text: &str, max_chars: usize) -> String {
    let mut s = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= max_chars {
            s.push_str("...");
            break;
        }
        s.push(ch);
    }
    s
}
