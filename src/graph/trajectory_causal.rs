//! `AMA-Bench` / `AMA-Agent` Objective Action–Observation Causality Graph (`arXiv:2602.22769`,
//! ICML 2026, pure `std` Rust, `#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Flat similarity search destroys objective causal trajectories inside long-horizon autonomous
//! agent loops (`State -> Action/ToolCall -> Observation -> MutatedState`). For example, when
//! step #3 mutates `TLS_MIN_VERSION=1.3` and step #42 fails with `"handshake alert 70"` (zero
//! lexical overlap!), vector/BM25 retrieval misses step #3 completely.
//!
//! This module builds an objective **Dataflow & Causal Trajectory Graph** inside [`HypergraphStore`]:
//! - Records each `(step_idx, action, state_reads, state_writes, observation, succeeded)` step,
//! - Automatically links every state-key read at step `j` to the **most recent prior step `i < j`**
//!   that mutated that exact state key via typed `EdgeKind::CodeCalls` / `"state_caused"` causal
//!   hyperedges + chronological `EdgeKind::NextPassage` links,
//! - Runs backward causal traversal ([`trace_failure_root_cause`]) from any failed observation
//!   step to recover the exact upstream state-mutating action steps even with **zero lexical overlap**!

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::error::Result;
use crate::graph::{HypergraphStore, retain_node};
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, Opinion, Participant, ParticipantRole,
    SourceTrust, Timestamp,
};

/// Frontmatter key marking the trajectory run identifier.
pub const TRAJ_RUN_KEY: &str = "ama_trajectory_run";
/// Frontmatter key marking the step sequence number inside a trajectory.
pub const TRAJ_STEP_KEY: &str = "ama_step_idx";
/// Frontmatter key listing state keys mutated by an action step.
pub const TRAJ_WRITES_KEY: &str = "ama_state_writes";
/// Frontmatter key listing state keys read/depended upon by an action step.
pub const TRAJ_READS_KEY: &str = "ama_state_reads";
/// Frontmatter key marking whether a trajectory step succeeded (`"true"` / `"false"`).
pub const TRAJ_OK_KEY: &str = "ama_succeeded";

/// Single structured environment-interaction step in an autonomous agent trajectory (`AMA-Bench`).
#[derive(Debug, Clone)]
pub struct TrajectoryStep {
    /// Monotonic 0-based or 1-based step index inside the trajectory.
    pub step_idx: usize,
    /// Action / tool call invoked by the agent (e.g. `"edit_config"`, `"run_tests"`).
    pub action: String,
    /// Objective environment observation returned by the tool.
    pub observation: String,
    /// Environment / configuration / file state keys READ by this step.
    pub state_reads: Vec<String>,
    /// Environment / configuration / file state keys MUTATED by this step.
    pub state_writes: Vec<String>,
    /// Whether this step succeeded (`false` marks an error/failure observation).
    pub succeeded: bool,
    /// Step execution timestamp.
    pub timestamp: Timestamp,
}

/// Telemetry from [`record_causal_trajectory`].
#[derive(Debug, Clone, Default)]
pub struct CausalTrajectoryReport {
    /// Trajectory run identifier.
    pub run_id: String,
    /// Ordered step node IDs created in `store`.
    pub step_node_ids: Vec<NodeId>,
    /// Number of objective write->read dataflow causal edges wired across steps.
    pub dataflow_edges_wired: usize,
    /// Number of chronological next-step edges wired.
    pub temporal_edges_wired: usize,
}

/// One upstream causal step recovered by [`trace_failure_root_cause`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalRootCauseHop {
    /// Upstream action node ID.
    pub node_id: NodeId,
    /// Step index inside the trajectory.
    pub step_idx: usize,
    /// Causal hop distance backwards from the failure step (`1` = direct upstream mutator).
    pub hops_back: usize,
    /// Shared state key connecting this upstream mutation to the downstream failure chain.
    pub via_state_key: String,
    /// Action/title summary.
    pub title: String,
}

/// Backward causal diagnosis returned by [`trace_failure_root_cause`].
#[derive(Debug, Clone)]
pub struct FailureRootCauseReport {
    /// Failed observation node ID being diagnosed.
    pub failed_node_id: NodeId,
    /// Ranked upstream state-mutating causal ancestors (earliest / deepest root causes preserved).
    pub causal_ancestors: Vec<CausalRootCauseHop>,
    /// Earliest causal root-cause node in the backward dataflow chain (if any).
    pub earliest_root_cause: Option<CausalRootCauseHop>,
}

/// Records an autonomous agent's `(Action, StateReads, StateWrites, Observation)` trajectory into
/// `store`, automatically wiring write->read dataflow causality edges across arbitrary step gaps!
pub fn record_causal_trajectory(
    store: &mut HypergraphStore,
    run_id: &str,
    steps: &[TrajectoryStep],
) -> Result<CausalTrajectoryReport> {
    let mut rep = CausalTrajectoryReport {
        run_id: run_id.to_string(),
        ..CausalTrajectoryReport::default()
    };
    let mut last_writer_by_key: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut prev_step_node: Option<NodeId> = None;

    for step in steps {
        let status_tag = if step.succeeded { "OK" } else { "FAIL" };
        let title = format!(
            "[{run_id}#{}] {} ({status_tag})",
            step.step_idx, step.action
        );
        let body = format!(
            "Action: {}\nObservation: {}\nReads: {}\nWrites: {}\nStatus: {status_tag}",
            step.action,
            step.observation,
            step.state_reads.join(", "),
            step.state_writes.join(", "),
        );
        let digest = format!(
            "Step #{}: {} -> {} ({status_tag})",
            step.step_idx,
            step.action,
            step.observation.chars().take(110).collect::<String>()
        );
        let mut draft = NodeDraft::new(NodeKind::Episode, title, body, step.timestamp)
            .with_digest(digest)
            .with_trust(SourceTrust::AgentObserved, 0.90);
        draft
            .extra_frontmatter
            .insert(TRAJ_RUN_KEY.to_string(), run_id.to_string());
        draft
            .extra_frontmatter
            .insert(TRAJ_STEP_KEY.to_string(), step.step_idx.to_string());
        draft
            .extra_frontmatter
            .insert(TRAJ_WRITES_KEY.to_string(), step.state_writes.join(","));
        draft
            .extra_frontmatter
            .insert(TRAJ_READS_KEY.to_string(), step.state_reads.join(","));
        draft
            .extra_frontmatter
            .insert(TRAJ_OK_KEY.to_string(), step.succeeded.to_string());

        let ret = retain_node(store, draft)?;
        let cur_id = ret.node_id;
        rep.step_node_ids.push(cur_id);

        // Chronological link from immediate predecessor.
        if let Some(prev) = prev_step_node {
            let _ = store.add_hyperedge(
                EdgeKind::NextPassage,
                "next_trajectory_step",
                vec![
                    Participant::new(prev, ParticipantRole::Subject),
                    Participant::new(cur_id, ParticipantRole::Object),
                ],
                1.0,
                Opinion::default(),
                BiTemporal::new(step.timestamp, step.timestamp),
            );
            rep.temporal_edges_wired += 1;
        }

        // Objective Write -> Read dataflow causal links (bridges arbitrary step distances!).
        let mut linked_pairs: BTreeSet<(NodeId, String)> = BTreeSet::new();
        for key in &step.state_reads {
            let norm = key.trim().to_ascii_lowercase();
            if norm.is_empty() {
                continue;
            }
            if let Some(&writer_id) = last_writer_by_key.get(&norm)
                && writer_id != cur_id
                && linked_pairs.insert((writer_id, norm.clone()))
            {
                let _ = store.add_hyperedge(
                    EdgeKind::CodeCalls,
                    format!("state_caused:{norm}"),
                    vec![
                        Participant::new(writer_id, ParticipantRole::Subject),
                        Participant::new(cur_id, ParticipantRole::Object),
                    ],
                    1.35,
                    Opinion::default(),
                    BiTemporal::new(step.timestamp, step.timestamp),
                );
                rep.dataflow_edges_wired += 1;
            }
        }

        for key in &step.state_writes {
            let norm = key.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                last_writer_by_key.insert(norm, cur_id);
            }
        }
        prev_step_node = Some(cur_id);
    }

    Ok(rep)
}

/// Traces backward along objective `state_caused:<key>` dataflow edges from `failed_node_id`
/// to identify every upstream state-mutating action responsible for the failure, respecting
/// strict temporal monotonicity (`ancestor.timestamp <= descendant.timestamp`).
#[must_use]
pub fn trace_failure_root_cause(
    store: &HypergraphStore,
    failed_node_id: NodeId,
    max_depth: usize,
) -> FailureRootCauseReport {
    let mut visited: BTreeSet<NodeId> = BTreeSet::new();
    visited.insert(failed_node_id);
    let mut queue: VecDeque<(NodeId, usize)> = VecDeque::new();
    queue.push_back((failed_node_id, 0));
    let mut ancestors: Vec<CausalRootCauseHop> = Vec::new();

    while let Some((cur_id, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        let cur_ts = store
            .node(cur_id)
            .map_or(Timestamp::new(u64::MAX), |n| n.temporal.valid_from);

        for &eid in store.incident_edges(cur_id) {
            let Some(edge) = store.edge(eid) else {
                continue;
            };
            let Some(state_key) = edge.label.strip_prefix("state_caused:") else {
                continue;
            };
            let is_object = edge
                .participants
                .iter()
                .any(|p| p.node == cur_id && p.role == ParticipantRole::Object);
            if !is_object {
                continue;
            }
            for p in &edge.participants {
                if p.role != ParticipantRole::Subject || visited.contains(&p.node) {
                    continue;
                }
                let Some(anc_node) = store.node(p.node) else {
                    continue;
                };
                // Enforce Allen-13 temporal consistency: a cause cannot occur after its effect!
                if anc_node.temporal.valid_from.raw() > cur_ts.raw() {
                    continue;
                }
                visited.insert(p.node);
                let step_idx = anc_node
                    .extra_frontmatter
                    .get(TRAJ_STEP_KEY)
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0);
                ancestors.push(CausalRootCauseHop {
                    node_id: p.node,
                    step_idx,
                    hops_back: depth + 1,
                    via_state_key: state_key.to_string(),
                    title: anc_node.title.clone(),
                });
                queue.push_back((p.node, depth + 1));
            }
        }
    }

    // Order by causal chain depth descending (deepest / earliest root cause first for diagnosis).
    let earliest_root_cause = ancestors
        .iter()
        .max_by(|a, b| {
            a.hops_back
                .cmp(&b.hops_back)
                .then_with(|| b.step_idx.cmp(&a.step_idx))
        })
        .cloned();

    FailureRootCauseReport {
        failed_node_id,
        causal_ancestors: ancestors,
        earliest_root_cause,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ama_causality_graph_recovers_zero_overlap_root_cause_across_40_distractor_steps() {
        let mut store = HypergraphStore::new();
        let mut steps = Vec::new();

        // Step 1 mutates `envoy_cipher_suite` (NO mention of "alert 70" or "handshake"!).
        steps.push(TrajectoryStep {
            step_idx: 1,
            action: "patch_proxy_yaml".to_string(),
            observation: "Updated cipher list to strict ChaCha20-only profile.".to_string(),
            state_reads: vec!["repo_head".to_string()],
            state_writes: vec!["envoy_cipher_suite".to_string()],
            succeeded: true,
            timestamp: Timestamp::new(100),
        });

        // 38 unrelated intermediate tool calls with zero connection to cipher suite.
        for i in 2..=39 {
            steps.push(TrajectoryStep {
                step_idx: i,
                action: format!("lint_module_{i}"),
                observation: format!("Formatting clean in crate module {i}."),
                state_reads: vec![format!("mod_{i}")],
                state_writes: vec![format!("lint_ok_{i}")],
                succeeded: true,
                timestamp: Timestamp::new(100 + i as u64 * 5),
            });
        }

        // Step 40 compiles proxy bundle reading `envoy_cipher_suite` -> writes `staging_proxy_img`.
        steps.push(TrajectoryStep {
            step_idx: 40,
            action: "build_staging_proxy".to_string(),
            observation: "Container image digest sha256:abc123 built cleanly.".to_string(),
            state_reads: vec!["envoy_cipher_suite".to_string()],
            state_writes: vec!["staging_proxy_img".to_string()],
            succeeded: true,
            timestamp: Timestamp::new(400),
        });

        // Step 41 fails with an opaque error message ("fatal alert 70") reading `staging_proxy_img`!
        steps.push(TrajectoryStep {
            step_idx: 41,
            action: "smoke_probe_legacy_client".to_string(),
            observation: "Connection aborted with fatal alert 70 from peer.".to_string(),
            state_reads: vec!["staging_proxy_img".to_string()],
            state_writes: Vec::new(),
            succeeded: false,
            timestamp: Timestamp::new(410),
        });

        let rec = record_causal_trajectory(&mut store, "deploy-run-9", &steps).expect("record");
        assert_eq!(rec.step_node_ids.len(), 41);
        assert_eq!(rec.dataflow_edges_wired, 2);

        let failed_id = *rec.step_node_ids.last().expect("failed step");
        let root_id = rec.step_node_ids[0];
        let diag = trace_failure_root_cause(&store, failed_id, 5);
        assert_eq!(diag.causal_ancestors.len(), 2);
        let earliest = diag.earliest_root_cause.expect("must recover root cause");
        assert_eq!(earliest.node_id, root_id);
        assert_eq!(earliest.step_idx, 1);
        assert_eq!(earliest.via_state_key, "envoy_cipher_suite");
    }
}
