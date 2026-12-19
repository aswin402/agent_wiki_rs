//! Minimum Description Length (MDL) Sequential Workflow Induction.
//!
//! Mines recurring successful action/skill sequences from episode logs and distills
//! staged `Candidate` `Workflow` nodes only when compressing the sequence achieves
//! positive MDL bit-savings AND high empirical success rate.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::{EpisodeOutcome, HypergraphStore};
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

/// Hyperparameters governing MDL workflow mining.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinerConfig {
    /// Minimum number of successful episodes containing a sequence.
    pub min_support: usize,
    /// Minimum sequence length (`>= 2`).
    pub min_len: usize,
    /// Maximum sequence length.
    pub max_len: usize,
    /// Minimum Laplace-smoothed empirical success probability.
    pub min_success_rate: f64,
    /// Bit cost per action symbol in MDL description length.
    pub symbol_bits: f64,
    /// Fixed header bit overhead for storing a new workflow definition.
    pub header_bits: f64,
    /// Maximum number of new candidate workflows distilled per mining pass.
    pub max_candidates_per_pass: usize,
}

impl Default for MinerConfig {
    fn default() -> Self {
        Self {
            min_support: 3,
            min_len: 2,
            max_len: 5,
            min_success_rate: 0.72,
            symbol_bits: 6.0,
            header_bits: 14.0,
            max_candidates_per_pass: 4,
        }
    }
}

/// Metadata describing a newly distilled candidate `Workflow` node.
#[derive(Debug, Clone, PartialEq)]
pub struct InducedWorkflow {
    /// Newly created `Workflow` node ID (created in `NodeStatus::Candidate`).
    pub node_id: NodeId,
    /// Ordered step sequence induced from episodes.
    pub steps: Vec<String>,
    /// Number of successful supporting episodes.
    pub support: usize,
    /// Empirical Laplace-smoothed success probability.
    pub success_rate: f64,
    /// Net MDL description-length savings in bits (`> 0`).
    pub mdl_gain_bits: f64,
}

#[derive(Default)]
struct PatternStats {
    successes: usize,
    failures: usize,
    tags: BTreeMap<String, usize>,
    linked_nodes: BTreeMap<NodeId, usize>,
    sample_queries: Vec<String>,
}

struct ScoredPattern {
    steps: Vec<String>,
    support: usize,
    success_rate: f64,
    mdl_gain_bits: f64,
    score: f64,
    tags: Vec<String>,
    linked_nodes: Vec<NodeId>,
    sample_queries: Vec<String>,
}

/// Mines episode histories and stages MDL-optimal `Candidate` `Workflow` nodes in `store`.
pub fn mine_workflows(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: MinerConfig,
) -> Vec<InducedWorkflow> {
    if store.episodes().len() < cfg.min_support {
        return Vec::new();
    }

    // Index existing workflow step signatures so we never duplicate an already-induced workflow.
    let existing_signatures: BTreeSet<Vec<String>> = store
        .nodes()
        .filter(|n| n.kind == NodeKind::Workflow && n.status != NodeStatus::Archived)
        .filter(|n| !n.workflow_steps.is_empty())
        .map(|n| normalize_steps(&n.workflow_steps))
        .collect();

    let mut stats: BTreeMap<Vec<String>, PatternStats> = BTreeMap::new();

    for ep in store.episodes() {
        let norm_seq = normalize_steps(&ep.action_sequence);
        if norm_seq.len() < cfg.min_len {
            continue;
        }
        // Track unique contiguous sub-patterns per episode so repeated loops don't inflate support.
        let mut seen_in_ep = BTreeSet::new();
        let max_l = cfg.max_len.min(norm_seq.len());
        for len in cfg.min_len..=max_l {
            for start in 0..=(norm_seq.len() - len) {
                let pat = norm_seq[start..start + len].to_vec();
                if !seen_in_ep.insert(pat.clone()) {
                    continue;
                }
                let entry = stats.entry(pat).or_default();
                match ep.outcome {
                    EpisodeOutcome::Success => {
                        entry.successes += 1;
                        for tag in &ep.context_tags {
                            *entry.tags.entry(tag.to_ascii_lowercase()).or_insert(0) += 1;
                        }
                        for &nid in &ep.useful_nodes {
                            *entry.linked_nodes.entry(nid).or_insert(0) += 1;
                        }
                        for &pid in &ep.invoked_procedures {
                            *entry.linked_nodes.entry(pid).or_insert(0) += 1;
                        }
                        if entry.sample_queries.len() < 3 {
                            entry.sample_queries.push(ep.query.clone());
                        }
                    }
                    EpisodeOutcome::Partial => {
                        // Partial counts lightly toward neither pure failure nor pure success.
                    }
                    EpisodeOutcome::Failure => {
                        entry.failures += 1;
                    }
                }
            }
        }
    }

    // Score each candidate pattern by net MDL bit-compression gain * empirical success rate.
    let mut candidates = Vec::new();
    for (pat, st) in stats {
        if st.successes < cfg.min_support || existing_signatures.contains(&pat) {
            continue;
        }
        let success_rate =
            (st.successes as f64 + 1.0) / ((st.successes + st.failures) as f64 + 2.0);
        if success_rate < cfg.min_success_rate {
            continue;
        }
        let k = pat.len() as f64;
        // MDL savings: replacing `support` occurrences of length `k` with 1 symbol,
        // minus the one-time description length of storing the workflow table entry.
        let savings = st.successes as f64 * (k - 1.0) * cfg.symbol_bits;
        let def_cost = k * cfg.symbol_bits + cfg.header_bits;
        let mdl_gain = savings - def_cost;
        if mdl_gain <= 0.0 {
            continue;
        }

        let mut tags: Vec<(String, usize)> = st.tags.into_iter().collect();
        tags.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_tags: Vec<String> = tags.into_iter().take(5).map(|(t, _)| t).collect();

        let mut linked: Vec<(NodeId, usize)> = st.linked_nodes.into_iter().collect();
        linked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_linked: Vec<NodeId> = linked.into_iter().take(6).map(|(n, _)| n).collect();

        candidates.push(ScoredPattern {
            steps: pat,
            support: st.successes,
            success_rate,
            mdl_gain_bits: mdl_gain,
            score: mdl_gain * success_rate,
            tags: top_tags,
            linked_nodes: top_linked,
            sample_queries: st.sample_queries,
        });
    }

    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.steps.len().cmp(&a.steps.len()))
            .then_with(|| a.steps.cmp(&b.steps))
    });

    // Subsumption filter: avoid staging shorter sub-sequences completely covered by a higher-MDL workflow.
    let mut selected: Vec<ScoredPattern> = Vec::new();
    for cand in candidates {
        let subsumed = selected
            .iter()
            .any(|winner| is_subslice(&cand.steps, &winner.steps));
        if !subsumed {
            selected.push(cand);
            if selected.len() >= cfg.max_candidates_per_pass {
                break;
            }
        }
    }

    // Materialize staged Candidate Workflow nodes and bind hyperedges to their constituent skills/contexts.
    let mut induced = Vec::with_capacity(selected.len());
    for pat in selected {
        let title = format!("Workflow: {}", pat.steps.join(" -> "));
        let digest = format!(
            "Distilled {}-step workflow ({}x verified, {:.0}% success): {}",
            pat.steps.len(),
            pat.support,
            pat.success_rate * 100.0,
            pat.steps.join(" -> ")
        );
        let body = format!(
            "# {title}\n\nInduced via MDL compression (+{:.1} bits, support={}, success={:.1}%).\n\n## Steps\n{}\n\n## Trigger Queries\n{}",
            pat.mdl_gain_bits,
            pat.support,
            pat.success_rate * 100.0,
            pat.steps
                .iter()
                .enumerate()
                .map(|(i, s)| format!("{}. `{s}`", i + 1))
                .collect::<Vec<_>>()
                .join("\n"),
            pat.sample_queries
                .iter()
                .map(|q| format!("- {q}"))
                .collect::<Vec<_>>()
                .join("\n"),
        );

        let mut triggers = pat.sample_queries.clone();
        triggers.extend(pat.steps.clone());

        let draft = NodeDraft::new(NodeKind::Workflow, title, body, now)
            .with_digest(digest)
            .with_tags(pat.tags.clone())
            .with_triggers(triggers)
            .with_trust(SourceTrust::CuratedWiki, pat.success_rate.clamp(0.6, 0.95))
            .with_status(NodeStatus::Candidate)
            .with_workflow_steps(pat.steps.clone());

        let wf_id = store.insert_raw_node(draft);

        // Seed the workflow's bandit with discounted evidence from its supporting episodes.
        if let Some(node) = store.node_mut(wf_id) {
            let seeds = pat.support.min(4);
            for _ in 0..seeds {
                node.bandit.observe(pat.success_rate, 0.92, &pat.tags);
            }
        }

        // Connect the new workflow to its co-occurring skills & precondition entities via `WorkflowStep`.
        if !pat.linked_nodes.is_empty() {
            let mut participants = vec![Participant::new(wf_id, ParticipantRole::Procedure)];
            for nid in pat.linked_nodes {
                if nid != wf_id {
                    let role = store.node(nid).map_or(ParticipantRole::Context, |n| {
                        if n.kind == NodeKind::Skill {
                            ParticipantRole::Member
                        } else {
                            ParticipantRole::Precondition
                        }
                    });
                    participants.push(Participant::new(nid, role));
                }
            }
            if participants.len() >= 2 {
                let _ = store.add_hyperedge(
                    EdgeKind::WorkflowStep,
                    format!("induced_workflow:{wf_id}"),
                    participants,
                    1.15,
                    Opinion::from_source(SourceTrust::CuratedWiki, pat.success_rate),
                    BiTemporal::at(now),
                );
            }
        }

        induced.push(InducedWorkflow {
            node_id: wf_id,
            steps: pat.steps,
            support: pat.support,
            success_rate: pat.success_rate,
            mdl_gain_bits: pat.mdl_gain_bits,
        });
    }

    induced
}

fn normalize_steps(steps: &[String]) -> Vec<String> {
    steps
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn is_subslice(needle: &[String], haystack: &[String]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}
