//! Multi-Turn Iterative Hypergraph `DeepResearch` Planner (`DeepWiki-Open` + Karpathy File-Back).
//!
//! Moves beyond single-shot retrieval by running multi-pass structured graph investigations:
//! - **Pass 1**: Initial 5-stage cognitive-spectral search identifying core anchors & conflicts.
//! - **Pass 2**: Automatic gap expansion over `SkillRequires` preconditions, `SkillFailsUnder`
//!   pitfalls, `CodeImports`/`CodeDefines` neighbors, and adjacent community hubs via targeted sub-queries.
//! - **Pass 3**: Submodular token-budgeted synthesis + `file:line` citation extraction + deterministic
//!   Mermaid subgraph diagram + optional compounding `--file-back` into the wiki!

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::Result;
use crate::evolve::{FileBackRequest, file_back_synthesis};
use crate::graph::{ConflictAlert, HypergraphStore};
use crate::io::mermaid::render_subgraph_mermaid;
use crate::model::{
    EdgeKind, NodeId, NodeKind, NodeStatus, ParticipantRole, RoutingMode, TemporalQuery, Timestamp,
};
use crate::retrieval::{
    ContextPacket, PackerConfig, QueryRequest, RetrievalEngine, RetrievalResult, ScoredNode,
    pack_context,
};

/// Configuration for [`run_deep_research`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepResearchConfig {
    /// Number of iterative expansion passes (`1..=4`, default `3`).
    pub max_iterations: usize,
    /// Hard token budget for the synthesized evidence packet.
    pub token_budget: usize,
    /// When `true`, automatically files the completed dossier back into the wiki as a grounded `WikiPage`.
    pub file_back: bool,
}

impl Default for DeepResearchConfig {
    fn default() -> Self {
        Self {
            max_iterations: 3,
            token_budget: 900,
            file_back: false,
        }
    }
}

/// Structured multi-pass investigation result returned by [`run_deep_research`].
#[derive(Debug, Clone)]
pub struct DeepResearchDossier {
    /// Original research question.
    pub query: String,
    /// Actual iterations executed.
    pub iterations_run: usize,
    /// Follow-up sub-queries automatically generated during iterative exploration.
    pub sub_queries: Vec<String>,
    /// All distinct evidence nodes gathered across iterations (ordered by fused score).
    pub evidence_nodes: Vec<ScoredNode>,
    /// Grounded code/doc citations (`"src/path.rs:42"`).
    pub citations: Vec<String>,
    /// Pitfalls discovered across relevant procedures/modules.
    pub pitfalls: Vec<String>,
    /// Active epistemic conflicts encountered.
    pub conflicts: Vec<ConflictAlert>,
    /// Submodularly packed multi-resolution context packet.
    pub packet: ContextPacket,
    /// Syntax-guaranteed Mermaid subgraph visualizing how the evidence connects.
    pub mermaid_diagram: String,
    /// Complete rendered Markdown research dossier.
    pub markdown: String,
    /// Newly filed-back `WikiPage` node ID if `cfg.file_back` was enabled.
    pub filed_back_node: Option<NodeId>,
}

/// Runs iterative multi-turn hypergraph `DeepResearch` for `query`.
pub fn run_deep_research(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    query: &str,
    tags: &[String],
    now: Timestamp,
    cfg: DeepResearchConfig,
) -> Result<DeepResearchDossier> {
    let max_iters = cfg.max_iterations.clamp(1, 4);
    let mut merged: BTreeMap<NodeId, ScoredNode> = BTreeMap::new();
    let mut conflicts: Vec<ConflictAlert> = Vec::new();
    let mut pitfalls: Vec<String> = Vec::new();
    let mut sub_queries: Vec<String> = Vec::new();

    // Pass 1: Broad initial 5-stage retrieval.
    let req1 = QueryRequest::current(query, now)
        .with_tags(tags.to_vec())
        .with_temporal(TemporalQuery::Current(now))
        .with_routing(RoutingMode::Exploit)
        .with_top_k(10);
    let res1 = engine.search(store, &req1);
    merge_scored(&mut merged, &res1.ranked, 1.0);
    for c in res1.conflict_alerts {
        if !conflicts.iter().any(|x| x.slot_id == c.slot_id) {
            conflicts.push(c);
        }
    }

    let mut iterations_run = 1_usize;

    // Passes 2..=max_iters: Expand prerequisites, pitfalls, code dependencies, and bridge neighbors!
    for pass in 2..=max_iters {
        iterations_run = pass;
        let current_top: Vec<NodeId> = top_node_ids(&merged, 6);
        if current_top.is_empty() {
            break;
        }

        let mut newly_discovered: Vec<(NodeId, f64)> = Vec::new();
        let mut expansion_terms: Vec<String> = Vec::new();

        for &anchor in &current_top {
            let anchor_score = merged.get(&anchor).map_or(0.4, |s| s.score);
            let anchor_deg = store.incident_edges(anchor).len();

            // 1. Expand mandatory prerequisites (`SkillRequires` / `WorkflowStep`).
            for prereq_id in store.prerequisites_of(anchor) {
                if !merged.contains_key(&prereq_id) {
                    newly_discovered.push((prereq_id, (anchor_score * 0.88).max(0.35)));
                    if let Some(pn) = store.node(prereq_id) {
                        expansion_terms.push(pn.title.clone());
                    }
                }
            }

            // 2. Surface attached pitfalls (`SkillFailsUnder`) explicitly!
            for pf_id in store.pitfalls_of(anchor) {
                if let Some(pfn) = store.node(pf_id) {
                    let msg = format!("{pf_id} ({}): {}", pfn.title, pfn.content.digest);
                    if !pitfalls.contains(&msg) {
                        pitfalls.push(msg);
                    }
                    if !merged.contains_key(&pf_id) {
                        newly_discovered.push((pf_id, (anchor_score * 0.85).max(0.32)));
                    }
                }
            }

            // Avoid fanning out from super-hub utility modules (e.g. `model`, `error`) in later passes!
            if pass > 2 && anchor_deg > 14 {
                continue;
            }

            // 3. Expand directional structural neighbors (`CodeImports` outgoing, `CodeDefines`, `WikiLink`, `FactRelation`, `SkillAppliesTo`).
            for &eid in store.incident_edges(anchor) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                if !edge.temporal.is_valid_at(now) {
                    continue;
                }
                if edge.kind == EdgeKind::SkillFailsUnder {
                    for p in &edge.participants {
                        if p.node != anchor
                            && let Some(pfn) = store.node(p.node)
                        {
                            let msg = format!("{} ({}): {}", p.node, pfn.title, pfn.content.digest);
                            if !pitfalls.contains(&msg) {
                                pitfalls.push(msg);
                            }
                            if !merged.contains_key(&p.node) {
                                newly_discovered.push((p.node, (anchor_score * 0.82).max(0.30)));
                            }
                        }
                    }
                    continue;
                }
                if matches!(
                    edge.kind,
                    EdgeKind::CodeImports
                        | EdgeKind::CodeDefines
                        | EdgeKind::WikiLink
                        | EdgeKind::FactRelation
                        | EdgeKind::SkillAppliesTo
                        | EdgeKind::WorkflowStep
                        | EdgeKind::Evidence
                ) {
                    // For `CodeImports`, follow outgoing dependencies (`Subject -> Object`) only so
                    // utility modules never explode backwards into unrelated importers!
                    let anchor_is_importer = edge.kind != EdgeKind::CodeImports
                        || edge
                            .participants
                            .iter()
                            .any(|p| p.node == anchor && p.role == ParticipantRole::Subject);
                    if !anchor_is_importer {
                        continue;
                    }

                    for p in &edge.participants {
                        if edge.kind == EdgeKind::CodeImports && p.role != ParticipantRole::Object {
                            continue;
                        }
                        if p.node != anchor
                            && !merged.contains_key(&p.node)
                            && let Some(other) = store.node(p.node)
                            && other.status == NodeStatus::Active
                            && other.kind != NodeKind::Episode
                        {
                            let other_deg = store.incident_edges(p.node).len();
                            let hub_damp = if other_deg > 10 {
                                1.0 / (1.0 + 0.35 * ((other_deg - 9) as f64).ln_1p())
                            } else {
                                1.0
                            };
                            let decay = match edge.kind {
                                EdgeKind::SkillAppliesTo | EdgeKind::WorkflowStep => 0.85,
                                EdgeKind::FactRelation => 0.80,
                                EdgeKind::CodeDefines => 0.78,
                                EdgeKind::CodeImports => 0.65 * hub_damp,
                                _ => 0.68 * hub_damp,
                            };
                            newly_discovered.push((p.node, (anchor_score * decay).max(0.24)));
                            if expansion_terms.len() < 4 && other_deg <= 12 {
                                expansion_terms.push(other.title.clone());
                            }
                        }
                    }
                }
            }
        }

        // Inject directly discovered structural neighbors into merged evidence.
        for (nid, est_score) in newly_discovered {
            if let Some(node) = store.node(nid) {
                merged.entry(nid).or_insert(ScoredNode {
                    node_id: nid,
                    kind: node.kind,
                    score: est_score,
                    lexical_score: 0.0,
                    ppr_score: est_score,
                    actr_score: node.actr.normalized_activation(now),
                    belief_score: node.opinion.projected_probability(),
                    bandit_score: if node.kind.is_procedural() {
                        node.bandit.posterior_mean(tags)
                    } else {
                        1.0
                    },
                    pitfall_warnings: Vec::new(),
                });
            }
        }

        // Run targeted follow-up query over newly discovered frontier concepts!
        expansion_terms.sort();
        expansion_terms.dedup();
        if !expansion_terms.is_empty() {
            let sub_q = format!(
                "{query} {}",
                expansion_terms
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            sub_queries.push(sub_q.clone());
            let sub_req = QueryRequest::current(sub_q, now)
                .with_tags(tags.to_vec())
                .with_top_k(8);
            let sub_res = engine.search(store, &sub_req);
            merge_scored(&mut merged, &sub_res.ranked, 0.88);
            for c in sub_res.conflict_alerts {
                if !conflicts.iter().any(|x| x.slot_id == c.slot_id) {
                    conflicts.push(c);
                }
            }
        }
    }

    // Sort final merged evidence list.
    let mut evidence_nodes: Vec<ScoredNode> = merged.into_values().collect();
    evidence_nodes.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    evidence_nodes.truncate(24);

    // Pack the optimal multi-resolution context packet over the multi-turn evidence pool!
    let synth_res = RetrievalResult {
        ranked: evidence_nodes.clone(),
        conflict_alerts: conflicts.clone(),
        confidence: res1.confidence,
        abstained: res1.abstained && evidence_nodes.is_empty(),
    };
    let packet = pack_context(
        store,
        &engine.lexical,
        &synth_res,
        PackerConfig::with_budget(cfg.token_budget),
    );

    // Extract grounded `file:line` citations & Mermaid subgraph diagram.
    let mut citations = Vec::new();
    let mut focus_ids = Vec::new();
    for item in evidence_nodes.iter().take(12) {
        focus_ids.push(item.node_id);
        if let Some(node) = store.node(item.node_id)
            && let Some(ref loc) = node.source_loc
        {
            let entry = format!("`{loc}` ({})", node.title);
            if !citations.contains(&entry) {
                citations.push(entry);
            }
        }
    }
    let mermaid_diagram = render_subgraph_mermaid(store, &focus_ids, 28);

    // Compile structured DeepResearch Markdown Dossier.
    let markdown = render_dossier_markdown(
        store,
        &DossierRenderInput {
            query,
            iterations: iterations_run,
            sub_queries: &sub_queries,
            packet: &packet,
            citations: &citations,
            pitfalls: &pitfalls,
            conflicts: &conflicts,
            mermaid: &mermaid_diagram,
        },
    );

    store.record_log(
        now,
        "research",
        query.to_string(),
        format!(
            "iterations={iterations_run}, evidence={}, citations={}, pitfalls={}, conflicts={}",
            evidence_nodes.len(),
            citations.len(),
            pitfalls.len(),
            conflicts.len()
        ),
    );

    // Optional Karpathy compounding file-back!
    let filed_back_node = if cfg.file_back && !evidence_nodes.is_empty() {
        let cited_ids: Vec<NodeId> = evidence_nodes.iter().take(10).map(|s| s.node_id).collect();
        let mut fb_tags = tags.to_vec();
        fb_tags.push("deep-research".to_string());
        let outcome = file_back_synthesis(
            store,
            FileBackRequest {
                title: format!("Research: {}", truncate_title(query, 56)),
                query: query.to_string(),
                digest: format!(
                    "Multi-pass DeepResearch dossier for '{query}' ({} evidence nodes, {} citations)",
                    evidence_nodes.len(),
                    citations.len()
                ),
                synthesis: markdown.clone(),
                cited_nodes: cited_ids,
                tags: fb_tags,
                timestamp: now,
            },
        )?;
        Some(outcome.wiki_node_id)
    } else {
        None
    };

    Ok(DeepResearchDossier {
        query: query.to_string(),
        iterations_run,
        sub_queries,
        evidence_nodes,
        citations,
        pitfalls,
        conflicts,
        packet,
        mermaid_diagram,
        markdown,
        filed_back_node,
    })
}

fn merge_scored(merged: &mut BTreeMap<NodeId, ScoredNode>, ranked: &[ScoredNode], scale: f64) {
    for item in ranked {
        let mut scaled = item.clone();
        scaled.score *= scale;
        merged
            .entry(item.node_id)
            .and_modify(|existing| {
                if scaled.score > existing.score {
                    existing.score = scaled.score;
                }
                existing.ppr_score = existing.ppr_score.max(scaled.ppr_score);
                for w in &scaled.pitfall_warnings {
                    if !existing.pitfall_warnings.contains(w) {
                        existing.pitfall_warnings.push(w.clone());
                    }
                }
            })
            .or_insert(scaled);
    }
}

fn top_node_ids(merged: &BTreeMap<NodeId, ScoredNode>, limit: usize) -> Vec<NodeId> {
    let mut list: Vec<(NodeId, f64)> = merged.iter().map(|(&id, s)| (id, s.score)).collect();
    list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    list.into_iter().take(limit).map(|(id, _)| id).collect()
}

struct DossierRenderInput<'a> {
    query: &'a str,
    iterations: usize,
    sub_queries: &'a [String],
    packet: &'a ContextPacket,
    citations: &'a [String],
    pitfalls: &'a [String],
    conflicts: &'a [ConflictAlert],
    mermaid: &'a str,
}

fn render_dossier_markdown(store: &HypergraphStore, input: &DossierRenderInput<'_>) -> String {
    let query = input.query;
    let iterations = input.iterations;
    let sub_queries = input.sub_queries;
    let packet = input.packet;
    let citations = input.citations;
    let pitfalls = input.pitfalls;
    let conflicts = input.conflicts;
    let mermaid = input.mermaid;
    let mut out = format!(
        "# DeepResearch Dossier: {query}\n\n\
         - **Iterations:** {iterations} | **Packed Evidence:** {} entries ({}/{} tokens)\n",
        packet.entries.len(),
        packet.total_tokens,
        packet.token_budget
    );
    if !sub_queries.is_empty() {
        let _ = writeln!(
            out,
            "- **Expansion Sub-Queries:** {}",
            sub_queries.join(" ; ")
        );
    }

    out.push_str("\n## Synthesized Evidence\n");
    out.push_str(&packet.rendered);

    // Highlight applicable Skills/Workflows with empirical bandit reliability.
    let procs: BTreeSet<NodeId> = packet
        .entries
        .iter()
        .filter(|e| e.kind.is_procedural())
        .map(|e| e.node_id)
        .collect();
    if !procs.is_empty() {
        out.push_str("\n## Applicable Skills & Workflows\n");
        for pid in procs {
            if let Some(node) = store.node(pid) {
                let _ = writeln!(
                    out,
                    "- `{pid}` **{}** (reliability {:.0}%, {} trials)",
                    node.title,
                    node.bandit.posterior_mean(&[]) * 100.0,
                    node.bandit.trials
                );
            }
        }
    }

    if !pitfalls.is_empty() {
        out.push_str("\n## Pitfalls & Caveats\n");
        for pf in pitfalls {
            let _ = writeln!(out, "- WARNING: {pf}");
        }
    }

    if !conflicts.is_empty() {
        out.push_str("\n## Epistemic Conflict Alerts\n");
        for c in conflicts {
            let _ = writeln!(out, "- [CONFLICT {:.2}] {}", c.conflict_score, c.summary);
        }
    }

    if !citations.is_empty() {
        out.push_str("\n## Grounded Source Citations\n");
        for cit in citations {
            let _ = writeln!(out, "- {cit}");
        }
    }

    let _ = writeln!(out, "\n## Knowledge Subgraph\n\n```mermaid\n{mermaid}```\n");

    // Verifiable structured GraphRAG provenance footer (`[Data: Nodes (...); Citations (...)]`).
    let node_refs: Vec<String> = packet
        .entries
        .iter()
        .take(10)
        .map(|e| e.node_id.to_string())
        .collect();
    if !node_refs.is_empty() {
        let _ = writeln!(
            out,
            "[Data: Nodes ({}); Citations ({})]",
            node_refs.join(", "),
            citations.len()
        );
    }
    out
}

fn truncate_title(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}
