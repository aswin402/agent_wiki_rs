//! Eight-check structural, architecture & security knowledge linter (Karpathy `lint` + AGM cascading
//! staleness + `CodeWiki` Tarjan SCC cycles + Litho complexity guards + `AgentShield` security scan).
//!
//! Deterministically audits the hypergraph across eight health dimensions:
//! 1. **Orphan Pages**: Active `WikiPage`/`Fact`/`Skill`/`Workflow` nodes with zero hyperedges.
//! 2. **Broken / Dangling Links**: Unresolved `[[wikilinks]]` or `requires:` pointers.
//! 3. **Knowledge Gaps**: Concepts/entities referenced across multiple nodes lacking a dedicated `WikiPage`.
//! 4. **Stale & Cascading-Invalidated Nodes**: Filed-back syntheses citing superseded facts, or low-ACT-R stale facts.
//! 5. **Epistemic Conflicts & Disputed Claims**: Unresolved equal-trust contradictions + quarantined rumors.
//! 6. **Circular Dependency Cycles**: Tarjan SCC cycles (`len >= 2`) in the code dependency graph.
//! 7. **High-Complexity Modules**: Code modules exceeding configurable branch complexity.
//! 8. **Security & Injection Threats**: Prompt injection, secret leaks, hidden Unicode, and unsafe commands.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::evolve::drift::{DriftConfig, DriftFinding, detect_doc_code_drift};
use crate::evolve::shield::{SecurityFinding, scan_store_security};
use crate::graph::{ConflictAlert, HypergraphStore, active_conflicts, analyze_topology};
use crate::io::dox::{DoxViolation, lint_store_dox_contracts};
use crate::model::{
    EdgeKind, NodeId, NodeKind, NodeStatus, OntologyViolation, ParticipantRole, Timestamp,
};

/// Configuration thresholds for [`run_structural_lint`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LintConfig {
    /// Minimum distinct references for a missing concept to be flagged as a knowledge gap.
    pub min_gap_mentions: usize,
    /// ACT-R base-level activation threshold below which an old unreinforced fact is flagged stale.
    pub stale_actr_threshold: f64,
    /// Minimum elapsed ticks since last access before ACT-R staleness applies.
    pub min_stale_age: u64,
    /// Branch-complexity threshold above which a code module is flagged as a complexity hotspot.
    pub max_module_complexity: u32,
}

impl Default for LintConfig {
    fn default() -> Self {
        Self {
            min_gap_mentions: 2,
            stale_actr_threshold: -3.2,
            min_stale_age: 1_000,
            max_module_complexity: 150,
        }
    }
}

/// A concept or entity referenced widely across the graph that lacks a dedicated `WikiPage`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnowledgeGap {
    /// Concept name or unresolved wikilink target.
    pub concept: String,
    /// Number of distinct nodes referencing this concept.
    pub mention_count: usize,
    /// Optional existing `Entity` node ID lacking a `WikiPage` synthesis.
    pub entity_node: Option<NodeId>,
}

/// Reason why a node was flagged as stale during structural linting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaleReason {
    /// Page cites one or more facts that have since been superseded or archived via AGM!
    CitedSupersededEvidence(Vec<NodeId>),
    /// Low ACT-R base-level activation after long period without reinforcement.
    LowActrDecay,
}

/// A single stale or cascade-invalidated node finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleFinding {
    /// Flagged node ID.
    pub node_id: NodeId,
    /// Why the node needs review or refresh.
    pub reason: StaleReason,
}

/// Comprehensive 7-check structural health report returned by [`run_structural_lint`].
#[derive(Debug, Clone)]
pub struct LintReport {
    /// Check 1: Active knowledge nodes with zero non-community hyperedge links.
    pub orphans: Vec<NodeId>,
    /// Check 2: Dangling `(source_node, missing_target)` pointers.
    pub broken_links: Vec<(NodeId, String)>,
    /// Check 3: High-mention concepts/entities lacking dedicated `WikiPage` syntheses.
    pub knowledge_gaps: Vec<KnowledgeGap>,
    /// Check 4: Cascade-invalidated syntheses & low-ACT-R stale nodes.
    pub stale_nodes: Vec<StaleFinding>,
    /// Check 5a: Active unresolved equal-trust epistemic contradictions.
    pub conflicts: Vec<ConflictAlert>,
    /// Check 5b: Low-trust claims quarantined as `Disputed`.
    pub disputed_nodes: Vec<NodeId>,
    /// Check 6: Circular code dependency cycles (Tarjan SCCs of size >= 2).
    pub dependency_cycles: Vec<Vec<NodeId>>,
    /// Check 7: Code modules exceeding `LintConfig::max_module_complexity`.
    pub complex_modules: Vec<(NodeId, u32)>,
    /// Check 8: Security & prompt-injection findings detected by `AgentShield`.
    pub security_findings: Vec<SecurityFinding>,
    /// Check 9: Three-Stream Doc-vs-Code drift findings (`missing_in_docs`, `missing_in_code`, `signature_mismatch`).
    pub drift_findings: Vec<DriftFinding>,
    /// Check 10: Hierarchical `DOX` (`AGENTS.md`) contract integrity & constraint-weakening violations.
    pub dox_violations: Vec<DoxViolation>,
    /// Check 11: Domain ontology relation schema violations (`Cognee`-inspired type subsumption).
    pub ontology_violations: Vec<OntologyViolation>,
    /// Total active nodes audited.
    pub active_nodes_audited: usize,
}

impl LintReport {
    /// Total number of structural issues found across all 11 checks.
    #[must_use]
    pub fn total_issues(&self) -> usize {
        self.orphans.len()
            + self.broken_links.len()
            + self.knowledge_gaps.len()
            + self.stale_nodes.len()
            + self.conflicts.len()
            + self.disputed_nodes.len()
            + self.dependency_cycles.len()
            + self.complex_modules.len()
            + self.security_findings.len()
            + self.drift_findings.len()
            + self.dox_violations.len()
            + self.ontology_violations.len()
    }

    /// Composite structural health score in `[0.0, 1.0]` (`1.0` = spotless).
    #[must_use]
    pub fn health_score(&self) -> f64 {
        let denom = self.active_nodes_audited.max(1) as f64;
        let weighted_penalty = 0.5 * self.orphans.len() as f64
            + 1.0 * self.broken_links.len() as f64
            + 0.75 * self.knowledge_gaps.len() as f64
            + 1.25 * self.stale_nodes.len() as f64
            + 1.50 * self.conflicts.len() as f64
            + 0.5 * self.disputed_nodes.len() as f64
            + 1.25 * self.dependency_cycles.len() as f64
            + 0.5 * self.complex_modules.len() as f64
            + 2.0 * self.security_findings.len() as f64
            + 0.4 * self.drift_findings.len() as f64
            + 1.25 * self.dox_violations.len() as f64
            + 1.0 * self.ontology_violations.len() as f64;
        (1.0 - (weighted_penalty / (denom + weighted_penalty))).clamp(0.0, 1.0)
    }

    /// Renders a human- and agent-readable Markdown health report (`LINT_REPORT.md`).
    #[must_use]
    pub fn to_markdown(&self, store: &HypergraphStore) -> String {
        let mut out = format!(
            "# AgentWiki Structural Lint Report\n\n\
             - **Active Nodes Audited:** {}\n\
             - **Health Score:** {:.1}%\n\
             - **Total Findings:** {} (orphans={}, broken_links={}, gaps={}, stale={}, conflicts={}, disputed={}, dep_cycles={}, complex_modules={}, security={}, drift={}, dox={}, ontology={})\n",
            self.active_nodes_audited,
            self.health_score() * 100.0,
            self.total_issues(),
            self.orphans.len(),
            self.broken_links.len(),
            self.knowledge_gaps.len(),
            self.stale_nodes.len(),
            self.conflicts.len(),
            self.disputed_nodes.len(),
            self.dependency_cycles.len(),
            self.complex_modules.len(),
            self.security_findings.len(),
            self.drift_findings.len(),
            self.dox_violations.len(),
            self.ontology_violations.len(),
        );

        if !self.stale_nodes.is_empty() {
            out.push_str("\n## Stale & Cascade-Invalidated Nodes\n");
            for f in &self.stale_nodes {
                let title = store.node(f.node_id).map_or("?", |n| n.title.as_str());
                let _ = writeln!(out, "- `{}` **{}** — {:?}", f.node_id, title, f.reason);
            }
        }
        if !self.conflicts.is_empty() {
            out.push_str("\n## Unresolved Epistemic Conflicts\n");
            for c in &self.conflicts {
                let _ = writeln!(out, "- [score {:.2}] {}", c.conflict_score, c.summary);
            }
        }
        if !self.broken_links.is_empty() {
            out.push_str("\n## Broken / Dangling Links\n");
            for (src, target) in &self.broken_links {
                let title = store.node(*src).map_or("?", |n| n.title.as_str());
                let _ = writeln!(out, "- `{src}` ({title}) → missing `[[{target}]]`");
            }
        }
        if !self.knowledge_gaps.is_empty() {
            out.push_str("\n## Knowledge Gaps (Suggested New Wiki Pages)\n");
            for g in &self.knowledge_gaps {
                let _ = writeln!(
                    out,
                    "- **{}** (referenced {} times, entity={:?})",
                    g.concept, g.mention_count, g.entity_node
                );
            }
        }
        if !self.dependency_cycles.is_empty() {
            out.push_str("\n## Circular Dependency Cycles (Tarjan SCC)\n");
            for cyc in &self.dependency_cycles {
                let names: Vec<String> = cyc
                    .iter()
                    .map(|&id| {
                        store
                            .node(id)
                            .map_or_else(|| id.to_string(), |n| format!("`{id}` {}", n.title))
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "- Cycle ({} modules): {}",
                    cyc.len(),
                    names.join(" <-> ")
                );
            }
        }
        if !self.complex_modules.is_empty() {
            out.push_str("\n## High-Complexity Modules\n");
            for &(mid, comp) in &self.complex_modules {
                let title = store.node(mid).map_or("?", |n| n.title.as_str());
                let _ = writeln!(out, "- `{mid}` **{title}** (complexity={comp})");
            }
        }
        if !self.security_findings.is_empty() {
            out.push_str("\n## Security & Prompt-Injection Alerts (`AgentShield`)\n");
            for f in &self.security_findings {
                let _ = writeln!(
                    out,
                    "- **[{}]** `{}` @ `{}` — {}",
                    f.severity.as_str(),
                    f.rule,
                    f.location,
                    f.detail
                );
            }
        }
        if !self.drift_findings.is_empty() {
            out.push_str("\n## Doc-vs-Code Drift Findings (Three-Stream `DriftDetector`)\n");
            for f in self.drift_findings.iter().take(30) {
                let _ = writeln!(
                    out,
                    "- **[{} | {}]** `{}` @ `{}` — {}",
                    f.severity.as_str(),
                    f.kind.as_str(),
                    f.identifier,
                    f.location,
                    f.detail
                );
            }
        }
        if !self.dox_violations.is_empty() {
            out.push_str("\n## DOX Contract Violations (`AGENTS.md` Hierarchy)\n");
            for v in &self.dox_violations {
                let _ = writeln!(
                    out,
                    "- **[{}]** `{}` — {}",
                    v.kind.as_str(),
                    v.location,
                    v.detail
                );
            }
        }
        if !self.ontology_violations.is_empty() {
            out.push_str("\n## Ontology Schema Violations\n");
            for v in &self.ontology_violations {
                let _ = writeln!(
                    out,
                    "- `{}` (`{}`:{}) --[{}]--> `{}`:{}: {}",
                    v.edge_id,
                    v.subject_node,
                    v.subject_type,
                    v.predicate,
                    v.object_node,
                    v.object_type,
                    v.detail
                );
            }
        }
        if !self.orphans.is_empty() {
            out.push_str("\n## Orphan Pages (Zero Links)\n");
            for &oid in self.orphans.iter().take(25) {
                let title = store.node(oid).map_or("?", |n| n.title.as_str());
                let _ = writeln!(out, "- `{oid}` {title}");
            }
        }
        out
    }
}

/// Executes all 5 deterministic structural lint checks over `store` at timestamp `now`.
#[must_use]
pub fn run_structural_lint(store: &HypergraphStore, now: Timestamp, cfg: LintConfig) -> LintReport {
    let active_nodes: Vec<NodeId> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && n.kind != NodeKind::Episode
                && n.temporal.is_valid_at(now)
        })
        .map(|n| n.id)
        .collect();

    let active_titles: BTreeSet<String> = active_nodes
        .iter()
        .filter_map(|&id| store.node(id))
        .map(|n| n.title.to_ascii_lowercase())
        .collect();

    // Check 1: Orphans (active WikiPage/Fact/Skill/Workflow with zero non-Community edges).
    let mut orphans = Vec::new();
    for &nid in &active_nodes {
        let Some(node) = store.node(nid) else {
            continue;
        };
        if !matches!(
            node.kind,
            NodeKind::WikiPage | NodeKind::Fact | NodeKind::Skill | NodeKind::Workflow
        ) {
            continue;
        }
        let non_community_deg = store
            .incident_edges(nid)
            .iter()
            .filter_map(|&eid| store.edge(eid))
            .filter(|e| e.kind != EdgeKind::Community)
            .count();
        if non_community_deg == 0 {
            orphans.push(nid);
        }
    }

    // Check 2: Broken / Dangling Links (skip targets that have since been created!).
    let mut broken_links = Vec::new();
    let mut unresolved_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (src, target) in store.unresolved_links() {
        if store
            .node(*src)
            .is_none_or(|n| n.status != NodeStatus::Active)
        {
            continue;
        }
        let lower = target.trim().to_ascii_lowercase();
        if !active_titles.contains(&lower) {
            broken_links.push((*src, target.clone()));
            *unresolved_counts.entry(target.clone()).or_insert(0) += 1;
        }
    }

    // Check 3: Knowledge Gaps (high-mention unresolved targets OR multi-referenced Entity lacking a WikiPage).
    let mut knowledge_gaps = Vec::new();
    for (concept, count) in unresolved_counts {
        if count >= cfg.min_gap_mentions {
            knowledge_gaps.push(KnowledgeGap {
                concept,
                mention_count: count,
                entity_node: None,
            });
        }
    }
    for &nid in &active_nodes {
        let Some(node) = store.node(nid) else {
            continue;
        };
        if node.kind != NodeKind::Entity || node.source_loc.is_some() {
            continue;
        }
        let mut connected_non_code = BTreeSet::new();
        let mut has_wiki_page = false;
        for &eid in store.incident_edges(nid) {
            let Some(edge) = store.edge(eid) else {
                continue;
            };
            if matches!(edge.kind, EdgeKind::Community | EdgeKind::CodeDefines) {
                continue;
            }
            for p in &edge.participants {
                if p.node != nid
                    && let Some(other) = store.node(p.node)
                    && other.status == NodeStatus::Active
                {
                    connected_non_code.insert(p.node);
                    if other.kind == NodeKind::WikiPage {
                        has_wiki_page = true;
                    }
                }
            }
        }
        if !has_wiki_page && connected_non_code.len() >= cfg.min_gap_mentions {
            knowledge_gaps.push(KnowledgeGap {
                concept: node.title.clone(),
                mention_count: connected_non_code.len(),
                entity_node: Some(nid),
            });
        }
    }

    // Check 4: Stale & Cascade-Invalidated Nodes.
    let mut stale_nodes = Vec::new();
    for &nid in &active_nodes {
        let Some(node) = store.node(nid) else {
            continue;
        };

        // 4a. Cascading AGM staleness: WikiPage citing a now-Superseded or Archived fact!
        if node.kind == NodeKind::WikiPage {
            let mut superseded_sources = Vec::new();
            for &eid in store.incident_edges(nid) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                if edge.kind == EdgeKind::Evidence
                    && edge
                        .participants
                        .iter()
                        .any(|p| p.node == nid && p.role == ParticipantRole::Subject)
                {
                    for p in &edge.participants {
                        if p.role == ParticipantRole::Source
                            && let Some(src_node) = store.node(p.node)
                            && matches!(
                                src_node.status,
                                NodeStatus::Superseded | NodeStatus::Archived
                            )
                            && !superseded_sources.contains(&p.node)
                        {
                            superseded_sources.push(p.node);
                        }
                    }
                }
            }
            if !superseded_sources.is_empty() {
                stale_nodes.push(StaleFinding {
                    node_id: nid,
                    reason: StaleReason::CitedSupersededEvidence(superseded_sources),
                });
                continue;
            }
        }

        // 4b. Long-unreinforced ACT-R decay staleness on facts/wiki pages.
        if matches!(node.kind, NodeKind::Fact | NodeKind::WikiPage) && node.source_loc.is_none() {
            let last_access = node
                .actr
                .accesses
                .iter()
                .copied()
                .max()
                .unwrap_or(node.temporal.tx_from);
            if now.elapsed_since(last_access) >= cfg.min_stale_age
                && node.actr.base_level_activation(now) < cfg.stale_actr_threshold
            {
                stale_nodes.push(StaleFinding {
                    node_id: nid,
                    reason: StaleReason::LowActrDecay,
                });
            }
        }
    }

    // Check 5: Unresolved Conflicts & Disputed Claims.
    let conflicts = active_conflicts(store, now);
    let disputed_nodes: Vec<NodeId> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Disputed)
        .map(|n| n.id)
        .collect();

    // Check 6..11: Tarjan SCC Cycles, Complexity, AgentShield, Doc-vs-Code Drift, DOX & Ontology.
    let topo = analyze_topology(store, cfg.max_module_complexity);
    let shield = scan_store_security(store);
    let drift = detect_doc_code_drift(store, DriftConfig::default());
    let dox_violations = lint_store_dox_contracts(store);
    let ontology_violations = lint_store_ontology(store);

    LintReport {
        orphans,
        broken_links,
        knowledge_gaps,
        stale_nodes,
        conflicts,
        disputed_nodes,
        dependency_cycles: topo.dependency_cycles,
        complex_modules: topo.high_complexity_modules,
        security_findings: shield.findings,
        drift_findings: drift.findings,
        dox_violations,
        ontology_violations,
        active_nodes_audited: active_nodes.len(),
    }
}

/// Validates active hyperedges against the store's declarative [`crate::model::OntologySchema`] (Lint Check #11).
#[must_use]
pub fn lint_store_ontology(store: &HypergraphStore) -> Vec<OntologyViolation> {
    let ont = store.ontology();
    if ont.allowed_relations.is_empty() {
        return Vec::new();
    }
    let mut violations = Vec::new();
    for edge in store.edges() {
        let Some(sub_p) = edge
            .participants
            .iter()
            .find(|p| matches!(p.role, ParticipantRole::Subject | ParticipantRole::Source))
        else {
            continue;
        };
        let Some(obj_p) = edge
            .participants
            .iter()
            .find(|p| matches!(p.role, ParticipantRole::Object | ParticipantRole::Output))
        else {
            continue;
        };
        let (Some(sub_node), Some(obj_node)) = (store.node(sub_p.node), store.node(obj_p.node))
        else {
            continue;
        };
        if sub_node.status != NodeStatus::Active || obj_node.status != NodeStatus::Active {
            continue;
        }
        let sub_ty = resolve_node_ontology_type(store, sub_node);
        let obj_ty = resolve_node_ontology_type(store, obj_node);
        if let (Some(st), Some(ot)) = (sub_ty, obj_ty)
            && !ont.validate_relation(&st, &edge.label, &ot)
        {
            violations.push(OntologyViolation {
                edge_id: edge.id,
                subject_node: sub_node.id,
                object_node: obj_node.id,
                predicate: edge.label.clone(),
                subject_type: st.clone(),
                object_type: ot.clone(),
                detail: format!(
                    "relation '{}' does not permit ({st} -> {ot}) under ontology '{}'",
                    edge.label, ont.name
                ),
            });
        }
    }
    violations
}

fn resolve_node_ontology_type(
    store: &HypergraphStore,
    node: &crate::model::Node,
) -> Option<String> {
    let ont = store.ontology();
    if let Some(ref ot) = node.okf_type
        && let Some(canon) = ont.canonicalize(ot)
    {
        return Some(canon);
    }
    for tag in &node.tags {
        if let Some(canon) = ont.canonicalize(tag) {
            return Some(canon);
        }
    }
    ont.canonicalize(&node.title)
}
