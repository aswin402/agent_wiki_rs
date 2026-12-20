//! Intent-Driven Query Auto-Router (`topoteretes/cognee` `FEELING_LUCKY`-inspired, pure `std` Rust).
//!
//! Automatically classifies an incoming natural-language agent query into the highest-leverage
//! retrieval strategy (`DirectLookup`, `TemporalHistory`, `ProceduralSkill`, `DeepResearch`,
//! `BlastRadiusImpact`, or `VfsRecursive`) and executes it through a single unified entry point
//! ([`auto_ask`]), returning both the result and an explainable [`IntentClassification`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::AgentWiki;
use crate::error::Result;
use crate::model::{NodeId, NodeKind, TemporalQuery, Timestamp};
use crate::retrieval::{
    DeepResearchConfig, GraphRagConfig, GraphRagMode, QueryRequest, VfsSearchConfig, node_vfs_uri,
};

/// Retrieval strategy automatically selected by [`classify_query_intent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SearchIntent {
    /// Standard 5-stage cognitive-spectral retrieval & packing.
    DirectLookup,
    /// Point-in-time or full bi-temporal history inspection.
    TemporalHistory,
    /// Procedural skill / workflow / troubleshooting runbook routing.
    ProceduralSkill,
    /// 3-pass iterative hypergraph `DeepResearch` with citations & Mermaid diagram.
    DeepResearch,
    /// Reverse-dependency code/doc/skill blast-radius impact analysis.
    BlastRadiusImpact,
    /// `wiki://` virtual-filesystem priority-queue directory recursive retrieval.
    VfsRecursive,
    /// Corpus-wide macro thematic/risk synthesis via Attributed Community Global Graph+RAG.
    GlobalGraphRag,
}

impl SearchIntent {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectLookup => "direct_lookup",
            Self::TemporalHistory => "temporal_history",
            Self::ProceduralSkill => "procedural_skill",
            Self::DeepResearch => "deep_research",
            Self::BlastRadiusImpact => "blast_radius_impact",
            Self::VfsRecursive => "vfs_recursive",
            Self::GlobalGraphRag => "global_graph_rag",
        }
    }
}

/// Explainable intent routing decision emitted by [`classify_query_intent`].
#[derive(Debug, Clone, PartialEq)]
pub struct IntentClassification {
    /// Chosen retrieval strategy.
    pub intent: SearchIntent,
    /// Heuristic confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Concise human-readable explanation of why this strategy won.
    pub reason: String,
    /// Extracted `wiki://...` URI scope when `intent == SearchIntent::VfsRecursive`.
    pub scope_uri: Option<String>,
    /// Extracted file paths or symbols when `intent == SearchIntent::BlastRadiusImpact`.
    pub impact_targets: Vec<String>,
    /// Extracted explicit logical timestamp (`t=<n>`) when `intent == SearchIntent::TemporalHistory`.
    pub point_in_time: Option<Timestamp>,
}

/// Unified response returned by [`auto_ask`].
#[derive(Debug, Clone)]
pub struct AutoAskReport {
    /// Original query string.
    pub query: String,
    /// Explainable routing decision taken.
    pub classification: IntentClassification,
    /// Top grounded node IDs surfaced by the chosen strategy.
    pub top_nodes: Vec<NodeId>,
    /// Ready-to-read Markdown answer/context packet.
    pub rendered: String,
}

/// Target VFS / knowledge scope for a decomposed [`TypedQuery`] (`OpenViking` `IntentAnalyzer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QueryTargetScope {
    /// Codebases, architecture wiki pages, domain entities, and raw specs/docs.
    Resource,
    /// User/agent durable memories: profiles, preferences, events, cases, facts, episodes.
    Memory,
    /// Executable skills, runbooks, procedures, and multi-step workflows.
    Skill,
}

impl QueryTargetScope {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resource => "resource",
            Self::Memory => "memory",
            Self::Skill => "skill",
        }
    }

    /// Canonical `wiki://` URI prefix for this scope.
    #[must_use]
    pub const fn uri_prefix(self) -> &'static str {
        match self {
            Self::Resource => "wiki://resources",
            Self::Memory => "wiki://user/memories",
            Self::Skill => "wiki://skills",
        }
    }

    /// Knowledge node kinds routed into this scope lane.
    #[must_use]
    pub fn node_kinds(self) -> Vec<NodeKind> {
        match self {
            Self::Resource => vec![NodeKind::WikiPage, NodeKind::Entity, NodeKind::RawSource],
            Self::Memory => vec![NodeKind::Fact, NodeKind::Episode],
            Self::Skill => vec![NodeKind::Skill, NodeKind::Workflow],
        }
    }
}

/// A single scope-targeted sub-query emitted by [`plan_typed_queries`].
#[derive(Debug, Clone, PartialEq)]
pub struct TypedQuery {
    /// Focused sub-query text routed to `target`.
    pub query: String,
    /// Target knowledge scope (`Resource`, `Memory`, or `Skill`).
    pub target: QueryTargetScope,
    /// Canonical `wiki://` URI prefix hint.
    pub uri_prefix: &'static str,
    /// Normalized relative token-budget weight in `(0.0, 1.0]`.
    pub weight: f64,
}

/// A ranked hit returned inside one [`QueryTargetScope`] lane of [`PlannedQueryResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScopedHit {
    /// Scope lane that surfaced this hit.
    pub target: QueryTargetScope,
    /// Grounded node ID.
    pub node_id: NodeId,
    /// Human-readable title.
    pub title: String,
    /// Canonical `wiki://` VFS URI.
    pub uri: String,
    /// Retrieval score.
    pub score: f64,
    /// Packed text snippet.
    pub text: String,
}

/// Composite multi-scope retrieval result returned by [`run_planned_ask`].
#[derive(Debug, Clone)]
pub struct PlannedQueryResult {
    /// Original user/agent prompt.
    pub original_query: String,
    /// Decomposed scope-targeted sub-queries executed.
    pub typed_queries: Vec<TypedQuery>,
    /// Ranked hits grouped by [`QueryTargetScope`].
    pub per_scope_hits: BTreeMap<QueryTargetScope, Vec<ScopedHit>>,
    /// Total tokens consumed across all scope lanes.
    pub total_tokens: usize,
    /// Ready-to-read multi-scope Markdown context packet.
    pub rendered: String,
}

/// Deterministically decomposes a potentially multi-faceted prompt into 1–3
/// scope-targeted [`TypedQuery`] plans (`Resource`, `Memory`, `Skill`).
#[must_use]
pub fn plan_typed_queries(query: &str) -> Vec<TypedQuery> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let low = trimmed.to_ascii_lowercase();

    let clauses = split_composite_clauses(trimmed);
    let mut resource_clauses = Vec::new();
    let mut memory_clauses = Vec::new();
    let mut skill_clauses = Vec::new();

    for clause in &clauses {
        let cl = clause.to_ascii_lowercase();
        let is_skill = has_skill_facet(&cl);
        let is_memory = has_memory_facet(&cl);
        let is_resource = has_resource_facet(clause, &cl);

        if is_resource {
            resource_clauses.push(clause.clone());
        }
        if is_memory {
            memory_clauses.push(clause.clone());
        }
        if is_skill {
            skill_clauses.push(clause.clone());
        }
    }

    // Whole-query fallback cues in case a cue spans clause boundaries.
    if skill_clauses.is_empty() && has_skill_facet(&low) {
        skill_clauses.push(trimmed.to_string());
    }
    if memory_clauses.is_empty() && has_memory_facet(&low) {
        memory_clauses.push(trimmed.to_string());
    }
    if resource_clauses.is_empty() && has_resource_facet(trimmed, &low) {
        resource_clauses.push(trimmed.to_string());
    }

    let mut raw_plans: Vec<(QueryTargetScope, String, f64)> = Vec::new();
    if !resource_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Resource,
            join_unique_clauses(&resource_clauses, trimmed),
            0.45,
        ));
    }
    if !memory_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Memory,
            join_unique_clauses(&memory_clauses, trimmed),
            0.28,
        ));
    }
    if !skill_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Skill,
            join_unique_clauses(&skill_clauses, trimmed),
            0.27,
        ));
    }

    // Generic plain question with no explicit facet cues -> balanced Resource + Memory lookup.
    if raw_plans.is_empty() {
        raw_plans.push((QueryTargetScope::Resource, trimmed.to_string(), 0.65));
        raw_plans.push((QueryTargetScope::Memory, trimmed.to_string(), 0.35));
    }

    let weight_sum: f64 = raw_plans.iter().map(|(_, _, w)| *w).sum();
    let denom = if weight_sum > 0.0 { weight_sum } else { 1.0 };

    raw_plans
        .into_iter()
        .map(|(target, q, w)| TypedQuery {
            query: q,
            target,
            uri_prefix: target.uri_prefix(),
            weight: w / denom,
        })
        .collect()
}

/// Executes a composite multi-scope query plan across `Resource`, `Memory`, and `Skill`
/// VFS scopes and fuses the results under `token_budget`.
pub fn run_planned_ask(
    wiki: &mut AgentWiki,
    query: &str,
    agent_id: Option<&str>,
    project_scope: Option<&str>,
    token_budget: usize,
    now: Timestamp,
) -> Result<PlannedQueryResult> {
    let budget = token_budget.max(120);
    let typed_queries = plan_typed_queries(query);
    let mut per_scope_hits: BTreeMap<QueryTargetScope, Vec<ScopedHit>> = BTreeMap::new();
    let mut seen_nodes = BTreeSet::new();
    let mut total_tokens = 0_usize;

    let mut rendered = String::new();
    let _ = writeln!(rendered, "# Planned Multi-Scope Retrieval (`{query}`)\n");
    rendered.push_str("## Query Plan\n");
    for tq in &typed_queries {
        let _ = writeln!(
            rendered,
            "- **{}** (`{}`, weight={:.2}): `{}`",
            tq.target.as_str().to_uppercase(),
            tq.uri_prefix,
            tq.weight,
            tq.query
        );
    }

    let plan_count = typed_queries.len().max(1);
    let mut remaining_budget = budget;

    for (idx, tq) in typed_queries.iter().enumerate() {
        if remaining_budget < 24 {
            break;
        }
        let is_last = idx + 1 == plan_count;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let lane_budget = if is_last {
            remaining_budget
        } else {
            ((budget as f64 * tq.weight).round() as usize).clamp(64, remaining_budget)
        };

        let mut req = QueryRequest::current(&tq.query, now)
            .with_kinds(tq.target.node_kinds())
            .with_top_k(6);
        if let Some(a) = agent_id {
            req = req.with_agent_id(a);
        }
        if let Some(p) = project_scope {
            req = req.with_project_scope(p);
        }

        let pkt = wiki.pack_cache_aligned(&req, lane_budget);
        let mut hits = Vec::new();
        for entry in &pkt.entries {
            if !seen_nodes.insert(entry.node_id) {
                continue;
            }
            let title = wiki
                .store
                .node(entry.node_id)
                .map_or_else(|| entry.node_id.to_string(), |n| n.title.clone());
            let uri = wiki
                .store
                .node(entry.node_id)
                .map_or_else(|| format!("wiki://nodes/{}", entry.node_id), node_vfs_uri);
            hits.push(ScopedHit {
                target: tq.target,
                node_id: entry.node_id,
                title,
                uri,
                score: entry.score,
                text: entry.text.clone(),
            });
            total_tokens += entry.tokens;
        }
        remaining_budget = remaining_budget.saturating_sub(pkt.total_tokens);

        let _ = writeln!(
            rendered,
            "\n## [{}] Scope (`{}`, {} hits)",
            tq.target.as_str().to_uppercase(),
            tq.uri_prefix,
            hits.len()
        );
        for hit in &hits {
            let _ = writeln!(
                rendered,
                "- `{}` ({}, {:.3}) **{}** — {}",
                hit.uri, hit.node_id, hit.score, hit.title, hit.text
            );
        }
        per_scope_hits.insert(tq.target, hits);
    }

    Ok(PlannedQueryResult {
        original_query: query.to_string(),
        typed_queries,
        per_scope_hits,
        total_tokens,
        rendered,
    })
}

fn split_composite_clauses(query: &str) -> Vec<String> {
    let mut normalized = query.to_string();
    for sep in [
        " following ",
        " using ",
        " based on ",
        " respecting ",
        " plus ",
        " and ",
        ";",
        ",",
    ] {
        normalized = normalized.replace(sep, "\n");
    }
    let parts: Vec<String> = normalized
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 3)
        .collect();
    if parts.is_empty() {
        vec![query.trim().to_string()]
    } else {
        parts
    }
}

fn join_unique_clauses(clauses: &[String], fallback: &str) -> String {
    let mut seen = BTreeSet::new();
    let mut ordered = Vec::new();
    for c in clauses {
        let key = c.to_ascii_lowercase();
        if seen.insert(key) {
            ordered.push(c.as_str());
        }
    }
    if ordered.is_empty() {
        fallback.to_string()
    } else {
        ordered.join(" ")
    }
}

fn has_skill_facet(low: &str) -> bool {
    [
        "skill",
        "runbook",
        "playbook",
        "workflow",
        "deploy",
        "procedure",
        "how to ",
        "steps to ",
        "checklist",
        "troubleshoot",
        "migration",
        "migrate",
        "recipe",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

fn has_memory_facet(low: &str) -> bool {
    [
        "my ",
        "prefer",
        "preference",
        "remember",
        "user ",
        "decision",
        "decided",
        "convention",
        "style",
        "history",
        "previously",
        "last session",
        "always ",
        "never ",
        "profile",
        "event",
        "pitfall",
        "case",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

fn has_resource_facet(raw: &str, low: &str) -> bool {
    if raw.contains('/')
        || raw.contains("::")
        || raw.contains(".rs")
        || raw.contains(".ts")
        || raw.contains(".py")
    {
        return true;
    }
    [
        "bug",
        "code",
        "module",
        "struct",
        "function",
        "architecture",
        "schema",
        "table",
        "api",
        "endpoint",
        "wal",
        "checksum",
        "index",
        "config",
        "spec",
        "doc",
        "wiki",
        "graph",
        "fix ",
        "error",
        "crash",
        "latency",
        "service",
        "database",
        "storage",
        "parser",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

/// Deterministically classifies `query` into the optimal [`SearchIntent`].
#[must_use]
pub fn classify_query_intent(query: &str) -> IntentClassification {
    let low = query.to_ascii_lowercase();

    // 1. Explicit `wiki://` URI or subtree browsing -> VFS Recursive Retrieval.
    if let Some(uri) = extract_wiki_uri(query) {
        return IntentClassification {
            intent: SearchIntent::VfsRecursive,
            confidence: 0.98,
            reason: format!("explicit virtual filesystem scope '{uri}' detected"),
            scope_uri: Some(uri),
            impact_targets: Vec::new(),
            point_in_time: None,
        };
    }
    if low.contains("subtree")
        || low.contains("directory recursive")
        || low.contains("browse folder")
    {
        return IntentClassification {
            intent: SearchIntent::VfsRecursive,
            confidence: 0.85,
            reason: "directory/subtree traversal cue detected".to_string(),
            scope_uri: Some("wiki://".to_string()),
            impact_targets: Vec::new(),
            point_in_time: None,
        };
    }

    // 2. Blast-radius / change-impact queries -> Reverse-Dependency Impact Analysis.
    if low.contains("blast radius")
        || low.contains("what breaks")
        || low.contains("what happens if")
        || low.contains("impact of changing")
        || low.contains("impact of editing")
        || low.contains("impact of modifying")
        || low.contains("who calls")
        || low.contains("who depends on")
        || low.contains("depends on ")
        || low.contains("downstream callers")
        || low.contains("affected by changing")
    {
        let targets = extract_impact_targets(query);
        return IntentClassification {
            intent: SearchIntent::BlastRadiusImpact,
            confidence: 0.94,
            reason: format!(
                "change-impact / reverse-dependency cue detected (targets={})",
                targets.len()
            ),
            scope_uri: None,
            impact_targets: targets,
            point_in_time: None,
        };
    }

    // 3. Temporal / historical time-travel queries -> Bi-Temporal History Lens.
    let explicit_ts = extract_timestamp_token(&low);
    let has_year_cue = has_historical_year_phrase(&low);
    if explicit_ts.is_some()
        || has_year_cue
        || low.contains("historically")
        || low.contains("previously")
        || low.contains("previous ")
        || low.contains("used to ")
        || low.contains("what was ")
        || low.contains("before migration")
        || low.contains("before switching")
        || low.contains("timeline of")
        || low.contains("history of")
        || low.contains("at time ")
    {
        return IntentClassification {
            intent: SearchIntent::TemporalHistory,
            confidence: 0.92,
            reason: match explicit_ts {
                Some(t) => format!("explicit point-in-time timestamp t={} detected", t.raw()),
                None => "historical / temporal evolution cue detected".to_string(),
            },
            scope_uri: None,
            impact_targets: Vec::new(),
            point_in_time: explicit_ts,
        };
    }

    // 3B. Macro corpus-wide thematic/risk synthesis -> Global Graph+RAG over Attributed Communities.
    if low.contains("across all")
        || low.contains("overall themes")
        || low.contains("primary themes")
        || low.contains("main themes")
        || low.contains("major risks")
        || low.contains("primary risks")
        || low.contains("top risks")
        || low.contains("corpus-wide")
        || low.contains("summarize the entire")
        || low.contains("all domains")
        || low.contains("big picture")
    {
        return IntentClassification {
            intent: SearchIntent::GlobalGraphRag,
            confidence: 0.93,
            reason: "corpus-wide macro thematic/risk cue routed to Global Graph+RAG".to_string(),
            scope_uri: None,
            impact_targets: Vec::new(),
            point_in_time: None,
        };
    }

    // 4. Deep multi-hop architecture / synthesis / comparison queries -> 3-Pass DeepResearch.
    if low.contains("deep research")
        || low.contains("end-to-end")
        || low.contains("end to end")
        || low.contains("architecture of")
        || ((low.contains("how do ") || low.contains("how does ")) && low.contains(" interact"))
        || low.contains("compare ")
        || low.contains("trace the full")
        || low.contains("investigate why")
        || low.contains("why does ")
        || low.contains("why did ")
        || low.contains("explain how ")
    {
        return IntentClassification {
            intent: SearchIntent::DeepResearch,
            confidence: 0.89,
            reason: "multi-hop architectural / synthesis cue detected".to_string(),
            scope_uri: None,
            impact_targets: Vec::new(),
            point_in_time: None,
        };
    }

    // 5. Procedural / runbook / troubleshooting queries -> Procedural Skill & Workflow Routing.
    if low.starts_with("how to ")
        || low.contains(" how to ")
        || low.contains("runbook")
        || low.contains("playbook")
        || low.contains("workflow for")
        || low.contains("skill for")
        || low.contains("troubleshoot")
        || low.contains("fix ")
        || low.contains("steps to ")
    {
        return IntentClassification {
            intent: SearchIntent::ProceduralSkill,
            confidence: 0.88,
            reason: "procedural / runbook / troubleshooting cue detected".to_string(),
            scope_uri: None,
            impact_targets: Vec::new(),
            point_in_time: None,
        };
    }

    // 6. Default: fast 5-stage cognitive-spectral lookup & submodular packing.
    IntentClassification {
        intent: SearchIntent::DirectLookup,
        confidence: 0.80,
        reason: "standard factual/entity lookup routed to 5-stage cognitive-spectral engine"
            .to_string(),
        scope_uri: None,
        impact_targets: Vec::new(),
        point_in_time: None,
    }
}

/// Automatically routes and executes `query` using the optimal retrieval strategy.
pub fn auto_ask(
    wiki: &mut AgentWiki,
    query: &str,
    agent_id: Option<&str>,
    project_scope: Option<&str>,
    token_budget: usize,
    now: Timestamp,
) -> Result<AutoAskReport> {
    let classification = classify_query_intent(query);
    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "<!-- AUTO_ROUTER: intent={} confidence={:.2} reason=\"{}\" -->",
        classification.intent.as_str(),
        classification.confidence,
        classification.reason
    );

    let top_nodes = match classification.intent {
        SearchIntent::VfsRecursive => {
            let scope = classification.scope_uri.as_deref().unwrap_or("wiki://");
            let clean_query = query.replace(scope, "").trim().to_string();
            let q = if clean_query.is_empty() {
                query
            } else {
                &clean_query
            };
            let res = wiki.vfs_search_cached(
                q,
                scope,
                &VfsSearchConfig {
                    top_k: 6,
                    agent_id: agent_id.map(ToString::to_string),
                    now,
                    ..VfsSearchConfig::default()
                },
            );
            let _ = writeln!(rendered, "{}", res.trajectory.to_markdown());
            let _ = writeln!(rendered, "## Ranked VFS Hits");
            for hit in &res.hits {
                let _ = writeln!(
                    rendered,
                    "- `{}` ({:.3}{}) — {}",
                    hit.uri,
                    hit.score,
                    if hit.via_hypergraph_bridge {
                        ", hypergraph-bridge"
                    } else {
                        ""
                    },
                    hit.digest
                );
            }
            res.hits.iter().filter_map(|h| h.node_id).collect()
        }
        SearchIntent::BlastRadiusImpact => {
            let targets = if classification.impact_targets.is_empty() {
                vec![query.to_string()]
            } else {
                classification.impact_targets.clone()
            };
            let rep = wiki.impact(&targets, 6);
            rendered.push_str(&rep.to_markdown(&wiki.store));
            rep.seed_nodes
                .iter()
                .copied()
                .chain(rep.impacted_modules.iter().map(|&(id, _)| id))
                .chain(rep.impacted_skills.iter().map(|&(id, _)| id))
                .collect()
        }
        SearchIntent::TemporalHistory => {
            let temporal = match classification.point_in_time {
                Some(ts) => TemporalQuery::PointInTime {
                    valid_at: ts,
                    known_at: now,
                },
                None => TemporalQuery::AllHistory,
            };
            let mut req = QueryRequest::current(query, now)
                .with_temporal(temporal)
                .with_top_k(8);
            if let Some(a) = agent_id {
                req = req.with_agent_id(a);
            }
            if let Some(p) = project_scope {
                req = req.with_project_scope(p);
            }
            let pkt = wiki.pack(&req, token_budget.max(300));
            rendered.push_str(&pkt.rendered);
            pkt.entries.iter().map(|e| e.node_id).collect()
        }
        SearchIntent::GlobalGraphRag => {
            let res = wiki.graph_rag(
                query,
                now,
                &GraphRagConfig {
                    mode: GraphRagMode::Global,
                    token_budget: token_budget.max(400),
                    agent_id: agent_id.map(ToString::to_string),
                    project_scope: project_scope.map(ToString::to_string),
                    ..GraphRagConfig::default()
                },
            );
            rendered.push_str(&res.rendered);
            res.packed.entries.iter().map(|e| e.node_id).collect()
        }
        SearchIntent::DeepResearch => {
            let dossier = wiki.deep_research(
                query,
                &[],
                now,
                DeepResearchConfig {
                    max_iterations: 3,
                    token_budget: token_budget.max(500),
                    file_back: false,
                },
            )?;
            rendered.push_str(&dossier.markdown);
            dossier.evidence_nodes.iter().map(|s| s.node_id).collect()
        }
        SearchIntent::ProceduralSkill => {
            let mut req = QueryRequest::current(query, now)
                .with_kinds(vec![
                    NodeKind::Skill,
                    NodeKind::Workflow,
                    NodeKind::WikiPage,
                ])
                .with_top_k(8);
            if let Some(a) = agent_id {
                req = req.with_agent_id(a);
            }
            if let Some(p) = project_scope {
                req = req.with_project_scope(p);
            }
            let pkt = wiki.pack_cache_aligned(&req, token_budget.max(350));
            if pkt.entries.is_empty() {
                // Fallback to unrestricted pack if no dedicated procedural nodes match.
                let mut fallback_req = QueryRequest::current(query, now).with_top_k(8);
                if let Some(a) = agent_id {
                    fallback_req = fallback_req.with_agent_id(a);
                }
                if let Some(p) = project_scope {
                    fallback_req = fallback_req.with_project_scope(p);
                }
                let fb_pkt = wiki.pack_cache_aligned(&fallback_req, token_budget.max(350));
                rendered.push_str(&fb_pkt.rendered);
                fb_pkt.entries.iter().map(|e| e.node_id).collect()
            } else {
                rendered.push_str(&pkt.rendered);
                pkt.entries.iter().map(|e| e.node_id).collect()
            }
        }
        SearchIntent::DirectLookup => {
            let mut req = QueryRequest::current(query, now).with_top_k(8);
            if let Some(a) = agent_id {
                req = req.with_agent_id(a);
            }
            if let Some(p) = project_scope {
                req = req.with_project_scope(p);
            }
            let pkt = wiki.pack_cache_aligned(&req, token_budget.max(350));
            rendered.push_str(&pkt.rendered);
            pkt.entries.iter().map(|e| e.node_id).collect()
        }
    };

    Ok(AutoAskReport {
        query: query.to_string(),
        classification,
        top_nodes,
        rendered,
    })
}

fn extract_wiki_uri(query: &str) -> Option<String> {
    for tok in query.split_whitespace() {
        let cleaned = tok.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | '?' | ')'));
        if cleaned.starts_with("wiki://") {
            return Some(cleaned.to_string());
        }
    }
    None
}

fn extract_timestamp_token(lower_query: &str) -> Option<Timestamp> {
    for marker in ["t=", "at t=", "at time "] {
        if let Some(pos) = lower_query.find(marker) {
            let rest = &lower_query[pos + marker.len()..];
            let digits: String = rest
                .chars()
                .skip_while(|c| c.is_whitespace())
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(n) = digits.parse::<u64>() {
                return Some(Timestamp(n));
            }
        }
    }
    None
}

fn extract_impact_targets(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (idx, tok) in query.split_whitespace().enumerate() {
        let clean = tok.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | '?' | '.'));
        if clean.is_empty() {
            continue;
        }
        let has_code_ext = std::path::Path::new(clean).extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("rs")
                || ext.eq_ignore_ascii_case("ts")
                || ext.eq_ignore_ascii_case("py")
                || ext.eq_ignore_ascii_case("go")
                || ext.eq_ignore_ascii_case("js")
                || ext.eq_ignore_ascii_case("java")
                || ext.eq_ignore_ascii_case("cpp")
        });
        // Detect PascalCase / camelCase code symbols (e.g. `AgentWiki`, `HypergraphStore`, `packContext`)
        // without falsely matching sentence-initial capitalized words like `"What"`.
        let is_camel_or_pascal = clean.len() >= 3
            && clean.chars().all(|c| c.is_ascii_alphanumeric())
            && clean.chars().any(|c| c.is_ascii_lowercase())
            && clean.chars().skip(1).any(|c| c.is_ascii_uppercase())
            && (idx > 0 || clean.chars().next().is_some_and(|c| c.is_ascii_lowercase()));
        if clean.contains('/')
            || clean.contains("::")
            || clean.contains('_')
            || has_code_ext
            || is_camel_or_pascal
        {
            out.push(clean.to_string());
        }
    }
    out
}

fn has_historical_year_phrase(lower_query: &str) -> bool {
    let words: Vec<&str> = lower_query
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    words.windows(2).any(|w| {
        matches!(w[0], "in" | "during" | "before" | "since" | "until")
            && w[1].len() == 4
            && w[1].chars().all(|c| c.is_ascii_digit())
            && (w[1].starts_with("19") || w[1].starts_with("20"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_six_search_intents_accurately() {
        assert_eq!(
            classify_query_intent("Search wiki://code/src/payments billing").intent,
            SearchIntent::VfsRecursive
        );
        assert_eq!(
            classify_query_intent("What is the blast radius of changing src/storage/ledger.rs?")
                .intent,
            SearchIntent::BlastRadiusImpact
        );
        let hist = classify_query_intent("What database did we use previously at t=150?");
        assert_eq!(hist.intent, SearchIntent::TemporalHistory);
        assert_eq!(hist.point_in_time, Some(Timestamp(150)));
        assert_eq!(
            classify_query_intent("Trace the full architecture of submodular packing").intent,
            SearchIntent::DeepResearch
        );
        assert_eq!(
            classify_query_intent("How to deploy zero-downtime postgres migration runbook").intent,
            SearchIntent::ProceduralSkill
        );
        assert_eq!(
            classify_query_intent("What port does the billing service listen on?").intent,
            SearchIntent::DirectLookup
        );
    }

    #[test]
    fn composite_typed_query_planner_decomposes_multi_scope_prompt() {
        let plans = plan_typed_queries(
            "Fix WAL checksum bug following my Rust preference and deploy skill",
        );
        assert_eq!(
            plans.len(),
            3,
            "expected Resource + Memory + Skill plans: {plans:?}"
        );
        assert_eq!(plans[0].target, QueryTargetScope::Resource);
        assert_eq!(plans[1].target, QueryTargetScope::Memory);
        assert_eq!(plans[2].target, QueryTargetScope::Skill);
        let sum_w: f64 = plans.iter().map(|p| p.weight).sum();
        assert!((sum_w - 1.0).abs() < 1e-6);

        let skill_only = plan_typed_queries("How to run the zero-downtime deploy runbook");
        assert_eq!(skill_only.len(), 1);
        assert_eq!(skill_only[0].target, QueryTargetScope::Skill);
    }
}
