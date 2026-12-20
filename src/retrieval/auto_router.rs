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
/// scope-targeted [`TypedQuery`] plans (`Resource`, `Memory`, `Skill`) using whole-word
/// grammatical & structural scope prototypes (zero raw substring `.contains()`).
#[must_use]
pub fn plan_typed_queries(query: &str) -> Vec<TypedQuery> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let clauses = split_composite_clauses(trimmed);
    let mut resource_clauses = Vec::new();
    let mut memory_clauses = Vec::new();
    let mut skill_clauses = Vec::new();

    for clause in &clauses {
        let scores = score_clause_scope_affinities(clause);
        if scores.resource >= 0.35 {
            resource_clauses.push(clause.clone());
        }
        if scores.memory >= 0.35 {
            memory_clauses.push(clause.clone());
        }
        if scores.skill >= 0.35 {
            skill_clauses.push(clause.clone());
        }
    }

    // Whole-query structural check if a facet spans clause boundaries.
    let whole = score_clause_scope_affinities(trimmed);
    if skill_clauses.is_empty() && whole.skill >= 0.35 {
        skill_clauses.push(trimmed.to_string());
    }
    if memory_clauses.is_empty() && whole.memory >= 0.35 {
        memory_clauses.push(trimmed.to_string());
    }
    if resource_clauses.is_empty() && whole.resource >= 0.35 {
        resource_clauses.push(trimmed.to_string());
    }

    finalize_typed_query_plans(trimmed, &resource_clauses, &memory_clauses, &skill_clauses)
}

/// Corpus-driven multi-scope query planner: probes the live indexed hypergraph (`LexicalIndex`
/// and attached 4-bit `Model2Vec` if present) per clause to measure real retrieval affinity across
/// `Resource`, `Memory`, and `Skill` lanes — generalizing seamlessly to ANY domain (Zig, Elixir,
/// Genomics, Finance, Cardiology) with zero hardcoded domain word lists!
#[must_use]
pub fn plan_typed_queries_for_wiki(wiki: &mut AgentWiki, query: &str) -> Vec<TypedQuery> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if wiki.store.node_count() == 0 {
        return plan_typed_queries(trimmed);
    }

    wiki.engine.lexical.sync(&wiki.store);
    let clauses = split_composite_clauses(trimmed);
    let mut resource_clauses = Vec::new();
    let mut memory_clauses = Vec::new();
    let mut skill_clauses = Vec::new();
    let mut scope_mass = [0.0_f64; 3]; // [Resource, Memory, Skill]

    for clause in &clauses {
        let struct_scores = score_clause_scope_affinities(clause);
        let q_emb = wiki
            .engine
            .local_embedder
            .as_ref()
            .and_then(|m| crate::retrieval::Embedder::embed(m.as_ref(), clause));
        let signals =
            wiki.engine
                .lexical
                .score_query_fast(&wiki.store, clause, &[], q_emb.as_deref());

        let mut clause_mass = [0.0_f64; 3];
        for (&nid, sig) in &signals {
            if sig.fused < 0.22 {
                continue;
            }
            let Some(node) = wiki.store.node(nid) else {
                continue;
            };
            if node.status != crate::model::NodeStatus::Active {
                continue;
            }
            let idx = match node.kind {
                NodeKind::WikiPage | NodeKind::Entity | NodeKind::RawSource => 0,
                NodeKind::Fact | NodeKind::Episode => 1,
                NodeKind::Skill | NodeKind::Workflow => 2,
            };
            clause_mass[idx] = clause_mass[idx].max(sig.fused);
        }

        let r_score = struct_scores.resource.max(clause_mass[0] * 0.90);
        let m_score = struct_scores.memory.max(clause_mass[1] * 0.90);
        let s_score = struct_scores.skill.max(clause_mass[2] * 0.90);

        if r_score >= 0.35 {
            resource_clauses.push(clause.clone());
            scope_mass[0] = scope_mass[0].max(r_score);
        }
        if m_score >= 0.35 {
            memory_clauses.push(clause.clone());
            scope_mass[1] = scope_mass[1].max(m_score);
        }
        if s_score >= 0.35 {
            skill_clauses.push(clause.clone());
            scope_mass[2] = scope_mass[2].max(s_score);
        }
    }

    // Fallback to whole-query structural check if any scope stayed empty.
    let whole = score_clause_scope_affinities(trimmed);
    if resource_clauses.is_empty() && whole.resource >= 0.35 {
        resource_clauses.push(trimmed.to_string());
        scope_mass[0] = whole.resource;
    }
    if memory_clauses.is_empty() && whole.memory >= 0.35 {
        memory_clauses.push(trimmed.to_string());
        scope_mass[1] = whole.memory;
    }
    if skill_clauses.is_empty() && whole.skill >= 0.35 {
        skill_clauses.push(trimmed.to_string());
        scope_mass[2] = whole.skill;
    }

    let mut raw_plans: Vec<(QueryTargetScope, String, f64)> = Vec::new();
    if !resource_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Resource,
            join_unique_clauses(&resource_clauses, trimmed),
            (0.42 + 0.15 * scope_mass[0]).clamp(0.25, 0.70),
        ));
    }
    if !memory_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Memory,
            join_unique_clauses(&memory_clauses, trimmed),
            (0.26 + 0.15 * scope_mass[1]).clamp(0.20, 0.55),
        ));
    }
    if !skill_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Skill,
            join_unique_clauses(&skill_clauses, trimmed),
            (0.26 + 0.15 * scope_mass[2]).clamp(0.20, 0.55),
        ));
    }
    if raw_plans.is_empty() {
        return finalize_typed_query_plans(trimmed, &[], &[], &[]);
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

fn finalize_typed_query_plans(
    trimmed: &str,
    resource_clauses: &[String],
    memory_clauses: &[String],
    skill_clauses: &[String],
) -> Vec<TypedQuery> {
    let mut raw_plans: Vec<(QueryTargetScope, String, f64)> = Vec::new();
    if !resource_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Resource,
            join_unique_clauses(resource_clauses, trimmed),
            0.45,
        ));
    }
    if !memory_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Memory,
            join_unique_clauses(memory_clauses, trimmed),
            0.28,
        ));
    }
    if !skill_clauses.is_empty() {
        raw_plans.push((
            QueryTargetScope::Skill,
            join_unique_clauses(skill_clauses, trimmed),
            0.27,
        ));
    }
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
    let typed_queries = plan_typed_queries_for_wiki(wiki, query);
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

struct ScopeAffinityScores {
    resource: f64,
    memory: f64,
    skill: f64,
}

fn tokenize_words_exact(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Scores a clause across `(Resource, Memory, Skill)` using exact whole-word grammatical/structural
/// features (code paths, identifiers, 1st-person/memory grammar, procedural/step grammar) —
/// replacing raw substring `.contains()` lists with clean structural token-boundary signals.
fn score_clause_scope_affinities(clause: &str) -> ScopeAffinityScores {
    const SKILL_TOKENS: &[&str] = &[
        "skill",
        "skills",
        "runbook",
        "playbook",
        "workflow",
        "deploy",
        "deployment",
        "procedure",
        "checklist",
        "troubleshoot",
        "migration",
        "migrate",
        "recipe",
        "pattern",
    ];
    const MEMORY_TOKENS: &[&str] = &[
        "my",
        "prefer",
        "preference",
        "preferences",
        "remember",
        "user",
        "decision",
        "decisions",
        "decided",
        "convention",
        "style",
        "history",
        "previously",
        "always",
        "never",
        "profile",
        "event",
        "pitfall",
        "case",
    ];
    const RESOURCE_NOUNS: &[&str] = &[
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
        "index",
        "config",
        "spec",
        "doc",
        "docs",
        "wiki",
        "graph",
        "fix",
        "error",
        "crash",
        "latency",
        "service",
        "database",
        "storage",
        "parser",
    ];

    let words = tokenize_words_exact(clause);
    let wset: BTreeSet<&str> = words.iter().map(String::as_str).collect();
    let has_bigram = |a: &str, b: &str| words.windows(2).any(|w| w[0] == a && w[1] == b);

    // Structural technical/code-artifact signal (paths, qualified symbols, snake_case, CamelCase, ALL-CAPS acronyms).
    let has_code_path_or_symbol = clause.split_whitespace().any(|raw| {
        let tok = raw.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | '?' | '.' | ')'));
        tok.contains('/')
            || tok.contains("::")
            || tok.contains('_')
            || (tok.len() >= 3
                && tok.chars().all(|c| c.is_ascii_uppercase())
                && !matches!(tok, "THE" | "AND" | "FOR" | "NOT"))
            || (tok.len() >= 4
                && tok.chars().all(|c| c.is_ascii_alphanumeric())
                && tok.chars().any(|c| c.is_ascii_lowercase())
                && tok.chars().skip(1).any(|c| c.is_ascii_uppercase()))
    });

    let skill_hits = SKILL_TOKENS.iter().filter(|t| wset.contains(*t)).count();
    let skill_grammar = has_bigram("how", "to") || has_bigram("steps", "to");
    let skill = (skill_hits as f64 * 0.45 + if skill_grammar { 0.45 } else { 0.0 }).min(1.0);

    let mem_hits = MEMORY_TOKENS.iter().filter(|t| wset.contains(*t)).count();
    let mem_grammar = has_bigram("last", "session") || has_bigram("my", "team");
    let memory = (mem_hits as f64 * 0.40 + if mem_grammar { 0.45 } else { 0.0 }).min(1.0);

    let res_hits = RESOURCE_NOUNS.iter().filter(|t| wset.contains(*t)).count();
    let resource =
        (res_hits as f64 * 0.40 + if has_code_path_or_symbol { 0.55 } else { 0.0 }).min(1.0);

    ScopeAffinityScores {
        resource,
        memory,
        skill,
    }
}

/// Deterministically classifies `query` into the optimal [`SearchIntent`] using exact structural
/// extractors (`wiki://` URI, `t=N`/year timestamps, code paths/PascalCase symbols) and weighted
/// whole-word/bigram prototype scoring (zero raw substring `.contains()` ladders).
#[must_use]
pub fn classify_query_intent(query: &str) -> IntentClassification {
    let low = query.to_ascii_lowercase();
    let words = tokenize_words_exact(query);
    let wset: BTreeSet<&str> = words.iter().map(String::as_str).collect();
    let has_bigram = |a: &str, b: &str| words.windows(2).any(|w| w[0] == a && w[1] == b);

    // 1. Explicit `wiki://` URI or structural directory traversal -> VFS Recursive Retrieval.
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
    if wset.contains("subtree")
        || has_bigram("directory", "recursive")
        || has_bigram("browse", "folder")
    {
        return IntentClassification {
            intent: SearchIntent::VfsRecursive,
            confidence: 0.85,
            reason: "directory/subtree traversal structure detected".to_string(),
            scope_uri: Some("wiki://".to_string()),
            impact_targets: Vec::new(),
            point_in_time: None,
        };
    }

    // 2. Reverse-dependency / change-impact structure -> BlastRadiusImpact.
    let impact_targets = extract_impact_targets(query);
    let impact_score: f64 = [
        (has_bigram("blast", "radius"), 0.95),
        (has_bigram("what", "breaks"), 0.90),
        (has_bigram("what", "happens") && wset.contains("if"), 0.85),
        (
            wset.contains("impact")
                && (wset.contains("changing")
                    || wset.contains("editing")
                    || wset.contains("modifying")),
            0.92,
        ),
        (
            has_bigram("who", "calls")
                || has_bigram("who", "depends")
                || has_bigram("depends", "on"),
            0.90,
        ),
        (
            has_bigram("downstream", "callers")
                || (wset.contains("affected") && wset.contains("changing")),
            0.90,
        ),
    ]
    .iter()
    .filter(|(cond, _)| *cond)
    .map(|(_, w)| *w)
    .fold(0.0_f64, f64::max);

    if impact_score >= 0.80 {
        return IntentClassification {
            intent: SearchIntent::BlastRadiusImpact,
            confidence: impact_score,
            reason: format!(
                "change-impact / reverse-dependency structure detected (targets={})",
                impact_targets.len()
            ),
            scope_uri: None,
            impact_targets,
            point_in_time: None,
        };
    }

    // 3. Bi-temporal / historical point-in-time structure -> TemporalHistory.
    let explicit_ts = extract_timestamp_token(&low);
    let has_year_cue = has_historical_year_phrase(&low);
    let temporal_lexical = wset.contains("historically")
        || wset.contains("previously")
        || wset.contains("previous")
        || wset.contains("timeline")
        || has_bigram("used", "to")
        || has_bigram("what", "was")
        || has_bigram("history", "of")
        || has_bigram("before", "migration")
        || has_bigram("before", "switching")
        || has_bigram("at", "time");
    if explicit_ts.is_some() || has_year_cue || temporal_lexical {
        return IntentClassification {
            intent: SearchIntent::TemporalHistory,
            confidence: 0.92,
            reason: match explicit_ts {
                Some(t) => format!("explicit point-in-time timestamp t={} detected", t.raw()),
                None => "historical / temporal evolution structure detected".to_string(),
            },
            scope_uri: None,
            impact_targets: Vec::new(),
            point_in_time: explicit_ts,
        };
    }

    // 4. Score remaining analytical intents via tokenized prototype weights (highest wins cleanly!).
    let global_score = [
        (
            has_bigram("across", "all")
                || has_bigram("all", "domains")
                || has_bigram("corpus", "wide"),
            0.93,
        ),
        (
            has_bigram("overall", "themes")
                || has_bigram("primary", "themes")
                || has_bigram("main", "themes"),
            0.92,
        ),
        (
            has_bigram("major", "risks")
                || has_bigram("primary", "risks")
                || has_bigram("top", "risks"),
            0.92,
        ),
        (
            has_bigram("big", "picture") || (wset.contains("summarize") && wset.contains("entire")),
            0.90,
        ),
    ]
    .iter()
    .filter(|(c, _)| *c)
    .map(|(_, s)| *s)
    .fold(0.0_f64, f64::max);

    let deep_score = [
        (
            has_bigram("deep", "research") || has_bigram("end", "to"),
            0.91,
        ),
        (
            has_bigram("architecture", "of") || has_bigram("trace", "the"),
            0.89,
        ),
        (
            wset.contains("compare") || has_bigram("investigate", "why"),
            0.89,
        ),
        (
            (has_bigram("how", "do") || has_bigram("how", "does")) && wset.contains("interact"),
            0.90,
        ),
        (
            has_bigram("why", "does") || has_bigram("why", "did") || has_bigram("explain", "how"),
            0.88,
        ),
    ]
    .iter()
    .filter(|(c, _)| *c)
    .map(|(_, s)| *s)
    .fold(0.0_f64, f64::max);

    let proc_score = [
        (has_bigram("how", "to") || has_bigram("steps", "to"), 0.88),
        (
            wset.contains("runbook") || wset.contains("playbook") || wset.contains("troubleshoot"),
            0.88,
        ),
        (
            has_bigram("workflow", "for") || has_bigram("skill", "for") || wset.contains("fix"),
            0.86,
        ),
    ]
    .iter()
    .filter(|(c, _)| *c)
    .map(|(_, s)| *s)
    .fold(0.0_f64, f64::max);

    let best = [
        (
            SearchIntent::GlobalGraphRag,
            global_score,
            "corpus-wide thematic/risk structure routed to Global Graph+RAG",
        ),
        (
            SearchIntent::DeepResearch,
            deep_score,
            "multi-hop architectural / synthesis structure routed to DeepResearch",
        ),
        (
            SearchIntent::ProceduralSkill,
            proc_score,
            "procedural / runbook structure routed to ProceduralSkill",
        ),
    ]
    .into_iter()
    .max_by(|a, b| a.1.total_cmp(&b.1));

    if let Some((intent, score, reason)) = best
        && score >= 0.80
    {
        return IntentClassification {
            intent,
            confidence: score,
            reason: reason.to_string(),
            scope_uri: None,
            impact_targets: Vec::new(),
            point_in_time: None,
        };
    }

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
    let mut classification = classify_query_intent(query);
    // Live corpus-affinity refinement: if stateless grammar landed on `DirectLookup`, inspect
    // actual indexed signal dominance so procedural skills/workflows in ANY domain auto-route
    // without requiring English cue keywords!
    if classification.intent == SearchIntent::DirectLookup && wiki.store.node_count() > 0 {
        wiki.engine.lexical.sync(&wiki.store);
        let q_emb = wiki
            .engine
            .local_embedder
            .as_ref()
            .and_then(|m| crate::retrieval::Embedder::embed(m.as_ref(), query));
        let signals =
            wiki.engine
                .lexical
                .score_query_fast(&wiki.store, query, &[], q_emb.as_deref());
        let mut max_proc = 0.0_f64;
        let mut max_other = 0.0_f64;
        for (&nid, sig) in &signals {
            if let Some(node) = wiki.store.node(nid)
                && node.status == crate::model::NodeStatus::Active
            {
                if node.kind.is_procedural() {
                    max_proc = max_proc.max(sig.fused + sig.trigger_hit * 0.25);
                } else {
                    max_other = max_other.max(sig.fused);
                }
            }
        }
        if max_proc >= 0.55 && max_proc >= max_other * 1.20 {
            classification.intent = SearchIntent::ProceduralSkill;
            classification.confidence = (0.82 + 0.14 * max_proc.min(1.0)).min(0.96);
            classification.reason = format!(
                "live corpus procedural affinity dominated ({max_proc:.2} vs {max_other:.2})"
            );
        }
    }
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
