//! `ROGRAG` Symbolic `LogicForm` Hypergraph Query Engine + Dual Fuzzy Fallback
//! (`automataIA/graphrag-rs` `rograg`-inspired, 100% pure-`std` Rust).
//!
//! Composes exact boolean set algebra (`Intersect`, `Union`, `Difference`) over typed
//! bi-temporal hyperedge traversals (`CodeCalls`, `SkillRequires`, `SkillFailsUnder`,
//! `Demonstrates`, `SchemaReferences`, `DocDriftsFrom`, `Supersedes`, `MentionsEntity`) with
//! strict RBAC ACL, TTL, and project-scope isolation — falling back seamlessly to Hybrid
//! Graph+RAG when symbolic bindings are empty.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::AgentWiki;
use crate::graph::{HypergraphStore, MotifPattern, find_motif_matches, jaro_winkler};
use crate::model::{
    EdgeId, EdgeKind, NodeId, NodeKind, NodeStatus, ParticipantRole, TemporalQuery, Timestamp,
};
use crate::retrieval::filter::MetadataFilter;
use crate::retrieval::{GraphRagConfig, GraphRagMode, run_graph_rag_cached};

/// Traversal direction over directed/n-ary hyperedge participant roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TraverseDir {
    /// Follow `Subject/Source/Procedure/Newer -> Object/Precondition/Context/Output/Older`.
    Outgoing,
    /// Follow `Object/Precondition/Context/Output/Older -> Subject/Source/Procedure/Newer`
    /// (e.g. "modules calling X", "skills requiring X").
    Incoming,
    /// Follow any co-participation inside a hyperedge regardless of role direction.
    Both,
}

/// Composable symbolic relational query AST over the bi-temporal hypergraph.
#[derive(Debug, Clone, PartialEq)]
pub enum LogicExpr {
    /// Fuzzy alias-aware entity/node binder (exact token + Jaro-Winkler + ontology aliases).
    MatchEntity {
        /// Entity surface name or phrase to bind.
        query: String,
        /// Minimum similarity threshold in `(0.0, 1.0]` (recommended: `0.78`).
        min_similarity: f64,
    },
    /// Selects all visible active nodes of a given [`NodeKind`].
    ByKind(NodeKind),
    /// Selects all visible active nodes carrying `tag` (case-insensitive).
    ByTag(String),
    /// Selects all visible active nodes matching a structured [`MetadataFilter`] predicate.
    ByFilter(MetadataFilter),
    /// Matches a `VF2` typed subgraph motif DSL and extracts all grounded bindings of `target_var`.
    MatchMotif {
        /// Compact motif DSL string (e.g. `"(?svc:entity) -[CodeCalls]-> (?db:entity)"`).
        pattern_dsl: String,
        /// Pattern variable name (without `?`) whose bound node IDs are returned.
        target_var: String,
    },
    /// Selects all visible nodes with a specific lifecycle [`NodeStatus`].
    FilterStatus(NodeStatus),
    /// Traverses `1..=max_hops` over hyperedges matching `edge_kinds` (empty = any active edge).
    Traverse {
        /// Starting node-set expression.
        from: Box<Self>,
        /// Allowed hyperedge kinds (empty matches any non-contradicting structural edge).
        edge_kinds: Vec<EdgeKind>,
        /// Role direction to traverse.
        direction: TraverseDir,
        /// Maximum hop depth (`1..=4`).
        max_hops: usize,
    },
    /// Set intersection (`A AND B`).
    Intersect(Box<Self>, Box<Self>),
    /// Set union (`A OR B`).
    Union(Box<Self>, Box<Self>),
    /// Set difference (`A WITHOUT B` / `A AND NOT B`).
    Difference(Box<Self>, Box<Self>),
    /// Evaluates `inner` under a specific bi-temporal [`TemporalQuery`] lens.
    TemporalSlice {
        /// Inner relational expression.
        inner: Box<Self>,
        /// Point-in-time or full-history temporal filter.
        temporal: TemporalQuery,
    },
}

/// Auditable output produced by [`execute_logic_form`] or [`run_rograg`].
#[derive(Debug, Clone)]
pub struct LogicFormResult {
    /// Deterministic sorted list of matched grounded node IDs.
    pub matched_nodes: Vec<NodeId>,
    /// Hyperedges traversed as logical witnesses for the matched set.
    pub witness_edges: Vec<EdgeId>,
    /// Step-by-step symbolic evaluation trace.
    pub trace: Vec<String>,
    /// `true` when symbolic matching returned empty and `ROGRAG` fell back to Hybrid Graph+RAG.
    pub used_fuzzy_fallback: bool,
    /// Human- and agent-readable Markdown output.
    pub rendered: String,
}

/// Evaluates a symbolic [`LogicExpr`] over `store` enforcing RBAC ACL, TTL, project scope,
/// and bi-temporal truth with deterministic witness tracking.
#[must_use]
pub fn execute_logic_form(
    store: &HypergraphStore,
    expr: &LogicExpr,
    agent_id: Option<&str>,
    project_scope: Option<&str>,
    now: Timestamp,
) -> LogicFormResult {
    let mut witnesses: BTreeSet<EdgeId> = BTreeSet::new();
    let mut trace: Vec<String> = Vec::new();
    let ctx = EvalCtx {
        store,
        agent_id,
        project_scope,
        temporal: TemporalQuery::Current(now),
    };
    let set = eval_expr(&ctx, expr, &mut witnesses, &mut trace);
    let matched_nodes: Vec<NodeId> = set.into_iter().collect();
    let witness_edges: Vec<EdgeId> = witnesses.into_iter().collect();
    let rendered = render_logic_result(store, &matched_nodes, &witness_edges, &trace);

    LogicFormResult {
        matched_nodes,
        witness_edges,
        trace,
        used_fuzzy_fallback: false,
        rendered,
    }
}

/// Compiles structured natural-language relational questions into a symbolic [`LogicExpr`].
///
/// Supports composable patterns such as:
/// - `"skills requiring <X> and failing under <Y>"`
/// - `"modules calling <X> without tests"`
/// - `"facts about <X> before t=<N>"`
/// - `"entities connected to <X> and <Y>"`
#[must_use]
pub fn compile_logic_form(query: &str, now: Timestamp) -> Option<LogicExpr> {
    let trimmed = query.trim().trim_end_matches(['?', '.', '!']);
    if trimmed.is_empty() {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();

    // Optional point-in-time temporal suffix (`before t=500`, `at t=250`).
    let mut temporal_override: Option<TemporalQuery> = None;
    let mut working = trimmed.to_string();
    for marker in ["before t=", "at t=", "t="] {
        if let Some(pos) = low.find(marker) {
            let rest = &low[pos + marker.len()..];
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(ts) = digits.parse::<u64>() {
                let target_t = if marker.starts_with("before") {
                    Timestamp(ts.saturating_sub(1))
                } else {
                    Timestamp(ts)
                };
                temporal_override = Some(TemporalQuery::PointInTime {
                    valid_at: target_t,
                    known_at: now,
                });
                working = trimmed[..pos].trim().to_string();
                break;
            }
        }
    }

    let w_low = working.to_ascii_lowercase();
    let kind_filter = detect_leading_kind(&w_low);

    // Split optional exclusion (`without ...` / `and not ...`).
    let (pos_part, neg_part) =
        if let Some((lhs, rhs)) = split_case_insensitive(&working, " without ") {
            (lhs, Some(rhs))
        } else if let Some((lhs, rhs)) = split_case_insensitive(&working, " and not ") {
            (lhs, Some(rhs))
        } else {
            (working.as_str(), None)
        };

    // Split positive conjunctions (` and `).
    let raw_clauses: Vec<&str> = split_all_case_insensitive(pos_part, " and ");
    let mut pos_exprs: Vec<LogicExpr> = Vec::new();
    let mut last_rel: Option<(Vec<EdgeKind>, TraverseDir)> = None;

    for raw_clause in raw_clauses {
        if let Some((edges, dir, target)) = parse_relational_clause(raw_clause) {
            last_rel = Some((edges.clone(), dir));
            pos_exprs.push(LogicExpr::Traverse {
                from: Box::new(LogicExpr::MatchEntity {
                    query: target,
                    min_similarity: 0.76,
                }),
                edge_kinds: edges,
                direction: dir,
                max_hops: 2,
            });
        } else if let Some((ref edges, dir)) = last_rel {
            // Elliptical second operand ("connected to X and Y" -> inherits prior relation!).
            let target = clean_target_phrase(raw_clause);
            if target.len() >= 2 {
                pos_exprs.push(LogicExpr::Traverse {
                    from: Box::new(LogicExpr::MatchEntity {
                        query: target,
                        min_similarity: 0.76,
                    }),
                    edge_kinds: edges.clone(),
                    direction: dir,
                    max_hops: 2,
                });
            }
        }
    }

    if pos_exprs.is_empty() {
        return None;
    }

    let mut expr = pos_exprs.remove(0);
    for next in pos_exprs {
        expr = LogicExpr::Intersect(Box::new(expr), Box::new(next));
    }

    if let Some(kind) = kind_filter {
        expr = LogicExpr::Intersect(Box::new(LogicExpr::ByKind(kind)), Box::new(expr));
    }

    if let Some(neg_raw) = neg_part {
        let neg_low = neg_raw.trim().to_ascii_lowercase();
        let neg_expr = if matches!(neg_low.as_str(), "tests" | "test" | "examples" | "usage") {
            LogicExpr::Traverse {
                from: Box::new(LogicExpr::ByTag("test-example".to_string())),
                edge_kinds: vec![EdgeKind::Demonstrates],
                direction: TraverseDir::Both,
                max_hops: 1,
            }
        } else if let Some((edges, dir, target)) = parse_relational_clause(neg_raw) {
            LogicExpr::Traverse {
                from: Box::new(LogicExpr::MatchEntity {
                    query: target,
                    min_similarity: 0.76,
                }),
                edge_kinds: edges,
                direction: dir,
                max_hops: 2,
            }
        } else {
            let target = clean_target_phrase(neg_raw);
            LogicExpr::Traverse {
                from: Box::new(LogicExpr::MatchEntity {
                    query: target,
                    min_similarity: 0.76,
                }),
                edge_kinds: Vec::new(),
                direction: TraverseDir::Both,
                max_hops: 1,
            }
        };
        expr = LogicExpr::Difference(Box::new(expr), Box::new(neg_expr));
    }

    if let Some(temporal) = temporal_override {
        expr = LogicExpr::TemporalSlice {
            inner: Box::new(expr),
            temporal,
        };
    }

    Some(expr)
}

/// `ROGRAG` Dual-Path Query Runner: attempts exact symbolic [`LogicExpr`] execution first
/// (`100%` relational set precision, zero hallucination), falling back automatically to
/// cached Hybrid `Graph+RAG` whenever symbolic bindings are empty.
pub fn run_rograg(
    wiki: &mut AgentWiki,
    query: &str,
    explicit_expr: Option<&LogicExpr>,
    agent_id: Option<&str>,
    project_scope: Option<&str>,
    token_budget: usize,
    now: Timestamp,
) -> LogicFormResult {
    let compiled = if explicit_expr.is_none() {
        compile_logic_form(query, now)
    } else {
        None
    };
    if let Some(expr) = explicit_expr.or(compiled.as_ref()) {
        let sym = execute_logic_form(&wiki.store, expr, agent_id, project_scope, now);
        if !sym.matched_nodes.is_empty() {
            return sym;
        }
    }

    // Dual-path fuzzy fallback via cached Hybrid Graph+RAG!
    let gr = run_graph_rag_cached(
        &wiki.store,
        &mut wiki.engine,
        query,
        now,
        &GraphRagConfig {
            mode: GraphRagMode::Auto,
            token_budget: token_budget.max(200),
            agent_id: agent_id.map(ToString::to_string),
            project_scope: project_scope.map(ToString::to_string),
            ..GraphRagConfig::default()
        },
    );
    let matched_nodes: Vec<NodeId> = gr.packed.entries.iter().map(|e| e.node_id).collect();
    LogicFormResult {
        matched_nodes,
        witness_edges: Vec::new(),
        trace: vec![format!(
            "ROGRAG dual fallback -> Hybrid Graph+RAG ({:?}, conf={:.2})",
            gr.mode_used, gr.confidence
        )],
        used_fuzzy_fallback: true,
        rendered: gr.rendered,
    }
}

struct EvalCtx<'a> {
    store: &'a HypergraphStore,
    agent_id: Option<&'a str>,
    project_scope: Option<&'a str>,
    temporal: TemporalQuery,
}

impl EvalCtx<'_> {
    fn is_visible(&self, nid: NodeId, allow_any_status: bool) -> bool {
        let Some(node) = self.store.node(nid) else {
            return false;
        };
        if !node.access.can_read(self.agent_id) {
            return false;
        }
        if let Some(proj) = self.project_scope
            && let Some(ref np) = node.project_scope
            && !np.eq_ignore_ascii_case("global")
            && !np.eq_ignore_ascii_case(proj)
        {
            return false;
        }
        let ref_t = self.temporal.reference_time();
        if matches!(self.temporal, TemporalQuery::Current(_)) && node.is_expired_at(ref_t) {
            return false;
        }
        if !node.temporal.matches(self.temporal) {
            return false;
        }
        if allow_any_status {
            true
        } else {
            match self.temporal {
                TemporalQuery::Current(_) => node.status == NodeStatus::Active,
                TemporalQuery::PointInTime { .. } => {
                    !matches!(node.status, NodeStatus::Disputed | NodeStatus::Archived)
                }
                TemporalQuery::AllHistory => true,
            }
        }
    }
}

fn eval_expr(
    ctx: &EvalCtx<'_>,
    expr: &LogicExpr,
    witnesses: &mut BTreeSet<EdgeId>,
    trace: &mut Vec<String>,
) -> BTreeSet<NodeId> {
    match expr {
        LogicExpr::MatchEntity {
            query,
            min_similarity,
        } => {
            let mut out = BTreeSet::new();
            let q_low = query.trim().to_ascii_lowercase();
            if q_low.is_empty() {
                return out;
            }
            let q_words: BTreeSet<&str> = q_low
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|w| w.len() >= 2)
                .collect();
            let ont_exp = ctx.store.ontology().expand_query_terms(&q_low);
            let mut q_forms = vec![q_low.clone()];
            q_forms.extend(ont_exp);

            for node in ctx.store.nodes() {
                if !ctx.is_visible(node.id, false) {
                    continue;
                }
                let t_low = node.title.to_ascii_lowercase();
                let mut best_sim = 0.0_f64;
                for form in &q_forms {
                    if t_low == *form || node.tags.iter().any(|tg| tg.eq_ignore_ascii_case(form)) {
                        best_sim = 1.0;
                        break;
                    }
                    // Strip common structural prefixes (`Module `, `Table `) when matching entity names.
                    let bare = t_low
                        .strip_prefix("module ")
                        .or_else(|| t_low.strip_prefix("table "))
                        .unwrap_or(&t_low);
                    if bare == *form {
                        best_sim = 1.0;
                        break;
                    }
                    let jw = jaro_winkler(bare, form);
                    best_sim = best_sim.max(jw);
                }
                if best_sim < *min_similarity && !q_words.is_empty() {
                    let node_words: BTreeSet<&str> = t_low
                        .split(|c: char| !c.is_alphanumeric() && c != '_')
                        .filter(|w| w.len() >= 2)
                        .collect();
                    let overlap =
                        q_words.intersection(&node_words).count() as f64 / q_words.len() as f64;
                    if overlap >= 0.85 {
                        best_sim = best_sim.max(overlap);
                    }
                }
                if best_sim >= *min_similarity {
                    out.insert(node.id);
                }
            }
            trace.push(format!("MatchEntity('{query}') -> {} nodes", out.len()));
            out
        }
        LogicExpr::ByKind(kind) => {
            let out: BTreeSet<NodeId> = ctx
                .store
                .nodes()
                .filter(|n| n.kind == *kind && ctx.is_visible(n.id, false))
                .map(|n| n.id)
                .collect();
            trace.push(format!("ByKind({}) -> {} nodes", kind.as_str(), out.len()));
            out
        }
        LogicExpr::ByTag(tag) => {
            let out: BTreeSet<NodeId> = ctx
                .store
                .nodes()
                .filter(|n| {
                    ctx.is_visible(n.id, false)
                        && n.tags.iter().any(|t| t.eq_ignore_ascii_case(tag))
                })
                .map(|n| n.id)
                .collect();
            trace.push(format!("ByTag('{tag}') -> {} nodes", out.len()));
            out
        }
        LogicExpr::ByFilter(flt) => {
            let out: BTreeSet<NodeId> = ctx
                .store
                .nodes()
                .filter(|n| ctx.is_visible(n.id, false) && flt.matches(n))
                .map(|n| n.id)
                .collect();
            trace.push(format!(
                "ByFilter({:016x}) -> {} nodes",
                flt.fingerprint(),
                out.len()
            ));
            out
        }
        LogicExpr::MatchMotif {
            pattern_dsl,
            target_var,
        } => {
            let mut out = BTreeSet::new();
            if let Ok(pat) = MotifPattern::parse_dsl(pattern_dsl) {
                let rep = find_motif_matches(ctx.store, &pat, 64);
                let var = target_var.trim_start_matches('?');
                for m in rep.matches {
                    if let Some(&nid) = m.bindings.get(var)
                        && ctx.is_visible(nid, false)
                    {
                        out.insert(nid);
                        for eid in m.witness_edges {
                            witnesses.insert(eid);
                        }
                    }
                }
            }
            trace.push(format!(
                "MatchMotif(?{target_var} in `{pattern_dsl}`) -> {} nodes",
                out.len()
            ));
            out
        }
        LogicExpr::FilterStatus(status) => {
            let out: BTreeSet<NodeId> = ctx
                .store
                .nodes()
                .filter(|n| n.status == *status && ctx.is_visible(n.id, true))
                .map(|n| n.id)
                .collect();
            trace.push(format!(
                "FilterStatus({}) -> {} nodes",
                status.as_str(),
                out.len()
            ));
            out
        }
        LogicExpr::Traverse {
            from,
            edge_kinds,
            direction,
            max_hops,
        } => {
            let seeds = eval_expr(ctx, from, witnesses, trace);
            let hops = (*max_hops).clamp(1, 4);
            let mut visited: BTreeSet<NodeId> = BTreeSet::new();
            let mut reached: BTreeSet<NodeId> = BTreeSet::new();
            let mut queue: VecDeque<(NodeId, usize)> = VecDeque::new();
            for &s in &seeds {
                visited.insert(s);
                queue.push_back((s, 0));
            }

            while let Some((curr, depth)) = queue.pop_front() {
                if depth >= hops {
                    continue;
                }
                for &eid in ctx.store.incident_edges(curr) {
                    let Some(edge) = ctx.store.edge(eid) else {
                        continue;
                    };
                    if !edge.temporal.matches(ctx.temporal) {
                        continue;
                    }
                    let kind_ok = if edge_kinds.is_empty() {
                        !matches!(edge.kind, EdgeKind::Contradicts | EdgeKind::Community)
                    } else {
                        edge_kinds.contains(&edge.kind)
                    };
                    if !kind_ok {
                        continue;
                    }
                    let curr_role = edge
                        .participants
                        .iter()
                        .find(|p| p.node == curr)
                        .map(|p| p.role);
                    for p in &edge.participants {
                        if p.node == curr || !ctx.is_visible(p.node, false) {
                            continue;
                        }
                        let dir_ok = match direction {
                            TraverseDir::Both => true,
                            TraverseDir::Outgoing => {
                                curr_role.is_some_and(is_source_role) && is_target_role(p.role)
                            }
                            TraverseDir::Incoming => {
                                curr_role.is_some_and(is_target_role) && is_source_role(p.role)
                            }
                        };
                        if dir_ok {
                            witnesses.insert(eid);
                            reached.insert(p.node);
                            if visited.insert(p.node) {
                                queue.push_back((p.node, depth + 1));
                            }
                        }
                    }
                }
            }
            trace.push(format!(
                "Traverse({direction:?}, hops={hops}, edges={}) -> {} nodes",
                edge_kinds.len(),
                reached.len()
            ));
            reached
        }
        LogicExpr::Intersect(a, b) => {
            let sa = eval_expr(ctx, a, witnesses, trace);
            let sb = eval_expr(ctx, b, witnesses, trace);
            let out: BTreeSet<NodeId> = sa.intersection(&sb).copied().collect();
            trace.push(format!(
                "Intersect({} & {}) -> {} nodes",
                sa.len(),
                sb.len(),
                out.len()
            ));
            out
        }
        LogicExpr::Union(a, b) => {
            let sa = eval_expr(ctx, a, witnesses, trace);
            let sb = eval_expr(ctx, b, witnesses, trace);
            let out: BTreeSet<NodeId> = sa.union(&sb).copied().collect();
            trace.push(format!(
                "Union({} | {}) -> {} nodes",
                sa.len(),
                sb.len(),
                out.len()
            ));
            out
        }
        LogicExpr::Difference(a, b) => {
            let sa = eval_expr(ctx, a, witnesses, trace);
            let sb = eval_expr(ctx, b, witnesses, trace);
            let out: BTreeSet<NodeId> = sa.difference(&sb).copied().collect();
            trace.push(format!(
                "Difference({} \\ {}) -> {} nodes",
                sa.len(),
                sb.len(),
                out.len()
            ));
            out
        }
        LogicExpr::TemporalSlice { inner, temporal } => {
            let sub_ctx = EvalCtx {
                store: ctx.store,
                agent_id: ctx.agent_id,
                project_scope: ctx.project_scope,
                temporal: *temporal,
            };
            let out = eval_expr(&sub_ctx, inner, witnesses, trace);
            trace.push(format!("TemporalSlice -> {} nodes", out.len()));
            out
        }
    }
}

const fn is_source_role(role: ParticipantRole) -> bool {
    matches!(
        role,
        ParticipantRole::Subject
            | ParticipantRole::Source
            | ParticipantRole::Procedure
            | ParticipantRole::Newer
            | ParticipantRole::Member
    )
}

const fn is_target_role(role: ParticipantRole) -> bool {
    matches!(
        role,
        ParticipantRole::Object
            | ParticipantRole::Precondition
            | ParticipantRole::Context
            | ParticipantRole::Output
            | ParticipantRole::Older
            | ParticipantRole::Member
    )
}

fn detect_leading_kind(low: &str) -> Option<NodeKind> {
    let first_words: Vec<&str> = low
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .take(3)
        .collect();
    for w in first_words {
        match w {
            "skill" | "skills" => return Some(NodeKind::Skill),
            "workflow" | "workflows" => return Some(NodeKind::Workflow),
            "fact" | "facts" | "claim" | "claims" => return Some(NodeKind::Fact),
            "module" | "modules" | "entity" | "entities" => return Some(NodeKind::Entity),
            "page" | "pages" | "doc" | "docs" => return Some(NodeKind::WikiPage),
            _ => {}
        }
    }
    None
}

fn parse_relational_clause(clause: &str) -> Option<(Vec<EdgeKind>, TraverseDir, String)> {
    const PATTERNS: &[(&str, &[EdgeKind], TraverseDir)] = &[
        (
            "failing under ",
            &[EdgeKind::SkillFailsUnder],
            TraverseDir::Incoming,
        ),
        (
            "fails under ",
            &[EdgeKind::SkillFailsUnder],
            TraverseDir::Incoming,
        ),
        (
            "fail under ",
            &[EdgeKind::SkillFailsUnder],
            TraverseDir::Incoming,
        ),
        (
            "requiring ",
            &[EdgeKind::SkillRequires],
            TraverseDir::Incoming,
        ),
        (
            "requires ",
            &[EdgeKind::SkillRequires],
            TraverseDir::Incoming,
        ),
        (
            "require ",
            &[EdgeKind::SkillRequires],
            TraverseDir::Incoming,
        ),
        ("calling ", &[EdgeKind::CodeCalls], TraverseDir::Incoming),
        ("calls ", &[EdgeKind::CodeCalls], TraverseDir::Incoming),
        ("call ", &[EdgeKind::CodeCalls], TraverseDir::Incoming),
        (
            "importing ",
            &[EdgeKind::CodeImports],
            TraverseDir::Incoming,
        ),
        ("imports ", &[EdgeKind::CodeImports], TraverseDir::Incoming),
        (
            "extending ",
            &[EdgeKind::CodeExtends],
            TraverseDir::Incoming,
        ),
        (
            "implementing ",
            &[EdgeKind::CodeExtends],
            TraverseDir::Incoming,
        ),
        (
            "referencing ",
            &[EdgeKind::SchemaReferences],
            TraverseDir::Incoming,
        ),
        (
            "drifting from ",
            &[EdgeKind::DocDriftsFrom],
            TraverseDir::Both,
        ),
        (
            "demonstrating ",
            &[EdgeKind::Demonstrates],
            TraverseDir::Incoming,
        ),
        ("connected to ", &[], TraverseDir::Both),
        ("related to ", &[], TraverseDir::Both),
        ("linked to ", &[], TraverseDir::Both),
        (
            "mentioning ",
            &[EdgeKind::MentionsEntity],
            TraverseDir::Incoming,
        ),
        ("about ", &[], TraverseDir::Both),
    ];

    let low = clause.to_ascii_lowercase();
    for &(pat, edges, dir) in PATTERNS {
        if let Some(pos) = low.find(pat) {
            let rhs = clean_target_phrase(&clause[pos + pat.len()..]);
            if rhs.len() >= 2 {
                return Some((edges.to_vec(), dir, rhs));
            }
        }
    }
    None
}

fn clean_target_phrase(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | '?' | '.' | ',' | ';'))
        .trim()
        .to_string()
}

fn split_case_insensitive<'a>(text: &'a str, needle: &str) -> Option<(&'a str, &'a str)> {
    let low = text.to_ascii_lowercase();
    let pos = low.find(needle)?;
    Some((&text[..pos], &text[pos + needle.len()..]))
}

fn split_all_case_insensitive<'a>(text: &'a str, needle: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut start = 0_usize;
    let low = text.to_ascii_lowercase();
    while let Some(rel) = low[start..].find(needle) {
        let idx = start + rel;
        let part = text[start..idx].trim();
        if !part.is_empty() {
            out.push(part);
        }
        start = idx + needle.len();
    }
    let rem = text[start..].trim();
    if !rem.is_empty() {
        out.push(rem);
    }
    out
}

fn render_logic_result(
    store: &HypergraphStore,
    matched: &[NodeId],
    witnesses: &[EdgeId],
    trace: &[String],
) -> String {
    let mut out = format!(
        "# ROGRAG Symbolic LogicForm Result ({} matches, {} witness edges)\n\n",
        matched.len(),
        witnesses.len()
    );
    out.push_str("## Execution Plan Trace\n");
    for step in trace {
        let _ = writeln!(out, "- {step}");
    }
    out.push_str("\n## Grounded Matches\n");
    if matched.is_empty() {
        out.push_str("- *(none)*\n");
    } else {
        for &nid in matched {
            if let Some(n) = store.node(nid) {
                let _ = writeln!(
                    out,
                    "- **{}** (`{}`, `{}`) — {}",
                    n.title,
                    n.id,
                    n.kind.as_str(),
                    n.content.digest
                );
            }
        }
    }
    if !witnesses.is_empty() {
        let mut by_kind: BTreeMap<&str, usize> = BTreeMap::new();
        for &eid in witnesses {
            if let Some(e) = store.edge(eid) {
                *by_kind.entry(e.kind.as_str()).or_insert(0) += 1;
            }
        }
        let summary: Vec<String> = by_kind
            .into_iter()
            .map(|(k, c)| format!("{k}={c}"))
            .collect();
        let _ = writeln!(out, "\n[Witness Edges: {}]", summary.join(", "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeDraft, Opinion, Participant};

    #[test]
    fn rograg_logic_form_executes_exact_intersect_difference_and_typed_traversals() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(200);

        let pg = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "PostgreSQL",
            "Primary relational database.",
            now,
        ));
        let pgbouncer = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "PgBouncer Transaction Pooling",
            "Transaction pooling disables session-level prepared statements.",
            now,
        ));
        let sk_both = store.insert_raw_node(NodeDraft::new(
            NodeKind::Skill,
            "Zero-Downtime PG Migration",
            "Runs online schema migration with advisory locks.",
            now,
        ));
        let sk_only_req = store.insert_raw_node(NodeDraft::new(
            NodeKind::Skill,
            "PG Backup Verify",
            "Verifies WAL archive integrity.",
            now,
        ));

        let _ = store.add_hyperedge(
            EdgeKind::SkillRequires,
            "requires_pg",
            vec![
                Participant::new(sk_both, ParticipantRole::Procedure),
                Participant::new(pg, ParticipantRole::Precondition),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(now),
        );
        let _ = store.add_hyperedge(
            EdgeKind::SkillRequires,
            "requires_pg",
            vec![
                Participant::new(sk_only_req, ParticipantRole::Procedure),
                Participant::new(pg, ParticipantRole::Precondition),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(now),
        );
        let _ = store.add_hyperedge(
            EdgeKind::SkillFailsUnder,
            "fails_under_pgbouncer",
            vec![
                Participant::new(sk_both, ParticipantRole::Procedure),
                Participant::new(pgbouncer, ParticipantRole::Context),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(now),
        );

        // 1. Intersect: "skills requiring PostgreSQL and failing under PgBouncer Transaction Pooling"
        let expr_and = compile_logic_form(
            "skills requiring PostgreSQL and failing under PgBouncer Transaction Pooling",
            now,
        )
        .expect("compiled AND logic form");
        let res_and = execute_logic_form(&store, &expr_and, None, None, now);
        assert_eq!(res_and.matched_nodes, vec![sk_both]);
        assert_ne!(res_and.witness_edges.len(), 0);

        // 2. Difference (`WITHOUT`): "skills requiring PostgreSQL without failing under PgBouncer Transaction Pooling"
        let expr_diff = compile_logic_form(
            "skills requiring PostgreSQL without failing under PgBouncer Transaction Pooling",
            now,
        )
        .expect("compiled WITHOUT logic form");
        let res_diff = execute_logic_form(&store, &expr_diff, None, None, now);
        assert_eq!(res_diff.matched_nodes, vec![sk_only_req]);
    }
}
