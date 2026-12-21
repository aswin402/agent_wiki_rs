//! Pure-`std` `VF2` Typed Subgraph Motif Isomorphism Matcher
//! (`petgraph::algo::isomorphism`-inspired, 0 external crates, `#![forbid(unsafe_code)]`).
//!
//! Matches arbitrary structural graph patterns across [`HypergraphStore`] with:
//! - Named pattern variables (`?svc`, `?db`, `?table`, `?skill`)
//! - Node predicates (`NodeKind`, required tag, title substring, minimum Subjective Logic trust,
//!   or full composable [`MetadataFilter`])
//! - Positive typed edge constraints (`-[CodeCalls]->`, `-[SchemaReferences]->`, undirected `<->`)
//! - **Negative (forbidden) edge constraints** (`-![CodeCalls]->`) for architectural anti-pattern
//!   and security-invariant auditing (e.g. *"find services calling DB without passing through Auth"*)
//! - Compact textual DSL parser (`(?a:entity) -[CodeCalls]-> (?b:entity) -![CodeCalls]-> (?c:entity[tag=auth])`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::model::{EdgeId, EdgeKind, Node, NodeId, NodeKind, NodeStatus, ParticipantRole};
use crate::retrieval::filter::MetadataFilter;

/// Predicate constraining a single node variable in a [`MotifPattern`].
#[derive(Debug, Clone, PartialEq)]
pub struct MotifNode {
    /// Variable name (e.g. `"svc"`, `"db"` — without leading `?`).
    pub var: String,
    /// Optional required [`NodeKind`].
    pub kind: Option<NodeKind>,
    /// Optional required tag (case-insensitive).
    pub tag: Option<String>,
    /// Optional case-insensitive title substring.
    pub title_contains: Option<String>,
    /// Optional minimum Subjective Logic projected probability.
    pub min_trust: Option<f64>,
    /// Optional full composable [`MetadataFilter`].
    pub filter: Option<MetadataFilter>,
}

impl MotifNode {
    /// Creates an unconstrained motif variable node.
    #[must_use]
    pub fn any(var: impl Into<String>) -> Self {
        Self {
            var: var.into(),
            kind: None,
            tag: None,
            title_contains: None,
            min_trust: None,
            filter: None,
        }
    }

    /// Constrains [`NodeKind`].
    #[must_use]
    pub const fn with_kind(mut self, kind: NodeKind) -> Self {
        self.kind = Some(kind);
        self
    }

    /// Constrains required tag.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tag = Some(tag.into());
        self
    }

    /// Constrains title substring.
    #[must_use]
    pub fn with_title_contains(mut self, needle: impl Into<String>) -> Self {
        self.title_contains = Some(needle.into());
        self
    }

    /// Constrains minimum projected belief.
    #[must_use]
    pub const fn with_min_trust(mut self, min_trust: f64) -> Self {
        self.min_trust = Some(min_trust);
        self
    }

    /// Evaluates whether `node` satisfies all semantic constraints of this pattern vertex.
    #[must_use]
    pub fn matches(&self, node: &Node) -> bool {
        if !matches!(node.status, NodeStatus::Active | NodeStatus::Disputed) {
            return false;
        }
        if let Some(k) = self.kind
            && node.kind != k
        {
            return false;
        }
        if let Some(ref req_tag) = self.tag {
            let low = req_tag.to_ascii_lowercase();
            if !node.tags.iter().any(|t| t.to_ascii_lowercase() == low) {
                return false;
            }
        }
        if let Some(ref needle) = self.title_contains
            && !node
                .title
                .to_ascii_lowercase()
                .contains(&needle.to_ascii_lowercase())
        {
            return false;
        }
        if let Some(mt) = self.min_trust
            && node.opinion.projected_probability() < mt
        {
            return false;
        }
        if let Some(ref flt) = self.filter
            && !flt.matches(node)
        {
            return false;
        }
        true
    }
}

/// Directed or undirected typed edge requirement between two pattern variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotifEdge {
    /// Source pattern variable name.
    pub from: String,
    /// Target pattern variable name.
    pub to: String,
    /// Optional required [`EdgeKind`] (`None` = any non-contradiction edge).
    pub edge_kind: Option<EdgeKind>,
    /// `true` for directed role-preserving edge (`->`), `false` for symmetric (`<->`).
    pub directed: bool,
    /// `true` for a **forbidden** (negative) edge constraint (`-![...]->`).
    pub negated: bool,
}

/// Complete subgraph isomorphism pattern specification.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MotifPattern {
    /// Pattern vertices.
    pub nodes: Vec<MotifNode>,
    /// Positive and negative edge constraints.
    pub edges: Vec<MotifEdge>,
}

impl MotifPattern {
    /// Parses a concise structural motif DSL string such as:
    /// `"(?svc:entity) -[CodeCalls]-> (?db:entity[tag=storage]) -[SchemaReferences]-> (?tbl:entity)"`
    ///
    /// Supported syntax:
    /// - Comma/semicolon separated chain clauses
    /// - Vertex specs: `(?var)`, `(?var:entity)`, `(?var:skill[tag=rust,title=wal,trust>=0.7])`
    /// - Edge connectors: `-[EdgeKind]->`, `-[*]->`, `-[EdgeKind]<->`, `-![EdgeKind]->` (forbidden edge)
    pub fn parse_dsl(input: &str) -> Result<Self> {
        let mut nodes_map: BTreeMap<String, MotifNode> = BTreeMap::new();
        let mut node_order: Vec<String> = Vec::new();
        let mut edges: Vec<MotifEdge> = Vec::new();

        for clause in input.split(';') {
            let trimmed = clause.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (clause_nodes, clause_edges) = parse_motif_chain(trimmed)?;
            for mn in clause_nodes {
                if let Some(existing) = nodes_map.get_mut(&mn.var) {
                    if mn.kind.is_some() {
                        existing.kind = mn.kind;
                    }
                    if mn.tag.is_some() {
                        existing.tag = mn.tag;
                    }
                    if mn.title_contains.is_some() {
                        existing.title_contains = mn.title_contains;
                    }
                    if mn.min_trust.is_some() {
                        existing.min_trust = mn.min_trust;
                    }
                } else {
                    node_order.push(mn.var.clone());
                    nodes_map.insert(mn.var.clone(), mn);
                }
            }
            edges.extend(clause_edges);
        }

        if node_order.is_empty() {
            return Err(WikiError::Parse(
                "motif DSL must specify at least one vertex (?var)".to_string(),
            ));
        }

        let nodes: Vec<MotifNode> = node_order
            .into_iter()
            .filter_map(|k| nodes_map.remove(&k))
            .collect();
        Ok(Self { nodes, edges })
    }
}

/// One grounded match of a [`MotifPattern`] inside [`HypergraphStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotifMatch {
    /// Deterministic mapping `pattern_var -> matched NodeId` (injective across distinct vars).
    pub bindings: BTreeMap<String, NodeId>,
    /// Witness hyperedge IDs justifying all positive edges in the match.
    pub witness_edges: Vec<EdgeId>,
}

/// Complete output of [`find_motif_matches`].
#[derive(Debug, Clone, Default)]
pub struct MotifSearchReport {
    /// Grounded matches up to `max_matches`.
    pub matches: Vec<MotifMatch>,
    /// Number of VF2 backtracking search states visited.
    pub states_visited: usize,
    /// Markdown summary.
    pub rendered: String,
}

#[derive(Debug, Clone)]
struct IndexedMotifEdge {
    u: usize,
    v: usize,
    kind: Option<EdgeKind>,
    directed: bool,
    negated: bool,
}

struct Vf2Ctx<'a> {
    pattern: &'a MotifPattern,
    order: &'a [usize],
    p_edges: &'a [IndexedMotifEdge],
    candidates: &'a [Vec<NodeId>],
    host_out_nbs: &'a BTreeMap<NodeId, BTreeSet<NodeId>>,
    host_in_nbs: &'a BTreeMap<NodeId, BTreeSet<NodeId>>,
    host_any_nbs: &'a BTreeMap<NodeId, BTreeSet<NodeId>>,
    find_witness: &'a dyn Fn(NodeId, NodeId, Option<EdgeKind>, bool) -> Option<EdgeId>,
    max_matches: usize,
    states_visited: usize,
    matches: Vec<MotifMatch>,
}

fn vf2_backtrack(
    depth: usize,
    assigned: &mut [Option<NodeId>],
    used_hosts: &mut BTreeSet<NodeId>,
    ctx: &mut Vf2Ctx<'_>,
) {
    if ctx.matches.len() >= ctx.max_matches {
        return;
    }
    ctx.states_visited += 1;

    if depth == ctx.order.len() {
        let mut witness_set: BTreeSet<EdgeId> = BTreeSet::new();
        for e in ctx.p_edges {
            let hu = assigned[e.u].expect("assigned");
            let hv = assigned[e.v].expect("assigned");
            if e.negated {
                if (ctx.find_witness)(hu, hv, e.kind, e.directed).is_some() {
                    return;
                }
            } else if let Some(eid) = (ctx.find_witness)(hu, hv, e.kind, e.directed) {
                witness_set.insert(eid);
            } else {
                return;
            }
        }
        let mut bindings = BTreeMap::new();
        for (i, pn) in ctx.pattern.nodes.iter().enumerate() {
            bindings.insert(pn.var.clone(), assigned[i].expect("assigned"));
        }
        ctx.matches.push(MotifMatch {
            bindings,
            witness_edges: witness_set.into_iter().collect(),
        });
        return;
    }

    let p_var = ctx.order[depth];

    let mut narrowed: Option<BTreeSet<NodeId>> = None;
    for e in ctx.p_edges {
        if e.negated {
            continue;
        }
        if e.u == p_var
            && let Some(hv) = assigned[e.v]
        {
            let nb_map = if e.directed {
                ctx.host_in_nbs
            } else {
                ctx.host_any_nbs
            };
            let nbs = nb_map.get(&hv).cloned().unwrap_or_default();
            narrowed = Some(match narrowed {
                Some(prev) => prev.intersection(&nbs).copied().collect(),
                None => nbs,
            });
        } else if e.v == p_var
            && let Some(hu) = assigned[e.u]
        {
            let nb_map = if e.directed {
                ctx.host_out_nbs
            } else {
                ctx.host_any_nbs
            };
            let nbs = nb_map.get(&hu).cloned().unwrap_or_default();
            narrowed = Some(match narrowed {
                Some(prev) => prev.intersection(&nbs).copied().collect(),
                None => nbs,
            });
        }
    }

    let cand_list = &ctx.candidates[p_var];
    let iter_cands: Vec<NodeId> = if let Some(nset) = narrowed {
        cand_list
            .iter()
            .copied()
            .filter(|id| nset.contains(id))
            .collect()
    } else {
        cand_list.clone()
    };

    for host_id in iter_cands {
        if used_hosts.contains(&host_id) {
            continue;
        }
        let mut feasible = true;
        for e in ctx.p_edges {
            let (other_host, is_fwd) = if e.u == p_var {
                if let Some(hv) = assigned[e.v] {
                    (hv, true)
                } else {
                    continue;
                }
            } else if e.v == p_var {
                if let Some(hu) = assigned[e.u] {
                    (hu, false)
                } else {
                    continue;
                }
            } else {
                continue;
            };
            let (a, b) = if is_fwd {
                (host_id, other_host)
            } else {
                (other_host, host_id)
            };
            let exists = (ctx.find_witness)(a, b, e.kind, e.directed).is_some();
            if e.negated && exists {
                feasible = false;
                break;
            }
            if !e.negated && !exists {
                feasible = false;
                break;
            }
        }
        if !feasible {
            continue;
        }

        assigned[p_var] = Some(host_id);
        used_hosts.insert(host_id);
        vf2_backtrack(depth + 1, assigned, used_hosts, ctx);
        used_hosts.remove(&host_id);
        assigned[p_var] = None;
        if ctx.matches.len() >= ctx.max_matches {
            return;
        }
    }
}

/// Runs deterministic **VF2** typed subgraph isomorphism search over `store` to find up to
/// `max_matches` injective bindings satisfying every positive and negative constraint in `pattern`.
#[must_use]
pub fn find_motif_matches(
    store: &HypergraphStore,
    pattern: &MotifPattern,
    max_matches: usize,
) -> MotifSearchReport {
    if pattern.nodes.is_empty() || max_matches == 0 {
        return MotifSearchReport {
            rendered: "# VF2 Motif Search\n\nEmpty motif pattern.\n".to_string(),
            ..MotifSearchReport::default()
        };
    }

    let p_count = pattern.nodes.len();
    let var_to_idx: BTreeMap<&str, usize> = pattern
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.var.as_str(), i))
        .collect();

    let mut p_edges: Vec<IndexedMotifEdge> = Vec::new();
    let mut pos_degree = vec![0_usize; p_count];
    for e in &pattern.edges {
        let (Some(&u), Some(&v)) = (
            var_to_idx.get(e.from.as_str()),
            var_to_idx.get(e.to.as_str()),
        ) else {
            return MotifSearchReport {
                rendered: format!(
                    "# VF2 Motif Search\n\nUnknown pattern variable in edge `{}` -> `{}`.\n",
                    e.from, e.to
                ),
                ..MotifSearchReport::default()
            };
        };
        if !e.negated {
            pos_degree[u] += 1;
            pos_degree[v] += 1;
        }
        p_edges.push(IndexedMotifEdge {
            u,
            v,
            kind: e.edge_kind,
            directed: e.directed,
            negated: e.negated,
        });
    }

    // Precompute candidate host nodes for every pattern vertex (VF2 semantic feasibility filter).
    let mut candidates: Vec<Vec<NodeId>> = vec![Vec::new(); p_count];
    for node in store.nodes() {
        for (i, pn) in pattern.nodes.iter().enumerate() {
            if pn.matches(node) {
                candidates[i].push(node.id);
            }
        }
    }
    for c in &mut candidates {
        c.sort();
    }
    if candidates.iter().any(Vec::is_empty) {
        return MotifSearchReport {
            rendered:
                "# VF2 Motif Search\n\n0 matches (a pattern vertex has 0 matching host nodes).\n"
                    .to_string(),
            ..MotifSearchReport::default()
        };
    }

    // Build fast typed adjacency index on host store.
    let mut host_dir: BTreeMap<(NodeId, NodeId), Vec<(EdgeKind, EdgeId)>> = BTreeMap::new();
    let mut host_undir: BTreeMap<(NodeId, NodeId), Vec<(EdgeKind, EdgeId)>> = BTreeMap::new();
    let mut host_out_nbs: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    let mut host_in_nbs: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    let mut host_any_nbs: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();

    for edge in store.edges() {
        if matches!(edge.kind, EdgeKind::Contradicts) {
            continue;
        }
        let mut srcs = Vec::new();
        let mut dsts = Vec::new();
        let mut all_p = Vec::new();
        for p in &edge.participants {
            all_p.push(p.node);
            match p.role {
                ParticipantRole::Subject
                | ParticipantRole::Source
                | ParticipantRole::Procedure
                | ParticipantRole::Newer => srcs.push(p.node),
                ParticipantRole::Object
                | ParticipantRole::Precondition
                | ParticipantRole::Context
                | ParticipantRole::Output
                | ParticipantRole::Older => dsts.push(p.node),
                ParticipantRole::Member => {}
            }
        }
        if !srcs.is_empty() && !dsts.is_empty() {
            for &s in &srcs {
                for &t in &dsts {
                    if s == t {
                        continue;
                    }
                    host_dir
                        .entry((s, t))
                        .or_default()
                        .push((edge.kind, edge.id));
                    host_out_nbs.entry(s).or_default().insert(t);
                    host_in_nbs.entry(t).or_default().insert(s);
                }
            }
        }
        if all_p.len() <= 24 {
            for i in 0..all_p.len() {
                for j in (i + 1)..all_p.len() {
                    let a = all_p[i];
                    let b = all_p[j];
                    if a == b {
                        continue;
                    }
                    host_undir
                        .entry((a, b))
                        .or_default()
                        .push((edge.kind, edge.id));
                    host_undir
                        .entry((b, a))
                        .or_default()
                        .push((edge.kind, edge.id));
                    host_any_nbs.entry(a).or_default().insert(b);
                    host_any_nbs.entry(b).or_default().insert(a);
                }
            }
        }
    }

    // Order pattern vertices for VF2 branching: fewest candidates first, then highest positive degree,
    // prioritizing vertices connected to already-ordered vertices (connected search order!).
    let mut order: Vec<usize> = Vec::with_capacity(p_count);
    let mut placed: BTreeSet<usize> = BTreeSet::new();
    while order.len() < p_count {
        let next_v = (0..p_count)
            .filter(|i| !placed.contains(i))
            .min_by(|&a, &b| {
                let conn_a = p_edges.iter().any(|e| {
                    !e.negated
                        && ((e.u == a && placed.contains(&e.v))
                            || (e.v == a && placed.contains(&e.u)))
                });
                let conn_b = p_edges.iter().any(|e| {
                    !e.negated
                        && ((e.u == b && placed.contains(&e.v))
                            || (e.v == b && placed.contains(&e.u)))
                });
                conn_b
                    .cmp(&conn_a)
                    .then_with(|| candidates[a].len().cmp(&candidates[b].len()))
                    .then_with(|| pos_degree[b].cmp(&pos_degree[a]))
                    .then_with(|| a.cmp(&b))
            })
            .expect("unplaced vertex exists");
        placed.insert(next_v);
        order.push(next_v);
    }

    let find_witness =
        |a: NodeId, b: NodeId, kind: Option<EdgeKind>, directed: bool| -> Option<EdgeId> {
            let map = if directed { &host_dir } else { &host_undir };
            let list = map.get(&(a, b))?;
            match kind {
                Some(req) => list.iter().find(|(k, _)| *k == req).map(|(_, id)| *id),
                None => list.first().map(|(_, id)| *id),
            }
        };

    let mut ctx = Vf2Ctx {
        pattern,
        order: &order,
        p_edges: &p_edges,
        candidates: &candidates,
        host_out_nbs: &host_out_nbs,
        host_in_nbs: &host_in_nbs,
        host_any_nbs: &host_any_nbs,
        find_witness: &find_witness,
        max_matches,
        states_visited: 0,
        matches: Vec::new(),
    };
    let mut assigned = vec![None; p_count];
    let mut used_hosts = BTreeSet::new();
    vf2_backtrack(0, &mut assigned, &mut used_hosts, &mut ctx);

    let mut md = String::from("# VF2 Typed Subgraph Motif Matches\n\n");
    let _ = writeln!(
        md,
        "- **Matches Found:** {} (cap={max_matches}) | **VF2 States Visited:** {}\n",
        ctx.matches.len(),
        ctx.states_visited
    );
    for (idx, m) in ctx.matches.iter().enumerate() {
        let parts: Vec<String> = m
            .bindings
            .iter()
            .map(|(var, nid)| {
                let title = store
                    .node(*nid)
                    .map_or_else(|| nid.to_string(), |n| n.title.clone());
                format!("`?{var}`=**{title}** (`{nid}`)")
            })
            .collect();
        let _ = writeln!(
            md,
            "{}. {} *(witnesses: {})*",
            idx + 1,
            parts.join(" | "),
            m.witness_edges.len()
        );
    }

    MotifSearchReport {
        matches: ctx.matches,
        states_visited: ctx.states_visited,
        rendered: md,
    }
}

// =============================================================================
// Compact Motif DSL Parser
// =============================================================================

fn parse_motif_chain(clause: &str) -> Result<(Vec<MotifNode>, Vec<MotifEdge>)> {
    let mut nodes: Vec<MotifNode> = Vec::new();
    let mut edges: Vec<MotifEdge> = Vec::new();
    let mut rest = clause.trim();

    let (first, after_first) = parse_vertex_token(rest)?;
    let mut prev_var = first.var.clone();
    nodes.push(first);
    rest = after_first.trim_start();

    while !rest.is_empty() {
        let (edge_kind, directed, negated, after_edge) = parse_edge_token(rest)?;
        let (next_node, after_next) = parse_vertex_token(after_edge.trim_start())?;
        edges.push(MotifEdge {
            from: std::mem::replace(&mut prev_var, next_node.var.clone()),
            to: next_node.var.clone(),
            edge_kind,
            directed,
            negated,
        });
        nodes.push(next_node);
        rest = after_next.trim_start();
    }
    Ok((nodes, edges))
}

fn parse_vertex_token(s: &str) -> Result<(MotifNode, &str)> {
    let s = s.trim_start();
    if !s.starts_with('(') {
        return Err(WikiError::Parse(format!(
            "expected '(' starting motif vertex near `{s}`"
        )));
    }
    let Some(close) = s.find(')') else {
        return Err(WikiError::Parse(format!(
            "unclosed '(' in motif vertex near `{s}`"
        )));
    };
    let inner = s[1..close].trim();
    let rest = &s[close + 1..];

    // Optional bracket predicate `[tag=...,title=...,trust>=0.7]`
    let (head, bracket_opt) = if let Some(lb) = inner.find('[') {
        let Some(rb) = inner.rfind(']') else {
            return Err(WikiError::Parse(format!(
                "unclosed '[' in motif vertex `{inner}`"
            )));
        };
        (&inner[..lb], Some(&inner[lb + 1..rb]))
    } else {
        (inner, None)
    };

    let (raw_var, kind_opt) = if let Some((v, k)) = head.split_once(':') {
        (v.trim(), Some(k.trim()))
    } else {
        (head.trim(), None)
    };
    let var = raw_var.strip_prefix('?').unwrap_or(raw_var).trim();
    if var.is_empty() {
        return Err(WikiError::Parse(
            "empty motif variable name in vertex".to_string(),
        ));
    }

    let mut mn = MotifNode::any(var);
    if let Some(kstr) = kind_opt
        && !kstr.is_empty()
        && kstr != "*"
    {
        mn.kind = Some(parse_motif_node_kind(kstr)?);
    }

    if let Some(preds) = bracket_opt {
        for pred in preds.split(',') {
            let p = pred.trim();
            if p.is_empty() {
                continue;
            }
            if let Some(val) = p.strip_prefix("trust>=") {
                let num = val
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| WikiError::Parse(format!("invalid trust number `{val}`")))?;
                mn.min_trust = Some(num);
            } else if let Some((k, v)) = p.split_once('=') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim().trim_matches('"').trim_matches('\'');
                match key.as_str() {
                    "tag" => mn.tag = Some(val.to_string()),
                    "title" => mn.title_contains = Some(val.to_string()),
                    _ => {}
                }
            }
        }
    }

    Ok((mn, rest))
}

fn parse_edge_token(s: &str) -> Result<(Option<EdgeKind>, bool, bool, &str)> {
    let s = s.trim_start();
    let (negated, after_prefix) = if let Some(r) = s.strip_prefix("-![") {
        (true, r)
    } else if let Some(r) = s.strip_prefix("-[") {
        (false, r)
    } else {
        return Err(WikiError::Parse(format!(
            "expected '-[EdgeKind]->' or '-![EdgeKind]->' near `{s}`"
        )));
    };
    let Some(rb) = after_prefix.find(']') else {
        return Err(WikiError::Parse(format!(
            "unclosed ']' in motif edge near `{s}`"
        )));
    };
    let kind_raw = after_prefix[..rb].trim();
    let tail = &after_prefix[rb + 1..];
    let (directed, rest) = if let Some(r) = tail.strip_prefix("->") {
        (true, r)
    } else if let Some(r) = tail.strip_prefix("<->") {
        (false, r)
    } else if let Some(r) = tail.strip_prefix('-') {
        (false, r)
    } else {
        return Err(WikiError::Parse(format!(
            "expected '->' or '<->' after ']' near `{tail}`"
        )));
    };
    let kind = if kind_raw.is_empty() || kind_raw == "*" {
        None
    } else {
        Some(parse_motif_edge_kind(kind_raw)?)
    };
    Ok((kind, directed, negated, rest))
}

fn parse_motif_node_kind(s: &str) -> Result<NodeKind> {
    match s.to_ascii_lowercase().as_str() {
        "rawsource" | "raw_source" | "raw" => Ok(NodeKind::RawSource),
        "wikipage" | "wiki_page" | "wiki" => Ok(NodeKind::WikiPage),
        "entity" | "code" => Ok(NodeKind::Entity),
        "fact" => Ok(NodeKind::Fact),
        "skill" => Ok(NodeKind::Skill),
        "workflow" => Ok(NodeKind::Workflow),
        "episode" => Ok(NodeKind::Episode),
        _ => Err(WikiError::Parse(format!("unknown motif NodeKind `{s}`"))),
    }
}

fn parse_motif_edge_kind(s: &str) -> Result<EdgeKind> {
    match s.to_ascii_lowercase().replace('_', "").as_str() {
        "codecalls" | "calls" => Ok(EdgeKind::CodeCalls),
        "codeimports" | "imports" => Ok(EdgeKind::CodeImports),
        "codedefines" | "defines" => Ok(EdgeKind::CodeDefines),
        "codeextends" | "extends" => Ok(EdgeKind::CodeExtends),
        "schemareferences" | "schema" => Ok(EdgeKind::SchemaReferences),
        "skillrequires" | "requires" => Ok(EdgeKind::SkillRequires),
        "skillfailsunder" | "failsunder" => Ok(EdgeKind::SkillFailsUnder),
        "demonstrates" => Ok(EdgeKind::Demonstrates),
        "docdriftsfrom" | "drifts" => Ok(EdgeKind::DocDriftsFrom),
        "mentionsentity" | "mentions" => Ok(EdgeKind::MentionsEntity),
        "containspassage" => Ok(EdgeKind::ContainsPassage),
        "nextpassage" => Ok(EdgeKind::NextPassage),
        "supports" => Ok(EdgeKind::Supports),
        "supersedes" => Ok(EdgeKind::Supersedes),
        "relates" | "relatedto" | "factrelation" => Ok(EdgeKind::FactRelation),
        "wikilink" => Ok(EdgeKind::WikiLink),
        "skillappliesto" | "appliesto" => Ok(EdgeKind::SkillAppliesTo),
        "evidence" => Ok(EdgeKind::Evidence),
        _ => Err(WikiError::Parse(format!("unknown motif EdgeKind `{s}`"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeDraft, Opinion, Participant, SourceTrust, Timestamp};

    #[test]
    fn vf2_motif_matcher_finds_typed_chains_and_enforces_forbidden_edge_invariants() {
        let mut store = HypergraphStore::default();
        let now = Timestamp(100);
        let op = Opinion::from_evidence(8.0, 0.0, 0.5);

        let safe_api = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "PaymentsApi", "Safe endpoint", now)
                .with_trust(SourceTrust::VerifiedTest, 0.9)
                .with_tags(vec!["api".to_string()]),
        );
        let unsafe_api = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "AdminDebugApi", "Unchecked endpoint", now)
                .with_trust(SourceTrust::VerifiedTest, 0.9)
                .with_tags(vec!["api".to_string()]),
        );
        let auth = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "JwtAuthGuard", "Auth check", now)
                .with_trust(SourceTrust::VerifiedTest, 0.9)
                .with_tags(vec!["auth".to_string()]),
        );
        let db = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "SqlStore", "Database pool", now)
                .with_trust(SourceTrust::VerifiedTest, 0.9)
                .with_tags(vec!["db".to_string()]),
        );
        let tbl = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "users_table", "Users SQL table", now)
                .with_trust(SourceTrust::VerifiedTest, 0.9),
        );

        let wire = |s: &mut HypergraphStore, u: NodeId, v: NodeId, kind: EdgeKind| {
            let _ = s.add_hyperedge(
                kind,
                kind.as_str(),
                vec![
                    Participant::new(u, ParticipantRole::Subject),
                    Participant::new(v, ParticipantRole::Object),
                ],
                1.0,
                op,
                BiTemporal::new(now, now),
            );
        };
        wire(&mut store, safe_api, auth, EdgeKind::CodeCalls);
        wire(&mut store, safe_api, db, EdgeKind::CodeCalls);
        wire(&mut store, unsafe_api, db, EdgeKind::CodeCalls);
        wire(&mut store, db, tbl, EdgeKind::SchemaReferences);

        // Find EVERY API calling DB -> SQL Table that DOES NOT call an Auth node!
        let pat = MotifPattern::parse_dsl(
            "(?api:entity[tag=api]) -[CodeCalls]-> (?db:entity[tag=db]) -[SchemaReferences]-> (?tbl:entity); (?api) -![CodeCalls]-> (?auth:entity[tag=auth])",
        )
        .expect("parse motif DSL");

        let report = find_motif_matches(&store, &pat, 10);
        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].bindings["api"], unsafe_api);
        assert_eq!(report.matches[0].bindings["db"], db);
        assert_eq!(report.matches[0].bindings["tbl"], tbl);
        assert_eq!(report.matches[0].bindings["auth"], auth);
        assert_eq!(report.matches[0].witness_edges.len(), 2);
    }
}
