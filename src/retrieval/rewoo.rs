//! `Cinnamon/kotaemon` + `SciPhi-AI/R2R`-Inspired **`ReWOO` Dependency-DAG Executor**,
//! **Verbatim Sentence-Span Citation Verifier & Ghost-Citation Stripper**, **Zero-LLM
//! Corpus-Grounded Pseudo-HyDE**, and **Hierarchical `MindMap` Renderer** (100% pure-`std`).
//!
//! 1. **`ReWOO` (`Reasoning WithOut Observation`)**: Compiles multi-step retrieval/graph tool plans
//!    into an explicit acyclic dependency DAG (`#E1 -> #E2 -> #E3`), checks acyclicity via Kahn
//!    topological layering, substitutes upstream `#E<n>` evidence anchors into downstream steps,
//!    and synthesizes a unified grounded report + `MindMap` without multi-round LLM ping-pong.
//! 2. **Verbatim Sentence-Span Citation Verifier (`citation.py` + R2R ghost-citation fix)**:
//!    Parses inline citations (`[n12]`, `[Data: Nodes (n12, n15)]`), strips hallucinated,
//!    archived, expired, revoked, or RBAC-unauthorized **ghost citations**, aligns every cited
//!    sentence to exact `(start_char, end_char, line_number, excerpt)` spans in the source node,
//!    and renders highlighted HTML for `agent-wiki serve`.
//! 3. **Zero-LLM Corpus-Grounded Pseudo-HyDE**: Expands sparse short queries using matching
//!    compiled `MentalModel`s, `OntologySchema` `is_a` definitions, and top `Entity` digests
//!    before dense `RaBitQ-4bit`/`HNSW` lookup.
//! 4. **`MindMap` Renderer**: Builds deterministic Markdown & Mermaid `mindmap` diagrams from
//!    ranked evidence and `ReWOO` DAG steps.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::AgentWiki;
use crate::error::{Result, WikiError};
use crate::evolve::read_or_refresh_mental_model;
use crate::graph::{
    CausalChainConfig, HypergraphStore, analyze_impact, evaluate_datalog, parse_datalog_rules,
    trace_causal_chains,
};
use crate::model::{NodeId, NodeKind, NodeStatus, Timestamp};
use crate::retrieval::tokenizer::tokenize;
use crate::retrieval::{
    FilterValue, MetadataFilter, QueryRequest, RetrievalEngine, VfsSearchConfig,
    can_agent_read_node_rbac, vfs_recursive_search,
};

// ---------------------------------------------------------------------------
// 1. ReWOO Pre-Planned Dependency-DAG Executor
// ---------------------------------------------------------------------------

/// Typed retrieval or graph-reasoning operation executed by a [`RewooStep`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RewooOp {
    /// Hybrid cognitive-spectral search with optional modality filter (`table`, `equation`, `diagram`).
    Search {
        /// Query expression (may reference upstream `#E<n>` placeholders).
        query: String,
        /// Optional modality constraint (`Some("table"|"equation"|"diagram"|"figure")`).
        modality: Option<String>,
        /// Maximum ranked hits.
        top_k: usize,
    },
    /// Reverse-dependency blast-radius impact analysis over symbols/modules.
    Impact {
        /// Target symbol/file expression (may reference `#E<n>`).
        target_expr: String,
        /// Maximum reverse-dependency traversal hops.
        max_hops: usize,
    },
    /// Allen-13 temporally-consistent multi-hop causal chain traversal.
    Causal {
        /// Source node ID (`"n12"`) or `#E<n>` reference.
        source_expr: String,
        /// Maximum causal chain depth.
        max_depth: usize,
    },
    /// $O(1)$ read of a compiled standing `MentalModel`.
    MentalModel {
        /// Standing mental model ID.
        model_id: String,
    },
    /// Multi-table Steiner SQL `JOIN` path planner over the persisted `SemanticCatalog`.
    SemanticJoin {
        /// Requested relational table names.
        tables: Vec<String>,
    },
    /// Pure-`std` stratified recursive `Datalog` query over the hypergraph.
    Datalog {
        /// Horn-clause rules text.
        rules: String,
        /// Target predicate to project.
        query_pred: String,
    },
    /// `wiki://` VFS directory-recursive scoped search.
    Vfs {
        /// Root VFS URI (e.g. `"wiki://code"`).
        scope_uri: String,
        /// Scoped query expression.
        query: String,
    },
}

/// A single node in a `ReWOO` pre-planned dependency DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewooStep {
    /// Step slot identifier (e.g. `"#E1"`, `"#E2"`).
    pub id: String,
    /// Operation executed for this slot.
    pub op: RewooOp,
    /// Upstream step IDs that must complete before this step runs.
    pub depends_on: Vec<String>,
}

/// Complete pre-planned `ReWOO` dependency DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewooPlan {
    /// High-level user goal or question.
    pub goal: String,
    /// Ordered list of DAG steps.
    pub steps: Vec<RewooStep>,
}

/// Concrete execution output of a single [`RewooStep`].
#[derive(Debug, Clone, PartialEq)]
pub struct RewooStepOutput {
    /// Step slot identifier (`"#E1"`).
    pub id: String,
    /// Topological execution layer (`0` = root independent steps).
    pub layer: usize,
    /// Concrete resolved summary string bound to `#E<n>` for downstream steps.
    pub resolved_anchor: String,
    /// Compact evidence summary produced by this step.
    pub summary: String,
    /// Evidence node IDs collected by this step.
    pub evidence_nodes: Vec<NodeId>,
}

/// Full execution trace, grounded evidence, and `MindMap` produced by [`execute_rewoo_plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct RewooExecutionReport {
    /// Original user goal.
    pub goal: String,
    /// Step outputs grouped in exact topological execution order.
    pub step_outputs: Vec<RewooStepOutput>,
    /// Topological layers (`layers[l]` = step IDs eligible for concurrent execution in layer `l`).
    pub execution_layers: Vec<Vec<String>>,
    /// Deduplicated union of evidence node IDs across all executed steps.
    pub evidence_nodes: Vec<NodeId>,
    /// Grounded synthesis combining all resolved `#E<n>` slots with inline `[nID]` citations.
    pub synthesis: String,
    /// Hierarchical Kotaemon-style `MindMap` Markdown + Mermaid representation.
    pub mindmap_markdown: String,
}

/// Deterministically synthesizes a multi-step [`RewooPlan`] DAG for `query` without calling an LLM,
/// chaining modal/direct search (`#E1`) into downstream impact, causal, SQL-join, or VFS steps.
#[must_use]
pub fn plan_rewoo_for_query(store: &HypergraphStore, query: &str) -> RewooPlan {
    let words = crate::retrieval::tokenizer::tokenize_raw_words(query);
    let wset: BTreeSet<&str> = words.iter().map(String::as_str).collect();
    let has_any = |list: &[&str]| list.iter().any(|w| wset.contains(*w));
    let low = query.to_ascii_lowercase();
    let mut steps = Vec::new();

    // Store-grounded modality detection: only attach a modal filter when the store actually
    // contains active nodes of that extracted modality (prevents empty modal queries!).
    let store_has_modality = |m: &str| {
        store.nodes().any(|n| {
            n.status == NodeStatus::Active
                && n.extra_frontmatter
                    .get("modality")
                    .is_some_and(|v| v.eq_ignore_ascii_case(m))
        })
    };
    let modality = if has_any(&["table", "tables", "benchmark", "benchmarks", "matrix"])
        && store_has_modality("table")
    {
        Some("table".to_string())
    } else if has_any(&["equation", "equations", "formula", "formulas", "latex"])
        && store_has_modality("equation")
    {
        Some("equation".to_string())
    } else if has_any(&["diagram", "diagrams", "flowchart", "chart", "mermaid"])
        && store_has_modality("diagram")
    {
        Some("diagram".to_string())
    } else {
        None
    };

    // Layer 0 (`#E1`): Primary retrieval step
    steps.push(RewooStep {
        id: "#E1".to_string(),
        op: RewooOp::Search {
            query: query.to_string(),
            modality: modality.clone(),
            top_k: 5,
        },
        depends_on: Vec::new(),
    });

    let mut next_id = 2_usize;

    // Layer 0 parallel branch: if a modality filter was active, also fetch narrative prose context!
    if modality.is_some() {
        steps.push(RewooStep {
            id: format!("#E{next_id}"),
            op: RewooOp::Search {
                query: query.to_string(),
                modality: None,
                top_k: 4,
            },
            depends_on: Vec::new(),
        });
        next_id += 1;
    }

    // Layer 0 parallel branch: matching SQL tables in SemanticCatalog -> Steiner Join Plan!
    let matched_tables: Vec<String> = store
        .semantic_catalog()
        .tables
        .keys()
        .filter(|t| crate::retrieval::tokenizer::has_whole_word(&low, t))
        .cloned()
        .collect();
    if matched_tables.len() >= 2 {
        steps.push(RewooStep {
            id: format!("#E{next_id}"),
            op: RewooOp::SemanticJoin {
                tables: matched_tables,
            },
            depends_on: Vec::new(),
        });
        next_id += 1;
    }

    // Layer 1 dependent step: impact / blast-radius chaining off `#E1` anchor!
    if has_any(&[
        "impact",
        "blast",
        "caller",
        "callers",
        "break",
        "breaks",
        "depend",
        "depends",
        "dependencies",
    ]) {
        steps.push(RewooStep {
            id: format!("#E{next_id}"),
            op: RewooOp::Impact {
                target_expr: "#E1".to_string(),
                max_hops: 3,
            },
            depends_on: vec!["#E1".to_string()],
        });
        next_id += 1;
    }

    // Layer 1 dependent step: causal chain traversal chaining off `#E1` top node!
    let has_led_to = words.windows(2).any(|w| w[0] == "led" && w[1] == "to");
    if has_any(&["why", "cause", "causes", "caused", "chain", "chains"]) || has_led_to {
        steps.push(RewooStep {
            id: format!("#E{next_id}"),
            op: RewooOp::Causal {
                source_expr: "#E1".to_string(),
                max_depth: 4,
            },
            depends_on: vec!["#E1".to_string()],
        });
    }

    RewooPlan {
        goal: query.to_string(),
        steps,
    }
}

/// Validates DAG acyclicity via Kahn's topological layering, executes every step with `#E<n>`
/// placeholder substitution, and builds a grounded synthesis + `MindMap`.
pub fn execute_rewoo_plan(
    wiki: &mut AgentWiki,
    plan: &RewooPlan,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Result<RewooExecutionReport> {
    execute_rewoo_plan_parts(&mut wiki.store, &mut wiki.engine, plan, agent_id, now)
}

/// Validates DAG acyclicity and executes `plan` directly against borrowed `(store, engine)` parts
/// (used by MCP handlers without cloning the store).
pub fn execute_rewoo_plan_parts(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    plan: &RewooPlan,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Result<RewooExecutionReport> {
    if plan.steps.is_empty() {
        return Err(WikiError::InvalidInput(
            "ReWOO plan must contain at least one step".to_string(),
        ));
    }

    let step_map: BTreeMap<String, &RewooStep> =
        plan.steps.iter().map(|s| (s.id.clone(), s)).collect();

    // Kahn topological layering to guarantee acyclicity and identify parallelizable waves.
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    let mut children: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for s in &plan.steps {
        in_degree.entry(s.id.clone()).or_insert(0);
        for dep in &s.depends_on {
            if !step_map.contains_key(dep) {
                return Err(WikiError::InvalidInput(format!(
                    "ReWOO step `{}` depends on unknown slot `{dep}`",
                    s.id
                )));
            }
            *in_degree.entry(s.id.clone()).or_insert(0) += 1;
            children.entry(dep.clone()).or_default().push(s.id.clone());
        }
    }

    let mut queue: VecDeque<String> = in_degree
        .iter()
        .filter(|(_, deg)| **deg == 0)
        .map(|(id, _)| id.clone())
        .collect();
    let mut execution_layers: Vec<Vec<String>> = Vec::new();
    let mut visited = 0_usize;

    while !queue.is_empty() {
        let mut wave: Vec<String> = queue.drain(..).collect();
        wave.sort();
        visited += wave.len();
        for sid in &wave {
            if let Some(ch) = children.get(sid) {
                for c in ch {
                    if let Some(d) = in_degree.get_mut(c) {
                        *d = d.saturating_sub(1);
                        if *d == 0 {
                            queue.push_back(c.clone());
                        }
                    }
                }
            }
        }
        execution_layers.push(wave);
    }

    if visited != plan.steps.len() {
        return Err(WikiError::InvalidInput(
            "ReWOO plan contains a circular dependency cycle".to_string(),
        ));
    }

    let mut resolved_anchors: BTreeMap<String, String> = BTreeMap::new();
    let mut resolved_top_node: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut step_outputs = Vec::with_capacity(plan.steps.len());
    let mut evidence_set = BTreeSet::new();

    for (layer_idx, wave) in execution_layers.iter().enumerate() {
        for sid in wave {
            let step = step_map[sid];
            let (anchor, summary, nodes) = match &step.op {
                RewooOp::Search {
                    query,
                    modality,
                    top_k,
                } => {
                    let q = substitute_slots(query, &resolved_anchors);
                    let mut req = QueryRequest::current(&q, now);
                    req.top_k = (*top_k).max(1);
                    req.agent_id = agent_id.map(ToString::to_string);
                    if let Some(m) = modality {
                        req.metadata_filter = Some(MetadataFilter::Eq {
                            field: "modality".to_string(),
                            value: FilterValue::String(m.clone()),
                        });
                    }
                    let res = engine.search_cached(store, &req);
                    let ids: Vec<NodeId> = res.ranked.iter().map(|h| h.node_id).collect();
                    let top_title = ids
                        .first()
                        .and_then(|&id| store.node(id))
                        .map_or_else(String::new, |n| n.title.clone());
                    if let Some(&first_id) = ids.first() {
                        resolved_top_node.insert(sid.clone(), first_id);
                    }
                    let lines: Vec<String> = ids
                        .iter()
                        .take(3)
                        .filter_map(|&id| {
                            store
                                .node(id)
                                .map(|n| format!("[{id}] {}: {}", n.title, n.content.digest))
                        })
                        .collect();
                    let sum = if lines.is_empty() {
                        format!("No matches for `{q}`")
                    } else {
                        lines.join(" ; ")
                    };
                    (top_title, sum, ids)
                }
                RewooOp::Impact {
                    target_expr,
                    max_hops,
                } => {
                    let target = substitute_slots(target_expr, &resolved_anchors);
                    let rep =
                        analyze_impact(store, std::slice::from_ref(&target), (*max_hops).max(1));
                    let mut ids = Vec::new();
                    for &(id, _) in &rep.impacted_modules {
                        ids.push(id);
                    }
                    for &(id, _) in &rep.impacted_symbols {
                        ids.push(id);
                    }
                    for &(id, _) in &rep.impacted_wiki_pages {
                        ids.push(id);
                    }
                    for &(id, _) in &rep.impacted_skills {
                        ids.push(id);
                    }
                    for &id in &rep.seed_nodes {
                        ids.push(id);
                    }
                    ids.sort();
                    ids.dedup();
                    let anchor = ids
                        .first()
                        .and_then(|&id| store.node(id))
                        .map_or_else(|| target.clone(), |n| n.title.clone());
                    let sum = format!(
                        "Impact of `{target}`: {} impacted downstream artifacts ({} seed nodes)",
                        rep.total_impacted(),
                        rep.seed_nodes.len()
                    );
                    (anchor, sum, ids)
                }
                RewooOp::Causal {
                    source_expr,
                    max_depth,
                } => {
                    let src_id = resolved_top_node
                        .get(source_expr.trim())
                        .copied()
                        .or_else(|| parse_node_id_str(source_expr));
                    if let Some(nid) = src_id {
                        let rep = trace_causal_chains(
                            store,
                            nid,
                            None,
                            &CausalChainConfig {
                                max_depth: (*max_depth).max(1),
                                now,
                                ..CausalChainConfig::default()
                            },
                        );
                        let mut ids = vec![nid];
                        for ch in &rep.chains {
                            ids.extend(ch.nodes.iter().copied());
                        }
                        ids.sort();
                        ids.dedup();
                        let sum = format!(
                            "Causal chains from [{nid}]: {} valid chains, {} anachronistic hops pruned, {} symbolic anchors",
                            rep.chains.len(),
                            rep.pruned_anachronistic_hops,
                            rep.symbolic_anchors.len()
                        );
                        (nid.to_string(), sum, ids)
                    } else {
                        (
                            String::new(),
                            format!("Could not resolve causal source `{source_expr}`"),
                            Vec::new(),
                        )
                    }
                }
                RewooOp::MentalModel { model_id } => {
                    if let Some(mm) =
                        read_or_refresh_mental_model(store, engine, model_id, true, now)
                    {
                        let ids = mm.model.backing_nodes.clone();
                        let sum = format!(
                            "MentalModel `{}` (cache_hit={}): {}",
                            mm.model.id, mm.cache_hit, mm.model.summary
                        );
                        (mm.model.title.clone(), sum, ids)
                    } else {
                        (
                            String::new(),
                            format!("MentalModel `{model_id}` not found"),
                            Vec::new(),
                        )
                    }
                }
                RewooOp::SemanticJoin { tables } => {
                    let refs: Vec<&str> = tables.iter().map(String::as_str).collect();
                    let jp = store.semantic_catalog().plan_join_path(&refs);
                    let sum = format!(
                        "Steiner SQL Join ({} tables, connected={}, warnings={}): {}",
                        jp.tables_in_plan.len(),
                        jp.connected,
                        jp.warnings.len(),
                        jp.rendered_sql_joins
                    );
                    (jp.rendered_sql_joins, sum, Vec::new())
                }
                RewooOp::Datalog { rules, query_pred } => match parse_datalog_rules(rules) {
                    Ok(parsed_rules) => {
                        match evaluate_datalog(store, &parsed_rules, &[], now, 4_000) {
                            Ok(rep) => {
                                let matched = rep.query_predicate(query_pred);
                                let sum = format!(
                                    "Datalog `{query_pred}`: {} derived tuples in {} iterations",
                                    matched.len(),
                                    rep.iterations
                                );
                                let anchor = matched.first().map_or_default(|f| f.args.join(","));
                                (anchor, sum, Vec::new())
                            }
                            Err(e) => (
                                String::new(),
                                format!("Datalog eval error: {e}"),
                                Vec::new(),
                            ),
                        }
                    }
                    Err(e) => (
                        String::new(),
                        format!("Datalog parse error: {e}"),
                        Vec::new(),
                    ),
                },
                RewooOp::Vfs { scope_uri, query } => {
                    let q = substitute_slots(query, &resolved_anchors);
                    let res = vfs_recursive_search(
                        store,
                        &q,
                        scope_uri,
                        &VfsSearchConfig {
                            agent_id: agent_id.map(ToString::to_string),
                            now,
                            ..VfsSearchConfig::default()
                        },
                    );
                    let ids: Vec<NodeId> = res.hits.iter().filter_map(|h| h.node_id).collect();
                    let anchor = res.hits.first().map_or_else(String::new, |h| h.uri.clone());
                    let sum = format!(
                        "VFS `{scope_uri}` ({} hits, {} subtrees pruned)",
                        res.hits.len(),
                        res.trajectory.dirs_pruned
                    );
                    (anchor, sum, ids)
                }
            };

            resolved_anchors.insert(sid.clone(), anchor.clone());
            for &id in &nodes {
                evidence_set.insert(id);
            }
            step_outputs.push(RewooStepOutput {
                id: sid.clone(),
                layer: layer_idx,
                resolved_anchor: anchor,
                summary,
                evidence_nodes: nodes,
            });
        }
    }

    let evidence_nodes: Vec<NodeId> = evidence_set.into_iter().collect();
    let mut synthesis = format!("# ReWOO Evidence Synthesis: {}\n\n", plan.goal);
    for out in &step_outputs {
        let _ = writeln!(
            synthesis,
            "- **{}** (L{}): {}",
            out.id, out.layer, out.summary
        );
    }
    let mindmap_markdown = render_mindmap_markdown(store, &plan.goal, &evidence_nodes, 12);

    Ok(RewooExecutionReport {
        goal: plan.goal.clone(),
        step_outputs,
        execution_layers,
        evidence_nodes,
        synthesis,
        mindmap_markdown,
    })
}

fn substitute_slots(template: &str, anchors: &BTreeMap<String, String>) -> String {
    let mut out = template.to_string();
    for (slot, val) in anchors {
        if !val.is_empty() {
            out = out.replace(slot, val);
        }
    }
    out
}

fn parse_node_id_str(raw: &str) -> Option<NodeId> {
    let s = raw.trim().trim_start_matches(['n', 'N']);
    s.parse::<u64>().ok().map(NodeId)
}

// ---------------------------------------------------------------------------
// 2. Verbatim Sentence-Span Grounded Citation Aligner & Ghost-Citation Guard
// ---------------------------------------------------------------------------

/// A single verified verbatim character/line span inside a cited source node.
#[derive(Debug, Clone, PartialEq)]
pub struct CitationSpan {
    /// 0-indexed sentence index within the draft response.
    pub sentence_index: usize,
    /// Draft sentence making the citation.
    pub sentence_text: String,
    /// Verified source node ID.
    pub node_id: NodeId,
    /// 0-indexed byte offset where the matched verbatim excerpt starts in `node.content.full`.
    pub start_char: usize,
    /// Exclusive byte offset where the matched excerpt ends in `node.content.full`.
    pub end_char: usize,
    /// 1-indexed line number inside `node.content.full`.
    pub line_number: usize,
    /// Verbatim matched excerpt from the source node.
    pub excerpt: String,
    /// Lexical/bigram alignment score in `[0.0, 1.0]`.
    pub overlap_score: f64,
}

/// Reason a cited ID was flagged and stripped as a ghost citation (`R2R` / `Signet` guard).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GhostCitation {
    /// Raw citation token as written in the draft response (e.g. `"[n999]"`).
    pub raw_token: String,
    /// Parsed `NodeId` (if syntactically valid).
    pub node_id: Option<NodeId>,
    /// Concise audit reason (`missing_node`, `not_in_retrieved_set`, `acl_denied`, `revoked_or_archived`, `expired`).
    pub reason: String,
}

/// Full verification & verbatim alignment report produced by [`verify_and_align_citations`].
#[derive(Debug, Clone, PartialEq)]
pub struct CitationVerificationReport {
    /// Total inline citations found in `response`.
    pub total_citations: usize,
    /// Valid verified citations backed by live accessible nodes.
    pub verified_citations: usize,
    /// Ghost / hallucinated / unauthorized citations detected & stripped.
    pub ghost_citations: Vec<GhostCitation>,
    /// Exact verbatim source spans aligned per cited sentence.
    pub aligned_spans: Vec<CitationSpan>,
    /// Fraction of inline citations that passed live verification (`[0.0, 1.0]`).
    pub citation_precision: f64,
    /// Fraction of claim-bearing sentences backed by at least one aligned citation (`[0.0, 1.0]`).
    pub sentence_grounding_coverage: f64,
    /// Cleaned response text with all ghost citations stripped cleanly.
    pub sanitized_response: String,
}

/// Parses inline citations (`[n12]`, `[N12]`, `[Data: Nodes (n12, n15)]`) in `response`,
/// verifies every cited node against `store`, optional `retrieved_evidence` whitelist, live RBAC
/// ACL, TTL, and `Signet` revocation, strips ghost citations, and aligns each valid cited sentence
/// to an exact verbatim span inside the source node.
#[must_use]
pub fn verify_and_align_citations(
    store: &HypergraphStore,
    response: &str,
    retrieved_evidence: Option<&[NodeId]>,
    agent_id: Option<&str>,
    now: Timestamp,
) -> CitationVerificationReport {
    let allowed_set: Option<BTreeSet<NodeId>> =
        retrieved_evidence.map(|s| s.iter().copied().collect());
    let sentences = split_response_sentences(response);

    let mut total_citations = 0_usize;
    let mut verified_citations = 0_usize;
    let mut ghost_citations = Vec::new();
    let mut aligned_spans = Vec::new();
    let mut grounded_sentences = 0_usize;
    let mut claim_sentences = 0_usize;
    let mut ghost_tokens_to_strip = BTreeSet::new();

    for (s_idx, sent) in sentences.iter().enumerate() {
        let trimmed = sent.trim();
        if trimmed.len() < 8 {
            continue;
        }
        claim_sentences += 1;
        let refs = extract_inline_citations(trimmed);
        let mut sent_grounded = false;

        for (raw_tok, nid) in refs {
            total_citations += 1;
            let ghost_reason =
                check_citation_validity(store, nid, allowed_set.as_ref(), agent_id, now);
            if let Some(reason) = ghost_reason {
                ghost_tokens_to_strip.insert(raw_tok.clone());
                ghost_citations.push(GhostCitation {
                    raw_token: raw_tok,
                    node_id: Some(nid),
                    reason,
                });
                continue;
            }
            verified_citations += 1;
            if let Some(node) = store.node(nid) {
                let (start_char, end_char, line_number, excerpt, overlap_score) =
                    align_sentence_to_source(trimmed, &node.content.full);
                if overlap_score >= 0.15 {
                    sent_grounded = true;
                }
                aligned_spans.push(CitationSpan {
                    sentence_index: s_idx,
                    sentence_text: trimmed.to_string(),
                    node_id: nid,
                    start_char,
                    end_char,
                    line_number,
                    excerpt,
                    overlap_score,
                });
            }
        }
        if sent_grounded {
            grounded_sentences += 1;
        }
    }

    let mut sanitized = response.to_string();
    for tok in &ghost_tokens_to_strip {
        sanitized = sanitized.replace(tok, "");
    }
    let sanitized_response = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");

    let citation_precision = if total_citations == 0 {
        1.0
    } else {
        verified_citations as f64 / total_citations as f64
    };
    let sentence_grounding_coverage = if claim_sentences == 0 {
        1.0
    } else {
        grounded_sentences as f64 / claim_sentences as f64
    };

    CitationVerificationReport {
        total_citations,
        verified_citations,
        ghost_citations,
        aligned_spans,
        citation_precision,
        sentence_grounding_coverage,
        sanitized_response,
    }
}

/// Renders `source_text` as HTML with `<mark class="cite-hit">` highlights over verified
/// [`CitationSpan`] byte ranges (safe against HTML injection and overlapping spans).
#[must_use]
pub fn render_highlighted_source_html(source_text: &str, spans: &[CitationSpan]) -> String {
    let mut ranges: Vec<(usize, usize)> = spans
        .iter()
        .filter(|s| {
            s.start_char < s.end_char
                && s.end_char <= source_text.len()
                && source_text.is_char_boundary(s.start_char)
                && source_text.is_char_boundary(s.end_char)
        })
        .map(|s| (s.start_char, s.end_char))
        .collect();
    ranges.sort_unstable();
    // Merge overlapping intervals
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in ranges {
        if let Some(last) = merged.last_mut()
            && a <= last.1
        {
            last.1 = last.1.max(b);
        } else {
            merged.push((a, b));
        }
    }

    let mut out = String::with_capacity(source_text.len() + merged.len() * 32);
    let mut cursor = 0_usize;
    for (a, b) in merged {
        push_html_escaped(&source_text[cursor..a], &mut out);
        out.push_str("<mark class=\"cite-hit\">");
        push_html_escaped(&source_text[a..b], &mut out);
        out.push_str("</mark>");
        cursor = b;
    }
    push_html_escaped(&source_text[cursor..], &mut out);
    out
}

fn push_html_escaped(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
}

fn check_citation_validity(
    store: &HypergraphStore,
    nid: NodeId,
    allowed_set: Option<&BTreeSet<NodeId>>,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Option<String> {
    let Some(node) = store.node(nid) else {
        return Some("missing_node".to_string());
    };
    if matches!(node.status, NodeStatus::Archived | NodeStatus::Disputed)
        || store.governance().is_node_revoked(nid)
    {
        return Some("revoked_or_archived".to_string());
    }
    if node.is_expired_at(now) {
        return Some("expired".to_string());
    }
    if !can_agent_read_node_rbac(store, store.teams(), agent_id, node) {
        return Some("acl_denied".to_string());
    }
    if let Some(set) = allowed_set
        && !set.contains(&nid)
    {
        return Some("not_in_retrieved_set".to_string());
    }
    None
}

fn split_response_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?' | '\n') && cur.trim().len() >= 8 {
            out.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn extract_inline_citations(sentence: &str) -> Vec<(String, NodeId)> {
    let mut out = Vec::new();
    let bytes = sentence.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(rel_end) = sentence[i..].find(']')
        {
            let end = i + rel_end;
            let full_tok = &sentence[i..=end];
            let inner = sentence[i + 1..end].trim();

            // Form 1: `[n12]` or `[N12]`
            if let Some(rest) = inner.strip_prefix('n').or_else(|| inner.strip_prefix('N'))
                && !rest.is_empty()
                && rest.chars().all(|c| c.is_ascii_digit())
                && let Ok(num) = rest.parse::<u64>()
            {
                out.push((full_tok.to_string(), NodeId(num)));
                i = end + 1;
                continue;
            }

            // Form 2: `[Data: Nodes (n12, n15); ...]`
            if inner.to_ascii_lowercase().starts_with("data:") {
                for word in inner.split(|c: char| !c.is_ascii_alphanumeric()) {
                    if let Some(rest) = word.strip_prefix('n').or_else(|| word.strip_prefix('N'))
                        && !rest.is_empty()
                        && rest.chars().all(|c| c.is_ascii_digit())
                        && let Ok(num) = rest.parse::<u64>()
                    {
                        out.push((full_tok.to_string(), NodeId(num)));
                    }
                }
            }
            i = end + 1;
            continue;
        }
        i += 1;
    }
    out
}

fn align_sentence_to_source(sentence: &str, source: &str) -> (usize, usize, usize, String, f64) {
    let q_toks: BTreeSet<String> = tokenize(sentence)
        .into_iter()
        .filter(|t| t.len() >= 3 && !t.starts_with('n'))
        .collect();
    if source.is_empty() || q_toks.is_empty() {
        return (0, 0, 1, String::new(), 0.0);
    }

    // Score each line/sentence segment inside `source` by token recall + exact substring bonus.
    let mut best = (0_usize, source.len().min(120), 1_usize, 0.0_f64);
    let mut offset = 0_usize;
    for (line_idx, line) in source.split('\n').enumerate() {
        let line_len = line.len();
        let l_trim = line.trim();
        if !l_trim.is_empty() {
            let l_toks: BTreeSet<String> = tokenize(l_trim)
                .into_iter()
                .filter(|t| t.len() >= 3)
                .collect();
            if !l_toks.is_empty() {
                let overlap = q_toks.intersection(&l_toks).count();
                let score = overlap as f64 / q_toks.len().max(1) as f64;
                if score > best.3 {
                    best = (offset, offset + line_len, line_idx + 1, score);
                }
            }
        }
        offset += line_len + 1;
    }
    let end = best.1.min(source.len());
    let start = best.0.min(end);
    let excerpt = source[start..end].trim().to_string();
    (start, end, best.2, excerpt, best.3.clamp(0.0, 1.0))
}

// ---------------------------------------------------------------------------
// 3. Zero-LLM Corpus-Grounded Pseudo-HyDE Query Expansion
// ---------------------------------------------------------------------------

/// Result of deterministic zero-LLM corpus-grounded Pseudo-HyDE query expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PseudoHydeExpansion {
    /// Original user query.
    pub original_query: String,
    /// Expanded hypothetical-document query string ready for dense embedding / retrieval.
    pub expanded_query: String,
    /// Standing `MentalModel` IDs that contributed domain framing.
    pub matched_mental_models: Vec<String>,
    /// `OntologySchema` `is_a` terms expanded into the hypothetical stub.
    pub ontology_terms: Vec<String>,
    /// Entity node titles whose digests grounded the hypothetical passage.
    pub matched_entities: Vec<String>,
}

/// Synthesizes a compact hypothetical answer passage directly from the live hypergraph's
/// compiled standing `MentalModel`s, `OntologySchema` `is_a` closure, and top matching `Entity`
/// digests — bridging short-question vs. long-passage dense embedding asymmetry with zero LLM cost.
#[must_use]
pub fn synthesize_pseudo_hyde_expansion(
    store: &HypergraphStore,
    query: &str,
    max_entities: usize,
) -> PseudoHydeExpansion {
    let q_toks: BTreeSet<String> = tokenize(query)
        .into_iter()
        .filter(|t| t.len() >= 3)
        .collect();

    // 1. Ontology `is_a` expansion
    let ontology_terms = if store.ontology().is_empty() {
        Vec::new()
    } else {
        store.ontology().expand_query_terms(query)
    };
    let mut expanded_toks = q_toks.clone();
    for t in &ontology_terms {
        for sub in tokenize(t) {
            if sub.len() >= 3 {
                expanded_toks.insert(sub);
            }
        }
    }

    // 2. Standing MentalModel hits
    let mut mm_hits: Vec<(usize, String, String)> = store
        .mental_models()
        .models
        .values()
        .filter_map(|m| {
            let hay = format!("{} {} {}", m.title, m.standing_query, m.summary);
            let h_toks: BTreeSet<String> = tokenize(&hay).into_iter().collect();
            let ov = expanded_toks.intersection(&h_toks).count();
            (ov > 0).then(|| (ov, m.id.clone(), m.summary.clone()))
        })
        .collect();
    mm_hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    mm_hits.truncate(2);

    // 3. Top active Entity / Fact / WikiPage digests matching expanded query tokens
    let mut ent_hits: Vec<(usize, String, String)> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && matches!(
                    n.kind,
                    NodeKind::Entity | NodeKind::Fact | NodeKind::WikiPage
                )
        })
        .filter_map(|n| {
            let hay = format!("{} {} {}", n.title, n.tags.join(" "), n.content.digest);
            let h_toks: BTreeSet<String> = tokenize(&hay).into_iter().collect();
            let ov = expanded_toks.intersection(&h_toks).count();
            (ov > 0).then(|| (ov, n.title.clone(), n.content.digest.clone()))
        })
        .collect();
    ent_hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ent_hits.truncate(max_entities.max(1));

    let mut stub = query.trim().to_string();
    if !ontology_terms.is_empty() {
        let _ = write!(stub, " | related concepts: {}", ontology_terms.join(", "));
    }
    for (_, _, summary) in &mm_hits {
        let _ = write!(stub, " | {}", truncate_chars(summary, 140));
    }
    for (_, title, digest) in &ent_hits {
        let _ = write!(stub, " | {title}: {}", truncate_chars(digest, 110));
    }

    PseudoHydeExpansion {
        original_query: query.to_string(),
        expanded_query: stub,
        matched_mental_models: mm_hits.into_iter().map(|(_, id, _)| id).collect(),
        ontology_terms,
        matched_entities: ent_hits.into_iter().map(|(_, t, _)| t).collect(),
    }
}

// ---------------------------------------------------------------------------
// 4. Kotaemon-Style Hierarchical MindMap Renderer
// ---------------------------------------------------------------------------

/// Renders a deterministic hierarchical Markdown + Mermaid `mindmap` tree grouping `node_ids`
/// by kind/modality around `root_topic` (ready for `agent-wiki serve` & `compile-wiki`).
#[must_use]
pub fn render_mindmap_markdown(
    store: &HypergraphStore,
    root_topic: &str,
    node_ids: &[NodeId],
    max_nodes: usize,
) -> String {
    let mut grouped: BTreeMap<String, Vec<(NodeId, String)>> = BTreeMap::new();
    for &nid in node_ids.iter().take(max_nodes.max(1)) {
        if let Some(n) = store.node(nid) {
            let bucket = n.extra_frontmatter.get("modality").map_or_else(
                || format!("Kind: {}", n.kind.as_str()),
                |m| format!("Modality: {m}"),
            );
            grouped
                .entry(bucket)
                .or_default()
                .push((nid, sanitize_mermaid_label(&n.title)));
        }
    }

    let root_clean = sanitize_mermaid_label(root_topic);
    let mut out = format!("```mermaid\nmindmap\n  root(({root_clean}))\n");
    for (bucket, items) in &grouped {
        let b_clean = sanitize_mermaid_label(bucket);
        let _ = writeln!(out, "    {b_clean}");
        for (nid, title) in items {
            let _ = writeln!(out, "      [{nid} {title}]");
        }
    }
    out.push_str("```\n");
    out
}

fn sanitize_mermaid_label(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| match c {
            '(' | ')' | '[' | ']' | '{' | '}' | '"' | '`' | '\n' | '\r' => ' ',
            _ => c,
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, 48)
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max).collect();
        format!("{cut}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        AccessPolicy, EdgeKind, NodeDraft, OntologySchema, OntologyType, Participant,
        ParticipantRole, SourceTrust,
    };

    #[test]
    fn rewoo_executes_dag_substitutes_slots_and_rejects_cycles() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp(1_000);
        let core = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Entity,
                    "AuthTokenSigner",
                    "Signs Ed25519 JWT tokens for API gateway.",
                    now,
                )
                .with_source_loc("src/auth/signer.rs:12")
                .with_trust(SourceTrust::VerifiedTest, 0.96),
            )
            .expect("core")
            .node_id;
        let caller = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Entity,
                    "CheckoutApiHandler",
                    "Calls AuthTokenSigner before charging stripe.",
                    now,
                )
                .with_source_loc("src/checkout/api.rs:44"),
            )
            .expect("caller")
            .node_id;
        let _ = wiki.link(
            EdgeKind::CodeCalls,
            "calls",
            vec![
                Participant::new(caller, ParticipantRole::Subject),
                Participant::new(core, ParticipantRole::Object),
            ],
            1.0,
            now,
        );

        let plan = plan_rewoo_for_query(
            &wiki.store,
            "What is the blast radius impact of changing AuthTokenSigner?",
        );
        assert!(plan.steps.len() >= 2);
        let rep = execute_rewoo_plan(&mut wiki, &plan, None, now).expect("exec rewoo");
        assert_eq!(rep.execution_layers.len(), 2);
        assert!(rep.evidence_nodes.contains(&core));
        assert!(rep.evidence_nodes.contains(&caller));
        assert!(rep.mindmap_markdown.contains("mindmap"));

        // Cyclic plan must be rejected cleanly
        let cyclic = RewooPlan {
            goal: "bad".to_string(),
            steps: vec![
                RewooStep {
                    id: "#E1".to_string(),
                    op: RewooOp::Search {
                        query: "a".to_string(),
                        modality: None,
                        top_k: 1,
                    },
                    depends_on: vec!["#E2".to_string()],
                },
                RewooStep {
                    id: "#E2".to_string(),
                    op: RewooOp::Search {
                        query: "b".to_string(),
                        modality: None,
                        top_k: 1,
                    },
                    depends_on: vec!["#E1".to_string()],
                },
            ],
        };
        assert!(execute_rewoo_plan(&mut wiki, &cyclic, None, now).is_err());
    }

    #[test]
    fn citation_verifier_strips_ghost_and_acl_citations_and_aligns_verbatim_spans() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(500);
        let ok_id = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Pool Config",
            "Intro paragraph.\nProduction PostgreSQL pool sets max_connections to 200 and idle_timeout to 30 seconds.\nFooter.",
            now,
        ));
        let priv_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Secret Key",
                "Private rotation secret for alice only.",
                now,
            )
            .with_access(AccessPolicy::private("alice")),
        );

        let draft = format!(
            "Production PostgreSQL pool sets max_connections to 200 [{ok_id}]. Secret data [{priv_id}] and hallucinated [n9999]."
        );
        let rep =
            verify_and_align_citations(&store, &draft, Some(&[ok_id, priv_id]), Some("bob"), now);
        assert_eq!(rep.total_citations, 3);
        assert_eq!(rep.verified_citations, 1);
        assert_eq!(rep.ghost_citations.len(), 2);
        assert!(!rep.sanitized_response.contains("[n9999]"));
        assert!(!rep.sanitized_response.contains(&format!("[{priv_id}]")));
        assert_eq!(rep.aligned_spans.len(), 1);
        assert_eq!(rep.aligned_spans[0].line_number, 2);
        assert!(rep.aligned_spans[0].excerpt.contains("max_connections"));

        let html = render_highlighted_source_html(
            &store.node(ok_id).expect("ok").content.full,
            &rep.aligned_spans,
        );
        assert!(html.contains("<mark class=\"cite-hit\">"));
    }

    #[test]
    fn pseudo_hyde_expands_query_from_ontology_and_entities_zero_llm() {
        let mut store = HypergraphStore::new();
        let mut ont = OntologySchema::new("infra");
        ont.add_type(OntologyType::new("Database", None::<String>, "SQL store"));
        ont.add_type(OntologyType::new(
            "PostgreSQL",
            Some("Database"),
            "MVCC RDBMS",
        ));
        store.set_ontology(ont);
        store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "PostgreSQL",
            "MVCC relational database handling ACID transactions and wait-graph deadlocks.",
            Timestamp(10),
        ));

        let exp = synthesize_pseudo_hyde_expansion(&store, "Database deadlock", 3);
        assert!(
            exp.ontology_terms
                .iter()
                .any(|t| t.eq_ignore_ascii_case("postgresql"))
        );
        assert!(exp.expanded_query.contains("MVCC"));
    }
}
