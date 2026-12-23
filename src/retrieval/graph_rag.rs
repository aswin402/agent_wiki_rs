//! Unified Hybrid **Graph+RAG** Query Engine (`Global Search` + `Dual-Level LightRAG` +
//! `DRIFT Search` + `G-Retriever PCST` + `PathRAG` + `HNSW` Dense Vector Fusion +
//! `KAG` Compound Sub-Question Decomposition, pure `std` Rust).
//!
//! Combines all four modern `GraphRAG` search paradigms natively on top of `agent_wiki_rs`'s
//! Bi-Temporal Attributed Hypergraph — with **zero upfront LLM indexing cost**, strict
//! **bi-temporal truth**, **RBAC ACL & TTL enforcement**, and **hard token-budget compliance**:
//! - **`Local`:** Hybrid BM25+ + HNSW dense vector + Heat Kernel Hypergraph Diffusion + PCST
//!   bridge discovery + `PathRAG` flow-pruned ascending-reliability reasoning chains.
//! - **`Global`:** Breadth-maximizing Map-Reduce synthesis across Attributed Hierarchical
//!   Community Reports (`ArchRAG` + `LazyGraphRAG`) for corpus-wide themes & risks.
//! - **`Dual` (`LightRAG`):** Simultaneous low-level entity/passage precision + high-level
//!   thematic community synthesis + explicit relational paths.
//! - **`Drift` (`Microsoft DRIFT`):** Community-report primer phase generating targeted
//!   entity/risk follow-up sub-queries, followed by deep local PCST/PathRAG drill-down into
//!   exact passages & `file:line` citations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::{
    CommunityConfig, CommunityHierarchy, CommunityReport, HypergraphStore,
    build_attributed_community_hierarchy,
};
use crate::model::node::estimate_tokens;
use crate::model::{NodeId, NodeStatus, Timestamp};
use crate::retrieval::cognitive::{QueryRequest, RetrievalEngine, RetrievalResult, ScoredNode};
use crate::retrieval::packer::{ContextPacket, PackerConfig, pack_context_for_agent};
use crate::retrieval::subgraph::{SubgraphConfig, SubgraphExtraction, extract_pcst_and_paths};
use crate::retrieval::vector_index::local_dense_embed;

/// Graph+RAG retrieval mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphRagMode {
    /// Automatically chooses `Global`, `Drift`, `Dual`, or `Local` based on query structure.
    Auto,
    /// Entity/passage-focused hybrid search + `PCST` bridge recovery + `PathRAG` chains.
    Local,
    /// Corpus-wide macro synthesis over Attributed Hierarchical Community Reports.
    Global,
    /// `LightRAG`-style dual-level fusion (local precision + macro thematic coverage).
    Dual,
    /// `Microsoft DRIFT`: community primer -> follow-up entity/risk sub-queries -> local proof.
    Drift,
}

impl GraphRagMode {
    /// Canonical lowercase mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Local => "local",
            Self::Global => "global",
            Self::Dual => "dual",
            Self::Drift => "drift",
        }
    }

    /// Parses a CLI/MCP mode string (`auto|local|global|dual|drift`).
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "local" => Self::Local,
            "global" => Self::Global,
            "dual" | "hybrid" => Self::Dual,
            "drift" => Self::Drift,
            _ => Self::Auto,
        }
    }
}

/// Structured temporal **Covariate Claim** surfaced alongside Graph+RAG retrieval
/// (inspired by `microsoft/graphrag` `covariates` upgraded with Subjective Logic & Bi-Temporal intervals).
#[derive(Debug, Clone, PartialEq)]
pub struct CovariateClaim {
    /// Backing `Fact` node ID.
    pub node_id: NodeId,
    /// Canonical claim subject.
    pub subject: String,
    /// Claim predicate / relation.
    pub predicate: String,
    /// Asserted claim value.
    pub value: String,
    /// Epistemic status (`"VERIFIED"`, `"SUPPORTED"`, `"DISPUTED"`, `"HISTORICAL"`).
    pub status: &'static str,
    /// Subjective Logic projected belief probability in `[0.0, 1.0]`.
    pub belief: f64,
    /// Valid-time start timestamp.
    pub valid_from: u64,
    /// Optional `file:line` or source URI provenance.
    pub source_loc: Option<String>,
}

/// Configuration for [`run_graph_rag`].
#[derive(Debug, Clone)]
pub struct GraphRagConfig {
    /// Retrieval paradigm (`Auto` by default).
    pub mode: GraphRagMode,
    /// Hard upper bound on rendered output tokens (default `900`).
    pub token_budget: usize,
    /// Optional agent identity for strict RBAC ACL enforcement.
    pub agent_id: Option<String>,
    /// Optional project scope filter.
    pub project_scope: Option<String>,
    /// Optional domain/context tags.
    pub context_tags: Vec<String>,
    /// Maximum community reports surfaced in `Global` / `Dual` / `Drift` modes (default `5`).
    pub top_communities: usize,
    /// `LazyGraphRAG` configurable relevance-test budget `q` governing top-down community evaluation
    /// and iterative deepening (`16` fast lookup .. `120` deep synthesis; default `48`).
    pub relevance_budget_q: usize,
    /// Enables top-down **Dynamic Community Selection** branch pruning (`Microsoft GraphRAG`, default `true`).
    pub dynamic_community_selection: bool,
    /// Whether to fuse pure-`std` HNSW dense vectors when indexed (default `true`).
    pub use_hnsw_vectors: bool,
    /// Subgraph PCST & `PathRAG` extraction parameters.
    pub subgraph: SubgraphConfig,
    /// Attributed community clustering parameters.
    pub community: CommunityConfig,
}

impl Default for GraphRagConfig {
    fn default() -> Self {
        Self {
            mode: GraphRagMode::Auto,
            token_budget: 900,
            agent_id: None,
            project_scope: None,
            context_tags: Vec::new(),
            top_communities: 5,
            relevance_budget_q: 48,
            dynamic_community_selection: true,
            use_hnsw_vectors: true,
            subgraph: SubgraphConfig::default(),
            community: CommunityConfig::default(),
        }
    }
}

/// Structured output returned by [`run_graph_rag`].
#[derive(Debug, Clone)]
pub struct GraphRagResult {
    /// Effective mode selected/executed (`Local`, `Global`, `Dual`, or `Drift`).
    pub mode_used: GraphRagMode,
    /// Decomposed sub-questions executed (`1` for atomic queries, `2..=4` for compound/DRIFT queries).
    pub sub_questions: Vec<String>,
    /// Top attributed community reports surfaced (non-empty in `Global`, `Dual`, `Drift`).
    pub community_hits: Vec<CommunityReport>,
    /// Child sub-communities pruned top-down by Dynamic Community Selection.
    pub communities_pruned: usize,
    /// Macro super-communities expanded during iterative deepening.
    pub communities_expanded: usize,
    /// Relevance tests consumed against `cfg.relevance_budget_q`.
    pub relevance_tests_used: usize,
    /// Structured entity-bound temporal **Covariate Claims** surfaced in context.
    pub covariates: Vec<CovariateClaim>,
    /// Verifiable `GraphRAG` provenance citation footer (`[Data: Nodes (...); Communities (...); Claims (...)]`).
    pub citations_footer: String,
    /// Extracted `PCST` connected subgraph (with recruited bridges) & `PathRAG` chains.
    pub subgraph: SubgraphExtraction,
    /// Final submodular CELF packed context entries.
    pub packed: ContextPacket,
    /// Ready-to-inject Markdown context strictly respecting `cfg.token_budget`.
    pub rendered: String,
    /// Estimated tokens in `rendered`.
    pub total_tokens: usize,
    /// Calibrated grounding confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// `true` when the corpus lacks grounded evidence for the query.
    pub abstained: bool,
}

/// Deterministically classifies the optimal [`GraphRagMode`] when `GraphRagMode::Auto` is used.
/// Selects the optimal [`GraphRagMode`] for `query` using exact whole-word grammatical/structural
/// intent signals (compound comparisons, multi-domain breadth, analytical synthesis).
///
/// Inside [`run_graph_rag`], `GraphRagMode::Auto` further refines this decision dynamically using
/// real community **Shannon dispersion entropy** across the live hypergraph!
#[must_use]
pub fn select_graph_rag_mode(query: &str) -> GraphRagMode {
    let words: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    if words.is_empty() {
        return GraphRagMode::Local;
    }
    let wset: BTreeSet<&str> = words.iter().map(String::as_str).collect();
    let has_bigram = |a: &str, b: &str| words.windows(2).any(|w| w[0] == a && w[1] == b);

    // Compound comparison / multi-entity interaction / trace structure -> DRIFT.
    let has_comparison = wset.contains("compare")
        || wset.contains("versus")
        || wset.contains("vs")
        || has_bigram("difference", "between")
        || has_bigram("differ", "from")
        || has_bigram("interact", "with")
        || has_bigram("end", "to")
        || (wset.contains("how") && (wset.contains("do") || wset.contains("does")));

    let has_specific_grounding = wset.contains("cite")
        || wset.contains("trace")
        || wset.contains("concrete")
        || wset.contains("specific")
        || has_bigram("root", "cause");

    // Corpus-wide macro synthesis structure -> Global.
    let has_macro_quantifier = (wset.contains("across")
        && (wset.contains("all") || wset.contains("the") || wset.contains("domains")))
        || has_bigram("all", "domains")
        || has_bigram("all", "modules")
        || has_bigram("overall", "themes")
        || has_bigram("primary", "themes")
        || has_bigram("main", "themes")
        || has_bigram("major", "risks")
        || has_bigram("primary", "risks")
        || has_bigram("top", "risks")
        || has_bigram("big", "picture")
        || has_bigram("corpus", "wide")
        || (wset.contains("summarize") && (wset.contains("entire") || wset.contains("all")))
        || has_bigram("high", "level");

    // Combined macro + targeted entity synthesis -> Dual.
    let has_dual_structure = wset.contains("architecture")
        || wset.contains("patterns")
        || has_bigram("why", "did")
        || ((wset.contains("themes") || wset.contains("overview") || wset.contains("risks"))
            && wset.contains("and"));

    if has_macro_quantifier && (has_comparison || has_specific_grounding) {
        GraphRagMode::Drift
    } else if has_macro_quantifier {
        GraphRagMode::Global
    } else if has_comparison || has_specific_grounding {
        GraphRagMode::Drift
    } else if has_dual_structure {
        GraphRagMode::Dual
    } else {
        GraphRagMode::Local
    }
}

/// Decomposes compound comparison or multi-clause queries (`KAG` / `SUBQRAG`) into focused
/// sub-questions so hybrid search seeds ALL target facets before `PCST` bridging!
#[must_use]
pub fn decompose_compound_query(query: &str) -> Vec<String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let low = trimmed.to_ascii_lowercase();

    // 1. Comparison patterns: "Compare X vs Y [context]", "Difference between X and Y [context]".
    for (prefix, sep) in [
        ("compare ", " vs "),
        ("compare ", " versus "),
        ("compare ", " and "),
        ("difference between ", " and "),
        ("differences between ", " and "),
    ] {
        if let Some(rest_pos) = low.find(prefix) {
            let after_idx = rest_pos + prefix.len();
            let after_low = &low[after_idx..];
            if let Some(sep_pos) = after_low.find(sep) {
                let left = trimmed[after_idx..after_idx + sep_pos]
                    .trim()
                    .trim_matches(|c: char| matches!(c, ',' | '?' | '.'));
                let right_raw = trimmed[after_idx + sep_pos + sep.len()..].trim();
                // Check for a trailing clause (", and list/explain ...").
                let (right, extra) = split_trailing_clause(right_raw);
                if left.len() >= 2 && right.len() >= 2 {
                    let mut out = vec![left.to_string(), right.to_string()];
                    if let Some(ex) = extra {
                        out.push(ex);
                    }
                    return out;
                }
            }
        }
    }

    // 2. Direct "X vs Y" / "X versus Y".
    for sep in [" vs ", " versus "] {
        if let Some(pos) = low.find(sep) {
            let left = trimmed[..pos].trim();
            let right = trimmed[pos + sep.len()..]
                .trim()
                .trim_end_matches('?')
                .trim();
            if left.len() >= 3 && right.len() >= 3 {
                return vec![left.to_string(), right.to_string()];
            }
        }
    }

    // 3. Explicit multi-part semicolon / ", and also " / ", and list " clauses.
    if trimmed.contains(';') {
        let parts: Vec<String> = trimmed
            .split(';')
            .map(|s| s.trim().trim_end_matches('?').trim().to_string())
            .filter(|s| s.len() >= 4)
            .take(4)
            .collect();
        if parts.len() >= 2 {
            return parts;
        }
    }
    for marker in [
        ", and also ",
        " and also ",
        ", and list ",
        ", and explain ",
        ", and show ",
        ", and identify ",
    ] {
        if let Some(pos) = low.find(marker) {
            let a = trimmed[..pos].trim();
            let b = trimmed[pos + marker.len()..]
                .trim()
                .trim_end_matches('?')
                .trim();
            if a.len() >= 6 && b.len() >= 4 {
                return vec![a.to_string(), b.to_string()];
            }
        }
    }

    vec![trimmed.to_string()]
}

fn split_trailing_clause(raw: &str) -> (&str, Option<String>) {
    let low = raw.to_ascii_lowercase();
    for marker in [", and ", " and list ", " and show ", " and explain "] {
        if let Some(pos) = low.find(marker) {
            let head = raw[..pos].trim().trim_end_matches(['?', '.', ',']);
            let tail = raw[pos + marker.len()..]
                .trim()
                .trim_end_matches(['?', '.']);
            if head.len() >= 2 && tail.len() >= 4 {
                return (head, Some(tail.to_string()));
            }
        }
    }
    (raw.trim().trim_end_matches(['?', '.']), None)
}

/// Runs unified Hybrid **Graph+RAG** retrieval through `engine.graph_rag_cache` (revision-,
/// ACL-, and TTL-safe LRU semantic cache), serving repeated or paraphrased queries in microseconds.
#[must_use]
pub fn run_graph_rag_cached(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    query: &str,
    now: Timestamp,
    cfg: &GraphRagConfig,
) -> GraphRagResult {
    let mut tags = cfg.context_tags.clone();
    tags.sort();
    let scope = crate::retrieval::QueryCacheScope {
        store_revision: store.revision(),
        agent_id: cfg.agent_id.clone(),
        project_scope: cfg.project_scope.clone(),
        temporal_tag: "current".to_string(),
        kind_tag: String::new(),
        tags_key: tags.join(","),
        budget_or_top_k: cfg.token_budget,
        mode_tag: format!(
            "graph_rag:{}:q={}:dyn={}",
            cfg.mode.as_str(),
            cfg.relevance_budget_q,
            cfg.dynamic_community_selection
        ),
    };
    let q_emb = engine
        .local_embedder
        .as_ref()
        .and_then(|m| crate::retrieval::Embedder::embed(m.as_ref(), query));
    if let Some((cached, _sim)) = engine
        .graph_rag_cache
        .get(query, &scope, q_emb.as_deref(), now)
    {
        return cached;
    }
    let fresh = run_graph_rag(store, engine, query, now, cfg);
    let next_expiry = store
        .nodes()
        .filter_map(|n| n.expires_at)
        .filter(|exp| exp.raw() > now.raw())
        .min();
    engine
        .graph_rag_cache
        .insert(query, scope, q_emb, next_expiry, fresh.clone());
    fresh
}

/// Executes unified Hybrid **Graph+RAG** retrieval (`Local` / `Global` / `Dual` / `Drift`) over
/// `store` and `engine` within a hard `cfg.token_budget`.
#[must_use]
pub fn run_graph_rag(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    query: &str,
    now: Timestamp,
    cfg: &GraphRagConfig,
) -> GraphRagResult {
    let budget = cfg.token_budget.max(120);
    // Honor persisted `CorpusProfile` installed by `auto_tune_corpus --apply` whenever the caller
    // left defaults unchanged (explicit caller overrides always take priority!).
    let default_q = GraphRagConfig::default().relevance_budget_q;
    let effective_budget_q = if cfg.relevance_budget_q == default_q
        && store.corpus_profile().recommended_relevance_budget_q > 0
    {
        store.corpus_profile().recommended_relevance_budget_q
    } else {
        cfg.relevance_budget_q
    };
    let tuned_ef_search = (store.corpus_profile().recommended_hnsw_ef_search > 0)
        .then_some(store.corpus_profile().recommended_hnsw_ef_search);

    let mut mode_used = match cfg.mode {
        GraphRagMode::Auto => select_graph_rag_mode(query),
        other => other,
    };

    // 1. Decompose compound comparison / multi-clause queries into focused sub-questions.
    let mut sub_questions = decompose_compound_query(query);
    if cfg.mode == GraphRagMode::Auto
        && mode_used == GraphRagMode::Local
        && sub_questions.len() >= 2
    {
        mode_used = GraphRagMode::Drift;
    }
    // Information-theoretic auto-upgrade: when `mode == Auto` and the query disperses broadly
    // across >= 3 Level-0 communities (`H_norm >= 0.78`), automatically engage `Dual` community
    // synthesis purely from graph entropy — zero hardcoded English phrases required!
    if cfg.mode == GraphRagMode::Auto
        && mode_used == GraphRagMode::Local
        && store.node_count() >= 12
    {
        let mut q_toks = BTreeSet::new();
        crate::retrieval::tokenizer::for_each_token(query, |t| {
            q_toks.insert(t.to_string());
        });
        let hier = get_or_build_community_hierarchy(
            store,
            engine,
            cfg.agent_id.as_deref(),
            now,
            cfg.community,
        );
        let (dispersion, matched_comms) = hier.query_dispersion_entropy(&q_toks);
        // Also check graph-topological multi-entity cross-community spanning: if the query names
        // >= 2 active Entity/WikiPage titles belonging to >= 2 distinct communities, engage DRIFT
        // purely from graph topology (zero hardcoded English comparison keywords required!).
        let mut matched_entity_comms: BTreeSet<u64> = BTreeSet::new();
        let mut matched_entities = 0_usize;
        let q_low = query.to_ascii_lowercase();
        for node in store.nodes() {
            if node.status != NodeStatus::Active
                || !matches!(
                    node.kind,
                    crate::model::NodeKind::Entity | crate::model::NodeKind::WikiPage
                )
            {
                continue;
            }
            let title_low = node.title.trim().to_ascii_lowercase();
            if title_low.len() >= 4
                && title_low.split_whitespace().count() <= 3
                && crate::retrieval::tokenizer::has_whole_word(&q_low, &title_low)
            {
                matched_entities += 1;
                if let Some(cid) = node.community_id {
                    matched_entity_comms.insert(cid);
                }
            }
        }
        if matched_entities >= 2 && matched_entity_comms.len() >= 2 {
            mode_used = GraphRagMode::Drift;
        } else if matched_comms >= 3 && dispersion >= 0.78 {
            mode_used = GraphRagMode::Dual;
        }
    }
    if sub_questions.is_empty() {
        return GraphRagResult {
            mode_used,
            sub_questions,
            community_hits: Vec::new(),
            communities_pruned: 0,
            communities_expanded: 0,
            relevance_tests_used: 0,
            covariates: Vec::new(),
            citations_footer: String::new(),
            subgraph: SubgraphExtraction::default(),
            packed: ContextPacket {
                entries: Vec::new(),
                total_tokens: 0,
                token_budget: budget,
                objective_value: 0.0,
                conflict_alerts: Vec::new(),
                stable_prefix_hash: 0,
                stable_prefix_tokens: 0,
                tokens_saved_by_dedup: 0,
                rendered: String::new(),
            },
            rendered: String::new(),
            total_tokens: 0,
            confidence: 0.0,
            abstained: true,
        };
    }

    // 2. Build or reuse cached Attributed Community Hierarchy for Global / Dual / Drift modes,
    //    applying Top-Down Dynamic Community Selection & LazyGraphRAG budget-`q` iterative deepening!
    let mut community_hits: Vec<CommunityReport> = Vec::new();
    let mut communities_pruned = 0_usize;
    let mut communities_expanded = 0_usize;
    let mut relevance_tests_used = 0_usize;
    let needs_communities = matches!(
        mode_used,
        GraphRagMode::Global | GraphRagMode::Dual | GraphRagMode::Drift
    );
    if needs_communities {
        let hier = get_or_build_community_hierarchy(
            store,
            engine,
            cfg.agent_id.as_deref(),
            now,
            cfg.community,
        );
        if cfg.dynamic_community_selection {
            let dyn_sel = hier.select_communities_dynamic(
                query,
                cfg.top_communities.max(2),
                effective_budget_q.max(4),
            );
            communities_pruned = dyn_sel.communities_pruned;
            communities_expanded = dyn_sel.communities_expanded;
            relevance_tests_used = dyn_sel.communities_evaluated;
            for (cid, _) in dyn_sel.selected {
                if let Some(rep) = hier.reports.get(&cid) {
                    community_hits.push(rep.clone());
                }
            }
        } else {
            let mut ranked_l0 = hier.rank_for_query(query, Some(0), cfg.top_communities.max(2));
            if ranked_l0.is_empty() {
                ranked_l0 = hier.rank_for_query(query, None, cfg.top_communities.max(2));
            }
            relevance_tests_used = hier.reports.len();
            for (rep, _) in ranked_l0 {
                community_hits.push(rep.clone());
            }
        }

        // DRIFT / LazyGraphRAG Iterative Deepening Primer: derive targeted follow-up sub-queries
        // from top community entities & risks scaled by remaining relevance budget `q`!
        let remaining_q = effective_budget_q.saturating_sub(relevance_tests_used);
        let max_followups = if remaining_q >= 24 { 3 } else { 2 };
        if mode_used == GraphRagMode::Drift && sub_questions.len() == 1 && remaining_q > 0 {
            let mut followups: Vec<String> = Vec::new();
            for rep in community_hits.iter().take(max_followups) {
                if let Some((_, ent_title)) = rep.key_entities.first() {
                    let kw = rep.top_keywords.first().map_or("", String::as_str);
                    let fq = if kw.is_empty() {
                        ent_title.clone()
                    } else {
                        format!("{ent_title} {kw}")
                    };
                    if !followups.iter().any(|x| x.eq_ignore_ascii_case(&fq)) {
                        followups.push(fq);
                        relevance_tests_used += 1;
                    }
                }
            }
            sub_questions.extend(followups.into_iter().take(max_followups));
        }
    }

    // 3. Execute Hybrid Local + HNSW Vector retrieval across all sub-questions and fuse prizes!
    let mut fused_scores: BTreeMap<NodeId, ScoredNode> = BTreeMap::new();
    let mut seed_prizes: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut best_conf = 0.0_f64;
    let mut any_grounded = false;
    let mut all_conflicts = Vec::new();

    // Sync explicit store embeddings into HNSW if present.
    if cfg.use_hnsw_vectors {
        engine.vector_index.sync_store_embeddings(store);
    }

    for sq in &sub_questions {
        let mut req = QueryRequest::current(sq, now).with_top_k(18);
        if let Some(ref agent) = cfg.agent_id {
            req = req.with_agent_id(agent.clone());
        }
        if let Some(ref proj) = cfg.project_scope {
            req = req.with_project_scope(proj.clone());
        }
        if !cfg.context_tags.is_empty() {
            req = req.with_tags(cfg.context_tags.clone());
        }
        let res = engine.search(store, &req);
        if !res.abstained {
            any_grounded = true;
            best_conf = best_conf.max(res.confidence);
        }
        for c in res.conflict_alerts {
            if !all_conflicts
                .iter()
                .any(|x: &crate::graph::ConflictAlert| x.slot_id == c.slot_id)
            {
                all_conflicts.push(c);
            }
        }
        for (rank, sn) in res.ranked.into_iter().enumerate() {
            let rrf_bonus = 0.12 / (10.0 + rank as f64);
            let prize = (sn.score + rrf_bonus).clamp(0.05, 1.25);
            let cur_p = seed_prizes.entry(sn.node_id).or_insert(0.0);
            *cur_p = (*cur_p + prize).min(1.5);
            fused_scores
                .entry(sn.node_id)
                .and_modify(|e| {
                    e.score = (e.score.max(sn.score) + 0.18 * sn.score.min(e.score)).min(1.6);
                })
                .or_insert(sn);
        }

        // Fuse HNSW dense vector hits via RRF when embeddings are indexed!
        if cfg.use_hnsw_vectors && !engine.vector_index.is_empty() {
            let qv = local_dense_embed(sq, engine.vector_index.dim());
            let vec_hits = engine.vector_index.search(&qv, 10, tuned_ef_search);
            for (rank, (nid, sim)) in vec_hits.into_iter().enumerate() {
                if sim < 0.25 {
                    continue;
                }
                let Some(node) = store.node(nid) else {
                    continue;
                };
                if node.status != NodeStatus::Active
                    || node.is_expired_at(now)
                    || !node.access.can_read(cfg.agent_id.as_deref())
                {
                    continue;
                }
                if let Some(ref proj) = cfg.project_scope
                    && let Some(ref ns) = node.project_scope
                    && !ns.eq_ignore_ascii_case("global")
                    && !ns.eq_ignore_ascii_case(proj)
                {
                    continue;
                }
                let v_score = (f64::from(sim) * 0.72 + 0.10 / (8.0 + rank as f64)).clamp(0.0, 1.0);
                any_grounded = true;
                best_conf = best_conf.max(v_score * 0.85);
                *seed_prizes.entry(nid).or_insert(0.0) += v_score * 0.65;
                fused_scores
                    .entry(nid)
                    .and_modify(|e| {
                        e.score = (e.score + 0.22 * v_score).min(1.6);
                    })
                    .or_insert(ScoredNode {
                        node_id: nid,
                        kind: node.kind,
                        score: v_score,
                        lexical_score: v_score,
                        ppr_score: 0.0,
                        actr_score: 0.5,
                        belief_score: node.opinion.projected_probability(),
                        bandit_score: 1.0,
                        pitfall_warnings: Vec::new(),
                    });
            }
        }
    }

    // In Global / Dual / Drift modes, inject top community key anchors as soft seeds if grounded!
    if matches!(mode_used, GraphRagMode::Global | GraphRagMode::Drift) && !community_hits.is_empty()
    {
        for (c_idx, rep) in community_hits.iter().take(4).enumerate() {
            let decay = 1.0 / (1.0 + 0.25 * c_idx as f64);
            for &(eid, _) in rep.key_entities.iter().take(2) {
                if let Some(node) = store.node(eid)
                    && node.status == NodeStatus::Active
                    && !node.is_expired_at(now)
                    && node.access.can_read(cfg.agent_id.as_deref())
                {
                    let bonus = 0.42 * decay;
                    *seed_prizes.entry(eid).or_insert(0.0) += bonus;
                    fused_scores.entry(eid).or_insert(ScoredNode {
                        node_id: eid,
                        kind: node.kind,
                        score: bonus,
                        lexical_score: 0.0,
                        ppr_score: bonus,
                        actr_score: 0.5,
                        belief_score: node.opinion.projected_probability(),
                        bandit_score: 1.0,
                        pitfall_warnings: Vec::new(),
                    });
                }
            }
        }
        if mode_used == GraphRagMode::Global {
            any_grounded = true;
            best_conf = best_conf.max(0.78);
        }
    }

    // Clean abstention when no query terms or communities grounded anything.
    if !any_grounded && fused_scores.is_empty() {
        return GraphRagResult {
            mode_used,
            sub_questions,
            community_hits: Vec::new(),
            communities_pruned,
            communities_expanded,
            relevance_tests_used,
            covariates: Vec::new(),
            citations_footer: String::new(),
            subgraph: SubgraphExtraction::default(),
            packed: ContextPacket {
                entries: Vec::new(),
                total_tokens: 0,
                token_budget: budget,
                objective_value: 0.0,
                conflict_alerts: Vec::new(),
                stable_prefix_hash: 0,
                stable_prefix_tokens: 0,
                tokens_saved_by_dedup: 0,
                rendered: String::new(),
            },
            rendered: String::new(),
            total_tokens: 0,
            confidence: 0.0,
            abstained: true,
        };
    }

    // 4. Extract connected PCST Steiner subgraph + PathRAG ascending-reliability relational chains!
    let subgraph = extract_pcst_and_paths(
        store,
        &seed_prizes,
        cfg.agent_id.as_deref(),
        now,
        cfg.subgraph,
    );

    // Promote PCST-discovered bridge nodes directly into the candidate pool so the packer
    // includes the missing multi-hop connective tissue!
    let bridge_score = (best_conf * 0.78).clamp(0.45, 0.92);
    for &bid in &subgraph.bridge_nodes {
        if let Some(node) = store.node(bid) {
            fused_scores
                .entry(bid)
                .and_modify(|e| {
                    e.score = e.score.max(bridge_score);
                })
                .or_insert(ScoredNode {
                    node_id: bid,
                    kind: node.kind,
                    score: bridge_score,
                    lexical_score: 0.0,
                    ppr_score: bridge_score,
                    actr_score: 0.5,
                    belief_score: node.opinion.projected_probability(),
                    bandit_score: 1.0,
                    pitfall_warnings: Vec::new(),
                });
        }
    }

    let mut ranked: Vec<ScoredNode> = fused_scores.into_values().collect();
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    ranked.truncate(28);

    // 4B. Extract structured temporal **Covariate Claims** bound to retrieved/subgraph nodes!
    let covariates = extract_covariate_claims(
        store,
        &ranked,
        &subgraph.selected_nodes,
        cfg.agent_id.as_deref(),
        now,
        6,
    );

    // 5. Partition `budget` cleanly between Header + Macro Themes + PathRAG Chains + Covariates +
    //    Packed Evidence + Verifiable `[Data: ...]` Citations Footer so `total_tokens <= cfg.token_budget`!
    let mut header = format!(
        "# AgentWiki Hybrid Graph+RAG [mode: `{}` | sub_queries: {} | pcst_bridges: {} | paths: {} | comm_pruned: {}]\n",
        mode_used.as_str(),
        sub_questions.len(),
        subgraph.bridge_nodes.len(),
        subgraph.paths.len(),
        communities_pruned
    );
    let header_tokens = estimate_tokens(&header);

    // 5A. Render Macro Community Synthesis section (Global / Dual / Drift).
    let comm_budget = match mode_used {
        GraphRagMode::Global => (budget.saturating_sub(header_tokens) * 72) / 100,
        GraphRagMode::Dual | GraphRagMode::Drift => {
            (budget.saturating_sub(header_tokens) * 32) / 100
        }
        GraphRagMode::Local | GraphRagMode::Auto => 0,
    };
    let mut comm_section = String::new();
    if comm_budget >= 32 && !community_hits.is_empty() {
        comm_section.push_str("\n## Global Thematic Communities (Attributed Hierarchy)\n");
        let mut used = estimate_tokens(&comm_section);
        for rep in &community_hits {
            let kws = rep
                .top_keywords
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let highlight = if let Some(r) = rep.key_risks.first() {
                format!("Risk: {r}")
            } else if let Some(c) = rep.key_claims.first() {
                format!("Fact: {c}")
            } else {
                rep.summary.clone()
            };
            let line = format!(
                "- [c{} L{} | {}n] **{}** ({}) — {}\n",
                rep.id,
                rep.level,
                rep.member_ids.len(),
                rep.title,
                kws,
                highlight
            );
            let lt = estimate_tokens(&line);
            if used + lt > comm_budget {
                break;
            }
            comm_section.push_str(&line);
            used += lt;
        }
    }
    let comm_tokens = estimate_tokens(&comm_section);

    // 5B. Render PathRAG Ascending-Reliability Relational Chains.
    let remaining_after_comm = budget.saturating_sub(header_tokens + comm_tokens);
    let path_budget = (remaining_after_comm * 25) / 100;
    let mut path_section = String::new();
    if path_budget >= 24 && !subgraph.paths.is_empty() {
        let full_paths = subgraph.render_paths_markdown();
        if estimate_tokens(&full_paths) <= path_budget {
            path_section.push('\n');
            path_section.push_str(&full_paths);
        } else {
            // Keep highest-reliability tail paths (ascending order preserved!) within `path_budget`.
            let header_p = "\n## Relational Reasoning Paths (Ascending Reliability)\n";
            let mut chosen_lines: Vec<String> = Vec::new();
            let mut used = estimate_tokens(header_p);
            for (i, path) in subgraph.paths.iter().enumerate().rev() {
                let mut line = format!("{}. [rel={:.2}] ", i + 1, path.reliability);
                for (idx, title) in path.titles.iter().enumerate() {
                    if idx > 0
                        && let Some(hop) = path.hops.get(idx - 1)
                    {
                        let _ = write!(line, " --[{}]--> ", hop.kind.as_str());
                    }
                    let _ = write!(line, "`{title}`");
                }
                line.push('\n');
                let lt = estimate_tokens(&line);
                if used + lt <= path_budget {
                    used += lt;
                    chosen_lines.push(line);
                }
            }
            if !chosen_lines.is_empty() {
                chosen_lines.reverse();
                path_section.push_str(header_p);
                for l in chosen_lines {
                    path_section.push_str(&l);
                }
            }
        }
    }
    let path_tokens = estimate_tokens(&path_section);

    // 5C. Render compact Covariate Claims section when structured claims exist.
    let cov_budget = budget
        .saturating_sub(header_tokens + comm_tokens + path_tokens)
        .min(120);
    let mut cov_section = String::new();
    if cov_budget >= 24 && !covariates.is_empty() {
        cov_section.push_str("\n## Covariate Claims (Bi-Temporal Grounded)\n");
        let mut used = estimate_tokens(&cov_section);
        for c in &covariates {
            let loc_str = c
                .source_loc
                .as_deref()
                .map_or_else(String::new, |l| format!(" @ `{l}`"));
            let line = format!(
                "- [{} {} p={:.2} t>={}] `{}` {} = `{}`{loc_str}\n",
                c.node_id, c.status, c.belief, c.valid_from, c.subject, c.predicate, c.value
            );
            let lt = estimate_tokens(&line);
            if used + lt > cov_budget {
                break;
            }
            cov_section.push_str(&line);
            used += lt;
        }
    }
    let cov_tokens = estimate_tokens(&cov_section);

    // 5D. Pack Grounded Passages & Hypergraph Nodes with remaining budget via CELF Packer!
    let used_so_far = header_tokens + comm_tokens + path_tokens + cov_tokens;
    let pack_budget = budget.saturating_sub(used_so_far + 28);
    let synth_retrieval = RetrievalResult {
        ranked,
        conflict_alerts: all_conflicts,
        confidence: best_conf,
        abstained: false,
    };
    let packed = if pack_budget >= 32 {
        pack_context_for_agent(
            store,
            &engine.lexical,
            &synth_retrieval,
            PackerConfig::with_budget(pack_budget),
            cfg.agent_id.as_deref(),
        )
    } else {
        ContextPacket {
            entries: Vec::new(),
            total_tokens: 0,
            token_budget: pack_budget,
            objective_value: 0.0,
            conflict_alerts: synth_retrieval.conflict_alerts,
            stable_prefix_hash: 0,
            stable_prefix_tokens: 0,
            tokens_saved_by_dedup: 0,
            rendered: String::new(),
        }
    };

    // Build verifiable GraphRAG inline provenance citation footer (`[Data: Nodes (...); Communities (...); Claims (...)]`).
    let citations_footer = build_verifiable_citations_footer(&packed, &community_hits, &covariates);

    // Assemble final rendered packet strictly <= cfg.token_budget!
    header.push_str(&comm_section);
    header.push_str(&path_section);
    header.push_str(&cov_section);
    if !packed.rendered.is_empty()
        && estimate_tokens(&header) + estimate_tokens(&packed.rendered) <= budget
    {
        header.push('\n');
        header.push_str(&packed.rendered);
    }
    if !citations_footer.is_empty()
        && estimate_tokens(&header) + estimate_tokens(&citations_footer) + 2 <= budget
    {
        header.push('\n');
        header.push_str(&citations_footer);
        header.push('\n');
    }
    let total_tokens = estimate_tokens(&header);

    GraphRagResult {
        mode_used,
        sub_questions,
        community_hits,
        communities_pruned,
        communities_expanded,
        relevance_tests_used,
        covariates,
        citations_footer,
        subgraph,
        packed,
        rendered: header,
        total_tokens,
        confidence: best_conf.clamp(0.0, 1.0),
        abstained: false,
    }
}

fn extract_covariate_claims(
    store: &HypergraphStore,
    ranked: &[ScoredNode],
    subgraph_nodes: &[NodeId],
    agent_id: Option<&str>,
    now: Timestamp,
    limit: usize,
) -> Vec<CovariateClaim> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    let cand_ids = ranked
        .iter()
        .map(|s| s.node_id)
        .chain(subgraph_nodes.iter().copied());

    for nid in cand_ids {
        if !seen.insert(nid) {
            continue;
        }
        let Some(node) = store.node(nid) else {
            continue;
        };
        if node.is_expired_at(now) || !node.access.can_read(agent_id) {
            continue;
        }
        let Some(ref claim) = node.claim_key else {
            continue;
        };
        let belief = node.opinion.projected_probability();
        let status = match node.status {
            NodeStatus::Disputed => "DISPUTED",
            NodeStatus::Superseded | NodeStatus::Archived => "HISTORICAL",
            _ if belief >= 0.85 => "VERIFIED",
            _ => "SUPPORTED",
        };
        out.push(CovariateClaim {
            node_id: nid,
            subject: claim.subject.clone(),
            predicate: claim.predicate.clone(),
            value: claim.value.clone(),
            status,
            belief,
            valid_from: node.temporal.valid_from.raw(),
            source_loc: node.source_loc.clone(),
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

fn build_verifiable_citations_footer(
    packed: &ContextPacket,
    communities: &[CommunityReport],
    covariates: &[CovariateClaim],
) -> String {
    let mut parts = Vec::new();
    if !packed.entries.is_empty() {
        let nodes: Vec<String> = packed
            .entries
            .iter()
            .take(8)
            .map(|e| e.node_id.to_string())
            .collect();
        parts.push(format!("Nodes ({})", nodes.join(", ")));
    }
    if !communities.is_empty() {
        let comms: Vec<String> = communities
            .iter()
            .take(5)
            .map(|c| format!("c{}", c.id))
            .collect();
        parts.push(format!("Communities ({})", comms.join(", ")));
    }
    if !covariates.is_empty() {
        let claims: Vec<String> = covariates
            .iter()
            .take(6)
            .map(|c| c.node_id.to_string())
            .collect();
        parts.push(format!("Claims ({})", claims.join(", ")));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("[Data: {}]", parts.join("; "))
    }
}

fn get_or_build_community_hierarchy<'a>(
    store: &HypergraphStore,
    engine: &'a mut RetrievalEngine,
    agent_id: Option<&str>,
    now: Timestamp,
    cfg: CommunityConfig,
) -> &'a CommunityHierarchy {
    let rev = store.revision();
    let agent_key = agent_id.map(ToString::to_string);
    let valid_cache = engine.community_cache.as_ref().is_some_and(|c| {
        c.revision == rev
            && c.agent_id == agent_key
            && c.next_expiry.is_none_or(|exp| now.raw() < exp.raw())
    });
    if !valid_cache {
        let next_expiry = store
            .nodes()
            .filter_map(|n| n.expires_at)
            .filter(|exp| exp.raw() > now.raw())
            .min();
        // Fast incremental delta community patching (`graphrag-rs` `delta_computation`):
        // if an existing cache matches the same RBAC agent view, patch ONLY added/removed nodes
        // in O(k * deg) instead of running a full Louvain rebuild!
        let can_patch = engine.community_cache.as_ref().is_some_and(|c| {
            c.agent_id == agent_key && c.next_expiry.is_none_or(|exp| now.raw() < exp.raw())
        });
        if can_patch && let Some(ref mut cached) = engine.community_cache {
            let _ = cached
                .hierarchy
                .apply_incremental_delta(store, agent_id, now, cfg);
            cached.revision = rev;
            cached.next_expiry = next_expiry;
        } else {
            let hierarchy = build_attributed_community_hierarchy(store, agent_id, now, cfg);
            engine.community_cache = Some(crate::retrieval::cognitive::CachedCommunityHierarchy {
                revision: rev,
                agent_id: agent_key,
                next_expiry,
                hierarchy,
            });
        }
    }
    &engine
        .community_cache
        .as_ref()
        .expect("community cache populated")
        .hierarchy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::{ChunkerConfig, ingest_document_graph_rag};
    use crate::model::SourceTrust;

    #[test]
    fn hybrid_graph_rag_supports_local_global_drift_and_compound_decomposition() {
        let mut store = HypergraphStore::new();
        let mut engine = RetrievalEngine::default();
        let now = Timestamp(100);
        let ccfg = ChunkerConfig {
            target_tokens: 90,
            min_doc_tokens_to_chunk: 20,
            ..ChunkerConfig::default()
        };

        let _ = ingest_document_graph_rag(
            &mut store,
            "Payments Service Spec",
            "## Retry Policy\n`PaymentGateway` retries 503 responses up to 3 times with exponential jitter.\n\n\
             ## Outage Risk\nTimeout misconfiguration in `PaymentGateway` risks saturating `PgBouncer` pools.",
            Some("docs/payments.md"),
            &["payments".to_string()],
            None,
            SourceTrust::HumanSpec,
            now,
            ccfg,
        )
        .expect("pay");

        let _ = ingest_document_graph_rag(
            &mut store,
            "Billing Worker Spec",
            "## Retry Policy\n`BillingWorker` uses fixed 5-second backoff with dead-letter queue spillover.\n\n\
             ## Pool Risk\nLong transactions inside `BillingWorker` contend on `PgBouncer` session slots.",
            Some("docs/billing.md"),
            &["billing".to_string()],
            None,
            SourceTrust::HumanSpec,
            Timestamp(110),
            ccfg,
        )
        .expect("bill");

        let _ = ingest_document_graph_rag(
            &mut store,
            "Auth Service Spec",
            "## Token Security Risk\n`OAuthBroker` rotates signing keys every 24h; missing grace window causes auth failures.",
            Some("docs/auth.md"),
            &["auth".to_string()],
            None,
            SourceTrust::HumanSpec,
            Timestamp(120),
            ccfg,
        )
        .expect("auth");

        // 1. Compound comparison query decomposes cleanly and discovers `PgBouncer` bridge!
        let cmp = run_graph_rag(
            &store,
            &mut engine,
            "Compare PaymentGateway vs BillingWorker retry policy",
            now,
            &GraphRagConfig {
                mode: GraphRagMode::Auto,
                token_budget: 700,
                ..GraphRagConfig::default()
            },
        );
        assert_eq!(cmp.sub_questions.len(), 2);
        assert!(!cmp.abstained);
        assert!(cmp.rendered.contains("PaymentGateway"));
        assert!(cmp.rendered.contains("BillingWorker"));

        // 2. Global search surfaces macro risks across multiple domains!
        let glob = run_graph_rag(
            &store,
            &mut engine,
            "What are the primary risks across all domains?",
            now,
            &GraphRagConfig {
                mode: GraphRagMode::Global,
                token_budget: 800,
                ..GraphRagConfig::default()
            },
        );
        assert_eq!(glob.mode_used, GraphRagMode::Global);
        assert!(glob.community_hits.len() >= 2);
        assert!(glob.rendered.contains("Global Thematic Communities"));
    }
}
