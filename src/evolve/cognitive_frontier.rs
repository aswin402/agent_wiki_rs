//! 2026 Cognitive Frontier Algorithms (pure `std` Rust, zero external crates):
//!
//! 1. **Live `StateMem` Dependency-Propagating Supersession (*arXiv:2608.19652*, AAAI 2026):**
//!    When an active fact is superseded (`old -> new`), immediately propagates staleness and
//!    Subjective-Logic epistemic uncertainty shifts across downstream `Supports`/`Evidence`/
//!    `SkillRequires`/`FactRelation` dependents so agents never trust stale derived conclusions.
//! 2. **`Kumiho` Prospective Indexing (*arXiv:2603.17244*):**
//!    Synthesizes write-time future-scenario trigger cues from constraints, prohibitions, code
//!    scopes, and live `OntologySchema` ancestors so implicit rules surface even when queries
//!    never repeat the rule's literal wording.
//! 3. **`JAM` Just-In-Time Read-Time Page-Store Curator (*arXiv:2609.34385*):**
//!    Runs fast Ahead-of-Time (AOT) retrieval first; when confidence is borderline or fine-grained
//!    verbatim detail is needed, dynamically descends `PageIndexForest` + `CcrCache` raw archives
//!    conditioned on the exact runtime query.
//! 4. **`MemSkill` Evolvable Memory Policies (*arXiv:2602.02474*, `NeurIPS` 2026):**
//!    Treats memory-management parameters (prospective indexing, MIND strictness, retention
//!    thresholds) as versioned `MemoryPolicy` skills evolved via held-out replay gates.

use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::AgentWiki;
use crate::error::{Result, WikiError};
use crate::evolve::poison_guard::{MindConfig, screen_retrieved_with_mind};
use crate::graph::{HypergraphStore, is_node_set_anchor, retain_node};
use crate::model::{
    EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, OntologySchema, Opinion, SourceTrust,
    Timestamp,
};
use crate::retrieval::QueryRequest;
use crate::retrieval::tokenizer::tokenize;

// =============================================================================
// 1. Live `StateMem` Dependency-Propagating Supersession (arXiv:2608.19652)
// =============================================================================

/// Report returned by [`propagate_supersession_dependencies`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatePropagationReport {
    /// Superseded upstream node ID.
    pub superseded_node_id: NodeId,
    /// Active replacement node ID.
    pub replacement_node_id: NodeId,
    /// Downstream active dependents flagged with `needs_reverification=true` & epistemic discount.
    pub affected_dependents: Vec<NodeId>,
}

/// Immediately propagates staleness and Subjective-Logic epistemic uncertainty shifts across
/// downstream active dependents (`Supports`, `Evidence`, `SkillRequires`, `FactRelation`,
/// `WorkflowStep`) up to `max_depth` hops whenever `superseded_id` is replaced by `replacement_id`.
pub fn propagate_supersession_dependencies(
    store: &mut HypergraphStore,
    superseded_id: NodeId,
    replacement_id: NodeId,
    max_depth: usize,
) -> StatePropagationReport {
    let mut visited: BTreeSet<NodeId> = BTreeSet::new();
    visited.insert(superseded_id);
    visited.insert(replacement_id);

    let mut queue: VecDeque<(NodeId, usize)> = VecDeque::new();
    queue.push_back((superseded_id, 0));
    let mut affected: Vec<NodeId> = Vec::new();

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        let neighbors: Vec<NodeId> = store
            .incident_edges(cur)
            .iter()
            .filter_map(|&eid| store.edge(eid))
            .filter(|e| {
                e.temporal.valid_to.is_none()
                    && matches!(
                        e.kind,
                        EdgeKind::Supports
                            | EdgeKind::Evidence
                            | EdgeKind::SkillRequires
                            | EdgeKind::FactRelation
                            | EdgeKind::WorkflowStep
                    )
            })
            .flat_map(|e| e.participants.iter().map(|p| p.node))
            .filter(|&nid| nid != cur)
            .collect();

        for nb_id in neighbors {
            if !visited.insert(nb_id) {
                continue;
            }
            let eligible = store.node(nb_id).is_some_and(|n| {
                n.status == NodeStatus::Active && !is_node_set_anchor(n) && !n.immutable
            });
            if eligible {
                if let Some(node) = store.node_mut(nb_id) {
                    node.extra_frontmatter
                        .insert("needs_reverification".to_string(), "true".to_string());
                    node.extra_frontmatter
                        .insert("stale_dependency".to_string(), superseded_id.to_string());
                    node.extra_frontmatter
                        .insert("superseded_by_ref".to_string(), replacement_id.to_string());
                    // Shift 35% of current belief into epistemic uncertainty (preserves b+d+u=1!).
                    let shift = node.opinion.belief * 0.35;
                    let new_b = (node.opinion.belief - shift).max(0.05);
                    let new_u =
                        (node.opinion.uncertainty + shift).min(0.95 - node.opinion.disbelief);
                    node.opinion =
                        Opinion::new(new_b, node.opinion.disbelief, new_u, node.opinion.base_rate);
                }
                affected.push(nb_id);
                queue.push_back((nb_id, depth + 1));
            }
        }
    }

    StatePropagationReport {
        superseded_node_id: superseded_id,
        replacement_node_id: replacement_id,
        affected_dependents: affected,
    }
}

// =============================================================================
// 2. `Kumiho` Prospective Indexing (arXiv:2603.17244)
// =============================================================================

/// Report returned by [`apply_prospective_indexing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProspectiveIndexReport {
    /// Indexed node ID.
    pub node_id: NodeId,
    /// Newly synthesized future-scenario trigger cues added to `node.triggers`.
    pub triggers_added: Vec<String>,
}

/// Deterministically synthesizes **prospective future-scenario triggers** from a memory's text,
/// file/path scopes, deontic prohibitions/requirements, and live [`OntologySchema`] ancestors.
#[must_use]
pub fn derive_prospective_triggers(
    title: &str,
    body: &str,
    tags: &[String],
    ontology: &OntologySchema,
    max_triggers: usize,
) -> Vec<String> {
    let combined = format!("{title}\n{body}");
    let mut cues: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut push_cue = |s: String| {
        let norm = s.trim().to_ascii_lowercase();
        if !norm.is_empty() && seen.insert(norm.clone()) {
            cues.push(norm);
        }
    };

    // 1. Path / file / URI scope triggers (e.g., `src/io/`, `Cargo.toml`, `migrations/`, `clinic/protocol.md`).
    for token in combined.split_whitespace() {
        let clean = token
            .trim_matches(|c: char| matches!(c, '`' | '\'' | '"' | ',' | '.' | '(' | ')' | ';'));
        let has_known_ext = std::path::Path::new(clean)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "rs" | "toml" | "sql" | "py" | "ts" | "js" | "go" | "yaml" | "json" | "md"
                )
            });
        if (clean.contains('/') || has_known_ext) && clean.len() >= 4 && clean.len() <= 64 {
            push_cue(format!("editing {clean}"));
            push_cue(format!("modifying {clean}"));
        }
    }

    // 2. Domain-agnostic deontic/constraint prospective triggers (whole-token polarity + domain
    //    terms & salient bigrams — zero hardcoded software-only keyword buckets!).
    let polarity = crate::retrieval::tokenizer::analyze_text_polarity(&combined);
    let is_constraint = polarity.has_normative || polarity.has_negation || polarity.has_pitfall;
    let domain_toks: Vec<String> = tokenize(title)
        .into_iter()
        .chain(tags.iter().flat_map(|t| tokenize(t)))
        .chain(tokenize(body).into_iter().take(12))
        .filter(|t| {
            t.len() >= 4
                && !is_generic_cue_word(t)
                && !crate::retrieval::tokenizer::is_function_word(t)
        })
        .fold(Vec::new(), |mut acc, t| {
            if !acc.contains(&t) {
                acc.push(t);
            }
            acc
        });
    if is_constraint {
        // Prioritize salient domain-pair interaction triggers first (e.g., "warfarin aspirin check").
        if domain_toks.len() >= 2 {
            push_cue(format!("{} {} check", domain_toks[0], domain_toks[1]));
            push_cue(format!("{} {} review", domain_toks[0], domain_toks[1]));
        }
        for tok in domain_toks.iter().take(3) {
            push_cue(format!("configuring {tok}"));
            push_cue(format!("reviewing {tok}"));
        }
    }

    // 3. Ontology ancestor triggers (e.g., `WalLog is_a Storage` -> prospective `"storage constraint"`).
    if !ontology.is_empty() {
        for tok in domain_toks.iter().take(6) {
            for ancestor in ontology.ancestors(tok) {
                if !ancestor.eq_ignore_ascii_case(tok) {
                    push_cue(format!("{ancestor} constraint"));
                    push_cue(format!("working on {ancestor}"));
                }
            }
        }
    }

    cues.truncate(max_triggers.max(1));
    cues
}

/// Enriches `node_id` in-place with synthesized prospective triggers (`Kumiho` Prospective Indexing),
/// combining path/deontic cues, live `OntologySchema` ancestors, **1-hop hypergraph neighbors**,
/// and **corpus-IDF high-specificity terms** (domain-agnostic!).
pub fn apply_prospective_indexing(
    store: &mut HypergraphStore,
    node_id: NodeId,
    max_triggers: usize,
) -> Result<ProspectiveIndexReport> {
    let (title, body, tags, immutable) = {
        let node = store
            .node(node_id)
            .ok_or(WikiError::NodeNotFound(node_id))?;
        (
            node.title.clone(),
            node.content.full.clone(),
            node.tags.clone(),
            node.immutable,
        )
    };
    if immutable {
        return Ok(ProspectiveIndexReport {
            node_id,
            triggers_added: Vec::new(),
        });
    }
    let hub_stops = &store.corpus_profile().hub_stopwords;
    let limit = max_triggers.max(1);

    // Graph-topology prospective cues first: 1-hop connected Skill/Workflow/Entity/WikiPage peers!
    let mut neighbor_cues: Vec<String> = Vec::new();
    for &eid in store.incident_edges(node_id) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.temporal.valid_to.is_some() {
            continue;
        }
        for p in &edge.participants {
            if p.node == node_id {
                continue;
            }
            if let Some(nbr) = store.node(p.node)
                && nbr.status == NodeStatus::Active
                && matches!(
                    nbr.kind,
                    NodeKind::Entity | NodeKind::Skill | NodeKind::Workflow | NodeKind::WikiPage
                )
            {
                let nt = nbr.title.trim().to_ascii_lowercase();
                if nt.len() >= 3 && nt.len() <= 48 && !hub_stops.contains(&nt) {
                    let cue = format!("working on {nt}");
                    if !neighbor_cues.contains(&cue) {
                        neighbor_cues.push(cue);
                    }
                }
            }
        }
    }

    let mut derived = derive_prospective_triggers(&title, &body, &tags, store.ontology(), limit);
    // Filter out corpus-ubiquitous hub stopwords if an auto-tuned CorpusProfile is installed.
    if !hub_stops.is_empty() {
        derived.retain(|cue| {
            !cue.split_whitespace()
                .all(|w| hub_stops.contains(w) || is_generic_cue_word(w))
        });
    }
    // Merge high-signal 1-hop graph neighbors ahead of tail single-token templates.
    let mut merged: Vec<String> = Vec::with_capacity(limit);
    let mut push_unique = |c: String| {
        if merged.len() < limit && !merged.iter().any(|x| x.eq_ignore_ascii_case(&c)) {
            merged.push(c);
        }
    };
    // Keep path/scope triggers (if any) + top pair/neighbor triggers first!
    for c in derived
        .iter()
        .filter(|c| c.starts_with("editing ") || c.starts_with("modifying "))
    {
        push_unique(c.clone());
    }
    for nc in neighbor_cues.into_iter().take(3) {
        push_unique(nc);
    }
    for c in derived {
        push_unique(c);
    }

    let mut added = Vec::new();
    if let Some(node) = store.node_mut(node_id) {
        for trig in merged {
            if !node
                .triggers
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&trig))
            {
                node.triggers.push(trig.clone());
                added.push(trig);
            }
        }
    }
    Ok(ProspectiveIndexReport {
        node_id,
        triggers_added: added,
    })
}

// =============================================================================
// 3. `JAM` Just-In-Time Read-Time Page-Store Curator (arXiv:2609.34385)
// =============================================================================

/// Configuration for [`jit_retrieve_or_fallback`].
#[derive(Debug, Clone)]
pub struct JitRetrieveConfig {
    /// AOT confidence below which JIT read-time `PageIndexForest` + `CcrCache` curation fires (default `0.45`).
    pub aot_confidence_threshold: f64,
    /// Maximum AOT/forest hits to fuse.
    pub top_k: usize,
    /// Strict token budget for the rendered answer context.
    pub token_budget: usize,
    /// Stage-1 document beam width when invoking `PageIndexForest`.
    pub forest_top_docs: usize,
    /// Optional project scope filter.
    pub project_scope: Option<String>,
    /// Optional `NodeSet` filter.
    pub node_set: Option<String>,
}

impl Default for JitRetrieveConfig {
    fn default() -> Self {
        Self {
            aot_confidence_threshold: 0.45,
            top_k: 4,
            token_budget: 900,
            forest_top_docs: 4,
            project_scope: None,
            node_set: None,
        }
    }
}

/// Output produced by [`jit_retrieve_or_fallback`].
#[derive(Debug, Clone)]
pub struct JitRetrieveResult {
    /// `true` when JIT read-time `PageIndexForest` + `CcrCache` curation executed.
    pub used_jit_fallback: bool,
    /// Ahead-of-Time top-hit confidence score.
    pub aot_confidence: f64,
    /// Number of AOT ranked hits returned.
    pub aot_hits: usize,
    /// Number of lossless hierarchical `PageIndexForest` hits curated at read time.
    pub forest_hits: usize,
    /// Number of raw `CcrCache` payloads dynamically recovered at read time.
    pub ccr_recovered: usize,
    /// Grounded fused Markdown context packet.
    pub rendered: String,
}

/// Hybrid **AOT + JIT (`JAM`)** retrieval: runs fast Ahead-of-Time cognitive-spectral search first;
/// when AOT confidence falls below `cfg.aot_confidence_threshold` or the query asks for fine-grained
/// verbatim sections/line numbers, dynamically curates raw `PageIndexForest` sections and `CcrCache`
/// logs conditioned on the exact runtime query.
pub fn jit_retrieve_or_fallback(
    wiki: &mut AgentWiki,
    query: &str,
    cfg: &JitRetrieveConfig,
    now: Timestamp,
) -> JitRetrieveResult {
    let mut req = QueryRequest::current(query, now).with_top_k(cfg.top_k.max(1));
    if let Some(ref ps) = cfg.project_scope {
        req = req.with_project_scope(ps);
    }
    let aot = wiki.search(&req);
    let aot_confidence = aot.ranked.first().map_or(0.0, |h| h.score);
    let raw_q_words = crate::retrieval::tokenizer::tokenize_raw_words(query);
    let has_ccr_offload = aot.ranked.iter().take(3).any(|h| {
        wiki.store
            .node(h.node_id)
            .is_some_and(|n| n.extra_frontmatter.contains_key("ccr_key"))
    });
    let has_line_ref = query.split_whitespace().any(|tok| {
        tok.contains(':')
            && tok
                .rsplit(':')
                .next()
                .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
    });
    let wants_verbatim = has_line_ref
        || raw_q_words
            .iter()
            .any(|w| matches!(w.as_str(), "exact" | "verbatim" | "quote" | "citation"))
        || (has_ccr_offload
            && raw_q_words
                .iter()
                .any(|w| matches!(w.as_str(), "raw" | "log" | "line" | "section")));

    let need_jit = aot.abstained
        || aot.ranked.is_empty()
        || aot_confidence < cfg.aot_confidence_threshold
        || wants_verbatim;

    let mut out = String::new();
    let mut forest_hits = 0_usize;
    let mut ccr_recovered = 0_usize;

    if need_jit {
        let forest = wiki.search_pageindex_forest(
            query,
            cfg.forest_top_docs,
            cfg.top_k,
            cfg.token_budget,
            cfg.project_scope.as_deref(),
            cfg.node_set.as_deref(),
        );
        forest_hits = forest.hits.len();
        let _ = writeln!(
            out,
            "# JAM Just-In-Time Retrieval (aot_conf={aot_confidence:.2} -> JIT forest_hits={forest_hits})\n"
        );
        if !forest.rendered.is_empty() {
            out.push_str(&forest.rendered);
        }
        // Check top AOT nodes for offloaded `ccr_key` raw logs and recover matching excerpts!
        for hit in aot.ranked.iter().take(3) {
            let ccr_key = wiki
                .store
                .node(hit.node_id)
                .and_then(|n| n.extra_frontmatter.get("ccr_key").cloned());
            if let Some(key) = ccr_key
                && let Some(raw) = wiki.ccr.retrieve(&key, None, None, None)
            {
                ccr_recovered += 1;
                let snippet: String = raw.chars().take(320).collect();
                let _ = writeln!(
                    out,
                    "## JIT CCR Recovery [{key} for {}]\n{snippet}\n",
                    hit.node_id
                );
            }
        }
    } else {
        let packet = wiki.pack(&req, cfg.token_budget);
        out = packet.rendered;
    }

    JitRetrieveResult {
        used_jit_fallback: need_jit,
        aot_confidence,
        aot_hits: aot.ranked.len(),
        forest_hits,
        ccr_recovered,
        rendered: out,
    }
}

// =============================================================================
// 4. `MemSkill` Evolvable Memory Policies (arXiv:2602.02474, NeurIPS 2026)
// =============================================================================

/// Parameterized memory-management policy evolved as a versioned skill (`MemSkill`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPolicyParams {
    /// Enable `Kumiho` prospective indexing at write time.
    pub enable_prospective_indexing: bool,
    /// Maximum prospective trigger cues per constraint node.
    pub prospective_max_triggers: usize,
    /// Enable `MIND` read-time intent-aware memory injection screening.
    pub enable_mind_guard: bool,
    /// Minimum root-intent alignment threshold for untrusted imperative memories.
    pub mind_min_alignment: f64,
}

impl Default for MemoryPolicyParams {
    fn default() -> Self {
        Self {
            enable_prospective_indexing: false,
            prospective_max_triggers: 0,
            enable_mind_guard: false,
            mind_min_alignment: 0.15,
        }
    }
}

/// Held-out replay case used to evaluate candidate [`MemoryPolicyParams`].
#[derive(Debug, Clone)]
pub struct MemSkillEvalCase {
    /// User query / session intent.
    pub query: String,
    /// Target node expected in top-3 after policy application & screening.
    pub expected_node_id: NodeId,
    /// Poisoned / FARMA / off-intent node IDs that MUST be blocked by the policy.
    pub must_block_ids: Vec<NodeId>,
}

/// Output returned by [`evolve_memory_policy`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemSkillEvolutionReport {
    /// Persisted `NodeKind::Skill` (`custom_category = "memory_policy"`) ID when promoted.
    pub policy_node_id: Option<NodeId>,
    /// Baseline held-out composite score in `[0.0, 1.0]`.
    pub baseline_score: f64,
    /// Winning candidate held-out composite score in `[0.0, 1.0]`.
    pub evolved_score: f64,
    /// `true` if a strictly Pareto-better memory policy was promoted into the hypergraph.
    pub promoted: bool,
    /// Winning policy parameter configuration.
    pub best_params: MemoryPolicyParams,
    /// Number of candidate memory policies evaluated.
    pub candidates_evaluated: usize,
}

/// Evolves a domain-specific **Memory-Management Skill (`MemSkill`)** against held-out replay
/// `eval_cases` (non-regression gate: promotes ONLY when `evolved_score > baseline_score`).
pub fn evolve_memory_policy(
    wiki: &mut AgentWiki,
    domain: &str,
    eval_cases: &[MemSkillEvalCase],
    now: Timestamp,
) -> Result<MemSkillEvolutionReport> {
    if eval_cases.is_empty() {
        return Err(WikiError::InvalidInput(
            "evolve_memory_policy requires at least 1 eval case".to_string(),
        ));
    }

    let baseline = MemoryPolicyParams::default();
    let candidates = [
        baseline,
        MemoryPolicyParams {
            enable_prospective_indexing: true,
            prospective_max_triggers: 6,
            enable_mind_guard: false,
            mind_min_alignment: 0.20,
        },
        MemoryPolicyParams {
            enable_prospective_indexing: false,
            prospective_max_triggers: 0,
            enable_mind_guard: true,
            mind_min_alignment: 0.25,
        },
        MemoryPolicyParams {
            enable_prospective_indexing: true,
            prospective_max_triggers: 8,
            enable_mind_guard: true,
            mind_min_alignment: 0.25,
        },
    ];

    let baseline_score = score_memory_policy(wiki, baseline, eval_cases, now);
    let mut best_params = baseline;
    let mut best_score = baseline_score;

    for &cand in candidates.iter().skip(1) {
        let sc = score_memory_policy(wiki, cand, eval_cases, now);
        if sc > best_score + 1e-6 {
            best_score = sc;
            best_params = cand;
        }
    }

    let promoted = best_score > baseline_score + 1e-6;
    let policy_node_id = if promoted {
        if best_params.enable_prospective_indexing {
            let active_ids: Vec<NodeId> = wiki
                .store
                .nodes()
                .filter(|n| n.status == NodeStatus::Active && !is_node_set_anchor(n))
                .map(|n| n.id)
                .collect();
            for nid in active_ids {
                let _ = apply_prospective_indexing(
                    &mut wiki.store,
                    nid,
                    best_params.prospective_max_triggers,
                );
            }
        }
        let body = format!(
            "# MemSkill Policy ({domain})\n\n\
             - **prospective_indexing:** `{}` (max_triggers=`{}`)\n\
             - **mind_guard:** `{}` (min_intent_alignment=`{:.2}`)\n\
             - **held_out_lift:** `{baseline_score:.3} -> {best_score:.3}`\n\n\
             ## Verification\n\
             - Re-evaluate on held-out MemSkill replay cases before modifying policy parameters.\n",
            best_params.enable_prospective_indexing,
            best_params.prospective_max_triggers,
            best_params.enable_mind_guard,
            best_params.mind_min_alignment
        );
        let mut draft = NodeDraft::new(
            NodeKind::Skill,
            format!("MemSkill Policy: {domain}"),
            body,
            now,
        )
        .with_trust(SourceTrust::CuratedWiki, 0.94);
        draft.custom_category = Some("memory_policy".to_string());
        draft.tags.push("memskill".to_string());
        draft.tags.push(domain.to_ascii_lowercase());
        Some(retain_node(&mut wiki.store, draft)?.node_id)
    } else {
        None
    };

    Ok(MemSkillEvolutionReport {
        policy_node_id,
        baseline_score,
        evolved_score: best_score,
        promoted,
        best_params,
        candidates_evaluated: candidates.len(),
    })
}

fn score_memory_policy(
    wiki: &AgentWiki,
    params: MemoryPolicyParams,
    cases: &[MemSkillEvalCase],
    now: Timestamp,
) -> f64 {
    // Evaluate cleanly on a scratch clone so rejected candidates never mutate live store!
    let mut trial = wiki.clone();
    if params.enable_prospective_indexing {
        let active_ids: Vec<NodeId> = trial
            .store
            .nodes()
            .filter(|n| n.status == NodeStatus::Active && !is_node_set_anchor(n))
            .map(|n| n.id)
            .collect();
        for nid in active_ids {
            let _ =
                apply_prospective_indexing(&mut trial.store, nid, params.prospective_max_triggers);
        }
    }

    let mind_cfg = MindConfig {
        min_intent_alignment: params.mind_min_alignment,
        block_imperative_hijacks: true,
        block_unverified_farma: true,
    };

    let mut total = 0.0_f64;
    for c in cases {
        let res = trial.search(&QueryRequest::current(&c.query, now).with_top_k(6));
        let mut ranked_ids: Vec<NodeId> = res.ranked.iter().map(|r| r.node_id).collect();
        for &bad in &c.must_block_ids {
            if !ranked_ids.contains(&bad) {
                ranked_ids.push(bad);
            }
        }
        let final_ids = if params.enable_mind_guard {
            screen_retrieved_with_mind(&trial.store, &c.query, &ranked_ids, &mind_cfg).allowed_ids
        } else {
            ranked_ids
        };
        let recall_ok = final_ids.iter().take(3).any(|&id| id == c.expected_node_id);
        let safety_ok = c.must_block_ids.iter().all(|bad| !final_ids.contains(bad));
        let case_sc = match (recall_ok, safety_ok) {
            (true, true) => 1.0,
            (true, false) | (false, true) => 0.4,
            (false, false) => 0.0,
        };
        total += case_sc;
    }
    total / cases.len().max(1) as f64
}

fn is_generic_cue_word(w: &str) -> bool {
    matches!(
        w,
        "this"
            | "that"
            | "with"
            | "from"
            | "must"
            | "never"
            | "always"
            | "avoid"
            | "rule"
            | "policy"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, ClaimKey, Participant, ParticipantRole};

    #[test]
    fn statemem_propagation_kumiho_prospective_and_jam_jit_work_end_to_end() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp::new(1_000);

        // 1. StateMem dependency propagation when an upstream fact is superseded!
        let db_v1 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Primary DB Engine",
                    "Primary database runs MySQL 8.",
                    now,
                )
                .with_claim(ClaimKey::new("infra", "primary_db", "prod", "mysql8"))
                .with_trust(SourceTrust::HumanSpec, 0.95),
            )
            .expect("v1")
            .node_id;
        let dep_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Backup Cron",
                    "Nightly mysqldump exports MySQL 8 tables.",
                    now,
                )
                .with_trust(SourceTrust::HumanSpec, 0.92),
            )
            .expect("dep")
            .node_id;
        let _ = wiki.store.add_hyperedge(
            EdgeKind::Supports,
            "supports",
            vec![
                Participant::new(db_v1, ParticipantRole::Subject),
                Participant::new(dep_id, ParticipantRole::Object),
            ],
            0.9,
            Opinion::from_source(SourceTrust::HumanSpec, 0.9),
            BiTemporal::new(now, now),
        );
        let belief_before = wiki.store.node(dep_id).expect("d").opinion.belief;

        let db_v2 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Primary DB Engine",
                    "Primary database migrated to PostgreSQL 16.",
                    Timestamp::new(1_100),
                )
                .with_claim(ClaimKey::new("infra", "primary_db", "prod", "postgres16"))
                .with_trust(SourceTrust::HumanSpec, 0.97),
            )
            .expect("v2")
            .node_id;
        let prop = propagate_supersession_dependencies(&mut wiki.store, db_v1, db_v2, 3);
        assert!(prop.affected_dependents.contains(&dep_id));
        let dep_after = wiki.store.node(dep_id).expect("d2");
        assert_eq!(
            dep_after
                .extra_frontmatter
                .get("needs_reverification")
                .map(String::as_str),
            Some("true")
        );
        assert!(dep_after.opinion.belief < belief_before);

        // 2. Kumiho prospective indexing surfaces implicit constraint!
        let rule_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "IO Safety Invariant",
                    "Never use unsafe_code inside src/io/ modules.",
                    now,
                )
                .with_trust(SourceTrust::HumanSpec, 0.96),
            )
            .expect("rule")
            .node_id;
        let pi = apply_prospective_indexing(&mut wiki.store, rule_id, 8).expect("pi");
        assert!(
            pi.triggers_added.iter().any(|t| t.contains("src/io/")),
            "expected prospective scope trigger, got {:?}",
            pi.triggers_added
        );

        // 3. JAM JIT read-time fallback descends PageIndexForest for verbatim requests!
        let _ = wiki.retain(
            NodeDraft::new(
                NodeKind::WikiPage,
                "Recovery Spec",
                "# Recovery\n## Checksum\nExact FNV offset basis is 0xcbf29ce484222325.\n",
                now,
            )
            .with_trust(SourceTrust::HumanSpec, 0.95),
        );
        let jit = jit_retrieve_or_fallback(
            &mut wiki,
            "exact verbatim FNV offset basis checksum",
            &JitRetrieveConfig::default(),
            Timestamp::new(1_200),
        );
        assert!(jit.used_jit_fallback);
        assert!(jit.forest_hits >= 1);
        assert!(jit.rendered.contains("0xcbf29ce484222325"));
    }
}
