//! `MemR³` Stateful Reflective Evidence-Gap Controller & In-Domain Cousin-Entity Abstention
//! (pure `std` Rust, zero external crates).
//!
//! Inspired by *`MemR³`: Memory Retrieval via Reflective Reasoning for LLM Agents* (2025/2026):
//! - Extracts structured **Evidence Slots** (proper nouns, numeric/date constraints, rare
//!   discriminative entities, comparative clauses) from the user query.
//! - Iterates up to `max_rounds` (`Retrieve -> Reflect -> Refine -> Answer | Abstain`),
//!   generating targeted sub-queries solely for uncovered gaps and stopping early on round 1
//!   when evidence coverage is already complete.
//! - Implements an **In-Domain Cousin-Entity Abstention Gate** (`assess_evidence_abstention`)
//!   that detects when top retrieved turns discuss a related cousin topic (e.g. "my own dog")
//!   while completely missing decisive query-specific anchors (e.g. "neighbor", "Paris",
//!   named proper nouns, or specific numeric/entity modifiers).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{NodeId, Timestamp};
use crate::retrieval::cognitive::{RetrievalEngine, ScoredNode};
use crate::retrieval::lexical::Embedder;
use crate::retrieval::tokenizer::tokenize;
use crate::retrieval::{NoopEmbedder, QueryRequest};

/// Configuration for [`run_memr3`].
#[derive(Debug, Clone)]
pub struct MemR3Config {
    /// Maximum reflective retrieve-reflect-refine iterations (default `3`).
    pub max_rounds: usize,
    /// Candidates fetched per round (default `8`).
    pub top_k_per_round: usize,
    /// Stop early once slot coverage reaches this threshold (default `0.85`).
    pub sufficient_coverage: f64,
    /// Optional agent RBAC identity.
    pub agent_id: Option<String>,
    /// Optional project scope filter.
    pub project_scope: Option<String>,
    /// Minimum fraction of decisive query anchors required in evidence to avoid abstention (default `0.50`).
    pub min_decisive_anchor_coverage: f64,
}

impl Default for MemR3Config {
    fn default() -> Self {
        Self {
            max_rounds: 3,
            top_k_per_round: 8,
            sufficient_coverage: 0.85,
            agent_id: None,
            project_scope: None,
            min_decisive_anchor_coverage: 0.50,
        }
    }
}

/// Controller decision taken after reflecting on gathered evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemR3Action {
    /// Retrieved evidence covers required slots; safe to answer.
    Answer,
    /// Critical decisive anchors or slots are absent from memory; safely abstain.
    Abstain,
}

/// Detailed audit step recorded for each reflective round.
#[derive(Debug, Clone, PartialEq)]
pub struct MemR3RoundTrace {
    /// 1-indexed round number.
    pub round: usize,
    /// Query executed in this round.
    pub query_used: String,
    /// Newly discovered evidence node IDs.
    pub new_nodes: Vec<NodeId>,
    /// Fraction of required evidence slots covered after this round (`[0, 1]`).
    pub slot_coverage: f64,
    /// Remaining uncovered gap terms after this round.
    pub remaining_gaps: Vec<String>,
}

/// Diagnostic verdict from the In-Domain Cousin-Entity Abstention Gate.
#[derive(Debug, Clone, PartialEq)]
pub struct AbstentionVerdict {
    /// `true` when memory lacks decisive query-specific anchors and should abstain.
    pub should_abstain: bool,
    /// Decisive proper nouns / rare high-IDF anchors extracted from the query.
    pub decisive_anchors: Vec<String>,
    /// Decisive anchors confirmed present in the retrieved evidence set.
    pub matched_anchors: Vec<String>,
    /// Decisive anchors completely missing from the retrieved evidence set.
    pub missing_anchors: Vec<String>,
    /// Fraction of decisive anchors matched (`[0, 1]`).
    pub anchor_coverage: f64,
    /// Concise human-readable reason.
    pub reason: String,
}

/// Complete output returned by [`run_memr3`].
#[derive(Debug, Clone)]
pub struct MemR3Result {
    /// Final controller decision (`Answer` or `Abstain`).
    pub action: MemR3Action,
    /// Deduplicated, best-scored evidence nodes aggregated across rounds.
    pub evidence: Vec<ScoredNode>,
    /// Required query evidence slots tracked by the controller.
    pub required_slots: Vec<String>,
    /// Uncovered slots remaining at termination.
    pub remaining_gaps: Vec<String>,
    /// Final slot coverage in `[0, 1]`.
    pub slot_coverage: f64,
    /// Full per-round reflective trace.
    pub rounds: Vec<MemR3RoundTrace>,
    /// In-domain cousin-entity / missing-slot abstention audit.
    pub abstention: AbstentionVerdict,
    /// Calibrated confidence in `[0, 1]`.
    pub confidence: f64,
    /// Compact grounded Markdown synthesis for agents/CLI.
    pub rendered: String,
}

/// Runs the `MemR³` reflective evidence-gap loop using the default zero-dependency embedder.
pub fn run_memr3(
    engine: &mut RetrievalEngine,
    store: &HypergraphStore,
    query: &str,
    now: Timestamp,
    cfg: &MemR3Config,
) -> MemR3Result {
    run_memr3_with_embedder(engine, store, query, now, cfg, &NoopEmbedder)
}

/// Runs the `MemR³` reflective evidence-gap loop with an optional [`Embedder`] (e.g. 4-bit `Model2Vec`).
pub fn run_memr3_with_embedder(
    engine: &mut RetrievalEngine,
    store: &HypergraphStore,
    query: &str,
    now: Timestamp,
    cfg: &MemR3Config,
    embedder: &dyn Embedder,
) -> MemR3Result {
    let required_slots = extract_evidence_slots(query);
    let mut best_by_node: BTreeMap<NodeId, ScoredNode> = BTreeMap::new();
    let mut rounds = Vec::new();
    let max_rounds = cfg.max_rounds.clamp(1, 5);
    let mut current_query = query.to_string();
    let mut base_abstained = false;
    let mut base_conf = 0.0_f64;

    for round_idx in 1..=max_rounds {
        let mut req = QueryRequest::current(current_query.clone(), now)
            .with_top_k(cfg.top_k_per_round.max(4));
        if let Some(ref ag) = cfg.agent_id {
            req = req.with_agent_id(ag.clone());
        }
        if let Some(ref proj) = cfg.project_scope {
            req = req.with_project_scope(proj.clone());
        }

        let res = engine.search_with_embedder(store, &req, embedder);
        if round_idx == 1 {
            base_abstained = res.abstained;
            base_conf = res.confidence;
        }

        let mut new_nodes = Vec::new();
        for item in res.ranked {
            let decay = if round_idx == 1 { 1.0 } else { 0.92 };
            let mut adj = item;
            adj.score *= decay;
            if let Some(existing) = best_by_node.get_mut(&adj.node_id) {
                if adj.score > existing.score {
                    *existing = adj;
                }
            } else {
                new_nodes.push(adj.node_id);
                best_by_node.insert(adj.node_id, adj);
            }
        }

        let evidence_ids: Vec<NodeId> = best_by_node.keys().copied().collect();
        let (cov, gaps) = compute_slot_coverage(store, &evidence_ids, &required_slots);
        rounds.push(MemR3RoundTrace {
            round: round_idx,
            query_used: current_query.clone(),
            new_nodes: new_nodes.clone(),
            slot_coverage: cov,
            remaining_gaps: gaps.clone(),
        });

        if cov >= cfg.sufficient_coverage || gaps.is_empty() || round_idx == max_rounds {
            break;
        }
        // Build a targeted gap-filling refinement query anchoring the uncovered terms with
        // the top entity/context clue from Round 1.
        let anchor_hint = required_slots
            .iter()
            .find(|s| !gaps.contains(s))
            .cloned()
            .unwrap_or_default();
        current_query = if anchor_hint.is_empty() {
            gaps.join(" ")
        } else {
            format!("{anchor_hint} {}", gaps.join(" "))
        };
    }

    let mut evidence: Vec<ScoredNode> = best_by_node.into_values().collect();
    evidence.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    evidence.truncate(cfg.top_k_per_round.max(8));

    let top_ids: Vec<NodeId> = evidence.iter().map(|s| s.node_id).collect();
    let (slot_coverage, remaining_gaps) = compute_slot_coverage(store, &top_ids, &required_slots);
    let abstention = assess_evidence_abstention(
        store,
        query,
        &top_ids,
        base_abstained,
        cfg.min_decisive_anchor_coverage,
    );

    let action = if abstention.should_abstain {
        MemR3Action::Abstain
    } else {
        MemR3Action::Answer
    };
    let confidence = if action == MemR3Action::Abstain {
        (base_conf * 0.25).min(0.20)
    } else {
        (0.55 * base_conf + 0.45 * slot_coverage).clamp(0.0, 1.0)
    };

    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "# MemR³ Reflective Retrieval ({:?}, rounds={}, coverage={:.0}%, conf={:.3})\n",
        action,
        rounds.len(),
        slot_coverage * 100.0,
        confidence
    );
    if action == MemR3Action::Abstain {
        let _ = writeln!(
            rendered,
            "**Abstention Triggered:** {}\n",
            abstention.reason
        );
    }
    for (idx, item) in evidence.iter().take(6).enumerate() {
        if let Some(node) = store.node(item.node_id) {
            let _ = writeln!(
                rendered,
                "{}. [{} {} score={:.3}] {}",
                idx + 1,
                node.id,
                node.title,
                item.score,
                node.content.digest
            );
        }
    }

    MemR3Result {
        action,
        evidence,
        required_slots,
        remaining_gaps,
        slot_coverage,
        rounds,
        abstention,
        confidence,
        rendered,
    }
}

/// Evaluates whether retrieved evidence genuinely supports the query's decisive anchors
/// (proper nouns, quoted phrases, specific numeric/domain entities) vs merely matching
/// an in-domain cousin topic (e.g., `LongMemEval` `_abs` abstention traps).
#[must_use]
pub fn assess_evidence_abstention(
    store: &HypergraphStore,
    query: &str,
    evidence_ids: &[NodeId],
    base_abstained: bool,
    min_anchor_cov: f64,
) -> AbstentionVerdict {
    if base_abstained || evidence_ids.is_empty() {
        return AbstentionVerdict {
            should_abstain: true,
            decisive_anchors: Vec::new(),
            matched_anchors: Vec::new(),
            missing_anchors: Vec::new(),
            anchor_coverage: 0.0,
            reason: "no grounded evidence retrieved above minimum confidence threshold".to_string(),
        };
    }

    // Build unified token & lowercase text set across top-5 evidence nodes.
    let mut ev_tokens: BTreeSet<String> = BTreeSet::new();
    let mut ev_lower = String::new();
    for &nid in evidence_ids.iter().take(5) {
        if let Some(node) = store.node(nid) {
            for tok in tokenize(&node.title)
                .into_iter()
                .chain(tokenize(&node.content.full))
                .chain(node.tags.iter().flat_map(|t| tokenize(t)))
            {
                ev_tokens.insert(tok);
            }
            ev_lower.push(' ');
            ev_lower.push_str(&node.title.to_ascii_lowercase());
            ev_lower.push(' ');
            ev_lower.push_str(&node.content.full.to_ascii_lowercase());
        }
    }

    // 1. Extract decisive anchors: mid-sentence proper nouns, quoted terms, and rare high-IDF nouns.
    let mut decisive = extract_proper_and_quoted_anchors(query);
    let mut doc_freq_cache: BTreeMap<String, usize> = BTreeMap::new();
    let total_docs = store.node_count().max(1);

    // Also include rare content words (appearing in <= 8% of store OR 0 times in the store!).
    for tok in tokenize(query) {
        if tok.len() >= 4 && !is_query_scaffolding_word(&tok) {
            let df = *doc_freq_cache.entry(tok.clone()).or_insert_with(|| {
                store
                    .nodes()
                    .filter(|n| {
                        n.content.full.to_ascii_lowercase().contains(&tok)
                            || n.title.to_ascii_lowercase().contains(&tok)
                    })
                    .count()
            });
            if (df == 0 || (df * 12 <= total_docs && tok.len() >= 5)) && !decisive.contains(&tok) {
                decisive.push(tok);
            }
        }
    }

    if decisive.is_empty() {
        return AbstentionVerdict {
            should_abstain: false,
            decisive_anchors: Vec::new(),
            matched_anchors: Vec::new(),
            missing_anchors: Vec::new(),
            anchor_coverage: 1.0,
            reason: "general query with no missing decisive anchors".to_string(),
        };
    }

    let mut matched = Vec::new();
    let mut missing = Vec::new();
    let mut zero_corpus_proper_missing = 0_usize;

    let proper_set: BTreeSet<String> = extract_proper_and_quoted_anchors(query)
        .into_iter()
        .collect();

    for anchor in &decisive {
        let a_toks = tokenize(anchor);
        let hit = ev_lower.contains(anchor)
            || (!a_toks.is_empty() && a_toks.iter().all(|t| ev_tokens.contains(t)));
        if hit {
            matched.push(anchor.clone());
        } else {
            missing.push(anchor.clone());
            if proper_set.contains(anchor) {
                let df = store
                    .nodes()
                    .filter(|n| n.content.full.to_ascii_lowercase().contains(anchor))
                    .count();
                if df == 0 {
                    zero_corpus_proper_missing += 1;
                }
            }
        }
    }

    let anchor_coverage = matched.len() as f64 / decisive.len() as f64;
    // Abstain if a named proper noun / quoted entity in the query doesn't exist ANYWHERE in memory,
    // OR if decisive anchor coverage falls strictly below `min_anchor_cov` with >= 2 missing anchors!
    let should_abstain =
        zero_corpus_proper_missing > 0 || (missing.len() >= 2 && anchor_coverage < min_anchor_cov);

    let reason = if zero_corpus_proper_missing > 0 {
        format!("named entity/quote absent from entire memory store: {missing:?}")
    } else if should_abstain {
        format!(
            "decisive query anchors missing in top evidence ({:.0}% covered; missing={:?})",
            anchor_coverage * 100.0,
            missing
        )
    } else {
        format!(
            "decisive anchors grounded ({:.0}% covered)",
            anchor_coverage * 100.0
        )
    };

    AbstentionVerdict {
        should_abstain,
        decisive_anchors: decisive,
        matched_anchors: matched,
        missing_anchors: missing,
        anchor_coverage,
        reason,
    }
}

fn extract_evidence_slots(query: &str) -> Vec<String> {
    let mut slots = Vec::new();
    for tok in tokenize(query) {
        if tok.len() >= 3 && !is_query_scaffolding_word(&tok) && !slots.contains(&tok) {
            slots.push(tok);
        }
    }
    slots
}

fn compute_slot_coverage(
    store: &HypergraphStore,
    evidence_ids: &[NodeId],
    slots: &[String],
) -> (f64, Vec<String>) {
    if slots.is_empty() {
        return (1.0, Vec::new());
    }
    let mut ev_tokens: BTreeSet<String> = BTreeSet::new();
    for &nid in evidence_ids {
        if let Some(node) = store.node(nid) {
            for tok in tokenize(&node.title)
                .into_iter()
                .chain(tokenize(&node.content.full))
                .chain(node.tags.iter().flat_map(|t| tokenize(t)))
            {
                ev_tokens.insert(tok);
            }
        }
    }
    let mut covered = 0_usize;
    let mut gaps = Vec::new();
    for slot in slots {
        if ev_tokens.contains(slot) {
            covered += 1;
        } else {
            gaps.push(slot.clone());
        }
    }
    (covered as f64 / slots.len() as f64, gaps)
}

fn extract_proper_and_quoted_anchors(query: &str) -> Vec<String> {
    let mut out = Vec::new();

    // 1. Quoted phrases (`'Walk for Hunger'`, `"Project Atlas"`).
    for quote in ['"', '\''] {
        let mut rest = query;
        while let Some(s) = rest.find(quote) {
            let after = &rest[s + 1..];
            if let Some(e) = after.find(quote) {
                let inner = after[..e].trim();
                // Exclude contractions like `Caroline's` (1-char tail) or empty quotes.
                if inner.len() >= 3 && !inner.starts_with('s') {
                    let norm = inner.to_ascii_lowercase();
                    if !out.contains(&norm) {
                        out.push(norm);
                    }
                }
                rest = &after[e + 1..];
            } else {
                break;
            }
        }
    }

    // 2. Mid-sentence capitalized proper nouns (`Paris`, `Rachel`, `Bandung`, `Kubernetes`).
    for (idx, raw_word) in query.split_whitespace().enumerate() {
        if idx == 0 {
            continue;
        }
        let clean = raw_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        let clean = clean.strip_suffix("'s").unwrap_or(clean);
        let first_ch = clean.chars().next();
        if clean.len() >= 3
            && first_ch.is_some_and(char::is_uppercase)
            && !matches!(
                clean,
                "Monday"
                    | "Tuesday"
                    | "Wednesday"
                    | "Thursday"
                    | "Friday"
                    | "Saturday"
                    | "Sunday"
                    | "January"
                    | "February"
                    | "March"
                    | "April"
                    | "May"
                    | "June"
                    | "July"
                    | "August"
                    | "September"
                    | "October"
                    | "November"
                    | "December"
            )
        {
            let norm = clean.to_ascii_lowercase();
            if !is_query_scaffolding_word(&norm) && !out.contains(&norm) {
                out.push(norm);
            }
        }
    }
    out
}

fn is_query_scaffolding_word(tok: &str) -> bool {
    matches!(
        tok,
        "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "whom"
            | "whose"
            | "why"
            | "how"
            | "many"
            | "much"
            | "long"
            | "often"
            | "first"
            | "last"
            | "latest"
            | "recent"
            | "current"
            | "total"
            | "tell"
            | "remind"
            | "suggest"
            | "recommend"
            | "help"
            | "know"
            | "remember"
            | "mention"
            | "said"
            | "talk"
            | "previous"
            | "earlier"
            | "session"
            | "conversation"
            | "time"
            | "date"
            | "day"
            | "days"
            | "week"
            | "weeks"
            | "month"
            | "months"
            | "year"
            | "years"
            | "user"
            | "mine"
            | "name"
            | "kind"
            | "type"
            | "both"
            | "between"
            | "during"
            | "after"
            | "before"
            | "since"
            | "about"
            | "been"
            | "have"
            | "went"
            | "done"
            | "made"
            | "take"
            | "give"
            | "get"
            | "got"
            | "also"
            | "still"
            | "would"
            | "could"
            | "should"
            | "plan"
            | "plann"
            | "think"
            | "wonder"
            | "look"
            | "want"
            | "need"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, NodeKind};

    #[test]
    fn memr3_closes_multi_hop_evidence_gap_and_abstains_on_in_domain_cousin_entity() {
        let mut store = HypergraphStore::new();
        let mut engine = RetrievalEngine::default();
        let now = Timestamp(1_000);

        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "User dog breed",
            "My own dog Milo is a golden retriever who loves the beach.",
            Timestamp(100),
        ));
        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Session 1 Europe trip",
            "Last summer I flew to Rome and visited the Colosseum.",
            Timestamp(200),
        ));
        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Session 2 Colosseum hotel",
            "Near the Colosseum I stayed at Hotel Artemide for four nights.",
            Timestamp(300),
        ));

        // 1. Multi-hop reflective query covering Rome + hotel should Answer cleanly.
        let ok = run_memr3(
            &mut engine,
            &store,
            "Which hotel did I stay at during my trip to Rome?",
            now,
            &MemR3Config::default(),
        );
        assert_eq!(ok.action, MemR3Action::Answer);
        assert!(ok.slot_coverage >= 0.75);

        // 2. In-domain cousin-entity trap: asks about `Tokyo` / `Shinjuku` when only `Rome` exists!
        let abs = run_memr3(
            &mut engine,
            &store,
            "Which hotel did I stay at during my trip to Tokyo in Shinjuku?",
            now,
            &MemR3Config::default(),
        );
        assert_eq!(
            abs.action,
            MemR3Action::Abstain,
            "should abstain when named entity Tokyo/Shinjuku is absent from memory: {:?}",
            abs.abstention
        );
    }
}
