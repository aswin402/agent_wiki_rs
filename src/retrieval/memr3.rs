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
use crate::retrieval::cognitive::{RetrievalEngine, ScoredNode, extract_turn_speaker};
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

/// Runs the `MemR³` reflective evidence-gap loop using any attached local `llama.cpp`/Ollama
/// embedder, 4-bit `Model2Vec` embedder, or the default zero-dependency embedder.
pub fn run_memr3(
    engine: &mut RetrievalEngine,
    store: &HypergraphStore,
    query: &str,
    now: Timestamp,
    cfg: &MemR3Config,
) -> MemR3Result {
    if let Some(r) = engine.remote_embedder.clone() {
        run_memr3_with_embedder(engine, store, query, now, cfg, r.as_ref())
    } else if let Some(m) = engine.local_embedder.clone() {
        run_memr3_with_embedder(engine, store, query, now, cfg, m.as_ref())
    } else {
        run_memr3_with_embedder(engine, store, query, now, cfg, &NoopEmbedder)
    }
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
/// (proper nouns, CamelCase brands, quoted phrases, hyphenated numeric specifiers,
/// comparative clauses, and multi-party SPO speaker-predicate binding) vs merely matching
/// an in-domain cousin topic (`LongMemEval` `_abs`) or swapped speaker (`LoCoMo Cat 5`).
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

    // Build unified token & lowercase text set across top-6 evidence nodes.
    let mut ev_tokens: BTreeSet<String> = BTreeSet::new();
    let mut ev_lower = String::new();
    for &nid in evidence_ids.iter().take(6) {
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

    // 0. Check hyphenated numeric/unit specifiers (`30-gallon`, `15-inch`, `3-bedroom`):
    //    if NO node in the entire store co-occurs both the number and unit, abstain cleanly!
    for (spec_raw, num_part, unit_part) in extract_numeric_specifiers(query) {
        let co_exists = store.nodes().any(|n| {
            let body = n.content.full.to_ascii_lowercase();
            contains_whole_word(&body, &num_part) && contains_word_prefix(&body, &unit_part)
        });
        if !co_exists {
            return AbstentionVerdict {
                should_abstain: true,
                decisive_anchors: vec![spec_raw.clone()],
                matched_anchors: Vec::new(),
                missing_anchors: vec![spec_raw.clone()],
                anchor_coverage: 0.0,
                reason: format!("numeric/unit specifier `{spec_raw}` absent from memory store"),
            };
        }
    }

    // 1. Extract decisive anchors: mid-sentence proper nouns, CamelCase brands (`iPad`, `GitHub`),
    //    quoted phrases, and rare high-IDF concrete nouns.
    let proper_list = extract_proper_and_quoted_anchors(query);
    let proper_set: BTreeSet<String> = proper_list.iter().cloned().collect();
    let mut decisive = proper_list;
    let mut doc_freq_cache: BTreeMap<String, usize> = BTreeMap::new();
    let total_docs = store.node_count().max(1);

    for tok in tokenize(query) {
        if tok.len() >= 4 && !is_query_scaffolding_word(&tok) {
            let df = *doc_freq_cache
                .entry(tok.clone())
                .or_insert_with(|| store_word_df(store, &tok));
            if (df == 0 || (df * 12 <= total_docs && tok.len() >= 5)) && !decisive.contains(&tok) {
                decisive.push(tok);
            }
        }
    }

    let mut matched = Vec::new();
    let mut missing = Vec::new();
    let mut zero_corpus_proper_missing = 0_usize;
    let mut zero_corpus_concrete_missing = 0_usize;

    for anchor in &decisive {
        let a_toks = tokenize(anchor);
        let hit = if anchor.contains(' ') {
            ev_lower.contains(anchor)
                || (!a_toks.is_empty() && a_toks.iter().all(|t| ev_tokens.contains(t)))
        } else if proper_set.contains(anchor) {
            contains_anchor_in_text(&ev_lower, anchor)
                || (anchor.len() >= 5
                    && !a_toks.is_empty()
                    && a_toks.iter().all(|t| ev_tokens.contains(t)))
        } else {
            contains_word_prefix(&ev_lower, anchor)
                || (!a_toks.is_empty() && a_toks.iter().all(|t| ev_tokens.contains(t)))
        };

        if hit {
            matched.push(anchor.clone());
        } else {
            missing.push(anchor.clone());
            let df = *doc_freq_cache
                .entry(anchor.clone())
                .or_insert_with(|| store_anchor_df(store, anchor, proper_set.contains(anchor)));
            if df == 0 {
                if proper_set.contains(anchor) {
                    zero_corpus_proper_missing += 1;
                } else if !is_generic_hypernym(anchor) {
                    zero_corpus_concrete_missing += 1;
                }
            }
        }
    }

    let anchor_coverage = if decisive.is_empty() {
        1.0
    } else {
        matched.len() as f64 / decisive.len() as f64
    };

    // 2. Comparative / conjunctive two-branch grounding (`"X or Y"`, `"X and Y"`, `"before X ... Y"`):
    //    if one branch is grounded while the other has 0 evidence hits and a zero-corpus anchor, abstain!
    let missing_comp_branch = check_comparative_branch_missing(store, query, &ev_lower, &ev_tokens);

    // 3. Multi-party SPO Speaker–Predicate binding (`LoCoMo Cat 5` & multi-agent chats):
    //    if query names a single known conversational participant `S` + rare predicate(s) `P`,
    //    verify `S` actually owns `P` rather than the OTHER speaker owning `P` in 1st-person!
    let spo_mismatch = check_speaker_predicate_mismatch(store, query);

    let zero_cov_concrete =
        !decisive.is_empty() && matched.is_empty() && zero_corpus_concrete_missing > 0;

    let should_abstain = zero_corpus_proper_missing > 0
        || zero_cov_concrete
        || missing_comp_branch.is_some()
        || spo_mismatch.is_some()
        || (missing.len() >= 2 && anchor_coverage < min_anchor_cov);

    let reason = if zero_corpus_proper_missing > 0 {
        format!("named entity/brand/quote absent from entire memory store: {missing:?}")
    } else if let Some(branch_reason) = missing_comp_branch {
        branch_reason
    } else if let Some(spo_reason) = spo_mismatch {
        spo_reason
    } else if zero_cov_concrete {
        format!("zero decisive query anchors found in memory store: {missing:?}")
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

/// Checks if `haystack_lower` contains `needle` bounded by non-alphanumeric characters on both ends.
fn contains_whole_word(haystack_lower: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack_lower.len() < needle.len() {
        return false;
    }
    let bytes = haystack_lower.as_bytes();
    let mut start = 0_usize;
    while let Some(pos) = haystack_lower[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let end = abs + needle.len();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Checks if `haystack_lower` contains a word starting with `prefix` (exact word for len <= 4,
/// prefix-at-word-start for len >= 5 to allow English morphology like `korea`/`korean`).
fn contains_word_prefix(haystack_lower: &str, prefix: &str) -> bool {
    if prefix.len() <= 4 {
        return contains_whole_word(haystack_lower, prefix);
    }
    if haystack_lower.len() < prefix.len() {
        return false;
    }
    let bytes = haystack_lower.as_bytes();
    let mut start = 0_usize;
    while let Some(pos) = haystack_lower[start..].find(prefix) {
        let abs = start + pos;
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        if left_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn contains_anchor_in_text(haystack_lower: &str, anchor: &str) -> bool {
    if anchor.contains(' ') {
        return haystack_lower.contains(anchor);
    }
    if anchor.len() <= 4 {
        contains_whole_word(haystack_lower, anchor)
    } else {
        // Also allow simple demonym root (`italian` -> `ital`, `korean` -> `korea`) for >= 6 chars.
        if contains_word_prefix(haystack_lower, anchor) {
            return true;
        }
        if let Some(root) = anchor.strip_suffix("ian")
            && root.len() >= 4
            && contains_word_prefix(haystack_lower, root)
        {
            return true;
        }
        false
    }
}

fn store_word_df(store: &HypergraphStore, tok: &str) -> usize {
    store
        .nodes()
        .filter(|n| {
            let body = n.content.full.to_ascii_lowercase();
            let title = n.title.to_ascii_lowercase();
            contains_word_prefix(&body, tok) || contains_word_prefix(&title, tok)
        })
        .count()
}

fn store_anchor_df(store: &HypergraphStore, anchor: &str, is_proper: bool) -> usize {
    store
        .nodes()
        .filter(|n| {
            let body = n.content.full.to_ascii_lowercase();
            let title = n.title.to_ascii_lowercase();
            if is_proper {
                contains_anchor_in_text(&body, anchor) || contains_anchor_in_text(&title, anchor)
            } else {
                contains_word_prefix(&body, anchor) || contains_word_prefix(&title, anchor)
            }
        })
        .count()
}

/// Extracts hyphenated numeric/unit specifiers such as `30-gallon`, `15-inch`, `3-bedroom`.
fn extract_numeric_specifiers(query: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for raw in query.split_whitespace() {
        let clean = raw
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
            .to_ascii_lowercase();
        if let Some((left, right)) = clean.split_once('-')
            && !left.is_empty()
            && right.len() >= 3
            && left.chars().all(|c| c.is_ascii_digit())
            && right.chars().all(|c| c.is_ascii_alphabetic())
        {
            out.push((clean.clone(), left.to_string(), right.to_string()));
        }
    }
    out
}

/// Checks comparative/conjunctive two-branch queries (`"X or Y"`, `"before X ... Y"`, `"X and in Y"`)
/// where one branch is grounded in memory while the other branch contains an ungrounded entity/noun.
fn check_comparative_branch_missing(
    store: &HypergraphStore,
    query: &str,
    ev_lower: &str,
    ev_tokens: &BTreeSet<String>,
) -> Option<String> {
    const SEPARATORS: &[&str] = &[
        " or ",
        " and in ",
        " and at ",
        " and the ",
        " and my ",
        " before ",
        " after ",
    ];
    let q_lower = query.to_ascii_lowercase();
    for sep in SEPARATORS {
        let Some((left, right)) = q_lower.split_once(sep) else {
            continue;
        };
        // Strip leading wh-question clause before comma when present (`"Which X first, A or B?"`).
        let left_branch = left.rsplit_once(',').map_or(left, |(_, tail)| tail);
        let right_branch = right.split_once('?').map_or(right, |(head, _)| head);

        let left_toks: Vec<String> = tokenize(left_branch)
            .into_iter()
            .filter(|t| t.len() >= 4 && !is_query_scaffolding_word(t) && !is_generic_hypernym(t))
            .collect();
        let right_toks: Vec<String> = tokenize(right_branch)
            .into_iter()
            .filter(|t| t.len() >= 4 && !is_query_scaffolding_word(t) && !is_generic_hypernym(t))
            .collect();

        if left_toks.is_empty() || right_toks.is_empty() {
            continue;
        }
        let left_hits = left_toks
            .iter()
            .filter(|t| ev_tokens.contains(*t) || contains_word_prefix(ev_lower, t))
            .count();
        let right_hits = right_toks
            .iter()
            .filter(|t| ev_tokens.contains(*t) || contains_word_prefix(ev_lower, t))
            .count();

        let (missing_side, present_hits) = if left_hits == 0 && right_hits > 0 {
            (&left_toks, right_hits)
        } else if right_hits == 0 && left_hits > 0 {
            (&right_toks, left_hits)
        } else {
            continue;
        };

        if present_hits > 0 && missing_side.iter().any(|t| store_word_df(store, t) == 0) {
            return Some(format!(
                "comparative branch ungrounded in memory store: missing={missing_side:?}"
            ));
        }
    }
    None
}

/// Multi-party SPO Speaker–Predicate binding gate:
/// detects speaker-swapped adversarial queries (e.g. asking about `Melanie`'s adoption or
/// `Caroline`'s camping when the *other* speaker owns that topic in 1st-person while the
/// queried speaker never owns it in their own turns).
fn check_speaker_predicate_mismatch(store: &HypergraphStore, query: &str) -> Option<String> {
    // 1. Collect all named conversational participants in the store.
    let mut speakers: BTreeSet<String> = BTreeSet::new();
    let mut turn_count = 0_usize;
    for node in store.nodes() {
        if let Some(spk) = extract_turn_speaker(&node.title) {
            speakers.insert(spk);
            turn_count += 1;
        }
    }
    if speakers.len() < 2 || turn_count < 4 {
        return None;
    }

    // 2. Identify if the query names EXACTLY ONE known participant speaker.
    let q_words: BTreeSet<String> = query
        .split_whitespace()
        .map(|w| {
            let clean = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
            let clean = clean.strip_suffix("'s").unwrap_or(clean);
            clean.to_ascii_lowercase()
        })
        .filter(|w| w.len() >= 2)
        .collect();
    let mentioned: Vec<&String> = speakers.iter().filter(|s| q_words.contains(*s)).collect();
    if mentioned.len() != 1 {
        return None;
    }
    let target = mentioned[0].as_str();

    // 3. Extract discriminative predicate tokens from the query (excluding speaker name & generic words).
    let target_stems: BTreeSet<String> = tokenize(target).into_iter().collect();
    let mut predicates: Vec<String> = Vec::new();
    for tok in tokenize(query) {
        if tok.len() >= 4
            && tok != target
            && !target_stems.contains(&tok)
            && !is_query_scaffolding_word(&tok)
            && !is_generic_hypernym(&tok)
            && !is_generic_conversational_word(&tok)
            && !predicates.contains(&tok)
        {
            predicates.push(tok);
        }
    }
    if predicates.is_empty() {
        return None;
    }

    // 4. Filter to rare predicates (`0 < df <= max(12, 12% of turns)`) so common words like
    //    `family` or `school` don't cause false positives.
    let max_rare_df = (turn_count / 8).clamp(3, 18);
    let mut rare_preds: Vec<(String, usize)> = Vec::new();
    for p in &predicates {
        let df = store_word_df(store, p);
        if df > 0 && df <= max_rare_df {
            rare_preds.push((p.clone(), df));
        }
    }
    if rare_preds.is_empty() {
        return None;
    }

    // 5. Measure IDF-weighted single-turn ownership across `target`'s turns vs `other`'s turns.
    //    Using single-turn IDF co-occurrence handles long multi-session conversations where
    //    `target` may use a common word in an unrelated session while `other` owns the actual
    //    multi-predicate event in 1st-person (and distinguishes vocative `"your X"` replies!).
    let mut target_owned_preds: BTreeSet<String> = BTreeSet::new();
    let mut other_owned_preds: BTreeSet<String> = BTreeSet::new();
    let mut best_target_turn_idf = 0.0_f64;
    let mut best_other_first_person_idf = 0.0_f64;
    let total_turns_f = turn_count.max(1) as f64;

    for node in store.nodes() {
        let Some(turn_spk) = extract_turn_speaker(&node.title) else {
            continue;
        };
        let body_l = node.content.full.to_ascii_lowercase();
        let mut matched_here: Vec<(&str, f64)> = Vec::new();
        for (p, df) in &rare_preds {
            if contains_word_prefix(&body_l, p) {
                let idf = ((total_turns_f + 1.0) / (*df as f64 + 1.0)).ln().max(0.5);
                matched_here.push((p.as_str(), idf));
            }
        }
        if matched_here.is_empty() {
            continue;
        }
        let turn_idf: f64 = matched_here.iter().map(|(_, w)| *w).sum();
        let has_first_person = has_first_person_pronoun(&body_l);
        let has_second_person = has_second_person_pronoun(&body_l);
        let is_question_or_2nd_only = (!has_first_person && has_second_person)
            || (body_l.contains('?') && has_second_person && !body_l.contains("my "));

        if turn_spk == target {
            if !is_question_or_2nd_only {
                best_target_turn_idf = best_target_turn_idf.max(turn_idf);
                for &(p, _) in &matched_here {
                    target_owned_preds.insert(p.to_string());
                }
            }
        } else if !is_question_or_2nd_only {
            if has_first_person {
                best_other_first_person_idf = best_other_first_person_idf.max(turn_idf);
            }
            for &(p, _) in &matched_here {
                other_owned_preds.insert(p.to_string());
            }
        }
    }

    let other_exclusive: Vec<String> = other_owned_preds
        .iter()
        .filter(|p| !target_owned_preds.contains(*p))
        .cloned()
        .collect();

    // Strong SPO Speaker-Swap signatures:
    // 1. `target` owns ZERO of the query's rare predicates while `other` owns >= 1; OR
    // 2. `other` owns a 1st-person turn whose IDF predicate co-occurrence is >= 2.2x stronger
    //    than ANY turn owned by `target` (e.g., `other` owns `"charity"+"race"` in one 1st-person
    //    turn while `target` only mentioned `"charity"` alone in an unrelated session!).
    if target_owned_preds.is_empty() && !other_exclusive.is_empty() {
        return Some(format!(
            "SPO speaker-predicate mismatch: `{target}` does not own rare predicate(s) {other_exclusive:?} (owned by another speaker)"
        ));
    }
    if best_other_first_person_idf >= 2.5
        && best_target_turn_idf < 0.45 * best_other_first_person_idf
        && !other_exclusive.is_empty()
    {
        return Some(format!(
            "SPO single-turn ownership mismatch: another speaker owns {other_exclusive:?} in 1st-person (idf={best_other_first_person_idf:.2} vs `{target}`={best_target_turn_idf:.2})"
        ));
    }

    None
}

fn has_first_person_pronoun(body_lower: &str) -> bool {
    contains_whole_word(body_lower, "i")
        || contains_whole_word(body_lower, "i'm")
        || contains_whole_word(body_lower, "i've")
        || contains_whole_word(body_lower, "i'd")
        || contains_whole_word(body_lower, "i'll")
        || contains_whole_word(body_lower, "my")
        || contains_whole_word(body_lower, "mine")
        || contains_whole_word(body_lower, "me")
        || contains_whole_word(body_lower, "we")
        || contains_whole_word(body_lower, "we're")
        || contains_whole_word(body_lower, "we've")
        || contains_whole_word(body_lower, "our")
        || contains_whole_word(body_lower, "myself")
}

fn has_second_person_pronoun(body_lower: &str) -> bool {
    contains_whole_word(body_lower, "you")
        || contains_whole_word(body_lower, "your")
        || contains_whole_word(body_lower, "you're")
        || contains_whole_word(body_lower, "yours")
}

fn is_generic_hypernym(tok: &str) -> bool {
    matches!(
        tok,
        "beverag"
            | "drink"
            | "vehicl"
            | "locat"
            | "activ"
            | "hobbi"
            | "devic"
            | "brand"
            | "model"
            | "project"
            | "event"
            | "item"
            | "store"
            | "place"
            | "person"
            | "peopl"
            | "friend"
            | "famili"
            | "amount"
            | "price"
            | "cost"
            | "number"
            | "color"
            | "colour"
            | "titl"
            | "author"
            | "artist"
            | "flavor"
            | "recip"
            | "symptom"
            | "problem"
            | "issu"
            | "solut"
            | "schedul"
            | "routin"
            | "habit"
            | "goal"
            | "favorit"
            | "favourit"
            | "thing"
            | "stuff"
            | "food"
            | "meal"
            | "anim"
            | "cloth"
            | "outfit"
            | "sport"
            | "music"
            | "movi"
            | "book"
            | "show"
            | "game"
            | "work"
            | "offic"
            | "compani"
            | "skill"
            | "topic"
            | "subject"
            | "detail"
            | "reason"
            | "experi"
            | "chang"
            | "updat"
            | "differ"
            | "compar"
            | "order"
            | "bought"
            | "purchas"
            | "spend"
            | "spent"
            | "visit"
            | "travel"
            | "attend"
            | "start"
            | "finish"
            | "complet"
            | "collect"
            | "practic"
            | "dedic"
            | "includ"
            | "involv"
            | "relat"
            | "specif"
            | "particul"
    )
}

fn is_generic_conversational_word(tok: &str) -> bool {
    matches!(
        tok,
        "feel"
            | "felt"
            | "realize"
            | "realiz"
            | "excit"
            | "interest"
            | "pursu"
            | "consid"
            | "symbol"
            | "remind"
            | "mean"
            | "happen"
            | "respect"
            | "process"
            | "individu"
            | "support"
            | "summer"
            | "winter"
            | "spring"
            | "autumn"
            | "fall"
            | "enjoy"
            | "love"
            | "like"
            | "prefer"
            | "choos"
            | "chose"
            | "decid"
            | "hope"
            | "wish"
            | "dream"
            | "share"
            | "discuss"
            | "brought"
            | "bring"
            | "celebr"
            | "special"
            | "import"
            | "life"
            | "home"
            | "hous"
            | "part"
            | "good"
            | "great"
            | "best"
            | "other"
            | "still"
            | "next"
            | "past"
            | "alway"
            | "often"
            | "never"
            | "ever"
            | "countri"
            | "citi"
            | "town"
            | "area"
    )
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

    // 2. Mid-sentence capitalized proper nouns & CamelCase brands (`Paris`, `iPad`, `Rachel`, `Kubernetes`).
    for (idx, raw_word) in query.split_whitespace().enumerate() {
        if idx == 0 {
            continue;
        }
        let clean = raw_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        let clean = clean.strip_suffix("'s").unwrap_or(clean);
        let has_upper = clean.chars().any(char::is_uppercase);
        if clean.len() >= 3
            && has_upper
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
                    | "I'm"
                    | "I've"
                    | "I'd"
                    | "I'll"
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

    #[test]
    fn memr3_spo_abstains_on_speaker_swap_numeric_specifier_camelcase_and_comparative_traps() {
        let mut store = HypergraphStore::new();
        let mut engine = RetrievalEngine::default();
        let now = Timestamp(1_000);

        let n1 = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Caroline (t=100)",
            "Caroline: Thanks Melanie! I am researching adoption agencies for this summer.",
            Timestamp(100),
        ));
        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Melanie (t=101)",
            "Melanie: That is awesome Caroline! My kids and I went camping at Pine Lake.",
            Timestamp(101),
        ));
        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Caroline (t=102)",
            "Caroline: Your camping trip sounds wonderful! I bought an iPhone and a 20-gallon aquarium tank.",
            Timestamp(102),
        ));
        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Fact,
            "Melanie (t=103)",
            "Melanie: I finished building my Ferrari kit model yesterday.",
            Timestamp(103),
        ));

        // 1. Genuine match (`Caroline` + `adoption`) -> Answer!
        let ok = run_memr3(
            &mut engine,
            &store,
            "What are Caroline's plans regarding adoption?",
            now,
            &MemR3Config::default(),
        );
        assert_eq!(ok.action, MemR3Action::Answer, "{:?}", ok.abstention);

        // 2. SPO Speaker-Swap trap (`Melanie` + `adoption`) -> Abstain!
        let swap = assess_evidence_abstention(
            &store,
            "What are Melanie's plans regarding adoption?",
            &[n1],
            false,
            0.50,
        );
        assert!(
            swap.should_abstain,
            "should catch SPO speaker swap: {swap:?}"
        );

        // 3. Hyphenated numeric specifier trap (`30-gallon` vs stored `20-gallon`) -> Abstain!
        let num = assess_evidence_abstention(
            &store,
            "How many fish are in my 30-gallon tank?",
            &[n1],
            false,
            0.50,
        );
        assert!(
            num.should_abstain,
            "should catch 30-gallon mismatch: {num:?}"
        );

        // 4. CamelCase brand trap (`iPad` vs stored `iPhone`) -> Abstain!
        let brand =
            assess_evidence_abstention(&store, "When did my iPad case arrive?", &[n1], false, 0.50);
        assert!(
            brand.should_abstain,
            "should catch CamelCase iPad mismatch: {brand:?}"
        );

        // 5. Comparative two-branch trap (`Ferrari or Porsche`) -> Abstain!
        let comp = assess_evidence_abstention(
            &store,
            "Which model did I finish first, the Ferrari or the Porsche?",
            &[n1],
            false,
            0.50,
        );
        assert!(
            comp.should_abstain,
            "should catch comparative Porsche trap: {comp:?}"
        );
    }
}
