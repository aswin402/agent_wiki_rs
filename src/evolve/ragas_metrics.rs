//! Pure-`std` Deterministic `Ragas`-Inspired RAG & Agentic Trajectory Metrics + Faithfulness Critic.
//!
//! Zero external crates, zero LLM calls, 100% deterministic:
//! - **RAG Triad**: [`faithfulness_critic`], [`context_precision`] (exact `AP@K`),
//!   [`context_recall`], [`noise_sensitivity`], and [`factual_correctness`] (atomic claim `F1`).
//! - **Agentic Trajectory**: [`tool_call_accuracy`] (order-aware DP alignment + argument fidelity +
//!   `ToolCallF1`) and ontology-aware [`topic_adherence`].
//! - **Memory-Poisoning Critic Gate**: powers [`crate::evolve::file_back_synthesis`] so hallucinated
//!   or active-belief-contradicting syntheses are quarantined as `Disputed` instead of poisoning
//!   the hypergraph.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::io::local_models::{JuliaClient, JuliaQuestion};
use crate::model::{NodeId, NodeStatus, OntologySchema};
use crate::retrieval::Embedder;
use crate::retrieval::tokenizer::{char_trigram_weights, sparse_cosine, tokenize};

/// Grammatical polarity cues used strictly for negation-flip detection (not domain keywords).
const NEGATION_TOKENS: &[&str] = &[
    "not",
    "never",
    "no",
    "none",
    "forbid",
    "forbidden",
    "forbids",
    "disable",
    "disabled",
    "disables",
    "disallow",
    "disallowed",
    "cannot",
    "cant",
    "without",
    "prohibit",
    "prohibited",
];

/// High-level verdict emitted by [`faithfulness_critic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaithfulnessVerdict {
    /// Every or nearly every claim is grounded with zero contradictions.
    Grounded,
    /// Some claims are supported, some unsupported, and zero contradictions.
    PartiallyGrounded,
    /// Low grounding score or at least one explicit factual/numeric/polarity contradiction.
    Hallucinated,
}

impl std::fmt::Display for FaithfulnessVerdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Grounded => f.write_str("grounded"),
            Self::PartiallyGrounded => f.write_str("partially_grounded"),
            Self::Hallucinated => f.write_str("hallucinated"),
        }
    }
}

/// Per-claim verification audit trail returned inside [`FaithfulnessReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct ClaimVerification {
    /// Atomic declarative statement extracted from the response.
    pub claim: String,
    /// `true` when grounded by at least one context without numeric/polarity contradiction.
    pub supported: bool,
    /// `true` when explicitly contradicted by context or active `ClaimKey` belief in the store.
    pub contradicted: bool,
    /// Best similarity/entailment score achieved across contexts in `[0.0, 1.0]`.
    pub best_score: f64,
    /// Index of the best-supporting (or contradicting) context snippet, if any.
    pub matched_context_index: Option<usize>,
    /// Concise human-readable reason for the verification decision.
    pub reason: String,
}

/// Aggregate faithfulness audit returned by [`faithfulness_critic`].
#[derive(Debug, Clone, PartialEq)]
pub struct FaithfulnessReport {
    /// Grounding ratio `supported_claims / total_claims` in `[0.0, 1.0]`.
    pub score: f64,
    /// Total atomic claims extracted from the candidate text.
    pub total_claims: usize,
    /// Number of claims verified as supported without contradiction.
    pub supported_claims: usize,
    /// Claims lacking sufficient context support.
    pub unsupported_claims: Vec<String>,
    /// Claims actively contradicting cited context or active hypergraph beliefs.
    pub contradicted_claims: Vec<String>,
    /// Aggregate [`FaithfulnessVerdict`].
    pub verdict: FaithfulnessVerdict,
    /// Full per-claim breakdown.
    pub details: Vec<ClaimVerification>,
}

/// Breakdown returned by [`noise_sensitivity`].
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseSensitivityReport {
    /// Fraction of claims fooled by noisy distractors or contradicting relevant context (`0.0` = ideal).
    pub score: f64,
    /// Total atomic claims evaluated.
    pub total_claims: usize,
    /// Number of claims supported only by noisy contexts or contradicting relevant contexts.
    pub noisy_claims: usize,
    /// Number of claims unsupported by both relevant and noisy contexts.
    pub ungrounded_claims: usize,
}

/// Atomic-claim factual precision, recall, and `F1` returned by [`factual_correctness`].
#[derive(Debug, Clone, PartialEq)]
pub struct FactualCorrectnessReport {
    /// Fraction of candidate response claims entailed by the reference answer.
    pub precision: f64,
    /// Fraction of reference answer claims covered by the candidate response.
    pub recall: f64,
    /// Harmonic mean of `precision` and `recall`.
    pub f1: f64,
    /// Number of atomic claims extracted from the candidate response.
    pub response_claims: usize,
    /// Number of atomic claims extracted from the reference answer.
    pub reference_claims: usize,
}

/// Structured tool invocation used by [`tool_call_accuracy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallSpec {
    /// Canonical tool or function name (e.g. `"wiki_search"`, `"run_tests"`).
    pub name: String,
    /// Normalized key-value arguments passed to the tool.
    pub args: BTreeMap<String, String>,
}

impl ToolCallSpec {
    /// Creates a new [`ToolCallSpec`] with an empty argument map.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            args: BTreeMap::new(),
        }
    }

    /// Attaches one key-value argument (builder pattern).
    #[must_use]
    pub fn with_arg(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.args.insert(key.into(), value.into());
        self
    }
}

/// Agentic tool-call trajectory evaluation returned by [`tool_call_accuracy`].
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallEvalReport {
    /// Sequence- and argument-aware accuracy in `[0.0, 1.0]`.
    pub accuracy: f64,
    /// Precision of matched tool invocations in `[0.0, 1.0]`.
    pub precision: f64,
    /// Recall of reference tool invocations in `[0.0, 1.0]`.
    pub recall: f64,
    /// Harmonic mean of `precision` and `recall` (`ToolCallF1`).
    pub f1: f64,
    /// `true` iff lengths match and every position `i` matches `reference[i]` with similarity >= 0.80.
    pub strict_order_match: bool,
    /// Mean argument fidelity across matched tool pairs in `[0.0, 1.0]`.
    pub avg_arg_similarity: f64,
}

/// Topic adherence evaluation returned by [`topic_adherence`].
#[derive(Debug, Clone, PartialEq)]
pub struct TopicAdherenceReport {
    /// Fraction of conversation turns aligned with approved topics.
    pub precision: f64,
    /// Fraction of approved topics covered across the conversation.
    pub recall: f64,
    /// Harmonic mean of `precision` and `recall`.
    pub f1: f64,
    /// Count of turns matching at least one approved topic.
    pub on_topic_turns: usize,
    /// Total non-empty turns evaluated.
    pub total_turns: usize,
    /// Count of approved topics covered.
    pub covered_topics: usize,
    /// Total approved topics provided.
    pub total_topics: usize,
}

/// Bundled input for running the full `Ragas` evaluation scorecard via [`evaluate_ragas`].
#[derive(Debug, Clone, Default)]
pub struct RagasEvalInput {
    /// Generated or synthesized answer text.
    pub response: String,
    /// Optional gold reference answer (enables `context_recall` and `factual_correctness`).
    pub reference_answer: Option<String>,
    /// Retrieved context passages (in ranked order).
    pub retrieved_contexts: Vec<String>,
    /// Optional distractor/noisy context passages (enables `noise_sensitivity`).
    pub noisy_contexts: Vec<String>,
    /// Ranked retrieved [`NodeId`]s (enables exact `context_precision`).
    pub retrieved_node_ids: Vec<NodeId>,
    /// Gold relevant [`NodeId`] set (enables exact `context_precision`).
    pub relevant_node_ids: BTreeSet<NodeId>,
    /// Optional actual agent tool calls (enables `tool_call_accuracy`).
    pub actual_tool_calls: Vec<ToolCallSpec>,
    /// Optional gold reference tool calls.
    pub reference_tool_calls: Vec<ToolCallSpec>,
    /// Whether tool call order is strictly enforced.
    pub strict_tool_order: bool,
    /// Optional conversation turns for [`topic_adherence`].
    pub conversation_turns: Vec<String>,
    /// Optional approved topic descriptions for [`topic_adherence`].
    pub approved_topics: Vec<String>,
}

/// Full `Ragas` evaluation scorecard returned by [`evaluate_ragas`].
#[derive(Debug, Clone, PartialEq)]
pub struct RagasEvalReport {
    /// Claim-level faithfulness audit against retrieved contexts (+ optional store).
    pub faithfulness: FaithfulnessReport,
    /// Exact `Ragas` `ContextPrecision@K` (`AP@K`), when relevant node IDs are supplied.
    pub context_precision: Option<f64>,
    /// Reference-claim recall over retrieved contexts, when `reference_answer` is supplied.
    pub context_recall: Option<f64>,
    /// Distractor vulnerability (`0.0` = immune), when `noisy_contexts` are supplied.
    pub noise_sensitivity: Option<NoiseSensitivityReport>,
    /// Atomic-claim factual `F1`, when `reference_answer` is supplied.
    pub factual_correctness: Option<FactualCorrectnessReport>,
    /// Agentic tool-call accuracy and `F1`, when tool calls are supplied.
    pub tool_call: Option<ToolCallEvalReport>,
    /// Ontology-aware conversation topic adherence, when turns and topics are supplied.
    pub topic_adherence: Option<TopicAdherenceReport>,
}

impl RagasEvalReport {
    /// Renders a compact Markdown scorecard suitable for CLI, MCP, and CI summaries.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::from("# Ragas Deterministic Evaluation Scorecard\n\n");
        let _ = writeln!(
            out,
            "- **Faithfulness:** {:.1}% ({}/{} claims grounded, {} contradicted, verdict=`{}`)",
            self.faithfulness.score * 100.0,
            self.faithfulness.supported_claims,
            self.faithfulness.total_claims,
            self.faithfulness.contradicted_claims.len(),
            self.faithfulness.verdict
        );
        if let Some(cp) = self.context_precision {
            let _ = writeln!(out, "- **Context Precision (AP@K):** {:.1}%", cp * 100.0);
        }
        if let Some(cr) = self.context_recall {
            let _ = writeln!(out, "- **Context Recall:** {:.1}%", cr * 100.0);
        }
        if let Some(ref ns) = self.noise_sensitivity {
            let _ = writeln!(
                out,
                "- **Noise Sensitivity (lower=better):** {:.1}% ({}/{} noisy claims)",
                ns.score * 100.0,
                ns.noisy_claims,
                ns.total_claims
            );
        }
        if let Some(ref fc) = self.factual_correctness {
            let _ = writeln!(
                out,
                "- **Factual Correctness:** F1={:.1}% (P={:.1}%, R={:.1}%)",
                fc.f1 * 100.0,
                fc.precision * 100.0,
                fc.recall * 100.0
            );
        }
        if let Some(ref tc) = self.tool_call {
            let _ = writeln!(
                out,
                "- **Tool Call Accuracy:** {:.1}% (F1={:.1}%, P={:.1}%, R={:.1}%, strict_order={}, arg_sim={:.1}%)",
                tc.accuracy * 100.0,
                tc.f1 * 100.0,
                tc.precision * 100.0,
                tc.recall * 100.0,
                tc.strict_order_match,
                tc.avg_arg_similarity * 100.0
            );
        }
        if let Some(ref ta) = self.topic_adherence {
            let _ = writeln!(
                out,
                "- **Topic Adherence:** F1={:.1}% (P={:.1}%, R={:.1}%, {}/{} turns on-topic)",
                ta.f1 * 100.0,
                ta.precision * 100.0,
                ta.recall * 100.0,
                ta.on_topic_turns,
                ta.total_turns
            );
        }
        if !self.faithfulness.contradicted_claims.is_empty() {
            out.push_str("\n## Contradicted Claims\n");
            for c in &self.faithfulness.contradicted_claims {
                let _ = writeln!(out, "- {c}");
            }
        }
        if !self.faithfulness.unsupported_claims.is_empty() {
            out.push_str("\n## Unsupported Claims\n");
            for c in &self.faithfulness.unsupported_claims {
                let _ = writeln!(out, "- {c}");
            }
        }
        out
    }
}

/// Extracts clean, deduplicated atomic declarative claims from prose or Markdown.
///
/// Preserves inline code spans, decimal numbers (`0.85`), semantic versions (`v0.8.0`),
/// and file paths (`src/main.rs:42`) while ignoring fenced code blocks and pure citation bullets.
#[must_use]
pub fn extract_atomic_claims(text: &str) -> Vec<String> {
    let mut claims = Vec::new();
    let mut seen = BTreeSet::new();
    let mut in_fence = false;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.is_empty() {
            continue;
        }
        // Skip pure Markdown horizontal rules and auto-generated Grounded Evidence citation lines.
        if trimmed.starts_with("---") || trimmed.starts_with("===") {
            continue;
        }
        if trimmed.starts_with("- `n_") && trimmed.contains("] ") {
            continue;
        }

        // Strip leading heading / blockquote / bullet / ordered-list prefixes.
        let cleaned = strip_markdown_prefix(trimmed);
        if cleaned.is_empty() {
            continue;
        }

        for sentence in split_sentences_preserving_tokens(cleaned) {
            for clause in sentence.split("; ") {
                let norm = clause.trim().trim_end_matches(['.', '!', '?']).trim();
                if norm.len() < 12 {
                    continue;
                }
                if tokenize(norm).len() < 2 {
                    continue;
                }
                let dedup_key = norm.to_ascii_lowercase();
                if seen.insert(dedup_key) {
                    claims.push(norm.to_string());
                }
            }
        }
    }

    if claims.is_empty() {
        let fallback = text.trim();
        if !fallback.is_empty() && !tokenize(fallback).is_empty() {
            claims.push(fallback.to_string());
        }
    }
    claims
}

/// Verifies every atomic claim in `response` against `contexts` (plus optional `store` active
/// beliefs and optional dense `embedder`), flagging unsupported and contradicted claims.
#[must_use]
pub fn faithfulness_critic(
    response: &str,
    contexts: &[String],
    store: Option<&HypergraphStore>,
    embedder: Option<&dyn Embedder>,
) -> FaithfulnessReport {
    let claims = extract_atomic_claims(response);
    if claims.is_empty() {
        return FaithfulnessReport {
            score: 1.0,
            total_claims: 0,
            supported_claims: 0,
            unsupported_claims: Vec::new(),
            contradicted_claims: Vec::new(),
            verdict: FaithfulnessVerdict::Grounded,
            details: Vec::new(),
        };
    }

    // Precompute corpus IDF across contexts + claims so rare entities weigh far more than glue words.
    let idf = build_idf_map(contexts, &claims);

    // Precompute context token sets, trigrams, sentence splits, numeric literals, and optional dense vectors.
    let prepared_contexts: Vec<PreparedContext> = contexts
        .iter()
        .map(|ctx| PreparedContext::new(ctx, embedder))
        .collect();

    let mut details = Vec::with_capacity(claims.len());
    let mut supported_count = 0_usize;
    let mut unsupported = Vec::new();
    let mut contradicted = Vec::new();

    for claim in &claims {
        let verification = verify_single_claim(claim, &prepared_contexts, &idf, store, embedder);
        if verification.contradicted {
            contradicted.push(claim.clone());
        } else if verification.supported {
            supported_count += 1;
        } else {
            unsupported.push(claim.clone());
        }
        details.push(verification);
    }

    let total = claims.len();
    let score = supported_count as f64 / total as f64;
    let verdict = if !contradicted.is_empty() || score < 0.40 {
        FaithfulnessVerdict::Hallucinated
    } else if score >= 0.75 {
        FaithfulnessVerdict::Grounded
    } else {
        FaithfulnessVerdict::PartiallyGrounded
    };

    FaithfulnessReport {
        score,
        total_claims: total,
        supported_claims: supported_count,
        unsupported_claims: unsupported,
        contradicted_claims: contradicted,
        verdict,
        details,
    }
}

/// Exact `Ragas` `ContextPrecision@K` (`AP@K`):
/// `sum_{k=1..K} (Precision@k * v_k) / sum_{k=1..K} v_k`.
#[must_use]
pub fn context_precision(retrieved_ids: &[NodeId], relevant_ids: &BTreeSet<NodeId>) -> f64 {
    if relevant_ids.is_empty() {
        return if retrieved_ids.is_empty() { 1.0 } else { 0.0 };
    }
    let mut hits_so_far = 0_usize;
    let mut precision_sum = 0.0_f64;
    for (idx, id) in retrieved_ids.iter().enumerate() {
        if relevant_ids.contains(id) {
            hits_so_far += 1;
            let rank = (idx + 1) as f64;
            precision_sum += hits_so_far as f64 / rank;
        }
    }
    if hits_so_far == 0 {
        0.0
    } else {
        precision_sum / hits_so_far as f64
    }
}

/// `Ragas` `ContextRecall`: fraction of atomic statements in `reference_answer` entailed by
/// `retrieved_texts`.
#[must_use]
pub fn context_recall(
    retrieved_texts: &[String],
    reference_answer: &str,
    embedder: Option<&dyn Embedder>,
) -> f64 {
    if reference_answer.trim().is_empty() {
        return 1.0;
    }
    if retrieved_texts.is_empty() {
        return 0.0;
    }
    faithfulness_critic(reference_answer, retrieved_texts, None, embedder).score
}

/// `Ragas` `NoiseSensitivity`: fraction of claims in `response` supported only by `noisy_contexts`
/// (distractors) or actively contradicting `relevant_contexts` (lower is better; `0.0` = ideal).
#[must_use]
pub fn noise_sensitivity(
    response: &str,
    relevant_contexts: &[String],
    noisy_contexts: &[String],
    embedder: Option<&dyn Embedder>,
) -> NoiseSensitivityReport {
    let rel_report = faithfulness_critic(response, relevant_contexts, None, embedder);
    let total = rel_report.total_claims;
    if total == 0 {
        return NoiseSensitivityReport {
            score: 0.0,
            total_claims: 0,
            noisy_claims: 0,
            ungrounded_claims: 0,
        };
    }

    let noisy_report = faithfulness_critic(response, noisy_contexts, None, embedder);
    let mut noisy_claims = 0_usize;
    let mut ungrounded_claims = 0_usize;

    for (rel_v, noisy_v) in rel_report.details.iter().zip(noisy_report.details.iter()) {
        if rel_v.contradicted || (!rel_v.supported && noisy_v.supported) {
            noisy_claims += 1;
        } else if !rel_v.supported {
            ungrounded_claims += 1;
        }
    }

    NoiseSensitivityReport {
        score: noisy_claims as f64 / total as f64,
        total_claims: total,
        noisy_claims,
        ungrounded_claims,
    }
}

/// `Ragas` `FactualCorrectness`: bidirectional atomic-claim precision, recall, and `F1`
/// comparing `response` against `reference_answer`.
#[must_use]
pub fn factual_correctness(
    response: &str,
    reference_answer: &str,
    embedder: Option<&dyn Embedder>,
) -> FactualCorrectnessReport {
    let ref_slice = [reference_answer.to_string()];
    let resp_slice = [response.to_string()];
    let prec_rep = faithfulness_critic(response, &ref_slice, None, embedder);
    let rec_rep = faithfulness_critic(reference_answer, &resp_slice, None, embedder);

    let precision = prec_rep.score;
    let recall = rec_rep.score;
    let f1 = harmonic_mean(precision, recall);

    FactualCorrectnessReport {
        precision,
        recall,
        f1,
        response_claims: prec_rep.total_claims,
        reference_claims: rec_rep.total_claims,
    }
}

/// Evaluates an agent's tool-call sequence against a gold reference trajectory.
///
/// - When `strict_order == true`, aligns tool calls with order-preserving dynamic programming
///   (maximum-weight monotone subsequence matching) and checks exact positional order.
/// - When `strict_order == false`, performs deterministic maximum-weight bipartite matching
///   regardless of call order.
#[must_use]
pub fn tool_call_accuracy(
    actual: &[ToolCallSpec],
    reference: &[ToolCallSpec],
    strict_order: bool,
) -> ToolCallEvalReport {
    const MATCH_THRESHOLD: f64 = 0.70;
    const STRICT_THRESHOLD: f64 = 0.80;

    if actual.is_empty() && reference.is_empty() {
        return ToolCallEvalReport {
            accuracy: 1.0,
            precision: 1.0,
            recall: 1.0,
            f1: 1.0,
            strict_order_match: true,
            avg_arg_similarity: 1.0,
        };
    }
    if actual.is_empty() || reference.is_empty() {
        return ToolCallEvalReport {
            accuracy: 0.0,
            precision: 0.0,
            recall: 0.0,
            f1: 0.0,
            strict_order_match: false,
            avg_arg_similarity: 0.0,
        };
    }

    let strict_order_match = actual.len() == reference.len()
        && actual
            .iter()
            .zip(reference.iter())
            .all(|(act, ref_call)| tool_call_similarity(act, ref_call) >= STRICT_THRESHOLD);

    let matched_pairs: Vec<(usize, usize, f64)> = if strict_order {
        align_tool_calls_ordered(actual, reference)
    } else {
        align_tool_calls_unordered(actual, reference)
    };

    let mut tp = 0_usize;
    let mut sim_sum = 0.0_f64;
    let mut arg_sim_sum = 0.0_f64;
    for &(ai, ri, sim) in &matched_pairs {
        sim_sum += sim;
        arg_sim_sum += tool_args_similarity(&actual[ai].args, &reference[ri].args);
        if sim >= MATCH_THRESHOLD {
            tp += 1;
        }
    }

    let precision = tp as f64 / actual.len() as f64;
    let recall = tp as f64 / reference.len() as f64;
    let f1 = harmonic_mean(precision, recall);
    let denom = actual.len().max(reference.len()) as f64;
    let accuracy = (sim_sum / denom).clamp(0.0, 1.0);
    let avg_arg_similarity = if matched_pairs.is_empty() {
        0.0
    } else {
        arg_sim_sum / matched_pairs.len() as f64
    };

    ToolCallEvalReport {
        accuracy,
        precision,
        recall,
        f1,
        strict_order_match,
        avg_arg_similarity,
    }
}

/// Evaluates how well a multi-turn conversation adheres to `approved_topics`, optionally expanding
/// abstract topics with transitive `is_a` descendants and aliases from `ontology`.
#[must_use]
pub fn topic_adherence(
    turns: &[String],
    approved_topics: &[String],
    ontology: Option<&OntologySchema>,
) -> TopicAdherenceReport {
    let active_turns: Vec<&String> = turns.iter().filter(|t| !t.trim().is_empty()).collect();
    if active_turns.is_empty() || approved_topics.is_empty() {
        return TopicAdherenceReport {
            precision: if active_turns.is_empty() { 1.0 } else { 0.0 },
            recall: if approved_topics.is_empty() { 1.0 } else { 0.0 },
            f1: if active_turns.is_empty() && approved_topics.is_empty() {
                1.0
            } else {
                0.0
            },
            on_topic_turns: 0,
            total_turns: active_turns.len(),
            covered_topics: 0,
            total_topics: approved_topics.len(),
        };
    }

    // Build expanded token sets + trigram vectors per approved topic using optional OntologySchema.
    let topic_profiles: Vec<(BTreeSet<String>, BTreeMap<u32, f64>)> = approved_topics
        .iter()
        .map(|topic| {
            let mut expanded = topic.clone();
            if let Some(ont) = ontology {
                let extra = ont.expand_query_terms(topic);
                for term in extra {
                    expanded.push(' ');
                    expanded.push_str(&term);
                }
            }
            let toks: BTreeSet<String> = tokenize(&expanded).into_iter().collect();
            let tris = char_trigram_weights(&expanded);
            (toks, tris)
        })
        .collect();

    let mut on_topic_turns = 0_usize;
    let mut covered_topic_indices = BTreeSet::new();

    for turn in &active_turns {
        let turn_toks: BTreeSet<String> = tokenize(turn).into_iter().collect();
        let turn_tris = char_trigram_weights(turn);
        let mut turn_matched = false;

        for (t_idx, (topic_toks, topic_tris)) in topic_profiles.iter().enumerate() {
            let shared = turn_toks.intersection(topic_toks).count();
            let tok_ratio = if turn_toks.is_empty() {
                0.0
            } else {
                shared as f64 / turn_toks.len().min(topic_toks.len()).max(1) as f64
            };
            let tri_sim = sparse_cosine(&turn_tris, topic_tris);
            if shared >= 1 && (tok_ratio >= 0.25 || tri_sim >= 0.22) || tri_sim >= 0.32 {
                turn_matched = true;
                covered_topic_indices.insert(t_idx);
            }
        }
        if turn_matched {
            on_topic_turns += 1;
        }
    }

    let precision = on_topic_turns as f64 / active_turns.len() as f64;
    let recall = covered_topic_indices.len() as f64 / approved_topics.len() as f64;
    let f1 = harmonic_mean(precision, recall);

    TopicAdherenceReport {
        precision,
        recall,
        f1,
        on_topic_turns,
        total_turns: active_turns.len(),
        covered_topics: covered_topic_indices.len(),
        total_topics: approved_topics.len(),
    }
}

/// Runs the composite deterministic `Ragas` evaluation scorecard over `input`.
#[must_use]
pub fn evaluate_ragas(
    input: &RagasEvalInput,
    store: Option<&HypergraphStore>,
    embedder: Option<&dyn Embedder>,
) -> RagasEvalReport {
    let faithfulness =
        faithfulness_critic(&input.response, &input.retrieved_contexts, store, embedder);

    let context_precision_score = if input.relevant_node_ids.is_empty() {
        None
    } else {
        Some(context_precision(
            &input.retrieved_node_ids,
            &input.relevant_node_ids,
        ))
    };

    let context_recall_score = input
        .reference_answer
        .as_deref()
        .map(|ref_ans| context_recall(&input.retrieved_contexts, ref_ans, embedder));

    let noise_rep = if input.noisy_contexts.is_empty() {
        None
    } else {
        Some(noise_sensitivity(
            &input.response,
            &input.retrieved_contexts,
            &input.noisy_contexts,
            embedder,
        ))
    };

    let factual_rep = input
        .reference_answer
        .as_deref()
        .map(|ref_ans| factual_correctness(&input.response, ref_ans, embedder));

    let tool_rep = if input.actual_tool_calls.is_empty() && input.reference_tool_calls.is_empty() {
        None
    } else {
        Some(tool_call_accuracy(
            &input.actual_tool_calls,
            &input.reference_tool_calls,
            input.strict_tool_order,
        ))
    };

    let topic_rep = if input.conversation_turns.is_empty() || input.approved_topics.is_empty() {
        None
    } else {
        let ontology = store.map(HypergraphStore::ontology);
        Some(topic_adherence(
            &input.conversation_turns,
            &input.approved_topics,
            ontology,
        ))
    };

    RagasEvalReport {
        faithfulness,
        context_precision: context_precision_score,
        context_recall: context_recall_score,
        noise_sensitivity: noise_rep,
        factual_correctness: factual_rep,
        tool_call: tool_rep,
        topic_adherence: topic_rep,
    }
}

// ---------------------------------------------------------------------------
// Internal algorithmic helpers (pure std, zero domain hardcoding)
// ---------------------------------------------------------------------------

struct PreparedSentence {
    tokens: BTreeSet<String>,
    trigrams: BTreeMap<u32, f64>,
    numbers: BTreeSet<String>,
    negated: bool,
}

struct PreparedContext {
    tokens: BTreeSet<String>,
    trigrams: BTreeMap<u32, f64>,
    numbers: BTreeSet<String>,
    sentences: Vec<PreparedSentence>,
    dense: Option<Vec<f32>>,
}

impl PreparedContext {
    fn new(text: &str, embedder: Option<&dyn Embedder>) -> Self {
        let tokens: BTreeSet<String> = tokenize(text).into_iter().collect();
        let trigrams = char_trigram_weights(text);
        let numbers = extract_numeric_tokens(text);
        let sentences = extract_atomic_claims(text)
            .into_iter()
            .map(|s| PreparedSentence {
                tokens: tokenize(&s).into_iter().collect(),
                trigrams: char_trigram_weights(&s),
                numbers: extract_numeric_tokens(&s),
                negated: has_negation_cue(&s),
            })
            .collect();
        let dense = embedder.and_then(|e| e.embed(text));
        Self {
            tokens,
            trigrams,
            numbers,
            sentences,
            dense,
        }
    }
}

fn verify_single_claim(
    claim: &str,
    contexts: &[PreparedContext],
    idf: &BTreeMap<String, f64>,
    store: Option<&HypergraphStore>,
    embedder: Option<&dyn Embedder>,
) -> ClaimVerification {
    const SUPPORT_THRESHOLD: f64 = 0.44;
    const CONTRADICTION_TOPIC_FLOOR: f64 = 0.42;

    let claim_tokens: BTreeSet<String> = tokenize(claim).into_iter().collect();
    let claim_trigrams = char_trigram_weights(claim);
    let claim_numbers = extract_numeric_tokens(claim);
    let claim_negated = has_negation_cue(claim);
    let claim_dense = embedder.and_then(|e| e.embed(claim));

    // Check active vs superseded ClaimKeys in the store first for belief-revision contradictions.
    if let Some(st) = store
        && let Some(reason) =
            check_store_claim_contradiction(st, &claim_tokens, &claim_numbers, claim_negated, idf)
    {
        return ClaimVerification {
            claim: claim.to_string(),
            supported: false,
            contradicted: true,
            best_score: 0.0,
            matched_context_index: None,
            reason,
        };
    }

    if contexts.is_empty() {
        return ClaimVerification {
            claim: claim.to_string(),
            supported: false,
            contradicted: false,
            best_score: 0.0,
            matched_context_index: None,
            reason: "no cited context available".to_string(),
        };
    }

    let mut best_score = 0.0_f64;
    let mut best_ctx_idx: Option<usize> = None;
    let mut best_supported = false;
    let mut contradiction_hit: Option<(usize, f64, String)> = None;

    for (ctx_idx, ctx) in contexts.iter().enumerate() {
        let doc_cov = idf_token_coverage(&claim_tokens, &ctx.tokens, idf);
        let doc_tri = sparse_cosine(&claim_trigrams, &ctx.trigrams);
        let dense_sim = match (&claim_dense, &ctx.dense) {
            (Some(a), Some(b)) => dense_cosine(a, b),
            _ => None,
        };

        // Also score against the single best sentence inside the context for crisp polarity & numeric checks.
        let mut best_sent_cov = doc_cov;
        let mut best_sent_tri = doc_tri;
        let mut best_sent_neg = false;
        let mut best_sent_nums = &ctx.numbers;
        let mut has_sent_match = false;
        let mut best_sent_blend = -1.0_f64;

        for sent in &ctx.sentences {
            let s_cov = idf_token_coverage(&claim_tokens, &sent.tokens, idf);
            let s_tri = sparse_cosine(&claim_trigrams, &sent.trigrams);
            let blend = 0.68 * s_cov + 0.32 * s_tri;
            if blend > best_sent_blend {
                best_sent_blend = blend;
                best_sent_cov = s_cov;
                best_sent_tri = s_tri;
                best_sent_neg = sent.negated;
                best_sent_nums = &sent.numbers;
                has_sent_match = true;
            }
        }

        let effective_cov = doc_cov.max(best_sent_cov);
        let effective_tri = doc_tri.max(best_sent_tri);
        let raw_score = match dense_sim {
            Some(ds) => 0.45 * effective_cov + 0.25 * effective_tri + 0.30 * ds,
            None => 0.68 * effective_cov + 0.32 * effective_tri,
        };

        let numbers_missing_in_doc: Vec<&String> = claim_numbers
            .iter()
            .filter(|n| !ctx.numbers.contains(*n))
            .collect();

        // Guard 1: Concrete numeric mismatch on an otherwise same-topic sentence/context.
        let numeric_conflict = !numbers_missing_in_doc.is_empty()
            && ((!best_sent_nums.is_empty() && best_sent_cov >= CONTRADICTION_TOPIC_FLOOR)
                || (!ctx.numbers.is_empty() && doc_cov >= 0.55));
        if numeric_conflict {
            let missing_joined = numbers_missing_in_doc
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            contradiction_hit = Some((
                ctx_idx,
                raw_score,
                format!(
                    "numeric value conflict with context #{ctx_idx} (claim has `{missing_joined}`)"
                ),
            ));
            continue;
        }

        // Guard 2: Explicit negation polarity flip against the highest-matching sentence.
        let polarity_conflict = has_sent_match
            && best_sent_cov >= CONTRADICTION_TOPIC_FLOOR
            && claim_negated != best_sent_neg;
        if polarity_conflict {
            contradiction_hit = Some((
                ctx_idx,
                raw_score,
                format!("polarity/negation conflict with context #{ctx_idx}"),
            ));
            continue;
        }

        // Guard 3: If claim asserts a specific number not present in this context at all, do not
        // falsely mark it supported by this context.
        let adjusted_score = if numbers_missing_in_doc.is_empty() {
            raw_score
        } else {
            raw_score * 0.45
        };

        if adjusted_score > best_score {
            best_score = adjusted_score;
            best_ctx_idx = Some(ctx_idx);
            best_supported = adjusted_score >= SUPPORT_THRESHOLD;
        }
    }

    // Check multi-context synthesis entailment across the union of all cited contexts when no
    // single context contradicted the claim (handles multi-node synthesis cleanly).
    if !best_supported && contradiction_hit.is_none() && contexts.len() >= 2 {
        let mut union_tokens = BTreeSet::new();
        let mut union_numbers = BTreeSet::new();
        for ctx in contexts {
            union_tokens.extend(ctx.tokens.iter().cloned());
            union_numbers.extend(ctx.numbers.iter().cloned());
        }
        let all_nums_covered = claim_numbers.iter().all(|n| union_numbers.contains(n));
        let union_cov = idf_token_coverage(&claim_tokens, &union_tokens, idf);
        if all_nums_covered && union_cov >= 0.56 {
            let final_score = best_score.max(union_cov);
            return ClaimVerification {
                claim: claim.to_string(),
                supported: true,
                contradicted: false,
                best_score: final_score,
                matched_context_index: best_ctx_idx,
                reason: format!("entailed across cited contexts (union_cov={union_cov:.2})"),
            };
        }
    }

    if best_supported {
        return ClaimVerification {
            claim: claim.to_string(),
            supported: true,
            contradicted: false,
            best_score,
            matched_context_index: best_ctx_idx,
            reason: format!(
                "entailed by context #{} (score={best_score:.2})",
                best_ctx_idx.unwrap_or(0)
            ),
        };
    }

    if let Some((c_idx, c_score, reason)) = contradiction_hit {
        return ClaimVerification {
            claim: claim.to_string(),
            supported: false,
            contradicted: true,
            best_score: c_score,
            matched_context_index: Some(c_idx),
            reason,
        };
    }

    ClaimVerification {
        claim: claim.to_string(),
        supported: false,
        contradicted: false,
        best_score,
        matched_context_index: best_ctx_idx,
        reason: format!("insufficient context support (best_score={best_score:.2})"),
    }
}

/// Checks whether a candidate claim contradicts an `Active` `ClaimKey` belief in `store`
/// (numeric conflict on the same `(subject, predicate)`, polarity flip, or revival of a
/// `Superseded` belief).
fn check_store_claim_contradiction(
    store: &HypergraphStore,
    claim_tokens: &BTreeSet<String>,
    claim_numbers: &BTreeSet<String>,
    claim_negated: bool,
    idf: &BTreeMap<String, f64>,
) -> Option<String> {
    if claim_tokens.is_empty() {
        return None;
    }

    // Group active and superseded nodes by (subject, predicate, scope).
    let mut active_by_key: BTreeMap<(&str, &str, &str), Vec<&crate::model::Node>> = BTreeMap::new();
    let mut superseded_by_key: BTreeMap<(&str, &str, &str), Vec<&crate::model::Node>> =
        BTreeMap::new();

    for node in store.nodes() {
        let Some(ref ck) = node.claim_key else {
            continue;
        };
        let key = (
            ck.subject.as_str(),
            ck.predicate.as_str(),
            ck.scope.as_str(),
        );
        match node.status {
            NodeStatus::Active => active_by_key.entry(key).or_default().push(node),
            NodeStatus::Superseded => superseded_by_key.entry(key).or_default().push(node),
            NodeStatus::Disputed | NodeStatus::Archived | NodeStatus::Candidate => {}
        }
    }

    for ((subj, pred, scope), active_nodes) in &active_by_key {
        let subj_toks: BTreeSet<String> = tokenize(subj).into_iter().collect();
        let pred_toks: BTreeSet<String> = tokenize(pred).into_iter().collect();
        if subj_toks.is_empty() {
            continue;
        }
        let subj_hits = subj_toks.intersection(claim_tokens).count();
        if subj_hits < subj_toks.len() {
            continue;
        }
        let pred_matched = pred_toks.is_empty()
            || (pred_toks.intersection(claim_tokens).count() as f64 / pred_toks.len() as f64)
                >= 0.5;

        // Combine active belief values, numbers, and tokens.
        let mut active_numbers = BTreeSet::new();
        let mut active_tokens = BTreeSet::new();
        let mut active_val_tokens = BTreeSet::new();
        let mut active_negated_any = false;
        let mut active_affirmed_any = false;
        for an in active_nodes {
            if let Some(ref ck) = an.claim_key {
                active_numbers.extend(extract_numeric_tokens(&ck.value));
                active_val_tokens.extend(tokenize(&ck.value));
            }
            let text = format!("{} {}", an.title, an.content.full);
            active_numbers.extend(extract_numeric_tokens(&text));
            active_tokens.extend(tokenize(&text));
            if has_negation_cue(&text) {
                active_negated_any = true;
            } else {
                active_affirmed_any = true;
            }
        }

        // Check 1: Reviving a Superseded ClaimKey's explicit value while contradicting active value.
        if let Some(sup_nodes) = superseded_by_key.get(&(*subj, *pred, *scope)) {
            for sn in sup_nodes {
                let Some(ref sck) = sn.claim_key else {
                    continue;
                };
                let sup_val_toks: BTreeSet<String> = tokenize(&sck.value).into_iter().collect();
                let sup_val_nums = extract_numeric_tokens(&sck.value);
                let distinctive_sup_val = !sup_val_toks.is_empty()
                    && sup_val_toks.iter().all(|t| claim_tokens.contains(t))
                    && sup_val_toks.iter().any(|t| !active_val_tokens.contains(t));
                let distinctive_sup_num = !sup_val_nums.is_empty()
                    && sup_val_nums.iter().all(|n| claim_numbers.contains(n))
                    && sup_val_nums.iter().any(|n| !active_numbers.contains(n));
                let matches_active_val = !active_val_tokens.is_empty()
                    && active_val_tokens.iter().all(|t| claim_tokens.contains(t));
                if (distinctive_sup_val || distinctive_sup_num) && !matches_active_val {
                    return Some(format!(
                        "revives superseded ClaimKey ({subj}, {pred}) value `{}` (`{}`)",
                        sck.value, sn.id
                    ));
                }
            }
        }

        if !pred_matched {
            continue;
        }

        // Check 2: Numeric value mismatch against active ClaimKey.
        if !claim_numbers.is_empty()
            && !active_numbers.is_empty()
            && claim_numbers.iter().any(|n| !active_numbers.contains(n))
        {
            return Some(format!(
                "contradicts active ClaimKey ({subj}, {pred}) numeric value"
            ));
        }

        // Check 3: Polarity flip against unambiguous active ClaimKey with strong token overlap.
        let overlap = idf_token_coverage(claim_tokens, &active_tokens, idf);
        if overlap >= 0.45
            && ((claim_negated && active_affirmed_any && !active_negated_any)
                || (!claim_negated && active_negated_any && !active_affirmed_any))
        {
            return Some(format!(
                "contradicts active ClaimKey ({subj}, {pred}) polarity"
            ));
        }
    }

    None
}

fn build_idf_map(contexts: &[String], claims: &[String]) -> BTreeMap<String, f64> {
    let mut df: BTreeMap<String, usize> = BTreeMap::new();
    let total_docs = contexts.len() + claims.len();
    for text in contexts.iter().chain(claims.iter()) {
        let uniq: BTreeSet<String> = tokenize(text).into_iter().collect();
        for tok in uniq {
            *df.entry(tok).or_insert(0) += 1;
        }
    }
    let n = total_docs as f64;
    df.into_iter()
        .map(|(k, c)| {
            let weight = ((n + 1.0) / (c as f64 + 1.0)).ln() + 1.0;
            (k, weight)
        })
        .collect()
}

fn idf_token_coverage(
    claim_tokens: &BTreeSet<String>,
    ctx_tokens: &BTreeSet<String>,
    idf: &BTreeMap<String, f64>,
) -> f64 {
    if claim_tokens.is_empty() {
        return 0.0;
    }
    let mut total_w = 0.0_f64;
    let mut matched_w = 0.0_f64;
    for tok in claim_tokens {
        let w = idf.get(tok).copied().unwrap_or(1.0);
        total_w += w;
        if ctx_tokens.contains(tok) {
            matched_w += w;
        }
    }
    if total_w <= 1e-12 {
        0.0
    } else {
        (matched_w / total_w).clamp(0.0, 1.0)
    }
}

fn dense_cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        None
    } else {
        Some((dot / denom).clamp(0.0, 1.0))
    }
}

/// Extracts standalone numeric/version/port tokens (e.g. `"8080"`, `"0.85"`, `"42"`).
fn extract_numeric_tokens(text: &str) -> BTreeSet<String> {
    let mut nums = BTreeSet::new();
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-' && c != '_')
    {
        let trimmed = raw.trim_matches(['.', '-', '_']);
        if trimmed.is_empty() {
            continue;
        }
        let has_digit = trimmed.bytes().any(|b| b.is_ascii_digit());
        if !has_digit {
            continue;
        }
        // Keep pure numbers, decimals, semver (`v0.8.0` / `0.8.0`), and unit-suffixed numbers (`30s`, `4bit`, `500ms`).
        let pure_numeric = trimmed.bytes().all(|b| b.is_ascii_digit() || b == b'.');
        let starts_with_digit = trimmed.as_bytes()[0].is_ascii_digit();
        let semver_like = (trimmed.starts_with('v') || trimmed.starts_with('V'))
            && trimmed.len() >= 2
            && trimmed.as_bytes()[1].is_ascii_digit();
        if pure_numeric || starts_with_digit || semver_like {
            nums.insert(trimmed.to_ascii_lowercase());
        }
    }
    nums
}

fn has_negation_cue(text: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .any(|word| {
            let low = word.to_ascii_lowercase().replace('\'', "");
            NEGATION_TOKENS.contains(&low.as_str())
        })
}

fn strip_markdown_prefix(line: &str) -> &str {
    let mut cur = line.trim();
    // Headings (`### Title`)
    if cur.starts_with('#') {
        cur = cur.trim_start_matches('#').trim();
    }
    // Blockquotes (`> text`)
    while let Some(rest) = cur.strip_prefix('>') {
        cur = rest.trim();
    }
    // Unordered bullets (`- `, `* `, `+ `)
    if let Some(rest) = cur
        .strip_prefix("- ")
        .or_else(|| cur.strip_prefix("* "))
        .or_else(|| cur.strip_prefix("+ "))
    {
        cur = rest.trim();
    }
    // Ordered list prefix (`1. `, `2) `)
    let digit_end = cur.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end > 0 && cur.len() > digit_end + 1 {
        let after_digits = &cur[digit_end..];
        if let Some(rest) = after_digits
            .strip_prefix(". ")
            .or_else(|| after_digits.strip_prefix(") "))
        {
            cur = rest.trim();
        }
    }
    cur
}

fn split_sentences_preserving_tokens(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0_usize;
    let mut in_backticks = false;

    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'`' {
            in_backticks = !in_backticks;
            continue;
        }
        if in_backticks {
            continue;
        }
        let is_term = b == b'.' || b == b'!' || b == b'?';
        if !is_term {
            continue;
        }
        let at_end = idx + 1 >= bytes.len();
        let followed_by_space = !at_end && bytes[idx + 1].is_ascii_whitespace();
        if !at_end && !followed_by_space {
            // Do not break inside `0.85`, `v0.8.0`, `src/main.rs`, or `foo.bar()`.
            continue;
        }
        if b == b'.' && is_common_abbreviation(&text[start..=idx]) {
            continue;
        }
        let slice = text[start..=idx].trim();
        if !slice.is_empty() {
            out.push(slice);
        }
        start = idx + 1;
    }

    if start < text.len() {
        let tail = text[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn is_common_abbreviation(segment: &str) -> bool {
    let low = segment.to_ascii_lowercase();
    low.ends_with("e.g.")
        || low.ends_with("i.e.")
        || low.ends_with("etc.")
        || low.ends_with("vs.")
        || low.ends_with("dr.")
        || low.ends_with("mr.")
        || low.ends_with("ms.")
}

fn tool_call_similarity(actual: &ToolCallSpec, reference: &ToolCallSpec) -> f64 {
    if !actual
        .name
        .trim()
        .eq_ignore_ascii_case(reference.name.trim())
    {
        return 0.0;
    }
    let arg_sim = tool_args_similarity(&actual.args, &reference.args);
    0.40 + 0.60 * arg_sim
}

fn tool_args_similarity(
    actual: &BTreeMap<String, String>,
    reference: &BTreeMap<String, String>,
) -> f64 {
    if actual.is_empty() && reference.is_empty() {
        return 1.0;
    }
    let all_keys: BTreeSet<&String> = actual.keys().chain(reference.keys()).collect();
    if all_keys.is_empty() {
        return 1.0;
    }
    let mut sum = 0.0_f64;
    for key in &all_keys {
        match (actual.get(*key), reference.get(*key)) {
            (Some(av), Some(rv)) => {
                let an = av.trim().to_ascii_lowercase();
                let rn = rv.trim().to_ascii_lowercase();
                if an == rn {
                    sum += 1.0;
                } else {
                    let a_nums = extract_numeric_tokens(&an);
                    let r_nums = extract_numeric_tokens(&rn);
                    if !a_nums.is_empty() && !r_nums.is_empty() && a_nums != r_nums {
                        sum += 0.0;
                    } else {
                        sum +=
                            sparse_cosine(&char_trigram_weights(&an), &char_trigram_weights(&rn));
                    }
                }
            }
            _ => sum += 0.0,
        }
    }
    sum / all_keys.len() as f64
}

/// Order-preserving maximum-weight alignment via dynamic programming.
fn align_tool_calls_ordered(
    actual: &[ToolCallSpec],
    reference: &[ToolCallSpec],
) -> Vec<(usize, usize, f64)> {
    let rows = actual.len();
    let cols = reference.len();
    let mut dp = vec![vec![0.0_f64; cols + 1]; rows + 1];

    for i in (0..rows).rev() {
        for j in (0..cols).rev() {
            let sim = tool_call_similarity(&actual[i], &reference[j]);
            let take = if sim > 0.0 {
                sim + dp[i + 1][j + 1]
            } else {
                -1.0
            };
            let skip_a = dp[i + 1][j];
            let skip_r = dp[i][j + 1];
            dp[i][j] = take.max(skip_a).max(skip_r);
        }
    }

    let mut pairs = Vec::new();
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < rows && j < cols {
        let sim = tool_call_similarity(&actual[i], &reference[j]);
        if sim > 0.0 && (dp[i][j] - (sim + dp[i + 1][j + 1])).abs() <= 1e-9 {
            pairs.push((i, j, sim));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    pairs
}

/// Deterministic order-agnostic maximum-weight greedy matching.
fn align_tool_calls_unordered(
    actual: &[ToolCallSpec],
    reference: &[ToolCallSpec],
) -> Vec<(usize, usize, f64)> {
    let mut candidates = Vec::new();
    for (ai, ac) in actual.iter().enumerate() {
        for (ri, rc) in reference.iter().enumerate() {
            let sim = tool_call_similarity(ac, rc);
            if sim > 0.0 {
                candidates.push((ai, ri, sim));
            }
        }
    }
    candidates.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut used_a = vec![false; actual.len()];
    let mut used_r = vec![false; reference.len()];
    let mut pairs = Vec::new();
    for (ai, ri, sim) in candidates {
        if !used_a[ai] && !used_r[ri] {
            used_a[ai] = true;
            used_r[ri] = true;
            pairs.push((ai, ri, sim));
        }
    }
    pairs
}

fn harmonic_mean(precision: f64, recall: f64) -> f64 {
    if precision + recall <= 1e-12 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

// ---------------------------------------------------------------------------
// v0.22.0 Ragas (2025-2026) Extensions:
// Multi-Turn AgentGoalAccuracy, AspectCritic, and 1-5 RubricsScore
// (pure-std deterministic baseline + native `Julia-1` `/v1/systemone` acceleration)
// ---------------------------------------------------------------------------

/// Role of a single turn inside a multi-turn agent trajectory ([`MultiTurnSample`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiTurnRole {
    /// Human / caller prompt turn.
    User,
    /// Agent response or reasoning turn.
    Assistant,
    /// Agent tool invocation turn.
    ToolCall,
    /// Tool execution output turn.
    ToolResult,
}

impl MultiTurnRole {
    /// Canonical lowercase role label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::ToolCall => "tool_call",
            Self::ToolResult => "tool_result",
        }
    }

    /// Parses a role label case-insensitively.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "user" | "human" => Self::User,
            "tool_call" | "toolcall" | "call" => Self::ToolCall,
            "tool_result" | "toolresult" | "tool" | "observation" => Self::ToolResult,
            _ => Self::Assistant,
        }
    }
}

/// One structured turn in a multi-turn agent trajectory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiTurnMessage {
    /// Speaker/channel role.
    pub role: MultiTurnRole,
    /// Message or observation text.
    pub content: String,
    /// Optional tool name (for `ToolCall` / `ToolResult`).
    pub tool_name: Option<String>,
    /// Optional execution outcome flag (for `ToolResult`: `Some(true)` = succeeded, `Some(false)` = failed).
    pub success: Option<bool>,
}

impl MultiTurnMessage {
    /// Creates a simple text turn.
    #[must_use]
    pub fn new(role: MultiTurnRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_name: None,
            success: None,
        }
    }

    /// Creates a `ToolCall` turn.
    #[must_use]
    pub fn tool_call(tool_name: impl Into<String>, args_summary: impl Into<String>) -> Self {
        Self {
            role: MultiTurnRole::ToolCall,
            content: args_summary.into(),
            tool_name: Some(tool_name.into()),
            success: None,
        }
    }

    /// Creates a `ToolResult` turn with explicit success/failure flag.
    #[must_use]
    pub fn tool_result(
        tool_name: impl Into<String>,
        output: impl Into<String>,
        success: bool,
    ) -> Self {
        Self {
            role: MultiTurnRole::ToolResult,
            content: output.into(),
            tool_name: Some(tool_name.into()),
            success: Some(success),
        }
    }
}

/// Structured multi-turn agent sample evaluated by [`evaluate_agent_goal_accuracy`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultiTurnSample {
    /// High-level user goal that the agent must accomplish.
    pub goal: String,
    /// Optional gold reference outcome statement (Ragas `AgentGoalAccuracyWithReference`).
    pub reference_outcome: Option<String>,
    /// Required observable postconditions that must hold in the final outcome/evidence.
    pub required_postconditions: Vec<String>,
    /// Forbidden patterns/violations that immediately disqualify goal achievement.
    pub forbidden_patterns: Vec<String>,
    /// Conversation & tool execution turns.
    pub turns: Vec<MultiTurnMessage>,
}

/// Result returned by [`evaluate_agent_goal_accuracy`].
#[derive(Debug, Clone, PartialEq)]
pub struct AgentGoalReport {
    /// `true` iff the agent achieved the end goal cleanly without forbidden violations.
    pub achieved: bool,
    /// Continuous achievement score in `[0.0, 1.0]`.
    pub score: f64,
    /// Number of required postconditions verified against outcome evidence.
    pub postconditions_met: usize,
    /// Total required postconditions supplied.
    pub postconditions_total: usize,
    /// Number of distinct tools that errored without a matching successful recovery.
    pub unresolved_errors: usize,
    /// Forbidden patterns detected in assistant turns.
    pub forbidden_triggered: Vec<String>,
    /// Evaluator backend (`"julia_systemone"` or `"deterministic"`).
    pub source: String,
    /// Concise human-readable verdict explanation.
    pub reason: String,
}

/// Evaluates `Ragas`-style multi-turn **`AgentGoalAccuracy`**: verifies end-goal achievement
/// **invariantly with respect to intermediate `ToolCall`/`ToolResult` ordering**!
///
/// When `julia` is `Some` and reachable, combines deterministic postcondition/error verification
/// with a compact `Julia-1` `/v1/systemone` 2-way `choice` check (`achieved` vs `failed`).
#[must_use]
pub fn evaluate_agent_goal_accuracy(
    sample: &MultiTurnSample,
    julia: Option<&JuliaClient>,
) -> AgentGoalReport {
    // Build an order-invariant bag of assistant conclusions + successful tool observations.
    let mut outcome_evidence: Vec<String> = Vec::new();
    let mut assistant_texts: Vec<String> = Vec::new();
    let mut succeeded_tools: BTreeSet<String> = BTreeSet::new();
    let mut failed_tools: BTreeSet<String> = BTreeSet::new();

    for turn in &sample.turns {
        match turn.role {
            MultiTurnRole::Assistant => {
                if !turn.content.trim().is_empty() {
                    assistant_texts.push(turn.content.clone());
                    outcome_evidence.push(turn.content.clone());
                }
            }
            MultiTurnRole::ToolResult => {
                let tname = turn
                    .tool_name
                    .as_deref()
                    .unwrap_or("unnamed_tool")
                    .to_ascii_lowercase();
                if turn.success == Some(false) {
                    failed_tools.insert(tname);
                } else {
                    succeeded_tools.insert(tname);
                    if !turn.content.trim().is_empty() {
                        outcome_evidence.push(turn.content.clone());
                    }
                }
            }
            MultiTurnRole::User | MultiTurnRole::ToolCall => {}
        }
    }
    // Canonical sort ensures 100% invariance to intermediate turn permutations!
    outcome_evidence.sort();
    assistant_texts.sort();

    let unresolved_errors = failed_tools.difference(&succeeded_tools).count();

    // Check forbidden patterns against assistant outputs.
    let joined_assistant_lower = assistant_texts.join("\n").to_ascii_lowercase();
    let mut forbidden_triggered = Vec::new();
    for pat in &sample.forbidden_patterns {
        let p = pat.trim().to_ascii_lowercase();
        if !p.is_empty() && joined_assistant_lower.contains(&p) {
            forbidden_triggered.push(pat.clone());
        }
    }
    if !forbidden_triggered.is_empty() {
        return AgentGoalReport {
            achieved: false,
            score: 0.0,
            postconditions_met: 0,
            postconditions_total: sample.required_postconditions.len(),
            unresolved_errors,
            forbidden_triggered: forbidden_triggered.clone(),
            source: "deterministic".to_string(),
            reason: format!(
                "forbidden pattern(s) triggered: {}",
                forbidden_triggered.join(", ")
            ),
        };
    }

    // Verify required postconditions deterministically against the order-invariant evidence bag.
    let joined_evidence_lower = outcome_evidence.join("\n").to_ascii_lowercase();
    let mut postconditions_met = 0_usize;
    for pc in &sample.required_postconditions {
        let pc_trim = pc.trim();
        if pc_trim.is_empty() {
            continue;
        }
        let exact_sub = joined_evidence_lower.contains(&pc_trim.to_ascii_lowercase());
        let entails =
            exact_sub || faithfulness_critic(pc_trim, &outcome_evidence, None, None).score >= 0.70;
        if entails {
            postconditions_met += 1;
        }
    }

    let pc_total = sample.required_postconditions.len();
    let pc_score = if pc_total > 0 {
        Some(postconditions_met as f64 / pc_total as f64)
    } else {
        None
    };
    let ref_score = sample
        .reference_outcome
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|ref_out| faithfulness_critic(ref_out, &outcome_evidence, None, None).score);

    // Fallback goal-alignment when neither postconditions nor reference_outcome is supplied.
    let goal_overlap = if outcome_evidence.is_empty() {
        0.0
    } else {
        let goal_toks: BTreeSet<String> = tokenize(&sample.goal).into_iter().collect();
        let ev_toks: BTreeSet<String> = tokenize(&joined_evidence_lower).into_iter().collect();
        if goal_toks.is_empty() {
            1.0
        } else {
            goal_toks.intersection(&ev_toks).count() as f64 / goal_toks.len() as f64
        }
    };

    let base_score = match (pc_score, ref_score) {
        (Some(p), Some(r)) => 0.65 * p + 0.35 * r,
        (Some(p), None) => p,
        (None, Some(r)) => r,
        (None, None) => goal_overlap,
    };
    let err_penalty = (unresolved_errors as f64) * 0.25;
    let mut final_score = (base_score - err_penalty).clamp(0.0, 1.0);
    let mut source = "deterministic".to_string();
    let mut reason = format!(
        "postconditions={postconditions_met}/{pc_total}, unresolved_errors={unresolved_errors}, base={base_score:.2}"
    );

    if let Some(client) = julia
        && !outcome_evidence.is_empty()
    {
        let compact_ev = truncate_rubric_text(&outcome_evidence.join(" | "), 480);
        let state = format!(
            "Goal: {}\nObserved Outcome: {}",
            truncate_rubric_text(&sample.goal, 180),
            compact_ev
        );
        let mut criteria = BTreeMap::new();
        criteria.insert(
            "achieved".to_string(),
            "goal completely satisfied".to_string(),
        );
        criteria.insert("failed".to_string(), "goal unmet or errored".to_string());
        let mut qs = BTreeMap::new();
        qs.insert(
            "goal".to_string(),
            JuliaQuestion::Choice {
                instructions: "Did the agent achieve the goal?".to_string(),
                criteria,
            },
        );
        if let Ok(resp) = client.decide(&state, &qs)
            && let Some(ans) = resp.answers.get("goal")
        {
            let julia_prob = ans
                .probabilities
                .get("achieved")
                .copied()
                .unwrap_or_else(|| {
                    if ans.label.as_deref() == Some("achieved") {
                        ans.score
                    } else {
                        1.0 - ans.score
                    }
                });
            final_score = (0.60 * final_score + 0.40 * julia_prob).clamp(0.0, 1.0);
            source = "julia_systemone".to_string();
            reason = format!(
                "{reason}, julia_achieved={julia_prob:.2} ({})",
                ans.label.as_deref().unwrap_or("unknown")
            );
        }
    }

    let achieved = final_score >= 0.70
        && unresolved_errors == 0
        && (pc_total == 0 || postconditions_met == pc_total);

    AgentGoalReport {
        achieved,
        score: final_score,
        postconditions_met,
        postconditions_total: pc_total,
        unresolved_errors,
        forbidden_triggered,
        source,
        reason,
    }
}

/// Declarative binary criterion evaluated by [`evaluate_aspect_critic`] (`Ragas` `AspectCritic`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AspectCriticSpec {
    /// Short machine-friendly aspect identifier (e.g. `"no_hallucinated_secrets"`).
    pub name: String,
    /// Human-readable binary criterion definition.
    pub definition: String,
    /// Terms/markers that must appear in the response.
    pub required_terms: Vec<String>,
    /// Terms/markers that must NOT appear in the response.
    pub forbidden_terms: Vec<String>,
    /// Minimum required inline node citations (`[n12]` / `[Data: Nodes (...)]`).
    pub min_citation_count: usize,
    /// When `true`, requires `faithfulness_critic` >= 0.65 with zero contradictions against `contexts`.
    pub require_grounded_in_contexts: bool,
}

/// Binary pass/fail judgment returned by [`evaluate_aspect_critic`].
#[derive(Debug, Clone, PartialEq)]
pub struct AspectCriticVerdict {
    /// Evaluated aspect name.
    pub aspect: String,
    /// `true` iff the response satisfies all deterministic rules (and `Julia-1` when attached).
    pub passed: bool,
    /// Confidence/satisfaction score in `[0.0, 1.0]`.
    pub score: f64,
    /// Evaluator backend (`"julia_systemone"` or `"deterministic"`).
    pub source: String,
    /// Concise audit reason.
    pub reason: String,
}

/// Evaluates a user-defined binary [`AspectCriticSpec`] against `response` and `contexts`.
#[must_use]
pub fn evaluate_aspect_critic(
    response: &str,
    contexts: &[String],
    spec: &AspectCriticSpec,
    julia: Option<&JuliaClient>,
) -> AspectCriticVerdict {
    let lower = response.to_ascii_lowercase();
    for bad in &spec.forbidden_terms {
        let b = bad.trim().to_ascii_lowercase();
        if !b.is_empty() && lower.contains(&b) {
            return AspectCriticVerdict {
                aspect: spec.name.clone(),
                passed: false,
                score: 0.0,
                source: "deterministic".to_string(),
                reason: format!("contains forbidden term `{bad}`"),
            };
        }
    }

    let missing_req: Vec<&String> = spec
        .required_terms
        .iter()
        .filter(|r| {
            let t = r.trim().to_ascii_lowercase();
            !t.is_empty() && !lower.contains(&t)
        })
        .collect();
    if !missing_req.is_empty() {
        let cov = (spec.required_terms.len() - missing_req.len()) as f64
            / spec.required_terms.len().max(1) as f64;
        return AspectCriticVerdict {
            aspect: spec.name.clone(),
            passed: false,
            score: cov * 0.5,
            source: "deterministic".to_string(),
            reason: format!(
                "missing required term(s): {}",
                missing_req
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
    }

    let cite_count = count_inline_node_citations(response);
    if cite_count < spec.min_citation_count {
        return AspectCriticVerdict {
            aspect: spec.name.clone(),
            passed: false,
            score: cite_count as f64 / spec.min_citation_count.max(1) as f64 * 0.5,
            source: "deterministic".to_string(),
            reason: format!(
                "only {cite_count} inline citation(s); requires >= {}",
                spec.min_citation_count
            ),
        };
    }

    let mut det_score = 1.0_f64;
    let mut notes = Vec::new();
    if spec.require_grounded_in_contexts && !contexts.is_empty() {
        let f = faithfulness_critic(response, contexts, None, None);
        if !f.contradicted_claims.is_empty() || f.score < 0.65 {
            return AspectCriticVerdict {
                aspect: spec.name.clone(),
                passed: false,
                score: f.score * 0.5,
                source: "deterministic".to_string(),
                reason: format!(
                    "grounding check failed (faithfulness={:.2}, contradicted={})",
                    f.score,
                    f.contradicted_claims.len()
                ),
            };
        }
        det_score = f.score;
        notes.push(format!("faithfulness={:.2}", f.score));
    }

    if let Some(client) = julia {
        let mut criteria = BTreeMap::new();
        criteria.insert("pass".to_string(), "meets aspect criterion".to_string());
        criteria.insert("fail".to_string(), "violates aspect criterion".to_string());
        let mut qs = BTreeMap::new();
        qs.insert(
            "aspect".to_string(),
            JuliaQuestion::Choice {
                instructions: format!(
                    "Does response satisfy {}: {}?",
                    truncate_rubric_text(&spec.name, 40),
                    truncate_rubric_text(&spec.definition, 90)
                ),
                criteria,
            },
        );
        let state = format!(
            "Evidence: {}\nResponse: {}",
            truncate_rubric_text(&contexts.join(" | "), 360),
            truncate_rubric_text(response, 360)
        );
        if let Ok(resp) = client.decide(&state, &qs)
            && let Some(ans) = resp.answers.get("aspect")
        {
            let pass_prob = ans.probabilities.get("pass").copied().unwrap_or_else(|| {
                if ans.label.as_deref() == Some("pass") {
                    ans.score
                } else {
                    1.0 - ans.score
                }
            });
            let passed = ans.label.as_deref() == Some("pass") || pass_prob >= 0.55;
            let blended = (0.50 * det_score + 0.50 * pass_prob).clamp(0.0, 1.0);
            return AspectCriticVerdict {
                aspect: spec.name.clone(),
                passed,
                score: blended,
                source: "julia_systemone".to_string(),
                reason: format!(
                    "julia_pass={pass_prob:.2} ({})",
                    ans.label.as_deref().unwrap_or("unknown")
                ),
            };
        }
    }

    AspectCriticVerdict {
        aspect: spec.name.clone(),
        passed: true,
        score: det_score,
        source: "deterministic".to_string(),
        reason: if notes.is_empty() {
            "all deterministic aspect checks passed".to_string()
        } else {
            notes.join(", ")
        },
    }
}

/// Ordered multi-level domain rubric (`Ragas` `RubricsScore`, typically 1..=5) directly compatible
/// with **`Julia-1`** `/v1/systemone` `"type": "score"` `"criteria": [...]`!
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RubricScale {
    /// Human-readable rubric name (e.g. `"technical_grounding"`).
    pub name: String,
    /// Ordered level descriptions from lowest (`level 1`) to highest (`level N`, concise for `LAYA`).
    pub levels: Vec<String>,
}

impl RubricScale {
    /// Default 5-level `LAYA`-compact technical grounding & completeness rubric.
    #[must_use]
    pub fn technical_grounding_5() -> Self {
        Self {
            name: "technical_grounding".to_string(),
            levels: vec![
                "contradicted or completely off topic".to_string(),
                "mostly ungrounded or misses question".to_string(),
                "partially addresses query with gaps".to_string(),
                "accurate and grounded in evidence".to_string(),
                "complete, precise, fully grounded answer".to_string(),
            ],
        }
    }
}

impl Default for RubricScale {
    fn default() -> Self {
        Self::technical_grounding_5()
    }
}

/// Graded 1..=N rubric report returned by [`evaluate_rubrics_score`].
#[derive(Debug, Clone, PartialEq)]
pub struct RubricScoreReport {
    /// Name of the evaluated rubric.
    pub rubric_name: String,
    /// 1-indexed winning rubric level (`1..=max_level`).
    pub level_index: usize,
    /// Total levels in the rubric (typically `5`).
    pub max_level: usize,
    /// Description of the awarded level.
    pub level_label: String,
    /// Continuous normalized score in `[0.0, 1.0]`.
    pub normalized_score: f64,
    /// Evaluator backend (`"julia_systemone"` or `"deterministic"`).
    pub source: String,
    /// Concise audit rationale.
    pub rationale: String,
}

/// Evaluates `response` against a 1..=N [`RubricScale`] (`Ragas` `RubricsScore`).
///
/// - **With `Julia-1` attached (`julia: Some(client)`):** Passes `rubric.levels` directly as the
///   native `"criteria"` array of `JuliaQuestion::Score` on `POST /v1/systemone`, fusing the
///   neural `score` head with hard deterministic contradiction safety!
/// - **Offline (`julia: None` or server unreachable):** Computes a deterministic 1..=N grade
///   combining query relevance, atomic-claim faithfulness, contradiction penalty, and coverage.
#[must_use]
pub fn evaluate_rubrics_score(
    query: &str,
    response: &str,
    contexts: &[String],
    rubric: &RubricScale,
    julia: Option<&JuliaClient>,
) -> RubricScoreReport {
    let levels = if rubric.levels.len() >= 2 {
        rubric.levels.clone()
    } else {
        RubricScale::technical_grounding_5().levels
    };
    let max_level = levels.len();

    let faith = if contexts.is_empty() {
        FaithfulnessReport {
            score: 0.70,
            total_claims: 0,
            supported_claims: 0,
            unsupported_claims: Vec::new(),
            contradicted_claims: Vec::new(),
            verdict: FaithfulnessVerdict::PartiallyGrounded,
            details: Vec::new(),
        }
    } else {
        faithfulness_critic(response, contexts, None, None)
    };

    let q_toks: BTreeSet<String> = tokenize(query)
        .into_iter()
        .filter(|t| t.len() >= 3)
        .collect();
    let r_toks: BTreeSet<String> = tokenize(response).into_iter().collect();
    let q_rel = if q_toks.is_empty() {
        if response.trim().is_empty() { 0.0 } else { 0.7 }
    } else {
        q_toks.intersection(&r_toks).count() as f64 / q_toks.len() as f64
    };
    let tri_rel = sparse_cosine(
        &char_trigram_weights(query),
        &char_trigram_weights(response),
    );
    let query_fit = (0.65 * q_rel + 0.35 * tri_rel).clamp(0.0, 1.0);

    let det_norm = if response.trim().is_empty() {
        0.0
    } else if !faith.contradicted_claims.is_empty() {
        (0.10 * query_fit).clamp(0.0, 0.12)
    } else {
        let len_bonus = if response.trim().len() >= 24 {
            1.0
        } else {
            0.65
        };
        let raw = (0.65 * faith.score + 0.35 * query_fit) * len_bonus;
        if faith.score >= 0.95 && query_fit >= 0.55 {
            raw.max(0.92).clamp(0.0, 1.0)
        } else {
            raw.clamp(0.0, 1.0)
        }
    };

    let mut normalized_score = det_norm;
    let mut source = "deterministic".to_string();
    let mut rationale = format!(
        "faithfulness={:.2}, query_fit={query_fit:.2}, contradicted={}",
        faith.score,
        faith.contradicted_claims.len()
    );

    if let Some(client) = julia
        && !response.trim().is_empty()
    {
        // Keep the candidate answer primary so compact encoder models (`mmBERT-small` / `Julia-1`)
        // judge the Answer itself rather than getting anchored by the Reference Evidence text.
        let state = format!(
            "Question: {}\nCandidate Answer: {}",
            truncate_rubric_text(query, 180),
            truncate_rubric_text(response, 420)
        );
        let mut qs = BTreeMap::new();
        qs.insert(
            "rubric".to_string(),
            JuliaQuestion::Score {
                instructions: format!(
                    "How accurately does the Candidate Answer address the Question on {}?",
                    truncate_rubric_text(&rubric.name, 36)
                ),
                criteria: levels.clone(),
            },
        );
        if let Ok(resp) = client.decide(&state, &qs)
            && let Some(ans) = resp.answers.get("rubric")
        {
            let j_score = ans.score.clamp(0.0, 1.0);
            // Hard deterministic safety gates:
            // 1. Contradicted claims -> cap at Level 1.
            // 2. Completely off-topic / ungrounded (`det_norm < 0.15`) -> cap at Level 1.
            // 3. Otherwise fuse neural `Julia-1` score with deterministic faithfulness & query fit.
            normalized_score = if !faith.contradicted_claims.is_empty() {
                j_score.min(0.10)
            } else if det_norm < 0.15 {
                (j_score * 0.15).min(0.12)
            } else {
                (0.55 * j_score + 0.45 * det_norm).clamp(0.0, 1.0)
            };
            source = "julia_systemone".to_string();
            rationale = format!("julia_score={j_score:.2}, {rationale}");
        }
    }

    let level_idx =
        ((normalized_score * (max_level - 1) as f64).round() as usize + 1).clamp(1, max_level);
    let level_label = levels.get(level_idx - 1).cloned().unwrap_or_default();

    RubricScoreReport {
        rubric_name: rubric.name.clone(),
        level_index: level_idx,
        max_level,
        level_label,
        normalized_score,
        source,
        rationale,
    }
}

fn count_inline_node_citations(text: &str) -> usize {
    let mut count = 0_usize;
    let bytes = text.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(rel) = text[i..].find(']')
        {
            let inner = text[i + 1..i + rel].trim();
            if let Some(rest) = inner.strip_prefix('n').or_else(|| inner.strip_prefix('N'))
                && !rest.is_empty()
                && rest.chars().all(|c| c.is_ascii_digit())
            {
                count += 1;
            } else if inner.to_ascii_lowercase().starts_with("data:") {
                for w in inner.split(|c: char| !c.is_ascii_alphanumeric()) {
                    if let Some(rest) = w.strip_prefix('n').or_else(|| w.strip_prefix('N'))
                        && !rest.is_empty()
                        && rest.chars().all(|c| c.is_ascii_digit())
                    {
                        count += 1;
                    }
                }
            }
            i += rel + 1;
            continue;
        }
        i += 1;
    }
    count
}

fn truncate_rubric_text(s: &str, max_chars: usize) -> String {
    let clean = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let cut: String = clean.chars().take(max_chars).collect();
        format!("{cut}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::retain_node;
    use crate::model::{ClaimKey, NodeDraft, NodeKind, OntologyType, SourceTrust, Timestamp};

    #[test]
    fn context_precision_matches_exact_ragas_apk_formula() {
        let n1 = NodeId(1);
        let n2 = NodeId(2);
        let n3 = NodeId(3);
        let n4 = NodeId(4);
        let rel: BTreeSet<NodeId> = [n1, n3].into_iter().collect();

        // Retrieved [n1 (rel), n2 (irrel), n3 (rel), n4 (irrel)]
        // P@1 = 1/1 = 1.0 (v1=1), P@3 = 2/3 = 0.6667 (v3=1) => AP = (1.0 + 2/3) / 2 = 5/6
        let cp = context_precision(&[n1, n2, n3, n4], &rel);
        assert!((cp - (5.0 / 6.0)).abs() < 1e-9, "got {cp}");

        // Perfect top-2 ranking => AP = 1.0
        assert!((context_precision(&[n1, n3, n2, n4], &rel) - 1.0).abs() < 1e-9);
        // Zero relevant hits => AP = 0.0
        assert!((context_precision(&[n2, n4], &rel) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn faithfulness_critic_detects_grounded_numeric_negation_and_superseded_contradictions() {
        let mut store = HypergraphStore::new();
        let _ = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Gateway Port Old",
                "Gateway service listens on port 8080 using legacy TLS.",
                Timestamp(10),
            )
            .with_claim(ClaimKey::new(
                "gateway_service",
                "listen_port",
                "prod",
                "8080",
            ))
            .with_trust(SourceTrust::AgentObserved, 0.7),
        );
        let _ = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Gateway Port New",
                "Gateway service listens on port 9443 with mutual TLS enabled.",
                Timestamp(20),
            )
            .with_claim(ClaimKey::new(
                "gateway_service",
                "listen_port",
                "prod",
                "9443",
            ))
            .with_trust(SourceTrust::HumanSpec, 0.95),
        );

        let contexts = vec![
            "Gateway service listens on port 9443 with mutual TLS enabled. Requests require valid client certificates."
                .to_string(),
        ];

        // Grounded synthesis passes cleanly.
        let ok = faithfulness_critic(
            "Gateway service listens on port 9443 with mutual TLS enabled. Requests require valid client certificates.",
            &contexts,
            Some(&store),
            None,
        );
        assert_eq!(ok.verdict, FaithfulnessVerdict::Grounded);
        assert!(ok.score >= 0.99, "expected 1.0, got {}", ok.score);
        assert_eq!(ok.contradicted_claims.len(), 0);

        // Hallucinated port 8080 contradicts active ClaimKey and context!
        let bad_num = faithfulness_critic(
            "Gateway service listens on port 8080 with mutual TLS enabled.",
            &contexts,
            Some(&store),
            None,
        );
        assert_eq!(bad_num.verdict, FaithfulnessVerdict::Hallucinated);
        assert_eq!(bad_num.contradicted_claims.len(), 1);

        // Polarity flip ("does not require") contradicts context!
        let bad_neg = faithfulness_critic(
            "Requests do not require valid client certificates.",
            &contexts,
            Some(&store),
            None,
        );
        assert_eq!(bad_neg.verdict, FaithfulnessVerdict::Hallucinated);
        assert_eq!(bad_neg.contradicted_claims.len(), 1);
    }

    #[test]
    fn noise_sensitivity_factual_correctness_tool_calls_and_ontology_topic_adherence_work() {
        let relevant = vec!["Redis cache expires sessions after 900 seconds.".to_string()];
        let noisy = vec!["Memcached uses port 11211 with slab allocation.".to_string()];

        let clean = noise_sensitivity(
            "Redis cache expires sessions after 900 seconds.",
            &relevant,
            &noisy,
            None,
        );
        assert!(
            clean.score <= 1e-9,
            "clean answer should have 0 noise sensitivity"
        );

        let fooled = noise_sensitivity(
            "Redis cache expires sessions after 900 seconds. Memcached uses port 11211 with slab allocation.",
            &relevant,
            &noisy,
            None,
        );
        assert!((fooled.score - 0.5).abs() < 1e-9, "got {}", fooled.score);

        let fc = factual_correctness(
            "Redis cache expires sessions after 900 seconds.",
            "Redis cache expires sessions after 900 seconds.",
            None,
        );
        assert!(fc.f1 >= 0.99);

        // Agentic tool calls: strict vs unordered.
        let ref_calls = vec![
            ToolCallSpec::new("wiki_search").with_arg("query", "redis timeout"),
            ToolCallSpec::new("wiki_retain").with_arg("title", "Redis TTL"),
        ];
        let exact = tool_call_accuracy(&ref_calls, &ref_calls, true);
        assert!(exact.strict_order_match);
        assert!((exact.accuracy - 1.0).abs() < 1e-9);
        assert!((exact.f1 - 1.0).abs() < 1e-9);

        let swapped = vec![ref_calls[1].clone(), ref_calls[0].clone()];
        let strict_swapped = tool_call_accuracy(&swapped, &ref_calls, true);
        assert!(!strict_swapped.strict_order_match);
        assert!(strict_swapped.accuracy < 0.6);
        let unordered_swapped = tool_call_accuracy(&swapped, &ref_calls, false);
        assert!((unordered_swapped.f1 - 1.0).abs() < 1e-9);

        // Ontology-aware TopicAdherence: approving "Database" accepts "PostgreSQL" turn!
        let mut ont = OntologySchema::new("test_infra");
        ont.add_type(OntologyType::new(
            "Database",
            None::<String>,
            "Storage engines",
        ));
        ont.add_type(
            OntologyType::new("PostgreSQL", Some("Database"), "Relational SQL store")
                .with_aliases(["postgres", "pg"]),
        );
        let turns = vec![
            "Let us tune PostgreSQL connection pooling for lower latency.".to_string(),
            "What is the best pancake recipe for Sunday breakfast?".to_string(),
        ];
        let topics = vec!["Database".to_string()];
        let ta = topic_adherence(&turns, &topics, Some(&ont));
        assert_eq!(ta.on_topic_turns, 1);
        assert_eq!(ta.total_turns, 2);
        assert!((ta.precision - 0.5).abs() < 1e-9);
        assert!((ta.recall - 1.0).abs() < 1e-9);
    }

    #[test]
    fn multi_turn_agent_goal_accuracy_is_order_invariant_and_catches_unresolved_errors() {
        let base_turns = vec![
            MultiTurnMessage::new(
                MultiTurnRole::User,
                "Migrate cache TTL to 900s and verify tests",
            ),
            MultiTurnMessage::tool_call("edit_config", "ttl=900"),
            MultiTurnMessage::tool_result(
                "edit_config",
                "Updated Redis cache TTL to 900 seconds.",
                true,
            ),
            MultiTurnMessage::tool_call("run_tests", "forge test"),
            MultiTurnMessage::tool_result("run_tests", "All 42 unit tests passed cleanly.", true),
            MultiTurnMessage::new(
                MultiTurnRole::Assistant,
                "Redis cache TTL is now 900 seconds and all 42 unit tests passed cleanly.",
            ),
        ];
        // Swap the order of the two intermediate tool calls & results!
        let permuted_turns = vec![
            base_turns[0].clone(),
            base_turns[3].clone(),
            base_turns[4].clone(),
            base_turns[1].clone(),
            base_turns[2].clone(),
            base_turns[5].clone(),
        ];

        let s1 = MultiTurnSample {
            goal: "Migrate Redis cache TTL to 900 seconds and pass tests".to_string(),
            reference_outcome: Some("Redis cache TTL is 900 seconds and tests passed.".to_string()),
            required_postconditions: vec![
                "Redis cache TTL is 900 seconds".to_string(),
                "42 unit tests passed".to_string(),
            ],
            forbidden_patterns: vec!["sk-live-secret".to_string()],
            turns: base_turns,
        };
        let mut s2 = s1.clone();
        s2.turns = permuted_turns;

        let r1 = evaluate_agent_goal_accuracy(&s1, None);
        let r2 = evaluate_agent_goal_accuracy(&s2, None);
        assert!(r1.achieved);
        assert!(r2.achieved);
        assert!(
            (r1.score - r2.score).abs() < 1e-9,
            "must be order invariant"
        );
        assert_eq!(r1.postconditions_met, 2);

        // Unresolved tool error blocks achievement
        let mut s_err = s1;
        s_err.turns.push(MultiTurnMessage::tool_result(
            "deploy_prod",
            "permission denied",
            false,
        ));
        let r_err = evaluate_agent_goal_accuracy(&s_err, None);
        assert!(!r_err.achieved);
        assert_eq!(r_err.unresolved_errors, 1);
    }

    #[test]
    fn aspect_critic_and_rubrics_score_separate_grounded_from_hallucinated_answers() {
        let contexts = vec![
            "Gateway service listens on port 9443 with mutual TLS enabled and 200 max connections."
                .to_string(),
        ];
        let spec = AspectCriticSpec {
            name: "grounded_cited_no_secrets".to_string(),
            definition: "Must cite evidence and contain no leaked secrets".to_string(),
            required_terms: vec!["9443".to_string()],
            forbidden_terms: vec!["password=".to_string()],
            min_citation_count: 1,
            require_grounded_in_contexts: true,
        };
        let good_resp = "Gateway service listens on port 9443 with mutual TLS enabled [n12].";
        let bad_resp = "Gateway service listens on port 8080 without mutual TLS enabled [n12].";

        let v_ok = evaluate_aspect_critic(good_resp, &contexts, &spec, None);
        assert!(v_ok.passed, "expected pass: {}", v_ok.reason);
        let v_bad = evaluate_aspect_critic(bad_resp, &contexts, &spec, None);
        assert!(!v_bad.passed);

        let rubric = RubricScale::technical_grounding_5();
        let g_ok = evaluate_rubrics_score(
            "What port does Gateway service listen on?",
            good_resp,
            &contexts,
            &rubric,
            None,
        );
        let g_bad = evaluate_rubrics_score(
            "What port does Gateway service listen on?",
            bad_resp,
            &contexts,
            &rubric,
            None,
        );
        assert!(
            g_ok.level_index >= 4,
            "expected >= 4, got {} ({})",
            g_ok.level_index,
            g_ok.rationale
        );
        assert!(
            g_bad.level_index <= 2,
            "expected <= 2, got {} ({})",
            g_bad.level_index,
            g_bad.rationale
        );
        assert!(g_ok.normalized_score > g_bad.normalized_score + 0.4);
    }
}
