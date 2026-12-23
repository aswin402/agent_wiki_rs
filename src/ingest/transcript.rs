//! Multi-session conversational & agent transcript claim/entity/relation/pitfall extractor.
//!
//! Operates deterministically with zero external LLM calls (parsing temporal updates,
//! preferences, causal chains, remedies, and pitfall warnings into bi-temporal AGM claims
//! and typed hyperedges), and optionally delegates to an OpenAI/Ollama-compatible HTTP LLM.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use crate::error::Result;
use crate::evolve::{PrivacyConfig, sanitize_for_memory};
use crate::graph::{HypergraphStore, RetainAction, retain_node};
use crate::ingest::temporal_anchor::format_temporal_anchor_suffix;
use crate::io::http::post_json;
use crate::io::json::JsonValue;
use crate::model::{
    BiTemporal, ClaimKey, EdgeKind, NodeDraft, NodeId, NodeKind, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};
use crate::retrieval::tokenizer::tokenize;

/// A single timestamped utterance or log event in a multi-session agent transcript.
#[derive(Debug, Clone)]
pub struct TranscriptTurn {
    /// Session or real-world logical timestamp.
    pub timestamp: Timestamp,
    /// Speaker/source label (`"user"`, `"verified_test"`, `"agent"`, `"rumor"`, `"system"`).
    pub speaker: String,
    /// Raw utterance text.
    pub text: String,
    /// Optional domain tags attached to the session.
    pub tags: Vec<String>,
}

/// Summary of nodes and relations automatically extracted from a transcript.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TranscriptIngestReport {
    /// Number of raw turns processed.
    pub turns_processed: usize,
    /// Total structured claims extracted and retained through AGM belief revision.
    pub claims_extracted: usize,
    /// Number of temporal updates or belief revisions triggered.
    pub beliefs_updated: usize,
    /// Number of low-trust claims quarantined by Subjective Logic anti-poisoning.
    pub claims_quarantined: usize,
    /// Number of typed causal / remedy / pitfall hyperedges wired.
    pub hyperedges_wired: usize,
    /// Created or updated node IDs.
    pub node_ids: Vec<NodeId>,
}

/// Ingests raw line-delimited transcript text (`[t=100] [user] We use npm for package_manager`).
pub fn ingest_transcript_text(
    store: &mut HypergraphStore,
    raw: &str,
    default_ts: Timestamp,
) -> Result<TranscriptIngestReport> {
    let mut turns = Vec::new();
    let mut current_ts = default_ts.raw();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (ts, speaker, text) = parse_transcript_line(trimmed, current_ts);
        current_ts = ts.max(current_ts);
        turns.push(TranscriptTurn {
            timestamp: Timestamp(ts),
            speaker,
            text,
            tags: Vec::new(),
        });
    }

    ingest_transcript_turns(store, &turns)
}

/// Extracts bi-temporal claims, entities, causal links, remedies, and pitfalls from structured turns.
pub fn ingest_transcript_turns(
    store: &mut HypergraphStore,
    turns: &[TranscriptTurn],
) -> Result<TranscriptIngestReport> {
    let mut report = TranscriptIngestReport::default();
    let mut entity_cache: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut prev_turn_node: Option<(Timestamp, NodeId)> = None;
    let mut turn_nodes_for_topics: Vec<(NodeId, String, String)> = Vec::new();
    let mut speaker_tokens: BTreeSet<String> = BTreeSet::new();

    // Pre-index existing entities/skills by normalized title for cross-session linking.
    for node in store.nodes() {
        entity_cache.insert(node.title.to_ascii_lowercase(), node.id);
    }

    for turn in turns {
        let sp_norm = turn.speaker.trim().to_ascii_lowercase();
        if !sp_norm.is_empty() {
            for tok in tokenize(&sp_norm) {
                speaker_tokens.insert(tok);
            }
        }
    }

    let privacy = PrivacyConfig::default();
    for turn in turns {
        report.turns_processed += 1;
        let clean_text = sanitize_for_memory(&turn.text, &privacy).cleaned;
        let trust = infer_trust(&turn.speaker, &clean_text);
        let sentences = split_sentences(&clean_text);
        let mut extracted_ids: Vec<NodeId> = Vec::new();

        // Split compound turns on sentence boundaries (`.` / `;` / `\n`).
        for &sentence in &sentences {
            // Pattern 1: Structured preference / config / migration / state-update claim.
            if let Some((claim, subject_label)) = extract_claim_from_sentence(sentence) {
                let mut tags = turn.tags.clone();
                if !tags.iter().any(|t| t == &claim.subject) {
                    tags.push(claim.subject.clone());
                }
                if !tags.iter().any(|t| t == &claim.predicate) {
                    tags.push(claim.predicate.clone());
                }
                let draft = NodeDraft::new(
                    NodeKind::Fact,
                    format!("{subject_label} {}", claim.predicate),
                    sentence.to_string(),
                    turn.timestamp,
                )
                .with_digest(format!(
                    "{} {} = {} ({})",
                    claim.subject, claim.predicate, claim.value, sentence
                ))
                .with_tags(tags)
                .with_trust(trust, 0.90)
                .with_claim(claim.clone());

                let outcome = retain_node(store, draft)?;
                report.claims_extracted += 1;
                report.node_ids.push(outcome.node_id);
                extracted_ids.push(outcome.node_id);
                match outcome.action {
                    RetainAction::UpdatedTemporal | RetainAction::RevisedOverride => {
                        report.beliefs_updated += 1;
                    }
                    RetainAction::QuarantinedDisputed => {
                        report.claims_quarantined += 1;
                    }
                    _ => {}
                }

                // Link extracted claim to its canonical subject entity node!
                let ent_id =
                    get_or_create_entity(store, &mut entity_cache, &claim.subject, turn.timestamp);
                let _ = store.add_hyperedge(
                    EdgeKind::FactRelation,
                    format!("has_{}", claim.predicate),
                    vec![
                        Participant::new(ent_id, ParticipantRole::Subject),
                        Participant::new(outcome.node_id, ParticipantRole::Object),
                    ],
                    1.15,
                    Opinion::from_source(trust, 0.88),
                    BiTemporal::at(turn.timestamp),
                );
                report.hyperedges_wired += 1;
                continue;
            }

            // Pattern 2: Causal / Symptom-to-Component relation (`A causes B` / `A is caused by B`).
            if let Some((cause, effect)) = extract_causal_relation(sentence) {
                let n_cause =
                    get_or_create_entity(store, &mut entity_cache, &cause, turn.timestamp);
                let n_effect =
                    get_or_create_entity(store, &mut entity_cache, &effect, turn.timestamp);
                let fact_id = store.insert_raw_node(
                    NodeDraft::new(
                        NodeKind::Fact,
                        format!("{cause} -> {effect}"),
                        sentence.to_string(),
                        turn.timestamp,
                    )
                    .with_tags(turn.tags.clone())
                    .with_trust(trust, 0.88),
                );
                // Direct non-looping causal bridge: Symptom (Subject) -> Cause Component (Object)
                // so heat kernel flows cleanly Symptom -> Component -> Remedy Skill!
                let _ = store.add_hyperedge(
                    EdgeKind::FactRelation,
                    "caused_by",
                    vec![
                        Participant::new(n_effect, ParticipantRole::Subject),
                        Participant::new(n_cause, ParticipantRole::Object),
                    ],
                    1.35,
                    Opinion::from_source(trust, 0.88),
                    BiTemporal::at(turn.timestamp),
                );
                let _ = store.add_hyperedge(
                    EdgeKind::Evidence,
                    "causal_evidence",
                    vec![
                        Participant::new(fact_id, ParticipantRole::Source),
                        Participant::new(n_effect, ParticipantRole::Subject),
                    ],
                    0.85,
                    Opinion::from_source(trust, 0.88),
                    BiTemporal::at(turn.timestamp),
                );
                report.node_ids.push(fact_id);
                extracted_ids.push(fact_id);
                report.hyperedges_wired += 2;
                continue;
            }

            // Pattern 3: Remedy / Skill link (`fix X by running Y` / `X is resolved by Y`).
            if let Some((target, remedy)) = extract_remedy_relation(sentence) {
                let n_target =
                    get_or_create_entity(store, &mut entity_cache, &target, turn.timestamp);
                let sk_id = store.insert_raw_node(
                    NodeDraft::new(
                        NodeKind::Skill,
                        format!("Remedy: {remedy}"),
                        sentence.to_string(),
                        turn.timestamp,
                    )
                    .with_digest(format!("Run {remedy} to fix {target}"))
                    .with_tags(turn.tags.clone())
                    .with_triggers([target.clone(), remedy.clone()])
                    .with_trust(trust, 0.90),
                );
                entity_cache.insert(remedy.to_ascii_lowercase(), sk_id);
                let _ = store.add_hyperedge(
                    EdgeKind::SkillAppliesTo,
                    "resolves",
                    vec![
                        Participant::new(n_target, ParticipantRole::Context),
                        Participant::new(sk_id, ParticipantRole::Procedure),
                    ],
                    1.35,
                    Opinion::from_source(trust, 0.90),
                    BiTemporal::at(turn.timestamp),
                );
                report.node_ids.push(sk_id);
                extracted_ids.push(sk_id);
                report.hyperedges_wired += 1;
                continue;
            }

            // Pattern 4: Pitfall / Anti-pattern (`do not use X on Y` / `never run X on Y`).
            if let Some((bad_tool, context)) = extract_pitfall_relation(sentence) {
                let n_tool =
                    get_or_create_entity(store, &mut entity_cache, &bad_tool, turn.timestamp);
                let n_ctx =
                    get_or_create_entity(store, &mut entity_cache, &context, turn.timestamp);
                let pf_id = store.insert_raw_node(
                    NodeDraft::new(
                        NodeKind::Fact,
                        format!("Pitfall: avoid {bad_tool} on {context}"),
                        sentence.to_string(),
                        turn.timestamp,
                    )
                    .with_tags(turn.tags.clone())
                    .with_trust(trust, 0.90),
                );
                let _ = store.add_hyperedge(
                    EdgeKind::SkillFailsUnder,
                    "pitfall",
                    vec![
                        Participant::new(n_tool, ParticipantRole::Procedure),
                        Participant::new(n_ctx, ParticipantRole::Context),
                        Participant::new(pf_id, ParticipantRole::Output),
                    ],
                    1.2,
                    Opinion::from_source(trust, 0.90),
                    BiTemporal::at(turn.timestamp),
                );
                report.node_ids.push(pf_id);
                extracted_ids.push(pf_id);
                report.hyperedges_wired += 1;
            }
        }

        // Losslessly retain every non-empty conversational turn (preserving speaker & sanitized text!)
        // unless the entire turn was a single-sentence structured claim/rule already captured in full.
        let trimmed_text = clean_text.trim();
        let single_sentence_captured = !extracted_ids.is_empty() && sentences.len() <= 1;
        let canonical_turn_id = if !trimmed_text.is_empty() && !single_sentence_captured {
            let speaker_clean = turn.speaker.trim();
            let title = if speaker_clean.is_empty() {
                format!("Turn (t={})", turn.timestamp.raw())
            } else {
                format!("{speaker_clean} (t={})", turn.timestamp.raw())
            };
            let mut body = if speaker_clean.is_empty()
                || trimmed_text
                    .to_ascii_lowercase()
                    .starts_with(&format!("{}:", speaker_clean.to_ascii_lowercase()))
            {
                trimmed_text.to_string()
            } else {
                format!("{speaker_clean}: {trimmed_text}")
            };
            // Deterministic write-time relative-date anchoring (`yesterday` -> `7 May 2023`).
            if let Some(anchor_suffix) = format_temporal_anchor_suffix(trimmed_text) {
                body.push_str(&anchor_suffix);
            }
            let digest = truncate_turn_digest(&body, 320);
            let mut tags = turn.tags.clone();
            if !speaker_clean.is_empty() {
                let sp_low = speaker_clean.to_ascii_lowercase();
                if !tags.iter().any(|t| t == &sp_low) {
                    tags.push(sp_low);
                }
            }
            let id = store.insert_raw_node(
                NodeDraft::new(NodeKind::Fact, title, body, turn.timestamp)
                    .with_digest(digest)
                    .with_tags(tags)
                    .with_trust(trust, 0.85),
            );
            report.node_ids.push(id);

            // Ground any structured claims extracted from this multi-sentence turn back to the full turn.
            for &ext_id in &extracted_ids {
                let _ = store.add_hyperedge(
                    EdgeKind::Evidence,
                    "turn_context",
                    vec![
                        Participant::new(id, ParticipantRole::Source),
                        Participant::new(ext_id, ParticipantRole::Object),
                    ],
                    0.85,
                    Opinion::from_source(trust, 0.85),
                    BiTemporal::at(turn.timestamp),
                );
                report.hyperedges_wired += 1;
            }
            Some(id)
        } else {
            extracted_ids.first().copied()
        };

        if let Some(cur_id) = canonical_turn_id {
            // Wire same-session sequential conversational adjacency (`NextPassage`) so questions
            // and immediate follow-up replies reinforce each other via Heat Kernel Diffusion.
            if let Some((prev_ts, prev_id)) = prev_turn_node
                && prev_id != cur_id
                && turn.timestamp.raw().saturating_sub(prev_ts.raw()) <= 5
            {
                let _ = store.add_hyperedge(
                    EdgeKind::NextPassage,
                    "next_turn",
                    vec![
                        Participant::new(prev_id, ParticipantRole::Subject),
                        Participant::new(cur_id, ParticipantRole::Object),
                    ],
                    0.30,
                    Opinion::from_source(trust, 0.85),
                    BiTemporal::at(turn.timestamp),
                );
                report.hyperedges_wired += 1;
            }
            prev_turn_node = Some((turn.timestamp, cur_id));
            if !single_sentence_captured {
                turn_nodes_for_topics.push((
                    cur_id,
                    trimmed_text.to_string(),
                    turn.speaker.clone(),
                ));
            }
        }
    }

    // Wire zero-LLM n-ary shared-topic hyperedges (`MentionsEntity`) across turns sharing
    // rare high-specificity discourse concepts (`2 <= df <= max_df`), capped to top-8 rarest
    // terms per turn so long assistant essays never create noisy hubs!
    if turn_nodes_for_topics.len() >= 4 {
        let mut raw_df: BTreeMap<String, usize> = BTreeMap::new();
        let mut per_turn_terms: Vec<(NodeId, Vec<String>)> =
            Vec::with_capacity(turn_nodes_for_topics.len());
        for (nid, text, _speaker) in &turn_nodes_for_topics {
            let mut seen_in_turn: BTreeSet<String> = BTreeSet::new();
            for tok in tokenize(text) {
                if is_salient_conversational_topic(&tok, &speaker_tokens)
                    && seen_in_turn.insert(tok.clone())
                {
                    *raw_df.entry(tok).or_insert(0) += 1;
                }
            }
            per_turn_terms.push((*nid, seen_in_turn.into_iter().collect()));
        }
        let max_df = ((turn_nodes_for_topics.len() / 20).clamp(4, 7)).min(7);
        let mut topic_postings: BTreeMap<String, Vec<NodeId>> = BTreeMap::new();
        for (nid, mut terms) in per_turn_terms {
            terms.retain(|t| {
                let df = raw_df.get(t).copied().unwrap_or(0);
                df >= 2 && df <= max_df
            });
            terms.sort_by(|a, b| {
                let da = raw_df.get(a).copied().unwrap_or(usize::MAX);
                let db = raw_df.get(b).copied().unwrap_or(usize::MAX);
                da.cmp(&db)
                    .then_with(|| b.len().cmp(&a.len()))
                    .then_with(|| a.cmp(b))
            });
            terms.truncate(8);
            for term in terms {
                topic_postings.entry(term).or_default().push(nid);
            }
        }
        let latest_ts = turns.last().map_or(Timestamp(1), |t| t.timestamp);
        for (term, mut nodes) in topic_postings {
            nodes.sort_unstable();
            nodes.dedup();
            if nodes.len() >= 2 && nodes.len() <= max_df {
                let participants: Vec<Participant> = nodes
                    .into_iter()
                    .map(|nid| Participant::new(nid, ParticipantRole::Context))
                    .collect();
                let _ = store.add_hyperedge(
                    EdgeKind::MentionsEntity,
                    format!("topic:{term}"),
                    participants,
                    0.85,
                    Opinion::from_source(SourceTrust::AgentObserved, 0.84),
                    BiTemporal::at(latest_ts),
                );
                report.hyperedges_wired += 1;
            }
        }
    }

    Ok(report)
}

/// Optional HTTP LLM extractor adapter targeting OpenAI-compatible `/v1/chat/completions`
/// or Ollama `/api/generate` for messy natural-language extraction into `ClaimKey`s.
#[derive(Debug, Clone)]
pub struct HttpLlmExtractor {
    /// Endpoint URL (e.g., `http://127.0.0.1:11434/v1/chat/completions`).
    pub endpoint: String,
    /// Model name (e.g., `qwen2.5:7b`, `llama3.1:8b`).
    pub model: String,
    /// Optional Bearer token.
    pub api_key: Option<String>,
    /// Request timeout.
    pub timeout: Duration,
}

impl HttpLlmExtractor {
    /// Creates an HTTP LLM extractor targeting `endpoint` and `model`.
    #[must_use]
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_key: None,
            timeout: Duration::from_secs(20),
        }
    }

    /// Sends raw transcript text to the LLM with a strict JSON extraction schema and ingests results.
    pub fn extract_and_retain(
        &self,
        store: &mut HypergraphStore,
        text: &str,
        now: Timestamp,
        trust: SourceTrust,
    ) -> Result<TranscriptIngestReport> {
        let prompt = format!(
            "Extract atomic factual claims from the text below as a JSON array of objects with keys \
             subject, predicate, scope, value, sentence. Return ONLY valid JSON.\n\nText:\n{text}"
        );
        let payload = JsonValue::object(vec![
            ("model", JsonValue::String(self.model.clone())),
            ("temperature", JsonValue::Number(0.0)),
            (
                "messages",
                JsonValue::Array(vec![JsonValue::object(vec![
                    ("role", JsonValue::String("user".to_string())),
                    ("content", JsonValue::String(prompt)),
                ])]),
            ),
        ]);
        let raw = post_json(
            &self.endpoint,
            &payload.to_json_string(),
            self.api_key.as_deref(),
            self.timeout,
        )?;
        let resp = JsonValue::parse(&raw)?;
        let content = resp
            .field("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.field("message"))
            .and_then(|m| m.field("content"))
            .and_then(JsonValue::as_str)
            .unwrap_or("[]");

        let trimmed = content
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        let items = JsonValue::parse(trimmed)?;
        let mut report = TranscriptIngestReport {
            turns_processed: 1,
            ..TranscriptIngestReport::default()
        };
        if let Some(arr) = items.as_array() {
            for obj in arr {
                let Some(sub) = obj.field("subject").and_then(JsonValue::as_str) else {
                    continue;
                };
                let Some(pred) = obj.field("predicate").and_then(JsonValue::as_str) else {
                    continue;
                };
                let Some(val) = obj.field("value").and_then(JsonValue::as_str) else {
                    continue;
                };
                let scope = obj
                    .field("scope")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("global");
                let sent = obj
                    .field("sentence")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(val);
                let out = retain_node(
                    store,
                    NodeDraft::new(NodeKind::Fact, format!("{sub} {pred}"), sent, now)
                        .with_trust(trust, 0.88)
                        .with_claim(ClaimKey::new(sub, pred, scope, val)),
                )?;
                report.claims_extracted += 1;
                report.node_ids.push(out.node_id);
            }
        }
        Ok(report)
    }
}

fn parse_transcript_line(line: &str, fallback_ts: u64) -> (u64, String, String) {
    let mut rest = line.trim();
    let mut ts = fallback_ts;
    let mut speaker = "user".to_string();
    let mut has_speaker = false;

    while let Some(after_open) = rest.strip_prefix('[') {
        let Some(close) = after_open.find(']') else {
            break;
        };
        let token = after_open[..close].trim();
        if let Some(num) = token.strip_prefix("t=")
            && let Ok(parsed) = num.parse::<u64>()
        {
            ts = parsed;
            rest = after_open[close + 1..].trim_start();
        } else if !has_speaker && !token.is_empty() {
            speaker = token.to_string();
            has_speaker = true;
            rest = after_open[close + 1..].trim_start();
        } else {
            // Preserve any secondary bracketed metadata (e.g., `[8 May, 2023]`) in the utterance text.
            break;
        }
    }

    (ts, speaker, rest.to_string())
}

fn infer_trust(speaker: &str, text: &str) -> SourceTrust {
    use crate::retrieval::tokenizer::{has_whole_word, tokenize_raw_words};

    let sp_has = |tok: &str| has_whole_word(speaker, tok);
    let tx_words = tokenize_raw_words(text);
    let tx_has_bigram = |a: &str, b: &str| tx_words.windows(2).any(|w| w[0] == a && w[1] == b);

    if sp_has("verified") || sp_has("test") || sp_has("ci") || tx_has_bigram("verified", "test") {
        SourceTrust::VerifiedTest
    } else if sp_has("rumor")
        || sp_has("unverified")
        || tx_words.first().is_some_and(|w| w == "maybe")
        || tx_has_bigram("unverified", "guess")
    {
        SourceTrust::Unverified
    } else if sp_has("inferred") {
        SourceTrust::AgentInferred
    } else if sp_has("user") || sp_has("spec") || sp_has("human") {
        SourceTrust::HumanSpec
    } else {
        SourceTrust::AgentObserved
    }
}

fn split_sentences(text: &str) -> Vec<&str> {
    text.split(['.', ';', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

/// Extracts canonical `(ClaimKey, subject_display)` from common natural-language update/config forms.
fn extract_claim_from_sentence(sentence: &str) -> Option<(ClaimKey, String)> {
    if sentence.contains('?') {
        return None;
    }
    let lower = sentence.to_ascii_lowercase();

    // Form A: `switched <slot> from <old> to <new>` / `migrated <slot> from <old> to <new>`
    for verb in ["switched ", "migrated ", "moved ", "changed ", "upgraded "] {
        if let Some(pos) = lower.find(verb) {
            let tail = &sentence[pos + verb.len()..];
            let tail_l = tail.to_ascii_lowercase();
            if let Some(to_pos) = tail_l.rfind(" to ") {
                let left = tail[..to_pos].trim();
                let val = clean_clause(&tail[to_pos + 4..]);
                let slot_raw = left
                    .to_ascii_lowercase()
                    .find(" from ")
                    .map_or(left, |f| left[..f].trim());
                let (sub, pred) = split_subject_predicate(slot_raw);
                if !val.is_empty()
                    && !pred.is_empty()
                    && val.split_whitespace().count() <= 6
                    && !is_non_claim_subject(&sub)
                    && !is_non_claim_subject(&pred)
                {
                    return Some((ClaimKey::new(&sub, &pred, "global", &val), sub));
                }
            }
        }
    }

    // Form B: `<subject> uses <value> for <predicate>` / `we use <value> for <predicate>`
    if let Some(for_pos) = lower.find(" for ") {
        let before_for = &sentence[..for_pos];
        let pred_raw = clean_clause(&sentence[for_pos + 5..]);
        let before_l = before_for.to_ascii_lowercase();
        for verb in [
            " uses ",
            " use ",
            " prefers ",
            " prefer ",
            " chose ",
            " adopted ",
        ] {
            if let Some(vpos) = before_l.find(verb) {
                let sub_raw = clean_subject(&before_for[..vpos]);
                let val = clean_clause(&before_for[vpos + verb.len()..]);
                if !val.is_empty()
                    && !pred_raw.is_empty()
                    && val.split_whitespace().count() <= 4
                    && pred_raw.split_whitespace().count() <= 4
                {
                    let (sub, pred) = normalize_slot(&sub_raw, &pred_raw);
                    if !is_non_claim_subject(&sub) && !is_non_claim_subject(&pred) {
                        return Some((ClaimKey::new(&sub, &pred, "global", &val), sub));
                    }
                }
            }
        }
    }

    // Form C: `<subject> <predicate> is [now] <value>` or `<subject> <predicate>: <value>`
    // Guard strictly against conversational pronouns/fillers (`"That is awesome!"`, `"She is 7"`)
    // so AGM belief revision never falsely supersedes ordinary multi-session dialogue!
    for sep in [" is now ", " is set to ", " = ", " is ", ": "] {
        if let Some(pos) = lower.find(sep) {
            let left = sentence[..pos].trim();
            let right = clean_clause(&sentence[pos + sep.len()..]);
            let strict_sep = matches!(sep, " is " | ": ");
            let max_right_words = if strict_sep { 4 } else { 6 };
            if !left.is_empty()
                && !right.is_empty()
                && !left.contains('!')
                && left.split_whitespace().count() <= 5
                && right.split_whitespace().count() <= max_right_words
                && !lower.contains("caused by")
                && !lower.contains("fixed by")
                && !lower.contains("resolved by")
                && is_structured_claim_slot(left, &right, strict_sep)
            {
                let (sub, pred) = split_subject_predicate(left);
                if !pred.is_empty() && !is_non_claim_subject(&sub) && !is_non_claim_subject(&pred) {
                    return Some((ClaimKey::new(&sub, &pred, "global", &right), sub));
                }
            }
        }
    }

    None
}

fn extract_causal_relation(sentence: &str) -> Option<(String, String)> {
    if sentence.contains('?') {
        return None;
    }
    let lower = sentence.to_ascii_lowercase();
    if let Some(pos) = lower.find(" is caused by ") {
        let effect = clean_clause(&sentence[..pos]);
        let cause = clean_clause(&sentence[pos + 14..]);
        if !cause.is_empty()
            && !effect.is_empty()
            && cause.split_whitespace().count() <= 6
            && effect.split_whitespace().count() <= 6
        {
            return Some((cause, effect));
        }
    }
    if let Some(pos) = lower.find(" causes ") {
        let cause = clean_clause(&sentence[..pos]);
        let effect = clean_clause(&sentence[pos + 8..]);
        if !cause.is_empty()
            && !effect.is_empty()
            && cause.split_whitespace().count() <= 6
            && effect.split_whitespace().count() <= 6
        {
            return Some((cause, effect));
        }
    }
    None
}

fn extract_remedy_relation(sentence: &str) -> Option<(String, String)> {
    if sentence.contains('?') {
        return None;
    }
    let lower = sentence.to_ascii_lowercase();
    for marker in [
        " is fixed by ",
        " is resolved by ",
        " fixed by running ",
        " resolved by ",
    ] {
        if let Some(pos) = lower.find(marker) {
            let target = clean_clause(&sentence[..pos]);
            let remedy = clean_clause(&sentence[pos + marker.len()..]);
            if !target.is_empty()
                && !remedy.is_empty()
                && target.split_whitespace().count() <= 6
                && remedy.split_whitespace().count() <= 6
            {
                return Some((target, remedy));
            }
        }
    }
    None
}

fn extract_pitfall_relation(sentence: &str) -> Option<(String, String)> {
    if sentence.contains('?') {
        return None;
    }
    let lower = sentence.to_ascii_lowercase();
    for prefix in ["do not use ", "never run ", "avoid "] {
        if let Some(start) = lower.find(prefix) {
            let tail = &sentence[start + prefix.len()..];
            let tail_l = tail.to_ascii_lowercase();
            for prep in [" on ", " under ", " in "] {
                if let Some(ppos) = tail_l.find(prep) {
                    let tool = clean_clause(&tail[..ppos]);
                    let rest = &tail[ppos + prep.len()..];
                    let ctx = rest
                        .to_ascii_lowercase()
                        .find(" because ")
                        .map_or(rest, |b| &rest[..b]);
                    let ctx_clean = clean_clause(ctx);
                    if !tool.is_empty()
                        && !ctx_clean.is_empty()
                        && tool.split_whitespace().count() <= 5
                        && ctx_clean.split_whitespace().count() <= 5
                        && !is_non_claim_subject(&tool)
                    {
                        return Some((tool, ctx_clean));
                    }
                }
            }
        }
    }
    None
}

fn is_non_claim_subject(word: &str) -> bool {
    const REJECT: &[&str] = &[
        "i",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "me",
        "him",
        "her",
        "us",
        "them",
        "my",
        "your",
        "his",
        "its",
        "their",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "what",
        "who",
        "whom",
        "whose",
        "which",
        "where",
        "when",
        "why",
        "how",
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "oh",
        "ah",
        "well",
        "hey",
        "hi",
        "hello",
        "wow",
        "haha",
        "lol",
        "ok",
        "okay",
        "sure",
        "right",
        "maybe",
        "just",
        "really",
        "very",
        "so",
        "but",
        "and",
        "or",
        "if",
        "because",
        "also",
        "still",
        "even",
        "one",
        "some",
        "all",
        "any",
        "every",
        "each",
        "both",
        "few",
        "many",
        "much",
        "most",
        "other",
        "another",
        "something",
        "anything",
        "everything",
        "nothing",
        "someone",
        "anyone",
        "everyone",
        "total",
        "life",
        "today",
        "yesterday",
        "tomorrow",
    ];
    let first = word.split(['_', ' ']).next().unwrap_or("");
    first.len() < 2 || REJECT.contains(&first)
}

fn is_structured_claim_slot(left: &str, right: &str, strict_sep: bool) -> bool {
    let cleaned = left
        .trim()
        .trim_start_matches("the ")
        .trim_start_matches("The ")
        .trim_start_matches("our ")
        .trim_start_matches("Our ")
        .trim_start_matches("we ")
        .trim_start_matches("We ")
        .trim_start_matches("actually ")
        .trim_start_matches("Actually ");
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    let first_low = words[0].to_ascii_lowercase();
    if is_non_claim_subject(&first_low) {
        return false;
    }
    if strict_sep {
        let has_ident_sep = cleaned.contains('_') || cleaned.contains('-');
        if !has_ident_sep && words.len() < 2 {
            return false;
        }
        // Reject conversational clauses on the right-hand side (`"so fun when we..."`).
        let r_words: Vec<&str> = right.split_whitespace().collect();
        if r_words.iter().any(|w| {
            matches!(
                *w,
                "because" | "when" | "while" | "although" | "though" | "since" | "that" | "which"
            )
        }) {
            return false;
        }
    }
    true
}

fn truncate_turn_digest(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("...");
    out
}

fn is_salient_conversational_topic(tok: &str, speaker_tokens: &BTreeSet<String>) -> bool {
    const GENERIC: &[&str] = &[
        "really",
        "great",
        "awesome",
        "nice",
        "good",
        "cool",
        "amaz",
        "sound",
        "think",
        "know",
        "like",
        "love",
        "hope",
        "feel",
        "just",
        "going",
        "want",
        "need",
        "make",
        "time",
        "thing",
        "well",
        "yeah",
        "sure",
        "thank",
        "sorry",
        "actual",
        "definit",
        "total",
        "pretty",
        "littl",
        "much",
        "many",
        "some",
        "very",
        "also",
        "been",
        "being",
        "doing",
        "gett",
        "look",
        "hav",
        "say",
        "tell",
        "told",
        "said",
        "went",
        "come",
        "came",
        "take",
        "took",
        "give",
        "gave",
        "keep",
        "kept",
        "today",
        "yesterday",
        "tomorrow",
        "week",
        "month",
        "year",
        "last",
        "next",
        "back",
        "here",
        "there",
        "still",
        "alway",
        "never",
        "ever",
        "often",
        "maybe",
        "probab",
        "someon",
        "everyon",
        "everyth",
        "someth",
        "anyth",
        "noth",
        "glad",
        "happy",
        "excit",
        "wonder",
        "interest",
        "enjoy",
        "help",
        "start",
        "tri",
        "work",
        "play",
        "live",
        "best",
        "better",
        "more",
        "most",
        "other",
        "another",
        "first",
        "second",
        "around",
        "about",
        "through",
        "still",
        "because",
        "while",
        "where",
        "when",
        "what",
        "which",
        "their",
        "there",
        "these",
        "those",
        "them",
        "they",
        "with",
        "from",
        "into",
        "over",
        "under",
        "again",
        "might",
        "right",
        "night",
        "morn",
        "even",
        "after",
        "befor",
        "long",
        "little",
        "found",
        "thought",
        "though",
        "since",
        "until",
        "people",
        "person",
        "friend",
        "talk",
        "chat",
        "january",
        "february",
        "march",
        "april",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ];
    tok.len() >= 4
        && !tok.chars().all(|c| c.is_ascii_digit())
        && !speaker_tokens.contains(tok)
        && !GENERIC.contains(&tok)
}

fn split_subject_predicate(raw: &str) -> (String, String) {
    let cleaned = raw
        .trim()
        .trim_start_matches("the ")
        .trim_start_matches("The ")
        .trim_start_matches("our ")
        .trim_start_matches("Our ")
        .trim_start_matches("we ")
        .trim_start_matches("We ")
        .trim_start_matches("actually ")
        .trim_start_matches("Actually ");
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    match words.len() {
        0 => (String::new(), String::new()),
        1 => ("project".to_string(), words[0].to_ascii_lowercase()),
        _ => {
            let sub = words[0].to_ascii_lowercase();
            let pred = words[1..].join("_").to_ascii_lowercase();
            (sub, pred)
        }
    }
}

fn normalize_slot(sub_raw: &str, pred_raw: &str) -> (String, String) {
    let sub = if sub_raw.is_empty() || matches!(sub_raw, "we" | "i" | "team" | "user" | "actually")
    {
        "project".to_string()
    } else {
        sub_raw.to_string()
    };
    let pred = pred_raw.split_whitespace().collect::<Vec<_>>().join("_");
    (sub, pred)
}

fn clean_subject(raw: &str) -> String {
    raw.trim()
        .trim_start_matches("actually ")
        .trim_start_matches("Actually ")
        .trim_start_matches("now ")
        .trim_start_matches("Now ")
        .trim_start_matches("the ")
        .trim_start_matches("The ")
        .trim_start_matches("our ")
        .trim_start_matches("Our ")
        .to_ascii_lowercase()
}

fn clean_clause(raw: &str) -> String {
    raw.trim()
        .trim_start_matches("our ")
        .trim_start_matches("the ")
        .trim_start_matches("a ")
        .trim_end_matches([',', '.', '!', '?'])
        .trim()
        .to_ascii_lowercase()
}

fn get_or_create_entity(
    store: &mut HypergraphStore,
    cache: &mut BTreeMap<String, NodeId>,
    name: &str,
    now: Timestamp,
) -> NodeId {
    let key = name.trim().to_ascii_lowercase();
    if let Some(&id) = cache.get(&key) {
        return id;
    }
    let id = store.insert_raw_node(
        NodeDraft::new(
            NodeKind::Entity,
            name.trim(),
            format!("Entity {name}."),
            now,
        )
        .with_tags([key.clone()]),
    );
    cache.insert(key, id);
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TemporalQuery;

    #[test]
    fn extracts_evolving_session_preferences_into_bitemporal_agm_graph() {
        let mut store = HypergraphStore::new();
        let transcript = "\
[t=100] [user] We use npm for package manager.
[t=200] [user] Switched project package manager from npm to bun.
[t=300] [rumor] Actually project package manager is yarn_rumor.
[t=400] [verified_test] Switched project package manager from bun to pnpm.
";
        let rep = ingest_transcript_text(&mut store, transcript, Timestamp(100))
            .expect("ingest transcript");
        assert_eq!(rep.claims_extracted, 4);
        assert!(rep.beliefs_updated >= 2);
        assert_eq!(rep.claims_quarantined, 1);

        // Current at t=450 -> pnpm!
        let active: Vec<String> = store
            .valid_nodes(TemporalQuery::Current(Timestamp(450)), false)
            .into_iter()
            .filter_map(|id| store.node(id))
            .filter_map(|n| n.claim_key.as_ref().map(|c| c.value.clone()))
            .collect();
        assert_eq!(active, vec!["pnpm".to_string()]);

        // Historical at t=150 -> npm!
        let hist: Vec<String> = store
            .valid_nodes(
                TemporalQuery::PointInTime {
                    valid_at: Timestamp(150),
                    known_at: Timestamp(450),
                },
                false,
            )
            .into_iter()
            .filter_map(|id| store.node(id))
            .filter_map(|n| n.claim_key.as_ref().map(|c| c.value.clone()))
            .collect();
        assert_eq!(hist, vec!["npm".to_string()]);
    }

    #[test]
    fn conversational_turns_preserve_speakers_avoid_false_supersession_and_wire_topic_hyperedges() {
        let mut store = HypergraphStore::new();
        let turns = vec![
            TranscriptTurn {
                timestamp: Timestamp(100),
                speaker: "Melanie".to_string(),
                text: "I painted a sunrise over the lake yesterday. That is so relaxing for me!"
                    .to_string(),
                tags: vec!["d1:1".to_string()],
            },
            TranscriptTurn {
                timestamp: Timestamp(101),
                speaker: "Caroline".to_string(),
                text: "That is awesome! I love sunrise landscapes and pottery workshops."
                    .to_string(),
                tags: vec!["d1:2".to_string()],
            },
            TranscriptTurn {
                timestamp: Timestamp(300),
                speaker: "Melanie".to_string(),
                text: "I framed the sunrise canvas for my living room wall.".to_string(),
                tags: vec!["d3:1".to_string()],
            },
            TranscriptTurn {
                timestamp: Timestamp(301),
                speaker: "Caroline".to_string(),
                text: "It is wonderful! My pottery studio opens next week.".to_string(),
                tags: vec!["d3:2".to_string()],
            },
        ];

        let rep = ingest_transcript_turns(&mut store, &turns).expect("ingest conversational turns");
        assert_eq!(
            rep.claims_extracted, 0,
            "casual dialogue must not spawn false AGM claims"
        );
        assert_eq!(
            rep.beliefs_updated, 0,
            "casual dialogue must not falsely supersede prior turns"
        );

        // All 4 turns must stay Active with speaker names preserved in title & body.
        let active_turns: Vec<_> = store
            .nodes()
            .filter(|n| n.status == crate::model::NodeStatus::Active)
            .collect();
        assert_eq!(active_turns.len(), 4);
        assert!(
            active_turns.iter().any(
                |n| n.title.contains("Melanie") && n.content.full.contains("painted a sunrise")
            )
        );
        assert!(
            active_turns
                .iter()
                .any(|n| n.title.contains("Caroline") && n.content.full.contains("pottery"))
        );

        // Verify both same-session NextPassage edges and cross-session rare-topic MentionsEntity hyperedges!
        assert!(store.edges().any(|e| e.kind == EdgeKind::NextPassage));
        assert!(
            store
                .edges()
                .any(|e| e.kind == EdgeKind::MentionsEntity && e.label.contains("sunris"))
        );
        assert!(
            store
                .edges()
                .any(|e| e.kind == EdgeKind::MentionsEntity && e.label.contains("pottery"))
        );
    }
}
