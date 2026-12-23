//! `EM-LLM` / Google `Titans` Bayesian-Surprise Episodic Segmentation + `SimpleMem`
//! Entropy-Aware Write Filtering (`arXiv:2601.02553`, pure `std`, `#![forbid(unsafe_code)]`).
//!
//! Instead of naively indexing every repetitive chat/tool turn into flat chunks (which bloats
//! memory stores and dilutes vector/lexical retrieval):
//! 1. **Entropy-Aware Write Filtering (`SimpleMem`):** Computes novel-information Shannon entropy
//!    and content-word ratio per incoming turn, discarding zero-information chatter (`"ok"`,
//!    `"thanks"`, `"got it"`, verbatim duplicate status echoes) *before* creating graph nodes!
//! 2. **Bayesian-Surprise Event Boundary Detection (`EM-LLM` / `Titans`):** Tracks an online
//!    Laplace-smoothed rolling token distribution over the active episodic window and computes
//!    both **Bayesian surprise** (`-mean(log2 P_win(t))`) and
//!    **Jensen-Shannon Divergence** between consecutive turns. Whenever surprise exceeds
//!    `mu + z_threshold * sigma` (or temporal gap exceeds `max_gap_secs`), a crisp **Episodic
//!    Event boundary** (`EpisodicEvent`) is cut!
//! 3. **Structured Event Retention:** Writes each coherent `EpisodicEvent` as a rich `Event`/
//!    `Document` node wired via `EdgeKind::NextPassage` (preserving chronological order while
//!    slashing node/token bloat by `2–10×`!).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::Result;
use crate::graph::{HypergraphStore, retain_node};
use crate::ingest::TranscriptTurn;
use crate::model::node::estimate_tokens;
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, Opinion, Participant, ParticipantRole,
    SourceTrust, Timestamp,
};
use crate::retrieval::tokenizer::{is_function_word, tokenize};

/// Configuration for [`segment_and_filter_stream`] and [`ingest_surprise_segmented_stream`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurpriseSegmentConfig {
    /// Minimum novel-information tokens required for a turn to pass `SimpleMem` write filtering (default `2`).
    pub min_informative_tokens: usize,
    /// Minimum total informative characters required so tiny phatic acknowledgments (e.g. `"ok thanks"`)
    /// are filtered by low information content without phrase hardcoding (default `10`).
    pub min_informative_chars: usize,
    /// Minimum fraction of unseen/non-duplicate tokens required to bypass echo suppression (default `0.25`).
    pub min_novelty_ratio: f64,
    /// Z-score threshold above rolling mean Bayesian surprise that triggers an event boundary (default `0.85`).
    pub surprise_z_threshold: f64,
    /// Minimum Jensen-Shannon divergence in `[0, 1]` triggering a hard topic boundary (default `0.78`).
    pub jsd_boundary_threshold: f64,
    /// Maximum turns grouped inside a single episodic event before splitting (default `8`).
    pub max_turns_per_event: usize,
    /// Temporal gap (in timestamp units) that always forces a new episodic event (default `1_800`).
    pub max_temporal_gap: u64,
}

impl Default for SurpriseSegmentConfig {
    fn default() -> Self {
        Self {
            min_informative_tokens: 2,
            min_informative_chars: 10,
            min_novelty_ratio: 0.25,
            surprise_z_threshold: 0.85,
            jsd_boundary_threshold: 0.78,
            max_turns_per_event: 8,
            max_temporal_gap: 1_800,
        }
    }
}

/// One coherent episodic event carved by Bayesian-surprise boundary detection.
#[derive(Debug, Clone)]
pub struct EpisodicEvent {
    /// 0-based chronological event index.
    pub event_index: usize,
    /// Earliest turn timestamp in this event.
    pub start_ts: Timestamp,
    /// Latest turn timestamp in this event.
    pub end_ts: Timestamp,
    /// Peak Bayesian surprise (bits/token) recorded at the boundary starting this event.
    pub boundary_surprise_bits: f64,
    /// Distinct speakers participating in this event.
    pub speakers: Vec<String>,
    /// Top salient topic keywords characterizing this event.
    pub salient_terms: Vec<String>,
    /// Surviving high-entropy turns contained in this event.
    pub turns: Vec<TranscriptTurn>,
}

impl EpisodicEvent {
    /// Renders a clean, lossless Markdown summary of this episodic event.
    #[must_use]
    pub fn render_body(&self) -> String {
        let mut out = String::new();
        for t in &self.turns {
            let _ = writeln!(out, "[t={}] [{}] {}", t.timestamp.raw(), t.speaker, t.text);
        }
        out
    }
}

/// Telemetry returned by [`segment_and_filter_stream`] and [`ingest_surprise_segmented_stream`].
#[derive(Debug, Clone)]
pub struct SurpriseSegmentReport {
    /// Total raw input turns inspected.
    pub total_turns: usize,
    /// Low-entropy chatter or near-duplicate turns dropped before indexing (`SimpleMem`).
    pub turns_filtered_out: usize,
    /// Surviving informative turns retained inside segmented events.
    pub turns_retained: usize,
    /// Segmented coherent episodic events (`EM-LLM` / `Titans`).
    pub events: Vec<EpisodicEvent>,
    /// Raw token count across all input turns.
    pub raw_tokens: usize,
    /// Retained token count across surviving event turns.
    pub retained_tokens: usize,
    /// Fraction of tokens saved by entropy-aware write filtering (`[0, 1]`).
    pub token_savings_fraction: f64,
    /// Node IDs materialized in the hypergraph (populated by [`ingest_surprise_segmented_stream`]).
    pub node_ids: Vec<NodeId>,
}

/// Runs `SimpleMem` entropy-aware write filtering + `EM-LLM`/`Titans` Bayesian-surprise episodic
/// segmentation over a raw turn stream without mutating a store.
#[must_use]
pub fn segment_and_filter_stream(
    turns: &[TranscriptTurn],
    cfg: SurpriseSegmentConfig,
) -> SurpriseSegmentReport {
    let raw_tokens: usize = turns.iter().map(|t| estimate_tokens(&t.text)).sum();
    let mut filtered_turns: Vec<(TranscriptTurn, Vec<String>)> = Vec::new();
    let mut turns_filtered_out = 0_usize;
    let mut recent_window: Vec<BTreeSet<String>> = Vec::new();

    // Stage 1: `SimpleMem` Entropy-Aware Write Filtering (drop chatter & redundant echoes).
    for turn in turns {
        let info_toks: Vec<String> = tokenize(&turn.text)
            .into_iter()
            .filter(|t| t.len() >= 2 && !is_function_word(t))
            .collect();
        let uniq: BTreeSet<String> = info_toks.iter().cloned().collect();
        let info_chars: usize = uniq.iter().map(String::len).sum();
        if uniq.len() < cfg.min_informative_tokens || info_chars < cfg.min_informative_chars {
            turns_filtered_out += 1;
            continue;
        }
        // Check novelty against recent 3 surviving turns (suppresses repetitive polling/echoes).
        let mut recent_union: BTreeSet<&str> = BTreeSet::new();
        for prev in recent_window.iter().rev().take(3) {
            for tok in prev {
                recent_union.insert(tok.as_str());
            }
        }
        let novel_count = uniq
            .iter()
            .filter(|t| !recent_union.contains(t.as_str()))
            .count();
        let novelty_ratio = novel_count as f64 / uniq.len() as f64;
        if !recent_window.is_empty() && novelty_ratio < cfg.min_novelty_ratio {
            turns_filtered_out += 1;
            continue;
        }

        recent_window.push(uniq);
        filtered_turns.push((turn.clone(), info_toks));
    }

    // Stage 2: `EM-LLM` / `Titans` Bayesian Surprise + JSD Event Boundary Detection.
    let mut events: Vec<EpisodicEvent> = Vec::new();
    let mut cur_turns: Vec<(TranscriptTurn, Vec<String>)> = Vec::new();
    let mut cur_window_tf: BTreeMap<String, usize> = BTreeMap::new();
    let mut cur_window_total = 0_usize;
    let mut surprise_history: Vec<f64> = Vec::new();
    let mut cur_boundary_surprise = 0.0_f64;

    for (turn, toks) in filtered_turns {
        let mut start_new_event = false;
        let mut turn_surprise = 0.0_f64;

        if !cur_turns.is_empty() {
            // Compute Bayesian surprise: mean -log2 P_smoothed(tok | current event window).
            let vocab = (cur_window_tf.len() + 1) as f64;
            let denom = cur_window_total as f64 + vocab;
            let sum_bits: f64 = toks
                .iter()
                .map(|t| {
                    let c = *cur_window_tf.get(t).unwrap_or(&0) as f64;
                    -((c + 0.5) / denom).log2()
                })
                .sum();
            turn_surprise = sum_bits / toks.len().max(1) as f64;

            // Compute normalized Jensen-Shannon Divergence against current event distribution.
            let jsd = jensen_shannon_divergence(&cur_window_tf, cur_window_total, &toks);

            // Compute online z-score of surprise once we have >= 2 observations.
            let z_spike = if surprise_history.len() >= 2 {
                let n = surprise_history.len() as f64;
                let mean = surprise_history.iter().sum::<f64>() / n;
                let var = surprise_history
                    .iter()
                    .map(|x| (x - mean) * (x - mean))
                    .sum::<f64>()
                    / n;
                let std_dev = var.sqrt().max(0.20);
                (turn_surprise - mean) / std_dev >= cfg.surprise_z_threshold
            } else {
                false
            };

            let time_gap = turn
                .timestamp
                .raw()
                .saturating_sub(cur_turns.last().map_or(0, |(t, _)| t.timestamp.raw()));

            if jsd >= cfg.jsd_boundary_threshold
                || (z_spike && jsd >= 0.55)
                || cur_turns.len() >= cfg.max_turns_per_event
                || time_gap >= cfg.max_temporal_gap
            {
                start_new_event = true;
            }
            surprise_history.push(turn_surprise);
        }

        if start_new_event && !cur_turns.is_empty() {
            events.push(finalize_event(
                events.len(),
                &cur_turns,
                cur_boundary_surprise,
            ));
            cur_turns.clear();
            cur_window_tf.clear();
            cur_window_total = 0;
            cur_boundary_surprise = turn_surprise;
        }

        for tok in &toks {
            *cur_window_tf.entry(tok.clone()).or_insert(0) += 1;
            cur_window_total += 1;
        }
        cur_turns.push((turn, toks));
    }

    if !cur_turns.is_empty() {
        events.push(finalize_event(
            events.len(),
            &cur_turns,
            cur_boundary_surprise,
        ));
    }

    let turns_retained: usize = events.iter().map(|e| e.turns.len()).sum();
    let retained_tokens: usize = events
        .iter()
        .flat_map(|e| e.turns.iter())
        .map(|t| estimate_tokens(&t.text))
        .sum();
    let token_savings_fraction = if raw_tokens == 0 {
        0.0
    } else {
        (1.0 - (retained_tokens as f64 / raw_tokens as f64)).clamp(0.0, 1.0)
    };

    SurpriseSegmentReport {
        total_turns: turns.len(),
        turns_filtered_out,
        turns_retained,
        events,
        raw_tokens,
        retained_tokens,
        token_savings_fraction,
        node_ids: Vec::new(),
    }
}

/// Segments & filters `turns` and materializes each coherent [`EpisodicEvent`] into `store`,
/// linking sequential events via `EdgeKind::NextPassage`.
pub fn ingest_surprise_segmented_stream(
    store: &mut HypergraphStore,
    session_label: &str,
    turns: &[TranscriptTurn],
    cfg: SurpriseSegmentConfig,
) -> Result<SurpriseSegmentReport> {
    let mut rep = segment_and_filter_stream(turns, cfg);
    let mut prev_node: Option<NodeId> = None;

    for ev in &rep.events {
        let topic = if ev.salient_terms.is_empty() {
            format!("Segment #{}", ev.event_index + 1)
        } else {
            ev.salient_terms
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(" / ")
        };
        let title = format!("{session_label} Event #{}: {topic}", ev.event_index + 1);
        let body = ev.render_body();
        let digest = format!(
            "Episodic event ({} turns, t={}..{}, surprise={:.2}b): {}",
            ev.turns.len(),
            ev.start_ts.raw(),
            ev.end_ts.raw(),
            ev.boundary_surprise_bits,
            topic
        );
        let mut draft = NodeDraft::new(NodeKind::Fact, title, body, ev.end_ts)
            .with_digest(digest)
            .with_trust(SourceTrust::AgentObserved, 0.85)
            .with_tags(ev.salient_terms.clone());
        draft.memory_category = Some(crate::model::MemoryCategory::Event);
        draft.extra_frontmatter.insert(
            "boundary_surprise_bits".to_string(),
            format!("{:.3}", ev.boundary_surprise_bits),
        );
        let out = retain_node(store, draft)?;
        if let Some(prev) = prev_node {
            let _ = store.add_hyperedge(
                EdgeKind::NextPassage,
                "next_episodic_event",
                vec![
                    Participant::new(prev, ParticipantRole::Subject),
                    Participant::new(out.node_id, ParticipantRole::Object),
                ],
                1.0,
                Opinion::default(),
                BiTemporal::new(ev.end_ts, ev.end_ts),
            );
        }
        prev_node = Some(out.node_id);
        rep.node_ids.push(out.node_id);
    }
    Ok(rep)
}

fn finalize_event(
    event_index: usize,
    turns: &[(TranscriptTurn, Vec<String>)],
    boundary_surprise_bits: f64,
) -> EpisodicEvent {
    let start_ts = turns
        .first()
        .map_or(Timestamp::new(0), |(t, _)| t.timestamp);
    let end_ts = turns.last().map_or(start_ts, |(t, _)| t.timestamp);
    let mut speakers = Vec::new();
    let mut tf: BTreeMap<String, usize> = BTreeMap::new();
    for (t, toks) in turns {
        if !speakers.contains(&t.speaker) {
            speakers.push(t.speaker.clone());
        }
        for tok in toks {
            *tf.entry(tok.clone()).or_insert(0) += 1;
        }
    }
    let mut ranked_terms: Vec<(String, usize)> = tf.into_iter().collect();
    ranked_terms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let salient_terms = ranked_terms.into_iter().take(5).map(|(t, _)| t).collect();
    EpisodicEvent {
        event_index,
        start_ts,
        end_ts,
        boundary_surprise_bits,
        speakers,
        salient_terms,
        turns: turns.iter().map(|(t, _)| t.clone()).collect(),
    }
}

/// Computes normalized Jensen-Shannon Divergence in `[0, 1]` between the active event token
/// distribution `window_tf` and a candidate turn's tokens `turn_toks`.
fn jensen_shannon_divergence(
    window_tf: &BTreeMap<String, usize>,
    window_total: usize,
    turn_toks: &[String],
) -> f64 {
    if window_total == 0 || turn_toks.is_empty() {
        return 0.0;
    }
    let mut q_tf: BTreeMap<&str, usize> = BTreeMap::new();
    for t in turn_toks {
        *q_tf.entry(t.as_str()).or_insert(0) += 1;
    }
    let q_total = turn_toks.len() as f64;
    let p_total = window_total as f64;

    let mut keys: BTreeSet<&str> = window_tf.keys().map(String::as_str).collect();
    for &k in q_tf.keys() {
        keys.insert(k);
    }

    let mut kl_pm = 0.0_f64;
    let mut kl_qm = 0.0_f64;
    for k in keys {
        let p = *window_tf.get(k).unwrap_or(&0) as f64 / p_total;
        let q = *q_tf.get(k).unwrap_or(&0) as f64 / q_total;
        let m = f64::midpoint(p, q);
        if p > 0.0 {
            kl_pm += p * (p / m).log2();
        }
        if q > 0.0 {
            kl_qm += q * (q / m).log2();
        }
    }
    f64::midpoint(kl_pm, kl_qm).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surprise_segmenter_drops_low_entropy_chatter_and_cuts_distinct_topic_events() {
        let turns = vec![
            TranscriptTurn {
                timestamp: Timestamp::new(10),
                speaker: "user".to_string(),
                text: "PostgreSQL WAL archival stalled because pg_wal partition hit 98% disk.".to_string(),
                tags: Vec::new(),
            },
            TranscriptTurn {
                timestamp: Timestamp::new(20),
                speaker: "agent".to_string(),
                text: "ok".to_string(),
                tags: Vec::new(),
            },
            TranscriptTurn {
                timestamp: Timestamp::new(25),
                speaker: "agent".to_string(),
                text: "PostgreSQL WAL archival stalled because pg_wal partition hit 98% disk.".to_string(),
                tags: Vec::new(),
            },
            TranscriptTurn {
                timestamp: Timestamp::new(30),
                speaker: "agent".to_string(),
                text: "Expanding pg_wal volume and tuning archive_command resolved PostgreSQL WAL stall.".to_string(),
                tags: Vec::new(),
            },
            TranscriptTurn {
                timestamp: Timestamp::new(35),
                speaker: "user".to_string(),
                text: "thanks!".to_string(),
                tags: Vec::new(),
            },
            // Sharp Bayesian surprise topic shift to TLS / Kubernetes ingress!
            TranscriptTurn {
                timestamp: Timestamp::new(40),
                speaker: "user".to_string(),
                text: "Now rotate the expired Kubernetes ingress TLS wildcard certificate via cert-manager.".to_string(),
                tags: Vec::new(),
            },
            TranscriptTurn {
                timestamp: Timestamp::new(50),
                speaker: "agent".to_string(),
                text: "Triggered cert-manager ACME DNS01 challenge for Kubernetes ingress TLS certificate.".to_string(),
                tags: Vec::new(),
            },
        ];

        let mut store = HypergraphStore::new();
        let rep = ingest_surprise_segmented_stream(
            &mut store,
            "ops-session",
            &turns,
            SurpriseSegmentConfig::default(),
        )
        .expect("segment stream");

        assert_eq!(
            rep.turns_filtered_out, 3,
            "must drop 'ok', verbatim echo, and 'thanks!'"
        );
        assert_eq!(rep.turns_retained, 4);
        assert_eq!(
            rep.events.len(),
            2,
            "must segment PostgreSQL WAL and Kubernetes TLS into 2 clean episodic events"
        );
        assert!(
            rep.token_savings_fraction >= 0.20,
            "expected >=20% token savings, got {:.1}%",
            rep.token_savings_fraction * 100.0
        );
        assert_eq!(rep.node_ids.len(), 2);
    }
}
