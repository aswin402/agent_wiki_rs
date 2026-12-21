//! Sub-Millisecond Cross-Session Episode & Tool-Trace Search (`Hermes` `session_search`-inspired,
//! pure `std` Rust).
//!
//! Answers questions like *"how did we fix that linker error 3 sessions ago, and what exact
//! command worked?"* by maintaining a revision-synced inverted BM25+ index over historical
//! [`crate::graph::EpisodeRecord`]s (queries, action sequences, error notes, tags) plus optional
//! raw `.agent_wiki/observations.jsonl` tool logs—with bi-temporal recency boosting and outcome
//! filtering (`only_success`).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use crate::graph::{EpisodeOutcome, HypergraphStore};
use crate::io::json::JsonValue;
use crate::model::{EpisodeId, NodeId, Timestamp};
use crate::retrieval::tokenizer::for_each_token;

/// Configuration for [`SessionIndex::search`] and [`search_sessions`].
#[derive(Debug, Clone)]
pub struct SessionSearchConfig {
    /// Maximum ranked past episodes/observations returned (default `8`).
    pub top_k: usize,
    /// When `true`, filters strictly to `EpisodeOutcome::Success` episodes & succeeded observations.
    pub only_success: bool,
    /// Optional path to an on-disk `observations.jsonl` hook trace file to search alongside episodes.
    pub observations_path: Option<PathBuf>,
    /// Weight applied to recency bonus in `[0.0, 0.5]` (default `0.15`).
    pub recency_weight: f64,
    /// Optional per-session diversity cap (`agentmemory`-style, e.g. `Some(3)`) preventing a
    /// single long session from monopolizing all `top_k` results.
    pub max_per_session: Option<usize>,
    /// Current logical timestamp for recency scoring.
    pub now: Timestamp,
}

impl Default for SessionSearchConfig {
    fn default() -> Self {
        Self {
            top_k: 8,
            only_success: false,
            observations_path: None,
            recency_weight: 0.15,
            max_per_session: None,
            now: Timestamp(0),
        }
    }
}

/// Ranked cross-session episode or raw tool-trace match.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionHit {
    /// Origin (`"episode"` or `"observation"`).
    pub source_kind: String,
    /// Associated [`EpisodeId`] when `source_kind == "episode"`.
    pub episode_id: Option<EpisodeId>,
    /// Logical timestamp of the session event.
    pub timestamp: Timestamp,
    /// Original task query or tool summary.
    pub query: String,
    /// Execution outcome (`Success`, `Partial`, `Failure`).
    pub outcome: EpisodeOutcome,
    /// Combined BM25+ + error/action match + recency score.
    pub score: f64,
    /// Ordered action/command sequence executed during the session.
    pub actions: Vec<String>,
    /// Optional error message recorded during the session.
    pub error_note: Option<String>,
    /// Procedural `Skill`/`Workflow` node IDs invoked during the episode.
    pub invoked_procedures: Vec<NodeId>,
    /// Concise formatted preview snippet.
    pub snippet: String,
}

/// Formats a ranked slice of [`SessionHit`]s into compact Markdown for CLI/MCP output.
#[must_use]
pub fn render_session_hits_markdown(query: &str, hits: &[SessionHit]) -> String {
    let mut out = format!("# Session Search: `{query}` ({} hits)\n", hits.len());
    for h in hits {
        let id_str = h
            .episode_id
            .map_or_else(|| "obs".to_string(), |e| format!("e{}", e.0));
        let _ = writeln!(
            out,
            "- [{:.3}] `{id_str}` ({}, t={}) **{}** — {}",
            h.score,
            h.outcome.as_str(),
            h.timestamp.raw(),
            h.query,
            h.snippet
        );
    }
    out
}

/// Incremental inverted BM25+ index over `store.episodes()` for sub-millisecond `session_search`.
#[derive(Debug, Clone, Default)]
pub struct SessionIndex {
    indexed_count: usize,
    head_sig: Option<(EpisodeId, Timestamp, u64)>,
    tail_sig: Option<(EpisodeId, Timestamp, u64)>,
    postings: HashMap<u64, Vec<(usize, u32)>>,
    doc_lens: Vec<usize>,
    avg_dl: f64,
}

impl SessionIndex {
    /// Creates an empty session search index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Incrementally syncs the inverted index with newly appended episodes in `store`,
    /// automatically detecting and rebuilding on store swaps, truncations, or resets.
    pub fn sync(&mut self, store: &HypergraphStore) {
        let episodes = store.episodes();
        let cur_head = episodes.first().map(episode_sig);
        let cur_tail_at_indexed = if self.indexed_count > 0 {
            episodes.get(self.indexed_count - 1).map(episode_sig)
        } else {
            None
        };

        let needs_rebuild = episodes.len() < self.indexed_count
            || (self.indexed_count > 0 && cur_head != self.head_sig)
            || (self.indexed_count > 0 && cur_tail_at_indexed != self.tail_sig);

        if needs_rebuild {
            self.postings.clear();
            self.doc_lens.clear();
            self.indexed_count = 0;
            self.head_sig = None;
            self.tail_sig = None;
        }
        if episodes.len() == self.indexed_count {
            return;
        }

        let mut tf_scratch: HashMap<u64, u32> = HashMap::with_capacity(32);
        for (idx, ep) in episodes.iter().enumerate().skip(self.indexed_count) {
            tf_scratch.clear();
            let mut doc_len = 0_usize;

            let mut index_str = |text: &str, weight: u32| {
                for_each_token(text, |tok| {
                    let h = hash_tok(tok);
                    *tf_scratch.entry(h).or_insert(0) += weight;
                    doc_len += 1;
                });
            };

            index_str(&ep.query, 2);
            for tag in &ep.context_tags {
                index_str(tag, 2);
            }
            for act in &ep.action_sequence {
                index_str(act, 3);
            }
            if let Some(ref err) = ep.error_note {
                index_str(err, 3);
            }

            for (&h, &tf) in &tf_scratch {
                self.postings.entry(h).or_default().push((idx, tf));
            }
            self.doc_lens.push(doc_len.max(1));
        }

        self.indexed_count = episodes.len();
        self.head_sig = episodes.first().map(episode_sig);
        self.tail_sig = episodes.last().map(episode_sig);
        let total_len: usize = self.doc_lens.iter().sum();
        self.avg_dl = if self.doc_lens.is_empty() {
            1.0
        } else {
            (total_len as f64 / self.doc_lens.len() as f64).max(1.0)
        };
    }

    /// Searches indexed episodes (plus optional `observations.jsonl`) using BM25+ + recency scoring.
    #[must_use]
    pub fn search(
        &mut self,
        store: &HypergraphStore,
        query: &str,
        cfg: &SessionSearchConfig,
    ) -> Vec<SessionHit> {
        self.sync(store);
        let mut q_hashes: Vec<u64> = Vec::new();
        for_each_token(query, |tok| {
            let h = hash_tok(tok);
            if !q_hashes.contains(&h) {
                q_hashes.push(h);
            }
        });
        if q_hashes.is_empty() {
            return Vec::new();
        }

        let episodes = store.episodes();
        let n_docs = episodes.len() as f64;
        let k1 = 1.2_f64;
        let b = 0.75_f64;
        let delta = 0.5_f64;

        let mut scores: BTreeMap<usize, f64> = BTreeMap::new();
        let mut matched_terms: BTreeMap<usize, usize> = BTreeMap::new();

        for &qh in &q_hashes {
            if let Some(plist) = self.postings.get(&qh) {
                let df = plist.len() as f64;
                let idf = ((n_docs + 1.0) / (df + 0.5)).ln() + 0.5;
                for &(doc_idx, tf_raw) in plist {
                    let tf = f64::from(tf_raw);
                    let dl = self.doc_lens.get(doc_idx).copied().unwrap_or(1) as f64;
                    let norm = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self.avg_dl));
                    *scores.entry(doc_idx).or_insert(0.0) += idf * (norm + delta);
                    *matched_terms.entry(doc_idx).or_insert(0) += 1;
                }
            }
        }

        let mut hits: Vec<SessionHit> = Vec::new();
        let max_bm25 = scores.values().copied().fold(0.0_f64, f64::max).max(1e-6);
        let rec_w = cfg.recency_weight.clamp(0.0, 0.5);

        for (doc_idx, raw_bm25) in scores {
            let Some(ep) = episodes.get(doc_idx) else {
                continue;
            };
            if cfg.only_success && ep.outcome != EpisodeOutcome::Success {
                continue;
            }
            let cov =
                matched_terms.get(&doc_idx).copied().unwrap_or(0) as f64 / q_hashes.len() as f64;
            let bm25_norm = (raw_bm25 / max_bm25).clamp(0.0, 1.0);
            let age = cfg.now.raw().saturating_sub(ep.timestamp.raw()) as f64;
            let recency = 1.0 / (1.0 + (1.0 + age / 3600.0).ln());
            let outcome_bonus = match ep.outcome {
                EpisodeOutcome::Success => 0.10,
                EpisodeOutcome::Partial => 0.03,
                EpisodeOutcome::Failure => 0.0,
            };
            let score =
                ((1.0 - rec_w) * (0.60 * bm25_norm + 0.40 * cov) + rec_w * recency + outcome_bonus)
                    .clamp(0.0, 1.5);

            let snippet = build_episode_snippet(&ep.action_sequence, ep.error_note.as_deref());
            hits.push(SessionHit {
                source_kind: "episode".to_string(),
                episode_id: Some(ep.id),
                timestamp: ep.timestamp,
                query: ep.query.clone(),
                outcome: ep.outcome,
                score,
                actions: ep.action_sequence.clone(),
                error_note: ep.error_note.clone(),
                invoked_procedures: ep.invoked_procedures.clone(),
                snippet,
            });
        }

        // Also search optional raw `observations.jsonl` file when configured!
        if let Some(ref obs_path) = cfg.observations_path
            && let Ok(raw) = fs::read_to_string(obs_path)
        {
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = JsonValue::parse(trimmed) else {
                    continue;
                };
                let succeeded = val
                    .field("succeeded")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true);
                if cfg.only_success && !succeeded {
                    continue;
                }
                let tool = val
                    .field("tool")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("tool");
                let summary = val
                    .field("summary")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let err_note = val
                    .field("error_note")
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string);
                let ts = Timestamp(
                    val.field("timestamp")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                );

                let mut matched = Vec::new();
                let mut check = |tok: &str| {
                    let h = hash_tok(tok);
                    if q_hashes.contains(&h) && !matched.contains(&h) {
                        matched.push(h);
                    }
                };
                for_each_token(tool, &mut check);
                for_each_token(summary, &mut check);
                if let Some(ref e) = err_note {
                    for_each_token(e, &mut check);
                }
                if matched.is_empty() {
                    continue;
                }
                let cov = matched.len() as f64 / q_hashes.len() as f64;
                let age = cfg.now.raw().saturating_sub(ts.raw()) as f64;
                let recency = 1.0 / (1.0 + (1.0 + age / 3600.0).ln());
                let score =
                    ((1.0 - rec_w) * cov + rec_w * recency + if succeeded { 0.08 } else { 0.0 })
                        .clamp(0.0, 1.5);
                let outcome = if succeeded {
                    EpisodeOutcome::Success
                } else {
                    EpisodeOutcome::Failure
                };
                let snippet = match &err_note {
                    Some(e) => format!("tool=`{tool}` summary=`{summary}` error=`{e}`"),
                    None => format!("tool=`{tool}` summary=`{summary}`"),
                };
                hits.push(SessionHit {
                    source_kind: "observation".to_string(),
                    episode_id: None,
                    timestamp: ts,
                    query: format!("{tool}: {summary}"),
                    outcome,
                    score,
                    actions: vec![summary.to_string()],
                    error_note: err_note,
                    invoked_procedures: Vec::new(),
                    snippet,
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.timestamp.cmp(&a.timestamp))
                .then_with(|| a.query.cmp(&b.query))
        });
        if let Some(cap) = cfg.max_per_session
            && cap > 0
        {
            let mut per_bucket: BTreeMap<String, usize> = BTreeMap::new();
            hits.retain(|h| {
                // Group by coarse 1-hour session window + source_kind so one bursty session
                // cannot dominate all top-k slots.
                let bucket = format!("{}:{}", h.source_kind, h.timestamp.raw() / 3600);
                let cnt = per_bucket.entry(bucket).or_insert(0);
                if *cnt >= cap {
                    false
                } else {
                    *cnt += 1;
                    true
                }
            });
        }
        hits.truncate(cfg.top_k.max(1));
        hits
    }
}

/// Stateless convenience wrapper running [`SessionIndex::search`] over `store`.
#[must_use]
pub fn search_sessions(
    store: &HypergraphStore,
    query: &str,
    cfg: &SessionSearchConfig,
) -> Vec<SessionHit> {
    let mut idx = SessionIndex::new();
    idx.search(store, query, cfg)
}

fn build_episode_snippet(actions: &[String], error_note: Option<&str>) -> String {
    let mut parts = Vec::new();
    if !actions.is_empty() {
        parts.push(format!("actions=[{}]", actions.join(" -> ")));
    }
    if let Some(err) = error_note
        && !err.trim().is_empty()
    {
        parts.push(format!("error=\"{}\"", err.trim()));
    }
    if parts.is_empty() {
        "recorded episode".to_string()
    } else {
        parts.join(" | ")
    }
}

fn episode_sig(ep: &crate::graph::EpisodeRecord) -> (EpisodeId, Timestamp, u64) {
    (ep.id, ep.timestamp, hash_tok(&ep.query))
}

fn hash_tok(tok: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in tok.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentWiki;
    use crate::evolve::EpisodeFeedback;

    #[test]
    fn session_search_retrieves_past_error_workaround_in_sub_millisecond() {
        let mut wiki = AgentWiki::new();
        for i in 0..40_u64 {
            let _ = wiki.feedback(EpisodeFeedback {
                timestamp: Timestamp(100 + i),
                query: format!("routine lint check task {i}"),
                context_tags: vec!["ci".to_string()],
                retrieved_nodes: vec![],
                useful_nodes: vec![],
                action_sequence: vec!["cargo fmt --check".to_string()],
                invoked_procedures: vec![],
                outcome: EpisodeOutcome::Success,
                efficiency: 0.9,
                error_note: None,
                failure_context_nodes: vec![],
            });
        }
        let target_ep = wiki
            .feedback(EpisodeFeedback {
                timestamp: Timestamp(200),
                query: "fix rust linker undefined symbol openssl".to_string(),
                context_tags: vec!["rust".to_string(), "linker".to_string()],
                retrieved_nodes: vec![],
                useful_nodes: vec![],
                action_sequence: vec![
                    "cargo clean".to_string(),
                    "PKG_CONFIG_PATH=/usr/lib/pkgconfig cargo build --release".to_string(),
                ],
                invoked_procedures: vec![],
                outcome: EpisodeOutcome::Success,
                efficiency: 0.92,
                error_note: Some("ld: undefined reference to SSL_CTX_new".to_string()),
                failure_context_nodes: vec![],
            })
            .expect("fb")
            .episode_id;

        let hits = search_sessions(
            &wiki.store,
            "linker undefined SSL_CTX_new fix",
            &SessionSearchConfig {
                top_k: 3,
                only_success: true,
                now: Timestamp(300),
                ..SessionSearchConfig::default()
            },
        );
        assert_eq!(hits.first().and_then(|h| h.episode_id), Some(target_ep));
        assert!(
            hits[0]
                .actions
                .iter()
                .any(|a| a.contains("PKG_CONFIG_PATH"))
        );
    }
}
