//! **`xMemory`** (*"Beyond RAG for Agent Memory: Retrieval by Decoupling and Aggregation"*,
//! Hu et al., `arXiv:2602.02007`, pure-`std` Rust, zero external crates).
//!
//! Solves the core failure mode of standard flat RAG on continuous conversational agent memory
//! (where topics, preferences, and updates echo repeatedly):
//! 1. **Decouple Before Aggregate (4-Tier Living Revisable Hierarchy):**
//!    `Level 0: Raw Messages` → `Level 1: Local Event Episodes` →
//!    `Level 2: Atomic Memory Components` (echo-deduplicated reusable facts/updates) →
//!    `Level 3: Dynamic High-Level Themes`.
//! 2. **Sparsity–Semantic Faithfulness Objective (`Split` & `Merge`):**
//!    Optimizes `J(T) = alpha * IntraCohesion - beta * InterOverlap - lambda * SizeImbalance`,
//!    splitting oversized/heterogeneous themes and merging overlapping fragmented themes with
//!    retroactive component reassignment.
//! 3. **Top-Down Uncertainty-Gated Adaptive Expansion:**
//!    Selects a compact, diverse backbone of complementary Themes + Atomic Components first,
//!    estimates explicit reader uncertainty `U(q, B)` (slot entropy + specificity gaps + optional
//!    `Julia-1` `/v1/systemone` sufficiency), and **only drills down to Local Episodes / Raw
//!    Messages when expanding that branch measurably reduces uncertainty (`delta_U >= eps`)**.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::io::local_models::JuliaClient;
use crate::model::node::estimate_tokens;
use crate::model::{NodeId, NodeStatus, Timestamp};
use crate::retrieval::tokenizer::{char_trigram_weights, sparse_cosine, tokenize};
use crate::retrieval::working_canvas::can_agent_read_node_rbac;

// ---------------------------------------------------------------------------
// 4-Tier Living Hierarchy Data Structures
// ---------------------------------------------------------------------------

/// Level 0: Raw conversational turn / message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XMemoryMessage {
    /// Stable message identifier (e.g. `"m1"`, `"turn_42"`).
    pub id: String,
    /// Session or conversation identifier.
    pub session_id: String,
    /// Speaker label (e.g. `"user"`, `"assistant"`, `"alice"`).
    pub speaker: String,
    /// Raw verbatim message text.
    pub text: String,
    /// Message timestamp.
    pub timestamp: Timestamp,
    /// Optional backing hypergraph node ID (when built from `HypergraphStore`).
    pub source_node_id: Option<NodeId>,
}

/// Level 1: Contiguous local event segment grouping topically/temporally related raw messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XMemoryEpisode {
    /// Deterministic episode identifier (`"ep_0"`, ...).
    pub id: String,
    /// Session identifier.
    pub session_id: String,
    /// Ordered Level 0 message IDs belonging to this local event.
    pub message_ids: Vec<String>,
    /// Earliest timestamp in this episode.
    pub start_time: Timestamp,
    /// Latest timestamp in this episode.
    pub end_time: Timestamp,
    /// Concise extractive summary of this local event segment.
    pub summary: String,
    /// Estimated token cost of all messages in this episode.
    pub raw_tokens: usize,
}

/// Level 2: Decoupled, echo-deduplicated atomic semantic fact/state update/preference.
#[derive(Debug, Clone, PartialEq)]
pub struct XMemoryComponent {
    /// Deterministic component identifier (`"cmp_0"`, ...).
    pub id: String,
    /// Concise atomic semantic statement (distinguishing details preserved, echoes merged).
    pub statement: String,
    /// Provenance Level 1 episode IDs supporting this component.
    pub episode_ids: Vec<String>,
    /// Provenance Level 0 raw message IDs supporting this component.
    pub message_ids: Vec<String>,
    /// Optional backing hypergraph node IDs.
    pub source_node_ids: Vec<NodeId>,
    /// Number of echoing raw turns collapsed into this single atomic component (`>= 1`).
    pub echo_count: usize,
    /// Latest observation timestamp.
    pub latest_timestamp: Timestamp,
    /// Tokenized normalized keywords.
    pub terms: BTreeSet<String>,
    /// Character trigram profile for fast cosine similarity & split/merge clustering.
    pub trigrams: BTreeMap<u32, f64>,
    /// Estimated token cost of `statement`.
    pub tokens: usize,
    /// Assigned Level 3 theme ID (if grouped).
    pub theme_id: Option<String>,
}

/// Level 3: Dynamic high-level thematic group governed by the Sparsity–Semantic Faithfulness objective.
#[derive(Debug, Clone, PartialEq)]
pub struct XMemoryTheme {
    /// Deterministic theme identifier (`"thm_0"`, ...).
    pub id: String,
    /// Concise human-readable theme label derived from top IDF centroid terms.
    pub label: String,
    /// High-level theme synopsis combining distinguishing highlights of member components.
    pub summary: String,
    /// Member Level 2 component IDs.
    pub component_ids: Vec<String>,
    /// Normalized centroid trigram weights for split/merge decisions.
    pub centroid_trigrams: BTreeMap<u32, f64>,
    /// Union of representative member terms.
    pub terms: BTreeSet<String>,
    /// Mean pairwise intra-theme cosine cohesion in `[0.0, 1.0]`.
    pub cohesion: f64,
}

/// Configuration for building & rebalancing an [`XMemoryHierarchy`].
#[derive(Debug, Clone)]
pub struct XMemoryConfig {
    /// Cosine similarity threshold above which two raw sentences collapse as echoing duplicates (default `0.62`).
    pub echo_dedup_threshold: f64,
    /// Maximum components per theme before split evaluation (default `6`).
    pub max_theme_size: usize,
    /// Minimum intra-theme cohesion below which a theme (`len >= 4`) is split (default `0.28`).
    pub min_theme_cohesion: f64,
    /// Centroid cosine similarity above which two themes merge (default `0.48`).
    pub merge_similarity_threshold: f64,
    /// Minimum lexical overlap between consecutive messages to stay in the same local episode (default `0.10`).
    pub episode_continuity_threshold: f64,
    /// Maximum messages per local episode segment (default `6`).
    pub max_messages_per_episode: usize,
    /// Sparsity–Semantics objective weight `alpha` (intra-theme cohesion, default `1.0`).
    pub obj_alpha_cohesion: f64,
    /// Sparsity–Semantics objective weight `beta` (inter-theme overlap penalty, default `0.75`).
    pub obj_beta_overlap: f64,
    /// Sparsity–Semantics objective weight `lambda` (size-imbalance / sparsity penalty, default `0.35`).
    pub obj_lambda_sparsity: f64,
}

impl Default for XMemoryConfig {
    fn default() -> Self {
        Self {
            echo_dedup_threshold: 0.62,
            max_theme_size: 6,
            min_theme_cohesion: 0.28,
            merge_similarity_threshold: 0.48,
            episode_continuity_threshold: 0.10,
            max_messages_per_episode: 6,
            obj_alpha_cohesion: 1.0,
            obj_beta_overlap: 0.75,
            obj_lambda_sparsity: 0.35,
        }
    }
}

/// Audit report emitted by [`XMemoryHierarchy::rebalance_sparsity_semantics`].
#[derive(Debug, Clone, PartialEq)]
pub struct XMemoryRebalanceReport {
    /// Objective value `J(T)` before split/merge restructuring.
    pub objective_before: f64,
    /// Objective value `J(T)` after split/merge restructuring.
    pub objective_after: f64,
    /// Number of oversized/heterogeneous themes split.
    pub splits_performed: usize,
    /// Number of overlapping theme pairs merged.
    pub merges_performed: usize,
    /// Number of components retroactively reassigned to sharper themes.
    pub components_reassigned: usize,
    /// Final theme count.
    pub final_theme_count: usize,
}

/// Ingestion summary returned by [`XMemoryHierarchy::ingest_messages`].
#[derive(Debug, Clone, PartialEq)]
pub struct XMemoryIngestReport {
    /// Raw messages ingested.
    pub messages_ingested: usize,
    /// Local episodes segmented.
    pub episodes_created: usize,
    /// Distinct atomic semantic components created.
    pub components_created: usize,
    /// Redundant conversational echoes collapsed into existing components.
    pub echoes_collapsed: usize,
    /// Rebalance report after applying Sparsity–Semantics Split/Merge.
    pub rebalance: XMemoryRebalanceReport,
}

/// Configuration for top-down uncertainty-gated retrieval ([`XMemoryHierarchy::retrieve_top_down`]).
#[derive(Debug, Clone)]
pub struct XMemoryRetrieveConfig {
    /// Maximum top themes to activate in Stage 1 (default `3`).
    pub max_themes: usize,
    /// Maximum diverse complementary components in the semantic backbone (default `6`).
    pub max_components: usize,
    /// Maximum total token budget across backbone + optional drill-down (default `600`).
    pub token_budget: usize,
    /// MMR diversity lambda in `[0, 1]` (higher = relevance, lower = echo diversity, default `0.72`).
    pub mmr_lambda: f64,
    /// Reader uncertainty threshold above which Stage 3 evaluates lower-tier expansion (default `0.35`).
    pub uncertainty_expand_threshold: f64,
    /// Minimum measurable uncertainty drop `delta_U` required to keep a raw/episode expansion (default `0.06`).
    pub min_uncertainty_reduction: f64,
}

impl Default for XMemoryRetrieveConfig {
    fn default() -> Self {
        Self {
            max_themes: 3,
            max_components: 6,
            token_budget: 600,
            mmr_lambda: 0.72,
            uncertainty_expand_threshold: 0.35,
            min_uncertainty_reduction: 0.06,
        }
    }
}

/// Complete trace & packed context returned by [`XMemoryHierarchy::retrieve_top_down`].
#[derive(Debug, Clone, PartialEq)]
pub struct XMemoryRetrieveResult {
    /// Activated Level 3 theme IDs.
    pub selected_themes: Vec<String>,
    /// Selected Level 2 complementary atomic component IDs.
    pub selected_components: Vec<String>,
    /// Level 1 episode IDs expanded ONLY because uncertainty remained above threshold.
    pub expanded_episodes: Vec<String>,
    /// Level 0 raw message IDs expanded ONLY when they measurably reduced reader uncertainty.
    pub expanded_messages: Vec<String>,
    /// Reader uncertainty `U(q, B)` on the Level 2 semantic backbone BEFORE drill-down (`[0, 1]`).
    pub uncertainty_before_expansion: f64,
    /// Reader uncertainty `U(q, B')` AFTER optional uncertainty-gated drill-down (`[0, 1]`).
    pub uncertainty_after_expansion: f64,
    /// Whether the uncertainty gate triggered lower-tier expansion.
    pub triggered_expansion: bool,
    /// Total tokens emitted in `rendered`.
    pub tokens_used: usize,
    /// Total tokens that flat raw-message retrieval over the same candidate pool would have consumed.
    pub flat_raw_tokens_estimate: usize,
    /// Fraction of tokens saved relative to flat raw-message dumping (`[0, 1]`).
    pub token_savings_ratio: f64,
    /// Evaluator backend for uncertainty (`"julia_systemone"` or `"deterministic"`).
    pub uncertainty_source: String,
    /// Compact top-down grounded Markdown context ready for the agent prompt.
    pub rendered: String,
}

/// Living 4-tier `xMemory` hierarchy (`Raw Messages -> Episodes -> Components -> Themes`).
#[derive(Debug, Clone, Default)]
pub struct XMemoryHierarchy {
    /// Level 0 raw messages indexed by ID.
    pub messages: BTreeMap<String, XMemoryMessage>,
    /// Level 1 local event episodes indexed by ID.
    pub episodes: BTreeMap<String, XMemoryEpisode>,
    /// Level 2 decoupled atomic memory components indexed by ID.
    pub components: BTreeMap<String, XMemoryComponent>,
    /// Level 3 dynamic thematic groups indexed by ID.
    pub themes: BTreeMap<String, XMemoryTheme>,
    /// Inverted token -> component IDs posting lists for O(1)-amortized echo deduplication.
    term_postings: BTreeMap<String, Vec<String>>,
    next_ep_seq: usize,
    next_cmp_seq: usize,
    next_thm_seq: usize,
}

impl XMemoryHierarchy {
    /// Creates an empty [`XMemoryHierarchy`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a live 4-tier [`XMemoryHierarchy`] directly from accessible active nodes in `store`.
    #[must_use]
    pub fn from_store(
        store: &HypergraphStore,
        project_scope: Option<&str>,
        agent_id: Option<&str>,
        now: Timestamp,
        cfg: &XMemoryConfig,
    ) -> Self {
        let mut msgs = Vec::new();
        let norm_proj = project_scope
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty());

        for node in store.nodes() {
            if node.status != NodeStatus::Active || node.is_expired_at(now) {
                continue;
            }
            if !can_agent_read_node_rbac(store, store.teams(), agent_id, node) {
                continue;
            }
            if let Some(ref p) = norm_proj
                && node
                    .project_scope
                    .as_deref()
                    .is_some_and(|np| np.to_ascii_lowercase() != *p)
            {
                continue;
            }
            let session = node
                .extra_frontmatter
                .get("session_id")
                .cloned()
                .or_else(|| node.project_scope.clone())
                .unwrap_or_else(|| node.kind.as_str().to_string());
            let speaker = node
                .extra_frontmatter
                .get("speaker")
                .cloned()
                .unwrap_or_else(|| node.kind.as_str().to_string());
            let text = if node.content.digest.trim().is_empty() {
                if node.content.full.trim().is_empty() {
                    node.title.clone()
                } else {
                    format!(
                        "{}: {}",
                        node.title,
                        truncate_chars(node.content.full.trim(), 280)
                    )
                }
            } else {
                format!("{}: {}", node.title, node.content.digest.trim())
            };
            msgs.push(XMemoryMessage {
                id: node.id.to_string(),
                session_id: session,
                speaker,
                text,
                timestamp: node.temporal.valid_from,
                source_node_id: Some(node.id),
            });
        }
        msgs.sort_by(|a, b| {
            a.session_id
                .cmp(&b.session_id)
                .then_with(|| a.timestamp.cmp(&b.timestamp))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut h = Self::new();
        let _ = h.ingest_messages(&msgs, cfg);
        h
    }

    /// Ingests raw Level 0 messages through the `Decouple Before Aggregate` pipeline:
    /// 1. Segments contiguous turns into Level 1 Local Episodes,
    /// 2. Decouples atomic non-redundant Level 2 Memory Components (collapsing near-duplicate echoes
    ///    while preserving provenance pointers to every supporting episode & raw message),
    /// 3. Assigns components to Level 3 Themes and runs [`Self::rebalance_sparsity_semantics`].
    pub fn ingest_messages(
        &mut self,
        messages: &[XMemoryMessage],
        cfg: &XMemoryConfig,
    ) -> XMemoryIngestReport {
        if messages.is_empty() {
            let rebalance = self.rebalance_sparsity_semantics(cfg);
            return XMemoryIngestReport {
                messages_ingested: 0,
                episodes_created: 0,
                components_created: 0,
                echoes_collapsed: 0,
                rebalance,
            };
        }

        // Store raw messages (Level 0)
        for m in messages {
            self.messages.insert(m.id.clone(), m.clone());
        }

        // Level 1: Segment into contiguous local episodes by session & topical continuity
        let mut episodes_created = 0_usize;
        let mut new_episodes: Vec<XMemoryEpisode> = Vec::new();
        let mut cur_msgs: Vec<&XMemoryMessage> = Vec::new();
        let mut cur_terms: BTreeSet<String> = BTreeSet::new();

        let flush_ep =
            |seq: &mut usize, buf: &mut Vec<&XMemoryMessage>, out: &mut Vec<XMemoryEpisode>| {
                if buf.is_empty() {
                    return;
                }
                let ep_id = format!("ep_{}", *seq);
                *seq += 1;
                let session_id = buf[0].session_id.clone();
                let start_time = buf
                    .iter()
                    .map(|m| m.timestamp)
                    .min()
                    .unwrap_or(Timestamp(0));
                let end_time = buf
                    .iter()
                    .map(|m| m.timestamp)
                    .max()
                    .unwrap_or(Timestamp(0));
                let raw_tokens: usize = buf.iter().map(|m| estimate_tokens(&m.text)).sum();
                let joined: String = buf
                    .iter()
                    .map(|m| format!("{}: {}", m.speaker, truncate_chars(m.text.trim(), 120)))
                    .collect::<Vec<_>>()
                    .join(" | ");
                let summary = truncate_chars(&joined, 220);
                let message_ids = buf.iter().map(|m| m.id.clone()).collect();
                out.push(XMemoryEpisode {
                    id: ep_id,
                    session_id,
                    message_ids,
                    start_time,
                    end_time,
                    summary,
                    raw_tokens,
                });
                buf.clear();
            };

        for msg in messages {
            let m_terms: BTreeSet<String> = tokenize(&msg.text)
                .into_iter()
                .filter(|t| t.len() >= 3)
                .collect();
            let same_session = cur_msgs
                .last()
                .is_some_and(|prev| prev.session_id == msg.session_id);
            let continuity = if cur_terms.is_empty() || m_terms.is_empty() {
                1.0
            } else {
                let ov = cur_terms.intersection(&m_terms).count();
                ov as f64 / m_terms.len().min(cur_terms.len()).max(1) as f64
            };
            if !cur_msgs.is_empty()
                && (!same_session
                    || cur_msgs.len() >= cfg.max_messages_per_episode.max(1)
                    || continuity < cfg.episode_continuity_threshold)
            {
                flush_ep(&mut self.next_ep_seq, &mut cur_msgs, &mut new_episodes);
                cur_terms.clear();
            }
            cur_terms.extend(m_terms);
            cur_msgs.push(msg);
        }
        flush_ep(&mut self.next_ep_seq, &mut cur_msgs, &mut new_episodes);

        for ep in &new_episodes {
            self.episodes.insert(ep.id.clone(), ep.clone());
            episodes_created += 1;
        }

        // Level 2: Decouple each episode's messages into atomic semantic components, collapsing
        // near-duplicate conversational echoes while preserving distinguishing numeric/entity details!
        let mut components_created = 0_usize;
        let mut echoes_collapsed = 0_usize;
        let mut newly_added_cmp_ids = Vec::new();

        for ep in &new_episodes {
            for mid in &ep.message_ids {
                let Some(msg) = self.messages.get(mid).cloned() else {
                    continue;
                };
                for atom in split_atomic_statements(&msg.text) {
                    let norm_terms: BTreeSet<String> = tokenize(&atom)
                        .into_iter()
                        .filter(|t| t.len() >= 2)
                        .collect();
                    if norm_terms.len() < 2 {
                        continue;
                    }
                    let tris = char_trigram_weights(&atom);
                    let atom_nums = extract_numbers(&atom);

                    // Find best existing component via inverted term postings (O(1) amortized instead of O(N^2)!).
                    // Never collapse two facts with conflicting concrete numeric literals!
                    let mut cand_counts: BTreeMap<&str, usize> = BTreeMap::new();
                    let mut rare_terms: Vec<(&str, usize)> = norm_terms
                        .iter()
                        .filter_map(|t| {
                            let list = self.term_postings.get(t)?;
                            (list.len() <= 96).then_some((t.as_str(), list.len()))
                        })
                        .collect();
                    rare_terms.sort_by_key(|&(_, len)| len);
                    for (t, _) in rare_terms.into_iter().take(6) {
                        if let Some(list) = self.term_postings.get(t) {
                            for cid in list {
                                *cand_counts.entry(cid.as_str()).or_insert(0) += 1;
                            }
                        }
                    }
                    let mut top_cands: Vec<(&str, usize)> = cand_counts.into_iter().collect();
                    top_cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
                    top_cands.truncate(24);

                    let mut best_match: Option<(String, f64)> = None;
                    for (cid, _) in top_cands {
                        let Some(existing) = self.components.get(cid) else {
                            continue;
                        };
                        let ex_nums = extract_numbers(&existing.statement);
                        if !atom_nums.is_empty() && !ex_nums.is_empty() && atom_nums != ex_nums {
                            continue;
                        }
                        let tri_sim = sparse_cosine(&tris, &existing.trigrams);
                        let jaccard = jaccard_sets(&norm_terms, &existing.terms);
                        let sim = 0.60 * tri_sim + 0.40 * jaccard;
                        if sim >= cfg.echo_dedup_threshold
                            && best_match.as_ref().is_none_or(|(_, b)| sim > *b)
                        {
                            best_match = Some((cid.to_string(), sim));
                        }
                    }

                    if let Some((cid, _)) = best_match {
                        if let Some(cmp) = self.components.get_mut(&cid) {
                            cmp.echo_count += 1;
                            if !cmp.episode_ids.contains(&ep.id) {
                                cmp.episode_ids.push(ep.id.clone());
                            }
                            if !cmp.message_ids.contains(&msg.id) {
                                cmp.message_ids.push(msg.id.clone());
                            }
                            if let Some(nid) = msg.source_node_id
                                && !cmp.source_node_ids.contains(&nid)
                            {
                                cmp.source_node_ids.push(nid);
                            }
                            // Keep the most informative / latest phrasing when an update enriches detail.
                            if msg.timestamp >= cmp.latest_timestamp {
                                cmp.latest_timestamp = msg.timestamp;
                                if atom.len() > cmp.statement.len()
                                    && atom.len() <= cmp.statement.len() * 2
                                {
                                    cmp.statement = atom;
                                    cmp.tokens = estimate_tokens(&cmp.statement);
                                    cmp.terms.extend(norm_terms);
                                    cmp.trigrams = char_trigram_weights(&cmp.statement);
                                }
                            }
                        }
                        echoes_collapsed += 1;
                    } else {
                        let cid = format!("cmp_{}", self.next_cmp_seq);
                        self.next_cmp_seq += 1;
                        let tokens = estimate_tokens(&atom);
                        let cmp = XMemoryComponent {
                            id: cid.clone(),
                            statement: atom,
                            episode_ids: vec![ep.id.clone()],
                            message_ids: vec![msg.id.clone()],
                            source_node_ids: msg.source_node_id.into_iter().collect(),
                            echo_count: 1,
                            latest_timestamp: msg.timestamp,
                            terms: norm_terms,
                            trigrams: tris,
                            tokens,
                            theme_id: None,
                        };
                        for t in &cmp.terms {
                            let entry = self.term_postings.entry(t.clone()).or_default();
                            if entry.len() < 128 {
                                entry.push(cid.clone());
                            }
                        }
                        self.components.insert(cid.clone(), cmp);
                        newly_added_cmp_ids.push(cid);
                        components_created += 1;
                    }
                }
            }
        }

        // Initial greedy theme attachment via inverted theme-term index (O(1) amortized).
        let mut theme_term_idx: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (tid, thm) in &self.themes {
            for t in thm.terms.iter().take(12) {
                theme_term_idx
                    .entry(t.clone())
                    .or_default()
                    .push(tid.clone());
            }
        }
        for cid in newly_added_cmp_ids {
            if let Some(tid) = self.attach_component_to_best_theme(&cid, cfg, &theme_term_idx)
                && let Some(cmp) = self.components.get(&cid)
            {
                for t in cmp.terms.iter().take(8) {
                    let list = theme_term_idx.entry(t.clone()).or_default();
                    if list.len() < 64 && !list.contains(&tid) {
                        list.push(tid.clone());
                    }
                }
            }
        }

        // Level 3: Optimize Sparsity–Semantic Faithfulness objective via Split / Merge / Reassign!
        let rebalance = self.rebalance_sparsity_semantics(cfg);

        XMemoryIngestReport {
            messages_ingested: messages.len(),
            episodes_created,
            components_created,
            echoes_collapsed,
            rebalance,
        }
    }

    fn attach_component_to_best_theme(
        &mut self,
        cid: &str,
        cfg: &XMemoryConfig,
        theme_term_idx: &BTreeMap<String, Vec<String>>,
    ) -> Option<String> {
        let cmp = self.components.get(cid).cloned()?;
        let mut cand_tids: BTreeSet<&str> = BTreeSet::new();
        for t in &cmp.terms {
            if let Some(list) = theme_term_idx.get(t) {
                for tid in list.iter().take(16) {
                    cand_tids.insert(tid.as_str());
                }
            }
        }
        let mut best_theme: Option<(String, f64)> = None;
        for tid in cand_tids {
            let Some(thm) = self.themes.get(tid) else {
                continue;
            };
            let sim = sparse_cosine(&cmp.trigrams, &thm.centroid_trigrams);
            if sim >= cfg.min_theme_cohesion && best_theme.as_ref().is_none_or(|(_, b)| sim > *b) {
                best_theme = Some((tid.to_string(), sim));
            }
        }

        if let Some((tid, _)) = best_theme {
            if let Some(thm) = self.themes.get_mut(&tid)
                && !thm.component_ids.contains(&cmp.id)
            {
                thm.component_ids.push(cmp.id.clone());
            }
            if let Some(c) = self.components.get_mut(cid) {
                c.theme_id = Some(tid.clone());
            }
            self.refresh_theme_stats(&tid);
            Some(tid)
        } else {
            let tid = format!("thm_{}", self.next_thm_seq);
            self.next_thm_seq += 1;
            self.themes.insert(
                tid.clone(),
                XMemoryTheme {
                    id: tid.clone(),
                    label: String::new(),
                    summary: String::new(),
                    component_ids: vec![cmp.id.clone()],
                    centroid_trigrams: cmp.trigrams.clone(),
                    terms: cmp.terms.clone(),
                    cohesion: 1.0,
                },
            );
            if let Some(c) = self.components.get_mut(cid) {
                c.theme_id = Some(tid.clone());
            }
            self.refresh_theme_stats(&tid);
            Some(tid)
        }
    }

    /// Evaluates the `xMemory` **Sparsity–Semantic Faithfulness** objective:
    /// `J(T) = alpha * mean_intra_cohesion - beta * mean_inter_overlap - lambda * size_imbalance`.
    #[must_use]
    pub fn sparsity_semantics_objective(&self, cfg: &XMemoryConfig) -> f64 {
        if self.themes.is_empty() {
            return 0.0;
        }
        let themes: Vec<&XMemoryTheme> = self
            .themes
            .values()
            .filter(|t| !t.component_ids.is_empty())
            .collect();
        if themes.is_empty() {
            return 0.0;
        }

        let mean_cohesion = themes.iter().map(|t| t.cohesion).sum::<f64>() / themes.len() as f64;

        let mut overlap_sum = 0.0_f64;
        let mut overlap_pairs = 0_usize;
        let sample_t = themes.len().min(32);
        for i in 0..sample_t {
            for j in (i + 1)..sample_t {
                overlap_sum +=
                    sparse_cosine(&themes[i].centroid_trigrams, &themes[j].centroid_trigrams);
                overlap_pairs += 1;
            }
        }
        let mean_overlap = if overlap_pairs == 0 {
            0.0
        } else {
            overlap_sum / overlap_pairs as f64
        };

        let target = (cfg.max_theme_size as f64 * 0.6).max(2.0);
        let imbalance = themes
            .iter()
            .map(|t| {
                let sz = t.component_ids.len() as f64;
                if sz > cfg.max_theme_size as f64 {
                    (sz - cfg.max_theme_size as f64) / target
                } else if sz <= 1.0 && themes.len() > 2 {
                    0.25
                } else {
                    0.0
                }
            })
            .sum::<f64>()
            / themes.len() as f64;

        cfg.obj_alpha_cohesion * mean_cohesion
            - cfg.obj_beta_overlap * mean_overlap
            - cfg.obj_lambda_sparsity * imbalance
    }

    /// Retroactively restructures Level 3 themes via **Split** (oversized or low-cohesion themes),
    /// **Merge** (overlapping small themes), and **Component Reassignment** to improve the
    /// Sparsity–Semantic Faithfulness objective `J(T)`.
    pub fn rebalance_sparsity_semantics(&mut self, cfg: &XMemoryConfig) -> XMemoryRebalanceReport {
        let objective_before = self.sparsity_semantics_objective(cfg);
        let mut splits_performed = 0_usize;
        let mut merges_performed = 0_usize;
        let mut components_reassigned = 0_usize;

        // Pass 1: Split oversized (> max_theme_size) or heterogeneous (cohesion < min_theme_cohesion) themes.
        let split_candidates: Vec<String> = self
            .themes
            .values()
            .filter(|t| {
                t.component_ids.len() > cfg.max_theme_size
                    || (t.component_ids.len() >= 4 && t.cohesion < cfg.min_theme_cohesion)
            })
            .map(|t| t.id.clone())
            .collect();

        for tid in split_candidates {
            if self.try_split_theme(&tid) {
                splits_performed += 1;
            }
        }

        // Pass 2: Merge overly similar / redundant themes sharing at least one representative term
        // (O(T * k) inverted-index pair generation instead of O(T^2)!).
        let max_merges = self.themes.len().min(64);
        for _ in 0..max_merges {
            let mut by_term: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for (tid, thm) in &self.themes {
                if thm.component_ids.len() >= cfg.max_theme_size {
                    continue;
                }
                for t in thm.terms.iter().take(10) {
                    let list = by_term.entry(t.as_str()).or_default();
                    if list.len() < 16 {
                        list.push(tid.as_str());
                    }
                }
            }
            let mut best_pair: Option<(String, String, f64)> = None;
            let mut checked_pairs: BTreeSet<(&str, &str)> = BTreeSet::new();
            for group in by_term.values() {
                for i in 0..group.len() {
                    for j in (i + 1)..group.len() {
                        let (a_id, b_id) = if group[i] < group[j] {
                            (group[i], group[j])
                        } else {
                            (group[j], group[i])
                        };
                        if !checked_pairs.insert((a_id, b_id)) {
                            continue;
                        }
                        let (Some(a), Some(b)) = (self.themes.get(a_id), self.themes.get(b_id))
                        else {
                            continue;
                        };
                        if a.component_ids.len() + b.component_ids.len() > cfg.max_theme_size {
                            continue;
                        }
                        let sim = sparse_cosine(&a.centroid_trigrams, &b.centroid_trigrams);
                        if sim >= cfg.merge_similarity_threshold
                            && best_pair.as_ref().is_none_or(|(_, _, s)| sim > *s)
                        {
                            best_pair = Some((a_id.to_string(), b_id.to_string(), sim));
                        }
                    }
                }
            }
            if let Some((keep_id, drop_id, _)) = best_pair {
                if let Some(dropped) = self.themes.remove(&drop_id) {
                    for cid in dropped.component_ids {
                        if let Some(k) = self.themes.get_mut(&keep_id)
                            && !k.component_ids.contains(&cid)
                        {
                            k.component_ids.push(cid.clone());
                        }
                        if let Some(c) = self.components.get_mut(&cid) {
                            c.theme_id = Some(keep_id.clone());
                        }
                    }
                    self.refresh_theme_stats(&keep_id);
                    merges_performed += 1;
                }
            } else {
                break;
            }
        }

        // Pass 3: Retroactive component reassignment using inverted theme-term index (O(C * k)).
        let cmp_ids: Vec<String> = self.components.keys().cloned().collect();
        let mut theme_term_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (tid, thm) in &self.themes {
            for t in thm.terms.iter().take(12) {
                let list = theme_term_map.entry(t.clone()).or_default();
                if list.len() < 24 {
                    list.push(tid.clone());
                }
            }
        }
        let mut dirty_themes = BTreeSet::new();

        for cid in cmp_ids {
            let Some(cmp) = self.components.get(&cid).cloned() else {
                continue;
            };
            let current_tid = cmp.theme_id.clone();
            let cur_sim = current_tid
                .as_deref()
                .and_then(|tid| self.themes.get(tid))
                .map_or(0.0, |t| sparse_cosine(&cmp.trigrams, &t.centroid_trigrams));
            let mut cand_tids: BTreeSet<&str> = BTreeSet::new();
            for t in cmp.terms.iter().take(8) {
                if let Some(list) = theme_term_map.get(t) {
                    for tid in list {
                        cand_tids.insert(tid.as_str());
                    }
                }
            }
            let mut best_alt: Option<(String, f64)> = None;
            for tid in cand_tids {
                if current_tid.as_deref() == Some(tid) {
                    continue;
                }
                let Some(thm) = self.themes.get(tid) else {
                    continue;
                };
                let sim = sparse_cosine(&cmp.trigrams, &thm.centroid_trigrams);
                if sim > cur_sim + 0.08 && best_alt.as_ref().is_none_or(|(_, b)| sim > *b) {
                    best_alt = Some((tid.to_string(), sim));
                }
            }
            if let Some((new_tid, _)) = best_alt {
                if let Some(old_tid) = current_tid
                    && let Some(old_t) = self.themes.get_mut(&old_tid)
                {
                    old_t.component_ids.retain(|id| id != &cid);
                    dirty_themes.insert(old_tid);
                }
                if let Some(new_t) = self.themes.get_mut(&new_tid)
                    && !new_t.component_ids.contains(&cid)
                {
                    new_t.component_ids.push(cid.clone());
                    dirty_themes.insert(new_tid.clone());
                }
                if let Some(c) = self.components.get_mut(&cid) {
                    c.theme_id = Some(new_tid);
                }
                components_reassigned += 1;
            }
        }

        self.themes.retain(|_, t| !t.component_ids.is_empty());
        for tid in dirty_themes {
            if self.themes.contains_key(&tid) {
                self.refresh_theme_stats(&tid);
            }
        }

        let objective_after = self.sparsity_semantics_objective(cfg);
        XMemoryRebalanceReport {
            objective_before,
            objective_after,
            splits_performed,
            merges_performed,
            components_reassigned,
            final_theme_count: self.themes.len(),
        }
    }

    fn try_split_theme(&mut self, tid: &str) -> bool {
        let Some(thm) = self.themes.get(tid).cloned() else {
            return false;
        };
        if thm.component_ids.len() < 4 {
            return false;
        }
        // Deterministic farthest-pair seeding for 2-way semantic partitioning.
        let ids = &thm.component_ids;
        let mut seed_a = ids[0].clone();
        let mut seed_b = ids[1].clone();
        let mut min_sim = f64::MAX;
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                if let (Some(ca), Some(cb)) =
                    (self.components.get(&ids[i]), self.components.get(&ids[j]))
                {
                    let sim = sparse_cosine(&ca.trigrams, &cb.trigrams);
                    if sim < min_sim {
                        min_sim = sim;
                        seed_a.clone_from(&ids[i]);
                        seed_b.clone_from(&ids[j]);
                    }
                }
            }
        }
        let (Some(ca), Some(cb)) = (
            self.components.get(&seed_a).cloned(),
            self.components.get(&seed_b).cloned(),
        ) else {
            return false;
        };

        let mut group_a = Vec::new();
        let mut group_b = Vec::new();
        for cid in ids {
            if let Some(c) = self.components.get(cid) {
                let sa = sparse_cosine(&c.trigrams, &ca.trigrams);
                let sb = sparse_cosine(&c.trigrams, &cb.trigrams);
                if sa >= sb {
                    group_a.push(cid.clone());
                } else {
                    group_b.push(cid.clone());
                }
            }
        }
        if group_a.is_empty() || group_b.is_empty() {
            return false;
        }

        let new_tid = format!("thm_{}", self.next_thm_seq);
        self.next_thm_seq += 1;
        if let Some(orig) = self.themes.get_mut(tid) {
            orig.component_ids = group_a;
        }
        for cid in &group_b {
            if let Some(c) = self.components.get_mut(cid) {
                c.theme_id = Some(new_tid.clone());
            }
        }
        self.themes.insert(
            new_tid.clone(),
            XMemoryTheme {
                id: new_tid.clone(),
                label: String::new(),
                summary: String::new(),
                component_ids: group_b,
                centroid_trigrams: BTreeMap::new(),
                terms: BTreeSet::new(),
                cohesion: 1.0,
            },
        );
        self.refresh_theme_stats(tid);
        self.refresh_theme_stats(&new_tid);
        true
    }

    fn refresh_theme_stats(&mut self, tid: &str) {
        let Some(cids) = self.themes.get(tid).map(|t| t.component_ids.clone()) else {
            return;
        };
        let mut centroid: BTreeMap<u32, f64> = BTreeMap::new();
        let mut terms: BTreeSet<String> = BTreeSet::new();
        let mut term_freq: BTreeMap<String, usize> = BTreeMap::new();
        let mut snippets: Vec<String> = Vec::new();
        let mut cmps: Vec<&XMemoryComponent> = Vec::new();

        for cid in &cids {
            if let Some(c) = self.components.get(cid) {
                cmps.push(c);
                for (&tri, &w) in &c.trigrams {
                    *centroid.entry(tri).or_insert(0.0) += w;
                }
                for t in &c.terms {
                    terms.insert(t.clone());
                    if t.len() >= 3 {
                        *term_freq.entry(t.clone()).or_insert(0) += 1;
                    }
                }
                if snippets.len() < 3 {
                    snippets.push(truncate_chars(&c.statement, 90));
                }
            }
        }

        let norm = centroid.values().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for v in centroid.values_mut() {
                *v /= norm;
            }
        }

        let cohesion = if cmps.len() <= 1 {
            1.0
        } else {
            // O(|C|) average cosine to normalized theme centroid (fast linear cohesion proxy).
            cmps.iter()
                .map(|c| sparse_cosine(&c.trigrams, &centroid))
                .sum::<f64>()
                / cmps.len() as f64
        };

        let mut top_terms: Vec<(usize, String)> =
            term_freq.into_iter().map(|(t, c)| (c, t)).collect();
        top_terms.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let label = top_terms
            .into_iter()
            .take(3)
            .map(|(_, t)| t)
            .collect::<Vec<_>>()
            .join(" / ");
        let summary = snippets.join(" ; ");

        if let Some(thm) = self.themes.get_mut(tid) {
            thm.centroid_trigrams = centroid;
            thm.terms = terms;
            thm.cohesion = cohesion;
            thm.label = if label.is_empty() {
                tid.to_string()
            } else {
                label
            };
            thm.summary = summary;
        }
    }

    /// Runs `xMemory`'s **Top-Down Uncertainty-Gated Retrieval**:
    /// - **Stage 1:** Scores Level 3 Themes and selects a diverse MMR backbone of Level 2 Atomic
    ///   Components (never wasting budget on echoing duplicates!).
    /// - **Stage 2:** Estimates explicit Reader Uncertainty `U(q, B)` (query-slot gaps + specificity
    ///   entropy + optional `Julia-1` `/v1/systemone` evidence-sufficiency check).
    /// - **Stage 3:** **ONLY** drills down to Level 1 Episodes -> Level 0 Raw Messages when
    ///   `U(q, B) > uncertainty_expand_threshold` AND expanding a specific raw turn measurably
    ///   reduces uncertainty (`delta_U >= min_uncertainty_reduction`).
    #[must_use]
    pub fn retrieve_top_down(
        &self,
        query: &str,
        cfg: &XMemoryRetrieveConfig,
        julia: Option<&JuliaClient>,
    ) -> XMemoryRetrieveResult {
        let q_toks: BTreeSet<String> = tokenize(query)
            .into_iter()
            .filter(|t| t.len() >= 2)
            .collect();
        let q_tris = char_trigram_weights(query);
        if q_toks.is_empty() || self.components.is_empty() {
            return XMemoryRetrieveResult {
                selected_themes: Vec::new(),
                selected_components: Vec::new(),
                expanded_episodes: Vec::new(),
                expanded_messages: Vec::new(),
                uncertainty_before_expansion: 1.0,
                uncertainty_after_expansion: 1.0,
                triggered_expansion: false,
                tokens_used: 0,
                flat_raw_tokens_estimate: 0,
                token_savings_ratio: 0.0,
                uncertainty_source: "deterministic".to_string(),
                rendered: String::new(),
            };
        }

        // Compute corpus IDF over Level 2 components for crisp slot importance.
        let idf = compute_component_idf(&self.components);

        // Stage 1A: Top-down Level 3 Theme selection.
        let mut theme_scores: Vec<(String, f64)> = self
            .themes
            .values()
            .filter_map(|t| {
                let lex = idf_coverage(&q_toks, &t.terms, &idf);
                let tri = sparse_cosine(&q_tris, &t.centroid_trigrams);
                let s = 0.65 * lex + 0.35 * tri;
                (s > 0.05).then(|| (t.id.clone(), s))
            })
            .collect();
        theme_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        theme_scores.truncate(cfg.max_themes.max(1));
        let selected_themes: Vec<String> = theme_scores.iter().map(|(id, _)| id.clone()).collect();

        // Candidate Level 2 components drawn from activated themes (falling back globally if sparse).
        let mut cand_ids: BTreeSet<String> = BTreeSet::new();
        for tid in &selected_themes {
            if let Some(t) = self.themes.get(tid) {
                cand_ids.extend(t.component_ids.iter().cloned());
            }
        }
        if cand_ids.len() < cfg.max_components {
            for cid in self.components.keys() {
                cand_ids.insert(cid.clone());
            }
        }

        // Stage 1B: MMR diverse complementary component selection (penalizes echoes!).
        let mut base_scores: Vec<(String, f64)> = cand_ids
            .into_iter()
            .filter_map(|cid| {
                let c = self.components.get(&cid)?;
                let lex = idf_coverage(&q_toks, &c.terms, &idf);
                let tri = sparse_cosine(&q_tris, &c.trigrams);
                let s = 0.70 * lex + 0.30 * tri;
                (s > 0.05).then_some((cid, s))
            })
            .collect();
        base_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut selected_components: Vec<String> = Vec::new();
        let mut used_tokens = 0_usize;
        let backbone_budget = (cfg.token_budget as f64 * 0.65) as usize;

        while selected_components.len() < cfg.max_components.max(1) && !base_scores.is_empty() {
            let mut best_pos = None;
            let mut best_mmr = f64::NEG_INFINITY;
            for (idx, (cid, rel)) in base_scores.iter().enumerate() {
                let Some(c) = self.components.get(cid) else {
                    continue;
                };
                if !selected_components.is_empty() && used_tokens + c.tokens > backbone_budget {
                    continue;
                }
                let max_red = selected_components
                    .iter()
                    .filter_map(|sid| self.components.get(sid))
                    .map(|sc| sparse_cosine(&c.trigrams, &sc.trigrams))
                    .fold(0.0_f64, f64::max);
                let mmr = cfg.mmr_lambda * *rel - (1.0 - cfg.mmr_lambda) * max_red;
                if mmr > best_mmr {
                    best_mmr = mmr;
                    best_pos = Some(idx);
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            let (cid, _) = base_scores.remove(pos);
            if let Some(c) = self.components.get(&cid) {
                used_tokens += c.tokens;
                selected_components.push(cid);
            }
        }

        // Compute flat raw baseline token estimate (what flat top-k RAG would dump for all echoing turns
        // referenced by the selected components).
        let mut all_ref_msgs = BTreeSet::new();
        for cid in &selected_components {
            if let Some(c) = self.components.get(cid) {
                all_ref_msgs.extend(c.message_ids.iter().cloned());
            }
        }
        let flat_raw_tokens_estimate: usize = all_ref_msgs
            .iter()
            .filter_map(|mid| self.messages.get(mid))
            .map(|m| estimate_tokens(&m.text))
            .sum();

        // Stage 2: Estimate Reader Uncertainty U(q, B) on the semantic backbone.
        let backbone_texts: Vec<String> = selected_components
            .iter()
            .filter_map(|cid| self.components.get(cid).map(|c| c.statement.clone()))
            .collect();
        let (u_before, uncertainty_source) =
            estimate_reader_uncertainty(query, &q_toks, &backbone_texts, &idf, julia);

        // Stage 3: Uncertainty-Gated Adaptive Drill-Down (Episodes -> Raw Messages ONLY if delta_U >= eps).
        let mut expanded_episodes: Vec<String> = Vec::new();
        let mut expanded_messages: Vec<String> = Vec::new();
        let mut current_texts = backbone_texts;
        let mut current_u = u_before;
        let mut triggered_expansion = false;

        if current_u > cfg.uncertainty_expand_threshold {
            triggered_expansion = true;
            // Collect candidate raw messages referenced by selected components, scored by how much
            // NEW uncovered query information they contribute!
            let mut msg_candidates: Vec<(String, String, f64)> = Vec::new();
            let mut seen_mids = BTreeSet::new();
            for cid in &selected_components {
                let Some(c) = self.components.get(cid) else {
                    continue;
                };
                for mid in &c.message_ids {
                    if !seen_mids.insert(mid.clone()) {
                        continue;
                    }
                    let Some(m) = self.messages.get(mid) else {
                        continue;
                    };
                    let mut trial = current_texts.clone();
                    trial.push(m.text.clone());
                    let (u_trial, _) =
                        estimate_reader_uncertainty(query, &q_toks, &trial, &idf, None);
                    let gain = (current_u - u_trial).max(0.0);
                    if gain >= cfg.min_uncertainty_reduction {
                        let ep_id = c.episode_ids.first().cloned().unwrap_or_default();
                        msg_candidates.push((mid.clone(), ep_id, gain));
                    }
                }
            }
            msg_candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

            for (mid, ep_id, _) in msg_candidates {
                if current_u <= cfg.uncertainty_expand_threshold {
                    break;
                }
                let Some(m) = self.messages.get(&mid) else {
                    continue;
                };
                let m_toks = estimate_tokens(&m.text);
                if used_tokens + m_toks > cfg.token_budget {
                    continue;
                }
                let mut trial = current_texts.clone();
                trial.push(m.text.clone());
                let (u_trial, _) = estimate_reader_uncertainty(query, &q_toks, &trial, &idf, julia);
                if current_u - u_trial >= cfg.min_uncertainty_reduction {
                    current_texts = trial;
                    current_u = u_trial;
                    used_tokens += m_toks;
                    expanded_messages.push(mid);
                    if !ep_id.is_empty() && !expanded_episodes.contains(&ep_id) {
                        expanded_episodes.push(ep_id);
                    }
                }
            }
        }

        // Render compact top-down Markdown context.
        let mut rendered = format!(
            "# xMemory Top-Down Context (U={u_before:.2} -> {current_u:.2}, expanded={triggered_expansion})\n\n"
        );
        if !selected_themes.is_empty() {
            rendered.push_str("## Active Themes\n");
            for tid in &selected_themes {
                if let Some(t) = self.themes.get(tid) {
                    let _ = writeln!(
                        rendered,
                        "- **{}** (`{}` | {} components, cohesion={:.2}): {}",
                        t.label,
                        t.id,
                        t.component_ids.len(),
                        t.cohesion,
                        truncate_chars(&t.summary, 140)
                    );
                }
            }
            rendered.push('\n');
        }
        rendered.push_str("## Atomic Memory Backbone\n");
        for cid in &selected_components {
            if let Some(c) = self.components.get(cid) {
                let _ = writeln!(
                    rendered,
                    "- [{}] (echoes={}, t={}) {}",
                    c.id,
                    c.echo_count,
                    c.latest_timestamp.raw(),
                    c.statement
                );
            }
        }
        if !expanded_messages.is_empty() {
            rendered.push_str("\n## Uncertainty-Gated Raw Drill-Down\n");
            for mid in &expanded_messages {
                if let Some(m) = self.messages.get(mid) {
                    let _ = writeln!(
                        rendered,
                        "- [{} | {} @ t={}] {}",
                        m.id,
                        m.speaker,
                        m.timestamp.raw(),
                        m.text
                    );
                }
            }
        }

        let actual_used = estimate_tokens(&rendered);
        let token_savings_ratio = if flat_raw_tokens_estimate == 0 {
            0.0
        } else {
            (1.0 - (used_tokens as f64 / flat_raw_tokens_estimate as f64)).clamp(0.0, 1.0)
        };

        XMemoryRetrieveResult {
            selected_themes,
            selected_components,
            expanded_episodes,
            expanded_messages,
            uncertainty_before_expansion: u_before,
            uncertainty_after_expansion: current_u,
            triggered_expansion,
            tokens_used: actual_used,
            flat_raw_tokens_estimate,
            token_savings_ratio,
            uncertainty_source,
            rendered,
        }
    }
}

// ---------------------------------------------------------------------------
// Internal algorithmic helpers (pure std, zero domain hardcoding)
// ---------------------------------------------------------------------------

fn estimate_reader_uncertainty(
    query: &str,
    q_toks: &BTreeSet<String>,
    evidence_texts: &[String],
    idf: &BTreeMap<String, f64>,
    julia: Option<&JuliaClient>,
) -> (f64, String) {
    if evidence_texts.is_empty() {
        return (1.0, "deterministic".to_string());
    }
    let joined = evidence_texts.join(" ");
    let ev_toks: BTreeSet<String> = tokenize(&joined).into_iter().collect();
    let slot_cov = idf_coverage(q_toks, &ev_toks, idf);

    // Specificity check: if query asks for concrete detail ("exact", "quote", "error code",
    // "command", "version", "port", "date", "when", "how many") check whether numeric / code /
    // quoted specifics are present in the evidence!
    let q_lower = query.to_ascii_lowercase();
    let asks_concrete = [
        "exact",
        "code",
        "number",
        "port",
        "command",
        "quote",
        "verbatim",
        "how many",
        "what time",
        "error",
        "flag",
    ]
    .iter()
    .any(|cue| q_lower.contains(cue));
    let has_specific = !extract_numbers(&joined).is_empty()
        || joined.contains('`')
        || joined.contains("--")
        || joined.contains(':');
    let specificity_gap = if asks_concrete && !has_specific {
        0.38
    } else {
        0.0
    };

    let det_u = (1.0 - slot_cov + specificity_gap).clamp(0.0, 1.0);

    if let Some(client) = julia {
        let compact = truncate_chars(&joined, 420);
        if let Ok((sufficient, conf)) = client.verify_evidence_sufficiency(query, &compact) {
            let julia_u = if sufficient {
                (1.0 - conf).clamp(0.0, 0.35)
            } else {
                conf.clamp(0.55, 1.0)
            };
            let fused = (0.55 * det_u + 0.45 * julia_u).clamp(0.0, 1.0);
            return (fused, "julia_systemone".to_string());
        }
    }

    (det_u, "deterministic".to_string())
}

fn split_atomic_statements(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?' | '\n') && cur.trim().len() >= 10 {
            out.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if cur.trim().len() >= 6 {
        out.push(cur.trim().to_string());
    }
    if out.is_empty() && !text.trim().is_empty() {
        out.push(text.trim().to_string());
    }
    out
}

fn compute_component_idf(components: &BTreeMap<String, XMemoryComponent>) -> BTreeMap<String, f64> {
    let mut df: BTreeMap<String, usize> = BTreeMap::new();
    let n = components.len().max(1) as f64;
    for c in components.values() {
        for t in &c.terms {
            *df.entry(t.clone()).or_insert(0) += 1;
        }
    }
    df.into_iter()
        .map(|(k, d)| (k, ((n + 1.0) / (d as f64 + 1.0)).ln() + 1.0))
        .collect()
}

fn idf_coverage(
    q_toks: &BTreeSet<String>,
    doc_toks: &BTreeSet<String>,
    idf: &BTreeMap<String, f64>,
) -> f64 {
    if q_toks.is_empty() {
        return 0.0;
    }
    let mut tot = 0.0_f64;
    let mut hit = 0.0_f64;
    for t in q_toks {
        let w = idf.get(t).copied().unwrap_or(1.5);
        tot += w;
        if doc_toks.contains(t) {
            hit += w;
        }
    }
    if tot <= 1e-12 {
        0.0
    } else {
        (hit / tot).clamp(0.0, 1.0)
    }
}

fn jaccard_sets(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    let inter = a.intersection(b).count();
    let uni = a.union(b).count();
    if uni == 0 {
        0.0
    } else {
        inter as f64 / uni as f64
    }
}

fn extract_numbers(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
        let trimmed = tok.trim_matches('.');
        if !trimmed.is_empty() && trimmed.chars().any(|c| c.is_ascii_digit()) {
            out.insert(trimmed.to_ascii_lowercase());
        }
    }
    out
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

    #[test]
    fn xmemory_decouples_echoes_rebalances_themes_and_gates_raw_expansion_by_uncertainty() {
        let mut hm = XMemoryHierarchy::new();
        let cfg = XMemoryConfig {
            max_theme_size: 4,
            ..XMemoryConfig::default()
        };

        // Repetitive multi-session stream: 5 near-duplicate echoes of the Rust toolchain rule +
        // 1 specific detail buried in a raw message about an exact CLI flag!
        let messages = vec![
            XMemoryMessage {
                id: "m1".into(),
                session_id: "s1".into(),
                speaker: "user".into(),
                text: "Always use forge instead of cargo for building this Rust repository.".into(),
                timestamp: Timestamp(10),
                source_node_id: None,
            },
            XMemoryMessage {
                id: "m2".into(),
                session_id: "s2".into(),
                speaker: "user".into(),
                text: "Reminder: always use forge instead of cargo when building this Rust repository.".into(),
                timestamp: Timestamp(20),
                source_node_id: None,
            },
            XMemoryMessage {
                id: "m3".into(),
                session_id: "s3".into(),
                speaker: "user".into(),
                text: "Please always use forge instead of cargo for building this Rust repository.".into(),
                timestamp: Timestamp(30),
                source_node_id: None,
            },
            XMemoryMessage {
                id: "m4".into(),
                session_id: "s4".into(),
                speaker: "user".into(),
                text: "Remember to always use forge instead of cargo for building this Rust repository. When releasing run `forge clippy --all-targets -- -D warnings` with exit code 0.".into(),
                timestamp: Timestamp(40),
                source_node_id: None,
            },
            XMemoryMessage {
                id: "m5".into(),
                session_id: "s5".into(),
                speaker: "user".into(),
                text: "PostgreSQL production cluster runs in eu-west with max_connections set to 200.".into(),
                timestamp: Timestamp(50),
                source_node_id: None,
            },
            XMemoryMessage {
                id: "m6".into(),
                session_id: "s5".into(),
                speaker: "user".into(),
                text: "PostgreSQL backups rotate nightly at 02:00 UTC to encrypted object storage.".into(),
                timestamp: Timestamp(60),
                source_node_id: None,
            },
        ];

        let rep = hm.ingest_messages(&messages, &cfg);
        assert!(
            rep.echoes_collapsed >= 3,
            "expected >=3 echoes collapsed, got {}",
            rep.echoes_collapsed
        );
        assert!(
            hm.themes.len() >= 2,
            "expected distinct Rust vs PostgreSQL themes"
        );

        // Query 1: Backbone already resolves it cleanly -> NO raw drill-down needed!
        let r_easy = hm.retrieve_top_down(
            "Should we use forge or cargo for building this Rust repository?",
            &XMemoryRetrieveConfig::default(),
            None,
        );
        assert_ne!(r_easy.selected_components.len(), 0);
        assert!(
            !r_easy.triggered_expansion || r_easy.expanded_messages.is_empty(),
            "easy query should stop at semantic backbone: U={:.2}",
            r_easy.uncertainty_before_expansion
        );
        assert!(r_easy.rendered.contains("forge"));

        // Query 2: Explicit concrete command/flag detail -> uncertainty triggers drill-down if needed!
        let r_detail = hm.retrieve_top_down(
            "What exact command and flag checks warnings with exit code 0?",
            &XMemoryRetrieveConfig {
                uncertainty_expand_threshold: 0.15,
                ..XMemoryRetrieveConfig::default()
            },
            None,
        );
        assert!(r_detail.rendered.contains("clippy"));
        assert!(r_detail.uncertainty_after_expansion <= r_detail.uncertainty_before_expansion);
    }
}
