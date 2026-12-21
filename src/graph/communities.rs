//! Attributed Hierarchical Community Detection & Zero-LLM Extractive Reports
//! (`ArchRAG` AAAI 2026 + `LazyGraphRAG` + `E²GraphRAG`, pure `std` Rust).
//!
//! Replaces flat topology-only label propagation with a deterministic two-level
//! **Attributed Modularity Hierarchy** (`Level 0` fine clusters -> `Level 1` macro themes):
//! - Scores candidate community moves using **topology modularity + semantic attribute
//!   affinity** (tags + top-IDF vocabulary), preventing unrelated domains bridged by a
//!   generic hub from collapsing into one giant cluster.
//! - Synthesizes **zero-LLM extractive `CommunityReport`s** (key entities, active high-belief
//!   claims, risks/pitfalls, distinctive IDF keywords, representative excerpts) at negligible
//!   indexing cost — directly powering Global Search and DRIFT priming!

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{EdgeKind, NodeId, NodeKind, NodeStatus, Timestamp};
use crate::retrieval::tokenizer::for_each_token;

/// Configuration for [`build_attributed_community_hierarchy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommunityConfig {
    /// Minimum active members required for a fine (`level=0`) community report (default `2`).
    pub min_community_size: usize,
    /// Maximum modularity-refinement passes at Level 0 (default `8`).
    pub max_iterations: usize,
    /// Weight `[0.0, 1.0]` balancing topology vs attribute similarity (default `0.62` topology).
    pub topology_weight: f64,
    /// Resolution parameter $\gamma$ in modularity gain (higher = finer communities, default `1.15`).
    pub resolution: f64,
    /// Minimum cross-community coupling needed to merge fine clusters into a Level-1 macro theme (default `0.14`).
    pub macro_merge_threshold: f64,
}

impl Default for CommunityConfig {
    fn default() -> Self {
        Self {
            min_community_size: 2,
            max_iterations: 8,
            topology_weight: 0.62,
            resolution: 1.15,
            macro_merge_threshold: 0.14,
        }
    }
}

/// Zero-LLM extractive report summarizing one attributed community at `level` (`0` = fine, `1` = macro).
#[derive(Debug, Clone, PartialEq)]
pub struct CommunityReport {
    /// Deterministic community ID (`1..` for Level 0, `10_000..` for Level 1).
    pub id: u64,
    /// Hierarchy level (`0` = fine cluster, `1` = macro super-community).
    pub level: u8,
    /// Parent macro community ID (for `level == 0` clusters).
    pub parent_id: Option<u64>,
    /// Child fine community IDs (for `level == 1` macro clusters).
    pub child_ids: Vec<u64>,
    /// Auto-synthesized descriptive title from top-IDF entities & tags.
    pub title: String,
    /// Sorted member node IDs belonging to this community.
    pub member_ids: Vec<NodeId>,
    /// Central anchor entities/pages `(NodeId, title)` sorted by internal degree & importance.
    pub key_entities: Vec<(NodeId, String)>,
    /// High-belief active `Fact` statements inside the community.
    pub key_claims: Vec<String>,
    /// Extracted risk, pitfall, incident, drift, or failure warnings inside the community.
    pub key_risks: Vec<String>,
    /// Top distinctive corpus-IDF keywords for fast Global & DRIFT search scoring.
    pub top_keywords: Vec<String>,
    /// Extractive zero-LLM summary combining key entities, claims, risks, and representative text.
    pub summary: String,
    /// Structural cohesion ratio in `[0.0, 1.0]`.
    pub cohesion: f64,
}

/// Diagnostic result from top-down **Dynamic Community Selection** (`Microsoft GraphRAG`)
/// & `LazyGraphRAG` relevance-budgeted iterative deepening over the community hierarchy.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DynamicCommunitySelection {
    /// Selected `(community_id, score)` pairs ordered by relevance/MMR diversity.
    pub selected: Vec<(u64, f64)>,
    /// Total community reports evaluated within `relevance_budget_q`.
    pub communities_evaluated: usize,
    /// Number of child sub-communities pruned top-down without evaluation.
    pub communities_pruned: usize,
    /// Number of parent macro-communities expanded into their child sub-communities.
    pub communities_expanded: usize,
}

/// Diagnostic report from [`CommunityHierarchy::apply_incremental_delta`] (`graphrag-rs`
/// `delta_computation`-inspired incremental Louvain/Leiden community patching).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommunityDeltaReport {
    /// Newly added visible active nodes assigned via local modularity delta.
    pub nodes_added: usize,
    /// Removed, archived, or expired nodes pruned from communities.
    pub nodes_removed: usize,
    /// Number of Level-0 / Level-1 community reports patched incrementally.
    pub communities_patched: usize,
    /// Whether cumulative drift exceeded the threshold (`> 15%`) and triggered a full rebuild.
    pub full_rebuild: bool,
}

/// Two-level attributed community hierarchy ready for Global Search & DRIFT priming.
#[derive(Debug, Clone, Default)]
pub struct CommunityHierarchy {
    /// All generated reports indexed by community ID (`level 0` and `level 1`).
    pub reports: BTreeMap<u64, CommunityReport>,
    /// Fine-level (`level 0`) community assignment for every active node.
    pub node_to_community: BTreeMap<NodeId, u64>,
    /// Store revision at which this hierarchy was computed.
    pub revision: u64,
    /// Cumulative node mutations patched incrementally since the last full Louvain rebuild.
    pub delta_mutations: usize,
}

impl CommunityHierarchy {
    /// Returns all reports at a given hierarchy level (`0` = fine, `1` = macro), sorted by size desc.
    #[must_use]
    pub fn reports_at_level(&self, level: u8) -> Vec<&CommunityReport> {
        let mut out: Vec<&CommunityReport> =
            self.reports.values().filter(|r| r.level == level).collect();
        out.sort_by(|a, b| {
            b.member_ids
                .len()
                .cmp(&a.member_ids.len())
                .then_with(|| a.id.cmp(&b.id))
        });
        out
    }

    /// Computes the normalized Shannon dispersion entropy `H_norm in [0.0, 1.0]` of `q_toks`
    /// across Level-0 communities alongside the count of communities with positive overlap.
    ///
    /// High dispersion entropy (`>= 0.72` across `>= 3` communities) mathematically identifies a
    /// broad cross-domain query purely from graph topology & vocabulary distribution without any
    /// hardcoded English cue phrases.
    #[must_use]
    pub fn query_dispersion_entropy(&self, q_toks: &BTreeSet<String>) -> (f64, usize) {
        if q_toks.is_empty() {
            return (0.0, 0);
        }
        let l0 = self.reports_at_level(0);
        if l0.len() < 2 {
            return (0.0, usize::from(!l0.is_empty()));
        }
        let mut weights: Vec<f64> = Vec::with_capacity(l0.len());
        for rep in &l0 {
            let mut hits = 0_usize;
            for kw in &rep.top_keywords {
                if q_toks.contains(kw) {
                    hits += 2;
                }
            }
            for (_, name) in &rep.key_entities {
                for_each_token(name, |t| {
                    if q_toks.contains(t) {
                        hits += 1;
                    }
                });
            }
            if hits > 0 {
                weights.push(hits as f64);
            }
        }
        let matched = weights.len();
        if matched < 2 {
            return (0.0, matched);
        }
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return (0.0, 0);
        }
        let mut entropy = 0.0_f64;
        for w in weights {
            let p = w / total;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
        let max_entropy = (matched as f64).ln().max(1e-9);
        ((entropy / max_entropy).clamp(0.0, 1.0), matched)
    }

    /// Unified token + Shannon-dispersion analyzer shared by `rank_for_query` and
    /// `select_communities_dynamic` (eliminates duplicated hardcoded substring checks).
    fn analyze_query_profile(&self, query: &str) -> (BTreeSet<String>, bool, bool, f64) {
        const RISK_STEMS: &[&str] = &[
            "risk", "pitfall", "incident", "failure", "fail", "bug", "vuln", "drift", "problem",
            "outage", "deadlock", "conflict",
        ];
        const MACRO_WORDS: &[&str] = &[
            "theme",
            "themes",
            "overview",
            "across",
            "overall",
            "summarize",
            "summary",
            "architecture",
            "primary",
            "major",
            "domains",
            "corpus",
        ];

        let mut q_toks: BTreeSet<String> = BTreeSet::new();
        for_each_token(query, |t| {
            q_toks.insert(t.to_string());
        });
        let raw_words: BTreeSet<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_ascii_lowercase)
            .collect();

        let wants_risks = raw_words
            .iter()
            .any(|w| RISK_STEMS.iter().any(|stem| w.starts_with(stem)));

        let (dispersion_entropy, matched_comms) = self.query_dispersion_entropy(&q_toks);
        let lexical_macro = raw_words.iter().any(|w| MACRO_WORDS.contains(&w.as_str()))
            || (raw_words.contains("all")
                && (raw_words.contains("domains")
                    || raw_words.contains("modules")
                    || raw_words.contains("across")
                    || raw_words.contains("risks")
                    || raw_words.contains("themes")));
        // Information-theoretic macro detection: broad overlap across >= 3 communities with
        // high Shannon dispersion entropy triggers macro breadth automatically!
        let structural_macro = matched_comms >= 3 && dispersion_entropy >= 0.78;
        let wants_macro_overview = lexical_macro || structural_macro;

        (
            q_toks,
            wants_risks,
            wants_macro_overview,
            dispersion_entropy,
        )
    }

    /// Ranks communities against `query` using IDF-weighted keyword, entity, claim & risk matching.
    ///
    /// Combines lexical grounding with normalized cross-community Shannon dispersion entropy and
    /// graph-structural risk coverage so Global Search surfaces diverse corpus-wide themes
    /// rather than collapsing onto one narrow cluster.
    #[must_use]
    pub fn rank_for_query(
        &self,
        query: &str,
        level: Option<u8>,
        top_k: usize,
    ) -> Vec<(&CommunityReport, f64)> {
        let (q_toks, wants_risks, wants_macro_overview, _dispersion) =
            self.analyze_query_profile(query);

        let pool: Vec<&CommunityReport> = self
            .reports
            .values()
            .filter(|r| level.is_none_or(|lv| r.level == lv))
            .collect();
        if pool.is_empty() || top_k == 0 {
            return Vec::new();
        }

        let mut scored: Vec<(&CommunityReport, f64)> = Vec::with_capacity(pool.len());
        let max_size = pool.iter().map(|r| r.member_ids.len()).max().unwrap_or(1) as f64;

        for rep in pool {
            let mut text_toks: BTreeSet<String> = BTreeSet::new();
            for kw in &rep.top_keywords {
                text_toks.insert(kw.clone());
            }
            for_each_token(&rep.title, |t| {
                text_toks.insert(t.to_string());
            });
            for (_, name) in &rep.key_entities {
                for_each_token(name, |t| {
                    text_toks.insert(t.to_string());
                });
            }
            for c in &rep.key_claims {
                for_each_token(c, |t| {
                    text_toks.insert(t.to_string());
                });
            }
            for rk in &rep.key_risks {
                for_each_token(rk, |t| {
                    text_toks.insert(t.to_string());
                });
            }
            for_each_token(&rep.summary, |t| {
                text_toks.insert(t.to_string());
            });

            let overlap = if q_toks.is_empty() {
                0.0
            } else {
                q_toks.intersection(&text_toks).count() as f64 / q_toks.len() as f64
            };
            let kw_hits = rep
                .top_keywords
                .iter()
                .filter(|k| q_toks.contains(*k))
                .count() as f64;
            let kw_bonus = (kw_hits / 4.0).min(0.6);
            let size_prior =
                ((rep.member_ids.len() as f64).ln_1p() / max_size.ln_1p().max(1.0)).clamp(0.0, 1.0);
            let risk_bonus = if wants_risks && !rep.key_risks.is_empty() {
                0.35 + (rep.key_risks.len() as f64 * 0.08).min(0.25)
            } else {
                0.0
            };
            let macro_bonus = if wants_macro_overview {
                0.28 * size_prior + 0.12 * rep.cohesion
            } else {
                0.06 * size_prior
            };

            let grounded = overlap > 0.0
                || kw_hits > 0.0
                || wants_macro_overview
                || (wants_risks && !rep.key_risks.is_empty());
            if !grounded {
                continue;
            }
            let score = overlap * 1.4 + kw_bonus + risk_bonus + macro_bonus;
            if score > 0.02 || wants_macro_overview {
                scored.push((rep, score));
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));

        // MMR diversity selection for Global / Macro queries: prevents one large multi-cluster
        // domain from hogging all `top_k` slots at the expense of distinct corpus-wide themes!
        if wants_macro_overview || wants_risks {
            let mut chosen: Vec<(&CommunityReport, f64)> = Vec::with_capacity(top_k);
            let mut chosen_kws: Vec<BTreeSet<&str>> = Vec::with_capacity(top_k);
            let mut remaining = scored;
            while chosen.len() < top_k && !remaining.is_empty() {
                let mut best_idx = 0_usize;
                let mut best_mmr = f64::NEG_INFINITY;
                for (i, &(rep, base_s)) in remaining.iter().enumerate() {
                    let kset: BTreeSet<&str> =
                        rep.top_keywords.iter().map(String::as_str).collect();
                    let max_sim = chosen_kws
                        .iter()
                        .map(|prev| {
                            let inter = prev.intersection(&kset).count();
                            let union = prev.union(&kset).count().max(1);
                            inter as f64 / union as f64
                        })
                        .fold(0.0_f64, f64::max);
                    let mmr = base_s * (1.0 - 0.72 * max_sim);
                    if mmr > best_mmr + 1e-12 {
                        best_mmr = mmr;
                        best_idx = i;
                    }
                }
                let (rep, base_s) = remaining.remove(best_idx);
                chosen_kws.push(rep.top_keywords.iter().map(String::as_str).collect());
                chosen.push((rep, base_s));
            }
            return chosen;
        }

        scored.truncate(top_k);
        scored
    }

    /// Top-down **Dynamic Community Selection** (`Microsoft GraphRAG`, `-77%` Global Search cost)
    /// paired with `LazyGraphRAG` relevance-budgeted iterative deepening (`relevance_budget_q`).
    ///
    /// Starts at macro (`Level 1`) super-communities: branches scoring below threshold on targeted
    /// queries are pruned along with all their Level-0 children (`communities_pruned`), while
    /// surviving macro branches expand best-first into child communities within `relevance_budget_q`.
    #[must_use]
    pub fn select_communities_dynamic(
        &self,
        query: &str,
        top_k: usize,
        relevance_budget_q: usize,
    ) -> DynamicCommunitySelection {
        if self.reports.is_empty() || top_k == 0 || relevance_budget_q == 0 {
            return DynamicCommunitySelection::default();
        }
        let (q_toks, wants_risks, wants_macro_overview, _dispersion) =
            self.analyze_query_profile(query);

        let max_size = self
            .reports
            .values()
            .map(|r| r.member_ids.len())
            .max()
            .unwrap_or(1) as f64;

        let score_rep = |rep: &CommunityReport| -> Option<f64> {
            let mut text_toks: BTreeSet<String> = BTreeSet::new();
            for kw in &rep.top_keywords {
                text_toks.insert(kw.clone());
            }
            for_each_token(&rep.title, |t| {
                text_toks.insert(t.to_string());
            });
            for (_, name) in &rep.key_entities {
                for_each_token(name, |t| {
                    text_toks.insert(t.to_string());
                });
            }
            for c in &rep.key_claims {
                for_each_token(c, |t| {
                    text_toks.insert(t.to_string());
                });
            }
            for rk in &rep.key_risks {
                for_each_token(rk, |t| {
                    text_toks.insert(t.to_string());
                });
            }
            for_each_token(&rep.summary, |t| {
                text_toks.insert(t.to_string());
            });

            let overlap = if q_toks.is_empty() {
                0.0
            } else {
                q_toks.intersection(&text_toks).count() as f64 / q_toks.len() as f64
            };
            let kw_hits = rep
                .top_keywords
                .iter()
                .filter(|k| q_toks.contains(*k))
                .count() as f64;
            let kw_bonus = (kw_hits / 4.0).min(0.6);
            let size_prior =
                ((rep.member_ids.len() as f64).ln_1p() / max_size.ln_1p().max(1.0)).clamp(0.0, 1.0);
            let risk_bonus = if wants_risks && !rep.key_risks.is_empty() {
                0.35 + (rep.key_risks.len() as f64 * 0.08).min(0.25)
            } else {
                0.0
            };
            let macro_bonus = if wants_macro_overview {
                0.28 * size_prior + 0.12 * rep.cohesion
            } else {
                0.06 * size_prior
            };
            let grounded = overlap > 0.0
                || kw_hits > 0.0
                || wants_macro_overview
                || (wants_risks && !rep.key_risks.is_empty());
            if !grounded {
                return None;
            }
            let score = overlap * 1.4 + kw_bonus + risk_bonus + macro_bonus;
            if score > 0.02 || wants_macro_overview {
                Some(score)
            } else {
                None
            }
        };

        let macros = self.reports_at_level(1);
        let mut evaluated = 0_usize;
        let mut pruned = 0_usize;
        let mut expanded = 0_usize;
        let mut candidates: Vec<(&CommunityReport, f64)> = Vec::new();
        let mut visited_l0: BTreeSet<u64> = BTreeSet::new();

        if !macros.is_empty() {
            // Phase 1: Evaluate macro (Level-1) super-communities first!
            let mut scored_macros: Vec<(&CommunityReport, Option<f64>)> =
                Vec::with_capacity(macros.len());
            for m in &macros {
                if evaluated >= relevance_budget_q {
                    pruned += m.child_ids.len().max(1);
                    continue;
                }
                evaluated += 1;
                scored_macros.push((m, score_rep(m)));
            }

            let best_macro = scored_macros
                .iter()
                .filter_map(|(_, s)| *s)
                .fold(0.0_f64, f64::max);
            // Prune low-relevance macro subtrees on targeted queries (never prune on macro overview
            // queries that intentionally ask for all domains across the corpus!).
            let prune_floor = if wants_macro_overview {
                0.0
            } else {
                (best_macro * 0.28).max(0.12)
            };

            scored_macros.sort_by(|a, b| {
                b.1.unwrap_or(-1.0)
                    .total_cmp(&a.1.unwrap_or(-1.0))
                    .then_with(|| a.0.id.cmp(&b.0.id))
            });

            // Phase 2: Top-down branch pruning & best-first iterative deepening into Level-0 children.
            for (m, s_opt) in scored_macros {
                let Some(ms) = s_opt else {
                    pruned += m.child_ids.len();
                    continue;
                };
                if !wants_macro_overview && ms < prune_floor {
                    pruned += m.child_ids.len();
                    continue;
                }
                if m.child_ids.is_empty() {
                    candidates.push((m, ms));
                    continue;
                }
                expanded += 1;
                let mut child_added = 0_usize;
                for &cid in &m.child_ids {
                    if !visited_l0.insert(cid) {
                        continue;
                    }
                    if evaluated >= relevance_budget_q {
                        pruned += 1;
                        continue;
                    }
                    evaluated += 1;
                    if let Some(child) = self.reports.get(&cid)
                        && let Some(cs) = score_rep(child)
                    {
                        candidates.push((child, cs));
                        child_added += 1;
                    }
                }
                if child_added == 0 {
                    candidates.push((m, ms));
                }
            }
        }

        // Also cover orphan Level-0 communities not attached to any macro parent within remaining budget.
        for rep in self.reports_at_level(0) {
            if rep.parent_id.is_some() || !visited_l0.insert(rep.id) {
                continue;
            }
            if evaluated >= relevance_budget_q {
                pruned += 1;
                continue;
            }
            evaluated += 1;
            if let Some(cs) = score_rep(rep) {
                candidates.push((rep, cs));
            }
        }

        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));

        // MMR diversity selection for Global / Macro / Risk queries so all distinct themes surface.
        let selected: Vec<(u64, f64)> = if wants_macro_overview || wants_risks {
            let mut chosen: Vec<(u64, f64)> = Vec::with_capacity(top_k);
            let mut chosen_kws: Vec<BTreeSet<&str>> = Vec::with_capacity(top_k);
            let mut remaining = candidates;
            while chosen.len() < top_k && !remaining.is_empty() {
                let mut best_idx = 0_usize;
                let mut best_mmr = f64::NEG_INFINITY;
                for (i, &(rep, base_s)) in remaining.iter().enumerate() {
                    let kset: BTreeSet<&str> =
                        rep.top_keywords.iter().map(String::as_str).collect();
                    let max_sim = chosen_kws
                        .iter()
                        .map(|prev| {
                            let inter = prev.intersection(&kset).count();
                            let union = prev.union(&kset).count().max(1);
                            inter as f64 / union as f64
                        })
                        .fold(0.0_f64, f64::max);
                    let mmr = base_s * (1.0 - 0.72 * max_sim);
                    if mmr > best_mmr + 1e-12 {
                        best_mmr = mmr;
                        best_idx = i;
                    }
                }
                let (rep, base_s) = remaining.remove(best_idx);
                chosen_kws.push(rep.top_keywords.iter().map(String::as_str).collect());
                chosen.push((rep.id, base_s));
            }
            chosen
        } else {
            candidates
                .into_iter()
                .take(top_k)
                .map(|(r, s)| (r.id, s))
                .collect()
        };

        DynamicCommunitySelection {
            selected,
            communities_evaluated: evaluated,
            communities_pruned: pruned,
            communities_expanded: expanded,
        }
    }

    /// Incrementally patches this [`CommunityHierarchy`] when a small delta of nodes is added,
    /// archived, or expired (`graphrag-rs` `delta_computation`-inspired local-modularity update).
    ///
    /// Computes local attributed affinity (`topology + tag/keyword overlap`) ONLY for added/removed
    /// nodes and re-synthesizes only the touched Level-0 and parent Level-1 reports — avoiding an
    /// $O(|V| + |E|)$ full Louvain rebuild until cumulative drift exceeds `15%` of active nodes.
    pub fn apply_incremental_delta(
        &mut self,
        store: &HypergraphStore,
        agent_id: Option<&str>,
        now: Timestamp,
        cfg: CommunityConfig,
    ) -> CommunityDeltaReport {
        let current_rev = store.revision();
        if self.revision == current_rev && !self.reports.is_empty() {
            return CommunityDeltaReport::default();
        }

        let visible_active: BTreeSet<NodeId> = store
            .nodes()
            .filter(|n| {
                n.status == NodeStatus::Active
                    && !n.is_expired_at(now)
                    && n.access.can_read(agent_id)
            })
            .map(|n| n.id)
            .collect();

        if self.reports.is_empty() || visible_active.is_empty() {
            *self = build_attributed_community_hierarchy(store, agent_id, now, cfg);
            return CommunityDeltaReport {
                nodes_added: visible_active.len(),
                nodes_removed: 0,
                communities_patched: self.reports.len(),
                full_rebuild: true,
            };
        }

        let added: Vec<NodeId> = visible_active
            .iter()
            .copied()
            .filter(|id| !self.node_to_community.contains_key(id))
            .collect();
        let removed: Vec<NodeId> = self
            .node_to_community
            .keys()
            .copied()
            .filter(|id| !visible_active.contains(id))
            .collect();

        let total_delta = added.len() + removed.len();
        if total_delta == 0 {
            self.revision = current_rev;
            return CommunityDeltaReport::default();
        }

        // Fall back to full attributed Louvain rebuild when cumulative drift exceeds 15%.
        let drift_budget = (visible_active.len() * 15 / 100).max(4);
        if self.delta_mutations + total_delta > drift_budget {
            *self = build_attributed_community_hierarchy(store, agent_id, now, cfg);
            return CommunityDeltaReport {
                nodes_added: added.len(),
                nodes_removed: removed.len(),
                communities_patched: self.reports.len(),
                full_rebuild: true,
            };
        }

        let mut touched_l0: BTreeSet<u64> = BTreeSet::new();
        let mut touched_l1: BTreeSet<u64> = BTreeSet::new();

        // 1. Prune removed / expired / archived nodes from their Level-0 & Level-1 reports.
        for &rid in &removed {
            if let Some(cid) = self.node_to_community.remove(&rid) {
                touched_l0.insert(cid);
                if let Some(rep) = self.reports.get_mut(&cid) {
                    rep.member_ids.retain(|&m| m != rid);
                    if let Some(pid) = rep.parent_id {
                        touched_l1.insert(pid);
                    }
                }
            }
        }

        // 2. Assign each newly added node via local attributed delta-modularity affinity
        //    over existing Level-0 communities (1-hop neighbor communities + tag/keyword overlap).
        let mut unassigned_new: Vec<NodeId> = Vec::new();
        let l0_ids: Vec<u64> = self
            .reports
            .values()
            .filter(|r| r.level == 0)
            .map(|r| r.id)
            .collect();

        for &nid in &added {
            let Some(node) = store.node(nid) else {
                continue;
            };
            let mut n_toks: BTreeSet<String> = BTreeSet::new();
            for_each_token(&node.title, |t| {
                n_toks.insert(t.to_string());
            });
            for_each_token(&node.content.digest, |t| {
                n_toks.insert(t.to_string());
            });
            let n_tags: BTreeSet<String> = node
                .tags
                .iter()
                .map(|t| t.to_ascii_lowercase())
                .filter(|t| !matches!(t.as_str(), "passage" | "graph_rag" | "auto_entity"))
                .collect();

            // Count direct hypergraph edge weights into existing communities.
            let mut topo_comm_w: BTreeMap<u64, f64> = BTreeMap::new();
            let mut total_incident_w = 0.0_f64;
            for &eid in store.incident_edges(nid) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                if matches!(
                    edge.kind,
                    EdgeKind::Contradicts | EdgeKind::Community | EdgeKind::Supersedes
                ) {
                    continue;
                }
                let ew = edge.effective_weight()
                    / (edge.participants.len().saturating_sub(1).max(1) as f64);
                for p in &edge.participants {
                    if p.node != nid
                        && let Some(&target_c) = self.node_to_community.get(&p.node)
                    {
                        *topo_comm_w.entry(target_c).or_insert(0.0) += ew;
                        total_incident_w += ew;
                    }
                }
            }

            let mut best_comm: Option<(u64, f64)> = None;
            for &cid in &l0_ids {
                let Some(rep) = self.reports.get(&cid) else {
                    continue;
                };
                let topo_aff = if total_incident_w > 0.0 {
                    topo_comm_w.get(&cid).copied().unwrap_or(0.0) / total_incident_w
                } else {
                    0.0
                };
                let kw_set: BTreeSet<&str> = rep.top_keywords.iter().map(String::as_str).collect();
                let kw_overlap = n_toks
                    .iter()
                    .filter(|t| kw_set.contains(t.as_str()))
                    .count() as f64
                    / n_toks.len().max(1) as f64;
                let tag_hits = n_tags
                    .iter()
                    .filter(|t| {
                        kw_set.contains(t.as_str())
                            || rep.title.to_ascii_lowercase().contains(t.as_str())
                    })
                    .count() as f64
                    / n_tags.len().max(1) as f64;
                let attr_aff = (0.55 * kw_overlap + 0.45 * tag_hits).min(1.0);
                let delta_score =
                    cfg.topology_weight * topo_aff + (1.0 - cfg.topology_weight) * attr_aff;
                if delta_score >= 0.08
                    && best_comm.is_none_or(|(bc, bs)| {
                        delta_score > bs + 1e-12 || ((delta_score - bs).abs() <= 1e-12 && cid < bc)
                    })
                {
                    best_comm = Some((cid, delta_score));
                }
            }

            if let Some((cid, _)) = best_comm {
                self.node_to_community.insert(nid, cid);
                if let Some(rep) = self.reports.get_mut(&cid) {
                    if !rep.member_ids.contains(&nid) {
                        rep.member_ids.push(nid);
                        rep.member_ids.sort();
                    }
                    if let Some(pid) = rep.parent_id {
                        touched_l1.insert(pid);
                    }
                }
                touched_l0.insert(cid);
            } else {
                unassigned_new.push(nid);
            }
        }

        // Spawn a fresh Level-0 cluster if enough unrelated new nodes arrived together.
        if unassigned_new.len() >= cfg.min_community_size.max(1) {
            let next_l0_id = self
                .reports
                .values()
                .filter(|r| r.level == 0)
                .map(|r| r.id)
                .max()
                .unwrap_or(0)
                + 1;
            unassigned_new.sort();
            for &uid in &unassigned_new {
                self.node_to_community.insert(uid, next_l0_id);
            }
            self.reports.insert(
                next_l0_id,
                CommunityReport {
                    id: next_l0_id,
                    level: 0,
                    parent_id: None,
                    child_ids: Vec::new(),
                    title: format!("Community L0 #{next_l0_id}"),
                    member_ids: unassigned_new,
                    key_entities: Vec::new(),
                    key_claims: Vec::new(),
                    key_risks: Vec::new(),
                    top_keywords: Vec::new(),
                    summary: String::new(),
                    cohesion: 0.0,
                },
            );
            touched_l0.insert(next_l0_id);
        }

        // 3. Re-synthesize ONLY touched Level-0 reports (and their parent Level-1 macro reports!).
        let mut touched_nodes: BTreeSet<NodeId> = BTreeSet::new();
        for &cid in &touched_l0 {
            if let Some(rep) = self.reports.get(&cid) {
                touched_nodes.extend(rep.member_ids.iter().copied());
            }
        }
        for &pid in &touched_l1 {
            if let Some(rep) = self.reports.get(&pid) {
                for &ch in &rep.child_ids {
                    if let Some(ch_rep) = self.reports.get(&ch) {
                        touched_nodes.extend(ch_rep.member_ids.iter().copied());
                    }
                }
            }
        }

        let mut local_adj: BTreeMap<NodeId, BTreeMap<NodeId, f64>> = BTreeMap::new();
        let mut local_terms: BTreeMap<NodeId, BTreeSet<String>> = BTreeMap::new();
        let mut local_tags: BTreeMap<NodeId, BTreeSet<String>> = BTreeMap::new();
        let mut local_df: BTreeMap<String, usize> = BTreeMap::new();

        for &nid in &touched_nodes {
            let Some(node) = store.node(nid) else {
                continue;
            };
            let mut toks = BTreeSet::new();
            for_each_token(&node.title, |t| {
                toks.insert(t.to_string());
            });
            for_each_token(&node.content.digest, |t| {
                toks.insert(t.to_string());
            });
            for t in &toks {
                *local_df.entry(t.clone()).or_insert(0) += 1;
            }
            local_terms.insert(nid, toks);
            local_tags.insert(
                nid,
                node.tags
                    .iter()
                    .map(|t| t.to_ascii_lowercase())
                    .filter(|t| !matches!(t.as_str(), "passage" | "graph_rag" | "auto_entity"))
                    .collect(),
            );
            for &eid in store.incident_edges(nid) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                if matches!(
                    edge.kind,
                    EdgeKind::Contradicts | EdgeKind::Community | EdgeKind::Supersedes
                ) {
                    continue;
                }
                let ew = edge.effective_weight()
                    / (edge.participants.len().saturating_sub(1).max(1) as f64);
                for p in &edge.participants {
                    if p.node != nid && touched_nodes.contains(&p.node) {
                        *local_adj
                            .entry(nid)
                            .or_default()
                            .entry(p.node)
                            .or_insert(0.0) += ew;
                    }
                }
            }
        }
        let n_local = touched_nodes.len().max(1) as f64;
        let mut patched = 0_usize;

        for &cid in &touched_l0 {
            let Some(old_rep) = self.reports.get(&cid).cloned() else {
                continue;
            };
            if old_rep.member_ids.len() < cfg.min_community_size.max(1) {
                self.reports.remove(&cid);
                patched += 1;
                continue;
            }
            let mut new_rep = synthesize_community_report(
                store,
                cid,
                0,
                Vec::new(),
                old_rep.member_ids,
                &local_adj,
                &local_df,
                n_local,
                &local_terms,
                &local_tags,
            );
            new_rep.parent_id = old_rep.parent_id;
            self.reports.insert(cid, new_rep);
            patched += 1;
        }

        for &pid in &touched_l1 {
            let Some(old_macro) = self.reports.get(&pid).cloned() else {
                continue;
            };
            let live_children: Vec<u64> = old_macro
                .child_ids
                .into_iter()
                .filter(|ch| self.reports.contains_key(ch))
                .collect();
            let mut combined: Vec<NodeId> = Vec::new();
            for &ch in &live_children {
                if let Some(ch_rep) = self.reports.get(&ch) {
                    combined.extend(ch_rep.member_ids.iter().copied());
                }
            }
            combined.sort();
            combined.dedup();
            if live_children.is_empty() || combined.is_empty() {
                self.reports.remove(&pid);
            } else {
                let new_macro = synthesize_community_report(
                    store,
                    pid,
                    1,
                    live_children,
                    combined,
                    &local_adj,
                    &local_df,
                    n_local,
                    &local_terms,
                    &local_tags,
                );
                self.reports.insert(pid, new_macro);
            }
            patched += 1;
        }

        self.revision = current_rev;
        self.delta_mutations += total_delta;

        CommunityDeltaReport {
            nodes_added: added.len(),
            nodes_removed: removed.len(),
            communities_patched: patched,
            full_rebuild: false,
        }
    }

    /// Renders a compact Markdown overview of the hierarchy.
    #[must_use]
    pub fn render_markdown(&self, max_reports: usize) -> String {
        let mut out = format!(
            "# Attributed Community Hierarchy ({} communities)\n",
            self.reports.len()
        );
        for rep in self.reports.values().take(max_reports) {
            let _ = writeln!(
                out,
                "- [L{} c{} | {} nodes | cohesion {:.2}] **{}** — {}",
                rep.level,
                rep.id,
                rep.member_ids.len(),
                rep.cohesion,
                rep.title,
                rep.summary
            );
        }
        out
    }
}

/// Builds a deterministic two-level Attributed Community Hierarchy & Zero-LLM Reports over `store`,
/// strictly enforcing RBAC ACL (`agent_id`) and TTL (`now`) visibility.
#[must_use]
pub fn build_attributed_community_hierarchy(
    store: &HypergraphStore,
    agent_id: Option<&str>,
    now: Timestamp,
    cfg: CommunityConfig,
) -> CommunityHierarchy {
    // 1. Collect all visible active nodes (excluding Episode telemetry noise from thematic clusters).
    let active_ids: Vec<NodeId> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && n.kind != NodeKind::Episode
                && !n.is_expired_at(now)
                && n.access.can_read(agent_id)
        })
        .map(|n| n.id)
        .collect();
    if active_ids.is_empty() {
        return CommunityHierarchy {
            revision: store.revision(),
            ..CommunityHierarchy::default()
        };
    }

    let active_set: BTreeSet<NodeId> = active_ids.iter().copied().collect();

    // 2. Compute document frequencies across active nodes for attribute signatures & IDF keywords.
    let n_docs = active_ids.len() as f64;
    let mut df: BTreeMap<String, usize> = BTreeMap::new();
    let mut node_terms: BTreeMap<NodeId, BTreeSet<String>> = BTreeMap::new();
    let mut node_tags: BTreeMap<NodeId, BTreeSet<String>> = BTreeMap::new();

    for &nid in &active_ids {
        let Some(node) = store.node(nid) else {
            continue;
        };
        let mut terms = BTreeSet::new();
        for_each_token(&node.title, |t| {
            if t.len() >= 3 {
                terms.insert(t.to_string());
            }
        });
        for_each_token(&node.content.digest, |t| {
            if t.len() >= 3 {
                terms.insert(t.to_string());
            }
        });
        let mut tags = BTreeSet::new();
        for tag in &node.tags {
            let clean = tag.trim().to_ascii_lowercase();
            if !clean.is_empty()
                && !matches!(
                    clean.as_str(),
                    "passage" | "graph_rag" | "auto_entity" | "code"
                )
            {
                tags.insert(clean.clone());
                terms.insert(clean);
            }
        }
        for t in &terms {
            *df.entry(t.clone()).or_insert(0) += 1;
        }
        node_terms.insert(nid, terms);
        node_tags.insert(nid, tags);
    }

    // 3. Build undirected weighted adjacency combining hyperedge topology + semantic attribute edges.
    let mut adj: BTreeMap<NodeId, BTreeMap<NodeId, f64>> = BTreeMap::new();
    let mut total_edge_weight = 0.0_f64;

    for edge in store.edges() {
        if matches!(
            edge.kind,
            EdgeKind::Community | EdgeKind::Supersedes | EdgeKind::Contradicts
        ) {
            continue;
        }
        let members: Vec<NodeId> = edge
            .participants
            .iter()
            .map(|p| p.node)
            .filter(|id| active_set.contains(id))
            .collect();
        if members.len() < 2 {
            continue;
        }
        // Dampen huge n-ary hyperedges so 1 hub doesn't swallow the graph.
        let base_w =
            (edge.kind.default_ppr_weight() * edge.hebbian_weight) / (members.len() as f64 - 1.0);
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                let u = members[i];
                let v = members[j];
                if u == v {
                    continue;
                }
                let tags_u = node_tags.get(&u);
                let tags_v = node_tags.get(&v);
                let disjoint_domains = match (tags_u, tags_v) {
                    (Some(ta), Some(tb)) if !ta.is_empty() && !tb.is_empty() => ta.is_disjoint(tb),
                    _ => false,
                };
                let attr_sim =
                    attribute_affinity(tags_u, tags_v, node_terms.get(&u), node_terms.get(&v));
                let domain_factor = if disjoint_domains { 0.18 } else { 1.0 };
                let w = base_w
                    * domain_factor
                    * (cfg.topology_weight + (1.0 - cfg.topology_weight) * (0.25 + attr_sim));
                *adj.entry(u).or_default().entry(v).or_insert(0.0) += w;
                *adj.entry(v).or_default().entry(u).or_insert(0.0) += w;
                total_edge_weight += w;
            }
        }
    }

    // Add sparse attribute-affinity links for disconnected nodes sharing distinctive tags (`ArchRAG`!)
    let mut tag_to_nodes: BTreeMap<String, Vec<NodeId>> = BTreeMap::new();
    for (&nid, tags) in &node_tags {
        for tag in tags {
            tag_to_nodes.entry(tag.clone()).or_default().push(nid);
        }
    }
    for nodes in tag_to_nodes.values() {
        // Only link moderately specific tags (avoid mega-tags hitting >35% of corpus).
        if nodes.len() < 2 || nodes.len() > ((active_ids.len() / 3).max(24)) {
            continue;
        }
        let w = (1.0 - cfg.topology_weight) * 0.45 / (nodes.len() as f64).sqrt();
        for i in 0..nodes.len() {
            let u = nodes[i];
            let v = nodes[(i + 1) % nodes.len()];
            if u != v {
                *adj.entry(u).or_default().entry(v).or_insert(0.0) += w;
                *adj.entry(v).or_default().entry(u).or_insert(0.0) += w;
                total_edge_weight += w;
            }
        }
    }

    let two_m = (2.0 * total_edge_weight).max(1e-6);
    let mut deg: BTreeMap<NodeId, f64> = BTreeMap::new();
    for &nid in &active_ids {
        let d: f64 = adj
            .get(&nid)
            .map_or(0.0, |m| m.values().copied().sum::<f64>());
        deg.insert(nid, d);
    }

    // 4. True 2-Phase Attributed Louvain/Leiden Modularity Clustering:
    //    Phase 1 merges tightly coupled local units (e.g. Doc + Passage);
    //    Phase 2 contracts communities into super-nodes and merges sibling units sharing
    //    domain entities & attributes into cohesive thematic clusters!
    let mut comm_of: BTreeMap<NodeId, u64> = active_ids.iter().map(|&id| (id, id.0)).collect();
    run_modularity_local_moving(
        &active_ids,
        &adj,
        &deg,
        two_m,
        cfg.resolution,
        cfg.max_iterations,
        &mut comm_of,
    );

    // Phase 2: Coarsen Phase-1 clusters into super-nodes and run one modularity merge pass!
    let mut super_members: BTreeMap<u64, Vec<NodeId>> = BTreeMap::new();
    for (&nid, &cid) in &comm_of {
        super_members.entry(cid).or_default().push(nid);
    }
    if super_members.len() >= 2 && super_members.len() < active_ids.len() {
        let super_ids: Vec<NodeId> = super_members.keys().map(|&c| NodeId(c)).collect();
        let mut super_adj: BTreeMap<NodeId, BTreeMap<NodeId, f64>> = BTreeMap::new();
        let mut super_two_m = 0.0_f64;
        for (&u, nbs) in &adj {
            let su = NodeId(comm_of[&u]);
            for (&v, &w) in nbs {
                let sv = NodeId(comm_of[&v]);
                if su != sv {
                    *super_adj.entry(su).or_default().entry(sv).or_insert(0.0) += w;
                    super_two_m += w;
                }
            }
        }
        if super_two_m > 1e-6 {
            let mut super_deg: BTreeMap<NodeId, f64> = BTreeMap::new();
            for &sid in &super_ids {
                let d = super_adj
                    .get(&sid)
                    .map_or(0.0, |m| m.values().copied().sum::<f64>());
                super_deg.insert(sid, d);
            }
            let mut super_comm: BTreeMap<NodeId, u64> =
                super_ids.iter().map(|&id| (id, id.0)).collect();
            run_modularity_local_moving(
                &super_ids,
                &super_adj,
                &super_deg,
                super_two_m,
                (cfg.resolution * 0.85).max(0.65),
                cfg.max_iterations,
                &mut super_comm,
            );
            for cid in comm_of.values_mut() {
                if let Some(&new_c) = super_comm.get(&NodeId(*cid)) {
                    *cid = new_c;
                }
            }
        }
    }

    // 5. Canonicalize Level-0 community IDs (`1..=K`) and synthesize extractive reports.
    let mut raw_groups: BTreeMap<u64, Vec<NodeId>> = BTreeMap::new();
    for (&nid, &cid) in &comm_of {
        raw_groups.entry(cid).or_default().push(nid);
    }
    let mut sorted_groups: Vec<Vec<NodeId>> = raw_groups
        .into_values()
        .filter(|m| m.len() >= cfg.min_community_size.max(1))
        .collect();
    sorted_groups.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    let mut reports: BTreeMap<u64, CommunityReport> = BTreeMap::new();
    let mut node_to_community: BTreeMap<NodeId, u64> = BTreeMap::new();

    for (idx, members) in sorted_groups.into_iter().enumerate() {
        let cid = (idx as u64) + 1;
        for &m in &members {
            node_to_community.insert(m, cid);
        }
        let rep = synthesize_community_report(
            store,
            cid,
            0,
            Vec::new(),
            members,
            &adj,
            &df,
            n_docs,
            &node_terms,
            &node_tags,
        );
        reports.insert(cid, rep);
    }

    // 6. Level-1 Macro Super-Community Aggregation (merges strongly coupled sibling fine clusters).
    let l0_ids: Vec<u64> = reports.keys().copied().collect();
    if l0_ids.len() >= 3 {
        let mut parent_uf: BTreeMap<u64, u64> = l0_ids.iter().map(|&c| (c, c)).collect();
        let find_root = |uf: &BTreeMap<u64, u64>, mut x: u64| -> u64 {
            while let Some(&p) = uf.get(&x) {
                if p == x {
                    break;
                }
                x = p;
            }
            x
        };

        let mut pair_scores: Vec<(f64, u64, u64)> = Vec::new();
        for i in 0..l0_ids.len() {
            for j in (i + 1)..l0_ids.len() {
                let ca = l0_ids[i];
                let cb = l0_ids[j];
                let ra = &reports[&ca];
                let rb = &reports[&cb];
                let set_b: BTreeSet<NodeId> = rb.member_ids.iter().copied().collect();
                let mut cross_w = 0.0_f64;
                for &u in &ra.member_ids {
                    if let Some(nbs) = adj.get(&u) {
                        for (&v, &w) in nbs {
                            if set_b.contains(&v) {
                                cross_w += w;
                            }
                        }
                    }
                }
                let topo_coupling = cross_w
                    / ((ra.member_ids.len() * rb.member_ids.len()) as f64)
                        .sqrt()
                        .max(1.0);
                let kw_a: BTreeSet<&str> = ra.top_keywords.iter().map(String::as_str).collect();
                let kw_b: BTreeSet<&str> = rb.top_keywords.iter().map(String::as_str).collect();
                let kw_sim = if kw_a.is_empty() || kw_b.is_empty() {
                    0.0
                } else {
                    kw_a.intersection(&kw_b).count() as f64
                        / kw_a.union(&kw_b).count().max(1) as f64
                };
                let tags_a: BTreeSet<&str> = ra
                    .member_ids
                    .iter()
                    .filter_map(|id| node_tags.get(id))
                    .flat_map(|s| s.iter().map(String::as_str))
                    .collect();
                let tags_b: BTreeSet<&str> = rb
                    .member_ids
                    .iter()
                    .filter_map(|id| node_tags.get(id))
                    .flat_map(|s| s.iter().map(String::as_str))
                    .collect();
                let tag_sim = if tags_a.is_empty() || tags_b.is_empty() {
                    0.0
                } else {
                    tags_a.intersection(&tags_b).count() as f64
                        / tags_a.union(&tags_b).count().max(1) as f64
                };
                let coupling = 0.45 * topo_coupling.min(1.0) + 0.30 * tag_sim + 0.25 * kw_sim;
                if coupling >= cfg.macro_merge_threshold {
                    pair_scores.push((coupling, ca, cb));
                }
            }
        }
        pair_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let max_macro_children = 4_usize;
        let mut group_counts: BTreeMap<u64, usize> = l0_ids.iter().map(|&c| (c, 1)).collect();
        for (_, ca, cb) in pair_scores {
            let ra = find_root(&parent_uf, ca);
            let rb = find_root(&parent_uf, cb);
            if ra != rb && group_counts[&ra] + group_counts[&rb] <= max_macro_children {
                let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
                parent_uf.insert(drop, keep);
                let added = group_counts[&drop];
                *group_counts.entry(keep).or_insert(0) += added;
            }
        }

        let mut macro_buckets: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for &c in &l0_ids {
            let root = find_root(&parent_uf, c);
            macro_buckets.entry(root).or_default().push(c);
        }

        let mut macro_idx = 0_u64;
        for children in macro_buckets.into_values() {
            if children.len() < 2 {
                continue;
            }
            macro_idx += 1;
            let macro_id = 10_000 + macro_idx;
            let mut combined_members: Vec<NodeId> = Vec::new();
            for &ch in &children {
                if let Some(child_rep) = reports.get_mut(&ch) {
                    child_rep.parent_id = Some(macro_id);
                    combined_members.extend(child_rep.member_ids.iter().copied());
                }
            }
            combined_members.sort();
            combined_members.dedup();
            let macro_rep = synthesize_community_report(
                store,
                macro_id,
                1,
                children,
                combined_members,
                &adj,
                &df,
                n_docs,
                &node_terms,
                &node_tags,
            );
            reports.insert(macro_id, macro_rep);
        }
    }

    CommunityHierarchy {
        reports,
        node_to_community,
        revision: store.revision(),
        delta_mutations: 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_community_report(
    store: &HypergraphStore,
    id: u64,
    level: u8,
    child_ids: Vec<u64>,
    member_ids: Vec<NodeId>,
    adj: &BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
    df: &BTreeMap<String, usize>,
    n_docs: f64,
    node_terms: &BTreeMap<NodeId, BTreeSet<String>>,
    node_tags: &BTreeMap<NodeId, BTreeSet<String>>,
) -> CommunityReport {
    let member_set: BTreeSet<NodeId> = member_ids.iter().copied().collect();

    // 1. Structural cohesion & internal node centrality.
    let mut internal_w = 0.0_f64;
    let mut total_w = 0.0_f64;
    let mut centrality: Vec<(NodeId, f64)> = Vec::with_capacity(member_ids.len());
    for &u in &member_ids {
        let mut in_deg = 0.0_f64;
        if let Some(nbs) = adj.get(&u) {
            for (&v, &w) in nbs {
                total_w += w;
                if member_set.contains(&v) {
                    internal_w += w;
                    in_deg += w;
                }
            }
        }
        let kind_boost = store.node(u).map_or(1.0, |n| match n.kind {
            NodeKind::Entity | NodeKind::WikiPage => 1.35,
            NodeKind::Skill | NodeKind::Workflow => 1.25,
            NodeKind::Fact => 1.15,
            _ => 0.90,
        });
        centrality.push((u, (in_deg + 0.25) * kind_boost));
    }
    let cohesion = if total_w > 1e-9 {
        (internal_w / total_w).clamp(0.0, 1.0)
    } else {
        1.0
    };
    centrality.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 2. Top-IDF distinctive keywords for this community.
    let mut tf_comm: BTreeMap<String, usize> = BTreeMap::new();
    let mut tag_comm: BTreeMap<String, usize> = BTreeMap::new();
    for &u in &member_ids {
        if let Some(terms) = node_terms.get(&u) {
            for t in terms {
                *tf_comm.entry(t.clone()).or_insert(0) += 1;
            }
        }
        if let Some(tags) = node_tags.get(&u) {
            for t in tags {
                *tag_comm.entry(t.clone()).or_insert(0) += 1;
            }
        }
    }
    let mut kw_scored: Vec<(String, f64)> = tf_comm
        .into_iter()
        .map(|(t, cnt)| {
            let d = df.get(&t).copied().unwrap_or(1) as f64;
            let idf = ((n_docs + 1.0) / (d + 0.5)).ln() + 0.5;
            let tag_boost = if tag_comm.contains_key(&t) { 1.35 } else { 1.0 };
            (t, (cnt as f64) * idf * tag_boost)
        })
        .collect();
    kw_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_keywords: Vec<String> = kw_scored.into_iter().take(16).map(|(t, _)| t).collect();

    // 3. Key entities/pages, high-belief active claims, and risks/pitfalls.
    let mut key_entities: Vec<(NodeId, String)> = Vec::new();
    let mut key_claims: Vec<(f64, String)> = Vec::new();
    let mut key_risks: Vec<String> = Vec::new();
    let mut seen_risks: BTreeSet<String> = BTreeSet::new();

    for &(nid, _) in &centrality {
        let Some(node) = store.node(nid) else {
            continue;
        };
        if key_entities.len() < 5
            && matches!(
                node.kind,
                NodeKind::Entity | NodeKind::WikiPage | NodeKind::Skill | NodeKind::Workflow
            )
        {
            key_entities.push((nid, node.title.clone()));
        }
        if node.kind == NodeKind::Fact {
            let p = node.opinion.projected_probability();
            key_claims.push((
                p,
                format!("{} — {}", node.title, first_line(&node.content.digest, 110)),
            ));
        }
        // Detect risks structurally from the hypergraph FIRST (language/domain-agnostic!):
        // incident `SkillFailsUnder`/`DocDriftsFrom`/`Contradicts` edges, `Disputed` epistemic
        // status, high Subjective Logic disbelief, or empirically failing skill bandits —
        // complemented by whole-token risk stem signals on prose/tags.
        let has_structural_risk = node.status == NodeStatus::Disputed
            || node.opinion.disbelief >= 0.25
            || (node.bandit.trials >= 2
                && (node.bandit.alpha / (node.bandit.alpha + node.bandit.beta).max(1e-9)) < 0.45)
            || store.incident_edges(nid).iter().any(|&eid| {
                store.edge(eid).is_some_and(|e| {
                    matches!(
                        e.kind,
                        EdgeKind::SkillFailsUnder | EdgeKind::DocDriftsFrom | EdgeKind::Contradicts
                    )
                })
            });
        let risk_node_stems: &[&str] = &[
            "risk",
            "pitfall",
            "outage",
            "incident",
            "exhaust",
            "bottleneck",
            "drift",
            "vulnerab",
            "deadlock",
            "fail",
        ];
        let has_lexical_risk = !has_structural_risk
            && (node.tags.iter().any(|t| {
                let tl = t.to_ascii_lowercase();
                risk_node_stems.iter().any(|s| tl.starts_with(s)) || tl == "security"
            }) || node
                .content
                .full
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| {
                    w.len() >= 4 && {
                        let wl = w.to_ascii_lowercase();
                        risk_node_stems.iter().any(|s| wl.starts_with(s))
                    }
                }));
        if (has_structural_risk || has_lexical_risk) && key_risks.len() < 4 {
            let snippet = format!("{}: {}", node.title, first_line(&node.content.digest, 110));
            if seen_risks.insert(snippet.to_ascii_lowercase()) {
                key_risks.push(snippet);
            }
        }
    }
    key_claims.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let claims_out: Vec<String> = key_claims.into_iter().take(4).map(|(_, s)| s).collect();

    // 4. Deterministic descriptive title & crisp zero-LLM extractive summary.
    let title_parts: Vec<String> = if key_entities.is_empty() {
        top_keywords.iter().take(3).cloned().collect()
    } else {
        key_entities
            .iter()
            .take(3)
            .map(|(_, t)| t.clone())
            .collect()
    };
    let title = if title_parts.is_empty() {
        format!("Community L{level} #{id}")
    } else {
        title_parts.join(" / ")
    };

    let mut summary = String::new();
    let _ = write!(
        summary,
        "Cluster of {} nodes (keywords: {}).",
        member_ids.len(),
        top_keywords
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    );
    if !claims_out.is_empty() {
        let _ = write!(summary, " Key facts: {}.", claims_out[0]);
    }
    if !key_risks.is_empty() {
        let _ = write!(summary, " Risks: {}.", key_risks[0]);
    }

    CommunityReport {
        id,
        level,
        parent_id: None,
        child_ids,
        title,
        member_ids,
        key_entities,
        key_claims: claims_out,
        key_risks,
        top_keywords,
        summary,
        cohesion,
    }
}

fn run_modularity_local_moving(
    nodes: &[NodeId],
    adj: &BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
    deg: &BTreeMap<NodeId, f64>,
    two_m: f64,
    resolution: f64,
    max_iterations: usize,
    comm_of: &mut BTreeMap<NodeId, u64>,
) {
    let mut comm_tot_deg: BTreeMap<u64, f64> = BTreeMap::new();
    for &id in nodes {
        let c = comm_of[&id];
        *comm_tot_deg.entry(c).or_insert(0.0) += deg.get(&id).copied().unwrap_or(0.0);
    }
    let denom = two_m.max(1e-6);

    for _ in 0..max_iterations.max(1) {
        let mut moved = false;
        for &u in nodes {
            let Some(nbs) = adj.get(&u) else {
                continue;
            };
            if nbs.is_empty() {
                continue;
            }
            let cur_c = comm_of[&u];
            let k_u = deg.get(&u).copied().unwrap_or(0.0);

            let mut weight_to_comm: BTreeMap<u64, f64> = BTreeMap::new();
            for (&v, &w) in nbs {
                if let Some(&cv) = comm_of.get(&v) {
                    *weight_to_comm.entry(cv).or_insert(0.0) += w;
                }
            }

            let cur_w_in = weight_to_comm.get(&cur_c).copied().unwrap_or(0.0);
            let cur_tot_without_u =
                (comm_tot_deg.get(&cur_c).copied().unwrap_or(0.0) - k_u).max(0.0);
            let remove_loss = cur_w_in - resolution * k_u * cur_tot_without_u / denom;

            let mut best_c = cur_c;
            let mut best_gain = 1e-9_f64;

            for (&cand_c, &w_in) in &weight_to_comm {
                if cand_c == cur_c {
                    continue;
                }
                let cand_tot = comm_tot_deg.get(&cand_c).copied().unwrap_or(0.0);
                let gain = (w_in - resolution * k_u * cand_tot / denom) - remove_loss;
                if gain > best_gain + 1e-12
                    || ((gain - best_gain).abs() <= 1e-12 && cand_c < best_c && gain > 1e-9)
                {
                    best_gain = gain;
                    best_c = cand_c;
                }
            }

            if best_c != cur_c {
                *comm_tot_deg.entry(cur_c).or_insert(0.0) = cur_tot_without_u;
                *comm_tot_deg.entry(best_c).or_insert(0.0) += k_u;
                comm_of.insert(u, best_c);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
}

fn attribute_affinity(
    tags_a: Option<&BTreeSet<String>>,
    tags_b: Option<&BTreeSet<String>>,
    terms_a: Option<&BTreeSet<String>>,
    terms_b: Option<&BTreeSet<String>>,
) -> f64 {
    let tag_sim = match (tags_a, tags_b) {
        (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => {
            a.intersection(b).count() as f64 / a.union(b).count().max(1) as f64
        }
        _ => 0.0,
    };
    let term_sim = match (terms_a, terms_b) {
        (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => {
            a.intersection(b).count() as f64 / a.union(b).count().max(1) as f64
        }
        _ => 0.0,
    };
    (0.65 * tag_sim + 0.35 * term_sim).clamp(0.0, 1.0)
}

fn first_line(s: &str, max_chars: usize) -> String {
    let line = s
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    line.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::{ChunkerConfig, ingest_document_graph_rag};
    use crate::model::SourceTrust;

    #[test]
    fn attributed_hierarchy_separates_domains_extracts_risks_and_ranks_global_themes() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        let cfg = ChunkerConfig {
            target_tokens: 80,
            min_doc_tokens_to_chunk: 20,
            ..ChunkerConfig::default()
        };

        let docs = [
            (
                "Payments Retry Spec",
                "## Outage Risk\n`PaymentGateway` experienced connection pool exhaustion risk during Stripe Webhook bursts.",
                "payments",
            ),
            (
                "Settlement Ledger Spec",
                "## MVCC Risk\n`PaymentGateway` deadlock risk under concurrent PostgreSQL settlement batch retries.",
                "payments",
            ),
            (
                "Auth Token Architecture",
                "## Security Risk\n`OAuthBroker` token replay vulnerability if PKCE verifier rotation fails in Redis.",
                "auth",
            ),
            (
                "SSO Session Spec",
                "## Expiry Risk\n`OAuthBroker` session fixation pitfall when JWT signing keys rotate without grace window.",
                "auth",
            ),
            (
                "ML Pipeline Scheduler",
                "## GPU OOM Risk\n`TrainerDaemon` CUDA memory bottleneck on oversized mini-batches during distributed sync.",
                "ml_infra",
            ),
            (
                "Checkpoint Storage Spec",
                "## Disk Risk\n`TrainerDaemon` checkpoint corruption failure if NVMe flush skips fsync.",
                "ml_infra",
            ),
        ];

        for (title, body, tag) in docs {
            let _ = ingest_document_graph_rag(
                &mut store,
                title,
                body,
                None,
                &[tag.to_string()],
                None,
                SourceTrust::HumanSpec,
                now,
                cfg,
            )
            .expect("ingest");
        }

        let hier =
            build_attributed_community_hierarchy(&store, None, now, CommunityConfig::default());
        let l0 = hier.reports_at_level(0);
        assert!(
            l0.len() >= 3,
            "expected >=3 attributed domain communities, got {}",
            l0.len()
        );

        let top_risks = hier.rank_for_query(
            "What are the primary architectural risks across all domains?",
            Some(0),
            3,
        );
        assert_eq!(top_risks.len(), 3);
        assert!(top_risks.iter().all(|(r, _)| !r.key_risks.is_empty()));

        // Verify top-down Dynamic Community Selection builds Level-1 macro clusters and
        // prunes unrelated domains (`auth`, `ml_infra`) when querying `payments`!
        let dyn_sel = hier.select_communities_dynamic("PaymentGateway Stripe webhook pool", 4, 12);
        assert!(
            !dyn_sel.selected.is_empty(),
            "expected matching payment communities"
        );
        assert!(
            dyn_sel.communities_pruned >= 2,
            "expected unrelated domain subtrees to be pruned, got {dyn_sel:?}"
        );

        // Verify incremental delta patching assigns a newly added payments node into the payments
        // community WITHOUT triggering a full Louvain rebuild!
        let mut hier_inc = hier;
        let new_pay_id = store.insert_raw_node(
            crate::model::NodeDraft::new(
                NodeKind::Fact,
                "Stripe Webhook Backpressure Limit",
                "PaymentGateway caps Stripe Webhook retries at 5 attempts with jitter.",
                Timestamp(120),
            )
            .with_tags(["payments"]),
        );
        let delta = hier_inc.apply_incremental_delta(
            &store,
            None,
            Timestamp(120),
            CommunityConfig::default(),
        );
        assert!(
            !delta.full_rebuild,
            "small delta should patch incrementally"
        );
        assert_eq!(delta.nodes_added, 1);
        assert!(delta.communities_patched >= 1);
        assert!(
            hier_inc.node_to_community.contains_key(&new_pay_id),
            "new node must be assigned into a community"
        );
    }
}
