//! Multi-Resolution Novelty-Discounted Submodular Knapsack Context Packer (CELF Lazy-Greedy).
//!
//! Solves budgeted progressive disclosure (`None -> L0 -> L1 -> L2`) over a candidate pool `C`
//! subject to a hard token budget `B`, maximizing a novelty-aware submodular objective:
//! - Novelty-discounted direct relevance (crushes near-duplicate clusters!)
//! - Facility Location coverage over candidate pool
//! - Concave multi-type diversity (`WikiPage`, `Workflow`, `Skill`, `Fact`, `Entity`)
//! - Prerequisite dependency closure (`SkillRequires` / `WorkflowStep`)
//! - Redundancy-guarded spare-budget L0 navigation pointers

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt::Write as _;

use crate::evolve::Playbook;
use crate::graph::{ConflictAlert, HypergraphStore};
use crate::model::node::estimate_tokens;
use crate::model::{NodeId, NodeKind, ResolutionTier, render_pinned_blocks_budgeted};
use crate::retrieval::cognitive::{RetrievalResult, ScoredNode};
use crate::retrieval::lexical::LexicalIndex;
use crate::retrieval::tokenizer::sparse_cosine;

/// Configuration for multi-resolution submodular context packing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackerConfig {
    /// Strict maximum token budget for the assembled context packet.
    pub token_budget: usize,
    /// Weight on novelty-discounted relevance utility.
    pub w_relevance: f64,
    /// Weight on Facility Location coverage (suppresses redundant near-duplicates).
    pub w_coverage: f64,
    /// Weight on concave multi-type diversity (`WikiPage` + `Skill` + `Workflow` + `Fact`).
    pub w_diversity: f64,
    /// Weight on prerequisite dependency closure (`SkillRequires` / `WorkflowStep`).
    pub w_dependency: f64,
    /// Maximum similarity threshold for appending spare-budget L0 pointers (prevents duplicate leaks!).
    pub redundancy_guard: f64,
    /// Append non-redundant L0 graph pointers if spare tokens remain.
    pub include_l0_pointers: bool,
    /// `Headroom` `CacheAligner` mode: partitions durable nodes (sorted canonically by `NodeId`
    /// with zero volatile metadata) before `<!-- CACHE_BREAKPOINT -->` to maximize provider KV-cache hits!
    pub cache_aligned: bool,
}

impl PackerConfig {
    /// Creates a packer config for a strict token budget with balanced weights.
    #[must_use]
    pub const fn with_budget(token_budget: usize) -> Self {
        Self {
            token_budget,
            w_relevance: 0.90,
            w_coverage: 1.35,
            w_diversity: 0.72,
            w_dependency: 0.50,
            redundancy_guard: 0.48,
            include_l0_pointers: true,
            cache_aligned: false,
        }
    }

    /// Creates a KV-cache-aligned packer config placing deterministic stable prefix blocks
    /// before `<!-- CACHE_BREAKPOINT -->` for Anthropic / `OpenAI` / Gemini prompt caching.
    #[must_use]
    pub const fn with_budget_cache_aligned(token_budget: usize) -> Self {
        let mut cfg = Self::with_budget(token_budget);
        cfg.cache_aligned = true;
        cfg
    }
}

/// A single node packed into the working context at a chosen progressive disclosure tier.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedEntry {
    /// Node ID.
    pub node_id: NodeId,
    /// Node kind.
    pub kind: NodeKind,
    /// Selected resolution tier (`L0`, `L1`, or `L2`).
    pub tier: ResolutionTier,
    /// Token cost consumed by this entry.
    pub tokens: usize,
    /// Underlying retrieval score.
    pub score: f64,
    /// Rendered text at the selected tier.
    pub text: String,
    /// Attached pitfall warnings, if any.
    pub pitfall_warnings: Vec<String>,
}

/// Assembled KV-cache-stable working-memory packet returned to the AI agent harness.
#[derive(Debug, Clone)]
pub struct ContextPacket {
    /// Packed entries in canonical KV-cache-friendly order.
    pub entries: Vec<PackedEntry>,
    /// Total tokens consumed (strictly `<= token_budget`).
    pub total_tokens: usize,
    /// Configured budget.
    pub token_budget: usize,
    /// Submodular objective value achieved by the selected packet.
    pub objective_value: f64,
    /// Unresolved epistemic conflict alerts touching this packet.
    pub conflict_alerts: Vec<ConflictAlert>,
    /// Deterministic FNV-1a hash of the stable KV-cache prefix (up to `<!-- CACHE_BREAKPOINT -->`).
    pub stable_prefix_hash: u64,
    /// Token count residing inside the stable KV-cache prefix.
    pub stable_prefix_tokens: usize,
    /// Pre-formatted markdown block ready for prompt/tool injection.
    pub rendered: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TierState {
    None,
    L0,
    L1,
    L2,
}

impl TierState {
    const fn fidelity(self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::L0 => ResolutionTier::L0.fidelity(),
            Self::L1 => ResolutionTier::L1.fidelity(),
            Self::L2 => ResolutionTier::L2.fidelity(),
        }
    }

    const fn as_tier(self) -> Option<ResolutionTier> {
        match self {
            Self::None => None,
            Self::L0 => Some(ResolutionTier::L0),
            Self::L1 => Some(ResolutionTier::L1),
            Self::L2 => Some(ResolutionTier::L2),
        }
    }
}

struct CandidateMeta {
    scored: ScoredNode,
    cost_l0: usize,
    cost_l1: usize,
    cost_l2: usize,
    prereq_indices: Vec<usize>,
}

impl CandidateMeta {
    const fn cost(&self, state: TierState) -> usize {
        match state {
            TierState::None => 0,
            TierState::L0 => self.cost_l0,
            TierState::L1 => self.cost_l1,
            TierState::L2 => self.cost_l2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CelfItem {
    idx: usize,
    target: TierState,
    density: f64,
    eval_round: usize,
}

impl PartialEq for CelfItem {
    fn eq(&self, other: &Self) -> bool {
        self.density.to_bits() == other.density.to_bits()
            && self.idx == other.idx
            && self.target == other.target
    }
}
impl Eq for CelfItem {}

impl PartialOrd for CelfItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CelfItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.density
            .total_cmp(&other.density)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Packs retrieved candidates into an optimal multi-resolution [`ContextPacket`] under `cfg.token_budget`.
#[must_use]
pub fn pack_context(
    store: &HypergraphStore,
    lexical: &LexicalIndex,
    retrieval: &RetrievalResult,
    cfg: PackerConfig,
) -> ContextPacket {
    pack_context_for_agent(store, lexical, retrieval, cfg, None)
}

/// Packs retrieved candidates plus any pinned [`crate::model::CoreMemoryBlock`]s readable by `agent_id`
/// into a multi-resolution [`ContextPacket`] strictly respecting `cfg.token_budget`.
#[must_use]
pub fn pack_context_for_agent(
    store: &HypergraphStore,
    lexical: &LexicalIndex,
    retrieval: &RetrievalResult,
    cfg: PackerConfig,
    agent_id: Option<&str>,
) -> ContextPacket {
    let (pinned_section, pinned_tokens) =
        render_pinned_blocks_budgeted(store.core_blocks(), agent_id, cfg.token_budget);
    let entry_budget = cfg.token_budget.saturating_sub(pinned_tokens);

    if retrieval.ranked.is_empty() || cfg.token_budget == 0 {
        let (rendered, stable_prefix_hash, stable_prefix_tokens) = if pinned_section.is_empty() {
            (String::new(), 0, 0)
        } else if cfg.cache_aligned {
            render_cache_aligned_packet(
                &[],
                &retrieval.conflict_alerts,
                &pinned_section,
                pinned_tokens,
                pinned_tokens,
                cfg.token_budget,
            )
        } else {
            let text = render_packet(
                &[],
                &retrieval.conflict_alerts,
                &pinned_section,
                pinned_tokens,
                cfg.token_budget,
            );
            let h = fnv1a_64(text.as_bytes());
            (text, h, pinned_tokens)
        };
        return ContextPacket {
            entries: Vec::new(),
            total_tokens: pinned_tokens,
            token_budget: cfg.token_budget,
            objective_value: 0.0,
            conflict_alerts: retrieval.conflict_alerts.clone(),
            stable_prefix_hash,
            stable_prefix_tokens,
            rendered,
        };
    }

    let mut effective_cfg = cfg;
    effective_cfg.token_budget = entry_budget;

    let pool: Vec<&ScoredNode> = retrieval.ranked.iter().take(28).collect();
    let m = pool.len();

    let mut id_to_pool: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (i, s) in pool.iter().enumerate() {
        id_to_pool.insert(s.node_id, i);
    }

    let mut candidates = Vec::with_capacity(m);
    for s in &pool {
        let Some(node) = store.node(s.node_id) else {
            continue;
        };
        let prereq_indices = store
            .prerequisites_of(s.node_id)
            .into_iter()
            .filter_map(|pid| id_to_pool.get(&pid).copied())
            .collect();
        candidates.push(CandidateMeta {
            scored: (*s).clone(),
            cost_l0: node.content.token_cost(ResolutionTier::L0),
            cost_l1: node.content.token_cost(ResolutionTier::L1),
            cost_l2: node.content.token_cost(ResolutionTier::L2),
            prereq_indices,
        });
    }
    let m = candidates.len();
    if m == 0 {
        return ContextPacket {
            entries: Vec::new(),
            total_tokens: 0,
            token_budget: cfg.token_budget,
            objective_value: 0.0,
            conflict_alerts: retrieval.conflict_alerts.clone(),
            stable_prefix_hash: 0,
            stable_prefix_tokens: 0,
            rendered: String::new(),
        };
    }

    // Precompute symmetric pairwise similarity matrix `sim[i][j]`.
    let mut sim = vec![vec![0.0_f64; m]; m];
    for i in 0..m {
        sim[i][i] = 1.0;
        let tri_i = lexical.node_trigrams(candidates[i].scored.node_id);
        for j in (i + 1)..m {
            let tri_j = lexical.node_trigrams(candidates[j].scored.node_id);
            let mut s_ij = match (tri_i, tri_j) {
                (Some(a), Some(b)) => sparse_cosine(a, b),
                _ => 0.0,
            };
            if let (Some(na), Some(nb)) = (
                store.node(candidates[i].scored.node_id),
                store.node(candidates[j].scored.node_id),
            ) {
                if let (Some(ca), Some(cb)) = (&na.claim_key, &nb.claim_key)
                    && ca.slot_id() == cb.slot_id()
                {
                    s_ij = s_ij.max(0.90);
                }
                // Identical L1 digests indicate near-duplicate paraphrase copies.
                if na.content.digest == nb.content.digest && na.kind == nb.kind {
                    s_ij = s_ij.max(0.92);
                }
            }
            sim[i][j] = s_ij;
            sim[j][i] = s_ij;
        }
    }

    let (greedy_states, greedy_obj) = run_celf_knapsack(&candidates, &sim, effective_cfg);

    // Khuller/Leskovec single-item guarantee comparison.
    let mut best_single_states = vec![TierState::None; m];
    let mut best_single_obj = 0.0_f64;
    for i in 0..m {
        for tier in [TierState::L2, TierState::L1, TierState::L0] {
            if candidates[i].cost(tier) <= effective_cfg.token_budget {
                let mut st = vec![TierState::None; m];
                st[i] = tier;
                let obj = evaluate_objective(&candidates, &sim, &st, effective_cfg);
                if obj > best_single_obj {
                    best_single_obj = obj;
                    best_single_states = st;
                }
                break;
            }
        }
    }

    let (mut chosen_states, mut final_obj) = if greedy_obj >= best_single_obj {
        (greedy_states, greedy_obj)
    } else {
        (best_single_states, best_single_obj)
    };

    // Spare-budget L0 navigation pointers — strictly redundancy-guarded so duplicate clusters
    // never leak back in!
    let mut used_tokens: usize = (0..m).map(|i| candidates[i].cost(chosen_states[i])).sum();
    if effective_cfg.include_l0_pointers {
        for i in 0..m {
            if chosen_states[i] == TierState::None
                && used_tokens + candidates[i].cost_l0 <= effective_cfg.token_budget
            {
                let max_sim_to_packed = (0..m)
                    .filter(|&k| chosen_states[k] != TierState::None)
                    .map(|k| sim[i][k])
                    .fold(0.0_f64, f64::max);
                if max_sim_to_packed < effective_cfg.redundancy_guard {
                    chosen_states[i] = TierState::L0;
                    used_tokens += candidates[i].cost_l0;
                }
            }
        }
        final_obj = evaluate_objective(&candidates, &sim, &chosen_states, effective_cfg);
    }

    let mut entries = Vec::new();
    for (i, state) in chosen_states.into_iter().enumerate() {
        let Some(tier) = state.as_tier() else {
            continue;
        };
        let meta = &candidates[i];
        let Some(node) = store.node(meta.scored.node_id) else {
            continue;
        };
        let raw_text = node.content.text(tier);
        let (rendered_text, entry_tokens) =
            if node.kind == NodeKind::Skill && node.content.full.contains("<!-- ACE:") {
                match tier {
                    ResolutionTier::L2 => {
                        let clean = Playbook::parse_markdown(&node.content.full)
                            .render_clean_filtered(0.38);
                        let tok = estimate_tokens(&clean).min(node.content.token_cost(tier));
                        (clean, tok)
                    }
                    ResolutionTier::L1 => {
                        let clean_full = Playbook::parse_markdown(&node.content.full)
                            .render_clean_filtered(0.38);
                        let cap_chars = node.content.digest.len().max(260);
                        let mut overview = String::new();
                        for line in clean_full.lines() {
                            if !overview.is_empty() && overview.len() + line.len() + 1 > cap_chars {
                                break;
                            }
                            if !overview.is_empty() {
                                overview.push('\n');
                            }
                            overview.push_str(line);
                        }
                        let tok = estimate_tokens(&overview).min(node.content.token_cost(tier));
                        (overview, tok)
                    }
                    ResolutionTier::L0 => (raw_text.to_string(), node.content.token_cost(tier)),
                }
            } else {
                (raw_text.to_string(), node.content.token_cost(tier))
            };
        entries.push(PackedEntry {
            node_id: node.id,
            kind: node.kind,
            tier,
            tokens: entry_tokens,
            score: meta.scored.score,
            text: rendered_text,
            pitfall_warnings: meta.scored.pitfall_warnings.clone(),
        });
    }

    entries.sort_by(|a, b| {
        a.kind
            .packing_order()
            .cmp(&b.kind.packing_order())
            .then_with(|| b.tier.cmp(&a.tier))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let total_tokens: usize = entries.iter().map(|e| e.tokens).sum::<usize>() + pinned_tokens;
    let (rendered, stable_prefix_hash, stable_prefix_tokens) = if cfg.cache_aligned {
        render_cache_aligned_packet(
            &entries,
            &retrieval.conflict_alerts,
            &pinned_section,
            pinned_tokens,
            total_tokens,
            cfg.token_budget,
        )
    } else {
        let text = render_packet(
            &entries,
            &retrieval.conflict_alerts,
            &pinned_section,
            total_tokens,
            cfg.token_budget,
        );
        let h = fnv1a_64(text.as_bytes());
        (text, h, pinned_tokens)
    };

    ContextPacket {
        entries,
        total_tokens,
        token_budget: cfg.token_budget,
        objective_value: final_obj,
        conflict_alerts: retrieval.conflict_alerts.clone(),
        stable_prefix_hash,
        stable_prefix_tokens,
        rendered,
    }
}

fn run_celf_knapsack(
    candidates: &[CandidateMeta],
    sim: &[Vec<f64>],
    cfg: PackerConfig,
) -> (Vec<TierState>, f64) {
    let m = candidates.len();
    let mut states = vec![TierState::None; m];
    let mut used_budget = 0_usize;
    let mut current_obj = 0.0_f64;
    let mut round = 0_usize;

    let mut heap = BinaryHeap::new();
    for (i, cand) in candidates.iter().enumerate() {
        for target in [TierState::L0, TierState::L1, TierState::L2] {
            let cost = cand.cost(target);
            if cost <= cfg.token_budget && cost > 0 {
                let gain = marginal_gain(candidates, sim, &states, current_obj, i, target, cfg);
                if gain > 0.0 {
                    heap.push(CelfItem {
                        idx: i,
                        target,
                        density: gain / cost as f64,
                        eval_round: 0,
                    });
                }
            }
        }
    }

    while let Some(mut top) = heap.pop() {
        if states[top.idx].fidelity() >= top.target.fidelity() {
            continue;
        }
        let delta_cost = candidates[top.idx]
            .cost(top.target)
            .saturating_sub(candidates[top.idx].cost(states[top.idx]));
        if delta_cost == 0 || used_budget + delta_cost > cfg.token_budget {
            continue;
        }

        // Prevent adding a brand-new redundant near-duplicate when a canonical copy is already packed!
        if states[top.idx] == TierState::None {
            let dup_overlap = (0..m)
                .filter(|&k| k != top.idx && states[k] != TierState::None)
                .map(|k| sim[top.idx][k])
                .fold(0.0_f64, f64::max);
            if dup_overlap >= 0.78 {
                continue;
            }
        }

        if top.eval_round < round {
            let gain = marginal_gain(
                candidates,
                sim,
                &states,
                current_obj,
                top.idx,
                top.target,
                cfg,
            );
            if gain <= 1e-12 {
                continue;
            }
            top.density = gain / delta_cost as f64;
            top.eval_round = round;

            if let Some(next) = heap.peek()
                && top.density < next.density
            {
                heap.push(top);
                continue;
            }
        }

        let exact_gain = marginal_gain(
            candidates,
            sim,
            &states,
            current_obj,
            top.idx,
            top.target,
            cfg,
        );
        if exact_gain <= 1e-12 {
            continue;
        }
        states[top.idx] = top.target;
        used_budget += delta_cost;
        current_obj += exact_gain;
        round += 1;
    }

    (states, current_obj)
}

fn marginal_gain(
    candidates: &[CandidateMeta],
    sim: &[Vec<f64>],
    states: &[TierState],
    current_obj: f64,
    idx: usize,
    target: TierState,
    cfg: PackerConfig,
) -> f64 {
    let mut trial = states.to_vec();
    trial[idx] = target;
    let new_obj = evaluate_objective(candidates, sim, &trial, cfg);
    (new_obj - current_obj).max(0.0)
}

fn evaluate_objective(
    candidates: &[CandidateMeta],
    sim: &[Vec<f64>],
    states: &[TierState],
    cfg: PackerConfig,
) -> f64 {
    let m = candidates.len();

    // 1. Novelty-discounted weighted relevance (candidates are ordered descending by score,
    //    so later near-duplicates lose relevance smoothly via `(1 - max_prior_sim)^2`).
    let mut rel = 0.0;
    let mut kind_mass = [0.0_f64; 7];
    for i in 0..m {
        let phi = states[i].fidelity();
        if phi > 0.0 {
            let mut max_prior_sim = 0.0_f64;
            for k in 0..i {
                if states[k] != TierState::None && sim[i][k] > max_prior_sim {
                    max_prior_sim = sim[i][k];
                }
            }
            let novelty = (1.0 - max_prior_sim.powi(2)).max(0.02);
            let contrib = candidates[i].scored.score * phi * novelty;
            rel += contrib;
            kind_mass[candidates[i].scored.kind.packing_order() as usize] += contrib;
        }
    }

    // 2. Facility Location coverage over candidate pool.
    let mut cov = 0.0;
    for j in 0..m {
        let mut best_rep = 0.0_f64;
        for i in 0..m {
            let phi = states[i].fidelity();
            if phi > 0.0 {
                let rep = sim[i][j] * phi;
                if rep > best_rep {
                    best_rep = rep;
                }
            }
        }
        cov += candidates[j].scored.score * best_rep;
    }

    // 3. Concave multi-type diversity across Wiki / Workflow / Skill / Fact / Entity.
    let mut div = 0.0;
    for (idx, &mass) in kind_mass.iter().enumerate() {
        if mass > 0.0 {
            let kind_bonus = match idx {
                0..=3 => 1.0,
                _ => 0.45,
            };
            div += kind_bonus * mass.sqrt();
        }
    }

    // 4. Prerequisite dependency closure bonus (`SkillRequires` / `WorkflowStep`).
    let mut dep = 0.0;
    for i in 0..m {
        let phi_u = states[i].fidelity();
        if phi_u <= 0.0 || candidates[i].prereq_indices.is_empty() {
            continue;
        }
        for &p_idx in &candidates[i].prereq_indices {
            let phi_v = states[p_idx].fidelity();
            if phi_v > 0.0 {
                dep += phi_u.min(phi_v) * candidates[i].scored.score;
            }
        }
    }

    cfg.w_relevance * rel + cfg.w_coverage * cov + cfg.w_diversity * div + cfg.w_dependency * dep
}

fn render_packet(
    entries: &[PackedEntry],
    conflicts: &[ConflictAlert],
    pinned_section: &str,
    total_tokens: usize,
    budget: usize,
) -> String {
    let mut out = format!("# AgentWiki Context Packet ({total_tokens}/{budget} tokens)\n");
    if !pinned_section.is_empty() {
        out.push('\n');
        out.push_str(pinned_section);
    }
    if !conflicts.is_empty() {
        out.push_str("\n## Epistemic Conflict Alerts\n");
        for alert in conflicts {
            let _ = writeln!(
                out,
                "- [CONFLICT {:.2}] {}",
                alert.conflict_score, alert.summary
            );
        }
    }

    let mut last_kind: Option<NodeKind> = None;
    for entry in entries {
        if last_kind != Some(entry.kind) {
            let _ = writeln!(out, "\n## {}", entry.kind.as_str().to_uppercase());
            last_kind = Some(entry.kind);
        }
        let _ = writeln!(
            out,
            "- ({}, {}, {}t) {}",
            entry.node_id,
            entry.tier.as_str(),
            entry.tokens,
            entry.text
        );
        for warn in &entry.pitfall_warnings {
            let _ = writeln!(out, "  - WARNING: {warn}");
        }
    }
    out
}

/// `Headroom` `CacheAligner` renderer: emits a byte-deterministic stable prefix (durable
/// `WikiPage`/`Skill`/`Workflow`/`Entity`/`RawSource` entries sorted strictly by canonical
/// `(kind, node_id)` with zero volatile token counters or scores), followed by
/// `<!-- CACHE_BREAKPOINT -->` and volatile per-turn `Fact`/`Episode`/conflict blocks.
fn render_cache_aligned_packet(
    entries: &[PackedEntry],
    conflicts: &[ConflictAlert],
    pinned_section: &str,
    pinned_tokens: usize,
    total_tokens: usize,
    budget: usize,
) -> (String, u64, usize) {
    let mut stable: Vec<&PackedEntry> = entries
        .iter()
        .filter(|e| !matches!(e.kind, NodeKind::Fact | NodeKind::Episode))
        .collect();
    stable.sort_by(|a, b| {
        a.kind
            .packing_order()
            .cmp(&b.kind.packing_order())
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let mut volatile: Vec<&PackedEntry> = entries
        .iter()
        .filter(|e| matches!(e.kind, NodeKind::Fact | NodeKind::Episode))
        .collect();
    volatile.sort_by(|a, b| {
        a.kind
            .packing_order()
            .cmp(&b.kind.packing_order())
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let mut prefix = String::from("# AgentWiki Stable Context Prefix\n");
    let mut stable_tokens = pinned_tokens;
    if !pinned_section.is_empty() {
        prefix.push('\n');
        prefix.push_str(pinned_section);
    }
    let mut last_kind: Option<NodeKind> = None;
    for entry in &stable {
        if last_kind != Some(entry.kind) {
            let _ = writeln!(prefix, "\n## {}", entry.kind.as_str().to_uppercase());
            last_kind = Some(entry.kind);
        }
        let _ = writeln!(
            prefix,
            "- ({}, {}) {}",
            entry.node_id,
            entry.tier.as_str(),
            entry.text
        );
        for warn in &entry.pitfall_warnings {
            let _ = writeln!(prefix, "  - WARNING: {warn}");
        }
        stable_tokens += entry.tokens;
    }

    let prefix_hash = fnv1a_64(prefix.as_bytes());
    let mut out = prefix;
    out.push_str("\n<!-- CACHE_BREAKPOINT -->\n");
    let _ = writeln!(
        out,
        "# Turn-Specific Dynamic Context ({total_tokens}/{budget} tokens, stable_prefix={stable_tokens}t)\n"
    );

    if !conflicts.is_empty() {
        out.push_str("## Epistemic Conflict Alerts\n");
        for alert in conflicts {
            let _ = writeln!(
                out,
                "- [CONFLICT {:.2}] {}",
                alert.conflict_score, alert.summary
            );
        }
    }

    let mut last_vkind: Option<NodeKind> = None;
    for entry in &volatile {
        if last_vkind != Some(entry.kind) {
            let _ = writeln!(out, "\n## {}", entry.kind.as_str().to_uppercase());
            last_vkind = Some(entry.kind);
        }
        let _ = writeln!(
            out,
            "- ({}, {}, {}t) {}",
            entry.node_id,
            entry.tier.as_str(),
            entry.tokens,
            entry.text
        );
    }

    (out, prefix_hash, stable_tokens)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
