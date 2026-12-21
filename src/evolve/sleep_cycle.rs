//! Unified Asynchronous `Sleep-Time Compute` Self-Improvement Orchestrator
//! (`Letta` Sleep-Time Compute + `Hermes` Background Review + `SkillRL` + `ACE` + `GEPA`, pure `std` Rust).
//!
//! Runs a deterministic 6-phase offline consolidation pipeline with **zero interactive test-time
//! latency impact**:
//! 1. **Shield & Security Audit** (`AgentShield` quarantine)
//! 2. **Lifecycle Cleanup** (`sweep_expired` TTL + Hermes 14d stale / 30d archive unused skills)
//! 3. **ACE Delta & Dynamic Cheatsheet Extraction** (verified winning sequences curated into skills)
//! 4. **GEPA Phylogenetic Pareto Evolution** (skills, tool descriptions, core blocks — Anti-Goodhart gated)
//! 5. **`SkillRL` Hierarchical Skillbank + Dialectic User/Env Model + Dream Consolidation**
//! 6. **Ledger Integrity Audit & `MemScheduler` Hot-Block Pre-Warming**

use crate::error::Result;
use crate::evolve::curator::{PlaybookDelta, curate_node_playbook};
use crate::evolve::dream::{DreamConfig, DreamReport, run_dream_cycle};
use crate::evolve::evolution_archive::{
    EvolutionEvalCase, EvolutionTarget, GepaConfig, GepaEvolutionReport, evolve_skill_from_traces,
    evolve_target_gepa,
};
use crate::evolve::instincts::{
    InstinctConfig, decay_and_prune_instincts, evolve_instincts_to_skills,
};
use crate::evolve::mental_models::refresh_stale_mental_models;
use crate::evolve::nudge::{NudgeConfig, SkillLifecycleReport, sweep_stale_skills};
use crate::evolve::scheduler::{SchedulerConfig, prefetch_and_pin_hot_block};
use crate::evolve::shield::{ShieldReport, enforce_shield_quarantine};
use crate::evolve::user_model::{DialecticSyncReport, sync_dialectic_blocks};
use crate::graph::{EpisodeOutcome, HypergraphStore};
use crate::model::{NodeId, NodeKind, Timestamp};
use crate::retrieval::{RetrievalEngine, RetrievalWeights};

/// Optional targeted optimization job queued into a [`SleepCycleConfig`].
#[derive(Debug, Clone)]
pub struct SleepEvolutionJob {
    /// Target artifact (`SkillNode`, `ToolDescription`, or `CoreBlock`).
    pub target: EvolutionTarget,
    /// Evaluation cases for GEPA Pareto evolution.
    pub cases: Vec<EvolutionEvalCase>,
    /// Optional immutable `DOX`/safety floors.
    pub immutable_floors: Vec<String>,
}

/// Configuration for [`run_sleep_cycle`].
#[derive(Debug, Clone)]
pub struct SleepCycleConfig {
    /// Active project scope for instinct-to-skill clustering (default `"global"`).
    pub project_id: String,
    /// Optional agent identity for ACL-scoped hot-block prefetching.
    pub agent_id: Option<String>,
    /// Governance flag (`true` stages self-edits as `Pending` in `EvolutionLedger`).
    pub write_approval_required: bool,
    /// Skill lifecycle staleness/archival settings.
    pub nudge_cfg: NudgeConfig,
    /// Offline Dream consolidation config.
    pub dream_cfg: DreamConfig,
    /// Explicit GEPA optimization jobs to execute during this sleep cycle.
    pub evolution_jobs: Vec<SleepEvolutionJob>,
    /// Automatically mine contrastive eval cases from real past episodes to evolve skills via GEPA.
    pub auto_evolve_from_traces: bool,
    /// Pre-warm `wiki://blocks/prefetch/hot_context` using `MemScheduler`.
    pub prewarm_hot_block: bool,
}

impl Default for SleepCycleConfig {
    fn default() -> Self {
        Self {
            project_id: "global".to_string(),
            agent_id: None,
            write_approval_required: false,
            nudge_cfg: NudgeConfig::default(),
            dream_cfg: DreamConfig::default(),
            evolution_jobs: Vec::new(),
            auto_evolve_from_traces: true,
            prewarm_hot_block: true,
        }
    }
}

/// Comprehensive telemetry returned by [`run_sleep_cycle`].
#[derive(Debug, Clone)]
pub struct SleepCycleReport {
    /// Phase 1: `AgentShield` security findings & quarantined nodes.
    pub shield: ShieldReport,
    /// Phase 2A: Expired TTL nodes archived.
    pub ttl_expired_swept: usize,
    /// Phase 2B: Unused agent-created skills flagged stale (14d) or archived (30d).
    pub skill_lifecycle: SkillLifecycleReport,
    /// Phase 3A: Verified winning action snippets curated into skill `Dynamic Cheatsheet`s.
    pub cheatsheet_snippets_curated: usize,
    /// Phase 3B: Empirically harmful non-protected ACE bullets pruned across active skills.
    pub harmful_bullets_pruned: usize,
    /// Phase 4: GEPA Pareto evolution reports across all queued targets.
    pub gepa_reports: Vec<GepaEvolutionReport>,
    /// Phase 5A: Decayed/pruned weak instincts.
    pub instincts_pruned: usize,
    /// Phase 5B: New skills evolved by clustering mature domain instincts (`SkillRL`).
    pub skills_evolved_from_instincts: usize,
    /// Phase 5C: Bounded `user_model` & `env_model` Core Memory Block sync summary.
    pub dialectic_sync: DialecticSyncReport,
    /// Phase 5D: Dream deduplication, broken-skill pruning & MDL workflow induction.
    pub dream: DreamReport,
    /// Phase 6A: Number of next-turn hot candidates pre-warmed into RAM.
    pub hot_candidates_prewarmed: usize,
    /// Phase 6B: Number of stale standing `MentalModel`s incrementally refreshed offline.
    pub mental_models_refreshed: usize,
    /// Phase 6C: Cryptographic hash-chain integrity check on [`crate::evolve::EvolutionLedger`].
    pub ledger_chain_valid: bool,
    /// Total mutations currently recorded in the ledger.
    pub ledger_total_mutations: usize,
}

/// Runs the complete 6-phase offline `Sleep-Time Compute` self-improvement cycle on `store`.
pub fn run_sleep_cycle(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: &SleepCycleConfig,
) -> Result<SleepCycleReport> {
    // Phase 1: Mandatory AgentShield quarantine audit before any self-evolution!
    let shield = enforce_shield_quarantine(store, now);

    // Phase 2: MemLifecycle TTL sweep + Hermes 14d/30d unused skill lifecycle sweep.
    let ttl_expired_swept = store.sweep_expired(now).len();
    let skill_lifecycle = sweep_stale_skills(store, now, cfg.nudge_cfg);

    // Phase 3: ACE Dynamic Cheatsheet extraction from recent high-efficiency winning episodes!
    let mut cheatsheet_snippets_curated = 0_usize;
    let winning_episodes: Vec<(u64, NodeId, String, String)> = store
        .episodes()
        .iter()
        .rev()
        .take(32)
        .filter(|ep| {
            ep.outcome == EpisodeOutcome::Success
                && ep.efficiency >= 0.80
                && !ep.action_sequence.is_empty()
                && !ep.invoked_procedures.is_empty()
        })
        .filter_map(|ep| {
            let skill_id = ep
                .invoked_procedures
                .iter()
                .copied()
                .find(|id| store.node(*id).is_some_and(|n| n.kind == NodeKind::Skill))?;
            let title = format!(
                "Verified sequence for: {}",
                ep.query.chars().take(56).collect::<String>()
            );
            let snippet = ep.action_sequence.join(" -> ");
            Some((ep.id.0, skill_id, title, snippet))
        })
        .collect();

    for (ep_id, skill_id, title, snippet) in winning_episodes {
        let (crep, _) = curate_node_playbook(
            store,
            skill_id,
            &[
                PlaybookDelta::AddVerifiedSnippet { title, snippet },
                PlaybookDelta::MergeDuplicates,
            ],
            format!("Sleep-time Dynamic Cheatsheet distillation from episode e{ep_id}"),
            vec![ep_id],
            cfg.write_approval_required,
            now,
        )?;
        cheatsheet_snippets_curated += crep.snippets_added;
    }

    // Phase 3B: Auto-prune empirically harmful non-protected ACE bullets across all active skills!
    let mut harmful_bullets_pruned = 0_usize;
    let ace_skill_ids: Vec<NodeId> = store
        .nodes()
        .filter(|n| {
            n.kind == NodeKind::Skill
                && n.status == crate::model::NodeStatus::Active
                && n.content.full.contains("<!-- ACE:")
        })
        .map(|n| n.id)
        .collect();
    for sid in ace_skill_ids {
        let (crep, _) = curate_node_playbook(
            store,
            sid,
            &[
                PlaybookDelta::PruneHarmful {
                    min_harmful: 2,
                    max_utility_pct: 38,
                },
                PlaybookDelta::MergeDuplicates,
            ],
            "Sleep-time ACE pruning of empirically harmful bullets",
            Vec::new(),
            cfg.write_approval_required,
            now,
        )?;
        harmful_bullets_pruned += crep.bullets_pruned;
    }

    // Phase 4: GEPA Phylogenetic Pareto Evolution on explicit jobs + trace-mined skills (Anti-Goodhart gated!).
    let mut gepa_reports = Vec::with_capacity(cfg.evolution_jobs.len());
    let mut explicitly_evolved: Vec<NodeId> = Vec::new();
    for job in &cfg.evolution_jobs {
        if let EvolutionTarget::SkillNode(sid) = job.target {
            explicitly_evolved.push(sid);
        }
        let rep = evolve_target_gepa(
            store,
            job.target.clone(),
            &job.cases,
            &GepaConfig {
                immutable_floors: job.immutable_floors.clone(),
                write_approval_required: cfg.write_approval_required,
                ..GepaConfig::default()
            },
            now,
        )?;
        gepa_reports.push(rep);
    }

    if cfg.auto_evolve_from_traces {
        let mut trace_candidates: Vec<NodeId> = Vec::new();
        for ep in store.episodes() {
            if ep.outcome == EpisodeOutcome::Failure {
                for &pid in &ep.invoked_procedures {
                    if !explicitly_evolved.contains(&pid)
                        && !trace_candidates.contains(&pid)
                        && store.node(pid).is_some_and(|n| {
                            n.kind == NodeKind::Skill
                                && n.status == crate::model::NodeStatus::Active
                        })
                    {
                        trace_candidates.push(pid);
                    }
                }
            }
        }
        for sid in trace_candidates.into_iter().take(4) {
            if let Some(rep) = evolve_skill_from_traces(
                store,
                sid,
                &GepaConfig {
                    write_approval_required: cfg.write_approval_required,
                    ..GepaConfig::default()
                },
                now,
            )? {
                gepa_reports.push(rep);
            }
        }
    }

    // Phase 5: SkillRL Hierarchical Skillbank + Dialectic User/Env Model + Dream Consolidation!
    let decay_rep = decay_and_prune_instincts(store, now, InstinctConfig::default());
    let evolve_rep = evolve_instincts_to_skills(
        store,
        Some(&cfg.project_id),
        now,
        InstinctConfig::default(),
        !cfg.write_approval_required,
    );
    let dialectic_sync = sync_dialectic_blocks(store, now)?;
    let dream = run_dream_cycle(store, now, cfg.dream_cfg);

    // Phase 6: Pre-warm MemScheduler hot RAM block & verify EvolutionLedger hash-chain integrity!
    let mut hot_candidates_prewarmed = 0_usize;
    if cfg.prewarm_hot_block
        && let Some(last_ep) = store.episodes().last()
        && !last_ep.useful_nodes.is_empty()
    {
        let recent = last_ep.useful_nodes.clone();
        if let Ok(plan) = prefetch_and_pin_hot_block(
            store,
            &recent,
            cfg.agent_id.as_deref(),
            now,
            SchedulerConfig::default(),
            1_200,
        ) {
            hot_candidates_prewarmed = plan.predictions.len();
        }
    }

    // Phase 6B: Incrementally refresh stale standing `MentalModel`s offline!
    let mental_models_refreshed = if store.mental_models().is_empty() {
        0
    } else {
        let mut engine = RetrievalEngine::new(RetrievalWeights::default());
        refresh_stale_mental_models(store, &mut engine, now).len()
    };

    let ledger_chain_valid = store.evolution_ledger().verify_chain();
    let ledger_total_mutations = store.evolution_ledger().len();
    store.record_log(
        now,
        "sleep-cycle",
        &cfg.project_id,
        format!(
            "snippets={}, gepa={}, evolved_skills={}, dream_dups={}, hot={}, ledger={}",
            cheatsheet_snippets_curated,
            gepa_reports.iter().filter(|r| r.promoted).count(),
            evolve_rep.created_skills.len(),
            dream.duplicates_merged,
            hot_candidates_prewarmed,
            ledger_total_mutations
        ),
    );

    Ok(SleepCycleReport {
        shield,
        ttl_expired_swept,
        skill_lifecycle,
        cheatsheet_snippets_curated,
        harmful_bullets_pruned,
        gepa_reports,
        instincts_pruned: decay_rep.pruned.len(),
        skills_evolved_from_instincts: evolve_rep.created_skills.len(),
        dialectic_sync,
        dream,
        hot_candidates_prewarmed,
        mental_models_refreshed,
        ledger_chain_valid,
        ledger_total_mutations,
    })
}
