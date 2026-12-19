//! `agent_wiki_rs`: A unified Bi-Temporal Attributed Hypergraph Knowledge, Skill, Workflow,
//! and Self-Improvement Engine for AI Agent Harnesses.
//!
//! # Architecture Overview
//! - [`model`]: Unified hypergraph nodes (`RawSource`, `WikiPage`, `Entity`, `Fact`, `Skill`,
//!   `Workflow`, `Episode`), multi-resolution `L0`/`L1`/`L2` tiers, bi-temporal intervals,
//!   Subjective Logic opinions, ACT-R memory traces, and discounted Beta-Bernoulli bandits.
//! - [`graph`]: Deterministic hypergraph store with formal AGM belief revision & anti-poisoning
//!   conflict resolution.
//! - [`retrieval`]: 5-stage cognitive-spectral hybrid retrieval (BM25+ + subword trigrams + RRF,
//!   role-weighted bi-temporal Hypergraph PPR with asymmetric supersession forwarding, ACT-R
//!   activation, empirical skill routing, and CELF multi-resolution submodular knapsack packing).
//! - [`evolve`]: Closed-loop self-improvement via online credit assignment, MDL workflow induction,
//!   offline Dream consolidation, held-out Pareto validation gates, and bilevel meta-tuning.
//! - [`io`]: Deterministic JSON snapshots, auto-compiled `DeepWiki` + Karpathy Markdown wikis,
//!   deterministic Mermaid diagrams, local HTTP viewer, and MCP stdio server.
//! - [`mod@bench`]: 10-track comparative benchmark suite evaluating baselines vs iterative engine versions.

pub mod bench;
pub mod error;
pub mod evolve;
pub mod graph;
pub mod ingest;
pub mod io;
pub mod model;
pub mod retrieval;

use std::path::Path;

use crate::error::Result;
use crate::evolve::{
    DreamConfig, DreamReport, EpisodeFeedback, EvalCase, EvalSuiteReport, FeedbackSummary,
    FileBackOutcome, FileBackRequest, GateDecision, InstinctConfig, InstinctDecayReport,
    InstinctEvolveReport, InstinctObservationOutcome, LintConfig, LintReport, MetaTuneReport,
    ReplayCase, ShieldReport, decay_and_prune_instincts, enforce_shield_quarantine,
    evolve_instincts_to_skills, file_back_synthesis, meta_tune_weights, observe_instinct,
    record_episode_feedback, run_dream_cycle, run_eval_suite, run_structural_lint,
    scan_store_security, validate_and_promote_candidates,
};
use crate::graph::{
    ArchitectureTopology, DEFAULT_COMPLEXITY_THRESHOLD, HypergraphStore, ImpactReport,
    RetainOutcome, analyze_impact, analyze_topology, git_changed_files, retain_node,
};
use crate::ingest::{
    SyncManifest, SyncReport, TranscriptIngestReport, TranscriptTurn, ingest_transcript_text,
    ingest_transcript_turns, sync_directory,
};
use crate::io::{CompileWikiReport, StaticSiteReport, WikiVerbosity};
use crate::model::{BiTemporal, EdgeId, EdgeKind, NodeDraft, Opinion, Participant, Timestamp};
use crate::retrieval::{
    ContextPacket, DeepResearchConfig, DeepResearchDossier, Embedder, PackerConfig, QueryRequest,
    RetrievalEngine, RetrievalResult, RetrievalWeights, run_deep_research,
};

/// High-level facade combining the bi-temporal hypergraph store, sync manifest, and cognitive engine.
#[derive(Debug, Clone, Default)]
pub struct AgentWiki {
    /// Underlying bi-temporal attributed hypergraph.
    pub store: HypergraphStore,
    /// Stateful 5-stage retrieval, semantic, and packing engine.
    pub engine: RetrievalEngine,
    /// Incremental directory sync manifest (content hashes -> `NodeIds`).
    pub sync_manifest: SyncManifest,
}

impl AgentWiki {
    /// Creates an empty [`AgentWiki`] with default cognitive-spectral weights.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`AgentWiki`] with custom [`RetrievalWeights`].
    #[must_use]
    pub fn with_weights(weights: RetrievalWeights) -> Self {
        Self {
            store: HypergraphStore::new(),
            engine: RetrievalEngine::new(weights),
            sync_manifest: SyncManifest::default(),
        }
    }

    /// Retains a node using formal bi-temporal AGM belief revision and Subjective Logic.
    pub fn retain(&mut self, draft: NodeDraft) -> Result<RetainOutcome> {
        retain_node(&mut self.store, draft)
    }

    /// Links `k >= 2` nodes via a typed n-ary bi-temporal hyperedge.
    pub fn link(
        &mut self,
        kind: EdgeKind,
        label: impl Into<String>,
        participants: Vec<Participant>,
        weight: f64,
        now: Timestamp,
    ) -> Result<EdgeId> {
        self.store.add_hyperedge(
            kind,
            label,
            participants,
            weight,
            Opinion::default(),
            BiTemporal::at(now),
        )
    }

    /// Runs the 5-stage cognitive-spectral search pipeline.
    pub fn search(&mut self, req: &QueryRequest) -> RetrievalResult {
        self.engine.search(&self.store, req)
    }

    /// Runs the 5-stage search pipeline using an external neural [`Embedder`] (e.g., [`io::HttpEmbedder`]).
    pub fn search_with_embedder(
        &mut self,
        req: &QueryRequest,
        embedder: &dyn Embedder,
    ) -> RetrievalResult {
        self.engine.search_with_embedder(&self.store, req, embedder)
    }

    /// Incrementally syncs Markdown, `AGENTS.md`, `CLAUDE.md`, `SKILL.md`, and `workflows/` from `dir`.
    pub fn sync_dir(&mut self, dir: impl AsRef<Path>, now: Timestamp) -> Result<SyncReport> {
        sync_directory(&mut self.store, &mut self.sync_manifest, dir, now)
    }

    /// Extracts bi-temporal claims, entities, remedies, and pitfalls from raw transcript text.
    pub fn ingest_transcript(
        &mut self,
        raw: &str,
        default_ts: Timestamp,
    ) -> Result<TranscriptIngestReport> {
        ingest_transcript_text(&mut self.store, raw, default_ts)
    }

    /// Extracts bi-temporal claims and relations from structured [`TranscriptTurn`]s.
    pub fn ingest_turns(&mut self, turns: &[TranscriptTurn]) -> Result<TranscriptIngestReport> {
        ingest_transcript_turns(&mut self.store, turns)
    }

    /// Retrieves and packs the optimal multi-resolution `L0`/`L1`/`L2` context packet under `token_budget`.
    pub fn pack(&mut self, req: &QueryRequest, token_budget: usize) -> ContextPacket {
        self.engine
            .pack(&self.store, req, PackerConfig::with_budget(token_budget))
    }

    /// Applies online closed-loop episode feedback (bandits, ACT-R, Hebbian edges, pitfalls).
    pub fn feedback(&mut self, fb: EpisodeFeedback) -> Result<FeedbackSummary> {
        record_episode_feedback(&mut self.store, fb)
    }

    /// Runs an offline Dream consolidation cycle (dedup fusion, skill pruning, communities, MDL workflows).
    pub fn dream(&mut self, now: Timestamp, cfg: DreamConfig) -> DreamReport {
        run_dream_cycle(&mut self.store, now, cfg)
    }

    /// Validates staged `Candidate` workflows/skills via strict held-out Pareto non-regression.
    pub fn promote_candidates(&mut self, held_out: &[ReplayCase]) -> Vec<GateDecision> {
        validate_and_promote_candidates(&mut self.store, &mut self.engine, held_out)
    }

    /// Runs `MemEvolve` bilevel meta-tuning over retrieval weights, gated by held-out Pareto replay.
    pub fn meta_tune(
        &mut self,
        train_cases: &[ReplayCase],
        held_out: &[ReplayCase],
    ) -> MetaTuneReport {
        meta_tune_weights(&self.store, &mut self.engine, train_cases, held_out)
    }

    /// Runs the 5-check deterministic structural linter (orphans, broken links, knowledge gaps,
    /// cascading AGM / ACT-R staleness, and epistemic conflicts).
    #[must_use]
    pub fn lint(&self, now: Timestamp, cfg: LintConfig) -> LintReport {
        run_structural_lint(&self.store, now, cfg)
    }

    /// Files a synthesized answer or research dossier back into the wiki as a grounded `WikiPage`.
    pub fn file_back(&mut self, req: FileBackRequest) -> Result<FileBackOutcome> {
        file_back_synthesis(&mut self.store, req)
    }

    /// Runs iterative multi-turn hypergraph `DeepResearch` with `file:line` citations,
    /// Mermaid subgraph rendering, and optional compounding file-back.
    pub fn deep_research(
        &mut self,
        query: &str,
        tags: &[String],
        now: Timestamp,
        cfg: DeepResearchConfig,
    ) -> Result<DeepResearchDossier> {
        run_deep_research(&mut self.store, &mut self.engine, query, tags, now, cfg)
    }

    /// Runs Tarjan SCC + Kahn topological layering + subsystem decomposition over synced code modules.
    #[must_use]
    pub fn topology(&self) -> ArchitectureTopology {
        analyze_topology(&self.store, DEFAULT_COMPLEXITY_THRESHOLD)
    }

    /// Computes transitive reverse-dependency blast radius for modified files, modules, or symbols.
    #[must_use]
    pub fn impact(&self, targets: &[String], max_hops: usize) -> ImpactReport {
        analyze_impact(&self.store, targets, max_hops)
    }

    /// Computes transitive blast radius for all currently modified files reported by `git status`.
    #[must_use]
    pub fn impact_from_git(&self, repo_root: impl AsRef<Path>, max_hops: usize) -> ImpactReport {
        let changed = git_changed_files(repo_root);
        analyze_impact(&self.store, &changed, max_hops)
    }

    /// Audits all active nodes with `AgentShield` (prompt injection, secrets, hidden Unicode, unsafe commands).
    #[must_use]
    pub fn shield_scan(&self) -> ShieldReport {
        scan_store_security(&self.store)
    }

    /// Audits and automatically quarantines (`Disputed`) any active node with `Critical`/`High` security findings.
    pub fn shield_quarantine(&mut self, now: Timestamp) -> ShieldReport {
        enforce_shield_quarantine(&mut self.store, now)
    }

    /// Records or reinforces a project-scoped atomic instinct (auto-promoting to `Global` at >=2 projects).
    pub fn observe_instinct(
        &mut self,
        project_id: &str,
        domain: &str,
        trigger: &str,
        action: &str,
        now: Timestamp,
    ) -> InstinctObservationOutcome {
        observe_instinct(
            &mut self.store,
            project_id,
            domain,
            trigger,
            action,
            now,
            InstinctConfig::default(),
        )
    }

    /// Applies time-based confidence decay and prunes stale unconfirmed instincts.
    pub fn decay_instincts(&mut self, now: Timestamp, cfg: InstinctConfig) -> InstinctDecayReport {
        decay_and_prune_instincts(&mut self.store, now, cfg)
    }

    /// Clusters mature instincts in the same domain into reusable `Skill` candidates.
    pub fn evolve_instincts(
        &mut self,
        project_id: Option<&str>,
        now: Timestamp,
        cfg: InstinctConfig,
        auto_activate: bool,
    ) -> InstinctEvolveReport {
        evolve_instincts_to_skills(&mut self.store, project_id, now, cfg, auto_activate)
    }

    /// Executes a declarative knowledge & skill regression eval suite (`wiki_eval.json`).
    #[must_use]
    pub fn run_eval(&mut self, cases: &[EvalCase], now: Timestamp) -> EvalSuiteReport {
        run_eval_suite(self, cases, now)
    }

    /// Compiles a full C4 + Bottom-Up Hierarchical Markdown wiki tree (`1_OVERVIEW.md`..`7_OPERATIONS_AND_CI.md`,
    /// `4_MODULES/`, `INDEX.md`, `log.md`, `GRAPH.md`, `LINT_REPORT.md`, `wiki/`, `skills/`, `workflows/`).
    pub fn compile_wiki(
        &mut self,
        out_dir: impl AsRef<Path>,
        verbosity: WikiVerbosity,
        now: Timestamp,
    ) -> Result<CompileWikiReport> {
        io::compile_wiki_tree(&mut self.store, out_dir, verbosity, now)
    }

    /// Exports a self-contained zero-server static HTML + JSON wiki bundle (GitHub Pages ready).
    pub fn export_static_site(
        &self,
        out_dir: impl AsRef<Path>,
        now: Timestamp,
    ) -> Result<StaticSiteReport> {
        io::export_static_site(&self.store, out_dir, now)
    }

    /// Saves the hypergraph and sync manifest losslessly to a deterministic JSON snapshot.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        io::save_full_snapshot(&self.store, &self.sync_manifest, path)
    }

    /// Loads an [`AgentWiki`] (including sync manifest, episodes, log, and unresolved links).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let (store, sync_manifest) = io::load_full_snapshot(path)?;
        Ok(Self {
            store,
            engine: RetrievalEngine::default(),
            sync_manifest,
        })
    }

    /// Exports a Karpathy-style Markdown wiki + `SKILL.md` tree to `dir`.
    pub fn export_wiki(&self, dir: impl AsRef<Path>) -> Result<usize> {
        io::export_markdown_wiki(&self.store, dir)
    }
}
