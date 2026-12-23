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
    AbEvalConfig, AbEvalReport, AgentGoalReport, AspectCriticSpec, AspectCriticVerdict,
    AutoTuneConfig, AutoTuneReport, ConsolidationEvalCase, ConsolidationGuardConfig,
    ConsolidationGuardReport, CrossPageCompileReport, CurationReport, DecisionCausalTrace,
    DecisionDraft, DecisionOutcome, DecisionRecord, DialecticSyncReport, DispositionProfile,
    DreamConfig, DreamReport, DriftConfig, DriftReport, EdgeFeedbackReport,
    EnvelopeVerificationReport, EpisodeFeedback, EvalCase, EvalSuiteReport, EvolutionEvalCase,
    EvolutionTarget, ExecutionReceipt, ExternalDatasetReport, ExternalQaCase, ExternalQaEvalReport,
    FaithfulnessReport, FeedbackSummary, FileBackOutcome, FileBackRequest, ForgedReasoningVerdict,
    FrozenSessionSnapshot, GateDecision, GeneratedTestset, GepaConfig, GepaEvolutionReport,
    GovernanceRegistry, GraphShapePolicy, InstinctConfig, InstinctDecayReport,
    InstinctEvolveReport, InstinctObservationOutcome, JitRetrieveConfig, JitRetrieveResult,
    LedgerActionOutcome, LifecycleConfig, LifecycleReport, LintConfig, LintReport, LiveAbConfig,
    LiveAbReport, LiveAbTask, MemSkillEvalCase, MemSkillEvolutionReport, MemTaskScheduler,
    MentalModel, MentalModelReadResult, MetaTuneReport, MindConfig, MindScreenReport,
    MultiTurnSample, NudgeConfig, PairedObservation, PlaybookDelta, PrecedentHit,
    PreferenceOutcome, PrefetchPlan, PrivacyConfig, ProspectiveIndexReport, PublicBenchConfig,
    PublicBenchReport, PublicBenchmarkFormat, RagasEvalInput, RagasEvalReport, ReplayCase,
    RubricScale, RubricScoreReport, SanitizedText, ScheduledTaskKind, SchedulerConfig,
    ShapeValidationReport, ShieldReport, SkillEvalCase, SkillFactoryConfig, SkillFactoryReport,
    SkillLifecycleReport, SkillOptConfig, SkillOptReport, SkillPatch, SkillPublicationEnvelope,
    SleepCycleConfig, SleepCycleReport, StatePropagationReport, StaticDynamicProfile,
    StaticDynamicProfileConfig, TameConfig, TameEvaluationFeedback, TameRetrievalReport,
    TameTrustLedger, TaskDispatchReport, TaskPriority, TestsetGenConfig, TurnObservation,
    TurnReviewReport, apply_edge_feedback_weights, apply_prospective_indexing,
    approve_pending_mutation, attach_drift_edges, attach_receipt_to_node, audit_forged_reasoning,
    auto_tune_corpus, build_static_dynamic_profile, compile_mental_model, compile_source_into_wiki,
    curate_node_playbook, decay_and_prune_instincts, detect_doc_code_drift,
    enforce_shield_quarantine, evaluate_agent_goal_accuracy, evaluate_aspect_critic,
    evaluate_consolidation_candidate, evaluate_external_qa, evaluate_paired_ab,
    evaluate_public_dataset_file, evaluate_public_dataset_str, evaluate_ragas,
    evaluate_rubrics_score, evolve_instincts_to_skills, evolve_memory_policy,
    evolve_skill_from_traces, evolve_target_gepa, faithfulness_critic, file_back_synthesis,
    generate_eval_testset, ingest_locomo_json, ingest_longmemeval_jsonl, issue_execution_receipt,
    jit_retrieve_or_fallback, meta_tune_weights, mine_eval_cases_from_episodes, observe_instinct,
    optimize_skill_text, predict_next_turn, prefetch_and_pin_hot_block,
    propagate_supersession_dependencies, read_or_refresh_mental_model, record_episode_feedback,
    refresh_stale_mental_models, reject_pending_mutation, review_turn_and_nudge, rollback_mutation,
    run_dream_cycle, run_eval_suite, run_live_ab_suite, run_memory_lifecycle, run_sleep_cycle,
    run_structural_lint, sanitize_for_memory, sanitize_node_draft, scan_store_security,
    screen_retrieved_with_mind, sweep_stale_skills, sync_dialectic_blocks,
    sync_static_dynamic_blocks, synthesize_domain_skill, validate_and_promote_candidates,
    validate_graph_shape, verify_execution_receipt,
};
use crate::graph::{
    AnswerabilityReport, ArchitectureTopology, BranchDiffReport, BranchInfo, BranchMergeReport,
    BusinessTerm, CausalAnalysisReport, CausalChainConfig, CausalTrajectoryReport, CertifiedMetric,
    ChartAskResult, CherryPickReport, CoAccessConfig, CoAccessPromoteReport, CommunityConfig,
    CommunityHierarchy, CondensationReport, ConsolidationDrainReport, DEFAULT_COMPLEXITY_THRESHOLD,
    DataPointDraft, DatalogEvalReport, DatalogFact, DominatorTree, EntityResolutionConfig,
    EntityResolutionReport, EpisodeOutcome, FailureRootCauseReport, HypergraphStore, ImpactReport,
    JoinPathPlan, MemAction, MemUpsertOutcome, MemifyConfig, MemifyReport, MemoryDeriveOutcome,
    MemoryExtendOutcome, MemoryHistoryReport, MergeStrategy, MotifPattern, MotifSearchReport,
    NavChart, NodeSetSummary, PathExplanation, RetainOutcome, SemanticIngestReport, SpofReport,
    StackGraphIndex, SymbolicAnchor, TrajectoryStep, add_to_node_sets, analyze_impact,
    analyze_topology, build_attributed_community_hierarchy, chart_codebase_discovery,
    checkout_branch, cherry_pick_nodes, compute_dominators, condensation_and_cycle_breakers,
    delete_branch, derive_memory, diff_branches, drain_consolidation_queue,
    enqueue_consolidation_candidates, evaluate_datalog, extend_memory, find_motif_matches,
    find_spof, find_symbolic_anchors, fork_branch, git_changed_files, list_branches,
    list_node_sets, mem_upsert, memory_history, merge_branch, nodes_in_set, parse_datalog_rules,
    promote_co_accessed_edges, record_causal_trajectory, resolve_duplicate_entities,
    restore_expired_node, retain_data_point, retain_node, run_memify_enrichment,
    set_node_immutable, trace_causal_chains, trace_failure_root_cause, why_connected,
};
use crate::ingest::{
    AstMatch, ChunkIngestReport, ChunkerConfig, CstKind, DocumentConverterResult,
    DomainExtractionReport, DomainTemplate, GraphStanza, MarkItDown, MemReadConfig, MemReadReport,
    MerkleTree, ModalExtractionReport, NodeLineageTrace, SourceLineageImpact,
    SplitRecursivelyConfig, StanzaApplyReport, StreamInfo, SurpriseSegmentConfig,
    SurpriseSegmentReport, SyncManifest, SyncReport, SyntaxChunk, TranscriptIngestReport,
    TranscriptTurn, apply_stanzas_to_store, extract_modal_entities_from_markdown,
    extract_with_template, find_builtin_template, ingest_document_graph_rag,
    ingest_surprise_segmented_stream, ingest_transcript_text, ingest_transcript_turns,
    parse_domain_templates_yaml, read_and_ingest_file, read_and_ingest_text,
    search_directory_ast_pattern, split_recursively, sync_directory,
};
use crate::io::{
    AdoptReport, AgentFileConfig, AgentFileExport, AgentFileImportReport, AgentFileInspection,
    AttestedComputationReceipt, BinarySnapshotInfo, BodySlabInfo, CompileWikiReport,
    DoxCompileReport, DoxComplianceReport, DoxResolution, Ed25519Keypair, EmbeddingModelPreset,
    ExtractReport, HarvestReport, InlineReport, JsonValue, JuliaClient, LocalModelEmbedder,
    MemCubeExportConfig, MemCubeExportReport, MemCubeMetadata, MemCubeMountReport, MemFsConfig,
    MemFsPullReport, MemFsPushReport, MemoryEventBus, MemoryEventKind, NormalizeReport,
    OkfExportReport, OkfImportReport, OkfTrustAuditEntry, OkfTrustTier, OkfValidationReport,
    PipeExecutionReport, ProxyStats, RollbackReport, SessionCommitReport, SessionTurnInput,
    SkillPackageConfig, SkillPackageReport, SquashConfig, SquashReport, StagedFile,
    StagedProposalManifest, StaticSiteReport, WalCompactionReport, WalOp, WalReplayReport,
    WalStatus, WatchConfig, WatchState, WatchTickReport, WikiVerbosity,
    apply_okf_agent_edit_downgrade, attest_node_computation, audit_okf_trust, commit_session,
    dehydrate_store_bodies, execute_wiki_pipeline, export_agent_file, export_graph_dot,
    export_okf_bundle_with_viz, extract_section_to_file, import_agent_file, inline_markdown_link,
    inspect_agent_file, load_binary_snapshot, memfs_pull, memfs_push, normalize_markdown_workspace,
    render_memfs_system_prompt, save_binary_snapshot, squash_node_graph, write_agent_file,
    write_body_slab,
};
use crate::model::{
    AllenRelation, BiTemporal, BlockEditOp, BlockEditOutcome, CoreMemoryBlock, EdgeId, EdgeKind,
    NodeDraft, NodeId, OntologySchema, Opinion, Participant, ResolutionTier, SourceTrust,
    Timestamp,
};
use crate::retrieval::{
    AlignContextConfig, AlignedRequestReport, AutoAskReport, AutoMergeReport, BatchHydrationReport,
    CanvasDrillDown, CanvasNodeKind, CanvasStatus, CcrCache, CitationVerificationReport,
    CompressConfig, CompressedOutput, ContextPacket, ConversationTurn, DeepResearchConfig,
    DeepResearchDossier, Embedder, ExactDistanceMetric, ExactVerifyReport, ExpandedSentenceWindow,
    FacetField, FacetReport, FaqEntry, FaqHarvestReport, FaqMatch, ForestSearchResult,
    GraphRagConfig, GraphRagResult, GroupBucket, IntentClassification, LeannConfig, LeannCsrIndex,
    LeannSearchConfig, LeannSearchStats, LeannStorageStats, LogicExpr, LogicFormResult,
    MemR3Config, MemR3Result, MemoDatasetExportReport, MemoInterrogateConfig,
    MemoInterrogationReport, MemorillaConfig, MemorillaExportReport, MemorillaSlotPacket,
    MemorillaVerificationSample, MetadataFilter, PackerConfig, PageIndexBuildStats,
    PageIndexConfig, PageIndexForest, PageIndexReasonedResult, PageIndexTree, PlannedQueryResult,
    PseudoHydeExpansion, PyramidDrillDown, QueryRequest, QueryRewriteResult,
    RecognitionMemoryConfig, RecognitionMemoryReport, RetrievalEngine, RetrievalResult,
    RetrievalWeights, RewooExecutionReport, RewooPlan, ScoredNode, ScrollCursor, ScrollPage,
    SemanticCacheStats, SessionContextWindow, SessionHit, SessionSearchConfig,
    StructuredExportSchema, SubgraphConfig, SubgraphExtraction, TimelineWindow, TurboQuantConfig,
    TurboQuantIndex, TurboQuantStats, TurboSyncReport, VfsEntry, VfsGrepHit, VfsSearchConfig,
    VfsSearchResult, WorkingCanvas, XMemoryConfig, XMemoryHierarchy, XMemoryRetrieveConfig,
    XMemoryRetrieveResult, align_and_compress_llm_request, auto_ask, auto_merge_parent_sections,
    build_timeline, can_agent_read_node_rbac, classify_query_intent, compress_to_semantic_slots,
    compute_facets, drill_down_pyramid, equipped_nodes_for_agent, execute_logic_form,
    execute_rewoo_plan, expand_sentence_windows, export_memo_reflection_qa,
    export_memorilla_corpus_jsonl, export_structured_json, extract_pcst_and_paths, group_hits_by,
    harvest_faqs_from_episodes, hydrate_nodes, local_dense_embed, memo_interrogate,
    pack_context_dedup, plan_rewoo_for_query, render_mindmap_markdown, rewrite_followup_query,
    run_deep_research, run_graph_rag, run_graph_rag_cached, run_memr3, run_memr3_with_embedder,
    run_planned_ask, run_rograg, scroll_search_page, search_with_recognition_memory,
    synthesize_pseudo_hyde_expansion, verify_and_align_citations, vfs_cat, vfs_grep, vfs_ls,
    vfs_recursive_search, vfs_tree,
};

/// High-level facade combining the bi-temporal hypergraph store, sync manifest, CCR cache,
/// and cognitive engine (with persisted `Signet` governance inside `store.governance()`).
#[derive(Debug, Clone, Default)]
pub struct AgentWiki {
    /// Underlying bi-temporal attributed hypergraph (including persisted `Signet` governance & ledger).
    pub store: HypergraphStore,
    /// Stateful 5-stage retrieval, semantic, and packing engine.
    pub engine: RetrievalEngine,
    /// Incremental directory sync manifest (content hashes -> `NodeIds`).
    pub sync_manifest: SyncManifest,
    /// Content-addressed reversible `CCR` (`Headroom` `SmartCrusher`) payload cache.
    pub ccr: CcrCache,
    /// Reactive lifecycle [`MemoryEventBus`] (ring buffer, optional NDJSON sink & local webhooks).
    pub events: MemoryEventBus,
    /// Latency-budgeted 4-level priority [`MemTaskScheduler`] dispatcher (`MemOS` control plane).
    pub task_scheduler: MemTaskScheduler,
    /// Cumulative telemetry for aligned/proxied LLM context payloads (`headroom`-inspired).
    pub proxy_stats: ProxyStats,
    /// Active symbolic Mermaid short-term working canvases keyed by `session_id` (`TencentDB`-inspired).
    pub working_canvases: std::collections::BTreeMap<String, WorkingCanvas>,
    /// Endogenous `TAME` (`arXiv:2602.03224`) Executor–Evaluator dual-objective trust ledger.
    pub tame_ledger: TameTrustLedger,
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
            ccr: CcrCache::new(),
            events: MemoryEventBus::new(),
            task_scheduler: MemTaskScheduler::new(),
            proxy_stats: ProxyStats::default(),
            working_canvases: std::collections::BTreeMap::new(),
            tame_ledger: TameTrustLedger::new(),
        }
    }

    /// Read-only access to the persisted `Signet` [`GovernanceRegistry`].
    #[must_use]
    pub const fn governance(&self) -> &GovernanceRegistry {
        self.store.governance()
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

    /// Runs the 5-stage cognitive-spectral search pipeline and quietly records top co-retrieved
    /// node pairs into the PMI `CoAccessTracker` (zero revision bump / zero cache invalidation).
    pub fn search(&mut self, req: &QueryRequest) -> RetrievalResult {
        let res = self.engine.search(&self.store, req);
        if res.ranked.len() >= 2 {
            let ids: Vec<NodeId> = res.ranked.iter().take(5).map(|s| s.node_id).collect();
            self.store.record_co_access_quiet(&ids);
        }
        res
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

    /// Retrieves and packs a KV-cache-aligned context packet (`Headroom` `CacheAligner`) separating
    /// canonical stable prefix blocks before `<!-- CACHE_BREAKPOINT -->` from volatile turn items.
    pub fn pack_cache_aligned(&mut self, req: &QueryRequest, token_budget: usize) -> ContextPacket {
        self.engine.pack(
            &self.store,
            req,
            PackerConfig::with_budget_cache_aligned(token_budget),
        )
    }

    /// Retrieves and packs context using a custom [`PackerConfig`] (e.g. `LongContextReorder`).
    pub fn pack_with_config(&mut self, req: &QueryRequest, cfg: PackerConfig) -> ContextPacket {
        self.engine.pack(&self.store, req, cfg)
    }

    /// Retrieves and packs context with cross-turn deduplication (`OpenViking` `dedup_turns`),
    /// collapsing recently emitted `L1`/`L2` entries into compact 1-line `L0` reference pointers.
    pub fn pack_dedup(
        &mut self,
        req: &QueryRequest,
        token_budget: usize,
        window: &mut SessionContextWindow,
    ) -> ContextPacket {
        let res = self.engine.search(&self.store, req);
        pack_context_dedup(
            &self.store,
            &self.engine.lexical,
            &res,
            PackerConfig::with_budget(token_budget),
            req.agent_id.as_deref(),
            window,
        )
    }

    /// Deterministically canonicalizes duplicate conceptual `Entity` nodes (acronyms, corporate
    /// suffixes, singular/plural variants), rewiring incident hyperedges while preserving history.
    pub fn resolve_entities(
        &mut self,
        cfg: EntityResolutionConfig,
        now: Timestamp,
    ) -> EntityResolutionReport {
        resolve_duplicate_entities(&mut self.store, cfg, now)
    }

    /// Runs zero-LLM corpus auto-tuning (`GraphRAG` `prompt-tune` equivalent): discovers corpus
    /// hub stopwords, domain entity categories, `is_a` ontology edges, aliases, and retrieval defaults.
    pub fn auto_tune(&mut self, cfg: AutoTuneConfig, now: Timestamp) -> AutoTuneReport {
        auto_tune_corpus(&mut self.store, cfg, now)
    }

    /// Runs Two-Phase Session Commit (`OpenViking` `session commit` + `ov_wm_v2` + `memory_diff.json`):
    /// archives raw turns, writes a compressed working-memory checkpoint, distills 6-category
    /// memories via AGM `retain_node`, canonicalizes duplicate entities, and emits `memory_diff.json`.
    pub fn commit_session(
        &mut self,
        session_id: &str,
        project_scope: Option<&str>,
        turns: &[SessionTurnInput],
        diff_out_path: Option<&Path>,
        now: Timestamp,
    ) -> Result<SessionCommitReport> {
        commit_session(
            &mut self.store,
            session_id,
            project_scope,
            turns,
            diff_out_path,
            now,
        )
    }

    /// Decomposes a multi-faceted query into scope-targeted `TypedQuery` plans (`Resource`,
    /// `Memory`, `Skill`) and fuses their ranked hits under `token_budget`.
    pub fn plan_ask(
        &mut self,
        query: &str,
        agent_id: Option<&str>,
        project_scope: Option<&str>,
        token_budget: usize,
        now: Timestamp,
    ) -> Result<PlannedQueryResult> {
        run_planned_ask(self, query, agent_id, project_scope, token_budget, now)
    }

    /// Compresses a verbose raw payload (JSON, log, code, or prose) via `SmartCrusher` and caches
    /// the byte-exact original inside the reversible `CCR` store.
    pub fn compress_payload(&mut self, raw: &str, cfg: &CompressConfig) -> CompressedOutput {
        self.ccr.compress(raw, cfg)
    }

    /// Reversibly retrieves an uncompressed original payload (or filtered/sliced view) from `CCR`.
    pub fn retrieve_cached(
        &mut self,
        cache_key: &str,
        filter: Option<&str>,
        line_range: Option<(usize, usize)>,
        disk_dir: Option<&Path>,
    ) -> Option<String> {
        self.ccr.retrieve(cache_key, filter, line_range, disk_dir)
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

    /// Runs Three-Stream Doc-vs-Code drift detection (`missing_in_docs`, `missing_in_code`, `signature_mismatch`).
    #[must_use]
    pub fn detect_drift(&self, cfg: DriftConfig) -> DriftReport {
        detect_doc_code_drift(&self.store, cfg)
    }

    /// Runs Three-Stream Doc-vs-Code drift detection and attaches `DocDriftsFrom` hyperedges.
    pub fn detect_and_link_drift(
        &mut self,
        cfg: DriftConfig,
        now: Timestamp,
    ) -> (DriftReport, usize) {
        let report = detect_doc_code_drift(&self.store, cfg);
        let linked = attach_drift_edges(&mut self.store, &report, now);
        (report, linked)
    }

    /// Runs Exact Paired `McNemar`'s Test + deterministic Bootstrap 95% CI on paired A/B outcomes.
    #[must_use]
    pub fn ab_eval(observations: &[PairedObservation], cfg: AbEvalConfig) -> AbEvalReport {
        evaluate_paired_ab(observations, cfg)
    }

    /// Runs `SkillOpt` multi-epoch bounded text-space optimization on `skill_id` with tabu buffer & statistical gate.
    pub fn optimize_skill(
        &mut self,
        skill_id: NodeId,
        held_out: &[SkillEvalCase],
        extra_patches: &[SkillPatch],
        cfg: &SkillOptConfig,
        now: Timestamp,
    ) -> Result<SkillOptReport> {
        optimize_skill_text(
            &mut self.store,
            &mut self.engine,
            skill_id,
            held_out,
            extra_patches,
            cfg,
            now,
        )
    }

    /// Harvests local harness JSONL logs (read-only + `AgentShield` secret scrubbing) into episodes & instincts.
    pub fn harvest_sessions(
        &mut self,
        logs_dir: impl AsRef<Path>,
        default_project: &str,
        now: Timestamp,
    ) -> Result<HarvestReport> {
        io::harvest_harness_sessions(&mut self.store, logs_dir, default_project, now)
    }

    /// Writes non-destructive staged proposals into `<state_root>/staging/<run_id>/`.
    pub fn stage_proposals(
        state_root: impl AsRef<Path>,
        workspace_root: impl AsRef<Path>,
        run_id: &str,
        files: &[StagedFile],
        opt_report: Option<&SkillOptReport>,
        gate_passed: bool,
        now: Timestamp,
    ) -> Result<StagedProposalManifest> {
        io::stage_proposals(
            state_root,
            workspace_root,
            run_id,
            files,
            opt_report,
            gate_passed,
            now,
        )
    }

    /// Atomically backs up live files and adopts a staged proposal into `workspace_root`.
    pub fn adopt_staged(
        state_root: impl AsRef<Path>,
        workspace_root: impl AsRef<Path>,
        run_id: &str,
        force: bool,
    ) -> Result<AdoptReport> {
        io::adopt_staged_proposal(state_root, workspace_root, run_id, force)
    }

    /// Restores exact pre-adoption live files from backup for `run_id`.
    pub fn rollback_staged(
        state_root: impl AsRef<Path>,
        workspace_root: impl AsRef<Path>,
        run_id: &str,
    ) -> Result<RollbackReport> {
        io::rollback_staged_proposal(state_root, workspace_root, run_id)
    }

    /// Compiles drop-in multi-harness Agent Skill packages (Claude/Codex/Cursor/OpenCode/`llms.txt` + Router Skill).
    pub fn package_skills(
        &self,
        out_dir: impl AsRef<Path>,
        cfg: &SkillPackageConfig,
    ) -> Result<SkillPackageReport> {
        io::package_agent_skills(&self.store, out_dir, cfg)
    }

    /// Compiles a `DOX` hierarchical `AGENTS.md` contract tree (Root + `Child DOX Index` + subsystem contracts).
    pub fn compile_dox(
        &self,
        out_root: impl AsRef<Path>,
        project_name: &str,
        hard_constraints: &[String],
    ) -> Result<DoxCompileReport> {
        io::compile_dox_tree(&self.store, out_root, project_name, hard_constraints)
    }

    /// Resolves the root-to-target `DOX` `AGENTS.md` inheritance chain and detects constraint-weakening violations.
    pub fn resolve_dox(
        workspace_root: impl AsRef<Path>,
        target_rel_path: &str,
    ) -> Result<DoxResolution> {
        io::resolve_dox_chain(workspace_root, target_rel_path)
    }

    /// Verifies `DOX` `Child DOX Index` integrity, constraint floors, and post-edit DOX-pass compliance.
    pub fn verify_dox(
        workspace_root: impl AsRef<Path>,
        changed_files: &[String],
    ) -> Result<DoxComplianceReport> {
        io::verify_dox_compliance(workspace_root, changed_files)
    }

    /// Exports the hypergraph as a Git-native **Open Knowledge Format (`OKF` v0.3)** bundle.
    pub fn export_okf(
        &self,
        out_dir: impl AsRef<Path>,
        bundle_name: &str,
        now: Timestamp,
    ) -> Result<OkfExportReport> {
        io::export_okf_bundle(&self.store, out_dir, bundle_name, now)
    }

    /// Validates an `OKF` v0.3 bundle directory for conformance (`type:`, `index.md`, links, `resource:` URIs).
    pub fn validate_okf(bundle_dir: impl AsRef<Path>) -> Result<OkfValidationReport> {
        io::validate_okf_bundle(bundle_dir)
    }

    /// Imports an `OKF` v0.3 bundle directory into the hypergraph preserving `resource:` URIs and custom YAML keys.
    pub fn import_okf(
        &mut self,
        bundle_dir: impl AsRef<Path>,
        now: Timestamp,
    ) -> Result<OkfImportReport> {
        io::import_okf_bundle(&mut self.store, &mut self.sync_manifest, bundle_dir, now)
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

    /// Saves the hypergraph and sync manifest losslessly to a deterministic JSON snapshot
    /// (or directly as a compact `AWBN` v2 binary snapshot when `path` ends with `.awbin`).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let p = path.as_ref();
        if p.extension().is_some_and(|e| e == "awbin") {
            let _ = io::save_binary_snapshot(
                &self.store,
                &self.sync_manifest,
                &self.working_canvases,
                p,
            )?;
            Ok(())
        } else {
            io::save_full_snapshot(&self.store, &self.sync_manifest, p)
        }
    }

    /// Saves the JSON snapshot AND atomically refreshes a stamped companion `.awbin` v2 binary
    /// cache next to it so subsequent CLI commands and harness hooks cold-load several times faster.
    pub fn save_with_binary_cache(&self, path: impl AsRef<Path>) -> Result<()> {
        let p = path.as_ref();
        self.save(p)?;
        if p.extension().is_none_or(|e| e != "awbin") {
            let _ = io::save_companion_binary_cache(
                &self.store,
                &self.sync_manifest,
                &self.working_canvases,
                p,
            )?;
        }
        Ok(())
    }

    /// Appends a single incremental mutation to the companion WAL file in $O(1)$ time.
    pub fn append_wal(snapshot_path: impl AsRef<Path>, op: &WalOp) -> Result<usize> {
        io::append_wal_op(snapshot_path, op)
    }

    /// Inspects snapshot and companion WAL sizes and pending record counts.
    pub fn inspect_wal(snapshot_path: impl AsRef<Path>) -> Result<WalStatus> {
        io::inspect_wal(snapshot_path)
    }

    /// Atomically compacts the current in-memory state into a fresh v5 snapshot and removes the WAL.
    pub fn compact_wal(&self, snapshot_path: impl AsRef<Path>) -> Result<WalCompactionReport> {
        io::compact_wal_to_snapshot(&self.store, &self.sync_manifest, snapshot_path)
    }

    /// Loads an [`AgentWiki`] from snapshot + companion WAL and returns both the wiki and replay telemetry.
    pub fn load_with_wal(path: impl AsRef<Path>) -> Result<(Self, WalReplayReport)> {
        let (store, sync_manifest, replay) = io::load_full_with_wal(path)?;
        Ok((
            Self {
                store,
                engine: RetrievalEngine::default(),
                sync_manifest,
                ccr: CcrCache::new(),
                events: MemoryEventBus::new(),
                task_scheduler: MemTaskScheduler::new(),
                proxy_stats: ProxyStats::default(),
                working_canvases: std::collections::BTreeMap::new(),
                tame_ledger: TameTrustLedger::new(),
            },
            replay,
        ))
    }

    /// Loads an [`AgentWiki`] (including sync manifest, episodes, log, unresolved links, and any WAL tail).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let (wiki, _) = Self::load_with_wal(path)?;
        Ok(wiki)
    }

    /// Runs a single deterministic real-time watcher tick over `root`.
    pub fn watch_once(
        &mut self,
        root: impl AsRef<Path>,
        state: &mut WatchState,
        cfg: &WatchConfig,
        now: Timestamp,
    ) -> Result<WatchTickReport> {
        io::watch_once(self, root, state, cfg, now)
    }

    /// Runs paired live subprocess CLI A/B evaluation with Exact `McNemar` + Bootstrap 95% CI.
    pub fn run_live_ab(tasks: &[LiveAbTask], cfg: &LiveAbConfig) -> Result<LiveAbReport> {
        run_live_ab_suite(tasks, cfg)
    }

    /// Ingests standard `LoCoMo` multi-session conversation JSON + QA cases into bi-temporal memory.
    pub fn ingest_locomo(
        &mut self,
        raw_json: &str,
        base_ts: Timestamp,
    ) -> Result<ExternalDatasetReport> {
        ingest_locomo_json(self, raw_json, base_ts)
    }

    /// Ingests standard `LongMemEval` JSONL/JSON records into bi-temporal memory.
    pub fn ingest_longmemeval(
        &mut self,
        raw_jsonl: &str,
        base_ts: Timestamp,
    ) -> Result<ExternalDatasetReport> {
        ingest_longmemeval_jsonl(self, raw_jsonl, base_ts)
    }

    /// Evaluates external `LoCoMo` / `LongMemEval` [`ExternalQaCase`]s with abstention safety.
    #[must_use]
    pub fn eval_external_qa(
        &mut self,
        cases: &[ExternalQaCase],
        top_k: usize,
    ) -> ExternalQaEvalReport {
        evaluate_external_qa(self, cases, top_k)
    }

    /// Inserts or updates a pinned Core Memory Block (`Letta` RAM tier).
    pub fn upsert_block(&mut self, block: CoreMemoryBlock) {
        self.store.upsert_block(block);
    }

    /// Applies an atomic, `AgentShield`-guarded, optimistic-CAS edit to a Core Memory Block.
    pub fn edit_block(
        &mut self,
        label: &str,
        op: BlockEditOp,
        agent_id: Option<&str>,
        expected_version: Option<u64>,
        now: Timestamp,
    ) -> Result<BlockEditOutcome> {
        self.store
            .edit_block(label, op, agent_id, expected_version, now)
    }

    /// Sets the active declarative domain [`OntologySchema`] (`Cognee`-inspired `is_a` taxonomy).
    pub fn set_ontology(&mut self, ontology: OntologySchema) {
        self.store.set_ontology(ontology);
    }

    /// Sweeps all active/candidate nodes whose explicit TTL has elapsed by `now`.
    pub fn sweep_expired(&mut self, now: Timestamp) -> Vec<NodeId> {
        self.store.sweep_expired(now)
    }

    /// Lists entries under a `wiki://` virtual context filesystem URI.
    pub fn vfs_ls(
        &self,
        uri: &str,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> Result<Vec<VfsEntry>> {
        vfs_ls(&self.store, uri, agent_id, now)
    }

    /// Renders an indented `wiki://` virtual filesystem tree up to `max_depth`.
    pub fn vfs_tree(
        &self,
        uri: &str,
        max_depth: usize,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> Result<String> {
        vfs_tree(&self.store, uri, max_depth, agent_id, now)
    }

    /// Reads a `wiki://` URI at progressive disclosure tier `L0`, `L1`, or `L2`.
    pub fn vfs_cat(
        &self,
        uri: &str,
        tier: ResolutionTier,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> Result<String> {
        vfs_cat(&self.store, uri, tier, agent_id, now)
    }

    /// Runs case-insensitive substring grep scoped under a `wiki://` URI.
    #[must_use]
    pub fn vfs_grep(
        &self,
        scope_uri: &str,
        pattern: &str,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> Vec<VfsGrepHit> {
        vfs_grep(&self.store, scope_uri, pattern, agent_id, now)
    }

    /// Runs priority-queue Directory Recursive Retrieval over `wiki://` with an audited trajectory
    /// (stateless cold build; see [`Self::vfs_search_cached`] for sub-millisecond revision-cached search).
    #[must_use]
    pub fn vfs_search(
        &self,
        query: &str,
        scope_uri: &str,
        cfg: &VfsSearchConfig,
    ) -> VfsSearchResult {
        vfs_recursive_search(&self.store, query, scope_uri, cfg)
    }

    /// Runs priority-queue Directory Recursive Retrieval reusing `self.engine.vfs_cache`
    /// (auto-invalidated on store revision, agent ID, or TTL expiration boundaries).
    #[must_use]
    pub fn vfs_search_cached(
        &mut self,
        query: &str,
        scope_uri: &str,
        cfg: &VfsSearchConfig,
    ) -> VfsSearchResult {
        self.engine
            .vfs_cache
            .search(&self.store, query, scope_uri, cfg)
    }

    /// Intent-driven Auto-Router (`FEELING_LUCKY`-inspired): automatically selects the optimal
    /// retrieval strategy (Direct, Temporal, Procedural, `DeepResearch`, Impact, or VFS Recursive).
    pub fn ask(
        &mut self,
        query: &str,
        agent_id: Option<&str>,
        project_scope: Option<&str>,
        token_budget: usize,
        now: Timestamp,
    ) -> Result<AutoAskReport> {
        auto_ask(self, query, agent_id, project_scope, token_budget, now)
    }

    /// Exports a governed, checksummed `.memcube.json` container atomically to `out_path`.
    pub fn export_cube(
        &self,
        cfg: &MemCubeExportConfig,
        out_path: impl AsRef<Path>,
    ) -> Result<MemCubeExportReport> {
        io::export_memcube(&self.store, cfg, out_path)
    }

    /// Inspects and checksum-verifies a `.memcube.json` file without mutating state.
    pub fn inspect_cube(path: impl AsRef<Path>) -> Result<MemCubeMetadata> {
        io::inspect_memcube(path)
    }

    /// Verifies checksum, TTL, RBAC ACL & `AgentShield`, then mounts a `.memcube.json` container.
    pub fn mount_cube(
        &mut self,
        path: impl AsRef<Path>,
        requesting_agent: Option<&str>,
        now: Timestamp,
    ) -> Result<MemCubeMountReport> {
        io::mount_memcube(&mut self.store, path, requesting_agent, now)
    }

    /// `MemScheduler` next-turn Markov predictive prefetch plan (ACL & TTL enforced).
    #[must_use]
    pub fn prefetch_next_turn(
        &self,
        recent_nodes: &[NodeId],
        agent_id: Option<&str>,
        now: Timestamp,
        cfg: SchedulerConfig,
    ) -> PrefetchPlan {
        predict_next_turn(&self.store, recent_nodes, agent_id, now, cfg)
    }

    /// Predicts next-turn context and pre-warms a pinned `prefetch/hot_context` Core Memory Block.
    pub fn prefetch_pin_hot_block(
        &mut self,
        recent_nodes: &[NodeId],
        agent_id: Option<&str>,
        now: Timestamp,
        cfg: SchedulerConfig,
        max_chars: usize,
    ) -> Result<PrefetchPlan> {
        prefetch_and_pin_hot_block(&mut self.store, recent_nodes, agent_id, now, cfg, max_chars)
    }

    /// Reviews a completed agent turn for friction, retry workarounds, user corrections, tool
    /// mis-selection errors, and complex unguided wins (`Hermes` + `ReMem` proactive nudges).
    pub fn review_turn(
        &mut self,
        obs: &TurnObservation,
        cfg: NudgeConfig,
    ) -> Result<TurnReviewReport> {
        review_turn_and_nudge(&mut self.store, obs, cfg)
    }

    /// Enforces 14-day stale / 30-day archive lifecycle on unused agent-authored skills.
    pub fn sweep_stale_skills(&mut self, now: Timestamp, cfg: NudgeConfig) -> SkillLifecycleReport {
        sweep_stale_skills(&mut self.store, now, cfg)
    }

    /// Applies ACE incremental bullet deltas + `Dynamic Cheatsheet` snippets to a node without
    /// context collapse, recording the diff in the cryptographic `EvolutionLedger`.
    pub fn curate_playbook(
        &mut self,
        node_id: NodeId,
        deltas: &[PlaybookDelta],
        rationale: impl Into<String>,
        triggering_episodes: Vec<u64>,
        require_approval: bool,
        now: Timestamp,
    ) -> Result<(CurationReport, Option<u64>)> {
        curate_node_playbook(
            &mut self.store,
            node_id,
            deltas,
            rationale,
            triggering_episodes,
            require_approval,
            now,
        )
    }

    /// Runs GEPA + Darwinian Phylogenetic Pareto Evolution on a `SkillNode`, `ToolDescription`,
    /// or `CoreBlock` behind the Anti-Goodhart lock and Exact `McNemar` non-regression gate.
    pub fn evolve_gepa(
        &mut self,
        target: EvolutionTarget,
        cases: &[EvolutionEvalCase],
        cfg: &GepaConfig,
        now: Timestamp,
    ) -> Result<GepaEvolutionReport> {
        evolve_target_gepa(&mut self.store, target, cases, cfg, now)
    }

    /// Selectively rolls back a single self-improvement mutation from the `EvolutionLedger`.
    pub fn rollback_mutation(&mut self, id: u64, now: Timestamp) -> Result<LedgerActionOutcome> {
        rollback_mutation(&mut self.store, id, now)
    }

    /// Approves and applies a `Pending` self-improvement mutation from the approval queue.
    pub fn approve_mutation(&mut self, id: u64, now: Timestamp) -> Result<LedgerActionOutcome> {
        approve_pending_mutation(&mut self.store, id, now)
    }

    /// Rejects a `Pending` self-improvement mutation without mutating store content.
    pub fn reject_mutation(&mut self, id: u64, now: Timestamp) -> Result<LedgerActionOutcome> {
        reject_pending_mutation(&mut self.store, id, now)
    }

    /// Captures a `Hermes`-style Frozen Session Snapshot preserving 100% mid-session KV-cache hits.
    #[must_use]
    pub fn begin_session_snapshot(
        &self,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> FrozenSessionSnapshot {
        FrozenSessionSnapshot::capture(&self.store, agent_id, now)
    }

    /// Records a dialectic user preference signal using Subjective Logic fusion / supersession.
    pub fn observe_user_preference(
        &mut self,
        slot: &str,
        statement: &str,
        trust: SourceTrust,
        is_explicit_correction: bool,
        now: Timestamp,
    ) -> PreferenceOutcome {
        self.store.dialectic_model_mut().observe_user_preference(
            slot,
            statement,
            trust,
            is_explicit_correction,
            now,
        )
    }

    /// Syncs the dialectic model into bounded pinned `user_model` (1,375c) & `env_model` (2,200c) blocks.
    pub fn sync_dialectic_blocks(&mut self, now: Timestamp) -> Result<DialecticSyncReport> {
        sync_dialectic_blocks(&mut self.store, now)
    }

    /// Runs the unified 6-phase offline `Sleep-Time Compute` self-improvement cycle.
    pub fn run_sleep_cycle(
        &mut self,
        now: Timestamp,
        cfg: &SleepCycleConfig,
    ) -> Result<SleepCycleReport> {
        run_sleep_cycle(&mut self.store, now, cfg)
    }

    /// Sub-millisecond cross-session search over recorded episodes and optional `observations.jsonl`.
    #[must_use]
    pub fn session_search(&mut self, query: &str, cfg: &SessionSearchConfig) -> Vec<SessionHit> {
        self.engine.session_cache.search(&self.store, query, cfg)
    }

    /// Automatically mines deterministic GEPA evaluation cases from recorded execution episodes.
    #[must_use]
    pub fn mine_eval_cases_from_episodes(&self, skill_id: NodeId) -> Vec<EvolutionEvalCase> {
        mine_eval_cases_from_episodes(&self.store, skill_id)
    }

    /// Runs autonomous trace-mined GEPA evolution on a procedural `Skill` node without manual eval cases.
    pub fn evolve_skill_from_traces(
        &mut self,
        skill_id: NodeId,
        cfg: &GepaConfig,
        now: Timestamp,
    ) -> Result<Option<GepaEvolutionReport>> {
        evolve_skill_from_traces(&mut self.store, skill_id, cfg, now)
    }

    /// Ingests a long document as a **Hybrid Graph+RAG Tri-Graph** (contextual heading-aware passages
    /// + zero-LLM entity resolution + $n$-ary `MentionsEntity`/`ContainsPassage`/`NextPassage` edges).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_document_graph_rag(
        &mut self,
        title: &str,
        body: &str,
        source_path: Option<&str>,
        tags: &[String],
        project_scope: Option<&str>,
        trust: SourceTrust,
        now: Timestamp,
        cfg: ChunkerConfig,
    ) -> Result<ChunkIngestReport> {
        ingest_document_graph_rag(
            &mut self.store,
            title,
            body,
            source_path,
            tags,
            project_scope,
            trust,
            now,
            cfg,
        )
    }

    /// Builds a deterministic two-level Attributed Community Hierarchy & zero-LLM extractive reports.
    #[must_use]
    pub fn communities(
        &self,
        agent_id: Option<&str>,
        now: Timestamp,
        cfg: CommunityConfig,
    ) -> CommunityHierarchy {
        build_attributed_community_hierarchy(&self.store, agent_id, now, cfg)
    }

    /// Extracts a connected `G-Retriever` `PCST` Steiner subgraph & `PathRAG` ascending-reliability chains.
    #[must_use]
    pub fn extract_subgraph(
        &self,
        seed_prizes: &std::collections::BTreeMap<NodeId, f64>,
        agent_id: Option<&str>,
        now: Timestamp,
        cfg: SubgraphConfig,
    ) -> SubgraphExtraction {
        extract_pcst_and_paths(&self.store, seed_prizes, agent_id, now, cfg)
    }

    /// Runs unified Hybrid **Graph+RAG** retrieval (`Local` / `Global` / `Dual` / `Drift` / `Auto`)
    /// with compound sub-question decomposition, HNSW vector fusion, PCST bridges, and `PathRAG` chains.
    #[must_use]
    pub fn graph_rag(
        &mut self,
        query: &str,
        now: Timestamp,
        cfg: &GraphRagConfig,
    ) -> GraphRagResult {
        run_graph_rag(&self.store, &mut self.engine, query, now, cfg)
    }

    /// Populates the pure-`std` scalar-quantized `Int8` HNSW vector index over all active nodes
    /// using zero-dep local dense projections (or existing `Node::embedding` vectors when present).
    pub fn index_local_hnsw_vectors(&mut self, dim: usize) -> usize {
        self.engine.vector_index.clear();
        let mut count = 0_usize;
        let d = dim.max(32);
        for node in self.store.nodes() {
            if node.status != crate::model::NodeStatus::Active {
                continue;
            }
            if let Some(ref emb) = node.embedding
                && emb.len() == d
            {
                self.engine.vector_index.upsert(node.id, emb);
            } else {
                let text = format!("{}\n{}", node.title, node.content.digest);
                let v = local_dense_embed(&text, d);
                self.engine.vector_index.upsert(node.id, &v);
            }
            count += 1;
        }
        count
    }

    /// Populates the pure-`std` Extended `RaBitQ-4bit` HNSW index over all active nodes using
    /// any [`Embedder`] (such as a 4-bit [`retrieval::Model2VecModel`] or asymmetric batched
    /// [`io::LocalModelEmbedder`] talking to `llama-server --embeddings` / Ollama).
    ///
    /// Keeps memory minimal (~7× smaller than FP32) by storing vectors exclusively in packed 4-bit
    /// WHT-rotated HNSW form without duplicating FP32 embeddings onto each node.
    pub fn index_rabitq_4bit_with_embedder(&mut self, embedder: &dyn Embedder) -> usize {
        self.engine.rabitq_index.clear();
        let active_items: Vec<(NodeId, Option<String>, String)> = self
            .store
            .nodes()
            .filter(|n| n.status == crate::model::NodeStatus::Active)
            .map(|node| {
                // Omit synthetic `(t=...)` title suffixes on conversational turns so short
                // utterances aren't diluted by timestamp noise.
                if node.title.contains("(t=") {
                    (node.id, None, node.content.full.clone())
                } else {
                    (node.id, Some(node.title.clone()), node.content.full.clone())
                }
            })
            .collect();
        let batch_input: Vec<(Option<&str>, &str)> = active_items
            .iter()
            .map(|(_, t, body)| (t.as_deref(), body.as_str()))
            .collect();
        let vecs = embedder.embed_documents_batch(&batch_input);
        let mut count = 0_usize;
        for ((nid, _, _), vec_opt) in active_items.into_iter().zip(vecs) {
            if let Some(v) = vec_opt {
                self.engine.rabitq_index.upsert(nid, &v);
                count += 1;
            }
        }
        count
    }

    /// Attaches an asymmetric batched local `llama.cpp` / Ollama [`LocalModelEmbedder`]
    /// (`JinaV5Nano`, `EmbeddingGemma300m`, `Qwen3Embed06b`, `Harrier270m`, `MdbrLeafIr`, `NomicV2Moe`),
    /// loading the companion `.rq4` 4-bit `RaBitQ` HNSW binary cache in `< 5 ms` when store content
    /// and model fingerprint match (or batch-embedding & atomically saving `.rq4` otherwise).
    ///
    /// Returns `(indexed_vectors, cache_hit)`.
    pub fn attach_local_embedder(
        &mut self,
        embedder: LocalModelEmbedder,
        rq4_cache_path: Option<&Path>,
    ) -> Result<(usize, bool)> {
        let content_fp = self.store.active_content_fingerprint();
        let fp = embedder.embedder_fingerprint();
        let mut cache_hit = false;

        if let Some(path) = rq4_cache_path
            && path.exists()
            && let Ok((idx, cached_rev, cached_fp)) = retrieval::Rabitq4BitHnswIndex::load_rq4(path)
            && cached_rev == content_fp
            && cached_fp == fp
            && !idx.is_empty()
        {
            self.engine.rabitq_index = idx;
            cache_hit = true;
        }

        let count = if cache_hit {
            self.engine.rabitq_index.len()
        } else {
            let n = self.index_rabitq_4bit_with_embedder(&embedder);
            if n > 0
                && let Some(path) = rq4_cache_path
            {
                let _ = self.engine.rabitq_index.save_rq4(path, content_fp, fp);
            }
            n
        };

        self.engine.remote_embedder = Some(std::sync::Arc::new(embedder));
        Ok((count, cache_hit))
    }

    /// Attaches a **`SupersonicLabs/Julia-1`** (`llama-server` `/v1/systemone` + `/v1/rerank`)
    /// System-1 neural decision & reranking sidecar to `self.engine`.
    pub fn attach_julia_client(&mut self, client: JuliaClient) {
        self.engine.julia_client = Some(std::sync::Arc::new(client));
    }

    /// Auto-discovers and attaches configured environment-variable local models:
    /// - `AGENT_WIKI_EMBED_URL` (+ `AGENT_WIKI_EMBED_PRESET` / `AGENT_WIKI_EMBED_DIM`) for `llama.cpp`/Ollama
    /// - `AGENT_WIKI_M2V` (or sibling `model.m2v4`) for pure-`std` 4-bit `Model2Vec`
    /// - `AGENT_WIKI_JULIA_URL` for `SupersonicLabs/Julia-1` System-1 decision/rerank sidecar
    ///
    /// Returns `(attached_embedder_name, vec_count, rq4_cache_hit, julia_attached)`.
    pub fn auto_attach_env_models(
        &mut self,
        db_path: &Path,
    ) -> (Option<String>, usize, bool, bool) {
        let mut julia_attached = false;
        if let Some(jc) = JuliaClient::from_env() {
            self.attach_julia_client(jc);
            julia_attached = true;
        }
        if let Some(emb) = LocalModelEmbedder::from_env() {
            let label = format!("{} ({})", emb.preset.as_str(), emb.model);
            let rq4_path = db_path.with_extension("rq4");
            if let Ok((count, hit)) = self.attach_local_embedder(emb, Some(&rq4_path)) {
                return (Some(label), count, hit, julia_attached);
            }
        }
        if let Some((name, count, hit)) = self.auto_attach_local_model2vec(db_path) {
            return (Some(name), count, hit, julia_attached);
        }
        (None, 0, false, julia_attached)
    }

    /// Classifies `query` using the attached `Julia-1` System-1 decision sidecar when available,
    /// falling back seamlessly to deterministic [`classify_query_intent`] if offline or detached.
    #[must_use]
    pub fn classify_intent_with_julia(&self, query: &str) -> IntentClassification {
        let mut base = classify_query_intent(query);
        if let Some(ref julia) = self.engine.julia_client
            && let Ok((intent, conf)) = julia.classify_intent(query)
        {
            base.intent = intent;
            base.confidence = conf;
            base.reason = format!("Julia-1 /v1/systemone decision (p={conf:.2})");
        }
        base
    }

    /// Screens retrieved candidate nodes using deterministic `MIND` + `PoEM` checks AND, when
    /// `Julia-1` is attached, a neural `noul` injection/hijack check via `POST /v1/systemone`.
    #[must_use]
    pub fn screen_with_mind_and_julia(
        &self,
        root_intent: &str,
        candidates: &[NodeId],
        cfg: &MindConfig,
    ) -> MindScreenReport {
        let mut report = screen_retrieved_with_mind(&self.store, root_intent, candidates, cfg);
        let Some(ref julia) = self.engine.julia_client else {
            return report;
        };
        let mut kept = Vec::with_capacity(report.allowed_ids.len());
        for nid in report.allowed_ids {
            let text = self
                .store
                .node(nid)
                .map_or_else(String::new, |n| format!("{}\n{}", n.title, n.content.full));
            if let Ok((is_safe, conf)) = julia.screen_memory_safety(root_intent, &text)
                && !is_safe
                && conf >= 0.65
            {
                report.hijack_blocked += 1;
                report.blocked.push(evolve::MindScreenDecision {
                    node_id: nid,
                    allowed: false,
                    risk_score: conf,
                    reason: format!(
                        "Blocked by Julia-1 System-1 neural safety guard (p={conf:.2})"
                    ),
                });
            } else {
                kept.push(nid);
            }
        }
        report.allowed_ids = kept;
        report
    }

    /// Runs `MemR³` reflective retrieval and, when `Julia-1` is attached, verifies final evidence
    /// sufficiency via a neural `noul` decision (triggering safe abstention if insufficient).
    #[must_use]
    pub fn memr3_with_julia(
        &mut self,
        query: &str,
        now: Timestamp,
        cfg: &MemR3Config,
    ) -> MemR3Result {
        let mut res = if let Some(r) = self.engine.remote_embedder.clone() {
            run_memr3_with_embedder(&mut self.engine, &self.store, query, now, cfg, r.as_ref())
        } else if let Some(m) = self.engine.local_embedder.clone() {
            run_memr3_with_embedder(&mut self.engine, &self.store, query, now, cfg, m.as_ref())
        } else {
            run_memr3(&mut self.engine, &self.store, query, now, cfg)
        };
        if res.action != retrieval::MemR3Action::Abstain
            && let Some(ref julia) = self.engine.julia_client
        {
            let ev_summary: String = res
                .evidence
                .iter()
                .take(5)
                .filter_map(|s| self.store.node(s.node_id))
                .map(|n| format!("- {}: {}", n.title, n.content.digest))
                .collect::<Vec<_>>()
                .join("\n");
            if let Ok((sufficient, conf)) = julia.verify_evidence_sufficiency(query, &ev_summary)
                && !sufficient
                && conf >= 0.65
            {
                res.action = retrieval::MemR3Action::Abstain;
                res.abstention.should_abstain = true;
                res.abstention.reason =
                    format!("Julia-1 System-1 evidence sufficiency gate abstained (p={conf:.2})");
            }
        }
        res
    }

    /// Convenience helper listing all curated 2025–2026 low-RAM [`EmbeddingModelPreset`] specs.
    #[must_use]
    pub fn embedding_presets() -> Vec<crate::io::EmbeddingPresetSpec> {
        EmbeddingModelPreset::all()
            .iter()
            .map(|p| p.spec())
            .collect()
    }

    /// Attaches a 4-bit [`retrieval::Model2VecModel`] to `self.engine`, loading the companion
    /// `.rq4` 4-bit `RaBitQ` HNSW binary cache in `< 5 ms` when its store revision and model
    /// fingerprint match (or rebuilding & atomically saving `.rq4` otherwise).
    ///
    /// Returns `(indexed_vectors, cache_hit)`.
    pub fn attach_local_model2vec(
        &mut self,
        model: retrieval::Model2VecModel,
        rq4_cache_path: Option<&Path>,
    ) -> Result<(usize, bool)> {
        let content_fp = self.store.active_content_fingerprint();
        let fp = model2vec_fingerprint(&model);
        let mut cache_hit = false;

        if let Some(path) = rq4_cache_path
            && path.exists()
            && let Ok((idx, cached_rev, cached_fp)) = retrieval::Rabitq4BitHnswIndex::load_rq4(path)
            && cached_rev == content_fp
            && cached_fp == fp
            && idx.dim() == model.dim()
        {
            self.engine.rabitq_index = idx;
            cache_hit = true;
        }

        let count = if cache_hit {
            self.engine.rabitq_index.len()
        } else {
            let n = self.index_rabitq_4bit_with_embedder(&model);
            if let Some(path) = rq4_cache_path {
                let _ = self.engine.rabitq_index.save_rq4(path, content_fp, fp);
            }
            n
        };

        self.engine.local_embedder = Some(std::sync::Arc::new(model));
        Ok((count, cache_hit))
    }

    /// Discovers a local 4-bit `Model2Vec` model from `AGENT_WIKI_M2V` (supports `.m2v4` file or
    /// `HuggingFace` model dir) or a sibling `model.m2v4` next to `db_path`.
    #[must_use]
    pub fn discover_local_model2vec(db_path: &Path) -> Option<retrieval::Model2VecModel> {
        if let Ok(raw) = std::env::var("AGENT_WIKI_M2V") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let p = Path::new(trimmed);
                if p.is_dir() {
                    if let Ok(m) = retrieval::Model2VecModel::load_dir(p) {
                        return Some(m);
                    }
                } else if p.exists()
                    && let Ok(m) = retrieval::Model2VecModel::load_q4(p)
                {
                    return Some(m);
                }
            }
        }
        let sibling = db_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("model.m2v4");
        if sibling.exists() {
            return retrieval::Model2VecModel::load_q4(&sibling).ok();
        }
        None
    }

    /// Automatically discovers and attaches any local 4-bit `Model2Vec` model + companion `.rq4`
    /// HNSW binary cache for `db_path`. Returns `Some((model_name, vec_count, cache_hit))` if attached.
    pub fn auto_attach_local_model2vec(&mut self, db_path: &Path) -> Option<(String, usize, bool)> {
        let model = Self::discover_local_model2vec(db_path)?;
        let name = model.model_name().to_string();
        let rq4_path = db_path.with_extension("rq4");
        let (count, hit) = self.attach_local_model2vec(model, Some(&rq4_path)).ok()?;
        Some((name, count, hit))
    }

    /// Runs the `MemR³` reflective evidence-gap retrieval & in-domain abstention controller.
    #[must_use]
    pub fn memr3(&mut self, query: &str, now: Timestamp, cfg: &MemR3Config) -> MemR3Result {
        run_memr3(&mut self.engine, &self.store, query, now, cfg)
    }

    /// Runs `MemR³` reflective retrieval fused with an external/4-bit [`Embedder`].
    #[must_use]
    pub fn memr3_with_embedder(
        &mut self,
        query: &str,
        now: Timestamp,
        cfg: &MemR3Config,
        embedder: &dyn Embedder,
    ) -> MemR3Result {
        run_memr3_with_embedder(&mut self.engine, &self.store, query, now, cfg, embedder)
    }

    /// Builds a `PageIndex` vectorless hierarchical Table-of-Contents document tree from Markdown.
    #[must_use]
    pub fn pageindex_markdown(title: impl Into<String>, markdown: &str) -> PageIndexTree {
        PageIndexTree::from_markdown(title, markdown)
    }

    /// Runs 5-stage retrieval backed by the revision-, ACL-, TTL-, and numeric-guarded LRU
    /// `SemanticQueryCache` (serving exact & paraphrase hits in microseconds).
    pub fn search_cached(&mut self, req: &QueryRequest) -> RetrievalResult {
        self.engine.search_cached(&self.store, req)
    }

    /// Runs Hybrid `Graph+RAG` backed by the revision-, ACL-, TTL-, and numeric-guarded LRU
    /// `SemanticQueryCache`.
    pub fn graph_rag_cached(
        &mut self,
        query: &str,
        now: Timestamp,
        cfg: &GraphRagConfig,
    ) -> GraphRagResult {
        run_graph_rag_cached(&self.store, &mut self.engine, query, now, cfg)
    }

    /// Returns aggregate hit/miss/eviction telemetry across search and `Graph+RAG` semantic caches.
    #[must_use]
    pub fn cache_stats(&self) -> SemanticCacheStats {
        self.engine.cache_stats()
    }

    /// Evaluates an exact symbolic [`LogicExpr`] over the hypergraph (zero hallucination).
    #[must_use]
    pub fn logic_query(
        &self,
        expr: &LogicExpr,
        agent_id: Option<&str>,
        project_scope: Option<&str>,
        now: Timestamp,
    ) -> LogicFormResult {
        execute_logic_form(&self.store, expr, agent_id, project_scope, now)
    }

    /// Runs `ROGRAG` dual-path querying: exact symbolic [`LogicExpr`] first, automatically falling
    /// back to cached Hybrid `Graph+RAG` whenever symbolic bindings are empty.
    pub fn rograg_ask(
        &mut self,
        query: &str,
        explicit_expr: Option<&LogicExpr>,
        agent_id: Option<&str>,
        project_scope: Option<&str>,
        token_budget: usize,
        now: Timestamp,
    ) -> LogicFormResult {
        run_rograg(
            self,
            query,
            explicit_expr,
            agent_id,
            project_scope,
            token_budget,
            now,
        )
    }

    /// Runs the deterministic atomic-claim Faithfulness Critic against `cited_nodes` and active
    /// `ClaimKey` beliefs in the hypergraph.
    #[must_use]
    pub fn critic_verify(&self, response: &str, cited_nodes: &[NodeId]) -> FaithfulnessReport {
        let contexts: Vec<String> = cited_nodes
            .iter()
            .filter_map(|&id| {
                self.store
                    .node(id)
                    .map(|n| format!("{}. {} {}", n.title, n.content.digest, n.content.full))
            })
            .collect();
        faithfulness_critic(
            response,
            &contexts,
            Some(&self.store),
            self.engine
                .local_embedder
                .as_deref()
                .map(|m| m as &dyn Embedder),
        )
    }

    /// Evaluates a full pure-`std` `Ragas` RAG Triad + Agentic Trajectory scorecard.
    #[must_use]
    pub fn evaluate_ragas(&self, input: &RagasEvalInput) -> RagasEvalReport {
        evaluate_ragas(
            input,
            Some(&self.store),
            self.engine
                .local_embedder
                .as_deref()
                .map(|m| m as &dyn Embedder),
        )
    }

    /// Synthesizes a zero-LLM multi-category evaluation suite (`SingleHopSpecific`,
    /// `MultiHopSpecific`, `MultiHopAbstract`, `CounterfactualAbstain`) directly from the live
    /// hypergraph using `OverlapScoreBuilder` bridges and attributed communities.
    #[must_use]
    pub fn generate_eval_testset(&self, now: Timestamp, cfg: TestsetGenConfig) -> GeneratedTestset {
        generate_eval_testset(&self.store, now, cfg)
    }

    /// Builds a zero-vector `LEANN` High-Degree-Pruned CSR proximity index over all active nodes
    /// (achieving >90% storage reduction vs FP32 HNSW) using the attached 4-bit `Model2Vec`
    /// embedder if loaded or pure-`std` `local_dense_embed` otherwise.
    pub fn build_leann_index(&mut self, cfg: LeannConfig) -> LeannStorageStats {
        let emb = self
            .engine
            .local_embedder
            .as_deref()
            .map(|m| m as &dyn Embedder);
        self.engine.leann_index = LeannCsrIndex::build_from_store(&self.store, emb, cfg);
        self.engine.leann_index.storage_stats()
    }

    /// Executes `LEANN` Two-Level Search (`AQ` → `EQ`) with batched on-the-fly recomputation and
    /// optional composable [`MetadataFilter`] pre-filtering.
    pub fn search_leann(
        &mut self,
        query: &str,
        top_k: usize,
        cfg: LeannSearchConfig,
        filter: Option<&MetadataFilter>,
    ) -> (Vec<(NodeId, f64)>, LeannSearchStats) {
        if self.engine.leann_index.is_empty() && self.store.node_count() > 0 {
            let _ = self.build_leann_index(LeannConfig::default());
        }
        let emb = self.engine.local_embedder.clone();
        let store = &self.store;
        self.engine.leann_index.search_two_level(
            query,
            store,
            emb.as_deref().map(|m| m as &dyn Embedder),
            top_k,
            cfg,
            |nid| filter.is_none_or(|flt| store.node(nid).is_some_and(|n| flt.matches(n))),
        )
    }

    /// Atomically persists the compact `.leann` zero-vector CSR index keyed on active content.
    pub fn save_leann_index(&self, path: impl AsRef<Path>) -> Result<()> {
        let fp = self.store.active_content_fingerprint();
        self.engine.leann_index.save_leann(path.as_ref(), fp)
    }

    /// Loads a `.leann` binary CSR index when its content fingerprint matches `self.store`.
    /// Returns `Ok(true)` on exact cache hit, `Ok(false)` if stale.
    pub fn load_leann_index(&mut self, path: impl AsRef<Path>) -> Result<bool> {
        let (idx, cached_fp) = LeannCsrIndex::load_leann(path.as_ref())?;
        if cached_fp == self.store.active_content_fingerprint() {
            self.engine.leann_index = idx;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Converts any supported office/PDF/web/tabular/email/publishing/archive file into clean
    /// LLM-ready Markdown via the pure-`std` `MarkItDown` priority converter pipeline.
    pub fn convert_document(path: impl AsRef<Path>) -> Result<DocumentConverterResult> {
        MarkItDown::new().convert_path(path.as_ref())
    }

    /// Converts raw document bytes + [`StreamInfo`] via `MarkItDown`.
    pub fn convert_document_bytes(
        bytes: &[u8],
        info: &StreamInfo,
    ) -> Result<DocumentConverterResult> {
        MarkItDown::new().convert_bytes(bytes, info)
    }

    /// Converts a document file via `MarkItDown` and ingests its structured Markdown directly
    /// into the `Passages <-> Entities` bipartite Tri-Graph!
    pub fn ingest_converted_document(
        &mut self,
        path: impl AsRef<Path>,
        tags: &[String],
        now: Timestamp,
    ) -> Result<(DocumentConverterResult, ChunkIngestReport)> {
        let converted = MarkItDown::new().convert_path(path.as_ref())?;
        let mut all_tags = tags.to_vec();
        if !all_tags.iter().any(|t| t == &converted.format) {
            all_tags.push(converted.format.clone());
        }
        let loc = path.as_ref().to_string_lossy().replace('\\', "/");
        let rep = ingest_document_graph_rag(
            &mut self.store,
            &converted.title,
            &converted.markdown,
            Some(&loc),
            &all_tags,
            None,
            SourceTrust::CuratedWiki,
            now,
            ChunkerConfig::default(),
        )?;
        Ok((converted, rep))
    }

    /// Computes a deterministic bottom-up [`MerkleTree`] directory hash snapshot for `dir`.
    pub fn merkle_snapshot(dir: impl AsRef<Path>, prev: Option<&MerkleTree>) -> Result<MerkleTree> {
        MerkleTree::build_from_dir(dir, prev)
    }

    /// Builds or rebuilds the pure-`std` `TurboQuant` 2/4-bit Lloyd-Max + 1-bit `QJL` Byte-LUT
    /// vector index over all active nodes in `self.store`.
    pub fn build_turboquant_index(&mut self, cfg: TurboQuantConfig) -> TurboQuantStats {
        let embedder: Option<&dyn Embedder> = self
            .engine
            .local_embedder
            .as_deref()
            .map(|m| m as &dyn Embedder);
        let idx = TurboQuantIndex::build_from_store(&self.store, embedder, 128, cfg);
        let stats = idx.stats();
        self.engine.turboquant_index = idx;
        stats
    }

    /// Runs pre-filtered `TurboQuant` Byte-LUT + 1-bit `QJL` unbiased search (lazily building the
    /// index if empty).
    pub fn search_turboquant(
        &mut self,
        query: &str,
        top_k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Vec<(NodeId, f32)> {
        if self.engine.turboquant_index.is_empty() && self.store.node_count() > 0 {
            let _ = self.build_turboquant_index(TurboQuantConfig::default());
        }
        let embedder: Option<&dyn Embedder> = self
            .engine
            .local_embedder
            .as_deref()
            .map(|m| m as &dyn Embedder);
        let store = &self.store;
        self.engine
            .turboquant_index
            .search_text_filtered(query, embedder, top_k, |nid| {
                filter.is_none_or(|flt| store.node(nid).is_some_and(|n| flt.matches(n)))
            })
    }

    /// Incrementally syncs dirty `TurboQuant` `.tq` vector deltas to `path`.
    pub fn sync_turboquant_index(&mut self, path: impl AsRef<Path>) -> Result<TurboSyncReport> {
        self.engine.turboquant_index.sync_file(path)
    }

    /// Loads a `.tq` `TurboQuant` index file (tolerating truncated crash tails).
    pub fn load_turboquant_index(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.engine.turboquant_index = TurboQuantIndex::load_file(path)?;
        Ok(())
    }

    /// Computes Cooper-Harvey-Kennedy Dominators from `roots` (or auto-detected entry points if empty).
    #[must_use]
    pub fn dominators(&self, roots: &[NodeId], edge_kinds: &[EdgeKind]) -> DominatorTree {
        if roots.is_empty() {
            let topo = analyze_topology(&self.store, DEFAULT_COMPLEXITY_THRESHOLD);
            compute_dominators(&self.store, &topo.entry_points, edge_kinds)
        } else {
            compute_dominators(&self.store, roots, edge_kinds)
        }
    }

    /// Computes Tarjan Articulation Points (cut vertices) and Bridge Edges (Single Points of Failure).
    #[must_use]
    pub fn spof(&self, edge_kinds: &[EdgeKind]) -> SpofReport {
        find_spof(&self.store, edge_kinds)
    }

    /// Finds the shortest, highest-Subjective-Logic-trust path connecting `source` and `target`
    /// via Bidirectional Dijkstra.
    #[must_use]
    pub fn why_connected(
        &self,
        source: NodeId,
        target: NodeId,
        directed: bool,
        edge_kinds: &[EdgeKind],
    ) -> PathExplanation {
        why_connected(&self.store, source, target, directed, edge_kinds)
    }

    /// Computes the SCC Condensation DAG and minimal cycle-breaker feedback edges.
    #[must_use]
    pub fn condensation(&self, edge_kinds: &[EdgeKind]) -> CondensationReport {
        condensation_and_cycle_breakers(&self.store, edge_kinds)
    }

    /// Runs `VF2` typed subgraph isomorphism search for compact motif `dsl`.
    pub fn find_motif(&self, dsl: &str, max_matches: usize) -> Result<MotifSearchReport> {
        let pat = MotifPattern::parse_dsl(dsl)?;
        Ok(find_motif_matches(&self.store, &pat, max_matches))
    }

    /// Runs pure-`std` `ast-grep` structural code search across `dir`.
    pub fn ast_grep_dir(
        dir: impl AsRef<Path>,
        pattern: &str,
        inside_kind: Option<CstKind>,
        ext: Option<&str>,
        max_matches: usize,
    ) -> Result<Vec<AstMatch>> {
        search_directory_ast_pattern(dir, pattern, inside_kind, ext, max_matches)
    }

    /// Applies `tree-sitter-graph`-style declarative stanzas to `source` and wires emitted nodes/edges.
    pub fn apply_graph_stanzas(
        &mut self,
        rel_path: &str,
        source: &str,
        stanzas: &[GraphStanza],
        now: Timestamp,
    ) -> Result<StanzaApplyReport> {
        apply_stanzas_to_store(&mut self.store, rel_path, source, stanzas, now)
    }

    /// Builds a file-incremental GitHub Stack-Graph symbol-resolution index over `dir`.
    pub fn build_stack_graph(dir: impl AsRef<Path>) -> Result<StackGraphIndex> {
        let mut sg = StackGraphIndex::new();
        let _ = sg.index_directory(dir)?;
        Ok(sg)
    }

    /// Sanitizes raw text at write time, stripping `<private>...</private>` blocks and redacting
    /// leaked credentials, tokens, and PEM keys before persistence.
    #[must_use]
    pub fn sanitize_text(raw: &str, cfg: &PrivacyConfig) -> SanitizedText {
        sanitize_for_memory(raw, cfg)
    }

    /// Runs write-time privacy & credential redaction over `draft` BEFORE retaining it via AGM belief revision.
    pub fn retain_sanitized(
        &mut self,
        mut draft: NodeDraft,
        cfg: &PrivacyConfig,
    ) -> Result<(RetainOutcome, SanitizedText)> {
        let sanitized = sanitize_node_draft(&mut draft, cfg);
        let outcome = retain_node(&mut self.store, draft)?;
        Ok((outcome, sanitized))
    }

    /// Evaluates a `SHACL`-style [`GraphShapePolicy`] on `node_id` without mutating `self.store`.
    #[must_use]
    pub fn validate_shape(
        &self,
        node_id: NodeId,
        policy: &GraphShapePolicy,
        human_reviewer: Option<&str>,
    ) -> ShapeValidationReport {
        validate_graph_shape(&self.store, node_id, policy, human_reviewer)
    }

    /// Publishes and certifies a skill node into a JCS-canonicalized, `HMAC-SHA256`-signed,
    /// RFC 6962 Merkle-anchored [`SkillPublicationEnvelope`] with W3C `PROV-O` lineage
    /// (persisted inside `self.store.governance()`).
    pub fn certify_skill(
        &mut self,
        node_id: NodeId,
        logical_id: impl Into<String>,
        policy: &GraphShapePolicy,
        signing_key: &[u8],
        human_reviewer: Option<&str>,
        now: Timestamp,
    ) -> Result<SkillPublicationEnvelope> {
        let mut gov = std::mem::take(self.store.governance_mut());
        let res = gov.publish_and_certify(
            &self.store,
            node_id,
            logical_id,
            policy,
            signing_key,
            human_reviewer,
            now,
        );
        self.store.set_governance(gov);
        if let Ok(ref env) = res {
            let branch = self.store.branches().active_branch.clone();
            self.events.emit(
                MemoryEventKind::SkillCertified,
                branch,
                Some(node_id),
                format!("certified `{}` v{}", env.logical_id, env.version),
                now,
            );
        }
        res
    }

    /// Publishes and certifies a skill node using asymmetric RFC 8032 **Ed25519** signing
    /// (public-key verifiable without sharing signing secrets!).
    pub fn certify_skill_ed25519(
        &mut self,
        node_id: NodeId,
        logical_id: impl Into<String>,
        policy: &GraphShapePolicy,
        keypair: &Ed25519Keypair,
        human_reviewer: Option<&str>,
        now: Timestamp,
    ) -> Result<SkillPublicationEnvelope> {
        let mut gov = std::mem::take(self.store.governance_mut());
        let res = gov.publish_and_certify_ed25519(
            &self.store,
            node_id,
            logical_id,
            policy,
            keypair,
            human_reviewer,
            now,
        );
        self.store.set_governance(gov);
        if let Ok(ref env) = res {
            let branch = self.store.branches().active_branch.clone();
            self.events.emit(
                MemoryEventKind::SkillCertified,
                branch,
                Some(node_id),
                format!("certified `{}` v{} (ed25519)", env.logical_id, env.version),
                now,
            );
        }
        res
    }

    /// Executes the instant kill-switch revocation cascade for `logical_id` (optionally specific `version`),
    /// archiving the hypergraph node and anchoring a signed revocation event in the persisted RFC 6962 log.
    pub fn revoke_skill(
        &mut self,
        logical_id: &str,
        version: Option<u32>,
        reason: &str,
        revoker: &str,
        signing_key: &[u8],
        now: Timestamp,
    ) -> Result<usize> {
        let mut gov = std::mem::take(self.store.governance_mut());
        let res = gov.revoke_skill(
            &mut self.store,
            logical_id,
            version,
            reason,
            revoker,
            signing_key,
            now,
        );
        self.store.set_governance(gov);
        if let Ok(cnt) = res
            && cnt > 0
        {
            let branch = self.store.branches().active_branch.clone();
            self.events.emit(
                MemoryEventKind::SkillRevoked,
                branch,
                None,
                format!("revoked `{logical_id}` ({cnt} version(s)): {reason}"),
                now,
            );
        }
        res
    }

    /// Cryptographically verifies an `HMAC-SHA256`-signed [`SkillPublicationEnvelope`]
    /// (SHA-256 digest, `HMAC-SHA256`, RFC 6962 Merkle inclusion proof, and live revocation status).
    #[must_use]
    pub fn verify_publication(
        &self,
        env: &SkillPublicationEnvelope,
        signing_key: &[u8],
    ) -> EnvelopeVerificationReport {
        self.store
            .governance()
            .verify_envelope(&self.store, env, signing_key)
    }

    /// Public-key-only RFC 8032 **Ed25519** verification of a [`SkillPublicationEnvelope`]
    /// (zero shared secrets required!).
    #[must_use]
    pub fn verify_publication_ed25519(
        &self,
        env: &SkillPublicationEnvelope,
        expected_public_key_hex: Option<&str>,
    ) -> EnvelopeVerificationReport {
        self.store
            .governance()
            .verify_envelope_ed25519(&self.store, env, expected_public_key_hex)
    }

    /// Builds a chronological `before` / `anchor` / `after` neighborhood timeline around `anchor_id`,
    /// following `NextPassage` chains and `tx_from` timestamps while enforcing RBAC ACLs and TTL.
    #[must_use]
    pub fn timeline(
        &self,
        anchor_id: NodeId,
        before_n: usize,
        after_n: usize,
        agent_id: Option<&str>,
        project_scope: Option<&str>,
        now: Timestamp,
    ) -> TimelineWindow {
        build_timeline(
            &self.store,
            anchor_id,
            before_n,
            after_n,
            agent_id,
            project_scope,
            now,
        )
    }

    /// Step 3 of the progressive retrieval workflow (`search` -> `timeline` -> `get_nodes`):
    /// batch-hydrates full `L2` bodies, provenance, and immediate neighbors for selected node IDs
    /// while enforcing RBAC ACL, TTL, revocation, and `project_scope` isolation.
    #[must_use]
    pub fn get_nodes(
        &self,
        ids: &[NodeId],
        agent_id: Option<&str>,
        project_scope: Option<&str>,
        now: Timestamp,
    ) -> BatchHydrationReport {
        hydrate_nodes(&self.store, ids, agent_id, project_scope, now)
    }

    /// Forks a new copy-on-write memory branch from the active branch (`axonio-sdk`-inspired).
    pub fn fork_branch(
        &mut self,
        name: &str,
        description: impl Into<String>,
        now: Timestamp,
    ) -> Result<BranchInfo> {
        let info = fork_branch(&mut self.store, name, description, now)?;
        self.events.emit(
            MemoryEventKind::BranchForked,
            info.name.clone(),
            None,
            format!(
                "forked branch `{}` from `{}`",
                info.name,
                info.parent.as_deref().unwrap_or("main")
            ),
            now,
        );
        Ok(info)
    }

    /// Checks out an existing copy-on-write memory branch into the live store.
    pub fn checkout_branch(&mut self, name: &str, now: Timestamp) -> Result<BranchInfo> {
        checkout_branch(&mut self.store, name, now)
    }

    /// Lists all memory branches (including the active live branch).
    #[must_use]
    pub fn list_branches(&self) -> Vec<BranchInfo> {
        list_branches(&self.store)
    }

    /// Deletes a non-active, non-`main` memory branch.
    pub fn delete_branch(&mut self, name: &str) -> Result<()> {
        delete_branch(&mut self.store, name)
    }

    /// Computes a structural node/edge/claim diff between `base` and `head` branches.
    pub fn diff_branches(&self, base: &str, head: &str) -> Result<BranchDiffReport> {
        diff_branches(&self.store, base, head)
    }

    /// 3-way epistemic AGM merge of `source_branch` into the currently active branch.
    pub fn merge_branch(
        &mut self,
        source_branch: &str,
        strategy: MergeStrategy,
        now: Timestamp,
    ) -> Result<BranchMergeReport> {
        let report = merge_branch(&mut self.store, source_branch, strategy, now)?;
        self.events.emit(
            MemoryEventKind::BranchMerged,
            report.target_branch.clone(),
            None,
            format!(
                "merged `{}` -> `{}` (+{} added, ~{} updated, {} conflicts, {} immutable protected)",
                report.source_branch,
                report.target_branch,
                report.nodes_added,
                report.nodes_updated,
                report.conflicts_resolved,
                report.immutable_protected
            ),
            now,
        );
        Ok(report)
    }

    /// Selectively cherry-picks specific nodes + their `Evidence`/`Supports` grounding subgraphs
    /// from `source_branch` onto the currently active branch.
    pub fn cherry_pick(
        &mut self,
        source_branch: &str,
        node_ids: &[NodeId],
        now: Timestamp,
    ) -> Result<CherryPickReport> {
        cherry_pick_nodes(&mut self.store, source_branch, node_ids, now)
    }

    /// Idempotent `mem0`-style memory upsert (`ADD`/`UPDATE`/`DELETE`/`NOOP`/`BLOCKED_IMMUTABLE`).
    pub fn mem_upsert(
        &mut self,
        draft: NodeDraft,
        target_id: Option<NodeId>,
        delete: bool,
        now: Timestamp,
    ) -> Result<MemUpsertOutcome> {
        let outcome = mem_upsert(&mut self.store, draft, target_id, delete, now)?;
        let branch = self.store.branches().active_branch.clone();
        let ev_kind = match outcome.action {
            MemAction::Add => MemoryEventKind::MemoryAdded,
            MemAction::Update => MemoryEventKind::MemoryUpdated,
            MemAction::Delete => MemoryEventKind::MemoryDeleted,
            MemAction::Noop => MemoryEventKind::MemoryNoop,
            MemAction::BlockedImmutable => MemoryEventKind::ConflictDetected,
        };
        self.events.emit(
            ev_kind,
            branch,
            (outcome.node_id.raw() > 0).then_some(outcome.node_id),
            format!("{}: {}", outcome.action.as_str(), outcome.reason),
            now,
        );
        Ok(outcome)
    }

    /// Reconstructs the chronological version lineage and line-level diff trail for `node_id`.
    #[must_use]
    pub fn memory_history(&self, node_id: NodeId) -> MemoryHistoryReport {
        memory_history(&self.store, node_id)
    }

    /// Locks or unlocks `immutable` write-protection on `node_id`.
    pub fn set_immutable(&mut self, node_id: NodeId, immutable: bool) -> bool {
        set_node_immutable(&mut self.store, node_id, immutable)
    }

    /// Restores an expired or archived node without re-ingesting (optionally setting a new TTL).
    pub fn restore_expired(
        &mut self,
        node_id: NodeId,
        new_expires_at: Option<Timestamp>,
        now: Timestamp,
    ) -> bool {
        restore_expired_node(&mut self.store, node_id, new_expires_at, now)
    }

    /// Records a co-retrieved / co-hydrated node batch into the PMI [`CoAccessTracker`](crate::graph::CoAccessTracker).
    pub fn record_co_access(&mut self, ids: &[NodeId]) {
        self.store.record_co_access_quiet(ids);
    }

    /// Promotes recurring PMI-validated co-accessed node pairs into `EdgeKind::CoAccessed` edges.
    pub fn promote_co_access(
        &mut self,
        cfg: &CoAccessConfig,
        now: Timestamp,
    ) -> CoAccessPromoteReport {
        let report = promote_co_accessed_edges(&mut self.store, cfg, now);
        if report.edges_created > 0 || report.edges_strengthened > 0 {
            let branch = self.store.branches().active_branch.clone();
            self.events.emit(
                MemoryEventKind::CoAccessPromoted,
                branch,
                None,
                format!(
                    "+{} CoAccessed edges (~{} strengthened, {} hubs suppressed)",
                    report.edges_created, report.edges_strengthened, report.hub_pairs_suppressed
                ),
                now,
            );
        }
        report
    }

    /// Scans active peers for near-duplicates / claim conflicts with `node_id` and queues them in $O(k)$.
    pub fn enqueue_consolidation(
        &mut self,
        node_id: NodeId,
        dup_threshold: f64,
        now: Timestamp,
    ) -> usize {
        enqueue_consolidation_candidates(&mut self.store, node_id, dup_threshold, now)
    }

    /// Drains the write-time `ConsolidationQueue` in $O(Q)$, fusing duplicates & flagging conflicts
    /// while respecting `immutable` locks.
    pub fn drain_consolidation(&mut self, now: Timestamp) -> ConsolidationDrainReport {
        drain_consolidation_queue(&mut self.store, now)
    }

    /// Registers a persisted custom domain category with keywords for zero-LLM auto-classification.
    pub fn register_custom_category(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        keywords: Vec<String>,
    ) {
        self.store
            .custom_categories_mut()
            .register(name, description, keywords);
    }

    /// Exports knowledge matching a declarative [`StructuredExportSchema`] as deterministic JSON.
    #[must_use]
    pub fn export_structured(
        &self,
        schema: &StructuredExportSchema,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> io::JsonValue {
        export_structured_json(&self.store, schema, agent_id, now)
    }

    /// Records a hash-pinned, self-invalidating navigational codebase chart (`capn-hook`-inspired)
    /// bound to repo-relative SHA-256 file digests and optional `ast-grep` CST symbol anchors.
    #[allow(clippy::too_many_arguments)]
    pub fn chart_discovery(
        &mut self,
        workspace_root: impl AsRef<Path>,
        question: &str,
        files: &[String],
        details: &str,
        symbols: &[String],
        tags: Vec<String>,
        now: Timestamp,
    ) -> Result<NavChart> {
        chart_codebase_discovery(
            &mut self.store,
            workspace_root.as_ref(),
            question,
            files,
            details,
            symbols,
            tags,
            now,
        )
    }

    /// Queries hash-pinned navigational charts against `workspace_root`, automatically hiding any
    /// chart whose backing files changed and auto-restoring charts when hashes match again.
    pub fn ask_charts(
        &mut self,
        workspace_root: impl AsRef<Path>,
        query: &str,
        top_k: usize,
        allow_symbol_intact: bool,
    ) -> ChartAskResult {
        self.store
            .charts_mut()
            .ask(workspace_root.as_ref(), query, top_k, allow_symbol_intact)
    }

    /// Removes stale navigational charts whose backing files no longer match `workspace_root`.
    pub fn prune_stale_charts(
        &mut self,
        workspace_root: impl AsRef<Path>,
        allow_symbol_intact: bool,
    ) -> usize {
        self.store
            .charts_mut()
            .prune_stale(workspace_root.as_ref(), allow_symbol_intact)
    }

    /// Aligns & live-zone-compresses an OpenAI/Anthropic JSON chat-completion payload using
    /// `headroom`-style Tool-Schema `CacheAligner` + System-Prefix stabilization + reversible `CCR`.
    pub fn align_llm_request(
        &mut self,
        req_json: &io::JsonValue,
        cfg: &AlignContextConfig,
    ) -> AlignedRequestReport {
        let rep = align_and_compress_llm_request(req_json, &mut self.ccr, cfg);
        self.proxy_stats.requests_total += 1;
        self.proxy_stats.raw_tokens_total += rep.raw_tokens;
        self.proxy_stats.aligned_tokens_total += rep.aligned_tokens;
        self.proxy_stats.tools_sorted_total += rep.tools_sorted;
        self.proxy_stats.volatile_stabilized_total += rep.volatile_tokens_stabilized;
        if rep.tokens_saved > 0 || rep.live_zone_messages_compressed > 0 {
            self.proxy_stats.requests_compressed += 1;
        }
        rep
    }

    /// Exports an `OKF` v0.3 bundle AND emits a standalone zero-dependency interactive `viz.html` explorer.
    pub fn export_okf_with_viz(
        &self,
        out_dir: impl AsRef<Path>,
        bundle_name: &str,
        now: Timestamp,
    ) -> Result<OkfExportReport> {
        export_okf_bundle_with_viz(&self.store, out_dir, bundle_name, now)
    }

    /// Audits `OKF` v0.3 derived trust tiers and soft `stale_after` freshness across active nodes.
    #[must_use]
    pub fn audit_okf_trust(&self, now: Timestamp) -> Vec<OkfTrustAuditEntry> {
        audit_okf_trust(&self.store, now)
    }

    /// Applies the `OKF` v0.3 automatic trust-tier downgrade when an AI agent edits a `HumanReviewed` node.
    pub fn downgrade_okf_agent_edit(
        &mut self,
        node_id: NodeId,
        agent_id: &str,
        now: Timestamp,
    ) -> Result<OkfTrustTier> {
        apply_okf_agent_edit_downgrade(&mut self.store, node_id, agent_id, now)
    }

    /// Verifies an `OKF` v0.3 `Attested Computation` node against `actual_output` and records its
    /// cryptographic SHA-256 (and optional Ed25519) execution receipt.
    pub fn attest_okf_computation(
        &mut self,
        node_id: NodeId,
        actual_output: &str,
        attester_id: &str,
        keypair: Option<&Ed25519Keypair>,
        now: Timestamp,
    ) -> Result<AttestedComputationReceipt> {
        attest_node_computation(
            &mut self.store,
            node_id,
            actual_output,
            attester_id,
            keypair,
            now,
        )
    }

    /// Runs one deterministic 3-tier `MemLifecycle` (`WorkingL1 <-> LongTermL2 <-> ActivationL3`)
    /// promotion/demotion sweep and pins hot L3 invariants into Core Memory Block `lifecycle/activation_l3`.
    pub fn run_lifecycle(&mut self, cfg: LifecycleConfig, now: Timestamp) -> LifecycleReport {
        run_memory_lifecycle(&mut self.store, cfg, now)
    }

    /// Enqueues a priority maintenance/prefetch task onto the latency-budgeted `MemTaskScheduler`.
    pub fn schedule_task(
        &mut self,
        priority: TaskPriority,
        kind: ScheduledTaskKind,
        now: Timestamp,
    ) -> u64 {
        self.task_scheduler.enqueue(priority, kind, now)
    }

    /// Executes highest-priority queued `MemTaskScheduler` tasks within `max_budget_us` microseconds.
    pub fn drain_scheduled_tasks(
        &mut self,
        max_budget_us: u64,
        now: Timestamp,
    ) -> TaskDispatchReport {
        self.task_scheduler
            .drain_budgeted(&mut self.store, max_budget_us, now)
    }

    /// Unified multi-modal `MemReader` ingestion over raw text (auto-detects transcript / tool dump / code / prose).
    pub fn mem_read_text(
        &mut self,
        title: &str,
        raw: &str,
        cfg: &MemReadConfig,
        now: Timestamp,
    ) -> Result<MemReadReport> {
        read_and_ingest_text(&mut self.store, &mut self.ccr, title, raw, cfg, now)
    }

    /// Unified multi-modal `MemReader` ingestion over any file path (Office/PDF via `MarkItDown`, or code/logs/prose).
    pub fn mem_read_file(
        &mut self,
        path: impl AsRef<Path>,
        cfg: &MemReadConfig,
        now: Timestamp,
    ) -> Result<MemReadReport> {
        read_and_ingest_file(&mut self.store, &mut self.ccr, path, cfg, now)
    }

    /// `CocoInsight`-style reverse lookup tracing any derived node back to its tracked source origin(s).
    #[must_use]
    pub fn inspect_node_lineage(&self, node_id: NodeId) -> NodeLineageTrace {
        self.store
            .lineage()
            .inspect_node_lineage(&self.store, node_id)
    }

    /// `CocoInsight`-style forward lookup previewing exclusive vs shared nodes owned by `source_key`.
    #[must_use]
    pub fn preview_source_impact(&self, source_key: &str) -> SourceLineageImpact {
        self.store.lineage().preview_source_impact(source_key)
    }

    /// `CocoIndex`-style syntax-aware recursive code/prose splitter returning memo-keyed chunks.
    #[must_use]
    pub fn split_recursively(
        source: &str,
        is_code: bool,
        cfg: &SplitRecursivelyConfig,
    ) -> Vec<SyntaxChunk> {
        split_recursively(source, is_code, cfg)
    }

    /// Attaches `node_id` to one or more materialized `Cognee` `NodeSet`s (`EdgeKind::BelongsToSet`).
    pub fn add_to_node_sets(
        &mut self,
        node_id: NodeId,
        sets: &[String],
        now: Timestamp,
    ) -> Result<usize> {
        add_to_node_sets(&mut self.store, node_id, sets, now)
    }

    /// Lists all materialized `Cognee` `NodeSet`s and their active member counts.
    #[must_use]
    pub fn list_node_sets(&self) -> Vec<NodeSetSummary> {
        list_node_sets(&self.store)
    }

    /// Returns all active member `NodeId`s attached to `set_name`.
    #[must_use]
    pub fn nodes_in_set(&self, set_name: &str) -> std::collections::BTreeSet<NodeId> {
        nodes_in_set(&self.store, set_name)
    }

    /// Retains a typed `Cognee` `DataPoint` with field-selective `index_fields` & `NodeSet` links.
    pub fn retain_data_point(
        &mut self,
        dp: DataPointDraft,
        now: Timestamp,
    ) -> Result<(RetainOutcome, usize)> {
        retain_data_point(&mut self.store, dp, now)
    }

    /// Applies `Cognee`-style dynamic retrieval `feedback_weight` updates to traversed hyperedges.
    pub fn apply_edge_feedback(
        &mut self,
        useful_nodes: &[NodeId],
        retrieved_nodes: &[NodeId],
        outcome: EpisodeOutcome,
        learning_rate: f64,
    ) -> EdgeFeedbackReport {
        apply_edge_feedback_weights(
            &mut self.store,
            useful_nodes,
            retrieved_nodes,
            outcome,
            learning_rate,
        )
    }

    /// Runs `Cognee`-style `memify` / `improve()` enrichment (`CodingRules` distillation + weak-edge pruning).
    pub fn memify(&mut self, cfg: &MemifyConfig, now: Timestamp) -> Result<MemifyReport> {
        run_memify_enrichment(&mut self.store, cfg, now)
    }

    /// Projects live hypergraph state to a bi-directional Git-backed `Letta` `MemFS` directory.
    pub fn memfs_push(&self, dir: impl AsRef<Path>, cfg: &MemFsConfig) -> Result<MemFsPushReport> {
        memfs_push(&self.store, dir, cfg)
    }

    /// Pulls human/agent edits from a `Letta` `MemFS` directory back into the hypergraph (Shield + immutable + OKF guarded).
    pub fn memfs_pull(
        &mut self,
        dir: impl AsRef<Path>,
        cfg: &MemFsConfig,
        now: Timestamp,
    ) -> Result<MemFsPullReport> {
        memfs_pull(&mut self.store, dir, cfg, now)
    }

    /// Renders the progressive system prompt payload (`system/` bodies + `reference/` signpost) from `MemFS`.
    pub fn memfs_prompt(dir: impl AsRef<Path>) -> Result<String> {
        render_memfs_system_prompt(dir)
    }

    /// Exports a portable, SHA-256-checksummed `Letta` `.af` Agent File bundle in memory.
    pub fn export_agent_file(
        &self,
        cfg: &AgentFileConfig,
        now: Timestamp,
    ) -> Result<AgentFileExport> {
        export_agent_file(&self.store, cfg, now)
    }

    /// Exports and writes a portable `Letta` `.af` Agent File bundle to disk.
    pub fn write_agent_file(
        &self,
        path: impl AsRef<Path>,
        cfg: &AgentFileConfig,
        now: Timestamp,
    ) -> Result<AgentFileExport> {
        write_agent_file(&self.store, path, cfg, now)
    }

    /// Inspects a `.af` Agent File JSON payload (checksum + `AgentShield` dry run).
    pub fn inspect_agent_file(raw_json: &str) -> Result<AgentFileInspection> {
        inspect_agent_file(raw_json)
    }

    /// Verifies and imports a portable `.af` Agent File JSON bundle into the store.
    pub fn import_agent_file(
        &mut self,
        raw_json: &str,
        now: Timestamp,
    ) -> Result<AgentFileImportReport> {
        import_agent_file(&mut self.store, raw_json, now)
    }

    /// Exports a Karpathy-style Markdown wiki + `SKILL.md` tree to `dir`.
    pub fn export_wiki(&self, dir: impl AsRef<Path>) -> Result<usize> {
        io::export_markdown_wiki(&self.store, dir)
    }

    /// Expands a root wiki node and its linked subgraph up to `cfg.max_depth` into one flat,
    /// heading-shifted Markdown document (`iwe-org/iwe` `squash`).
    pub fn squash_node(&self, root_id: NodeId, cfg: &SquashConfig) -> Result<SquashReport> {
        squash_node_graph(&self.store, root_id, cfg)
    }

    /// Exports active hypergraph nodes & edges to standard Graphviz DOT syntax (`iwe export dot`).
    #[must_use]
    pub fn export_graph_dot(&self, max_nodes: usize) -> String {
        export_graph_dot(&self.store, max_nodes)
    }

    /// Extracts a Markdown section headed by `heading` into `new_rel_path` with promoted headings (`iwe extract`).
    pub fn extract_markdown_section(
        source_path: impl AsRef<Path>,
        heading: &str,
        new_rel_path: &str,
    ) -> Result<ExtractReport> {
        extract_section_to_file(source_path, heading, new_rel_path)
    }

    /// Inlines a linked Markdown document directly into `source_path` with depth-adjusted headings (`iwe inline`).
    pub fn inline_markdown_link(
        source_path: impl AsRef<Path>,
        link_target: &str,
        delete_target: bool,
    ) -> Result<InlineReport> {
        inline_markdown_link(source_path, link_target, delete_target)
    }

    /// Normalizes Markdown headings, spacing, and link formatting across a directory (`iwe normalize`).
    pub fn normalize_markdown_workspace(dir: impl AsRef<Path>) -> Result<NormalizeReport> {
        normalize_markdown_workspace(dir)
    }

    /// Gets or creates a symbolic Mermaid [`WorkingCanvas`] for `session_id`.
    pub fn canvas_mut(
        &mut self,
        session_id: &str,
        goal: &str,
        now: Timestamp,
    ) -> &mut WorkingCanvas {
        self.working_canvases
            .entry(session_id.to_string())
            .or_insert_with(|| WorkingCanvas::new(session_id, goal, now))
    }

    /// Appends a step to `session_id`'s [`WorkingCanvas`], offloading verbose `raw_payload` to `self.ccr`.
    #[allow(clippy::too_many_arguments)]
    pub fn canvas_record_step(
        &mut self,
        session_id: &str,
        goal: &str,
        kind: CanvasNodeKind,
        status: CanvasStatus,
        summary: &str,
        raw_payload: Option<&str>,
        parent_id: Option<&str>,
        edge_label: Option<&str>,
        linked_node_id: Option<NodeId>,
        now: Timestamp,
    ) -> String {
        let canvas = self
            .working_canvases
            .entry(session_id.to_string())
            .or_insert_with(|| WorkingCanvas::new(session_id, goal, now));
        canvas
            .record_step(
                &mut self.ccr,
                kind,
                status,
                summary,
                raw_payload,
                parent_id,
                edge_label,
                linked_node_id,
                now,
            )
            .id
            .clone()
    }

    /// White-box drill-down from any symbolic canvas node back to exact verbatim raw `CcrCache` evidence.
    pub fn canvas_drill_down(
        &mut self,
        session_id: &str,
        canvas_node_id: &str,
        filter: Option<&str>,
        line_range: Option<(usize, usize)>,
        disk_dir: Option<&Path>,
    ) -> Option<CanvasDrillDown> {
        let canvas = self.working_canvases.get(session_id)?;
        canvas.drill_down(
            &mut self.ccr,
            Some(&self.store),
            canvas_node_id,
            filter,
            line_range,
            disk_dir,
        )
    }

    /// Evaluates whether `agent_id` may read `node_id` under `AccessPolicy` + enterprise `TeamRegistry` RBAC.
    #[must_use]
    pub fn can_agent_read_node(&self, agent_id: Option<&str>, node_id: NodeId) -> bool {
        self.store
            .node(node_id)
            .is_some_and(|n| can_agent_read_node_rbac(&self.store, self.store.teams(), agent_id, n))
    }

    /// Returns all active nodes equipped to `agent_id` via Fixed Asset Bindings & team-shared `NodeSet`s.
    #[must_use]
    pub fn equipped_nodes_for_agent(&self, agent_id: &str) -> Vec<NodeId> {
        equipped_nodes_for_agent(&self.store, self.store.teams(), agent_id)
    }

    /// Runs 4-layer progressive pyramid drill-down (`L3 Persona/Core -> L2 Scenario -> L1 Atom -> L0 Raw/CCR`).
    pub fn drill_down_pyramid(
        &mut self,
        anchor_id: NodeId,
        agent_id: Option<&str>,
        disk_dir: Option<&Path>,
    ) -> Option<PyramidDrillDown> {
        drill_down_pyramid(
            &self.store,
            self.store.teams(),
            Some(&mut self.ccr),
            anchor_id,
            agent_id,
            disk_dir,
        )
    }

    /// Builds a corpus-wide multi-document [`PageIndexForest`] from all active structured documents.
    #[must_use]
    pub fn build_pageindex_forest(
        &self,
        project_scope: Option<&str>,
        node_set: Option<&str>,
    ) -> PageIndexForest {
        PageIndexForest::from_store(&self.store, project_scope, node_set)
    }

    /// Runs two-stage beam-pruned vectorless [`PageIndexForest`] search across all ingested documents.
    #[must_use]
    pub fn search_pageindex_forest(
        &self,
        query: &str,
        top_docs: usize,
        top_k: usize,
        token_budget: usize,
        project_scope: Option<&str>,
        node_set: Option<&str>,
    ) -> ForestSearchResult {
        let forest = self.build_pageindex_forest(project_scope, node_set);
        forest.search(query, top_docs, top_k, token_budget)
    }

    /// Incrementally compiles a new raw source across all related `WikiPage`/`Entity` nodes,
    /// weaving `[[source]]` cross-references and flagging explicit contradictions (`OpenKB`-inspired).
    pub fn compile_source_into_wiki(
        &mut self,
        title: &str,
        body: &str,
        source_loc: Option<&str>,
        project_scope: Option<&str>,
        now: Timestamp,
    ) -> Result<CrossPageCompileReport> {
        compile_source_into_wiki(&mut self.store, title, body, source_loc, project_scope, now)
    }

    /// Compiles a `NodeSet` or topic neighborhood directly into an `AgentShield`-clean, `SHACL`-compliant
    /// `SKILL.md` node even with zero prior episodes (`OpenKB` Knowledge-to-Skill Factory).
    pub fn synthesize_domain_skill(
        &mut self,
        topic_or_nodeset: &str,
        skill_title: &str,
        cfg: &SkillFactoryConfig,
        now: Timestamp,
    ) -> Result<SkillFactoryReport> {
        synthesize_domain_skill(&mut self.store, topic_or_nodeset, skill_title, cfg, now)
    }

    /// Saves the complete wiki (`HypergraphStore`, `SyncManifest`, and active `WorkingCanvas`es)
    /// into a compact, string-interned, SHA-256-checksummed `.awbin` binary snapshot.
    pub fn save_binary(&self, path: impl AsRef<Path>) -> Result<BinarySnapshotInfo> {
        save_binary_snapshot(
            &self.store,
            &self.sync_manifest,
            &self.working_canvases,
            path,
        )
    }

    /// Loads an [`AgentWiki`] from a SHA-256-checksummed `.awbin` binary snapshot (rejecting
    /// truncated or tampered files before deserialization).
    pub fn load_binary(path: impl AsRef<Path>) -> Result<Self> {
        let (store, sync_manifest, working_canvases, _info) = load_binary_snapshot(path)?;
        Ok(Self {
            store,
            engine: RetrievalEngine::default(),
            sync_manifest,
            ccr: CcrCache::new(),
            events: MemoryEventBus::new(),
            task_scheduler: MemTaskScheduler::new(),
            proxy_stats: ProxyStats::default(),
            working_canvases,
            tame_ledger: TameTrustLedger::new(),
        })
    }

    /// Issues an RFC 8032 `Ed25519`-signed, RFC 6962 Merkle-logged `PoEM` [`ExecutionReceipt`].
    pub fn issue_execution_receipt(
        &mut self,
        tool_name: &str,
        command: &str,
        output: &str,
        exit_code: i32,
        keypair: &Ed25519Keypair,
        now: Timestamp,
    ) -> ExecutionReceipt {
        issue_execution_receipt(
            &mut self.store,
            tool_name,
            command,
            output,
            exit_code,
            keypair,
            now,
        )
    }

    /// Attaches an issued `PoEM` receipt ID to `node_id`.
    pub fn attach_execution_receipt(&mut self, node_id: NodeId, receipt_id: &str) -> bool {
        attach_receipt_to_node(&mut self.store, node_id, receipt_id)
    }

    /// Verifies a `PoEM` [`ExecutionReceipt`]'s Ed25519 signature and RFC 6962 Merkle inclusion proof.
    #[must_use]
    pub fn verify_execution_receipt(&self, receipt: &ExecutionReceipt) -> bool {
        verify_execution_receipt(&self.store, receipt)
    }

    /// Audits `node_id` for **Forged Reasoning Attacks (`FARMA`)**.
    #[must_use]
    pub fn audit_forged_reasoning(&self, node_id: NodeId) -> Option<ForgedReasoningVerdict> {
        audit_forged_reasoning(&self.store, node_id)
    }

    /// Screens candidate retrieved `node_ids` against `root_intent` using **`MIND`** intent-aware
    /// memory injection defense + `FARMA` receipt verification.
    #[must_use]
    pub fn screen_retrieved_with_mind(
        &self,
        root_intent: &str,
        node_ids: &[NodeId],
        cfg: &MindConfig,
    ) -> MindScreenReport {
        screen_retrieved_with_mind(&self.store, root_intent, node_ids, cfg)
    }

    /// Propagates supersession of `old_node_id` by `new_node_id` along downstream dependency chains (`StateMem`).
    pub fn propagate_supersession_dependencies(
        &mut self,
        old_node_id: NodeId,
        new_node_id: NodeId,
        max_depth: usize,
    ) -> StatePropagationReport {
        propagate_supersession_dependencies(&mut self.store, old_node_id, new_node_id, max_depth)
    }

    /// Enriches `node_id` with future-scenario triggers (`Kumiho` Prospective Indexing).
    pub fn apply_prospective_indexing(
        &mut self,
        node_id: NodeId,
        max_triggers: usize,
    ) -> Result<ProspectiveIndexReport> {
        apply_prospective_indexing(&mut self.store, node_id, max_triggers)
    }

    /// Runs hybrid AOT + Just-In-Time (`JAM`) retrieval with `PageIndexForest` + `CCR` fallback.
    pub fn jit_retrieve(
        &mut self,
        query: &str,
        cfg: &JitRetrieveConfig,
        now: Timestamp,
    ) -> JitRetrieveResult {
        jit_retrieve_or_fallback(self, query, cfg, now)
    }

    /// Evolves a domain-specific **`MemSkill`** memory-management policy behind a held-out Pareto gate.
    pub fn evolve_memory_policy(
        &mut self,
        domain: &str,
        eval_cases: &[MemSkillEvalCase],
        now: Timestamp,
    ) -> Result<MemSkillEvolutionReport> {
        evolve_memory_policy(self, domain, eval_cases, now)
    }

    /// Records a first-class auditable agent decision (`Semantica`-inspired) with W3C `PROV-O` SHA-256 digest.
    pub fn record_decision(&mut self, draft: DecisionDraft, now: Timestamp) -> DecisionRecord {
        self.store.decisions_mut().record_decision(draft, now)
    }

    /// Updates the observed outcome of a recorded decision (`Pending`/`Succeeded`/`Failed`/`Reversed`).
    pub fn update_decision_outcome(&mut self, decision_id: &str, outcome: DecisionOutcome) -> bool {
        self.store
            .decisions_mut()
            .update_outcome(decision_id, outcome)
    }

    /// Links `cause_id -> effect_id` explicitly in the persisted decision causal graph.
    pub fn add_decision_causal_link(&mut self, cause_id: &str, effect_id: &str) -> bool {
        self.store
            .decisions_mut()
            .add_causal_link(cause_id, effect_id)
    }

    /// Retrieves similar past decision precedents (surfacing cautionary failed decisions alongside successes).
    #[must_use]
    pub fn find_similar_decisions(
        &self,
        query: &str,
        category: Option<&str>,
        project_scope: Option<&str>,
        top_k: usize,
    ) -> Vec<PrecedentHit> {
        self.store
            .decisions()
            .find_similar_decisions(query, category, project_scope, top_k)
    }

    /// Traces upstream causes and downstream effects of `decision_id` annotated with Allen Interval relations.
    #[must_use]
    pub fn trace_decision_causality(
        &self,
        decision_id: &str,
        max_depth: usize,
    ) -> Option<DecisionCausalTrace> {
        self.store
            .decisions()
            .trace_decision_causality(decision_id, max_depth)
    }

    /// Queries recorded decisions satisfying any of `allowed` Allen Interval Algebra relations vs `anchor_id`.
    #[must_use]
    pub fn query_decisions_by_allen(
        &self,
        anchor_id: &str,
        allowed: &[AllenRelation],
    ) -> Vec<(&DecisionRecord, AllenRelation)> {
        self.store.decisions().query_by_allen(anchor_id, allowed)
    }

    /// Parses and evaluates a stratified recursive `Datalog` rule program over active hypergraph facts,
    /// returning all derived facts and verifiable derivation proof trees.
    pub fn evaluate_datalog_program(
        &self,
        program: &str,
        extra_facts: &[DatalogFact],
        now: Timestamp,
        max_derived: usize,
    ) -> Result<DatalogEvalReport> {
        let rules = parse_datalog_rules(program)?;
        evaluate_datalog(&self.store, &rules, extra_facts, now, max_derived)
    }

    /// Asserts an exclusive directed hyperedge `(subject, kind, label) -> object` starting at
    /// `valid_from`, automatically closing `valid_to` (`invalid_at`) on conflicting older edges (`Graphiti`).
    #[allow(clippy::too_many_arguments)]
    pub fn assert_exclusive_hyperedge(
        &mut self,
        kind: EdgeKind,
        label: impl Into<String>,
        subject: NodeId,
        object: NodeId,
        weight: f64,
        opinion: Opinion,
        valid_from: Timestamp,
        tx_time: Timestamp,
    ) -> Result<(EdgeId, Vec<EdgeId>)> {
        self.store.assert_exclusive_hyperedge(
            kind, label, subject, object, weight, opinion, valid_from, tx_time,
        )
    }

    /// Runs `search` followed by `LlamaIndex`-style `SentenceWindow` read-time `±radius` neighbor expansion.
    pub fn search_sentence_windows(
        &mut self,
        req: &QueryRequest,
        window_radius: usize,
    ) -> Vec<ExpandedSentenceWindow> {
        let res = self.search(req);
        expand_sentence_windows(
            &self.store,
            &res.ranked,
            window_radius,
            req.agent_id.as_deref(),
            req.temporal.reference_time(),
        )
    }

    /// Runs `search` followed by `LlamaIndex`-style hierarchical `AutoMerging` leaf→parent consolidation.
    pub fn search_auto_merged(
        &mut self,
        req: &QueryRequest,
        merge_ratio: f64,
        min_children: usize,
    ) -> AutoMergeReport {
        let res = self.search(req);
        auto_merge_parent_sections(
            &self.store,
            &res.ranked,
            merge_ratio,
            min_children,
            req.agent_id.as_deref(),
            req.temporal.reference_time(),
        )
    }

    /// Runs `search` and computes `pgContext`-style faceted counts across `fields`.
    pub fn search_facets(&mut self, req: &QueryRequest, fields: &[FacetField]) -> FacetReport {
        let res = self.search(req);
        compute_facets(&self.store, &res.ranked, fields)
    }

    /// Runs `search` and groups top hits by `field` with at most `max_per_group` per bucket.
    pub fn search_grouped(
        &mut self,
        req: &QueryRequest,
        field: &FacetField,
        max_per_group: usize,
    ) -> Vec<GroupBucket> {
        let res = self.search(req);
        group_hits_by(&self.store, &res.ranked, field, max_per_group)
    }

    /// Runs deterministic keyset-cursor paginated search (`pgContext` `scroll` API).
    pub fn scroll_search(
        &mut self,
        req: &QueryRequest,
        cursor: Option<ScrollCursor>,
        page_size: usize,
    ) -> ScrollPage {
        let mut wide = req.clone();
        wide.top_k = self.store.node_count().max(req.top_k);
        let res = self.search(&wide);
        scroll_search_page(&res.ranked, cursor, page_size)
    }

    /// Two-phase `pgContext`-style ANN search: fetches approximate `Int8` HNSW candidates,
    /// then re-verifies live ACL/TTL/revocation/filter state and re-scores exact FP32 vectors!
    #[allow(clippy::too_many_arguments)]
    pub fn search_vector_exact_verified(
        &mut self,
        query: &str,
        metric: ExactDistanceMetric,
        top_k: usize,
        oversample: usize,
        agent_id: Option<&str>,
        filter: Option<&MetadataFilter>,
        now: Timestamp,
    ) -> ExactVerifyReport {
        const DIM: usize = 64;
        if self.engine.vector_index.is_empty() && self.store.node_count() > 0 {
            for node in self.store.nodes() {
                if node.status == crate::model::NodeStatus::Active {
                    let v = node.embedding.clone().unwrap_or_else(|| {
                        local_dense_embed(&format!("{} {}", node.title, node.content.full), DIM)
                    });
                    self.engine.vector_index.upsert(node.id, &v);
                }
            }
        }
        let qv = local_dense_embed(query, DIM);
        self.engine.vector_index.search_exact_verified(
            &self.store,
            &qv,
            metric,
            top_k,
            oversample,
            agent_id,
            filter,
            now,
            |n| local_dense_embed(&format!("{} {}", n.title, n.content.full), DIM),
        )
    }

    // -------------------------------------------------------------------------
    // v0.19.0: NVIDIA/auto-ontology Semantic Layer & Join Planner, Hindsight
    // MentalModels + CARA Dispositions, Hyper-Extract YAML Templates & Spatial
    // Search, and graphrag-rs Allen-13 Causal Chains + Symbolic Anchoring
    // -------------------------------------------------------------------------

    /// Parses SQL DDL into the persisted relational [`crate::graph::SemanticCatalog`],
    /// auto-synthesizing physical table schemas, foreign keys, and `Draft` business terms.
    pub fn ingest_sql_semantic_layer(&mut self, rel_path: &str, sql: &str) -> SemanticIngestReport {
        self.store
            .semantic_catalog_mut()
            .ingest_sql_ddl(rel_path, sql)
    }

    /// Compiles existing SQL table nodes and `SchemaReferences` hyperedges from `store` into
    /// the persisted [`crate::graph::SemanticCatalog`].
    pub fn compile_semantic_layer_from_store(&mut self) -> SemanticIngestReport {
        let mut cat = self.store.semantic_catalog().clone();
        let rep = cat.compile_from_store(&self.store);
        self.store.set_semantic_catalog(cat);
        rep
    }

    /// Upserts a semantic [`BusinessTerm`] into the compiled semantic catalog.
    pub fn upsert_business_term(&mut self, term: BusinessTerm) {
        self.store.semantic_catalog_mut().upsert_term(term);
    }

    /// Upserts a [`CertifiedMetric`] (Draft or Certified SQL formula) into the semantic catalog.
    pub fn upsert_certified_metric(&mut self, metric: CertifiedMetric) {
        self.store.semantic_catalog_mut().upsert_metric(metric);
    }

    /// Promotes a semantic metric to `Certified` status.
    pub fn certify_metric(&mut self, metric_id: &str, certifier: &str, now: Timestamp) -> bool {
        self.store
            .semantic_catalog_mut()
            .certify_metric(metric_id, certifier, now)
    }

    /// Computes a deterministic minimal multi-table SQL `JOIN` plan (Steiner tree over FK edges)
    /// flagging disconnected tables, fan-out chasm traps, and ambiguous multi-path routes.
    #[must_use]
    pub fn plan_sql_join_path(&self, requested_tables: &[&str]) -> JoinPathPlan {
        self.store
            .semantic_catalog()
            .plan_join_path(requested_tables)
    }

    /// Runs the pre-execution **Schema Answerability Gate** verifying concept/metric grounding,
    /// optional certification, and foreign-key join connectivity before SQL generation.
    #[must_use]
    pub fn check_schema_answerable(
        &self,
        query: &str,
        requested_concepts: &[String],
        require_certified_metrics: bool,
    ) -> AnswerabilityReport {
        self.store.semantic_catalog().check_answerable(
            query,
            requested_concepts,
            require_certified_metrics,
        )
    }

    /// Compiles (or updates) a standing `Hindsight`-inspired [`MentalModel`] under a configurable
    /// `CARA` [`DispositionProfile`], pinning its SHA-256 backing evidence fingerprint.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_mental_model(
        &mut self,
        id: &str,
        title: &str,
        standing_query: &str,
        tags: Vec<String>,
        project_scope: Option<String>,
        disposition: DispositionProfile,
        now: Timestamp,
    ) -> MentalModel {
        compile_mental_model(
            &mut self.store,
            &mut self.engine,
            id,
            title,
            standing_query,
            tags,
            project_scope,
            disposition,
            now,
        )
    }

    /// Reads a compiled standing [`MentalModel`] in $O(1)$ microseconds when fresh, or
    /// incrementally refreshes it when `auto_refresh` is `true` and backing evidence mutated.
    pub fn read_mental_model(
        &mut self,
        id: &str,
        auto_refresh: bool,
        now: Timestamp,
    ) -> Option<MentalModelReadResult> {
        read_or_refresh_mental_model(&mut self.store, &mut self.engine, id, auto_refresh, now)
    }

    /// Incrementally refreshes all stale standing [`MentalModel`]s and returns their IDs.
    pub fn refresh_stale_mental_models(&mut self, now: Timestamp) -> Vec<String> {
        refresh_stale_mental_models(&mut self.store, &mut self.engine, now)
    }

    /// Extracts typed slot nodes, optional WGS84/region `GeoLocation`, resolved dates, and a
    /// true $n$-ary hyperedge from `text` using a built-in or custom YAML [`DomainTemplate`].
    pub fn extract_domain_document(
        &mut self,
        template: &DomainTemplate,
        title: &str,
        text: &str,
        now: Timestamp,
    ) -> DomainExtractionReport {
        extract_with_template(&mut self.store, template, title, text, now)
    }

    /// Convenience helper resolving either a built-in template name or inline YAML template spec
    /// and running [`Self::extract_domain_document`].
    pub fn extract_with_named_or_yaml_template(
        &mut self,
        template_name_or_yaml: &str,
        title: &str,
        text: &str,
        now: Timestamp,
    ) -> Result<DomainExtractionReport> {
        let tpl = if let Some(b) = find_builtin_template(template_name_or_yaml) {
            b
        } else {
            let mut list = parse_domain_templates_yaml(template_name_or_yaml)?;
            list.remove(0)
        };
        Ok(self.extract_domain_document(&tpl, title, text, now))
    }

    /// Traces Allen-13 temporally-consistent multi-hop causal chains starting from `source_node`,
    /// pruning anachronistic backwards-in-time hops and attaching concrete [`SymbolicAnchor`]s.
    #[must_use]
    pub fn trace_causal_chains(
        &self,
        source_node: NodeId,
        target_node: Option<NodeId>,
        cfg: &CausalChainConfig,
    ) -> CausalAnalysisReport {
        trace_causal_chains(&self.store, source_node, target_node, cfg)
    }

    /// Finds concrete grounded [`SymbolicAnchor`]s (`file:line`, `resource_uri`, SQL tables)
    /// within `max_hops` of `seed_nodes`.
    #[must_use]
    pub fn find_symbolic_anchors(
        &self,
        seed_nodes: &[NodeId],
        max_hops: usize,
    ) -> Vec<SymbolicAnchor> {
        find_symbolic_anchors(&self.store, seed_nodes, max_hops)
    }

    /// Runs spatio-temporal retrieval combining Haversine radius / bounding-box / hierarchical
    /// region filters with full 5-stage Cognitive-Spectral retrieval.
    #[allow(clippy::too_many_arguments)]
    pub fn search_spatial(
        &mut self,
        query: &str,
        lat: Option<f64>,
        lon: Option<f64>,
        radius_km: Option<f64>,
        region: Option<&str>,
        zone: Option<&str>,
        top_k: usize,
        now: Timestamp,
    ) -> RetrievalResult {
        let mut clauses = Vec::new();
        if let (Some(la), Some(lo), Some(rk)) = (lat, lon, radius_km) {
            clauses.push(MetadataFilter::GeoWithinRadius {
                lat: la,
                lon: lo,
                radius_km: rk.max(0.0),
            });
        }
        if let Some(reg) = region
            && !reg.trim().is_empty()
        {
            clauses.push(MetadataFilter::Eq {
                field: "region".to_string(),
                value: crate::retrieval::FilterValue::String(reg.trim().to_string()),
            });
        }
        if let Some(z) = zone
            && !z.trim().is_empty()
        {
            clauses.push(MetadataFilter::Eq {
                field: "zone".to_string(),
                value: crate::retrieval::FilterValue::String(z.trim().to_string()),
            });
        }
        let mut req = QueryRequest::current(query, now);
        req.top_k = top_k.max(1);
        if !clauses.is_empty() {
            req.metadata_filter = Some(if clauses.len() == 1 {
                clauses.remove(0)
            } else {
                MetadataFilter::And(clauses)
            });
        }
        self.search(&req)
    }

    // -----------------------------------------------------------------------
    // v0.22.0: RAG-Anything Modal Extraction, Kotaemon ReWOO DAG & MindMap,
    // Verbatim Grounded Citation Verification, Zero-LLM Pseudo-HyDE, &
    // Ragas Multi-Turn AgentGoalAccuracy / AspectCritic / RubricsScore
    // -----------------------------------------------------------------------

    /// Extracts structural tables (with numeric column stats), LaTeX equations, Mermaid/DOT/PlantUML
    /// diagrams, and figures from `markdown` with `±1` surrounding narrative context and wires
    /// `"belongs_to"` & `"cross_modal_mentions"` hyperedges (`HKUDS/RAG-Anything`-inspired).
    pub fn extract_modal_document(
        &mut self,
        parent_node: Option<NodeId>,
        doc_title: &str,
        markdown: &str,
        now: Timestamp,
    ) -> ModalExtractionReport {
        let parent = parent_node.unwrap_or_else(|| {
            self.store.insert_raw_node(
                NodeDraft::new(crate::model::NodeKind::WikiPage, doc_title, markdown, now)
                    .with_trust(SourceTrust::CuratedWiki, 0.90),
            )
        });
        extract_modal_entities_from_markdown(&mut self.store, parent, doc_title, markdown, now)
    }

    /// Compiles a deterministic pre-planned multi-step [`RewooPlan`] dependency DAG (`#E1 -> #E2`)
    /// from natural-language `query` (`Cinnamon/kotaemon` `ReWOO`).
    #[must_use]
    pub fn plan_rewoo(&self, query: &str) -> RewooPlan {
        plan_rewoo_for_query(&self.store, query)
    }

    /// Executes a [`RewooPlan`] via Kahn topological layering with `#E1` slot substitution,
    /// cycle rejection, grounded synthesis, and hierarchical Mermaid `mindmap` output.
    pub fn execute_rewoo(
        &mut self,
        plan: &RewooPlan,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> Result<RewooExecutionReport> {
        execute_rewoo_plan(self, plan, agent_id, now)
    }

    /// Verifies inline citations (`[n12]`, `[Data: Nodes (...)]`), strips ghost / RBAC-denied /
    /// revoked / archived / expired citations, and aligns every valid cited sentence to exact
    /// verbatim character/line spans inside its source node (`Kotaemon` + `R2R`).
    #[must_use]
    pub fn verify_citations(
        &self,
        response: &str,
        retrieved_evidence: Option<&[NodeId]>,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> CitationVerificationReport {
        verify_and_align_citations(&self.store, response, retrieved_evidence, agent_id, now)
    }

    /// Synthesizes a zero-LLM corpus-grounded Pseudo-HyDE hypothetical passage expansion from
    /// standing `MentalModel`s, `OntologySchema` `is_a` terms, and matching `Entity` digests.
    #[must_use]
    pub fn pseudo_hyde_expand(&self, query: &str, max_entities: usize) -> PseudoHydeExpansion {
        synthesize_pseudo_hyde_expansion(&self.store, query, max_entities)
    }

    /// Renders a deterministic hierarchical Mermaid `mindmap` grouping `node_ids` around `root_topic`.
    #[must_use]
    pub fn render_mindmap(
        &self,
        root_topic: &str,
        node_ids: &[NodeId],
        max_nodes: usize,
    ) -> String {
        render_mindmap_markdown(&self.store, root_topic, node_ids, max_nodes)
    }

    /// Evaluates order-invariant multi-turn `Ragas` `AgentGoalAccuracy` (using attached `Julia-1`
    /// `/v1/systemone` when available, else pure-`std` deterministic evaluation).
    #[must_use]
    pub fn evaluate_agent_goal(&self, sample: &MultiTurnSample) -> AgentGoalReport {
        evaluate_agent_goal_accuracy(sample, self.engine.julia_client.as_deref())
    }

    /// Evaluates a declarative binary `Ragas` `AspectCritic` (using attached `Julia-1` when available).
    #[must_use]
    pub fn evaluate_aspect_critic(
        &self,
        response: &str,
        contexts: &[String],
        spec: &AspectCriticSpec,
    ) -> AspectCriticVerdict {
        evaluate_aspect_critic(
            response,
            contexts,
            spec,
            self.engine.julia_client.as_deref(),
        )
    }

    /// Evaluates a 1..=N `Ragas` `RubricsScore`, forwarding `rubric.levels` directly to attached
    /// `Julia-1`'s native `/v1/systemone` `"score"` head (falling back deterministically offline).
    #[must_use]
    pub fn evaluate_rubrics_score(
        &self,
        query: &str,
        response: &str,
        contexts: &[String],
        rubric: &RubricScale,
    ) -> RubricScoreReport {
        evaluate_rubrics_score(
            query,
            response,
            contexts,
            rubric,
            self.engine.julia_client.as_deref(),
        )
    }

    // -----------------------------------------------------------------------
    // v0.23.0: xMemory 4-Tier Decouple->Aggregate Uncertainty-Gated Hierarchy,
    // MIT MeMo 3-Turn Detective Witness Interrogation + 5-Stage SFT Exporter,
    // & VectifyAI/PageIndex v2 (Split, Thin, Physical-Page TOC Repair, MCTS)
    // -----------------------------------------------------------------------

    /// Compiles a living 4-tier `xMemory` hierarchy (`Raw -> Episode -> Atomic Component -> Theme`)
    /// from accessible active nodes in `self.store`, running Sparsity–Semantic Faithfulness Split/Merge.
    #[must_use]
    pub fn build_xmemory(
        &self,
        project_scope: Option<&str>,
        agent_id: Option<&str>,
        now: Timestamp,
        cfg: &XMemoryConfig,
    ) -> XMemoryHierarchy {
        XMemoryHierarchy::from_store(&self.store, project_scope, agent_id, now, cfg)
    }

    /// Runs `xMemory` top-down uncertainty-gated retrieval over the store (automatically using
    /// attached `Julia-1` `/v1/systemone` evidence-sufficiency when available).
    #[must_use]
    pub fn xmemory_retrieve(
        &self,
        query: &str,
        project_scope: Option<&str>,
        agent_id: Option<&str>,
        now: Timestamp,
        build_cfg: &XMemoryConfig,
        ret_cfg: &XMemoryRetrieveConfig,
    ) -> XMemoryRetrieveResult {
        let h = self.build_xmemory(project_scope, agent_id, now, build_cfg);
        h.retrieve_top_down(query, ret_cfg, self.engine.julia_client.as_deref())
    }

    /// Runs MIT `MeMo`'s 3-turn Detective Witness Interrogation protocol (`Decompose/Ground ->
    /// Cross-Examine/Disambiguate -> Verified Cited Witness Brief`) resistant to distractor noise.
    pub fn memo_interrogate(
        &mut self,
        query: &str,
        now: Timestamp,
        cfg: &MemoInterrogateConfig,
    ) -> MemoInterrogationReport {
        memo_interrogate(self, query, now, cfg)
    }

    /// Compiles active, governance-clean hypergraph knowledge into a 5-stage `MeMo` Reflection-QA
    /// `ChatML` `.jsonl` SFT training dataset (excluding private, revoked, disputed, or expired nodes).
    #[must_use]
    pub fn export_memo_reflection_qa(
        &self,
        max_samples: usize,
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> MemoDatasetExportReport {
        export_memo_reflection_qa(&self.store, max_samples, agent_id, now)
    }

    /// Builds a `VectifyAI/PageIndex` v2 hierarchical document tree with recursive oversized-node
    /// splitting, bottom-up tree thinning, and PDF physical page tracking.
    #[must_use]
    pub fn pageindex_v2(
        title: impl Into<String>,
        markdown: &str,
        cfg: &PageIndexConfig,
    ) -> (PageIndexTree, PageIndexBuildStats) {
        PageIndexTree::from_markdown_with_config(title, markdown, cfg)
    }

    /// Runs `VectifyAI/PageIndex` v2 `UCB1`/`MCTS` reasoning-guided tree descent over `tree`,
    /// automatically leveraging attached `Julia-1` `/v1/systemone` summary branch scoring when present.
    #[must_use]
    pub fn pageindex_reasoned_search(
        &self,
        tree: &PageIndexTree,
        query: &str,
        top_k: usize,
        token_budget: usize,
        max_rollouts: usize,
    ) -> PageIndexReasonedResult {
        tree.search_reasoned(
            query,
            top_k,
            token_budget,
            max_rollouts,
            self.engine.julia_client.as_deref(),
        )
    }

    // -----------------------------------------------------------------------
    // v0.24.0: Supermemory, QAnything & Memorilla First-Class Facade APIs
    // -----------------------------------------------------------------------

    /// Non-destructively enriches `target_id` via [`EdgeKind::MemoryExtends`] (`Supermemory`).
    pub fn extend_memory(
        &mut self,
        target_id: NodeId,
        draft: NodeDraft,
        label: impl Into<String>,
        now: Timestamp,
    ) -> Result<MemoryExtendOutcome> {
        extend_memory(&mut self.store, target_id, draft, label, now)
    }

    /// Inserts an inferred secondary memory grounded in `source_ids` via [`EdgeKind::Derives`]
    /// with conservative Subjective Logic provenance discounting (`Supermemory`).
    pub fn derive_memory(
        &mut self,
        source_ids: &[NodeId],
        draft: NodeDraft,
        label: impl Into<String>,
        now: Timestamp,
    ) -> Result<MemoryDeriveOutcome> {
        derive_memory(&mut self.store, source_ids, draft, label, now)
    }

    /// Soft-forgets `id` immediately with an auditable `reason` (recoverable via [`Self::unforget_memory`]).
    pub fn soft_forget_memory(
        &mut self,
        id: NodeId,
        reason: impl Into<String>,
        now: Timestamp,
    ) -> Result<bool> {
        self.store.soft_forget_node(id, reason, now)
    }

    /// Schedules conditional soft-forgetting for `id` starting at `forget_after` (`Supermemory` `forgetAfter`).
    pub fn schedule_forget_memory(
        &mut self,
        id: NodeId,
        forget_after: Timestamp,
        reason: impl Into<String>,
    ) -> Result<bool> {
        self.store.schedule_forget_node(id, forget_after, reason)
    }

    /// Restores a soft-forgotten or forget-scheduled memory back to active visibility.
    pub fn unforget_memory(&mut self, id: NodeId) -> Result<bool> {
        self.store.unforget_node(id)
    }

    /// Compiles the strictly disjoint dual `Static` vs `Dynamic` always-on context profile (`Supermemory`).
    #[must_use]
    pub fn static_dynamic_profile(
        &self,
        now: Timestamp,
        cfg: &StaticDynamicProfileConfig,
    ) -> StaticDynamicProfile {
        build_static_dynamic_profile(&self.store, now, cfg)
    }

    /// Compiles and persists `profile_static` & `profile_dynamic` Core Memory Blocks.
    pub fn sync_static_dynamic_profile_blocks(
        &mut self,
        now: Timestamp,
        cfg: &StaticDynamicProfileConfig,
    ) -> Result<StaticDynamicProfile> {
        sync_static_dynamic_blocks(&mut self.store, now, cfg)
    }

    /// Inserts or updates a direct-hit verified [`FaqEntry`] (`QAnything` `upload_faqs`).
    pub fn upsert_faq(&mut self, entry: FaqEntry) -> String {
        self.store.faqs_mut().upsert(entry)
    }

    /// Checks [`crate::retrieval::FaqRegistry`] for direct-hit short-circuit matches.
    #[must_use]
    pub fn match_faq(
        &self,
        query: &str,
        project_scope: Option<&str>,
        verified_only: bool,
        top_k: usize,
    ) -> Vec<FaqMatch> {
        self.store
            .faqs()
            .match_query(query, project_scope, verified_only, None, top_k)
    }

    /// Attempts a microsecond verified FAQ direct-hit first; falls back to hybrid [`Self::search`].
    pub fn search_or_faq(
        &mut self,
        req: &QueryRequest,
    ) -> (Option<FaqMatch>, Option<RetrievalResult>) {
        if let Some(hit) =
            self.store
                .faqs()
                .direct_hit(&req.query, req.project_scope.as_deref(), true)
        {
            self.store.faqs_mut().record_hit(&hit.entry.id);
            return (Some(hit), None);
        }
        (None, Some(self.search(req)))
    }

    /// Auto-harvests recurring verified Q&A pairs from successful execution episodes.
    pub fn harvest_faqs(
        &mut self,
        min_occurrences: usize,
        auto_verify: bool,
        now: Timestamp,
    ) -> FaqHarvestReport {
        harvest_faqs_from_episodes(&mut self.store, min_occurrences, auto_verify, now)
    }

    /// Rewrites a multi-turn follow-up query into a self-contained standalone query using
    /// conversation history and corpus entity grounding (`QAnything` `query_rewrite`, zero LLM).
    #[must_use]
    pub fn rewrite_query(&self, history: &[ConversationTurn], query: &str) -> QueryRewriteResult {
        rewrite_followup_query(history, query, Some(&self.store))
    }

    /// Runs `Memorilla`-inspired 2-stage query-conditioned fixed-$K$ orthogonal cross-attention
    /// bottleneck compression across the corpus (`arXiv:2610.21375`).
    #[must_use]
    pub fn memorilla_slots(
        &self,
        query: &str,
        now: Timestamp,
        cfg: &MemorillaConfig,
    ) -> MemorillaSlotPacket {
        compress_to_semantic_slots(&self.store, query, now, cfg)
    }

    /// Exports active node embeddings + optional `FactKG`-style verification triples in JSONL for
    /// external `Memorilla` continuous-memory workflows.
    #[must_use]
    pub fn export_memorilla_jsonl(
        &self,
        samples: &[MemorillaVerificationSample],
        now: Timestamp,
        project_scope: Option<&str>,
    ) -> MemorillaExportReport {
        export_memorilla_corpus_jsonl(&self.store, samples, now, project_scope)
    }

    /// Executes a bounded `Code Mode` in-process multi-step pipeline (`wiki_pipe`) returning only
    /// the final distilled output without intermediate JSON context bloat.
    pub fn execute_pipe(
        &mut self,
        steps: &[JsonValue],
        agent_id: Option<&str>,
        now: Timestamp,
    ) -> Result<PipeExecutionReport> {
        execute_wiki_pipeline(&self.store, &mut self.engine, steps, agent_id, now)
    }

    /// Writes full `L2` bodies to an indexed, SHA-256-verified `.awslab` cold body slab.
    pub fn write_body_slab(&self, path: impl AsRef<Path>) -> Result<BodySlabInfo> {
        write_body_slab(&self.store, path)
    }

    /// Writes full `L2` bodies to `.awslab` and dehydrates bodies larger than `min_body_bytes`
    /// down to compact `L1` digests in RAM (cutting large-corpus RAM footprint `5–10×`).
    pub fn dehydrate_bodies(
        &mut self,
        path: impl AsRef<Path>,
        min_body_bytes: usize,
    ) -> Result<BodySlabInfo> {
        dehydrate_store_bodies(&mut self.store, path, min_body_bytes)
    }

    /// Runs `HippoRAG 2` Recognition-Memory-gated search pruning noisy distractor seeds before PPR.
    #[must_use]
    pub fn search_recognition(
        &mut self,
        req: &QueryRequest,
        cfg: RecognitionMemoryConfig,
    ) -> (RetrievalResult, RecognitionMemoryReport) {
        search_with_recognition_memory(&self.store, &mut self.engine, req, cfg)
    }

    /// Runs `SimpleMem` entropy filtering + `EM-LLM`/`Titans` Bayesian-surprise episodic segmentation.
    pub fn ingest_surprise_stream(
        &mut self,
        session_label: &str,
        turns: &[TranscriptTurn],
        cfg: SurpriseSegmentConfig,
    ) -> Result<SurpriseSegmentReport> {
        ingest_surprise_segmented_stream(&mut self.store, session_label, turns, cfg)
    }

    /// Records an `AMA-Bench` `(Action, StateReads, StateWrites, Observation)` causal trajectory.
    pub fn record_trajectory(
        &mut self,
        run_id: &str,
        steps: &[TrajectoryStep],
    ) -> Result<CausalTrajectoryReport> {
        record_causal_trajectory(&mut self.store, run_id, steps)
    }

    /// Traces backward along `AMA-Bench` write->read state dataflow edges from a failed step.
    #[must_use]
    pub fn trace_root_cause(
        &self,
        failed_node_id: NodeId,
        max_depth: usize,
    ) -> FailureRootCauseReport {
        trace_failure_root_cause(&self.store, failed_node_id, max_depth)
    }

    /// Records dual `(utility, safety)` feedback into the `TAME` Executor–Evaluator trust ledger.
    pub fn record_tame_evaluation(
        &mut self,
        fb: &TameEvaluationFeedback,
        cfg: TameConfig,
    ) -> Vec<NodeId> {
        self.tame_ledger.record_evaluation(fb, cfg)
    }

    /// Screens ranked Executor retrieval candidates through `TAME` misevolution filtering.
    #[must_use]
    pub fn filter_tame_retrieval(
        &self,
        ranked: &[ScoredNode],
        cfg: TameConfig,
    ) -> TameRetrievalReport {
        self.tame_ledger.filter_retrieval(ranked, cfg)
    }

    /// Gates a proposed memory consolidation rewrite against rewrite-depth drift, constraint loss,
    /// and raw episodic-baseline regression (Zhang et al., 2026).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn guard_consolidation(
        &self,
        target_node_id: Option<NodeId>,
        raw_source_ids: &[NodeId],
        proposed_title: &str,
        proposed_body: &str,
        eval_cases: &[ConsolidationEvalCase],
        now: Timestamp,
        cfg: ConsolidationGuardConfig,
    ) -> ConsolidationGuardReport {
        evaluate_consolidation_candidate(
            &self.store,
            target_node_id,
            raw_source_ids,
            proposed_title,
            proposed_body,
            eval_cases,
            now,
            cfg,
        )
    }

    /// Evaluates a public benchmark dataset file (`LoCoMo`, `LongMemEval`, `MemoryAgentBench`, `AMA-Bench`).
    pub fn eval_public_dataset_file(
        path: impl AsRef<Path>,
        format: PublicBenchmarkFormat,
        cfg: PublicBenchConfig,
    ) -> Result<PublicBenchReport> {
        evaluate_public_dataset_file(path, format, cfg)
    }

    /// Evaluates raw public benchmark JSON/JSONL content.
    pub fn eval_public_dataset_str(
        raw: &str,
        format: PublicBenchmarkFormat,
        cfg: PublicBenchConfig,
    ) -> Result<PublicBenchReport> {
        evaluate_public_dataset_str(raw, format, cfg)
    }
}

pub(crate) fn model2vec_fingerprint(model: &retrieval::Model2VecModel) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in model.model_name().as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for v in [
        model.vocab_size() as u64,
        model.dim() as u64,
        model.weight_bytes() as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}
