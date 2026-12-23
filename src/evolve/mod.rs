//! Closed-loop self-improvement: online credit assignment, atomic project-scoped instincts,
//! MDL workflow induction, offline Dream consolidation, `AgentShield` security auditing,
//! declarative evals, and held-out Pareto validation gates.

pub mod auto_tune;
pub mod cognitive_frontier;
pub mod curator;
pub mod decisions;
pub mod distill;
pub mod dream;
pub mod drift;
pub mod eval_harness;
pub mod evolution_archive;
pub mod feedback;
pub mod file_back;
pub mod gate;
pub mod governance;
pub mod instincts;
pub mod ledger;
pub mod lifecycle;
pub mod lint;
pub mod live_ab;
pub mod mental_models;
pub mod nudge;
pub mod poison_guard;
pub mod privacy;
pub mod profile;
pub mod public_bench;
pub mod ragas_metrics;
pub mod scheduler;
pub mod shield;
pub mod skill_factory;
pub mod skill_opt;
pub mod sleep_cycle;
pub mod stats;
pub mod tame;
pub mod testset_gen;
pub mod user_model;
pub mod workflow_miner;

pub use auto_tune::{
    AutoTuneConfig, AutoTuneReport, RecommendedRetrievalProfile, auto_tune_corpus,
};
pub use cognitive_frontier::{
    JitRetrieveConfig, JitRetrieveResult, MemSkillEvalCase, MemSkillEvolutionReport,
    MemoryPolicyParams, ProspectiveIndexReport, StatePropagationReport, apply_prospective_indexing,
    derive_prospective_triggers, evolve_memory_policy, jit_retrieve_or_fallback,
    propagate_supersession_dependencies,
};
pub use curator::{
    CurationReport, Playbook, PlaybookBullet, PlaybookDelta, attribute_episode_to_playbook_bullets,
    curate_node_playbook,
};
pub use decisions::{
    CausalDecisionHop, DecisionCausalTrace, DecisionDraft, DecisionOutcome, DecisionRecord,
    DecisionRegistry, PrecedentHit,
};
pub use distill::{
    AnswerLeakReport, CheckKind, DistillConfig, DistillRoundSummary, DistillationReport,
    DivergenceKind, FirstDivergence, ReferenceSession, StudentTrialTrace, SubprocessDistillConfig,
    TraceStep, VerificationCheck, accept_distilled_skill, apply_pitfall_patch,
    check_answer_leakage, draft_skill_from_reference, extract_reference_from_episode,
    extract_reference_from_jsonl, filter_self_validating_checks, find_first_divergence,
    run_distillation_loop, run_subprocess_distillation_loop,
    run_subprocess_distillation_loop_with_timeout,
};
pub use dream::{DreamConfig, DreamReport, run_dream_cycle};
pub use drift::{
    DriftConfig, DriftFinding, DriftKind, DriftReport, DriftSeverity, attach_drift_edges,
    detect_doc_code_drift,
};
pub use eval_harness::{
    EvalCase, EvalCaseResult, EvalSuiteReport, parse_eval_suite_json, run_eval_suite,
};
pub use evolution_archive::{
    ArchiveVariant, EvolutionArchive, EvolutionEvalCase, EvolutionTarget, GepaConfig,
    GepaEvolutionReport, GoodhartViolation, crossover_variants, evolve_skill_from_traces,
    evolve_target_gepa, mine_eval_cases_from_episodes, score_candidate_on_cases,
    verify_anti_goodhart,
};
pub use feedback::{
    EdgeFeedbackReport, EpisodeFeedback, FeedbackSummary, apply_edge_feedback_weights,
    record_episode_feedback,
};
pub use file_back::{FileBackOutcome, FileBackRequest, file_back_synthesis};
pub use gate::{
    GateDecision, MetaTuneReport, ReplayCase, ReplayMetrics, evaluate_replay, meta_tune_weights,
    validate_and_promote_candidates,
};
pub use governance::{
    EnvelopeVerificationReport, GovernanceRegistry, GraphShapePolicy, ProvBundle, PublicationState,
    ShapeCheckResult, ShapeValidationReport, SkillPublicationEnvelope, node_content_sha256,
    validate_graph_shape,
};
pub use instincts::{
    Instinct, InstinctConfig, InstinctDecayReport, InstinctEvolveReport,
    InstinctObservationOutcome, InstinctScope, active_instincts_for_project, contradict_instinct,
    decay_and_prune_instincts, evolve_instincts_to_skills, observe_instinct,
};
pub use ledger::{
    ApprovalStatus, EvolutionLedger, FrozenSessionSnapshot, LedgerActionOutcome, MutationRecord,
    MutationTarget, apply_target_snapshot, approve_pending_mutation, digest_128_hex,
    read_target_snapshot, reject_pending_mutation, rollback_mutation,
};
pub use lifecycle::{LifecycleConfig, LifecycleReport, TierTransition, run_memory_lifecycle};
pub use lint::{
    KnowledgeGap, LintConfig, LintReport, StaleFinding, StaleReason, run_structural_lint,
};
pub use live_ab::{
    ArmOutcome, ExternalDatasetReport, ExternalQaCase, ExternalQaEvalReport, LiveAbConfig,
    LiveAbReport, LiveAbTask, LiveAbTaskResult, SweBenchInstance, evaluate_external_qa,
    extract_patch_files, ingest_locomo_json, ingest_longmemeval_jsonl, parse_live_ab_manifest_json,
    parse_swebench_tasks_json, run_live_ab_suite, run_live_ab_suite_with_timeout,
    swebench_to_live_ab_tasks,
};
pub use mental_models::{
    DispositionProfile, MentalModel, MentalModelReadResult, MentalModelRegistry, MentalModelStatus,
    compile_mental_model, compute_evidence_fingerprint, read_or_refresh_mental_model,
    refresh_stale_mental_models,
};
pub use nudge::{
    NudgeConfig, NudgeKind, ProposedNudge, SkillLifecycleReport, ToolCallTrace, TurnObservation,
    TurnReviewReport, review_turn_and_nudge, sweep_stale_skills,
};
pub use poison_guard::{
    ExecutionReceipt, ForgedReasoningVerdict, MindConfig, MindScreenDecision, MindScreenReport,
    WriteChannel, attach_receipt_to_node, audit_forged_reasoning, can_channel_promote_to_l3,
    issue_execution_receipt, screen_retrieved_with_mind, tag_draft_write_channel,
    verify_execution_receipt,
};
pub use privacy::{PrivacyConfig, SanitizedText, sanitize_for_memory, sanitize_node_draft};
pub use profile::{
    DEFAULT_DYNAMIC_WINDOW_SECS, DYNAMIC_PROFILE_BLOCK_LABEL, ProfileBucket, ProfileBullet,
    STATIC_PROFILE_BLOCK_LABEL, StaticDynamicProfile, StaticDynamicProfileConfig,
    build_static_dynamic_profile, sync_static_dynamic_blocks,
};
pub use public_bench::{
    PublicBenchConfig, PublicBenchReport, PublicBenchmarkFormat, evaluate_public_dataset_file,
    evaluate_public_dataset_str, normalized_token_f1,
};
pub use ragas_metrics::{
    AgentGoalReport, AspectCriticSpec, AspectCriticVerdict, ClaimVerification,
    FactualCorrectnessReport, FaithfulnessReport, FaithfulnessVerdict, MultiTurnMessage,
    MultiTurnRole, MultiTurnSample, NoiseSensitivityReport, RagasEvalInput, RagasEvalReport,
    RubricScale, RubricScoreReport, ToolCallEvalReport, ToolCallSpec, TopicAdherenceReport,
    context_precision, context_recall, evaluate_agent_goal_accuracy, evaluate_aspect_critic,
    evaluate_ragas, evaluate_rubrics_score, extract_atomic_claims, factual_correctness,
    faithfulness_critic, noise_sensitivity, tool_call_accuracy, topic_adherence,
};
pub use scheduler::{
    MemTaskScheduler, PrefetchCandidate, PrefetchPlan, ScheduledTask, ScheduledTaskKind,
    SchedulerConfig, TaskDispatchReport, TaskPriority, predict_next_turn,
    prefetch_and_pin_hot_block,
};
pub use shield::{
    SecurityCategory, SecurityFinding, SecuritySeverity, ShieldReport, enforce_shield_quarantine,
    scan_store_security, scan_text_security,
};
pub use skill_factory::{
    CrossPageCompileReport, CrossPageUpdate, CrossPageUpdateKind, SkillFactoryConfig,
    SkillFactoryReport, compile_source_into_wiki, synthesize_domain_skill,
};
pub use skill_opt::{
    RejectedEdit, SkillEditOp, SkillEvalCase, SkillOptConfig, SkillOptReport, SkillPatch,
    evaluate_skill_cases, optimize_skill_text, propose_contrastive_patches, render_unified_diff,
};
pub use sleep_cycle::{SleepCycleConfig, SleepCycleReport, SleepEvolutionJob, run_sleep_cycle};
pub use stats::{
    AbEvalConfig, AbEvalReport, BootstrapCi, McNemarResult, PairedObservation, evaluate_paired_ab,
    exact_mcnemar, paired_bootstrap_ci, parse_paired_observations_json,
};
pub use tame::{
    ConsolidationEvalCase, ConsolidationGuardConfig, ConsolidationGuardReport,
    ConsolidationVerdict, EPISODIC_PROVENANCE_KEY, REWRITE_DEPTH_KEY, TameConfig,
    TameEvaluationFeedback, TameNodeTrust, TameRetrievalReport, TameScreeningVerdict,
    TameTrustLedger, evaluate_consolidation_candidate, node_rewrite_depth,
    stamp_consolidation_provenance,
};
pub use testset_gen::{
    GeneratedTestset, OverlapBridge, SyntheticEvalCase, SyntheticQueryKind, TestsetGenConfig,
    build_overlap_bridges, generate_eval_testset,
};
pub use user_model::{
    DialecticModel, DialecticSyncReport, ENV_MODEL_CHAR_LIMIT, PreferenceEntry, PreferenceOutcome,
    USER_MODEL_CHAR_LIMIT, sync_dialectic_blocks,
};
pub use workflow_miner::{InducedWorkflow, MinerConfig, mine_workflows};
