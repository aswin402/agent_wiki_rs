//! Closed-loop self-improvement: online credit assignment, atomic project-scoped instincts,
//! MDL workflow induction, offline Dream consolidation, `AgentShield` security auditing,
//! declarative evals, and held-out Pareto validation gates.

pub mod dream;
pub mod drift;
pub mod eval_harness;
pub mod feedback;
pub mod file_back;
pub mod gate;
pub mod instincts;
pub mod lint;
pub mod live_ab;
pub mod scheduler;
pub mod shield;
pub mod skill_opt;
pub mod stats;
pub mod workflow_miner;

pub use dream::{DreamConfig, DreamReport, run_dream_cycle};
pub use drift::{
    DriftConfig, DriftFinding, DriftKind, DriftReport, DriftSeverity, attach_drift_edges,
    detect_doc_code_drift,
};
pub use eval_harness::{
    EvalCase, EvalCaseResult, EvalSuiteReport, parse_eval_suite_json, run_eval_suite,
};
pub use feedback::{EpisodeFeedback, FeedbackSummary, record_episode_feedback};
pub use file_back::{FileBackOutcome, FileBackRequest, file_back_synthesis};
pub use gate::{
    GateDecision, MetaTuneReport, ReplayCase, ReplayMetrics, evaluate_replay, meta_tune_weights,
    validate_and_promote_candidates,
};
pub use instincts::{
    Instinct, InstinctConfig, InstinctDecayReport, InstinctEvolveReport,
    InstinctObservationOutcome, InstinctScope, active_instincts_for_project, contradict_instinct,
    decay_and_prune_instincts, evolve_instincts_to_skills, observe_instinct,
};
pub use lint::{
    KnowledgeGap, LintConfig, LintReport, StaleFinding, StaleReason, run_structural_lint,
};
pub use live_ab::{
    ArmOutcome, ExternalDatasetReport, ExternalQaCase, ExternalQaEvalReport, LiveAbConfig,
    LiveAbReport, LiveAbTask, LiveAbTaskResult, SweBenchInstance, evaluate_external_qa,
    extract_patch_files, ingest_locomo_json, ingest_longmemeval_jsonl, parse_live_ab_manifest_json,
    parse_swebench_tasks_json, run_live_ab_suite, swebench_to_live_ab_tasks,
};
pub use scheduler::{
    PrefetchCandidate, PrefetchPlan, SchedulerConfig, predict_next_turn, prefetch_and_pin_hot_block,
};
pub use shield::{
    SecurityCategory, SecurityFinding, SecuritySeverity, ShieldReport, enforce_shield_quarantine,
    scan_store_security, scan_text_security,
};
pub use skill_opt::{
    RejectedEdit, SkillEditOp, SkillEvalCase, SkillOptConfig, SkillOptReport, SkillPatch,
    evaluate_skill_cases, optimize_skill_text, propose_contrastive_patches, render_unified_diff,
};
pub use stats::{
    AbEvalConfig, AbEvalReport, BootstrapCi, McNemarResult, PairedObservation, evaluate_paired_ab,
    exact_mcnemar, paired_bootstrap_ci, parse_paired_observations_json,
};
pub use workflow_miner::{InducedWorkflow, MinerConfig, mine_workflows};
