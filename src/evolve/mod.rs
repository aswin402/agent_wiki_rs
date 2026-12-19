//! Closed-loop self-improvement: online credit assignment, MDL workflow induction,
//! offline Dream consolidation, and held-out Pareto validation gates.

pub mod dream;
pub mod feedback;
pub mod file_back;
pub mod gate;
pub mod lint;
pub mod workflow_miner;

pub use dream::{DreamConfig, DreamReport, run_dream_cycle};
pub use feedback::{EpisodeFeedback, FeedbackSummary, record_episode_feedback};
pub use file_back::{FileBackOutcome, FileBackRequest, file_back_synthesis};
pub use gate::{
    GateDecision, MetaTuneReport, ReplayCase, ReplayMetrics, evaluate_replay, meta_tune_weights,
    validate_and_promote_candidates,
};
pub use lint::{
    KnowledgeGap, LintConfig, LintReport, StaleFinding, StaleReason, run_structural_lint,
};
pub use workflow_miner::{InducedWorkflow, MinerConfig, mine_workflows};
