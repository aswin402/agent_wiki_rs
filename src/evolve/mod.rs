//! Closed-loop self-improvement: online credit assignment, MDL workflow induction,
//! offline Dream consolidation, and held-out Pareto validation gates.

pub mod dream;
pub mod feedback;
pub mod gate;
pub mod workflow_miner;

pub use dream::{DreamConfig, DreamReport, run_dream_cycle};
pub use feedback::{EpisodeFeedback, FeedbackSummary, record_episode_feedback};
pub use gate::{
    GateDecision, MetaTuneReport, ReplayCase, ReplayMetrics, evaluate_replay, meta_tune_weights,
    validate_and_promote_candidates,
};
pub use workflow_miner::{InducedWorkflow, MinerConfig, mine_workflows};
