//! Sixteen-track comparative benchmark suite evaluating baselines vs `AgentWiki`.

pub mod baselines;
pub mod datasets;
pub mod runner;

pub use runner::{
    BenchmarkSummary, C4CodeWikiSummary, CodeLintFileBackSummary, DeepResearchWikiSummary,
    EccInstinctShieldSummary, OpsSideChannelEvalSummary, SkillOptTextEvalSummary,
    SkillSeekersDriftPackSummary, TopologyImpactSummary, run_all_benchmarks,
};
