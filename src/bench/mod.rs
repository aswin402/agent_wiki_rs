//! Eighteen-track comparative benchmark suite evaluating baselines vs `AgentWiki`.

pub mod baselines;
pub mod datasets;
pub mod runner;

pub use runner::{
    BenchmarkSummary, C4CodeWikiSummary, CodeLintFileBackSummary, DeepResearchWikiSummary,
    DoxOkfInteropSummary, EccInstinctShieldSummary, HeadroomCompressCacheSummary,
    OpsSideChannelEvalSummary, SkillOptTextEvalSummary, SkillSeekersDriftPackSummary,
    TopologyImpactSummary, run_all_benchmarks,
};
