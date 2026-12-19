//! Twenty-three-track comparative benchmark suite evaluating baselines vs `AgentWiki`.

pub mod baselines;
pub mod datasets;
pub mod runner;

pub use runner::{
    AdversarialOsContextStressSummary, BenchmarkSummary, BlocksVfsTrajectorySummary,
    C4CodeWikiSummary, CodeLintFileBackSummary, DeepResearchWikiSummary, DoxOkfInteropSummary,
    EccInstinctShieldSummary, HeadroomCompressCacheSummary, LiveAbExternalBenchSummary,
    OntologyRouterCubeSchedulerSummary, OpsSideChannelEvalSummary, SkillOptTextEvalSummary,
    SkillSeekersDriftPackSummary, TopologyImpactSummary, WalWatchScaleSummary, run_all_benchmarks,
};
