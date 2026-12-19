//! Ten-track comparative benchmark suite evaluating baselines vs `AgentWiki`.

pub mod baselines;
pub mod datasets;
pub mod runner;

pub use runner::{
    BenchmarkSummary, CodeLintFileBackSummary, DeepResearchWikiSummary, run_all_benchmarks,
};
