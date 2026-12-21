//! Thirty-four-track comparative benchmark suite evaluating baselines vs `AgentWiki`.

pub mod baselines;
pub mod datasets;
pub mod runner;

pub use runner::{
    AdversarialOsContextStressSummary, AlgorithmicPurificationV070Summary,
    AutonomousLoopScaleSummary, BenchmarkSummary, BlocksVfsTrajectorySummary, C4CodeWikiSummary,
    CodeLintFileBackSummary, DeepResearchWikiSummary, DoxOkfInteropSummary,
    EccInstinctShieldSummary, FourBitNeuralFrontierSummary, HeadroomCompressCacheSummary,
    HybridGraphRagSummary, LeannMarkItDownV090Summary, LifelongSelfImprovementSummary,
    LiveAbExternalBenchSummary, OntologyRouterCubeSchedulerSummary, OpenVikingGraphRagV060Summary,
    OpsSideChannelEvalSummary, ProductionFrontierV050Summary, RagasGraphRagRsV080Summary,
    SignetDistillPrivacyTimelineV0110Summary, SkillOptTextEvalSummary,
    SkillSeekersDriftPackSummary, TopologyImpactSummary,
    TurboQuantPetgraphAstGrepStackGraphV010Summary, WalWatchScaleSummary, run_all_benchmarks,
};
