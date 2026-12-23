//! Fifty-track comparative benchmark suite evaluating baselines vs `AgentWiki`.

pub mod baselines;
pub mod datasets;
pub mod runner;

pub use runner::{
    AdversarialOsContextStressSummary, AgentErgonomicsAndSpeedV0210Summary,
    AlgorithmicPurificationV2V0250Summary, AlgorithmicPurificationV070Summary,
    AutoOntologyHindsightHyperGraphV0190Summary, AutonomousLoopScaleSummary, BenchmarkSummary,
    BlocksVfsTrajectorySummary, C4CodeWikiSummary, CapnHeadroomOkfMemosV0140Summary,
    CocoCogneeLettaV0150Summary, CodeLintFileBackSummary, CognitiveFrontier2026V0260Summary,
    DeepResearchWikiSummary, DoxOkfInteropSummary, EccInstinctShieldSummary,
    FourBitNeuralFrontierSummary, HeadroomCompressCacheSummary, HybridGraphRagSummary,
    IweTencentOpenKbV0160Summary, LeannMarkItDownV090Summary, LifelongSelfImprovementSummary,
    LiveAbExternalBenchSummary, LlamaCppAsymmetricEmbedAndJuliaV0200Summary,
    Mem0SedimentAxonioV0130Summary, OntologyRouterCubeSchedulerSummary,
    OpenVikingGraphRagV060Summary, OpsSideChannelEvalSummary, ProductionFrontierV050Summary,
    ProductionRuntimeV0260Summary, RagAnythingKotaemonR2rRagasV0220Summary,
    RagasGraphRagRsV080Summary, SecuritySpeedFrontierV0170Summary,
    SemanticaLlamaPgGraphitiV0180Summary, SignetDistillPrivacyTimelineV0110Summary,
    SignetPersistenceEd25519LiveDistillV0120Summary, SkillOptTextEvalSummary,
    SkillSeekersDriftPackSummary, SupermemoryQAnythingMemorillaV0240Summary, TopologyImpactSummary,
    TurboQuantPetgraphAstGrepStackGraphV010Summary, WalWatchScaleSummary,
    XMemoryMemoPageIndexV2V0230Summary, run_all_benchmarks,
};
