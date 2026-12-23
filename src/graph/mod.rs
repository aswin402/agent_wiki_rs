//! Bi-temporal attributed hypergraph storage, AGM belief revision, Tarjan SCC topology, and impact analysis.

pub mod algo;
pub mod belief_revision;
pub mod branch;
pub mod causal;
pub mod charts;
pub mod co_access;
pub mod communities;
pub mod datalog;
pub mod entity_resolution;
pub mod motif;
pub mod nodeset;
pub mod semantic_layer;
pub mod stack_graph;
pub mod store;
pub mod topology;
pub mod trajectory_causal;

pub use algo::{
    ArticulationNode, BridgeEdge, ChokePoint, CondensationReport, CycleBreakerEdge, DominatorTree,
    PathExplanation, PathHop, SpofReport, compute_dominators, condensation_and_cycle_breakers,
    find_spof, why_connected,
};

pub use belief_revision::{
    ConflictAlert, MemAction, MemUpsertOutcome, MemoryDeriveOutcome, MemoryExtendOutcome,
    MemoryHistoryEntry, MemoryHistoryReport, RetainAction, RetainOutcome, active_conflicts,
    contract_node, derive_memory, extend_memory, mem_upsert, memory_history, restore_expired_node,
    retain_node, set_node_immutable,
};
pub use branch::{
    BranchDiffReport, BranchInfo, BranchMergeReport, BranchRegistry, BranchSnapshot,
    CherryPickReport, MergeStrategy, checkout_branch, cherry_pick_nodes, delete_branch,
    diff_branches, fork_branch, list_branches, merge_branch, node_branch_fingerprint,
};
pub use causal::{
    CausalAnalysisReport, CausalChain, CausalChainConfig, CausalHop, SymbolicAnchor,
    find_symbolic_anchors, is_temporally_causal_relation, trace_causal_chains,
};
pub use charts::{
    BackingFileHash, ChartAskResult, ChartHit, ChartIntegrity, ChartRegistry, NavChart,
    chart_codebase_discovery, verify_chart_integrity,
};
pub use co_access::{
    CoAccessConfig, CoAccessPromoteReport, CoAccessTracker, ConsolidationCandidate,
    ConsolidationDrainReport, ConsolidationKind, ConsolidationQueue, drain_consolidation_queue,
    enqueue_consolidation_candidates, promote_co_accessed_edges,
};
pub use communities::{
    CommunityConfig, CommunityDeltaReport, CommunityHierarchy, CommunityReport,
    DynamicCommunitySelection, build_attributed_community_hierarchy,
};
pub use datalog::{
    DatalogAtom, DatalogEvalReport, DatalogFact, DatalogLiteral, DatalogRule, DatalogTerm,
    DerivationStep, evaluate_datalog, parse_datalog_rules, project_store_to_edb,
};
pub use entity_resolution::{
    EntityMergeRecord, EntityResolutionConfig, EntityResolutionReport, jaro_winkler,
    match_entity_titles, resolve_duplicate_entities, resolve_entity_surface_form,
};
pub use motif::{
    MotifEdge, MotifMatch, MotifNode, MotifPattern, MotifSearchReport, find_motif_matches,
};
pub use nodeset::{
    DataPointDraft, MemifyConfig, MemifyReport, NODESET_ANCHOR_TAG, NodeSetMatchMode,
    NodeSetSummary, add_to_node_sets, canonicalize_node_set_name, ensure_node_set,
    find_node_set_anchor, is_node_set_anchor, list_node_sets, matches_node_set_filter,
    node_sets_of, nodes_in_set, retain_data_point, run_memify_enrichment,
};
pub use semantic_layer::{
    AnswerabilityReport, AnswerabilityVerdict, BusinessTerm, CertificationStatus, CertifiedMetric,
    ColumnMeta, ForeignKeyEdge, JoinCardinality, JoinPathPlan, JoinStep, JoinWarning,
    SemanticCatalog, SemanticIngestReport, TableSchemaRecord,
};
pub use stack_graph::{
    FileImportBinding, FileStackGraph, PartialPath, ResolvedDefinition, ResolvedReference, SgEdge,
    SgLocalId, SgNode, SgNodeKind, StackGraphIndex, StackGraphIndexStats,
};
pub use store::{CorpusProfile, EpisodeOutcome, EpisodeRecord, HypergraphStore, LogEntry};
pub use topology::{
    ArchitectureTopology, CodeLayer, DEFAULT_COMPLEXITY_THRESHOLD, DesignPatternFinding,
    ImpactReport, ModuleMetrics, analyze_impact, analyze_topology, detect_design_patterns,
    git_changed_files,
};
pub use trajectory_causal::{
    CausalRootCauseHop, CausalTrajectoryReport, FailureRootCauseReport, TRAJ_OK_KEY,
    TRAJ_READS_KEY, TRAJ_RUN_KEY, TRAJ_STEP_KEY, TRAJ_WRITES_KEY, TrajectoryStep,
    record_causal_trajectory, trace_failure_root_cause,
};
