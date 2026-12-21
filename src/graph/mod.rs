//! Bi-temporal attributed hypergraph storage, AGM belief revision, Tarjan SCC topology, and impact analysis.

pub mod algo;
pub mod belief_revision;
pub mod communities;
pub mod entity_resolution;
pub mod motif;
pub mod stack_graph;
pub mod store;
pub mod topology;

pub use algo::{
    ArticulationNode, BridgeEdge, ChokePoint, CondensationReport, CycleBreakerEdge, DominatorTree,
    PathExplanation, PathHop, SpofReport, compute_dominators, condensation_and_cycle_breakers,
    find_spof, why_connected,
};

pub use belief_revision::{
    ConflictAlert, RetainAction, RetainOutcome, active_conflicts, contract_node, retain_node,
};
pub use communities::{
    CommunityConfig, CommunityDeltaReport, CommunityHierarchy, CommunityReport,
    DynamicCommunitySelection, build_attributed_community_hierarchy,
};
pub use entity_resolution::{
    EntityMergeRecord, EntityResolutionConfig, EntityResolutionReport, jaro_winkler,
    match_entity_titles, resolve_duplicate_entities, resolve_entity_surface_form,
};
pub use motif::{
    MotifEdge, MotifMatch, MotifNode, MotifPattern, MotifSearchReport, find_motif_matches,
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
