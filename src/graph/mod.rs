//! Bi-temporal attributed hypergraph storage, AGM belief revision, Tarjan SCC topology, and impact analysis.

pub mod belief_revision;
pub mod communities;
pub mod store;
pub mod topology;

pub use belief_revision::{
    ConflictAlert, RetainAction, RetainOutcome, active_conflicts, contract_node, retain_node,
};
pub use communities::{
    CommunityConfig, CommunityHierarchy, CommunityReport, build_attributed_community_hierarchy,
};
pub use store::{EpisodeOutcome, EpisodeRecord, HypergraphStore, LogEntry};
pub use topology::{
    ArchitectureTopology, CodeLayer, DEFAULT_COMPLEXITY_THRESHOLD, DesignPatternFinding,
    ImpactReport, ModuleMetrics, analyze_impact, analyze_topology, detect_design_patterns,
    git_changed_files,
};
