//! Core domain types for the bi-temporal attributed hypergraph.

pub mod belief;
pub mod blocks;
pub mod edge;
pub mod id;
pub mod node;
pub mod ontology;
pub mod spatial;
pub mod teams;
pub mod temporal;

pub use belief::{Opinion, SourceTrust};
pub use blocks::{
    BlockEditOp, BlockEditOutcome, BlockVisibility, CoreMemoryBlock, DEFAULT_BLOCK_CHAR_LIMIT,
    apply_block_edit, render_pinned_blocks, render_pinned_blocks_budgeted,
};
pub use edge::{EdgeKind, Hyperedge, Participant, ParticipantRole};
pub use id::{EdgeId, EpisodeId, NodeId, Timestamp};
pub use node::{
    AccessPolicy, AccessVisibility, ActrTrace, BanditStats, ClaimKey, MemoryCategory, MemoryTier,
    Node, NodeDraft, NodeKind, NodeStatus, ResolutionTier, RoutingMode, TierContent,
};
pub use ontology::{AllowedRelation, OntologySchema, OntologyType, OntologyViolation};
pub use spatial::{GeoLocation, haversine_km};
pub use teams::{FixedAssetBinding, TeamRecord, TeamRegistry, TeamRole};
pub use temporal::{AllenRelation, BiTemporal, TemporalQuery, allen_relation_endpoints};
