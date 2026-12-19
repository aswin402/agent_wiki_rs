//! Core domain types for the bi-temporal attributed hypergraph.

pub mod belief;
pub mod edge;
pub mod id;
pub mod node;
pub mod temporal;

pub use belief::{Opinion, SourceTrust};
pub use edge::{EdgeKind, Hyperedge, Participant, ParticipantRole};
pub use id::{EdgeId, EpisodeId, NodeId, Timestamp};
pub use node::{
    ActrTrace, BanditStats, ClaimKey, Node, NodeDraft, NodeKind, NodeStatus, ResolutionTier,
    RoutingMode, TierContent,
};
pub use temporal::{BiTemporal, TemporalQuery};
