//! Bi-temporal attributed hypergraph storage and AGM belief revision engine.

pub mod belief_revision;
pub mod store;

pub use belief_revision::{
    ConflictAlert, RetainAction, RetainOutcome, active_conflicts, contract_node, retain_node,
};
pub use store::{EpisodeOutcome, EpisodeRecord, HypergraphStore, LogEntry};
