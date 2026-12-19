//! Error types for the `agent_wiki_rs` knowledge engine.

use std::fmt;
use std::io;

use crate::model::{EdgeId, NodeId};

/// Errors returned by `agent_wiki_rs` operations.
#[derive(Debug)]
pub enum WikiError {
    /// Referenced node does not exist in the hypergraph.
    NodeNotFound(NodeId),
    /// Referenced hyperedge does not exist in the hypergraph.
    EdgeNotFound(EdgeId),
    /// Input parameters failed validation.
    InvalidInput(String),
    /// Parsing or serialization failed.
    Parse(String),
    /// Filesystem or stream I/O failed.
    Io(io::Error),
}

impl fmt::Display for WikiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NodeNotFound(id) => write!(f, "node not found: {id}"),
            Self::EdgeNotFound(id) => write!(f, "hyperedge not found: {id}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Parse(msg) => write!(f, "parse error: {msg}"),
            Self::Io(err) => write!(f, "i/o error: {err}"),
        }
    }
}

impl std::error::Error for WikiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::NodeNotFound(_)
            | Self::EdgeNotFound(_)
            | Self::InvalidInput(_)
            | Self::Parse(_) => None,
        }
    }
}

impl From<io::Error> for WikiError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Convenience result alias for `agent_wiki_rs`.
pub type Result<T> = std::result::Result<T, WikiError>;
