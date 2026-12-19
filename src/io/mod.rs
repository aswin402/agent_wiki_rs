//! Persistence, Karpathy-style Markdown wiki mirroring, deterministic JSON, and MCP server.

pub mod http;
pub mod json;
pub mod markdown;
pub mod mcp;
pub mod persistence;

pub use http::HttpEmbedder;
pub use json::JsonValue;
pub use markdown::export_markdown_wiki;
pub use mcp::run_mcp_stdio;
pub use persistence::{load_snapshot, save_snapshot};
