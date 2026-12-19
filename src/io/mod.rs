//! Persistence, Karpathy-style Markdown wiki mirroring, deterministic Mermaid diagrams,
//! auto-compiled codebase wikis, local HTTP viewer, deterministic JSON, and MCP server.

pub mod compile_wiki;
pub mod http;
pub mod json;
pub mod markdown;
pub mod mcp;
pub mod mermaid;
pub mod persistence;
pub mod static_site;
pub mod web;

pub use compile_wiki::{CompileWikiReport, WikiVerbosity, compile_wiki_tree};
pub use http::HttpEmbedder;
pub use json::JsonValue;
pub use markdown::export_markdown_wiki;
pub use mcp::run_mcp_stdio;
pub use mermaid::{
    render_architecture_mermaid, render_belief_timeline_mermaid, render_c4_architecture_mermaid,
    render_er_mermaid, render_sequence_mermaid, render_subgraph_mermaid, render_workflow_mermaid,
};
pub use persistence::{load_full_snapshot, load_snapshot, save_full_snapshot, save_snapshot};
pub use static_site::{StaticSiteReport, export_static_site};
pub use web::{HttpResponse, handle_http_request, serve_web_ui};
