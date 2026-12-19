//! Autonomous ingestion and structured extraction for Markdown docs, `SKILL.md` / `AGENTS.md`
//! workspaces, and multi-session conversational/agent transcripts.

pub mod code_parser;
pub mod markdown_parser;
pub mod sync;
pub mod transcript;

pub use code_parser::{CodeSymbol, ParsedCodeFile, is_supported_code_file, parse_code_file};
pub use markdown_parser::{ParsedDoc, parse_markdown_doc};
pub use sync::{SyncManifest, SyncReport, sync_directory};
pub use transcript::{
    HttpLlmExtractor, TranscriptIngestReport, TranscriptTurn, ingest_transcript_text,
    ingest_transcript_turns,
};
