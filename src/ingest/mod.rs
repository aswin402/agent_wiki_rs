//! Autonomous ingestion and structured extraction for Markdown docs, `SKILL.md` / `AGENTS.md`
//! workspaces, polyglot source code, external boundaries/SQL schemas, and multi-session transcripts.

pub mod artifacts;
pub mod boundaries;
pub mod code_parser;
pub mod markdown_parser;
pub mod sync;
pub mod transcript;

pub use artifacts::{ArtifactKind, ParsedArtifact, is_artifact_file, parse_artifact_file};
pub use boundaries::{
    BoundaryInterface, BoundaryKind, SqlColumn, SqlForeignKey, SqlTable, extract_boundaries,
    is_sql_file, parse_sql_schema,
};
pub use code_parser::{CodeSymbol, ParsedCodeFile, is_supported_code_file, parse_code_file};
pub use markdown_parser::{ParsedDoc, parse_markdown_doc};
pub use sync::{SyncManifest, SyncReport, sync_directory};
pub use transcript::{
    HttpLlmExtractor, TranscriptIngestReport, TranscriptTurn, ingest_transcript_text,
    ingest_transcript_turns,
};
