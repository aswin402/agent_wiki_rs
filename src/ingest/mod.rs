//! Autonomous ingestion and structured extraction for Markdown docs, `SKILL.md` / `AGENTS.md`
//! workspaces, polyglot source code, external boundaries/SQL schemas, and multi-session transcripts.

pub mod artifacts;
pub mod boundaries;
pub mod chunker;
pub mod code_parser;
pub mod deflate_zip;
pub mod examples;
pub mod markdown_parser;
pub mod markitdown;
pub mod merkle;
pub mod sync;
pub mod temporal_anchor;
pub mod transcript;

pub use artifacts::{ArtifactKind, ParsedArtifact, is_artifact_file, parse_artifact_file};
pub use boundaries::{
    BoundaryInterface, BoundaryKind, SqlColumn, SqlForeignKey, SqlTable, extract_boundaries,
    is_sql_file, parse_sql_schema,
};
pub use chunker::{
    ChunkIngestReport, ChunkerConfig, ExtractedPassage, chunk_document_structurally,
    extract_prose_entities, ingest_document_graph_rag,
};
pub use code_parser::{CodeSymbol, ParsedCodeFile, is_supported_code_file, parse_code_file};
pub use deflate_zip::{
    ZipArchive, ZipEntryInfo, ZipSafetyLimits, build_stored_zip, inflate_raw, inflate_zlib,
    is_zip_magic, zlib_encode_stored,
};
pub use examples::{
    LlmsTxtLink, OpenApiEndpoint, ParsedLlmsTxt, ParsedNotebook, ParsedOpenApi, TestExample,
    extract_test_examples, is_ipynb_file, is_llms_txt_file, is_openapi_file, parse_ipynb,
    parse_llms_txt, parse_openapi_spec, render_how_to_guides_md,
};
pub use markdown_parser::{ParsedDoc, parse_markdown_doc};
pub use markitdown::{
    DocumentConverter, DocumentConverterResult, MarkItDown, PRIORITY_GENERIC_FILE_FORMAT,
    PRIORITY_SPECIFIC_FILE_FORMAT, StreamInfo, html_to_markdown, is_markitdown_file,
};
pub use merkle::{MerkleDiff, MerkleDirNode, MerkleFileLeaf, MerkleTree};
pub use sync::{SyncManifest, SyncReport, sync_directory};
pub use temporal_anchor::{
    CalendarDate, extract_session_date, format_temporal_anchor_suffix, resolve_relative_dates,
};
pub use transcript::{
    HttpLlmExtractor, TranscriptIngestReport, TranscriptTurn, ingest_transcript_text,
    ingest_transcript_turns,
};
