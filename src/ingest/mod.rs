//! Autonomous ingestion and structured extraction for Markdown docs, `SKILL.md` / `AGENTS.md`
//! workspaces, polyglot source code, external boundaries/SQL schemas, and multi-session transcripts.

pub mod artifacts;
pub mod ast_grep;
pub mod boundaries;
pub mod chunker;
pub mod code_parser;
pub mod deflate_zip;
pub mod domain_extract;
pub mod examples;
pub mod graph_stanza;
pub mod lineage;
pub mod markdown_parser;
pub mod markitdown;
pub mod mem_reader;
pub mod merkle;
pub mod modal_extract;
pub mod surprise_segmenter;
pub mod sync;
pub mod temporal_anchor;
pub mod transcript;

pub use artifacts::{ArtifactKind, ParsedArtifact, is_artifact_file, parse_artifact_file};
pub use ast_grep::{
    AstMatch, AstPattern, AstRule, AstYamlRule, CstKind, CstNode, CstTree, MetaVarEnv, SyntaxItem,
    TokKind, Token, apply_fix_template, lex_source, parse_ast_rules_yaml,
    render_ast_matches_markdown, run_ast_rule, scan_directory_ast_rules,
    search_directory_ast_pattern,
};
pub use boundaries::{
    BoundaryInterface, BoundaryKind, SqlColumn, SqlForeignKey, SqlTable, extract_boundaries,
    is_sql_file, parse_sql_schema,
};
pub use chunker::{
    ChunkIngestReport, ChunkerConfig, ExtractedPassage, SplitRecursivelyConfig, SyntaxChunk,
    chunk_document_structurally, extract_prose_entities, ingest_document_graph_rag,
    split_recursively,
};
pub use code_parser::{CodeSymbol, ParsedCodeFile, is_supported_code_file, parse_code_file};
pub use deflate_zip::{
    ZipArchive, ZipEntryInfo, ZipSafetyLimits, build_stored_zip, inflate_raw, inflate_zlib,
    is_zip_magic, zlib_encode_stored,
};
pub use domain_extract::{
    DomainExtractionReport, DomainTemplate, ExtractionAutoType, SlotRule, builtin_domain_templates,
    extract_geo_from_text, extract_with_template, find_builtin_template,
    parse_domain_templates_yaml,
};
pub use examples::{
    LlmsTxtLink, OpenApiEndpoint, ParsedLlmsTxt, ParsedNotebook, ParsedOpenApi, TestExample,
    extract_test_examples, is_ipynb_file, is_llms_txt_file, is_openapi_file, parse_ipynb,
    parse_llms_txt, parse_openapi_spec, render_how_to_guides_md,
};
pub use graph_stanza::{
    GraphStanza, StanzaApplyReport, StanzaEdgeSpec, StanzaNodeSpec, apply_stanzas_to_store,
    default_framework_stanzas, parse_stanzas_yaml,
};
pub use lineage::{
    LineageOrigin, LineageReconcileReport, LineageTrackingTable, NodeLineageTrace,
    SourceLineageEntry, SourceLineageImpact, SourceMemoRecord,
};
pub use markdown_parser::{ParsedDoc, parse_markdown_doc};
pub use markitdown::{
    DocumentConverter, DocumentConverterResult, MarkItDown, PRIORITY_GENERIC_FILE_FORMAT,
    PRIORITY_SPECIFIC_FILE_FORMAT, StreamInfo, html_to_markdown, is_markitdown_file,
};
pub use mem_reader::{
    MemReadConfig, MemReadModality, MemReadReport, detect_mem_read_modality, read_and_ingest_file,
    read_and_ingest_text,
};
pub use merkle::{MerkleDiff, MerkleDirNode, MerkleFileLeaf, MerkleTree};
pub use modal_extract::{
    ColumnNumericStats, ContentModality, ModalExtractionReport, ParsedDiagram, ParsedEquation,
    ParsedTable, extract_modal_entities_from_markdown, parse_markdown_diagrams,
    parse_markdown_equations, parse_markdown_tables,
};
pub use surprise_segmenter::{
    EpisodicEvent, SurpriseSegmentConfig, SurpriseSegmentReport, ingest_surprise_segmented_stream,
    segment_and_filter_stream,
};
pub use sync::{SyncManifest, SyncReport, sync_directory};
pub use temporal_anchor::{
    CalendarDate, extract_session_date, format_temporal_anchor_suffix, resolve_relative_dates,
};
pub use transcript::{
    HttpLlmExtractor, TranscriptIngestReport, TranscriptTurn, ingest_transcript_text,
    ingest_transcript_turns,
};
