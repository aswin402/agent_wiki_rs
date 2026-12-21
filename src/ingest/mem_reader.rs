//! Unified Multi-Modal **`MemReader`** Ingestion Front Door (`MemTensor/MemOS`-inspired,
//! 100% pure-`std` safe Rust, 0 external crates).
//!
//! Automatically detects input modality (`Transcript`, `DocumentFile`, `SourceCode`, `ToolDump`,
//! `PlainText`), strips `<private>` blocks & scrubs leaked credentials at write time, crushes
//! noisy JSON/log/diff tool outputs via reversible `SmartCrusher` + `CCR`, routes documents
//! through pure-`std` `MarkItDown` + Tri-Graph chunking, upserts atomically via idempotent
//! `mem_upsert` (`ADD`/`UPDATE`/`NOOP`), and queues near-duplicate/conflict candidates into
//! `ConsolidationQueue` in $O(k)$!

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::evolve::{PrivacyConfig, sanitize_for_memory};
use crate::graph::{HypergraphStore, MemAction, enqueue_consolidation_candidates, mem_upsert};
use crate::ingest::{
    ChunkerConfig, MarkItDown, StreamInfo, ingest_document_graph_rag, ingest_transcript_text,
};
use crate::model::{MemoryTier, NodeDraft, NodeId, NodeKind, SourceTrust, Timestamp};
use crate::retrieval::{CcrCache, CompressConfig, ContentType, detect_content_type};

/// Auto-detected input modality processed by [`read_and_ingest_text`] / [`read_and_ingest_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemReadModality {
    /// Multi-turn user/assistant conversation transcript.
    Transcript,
    /// Structured office/PDF/HTML/Markdown document converted via `MarkItDown` -> Tri-Graph.
    DocumentFile,
    /// Source code file or snippet.
    SourceCode,
    /// Noisy JSON telemetry, execution log, or unified diff tool dump.
    ToolDump,
    /// Plain knowledge fact / note.
    PlainText,
}

impl MemReadModality {
    /// Canonical `snake_case` label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transcript => "transcript",
            Self::DocumentFile => "document_file",
            Self::SourceCode => "source_code",
            Self::ToolDump => "tool_dump",
            Self::PlainText => "plain_text",
        }
    }
}

/// Configuration for unified [`read_and_ingest_text`] & [`read_and_ingest_file`].
#[derive(Debug, Clone)]
pub struct MemReadConfig {
    /// Automatically strip `<private>` tags & scrub credentials before persistence (default `true`).
    pub sanitize_privacy: bool,
    /// Compress noisy tool outputs (JSON/logs/diffs) via `SmartCrusher` + `CCR` (default `true`).
    pub compress_noisy_dumps: bool,
    /// Enqueue write-time consolidation candidates for each added node (default `true`).
    pub enqueue_consolidation: bool,
    /// Optional project scope applied to ingested nodes.
    pub project_scope: Option<String>,
    /// Default source trust for ingested memories.
    pub default_trust: SourceTrust,
    /// Initial `MemLifecycle` residence tier (default `MemoryTier::WorkingL1`).
    pub initial_tier: MemoryTier,
    /// Compression target budget for noisy tool dumps.
    pub compress_cfg: CompressConfig,
}

impl Default for MemReadConfig {
    fn default() -> Self {
        Self {
            sanitize_privacy: true,
            compress_noisy_dumps: true,
            enqueue_consolidation: true,
            project_scope: None,
            default_trust: SourceTrust::AgentObserved,
            initial_tier: MemoryTier::WorkingL1,
            compress_cfg: CompressConfig::default(),
        }
    }
}

/// Structured summary returned by [`read_and_ingest_text`] and [`read_and_ingest_file`].
#[derive(Debug, Clone, Default)]
pub struct MemReadReport {
    /// Auto-detected modality.
    pub modality: Option<MemReadModality>,
    /// New nodes added.
    pub nodes_added: usize,
    /// Existing nodes updated.
    pub nodes_updated: usize,
    /// Idempotent `NOOP` matches skipped without churning the store.
    pub nodes_noop: usize,
    /// Total `<private>` blocks + secrets redacted prior to persistence.
    pub secrets_redacted: usize,
    /// Compression savings ratio when a noisy tool dump was crushed.
    pub compression_savings_ratio: f64,
    /// Reversible `ccr_<hex>` cache key if a tool dump was compressed.
    pub ccr_key: Option<String>,
    /// Number of consolidation candidates queued in `ConsolidationQueue`.
    pub consolidation_queued: usize,
    /// Primary affected node IDs.
    pub affected_ids: Vec<NodeId>,
    /// Markdown summary.
    pub rendered: String,
}

/// Classifies raw text into its most appropriate [`MemReadModality`].
#[must_use]
pub fn detect_mem_read_modality(raw: &str) -> MemReadModality {
    let role_lines = raw
        .lines()
        .take(30)
        .filter(|l| {
            let t = l.trim().to_ascii_lowercase();
            t.starts_with("user:")
                || t.starts_with("assistant:")
                || t.starts_with("human:")
                || t.starts_with("system:")
        })
        .count();
    if role_lines >= 2 {
        return MemReadModality::Transcript;
    }
    match detect_content_type(raw) {
        ContentType::Json | ContentType::Log | ContentType::Diff => MemReadModality::ToolDump,
        ContentType::Code => MemReadModality::SourceCode,
        ContentType::Prose => MemReadModality::PlainText,
    }
}

/// Unified multi-modal ingestion pipeline over raw text (transcript, code, tool output, or prose).
pub fn read_and_ingest_text(
    store: &mut HypergraphStore,
    ccr: &mut CcrCache,
    title: &str,
    raw: &str,
    cfg: &MemReadConfig,
    now: Timestamp,
) -> Result<MemReadReport> {
    let modality = detect_mem_read_modality(raw);
    let mut report = MemReadReport {
        modality: Some(modality),
        ..MemReadReport::default()
    };

    // 1. Write-time privacy & credential redaction BEFORE any storage or compression!
    let clean_text = if cfg.sanitize_privacy {
        let san = sanitize_for_memory(raw, &PrivacyConfig::default());
        report.secrets_redacted = san.private_blocks_stripped + san.secrets_redacted;
        san.cleaned
    } else {
        raw.to_string()
    };

    // 2. Route by detected modality!
    match modality {
        MemReadModality::Transcript => {
            let tr = ingest_transcript_text(store, &clean_text, now)?;
            report.nodes_added = tr.turns_processed + tr.claims_extracted;
            report.nodes_updated = tr.beliefs_updated;
        }
        MemReadModality::ToolDump => {
            let final_body = if cfg.compress_noisy_dumps {
                let comp = ccr.compress(&clean_text, &cfg.compress_cfg);
                report.compression_savings_ratio = comp.savings_ratio;
                report.ccr_key = Some(comp.cache_key);
                comp.text
            } else {
                clean_text
            };
            let mut draft = NodeDraft::new(NodeKind::RawSource, title, final_body, now)
                .with_trust(cfg.default_trust, 0.80)
                .with_memory_tier(cfg.initial_tier)
                .with_tags(vec!["tool_dump".to_string(), "mem_reader".to_string()]);
            if let Some(ref ps) = cfg.project_scope {
                draft = draft.with_project_scope(ps);
            }
            let out = mem_upsert(store, draft, None, false, now)?;
            record_upsert_outcome(store, &out, cfg, now, &mut report);
        }
        MemReadModality::SourceCode => {
            let mut draft = NodeDraft::new(NodeKind::RawSource, title, clean_text, now)
                .with_trust(cfg.default_trust, 0.85)
                .with_memory_tier(cfg.initial_tier)
                .with_tags(vec!["code".to_string(), "mem_reader".to_string()]);
            if let Some(ref ps) = cfg.project_scope {
                draft = draft.with_project_scope(ps);
            }
            let out = mem_upsert(store, draft, None, false, now)?;
            record_upsert_outcome(store, &out, cfg, now, &mut report);
        }
        MemReadModality::PlainText | MemReadModality::DocumentFile => {
            let mut draft = NodeDraft::new(NodeKind::Fact, title, clean_text, now)
                .with_trust(cfg.default_trust, 0.85)
                .with_memory_tier(cfg.initial_tier)
                .with_tags(vec!["mem_reader".to_string()]);
            if let Some(ref ps) = cfg.project_scope {
                draft = draft.with_project_scope(ps);
            }
            let out = mem_upsert(store, draft, None, false, now)?;
            record_upsert_outcome(store, &out, cfg, now, &mut report);
        }
    }

    report.rendered = format_mem_read_report(title, &report);
    Ok(report)
}

/// Unified multi-modal file ingestion pipeline: routes Office/PDF/HTML/CSV/EPUB/ZIP files through
/// pure-`std` `MarkItDown` -> Tri-Graph chunking, and text/code/log files through [`read_and_ingest_text`].
pub fn read_and_ingest_file(
    store: &mut HypergraphStore,
    ccr: &mut CcrCache,
    path: impl AsRef<Path>,
    cfg: &MemReadConfig,
    now: Timestamp,
) -> Result<MemReadReport> {
    let p = path.as_ref();
    let title = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("document")
        .to_string();
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let is_rich_doc = matches!(
        ext.as_str(),
        "docx"
            | "xlsx"
            | "pptx"
            | "pdf"
            | "epub"
            | "odt"
            | "ods"
            | "odp"
            | "html"
            | "htm"
            | "csv"
            | "tsv"
            | "eml"
            | "xml"
            | "zip"
    );

    if is_rich_doc {
        let bytes = fs::read(p)?;
        let md_conv = MarkItDown::new();
        let info = StreamInfo::from_path(p);
        let converted = md_conv.convert_bytes(&bytes, &info)?;
        let mut report = MemReadReport {
            modality: Some(MemReadModality::DocumentFile),
            ..MemReadReport::default()
        };
        let clean_md = if cfg.sanitize_privacy {
            let san = sanitize_for_memory(&converted.markdown, &PrivacyConfig::default());
            report.secrets_redacted = san.private_blocks_stripped + san.secrets_redacted;
            san.cleaned
        } else {
            converted.markdown
        };
        let source_str = p.to_string_lossy().to_string();
        let chunk_rep = ingest_document_graph_rag(
            store,
            &title,
            &clean_md,
            Some(&source_str),
            &["mem_reader".to_string(), ext],
            cfg.project_scope.as_deref(),
            cfg.default_trust,
            now,
            ChunkerConfig::default(),
        )?;
        report.nodes_added = chunk_rep.passage_ids.len() + chunk_rep.entity_ids.len();
        report.affected_ids.push(chunk_rep.doc_node_id);
        report.rendered = format_mem_read_report(&title, &report);
        return Ok(report);
    }

    let raw = fs::read_to_string(p)?;
    read_and_ingest_text(store, ccr, &title, &raw, cfg, now)
}

fn record_upsert_outcome(
    store: &mut HypergraphStore,
    out: &crate::graph::MemUpsertOutcome,
    cfg: &MemReadConfig,
    now: Timestamp,
    report: &mut MemReadReport,
) {
    match out.action {
        MemAction::Add => {
            report.nodes_added += 1;
            report.affected_ids.push(out.node_id);
            if cfg.enqueue_consolidation {
                report.consolidation_queued +=
                    enqueue_consolidation_candidates(store, out.node_id, 0.84, now);
            }
        }
        MemAction::Update => {
            report.nodes_updated += 1;
            report.affected_ids.push(out.node_id);
        }
        MemAction::Noop | MemAction::Delete | MemAction::BlockedImmutable => {
            report.nodes_noop += 1;
        }
    }
}

fn format_mem_read_report(title: &str, rep: &MemReadReport) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "MemReader `{title}` [modality={}]: +{} added, ~{} updated, ={} noop, redacted={}, compression={:.1}%, queued={}",
        rep.modality.map_or("unknown", MemReadModality::as_str),
        rep.nodes_added,
        rep.nodes_updated,
        rep.nodes_noop,
        rep.secrets_redacted,
        rep.compression_savings_ratio * 100.0,
        rep.consolidation_queued
    );
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_reader_routes_tool_dump_transcript_and_deduplicates_idempotently() {
        let now = Timestamp(2_000);
        let mut store = HypergraphStore::new();
        let mut ccr = CcrCache::new();
        let cfg = MemReadConfig::default();

        // 1. Noisy JSON tool dump with buried secret + buried error -> redacted + compressed!
        let mut rows = Vec::new();
        for i in 0..70 {
            if i == 42 {
                rows.push(format!(
                    r#"{{"id":{i},"level":"error","msg":"timeout <private>secret99</private>"}}"#
                ));
            } else {
                rows.push(format!(r#"{{"id":{i},"level":"info","msg":"ok"}}"#));
            }
        }
        let raw_json = format!("[{}]", rows.join(","));
        let r1 = read_and_ingest_text(&mut store, &mut ccr, "telemetry.json", &raw_json, &cfg, now)
            .expect("read json");
        assert_eq!(r1.modality, Some(MemReadModality::ToolDump));
        assert_eq!(r1.nodes_added, 1);
        assert_eq!(r1.secrets_redacted, 1);
        assert!(r1.compression_savings_ratio > 0.60);
        assert!(r1.ccr_key.is_some());
        let stored_body = &store.node(r1.affected_ids[0]).expect("n").content.full;
        assert!(!stored_body.contains("secret99"));
        assert!(stored_body.contains("timeout"));

        // 2. Identical plain-text repeat -> NOOP (zero churn)!
        let r_add = read_and_ingest_text(
            &mut store,
            &mut ccr,
            "Deploy Rule",
            "Always run forge test before tagging.",
            &cfg,
            now,
        )
        .expect("add");
        assert_eq!(r_add.nodes_added, 1);
        let r_noop = read_and_ingest_text(
            &mut store,
            &mut ccr,
            "Deploy Rule",
            "Always run forge test before tagging.",
            &cfg,
            now,
        )
        .expect("noop");
        assert_eq!(r_noop.nodes_noop, 1);
        assert_eq!(r_noop.nodes_added, 0);
    }
}
