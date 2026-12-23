//! Three-Stream Doc-vs-Code Automated Drift & Conflict Detector (`Skill_Seekers`-inspired).
//!
//! Cross-checks **Docs/Skills** against **Parsed Source Code Symbols** and **External Boundaries**
//! (`CLI`, `HTTP`, `MCP`, `OpenAPI`) to deterministically surface three drift classes:
//! 1. **`MissingInDocs`**: Exported public APIs or boundaries in code with zero documentation coverage.
//! 2. **`MissingInCode`**: Documented code functions, file paths, or HTTP routes that no longer exist in code.
//! 3. **`SignatureMismatch`**: Documented function signatures/calls whose parameter counts diverge from live code.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{
    BiTemporal, EdgeKind, NodeId, NodeKind, NodeStatus, Opinion, Participant, ParticipantRole,
    Timestamp,
};

/// Category of doc-vs-code conflict detected by [`detect_doc_code_drift`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriftKind {
    /// Public API or boundary exists in source code but is absent from documentation/skills.
    MissingInDocs,
    /// Symbol, file path, or endpoint is cited in documentation but missing from live code.
    MissingInCode,
    /// Documented function signature/call parameter count disagrees with live source code.
    SignatureMismatch,
}

impl DriftKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MissingInDocs => "missing_in_docs",
            Self::MissingInCode => "missing_in_code",
            Self::SignatureMismatch => "signature_mismatch",
        }
    }
}

/// Severity classification of a drift finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriftSeverity {
    /// Contract break (deleted API or signature mismatch).
    High,
    /// Undocumented public boundary or core symbol.
    Medium,
    /// Minor undocumented helper symbol.
    Low,
}

impl DriftSeverity {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }
}

/// Single doc-vs-code drift finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriftFinding {
    /// Drift classification.
    pub kind: DriftKind,
    /// Severity level.
    pub severity: DriftSeverity,
    /// Symbol, file path, or boundary endpoint involved.
    pub identifier: String,
    /// Documentation node ID if applicable.
    pub doc_node: Option<NodeId>,
    /// Code or boundary node ID if applicable.
    pub code_node: Option<NodeId>,
    /// Grounded source location (`file:line` or doc path).
    pub location: String,
    /// Human-readable explanation of the discrepancy.
    pub detail: String,
}

/// Configuration knobs for [`detect_doc_code_drift`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriftConfig {
    /// Check exported public code symbols for `missing_in_docs` (default `true`).
    pub check_missing_in_docs: bool,
    /// Check documented calls/paths/routes for `missing_in_code` (default `true`).
    pub check_missing_in_code: bool,
    /// Check documented function parameter lists against live code signatures (default `true`).
    pub check_signature_mismatch: bool,
    /// Include non-boundary helper symbols in `missing_in_docs` (default `true`).
    pub include_code_symbols_in_missing_docs: bool,
}

impl Default for DriftConfig {
    fn default() -> Self {
        Self {
            check_missing_in_docs: true,
            check_missing_in_code: true,
            check_signature_mismatch: true,
            include_code_symbols_in_missing_docs: true,
        }
    }
}

/// Complete three-stream doc-vs-code drift audit report.
#[derive(Debug, Clone, Default)]
pub struct DriftReport {
    /// All detected drift findings sorted deterministically by `(severity, kind, identifier)`.
    pub findings: Vec<DriftFinding>,
    /// Number of documentation/skill nodes inspected.
    pub doc_nodes_scanned: usize,
    /// Number of code symbol & boundary nodes inspected.
    pub code_nodes_scanned: usize,
    /// Count of `missing_in_docs` findings.
    pub missing_in_docs: usize,
    /// Count of `missing_in_code` findings.
    pub missing_in_code: usize,
    /// Count of `signature_mismatch` findings.
    pub signature_mismatch: usize,
}

impl DriftReport {
    /// Renders a structured Markdown drift audit report (`8_DRIFT_REPORT.md`).
    #[must_use]
    pub fn to_markdown(&self, store: &HypergraphStore) -> String {
        let mut out = format!(
            "# AgentWiki Three-Stream Doc-vs-Code Drift Report\n\n\
             - **Docs Scanned:** {} | **Code Symbols & Boundaries Scanned:** {}\n\
             - **Total Drift Findings:** {} (`missing_in_docs`={}, `missing_in_code`={}, `signature_mismatch`={})\n",
            self.doc_nodes_scanned,
            self.code_nodes_scanned,
            self.findings.len(),
            self.missing_in_docs,
            self.missing_in_code,
            self.signature_mismatch,
        );

        if self.findings.is_empty() {
            out.push_str("\nNo documentation-vs-code drift detected.\n");
            return out;
        }

        for (heading, kind) in [
            (
                "Signature Mismatches (`signature_mismatch`)",
                DriftKind::SignatureMismatch,
            ),
            (
                "Documented But Missing In Code (`missing_in_code`)",
                DriftKind::MissingInCode,
            ),
            (
                "Undocumented Public APIs & Boundaries (`missing_in_docs`)",
                DriftKind::MissingInDocs,
            ),
        ] {
            let group: Vec<&DriftFinding> =
                self.findings.iter().filter(|f| f.kind == kind).collect();
            if group.is_empty() {
                continue;
            }
            let _ = writeln!(out, "\n## {heading} ({})\n", group.len());
            for f in group.iter().take(60) {
                let doc_ctx = f
                    .doc_node
                    .and_then(|id| store.node(id))
                    .map_or_else(String::new, |n| format!(" [doc `{}`: {}]", n.id, n.title));
                let _ = writeln!(
                    out,
                    "- **[{}]** `{}` @ `{}`{} — {}",
                    f.severity.as_str(),
                    f.identifier,
                    f.location,
                    doc_ctx,
                    f.detail
                );
            }
            if group.len() > 60 {
                let _ = writeln!(out, "- *...and {} more findings*", group.len() - 60);
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct LiveSymbol {
    node_id: NodeId,
    name: String,
    signature: String,
    param_count: Option<usize>,
    has_optional_or_variadic: bool,
    is_boundary: bool,
    is_public: bool,
    location: String,
}

/// Runs deterministic three-stream drift detection across active docs, code symbols, and boundaries.
#[must_use]
pub fn detect_doc_code_drift(store: &HypergraphStore, cfg: DriftConfig) -> DriftReport {
    let mut live_symbols: BTreeMap<String, Vec<LiveSymbol>> = BTreeMap::new();
    let mut live_code_files: BTreeSet<String> = BTreeSet::new();
    let mut live_http_routes: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut live_code_identifiers: BTreeSet<String> = BTreeSet::new();
    let mut doc_nodes: Vec<NodeId> = Vec::new();
    let mut all_docs_corpus = String::new();
    let mut code_nodes_scanned = 0_usize;

    for node in store.nodes() {
        if node.status != NodeStatus::Active {
            continue;
        }
        if is_doc_stream_node(node) {
            doc_nodes.push(node.id);
            all_docs_corpus.push('\n');
            all_docs_corpus.push_str(&node.title.to_ascii_lowercase());
            all_docs_corpus.push('\n');
            all_docs_corpus.push_str(&node.content.full.to_ascii_lowercase());
            continue;
        }

        // Code module file paths & inline function names inside module bodies.
        if let Some(ref loc) = node.source_loc {
            let file_only = loc.split(':').next().unwrap_or(loc).trim();
            if is_source_path(file_only) {
                live_code_files.insert(file_only.to_string());
                if let Some(fname) = file_only.rsplit('/').next() {
                    live_code_files.insert(fname.to_string());
                }
            }
        }

        // Collect all identifiers declared inside code module digests/bodies (e.g. impl methods).
        if node.title.starts_with("Module ") && node.tags.iter().any(|t| t == "code") {
            extract_declared_identifiers(&node.content.full, &mut live_code_identifiers);
        }

        // Collect boundary interfaces (HTTP / CLI / MCP / OpenAPI endpoints, excluding spec containers).
        if (node.tags.iter().any(|t| t == "boundary" || t == "openapi")
            || node.title.starts_with("Boundary ["))
            && !node.title.starts_with("OpenAPI ")
        {
            code_nodes_scanned += 1;
            let raw_name = extract_boundary_identifier(&node.title);
            let low = raw_name.to_ascii_lowercase();
            live_code_identifiers.insert(low.clone());
            if node
                .tags
                .iter()
                .any(|t| t == "http" || t == "http-endpoint" || t == "openapi")
                && let Some(route) = extract_route_path(&raw_name)
            {
                live_http_routes.insert(route, node.id);
            }
            live_symbols.entry(low).or_default().push(LiveSymbol {
                node_id: node.id,
                name: raw_name,
                signature: node.content.digest.clone(),
                param_count: None,
                has_optional_or_variadic: false,
                is_boundary: true,
                is_public: true,
                location: node
                    .source_loc
                    .clone()
                    .unwrap_or_else(|| node.id.to_string()),
            });
            continue;
        }

        // Collect code symbols (`CodeDefines` entities).
        if node.kind == NodeKind::Entity
            && node.tags.iter().any(|t| t == "code")
            && !node.title.starts_with("Module ")
            && !node.title.starts_with("Boundary [")
            && !node.title.starts_with("Table ")
            && !node.title.starts_with("Schema ")
        {
            code_nodes_scanned += 1;
            let name = node.title.trim().to_string();
            let low = name.to_ascii_lowercase();
            live_code_identifiers.insert(low.clone());
            let sig = extract_signature_line(&node.content.full)
                .unwrap_or_else(|| node.content.digest.clone());
            let (param_count, has_opt) = parse_signature_param_count(&sig);
            let is_public = is_public_symbol(&sig, &name);
            live_symbols.entry(low).or_default().push(LiveSymbol {
                node_id: node.id,
                name,
                signature: sig,
                param_count,
                has_optional_or_variadic: has_opt,
                is_boundary: false,
                is_public,
                location: node
                    .source_loc
                    .clone()
                    .unwrap_or_else(|| node.id.to_string()),
            });
        }
    }

    // If the store has no code stream yet, drift checks cannot run meaningfully.
    if code_nodes_scanned == 0 && live_code_files.is_empty() {
        return DriftReport {
            doc_nodes_scanned: doc_nodes.len(),
            ..DriftReport::default()
        };
    }

    let mut findings = Vec::new();
    let mut seen_keys: BTreeSet<(DriftKind, String, Option<NodeId>)> = BTreeSet::new();

    // Stream Check 1: MissingInDocs (exported code symbols & boundaries not mentioned in docs).
    if cfg.check_missing_in_docs && !doc_nodes.is_empty() {
        for syms in live_symbols.values() {
            for sym in syms {
                if !sym.is_public {
                    continue;
                }
                if !sym.is_boundary && !cfg.include_code_symbols_in_missing_docs {
                    continue;
                }
                // Skip very short generic names, standard trait methods, and fluent `with_*` builder setters.
                if sym.name.len() < 4
                    || is_generic_name(&sym.name)
                    || (sym.name.starts_with("with_") && sym.signature.contains("self"))
                {
                    continue;
                }
                let needle = if sym.is_boundary {
                    extract_route_path(&sym.name).unwrap_or_else(|| sym.name.to_ascii_lowercase())
                } else {
                    sym.name.to_ascii_lowercase()
                };
                if !all_docs_corpus.contains(&needle)
                    && seen_keys.insert((
                        DriftKind::MissingInDocs,
                        sym.name.clone(),
                        Some(sym.node_id),
                    ))
                {
                    let sev = if sym.is_boundary {
                        DriftSeverity::Medium
                    } else {
                        DriftSeverity::Low
                    };
                    findings.push(DriftFinding {
                        kind: DriftKind::MissingInDocs,
                        severity: sev,
                        identifier: sym.name.clone(),
                        doc_node: None,
                        code_node: Some(sym.node_id),
                        location: sym.location.clone(),
                        detail: if sym.is_boundary {
                            format!(
                                "Exported boundary `{}` is not documented in any active doc/skill",
                                sym.name
                            )
                        } else {
                            format!(
                                "Public symbol `{}` (`{}`) has no mention in active docs/skills",
                                sym.name, sym.signature
                            )
                        },
                    });
                }
            }
        }
    }

    // Stream Checks 2 & 3: MissingInCode + SignatureMismatch from backticked API spans in docs.
    if cfg.check_missing_in_code || cfg.check_signature_mismatch {
        for &doc_id in &doc_nodes {
            let Some(doc) = store.node(doc_id) else {
                continue;
            };
            // Skip structural historical archive/release logs (detected via OKF type, explicit
            // tags, or >= 3 versioned/chronological release headings — not hardcoded filenames!).
            if is_historical_archive_doc(doc) {
                continue;
            }
            let doc_loc = doc.source_loc.clone().unwrap_or_else(|| doc.title.clone());

            for span in extract_inline_code_spans(&doc.content.full) {
                // 2a. Source file path references (e.g. `src/foo/bar.rs`).
                if cfg.check_missing_in_code
                    && is_explicit_repo_source_ref(&span)
                    && !live_code_files.contains(&span)
                    && !live_code_files.iter().any(|p| p.ends_with(&span))
                    && seen_keys.insert((DriftKind::MissingInCode, span.clone(), Some(doc_id)))
                {
                    findings.push(DriftFinding {
                        kind: DriftKind::MissingInCode,
                        severity: DriftSeverity::High,
                        identifier: span.clone(),
                        doc_node: Some(doc_id),
                        code_node: None,
                        location: doc_loc.clone(),
                        detail: format!(
                            "Referenced source file `{span}` does not exist in synced codebase"
                        ),
                    });
                    continue;
                }

                // 2b. HTTP route references (e.g. `GET /api/v1/legacy` or `/api/legacy`).
                if cfg.check_missing_in_code
                    && !live_http_routes.is_empty()
                    && let Some(route) = extract_explicit_doc_route(&span)
                    && !live_http_routes.contains_key(&route)
                    && seen_keys.insert((DriftKind::MissingInCode, route.clone(), Some(doc_id)))
                {
                    findings.push(DriftFinding {
                        kind: DriftKind::MissingInCode,
                        severity: DriftSeverity::High,
                        identifier: route.clone(),
                        doc_node: Some(doc_id),
                        code_node: None,
                        location: doc_loc.clone(),
                        detail: format!("Documented HTTP route `{route}` not found in live code/OpenAPI boundaries"),
                    });
                    continue;
                }

                // 2c & 3. Function signature / explicit call references: `fn foo(a, b)` or `foo(a, b)`.
                if let Some(doc_call) = parse_doc_function_ref(&span) {
                    let key = doc_call.name.to_ascii_lowercase();
                    if is_generic_name(&doc_call.name) || is_stdlib_call(&doc_call.name) {
                        continue;
                    }
                    if let Some(live_list) = live_symbols.get(&key) {
                        // Symbol exists in code -> check SignatureMismatch if doc gave explicit params!
                        if cfg.check_signature_mismatch
                            && (doc_call.is_explicit_decl || doc_call.param_count > 0)
                        {
                            let any_matches = live_list.iter().any(|sym| match sym.param_count {
                                None => true,
                                Some(live_n) => {
                                    live_n == doc_call.param_count
                                        || (sym.has_optional_or_variadic
                                            && doc_call.param_count <= live_n)
                                }
                            });
                            if !any_matches
                                && let Some(primary) = live_list.first()
                                && let Some(live_n) = primary.param_count
                                && seen_keys.insert((
                                    DriftKind::SignatureMismatch,
                                    doc_call.name.clone(),
                                    Some(doc_id),
                                ))
                            {
                                findings.push(DriftFinding {
                                    kind: DriftKind::SignatureMismatch,
                                    severity: DriftSeverity::High,
                                    identifier: doc_call.name.clone(),
                                    doc_node: Some(doc_id),
                                    code_node: Some(primary.node_id),
                                    location: format!("{} vs {}", doc_loc, primary.location),
                                    detail: format!(
                                        "Docs specify {} param(s) in `{}` but live code `{}` expects {} param(s)",
                                        doc_call.param_count, span, primary.signature, live_n
                                    ),
                                });
                            }
                        }
                    } else if cfg.check_missing_in_code
                        && !live_code_identifiers.contains(&key)
                        && (doc_call.is_explicit_decl || doc_call.name.contains('_'))
                        && seen_keys.insert((
                            DriftKind::MissingInCode,
                            doc_call.name.clone(),
                            Some(doc_id),
                        ))
                    {
                        findings.push(DriftFinding {
                            kind: DriftKind::MissingInCode,
                            severity: DriftSeverity::High,
                            identifier: doc_call.name.clone(),
                            doc_node: Some(doc_id),
                            code_node: None,
                            location: doc_loc.clone(),
                            detail: format!(
                                "Documented function `{}` is absent from live parsed codebase",
                                doc_call.name
                            ),
                        });
                    }
                }
            }
        }
    }

    findings.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.identifier.cmp(&b.identifier))
    });

    let missing_in_docs = findings
        .iter()
        .filter(|f| f.kind == DriftKind::MissingInDocs)
        .count();
    let missing_in_code = findings
        .iter()
        .filter(|f| f.kind == DriftKind::MissingInCode)
        .count();
    let signature_mismatch = findings
        .iter()
        .filter(|f| f.kind == DriftKind::SignatureMismatch)
        .count();

    DriftReport {
        findings,
        doc_nodes_scanned: doc_nodes.len(),
        code_nodes_scanned,
        missing_in_docs,
        missing_in_code,
        signature_mismatch,
    }
}

/// Attaches `EdgeKind::DocDriftsFrom` hyperedges to `store` for drift findings linking a doc node
/// and a live code node, returning how many new drift hyperedges were created.
pub fn attach_drift_edges(
    store: &mut HypergraphStore,
    report: &DriftReport,
    now: Timestamp,
) -> usize {
    let mut added = 0_usize;
    for f in &report.findings {
        if let (Some(doc_id), Some(code_id)) = (f.doc_node, f.code_node) {
            let already_linked = store.incident_edges(doc_id).iter().any(|&eid| {
                store.edge(eid).is_some_and(|e| {
                    e.kind == EdgeKind::DocDriftsFrom
                        && e.participants.iter().any(|p| p.node == code_id)
                })
            });
            if !already_linked
                && store
                    .add_hyperedge(
                        EdgeKind::DocDriftsFrom,
                        format!("{}:{}", f.kind.as_str(), f.identifier),
                        vec![
                            Participant::new(doc_id, ParticipantRole::Subject),
                            Participant::new(code_id, ParticipantRole::Object),
                        ],
                        1.0,
                        Opinion::default(),
                        BiTemporal::at(now),
                    )
                    .is_ok()
            {
                added += 1;
            }
        }
    }
    added
}

fn is_doc_stream_node(node: &crate::model::Node) -> bool {
    if node.tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "code"
                | "code-module"
                | "code-symbol"
                | "test-example"
                | "how-to"
                | "sql-table"
                | "artifact"
                | "boundary"
                | "http"
                | "cli"
                | "mcp"
                | "env"
                | "openapi"
                | "notebook"
        )
    }) {
        return false;
    }
    matches!(node.kind, NodeKind::WikiPage | NodeKind::Skill)
        || node
            .source_loc
            .as_deref()
            .is_some_and(|l| l.to_ascii_lowercase().ends_with(".md"))
}

fn is_source_path(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    [
        ".rs", ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".java", ".cs", ".cpp", ".hpp", ".c",
        ".h", ".sql",
    ]
    .iter()
    .any(|ext| low.ends_with(ext))
}

fn is_explicit_repo_source_ref(span: &str) -> bool {
    if span.contains(' ')
        || span.contains('*')
        || span.contains('<')
        || span.contains('>')
        || span.contains('{')
        || span.contains("http")
        || span.starts_with('/')
        || span.starts_with('.')
        || span.contains("/.")
    {
        return false;
    }
    span.contains('/') && is_source_path(span)
}

/// Detects historical release logs, chronological operation logs, and archived benchmark tables
/// structurally (explicit `okf_type` / tags OR >= 3 versioned/timestamped Markdown headings),
/// avoiding fragile filename substring hardcoding.
fn is_historical_archive_doc(doc: &crate::model::Node) -> bool {
    if doc.okf_type.as_deref().is_some_and(|t| {
        matches!(
            t.to_ascii_lowercase().as_str(),
            "changelog" | "log" | "archive" | "benchmark_log"
        )
    }) {
        return true;
    }
    if doc.tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "changelog" | "archived" | "historical" | "drift_report"
        )
    }) {
        return true;
    }
    // Structural heading density: >= 3 headings matching `## [x.y.z]`, `## v1 -> v2`, or `## [t=...]`.
    let versioned_headings = doc
        .content
        .full
        .lines()
        .filter(|line| {
            let t = line.trim();
            if !t.starts_with("## ") && !t.starts_with("### ") {
                return false;
            }
            let rest = t.trim_start_matches('#').trim();
            (rest.starts_with('[')
                && rest
                    .chars()
                    .nth(1)
                    .is_some_and(|c| c.is_ascii_digit() || c == 't'))
                || (rest.starts_with('v')
                    && rest.chars().nth(1).is_some_and(|c| c.is_ascii_digit()))
        })
        .count();
    if versioned_headings >= 3 {
        return true;
    }
    // Whole-word fallback for short un-headed changelog/drift-report docs.
    crate::retrieval::tokenizer::has_whole_word(&doc.title, "changelog")
        || doc.source_loc.as_deref().is_some_and(|loc| {
            crate::retrieval::tokenizer::has_whole_word(loc, "changelog")
                || crate::retrieval::tokenizer::has_whole_word(loc, "benchmark_log")
        })
}

fn extract_boundary_identifier(title: &str) -> String {
    for prefix in [
        "Boundary [http] ",
        "Boundary [cli] ",
        "Boundary [mcp] ",
        "Boundary [env] ",
        "Boundary [openapi] ",
        "HTTP Endpoint ",
        "CLI Command ",
        "MCP Tool ",
        "ENV Var ",
        "OpenAPI Endpoint ",
    ] {
        if let Some(rest) = title.strip_prefix(prefix) {
            return rest.trim().to_string();
        }
    }
    title.trim().to_string()
}

fn extract_route_path(text: &str) -> Option<String> {
    for token in text.split_whitespace() {
        let cleaned = token.trim_matches(|c| c == '"' || c == '\'' || c == '`');
        if cleaned.starts_with('/')
            && cleaned.len() >= 3
            && !cleaned.contains('<')
            && !cleaned.contains('{')
        {
            let without_q = cleaned.split('?').next().unwrap_or(cleaned);
            return Some(without_q.to_ascii_lowercase());
        }
    }
    None
}

fn extract_explicit_doc_route(span: &str) -> Option<String> {
    let trimmed = span.trim();
    let has_verb = ["GET ", "POST ", "PUT ", "PATCH ", "DELETE "]
        .iter()
        .any(|v| trimmed.starts_with(v));
    if has_verb
        || trimmed.starts_with("/api/")
        || trimmed.starts_with("/v1/")
        || trimmed.starts_with("/v2/")
    {
        extract_route_path(trimmed)
    } else {
        None
    }
}

fn extract_signature_line(body: &str) -> Option<String> {
    let mut in_text_fence = false;
    for line in body.lines() {
        let t = line.trim();
        if t.starts_with("```text") {
            in_text_fence = true;
            continue;
        }
        if t.starts_with("```") {
            in_text_fence = false;
            continue;
        }
        if in_text_fence && !t.is_empty() {
            return Some(t.to_string());
        }
        if let Some(rest) = t.strip_prefix("Signature:") {
            return Some(rest.trim().to_string());
        }
        if t.starts_with("pub fn ")
            || t.starts_with("pub async fn ")
            || t.starts_with("fn ")
            || t.starts_with("def ")
            || t.starts_with("export function ")
            || t.starts_with("function ")
            || t.starts_with("func ")
        {
            return Some(t.to_string());
        }
    }
    None
}

fn is_public_symbol(sig: &str, name: &str) -> bool {
    if name.starts_with('_') || name.starts_with("test_") {
        return false;
    }
    let s = sig.trim();
    if s.starts_with("pub(crate)") || s.starts_with("pub(super)") || s.starts_with("private ") {
        return false;
    }
    s.starts_with("pub ")
        || s.starts_with("export ")
        || s.starts_with("public ")
        || s.starts_with("def ")
        || s.starts_with("class ")
        || (s.starts_with("func ") && name.chars().next().is_some_and(char::is_uppercase))
}

fn parse_signature_param_count(sig: &str) -> (Option<usize>, bool) {
    let Some(open) = sig.find('(') else {
        return (None, false);
    };
    let rest = &sig[open + 1..];
    // Find matching closing paren ignoring nested generics/parens.
    let mut depth = 1_usize;
    let mut close_idx = None;
    for (i, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end) = close_idx else {
        return (None, false);
    };
    let inner = rest[..end].trim();
    if inner.is_empty() {
        return (Some(0), false);
    }
    let params = split_top_level_params(inner);
    let mut count = 0_usize;
    let mut has_opt = false;
    for p in params {
        let pt = p.trim();
        if pt.is_empty() {
            continue;
        }
        // Exclude receiver params (`self`, `&self`, `&mut self`, `cls`).
        if pt == "self"
            || pt == "&self"
            || pt == "&mut self"
            || pt == "mut self"
            || pt == "cls"
            || pt.starts_with("self:")
        {
            continue;
        }
        if pt.contains('=') || pt.contains("...") || pt.starts_with('*') || pt.contains("?:") {
            has_opt = true;
        }
        count += 1;
    }
    (Some(count), has_opt)
}

fn split_top_level_params(inner: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0_usize;
    let mut depth_angle = 0_usize;
    let mut depth_paren = 0_usize;
    let mut depth_brack = 0_usize;

    for (i, ch) in inner.char_indices() {
        match ch {
            '<' => depth_angle += 1,
            '>' => depth_angle = depth_angle.saturating_sub(1),
            '(' => depth_paren += 1,
            ')' => depth_paren = depth_paren.saturating_sub(1),
            '[' => depth_brack += 1,
            ']' => depth_brack = depth_brack.saturating_sub(1),
            ',' if depth_angle == 0 && depth_paren == 0 && depth_brack == 0 => {
                out.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&inner[start..]);
    out
}

#[derive(Debug)]
struct DocFuncRef {
    name: String,
    param_count: usize,
    is_explicit_decl: bool,
}

fn parse_doc_function_ref(span: &str) -> Option<DocFuncRef> {
    let t = span.trim();
    if t.contains('\n') || t.len() > 140 {
        return None;
    }
    let is_explicit_decl = t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("def ")
        || t.starts_with("function ")
        || t.starts_with("export function ")
        || t.starts_with("func ");

    let cleaned = t
        .trim_start_matches("pub ")
        .trim_start_matches("async ")
        .trim_start_matches("export ")
        .trim_start_matches("fn ")
        .trim_start_matches("def ")
        .trim_start_matches("function ")
        .trim_start_matches("func ")
        .trim();

    let open = cleaned.find('(')?;
    let close = cleaned.rfind(')')?;
    if close <= open {
        return None;
    }
    let head = cleaned[..open].trim();
    // Skip method calls like `obj.method(...)` or chained paths unless simple identifier / `mod::fn`.
    if head.contains('.') || head.contains(' ') || head.contains('!') {
        return None;
    }
    let name = head.rsplit("::").next().unwrap_or(head);
    if name.len() < 4 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    if name.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    let inner = cleaned[open + 1..close].trim();
    // Skip ellipses like `foo(...)` as shorthand mentions.
    if inner == "..." || inner == ".." {
        return Some(DocFuncRef {
            name: name.to_string(),
            param_count: 0,
            is_explicit_decl: false,
        });
    }
    let (p_opt, _) = parse_signature_param_count(&cleaned[..=close]);
    Some(DocFuncRef {
        name: name.to_string(),
        param_count: p_opt.unwrap_or(0),
        is_explicit_decl,
    })
}

fn extract_inline_code_spans(markdown: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'`' {
                let start = i + 1;
                if let Some(rel_end) = line[start..].find('`') {
                    let span = line[start..start + rel_end].trim();
                    if !span.is_empty() && span.len() <= 140 {
                        out.push(span.to_string());
                    }
                    i = start + rel_end + 1;
                    continue;
                }
            }
            i += 1;
        }
    }
    out
}

fn extract_declared_identifiers(body: &str, out: &mut BTreeSet<String>) {
    for token in body.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if token.len() >= 4 {
            out.insert(token.to_ascii_lowercase());
        }
    }
}

fn is_generic_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "main"
            | "new"
            | "default"
            | "from"
            | "into"
            | "clone"
            | "fmt"
            | "hash"
            | "drop"
            | "deref"
            | "as_str"
            | "raw"
            | "len"
            | "is_empty"
            | "init"
            | "run"
            | "test"
            | "tests"
            | "build"
            | "parse"
            | "load"
            | "save"
            | "get"
            | "set"
            | "name"
            | "kind"
            | "value"
            | "error"
            | "result"
            | "config"
            | "report"
            | "index"
    )
}

fn is_stdlib_call(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "println"
            | "eprintln"
            | "format"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "print"
            | "range"
            | "super"
            | "require"
            | "import"
            | "fetch"
            | "console"
    )
}
