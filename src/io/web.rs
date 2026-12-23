//! Zero-dependency local HTTP/1.1 Wiki & Graph Viewer (`agent-wiki serve [port]`).
//!
//! Inspired by `DeepWiki-Open`'s interactive codebase viewer and Obsidian's graph explorer,
//! compiled directly into the single Rust binary using `std::net::TcpListener` with zero crates.
//!
//! Exposes both clean dark-mode HTML views (`/`, `/node/<id>`, `/graph`, `/lint`, `/log`) and
//! JSON API endpoints (`/api/stats`, `/api/search`, `/api/pack`, `/api/research`, `/api/lint`, `/api/graph`).

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::AgentWiki;
use crate::error::Result;
use crate::evolve::{
    AutoTuneConfig, DispositionProfile, DriftConfig, GraphShapePolicy, JitRetrieveConfig,
    LifecycleConfig, LintConfig, MemSkillEvalCase, MindConfig, PrivacyConfig, RubricScale,
    SkillFactoryConfig, StaticDynamicProfileConfig, TestsetGenConfig,
};
use crate::graph::{CausalChainConfig, CommunityConfig, MemifyConfig, StackGraphIndex};
use crate::ingest::{CstKind, MemReadConfig, builtin_domain_templates};
use crate::io::crypto_log::{hash_to_hex, sha256};
use crate::io::dox::lint_store_dox_contracts;
use crate::io::json::JsonValue;
use crate::io::mermaid::{
    render_architecture_mermaid, render_c4_architecture_mermaid, render_sequence_mermaid,
    render_subgraph_mermaid, render_workflow_mermaid,
};
use crate::io::wal::inspect_wal;
use crate::io::{AgentFileConfig, EmbeddingModelPreset, SquashConfig};
use crate::model::{NodeId, NodeKind, NodeStatus, ResolutionTier, Timestamp};
use crate::retrieval::{
    CitationSpan, ConversationTurn, DeepResearchConfig, ExactDistanceMetric, FacetField,
    GraphRagConfig, GraphRagMode, LeannSearchConfig, MemR3Config, MemoInterrogateConfig,
    MemorillaConfig, MetadataFilter, PageIndexConfig, PageIndexTree, QueryRequest, ScrollCursor,
    SearchRecipe, SessionSearchConfig, StructuredExportField, StructuredExportSchema,
    TurboBitWidth, TurboQuantConfig, XMemoryConfig, XMemoryRetrieveConfig,
    render_highlighted_source_html, vfs_ls,
};

/// Pure HTTP response produced by [`handle_http_request`], enabling deterministic testing without sockets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    /// HTTP status code (e.g. `200`, `404`, `405`).
    pub status: u16,
    /// HTTP reason phrase (e.g. `"OK"`, `"Not Found"`).
    pub reason: &'static str,
    /// `Content-Type` header value.
    pub content_type: &'static str,
    /// UTF-8 response payload.
    pub body: String,
}

impl HttpResponse {
    fn html(body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            body,
        }
    }

    fn json(val: &JsonValue) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "application/json; charset=utf-8",
            body: val.to_json_string(),
        }
    }

    fn not_found(msg: &str) -> Self {
        Self {
            status: 404,
            reason: "Not Found",
            content_type: "text/plain; charset=utf-8",
            body: msg.to_string(),
        }
    }
}

/// Hard maximum header line size (`8 KiB`) on localhost HTTP viewer requests.
const MAX_WEB_HEADER_LINE_BYTES: usize = 8 * 1024;

/// Returns `true` when `host` is a valid loopback host (`127.0.0.1`, `localhost`, or `[::1]`
/// with optional `:port`), blocking DNS-rebinding attacks against the local viewer.
#[must_use]
pub fn is_allowed_local_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h.is_empty() {
        return false;
    }
    if let Some(rest) = h.strip_prefix("[::1]") {
        return rest.is_empty()
            || rest
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
    }
    let (name, port) = h
        .split_once(':')
        .map_or((h.as_str(), None), |(n, p)| (n, Some(p)));
    let valid_port = port.is_none_or(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
    valid_port && matches!(name, "127.0.0.1" | "localhost")
}

/// Returns `true` for Web API routes that mutate hypergraph state and therefore require
/// `POST` + `X-AgentWiki-Token` CSRF authorization over live sockets.
#[must_use]
pub fn is_mutating_api_path(path: &str) -> bool {
    matches!(
        path,
        "/api/mem-read" | "/api/memify" | "/api/lifecycle" | "/api/skill-factory" | "/api/memskill"
    )
}

/// Constant-time byte slice equality check for CSRF token verification.
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Generates a per-session hex CSRF token using SHA-256 over process/time/monotonic entropy.
#[must_use]
pub fn generate_session_csrf_token() -> String {
    static CSRF_COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = CSRF_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    let seed = format!("agent-wiki-csrf:{pid}:{nanos}:{seq}");
    let digest = sha256(seed.as_bytes());
    hash_to_hex(&digest)[..32].to_string()
}

/// Starts a blocking localhost HTTP/1.1 viewer serving `wiki` on `bind_addr` (e.g. `"127.0.0.1:7878"`).
///
/// Enforces loopback `Host` validation (DNS-rebinding defense) and requires `POST` +
/// `X-AgentWiki-Token` CSRF header on all state-mutating API endpoints.
pub fn serve_web_ui(wiki: &mut AgentWiki, bind_addr: &str) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let csrf_token = generate_session_csrf_token();
    println!("AgentWiki Web Viewer listening on http://{bind_addr}");
    println!("  CSRF Token (X-AgentWiki-Token for POST mutations): {csrf_token}");
    println!("  Views: /  /graph  /lint  /log  /node/<id>");
    println!(
        "  API:   /api/stats  /api/search?q=...  /api/pack?q=...  /api/graph-rag?q=...  /api/communities  /api/sessions?q=...  /api/research?q=...  /api/lint  /api/graph"
    );

    for stream_res in listener.incoming() {
        let Ok(mut stream) = stream_res else {
            continue;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

        let (request_line, host_hdr, token_hdr) = {
            let mut reader = BufReader::new(&stream);
            let mut line = String::new();
            let line_n = reader
                .by_ref()
                .take((MAX_WEB_HEADER_LINE_BYTES + 1) as u64)
                .read_line(&mut line)
                .unwrap_or(0);
            if line_n == 0 || line_n > MAX_WEB_HEADER_LINE_BYTES {
                continue;
            }
            let mut host_hdr: Option<String> = None;
            let mut token_hdr: Option<String> = None;
            for _ in 0..64 {
                let mut hdr = String::new();
                let n = reader
                    .by_ref()
                    .take((MAX_WEB_HEADER_LINE_BYTES + 1) as u64)
                    .read_line(&mut hdr)
                    .unwrap_or(0);
                if n == 0 || n > MAX_WEB_HEADER_LINE_BYTES || hdr.trim().is_empty() {
                    break;
                }
                if let Some((k, v)) = hdr.split_once(':') {
                    let kl = k.trim();
                    if kl.eq_ignore_ascii_case("host") {
                        host_hdr = Some(v.trim().to_string());
                    } else if kl.eq_ignore_ascii_case("x-agentwiki-token") {
                        token_hdr = Some(v.trim().to_string());
                    }
                }
            }
            (line, host_hdr, token_hdr)
        };

        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("GET");
        let raw_path = parts.next().unwrap_or("/");
        let now = Timestamp(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        );

        let resp = handle_http_request_secured(
            wiki,
            method,
            raw_path,
            host_hdr.as_deref(),
            token_hdr.as_deref(),
            &csrf_token,
            now,
        );
        let header = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n",
            resp.status,
            resp.reason,
            resp.content_type,
            resp.body.len()
        );
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.write_all(resp.body.as_bytes());
        let _ = stream.flush();
    }
    Ok(())
}

/// Hardened HTTP router enforcing loopback `Host` header validation (DNS-rebinding defense)
/// and requiring `POST` + constant-time `X-AgentWiki-Token` verification on all mutating routes.
pub fn handle_http_request_secured(
    wiki: &mut AgentWiki,
    method: &str,
    raw_path: &str,
    host_header: Option<&str>,
    token_header: Option<&str>,
    expected_token: &str,
    now: Timestamp,
) -> HttpResponse {
    if let Some(host) = host_header
        && !is_allowed_local_host(host)
    {
        return HttpResponse {
            status: 403,
            reason: "Forbidden",
            content_type: "application/json; charset=utf-8",
            body: r#"{"error":"disallowed Host header (loopback only)"}"#.to_string(),
        };
    }
    let path = raw_path.split_once('?').map_or(raw_path, |(p, _)| p);
    if is_mutating_api_path(path) {
        if method != "POST" {
            return HttpResponse {
                status: 405,
                reason: "Method Not Allowed",
                content_type: "application/json; charset=utf-8",
                body: r#"{"error":"mutating API endpoints require POST with X-AgentWiki-Token"}"#
                    .to_string(),
            };
        }
        let valid_tok = token_header.is_some_and(|t| {
            !expected_token.is_empty() && constant_time_eq(t.as_bytes(), expected_token.as_bytes())
        });
        if !valid_tok {
            return HttpResponse {
                status: 403,
                reason: "Forbidden",
                content_type: "application/json; charset=utf-8",
                body: r#"{"error":"missing or invalid X-AgentWiki-Token CSRF header"}"#.to_string(),
            };
        }
        return handle_http_request_inner(wiki, raw_path, now);
    }
    handle_http_request(wiki, method, raw_path, now)
}

/// Pure, socket-free HTTP router for `AgentWiki` views and JSON APIs.
pub fn handle_http_request(
    wiki: &mut AgentWiki,
    method: &str,
    raw_path: &str,
    now: Timestamp,
) -> HttpResponse {
    if method != "GET" && method != "HEAD" && method != "POST" {
        return HttpResponse {
            status: 405,
            reason: "Method Not Allowed",
            content_type: "text/plain; charset=utf-8",
            body: "Only GET/HEAD/POST requests are supported.".to_string(),
        };
    }
    handle_http_request_inner(wiki, raw_path, now)
}

fn handle_http_request_inner(wiki: &mut AgentWiki, raw_path: &str, now: Timestamp) -> HttpResponse {
    let (path, query_str) = raw_path.split_once('?').unwrap_or((raw_path, ""));

    match path {
        "/" | "/index.html" => HttpResponse::html(render_dashboard_html(wiki, now)),
        "/graph" => HttpResponse::html(render_graph_page_html(wiki)),
        "/lint" => HttpResponse::html(render_lint_page_html(wiki, now)),
        "/log" => HttpResponse::html(render_log_page_html(wiki)),
        "/api/stats" => HttpResponse::json(&api_stats_json(wiki, now)),
        "/api/search" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let k = query_param(query_str, "k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 32);
            let flt = query_param(query_str, "filter")
                .and_then(|raw| MetadataFilter::parse_expr(&raw).ok());
            let mps =
                query_param(query_str, "max_per_source").and_then(|s| s.parse::<usize>().ok());
            HttpResponse::json(&api_search_json(wiki, &q, k, flt, mps, now))
        }
        "/api/pack" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900)
                .clamp(128, 8000);
            HttpResponse::json(&api_pack_json(wiki, &q, budget, now))
        }
        "/api/research" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900)
                .clamp(200, 8000);
            HttpResponse::json(&api_research_json(wiki, &q, budget, now))
        }
        "/api/lint" => HttpResponse::json(&api_lint_json(wiki, now)),
        "/api/shield" => {
            let rep = wiki.shield_scan();
            HttpResponse::json(&JsonValue::object(vec![
                ("clean", JsonValue::Bool(rep.is_clean())),
                ("nodes_scanned", JsonValue::Number(rep.nodes_scanned as f64)),
                ("findings", JsonValue::Number(rep.findings.len() as f64)),
                ("markdown", JsonValue::String(rep.to_markdown())),
            ]))
        }
        "/api/drift" => {
            let rep = wiki.detect_drift(DriftConfig::default());
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "total_findings",
                    JsonValue::Number(rep.findings.len() as f64),
                ),
                (
                    "missing_in_docs",
                    JsonValue::Number(rep.missing_in_docs as f64),
                ),
                (
                    "missing_in_code",
                    JsonValue::Number(rep.missing_in_code as f64),
                ),
                (
                    "signature_mismatch",
                    JsonValue::Number(rep.signature_mismatch as f64),
                ),
                ("markdown", JsonValue::String(rep.to_markdown(&wiki.store))),
            ]))
        }
        "/api/patterns" => {
            let topo = wiki.topology();
            let rows: Vec<JsonValue> = topo
                .design_patterns
                .iter()
                .map(|dp| {
                    JsonValue::object(vec![
                        ("pattern", JsonValue::String(dp.pattern.to_string())),
                        ("title", JsonValue::String(dp.title.clone())),
                        ("evidence", JsonValue::String(dp.evidence.clone())),
                        ("confidence", JsonValue::Number(dp.confidence)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(rows.len() as f64)),
                ("patterns", JsonValue::Array(rows)),
            ]))
        }
        "/api/dox" => {
            let violations = lint_store_dox_contracts(&wiki.store);
            let rows: Vec<JsonValue> = violations
                .iter()
                .map(|v| {
                    JsonValue::object(vec![
                        ("kind", JsonValue::String(v.kind.as_str().to_string())),
                        ("location", JsonValue::String(v.location.clone())),
                        ("detail", JsonValue::String(v.detail.clone())),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("clean", JsonValue::Bool(rows.is_empty())),
                ("violations", JsonValue::Array(rows)),
            ]))
        }
        "/api/okf" => {
            let mut resources = Vec::new();
            for node in wiki.store.nodes() {
                if node.status == NodeStatus::Active && node.resource_uri.is_some() {
                    resources.push(JsonValue::object(vec![
                        ("id", JsonValue::String(node.id.to_string())),
                        ("title", JsonValue::String(node.title.clone())),
                        (
                            "type",
                            JsonValue::String(
                                node.okf_type
                                    .clone()
                                    .unwrap_or_else(|| node.kind.as_str().to_string()),
                            ),
                        ),
                        (
                            "resource",
                            JsonValue::String(node.resource_uri.clone().unwrap_or_default()),
                        ),
                    ]));
                }
            }
            HttpResponse::json(&JsonValue::object(vec![
                ("okf_version", JsonValue::String("0.3".to_string())),
                ("bound_resources", JsonValue::Number(resources.len() as f64)),
                ("items", JsonValue::Array(resources)),
            ]))
        }
        "/api/topology" => HttpResponse::json(&api_topology_json(wiki)),
        "/api/blocks" => {
            let rows: Vec<JsonValue> = wiki
                .store
                .core_blocks()
                .values()
                .map(|b| {
                    JsonValue::object(vec![
                        ("label", JsonValue::String(b.label.clone())),
                        ("description", JsonValue::String(b.description.clone())),
                        ("pinned", JsonValue::Bool(b.pinned)),
                        ("read_only", JsonValue::Bool(b.read_only)),
                        (
                            "visibility",
                            JsonValue::String(b.visibility.as_str().to_string()),
                        ),
                        ("version", JsonValue::Number(b.version as f64)),
                        ("chars_used", JsonValue::Number(b.chars_used() as f64)),
                        ("limit_chars", JsonValue::Number(b.limit_chars as f64)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(rows.len() as f64)),
                ("blocks", JsonValue::Array(rows)),
            ]))
        }
        "/api/ontology" => HttpResponse::json(&wiki.store.ontology().to_json()),
        "/api/vfs" => {
            let uri = query_param(query_str, "uri").unwrap_or_else(|| "wiki://".to_string());
            let agent = query_param(query_str, "agent");
            match vfs_ls(&wiki.store, &uri, agent.as_deref(), now) {
                Ok(entries) => {
                    let rows: Vec<JsonValue> = entries
                        .iter()
                        .map(|e| {
                            JsonValue::object(vec![
                                ("uri", JsonValue::String(e.uri.clone())),
                                ("name", JsonValue::String(e.name.clone())),
                                ("kind", JsonValue::String(e.kind.as_str().to_string())),
                                ("child_count", JsonValue::Number(e.child_count as f64)),
                                ("abstract_l0", JsonValue::String(e.abstract_l0.clone())),
                            ])
                        })
                        .collect();
                    HttpResponse::json(&JsonValue::object(vec![
                        ("uri", JsonValue::String(uri)),
                        ("count", JsonValue::Number(rows.len() as f64)),
                        ("entries", JsonValue::Array(rows)),
                    ]))
                }
                Err(err) => HttpResponse::not_found(&err.to_string()),
            }
        }
        "/api/wal" => {
            let db_path = std::env::var("AGENT_WIKI_DB")
                .unwrap_or_else(|_| ".agent_wiki/store.json".to_string());
            let status = inspect_wal(&db_path).unwrap_or_default();
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "snapshot_path",
                    JsonValue::String(status.snapshot_path.display().to_string()),
                ),
                (
                    "wal_path",
                    JsonValue::String(status.wal_path.display().to_string()),
                ),
                ("snapshot_exists", JsonValue::Bool(status.snapshot_exists)),
                (
                    "snapshot_bytes",
                    JsonValue::Number(status.snapshot_bytes as f64),
                ),
                ("wal_exists", JsonValue::Bool(status.wal_exists)),
                ("wal_bytes", JsonValue::Number(status.wal_bytes as f64)),
                (
                    "pending_records",
                    JsonValue::Number(status.pending_records as f64),
                ),
                (
                    "corrupted_lines",
                    JsonValue::Number(status.corrupted_lines as f64),
                ),
            ]))
        }
        "/api/ledger" => {
            let ledger = wiki.store.evolution_ledger();
            let rows: Vec<JsonValue> = ledger
                .records()
                .iter()
                .map(|r| {
                    JsonValue::object(vec![
                        ("id", JsonValue::Number(r.id as f64)),
                        ("target", JsonValue::String(r.target.as_canonical())),
                        ("kind", JsonValue::String(r.kind.clone())),
                        ("status", JsonValue::String(r.status.as_str().to_string())),
                        ("eval_lift", JsonValue::Number(r.eval_lift)),
                        ("content_hash", JsonValue::String(r.content_hash.clone())),
                        ("rationale", JsonValue::String(r.rationale.clone())),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("chain_valid", JsonValue::Bool(ledger.verify_chain())),
                ("total_mutations", JsonValue::Number(ledger.len() as f64)),
                (
                    "pending_approvals",
                    JsonValue::Number(ledger.pending_approvals().len() as f64),
                ),
                ("records", JsonValue::Array(rows)),
            ]))
        }
        "/api/user-model" => {
            let entries: Vec<JsonValue> = wiki
                .store
                .dialectic_model()
                .entries()
                .map(|e| {
                    JsonValue::object(vec![
                        ("slot", JsonValue::String(e.slot.clone())),
                        ("statement", JsonValue::String(e.statement.clone())),
                        (
                            "probability",
                            JsonValue::Number(e.opinion.projected_probability()),
                        ),
                        (
                            "evidence_count",
                            JsonValue::Number(f64::from(e.evidence_count)),
                        ),
                        ("is_user_preference", JsonValue::Bool(e.is_user_preference)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(entries.len() as f64)),
                ("entries", JsonValue::Array(entries)),
            ]))
        }
        "/api/sessions" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let top_k = query_param(query_str, "k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 50);
            let only_success = query_param(query_str, "only_success")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            let hits = wiki.session_search(
                &q,
                &SessionSearchConfig {
                    top_k,
                    only_success,
                    now,
                    ..SessionSearchConfig::default()
                },
            );
            let rows: Vec<JsonValue> = hits
                .iter()
                .map(|h| {
                    JsonValue::object(vec![
                        ("source_kind", JsonValue::String(h.source_kind.clone())),
                        (
                            "episode_id",
                            h.episode_id.map_or(JsonValue::Null, |e| {
                                JsonValue::String(format!("e{}", e.0))
                            }),
                        ),
                        ("timestamp", JsonValue::Number(h.timestamp.raw() as f64)),
                        ("query", JsonValue::String(h.query.clone())),
                        ("outcome", JsonValue::String(h.outcome.as_str().to_string())),
                        ("score", JsonValue::Number(h.score)),
                        (
                            "actions",
                            JsonValue::Array(
                                h.actions
                                    .iter()
                                    .map(|a| JsonValue::String(a.clone()))
                                    .collect(),
                            ),
                        ),
                        (
                            "error_note",
                            h.error_note
                                .as_ref()
                                .map_or(JsonValue::Null, |e| JsonValue::String(e.clone())),
                        ),
                        ("snippet", JsonValue::String(h.snippet.clone())),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("query", JsonValue::String(q)),
                ("count", JsonValue::Number(rows.len() as f64)),
                ("hits", JsonValue::Array(rows)),
            ]))
        }
        "/api/graph-rag" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let mode = query_param(query_str, "mode")
                .map_or(GraphRagMode::Auto, |m| GraphRagMode::parse(&m));
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900)
                .clamp(120, 8_000);
            let agent_id = query_param(query_str, "agent");
            let res = wiki.graph_rag_cached(
                &q,
                now,
                &GraphRagConfig {
                    mode,
                    token_budget: budget,
                    agent_id,
                    ..GraphRagConfig::default()
                },
            );
            let paths_json: Vec<JsonValue> = res
                .subgraph
                .paths
                .iter()
                .map(|p| {
                    JsonValue::object(vec![
                        ("reliability", JsonValue::Number(p.reliability)),
                        (
                            "titles",
                            JsonValue::Array(
                                p.titles
                                    .iter()
                                    .map(|t| JsonValue::String(t.clone()))
                                    .collect(),
                            ),
                        ),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("query", JsonValue::String(q)),
                (
                    "mode",
                    JsonValue::String(res.mode_used.as_str().to_string()),
                ),
                ("abstained", JsonValue::Bool(res.abstained)),
                ("confidence", JsonValue::Number(res.confidence)),
                ("total_tokens", JsonValue::Number(res.total_tokens as f64)),
                (
                    "sub_questions",
                    JsonValue::Array(
                        res.sub_questions
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "communities_matched",
                    JsonValue::Number(res.community_hits.len() as f64),
                ),
                (
                    "communities_pruned",
                    JsonValue::Number(res.communities_pruned as f64),
                ),
                (
                    "communities_expanded",
                    JsonValue::Number(res.communities_expanded as f64),
                ),
                (
                    "relevance_tests_used",
                    JsonValue::Number(res.relevance_tests_used as f64),
                ),
                (
                    "covariates_count",
                    JsonValue::Number(res.covariates.len() as f64),
                ),
                ("citations_footer", JsonValue::String(res.citations_footer)),
                (
                    "pcst_bridges",
                    JsonValue::Number(res.subgraph.bridge_nodes.len() as f64),
                ),
                ("paths", JsonValue::Array(paths_json)),
                ("rendered", JsonValue::String(res.rendered)),
            ]))
        }
        "/api/leann" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let k = query_param(query_str, "k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 32);
            let flt = query_param(query_str, "filter")
                .and_then(|raw| MetadataFilter::parse_expr(&raw).ok());
            let (hits, sstats) =
                wiki.search_leann(&q, k, LeannSearchConfig::default(), flt.as_ref());
            let st = wiki.engine.leann_index.storage_stats();
            let rows: Vec<JsonValue> = hits
                .into_iter()
                .filter_map(|(nid, score)| {
                    let n = wiki.store.node(nid)?;
                    Some(JsonValue::object(vec![
                        ("id", JsonValue::String(nid.to_string())),
                        ("title", JsonValue::String(n.title.clone())),
                        ("kind", JsonValue::String(n.kind.as_str().to_string())),
                        ("score", JsonValue::Number(score)),
                    ]))
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("query", JsonValue::String(q)),
                (
                    "storage_reduction_ratio",
                    JsonValue::Number(st.storage_reduction_ratio),
                ),
                ("leann_bytes", JsonValue::Number(st.leann_bytes as f64)),
                ("aq_visited", JsonValue::Number(sstats.aq_visited as f64)),
                (
                    "eq_recomputed",
                    JsonValue::Number(sstats.eq_recomputed as f64),
                ),
                (
                    "recompute_fraction",
                    JsonValue::Number(sstats.recompute_fraction),
                ),
                ("results", JsonValue::Array(rows)),
            ]))
        }
        "/api/convert" => {
            let raw_path = query_param(query_str, "path").unwrap_or_default();
            if raw_path.is_empty() || raw_path.contains("..") || raw_path.starts_with('/') {
                return HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(
                        "provide a safe relative `path` within the workspace".to_string(),
                    ),
                )]));
            }
            match AgentWiki::convert_document(&raw_path) {
                Ok(doc) => HttpResponse::json(&JsonValue::object(vec![
                    ("title", JsonValue::String(doc.title)),
                    ("format", JsonValue::String(doc.format)),
                    ("markdown", JsonValue::String(doc.markdown)),
                ])),
                Err(err) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(err.to_string()),
                )])),
            }
        }
        "/api/turboquant" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let k = query_param(query_str, "k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 32);
            let bits = query_param(query_str, "bits")
                .and_then(|s| s.parse::<u8>().ok())
                .and_then(TurboBitWidth::from_u8)
                .unwrap_or(TurboBitWidth::Bits4);
            let flt = query_param(query_str, "filter")
                .and_then(|raw| MetadataFilter::parse_expr(&raw).ok());
            if wiki.engine.turboquant_index.is_empty()
                || wiki.engine.turboquant_index.stats().bits != bits.bits()
            {
                let _ = wiki.build_turboquant_index(TurboQuantConfig {
                    bit_width: bits,
                    ..TurboQuantConfig::default()
                });
            }
            let st = wiki.engine.turboquant_index.stats();
            let hits = wiki.search_turboquant(&q, k, flt.as_ref());
            let rows: Vec<JsonValue> = hits
                .into_iter()
                .filter_map(|(nid, score)| {
                    let n = wiki.store.node(nid)?;
                    Some(JsonValue::object(vec![
                        ("id", JsonValue::String(nid.to_string())),
                        ("title", JsonValue::String(n.title.clone())),
                        ("kind", JsonValue::String(n.kind.as_str().to_string())),
                        ("score", JsonValue::Number(f64::from(score))),
                    ]))
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("query", JsonValue::String(q)),
                ("bits", JsonValue::Number(f64::from(st.bits))),
                ("qjl_enabled", JsonValue::Bool(st.qjl_enabled)),
                ("compression_ratio", JsonValue::Number(st.compression_ratio)),
                ("results", JsonValue::Array(rows)),
            ]))
        }
        "/api/spof" => {
            let spof = wiki.spof(&[]);
            let dom = wiki.dominators(&[], &[]);
            let cond = wiki.condensation(&[]);
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "articulation_points",
                    JsonValue::Number(spof.articulation_points.len() as f64),
                ),
                ("bridges", JsonValue::Number(spof.bridges.len() as f64)),
                (
                    "choke_points",
                    JsonValue::Number(dom.choke_points.len() as f64),
                ),
                (
                    "cycle_breakers",
                    JsonValue::Number(cond.cycle_breakers.len() as f64),
                ),
                (
                    "rendered",
                    JsonValue::String(format!(
                        "{}\n{}\n{}",
                        spof.rendered, dom.rendered, cond.rendered
                    )),
                ),
            ]))
        }
        "/api/why-connected" => {
            let from = query_param(query_str, "from")
                .and_then(|s| s.strip_prefix('n').unwrap_or(&s).parse::<u64>().ok())
                .map(NodeId);
            let to = query_param(query_str, "to")
                .and_then(|s| s.strip_prefix('n').unwrap_or(&s).parse::<u64>().ok())
                .map(NodeId);
            let directed =
                query_param(query_str, "directed").is_some_and(|v| v == "1" || v == "true");
            match (from, to) {
                (Some(s), Some(t)) => {
                    let exp = wiki.why_connected(s, t, directed, &[]);
                    HttpResponse::json(&JsonValue::object(vec![
                        ("found", JsonValue::Bool(exp.found)),
                        ("hops", JsonValue::Number(exp.hops.len() as f64)),
                        ("total_cost", JsonValue::Number(exp.total_cost)),
                        ("min_trust", JsonValue::Number(exp.min_trust)),
                        ("rendered", JsonValue::String(exp.rendered)),
                    ]))
                }
                _ => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String("provide `from` and `to` node IDs (e.g. n1, n2)".to_string()),
                )])),
            }
        }
        "/api/motif" => {
            let pat = query_param(query_str, "pattern").unwrap_or_default();
            let limit = query_param(query_str, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20)
                .clamp(1, 100);
            match wiki.find_motif(&pat, limit) {
                Ok(rep) => HttpResponse::json(&JsonValue::object(vec![
                    ("matches", JsonValue::Number(rep.matches.len() as f64)),
                    (
                        "states_visited",
                        JsonValue::Number(rep.states_visited as f64),
                    ),
                    ("rendered", JsonValue::String(rep.rendered)),
                ])),
                Err(err) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(err.to_string()),
                )])),
            }
        }
        "/api/ast-grep" => {
            let pat = query_param(query_str, "pattern").unwrap_or_default();
            let dir = query_param(query_str, "dir").unwrap_or_else(|| ".".to_string());
            if dir.contains("..") || dir.starts_with('/') {
                return HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String("provide a safe relative `dir`".to_string()),
                )]));
            }
            let inside = query_param(query_str, "inside").and_then(|s| CstKind::parse_str(&s));
            let ext = query_param(query_str, "ext");
            match AgentWiki::ast_grep_dir(&dir, &pat, inside, ext.as_deref(), 40) {
                Ok(hits) => HttpResponse::json(&JsonValue::object(vec![
                    ("count", JsonValue::Number(hits.len() as f64)),
                    (
                        "matches",
                        JsonValue::Array(
                            hits.into_iter()
                                .map(|h| {
                                    JsonValue::object(vec![
                                        ("file", JsonValue::String(h.file)),
                                        ("line", JsonValue::Number(h.line as f64)),
                                        ("text", JsonValue::String(h.matched_text)),
                                    ])
                                })
                                .collect(),
                        ),
                    ),
                ])),
                Err(err) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(err.to_string()),
                )])),
            }
        }
        "/api/stack-graph" => {
            let dir = query_param(query_str, "dir").unwrap_or_else(|| ".".to_string());
            if dir.contains("..") || dir.starts_with('/') {
                return HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String("provide a safe relative `dir`".to_string()),
                )]));
            }
            let action = query_param(query_str, "action").unwrap_or_else(|| "goto".to_string());
            let sym = query_param(query_str, "symbol").unwrap_or_default();
            let file = query_param(query_str, "file").unwrap_or_default();
            match AgentWiki::build_stack_graph(&dir) {
                Ok(sg) => {
                    if action == "refs" {
                        let refs = sg.find_references(&sym);
                        let rendered = StackGraphIndex::render_refs_markdown(&sym, &refs);
                        HttpResponse::json(&JsonValue::object(vec![
                            ("count", JsonValue::Number(refs.len() as f64)),
                            ("rendered", JsonValue::String(rendered)),
                        ]))
                    } else {
                        let defs = sg.goto_definition(&file, &sym);
                        let rendered = StackGraphIndex::render_goto_markdown(&file, &sym, &defs);
                        HttpResponse::json(&JsonValue::object(vec![
                            ("count", JsonValue::Number(defs.len() as f64)),
                            ("rendered", JsonValue::String(rendered)),
                        ]))
                    }
                }
                Err(err) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(err.to_string()),
                )])),
            }
        }
        "/api/auto-tune" => {
            let apply = query_param(query_str, "apply").is_some_and(|v| v == "1" || v == "true");
            let rep = wiki.auto_tune(
                AutoTuneConfig {
                    apply_to_store: apply,
                    ..AutoTuneConfig::default()
                },
                now,
            );
            HttpResponse::json(&JsonValue::object(vec![
                ("nodes_sampled", JsonValue::Number(rep.nodes_sampled as f64)),
                (
                    "archetype",
                    JsonValue::String(rep.profile.corpus_archetype.to_string()),
                ),
                (
                    "recommended_relevance_budget_q",
                    JsonValue::Number(rep.profile.recommended_relevance_budget_q as f64),
                ),
                (
                    "hub_stopwords",
                    JsonValue::Array(
                        rep.hub_stopwords
                            .into_iter()
                            .map(|(tok, _, _)| JsonValue::String(tok))
                            .collect(),
                    ),
                ),
                (
                    "entity_types",
                    JsonValue::Array(
                        rep.discovered_entity_types
                            .into_iter()
                            .map(|(ty, _)| JsonValue::String(ty))
                            .collect(),
                    ),
                ),
                (
                    "ontology_edges",
                    JsonValue::Number(rep.discovered_ontology_edges.len() as f64),
                ),
                (
                    "alias_candidates",
                    JsonValue::Number(rep.discovered_aliases.len() as f64),
                ),
                ("markdown", JsonValue::String(rep.markdown)),
            ]))
        }
        "/api/covariates" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let agent_id = query_param(query_str, "agent");
            let res = wiki.graph_rag_cached(
                &q,
                now,
                &GraphRagConfig {
                    mode: GraphRagMode::Auto,
                    token_budget: 900,
                    agent_id,
                    ..GraphRagConfig::default()
                },
            );
            let rows: Vec<JsonValue> = res
                .covariates
                .iter()
                .map(|c| {
                    JsonValue::object(vec![
                        ("node_id", JsonValue::String(c.node_id.to_string())),
                        ("subject", JsonValue::String(c.subject.clone())),
                        ("predicate", JsonValue::String(c.predicate.clone())),
                        ("value", JsonValue::String(c.value.clone())),
                        ("status", JsonValue::String(c.status.to_string())),
                        ("valid_from", JsonValue::Number(c.valid_from as f64)),
                        (
                            "source_loc",
                            match &c.source_loc {
                                Some(loc) => JsonValue::String(loc.clone()),
                                None => JsonValue::Null,
                            },
                        ),
                        ("belief", JsonValue::Number(c.belief)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("query", JsonValue::String(q)),
                ("count", JsonValue::Number(rows.len() as f64)),
                ("citations_footer", JsonValue::String(res.citations_footer)),
                ("covariates", JsonValue::Array(rows)),
            ]))
        }
        "/api/communities" => {
            let agent_id = query_param(query_str, "agent");
            let hier = wiki.communities(agent_id.as_deref(), now, CommunityConfig::default());
            let rows: Vec<JsonValue> = hier
                .reports
                .values()
                .map(|r| {
                    JsonValue::object(vec![
                        ("id", JsonValue::Number(r.id as f64)),
                        ("level", JsonValue::Number(f64::from(r.level))),
                        ("title", JsonValue::String(r.title.clone())),
                        ("members", JsonValue::Number(r.member_ids.len() as f64)),
                        ("cohesion", JsonValue::Number(r.cohesion)),
                        ("risks", JsonValue::Number(r.key_risks.len() as f64)),
                        ("summary", JsonValue::String(r.summary.clone())),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(rows.len() as f64)),
                ("communities", JsonValue::Array(rows)),
            ]))
        }
        "/api/memr3" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let max_rounds = query_param(query_str, "rounds")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, 5);
            let agent_id = query_param(query_str, "agent");
            let res = wiki.memr3(
                &q,
                now,
                &MemR3Config {
                    max_rounds,
                    agent_id,
                    ..MemR3Config::default()
                },
            );
            HttpResponse::json(&JsonValue::object(vec![
                ("query", JsonValue::String(q)),
                ("action", JsonValue::String(format!("{:?}", res.action))),
                ("rounds", JsonValue::Number(res.rounds.len() as f64)),
                ("slot_coverage", JsonValue::Number(res.slot_coverage)),
                ("confidence", JsonValue::Number(res.confidence)),
                (
                    "should_abstain",
                    JsonValue::Bool(res.abstention.should_abstain),
                ),
                (
                    "abstention_reason",
                    JsonValue::String(res.abstention.reason),
                ),
                ("rendered", JsonValue::String(res.rendered)),
            ]))
        }
        "/api/pageindex" => {
            let file_path = query_param(query_str, "path").unwrap_or_default();
            let q = query_param(query_str, "q").unwrap_or_default();
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900)
                .clamp(120, 8_000);
            match std::fs::read_to_string(&file_path) {
                Ok(md) => {
                    let tree = PageIndexTree::from_markdown(&file_path, &md);
                    if q.trim().is_empty() {
                        HttpResponse::json(&JsonValue::object(vec![
                            ("path", JsonValue::String(file_path)),
                            ("sections", JsonValue::Number(tree.nodes.len() as f64)),
                            ("toc", JsonValue::String(tree.render_toc())),
                        ]))
                    } else {
                        let res = tree.search(&q, 5, budget);
                        HttpResponse::json(&JsonValue::object(vec![
                            ("path", JsonValue::String(file_path)),
                            ("query", JsonValue::String(q)),
                            ("nodes_visited", JsonValue::Number(res.nodes_visited as f64)),
                            (
                                "subtrees_pruned",
                                JsonValue::Number(res.subtrees_pruned as f64),
                            ),
                            ("hits", JsonValue::Number(res.hits.len() as f64)),
                            ("rendered", JsonValue::String(res.rendered)),
                        ]))
                    }
                }
                Err(e) => HttpResponse::not_found(&format!("cannot read '{file_path}': {e}")),
            }
        }
        "/api/tool-descriptions" => {
            let map: std::collections::BTreeMap<String, JsonValue> = wiki
                .store
                .tool_descriptions()
                .iter()
                .map(|(k, v)| (k.clone(), JsonValue::String(v.clone())))
                .collect();
            HttpResponse::json(&JsonValue::Object(map))
        }
        "/api/generate-eval" => {
            let count = query_param(query_str, "count")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(12)
                .clamp(1, 64);
            let top_k = query_param(query_str, "top_k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(1, 20);
            let testset = wiki.generate_eval_testset(
                now,
                TestsetGenConfig {
                    max_cases: count,
                    top_k,
                    ..TestsetGenConfig::default()
                },
            );
            HttpResponse::json(&JsonValue::object(vec![
                ("total_cases", JsonValue::Number(testset.cases.len() as f64)),
                (
                    "overlap_bridges_discovered",
                    JsonValue::Number(testset.overlap_bridges_discovered as f64),
                ),
                (
                    "single_hop_count",
                    JsonValue::Number(testset.single_hop_count as f64),
                ),
                (
                    "multi_hop_specific_count",
                    JsonValue::Number(testset.multi_hop_specific_count as f64),
                ),
                (
                    "multi_hop_abstract_count",
                    JsonValue::Number(testset.multi_hop_abstract_count as f64),
                ),
                (
                    "counterfactual_count",
                    JsonValue::Number(testset.counterfactual_count as f64),
                ),
                (
                    "eval_json",
                    JsonValue::String(testset.to_json_string(top_k)),
                ),
                ("markdown", JsonValue::String(testset.to_markdown())),
            ]))
        }
        "/api/critic" => {
            let text = query_param(query_str, "text").unwrap_or_default();
            let cited_raw = query_param(query_str, "cited").unwrap_or_default();
            let cited: Vec<NodeId> = cited_raw
                .split(',')
                .filter_map(|tok| {
                    let clean = tok.trim().trim_start_matches('N').trim_start_matches("n_");
                    clean.parse::<u64>().ok().map(NodeId)
                })
                .collect();
            let rep = wiki.critic_verify(&text, &cited);
            HttpResponse::json(&JsonValue::object(vec![
                ("score", JsonValue::Number(rep.score)),
                ("verdict", JsonValue::String(rep.verdict.to_string())),
                ("total_claims", JsonValue::Number(rep.total_claims as f64)),
                (
                    "supported_claims",
                    JsonValue::Number(rep.supported_claims as f64),
                ),
                (
                    "unsupported_claims",
                    JsonValue::Array(
                        rep.unsupported_claims
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "contradicted_claims",
                    JsonValue::Array(
                        rep.contradicted_claims
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
            ]))
        }
        "/api/logic-query" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let agent = query_param(query_str, "agent");
            let project = query_param(query_str, "project");
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900)
                .clamp(120, 8_000);
            let res = wiki.rograg_ask(&q, None, agent.as_deref(), project.as_deref(), budget, now);
            HttpResponse::json(&JsonValue::object(vec![
                ("query", JsonValue::String(q)),
                (
                    "used_fuzzy_fallback",
                    JsonValue::Bool(res.used_fuzzy_fallback),
                ),
                (
                    "matched_nodes",
                    JsonValue::Array(
                        res.matched_nodes
                            .into_iter()
                            .map(|id| JsonValue::String(id.to_string()))
                            .collect(),
                    ),
                ),
                (
                    "witness_edges",
                    JsonValue::Number(res.witness_edges.len() as f64),
                ),
                (
                    "trace",
                    JsonValue::Array(res.trace.into_iter().map(JsonValue::String).collect()),
                ),
                ("rendered", JsonValue::String(res.rendered)),
            ]))
        }
        "/api/impact" => {
            let target = query_param(query_str, "target").unwrap_or_default();
            let targets: Vec<String> = target
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let rep = wiki.impact(&targets, 6);
            HttpResponse::json(&JsonValue::object(vec![
                ("seeds", JsonValue::Number(rep.seed_nodes.len() as f64)),
                (
                    "total_impacted",
                    JsonValue::Number(rep.total_impacted() as f64),
                ),
                (
                    "impacted_modules",
                    JsonValue::Number(rep.impacted_modules.len() as f64),
                ),
                (
                    "impacted_skills",
                    JsonValue::Number(rep.impacted_skills.len() as f64),
                ),
                ("markdown", JsonValue::String(rep.to_markdown(&wiki.store))),
            ]))
        }
        "/api/timeline" => {
            let anchor_raw = query_param(query_str, "anchor").unwrap_or_default();
            let nid = NodeId(
                anchor_raw
                    .strip_prefix('n')
                    .or_else(|| anchor_raw.strip_prefix('N'))
                    .unwrap_or(&anchor_raw)
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let before = query_param(query_str, "before")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(0, 50);
            let after = query_param(query_str, "after")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(0, 50);
            let agent = query_param(query_str, "agent");
            let project = query_param(query_str, "project");
            let tl = wiki.timeline(
                nid,
                before,
                after,
                agent.as_deref(),
                project.as_deref(),
                now,
            );
            let fmt_entries = |items: &[crate::retrieval::TimelineEntry]| -> JsonValue {
                JsonValue::Array(
                    items
                        .iter()
                        .map(|e| {
                            JsonValue::object(vec![
                                ("id", JsonValue::String(e.node_id.to_string())),
                                ("title", JsonValue::String(e.title.clone())),
                                ("kind", JsonValue::String(e.kind.clone())),
                                ("tx_time", JsonValue::Number(e.tx_time.raw() as f64)),
                                ("valid_from", JsonValue::Number(e.valid_from.raw() as f64)),
                                ("relation", JsonValue::String(e.relation.clone())),
                                ("handle", JsonValue::String(e.handle.clone())),
                            ])
                        })
                        .collect(),
                )
            };
            HttpResponse::json(&JsonValue::object(vec![
                ("anchor_id", JsonValue::String(tl.anchor_id.to_string())),
                ("found", JsonValue::Bool(tl.anchor.is_some())),
                ("before", fmt_entries(&tl.before)),
                ("after", fmt_entries(&tl.after)),
                ("rendered", JsonValue::String(tl.rendered)),
            ]))
        }
        "/api/nodes" => {
            let raw_ids = query_param(query_str, "ids").unwrap_or_default();
            let ids: Vec<NodeId> = raw_ids
                .split(',')
                .filter_map(|part| {
                    let s = part.trim();
                    if s.is_empty() {
                        return None;
                    }
                    s.strip_prefix('n')
                        .or_else(|| s.strip_prefix('N'))
                        .unwrap_or(s)
                        .parse::<u64>()
                        .ok()
                        .map(NodeId)
                })
                .collect();
            let agent = query_param(query_str, "agent");
            let project = query_param(query_str, "project");
            let rep = wiki.get_nodes(&ids, agent.as_deref(), project.as_deref(), now);
            let rows: Vec<JsonValue> = rep
                .nodes
                .iter()
                .map(|n| {
                    JsonValue::object(vec![
                        ("id", JsonValue::String(n.node_id.to_string())),
                        ("kind", JsonValue::String(n.kind.clone())),
                        ("status", JsonValue::String(n.status.clone())),
                        ("title", JsonValue::String(n.title.clone())),
                        ("digest", JsonValue::String(n.digest.clone())),
                        ("body", JsonValue::String(n.body.clone())),
                        (
                            "signet_state",
                            n.signet_state
                                .as_ref()
                                .map_or(JsonValue::Null, |s| JsonValue::String(s.clone())),
                        ),
                        (
                            "prov_entity_uri",
                            n.prov_entity_uri
                                .as_ref()
                                .map_or(JsonValue::Null, |s| JsonValue::String(s.clone())),
                        ),
                        ("belief", JsonValue::Number(n.belief)),
                    ])
                })
                .collect();
            let skipped: Vec<JsonValue> = rep
                .skipped_ids
                .iter()
                .map(|id| JsonValue::String(id.to_string()))
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(rows.len() as f64)),
                ("nodes", JsonValue::Array(rows)),
                ("skipped_ids", JsonValue::Array(skipped)),
                ("rendered", JsonValue::String(rep.rendered)),
            ]))
        }
        "/api/governance" => {
            let node_raw = query_param(query_str, "node").unwrap_or_default();
            let reviewer = query_param(query_str, "reviewer");
            let nid = NodeId(
                node_raw
                    .strip_prefix('n')
                    .or_else(|| node_raw.strip_prefix('N'))
                    .unwrap_or(&node_raw)
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let policy = GraphShapePolicy {
                require_human_signoff: reviewer.is_some(),
                ..GraphShapePolicy::default()
            };
            let shape = wiki.validate_shape(nid, &policy, reviewer.as_deref());
            HttpResponse::json(&JsonValue::object(vec![
                ("node_id", JsonValue::String(nid.to_string())),
                ("automated_passed", JsonValue::Bool(shape.automated_passed)),
                (
                    "certified_eligible",
                    JsonValue::Bool(shape.certified_eligible),
                ),
                (
                    "publications",
                    JsonValue::Number(wiki.store.governance().publications.len() as f64),
                ),
                (
                    "revoked_count",
                    JsonValue::Number(wiki.store.governance().revoked_versions.len() as f64),
                ),
                (
                    "checks",
                    JsonValue::Array(
                        shape
                            .checks
                            .into_iter()
                            .map(|c| {
                                JsonValue::object(vec![
                                    ("rule_id", JsonValue::String(c.rule_id)),
                                    ("passed", JsonValue::Bool(c.passed)),
                                    ("detail", JsonValue::String(c.detail)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]))
        }
        "/api/transparency-log" => {
            let log = &wiki.store.governance().transparency_log;
            HttpResponse::json(&JsonValue::object(vec![
                ("tree_size", JsonValue::Number(log.len() as f64)),
                (
                    "root_hash",
                    JsonValue::String(hash_to_hex(&log.root_hash())),
                ),
                ("integrity_ok", JsonValue::Bool(log.verify_all_integrity())),
                (
                    "checkpoints",
                    JsonValue::Number(log.checkpoints.len() as f64),
                ),
            ]))
        }
        "/api/redact" => {
            let raw = query_param(query_str, "text").unwrap_or_default();
            let res = AgentWiki::sanitize_text(&raw, &PrivacyConfig::default());
            HttpResponse::json(&JsonValue::object(vec![
                ("cleaned", JsonValue::String(res.cleaned)),
                (
                    "private_blocks_stripped",
                    JsonValue::Number(res.private_blocks_stripped as f64),
                ),
                (
                    "secrets_redacted",
                    JsonValue::Number(res.secrets_redacted as f64),
                ),
                (
                    "redacted_categories",
                    JsonValue::Array(
                        res.redacted_categories
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
            ]))
        }
        "/api/branches" => {
            let rows: Vec<JsonValue> = wiki
                .list_branches()
                .into_iter()
                .map(|b| {
                    JsonValue::object(vec![
                        ("name", JsonValue::String(b.name)),
                        (
                            "parent",
                            b.parent.map_or(JsonValue::Null, JsonValue::String),
                        ),
                        ("description", JsonValue::String(b.description)),
                        ("nodes", JsonValue::Number(b.node_count as f64)),
                        ("edges", JsonValue::Number(b.edge_count as f64)),
                        ("is_active", JsonValue::Bool(b.is_active)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "active_branch",
                    JsonValue::String(wiki.store.branches().active_branch.clone()),
                ),
                ("count", JsonValue::Number(rows.len() as f64)),
                ("branches", JsonValue::Array(rows)),
            ]))
        }
        "/api/history" => {
            let node_raw = query_param(query_str, "node").unwrap_or_default();
            let nid = NodeId(
                node_raw
                    .strip_prefix('n')
                    .or_else(|| node_raw.strip_prefix('N'))
                    .unwrap_or(&node_raw)
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let hist = wiki.memory_history(nid);
            let entries: Vec<JsonValue> = hist
                .revisions
                .iter()
                .map(|e| {
                    JsonValue::object(vec![
                        ("node_id", JsonValue::String(e.node_id.to_string())),
                        ("version", JsonValue::Number(f64::from(e.version))),
                        ("status", JsonValue::String(e.status.clone())),
                        ("title", JsonValue::String(e.title.clone())),
                        ("immutable", JsonValue::Bool(e.immutable)),
                        ("valid_from", JsonValue::Number(e.valid_from.raw() as f64)),
                        ("tx_time", JsonValue::Number(e.tx_time.raw() as f64)),
                        (
                            "diff",
                            e.diff_from_prev
                                .as_ref()
                                .map_or(JsonValue::Null, |d| JsonValue::String(d.clone())),
                        ),
                    ])
                })
                .collect();
            let is_immutable = wiki.store.node(nid).is_some_and(|n| n.immutable);
            HttpResponse::json(&JsonValue::object(vec![
                ("node_id", JsonValue::String(hist.target_id.to_string())),
                ("immutable", JsonValue::Bool(is_immutable)),
                ("count", JsonValue::Number(entries.len() as f64)),
                ("entries", JsonValue::Array(entries)),
                ("rendered", JsonValue::String(hist.rendered)),
            ]))
        }
        "/api/co-access" => {
            let ca = wiki.store.co_access();
            let mut pairs: Vec<(NodeId, NodeId, u32, f64)> = ca
                .pair_hits
                .iter()
                .map(|(&(a, b), &cnt)| (a, b, cnt, ca.pmi(a, b)))
                .collect();
            pairs.sort_by(|x, y| y.3.total_cmp(&x.3).then_with(|| y.2.cmp(&x.2)));
            pairs.truncate(20);
            let rows: Vec<JsonValue> = pairs
                .into_iter()
                .map(|(a, b, cnt, pmi)| {
                    JsonValue::object(vec![
                        ("a", JsonValue::String(a.to_string())),
                        ("b", JsonValue::String(b.to_string())),
                        ("count", JsonValue::Number(f64::from(cnt))),
                        ("pmi", JsonValue::Number(pmi)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("total_events", JsonValue::Number(ca.total_events as f64)),
                (
                    "tracked_nodes",
                    JsonValue::Number(ca.node_hits.len() as f64),
                ),
                (
                    "tracked_pairs",
                    JsonValue::Number(ca.pair_hits.len() as f64),
                ),
                ("top_pairs", JsonValue::Array(rows)),
            ]))
        }
        "/api/export-schema" => {
            let field_name = query_param(query_str, "field").unwrap_or_else(|| "items".to_string());
            let kind = query_param(query_str, "kind").map(|k| match k.as_str() {
                "skill" => NodeKind::Skill,
                "workflow" => NodeKind::Workflow,
                "wiki" => NodeKind::WikiPage,
                "entity" => NodeKind::Entity,
                "raw" => NodeKind::RawSource,
                _ => NodeKind::Fact,
            });
            let category = query_param(query_str, "category");
            let certified_only =
                query_param(query_str, "certified_only").is_some_and(|v| v == "1" || v == "true");
            let immutable_only =
                query_param(query_str, "immutable_only").is_some_and(|v| v == "1" || v == "true");
            let limit = query_param(query_str, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20)
                .clamp(1, 200);
            let agent = query_param(query_str, "agent");
            let schema = StructuredExportSchema {
                schema_name: "api_export".to_string(),
                fields: vec![StructuredExportField {
                    field_name,
                    kind,
                    category,
                    filter: None,
                    certified_only,
                    immutable_only,
                    limit,
                }],
            };
            HttpResponse::json(&wiki.export_structured(&schema, agent.as_deref(), now))
        }
        "/api/events" => {
            let limit = query_param(query_str, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20)
                .clamp(1, 200);
            let rows: Vec<JsonValue> = wiki
                .events
                .recent(limit)
                .iter()
                .map(crate::io::MemoryEvent::to_json)
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "total_emitted",
                    JsonValue::Number(wiki.events.total_emitted() as f64),
                ),
                ("count", JsonValue::Number(rows.len() as f64)),
                ("events", JsonValue::Array(rows)),
            ]))
        }
        "/api/charts" => {
            let ws = query_param(query_str, "workspace").unwrap_or_else(|| ".".to_string());
            let q = query_param(query_str, "q").unwrap_or_default();
            let allow_sym = query_param(query_str, "allow_symbol_intact")
                .is_some_and(|v| v == "1" || v == "true");
            if q.trim().is_empty() {
                let rows: Vec<JsonValue> = wiki
                    .store
                    .charts()
                    .charts
                    .values()
                    .map(|c| {
                        JsonValue::object(vec![
                            ("id", JsonValue::String(c.id.clone())),
                            ("question", JsonValue::String(c.question.clone())),
                            ("files", JsonValue::Number(c.backing_files.len() as f64)),
                            ("hits", JsonValue::Number(c.hits as f64)),
                        ])
                    })
                    .collect();
                HttpResponse::json(&JsonValue::object(vec![
                    ("count", JsonValue::Number(rows.len() as f64)),
                    ("charts", JsonValue::Array(rows)),
                ]))
            } else {
                let res = wiki.ask_charts(&ws, &q, 10, allow_sym);
                let hits: Vec<JsonValue> = res
                    .hits
                    .iter()
                    .map(|h| {
                        h.chart
                            .to_hit_json(std::path::Path::new(&ws), h.score, &h.integrity)
                    })
                    .collect();
                HttpResponse::json(&JsonValue::object(vec![
                    ("query", JsonValue::String(q)),
                    ("count", JsonValue::Number(hits.len() as f64)),
                    ("stale_hidden", JsonValue::Number(res.stale_hidden as f64)),
                    ("hits", JsonValue::Array(hits)),
                ]))
            }
        }
        "/api/align-context" => HttpResponse::json(&wiki.proxy_stats.to_json()),
        "/api/okf-trust" => {
            let entries: Vec<JsonValue> = wiki
                .audit_okf_trust(now)
                .into_iter()
                .take(100)
                .map(|e| {
                    JsonValue::object(vec![
                        ("node_id", JsonValue::String(e.node_id.to_string())),
                        ("title", JsonValue::String(e.title)),
                        (
                            "trust_tier",
                            JsonValue::String(e.trust_tier.as_str().to_string()),
                        ),
                        ("is_stale", JsonValue::Bool(e.is_stale)),
                        ("freshness_factor", JsonValue::Number(e.freshness_factor)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(entries.len() as f64)),
                ("entries", JsonValue::Array(entries)),
            ]))
        }
        "/api/lifecycle" => {
            let rep = wiki.run_lifecycle(LifecycleConfig::default(), now);
            HttpResponse::json(&JsonValue::object(vec![
                ("working_l1", JsonValue::Number(rep.tier_counts.0 as f64)),
                ("long_term_l2", JsonValue::Number(rep.tier_counts.1 as f64)),
                ("activation_l3", JsonValue::Number(rep.tier_counts.2 as f64)),
                (
                    "promoted_l1_to_l2",
                    JsonValue::Number(rep.promoted_l1_to_l2 as f64),
                ),
                (
                    "promoted_l2_to_l3",
                    JsonValue::Number(rep.promoted_l2_to_l3 as f64),
                ),
                (
                    "demoted_cold_archived",
                    JsonValue::Number(rep.demoted_cold_archived as f64),
                ),
                (
                    "l3_pinned_block_updated",
                    JsonValue::Bool(rep.l3_pinned_block_updated),
                ),
                ("rendered", JsonValue::String(rep.rendered)),
            ]))
        }
        "/api/mem-read" => {
            let title = query_param(query_str, "title").unwrap_or_else(|| "API Input".to_string());
            let text = query_param(query_str, "text").unwrap_or_default();
            match wiki.mem_read_text(&title, &text, &MemReadConfig::default(), now) {
                Ok(rep) => HttpResponse::json(&JsonValue::object(vec![
                    (
                        "modality",
                        JsonValue::String(
                            rep.modality
                                .map_or("unknown", crate::ingest::MemReadModality::as_str)
                                .to_string(),
                        ),
                    ),
                    ("nodes_added", JsonValue::Number(rep.nodes_added as f64)),
                    ("nodes_noop", JsonValue::Number(rep.nodes_noop as f64)),
                    (
                        "secrets_redacted",
                        JsonValue::Number(rep.secrets_redacted as f64),
                    ),
                    (
                        "compression_savings_ratio",
                        JsonValue::Number(rep.compression_savings_ratio),
                    ),
                    ("rendered", JsonValue::String(rep.rendered)),
                ])),
                Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(e.to_string()),
                )])),
            }
        }
        "/api/lineage" => {
            if let Some(node_raw) = query_param(query_str, "node") {
                let nid = NodeId(
                    node_raw
                        .strip_prefix('n')
                        .or_else(|| node_raw.strip_prefix('N'))
                        .unwrap_or(&node_raw)
                        .parse::<u64>()
                        .unwrap_or(0),
                );
                let tr = wiki.inspect_node_lineage(nid);
                HttpResponse::json(&JsonValue::object(vec![
                    ("node_id", JsonValue::String(tr.node_id.to_string())),
                    ("title", JsonValue::String(tr.title)),
                    ("origin_count", JsonValue::Number(tr.origins.len() as f64)),
                    ("rendered", JsonValue::String(tr.rendered)),
                ]))
            } else if let Some(src) = query_param(query_str, "source") {
                let imp = wiki.preview_source_impact(&src);
                HttpResponse::json(&JsonValue::object(vec![
                    ("source_key", JsonValue::String(imp.source_key)),
                    ("tracked", JsonValue::Bool(imp.tracked)),
                    ("memo_units", JsonValue::Number(imp.memo_units as f64)),
                    (
                        "exclusive_nodes",
                        JsonValue::Number(imp.exclusive_nodes.len() as f64),
                    ),
                    (
                        "shared_nodes",
                        JsonValue::Number(imp.shared_nodes.len() as f64),
                    ),
                    ("rendered", JsonValue::String(imp.rendered)),
                ]))
            } else {
                HttpResponse::json(&JsonValue::object(vec![
                    (
                        "tracked_sources",
                        JsonValue::Number(wiki.store.lineage().len() as f64),
                    ),
                    (
                        "total_memo_units",
                        JsonValue::Number(wiki.store.lineage().total_memo_units() as f64),
                    ),
                ]))
            }
        }
        "/api/nodesets" => {
            if let Some(name) = query_param(query_str, "set") {
                let members: Vec<JsonValue> = wiki
                    .nodes_in_set(&name)
                    .into_iter()
                    .map(|id| JsonValue::String(id.to_string()))
                    .collect();
                HttpResponse::json(&JsonValue::object(vec![
                    ("name", JsonValue::String(name)),
                    ("count", JsonValue::Number(members.len() as f64)),
                    ("members", JsonValue::Array(members)),
                ]))
            } else {
                let rows: Vec<JsonValue> = wiki
                    .list_node_sets()
                    .into_iter()
                    .map(|s| {
                        JsonValue::object(vec![
                            ("name", JsonValue::String(s.name)),
                            ("anchor_id", JsonValue::String(s.anchor_id.to_string())),
                            ("member_count", JsonValue::Number(s.member_count as f64)),
                        ])
                    })
                    .collect();
                HttpResponse::json(&JsonValue::object(vec![
                    ("count", JsonValue::Number(rows.len() as f64)),
                    ("node_sets", JsonValue::Array(rows)),
                ]))
            }
        }
        "/api/memify" => match wiki.memify(&MemifyConfig::default(), now) {
            Ok(rep) => HttpResponse::json(&JsonValue::object(vec![
                (
                    "coding_rules_distilled",
                    JsonValue::Number(rep.coding_rules_distilled.len() as f64),
                ),
                (
                    "rules_linked_to_set",
                    JsonValue::Number(rep.rules_linked_to_set as f64),
                ),
                (
                    "weak_edges_pruned",
                    JsonValue::Number(rep.weak_edges_pruned as f64),
                ),
                (
                    "strong_edges_reinforced",
                    JsonValue::Number(rep.strong_edges_reinforced as f64),
                ),
                ("rendered", JsonValue::String(rep.rendered)),
            ])),
            Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                "error",
                JsonValue::String(e.to_string()),
            )])),
        },
        "/api/memfs" => {
            let dir =
                query_param(query_str, "dir").unwrap_or_else(|| ".agent_wiki/memfs".to_string());
            match AgentWiki::memfs_prompt(&dir) {
                Ok(prompt) => HttpResponse::json(&JsonValue::object(vec![
                    ("dir", JsonValue::String(dir)),
                    ("prompt_chars", JsonValue::Number(prompt.len() as f64)),
                    ("prompt", JsonValue::String(prompt)),
                ])),
                Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(e.to_string()),
                )])),
            }
        }
        "/api/agent-file" => {
            let mut cfg = AgentFileConfig::default();
            if let Some(name) = query_param(query_str, "name") {
                cfg.agent_name = name;
            }
            match wiki.export_agent_file(&cfg, now) {
                Ok(exp) => HttpResponse::json(&JsonValue::object(vec![
                    ("agent_name", JsonValue::String(exp.agent_name)),
                    ("sha256", JsonValue::String(exp.sha256)),
                    (
                        "blocks_exported",
                        JsonValue::Number(exp.blocks_exported as f64),
                    ),
                    (
                        "tools_exported",
                        JsonValue::Number(exp.tools_exported as f64),
                    ),
                    (
                        "nodes_exported",
                        JsonValue::Number(exp.nodes_exported as f64),
                    ),
                    (
                        "secrets_redacted",
                        JsonValue::Number(exp.secrets_redacted as f64),
                    ),
                ])),
                Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(e.to_string()),
                )])),
            }
        }
        "/api/squash" => {
            let raw_id = query_param(query_str, "id").unwrap_or_else(|| "1".to_string());
            let nid = NodeId(
                raw_id
                    .strip_prefix('n')
                    .or_else(|| raw_id.strip_prefix('N'))
                    .unwrap_or(&raw_id)
                    .parse::<u64>()
                    .unwrap_or(1),
            );
            let depth = query_param(query_str, "depth")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(0, 6);
            let max_tokens = query_param(query_str, "max_tokens")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4_000)
                .clamp(200, 32_000);
            match wiki.squash_node(
                nid,
                &SquashConfig {
                    max_depth: depth,
                    max_tokens,
                    ..SquashConfig::default()
                },
            ) {
                Ok(rep) => HttpResponse::json(&JsonValue::object(vec![
                    ("root_id", JsonValue::String(rep.root_id.to_string())),
                    (
                        "included_count",
                        JsonValue::Number(rep.included_nodes.len() as f64),
                    ),
                    (
                        "max_depth_reached",
                        JsonValue::Number(rep.max_depth_reached as f64),
                    ),
                    (
                        "cycles_avoided",
                        JsonValue::Number(rep.cycles_avoided as f64),
                    ),
                    ("total_tokens", JsonValue::Number(rep.total_tokens as f64)),
                    ("markdown", JsonValue::String(rep.markdown)),
                ])),
                Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(e.to_string()),
                )])),
            }
        }
        "/api/dot" => {
            let max_nodes = query_param(query_str, "max_nodes")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64)
                .clamp(1, 512);
            let dot = wiki.export_graph_dot(max_nodes);
            HttpResponse::json(&JsonValue::object(vec![
                ("max_nodes", JsonValue::Number(max_nodes as f64)),
                ("dot", JsonValue::String(dot)),
            ]))
        }
        "/api/teams" => {
            let agent = query_param(query_str, "agent");
            let drill_raw = query_param(query_str, "drill");
            let equipped = agent.as_deref().map(|a| {
                JsonValue::Array(
                    wiki.equipped_nodes_for_agent(a)
                        .into_iter()
                        .map(|id| JsonValue::String(id.to_string()))
                        .collect(),
                )
            });
            let pyramid = drill_raw.and_then(|r| {
                let id_num = r
                    .strip_prefix('n')
                    .or_else(|| r.strip_prefix('N'))
                    .unwrap_or(&r)
                    .parse::<u64>()
                    .ok()?;
                wiki.drill_down_pyramid(NodeId(id_num), agent.as_deref(), None)
                    .map(|p| p.to_json())
            });
            HttpResponse::json(&JsonValue::object(vec![
                ("registry", wiki.store.teams().to_json()),
                ("equipped_nodes", equipped.unwrap_or(JsonValue::Null)),
                ("pyramid", pyramid.unwrap_or(JsonValue::Null)),
            ]))
        }
        "/api/forest" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let top_docs = query_param(query_str, "top_docs")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 32);
            let top_k = query_param(query_str, "top_k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(1, 32);
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1_200)
                .clamp(100, 16_000);
            let project = query_param(query_str, "project");
            let set = query_param(query_str, "set");
            let res = wiki.search_pageindex_forest(
                &q,
                top_docs,
                top_k,
                budget,
                project.as_deref(),
                set.as_deref(),
            );
            let hits: Vec<JsonValue> = res
                .hits
                .iter()
                .map(|h| {
                    JsonValue::object(vec![
                        ("doc_id", JsonValue::String(h.doc_id.clone())),
                        ("doc_title", JsonValue::String(h.doc_title.clone())),
                        ("breadcrumb", JsonValue::String(h.breadcrumb.clone())),
                        ("start_line", JsonValue::Number(h.line_span.0 as f64)),
                        ("end_line", JsonValue::Number(h.line_span.1 as f64)),
                        ("score", JsonValue::Number(h.combined_score)),
                        ("tokens", JsonValue::Number(h.tokens as f64)),
                        ("body", JsonValue::String(h.body.clone())),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("docs_total", JsonValue::Number(res.docs_total as f64)),
                ("docs_selected", JsonValue::Number(res.docs_selected as f64)),
                ("docs_pruned", JsonValue::Number(res.docs_pruned as f64)),
                ("hits", JsonValue::Array(hits)),
                ("rendered", JsonValue::String(res.rendered)),
            ]))
        }
        "/api/skill-factory" => {
            let topic = query_param(query_str, "topic").unwrap_or_default();
            let title = query_param(query_str, "title").unwrap_or_default();
            let set = query_param(query_str, "set");
            let project = query_param(query_str, "project");
            let cfg = SkillFactoryConfig {
                node_set: set,
                project_scope: project,
                ..SkillFactoryConfig::default()
            };
            match wiki.synthesize_domain_skill(&topic, &title, &cfg, now) {
                Ok(rep) => HttpResponse::json(&JsonValue::object(vec![
                    (
                        "skill_node_id",
                        rep.skill_node_id
                            .map_or(JsonValue::Null, |id| JsonValue::String(id.to_string())),
                    ),
                    ("skill_title", JsonValue::String(rep.skill_title)),
                    (
                        "sources_synthesized",
                        JsonValue::Number(rep.sources_synthesized as f64),
                    ),
                    (
                        "rules_extracted",
                        JsonValue::Number(rep.rules_extracted as f64),
                    ),
                    (
                        "pitfalls_extracted",
                        JsonValue::Number(rep.pitfalls_extracted as f64),
                    ),
                    ("shield_passed", JsonValue::Bool(rep.shield_passed)),
                    ("shacl_passed", JsonValue::Bool(rep.shacl_passed)),
                    (
                        "rendered_skill_md",
                        JsonValue::String(rep.rendered_skill_md),
                    ),
                ])),
                Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(e.to_string()),
                )])),
            }
        }
        "/api/poem" => {
            let receipts: Vec<JsonValue> = wiki
                .store
                .execution_receipts()
                .values()
                .map(|r| {
                    JsonValue::object(vec![
                        ("receipt_id", JsonValue::String(r.receipt_id.clone())),
                        ("tool_name", JsonValue::String(r.tool_name.clone())),
                        ("exit_code", JsonValue::Number(f64::from(r.exit_code))),
                        ("valid", JsonValue::Bool(wiki.verify_execution_receipt(r))),
                    ])
                })
                .collect();
            let forged: Vec<JsonValue> = wiki
                .store
                .nodes()
                .filter_map(|n| wiki.audit_forged_reasoning(n.id))
                .filter(|v| v.is_forged_risk)
                .map(|v| {
                    JsonValue::object(vec![
                        ("node_id", JsonValue::String(v.node_id.to_string())),
                        ("reason", JsonValue::String(v.reason)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("receipts", JsonValue::Array(receipts)),
                ("forged_risks", JsonValue::Array(forged)),
            ]))
        }
        "/api/mind-guard" => {
            let intent = query_param(query_str, "intent")
                .or_else(|| query_param(query_str, "q"))
                .unwrap_or_default();
            let top_k = query_param(query_str, "top_k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 32);
            let req = QueryRequest::current(&intent, now).with_top_k(top_k);
            let hits = wiki.search(&req);
            let ids: Vec<NodeId> = hits.ranked.into_iter().map(|h| h.node_id).collect();
            let rep = wiki.screen_retrieved_with_mind(&intent, &ids, &MindConfig::default());
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "allowed",
                    JsonValue::Array(
                        rep.allowed_ids
                            .into_iter()
                            .map(|id| JsonValue::String(id.to_string()))
                            .collect(),
                    ),
                ),
                ("farma_blocked", JsonValue::Number(rep.farma_blocked as f64)),
                (
                    "hijack_blocked",
                    JsonValue::Number(rep.hijack_blocked as f64),
                ),
                (
                    "blocked",
                    JsonValue::Array(
                        rep.blocked
                            .into_iter()
                            .map(|d| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(d.node_id.to_string())),
                                    ("risk_score", JsonValue::Number(d.risk_score)),
                                    ("reason", JsonValue::String(d.reason)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]))
        }
        "/api/jit-ask" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1_200)
                .clamp(120, 16_000);
            let cfg = JitRetrieveConfig {
                token_budget: budget,
                ..JitRetrieveConfig::default()
            };
            let res = wiki.jit_retrieve(&q, &cfg, now);
            HttpResponse::json(&JsonValue::object(vec![
                ("used_jit_fallback", JsonValue::Bool(res.used_jit_fallback)),
                ("aot_confidence", JsonValue::Number(res.aot_confidence)),
                ("aot_hits", JsonValue::Number(res.aot_hits as f64)),
                ("forest_hits", JsonValue::Number(res.forest_hits as f64)),
                ("ccr_recovered", JsonValue::Number(res.ccr_recovered as f64)),
                ("rendered", JsonValue::String(res.rendered)),
            ]))
        }
        "/api/memskill" => {
            let domain = query_param(query_str, "domain").unwrap_or_else(|| "default".to_string());
            let q = query_param(query_str, "q").unwrap_or_else(|| "security review".to_string());
            let expected = query_param(query_str, "expect")
                .and_then(|s| {
                    s.strip_prefix('n')
                        .or_else(|| s.strip_prefix('N'))
                        .unwrap_or(&s)
                        .parse::<u64>()
                        .ok()
                })
                .map(NodeId)
                .or_else(|| wiki.store.nodes().next().map(|n| n.id));
            if let Some(exp_id) = expected {
                let case = MemSkillEvalCase {
                    query: q,
                    expected_node_id: exp_id,
                    must_block_ids: Vec::new(),
                };
                match wiki.evolve_memory_policy(&domain, &[case], now) {
                    Ok(rep) => HttpResponse::json(&JsonValue::object(vec![
                        ("promoted", JsonValue::Bool(rep.promoted)),
                        ("baseline_score", JsonValue::Number(rep.baseline_score)),
                        ("evolved_score", JsonValue::Number(rep.evolved_score)),
                        (
                            "policy_node_id",
                            rep.policy_node_id
                                .map_or(JsonValue::Null, |id| JsonValue::String(id.to_string())),
                        ),
                    ])),
                    Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                        "error",
                        JsonValue::String(e.to_string()),
                    )])),
                }
            } else {
                HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String("store is empty".to_string()),
                )]))
            }
        }
        "/api/decisions" => {
            let q = query_param(query_str, "q");
            let cat = query_param(query_str, "category");
            if let Some(query) = q {
                let precs = wiki.find_similar_decisions(&query, cat.as_deref(), None, 8);
                let arr: Vec<JsonValue> = precs
                    .into_iter()
                    .map(|p| {
                        JsonValue::object(vec![
                            ("decision_id", JsonValue::String(p.decision_id)),
                            ("title", JsonValue::String(p.title)),
                            ("outcome", JsonValue::String(p.outcome.as_str().to_string())),
                            ("similarity", JsonValue::Number(p.similarity)),
                            (
                                "is_cautionary_warning",
                                JsonValue::Bool(p.is_cautionary_warning),
                            ),
                            ("guidance", JsonValue::String(p.guidance)),
                        ])
                    })
                    .collect();
                HttpResponse::json(&JsonValue::object(vec![(
                    "precedents",
                    JsonValue::Array(arr),
                )]))
            } else {
                HttpResponse::json(&wiki.store.decisions().to_json())
            }
        }
        "/api/datalog" => {
            let program = query_param(query_str, "program").unwrap_or_default();
            let pred = query_param(query_str, "pred");
            match wiki.evaluate_datalog_program(&program, &[], now, 4_000) {
                Ok(rep) => {
                    let facts = pred
                        .as_deref()
                        .map_or_else(|| rep.derived_facts.clone(), |p| rep.query_predicate(p));
                    let proof = facts.first().map_or_default(|f| rep.explain_fact(f, 5));
                    let arr: Vec<JsonValue> = facts
                        .into_iter()
                        .take(80)
                        .map(|f| JsonValue::String(f.display()))
                        .collect();
                    HttpResponse::json(&JsonValue::object(vec![
                        ("edb_facts", JsonValue::Number(rep.edb_fact_count as f64)),
                        (
                            "derived_count",
                            JsonValue::Number(rep.derived_facts.len() as f64),
                        ),
                        ("iterations", JsonValue::Number(rep.iterations as f64)),
                        ("facts", JsonValue::Array(arr)),
                        ("sample_proof", JsonValue::String(proof)),
                    ]))
                }
                Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(e.to_string()),
                )])),
            }
        }
        "/api/facets" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let fields_raw =
                query_param(query_str, "fields").unwrap_or_else(|| "kind,project,tier".to_string());
            let fields: Vec<FacetField> =
                fields_raw.split(',').map(FacetField::parse_str).collect();
            let cursor = query_param(query_str, "cursor")
                .as_deref()
                .and_then(ScrollCursor::decode);
            let page_size = query_param(query_str, "page_size")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10)
                .clamp(1, 100);
            let mut req =
                QueryRequest::current(&q, now).with_top_k(wiki.store.node_count().max(64));
            if let Some(rec) = query_param(query_str, "recipe") {
                req = req.with_recipe(SearchRecipe::parse_str(&rec));
            }
            let facet_rep = wiki.search_facets(&req, &fields);
            let page = wiki.scroll_search(&req, cursor, page_size);
            let facets_obj = JsonValue::Object(
                facet_rep
                    .buckets
                    .into_iter()
                    .map(|(k, map)| {
                        (
                            k,
                            JsonValue::Object(
                                map.into_iter()
                                    .map(|(bk, cnt)| (bk, JsonValue::Number(cnt as f64)))
                                    .collect(),
                            ),
                        )
                    })
                    .collect(),
            );
            HttpResponse::json(&JsonValue::object(vec![
                ("total_hits", JsonValue::Number(facet_rep.total_hits as f64)),
                ("facets", facets_obj),
                (
                    "next_cursor",
                    page.next_cursor
                        .map_or(JsonValue::Null, |c| JsonValue::String(c.encode())),
                ),
                (
                    "total_remaining",
                    JsonValue::Number(page.total_remaining as f64),
                ),
            ]))
        }
        "/api/exact-search" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let metric = ExactDistanceMetric::parse_str(
                &query_param(query_str, "metric").unwrap_or_else(|| "cosine".to_string()),
            );
            let top_k = query_param(query_str, "top_k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 50);
            let agent = query_param(query_str, "agent");
            let rep = wiki.search_vector_exact_verified(
                &q,
                metric,
                top_k,
                4,
                agent.as_deref(),
                None,
                now,
            );
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "candidates_fetched",
                    JsonValue::Number(rep.candidates_fetched as f64),
                ),
                (
                    "live_filtered_out",
                    JsonValue::Number(rep.live_filtered_out as f64),
                ),
                (
                    "hits",
                    JsonValue::Array(
                        rep.hits
                            .into_iter()
                            .map(|h| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(h.node_id.to_string())),
                                    ("exact_score", JsonValue::Number(f64::from(h.exact_score))),
                                    ("approx_score", JsonValue::Number(f64::from(h.approx_score))),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]))
        }
        "/api/semantic-layer" => {
            if let Some(tables_raw) = query_param(query_str, "tables") {
                let tables: Vec<String> = tables_raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let refs: Vec<&str> = tables.iter().map(String::as_str).collect();
                let plan = wiki.plan_sql_join_path(&refs);
                HttpResponse::json(&JsonValue::object(vec![
                    ("connected", JsonValue::Bool(plan.connected)),
                    (
                        "root_table",
                        plan.root_table.map_or(JsonValue::Null, JsonValue::String),
                    ),
                    (
                        "tables_in_plan",
                        JsonValue::Array(
                            plan.tables_in_plan
                                .into_iter()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    (
                        "disconnected_tables",
                        JsonValue::Array(
                            plan.disconnected_tables
                                .into_iter()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    ("warnings", JsonValue::Number(plan.warnings.len() as f64)),
                    (
                        "rendered_sql_joins",
                        JsonValue::String(plan.rendered_sql_joins),
                    ),
                ]))
            } else {
                HttpResponse::json(&wiki.store.semantic_catalog().to_json())
            }
        }
        "/api/answerable" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let concepts: Vec<String> = query_param(query_str, "concepts").map_or_default(|c| {
                c.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            });
            let req_cert = query_param(query_str, "certified").is_none_or(|v| v != "false");
            let rep = wiki.check_schema_answerable(&q, &concepts, req_cert);
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "verdict",
                    JsonValue::String(rep.verdict.as_str().to_string()),
                ),
                ("reason", JsonValue::String(rep.reason)),
                (
                    "matched_metrics",
                    JsonValue::Array(
                        rep.matched_metrics
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "matched_tables",
                    JsonValue::Array(
                        rep.matched_tables
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "missing_concepts",
                    JsonValue::Array(
                        rep.missing_concepts
                            .into_iter()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "suggestions",
                    JsonValue::Array(rep.suggestions.into_iter().map(JsonValue::String).collect()),
                ),
            ]))
        }
        "/api/mental-models" => {
            if let Some(id) = query_param(query_str, "id") {
                match wiki.read_mental_model(&id, true, now) {
                    Some(res) => HttpResponse::json(&JsonValue::object(vec![
                        ("id", JsonValue::String(res.model.id)),
                        (
                            "status",
                            JsonValue::String(res.model.status.as_str().to_string()),
                        ),
                        ("cache_hit", JsonValue::Bool(res.cache_hit)),
                        ("was_refreshed", JsonValue::Bool(res.was_refreshed)),
                        ("summary", JsonValue::String(res.model.summary)),
                    ])),
                    None => HttpResponse::not_found("Mental model not found"),
                }
            } else {
                HttpResponse::json(&wiki.store.mental_models().to_json())
            }
        }
        "/api/causal-chains" => {
            let src = query_param(query_str, "from")
                .and_then(|s| s.trim_start_matches(['n', 'N']).parse::<u64>().ok())
                .map(NodeId);
            let dst = query_param(query_str, "to")
                .and_then(|s| s.trim_start_matches(['n', 'N']).parse::<u64>().ok())
                .map(NodeId);
            let max_depth = query_param(query_str, "depth")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let disp =
                query_param(query_str, "disposition").map(|d| DispositionProfile::parse_preset(&d));
            match src {
                Some(src_id) => {
                    let cfg = CausalChainConfig {
                        max_depth,
                        disposition: disp,
                        now,
                        ..CausalChainConfig::default()
                    };
                    let rep = wiki.trace_causal_chains(src_id, dst, &cfg);
                    HttpResponse::json(&JsonValue::object(vec![
                        (
                            "source_node",
                            JsonValue::String(rep.source_node.to_string()),
                        ),
                        ("chain_count", JsonValue::Number(rep.chains.len() as f64)),
                        (
                            "pruned_anachronistic_hops",
                            JsonValue::Number(rep.pruned_anachronistic_hops as f64),
                        ),
                        (
                            "symbolic_anchors",
                            JsonValue::Number(rep.symbolic_anchors.len() as f64),
                        ),
                    ]))
                }
                None => HttpResponse::not_found("Specify ?from=N1"),
            }
        }
        "/api/extract-template" => {
            let list: Vec<JsonValue> = builtin_domain_templates()
                .into_iter()
                .map(|t| {
                    JsonValue::object(vec![
                        ("name", JsonValue::String(t.name)),
                        (
                            "auto_type",
                            JsonValue::String(t.auto_type.as_str().to_string()),
                        ),
                        ("description", JsonValue::String(t.description)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![(
                "templates",
                JsonValue::Array(list),
            )]))
        }
        "/api/spatial" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let lat = query_param(query_str, "lat").and_then(|s| s.parse::<f64>().ok());
            let lon = query_param(query_str, "lon").and_then(|s| s.parse::<f64>().ok());
            let radius = query_param(query_str, "radius_km").and_then(|s| s.parse::<f64>().ok());
            let region = query_param(query_str, "region");
            let zone = query_param(query_str, "zone");
            let top_k = query_param(query_str, "top_k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            let res = wiki.search_spatial(
                &q,
                lat,
                lon,
                radius,
                region.as_deref(),
                zone.as_deref(),
                top_k,
                now,
            );
            let hits: Vec<JsonValue> = res
                .ranked
                .into_iter()
                .map(|h| {
                    let node = wiki.store.node(h.node_id);
                    JsonValue::object(vec![
                        ("node_id", JsonValue::String(h.node_id.to_string())),
                        (
                            "title",
                            JsonValue::String(node.map_or("", |n| n.title.as_str()).to_string()),
                        ),
                        ("score", JsonValue::Number(h.score)),
                    ])
                })
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(hits.len() as f64)),
                ("hits", JsonValue::Array(hits)),
            ]))
        }
        "/api/embed-presets" => {
            let presets: Vec<JsonValue> = EmbeddingModelPreset::all()
                .iter()
                .map(|p| p.spec_to_json())
                .collect();
            HttpResponse::json(&JsonValue::object(vec![
                ("count", JsonValue::Number(presets.len() as f64)),
                (
                    "remote_embedder_attached",
                    JsonValue::Bool(wiki.engine.remote_embedder.is_some()),
                ),
                (
                    "local_m2v_attached",
                    JsonValue::Bool(wiki.engine.local_embedder.is_some()),
                ),
                (
                    "julia_attached",
                    JsonValue::Bool(wiki.engine.julia_client.is_some()),
                ),
                (
                    "rabitq_vectors",
                    JsonValue::Number(wiki.engine.rabitq_index.len() as f64),
                ),
                ("presets", JsonValue::Array(presets)),
            ]))
        }
        "/api/rewoo" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let agent = query_param(query_str, "agent");
            let hyde = wiki.pseudo_hyde_expand(&q, 4);
            let plan = wiki.plan_rewoo(&q);
            match wiki.execute_rewoo(&plan, agent.as_deref(), now) {
                Ok(rep) => HttpResponse::json(&JsonValue::object(vec![
                    ("goal", JsonValue::String(rep.goal)),
                    (
                        "layers",
                        JsonValue::Number(rep.execution_layers.len() as f64),
                    ),
                    ("steps", JsonValue::Number(rep.step_outputs.len() as f64)),
                    (
                        "evidence_nodes",
                        JsonValue::Array(
                            rep.evidence_nodes
                                .into_iter()
                                .map(|id| JsonValue::String(id.to_string()))
                                .collect(),
                        ),
                    ),
                    ("synthesis", JsonValue::String(rep.synthesis)),
                    ("mindmap", JsonValue::String(rep.mindmap_markdown)),
                    ("pseudo_hyde", JsonValue::String(hyde.expanded_query)),
                ])),
                Err(e) => HttpResponse::json(&JsonValue::object(vec![(
                    "error",
                    JsonValue::String(e.to_string()),
                )])),
            }
        }
        "/api/verify-citations" => {
            let response = query_param(query_str, "response").unwrap_or_default();
            let agent = query_param(query_str, "agent");
            let rep = wiki.verify_citations(&response, None, agent.as_deref(), now);
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "total_citations",
                    JsonValue::Number(rep.total_citations as f64),
                ),
                (
                    "verified_citations",
                    JsonValue::Number(rep.verified_citations as f64),
                ),
                (
                    "ghost_citations",
                    JsonValue::Number(rep.ghost_citations.len() as f64),
                ),
                (
                    "citation_precision",
                    JsonValue::Number(rep.citation_precision),
                ),
                (
                    "sentence_grounding_coverage",
                    JsonValue::Number(rep.sentence_grounding_coverage),
                ),
                (
                    "sanitized_response",
                    JsonValue::String(rep.sanitized_response),
                ),
                (
                    "aligned_spans",
                    JsonValue::Array(
                        rep.aligned_spans
                            .into_iter()
                            .map(|s| {
                                JsonValue::object(vec![
                                    ("node_id", JsonValue::String(s.node_id.to_string())),
                                    ("line_number", JsonValue::Number(s.line_number as f64)),
                                    ("excerpt", JsonValue::String(s.excerpt)),
                                    ("overlap_score", JsonValue::Number(s.overlap_score)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]))
        }
        "/api/mindmap" => {
            let q = query_param(query_str, "q").unwrap_or_else(|| "Knowledge Map".to_string());
            let limit = query_param(query_str, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(12)
                .clamp(1, 32);
            let mut req = QueryRequest::current(&q, now);
            req.top_k = limit;
            let res = wiki.search_cached(&req);
            let ids: Vec<NodeId> = res.ranked.into_iter().map(|h| h.node_id).collect();
            let mm = wiki.render_mindmap(&q, &ids, limit);
            HttpResponse::json(&JsonValue::object(vec![
                ("topic", JsonValue::String(q)),
                ("node_count", JsonValue::Number(ids.len() as f64)),
                ("mindmap", JsonValue::String(mm)),
            ]))
        }
        "/api/rubric-eval" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let response = query_param(query_str, "response").unwrap_or_default();
            let ctx = query_param(query_str, "context").unwrap_or_default();
            let contexts = if ctx.trim().is_empty() {
                Vec::new()
            } else {
                vec![ctx]
            };
            let rep = wiki.evaluate_rubrics_score(
                &q,
                &response,
                &contexts,
                &RubricScale::technical_grounding_5(),
            );
            HttpResponse::json(&JsonValue::object(vec![
                ("rubric_name", JsonValue::String(rep.rubric_name)),
                ("level_index", JsonValue::Number(rep.level_index as f64)),
                ("max_level", JsonValue::Number(rep.max_level as f64)),
                ("level_label", JsonValue::String(rep.level_label)),
                ("normalized_score", JsonValue::Number(rep.normalized_score)),
                ("source", JsonValue::String(rep.source)),
                ("rationale", JsonValue::String(rep.rationale)),
            ]))
        }
        "/api/xmemory" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let agent = query_param(query_str, "agent");
            let budget = query_param(query_str, "budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(600)
                .clamp(100, 8000);
            let res = wiki.xmemory_retrieve(
                &q,
                None,
                agent.as_deref(),
                now,
                &XMemoryConfig::default(),
                &XMemoryRetrieveConfig {
                    token_budget: budget,
                    ..XMemoryRetrieveConfig::default()
                },
            );
            HttpResponse::json(&JsonValue::object(vec![
                (
                    "selected_themes",
                    JsonValue::Number(res.selected_themes.len() as f64),
                ),
                (
                    "selected_components",
                    JsonValue::Number(res.selected_components.len() as f64),
                ),
                (
                    "expanded_messages",
                    JsonValue::Number(res.expanded_messages.len() as f64),
                ),
                (
                    "triggered_expansion",
                    JsonValue::Bool(res.triggered_expansion),
                ),
                (
                    "uncertainty_before",
                    JsonValue::Number(res.uncertainty_before_expansion),
                ),
                (
                    "uncertainty_after",
                    JsonValue::Number(res.uncertainty_after_expansion),
                ),
                (
                    "token_savings_ratio",
                    JsonValue::Number(res.token_savings_ratio),
                ),
                ("rendered", JsonValue::String(res.rendered)),
            ]))
        }
        "/api/memo-interrogate" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let agent = query_param(query_str, "agent");
            let rep = wiki.memo_interrogate(
                &q,
                now,
                &MemoInterrogateConfig {
                    agent_id: agent,
                    ..MemoInterrogateConfig::default()
                },
            );
            HttpResponse::json(&JsonValue::object(vec![
                ("turns", JsonValue::Number(rep.turns.len() as f64)),
                (
                    "cited_count",
                    JsonValue::Number(rep.cited_nodes.len() as f64),
                ),
                (
                    "distractors_rejected",
                    JsonValue::Number(rep.total_distractors_rejected as f64),
                ),
                ("anchor_coverage", JsonValue::Number(rep.anchor_coverage)),
                ("confidence", JsonValue::Number(rep.confidence)),
                ("abstained", JsonValue::Bool(rep.abstained)),
                ("witness_brief", JsonValue::String(rep.witness_brief)),
            ]))
        }
        "/api/memo-export" => {
            let max_s = query_param(query_str, "max")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100)
                .clamp(5, 1000);
            let agent = query_param(query_str, "agent");
            let ds = wiki.export_memo_reflection_qa(max_s, agent.as_deref(), now);
            HttpResponse::json(&JsonValue::object(vec![
                ("sample_count", JsonValue::Number(ds.samples.len() as f64)),
                (
                    "nodes_skipped_governance",
                    JsonValue::Number(ds.nodes_skipped_governance as f64),
                ),
                (
                    "stage_counts",
                    JsonValue::Object(
                        ds.stage_counts
                            .into_iter()
                            .map(|(k, v)| (k, JsonValue::Number(v as f64)))
                            .collect(),
                    ),
                ),
            ]))
        }
        "/api/pageindex-v2" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let node_id = query_param(query_str, "node")
                .and_then(|s| s.trim_start_matches(['n', 'N']).parse::<u64>().ok())
                .map(NodeId);
            let (title, md) = node_id.and_then(|nid| wiki.store.node(nid)).map_or_else(
                || {
                    let all_md = wiki
                        .store
                        .nodes()
                        .filter(|n| n.status == NodeStatus::Active)
                        .take(20)
                        .map(|n| format!("# {}\n{}\n", n.title, n.content.full))
                        .collect::<Vec<_>>()
                        .join("\n");
                    ("WikiCorpus".to_string(), all_md)
                },
                |n| (n.title.clone(), n.content.full.clone()),
            );
            let (tree, stats) = AgentWiki::pageindex_v2(&title, &md, &PageIndexConfig::default());
            let res = wiki.pageindex_reasoned_search(&tree, &q, 4, 800, 16);
            HttpResponse::json(&JsonValue::object(vec![
                ("title", JsonValue::String(title)),
                ("raw_nodes", JsonValue::Number(stats.raw_nodes as f64)),
                ("nodes_split", JsonValue::Number(stats.nodes_split as f64)),
                (
                    "nodes_thinned",
                    JsonValue::Number(stats.nodes_thinned as f64),
                ),
                ("final_nodes", JsonValue::Number(stats.final_nodes as f64)),
                ("reasoning_source", JsonValue::String(res.reasoning_source)),
                ("hits", JsonValue::Number(res.base.hits.len() as f64)),
                ("rendered", JsonValue::String(res.base.rendered)),
            ]))
        }
        "/api/profile" => {
            let cfg = StaticDynamicProfileConfig {
                project_scope: query_param(query_str, "project"),
                agent_id: query_param(query_str, "agent"),
                ..StaticDynamicProfileConfig::default()
            };
            let prof = wiki.static_dynamic_profile(now, &cfg);
            HttpResponse::json(&prof.to_json())
        }
        "/api/faq" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let ps = query_param(query_str, "project");
            if q.trim().is_empty() {
                HttpResponse::json(&wiki.store.faqs().to_json())
            } else {
                let hits = wiki.match_faq(&q, ps.as_deref(), false, 5);
                let arr: Vec<JsonValue> = hits
                    .into_iter()
                    .map(|h| {
                        JsonValue::object(vec![
                            ("id", JsonValue::String(h.entry.id)),
                            ("question", JsonValue::String(h.entry.question)),
                            ("answer", JsonValue::String(h.entry.answer)),
                            ("score", JsonValue::Number(h.score)),
                            ("short_circuited", JsonValue::Bool(h.short_circuited)),
                        ])
                    })
                    .collect();
                HttpResponse::json(&JsonValue::object(vec![("matches", JsonValue::Array(arr))]))
            }
        }
        "/api/rewrite-query" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let history: Vec<ConversationTurn> =
                query_param(query_str, "history").map_or_default(|h| {
                    h.split('|')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| ConversationTurn::user(s.trim()))
                        .collect()
                });
            let res = wiki.rewrite_query(&history, &q);
            HttpResponse::json(&res.to_json())
        }
        "/api/memorilla-slots" => {
            let q = query_param(query_str, "q").unwrap_or_default();
            let num_slots = query_param(query_str, "slots")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(12);
            let cfg = MemorillaConfig {
                num_slots,
                project_scope: query_param(query_str, "project"),
                agent_id: query_param(query_str, "agent"),
                ..MemorillaConfig::default()
            };
            let pkt = wiki.memorilla_slots(&q, now, &cfg);
            HttpResponse::json(&pkt.to_json())
        }
        "/api/graph" => {
            let mermaid = render_architecture_mermaid(&wiki.store, 32);
            let c4 = render_c4_architecture_mermaid(&wiki.store, 10);
            let sequence = render_sequence_mermaid(&wiki.store, 16);
            HttpResponse::json(&JsonValue::object(vec![
                ("nodes", JsonValue::Number(wiki.store.node_count() as f64)),
                ("edges", JsonValue::Number(wiki.store.edge_count() as f64)),
                ("mermaid", JsonValue::String(mermaid)),
                ("c4_mermaid", JsonValue::String(c4)),
                ("sequence_mermaid", JsonValue::String(sequence)),
            ]))
        }
        p if p.starts_with("/node/") => {
            let raw_id = p
                .trim_start_matches("/node/")
                .trim_start_matches(['n', 'N']);
            if let Ok(num) = raw_id.parse::<u64>() {
                let nid = NodeId(num);
                if wiki.store.node(nid).is_some() {
                    let highlight = query_param(query_str, "highlight");
                    return HttpResponse::html(render_node_page_html(
                        wiki,
                        nid,
                        highlight.as_deref(),
                        now,
                    ));
                }
            }
            HttpResponse::not_found("Node not found")
        }
        _ => HttpResponse::not_found("Route not found"),
    }
}

fn api_stats_json(wiki: &AgentWiki, now: Timestamp) -> JsonValue {
    let lint = wiki.lint(now, LintConfig::default());
    let cstats = wiki.cache_stats();
    let kinds: Vec<JsonValue> = wiki
        .store
        .kind_counts()
        .into_iter()
        .map(|(k, c)| {
            JsonValue::object(vec![
                ("kind", JsonValue::String(k.as_str().to_string())),
                ("count", JsonValue::Number(c as f64)),
            ])
        })
        .collect();
    JsonValue::object(vec![
        ("nodes", JsonValue::Number(wiki.store.node_count() as f64)),
        ("edges", JsonValue::Number(wiki.store.edge_count() as f64)),
        (
            "episodes",
            JsonValue::Number(wiki.store.episodes().len() as f64),
        ),
        ("health_score", JsonValue::Number(lint.health_score())),
        ("lint_issues", JsonValue::Number(lint.total_issues() as f64)),
        (
            "log_entries",
            JsonValue::Number(wiki.store.operation_log().len() as f64),
        ),
        ("cache_hits", JsonValue::Number(cstats.hits as f64)),
        (
            "cache_semantic_hits",
            JsonValue::Number(cstats.semantic_hits as f64),
        ),
        ("cache_misses", JsonValue::Number(cstats.misses as f64)),
        ("cache_hit_rate", JsonValue::Number(cstats.hit_rate())),
        ("breakdown", JsonValue::Array(kinds)),
    ])
}

fn api_search_json(
    wiki: &mut AgentWiki,
    query: &str,
    top_k: usize,
    filter: Option<MetadataFilter>,
    max_per_source: Option<usize>,
    now: Timestamp,
) -> JsonValue {
    let mut req = QueryRequest::current(query, now).with_top_k(top_k);
    if let Some(flt) = filter {
        req = req.with_filter(flt);
    }
    if let Some(mps) = max_per_source {
        req = req.with_max_per_source(mps);
    }
    let res = wiki.search_cached(&req);
    let rows: Vec<JsonValue> = res
        .ranked
        .iter()
        .filter_map(|s| {
            let n = wiki.store.node(s.node_id)?;
            Some(JsonValue::object(vec![
                ("id", JsonValue::String(s.node_id.to_string())),
                ("kind", JsonValue::String(n.kind.as_str().to_string())),
                ("title", JsonValue::String(n.title.clone())),
                ("digest", JsonValue::String(n.content.digest.clone())),
                (
                    "source_loc",
                    n.source_loc
                        .as_ref()
                        .map_or(JsonValue::Null, |l| JsonValue::String(l.clone())),
                ),
                ("score", JsonValue::Number(s.score)),
                ("lexical", JsonValue::Number(s.lexical_score)),
                ("hypergraph", JsonValue::Number(s.ppr_score)),
                ("bandit", JsonValue::Number(s.bandit_score)),
            ]))
        })
        .collect();
    JsonValue::object(vec![
        ("query", JsonValue::String(query.to_string())),
        ("confidence", JsonValue::Number(res.confidence)),
        ("abstained", JsonValue::Bool(res.abstained)),
        ("results", JsonValue::Array(rows)),
    ])
}

fn api_pack_json(wiki: &mut AgentWiki, query: &str, budget: usize, now: Timestamp) -> JsonValue {
    let req = QueryRequest::current(query, now);
    let pkt = wiki.pack(&req, budget);
    JsonValue::object(vec![
        ("query", JsonValue::String(query.to_string())),
        ("tokens_used", JsonValue::Number(pkt.total_tokens as f64)),
        ("token_budget", JsonValue::Number(pkt.token_budget as f64)),
        ("entries", JsonValue::Number(pkt.entries.len() as f64)),
        ("rendered", JsonValue::String(pkt.rendered)),
    ])
}

fn api_research_json(
    wiki: &mut AgentWiki,
    query: &str,
    budget: usize,
    now: Timestamp,
) -> JsonValue {
    let cfg = DeepResearchConfig {
        max_iterations: 3,
        token_budget: budget,
        file_back: false,
    };
    match wiki.deep_research(query, &[], now, cfg) {
        Ok(dossier) => JsonValue::object(vec![
            ("query", JsonValue::String(dossier.query)),
            (
                "iterations",
                JsonValue::Number(dossier.iterations_run as f64),
            ),
            (
                "evidence_count",
                JsonValue::Number(dossier.evidence_nodes.len() as f64),
            ),
            (
                "citations",
                JsonValue::Array(
                    dossier
                        .citations
                        .into_iter()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "pitfalls",
                JsonValue::Array(
                    dossier
                        .pitfalls
                        .into_iter()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            ("mermaid", JsonValue::String(dossier.mermaid_diagram)),
            ("markdown", JsonValue::String(dossier.markdown)),
        ]),
        Err(e) => JsonValue::object(vec![("error", JsonValue::String(e.to_string()))]),
    }
}

fn api_lint_json(wiki: &AgentWiki, now: Timestamp) -> JsonValue {
    let rep = wiki.lint(now, LintConfig::default());
    JsonValue::object(vec![
        ("health_score", JsonValue::Number(rep.health_score())),
        ("total_issues", JsonValue::Number(rep.total_issues() as f64)),
        ("orphans", JsonValue::Number(rep.orphans.len() as f64)),
        (
            "broken_links",
            JsonValue::Number(rep.broken_links.len() as f64),
        ),
        (
            "knowledge_gaps",
            JsonValue::Number(rep.knowledge_gaps.len() as f64),
        ),
        (
            "stale_nodes",
            JsonValue::Number(rep.stale_nodes.len() as f64),
        ),
        ("conflicts", JsonValue::Number(rep.conflicts.len() as f64)),
        (
            "disputed",
            JsonValue::Number(rep.disputed_nodes.len() as f64),
        ),
        (
            "dependency_cycles",
            JsonValue::Number(rep.dependency_cycles.len() as f64),
        ),
        (
            "complex_modules",
            JsonValue::Number(rep.complex_modules.len() as f64),
        ),
        ("markdown", JsonValue::String(rep.to_markdown(&wiki.store))),
    ])
}

fn api_topology_json(wiki: &AgentWiki) -> JsonValue {
    let topo = wiki.topology();
    JsonValue::object(vec![
        ("modules", JsonValue::Number(topo.modules.len() as f64)),
        (
            "entry_points",
            JsonValue::Number(topo.entry_points.len() as f64),
        ),
        (
            "leaf_primitives",
            JsonValue::Number(topo.leaf_primitives.len() as f64),
        ),
        (
            "dependency_cycles",
            JsonValue::Number(topo.dependency_cycles.len() as f64),
        ),
        (
            "subsystems",
            JsonValue::Number(topo.subsystems.len() as f64),
        ),
    ])
}

fn render_dashboard_html(wiki: &AgentWiki, now: Timestamp) -> String {
    let lint = wiki.lint(now, LintConfig::default());
    let mut body = format!(
        r#"<div class="stats">
  <div class="card"><div class="k">Nodes</div><div class="v">{}</div></div>
  <div class="card"><div class="k">Hyperedges</div><div class="v">{}</div></div>
  <div class="card"><div class="k">Health Score</div><div class="v">{:.0}%</div></div>
  <div class="card"><div class="k">Lint Issues</div><div class="v">{}</div></div>
  <div class="card"><div class="k">Episodes</div><div class="v">{}</div></div>
</div>
<section class="panel">
  <h2>Cognitive-Spectral Search &amp; DeepResearch</h2>
  <div class="row">
    <input id="q" type="text" placeholder="Ask about codebase modules, skills, workflows, or facts..." />
    <button onclick="runQuery('search')">Search</button>
    <button onclick="runQuery('pack')">Pack L0/L1/L2</button>
    <button class="accent" onclick="runQuery('research')">DeepResearch (3-Pass)</button>
  </div>
  <pre id="out" class="output">Enter a query above to run live sub-millisecond retrieval or 3-pass DeepResearch.</pre>
</section>"#,
        wiki.store.node_count(),
        wiki.store.edge_count(),
        lint.health_score() * 100.0,
        lint.total_issues(),
        wiki.store.episodes().len()
    );

    let mut nodes: Vec<_> = wiki
        .store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.kind != NodeKind::Episode)
        .collect();
    nodes.sort_by(|a, b| {
        wiki.store
            .incident_edges(b.id)
            .len()
            .cmp(&wiki.store.incident_edges(a.id).len())
            .then_with(|| a.id.cmp(&b.id))
    });

    body.push_str(
        r#"<section class="panel"><h2>Knowledge &amp; Codebase Index</h2><div class="list">"#,
    );
    for node in nodes.iter().take(120) {
        let deg = wiki.store.incident_edges(node.id).len();
        let loc_badge = node.source_loc.as_deref().map_or(String::new(), |l| {
            format!(" <code>{}</code>", escape_html(l))
        });
        let rel_badge = if node.kind.is_procedural() {
            format!(
                " <span class=\"pill ok\">{:.0}% rel</span>",
                node.bandit.posterior_mean(&[]) * 100.0
            )
        } else {
            String::new()
        };
        let _ = writeln!(
            body,
            "<a class=\"item\" href=\"/node/{}\"><span class=\"pill {}\">{}</span> <strong>{}</strong>{}{} <span class=\"muted\">({} links)</span><div class=\"digest\">{}</div></a>",
            node.id.raw(),
            node.kind.as_str(),
            node.kind.as_str(),
            escape_html(&node.title),
            loc_badge,
            rel_badge,
            deg,
            escape_html(&node.content.digest)
        );
    }
    body.push_str("</div></section>");

    body.push_str(
        r"<script>
async function runQuery(mode) {
  const q = document.getElementById('q').value.trim();
  const out = document.getElementById('out');
  if (!q) { out.textContent = 'Type a query first.'; return; }
  out.textContent = 'Running ' + mode + '...';
  const url = '/api/' + mode + '?q=' + encodeURIComponent(q);
  const res = await fetch(url);
  const data = await res.json();
  if (mode === 'search') {
    out.textContent = JSON.stringify(data, null, 2);
  } else if (mode === 'pack') {
    out.textContent = data.rendered || JSON.stringify(data, null, 2);
  } else {
    out.textContent = data.markdown || JSON.stringify(data, null, 2);
  }
}
</script>",
    );

    wrap_layout("Dashboard", &body)
}

fn render_node_page_html(
    wiki: &AgentWiki,
    nid: NodeId,
    highlight_query: Option<&str>,
    now: Timestamp,
) -> String {
    let Some(node) = wiki.store.node(nid) else {
        return wrap_layout("Not Found", "<p>Node not found.</p>");
    };

    let mut focus = vec![nid];
    let mut neighbors_html = String::new();
    for &eid in wiki.store.incident_edges(nid) {
        if let Some(edge) = wiki.store.edge(eid) {
            for p in &edge.participants {
                if p.node != nid
                    && let Some(other) = wiki.store.node(p.node)
                {
                    if !focus.contains(&p.node) && focus.len() < 12 {
                        focus.push(p.node);
                    }
                    let _ = writeln!(
                        neighbors_html,
                        "<li><span class=\"pill\">{}</span> <a href=\"/node/{}\">{}</a> ({})</li>",
                        escape_html(edge.kind.as_str()),
                        other.id.raw(),
                        escape_html(&other.title),
                        escape_html(other.kind.as_str())
                    );
                }
            }
        }
    }

    let diagram = if node.kind == NodeKind::Workflow {
        render_workflow_mermaid(node)
    } else {
        render_subgraph_mermaid(&wiki.store, &focus, 20)
    };

    let full_text = node.content.text(ResolutionTier::L2);
    let rendered_full_html = if let Some(hl) = highlight_query.filter(|s| !s.trim().is_empty()) {
        let needle = hl.trim();
        let lower_full = full_text.to_ascii_lowercase();
        let lower_needle = needle.to_ascii_lowercase();
        if let Some(start) = lower_full.find(&lower_needle) {
            let end = (start + needle.len()).min(full_text.len());
            if full_text.is_char_boundary(start) && full_text.is_char_boundary(end) {
                let span = CitationSpan {
                    sentence_index: 0,
                    sentence_text: needle.to_string(),
                    node_id: nid,
                    start_char: start,
                    end_char: end,
                    line_number: full_text[..start].lines().count().max(1),
                    excerpt: full_text[start..end].to_string(),
                    overlap_score: 1.0,
                };
                render_highlighted_source_html(full_text, &[span])
            } else {
                escape_html(full_text)
            }
        } else {
            escape_html(full_text)
        }
    } else {
        escape_html(full_text)
    };

    let body = format!(
        r#"<div class="panel">
  <p><a href="/">&larr; Back to Dashboard</a></p>
  <h1><span class="pill {}">{}</span> {}</h1>
  <div class="meta">
    <span>ID: <code>{}</code></span>
    <span>Status: <code>{}</code></span>
    <span>Trust: <code>{}</code></span>
    <span>Opinion: <code>b={:.2} d={:.2} u={:.2}</code></span>
    <span>ACT-R: <code>{:.2}</code></span>
    <span>Source: <code>{}</code></span>
  </div>
  <h3>L1 Digest</h3>
  <p>{}</p>
  <h3>L2 Full Content</h3>
  <pre class="output">{}</pre>
  <h3>Graph Neighborhood (Mermaid)</h3>
  <pre class="mermaid">{}</pre>
  <h3>Connected Hyperedges</h3>
  <ul>{}</ul>
</div>"#,
        node.kind.as_str(),
        node.kind.as_str(),
        escape_html(&node.title),
        node.id,
        node.status.as_str(),
        node.source_trust.as_str(),
        node.opinion.belief,
        node.opinion.disbelief,
        node.opinion.uncertainty,
        node.actr.normalized_activation(now),
        escape_html(node.source_loc.as_deref().unwrap_or("none")),
        escape_html(node.content.text(ResolutionTier::L1)),
        rendered_full_html,
        escape_html(&diagram),
        neighbors_html
    );

    wrap_layout(&node.title, &body)
}

fn render_graph_page_html(wiki: &AgentWiki) -> String {
    let c4 = render_c4_architecture_mermaid(&wiki.store, 10);
    let seq = render_sequence_mermaid(&wiki.store, 16);
    let diagram = render_architecture_mermaid(&wiki.store, 32);
    let body = format!(
        r#"<div class="panel">
  <h2>C4 Layered Architecture</h2>
  <p class="muted">Topological Entry Points &rarr; Core Subsystems &rarr; Foundational Primitives ({} nodes, {} edges).</p>
  <pre class="mermaid">{}</pre>
</div>
<div class="panel">
  <h2>Cross-Module Call Sequence</h2>
  <pre class="mermaid">{}</pre>
</div>
<div class="panel">
  <h2>Global Hypergraph Hub Map</h2>
  <pre class="mermaid">{}</pre>
</div>"#,
        wiki.store.node_count(),
        wiki.store.edge_count(),
        escape_html(&c4),
        escape_html(&seq),
        escape_html(&diagram)
    );
    wrap_layout("Architecture Graph", &body)
}

fn render_lint_page_html(wiki: &AgentWiki, now: Timestamp) -> String {
    let report = wiki.lint(now, LintConfig::default());
    let body = format!(
        r#"<div class="panel">
  <h2>Structural Health &amp; 5-Check Lint</h2>
  <pre class="output">{}</pre>
</div>"#,
        escape_html(&report.to_markdown(&wiki.store))
    );
    wrap_layout("Structural Lint", &body)
}

fn render_log_page_html(wiki: &AgentWiki) -> String {
    let body = format!(
        r#"<div class="panel">
  <h2>Chronological Operation Log (log.md)</h2>
  <pre class="output">{}</pre>
</div>"#,
        escape_html(&wiki.store.render_log_md())
    );
    wrap_layout("Operation Log", &body)
}

fn wrap_layout(title: &str, body: &str) -> String {
    format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{} — agent_wiki_rs</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }}
  header {{ display:flex; align-items:center; justify-content:space-between; padding:14px 24px; border-bottom:1px solid var(--border); background:var(--card); }}
  header a {{ color:var(--fg); text-decoration:none; margin-left:16px; font-weight:500; }}
  header a:hover {{ color:var(--accent); }}
  main {{ max-width:1100px; margin:24px auto; padding:0 18px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:20px; }}
  .card, .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:18px; }}
  .card .k {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:0.06em; }}
  .card .v {{ font-size:26px; font-weight:700; margin-top:4px; }}
  .row {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }}
  input {{ flex:1; min-width:240px; padding:10px 12px; border-radius:8px; border:1px solid var(--border); background:var(--bg); color:var(--fg); font-size:14px; }}
  button {{ padding:10px 14px; border-radius:8px; border:1px solid var(--border); background:#21262d; color:var(--fg); cursor:pointer; font-weight:600; }}
  button.accent {{ background:#1f6feb; border-color:#388bfd; }}
  .output, pre.mermaid {{ background:#090d12; border:1px solid var(--border); border-radius:8px; padding:14px; overflow:auto; white-space:pre-wrap; font-size:13px; }}
  mark.cite-hit {{ background:#f2cc60; color:#0d1117; padding:1px 3px; border-radius:3px; font-weight:600; }}
  .list {{ display:flex; flex-direction:column; gap:8px; }}
  .item {{ display:block; padding:12px; border:1px solid var(--border); border-radius:8px; color:var(--fg); text-decoration:none; background:#0f141b; }}
  .item:hover {{ border-color:var(--accent); }}
  .digest {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; background:#21262d; border:1px solid var(--border); text-transform:uppercase; }}
  .pill.ok {{ color:var(--ok); border-color:var(--ok); }}
  .meta {{ display:flex; gap:14px; flex-wrap:wrap; color:var(--muted); font-size:13px; margin-bottom:14px; }}
  .muted {{ color:var(--muted); }}
  a {{ color:var(--accent); }}
</style>
</head>
<body>
<header>
  <div><strong>agent_wiki_rs</strong> <span class="muted">Hypergraph Wiki Viewer</span></div>
  <nav><a href="/">Dashboard</a><a href="/graph">Graph</a><a href="/lint">Lint</a><a href="/log">Log</a></nav>
</header>
<main>{body}</main>
<script type="module">
  import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
  mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});
</script>
</body>
</html>"#,
        escape_html(title)
    )
}

fn query_param(qs: &str, key: &str) -> Option<String> {
    for pair in qs.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == key {
            return Some(url_decode(v));
        }
    }
    None
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn escape_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, SourceTrust};

    #[test]
    fn pure_http_router_serves_html_and_json_apis() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp(1_000);
        let res = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::WikiPage,
                    "Submodular Packing",
                    "CELF packs L0/L1/L2 context without duplicates.",
                    now,
                )
                .with_trust(SourceTrust::CuratedWiki, 0.95)
                .with_source_loc("src/retrieval/packer.rs:1"),
            )
            .expect("retain");

        let home = handle_http_request(&mut wiki, "GET", "/", now);
        assert_eq!(home.status, 200);
        assert!(home.body.contains("Submodular Packing"));

        let node_page = handle_http_request(
            &mut wiki,
            "GET",
            &format!("/node/{}", res.node_id.raw()),
            now,
        );
        assert_eq!(node_page.status, 200);
        assert!(node_page.body.contains("src/retrieval/packer.rs:1"));

        let search = handle_http_request(&mut wiki, "GET", "/api/search?q=submodular+packing", now);
        assert_eq!(search.status, 200);
        assert!(search.body.contains("Submodular Packing"));

        let research = handle_http_request(&mut wiki, "GET", "/api/research?q=submodular", now);
        assert_eq!(research.status, 200);
        assert!(research.body.contains("flowchart TD"));

        let lint = handle_http_request(&mut wiki, "GET", "/api/lint", now);
        assert_eq!(lint.status, 200);
        assert!(lint.body.contains("health_score"));

        let tune = handle_http_request(&mut wiki, "GET", "/api/auto-tune", now);
        assert_eq!(tune.status, 200);
        assert!(tune.body.contains("recommended_relevance_budget_q"));

        let cov = handle_http_request(&mut wiki, "GET", "/api/covariates?q=submodular", now);
        assert_eq!(cov.status, 200);
        assert!(cov.body.contains("covariates"));

        let gen_resp = handle_http_request(&mut wiki, "GET", "/api/generate-eval?count=4", now);
        assert_eq!(gen_resp.status, 200);
        assert!(gen_resp.body.contains("total_cases"));

        let crit = handle_http_request(
            &mut wiki,
            "GET",
            &format!(
                "/api/critic?text=CELF+packs+context+without+duplicates&cited=N{}",
                res.node_id.raw()
            ),
            now,
        );
        assert_eq!(crit.status, 200);
        assert!(crit.body.contains("grounded"));

        let logic = handle_http_request(&mut wiki, "GET", "/api/logic-query?q=submodular", now);
        assert_eq!(logic.status, 200);
        assert!(logic.body.contains("matched_nodes"));

        let leann = handle_http_request(
            &mut wiki,
            "GET",
            "/api/leann?q=submodular&filter=ext==rs",
            now,
        );
        assert_eq!(leann.status, 200);
        assert!(leann.body.contains("storage_reduction_ratio"));
        assert!(leann.body.contains("Submodular Packing"));
    }
}
