//! Zero-Dependency Pure-`std` Wiki **Language Server Protocol (LSP 3.17)** Server
//! (`iwe-org/iwe` `iwes`-inspired, `#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Brings live hypergraph intelligence directly into VS Code, Neovim, Helix, and Zed over
//! standard `Content-Length` JSON-RPC 2.0 stdio framing:
//! - `textDocument/definition`: jump from `[[wikilink]]`, `[title](target.md)`, or code symbol
//!   to its exact grounded `file:line` location.
//! - `textDocument/references`: instant workspace backlinks & callers across the hypergraph.
//! - `textDocument/hover`: live Subjective-Logic belief, `OKF` v0.3 trust tier & staleness,
//!   `Signet` certification status, `NodeSet` memberships, and `L1` digest.
//! - `textDocument/completion`: real-time `[[wikilink]]` & symbol autocompletion.
//! - `workspace/symbol`: fuzzy search across all active wiki pages, skills, and code symbols.
//! - `textDocument/codeAction`: structural `IWE` `extract` section & `inline` link refactorings.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Result, WikiError};
use crate::graph::{HypergraphStore, is_node_set_anchor, node_sets_of};
use crate::io::json::JsonValue;
use crate::io::okf::{derive_okf_trust_tier, okf_freshness_factor};
use crate::model::{Node, NodeStatus, Timestamp};

/// Hard maximum LSP message body size (`16 MiB`) preventing `Content-Length` OOM `DoS`.
pub const MAX_LSP_CONTENT_LENGTH: usize = 16 * 1024 * 1024;
/// Hard maximum header count per LSP frame.
pub const MAX_LSP_HEADERS: usize = 64;
/// Hard maximum byte length of a single LSP header line (`8 KiB`).
pub const MAX_LSP_HEADER_LINE_BYTES: usize = 8 * 1024;

/// Stateful in-memory LSP 3.17 protocol session (also directly callable in deterministic tests!).
#[derive(Debug, Clone)]
pub struct LspSession {
    /// Workspace root directory used to construct `file://` URIs.
    pub workspace_root: PathBuf,
    /// Currently open editor documents (`uri -> full text`).
    pub open_docs: BTreeMap<String, String>,
    /// Set to `true` after `shutdown` is received.
    pub shutdown_requested: bool,
}

impl LspSession {
    /// Creates a new LSP session rooted at `workspace_root`.
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            open_docs: BTreeMap::new(),
            shutdown_requested: false,
        }
    }

    /// Processes a single JSON-RPC 2.0 LSP message and returns an optional response payload.
    pub fn handle_message(
        &mut self,
        store: &HypergraphStore,
        msg: &JsonValue,
        now: Timestamp,
    ) -> Option<JsonValue> {
        let method = msg.field("method").and_then(JsonValue::as_str)?;
        let id = msg.field("id").cloned();
        let params = msg.field("params");

        match method {
            "initialize" => {
                if let Some(root_uri) = params
                    .and_then(|p| p.field("rootUri"))
                    .and_then(JsonValue::as_str)
                    && let Some(p) = uri_to_path(root_uri)
                {
                    self.workspace_root = p;
                }
                let result = JsonValue::object(vec![
                    (
                        "capabilities",
                        JsonValue::object(vec![
                            ("textDocumentSync", JsonValue::Number(1.0)),
                            ("definitionProvider", JsonValue::Bool(true)),
                            ("referencesProvider", JsonValue::Bool(true)),
                            ("hoverProvider", JsonValue::Bool(true)),
                            ("workspaceSymbolProvider", JsonValue::Bool(true)),
                            ("codeActionProvider", JsonValue::Bool(true)),
                            (
                                "completionProvider",
                                JsonValue::object(vec![(
                                    "triggerCharacters",
                                    JsonValue::Array(vec![
                                        JsonValue::String("[".to_string()),
                                        JsonValue::String("(".to_string()),
                                    ]),
                                )]),
                            ),
                        ]),
                    ),
                    (
                        "serverInfo",
                        JsonValue::object(vec![
                            ("name", JsonValue::String("agent-wiki-lsp".to_string())),
                            (
                                "version",
                                JsonValue::String(env!("CARGO_PKG_VERSION").to_string()),
                            ),
                        ]),
                    ),
                ]);
                id.map(|i| lsp_result(i, result))
            }
            "initialized" | "exit" => None,
            "shutdown" => {
                self.shutdown_requested = true;
                id.map(|i| lsp_result(i, JsonValue::Null))
            }
            "textDocument/didOpen" => {
                if let Some(td) = params.and_then(|p| p.field("textDocument"))
                    && let (Some(uri), Some(text)) = (
                        td.field("uri").and_then(JsonValue::as_str),
                        td.field("text").and_then(JsonValue::as_str),
                    )
                {
                    self.open_docs.insert(uri.to_string(), text.to_string());
                }
                None
            }
            "textDocument/didChange" => {
                if let Some(uri) = params
                    .and_then(|p| p.field("textDocument"))
                    .and_then(|td| td.field("uri"))
                    .and_then(JsonValue::as_str)
                    && let Some(changes) = params
                        .and_then(|p| p.field("contentChanges"))
                        .and_then(JsonValue::as_array)
                    && let Some(last) = changes.last()
                    && let Some(text) = last.field("text").and_then(JsonValue::as_str)
                {
                    self.open_docs.insert(uri.to_string(), text.to_string());
                }
                None
            }
            "textDocument/didClose" => {
                if let Some(uri) = params
                    .and_then(|p| p.field("textDocument"))
                    .and_then(|td| td.field("uri"))
                    .and_then(JsonValue::as_str)
                {
                    self.open_docs.remove(uri);
                }
                None
            }
            "textDocument/definition" => {
                let res = self
                    .extract_cursor_token(params)
                    .and_then(|tok| resolve_node_by_target(store, &tok))
                    .map_or(JsonValue::Null, |node| {
                        node_to_lsp_location(&self.workspace_root, node)
                    });
                id.map(|i| lsp_result(i, res))
            }
            "textDocument/references" => {
                let locs = self
                    .extract_cursor_token(params)
                    .and_then(|tok| resolve_node_by_target(store, &tok))
                    .map_or_else(Vec::new, |target| {
                        collect_reference_locations(&self.workspace_root, store, target)
                    });
                id.map(|i| lsp_result(i, JsonValue::Array(locs)))
            }
            "textDocument/hover" => {
                let res = self
                    .extract_cursor_token(params)
                    .and_then(|tok| resolve_node_by_target(store, &tok))
                    .map_or(JsonValue::Null, |node| {
                        render_hover_payload(store, node, now)
                    });
                id.map(|i| lsp_result(i, res))
            }
            "textDocument/completion" => {
                let prefix = self.extract_cursor_token(params).unwrap_or_default();
                let items = build_completion_items(store, &prefix, 30);
                id.map(|i| lsp_result(i, JsonValue::Array(items)))
            }
            "workspace/symbol" => {
                let q = params
                    .and_then(|p| p.field("query"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let syms = search_workspace_symbols(&self.workspace_root, store, q, 40);
                id.map(|i| lsp_result(i, JsonValue::Array(syms)))
            }
            "textDocument/codeAction" => {
                let actions = self.build_code_actions(params);
                id.map(|i| lsp_result(i, JsonValue::Array(actions)))
            }
            _ => id.map(|i| lsp_error(i, -32601, "method not found")),
        }
    }

    fn extract_cursor_token(&self, params: Option<&JsonValue>) -> Option<String> {
        let p = params?;
        let uri = p.field("textDocument")?.field("uri")?.as_str()?;
        let pos = p.field("position")?;
        let line_idx = pos.field("line")?.as_u64()? as usize;
        let char_idx = pos.field("character")?.as_u64()? as usize;
        let text = self.open_docs.get(uri)?;
        let line = text.lines().nth(line_idx)?;
        extract_target_at_column(line, char_idx)
    }

    fn build_code_actions(&self, params: Option<&JsonValue>) -> Vec<JsonValue> {
        let Some(p) = params else {
            return Vec::new();
        };
        let Some(uri) = p
            .field("textDocument")
            .and_then(|t| t.field("uri"))
            .and_then(JsonValue::as_str)
        else {
            return Vec::new();
        };
        let line_idx = p
            .field("range")
            .and_then(|r| r.field("start"))
            .and_then(|s| s.field("line"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as usize;
        let Some(text) = self.open_docs.get(uri) else {
            return Vec::new();
        };
        let Some(line) = text.lines().nth(line_idx) else {
            return Vec::new();
        };
        let mut actions = Vec::new();
        let trimmed = line.trim();
        if trimmed.starts_with("## ") || trimmed.starts_with("### ") {
            let heading = trimmed.trim_start_matches('#').trim();
            actions.push(JsonValue::object(vec![
                (
                    "title",
                    JsonValue::String(format!("IWE: Extract section '{heading}' to new file")),
                ),
                ("kind", JsonValue::String("refactor.extract".to_string())),
            ]));
        }
        if let Some(lp) = trimmed.find("](")
            && let Some(rp) = trimmed[lp + 2..].find(')')
        {
            let target = &trimmed[lp + 2..lp + 2 + rp];
            if Path::new(target)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
            {
                actions.push(JsonValue::object(vec![
                    (
                        "title",
                        JsonValue::String(format!("IWE: Inline '{target}' into current document")),
                    ),
                    ("kind", JsonValue::String("refactor.inline".to_string())),
                ]));
            }
        }
        actions
    }
}

/// Runs the blocking `Content-Length` framed JSON-RPC 2.0 LSP 3.17 server on `stdin`/`stdout`.
pub fn run_lsp_stdio(store: &HypergraphStore, workspace_root: impl Into<PathBuf>) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let mut session = LspSession::new(workspace_root);

    while let Some(raw) = read_lsp_message(&mut reader)? {
        let Ok(msg) = JsonValue::parse(&raw) else {
            continue;
        };
        let now = Timestamp(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        );
        if msg.field("method").and_then(JsonValue::as_str) == Some("exit") {
            break;
        }
        if let Some(resp) = session.handle_message(store, &msg, now) {
            write_lsp_message(&mut writer, &resp)?;
        }
    }
    Ok(())
}

/// Reads a single `Content-Length`-framed LSP JSON-RPC payload from `reader` with strict
/// `DoS` bounds ([`MAX_LSP_CONTENT_LENGTH`], [`MAX_LSP_HEADERS`], [`MAX_LSP_HEADER_LINE_BYTES`]).
pub fn read_lsp_message<R: BufRead>(reader: &mut R) -> Result<Option<String>> {
    let mut content_length: Option<usize> = None;
    let mut header_count = 0_usize;
    let mut header = String::new();
    loop {
        header.clear();
        let n = reader
            .by_ref()
            .take((MAX_LSP_HEADER_LINE_BYTES + 1) as u64)
            .read_line(&mut header)?;
        if n == 0 {
            return Ok(None);
        }
        if n > MAX_LSP_HEADER_LINE_BYTES {
            return Err(WikiError::InvalidInput(format!(
                "LSP header line exceeds {MAX_LSP_HEADER_LINE_BYTES} byte limit"
            )));
        }
        let trimmed = header.trim();
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_LSP_HEADERS {
            return Err(WikiError::InvalidInput(format!(
                "LSP header count exceeds {MAX_LSP_HEADERS} limit"
            )));
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.trim().eq_ignore_ascii_case("Content-Length")
        {
            let len = v.trim().parse::<usize>().map_err(|_| {
                WikiError::InvalidInput("invalid LSP Content-Length header".to_string())
            })?;
            if len > MAX_LSP_CONTENT_LENGTH {
                return Err(WikiError::InvalidInput(format!(
                    "LSP Content-Length {len} exceeds {MAX_LSP_CONTENT_LENGTH} byte limit"
                )));
            }
            content_length = Some(len);
        }
    }
    let Some(len) = content_length else {
        return Ok(None);
    };
    let mut buf = vec![0_u8; len];
    reader.read_exact(&mut buf)?;
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

/// Writes a single `Content-Length`-framed LSP JSON-RPC response payload to `writer`.
pub fn write_lsp_message<W: Write>(writer: &mut W, payload: &JsonValue) -> Result<()> {
    let body = payload.to_json_string();
    write!(writer, "Content-Length: {}\r\n\r\n{body}", body.len())?;
    writer.flush()?;
    Ok(())
}

fn resolve_node_by_target<'a>(store: &'a HypergraphStore, raw: &str) -> Option<&'a Node> {
    let q = raw.trim().trim_start_matches("./");
    if q.is_empty() {
        return None;
    }
    let q_low = q.to_ascii_lowercase();
    let q_stem = Path::new(&q_low)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&q_low);

    // 1. Exact title or source_loc match.
    for node in store.nodes() {
        if node.status != NodeStatus::Active || is_node_set_anchor(node) {
            continue;
        }
        if node.title.eq_ignore_ascii_case(q) {
            return Some(node);
        }
        if let Some(ref loc) = node.source_loc {
            let file_part = loc.split(':').next().unwrap_or(loc);
            if file_part.eq_ignore_ascii_case(q) || file_part.ends_with(&format!("/{q}")) {
                return Some(node);
            }
        }
    }
    // 2. Stem or substring fallback.
    store.nodes().find(|n| {
        n.status == NodeStatus::Active
            && !is_node_set_anchor(n)
            && (n.title.to_ascii_lowercase() == q_stem
                || n.title.to_ascii_lowercase().contains(&q_low))
    })
}

fn collect_reference_locations(
    workspace_root: &Path,
    store: &HypergraphStore,
    target: &Node,
) -> Vec<JsonValue> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for &eid in store.incident_edges(target.id) {
        if let Some(edge) = store.edge(eid)
            && edge.temporal.valid_to.is_none()
        {
            for p in &edge.participants {
                if p.node != target.id
                    && seen.insert(p.node)
                    && let Some(nb) = store.node(p.node)
                    && nb.status == NodeStatus::Active
                    && !is_node_set_anchor(nb)
                {
                    out.push(node_to_lsp_location(workspace_root, nb));
                }
            }
        }
    }
    let needle = format!("[[{}]]", target.title.to_ascii_lowercase());
    for node in store.nodes() {
        if node.id != target.id
            && node.status == NodeStatus::Active
            && !is_node_set_anchor(node)
            && node.content.full.to_ascii_lowercase().contains(&needle)
            && seen.insert(node.id)
        {
            out.push(node_to_lsp_location(workspace_root, node));
        }
    }
    out
}

fn render_hover_payload(store: &HypergraphStore, node: &Node, now: Timestamp) -> JsonValue {
    let belief = node.opinion.projected_probability();
    let okf_tier = derive_okf_trust_tier(node);
    let (is_stale, fresh) = okf_freshness_factor(node, now);
    let sets = node_sets_of(store, node.id);
    let signet_state = store
        .governance()
        .publications
        .values()
        .flatten()
        .find(|e| e.node_id == node.id)
        .map_or("uncertified", |e| e.state.as_str());

    let mut md = format!(
        "**{}** (`{}` · `{}` · `{}`)\n\n",
        node.title,
        node.id,
        node.kind.as_str(),
        node.memory_tier.as_str()
    );
    let stale_tag = if is_stale { ", stale" } else { "" };
    let _ = writeln!(
        md,
        "- **Belief:** `{belief:.2}` | **OKF Trust:** `{}` (freshness `{fresh:.2}`{stale_tag}) | **Signet:** `{signet_state}`",
        okf_tier.as_str()
    );
    if !sets.is_empty() {
        let _ = writeln!(md, "- **NodeSets:** `{}`", sets.join("`, `"));
    }
    let _ = write!(md, "\n{}", node.content.digest);

    JsonValue::object(vec![(
        "contents",
        JsonValue::object(vec![
            ("kind", JsonValue::String("markdown".to_string())),
            ("value", JsonValue::String(md)),
        ]),
    )])
}

fn build_completion_items(store: &HypergraphStore, prefix: &str, limit: usize) -> Vec<JsonValue> {
    let pref = prefix.trim().to_ascii_lowercase();
    let mut items = Vec::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active || is_node_set_anchor(node) {
            continue;
        }
        if !pref.is_empty() && !node.title.to_ascii_lowercase().contains(&pref) {
            continue;
        }
        items.push(JsonValue::object(vec![
            ("label", JsonValue::String(node.title.clone())),
            ("kind", JsonValue::Number(18.0)), // Reference
            (
                "detail",
                JsonValue::String(format!(
                    "{} · belief={:.2}",
                    node.kind.as_str(),
                    node.opinion.projected_probability()
                )),
            ),
            (
                "documentation",
                JsonValue::String(node.content.digest.clone()),
            ),
        ]));
        if items.len() >= limit {
            break;
        }
    }
    items
}

fn search_workspace_symbols(
    workspace_root: &Path,
    store: &HypergraphStore,
    query: &str,
    limit: usize,
) -> Vec<JsonValue> {
    let q = query.trim().to_ascii_lowercase();
    let mut out = Vec::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active || is_node_set_anchor(node) {
            continue;
        }
        if !q.is_empty()
            && !node.title.to_ascii_lowercase().contains(&q)
            && !node.content.digest.to_ascii_lowercase().contains(&q)
        {
            continue;
        }
        out.push(JsonValue::object(vec![
            ("name", JsonValue::String(node.title.clone())),
            ("kind", JsonValue::Number(12.0)), // Function/Symbol
            ("location", node_to_lsp_location(workspace_root, node)),
        ]));
        if out.len() >= limit {
            break;
        }
    }
    out
}

fn node_to_lsp_location(workspace_root: &Path, node: &Node) -> JsonValue {
    let (path, line_zero) = if let Some(ref loc) = node.source_loc {
        if let Some((f, l)) = loc.rsplit_once(':')
            && let Ok(ln) = l.parse::<u64>()
        {
            (workspace_root.join(f), ln.saturating_sub(1))
        } else {
            (workspace_root.join(loc), 0)
        }
    } else {
        (workspace_root.join(format!("{}.md", node.id)), 0)
    };
    let uri = format!("file://{}", path.to_string_lossy().replace('\\', "/"));
    JsonValue::object(vec![
        ("uri", JsonValue::String(uri)),
        (
            "range",
            JsonValue::object(vec![
                (
                    "start",
                    JsonValue::object(vec![
                        ("line", JsonValue::Number(line_zero as f64)),
                        ("character", JsonValue::Number(0.0)),
                    ]),
                ),
                (
                    "end",
                    JsonValue::object(vec![
                        ("line", JsonValue::Number(line_zero as f64)),
                        ("character", JsonValue::Number(0.0)),
                    ]),
                ),
            ]),
        ),
    ])
}

fn extract_target_at_column(line: &str, col: usize) -> Option<String> {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let byte_pos = chars.get(col).map_or(line.len(), |&(b, _)| b);

    // 1. Inside `[[wikilink]]`?
    let mut scan = 0_usize;
    while let Some(rel_open) = line[scan..].find("[[") {
        let open = scan + rel_open;
        if let Some(rel_close) = line[open + 2..].find("]]") {
            let close = open + 2 + rel_close;
            if byte_pos >= open && byte_pos <= close + 2 {
                let inner = line[open + 2..close].split('|').next().unwrap_or("").trim();
                if !inner.is_empty() {
                    return Some(inner.to_string());
                }
            }
            scan = close + 2;
        } else {
            // Unclosed `[[prefix` during live completion!
            if byte_pos >= open {
                return Some(line[open + 2..byte_pos].trim().to_string());
            }
            break;
        }
    }

    // 2. Inside `[label](target)`?
    scan = 0;
    while let Some(rel_open) = line[scan..].find('[') {
        let open = scan + rel_open;
        if let Some(rel_mid) = line[open + 1..].find("](") {
            let mid = open + 1 + rel_mid;
            if let Some(rel_close) = line[mid + 2..].find(')') {
                let close = mid + 2 + rel_close;
                if byte_pos >= open && byte_pos <= close + 1 {
                    let target = line[mid + 2..close].trim();
                    if !target.is_empty() {
                        return Some(target.to_string());
                    }
                }
                scan = close + 1;
                continue;
            }
        }
        scan = open + 1;
    }

    // 3. Plain identifier / symbol under cursor.
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.';
    let mut start = byte_pos;
    for &(b, c) in chars.iter().rev() {
        if b < byte_pos {
            if is_word(c) {
                start = b;
            } else {
                break;
            }
        }
    }
    let mut end = byte_pos;
    for &(b, c) in &chars {
        if b >= byte_pos {
            if is_word(c) {
                end = b + c.len_utf8();
            } else {
                break;
            }
        }
    }
    let tok = line[start..end].trim();
    (!tok.is_empty()).then_some(tok.to_string())
}

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    uri.strip_prefix("file://").map(PathBuf::from)
}

fn lsp_result(id: JsonValue, result: JsonValue) -> JsonValue {
    JsonValue::object(vec![
        ("jsonrpc", JsonValue::String("2.0".to_string())),
        ("id", id),
        ("result", result),
    ])
}

fn lsp_error(id: JsonValue, code: i64, msg: &str) -> JsonValue {
    JsonValue::object(vec![
        ("jsonrpc", JsonValue::String("2.0".to_string())),
        ("id", id),
        (
            "error",
            JsonValue::object(vec![
                ("code", JsonValue::Number(code as f64)),
                ("message", JsonValue::String(msg.to_string())),
            ]),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BiTemporal, EdgeKind, NodeDraft, NodeKind, Opinion, Participant, ParticipantRole,
        SourceTrust,
    };

    #[test]
    fn lsp_server_handles_initialize_definition_references_hover_completion_and_code_actions() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(1_860_000_000);
        let wal = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::WikiPage,
                "WAL Durability",
                "CRC & FNV-1a checksums protect tail writes.",
                now,
            )
            .with_source_loc("docs/wal.md:12")
            .with_trust(SourceTrust::HumanSpec, 0.96),
        );
        let caller = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::WikiPage,
                "Storage Architecture",
                "See [[WAL Durability]] for crash recovery.",
                now,
            )
            .with_source_loc("docs/arch.md:4"),
        );
        let _ = store.add_hyperedge(
            EdgeKind::WikiLink,
            "ref",
            vec![
                Participant::new(caller, ParticipantRole::Subject),
                Participant::new(wal, ParticipantRole::Object),
            ],
            1.0,
            Opinion::from_source(SourceTrust::HumanSpec, 0.9),
            BiTemporal::new(now, now),
        );

        let mut sess = LspSession::new("/workspace");
        let init_resp = sess
            .handle_message(
                &store,
                &JsonValue::parse(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"rootUri":"file:///workspace"}}"#).expect("p"),
                now,
            )
            .expect("init");
        assert!(init_resp.to_json_string().contains("definitionProvider"));

        let open_msg = JsonValue::parse(
            r##"{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///workspace/docs/arch.md","text":"# Arch\nSee [[WAL Durability]] for crash recovery.\n## Section\n[WAL](wal.md)"}}}"##,
        )
        .expect("open");
        assert!(sess.handle_message(&store, &open_msg, now).is_none());

        // Definition jump!
        let def_resp = sess
            .handle_message(
                &store,
                &JsonValue::parse(r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///workspace/docs/arch.md"},"position":{"line":1,"character":10}}}"#).expect("def"),
                now,
            )
            .expect("def resp");
        let def_s = def_resp.to_json_string();
        assert!(def_s.contains("docs/wal.md"));
        assert!(def_s.contains("\"line\":11")); // 12 -> 0-indexed 11!

        // Backlinks / references!
        let ref_resp = sess
            .handle_message(
                &store,
                &JsonValue::parse(r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/references","params":{"textDocument":{"uri":"file:///workspace/docs/arch.md"},"position":{"line":1,"character":10}}}"#).expect("ref"),
                now,
            )
            .expect("ref resp");
        assert!(ref_resp.to_json_string().contains("docs/arch.md"));

        // Hover with belief & OKF trust!
        let hov_resp = sess
            .handle_message(
                &store,
                &JsonValue::parse(r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///workspace/docs/arch.md"},"position":{"line":1,"character":10}}}"#).expect("hov"),
                now,
            )
            .expect("hov resp");
        let hov_s = hov_resp.to_json_string();
        assert!(hov_s.contains("WAL Durability"));
        assert!(hov_s.contains("human_reviewed"));

        // Completion & codeAction!
        let comp_resp = sess
            .handle_message(
                &store,
                &JsonValue::parse(r#"{"jsonrpc":"2.0","id":5,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///workspace/docs/arch.md"},"position":{"line":1,"character":10}}}"#).expect("comp"),
                now,
            )
            .expect("comp resp");
        assert!(comp_resp.to_json_string().contains("WAL Durability"));

        let act_resp = sess
            .handle_message(
                &store,
                &JsonValue::parse(r#"{"jsonrpc":"2.0","id":6,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"file:///workspace/docs/arch.md"},"range":{"start":{"line":2,"character":0},"end":{"line":2,"character":5}}}}"#).expect("act"),
                now,
            )
            .expect("act resp");
        assert!(act_resp.to_json_string().contains("refactor.extract"));

        // Content-Length framing round-trip!
        let mut wire = Vec::new();
        write_lsp_message(&mut wire, &def_resp).expect("write");
        let mut cursor = std::io::Cursor::new(wire);
        let decoded = read_lsp_message(&mut cursor).expect("read").expect("msg");
        assert!(decoded.contains("docs/wal.md"));

        // Oversized Content-Length must be rejected BEFORE allocation!
        let oom_attack = b"Content-Length: 999999999999\r\n\r\n{}";
        let mut bad_cur = std::io::Cursor::new(oom_attack.as_slice());
        assert!(read_lsp_message(&mut bad_cur).is_err());
    }
}
