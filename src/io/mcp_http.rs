//! Pure-`std` MCP 2025–2026 **Streamable HTTP** Transport (`/mcp` POST + SSE `text/event-stream`
//! + `Mcp-Session-Id` + `DELETE /mcp`, `#![forbid(unsafe_code)]`, zero external crates).
//!
//! Enables remote/shared multi-agent harnesses (Claude Code, Codex CLI, `OpenCode`, custom swarms)
//! to share one live warm [`AgentWiki`] MCP server over loopback HTTP with:
//! - Spec-compliant `POST /mcp` JSON-RPC 2.0 handling (`initialize`, `tools/*`, `resources/*`),
//! - Dual response framing: `application/json` by default, or `text/event-stream` SSE (`event: message\ndata: ...\n\n`)
//!   when the client sends `Accept: text/event-stream`,
//! - Stateful `Mcp-Session-Id` creation on `initialize`, validation on follow-ups, and clean
//!   `DELETE /mcp` session teardown,
//! - Strict loopback `Host` + `Origin` DNS-rebinding/CSRF protection and optional Bearer auth.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::AgentWiki;
use crate::error::{Result, WikiError};
use crate::io::crypto_log::{hash_to_hex, sha256};
use crate::io::json::JsonValue;
use crate::io::mcp::{McpRuntimeState, McpToolProfile, handle_mcp_jsonrpc};
use crate::io::web::{constant_time_eq, is_allowed_local_host};

/// Maximum Streamable HTTP request body size (`4 MiB`).
pub const MAX_MCP_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Maximum HTTP header count accepted on `/mcp`.
pub const MAX_MCP_HTTP_HEADERS: usize = 64;

/// Configuration for [`start_mcp_streamable_http`].
#[derive(Debug, Clone)]
pub struct McpHttpConfig {
    /// Loopback bind address (e.g. `127.0.0.1:0` or `127.0.0.1:7879`).
    pub bind_addr: SocketAddr,
    /// Exposed MCP tool profile (`Core`, `Dev`, or `Full`).
    pub profile: McpToolProfile,
    /// Optional snapshot path persisted by mutating MCP tools.
    pub snapshot_path: Option<PathBuf>,
    /// Optional Bearer token required via `Authorization: Bearer <token>`.
    pub bearer_token: Option<String>,
}

impl Default for McpHttpConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 7879)),
            profile: McpToolProfile::Core,
            snapshot_path: None,
            bearer_token: None,
        }
    }
}

/// Handle to a running background Streamable HTTP MCP server.
#[derive(Debug)]
pub struct McpHttpHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl McpHttpHandle {
    /// Returns the actual bound loopback [`SocketAddr`].
    #[must_use]
    pub const fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns the canonical Streamable HTTP endpoint URL (`http://127.0.0.1:<port>/mcp`).
    #[must_use]
    pub fn endpoint_url(&self) -> String {
        format!("http://{}/mcp", self.addr)
    }

    /// Shuts down the server cleanly and joins its listener thread.
    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for McpHttpHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

struct McpHttpServerState {
    wiki: AgentWiki,
    runtime: McpRuntimeState,
    profile: McpToolProfile,
    snapshot_path: Option<PathBuf>,
    bearer_token: Option<String>,
    active_sessions: BTreeSet<String>,
    session_counter: AtomicU64,
}

/// Starts a pure-`std` MCP Streamable HTTP server on a background thread.
pub fn start_mcp_streamable_http(wiki: AgentWiki, cfg: McpHttpConfig) -> Result<McpHttpHandle> {
    if !cfg.bind_addr.ip().is_loopback() {
        return Err(WikiError::InvalidInput(format!(
            "refusing non-loopback MCP Streamable HTTP bind '{}'",
            cfg.bind_addr
        )));
    }
    let listener = TcpListener::bind(cfg.bind_addr)?;
    let addr = listener.local_addr()?;

    let state = Arc::new(Mutex::new(McpHttpServerState {
        wiki,
        runtime: McpRuntimeState::default(),
        profile: cfg.profile,
        snapshot_path: cfg.snapshot_path,
        bearer_token: cfg.bearer_token,
        active_sessions: BTreeSet::new(),
        session_counter: AtomicU64::new(1),
    }));
    let shutdown = Arc::new(AtomicBool::new(false));
    let st = Arc::clone(&state);
    let sd = Arc::clone(&shutdown);

    let join = thread::spawn(move || {
        while !sd.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((stream, _)) => {
                    if sd.load(Ordering::SeqCst) {
                        break;
                    }
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    handle_http_conn(stream, &st);
                }
                Err(_) => break,
            }
        }
    });

    Ok(McpHttpHandle {
        addr,
        shutdown,
        join: Some(join),
    })
}

/// Runs the MCP Streamable HTTP server in the foreground until process termination.
pub fn serve_mcp_streamable_http_blocking(wiki: AgentWiki, cfg: McpHttpConfig) -> Result<()> {
    let handle = start_mcp_streamable_http(wiki, cfg)?;
    eprintln!(
        "agent-wiki MCP Streamable HTTP listening at {}",
        handle.endpoint_url()
    );
    loop {
        thread::sleep(Duration::from_secs(60));
    }
}

fn handle_http_conn(mut stream: TcpStream, state: &Arc<Mutex<McpHttpServerState>>) {
    let mut reader = BufReader::new(&stream);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut headers: Vec<(String, String)> = Vec::new();
    let mut content_length = 0_usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if headers.len() >= MAX_MCP_HTTP_HEADERS {
            write_http_reply(
                &mut stream,
                431,
                "application/json",
                None,
                r#"{"error":"too many headers"}"#,
            );
            return;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim().to_string();
            if kl == "content-length" {
                content_length = vt.parse::<usize>().unwrap_or(0);
            }
            headers.push((kl, vt));
        }
    }

    let header_val = |name: &str| -> Option<&str> {
        headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    };

    // Strict loopback Host + Origin DNS-rebinding / CSRF protection (per MCP Streamable HTTP spec).
    if let Some(host) = header_val("host")
        && !is_allowed_local_host(host)
    {
        write_http_reply(
            &mut stream,
            403,
            "application/json",
            None,
            r#"{"error":"forbidden host"}"#,
        );
        return;
    }
    if let Some(origin) = header_val("origin") {
        let stripped = origin
            .strip_prefix("http://")
            .or_else(|| origin.strip_prefix("https://"))
            .unwrap_or(origin);
        let origin_host = stripped.split('/').next().unwrap_or("");
        if !is_allowed_local_host(origin_host) {
            write_http_reply(
                &mut stream,
                403,
                "application/json",
                None,
                r#"{"error":"forbidden origin"}"#,
            );
            return;
        }
    }

    if content_length > MAX_MCP_HTTP_BODY_BYTES {
        write_http_reply(
            &mut stream,
            413,
            "application/json",
            None,
            r#"{"error":"payload too large"}"#,
        );
        return;
    }

    let mut body = vec![0_u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        write_http_reply(
            &mut stream,
            400,
            "application/json",
            None,
            r#"{"error":"incomplete body"}"#,
        );
        return;
    }
    drop(reader);

    if path == "/health" && method == "GET" {
        write_http_reply(
            &mut stream,
            200,
            "application/json",
            None,
            r#"{"status":"ok"}"#,
        );
        return;
    }
    if path != "/mcp" {
        write_http_reply(
            &mut stream,
            404,
            "application/json",
            None,
            r#"{"error":"not found"}"#,
        );
        return;
    }

    let Ok(mut st) = state.lock() else {
        write_http_reply(
            &mut stream,
            500,
            "application/json",
            None,
            r#"{"error":"lock poisoned"}"#,
        );
        return;
    };

    if let Some(ref expected_tok) = st.bearer_token {
        let got = header_val("authorization")
            .and_then(|v| v.strip_prefix("Bearer "))
            .unwrap_or("");
        if !constant_time_eq(expected_tok.as_bytes(), got.as_bytes()) {
            write_http_reply(
                &mut stream,
                401,
                "application/json",
                None,
                r#"{"error":"unauthorized"}"#,
            );
            return;
        }
    }

    match method {
        "DELETE" => {
            if let Some(sid) = header_val("mcp-session-id")
                && st.active_sessions.remove(sid)
            {
                write_http_reply(
                    &mut stream,
                    200,
                    "application/json",
                    None,
                    r#"{"closed":true}"#,
                );
            } else {
                write_http_reply(
                    &mut stream,
                    404,
                    "application/json",
                    None,
                    r#"{"error":"unknown session"}"#,
                );
            }
        }
        "POST" => {
            let raw = String::from_utf8_lossy(&body);
            let Ok(req) = JsonValue::parse(raw.trim()) else {
                write_http_reply(
                    &mut stream,
                    400,
                    "application/json",
                    None,
                    r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"parse error"}}"#,
                );
                return;
            };
            let rpc_method = req
                .field("method")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let session_id = if rpc_method == "initialize" {
                let seq = st.session_counter.fetch_add(1, Ordering::Relaxed);
                let ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos());
                let digest =
                    sha256(format!("mcp-sess:{}:{seq}:{ts}", std::process::id()).as_bytes());
                let sid = hash_to_hex(&digest)[..24].to_string();
                st.active_sessions.insert(sid.clone());
                Some(sid)
            } else if let Some(sid) = header_val("mcp-session-id") {
                if !st.active_sessions.contains(sid) {
                    write_http_reply(
                        &mut stream,
                        404,
                        "application/json",
                        None,
                        r#"{"error":"expired or unknown Mcp-Session-Id"}"#,
                    );
                    return;
                }
                Some(sid.to_string())
            } else {
                None
            };

            let profile = st.profile;
            let snap_opt = st.snapshot_path.clone();
            let McpHttpServerState {
                ref mut wiki,
                ref mut runtime,
                ..
            } = *st;
            let reply_opt = handle_mcp_jsonrpc(
                &mut wiki.store,
                &mut wiki.engine,
                &mut wiki.sync_manifest,
                runtime,
                snap_opt.as_deref(),
                profile,
                &req,
            );
            let Some(reply) = reply_opt else {
                write_http_reply(
                    &mut stream,
                    202,
                    "application/json",
                    session_id.as_deref(),
                    "",
                );
                return;
            };

            let wants_sse = header_val("accept")
                .is_some_and(|a| a.to_ascii_lowercase().contains("text/event-stream"));
            let json_str = reply.to_json_string();
            if wants_sse {
                let sse_payload = format!("event: message\ndata: {json_str}\n\n");
                write_http_reply(
                    &mut stream,
                    200,
                    "text/event-stream",
                    session_id.as_deref(),
                    &sse_payload,
                );
            } else {
                write_http_reply(
                    &mut stream,
                    200,
                    "application/json",
                    session_id.as_deref(),
                    &json_str,
                );
            }
        }
        _ => {
            write_http_reply(
                &mut stream,
                405,
                "application/json",
                None,
                r#"{"error":"method not allowed"}"#,
            );
        }
    }
}

fn write_http_reply(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    session_id: Option<&str>,
    body: &str,
) {
    let reason = match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    if let Some(sid) = session_id {
        let _ = write!(head, "Mcp-Session-Id: {sid}\r\n");
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, NodeKind, Timestamp};

    fn raw_http_call(addr: SocketAddr, request: &str) -> String {
        let mut s = TcpStream::connect(addr).expect("connect");
        s.write_all(request.as_bytes()).expect("write");
        s.flush().expect("flush");
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn streamable_http_handles_sessions_sse_resources_wiki_pipe_and_origin_guard() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp::new(1_000);
        let _ = wiki.retain(NodeDraft::new(
            NodeKind::Fact,
            "Streamable MCP Spec",
            "MCP Streamable HTTP uses POST /mcp with Mcp-Session-Id and SSE framing.",
            now,
        ));

        let cfg = McpHttpConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            profile: McpToolProfile::Core,
            snapshot_path: None,
            bearer_token: Some("tok-123".to_string()),
        };
        let handle = start_mcp_streamable_http(wiki, cfg).expect("start http mcp");
        let addr = handle.addr();

        // 1. Cross-origin CSRF attack must be rejected with 403!
        let bad_origin = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer tok-123\r\nContent-Length: 2\r\n\r\n{{}}",
            addr.port()
        );
        assert!(raw_http_call(addr, &bad_origin).starts_with("HTTP/1.1 403"));

        // 2. Initialize returns Mcp-Session-Id and advertises resources + tools.
        let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
        let init_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer tok-123\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\n\r\n{init_body}",
            addr.port(),
            init_body.len()
        );
        let init_resp = raw_http_call(addr, &init_req);
        assert!(init_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(init_resp.contains("Content-Type: text/event-stream"));
        assert!(init_resp.contains("event: message\ndata: "));
        assert!(init_resp.contains("\"resources\""));
        let sid = init_resp
            .lines()
            .find_map(|l| l.strip_prefix("Mcp-Session-Id: "))
            .map(str::trim)
            .expect("Mcp-Session-Id header")
            .to_string();

        // 3. Read native MCP resource `wiki://node/1`.
        let res_body = r#"{"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":"wiki://node/1"}}"#;
        let res_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer tok-123\r\nMcp-Session-Id: {sid}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{res_body}",
            addr.port(),
            res_body.len()
        );
        let res_resp = raw_http_call(addr, &res_req);
        assert!(res_resp.contains("Streamable MCP Spec"));

        // 4. DELETE /mcp tears down session cleanly; reusing it returns 404.
        let del_req = format!(
            "DELETE /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer tok-123\r\nMcp-Session-Id: {sid}\r\nContent-Length: 0\r\n\r\n",
            addr.port()
        );
        assert!(raw_http_call(addr, &del_req).starts_with("HTTP/1.1 200"));
        assert!(raw_http_call(addr, &res_req).starts_with("HTTP/1.1 404"));

        handle.shutdown();
    }
}
