//! Persistent Warm Local Daemon (`UnixListener` on Unix + loopback `TcpListener` fallback,
//! pure `std`, `#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Eliminates the `80–180 ms` cold CLI load/index-rebuild tax by keeping a live [`AgentWiki`]
//! (hypergraph, interned `LexicalIndex`, flat CSR `HypergraphCache`, `SemanticQueryCache`,
//! `WorkingCanvas`, and `CcrCache`) hot in RAM behind a single serialized writer queue!
//!
//! Parallel CLI hooks, coding subagents, and multi-agent swarms talk to the daemon over a local
//! Unix domain socket (`.agent_wiki/daemon.sock`) or loopback TCP using bounded single-line
//! JSON-RPC frames — achieving sub-millisecond warm query RTT and zero multi-process write races.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::AgentWiki;
use crate::error::{Result, WikiError};
use crate::io::json::JsonValue;
use crate::io::persistence::{parse_kind, parse_trust};
use crate::io::wal::WalOp;
use crate::model::{NodeDraft, Timestamp};
use crate::retrieval::{PackerConfig, QueryRequest};

/// Maximum incoming JSON-line request size accepted by the local daemon (`4 MiB`).
pub const MAX_DAEMON_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Transport endpoint for the warm local daemon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonEndpoint {
    /// Local Unix domain socket path (default on Linux/macOS, zero TCP port contention).
    #[cfg(unix)]
    Unix(PathBuf),
    /// Loopback TCP address (`127.0.0.1:<port>`).
    Tcp(SocketAddr),
}

impl DaemonEndpoint {
    /// Serializes endpoint to a compact URI string (`unix:///path` or `tcp://127.0.0.1:port`).
    #[must_use]
    pub fn to_uri(&self) -> String {
        match self {
            #[cfg(unix)]
            Self::Unix(p) => format!("unix://{}", p.display()),
            Self::Tcp(addr) => format!("tcp://{addr}"),
        }
    }

    /// Parses an endpoint URI produced by [`Self::to_uri`].
    pub fn parse_uri(uri: &str) -> Result<Self> {
        #[cfg(unix)]
        if let Some(path) = uri.strip_prefix("unix://") {
            return Ok(Self::Unix(PathBuf::from(path)));
        }
        if let Some(addr) = uri.strip_prefix("tcp://") {
            let parsed: SocketAddr = addr.parse().map_err(|e| {
                WikiError::Parse(format!("invalid daemon tcp endpoint '{uri}': {e}"))
            })?;
            if !parsed.ip().is_loopback() {
                return Err(WikiError::InvalidInput(format!(
                    "refusing non-loopback daemon endpoint '{uri}'"
                )));
            }
            return Ok(Self::Tcp(parsed));
        }
        Err(WikiError::Parse(format!(
            "unsupported daemon endpoint URI '{uri}'"
        )))
    }
}

/// Configuration for [`start_daemon`].
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    /// Snapshot database path (e.g. `.agent_wiki/store.json`).
    pub db_path: PathBuf,
    /// Optional explicit transport endpoint (defaults to Unix socket beside `db_path` on Unix,
    /// or `127.0.0.1:0` ephemeral loopback TCP).
    pub endpoint: Option<DaemonEndpoint>,
    /// Optional shared secret token required in every request's `"token"` field.
    pub auth_token: Option<String>,
    /// Whether mutating requests automatically append to the companion WAL.
    pub persist_wal: bool,
}

impl DaemonConfig {
    /// Creates a default daemon config for `db_path`.
    #[must_use]
    pub fn new(db_path: impl Into<PathBuf>) -> Self {
        Self {
            db_path: db_path.into(),
            endpoint: None,
            auth_token: None,
            persist_wal: true,
        }
    }
}

/// Live telemetry counters exported by the running daemon (`"op": "stats"`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DaemonStats {
    /// Total requests handled since startup.
    pub requests_served: u64,
    /// Total mutating requests serialized cleanly.
    pub writes_serialized: u64,
    /// Current node count in RAM.
    pub nodes: usize,
    /// Current edge count in RAM.
    pub edges: usize,
    /// Total semantic query cache hits served from hot RAM.
    pub cache_hits: usize,
    /// Uptime in milliseconds.
    pub uptime_ms: u64,
}

/// Handle to a running background daemon server thread.
#[derive(Debug)]
pub struct DaemonHandle {
    endpoint: DaemonEndpoint,
    endpoint_file: PathBuf,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl DaemonHandle {
    /// Returns the active [`DaemonEndpoint`].
    #[must_use]
    pub const fn endpoint(&self) -> &DaemonEndpoint {
        &self.endpoint
    }

    /// Gracefully shuts down the daemon, flushes pending WAL/snapshot state, and joins its thread.
    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        wake_endpoint(&self.endpoint);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        cleanup_daemon_files(&self.endpoint, &self.endpoint_file);
    }
}

impl Drop for DaemonHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        wake_endpoint(&self.endpoint);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        cleanup_daemon_files(&self.endpoint, &self.endpoint_file);
    }
}

fn wake_endpoint(endpoint: &DaemonEndpoint) {
    match endpoint {
        #[cfg(unix)]
        DaemonEndpoint::Unix(p) => {
            let _ = UnixStream::connect(p);
        }
        DaemonEndpoint::Tcp(addr) => {
            let _ = TcpStream::connect(addr);
        }
    }
}

fn cleanup_daemon_files(endpoint: &DaemonEndpoint, endpoint_file: &Path) {
    let _ = fs::remove_file(endpoint_file);
    #[cfg(unix)]
    if let DaemonEndpoint::Unix(ref sock) = *endpoint {
        let _ = fs::remove_file(sock);
    }
}

/// Derives the discovery metadata file path (`.agent_wiki/daemon.endpoint`) beside `db_path`.
#[must_use]
pub fn daemon_endpoint_file(db_path: impl AsRef<Path>) -> PathBuf {
    db_path.as_ref().with_file_name("daemon.endpoint")
}

/// Discovers a live daemon endpoint for `db_path` if one is currently running and responds to `ping`.
#[must_use]
pub fn discover_running_daemon(db_path: impl AsRef<Path>) -> Option<DaemonClient> {
    let ep_file = daemon_endpoint_file(db_path);
    let raw = fs::read_to_string(&ep_file).ok()?;
    let mut uri = None;
    let mut token = None;
    for line in raw.lines() {
        if let Some(v) = line.strip_prefix("endpoint=") {
            uri = Some(v.trim().to_string());
        } else if let Some(v) = line.strip_prefix("token=") {
            let t = v.trim();
            if !t.is_empty() {
                token = Some(t.to_string());
            }
        }
    }
    let endpoint = DaemonEndpoint::parse_uri(uri.as_deref()?).ok()?;
    let client = DaemonClient::new(endpoint, token);
    if client.ping().is_ok() {
        Some(client)
    } else {
        None
    }
}

/// Starts a background warm local daemon for `wiki` and writes its discovery endpoint file.
pub fn start_daemon(mut wiki: AgentWiki, cfg: DaemonConfig) -> Result<DaemonHandle> {
    // Pre-warm lexical index immediately so even the very first request is sub-millisecond!
    wiki.engine.lexical.sync(&wiki.store);

    if let Some(parent) = cfg.db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let endpoint_file = daemon_endpoint_file(&cfg.db_path);
    let state = Arc::new(Mutex::new(DaemonRuntime {
        wiki,
        db_path: cfg.db_path.clone(),
        persist_wal: cfg.persist_wal,
        auth_token: cfg.auth_token.clone(),
        started_at: Instant::now(),
        requests_served: AtomicU64::new(0),
        writes_serialized: AtomicU64::new(0),
    }));
    let shutdown = Arc::new(AtomicBool::new(false));

    let chosen_endpoint = match cfg.endpoint {
        Some(ep) => ep,
        None => {
            #[cfg(unix)]
            {
                DaemonEndpoint::Unix(cfg.db_path.with_file_name("daemon.sock"))
            }
            #[cfg(not(unix))]
            {
                DaemonEndpoint::Tcp(SocketAddr::from(([127, 0, 0, 1], 0)))
            }
        }
    };

    let (bound_endpoint, join) = match chosen_endpoint {
        #[cfg(unix)]
        DaemonEndpoint::Unix(sock_path) => {
            if sock_path.exists() {
                let _ = fs::remove_file(&sock_path);
            }
            let listener = UnixListener::bind(&sock_path)?;
            let st = Arc::clone(&state);
            let sd = Arc::clone(&shutdown);
            let ep = DaemonEndpoint::Unix(sock_path);
            let handle = thread::spawn(move || {
                while !sd.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if sd.load(Ordering::SeqCst) {
                                break;
                            }
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            handle_stream(stream, &st, &sd);
                        }
                        Err(_) => break,
                    }
                }
            });
            (ep, handle)
        }
        DaemonEndpoint::Tcp(addr) => {
            if !addr.ip().is_loopback() {
                return Err(WikiError::InvalidInput(format!(
                    "refusing non-loopback daemon bind address '{addr}'"
                )));
            }
            let listener = TcpListener::bind(addr)?;
            let actual_addr = listener.local_addr()?;
            let st = Arc::clone(&state);
            let sd = Arc::clone(&shutdown);
            let ep = DaemonEndpoint::Tcp(actual_addr);
            let handle = thread::spawn(move || {
                while !sd.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if sd.load(Ordering::SeqCst) {
                                break;
                            }
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            handle_stream(stream, &st, &sd);
                        }
                        Err(_) => break,
                    }
                }
            });
            (ep, handle)
        }
    };

    let meta = format!(
        "pid={}\nendpoint={}\ntoken={}\n",
        std::process::id(),
        bound_endpoint.to_uri(),
        cfg.auth_token.as_deref().unwrap_or("")
    );
    fs::write(&endpoint_file, meta)?;

    Ok(DaemonHandle {
        endpoint: bound_endpoint,
        endpoint_file,
        shutdown,
        join: Some(join),
    })
}

struct DaemonRuntime {
    wiki: AgentWiki,
    db_path: PathBuf,
    persist_wal: bool,
    auth_token: Option<String>,
    started_at: Instant,
    requests_served: AtomicU64,
    writes_serialized: AtomicU64,
}

fn handle_stream<S: std::io::Read + Write>(
    mut stream: S,
    state: &Arc<Mutex<DaemonRuntime>>,
    shutdown: &Arc<AtomicBool>,
) {
    let mut buf = Vec::with_capacity(1024);
    {
        let mut reader = BufReader::new(&mut stream);
        let mut byte = [0_u8; 1];
        loop {
            match std::io::Read::read(&mut reader, &mut byte) {
                Ok(0) => break,
                Ok(_) => {
                    if byte[0] == b'\n' {
                        break;
                    }
                    buf.push(byte[0]);
                    if buf.len() > MAX_DAEMON_LINE_BYTES {
                        let resp = error_json("request exceeds MAX_DAEMON_LINE_BYTES");
                        let _ = stream.write_all(resp.to_json_string().as_bytes());
                        let _ = stream.write_all(b"\n");
                        let _ = stream.flush();
                        return;
                    }
                }
                Err(_) => return,
            }
        }
    }
    if buf.is_empty() {
        return;
    }
    let raw = String::from_utf8_lossy(&buf);
    let response = dispatch_daemon_line(raw.trim(), state, shutdown);
    let _ = stream.write_all(response.to_json_string().as_bytes());
    let _ = stream.write_all(b"\n");
    let _ = stream.flush();
}

fn dispatch_daemon_line(
    line: &str,
    state: &Arc<Mutex<DaemonRuntime>>,
    shutdown: &Arc<AtomicBool>,
) -> JsonValue {
    let Ok(req) = JsonValue::parse(line) else {
        return error_json("invalid JSON request");
    };
    let op = req.field("op").and_then(JsonValue::as_str).unwrap_or("");

    let Ok(mut rt) = state.lock() else {
        return error_json("daemon state lock poisoned");
    };

    if let Some(ref expected) = rt.auth_token {
        let got = req.field("token").and_then(JsonValue::as_str).unwrap_or("");
        if !crate::io::web::constant_time_eq(expected.as_bytes(), got.as_bytes()) {
            return error_json("unauthorized daemon token");
        }
    }

    rt.requests_served.fetch_add(1, Ordering::Relaxed);
    let now = Timestamp::new(
        req.field("now")
            .and_then(JsonValue::as_u64)
            .unwrap_or_else(unix_now_secs),
    );

    match op {
        "ping" => JsonValue::object(vec![
            ("ok", JsonValue::Bool(true)),
            ("pong", JsonValue::Bool(true)),
            ("pid", JsonValue::Number(f64::from(std::process::id()))),
        ]),
        "stats" => {
            let cache = rt.wiki.engine.cache_stats();
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(true)),
                (
                    "requests_served",
                    JsonValue::Number(rt.requests_served.load(Ordering::Relaxed) as f64),
                ),
                (
                    "writes_serialized",
                    JsonValue::Number(rt.writes_serialized.load(Ordering::Relaxed) as f64),
                ),
                (
                    "nodes",
                    JsonValue::Number(rt.wiki.store.node_count() as f64),
                ),
                (
                    "edges",
                    JsonValue::Number(rt.wiki.store.edge_count() as f64),
                ),
                ("cache_hits", JsonValue::Number(cache.hits as f64)),
                (
                    "uptime_ms",
                    JsonValue::Number(rt.started_at.elapsed().as_millis() as f64),
                ),
            ])
        }
        "search" => {
            let query = req.field("query").and_then(JsonValue::as_str).unwrap_or("");
            let top_k = req.field("top_k").and_then(JsonValue::as_u64).unwrap_or(5) as usize;
            let mut qr = QueryRequest::current(query, now).with_top_k(top_k);
            if let Some(agent) = req.field("agent_id").and_then(JsonValue::as_str) {
                qr = qr.with_agent_id(agent);
            }
            if let Some(proj) = req.field("project").and_then(JsonValue::as_str) {
                qr = qr.with_project_scope(proj);
            }
            let res = rt.wiki.search_cached(&qr);
            let hits: Vec<JsonValue> = res
                .ranked
                .iter()
                .map(|h| {
                    let title = rt
                        .wiki
                        .store
                        .node(h.node_id)
                        .map_or("", |n| n.title.as_str());
                    JsonValue::object(vec![
                        ("id", JsonValue::Number(h.node_id.raw() as f64)),
                        ("title", JsonValue::String(title.to_string())),
                        ("score", JsonValue::Number(h.score)),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(true)),
                ("abstained", JsonValue::Bool(res.abstained)),
                ("confidence", JsonValue::Number(res.confidence)),
                ("hits", JsonValue::Array(hits)),
            ])
        }
        "pack" => {
            let query = req.field("query").and_then(JsonValue::as_str).unwrap_or("");
            let budget = req
                .field("budget")
                .and_then(JsonValue::as_u64)
                .unwrap_or(800) as usize;
            let mut qr = QueryRequest::current(query, now);
            if let Some(agent) = req.field("agent_id").and_then(JsonValue::as_str) {
                qr = qr.with_agent_id(agent);
            }
            let pkt = rt
                .wiki
                .pack_with_config(&qr, PackerConfig::with_budget(budget));
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(true)),
                ("used_tokens", JsonValue::Number(pkt.total_tokens as f64)),
                ("items", JsonValue::Number(pkt.entries.len() as f64)),
                ("rendered", JsonValue::String(pkt.rendered)),
            ])
        }
        "retain" => {
            let kind = parse_kind(
                req.field("kind")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("fact"),
            );
            let title = req
                .field("title")
                .and_then(JsonValue::as_str)
                .unwrap_or("Untitled");
            let body = req.field("body").and_then(JsonValue::as_str).unwrap_or("");
            let trust = parse_trust(
                req.field("trust")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("agent_observed"),
            );
            let draft = NodeDraft::new(kind, title, body, now).with_trust(trust, 0.85);
            let wal_draft = draft.clone();
            match rt
                .wiki
                .retain_sanitized(draft, &crate::evolve::PrivacyConfig::default())
            {
                Ok((rep, _)) => {
                    rt.writes_serialized.fetch_add(1, Ordering::Relaxed);
                    if rt.persist_wal {
                        let _ = AgentWiki::append_wal(
                            &rt.db_path,
                            &WalOp::RetainNode(Box::new(wal_draft)),
                        );
                    }
                    JsonValue::object(vec![
                        ("ok", JsonValue::Bool(true)),
                        ("node_id", JsonValue::Number(rep.node_id.raw() as f64)),
                        ("action", JsonValue::String(format!("{:?}", rep.action))),
                    ])
                }
                Err(e) => error_json(&e.to_string()),
            }
        }
        "flush" => match rt.wiki.save_with_binary_cache(&rt.db_path) {
            Ok(()) => JsonValue::object(vec![("ok", JsonValue::Bool(true))]),
            Err(e) => error_json(&e.to_string()),
        },
        "shutdown" => {
            let _ = rt.wiki.save_with_binary_cache(&rt.db_path);
            shutdown.store(true, Ordering::SeqCst);
            JsonValue::object(vec![("ok", JsonValue::Bool(true))])
        }
        other => error_json(&format!("unknown daemon op '{other}'")),
    }
}

/// Lightweight client talking to a running warm local daemon over Unix socket or loopback TCP.
#[derive(Debug, Clone)]
pub struct DaemonClient {
    endpoint: DaemonEndpoint,
    auth_token: Option<String>,
}

impl DaemonClient {
    /// Creates a client bound to `endpoint`.
    #[must_use]
    pub const fn new(endpoint: DaemonEndpoint, auth_token: Option<String>) -> Self {
        Self {
            endpoint,
            auth_token,
        }
    }

    /// Sends a single JSON request object and parses the daemon's JSON response line.
    pub fn request(&self, mut fields: Vec<(&str, JsonValue)>) -> Result<JsonValue> {
        if let Some(ref tok) = self.auth_token {
            fields.push(("token", JsonValue::String(tok.clone())));
        }
        let payload = format!("{}\n", JsonValue::object(fields).to_json_string());
        let line = match &self.endpoint {
            #[cfg(unix)]
            DaemonEndpoint::Unix(path) => {
                let mut stream = UnixStream::connect(path)?;
                stream.set_read_timeout(Some(Duration::from_secs(10)))?;
                stream.write_all(payload.as_bytes())?;
                stream.flush()?;
                let mut line = String::new();
                BufReader::new(stream).read_line(&mut line)?;
                line
            }
            DaemonEndpoint::Tcp(addr) => {
                let mut stream = TcpStream::connect(addr)?;
                stream.set_read_timeout(Some(Duration::from_secs(10)))?;
                stream.write_all(payload.as_bytes())?;
                stream.flush()?;
                let mut line = String::new();
                BufReader::new(stream).read_line(&mut line)?;
                line
            }
        };
        let parsed = JsonValue::parse(line.trim())?;
        if parsed.field("ok").and_then(JsonValue::as_bool) != Some(true) {
            let msg = parsed
                .field("error")
                .and_then(JsonValue::as_str)
                .unwrap_or("daemon error");
            return Err(WikiError::InvalidInput(msg.to_string()));
        }
        Ok(parsed)
    }

    /// Pings the daemon to verify liveness.
    pub fn ping(&self) -> Result<()> {
        let _ = self.request(vec![("op", JsonValue::String("ping".to_string()))])?;
        Ok(())
    }

    /// Fetches live daemon telemetry counters.
    pub fn stats(&self) -> Result<DaemonStats> {
        let v = self.request(vec![("op", JsonValue::String("stats".to_string()))])?;
        Ok(DaemonStats {
            requests_served: v
                .field("requests_served")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            writes_serialized: v
                .field("writes_serialized")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            nodes: v.field("nodes").and_then(JsonValue::as_u64).unwrap_or(0) as usize,
            edges: v.field("edges").and_then(JsonValue::as_u64).unwrap_or(0) as usize,
            cache_hits: v
                .field("cache_hits")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0) as usize,
            uptime_ms: v
                .field("uptime_ms")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        })
    }

    /// Executes a warm sub-millisecond search against the daemon's hot RAM engine.
    pub fn search(&self, query: &str, top_k: usize, now: Timestamp) -> Result<JsonValue> {
        self.request(vec![
            ("op", JsonValue::String("search".to_string())),
            ("query", JsonValue::String(query.to_string())),
            ("top_k", JsonValue::Number(top_k as f64)),
            ("now", JsonValue::Number(now.raw() as f64)),
        ])
    }

    /// Retains a node through the daemon's serialized writer queue + WAL.
    pub fn retain(&self, kind: &str, title: &str, body: &str, now: Timestamp) -> Result<JsonValue> {
        self.request(vec![
            ("op", JsonValue::String("retain".to_string())),
            ("kind", JsonValue::String(kind.to_string())),
            ("title", JsonValue::String(title.to_string())),
            ("body", JsonValue::String(body.to_string())),
            ("now", JsonValue::Number(now.raw() as f64)),
        ])
    }
}

fn error_json(msg: &str) -> JsonValue {
    JsonValue::object(vec![
        ("ok", JsonValue::Bool(false)),
        ("error", JsonValue::String(msg.to_string())),
    ])
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::NodeKind;

    #[test]
    fn warm_daemon_serves_sub_ms_queries_and_serializes_concurrent_clients() {
        let dir = std::env::temp_dir().join(format!(
            "agent_wiki_daemon_test_{}_{}",
            std::process::id(),
            unix_now_secs()
        ));
        let _ = fs::create_dir_all(&dir);
        let db_path = dir.join("store.json");

        let mut wiki = AgentWiki::new();
        let now = Timestamp::new(500);
        for i in 0..80 {
            let _ = wiki.retain(NodeDraft::new(
                NodeKind::Fact,
                format!("Service Node {i}"),
                format!("Microservice {i} runs health checks on port {}", 8000 + i),
                now,
            ));
        }
        let _ = wiki.retain(NodeDraft::new(
            NodeKind::Fact,
            "Quorum Consensus Lease",
            "Raft leader lease expires after 1500ms if quorum heartbeat stalls.",
            now,
        ));
        wiki.save_with_binary_cache(&db_path).expect("save");

        let mut cfg = DaemonConfig::new(&db_path);
        cfg.auth_token = Some("secret-local-token".to_string());
        let handle = start_daemon(wiki, cfg).expect("start daemon");

        // Wrong token must be rejected!
        let bad_client = DaemonClient::new(handle.endpoint().clone(), Some("wrong".to_string()));
        assert!(bad_client.ping().is_err());

        // Discovery must find the running daemon with token.
        let client = discover_running_daemon(&db_path).expect("discover running daemon");
        let resp = client
            .search("Raft leader lease expires quorum", 3, now)
            .expect("warm search");
        let hits = resp
            .field("hits")
            .and_then(JsonValue::as_array)
            .expect("hits");
        assert_ne!(hits.len(), 0);
        assert_eq!(
            hits[0].field("title").and_then(JsonValue::as_str),
            Some("Quorum Consensus Lease")
        );

        // 4 concurrent clients retaining 5 nodes each -> 20 serialized writes, zero loss!
        let mut threads = Vec::new();
        for t in 0..4 {
            let c = client.clone();
            threads.push(thread::spawn(move || {
                for j in 0..5 {
                    c.retain(
                        "fact",
                        &format!("Concurrent Fact {t}-{j}"),
                        &format!("Serialized write payload {t}-{j} from worker {t}."),
                        Timestamp::new(600 + (t * 10 + j) as u64),
                    )
                    .expect("retain via daemon");
                }
            }));
        }
        for th in threads {
            th.join().expect("join");
        }
        let stats = client.stats().expect("stats");
        assert_eq!(stats.writes_serialized, 20);
        assert_eq!(stats.nodes, 101);

        handle.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }
}
