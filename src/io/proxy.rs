//! Zero-Dependency Local Transparent **LLM Context Proxy** (`headroomlabs-ai/headroom`-inspired,
//! 100% pure-`std` safe Rust, 0 external crates).
//!
//! Sits transparently between AI coding harnesses (Claude Code, Codex CLI, `OpenCode`, Cursor,
//! custom OpenAI/Anthropic clients) and a local or gateway HTTP upstream (`ANTHROPIC_BASE_URL` /
//! `OPENAI_BASE_URL`), applying:
//! 1. **Tool-Schema `CacheAligner`:** Deterministically sorts `tools[]` & RFC 8785 JCS keys.
//! 2. **System-Prefix Volatility Normalization:** Replaces timestamps & UUIDs in cached system
//!    prompts with `<TS>` / `<UUID>` to maximize provider KV-cache prefix hits.
//! 3. **Live-Zone-Only `SmartCrusher` + Reversible `CCR`:** Compresses ONLY trailing live-zone
//!    tool outputs (leaving cached historical turns byte-identical!) and exposes `/ccr/<key>` and
//!    `/stats` directly from the proxy.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::Duration;

use crate::error::{Result, WikiError};
use crate::io::http::post_json;
use crate::io::json::JsonValue;
use crate::retrieval::compressor::{
    AlignContextConfig, AlignedRequestReport, CcrCache, align_and_compress_llm_request,
};

/// Configuration for [`serve_context_proxy`].
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    /// Local listen address (default `"127.0.0.1:8787"`).
    pub bind_addr: String,
    /// Upstream HTTP base URL (e.g. `"http://127.0.0.1:11434"` or local gateway).
    pub upstream_base_url: String,
    /// Context alignment & live-zone compression configuration.
    pub align_cfg: AlignContextConfig,
    /// Upstream request timeout in milliseconds (default `60_000`).
    pub timeout_ms: u64,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8787".to_string(),
            upstream_base_url: "http://127.0.0.1:11434".to_string(),
            align_cfg: AlignContextConfig::default(),
            timeout_ms: 60_000,
        }
    }
}

/// Cumulative telemetry tracked by the transparent LLM context proxy.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProxyStats {
    /// Total chat/messages requests intercepted.
    pub requests_total: usize,
    /// Requests where live-zone compression or alignment saved tokens.
    pub requests_compressed: usize,
    /// Cumulative raw input tokens observed before alignment/compression.
    pub raw_tokens_total: usize,
    /// Cumulative output tokens forwarded upstream after alignment/compression.
    pub aligned_tokens_total: usize,
    /// Cumulative tool schemas canonically sorted.
    pub tools_sorted_total: usize,
    /// Cumulative volatile prefix timestamps/UUIDs stabilized.
    pub volatile_stabilized_total: usize,
    /// Total reversible `/ccr/<key>` retrievals served.
    pub ccr_retrievals: usize,
}

impl ProxyStats {
    /// Aggregate tokens saved across all proxied LLM requests.
    #[must_use]
    pub const fn tokens_saved(&self) -> usize {
        self.raw_tokens_total
            .saturating_sub(self.aligned_tokens_total)
    }

    /// Serializes proxy metrics to [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let ratio = if self.raw_tokens_total == 0 {
            0.0
        } else {
            self.tokens_saved() as f64 / self.raw_tokens_total as f64
        };
        JsonValue::object(vec![
            (
                "requests_total",
                JsonValue::Number(self.requests_total as f64),
            ),
            (
                "requests_compressed",
                JsonValue::Number(self.requests_compressed as f64),
            ),
            (
                "raw_tokens_total",
                JsonValue::Number(self.raw_tokens_total as f64),
            ),
            (
                "aligned_tokens_total",
                JsonValue::Number(self.aligned_tokens_total as f64),
            ),
            (
                "tokens_saved",
                JsonValue::Number(self.tokens_saved() as f64),
            ),
            ("savings_ratio", JsonValue::Number(ratio)),
            (
                "tools_sorted_total",
                JsonValue::Number(self.tools_sorted_total as f64),
            ),
            (
                "volatile_stabilized_total",
                JsonValue::Number(self.volatile_stabilized_total as f64),
            ),
            (
                "ccr_retrievals",
                JsonValue::Number(self.ccr_retrievals as f64),
            ),
        ])
    }
}

/// Pure testable result of intercepting one incoming HTTP request inside the context proxy.
#[derive(Debug, Clone)]
pub enum ProxyAction {
    /// Handle locally without calling upstream (e.g. `/health`, `/stats`, `/ccr/<key>`).
    LocalResponse {
        /// HTTP status code.
        status: u16,
        /// Content type header.
        content_type: &'static str,
        /// UTF-8 response body.
        body: String,
    },
    /// Forward the aligned & compressed JSON payload to upstream `path`.
    ForwardUpstream {
        /// Request path to append to `upstream_base_url`.
        path: String,
        /// Canonicalized & compressed request body.
        body: String,
        /// Detailed alignment & compression report.
        report: Option<AlignedRequestReport>,
    },
}

/// Pure, socket-free request transformer executed by [`serve_context_proxy`] for every HTTP call.
pub fn process_proxy_request(
    method: &str,
    path: &str,
    body: &str,
    ccr: &mut CcrCache,
    stats: &mut ProxyStats,
    cfg: &AlignContextConfig,
) -> ProxyAction {
    let clean_path = path.split('?').next().unwrap_or(path);
    if method == "GET" && clean_path == "/health" {
        return ProxyAction::LocalResponse {
            status: 200,
            content_type: "application/json; charset=utf-8",
            body: r#"{"status":"ok","proxy":"agent-wiki-context-proxy"}"#.to_string(),
        };
    }
    if method == "GET" && clean_path == "/stats" {
        return ProxyAction::LocalResponse {
            status: 200,
            content_type: "application/json; charset=utf-8",
            body: stats.to_json().to_json_string(),
        };
    }
    if method == "GET"
        && let Some(key) = clean_path.strip_prefix("/ccr/")
    {
        return if let Some(raw) = ccr.retrieve(key, None, None, None) {
            stats.ccr_retrievals += 1;
            ProxyAction::LocalResponse {
                status: 200,
                content_type: "text/plain; charset=utf-8",
                body: raw,
            }
        } else {
            ProxyAction::LocalResponse {
                status: 404,
                content_type: "application/json; charset=utf-8",
                body: format!(r#"{{"error":"ccr key not found","key":"{key}"}}"#),
            }
        };
    }

    // Intercept OpenAI / Anthropic chat completion payloads and apply CacheAligner + Live-Zone SmartCrusher!
    if method == "POST"
        && !body.trim().is_empty()
        && let Ok(parsed) = JsonValue::parse(body)
    {
        let rep = align_and_compress_llm_request(&parsed, ccr, cfg);
        stats.requests_total += 1;
        stats.raw_tokens_total += rep.raw_tokens;
        stats.aligned_tokens_total += rep.aligned_tokens;
        stats.tools_sorted_total += rep.tools_sorted;
        stats.volatile_stabilized_total += rep.volatile_tokens_stabilized;
        if rep.tokens_saved > 0 || rep.live_zone_messages_compressed > 0 {
            stats.requests_compressed += 1;
        }
        let fwd_body = rep.canonical_body.clone();
        return ProxyAction::ForwardUpstream {
            path: path.to_string(),
            body: fwd_body,
            report: Some(rep),
        };
    }

    ProxyAction::ForwardUpstream {
        path: path.to_string(),
        body: body.to_string(),
        report: None,
    }
}

/// Hard maximum HTTP header count accepted by the context proxy.
pub const MAX_PROXY_HEADERS: usize = 64;
/// Hard maximum byte length of a single HTTP header line (`8 KiB`).
pub const MAX_PROXY_HEADER_LINE_BYTES: usize = 8 * 1024;
/// Hard maximum HTTP body size accepted by the context proxy (`16 MiB`).
pub const MAX_PROXY_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Validates `upstream_url` against SSRF attacks (blocks non-HTTP schemes, link-local / cloud
/// metadata endpoints such as `169.254.169.254`, `fe80::`, `0.0.0.0`, and `metadata.google.internal`).
pub fn validate_upstream_url(upstream_url: &str) -> Result<()> {
    let trimmed = upstream_url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| {
            WikiError::InvalidInput(format!(
                "upstream URL `{trimmed}` must start with http:// or https://"
            ))
        })?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err(WikiError::InvalidInput(format!(
            "invalid upstream authority in `{trimmed}`"
        )));
    }
    let host_low = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
            .to_ascii_lowercase()
    } else {
        authority
            .split(':')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase()
    };
    if host_low.is_empty() {
        return Err(WikiError::InvalidInput(
            "upstream URL host cannot be empty".to_string(),
        ));
    }
    let blocked = host_low.starts_with("169.254.")
        || host_low.starts_with("fe80:")
        || host_low.starts_with("fd00:ec2:")
        || host_low == "0.0.0.0"
        || host_low == "::"
        || host_low == "metadata.google.internal"
        || host_low == "metadata"
        || host_low.ends_with(".internal.cloudapp.net")
        || host_low == "100.100.100.200";
    if blocked {
        return Err(WikiError::InvalidInput(format!(
            "SSRF guard blocked disallowed upstream host `{host_low}`"
        )));
    }
    Ok(())
}

/// Starts a blocking localhost transparent HTTP/1.1 LLM context-compression proxy (`agent-wiki proxy`).
pub fn serve_context_proxy(cfg: &ProxyConfig, ccr: &mut CcrCache) -> Result<()> {
    validate_upstream_url(&cfg.upstream_base_url)?;
    let listener = TcpListener::bind(&cfg.bind_addr)?;
    let mut stats = ProxyStats::default();
    let timeout = Duration::from_millis(cfg.timeout_ms.max(1_000));

    for stream_res in listener.incoming() {
        let Ok(mut stream) = stream_res else {
            continue;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

        let Ok((method, path, auth_bearer, body)) = read_http_request(&mut stream) else {
            continue;
        };

        match process_proxy_request(&method, &path, &body, ccr, &mut stats, &cfg.align_cfg) {
            ProxyAction::LocalResponse {
                status,
                content_type,
                body: resp_body,
            } => {
                let reason = if status == 200 { "OK" } else { "Not Found" };
                let resp = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
            ProxyAction::ForwardUpstream {
                path: fwd_path,
                body: fwd_body,
                ..
            } => {
                let upstream_url = format!(
                    "{}/{}",
                    cfg.upstream_base_url.trim_end_matches('/'),
                    fwd_path.trim_start_matches('/')
                );
                let (status, reason, resp_body) =
                    match post_json(&upstream_url, &fwd_body, auth_bearer.as_deref(), timeout) {
                        Ok(ok_body) => (200_u16, "OK", ok_body),
                        Err(err) => (
                            502_u16,
                            "Bad Gateway",
                            JsonValue::object(vec![("error", JsonValue::String(err.to_string()))])
                                .to_json_string(),
                        ),
                    };
                let resp = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        }
    }
    Ok(())
}

fn read_http_request(
    stream: &mut std::net::TcpStream,
) -> Result<(String, String, Option<String>, String)> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let req_n = reader
        .by_ref()
        .take((MAX_PROXY_HEADER_LINE_BYTES + 1) as u64)
        .read_line(&mut request_line)?;
    if req_n == 0 || req_n > MAX_PROXY_HEADER_LINE_BYTES {
        return Err(WikiError::Parse(
            "missing or oversized HTTP request line".to_string(),
        ));
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(WikiError::Parse("malformed HTTP request line".to_string()));
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();

    let mut content_len = 0_usize;
    let mut bearer = None;
    let mut header_count = 0_usize;
    loop {
        let mut line = String::new();
        let n = reader
            .by_ref()
            .take((MAX_PROXY_HEADER_LINE_BYTES + 1) as u64)
            .read_line(&mut line)?;
        if n > MAX_PROXY_HEADER_LINE_BYTES {
            return Err(WikiError::Parse("oversized HTTP header line".to_string()));
        }
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_PROXY_HEADERS {
            return Err(WikiError::Parse("too many HTTP headers".to_string()));
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| WikiError::Parse("invalid Content-Length header".to_string()))?;
                if parsed > MAX_PROXY_BODY_BYTES {
                    return Err(WikiError::InvalidInput(format!(
                        "proxy body {parsed} exceeds {MAX_PROXY_BODY_BYTES} byte limit"
                    )));
                }
                content_len = parsed;
            } else if kl == "authorization"
                && let Some(tok) = val.strip_prefix("Bearer ")
            {
                bearer = Some(tok.trim().to_string());
            }
        }
    }
    let mut body_bytes = vec![0_u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body_bytes)?;
    }
    let body = String::from_utf8_lossy(&body_bytes).to_string();
    Ok((method, path, bearer, body))
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;

    #[test]
    fn proxy_intercepts_chat_compresses_live_zone_and_serves_ccr_and_stats() {
        let mut ccr = CcrCache::new();
        let mut stats = ProxyStats::default();
        let cfg = AlignContextConfig {
            live_zone_tail_messages: 2,
            ..AlignContextConfig::default()
        };

        let mut noisy = String::new();
        for i in 0..85 {
            let _ = writeln!(noisy, "[2026-12-21T12:00:{i:02}Z] INFO poll ok {i}");
        }
        noisy.push_str("[2026-12-21T12:01:25Z] ERROR timeout on upstream gateway\n");

        let payload = JsonValue::object(vec![
            ("model", JsonValue::String("local-model".to_string())),
            (
                "tools",
                JsonValue::Array(vec![
                    JsonValue::object(vec![("name", JsonValue::String("zeta".to_string()))]),
                    JsonValue::object(vec![("name", JsonValue::String("alpha".to_string()))]),
                ]),
            ),
            (
                "messages",
                JsonValue::Array(vec![
                    JsonValue::object(vec![
                        ("role", JsonValue::String("user".to_string())),
                        ("content", JsonValue::String("inspect".to_string())),
                    ]),
                    JsonValue::object(vec![
                        ("role", JsonValue::String("tool".to_string())),
                        ("content", JsonValue::String(noisy.clone())),
                    ]),
                ]),
            ),
        ])
        .to_json_string();

        let act = process_proxy_request(
            "POST",
            "/v1/chat/completions",
            &payload,
            &mut ccr,
            &mut stats,
            &cfg,
        );
        let ccr_key = match act {
            ProxyAction::ForwardUpstream { body, report, .. } => {
                assert!(body.contains("timeout on upstream gateway"));
                let r = report.expect("report");
                assert_eq!(r.tools_sorted, 2);
                assert_eq!(r.live_zone_messages_compressed, 1);
                r.ccr_keys[0].clone()
            }
            ProxyAction::LocalResponse { .. } => panic!("expected ForwardUpstream"),
        };

        let ccr_resp = process_proxy_request(
            "GET",
            &format!("/ccr/{ccr_key}"),
            "",
            &mut ccr,
            &mut stats,
            &cfg,
        );
        match ccr_resp {
            ProxyAction::LocalResponse { status, body, .. } => {
                assert_eq!(status, 200);
                assert_eq!(body, noisy);
            }
            ProxyAction::ForwardUpstream { .. } => panic!("expected LocalResponse"),
        }

        let st_resp = process_proxy_request("GET", "/stats", "", &mut ccr, &mut stats, &cfg);
        match st_resp {
            ProxyAction::LocalResponse { status, body, .. } => {
                assert_eq!(status, 200);
                assert!(body.contains("\"requests_compressed\":1"));
                assert!(body.contains("\"ccr_retrievals\":1"));
            }
            ProxyAction::ForwardUpstream { .. } => panic!("expected LocalResponse"),
        }
    }
}
