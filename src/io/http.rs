//! Zero-dependency HTTP/1.1 client adapter for optional external neural embedding
//! and LLM extraction endpoints (Ollama, vLLM, `llama.cpp`, OpenAI-compatible local servers).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::error::{Result, WikiError};
use crate::io::json::JsonValue;
use crate::retrieval::lexical::Embedder;

/// External HTTP embedding client supporting Ollama (`/api/embeddings`, `/api/embed`)
/// and OpenAI-compatible (`/v1/embeddings`) local or LAN endpoints.
#[derive(Debug, Clone)]
pub struct HttpEmbedder {
    /// Target endpoint URL (e.g., `http://127.0.0.1:11434/api/embeddings`).
    pub endpoint: String,
    /// Model identifier (e.g., `embeddinggemma`, `nomic-embed-text`, `text-embedding-3-small`).
    pub model: String,
    /// Optional Bearer API token.
    pub api_key: Option<String>,
    /// Connection and read timeout.
    pub timeout: Duration,
}

impl HttpEmbedder {
    /// Creates a new HTTP embedder targeting `endpoint` and `model`.
    #[must_use]
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_key: None,
            timeout: Duration::from_secs(10),
        }
    }

    /// Attaches an optional Bearer authorization token.
    #[must_use]
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Calls the configured endpoint and extracts the embedding vector.
    pub fn embed_checked(&self, text: &str) -> Result<Vec<f32>> {
        let is_ollama_legacy = self.endpoint.ends_with("/api/embeddings");
        let payload = if is_ollama_legacy {
            JsonValue::object(vec![
                ("model", JsonValue::String(self.model.clone())),
                ("prompt", JsonValue::String(text.to_string())),
            ])
        } else {
            JsonValue::object(vec![
                ("model", JsonValue::String(self.model.clone())),
                ("input", JsonValue::String(text.to_string())),
            ])
        };

        let raw = post_json(
            &self.endpoint,
            &payload.to_json_string(),
            self.api_key.as_deref(),
            self.timeout,
        )?;
        let parsed = JsonValue::parse(&raw)?;

        // Format 1: Ollama `/api/embeddings` -> `{ "embedding": [...] }`
        if let Some(arr) = parsed.field("embedding").and_then(JsonValue::as_array) {
            return parse_f32_vec(arr);
        }
        // Format 2: Ollama `/api/embed` -> `{ "embeddings": [[...]] }`
        if let Some(arr) = parsed
            .field("embeddings")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(JsonValue::as_array)
        {
            return parse_f32_vec(arr);
        }
        // Format 3: OpenAI `/v1/embeddings` -> `{ "data": [{ "embedding": [...] }] }`
        if let Some(arr) = parsed
            .field("data")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|d| d.field("embedding"))
            .and_then(JsonValue::as_array)
        {
            return parse_f32_vec(arr);
        }

        Err(WikiError::Parse(
            "embedding response missing expected vector field".to_string(),
        ))
    }
}

impl Embedder for HttpEmbedder {
    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        self.embed_checked(text).ok()
    }
}

/// Minimal zero-dependency HTTP/1.1 `POST application/json` over plain TCP (`http://host:port/path`).
pub fn post_json(
    url: &str,
    body: &str,
    bearer_token: Option<&str>,
    timeout: Duration,
) -> Result<String> {
    let stripped = url.strip_prefix("http://").ok_or_else(|| {
        WikiError::InvalidInput(format!(
            "only http:// endpoints supported without TLS crate: {url}"
        ))
    })?;

    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };

    let mut stream = TcpStream::connect(&addr)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let auth_hdr =
        bearer_token.map_or_else(String::new, |t| format!("Authorization: Bearer {t}\r\n"));
    let req = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: {host_port}\r\n\
         Content-Type: application/json\r\n\
         {auth_hdr}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let Some(split) = raw.find("\r\n\r\n") else {
        return Err(WikiError::Parse("malformed HTTP response".to_string()));
    };
    let headers = &raw[..split];
    let resp_body = &raw[split + 4..];

    if headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        Ok(decode_chunked(resp_body))
    } else {
        Ok(resp_body.to_string())
    }
}

fn decode_chunked(input: &str) -> String {
    let mut out = String::new();
    let mut rest = input;
    while let Some(crlf) = rest.find("\r\n") {
        let len_hex = rest[..crlf].trim();
        let Ok(len) = usize::from_str_radix(len_hex, 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        let data_start = crlf + 2;
        if data_start + len > rest.len() {
            break;
        }
        out.push_str(&rest[data_start..data_start + len]);
        rest = &rest[(data_start + len).min(rest.len())..];
        rest = rest.strip_prefix("\r\n").unwrap_or(rest);
    }
    out
}

fn parse_f32_vec(arr: &[JsonValue]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let Some(f) = v.as_f64() else {
            return Err(WikiError::Parse(
                "non-numeric entry in embedding vector".to_string(),
            ));
        };
        out.push(f as f32);
    }
    if out.is_empty() {
        return Err(WikiError::Parse("empty embedding vector".to_string()));
    }
    Ok(out)
}
