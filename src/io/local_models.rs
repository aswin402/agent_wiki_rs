//! Zero-Dependency Local `<300M` Neural Model Sidecar Adapters (pure `std` HTTP/1.1).
//!
//! Connects `agent_wiki_rs` to ultra-small local inference servers (`Ollama`, `llama.cpp`,
//! `HuggingFace` `TEI`, `FlashRank` HTTP, or `vLLM`) with **zero external Rust crates**:
//! - [`LocalModelEmbedder`]: Implements [`Embedder`] for local models like `EmbeddingGemma-300M`,
//!   `mdbr-leaf-ir` (`23M`), `snowflake-arctic-embed-xs` (`22M`), or `nomic-embed-text` with MRL truncation.
//! - [`HttpReranker`]: Calls local cross-encoder rerankers (`ms-marco-TinyBERT-L-2-v2` `4.4M`,
//!   `ms-marco-MiniLM-L-6-v2` `22M`, `jina-reranker-v1-tiny-en` `33M`) over `/rerank`.
//! - [`HttpQueryRewriter`]: Uses sub-350M local SLMs (`LFM2-350M`, `Gemma-3-270M`,
//!   `SmolLM2-135M`) for optional query expansion or in-domain abstention verification.

use std::time::Duration;

use crate::error::Result;
use crate::io::http::post_json;
use crate::io::json::JsonValue;
use crate::retrieval::lexical::Embedder;

/// Wire protocol spoken by a local embedding server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedApiKind {
    /// OpenAI-compatible `POST /v1/embeddings` (`{"model": ..., "input": ...}`).
    OpenAiCompat,
    /// Native Ollama `POST /api/embed` (`{"model": ..., "input": ...}`).
    Ollama,
}

/// Zero-dependency HTTP client implementing [`Embedder`] for local `<300M` embedding servers.
#[derive(Debug, Clone)]
pub struct LocalModelEmbedder {
    /// Full HTTP endpoint URL (e.g. `http://127.0.0.1:11434/api/embed`).
    pub endpoint: String,
    /// Model identifier (e.g. `"embeddinggemma:300m"`, `"snowflake-arctic-embed:22m"`).
    pub model: String,
    /// API dialect (`OpenAiCompat` or `Ollama`).
    pub api_kind: EmbedApiKind,
    /// Optional Bearer API key.
    pub api_key: Option<String>,
    /// Optional Matryoshka (MRL) truncation dimension (`None` = keep full dim).
    pub truncate_dim: Option<usize>,
    /// Request timeout.
    pub timeout: Duration,
}

impl LocalModelEmbedder {
    /// Creates an Ollama local embedder adapter (e.g. `embeddinggemma:300m`).
    #[must_use]
    pub fn ollama(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_kind: EmbedApiKind::Ollama,
            api_key: None,
            truncate_dim: None,
            timeout: Duration::from_secs(10),
        }
    }

    /// Creates an OpenAI-compatible local embedder adapter (`llama.cpp` / `TEI`).
    #[must_use]
    pub fn openai_compat(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_kind: EmbedApiKind::OpenAiCompat,
            api_key: None,
            truncate_dim: None,
            timeout: Duration::from_secs(10),
        }
    }

    /// Applies optional Matryoshka Representation Learning (MRL) prefix truncation + re-normalization.
    #[must_use]
    pub const fn with_mrl_dim(mut self, dim: usize) -> Self {
        self.truncate_dim = Some(dim);
        self
    }

    /// Parses either `OpenAI` `data[0].embedding` or Ollama `embeddings[0]`/`embedding` responses.
    #[must_use]
    pub fn parse_embedding_response(raw: &str, truncate_dim: Option<usize>) -> Option<Vec<f32>> {
        let val = JsonValue::parse(raw).ok()?;
        let arr = val
            .field("data")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|item| item.field("embedding"))
            .and_then(JsonValue::as_array)
            .or_else(|| {
                val.field("embeddings")
                    .and_then(JsonValue::as_array)
                    .and_then(|a| a.first())
                    .and_then(JsonValue::as_array)
            })
            .or_else(|| val.field("embedding").and_then(JsonValue::as_array))?;

        let mut vec: Vec<f32> = arr
            .iter()
            .filter_map(|v| match v {
                JsonValue::Number(n) => Some(*n as f32),
                _ => None,
            })
            .collect();
        if vec.is_empty() {
            return None;
        }
        if let Some(d) = truncate_dim
            && d > 0
            && d < vec.len()
        {
            vec.truncate(d);
            let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                for x in &mut vec {
                    *x /= norm;
                }
            }
        }
        Some(vec)
    }
}

impl Embedder for LocalModelEmbedder {
    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        let payload = JsonValue::object(vec![
            ("model", JsonValue::String(self.model.clone())),
            ("input", JsonValue::String(text.to_string())),
        ]);
        let raw = post_json(
            &self.endpoint,
            &payload.to_json_string(),
            self.api_key.as_deref(),
            self.timeout,
        )
        .ok()?;
        Self::parse_embedding_response(&raw, self.truncate_dim)
    }
}

/// Zero-dependency HTTP client for ultra-tiny local cross-encoder rerankers
/// (`TinyBERT-4M`, `MiniLM-22M`, `jina-reranker-v1-tiny-en 33M`).
#[derive(Debug, Clone)]
pub struct HttpReranker {
    /// Rerank endpoint URL (e.g., `http://127.0.0.1:8080/rerank`).
    pub endpoint: String,
    /// Model name (e.g., `"ms-marco-TinyBERT-L-2-v2"`).
    pub model: String,
    /// Optional Bearer key.
    pub api_key: Option<String>,
    /// Request timeout.
    pub timeout: Duration,
}

impl HttpReranker {
    /// Creates a local HTTP cross-encoder reranker adapter.
    #[must_use]
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_key: None,
            timeout: Duration::from_secs(10),
        }
    }

    /// Scores `(index, relevance_score)` pairs for `documents` against `query`.
    pub fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<(usize, f64)>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let payload = JsonValue::object(vec![
            ("model", JsonValue::String(self.model.clone())),
            ("query", JsonValue::String(query.to_string())),
            (
                "texts",
                JsonValue::Array(documents.iter().cloned().map(JsonValue::String).collect()),
            ),
            (
                "documents",
                JsonValue::Array(documents.iter().cloned().map(JsonValue::String).collect()),
            ),
        ]);
        let raw = post_json(
            &self.endpoint,
            &payload.to_json_string(),
            self.api_key.as_deref(),
            self.timeout,
        )?;
        Ok(Self::parse_rerank_response(&raw))
    }

    /// Parses TEI array `[{"index":0,"score":0.9}]` or Jina/Cohere `{"results":[...]}` payloads.
    #[must_use]
    pub fn parse_rerank_response(raw: &str) -> Vec<(usize, f64)> {
        let Ok(val) = JsonValue::parse(raw) else {
            return Vec::new();
        };
        let arr = val
            .as_array()
            .or_else(|| val.field("results").and_then(JsonValue::as_array));
        let Some(items) = arr else {
            return Vec::new();
        };
        let mut out: Vec<(usize, f64)> = items
            .iter()
            .filter_map(|item| {
                let idx = item.field("index").and_then(JsonValue::as_u64)? as usize;
                let sc = item
                    .field("score")
                    .or_else(|| item.field("relevance_score"))
                    .and_then(|v| match v {
                        JsonValue::Number(n) => Some(*n),
                        _ => None,
                    })?;
                Some((idx, sc))
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

/// Zero-dependency HTTP client for tiny local SLMs (`LFM2-350M`, `Gemma-3-270M`, `SmolLM2-135M`)
/// performing optional query rewriting or in-domain abstention verification.
#[derive(Debug, Clone)]
pub struct HttpQueryRewriter {
    /// OpenAI-compatible `/v1/chat/completions` endpoint.
    pub endpoint: String,
    /// Model name (e.g. `"lfm2:350m"`, `"gemma3:270m"`, `"smollm2:135m"`).
    pub model: String,
    /// Optional Bearer key.
    pub api_key: Option<String>,
    /// Request timeout.
    pub timeout: Duration,
}

impl HttpQueryRewriter {
    /// Creates a tiny local SLM query-rewriter adapter.
    #[must_use]
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_key: None,
            timeout: Duration::from_secs(15),
        }
    }

    /// Rewrites a vague conversational query into sharp search terms using the local SLM.
    pub fn rewrite_query(&self, query: &str) -> Result<String> {
        let prompt = format!(
            "Rewrite this search query into concise retrieval keywords and named entities only (1 line, no explanation):\n{query}"
        );
        let payload = JsonValue::object(vec![
            ("model", JsonValue::String(self.model.clone())),
            ("temperature", JsonValue::Number(0.0)),
            ("max_tokens", JsonValue::Number(48.0)),
            (
                "messages",
                JsonValue::Array(vec![JsonValue::object(vec![
                    ("role", JsonValue::String("user".to_string())),
                    ("content", JsonValue::String(prompt)),
                ])]),
            ),
        ]);
        let raw = post_json(
            &self.endpoint,
            &payload.to_json_string(),
            self.api_key.as_deref(),
            self.timeout,
        )?;
        let val = JsonValue::parse(&raw)?;
        let rewritten = val
            .field("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.field("message"))
            .and_then(|m| m.field("content"))
            .and_then(JsonValue::as_str)
            .map_or_else(|| query.to_string(), |s| s.trim().to_string());
        Ok(rewritten)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_ollama_mrl_embeddings_and_tei_reranker_responses() {
        let openai_raw = r#"{"data":[{"embedding":[3.0,4.0,0.0,0.0]}]}"#;
        let mrl = LocalModelEmbedder::parse_embedding_response(openai_raw, Some(2)).expect("mrl");
        assert_eq!(mrl.len(), 2);
        assert!((mrl[0] - 0.6).abs() < 1e-5);
        assert!((mrl[1] - 0.8).abs() < 1e-5);

        let ollama_raw = r#"{"embeddings":[[0.1,0.2,0.3]]}"#;
        let ol = LocalModelEmbedder::parse_embedding_response(ollama_raw, None).expect("ollama");
        assert_eq!(ol.len(), 3);

        let tei_raw = r#"[{"index":1,"score":0.91},{"index":0,"score":0.14}]"#;
        let rr = HttpReranker::parse_rerank_response(tei_raw);
        assert_eq!(rr.len(), 2);
        assert_eq!(rr[0].0, 1);
    }
}
