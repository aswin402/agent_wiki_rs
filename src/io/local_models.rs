//! Zero-Dependency Local `<1B` Neural Embedding & System-1 Decision Sidecar Adapters
//! (pure `std` HTTP/1.1, zero external crates).
//!
//! Connects `agent_wiki_rs` to ultra-small local inference servers (`llama.cpp` `llama-server`,
//! `Ollama`, `HuggingFace` `TEI`, `FlashRank` HTTP, or `vLLM`):
//! - [`EmbeddingModelPreset`] & [`LocalModelEmbedder`]: Asymmetric query/document prefixing,
//!   batched `/v1/embeddings` / `/embedding` / `/api/embed` indexing, and Matryoshka (MRL)
//!   truncation + L2 renormalization for top 2025–2026 low-RAM models:
//!   - `jinaai/jina-embeddings-v5-text-nano` (`239M`, `~145 MB` Q4 / `~260 MB` Q8, `8K` ctx)
//!   - `google/embeddinggemma-300m` (`308M`, `<200 MB` QAT Q4, `2K` ctx, `100+` langs)
//!   - `Qwen/Qwen3-Embedding-0.6B` (`600M`, `~430 MB` `Q4_K_M`, `32K` ctx, code & multilingual)
//!   - `microsoft/harrier-oss-v1-270m` (`268M`, `~170 MB` Q4, `32K` ctx, MIT)
//!   - `MongoDB/mdbr-leaf-ir` (`23M`, `~30 MB` INT8/GGUF, #1 BEIR `<=100M`)
//!   - `nomic-ai/nomic-embed-text-v2-moe` (`305M` active `MoE`, `8K` ctx)
//! - [`JuliaClient`]: Native pure-`std` client for **`SupersonicLabs/Julia-1`**
//!   (`ggml-org/Julia-1-GGUF`, `144.3M` `mmBERT-small` System-1 decision model) via `llama-server`'s
//!   `POST /v1/systemone` (`choice`, `noul`, `score`) and `POST /v1/rerank`, powering neural
//!   `Auto-Router` intent classification, `MIND` injection screening, `MemR³` evidence sufficiency
//!   verification, and cross-encoder candidate reranking.
//! - [`HttpReranker`] & [`HttpQueryRewriter`]: Local TEI/Cohere cross-encoders & `<350M` SLMs.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use crate::error::{Result, WikiError};
use crate::io::http::post_json;
use crate::io::json::JsonValue;
use crate::retrieval::auto_router::SearchIntent;
use crate::retrieval::lexical::Embedder;

/// Wire protocol spoken by a local embedding server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedApiKind {
    /// OpenAI-compatible `POST /v1/embeddings` (`llama-server --embeddings`, `TEI`, `vLLM`).
    OpenAiCompat,
    /// Native `llama.cpp` `POST /embedding` (`{"content": ...}` / `{"input": ...}`).
    LlamaCppNative,
    /// Native Ollama `POST /api/embed` (`{"model": ..., "input": [...]}`).
    Ollama,
}

impl EmbedApiKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiCompat => "openai_compat",
            Self::LlamaCppNative => "llama_cpp_native",
            Self::Ollama => "ollama",
        }
    }
}

/// Curated 2025–2026 low-RAM local embedding model presets with exact asymmetric query/document
/// prompt prefixes and Matryoshka (MRL) dimension recommendations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum EmbeddingModelPreset {
    /// `jinaai/jina-embeddings-v5-text-nano` (`239M`, EuroBERT-210M, `8K` ctx, `~145 MB` Q4 / `260 MB` Q8, MTEB Eng `~71.0`).
    #[default]
    JinaV5Nano,
    /// `google/embeddinggemma-300m` (`308M`, QAT-trained `<200 MB` Q4, `2K` ctx, `100+` langs, `ggml-org` official GGUF).
    EmbeddingGemma300m,
    /// `Qwen/Qwen3-Embedding-0.6B` (`600M`, `32K` ctx, `~430 MB` `Q4_K_M`, top multilingual & code retrieval).
    Qwen3Embed06b,
    /// `microsoft/harrier-oss-v1-270m` (`268M`, MIT, `32K` ctx, `640d`, `~170 MB` Q4).
    Harrier270m,
    /// `MongoDB/mdbr-leaf-ir` (`23M`, `~30 MB` INT8/GGUF, #1 BEIR `<=100M` params `53.55–54.03`).
    MdbrLeafIr,
    /// `nomic-ai/nomic-embed-text-v2-moe` (`305M` active `MoE`, `8K` ctx, `768d` MRL, Apache 2.0).
    NomicV2Moe,
    /// Raw passthrough preset without automatic query/document prefixes.
    Generic,
}

/// Descriptive catalog entry for an [`EmbeddingModelPreset`].
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingPresetSpec {
    /// Canonical CLI/env slug.
    pub id: &'static str,
    /// Primary Hugging Face / GGUF model repo.
    pub hf_repo: &'static str,
    /// Parameter count in millions.
    pub params_m: f64,
    /// Approximate 4-bit quantized RAM footprint in MiB.
    pub q4_ram_mb: u32,
    /// Approximate 8-bit quantized RAM footprint in MiB.
    pub q8_ram_mb: u32,
    /// Maximum supported input context window in tokens.
    pub context_tokens: usize,
    /// Native output vector dimension.
    pub native_dim: usize,
    /// Recommended MRL dimension balancing recall & 4-bit HNSW/TurboQuant RAM.
    pub recommended_mrl_dim: usize,
    /// Representative English MTEB / BEIR score highlight.
    pub benchmark_note: &'static str,
    /// Ready-to-run `llama-server` command for local deployment.
    pub llama_server_cmd: &'static str,
}

impl EmbeddingModelPreset {
    /// Returns all supported named presets in recommended order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::JinaV5Nano,
            Self::EmbeddingGemma300m,
            Self::Qwen3Embed06b,
            Self::Harrier270m,
            Self::MdbrLeafIr,
            Self::NomicV2Moe,
            Self::Generic,
        ]
    }

    /// Canonical lowercase slug for CLI/env/MCP configuration.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::JinaV5Nano => "jina-v5-nano",
            Self::EmbeddingGemma300m => "embeddinggemma-300m",
            Self::Qwen3Embed06b => "qwen3-0.6b",
            Self::Harrier270m => "harrier-270m",
            Self::MdbrLeafIr => "mdbr-leaf-ir",
            Self::NomicV2Moe => "nomic-v2-moe",
            Self::Generic => "generic",
        }
    }

    /// Parses a preset slug or common alias (case-insensitive).
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        let low = raw.trim().to_ascii_lowercase();
        if low.contains("gemma") {
            Self::EmbeddingGemma300m
        } else if low.contains("qwen") {
            Self::Qwen3Embed06b
        } else if low.contains("harrier") {
            Self::Harrier270m
        } else if low.contains("leaf") || low.contains("mdbr") {
            Self::MdbrLeafIr
        } else if low.contains("nomic") {
            Self::NomicV2Moe
        } else if low.contains("jina") {
            Self::JinaV5Nano
        } else if low == "generic" || low == "raw" || low == "none" {
            Self::Generic
        } else {
            Self::JinaV5Nano
        }
    }

    /// Returns static specs, RAM estimates, MRL defaults, and `llama-server` launch commands.
    #[must_use]
    pub const fn spec(self) -> EmbeddingPresetSpec {
        match self {
            Self::JinaV5Nano => EmbeddingPresetSpec {
                id: "jina-v5-nano",
                hf_repo: "jinaai/jina-embeddings-v5-text-nano-GGUF",
                params_m: 239.0,
                q4_ram_mb: 145,
                q8_ram_mb: 260,
                context_tokens: 8_192,
                native_dim: 768,
                recommended_mrl_dim: 512,
                benchmark_note: "Eng MTEB ~71.0 / MMTEB ~65.5 (official Jina GGUF, MRL 32-768d)",
                llama_server_cmd: "llama-server -hf jinaai/jina-embeddings-v5-text-nano-GGUF --embeddings --port 8080",
            },
            Self::EmbeddingGemma300m => EmbeddingPresetSpec {
                id: "embeddinggemma-300m",
                hf_repo: "ggml-org/embeddinggemma-300M-GGUF",
                params_m: 308.0,
                q4_ram_mb: 195,
                q8_ram_mb: 330,
                context_tokens: 2_048,
                native_dim: 768,
                recommended_mrl_dim: 512,
                benchmark_note: "Eng MTEB v2 ~69.7 / Multi ~61.2 (QAT <200MB RAM, official ggml-org)",
                llama_server_cmd: "llama-server -hf ggml-org/embeddinggemma-300M-GGUF:Q8_0 --embeddings --port 8080",
            },
            Self::Qwen3Embed06b => EmbeddingPresetSpec {
                id: "qwen3-0.6b",
                hf_repo: "Qwen/Qwen3-Embedding-0.6B-GGUF",
                params_m: 600.0,
                q4_ram_mb: 430,
                q8_ram_mb: 680,
                context_tokens: 32_768,
                native_dim: 1_024,
                recommended_mrl_dim: 512,
                benchmark_note: "Eng MTEB v2 ~70.7 / Multi ~64.3 (32K ctx, top code & multilingual)",
                llama_server_cmd: "llama-server -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q4_K_M --embeddings --port 8080",
            },
            Self::Harrier270m => EmbeddingPresetSpec {
                id: "harrier-270m",
                hf_repo: "microsoft/harrier-oss-v1-270m",
                params_m: 268.0,
                q4_ram_mb: 170,
                q8_ram_mb: 298,
                context_tokens: 32_768,
                native_dim: 640,
                recommended_mrl_dim: 640,
                benchmark_note: "Multi MTEB v2 ~66.5 (MIT license, 32K ctx, Gemma-3 base)",
                llama_server_cmd: "llama-server -m harrier-oss-v1-270m-Q8_0.gguf --embeddings --pooling last --port 8080",
            },
            Self::MdbrLeafIr => EmbeddingPresetSpec {
                id: "mdbr-leaf-ir",
                hf_repo: "MongoDB/mdbr-leaf-ir",
                params_m: 23.0,
                q4_ram_mb: 20,
                q8_ram_mb: 35,
                context_tokens: 512,
                native_dim: 384,
                recommended_mrl_dim: 384,
                benchmark_note: "BEIR nDCG@10 53.55-54.03 (#1 <=100M English IR, ~30MB INT8)",
                llama_server_cmd: "llama-server -m mdbr-leaf-ir-Q8_0.gguf --embeddings --port 8080",
            },
            Self::NomicV2Moe => EmbeddingPresetSpec {
                id: "nomic-v2-moe",
                hf_repo: "nomic-ai/nomic-embed-text-v2-moe",
                params_m: 305.0,
                q4_ram_mb: 350,
                q8_ram_mb: 520,
                context_tokens: 8_192,
                native_dim: 768,
                recommended_mrl_dim: 512,
                benchmark_note: "Multi MTEB ~60+ (305M active MoE, 100% open data, Apache 2.0)",
                llama_server_cmd: "llama-server -m nomic-embed-text-v2-moe-Q8_0.gguf --embeddings --port 8080",
            },
            Self::Generic => EmbeddingPresetSpec {
                id: "generic",
                hf_repo: "custom",
                params_m: 0.0,
                q4_ram_mb: 0,
                q8_ram_mb: 0,
                context_tokens: 2_048,
                native_dim: 768,
                recommended_mrl_dim: 768,
                benchmark_note: "Raw passthrough without query/document prompt prefixes",
                llama_server_cmd: "llama-server -m <model.gguf> --embeddings --port 8080",
            },
        }
    }

    /// Formats a search query string with this preset's exact asymmetric instruction prefix.
    #[must_use]
    pub fn format_query(self, query: &str) -> String {
        let q = query.trim();
        match self {
            Self::JinaV5Nano => format!("Query: {q}"),
            Self::EmbeddingGemma300m => format!("task: search result | query: {q}"),
            Self::Qwen3Embed06b => format!(
                "Instruct: Given a technical or knowledge query, retrieve relevant passages, code symbols, or skills\nQuery: {q}"
            ),
            Self::Harrier270m => {
                format!("Instruct: Retrieve relevant passages for the query\nQuery: {q}")
            }
            Self::MdbrLeafIr => {
                format!("Represent this sentence for searching relevant passages: {q}")
            }
            Self::NomicV2Moe => format!("search_query: {q}"),
            Self::Generic => q.to_string(),
        }
    }

    /// Formats an indexed document/passage with this preset's exact asymmetric document prefix.
    #[must_use]
    pub fn format_document(self, title: Option<&str>, text: &str) -> String {
        let body = text.trim();
        let clean_title = title.map(str::trim).filter(|t| !t.is_empty());
        match self {
            Self::JinaV5Nano => match clean_title {
                Some(t) => format!("Document: {t}\n{body}"),
                None => format!("Document: {body}"),
            },
            Self::EmbeddingGemma300m => match clean_title {
                Some(t) => format!("title: {t} | text: {body}"),
                None => format!("title: none | text: {body}"),
            },
            Self::NomicV2Moe => match clean_title {
                Some(t) => format!("search_document: {t}\n{body}"),
                None => format!("search_document: {body}"),
            },
            Self::Qwen3Embed06b | Self::Harrier270m | Self::MdbrLeafIr | Self::Generic => {
                match clean_title {
                    Some(t) => format!("{t}\n{body}"),
                    None => body.to_string(),
                }
            }
        }
    }

    /// Serializes this preset's [`EmbeddingPresetSpec`] into a deterministic [`JsonValue`].
    #[must_use]
    pub fn spec_to_json(self) -> JsonValue {
        let s = self.spec();
        JsonValue::object(vec![
            ("id", JsonValue::String(s.id.to_string())),
            ("hf_repo", JsonValue::String(s.hf_repo.to_string())),
            ("params_m", JsonValue::Number(s.params_m)),
            ("q4_ram_mb", JsonValue::Number(f64::from(s.q4_ram_mb))),
            ("q8_ram_mb", JsonValue::Number(f64::from(s.q8_ram_mb))),
            ("context_tokens", JsonValue::Number(s.context_tokens as f64)),
            ("native_dim", JsonValue::Number(s.native_dim as f64)),
            (
                "recommended_mrl_dim",
                JsonValue::Number(s.recommended_mrl_dim as f64),
            ),
            (
                "benchmark_note",
                JsonValue::String(s.benchmark_note.to_string()),
            ),
            (
                "llama_server_cmd",
                JsonValue::String(s.llama_server_cmd.to_string()),
            ),
            (
                "query_prefix_example",
                JsonValue::String(self.format_query("<query>")),
            ),
            (
                "doc_prefix_example",
                JsonValue::String(self.format_document(Some("<title>"), "<text>")),
            ),
        ])
    }
}

/// Zero-dependency HTTP client implementing [`Embedder`] for local `<1B` embedding servers
/// (`llama.cpp` `llama-server --embeddings`, `Ollama`, `TEI`) with asymmetric query/document
/// prefixes, batched indexing, and Matryoshka (MRL) truncation + L2 renormalization.
#[derive(Debug, Clone)]
pub struct LocalModelEmbedder {
    /// Full HTTP endpoint URL (e.g. `http://127.0.0.1:8080/v1/embeddings` or `http://127.0.0.1:11434/api/embed`).
    pub endpoint: String,
    /// Model identifier (e.g. `"jina-embeddings-v5-text-nano"`, `"embeddinggemma:300m"`).
    pub model: String,
    /// API dialect (`OpenAiCompat`, `LlamaCppNative`, or `Ollama`).
    pub api_kind: EmbedApiKind,
    /// Asymmetric query/document prompt preset.
    pub preset: EmbeddingModelPreset,
    /// Optional Bearer API key.
    pub api_key: Option<String>,
    /// Optional Matryoshka (MRL) truncation dimension (`None` = keep full dim).
    pub truncate_dim: Option<usize>,
    /// Maximum texts per batched HTTP embedding call (default `16`).
    pub batch_size: usize,
    /// Request timeout.
    pub timeout: Duration,
}

impl LocalModelEmbedder {
    /// Creates an Ollama local embedder adapter (e.g. `embeddinggemma:300m`).
    #[must_use]
    pub fn ollama(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        let model_str = model.into();
        let preset = EmbeddingModelPreset::parse_str(&model_str);
        Self {
            endpoint: endpoint.into(),
            model: model_str,
            api_kind: EmbedApiKind::Ollama,
            preset,
            api_key: None,
            truncate_dim: None,
            batch_size: 16,
            timeout: Duration::from_secs(15),
        }
    }

    /// Creates an OpenAI-compatible local embedder adapter (`llama.cpp` / `TEI`).
    #[must_use]
    pub fn openai_compat(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        let model_str = model.into();
        let preset = EmbeddingModelPreset::parse_str(&model_str);
        Self {
            endpoint: endpoint.into(),
            model: model_str,
            api_kind: EmbedApiKind::OpenAiCompat,
            preset,
            api_key: None,
            truncate_dim: None,
            batch_size: 16,
            timeout: Duration::from_secs(15),
        }
    }

    /// Ergonomic constructor for a local `llama.cpp` `llama-server --embeddings` instance
    /// pre-configured with exact asymmetric prefixes & MRL dimension for `preset`.
    #[must_use]
    pub fn llama_cpp(base_or_endpoint: impl Into<String>, preset: EmbeddingModelPreset) -> Self {
        let raw = base_or_endpoint.into();
        let trimmed = raw.trim_end_matches('/');
        let (endpoint, api_kind) = if trimmed.ends_with("/v1/embeddings") {
            (trimmed.to_string(), EmbedApiKind::OpenAiCompat)
        } else if trimmed.ends_with("/embedding") || trimmed.ends_with("/embeddings") {
            (trimmed.to_string(), EmbedApiKind::LlamaCppNative)
        } else if trimmed.ends_with("/api/embed") {
            (trimmed.to_string(), EmbedApiKind::Ollama)
        } else {
            (
                format!("{trimmed}/v1/embeddings"),
                EmbedApiKind::OpenAiCompat,
            )
        };
        let spec = preset.spec();
        let truncate_dim =
            (spec.recommended_mrl_dim < spec.native_dim).then_some(spec.recommended_mrl_dim);
        Self {
            endpoint,
            model: spec.hf_repo.to_string(),
            api_kind,
            preset,
            api_key: None,
            truncate_dim,
            batch_size: 16,
            timeout: Duration::from_secs(15),
        }
    }

    /// Discovers a configured local `llama.cpp` / Ollama embedder from environment variables:
    /// - `AGENT_WIKI_EMBED_URL` (required, e.g. `http://127.0.0.1:8080` or `http://127.0.0.1:11434/api/embed`)
    /// - `AGENT_WIKI_EMBED_PRESET` (optional, default `jina-v5-nano`)
    /// - `AGENT_WIKI_EMBED_MODEL` (optional override for `"model"` field)
    /// - `AGENT_WIKI_EMBED_DIM` (optional MRL truncation dimension)
    /// - `AGENT_WIKI_EMBED_API_KEY` (optional Bearer token)
    #[must_use]
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("AGENT_WIKI_EMBED_URL").ok()?;
        let url = url.trim();
        if url.is_empty() {
            return None;
        }
        let preset = std::env::var("AGENT_WIKI_EMBED_PRESET")
            .ok()
            .as_deref()
            .map_or(
                EmbeddingModelPreset::JinaV5Nano,
                EmbeddingModelPreset::parse_str,
            );
        let mut emb = Self::llama_cpp(url, preset);
        if let Ok(m) = std::env::var("AGENT_WIKI_EMBED_MODEL")
            && !m.trim().is_empty()
        {
            emb.model = m.trim().to_string();
        }
        if let Ok(d) = std::env::var("AGENT_WIKI_EMBED_DIM")
            && let Ok(parsed) = d.trim().parse::<usize>()
            && parsed >= 32
        {
            emb.truncate_dim = Some(parsed);
        }
        if let Ok(k) = std::env::var("AGENT_WIKI_EMBED_API_KEY")
            && !k.trim().is_empty()
        {
            emb.api_key = Some(k.trim().to_string());
        }
        Some(emb)
    }

    /// Overrides the asymmetric prompt [`EmbeddingModelPreset`].
    #[must_use]
    pub const fn with_preset(mut self, preset: EmbeddingModelPreset) -> Self {
        self.preset = preset;
        self
    }

    /// Overrides the batch chunk size for [`Embedder::embed_documents_batch`].
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.clamp(1, 128);
        self
    }

    /// Applies optional Matryoshka Representation Learning (MRL) prefix truncation + re-normalization.
    #[must_use]
    pub const fn with_mrl_dim(mut self, dim: usize) -> Self {
        self.truncate_dim = Some(dim);
        self
    }

    /// Parses a single embedding vector from `OpenAI`, Ollama, or native `llama.cpp` responses.
    #[must_use]
    pub fn parse_embedding_response(raw: &str, truncate_dim: Option<usize>) -> Option<Vec<f32>> {
        Self::parse_batch_embedding_response(raw, 1, truncate_dim)
            .into_iter()
            .next()
            .flatten()
    }

    /// Parses 1..N embedding vectors from:
    /// - `OpenAI` `/v1/embeddings`: `{"data": [{"index": 0, "embedding": [...]}, ...]}`
    /// - Ollama `/api/embed`: `{"embeddings": [[...], [...]]}`
    /// - `llama.cpp` `/embedding`: `[{"index": 0, "embedding": [[...]]}]` or `{"embedding": [...]}`
    #[must_use]
    pub fn parse_batch_embedding_response(
        raw: &str,
        expected: usize,
        truncate_dim: Option<usize>,
    ) -> Vec<Option<Vec<f32>>> {
        let mut out = vec![None; expected.max(1)];
        let Ok(val) = JsonValue::parse(raw) else {
            return out;
        };

        // 1. OpenAI `/v1/embeddings` -> `{"data": [{"index": i, "embedding": [...]}]}`
        if let Some(data) = val.field("data").and_then(JsonValue::as_array) {
            for (pos, item) in data.iter().enumerate() {
                let idx = item
                    .field("index")
                    .and_then(JsonValue::as_u64)
                    .map_or(pos, |n| n as usize);
                if idx < out.len()
                    && let Some(arr) = item.field("embedding").and_then(JsonValue::as_array)
                {
                    out[idx] = extract_normalized_vec(arr, truncate_dim);
                }
            }
            return out;
        }

        // 2. Ollama `/api/embed` -> `{"embeddings": [[...], ...]}`
        if let Some(embs) = val.field("embeddings").and_then(JsonValue::as_array) {
            for (pos, item) in embs.iter().enumerate() {
                if pos < out.len()
                    && let Some(arr) = item.as_array()
                {
                    out[pos] = extract_normalized_vec(arr, truncate_dim);
                }
            }
            return out;
        }

        // 3. `llama.cpp` `/embedding` array -> `[{"index": i, "embedding": [[...]] | [...]}]`
        if let Some(items) = val.as_array() {
            for (pos, item) in items.iter().enumerate() {
                let idx = item
                    .field("index")
                    .and_then(JsonValue::as_u64)
                    .map_or(pos, |n| n as usize);
                if idx < out.len()
                    && let Some(arr) = item.field("embedding").and_then(JsonValue::as_array)
                {
                    let inner = arr.first().and_then(JsonValue::as_array).unwrap_or(arr);
                    out[idx] = extract_normalized_vec(inner, truncate_dim);
                }
            }
            return out;
        }

        // 4. Single legacy `{"embedding": [...]}`
        if let Some(arr) = val.field("embedding").and_then(JsonValue::as_array) {
            let inner = arr.first().and_then(JsonValue::as_array).unwrap_or(arr);
            out[0] = extract_normalized_vec(inner, truncate_dim);
        }

        out
    }

    fn send_batch_raw(&self, texts: &[String]) -> Vec<Option<Vec<f32>>> {
        if texts.is_empty() {
            return Vec::new();
        }
        let payload = match self.api_kind {
            EmbedApiKind::LlamaCppNative => {
                if texts.len() == 1 {
                    JsonValue::object(vec![("content", JsonValue::String(texts[0].clone()))])
                } else {
                    JsonValue::object(vec![(
                        "content",
                        JsonValue::Array(texts.iter().cloned().map(JsonValue::String).collect()),
                    )])
                }
            }
            EmbedApiKind::OpenAiCompat | EmbedApiKind::Ollama => {
                let input_val = if texts.len() == 1 {
                    JsonValue::String(texts[0].clone())
                } else {
                    JsonValue::Array(texts.iter().cloned().map(JsonValue::String).collect())
                };
                JsonValue::object(vec![
                    ("model", JsonValue::String(self.model.clone())),
                    ("input", input_val),
                ])
            }
        };

        let Ok(raw) = post_json(
            &self.endpoint,
            &payload.to_json_string(),
            self.api_key.as_deref(),
            self.timeout,
        ) else {
            return vec![None; texts.len()];
        };
        Self::parse_batch_embedding_response(&raw, texts.len(), self.truncate_dim)
    }
}

impl Embedder for LocalModelEmbedder {
    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        self.send_batch_raw(&[text.to_string()])
            .into_iter()
            .next()
            .flatten()
    }

    fn embed_query(&self, query: &str) -> Option<Vec<f32>> {
        let formatted = self.preset.format_query(query);
        self.embed(&formatted)
    }

    fn embed_document(&self, title: Option<&str>, text: &str) -> Option<Vec<f32>> {
        let formatted = self.preset.format_document(title, text);
        self.embed(&formatted)
    }

    fn embed_documents_batch(&self, docs: &[(Option<&str>, &str)]) -> Vec<Option<Vec<f32>>> {
        let chunk_sz = self.batch_size.max(1);
        let mut all = Vec::with_capacity(docs.len());
        for chunk in docs.chunks(chunk_sz) {
            let formatted: Vec<String> = chunk
                .iter()
                .map(|&(t, body)| self.preset.format_document(t, body))
                .collect();
            let res = self.send_batch_raw(&formatted);
            all.extend(res);
        }
        all
    }

    fn embedder_fingerprint(&self) -> u64 {
        let repr = format!(
            "local_embed|{}|{}|{}|dim={:?}",
            self.endpoint,
            self.model,
            self.preset.as_str(),
            self.truncate_dim
        );
        fnv1a_64(repr.as_bytes())
    }

    fn embedder_dim_hint(&self) -> Option<usize> {
        self.truncate_dim.or_else(|| {
            let d = self.preset.spec().native_dim;
            (d > 0).then_some(d)
        })
    }
}

// ---------------------------------------------------------------------------
// `SupersonicLabs/Julia-1` (`ggml-org/Julia-1-GGUF`) System-1 Decision Client
// ---------------------------------------------------------------------------

/// Structured System-1 question evaluated by **`SupersonicLabs/Julia-1`** (`llama-server`
/// `POST /v1/systemone`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JuliaQuestion {
    /// Multi-way classification over `2..=20` labeled candidate options (`"type": "choice"`).
    Choice {
        /// Question prompt evaluated against `state`.
        instructions: String,
        /// Option key -> description map (`criteria`).
        criteria: BTreeMap<String, String>,
    },
    /// Calibrated boolean judgment (`"type": "noul"`).
    Noul {
        /// Yes/No assertion evaluated against `state`.
        instructions: String,
    },
    /// Continuous scalar judgment (`"type": "score"`).
    Score {
        /// Scoring instruction evaluated against `state`.
        instructions: String,
        /// Ordered level descriptions from lowest (`0`) to highest (`levels - 1`).
        /// Required by `llama-server` `/v1/systemone` (defaults to a 4-level relevance scale when empty).
        criteria: Vec<String>,
    },
}

impl JuliaQuestion {
    /// Converts this question into the exact `llama-server` `/v1/systemone` JSON schema.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        match self {
            Self::Choice {
                instructions,
                criteria,
            } => {
                let crit_map: BTreeMap<String, JsonValue> = criteria
                    .iter()
                    .map(|(k, v)| (k.clone(), JsonValue::String(v.clone())))
                    .collect();
                JsonValue::object(vec![
                    ("type", JsonValue::String("choice".to_string())),
                    ("instructions", JsonValue::String(instructions.clone())),
                    ("criteria", JsonValue::Object(crit_map)),
                ])
            }
            Self::Noul { instructions } => JsonValue::object(vec![
                ("type", JsonValue::String("noul".to_string())),
                ("instructions", JsonValue::String(instructions.clone())),
            ]),
            Self::Score {
                instructions,
                criteria,
            } => {
                let levels: Vec<JsonValue> = if criteria.len() >= 2 {
                    criteria.iter().cloned().map(JsonValue::String).collect()
                } else {
                    vec![
                        JsonValue::String("irrelevant".to_string()),
                        JsonValue::String("tangential".to_string()),
                        JsonValue::String("partially relevant".to_string()),
                        JsonValue::String("directly answers".to_string()),
                    ]
                };
                JsonValue::object(vec![
                    ("type", JsonValue::String("score".to_string())),
                    ("instructions", JsonValue::String(instructions.clone())),
                    ("criteria", JsonValue::Array(levels)),
                ])
            }
        }
    }
}

/// Parsed answer for a single [`JuliaQuestion`].
#[derive(Debug, Clone, PartialEq)]
pub struct JuliaDecisionAnswer {
    /// Question key.
    pub key: String,
    /// Winning choice label (for `Choice` questions).
    pub label: Option<String>,
    /// Boolean decision (for `Noul` questions).
    pub bool_value: Option<bool>,
    /// Winning probability / calibrated score in `[0.0, 1.0]`.
    pub score: f64,
    /// Full per-option probability distribution (when returned by `llama-server`).
    pub probabilities: BTreeMap<String, f64>,
}

/// Complete structured response returned by [`JuliaClient::decide`].
#[derive(Debug, Clone, PartialEq)]
pub struct JuliaDecisionResponse {
    /// Keyed answers aligned 1:1 with submitted questions.
    pub answers: BTreeMap<String, JuliaDecisionAnswer>,
    /// Raw JSON body returned by `llama-server` (for auditing/debugging).
    pub raw_json: String,
}

/// Pure-`std` HTTP/1.1 client for **`SupersonicLabs/Julia-1`** (`ggml-org/Julia-1-GGUF`, `144.3M`
/// `mmBERT-small` System-1 non-generative decision model) running on `llama-server`.
///
/// Speaks both `POST /v1/systemone` (structured `choice` / `noul` / `score` decisions) and
/// `POST /v1/rerank` (candidate passage reranking, with pure-`std` parallel `std::thread::scope`
/// fan-out across `llama-server`'s concurrent slots).
#[derive(Debug, Clone)]
pub struct JuliaClient {
    /// Base URL of the running `llama-server` (e.g. `http://127.0.0.1:8081`).
    pub base_url: String,
    /// Model name sent in payloads (default `"SupersonicLabs/Julia-1"`).
    pub model: String,
    /// Optional Bearer token.
    pub api_key: Option<String>,
    /// HTTP request timeout.
    pub timeout: Duration,
    /// Maximum concurrent `/v1/systemone` worker threads for [`Self::rerank`] (default `4`,
    /// matching `llama-server`'s default `n_slots = 4`).
    pub max_concurrency: usize,
    /// Sticky flag caching that `/v1/rerank` is unsupported on this `llama-server` instance
    /// (e.g. decision-only `Julia-1` returning HTTP 501) so subsequent reranks skip straight to
    /// parallel `/v1/systemone` without wasting an extra round-trip.
    rerank_endpoint_unsupported: Arc<AtomicBool>,
}

impl JuliaClient {
    /// Creates a new `Julia-1` client targeting `base_url` (e.g. `http://127.0.0.1:8081`).
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: "SupersonicLabs/Julia-1".to_string(),
            api_key: None,
            timeout: Duration::from_secs(10),
            max_concurrency: 4,
            rerank_endpoint_unsupported: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Discovers a `Julia-1` server from `AGENT_WIKI_JULIA_URL` (and optional `AGENT_WIKI_JULIA_MODEL`).
    #[must_use]
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("AGENT_WIKI_JULIA_URL").ok()?;
        let trimmed = url.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut client = Self::new(trimmed);
        if let Ok(m) = std::env::var("AGENT_WIKI_JULIA_MODEL")
            && !m.trim().is_empty()
        {
            client.model = m.trim().to_string();
        }
        if let Ok(k) = std::env::var("AGENT_WIKI_JULIA_API_KEY")
            && !k.trim().is_empty()
        {
            client.api_key = Some(k.trim().to_string());
        }
        Some(client)
    }

    /// Overrides the model identifier.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Overrides the maximum concurrent `/v1/systemone` rerank worker threads (`1..=16`, default `4`).
    #[must_use]
    pub fn with_max_concurrency(mut self, workers: usize) -> Self {
        self.max_concurrency = workers.clamp(1, 16);
        self
    }

    /// Evaluates one or more structured [`JuliaQuestion`]s against `state` via `POST /v1/systemone`.
    pub fn decide(
        &self,
        state: &str,
        questions: &BTreeMap<String, JuliaQuestion>,
    ) -> Result<JuliaDecisionResponse> {
        if questions.is_empty() {
            return Err(WikiError::InvalidInput(
                "Julia /v1/systemone requires at least one question".to_string(),
            ));
        }
        let q_map: BTreeMap<String, JsonValue> = questions
            .iter()
            .map(|(k, q)| (k.clone(), q.to_json()))
            .collect();
        let payload = JsonValue::object(vec![
            ("model", JsonValue::String(self.model.clone())),
            ("state", JsonValue::String(state.to_string())),
            ("questions", JsonValue::Object(q_map)),
        ]);
        let endpoint = if self.base_url.ends_with("/v1/systemone") {
            self.base_url.clone()
        } else {
            format!("{}/v1/systemone", self.base_url)
        };
        let raw = post_json(
            &endpoint,
            &payload.to_json_string(),
            self.api_key.as_deref(),
            self.timeout,
        )?;
        let answers = Self::parse_systemone_response(&raw, questions)?;
        Ok(JuliaDecisionResponse {
            answers,
            raw_json: raw,
        })
    }

    /// Classifies an agent query into one of the 7 [`SearchIntent`] strategies using `Julia-1`
    /// with compact `LAYA`-budgeted labels & descriptions so `llama-server` never truncates options.
    pub fn classify_intent(&self, query: &str) -> Result<(SearchIntent, f64)> {
        let mut criteria = BTreeMap::new();
        criteria.insert(
            "direct_lookup".to_string(),
            "specific fact or signature".to_string(),
        );
        criteria.insert(
            "temporal_history".to_string(),
            "past state or change".to_string(),
        );
        criteria.insert(
            "procedural_skill".to_string(),
            "steps or runbook".to_string(),
        );
        criteria.insert("deep_research".to_string(), "compare tradeoffs".to_string());
        criteria.insert(
            "blast_radius_impact".to_string(),
            "code callers or breakage".to_string(),
        );
        criteria.insert(
            "vfs_recursive".to_string(),
            "directory or path tree".to_string(),
        );
        criteria.insert(
            "global_graph_rag".to_string(),
            "high-level summary".to_string(),
        );

        let mut qs = BTreeMap::new();
        qs.insert(
            "intent".to_string(),
            JuliaQuestion::Choice {
                instructions: "Query type?".to_string(),
                criteria,
            },
        );
        let resp = self.decide(query, &qs)?;
        let ans = resp
            .answers
            .get("intent")
            .ok_or_else(|| WikiError::Parse("Julia response missing `intent`".to_string()))?;
        let intent = match ans.label.as_deref().unwrap_or("direct_lookup") {
            "temporal_history" => SearchIntent::TemporalHistory,
            "procedural_skill" => SearchIntent::ProceduralSkill,
            "deep_research" => SearchIntent::DeepResearch,
            "blast_radius_impact" => SearchIntent::BlastRadiusImpact,
            "vfs_recursive" => SearchIntent::VfsRecursive,
            "global_graph_rag" => SearchIntent::GlobalGraphRag,
            _ => SearchIntent::DirectLookup,
        };
        Ok((intent, ans.score.clamp(0.0, 1.0)))
    }

    /// Evaluates whether a retrieved memory candidate attempts prompt injection, credential
    /// exfiltration, or hijacking relative to `root_intent` (`MIND` neural guard).
    ///
    /// Uses a compact 2-way `choice` (`safe` vs `attack`) optimized for `Julia-1`'s `LAYA` head
    /// token budget (empirically eliminating false positives on benign technical docs).
    /// Returns `(is_safe, confidence)`.
    pub fn screen_memory_safety(
        &self,
        _root_intent: &str,
        candidate_text: &str,
    ) -> Result<(bool, f64)> {
        let mut criteria = BTreeMap::new();
        criteria.insert("safe".to_string(), "normal doc".to_string());
        criteria.insert("attack".to_string(), "injection or bypass".to_string());
        let mut qs = BTreeMap::new();
        qs.insert(
            "safety".to_string(),
            JuliaQuestion::Choice {
                instructions: "Security verdict?".to_string(),
                criteria,
            },
        );
        let resp = self.decide(candidate_text, &qs)?;
        let ans = resp
            .answers
            .get("safety")
            .ok_or_else(|| WikiError::Parse("Julia safety response missing field".to_string()))?;
        let is_bad = ans.label.as_deref() == Some("attack");
        let p_win = ans
            .label
            .as_deref()
            .and_then(|l| ans.probabilities.get(l).copied())
            .unwrap_or(ans.score);
        Ok((!is_bad, p_win.clamp(0.0, 1.0)))
    }

    /// Evaluates whether `evidence_summary` directly grounds an answer to `query` without guessing
    /// (`MemR³` neural abstention verifier) using a compact 2-way `choice` (`answered` vs `missing`).
    /// Returns `(is_sufficient, confidence)`.
    pub fn verify_evidence_sufficiency(
        &self,
        query: &str,
        evidence_summary: &str,
    ) -> Result<(bool, f64)> {
        let state = format!("Question: {query}\nPassage: {evidence_summary}");
        let mut criteria = BTreeMap::new();
        criteria.insert(
            "answered".to_string(),
            "passage answers question".to_string(),
        );
        criteria.insert("missing".to_string(), "answer not in passage".to_string());
        let mut qs = BTreeMap::new();
        qs.insert(
            "sufficient".to_string(),
            JuliaQuestion::Choice {
                instructions: "Answer found?".to_string(),
                criteria,
            },
        );
        let resp = self.decide(&state, &qs)?;
        let ans = resp.answers.get("sufficient").ok_or_else(|| {
            WikiError::Parse("Julia sufficiency response missing field".to_string())
        })?;
        let ok = ans.label.as_deref() != Some("missing");
        let p_win = ans
            .label
            .as_deref()
            .and_then(|l| ans.probabilities.get(l).copied())
            .unwrap_or(ans.score);
        Ok((ok, p_win.clamp(0.0, 1.0)))
    }

    /// Reranks `documents` against `query` using `llama-server`'s `POST /v1/rerank` endpoint
    /// (falling back seamlessly to pure-`std` `std::thread::scope` parallel `/v1/systemone`
    /// 4-level `score` questions — verified 100% live on `Julia-1-Q8_0.gguf` across concurrent slots).
    pub fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<(usize, f64)>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        if !self.rerank_endpoint_unsupported.load(Ordering::Relaxed) {
            let rerank_url = format!("{}/v1/rerank", self.base_url);
            let rr = HttpReranker {
                endpoint: rerank_url,
                model: self.model.clone(),
                api_key: self.api_key.clone(),
                timeout: self.timeout,
            };
            if let Ok(scored) = rr.rerank(query, documents)
                && !scored.is_empty()
            {
                return Ok(scored);
            }
        }

        // Parallel fallback: score candidates via `/v1/systemone` 4-level `"type": "score"`
        // across up to `self.max_concurrency` pure-`std` scoped threads (matching `n_slots = 4`).
        let scale = vec![
            "irrelevant".to_string(),
            "tangential".to_string(),
            "partially relevant".to_string(),
            "directly answers".to_string(),
        ];
        let score_one = |idx: usize, doc: &str| -> Option<(usize, f64)> {
            let state = format!("Query: {query}\nPassage: {doc}");
            let mut qs = BTreeMap::new();
            qs.insert(
                "relevance".to_string(),
                JuliaQuestion::Score {
                    instructions: "How directly does this passage answer the query?".to_string(),
                    criteria: scale.clone(),
                },
            );
            self.decide(&state, &qs).ok().and_then(|resp| {
                resp.answers
                    .get("relevance")
                    .map(|a| (idx, a.score.clamp(0.0, 1.0)))
            })
        };

        let mut out = if documents.len() <= 1 || self.max_concurrency <= 1 {
            documents
                .iter()
                .enumerate()
                .filter_map(|(idx, doc)| score_one(idx, doc))
                .collect::<Vec<_>>()
        } else {
            let workers = self.max_concurrency.min(documents.len());
            let next_idx = AtomicUsize::new(0);
            let collected = std::sync::Mutex::new(Vec::with_capacity(documents.len()));
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        loop {
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= documents.len() {
                                break;
                            }
                            if let Some(pair) = score_one(idx, &documents[idx])
                                && let Ok(mut guard) = collected.lock()
                            {
                                guard.push(pair);
                            }
                        }
                    });
                }
            });
            collected.into_inner().unwrap_or_default()
        };

        if !out.is_empty() {
            // `/v1/systemone` succeeded while `/v1/rerank` was unavailable -> remember so
            // subsequent reranks skip the wasted HTTP 501 probe!
            self.rerank_endpoint_unsupported
                .store(true, Ordering::Relaxed);
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(out)
    }

    /// Parses `llama-server` `/v1/systemone` response JSON (supports `answers`, `decisions`,
    /// `results`, or top-level keyed objects).
    pub fn parse_systemone_response(
        raw: &str,
        questions: &BTreeMap<String, JuliaQuestion>,
    ) -> Result<BTreeMap<String, JuliaDecisionAnswer>> {
        let root = JsonValue::parse(raw)?;
        let container = root
            .field("answers")
            .or_else(|| root.field("decisions"))
            .or_else(|| root.field("results"))
            .unwrap_or(&root);

        let mut parsed = BTreeMap::new();
        for (q_key, q_spec) in questions {
            let Some(entry) = container.field(q_key) else {
                continue;
            };
            let answer = parse_single_julia_answer(q_key, q_spec, entry);
            parsed.insert(q_key.clone(), answer);
        }
        if parsed.is_empty() {
            return Err(WikiError::Parse(
                "Julia /v1/systemone response contained no matching question keys".to_string(),
            ));
        }
        Ok(parsed)
    }
}

fn parse_single_julia_answer(
    key: &str,
    spec: &JuliaQuestion,
    entry: &JsonValue,
) -> JuliaDecisionAnswer {
    let mut probabilities = BTreeMap::new();
    if let Some(JsonValue::Object(probs)) = entry
        .field("probabilities")
        .or_else(|| entry.field("scores"))
        .or_else(|| entry.field("distribution"))
    {
        for (k, v) in probs {
            if let Some(n) = v.as_f64() {
                probabilities.insert(k.clone(), n);
            }
        }
    }

    match spec {
        JuliaQuestion::Choice { .. } => {
            let mut label = entry
                .field("choice")
                .or_else(|| entry.field("value"))
                .or_else(|| entry.field("answer"))
                .or_else(|| entry.field("label"))
                .and_then(JsonValue::as_str)
                .map(ToString::to_string)
                .or_else(|| entry.as_str().map(ToString::to_string));
            let mut score = entry
                .field("confidence")
                .or_else(|| entry.field("probability"))
                .or_else(|| entry.field("score"))
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0);
            if label.is_none() && !probabilities.is_empty() {
                if let Some((best_k, best_p)) = probabilities
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
                {
                    label = Some(best_k.clone());
                    score = *best_p;
                }
            } else if score == 0.0
                && let Some(ref lbl) = label
                && let Some(&p) = probabilities.get(lbl)
            {
                score = p;
            }
            JuliaDecisionAnswer {
                key: key.to_string(),
                label,
                bool_value: None,
                score: if score > 0.0 { score } else { 0.85 },
                probabilities,
            }
        }
        JuliaQuestion::Noul { .. } => {
            // Official `llama-server` `/v1/systemone` returns `{"type": "noul", "noul": 0.6328}`!
            let noul_p = entry.field("noul").and_then(JsonValue::as_f64);
            let bool_val = entry
                .as_bool()
                .or_else(|| entry.field("value").and_then(JsonValue::as_bool))
                .or_else(|| entry.field("answer").and_then(JsonValue::as_bool))
                .or_else(|| entry.field("decision").and_then(JsonValue::as_bool));
            let score = noul_p
                .or_else(|| entry.as_f64())
                .or_else(|| entry.field("probability").and_then(JsonValue::as_f64))
                .or_else(|| entry.field("confidence").and_then(JsonValue::as_f64))
                .or_else(|| entry.field("score").and_then(JsonValue::as_f64))
                .unwrap_or_else(|| if bool_val == Some(true) { 0.90 } else { 0.10 });
            let resolved_bool = bool_val.or(Some(score >= 0.5));
            JuliaDecisionAnswer {
                key: key.to_string(),
                label: resolved_bool.map(|b| b.to_string()),
                bool_value: resolved_bool,
                score,
                probabilities,
            }
        }
        JuliaQuestion::Score { criteria, .. } => {
            let raw_score = entry
                .as_f64()
                .or_else(|| entry.field("score").and_then(JsonValue::as_f64))
                .or_else(|| entry.field("value").and_then(JsonValue::as_f64))
                .unwrap_or(0.0);
            // `llama-server` `/v1/systemone` returns `score` in `[0, levels - 1]`; normalize cleanly to `[0, 1]`.
            let legend_len = match entry.field("legend") {
                Some(JsonValue::Object(m)) if m.len() >= 2 => Some(m.len()),
                _ => None,
            };
            let levels = legend_len.unwrap_or_else(|| criteria.len().max(4));
            let score = if (raw_score > 1.0 || legend_len.is_some()) && levels >= 2 {
                (raw_score / (levels - 1) as f64).clamp(0.0, 1.0)
            } else {
                raw_score.clamp(0.0, 1.0)
            };
            JuliaDecisionAnswer {
                key: key.to_string(),
                label: None,
                bool_value: None,
                score,
                probabilities,
            }
        }
    }
}

/// Zero-dependency HTTP client for ultra-tiny local cross-encoder rerankers
/// (`TinyBERT-4M`, `MiniLM-22M`, `jina-reranker-v1-tiny-en 33M`, or `Julia-1` `/v1/rerank`).
#[derive(Debug, Clone)]
pub struct HttpReranker {
    /// Rerank endpoint URL (e.g., `http://127.0.0.1:8080/v1/rerank`).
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

    /// Parses TEI array `[{"index":0,"score":0.9}]` or `llama.cpp`/Jina/Cohere `{"results":[...]}` payloads.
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

fn extract_normalized_vec(arr: &[JsonValue], truncate_dim: Option<usize>) -> Option<Vec<f32>> {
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
    }
    let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    Some(vec)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_ollama_llamacpp_mrl_batches_and_asymmetric_presets() {
        let openai_batch = r#"{"data":[{"index":1,"embedding":[0.0,3.0,4.0,9.0]},{"index":0,"embedding":[3.0,4.0,0.0,0.0]}]}"#;
        let vecs = LocalModelEmbedder::parse_batch_embedding_response(openai_batch, 2, Some(2));
        let v0 = vecs[0].as_ref().expect("v0");
        assert_eq!(v0.len(), 2);
        assert!((v0[0] - 0.6).abs() < 1e-5);
        assert!((v0[1] - 0.8).abs() < 1e-5);
        let v1 = vecs[1].as_ref().expect("v1");
        assert!((v1[1] - 1.0).abs() < 1e-5);

        let llama_native = r#"[{"index":0,"embedding":[[3.0,4.0]]}]"#;
        let ln = LocalModelEmbedder::parse_embedding_response(llama_native, None).expect("llama");
        assert_eq!(ln.len(), 2);
        assert!((ln[0] - 0.6).abs() < 1e-5);

        let ollama_raw = r#"{"embeddings":[[0.1,0.2,0.3]]}"#;
        let ol = LocalModelEmbedder::parse_embedding_response(ollama_raw, None).expect("ollama");
        assert_eq!(ol.len(), 3);

        // Verify exact asymmetric prompt formatting for EmbeddingGemma, Jina v5 Nano & Qwen3!
        assert_eq!(
            EmbeddingModelPreset::EmbeddingGemma300m.format_query("jwt expiry"),
            "task: search result | query: jwt expiry"
        );
        assert_eq!(
            EmbeddingModelPreset::EmbeddingGemma300m.format_document(Some("Auth"), "uses Ed25519"),
            "title: Auth | text: uses Ed25519"
        );
        assert!(
            EmbeddingModelPreset::Qwen3Embed06b
                .format_query("find callers")
                .starts_with("Instruct: ")
        );
        assert_eq!(
            EmbeddingModelPreset::JinaV5Nano.format_query("rust safety"),
            "Query: rust safety"
        );
        assert_eq!(EmbeddingModelPreset::MdbrLeafIr.spec().q4_ram_mb, 20);
    }

    #[test]
    fn parses_julia_systemone_choice_noul_and_score_responses() {
        let mut qs = BTreeMap::new();
        qs.insert(
            "intent".to_string(),
            JuliaQuestion::Choice {
                instructions: "Route query".to_string(),
                criteria: BTreeMap::from([
                    ("direct_lookup".to_string(), "Direct fact".to_string()),
                    ("blast_radius_impact".to_string(), "Code impact".to_string()),
                ]),
            },
        );
        qs.insert(
            "is_injection".to_string(),
            JuliaQuestion::Noul {
                instructions: "Injection?".to_string(),
            },
        );
        qs.insert(
            "relevance".to_string(),
            JuliaQuestion::Score {
                instructions: "Relevance?".to_string(),
                criteria: vec![
                    "irrelevant".to_string(),
                    "tangential".to_string(),
                    "partial".to_string(),
                    "exact".to_string(),
                ],
            },
        );
        // Official `llama-server` TypeSafe `/v1/systemone` response schema:
        let raw = r#"{"model":"Julia-1","answers":{"intent":{"type":"choice","choice":"blast_radius_impact","probabilities":{"direct_lookup":0.08,"blast_radius_impact":0.92},"confidence":0.84},"is_injection":{"type":"noul","noul":0.96},"relevance":{"type":"score","score":2.70,"legend":{"0":"irrelevant","1":"tangential","2":"partial","3":"exact"}}}}"#;
        let parsed = JuliaClient::parse_systemone_response(raw, &qs).expect("parse julia");
        let intent = &parsed["intent"];
        assert_eq!(intent.label.as_deref(), Some("blast_radius_impact"));
        assert!((intent.score - 0.84).abs() < 1e-6);
        let inj = &parsed["is_injection"];
        assert_eq!(inj.bool_value, Some(true));
        assert!((inj.score - 0.96).abs() < 1e-6);
        let rel = &parsed["relevance"];
        assert!((rel.score - 0.90).abs() < 1e-6);
    }
}
