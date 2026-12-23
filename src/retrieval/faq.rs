//! First-Class Direct-Hit `FAQ` Registry (`netease-youdao/QAnything`-inspired `upload_faqs`,
//! 100% pure-`std` safe Rust).
//!
//! Bypasses destructive chunking completely for curated/verified `(question -> canonical_answer)`
//! pairs. When an incoming query exceeds the calibrated confidence floor (with strict numeric &
//! identifier conflict guards so `"port 8080"` never false-hits `"port 8081"`), retrieval
//! short-circuits in microseconds with exact zero-hallucination provenance.
//!
//! Also provides [`harvest_faqs_from_episodes`] to distill high-confidence recurring Q&A pairs
//! from verified successful execution episodes without duplicating existing FAQs.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::{EpisodeOutcome, HypergraphStore};
use crate::io::json::JsonValue;
use crate::model::{NodeId, Timestamp};
use crate::retrieval::tokenizer::{char_trigram_weights, sparse_cosine, tokenize};

/// Default minimum confidence score required for a direct-hit FAQ short-circuit.
pub const DEFAULT_FAQ_MIN_SCORE: f64 = 0.78;

/// Single curated or harvested `(question -> canonical_answer)` pair persisted in [`FaqRegistry`].
#[derive(Debug, Clone, PartialEq)]
pub struct FaqEntry {
    /// Stable canonical identifier/slug (e.g. `"faq-build-tool"`).
    pub id: String,
    /// Primary canonical question phrasing.
    pub question: String,
    /// Optional paraphrase variants that map to the same canonical answer.
    pub variants: Vec<String>,
    /// Exact verified canonical answer returned without chunking.
    pub answer: String,
    /// Semantic domain tags.
    pub tags: Vec<String>,
    /// Optional project scope isolation (`None` = global).
    pub project_scope: Option<String>,
    /// Provenance hypergraph node IDs backing this answer.
    pub source_nodes: Vec<NodeId>,
    /// Minimum match score in `[0.50, 1.0]` required to short-circuit.
    pub min_score: f64,
    /// Cumulative direct-hit counter.
    pub hit_count: u64,
    /// Creation timestamp.
    pub created_at: Timestamp,
    /// Last modification timestamp.
    pub updated_at: Timestamp,
    /// `true` for human/test-verified FAQs; `false` for auto-harvested drafts awaiting review.
    pub verified: bool,
}

impl FaqEntry {
    /// Creates a new verified FAQ entry with sensible defaults.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        question: impl Into<String>,
        answer: impl Into<String>,
        now: Timestamp,
    ) -> Self {
        let raw_id = id.into();
        let slug = canonical_faq_id(&raw_id);
        Self {
            id: if slug.is_empty() {
                "faq".to_string()
            } else {
                slug
            },
            question: question.into().trim().to_string(),
            variants: Vec::new(),
            answer: answer.into().trim().to_string(),
            tags: Vec::new(),
            project_scope: None,
            source_nodes: Vec::new(),
            min_score: DEFAULT_FAQ_MIN_SCORE,
            hit_count: 0,
            created_at: now,
            updated_at: now,
            verified: true,
        }
    }

    /// Attaches paraphrase variants.
    #[must_use]
    pub fn with_variants<I, S>(mut self, variants: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.variants = variants
            .into_iter()
            .map(|s| s.into().trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        self
    }

    /// Attaches domain tags.
    #[must_use]
    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tags = tags
            .into_iter()
            .map(|s| s.into().trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        self
    }

    /// Scopes this FAQ entry to a specific project identifier.
    #[must_use]
    pub fn with_project_scope(mut self, project_scope: impl Into<String>) -> Self {
        let s = project_scope.into().trim().to_ascii_lowercase();
        self.project_scope = if s.is_empty() || s == "global" {
            None
        } else {
            Some(s)
        };
        self
    }

    /// Attaches provenance hypergraph node IDs.
    #[must_use]
    pub fn with_source_nodes(mut self, nodes: Vec<NodeId>) -> Self {
        self.source_nodes = nodes;
        self
    }

    /// Sets the per-FAQ direct-hit confidence threshold clamped to `[0.50, 0.99]`.
    #[must_use]
    pub const fn with_min_score(mut self, min_score: f64) -> Self {
        self.min_score = min_score.clamp(0.50, 0.99);
        self
    }

    /// Marks whether this FAQ entry is verified (`true`) or an auto-harvested candidate (`false`).
    #[must_use]
    pub const fn with_verified(mut self, verified: bool) -> Self {
        self.verified = verified;
        self
    }

    /// Serializes this entry to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut fields = vec![
            ("id", JsonValue::String(self.id.clone())),
            ("question", JsonValue::String(self.question.clone())),
            (
                "variants",
                JsonValue::Array(
                    self.variants
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            ("answer", JsonValue::String(self.answer.clone())),
            (
                "tags",
                JsonValue::Array(self.tags.iter().cloned().map(JsonValue::String).collect()),
            ),
            (
                "source_nodes",
                JsonValue::Array(
                    self.source_nodes
                        .iter()
                        .map(|n| JsonValue::Number(n.raw() as f64))
                        .collect(),
                ),
            ),
            ("min_score", JsonValue::Number(self.min_score)),
            ("hit_count", JsonValue::Number(self.hit_count as f64)),
            (
                "created_at",
                JsonValue::Number(self.created_at.raw() as f64),
            ),
            (
                "updated_at",
                JsonValue::Number(self.updated_at.raw() as f64),
            ),
            ("verified", JsonValue::Bool(self.verified)),
        ];
        if let Some(ref ps) = self.project_scope {
            fields.push(("project_scope", JsonValue::String(ps.clone())));
        }
        JsonValue::object(fields)
    }

    /// Deserializes an entry from JSON.
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let id = v.field("id").and_then(JsonValue::as_str)?.to_string();
        let question = v.field("question").and_then(JsonValue::as_str)?.to_string();
        let answer = v.field("answer").and_then(JsonValue::as_str)?.to_string();
        let variants = v
            .field("variants")
            .and_then(JsonValue::as_array)
            .map_or_default(|a| {
                a.iter()
                    .filter_map(JsonValue::as_str)
                    .map(ToString::to_string)
                    .collect()
            });
        let tags = v
            .field("tags")
            .and_then(JsonValue::as_array)
            .map_or_default(|a| {
                a.iter()
                    .filter_map(JsonValue::as_str)
                    .map(ToString::to_string)
                    .collect()
            });
        let source_nodes = v
            .field("source_nodes")
            .and_then(JsonValue::as_array)
            .map_or_default(|a| a.iter().filter_map(JsonValue::as_u64).map(NodeId).collect());
        let project_scope = v
            .field("project_scope")
            .and_then(JsonValue::as_str)
            .map(ToString::to_string);
        let min_score = v
            .field("min_score")
            .and_then(JsonValue::as_f64)
            .unwrap_or(DEFAULT_FAQ_MIN_SCORE)
            .clamp(0.50, 0.99);
        let hit_count = v
            .field("hit_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let created_at = Timestamp(
            v.field("created_at")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        );
        let updated_at = Timestamp(
            v.field("updated_at")
                .and_then(JsonValue::as_u64)
                .unwrap_or(created_at.raw()),
        );
        let verified = v
            .field("verified")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        Some(Self {
            id,
            question,
            variants,
            answer,
            tags,
            project_scope,
            source_nodes,
            min_score,
            hit_count,
            created_at,
            updated_at,
            verified,
        })
    }
}

/// Direct-hit match result returned by [`FaqRegistry::match_query`].
#[derive(Debug, Clone, PartialEq)]
pub struct FaqMatch {
    /// Matched FAQ entry.
    pub entry: FaqEntry,
    /// Calibrated similarity score in `[0.0, 1.0]`.
    pub score: f64,
    /// Exact question or variant text that produced `score`.
    pub matched_phrase: String,
    /// `true` when normalized query matched `matched_phrase` identically.
    pub exact: bool,
    /// `true` when `score` met or exceeded the effective direct-hit threshold.
    pub short_circuited: bool,
}

/// Persisted deterministic registry of direct-hit curated & harvested FAQ pairs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FaqRegistry {
    entries: BTreeMap<String, FaqEntry>,
}

impl FaqRegistry {
    /// Creates an empty FAQ registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Number of stored FAQ pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no FAQ pairs are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts or updates a [`FaqEntry`], preserving `hit_count` & `created_at` on update.
    pub fn upsert(&mut self, mut entry: FaqEntry) -> String {
        let key = canonical_faq_id(&entry.id);
        entry.id = if key.is_empty() {
            "faq".to_string()
        } else {
            key
        };
        if let Some(prev) = self.entries.get(&entry.id) {
            entry.created_at = prev.created_at;
            entry.hit_count = prev.hit_count;
        }
        let id = entry.id.clone();
        self.entries.insert(id.clone(), entry);
        id
    }

    /// Removes a FAQ entry by ID.
    pub fn remove(&mut self, id: &str) -> Option<FaqEntry> {
        self.entries.remove(&canonical_faq_id(id))
    }

    /// Looks up an entry by canonical ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&FaqEntry> {
        self.entries.get(&canonical_faq_id(id))
    }

    /// Iterates over all stored entries in deterministic ID order.
    pub fn entries(&self) -> impl Iterator<Item = &FaqEntry> {
        self.entries.values()
    }

    /// Increments the hit counter for `id` (called when a direct-hit short-circuits).
    pub fn record_hit(&mut self, id: &str) {
        if let Some(e) = self.entries.get_mut(&canonical_faq_id(id)) {
            e.hit_count = e.hit_count.saturating_add(1);
        }
    }

    /// Matches `query` against all eligible FAQs (scoped by `project_scope`), returning the top
    /// `top_k` candidates above `min_score_override` (or each FAQ's `min_score`).
    ///
    /// Enforces a strict numeric-token guard so distinct version/port numbers (`port 8080` vs
    /// `port 8081`) never false-hit an FAQ!
    #[must_use]
    pub fn match_query(
        &self,
        query: &str,
        project_scope: Option<&str>,
        verified_only: bool,
        min_score_override: Option<f64>,
        top_k: usize,
    ) -> Vec<FaqMatch> {
        let q_norm = normalize_question(query);
        if q_norm.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_tokens = content_token_set(query);
        let q_trigrams = char_trigram_weights(&q_norm);
        let q_nums = extract_digit_tokens(&q_norm);

        let mut hits: Vec<FaqMatch> = Vec::new();
        for entry in self.entries.values() {
            if verified_only && !entry.verified {
                continue;
            }
            if let Some(scope) = project_scope
                && let Some(ref ep) = entry.project_scope
                && !ep.eq_ignore_ascii_case(scope)
            {
                continue;
            }

            let mut best_score = 0.0_f64;
            let mut best_phrase = String::new();
            let mut best_exact = false;

            for phrase in std::iter::once(entry.question.as_str())
                .chain(entry.variants.iter().map(String::as_str))
            {
                let (score, exact) =
                    score_faq_phrase(&q_norm, &q_tokens, &q_trigrams, &q_nums, phrase);
                if score > best_score {
                    best_score = score;
                    best_phrase = phrase.to_string();
                    best_exact = exact;
                }
            }

            let floor = min_score_override.map_or(entry.min_score, |v| v.clamp(0.40, 0.99));
            if best_score >= floor {
                hits.push(FaqMatch {
                    entry: entry.clone(),
                    score: best_score,
                    matched_phrase: best_phrase,
                    exact: best_exact,
                    short_circuited: best_score >= entry.min_score,
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.entry.verified.cmp(&a.entry.verified))
                .then_with(|| a.entry.id.cmp(&b.entry.id))
        });
        hits.truncate(top_k);
        hits
    }

    /// Returns the single best direct-hit short-circuit match if it clears the threshold.
    #[must_use]
    pub fn direct_hit(
        &self,
        query: &str,
        project_scope: Option<&str>,
        verified_only: bool,
    ) -> Option<FaqMatch> {
        self.match_query(query, project_scope, verified_only, None, 1)
            .into_iter()
            .find(|m| m.short_circuited)
    }

    /// Serializes the registry to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Array(self.entries.values().map(FaqEntry::to_json).collect())
    }

    /// Deserializes a registry from JSON.
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Self {
        let mut reg = Self::new();
        if let Some(arr) = v.as_array() {
            for item in arr {
                if let Some(entry) = FaqEntry::from_json(item) {
                    reg.entries.insert(entry.id.clone(), entry);
                }
            }
        }
        reg
    }
}

/// Summary of auto-harvesting verified FAQ candidates from recurring successful episodes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FaqHarvestReport {
    /// Total successful episodes inspected.
    pub episodes_scanned: usize,
    /// Number of newly harvested FAQ entries inserted.
    pub faqs_harvested: usize,
    /// Number of candidate clusters skipped because an equivalent FAQ already existed.
    pub skipped_existing: usize,
    /// IDs of newly added FAQs.
    pub harvested_ids: Vec<String>,
}

/// Scans `store.episodes()` for repeated successful queries (`min_occurrences >= 1`) backed by
/// active `useful_nodes` and harvests grounded FAQ entries into `store.faqs_mut()`.
pub fn harvest_faqs_from_episodes(
    store: &mut HypergraphStore,
    min_occurrences: usize,
    auto_verify: bool,
    now: Timestamp,
) -> FaqHarvestReport {
    struct EpisodeFaqCluster {
        question: String,
        variants: Vec<String>,
        nodes: Vec<NodeId>,
        tags: Vec<String>,
        scope: Option<String>,
    }

    let min_occ = min_occurrences.max(1);
    let mut rep = FaqHarvestReport::default();

    // Group successful grounded episodes by normalized question cluster.
    let mut clusters: Vec<EpisodeFaqCluster> = Vec::new();

    for ep in store.episodes() {
        if ep.outcome != EpisodeOutcome::Success {
            continue;
        }
        let q = ep.query.trim();
        if q.len() < 8 || ep.useful_nodes.is_empty() {
            continue;
        }
        rep.episodes_scanned += 1;
        let q_norm = normalize_question(q);
        let q_toks = content_token_set(q);
        let q_tris = char_trigram_weights(&q_norm);
        let q_nums = extract_digit_tokens(&q_norm);

        let mut merged = false;
        for cl in &mut clusters {
            let (sim, _) = score_faq_phrase(&q_norm, &q_toks, &q_tris, &q_nums, &cl.question);
            if sim >= 0.80 {
                if !cl.variants.iter().any(|v| v.eq_ignore_ascii_case(q))
                    && !cl.question.eq_ignore_ascii_case(q)
                {
                    cl.variants.push(q.to_string());
                }
                for &nid in &ep.useful_nodes {
                    if !cl.nodes.contains(&nid) {
                        cl.nodes.push(nid);
                    }
                }
                for t in &ep.context_tags {
                    if !cl.tags.contains(t) {
                        cl.tags.push(t.clone());
                    }
                }
                if cl.scope.is_none() {
                    cl.scope = ep
                        .useful_nodes
                        .first()
                        .and_then(|&nid| store.node(nid))
                        .and_then(|n| n.project_scope.clone());
                }
                merged = true;
                break;
            }
        }
        if !merged {
            let scope = ep
                .useful_nodes
                .first()
                .and_then(|&nid| store.node(nid))
                .and_then(|n| n.project_scope.clone());
            clusters.push(EpisodeFaqCluster {
                question: q.to_string(),
                variants: Vec::new(),
                nodes: ep.useful_nodes.clone(),
                tags: ep.context_tags.clone(),
                scope,
            });
        }
    }

    // Extract grounded canonical answers from store before mutating store.faqs_mut().
    let mut to_insert: Vec<FaqEntry> = Vec::new();
    for EpisodeFaqCluster {
        question,
        variants,
        nodes: source_nodes,
        tags,
        scope,
    } in clusters
    {
        let occurrence_count = 1 + variants.len();
        if occurrence_count < min_occ {
            continue;
        }
        if store
            .faqs()
            .direct_hit(&question, scope.as_deref(), false)
            .is_some()
        {
            rep.skipped_existing += 1;
            continue;
        }
        let mut answer_parts: Vec<String> = Vec::new();
        for &nid in source_nodes.iter().take(2) {
            if let Some(node) = store.node(nid) {
                let d = node.content.digest.trim();
                let piece = if d.is_empty() {
                    node.title.trim().to_string()
                } else {
                    format!("{}: {}", node.title.trim(), d)
                };
                if !piece.is_empty() {
                    answer_parts.push(piece);
                }
            }
        }
        if answer_parts.is_empty() {
            continue;
        }
        let slug = format!("harvested-{}", canonical_faq_id(&question));
        let mut entry = FaqEntry::new(slug, question, answer_parts.join(" | "), now)
            .with_variants(variants)
            .with_tags(tags)
            .with_source_nodes(source_nodes)
            .with_verified(auto_verify);
        if let Some(ps) = scope {
            entry = entry.with_project_scope(ps);
        }
        to_insert.push(entry);
    }

    for entry in to_insert {
        let id = store.faqs_mut().upsert(entry);
        rep.faqs_harvested += 1;
        rep.harvested_ids.push(id);
    }

    rep
}

fn score_faq_phrase(
    q_norm: &str,
    q_tokens: &BTreeSet<String>,
    q_trigrams: &BTreeMap<u32, f64>,
    q_nums: &[String],
    phrase: &str,
) -> (f64, bool) {
    let p_norm = normalize_question(phrase);
    if p_norm.is_empty() {
        return (0.0, false);
    }
    if q_norm == p_norm {
        return (1.0, true);
    }
    // Numeric conflict guard: distinct numeric literals (e.g. port 8080 vs 8081) reject direct hit!
    let p_nums = extract_digit_tokens(&p_norm);
    if !q_nums.is_empty() && !p_nums.is_empty() && q_nums != p_nums {
        return (0.0, false);
    }
    if q_nums.is_empty() != p_nums.is_empty() {
        // One side asks for a specific number/port/version while the other has none -> cap strongly.
        return (0.35, false);
    }

    let p_tokens = content_token_set(phrase);
    let token_f1 = if q_tokens.is_empty() || p_tokens.is_empty() {
        0.0
    } else {
        let inter = q_tokens.intersection(&p_tokens).count() as f64;
        (2.0 * inter) / ((q_tokens.len() + p_tokens.len()) as f64)
    };
    let p_trigrams = char_trigram_weights(&p_norm);
    let tri_cos = sparse_cosine(q_trigrams, &p_trigrams);

    // Require non-trivial content-token overlap when both sides have >= 2 content tokens.
    let raw = 0.62 * token_f1 + 0.38 * tri_cos;
    let guarded = if q_tokens.len() >= 2 && p_tokens.len() >= 2 && token_f1 < 0.45 {
        raw * 0.65
    } else {
        raw
    };
    (guarded.clamp(0.0, 0.999), false)
}

fn normalize_question(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' || c == '.' || c == '/' {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn content_token_set(s: &str) -> BTreeSet<String> {
    tokenize(s)
        .into_iter()
        .filter(|t| !is_faq_stopword(t))
        .map(|t| light_singularize(&t))
        .collect()
}

fn is_faq_stopword(t: &str) -> bool {
    matches!(
        t,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "to"
            | "of"
            | "in"
            | "on"
            | "for"
            | "with"
            | "do"
            | "does"
            | "did"
            | "can"
            | "should"
            | "would"
            | "could"
            | "i"
            | "we"
            | "you"
            | "our"
            | "my"
            | "this"
            | "that"
            | "it"
            | "please"
            | "me"
            | "tell"
    )
}

fn light_singularize(t: &str) -> String {
    if t.len() > 4 && t.ends_with("ies") {
        format!("{}y", &t[..t.len() - 3])
    } else if t.len() > 4 && t.ends_with('s') && !t.ends_with("ss") {
        t[..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn extract_digit_tokens(norm: &str) -> Vec<String> {
    let mut nums: Vec<String> = norm
        .split_whitespace()
        .filter(|tok| tok.chars().any(|c| c.is_ascii_digit()))
        .map(ToString::to_string)
        .collect();
    nums.sort();
    nums.dedup();
    nums
}

fn canonical_faq_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 56 {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faq_direct_hit_and_numeric_guard() {
        let mut reg = FaqRegistry::new();
        reg.upsert(
            FaqEntry::new(
                "faq-port",
                "Which port does the gateway listen on by default (port 8080)?",
                "The API gateway listens on port 8080 over localhost HTTP/1.1.",
                Timestamp(100),
            )
            .with_variants(["Default gateway port 8080 configuration"]),
        );

        let hit = reg
            .direct_hit("What is the default gateway port 8080?", None, true)
            .expect("should direct-hit");
        assert!(hit.short_circuited);
        assert!(hit.entry.answer.contains("8080"));

        // Numeric guard: distinct port 8081 MUST NOT false-hit the 8080 FAQ!
        let miss = reg.direct_hit("What is the default gateway port 8081?", None, true);
        assert!(miss.is_none());
    }
}
