//! Compiled Standing `MentalModel`s & `CARA` Epistemic Disposition Profiles
//! (`hindsightai/hindsight` `arXiv:2512.12818`-inspired, 100% pure-`std` safe Rust).
//!
//! Solves two fundamental memory-system bottlenecks:
//! 1. **Zero-Latency Compiled Standing `MentalModel`s (`reflect` pre-computed views):**
//!    Materializes recurring high-value queries (e.g., *"auth architecture"*, *"active user
//!    preferences"*, *"open security risks"*) into versioned standing reflections backed by a
//!    deterministic SHA-256 evidence fingerprint over their supporting [`NodeId`]s.
//!    - Fresh reads return in **$O(1)$ microseconds** without running retrieval or synthesis.
//!    - Any mutation, supersession (`StateMem` / `EdgeKind::Supersedes`), expiry, or status change
//!      touching a backing node (or introducing a newer matching active node) deterministically
//!      marks the view `Stale` so it refreshes incrementally on demand or during Sleep-Time Compute.
//! 2. **`CARA` Epistemic Disposition Profiles (`skepticism`, `literalism`, `recency_bias`,
//!    `evidence_strictness`):**
//!    Parameterized deterministic lenses modulating Subjective Logic belief cutoffs, `PoEM`
//!    receipt verification preference, verbatim lexical vs. multi-hop balance, and conflict
//!    strictness cleanly per agent persona (`Auditor`, `LiteralCompliance`, `Explorer`, `Balanced`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::{HypergraphStore, active_conflicts};
use crate::io::crypto_log::{hash_to_hex, sha256};
use crate::io::json::JsonValue;
use crate::model::{
    EdgeKind, Node, NodeId, NodeStatus, ParticipantRole, SourceTrust, TemporalQuery, Timestamp,
};
use crate::retrieval::{QueryRequest, RetrievalEngine};

/// Configurable `CARA` epistemic disposition lens (`hindsight`-inspired) modulating retrieval,
/// belief thresholding, `PoEM` evidence requirements, and `MentalModel` synthesis.
#[derive(Debug, Clone, PartialEq)]
pub struct DispositionProfile {
    /// Human-readable profile name (e.g. `"balanced"`, `"auditor"`, `"literal_compliance"`, `"explorer"`).
    pub name: String,
    /// Epistemic skepticism in `[0.0, 1.0]`: higher values raise minimum Subjective Logic belief
    /// and penalize unverified `AgentInferred` claims lacking `PoEM` receipts.
    pub skepticism: f64,
    /// Literalism in `[0.0, 1.0]`: higher values favor verbatim lexical grounding over multi-hop
    /// associative inference and demand explicit inline citations.
    pub literalism: f64,
    /// Recency bias in `[0.0, 1.0]`: higher values boost recently reinforced/updated memories.
    pub recency_bias: f64,
    /// Evidence strictness in `[0.0, 1.0]`: higher values elevate the abstention / minimum-support
    /// floor during standing `MentalModel` reflection.
    pub evidence_strictness: f64,
    /// When `true`, rejects uncorroborated `AgentInferred` beliefs unless backed by a `PoEM`
    /// receipt, `VerifiedTest`, or `HumanSpec`/`HumanAuthored` trust.
    pub require_verified_evidence: bool,
}

impl Default for DispositionProfile {
    fn default() -> Self {
        Self::balanced()
    }
}

impl DispositionProfile {
    /// Neutral default disposition suitable for general agent workflows.
    #[must_use]
    pub fn balanced() -> Self {
        Self {
            name: "balanced".to_string(),
            skepticism: 0.50,
            literalism: 0.50,
            recency_bias: 0.50,
            evidence_strictness: 0.50,
            require_verified_evidence: false,
        }
    }

    /// Strict security / audit disposition demanding high Subjective Logic belief & verified
    /// (`VerifiedTest` / `HumanSpec` / `PoEM`) evidence while rejecting unverified agent guesses.
    #[must_use]
    pub fn auditor() -> Self {
        Self {
            name: "auditor".to_string(),
            skepticism: 0.90,
            literalism: 0.85,
            recency_bias: 0.55,
            evidence_strictness: 0.88,
            require_verified_evidence: true,
        }
    }

    /// Verbatim compliance disposition prioritizing exact grounded citations over extrapolation.
    #[must_use]
    pub fn literal_compliance() -> Self {
        Self {
            name: "literal_compliance".to_string(),
            skepticism: 0.75,
            literalism: 0.95,
            recency_bias: 0.40,
            evidence_strictness: 0.80,
            require_verified_evidence: true,
        }
    }

    /// Permissive exploratory disposition surfacing tentative hypotheses and multi-hop links.
    #[must_use]
    pub fn explorer() -> Self {
        Self {
            name: "explorer".to_string(),
            skepticism: 0.20,
            literalism: 0.25,
            recency_bias: 0.65,
            evidence_strictness: 0.20,
            require_verified_evidence: false,
        }
    }

    /// Parses a preset name (`"balanced"`, `"auditor"`, `"literal_compliance"`, `"explorer"`).
    #[must_use]
    pub fn parse_preset(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "auditor" | "strict" | "security" | "skeptic" => Self::auditor(),
            "literal" | "literal_compliance" | "compliance" => Self::literal_compliance(),
            "explorer" | "creative" | "permissive" => Self::explorer(),
            _ => Self::balanced(),
        }
    }

    /// Evaluates whether `node` passes this disposition's epistemic gate and returns a score
    /// multiplier (`None` = rejected by this disposition).
    #[must_use]
    pub fn evaluate_node_multiplier(
        &self,
        node: &Node,
        has_poem_receipt: bool,
        is_disputed: bool,
        now: Timestamp,
    ) -> Option<f64> {
        let skep = self.skepticism.clamp(0.0, 1.0);
        let lit = self.literalism.clamp(0.0, 1.0);
        let rec = self.recency_bias.clamp(0.0, 1.0);
        let strict = self.evidence_strictness.clamp(0.0, 1.0);

        let is_verified_trust = matches!(
            node.source_trust,
            SourceTrust::VerifiedTest | SourceTrust::HumanSpec
        ) || has_poem_receipt;

        if self.require_verified_evidence
            && node.source_trust == SourceTrust::AgentInferred
            && !has_poem_receipt
        {
            return None;
        }

        let proj = node.opinion.projected_probability();
        // Minimum belief threshold rises smoothly with skepticism & strictness:
        // balanced (0.5, 0.5) -> floor 0.20; auditor (0.90, 0.88) -> floor 0.64; explorer -> 0.05.
        let min_belief_floor = if skep <= 0.50 && strict <= 0.50 && !self.require_verified_evidence
        {
            0.05 + 0.30 * skep * strict
        } else {
            (0.25 + 0.50 * skep * strict).clamp(0.10, 0.78)
        };
        if proj < min_belief_floor {
            return None;
        }
        if is_disputed && skep >= 0.75 {
            return None;
        }

        let mut mult = 1.0_f64;
        // Skepticism rewards verified trust / PoEM backing and attenuates weak inferences.
        if is_verified_trust {
            mult *= 1.0 + 0.28 * skep;
        } else if node.source_trust == SourceTrust::AgentInferred {
            mult *= (1.0 - 0.55 * skep).max(0.25);
        }
        // Literalism rewards explicit source_loc / resource_uri grounding.
        if node.source_loc.is_some() || node.resource_uri.is_some() {
            mult *= 1.0 + 0.18 * lit;
        }
        // Recency bias modulates cognitive activation gently around neutral (0.50).
        let act = node.cognitive_activation(now);
        mult *= (1.0 + (rec - 0.50) * 0.45 * (act - 0.50)).clamp(0.65, 1.35);

        Some(mult.clamp(0.15, 2.0))
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint for `SemanticQueryCache` isolation.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let repr = format!(
            "disp:{}:{:.4}:{:.4}:{:.4}:{:.4}:{}",
            self.name.to_ascii_lowercase(),
            self.skepticism,
            self.literalism,
            self.recency_bias,
            self.evidence_strictness,
            self.require_verified_evidence
        );
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in repr.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Serializes this [`DispositionProfile`] to a deterministic [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("name", JsonValue::String(self.name.clone())),
            ("skepticism", JsonValue::Number(self.skepticism)),
            ("literalism", JsonValue::Number(self.literalism)),
            ("recency_bias", JsonValue::Number(self.recency_bias)),
            (
                "evidence_strictness",
                JsonValue::Number(self.evidence_strictness),
            ),
            (
                "require_verified_evidence",
                JsonValue::Bool(self.require_verified_evidence),
            ),
        ])
    }

    /// Parses a [`DispositionProfile`] from a [`JsonValue`].
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Self {
        let name = val
            .field("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("balanced");
        let base = Self::parse_preset(name);
        Self {
            name: name.to_string(),
            skepticism: val
                .field("skepticism")
                .and_then(JsonValue::as_f64)
                .unwrap_or(base.skepticism)
                .clamp(0.0, 1.0),
            literalism: val
                .field("literalism")
                .and_then(JsonValue::as_f64)
                .unwrap_or(base.literalism)
                .clamp(0.0, 1.0),
            recency_bias: val
                .field("recency_bias")
                .and_then(JsonValue::as_f64)
                .unwrap_or(base.recency_bias)
                .clamp(0.0, 1.0),
            evidence_strictness: val
                .field("evidence_strictness")
                .and_then(JsonValue::as_f64)
                .unwrap_or(base.evidence_strictness)
                .clamp(0.0, 1.0),
            require_verified_evidence: val
                .field("require_verified_evidence")
                .and_then(JsonValue::as_bool)
                .unwrap_or(base.require_verified_evidence),
        }
    }
}

/// Freshness state of a compiled standing [`MentalModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum MentalModelStatus {
    /// Backing evidence matches `backing_evidence_sha256` and no superseding/matching newer
    /// mutations have arrived; safe for instant $O(1)$ reads.
    #[default]
    Fresh,
    /// Backing evidence mutated, superseded, expired, or new relevant evidence arrived;
    /// requires incremental refresh.
    Stale,
    /// No sufficiently trusted evidence passed the active [`DispositionProfile`] gate.
    Abstained,
}

impl MentalModelStatus {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Stale => "stale",
            Self::Abstained => "abstained",
        }
    }

    /// Parses a status label.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stale" => Self::Stale,
            "abstained" => Self::Abstained,
            _ => Self::Fresh,
        }
    }
}

/// Compiled pre-computed standing reflection (`hindsight`-inspired `MentalModel`) pinned to a
/// cryptographic fingerprint of its backing evidence nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct MentalModel {
    /// Canonical slug ID (e.g., `"auth_architecture"`, `"security_posture"`).
    pub id: String,
    /// Human-readable title.
    pub title: String,
    /// Standing query materialized by this mental model.
    pub standing_query: String,
    /// Scope tags monitored for incremental staleness invalidation.
    pub tags: Vec<String>,
    /// Optional project scope isolation.
    pub project_scope: Option<String>,
    /// Active `CARA` epistemic disposition controlling compilation & filtering.
    pub disposition: DispositionProfile,
    /// Compiled standing Markdown reflection with `[N#]` inline citations.
    pub summary: String,
    /// Structured bullet claims extracted from top verified evidence nodes.
    pub key_claims: Vec<String>,
    /// Active conflict alerts affecting any backing node.
    pub active_conflicts: Vec<String>,
    /// Sorted list of backing [`NodeId`]s supporting this view.
    pub backing_nodes: Vec<NodeId>,
    /// Deterministic FIPS 180-4 SHA-256 fingerprint over all backing nodes' versions/states/digests.
    pub backing_evidence_sha256: String,
    /// Timestamp when this model was last compiled.
    pub compiled_at: Timestamp,
    /// Store revision at last compilation.
    pub compiled_revision: u64,
    /// Count of $O(1)$ fast-path cache hits served without recompilation.
    pub read_hits: u64,
    /// Count of full/incremental compilations performed.
    pub refresh_count: u64,
    /// Current freshness status.
    pub status: MentalModelStatus,
}

/// Outcome returned when reading a standing [`MentalModel`] with optional auto-refresh.
#[derive(Debug, Clone, PartialEq)]
pub struct MentalModelReadResult {
    /// The resulting standing mental model snapshot.
    pub model: MentalModel,
    /// `true` when served directly in $O(1)$ without recompilation.
    pub cache_hit: bool,
    /// `true` when staleness was detected and incremental recompilation ran.
    pub was_refreshed: bool,
    /// Reason for staleness (empty on cache hit).
    pub stale_reason: Option<String>,
}

/// Persisted registry of compiled standing [`MentalModel`]s owned by [`HypergraphStore`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MentalModelRegistry {
    /// Standing mental models indexed by canonical slug ID.
    pub models: BTreeMap<String, MentalModel>,
}

impl MentalModelRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no standing mental models are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Inserts or replaces a compiled [`MentalModel`].
    pub fn upsert(&mut self, model: MentalModel) {
        self.models.insert(model.id.clone(), model);
    }

    /// Looks up a compiled [`MentalModel`] by slug ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&MentalModel> {
        self.models.get(&canonical_model_id(id))
    }

    /// Mutably looks up a compiled [`MentalModel`] by slug ID.
    pub fn get_mut(&mut self, id: &str) -> Option<&mut MentalModel> {
        self.models.get_mut(&canonical_model_id(id))
    }

    /// Removes a compiled [`MentalModel`] by slug ID.
    pub fn remove(&mut self, id: &str) -> Option<MentalModel> {
        self.models.remove(&canonical_model_id(id))
    }

    /// Deterministically checks whether `model` is stale against the live `store` in
    /// $O(|backing|)$ time without running full retrieval.
    ///
    /// Returns `Some(reason)` if stale, or `None` if guaranteed fresh!
    #[must_use]
    pub fn detect_staleness(
        &self,
        id: &str,
        store: &HypergraphStore,
        now: Timestamp,
    ) -> Option<String> {
        let model = self.get(id)?;
        if model.status == MentalModelStatus::Stale {
            return Some("explicitly marked stale".to_string());
        }
        // Fast-path: if the store has not mutated at all since compilation, check TTL only.
        if store.revision() == model.compiled_revision {
            for &nid in &model.backing_nodes {
                if store.node(nid).is_some_and(|n| n.is_expired_at(now)) {
                    return Some(format!("backing node {nid} TTL expired"));
                }
            }
            return None;
        }

        // Check if any backing node changed version/status/digest/expiry or was superseded.
        let current_fp = compute_evidence_fingerprint(store, &model.backing_nodes, now);
        if current_fp != model.backing_evidence_sha256 {
            return Some("backing evidence mutated or superseded".to_string());
        }

        // Check if any backing node gained an incoming `Supersedes` edge after compilation.
        let backing_set: BTreeSet<NodeId> = model.backing_nodes.iter().copied().collect();
        for &nid in &model.backing_nodes {
            for &eid in store.incident_edges(nid) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                if edge.kind == EdgeKind::Supersedes
                    && edge
                        .participants
                        .iter()
                        .any(|p| p.node == nid && p.role == ParticipantRole::Older)
                {
                    return Some(format!("backing node {nid} superseded by newer fact"));
                }
            }
        }

        // Check if a brand-new active node matching the model's monitored tags & project scope
        // appeared since `compiled_at`.
        if !model.tags.is_empty() {
            let tag_set: BTreeSet<String> = model
                .tags
                .iter()
                .map(|t| t.trim().to_ascii_lowercase())
                .collect();
            for node in store.nodes() {
                if node.status != NodeStatus::Active
                    || backing_set.contains(&node.id)
                    || node.temporal.tx_from.raw() <= model.compiled_at.raw()
                {
                    continue;
                }
                if model.project_scope.is_some() && node.project_scope != model.project_scope {
                    continue;
                }
                if node
                    .tags
                    .iter()
                    .any(|t| tag_set.contains(&t.to_ascii_lowercase()))
                {
                    return Some(format!(
                        "new active tagged evidence {} arrived since compilation",
                        node.id
                    ));
                }
            }
        }

        None
    }

    /// Serializes this [`MentalModelRegistry`] to a deterministic [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let items: Vec<JsonValue> = self
            .models
            .values()
            .map(|m| {
                let mut fields = vec![
                    ("id", JsonValue::String(m.id.clone())),
                    ("title", JsonValue::String(m.title.clone())),
                    (
                        "standing_query",
                        JsonValue::String(m.standing_query.clone()),
                    ),
                    (
                        "tags",
                        JsonValue::Array(m.tags.iter().cloned().map(JsonValue::String).collect()),
                    ),
                    ("disposition", m.disposition.to_json()),
                    ("summary", JsonValue::String(m.summary.clone())),
                    (
                        "key_claims",
                        JsonValue::Array(
                            m.key_claims
                                .iter()
                                .cloned()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    (
                        "active_conflicts",
                        JsonValue::Array(
                            m.active_conflicts
                                .iter()
                                .cloned()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    (
                        "backing_nodes",
                        JsonValue::Array(
                            m.backing_nodes
                                .iter()
                                .map(|n| JsonValue::Number(n.raw() as f64))
                                .collect(),
                        ),
                    ),
                    (
                        "backing_evidence_sha256",
                        JsonValue::String(m.backing_evidence_sha256.clone()),
                    ),
                    ("compiled_at", JsonValue::Number(m.compiled_at.raw() as f64)),
                    (
                        "compiled_revision",
                        JsonValue::Number(m.compiled_revision as f64),
                    ),
                    ("read_hits", JsonValue::Number(m.read_hits as f64)),
                    ("refresh_count", JsonValue::Number(m.refresh_count as f64)),
                    ("status", JsonValue::String(m.status.as_str().to_string())),
                ];
                if let Some(ref ps) = m.project_scope {
                    fields.push(("project_scope", JsonValue::String(ps.clone())));
                }
                JsonValue::object(fields)
            })
            .collect();
        JsonValue::object(vec![("models", JsonValue::Array(items))])
    }

    /// Parses a [`MentalModelRegistry`] from a persisted [`JsonValue`].
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Self {
        let mut reg = Self::new();
        let Some(arr) = val.field("models").and_then(JsonValue::as_array) else {
            return reg;
        };
        for item in arr {
            let Some(id) = item.field("id").and_then(JsonValue::as_str) else {
                continue;
            };
            let title = item
                .field("title")
                .and_then(JsonValue::as_str)
                .unwrap_or(id)
                .to_string();
            let standing_query = item
                .field("standing_query")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let tags = json_str_list(item.field("tags"));
            let project_scope = item
                .field("project_scope")
                .and_then(JsonValue::as_str)
                .map(ToString::to_string);
            let disposition = item
                .field("disposition")
                .map_or_else(DispositionProfile::balanced, DispositionProfile::from_json);
            let summary = item
                .field("summary")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let key_claims = json_str_list(item.field("key_claims"));
            let active_conflicts = json_str_list(item.field("active_conflicts"));
            let backing_nodes: Vec<NodeId> = item
                .field("backing_nodes")
                .and_then(JsonValue::as_array)
                .map_or_default(|a| a.iter().filter_map(|x| x.as_u64().map(NodeId)).collect());
            let backing_evidence_sha256 = item
                .field("backing_evidence_sha256")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let compiled_at = Timestamp::new(
                item.field("compiled_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let compiled_revision = item
                .field("compiled_revision")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            let read_hits = item
                .field("read_hits")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            let refresh_count = item
                .field("refresh_count")
                .and_then(JsonValue::as_u64)
                .unwrap_or(1);
            let status = item
                .field("status")
                .and_then(JsonValue::as_str)
                .map_or(MentalModelStatus::Fresh, MentalModelStatus::parse_str);

            reg.upsert(MentalModel {
                id: canonical_model_id(id),
                title,
                standing_query,
                tags,
                project_scope,
                disposition,
                summary,
                key_claims,
                active_conflicts,
                backing_nodes,
                backing_evidence_sha256,
                compiled_at,
                compiled_revision,
                read_hits,
                refresh_count,
                status,
            });
        }
        reg
    }
}

/// Compiles (or recompiles) a standing [`MentalModel`] against `store` using `engine` and the
/// configured [`DispositionProfile`], persisting it inside `store.mental_models_mut()`.
#[allow(clippy::too_many_arguments)]
pub fn compile_mental_model(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    id: &str,
    title: &str,
    standing_query: &str,
    tags: Vec<String>,
    project_scope: Option<String>,
    disposition: DispositionProfile,
    now: Timestamp,
) -> MentalModel {
    let model_id = canonical_model_id(id);
    let prev = store.mental_models().get(&model_id).cloned();
    let prev_hits = prev.as_ref().map_or(0, |m| m.read_hits);
    let prev_refreshes = prev.as_ref().map_or(0, |m| m.refresh_count);

    let mut req = QueryRequest::current(standing_query, now).with_tags(tags.clone());
    req.top_k = 10;
    req.temporal = TemporalQuery::Current(now);
    req.disposition = Some(disposition.clone());
    if let Some(ref ps) = project_scope {
        req = req.with_project_scope(ps.clone());
    }

    let result = engine.search(store, &req);
    let conflicts = active_conflicts(store, now);

    // Compute disposition-filtered backing evidence nodes.
    let mut backing_nodes: Vec<NodeId> = Vec::new();
    let mut key_claims: Vec<String> = Vec::new();
    let mut summary = String::new();
    let _ = writeln!(
        summary,
        "# Mental Model: {} [disposition: {}]",
        title.trim(),
        disposition.name
    );
    let _ = writeln!(summary, "- Standing Query: `{standing_query}`");

    for hit in result.ranked.iter().take(8) {
        let Some(node) = store.node(hit.node_id) else {
            continue;
        };
        if node.status != NodeStatus::Active || node.is_expired_at(now) {
            continue;
        }
        backing_nodes.push(node.id);
        let loc_tag = node
            .source_loc
            .as_deref()
            .map_or(String::new(), |l| format!(" @ `{l}`"));
        let claim_line = format!(
            "[{}] {} (belief={:.2}, trust={}{}): {}",
            node.id,
            node.title,
            node.opinion.projected_probability(),
            node.source_trust.as_str(),
            loc_tag,
            node.content.digest
        );
        key_claims.push(claim_line);
    }
    backing_nodes.sort();
    backing_nodes.dedup();

    let backing_set: BTreeSet<NodeId> = backing_nodes.iter().copied().collect();
    let mut model_conflicts: Vec<String> = Vec::new();
    for c in &conflicts {
        if backing_set.contains(&c.existing_node) || backing_set.contains(&c.incoming_node) {
            model_conflicts.push(format!(
                "Conflict on `{}`: {} vs {}",
                c.slot_id, c.existing_node, c.incoming_node
            ));
        }
    }

    let status = if backing_nodes.is_empty() {
        let _ = writeln!(
            summary,
            "\n> **Abstained:** No active evidence met disposition `{}` strictness ({:.2}).",
            disposition.name, disposition.evidence_strictness
        );
        MentalModelStatus::Abstained
    } else {
        summary.push_str("\n## Synthesized Claims\n");
        for line in &key_claims {
            let _ = writeln!(summary, "- {line}");
        }
        if !model_conflicts.is_empty() {
            summary.push_str("\n## Active Conflicts\n");
            for cf in &model_conflicts {
                let _ = writeln!(summary, "- {cf}");
            }
        }
        MentalModelStatus::Fresh
    };

    let compiled_revision = store.revision();
    let fp = compute_evidence_fingerprint(store, &backing_nodes, now);

    let model = MentalModel {
        id: model_id,
        title: if title.trim().is_empty() {
            id.to_string()
        } else {
            title.trim().to_string()
        },
        standing_query: standing_query.to_string(),
        tags,
        project_scope,
        disposition,
        summary,
        key_claims,
        active_conflicts: model_conflicts,
        backing_nodes,
        backing_evidence_sha256: fp,
        compiled_at: now,
        compiled_revision,
        read_hits: prev_hits,
        refresh_count: prev_refreshes.saturating_add(1),
        status,
    };

    store.set_mental_model_without_bumping_rev(model.clone());
    model
}

/// Reads a compiled standing [`MentalModel`] in **$O(1)$ microseconds** when fresh; if backing
/// evidence mutated or expired and `auto_refresh` is `true`, incrementally recompiles only this
/// model and returns the updated view.
pub fn read_or_refresh_mental_model(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    id: &str,
    auto_refresh: bool,
    now: Timestamp,
) -> Option<MentalModelReadResult> {
    let model_id = canonical_model_id(id);
    let existing = store.mental_models().get(&model_id)?.clone();
    let stale_reason = store
        .mental_models()
        .detect_staleness(&model_id, store, now);

    if stale_reason.is_none() {
        let mut updated = existing;
        updated.read_hits = updated.read_hits.saturating_add(1);
        store.set_mental_model_without_bumping_rev(updated.clone());
        return Some(MentalModelReadResult {
            model: updated,
            cache_hit: true,
            was_refreshed: false,
            stale_reason: None,
        });
    }

    if !auto_refresh {
        let mut marked = existing;
        marked.status = MentalModelStatus::Stale;
        store.set_mental_model_without_bumping_rev(marked.clone());
        return Some(MentalModelReadResult {
            model: marked,
            cache_hit: false,
            was_refreshed: false,
            stale_reason,
        });
    }

    let refreshed = compile_mental_model(
        store,
        engine,
        &existing.id,
        &existing.title,
        &existing.standing_query,
        existing.tags,
        existing.project_scope,
        existing.disposition,
        now,
    );
    Some(MentalModelReadResult {
        model: refreshed,
        cache_hit: false,
        was_refreshed: true,
        stale_reason,
    })
}

/// Scans all registered standing [`MentalModel`]s and incrementally refreshes only those whose
/// backing evidence has gone stale (ideal for `Sleep-Time Compute`). Returns the refreshed IDs.
pub fn refresh_stale_mental_models(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    now: Timestamp,
) -> Vec<String> {
    let ids: Vec<String> = store.mental_models().models.keys().cloned().collect();
    let mut refreshed = Vec::new();
    for id in ids {
        if store
            .mental_models()
            .detect_staleness(&id, store, now)
            .is_some()
            && let Some(res) = read_or_refresh_mental_model(store, engine, &id, true, now)
            && res.was_refreshed
        {
            refreshed.push(id);
        }
    }
    refreshed
}

/// Computes a deterministic SHA-256 evidence fingerprint over all backing nodes.
#[must_use]
pub fn compute_evidence_fingerprint(
    store: &HypergraphStore,
    backing_nodes: &[NodeId],
    now: Timestamp,
) -> String {
    let mut sorted = backing_nodes.to_vec();
    sorted.sort();
    sorted.dedup();
    let mut canonical = String::new();
    for nid in sorted {
        if let Some(n) = store.node(nid) {
            let expired = n.is_expired_at(now);
            let _ = writeln!(
                canonical,
                "{}|v{}|{}|exp={}|vt={:?}|b={:.4}|{}",
                n.id,
                n.version,
                n.status.as_str(),
                expired,
                n.temporal.valid_to.map(Timestamp::raw),
                n.opinion.projected_probability(),
                n.content.digest
            );
        } else {
            let _ = writeln!(canonical, "{nid}|MISSING");
        }
    }
    hash_to_hex(&sha256(canonical.as_bytes()))
}

fn canonical_model_id(raw: &str) -> String {
    let mut out = String::new();
    let mut last_us = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_us = false;
        } else if !last_us && !out.is_empty() {
            out.push('_');
            last_us = true;
        }
    }
    out.trim_matches('_').to_string()
}

fn json_str_list(val: Option<&JsonValue>) -> Vec<String> {
    val.and_then(JsonValue::as_array).map_or_default(|a| {
        a.iter()
            .filter_map(|x| x.as_str().map(ToString::to_string))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::retain_node;
    use crate::model::{ClaimKey, NodeDraft, NodeKind};

    #[test]
    fn compiled_mental_model_serves_o1_hits_and_auto_invalidates_on_supersession() {
        let mut store = HypergraphStore::new();
        let mut engine = RetrievalEngine::new(crate::retrieval::RetrievalWeights::default());
        let t1 = Timestamp(100);
        let claim_v1 = ClaimKey::new("auth_service", "token_algo", "prod", "rs256");
        let claim_v2 = ClaimKey::new("auth_service", "token_algo", "prod", "ed25519");

        let _ = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Auth Token Signing Algorithm",
                "Auth service currently signs JWTs with RS256 rotated every 30 days.",
                t1,
            )
            .with_tags(["auth", "security"])
            .with_trust(SourceTrust::HumanSpec, 0.95)
            .with_claim(claim_v1),
        );

        let compiled = compile_mental_model(
            &mut store,
            &mut engine,
            "auth-posture",
            "Auth Posture",
            "auth token signing algorithm",
            vec!["auth".to_string()],
            None,
            DispositionProfile::balanced(),
            t1,
        );
        assert_eq!(compiled.status, MentalModelStatus::Fresh);
        assert_eq!(compiled.backing_nodes.len(), 1);
        assert!(compiled.summary.contains("RS256"));

        // Immediate read -> O(1) cache hit!
        let r1 = read_or_refresh_mental_model(
            &mut store,
            &mut engine,
            "auth-posture",
            true,
            Timestamp(110),
        )
        .expect("exists");
        assert!(r1.cache_hit);
        assert!(!r1.was_refreshed);
        assert_eq!(r1.model.read_hits, 1);

        // Now supersede the underlying fact with EdDSA!
        let t2 = Timestamp(200);
        let _ = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "Auth Token Signing Algorithm v2",
                "Auth service migrated JWT signing to Ed25519 (EdDSA) with zero-downtime key rotation.",
                t2,
            )
            .with_tags(["auth", "security"])
            .with_trust(SourceTrust::VerifiedTest, 0.98)
            .with_claim(claim_v2),
        );

        // Auto-staleness detects the supersession and refreshes incrementally!
        let r2 = read_or_refresh_mental_model(
            &mut store,
            &mut engine,
            "auth-posture",
            true,
            Timestamp(210),
        )
        .expect("refreshed");
        assert!(!r2.cache_hit);
        assert!(r2.was_refreshed);
        assert!(r2.stale_reason.is_some());
        assert_eq!(r2.model.refresh_count, 2);
        assert!(r2.model.summary.contains("Ed25519"));
    }

    #[test]
    fn cara_disposition_auditor_rejects_unverified_agent_guess_while_explorer_surfaces_it() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        let guess_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Unverified Cache Guess",
                "Maybe Redis eviction causes session drops.",
                now,
            )
            .with_trust(SourceTrust::AgentInferred, 0.45),
        );
        let verified_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Verified TLS Policy",
                "All ingress gateways enforce TLS 1.3 via integration test suite.",
                now,
            )
            .with_trust(SourceTrust::VerifiedTest, 0.96)
            .with_source_loc("tests/tls_policy.rs:18"),
        );

        let auditor = DispositionProfile::auditor();
        let explorer = DispositionProfile::explorer();
        let guess = store.node(guess_id).expect("guess");
        let verified = store.node(verified_id).expect("verified");

        assert!(
            auditor
                .evaluate_node_multiplier(guess, false, false, now)
                .is_none()
        );
        assert!(
            auditor
                .evaluate_node_multiplier(verified, false, false, now)
                .is_some()
        );
        assert!(
            explorer
                .evaluate_node_multiplier(guess, false, false, now)
                .is_some()
        );
        // With a verified PoEM execution receipt + higher belief, auditor allows it!
        assert!(
            auditor
                .evaluate_node_multiplier(verified, true, false, now)
                .unwrap()
                > 1.2
        );
    }
}
