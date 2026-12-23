//! Unified 5-stage Cognitive-Spectral Retrieval Engine combining:
//! 1. Multi-signal inverted BM25+ / subword trigram / dense RRF seeding
//! 2. Bi-temporal Role-Weighted Heat Kernel Hypergraph Diffusion (cached CSR + sparse frontier)
//! 3. ACT-R Base-Level Cognitive Activation & Query-Intent Procedural Affinity
//! 4. Subjective Logic Epistemic Certainty & Bi-Temporal Filtering
//! 5. Bayesian Decision-Theoretic Expected Utility Routing (`rel^eta * bandit^kappa`) + Pitfalls

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use crate::evolve::{DispositionProfile, verify_execution_receipt};
use crate::graph::{
    CommunityHierarchy, ConflictAlert, HypergraphStore, NodeSetMatchMode, is_node_set_anchor,
    matches_node_set_filter,
};
use crate::io::local_models::{JuliaClient, LocalModelEmbedder};
use crate::model::{NodeId, NodeKind, NodeStatus, RoutingMode, TemporalQuery, Timestamp};
use crate::retrieval::criteria::{ProjectScopeMode, RetrievalCriteria};
use crate::retrieval::filter::MetadataFilter;
use crate::retrieval::hypergraph_ppr::{
    HypergraphCache, HypergraphPprConfig, SignalEdgeWeights, run_hypergraph_diffusion_cached,
};
use crate::retrieval::leann::LeannCsrIndex;
use crate::retrieval::lexical::{Embedder, LexicalIndex, NoopEmbedder};
use crate::retrieval::model2vec::Model2VecModel;
use crate::retrieval::packer::{ContextPacket, PackerConfig, pack_context_for_agent};
use crate::retrieval::query_cache::{QueryCacheScope, SemanticCacheStats, SemanticQueryCache};
use crate::retrieval::semantic::{LocalSemanticIndex, expand_dev_synonym_terms_with_coverage};
use crate::retrieval::session_search::SessionIndex;
use crate::retrieval::turboquant::TurboQuantIndex;
use crate::retrieval::vector_index::{HnswIndex, Rabitq4BitHnswIndex};
use crate::retrieval::vfs::VfsIndex;

/// Tunable fusion weights (also evolved by the `MemEvolve` bilevel meta-optimizer).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetrievalWeights {
    /// Direct multi-signal lexical/subword/dense seed weight.
    pub w_lexical: f64,
    /// Heat Kernel Hypergraph Diffusion multi-hop associative weight.
    pub w_ppr: f64,
    /// ACT-R base-level recency & frequency activation weight.
    pub w_actr: f64,
    /// Subjective Logic epistemic confidence weight.
    pub w_belief: f64,
    /// Exponent controlling sharpness of empirical Bayesian bandit utility (`bandit^kappa`).
    pub w_bandit: f64,
    /// Penalty multiplier applied when a skill has an active `SkillFailsUnder` pitfall match.
    pub pitfall_penalty: f64,
    /// Heat Kernel Hypergraph Diffusion configuration.
    pub ppr: HypergraphPprConfig,
}

impl Default for RetrievalWeights {
    fn default() -> Self {
        Self {
            w_lexical: 0.36,
            w_ppr: 0.44,
            w_actr: 0.07,
            w_belief: 0.13,
            w_bandit: 1.85,
            pitfall_penalty: 0.55,
            ppr: HypergraphPprConfig::default(),
        }
    }
}

/// Named high-level retrieval strategy presets (`getzep/graphiti`-inspired `SearchRecipe`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum SearchRecipe {
    /// Standard 5-stage Cognitive-Spectral Hybrid retrieval.
    #[default]
    Default,
    /// Emphasizes shortest-path hop proximity around `QueryRequest::focus_node` (`Graphiti` node-distance).
    FocalProximity,
    /// Boosts facts/nodes repeatedly corroborated across distinct execution `Episode`s (`Graphiti` episode-mentions).
    EpisodeCorroborated,
    /// Applies greedy Maximal Marginal Relevance (`MMR`, `lambda = 0.68`) over top candidates for maximal diversity.
    MmrDiverse,
}

impl SearchRecipe {
    /// Canonical lowercase name for CLI, MCP, and cache keys.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::FocalProximity => "focal_proximity",
            Self::EpisodeCorroborated => "episode_corroborated",
            Self::MmrDiverse => "mmr_diverse",
        }
    }

    /// Parses a recipe name (case-insensitive).
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "focal" | "focal_proximity" | "node_distance" => Self::FocalProximity,
            "episode" | "episodes" | "episode_corroborated" | "episode_mentions" => {
                Self::EpisodeCorroborated
            }
            "mmr" | "mmr_diverse" | "diverse" => Self::MmrDiverse,
            _ => Self::Default,
        }
    }
}

/// Request specification for querying and/or packing knowledge from the engine.
#[derive(Debug, Clone)]
pub struct QueryRequest {
    /// Natural-language or structured agent query.
    pub query: String,
    /// Active context/domain tags (used for contextual skill routing & lexical hints).
    pub context_tags: Vec<String>,
    /// Optional restriction to specific node kinds (empty = all kinds).
    pub kind_filter: Vec<NodeKind>,
    /// Temporal lens (`Current(now)` or `PointInTime`).
    pub temporal: TemporalQuery,
    /// Skill/workflow bandit routing mode (`Exploit`, `Explore`, `ThompsonSeeded`).
    pub routing_mode: RoutingMode,
    /// Whether `Candidate` (staged) skills/workflows should be considered.
    pub include_candidates: bool,
    /// Optional active project scope (`Some("proj")` isolates retrieval to global + `"proj"` only).
    pub project_scope: Option<String>,
    /// Cross-project scoping policy (`HardIsolate` default vs `SoftPenalty(f64)`).
    pub project_scope_mode: ProjectScopeMode,
    /// When `true`, TTL-expired memories are surfaced instead of hidden at current time.
    pub show_expired: bool,
    /// Optional runtime weighted [`RetrievalCriteria`] re-scorer (`mem0`-inspired).
    pub criteria: Option<RetrievalCriteria>,
    /// Optional requesting agent ID for `MemCube` RBAC visibility (`Private`/`Shared` ACL gating).
    pub agent_id: Option<String>,
    /// Optional composable `LEANN`-style structured [`MetadataFilter`] predicate.
    pub metadata_filter: Option<MetadataFilter>,
    /// Optional per-source / per-session diversity cap (`agentmemory`-style) limiting how many
    /// hits any single `source_loc` or session bucket may contribute to `top_k`.
    pub max_per_source: Option<usize>,
    /// Optional materialized `Cognee` `NodeSet` filter names (e.g., `["payments", "prod"]`).
    pub node_sets: Vec<String>,
    /// Matching semantics for [`Self::node_sets`] (`Any` union, `All` intersection, `Exclude` diff).
    pub node_set_mode: NodeSetMatchMode,
    /// Dynamic `Hyperedge::feedback_weight` influence exponent (`1.0` default, `0.0` disables bias).
    pub feedback_influence: f64,
    /// Optional `Graphiti`-style focal center node ID boosting candidates by shortest-path hop proximity.
    pub focus_node: Option<NodeId>,
    /// Named retrieval reranking preset (`Default`, `FocalProximity`, `EpisodeCorroborated`, `MmrDiverse`).
    pub recipe: SearchRecipe,
    /// Optional `Hindsight` `CARA` epistemic disposition lens filtering/weighting beliefs & trust.
    pub disposition: Option<DispositionProfile>,
    /// Optional `graphrag-rs` dynamic multi-signal edge weighting (`DW-GRPO`-style).
    pub signal_weights: Option<SignalEdgeWeights>,
    /// When `true`, soft-forgotten memories (`Supermemory` `forget_after` / `forgotten_at`) are surfaced.
    pub show_forgotten: bool,
    /// Optional post-rerank hard score floor (`QAnything` `score_threshold`): candidates below this
    /// threshold are dropped cleanly before `top_k` truncation (triggering abstention if none survive).
    pub score_threshold: Option<f64>,
    /// Maximum ranked results returned by `search`.
    pub top_k: usize,
}

impl QueryRequest {
    /// Creates a standard current-time query with exploit routing.
    #[must_use]
    pub fn current(query: impl Into<String>, now: crate::model::Timestamp) -> Self {
        Self {
            query: query.into(),
            context_tags: Vec::new(),
            kind_filter: Vec::new(),
            temporal: TemporalQuery::Current(now),
            routing_mode: RoutingMode::Exploit,
            include_candidates: false,
            project_scope: None,
            project_scope_mode: ProjectScopeMode::HardIsolate,
            show_expired: false,
            criteria: None,
            agent_id: None,
            metadata_filter: None,
            max_per_source: None,
            node_sets: Vec::new(),
            node_set_mode: NodeSetMatchMode::Any,
            feedback_influence: 1.0,
            focus_node: None,
            recipe: SearchRecipe::Default,
            disposition: None,
            signal_weights: None,
            show_forgotten: false,
            score_threshold: None,
            top_k: 12,
        }
    }

    /// Sets whether soft-forgotten memories should be surfaced during retrieval (default `false`).
    #[must_use]
    pub const fn with_show_forgotten(mut self, show: bool) -> Self {
        self.show_forgotten = show;
        self
    }

    /// Sets an explicit post-rerank minimum relevance score cutoff (`QAnything` `score_threshold`).
    #[must_use]
    pub const fn with_score_threshold(mut self, threshold: f64) -> Self {
        self.score_threshold = Some(threshold.clamp(0.0, 1.0));
        self
    }

    /// Attaches a `CARA` epistemic [`DispositionProfile`] modulating belief gates and trust weighting.
    #[must_use]
    pub fn with_disposition(mut self, disposition: DispositionProfile) -> Self {
        self.disposition = Some(disposition);
        self
    }

    /// Attaches explicit dynamic multi-signal edge weights (`DW-GRPO`-style).
    #[must_use]
    pub const fn with_signal_weights(mut self, weights: SignalEdgeWeights) -> Self {
        self.signal_weights = Some(weights);
        self
    }

    /// Enables deterministic query-intent-adaptive dynamic edge weighting.
    #[must_use]
    pub fn with_adaptive_signal_weights(mut self) -> Self {
        self.signal_weights = Some(SignalEdgeWeights::for_query_adaptive(&self.query));
        self
    }

    /// Sets a focal center node ID for `Graphiti`-style shortest-path hop-distance reranking.
    #[must_use]
    pub const fn with_focus_node(mut self, focus: NodeId) -> Self {
        self.focus_node = Some(focus);
        self
    }

    /// Selects a named [`SearchRecipe`] preset (`Default`, `FocalProximity`, `EpisodeCorroborated`, `MmrDiverse`).
    #[must_use]
    pub const fn with_recipe(mut self, recipe: SearchRecipe) -> Self {
        self.recipe = recipe;
        self
    }

    /// Scopes retrieval to materialized `Cognee` `NodeSet`s under `mode` (`Any`/`All`/`Exclude`).
    #[must_use]
    pub fn with_node_sets(mut self, sets: Vec<String>, mode: NodeSetMatchMode) -> Self {
        self.node_sets = sets;
        self.node_set_mode = mode;
        self
    }

    /// Sets the `Hyperedge::feedback_weight` influence exponent (`0.0` disables feedback weighting).
    #[must_use]
    pub const fn with_feedback_influence(mut self, influence: f64) -> Self {
        self.feedback_influence = influence;
        self
    }

    /// Attaches context/domain tags.
    #[must_use]
    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.context_tags = tags.into_iter().map(Into::into).collect();
        self
    }

    /// Filters results to specific node kinds.
    #[must_use]
    pub fn with_kinds(mut self, kinds: Vec<NodeKind>) -> Self {
        self.kind_filter = kinds;
        self
    }

    /// Sets a custom temporal query lens.
    #[must_use]
    pub const fn with_temporal(mut self, temporal: TemporalQuery) -> Self {
        self.temporal = temporal;
        self
    }

    /// Sets the empirical skill routing mode.
    #[must_use]
    pub const fn with_routing(mut self, mode: RoutingMode) -> Self {
        self.routing_mode = mode;
        self
    }

    /// Includes `Candidate` nodes (e.g., during exploration or held-out validation).
    #[must_use]
    pub const fn include_candidates(mut self) -> Self {
        self.include_candidates = true;
        self
    }

    /// Isolates retrieval to global nodes plus nodes belonging to `project_id`.
    #[must_use]
    pub fn with_project_scope(mut self, project_id: impl Into<String>) -> Self {
        let p = project_id.into().trim().to_ascii_lowercase();
        self.project_scope = if p.is_empty() || p == "global" {
            None
        } else {
            Some(p)
        };
        self
    }

    /// Switches cross-project scoping to soft similarity penalty (`1.0x` active, `penalty` foreign;
    /// RBAC ACLs and `Private` visibility remain strictly enforced).
    #[must_use]
    pub fn with_soft_project_penalty(mut self, penalty: f64) -> Self {
        self.project_scope_mode = ProjectScopeMode::SoftPenalty(penalty.clamp(0.05, 1.0));
        self
    }

    /// Opts into surfacing TTL-expired memories during current-time queries.
    #[must_use]
    pub const fn with_show_expired(mut self, show: bool) -> Self {
        self.show_expired = show;
        self
    }

    /// Attaches dynamic runtime weighted [`RetrievalCriteria`] for per-query re-scoring.
    #[must_use]
    pub fn with_criteria(mut self, criteria: RetrievalCriteria) -> Self {
        self.criteria = Some(criteria);
        self
    }

    /// Sets the requesting agent identity for `MemCube` ACL enforcement and pinned block visibility.
    #[must_use]
    pub fn with_agent_id(mut self, agent_id: impl Into<String>) -> Self {
        let a = agent_id.into().trim().to_ascii_lowercase();
        self.agent_id = if a.is_empty() { None } else { Some(a) };
        self
    }

    /// Attaches a composable `LEANN`-style [`MetadataFilter`] pre-filter predicate.
    #[must_use]
    pub fn with_filter(mut self, filter: MetadataFilter) -> Self {
        self.metadata_filter = Some(filter);
        self
    }

    /// Limits how many ranked results may originate from any single `source_loc` / session bucket.
    #[must_use]
    pub const fn with_max_per_source(mut self, cap: usize) -> Self {
        self.max_per_source = if cap == 0 { None } else { Some(cap) };
        self
    }

    /// Sets the number of top ranked items to return.
    #[must_use]
    pub const fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }
}

/// Detailed score decomposition for a retrieved node (full explainability for agents & debugging).
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredNode {
    /// Retrieved node ID.
    pub node_id: NodeId,
    /// Node kind.
    pub kind: NodeKind,
    /// Final fused cognitive-spectral score.
    pub score: f64,
    /// Lexical/subword/dense seed score.
    pub lexical_score: f64,
    /// Heat Kernel Hypergraph Diffusion score.
    pub ppr_score: f64,
    /// ACT-R base-level cognitive activation.
    pub actr_score: f64,
    /// Subjective Logic epistemic projection.
    pub belief_score: f64,
    /// Empirical bandit reliability score (`1.0` for non-procedural nodes).
    pub bandit_score: f64,
    /// Any active pitfall warnings attached to this skill/workflow.
    pub pitfall_warnings: Vec<String>,
}

/// Output returned by [`RetrievalEngine::search`].
#[derive(Debug, Clone)]
pub struct RetrievalResult {
    /// Ranked scored nodes in descending score order.
    pub ranked: Vec<ScoredNode>,
    /// Relevant unresolved epistemic conflicts detected among strongly matched facts.
    pub conflict_alerts: Vec<ConflictAlert>,
    /// Calibrated grounding confidence in `[0, 1]`.
    pub confidence: f64,
    /// `true` when no candidate carries sufficient lexical/semantic grounding (safe abstention).
    pub abstained: bool,
}

/// Revision-, ACL-, and TTL-boundary-synced cache for [`CommunityHierarchy`].
#[derive(Debug, Clone)]
pub struct CachedCommunityHierarchy {
    /// Store revision when the hierarchy was built.
    pub revision: u64,
    /// Agent ACL context used to build this view.
    pub agent_id: Option<String>,
    /// Earliest upcoming TTL expiry timestamp strictly after build time (triggers auto-invalidation).
    pub next_expiry: Option<Timestamp>,
    /// Cached two-level attributed community hierarchy.
    pub hierarchy: CommunityHierarchy,
}

/// Stateful retrieval engine wrapping cached lexical, semantic, vector, community & hypergraph indices.
#[derive(Debug, Clone)]
pub struct RetrievalEngine {
    /// Tunable retrieval fusion weights.
    pub weights: RetrievalWeights,
    /// Cached inverted lexical/subword index synced with hypergraph revision.
    pub lexical: LexicalIndex,
    /// Cached corpus-adaptive PPMI + Random-Indexing local dense semantic index.
    pub semantic: LocalSemanticIndex,
    /// Cached CSR-style Current-mode hypergraph topology.
    pub graph_cache: HypergraphCache,
    /// Revision-synced `wiki://` VFS tree cache for sub-millisecond warm directory recursive search.
    pub vfs_cache: VfsIndex,
    /// Incremental inverted episode & tool-trace index for sub-millisecond `session_search`.
    pub session_cache: SessionIndex,
    /// Pure-`std` scalar-quantized `Int8` HNSW Approximate Nearest Neighbor index.
    pub vector_index: HnswIndex,
    /// Pure-`std` Extended `RaBitQ-4bit` (`WHT` + 1-bit POPCNT + 4-bit codes) HNSW ANN index.
    pub rabitq_index: Rabitq4BitHnswIndex,
    /// Pure-`std` `LEANN` zero-vector CSR proximity index (High-Degree Preserving Pruning +
    /// Two-Level batched on-the-fly recomputation, >90% storage reduction vs FP32 HNSW).
    pub leann_index: LeannCsrIndex,
    /// Pure-`std` `TurboQuant` 2/4-bit Lloyd-Max + 1-bit `QJL` Byte-LUT flat vector index
    /// (zero training, native bitmask pre-filtering, incremental `.tq` delta sync).
    pub turboquant_index: TurboQuantIndex,
    /// Optional attached 4-bit `Model2Vec` static neural embedder shared across CLI/MCP/Web/GraphRAG.
    pub local_embedder: Option<Arc<Model2VecModel>>,
    /// Optional attached local `llama.cpp` / Ollama asymmetric dense embedder
    /// (`jina-v5-nano`, `embeddinggemma-300m`, `qwen3-0.6b`, `harrier-270m`, `mdbr-leaf-ir`).
    pub remote_embedder: Option<Arc<LocalModelEmbedder>>,
    /// Optional attached **`SupersonicLabs/Julia-1`** (`llama-server` `/v1/systemone` & `/v1/rerank`)
    /// System-1 neural decision & reranking sidecar.
    pub julia_client: Option<Arc<JuliaClient>>,
    /// Revision-, ACL-, and TTL-synced Attributed Community Hierarchy cache for Global/DRIFT `GraphRAG`.
    pub community_cache: Option<CachedCommunityHierarchy>,
    /// Bounded LRU semantic query cache for repeated/paraphrased 5-stage retrieval queries.
    pub search_cache: SemanticQueryCache<RetrievalResult>,
    /// Bounded LRU semantic query cache for repeated/paraphrased Hybrid `Graph+RAG` queries.
    pub graph_rag_cache: SemanticQueryCache<crate::retrieval::GraphRagResult>,
}

impl Default for RetrievalEngine {
    fn default() -> Self {
        Self::new(RetrievalWeights::default())
    }
}

impl RetrievalEngine {
    /// Constructs a retrieval engine with the given weights.
    #[must_use]
    pub fn new(weights: RetrievalWeights) -> Self {
        Self {
            weights,
            lexical: LexicalIndex::new(),
            semantic: LocalSemanticIndex::new(),
            graph_cache: HypergraphCache::new(),
            vfs_cache: VfsIndex::new(),
            session_cache: SessionIndex::new(),
            vector_index: HnswIndex::default(),
            rabitq_index: Rabitq4BitHnswIndex::default(),
            leann_index: LeannCsrIndex::default(),
            turboquant_index: TurboQuantIndex::default(),
            local_embedder: None,
            remote_embedder: None,
            julia_client: None,
            community_cache: None,
            search_cache: SemanticQueryCache::default(),
            graph_rag_cache: SemanticQueryCache::default(),
        }
    }

    /// Runs the 5-stage retrieval pipeline through the revision-, ACL-, and TTL-safe LRU
    /// [`SemanticQueryCache`], serving repeated or paraphrased queries in microseconds.
    pub fn search_cached(
        &mut self,
        store: &HypergraphStore,
        req: &QueryRequest,
    ) -> RetrievalResult {
        let now = req.temporal.reference_time();
        let temporal_tag = match req.temporal {
            TemporalQuery::Current(_) => "current".to_string(),
            TemporalQuery::PointInTime { valid_at, known_at } => {
                format!("pit:{}:{}", valid_at.raw(), known_at.raw())
            }
            TemporalQuery::AllHistory => "all".to_string(),
        };
        let mut kinds: Vec<&str> = req.kind_filter.iter().map(|k| k.as_str()).collect();
        kinds.sort_unstable();
        let mut tags = req.context_tags.clone();
        tags.sort();
        let flt_fp = req
            .metadata_filter
            .as_ref()
            .map_or(0_u64, MetadataFilter::fingerprint);
        let psm_tag = match req.project_scope_mode {
            ProjectScopeMode::HardIsolate => "hard".to_string(),
            ProjectScopeMode::SoftPenalty(p) => format!("soft:{:016x}", p.to_bits()),
        };
        let crit_fp = req
            .criteria
            .as_ref()
            .map_or(0_u64, RetrievalCriteria::fingerprint);
        let mut ns = req.node_sets.clone();
        ns.sort();
        let fb_bits = req.feedback_influence.to_bits();
        let disp_fp = req
            .disposition
            .as_ref()
            .map_or(0_u64, DispositionProfile::fingerprint);
        let sig_fp = req
            .signal_weights
            .map_or(0_u64, SignalEdgeWeights::fingerprint);
        let emb_fp = self
            .remote_embedder
            .as_ref()
            .map(|r| r.embedder_fingerprint())
            .or_else(|| {
                self.local_embedder
                    .as_ref()
                    .map(|m| crate::model2vec_fingerprint(m))
            })
            .unwrap_or(0);
        let julia_on = self.julia_client.is_some();
        let st_bits = req.score_threshold.map_or(0_u64, f64::to_bits);
        let scope = QueryCacheScope {
            store_revision: store.revision(),
            agent_id: req.agent_id.clone(),
            project_scope: req.project_scope.clone(),
            temporal_tag,
            kind_tag: kinds.join(","),
            tags_key: tags.join(","),
            budget_or_top_k: req.top_k,
            mode_tag: format!(
                "search:cand={}:flt={flt_fp:016x}:mps={}:psm={psm_tag}:exp={}:fgt={}:st={st_bits:016x}:crit={crit_fp:016x}:ns={}:{}:fb={fb_bits:016x}:focus={}:rec={}:disp={disp_fp:016x}:sig={sig_fp:016x}:emb={emb_fp:016x}:julia={julia_on}",
                req.include_candidates,
                req.max_per_source.unwrap_or(0),
                req.show_expired,
                req.show_forgotten,
                req.node_set_mode.as_str(),
                ns.join(","),
                req.focus_node.map_or(0, NodeId::raw),
                req.recipe.as_str()
            ),
        };
        // Fast exact normalized cache lookup first so repeated identical queries incur ZERO
        // HTTP round-trips to a remote `llama-server` embedder!
        if let Some((cached, _sim)) = self.search_cache.get(&req.query, &scope, None, now) {
            return cached;
        }
        let q_emb = if let Some(ref remote) = self.remote_embedder {
            Embedder::embed_query(remote.as_ref(), &req.query)
        } else {
            self.local_embedder
                .as_ref()
                .and_then(|m| Embedder::embed_query(m.as_ref(), &req.query))
        };
        if let Some((cached, _sim)) =
            self.search_cache
                .get(&req.query, &scope, q_emb.as_deref(), now)
        {
            return cached;
        }
        let fresh = if let Some(r) = self.remote_embedder.clone() {
            self.search_with_embedder_inner(store, req, r.as_ref(), q_emb.as_deref())
        } else if let Some(m) = self.local_embedder.clone() {
            self.search_with_embedder_inner(store, req, m.as_ref(), q_emb.as_deref())
        } else {
            self.search_with_embedder_inner(store, req, &NoopEmbedder, None)
        };
        let next_expiry = store
            .nodes()
            .flat_map(|n| [n.expires_at, n.forget_after])
            .flatten()
            .filter(|exp| exp.raw() > now.raw())
            .min();
        self.search_cache
            .insert(&req.query, scope, q_emb, next_expiry, fresh.clone());
        fresh
    }

    /// Returns combined semantic query cache telemetry across `search_cache` & `graph_rag_cache`.
    #[must_use]
    pub fn cache_stats(&self) -> SemanticCacheStats {
        let a = self.search_cache.stats();
        let b = self.graph_rag_cache.stats();
        SemanticCacheStats {
            hits: a.hits + b.hits,
            semantic_hits: a.semantic_hits + b.semantic_hits,
            misses: a.misses + b.misses,
            evictions: a.evictions + b.evictions,
            invalidations: a.invalidations + b.invalidations,
            entries: a.entries + b.entries,
        }
    }

    /// Runs the 5-stage retrieval pipeline using the attached local `llama.cpp`/Ollama embedder
    /// or 4-bit `Model2Vec` embedder if present, or the default zero-dependency embedder otherwise.
    pub fn search(&mut self, store: &HypergraphStore, req: &QueryRequest) -> RetrievalResult {
        if let Some(r) = self.remote_embedder.clone() {
            self.search_with_embedder(store, req, r.as_ref())
        } else if let Some(m) = self.local_embedder.clone() {
            self.search_with_embedder(store, req, m.as_ref())
        } else {
            self.search_with_embedder(store, req, &NoopEmbedder)
        }
    }

    /// Runs the 5-stage retrieval pipeline with an optional external [`Embedder`].
    pub fn search_with_embedder(
        &mut self,
        store: &HypergraphStore,
        req: &QueryRequest,
        embedder: &dyn Embedder,
    ) -> RetrievalResult {
        self.search_with_embedder_inner(store, req, embedder, None)
    }

    fn search_with_embedder_inner(
        &mut self,
        store: &HypergraphStore,
        req: &QueryRequest,
        embedder: &dyn Embedder,
        precomputed_q_emb: Option<&[f32]>,
    ) -> RetrievalResult {
        self.lexical.sync(store);
        // Zero-LLM domain ontology expansion (`Cognee`-inspired `is_a` transitive closure):
        // when no ontology is loaded, this is a zero-cost no-op.
        let ont_expansions = if store.ontology().is_empty() {
            Vec::new()
        } else {
            store.ontology().expand_query_terms(&req.query)
        };
        let effective_query = if ont_expansions.is_empty() {
            req.query.clone()
        } else {
            format!("{} {}", req.query, ont_expansions.join(" "))
        };
        let q_emb = if ont_expansions.is_empty()
            && let Some(pre) = precomputed_q_emb
        {
            Some(pre.to_vec())
        } else {
            embedder.embed_query(&effective_query)
        };

        // Stage 1: Zero-allocation O(touched) inverted lexical/subword/dense seeding.
        let mut seed_signals = self.lexical.score_query_fast(
            store,
            &effective_query,
            &req.context_tags,
            q_emb.as_deref(),
        );

        // Stage 1A: Sub-millisecond O(log N) Extended RaBitQ-4bit HNSW neural dense fusion
        // (activates automatically when `rabitq_index` is populated with matching-dim vectors,
        // e.g. from native 4-bit `Model2VecModel` or `<300M` `LocalModelEmbedder`!).
        let max_lex_cov_pre = seed_signals
            .values()
            .map(|s| s.term_coverage)
            .fold(0.0_f64, f64::max);
        if let Some(ref qv) = q_emb
            && !self.rabitq_index.is_empty()
            && self.rabitq_index.dim() == qv.len()
        {
            let dense_hits = self.rabitq_index.search(qv, 48, Some(64));
            let max_d = dense_hits
                .first()
                .map_or(0.0_f64, |&(_, s)| f64::from(s).max(0.0));
            if max_d > 0.20 {
                for (rank, (nid, raw_sim)) in dense_hits.into_iter().enumerate() {
                    let sim = f64::from(raw_sim).clamp(0.0, 1.0);
                    if sim < 0.20 {
                        continue;
                    }
                    // Calibrated dense strength blending absolute cosine + relative rank RRF.
                    let sim_rel = (sim / max_d).clamp(0.0, 1.0);
                    let sim_abs = ((sim - 0.18) / 0.62).clamp(0.0, 1.0);
                    let rrf_norm = (26.0 / (25.0 + (rank + 1) as f64)).clamp(0.0, 1.0);
                    let dense_score =
                        (0.45 * sim_rel + 0.30 * sim_abs + 0.25 * rrf_norm).clamp(0.0, 1.0);

                    let entry = seed_signals.entry(nid).or_default();
                    entry.dense = entry.dense.max(sim);
                    // Strictly monotonic hybrid fusion:
                    // - Lexical + neural agreement receives a synergistic boost (`sqrt(lex * dense)`).
                    // - Zero-lexical-overlap semantic hits only dominate when lexical coverage is weak
                    //   (`max_lex_cov_pre < 0.35`), preventing noisy short turns from hijacking strong
                    //   exact speaker/keyword matches!
                    let blended = if entry.bm25 >= 0.08 {
                        let synergy = (entry.fused * dense_score).sqrt();
                        (0.62 * entry.fused + 0.26 * dense_score + 0.16 * synergy).clamp(0.0, 1.0)
                    } else if max_lex_cov_pre < 0.35 {
                        (dense_score * 0.78).clamp(0.0, 0.85)
                    } else {
                        (dense_score * 0.38).clamp(0.0, 0.48)
                    };
                    entry.fused = entry.fused.max(blended);
                }
            }
        }

        // Stage 1B: Adaptive ColBERT-MaxSim Local PPMI Semantic Channel
        // (zero-dependency pure synonym & paraphrase recall; skipped on >2k corpora when lexical already hits!).
        let max_lex_cov = seed_signals
            .values()
            .map(|s| s.term_coverage)
            .fold(0.0_f64, f64::max);
        let run_local_sem = q_emb.is_none()
            && (store.node_count() <= 1200 || (store.node_count() <= 2500 && max_lex_cov < 0.35));
        if run_local_sem {
            self.semantic.sync(store);
            let q_text = if req.context_tags.is_empty() {
                req.query.clone()
            } else {
                format!("{} {}", req.query, req.context_tags.join(" "))
            };
            let sem_hits = self.semantic.score_maxsim(&q_text, 0.26);
            let mut sem_pairs: Vec<(NodeId, f64)> = sem_hits.into_iter().collect();
            sem_pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            sem_pairs.truncate(24);
            for (nid, sim) in sem_pairs {
                let entry = seed_signals.entry(nid).or_default();
                entry.dense = entry.dense.max(sim);
                // Strictly monotonic semantic fusion: full zero-overlap synonym bridge when lexical
                // coverage is sparse (`max_lex_cov < 0.35`), and smooth monotonic blending when
                // strong lexical matches already exist so zero-overlap nodes never hijack top lexical hits!
                let sem_boost = if entry.bm25 < 0.10 && max_lex_cov < 0.35 {
                    (sim * 0.88).clamp(0.0, 0.90)
                } else {
                    (0.76 * entry.fused + 0.24 * sim).clamp(0.0, 1.0)
                };
                entry.fused = entry.fused.max(sem_boost);
            }
        } else if q_emb.is_none() && max_lex_cov < 0.25 {
            // High-scale (>2.5K..25K+ nodes) zero-overlap synonym fallback:
            // 1. Prefer live corpus OntologySchema expansions when present (domain-agnostic!).
            // 2. Fall back to `DEV_SYNONYM_GROUPS` only on un-ontologized cold-start corpora,
            //    gated by >= 45% query-token coverage so partial-OOD queries abstain cleanly.
            let onto_syns: Vec<String> = if store.ontology().is_empty() {
                Vec::new()
            } else {
                store.ontology().expand_query_terms(&effective_query)
            };
            let (syns, syn_cov) = if onto_syns.is_empty() {
                let (dev_syns, matched_toks, total_toks) =
                    expand_dev_synonym_terms_with_coverage(&effective_query);
                let cov = if total_toks == 0 {
                    0.0
                } else {
                    matched_toks as f64 / total_toks as f64
                };
                (dev_syns, cov)
            } else {
                (onto_syns, 0.85_f64)
            };
            if !syns.is_empty() && syn_cov >= 0.45 {
                let syn_query = syns.join(" ");
                let syn_signals =
                    self.lexical
                        .score_query_fast(store, &syn_query, &req.context_tags, None);
                let cov_scale = syn_cov.sqrt();
                for (nid, s) in syn_signals {
                    if s.fused >= 0.22 {
                        let entry = seed_signals.entry(nid).or_default();
                        let scaled = (s.fused * 0.80 * cov_scale).clamp(0.0, 0.85);
                        entry.dense = entry.dense.max(scaled);
                        entry.fused = entry.fused.max(scaled);
                    }
                }
            }
        }

        let raw_seed_map: BTreeMap<NodeId, f64> =
            seed_signals.iter().map(|(&id, s)| (id, s.fused)).collect();

        // Stage 2: Sparse-frontier Heat Kernel Hypergraph Diffusion (k >= 1).
        let mut ppr_cfg = self.weights.ppr;
        ppr_cfg.feedback_influence = req.feedback_influence;
        if let Some(sw) = req.signal_weights {
            if sw.is_neutral() {
                let mut top_seeds: Vec<(NodeId, f64)> =
                    raw_seed_map.iter().map(|(&id, &s)| (id, s)).collect();
                top_seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let seed_ids: Vec<NodeId> =
                    top_seeds.into_iter().take(8).map(|(id, _)| id).collect();
                ppr_cfg.signal_weights =
                    SignalEdgeWeights::for_store_seeds(store, &seed_ids, &req.query);
            } else {
                ppr_cfg.signal_weights = sw;
            }
        }
        let ppr_scores = run_hypergraph_diffusion_cached(
            store,
            &mut self.graph_cache,
            &raw_seed_map,
            req.temporal,
            ppr_cfg,
        );

        let activated_context: BTreeSet<NodeId> = seed_signals
            .iter()
            .filter(|(_, s)| s.fused >= 0.25)
            .map(|(&id, _)| id)
            .chain(
                ppr_scores
                    .iter()
                    .filter(|(_, s)| **s >= 0.30)
                    .map(|(&id, _)| id),
            )
            .collect();

        // Union of candidate IDs that have non-zero lexical OR hypergraph activation (avoids scanning O(N)!).
        let mut active_candidates: Vec<NodeId> = seed_signals
            .keys()
            .chain(ppr_scores.keys())
            .copied()
            .collect();
        active_candidates.sort_unstable();
        active_candidates.dedup();

        let ref_time = req.temporal.reference_time();
        let procedural_only =
            !req.kind_filter.is_empty() && req.kind_filter.iter().all(|k| k.is_procedural());
        let has_procedural_candidate = active_candidates
            .iter()
            .any(|&id| store.node(id).is_some_and(|n| n.kind.is_procedural()));
        let procedural_intent = detect_procedural_intent_from_corpus(
            store,
            &req.query,
            &seed_signals,
            &ppr_scores,
            has_procedural_candidate,
        );

        let mut scored = Vec::with_capacity(active_candidates.len());
        let w = self.weights;
        let base_norm = (w.w_lexical + w.w_ppr + w.w_actr + w.w_belief).max(1e-9);

        for nid in active_candidates {
            let Some(node) = store.node(nid) else {
                continue;
            };
            // Bi-temporal & lifecycle validity gate.
            let status_ok = match req.temporal {
                TemporalQuery::Current(_) => {
                    node.status == NodeStatus::Active
                        || (req.include_candidates && node.status == NodeStatus::Candidate)
                }
                TemporalQuery::PointInTime { .. } => {
                    !matches!(node.status, NodeStatus::Disputed | NodeStatus::Archived)
                        && (node.status != NodeStatus::Candidate || req.include_candidates)
                }
                TemporalQuery::AllHistory => true,
            };
            let expired_opt_in = req.show_expired
                && matches!(req.temporal, TemporalQuery::Current(_))
                && node.expires_at.is_some()
                && node.is_expired_at(ref_time)
                && matches!(node.status, NodeStatus::Active | NodeStatus::Archived);
            if !expired_opt_in && (!status_ok || !node.temporal.matches(req.temporal)) {
                continue;
            }
            // `MemLifecycle` TTL expiration gate: expired ephemeral nodes stay invisible unless `show_expired`.
            if !req.show_expired
                && matches!(req.temporal, TemporalQuery::Current(_))
                && node.is_expired_at(ref_time)
            {
                continue;
            }
            // `Supermemory` auditable soft-forget gate: hidden unless explicitly requested (`show_forgotten`).
            if !req.show_forgotten
                && matches!(req.temporal, TemporalQuery::Current(_))
                && node.is_forgotten_at(ref_time)
            {
                continue;
            }
            // `MemCube` multi-agent RBAC visibility gate: zero cross-agent private memory leakage!
            if !node.access.can_read(req.agent_id.as_deref()) {
                continue;
            }
            // Project-scope isolation gate: strict `HardIsolate` (default) or `SoftPenalty(mult)`.
            let mut soft_project_mult = 1.0_f64;
            if let Some(ref active_proj) = req.project_scope
                && let Some(ref node_proj) = node.project_scope
                && node_proj != active_proj
            {
                match req.project_scope_mode {
                    ProjectScopeMode::HardIsolate => continue,
                    ProjectScopeMode::SoftPenalty(mult) => {
                        soft_project_mult = mult.clamp(0.05, 1.0);
                    }
                }
            }
            if !req.kind_filter.is_empty() && !req.kind_filter.contains(&node.kind) {
                continue;
            }
            if node.kind == NodeKind::Episode && req.kind_filter.is_empty() {
                continue;
            }
            if is_node_set_anchor(node) {
                continue;
            }
            if !req.node_sets.is_empty()
                && !matches_node_set_filter(store, nid, &req.node_sets, req.node_set_mode)
            {
                continue;
            }
            if let Some(ref flt) = req.metadata_filter
                && !flt.matches(node)
            {
                continue;
            }
            // Optional `CARA` epistemic disposition gate & trust multiplier (`hindsight`-inspired).
            let mut disposition_mult = 1.0_f64;
            if let Some(ref disp) = req.disposition {
                let has_receipt = node
                    .extra_frontmatter
                    .get("poem_receipt_id")
                    .and_then(|rid| store.execution_receipt(rid))
                    .is_some_and(|r| r.exit_code == 0 && verify_execution_receipt(store, r));
                let is_disputed = node.status == NodeStatus::Disputed;
                let Some(dm) =
                    disp.evaluate_node_multiplier(node, has_receipt, is_disputed, ref_time)
                else {
                    continue;
                };
                disposition_mult = dm;
            }

            let lex = seed_signals.get(&nid).map_or(0.0, |s| s.fused);
            let ppr = ppr_scores.get(&nid).copied().unwrap_or(0.0);
            if lex <= 1e-5 && ppr <= 1e-5 {
                continue;
            }

            let actr = node.cognitive_activation(ref_time);
            let belief = node.opinion.projected_probability();

            let mut base_score =
                (w.w_lexical * lex + w.w_ppr * ppr + w.w_actr * actr + w.w_belief * belief)
                    / base_norm;

            // Relevance gate: ensure ACT-R / belief never lift noise nodes.
            let relevance_mass = lex.max(ppr).sqrt().clamp(0.05, 1.0);
            base_score *= 0.30 + 0.70 * relevance_mass;

            // Intent-aware Anchor-to-Answer structural lift:
            // When troubleshooting or requesting procedures, prioritize actionable destinations
            // (Skills, Workflows, WikiPages) reached via multi-hop diffusion over echoing raw seed symptoms!
            if procedural_intent {
                match node.kind {
                    NodeKind::Workflow if node.status == NodeStatus::Active => base_score *= 1.40,
                    NodeKind::Skill => base_score *= if ppr > 0.25 { 1.48 } else { 1.25 },
                    NodeKind::WikiPage => base_score *= if ppr > 0.25 { 1.30 } else { 1.12 },
                    NodeKind::Fact | NodeKind::Entity
                        if has_procedural_candidate
                            && lex > 0.55
                            && !store.incident_edges(nid).is_empty() =>
                    {
                        // Pure lexical seed anchor: dampen slightly so the discovered remedy/bridge leads!
                        base_score *= 0.70;
                    }
                    _ => {}
                }
            } else if node.kind == NodeKind::Workflow && node.status == NodeStatus::Active {
                base_score *= 1.06;
            }

            // Stage 5: Bayesian Decision-Theoretic Expected Utility Routing for procedural nodes!
            let mut bandit_score = 1.0;
            let mut pitfall_warnings = Vec::new();
            if node.kind.is_procedural() {
                bandit_score =
                    node.bandit
                        .routing_score(&req.context_tags, req.routing_mode, nid.raw());

                if procedural_only {
                    // Pure procedural routing: E[U(skill | q)] = P(Relevant)^eta * P(Succeeds)^kappa.
                    // Sublinear relevance prevents keyword-stuffed broken trap skills from beating
                    // resilient domain skills once empirical failure evidence arrives!
                    let rel_term = base_score.clamp(1e-4, 1.0).powf(0.42);
                    let util_term = bandit_score
                        .clamp(0.02, 1.0)
                        .powf(w.w_bandit.clamp(0.8, 3.0));
                    base_score = rel_term * util_term;
                } else if node.bandit.trials > 0 {
                    // Mixed-knowledge query: modulate strongly by empirical reliability once trials exist.
                    let util_factor = (0.08 + 1.35 * bandit_score.powf(1.45)).clamp(0.08, 1.45);
                    base_score *= util_factor;
                }

                for pf_id in store.pitfalls_of(nid) {
                    if activated_context.contains(&pf_id)
                        && let Some(pf_node) = store.node(pf_id)
                    {
                        base_score *= 1.0 - w.pitfall_penalty.clamp(0.0, 0.90);
                        pitfall_warnings
                            .push(format!("Pitfall ({pf_id}): {}", pf_node.content.digest));
                    }
                }
            }

            if soft_project_mult < 1.0 {
                base_score *= soft_project_mult;
            }
            if (disposition_mult - 1.0).abs() > 1e-9 {
                base_score *= disposition_mult;
            }
            if let Some(ref crit) = req.criteria
                && !crit.is_empty()
            {
                let cs = crit.evaluate(node, ref_time);
                let alpha = crit.blend_alpha.clamp(0.0, 1.0);
                base_score *= (1.0 - alpha) + alpha * (0.5 + cs);
            }

            scored.push(ScoredNode {
                node_id: nid,
                kind: node.kind,
                score: base_score,
                lexical_score: lex,
                ppr_score: ppr,
                actr_score: actr,
                belief_score: belief,
                bandit_score,
                pitfall_warnings,
            });
        }

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        // Stage 3B: Single-Speaker Conversational Ownership Boost & 4-Bit Token-Level `ColBERT MaxSim` Reranking.
        if !procedural_only && scored.len() >= 2 {
            apply_single_speaker_ownership_boost(store, &req.query, &mut scored);

            if q_emb.is_some() {
                let pool_n = scored.len().min(20);
                let doc_texts: Vec<&str> = scored[..pool_n]
                    .iter()
                    .map(|item| {
                        store
                            .node(item.node_id)
                            .map_or("", |n| n.content.full.as_str())
                    })
                    .collect();
                if let Some(ms_scores) = embedder.maxsim_batch(&req.query, &doc_texts) {
                    let max_ms = ms_scores.iter().copied().fold(0.0_f64, f64::max);
                    if max_ms > 0.05 {
                        for (item, &ms) in scored[..pool_n].iter_mut().zip(ms_scores.iter()) {
                            let ms_rel = (ms / max_ms).clamp(0.0, 1.0);
                            let ms_signal = (0.55 * ms + 0.45 * ms_rel).clamp(0.0, 1.0);
                            // Smooth scale-invariant multiplicative rerank (`0.84x .. 1.16x`):
                            // lifts sharp token-level exact/synonym matches inside long multi-topic turns!
                            item.score *= 0.84 + 0.32 * ms_signal;
                        }
                    }
                }
            }

            // Stage 3B-ii: Optional `SupersonicLabs/Julia-1` (`llama-server` `/v1/rerank` or
            // `/v1/systemone`) System-1 neural reranking over top-8 candidates (graceful fallback).
            if let Some(ref julia) = self.julia_client {
                let pool_n = scored.len().min(req.top_k.clamp(6, 8));
                let docs: Vec<String> = scored[..pool_n]
                    .iter()
                    .map(|item| {
                        store.node(item.node_id).map_or_else(String::new, |n| {
                            format!("{}\n{}", n.title, n.content.digest)
                        })
                    })
                    .collect();
                if let Ok(rr) = julia.rerank(&req.query, &docs)
                    && !rr.is_empty()
                {
                    let max_r = rr
                        .iter()
                        .map(|&(_, s)| s.max(0.0))
                        .fold(0.0_f64, f64::max)
                        .max(1e-6);
                    for (idx, raw_s) in rr {
                        if let Some(item) = scored.get_mut(idx) {
                            let norm = (raw_s.max(0.0) / max_r).clamp(0.0, 1.0);
                            item.score = (0.55 * item.score + 0.45 * norm).clamp(0.0, 2.0);
                        }
                    }
                }
            }

            scored.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.node_id.cmp(&b.node_id))
            });
        }

        // Stage 3C: `Graphiti`-inspired Focal Center-Node Hop-Distance Reranking,
        // Cross-Episode Corroboration Reranking, and Greedy MMR Diversity Reranking!
        if let Some(focus_id) = req.focus_node {
            let dists = bfs_hop_distances(store, focus_id, req.temporal, 4);
            let strong = req.recipe == SearchRecipe::FocalProximity;
            for item in &mut scored {
                let mult = match dists.get(&item.node_id) {
                    Some(&0) => {
                        // Focal anchor itself: keep strong only when directly matched lexically;
                        // never let a pure structural anchor outrank its query-matching 1-hop facts!
                        if item.lexical_score >= 0.05 {
                            if strong { 1.15 } else { 1.08 }
                        } else if strong {
                            0.45
                        } else {
                            0.72
                        }
                    }
                    Some(&d) => {
                        let prox = 1.0 / (d as f64);
                        if strong {
                            0.45 + 1.20 * prox
                        } else {
                            0.72 + 0.68 * prox
                        }
                    }
                    None => {
                        if strong {
                            0.40
                        } else {
                            0.70
                        }
                    }
                };
                item.score *= mult;
            }
            scored.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.node_id.cmp(&b.node_id))
            });
        }
        if req.recipe == SearchRecipe::EpisodeCorroborated {
            let ep_weights = compute_episode_corroboration_weights(store);
            for item in &mut scored {
                if item.kind == NodeKind::Episode {
                    item.score *= 0.60;
                } else {
                    let w_ep = ep_weights.get(&item.node_id).copied().unwrap_or(0.0);
                    let boost = 0.72 + 0.78 * (1.0 - (-0.55 * w_ep).exp());
                    item.score *= boost;
                }
            }
            scored.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.node_id.cmp(&b.node_id))
            });
        }
        if req.recipe == SearchRecipe::MmrDiverse && scored.len() > 2 {
            apply_mmr_rerank(&self.lexical, &mut scored, req.top_k, 0.68);
        }
        // `QAnything`-inspired post-rerank strict relevance floor: drop below-threshold noise cleanly.
        if let Some(thresh) = req.score_threshold {
            scored.retain(|item| item.score >= thresh);
        }
        if let Some(cap) = req.max_per_source
            && cap > 0
        {
            let mut per_bucket: BTreeMap<String, usize> = BTreeMap::new();
            scored.retain(|item| {
                let bucket = store.node(item.node_id).map_or_else(
                    || item.node_id.to_string(),
                    |n| {
                        n.tags
                            .iter()
                            .find(|t| t.starts_with("session:"))
                            .cloned()
                            .or_else(|| {
                                n.source_loc
                                    .as_deref()
                                    .map(|loc| loc.split(':').next().unwrap_or(loc).to_string())
                            })
                            .unwrap_or_else(|| item.node_id.to_string())
                    },
                );
                let count = per_bucket.entry(bucket).or_insert(0);
                if *count >= cap {
                    false
                } else {
                    *count += 1;
                    true
                }
            });
        }
        scored.truncate(req.top_k);

        // O(1) slot-indexed conflict check ONLY on strongly matched top facts (zero O(N) full scan!).
        let top1_score = scored.first().map_or(0.0, |s| s.score);
        let conflict_alerts = match req.temporal {
            TemporalQuery::Current(now) => {
                let mut alerts = Vec::new();
                let mut seen_slots = BTreeSet::new();
                for item in scored
                    .iter()
                    .filter(|s| s.score >= 0.55 * top1_score && s.lexical_score >= 0.25)
                {
                    let Some(node) = store.node(item.node_id) else {
                        continue;
                    };
                    let Some(ref claim) = node.claim_key else {
                        continue;
                    };
                    let slot = claim.slot_id();
                    if !seen_slots.insert(slot.clone()) {
                        continue;
                    }
                    let peers: Vec<NodeId> = store
                        .facts_in_slot(&slot)
                        .iter()
                        .copied()
                        .filter(|&pid| {
                            store.node(pid).is_some_and(|p| {
                                p.status == NodeStatus::Active
                                    && p.temporal.is_valid_at(now)
                                    && p.temporal.tx_to.is_none()
                            })
                        })
                        .collect();
                    for i in 0..peers.len() {
                        for j in (i + 1)..peers.len() {
                            if let (Some(a), Some(b)) = (store.node(peers[i]), store.node(peers[j]))
                                && let (Some(ca), Some(cb)) = (&a.claim_key, &b.claim_key)
                                && ca.conflicts_with(cb)
                            {
                                alerts.push(ConflictAlert {
                                    slot_id: slot.clone(),
                                    existing_node: a.id,
                                    incoming_node: b.id,
                                    conflict_score: a.opinion.opposition_conflict(b.opinion),
                                    summary: format!("{slot}: '{}' vs '{}'", ca.value, cb.value),
                                });
                            }
                        }
                    }
                }
                alerts
            }
            _ => Vec::new(),
        };

        // Calibrated grounding confidence & safe abstention detection:
        // Requires either meaningful raw BM25+term coverage OR genuine ColBERT MaxSim/trigram similarity.
        let max_seed_grounding = seed_signals
            .values()
            .map(|sig| {
                let lex_strength = if sig.raw_bm25 >= 2.2 {
                    (0.55 * sig.term_coverage + 0.45 * (sig.raw_bm25 / 8.0).min(1.0)).min(1.0)
                } else {
                    0.35 * sig.term_coverage
                };
                lex_strength
                    .max(if sig.dense >= 0.30 { sig.dense } else { 0.0 })
                    .max(if sig.trigram >= 0.38 {
                        sig.trigram
                    } else {
                        0.0
                    })
            })
            .fold(0.0_f64, f64::max);

        let confidence = (0.50 * top1_score + 0.50 * max_seed_grounding).clamp(0.0, 1.0);
        let abstained = scored.is_empty() || max_seed_grounding < 0.28 || top1_score < 0.16;

        RetrievalResult {
            ranked: scored,
            conflict_alerts,
            confidence,
            abstained,
        }
    }

    /// Runs retrieval and packs the optimal multi-resolution subset under `packer_cfg.token_budget`.
    pub fn pack(
        &mut self,
        store: &HypergraphStore,
        req: &QueryRequest,
        packer_cfg: PackerConfig,
    ) -> ContextPacket {
        let mut pool_req = req.clone();
        pool_req.top_k = req.top_k.max(32);
        let result = self.search(store, &pool_req);
        pack_context_for_agent(
            store,
            &self.lexical,
            &result,
            packer_cfg,
            req.agent_id.as_deref(),
        )
    }
}

/// Applies a gentle ownership boost when a multi-party dialogue query explicitly targets
/// a single known conversational speaker (e.g., `"What did Caroline paint?"`), preventing
/// vocative greetings inside the other speaker's turns (`"Thanks, Caroline!"`) from
/// overshadowing the named speaker's own turns. No-op for single-user or multi-speaker queries.
fn apply_single_speaker_ownership_boost(
    store: &HypergraphStore,
    query: &str,
    scored: &mut [ScoredNode],
) {
    let pool_n = scored.len().min(40);
    let mut speakers: BTreeSet<String> = BTreeSet::new();
    for item in &scored[..pool_n] {
        if let Some(node) = store.node(item.node_id)
            && let Some(spk) = extract_turn_speaker(&node.title)
        {
            speakers.insert(spk);
        }
    }
    if speakers.len() < 2 {
        return;
    }

    let q_words: BTreeSet<String> = query
        .split_whitespace()
        .map(|w| {
            let clean = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
            let clean = clean.strip_suffix("'s").unwrap_or(clean);
            clean.to_ascii_lowercase()
        })
        .filter(|w| w.len() >= 2)
        .collect();

    let mentioned: Vec<&String> = speakers.iter().filter(|s| q_words.contains(*s)).collect();
    if mentioned.len() != 1 {
        return;
    }
    let target = mentioned[0].as_str();

    for item in &mut scored[..pool_n] {
        let Some(node) = store.node(item.node_id) else {
            continue;
        };
        let Some(turn_spk) = extract_turn_speaker(&node.title) else {
            continue;
        };
        if turn_spk == target {
            item.score *= 1.07;
        } else {
            let body_l = node.content.full.to_ascii_lowercase();
            let mentions_target = contains_ascii_word(&body_l, target);
            let only_vocative = mentions_target && is_likely_vocative_address(&body_l, target);
            if !mentions_target || only_vocative {
                item.score *= 0.94;
            }
        }
    }
}

/// Extracts a named conversational speaker from `"{Speaker} (t=...)"` titles, ignoring generic roles.
pub(crate) fn extract_turn_speaker(title: &str) -> Option<String> {
    let (prefix, rest) = title.split_once(" (t=")?;
    if !rest.ends_with(')') {
        return None;
    }
    let spk = prefix.trim().to_ascii_lowercase();
    if spk.len() < 2
        || matches!(
            spk.as_str(),
            "user" | "assistant" | "system" | "tool" | "human" | "agent" | "bot" | "ai"
        )
    {
        return None;
    }
    Some(spk)
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0_usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let end = abs + needle.len();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Heuristic detecting vocative greetings (`"Thanks, Melanie!"`, `"Hey Caroline,"`, `"Yep, Mel!"`)
/// where the addressee's name appears solely as direct address while the speaker talks about themselves.
fn is_likely_vocative_address(body_lower: &str, name: &str) -> bool {
    let comma_name = format!(", {name}");
    let hey_name = format!("hey {name}");
    let hi_name = format!("hi {name}");
    let thanks_name = format!("thanks {name}");
    let name_excl = format!("{name}!");
    let name_comma = format!("{name},");
    body_lower.contains(&comma_name)
        || body_lower.contains(&hey_name)
        || body_lower.contains(&hi_name)
        || body_lower.contains(&thanks_name)
        || body_lower.starts_with(&name_excl)
        || body_lower.starts_with(&name_comma)
}

/// Corpus-driven + structural procedural intent detector (zero hardcoded domain error names).
///
/// Combines:
/// 1. **Live Hypergraph Procedural Affinity:** Whether an active `Skill`/`Workflow` matched an
///    explicit trigger (`trigger_hit > 0`), strong lexical seed (`fused >= 0.42`), or received
///    multi-hop `SkillAppliesTo`/`WorkflowStep` PPR diffusion (`ppr >= 0.25`).
/// 2. **Grammatical / Diagnostic Structure:** Procedural question syntax (`how to/do/can/should`,
///    `steps to`, `fix`, `debug`, `procedure`) or structural diagnostic codes (all-caps
///    `UPPER_SNAKE` tokens like `ERR_...` / `ECONN...` / `SIG...`).
fn detect_procedural_intent_from_corpus(
    store: &HypergraphStore,
    query: &str,
    seed_signals: &BTreeMap<NodeId, crate::retrieval::lexical::SeedSignals>,
    ppr_scores: &BTreeMap<NodeId, f64>,
    has_procedural_candidate: bool,
) -> bool {
    if has_procedural_candidate {
        let mut proc_trigger_or_graph = false;
        let mut max_proc_lex = 0.0_f64;
        let mut max_fact_lex = 0.0_f64;

        for (&nid, sig) in seed_signals {
            if let Some(node) = store.node(nid) {
                if node.kind.is_procedural() {
                    if sig.trigger_hit > 0.0 {
                        proc_trigger_or_graph = true;
                    }
                    max_proc_lex = max_proc_lex.max(sig.fused);
                } else {
                    max_fact_lex = max_fact_lex.max(sig.fused);
                }
            }
        }
        if !proc_trigger_or_graph {
            for (&nid, &ppr) in ppr_scores {
                if ppr >= 0.28
                    && store
                        .node(nid)
                        .is_some_and(|n| n.kind.is_procedural() && n.status == NodeStatus::Active)
                {
                    proc_trigger_or_graph = true;
                    break;
                }
            }
        }
        if proc_trigger_or_graph || (max_proc_lex >= 0.45 && max_proc_lex >= 0.72 * max_fact_lex) {
            return true;
        }
    }

    // Structural diagnostic symbol detection (`UPPER_SNAKE` error code or 4..=12 char ALL-CAPS
    // fault identifier with underscore/digits, zero hardcoded error names!).
    let has_diagnostic_code = query.split_whitespace().any(|raw| {
        let tok = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        tok.len() >= 4
            && tok.contains('_')
            && tok
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
            && tok.chars().any(|c| c.is_ascii_uppercase())
    });
    if has_diagnostic_code {
        return true;
    }

    // Exact whole-word procedural question grammar (no substring `.contains()`).
    let words: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let has_how_bigram = words.windows(2).any(|w| {
        (w[0] == "how" && matches!(w[1].as_str(), "to" | "do" | "can" | "should" | "would"))
            || (w[0] == "steps" && w[1] == "to")
    });
    let has_action_verb = words.iter().any(|w| {
        matches!(
            w.as_str(),
            "fix"
                | "debug"
                | "troubleshoot"
                | "deploy"
                | "migrate"
                | "procedure"
                | "runbook"
                | "playbook"
                | "workflow"
                | "guide"
        )
    });
    has_how_bigram || has_action_verb
}

/// Computes bounded shortest-path hop distances from `focus_id` over active edges matching
/// `temporal` (`Graphiti`-inspired `node_distance` reranker).
fn bfs_hop_distances(
    store: &HypergraphStore,
    focus_id: NodeId,
    temporal: TemporalQuery,
    max_hops: usize,
) -> BTreeMap<NodeId, usize> {
    let mut dists = BTreeMap::new();
    if store.node(focus_id).is_none() {
        return dists;
    }
    dists.insert(focus_id, 0);
    let mut queue = VecDeque::new();
    queue.push_back((focus_id, 0_usize));

    while let Some((cur, d)) = queue.pop_front() {
        if d >= max_hops {
            continue;
        }
        for &eid in store.incident_edges(cur) {
            let Some(edge) = store.edge(eid) else {
                continue;
            };
            if !edge.temporal.matches(temporal) {
                continue;
            }
            for p in &edge.participants {
                if p.node != cur && !dists.contains_key(&p.node) {
                    dists.insert(p.node, d + 1);
                    queue.push_back((p.node, d + 1));
                }
            }
        }
    }
    dists
}

/// Aggregates cross-episode corroboration weights for every node across persisted `EpisodeRecord`s
/// and `EdgeKind::EpisodeTrace` hyperedges (`Graphiti`-inspired `episode_mentions` reranker).
fn compute_episode_corroboration_weights(store: &HypergraphStore) -> BTreeMap<NodeId, f64> {
    let mut weights: BTreeMap<NodeId, f64> = BTreeMap::new();
    for ep in store.episodes() {
        let mut seen_useful = BTreeSet::new();
        for &nid in &ep.useful_nodes {
            if seen_useful.insert(nid) {
                *weights.entry(nid).or_insert(0.0) += 2.0;
            }
        }
        let mut seen_ret = BTreeSet::new();
        for &nid in &ep.retrieved_nodes {
            if !seen_useful.contains(&nid) && seen_ret.insert(nid) {
                *weights.entry(nid).or_insert(0.0) += 0.5;
            }
        }
    }
    for edge in store.edges() {
        if edge.kind == crate::model::EdgeKind::EpisodeTrace && edge.temporal.valid_to.is_none() {
            for p in &edge.participants {
                if store
                    .node(p.node)
                    .is_some_and(|n| n.kind != NodeKind::Episode)
                {
                    *weights.entry(p.node).or_insert(0.0) += 0.75;
                }
            }
        }
    }
    weights
}

/// Applies greedy Maximal Marginal Relevance (`MMR`) reranking over the top candidate pool
/// using the flat contiguous trigram arena to maximize diversity alongside relevance.
fn apply_mmr_rerank(
    lexical: &LexicalIndex,
    scored: &mut Vec<ScoredNode>,
    top_k: usize,
    lambda: f64,
) {
    let pool_len = scored.len().min(top_k.saturating_mul(3).max(16));
    let mut pool: Vec<ScoredNode> = scored.drain(..pool_len).collect();
    let max_score = pool
        .iter()
        .map(|s| s.score)
        .fold(0.0_f64, f64::max)
        .max(1e-9);

    let mut selected: Vec<ScoredNode> = Vec::with_capacity(pool.len());
    let mut used = vec![false; pool.len()];

    while selected.len() < top_k.min(pool.len()) {
        let mut best_idx = None;
        let mut best_mmr = f64::NEG_INFINITY;
        for (i, cand) in pool.iter().enumerate() {
            if used[i] {
                continue;
            }
            let rel = (cand.score / max_score).clamp(0.0, 1.0);
            let max_sim = selected
                .iter()
                .map(|sel| {
                    match (
                        lexical.node_trigrams(cand.node_id),
                        lexical.node_trigrams(sel.node_id),
                    ) {
                        (Some(a), Some(b)) => crate::retrieval::lexical::trigram_slice_cosine(a, b),
                        _ => 0.0,
                    }
                })
                .fold(0.0_f64, f64::max);
            let mmr = lambda * rel - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = Some(i);
            }
        }
        let Some(pick) = best_idx else {
            break;
        };
        used[pick] = true;
        selected.push(pool[pick].clone());
    }

    // Preserve any unpicked pool items after the MMR-ordered prefix, then re-attach tail.
    for (i, item) in pool.drain(..).enumerate() {
        if !used[i] {
            selected.push(item);
        }
    }
    selected.append(scored);
    *scored = selected;
}
