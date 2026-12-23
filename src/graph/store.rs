//! Indexed in-memory store for the bi-temporal attributed hypergraph.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::evolve::{
    DecisionRegistry, DialecticModel, EvolutionLedger, ExecutionReceipt, GovernanceRegistry,
    Instinct, MentalModel, MentalModelRegistry, RejectedEdit,
};
use crate::graph::{
    BranchRegistry, ChartRegistry, CoAccessTracker, ConsolidationQueue, SemanticCatalog,
};
use crate::ingest::LineageTrackingTable;
use crate::model::{
    ActrTrace, BanditStats, BiTemporal, BlockEditOp, BlockEditOutcome, CoreMemoryBlock, EdgeId,
    EdgeKind, EpisodeId, Hyperedge, Node, NodeDraft, NodeId, NodeKind, NodeStatus, OntologySchema,
    Opinion, Participant, ParticipantRole, TeamRegistry, TemporalQuery, TierContent, Timestamp,
    apply_block_edit,
};
use crate::retrieval::{CustomCategoryRegistry, FaqRegistry};

/// Outcome classification for an executed agent episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EpisodeOutcome {
    /// Task succeeded completely and passed checks.
    Success,
    /// Task partially succeeded or needed recovery.
    Partial,
    /// Task failed or hit an error.
    Failure,
}

impl EpisodeOutcome {
    /// Numeric reward mapped into `[0.0, 1.0]` for Bayesian bandit updates.
    #[must_use]
    pub const fn reward(self) -> f64 {
        match self {
            Self::Success => 1.0,
            Self::Partial => 0.45,
            Self::Failure => 0.0,
        }
    }

    /// Canonical string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Partial => "partial",
            Self::Failure => "failure",
        }
    }
}

/// Recorded execution episode used for credit assignment, workflow mining, and replay gates.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeRecord {
    /// Unique episode identifier.
    pub id: EpisodeId,
    /// Episode timestamp.
    pub timestamp: Timestamp,
    /// Original agent task or query string.
    pub query: String,
    /// Context/domain tags extracted from the task.
    pub context_tags: Vec<String>,
    /// Nodes retrieved into working context.
    pub retrieved_nodes: Vec<NodeId>,
    /// Subset of nodes actually cited or used by the agent.
    pub useful_nodes: Vec<NodeId>,
    /// Ordered sequence of skills/actions executed during the episode.
    pub action_sequence: Vec<String>,
    /// Procedural `Skill` or `Workflow` nodes invoked.
    pub invoked_procedures: Vec<NodeId>,
    /// Observed task outcome.
    pub outcome: EpisodeOutcome,
    /// Normalized efficiency score in `(0, 1]` (higher = fewer tokens/steps wasted).
    pub efficiency: f64,
    /// Optional pitfall note or error signature observed on failure.
    pub error_note: Option<String>,
}

/// Chronological append-only operation entry (Karpathy `log.md` pattern).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    /// Operation timestamp.
    pub timestamp: Timestamp,
    /// Operation verb (`ingest`, `sync`, `file-back`, `dream`, `lint`, `research`, `compile`).
    pub op: String,
    /// Short human-readable title.
    pub title: String,
    /// Concise detail summary.
    pub summary: String,
}

/// Persisted corpus-adaptive runtime parameters installed by `auto_tune_corpus`
/// (`--apply`) and consumed live during chunker entity extraction and Graph+RAG retrieval.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CorpusProfile {
    /// Corpus-ubiquitous tokens (`df >= 28%`) suppressed from auto-extracted `Entity` hubs.
    pub hub_stopwords: BTreeSet<String>,
    /// Auto-tuned `LazyGraphRAG` relevance-test budget `q` (`0` = unset).
    pub recommended_relevance_budget_q: usize,
    /// Auto-tuned HNSW `ef_search` beam width (`0` = unset).
    pub recommended_hnsw_ef_search: usize,
    /// Detected corpus archetype (`"codebase"`, `"knowledge_wiki"`, `"hybrid"`, or `""`).
    pub corpus_archetype: String,
}

impl CorpusProfile {
    /// Returns `true` when no corpus-adaptive profile has been installed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hub_stopwords.is_empty()
            && self.recommended_relevance_budget_q == 0
            && self.recommended_hnsw_ef_search == 0
            && self.corpus_archetype.is_empty()
    }
}

/// Core bi-temporal attributed hypergraph database with deterministic `BTreeMap` indices.
#[derive(Debug, Clone, Default)]
pub struct HypergraphStore {
    next_node_id: u64,
    next_edge_id: u64,
    next_episode_id: u64,
    /// Deterministic map of all nodes by [`NodeId`].
    nodes: BTreeMap<NodeId, Node>,
    /// Deterministic map of all hyperedges by [`EdgeId`].
    edges: BTreeMap<EdgeId, Hyperedge>,
    /// Incidence list: `node_id -> sorted list of incident edge_ids`.
    incidence: BTreeMap<NodeId, Vec<EdgeId>>,
    /// Claim-slot index: `subject::predicate::scope -> list of fact node IDs`.
    claim_slots: BTreeMap<String, Vec<NodeId>>,
    /// Chronological episode log.
    episodes: Vec<EpisodeRecord>,
    /// Chronological append-only wiki operation log (exported to `log.md`).
    operation_log: Vec<LogEntry>,
    /// Unresolved `[[wikilink]]` or `requires:` references recorded during sync for structural linting.
    unresolved_links: Vec<(NodeId, String)>,
    /// Atomic project-scoped & global behavioral instincts (`affaan-m/ecc` Continuous Learning v2.1).
    instincts: BTreeMap<String, Instinct>,
    /// Persistent `SkillOpt` Rejected-Edit Tabu Buffer preventing circular re-proposals of failed edits.
    rejected_edits: BTreeMap<String, RejectedEdit>,
    /// Pinned Core Memory & Shared Multi-Agent CAS Blocks (`Letta` RAM tier).
    core_blocks: BTreeMap<String, CoreMemoryBlock>,
    /// Declarative domain ontology (`Cognee`-inspired `is_a` taxonomy & relation schema).
    ontology: OntologySchema,
    /// Chained cryptographic ledger of autonomous self-improvement mutations & approval queue.
    evolution_ledger: EvolutionLedger,
    /// Dialectic user & workspace environment preference model (`Honcho`-inspired Subjective Logic).
    dialectic_model: DialecticModel,
    /// Self-evolved tool schema descriptions (`tool_name -> refined description`).
    tool_descriptions: BTreeMap<String, String>,
    /// Persisted corpus-adaptive tuning profile installed by `auto_tune_corpus --apply`.
    corpus_profile: CorpusProfile,
    /// Persisted `Signet` cryptographic skill governance & RFC 6962 Merkle transparency registry.
    governance: GovernanceRegistry,
    /// Git-style copy-on-write memory branch registry (`axonio-sdk`-inspired).
    branches: BranchRegistry,
    /// Implicit PMI-normalized co-access frequency tracker (`sediment`-inspired).
    co_access: CoAccessTracker,
    /// Incremental write-time near-duplicate / conflict consolidation queue (`sediment`-inspired).
    consolidation_queue: ConsolidationQueue,
    /// Persisted domain-specific custom category taxonomy (`mem0`-inspired).
    custom_categories: CustomCategoryRegistry,
    /// Hash-pinned, self-invalidating navigational codebase charts (`capn-hook`-inspired).
    charts: ChartRegistry,
    /// `CocoIndex`-style incremental dataflow lineage tracking table (`source -> memos -> targets`).
    lineage: LineageTrackingTable,
    /// Enterprise Team RBAC (`Owner`/`Admin`/`Member`) & Fixed Asset Bindings (`TencentDB`-inspired).
    teams: TeamRegistry,
    /// Persisted `PoEM` cryptographic [`ExecutionReceipt`]s keyed by `receipt_id` (`Anti-FARMA`).
    execution_receipts: BTreeMap<String, ExecutionReceipt>,
    /// Persisted first-class agent [`DecisionRegistry`] with causal chains & precedents (`Semantica`).
    decisions: DecisionRegistry,
    /// Compiled relational [`SemanticCatalog`] (tables, business terms, certified SQL metrics, join planner).
    semantic_catalog: SemanticCatalog,
    /// Compiled standing [`MentalModelRegistry`] (`hindsight`-inspired pre-computed views with auto-staleness).
    mental_models: MentalModelRegistry,
    /// Persisted first-class direct-hit [`FaqRegistry`] (`QAnything`-inspired verified Q&A pairs).
    faqs: FaqRegistry,
    /// Bounded ring of recent `(revision, NodeId)` node mutations enabling `O(delta)` incremental index sync.
    dirty_node_log: Vec<(u64, NodeId)>,
    /// Minimum revision strictly covered by `dirty_node_log`; older revisions trigger a full rebuild.
    dirty_log_floor_rev: u64,
    /// Monotonic revision counter bumped on mutations (used for index invalidation).
    revision: u64,
}

impl HypergraphStore {
    /// Creates an empty hypergraph store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of nodes (all statuses).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the total number of hyperedges.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Returns the current monotonic mutation revision.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Computes a deterministic content fingerprint across all active nodes (invariant across
    /// JSON snapshot save/reload cycles) for keying persistent vector caches such as `.rq4`.
    #[must_use]
    pub fn active_content_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |acc: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *acc ^= u64::from(b);
                *acc = acc.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for node in self.nodes.values() {
            if node.status != NodeStatus::Active {
                continue;
            }
            mix(&mut h, &node.id.0.to_le_bytes());
            mix(&mut h, node.title.as_bytes());
            mix(&mut h, &(node.content.full.len() as u64).to_le_bytes());
            mix(
                &mut h,
                node.content.full.as_bytes().get(..32).unwrap_or(&[]),
            );
        }
        h
    }

    /// Returns a node by ID.
    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    /// Returns a mutable reference to a node by ID and bumps revision.
    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        if self.nodes.contains_key(&id) {
            self.revision = self.revision.saturating_add(1);
            self.record_dirty_node(id);
            self.nodes.get_mut(&id)
        } else {
            None
        }
    }

    /// Returns the deduplicated list of `NodeId`s mutated strictly after `since_rev`, or `None`
    /// if the bounded dirty ring overflowed / a bulk reset occurred (signaling a full rebuild).
    #[must_use]
    pub fn dirty_nodes_since(&self, since_rev: u64) -> Option<Vec<NodeId>> {
        if since_rev == 0 || since_rev < self.dirty_log_floor_rev {
            return None;
        }
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for &(rev, nid) in &self.dirty_node_log {
            if rev > since_rev && seen.insert(nid) {
                out.push(nid);
            }
        }
        Some(out)
    }

    fn record_dirty_node(&mut self, id: NodeId) {
        const MAX_DIRTY_LOG: usize = 128;
        self.dirty_node_log.push((self.revision, id));
        if self.dirty_node_log.len() > MAX_DIRTY_LOG {
            let excess = self.dirty_node_log.len() - MAX_DIRTY_LOG;
            if let Some(&(dropped_rev, _)) = self.dirty_node_log.get(excess.saturating_sub(1)) {
                self.dirty_log_floor_rev = self.dirty_log_floor_rev.max(dropped_rev);
            }
            self.dirty_node_log.drain(0..excess);
        }
    }

    /// Returns a hyperedge by ID.
    #[must_use]
    pub fn edge(&self, id: EdgeId) -> Option<&Hyperedge> {
        self.edges.get(&id)
    }

    /// Returns a mutable reference to a hyperedge by ID and bumps revision.
    pub fn edge_mut(&mut self, id: EdgeId) -> Option<&mut Hyperedge> {
        self.revision = self.revision.saturating_add(1);
        self.edges.get_mut(&id)
    }

    /// Iterates over all nodes in deterministic `NodeId` order.
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }

    /// Iterates over all hyperedges in deterministic `EdgeId` order.
    pub fn edges(&self) -> impl Iterator<Item = &Hyperedge> {
        self.edges.values()
    }

    /// Returns all incident [`EdgeId`]s attached to `node`.
    #[must_use]
    pub fn incident_edges(&self, node: NodeId) -> &[EdgeId] {
        self.incidence.get(&node).map_or(&[], Vec::as_slice)
    }

    /// Returns all recorded episodes.
    #[must_use]
    pub fn episodes(&self) -> &[EpisodeRecord] {
        &self.episodes
    }

    /// Inserts or replaces an atomic [`Instinct`].
    pub fn upsert_instinct(&mut self, inst: Instinct) {
        self.instincts.insert(inst.id.clone(), inst);
        self.revision = self.revision.saturating_add(1);
    }

    /// Looks up an atomic [`Instinct`] by canonical ID.
    #[must_use]
    pub fn instinct(&self, id: &str) -> Option<&Instinct> {
        self.instincts.get(id)
    }

    /// Mutably looks up an atomic [`Instinct`] by canonical ID.
    pub fn instinct_mut(&mut self, id: &str) -> Option<&mut Instinct> {
        self.revision = self.revision.saturating_add(1);
        self.instincts.get_mut(id)
    }

    /// Removes an atomic [`Instinct`] by canonical ID.
    pub fn remove_instinct(&mut self, id: &str) -> Option<Instinct> {
        self.revision = self.revision.saturating_add(1);
        self.instincts.remove(id)
    }

    /// Iterates over all stored atomic instincts in deterministic ID order.
    pub fn instincts(&self) -> impl Iterator<Item = &Instinct> {
        self.instincts.values()
    }

    /// Mutably iterates over all stored atomic instincts.
    pub fn instincts_mut(&mut self) -> impl Iterator<Item = &mut Instinct> {
        self.revision = self.revision.saturating_add(1);
        self.instincts.values_mut()
    }

    /// Records a gate-rejected skill edit into the persistent Rejected-Edit Tabu Buffer.
    pub fn record_rejected_edit(&mut self, edit: RejectedEdit) {
        self.rejected_edits.insert(edit.fingerprint.clone(), edit);
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns `true` if `fingerprint` was previously rejected by the validation gate.
    #[must_use]
    pub fn is_edit_rejected(&self, fingerprint: &str) -> bool {
        self.rejected_edits.contains_key(fingerprint)
    }

    /// Iterates over all recorded rejected edits in deterministic fingerprint order.
    pub fn rejected_edits(&self) -> impl Iterator<Item = &RejectedEdit> {
        self.rejected_edits.values()
    }

    /// Returns the total number of entries in the Rejected-Edit Tabu Buffer.
    #[must_use]
    pub fn rejected_edit_count(&self) -> usize {
        self.rejected_edits.len()
    }

    /// Clears all entries from the Rejected-Edit Tabu Buffer.
    pub fn clear_rejected_edits(&mut self) {
        self.rejected_edits.clear();
        self.revision = self.revision.saturating_add(1);
    }

    /// Inserts or replaces a [`CoreMemoryBlock`] by its canonical label.
    pub fn upsert_block(&mut self, block: CoreMemoryBlock) {
        self.core_blocks.insert(block.label.clone(), block);
        self.revision = self.revision.saturating_add(1);
    }

    /// Looks up a [`CoreMemoryBlock`] by canonical label.
    #[must_use]
    pub fn block(&self, label: &str) -> Option<&CoreMemoryBlock> {
        let key = label.trim().to_ascii_lowercase().replace(' ', "_");
        self.core_blocks.get(&key)
    }

    /// Returns all stored [`CoreMemoryBlock`]s in deterministic label order.
    #[must_use]
    pub const fn core_blocks(&self) -> &BTreeMap<String, CoreMemoryBlock> {
        &self.core_blocks
    }

    /// Applies an atomic, `AgentShield`-guarded, CAS-versioned edit to a [`CoreMemoryBlock`].
    pub fn edit_block(
        &mut self,
        label: &str,
        op: BlockEditOp,
        agent_id: Option<&str>,
        expected_version: Option<u64>,
        now: Timestamp,
    ) -> Result<BlockEditOutcome> {
        let key = label.trim().to_ascii_lowercase().replace(' ', "_");
        let block = self.core_blocks.get_mut(&key).ok_or_else(|| {
            WikiError::InvalidInput(format!("core memory block '{key}' not found"))
        })?;
        let outcome = apply_block_edit(block, op, agent_id, expected_version, now)?;
        self.revision = self.revision.saturating_add(1);
        Ok(outcome)
    }

    /// Returns the active [`OntologySchema`].
    #[must_use]
    pub const fn ontology(&self) -> &OntologySchema {
        &self.ontology
    }

    /// Replaces the active [`OntologySchema`] and bumps store revision.
    pub fn set_ontology(&mut self, ontology: OntologySchema) {
        self.ontology = ontology;
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns the chained self-improvement [`EvolutionLedger`].
    #[must_use]
    pub const fn evolution_ledger(&self) -> &EvolutionLedger {
        &self.evolution_ledger
    }

    /// Mutably accesses the [`EvolutionLedger`] and bumps store revision.
    pub fn evolution_ledger_mut(&mut self) -> &mut EvolutionLedger {
        self.revision = self.revision.saturating_add(1);
        &mut self.evolution_ledger
    }

    /// Returns the dialectic user & environment model.
    #[must_use]
    pub const fn dialectic_model(&self) -> &DialecticModel {
        &self.dialectic_model
    }

    /// Mutably accesses the dialectic model and bumps store revision.
    pub fn dialectic_model_mut(&mut self) -> &mut DialecticModel {
        self.revision = self.revision.saturating_add(1);
        &mut self.dialectic_model
    }

    /// Returns all evolved tool schema descriptions (`tool_name -> description`).
    #[must_use]
    pub const fn tool_descriptions(&self) -> &BTreeMap<String, String> {
        &self.tool_descriptions
    }

    /// Looks up a refined tool schema description by tool name.
    #[must_use]
    pub fn tool_description(&self, tool: &str) -> Option<&str> {
        self.tool_descriptions.get(tool).map(String::as_str)
    }

    /// Sets or updates a refined tool schema description and bumps store revision.
    pub fn set_tool_description(
        &mut self,
        tool: impl Into<String>,
        description: impl Into<String>,
    ) {
        self.tool_descriptions
            .insert(tool.into(), description.into());
        self.revision = self.revision.saturating_add(1);
    }

    /// Removes a custom tool description override and bumps store revision.
    pub fn remove_tool_description(&mut self, tool: &str) -> Option<String> {
        self.revision = self.revision.saturating_add(1);
        self.tool_descriptions.remove(tool)
    }

    /// Returns the persisted corpus-adaptive tuning [`CorpusProfile`].
    #[must_use]
    pub const fn corpus_profile(&self) -> &CorpusProfile {
        &self.corpus_profile
    }

    /// Installs or updates the persisted [`CorpusProfile`] and bumps store revision.
    pub fn set_corpus_profile(&mut self, profile: CorpusProfile) {
        self.corpus_profile = profile;
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns the persisted first-class direct-hit [`FaqRegistry`].
    #[must_use]
    pub const fn faqs(&self) -> &FaqRegistry {
        &self.faqs
    }

    /// Mutably accesses the persisted [`FaqRegistry`] and bumps store revision.
    pub fn faqs_mut(&mut self) -> &mut FaqRegistry {
        self.revision = self.revision.saturating_add(1);
        &mut self.faqs
    }

    /// Replaces the persisted [`FaqRegistry`] (snapshot loader) and bumps store revision.
    pub fn set_faqs(&mut self, faqs: FaqRegistry) {
        self.faqs = faqs;
        self.revision = self.revision.saturating_add(1);
    }

    /// `MemLifecycle` TTL sweep: archives all active/candidate nodes whose `expires_at <= now`.
    ///
    /// Returns the list of newly expired [`NodeId`]s.
    pub fn sweep_expired(&mut self, now: Timestamp) -> Vec<NodeId> {
        let mut expired = Vec::new();
        for node in self.nodes.values_mut() {
            if matches!(node.status, NodeStatus::Active | NodeStatus::Candidate)
                && node.is_expired_at(now)
            {
                node.status = NodeStatus::Archived;
                node.temporal.close_valid(now);
                expired.push(node.id);
            }
        }
        if !expired.is_empty() {
            self.revision = self.revision.saturating_add(1);
        }
        expired
    }

    /// Returns the chronological operation log (`log.md` backing store).
    #[must_use]
    pub fn operation_log(&self) -> &[LogEntry] {
        &self.operation_log
    }

    /// Appends a chronological entry to the operation log.
    pub fn record_log(
        &mut self,
        timestamp: Timestamp,
        op: impl Into<String>,
        title: impl Into<String>,
        summary: impl Into<String>,
    ) {
        self.operation_log.push(LogEntry {
            timestamp,
            op: op.into(),
            title: title.into(),
            summary: summary.into(),
        });
        if self.operation_log.len() > 2000 {
            let excess = self.operation_log.len() - 2000;
            self.operation_log.drain(0..excess);
        }
    }

    /// Formats the chronological operation log in Karpathy's grep-friendly `log.md` format.
    #[must_use]
    pub fn render_log_md(&self) -> String {
        let mut out = String::from("# AgentWiki Operation Log\n\n");
        for entry in &self.operation_log {
            let _ = writeln!(
                out,
                "## [t={}] {} | {}\n{}\n",
                entry.timestamp.raw(),
                entry.op,
                entry.title,
                entry.summary
            );
        }
        out
    }

    /// Records an unresolved link or missing prerequisite target discovered during sync.
    pub fn record_unresolved_link(&mut self, source: NodeId, target: impl Into<String>) {
        let pair = (source, target.into());
        if !self.unresolved_links.contains(&pair) {
            self.unresolved_links.push(pair);
        }
    }

    /// Clears unresolved link records originating from `source` (used on incremental re-sync).
    pub fn clear_unresolved_for(&mut self, source: NodeId) {
        self.unresolved_links.retain(|(s, _)| *s != source);
    }

    /// Returns all currently recorded unresolved link pointers.
    #[must_use]
    pub fn unresolved_links(&self) -> &[(NodeId, String)] {
        &self.unresolved_links
    }

    /// Looks up all fact nodes indexed under the given canonical claim slot ID.
    #[must_use]
    pub fn facts_in_slot(&self, slot_id: &str) -> &[NodeId] {
        self.claim_slots.get(slot_id).map_or(&[], Vec::as_slice)
    }

    /// Low-level insertion of a node without AGM belief revision (used internally and for raw/entity/skill nodes).
    pub fn insert_raw_node(&mut self, draft: NodeDraft) -> NodeId {
        self.next_node_id += 1;
        let id = NodeId(self.next_node_id);
        let tags: Vec<String> = draft
            .tags
            .into_iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        let custom_category = draft.custom_category.or_else(|| {
            if self.custom_categories.is_empty() {
                None
            } else {
                self.custom_categories
                    .classify(&draft.title, &draft.body, &tags)
            }
        });
        let content = TierContent::new(draft.kind, &draft.title, &tags, draft.digest, draft.body);
        let opinion = Opinion::from_source(draft.source_trust, draft.confidence);
        let temporal = BiTemporal::new(draft.valid_from, draft.tx_time);

        if let Some(ref claim) = draft.claim_key {
            self.claim_slots
                .entry(claim.slot_id())
                .or_default()
                .push(id);
        }

        let node = Node {
            id,
            kind: draft.kind,
            status: draft.status,
            title: draft.title,
            tags,
            triggers: draft.triggers,
            content,
            temporal,
            opinion,
            source_trust: draft.source_trust,
            claim_key: draft.claim_key,
            actr: ActrTrace::new(draft.tx_time),
            bandit: BanditStats::default(),
            embedding: draft.embedding,
            workflow_steps: draft.workflow_steps,
            community_id: None,
            source_loc: draft.source_loc,
            complexity: draft.complexity,
            project_scope: draft.project_scope,
            resource_uri: draft.resource_uri,
            okf_type: draft.okf_type,
            extra_frontmatter: draft.extra_frontmatter,
            access: draft.access,
            expires_at: draft.expires_at,
            memory_category: draft.memory_category,
            immutable: draft.immutable,
            custom_category,
            memory_tier: draft.memory_tier,
            index_fields: draft.index_fields,
            geo_location: draft.geo_location,
            forget_after: draft.forget_after,
            forget_reason: draft.forget_reason,
            forgotten_at: None,
            version: 1,
        };
        self.nodes.insert(id, node);
        self.incidence.entry(id).or_default();
        self.revision = self.revision.saturating_add(1);
        self.record_dirty_node(id);
        id
    }

    /// Adds a typed n-ary hyperedge connecting `participants` (`len >= 2`).
    pub fn add_hyperedge(
        &mut self,
        kind: EdgeKind,
        label: impl Into<String>,
        participants: Vec<Participant>,
        base_weight: f64,
        opinion: Opinion,
        temporal: BiTemporal,
    ) -> Result<EdgeId> {
        if participants.len() < 2 {
            return Err(WikiError::InvalidInput(
                "hyperedge requires at least 2 participants".to_string(),
            ));
        }
        for p in &participants {
            if !self.nodes.contains_key(&p.node) {
                return Err(WikiError::NodeNotFound(p.node));
            }
        }
        self.next_edge_id += 1;
        let id = EdgeId(self.next_edge_id);
        for p in &participants {
            let list = self.incidence.entry(p.node).or_default();
            if !list.contains(&id) {
                list.push(id);
            }
        }
        let edge = Hyperedge {
            id,
            kind,
            label: label.into(),
            participants,
            base_weight: base_weight.max(0.05),
            hebbian_weight: 1.0,
            feedback_weight: 1.0,
            temporal,
            opinion,
        };
        self.edges.insert(id, edge);
        self.revision = self.revision.saturating_add(1);
        Ok(id)
    }

    /// Convenience helper for adding a directed binary hyperedge `(from -> to)`.
    pub fn add_directed_edge(
        &mut self,
        kind: EdgeKind,
        label: impl Into<String>,
        from: Participant,
        to: Participant,
        base_weight: f64,
        now: Timestamp,
    ) -> Result<EdgeId> {
        self.add_hyperedge(
            kind,
            label,
            vec![from, to],
            base_weight,
            Opinion::default(),
            BiTemporal::at(now),
        )
    }

    /// Appends an [`EpisodeRecord`] and returns its assigned [`EpisodeId`].
    pub fn push_episode(&mut self, mut record: EpisodeRecord) -> EpisodeId {
        self.next_episode_id += 1;
        let id = EpisodeId(self.next_episode_id);
        record.id = id;
        self.episodes.push(record);
        self.revision = self.revision.saturating_add(1);
        id
    }

    /// Returns all nodes active and valid under the given [`TemporalQuery`].
    #[must_use]
    pub fn valid_nodes(&self, query: TemporalQuery, include_candidates: bool) -> Vec<NodeId> {
        self.nodes
            .values()
            .filter(|n| {
                let status_ok = match query {
                    TemporalQuery::Current(now) => {
                        (n.status == NodeStatus::Active
                            || (include_candidates && n.status == NodeStatus::Candidate))
                            && !n.is_forgotten_at(now)
                    }
                    TemporalQuery::PointInTime { .. } => {
                        !matches!(n.status, NodeStatus::Disputed | NodeStatus::Archived)
                            && (n.status != NodeStatus::Candidate || include_candidates)
                    }
                    TemporalQuery::AllHistory => true,
                };
                status_ok && n.temporal.matches(query)
            })
            .map(|n| n.id)
            .collect()
    }

    /// Soft-forgets `id` immediately with an auditable `reason` (`Supermemory`-inspired
    /// `isForgotten` / `forgetReason`), keeping the node recoverable via [`Self::unforget_node`].
    /// Refuses with [`WikiError::InvalidInput`] if `node.immutable` is set.
    pub fn soft_forget_node(
        &mut self,
        id: NodeId,
        reason: impl Into<String>,
        now: Timestamp,
    ) -> Result<bool> {
        let Some(node) = self.nodes.get(&id) else {
            return Err(WikiError::NodeNotFound(id));
        };
        if node.immutable {
            return Err(WikiError::InvalidInput(format!(
                "cannot soft-forget immutable node {id} ('{}')",
                node.title
            )));
        }
        let reason_str = reason.into().trim().to_string();
        if let Some(n) = self.nodes.get_mut(&id) {
            n.forgotten_at = Some(now);
            if !reason_str.is_empty() {
                n.forget_reason = Some(reason_str);
            }
            n.version = n.version.saturating_add(1);
        }
        self.revision = self.revision.saturating_add(1);
        self.record_dirty_node(id);
        Ok(true)
    }

    /// Schedules conditional soft-forgetting for `id` starting at `forget_after` with an
    /// auditable `reason` (`Supermemory` `forgetAfter` / `forgetReason`).
    pub fn schedule_forget_node(
        &mut self,
        id: NodeId,
        forget_after: Timestamp,
        reason: impl Into<String>,
    ) -> Result<bool> {
        let Some(node) = self.nodes.get(&id) else {
            return Err(WikiError::NodeNotFound(id));
        };
        if node.immutable {
            return Err(WikiError::InvalidInput(format!(
                "cannot schedule soft-forget on immutable node {id} ('{}')",
                node.title
            )));
        }
        let reason_str = reason.into().trim().to_string();
        if let Some(n) = self.nodes.get_mut(&id) {
            n.forget_after = Some(forget_after);
            if !reason_str.is_empty() {
                n.forget_reason = Some(reason_str);
            }
            n.version = n.version.saturating_add(1);
        }
        self.revision = self.revision.saturating_add(1);
        self.record_dirty_node(id);
        Ok(true)
    }

    /// Restores a soft-forgotten or forget-scheduled node back to normal visibility,
    /// clearing `forgotten_at`, `forget_after`, and `forget_reason`.
    pub fn unforget_node(&mut self, id: NodeId) -> Result<bool> {
        let Some(node) = self.nodes.get(&id) else {
            return Err(WikiError::NodeNotFound(id));
        };
        let was_forgotten = node.forgotten_at.is_some() || node.forget_after.is_some();
        if !was_forgotten {
            return Ok(false);
        }
        if let Some(n) = self.nodes.get_mut(&id) {
            n.forgotten_at = None;
            n.forget_after = None;
            n.forget_reason = None;
            n.version = n.version.saturating_add(1);
        }
        self.revision = self.revision.saturating_add(1);
        self.record_dirty_node(id);
        Ok(true)
    }

    /// Returns all enrichment nodes that extend `target` via [`EdgeKind::MemoryExtends`].
    #[must_use]
    pub fn memory_extensions(&self, target: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        for &eid in self.incident_edges(target) {
            if let Some(edge) = self.edges.get(&eid)
                && edge.kind == EdgeKind::MemoryExtends
            {
                let is_target = edge
                    .participants
                    .iter()
                    .any(|p| p.node == target && p.role == ParticipantRole::Object);
                if is_target {
                    for p in &edge.participants {
                        if p.node != target
                            && p.role == ParticipantRole::Subject
                            && !out.contains(&p.node)
                        {
                            out.push(p.node);
                        }
                    }
                }
            }
        }
        out
    }

    /// Returns all provenance source nodes from which `derived` was inferred via [`EdgeKind::Derives`].
    #[must_use]
    pub fn derived_from_sources(&self, derived: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        for &eid in self.incident_edges(derived) {
            if let Some(edge) = self.edges.get(&eid)
                && edge.kind == EdgeKind::Derives
            {
                let is_derived = edge
                    .participants
                    .iter()
                    .any(|p| p.node == derived && p.role == ParticipantRole::Subject);
                if is_derived {
                    for p in &edge.participants {
                        if p.node != derived
                            && p.role == ParticipantRole::Source
                            && !out.contains(&p.node)
                        {
                            out.push(p.node);
                        }
                    }
                }
            }
        }
        out
    }

    /// Finds the active `Newer` replacement chain for a superseded node via `Supersedes` hyperedges.
    #[must_use]
    pub fn supersession_targets(&self, older: NodeId) -> Vec<NodeId> {
        let mut targets = Vec::new();
        for &eid in self.incident_edges(older) {
            if let Some(edge) = self.edges.get(&eid)
                && edge.kind == EdgeKind::Supersedes
            {
                let is_older = edge
                    .participants
                    .iter()
                    .any(|p| p.node == older && p.role == ParticipantRole::Older);
                if is_older {
                    for p in &edge.participants {
                        if p.role == ParticipantRole::Newer && !targets.contains(&p.node) {
                            targets.push(p.node);
                        }
                    }
                }
            }
        }
        targets
    }

    /// Returns prerequisite `NodeId`s connected via `SkillRequires` or `WorkflowStep` (`Precondition`).
    #[must_use]
    pub fn prerequisites_of(&self, procedure: NodeId) -> Vec<NodeId> {
        let mut reqs = Vec::new();
        for &eid in self.incident_edges(procedure) {
            if let Some(edge) = self.edges.get(&eid)
                && matches!(edge.kind, EdgeKind::SkillRequires | EdgeKind::WorkflowStep)
            {
                let is_proc = edge
                    .participants
                    .iter()
                    .any(|p| p.node == procedure && p.role == ParticipantRole::Procedure);
                if is_proc {
                    for p in &edge.participants {
                        if p.node != procedure
                            && matches!(
                                p.role,
                                ParticipantRole::Precondition | ParticipantRole::Context
                            )
                            && !reqs.contains(&p.node)
                        {
                            reqs.push(p.node);
                        }
                    }
                }
            }
        }
        reqs
    }

    /// Returns pitfall nodes connected via `SkillFailsUnder` for the given procedure.
    #[must_use]
    pub fn pitfalls_of(&self, procedure: NodeId) -> Vec<NodeId> {
        let mut pitfalls = Vec::new();
        for &eid in self.incident_edges(procedure) {
            if let Some(edge) = self.edges.get(&eid)
                && edge.kind == EdgeKind::SkillFailsUnder
            {
                let is_proc = edge
                    .participants
                    .iter()
                    .any(|p| p.node == procedure && p.role == ParticipantRole::Procedure);
                if is_proc {
                    for p in &edge.participants {
                        if p.node != procedure && !pitfalls.contains(&p.node) {
                            pitfalls.push(p.node);
                        }
                    }
                }
            }
        }
        pitfalls
    }

    /// Counts nodes broken down by [`NodeKind`].
    #[must_use]
    pub fn kind_counts(&self) -> BTreeMap<NodeKind, usize> {
        let mut map = BTreeMap::new();
        for node in self.nodes.values() {
            *map.entry(node.kind).or_insert(0) += 1;
        }
        map
    }

    /// Returns a read-only reference to the persisted `Signet` [`GovernanceRegistry`].
    #[must_use]
    pub const fn governance(&self) -> &GovernanceRegistry {
        &self.governance
    }

    /// Returns a mutable reference to the persisted `Signet` [`GovernanceRegistry`].
    pub fn governance_mut(&mut self) -> &mut GovernanceRegistry {
        self.revision += 1;
        &mut self.governance
    }

    /// Replaces the persisted `Signet` [`GovernanceRegistry`] (e.g. during snapshot/WAL restore).
    pub fn set_governance(&mut self, gov: GovernanceRegistry) {
        self.governance = gov;
        self.revision += 1;
    }

    /// Returns a read-only reference to the Git-style [`BranchRegistry`].
    #[must_use]
    pub const fn branches(&self) -> &BranchRegistry {
        &self.branches
    }

    /// Returns a mutable reference to the Git-style [`BranchRegistry`].
    pub fn branches_mut(&mut self) -> &mut BranchRegistry {
        self.revision = self.revision.saturating_add(1);
        &mut self.branches
    }

    /// Clones the live branch-scoped graph payload for copy-on-write branching.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn clone_branch_payload(
        &self,
    ) -> (
        BTreeMap<NodeId, Node>,
        BTreeMap<EdgeId, Hyperedge>,
        BTreeMap<String, CoreMemoryBlock>,
        OntologySchema,
        u64,
        u64,
    ) {
        (
            self.nodes.clone(),
            self.edges.clone(),
            self.core_blocks.clone(),
            self.ontology.clone(),
            self.next_node_id,
            self.next_edge_id,
        )
    }

    /// Restores a branch payload into the live store, deterministically rebuilding incidence
    /// and claim-slot secondary indices and bumping revision.
    pub fn restore_branch_payload(
        &mut self,
        nodes: BTreeMap<NodeId, Node>,
        edges: BTreeMap<EdgeId, Hyperedge>,
        core_blocks: BTreeMap<String, CoreMemoryBlock>,
        ontology: OntologySchema,
        next_node_id: u64,
        next_edge_id: u64,
    ) {
        self.nodes = nodes;
        self.edges = edges;
        self.core_blocks = core_blocks;
        self.ontology = ontology;
        self.next_node_id = next_node_id;
        self.next_edge_id = next_edge_id;

        self.incidence.clear();
        self.claim_slots.clear();
        for (&nid, node) in &self.nodes {
            self.incidence.entry(nid).or_default();
            if let Some(ref ck) = node.claim_key {
                self.claim_slots.entry(ck.slot_id()).or_default().push(nid);
            }
        }
        for (&eid, edge) in &self.edges {
            for p in &edge.participants {
                let list = self.incidence.entry(p.node).or_default();
                if !list.contains(&eid) {
                    list.push(eid);
                }
            }
        }
        self.revision = self.revision.saturating_add(1);
        self.dirty_node_log.clear();
        self.dirty_log_floor_rev = self.revision;
    }

    /// Returns a read-only reference to the PMI-normalized [`CoAccessTracker`].
    #[must_use]
    pub const fn co_access(&self) -> &CoAccessTracker {
        &self.co_access
    }

    /// Mutably accesses [`CoAccessTracker`] without bumping graph revision (keeps search caches hot!).
    pub fn record_co_access_quiet(&mut self, ids: &[NodeId]) {
        self.co_access.record_batch(ids);
    }

    /// Mutably accesses [`CoAccessTracker`].
    pub fn co_access_mut(&mut self) -> &mut CoAccessTracker {
        &mut self.co_access
    }

    /// Replaces the persisted [`CoAccessTracker`] (e.g. during snapshot restore).
    pub fn set_co_access(&mut self, tracker: CoAccessTracker) {
        self.co_access = tracker;
    }

    /// Returns a read-only reference to the write-time [`ConsolidationQueue`].
    #[must_use]
    pub const fn consolidation_queue(&self) -> &ConsolidationQueue {
        &self.consolidation_queue
    }

    /// Mutably accesses the write-time [`ConsolidationQueue`].
    pub fn consolidation_queue_mut(&mut self) -> &mut ConsolidationQueue {
        &mut self.consolidation_queue
    }

    /// Returns a read-only reference to the persisted [`CustomCategoryRegistry`].
    #[must_use]
    pub const fn custom_categories(&self) -> &CustomCategoryRegistry {
        &self.custom_categories
    }

    /// Mutably accesses [`CustomCategoryRegistry`] and bumps revision.
    pub fn custom_categories_mut(&mut self) -> &mut CustomCategoryRegistry {
        self.revision = self.revision.saturating_add(1);
        &mut self.custom_categories
    }

    /// Replaces the persisted [`CustomCategoryRegistry`] (e.g. during snapshot restore).
    pub fn set_custom_categories(&mut self, reg: CustomCategoryRegistry) {
        self.custom_categories = reg;
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns a read-only reference to the persisted `capn-hook` [`ChartRegistry`].
    #[must_use]
    pub const fn charts(&self) -> &ChartRegistry {
        &self.charts
    }

    /// Mutably accesses [`ChartRegistry`] without invalidating lexical/hypergraph retrieval caches.
    pub fn charts_mut(&mut self) -> &mut ChartRegistry {
        &mut self.charts
    }

    /// Replaces the persisted [`ChartRegistry`] (e.g. during Schema v10 snapshot restore).
    pub fn set_charts(&mut self, charts: ChartRegistry) {
        self.charts = charts;
    }

    /// Returns a read-only reference to the persisted `CocoIndex` [`LineageTrackingTable`].
    #[must_use]
    pub const fn lineage(&self) -> &LineageTrackingTable {
        &self.lineage
    }

    /// Mutably accesses [`LineageTrackingTable`] without invalidating lexical/hypergraph caches.
    pub fn lineage_mut(&mut self) -> &mut LineageTrackingTable {
        &mut self.lineage
    }

    /// Replaces the persisted [`LineageTrackingTable`] (e.g. during Schema v11 restore or sync).
    pub fn set_lineage(&mut self, lineage: LineageTrackingTable) {
        self.lineage = lineage;
    }

    /// Temporarily takes ownership of [`LineageTrackingTable`] so reconciliation can mutate `store`.
    pub fn take_lineage(&mut self) -> LineageTrackingTable {
        std::mem::take(&mut self.lineage)
    }

    /// Returns a read-only reference to the persisted enterprise [`TeamRegistry`].
    #[must_use]
    pub const fn teams(&self) -> &TeamRegistry {
        &self.teams
    }

    /// Mutably accesses the persisted [`TeamRegistry`] and bumps revision.
    pub fn teams_mut(&mut self) -> &mut TeamRegistry {
        self.revision = self.revision.saturating_add(1);
        &mut self.teams
    }

    /// Replaces the persisted [`TeamRegistry`] (e.g. during Schema v12 restore).
    pub fn set_teams(&mut self, teams: TeamRegistry) {
        self.teams = teams;
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns all persisted `PoEM` cryptographic [`ExecutionReceipt`]s.
    #[must_use]
    pub const fn execution_receipts(&self) -> &BTreeMap<String, ExecutionReceipt> {
        &self.execution_receipts
    }

    /// Looks up a persisted `PoEM` [`ExecutionReceipt`] by `receipt_id`.
    #[must_use]
    pub fn execution_receipt(&self, receipt_id: &str) -> Option<&ExecutionReceipt> {
        self.execution_receipts.get(receipt_id)
    }

    /// Records a signed `PoEM` [`ExecutionReceipt`] into the store.
    pub fn record_execution_receipt(&mut self, receipt: ExecutionReceipt) {
        self.execution_receipts
            .insert(receipt.receipt_id.clone(), receipt);
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns a read-only reference to the persisted [`DecisionRegistry`].
    #[must_use]
    pub const fn decisions(&self) -> &DecisionRegistry {
        &self.decisions
    }

    /// Mutably accesses the persisted [`DecisionRegistry`] and bumps revision.
    pub fn decisions_mut(&mut self) -> &mut DecisionRegistry {
        self.revision = self.revision.saturating_add(1);
        &mut self.decisions
    }

    /// Replaces the persisted [`DecisionRegistry`] (e.g. during Schema `v14` restore).
    pub fn set_decisions(&mut self, decisions: DecisionRegistry) {
        self.decisions = decisions;
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns a read-only reference to the compiled relational [`SemanticCatalog`].
    #[must_use]
    pub const fn semantic_catalog(&self) -> &SemanticCatalog {
        &self.semantic_catalog
    }

    /// Mutably accesses the compiled relational [`SemanticCatalog`] and bumps revision.
    pub fn semantic_catalog_mut(&mut self) -> &mut SemanticCatalog {
        self.revision = self.revision.saturating_add(1);
        &mut self.semantic_catalog
    }

    /// Replaces the persisted [`SemanticCatalog`] (e.g. during Schema `v15` restore).
    pub fn set_semantic_catalog(&mut self, catalog: SemanticCatalog) {
        self.semantic_catalog = catalog;
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns a read-only reference to the compiled standing [`MentalModelRegistry`].
    #[must_use]
    pub const fn mental_models(&self) -> &MentalModelRegistry {
        &self.mental_models
    }

    /// Mutably accesses the [`MentalModelRegistry`].
    pub fn mental_models_mut(&mut self) -> &mut MentalModelRegistry {
        &mut self.mental_models
    }

    /// Replaces the persisted [`MentalModelRegistry`] without bumping revision (preserving
    /// compiled freshness baselines across snapshot restore).
    pub fn set_mental_models(&mut self, models: MentalModelRegistry) {
        self.mental_models = models;
    }

    /// Upserts a single compiled [`MentalModel`] without bumping `store.revision()`, ensuring
    /// $O(1)$ cache-hit counter updates and recompiles never trigger spurious staleness cascades.
    pub fn set_mental_model_without_bumping_rev(&mut self, model: MentalModel) {
        self.mental_models.upsert(model);
    }

    /// `Graphiti`-inspired **Edge-Level Temporal Invalidation (`invalid_at`)**:
    /// asserts an exclusive directed relation `(subject, kind, label) -> object` starting at
    /// `valid_from`, automatically closing `valid_to = Some(valid_from)` on any active older
    /// hyperedge sharing `(subject, kind, label)` with a different target while keeping `subject`
    /// alive as a single living entity and preserving full point-in-time historical edge lineage.
    #[allow(clippy::too_many_arguments)]
    pub fn assert_exclusive_hyperedge(
        &mut self,
        kind: EdgeKind,
        label: impl Into<String>,
        subject: NodeId,
        object: NodeId,
        weight: f64,
        opinion: Opinion,
        valid_from: Timestamp,
        tx_time: Timestamp,
    ) -> Result<(EdgeId, Vec<EdgeId>)> {
        let label_str = label.into();
        let norm_label = label_str.trim().to_ascii_lowercase();
        let mut invalidated = Vec::new();
        let incident = self.incident_edges(subject).to_vec();
        for eid in incident {
            let should_invalidate = self.edges.get(&eid).is_some_and(|e| {
                e.kind == kind
                    && e.temporal.valid_to.is_none()
                    && e.temporal.tx_to.is_none()
                    && e.label.trim().to_ascii_lowercase() == norm_label
                    && e.participants.first().is_some_and(|p| p.node == subject)
                    && e.participants.iter().skip(1).any(|p| p.node != object)
            });
            if should_invalidate && let Some(edge) = self.edges.get_mut(&eid) {
                edge.temporal.close_valid(valid_from);
                invalidated.push(eid);
            }
        }
        let new_eid = self.add_hyperedge(
            kind,
            label_str,
            vec![
                Participant::new(subject, ParticipantRole::Subject),
                Participant::new(object, ParticipantRole::Object),
            ],
            weight,
            opinion,
            BiTemporal::new(valid_from, tx_time),
        )?;
        Ok((new_eid, invalidated))
    }
}
