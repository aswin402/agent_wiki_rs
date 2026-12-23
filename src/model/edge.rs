//! Typed n-ary hyperedges connecting arbitrary sets of knowledge nodes with explicit roles.

use crate::model::{BiTemporal, EdgeId, NodeId, Opinion};

/// Semantic relation kind of a hyperedge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeKind {
    /// Grounds a `Fact` or `WikiPage` in one or more immutable `RawSource`s.
    Evidence,
    /// Connects `n >= 2` entities/facts/contexts into a single n-ary factual relation.
    FactRelation,
    /// Directed AGM belief revision/update: `Newer` supersedes `Older`.
    Supersedes,
    /// Explicit contradiction between mutually incompatible claims.
    Contradicts,
    /// Corroborating support link.
    Supports,
    /// Binds a `Workflow`, constituent `Skill`, preconditions, and outputs.
    WorkflowStep,
    /// Connects a `Skill` or `Workflow` to target `Entity` / `WikiPage` contexts.
    SkillAppliesTo,
    /// Connects a `Skill` or `Workflow` to mandatory prerequisite `Fact` / `Entity` nodes.
    SkillRequires,
    /// Negative/pitfall edge: `Skill` fails under specific `Fact` / `Entity` condition.
    SkillFailsUnder,
    /// Co-activation link formed from an execution `Episode` (Hebbian plasticity).
    EpisodeTrace,
    /// Explicit Zettelkasten / wiki bidirectional link.
    WikiLink,
    /// Community cluster membership discovered during Dream consolidation.
    Community,
    /// Structural code dependency: source file/module imports another module or symbol.
    CodeImports,
    /// Structural code ownership: source file/module defines a symbol (`file:line`).
    CodeDefines,
    /// Symbol-level call graph edge: caller symbol/module invokes callee symbol.
    CodeCalls,
    /// Inheritance / trait implementation edge: subtype/struct implements or extends base type.
    CodeExtends,
    /// Database schema foreign-key relationship: child table references parent table.
    SchemaReferences,
    /// Test-driven usage example edge: test/how-to guide demonstrates a public symbol or module.
    Demonstrates,
    /// Automated doc-vs-code drift edge: doc/skill conflicts with live code symbol or boundary.
    DocDriftsFrom,
    /// Structural document-to-passage hierarchy: parent `WikiPage` contains contextual `RawSource` passage.
    ContainsPassage,
    /// Sequential document flow: passage `i` is immediately followed by passage `i + 1`.
    NextPassage,
    /// Bipartite `HippoRAG 2` / `LinearRAG` n-ary hyperedge linking a passage to all entities it mentions.
    MentionsEntity,
    /// Implicit PMI-normalized co-access associative edge (`sediment`-inspired Hebbian recall link).
    CoAccessed,
    /// Materialized `Cognee`-style `NodeSet` membership (`node --belongs_to_set--> NodeSet::name`).
    BelongsToSet,
    /// Non-destructive `Supermemory`-style memory enrichment (`Enrichment --memory_extends--> Target`),
    /// appending granular context/examples without superseding the base memory.
    MemoryExtends,
    /// Inferred secondary conclusion (`Derived --derives--> Source(s)`) preserving full provenance.
    Derives,
}

impl EdgeKind {
    /// Default propagation weight during Hypergraph Personalized `PageRank`.
    #[must_use]
    pub const fn default_ppr_weight(self) -> f64 {
        match self {
            Self::FactRelation => 1.25,
            Self::SkillAppliesTo => 1.35,
            Self::SkillRequires | Self::CodeCalls | Self::MentionsEntity => 1.20,
            Self::WorkflowStep => 1.30,
            Self::WikiLink | Self::SchemaReferences => 1.10,
            Self::CodeImports | Self::CodeExtends | Self::Demonstrates => 1.15,
            Self::CodeDefines => 1.05,
            Self::Supports | Self::ContainsPassage | Self::CoAccessed => 1.00,
            Self::Evidence => 0.85,
            Self::NextPassage => 0.80,
            Self::EpisodeTrace => 0.95,
            Self::Supersedes => 1.50,
            Self::Community => 0.55,
            Self::SkillFailsUnder => 0.70,
            Self::DocDriftsFrom => 0.65,
            Self::BelongsToSet => 0.72,
            Self::MemoryExtends => 1.28,
            Self::Derives => 1.12,
            Self::Contradicts => 0.35,
        }
    }

    /// Canonical string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Evidence => "evidence",
            Self::FactRelation => "fact_relation",
            Self::Supersedes => "supersedes",
            Self::Contradicts => "contradicts",
            Self::Supports => "supports",
            Self::WorkflowStep => "workflow_step",
            Self::SkillAppliesTo => "skill_applies_to",
            Self::SkillRequires => "skill_requires",
            Self::SkillFailsUnder => "skill_fails_under",
            Self::EpisodeTrace => "episode_trace",
            Self::WikiLink => "wiki_link",
            Self::Community => "community",
            Self::CodeImports => "code_imports",
            Self::CodeDefines => "code_defines",
            Self::CodeCalls => "code_calls",
            Self::CodeExtends => "code_extends",
            Self::SchemaReferences => "schema_references",
            Self::Demonstrates => "demonstrates",
            Self::DocDriftsFrom => "doc_drifts_from",
            Self::ContainsPassage => "contains_passage",
            Self::NextPassage => "next_passage",
            Self::MentionsEntity => "mentions_entity",
            Self::CoAccessed => "co_accessed",
            Self::BelongsToSet => "belongs_to_set",
            Self::MemoryExtends => "memory_extends",
            Self::Derives => "derives",
        }
    }
}

/// Role played by a node inside an n-ary hyperedge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParticipantRole {
    /// Subject / primary anchor.
    Subject,
    /// Object / target entity.
    Object,
    /// Environmental context or constraint.
    Context,
    /// Evidence source.
    Source,
    /// Older superseded assertion.
    Older,
    /// Newer superseding assertion.
    Newer,
    /// Procedural skill or workflow.
    Procedure,
    /// Prerequisite or precondition.
    Precondition,
    /// Produced artifact or outcome.
    Output,
    /// General symmetric member.
    Member,
}

impl ParticipantRole {
    /// Canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Subject => "subject",
            Self::Object => "object",
            Self::Context => "context",
            Self::Source => "source",
            Self::Older => "older",
            Self::Newer => "newer",
            Self::Procedure => "procedure",
            Self::Precondition => "precondition",
            Self::Output => "output",
            Self::Member => "member",
        }
    }
}

/// A single node participating in a hyperedge with a semantic role and incidence weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Participant {
    /// Participating node ID.
    pub node: NodeId,
    /// Semantic role inside the hyperedge.
    pub role: ParticipantRole,
    /// Relative role weight (defaults to `1.0`).
    pub weight: f64,
}

impl Participant {
    /// Creates a participant with default weight `1.0`.
    #[must_use]
    pub const fn new(node: NodeId, role: ParticipantRole) -> Self {
        Self {
            node,
            role,
            weight: 1.0,
        }
    }

    /// Creates a participant with explicit weight.
    #[must_use]
    pub fn weighted(node: NodeId, role: ParticipantRole, weight: f64) -> Self {
        Self {
            node,
            role,
            weight: weight.max(0.01),
        }
    }
}

/// Typed bi-temporal n-ary hyperedge connecting `k >= 2` nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct Hyperedge {
    /// Unique hyperedge identifier.
    pub id: EdgeId,
    /// Relation kind.
    pub kind: EdgeKind,
    /// Optional concise label describing the relation.
    pub label: String,
    /// Participating nodes and their roles.
    pub participants: Vec<Participant>,
    /// Structural base weight.
    pub base_weight: f64,
    /// Hebbian plasticity multiplier reinforced on successful episodes.
    pub hebbian_weight: f64,
    /// `Cognee`-style dynamic retrieval-feedback weight (`[0.25, 2.5]`, default `1.0`)
    /// reinforced on helpful retrieval paths and attenuated on misleading distractor paths.
    pub feedback_weight: f64,
    /// Bi-temporal coordinates.
    pub temporal: BiTemporal,
    /// Epistemic confidence of this hyperedge.
    pub opinion: Opinion,
}

impl Hyperedge {
    /// Effective active weight combining edge kind, base weight, Hebbian strength, feedback weight, and belief.
    #[must_use]
    pub fn effective_weight(&self) -> f64 {
        self.effective_weight_with_feedback(1.0)
    }

    /// Effective active weight scaled by `feedback_weight.powf(feedback_influence)`.
    ///
    /// Setting `feedback_influence = 0.0` cleanly disables dynamic feedback bias while preserving
    /// baseline structural weights.
    #[must_use]
    pub fn effective_weight_with_feedback(&self, feedback_influence: f64) -> f64 {
        let belief_factor = 0.25 + 0.75 * self.opinion.projected_probability();
        let fb_inf = feedback_influence.clamp(0.0, 2.0);
        let fb_mult = self.feedback_weight.clamp(0.25, 2.5).powf(fb_inf);
        self.kind.default_ppr_weight()
            * self.base_weight.max(0.05)
            * self.hebbian_weight.clamp(0.15, 4.0)
            * fb_mult
            * belief_factor
    }
}
