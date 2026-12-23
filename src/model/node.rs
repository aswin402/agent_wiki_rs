//! Unified hypergraph node representation spanning wiki pages, entities,
//! bi-temporal facts, skills, workflows, raw sources, and episodes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::model::{BiTemporal, GeoLocation, NodeId, Opinion, SourceTrust, Timestamp};

/// Default ACT-R base-level forgetting exponent `d = 0.5`.
const DEFAULT_ACTR_DECAY: f64 = 0.5;
/// Discount factor for non-stationary Beta-Bernoulli skill/workflow bandits.
const DEFAULT_BANDIT_DISCOUNT: f64 = 0.85;
/// Weak optimistic Beta prior `(alpha0, beta0)` for cold-start skills.
const BANDIT_ALPHA0: f64 = 1.4;
const BANDIT_BETA0: f64 = 1.0;

/// First-class knowledge node kinds unified in a single hypergraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeKind {
    /// Immutable evidence source (Karpathy `raw/` layer).
    RawSource,
    /// Compiled synthesis / concept page (Karpathy `wiki/` + A-MEM Zettelkasten card).
    WikiPage,
    /// Canonical entity, symbol, library, tool, or component.
    Entity,
    /// Bi-temporal atomic claim with Subjective Logic belief opinion.
    Fact,
    /// Procedural capability (`SKILL.md`) with empirical bandit reliability.
    Skill,
    /// Composable multi-step workflow linking skills, preconditions, and checks.
    Workflow,
    /// Recorded execution episode linking queries, used nodes, and outcomes.
    Episode,
}

impl NodeKind {
    /// Returns a short canonical string tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RawSource => "raw",
            Self::WikiPage => "wiki",
            Self::Entity => "entity",
            Self::Fact => "fact",
            Self::Skill => "skill",
            Self::Workflow => "workflow",
            Self::Episode => "episode",
        }
    }

    /// Returns `true` for procedural executable artifacts (`Skill` or `Workflow`).
    #[must_use]
    pub const fn is_procedural(self) -> bool {
        matches!(self, Self::Skill | Self::Workflow)
    }

    /// Canonical display/packing order for KV-cache-friendly prompt assembly.
    #[must_use]
    pub const fn packing_order(self) -> u8 {
        match self {
            Self::WikiPage => 0,
            Self::Workflow => 1,
            Self::Skill => 2,
            Self::Fact => 3,
            Self::Entity => 4,
            Self::RawSource => 5,
            Self::Episode => 6,
        }
    }
}

impl fmt::Display for NodeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// OpenViking-inspired 6-category memory taxonomy splitting **User Scope** (shared factual
/// memory across agents) from **Agent Scope** (operational execution memory).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryCategory {
    /// User scope: foundational identity & persona attributes (`wiki://user/memories/profile/`).
    Profile,
    /// User scope: likes, dislikes, coding conventions, constraints (`wiki://user/memories/preferences/`).
    Preference,
    /// User scope: persistent named entities & environment specs (`wiki://user/memories/entities/`).
    Entity,
    /// User scope: chronological dated events & decisions (`wiki://user/memories/events/`, time-decay protected!).
    Event,
    /// Agent scope: concrete solved problem cases & task episodes (`wiki://agent/memories/cases/`).
    Case,
    /// Agent scope: recurring behavioral & operational patterns (`wiki://agent/memories/patterns/`).
    Pattern,
}

impl MemoryCategory {
    /// Canonical lowercase category segment used in `wiki://` URIs and persistence.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Profile => "profile",
            Self::Preference => "preferences",
            Self::Entity => "entities",
            Self::Event => "events",
            Self::Case => "cases",
            Self::Pattern => "patterns",
        }
    }

    /// Parses a category string (`profile|preference|preferences|entity|entities|event|events|case|cases|pattern|patterns`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "profile" => Some(Self::Profile),
            "preference" | "preferences" => Some(Self::Preference),
            "entity" | "entities" => Some(Self::Entity),
            "event" | "events" => Some(Self::Event),
            "case" | "cases" => Some(Self::Case),
            "pattern" | "patterns" => Some(Self::Pattern),
            _ => None,
        }
    }

    /// Returns `true` for user-scoped memory categories (`Profile`, `Preference`, `Entity`, `Event`),
    /// and `false` for agent-scoped operational categories (`Case`, `Pattern`).
    #[must_use]
    pub const fn is_user_scoped(self) -> bool {
        matches!(
            self,
            Self::Profile | Self::Preference | Self::Entity | Self::Event
        )
    }

    /// Returns `true` when time-decay erosion is disabled (`Event` historical timeline facts
    /// and `Profile` identity anchors remain durable regardless of age).
    #[must_use]
    pub const fn is_decay_protected(self) -> bool {
        matches!(self, Self::Event | Self::Profile)
    }
}

/// Lifecycle status of a knowledge node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeStatus {
    /// Active and eligible for standard retrieval.
    Active,
    /// Newly distilled/proposed; awaiting held-out gate validation or exploration.
    Candidate,
    /// Replaced by a newer assertion via AGM revision or belief update.
    Superseded,
    /// Conflicting low-trust assertion quarantined until stronger corroboration arrives.
    Disputed,
    /// Pruned or retired during Dream consolidation.
    Archived,
}

impl NodeStatus {
    /// Canonical string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Candidate => "candidate",
            Self::Superseded => "superseded",
            Self::Disputed => "disputed",
            Self::Archived => "archived",
        }
    }
}

/// Progressive disclosure resolution tier for token-budgeted context packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResolutionTier {
    /// Lightweight index handle (~15–30 tokens).
    L0,
    /// Distilled summary / interface / triggers (~60–150 tokens).
    L1,
    /// Full body, procedural steps, code, and verification checks.
    L2,
}

impl ResolutionTier {
    /// Information retention multiplier `phi_r` used in submodular context packing.
    #[must_use]
    pub const fn fidelity(self) -> f64 {
        match self {
            Self::L0 => 0.30,
            Self::L1 => 0.74,
            Self::L2 => 1.00,
        }
    }

    /// Short display label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L0 => "L0",
            Self::L1 => "L1",
            Self::L2 => "L2",
        }
    }
}

/// Multi-resolution content payload stored inside every node with precomputed token counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierContent {
    /// L0 handle: compact identifier + title + key tags.
    pub handle: String,
    /// L1 digest: concise summary, preconditions, or trigger spec.
    pub digest: String,
    /// L2 full: complete markdown/procedural body.
    pub full: String,
    /// Estimated token cost of L0.
    pub tokens_l0: usize,
    /// Estimated token cost of L1.
    pub tokens_l1: usize,
    /// Estimated token cost of L2.
    pub tokens_l2: usize,
}

impl TierContent {
    /// Builds a three-tier representation from title, digest, and full body.
    #[must_use]
    pub fn new(kind: NodeKind, title: &str, tags: &[String], digest: String, full: String) -> Self {
        let tag_str = if tags.is_empty() {
            String::new()
        } else {
            format!(" [{}]", tags.join(", "))
        };
        let handle = format!("[{kind}] {title}{tag_str}");
        let digest = if digest.trim().is_empty() {
            truncate_chars(&full, 220)
        } else {
            digest
        };
        let tokens_l0 = estimate_tokens(&handle).max(8);
        let tokens_l1 = estimate_tokens(&digest).max(tokens_l0 + 4);
        let tokens_l2 = estimate_tokens(&full).max(tokens_l1 + 4);
        Self {
            handle,
            digest,
            full,
            tokens_l0,
            tokens_l1,
            tokens_l2,
        }
    }

    /// Returns the rendered text for the specified resolution tier.
    #[must_use]
    pub fn text(&self, tier: ResolutionTier) -> &str {
        match tier {
            ResolutionTier::L0 => &self.handle,
            ResolutionTier::L1 => &self.digest,
            ResolutionTier::L2 => &self.full,
        }
    }

    /// Returns the token cost for the specified resolution tier.
    #[must_use]
    pub const fn token_cost(&self, tier: ResolutionTier) -> usize {
        match tier {
            ResolutionTier::L0 => self.tokens_l0,
            ResolutionTier::L1 => self.tokens_l1,
            ResolutionTier::L2 => self.tokens_l2,
        }
    }
}

/// Structured canonical key for a factual claim, enabling exact AGM conflict detection.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClaimKey {
    /// Subject entity/component (normalized lowercase).
    pub subject: String,
    /// Predicate/attribute name (normalized lowercase).
    pub predicate: String,
    /// Optional scope (e.g., `"prod"`, `"linux"`, `"global"`).
    pub scope: String,
    /// Claimed value (normalized for equivalence checks).
    pub value: String,
}

impl ClaimKey {
    /// Creates a normalized claim key.
    #[must_use]
    pub fn new(subject: &str, predicate: &str, scope: &str, value: &str) -> Self {
        Self {
            subject: subject.trim().to_ascii_lowercase(),
            predicate: predicate.trim().to_ascii_lowercase(),
            scope: if scope.trim().is_empty() {
                "global".to_string()
            } else {
                scope.trim().to_ascii_lowercase()
            },
            value: value.trim().to_ascii_lowercase(),
        }
    }

    /// Returns the canonical slot tuple `(subject, predicate, scope)` without the value.
    #[must_use]
    pub fn slot_id(&self) -> String {
        format!("{}::{}::{}", self.subject, self.predicate, self.scope)
    }

    /// Returns `true` if two claims address the same slot with incompatible values.
    #[must_use]
    pub fn conflicts_with(&self, other: &Self) -> bool {
        self.subject == other.subject
            && self.predicate == other.predicate
            && self.scope == other.scope
            && self.value != other.value
    }

    /// Returns `true` if two claims assert the exact same `(subject, predicate, scope, value)`.
    #[must_use]
    pub fn corroborates(&self, other: &Self) -> bool {
        self == other
    }
}

/// ACT-R declarative memory access trace computing power-law base-level activation.
#[derive(Debug, Clone, PartialEq)]
pub struct ActrTrace {
    /// Chronological timestamps when this node was created or positively reinforced.
    pub accesses: Vec<Timestamp>,
    /// Power-law forgetting exponent (canonical ACT-R default `0.5`).
    pub decay: f64,
}

impl ActrTrace {
    /// Initializes an access trace with a single creation timestamp.
    #[must_use]
    pub fn new(created_at: Timestamp) -> Self {
        Self {
            accesses: vec![created_at],
            decay: DEFAULT_ACTR_DECAY,
        }
    }

    /// Records a positive access/reinforcement event.
    pub fn record_access(&mut self, at: Timestamp) {
        self.accesses.push(at);
        // Keep bounded history of the most recent 64 reinforcements for O(1) scoring.
        if self.accesses.len() > 64 {
            let excess = self.accesses.len() - 64;
            self.accesses.drain(0..excess);
        }
    }

    /// Computes ACT-R base-level activation `B_i(t) = ln(sum_j max(t - t_j, 1)^(-d))`.
    #[must_use]
    pub fn base_level_activation(&self, now: Timestamp) -> f64 {
        let mut sum = 0.0_f64;
        for &t in &self.accesses {
            if t.0 <= now.0 {
                let dt = (now.0 - t.0).max(1) as f64;
                sum += dt.powf(-self.decay);
            }
        }
        (sum + 1e-6).ln()
    }

    /// Maps raw base-level activation smoothly into `(0, 1)` via logistic scaling.
    #[must_use]
    pub fn normalized_activation(&self, now: Timestamp) -> f64 {
        let b = self.base_level_activation(now);
        1.0 / (1.0 + (-0.65 * (b + 1.0)).exp())
    }

    /// OpenViking-inspired sigmoid active-count hotness with optional **Event Time-Decay Protection**:
    /// - When `decay_protected` is `true` (`MemoryCategory::Event` / `Profile`), computes pure
    ///   frequency reinforcement `sigmoid(ln(1 + active_count))` without exponential age decay so
    ///   historical dates & identity facts never fade away over multi-month horizons!
    /// - When `decay_protected` is `false`, blends ACT-R base-level activation with sigmoid active-count hotness.
    #[must_use]
    pub fn hotness_activation(&self, now: Timestamp, decay_protected: bool) -> f64 {
        let active_count = self.accesses.len().max(1) as f64;
        let sigmoid_freq = 1.0 / (1.0 + (-(active_count.ln_1p() - 0.5)).exp());
        if decay_protected {
            sigmoid_freq.clamp(0.55, 1.0)
        } else {
            let actr = self.normalized_activation(now);
            (0.75 * actr + 0.25 * sigmoid_freq).clamp(0.0, 1.0)
        }
    }
}

/// Routing policy for empirical skill and workflow selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingMode {
    /// Production mode: conservative lower-confidence-bound utility (suppresses risky skills).
    Exploit,
    /// Online learning mode: optimistic Bayes-UCB / Thompson exploration bonus.
    Explore,
    /// Deterministic exploration with seed for reproducible benchmarks.
    ThompsonSeeded(u64),
}

/// Non-stationary discounted Beta-Bernoulli bandit tracking empirical skill/workflow utility,
/// augmented with a Page-Hinkley change-point detector for rapid regime-drift adaptation.
#[derive(Debug, Clone, PartialEq)]
pub struct BanditStats {
    /// Discounted global success pseudo-count.
    pub alpha: f64,
    /// Discounted global failure pseudo-count.
    pub beta: f64,
    /// Exponential recency discount `gamma` in `(0.5, 1.0]`.
    pub discount: f64,
    /// Total observed trials (undiscounted).
    pub trials: u64,
    /// Total raw successes.
    pub successes: u64,
    /// Running exponential moving average of token/step efficiency in `(0, 1]`.
    pub efficiency_ema: f64,
    /// Historical baseline success rate tracked for Page-Hinkley drift detection.
    pub baseline_ema: f64,
    /// Cumulative downward-surprise statistic `M_t` for Page-Hinkley change-point detection.
    pub ph_cumsum: f64,
    /// Consecutive recent failure streak counter.
    pub consecutive_failures: u32,
    /// Context-conditioned discounted Beta posteriors keyed by domain/context tag.
    pub context_posteriors: BTreeMap<String, (f64, f64)>,
}

impl Default for BanditStats {
    fn default() -> Self {
        Self::new(DEFAULT_BANDIT_DISCOUNT)
    }
}

impl BanditStats {
    /// Creates a cold-start bandit with weak prior and exponential discount `discount`.
    #[must_use]
    pub fn new(discount: f64) -> Self {
        Self {
            alpha: BANDIT_ALPHA0,
            beta: BANDIT_BETA0,
            discount: discount.clamp(0.55, 0.995),
            trials: 0,
            successes: 0,
            efficiency_ema: 0.75,
            baseline_ema: 0.58,
            ph_cumsum: 0.0,
            consecutive_failures: 0,
            context_posteriors: BTreeMap::new(),
        }
    }

    /// Updates global and context-conditioned Beta posteriors with a reward in `[0, 1]`,
    /// triggering Page-Hinkley variance inflation if a sharp regime drop is detected.
    pub fn observe(&mut self, reward: f64, efficiency: f64, context_tags: &[String]) {
        let r = reward.clamp(0.0, 1.0);
        let eff = efficiency.clamp(0.05, 1.0);
        let g = self.discount;

        // Page-Hinkley downward drift test (detects when a previously working skill suddenly breaks).
        let ph_delta = 0.14;
        self.ph_cumsum = (self.ph_cumsum + (self.baseline_ema - r - ph_delta)).max(0.0);
        if r < 0.35 {
            self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        } else {
            self.consecutive_failures = 0;
        }

        let drift_triggered = self.trials >= 4
            && (self.ph_cumsum > 1.25
                || (self.consecutive_failures >= 2 && self.baseline_ema > 0.62));

        if drift_triggered {
            // Change-point detected: collapse stale optimistic memory while retaining high failure certainty
            // so the broken skill does NOT receive an artificial UCB uncertainty rebound!
            self.alpha = 0.35 + r;
            self.beta = (self.beta + 3.6 + (1.0 - r) * 2.0).clamp(4.0, 9.0);
            self.ph_cumsum = 0.0;
            self.baseline_ema = 0.30 * self.baseline_ema + 0.70 * r;
            for tag in context_tags {
                let key = tag.trim().to_ascii_lowercase();
                if let Some(entry) = self.context_posteriors.get_mut(&key) {
                    entry.0 = 0.30 + r;
                    entry.1 = (entry.1 + 3.2 + (1.0 - r) * 1.8).clamp(3.5, 8.0);
                }
            }
        } else {
            // Standard discounted Bayesian update with mild prior anchoring.
            self.alpha = g * self.alpha + r + (1.0 - g) * (0.20 * BANDIT_ALPHA0);
            self.beta = g * self.beta + (1.0 - r) + (1.0 - g) * (0.20 * BANDIT_BETA0);
            self.baseline_ema = 0.86 * self.baseline_ema + 0.14 * r;

            for tag in context_tags {
                let key = tag.trim().to_ascii_lowercase();
                if key.is_empty() {
                    continue;
                }
                let entry = self
                    .context_posteriors
                    .entry(key)
                    .or_insert((0.5 * BANDIT_ALPHA0, 0.5 * BANDIT_BETA0));
                entry.0 = g * entry.0 + r + (1.0 - g) * 0.15;
                entry.1 = g * entry.1 + (1.0 - r) + (1.0 - g) * 0.15;
            }
        }

        self.trials = self.trials.saturating_add(1);
        if r >= 0.75 {
            self.successes = self.successes.saturating_add(1);
        }
        self.efficiency_ema = 0.75 * self.efficiency_ema + 0.25 * eff;
    }

    /// Returns effective `(alpha, beta)` using hierarchical shrinkage over matching context tags.
    #[must_use]
    pub fn effective_params(&self, query_tags: &[String]) -> (f64, f64) {
        let mut ctx_a = 0.0;
        let mut ctx_b = 0.0;
        let mut matches = 0_usize;
        for tag in query_tags {
            let key = tag.trim().to_ascii_lowercase();
            if let Some(&(a, b)) = self.context_posteriors.get(&key) {
                ctx_a += a;
                ctx_b += b;
                matches += 1;
            }
        }
        if matches == 0 {
            (self.alpha, self.beta)
        } else {
            let m = matches as f64;
            // Hierarchical pooling: context posterior weighted 2x relative to global prior.
            (
                0.45 * self.alpha + (ctx_a / m) * 1.35,
                0.45 * self.beta + (ctx_b / m) * 1.35,
            )
        }
    }

    /// Posterior mean success probability for the given context tags.
    #[must_use]
    pub fn posterior_mean(&self, query_tags: &[String]) -> f64 {
        let (a, b) = self.effective_params(query_tags);
        a / (a + b)
    }

    /// Posterior standard deviation of the Beta distribution.
    #[must_use]
    pub fn posterior_std(&self, query_tags: &[String]) -> f64 {
        let (a, b) = self.effective_params(query_tags);
        let n = a + b;
        ((a * b) / (n * n * (n + 1.0))).sqrt()
    }

    /// Upper confidence bound (`mean + z * std`), used for exploration and pruning checks.
    #[must_use]
    pub fn upper_confidence_bound(&self, query_tags: &[String], z: f64) -> f64 {
        let mean = self.posterior_mean(query_tags);
        let std = self.posterior_std(query_tags);
        (mean + z * std).clamp(0.0, 1.0)
    }

    /// Lower confidence bound (`mean - z * std`), used for conservative production routing.
    #[must_use]
    pub fn lower_confidence_bound(&self, query_tags: &[String], z: f64) -> f64 {
        let mean = self.posterior_mean(query_tags);
        let std = self.posterior_std(query_tags);
        (mean - z * std).clamp(0.0, 1.0)
    }

    /// Computes routing score in `[0, 1]` under the requested [`RoutingMode`].
    #[must_use]
    pub fn routing_score(&self, query_tags: &[String], mode: RoutingMode, node_salt: u64) -> f64 {
        let base = match mode {
            RoutingMode::Exploit => {
                0.70 * self.posterior_mean(query_tags)
                    + 0.30 * self.lower_confidence_bound(query_tags, 1.0)
            }
            RoutingMode::Explore => {
                // Optimism in the face of plausible uncertainty:
                // strong exploration bonus for untested skills, attenuated when confirmed failing.
                let mean = self.posterior_mean(query_tags);
                let std = self.posterior_std(query_tags);
                let bonus = if self.trials == 0 {
                    1.35 * std
                } else if mean < 0.32 {
                    0.15 * std
                } else {
                    0.65 * std
                };
                (mean + bonus).clamp(0.0, 1.0)
            }
            RoutingMode::ThompsonSeeded(seed) => {
                let (a, b) = self.effective_params(query_tags);
                sample_beta_approx(a, b, seed ^ node_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            }
        };
        (0.92 * base + 0.08 * self.efficiency_ema).clamp(0.0, 1.0)
    }
}

/// Multi-agent governance visibility for a knowledge node (`MemOS` `MemCube` ACL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum AccessVisibility {
    /// Readable by all agents and global queries (default for backwards compatibility).
    #[default]
    Public,
    /// Readable only by `owner` and agents explicitly listed in `allowed_agents`.
    Shared,
    /// Strictly isolated to `owner` (never leaked to other agents or unscoped queries).
    Private,
}

impl AccessVisibility {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Shared => "shared",
            Self::Private => "private",
        }
    }

    /// Parses `"public"`, `"shared"`, or `"private"`.
    #[must_use]
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "private" => Self::Private,
            "shared" => Self::Shared,
            _ => Self::Public,
        }
    }
}

/// Governed access-control policy attached to a hypergraph node (`MemCube` RBAC).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AccessPolicy {
    /// Owning agent/user identifier (empty = system/global).
    pub owner: String,
    /// Visibility tier (`Public`, `Shared`, `Private`).
    pub visibility: AccessVisibility,
    /// Explicit peer agent allow-list when `visibility == AccessVisibility::Shared`.
    pub allowed_agents: BTreeSet<String>,
}

impl AccessPolicy {
    /// Unrestricted public visibility policy.
    #[must_use]
    pub fn public() -> Self {
        Self::default()
    }

    /// Strictly private policy visible only to `owner`.
    #[must_use]
    pub fn private(owner: impl Into<String>) -> Self {
        Self {
            owner: owner.into().trim().to_ascii_lowercase(),
            visibility: AccessVisibility::Private,
            allowed_agents: BTreeSet::new(),
        }
    }

    /// Shared policy visible to `owner` and `allowed_agents`.
    #[must_use]
    pub fn shared<I, S>(owner: impl Into<String>, allowed_agents: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            owner: owner.into().trim().to_ascii_lowercase(),
            visibility: AccessVisibility::Shared,
            allowed_agents: allowed_agents
                .into_iter()
                .map(|s| s.into().trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect(),
        }
    }

    /// Returns `true` when `requester` is authorized to read this node.
    #[must_use]
    pub fn can_read(&self, requester: Option<&str>) -> bool {
        match self.visibility {
            AccessVisibility::Public => true,
            AccessVisibility::Private => {
                requester.is_some_and(|r| r.trim().to_ascii_lowercase() == self.owner)
            }
            AccessVisibility::Shared => requester.is_some_and(|r| {
                let low = r.trim().to_ascii_lowercase();
                low == self.owner || self.allowed_agents.contains(&low)
            }),
        }
    }
}

/// Explicit 3-tier `MemOS`-inspired `MemLifecycle` residence tier for every memory node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum MemoryTier {
    /// Ephemeral high-churn short-term working memory (`L1`).
    WorkingL1,
    /// Verified durable bi-temporal hypergraph long-term memory (`L2`, default).
    #[default]
    LongTermL2,
    /// Crystallized high-trust hot activation tier (`L3`) eligible for KV-prefix Core Block pinning.
    ActivationL3,
}

impl MemoryTier {
    /// Canonical `snake_case` label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WorkingL1 => "working_l1",
            Self::LongTermL2 => "long_term_l2",
            Self::ActivationL3 => "activation_l3",
        }
    }

    /// Parses a persisted or CLI tier label.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "working" | "l1" | "working_l1" => Self::WorkingL1,
            "activation" | "l3" | "activation_l3" => Self::ActivationL3,
            _ => Self::LongTermL2,
        }
    }
}

/// Complete node in the unified knowledge hypergraph.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// Unique node identifier.
    pub id: NodeId,
    /// Kind of knowledge object.
    pub kind: NodeKind,
    /// Lifecycle status.
    pub status: NodeStatus,
    /// Short canonical title.
    pub title: String,
    /// Normalized tags/domains for scoping and contextual bandit routing.
    pub tags: Vec<String>,
    /// Explicit trigger phrases (especially for `Skill` and `Workflow` nodes).
    pub triggers: Vec<String>,
    /// Multi-resolution L0/L1/L2 content payload.
    pub content: TierContent,
    /// Bi-temporal coordinates.
    pub temporal: BiTemporal,
    /// Epistemic confidence modeled with Subjective Logic.
    pub opinion: Opinion,
    /// Source trust tier.
    pub source_trust: SourceTrust,
    /// Optional structured claim key (used for AGM belief revision on `Fact` nodes).
    pub claim_key: Option<ClaimKey>,
    /// ACT-R declarative reinforcement trace.
    pub actr: ActrTrace,
    /// Empirical bandit statistics (primarily used on `Skill` and `Workflow` nodes).
    pub bandit: BanditStats,
    /// Optional external dense vector embedding (when an external embedder is plugged in).
    pub embedding: Option<Vec<f32>>,
    /// Ordered sequence of step names/skill IDs if this node is a `Workflow`.
    pub workflow_steps: Vec<String>,
    /// Optional community cluster ID assigned during Dream consolidation.
    pub community_id: Option<u64>,
    /// Optional grounded source file/line citation (e.g., `"src/retrieval/packer.rs:42"`).
    pub source_loc: Option<String>,
    /// Optional structural complexity metric (branch complexity proxy for code modules).
    pub complexity: u32,
    /// Optional project scope isolation (`None` = global, `Some("proj")` = scoped to that project).
    pub project_scope: Option<String>,
    /// Optional external asset URI (`OKF` `resource:`, e.g. `bigquery://proj/ds/tbl`, `dashboard://...`).
    pub resource_uri: Option<String>,
    /// Optional `OKF` semantic type discriminator (`Concept`, `Metric`, `Policy`, `Table`, `Guide`).
    pub okf_type: Option<String>,
    /// Lossless forward-compatible custom YAML frontmatter keys (`OKF` extensibility conformance).
    pub extra_frontmatter: BTreeMap<String, String>,
    /// Multi-agent RBAC visibility & ownership policy (`MemCube` governance).
    pub access: AccessPolicy,
    /// Optional Time-To-Live expiration timestamp (`MemLifecycle` auto-expiry).
    pub expires_at: Option<Timestamp>,
    /// Optional `OpenViking` 6-category memory classification (`User` vs `Agent` scope + Event decay protection).
    pub memory_category: Option<MemoryCategory>,
    /// Hard immutability lock (`mem0`-inspired): prevents automated supersession, Dream merging,
    /// entity-resolution rewriting, or branch-merge overwrites until explicitly unlocked.
    pub immutable: bool,
    /// Optional domain-specific custom category label (`mem0` `custom_categories` taxonomy).
    pub custom_category: Option<String>,
    /// Explicit 3-tier `MemLifecycle` tier (`WorkingL1` / `LongTermL2` / `ActivationL3`).
    pub memory_tier: MemoryTier,
    /// Optional `Cognee` `DataPoint` field-selective indexing whitelist (`extra_frontmatter` keys
    /// indexed into BM25+/trigrams; empty = index standard title/digest/body fields).
    pub index_fields: Vec<String>,
    /// Optional `Hyper-Extract` spatio-temporal coordinate / hierarchical region scope (`AutoSpatioTemporalGraph`).
    pub geo_location: Option<GeoLocation>,
    /// Optional scheduled soft-forget timestamp (`Supermemory` `forgetAfter`, distinct from hard TTL `expires_at`).
    pub forget_after: Option<Timestamp>,
    /// Optional auditable reason why this node was soft-forgotten (`Supermemory` `forgetReason`).
    pub forget_reason: Option<String>,
    /// Timestamp when this node was explicitly soft-forgotten (`None` = active, recoverable via `unforget_node`).
    pub forgotten_at: Option<Timestamp>,
    /// Monotonic version counter incremented on revision/refinement.
    pub version: u32,
}

impl Node {
    /// Returns `true` if this node has an explicit TTL that has elapsed by `now`.
    #[must_use]
    pub const fn is_expired_at(&self, now: Timestamp) -> bool {
        match self.expires_at {
            Some(exp) => now.raw() >= exp.raw(),
            None => false,
        }
    }

    /// Returns `true` if this node is soft-forgotten (either explicitly via [`Self::forgotten_at`]
    /// or via a scheduled [`Self::forget_after`] threshold elapsed by `now`).
    #[must_use]
    pub const fn is_forgotten_at(&self, now: Timestamp) -> bool {
        if self.forgotten_at.is_some() {
            return true;
        }
        match self.forget_after {
            Some(t) => now.raw() >= t.raw(),
            None => false,
        }
    }

    /// Returns cognitive activation in `(0, 1]`, automatically applying **Event Time-Decay
    /// Protection** and sigmoid active-count hotness when [`Self::memory_category`] is set.
    #[must_use]
    pub fn cognitive_activation(&self, now: Timestamp) -> f64 {
        match self.memory_category {
            Some(cat) => self.actr.hotness_activation(now, cat.is_decay_protected()),
            None => self.actr.normalized_activation(now),
        }
    }
}

/// Ergonomic input payload for creating a new node.
#[derive(Debug, Clone)]
pub struct NodeDraft {
    /// Kind of node to insert.
    pub kind: NodeKind,
    /// Short title.
    pub title: String,
    /// Concise L1 digest (auto-derived from `body` if empty).
    pub digest: String,
    /// Full L2 markdown/procedural body.
    pub body: String,
    /// Semantic tags and domain scopes.
    pub tags: Vec<String>,
    /// Explicit activation triggers (for skills/workflows).
    pub triggers: Vec<String>,
    /// Source reliability tier.
    pub source_trust: SourceTrust,
    /// Self-reported claim confidence in `(0, 1]`.
    pub confidence: f64,
    /// Real-world validity start time.
    pub valid_from: Timestamp,
    /// Transaction insertion time.
    pub tx_time: Timestamp,
    /// Initial lifecycle status (`Active` by default).
    pub status: NodeStatus,
    /// Optional structured claim key for AGM conflict detection.
    pub claim_key: Option<ClaimKey>,
    /// Optional workflow steps.
    pub workflow_steps: Vec<String>,
    /// Optional precomputed dense embedding.
    pub embedding: Option<Vec<f32>>,
    /// Optional grounded source file/line citation.
    pub source_loc: Option<String>,
    /// Optional structural complexity metric for code modules.
    pub complexity: u32,
    /// Optional project scope isolation (`None` = global).
    pub project_scope: Option<String>,
    /// Optional external asset URI (`OKF` `resource:`).
    pub resource_uri: Option<String>,
    /// Optional `OKF` semantic `type:` discriminator.
    pub okf_type: Option<String>,
    /// Lossless forward-compatible custom YAML frontmatter keys.
    pub extra_frontmatter: BTreeMap<String, String>,
    /// Multi-agent RBAC visibility & ownership policy.
    pub access: AccessPolicy,
    /// Optional Time-To-Live expiration timestamp.
    pub expires_at: Option<Timestamp>,
    /// Optional `OpenViking` 6-category memory classification (`User` vs `Agent` scope).
    pub memory_category: Option<MemoryCategory>,
    /// Hard immutability lock protecting critical invariants from automated overwrite/merge/delete.
    pub immutable: bool,
    /// Optional domain-specific custom category label (`custom_categories`).
    pub custom_category: Option<String>,
    /// Initial `MemLifecycle` tier (`WorkingL1` / `LongTermL2` / `ActivationL3`, default `LongTermL2`).
    pub memory_tier: MemoryTier,
    /// Optional `Cognee` `DataPoint` field-selective indexing whitelist.
    pub index_fields: Vec<String>,
    /// Optional spatio-temporal coordinate / hierarchical region scope (`AutoSpatioTemporalGraph`).
    pub geo_location: Option<GeoLocation>,
    /// Optional scheduled conditional soft-forgetting timestamp (`Supermemory` `forgetAfter`).
    pub forget_after: Option<Timestamp>,
    /// Optional auditable reason attached to soft-forgetting (`Supermemory` `forgetReason`).
    pub forget_reason: Option<String>,
}

impl NodeDraft {
    /// Creates a standard active draft with sensible defaults.
    #[must_use]
    pub fn new(
        kind: NodeKind,
        title: impl Into<String>,
        body: impl Into<String>,
        now: Timestamp,
    ) -> Self {
        Self {
            kind,
            title: title.into(),
            digest: String::new(),
            body: body.into(),
            tags: Vec::new(),
            triggers: Vec::new(),
            source_trust: SourceTrust::AgentObserved,
            confidence: 0.85,
            valid_from: now,
            tx_time: now,
            status: NodeStatus::Active,
            claim_key: None,
            workflow_steps: Vec::new(),
            embedding: None,
            source_loc: None,
            complexity: 0,
            project_scope: None,
            resource_uri: None,
            okf_type: None,
            extra_frontmatter: BTreeMap::new(),
            access: AccessPolicy::public(),
            expires_at: None,
            memory_category: None,
            immutable: false,
            custom_category: None,
            memory_tier: MemoryTier::LongTermL2,
            index_fields: Vec::new(),
            geo_location: None,
            forget_after: None,
            forget_reason: None,
        }
    }

    /// Schedules conditional soft-forgetting after `forget_after` with an optional auditable `reason`
    /// (`Supermemory`-inspired `forgetAfter` / `forgetReason`, recoverable via `unforget_node`).
    #[must_use]
    pub fn with_forget_after(mut self, forget_after: Timestamp, reason: impl Into<String>) -> Self {
        self.forget_after = Some(forget_after);
        let r = reason.into().trim().to_string();
        if !r.is_empty() {
            self.forget_reason = Some(r);
        }
        self
    }

    /// Attaches optional WGS84 coordinates and/or hierarchical region/zone spatial scope
    /// (`Hyper-Extract` `AutoSpatioTemporalGraph`).
    #[must_use]
    pub fn with_geo_location(mut self, geo: GeoLocation) -> Self {
        self.geo_location = if geo.is_empty() { None } else { Some(geo) };
        self
    }

    /// Declares explicit `Cognee` `DataPoint` `index_fields` so only whitelisted structured
    /// fields enter BM25+ / trigram search while noisy metadata stays stored losslessly.
    #[must_use]
    pub fn with_index_fields(mut self, fields: Vec<String>) -> Self {
        self.index_fields = fields
            .into_iter()
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .collect();
        self
    }

    /// Sets the initial 3-tier `MemLifecycle` residence tier (`WorkingL1` / `LongTermL2` / `ActivationL3`).
    #[must_use]
    pub const fn with_memory_tier(mut self, tier: MemoryTier) -> Self {
        self.memory_tier = tier;
        self
    }

    /// Marks this node as `immutable` (protected from automated supersession, Dream dedup, and branch merge overwrites).
    #[must_use]
    pub const fn with_immutable(mut self, immutable: bool) -> Self {
        self.immutable = immutable;
        self
    }

    /// Assigns a custom domain category label (e.g. `"incident_postmortem"`, `"sql_migration"`).
    #[must_use]
    pub fn with_custom_category(mut self, category: impl Into<String>) -> Self {
        let c = category.into().trim().to_ascii_lowercase();
        if !c.is_empty() {
            self.custom_category = Some(c);
        }
        self
    }

    /// Assigns an `OpenViking` 6-category memory classification (enables `wiki://user|agent/memories/...`
    /// routing and automatic Event/Profile time-decay protection).
    #[must_use]
    pub const fn with_memory_category(mut self, category: MemoryCategory) -> Self {
        self.memory_category = Some(category);
        self
    }

    /// Sets a custom concise L1 digest.
    #[must_use]
    pub fn with_digest(mut self, digest: impl Into<String>) -> Self {
        self.digest = digest.into();
        self
    }

    /// Sets semantic tags.
    #[must_use]
    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tags = tags.into_iter().map(Into::into).collect();
        self
    }

    /// Sets explicit trigger phrases.
    #[must_use]
    pub fn with_triggers<I, S>(mut self, triggers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.triggers = triggers.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the source trust tier and claim confidence.
    #[must_use]
    pub const fn with_trust(mut self, trust: SourceTrust, confidence: f64) -> Self {
        self.source_trust = trust;
        self.confidence = confidence;
        self
    }

    /// Sets an explicit valid-from timestamp distinct from transaction time.
    #[must_use]
    pub const fn with_valid_from(mut self, valid_from: Timestamp) -> Self {
        self.valid_from = valid_from;
        self
    }

    /// Sets initial lifecycle status.
    #[must_use]
    pub const fn with_status(mut self, status: NodeStatus) -> Self {
        self.status = status;
        self
    }

    /// Attaches a structured [`ClaimKey`] for AGM belief revision.
    #[must_use]
    pub fn with_claim(mut self, claim: ClaimKey) -> Self {
        self.claim_key = Some(claim);
        self
    }

    /// Attaches ordered workflow steps.
    #[must_use]
    pub fn with_workflow_steps<I, S>(mut self, steps: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.workflow_steps = steps.into_iter().map(Into::into).collect();
        self
    }

    /// Attaches a precomputed dense embedding vector.
    #[must_use]
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Attaches a grounded source file/line citation (e.g., `"src/lib.rs:12"`).
    #[must_use]
    pub fn with_source_loc(mut self, loc: impl Into<String>) -> Self {
        self.source_loc = Some(loc.into());
        self
    }

    /// Attaches a structural branch complexity score (used on synced code modules).
    #[must_use]
    pub const fn with_complexity(mut self, complexity: u32) -> Self {
        self.complexity = complexity;
        self
    }

    /// Isolates this node to a specific project identifier (preventing cross-project contamination).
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

    /// Attaches an external `OKF` `resource:` URI (e.g. `bigquery://proj/dataset/table`).
    #[must_use]
    pub fn with_resource_uri(mut self, uri: impl Into<String>) -> Self {
        let u = uri.into().trim().to_string();
        self.resource_uri = if u.is_empty() { None } else { Some(u) };
        self
    }

    /// Attaches an explicit `OKF` `type:` discriminator (e.g. `Metric`, `Concept`, `Policy`, `Table`).
    #[must_use]
    pub fn with_okf_type(mut self, okf_type: impl Into<String>) -> Self {
        let t = okf_type.into().trim().to_string();
        self.okf_type = if t.is_empty() { None } else { Some(t) };
        self
    }

    /// Attaches forward-compatible custom YAML frontmatter key/value pairs (`OKF` extensibility).
    #[must_use]
    pub fn with_extra_frontmatter(mut self, extra: BTreeMap<String, String>) -> Self {
        self.extra_frontmatter = extra;
        self
    }

    /// Attaches an explicit multi-agent [`AccessPolicy`] (`MemCube` RBAC).
    #[must_use]
    pub fn with_access(mut self, access: AccessPolicy) -> Self {
        self.access = access;
        self
    }

    /// Restricts this node to a single owning agent (`AccessVisibility::Private`).
    #[must_use]
    pub fn with_private_owner(mut self, owner: impl Into<String>) -> Self {
        self.access = AccessPolicy::private(owner);
        self
    }

    /// Shares this node strictly between `owner` and `allowed_agents` (`AccessVisibility::Shared`).
    #[must_use]
    pub fn with_shared_access<I, S>(mut self, owner: impl Into<String>, allowed_agents: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.access = AccessPolicy::shared(owner, allowed_agents);
        self
    }

    /// Sets a Time-To-Live expiration timestamp (`MemLifecycle` auto-expiry).
    #[must_use]
    pub const fn with_ttl(mut self, expires_at: Timestamp) -> Self {
        self.expires_at = Some(expires_at);
        self
    }
}

/// Deterministic fast token estimator (~4 chars per token / whitespace-aware).
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    let words = text.split_whitespace().count();
    let chars_est = text.len().div_ceil(4);
    ((words * 13) / 10).max(chars_est).max(1)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

/// Deterministic zero-dependency Beta(a, b) sampler using Marsaglia-Tsang Gamma approximation.
fn sample_beta_approx(alpha: f64, beta: f64, seed: u64) -> f64 {
    let mut rng = SplitMix64::new(seed.max(1));
    let x = sample_gamma(alpha.max(0.1), &mut rng);
    let y = sample_gamma(beta.max(0.1), &mut rng);
    if x + y <= f64::EPSILON {
        0.5
    } else {
        (x / (x + y)).clamp(0.0, 1.0)
    }
}

fn sample_gamma(shape: f64, rng: &mut SplitMix64) -> f64 {
    if shape < 1.0 {
        let uniform = rng.next_f64().clamp(1e-9, 1.0 - 1e-9);
        return sample_gamma(shape + 1.0, rng) * uniform.powf(1.0 / shape);
    }
    let scale_d = shape - 1.0 / 3.0;
    let coeff_c = 1.0 / (9.0 * scale_d).sqrt();
    for _ in 0..64 {
        let normal = rng.next_normal();
        let cube = (1.0 + coeff_c * normal).powi(3);
        if cube <= 0.0 {
            continue;
        }
        let uniform = rng.next_f64().clamp(1e-9, 1.0 - 1e-9);
        if uniform < 1.0 - 0.0331 * normal.powi(4) {
            return scale_d * cube;
        }
        if uniform.ln() < 0.5 * normal * normal + scale_d * (1.0 - cube + cube.ln()) {
            return scale_d * cube;
        }
    }
    shape
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discounted_bandit_adapts_quickly_after_regime_shift() {
        let mut bandit = BanditStats::new(0.82);
        for _ in 0..20 {
            bandit.observe(1.0, 0.9, &["deploy".to_string()]);
        }
        let before = bandit.posterior_mean(&["deploy".to_string()]);
        assert!(before > 0.90, "expected high reliability, got {before:.3}");

        // Regime shift: skill breaks!
        for _ in 0..5 {
            bandit.observe(0.0, 0.3, &["deploy".to_string()]);
        }
        let after = bandit.posterior_mean(&["deploy".to_string()]);
        assert!(
            after < 0.45,
            "discounted bandit should drop fast, got {after:.3}"
        );
    }

    #[test]
    fn actr_recency_and_frequency_increase_activation() {
        let mut frequent = ActrTrace::new(Timestamp(10));
        frequent.record_access(Timestamp(50));
        frequent.record_access(Timestamp(95));

        let stale = ActrTrace::new(Timestamp(10));
        assert!(
            frequent.base_level_activation(Timestamp(100))
                > stale.base_level_activation(Timestamp(100))
        );
    }
}
