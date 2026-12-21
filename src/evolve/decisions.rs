//! First-Class Agent **Decision Intelligence & Precedent Memory** (`semantica-agi/semantica`-inspired,
//! 100% pure-`std` safe Rust, zero external crates).
//!
//! Records high-stakes agent choices as first-class auditable objects with:
//! - Structured context, chosen action, rejected alternatives, rules evaluated, and cited evidence `NodeId`s.
//! - Deterministic RFC 8785 JCS + FIPS 180-4 SHA-256 provenance digest (`prov_digest_sha256`).
//! - Explicit upstream/downstream causal links (`add_causal_link`) and multi-hop causal tracing
//!   annotated with exact **Allen Interval Algebra** temporal relations (`Before`/`Meets`/`During`/`Overlaps`).
//! - Deterministic precedent lookup (`find_similar_decisions`) surfacing both successful reusable
//!   precedents AND failed/reversed past decisions as explicit warnings before repeating mistakes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::io::crypto_log::{hash_to_hex, jcs_canonicalize, sha256};
use crate::io::json::JsonValue;
use crate::model::{AllenRelation, BiTemporal, NodeId, Timestamp};
use crate::retrieval::tokenizer::{char_trigram_weights, tokenize};

/// Observed lifecycle outcome of a recorded agent decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecisionOutcome {
    /// Decision recorded; outcome not yet observed.
    Pending,
    /// Decision succeeded cleanly with no incidents/regressions.
    Succeeded,
    /// Decision led to failure, regression, or incident (surfaces as high-priority anti-precedent warning!).
    Failed,
    /// Decision was rolled back or explicitly superseded by a later choice.
    Reversed,
}

impl DecisionOutcome {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Reversed => "reversed",
        }
    }

    /// Parses a decision outcome string.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "succeeded" | "success" | "ok" | "approved" => Self::Succeeded,
            "failed" | "failure" | "incident" | "rejected" => Self::Failed,
            "reversed" | "rolled_back" | "superseded" => Self::Reversed,
            _ => Self::Pending,
        }
    }
}

/// Builder input for recording a new [`DecisionRecord`].
#[derive(Debug, Clone)]
pub struct DecisionDraft {
    /// Decision category (e.g., `"architecture"`, `"security"`, `"deployment"`, `"migration"`).
    pub category: String,
    /// Short descriptive title of the decision.
    pub title: String,
    /// Situational context / problem statement when the choice was made.
    pub context: String,
    /// Action or option chosen by the agent/operator.
    pub chosen_action: String,
    /// Concrete alternative options considered and rejected.
    pub rejected_alternatives: Vec<String>,
    /// Grounded explanation of why `chosen_action` was selected.
    pub rationale: String,
    /// Hypergraph evidence nodes consulted for this decision.
    pub evidence_nodes: Vec<NodeId>,
    /// Policy/contract/Datalog rules evaluated (e.g. `["DOX:no-unsafe", "SHACL:verified"]`).
    pub rules_evaluated: Vec<String>,
    /// Initial outcome (default `Pending`).
    pub outcome: DecisionOutcome,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Optional deciding agent or actor ID.
    pub agent_id: Option<String>,
    /// Optional project scope.
    pub project_scope: Option<String>,
    /// Optional closed validity window end (e.g., incident/rollout duration).
    pub valid_to: Option<Timestamp>,
}

impl DecisionDraft {
    /// Creates a minimal [`DecisionDraft`].
    #[must_use]
    pub fn new(
        category: impl Into<String>,
        title: impl Into<String>,
        context: impl Into<String>,
        chosen_action: impl Into<String>,
        rationale: impl Into<String>,
    ) -> Self {
        Self {
            category: category.into(),
            title: title.into(),
            context: context.into(),
            chosen_action: chosen_action.into(),
            rejected_alternatives: Vec::new(),
            rationale: rationale.into(),
            evidence_nodes: Vec::new(),
            rules_evaluated: Vec::new(),
            outcome: DecisionOutcome::Pending,
            confidence: 0.85,
            agent_id: None,
            project_scope: None,
            valid_to: None,
        }
    }

    /// Attaches rejected alternatives.
    #[must_use]
    pub fn with_rejected<I, S>(mut self, alts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.rejected_alternatives = alts.into_iter().map(Into::into).collect();
        self
    }

    /// Attaches evidence node IDs consulted during decision-making.
    #[must_use]
    pub fn with_evidence(mut self, nodes: Vec<NodeId>) -> Self {
        self.evidence_nodes = nodes;
        self
    }

    /// Attaches evaluated policy/rule labels.
    #[must_use]
    pub fn with_rules<I, S>(mut self, rules: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.rules_evaluated = rules.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the observed decision outcome.
    #[must_use]
    pub const fn with_outcome(mut self, outcome: DecisionOutcome) -> Self {
        self.outcome = outcome;
        self
    }

    /// Sets optional project scope.
    #[must_use]
    pub fn with_project_scope(mut self, scope: impl Into<String>) -> Self {
        self.project_scope = Some(scope.into());
        self
    }

    /// Sets optional validity end timestamp (for Allen interval sequencing).
    #[must_use]
    pub const fn with_valid_to(mut self, end: Timestamp) -> Self {
        self.valid_to = Some(end);
        self
    }
}

/// First-class persisted auditable agent decision node with W3C `PROV-O` SHA-256 digest.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRecord {
    /// Deterministic decision identifier (`dec_<12-hex>`).
    pub decision_id: String,
    /// Domain category.
    pub category: String,
    /// Short title.
    pub title: String,
    /// Situational context.
    pub context: String,
    /// Chosen action.
    pub chosen_action: String,
    /// Alternatives explicitly rejected.
    pub rejected_alternatives: Vec<String>,
    /// Grounded rationale.
    pub rationale: String,
    /// Evidence node IDs consulted.
    pub evidence_nodes: Vec<NodeId>,
    /// Rules / policies evaluated.
    pub rules_evaluated: Vec<String>,
    /// Upstream causal decision IDs (`cause -> self`).
    pub causal_parents: Vec<String>,
    /// Downstream causal decision IDs (`self -> effect`).
    pub causal_effects: Vec<String>,
    /// Observed outcome.
    pub outcome: DecisionOutcome,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Optional actor/agent ID.
    pub agent_id: Option<String>,
    /// Optional project scope.
    pub project_scope: Option<String>,
    /// Bi-temporal validity & recording timestamps.
    pub temporal: BiTemporal,
    /// Deterministic RFC 8785 JCS + FIPS 180-4 SHA-256 provenance digest.
    pub prov_digest_sha256: String,
}

impl DecisionRecord {
    /// Computes the canonical RFC 8785 JCS + SHA-256 provenance digest over core decision fields.
    #[must_use]
    pub fn compute_prov_digest(&self) -> String {
        let obj = JsonValue::object(vec![
            ("decision_id", JsonValue::String(self.decision_id.clone())),
            ("category", JsonValue::String(self.category.clone())),
            ("title", JsonValue::String(self.title.clone())),
            ("context", JsonValue::String(self.context.clone())),
            (
                "chosen_action",
                JsonValue::String(self.chosen_action.clone()),
            ),
            (
                "rejected_alternatives",
                JsonValue::Array(
                    self.rejected_alternatives
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            ("rationale", JsonValue::String(self.rationale.clone())),
            (
                "evidence_nodes",
                JsonValue::Array(
                    self.evidence_nodes
                        .iter()
                        .map(|n| JsonValue::Number(n.raw() as f64))
                        .collect(),
                ),
            ),
            (
                "rules_evaluated",
                JsonValue::Array(
                    self.rules_evaluated
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "valid_from",
                JsonValue::Number(self.temporal.valid_from.raw() as f64),
            ),
        ]);
        let canon = jcs_canonicalize(&obj);
        hash_to_hex(&sha256(canon.as_bytes()))
    }

    /// Verifies that core decision fields match the stored SHA-256 provenance digest.
    #[must_use]
    pub fn verify_provenance(&self) -> bool {
        self.compute_prov_digest() == self.prov_digest_sha256
    }

    /// Serializes this [`DecisionRecord`] to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut fields = vec![
            ("decision_id", JsonValue::String(self.decision_id.clone())),
            ("category", JsonValue::String(self.category.clone())),
            ("title", JsonValue::String(self.title.clone())),
            ("context", JsonValue::String(self.context.clone())),
            (
                "chosen_action",
                JsonValue::String(self.chosen_action.clone()),
            ),
            (
                "rejected_alternatives",
                JsonValue::Array(
                    self.rejected_alternatives
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            ("rationale", JsonValue::String(self.rationale.clone())),
            (
                "evidence_nodes",
                JsonValue::Array(
                    self.evidence_nodes
                        .iter()
                        .map(|n| JsonValue::Number(n.raw() as f64))
                        .collect(),
                ),
            ),
            (
                "rules_evaluated",
                JsonValue::Array(
                    self.rules_evaluated
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "causal_parents",
                JsonValue::Array(
                    self.causal_parents
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "causal_effects",
                JsonValue::Array(
                    self.causal_effects
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "outcome",
                JsonValue::String(self.outcome.as_str().to_string()),
            ),
            ("confidence", JsonValue::Number(self.confidence)),
            (
                "valid_from",
                JsonValue::Number(self.temporal.valid_from.raw() as f64),
            ),
            (
                "tx_from",
                JsonValue::Number(self.temporal.tx_from.raw() as f64),
            ),
            (
                "prov_digest_sha256",
                JsonValue::String(self.prov_digest_sha256.clone()),
            ),
        ];
        if let Some(vt) = self.temporal.valid_to {
            fields.push(("valid_to", JsonValue::Number(vt.raw() as f64)));
        }
        if let Some(tt) = self.temporal.tx_to {
            fields.push(("tx_to", JsonValue::Number(tt.raw() as f64)));
        }
        if let Some(ref a) = self.agent_id {
            fields.push(("agent_id", JsonValue::String(a.clone())));
        }
        if let Some(ref ps) = self.project_scope {
            fields.push(("project_scope", JsonValue::String(ps.clone())));
        }
        JsonValue::object(fields)
    }

    /// Restores a [`DecisionRecord`] from JSON.
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let str_arr = |k: &str| -> Vec<String> {
            v.field(k)
                .and_then(JsonValue::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(ToString::to_string))
                        .collect()
                })
        };
        let evidence_nodes = v
            .field("evidence_nodes")
            .and_then(JsonValue::as_array)
            .map_or_default(|arr| arr.iter().filter_map(|x| x.as_u64().map(NodeId)).collect());
        let valid_from = Timestamp(
            v.field("valid_from")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        );
        let tx_from = Timestamp(v.field("tx_from").and_then(JsonValue::as_u64).unwrap_or(0));
        let mut temporal = BiTemporal::new(valid_from, tx_from);
        temporal.valid_to = v
            .field("valid_to")
            .and_then(JsonValue::as_u64)
            .map(Timestamp);
        temporal.tx_to = v.field("tx_to").and_then(JsonValue::as_u64).map(Timestamp);

        Some(Self {
            decision_id: v.field("decision_id")?.as_str()?.to_string(),
            category: v.field("category")?.as_str()?.to_string(),
            title: v.field("title")?.as_str()?.to_string(),
            context: v.field("context")?.as_str()?.to_string(),
            chosen_action: v.field("chosen_action")?.as_str()?.to_string(),
            rejected_alternatives: str_arr("rejected_alternatives"),
            rationale: v
                .field("rationale")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            evidence_nodes,
            rules_evaluated: str_arr("rules_evaluated"),
            causal_parents: str_arr("causal_parents"),
            causal_effects: str_arr("causal_effects"),
            outcome: DecisionOutcome::parse_str(
                v.field("outcome")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("pending"),
            ),
            confidence: v
                .field("confidence")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.85),
            agent_id: v
                .field("agent_id")
                .and_then(JsonValue::as_str)
                .map(ToString::to_string),
            project_scope: v
                .field("project_scope")
                .and_then(JsonValue::as_str)
                .map(ToString::to_string),
            temporal,
            prov_digest_sha256: v
                .field("prov_digest_sha256")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
        })
    }
}

/// Ranked historical decision precedent returned by [`DecisionRegistry::find_similar_decisions`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrecedentHit {
    /// Matching decision record ID.
    pub decision_id: String,
    /// Title of the historical decision.
    pub title: String,
    /// Category.
    pub category: String,
    /// Action taken in the precedent.
    pub chosen_action: String,
    /// Alternatives rejected in the precedent.
    pub rejected_alternatives: Vec<String>,
    /// Observed outcome.
    pub outcome: DecisionOutcome,
    /// Similarity score in `[0.0, 1.0]`.
    pub similarity: f64,
    /// `true` when the historical precedent FAILED or was REVERSED (advisory warning).
    pub is_cautionary_warning: bool,
    /// Concise guidance line for prompt injection.
    pub guidance: String,
}

/// One hop in a causal decision chain annotated with its exact [`AllenRelation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalDecisionHop {
    /// Related decision ID.
    pub decision_id: String,
    /// Title.
    pub title: String,
    /// Graph hop distance from anchor (`1..=max_depth`).
    pub depth: usize,
    /// Observed outcome.
    pub outcome: DecisionOutcome,
    /// Exact Allen interval relation between this hop and the anchor decision.
    pub allen_to_anchor: AllenRelation,
}

/// Upstream & downstream causal trace for a recorded decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionCausalTrace {
    /// Anchor decision ID.
    pub anchor_id: String,
    /// Upstream causal decisions (`cause -> anchor`).
    pub upstream_causes: Vec<CausalDecisionHop>,
    /// Downstream causal effects (`anchor -> effect`).
    pub downstream_effects: Vec<CausalDecisionHop>,
    /// Rendered Markdown summary.
    pub rendered: String,
}

/// Persisted deterministic registry of first-class agent decisions & causal precedent chains.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecisionRegistry {
    /// Decisions indexed by deterministic `decision_id`.
    pub decisions: BTreeMap<String, DecisionRecord>,
    /// Monotonic counter ensuring unique IDs even within the same timestamp.
    pub next_seq: u64,
}

impl DecisionRegistry {
    /// Creates an empty [`DecisionRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no decisions have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
    }

    /// Number of recorded decisions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.decisions.len()
    }

    /// Records a new auditable [`DecisionRecord`] with deterministic SHA-256 provenance digest.
    pub fn record_decision(&mut self, draft: DecisionDraft, now: Timestamp) -> DecisionRecord {
        self.next_seq = self.next_seq.saturating_add(1);
        let seed = format!(
            "dec:{}:{}:{}:{}",
            self.next_seq,
            draft.category,
            draft.title,
            now.raw()
        );
        let decision_id = format!("dec_{}", &hash_to_hex(&sha256(seed.as_bytes()))[..12]);
        let mut temporal = BiTemporal::at(now);
        if let Some(end) = draft.valid_to {
            temporal.close_valid(end);
        }
        let mut rec = DecisionRecord {
            decision_id: decision_id.clone(),
            category: draft.category,
            title: draft.title,
            context: draft.context,
            chosen_action: draft.chosen_action,
            rejected_alternatives: draft.rejected_alternatives,
            rationale: draft.rationale,
            evidence_nodes: draft.evidence_nodes,
            rules_evaluated: draft.rules_evaluated,
            causal_parents: Vec::new(),
            causal_effects: Vec::new(),
            outcome: draft.outcome,
            confidence: draft.confidence.clamp(0.05, 1.0),
            agent_id: draft.agent_id,
            project_scope: draft.project_scope,
            temporal,
            prov_digest_sha256: String::new(),
        };
        rec.prov_digest_sha256 = rec.compute_prov_digest();
        self.decisions.insert(decision_id, rec.clone());
        rec
    }

    /// Looks up a decision by ID.
    #[must_use]
    pub fn get(&self, decision_id: &str) -> Option<&DecisionRecord> {
        self.decisions.get(decision_id)
    }

    /// Updates the observed outcome of an existing decision (e.g., `Pending -> Succeeded | Failed`).
    pub fn update_outcome(&mut self, decision_id: &str, outcome: DecisionOutcome) -> bool {
        if let Some(rec) = self.decisions.get_mut(decision_id) {
            rec.outcome = outcome;
            true
        } else {
            false
        }
    }

    /// Links `cause_id -> effect_id` explicitly in the causal decision graph (idempotent, cycle-safe).
    pub fn add_causal_link(&mut self, cause_id: &str, effect_id: &str) -> bool {
        if cause_id == effect_id
            || !self.decisions.contains_key(cause_id)
            || !self.decisions.contains_key(effect_id)
        {
            return false;
        }
        if let Some(c) = self.decisions.get_mut(cause_id)
            && !c.causal_effects.iter().any(|x| x == effect_id)
        {
            c.causal_effects.push(effect_id.to_string());
        }
        if let Some(e) = self.decisions.get_mut(effect_id)
            && !e.causal_parents.iter().any(|x| x == cause_id)
        {
            e.causal_parents.push(cause_id.to_string());
        }
        true
    }

    /// Searches historical decision precedents using token Jaccard + character-trigram cosine
    /// similarity, surfacing both reusable succeeded precedents and cautionary failed decisions.
    #[must_use]
    pub fn find_similar_decisions(
        &self,
        query: &str,
        category: Option<&str>,
        project_scope: Option<&str>,
        top_k: usize,
    ) -> Vec<PrecedentHit> {
        let q_toks: BTreeSet<String> = tokenize(query).into_iter().collect();
        let q_tri = char_trigram_weights(query);
        if q_toks.is_empty() && q_tri.is_empty() {
            return Vec::new();
        }
        let mut hits = Vec::new();
        for rec in self.decisions.values() {
            if let Some(cat) = category
                && !cat.is_empty()
                && !rec.category.eq_ignore_ascii_case(cat)
            {
                continue;
            }
            if let Some(ps) = project_scope
                && !ps.is_empty()
                && rec.project_scope.as_deref().is_some_and(|s| s != ps)
            {
                continue;
            }
            let blob = format!(
                "{} {} {} {} {} {}",
                rec.category,
                rec.title,
                rec.context,
                rec.chosen_action,
                rec.rationale,
                rec.rules_evaluated.join(" ")
            );
            let d_toks: BTreeSet<String> = tokenize(&blob).into_iter().collect();
            let inter = q_toks.intersection(&d_toks).count() as f64;
            let union = q_toks.union(&d_toks).count().max(1) as f64;
            let recall = inter / q_toks.len().max(1) as f64;
            let jaccard = inter / union;

            let d_tri = char_trigram_weights(&blob);
            let tri_dot: f64 = q_tri
                .iter()
                .filter_map(|(k, &qw)| d_tri.get(k).map(|&dw| qw * dw))
                .sum();

            let sim = (0.50 * recall + 0.25 * jaccard + 0.25 * tri_dot.min(1.0)).clamp(0.0, 1.0);
            if sim < 0.08 {
                continue;
            }
            let is_caution = matches!(
                rec.outcome,
                DecisionOutcome::Failed | DecisionOutcome::Reversed
            );
            let guidance = if is_caution {
                format!(
                    "[CAUTION - {}] `{}` tried `{}` -> {}. Rationale: {}",
                    rec.outcome.as_str().to_uppercase(),
                    rec.title,
                    rec.chosen_action,
                    rec.outcome.as_str(),
                    rec.rationale
                )
            } else {
                format!(
                    "[PRECEDENT - {}] `{}` chose `{}` (rejected: {:?}). Rationale: {}",
                    rec.outcome.as_str().to_uppercase(),
                    rec.title,
                    rec.chosen_action,
                    rec.rejected_alternatives,
                    rec.rationale
                )
            };
            hits.push(PrecedentHit {
                decision_id: rec.decision_id.clone(),
                title: rec.title.clone(),
                category: rec.category.clone(),
                chosen_action: rec.chosen_action.clone(),
                rejected_alternatives: rec.rejected_alternatives.clone(),
                outcome: rec.outcome,
                similarity: sim,
                is_cautionary_warning: is_caution,
                guidance,
            });
        }
        hits.sort_by(|a, b| {
            b.similarity
                .total_cmp(&a.similarity)
                .then_with(|| a.decision_id.cmp(&b.decision_id))
        });
        hits.truncate(top_k.max(1));
        hits
    }

    /// Traces upstream causes and downstream effects of `anchor_id` up to `max_depth` hops,
    /// annotating every hop with its exact **Allen Interval Algebra** relation to `anchor_id`.
    #[must_use]
    pub fn trace_decision_causality(
        &self,
        anchor_id: &str,
        max_depth: usize,
    ) -> Option<DecisionCausalTrace> {
        let anchor = self.decisions.get(anchor_id)?;
        let anchor_t = anchor.temporal;

        let walk = |upstream: bool| -> Vec<CausalDecisionHop> {
            let mut visited = BTreeSet::new();
            visited.insert(anchor_id.to_string());
            let mut q = VecDeque::new();
            q.push_back((anchor_id.to_string(), 0_usize));
            let mut out = Vec::new();
            while let Some((cur, d)) = q.pop_front() {
                if d >= max_depth {
                    continue;
                }
                let Some(rec) = self.decisions.get(&cur) else {
                    continue;
                };
                let nexts = if upstream {
                    &rec.causal_parents
                } else {
                    &rec.causal_effects
                };
                for nid in nexts {
                    if visited.insert(nid.clone())
                        && let Some(nb) = self.decisions.get(nid)
                    {
                        out.push(CausalDecisionHop {
                            decision_id: nb.decision_id.clone(),
                            title: nb.title.clone(),
                            depth: d + 1,
                            outcome: nb.outcome,
                            allen_to_anchor: nb.temporal.allen_relation(&anchor_t),
                        });
                        q.push_back((nid.clone(), d + 1));
                    }
                }
            }
            out
        };

        let upstream_causes = walk(true);
        let downstream_effects = walk(false);
        let mut rendered = format!(
            "# Decision Causal Trace: `{}` ({})\n- **Chosen:** {}\n- **Outcome:** {}\n",
            anchor.decision_id,
            anchor.title,
            anchor.chosen_action,
            anchor.outcome.as_str()
        );
        if !upstream_causes.is_empty() {
            rendered.push_str("\n## Upstream Causes\n");
            for h in &upstream_causes {
                let _ = writeln!(
                    rendered,
                    "- [hop {} | allen={}] `{}` {} ({})",
                    h.depth,
                    h.allen_to_anchor.as_str(),
                    h.decision_id,
                    h.title,
                    h.outcome.as_str()
                );
            }
        }
        if !downstream_effects.is_empty() {
            rendered.push_str("\n## Downstream Effects\n");
            for h in &downstream_effects {
                let _ = writeln!(
                    rendered,
                    "- [hop {} | allen={}] `{}` {} ({})",
                    h.depth,
                    h.allen_to_anchor.as_str(),
                    h.decision_id,
                    h.title,
                    h.outcome.as_str()
                );
            }
        }
        Some(DecisionCausalTrace {
            anchor_id: anchor_id.to_string(),
            upstream_causes,
            downstream_effects,
            rendered,
        })
    }

    /// Queries all other recorded decisions whose real-world valid interval satisfies any of
    /// `allowed` **Allen Interval Algebra** relations relative to `anchor_id`.
    #[must_use]
    pub fn query_by_allen(
        &self,
        anchor_id: &str,
        allowed: &[AllenRelation],
    ) -> Vec<(&DecisionRecord, AllenRelation)> {
        let Some(anchor) = self.decisions.get(anchor_id) else {
            return Vec::new();
        };
        self.decisions
            .values()
            .filter(|d| d.decision_id != anchor_id)
            .filter_map(|d| {
                let rel = d.temporal.allen_relation(&anchor.temporal);
                allowed.contains(&rel).then_some((d, rel))
            })
            .collect()
    }

    /// Serializes the entire [`DecisionRegistry`] to JSON (Schema `v14`).
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let arr: Vec<JsonValue> = self
            .decisions
            .values()
            .map(DecisionRecord::to_json)
            .collect();
        JsonValue::object(vec![
            ("next_seq", JsonValue::Number(self.next_seq as f64)),
            ("decisions", JsonValue::Array(arr)),
        ])
    }

    /// Restores a [`DecisionRegistry`] from JSON.
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Self {
        let next_seq = v.field("next_seq").and_then(JsonValue::as_u64).unwrap_or(0);
        let mut decisions = BTreeMap::new();
        if let Some(arr) = v.field("decisions").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(rec) = DecisionRecord::from_json(item) {
                    decisions.insert(rec.decision_id.clone(), rec);
                }
            }
        }
        let next_seq = next_seq.max(decisions.len() as u64);
        Self {
            decisions,
            next_seq,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allen_13_relations_and_decision_precedents_causal_trace_work_exact() {
        // Verify all 13 canonical Allen Interval Algebra relations + exact inverse symmetry!
        let cases: [(u64, u64, u64, u64, AllenRelation); 13] = [
            (10, 20, 30, 40, AllenRelation::Before),
            (30, 40, 10, 20, AllenRelation::After),
            (10, 20, 20, 40, AllenRelation::Meets),
            (20, 40, 10, 20, AllenRelation::MetBy),
            (10, 30, 20, 40, AllenRelation::Overlaps),
            (20, 40, 10, 30, AllenRelation::OverlappedBy),
            (10, 20, 10, 40, AllenRelation::Starts),
            (10, 40, 10, 20, AllenRelation::StartedBy),
            (20, 30, 10, 40, AllenRelation::During),
            (10, 40, 20, 30, AllenRelation::Contains),
            (20, 40, 10, 40, AllenRelation::Finishes),
            (10, 40, 20, 40, AllenRelation::FinishedBy),
            (10, 40, 10, 40, AllenRelation::Equals),
        ];
        for (a_s, a_e, b_s, b_e, expected) in cases {
            let mut a = BiTemporal::at(Timestamp(a_s));
            a.close_valid(Timestamp(a_e));
            let mut b = BiTemporal::at(Timestamp(b_s));
            b.close_valid(Timestamp(b_e));
            let got = a.allen_relation(&b);
            assert_eq!(got, expected, "Allen([{a_s},{a_e}), [{b_s},{b_e}))");
            assert_eq!(b.allen_relation(&a), expected.inverse());
        }

        // Decision registry: record failed vs succeeded precedents + causal chain + Allen query!
        let mut reg = DecisionRegistry::new();
        let d_bad = reg.record_decision(
            DecisionDraft::new(
                "migration",
                "Direct Column Drop in Prod",
                "Dropping legacy column users.old_token on live table without dual-write",
                "ALTER TABLE users DROP COLUMN old_token directly",
                "Wanted fast single-step schema cleanup",
            )
            .with_rejected(["Expand-contract dual-write migration"])
            .with_rules(["DB-MIGRATION-01"])
            .with_outcome(DecisionOutcome::Failed)
            .with_valid_to(Timestamp(120)),
            Timestamp(100),
        );
        let d_fix = reg.record_decision(
            DecisionDraft::new(
                "migration",
                "Expand-Contract Column Migration",
                "Zero-downtime removal of legacy column during rolling deploys",
                "Stop reads first, deploy dual-write, drop column in phase 2",
                "Avoids breaking in-flight rolling pods",
            )
            .with_rejected(["Direct ALTER TABLE DROP COLUMN"])
            .with_rules(["DB-MIGRATION-01", "ZERO-DOWNTIME-SLA"])
            .with_outcome(DecisionOutcome::Succeeded)
            .with_valid_to(Timestamp(200)),
            Timestamp(120),
        );
        assert!(d_bad.verify_provenance());
        assert!(d_fix.verify_provenance());
        assert!(reg.add_causal_link(&d_bad.decision_id, &d_fix.decision_id));

        let precs =
            reg.find_similar_decisions("dropping legacy column zero downtime", None, None, 4);
        assert_eq!(precs.len(), 2);
        assert!(
            precs
                .iter()
                .any(|p| p.decision_id == d_bad.decision_id && p.is_cautionary_warning)
        );
        assert!(
            precs
                .iter()
                .any(|p| p.decision_id == d_fix.decision_id && !p.is_cautionary_warning)
        );

        let trace = reg
            .trace_decision_causality(&d_fix.decision_id, 3)
            .expect("trace");
        assert_eq!(trace.upstream_causes.len(), 1);
        assert_eq!(
            trace.upstream_causes[0].allen_to_anchor,
            AllenRelation::Meets
        );

        let allen_hits = reg.query_by_allen(&d_fix.decision_id, &[AllenRelation::Meets]);
        assert_eq!(allen_hits.len(), 1);
        assert_eq!(allen_hits[0].0.decision_id, d_bad.decision_id);

        // Lossless JSON round-trip!
        let restored = DecisionRegistry::from_json(&reg.to_json());
        assert_eq!(restored.len(), 2);
        assert!(
            restored
                .get(&d_fix.decision_id)
                .expect("r")
                .verify_provenance()
        );
    }
}
