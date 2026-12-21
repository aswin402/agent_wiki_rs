//! Dynamic Runtime **`RetrievalCriteria`** Re-Scorer, Soft Cross-Project Scoping,
//! **`CustomCategory`** Domain Taxonomies, and **Schema-Driven Structured JSON Export**
//! (`mem0ai/mem0` & `rendro/sediment`-inspired, 100% pure-`std` safe Rust, 0 external crates).

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::{Node, NodeKind, NodeStatus, Timestamp};
use crate::retrieval::filter::MetadataFilter;

/// Cross-project retrieval scoping policy (`rendro/sediment`-inspired).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ProjectScopeMode {
    /// Strict binary isolation: nodes scoped to another project are completely excluded (default, 0% leakage).
    #[default]
    HardIsolate,
    /// Soft scoping: active-project nodes receive `1.0x`, while foreign-project nodes incur the
    /// given similarity multiplier (e.g. `0.65`) — still strictly enforcing RBAC ACLs and `Private` visibility!
    SoftPenalty(f64),
}

/// One dynamic scoring criterion evaluated per candidate node at query time.
#[derive(Debug, Clone)]
pub enum CriterionKind {
    /// Boost fresher memories (exponential half-life decay in logical seconds).
    Recency {
        /// Half-life duration in logical seconds (e.g. `2_592_000` for 30 days).
        half_life_secs: u64,
    },
    /// Boost nodes with higher Subjective Logic projected trust probability.
    Trust,
    /// Boost procedural skills/workflows with stronger empirical bandit mean.
    Bandit,
    /// Boost nodes matching an arbitrary composable [`MetadataFilter`].
    FilterMatch(MetadataFilter),
    /// Boost nodes assigned to a specific `custom_category`.
    CustomCategory(String),
}

/// Named weighted scoring criterion inside [`RetrievalCriteria`].
#[derive(Debug, Clone)]
pub struct RetrievalCriterion {
    /// Short human-readable label (e.g. `"freshness"`, `"security_priority"`).
    pub name: String,
    /// Non-negative weight controlling relative contribution of this criterion.
    pub weight: f64,
    /// Deterministic node scoring rule.
    pub kind: CriterionKind,
}

/// Runtime per-query weighted re-scoring criteria (`mem0` criteria-based retrieval).
#[derive(Debug, Clone, Default)]
pub struct RetrievalCriteria {
    /// Ordered scoring criteria applied on top of base cognitive-spectral scores.
    pub criteria: Vec<RetrievalCriterion>,
    /// Blend strength `alpha` in `[0.0, 1.0]` (`final = base * (1 - alpha + alpha * (0.5 + crit_score))`, default `0.45`).
    pub blend_alpha: f64,
}

impl RetrievalCriteria {
    /// Creates a criteria set with default blend strength (`0.45`).
    #[must_use]
    pub fn new(criteria: Vec<RetrievalCriterion>) -> Self {
        Self {
            criteria,
            blend_alpha: 0.45,
        }
    }

    /// Returns `true` when no criteria are configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.criteria.is_empty()
    }

    /// Parses a concise CLI criteria expression, e.g.:
    /// `"recency:0.4,trust:0.3,filter(tag==security):0.3"` or `"category(incident):0.6,trust:0.4"`.
    pub fn parse_expr(raw: &str) -> Result<Self> {
        let mut criteria = Vec::new();
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (lhs, w_raw) = trimmed.rsplit_once(':').unwrap_or((trimmed, "1.0"));
            let weight = w_raw.trim().parse::<f64>().unwrap_or(1.0).clamp(0.0, 10.0);
            let spec = lhs.trim();
            let low = spec.to_ascii_lowercase();
            let (name, kind) = if low == "recency" {
                (
                    "recency".to_string(),
                    CriterionKind::Recency {
                        half_life_secs: 2_592_000,
                    },
                )
            } else if low == "trust" {
                ("trust".to_string(), CriterionKind::Trust)
            } else if low == "bandit" {
                ("bandit".to_string(), CriterionKind::Bandit)
            } else if let Some(inner) = spec
                .strip_prefix("filter(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let flt = MetadataFilter::parse_expr(inner)?;
                (format!("filter:{inner}"), CriterionKind::FilterMatch(flt))
            } else if let Some(inner) = spec
                .strip_prefix("category(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let cat = inner.trim().to_ascii_lowercase();
                (
                    format!("category:{cat}"),
                    CriterionKind::CustomCategory(cat),
                )
            } else {
                return Err(WikiError::InvalidInput(format!(
                    "unknown retrieval criterion `{spec}` (expected recency|trust|bandit|filter(...)|category(...))"
                )));
            };
            criteria.push(RetrievalCriterion { name, weight, kind });
        }
        Ok(Self::new(criteria))
    }

    /// Evaluates normalized weighted criteria score in `[0.0, 1.0]` for `node` at `now`.
    #[must_use]
    pub fn evaluate(&self, node: &Node, now: Timestamp) -> f64 {
        let total_w: f64 = self.criteria.iter().map(|c| c.weight.max(0.0)).sum();
        if total_w <= 1e-9 {
            return 0.5;
        }
        let mut acc = 0.0_f64;
        for crit in &self.criteria {
            let w = crit.weight.max(0.0);
            if w <= 0.0 {
                continue;
            }
            let s = match &crit.kind {
                CriterionKind::Recency { half_life_secs } => {
                    let age = now.raw().saturating_sub(node.temporal.tx_from.raw()) as f64;
                    let hl = (*half_life_secs).max(1) as f64;
                    0.5_f64.powf(age / hl)
                }
                CriterionKind::Trust => node.opinion.projected_probability().clamp(0.0, 1.0),
                CriterionKind::Bandit => node.bandit.posterior_mean(&[]).clamp(0.0, 1.0),
                CriterionKind::FilterMatch(flt) => {
                    if flt.matches(node) {
                        1.0
                    } else {
                        0.0
                    }
                }
                CriterionKind::CustomCategory(cat) => {
                    if node
                        .custom_category
                        .as_deref()
                        .is_some_and(|c| c.eq_ignore_ascii_case(cat))
                        || node.tags.iter().any(|t| t.eq_ignore_ascii_case(cat))
                    {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            acc += w * s;
        }
        (acc / total_w).clamp(0.0, 1.0)
    }

    /// Computes a deterministic 64-bit fingerprint so `SemanticQueryCache` isolates distinct criteria.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&self.blend_alpha.to_bits().to_le_bytes());
        for c in &self.criteria {
            mix(c.name.as_bytes());
            mix(&c.weight.to_bits().to_le_bytes());
            match &c.kind {
                CriterionKind::Recency { half_life_secs } => {
                    mix(b"rec");
                    mix(&half_life_secs.to_le_bytes());
                }
                CriterionKind::Trust => mix(b"trust"),
                CriterionKind::Bandit => mix(b"bandit"),
                CriterionKind::FilterMatch(f) => {
                    mix(b"flt");
                    mix(&f.fingerprint().to_le_bytes());
                }
                CriterionKind::CustomCategory(cat) => {
                    mix(b"cat");
                    mix(cat.as_bytes());
                }
            }
        }
        h
    }
}

/// Custom domain-specific category specification (`mem0` `custom_categories`-inspired).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomCategorySpec {
    /// Canonical lowercase category identifier (e.g. `"incident_postmortem"`).
    pub name: String,
    /// Concise human description of what belongs in this category.
    pub description: String,
    /// Domain indicator keywords used for deterministic zero-LLM auto-classification.
    pub keywords: Vec<String>,
}

/// Persisted registry of domain-specific custom categories stored on [`HypergraphStore`].
#[derive(Debug, Clone, Default)]
pub struct CustomCategoryRegistry {
    /// `category_name -> spec`.
    pub categories: BTreeMap<String, CustomCategorySpec>,
}

impl CustomCategoryRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no custom categories are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.categories.is_empty()
    }

    /// Registers or updates a custom category definition.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        keywords: Vec<String>,
    ) {
        let key = name.into().trim().to_ascii_lowercase();
        if key.is_empty() {
            return;
        }
        let clean_kws: Vec<String> = keywords
            .into_iter()
            .map(|k| k.trim().to_ascii_lowercase())
            .filter(|k| !k.is_empty())
            .collect();
        self.categories.insert(
            key.clone(),
            CustomCategorySpec {
                name: key,
                description: description.into(),
                keywords: clean_kws,
            },
        );
    }

    /// Deterministically classifies text + tags into the strongest matching registered custom category.
    #[must_use]
    pub fn classify(&self, title: &str, body: &str, tags: &[String]) -> Option<String> {
        if self.categories.is_empty() {
            return None;
        }
        let hay = format!("{} {} {}", title, body, tags.join(" ")).to_ascii_lowercase();
        let hay_tokens: BTreeSet<&str> = hay
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|t| t.len() >= 2)
            .collect();

        let mut best: Option<(&str, usize)> = None;
        for (name, spec) in &self.categories {
            let mut hits = usize::from(hay_tokens.contains(name.as_str()));
            for kw in &spec.keywords {
                if kw.contains(' ') {
                    if hay.contains(kw.as_str()) {
                        hits += 2;
                    }
                } else if hay_tokens.contains(kw.as_str()) {
                    hits += 1;
                }
            }
            if hits > 0
                && best.is_none_or(|(bname, bscore)| {
                    hits > bscore || (hits == bscore && name.as_str() < bname)
                })
            {
                best = Some((name.as_str(), hits));
            }
        }
        best.map(|(n, _)| n.to_string())
    }

    /// Serializes this registry losslessly to [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let items: Vec<JsonValue> = self
            .categories
            .values()
            .map(|c| {
                JsonValue::object(vec![
                    ("name", JsonValue::String(c.name.clone())),
                    ("description", JsonValue::String(c.description.clone())),
                    (
                        "keywords",
                        JsonValue::Array(
                            c.keywords.iter().cloned().map(JsonValue::String).collect(),
                        ),
                    ),
                ])
            })
            .collect();
        JsonValue::Array(items)
    }

    /// Restores a [`CustomCategoryRegistry`] from [`JsonValue`].
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Option<Self> {
        let arr = val.as_array()?;
        let mut reg = Self::new();
        for item in arr {
            let name = item.field("name").and_then(JsonValue::as_str)?;
            let desc = item
                .field("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let kws = item
                .field("keywords")
                .and_then(JsonValue::as_array)
                .map_or_default(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                });
            reg.register(name, desc, kws);
        }
        Some(reg)
    }
}

/// Declarative field query inside [`StructuredExportSchema`] (`mem0` schema-based export).
#[derive(Debug, Clone)]
pub struct StructuredExportField {
    /// Output JSON field name (e.g. `"certified_skills"`, `"sql_migrations"`).
    pub field_name: String,
    /// Optional [`NodeKind`] filter.
    pub kind: Option<NodeKind>,
    /// Optional `custom_category` (or `MemoryCategory` / tag) filter.
    pub category: Option<String>,
    /// Optional composable [`MetadataFilter`].
    pub filter: Option<MetadataFilter>,
    /// When `true`, includes only `Signet`-certified non-revoked nodes.
    pub certified_only: bool,
    /// When `true`, includes only `immutable` locked nodes.
    pub immutable_only: bool,
    /// Maximum items returned for this field (default `20`).
    pub limit: usize,
}

/// Declarative structured export schema (`mem0` `export(schema=...)`-inspired).
#[derive(Debug, Clone, Default)]
pub struct StructuredExportSchema {
    /// Schema title / profile identifier.
    pub schema_name: String,
    /// Fields to materialize in the exported JSON document.
    pub fields: Vec<StructuredExportField>,
}

impl StructuredExportSchema {
    /// Parses a JSON export schema specification:
    /// `{"schema_name": "ops_profile", "fields": {"skills": {"kind": "skill", "certified_only": true, "limit": 10}}}`.
    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let schema_name = val
            .field("schema_name")
            .and_then(JsonValue::as_str)
            .unwrap_or("structured_export")
            .to_string();
        let Some(JsonValue::Object(map)) = val.field("fields") else {
            return Err(WikiError::InvalidInput(
                "export schema requires `fields` JSON object".to_string(),
            ));
        };
        let mut fields = Vec::with_capacity(map.len());
        for (fname, spec) in map {
            let kind = spec
                .field("kind")
                .and_then(JsonValue::as_str)
                .map(|k| match k {
                    "raw" => NodeKind::RawSource,
                    "wiki" => NodeKind::WikiPage,
                    "entity" => NodeKind::Entity,
                    "skill" => NodeKind::Skill,
                    "workflow" => NodeKind::Workflow,
                    "episode" => NodeKind::Episode,
                    _ => NodeKind::Fact,
                });
            let category = spec
                .field("category")
                .and_then(JsonValue::as_str)
                .map(|s| s.trim().to_ascii_lowercase());
            let filter = spec.field("filter").and_then(|v| {
                v.as_str().map_or_else(
                    || MetadataFilter::from_json(v).ok(),
                    |s| MetadataFilter::parse_expr(s).ok(),
                )
            });
            let certified_only = spec
                .field("certified_only")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let immutable_only = spec
                .field("immutable_only")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let limit = spec
                .field("limit")
                .and_then(JsonValue::as_u64)
                .unwrap_or(20) as usize;
            fields.push(StructuredExportField {
                field_name: fname.clone(),
                kind,
                category,
                filter,
                certified_only,
                immutable_only,
                limit: limit.max(1),
            });
        }
        Ok(Self {
            schema_name,
            fields,
        })
    }
}

/// Compiles a deterministic typed JSON profile/report matching `schema` while enforcing RBAC ACL,
/// TTL expiration, and `Signet` revocation exclusions!
#[must_use]
pub fn export_structured_json(
    store: &HypergraphStore,
    schema: &StructuredExportSchema,
    agent_id: Option<&str>,
    now: Timestamp,
) -> JsonValue {
    let mut out_fields = BTreeMap::new();
    for f in &schema.fields {
        let mut matched: Vec<&Node> = store
            .nodes()
            .filter(|n| {
                n.status == NodeStatus::Active
                    && !n.is_expired_at(now)
                    && n.access.can_read(agent_id)
                    && !store.governance().is_node_revoked(n.id)
            })
            .filter(|n| f.kind.is_none_or(|k| n.kind == k))
            .filter(|n| !f.immutable_only || n.immutable)
            .filter(|n| {
                !f.certified_only
                    || store
                        .governance()
                        .publication_for_node(n.id)
                        .is_some_and(|e| {
                            e.state == crate::evolve::PublicationState::Certified
                                && !store
                                    .governance()
                                    .is_revoked(&e.logical_id, Some(e.version))
                        })
            })
            .filter(|n| {
                f.category.as_deref().is_none_or(|cat| {
                    n.custom_category
                        .as_deref()
                        .is_some_and(|c| c.eq_ignore_ascii_case(cat))
                        || n.memory_category
                            .is_some_and(|mc| mc.as_str().eq_ignore_ascii_case(cat))
                        || n.tags.iter().any(|t| t.eq_ignore_ascii_case(cat))
                })
            })
            .filter(|n| f.filter.as_ref().is_none_or(|flt| flt.matches(n)))
            .collect();

        matched.sort_by(|a, b| {
            b.opinion
                .projected_probability()
                .total_cmp(&a.opinion.projected_probability())
                .then_with(|| b.temporal.tx_from.cmp(&a.temporal.tx_from))
                .then_with(|| a.id.cmp(&b.id))
        });
        matched.truncate(f.limit);

        let rows: Vec<JsonValue> = matched
            .into_iter()
            .map(|n| {
                JsonValue::object(vec![
                    ("id", JsonValue::String(n.id.to_string())),
                    ("kind", JsonValue::String(n.kind.as_str().to_string())),
                    ("title", JsonValue::String(n.title.clone())),
                    ("digest", JsonValue::String(n.content.digest.clone())),
                    ("body", JsonValue::String(n.content.full.clone())),
                    ("immutable", JsonValue::Bool(n.immutable)),
                    (
                        "custom_category",
                        n.custom_category
                            .as_ref()
                            .map_or(JsonValue::Null, |c| JsonValue::String(c.clone())),
                    ),
                    (
                        "belief",
                        JsonValue::Number(n.opinion.projected_probability()),
                    ),
                ])
            })
            .collect();
        out_fields.insert(f.field_name.clone(), JsonValue::Array(rows));
    }

    JsonValue::object(vec![
        ("schema_name", JsonValue::String(schema.schema_name.clone())),
        ("exported_at", JsonValue::Number(now.raw() as f64)),
        (
            "branch",
            JsonValue::String(store.branches().active_branch.clone()),
        ),
        ("data", JsonValue::Object(out_fields)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, SourceTrust};

    #[test]
    fn criteria_parse_evaluate_categories_and_structured_export() {
        let now = Timestamp(5_000);
        let mut store = HypergraphStore::new();
        store.custom_categories_mut().register(
            "incident_postmortem",
            "Outage RCA reports",
            vec![
                "outage".to_string(),
                "postmortem".to_string(),
                "rca".to_string(),
            ],
        );
        let n1 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::WikiPage,
                "DB Failover Postmortem",
                "RCA for primary outage and failover.",
                Timestamp(1_000),
            )
            .with_trust(SourceTrust::VerifiedTest, 0.98)
            .with_immutable(true),
        );
        assert_eq!(
            store.node(n1).and_then(|n| n.custom_category.as_deref()),
            Some("incident_postmortem")
        );

        let crit = RetrievalCriteria::parse_expr("category(incident_postmortem):0.7,trust:0.3")
            .expect("parse criteria");
        let s1 = crit.evaluate(store.node(n1).expect("n1"), now);
        assert!(s1 > 0.85);

        let schema_val = JsonValue::parse(
            r#"{"schema_name":"ops","fields":{"incidents":{"category":"incident_postmortem","immutable_only":true,"limit":5}}}"#,
        )
        .expect("json");
        let schema = StructuredExportSchema::from_json(&schema_val).expect("schema");
        let exported = export_structured_json(&store, &schema, None, now);
        let items = exported
            .field("data")
            .and_then(|d| d.field("incidents"))
            .and_then(JsonValue::as_array)
            .expect("incidents");
        assert_eq!(items.len(), 1);
    }
}
