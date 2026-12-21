//! Zero-Code Declarative YAML Domain Extraction Templates (`yifanfeng97/Hyper-Extract`-inspired,
//! 100% pure-`std` safe Rust, zero LLM required).
//!
//! Turns semi-structured technical, operational, legal, financial, or research documents into
//! strongly typed knowledge abstractions — specifically true **$n$-ary hyperedges**
//! (`AutoHypergraph` / `AutoSpatioTemporalGraph`) preserving multi-party relations without pairwise
//! decomposition loss, complete with automatic WGS84/region spatial extraction (`GeoLocation`)
//! and ISO/relative date resolution (`temporal_anchor`).

use std::collections::BTreeMap;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::ingest::temporal_anchor::extract_session_date;
use crate::model::{
    BiTemporal, EdgeId, EdgeKind, GeoLocation, NodeDraft, NodeId, NodeKind, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

/// Structural abstraction target (`Hyper-Extract` Auto-Types).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ExtractionAutoType {
    /// True $n$-ary hypergraph connecting all extracted role-tagged entities in a single hyperedge.
    #[default]
    AutoHypergraph,
    /// Bi-temporal hypergraph anchoring `valid_from` from extracted document dates.
    AutoTemporalGraph,
    /// Spatial hypergraph attaching `GeoLocation` (WGS84 coords / region / zone) to nodes.
    AutoSpatialGraph,
    /// Joint spatio-temporal $n$-ary hypergraph (`GeoLocation` + resolved `valid_from`).
    AutoSpatioTemporalGraph,
}

impl ExtractionAutoType {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AutoHypergraph => "auto_hypergraph",
            Self::AutoTemporalGraph => "auto_temporal_graph",
            Self::AutoSpatialGraph => "auto_spatial_graph",
            Self::AutoSpatioTemporalGraph => "auto_spatio_temporal_graph",
        }
    }

    /// Parses an auto-type name (case-insensitive).
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto_temporal_graph" | "temporal" => Self::AutoTemporalGraph,
            "auto_spatial_graph" | "spatial" => Self::AutoSpatialGraph,
            "auto_spatio_temporal_graph" | "spatiotemporal" | "spatio_temporal" => {
                Self::AutoSpatioTemporalGraph
            }
            _ => Self::AutoHypergraph,
        }
    }

    /// Returns `true` when spatial coordinate/region extraction is enabled.
    #[must_use]
    pub const fn captures_spatial(self) -> bool {
        matches!(self, Self::AutoSpatialGraph | Self::AutoSpatioTemporalGraph)
    }

    /// Returns `true` when temporal date anchoring is enabled.
    #[must_use]
    pub const fn captures_temporal(self) -> bool {
        matches!(
            self,
            Self::AutoTemporalGraph | Self::AutoSpatioTemporalGraph
        )
    }
}

/// Declarative slot extraction rule inside a [`DomainTemplate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotRule {
    /// Logical slot name (e.g. `"service"`, `"root_cause"`, `"mitigation"`).
    pub name: String,
    /// Hyperedge participant role assigned to this slot's extracted node.
    pub role: ParticipantRole,
    /// Case-insensitive key/heading markers matching this slot (e.g. `["root cause", "cause"]`).
    pub markers: Vec<String>,
    /// Target [`NodeKind`] created for extracted slot values.
    pub node_kind: NodeKind,
    /// Whether missing this slot produces a validation warning.
    pub required: bool,
}

/// Declarative domain extraction template (parseable from YAML or constructed via builtins).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainTemplate {
    /// Unique template slug (e.g., `"incident_postmortem"`, `"architecture_adr"`).
    pub name: String,
    /// Human-readable description of what domain this template extracts.
    pub description: String,
    /// Target structural abstraction (`AutoHypergraph` / `AutoSpatioTemporalGraph`).
    pub auto_type: ExtractionAutoType,
    /// Node kind for the primary record node.
    pub record_kind: NodeKind,
    /// Default tags attached to every extracted node.
    pub default_tags: Vec<String>,
    /// Ordered slot extraction rules.
    pub slots: Vec<SlotRule>,
    /// Typed n-ary hyperedge kind wiring the record + all extracted slots together.
    pub hyperedge_kind: EdgeKind,
    /// Canonical hyperedge relation label.
    pub hyperedge_label: String,
}

/// Telemetry returned by [`extract_with_template`].
#[derive(Debug, Clone, PartialEq)]
pub struct DomainExtractionReport {
    /// Template name applied.
    pub template_name: String,
    /// Primary record node inserted into the hypergraph.
    pub record_node: NodeId,
    /// Extracted slot name -> `(NodeId, extracted value)` mapping.
    pub extracted_slots: BTreeMap<String, (NodeId, String)>,
    /// True $n$-ary hyperedge created wiring the record and all extracted slots (`None` if 0 slots matched).
    pub hyperedge_id: Option<EdgeId>,
    /// Total participant arity of the created hyperedge.
    pub hyperedge_arity: usize,
    /// Extracted spatial location if present and enabled by `auto_type`.
    pub extracted_geo: Option<GeoLocation>,
    /// Resolved `valid_from` timestamp used on extracted nodes & hyperedge.
    pub resolved_valid_from: Timestamp,
    /// Missing required slot names (empty when complete).
    pub missing_required_slots: Vec<String>,
}

/// Returns 5 production-grade built-in zero-LLM domain templates inspired by `Hyper-Extract`.
#[must_use]
pub fn builtin_domain_templates() -> Vec<DomainTemplate> {
    vec![
        DomainTemplate {
            name: "incident_postmortem".to_string(),
            description: "Extracts service, root cause, impact, and mitigation into a spatio-temporal n-ary hyperedge.".to_string(),
            auto_type: ExtractionAutoType::AutoSpatioTemporalGraph,
            record_kind: NodeKind::Fact,
            default_tags: vec!["incident".to_string(), "postmortem".to_string()],
            slots: vec![
                SlotRule {
                    name: "service".to_string(),
                    role: ParticipantRole::Subject,
                    markers: vec!["service".to_string(), "component".to_string(), "system".to_string()],
                    node_kind: NodeKind::Entity,
                    required: true,
                },
                SlotRule {
                    name: "root_cause".to_string(),
                    role: ParticipantRole::Precondition,
                    markers: vec!["root cause".to_string(), "root_cause".to_string(), "cause".to_string(), "trigger".to_string()],
                    node_kind: NodeKind::Fact,
                    required: true,
                },
                SlotRule {
                    name: "impact".to_string(),
                    role: ParticipantRole::Context,
                    markers: vec!["impact".to_string(), "blast radius".to_string(), "symptom".to_string()],
                    node_kind: NodeKind::Fact,
                    required: false,
                },
                SlotRule {
                    name: "mitigation".to_string(),
                    role: ParticipantRole::Output,
                    markers: vec!["mitigation".to_string(), "remediation".to_string(), "fix".to_string(), "resolution".to_string()],
                    node_kind: NodeKind::Skill,
                    required: true,
                },
            ],
            hyperedge_kind: EdgeKind::FactRelation,
            hyperedge_label: "incident_postmortem_nary".to_string(),
        },
        DomainTemplate {
            name: "architecture_adr".to_string(),
            description: "Extracts architectural decision, target component, rejected alternatives, and consequences.".to_string(),
            auto_type: ExtractionAutoType::AutoTemporalGraph,
            record_kind: NodeKind::WikiPage,
            default_tags: vec!["adr".to_string(), "architecture".to_string()],
            slots: vec![
                SlotRule {
                    name: "component".to_string(),
                    role: ParticipantRole::Subject,
                    markers: vec!["component".to_string(), "module".to_string(), "subsystem".to_string()],
                    node_kind: NodeKind::Entity,
                    required: true,
                },
                SlotRule {
                    name: "decision".to_string(),
                    role: ParticipantRole::Output,
                    markers: vec!["decision".to_string(), "chosen".to_string(), "proposal".to_string()],
                    node_kind: NodeKind::Fact,
                    required: true,
                },
                SlotRule {
                    name: "alternatives".to_string(),
                    role: ParticipantRole::Context,
                    markers: vec!["alternatives".to_string(), "rejected".to_string(), "options".to_string()],
                    node_kind: NodeKind::Fact,
                    required: false,
                },
                SlotRule {
                    name: "consequences".to_string(),
                    role: ParticipantRole::Object,
                    markers: vec!["consequences".to_string(), "tradeoffs".to_string(), "outcome".to_string()],
                    node_kind: NodeKind::Fact,
                    required: false,
                },
            ],
            hyperedge_kind: EdgeKind::FactRelation,
            hyperedge_label: "adr_decision_nary".to_string(),
        },
        DomainTemplate {
            name: "legal_contract".to_string(),
            description: "Extracts contracting party, obligation, clause, and jurisdiction into a spatio-temporal hyperedge.".to_string(),
            auto_type: ExtractionAutoType::AutoSpatioTemporalGraph,
            record_kind: NodeKind::Fact,
            default_tags: vec!["legal".to_string(), "contract".to_string()],
            slots: vec![
                SlotRule {
                    name: "party".to_string(),
                    role: ParticipantRole::Subject,
                    markers: vec!["party".to_string(), "counterparty".to_string(), "vendor".to_string()],
                    node_kind: NodeKind::Entity,
                    required: true,
                },
                SlotRule {
                    name: "obligation".to_string(),
                    role: ParticipantRole::Object,
                    markers: vec!["obligation".to_string(), "covenant".to_string(), "deliverable".to_string()],
                    node_kind: NodeKind::Fact,
                    required: true,
                },
                SlotRule {
                    name: "clause".to_string(),
                    role: ParticipantRole::Context,
                    markers: vec!["clause".to_string(), "sla".to_string(), "indemnity".to_string(), "termination".to_string()],
                    node_kind: NodeKind::Fact,
                    required: false,
                },
            ],
            hyperedge_kind: EdgeKind::FactRelation,
            hyperedge_label: "contract_obligation_nary".to_string(),
        },
        DomainTemplate {
            name: "financial_event".to_string(),
            description: "Extracts organization, metric, value, and reporting period into a spatio-temporal hyperedge.".to_string(),
            auto_type: ExtractionAutoType::AutoSpatioTemporalGraph,
            record_kind: NodeKind::Fact,
            default_tags: vec!["finance".to_string(), "metric".to_string()],
            slots: vec![
                SlotRule {
                    name: "entity".to_string(),
                    role: ParticipantRole::Subject,
                    markers: vec!["entity".to_string(), "company".to_string(), "segment".to_string(), "account".to_string()],
                    node_kind: NodeKind::Entity,
                    required: true,
                },
                SlotRule {
                    name: "metric".to_string(),
                    role: ParticipantRole::Object,
                    markers: vec!["metric".to_string(), "kpi".to_string(), "indicator".to_string()],
                    node_kind: NodeKind::Entity,
                    required: true,
                },
                SlotRule {
                    name: "amount".to_string(),
                    role: ParticipantRole::Output,
                    markers: vec!["amount".to_string(), "value".to_string(), "figure".to_string()],
                    node_kind: NodeKind::Fact,
                    required: true,
                },
                SlotRule {
                    name: "period".to_string(),
                    role: ParticipantRole::Context,
                    markers: vec!["period".to_string(), "quarter".to_string(), "fiscal".to_string()],
                    node_kind: NodeKind::Fact,
                    required: false,
                },
            ],
            hyperedge_kind: EdgeKind::FactRelation,
            hyperedge_label: "financial_event_nary".to_string(),
        },
        DomainTemplate {
            name: "research_paper".to_string(),
            description: "Extracts method, benchmark dataset, key finding, and limitations into an n-ary hyperedge.".to_string(),
            auto_type: ExtractionAutoType::AutoHypergraph,
            record_kind: NodeKind::WikiPage,
            default_tags: vec!["research".to_string(), "paper".to_string()],
            slots: vec![
                SlotRule {
                    name: "method".to_string(),
                    role: ParticipantRole::Subject,
                    markers: vec!["method".to_string(), "approach".to_string(), "architecture".to_string()],
                    node_kind: NodeKind::Entity,
                    required: true,
                },
                SlotRule {
                    name: "dataset".to_string(),
                    role: ParticipantRole::Context,
                    markers: vec!["dataset".to_string(), "benchmark".to_string(), "corpus".to_string()],
                    node_kind: NodeKind::Entity,
                    required: false,
                },
                SlotRule {
                    name: "finding".to_string(),
                    role: ParticipantRole::Output,
                    markers: vec!["finding".to_string(), "result".to_string(), "contribution".to_string()],
                    node_kind: NodeKind::Fact,
                    required: true,
                },
                SlotRule {
                    name: "limitation".to_string(),
                    role: ParticipantRole::Precondition,
                    markers: vec!["limitation".to_string(), "caveat".to_string(), "assumption".to_string()],
                    node_kind: NodeKind::Fact,
                    required: false,
                },
            ],
            hyperedge_kind: EdgeKind::FactRelation,
            hyperedge_label: "research_claim_nary".to_string(),
        },
    ]
}

/// Finds a built-in [`DomainTemplate`] by name (case-insensitive).
#[must_use]
pub fn find_builtin_template(name: &str) -> Option<DomainTemplate> {
    let key = name.trim().to_ascii_lowercase();
    builtin_domain_templates()
        .into_iter()
        .find(|t| t.name == key)
}

/// Parses one or more declarative [`DomainTemplate`]s from YAML text (pure-`std`, zero crates).
///
/// Format:
/// ```yaml
/// template: deployment_change
/// description: Extracts rollout events
/// auto_type: auto_spatio_temporal_graph
/// record_kind: fact
/// tags: deploy, release
/// edge_kind: fact_relation
/// edge_label: deployment_nary
/// slots:
///   - name: service | role: subject | kind: entity | required: true | markers: service, app
///   - name: version | role: object | kind: fact | required: true | markers: version, release
/// ```
pub fn parse_domain_templates_yaml(yaml: &str) -> Result<Vec<DomainTemplate>> {
    let mut templates = Vec::new();
    let mut cur: Option<DomainTemplate> = None;

    for raw_line in yaml.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "---" {
            if let Some(t) = cur.take() {
                templates.push(t);
            }
            continue;
        }
        if let Some(rest) =
            strip_yaml_key(line, "template:").or_else(|| strip_yaml_key(line, "name:"))
            && (cur.is_none() || line.starts_with("template:"))
        {
            if let Some(t) = cur.take() {
                templates.push(t);
            }
            let name = clean_yaml_scalar(rest).to_ascii_lowercase();
            if name.is_empty() {
                return Err(WikiError::Parse("empty YAML template name".to_string()));
            }
            cur = Some(DomainTemplate {
                name: name.clone(),
                description: String::new(),
                auto_type: ExtractionAutoType::AutoHypergraph,
                record_kind: NodeKind::Fact,
                default_tags: vec![name.clone()],
                slots: Vec::new(),
                hyperedge_kind: EdgeKind::FactRelation,
                hyperedge_label: format!("{name}_nary"),
            });
            continue;
        }

        let Some(ref mut tpl) = cur else {
            continue;
        };

        if let Some(rest) = strip_yaml_key(line, "description:") {
            tpl.description = clean_yaml_scalar(rest);
        } else if let Some(rest) = strip_yaml_key(line, "auto_type:") {
            tpl.auto_type = ExtractionAutoType::parse_str(&clean_yaml_scalar(rest));
        } else if let Some(rest) = strip_yaml_key(line, "record_kind:") {
            tpl.record_kind = parse_node_kind_str(&clean_yaml_scalar(rest));
        } else if let Some(rest) = strip_yaml_key(line, "tags:") {
            tpl.default_tags = split_csv_list(rest);
        } else if let Some(rest) = strip_yaml_key(line, "edge_kind:") {
            tpl.hyperedge_kind = parse_edge_kind_str(&clean_yaml_scalar(rest));
        } else if let Some(rest) = strip_yaml_key(line, "edge_label:") {
            tpl.hyperedge_label = clean_yaml_scalar(rest);
        } else if let Some(slot_line) = line.strip_prefix("- ")
            && let Some(slot) = parse_slot_spec(slot_line)
        {
            tpl.slots.push(slot);
        }
    }
    if let Some(t) = cur {
        templates.push(t);
    }

    if templates.is_empty() {
        return Err(WikiError::Parse(
            "no valid domain templates found in YAML input".to_string(),
        ));
    }
    for t in &templates {
        if t.slots.is_empty() {
            return Err(WikiError::Parse(format!(
                "domain template `{}` declares zero slots",
                t.name
            )));
        }
    }
    Ok(templates)
}

/// Deterministically extracts typed slot nodes, optional `GeoLocation`, optional resolved date,
/// and a single true **$n$-ary `Hyperedge`** from `text` using `template` (zero LLM required).
pub fn extract_with_template(
    store: &mut HypergraphStore,
    template: &DomainTemplate,
    title: &str,
    text: &str,
    now: Timestamp,
) -> DomainExtractionReport {
    let extracted_geo = if template.auto_type.captures_spatial() {
        extract_geo_from_text(text)
    } else {
        None
    };

    let extracted_date = if template.auto_type.captures_temporal() {
        extract_session_date(text)
    } else {
        None
    };

    let resolved_valid_from = extracted_date.map_or(now, |d| {
        Timestamp::new(calendar_date_to_epoch_secs(
            d.year,
            u32::from(d.month),
            u32::from(d.day),
        ))
    });
    // Use real epoch date for `BiTemporal.valid_from` when the caller runs on a Unix epoch clock;
    // when using a small logical tick clock (`now < 1_000_000_000`), keep `valid_from = now` so
    // newly extracted records remain immediately queryable under `TemporalQuery::Current(now)`
    // while preserving the exact ISO date in `extra_frontmatter["extracted_date"]`.
    let node_valid_from = if now.raw() >= 1_000_000_000 {
        resolved_valid_from
    } else {
        now
    };

    let kv_map = parse_structured_sections_and_kv(text);

    let mut base_tags = template.default_tags.clone();
    if !base_tags.iter().any(|t| t == &template.name) {
        base_tags.push(template.name.clone());
    }
    if let Some(ref g) = extracted_geo
        && let Some(ref reg) = g.region
    {
        base_tags.push(format!("region:{reg}"));
    }

    let mut extra_fm = BTreeMap::new();
    if let Some(d) = extracted_date {
        extra_fm.insert(
            "extracted_date".to_string(),
            format!("{:04}-{:02}-{:02}", d.year, d.month, d.day),
        );
    }

    let mut record_draft = NodeDraft::new(
        template.record_kind,
        if title.trim().is_empty() {
            format!("{} record", template.name)
        } else {
            title.trim().to_string()
        },
        text.trim().to_string(),
        now,
    )
    .with_valid_from(node_valid_from)
    .with_tags(base_tags.clone())
    .with_custom_category(template.name.clone())
    .with_extra_frontmatter(extra_fm.clone())
    .with_trust(SourceTrust::AgentObserved, 0.88);
    if let Some(ref geo) = extracted_geo {
        record_draft = record_draft.with_geo_location(geo.clone());
    }
    let record_node = store.insert_raw_node(record_draft);

    let mut extracted_slots = BTreeMap::new();
    let mut missing_required_slots = Vec::new();
    let mut participants = vec![Participant::new(record_node, ParticipantRole::Source)];

    for slot in &template.slots {
        if let Some(val) = match_slot_value(&kv_map, &slot.markers) {
            let mut slot_tags = base_tags.clone();
            slot_tags.push(format!("slot:{}", slot.name));
            let mut slot_draft = NodeDraft::new(
                slot.node_kind,
                format!("{}: {}", slot.name, truncate_label(&val, 72)),
                val.clone(),
                now,
            )
            .with_valid_from(node_valid_from)
            .with_tags(slot_tags)
            .with_custom_category(template.name.clone())
            .with_extra_frontmatter(extra_fm.clone())
            .with_trust(SourceTrust::AgentObserved, 0.86);
            if let Some(ref geo) = extracted_geo {
                slot_draft = slot_draft.with_geo_location(geo.clone());
            }
            let slot_node = store.insert_raw_node(slot_draft);
            participants.push(Participant::new(slot_node, slot.role));
            extracted_slots.insert(slot.name.clone(), (slot_node, val));
        } else if slot.required {
            missing_required_slots.push(slot.name.clone());
        }
    }

    let mut hyperedge_id = None;
    let mut hyperedge_arity = 0_usize;
    if participants.len() >= 2 {
        hyperedge_arity = participants.len();
        if let Ok(eid) = store.add_hyperedge(
            template.hyperedge_kind,
            template.hyperedge_label.clone(),
            participants,
            1.25,
            Opinion::from_source(SourceTrust::AgentObserved, 0.88),
            BiTemporal::new(node_valid_from, now),
        ) {
            hyperedge_id = Some(eid);
        }
    }

    DomainExtractionReport {
        template_name: template.name.clone(),
        record_node,
        extracted_slots,
        hyperedge_id,
        hyperedge_arity,
        extracted_geo,
        resolved_valid_from,
        missing_required_slots,
    }
}

/// Extracts optional WGS84 `(lat, lon)`, `region`, and `zone` markers from structured prose/text.
#[must_use]
pub fn extract_geo_from_text(text: &str) -> Option<GeoLocation> {
    let mut lat: Option<f64> = None;
    let mut lon: Option<f64> = None;
    let mut region: Option<String> = None;
    let mut zone: Option<String> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim().trim_start_matches(['-', '*', '>']).trim();
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim().trim_matches(['*', '`']).to_ascii_lowercase();
        let val = v.trim().trim_matches(['*', '`', '"', '\'']).trim();
        if val.is_empty() {
            continue;
        }
        match key.as_str() {
            "lat" | "latitude" => {
                if let Ok(n) = val.parse::<f64>() {
                    lat = Some(n.clamp(-90.0, 90.0));
                }
            }
            "lon" | "lng" | "longitude" => {
                if let Ok(n) = val.parse::<f64>() {
                    lon = Some(n.clamp(-180.0, 180.0));
                }
            }
            "coords" | "coordinates" | "geo" | "location" => {
                let parts: Vec<&str> = val
                    .split([',', ';', ' '])
                    .filter(|s| !s.is_empty())
                    .collect();
                if parts.len() >= 2
                    && let (Ok(la), Ok(lo)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>())
                {
                    lat = Some(la.clamp(-90.0, 90.0));
                    lon = Some(lo.clamp(-180.0, 180.0));
                } else if region.is_none() && !val.chars().all(|c| c.is_ascii_digit() || c == '.') {
                    region = Some(val.to_ascii_lowercase());
                }
            }
            "region" | "jurisdiction" | "geo_region" => {
                region = Some(val.to_ascii_lowercase());
            }
            "zone" | "datacenter" | "az" | "site" => {
                zone = Some(val.to_ascii_lowercase());
            }
            _ => {}
        }
    }

    let geo = GeoLocation {
        lat,
        lon,
        region,
        zone,
    };
    if geo.is_empty() { None } else { Some(geo) }
}

fn parse_structured_sections_and_kv(text: &str) -> BTreeMap<String, String> {
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    let mut current_heading: Option<String> = None;
    let mut heading_buf = String::new();

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if let Some(h) = trimmed.strip_prefix('#') {
            if let Some(prev) = current_heading.take() {
                let val = heading_buf.trim().to_string();
                if !val.is_empty() {
                    map.entry(prev).or_insert(val);
                }
                heading_buf.clear();
            }
            let clean_h = h.trim_start_matches('#').trim().to_ascii_lowercase();
            if !clean_h.is_empty() {
                current_heading = Some(clean_h);
            }
            continue;
        }

        let cleaned = trimmed.trim_start_matches(['-', '*', '>']).trim();
        if let Some((k, v)) = cleaned.split_once(':') {
            let key = k.trim().trim_matches(['*', '`']).to_ascii_lowercase();
            let val = v.trim().trim_matches(['*', '`']).trim().to_string();
            if !key.is_empty() && key.len() <= 36 && !val.is_empty() {
                map.entry(key).or_insert(val);
                continue;
            }
        }

        if current_heading.is_some() && !trimmed.is_empty() {
            if !heading_buf.is_empty() {
                heading_buf.push(' ');
            }
            heading_buf.push_str(trimmed);
        }
    }
    if let Some(prev) = current_heading {
        let val = heading_buf.trim().to_string();
        if !val.is_empty() {
            map.entry(prev).or_insert(val);
        }
    }
    map
}

fn match_slot_value(kv: &BTreeMap<String, String>, markers: &[String]) -> Option<String> {
    for marker in markers {
        let m = marker.trim().to_ascii_lowercase();
        if let Some(v) = kv.get(&m) {
            return Some(v.clone());
        }
        // Also support underscore/space normalized exact match.
        let m_norm = m.replace('_', " ");
        for (k, v) in kv {
            if k.replace('_', " ") == m_norm {
                return Some(v.clone());
            }
        }
    }
    None
}

fn parse_slot_spec(spec: &str) -> Option<SlotRule> {
    let mut name = String::new();
    let mut role = ParticipantRole::Member;
    let mut node_kind = NodeKind::Fact;
    let mut required = false;
    let mut markers = Vec::new();

    for part in spec.split('|') {
        let t = part.trim();
        if let Some(v) = strip_yaml_key(t, "name:") {
            name = clean_yaml_scalar(v).to_ascii_lowercase();
        } else if let Some(v) = strip_yaml_key(t, "role:") {
            role = parse_role_str(&clean_yaml_scalar(v));
        } else if let Some(v) = strip_yaml_key(t, "kind:") {
            node_kind = parse_node_kind_str(&clean_yaml_scalar(v));
        } else if let Some(v) = strip_yaml_key(t, "required:") {
            required = matches!(
                clean_yaml_scalar(v).to_ascii_lowercase().as_str(),
                "true" | "yes" | "1"
            );
        } else if let Some(v) = strip_yaml_key(t, "markers:") {
            markers = split_csv_list(v);
        }
    }
    if name.is_empty() {
        return None;
    }
    if markers.is_empty() {
        markers.push(name.clone());
    }
    Some(SlotRule {
        name,
        role,
        markers,
        node_kind,
        required,
    })
}

fn strip_yaml_key<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    if line.len() >= key.len() && line[..key.len()].eq_ignore_ascii_case(key) {
        Some(line[key.len()..].trim())
    } else {
        None
    }
}

fn clean_yaml_scalar(raw: &str) -> String {
    raw.trim().trim_matches(['"', '\'']).trim().to_string()
}

fn split_csv_list(raw: &str) -> Vec<String> {
    raw.trim()
        .trim_matches(['[', ']'])
        .split(',')
        .map(clean_yaml_scalar)
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_node_kind_str(raw: &str) -> NodeKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "entity" => NodeKind::Entity,
        "wiki" | "wikipage" | "wiki_page" => NodeKind::WikiPage,
        "skill" => NodeKind::Skill,
        "workflow" => NodeKind::Workflow,
        "raw" | "rawsource" => NodeKind::RawSource,
        "episode" => NodeKind::Episode,
        _ => NodeKind::Fact,
    }
}

fn parse_role_str(raw: &str) -> ParticipantRole {
    match raw.trim().to_ascii_lowercase().as_str() {
        "subject" => ParticipantRole::Subject,
        "object" => ParticipantRole::Object,
        "context" => ParticipantRole::Context,
        "source" => ParticipantRole::Source,
        "older" => ParticipantRole::Older,
        "newer" => ParticipantRole::Newer,
        "procedure" => ParticipantRole::Procedure,
        "precondition" => ParticipantRole::Precondition,
        "output" => ParticipantRole::Output,
        _ => ParticipantRole::Member,
    }
}

fn parse_edge_kind_str(raw: &str) -> EdgeKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "supports" => EdgeKind::Supports,
        "evidence" => EdgeKind::Evidence,
        "wikilink" | "wiki_link" => EdgeKind::WikiLink,
        "workflow_step" => EdgeKind::WorkflowStep,
        "skill_requires" => EdgeKind::SkillRequires,
        "schema_references" => EdgeKind::SchemaReferences,
        _ => EdgeKind::FactRelation,
    }
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

/// Converts a Gregorian calendar date `(year, month, day)` to Unix epoch seconds (00:00:00 UTC)
/// using Howard Hinnant's civil-from-days formula (100% pure-`std`).
fn calendar_date_to_epoch_secs(year: i32, month: u32, day: u32) -> u64 {
    let y = i64::from(year) - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days_since_epoch = era * 146_097 + doe - 719_468;
    u64::try_from(days_since_epoch.max(0)).unwrap_or(0) * 86_400
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_spatiotemporal_nary_hyperedge_from_incident_postmortem_and_custom_yaml() {
        let mut store = HypergraphStore::new();
        let tpl = find_builtin_template("incident_postmortem").expect("builtin");
        let doc = "\
Date: 2026-08-14
Region: eu-west/frankfurt
Zone: eu-west-1a
Coords: 50.1109, 8.6821
Service: payments-gateway
Root Cause: Connection pool exhaustion after stale idle timeout misconfiguration
Impact: 4.2% checkout 503 errors for 11 minutes
Mitigation: Set max_idle_conns=64 and enable circuit breaker fallback
";
        let rep = extract_with_template(
            &mut store,
            &tpl,
            "INC-402 Payments Pool Exhaustion",
            doc,
            Timestamp(1000),
        );
        assert_eq!(rep.missing_required_slots, Vec::<String>::new());
        assert_eq!(rep.extracted_slots.len(), 4);
        // 1 source record + 4 slot nodes = 5-ary hyperedge!
        assert_eq!(rep.hyperedge_arity, 5);
        assert!(rep.hyperedge_id.is_some());
        let geo = rep.extracted_geo.as_ref().expect("geo extracted");
        assert!(geo.matches_region("eu-west"));
        assert_eq!(geo.zone.as_deref(), Some("eu-west-1a"));
        assert!(geo.distance_km(50.11, 8.68).expect("dist") < 2.0);
        // Resolved date 2026-08-14 > 1_700_000_000 epoch seconds.
        assert!(rep.resolved_valid_from.raw() > 1_700_000_000);

        // Custom YAML template parsing!
        let yaml = "\
template: rollout_event
description: Track canary rollouts
auto_type: auto_spatial_graph
record_kind: fact
tags: rollout, canary
edge_kind: fact_relation
edge_label: rollout_nary
slots:
  - name: service | role: subject | kind: entity | required: true | markers: service, app
  - name: version | role: object | kind: fact | required: true | markers: version, tag
";
        let parsed = parse_domain_templates_yaml(yaml).expect("parse yaml");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "rollout_event");
        assert_eq!(parsed[0].slots.len(), 2);
        let r2 = extract_with_template(
            &mut store,
            &parsed[0],
            "Canary v2.4",
            "Service: auth-api\nVersion: v2.4.1\nRegion: us-east",
            Timestamp(2000),
        );
        assert_eq!(r2.hyperedge_arity, 3);
        assert!(r2.extracted_geo.is_some());
    }
}
