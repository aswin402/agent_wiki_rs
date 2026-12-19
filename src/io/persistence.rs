//! Deterministic JSON snapshot persistence for saving and restoring [`HypergraphStore`].

use std::fs;
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::{
    BiTemporal, ClaimKey, EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

/// Saves `store` to a deterministic JSON snapshot file.
pub fn save_snapshot(store: &HypergraphStore, path: impl AsRef<Path>) -> Result<()> {
    let nodes: Vec<JsonValue> = store
        .nodes()
        .map(|n| {
            let mut fields = vec![
                ("id", JsonValue::Number(n.id.raw() as f64)),
                ("kind", JsonValue::String(n.kind.as_str().to_string())),
                ("status", JsonValue::String(n.status.as_str().to_string())),
                ("title", JsonValue::String(n.title.clone())),
                ("digest", JsonValue::String(n.content.digest.clone())),
                ("body", JsonValue::String(n.content.full.clone())),
                (
                    "tags",
                    JsonValue::Array(n.tags.iter().cloned().map(JsonValue::String).collect()),
                ),
                (
                    "triggers",
                    JsonValue::Array(n.triggers.iter().cloned().map(JsonValue::String).collect()),
                ),
                (
                    "trust",
                    JsonValue::String(n.source_trust.as_str().to_string()),
                ),
                ("belief", JsonValue::Number(n.opinion.belief)),
                ("disbelief", JsonValue::Number(n.opinion.disbelief)),
                ("uncertainty", JsonValue::Number(n.opinion.uncertainty)),
                (
                    "valid_from",
                    JsonValue::Number(n.temporal.valid_from.raw() as f64),
                ),
                (
                    "tx_from",
                    JsonValue::Number(n.temporal.tx_from.raw() as f64),
                ),
                ("bandit_alpha", JsonValue::Number(n.bandit.alpha)),
                ("bandit_beta", JsonValue::Number(n.bandit.beta)),
                ("bandit_trials", JsonValue::Number(n.bandit.trials as f64)),
                (
                    "bandit_successes",
                    JsonValue::Number(n.bandit.successes as f64),
                ),
                (
                    "bandit_efficiency",
                    JsonValue::Number(n.bandit.efficiency_ema),
                ),
                ("bandit_baseline", JsonValue::Number(n.bandit.baseline_ema)),
                (
                    "bandit_context",
                    JsonValue::Object(
                        n.bandit
                            .context_posteriors
                            .iter()
                            .map(|(k, &(a, b))| {
                                (
                                    k.clone(),
                                    JsonValue::Array(vec![
                                        JsonValue::Number(a),
                                        JsonValue::Number(b),
                                    ]),
                                )
                            })
                            .collect(),
                    ),
                ),
                (
                    "actr_accesses",
                    JsonValue::Array(
                        n.actr
                            .accesses
                            .iter()
                            .map(|t| JsonValue::Number(t.raw() as f64))
                            .collect(),
                    ),
                ),
                ("version", JsonValue::Number(f64::from(n.version))),
                (
                    "workflow_steps",
                    JsonValue::Array(
                        n.workflow_steps
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
            ];
            if let Some(vt) = n.temporal.valid_to {
                fields.push(("valid_to", JsonValue::Number(vt.raw() as f64)));
            }
            if let Some(tt) = n.temporal.tx_to {
                fields.push(("tx_to", JsonValue::Number(tt.raw() as f64)));
            }
            if let Some(ref c) = n.claim_key {
                fields.push((
                    "claim",
                    JsonValue::object(vec![
                        ("subject", JsonValue::String(c.subject.clone())),
                        ("predicate", JsonValue::String(c.predicate.clone())),
                        ("scope", JsonValue::String(c.scope.clone())),
                        ("value", JsonValue::String(c.value.clone())),
                    ]),
                ));
            }
            JsonValue::object(fields)
        })
        .collect();

    let edges: Vec<JsonValue> = store
        .edges()
        .map(|e| {
            let parts = e
                .participants
                .iter()
                .map(|p| {
                    JsonValue::object(vec![
                        ("node", JsonValue::Number(p.node.raw() as f64)),
                        ("role", JsonValue::String(p.role.as_str().to_string())),
                        ("weight", JsonValue::Number(p.weight)),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("kind", JsonValue::String(e.kind.as_str().to_string())),
                ("label", JsonValue::String(e.label.clone())),
                ("participants", JsonValue::Array(parts)),
                ("base_weight", JsonValue::Number(e.base_weight)),
                ("hebbian_weight", JsonValue::Number(e.hebbian_weight)),
                (
                    "valid_from",
                    JsonValue::Number(e.temporal.valid_from.raw() as f64),
                ),
                (
                    "tx_from",
                    JsonValue::Number(e.temporal.tx_from.raw() as f64),
                ),
            ])
        })
        .collect();

    let root = JsonValue::object(vec![
        ("schema_version", JsonValue::Number(1.0)),
        ("nodes", JsonValue::Array(nodes)),
        ("edges", JsonValue::Array(edges)),
    ]);

    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, root.to_json_string())?;
    Ok(())
}

/// Loads a [`HypergraphStore`] from a previously saved JSON snapshot.
pub fn load_snapshot(path: impl AsRef<Path>) -> Result<HypergraphStore> {
    let raw = fs::read_to_string(path)?;
    let root = JsonValue::parse(&raw)?;
    let mut store = HypergraphStore::new();
    let mut id_map = std::collections::BTreeMap::new();

    if let Some(nodes) = root.field("nodes").and_then(JsonValue::as_array) {
        for item in nodes {
            let old_id = item
                .field("id")
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| WikiError::Parse("node missing id".to_string()))?;
            let kind = parse_kind(
                item.field("kind")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("fact"),
            );
            let title = item
                .field("title")
                .and_then(JsonValue::as_str)
                .unwrap_or("Untitled")
                .to_string();
            let digest = item
                .field("digest")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let body = item
                .field("body")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let valid_from = Timestamp(
                item.field("valid_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let tx_from = Timestamp(
                item.field("tx_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let trust = parse_trust(
                item.field("trust")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("agent_observed"),
            );
            let status = parse_status(
                item.field("status")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("active"),
            );

            let mut draft = NodeDraft::new(kind, title, body, tx_from)
                .with_digest(digest)
                .with_valid_from(valid_from)
                .with_trust(trust, 0.85)
                .with_status(status)
                .with_tags(extract_str_array(item.field("tags")))
                .with_triggers(extract_str_array(item.field("triggers")))
                .with_workflow_steps(extract_str_array(item.field("workflow_steps")));

            if let Some(claim) = item.field("claim") {
                draft = draft.with_claim(ClaimKey::new(
                    claim
                        .field("subject")
                        .and_then(JsonValue::as_str)
                        .unwrap_or(""),
                    claim
                        .field("predicate")
                        .and_then(JsonValue::as_str)
                        .unwrap_or(""),
                    claim
                        .field("scope")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("global"),
                    claim
                        .field("value")
                        .and_then(JsonValue::as_str)
                        .unwrap_or(""),
                ));
            }

            let new_id = store.insert_raw_node(draft);
            if let Some(node) = store.node_mut(new_id) {
                if let (Some(b), Some(d), Some(u)) = (
                    item.field("belief").and_then(JsonValue::as_f64),
                    item.field("disbelief").and_then(JsonValue::as_f64),
                    item.field("uncertainty").and_then(JsonValue::as_f64),
                ) {
                    node.opinion = Opinion::new(b, d, u, 0.5);
                }
                if let Some(vt) = item.field("valid_to").and_then(JsonValue::as_u64) {
                    node.temporal.valid_to = Some(Timestamp(vt));
                }
                if let Some(tt) = item.field("tx_to").and_then(JsonValue::as_u64) {
                    node.temporal.tx_to = Some(Timestamp(tt));
                }
                if let Some(a) = item.field("bandit_alpha").and_then(JsonValue::as_f64) {
                    node.bandit.alpha = a;
                }
                if let Some(b) = item.field("bandit_beta").and_then(JsonValue::as_f64) {
                    node.bandit.beta = b;
                }
                if let Some(tr) = item.field("bandit_trials").and_then(JsonValue::as_u64) {
                    node.bandit.trials = tr;
                }
                if let Some(s) = item.field("bandit_successes").and_then(JsonValue::as_u64) {
                    node.bandit.successes = s;
                }
                if let Some(eff) = item.field("bandit_efficiency").and_then(JsonValue::as_f64) {
                    node.bandit.efficiency_ema = eff;
                }
                if let Some(base) = item.field("bandit_baseline").and_then(JsonValue::as_f64) {
                    node.bandit.baseline_ema = base;
                }
                if let Some(JsonValue::Object(ctx_map)) = item.field("bandit_context") {
                    for (tag, pair) in ctx_map {
                        if let Some(arr) = pair.as_array()
                            && arr.len() == 2
                            && let (Some(a), Some(b)) = (arr[0].as_f64(), arr[1].as_f64())
                        {
                            node.bandit.context_posteriors.insert(tag.clone(), (a, b));
                        }
                    }
                }
                if let Some(arr) = item.field("actr_accesses").and_then(JsonValue::as_array) {
                    let accesses: Vec<Timestamp> = arr
                        .iter()
                        .filter_map(JsonValue::as_u64)
                        .map(Timestamp)
                        .collect();
                    if !accesses.is_empty() {
                        node.actr.accesses = accesses;
                    }
                }
                if let Some(ver) = item.field("version").and_then(JsonValue::as_u64) {
                    node.version = ver as u32;
                }
            }
            id_map.insert(old_id, new_id);
        }
    }

    if let Some(edges) = root.field("edges").and_then(JsonValue::as_array) {
        for item in edges {
            let kind = parse_edge_kind(
                item.field("kind")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("wiki_link"),
            );
            let label = item
                .field("label")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let base_weight = item
                .field("base_weight")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0);
            let hebbian = item
                .field("hebbian_weight")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0);
            let valid_from = Timestamp(
                item.field("valid_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let tx_from = Timestamp(
                item.field("tx_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );

            let mut participants = Vec::new();
            if let Some(parts) = item.field("participants").and_then(JsonValue::as_array) {
                for p in parts {
                    if let Some(old_nid) = p.field("node").and_then(JsonValue::as_u64)
                        && let Some(&mapped) = id_map.get(&old_nid)
                    {
                        let role = parse_role(
                            p.field("role")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("member"),
                        );
                        let weight = p.field("weight").and_then(JsonValue::as_f64).unwrap_or(1.0);
                        participants.push(Participant::weighted(mapped, role, weight));
                    }
                }
            }
            if participants.len() >= 2
                && let Ok(eid) = store.add_hyperedge(
                    kind,
                    label,
                    participants,
                    base_weight,
                    Opinion::default(),
                    BiTemporal::new(valid_from, tx_from),
                )
                && let Some(edge) = store.edge_mut(eid)
            {
                edge.hebbian_weight = hebbian;
            }
        }
    }

    Ok(store)
}

fn extract_str_array(val: Option<&JsonValue>) -> Vec<String> {
    val.and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn parse_kind(s: &str) -> NodeKind {
    match s {
        "raw" => NodeKind::RawSource,
        "wiki" => NodeKind::WikiPage,
        "entity" => NodeKind::Entity,
        "skill" => NodeKind::Skill,
        "workflow" => NodeKind::Workflow,
        "episode" => NodeKind::Episode,
        _ => NodeKind::Fact,
    }
}

pub(crate) fn parse_trust(s: &str) -> SourceTrust {
    match s {
        "verified_test" => SourceTrust::VerifiedTest,
        "human_spec" => SourceTrust::HumanSpec,
        "curated_wiki" => SourceTrust::CuratedWiki,
        "agent_inferred" => SourceTrust::AgentInferred,
        "unverified" => SourceTrust::Unverified,
        _ => SourceTrust::AgentObserved,
    }
}

fn parse_status(s: &str) -> NodeStatus {
    match s {
        "candidate" => NodeStatus::Candidate,
        "superseded" => NodeStatus::Superseded,
        "disputed" => NodeStatus::Disputed,
        "archived" => NodeStatus::Archived,
        _ => NodeStatus::Active,
    }
}

fn parse_edge_kind(s: &str) -> EdgeKind {
    match s {
        "evidence" => EdgeKind::Evidence,
        "fact_relation" => EdgeKind::FactRelation,
        "supersedes" => EdgeKind::Supersedes,
        "contradicts" => EdgeKind::Contradicts,
        "supports" => EdgeKind::Supports,
        "workflow_step" => EdgeKind::WorkflowStep,
        "skill_applies_to" => EdgeKind::SkillAppliesTo,
        "skill_requires" => EdgeKind::SkillRequires,
        "skill_fails_under" => EdgeKind::SkillFailsUnder,
        "episode_trace" => EdgeKind::EpisodeTrace,
        "community" => EdgeKind::Community,
        _ => EdgeKind::WikiLink,
    }
}

fn parse_role(s: &str) -> ParticipantRole {
    match s {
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

/// Helper to parse a `NodeId` from either integer `42` or string `"n42"`.
pub(crate) fn parse_node_id(v: &JsonValue) -> Option<NodeId> {
    if let Some(n) = v.as_u64() {
        return Some(NodeId(n));
    }
    v.as_str()
        .and_then(|s| s.strip_prefix('n').unwrap_or(s).parse::<u64>().ok())
        .map(NodeId)
}
