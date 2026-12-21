//! Lossless deterministic JSON snapshot persistence for saving and restoring
//! [`HypergraphStore`] alongside [`SyncManifest`], episodes, operation log, and unresolved links.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::evolve::{
    ApprovalStatus, GovernanceRegistry, Instinct, InstinctScope, MutationRecord, MutationTarget,
    PreferenceEntry, RejectedEdit,
};
use crate::graph::{CorpusProfile, EpisodeOutcome, EpisodeRecord, HypergraphStore};
use crate::ingest::SyncManifest;
use crate::io::json::JsonValue;
use crate::model::{
    AccessPolicy, AccessVisibility, BiTemporal, BlockVisibility, ClaimKey, CoreMemoryBlock,
    EdgeKind, EpisodeId, NodeDraft, NodeId, NodeKind, NodeStatus, OntologySchema, Opinion,
    Participant, ParticipantRole, SourceTrust, Timestamp,
};

/// Saves `store` (with empty manifest) to a deterministic JSON snapshot file.
pub fn save_snapshot(store: &HypergraphStore, path: impl AsRef<Path>) -> Result<()> {
    save_full_snapshot(store, &SyncManifest::default(), path)
}

/// Saves `store` and `manifest` losslessly to a deterministic JSON snapshot file.
pub fn save_full_snapshot(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    path: impl AsRef<Path>,
) -> Result<()> {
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
            if let Some(cid) = n.community_id {
                fields.push(("community_id", JsonValue::Number(cid as f64)));
            }
            if let Some(ref loc) = n.source_loc {
                fields.push(("source_loc", JsonValue::String(loc.clone())));
            }
            if n.complexity > 0 {
                fields.push(("complexity", JsonValue::Number(f64::from(n.complexity))));
            }
            if let Some(ref scope) = n.project_scope {
                fields.push(("project_scope", JsonValue::String(scope.clone())));
            }
            if let Some(ref uri) = n.resource_uri {
                fields.push(("resource_uri", JsonValue::String(uri.clone())));
            }
            if let Some(ref ot) = n.okf_type {
                fields.push(("okf_type", JsonValue::String(ot.clone())));
            }
            if !n.extra_frontmatter.is_empty() {
                let extra_map: BTreeMap<String, JsonValue> = n
                    .extra_frontmatter
                    .iter()
                    .map(|(k, v)| (k.clone(), JsonValue::String(v.clone())))
                    .collect();
                fields.push(("extra_frontmatter", JsonValue::Object(extra_map)));
            }
            if n.access.visibility != AccessVisibility::Public || !n.access.owner.is_empty() {
                fields.push((
                    "access",
                    JsonValue::object(vec![
                        ("owner", JsonValue::String(n.access.owner.clone())),
                        (
                            "visibility",
                            JsonValue::String(n.access.visibility.as_str().to_string()),
                        ),
                        (
                            "allowed_agents",
                            JsonValue::Array(
                                n.access
                                    .allowed_agents
                                    .iter()
                                    .cloned()
                                    .map(JsonValue::String)
                                    .collect(),
                            ),
                        ),
                    ]),
                ));
            }
            if let Some(exp) = n.expires_at {
                fields.push(("expires_at", JsonValue::Number(exp.raw() as f64)));
            }
            if let Some(cat) = n.memory_category {
                fields.push((
                    "memory_category",
                    JsonValue::String(cat.as_str().to_string()),
                ));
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

    let episodes: Vec<JsonValue> = store
        .episodes()
        .iter()
        .map(|ep| {
            let mut fields = vec![
                ("timestamp", JsonValue::Number(ep.timestamp.raw() as f64)),
                ("query", JsonValue::String(ep.query.clone())),
                (
                    "context_tags",
                    JsonValue::Array(
                        ep.context_tags
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "retrieved_nodes",
                    JsonValue::Array(
                        ep.retrieved_nodes
                            .iter()
                            .map(|id| JsonValue::Number(id.raw() as f64))
                            .collect(),
                    ),
                ),
                (
                    "useful_nodes",
                    JsonValue::Array(
                        ep.useful_nodes
                            .iter()
                            .map(|id| JsonValue::Number(id.raw() as f64))
                            .collect(),
                    ),
                ),
                (
                    "action_sequence",
                    JsonValue::Array(
                        ep.action_sequence
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "invoked_procedures",
                    JsonValue::Array(
                        ep.invoked_procedures
                            .iter()
                            .map(|id| JsonValue::Number(id.raw() as f64))
                            .collect(),
                    ),
                ),
                (
                    "outcome",
                    JsonValue::String(ep.outcome.as_str().to_string()),
                ),
                ("efficiency", JsonValue::Number(ep.efficiency)),
            ];
            if let Some(ref err) = ep.error_note {
                fields.push(("error_note", JsonValue::String(err.clone())));
            }
            JsonValue::object(fields)
        })
        .collect();

    let op_log: Vec<JsonValue> = store
        .operation_log()
        .iter()
        .map(|e| {
            JsonValue::object(vec![
                ("timestamp", JsonValue::Number(e.timestamp.raw() as f64)),
                ("op", JsonValue::String(e.op.clone())),
                ("title", JsonValue::String(e.title.clone())),
                ("summary", JsonValue::String(e.summary.clone())),
            ])
        })
        .collect();

    let unresolved: Vec<JsonValue> = store
        .unresolved_links()
        .iter()
        .map(|(src, target)| {
            JsonValue::object(vec![
                ("source", JsonValue::Number(src.raw() as f64)),
                ("target", JsonValue::String(target.clone())),
            ])
        })
        .collect();

    let manifest_obj = JsonValue::Object(
        manifest
            .entries
            .iter()
            .map(|(rel, &(hash, nid))| {
                (
                    rel.clone(),
                    JsonValue::object(vec![
                        ("hash", JsonValue::String(format!("{hash:016x}"))),
                        ("node", JsonValue::Number(nid.raw() as f64)),
                    ]),
                )
            })
            .collect(),
    );

    let instincts_arr: Vec<JsonValue> = store
        .instincts()
        .map(|inst| {
            let mut fields = vec![
                ("id", JsonValue::String(inst.id.clone())),
                ("domain", JsonValue::String(inst.domain.clone())),
                ("trigger", JsonValue::String(inst.trigger.clone())),
                ("action", JsonValue::String(inst.action.clone())),
                ("scope", JsonValue::String(inst.scope.as_key())),
                ("confidence", JsonValue::Number(inst.confidence)),
                (
                    "observations",
                    JsonValue::Number(f64::from(inst.observations)),
                ),
                (
                    "contradictions",
                    JsonValue::Number(f64::from(inst.contradictions)),
                ),
                (
                    "observed_projects",
                    JsonValue::Array(
                        inst.observed_projects
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                ("last_seen", JsonValue::Number(inst.last_seen.raw() as f64)),
            ];
            if let Some(sid) = inst.evolved_skill {
                fields.push(("evolved_skill", JsonValue::Number(sid.raw() as f64)));
            }
            JsonValue::object(fields)
        })
        .collect();

    let rejected_arr: Vec<JsonValue> = store
        .rejected_edits()
        .map(|re| {
            JsonValue::object(vec![
                ("fingerprint", JsonValue::String(re.fingerprint.clone())),
                ("skill_id", JsonValue::Number(re.skill_id.raw() as f64)),
                ("patch_summary", JsonValue::String(re.patch_summary.clone())),
                ("reason", JsonValue::String(re.reason.clone())),
                (
                    "failing_cases",
                    JsonValue::Array(
                        re.failing_cases
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "rejected_at",
                    JsonValue::Number(re.rejected_at.raw() as f64),
                ),
            ])
        })
        .collect();

    let blocks_arr: Vec<JsonValue> = store
        .core_blocks()
        .values()
        .map(|b| {
            JsonValue::object(vec![
                ("label", JsonValue::String(b.label.clone())),
                ("description", JsonValue::String(b.description.clone())),
                ("value", JsonValue::String(b.value.clone())),
                ("limit_chars", JsonValue::Number(b.limit_chars as f64)),
                ("pinned", JsonValue::Bool(b.pinned)),
                ("read_only", JsonValue::Bool(b.read_only)),
                ("owner", JsonValue::String(b.owner.clone())),
                (
                    "visibility",
                    JsonValue::String(b.visibility.as_str().to_string()),
                ),
                (
                    "shared_agents",
                    JsonValue::Array(
                        b.shared_agents
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                ("version", JsonValue::Number(b.version as f64)),
                ("updated_at", JsonValue::Number(b.updated_at.raw() as f64)),
            ])
        })
        .collect();

    let ledger_arr: Vec<JsonValue> = store
        .evolution_ledger()
        .records()
        .iter()
        .map(|rec| {
            let mut fields = vec![
                ("id", JsonValue::Number(rec.id as f64)),
                ("timestamp", JsonValue::Number(rec.timestamp.raw() as f64)),
                ("parent_hash", JsonValue::String(rec.parent_hash.clone())),
                ("content_hash", JsonValue::String(rec.content_hash.clone())),
                ("target", JsonValue::String(rec.target.as_canonical())),
                ("kind", JsonValue::String(rec.kind.clone())),
                ("rationale", JsonValue::String(rec.rationale.clone())),
                (
                    "before_snapshot",
                    JsonValue::String(rec.before_snapshot.clone()),
                ),
                (
                    "after_snapshot",
                    JsonValue::String(rec.after_snapshot.clone()),
                ),
                (
                    "triggering_episodes",
                    JsonValue::Array(
                        rec.triggering_episodes
                            .iter()
                            .map(|&e| JsonValue::Number(e as f64))
                            .collect(),
                    ),
                ),
                ("eval_lift", JsonValue::Number(rec.eval_lift)),
                ("status", JsonValue::String(rec.status.as_str().to_string())),
            ];
            if let Some(p) = rec.mcnemar_p {
                fields.push(("mcnemar_p", JsonValue::Number(p)));
            }
            JsonValue::object(fields)
        })
        .collect();

    let dialectic_arr: Vec<JsonValue> = store
        .dialectic_model()
        .entries()
        .map(|e| {
            JsonValue::object(vec![
                ("slot", JsonValue::String(e.slot.clone())),
                ("statement", JsonValue::String(e.statement.clone())),
                ("belief", JsonValue::Number(e.opinion.belief)),
                ("disbelief", JsonValue::Number(e.opinion.disbelief)),
                ("uncertainty", JsonValue::Number(e.opinion.uncertainty)),
                ("base_rate", JsonValue::Number(e.opinion.base_rate)),
                (
                    "evidence_count",
                    JsonValue::Number(f64::from(e.evidence_count)),
                ),
                (
                    "contradiction_count",
                    JsonValue::Number(f64::from(e.contradiction_count)),
                ),
                ("is_user_preference", JsonValue::Bool(e.is_user_preference)),
                ("updated_at", JsonValue::Number(e.updated_at.raw() as f64)),
            ])
        })
        .collect();

    let tool_desc_obj = JsonValue::Object(
        store
            .tool_descriptions()
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::String(v.clone())))
            .collect(),
    );

    let mut root_fields = vec![
        ("schema_version", JsonValue::Number(8.0)),
        ("nodes", JsonValue::Array(nodes)),
        ("edges", JsonValue::Array(edges)),
        ("episodes", JsonValue::Array(episodes)),
        ("operation_log", JsonValue::Array(op_log)),
        ("unresolved_links", JsonValue::Array(unresolved)),
        ("instincts", JsonValue::Array(instincts_arr)),
        ("rejected_edits", JsonValue::Array(rejected_arr)),
        ("core_blocks", JsonValue::Array(blocks_arr)),
        ("evolution_ledger", JsonValue::Array(ledger_arr)),
        ("dialectic_model", JsonValue::Array(dialectic_arr)),
        ("tool_descriptions", tool_desc_obj),
        ("sync_manifest", manifest_obj),
    ];
    if !store.ontology().is_empty() {
        root_fields.push(("ontology", store.ontology().to_json()));
    }
    if !store.corpus_profile().is_empty() {
        let prof = store.corpus_profile();
        root_fields.push((
            "corpus_profile",
            JsonValue::object(vec![
                (
                    "hub_stopwords",
                    JsonValue::Array(
                        prof.hub_stopwords
                            .iter()
                            .cloned()
                            .map(JsonValue::String)
                            .collect(),
                    ),
                ),
                (
                    "recommended_relevance_budget_q",
                    JsonValue::Number(prof.recommended_relevance_budget_q as f64),
                ),
                (
                    "recommended_hnsw_ef_search",
                    JsonValue::Number(prof.recommended_hnsw_ef_search as f64),
                ),
                (
                    "corpus_archetype",
                    JsonValue::String(prof.corpus_archetype.clone()),
                ),
            ]),
        ));
    }
    if !store.governance().is_empty() {
        root_fields.push(("governance", store.governance().to_json()));
    }
    let root = JsonValue::object(root_fields);

    let target = path.as_ref();
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp.{}",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("snapshot.json"),
        std::process::id()
    );
    let tmp_path = target.with_file_name(tmp_name);
    fs::write(&tmp_path, root.to_json_string())?;
    fs::rename(&tmp_path, target)?;
    Ok(())
}

/// Loads a [`HypergraphStore`] from a previously saved JSON snapshot.
pub fn load_snapshot(path: impl AsRef<Path>) -> Result<HypergraphStore> {
    let (store, _) = load_full_snapshot(path)?;
    Ok(store)
}

/// Loads both [`HypergraphStore`] and [`SyncManifest`] losslessly from a JSON snapshot.
pub fn load_full_snapshot(path: impl AsRef<Path>) -> Result<(HypergraphStore, SyncManifest)> {
    let raw = fs::read_to_string(path)?;
    let root = JsonValue::parse(&raw)?;
    let mut store = HypergraphStore::new();
    let mut manifest = SyncManifest::default();
    let mut id_map: BTreeMap<u64, NodeId> = BTreeMap::new();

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

            if let Some(loc) = item.field("source_loc").and_then(JsonValue::as_str) {
                draft = draft.with_source_loc(loc);
            }
            if let Some(comp) = item.field("complexity").and_then(JsonValue::as_u64) {
                draft = draft.with_complexity(comp as u32);
            }
            if let Some(ps) = item.field("project_scope").and_then(JsonValue::as_str) {
                draft = draft.with_project_scope(ps);
            }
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
                if let Some(uri) = item.field("resource_uri").and_then(JsonValue::as_str) {
                    node.resource_uri = Some(uri.to_string());
                }
                if let Some(ot) = item.field("okf_type").and_then(JsonValue::as_str) {
                    node.okf_type = Some(ot.to_string());
                }
                if let Some(JsonValue::Object(extra)) = item.field("extra_frontmatter") {
                    for (k, v) in extra {
                        if let Some(s) = v.as_str() {
                            node.extra_frontmatter.insert(k.clone(), s.to_string());
                        }
                    }
                }
                if let Some(acc) = item.field("access") {
                    let owner = acc
                        .field("owner")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let visibility = AccessVisibility::parse(
                        acc.field("visibility")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("public"),
                    );
                    let allowed_agents: BTreeSet<String> =
                        extract_str_array(acc.field("allowed_agents"))
                            .into_iter()
                            .collect();
                    node.access = AccessPolicy {
                        owner,
                        visibility,
                        allowed_agents,
                    };
                }
                if let Some(exp) = item.field("expires_at").and_then(JsonValue::as_u64) {
                    node.expires_at = Some(Timestamp(exp));
                }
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
                if let Some(cid) = item.field("community_id").and_then(JsonValue::as_u64) {
                    node.community_id = Some(cid);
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
                if let Some(cat_str) = item.field("memory_category").and_then(JsonValue::as_str) {
                    node.memory_category = crate::model::MemoryCategory::parse(cat_str);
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

    if let Some(eps) = root.field("episodes").and_then(JsonValue::as_array) {
        for ep in eps {
            let outcome = match ep
                .field("outcome")
                .and_then(JsonValue::as_str)
                .unwrap_or("success")
            {
                "failure" => EpisodeOutcome::Failure,
                "partial" => EpisodeOutcome::Partial,
                _ => EpisodeOutcome::Success,
            };
            store.push_episode(EpisodeRecord {
                id: EpisodeId(0),
                timestamp: Timestamp(
                    ep.field("timestamp")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                ),
                query: ep
                    .field("query")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                context_tags: extract_str_array(ep.field("context_tags")),
                retrieved_nodes: map_id_array(ep.field("retrieved_nodes"), &id_map),
                useful_nodes: map_id_array(ep.field("useful_nodes"), &id_map),
                action_sequence: extract_str_array(ep.field("action_sequence")),
                invoked_procedures: map_id_array(ep.field("invoked_procedures"), &id_map),
                outcome,
                efficiency: ep
                    .field("efficiency")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.8),
                error_note: ep
                    .field("error_note")
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string),
            });
        }
    }

    if let Some(logs) = root.field("operation_log").and_then(JsonValue::as_array) {
        for entry in logs {
            store.record_log(
                Timestamp(
                    entry
                        .field("timestamp")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                ),
                entry
                    .field("op")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("op"),
                entry
                    .field("title")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
                entry
                    .field("summary")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            );
        }
    }

    if let Some(unres) = root.field("unresolved_links").and_then(JsonValue::as_array) {
        for u in unres {
            if let (Some(src), Some(target)) = (
                u.field("source").and_then(JsonValue::as_u64),
                u.field("target").and_then(JsonValue::as_str),
            ) && let Some(&mapped) = id_map.get(&src)
            {
                store.record_unresolved_link(mapped, target);
            }
        }
    }

    if let Some(insts) = root.field("instincts").and_then(JsonValue::as_array) {
        for item in insts {
            let id = item
                .field("id")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            if id.is_empty() {
                continue;
            }
            let observed_projects: BTreeSet<String> =
                extract_str_array(item.field("observed_projects"))
                    .into_iter()
                    .collect();
            let evolved_skill = item
                .field("evolved_skill")
                .and_then(JsonValue::as_u64)
                .and_then(|old| id_map.get(&old).copied());
            store.upsert_instinct(Instinct {
                id,
                domain: item
                    .field("domain")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("general")
                    .to_string(),
                trigger: item
                    .field("trigger")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                action: item
                    .field("action")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                scope: InstinctScope::parse(
                    item.field("scope")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("global"),
                ),
                confidence: item
                    .field("confidence")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.45),
                observations: item
                    .field("observations")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(1) as u32,
                contradictions: item
                    .field("contradictions")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as u32,
                observed_projects,
                last_seen: Timestamp(
                    item.field("last_seen")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                ),
                evolved_skill,
            });
        }
    }

    if let Some(arr) = root.field("rejected_edits").and_then(JsonValue::as_array) {
        for item in arr {
            let Some(fp) = item.field("fingerprint").and_then(JsonValue::as_str) else {
                continue;
            };
            let old_sid = item
                .field("skill_id")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            let mapped_sid = id_map.get(&old_sid).copied().unwrap_or(NodeId(old_sid));
            store.record_rejected_edit(RejectedEdit {
                fingerprint: fp.to_string(),
                skill_id: mapped_sid,
                patch_summary: item
                    .field("patch_summary")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                reason: item
                    .field("reason")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                failing_cases: extract_str_array(item.field("failing_cases")),
                rejected_at: Timestamp(
                    item.field("rejected_at")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                ),
            });
        }
    }

    if let Some(arr) = root.field("core_blocks").and_then(JsonValue::as_array) {
        for item in arr {
            let Some(label) = item.field("label").and_then(JsonValue::as_str) else {
                continue;
            };
            let shared_agents: BTreeSet<String> = extract_str_array(item.field("shared_agents"))
                .into_iter()
                .collect();
            store.upsert_block(CoreMemoryBlock {
                label: label.to_string(),
                description: item
                    .field("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                value: item
                    .field("value")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                limit_chars: item
                    .field("limit_chars")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(2_000) as usize,
                pinned: item
                    .field("pinned")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true),
                read_only: item
                    .field("read_only")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false),
                owner: item
                    .field("owner")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("system")
                    .to_string(),
                visibility: BlockVisibility::parse(
                    item.field("visibility")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("public"),
                ),
                shared_agents,
                version: item
                    .field("version")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(1),
                updated_at: Timestamp(
                    item.field("updated_at")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                ),
            });
        }
    }

    if let Some(ont_val) = root.field("ontology")
        && let Ok(ont) = OntologySchema::from_json(ont_val)
    {
        store.set_ontology(ont);
    }

    if let Some(arr) = root.field("evolution_ledger").and_then(JsonValue::as_array) {
        for item in arr {
            let id = item.field("id").and_then(JsonValue::as_u64).unwrap_or(0);
            if id == 0 {
                continue;
            }
            let triggering_episodes = item
                .field("triggering_episodes")
                .and_then(JsonValue::as_array)
                .map_or_default(|a| a.iter().filter_map(JsonValue::as_u64).collect());
            store.evolution_ledger_mut().push_restored(MutationRecord {
                id,
                timestamp: Timestamp(
                    item.field("timestamp")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                ),
                parent_hash: item
                    .field("parent_hash")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("genesis")
                    .to_string(),
                content_hash: item
                    .field("content_hash")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                target: MutationTarget::parse_canonical(
                    item.field("target")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("retrieval_weights"),
                ),
                kind: item
                    .field("kind")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("mutation")
                    .to_string(),
                rationale: item
                    .field("rationale")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                before_snapshot: item
                    .field("before_snapshot")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                after_snapshot: item
                    .field("after_snapshot")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                triggering_episodes,
                eval_lift: item
                    .field("eval_lift")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0),
                mcnemar_p: item.field("mcnemar_p").and_then(JsonValue::as_f64),
                status: ApprovalStatus::parse(
                    item.field("status")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("auto_committed"),
                ),
            });
        }
    }

    if let Some(arr) = root.field("dialectic_model").and_then(JsonValue::as_array) {
        for item in arr {
            let Some(slot) = item.field("slot").and_then(JsonValue::as_str) else {
                continue;
            };
            let b = item
                .field("belief")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.7);
            let d = item
                .field("disbelief")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.05);
            let u = item
                .field("uncertainty")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.25);
            let base = item
                .field("base_rate")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.5);
            store
                .dialectic_model_mut()
                .insert_restored(PreferenceEntry {
                    slot: slot.to_string(),
                    statement: item
                        .field("statement")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string(),
                    opinion: Opinion::new(b, d, u, base),
                    evidence_count: item
                        .field("evidence_count")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(1) as u32,
                    contradiction_count: item
                        .field("contradiction_count")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32,
                    is_user_preference: item
                        .field("is_user_preference")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(true),
                    updated_at: Timestamp(
                        item.field("updated_at")
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0),
                    ),
                });
        }
    }

    if let Some(JsonValue::Object(td)) = root.field("tool_descriptions") {
        for (tool, desc) in td {
            if let Some(s) = desc.as_str() {
                store.set_tool_description(tool.clone(), s.to_string());
            }
        }
    }

    if let Some(cp) = root.field("corpus_profile") {
        let mut hub_stopwords = BTreeSet::new();
        if let Some(arr) = cp.field("hub_stopwords").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let clean = s.trim().to_ascii_lowercase();
                    if !clean.is_empty() {
                        hub_stopwords.insert(clean);
                    }
                }
            }
        }
        let recommended_relevance_budget_q = cp
            .field("recommended_relevance_budget_q")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as usize;
        let recommended_hnsw_ef_search = cp
            .field("recommended_hnsw_ef_search")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as usize;
        let corpus_archetype = cp
            .field("corpus_archetype")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let profile = CorpusProfile {
            hub_stopwords,
            recommended_relevance_budget_q,
            recommended_hnsw_ef_search,
            corpus_archetype,
        };
        if !profile.is_empty() {
            store.set_corpus_profile(profile);
        }
    }

    if let Some(gov_val) = root.field("governance")
        && let Some(mut gov) = GovernanceRegistry::from_json(gov_val)
    {
        for envs in gov.publications.values_mut() {
            for env in envs.iter_mut() {
                if let Some(&mapped) = id_map.get(&env.node_id.raw()) {
                    env.node_id = mapped;
                }
            }
        }
        store.set_governance(gov);
    }

    if let Some(JsonValue::Object(map)) = root.field("sync_manifest") {
        for (rel, val) in map {
            if let (Some(hash_hex), Some(old_nid)) = (
                val.field("hash").and_then(JsonValue::as_str),
                val.field("node").and_then(JsonValue::as_u64),
            ) && let (Ok(hash), Some(&mapped)) =
                (u64::from_str_radix(hash_hex, 16), id_map.get(&old_nid))
            {
                manifest.entries.insert(rel.clone(), (hash, mapped));
            }
        }
    }

    Ok((store, manifest))
}

fn map_id_array(val: Option<&JsonValue>, id_map: &BTreeMap<u64, NodeId>) -> Vec<NodeId> {
    val.and_then(JsonValue::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(JsonValue::as_u64)
            .filter_map(|old| id_map.get(&old).copied())
            .collect()
    })
}

pub(crate) fn extract_str_array(val: Option<&JsonValue>) -> Vec<String> {
    val.and_then(JsonValue::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect()
    })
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

pub(crate) fn parse_status(s: &str) -> NodeStatus {
    match s {
        "candidate" => NodeStatus::Candidate,
        "superseded" => NodeStatus::Superseded,
        "disputed" => NodeStatus::Disputed,
        "archived" => NodeStatus::Archived,
        _ => NodeStatus::Active,
    }
}

pub(crate) fn parse_edge_kind(s: &str) -> EdgeKind {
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
        "code_imports" => EdgeKind::CodeImports,
        "code_defines" => EdgeKind::CodeDefines,
        "code_calls" => EdgeKind::CodeCalls,
        "code_extends" => EdgeKind::CodeExtends,
        "schema_references" => EdgeKind::SchemaReferences,
        "demonstrates" => EdgeKind::Demonstrates,
        "doc_drifts_from" => EdgeKind::DocDriftsFrom,
        "contains_passage" => EdgeKind::ContainsPassage,
        "next_passage" => EdgeKind::NextPassage,
        "mentions_entity" => EdgeKind::MentionsEntity,
        _ => EdgeKind::WikiLink,
    }
}

pub(crate) fn parse_role(s: &str) -> ParticipantRole {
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
