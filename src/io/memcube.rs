//! Governed Portable `MemCube` Knowledge Containers (`MemTensor/MemOS`-inspired, pure `std` Rust).
//!
//! Packages an ACL-filtered, TTL-bounded subgraph (nodes, hyperedges, Core Memory Blocks, and
//! domain ontology) into a self-contained `.memcube.json` file with:
//! - Deterministic 64-bit FNV-1a integrity checksum (rejects tampered cubes on mount)
//! - Cube-level & node-level RBAC visibility (`Public`, `Shared`, `Private`)
//! - Explicit Time-To-Live expiration checks (`expires_at`)
//! - Mandatory `AgentShield` screening blocking poisoned nodes/blocks before ingestion
//! - Formal AGM `retain_node` merging on [`mount_memcube`] so incoming facts revise beliefs cleanly

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Result, WikiError};
use crate::evolve::{SecuritySeverity, scan_text_security};
use crate::graph::{HypergraphStore, retain_node};
use crate::io::json::JsonValue;
use crate::io::persistence::{
    extract_str_array, parse_edge_kind, parse_kind, parse_node_id, parse_role, parse_trust,
};
use crate::model::{
    AccessPolicy, AccessVisibility, BiTemporal, BlockVisibility, ClaimKey, CoreMemoryBlock,
    NodeDraft, NodeId, NodeStatus, OntologySchema, Opinion, Participant, Timestamp,
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Configuration for exporting a governed [`MemCubeMetadata`] container.
#[derive(Debug, Clone)]
pub struct MemCubeExportConfig {
    /// Stable portable container identifier (e.g. `"billing_runbooks_v1"`).
    pub cube_id: String,
    /// Owning agent or team identifier.
    pub owner: String,
    /// Container-level visibility (`Public`, `Shared`, `Private`).
    pub visibility: AccessVisibility,
    /// Authorized peer agents when `visibility == AccessVisibility::Shared`.
    pub allowed_agents: BTreeSet<String>,
    /// Optional tag filter selecting only nodes carrying this tag.
    pub filter_tag: Option<String>,
    /// Optional project-scope filter selecting only nodes in this project.
    pub filter_project: Option<String>,
    /// Requesting agent identity controlling which private/shared source nodes can be exported.
    pub exporting_agent: Option<String>,
    /// Include readable Core Memory Blocks inside the exported cube.
    pub include_blocks: bool,
    /// Include the store's active domain ontology inside the exported cube.
    pub include_ontology: bool,
    /// Optional cube-level TTL expiration timestamp.
    pub expires_at: Option<Timestamp>,
    /// Human-readable lineage/provenance note (e.g. `"repo:acme/billing"`).
    pub provenance: String,
    /// Logical export timestamp.
    pub now: Timestamp,
}

impl Default for MemCubeExportConfig {
    fn default() -> Self {
        Self {
            cube_id: "default_cube".to_string(),
            owner: "system".to_string(),
            visibility: AccessVisibility::Public,
            allowed_agents: BTreeSet::new(),
            filter_tag: None,
            filter_project: None,
            exporting_agent: None,
            include_blocks: true,
            include_ontology: true,
            expires_at: None,
            provenance: "agent_wiki_rs".to_string(),
            now: Timestamp(0),
        }
    }
}

/// Verified metadata header of a portable `.memcube.json` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemCubeMetadata {
    /// Cube identifier.
    pub cube_id: String,
    /// Container schema version (`1`).
    pub schema_version: u32,
    /// Owning agent or team.
    pub owner: String,
    /// Container-level RBAC visibility.
    pub visibility: AccessVisibility,
    /// Peer agents allowed when `Shared`.
    pub allowed_agents: BTreeSet<String>,
    /// Creation timestamp.
    pub created_at: Timestamp,
    /// Optional container TTL expiration timestamp.
    pub expires_at: Option<Timestamp>,
    /// Provenance/lineage string.
    pub provenance: String,
    /// Verified FNV-1a checksum hex digest.
    pub checksum: String,
    /// Number of nodes inside the container.
    pub node_count: usize,
    /// Number of hyperedges inside the container.
    pub edge_count: usize,
    /// Number of Core Memory Blocks inside the container.
    pub block_count: usize,
}

/// Summary returned by [`export_memcube`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemCubeExportReport {
    /// Destination file path written atomically.
    pub path: PathBuf,
    /// Verified cube metadata header.
    pub metadata: MemCubeMetadata,
    /// Total file size in bytes.
    pub bytes_written: usize,
}

/// Summary returned by [`mount_memcube`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemCubeMountReport {
    /// Mounted cube identifier.
    pub cube_id: String,
    /// Number of newly inserted nodes retained via AGM into the target store.
    pub nodes_mounted: usize,
    /// Number of existing non-claim nodes cleanly superseded by updated versions from this cube.
    pub nodes_updated: usize,
    /// Number of byte-identical existing nodes skipped cleanly (idempotent re-mount).
    pub nodes_unchanged: usize,
    /// Number of newly wired hyperedges between mounted nodes.
    pub edges_mounted: usize,
    /// Number of newly inserted or updated Core Memory Blocks mounted.
    pub blocks_mounted: usize,
    /// Number of ontology types merged.
    pub ontology_types_merged: usize,
    /// Number of poisoned nodes or blocks blocked by `AgentShield`.
    pub security_blocked: usize,
}

/// Exports a governed, checksummed `.memcube.json` container atomically to `out_path`.
pub fn export_memcube(
    store: &HypergraphStore,
    cfg: &MemCubeExportConfig,
    out_path: impl AsRef<Path>,
) -> Result<MemCubeExportReport> {
    let tag_filter = cfg.filter_tag.as_deref().map(str::to_ascii_lowercase);
    let proj_filter = cfg.filter_project.as_deref().map(str::to_ascii_lowercase);

    let mut exported_ids = BTreeSet::new();
    let mut node_vals = Vec::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active
            || node.is_expired_at(cfg.now)
            || store.governance().is_node_revoked(node.id)
        {
            continue;
        }
        if !node.access.can_read(cfg.exporting_agent.as_deref()) {
            continue;
        }
        if let Some(ref tf) = tag_filter
            && !node.tags.iter().any(|t| t == tf)
        {
            continue;
        }
        if let Some(ref pf) = proj_filter
            && node.project_scope.as_deref() != Some(pf.as_str())
        {
            continue;
        }
        exported_ids.insert(node.id);
        node_vals.push(encode_cube_node(node));
    }

    let mut edge_vals = Vec::new();
    for edge in store.edges() {
        if edge
            .participants
            .iter()
            .all(|p| exported_ids.contains(&p.node))
        {
            let parts = edge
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
            edge_vals.push(JsonValue::object(vec![
                ("kind", JsonValue::String(edge.kind.as_str().to_string())),
                ("label", JsonValue::String(edge.label.clone())),
                ("participants", JsonValue::Array(parts)),
                ("base_weight", JsonValue::Number(edge.base_weight)),
                (
                    "valid_from",
                    JsonValue::Number(edge.temporal.valid_from.raw() as f64),
                ),
            ]));
        }
    }

    let mut block_vals = Vec::new();
    if cfg.include_blocks {
        for b in store.core_blocks().values() {
            if !b.can_read(cfg.exporting_agent.as_deref()) {
                continue;
            }
            block_vals.push(JsonValue::object(vec![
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
            ]));
        }
    }

    let mut payload_fields = vec![
        ("nodes", JsonValue::Array(node_vals)),
        ("edges", JsonValue::Array(edge_vals)),
        ("core_blocks", JsonValue::Array(block_vals)),
    ];
    if cfg.include_ontology && !store.ontology().is_empty() {
        payload_fields.push(("ontology", store.ontology().to_json()));
    }
    if !store.governance().is_empty() {
        let envelopes: Vec<JsonValue> = exported_ids
            .iter()
            .filter_map(|&nid| store.governance().publication_for_node(nid))
            .filter(|env| {
                !store
                    .governance()
                    .is_revoked(&env.logical_id, Some(env.version))
            })
            .map(crate::evolve::SkillPublicationEnvelope::to_json)
            .collect();
        if !envelopes.is_empty() {
            payload_fields.push(("governance_envelopes", JsonValue::Array(envelopes)));
            payload_fields.push((
                "transparency_root",
                JsonValue::String(crate::io::crypto_log::hash_to_hex(
                    &store.governance().transparency_log.root_hash(),
                )),
            ));
        }
    }
    let payload = JsonValue::object(payload_fields);
    let payload_str = payload.to_json_string();
    let checksum = format!("{:016x}", fnv1a_64(payload_str.as_bytes()));

    let mut header_fields = vec![
        ("cube_id", JsonValue::String(cfg.cube_id.clone())),
        ("schema_version", JsonValue::Number(1.0)),
        (
            "owner",
            JsonValue::String(cfg.owner.trim().to_ascii_lowercase()),
        ),
        (
            "visibility",
            JsonValue::String(cfg.visibility.as_str().to_string()),
        ),
        (
            "allowed_agents",
            JsonValue::Array(
                cfg.allowed_agents
                    .iter()
                    .map(|a| JsonValue::String(a.trim().to_ascii_lowercase()))
                    .collect(),
            ),
        ),
        ("created_at", JsonValue::Number(cfg.now.raw() as f64)),
        ("provenance", JsonValue::String(cfg.provenance.clone())),
        ("checksum", JsonValue::String(checksum.clone())),
    ];
    if let Some(exp) = cfg.expires_at {
        header_fields.push(("expires_at", JsonValue::Number(exp.raw() as f64)));
    }

    let root = JsonValue::object(vec![
        ("header", JsonValue::object(header_fields)),
        ("payload", payload),
    ]);
    let json_text = root.to_json_string();
    let target = out_path.as_ref();
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = target.with_file_name(format!(
        "{}.tmp.{}",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("cube.memcube.json"),
        std::process::id()
    ));
    fs::write(&tmp, &json_text)?;
    fs::rename(&tmp, target)?;

    let metadata = MemCubeMetadata {
        cube_id: cfg.cube_id.clone(),
        schema_version: 1,
        owner: cfg.owner.trim().to_ascii_lowercase(),
        visibility: cfg.visibility,
        allowed_agents: cfg
            .allowed_agents
            .iter()
            .map(|a| a.trim().to_ascii_lowercase())
            .collect(),
        created_at: cfg.now,
        expires_at: cfg.expires_at,
        provenance: cfg.provenance.clone(),
        checksum,
        node_count: exported_ids.len(),
        edge_count: root
            .field("payload")
            .and_then(|p| p.field("edges"))
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
        block_count: root
            .field("payload")
            .and_then(|p| p.field("core_blocks"))
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
    };

    Ok(MemCubeExportReport {
        path: target.to_path_buf(),
        metadata,
        bytes_written: json_text.len(),
    })
}

/// Inspects and integrity-verifies a `.memcube.json` file without modifying any store.
pub fn inspect_memcube(path: impl AsRef<Path>) -> Result<MemCubeMetadata> {
    let raw = fs::read_to_string(path)?;
    let root = JsonValue::parse(&raw)?;
    let (meta, _) = verify_and_extract_cube(&root)?;
    Ok(meta)
}

/// Verifies integrity, TTL, RBAC ACL, and `AgentShield` safety, then mounts a `.memcube.json`
/// container into `store` via formal AGM belief revision.
pub fn mount_memcube(
    store: &mut HypergraphStore,
    path: impl AsRef<Path>,
    requesting_agent: Option<&str>,
    now: Timestamp,
) -> Result<MemCubeMountReport> {
    let raw = fs::read_to_string(path)?;
    let root = JsonValue::parse(&raw)?;
    let (meta, payload) = verify_and_extract_cube(&root)?;

    // 1. Cube-level TTL gate.
    if let Some(exp) = meta.expires_at
        && now.raw() >= exp.raw()
    {
        return Err(WikiError::InvalidInput(format!(
            "MemCube '{}' expired at t={} (now=t={})",
            meta.cube_id,
            exp.raw(),
            now.raw()
        )));
    }

    // 2. Cube-level RBAC ACL gate.
    let cube_policy = AccessPolicy {
        owner: meta.owner.clone(),
        visibility: meta.visibility,
        allowed_agents: meta.allowed_agents.clone(),
    };
    if !cube_policy.can_read(requesting_agent) {
        return Err(WikiError::InvalidInput(format!(
            "access denied: agent {:?} cannot mount {:?} MemCube '{}'",
            requesting_agent, meta.visibility, meta.cube_id
        )));
    }

    let mut report = MemCubeMountReport {
        cube_id: meta.cube_id.clone(),
        ..MemCubeMountReport::default()
    };
    let mut id_map: BTreeMap<u64, NodeId> = BTreeMap::new();

    // Pre-index existing active nodes by `(kind, lower_title, source_loc, project_scope)` for
    // idempotent re-mounting so mounting the same MemCube repeatedly never creates duplicate nodes!
    let mut existing_index: BTreeMap<
        (
            crate::model::NodeKind,
            String,
            Option<String>,
            Option<String>,
        ),
        NodeId,
    > = BTreeMap::new();
    for n in store.nodes() {
        if n.status == NodeStatus::Active {
            existing_index.insert(
                (
                    n.kind,
                    n.title.to_ascii_lowercase(),
                    n.source_loc.clone(),
                    n.project_scope.clone(),
                ),
                n.id,
            );
        }
    }

    // 3. Mount nodes through AgentShield + idempotent dedup + AGM belief revision!
    if let Some(nodes) = payload.field("nodes").and_then(JsonValue::as_array) {
        for item in nodes {
            let old_id = item.field("id").and_then(JsonValue::as_u64).unwrap_or(0);
            let title = item
                .field("title")
                .and_then(JsonValue::as_str)
                .unwrap_or("Untitled")
                .to_string();
            let body = item
                .field("body")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();

            let findings =
                scan_text_security(&format!("memcube://{}/{}", meta.cube_id, title), &body);
            if findings.iter().any(|f| {
                matches!(
                    f.severity,
                    SecuritySeverity::Critical | SecuritySeverity::High
                )
            }) {
                report.security_blocked += 1;
                continue;
            }

            let kind = parse_kind(
                item.field("kind")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("fact"),
            );
            let trust = parse_trust(
                item.field("trust")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("agent_observed"),
            );
            let valid_from = Timestamp(
                item.field("valid_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(now.raw()),
            );

            let mut draft = NodeDraft::new(kind, title, body, now)
                .with_valid_from(valid_from)
                .with_trust(trust, 0.88)
                .with_tags(extract_str_array(item.field("tags")))
                .with_triggers(extract_str_array(item.field("triggers")))
                .with_workflow_steps(extract_str_array(item.field("workflow_steps")));

            if let Some(d) = item.field("digest").and_then(JsonValue::as_str) {
                draft = draft.with_digest(d);
            }
            if let Some(loc) = item.field("source_loc").and_then(JsonValue::as_str) {
                draft = draft.with_source_loc(loc);
            }
            if let Some(ps) = item.field("project_scope").and_then(JsonValue::as_str) {
                draft = draft.with_project_scope(ps);
            }
            if let Some(uri) = item.field("resource_uri").and_then(JsonValue::as_str) {
                draft = draft.with_resource_uri(uri);
            }
            if let Some(ot) = item.field("okf_type").and_then(JsonValue::as_str) {
                draft = draft.with_okf_type(ot);
            }
            if let Some(exp) = item.field("expires_at").and_then(JsonValue::as_u64) {
                draft = draft.with_ttl(Timestamp(exp));
            }
            if let Some(acc) = item.field("access") {
                draft = draft.with_access(AccessPolicy {
                    owner: acc
                        .field("owner")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string(),
                    visibility: AccessVisibility::parse(
                        acc.field("visibility")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("public"),
                    ),
                    allowed_agents: extract_str_array(acc.field("allowed_agents"))
                        .into_iter()
                        .collect(),
                });
            }
            if let Some(JsonValue::Object(extra)) = item.field("extra_frontmatter") {
                let mut map = BTreeMap::new();
                for (k, v) in extra {
                    if let Some(s) = v.as_str() {
                        map.insert(k.clone(), s.to_string());
                    }
                }
                draft = draft.with_extra_frontmatter(map);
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

            let dedup_key = (
                draft.kind,
                draft.title.to_ascii_lowercase(),
                draft.source_loc.clone(),
                draft.project_scope.clone(),
            );
            let existing_match = existing_index.get(&dedup_key).copied();
            if let Some(existing_id) = existing_match
                && let Some(existing_node) = store.node(existing_id)
                && existing_node.content.full == draft.body
            {
                if old_id > 0 {
                    id_map.insert(old_id, existing_id);
                }
                report.nodes_unchanged += 1;
                continue;
            }

            let is_non_claim_update = existing_match.is_some() && draft.claim_key.is_none();
            let out = retain_node(store, draft)?;
            if is_non_claim_update
                && let Some(stale_id) = existing_match
                && stale_id != out.node_id
            {
                if let Some(stale) = store.node_mut(stale_id) {
                    stale.status = NodeStatus::Superseded;
                    stale.temporal.close_valid(now);
                    stale.temporal.close_tx(now);
                }
                let _ = store.add_hyperedge(
                    crate::model::EdgeKind::Supersedes,
                    format!("memcube_update:{}", meta.cube_id),
                    vec![
                        Participant::new(out.node_id, crate::model::ParticipantRole::Source),
                        Participant::new(stale_id, crate::model::ParticipantRole::Object),
                    ],
                    1.0,
                    Opinion::default(),
                    BiTemporal::new(now, now),
                );
                report.nodes_updated += 1;
            } else {
                report.nodes_mounted += 1;
            }
            existing_index.insert(dedup_key, out.node_id);
            if old_id > 0 {
                id_map.insert(old_id, out.node_id);
            }
        }
    }

    // 4. Rewire hyperedges between mounted nodes (deduplicating identical active edges).
    let mut existing_edges: BTreeSet<(crate::model::EdgeKind, String, Vec<NodeId>)> =
        BTreeSet::new();
    for e in store.edges() {
        let mut p_ids: Vec<NodeId> = e.participants.iter().map(|p| p.node).collect();
        p_ids.sort_unstable();
        existing_edges.insert((e.kind, e.label.clone(), p_ids));
    }
    if let Some(edges) = payload.field("edges").and_then(JsonValue::as_array) {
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
            let valid_from = Timestamp(
                item.field("valid_from")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(now.raw()),
            );
            let mut participants = Vec::new();
            if let Some(arr) = item.field("participants").and_then(JsonValue::as_array) {
                for p in arr {
                    if let Some(old_n) = p.field("node").and_then(parse_node_id)
                        && let Some(&mapped) = id_map.get(&old_n.raw())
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
            if participants.len() >= 2 {
                let mut p_ids: Vec<NodeId> = participants.iter().map(|p| p.node).collect();
                p_ids.sort_unstable();
                let edge_sig = (kind, label.clone(), p_ids);
                if existing_edges.contains(&edge_sig) {
                    continue;
                }
                if store
                    .add_hyperedge(
                        kind,
                        label,
                        participants,
                        base_weight,
                        Opinion::default(),
                        BiTemporal::new(valid_from, now),
                    )
                    .is_ok()
                {
                    existing_edges.insert(edge_sig);
                    report.edges_mounted += 1;
                }
            }
        }
    }

    // 5. Mount Core Memory Blocks (screened by AgentShield).
    if let Some(blocks) = payload.field("core_blocks").and_then(JsonValue::as_array) {
        for item in blocks {
            let Some(label) = item.field("label").and_then(JsonValue::as_str) else {
                continue;
            };
            let value = item
                .field("value")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let findings =
                scan_text_security(&format!("memcube://{}/block/{label}", meta.cube_id), value);
            if findings.iter().any(|f| {
                matches!(
                    f.severity,
                    SecuritySeverity::Critical | SecuritySeverity::High
                )
            }) {
                report.security_blocked += 1;
                continue;
            }
            let incoming_limit = item
                .field("limit_chars")
                .and_then(JsonValue::as_u64)
                .unwrap_or(2_000) as usize;
            let incoming_pinned = item
                .field("pinned")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let incoming_read_only = item
                .field("read_only")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            if let Some(existing_block) = store.block(label)
                && existing_block.value == value
                && existing_block.limit_chars == incoming_limit
                && existing_block.pinned == incoming_pinned
                && existing_block.read_only == incoming_read_only
            {
                continue;
            }
            let next_version = store
                .block(label)
                .map_or(1, |b| b.version.saturating_add(1));
            store.upsert_block(CoreMemoryBlock {
                label: label.to_string(),
                description: item
                    .field("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                value: value.to_string(),
                limit_chars: incoming_limit,
                pinned: incoming_pinned,
                read_only: incoming_read_only,
                owner: item
                    .field("owner")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(&meta.owner)
                    .to_string(),
                visibility: BlockVisibility::parse(
                    item.field("visibility")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("public"),
                ),
                shared_agents: extract_str_array(item.field("shared_agents"))
                    .into_iter()
                    .collect(),
                version: next_version,
                updated_at: now,
            });
            report.blocks_mounted += 1;
        }
    }

    // 6. Merge domain ontology if bundled.
    if let Some(ont_val) = payload.field("ontology")
        && let Ok(incoming_ont) = OntologySchema::from_json(ont_val)
    {
        let mut merged = store.ontology().clone();
        if merged.name.is_empty() {
            merged.name = incoming_ont.name;
        }
        for (_, ty) in incoming_ont.types {
            merged.add_type(ty);
            report.ontology_types_merged += 1;
        }
        for rel in incoming_ont.allowed_relations {
            if !merged.allowed_relations.contains(&rel) {
                merged.add_relation(rel);
            }
        }
        store.set_ontology(merged);
    }

    store.record_log(
        now,
        "memcube-mount",
        &meta.cube_id,
        format!(
            "mounted nodes={}, edges={}, blocks={}, ontology_types={}, blocked={}",
            report.nodes_mounted,
            report.edges_mounted,
            report.blocks_mounted,
            report.ontology_types_merged,
            report.security_blocked
        ),
    );

    Ok(report)
}

fn verify_and_extract_cube(root: &JsonValue) -> Result<(MemCubeMetadata, &JsonValue)> {
    let header = root
        .field("header")
        .ok_or_else(|| WikiError::Parse("MemCube missing 'header'".to_string()))?;
    let payload = root
        .field("payload")
        .ok_or_else(|| WikiError::Parse("MemCube missing 'payload'".to_string()))?;

    let expected_sum = header
        .field("checksum")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| WikiError::Parse("MemCube header missing 'checksum'".to_string()))?;
    let actual_sum = format!("{:016x}", fnv1a_64(payload.to_json_string().as_bytes()));
    if actual_sum != expected_sum {
        return Err(WikiError::Parse(format!(
            "MemCube integrity checksum mismatch: expected {expected_sum}, got {actual_sum}"
        )));
    }

    let meta = MemCubeMetadata {
        cube_id: header
            .field("cube_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("unnamed")
            .to_string(),
        schema_version: header
            .field("schema_version")
            .and_then(JsonValue::as_u64)
            .unwrap_or(1) as u32,
        owner: header
            .field("owner")
            .and_then(JsonValue::as_str)
            .unwrap_or("system")
            .to_string(),
        visibility: AccessVisibility::parse(
            header
                .field("visibility")
                .and_then(JsonValue::as_str)
                .unwrap_or("public"),
        ),
        allowed_agents: extract_str_array(header.field("allowed_agents"))
            .into_iter()
            .collect(),
        created_at: Timestamp(
            header
                .field("created_at")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        ),
        expires_at: header
            .field("expires_at")
            .and_then(JsonValue::as_u64)
            .map(Timestamp),
        provenance: header
            .field("provenance")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        checksum: expected_sum.to_string(),
        node_count: payload
            .field("nodes")
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
        edge_count: payload
            .field("edges")
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
        block_count: payload
            .field("core_blocks")
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
    };
    Ok((meta, payload))
}

fn encode_cube_node(n: &crate::model::Node) -> JsonValue {
    let mut fields = vec![
        ("id", JsonValue::Number(n.id.raw() as f64)),
        ("kind", JsonValue::String(n.kind.as_str().to_string())),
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
        (
            "valid_from",
            JsonValue::Number(n.temporal.valid_from.raw() as f64),
        ),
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
    if let Some(ref loc) = n.source_loc {
        fields.push(("source_loc", JsonValue::String(loc.clone())));
    }
    if let Some(ref ps) = n.project_scope {
        fields.push(("project_scope", JsonValue::String(ps.clone())));
    }
    if let Some(ref uri) = n.resource_uri {
        fields.push(("resource_uri", JsonValue::String(uri.clone())));
    }
    if let Some(ref ot) = n.okf_type {
        fields.push(("okf_type", JsonValue::String(ot.clone())));
    }
    if let Some(exp) = n.expires_at {
        fields.push(("expires_at", JsonValue::Number(exp.raw() as f64)));
    }
    if !n.extra_frontmatter.is_empty() {
        let map: BTreeMap<String, JsonValue> = n
            .extra_frontmatter
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::String(v.clone())))
            .collect();
        fields.push(("extra_frontmatter", JsonValue::Object(map)));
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
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeKind, SourceTrust};

    #[test]
    fn memcube_enforces_checksum_acl_ttl_and_roundtrips_cleanly() {
        let dir = std::env::temp_dir().join(format!("agent_wiki_cube_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cube_path = dir.join("team.memcube.json");

        let mut src = HypergraphStore::new();
        let _ = retain_node(
            &mut src,
            NodeDraft::new(
                NodeKind::Skill,
                "Canary Deploy",
                "Roll out to 5% traffic and check p99 latency.",
                Timestamp(100),
            )
            .with_tags(["deploy"])
            .with_trust(SourceTrust::VerifiedTest, 0.96),
        )
        .expect("retain");

        let mut allowed = BTreeSet::new();
        allowed.insert("agent_b".to_string());
        let exp = export_memcube(
            &src,
            &MemCubeExportConfig {
                cube_id: "deploy_pack".to_string(),
                owner: "agent_a".to_string(),
                visibility: AccessVisibility::Shared,
                allowed_agents: allowed,
                expires_at: Some(Timestamp(500)),
                now: Timestamp(100),
                ..MemCubeExportConfig::default()
            },
            &cube_path,
        )
        .expect("export");
        assert_eq!(exp.metadata.node_count, 1);

        // Unauthorized agent_c is rejected!
        let mut dst = HypergraphStore::new();
        assert!(mount_memcube(&mut dst, &cube_path, Some("agent_c"), Timestamp(150)).is_err());

        // Expired timestamp (t=600 >= 500) is rejected!
        assert!(mount_memcube(&mut dst, &cube_path, Some("agent_b"), Timestamp(600)).is_err());

        // Authorized agent_b within TTL succeeds cleanly!
        let mounted =
            mount_memcube(&mut dst, &cube_path, Some("agent_b"), Timestamp(200)).expect("mount");
        assert_eq!(mounted.nodes_mounted, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
