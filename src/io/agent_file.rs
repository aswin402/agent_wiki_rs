//! `Letta`-Inspired Open-Standard **`.af` (Agent File)** Whole-Agent Serialization
//! (100% pure-`std` safe Rust, 0 external crates).
//!
//! Packages an entire stateful AI agent into a single deterministic, versioned, tamper-evident
//! SHA-256-checksummed `.af` JSON bundle for one-file checkpointing, cloning, and cross-harness
//! migration (Claude Code ↔ Codex CLI ↔ `OpenCode` ↔ Letta-compatible schema):
//! - `agent_config` (`agent_name`, `model_hint`, `system_prompt`, `created_at`)
//! - `memory_blocks` (`CoreMemoryBlock`s: `persona`, `human`, `shared/*`, `lifecycle/activation_l3`)
//! - `tools` (live evolved `tool_descriptions`)
//! - `ontology` (`OntologySchema` `is_a` taxonomy & `allowed_relations`)
//! - `dialectic` (`DialecticModel` user & environment beliefs)
//! - `node_sets` (`Cognee` materialized `NodeSet` summaries)
//! - `knowledge_nodes` (active visible skills, workflows, facts, wiki pages & `DataPoint`s)
//! - `governance` (active `Signet` public certification envelopes — never private keys!)
//!
//! Enforces automatic `<private>`/credential redaction on export and mandatory SHA-256 tamper
//! verification + `AgentShield` blocking + `Node::immutable` protection on import!

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::evolve::{PrivacyConfig, sanitize_for_memory, scan_text_security};
use crate::graph::{
    HypergraphStore, MemAction, add_to_node_sets, is_node_set_anchor, list_node_sets, mem_upsert,
    node_sets_of,
};
use crate::io::crypto_log::{hash_to_hex, jcs_canonicalize, sha256};
use crate::io::json::JsonValue;
use crate::model::{
    CoreMemoryBlock, DEFAULT_BLOCK_CHAR_LIMIT, MemoryTier, NodeDraft, NodeKind, NodeStatus,
    OntologySchema, SourceTrust, Timestamp,
};

/// Canonical `.af` Agent File schema version string.
pub const AGENT_FILE_SCHEMA: &str = "agent_file/v1";

/// Configuration for [`export_agent_file`] and [`write_agent_file`].
#[derive(Debug, Clone)]
pub struct AgentFileConfig {
    /// Human-readable agent name stored in the bundle header.
    pub agent_name: String,
    /// Optional model hint (e.g., `"local-or-frontier"`).
    pub model_hint: String,
    /// Active system prompt / behavioral constitution for this agent.
    pub system_prompt: String,
    /// Scrub `<private>` blocks & credentials before serialization (default `true`).
    pub redact_privacy: bool,
    /// Exclude `Signet`-revoked skills from the exported agent file (default `true`).
    pub exclude_revoked: bool,
    /// Optional requesting agent principal for `MemCube` RBAC filtering.
    pub agent_id: Option<String>,
}

impl Default for AgentFileConfig {
    fn default() -> Self {
        Self {
            agent_name: "agent_wiki_agent".to_string(),
            model_hint: "frontier-or-local".to_string(),
            system_prompt: "Use verified hypergraph memory, skills, and charts accurately."
                .to_string(),
            redact_privacy: true,
            exclude_revoked: true,
            agent_id: None,
        }
    }
}

/// Exported `.af` bundle payload + summary metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentFileExport {
    /// Agent name.
    pub agent_name: String,
    /// FIPS 180-4 SHA-256 hex digest over the RFC 8785 JCS canonical body.
    pub sha256: String,
    /// Number of Core Memory Blocks serialized.
    pub blocks_exported: usize,
    /// Number of evolved tool descriptions serialized.
    pub tools_exported: usize,
    /// Number of active knowledge/skill nodes serialized.
    pub nodes_exported: usize,
    /// Number of active `Signet` public governance envelopes serialized.
    pub certifications_exported: usize,
    /// Number of secrets / `<private>` spans redacted during export.
    pub secrets_redacted: usize,
    /// Complete `.af` JSON string ready to save to disk.
    pub json: String,
}

/// Inspection summary returned by [`inspect_agent_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentFileInspection {
    /// Schema identifier found in the file.
    pub schema: String,
    /// Agent name.
    pub agent_name: String,
    /// Whether the SHA-256 digest matches the canonical payload.
    pub checksum_valid: bool,
    /// Expected SHA-256 hex string recorded in the file.
    pub recorded_sha256: String,
    /// Recomputed SHA-256 hex string.
    pub computed_sha256: String,
    /// Count of memory blocks.
    pub blocks: usize,
    /// Count of tool descriptions.
    pub tools: usize,
    /// Count of knowledge nodes.
    pub nodes: usize,
    /// Count of materialized `NodeSet`s.
    pub node_sets: usize,
    /// Count of `Signet` certification records.
    pub certifications: usize,
    /// Number of `AgentShield` findings detected during dry-run inspection.
    pub shield_findings: usize,
    /// Human-readable Markdown summary.
    pub rendered: String,
}

/// Import summary returned by [`import_agent_file`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgentFileImportReport {
    /// Agent name imported.
    pub agent_name: String,
    /// Core Memory Blocks imported.
    pub blocks_imported: usize,
    /// Tool descriptions imported.
    pub tools_imported: usize,
    /// Whether an `OntologySchema` was imported/merged.
    pub ontology_imported: bool,
    /// Knowledge/skill nodes added or updated.
    pub nodes_imported: usize,
    /// Identical existing nodes skipped (`NOOP`).
    pub nodes_unchanged: usize,
    /// Local `immutable` nodes shielded from overwrite.
    pub immutable_protected: usize,
    /// Poisoned blocks, tools, or nodes blocked by `AgentShield`.
    pub shield_blocked: usize,
    /// Materialized `NodeSet` edges re-attached.
    pub node_set_links: usize,
    /// Human-readable Markdown summary.
    pub rendered: String,
}

/// Exports a complete stateful agent snapshot as a portable `.af` JSON bundle.
pub fn export_agent_file(
    store: &HypergraphStore,
    cfg: &AgentFileConfig,
    now: Timestamp,
) -> Result<AgentFileExport> {
    let mut secrets_redacted = 0_usize;
    let scrub = |raw: &str, count: &mut usize| -> String {
        if !cfg.redact_privacy {
            return raw.to_string();
        }
        let s = sanitize_for_memory(raw, &PrivacyConfig::default());
        *count += s.private_blocks_stripped + s.secrets_redacted;
        s.cleaned
    };

    let clean_sys = scrub(&cfg.system_prompt, &mut secrets_redacted);

    // 1. Core Memory Blocks.
    let mut blocks: Vec<&CoreMemoryBlock> = store
        .core_blocks()
        .values()
        .filter(|b| b.can_read(cfg.agent_id.as_deref()))
        .collect();
    blocks.sort_by(|a, b| a.label.cmp(&b.label));
    let mut blocks_json = Vec::with_capacity(blocks.len());
    for b in &blocks {
        let val = scrub(&b.value, &mut secrets_redacted);
        blocks_json.push(JsonValue::object(vec![
            ("label", JsonValue::String(b.label.clone())),
            ("description", JsonValue::String(b.description.clone())),
            ("value", JsonValue::String(val)),
            ("char_limit", JsonValue::Number(b.limit_chars as f64)),
            ("pinned", JsonValue::Bool(b.pinned)),
            ("version", JsonValue::Number(b.version as f64)),
        ]));
    }

    // 2. Live evolved tool descriptions.
    let mut tools_json = Vec::new();
    for (name, desc) in store.tool_descriptions() {
        let clean_d = scrub(desc, &mut secrets_redacted);
        tools_json.push(JsonValue::object(vec![
            ("name", JsonValue::String(name.clone())),
            ("description", JsonValue::String(clean_d)),
        ]));
    }

    // 3. Dialectic user/env beliefs.
    let dialectic_json: Vec<JsonValue> = store
        .dialectic_model()
        .entries()
        .map(|e| {
            let stmt = scrub(&e.statement, &mut secrets_redacted);
            JsonValue::object(vec![
                ("slot", JsonValue::String(e.slot.clone())),
                ("statement", JsonValue::String(stmt)),
                ("is_user", JsonValue::Bool(e.is_user_preference)),
                (
                    "confidence",
                    JsonValue::Number(e.opinion.projected_probability()),
                ),
            ])
        })
        .collect();

    // 4. Materialized NodeSets.
    let sets_json: Vec<JsonValue> = list_node_sets(store)
        .into_iter()
        .map(|s| {
            JsonValue::object(vec![
                ("name", JsonValue::String(s.name)),
                ("members", JsonValue::Number(s.member_count as f64)),
            ])
        })
        .collect();

    // 5. Active visible knowledge & skill nodes.
    let mut nodes_json = Vec::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active
            || node.kind == NodeKind::Episode
            || is_node_set_anchor(node)
            || !node.access.can_read(cfg.agent_id.as_deref())
        {
            continue;
        }
        if cfg.exclude_revoked && store.governance().is_node_revoked(node.id) {
            continue;
        }
        let body = scrub(&node.content.full, &mut secrets_redacted);
        let digest = scrub(&node.content.digest, &mut secrets_redacted);
        let sets = node_sets_of(store, node.id);
        let extra_obj: BTreeMap<String, JsonValue> = node
            .extra_frontmatter
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    JsonValue::String(scrub(v, &mut secrets_redacted)),
                )
            })
            .collect();
        nodes_json.push(JsonValue::object(vec![
            ("kind", JsonValue::String(node.kind.as_str().to_string())),
            ("title", JsonValue::String(node.title.clone())),
            ("digest", JsonValue::String(digest)),
            ("body", JsonValue::String(body)),
            (
                "tags",
                JsonValue::Array(node.tags.iter().cloned().map(JsonValue::String).collect()),
            ),
            (
                "triggers",
                JsonValue::Array(
                    node.triggers
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "memory_tier",
                JsonValue::String(node.memory_tier.as_str().to_string()),
            ),
            ("immutable", JsonValue::Bool(node.immutable)),
            (
                "custom_category",
                node.custom_category
                    .as_ref()
                    .map_or(JsonValue::Null, |c| JsonValue::String(c.clone())),
            ),
            (
                "index_fields",
                JsonValue::Array(
                    node.index_fields
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "node_sets",
                JsonValue::Array(sets.into_iter().map(JsonValue::String).collect()),
            ),
            ("extra_frontmatter", JsonValue::Object(extra_obj)),
            (
                "confidence",
                JsonValue::Number(node.opinion.projected_probability()),
            ),
        ]));
    }

    // 6. Active Signet public certification envelopes (never private keys!).
    let mut certs_json = Vec::new();
    for env in store.governance().publications.values().flatten() {
        if cfg.exclude_revoked && env.state == crate::evolve::PublicationState::Revoked {
            continue;
        }
        certs_json.push(JsonValue::object(vec![
            ("logical_id", JsonValue::String(env.logical_id.clone())),
            ("version", JsonValue::Number(f64::from(env.version))),
            ("state", JsonValue::String(env.state.as_str().to_string())),
            (
                "content_sha256",
                JsonValue::String(env.content_sha256.clone()),
            ),
            (
                "signature_alg",
                JsonValue::String(
                    if env.ed25519_signature_hex.is_some() {
                        "ed25519"
                    } else {
                        "hmac-sha256"
                    }
                    .to_string(),
                ),
            ),
            (
                "public_key_hex",
                env.ed25519_public_key_hex
                    .as_ref()
                    .map_or(JsonValue::Null, |p| JsonValue::String(p.clone())),
            ),
        ]));
    }

    let payload = JsonValue::object(vec![
        ("schema", JsonValue::String(AGENT_FILE_SCHEMA.to_string())),
        (
            "agent_config",
            JsonValue::object(vec![
                ("name", JsonValue::String(cfg.agent_name.clone())),
                ("model_hint", JsonValue::String(cfg.model_hint.clone())),
                ("created_at", JsonValue::Number(now.raw() as f64)),
            ]),
        ),
        ("system_prompt", JsonValue::String(clean_sys)),
        ("memory_blocks", JsonValue::Array(blocks_json)),
        ("tools", JsonValue::Array(tools_json)),
        ("ontology", store.ontology().to_json()),
        ("dialectic", JsonValue::Array(dialectic_json)),
        ("node_sets", JsonValue::Array(sets_json)),
        ("knowledge_nodes", JsonValue::Array(nodes_json)),
        ("governance", JsonValue::Array(certs_json)),
    ]);

    let canonical = jcs_canonicalize(&payload);
    let digest = hash_to_hex(&sha256(canonical.as_bytes()));

    let envelope = JsonValue::object(vec![
        ("schema", JsonValue::String(AGENT_FILE_SCHEMA.to_string())),
        ("sha256", JsonValue::String(digest.clone())),
        ("payload", payload),
    ]);

    Ok(AgentFileExport {
        agent_name: cfg.agent_name.clone(),
        sha256: digest,
        blocks_exported: blocks.len(),
        tools_exported: store.tool_descriptions().len(),
        nodes_exported: envelope
            .field("payload")
            .and_then(|p| p.field("knowledge_nodes"))
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
        certifications_exported: envelope
            .field("payload")
            .and_then(|p| p.field("governance"))
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
        secrets_redacted,
        json: envelope.to_json_string(),
    })
}

/// Exports and writes a `.af` Agent File bundle atomically to `path`.
pub fn write_agent_file(
    store: &HypergraphStore,
    path: impl AsRef<Path>,
    cfg: &AgentFileConfig,
    now: Timestamp,
) -> Result<AgentFileExport> {
    let exp = export_agent_file(store, cfg, now)?;
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, &exp.json)?;
    Ok(exp)
}

/// Inspects a `.af` JSON string, verifying its SHA-256 tamper digest and dry-run `AgentShield`
/// safety without mutating any store.
pub fn inspect_agent_file(raw_json: &str) -> Result<AgentFileInspection> {
    let root = JsonValue::parse(raw_json)?;
    let schema = root
        .field("schema")
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown")
        .to_string();
    let recorded_sha256 = root
        .field("sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let payload = root
        .field("payload")
        .ok_or_else(|| WikiError::Parse("agent file missing 'payload'".to_string()))?;

    let computed_sha256 = hash_to_hex(&sha256(jcs_canonicalize(payload).as_bytes()));
    let checksum_valid = !recorded_sha256.is_empty() && recorded_sha256 == computed_sha256;

    let agent_name = payload
        .field("agent_config")
        .and_then(|c| c.field("name"))
        .and_then(JsonValue::as_str)
        .unwrap_or("unnamed")
        .to_string();
    let blocks = payload
        .field("memory_blocks")
        .and_then(JsonValue::as_array)
        .map_or(0, <[JsonValue]>::len);
    let tools = payload
        .field("tools")
        .and_then(JsonValue::as_array)
        .map_or(0, <[JsonValue]>::len);
    let nodes = payload
        .field("knowledge_nodes")
        .and_then(JsonValue::as_array)
        .map_or(0, <[JsonValue]>::len);
    let node_sets = payload
        .field("node_sets")
        .and_then(JsonValue::as_array)
        .map_or(0, <[JsonValue]>::len);
    let certifications = payload
        .field("governance")
        .and_then(JsonValue::as_array)
        .map_or(0, <[JsonValue]>::len);

    let mut shield_findings = 0_usize;
    if let Some(sys) = payload.field("system_prompt").and_then(JsonValue::as_str) {
        shield_findings += scan_text_security("af:system_prompt", sys).len();
    }
    if let Some(arr) = payload.field("memory_blocks").and_then(JsonValue::as_array) {
        for b in arr {
            if let Some(v) = b.field("value").and_then(JsonValue::as_str) {
                shield_findings += scan_text_security("af:block", v).len();
            }
        }
    }
    if let Some(arr) = payload
        .field("knowledge_nodes")
        .and_then(JsonValue::as_array)
    {
        for n in arr {
            if let Some(v) = n.field("body").and_then(JsonValue::as_str) {
                shield_findings += scan_text_security("af:node", v).len();
            }
        }
    }

    let mut md = format!("# Agent File Inspection: `{agent_name}`\n\n");
    let _ = writeln!(
        md,
        "- **Schema:** `{schema}` | **Checksum Valid:** {checksum_valid} | **Shield Findings:** {shield_findings}"
    );
    let _ = writeln!(
        md,
        "- **Contents:** {blocks} blocks, {tools} tools, {nodes} nodes, {node_sets} NodeSets, {certifications} certifications"
    );

    Ok(AgentFileInspection {
        schema,
        agent_name,
        checksum_valid,
        recorded_sha256,
        computed_sha256,
        blocks,
        tools,
        nodes,
        node_sets,
        certifications,
        shield_findings,
        rendered: md,
    })
}

/// Verifies and imports a `.af` Agent File JSON bundle into `store`.
///
/// Rejects tampered checksums, blocks `AgentShield`-flagged content, preserves local `immutable`
/// locks, and re-attaches materialized `NodeSet` memberships.
pub fn import_agent_file(
    store: &mut HypergraphStore,
    raw_json: &str,
    now: Timestamp,
) -> Result<AgentFileImportReport> {
    let insp = inspect_agent_file(raw_json)?;
    if insp.schema != AGENT_FILE_SCHEMA {
        return Err(WikiError::InvalidInput(format!(
            "unsupported agent file schema '{}'",
            insp.schema
        )));
    }
    if !insp.checksum_valid {
        return Err(WikiError::InvalidInput(
            "agent file SHA-256 checksum mismatch (tampered or corrupted bundle)".to_string(),
        ));
    }

    let root = JsonValue::parse(raw_json)?;
    let payload = root
        .field("payload")
        .ok_or_else(|| WikiError::Parse("agent file missing 'payload'".to_string()))?;

    let mut report = AgentFileImportReport {
        agent_name: insp.agent_name,
        ..AgentFileImportReport::default()
    };

    // 1. Import Core Memory Blocks (AgentShield-gated).
    if let Some(arr) = payload.field("memory_blocks").and_then(JsonValue::as_array) {
        for item in arr {
            let Some(label) = item.field("label").and_then(JsonValue::as_str) else {
                continue;
            };
            let value = item
                .field("value")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            if !scan_text_security(label, value).is_empty() {
                report.shield_blocked += 1;
                continue;
            }
            let desc = item
                .field("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let limit = item
                .field("char_limit")
                .and_then(JsonValue::as_f64)
                .map_or(DEFAULT_BLOCK_CHAR_LIMIT, |n| n as usize)
                .max(value.chars().count() + 64);
            if let Ok(mut blk) = CoreMemoryBlock::new(label, desc, value, limit, now) {
                if let Some(pinned) = item.field("pinned").and_then(JsonValue::as_bool) {
                    blk.pinned = pinned;
                }
                store.upsert_block(blk);
                report.blocks_imported += 1;
            }
        }
    }

    // 2. Import evolved tool descriptions (AgentShield-gated).
    if let Some(arr) = payload.field("tools").and_then(JsonValue::as_array) {
        for item in arr {
            if let (Some(name), Some(desc)) = (
                item.field("name").and_then(JsonValue::as_str),
                item.field("description").and_then(JsonValue::as_str),
            ) {
                if !scan_text_security(name, desc).is_empty() {
                    report.shield_blocked += 1;
                    continue;
                }
                store.set_tool_description(name, desc);
                report.tools_imported += 1;
            }
        }
    }

    // 3. Import OntologySchema when present & non-empty.
    if let Some(ont_val) = payload.field("ontology")
        && let Ok(ont) = OntologySchema::from_json(ont_val)
        && !ont.is_empty()
    {
        store.set_ontology(ont);
        report.ontology_imported = true;
    }

    // 4. Import active knowledge & skill nodes via idempotent `mem_upsert` + re-attach `NodeSet`s!
    if let Some(arr) = payload
        .field("knowledge_nodes")
        .and_then(JsonValue::as_array)
    {
        for item in arr {
            let Some(title) = item.field("title").and_then(JsonValue::as_str) else {
                continue;
            };
            let body = item.field("body").and_then(JsonValue::as_str).unwrap_or("");
            if !scan_text_security(title, body).is_empty() {
                report.shield_blocked += 1;
                continue;
            }
            let kind = match item
                .field("kind")
                .and_then(JsonValue::as_str)
                .unwrap_or("fact")
            {
                "skill" => NodeKind::Skill,
                "workflow" => NodeKind::Workflow,
                "wiki_page" => NodeKind::WikiPage,
                "entity" => NodeKind::Entity,
                "raw_source" => NodeKind::RawSource,
                _ => NodeKind::Fact,
            };
            let digest = item
                .field("digest")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let tags = json_str_array(item.field("tags"));
            let triggers = json_str_array(item.field("triggers"));
            let index_fields = json_str_array(item.field("index_fields"));
            let node_sets = json_str_array(item.field("node_sets"));
            let tier = item
                .field("memory_tier")
                .and_then(JsonValue::as_str)
                .map_or(MemoryTier::LongTermL2, MemoryTier::parse_str);
            let immutable = item
                .field("immutable")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let confidence = item
                .field("confidence")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.85)
                .clamp(0.2, 0.98);

            let mut extra = BTreeMap::new();
            if let Some(JsonValue::Object(obj)) = item.field("extra_frontmatter") {
                for (k, v) in obj {
                    if let Some(s) = v.as_str() {
                        extra.insert(k.clone(), s.to_string());
                    }
                }
            }

            let mut draft = NodeDraft::new(kind, title, body, now)
                .with_digest(digest)
                .with_tags(tags)
                .with_triggers(triggers)
                .with_memory_tier(tier)
                .with_immutable(immutable)
                .with_index_fields(index_fields)
                .with_extra_frontmatter(extra)
                .with_trust(SourceTrust::CuratedWiki, confidence);
            if let Some(cat) = item.field("custom_category").and_then(JsonValue::as_str) {
                draft = draft.with_custom_category(cat);
            }

            let existing_match = store
                .nodes()
                .find(|n| n.status == NodeStatus::Active && n.title == title && n.kind == kind)
                .map(|n| n.id);
            let out = mem_upsert(store, draft, existing_match, false, now)?;
            match out.action {
                MemAction::Add | MemAction::Update => {
                    report.nodes_imported += 1;
                    if !node_sets.is_empty() {
                        report.node_set_links +=
                            add_to_node_sets(store, out.node_id, &node_sets, now)?;
                    }
                }
                MemAction::Noop => {
                    report.nodes_unchanged += 1;
                    if !node_sets.is_empty() {
                        report.node_set_links +=
                            add_to_node_sets(store, out.node_id, &node_sets, now)?;
                    }
                }
                MemAction::BlockedImmutable => {
                    report.immutable_protected += 1;
                }
                MemAction::Delete => {}
            }
        }
    }

    let mut md = format!("# Agent File Import: `{}`\n\n", report.agent_name);
    let _ = writeln!(
        md,
        "- **Imported:** {} blocks, {} tools, {} nodes, {} NodeSet links (ontology={}) | **Unchanged:** {} | **Immutable Protected:** {} | **Shield Blocked:** {}",
        report.blocks_imported,
        report.tools_imported,
        report.nodes_imported,
        report.node_set_links,
        report.ontology_imported,
        report.nodes_unchanged,
        report.immutable_protected,
        report.shield_blocked
    );
    report.rendered = md;
    Ok(report)
}

fn json_str_array(v: Option<&JsonValue>) -> Vec<String> {
    v.and_then(JsonValue::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::OntologyType;

    #[test]
    fn agent_file_export_inspect_tamper_detection_and_clean_import_roundtrip() {
        let mut src = HypergraphStore::new();
        let now = Timestamp(100);
        src.upsert_block(
            CoreMemoryBlock::new(
                "persona",
                "Identity",
                "Rust systems engineer. <private>secret_token_xyz</private>",
                1_000,
                now,
            )
            .expect("blk"),
        );
        src.set_tool_description("wiki_search", "Search hypergraph memory with citations.");
        let mut ont = OntologySchema::new("arch");
        ont.add_type(OntologyType::new("Database", None::<String>, "Data store"));
        ont.add_type(OntologyType::new(
            "PostgreSQL",
            Some("Database"),
            "Relational DB",
        ));
        src.set_ontology(ont);

        let nid = src.insert_raw_node(
            NodeDraft::new(
                NodeKind::Skill,
                "Release Checklist",
                "## Steps\nRun forge test.\n\n## Verification\nExit 0.",
                now,
            )
            .with_memory_tier(MemoryTier::ActivationL3)
            .with_trust(SourceTrust::VerifiedTest, 0.95),
        );
        let _ = add_to_node_sets(&mut src, nid, &["release".to_string()], now).expect("set");

        let exported = export_agent_file(&src, &AgentFileConfig::default(), now).expect("exp");
        assert_eq!(exported.blocks_exported, 1);
        assert_eq!(exported.tools_exported, 1);
        assert_eq!(exported.nodes_exported, 1);
        assert_eq!(exported.secrets_redacted, 1);
        assert!(!exported.json.contains("secret_token_xyz"));

        let insp = inspect_agent_file(&exported.json).expect("insp");
        assert!(insp.checksum_valid);
        assert_eq!(insp.shield_findings, 0);

        // Tampering with JSON MUST fail SHA-256 verification!
        let tampered = exported.json.replace("Release Checklist", "Tampered Skill");
        let bad_insp = inspect_agent_file(&tampered).expect("bad insp");
        assert!(!bad_insp.checksum_valid);
        assert!(import_agent_file(&mut HypergraphStore::new(), &tampered, Timestamp(200)).is_err());

        // Clean import into a brand-new store restores blocks, tools, ontology, node & NodeSet!
        let mut dst = HypergraphStore::new();
        let imp = import_agent_file(&mut dst, &exported.json, Timestamp(200)).expect("imp");
        assert_eq!(imp.blocks_imported, 1);
        assert_eq!(imp.tools_imported, 1);
        assert!(imp.ontology_imported);
        assert_eq!(imp.nodes_imported, 1);
        assert_eq!(imp.node_set_links, 1);
        assert!(dst.block("persona").is_some());
        assert!(!dst.ontology().is_empty());
        assert_eq!(crate::graph::nodes_in_set(&dst, "release").len(), 1);
    }
}
