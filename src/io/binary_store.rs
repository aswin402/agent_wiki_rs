//! Compact Pure-`std` Checksummed Binary Snapshot Store (`.awbin` `AWBN` v2 direct-typed codec
//! with backward-compatible v1 decoding, `#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Eliminates JSON parsing and intermediate `BTreeMap`/`JsonValue` DOM allocations on the 95%
//! hot-path (`nodes` + `edges`) by:
//! 1. **Direct-Typed `AWBN` v2 Node & Hyperedge Streams:** encodes/decodes every [`Node`] and
//!    [`Hyperedge`] straight to/from compact LEB128 varints, 1-byte enum tags, bitmasked sparse
//!    optionals (0 bytes when unset), raw length-prefixed UTF-8 strings, and raw IEEE-754 LE `f64`
//!    without constructing intermediate `JsonValue` trees.
//! 2. **Compact Interned Metadata Block:** encodes auxiliary registries (`blocks`, `ontology`,
//!    `semantic_catalog`, `mental_models`, `decisions`, `teams`, `lineage`, `charts`, `governance`,
//!    `manifest`, `working_canvases`) via string-interned binary framing.
//! 3. **$O(1)$ Companion Cache Stamp:** optionally embeds `(source_json_len, source_json_mtime_ns)`
//!    in the header so CLI commands and harness hooks can fast-load a fresh companion `.awbin`
//!    without parsing multi-megabyte `.json` files, falling back cleanly if `.json` was edited.
//! 4. **End-to-End FIPS 180-4 SHA-256 Integrity Trailer:** appends a 32-byte SHA-256 digest over
//!    the entire frame so any truncated write or single-bit corruption is detected immediately.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::ingest::SyncManifest;
use crate::io::crypto_log::{hash_to_hex, sha256};
use crate::io::json::JsonValue;
use crate::io::persistence::{
    decode_full_snapshot_json, decode_snapshot_metadata_json, encode_snapshot_metadata_json,
};
use crate::model::{
    AccessPolicy, AccessVisibility, BiTemporal, ClaimKey, EdgeKind, GeoLocation, Hyperedge,
    MemoryCategory, MemoryTier, Node, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion,
    Participant, ParticipantRole, SourceTrust, Timestamp,
};
use crate::retrieval::WorkingCanvas;

/// 4-byte file header magic (`"AWBN"`).
pub const AWBIN_MAGIC: &[u8; 4] = b"AWBN";
/// Current `.awbin` binary format version (`v2`: direct-typed nodes & edges + interned metadata).
pub const AWBIN_VERSION: u16 = 2;

const FLAG_HAS_CANVASES: u8 = 0x01;
const FLAG_HAS_SOURCE_STAMP: u8 = 0x02;

const TAG_NULL: u8 = 0;
const TAG_FALSE: u8 = 1;
const TAG_TRUE: u8 = 2;
const TAG_UINT: u8 = 3;
const TAG_F64: u8 = 4;
const TAG_STR_INTERNED: u8 = 5;
const TAG_STR_RAW: u8 = 6;
const TAG_ARRAY: u8 = 7;
const TAG_OBJECT: u8 = 8;

/// Telemetry returned by [`save_binary_snapshot`] and [`load_binary_snapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinarySnapshotInfo {
    /// Total `.awbin` byte length on disk (including 32-byte SHA-256 trailer).
    pub bytes: usize,
    /// Number of interned string dictionary entries in the metadata block.
    pub dict_entries: usize,
    /// Number of `WorkingCanvas` sessions stored inside the binary frame.
    pub canvases_count: usize,
    /// Hex-encoded FIPS 180-4 SHA-256 integrity digest.
    pub sha256_hex: String,
}

/// Companion `.awbin` cache path for a JSON snapshot path (e.g. `store.json` -> `store.awbin`).
#[must_use]
pub fn companion_awbin_path(snapshot_path: impl AsRef<Path>) -> PathBuf {
    snapshot_path.as_ref().with_extension("awbin")
}

/// Encodes `(store, manifest, canvases)` into a deterministic, SHA-256-checksummed `AWBN` v2
/// direct-typed binary byte buffer.
#[must_use]
pub fn encode_binary_snapshot(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    canvases: &BTreeMap<String, WorkingCanvas>,
) -> (Vec<u8>, BinarySnapshotInfo) {
    encode_binary_snapshot_with_stamp(store, manifest, canvases, None)
}

fn encode_binary_snapshot_with_stamp(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    canvases: &BTreeMap<String, WorkingCanvas>,
    source_stamp: Option<(u64, u64)>,
) -> (Vec<u8>, BinarySnapshotInfo) {
    let mut meta = encode_snapshot_metadata_json(store, manifest);
    if !canvases.is_empty()
        && let JsonValue::Object(ref mut map) = meta
    {
        let arr: Vec<JsonValue> = canvases.values().map(WorkingCanvas::to_json).collect();
        map.insert("working_canvases".to_string(), JsonValue::Array(arr));
    }

    let mut dict_idx: HashMap<String, u32> = HashMap::new();
    let mut dict_vec: Vec<String> = Vec::new();
    collect_interned_strings(&meta, &mut dict_idx, &mut dict_vec);

    let mut meta_body = Vec::with_capacity(2048);
    encode_value(&meta, &dict_idx, &mut meta_body);

    let mut flags = 0_u8;
    if !canvases.is_empty() {
        flags |= FLAG_HAS_CANVASES;
    }
    if source_stamp.is_some() {
        flags |= FLAG_HAS_SOURCE_STAMP;
    }

    let est_cap = 128 + store.node_count() * 256 + store.edge_count() * 40 + meta_body.len();
    let mut out = Vec::with_capacity(est_cap);
    out.extend_from_slice(AWBIN_MAGIC);
    out.extend_from_slice(&AWBIN_VERSION.to_le_bytes());
    out.push(flags);
    if let Some((src_len, src_mtime_ns)) = source_stamp {
        out.extend_from_slice(&src_len.to_le_bytes());
        out.extend_from_slice(&src_mtime_ns.to_le_bytes());
    }

    // Section 1: Direct-typed nodes stream (zero JsonValue / BTreeMap overhead!).
    write_varint(store.node_count() as u64, &mut out);
    for node in store.nodes() {
        encode_node_v2(node, &mut out);
    }

    // Section 2: Direct-typed hyperedges stream.
    write_varint(store.edge_count() as u64, &mut out);
    for edge in store.edges() {
        encode_edge_v2(edge, &mut out);
    }

    // Section 3: Compact string-interned metadata + canvases block.
    write_varint(dict_vec.len() as u64, &mut out);
    for s in &dict_vec {
        write_varint(s.len() as u64, &mut out);
        out.extend_from_slice(s.as_bytes());
    }
    write_varint(meta_body.len() as u64, &mut out);
    out.extend_from_slice(&meta_body);

    let digest = sha256(&out);
    out.extend_from_slice(&digest);

    let info = BinarySnapshotInfo {
        bytes: out.len(),
        dict_entries: dict_vec.len(),
        canvases_count: canvases.len(),
        sha256_hex: hash_to_hex(&digest),
    };
    (out, info)
}

/// Decodes and verifies a SHA-256-checksummed `AWBN` v1 or v2 byte slice back into
/// `(HypergraphStore, SyncManifest, working_canvases, BinarySnapshotInfo)`.
pub fn decode_binary_snapshot(
    bytes: &[u8],
) -> Result<(
    HypergraphStore,
    SyncManifest,
    BTreeMap<String, WorkingCanvas>,
    BinarySnapshotInfo,
)> {
    if bytes.len() < 4 + 2 + 1 + 32 {
        return Err(WikiError::Parse("truncated .awbin snapshot".to_string()));
    }
    let payload_end = bytes.len() - 32;
    let payload = &bytes[..payload_end];
    let trailer = &bytes[payload_end..];
    let expected = sha256(payload);
    if trailer != expected {
        return Err(WikiError::Parse(
            ".awbin SHA-256 integrity verification failed (corrupted or tampered file)".to_string(),
        ));
    }
    if &payload[0..4] != AWBIN_MAGIC {
        return Err(WikiError::Parse("invalid .awbin magic header".to_string()));
    }
    let ver = u16::from_le_bytes([payload[4], payload[5]]);
    let flags = payload[6];
    let mut cur = 7_usize;

    match ver {
        1 => decode_v1_body(payload, &mut cur, bytes.len(), &expected),
        2 => {
            if (flags & FLAG_HAS_SOURCE_STAMP) != 0 {
                cur = cur
                    .checked_add(16)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| WikiError::Parse("truncated .awbin source stamp".to_string()))?;
            }
            decode_v2_body(payload, &mut cur, bytes.len(), &expected)
        }
        other => Err(WikiError::Parse(format!(
            "unsupported .awbin version {other} (expected 1 or {AWBIN_VERSION})"
        ))),
    }
}

fn decode_v1_body(
    payload: &[u8],
    cur: &mut usize,
    total_bytes: usize,
    expected_sha: &[u8; 32],
) -> Result<(
    HypergraphStore,
    SyncManifest,
    BTreeMap<String, WorkingCanvas>,
    BinarySnapshotInfo,
)> {
    let (dict, root) = decode_interned_block(payload, cur)?;
    let canvases = extract_canvases(&root);
    let (store, manifest) = decode_full_snapshot_json(&root)?;
    let info = BinarySnapshotInfo {
        bytes: total_bytes,
        dict_entries: dict.len(),
        canvases_count: canvases.len(),
        sha256_hex: hash_to_hex(expected_sha),
    };
    Ok((store, manifest, canvases, info))
}

fn decode_v2_body(
    payload: &[u8],
    cur: &mut usize,
    total_bytes: usize,
    expected_sha: &[u8; 32],
) -> Result<(
    HypergraphStore,
    SyncManifest,
    BTreeMap<String, WorkingCanvas>,
    BinarySnapshotInfo,
)> {
    let mut store = HypergraphStore::new();
    let mut id_map: BTreeMap<u64, NodeId> = BTreeMap::new();

    // Section 1: Direct-typed nodes
    let node_count = read_varint(payload, cur)? as usize;
    if node_count > 5_000_000 {
        return Err(WikiError::Parse(
            ".awbin node count exceeds safety cap".to_string(),
        ));
    }
    for _ in 0..node_count {
        decode_node_v2(payload, cur, &mut store, &mut id_map)?;
    }

    // Section 2: Direct-typed hyperedges
    let edge_count = read_varint(payload, cur)? as usize;
    if edge_count > 20_000_000 {
        return Err(WikiError::Parse(
            ".awbin edge count exceeds safety cap".to_string(),
        ));
    }
    for _ in 0..edge_count {
        decode_edge_v2(payload, cur, &mut store, &id_map)?;
    }

    // Section 3: Compact interned metadata + canvases
    let (dict, meta_root) = decode_interned_block(payload, cur)?;
    let canvases = extract_canvases(&meta_root);
    let manifest = decode_snapshot_metadata_json(&meta_root, &mut store, &id_map)?;
    let info = BinarySnapshotInfo {
        bytes: total_bytes,
        dict_entries: dict.len(),
        canvases_count: canvases.len(),
        sha256_hex: hash_to_hex(expected_sha),
    };
    Ok((store, manifest, canvases, info))
}

fn extract_canvases(root: &JsonValue) -> BTreeMap<String, WorkingCanvas> {
    let mut canvases = BTreeMap::new();
    if let Some(arr) = root.field("working_canvases").and_then(JsonValue::as_array) {
        for item in arr {
            if let Some(c) = WorkingCanvas::from_json(item) {
                canvases.insert(c.session_id.clone(), c);
            }
        }
    }
    canvases
}

fn decode_interned_block(payload: &[u8], cur: &mut usize) -> Result<(Vec<String>, JsonValue)> {
    let dict_len = read_varint(payload, cur)? as usize;
    if dict_len > 2_000_000 {
        return Err(WikiError::Parse(
            ".awbin dictionary exceeds safety cap".to_string(),
        ));
    }
    let mut dict = Vec::with_capacity(dict_len);
    for _ in 0..dict_len {
        dict.push(read_str(payload, cur)?);
    }
    let body_len = read_varint(payload, cur)? as usize;
    let body_end = cur
        .checked_add(body_len)
        .filter(|&e| e <= payload.len())
        .ok_or_else(|| WikiError::Parse("truncated .awbin body".to_string()))?;
    let body = &payload[*cur..body_end];
    *cur = body_end;
    let mut bcur = 0_usize;
    let root = decode_value(body, &mut bcur, &dict, 0)?;
    Ok((dict, root))
}

/// Atomically writes a SHA-256-checksummed `AWBN` v2 binary snapshot to `path`.
pub fn save_binary_snapshot(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    canvases: &BTreeMap<String, WorkingCanvas>,
    path: impl AsRef<Path>,
) -> Result<BinarySnapshotInfo> {
    let target = path.as_ref();
    let (buf, info) = encode_binary_snapshot(store, manifest, canvases);
    crate::io::lock::with_store_lock(target, crate::io::lock::FileLockConfig::default(), || {
        atomic_write_bytes(target, &buf)
    })?;
    Ok(info)
}

/// Atomically writes a companion `.awbin` v2 binary cache stamped with `json_path`'s exact file
/// size and modification timestamp so subsequent loads skip JSON parsing in $O(1)$ stat time.
pub fn save_companion_binary_cache(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    canvases: &BTreeMap<String, WorkingCanvas>,
    json_path: impl AsRef<Path>,
) -> Result<BinarySnapshotInfo> {
    let jp = json_path.as_ref();
    let stamp = file_stamp(jp)?;
    let (buf, info) = encode_binary_snapshot_with_stamp(store, manifest, canvases, Some(stamp));
    let bin_path = companion_awbin_path(jp);
    atomic_write_bytes(&bin_path, &buf)?;
    Ok(info)
}

/// Decoded snapshot tuple returned by [`try_load_fresh_companion_binary`].
pub type CompanionBinarySnapshot = (
    HypergraphStore,
    SyncManifest,
    BTreeMap<String, WorkingCanvas>,
);

/// Fast-loads the companion `.awbin` cache for `json_path` if and only if:
/// 1. The companion `.awbin` exists,
/// 2. Its embedded `(source_len, source_mtime_ns)` stamp exactly matches `fs::metadata(json_path)`,
/// 3. Its full FIPS 180-4 SHA-256 trailer verifies cleanly.
///
/// Returns `Ok(None)` whenever the cache is missing, stale (e.g. `json_path` was edited), or invalid.
pub fn try_load_fresh_companion_binary(
    json_path: impl AsRef<Path>,
) -> Result<Option<CompanionBinarySnapshot>> {
    let jp = json_path.as_ref();
    let bin_path = companion_awbin_path(jp);
    if !bin_path.exists() {
        return Ok(None);
    }
    let Ok(expected_stamp) = file_stamp(jp) else {
        return Ok(None);
    };
    let Ok(raw) = fs::read(&bin_path) else {
        return Ok(None);
    };
    if raw.len() < 4 + 2 + 1 + 16 + 32 || &raw[0..4] != AWBIN_MAGIC {
        return Ok(None);
    }
    let ver = u16::from_le_bytes([raw[4], raw[5]]);
    let flags = raw[6];
    if ver != 2 || (flags & FLAG_HAS_SOURCE_STAMP) == 0 {
        return Ok(None);
    }
    let mut b_len = [0_u8; 8];
    let mut b_mt = [0_u8; 8];
    b_len.copy_from_slice(&raw[7..15]);
    b_mt.copy_from_slice(&raw[15..23]);
    let cached_stamp = (u64::from_le_bytes(b_len), u64::from_le_bytes(b_mt));
    if cached_stamp != expected_stamp {
        return Ok(None);
    }
    match decode_binary_snapshot(&raw) {
        Ok((store, manifest, canvases, _)) => Ok(Some((store, manifest, canvases))),
        Err(_) => Ok(None),
    }
}

/// Loads and verifies a SHA-256-checksummed `.awbin` binary snapshot from `path`.
pub fn load_binary_snapshot(
    path: impl AsRef<Path>,
) -> Result<(
    HypergraphStore,
    SyncManifest,
    BTreeMap<String, WorkingCanvas>,
    BinarySnapshotInfo,
)> {
    let raw = fs::read(path)?;
    decode_binary_snapshot(&raw)
}

fn file_stamp(path: &Path) -> Result<(u64, u64)> {
    let meta = fs::metadata(path)?;
    let len = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64);
    Ok((len, mtime_ns))
}

fn atomic_write_bytes(target: &Path, buf: &[u8]) -> Result<()> {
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
            .unwrap_or("store.awbin"),
        std::process::id()
    );
    let tmp_path = target.with_file_name(tmp_name);
    fs::write(&tmp_path, buf)?;
    fs::rename(&tmp_path, target)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Direct-Typed `AWBN` v2 Node & Hyperedge Binary Serialization
// ---------------------------------------------------------------------------

fn encode_node_v2(n: &Node, out: &mut Vec<u8>) {
    write_varint(n.id.raw(), out);
    out.push(node_kind_to_u8(n.kind));
    out.push(node_status_to_u8(n.status));
    out.push(source_trust_to_u8(n.source_trust));
    out.push(memory_tier_to_u8(n.memory_tier));
    write_str(&n.title, out);
    write_str(&n.content.digest, out);
    write_str(&n.content.full, out);
    write_varint(n.temporal.valid_from.raw(), out);
    write_varint(n.temporal.tx_from.raw(), out);
    write_varint(u64::from(n.version), out);
    write_f64(n.opinion.belief, out);
    write_f64(n.opinion.disbelief, out);
    write_f64(n.opinion.uncertainty, out);
    write_f64(n.bandit.alpha, out);
    write_f64(n.bandit.beta, out);
    write_varint(n.bandit.trials, out);
    write_varint(n.bandit.successes, out);
    write_f64(n.bandit.efficiency_ema, out);
    write_f64(n.bandit.baseline_ema, out);

    let has_custom_access = n.access.visibility != AccessVisibility::Public
        || !n.access.owner.is_empty()
        || !n.access.allowed_agents.is_empty();
    let mut mask = 0_u32;
    if !n.tags.is_empty() {
        mask |= 1 << 0;
    }
    if !n.triggers.is_empty() {
        mask |= 1 << 1;
    }
    if !n.workflow_steps.is_empty() {
        mask |= 1 << 2;
    }
    if !n.actr.accesses.is_empty() {
        mask |= 1 << 3;
    }
    if !n.bandit.context_posteriors.is_empty() {
        mask |= 1 << 4;
    }
    if n.temporal.valid_to.is_some() {
        mask |= 1 << 5;
    }
    if n.temporal.tx_to.is_some() {
        mask |= 1 << 6;
    }
    if n.community_id.is_some() {
        mask |= 1 << 7;
    }
    if n.source_loc.is_some() {
        mask |= 1 << 8;
    }
    if n.complexity > 0 {
        mask |= 1 << 9;
    }
    if n.project_scope.is_some() {
        mask |= 1 << 10;
    }
    if n.resource_uri.is_some() {
        mask |= 1 << 11;
    }
    if n.okf_type.is_some() {
        mask |= 1 << 12;
    }
    if !n.extra_frontmatter.is_empty() {
        mask |= 1 << 13;
    }
    if has_custom_access {
        mask |= 1 << 14;
    }
    if n.expires_at.is_some() {
        mask |= 1 << 15;
    }
    if n.memory_category.is_some() {
        mask |= 1 << 16;
    }
    if n.immutable {
        mask |= 1 << 17;
    }
    if n.custom_category.is_some() {
        mask |= 1 << 18;
    }
    if !n.index_fields.is_empty() {
        mask |= 1 << 19;
    }
    if n.geo_location.is_some() {
        mask |= 1 << 20;
    }
    if n.claim_key.is_some() {
        mask |= 1 << 21;
    }
    if n.forget_after.is_some() {
        mask |= 1 << 22;
    }
    if n.forget_reason.is_some() {
        mask |= 1 << 23;
    }
    if n.forgotten_at.is_some() {
        mask |= 1 << 24;
    }
    write_varint(u64::from(mask), out);

    if (mask & (1 << 0)) != 0 {
        write_str_vec(&n.tags, out);
    }
    if (mask & (1 << 1)) != 0 {
        write_str_vec(&n.triggers, out);
    }
    if (mask & (1 << 2)) != 0 {
        write_str_vec(&n.workflow_steps, out);
    }
    if (mask & (1 << 3)) != 0 {
        write_varint(n.actr.accesses.len() as u64, out);
        for &ts in &n.actr.accesses {
            write_varint(ts.raw(), out);
        }
    }
    if (mask & (1 << 4)) != 0 {
        write_varint(n.bandit.context_posteriors.len() as u64, out);
        for (k, &(a, b)) in &n.bandit.context_posteriors {
            write_str(k, out);
            write_f64(a, out);
            write_f64(b, out);
        }
    }
    if let Some(vt) = n.temporal.valid_to {
        write_varint(vt.raw(), out);
    }
    if let Some(tt) = n.temporal.tx_to {
        write_varint(tt.raw(), out);
    }
    if let Some(cid) = n.community_id {
        write_varint(cid, out);
    }
    if let Some(ref loc) = n.source_loc {
        write_str(loc, out);
    }
    if n.complexity > 0 {
        write_varint(u64::from(n.complexity), out);
    }
    if let Some(ref ps) = n.project_scope {
        write_str(ps, out);
    }
    if let Some(ref uri) = n.resource_uri {
        write_str(uri, out);
    }
    if let Some(ref ot) = n.okf_type {
        write_str(ot, out);
    }
    if (mask & (1 << 13)) != 0 {
        write_varint(n.extra_frontmatter.len() as u64, out);
        for (k, v) in &n.extra_frontmatter {
            write_str(k, out);
            write_str(v, out);
        }
    }
    if has_custom_access {
        out.push(access_vis_to_u8(n.access.visibility));
        write_str(&n.access.owner, out);
        write_varint(n.access.allowed_agents.len() as u64, out);
        for ag in &n.access.allowed_agents {
            write_str(ag, out);
        }
    }
    if let Some(exp) = n.expires_at {
        write_varint(exp.raw(), out);
    }
    if let Some(cat) = n.memory_category {
        out.push(memory_cat_to_u8(cat));
    }
    if let Some(ref cc) = n.custom_category {
        write_str(cc, out);
    }
    if (mask & (1 << 19)) != 0 {
        write_str_vec(&n.index_fields, out);
    }
    if let Some(ref geo) = n.geo_location {
        let mut gmask = 0_u8;
        if geo.lat.is_some() {
            gmask |= 1 << 0;
        }
        if geo.lon.is_some() {
            gmask |= 1 << 1;
        }
        if geo.region.is_some() {
            gmask |= 1 << 2;
        }
        if geo.zone.is_some() {
            gmask |= 1 << 3;
        }
        out.push(gmask);
        if let Some(lat) = geo.lat {
            write_f64(lat, out);
        }
        if let Some(lon) = geo.lon {
            write_f64(lon, out);
        }
        if let Some(ref reg) = geo.region {
            write_str(reg, out);
        }
        if let Some(ref z) = geo.zone {
            write_str(z, out);
        }
    }
    if let Some(ref c) = n.claim_key {
        write_str(&c.subject, out);
        write_str(&c.predicate, out);
        write_str(&c.scope, out);
        write_str(&c.value, out);
    }
    if let Some(fa) = n.forget_after {
        write_varint(fa.raw(), out);
    }
    if let Some(ref fr) = n.forget_reason {
        write_str(fr, out);
    }
    if let Some(fat) = n.forgotten_at {
        write_varint(fat.raw(), out);
    }
}

#[allow(clippy::too_many_lines)]
fn decode_node_v2(
    buf: &[u8],
    cur: &mut usize,
    store: &mut HypergraphStore,
    id_map: &mut BTreeMap<u64, NodeId>,
) -> Result<()> {
    let old_id = read_varint(buf, cur)?;
    let kind = u8_to_node_kind(read_u8(buf, cur)?);
    let status = u8_to_node_status(read_u8(buf, cur)?);
    let trust = u8_to_source_trust(read_u8(buf, cur)?);
    let memory_tier = u8_to_memory_tier(read_u8(buf, cur)?);
    let title = read_str(buf, cur)?;
    let digest = read_str(buf, cur)?;
    let body = read_str(buf, cur)?;
    let valid_from = Timestamp(read_varint(buf, cur)?);
    let tx_from = Timestamp(read_varint(buf, cur)?);
    let version = read_varint(buf, cur)? as u32;
    let belief = read_f64(buf, cur)?;
    let disbelief = read_f64(buf, cur)?;
    let uncertainty = read_f64(buf, cur)?;
    let bandit_alpha = read_f64(buf, cur)?;
    let bandit_beta = read_f64(buf, cur)?;
    let bandit_trials = read_varint(buf, cur)?;
    let bandit_successes = read_varint(buf, cur)?;
    let bandit_eff = read_f64(buf, cur)?;
    let bandit_base = read_f64(buf, cur)?;
    let mask = read_varint(buf, cur)? as u32;

    let tags = if (mask & (1 << 0)) != 0 {
        read_str_vec(buf, cur)?
    } else {
        Vec::new()
    };
    let triggers = if (mask & (1 << 1)) != 0 {
        read_str_vec(buf, cur)?
    } else {
        Vec::new()
    };
    let workflow_steps = if (mask & (1 << 2)) != 0 {
        read_str_vec(buf, cur)?
    } else {
        Vec::new()
    };
    let actr_accesses = if (mask & (1 << 3)) != 0 {
        let len = read_varint(buf, cur)? as usize;
        let mut v = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            v.push(Timestamp(read_varint(buf, cur)?));
        }
        v
    } else {
        Vec::new()
    };
    let mut bandit_ctx = BTreeMap::new();
    if (mask & (1 << 4)) != 0 {
        let len = read_varint(buf, cur)? as usize;
        for _ in 0..len {
            let k = read_str(buf, cur)?;
            let a = read_f64(buf, cur)?;
            let b = read_f64(buf, cur)?;
            bandit_ctx.insert(k, (a, b));
        }
    }
    let valid_to = if (mask & (1 << 5)) != 0 {
        Some(Timestamp(read_varint(buf, cur)?))
    } else {
        None
    };
    let tx_to = if (mask & (1 << 6)) != 0 {
        Some(Timestamp(read_varint(buf, cur)?))
    } else {
        None
    };
    let community_id = if (mask & (1 << 7)) != 0 {
        Some(read_varint(buf, cur)?)
    } else {
        None
    };
    let source_loc = if (mask & (1 << 8)) != 0 {
        Some(read_str(buf, cur)?)
    } else {
        None
    };
    let complexity = if (mask & (1 << 9)) != 0 {
        read_varint(buf, cur)? as u32
    } else {
        0
    };
    let project_scope = if (mask & (1 << 10)) != 0 {
        Some(read_str(buf, cur)?)
    } else {
        None
    };
    let resource_uri = if (mask & (1 << 11)) != 0 {
        Some(read_str(buf, cur)?)
    } else {
        None
    };
    let okf_type = if (mask & (1 << 12)) != 0 {
        Some(read_str(buf, cur)?)
    } else {
        None
    };
    let mut extra_fm = BTreeMap::new();
    if (mask & (1 << 13)) != 0 {
        let len = read_varint(buf, cur)? as usize;
        for _ in 0..len {
            let k = read_str(buf, cur)?;
            let v = read_str(buf, cur)?;
            extra_fm.insert(k, v);
        }
    }
    let access = if (mask & (1 << 14)) != 0 {
        let vis = u8_to_access_vis(read_u8(buf, cur)?);
        let owner = read_str(buf, cur)?;
        let len = read_varint(buf, cur)? as usize;
        let mut allowed = BTreeSet::new();
        for _ in 0..len {
            allowed.insert(read_str(buf, cur)?);
        }
        AccessPolicy {
            owner,
            visibility: vis,
            allowed_agents: allowed,
        }
    } else {
        AccessPolicy::default()
    };
    let expires_at = if (mask & (1 << 15)) != 0 {
        Some(Timestamp(read_varint(buf, cur)?))
    } else {
        None
    };
    let memory_category = if (mask & (1 << 16)) != 0 {
        u8_to_memory_cat(read_u8(buf, cur)?)
    } else {
        None
    };
    let immutable = (mask & (1 << 17)) != 0;
    let custom_category = if (mask & (1 << 18)) != 0 {
        Some(read_str(buf, cur)?)
    } else {
        None
    };
    let index_fields = if (mask & (1 << 19)) != 0 {
        read_str_vec(buf, cur)?
    } else {
        Vec::new()
    };
    let geo_location = if (mask & (1 << 20)) != 0 {
        let gmask = read_u8(buf, cur)?;
        let lat = if (gmask & (1 << 0)) != 0 {
            Some(read_f64(buf, cur)?)
        } else {
            None
        };
        let lon = if (gmask & (1 << 1)) != 0 {
            Some(read_f64(buf, cur)?)
        } else {
            None
        };
        let region = if (gmask & (1 << 2)) != 0 {
            Some(read_str(buf, cur)?)
        } else {
            None
        };
        let zone = if (gmask & (1 << 3)) != 0 {
            Some(read_str(buf, cur)?)
        } else {
            None
        };
        Some(GeoLocation {
            lat,
            lon,
            region,
            zone,
        })
    } else {
        None
    };
    let claim_key = if (mask & (1 << 21)) != 0 {
        let subj = read_str(buf, cur)?;
        let pred = read_str(buf, cur)?;
        let scope = read_str(buf, cur)?;
        let val = read_str(buf, cur)?;
        Some(ClaimKey::new(&subj, &pred, &scope, &val))
    } else {
        None
    };
    let forget_after = if (mask & (1 << 22)) != 0 {
        Some(Timestamp(read_varint(buf, cur)?))
    } else {
        None
    };
    let forget_reason = if (mask & (1 << 23)) != 0 {
        Some(read_str(buf, cur)?)
    } else {
        None
    };
    let forgotten_at = if (mask & (1 << 24)) != 0 {
        Some(Timestamp(read_varint(buf, cur)?))
    } else {
        None
    };

    let mut draft = NodeDraft::new(kind, title, body, tx_from)
        .with_digest(digest)
        .with_valid_from(valid_from)
        .with_trust(trust, 0.85)
        .with_status(status)
        .with_tags(tags)
        .with_triggers(triggers)
        .with_workflow_steps(workflow_steps);
    if let Some(loc) = source_loc {
        draft = draft.with_source_loc(loc);
    }
    if complexity > 0 {
        draft = draft.with_complexity(complexity);
    }
    if let Some(ps) = project_scope {
        draft = draft.with_project_scope(ps);
    }
    if let Some(ck) = claim_key {
        draft = draft.with_claim(ck);
    }

    let new_id = store.insert_raw_node(draft);
    if let Some(node) = store.node_mut(new_id) {
        node.opinion = Opinion::new(belief, disbelief, uncertainty, 0.5);
        node.temporal.valid_to = valid_to;
        node.temporal.tx_to = tx_to;
        node.community_id = community_id;
        node.bandit.alpha = bandit_alpha;
        node.bandit.beta = bandit_beta;
        node.bandit.trials = bandit_trials;
        node.bandit.successes = bandit_successes;
        node.bandit.efficiency_ema = bandit_eff;
        node.bandit.baseline_ema = bandit_base;
        node.bandit.context_posteriors = bandit_ctx;
        if !actr_accesses.is_empty() {
            node.actr.accesses = actr_accesses;
        }
        node.version = version;
        node.resource_uri = resource_uri;
        node.okf_type = okf_type;
        node.extra_frontmatter = extra_fm;
        node.access = access;
        node.expires_at = expires_at;
        node.memory_category = memory_category;
        node.immutable = immutable;
        node.custom_category = custom_category;
        node.memory_tier = memory_tier;
        node.index_fields = index_fields;
        node.geo_location = geo_location;
        node.forget_after = forget_after;
        node.forget_reason = forget_reason;
        node.forgotten_at = forgotten_at;
    }
    id_map.insert(old_id, new_id);
    Ok(())
}

fn encode_edge_v2(e: &Hyperedge, out: &mut Vec<u8>) {
    out.push(edge_kind_to_u8(e.kind));
    let mut flags = 0_u8;
    if e.temporal.valid_to.is_some() {
        flags |= 1 << 0;
    }
    if (e.feedback_weight - 1.0).abs() > 1e-9 {
        flags |= 1 << 1;
    }
    if (e.hebbian_weight - 1.0).abs() > 1e-9 {
        flags |= 1 << 2;
    }
    if (e.base_weight - 1.0).abs() > 1e-9 {
        flags |= 1 << 3;
    }
    out.push(flags);
    write_str(&e.label, out);
    write_varint(e.temporal.valid_from.raw(), out);
    write_varint(e.temporal.tx_from.raw(), out);
    if let Some(vt) = e.temporal.valid_to {
        write_varint(vt.raw(), out);
    }
    if (flags & (1 << 3)) != 0 {
        write_f64(e.base_weight, out);
    }
    if (flags & (1 << 2)) != 0 {
        write_f64(e.hebbian_weight, out);
    }
    if (flags & (1 << 1)) != 0 {
        write_f64(e.feedback_weight, out);
    }
    write_varint(e.participants.len() as u64, out);
    for p in &e.participants {
        write_varint(p.node.raw(), out);
        let custom_w = (p.weight - 1.0).abs() > 1e-9;
        let role_byte = participant_role_to_u8(p.role) | if custom_w { 0x80 } else { 0 };
        out.push(role_byte);
        if custom_w {
            write_f64(p.weight, out);
        }
    }
}

fn decode_edge_v2(
    buf: &[u8],
    cur: &mut usize,
    store: &mut HypergraphStore,
    id_map: &BTreeMap<u64, NodeId>,
) -> Result<()> {
    let kind = u8_to_edge_kind(read_u8(buf, cur)?);
    let flags = read_u8(buf, cur)?;
    let label = read_str(buf, cur)?;
    let valid_from = Timestamp(read_varint(buf, cur)?);
    let tx_from = Timestamp(read_varint(buf, cur)?);
    let valid_to = if (flags & (1 << 0)) != 0 {
        Some(Timestamp(read_varint(buf, cur)?))
    } else {
        None
    };
    let base_weight = if (flags & (1 << 3)) != 0 {
        read_f64(buf, cur)?
    } else {
        1.0
    };
    let hebbian = if (flags & (1 << 2)) != 0 {
        read_f64(buf, cur)?
    } else {
        1.0
    };
    let feedback_w = if (flags & (1 << 1)) != 0 {
        read_f64(buf, cur)?
    } else {
        1.0
    };
    let pcount = read_varint(buf, cur)? as usize;
    let mut participants = Vec::with_capacity(pcount.min(256));
    for _ in 0..pcount {
        let old_nid = read_varint(buf, cur)?;
        let rb = read_u8(buf, cur)?;
        let role = u8_to_participant_role(rb & 0x7f);
        let weight = if (rb & 0x80) != 0 {
            read_f64(buf, cur)?
        } else {
            1.0
        };
        if let Some(&mapped) = id_map.get(&old_nid) {
            participants.push(Participant::weighted(mapped, role, weight));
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
        edge.feedback_weight = feedback_w;
        edge.temporal.valid_to = valid_to;
    }
    Ok(())
}

// Compact 1-byte enum mappings
const fn node_kind_to_u8(k: NodeKind) -> u8 {
    match k {
        NodeKind::RawSource => 0,
        NodeKind::WikiPage => 1,
        NodeKind::Entity => 2,
        NodeKind::Fact => 3,
        NodeKind::Skill => 4,
        NodeKind::Workflow => 5,
        NodeKind::Episode => 6,
    }
}
const fn u8_to_node_kind(b: u8) -> NodeKind {
    match b {
        0 => NodeKind::RawSource,
        1 => NodeKind::WikiPage,
        2 => NodeKind::Entity,
        4 => NodeKind::Skill,
        5 => NodeKind::Workflow,
        6 => NodeKind::Episode,
        _ => NodeKind::Fact,
    }
}
const fn node_status_to_u8(s: NodeStatus) -> u8 {
    match s {
        NodeStatus::Active => 0,
        NodeStatus::Candidate => 1,
        NodeStatus::Superseded => 2,
        NodeStatus::Disputed => 3,
        NodeStatus::Archived => 4,
    }
}
const fn u8_to_node_status(b: u8) -> NodeStatus {
    match b {
        1 => NodeStatus::Candidate,
        2 => NodeStatus::Superseded,
        3 => NodeStatus::Disputed,
        4 => NodeStatus::Archived,
        _ => NodeStatus::Active,
    }
}
const fn source_trust_to_u8(t: SourceTrust) -> u8 {
    match t {
        SourceTrust::VerifiedTest => 0,
        SourceTrust::HumanSpec => 1,
        SourceTrust::CuratedWiki => 2,
        SourceTrust::AgentObserved => 3,
        SourceTrust::AgentInferred => 4,
        SourceTrust::Unverified => 5,
    }
}
const fn u8_to_source_trust(b: u8) -> SourceTrust {
    match b {
        0 => SourceTrust::VerifiedTest,
        1 => SourceTrust::HumanSpec,
        2 => SourceTrust::CuratedWiki,
        4 => SourceTrust::AgentInferred,
        5 => SourceTrust::Unverified,
        _ => SourceTrust::AgentObserved,
    }
}
const fn memory_tier_to_u8(t: MemoryTier) -> u8 {
    match t {
        MemoryTier::WorkingL1 => 0,
        MemoryTier::LongTermL2 => 1,
        MemoryTier::ActivationL3 => 2,
    }
}
const fn u8_to_memory_tier(b: u8) -> MemoryTier {
    match b {
        0 => MemoryTier::WorkingL1,
        2 => MemoryTier::ActivationL3,
        _ => MemoryTier::LongTermL2,
    }
}
const fn access_vis_to_u8(v: AccessVisibility) -> u8 {
    match v {
        AccessVisibility::Public => 0,
        AccessVisibility::Shared => 1,
        AccessVisibility::Private => 2,
    }
}
const fn u8_to_access_vis(b: u8) -> AccessVisibility {
    match b {
        1 => AccessVisibility::Shared,
        2 => AccessVisibility::Private,
        _ => AccessVisibility::Public,
    }
}
const fn memory_cat_to_u8(c: MemoryCategory) -> u8 {
    match c {
        MemoryCategory::Profile => 0,
        MemoryCategory::Preference => 1,
        MemoryCategory::Entity => 2,
        MemoryCategory::Event => 3,
        MemoryCategory::Case => 4,
        MemoryCategory::Pattern => 5,
    }
}
const fn u8_to_memory_cat(b: u8) -> Option<MemoryCategory> {
    match b {
        0 => Some(MemoryCategory::Profile),
        1 => Some(MemoryCategory::Preference),
        2 => Some(MemoryCategory::Entity),
        3 => Some(MemoryCategory::Event),
        4 => Some(MemoryCategory::Case),
        5 => Some(MemoryCategory::Pattern),
        _ => None,
    }
}
const fn edge_kind_to_u8(k: EdgeKind) -> u8 {
    match k {
        EdgeKind::Evidence => 0,
        EdgeKind::FactRelation => 1,
        EdgeKind::Supersedes => 2,
        EdgeKind::Contradicts => 3,
        EdgeKind::Supports => 4,
        EdgeKind::WorkflowStep => 5,
        EdgeKind::SkillAppliesTo => 6,
        EdgeKind::SkillRequires => 7,
        EdgeKind::SkillFailsUnder => 8,
        EdgeKind::EpisodeTrace => 9,
        EdgeKind::WikiLink => 10,
        EdgeKind::Community => 11,
        EdgeKind::CodeImports => 12,
        EdgeKind::CodeDefines => 13,
        EdgeKind::CodeCalls => 14,
        EdgeKind::CodeExtends => 15,
        EdgeKind::SchemaReferences => 16,
        EdgeKind::Demonstrates => 17,
        EdgeKind::DocDriftsFrom => 18,
        EdgeKind::ContainsPassage => 19,
        EdgeKind::NextPassage => 20,
        EdgeKind::MentionsEntity => 21,
        EdgeKind::CoAccessed => 22,
        EdgeKind::BelongsToSet => 23,
        EdgeKind::MemoryExtends => 24,
        EdgeKind::Derives => 25,
    }
}
const fn u8_to_edge_kind(b: u8) -> EdgeKind {
    match b {
        0 => EdgeKind::Evidence,
        1 => EdgeKind::FactRelation,
        2 => EdgeKind::Supersedes,
        3 => EdgeKind::Contradicts,
        4 => EdgeKind::Supports,
        5 => EdgeKind::WorkflowStep,
        6 => EdgeKind::SkillAppliesTo,
        7 => EdgeKind::SkillRequires,
        8 => EdgeKind::SkillFailsUnder,
        9 => EdgeKind::EpisodeTrace,
        11 => EdgeKind::Community,
        12 => EdgeKind::CodeImports,
        13 => EdgeKind::CodeDefines,
        14 => EdgeKind::CodeCalls,
        15 => EdgeKind::CodeExtends,
        16 => EdgeKind::SchemaReferences,
        17 => EdgeKind::Demonstrates,
        18 => EdgeKind::DocDriftsFrom,
        19 => EdgeKind::ContainsPassage,
        20 => EdgeKind::NextPassage,
        21 => EdgeKind::MentionsEntity,
        22 => EdgeKind::CoAccessed,
        23 => EdgeKind::BelongsToSet,
        24 => EdgeKind::MemoryExtends,
        25 => EdgeKind::Derives,
        _ => EdgeKind::WikiLink,
    }
}
const fn participant_role_to_u8(r: ParticipantRole) -> u8 {
    match r {
        ParticipantRole::Subject => 0,
        ParticipantRole::Object => 1,
        ParticipantRole::Context => 2,
        ParticipantRole::Source => 3,
        ParticipantRole::Older => 4,
        ParticipantRole::Newer => 5,
        ParticipantRole::Procedure => 6,
        ParticipantRole::Precondition => 7,
        ParticipantRole::Output => 8,
        ParticipantRole::Member => 9,
    }
}
const fn u8_to_participant_role(b: u8) -> ParticipantRole {
    match b {
        0 => ParticipantRole::Subject,
        1 => ParticipantRole::Object,
        2 => ParticipantRole::Context,
        3 => ParticipantRole::Source,
        4 => ParticipantRole::Older,
        5 => ParticipantRole::Newer,
        6 => ParticipantRole::Procedure,
        7 => ParticipantRole::Precondition,
        8 => ParticipantRole::Output,
        _ => ParticipantRole::Member,
    }
}

// Low-level primitive readers/writers
fn write_str(s: &str, out: &mut Vec<u8>) {
    write_varint(s.len() as u64, out);
    out.extend_from_slice(s.as_bytes());
}
fn write_str_vec(items: &[String], out: &mut Vec<u8>) {
    write_varint(items.len() as u64, out);
    for s in items {
        write_str(s, out);
    }
}
fn write_f64(v: f64, out: &mut Vec<u8>) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn read_u8(buf: &[u8], cur: &mut usize) -> Result<u8> {
    let b = *buf
        .get(*cur)
        .ok_or_else(|| WikiError::Parse("unexpected EOF in .awbin".to_string()))?;
    *cur += 1;
    Ok(b)
}
fn read_f64(buf: &[u8], cur: &mut usize) -> Result<f64> {
    let end = cur
        .checked_add(8)
        .filter(|&e| e <= buf.len())
        .ok_or_else(|| WikiError::Parse("truncated f64 in .awbin".to_string()))?;
    let mut arr = [0_u8; 8];
    arr.copy_from_slice(&buf[*cur..end]);
    *cur = end;
    Ok(f64::from_le_bytes(arr))
}
fn read_str(buf: &[u8], cur: &mut usize) -> Result<String> {
    let len = read_varint(buf, cur)? as usize;
    let end = cur
        .checked_add(len)
        .filter(|&e| e <= buf.len())
        .ok_or_else(|| WikiError::Parse("truncated string in .awbin".to_string()))?;
    let s = std::str::from_utf8(&buf[*cur..end])
        .map_err(|e| WikiError::Parse(format!("invalid utf-8 in .awbin: {e}")))?
        .to_string();
    *cur = end;
    Ok(s)
}
fn read_str_vec(buf: &[u8], cur: &mut usize) -> Result<Vec<String>> {
    let len = read_varint(buf, cur)? as usize;
    let mut v = Vec::with_capacity(len.min(4096));
    for _ in 0..len {
        v.push(read_str(buf, cur)?);
    }
    Ok(v)
}

fn intern(s: &str, idx: &mut HashMap<String, u32>, vec: &mut Vec<String>) -> u32 {
    if let Some(&id) = idx.get(s) {
        return id;
    }
    let id = vec.len() as u32;
    vec.push(s.to_string());
    idx.insert(s.to_string(), id);
    id
}

fn collect_interned_strings(v: &JsonValue, idx: &mut HashMap<String, u32>, vec: &mut Vec<String>) {
    match v {
        JsonValue::Object(map) => {
            for (k, val) in map {
                intern(k, idx, vec);
                collect_interned_strings(val, idx, vec);
            }
        }
        JsonValue::Array(arr) => {
            for item in arr {
                collect_interned_strings(item, idx, vec);
            }
        }
        JsonValue::String(s) => {
            if s.len() <= 32 {
                intern(s, idx, vec);
            }
        }
        JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_) => {}
    }
}

fn encode_value(v: &JsonValue, dict: &HashMap<String, u32>, out: &mut Vec<u8>) {
    match v {
        JsonValue::Null => out.push(TAG_NULL),
        JsonValue::Bool(false) => out.push(TAG_FALSE),
        JsonValue::Bool(true) => out.push(TAG_TRUE),
        JsonValue::Number(n) => {
            if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= 9_007_199_254_740_991.0 {
                out.push(TAG_UINT);
                write_varint(*n as u64, out);
            } else {
                out.push(TAG_F64);
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        JsonValue::String(s) => {
            if let Some(&id) = dict.get(s) {
                out.push(TAG_STR_INTERNED);
                write_varint(u64::from(id), out);
            } else {
                out.push(TAG_STR_RAW);
                write_varint(s.len() as u64, out);
                out.extend_from_slice(s.as_bytes());
            }
        }
        JsonValue::Array(arr) => {
            out.push(TAG_ARRAY);
            write_varint(arr.len() as u64, out);
            for item in arr {
                encode_value(item, dict, out);
            }
        }
        JsonValue::Object(map) => {
            out.push(TAG_OBJECT);
            write_varint(map.len() as u64, out);
            for (k, val) in map {
                let kid = dict.get(k).copied().unwrap_or(0);
                write_varint(u64::from(kid), out);
                encode_value(val, dict, out);
            }
        }
    }
}

fn decode_value(buf: &[u8], cur: &mut usize, dict: &[String], depth: usize) -> Result<JsonValue> {
    if depth > 64 {
        return Err(WikiError::Parse(
            ".awbin nesting depth exceeded".to_string(),
        ));
    }
    let tag = read_u8(buf, cur)?;
    match tag {
        TAG_NULL => Ok(JsonValue::Null),
        TAG_FALSE => Ok(JsonValue::Bool(false)),
        TAG_TRUE => Ok(JsonValue::Bool(true)),
        TAG_UINT => Ok(JsonValue::Number(read_varint(buf, cur)? as f64)),
        TAG_F64 => Ok(JsonValue::Number(read_f64(buf, cur)?)),
        TAG_STR_INTERNED => {
            let id = read_varint(buf, cur)? as usize;
            let s = dict
                .get(id)
                .ok_or_else(|| WikiError::Parse(format!("invalid .awbin dict id {id}")))?;
            Ok(JsonValue::String(s.clone()))
        }
        TAG_STR_RAW => Ok(JsonValue::String(read_str(buf, cur)?)),
        TAG_ARRAY => {
            let len = read_varint(buf, cur)? as usize;
            let mut items = Vec::with_capacity(len.min(65_536));
            for _ in 0..len {
                items.push(decode_value(buf, cur, dict, depth + 1)?);
            }
            Ok(JsonValue::Array(items))
        }
        TAG_OBJECT => {
            let len = read_varint(buf, cur)? as usize;
            let mut map = BTreeMap::new();
            for _ in 0..len {
                let kid = read_varint(buf, cur)? as usize;
                let key = dict
                    .get(kid)
                    .ok_or_else(|| WikiError::Parse(format!("invalid .awbin key id {kid}")))?
                    .clone();
                let val = decode_value(buf, cur, dict, depth + 1)?;
                map.insert(key, val);
            }
            Ok(JsonValue::Object(map))
        }
        other => Err(WikiError::Parse(format!("unknown .awbin tag {other}"))),
    }
}

fn write_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn read_varint(buf: &[u8], cur: &mut usize) -> Result<u64> {
    let mut out = 0_u64;
    let mut shift = 0_u32;
    for _ in 0..10 {
        let b = *buf
            .get(*cur)
            .ok_or_else(|| WikiError::Parse("truncated varint in .awbin".to_string()))?;
        *cur += 1;
        out |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(WikiError::Parse("overlong varint in .awbin".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::persistence::encode_full_snapshot_json;
    use crate::model::{NodeDraft, NodeKind, SourceTrust, Timestamp};
    use crate::retrieval::{CanvasNodeKind, CanvasStatus, CcrCache};

    #[test]
    fn awbin_v2_direct_typed_is_smaller_preserves_canvases_and_companion_stamp_works() {
        let mut store = HypergraphStore::new();
        let now = Timestamp::new(1_000);
        let mut ids = Vec::new();
        for i in 0..120 {
            let id = store.insert_raw_node(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Invariant #{i}"),
                    format!("Service shard {i} enforces SHA-256 verification on startup."),
                    now,
                )
                .with_tags(["storage", "security"])
                .with_trust(SourceTrust::HumanSpec, 0.95)
                .with_geo_location(GeoLocation::coords(50.11, 8.68).with_region("eu-west")),
            );
            ids.push(id);
        }
        let _ = store.add_hyperedge(
            EdgeKind::FactRelation,
            "verifies",
            vec![
                Participant::new(ids[0], ParticipantRole::Subject),
                Participant::new(ids[1], ParticipantRole::Object),
            ],
            1.25,
            Opinion::default(),
            BiTemporal::at(now),
        );
        let mut canvases = BTreeMap::new();
        let mut ccr = CcrCache::new();
        let mut c = WorkingCanvas::new("sess-bin", "Verify binary snapshot", now);
        c.record_step(
            &mut ccr,
            CanvasNodeKind::Fix,
            CanvasStatus::Succeeded,
            "Added AWBN v2 direct-typed codec",
            None,
            None,
            None,
            None,
            now,
        );
        canvases.insert("sess-bin".to_string(), c);

        let manifest = SyncManifest::default();
        let json_len = encode_full_snapshot_json(&store, &manifest)
            .to_json_string()
            .len();
        let (mut bin, info) = encode_binary_snapshot(&store, &manifest, &canvases);
        assert!(
            bin.len() < json_len,
            "expected .awbin ({}) < JSON ({json_len})",
            bin.len()
        );
        assert_eq!(info.canvases_count, 1);

        let (restored, _, restored_canvases, _) = decode_binary_snapshot(&bin).expect("decode");
        assert_eq!(restored.node_count(), 120);
        assert_eq!(restored.edge_count(), 1);
        assert!(
            restored
                .node(ids[0])
                .and_then(|n| n.geo_location.as_ref())
                .is_some_and(|g| g.matches_region("eu-west"))
        );
        assert!(restored_canvases.contains_key("sess-bin"));
        assert_eq!(restored_canvases["sess-bin"].nodes.len(), 2);

        // Single-bit flip must be rejected by SHA-256 integrity check!
        bin[20] ^= 0x01;
        assert!(decode_binary_snapshot(&bin).is_err());

        // Companion .awbin freshness stamp hits when json unchanged, misses when json modified!
        let tmp = std::env::temp_dir().join(format!("awbin_v2_comp_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let jp = tmp.join("store.json");
        crate::io::save_full_snapshot(&store, &manifest, &jp).expect("save json");
        save_companion_binary_cache(&store, &manifest, &canvases, &jp).expect("save comp");
        let hit = try_load_fresh_companion_binary(&jp).expect("try load");
        assert!(hit.is_some());
        // Mutating JSON invalidates companion stamp immediately!
        fs::write(&jp, format!("{} ", fs::read_to_string(&jp).expect("read"))).expect("edit");
        let miss = try_load_fresh_companion_binary(&jp).expect("try miss");
        assert!(miss.is_none());
        let _ = fs::remove_dir_all(&tmp);
    }
}
