//! Compact Pure-`std` Checksummed Binary Snapshot Store (`.awbin` `AWBN` v1,
//! `#![forbid(unsafe_code)]`, 0 external crates).
//!
//! Eliminates JSON text serialization overhead and repeated field-name bloat by:
//! 1. **String-Interned Dictionary Table:** stores all repeated object keys and short enum tags
//!    once as LEB128 varint indices instead of repeating 30+ JSON keys on every node.
//! 2. **Binary Primitive Framing:** encodes integers via unsigned LEB128 varints, `f64` directly
//!    as 8 little-endian IEEE-754 bytes (zero decimal parsing/formatting!), and UTF-8 strings
//!    with raw byte lengths (zero quote-escaping!).
//! 3. **End-to-End FIPS 180-4 SHA-256 Integrity Trailer:** appends a 32-byte SHA-256 digest over
//!    the entire frame so any truncated write or single-bit corruption is detected immediately
//!    before allocation or deserialization.
//! 4. **Lossless `WorkingCanvas` Persistence:** preserves active Mermaid working canvases alongside
//!    the full `HypergraphStore` and `SyncManifest`.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::ingest::SyncManifest;
use crate::io::crypto_log::{hash_to_hex, sha256};
use crate::io::json::JsonValue;
use crate::io::persistence::{decode_full_snapshot_json, encode_full_snapshot_json};
use crate::retrieval::WorkingCanvas;

/// 4-byte file header magic (`"AWBN"`).
pub const AWBIN_MAGIC: &[u8; 4] = b"AWBN";
/// Current `.awbin` binary format version.
pub const AWBIN_VERSION: u16 = 1;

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
    /// Number of interned string dictionary entries.
    pub dict_entries: usize,
    /// Number of `WorkingCanvas` sessions stored inside the binary frame.
    pub canvases_count: usize,
    /// Hex-encoded FIPS 180-4 SHA-256 integrity digest.
    pub sha256_hex: String,
}

/// Encodes `(store, manifest, canvases)` into a deterministic, SHA-256-checksummed `AWBN` v1
/// byte buffer with string-table interning.
#[must_use]
pub fn encode_binary_snapshot(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    canvases: &BTreeMap<String, WorkingCanvas>,
) -> (Vec<u8>, BinarySnapshotInfo) {
    let mut root = encode_full_snapshot_json(store, manifest);
    if !canvases.is_empty()
        && let JsonValue::Object(ref mut map) = root
    {
        let arr: Vec<JsonValue> = canvases.values().map(WorkingCanvas::to_json).collect();
        map.insert("working_canvases".to_string(), JsonValue::Array(arr));
    }

    // Pass 1: build interned dictionary for object keys + short repeated string values.
    let mut dict_idx: HashMap<String, u32> = HashMap::new();
    let mut dict_vec: Vec<String> = Vec::new();
    collect_interned_strings(&root, &mut dict_idx, &mut dict_vec);

    // Pass 2: encode payload body using compact LEB128 varints & interned IDs.
    let mut body = Vec::with_capacity(4096);
    encode_value(&root, &dict_idx, &mut body);

    // Assemble final frame: MAGIC(4) | VERSION(2) | FLAGS(1) | DICT | BODY | SHA256(32).
    let mut out = Vec::with_capacity(64 + body.len() + dict_vec.len() * 12);
    out.extend_from_slice(AWBIN_MAGIC);
    out.extend_from_slice(&AWBIN_VERSION.to_le_bytes());
    out.push(u8::from(!canvases.is_empty()));
    write_varint(dict_vec.len() as u64, &mut out);
    for s in &dict_vec {
        write_varint(s.len() as u64, &mut out);
        out.extend_from_slice(s.as_bytes());
    }
    write_varint(body.len() as u64, &mut out);
    out.extend_from_slice(&body);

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

/// Decodes and verifies a SHA-256-checksummed `AWBN` v1 byte slice back into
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
    if ver != AWBIN_VERSION {
        return Err(WikiError::Parse(format!(
            "unsupported .awbin version {ver} (expected {AWBIN_VERSION})"
        )));
    }
    let mut cur = 7_usize;
    let dict_len = read_varint(payload, &mut cur)? as usize;
    if dict_len > 2_000_000 {
        return Err(WikiError::Parse(
            ".awbin dictionary exceeds safety cap".to_string(),
        ));
    }
    let mut dict = Vec::with_capacity(dict_len);
    for _ in 0..dict_len {
        let slen = read_varint(payload, &mut cur)? as usize;
        let end = cur
            .checked_add(slen)
            .filter(|&e| e <= payload.len())
            .ok_or_else(|| WikiError::Parse("truncated .awbin dictionary string".to_string()))?;
        let s = std::str::from_utf8(&payload[cur..end])
            .map_err(|e| WikiError::Parse(format!("invalid utf-8 in .awbin dict: {e}")))?
            .to_string();
        cur = end;
        dict.push(s);
    }
    let body_len = read_varint(payload, &mut cur)? as usize;
    let body_end = cur
        .checked_add(body_len)
        .filter(|&e| e <= payload.len())
        .ok_or_else(|| WikiError::Parse("truncated .awbin body".to_string()))?;
    let body = &payload[cur..body_end];
    let mut bcur = 0_usize;
    let root = decode_value(body, &mut bcur, &dict, 0)?;

    let mut canvases = BTreeMap::new();
    if let Some(arr) = root.field("working_canvases").and_then(JsonValue::as_array) {
        for item in arr {
            if let Some(c) = WorkingCanvas::from_json(item) {
                canvases.insert(c.session_id.clone(), c);
            }
        }
    }
    let (store, manifest) = decode_full_snapshot_json(&root)?;
    let info = BinarySnapshotInfo {
        bytes: bytes.len(),
        dict_entries: dict.len(),
        canvases_count: canvases.len(),
        sha256_hex: hash_to_hex(&expected),
    };
    Ok((store, manifest, canvases, info))
}

/// Atomically writes a SHA-256-checksummed `.awbin` binary snapshot to `path`.
pub fn save_binary_snapshot(
    store: &HypergraphStore,
    manifest: &SyncManifest,
    canvases: &BTreeMap<String, WorkingCanvas>,
    path: impl AsRef<Path>,
) -> Result<BinarySnapshotInfo> {
    let (buf, info) = encode_binary_snapshot(store, manifest, canvases);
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
            .unwrap_or("store.awbin"),
        std::process::id()
    );
    let tmp_path = target.with_file_name(tmp_name);
    fs::write(&tmp_path, &buf)?;
    fs::rename(&tmp_path, target)?;
    Ok(info)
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
            // Intern short enum-like / tag strings (<= 32 bytes) that repeat across nodes.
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
    let tag = *buf
        .get(*cur)
        .ok_or_else(|| WikiError::Parse("unexpected EOF in .awbin value".to_string()))?;
    *cur += 1;
    match tag {
        TAG_NULL => Ok(JsonValue::Null),
        TAG_FALSE => Ok(JsonValue::Bool(false)),
        TAG_TRUE => Ok(JsonValue::Bool(true)),
        TAG_UINT => {
            let n = read_varint(buf, cur)?;
            Ok(JsonValue::Number(n as f64))
        }
        TAG_F64 => {
            let end = cur
                .checked_add(8)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| WikiError::Parse("truncated f64 in .awbin".to_string()))?;
            let mut arr = [0_u8; 8];
            arr.copy_from_slice(&buf[*cur..end]);
            *cur = end;
            Ok(JsonValue::Number(f64::from_le_bytes(arr)))
        }
        TAG_STR_INTERNED => {
            let id = read_varint(buf, cur)? as usize;
            let s = dict
                .get(id)
                .ok_or_else(|| WikiError::Parse(format!("invalid .awbin dict id {id}")))?;
            Ok(JsonValue::String(s.clone()))
        }
        TAG_STR_RAW => {
            let len = read_varint(buf, cur)? as usize;
            let end = cur
                .checked_add(len)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| WikiError::Parse("truncated string in .awbin".to_string()))?;
            let s = std::str::from_utf8(&buf[*cur..end])
                .map_err(|e| WikiError::Parse(format!("invalid utf-8 in .awbin: {e}")))?
                .to_string();
            *cur = end;
            Ok(JsonValue::String(s))
        }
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
    use crate::model::{NodeDraft, NodeKind, SourceTrust, Timestamp};
    use crate::retrieval::{CanvasNodeKind, CanvasStatus, CcrCache};

    #[test]
    fn awbin_roundtrip_is_smaller_than_json_preserves_canvases_and_detects_tampering() {
        let mut store = HypergraphStore::new();
        let now = Timestamp::new(1_000);
        for i in 0..120 {
            store.insert_raw_node(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Invariant #{i}"),
                    format!("Service shard {i} enforces SHA-256 verification on startup."),
                    now,
                )
                .with_tags(["storage", "security"])
                .with_trust(SourceTrust::HumanSpec, 0.95),
            );
        }
        let mut canvases = BTreeMap::new();
        let mut ccr = CcrCache::new();
        let mut c = WorkingCanvas::new("sess-bin", "Verify binary snapshot", now);
        c.record_step(
            &mut ccr,
            CanvasNodeKind::Fix,
            CanvasStatus::Succeeded,
            "Added SHA-256 trailer",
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
        assert!(restored_canvases.contains_key("sess-bin"));
        assert_eq!(restored_canvases["sess-bin"].nodes.len(), 2);

        // Single-bit flip must be rejected by SHA-256 integrity check!
        bin[20] ^= 0x01;
        assert!(decode_binary_snapshot(&bin).is_err());
    }
}
