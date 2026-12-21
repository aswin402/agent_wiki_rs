//! Pure-`std` Cryptographic Trust Core: FIPS 180-4 `SHA-256` & `SHA-512`, RFC 2104 `HMAC-SHA256`,
//! RFC 8032 `Ed25519` asymmetric signatures, RFC 8785 JSON Canonicalization Scheme (`JCS`), and
//! RFC 6962 Binary Merkle Transparency Log (`therandomsecurityguy/signet`-inspired, 0 external
//! crates, `#![forbid(unsafe_code)]`).
//!
//! Provides collision-resistant digests, keyed HMAC & public-key `Ed25519` attestations,
//! deterministic cross-platform JSON canonicalization, lossless JSON log persistence, and
//! verifiable $O(\log N)$ Merkle inclusion & append-only consistency proofs with split-view detection.

use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::io::json::JsonValue;
use crate::model::Timestamp;

/// 32-byte `SHA-256` digest.
pub type Hash32 = [u8; 32];

/// 64-byte `SHA-512` digest or `Ed25519` signature.
pub type Bytes64 = [u8; 64];

// =============================================================================
// 1. FIPS 180-4 SHA-256 (Pure std, #![forbid(unsafe_code)])
// =============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Computes the exact FIPS 180-4 `SHA-256` digest of `data`.
#[must_use]
pub fn sha256(data: &[u8]) -> Hash32 {
    let mut state = SHA256_IV;
    let bit_len = (data.len() as u64).wrapping_mul(8);

    // Pad message: data || 0x80 || 0x00... || big-endian u64 bit_len (multiple of 64 bytes).
    let rem = data.len() % 64;
    let pad_zeros = if rem < 56 { 55 - rem } else { 119 - rem };
    let mut padded = Vec::with_capacity(data.len() + 1 + pad_zeros + 8);
    padded.extend_from_slice(data);
    padded.push(0x80);
    padded.resize(padded.len() + pad_zeros, 0);
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        sha256_compress(&mut state, chunk);
    }

    let mut out = [0_u8; 32];
    for (idx, &word) in state.iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[allow(clippy::many_single_char_names)]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0_u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Formats a [`Hash32`] as 64 lowercase hexadecimal characters.
#[must_use]
pub fn hash_to_hex(hash: &Hash32) -> String {
    let mut s = String::with_capacity(64);
    for &b in hash {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Parses a 64-character hexadecimal string back into [`Hash32`].
#[must_use]
pub fn hex_to_hash(hex: &str) -> Option<Hash32> {
    let clean = hex.trim();
    if clean.len() != 64 {
        return None;
    }
    let mut out = [0_u8; 32];
    for (idx, slot) in out.iter_mut().enumerate() {
        let byte = u8::from_str_radix(&clean[idx * 2..idx * 2 + 2], 16).ok()?;
        *slot = byte;
    }
    Some(out)
}

/// Computes lowercase hex `SHA-256` digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    hash_to_hex(&sha256(data))
}

// =============================================================================
// 2. RFC 2104 HMAC-SHA256 & Constant-Time Verification
// =============================================================================

/// Computes RFC 2104 `HMAC-SHA256(key, msg)`.
#[must_use]
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> Hash32 {
    let mut key_block = [0_u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut inner_buf = Vec::with_capacity(64 + msg.len());
    for &kb in &key_block {
        inner_buf.push(kb ^ 0x36);
    }
    inner_buf.extend_from_slice(msg);
    let inner_hash = sha256(&inner_buf);

    let mut outer_buf = [0_u8; 96];
    for (i, &kb) in key_block.iter().enumerate() {
        outer_buf[i] = kb ^ 0x5c;
    }
    outer_buf[64..96].copy_from_slice(&inner_hash);
    sha256(&outer_buf)
}

/// Computes lowercase hex `HMAC-SHA256(key, msg)`.
#[must_use]
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    hash_to_hex(&hmac_sha256(key, msg))
}

/// Constant-time verification of a hex `HMAC-SHA256` signature.
#[must_use]
pub fn verify_hmac_sha256_hex(key: &[u8], msg: &[u8], expected_hex: &str) -> bool {
    let Some(expected) = hex_to_hash(expected_hex) else {
        return false;
    };
    let actual = hmac_sha256(key, msg);
    ct_eq_32(&actual, &expected)
}

#[inline]
fn ct_eq_32(a: &Hash32, b: &Hash32) -> bool {
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// =============================================================================
// 3. RFC 8785 JSON Canonicalization Scheme (JCS)
// =============================================================================

/// Serializes `value` into deterministic **RFC 8785 JCS** canonical JSON:
/// - Object keys sorted by UTF-16 code units (RFC 8785 §3.2.3)
/// - Zero extraneous whitespace
/// - Normalized IEEE 754 numbers (`-0.0` -> `0`, exact integer formatting)
/// - Minimal RFC 8785 string escaping
#[must_use]
pub fn jcs_canonicalize(value: &JsonValue) -> String {
    let mut out = String::new();
    write_jcs(value, &mut out);
    out
}

fn write_jcs(val: &JsonValue, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => write_jcs_number(*n, out),
        JsonValue::String(s) => write_jcs_string(s, out),
        JsonValue::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_jcs(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            // Sort by UTF-16 code-unit order per RFC 8785 Section 3.2.3!
            let mut sorted: Vec<(&String, &JsonValue)> = entries.iter().collect();
            sorted.sort_by(|(a, _), (b, _)| cmp_utf16_code_units(a, b));
            out.push('{');
            for (i, (k, v)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_jcs_string(k, out);
                out.push(':');
                write_jcs(v, out);
            }
            out.push('}');
        }
    }
}

fn cmp_utf16_code_units(a: &str, b: &str) -> std::cmp::Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

fn write_jcs_number(n: f64, out: &mut String) {
    if !n.is_finite() {
        out.push_str("null");
        return;
    }
    if n == 0.0 {
        out.push('0');
        return;
    }
    // Emit exact integer representation when representable cleanly in IEEE 754 safe integer range.
    if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
        let _ = write!(out, "{}", n as i64);
    } else {
        let _ = write!(out, "{n}");
    }
}

fn write_jcs_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// =============================================================================
// 4. RFC 6962 Binary Merkle Transparency Log (Inclusion + Consistency Proofs)
// =============================================================================

/// Single immutable leaf entry recorded in a [`TransparencyLog`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransparencyEntry {
    /// 0-indexed append sequence number.
    pub leaf_index: usize,
    /// Governance event kind (e.g. `"skill_published"`, `"skill_certified"`, `"skill_revoked"`).
    pub event_type: String,
    /// RFC 8785 JCS canonical JSON payload.
    pub canonical_payload: String,
    /// Domain-separated RFC 6962 leaf digest `SHA256(0x00 || canonical_payload)`.
    pub leaf_hash: Hash32,
    /// Logical timestamp when logged.
    pub timestamp: Timestamp,
}

/// Signed/hashed Merkle tree checkpoint anchoring the log at `tree_size`.
/// Signed checkpoint summarizing a prefix of the RFC 6962 [`TransparencyLog`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogCheckpoint {
    /// Number of leaves covered by this checkpoint.
    pub tree_size: usize,
    /// RFC 6962 Merkle Tree Head (`MTH`) root digest.
    pub root_hash: Hash32,
    /// Timestamp when checkpoint was issued.
    pub timestamp: Timestamp,
    /// Optional `HMAC-SHA256` checkpoint witness signature (hex).
    pub witness_sig: Option<String>,
}

impl LogCheckpoint {
    /// Verifies this checkpoint's witness `HMAC-SHA256` signature against `witness_key`.
    #[must_use]
    pub fn verify_witness(&self, witness_key: &[u8]) -> bool {
        verify_checkpoint_sig(witness_key, self)
    }
}

/// $O(\log N)$ RFC 6962 Merkle audit path proving `leaf_index` belongs to `tree_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleInclusionProof {
    /// Leaf index in `0..tree_size`.
    pub leaf_index: usize,
    /// Tree size anchored by the checkpoint root.
    pub tree_size: usize,
    /// Audit path sibling hashes from bottom up to root.
    pub audit_path: Vec<Hash32>,
}

/// $O(\log N)$ RFC 6962 Merkle consistency proof proving `second_size` is a strict append-only
/// extension of `first_size` (zero retroactive edits or split-view tampering).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleConsistencyProof {
    /// Earlier checkpoint tree size.
    pub first_size: usize,
    /// Later checkpoint tree size (`>= first_size`).
    pub second_size: usize,
    /// Consistency proof hashes emitted by RFC 6962 `SUBPROOF`.
    pub proof_hashes: Vec<Hash32>,
}

/// Append-only RFC 6962 Merkle Transparency Log supporting $O(\log N)$ inclusion & consistency proofs.
#[derive(Debug, Clone, Default)]
pub struct TransparencyLog {
    /// Ordered append-only entries.
    pub entries: Vec<TransparencyEntry>,
    /// Historical checkpoints recorded over time (for split-view / consistency verification).
    pub checkpoints: Vec<LogCheckpoint>,
}

impl TransparencyLog {
    /// Creates an empty [`TransparencyLog`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of logged governance entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entries have been logged.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Appends a JSON governance event (canonicalized via RFC 8785 JCS) and returns
    /// `(leaf_index, LogCheckpoint)`. If `witness_key` is provided, signs the checkpoint with `HMAC-SHA256`.
    pub fn append_json(
        &mut self,
        event_type: impl Into<String>,
        payload: &JsonValue,
        timestamp: Timestamp,
        witness_key: Option<&[u8]>,
    ) -> (usize, LogCheckpoint) {
        let canonical = jcs_canonicalize(payload);
        self.append_canonical(event_type, canonical, timestamp, witness_key)
    }

    /// Appends an already-canonicalized UTF-8 payload string.
    pub fn append_canonical(
        &mut self,
        event_type: impl Into<String>,
        canonical_payload: String,
        timestamp: Timestamp,
        witness_key: Option<&[u8]>,
    ) -> (usize, LogCheckpoint) {
        let leaf_index = self.entries.len();
        let leaf_hash = rfc6962_leaf_hash(canonical_payload.as_bytes());
        self.entries.push(TransparencyEntry {
            leaf_index,
            event_type: event_type.into(),
            canonical_payload,
            leaf_hash,
            timestamp,
        });
        let cp = self.checkpoint(timestamp, witness_key);
        self.checkpoints.push(cp.clone());
        (leaf_index, cp)
    }

    /// Computes the current RFC 6962 Merkle Tree Head (`MTH`) root digest.
    #[must_use]
    pub fn root_hash(&self) -> Hash32 {
        let leaves: Vec<Hash32> = self.entries.iter().map(|e| e.leaf_hash).collect();
        merkle_tree_head(&leaves)
    }

    /// Computes the RFC 6962 `MTH` for prefix `0..tree_size`.
    #[must_use]
    pub fn root_at_size(&self, tree_size: usize) -> Option<Hash32> {
        if tree_size > self.entries.len() {
            return None;
        }
        let leaves: Vec<Hash32> = self.entries[..tree_size]
            .iter()
            .map(|e| e.leaf_hash)
            .collect();
        Some(merkle_tree_head(&leaves))
    }

    /// Constructs a [`LogCheckpoint`] at current tree size (optionally HMAC-signed).
    #[must_use]
    pub fn checkpoint(&self, timestamp: Timestamp, witness_key: Option<&[u8]>) -> LogCheckpoint {
        let tree_size = self.entries.len();
        let root_hash = self.root_hash();
        let witness_sig = witness_key.map(|k| sign_checkpoint(k, tree_size, &root_hash, timestamp));
        LogCheckpoint {
            tree_size,
            root_hash,
            timestamp,
            witness_sig,
        }
    }

    /// Generates an $O(\log N)$ RFC 6962 [`MerkleInclusionProof`] for `leaf_index` in `0..tree_size`.
    #[must_use]
    pub fn inclusion_proof(
        &self,
        leaf_index: usize,
        tree_size: usize,
    ) -> Option<MerkleInclusionProof> {
        if tree_size == 0 || tree_size > self.entries.len() || leaf_index >= tree_size {
            return None;
        }
        let leaves: Vec<Hash32> = self.entries[..tree_size]
            .iter()
            .map(|e| e.leaf_hash)
            .collect();
        let audit_path = build_inclusion_path(leaf_index, &leaves);
        Some(MerkleInclusionProof {
            leaf_index,
            tree_size,
            audit_path,
        })
    }

    /// Generates an $O(\log N)$ RFC 6962 [`MerkleConsistencyProof`] proving `0..second_size`
    /// strictly extends `0..first_size`.
    #[must_use]
    pub fn consistency_proof(
        &self,
        first_size: usize,
        second_size: usize,
    ) -> Option<MerkleConsistencyProof> {
        if first_size == 0 || first_size > second_size || second_size > self.entries.len() {
            return None;
        }
        let leaves: Vec<Hash32> = self.entries[..second_size]
            .iter()
            .map(|e| e.leaf_hash)
            .collect();
        let proof_hashes = build_consistency_subproof(first_size, &leaves, true);
        Some(MerkleConsistencyProof {
            first_size,
            second_size,
            proof_hashes,
        })
    }

    /// Verifies that every stored checkpoint in `self.checkpoints` is mutually consistent
    /// (append-only, zero split views) and every entry matches its recorded `leaf_hash`.
    #[must_use]
    pub fn verify_all_integrity(&self) -> bool {
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.leaf_index != idx {
                return false;
            }
            if rfc6962_leaf_hash(entry.canonical_payload.as_bytes()) != entry.leaf_hash {
                return false;
            }
        }
        for pair in self.checkpoints.windows(2) {
            let old = &pair[0];
            let new = &pair[1];
            if old.tree_size == 0 || old.tree_size > new.tree_size {
                return false;
            }
            let Some(proof) = self.consistency_proof(old.tree_size, new.tree_size) else {
                return false;
            };
            if !verify_consistency_proof(&proof, &old.root_hash, &new.root_hash) {
                return false;
            }
        }
        true
    }

    /// Serializes the entire append-only [`TransparencyLog`] (entries + checkpoints) losslessly to [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let entries = self
            .entries
            .iter()
            .map(|e| {
                JsonValue::object(vec![
                    ("leaf_index", JsonValue::Number(e.leaf_index as f64)),
                    ("event_type", JsonValue::String(e.event_type.clone())),
                    (
                        "canonical_payload",
                        JsonValue::String(e.canonical_payload.clone()),
                    ),
                    ("leaf_hash", JsonValue::String(hash_to_hex(&e.leaf_hash))),
                    ("timestamp", JsonValue::Number(e.timestamp.raw() as f64)),
                ])
            })
            .collect();
        let checkpoints = self
            .checkpoints
            .iter()
            .map(|cp| {
                JsonValue::object(vec![
                    ("tree_size", JsonValue::Number(cp.tree_size as f64)),
                    ("root_hash", JsonValue::String(hash_to_hex(&cp.root_hash))),
                    ("timestamp", JsonValue::Number(cp.timestamp.raw() as f64)),
                    (
                        "witness_sig",
                        cp.witness_sig
                            .as_ref()
                            .map_or(JsonValue::Null, |s| JsonValue::String(s.clone())),
                    ),
                ])
            })
            .collect();
        JsonValue::object(vec![
            ("entries", JsonValue::Array(entries)),
            ("checkpoints", JsonValue::Array(checkpoints)),
        ])
    }

    /// Restores a [`TransparencyLog`] from a persisted [`JsonValue`].
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Option<Self> {
        let entries = val
            .field("entries")
            .and_then(JsonValue::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let leaf_index =
                            item.field("leaf_index").and_then(JsonValue::as_u64)? as usize;
                        let event_type = item
                            .field("event_type")
                            .and_then(JsonValue::as_str)?
                            .to_string();
                        let canonical_payload = item
                            .field("canonical_payload")
                            .and_then(JsonValue::as_str)?
                            .to_string();
                        let leaf_hash = item
                            .field("leaf_hash")
                            .and_then(JsonValue::as_str)
                            .and_then(hex_to_hash)?;
                        let timestamp = Timestamp(
                            item.field("timestamp")
                                .and_then(JsonValue::as_u64)
                                .unwrap_or(0),
                        );
                        Some(TransparencyEntry {
                            leaf_index,
                            event_type,
                            canonical_payload,
                            leaf_hash,
                            timestamp,
                        })
                    })
                    .collect()
            });
        let checkpoints = val
            .field("checkpoints")
            .and_then(JsonValue::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let tree_size =
                            item.field("tree_size").and_then(JsonValue::as_u64)? as usize;
                        let root_hash = item
                            .field("root_hash")
                            .and_then(JsonValue::as_str)
                            .and_then(hex_to_hash)?;
                        let timestamp = Timestamp(
                            item.field("timestamp")
                                .and_then(JsonValue::as_u64)
                                .unwrap_or(0),
                        );
                        let witness_sig = item
                            .field("witness_sig")
                            .and_then(JsonValue::as_str)
                            .map(ToString::to_string);
                        Some(LogCheckpoint {
                            tree_size,
                            root_hash,
                            timestamp,
                            witness_sig,
                        })
                    })
                    .collect()
            });
        Some(Self {
            entries,
            checkpoints,
        })
    }
}

/// Computes RFC 6962 domain-separated leaf hash `SHA256(0x00 || payload)`.
#[must_use]
pub fn rfc6962_leaf_hash(payload: &[u8]) -> Hash32 {
    let mut buf = Vec::with_capacity(1 + payload.len());
    buf.push(0x00);
    buf.extend_from_slice(payload);
    sha256(&buf)
}

/// Computes RFC 6962 domain-separated interior node hash `SHA256(0x01 || left || right)`.
#[must_use]
pub fn rfc6962_node_hash(left: &Hash32, right: &Hash32) -> Hash32 {
    let mut buf = [0_u8; 65];
    buf[0] = 0x01;
    buf[1..33].copy_from_slice(left);
    buf[33..65].copy_from_slice(right);
    sha256(&buf)
}

/// Verifies an RFC 6962 [`MerkleInclusionProof`] against `expected_root` in $O(\log N)$ hashes.
#[must_use]
pub fn verify_inclusion_proof(
    canonical_payload: &[u8],
    proof: &MerkleInclusionProof,
    expected_root: &Hash32,
) -> bool {
    if proof.tree_size == 0 || proof.leaf_index >= proof.tree_size {
        return false;
    }
    let leaf = rfc6962_leaf_hash(canonical_payload);
    reconstruct_inclusion_root(leaf, proof.leaf_index, proof.tree_size, &proof.audit_path)
        .is_some_and(|root| ct_eq_32(&root, expected_root))
}

/// Verifies an RFC 6962 [`MerkleConsistencyProof`] proving `second_root` is an append-only
/// extension of `first_root` (zero retroactive edits or split-view tampering).
#[must_use]
pub fn verify_consistency_proof(
    proof: &MerkleConsistencyProof,
    first_root: &Hash32,
    second_root: &Hash32,
) -> bool {
    if proof.first_size == 0 || proof.first_size > proof.second_size {
        return false;
    }
    verify_consistency_subproof(
        proof.first_size,
        proof.second_size,
        true,
        &proof.proof_hashes,
        first_root,
    )
    .is_some_and(|(old_r, new_r)| ct_eq_32(&old_r, first_root) && ct_eq_32(&new_r, second_root))
}

/// Signs a [`LogCheckpoint`] envelope using `HMAC-SHA256`.
#[must_use]
pub fn sign_checkpoint(
    witness_key: &[u8],
    tree_size: usize,
    root_hash: &Hash32,
    timestamp: Timestamp,
) -> String {
    let msg = format!(
        "agent-wiki-ct-v1\n{}\n{}\n{}",
        tree_size,
        hash_to_hex(root_hash),
        timestamp.raw()
    );
    hmac_sha256_hex(witness_key, msg.as_bytes())
}

/// Verifies a [`LogCheckpoint`]'s witness `HMAC-SHA256` signature.
#[must_use]
pub fn verify_checkpoint_sig(witness_key: &[u8], cp: &LogCheckpoint) -> bool {
    let Some(ref sig) = cp.witness_sig else {
        return false;
    };
    let msg = format!(
        "agent-wiki-ct-v1\n{}\n{}\n{}",
        cp.tree_size,
        hash_to_hex(&cp.root_hash),
        cp.timestamp.raw()
    );
    verify_hmac_sha256_hex(witness_key, msg.as_bytes(), sig)
}

#[inline]
const fn largest_pow2_lt(n: usize) -> usize {
    debug_assert!(n >= 2);
    1_usize << (usize::BITS - 1 - (n - 1).leading_zeros())
}

fn merkle_tree_head(leaves: &[Hash32]) -> Hash32 {
    match leaves.len() {
        0 => sha256(b""),
        1 => leaves[0],
        n => {
            let k = largest_pow2_lt(n);
            let left = merkle_tree_head(&leaves[..k]);
            let right = merkle_tree_head(&leaves[k..]);
            rfc6962_node_hash(&left, &right)
        }
    }
}

fn build_inclusion_path(m: usize, leaves: &[Hash32]) -> Vec<Hash32> {
    let n = leaves.len();
    if n <= 1 {
        return Vec::new();
    }
    let k = largest_pow2_lt(n);
    if m < k {
        let mut path = build_inclusion_path(m, &leaves[..k]);
        path.push(merkle_tree_head(&leaves[k..]));
        path
    } else {
        let mut path = build_inclusion_path(m - k, &leaves[k..]);
        path.push(merkle_tree_head(&leaves[..k]));
        path
    }
}

fn reconstruct_inclusion_root(
    leaf: Hash32,
    m: usize,
    n: usize,
    audit_path: &[Hash32],
) -> Option<Hash32> {
    if n == 1 {
        return (m == 0 && audit_path.is_empty()).then_some(leaf);
    }
    let (&sibling, rest) = audit_path.split_last()?;
    let k = largest_pow2_lt(n);
    if m < k {
        let left = reconstruct_inclusion_root(leaf, m, k, rest)?;
        Some(rfc6962_node_hash(&left, &sibling))
    } else {
        let right = reconstruct_inclusion_root(leaf, m - k, n - k, rest)?;
        Some(rfc6962_node_hash(&sibling, &right))
    }
}

fn build_consistency_subproof(m: usize, leaves: &[Hash32], complete: bool) -> Vec<Hash32> {
    let n = leaves.len();
    if m == n {
        return if complete {
            Vec::new()
        } else {
            vec![merkle_tree_head(leaves)]
        };
    }
    let k = largest_pow2_lt(n);
    if m <= k {
        let mut p = build_consistency_subproof(m, &leaves[..k], complete);
        p.push(merkle_tree_head(&leaves[k..]));
        p
    } else {
        let mut p = build_consistency_subproof(m - k, &leaves[k..], false);
        p.push(merkle_tree_head(&leaves[..k]));
        p
    }
}

fn verify_consistency_subproof(
    m: usize,
    n: usize,
    complete: bool,
    proof: &[Hash32],
    first_root: &Hash32,
) -> Option<(Hash32, Hash32)> {
    if m == n {
        if complete {
            return proof.is_empty().then_some((*first_root, *first_root));
        }
        return (proof.len() == 1).then_some((proof[0], proof[0]));
    }
    let (&sibling, rest) = proof.split_last()?;
    let k = largest_pow2_lt(n);
    if m <= k {
        let (old_l, new_l) = verify_consistency_subproof(m, k, complete, rest, first_root)?;
        Some((old_l, rfc6962_node_hash(&new_l, &sibling)))
    } else {
        let (old_r, new_r) = verify_consistency_subproof(m - k, n - k, false, rest, first_root)?;
        Some((
            rfc6962_node_hash(&sibling, &old_r),
            rfc6962_node_hash(&sibling, &new_r),
        ))
    }
}

// =============================================================================
// 5. FIPS 180-4 SHA-512 & RFC 8032 Ed25519 Asymmetric Signatures (Pure std)
// =============================================================================

const SHA512_K: [u64; 80] = [
    0x428a_2f98_d728_ae22,
    0x7137_4491_23ef_65cd,
    0xb5c0_fbcf_ec4d_3b2f,
    0xe9b5_dba5_8189_dbbc,
    0x3956_c25b_f348_b538,
    0x59f1_11f1_b605_d019,
    0x923f_82a4_af19_4f9b,
    0xab1c_5ed5_da6d_8118,
    0xd807_aa98_a303_0242,
    0x1283_5b01_4570_6fbe,
    0x2431_85be_4ee4_b28c,
    0x550c_7dc3_d5ff_b4e2,
    0x72be_5d74_f27b_896f,
    0x80de_b1fe_3b16_96b1,
    0x9bdc_06a7_25c7_1235,
    0xc19b_f174_cf69_2694,
    0xe49b_69c1_9ef1_4ad2,
    0xefbe_4786_384f_25e3,
    0x0fc1_9dc6_8b8c_d5b5,
    0x240c_a1cc_77ac_9c65,
    0x2de9_2c6f_592b_0275,
    0x4a74_84aa_6ea6_e483,
    0x5cb0_a9dc_bd41_fbd4,
    0x76f9_88da_8311_53b5,
    0x983e_5152_ee66_dfab,
    0xa831_c66d_2db4_3210,
    0xb003_27c8_98fb_213f,
    0xbf59_7fc7_beef_0ee4,
    0xc6e0_0bf3_3da8_8fc2,
    0xd5a7_9147_930a_a725,
    0x06ca_6351_e003_826f,
    0x1429_2967_0a0e_6e70,
    0x27b7_0a85_46d2_2ffc,
    0x2e1b_2138_5c26_c926,
    0x4d2c_6dfc_5ac4_2aed,
    0x5338_0d13_9d95_b3df,
    0x650a_7354_8baf_63de,
    0x766a_0abb_3c77_b2a8,
    0x81c2_c92e_47ed_aee6,
    0x9272_2c85_1482_353b,
    0xa2bf_e8a1_4cf1_0364,
    0xa81a_664b_bc42_3001,
    0xc24b_8b70_d0f8_9791,
    0xc76c_51a3_0654_be30,
    0xd192_e819_d6ef_5218,
    0xd699_0624_5565_a910,
    0xf40e_3585_5771_202a,
    0x106a_a070_32bb_d1b8,
    0x19a4_c116_b8d2_d0c8,
    0x1e37_6c08_5141_ab53,
    0x2748_774c_df8e_eb99,
    0x34b0_bcb5_e19b_48a8,
    0x391c_0cb3_c5c9_5a63,
    0x4ed8_aa4a_e341_8acb,
    0x5b9c_ca4f_7763_e373,
    0x682e_6ff3_d6b2_b8a3,
    0x748f_82ee_5def_b2fc,
    0x78a5_636f_4317_2f60,
    0x84c8_7814_a1f0_ab72,
    0x8cc7_0208_1a64_39ec,
    0x90be_fffa_2363_1e28,
    0xa450_6ceb_de82_bde9,
    0xbef9_a3f7_b2c6_7915,
    0xc671_78f2_e372_532b,
    0xca27_3ece_ea26_619c,
    0xd186_b8c7_21c0_c207,
    0xeada_7dd6_cde0_eb1e,
    0xf57d_4f7f_ee6e_d178,
    0x06f0_67aa_7217_6fba,
    0x0a63_7dc5_a2c8_98a6,
    0x113f_9804_bef9_0dae,
    0x1b71_0b35_131c_471b,
    0x28db_77f5_2304_7d84,
    0x32ca_ab7b_40c7_2493,
    0x3c9e_be0a_15c9_bebc,
    0x431d_67c4_9c10_0d4c,
    0x4cc5_d4be_cb3e_42b6,
    0x597f_299c_fc65_7e2a,
    0x5fcb_6fab_3ad6_faec,
    0x6c44_198c_4a47_5817,
];

const SHA512_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

/// Computes the exact FIPS 180-4 `SHA-512` digest of `data` in pure safe Rust.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sha512(data: &[u8]) -> Bytes64 {
    let mut state = SHA512_IV;
    let bit_len = (data.len() as u128) * 8;
    let mut padded = Vec::with_capacity(((data.len() + 17).div_ceil(128)) * 128);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 128 != 112 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0_u64; 80];
    for chunk in padded.as_chunks::<128>().0 {
        for (idx, word) in w[..16].iter_mut().enumerate() {
            let off = idx * 8;
            *word = u64::from_be_bytes([
                chunk[off],
                chunk[off + 1],
                chunk[off + 2],
                chunk[off + 3],
                chunk[off + 4],
                chunk[off + 5],
                chunk[off + 6],
                chunk[off + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut out = [0_u8; 64];
    for (idx, word) in state.iter().enumerate() {
        out[idx * 8..(idx + 1) * 8].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Formats any byte slice as lowercase hex.
#[must_use]
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Parses an even-length hex string into raw bytes.
#[must_use]
pub fn hex_to_bytes(hex: &str) -> Option<Vec<u8>> {
    let bytes = hex.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        let hi = match chunk[0] {
            b'0'..=b'9' => chunk[0] - b'0',
            b'a'..=b'f' => chunk[0] - b'a' + 10,
            b'A'..=b'F' => chunk[0] - b'A' + 10,
            _ => return None,
        };
        let lo = match chunk[1] {
            b'0'..=b'9' => chunk[1] - b'0',
            b'a'..=b'f' => chunk[1] - b'a' + 10,
            b'A'..=b'F' => chunk[1] - b'A' + 10,
            _ => return None,
        };
        out.push((hi << 4) | lo);
    }
    Some(out)
}

/// Parses a 128-character hex string into a 64-byte array (e.g. `Ed25519` signature).
#[must_use]
pub fn hex_to_bytes64(hex: &str) -> Option<Bytes64> {
    let raw = hex_to_bytes(hex)?;
    if raw.len() != 64 {
        return None;
    }
    let mut out = [0_u8; 64];
    out.copy_from_slice(&raw);
    Some(out)
}

/// Pure-`std` RFC 8032 `Ed25519` signing keypair (32-byte seed + 32-byte public key).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ed25519Keypair {
    /// 32-byte private seed (RFC 8032 §5.1.5).
    pub seed: Hash32,
    /// 32-byte compressed Twisted Edwards public key.
    pub public_key: Hash32,
}

impl Ed25519Keypair {
    /// Derives an [`Ed25519Keypair`] from a 32-byte secret seed per RFC 8032 §5.1.5.
    #[must_use]
    pub fn from_seed(seed: Hash32) -> Self {
        let public_key = ed25519_public_key(&seed);
        Self { seed, public_key }
    }

    /// Deterministically derives an [`Ed25519Keypair`] from an arbitrary secret passphrase via `SHA-256`.
    #[must_use]
    pub fn from_passphrase(passphrase: &[u8]) -> Self {
        Self::from_seed(sha256(passphrase))
    }

    /// Public key encoded as 64 lowercase hex characters.
    #[must_use]
    pub fn public_key_hex(&self) -> String {
        hash_to_hex(&self.public_key)
    }

    /// Signs `msg` using RFC 8032 `Ed25519` and returns the 64-byte signature.
    #[must_use]
    pub fn sign(&self, msg: &[u8]) -> Bytes64 {
        ed25519_sign(&self.seed, msg)
    }

    /// Signs `msg` and returns the 128-character lowercase hex `Ed25519` signature.
    #[must_use]
    pub fn sign_hex(&self, msg: &[u8]) -> String {
        bytes_to_hex(&self.sign(msg))
    }
}

/// Derives the 32-byte RFC 8032 `Ed25519` public key from a 32-byte `seed`.
#[must_use]
pub fn ed25519_public_key(seed: &Hash32) -> Hash32 {
    let h = sha512(seed);
    let scalar = clamp_ed25519_scalar(&h[..32]);
    let base = ed25519_base_point();
    base.scalar_mul(&scalar).encode()
}

/// Computes the exact 64-byte RFC 8032 `Ed25519` detached signature over `msg`.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn ed25519_sign(seed: &Hash32, msg: &[u8]) -> Bytes64 {
    let h = sha512(seed);
    let a = clamp_ed25519_scalar(&h[..32]);
    let prefix = &h[32..64];
    let base = ed25519_base_point();
    let pub_key = base.scalar_mul(&a).encode();

    let mut r_in = Vec::with_capacity(32 + msg.len());
    r_in.extend_from_slice(prefix);
    r_in.extend_from_slice(msg);
    let r = reduce_512_mod_l(&sha512(&r_in));
    let r_enc = base.scalar_mul(&r).encode();

    let mut k_in = Vec::with_capacity(64 + msg.len());
    k_in.extend_from_slice(&r_enc);
    k_in.extend_from_slice(&pub_key);
    k_in.extend_from_slice(msg);
    let k = reduce_512_mod_l(&sha512(&k_in));

    let s = scalar_mul_add_mod_l(&k, &a, &r);
    let mut sig = [0_u8; 64];
    sig[..32].copy_from_slice(&r_enc);
    sig[32..64].copy_from_slice(&s);
    sig
}

/// Verifies an RFC 8032 `Ed25519` detached signature using ONLY the 32-byte `public_key`!
#[must_use]
pub fn ed25519_verify(public_key: &Hash32, msg: &[u8], sig: &Bytes64) -> bool {
    let mut r_bytes = [0_u8; 32];
    r_bytes.copy_from_slice(&sig[..32]);
    let mut s_bytes = [0_u8; 32];
    s_bytes.copy_from_slice(&sig[32..64]);

    // Reject non-canonical S >= L (RFC 8032 §5.1.7 malleability guard).
    if !scalar_lt_l(&s_bytes) {
        return false;
    }
    let Some(a_pt) = ExtPoint::decode(public_key) else {
        return false;
    };
    let Some(r_pt) = ExtPoint::decode(&r_bytes) else {
        return false;
    };

    let mut k_in = Vec::with_capacity(64 + msg.len());
    k_in.extend_from_slice(&r_bytes);
    k_in.extend_from_slice(public_key);
    k_in.extend_from_slice(msg);
    let k = reduce_512_mod_l(&sha512(&k_in));

    let lhs = ed25519_base_point().scalar_mul(&s_bytes);
    let rhs = r_pt.add(&a_pt.scalar_mul(&k));
    ct_eq_32(&lhs.encode(), &rhs.encode())
}

/// Verifies hex-encoded RFC 8032 `Ed25519` signature against hex-encoded public key.
#[must_use]
pub fn verify_ed25519_hex(public_key_hex: &str, msg: &[u8], signature_hex: &str) -> bool {
    let (Some(pk), Some(sig)) = (hex_to_hash(public_key_hex), hex_to_bytes64(signature_hex)) else {
        return false;
    };
    ed25519_verify(&pk, msg, &sig)
}

// --- Field F_{2^255 - 19} in 5 × 51-bit limbs ---

const MASK51: u64 = (1_u64 << 51) - 1;

#[derive(Debug, Clone, Copy)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0; 5]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    const fn from_u64(v: u64) -> Self {
        Self([v & MASK51, v >> 51, 0, 0, 0])
    }

    fn reduce(mut l: [u64; 5]) -> Self {
        for _ in 0..2 {
            for i in 0..4 {
                let c = l[i] >> 51;
                l[i] &= MASK51;
                l[i + 1] += c;
            }
            let c = l[4] >> 51;
            l[4] &= MASK51;
            l[0] += c * 19;
            let c0 = l[0] >> 51;
            l[0] &= MASK51;
            l[1] += c0;
        }
        Self(l)
    }

    fn from_bytes_masked(b: &[u8; 32]) -> Self {
        let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
        let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
        Self([
            w0 & MASK51,
            ((w0 >> 51) | (w1 << 13)) & MASK51,
            ((w1 >> 38) | (w2 << 26)) & MASK51,
            ((w2 >> 25) | (w3 << 39)) & MASK51,
            (w3 >> 12) & MASK51,
        ])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut l = Self::reduce(self.0).0;
        let mut q = (l[0] + 19) >> 51;
        q = (l[1] + q) >> 51;
        q = (l[2] + q) >> 51;
        q = (l[3] + q) >> 51;
        q = (l[4] + q) >> 51;

        l[0] += 19 * q;
        for i in 0..4 {
            let c = l[i] >> 51;
            l[i] &= MASK51;
            l[i + 1] += c;
        }
        l[4] &= MASK51;

        let w0 = l[0] | (l[1] << 51);
        let w1 = (l[1] >> 13) | (l[2] << 38);
        let w2 = (l[2] >> 26) | (l[3] << 25);
        let w3 = (l[3] >> 39) | (l[4] << 12);
        let mut out = [0_u8; 32];
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    fn add(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        // Add 2*p to avoid underflow before subtracting reduced limbs.
        let a = Self::reduce(self.0).0;
        let b = Self::reduce(rhs.0).0;
        Self::reduce([
            a[0] + 2 * (MASK51 - 18) - b[0],
            a[1] + 2 * MASK51 - b[1],
            a[2] + 2 * MASK51 - b[2],
            a[3] + 2 * MASK51 - b[3],
            a[4] + 2 * MASK51 - b[4],
        ])
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    fn mul(self, rhs: Self) -> Self {
        let a = [
            u128::from(self.0[0]),
            u128::from(self.0[1]),
            u128::from(self.0[2]),
            u128::from(self.0[3]),
            u128::from(self.0[4]),
        ];
        let b = [
            u128::from(rhs.0[0]),
            u128::from(rhs.0[1]),
            u128::from(rhs.0[2]),
            u128::from(rhs.0[3]),
            u128::from(rhs.0[4]),
        ];
        let b1_19 = b[1] * 19;
        let b2_19 = b[2] * 19;
        let b3_19 = b[3] * 19;
        let b4_19 = b[4] * 19;

        let mut t = [
            a[0] * b[0] + a[1] * b4_19 + a[2] * b3_19 + a[3] * b2_19 + a[4] * b1_19,
            a[0] * b[1] + a[1] * b[0] + a[2] * b4_19 + a[3] * b3_19 + a[4] * b2_19,
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[3] * b4_19 + a[4] * b3_19,
            a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0] + a[4] * b4_19,
            a[0] * b[4] + a[1] * b[3] + a[2] * b[2] + a[3] * b[1] + a[4] * b[0],
        ];
        let mask = u128::from(MASK51);
        for i in 0..4 {
            let c = t[i] >> 51;
            t[i] &= mask;
            t[i + 1] += c;
        }
        let c = t[4] >> 51;
        t[4] &= mask;
        t[0] += c * 19;
        let c0 = t[0] >> 51;
        t[0] &= mask;
        t[1] += c0;
        Self::reduce([
            t[0] as u64,
            t[1] as u64,
            t[2] as u64,
            t[3] as u64,
            t[4] as u64,
        ])
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn pow_le(self, exp: &[u8; 32]) -> Self {
        let mut acc = Self::ONE;
        for &byte in exp.iter().rev() {
            for bit in (0..8).rev() {
                acc = acc.sq();
                if ((byte >> bit) & 1) == 1 {
                    acc = acc.mul(self);
                }
            }
        }
        acc
    }

    fn inv(self) -> Self {
        // p - 2 = 2^255 - 21
        let mut exp = [0xff_u8; 32];
        exp[0] = 0xeb;
        exp[31] = 0x7f;
        self.pow_le(&exp)
    }

    fn pow_p58(self) -> Self {
        // (p - 5) / 8 = 2^252 - 3
        let mut exp = [0xff_u8; 32];
        exp[0] = 0xfd;
        exp[31] = 0x0f;
        self.pow_le(&exp)
    }

    fn is_eq(self, other: Self) -> bool {
        ct_eq_32(&self.to_bytes(), &other.to_bytes())
    }
}

struct Ed25519Params {
    d: Fe,
    d2: Fe,
    sqrt_m1: Fe,
    base: ExtPoint,
}

#[allow(clippy::many_single_char_names)]
fn ed25519_params() -> &'static Ed25519Params {
    static PARAMS: OnceLock<Ed25519Params> = OnceLock::new();
    PARAMS.get_or_init(|| {
        let d = Fe::from_u64(121_665).neg().mul(Fe::from_u64(121_666).inv());
        let d2 = d.add(d);
        let mut exp = [0xff_u8; 32];
        exp[0] = 0xfb;
        exp[31] = 0x1f;
        let sqrt_m1 = Fe::from_u64(2).pow_le(&exp);
        let y = Fe::from_u64(4).mul(Fe::from_u64(5).inv());
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = d.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p58());
        if !v.mul(x.sq()).is_eq(u) {
            x = x.mul(sqrt_m1);
        }
        if (x.to_bytes()[0] & 1) == 1 {
            x = x.neg();
        }
        let base = ExtPoint {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        };
        Ed25519Params {
            d,
            d2,
            sqrt_m1,
            base,
        }
    })
}

fn ed25519_d() -> Fe {
    ed25519_params().d
}

fn ed25519_sqrt_m1() -> Fe {
    ed25519_params().sqrt_m1
}

#[derive(Debug, Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    #[allow(clippy::many_single_char_names)]
    fn add(&self, rhs: &Self) -> Self {
        let a = self.y.sub(self.x).mul(rhs.y.sub(rhs.x));
        let b = self.y.add(self.x).mul(rhs.y.add(rhs.x));
        let c = self.t.mul(ed25519_params().d2).mul(rhs.t);
        let z_prod = self.z.mul(rhs.z);
        let d = z_prod.add(z_prod);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            t: e.mul(h),
            z: f.mul(g),
        }
    }

    fn scalar_mul(&self, scalar_le: &[u8; 32]) -> Self {
        let mut acc = Self::IDENTITY;
        let mut base = *self;
        for &byte in scalar_le {
            for bit in 0..8 {
                if ((byte >> bit) & 1) == 1 {
                    acc = acc.add(&base);
                }
                base = base.add(&base);
            }
        }
        acc
    }

    fn encode(&self) -> Hash32 {
        let zinv = self.z.inv();
        let x = self.x.mul(zinv).to_bytes();
        let mut y = self.y.mul(zinv).to_bytes();
        y[31] |= (x[0] & 1) << 7;
        y
    }

    fn decode(bytes: &Hash32) -> Option<Self> {
        let sign = (bytes[31] >> 7) & 1;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;

        // Enforce strict canonical y < 2^255 - 19 per RFC 8032 §5.1.3.
        let w0 = u64::from_le_bytes([
            y_bytes[0], y_bytes[1], y_bytes[2], y_bytes[3], y_bytes[4], y_bytes[5], y_bytes[6],
            y_bytes[7],
        ]);
        let w1 = u64::from_le_bytes([
            y_bytes[8],
            y_bytes[9],
            y_bytes[10],
            y_bytes[11],
            y_bytes[12],
            y_bytes[13],
            y_bytes[14],
            y_bytes[15],
        ]);
        let w2 = u64::from_le_bytes([
            y_bytes[16],
            y_bytes[17],
            y_bytes[18],
            y_bytes[19],
            y_bytes[20],
            y_bytes[21],
            y_bytes[22],
            y_bytes[23],
        ]);
        let w3 = u64::from_le_bytes([
            y_bytes[24],
            y_bytes[25],
            y_bytes[26],
            y_bytes[27],
            y_bytes[28],
            y_bytes[29],
            y_bytes[30],
            y_bytes[31],
        ]);
        if w3 == 0x7fff_ffff_ffff_ffff && w2 == u64::MAX && w1 == u64::MAX && w0 >= u64::MAX - 18 {
            return None;
        }

        let y = Fe::from_bytes_masked(&y_bytes);
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = ed25519_d().mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p58());

        let vx2 = v.mul(x.sq());
        if !vx2.is_eq(u) {
            if vx2.is_eq(u.neg()) {
                x = x.mul(ed25519_sqrt_m1());
            } else {
                return None;
            }
        }
        let x_bytes = x.to_bytes();
        let x_is_zero = x_bytes.iter().all(|&b| b == 0);
        if x_is_zero && sign == 1 {
            return None;
        }
        if (x_bytes[0] & 1) != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }
}

fn ed25519_base_point() -> ExtPoint {
    ed25519_params().base
}

fn clamp_ed25519_scalar(raw32: &[u8]) -> [u8; 32] {
    let mut s = [0_u8; 32];
    s.copy_from_slice(&raw32[..32]);
    s[0] &= 0xf8;
    s[31] &= 0x7f;
    s[31] |= 0x40;
    s
}

// Group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian u64 limbs).
const ED25519_L: [u64; 4] = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

fn bytes32_to_limbs4(b: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
        u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
    ]
}

fn limbs4_to_bytes32(l: &[u64; 4]) -> [u8; 32] {
    let mut out = [0_u8; 32];
    for (idx, &w) in l.iter().enumerate() {
        out[idx * 8..(idx + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn limbs5_ge_l(r: &[u64; 5]) -> bool {
    if r[4] > 0 {
        return true;
    }
    for i in (0..4).rev() {
        if r[i] > ED25519_L[i] {
            return true;
        }
        if r[i] < ED25519_L[i] {
            return false;
        }
    }
    true
}

fn limbs5_sub_l(r: &mut [u64; 5]) {
    let mut borrow = 0_u128;
    for i in 0..4 {
        let sub = u128::from(ED25519_L[i]) + borrow;
        let cur = u128::from(r[i]);
        if cur >= sub {
            r[i] = (cur - sub) as u64;
            borrow = 0;
        } else {
            r[i] = ((1_u128 << 64) + cur - sub) as u64;
            borrow = 1;
        }
    }
    r[4] = r[4].wrapping_sub(borrow as u64);
}

fn scalar_lt_l(s: &[u8; 32]) -> bool {
    let w = bytes32_to_limbs4(s);
    !limbs5_ge_l(&[w[0], w[1], w[2], w[3], 0])
}

fn reduce_limbs8_mod_l(src: &[u64; 8]) -> [u8; 32] {
    let mut rem = [0_u64; 5];
    for word_idx in (0..8).rev() {
        let word = src[word_idx];
        for bit in (0..64).rev() {
            let in_bit = (word >> bit) & 1;
            let mut carry = in_bit;
            for dst in &mut rem {
                let next_carry = *dst >> 63;
                *dst = (*dst << 1) | carry;
                carry = next_carry;
            }
            if limbs5_ge_l(&rem) {
                limbs5_sub_l(&mut rem);
            }
        }
    }
    limbs4_to_bytes32(&[rem[0], rem[1], rem[2], rem[3]])
}

fn reduce_512_mod_l(bytes: &Bytes64) -> [u8; 32] {
    let mut limbs = [0_u64; 8];
    for (idx, dst) in limbs.iter_mut().enumerate() {
        let off = idx * 8;
        *dst = u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]);
    }
    reduce_limbs8_mod_l(&limbs)
}

fn scalar_mul_add_mod_l(k_bytes: &[u8; 32], a_bytes: &[u8; 32], r_bytes: &[u8; 32]) -> [u8; 32] {
    let k = bytes32_to_limbs4(k_bytes);
    let a = bytes32_to_limbs4(a_bytes);
    let r = bytes32_to_limbs4(r_bytes);
    let mut acc = [0_u64; 8];
    for i in 0..4 {
        let mut carry = 0_u128;
        for j in 0..4 {
            let prod = u128::from(k[i]) * u128::from(a[j]) + u128::from(acc[i + j]) + carry;
            acc[i + j] = prod as u64;
            carry = prod >> 64;
        }
        acc[i + 4] = acc[i + 4].wrapping_add(carry as u64);
    }
    let mut carry = 0_u128;
    for i in 0..4 {
        let sum = u128::from(acc[i]) + u128::from(r[i]) + carry;
        acc[i] = sum as u64;
        carry = sum >> 64;
    }
    for slot in &mut acc[4..] {
        if carry == 0 {
            break;
        }
        let sum = u128::from(*slot) + carry;
        *slot = sum as u64;
        carry = sum >> 64;
    }
    reduce_limbs8_mod_l(&acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hmac_jcs_and_rfc6962_merkle_inclusion_and_consistency_proofs_match_standards() {
        // 1. Exact NIST FIPS 180-4 SHA-256 vectors.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // 2. Exact RFC 4231 Test Case 2 for HMAC-SHA256 ("Jefe" / "what do ya want for nothing?").
        let mac = hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            mac,
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert!(verify_hmac_sha256_hex(
            b"Jefe",
            b"what do ya want for nothing?",
            &mac
        ));
        assert!(!verify_hmac_sha256_hex(
            b"wrong",
            b"what do ya want for nothing?",
            &mac
        ));

        // 3. RFC 8785 JCS canonicalization: unordered object keys normalize identically!
        let a = JsonValue::object(vec![
            ("z", JsonValue::Number(1.0)),
            ("a", JsonValue::String("ok".to_string())),
            ("m", JsonValue::Number(-0.0)),
        ]);
        let b = JsonValue::object(vec![
            ("m", JsonValue::Number(0.0)),
            ("a", JsonValue::String("ok".to_string())),
            ("z", JsonValue::Number(1.0)),
        ]);
        let ca = jcs_canonicalize(&a);
        assert_eq!(ca, r#"{"a":"ok","m":0,"z":1}"#);
        assert_eq!(ca, jcs_canonicalize(&b));

        // 4. RFC 6962 Binary Merkle Transparency Log: exhaustively verify EVERY inclusion &
        //    consistency proof across sizes 1..=13 (both powers of 2 and non-powers of 2)!
        let key = b"signet-witness-key-v1";
        let mut log = TransparencyLog::new();
        let mut roots: Vec<Hash32> = Vec::new();
        for i in 0..13_usize {
            let ev = JsonValue::object(vec![
                ("seq", JsonValue::Number(i as f64)),
                ("skill", JsonValue::String(format!("skill-v{i}"))),
            ]);
            let (idx, cp) = log.append_json("publish", &ev, Timestamp(1000 + i as u64), Some(key));
            assert_eq!(idx, i);
            assert!(verify_checkpoint_sig(key, &cp));
            roots.push(cp.root_hash);
        }
        assert!(log.verify_all_integrity());

        // Verify inclusion proof for EVERY leaf under EVERY subsequent tree size!
        for size in 1..=13_usize {
            let root = roots[size - 1];
            for leaf_i in 0..size {
                let proof = log.inclusion_proof(leaf_i, size).expect("inclusion proof");
                assert!(verify_inclusion_proof(
                    log.entries[leaf_i].canonical_payload.as_bytes(),
                    &proof,
                    &root
                ));
                // Tampered payload MUST fail!
                assert!(!verify_inclusion_proof(b"tampered", &proof, &root));
            }
        }

        // Verify consistency proof for EVERY pair (first, second) with 1 <= first <= second <= 13!
        for first in 1..=13_usize {
            for second in first..=13_usize {
                let cproof = log.consistency_proof(first, second).expect("cproof");
                assert!(verify_consistency_proof(
                    &cproof,
                    &roots[first - 1],
                    &roots[second - 1]
                ));
                // Split-view / forged old root MUST fail!
                let mut forged = roots[first - 1];
                forged[0] ^= 0xff;
                assert!(!verify_consistency_proof(
                    &cproof,
                    &forged,
                    &roots[second - 1]
                ));
            }
        }

        // 5. Lossless JSON persistence round-trip for TransparencyLog.
        let restored = TransparencyLog::from_json(&log.to_json()).expect("restore log");
        assert_eq!(restored.len(), log.len());
        assert_eq!(restored.root_hash(), log.root_hash());
        assert!(restored.verify_all_integrity());
    }

    #[test]
    fn sha512_and_rfc8032_ed25519_match_official_test_vectors() {
        // FIPS 180-4 SHA-512("abc")
        assert_eq!(
            bytes_to_hex(&sha512(b"abc")),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );

        // RFC 8032 §7.1 Test Vector 1 (empty message)
        let seed1 = hex_to_hash("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
            .expect("seed1");
        let kp1 = Ed25519Keypair::from_seed(seed1);
        assert_eq!(
            kp1.public_key_hex(),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let sig1 = kp1.sign(b"");
        assert_eq!(
            bytes_to_hex(&sig1),
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
        assert!(ed25519_verify(&kp1.public_key, b"", &sig1));
        assert!(!ed25519_verify(&kp1.public_key, b"x", &sig1));

        // RFC 8032 §7.1 Test Vector 2 (1-byte message 0x72)
        let seed2 = hex_to_hash("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
            .expect("seed2");
        let kp2 = Ed25519Keypair::from_seed(seed2);
        assert_eq!(
            kp2.public_key_hex(),
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
        );
        let sig2 = kp2.sign(&[0x72]);
        assert_eq!(
            bytes_to_hex(&sig2),
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        );
        assert!(ed25519_verify(&kp2.public_key, &[0x72], &sig2));

        // RFC 8032 §7.1 Test Vector 3 (2-byte message 0xaf82)
        let seed3 = hex_to_hash("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
            .expect("seed3");
        let kp3 = Ed25519Keypair::from_seed(seed3);
        assert_eq!(
            kp3.public_key_hex(),
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"
        );
        let sig3 = kp3.sign(&[0xaf, 0x82]);
        assert_eq!(
            bytes_to_hex(&sig3),
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        );
        assert!(ed25519_verify(&kp3.public_key, &[0xaf, 0x82], &sig3));
        // Forged 1-bit flip in signature MUST fail!
        let mut forged_sig = sig3;
        forged_sig[63] ^= 0x01;
        assert!(!ed25519_verify(&kp3.public_key, &[0xaf, 0x82], &forged_sig));
    }
}
