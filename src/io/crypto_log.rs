//! Pure-`std` Cryptographic Trust Core: FIPS 180-4 `SHA-256`, RFC 2104 `HMAC-SHA256`,
//! RFC 8785 JSON Canonicalization Scheme (`JCS`), and RFC 6962 Binary Merkle Transparency Log
//! (`therandomsecurityguy/signet`-inspired, 0 external crates, `#![forbid(unsafe_code)]`).
//!
//! Provides collision-resistant digests, detached keyed publication attestations, deterministic
//! cross-platform JSON canonicalization, and verifiable $O(\log N)$ Merkle inclusion & append-only
//! consistency proofs with split-view tamper detection.

use std::fmt::Write as _;

use crate::io::json::JsonValue;
use crate::model::Timestamp;

/// 32-byte `SHA-256` digest.
pub type Hash32 = [u8; 32];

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
    }
}
