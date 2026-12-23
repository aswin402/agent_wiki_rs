//! Pure-`std` Random-Access Cold Body Slab (`.awslab`, `#![forbid(unsafe_code)]`, 0 crates).
//!
//! Separates **Hot Index RAM** (node IDs, metadata, `L0`/`L1` digests, edges, postings) from
//! **Cold Full `L2` Bodies** stored sequentially in a SHA-256-checksummed `.awslab` file with
//! a compact `(NodeId -> offset, len, hash64)` directory trailer.
//!
//! At `100K–1M` nodes, dehydrating cold bodies out of RAM reduces resident memory footprint by
//! `5–10×` while keeping exact `O(1)` `seek + read_exact` on-demand hydration with zero `unsafe`!

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::io::crypto_log::{hash_to_hex, sha256};
use crate::io::lock::{FileLockConfig, with_store_lock};
use crate::model::NodeId;

/// 4-byte file header magic (`"AWSL"`).
pub const AWSLAB_MAGIC: &[u8; 4] = b"AWSL";
/// Current `.awslab` format version.
pub const AWSLAB_VERSION: u16 = 1;

const HEADER_BYTES: usize = 4 + 2 + 2 + 8; // magic + version + reserved + record_count
const ENTRY_BYTES: usize = 8 + 8 + 4 + 8; // node_id + offset + len + fnv64
const FOOTER_BYTES: usize = 8 + 32; // dir_offset + sha256

/// Derives the companion `.awslab` path for a snapshot path (e.g. `store.json` -> `store.awslab`).
#[must_use]
pub fn companion_slab_path(snapshot_path: impl AsRef<Path>) -> PathBuf {
    snapshot_path.as_ref().with_extension("awslab")
}

/// Directory pointer for a single node body inside an `.awslab` file (`28 bytes` on disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabEntry {
    /// Byte offset from the start of the `.awslab` file.
    pub offset: u64,
    /// Exact UTF-8 byte length of the full `L2` body.
    pub len: u32,
    /// 64-bit FNV-1a integrity tag verified on every random-access read.
    pub fnv64: u64,
}

/// Telemetry returned by [`write_body_slab`] and [`dehydrate_store_bodies`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodySlabInfo {
    /// Number of node bodies written to the slab.
    pub records: usize,
    /// Total `.awslab` file size in bytes.
    pub slab_bytes: usize,
    /// Raw UTF-8 body bytes stored in the slab.
    pub raw_body_bytes: usize,
    /// Resident RAM bytes freed by dehydrating full bodies down to compact `L1` digests.
    pub ram_bytes_freed: usize,
    /// Hex-encoded FIPS 180-4 SHA-256 digest of the `.awslab` file.
    pub sha256_hex: String,
}

/// Writes every node's full `L2` body in `store` into an atomic, SHA-256-verified `.awslab` file.
pub fn write_body_slab(store: &HypergraphStore, path: impl AsRef<Path>) -> Result<BodySlabInfo> {
    let target = path.as_ref();
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let mut nodes: Vec<(NodeId, &str)> = store
        .nodes()
        .map(|n| (n.id, n.content.full.as_str()))
        .collect();
    nodes.sort_by_key(|&(id, _)| id);

    let mut buf = Vec::with_capacity(
        HEADER_BYTES
            + nodes.iter().map(|(_, s)| s.len()).sum::<usize>()
            + nodes.len() * ENTRY_BYTES
            + FOOTER_BYTES,
    );
    buf.extend_from_slice(AWSLAB_MAGIC);
    buf.extend_from_slice(&AWSLAB_VERSION.to_le_bytes());
    buf.extend_from_slice(&0_u16.to_le_bytes());
    buf.extend_from_slice(&(nodes.len() as u64).to_le_bytes());

    let mut dir: Vec<(NodeId, SlabEntry)> = Vec::with_capacity(nodes.len());
    let mut raw_body_bytes = 0_usize;

    for (nid, body) in &nodes {
        let offset = buf.len() as u64;
        let bytes = body.as_bytes();
        let len = u32::try_from(bytes.len()).map_err(|_| {
            WikiError::InvalidInput(format!(
                "body for node {} exceeds 4 GiB slab cap",
                nid.raw()
            ))
        })?;
        buf.extend_from_slice(bytes);
        raw_body_bytes += bytes.len();
        dir.push((
            *nid,
            SlabEntry {
                offset,
                len,
                fnv64: fnv1a_64(bytes),
            },
        ));
    }

    let dir_offset = buf.len() as u64;
    for (nid, entry) in &dir {
        buf.extend_from_slice(&nid.raw().to_le_bytes());
        buf.extend_from_slice(&entry.offset.to_le_bytes());
        buf.extend_from_slice(&entry.len.to_le_bytes());
        buf.extend_from_slice(&entry.fnv64.to_le_bytes());
    }
    buf.extend_from_slice(&dir_offset.to_le_bytes());
    let digest = sha256(&buf);
    buf.extend_from_slice(&digest);

    with_store_lock(target, FileLockConfig::default(), || {
        let tmp = target.with_file_name(format!(
            "{}.tmp.{}",
            target
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("store.awslab"),
            std::process::id()
        ));
        let mut f = File::create(&tmp)?;
        f.write_all(&buf)?;
        f.flush()?;
        fs::rename(&tmp, target)?;
        Ok(())
    })?;

    Ok(BodySlabInfo {
        records: dir.len(),
        slab_bytes: buf.len(),
        raw_body_bytes,
        ram_bytes_freed: 0,
        sha256_hex: hash_to_hex(&digest),
    })
}

/// Writes full `L2` bodies to `slab_path` and dehydrates `node.content.full` in RAM down to
/// compact `L1` digests (preserving `L0`/`L1` searchability while slashing RAM usage!).
///
/// Only nodes whose `full.len() > min_body_bytes` are dehydrated; small facts stay inline.
pub fn dehydrate_store_bodies(
    store: &mut HypergraphStore,
    slab_path: impl AsRef<Path>,
    min_body_bytes: usize,
) -> Result<BodySlabInfo> {
    let mut info = write_body_slab(store, &slab_path)?;
    let ids: Vec<NodeId> = store.nodes().map(|n| n.id).collect();
    let mut freed = 0_usize;
    for id in ids {
        if let Some(node) = store.node_mut(id)
            && node.content.full.len() > min_body_bytes
        {
            let before = node.content.full.len();
            let digest = node.content.digest.clone();
            let after = digest.len();
            if before > after {
                node.content.full = digest;
                node.content.full.shrink_to_fit();
                node.extra_frontmatter
                    .insert("body_slab_dehydrated".to_string(), "true".to_string());
                freed += before - after;
            }
        }
    }
    info.ram_bytes_freed = freed;
    Ok(info)
}

/// Random-access `O(1)` reader over an `.awslab` file holding ONLY the compact offset index in RAM.
#[derive(Debug)]
pub struct BodySlabReader {
    file: File,
    index: HashMap<NodeId, SlabEntry>,
    file_len: u64,
    sha256_hex: String,
}

impl BodySlabReader {
    /// Opens an `.awslab` file, optionally verifying the full-file SHA-256 trailer, and loads
    /// only the compact `NodeId -> SlabEntry` directory table into RAM.
    pub fn open(path: impl AsRef<Path>, verify_full_sha256: bool) -> Result<Self> {
        let mut file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        if file_len < (HEADER_BYTES + FOOTER_BYTES) as u64 {
            return Err(WikiError::Parse("truncated .awslab file".to_string()));
        }

        let mut header = [0_u8; HEADER_BYTES];
        file.read_exact(&mut header)?;
        if &header[0..4] != AWSLAB_MAGIC {
            return Err(WikiError::Parse("invalid .awslab magic header".to_string()));
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != AWSLAB_VERSION {
            return Err(WikiError::Parse(format!(
                "unsupported .awslab version {version}"
            )));
        }
        let record_count = u64::from_le_bytes([
            header[8], header[9], header[10], header[11], header[12], header[13], header[14],
            header[15],
        ]) as usize;

        file.seek(SeekFrom::Start(file_len - FOOTER_BYTES as u64))?;
        let mut footer = [0_u8; FOOTER_BYTES];
        file.read_exact(&mut footer)?;
        let dir_offset = u64::from_le_bytes([
            footer[0], footer[1], footer[2], footer[3], footer[4], footer[5], footer[6], footer[7],
        ]);
        let mut expected_sha = [0_u8; 32];
        expected_sha.copy_from_slice(&footer[8..40]);

        if verify_full_sha256 {
            file.seek(SeekFrom::Start(0))?;
            let payload_len = (file_len - 32) as usize;
            let mut payload = vec![0_u8; payload_len];
            file.read_exact(&mut payload)?;
            let actual = sha256(&payload);
            if actual != expected_sha {
                return Err(WikiError::Parse(
                    ".awslab SHA-256 integrity verification failed (corrupted or tampered)"
                        .to_string(),
                ));
            }
        }

        let expected_dir_bytes = (record_count as u64)
            .checked_mul(ENTRY_BYTES as u64)
            .ok_or_else(|| WikiError::Parse(".awslab directory overflow".to_string()))?;
        if dir_offset
            .checked_add(expected_dir_bytes)
            .is_none_or(|end| end != file_len - FOOTER_BYTES as u64)
        {
            return Err(WikiError::Parse(
                ".awslab directory offset mismatch".to_string(),
            ));
        }

        file.seek(SeekFrom::Start(dir_offset))?;
        let mut dir_buf = vec![0_u8; expected_dir_bytes as usize];
        file.read_exact(&mut dir_buf)?;

        let mut index = HashMap::with_capacity(record_count);
        for chunk in dir_buf.as_chunks::<ENTRY_BYTES>().0 {
            let nid = NodeId(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
            let offset = u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            let len = u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
            let fnv64 = u64::from_le_bytes([
                chunk[20], chunk[21], chunk[22], chunk[23], chunk[24], chunk[25], chunk[26],
                chunk[27],
            ]);
            if offset
                .checked_add(u64::from(len))
                .is_none_or(|end| end > dir_offset)
            {
                return Err(WikiError::Parse(format!(
                    ".awslab entry out of bounds for node {}",
                    nid.raw()
                )));
            }
            index.insert(nid, SlabEntry { offset, len, fnv64 });
        }

        Ok(Self {
            file,
            index,
            file_len,
            sha256_hex: hash_to_hex(&expected_sha),
        })
    }

    /// Number of indexed cold node bodies.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` when the slab holds zero records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Total `.awslab` file size in bytes.
    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Approximate RAM footprint of the in-memory offset directory in bytes.
    #[must_use]
    pub fn index_ram_bytes(&self) -> usize {
        self.index.len() * (std::mem::size_of::<NodeId>() + std::mem::size_of::<SlabEntry>())
    }

    /// Hex-encoded FIPS 180-4 SHA-256 digest stored in the slab footer.
    #[must_use]
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    /// Reads and verifies the exact full `L2` body for `id` in `O(1)` via a single `seek + read_exact`.
    pub fn read_body(&mut self, id: NodeId) -> Result<Option<String>> {
        let Some(&entry) = self.index.get(&id) else {
            return Ok(None);
        };
        self.file.seek(SeekFrom::Start(entry.offset))?;
        let mut buf = vec![0_u8; entry.len as usize];
        self.file.read_exact(&mut buf)?;
        if fnv1a_64(&buf) != entry.fnv64 {
            return Err(WikiError::Parse(format!(
                ".awslab checksum mismatch while hydrating node {}",
                id.raw()
            )));
        }
        let text = String::from_utf8(buf).map_err(|e| {
            WikiError::Parse(format!(".awslab invalid UTF-8 for node {}: {e}", id.raw()))
        })?;
        Ok(Some(text))
    }

    /// Batch-hydrates exact full `L2` bodies for multiple requested `NodeId`s in `O(|ids|)` seeks.
    pub fn read_bodies_batch(&mut self, ids: &[NodeId]) -> Result<HashMap<NodeId, String>> {
        let mut out = HashMap::with_capacity(ids.len());
        for &id in ids {
            if let Some(body) = self.read_body(id)? {
                out.insert(id, body);
            }
        }
        Ok(out)
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, NodeKind, Timestamp};

    #[test]
    fn cold_body_slab_cuts_ram_over_80_pct_hydrates_exact_and_detects_tampering() {
        let dir = std::env::temp_dir().join(format!("agent_wiki_slab_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let slab_path = dir.join("store.awslab");

        let mut store = HypergraphStore::new();
        let now = Timestamp::new(100);
        let mut expected = Vec::new();
        for i in 0..40 {
            let body = format!(
                "Detailed production trace #{i}: {}",
                "postgres wal checkpoint quorum metrics latency ".repeat(45)
            );
            let id = store.insert_raw_node(
                NodeDraft::new(NodeKind::Fact, format!("Trace {i}"), body.clone(), now)
                    .with_digest(format!("Digest for trace {i}")),
            );
            expected.push((id, body));
        }

        let info = dehydrate_store_bodies(&mut store, &slab_path, 128).expect("dehydrate");
        assert_eq!(info.records, 40);
        let ram_saved_frac = info.ram_bytes_freed as f64 / info.raw_body_bytes.max(1) as f64;
        assert!(
            ram_saved_frac > 0.85,
            "expected >85% RAM savings, got {:.1}%",
            ram_saved_frac * 100.0
        );

        let mut reader = BodySlabReader::open(&slab_path, true).expect("open verified slab");
        assert_eq!(reader.len(), 40);
        assert!(reader.index_ram_bytes() < 2_048);

        for (id, orig) in &expected {
            assert_ne!(store.node(*id).unwrap().content.full, *orig);
            let hydrated = reader.read_body(*id).expect("read").expect("present");
            assert_eq!(hydrated, *orig);
        }

        // Flip 1 byte in the payload -> SHA-256 verification must reject!
        let mut tampered = fs::read(&slab_path).expect("read raw");
        tampered[24] ^= 0x01;
        let bad_path = dir.join("tampered.awslab");
        fs::write(&bad_path, &tampered).expect("write tampered");
        assert!(BodySlabReader::open(&bad_path, true).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
