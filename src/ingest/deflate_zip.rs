//! Pure-`std` RFC 1951 `DEFLATE` / RFC 1950 `zlib` Inflater & Safe ZIP Archive Reader
//! (0 external crates, `#![forbid(unsafe_code)]`).
//!
//! Powers zero-dependency conversion of ZIP-based document formats (`.docx`, `.xlsx`, `.pptx`,
//! `.epub`, `.odt`/`.ods`/`.odp`, recursive `.zip`) and `/FlateDecode` `.pdf` streams while
//! enforcing strict security limits against zip bombs and path-traversal archives.

use std::collections::BTreeMap;

use crate::error::{Result, WikiError};

/// Code-length alphabet permutation order defined in RFC 1951 Section 3.2.7.
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Base lengths for RFC 1951 length codes `257..=285`.
const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for RFC 1951 length codes `257..=285`.
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distances for RFC 1951 distance codes `0..=29`.
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for RFC 1951 distance codes `0..=29`.
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Security bounds enforced while unpacking ZIP archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipSafetyLimits {
    /// Maximum entries permitted in one archive (default `512`).
    pub max_entries: usize,
    /// Maximum uncompressed bytes per single entry (default `8 MiB`).
    pub max_entry_bytes: usize,
    /// Maximum cumulative uncompressed bytes across an archive (default `32 MiB`).
    pub max_total_bytes: usize,
    /// Maximum expansion ratio `uncompressed / compressed` before flagging a zip bomb (default `100`).
    pub max_compression_ratio: usize,
}

impl Default for ZipSafetyLimits {
    fn default() -> Self {
        Self {
            max_entries: 512,
            max_entry_bytes: 8 * 1024 * 1024,
            max_total_bytes: 32 * 1024 * 1024,
            max_compression_ratio: 100,
        }
    }
}

/// Returns `true` when `bytes` begins with a PKWARE ZIP local header or empty-archive signature.
#[must_use]
pub fn is_zip_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && (bytes[0..4] == [0x50, 0x4b, 0x03, 0x04] || bytes[0..4] == [0x50, 0x4b, 0x05, 0x06])
}

/// Inflates a raw RFC 1951 `DEFLATE` stream (stored, fixed Huffman, and dynamic Huffman blocks)
/// with strict `max_output` memory capping.
pub fn inflate_raw(data: &[u8], max_output: usize) -> Result<Vec<u8>> {
    let mut reader = BitReader::new(data);
    let mut out = Vec::new();

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;

        match btype {
            0 => {
                // Stored (uncompressed) block.
                reader.align_byte();
                let len = reader.read_u16_le()? as usize;
                let nlen = reader.read_u16_le()? as usize;
                if (len ^ nlen) != 0xffff {
                    return Err(WikiError::Parse(
                        "DEFLATE stored block LEN/NLEN mismatch".to_string(),
                    ));
                }
                if out.len().saturating_add(len) > max_output {
                    return Err(WikiError::Parse(
                        "DEFLATE output exceeded max_output safety bound".to_string(),
                    ));
                }
                let raw = reader.read_aligned_bytes(len)?;
                out.extend_from_slice(raw);
            }
            1 => {
                let (lit_tree, dist_tree) = fixed_huffman_trees()?;
                decode_huffman_block(&mut reader, &lit_tree, &dist_tree, &mut out, max_output)?;
            }
            2 => {
                let (lit_tree, dist_tree) = read_dynamic_huffman_trees(&mut reader)?;
                decode_huffman_block(&mut reader, &lit_tree, &dist_tree, &mut out, max_output)?;
            }
            _ => {
                return Err(WikiError::Parse(
                    "invalid DEFLATE block type (3)".to_string(),
                ));
            }
        }

        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

/// Inflates an RFC 1950 `zlib`-wrapped `DEFLATE` stream (used by PDF `/FlateDecode` streams).
pub fn inflate_zlib(data: &[u8], max_output: usize) -> Result<Vec<u8>> {
    if data.len() < 2 {
        return Err(WikiError::Parse("truncated zlib header".to_string()));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 {
        return Err(WikiError::Parse(format!(
            "unsupported zlib compression method {}",
            cmf & 0x0f
        )));
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err(WikiError::Parse("invalid zlib header checksum".to_string()));
    }
    let mut offset = 2_usize;
    if (flg & 0x20) != 0 {
        // Preset dictionary ID (4 bytes).
        if data.len() < 6 {
            return Err(WikiError::Parse("truncated zlib FDICT".to_string()));
        }
        offset += 4;
    }
    inflate_raw(&data[offset..], max_output)
}

/// Encodes `data` into a valid RFC 1950 `zlib` stream using RFC 1951 Stored blocks (pure `std`,
/// zero dependencies — useful for deterministic round-trip packaging and testing).
#[must_use]
pub fn zlib_encode_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    // Standard zlib header: CMF=0x78 (DEFLATE, 32K window), FLG=0x01 (0x7801 % 31 == 0).
    out.push(0x78);
    out.push(0x01);

    if data.is_empty() {
        out.push(0x01); // BFINAL=1, BTYPE=0
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0xffff_u16.to_le_bytes());
    } else {
        let chunks: Vec<&[u8]> = data.chunks(65_535).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let bfinal = u8::from(idx + 1 == chunks.len());
            out.push(bfinal); // BTYPE=0
            let len = chunk.len() as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }

    let adler = adler32(data);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

/// Parsed metadata for a single file inside a [`ZipArchive`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipEntryInfo {
    /// Sanitized forward-slash relative path inside the archive.
    pub name: String,
    /// Compression method (`0` = Stored, `8` = Deflate).
    pub compression_method: u16,
    /// Compressed payload length in bytes.
    pub compressed_size: usize,
    /// Declared uncompressed length in bytes.
    pub uncompressed_size: usize,
    /// Byte offset of the Local File Header within the archive buffer.
    local_header_offset: usize,
}

/// Zero-dependency, zip-bomb-guarded ZIP archive reader backed by a borrowed byte slice.
#[derive(Debug, Clone)]
pub struct ZipArchive<'a> {
    bytes: &'a [u8],
    limits: ZipSafetyLimits,
    entries: BTreeMap<String, ZipEntryInfo>,
}

impl<'a> ZipArchive<'a> {
    /// Parses a ZIP archive's Central Directory while enforcing [`ZipSafetyLimits`] and rejecting
    /// path-traversal entries (`..`, absolute paths).
    pub fn parse(bytes: &'a [u8], limits: ZipSafetyLimits) -> Result<Self> {
        let eocd_offset = find_eocd(bytes).ok_or_else(|| {
            WikiError::Parse("ZIP End of Central Directory not found".to_string())
        })?;

        let total_entries = read_u16_at(bytes, eocd_offset + 10)? as usize;
        let cd_size = read_u32_at(bytes, eocd_offset + 12)? as usize;
        let cd_offset = read_u32_at(bytes, eocd_offset + 16)? as usize;

        if total_entries > limits.max_entries {
            return Err(WikiError::Parse(format!(
                "ZIP archive entry count ({total_entries}) exceeds limit ({})",
                limits.max_entries
            )));
        }
        let cd_end = cd_offset
            .checked_add(cd_size)
            .ok_or_else(|| WikiError::Parse("ZIP central directory overflow".to_string()))?;
        if cd_end > bytes.len() {
            return Err(WikiError::Parse(
                "ZIP central directory extends past EOF".to_string(),
            ));
        }

        let mut entries = BTreeMap::new();
        let mut pos = cd_offset;
        let mut cumulative_uncompressed = 0_usize;

        for _ in 0..total_entries {
            if pos + 46 > cd_end {
                return Err(WikiError::Parse(
                    "truncated ZIP central directory entry".to_string(),
                ));
            }
            let sig = read_u32_at(bytes, pos)?;
            if sig != 0x0201_4b50 {
                return Err(WikiError::Parse(
                    "invalid ZIP central directory entry signature".to_string(),
                ));
            }
            let compression_method = read_u16_at(bytes, pos + 10)?;
            let compressed_size = read_u32_at(bytes, pos + 20)? as usize;
            let uncompressed_size = read_u32_at(bytes, pos + 24)? as usize;
            let name_len = read_u16_at(bytes, pos + 28)? as usize;
            let extra_len = read_u16_at(bytes, pos + 30)? as usize;
            let comment_len = read_u16_at(bytes, pos + 32)? as usize;
            let local_header_offset = read_u32_at(bytes, pos + 42)? as usize;

            let name_start = pos + 46;
            let name_end = name_start + name_len;
            if name_end > cd_end {
                return Err(WikiError::Parse("truncated ZIP entry filename".to_string()));
            }
            let raw_name = String::from_utf8_lossy(&bytes[name_start..name_end]).into_owned();
            pos = name_end + extra_len + comment_len;

            // Skip directory-only markers.
            if raw_name.ends_with('/') {
                continue;
            }
            let safe_name = sanitize_zip_path(&raw_name)?;

            if uncompressed_size > limits.max_entry_bytes {
                return Err(WikiError::Parse(format!(
                    "ZIP entry `{safe_name}` ({uncompressed_size} B) exceeds max_entry_bytes ({})",
                    limits.max_entry_bytes
                )));
            }
            if compressed_size > 0
                && uncompressed_size > 4096
                && uncompressed_size / compressed_size > limits.max_compression_ratio
            {
                return Err(WikiError::Parse(format!(
                    "ZIP entry `{safe_name}` triggered zip-bomb ratio guard ({uncompressed_size}/{compressed_size})"
                )));
            }
            cumulative_uncompressed = cumulative_uncompressed.saturating_add(uncompressed_size);
            if cumulative_uncompressed > limits.max_total_bytes {
                return Err(WikiError::Parse(format!(
                    "ZIP archive total uncompressed size exceeds limit ({})",
                    limits.max_total_bytes
                )));
            }

            entries.insert(
                safe_name.clone(),
                ZipEntryInfo {
                    name: safe_name,
                    compression_method,
                    compressed_size,
                    uncompressed_size,
                    local_header_offset,
                },
            );
        }

        Ok(Self {
            bytes,
            limits,
            entries,
        })
    }

    /// Returns sorted entry names contained in this archive.
    #[must_use]
    pub fn entry_names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Returns `true` if the archive contains an entry at `name`.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Returns metadata for `name`, if present.
    #[must_use]
    pub fn info(&self, name: &str) -> Option<&ZipEntryInfo> {
        self.entries.get(name)
    }

    /// Extracts and decompresses `name` into memory while strictly enforcing `max_entry_bytes`.
    pub fn read_entry(&self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .entries
            .get(name)
            .ok_or_else(|| WikiError::Parse(format!("ZIP entry `{name}` not found")))?;

        let lh = info.local_header_offset;
        if lh + 30 > self.bytes.len() {
            return Err(WikiError::Parse(format!(
                "ZIP local header out of bounds for `{name}`"
            )));
        }
        if read_u32_at(self.bytes, lh)? != 0x0403_4b50 {
            return Err(WikiError::Parse(format!(
                "invalid ZIP local header signature for `{name}`"
            )));
        }
        let local_name_len = read_u16_at(self.bytes, lh + 26)? as usize;
        let local_extra_len = read_u16_at(self.bytes, lh + 28)? as usize;
        let data_start = lh + 30 + local_name_len + local_extra_len;
        let data_end = data_start
            .checked_add(info.compressed_size)
            .ok_or_else(|| WikiError::Parse("ZIP entry data offset overflow".to_string()))?;
        if data_end > self.bytes.len() {
            return Err(WikiError::Parse(format!(
                "ZIP entry `{name}` payload truncated past EOF"
            )));
        }
        let payload = &self.bytes[data_start..data_end];
        let cap = self.limits.max_entry_bytes;

        match info.compression_method {
            0 => {
                if payload.len() > cap {
                    return Err(WikiError::Parse(format!(
                        "ZIP stored entry `{name}` exceeds max_entry_bytes"
                    )));
                }
                Ok(payload.to_vec())
            }
            8 => {
                let inflated = inflate_raw(payload, cap)?;
                if info.compressed_size > 0
                    && inflated.len() > 4096
                    && inflated.len() / info.compressed_size > self.limits.max_compression_ratio
                {
                    return Err(WikiError::Parse(format!(
                        "ZIP entry `{name}` exceeded runtime zip-bomb ratio guard"
                    )));
                }
                Ok(inflated)
            }
            other => Err(WikiError::Parse(format!(
                "unsupported ZIP compression method {other} in `{name}`"
            ))),
        }
    }

    /// Extracts `name` and decodes it as UTF-8 (lossy fallback for non-UTF-8 legacy documents).
    pub fn read_entry_string(&self, name: &str) -> Result<String> {
        let bytes = self.read_entry(name)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Builds a valid uncompressed (method 0 = Stored) ZIP archive in memory from `(name, bytes)`
/// pairs (pure `std`, deterministic CRC-32 — ideal for packaging & self-contained format tests).
#[must_use]
pub fn build_stored_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in files {
        let local_offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;

        // Local File Header
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0_u16.to_le_bytes()); // flags
        out.extend_from_slice(&0_u16.to_le_bytes()); // method = Stored
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central Directory Header
        central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0_u16.to_le_bytes()); // flags
        central.extend_from_slice(&0_u16.to_le_bytes()); // method = Stored
        central.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0_u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0_u16.to_le_bytes()); // disk number
        central.extend_from_slice(&0_u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0_u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    let count = files.len() as u16;
    out.extend_from_slice(&central);

    // End of Central Directory (EOCD)
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // disk
    out.extend_from_slice(&0_u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // comment len
    out
}

// ---------------------------------------------------------------------------
// Internal RFC 1951 bit reader, canonical Huffman tree & ZIP helpers
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure_bits(&mut self, n: u32) -> Result<()> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err(WikiError::Parse(
                    "unexpected EOF in DEFLATE stream".to_string(),
                ));
            }
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let mask = (1_u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_count % 8;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_u16_le(&mut self) -> Result<u16> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_aligned_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        self.align_byte();
        // Rewind any buffered whole bytes back onto the slice cursor.
        let buffered_bytes = (self.bit_count / 8) as usize;
        self.byte_pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_count = 0;
        let end = self
            .byte_pos
            .checked_add(len)
            .ok_or_else(|| WikiError::Parse("DEFLATE slice overflow".to_string()))?;
        if end > self.data.len() {
            return Err(WikiError::Parse(
                "truncated DEFLATE stored block".to_string(),
            ));
        }
        let slice = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(slice)
    }
}

/// Compact canonical Huffman decoder (RFC 1951 Section 3.2.2) — zero heap hashmaps.
struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0_u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(WikiError::Parse(
                    "Huffman code length exceeds 15 bits".to_string(),
                ));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }

        // Compute per-length start offsets into `symbols`.
        let mut offsets = [0_u16; 16];
        let mut total = 0_u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
        }

        let mut symbols = vec![0_u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }

        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0_i32;
        let mut first = 0_i32;
        let mut index = 0_i32;

        for len in 1..=15_usize {
            code |= reader.read_bits(1)?.cast_signed();
            let count = i32::from(self.counts[len]);
            if code - count < first {
                let sym_idx = (index + (code - first)) as usize;
                return self.symbols.get(sym_idx).copied().ok_or_else(|| {
                    WikiError::Parse("Huffman symbol index out of range".to_string())
                });
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(WikiError::Parse(
            "invalid Huffman code in DEFLATE stream".to_string(),
        ))
    }
}

fn fixed_huffman_trees() -> Result<(HuffmanTree, HuffmanTree)> {
    let mut lit_lengths = [0_u8; 288];
    for len in &mut lit_lengths[0..=143] {
        *len = 8;
    }
    for len in &mut lit_lengths[144..=255] {
        *len = 9;
    }
    for len in &mut lit_lengths[256..=279] {
        *len = 7;
    }
    for len in &mut lit_lengths[280..=287] {
        *len = 8;
    }
    let dist_lengths = [5_u8; 32];
    Ok((
        HuffmanTree::from_lengths(&lit_lengths)?,
        HuffmanTree::from_lengths(&dist_lengths)?,
    ))
}

fn read_dynamic_huffman_trees(reader: &mut BitReader<'_>) -> Result<(HuffmanTree, HuffmanTree)> {
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(WikiError::Parse(
            "DEFLATE dynamic Huffman header out of bounds".to_string(),
        ));
    }

    let mut cl_lengths = [0_u8; 19];
    for i in 0..hclen {
        cl_lengths[CL_ORDER[i]] = reader.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;

    let total_codes = hlit + hdist;
    let mut all_lengths = Vec::with_capacity(total_codes);
    while all_lengths.len() < total_codes {
        let sym = cl_tree.decode(reader)?;
        match sym {
            0..=15 => all_lengths.push(sym as u8),
            16 => {
                let prev = *all_lengths.last().ok_or_else(|| {
                    WikiError::Parse("DEFLATE repeat code 16 with no previous length".to_string())
                })?;
                let repeat = reader.read_bits(2)? as usize + 3;
                for _ in 0..repeat {
                    if all_lengths.len() >= total_codes {
                        break;
                    }
                    all_lengths.push(prev);
                }
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                for _ in 0..repeat {
                    if all_lengths.len() >= total_codes {
                        break;
                    }
                    all_lengths.push(0);
                }
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                for _ in 0..repeat {
                    if all_lengths.len() >= total_codes {
                        break;
                    }
                    all_lengths.push(0);
                }
            }
            _ => {
                return Err(WikiError::Parse(
                    "invalid code-length symbol in DEFLATE".to_string(),
                ));
            }
        }
    }

    let lit_tree = HuffmanTree::from_lengths(&all_lengths[..hlit])?;
    let dist_tree = HuffmanTree::from_lengths(&all_lengths[hlit..hlit + hdist])?;
    Ok((lit_tree, dist_tree))
}

fn decode_huffman_block(
    reader: &mut BitReader<'_>,
    lit_tree: &HuffmanTree,
    dist_tree: &HuffmanTree,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<()> {
    loop {
        let sym = lit_tree.decode(reader)?;
        match sym {
            0..=255 => {
                if out.len() >= max_output {
                    return Err(WikiError::Parse(
                        "DEFLATE output exceeded max_output safety bound".to_string(),
                    ));
                }
                out.push(sym as u8);
            }
            256 => break,
            257..=285 => {
                let l_idx = (sym - 257) as usize;
                let length = LENGTH_BASE[l_idx] + reader.read_bits(LENGTH_EXTRA[l_idx])? as usize;
                let d_sym = dist_tree.decode(reader)? as usize;
                if d_sym >= 30 {
                    return Err(WikiError::Parse(
                        "invalid DEFLATE distance symbol".to_string(),
                    ));
                }
                let dist = DIST_BASE[d_sym] + reader.read_bits(DIST_EXTRA[d_sym])? as usize;
                if dist == 0 || dist > out.len() {
                    return Err(WikiError::Parse(
                        "DEFLATE back-reference distance exceeds output window".to_string(),
                    ));
                }
                if out.len().saturating_add(length) > max_output {
                    return Err(WikiError::Parse(
                        "DEFLATE LZ77 copy exceeded max_output safety bound".to_string(),
                    ));
                }
                for _ in 0..length {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
            _ => {
                return Err(WikiError::Parse(format!(
                    "invalid DEFLATE literal/length symbol {sym}"
                )));
            }
        }
    }
    Ok(())
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let min_pos = bytes.len().saturating_sub(65_557);
    let mut pos = bytes.len() - 22;
    loop {
        if bytes[pos] == 0x50
            && bytes[pos + 1] == 0x4b
            && bytes[pos + 2] == 0x05
            && bytes[pos + 3] == 0x06
        {
            return Some(pos);
        }
        if pos == min_pos {
            break;
        }
        pos -= 1;
    }
    None
}

fn sanitize_zip_path(raw: &str) -> Result<String> {
    let norm = raw.replace('\\', "/");
    if norm.starts_with('/') || norm.contains(':') {
        return Err(WikiError::Parse(format!(
            "rejected unsafe absolute ZIP path `{raw}`"
        )));
    }
    let mut parts = Vec::new();
    for seg in norm.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(WikiError::Parse(format!(
                "rejected path-traversal ZIP entry `{raw}`"
            )));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(WikiError::Parse("empty ZIP entry path".to_string()));
    }
    Ok(parts.join("/"))
}

fn read_u16_at(bytes: &[u8], off: usize) -> Result<u16> {
    if off + 2 > bytes.len() {
        return Err(WikiError::Parse("unexpected EOF reading u16".to_string()));
    }
    Ok(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

fn read_u32_at(bytes: &[u8], off: usize) -> Result<u32> {
    if off + 4 > bytes.len() {
        return Err(WikiError::Parse("unexpected EOF reading u32".to_string()));
    }
    Ok(u32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ]))
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a = 1_u32;
    let mut b = 0_u32;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflates_stored_fixed_huffman_dynamic_huffman_zlib_and_guards_zip_traversal() {
        // 1. Stored zlib round-trip
        let msg = b"AgentWiki pure-std RFC 1951 DEFLATE and ZIP verification payload!";
        let z_stored = zlib_encode_stored(msg);
        assert_eq!(inflate_zlib(&z_stored, 4096).expect("stored zlib"), msg);

        // 2. Real zlib Fixed-Huffman stream for "hello hello hello" (generated by standard zlib)
        let z_fixed: &[u8] = &[
            0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00, 0x6b, 0x02,
            0x09, 0x20,
        ];
        assert_eq!(
            inflate_zlib(z_fixed, 1024).expect("fixed huffman zlib"),
            b"hello hello hello"
        );

        // 3. Real zlib Dynamic-Huffman (BTYPE=2) stream for a longer repeated technical paragraph
        //    compressed with standard RFC 1950/1951 level-9 deflate!
        let expected_dyn = "AgentWiki pure-std Rust hypergraph engine supports DOCX, XLSX, PPTX, EPUB, and PDF FlateDecode streams without external crates. ".repeat(6);
        let z_dyn: &[u8] = &[
            0x78, 0xda, 0xed, 0xcd, 0x41, 0x0e, 0xc2, 0x20, 0x10, 0x85, 0xe1, 0xab, 0xbc, 0x03,
            0x54, 0xef, 0x50, 0xc5, 0xae, 0x4c, 0x24, 0x5a, 0x63, 0xb7, 0xa4, 0x4c, 0x80, 0x58,
            0x29, 0x99, 0x19, 0xa2, 0xde, 0x5e, 0x6e, 0xe1, 0xa6, 0x9b, 0x7f, 0xf5, 0x5e, 0xbe,
            0x3e, 0x50, 0xd6, 0x47, 0x7a, 0x26, 0x94, 0xca, 0xb4, 0x13, 0xf5, 0xb8, 0x56, 0x51,
            0xc4, 0x6f, 0x21, 0x0e, 0xec, 0x4a, 0x04, 0xe5, 0x90, 0x32, 0x41, 0x6a, 0x29, 0x2b,
            0xab, 0xc0, 0x5c, 0x8e, 0x53, 0x87, 0xe9, 0x7c, 0x6b, 0xb5, 0x76, 0x6c, 0x3d, 0xd9,
            0xfb, 0xa1, 0x83, 0xcb, 0x1e, 0xd6, 0x0c, 0x18, 0x16, 0xa7, 0x64, 0x68, 0x5e, 0x7d,
            0x3b, 0x29, 0x93, 0x7b, 0x09, 0xde, 0x49, 0xe3, 0x5a, 0x15, 0xf4, 0x51, 0xe2, 0xec,
            0x16, 0xcc, 0xdc, 0x46, 0xb2, 0x47, 0xbf, 0xf9, 0x9b, 0xff, 0x47, 0xff, 0x07, 0x4e,
            0x2e, 0x0c, 0xde,
        ];
        assert_eq!(
            inflate_zlib(z_dyn, 4096).expect("dynamic huffman zlib"),
            expected_dyn.as_bytes()
        );
        // Verify our max_output zip-bomb guard blocks oversized payloads cleanly!
        assert!(inflate_zlib(z_dyn, 32).is_err());

        // 4. ZIP archive round-trip & path-traversal rejection
        let zip_bytes = build_stored_zip(&[
            (
                "word/document.xml",
                b"<w:document><w:body><w:p>Hello</w:p></w:body></w:document>",
            ),
            ("docProps/core.xml", b"<dc:title>Spec</dc:title>"),
        ]);
        assert!(is_zip_magic(&zip_bytes));
        let archive = ZipArchive::parse(&zip_bytes, ZipSafetyLimits::default()).expect("parse zip");
        assert!(archive.contains("word/document.xml"));
        assert!(
            archive
                .read_entry_string("word/document.xml")
                .expect("read entry")
                .contains("Hello")
        );

        let evil_zip = build_stored_zip(&[("../../etc/passwd", b"root:x:0:0")]);
        assert!(ZipArchive::parse(&evil_zip, ZipSafetyLimits::default()).is_err());
    }
}
