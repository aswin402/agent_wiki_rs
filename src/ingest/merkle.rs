//! Deterministic Merkle Directory Hash Tree for $O(\text{changed})$ Incremental Sync & Watch
//! (`LEANN`-inspired, pure `std` Rust).
//!
//! Computes bottom-up directory hashes `H(sorted(child_dirs, child_files))` with metadata
//! `(len, mtime)` fast-path caching:
//! - Clean workspace ticks short-circuit in **$O(1)$** via root-hash equality.
//! - Modified workspaces descend **only** into subtrees whose directory hash changed, skipping
//!   all unmodified subtrees without inspecting their files.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

use crate::error::Result;
use crate::ingest::sync::{collect_repo_files, fnv1a_64};

/// Deterministic leaf entry inside a [`MerkleTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleFileLeaf {
    /// Forward-slash normalized relative path from workspace root.
    pub rel_path: String,
    /// File byte length.
    pub len: u64,
    /// Modification timestamp seconds since Unix epoch.
    pub modified_secs: u64,
    /// Modification timestamp sub-second nanoseconds.
    pub modified_nanos: u32,
    /// Deterministic 64-bit FNV-1a content hash.
    pub content_hash: u64,
}

/// Internal directory node inside a [`MerkleTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleDirNode {
    /// Normalized relative directory path (`""` for workspace root).
    pub rel_dir: String,
    /// Bottom-up Merkle hash over sorted immediate child directories and files.
    pub hash: u64,
    /// Total files contained in this directory subtree.
    pub file_count: usize,
    /// Sorted immediate child directory relative paths.
    pub child_dirs: Vec<String>,
    /// Sorted immediate child file relative paths.
    pub child_files: Vec<String>,
}

/// Structural diff returned by [`MerkleTree::diff`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MerkleDiff {
    /// Newly added file relative paths.
    pub added: Vec<String>,
    /// Modified file relative paths.
    pub modified: Vec<String>,
    /// Deleted file relative paths.
    pub deleted: Vec<String>,
    /// Directory subtrees whose Merkle hash changed and were descended into.
    pub changed_dirs: Vec<String>,
    /// Number of unchanged directory subtrees skipped in $O(1)$ without descending into their files.
    pub unchanged_dirs_skipped: usize,
    /// Number of file leaves hashed via fast-path reuse vs full read during build.
    pub root_unchanged: bool,
}

impl MerkleDiff {
    /// Returns `true` if no files were added, modified, or deleted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.deleted.is_empty()
    }
}

/// Bottom-up Merkle directory hash tree over indexable repository files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MerkleTree {
    /// Root directory Merkle hash (`0` when empty).
    pub root_hash: u64,
    /// All directory nodes keyed by relative directory path (`""` = root).
    pub dirs: BTreeMap<String, MerkleDirNode>,
    /// All leaf files keyed by relative file path.
    pub files: BTreeMap<String, MerkleFileLeaf>,
    /// Number of file reads avoided via `(len, mtime)` metadata fast-path reuse.
    pub metadata_cache_hits: usize,
}

impl MerkleTree {
    /// Builds a deterministic [`MerkleTree`] over `root`, optionally reusing content hashes from
    /// `prev` whenever `(len, mtime)` metadata is unchanged.
    pub fn build_from_dir(root: impl AsRef<Path>, prev: Option<&Self>) -> Result<Self> {
        let root_path = root.as_ref();
        let mut discovered = Vec::new();
        if root_path.exists() {
            collect_repo_files(root_path, root_path, &mut discovered)?;
        }
        discovered.sort_by(|a, b| a.0.cmp(&b.0));

        let mut files: BTreeMap<String, MerkleFileLeaf> = BTreeMap::new();
        let mut metadata_cache_hits = 0_usize;

        for (rel, abs) in discovered {
            let Ok(meta) = fs::metadata(&abs) else {
                continue;
            };
            let len = meta.len();
            let (modified_secs, modified_nanos) = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()));

            let content_hash = if let Some(prev_tree) = prev
                && let Some(old_leaf) = prev_tree.files.get(&rel)
                && old_leaf.len == len
                && old_leaf.modified_secs == modified_secs
                && old_leaf.modified_nanos == modified_nanos
                && old_leaf.len > 0
            {
                metadata_cache_hits += 1;
                old_leaf.content_hash
            } else {
                let Ok(bytes) = fs::read(&abs) else {
                    continue;
                };
                fnv1a_64(&bytes)
            };

            files.insert(
                rel.clone(),
                MerkleFileLeaf {
                    rel_path: rel,
                    len,
                    modified_secs,
                    modified_nanos,
                    content_hash,
                },
            );
        }

        Ok(Self::from_leaves(files, metadata_cache_hits))
    }

    /// Constructs a deterministic bottom-up [`MerkleTree`] from precomputed file leaves.
    #[must_use]
    pub fn from_leaves(
        files: BTreeMap<String, MerkleFileLeaf>,
        metadata_cache_hits: usize,
    ) -> Self {
        let mut dir_files: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut dir_children: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        dir_files.entry(String::new()).or_default();
        dir_children.entry(String::new()).or_default();

        for rel in files.keys() {
            let parent = parent_dir(rel);
            dir_files
                .entry(parent.clone())
                .or_default()
                .push(rel.clone());

            // Register every ancestor directory link down to `""` (root).
            let mut cur = parent;
            while !cur.is_empty() {
                let anc = parent_dir(&cur);
                dir_files.entry(cur.clone()).or_default();
                dir_children.entry(cur.clone()).or_default();
                dir_children
                    .entry(anc.clone())
                    .or_default()
                    .insert(cur.clone());
                cur = anc;
            }
        }

        // Compute Merkle hashes bottom-up (deepest directories first).
        let mut all_dirs: Vec<String> = dir_files.keys().cloned().collect();
        all_dirs.sort_by(|a, b| dir_depth(b).cmp(&dir_depth(a)).then_with(|| a.cmp(b)));

        let mut dirs: BTreeMap<String, MerkleDirNode> = BTreeMap::new();
        for rel_dir in all_dirs {
            let mut child_files = dir_files.remove(&rel_dir).unwrap_or_default();
            child_files.sort();
            let child_dirs: Vec<String> = dir_children
                .remove(&rel_dir)
                .map_or_default(|s| s.into_iter().collect());

            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            let mut file_count = child_files.len();

            for cd in &child_dirs {
                if let Some(cnode) = dirs.get(cd) {
                    file_count += cnode.file_count;
                    mix_str(&mut h, "D:");
                    mix_str(&mut h, cd);
                    mix_u64(&mut h, cnode.hash);
                }
            }
            for cf in &child_files {
                if let Some(leaf) = files.get(cf) {
                    mix_str(&mut h, "F:");
                    mix_str(&mut h, cf);
                    mix_u64(&mut h, leaf.content_hash);
                }
            }

            dirs.insert(
                rel_dir.clone(),
                MerkleDirNode {
                    rel_dir,
                    hash: h,
                    file_count,
                    child_dirs,
                    child_files,
                },
            );
        }

        let root_hash = dirs.get("").map_or(0, |d| d.hash);
        Self {
            root_hash,
            dirs,
            files,
            metadata_cache_hits,
        }
    }

    /// Computes a top-down pruned Merkle diff transforming `self` -> `next`.
    ///
    /// Skips entire unchanged directory subtrees in $O(1)$ without descending into their files!
    #[must_use]
    pub fn diff(&self, next: &Self) -> MerkleDiff {
        if self.root_hash == next.root_hash && self.files.len() == next.files.len() {
            return MerkleDiff {
                added: Vec::new(),
                modified: Vec::new(),
                deleted: Vec::new(),
                changed_dirs: Vec::new(),
                unchanged_dirs_skipped: next.dirs.len(),
                root_unchanged: true,
            };
        }

        let mut out = MerkleDiff::default();
        self.diff_dir("", next, &mut out);
        out.added.sort();
        out.modified.sort();
        out.deleted.sort();
        out.changed_dirs.sort();
        out
    }

    fn diff_dir(&self, rel_dir: &str, next: &Self, out: &mut MerkleDiff) {
        let old_node = self.dirs.get(rel_dir);
        let new_node = next.dirs.get(rel_dir);

        match (old_node, new_node) {
            (Some(old_d), Some(new_d)) if old_d.hash == new_d.hash => {
                // Entire subtree is cryptographically/deterministically identical: skip O(1)!
                out.unchanged_dirs_skipped += count_subtree_dirs(&next.dirs, rel_dir);
            }
            (None, Some(new_d)) => {
                out.changed_dirs.push(rel_dir.to_string());
                for f in &new_d.child_files {
                    out.added.push(f.clone());
                }
                for cd in &new_d.child_dirs {
                    self.diff_dir(cd, next, out);
                }
            }
            (Some(old_d), None) => {
                out.changed_dirs.push(rel_dir.to_string());
                for f in &old_d.child_files {
                    out.deleted.push(f.clone());
                }
                for cd in &old_d.child_dirs {
                    self.diff_dir(cd, next, out);
                }
            }
            (Some(old_d), Some(new_d)) => {
                out.changed_dirs.push(rel_dir.to_string());

                let old_fset: BTreeSet<&str> =
                    old_d.child_files.iter().map(String::as_str).collect();
                let new_fset: BTreeSet<&str> =
                    new_d.child_files.iter().map(String::as_str).collect();

                for &nf in &new_fset {
                    if !old_fset.contains(nf) {
                        out.added.push(nf.to_string());
                    } else if let (Some(ol), Some(nl)) = (self.files.get(nf), next.files.get(nf))
                        && ol.content_hash != nl.content_hash
                    {
                        out.modified.push(nf.to_string());
                    }
                }
                for &of in &old_fset {
                    if !new_fset.contains(of) {
                        out.deleted.push(of.to_string());
                    }
                }

                let all_child_dirs: BTreeSet<&str> = old_d
                    .child_dirs
                    .iter()
                    .chain(new_d.child_dirs.iter())
                    .map(String::as_str)
                    .collect();
                for cd in all_child_dirs {
                    self.diff_dir(cd, next, out);
                }
            }
            (None, None) => {}
        }
    }
}

fn parent_dir(rel_path: &str) -> String {
    match rel_path.rsplit_once('/') {
        Some((parent, _)) => parent.to_string(),
        None => String::new(),
    }
}

fn dir_depth(rel_dir: &str) -> usize {
    if rel_dir.is_empty() {
        0
    } else {
        rel_dir.bytes().filter(|&b| b == b'/').count() + 1
    }
}

fn count_subtree_dirs(dirs: &BTreeMap<String, MerkleDirNode>, rel_dir: &str) -> usize {
    let Some(node) = dirs.get(rel_dir) else {
        return 0;
    };
    let mut total = 1_usize;
    for cd in &node.child_dirs {
        total += count_subtree_dirs(dirs, cd);
    }
    total
}

fn mix_str(h: &mut u64, s: &str) {
    for &b in s.as_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
    *h ^= 0xff;
    *h = h.wrapping_mul(0x0100_0000_01b3);
}

fn mix_u64(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merkle_tree_short_circuits_clean_roots_and_prunes_unchanged_subtrees() {
        let base = std::env::temp_dir().join(format!("agent_wiki_merkle_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("alpha/nested")).unwrap();
        fs::create_dir_all(base.join("beta/sub")).unwrap();
        fs::create_dir_all(base.join("gamma")).unwrap();

        fs::write(base.join("alpha/nested/a.rs"), "pub fn a() -> u32 { 1 }\n").unwrap();
        fs::write(base.join("beta/sub/b.rs"), "pub fn b() -> u32 { 2 }\n").unwrap();
        fs::write(base.join("gamma/c.md"), "# Gamma\nUnchanged doc.\n").unwrap();

        let t1 = MerkleTree::build_from_dir(&base, None).expect("build t1");
        let t2 = MerkleTree::build_from_dir(&base, Some(&t1)).expect("build t2");
        assert_eq!(t2.metadata_cache_hits, 3);
        let d_clean = t1.diff(&t2);
        assert!(d_clean.is_empty());
        assert!(d_clean.root_unchanged);
        assert!(d_clean.unchanged_dirs_skipped >= 4);

        // Edit one file in `beta/sub` and add one file in `gamma`, leaving `alpha/nested` untouched!
        fs::write(base.join("beta/sub/b.rs"), "pub fn b() -> u32 { 99 }\n").unwrap();
        fs::write(base.join("gamma/d.md"), "# Delta\nNew doc.\n").unwrap();
        let t3 = MerkleTree::build_from_dir(&base, None).expect("build t3");
        let d_change = t1.diff(&t3);
        assert_eq!(d_change.modified, vec!["beta/sub/b.rs".to_string()]);
        assert_eq!(d_change.added, vec!["gamma/d.md".to_string()]);
        assert_eq!(d_change.deleted, Vec::<String>::new());
        // `alpha` + `alpha/nested` (2 dirs) skipped completely without inspecting `a.rs`!
        assert!(d_change.unchanged_dirs_skipped >= 2);
        assert!(!d_change.changed_dirs.iter().any(|d| d.starts_with("alpha")));

        let _ = fs::remove_dir_all(&base);
    }
}
