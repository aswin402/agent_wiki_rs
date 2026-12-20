//! Virtual Context Filesystem (`wiki://`) and Priority-Queue Directory Recursive Retrieval
//! (`volcengine/OpenViking`-inspired + Hypergraph Bridge, pure `std` Rust).
//!
//! Exposes the entire bi-temporal hypergraph and pinned Core Memory Blocks through a
//! deterministic, agent-navigable virtual filesystem:
//! - `wiki://blocks/<label>` — Pinned Core Memory & Shared Multi-Agent CAS Blocks
//! - `wiki://skills/<scope>/<slug>` — Procedural `SKILL.md` nodes
//! - `wiki://workflows/<scope>/<slug>` — Induced/authored multi-step workflows
//! - `wiki://code/<dir>/<slug>` — Grounded source-code modules & symbols (`file:line`)
//! - `wiki://wiki/<domain>/<slug>` — Synthesized wiki pages & architecture docs
//! - `wiki://memories/<scope>/<domain>/<slug>` — Bi-temporal facts & claims
//! - `wiki://resources/<domain>/<slug>` — Raw sources & external assets
//! - `wiki://entities/<domain>/<slug>` — Domain entities
//!
//! Supports `ls`, `tree`, `cat --tier L0|L1|L2`, `grep`, and **Priority-Queue Directory
//! Recursive Retrieval** (scoring `L0` `.abstract` -> drilling into `L1` `.overview` ->
//! ranking `L2` leaves + 1-hop hypergraph cross-tree bridges) with a full auditable
//! [`RetrievalTrajectory`].

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::model::{
    CoreMemoryBlock, EdgeKind, Node, NodeId, NodeKind, NodeStatus, ResolutionTier, Timestamp,
};
use crate::retrieval::tokenizer::{char_trigram_weights, for_each_token, sparse_cosine};

/// Kind of entry in the `wiki://` virtual context filesystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VfsEntryKind {
    /// Virtual directory containing child directories and/or items.
    Directory,
    /// Hypergraph knowledge/code/skill node.
    Node,
    /// Pinned Core Memory Block.
    Block,
}

impl VfsEntryKind {
    /// Short canonical label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Directory => "dir",
            Self::Node => "node",
            Self::Block => "block",
        }
    }
}

/// Single entry returned by [`vfs_ls`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsEntry {
    /// Canonical `wiki://...` URI.
    pub uri: String,
    /// Short basename segment.
    pub name: String,
    /// Entry kind (`Directory`, `Node`, or `Block`).
    pub kind: VfsEntryKind,
    /// Associated [`NodeId`] if `kind == VfsEntryKind::Node`.
    pub node_id: Option<NodeId>,
    /// Concise L0 abstract / handle preview.
    pub abstract_l0: String,
    /// Number of descendants when `kind == VfsEntryKind::Directory` (`0` for leaves).
    pub child_count: usize,
}

/// Single match returned by [`vfs_grep`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsGrepHit {
    /// Canonical `wiki://...` URI.
    pub uri: String,
    /// Optional node ID (`None` for Core Memory Blocks).
    pub node_id: Option<NodeId>,
    /// Matching title or block label.
    pub title: String,
    /// First matching line snippet.
    pub snippet: String,
}

/// Configuration for [`vfs_recursive_search`].
#[derive(Debug, Clone)]
pub struct VfsSearchConfig {
    /// Maximum ranked leaf results returned (default `6`).
    pub top_k: usize,
    /// Maximum top-scoring child directories expanded per level (default `3`).
    pub beam_width: usize,
    /// Maximum recursion depth below `scope_uri` (default `5`).
    pub max_depth: usize,
    /// Parent score propagation factor $\lambda \in [0, 1]$ (default `0.30`).
    pub parent_decay: f64,
    /// Whether to bridge 1-hop hyperedges (`CodeCalls`/`CodeImports`/`WikiLink`/`SkillAppliesTo`)
    /// from top winning leaves across pruned sibling subtrees.
    pub bridge_hyperedges: bool,
    /// Optional requesting agent ID for ACL enforcement.
    pub agent_id: Option<String>,
    /// Current logical timestamp for TTL expiration checks.
    pub now: Timestamp,
}

impl Default for VfsSearchConfig {
    fn default() -> Self {
        Self {
            top_k: 6,
            beam_width: 3,
            max_depth: 5,
            parent_decay: 0.30,
            bridge_hyperedges: true,
            agent_id: None,
            now: Timestamp(0),
        }
    }
}

/// Single audited directory-exploration step inside a [`RetrievalTrajectory`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryStep {
    /// Depth below `scope_uri`.
    pub depth: usize,
    /// Directory URI evaluated at this step.
    pub dir_uri: String,
    /// Propagated priority score of this directory.
    pub score: f64,
    /// Child directories selected for deeper expansion.
    pub expanded_children: Vec<String>,
    /// Sibling child directories pruned to avoid cross-subtree distraction.
    pub pruned_children: Vec<String>,
    /// Number of leaf items scored directly inside this directory.
    pub leaves_scored: usize,
}

/// Visualizable, auditable step-by-step directory traversal trace (`OpenViking` trajectory).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RetrievalTrajectory {
    /// Root `wiki://` scope where retrieval began.
    pub scope_uri: String,
    /// Ordered sequence of priority-queue directory expansions.
    pub steps: Vec<TrajectoryStep>,
    /// Total directories present under `scope_uri`.
    pub total_dirs: usize,
    /// Total directories actually expanded (excluding pruned subtrees).
    pub dirs_expanded: usize,
    /// Total sibling directories pruned top-down.
    pub dirs_pruned: usize,
    /// Total leaf nodes skipped via top-down subtree pruning.
    pub leaves_pruned: usize,
    /// Additional cross-tree nodes bridged via hypergraph edges from top leaves.
    pub hypergraph_bridges_added: usize,
}

impl RetrievalTrajectory {
    /// Renders a human- and agent-readable Markdown trace of how retrieval navigated `wiki://`.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "## Retrieval Trajectory (`{}`)", self.scope_uri);
        let _ = writeln!(
            out,
            "- **Directories:** {}/{} expanded, {} pruned | **Leaves Pruned:** {} | **Hypergraph Bridges:** {}",
            self.dirs_expanded,
            self.total_dirs,
            self.dirs_pruned,
            self.leaves_pruned,
            self.hypergraph_bridges_added
        );
        for step in &self.steps {
            let _ = writeln!(
                out,
                "- [depth={}] `{}` (score={:.3}, leaves={}, expanded=[{}], pruned=[{}])",
                step.depth,
                step.dir_uri,
                step.score,
                step.leaves_scored,
                step.expanded_children.join(", "),
                step.pruned_children.join(", ")
            );
        }
        out
    }
}

/// Single ranked result from [`vfs_recursive_search`].
#[derive(Debug, Clone, PartialEq)]
pub struct VfsSearchHit {
    /// Canonical `wiki://...` URI.
    pub uri: String,
    /// Matched node ID (`None` if a pinned Core Memory Block).
    pub node_id: Option<NodeId>,
    /// Display title.
    pub title: String,
    /// Propagated score combining local match + parent directory score.
    pub score: f64,
    /// Whether this result was discovered via a cross-tree hypergraph bridge.
    pub via_hypergraph_bridge: bool,
    /// Concise L1 digest preview.
    pub digest: String,
}

/// Full output of [`vfs_recursive_search`] containing both ranked hits and the audited trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct VfsSearchResult {
    /// Ranked hits ordered descending by propagated score.
    pub hits: Vec<VfsSearchHit>,
    /// Auditable directory traversal trajectory.
    pub trajectory: RetrievalTrajectory,
}

/// Computes the deterministic canonical `wiki://` URI for any hypergraph [`Node`].
#[must_use]
pub fn node_vfs_uri(node: &Node) -> String {
    let scope = node
        .project_scope
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("global");
    let slug = slugify(&node.title);
    let unique_slug = format!("{slug}_n{}", node.id.raw());

    if let Some(cat) = node.memory_category {
        let root_ns = if cat.is_user_scoped() {
            "user"
        } else {
            "agent"
        };
        return format!(
            "wiki://{root_ns}/memories/{}/{scope}/{unique_slug}",
            cat.as_str()
        );
    }

    match node.kind {
        NodeKind::Skill => format!("wiki://skills/{scope}/{unique_slug}"),
        NodeKind::Workflow => format!("wiki://workflows/{scope}/{unique_slug}"),
        NodeKind::WikiPage => {
            let domain = primary_domain_tag(node, "general");
            format!("wiki://wiki/{domain}/{unique_slug}")
        }
        NodeKind::Fact => {
            let domain = primary_domain_tag(node, "facts");
            format!("wiki://memories/{scope}/{domain}/{unique_slug}")
        }
        NodeKind::RawSource => {
            let domain = primary_domain_tag(node, "raw");
            format!("wiki://resources/{domain}/{unique_slug}")
        }
        NodeKind::Episode => format!("wiki://sessions/{unique_slug}"),
        NodeKind::Entity => {
            if let Some(ref loc) = node.source_loc {
                let file_part = loc.split(':').next().unwrap_or(loc);
                let dir_part = file_part
                    .rsplit_once('/')
                    .map_or("root", |(d, _)| d)
                    .trim_matches('/');
                if dir_part.is_empty() {
                    format!("wiki://code/root/{unique_slug}")
                } else {
                    format!("wiki://code/{dir_part}/{unique_slug}")
                }
            } else {
                let domain = primary_domain_tag(node, "general");
                format!("wiki://entities/{domain}/{unique_slug}")
            }
        }
    }
}

/// Computes the deterministic `wiki://` URI for a [`CoreMemoryBlock`].
#[must_use]
pub fn block_vfs_uri(label: &str) -> String {
    let clean = label.trim().trim_start_matches('/');
    format!("wiki://blocks/{clean}")
}

/// Normalizes a user-provided URI into canonical `wiki://...` form without trailing slash.
#[must_use]
pub fn normalize_vfs_uri(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "/" || trimmed == "wiki://" || trimmed == "wiki:///" {
        return "wiki://".to_string();
    }
    let body = trimmed
        .strip_prefix("wiki://")
        .unwrap_or(trimmed)
        .trim_matches('/');
    if body.is_empty() {
        "wiki://".to_string()
    } else {
        format!("wiki://{body}")
    }
}

#[derive(Debug, Clone)]
struct VfsLeaf {
    uri: String,
    name: String,
    kind: VfsEntryKind,
    node_id: Option<NodeId>,
    block_label: Option<String>,
}

impl VfsLeaf {
    fn title<'a>(&'a self, store: &'a HypergraphStore) -> &'a str {
        if let Some(nid) = self.node_id
            && let Some(n) = store.node(nid)
        {
            return &n.title;
        }
        self.block_label.as_deref().unwrap_or(&self.name)
    }

    fn l0(&self, store: &HypergraphStore) -> String {
        if let Some(nid) = self.node_id
            && let Some(n) = store.node(nid)
        {
            return n.content.handle.clone();
        }
        if let Some(ref lbl) = self.block_label
            && let Some(b) = store.block(lbl)
        {
            return format!(
                "[block] {} (v{}, pinned={}, {}/{} chars)",
                b.label,
                b.version,
                b.pinned,
                b.chars_used(),
                b.limit_chars
            );
        }
        self.name.clone()
    }

    fn l1_ref<'a>(&'a self, store: &'a HypergraphStore) -> Option<&'a str> {
        if let Some(nid) = self.node_id
            && let Some(n) = store.node(nid)
        {
            return Some(n.content.digest.as_str());
        }
        None
    }

    fn l1(&self, store: &HypergraphStore) -> String {
        if let Some(s) = self.l1_ref(store) {
            return s.to_string();
        }
        if let Some(ref lbl) = self.block_label
            && let Some(b) = store.block(lbl)
        {
            return if b.description.is_empty() {
                b.value.chars().take(180).collect()
            } else {
                format!(
                    "{}: {}",
                    b.description,
                    b.value.chars().take(160).collect::<String>()
                )
            };
        }
        String::new()
    }

    fn l2<'a>(&'a self, store: &'a HypergraphStore) -> &'a str {
        if let Some(nid) = self.node_id
            && let Some(n) = store.node(nid)
        {
            return &n.content.full;
        }
        if let Some(ref lbl) = self.block_label
            && let Some(b) = store.block(lbl)
        {
            return &b.value;
        }
        ""
    }
}

#[derive(Debug, Clone, Default)]
struct VfsDir {
    uri: String,
    child_dirs: BTreeSet<String>,
    leaves: Vec<usize>,
    abstract_l0: String,
    /// Top-K rarest/highest-IDF hashed tokens bubbled bottom-up (eliminates shallow-abstract
    /// blindness on deep 4+ level directories with zero `String` cloning!).
    signature_hashes: Vec<(u64, f64)>,
    /// 2048-bit (`[u64; 32]`, $k=3$) bottom-up descendant Bloom filter preventing vocabulary
    /// truncation on large multi-file directories (`0%` false negatives, $O(1)$ bitwise-OR merge).
    term_bloom: [u64; 32],
    /// Fraction of set bits in `term_bloom` for Bayesian chance-corrected excess-recall scoring.
    bloom_fill: f64,
    total_leaf_descendants: usize,
}

#[derive(Debug, Clone)]
struct VfsTree {
    dirs: BTreeMap<String, VfsDir>,
    leaves: Vec<VfsLeaf>,
    leaf_by_uri: BTreeMap<String, usize>,
    leaf_by_node: BTreeMap<NodeId, usize>,
}

/// Revision-synced, ACL- and TTL-exact cache for sub-millisecond warm `wiki://` VFS recursive
/// retrieval (`O(dirs_expanded)` per query on unchanged stores instead of rebuilding the tree).
#[derive(Debug, Clone, Default)]
pub struct VfsIndex {
    cached_revision: u64,
    cached_agent: Option<String>,
    /// Maximum `expires_at <= built_at` across active nodes at build time.
    last_expired_cutoff: Option<Timestamp>,
    /// Minimum `expires_at > built_at` across active nodes at build time.
    next_expiration: Option<Timestamp>,
    tree: Option<VfsTree>,
}

impl VfsIndex {
    /// Creates an empty VFS index cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cached_revision: u64::MAX,
            cached_agent: None,
            last_expired_cutoff: None,
            next_expiration: None,
            tree: None,
        }
    }

    /// Invalidates any cached VFS tree.
    pub fn invalidate(&mut self) {
        self.tree = None;
        self.cached_revision = u64::MAX;
    }

    fn is_valid(&self, store: &HypergraphStore, norm_agent: Option<&str>, now: Timestamp) -> bool {
        self.tree.is_some()
            && self.cached_revision == store.revision()
            && self.cached_agent.as_deref() == norm_agent
            && self.last_expired_cutoff.is_none_or(|cut| now >= cut)
            && self.next_expiration.is_none_or(|exp| now < exp)
    }

    fn ensure_synced(&mut self, store: &HypergraphStore, agent_id: Option<&str>, now: Timestamp) {
        let norm_agent = agent_id.map(|a| a.trim().to_ascii_lowercase());
        if self.is_valid(store, norm_agent.as_deref(), now) {
            return;
        }
        let mut last_expired: Option<Timestamp> = None;
        let mut next_exp: Option<Timestamp> = None;
        for n in store.nodes() {
            if n.status == NodeStatus::Active
                && let Some(exp) = n.expires_at
            {
                if exp <= now {
                    last_expired = Some(last_expired.map_or(exp, |cur| cur.max(exp)));
                } else {
                    next_exp = Some(next_exp.map_or(exp, |cur| cur.min(exp)));
                }
            }
        }
        self.tree = Some(VfsTree::build(store, "wiki://", agent_id, now, true));
        self.cached_revision = store.revision();
        self.cached_agent = norm_agent;
        self.last_expired_cutoff = last_expired;
        self.next_expiration = next_exp;
    }

    /// Runs priority-queue Directory Recursive Retrieval reusing the revision-cached `VfsTree`.
    #[must_use]
    pub fn search(
        &mut self,
        store: &HypergraphStore,
        query: &str,
        scope_uri: &str,
        cfg: &VfsSearchConfig,
    ) -> VfsSearchResult {
        self.ensure_synced(store, cfg.agent_id.as_deref(), cfg.now);
        let Some(ref tree) = self.tree else {
            return vfs_recursive_search(store, query, scope_uri, cfg);
        };
        run_recursive_search(tree, store, query, scope_uri, cfg)
    }
}

/// Cap on distinctive high-IDF hashed terms bubbled per virtual directory signature.
const DIR_SIGNATURE_CAP: usize = 96;

impl VfsTree {
    fn build(
        store: &HypergraphStore,
        scope_uri: &str,
        agent_id: Option<&str>,
        now: Timestamp,
        build_signatures: bool,
    ) -> Self {
        let norm_scope = normalize_vfs_uri(scope_uri);
        let mut tree = Self {
            dirs: BTreeMap::new(),
            leaves: Vec::new(),
            leaf_by_uri: BTreeMap::new(),
            leaf_by_node: BTreeMap::new(),
        };
        tree.ensure_dir("wiki://");

        // 1. Mount readable Core Memory Blocks only when within scope.
        if uri_overlaps_scope("wiki://blocks", &norm_scope) {
            for block in store.core_blocks().values() {
                if !block.can_read(agent_id) {
                    continue;
                }
                let uri = block_vfs_uri(&block.label);
                if uri_is_within(&uri, &norm_scope) {
                    tree.insert_block_leaf(&uri, block);
                }
            }
        }

        // 2. Mount active, non-expired, ACL-authorized hypergraph nodes within scope (zero body cloning!).
        for node in store.nodes() {
            if node.status != NodeStatus::Active {
                continue;
            }
            if node.is_expired_at(now) {
                continue;
            }
            if !node.access.can_read(agent_id) {
                continue;
            }
            let uri = node_vfs_uri(node);
            if uri_is_within(&uri, &norm_scope) {
                tree.insert_node_leaf(&uri, node);
            }
        }

        // 3. Zero-allocation hashed-token corpus IDF pass for discriminative directory bubbling.
        let mut leaf_hashes: Vec<Vec<u64>> = Vec::new();
        let mut hash_idf: HashMap<u64, f64> = HashMap::new();
        if build_signatures && !tree.leaves.is_empty() {
            let n_docs = tree.leaves.len() as f64;
            let mut df: HashMap<u64, usize> = HashMap::with_capacity(tree.leaves.len().min(4096));
            leaf_hashes.reserve(tree.leaves.len());
            let mut scratch_hashes: Vec<u64> = Vec::with_capacity(32);
            for leaf in &tree.leaves {
                scratch_hashes.clear();
                for_each_token(leaf.title(store), |tok| {
                    scratch_hashes.push(hash_token(tok));
                });
                let l1_opt = leaf.l1_ref(store);
                if let Some(l1) = l1_opt {
                    for_each_token(l1, |tok| {
                        scratch_hashes.push(hash_token(tok));
                    });
                }
                let l2 = leaf.l2(store);
                if !l2.is_empty() && l1_opt != Some(l2) {
                    let preview = &l2[..l2.floor_char_boundary(512)];
                    for_each_token(preview, |tok| {
                        scratch_hashes.push(hash_token(tok));
                    });
                }
                scratch_hashes.sort_unstable();
                scratch_hashes.dedup();
                for &h in &scratch_hashes {
                    *df.entry(h).or_insert(0) += 1;
                }
                leaf_hashes.push(scratch_hashes.clone());
            }
            hash_idf.reserve(df.len());
            for (h, count) in df {
                let idf = ((n_docs + 1.0) / (count as f64 + 0.5)).ln() + 0.1;
                hash_idf.insert(h, idf);
            }
        }

        // 4. Synthesize bottom-up `.abstract` (L0) and discriminative hashed IDF directory signatures!
        let mut dir_uris: Vec<String> = tree.dirs.keys().cloned().collect();
        dir_uris.sort_by(|a, b| uri_depth(b).cmp(&uri_depth(a)).then_with(|| a.cmp(b)));

        let mut merged_sig: HashMap<u64, f64> = HashMap::with_capacity(128);
        for dir_uri in dir_uris {
            let (child_dirs, leaf_indices): (Vec<String>, Vec<usize>) =
                tree.dirs.get(&dir_uri).map_or_else(Default::default, |d| {
                    (d.child_dirs.iter().cloned().collect(), d.leaves.clone())
                });

            let mut total_desc = leaf_indices.len();
            let mut sample_titles = Vec::new();
            merged_sig.clear();
            let mut dir_bloom = [0_u64; 32];

            for cdir in &child_dirs {
                if let Some(cd) = tree.dirs.get(cdir) {
                    total_desc += cd.total_leaf_descendants;
                    if sample_titles.len() < 6 {
                        sample_titles.push(uri_basename(cdir).to_string());
                    }
                    if build_signatures {
                        for (dst, &src) in dir_bloom.iter_mut().zip(cd.term_bloom.iter()) {
                            *dst |= src;
                        }
                        for &(h, weight) in &cd.signature_hashes {
                            let entry = merged_sig.entry(h).or_insert(0.0);
                            if weight > *entry {
                                *entry = weight;
                            }
                        }
                    }
                }
            }

            for &li in &leaf_indices {
                let leaf = &tree.leaves[li];
                if sample_titles.len() < 6 {
                    sample_titles.push(leaf.title(store).to_string());
                }
                if build_signatures && let Some(hashes) = leaf_hashes.get(li) {
                    for &h in hashes {
                        bloom_insert(&mut dir_bloom, h);
                        let w = hash_idf.get(&h).copied().unwrap_or(1.0);
                        let entry = merged_sig.entry(h).or_insert(0.0);
                        if w > *entry {
                            *entry = w;
                        }
                    }
                }
            }

            if build_signatures {
                for_each_token(uri_basename(&dir_uri), |tok| {
                    let h = hash_token(tok);
                    bloom_insert(&mut dir_bloom, h);
                    let w = hash_idf.get(&h).copied().unwrap_or(2.5).max(2.0);
                    let entry = merged_sig.entry(h).or_insert(0.0);
                    if w > *entry {
                        *entry = w;
                    }
                });
            }

            let bloom_fill = if build_signatures {
                f64::from(dir_bloom.iter().map(|w| w.count_ones()).sum::<u32>()) / 2048.0
            } else {
                0.0
            };

            let mut signature_hashes: Vec<(u64, f64)> = merged_sig.drain().collect();
            if signature_hashes.len() > DIR_SIGNATURE_CAP {
                signature_hashes.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                signature_hashes.truncate(DIR_SIGNATURE_CAP);
            }
            signature_hashes.sort_unstable_by_key(|&(h, _)| h);

            let abstract_l0 = format!(
                "{} ({total_desc} items): {}",
                uri_basename(&dir_uri),
                sample_titles.join(", ")
            );
            let abstract_l0: String = abstract_l0.chars().take(260).collect();

            if let Some(d) = tree.dirs.get_mut(&dir_uri) {
                d.total_leaf_descendants = total_desc;
                d.abstract_l0 = abstract_l0;
                d.signature_hashes = signature_hashes;
                d.term_bloom = dir_bloom;
                d.bloom_fill = bloom_fill;
            }
        }

        tree
    }

    fn render_dir_overview_l1(&self, store: &HypergraphStore, dir_uri: &str) -> String {
        let Some(dir) = self.dirs.get(dir_uri) else {
            return String::new();
        };
        let mut overview = format!("# Directory Overview: `{dir_uri}`\n");
        if !dir.child_dirs.is_empty() {
            overview.push_str("\n## Subdirectories\n");
            for cdir in &dir.child_dirs {
                if let Some(cd) = self.dirs.get(cdir) {
                    let _ = writeln!(
                        overview,
                        "- `{cdir}/` ({} items) — {}",
                        cd.total_leaf_descendants, cd.abstract_l0
                    );
                }
            }
        }
        if !dir.leaves.is_empty() {
            overview.push_str("\n## Items\n");
            for &li in dir.leaves.iter().take(24) {
                let leaf = &self.leaves[li];
                let _ = writeln!(overview, "- `{}` — {}", leaf.uri, leaf.l1(store));
            }
        }
        overview
    }

    fn ensure_dir(&mut self, uri: &str) {
        let norm = normalize_vfs_uri(uri);
        if self.dirs.contains_key(&norm) {
            return;
        }
        self.dirs.insert(
            norm.clone(),
            VfsDir {
                uri: norm.clone(),
                ..VfsDir::default()
            },
        );
        if let Some(parent) = parent_uri(&norm) {
            self.ensure_dir(&parent);
            if let Some(pd) = self.dirs.get_mut(&parent) {
                pd.child_dirs.insert(norm);
            }
        }
    }

    fn insert_node_leaf(&mut self, uri: &str, node: &Node) {
        let parent = parent_uri(uri).unwrap_or_else(|| "wiki://".to_string());
        self.ensure_dir(&parent);
        let idx = self.leaves.len();
        self.leaves.push(VfsLeaf {
            uri: uri.to_string(),
            name: uri_basename(uri).to_string(),
            kind: VfsEntryKind::Node,
            node_id: Some(node.id),
            block_label: None,
        });
        self.leaf_by_uri.insert(uri.to_string(), idx);
        self.leaf_by_node.insert(node.id, idx);
        if let Some(d) = self.dirs.get_mut(&parent) {
            d.leaves.push(idx);
        }
    }

    fn insert_block_leaf(&mut self, uri: &str, block: &CoreMemoryBlock) {
        let parent = parent_uri(uri).unwrap_or_else(|| "wiki://blocks".to_string());
        self.ensure_dir(&parent);
        let idx = self.leaves.len();
        self.leaves.push(VfsLeaf {
            uri: uri.to_string(),
            name: uri_basename(uri).to_string(),
            kind: VfsEntryKind::Block,
            node_id: None,
            block_label: Some(block.label.clone()),
        });
        self.leaf_by_uri.insert(uri.to_string(), idx);
        if let Some(d) = self.dirs.get_mut(&parent) {
            d.leaves.push(idx);
        }
    }
}

/// Lists immediate children (subdirectories + leaves) under a `wiki://` directory URI.
pub fn vfs_ls(
    store: &HypergraphStore,
    uri: &str,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Result<Vec<VfsEntry>> {
    let norm = normalize_vfs_uri(uri);
    let tree = VfsTree::build(store, &norm, agent_id, now, false);
    if let Some(dir) = tree.dirs.get(&norm) {
        let mut entries = Vec::new();
        for cdir_uri in &dir.child_dirs {
            if let Some(cd) = tree.dirs.get(cdir_uri) {
                entries.push(VfsEntry {
                    uri: cd.uri.clone(),
                    name: uri_basename(&cd.uri).to_string(),
                    kind: VfsEntryKind::Directory,
                    node_id: None,
                    abstract_l0: cd.abstract_l0.clone(),
                    child_count: cd.total_leaf_descendants,
                });
            }
        }
        for &li in &dir.leaves {
            let leaf = &tree.leaves[li];
            entries.push(VfsEntry {
                uri: leaf.uri.clone(),
                name: leaf.name.clone(),
                kind: leaf.kind,
                node_id: leaf.node_id,
                abstract_l0: leaf.l0(store),
                child_count: 0,
            });
        }
        return Ok(entries);
    }
    if let Some(&li) = tree.leaf_by_uri.get(&norm) {
        let leaf = &tree.leaves[li];
        return Ok(vec![VfsEntry {
            uri: leaf.uri.clone(),
            name: leaf.name.clone(),
            kind: leaf.kind,
            node_id: leaf.node_id,
            abstract_l0: leaf.l0(store),
            child_count: 0,
        }]);
    }
    Err(WikiError::InvalidInput(format!(
        "VFS URI not found or access denied: '{norm}'"
    )))
}

/// Renders an indented directory tree under `uri` up to `max_depth`.
pub fn vfs_tree(
    store: &HypergraphStore,
    uri: &str,
    max_depth: usize,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Result<String> {
    let norm = normalize_vfs_uri(uri);
    let tree = VfsTree::build(store, &norm, agent_id, now, false);
    if !tree.dirs.contains_key(&norm) {
        return Err(WikiError::InvalidInput(format!(
            "VFS directory not found: '{norm}'"
        )));
    }
    let mut out = String::new();
    render_tree_recursive(&tree, &norm, 0, max_depth, &mut out);
    Ok(out)
}

fn render_tree_recursive(
    tree: &VfsTree,
    dir_uri: &str,
    depth: usize,
    max_depth: usize,
    out: &mut String,
) {
    let Some(dir) = tree.dirs.get(dir_uri) else {
        return;
    };
    let indent = "  ".repeat(depth);
    let _ = writeln!(
        out,
        "{indent}{}/ ({} items) — {}",
        if depth == 0 {
            dir_uri
        } else {
            uri_basename(dir_uri)
        },
        dir.total_leaf_descendants,
        dir.abstract_l0
    );
    if depth >= max_depth {
        return;
    }
    for cdir in &dir.child_dirs {
        render_tree_recursive(tree, cdir, depth + 1, max_depth, out);
    }
    for &li in dir.leaves.iter().take(12) {
        let leaf = &tree.leaves[li];
        let _ = writeln!(out, "{}  - {} ({})", indent, leaf.name, leaf.kind.as_str());
    }
    if dir.leaves.len() > 12 {
        let _ = writeln!(out, "{indent}  ... (+{} more)", dir.leaves.len() - 12);
    }
}

/// Reads a `wiki://` URI at progressive disclosure tier `L0` (`.abstract`), `L1` (`.overview`),
/// or `L2` (full detail).
pub fn vfs_cat(
    store: &HypergraphStore,
    uri: &str,
    tier: ResolutionTier,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Result<String> {
    let norm = normalize_vfs_uri(uri);
    let tree = VfsTree::build(store, &norm, agent_id, now, false);
    if let Some(&li) = tree.leaf_by_uri.get(&norm) {
        let leaf = &tree.leaves[li];
        return Ok(match tier {
            ResolutionTier::L0 => leaf.l0(store),
            ResolutionTier::L1 => leaf.l1(store),
            ResolutionTier::L2 => leaf.l2(store).to_string(),
        });
    }
    if let Some(dir) = tree.dirs.get(&norm) {
        return Ok(match tier {
            ResolutionTier::L0 => dir.abstract_l0.clone(),
            ResolutionTier::L1 | ResolutionTier::L2 => tree.render_dir_overview_l1(store, &norm),
        });
    }
    Err(WikiError::InvalidInput(format!(
        "VFS URI not found or access denied: '{norm}'"
    )))
}

/// Performs case-insensitive scoped substring grep under `scope_uri`.
#[must_use]
pub fn vfs_grep(
    store: &HypergraphStore,
    scope_uri: &str,
    pattern: &str,
    agent_id: Option<&str>,
    now: Timestamp,
) -> Vec<VfsGrepHit> {
    let norm_scope = normalize_vfs_uri(scope_uri);
    let needle = pattern.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return Vec::new();
    }
    let tree = VfsTree::build(store, &norm_scope, agent_id, now, false);
    let mut hits = Vec::new();
    for leaf in &tree.leaves {
        let title = leaf.title(store);
        let l1 = leaf.l1(store);
        let l2 = leaf.l2(store);
        let hay = format!("{title}\n{l1}\n{l2}");
        if let Some(line) = hay
            .lines()
            .find(|l| l.to_ascii_lowercase().contains(&needle))
        {
            hits.push(VfsGrepHit {
                uri: leaf.uri.clone(),
                node_id: leaf.node_id,
                title: title.to_string(),
                snippet: line.chars().take(180).collect(),
            });
        }
    }
    hits
}

#[derive(Debug, Clone)]
struct QueueDir {
    uri: String,
    depth: usize,
    score: f64,
}

impl PartialEq for QueueDir {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.uri == other.uri
    }
}
impl Eq for QueueDir {}
impl PartialOrd for QueueDir {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueueDir {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.uri.cmp(&self.uri))
    }
}

/// Runs `OpenViking`-inspired **Priority-Queue Directory Recursive Retrieval** with score
/// propagation, top-down subtree pruning, optional 1-hop hypergraph bridging, and an
/// auditable [`RetrievalTrajectory`].
#[must_use]
pub fn vfs_recursive_search(
    store: &HypergraphStore,
    query: &str,
    scope_uri: &str,
    cfg: &VfsSearchConfig,
) -> VfsSearchResult {
    let norm_scope = normalize_vfs_uri(scope_uri);
    let tree = VfsTree::build(store, &norm_scope, cfg.agent_id.as_deref(), cfg.now, true);
    run_recursive_search(&tree, store, query, &norm_scope, cfg)
}

fn run_recursive_search(
    tree: &VfsTree,
    store: &HypergraphStore,
    query: &str,
    scope_uri: &str,
    cfg: &VfsSearchConfig,
) -> VfsSearchResult {
    let norm_scope = normalize_vfs_uri(scope_uri);

    let effective_query = if store.ontology().is_empty() {
        query.to_string()
    } else {
        let exp = store.ontology().expand_query_terms(query);
        if exp.is_empty() {
            query.to_string()
        } else {
            format!("{query} {}", exp.join(" "))
        }
    };
    let mut q_hashes: Vec<u64> = Vec::new();
    let mut q_prefixes: Vec<[u8; 3]> = Vec::new();
    for_each_token(&effective_query, |tok| {
        q_hashes.push(hash_token(tok));
        let b = tok.as_bytes();
        if b.len() >= 3 {
            let p = [b[0], b[1], b[2]];
            if !q_prefixes.contains(&p) {
                q_prefixes.push(p);
            }
        }
    });
    q_hashes.sort_unstable();
    q_hashes.dedup();
    let q_trigrams = char_trigram_weights(&effective_query);

    let scoped_dirs: usize = tree
        .dirs
        .keys()
        .filter(|u| uri_is_within(u, &norm_scope))
        .count();
    let mut trajectory = RetrievalTrajectory {
        scope_uri: norm_scope.clone(),
        total_dirs: scoped_dirs,
        ..RetrievalTrajectory::default()
    };

    if !tree.dirs.contains_key(&norm_scope) {
        return VfsSearchResult {
            hits: Vec::new(),
            trajectory,
        };
    }

    let mut heap = BinaryHeap::new();
    let root_score = tree.dirs.get(&norm_scope).map_or(0.5, |d| {
        score_dir_signature(&q_hashes, &d.signature_hashes).max(0.25)
    });
    heap.push(QueueDir {
        uri: norm_scope,
        depth: 0,
        score: root_score,
    });

    let mut visited = BTreeSet::new();
    let mut hit_map: BTreeMap<usize, (f64, bool)> = BTreeMap::new();
    let mut bridged_external: BTreeMap<NodeId, f64> = BTreeMap::new();
    let decay = cfg.parent_decay.clamp(0.0, 0.85);

    while let Some(cur) = heap.pop() {
        if !visited.insert(cur.uri.clone()) {
            continue;
        }
        let Some(dir) = tree.dirs.get(&cur.uri) else {
            continue;
        };
        trajectory.dirs_expanded += 1;

        // 1. Score direct leaves inside this expanded directory (zero-alloc hash/prefix gate before trigrams).
        for &li in &dir.leaves {
            let leaf = &tree.leaves[li];
            let local = score_leaf_fast(store, &q_hashes, &q_prefixes, &q_trigrams, leaf);
            if local > 0.02 {
                let propagated = (1.0 - decay) * local + decay * cur.score;
                let entry = hit_map.entry(li).or_insert((0.0, false));
                if propagated > entry.0 {
                    entry.0 = propagated;
                }
            }
        }

        // 2. Score child directories via O(|Q| log K) hashed IDF signature + L0 abstract!
        let mut expanded_children = Vec::new();
        let mut pruned_children = Vec::new();

        if cur.depth < cfg.max_depth && !dir.child_dirs.is_empty() {
            let mut scored_kids: Vec<(String, f64, usize)> = dir
                .child_dirs
                .iter()
                .filter_map(|cu| {
                    let cd = tree.dirs.get(cu)?;
                    let sig_score = score_dir_signature(&q_hashes, &cd.signature_hashes);
                    let bloom_score = score_dir_bloom(&q_hashes, &cd.term_bloom, cd.bloom_fill);
                    let abs_score = score_tokens_only(&q_hashes, &cd.abstract_l0);
                    let local = sig_score
                        .max(0.90 * bloom_score)
                        .max(0.75 * abs_score)
                        .clamp(0.0, 1.0);
                    let prop = (1.0 - decay) * local + decay * cur.score;
                    Some((cu.clone(), prop, cd.total_leaf_descendants))
                })
                .collect();
            scored_kids.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let top_kid_score = scored_kids.first().map_or(0.0, |k| k.1);
            let prune_floor = (top_kid_score * 0.42).max(0.06);

            for (idx, (kid_uri, kid_score, desc_leaves)) in scored_kids.into_iter().enumerate() {
                let keep = idx < cfg.beam_width.max(1)
                    && (idx == 0
                        || kid_score >= prune_floor
                        || (cur.depth == 0 && kid_score > 0.12));
                if keep {
                    expanded_children.push(kid_uri.clone());
                    heap.push(QueueDir {
                        uri: kid_uri,
                        depth: cur.depth + 1,
                        score: kid_score,
                    });
                } else {
                    pruned_children.push(kid_uri);
                    trajectory.dirs_pruned += 1;
                    trajectory.leaves_pruned += desc_leaves;
                }
            }
        }

        trajectory.steps.push(TrajectoryStep {
            depth: cur.depth,
            dir_uri: cur.uri,
            score: cur.score,
            expanded_children,
            pruned_children,
            leaves_scored: dir.leaves.len(),
        });
    }

    // 3. Optional 1-hop Hypergraph Cross-Tree Bridge from winning leaves (works even across scopes!).
    if cfg.bridge_hyperedges && !hit_map.is_empty() {
        let mut seed_leaves: Vec<(usize, f64)> =
            hit_map.iter().map(|(&li, &(sc, _))| (li, sc)).collect();
        seed_leaves.sort_by(|a, b| b.1.total_cmp(&a.1));
        seed_leaves.truncate(3);

        for (li, seed_score) in seed_leaves {
            let Some(seed_nid) = tree.leaves[li].node_id else {
                continue;
            };
            for &eid in store.incident_edges(seed_nid) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                if !matches!(
                    edge.kind,
                    EdgeKind::CodeCalls
                        | EdgeKind::CodeImports
                        | EdgeKind::WikiLink
                        | EdgeKind::SkillAppliesTo
                        | EdgeKind::SkillRequires
                        | EdgeKind::Supports
                        | EdgeKind::FactRelation
                ) {
                    continue;
                }
                for p in &edge.participants {
                    if p.node == seed_nid {
                        continue;
                    }
                    if let Some(&neighbor_li) = tree.leaf_by_node.get(&p.node) {
                        if let std::collections::btree_map::Entry::Vacant(e) =
                            hit_map.entry(neighbor_li)
                        {
                            e.insert((seed_score * 0.62, true));
                            trajectory.hypergraph_bridges_added += 1;
                        }
                    } else if let Some(n) = store.node(p.node)
                        && n.status == NodeStatus::Active
                        && !n.is_expired_at(cfg.now)
                        && n.access.can_read(cfg.agent_id.as_deref())
                        && !bridged_external.contains_key(&p.node)
                    {
                        bridged_external.insert(p.node, seed_score * 0.62);
                        trajectory.hypergraph_bridges_added += 1;
                    }
                }
            }
        }
    }

    let mut hits: Vec<VfsSearchHit> = hit_map
        .into_iter()
        .map(|(li, (score, via_bridge))| {
            let leaf = &tree.leaves[li];
            VfsSearchHit {
                uri: leaf.uri.clone(),
                node_id: leaf.node_id,
                title: leaf.title(store).to_string(),
                score,
                via_hypergraph_bridge: via_bridge,
                digest: leaf.l1(store),
            }
        })
        .collect();
    for (nid, score) in bridged_external {
        if let Some(n) = store.node(nid) {
            hits.push(VfsSearchHit {
                uri: node_vfs_uri(n),
                node_id: Some(nid),
                title: n.title.clone(),
                score,
                via_hypergraph_bridge: true,
                digest: n.content.digest.clone(),
            });
        }
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.uri.cmp(&b.uri)));
    hits.truncate(cfg.top_k.max(1));

    VfsSearchResult { hits, trajectory }
}

fn score_dir_signature(q_hashes: &[u64], sig: &[(u64, f64)]) -> f64 {
    if q_hashes.is_empty() || sig.is_empty() {
        return 0.0;
    }
    let mut matched_idf = 0.0_f64;
    let mut exact_hits = 0_usize;
    for &qh in q_hashes {
        if let Ok(idx) = sig.binary_search_by_key(&qh, |&(h, _)| h) {
            matched_idf += sig[idx].1;
            exact_hits += 1;
        }
    }
    if exact_hits == 0 {
        return 0.0;
    }
    let cov = exact_hits as f64 / q_hashes.len() as f64;
    let idf_norm = (matched_idf / (q_hashes.len() as f64 * 4.5)).clamp(0.0, 1.0);
    (0.55 * cov + 0.45 * idf_norm).clamp(0.0, 1.0)
}

#[inline]
fn bloom_bits(h: u64) -> [usize; 3] {
    [
        (h & 2047) as usize,
        ((h >> 11) & 2047) as usize,
        ((h >> 22) & 2047) as usize,
    ]
}

#[inline]
fn bloom_insert(bloom: &mut [u64; 32], h: u64) {
    for bit in bloom_bits(h) {
        bloom[bit >> 6] |= 1_u64 << (bit & 63);
    }
}

#[inline]
fn bloom_contains(bloom: &[u64; 32], h: u64) -> bool {
    for bit in bloom_bits(h) {
        if (bloom[bit >> 6] & (1_u64 << (bit & 63))) == 0 {
            return false;
        }
    }
    true
}

/// Bayesian chance-corrected excess recall over a 2048-bit ($k=3$) descendant Bloom filter.
fn score_dir_bloom(q_hashes: &[u64], bloom: &[u64; 32], fill: f64) -> f64 {
    if q_hashes.is_empty() || fill <= 0.0 || fill >= 0.995 {
        return 0.0;
    }
    let hits = q_hashes
        .iter()
        .filter(|&&h| bloom_contains(bloom, h))
        .count();
    if hits == 0 {
        return 0.0;
    }
    let raw = hits as f64 / q_hashes.len() as f64;
    let fp = fill * fill * fill;
    let denom = (1.0 - fp).max(0.05);
    ((raw - fp) / denom).clamp(0.0, 1.0)
}

fn score_tokens_only(q_hashes: &[u64], text: &str) -> f64 {
    if q_hashes.is_empty() || text.trim().is_empty() {
        return 0.0;
    }
    let mut matched = Vec::new();
    for_each_token(text, |tok| {
        let h = hash_token(tok);
        if q_hashes.binary_search(&h).is_ok() && !matched.contains(&h) {
            matched.push(h);
        }
    });
    matched.len() as f64 / q_hashes.len() as f64
}

fn score_leaf_fast(
    store: &HypergraphStore,
    q_hashes: &[u64],
    q_prefixes: &[[u8; 3]],
    q_trigrams: &BTreeMap<u32, f64>,
    leaf: &VfsLeaf,
) -> f64 {
    if q_hashes.is_empty() {
        return 0.0;
    }
    let title = leaf.title(store);
    let l1_borrowed = leaf.l1_ref(store);
    let l2 = leaf.l2(store);
    let mut matched: Vec<u64> = Vec::new();
    let mut prefix_hit = false;
    let mut check = |tok: &str| {
        let h = hash_token(tok);
        if q_hashes.binary_search(&h).is_ok() && !matched.contains(&h) {
            matched.push(h);
        }
        if !prefix_hit {
            let b = tok.as_bytes();
            if b.len() >= 3 && q_prefixes.contains(&[b[0], b[1], b[2]]) {
                prefix_hit = true;
            }
        }
    };
    for_each_token(title, &mut check);
    if let Some(l1) = l1_borrowed {
        for_each_token(l1, &mut check);
    }
    for_each_token(l2, &mut check);

    let overlap = matched.len();
    let coverage = overlap as f64 / q_hashes.len() as f64;
    if overlap == 0 && !prefix_hit {
        return 0.0;
    }
    let combined = match l1_borrowed {
        Some(l1) => format!("{title} {l1} {l2}"),
        None => format!("{title} {l2}"),
    };
    let d_trigrams = char_trigram_weights(&combined);
    let tri_sim = sparse_cosine(q_trigrams, &d_trigrams);
    (0.68 * coverage + 0.32 * tri_sim).clamp(0.0, 1.0)
}

fn hash_token(tok: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in tok.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn uri_overlaps_scope(prefix: &str, scope: &str) -> bool {
    scope == "wiki://" || uri_is_within(prefix, scope) || uri_is_within(scope, prefix)
}

fn primary_domain_tag(node: &Node, fallback: &str) -> String {
    node.tags
        .iter()
        .find(|t| !matches!(t.as_str(), "code" | "auto" | "global"))
        .map_or_else(|| fallback.to_string(), |t| slugify(t))
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 36 {
            break;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "item".to_string()
    } else {
        trimmed.to_string()
    }
}

fn parent_uri(uri: &str) -> Option<String> {
    let norm = normalize_vfs_uri(uri);
    if norm == "wiki://" {
        return None;
    }
    let body = norm.strip_prefix("wiki://")?;
    match body.rsplit_once('/') {
        Some((parent, _)) if !parent.is_empty() => Some(format!("wiki://{parent}")),
        _ => Some("wiki://".to_string()),
    }
}

fn uri_basename(uri: &str) -> &str {
    if uri == "wiki://" {
        return "wiki://";
    }
    uri.strip_prefix("wiki://")
        .unwrap_or(uri)
        .rsplit('/')
        .next()
        .unwrap_or(uri)
}

fn uri_depth(uri: &str) -> usize {
    let norm = normalize_vfs_uri(uri);
    if norm == "wiki://" {
        return 0;
    }
    norm.strip_prefix("wiki://")
        .map_or(0, |b| b.split('/').count())
}

fn uri_is_within(candidate: &str, scope: &str) -> bool {
    if scope == "wiki://" {
        return true;
    }
    candidate == scope
        || candidate
            .strip_prefix(scope)
            .is_some_and(|rest| rest.starts_with('/'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentWiki;
    use crate::model::{CoreMemoryBlock, NodeDraft, SourceTrust};

    #[test]
    fn vfs_mounts_tree_cats_tiers_and_runs_recursive_search_with_trajectory() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp(100);
        wiki.store.upsert_block(
            CoreMemoryBlock::new(
                "persona",
                "Agent identity",
                "Systems Rust engineer.",
                500,
                now,
            )
            .expect("blk"),
        );
        let _ = wiki.retain(
            NodeDraft::new(
                NodeKind::Entity,
                "settle_invoice",
                "Handles idempotent billing settlement with retry keys.",
                now,
            )
            .with_source_loc("src/payments/billing.rs:14")
            .with_trust(SourceTrust::VerifiedTest, 0.95),
        );
        for i in 0..4 {
            let _ = wiki.retain(
                NodeDraft::new(
                    NodeKind::Entity,
                    format!("render_widget_{i}"),
                    "Draws UI canvas button theme colors.",
                    now,
                )
                .with_source_loc(format!("src/ui/widget_{i}.rs:10"))
                .with_trust(SourceTrust::AgentObserved, 0.85),
            );
        }

        let root_ls = vfs_ls(&wiki.store, "wiki://", None, now).expect("ls root");
        assert!(root_ls.iter().any(|e| e.name == "blocks"));
        assert!(root_ls.iter().any(|e| e.name == "code"));

        let block_l2 = vfs_cat(
            &wiki.store,
            "wiki://blocks/persona",
            ResolutionTier::L2,
            None,
            now,
        )
        .expect("cat block");
        assert_eq!(block_l2, "Systems Rust engineer.");

        let res = vfs_recursive_search(
            &wiki.store,
            "idempotent billing settlement",
            "wiki://code",
            &VfsSearchConfig {
                beam_width: 1,
                now,
                ..VfsSearchConfig::default()
            },
        );
        assert_eq!(
            res.hits.first().map(|h| h.title.as_str()),
            Some("settle_invoice")
        );
        assert!(
            res.trajectory.dirs_pruned >= 1,
            "expected unrelated UI subtree to be pruned"
        );
    }
}
