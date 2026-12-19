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
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::model::{
    CoreMemoryBlock, EdgeKind, Node, NodeId, NodeKind, NodeStatus, ResolutionTier, Timestamp,
};
use crate::retrieval::tokenizer::{char_trigram_weights, sparse_cosine, tokenize};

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

struct VfsLeaf {
    uri: String,
    name: String,
    kind: VfsEntryKind,
    node_id: Option<NodeId>,
    title: String,
    l0: String,
    l1: String,
    l2: String,
}

#[derive(Default)]
struct VfsDir {
    uri: String,
    child_dirs: BTreeSet<String>,
    leaves: Vec<usize>,
    abstract_l0: String,
    overview_l1: String,
    total_leaf_descendants: usize,
}

struct VfsTree {
    dirs: BTreeMap<String, VfsDir>,
    leaves: Vec<VfsLeaf>,
    leaf_by_uri: BTreeMap<String, usize>,
    leaf_by_node: BTreeMap<NodeId, usize>,
}

impl VfsTree {
    fn build(store: &HypergraphStore, agent_id: Option<&str>, now: Timestamp) -> Self {
        let mut tree = Self {
            dirs: BTreeMap::new(),
            leaves: Vec::new(),
            leaf_by_uri: BTreeMap::new(),
            leaf_by_node: BTreeMap::new(),
        };
        tree.ensure_dir("wiki://");

        // 1. Mount readable Core Memory Blocks under `wiki://blocks/`.
        for block in store.core_blocks().values() {
            if !block.can_read(agent_id) {
                continue;
            }
            let uri = block_vfs_uri(&block.label);
            tree.insert_block_leaf(&uri, block);
        }

        // 2. Mount active, non-expired, ACL-authorized hypergraph nodes.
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
            tree.insert_node_leaf(&uri, node);
        }

        // 3. Synthesize bottom-up `.abstract` (L0) and `.overview` (L1) sidecars for every directory!
        let mut dir_uris: Vec<String> = tree.dirs.keys().cloned().collect();
        dir_uris.sort_by(|a, b| uri_depth(b).cmp(&uri_depth(a)).then_with(|| a.cmp(b)));

        for dir_uri in dir_uris {
            let (child_dirs, leaf_indices): (Vec<String>, Vec<usize>) =
                tree.dirs.get(&dir_uri).map_or_else(Default::default, |d| {
                    (d.child_dirs.iter().cloned().collect(), d.leaves.clone())
                });

            let mut total_desc = leaf_indices.len();
            let mut sample_titles = Vec::new();
            let mut overview = format!("# Directory Overview: `{dir_uri}`\n");

            if !child_dirs.is_empty() {
                overview.push_str("\n## Subdirectories\n");
                for cdir in &child_dirs {
                    if let Some(cd) = tree.dirs.get(cdir) {
                        total_desc += cd.total_leaf_descendants;
                        let seg = uri_basename(cdir);
                        sample_titles.push(seg.to_string());
                        let _ = writeln!(
                            overview,
                            "- `{cdir}/` ({} items) — {}",
                            cd.total_leaf_descendants, cd.abstract_l0
                        );
                    }
                }
            }

            if !leaf_indices.is_empty() {
                overview.push_str("\n## Items\n");
                for &li in leaf_indices.iter().take(24) {
                    let leaf = &tree.leaves[li];
                    if sample_titles.len() < 8 {
                        sample_titles.push(leaf.title.clone());
                    }
                    let _ = writeln!(overview, "- `{}` — {}", leaf.uri, leaf.l1);
                }
            }

            let abstract_l0 = format!(
                "{} ({total_desc} items): {}",
                uri_basename(&dir_uri),
                sample_titles
                    .into_iter()
                    .take(6)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let abstract_l0: String = abstract_l0.chars().take(260).collect();

            if let Some(d) = tree.dirs.get_mut(&dir_uri) {
                d.total_leaf_descendants = total_desc;
                d.abstract_l0 = abstract_l0;
                d.overview_l1 = overview;
            }
        }

        tree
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
            title: node.title.clone(),
            l0: node.content.handle.clone(),
            l1: node.content.digest.clone(),
            l2: node.content.full.clone(),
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
        let l0 = format!(
            "[block] {} (v{}, pinned={}, {}/{} chars)",
            block.label,
            block.version,
            block.pinned,
            block.chars_used(),
            block.limit_chars
        );
        let l1 = if block.description.is_empty() {
            block.value.chars().take(180).collect()
        } else {
            format!(
                "{}: {}",
                block.description,
                block.value.chars().take(160).collect::<String>()
            )
        };
        self.leaves.push(VfsLeaf {
            uri: uri.to_string(),
            name: uri_basename(uri).to_string(),
            kind: VfsEntryKind::Block,
            node_id: None,
            title: block.label.clone(),
            l0,
            l1,
            l2: block.value.clone(),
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
    let tree = VfsTree::build(store, agent_id, now);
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
                abstract_l0: leaf.l0.clone(),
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
            abstract_l0: leaf.l0.clone(),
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
    let tree = VfsTree::build(store, agent_id, now);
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
    let tree = VfsTree::build(store, agent_id, now);
    if let Some(&li) = tree.leaf_by_uri.get(&norm) {
        let leaf = &tree.leaves[li];
        return Ok(match tier {
            ResolutionTier::L0 => leaf.l0.clone(),
            ResolutionTier::L1 => leaf.l1.clone(),
            ResolutionTier::L2 => leaf.l2.clone(),
        });
    }
    if let Some(dir) = tree.dirs.get(&norm) {
        return Ok(match tier {
            ResolutionTier::L0 => dir.abstract_l0.clone(),
            ResolutionTier::L1 | ResolutionTier::L2 => dir.overview_l1.clone(),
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
    let tree = VfsTree::build(store, agent_id, now);
    let mut hits = Vec::new();
    for leaf in &tree.leaves {
        if !uri_is_within(&leaf.uri, &norm_scope) {
            continue;
        }
        let hay = format!("{}\n{}\n{}", leaf.title, leaf.l1, leaf.l2);
        if let Some(line) = hay
            .lines()
            .find(|l| l.to_ascii_lowercase().contains(&needle))
        {
            hits.push(VfsGrepHit {
                uri: leaf.uri.clone(),
                node_id: leaf.node_id,
                title: leaf.title.clone(),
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
    let tree = VfsTree::build(store, cfg.agent_id.as_deref(), cfg.now);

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
    let q_tokens: BTreeSet<String> = tokenize(&effective_query).into_iter().collect();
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
        score_text_match(&q_tokens, &q_trigrams, &d.abstract_l0).max(0.25)
    });
    heap.push(QueueDir {
        uri: norm_scope,
        depth: 0,
        score: root_score,
    });

    let mut visited = BTreeSet::new();
    let mut hit_map: BTreeMap<usize, (f64, bool)> = BTreeMap::new();
    let decay = cfg.parent_decay.clamp(0.0, 0.85);

    while let Some(cur) = heap.pop() {
        if !visited.insert(cur.uri.clone()) {
            continue;
        }
        let Some(dir) = tree.dirs.get(&cur.uri) else {
            continue;
        };
        trajectory.dirs_expanded += 1;

        // 1. Score direct leaves inside this expanded directory.
        for &li in &dir.leaves {
            let leaf = &tree.leaves[li];
            let local = score_text_match(
                &q_tokens,
                &q_trigrams,
                &format!("{} {} {}", leaf.title, leaf.l1, leaf.l2),
            );
            if local > 0.02 {
                let propagated = (1.0 - decay) * local + decay * cur.score;
                let entry = hit_map.entry(li).or_insert((0.0, false));
                if propagated > entry.0 {
                    entry.0 = propagated;
                }
            }
        }

        // 2. Score child directories via L0 `.abstract` + L1 `.overview`, expand top `beam_width`, prune rest!
        let mut expanded_children = Vec::new();
        let mut pruned_children = Vec::new();

        if cur.depth < cfg.max_depth && !dir.child_dirs.is_empty() {
            let mut scored_kids: Vec<(String, f64, usize)> = dir
                .child_dirs
                .iter()
                .filter_map(|cu| {
                    let cd = tree.dirs.get(cu)?;
                    let local_l0 = score_text_match(&q_tokens, &q_trigrams, &cd.abstract_l0);
                    let local_l1 = score_text_match(&q_tokens, &q_trigrams, &cd.overview_l1);
                    let local = (0.45 * local_l0 + 0.55 * local_l1).clamp(0.0, 1.0);
                    let prop = (1.0 - decay) * local + decay * cur.score;
                    Some((cu.clone(), prop, cd.total_leaf_descendants))
                })
                .collect();
            scored_kids.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let top_kid_score = scored_kids.first().map_or(0.0, |k| k.1);
            let prune_floor = (top_kid_score * 0.38).max(0.06);

            for (idx, (kid_uri, kid_score, desc_leaves)) in scored_kids.into_iter().enumerate() {
                let keep = idx < cfg.beam_width.max(1)
                    && (idx == 0 || kid_score >= prune_floor || cur.depth == 0);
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

    // 3. Optional 1-hop Hypergraph Cross-Tree Bridge from winning leaves!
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
                    if let Some(&neighbor_li) = tree.leaf_by_node.get(&p.node)
                        && !hit_map.contains_key(&neighbor_li)
                    {
                        hit_map.insert(neighbor_li, (seed_score * 0.62, true));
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
                title: leaf.title.clone(),
                score,
                via_hypergraph_bridge: via_bridge,
                digest: leaf.l1.clone(),
            }
        })
        .collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.uri.cmp(&b.uri)));
    hits.truncate(cfg.top_k.max(1));

    VfsSearchResult { hits, trajectory }
}

fn score_text_match(
    q_tokens: &BTreeSet<String>,
    q_trigrams: &BTreeMap<u32, f64>,
    text: &str,
) -> f64 {
    if q_tokens.is_empty() || text.trim().is_empty() {
        return 0.0;
    }
    let d_tokens: BTreeSet<String> = tokenize(text).into_iter().collect();
    let overlap = q_tokens.intersection(&d_tokens).count();
    let coverage = overlap as f64 / q_tokens.len() as f64;
    let d_trigrams = char_trigram_weights(text);
    let tri_sim = sparse_cosine(q_trigrams, &d_trigrams);
    (0.68 * coverage + 0.32 * tri_sim).clamp(0.0, 1.0)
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
    candidate == scope || candidate.starts_with(&format!("{scope}/"))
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
