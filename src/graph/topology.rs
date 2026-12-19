//! Deterministic Tarjan Strongly Connected Components (SCC), Kahn Topological Layering,
//! Bottom-Up Module Tree Decomposition, and Reverse-Dependency Blast-Radius Impact Analysis
//! (inspired by `FSoft-AI4Code/CodeWiki` and `sopaco/deepwiki-rs` / Litho).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use crate::graph::HypergraphStore;
use crate::model::{EdgeKind, NodeId, NodeKind, NodeStatus, ParticipantRole};

/// Default branch complexity threshold above which a code module is flagged as high-complexity.
pub const DEFAULT_COMPLEXITY_THRESHOLD: u32 = 45;

/// Architectural layer derived purely from topological in-degree / out-degree on `CodeImports`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CodeLayer {
    /// Zero incoming imports: top-level CLI, API, facade, or binary entry point.
    EntryPoint,
    /// Both incoming and outgoing dependencies: core orchestration & domain subsystem.
    Orchestrator,
    /// Zero outgoing imports (with incoming callers): foundational primitive / data model.
    LeafPrimitive,
    /// Isolated module with neither incoming nor outgoing internal code imports.
    Standalone,
}

impl CodeLayer {
    /// Human-readable layer badge.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EntryPoint => "entry_point",
            Self::Orchestrator => "orchestrator",
            Self::LeafPrimitive => "leaf_primitive",
            Self::Standalone => "standalone",
        }
    }
}

/// Structural centrality, complexity, and layer metrics for one indexed code module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleMetrics {
    /// Module entity node ID.
    pub node_id: NodeId,
    /// Canonical title (e.g. `"Module retrieval::packer"`).
    pub title: String,
    /// Top-level feature subsystem (e.g. `"retrieval"`, `"graph"`, `"model"`, `"root"`).
    pub subsystem: String,
    /// Number of internal modules importing this module (fan-in).
    pub fan_in: usize,
    /// Number of internal modules imported by this module (fan-out).
    pub fan_out: usize,
    /// Derived C4/topological layer.
    pub layer: CodeLayer,
    /// Bottom-up topological level (`0` = leaf primitives, higher = entry points).
    pub bottom_up_depth: usize,
    /// Branch complexity proxy.
    pub complexity: u32,
}

/// Holistic topological architecture analysis produced by [`analyze_topology`].
#[derive(Debug, Clone, Default)]
pub struct ArchitectureTopology {
    /// Per-module metrics sorted deterministically by `(layer, -fan_in, title)`.
    pub modules: Vec<ModuleMetrics>,
    /// Zero-in-degree system entry points (`CodeWiki` topological entry points).
    pub entry_points: Vec<NodeId>,
    /// Zero-out-degree foundational primitive modules.
    pub leaf_primitives: Vec<NodeId>,
    /// Circular dependency cycles discovered via Tarjan SCC (`len >= 2` per cycle).
    pub dependency_cycles: Vec<Vec<NodeId>>,
    /// Bottom-up synthesis order (foundational leaves → orchestrators → entry points).
    pub bottom_up_order: Vec<NodeId>,
    /// Feature-oriented subsystem module tree (`subsystem_name -> Vec<NodeId>`).
    pub subsystems: BTreeMap<String, Vec<NodeId>>,
    /// Modules exceeding complexity threshold (`(node_id, complexity)`).
    pub high_complexity_modules: Vec<(NodeId, u32)>,
}

/// Categorized reverse-dependency blast radius produced by [`analyze_impact`].
#[derive(Debug, Clone, Default)]
pub struct ImpactReport {
    /// Query targets supplied by user or Git diff.
    pub targets: Vec<String>,
    /// Resolved seed nodes directly matching the targets (modules + defined symbols).
    pub seed_nodes: Vec<NodeId>,
    /// Impacted downstream code modules with minimum hop distance (`>= 1`).
    pub impacted_modules: Vec<(NodeId, usize)>,
    /// Impacted downstream symbols (`CodeCalls` / `CodeExtends`) with hop distance.
    pub impacted_symbols: Vec<(NodeId, usize)>,
    /// Impacted `WikiPage` / `Fact` syntheses grounded via `Evidence` or `WikiLink`.
    pub impacted_wiki_pages: Vec<(NodeId, usize)>,
    /// Impacted `Skill` / `Workflow` procedures linked via `SkillAppliesTo` or `SkillRequires`.
    pub impacted_skills: Vec<(NodeId, usize)>,
}

impl ImpactReport {
    /// Total distinct downstream impacted artifacts across code, docs, and skills.
    #[must_use]
    pub fn total_impacted(&self) -> usize {
        self.impacted_modules.len()
            + self.impacted_symbols.len()
            + self.impacted_wiki_pages.len()
            + self.impacted_skills.len()
    }

    /// Renders a structured Markdown blast-radius report.
    #[must_use]
    pub fn to_markdown(&self, store: &HypergraphStore) -> String {
        let mut out = format!(
            "# AgentWiki Blast-Radius Impact Report\n\n\
             - **Targets:** {}\n\
             - **Resolved Seeds:** {} | **Total Downstream Impacted:** {} (modules={}, symbols={}, wiki/facts={}, skills/workflows={})\n",
            if self.targets.is_empty() {
                "(none)".to_string()
            } else {
                self.targets.join(", ")
            },
            self.seed_nodes.len(),
            self.total_impacted(),
            self.impacted_modules.len(),
            self.impacted_symbols.len(),
            self.impacted_wiki_pages.len(),
            self.impacted_skills.len(),
        );

        render_impact_section(
            &mut out,
            "Impacted Skills & Workflows (Review / Re-verify)",
            &self.impacted_skills,
            store,
        );
        render_impact_section(
            &mut out,
            "Impacted Wiki Pages & Facts (Stale Risk)",
            &self.impacted_wiki_pages,
            store,
        );
        render_impact_section(
            &mut out,
            "Impacted Code Modules (Reverse Dependents)",
            &self.impacted_modules,
            store,
        );
        render_impact_section(
            &mut out,
            "Impacted Callers & Subtypes (Symbols)",
            &self.impacted_symbols,
            store,
        );
        out
    }
}

fn render_impact_section(
    out: &mut String,
    heading: &str,
    items: &[(NodeId, usize)],
    store: &HypergraphStore,
) {
    if items.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n## {heading}\n");
    for &(nid, dist) in items.iter().take(40) {
        if let Some(node) = store.node(nid) {
            let loc = node
                .source_loc
                .as_deref()
                .map_or(String::new(), |l| format!(" (`{l}`)"));
            let _ = writeln!(out, "- [hop {dist}] `{nid}` **{}**{loc}", node.title);
        }
    }
}

/// Runs Tarjan SCC + Kahn topological layering + subsystem decomposition over all active code modules.
#[must_use]
pub fn analyze_topology(
    store: &HypergraphStore,
    complexity_threshold: u32,
) -> ArchitectureTopology {
    let mut mod_ids: Vec<NodeId> = store
        .nodes()
        .filter(|n| is_code_module(n.kind, &n.title, &n.tags) && n.status == NodeStatus::Active)
        .map(|n| n.id)
        .collect();
    mod_ids.sort();

    if mod_ids.is_empty() {
        return ArchitectureTopology::default();
    }

    let mod_set: BTreeSet<NodeId> = mod_ids.iter().copied().collect();
    // Directed dependency graph: `importer -> imported` (outgoing edges point to dependencies).
    let mut deps: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    let mut rev_deps: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    for &m in &mod_ids {
        deps.insert(m, BTreeSet::new());
        rev_deps.insert(m, BTreeSet::new());
    }

    // Use compile-time module imports (`CodeImports`) for clean DAG layering & Tarjan SCC cycles
    // (symbol-level `CodeCalls`/`CodeExtends` are traversed separately during blast-radius impact).
    for edge in store.edges() {
        if edge.kind == EdgeKind::CodeImports {
            let src = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Subject)
                .map(|p| p.node);
            let dst = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Object)
                .map(|p| p.node);
            if let (Some(u), Some(v)) = (src, dst)
                && u != v
                && mod_set.contains(&u)
                && mod_set.contains(&v)
            {
                deps.entry(u).or_default().insert(v);
                rev_deps.entry(v).or_default().insert(u);
            }
        }
    }

    // 1. Tarjan's Strongly Connected Components (SCC) algorithm (deterministic BTree order).
    let sccs = tarjan_scc(&mod_ids, &deps);
    let mut node_to_scc: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut dependency_cycles = Vec::new();
    for (idx, comp) in sccs.iter().enumerate() {
        for &nid in comp {
            node_to_scc.insert(nid, idx);
        }
        if comp.len() >= 2 {
            let mut sorted = comp.clone();
            sorted.sort();
            dependency_cycles.push(sorted);
        }
    }
    dependency_cycles.sort();

    // 2. Kahn's Topological Sort on the SCC condensation DAG (bottom-up: leaves first!).
    let num_sccs = sccs.len();
    let mut scc_out_deg = vec![0_usize; num_sccs];
    let mut scc_rev_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_sccs];
    for (&u, targets) in &deps {
        let su = node_to_scc[&u];
        for &v in targets {
            let sv = node_to_scc[&v];
            if su != sv && scc_rev_adj[sv].insert(su) {
                scc_out_deg[su] += 1;
            }
        }
    }

    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut scc_depth = vec![0_usize; num_sccs];
    for (s, &deg) in scc_out_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(s);
        }
    }

    let mut bottom_up_order = Vec::with_capacity(mod_ids.len());
    while let Some(s) = queue.pop_front() {
        let mut members = sccs[s].clone();
        members.sort();
        bottom_up_order.extend(members);
        let d = scc_depth[s];
        for &caller_scc in &scc_rev_adj[s] {
            scc_depth[caller_scc] = scc_depth[caller_scc].max(d + 1);
            scc_out_deg[caller_scc] = scc_out_deg[caller_scc].saturating_sub(1);
            if scc_out_deg[caller_scc] == 0 {
                queue.push_back(caller_scc);
            }
        }
    }
    // Safety fallback if any node remained unvisited (impossible on a DAG condensation).
    for &m in &mod_ids {
        if !bottom_up_order.contains(&m) {
            bottom_up_order.push(m);
        }
    }

    // 3. Assemble per-module metrics, layers, entry points, leaves, subsystems, and complexity alerts.
    let mut modules = Vec::with_capacity(mod_ids.len());
    let mut entry_points = Vec::new();
    let mut leaf_primitives = Vec::new();
    let mut subsystems: BTreeMap<String, Vec<NodeId>> = BTreeMap::new();
    let mut high_complexity_modules = Vec::new();

    for &nid in &mod_ids {
        let Some(node) = store.node(nid) else {
            continue;
        };
        let fan_in = rev_deps.get(&nid).map_or(0, BTreeSet::len);
        let fan_out = deps.get(&nid).map_or(0, BTreeSet::len);
        let layer = match (fan_in, fan_out) {
            (0, f) if f > 0 => {
                entry_points.push(nid);
                CodeLayer::EntryPoint
            }
            (f, 0) if f > 0 => {
                leaf_primitives.push(nid);
                CodeLayer::LeafPrimitive
            }
            (0, 0) => CodeLayer::Standalone,
            _ => CodeLayer::Orchestrator,
        };
        let subsystem = extract_subsystem(&node.title);
        subsystems.entry(subsystem.clone()).or_default().push(nid);
        if node.complexity >= complexity_threshold {
            high_complexity_modules.push((nid, node.complexity));
        }

        modules.push(ModuleMetrics {
            node_id: nid,
            title: node.title.clone(),
            subsystem,
            fan_in,
            fan_out,
            layer,
            bottom_up_depth: scc_depth[node_to_scc[&nid]],
            complexity: node.complexity,
        });
    }

    modules.sort_by(|a, b| {
        a.layer
            .cmp(&b.layer)
            .then_with(|| b.fan_in.cmp(&a.fan_in))
            .then_with(|| a.title.cmp(&b.title))
    });
    high_complexity_modules.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    ArchitectureTopology {
        modules,
        entry_points,
        leaf_primitives,
        dependency_cycles,
        bottom_up_order,
        subsystems,
        high_complexity_modules,
    }
}

/// Computes the transitive reverse-dependency blast radius for modified files, modules, or symbols.
#[must_use]
pub fn analyze_impact(
    store: &HypergraphStore,
    targets: &[String],
    max_hops: usize,
) -> ImpactReport {
    let mut seeds: BTreeSet<NodeId> = BTreeSet::new();

    for raw in targets {
        let needle = raw.trim().to_ascii_lowercase();
        if needle.is_empty() {
            continue;
        }
        // Support direct NodeId targeting (`n42`).
        if let Some(num_str) = needle.strip_prefix('n')
            && let Ok(num) = num_str.parse::<u64>()
            && store.node(NodeId(num)).is_some()
        {
            seeds.insert(NodeId(num));
            continue;
        }
        let stem = Path::new(&needle)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&needle);

        for node in store.nodes() {
            if node.status != NodeStatus::Active {
                continue;
            }
            let title_l = node.title.to_ascii_lowercase();
            let loc_l = node
                .source_loc
                .as_deref()
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let loc_file = loc_l.split(':').next().unwrap_or("");

            if title_l == needle
                || title_l == format!("module {needle}")
                || loc_file == needle
                || (!loc_file.is_empty() && loc_file.ends_with(&needle))
                || (needle.contains('.') && loc_file.ends_with(&format!("/{needle}")))
                || (title_l == stem && !stem.is_empty())
            {
                seeds.insert(node.id);
            }
        }
    }

    // Expand seeds to include `CodeDefines` symbols belonging to modified modules so symbol-level
    // `CodeCalls` / `CodeExtends` blast radius fires automatically when a file is edited!
    let initial_seeds: Vec<NodeId> = seeds.iter().copied().collect();
    for sid in initial_seeds {
        for &eid in store.incident_edges(sid) {
            if let Some(edge) = store.edge(eid)
                && edge.kind == EdgeKind::CodeDefines
                && edge
                    .participants
                    .iter()
                    .any(|p| p.node == sid && p.role == ParticipantRole::Subject)
            {
                for p in &edge.participants {
                    if p.role == ParticipantRole::Object
                        && store
                            .node(p.node)
                            .is_some_and(|n| n.status == NodeStatus::Active)
                    {
                        seeds.insert(p.node);
                    }
                }
            }
        }
    }

    // Reverse-dependency BFS over `CodeImports`, `CodeCalls`, `CodeExtends`, `SchemaReferences`,
    // `Evidence`, `SkillAppliesTo`, `SkillRequires`, and `WikiLink`.
    let mut visited: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut queue: VecDeque<(NodeId, usize)> = VecDeque::new();
    for &s in &seeds {
        visited.insert(s, 0);
        queue.push_back((s, 0));
    }

    while let Some((cur, dist)) = queue.pop_front() {
        if dist >= max_hops {
            continue;
        }
        for &eid in store.incident_edges(cur) {
            let Some(edge) = store.edge(eid) else {
                continue;
            };
            let next_nodes = reverse_dependents_along_edge(edge.kind, &edge.participants, cur);
            for next in next_nodes {
                if visited.contains_key(&next) {
                    continue;
                }
                let Some(n) = store.node(next) else {
                    continue;
                };
                if n.status != NodeStatus::Active || n.kind == NodeKind::Episode {
                    continue;
                }
                visited.insert(next, dist + 1);
                queue.push_back((next, dist + 1));
            }
        }
    }

    let mut impacted_modules = Vec::new();
    let mut impacted_symbols = Vec::new();
    let mut impacted_wiki_pages = Vec::new();
    let mut impacted_skills = Vec::new();

    for (nid, dist) in visited {
        if dist == 0 {
            continue;
        }
        let Some(node) = store.node(nid) else {
            continue;
        };
        match node.kind {
            NodeKind::Skill | NodeKind::Workflow => impacted_skills.push((nid, dist)),
            NodeKind::WikiPage | NodeKind::Fact => impacted_wiki_pages.push((nid, dist)),
            NodeKind::Entity if is_code_module(node.kind, &node.title, &node.tags) => {
                impacted_modules.push((nid, dist));
            }
            NodeKind::Entity => impacted_symbols.push((nid, dist)),
            NodeKind::RawSource | NodeKind::Episode => {}
        }
    }

    impacted_modules.sort_by_key(|&(id, d)| (d, id));
    impacted_symbols.sort_by_key(|&(id, d)| (d, id));
    impacted_wiki_pages.sort_by_key(|&(id, d)| (d, id));
    impacted_skills.sort_by_key(|&(id, d)| (d, id));

    ImpactReport {
        targets: targets.to_vec(),
        seed_nodes: seeds.into_iter().collect(),
        impacted_modules,
        impacted_symbols,
        impacted_wiki_pages,
        impacted_skills,
    }
}

/// Inspects `git status --porcelain` in `repo_root` to collect modified/untracked relative file paths.
#[must_use]
pub fn git_changed_files(repo_root: impl AsRef<Path>) -> Vec<String> {
    let Ok(out) = Command::new("git")
        .arg("-C")
        .arg(repo_root.as_ref())
        .args(["status", "--porcelain"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut files = Vec::new();
    for line in text.lines() {
        if line.len() > 3 {
            let path = line[3..].trim();
            let path = path.rsplit(" -> ").next().unwrap_or(path).trim();
            if !path.is_empty() && !files.iter().any(|f| f == path) {
                files.push(path.to_string());
            }
        }
    }
    files
}

fn reverse_dependents_along_edge(
    kind: EdgeKind,
    parts: &[crate::model::Participant],
    cur: NodeId,
) -> Vec<NodeId> {
    let mut out = Vec::new();
    let has_role = |r: ParticipantRole| parts.iter().any(|p| p.node == cur && p.role == r);

    match kind {
        // Code dependency & symbol ownership: `Subject` depends on / owns `Object`.
        EdgeKind::CodeImports
        | EdgeKind::CodeCalls
        | EdgeKind::CodeExtends
        | EdgeKind::SchemaReferences
        | EdgeKind::WikiLink
        | EdgeKind::CodeDefines
            if has_role(ParticipantRole::Object) =>
        {
            for p in parts {
                if p.role == ParticipantRole::Subject && p.node != cur {
                    out.push(p.node);
                }
            }
        }
        // Evidence: `Subject` (WikiPage/Fact) is grounded in `Source`, so changing `Source` impacts `Subject`!
        EdgeKind::Evidence if has_role(ParticipantRole::Source) => {
            for p in parts {
                if p.role == ParticipantRole::Subject && p.node != cur {
                    out.push(p.node);
                }
            }
        }
        // SkillAppliesTo / SkillRequires: changing `Context` or `Precondition` impacts `Procedure`!
        EdgeKind::SkillAppliesTo | EdgeKind::SkillRequires
            if has_role(ParticipantRole::Context) || has_role(ParticipantRole::Precondition) =>
        {
            for p in parts {
                if p.role == ParticipantRole::Procedure && p.node != cur {
                    out.push(p.node);
                }
            }
        }
        _ => {}
    }
    out
}

fn is_code_module(kind: NodeKind, title: &str, tags: &[String]) -> bool {
    kind == NodeKind::Entity && title.starts_with("Module ") && tags.iter().any(|t| t == "code")
}

fn extract_subsystem(title: &str) -> String {
    let raw = title.strip_prefix("Module ").unwrap_or(title).trim();
    if let Some((head, _)) = raw.split_once("::") {
        head.to_string()
    } else if let Some((head, _)) = raw.split_once('/') {
        head.to_string()
    } else {
        "root".to_string()
    }
}

struct TarjanState<'a> {
    adj: &'a BTreeMap<NodeId, BTreeSet<NodeId>>,
    index: usize,
    indices: BTreeMap<NodeId, usize>,
    lowlink: BTreeMap<NodeId, usize>,
    on_stack: BTreeSet<NodeId>,
    stack: Vec<NodeId>,
    sccs: Vec<Vec<NodeId>>,
}

fn tarjan_scc(nodes: &[NodeId], adj: &BTreeMap<NodeId, BTreeSet<NodeId>>) -> Vec<Vec<NodeId>> {
    let mut state = TarjanState {
        adj,
        index: 0,
        indices: BTreeMap::new(),
        lowlink: BTreeMap::new(),
        on_stack: BTreeSet::new(),
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for &v in nodes {
        if !state.indices.contains_key(&v) {
            strong_connect(v, &mut state);
        }
    }
    state.sccs
}

fn strong_connect(v: NodeId, st: &mut TarjanState<'_>) {
    st.indices.insert(v, st.index);
    st.lowlink.insert(v, st.index);
    st.index += 1;
    st.stack.push(v);
    st.on_stack.insert(v);

    if let Some(neighbors) = st.adj.get(&v) {
        let neigh: Vec<NodeId> = neighbors.iter().copied().collect();
        for w in neigh {
            if !st.indices.contains_key(&w) {
                strong_connect(w, st);
                let lw = st.lowlink[&w];
                let lv = st.lowlink[&v];
                st.lowlink.insert(v, lv.min(lw));
            } else if st.on_stack.contains(&w) {
                let iw = st.indices[&w];
                let lv = st.lowlink[&v];
                st.lowlink.insert(v, lv.min(iw));
            }
        }
    }

    if st.lowlink[&v] == st.indices[&v] {
        let mut comp = Vec::new();
        while let Some(w) = st.stack.pop() {
            st.on_stack.remove(&w);
            comp.push(w);
            if w == v {
                break;
            }
        }
        st.sccs.push(comp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeDraft, Opinion, Participant, Timestamp};

    #[test]
    fn tarjan_detects_entry_points_leaves_cycles_and_blast_radius() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(10);

        let entry = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "Module cli::main", "CLI", now)
                .with_tags(["rust", "code"])
                .with_source_loc("src/cli/main.rs:1"),
        );
        let mid_a = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "Module core::alpha", "Alpha", now)
                .with_tags(["rust", "code"])
                .with_source_loc("src/core/alpha.rs:1")
                .with_complexity(52),
        );
        let mid_b = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "Module core::beta", "Beta", now)
                .with_tags(["rust", "code"])
                .with_source_loc("src/core/beta.rs:1"),
        );
        let leaf = store.insert_raw_node(
            NodeDraft::new(NodeKind::Entity, "Module model::types", "Types", now)
                .with_tags(["rust", "code"])
                .with_source_loc("src/model/types.rs:1"),
        );
        let skill = store.insert_raw_node(NodeDraft::new(
            NodeKind::Skill,
            "Migrate Types Skill",
            "Migration guide",
            now,
        ));

        let mut add =
            |kind: EdgeKind, a: NodeId, ra: ParticipantRole, b: NodeId, rb: ParticipantRole| {
                let _ = store.add_hyperedge(
                    kind,
                    "e",
                    vec![Participant::new(a, ra), Participant::new(b, rb)],
                    1.0,
                    Opinion::default(),
                    BiTemporal::at(now),
                );
            };
        add(
            EdgeKind::CodeImports,
            entry,
            ParticipantRole::Subject,
            mid_a,
            ParticipantRole::Object,
        );
        add(
            EdgeKind::CodeImports,
            mid_a,
            ParticipantRole::Subject,
            mid_b,
            ParticipantRole::Object,
        );
        add(
            EdgeKind::CodeImports,
            mid_b,
            ParticipantRole::Subject,
            mid_a,
            ParticipantRole::Object,
        );
        add(
            EdgeKind::CodeImports,
            mid_b,
            ParticipantRole::Subject,
            leaf,
            ParticipantRole::Object,
        );
        add(
            EdgeKind::SkillAppliesTo,
            leaf,
            ParticipantRole::Context,
            skill,
            ParticipantRole::Procedure,
        );

        let topo = analyze_topology(&store, DEFAULT_COMPLEXITY_THRESHOLD);
        assert_eq!(topo.entry_points, vec![entry]);
        assert_eq!(topo.leaf_primitives, vec![leaf]);
        assert_eq!(topo.dependency_cycles.len(), 1);
        assert_eq!(topo.dependency_cycles[0].len(), 2);
        assert_eq!(topo.high_complexity_modules, vec![(mid_a, 52)]);
        // Bottom-up order places `leaf` BEFORE `entry`.
        let pos_leaf = topo
            .bottom_up_order
            .iter()
            .position(|&id| id == leaf)
            .expect("leaf");
        let pos_entry = topo
            .bottom_up_order
            .iter()
            .position(|&id| id == entry)
            .expect("entry");
        assert!(pos_leaf < pos_entry);

        // Blast radius of changing `src/model/types.rs` must hit mid_b, mid_a, entry AND skill!
        let impact = analyze_impact(&store, &["src/model/types.rs".to_string()], 5);
        assert!(impact.impacted_modules.iter().any(|&(id, _)| id == entry));
        assert!(impact.impacted_skills.iter().any(|&(id, _)| id == skill));
    }
}
