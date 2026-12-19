//! Auto-Compiled C4 + Bottom-Up Hierarchical Codebase Wiki Generator
//! (`DeepWiki-Open` + `deepwiki-rs` / Litho C4 + `CodeWiki` Bottom-Up Module Tree + Karpathy `llm-wiki`).
//!
//! Compiles the bi-temporal hypergraph into a structured, importance-ranked architectural atlas:
//! - `1_OVERVIEW.md` (Project summary, tech stack, entry points, C4 diagram)
//! - `2_ARCHITECTURE.md` (Topological layers, Tarjan SCC cycle audit, C4 subgraph diagram)
//! - `3_WORKFLOWS_AND_FLOWS.md` (Cross-module `sequenceDiagram` + procedural workflow diagrams)
//! - `4_MODULES/<subsystem>.md` (Bottom-up hierarchical subsystem synthesis pages)
//! - `5_BOUNDARIES.md` (CLI / HTTP / MCP / Env external interfaces with `file:line`)
//! - `6_DATABASE.md` (SQL schema catalog + deterministic Mermaid `erDiagram`, when schemas exist)
//! - Plus `INDEX.md`, `log.md`, `GRAPH.md`, `LINT_REPORT.md`, `wiki/*.md`, `skills/*/SKILL.md`, `workflows/*.md`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::evolve::{DriftConfig, LintConfig, detect_doc_code_drift, run_structural_lint};
use crate::graph::{DEFAULT_COMPLEXITY_THRESHOLD, HypergraphStore, analyze_topology};
use crate::io::mermaid::{
    render_architecture_mermaid, render_c4_architecture_mermaid, render_er_mermaid,
    render_sequence_mermaid, render_subgraph_mermaid, render_workflow_mermaid,
};
use crate::io::skill_packager::render_llms_txt_pair;
use crate::model::{NodeId, NodeKind, NodeStatus, ResolutionTier, Timestamp};

/// Output detail mode matching `DeepWiki-Open`'s Concise vs. Comprehensive wiki views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WikiVerbosity {
    /// Compact `L1` digests optimized for rapid scanning and tight agent token budgets.
    Concise,
    /// Full `L2` bodies, grounded `file:line` symbol citations, and embedded Mermaid diagrams.
    Comprehensive,
}

/// Summary returned by [`compile_wiki_tree`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompileWikiReport {
    /// Total Markdown pages emitted (`wiki/`, `skills/`, `workflows/`, `raw/`, `4_MODULES/`).
    pub pages_written: usize,
    /// Number of files actually written/patched on disk (incremental diff skipping unchanged files!).
    pub pages_updated: usize,
    /// Number of byte-identical files skipped on disk during incremental `--update`.
    pub pages_unchanged: usize,
    /// Number of top-level C4 architectural atlas documents generated (`1_OVERVIEW.md`..`7_OPERATIONS_AND_CI.md`).
    pub c4_docs_written: usize,
    /// Number of bottom-up subsystem synthesis pages generated under `4_MODULES/`.
    pub subsystems_synthesized: usize,
    /// Number of embedded Mermaid diagrams generated.
    pub diagrams_generated: usize,
    /// Structural lint health score percentage (`0..=100`).
    pub lint_health_pct: u8,
}

/// Compiles `store` into an Obsidian/`DeepWiki-Open`/Litho-C4/`CodeWiki` wiki directory at `out_dir`.
pub fn compile_wiki_tree(
    store: &mut HypergraphStore,
    out_dir: impl AsRef<Path>,
    verbosity: WikiVerbosity,
    now: Timestamp,
) -> Result<CompileWikiReport> {
    let root = out_dir.as_ref();
    fs::create_dir_all(root.join("raw"))?;
    fs::create_dir_all(root.join("wiki"))?;
    fs::create_dir_all(root.join("skills"))?;
    fs::create_dir_all(root.join("workflows"))?;
    fs::create_dir_all(root.join("4_MODULES"))?;

    // Compute simple structural centrality (degree + kind priority) for DeepWiki-style importance tiers.
    let mut degrees: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut max_deg = 1_usize;
    for node in store.nodes() {
        let d = store.incident_edges(node.id).len();
        degrees.insert(node.id, d);
        if d > max_deg {
            max_deg = d;
        }
    }

    let mut cat_wiki = Vec::new();
    let mut cat_modules = Vec::new();
    let mut cat_skills = Vec::new();
    let mut cat_workflows = Vec::new();
    let mut cat_facts = Vec::new();
    let mut cat_raw = Vec::new();

    let mut pages_written = 0_usize;
    let mut pages_updated = 0_usize;
    let mut pages_unchanged = 0_usize;
    let mut diagrams_generated = 0_usize;
    let tier = match verbosity {
        WikiVerbosity::Concise => ResolutionTier::L1,
        WikiVerbosity::Comprehensive => ResolutionTier::L2,
    };

    for node in store.nodes() {
        if matches!(node.status, NodeStatus::Archived | NodeStatus::Superseded)
            || node.kind == NodeKind::Episode
        {
            continue;
        }
        let deg = degrees.get(&node.id).copied().unwrap_or(0);
        let importance = if deg * 3 >= max_deg * 2 || node.kind == NodeKind::Workflow {
            "high"
        } else if deg >= 2 || matches!(node.kind, NodeKind::WikiPage | NodeKind::Skill) {
            "medium"
        } else {
            "standard"
        };

        let slug = format!("{}_{}", node.id, slugify(&node.title));
        let body_text = node.content.text(tier);
        let loc_yaml = node.source_loc.as_deref().unwrap_or("none");

        let (rel_path, content) = match node.kind {
            NodeKind::RawSource => {
                let p = format!("raw/{slug}.md");
                cat_raw.push((
                    deg,
                    node.title.clone(),
                    p.clone(),
                    node.content.digest.clone(),
                    importance,
                ));
                (p, format!("# {}\n\n{}\n", node.title, node.content.full))
            }
            NodeKind::Skill => {
                let dir = root.join("skills").join(&slug);
                fs::create_dir_all(&dir)?;
                let p = format!("skills/{slug}/SKILL.md");
                let rel_score = node.bandit.posterior_mean(&[]);
                let prereqs = store.prerequisites_of(node.id);
                let pitfalls = store.pitfalls_of(node.id);
                let mut md = format!(
                    "---\nname: {}\nstatus: {}\nimportance: {}\ntags: [{}]\ntriggers: [{}]\nreliability: {:.3}\ntrials: {}\ninlinks: {}\nsource_loc: \"{}\"\n---\n\n# {}\n\n> {}\n\n{}\n",
                    slugify(&node.title),
                    node.status.as_str(),
                    importance,
                    node.tags.join(", "),
                    node.triggers.join(", "),
                    rel_score,
                    node.bandit.trials,
                    deg,
                    loc_yaml,
                    node.title,
                    node.content.digest,
                    body_text
                );
                if !prereqs.is_empty() {
                    md.push_str("\n## Prerequisites\n");
                    for pid in prereqs {
                        if let Some(pn) = store.node(pid) {
                            let _ = writeln!(md, "- [[{}]] (`{pid}`)", pn.title);
                        }
                    }
                }
                if !pitfalls.is_empty() {
                    md.push_str("\n## Known Pitfalls\n");
                    for pf in pitfalls {
                        if let Some(pfn) = store.node(pf) {
                            let _ = writeln!(md, "- WARNING: {} (`{pf}`)", pfn.content.digest);
                        }
                    }
                }
                cat_skills.push((
                    deg,
                    node.title.clone(),
                    p.clone(),
                    node.content.digest.clone(),
                    importance,
                ));
                (p, md)
            }
            NodeKind::Workflow => {
                let p = format!("workflows/{slug}.md");
                let diagram = render_workflow_mermaid(node);
                diagrams_generated += 1;
                let md = format!(
                    "---\nname: {}\nstatus: {}\nimportance: {}\ntags: [{}]\nsteps: [{}]\nreliability: {:.3}\n---\n\n# {}\n\n```mermaid\n{diagram}```\n\n{}\n",
                    slugify(&node.title),
                    node.status.as_str(),
                    importance,
                    node.tags.join(", "),
                    node.workflow_steps.join(", "),
                    node.bandit.posterior_mean(&[]),
                    node.title,
                    body_text
                );
                cat_workflows.push((
                    deg,
                    node.title.clone(),
                    p.clone(),
                    node.content.digest.clone(),
                    importance,
                ));
                (p, md)
            }
            NodeKind::WikiPage | NodeKind::Entity | NodeKind::Fact => {
                let p = format!("wiki/{slug}.md");
                let mut md = format!(
                    "---\nid: {}\nkind: {}\nstatus: {}\nimportance: {}\ntrust: {}\nbelief: {:.3}\nuncertainty: {:.3}\ninlinks: {}\ncommunity: {}\nsource_loc: \"{}\"\nvalid_from: {}\ntags: [{}]\n---\n\n# {}\n\n> {}\n\n{}\n",
                    node.id,
                    node.kind.as_str(),
                    node.status.as_str(),
                    importance,
                    node.source_trust.as_str(),
                    node.opinion.belief,
                    node.opinion.uncertainty,
                    deg,
                    node.community_id
                        .map_or_else(|| "none".to_string(), |c| c.to_string()),
                    loc_yaml,
                    node.temporal.valid_from.raw(),
                    node.tags.join(", "),
                    node.title,
                    node.content.digest,
                    body_text
                );

                // Embed a deterministic local Mermaid neighborhood diagram for key pages/modules!
                if verbosity == WikiVerbosity::Comprehensive && deg >= 2 {
                    let mut focus = vec![node.id];
                    for &eid in store.incident_edges(node.id).iter().take(6) {
                        if let Some(edge) = store.edge(eid) {
                            for part in &edge.participants {
                                if !focus.contains(&part.node) && focus.len() < 10 {
                                    focus.push(part.node);
                                }
                            }
                        }
                    }
                    let diagram = render_subgraph_mermaid(store, &focus, 16);
                    let _ = writeln!(md, "\n## Graph Neighborhood\n\n```mermaid\n{diagram}```");
                    diagrams_generated += 1;
                }

                match node.kind {
                    NodeKind::WikiPage => {
                        cat_wiki.push((
                            deg,
                            node.title.clone(),
                            p.clone(),
                            node.content.digest.clone(),
                            importance,
                        ));
                    }
                    NodeKind::Entity if node.title.starts_with("Module ") => {
                        cat_modules.push((
                            deg,
                            node.title.clone(),
                            p.clone(),
                            node.content.digest.clone(),
                            importance,
                        ));
                    }
                    NodeKind::Fact => {
                        cat_facts.push((
                            deg,
                            node.title.clone(),
                            p.clone(),
                            node.content.digest.clone(),
                            importance,
                        ));
                    }
                    _ => {}
                }
                (p, md)
            }
            NodeKind::Episode => continue,
        };

        write_if_changed(
            &root.join(&rel_path),
            &content,
            &mut pages_updated,
            &mut pages_unchanged,
        )?;
        pages_written += 1;
    }

    // Emit GRAPH.md (C4 layered + global Mermaid architecture map).
    let arch_mermaid = render_architecture_mermaid(store, 28);
    let c4_mermaid = render_c4_architecture_mermaid(store, 10);
    let seq_mermaid = render_sequence_mermaid(store, 16);
    diagrams_generated += 3;
    write_if_changed(
        &root.join("GRAPH.md"),
        &format!(
            "# AgentWiki Architecture Graph\n\n## C4 Layered Architecture\n\n```mermaid\n{c4_mermaid}```\n\n## Global Hypergraph Hub Map\n\n```mermaid\n{arch_mermaid}```\n"
        ),
        &mut pages_updated,
        &mut pages_unchanged,
    )?;

    // Emit LINT_REPORT.md (8-check structural & security health report).
    let lint_report = run_structural_lint(store, now, LintConfig::default());
    let lint_health_pct = (lint_report.health_score() * 100.0).round() as u8;
    write_if_changed(
        &root.join("LINT_REPORT.md"),
        &lint_report.to_markdown(store),
        &mut pages_updated,
        &mut pages_unchanged,
    )?;

    // Emit Litho C4 + CodeWiki Bottom-Up Hierarchical Atlas (`1_OVERVIEW.md`..`6_DATABASE.md` + `4_MODULES/`).
    let topo = analyze_topology(store, DEFAULT_COMPLEXITY_THRESHOLD);
    let mut c4_docs_written = 0_usize;
    let mut subsystems_synthesized = 0_usize;

    // 1_OVERVIEW.md
    let mut overview = format!(
        "# 1. Project Overview\n\n\
         - **Active Nodes:** {} | **Hyperedges:** {} | **Code Modules:** {} | **Subsystems:** {} | **Health:** {}%\n\
         - **Entry Points:** {} | **Leaf Primitives:** {} | **Dependency Cycles:** {}\n\n\
         ## Entry Points (Zero-In-Degree Topological Roots)\n",
        store.node_count(),
        store.edge_count(),
        topo.modules.len(),
        topo.subsystems.len(),
        lint_health_pct,
        topo.entry_points.len(),
        topo.leaf_primitives.len(),
        topo.dependency_cycles.len(),
    );
    if topo.entry_points.is_empty() {
        overview.push_str("- _(No source-code entry points indexed yet)_\n");
    } else {
        for &eid in &topo.entry_points {
            if let Some(n) = store.node(eid) {
                let loc = n
                    .source_loc
                    .as_deref()
                    .map_or(String::new(), |l| format!(" (`{l}`)"));
                let _ = writeln!(overview, "- **{}**{loc} — {}", n.title, n.content.digest);
            }
        }
    }
    let _ = writeln!(
        overview,
        "\n## System Context & C4 Layer Map\n\n```mermaid\n{c4_mermaid}```\n"
    );
    write_if_changed(
        &root.join("1_OVERVIEW.md"),
        &overview,
        &mut pages_updated,
        &mut pages_unchanged,
    )?;
    c4_docs_written += 1;

    // 2_ARCHITECTURE.md
    let mut arch_doc = format!(
        "# 2. Architecture Overview (C4 & Topological Layers)\n\n\
         ```mermaid\n{c4_mermaid}```\n\n\
         ## Module Dependency Layer Matrix\n\n\
         | Module | Subsystem | Layer | Fan-In | Fan-Out | Depth | Complexity |\n\
         |---|---|---|---:|---:|---:|---:|\n"
    );
    for m in &topo.modules {
        let _ = writeln!(
            arch_doc,
            "| {} | `{}` | `{}` | {} | {} | {} | {} |",
            m.title,
            m.subsystem,
            m.layer.as_str(),
            m.fan_in,
            m.fan_out,
            m.bottom_up_depth,
            m.complexity
        );
    }
    if !topo.design_patterns.is_empty() {
        arch_doc.push_str("\n## Detected Design Patterns (C3.1)\n\n");
        for dp in &topo.design_patterns {
            let _ = writeln!(
                arch_doc,
                "- **{}** — `{}` (conf {:.2}): {}",
                dp.pattern, dp.title, dp.confidence, dp.evidence
            );
        }
    }
    if !topo.dependency_cycles.is_empty() {
        arch_doc.push_str("\n## Circular Dependency Cycles (Tarjan SCC)\n");
        for cyc in &topo.dependency_cycles {
            let names: Vec<String> = cyc
                .iter()
                .filter_map(|&id| store.node(id).map(|n| n.title.clone()))
                .collect();
            let _ = writeln!(arch_doc, "- Cycle: {}", names.join(" <-> "));
        }
    }
    write_if_changed(
        &root.join("2_ARCHITECTURE.md"),
        &arch_doc,
        &mut pages_updated,
        &mut pages_unchanged,
    )?;
    c4_docs_written += 1;

    // 3_WORKFLOWS_AND_FLOWS.md
    let mut flows_doc = format!(
        "# 3. Workflows & Cross-Module Call Flows\n\n\
         ## Runtime Call Sequence (`CodeCalls` & `CodeImports`)\n\n\
         ```mermaid\n{seq_mermaid}```\n"
    );
    let wf_nodes: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.kind == NodeKind::Workflow)
        .collect();
    if !wf_nodes.is_empty() {
        flows_doc.push_str("\n## Procedural Workflows\n");
        for wf in wf_nodes {
            let d = render_workflow_mermaid(wf);
            diagrams_generated += 1;
            let _ = writeln!(flows_doc, "\n### {}\n\n```mermaid\n{d}```\n", wf.title);
        }
    }
    write_if_changed(
        &root.join("3_WORKFLOWS_AND_FLOWS.md"),
        &flows_doc,
        &mut pages_updated,
        &mut pages_unchanged,
    )?;
    c4_docs_written += 1;

    // 4_MODULES/<subsystem>.md (CodeWiki-style Bottom-Up Hierarchical Subsystem Pages!)
    let mut subsystem_links = Vec::new();
    for (sub_name, mod_ids) in &topo.subsystems {
        let sub_slug = slugify(sub_name);
        let rel = format!("4_MODULES/{sub_slug}.md");
        let sub_diagram = render_subgraph_mermaid(store, mod_ids, 24);
        diagrams_generated += 1;
        let mut sub_md = format!(
            "# Subsystem Deep Dive: `{sub_name}`\n\n\
             - **Modules:** {}\n\n\
             ## Subsystem Dependency Graph\n\n```mermaid\n{sub_diagram}```\n\n\
             ## Constituent Modules (Bottom-Up Order)\n",
            mod_ids.len()
        );
        let mut ordered = mod_ids.clone();
        ordered.sort_by_key(|id| {
            topo.bottom_up_order
                .iter()
                .position(|x| x == id)
                .unwrap_or(usize::MAX)
        });
        for mid in ordered {
            if let Some(mnode) = store.node(mid) {
                let loc = mnode
                    .source_loc
                    .as_deref()
                    .map_or(String::new(), |l| format!(" (`{l}`)"));
                let _ = writeln!(
                    sub_md,
                    "\n### {}{loc}\n\n{}\n",
                    mnode.title,
                    mnode.content.text(tier)
                );
            }
        }
        write_if_changed(
            &root.join(&rel),
            &sub_md,
            &mut pages_updated,
            &mut pages_unchanged,
        )?;
        subsystem_links.push((sub_name.clone(), rel, mod_ids.len()));
        subsystems_synthesized += 1;
        pages_written += 1;
    }

    // 5_BOUNDARIES.md (Litho Boundary-Interfaces: CLI / HTTP / MCP / Env)
    let boundaries: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "boundary"))
        .collect();
    let mut b_doc = format!(
        "# 5. Boundary Interfaces (CLI, HTTP, MCP & Environment)\n\n\
         - **Detected External Interfaces:** {}\n",
        boundaries.len()
    );
    for (kind_tag, heading) in [
        ("cli", "CLI Subcommands"),
        ("http", "HTTP / REST Routes"),
        ("mcp", "MCP JSON-RPC Tools"),
        ("env", "Environment Variables"),
    ] {
        let items: Vec<_> = boundaries
            .iter()
            .filter(|n| n.tags.iter().any(|t| t == kind_tag))
            .collect();
        if !items.is_empty() {
            let _ = writeln!(b_doc, "\n## {heading}\n");
            for item in items {
                let loc = item.source_loc.as_deref().unwrap_or("unknown");
                let _ = writeln!(
                    b_doc,
                    "- **{}** (`{loc}`) — {}",
                    item.title, item.content.digest
                );
            }
        }
    }
    write_if_changed(
        &root.join("5_BOUNDARIES.md"),
        &b_doc,
        &mut pages_updated,
        &mut pages_unchanged,
    )?;
    c4_docs_written += 1;

    // 6_DATABASE.md (SQL tables + deterministic Mermaid `erDiagram`)
    let sql_tables: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "sql-table"))
        .collect();
    let has_db = !sql_tables.is_empty();
    if has_db {
        let er = render_er_mermaid(store);
        diagrams_generated += 1;
        let mut db_doc = format!(
            "# 6. Database Overview & Entity-Relationship Schema\n\n\
             - **Indexed SQL Tables:** {}\n\n\
             ## Entity-Relationship Diagram\n\n```mermaid\n{er}```\n\n\
             ## Table Catalog\n",
            sql_tables.len()
        );
        for tbl in sql_tables {
            let loc = tbl.source_loc.as_deref().unwrap_or("unknown");
            let _ = writeln!(
                db_doc,
                "\n### {} (`{loc}`)\n\n{}\n",
                tbl.title, tbl.content.full
            );
        }
        write_if_changed(
            &root.join("6_DATABASE.md"),
            &db_doc,
            &mut pages_updated,
            &mut pages_unchanged,
        )?;
        c4_docs_written += 1;
    }

    // 7_OPERATIONS_AND_CI.md (`CodeWiki v2.0` DevOps, Dockerfile, CI workflows & build targets)
    let ops_artifacts: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "artifact"))
        .collect();
    let has_ops = !ops_artifacts.is_empty();
    if has_ops {
        let mut ops_doc = format!(
            "# 7. Operations, Build & CI/CD Artifacts\n\n\
             - **Indexed Build/Container/CI Artifacts:** {}\n",
            ops_artifacts.len()
        );
        for art in ops_artifacts {
            let loc = art.source_loc.as_deref().unwrap_or("unknown");
            let _ = writeln!(
                ops_doc,
                "\n## {} (`{loc}`)\n\n{}\n",
                art.title, art.content.full
            );
        }
        write_if_changed(
            &root.join("7_OPERATIONS_AND_CI.md"),
            &ops_doc,
            &mut pages_updated,
            &mut pages_unchanged,
        )?;
        c4_docs_written += 1;
    }

    // 8_DRIFT_REPORT.md (Three-Stream Doc-vs-Code Conflict & Drift Audit)
    let drift_report = detect_doc_code_drift(store, DriftConfig::default());
    write_if_changed(
        &root.join("8_DRIFT_REPORT.md"),
        &drift_report.to_markdown(store),
        &mut pages_updated,
        &mut pages_unchanged,
    )?;
    c4_docs_written += 1;

    // 9_HOW_TO_GUIDES.md (Grounded How-To Guides synthesized from extracted `test-example` nodes)
    let test_example_nodes: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "test-example"))
        .collect();
    let has_how_to = !test_example_nodes.is_empty();
    if has_how_to {
        let mut howto_doc = format!(
            "# 9. Grounded How-To Guides (Synthesized from {} Verified Tests)\n\n",
            test_example_nodes.len()
        );
        for ex in test_example_nodes.iter().take(40) {
            let loc = ex.source_loc.as_deref().unwrap_or("unknown");
            let _ = writeln!(
                howto_doc,
                "## {} (`{loc}`)\n\n{}\n",
                ex.title, ex.content.full
            );
        }
        write_if_changed(
            &root.join("9_HOW_TO_GUIDES.md"),
            &howto_doc,
            &mut pages_updated,
            &mut pages_unchanged,
        )?;
        c4_docs_written += 1;
    }

    // Standard `llms.txt` index alongside the compiled wiki!
    let (llms_txt, _) = render_llms_txt_pair(store, "AgentWiki");
    write_if_changed(
        &root.join("llms.txt"),
        &llms_txt,
        &mut pages_updated,
        &mut pages_unchanged,
    )?;

    // Emit categorized INDEX.md (Karpathy + DeepWiki-Open + Litho C4 + CodeWiki v2.0 + Skill_Seekers!).
    let db_nav = if has_db {
        " · [6. Database](6_DATABASE.md)"
    } else {
        ""
    };
    let ops_nav = if has_ops {
        " · [7. Operations & CI](7_OPERATIONS_AND_CI.md)"
    } else {
        ""
    };
    let howto_nav = if has_how_to {
        " · [9. How-To Guides](9_HOW_TO_GUIDES.md)"
    } else {
        ""
    };
    let mut index = format!(
        "# AgentWiki Compiled Index\n\n\
         - **Mode:** {:?} | **Nodes:** {} | **Hyperedges:** {} | **Health:** {}%\n\
         - **C4 Atlas:** [1. Overview](1_OVERVIEW.md) · [2. Architecture](2_ARCHITECTURE.md) · [3. Workflows & Call Flows](3_WORKFLOWS_AND_FLOWS.md) · [5. Boundaries](5_BOUNDARIES.md){db_nav}{ops_nav} · [8. Drift Audit](8_DRIFT_REPORT.md){howto_nav}\n\
         - **Operations:** [Architecture Graph](GRAPH.md) · [Operation Log](log.md) · [Lint Report](LINT_REPORT.md) · [llms.txt](llms.txt)\n",
        verbosity,
        store.node_count(),
        store.edge_count(),
        lint_health_pct
    );
    if !subsystem_links.is_empty() {
        index.push_str("\n## 4. Subsystem Deep Dives (Bottom-Up Module Tree)\n\n");
        for (name, path, count) in &subsystem_links {
            let _ = writeln!(index, "- **[{name}]({path})** — {count} code modules");
        }
    }
    write_index_section(&mut index, "Wiki Synthesis Pages", &mut cat_wiki);
    write_index_section(&mut index, "Codebase Modules", &mut cat_modules);
    write_index_section(&mut index, "Procedural Skills", &mut cat_skills);
    write_index_section(&mut index, "Workflows", &mut cat_workflows);
    write_index_section(&mut index, "Key Bi-Temporal Facts", &mut cat_facts);
    write_index_section(&mut index, "Raw Evidence Sources", &mut cat_raw);
    write_if_changed(
        &root.join("INDEX.md"),
        &index,
        &mut pages_updated,
        &mut pages_unchanged,
    )?;

    if pages_updated > 0 {
        store.record_log(
            now,
            "compile-wiki",
            format!("Compiled {:?} C4 wiki to {}", verbosity, root.display()),
            format!(
                "pages={pages_written} (updated={pages_updated}, unchanged={pages_unchanged}), c4_docs={c4_docs_written}, subsystems={subsystems_synthesized}, diagrams={diagrams_generated}, health={lint_health_pct}%"
            ),
        );
    }
    write_if_changed(
        &root.join("log.md"),
        &store.render_log_md(),
        &mut pages_updated,
        &mut pages_unchanged,
    )?;

    Ok(CompileWikiReport {
        pages_written,
        pages_updated,
        pages_unchanged,
        c4_docs_written,
        subsystems_synthesized,
        diagrams_generated,
        lint_health_pct,
    })
}

fn write_if_changed(
    path: &Path,
    content: &str,
    updated: &mut usize,
    unchanged: &mut usize,
) -> Result<()> {
    if let Ok(existing) = fs::read_to_string(path)
        && existing == content
    {
        *unchanged += 1;
        return Ok(());
    }
    fs::write(path, content)?;
    *updated += 1;
    Ok(())
}

fn write_index_section(
    out: &mut String,
    heading: &str,
    items: &mut [(usize, String, String, String, &'static str)],
) {
    if items.is_empty() {
        return;
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let _ = writeln!(out, "\n## {heading}\n");
    for (_, title, path, digest, imp) in items.iter().take(60) {
        let short = if digest.len() > 120 {
            let cut: String = digest.chars().take(117).collect();
            format!("{cut}...")
        } else {
            digest.clone()
        };
        let _ = writeln!(out, "- **[{title}]({path})** `[{imp}]` — {short}");
    }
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
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "item".to_string()
    } else if trimmed.len() > 48 {
        trimmed[..48].trim_matches('-').to_string()
    } else {
        trimmed.to_string()
    }
}
