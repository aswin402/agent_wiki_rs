//! Auto-Compiled Codebase Wiki Generator (`DeepWiki-Open` + Karpathy `llm-wiki` + Obsidian/Dataview).
//!
//! Compiles the bi-temporal hypergraph into a structured, importance-ranked wiki tree supporting
//! `Concise` (`L1`) and `Comprehensive` (`L2`) verbosity modes:
//! - Categorized `INDEX.md` with importance tiers (`High` / `Medium` / `Standard`)
//! - Chronological append-only `log.md`
//! - Auto-generated Mermaid `GRAPH.md` architecture map
//! - Live 5-check `LINT_REPORT.md`
//! - Obsidian/Dataview-ready `wiki/*.md` pages with embedded local Mermaid neighborhood diagrams
//! - `skills/*/SKILL.md` and `workflows/*.md` (with `flowchart LR` step diagrams)

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::evolve::{LintConfig, run_structural_lint};
use crate::graph::HypergraphStore;
use crate::io::mermaid::{
    render_architecture_mermaid, render_subgraph_mermaid, render_workflow_mermaid,
};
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
    /// Total Markdown pages emitted (`wiki/`, `skills/`, `workflows/`, `raw/`).
    pub pages_written: usize,
    /// Number of embedded Mermaid diagrams generated.
    pub diagrams_generated: usize,
    /// Structural lint health score percentage (`0..=100`).
    pub lint_health_pct: u8,
}

/// Compiles `store` into an Obsidian/`DeepWiki-Open`/Karpathy-ready wiki directory at `out_dir`.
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

        fs::write(root.join(&rel_path), content)?;
        pages_written += 1;
    }

    // Emit GRAPH.md (global Mermaid architecture map).
    let arch_mermaid = render_architecture_mermaid(store, 28);
    diagrams_generated += 1;
    fs::write(
        root.join("GRAPH.md"),
        format!("# AgentWiki Architecture Graph\n\n```mermaid\n{arch_mermaid}```\n"),
    )?;

    // Emit LINT_REPORT.md (5-check structural health report).
    let lint_report = run_structural_lint(store, now, LintConfig::default());
    let lint_health_pct = (lint_report.health_score() * 100.0).round() as u8;
    fs::write(root.join("LINT_REPORT.md"), lint_report.to_markdown(store))?;

    // Emit categorized INDEX.md (Karpathy + DeepWiki-Open + Obsidian-ready!).
    let mut index = format!(
        "# AgentWiki Compiled Index\n\n\
         - **Mode:** {:?} | **Nodes:** {} | **Hyperedges:** {} | **Health:** {}%\n\
         - **Navigation:** [Architecture Graph](GRAPH.md) · [Operation Log](log.md) · [Lint Report](LINT_REPORT.md)\n",
        verbosity,
        store.node_count(),
        store.edge_count(),
        lint_health_pct
    );
    write_index_section(&mut index, "Wiki Synthesis Pages", &mut cat_wiki);
    write_index_section(&mut index, "Codebase Modules", &mut cat_modules);
    write_index_section(&mut index, "Procedural Skills", &mut cat_skills);
    write_index_section(&mut index, "Workflows", &mut cat_workflows);
    write_index_section(&mut index, "Key Bi-Temporal Facts", &mut cat_facts);
    write_index_section(&mut index, "Raw Evidence Sources", &mut cat_raw);
    fs::write(root.join("INDEX.md"), index)?;

    store.record_log(
        now,
        "compile-wiki",
        format!("Compiled {:?} wiki to {}", verbosity, root.display()),
        format!("pages={pages_written}, diagrams={diagrams_generated}, health={lint_health_pct}%"),
    );
    fs::write(root.join("log.md"), store.render_log_md())?;

    Ok(CompileWikiReport {
        pages_written,
        diagrams_generated,
        lint_health_pct,
    })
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
