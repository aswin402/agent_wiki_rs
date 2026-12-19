//! Karpathy LLM-Wiki & Agent Skills Markdown mirror export.
//!
//! Exports the bi-temporal hypergraph into a clean, Git-friendly workspace directory:
//! - `INDEX.md` (bounded, sorted progressive-disclosure table of contents)
//! - `raw/` (immutable evidence sources)
//! - `wiki/` (compiled wiki pages, entities, and active facts)
//! - `skills/<slug>/SKILL.md` (standard Agent Skills YAML frontmatter + procedure)
//! - `workflows/<slug>.md` (induced/authored multi-step workflows)

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::graph::HypergraphStore;
use crate::model::{NodeKind, NodeStatus};

/// Exports the active knowledge hypergraph to a human- and agent-readable Markdown tree.
pub fn export_markdown_wiki(store: &HypergraphStore, root: impl AsRef<Path>) -> Result<usize> {
    let root = root.as_ref();
    fs::create_dir_all(root.join("raw"))?;
    fs::create_dir_all(root.join("wiki"))?;
    fs::create_dir_all(root.join("skills"))?;
    fs::create_dir_all(root.join("workflows"))?;

    let mut index = String::from("# AgentWiki Knowledge Index\n\n");
    let _ = writeln!(
        index,
        "- Nodes: {} | Hyperedges: {} | Episodes: {}\n",
        store.node_count(),
        store.edge_count(),
        store.episodes().len()
    );

    let mut written = 0_usize;
    for node in store.nodes() {
        if node.status == NodeStatus::Archived {
            continue;
        }
        let slug = format!("{}_{}", node.id, slugify(&node.title));
        let (rel_path, content) = match node.kind {
            NodeKind::RawSource => (
                format!("raw/{slug}.md"),
                format!("# {}\n\n{}\n", node.title, node.content.full),
            ),
            NodeKind::Skill => {
                let dir = root.join("skills").join(&slug);
                fs::create_dir_all(&dir)?;
                let reliability = node.bandit.posterior_mean(&[]);
                let md = format!(
                    "---\nname: {}\nstatus: {}\ntags: [{}]\ntriggers: [{}]\nreliability: {:.3}\ntrials: {}\n---\n\n# {}\n\n> {}\n\n{}\n",
                    slugify(&node.title),
                    node.status.as_str(),
                    node.tags.join(", "),
                    node.triggers.join(", "),
                    reliability,
                    node.bandit.trials,
                    node.title,
                    node.content.digest,
                    node.content.full
                );
                (format!("skills/{slug}/SKILL.md"), md)
            }
            NodeKind::Workflow => {
                let md = format!(
                    "---\nname: {}\nstatus: {}\ntags: [{}]\nsteps: [{}]\nreliability: {:.3}\n---\n\n{}\n",
                    slugify(&node.title),
                    node.status.as_str(),
                    node.tags.join(", "),
                    node.workflow_steps.join(", "),
                    node.bandit.posterior_mean(&[]),
                    node.content.full
                );
                (format!("workflows/{slug}.md"), md)
            }
            NodeKind::WikiPage | NodeKind::Entity | NodeKind::Fact => {
                let md = format!(
                    "---\nid: {}\nkind: {}\nstatus: {}\ntrust: {}\nbelief: {:.3}\nuncertainty: {:.3}\nvalid_from: {}\nvalid_to: {}\ntags: [{}]\n---\n\n# {}\n\n> {}\n\n{}\n",
                    node.id,
                    node.kind.as_str(),
                    node.status.as_str(),
                    node.source_trust.as_str(),
                    node.opinion.belief,
                    node.opinion.uncertainty,
                    node.temporal.valid_from.raw(),
                    node.temporal
                        .valid_to
                        .map_or_else(|| "open".to_string(), |t| t.raw().to_string()),
                    node.tags.join(", "),
                    node.title,
                    node.content.digest,
                    node.content.full
                );
                (format!("wiki/{slug}.md"), md)
            }
            NodeKind::Episode => continue,
        };

        fs::write(root.join(&rel_path), content)?;
        let _ = writeln!(
            index,
            "- [{}] **{}** (`{}`) — `{}` ({}t L1)",
            node.kind.as_str(),
            node.title,
            node.status.as_str(),
            rel_path,
            node.content.tokens_l1
        );
        written += 1;
    }

    fs::write(root.join("INDEX.md"), index)?;
    Ok(written)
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
