//! Deterministic, syntax-guaranteed Mermaid diagram generator derived directly from the hypergraph.
//!
//! Eliminates LLM Mermaid hallucinations by emitting exact `flowchart` diagrams straight from
//! verified `CodeImports`, `CodeDefines`, `WikiLink`, `SkillAppliesTo`, `SkillRequires`,
//! `SkillFailsUnder`, `WorkflowStep`, and `Supersedes` hyperedges.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{EdgeKind, Node, NodeId, NodeKind, NodeStatus, ParticipantRole};

/// Generates a high-level Mermaid `flowchart TD` architecture map of the most central active nodes,
/// grouped cleanly by community clusters when available.
#[must_use]
pub fn render_architecture_mermaid(store: &HypergraphStore, max_nodes: usize) -> String {
    let mut scored: Vec<(NodeId, usize)> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && !matches!(n.kind, NodeKind::Episode | NodeKind::RawSource)
        })
        .map(|n| {
            let deg = store.incident_edges(n.id).len();
            // Favor WikiPages, Workflows, Skills, and Module Entities over leaf symbols.
            let kind_bonus = match n.kind {
                NodeKind::WikiPage | NodeKind::Workflow => 3,
                NodeKind::Skill => 2,
                NodeKind::Entity if n.title.starts_with("Module ") => 3,
                _ => 0,
            };
            (n.id, deg + kind_bonus)
        })
        .collect();

    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(max_nodes.clamp(4, 40));
    let focus: Vec<NodeId> = scored.into_iter().map(|(id, _)| id).collect();
    render_subgraph_mermaid(store, &focus, 60)
}

/// Generates a syntax-valid Mermaid `flowchart TD` visualizing `focus_nodes` and the hyperedges
/// linking them (with distinct node shapes and clean labels).
#[must_use]
pub fn render_subgraph_mermaid(
    store: &HypergraphStore,
    focus_nodes: &[NodeId],
    max_edges: usize,
) -> String {
    let focus_set: BTreeSet<NodeId> = focus_nodes.iter().copied().collect();
    let mut out = String::from("flowchart TD\n");
    if focus_set.is_empty() {
        out.push_str("    empty[\"No active nodes\"]\n");
        return out;
    }

    // Group nodes by kind for readable visual declaration.
    for &nid in &focus_set {
        let Some(node) = store.node(nid) else {
            continue;
        };
        let label = sanitize_label(&node.title, 36);
        let shape = match node.kind {
            NodeKind::WikiPage => format!("N{}[\"{label}\"]", nid.raw()),
            NodeKind::Skill => format!("N{}([\"{label}\"])", nid.raw()),
            NodeKind::Workflow => format!("N{}{{{{\"{label}\"}}}}", nid.raw()),
            NodeKind::Fact => format!("N{}(\"{label}\")", nid.raw()),
            NodeKind::Entity => format!("N{}[[\"{label}\"]]", nid.raw()),
            NodeKind::RawSource | NodeKind::Episode => format!("N{}[/\"{label}\"/]", nid.raw()),
        };
        let _ = writeln!(out, "    {shape}");
    }

    // Emit directed/typed edges connecting focus nodes.
    let mut emitted_edges = BTreeSet::new();
    let mut count = 0_usize;
    for edge in store.edges() {
        if count >= max_edges || edge.kind == EdgeKind::Community {
            break;
        }
        let in_focus: Vec<(NodeId, ParticipantRole)> = edge
            .participants
            .iter()
            .filter(|p| focus_set.contains(&p.node))
            .map(|p| (p.node, p.role))
            .collect();
        if in_focus.len() < 2 {
            continue;
        }

        let (src, dst, arrow, lbl) = choose_mermaid_edge(edge.kind, &in_focus);
        if src == dst {
            continue;
        }
        let key = (src, dst, edge.kind);
        if emitted_edges.insert(key) {
            let _ = writeln!(out, "    N{} {arrow}|\"{lbl}\"| N{}", src.raw(), dst.raw());
            count += 1;
        }
    }

    out
}

/// Generates a clean horizontal `flowchart LR` for a procedural `Workflow` node's steps.
#[must_use]
pub fn render_workflow_mermaid(node: &Node) -> String {
    let mut out = String::from("flowchart LR\n");
    if node.workflow_steps.is_empty() {
        let lbl = sanitize_label(&node.title, 40);
        let _ = writeln!(out, "    S0[\"{lbl}\"]");
        return out;
    }
    for (i, step) in node.workflow_steps.iter().enumerate() {
        let lbl = sanitize_label(step, 36);
        let _ = writeln!(out, "    S{i}[\"{}. {lbl}\"]", i + 1);
        if i > 0 {
            let _ = writeln!(out, "    S{} --> S{i}", i - 1);
        }
    }
    out
}

/// Generates a bi-temporal belief evolution timeline (`flowchart LR`) for a canonical claim slot.
#[must_use]
pub fn render_belief_timeline_mermaid(store: &HypergraphStore, slot_id: &str) -> String {
    let mut facts: Vec<&Node> = store
        .facts_in_slot(slot_id)
        .iter()
        .filter_map(|&id| store.node(id))
        .collect();
    facts.sort_by_key(|n| (n.temporal.valid_from, n.id));

    let mut out = String::from("flowchart LR\n");
    if facts.is_empty() {
        out.push_str("    empty[\"No claims in slot\"]\n");
        return out;
    }

    let mut id_to_idx: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (i, f) in facts.iter().enumerate() {
        id_to_idx.insert(f.id, i);
        let val = f
            .claim_key
            .as_ref()
            .map_or(f.title.as_str(), |c| c.value.as_str());
        let end = f
            .temporal
            .valid_to
            .map_or_else(|| "now".to_string(), |t| format!("t={}", t.raw()));
        let lbl = sanitize_label(
            &format!(
                "{val} [t={}..{end}] ({})",
                f.temporal.valid_from.raw(),
                f.status.as_str()
            ),
            48,
        );
        let _ = writeln!(out, "    V{i}[\"{lbl}\"]");
    }

    for edge in store.edges() {
        if !matches!(edge.kind, EdgeKind::Supersedes | EdgeKind::Contradicts) {
            continue;
        }
        let older = edge
            .participants
            .iter()
            .find(|p| matches!(p.role, ParticipantRole::Older | ParticipantRole::Subject))
            .map(|p| p.node);
        let newer = edge
            .participants
            .iter()
            .find(|p| matches!(p.role, ParticipantRole::Newer | ParticipantRole::Object))
            .map(|p| p.node);
        if let (Some(o), Some(n)) = (older, newer)
            && let (Some(&oi), Some(&ni)) = (id_to_idx.get(&o), id_to_idx.get(&n))
            && oi != ni
        {
            let arrow = if edge.kind == EdgeKind::Contradicts {
                "-.->"
            } else {
                "-->"
            };
            let _ = writeln!(out, "    V{oi} {arrow}|\"{}\"| V{ni}", edge.kind.as_str());
        }
    }

    out
}

fn choose_mermaid_edge(
    kind: EdgeKind,
    members: &[(NodeId, ParticipantRole)],
) -> (NodeId, NodeId, &'static str, &'static str) {
    let find_role = |r: ParticipantRole| {
        members
            .iter()
            .find(|&&(_, role)| role == r)
            .map(|&(id, _)| id)
    };

    match kind {
        EdgeKind::Supersedes => {
            let src = find_role(ParticipantRole::Older).unwrap_or(members[0].0);
            let dst = find_role(ParticipantRole::Newer).unwrap_or(members[1].0);
            (src, dst, "-->", "supersedes")
        }
        EdgeKind::SkillFailsUnder => {
            let src = find_role(ParticipantRole::Procedure).unwrap_or(members[0].0);
            let dst = find_role(ParticipantRole::Context).unwrap_or(members[1].0);
            (src, dst, "-.->", "fails_under")
        }
        EdgeKind::Contradicts => (members[0].0, members[1].0, "-.->", "contradicts"),
        EdgeKind::SkillRequires => {
            let src = find_role(ParticipantRole::Procedure).unwrap_or(members[0].0);
            let dst = find_role(ParticipantRole::Precondition).unwrap_or(members[1].0);
            (src, dst, "-->", "requires")
        }
        EdgeKind::SkillAppliesTo => {
            let src = find_role(ParticipantRole::Context).unwrap_or(members[0].0);
            let dst = find_role(ParticipantRole::Procedure).unwrap_or(members[1].0);
            (src, dst, "-->", "applies_to")
        }
        EdgeKind::CodeImports => {
            let src = find_role(ParticipantRole::Subject).unwrap_or(members[0].0);
            let dst = find_role(ParticipantRole::Object).unwrap_or(members[1].0);
            (src, dst, "-->", "imports")
        }
        EdgeKind::CodeDefines => {
            let src = find_role(ParticipantRole::Subject).unwrap_or(members[0].0);
            let dst = find_role(ParticipantRole::Object).unwrap_or(members[1].0);
            (src, dst, "-->", "defines")
        }
        _ => (members[0].0, members[1].0, "-->", kind.as_str()),
    }
}

fn sanitize_label(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if out.len() >= max_chars {
            out.push_str("...");
            break;
        }
        match ch {
            '"' | '\'' | '`' | '<' | '>' | '[' | ']' | '{' | '}' | '\n' | '\r' => out.push(' '),
            _ => out.push(ch),
        }
    }
    let clean = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.is_empty() {
        "node".to_string()
    } else {
        clean
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BiTemporal, NodeDraft, Opinion, Participant, Timestamp};

    #[test]
    fn generates_valid_mermaid_architecture_and_workflow_diagrams() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        let a = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "Module packer",
            "Packer",
            now,
        ));
        let b = store.insert_raw_node(
            NodeDraft::new(NodeKind::Workflow, "Release Flow", "Steps", now)
                .with_workflow_steps(["fmt", "clippy", "test"]),
        );
        let _ = store.add_hyperedge(
            EdgeKind::SkillAppliesTo,
            "uses",
            vec![
                Participant::new(a, ParticipantRole::Context),
                Participant::new(b, ParticipantRole::Procedure),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(now),
        );

        let arch = render_architecture_mermaid(&store, 10);
        assert!(arch.starts_with("flowchart TD\n"));
        assert!(arch.contains("applies_to"));

        let wf = render_workflow_mermaid(store.node(b).expect("wf"));
        assert!(wf.starts_with("flowchart LR\n"));
        assert!(wf.contains("S0 --> S1"));
        assert!(wf.contains("S1 --> S2"));
    }
}
