//! Chronological **Timeline** Neighborhood Navigation (`rohitg00/agentmemory`-inspired,
//! 100% pure-`std` safe Rust, 0 external crates).
//!
//! Completes the token-efficient **3-step progressive MCP loop**:
//! 1. `wiki_search` (compact `L0` handles)
//! 2. `wiki_timeline(anchor, before, after)` (inspect chronological `tx_time` & `NextPassage` neighbors)
//! 3. `wiki_inspect` / `wiki_pack` (fetch full `L2` detail strictly on confirmed hits)

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{EdgeKind, Node, NodeId, NodeStatus, ParticipantRole, Timestamp};

/// Single compact entry inside a [`TimelineWindow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimelineEntry {
    /// Node ID.
    pub node_id: NodeId,
    /// Node kind label.
    pub kind: String,
    /// Human-readable title.
    pub title: String,
    /// Transaction timestamp (`tx_from`).
    pub tx_time: Timestamp,
    /// Real-world validity start (`valid_from`).
    pub valid_from: Timestamp,
    /// Optional grounded source path.
    pub source_loc: Option<String>,
    /// Compact `L0` handle preview.
    pub handle: String,
    /// How this neighbor relates to the anchor (`"anchor"`, `"next_passage"`, `"prev_passage"`, `"chronological"`).
    pub relation: String,
}

/// Chronological context window centered on an anchor node.
#[derive(Debug, Clone)]
pub struct TimelineWindow {
    /// Anchor node ID.
    pub anchor_id: NodeId,
    /// Entries occurring chronologically before the anchor (oldest -> newest).
    pub before: Vec<TimelineEntry>,
    /// The anchor entry itself (if visible under ACL/TTL/scope).
    pub anchor: Option<TimelineEntry>,
    /// Entries occurring chronologically after the anchor (oldest -> newest).
    pub after: Vec<TimelineEntry>,
    /// Compact Markdown timeline rendering.
    pub rendered: String,
}

/// Full `L2` hydrated node returned by Step 3 of the progressive MCP workflow
/// (`wiki_search` -> `wiki_timeline` -> `wiki_get_nodes`).
#[derive(Debug, Clone)]
pub struct HydratedNode {
    /// Node ID.
    pub node_id: NodeId,
    /// Kind label.
    pub kind: String,
    /// Status label.
    pub status: String,
    /// Human-readable title.
    pub title: String,
    /// `L1` digest summary.
    pub digest: String,
    /// Full `L2` body text.
    pub body: String,
    /// Associated tags.
    pub tags: Vec<String>,
    /// Grounded source path / `file:line`.
    pub source_loc: Option<String>,
    /// Transaction timestamp.
    pub tx_time: Timestamp,
    /// Validity start timestamp.
    pub valid_from: Timestamp,
    /// Projected Subjective Logic trust probability in `[0, 1]`.
    pub belief: f64,
    /// Optional `Signet` publication state (`"certified"`, `"published"`, ...).
    pub signet_state: Option<String>,
    /// Optional `Signet` W3C `PROV-O` entity URI.
    pub prov_entity_uri: Option<String>,
    /// Immediate visible graph neighbors `(edge_kind, neighbor_id, neighbor_title)`.
    pub neighbors: Vec<(String, NodeId, String)>,
}

/// Result of batch `L2` node hydration via [`hydrate_nodes`].
#[derive(Debug, Clone)]
pub struct BatchHydrationReport {
    /// Hydrated nodes visible under the caller's RBAC ACL, TTL, and `project_scope`.
    pub nodes: Vec<HydratedNode>,
    /// Requested node IDs skipped because they were missing, expired, archived/revoked, or ACL-denied.
    pub skipped_ids: Vec<NodeId>,
    /// Compact structured Markdown rendering for agent consumption.
    pub rendered: String,
}

/// Step 3 of the progressive retrieval loop: fetches full `L2` bodies, metadata, `Signet`
/// provenance, and immediate neighbors for a batch of selected `ids` while strictly enforcing
/// RBAC ACLs, TTL expiration, revocation status, and `project_scope` isolation.
#[must_use]
pub fn hydrate_nodes(
    store: &HypergraphStore,
    ids: &[NodeId],
    agent_id: Option<&str>,
    project_scope: Option<&str>,
    now: Timestamp,
) -> BatchHydrationReport {
    let mut seen = BTreeSet::new();
    let mut nodes = Vec::new();
    let mut skipped_ids = Vec::new();
    let mut md = String::new();

    for &nid in ids {
        if !seen.insert(nid) {
            continue;
        }
        let Some(node) = store.node(nid) else {
            skipped_ids.push(nid);
            continue;
        };
        let visible = node.status != NodeStatus::Archived
            && !store.governance().is_node_revoked(nid)
            && node.access.can_read(agent_id)
            && !node.is_expired_at(now)
            && project_scope.is_none_or(|scope| {
                node.project_scope
                    .as_deref()
                    .is_none_or(|ns| ns.eq_ignore_ascii_case(scope))
            });
        if !visible {
            skipped_ids.push(nid);
            continue;
        }

        let mut neighbors = Vec::new();
        for &eid in store.incident_edges(nid) {
            if let Some(edge) = store.edge(eid) {
                for p in &edge.participants {
                    if p.node != nid
                        && let Some(other) = store.node(p.node)
                        && other.status != NodeStatus::Archived
                        && other.access.can_read(agent_id)
                        && !other.is_expired_at(now)
                    {
                        neighbors.push((
                            edge.kind.as_str().to_string(),
                            other.id,
                            other.title.clone(),
                        ));
                    }
                }
            }
        }
        neighbors.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        neighbors.dedup();
        neighbors.truncate(12);

        let pub_env = store.governance().publication_for_node(nid);
        let signet_state = pub_env.map(|e| e.state.as_str().to_string());
        let prov_entity_uri = pub_env.map(|e| e.prov_bundle.entity_uri.clone());

        let _ = writeln!(
            md,
            "## `{}` [{} | {}] {}",
            node.id,
            node.kind.as_str(),
            node.status.as_str(),
            node.title
        );
        if let Some(ref loc) = node.source_loc {
            let _ = writeln!(md, "- **Source:** `{loc}`");
        }
        if let (Some(st), Some(uri)) = (&signet_state, &prov_entity_uri) {
            let _ = writeln!(md, "- **Signet:** `{st}` (`{uri}`)");
        }
        if !node.tags.is_empty() {
            let _ = writeln!(md, "- **Tags:** {}", node.tags.join(", "));
        }
        let _ = writeln!(
            md,
            "- **Time:** tx={}, valid_from={}, belief={:.2}\n\n{}\n",
            node.temporal.tx_from.raw(),
            node.temporal.valid_from.raw(),
            node.opinion.projected_probability(),
            node.content.full
        );
        if !neighbors.is_empty() {
            md.push_str("### Connected Neighbors\n");
            for (ek, oid, otitle) in &neighbors {
                let _ = writeln!(md, "- `[{ek}]` `{oid}` {otitle}");
            }
            md.push('\n');
        }

        nodes.push(HydratedNode {
            node_id: node.id,
            kind: node.kind.as_str().to_string(),
            status: node.status.as_str().to_string(),
            title: node.title.clone(),
            digest: node.content.digest.clone(),
            body: node.content.full.clone(),
            tags: node.tags.clone(),
            source_loc: node.source_loc.clone(),
            tx_time: node.temporal.tx_from,
            valid_from: node.temporal.valid_from,
            belief: node.opinion.projected_probability(),
            signet_state,
            prov_entity_uri,
            neighbors,
        });
    }

    if nodes.is_empty() {
        md.push_str("No visible nodes hydrated for the requested IDs.\n");
    }

    BatchHydrationReport {
        nodes,
        skipped_ids,
        rendered: md,
    }
}

/// Builds a chronological [`TimelineWindow`] around `anchor_id` returning up to `before_n`
/// preceding entries and `after_n` succeeding entries while strictly enforcing RBAC ACL,
/// TTL expiration, and `project_scope` isolation!
#[must_use]
pub fn build_timeline(
    store: &HypergraphStore,
    anchor_id: NodeId,
    before_n: usize,
    after_n: usize,
    agent_id: Option<&str>,
    project_scope: Option<&str>,
    now: Timestamp,
) -> TimelineWindow {
    let is_visible = |node: &Node| -> bool {
        if node.status == NodeStatus::Archived {
            return false;
        }
        if !node.access.can_read(agent_id) || node.is_expired_at(now) {
            return false;
        }
        if let Some(scope) = project_scope
            && let Some(ref ns) = node.project_scope
            && !ns.eq_ignore_ascii_case(scope)
        {
            return false;
        }
        true
    };

    let Some(anchor_node) = store.node(anchor_id).filter(|n| is_visible(n)) else {
        return TimelineWindow {
            anchor_id,
            before: Vec::new(),
            anchor: None,
            after: Vec::new(),
            rendered: format!(
                "# Timeline\n\nAnchor `{anchor_id}` not found or restricted by ACL/TTL/scope.\n"
            ),
        };
    };

    let anchor_entry = to_entry(anchor_node, "anchor");
    let anchor_tx = anchor_node.temporal.tx_from;

    // 1. Walk explicit `NextPassage` chains backward & forward first (highest narrative continuity!).
    let mut before_list: Vec<TimelineEntry> = Vec::new();
    let mut after_list: Vec<TimelineEntry> = Vec::new();
    let mut seen: BTreeSet<NodeId> = BTreeSet::new();
    seen.insert(anchor_id);

    let mut cur_prev = anchor_id;
    while before_list.len() < before_n {
        let prev_opt = find_adjacent_passage(store, cur_prev, false);
        let Some(pid) = prev_opt else {
            break;
        };
        if !seen.insert(pid) {
            break;
        }
        if let Some(n) = store.node(pid).filter(|n| is_visible(n)) {
            before_list.push(to_entry(n, "prev_passage"));
            cur_prev = pid;
        } else {
            break;
        }
    }
    before_list.reverse();

    let mut cur_next = anchor_id;
    while after_list.len() < after_n {
        let next_opt = find_adjacent_passage(store, cur_next, true);
        let Some(nid) = next_opt else {
            break;
        };
        if !seen.insert(nid) {
            break;
        }
        if let Some(n) = store.node(nid).filter(|n| is_visible(n)) {
            after_list.push(to_entry(n, "next_passage"));
            cur_next = nid;
        } else {
            break;
        }
    }

    // 2. Top up remaining before/after slots using exact chronological `tx_from` neighbors
    //    (preferring same source/project when timestamps tie).
    let mut chron_before: Vec<&Node> = Vec::new();
    let mut chron_after: Vec<&Node> = Vec::new();
    for node in store.nodes() {
        if seen.contains(&node.id) || !is_visible(node) {
            continue;
        }
        if (node.temporal.tx_from, node.id) < (anchor_tx, anchor_id) {
            chron_before.push(node);
        } else {
            chron_after.push(node);
        }
    }
    // Closest predecessors first (descending `(tx_from, id)`), then reverse to oldest->newest.
    chron_before.sort_by(|a, b| {
        b.temporal
            .tx_from
            .cmp(&a.temporal.tx_from)
            .then_with(|| b.id.cmp(&a.id))
    });
    let need_before = before_n.saturating_sub(before_list.len());
    let mut extra_before: Vec<TimelineEntry> = chron_before
        .into_iter()
        .take(need_before)
        .map(|n| to_entry(n, "chronological"))
        .collect();
    extra_before.reverse();
    extra_before.extend(before_list);
    let before = extra_before;

    // Closest successors first (ascending `(tx_from, id)`).
    chron_after.sort_by(|a, b| {
        a.temporal
            .tx_from
            .cmp(&b.temporal.tx_from)
            .then_with(|| a.id.cmp(&b.id))
    });
    let need_after = after_n.saturating_sub(after_list.len());
    for n in chron_after.into_iter().take(need_after) {
        after_list.push(to_entry(n, "chronological"));
    }
    let after = after_list;

    let mut md = format!(
        "# Chronological Timeline around `{}` (`{anchor_id}`, t={})\n\n",
        anchor_entry.title,
        anchor_tx.raw()
    );
    if !before.is_empty() {
        md.push_str("## Before\n");
        for e in &before {
            let _ = writeln!(
                md,
                "- [t={}] `{}` ({}, {}) **{}** — {}",
                e.tx_time.raw(),
                e.node_id,
                e.kind,
                e.relation,
                e.title,
                e.handle
            );
        }
        md.push('\n');
    }
    let _ = writeln!(
        md,
        "## Anchor\n- **[t={}] `{}` ({}) {}** — {}\n",
        anchor_entry.tx_time.raw(),
        anchor_entry.node_id,
        anchor_entry.kind,
        anchor_entry.title,
        anchor_entry.handle
    );
    if !after.is_empty() {
        md.push_str("## After\n");
        for e in &after {
            let _ = writeln!(
                md,
                "- [t={}] `{}` ({}, {}) **{}** — {}",
                e.tx_time.raw(),
                e.node_id,
                e.kind,
                e.relation,
                e.title,
                e.handle
            );
        }
    }

    TimelineWindow {
        anchor_id,
        before,
        anchor: Some(anchor_entry),
        after,
        rendered: md,
    }
}

fn find_adjacent_passage(
    store: &HypergraphStore,
    node_id: NodeId,
    forward: bool,
) -> Option<NodeId> {
    for &eid in store.incident_edges(node_id) {
        let Some(edge) = store.edge(eid) else {
            continue;
        };
        if edge.kind != EdgeKind::NextPassage {
            continue;
        }
        let mut subj = None;
        let mut obj = None;
        for p in &edge.participants {
            match p.role {
                ParticipantRole::Subject | ParticipantRole::Source => subj = Some(p.node),
                ParticipantRole::Object | ParticipantRole::Output => obj = Some(p.node),
                _ => {}
            }
        }
        if forward && subj == Some(node_id) {
            return obj;
        }
        if !forward && obj == Some(node_id) {
            return subj;
        }
    }
    None
}

fn to_entry(node: &Node, relation: &str) -> TimelineEntry {
    TimelineEntry {
        node_id: node.id,
        kind: node.kind.as_str().to_string(),
        title: node.title.clone(),
        tx_time: node.temporal.tx_from,
        valid_from: node.temporal.valid_from,
        source_loc: node.source_loc.clone(),
        handle: node.content.handle.clone(),
        relation: relation.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AccessPolicy, AccessVisibility, NodeDraft, NodeKind, SourceTrust};

    #[test]
    fn timeline_returns_chronological_window_and_enforces_acl_isolation() {
        let mut store = HypergraphStore::default();
        let n1 = store.insert_raw_node(
            NodeDraft::new(NodeKind::Fact, "Event 1", "Initial deploy", Timestamp(100))
                .with_trust(SourceTrust::VerifiedTest, 0.9),
        );
        let n2 = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Event 2",
                "Private incident",
                Timestamp(150),
            )
            .with_access(AccessPolicy {
                owner: "alice".to_string(),
                visibility: AccessVisibility::Private,
                allowed_agents: std::collections::BTreeSet::new(),
            }),
        );
        let anchor = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Event 3",
                "Root cause found",
                Timestamp(200),
            )
            .with_trust(SourceTrust::VerifiedTest, 0.95),
        );
        let n4 = store.insert_raw_node(
            NodeDraft::new(NodeKind::Fact, "Event 4", "Patch deployed", Timestamp(250))
                .with_trust(SourceTrust::VerifiedTest, 0.95),
        );

        // Bob cannot see Alice's private Event 2!
        let bob_tl = build_timeline(&store, anchor, 3, 3, Some("bob"), None, Timestamp(300));
        assert_eq!(bob_tl.before.len(), 1);
        assert_eq!(bob_tl.before[0].node_id, n1);
        assert_eq!(bob_tl.after.len(), 1);
        assert_eq!(bob_tl.after[0].node_id, n4);

        // Alice sees both Event 1 and her private Event 2 in chronological order!
        let alice_tl = build_timeline(&store, anchor, 3, 3, Some("alice"), None, Timestamp(300));
        assert_eq!(
            alice_tl
                .before
                .iter()
                .map(|e| e.node_id)
                .collect::<Vec<_>>(),
            vec![n1, n2]
        );
    }
}
