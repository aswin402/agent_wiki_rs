//! Compounding "File Back" Engine (Karpathy LLM-Wiki pattern grounded in hypergraph provenance).
//!
//! Files high-value query syntheses and `DeepResearch` dossiers back into the hypergraph as
//! permanent `WikiPage` nodes wired via `Evidence` hyperedges to every cited source/fact/code node.
//! If any cited fact is later superseded via AGM belief revision, structural `lint` automatically
//! flags the filed-back page for refresh!

use std::fmt::Write as _;

use crate::error::Result;
use crate::graph::HypergraphStore;
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, Opinion, Participant, ParticipantRole,
    SourceTrust, Timestamp,
};

/// Input payload for filing a synthesized answer or research dossier back into the wiki.
#[derive(Debug, Clone)]
pub struct FileBackRequest {
    /// Concise title for the synthesized wiki page.
    pub title: String,
    /// Original query or research question that produced this synthesis.
    pub query: String,
    /// Optional concise L1 digest (auto-derived if empty).
    pub digest: String,
    /// Full Markdown synthesis body.
    pub synthesis: String,
    /// Cited evidence node IDs (`Fact`, `Entity`, `Skill`, `RawSource`, `WikiPage`).
    pub cited_nodes: Vec<NodeId>,
    /// Semantic domain tags.
    pub tags: Vec<String>,
    /// Timestamp of filing.
    pub timestamp: Timestamp,
}

/// Result returned by [`file_back_synthesis`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileBackOutcome {
    /// Newly created `WikiPage` node ID.
    pub wiki_node_id: NodeId,
    /// Number of `Evidence` provenance links wired.
    pub evidence_links: usize,
}

/// Files a synthesized answer back into `store` as a grounded `WikiPage` linked to its cited evidence.
pub fn file_back_synthesis(
    store: &mut HypergraphStore,
    req: FileBackRequest,
) -> Result<FileBackOutcome> {
    let mut tags = req.tags;
    if !tags.iter().any(|t| t == "filed-back") {
        tags.push("filed-back".to_string());
    }

    let mut triggers = vec![req.query.clone(), req.title.clone()];
    triggers.retain(|t| !t.trim().is_empty());

    let mut cited_valid = Vec::new();
    let mut citations_md = String::new();
    for &cid in &req.cited_nodes {
        if let Some(node) = store.node(cid)
            && !cited_valid.contains(&cid)
        {
            cited_valid.push(cid);
            let loc = node
                .source_loc
                .as_deref()
                .map_or(String::new(), |l| format!(" (`{l}`)"));
            let _ = writeln!(
                citations_md,
                "- `{cid}` [{}] {}{loc}",
                node.kind, node.title
            );
        }
    }

    let full_body = if citations_md.is_empty() {
        req.synthesis.clone()
    } else {
        format!(
            "{}\n\n## Grounded Evidence\n{}",
            req.synthesis.trim(),
            citations_md
        )
    };

    let draft = NodeDraft::new(
        NodeKind::WikiPage,
        req.title.clone(),
        full_body,
        req.timestamp,
    )
    .with_digest(req.digest)
    .with_tags(tags)
    .with_triggers(triggers)
    .with_trust(SourceTrust::CuratedWiki, 0.90);

    let wiki_id = store.insert_raw_node(draft);

    let mut evidence_links = 0_usize;
    if !cited_valid.is_empty() {
        let mut participants = vec![Participant::new(wiki_id, ParticipantRole::Subject)];
        for &cid in cited_valid.iter().take(12) {
            participants.push(Participant::new(cid, ParticipantRole::Source));
            if let Some(cnode) = store.node_mut(cid) {
                cnode.actr.record_access(req.timestamp);
            }
        }
        if participants.len() >= 2
            && store
                .add_hyperedge(
                    EdgeKind::Evidence,
                    format!("file_back:{wiki_id}"),
                    participants,
                    1.15,
                    Opinion::from_source(SourceTrust::CuratedWiki, 0.90),
                    BiTemporal::at(req.timestamp),
                )
                .is_ok()
        {
            evidence_links = cited_valid.len().min(12);
        }
    }

    store.record_log(
        req.timestamp,
        "file-back",
        req.title,
        format!(
            "Filed synthesis for '{}' as {} grounded in {} evidence nodes",
            req.query, wiki_id, evidence_links
        ),
    );

    Ok(FileBackOutcome {
        wiki_node_id: wiki_id,
        evidence_links,
    })
}
