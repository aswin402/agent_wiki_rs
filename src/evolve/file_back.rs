//! Compounding "File Back" Engine (Karpathy LLM-Wiki pattern grounded in hypergraph provenance).
//!
//! Files high-value query syntheses and `DeepResearch` dossiers back into the hypergraph as
//! permanent `WikiPage` nodes wired via `Evidence` hyperedges to every cited source/fact/code node.
//! If any cited fact is later superseded via AGM belief revision, structural `lint` automatically
//! flags the filed-back page for refresh!

use std::fmt::Write as _;

use crate::error::Result;
use crate::evolve::ragas_metrics::faithfulness_critic;
use crate::graph::HypergraphStore;
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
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
#[derive(Debug, Clone, PartialEq)]
pub struct FileBackOutcome {
    /// Newly created `WikiPage` node ID.
    pub wiki_node_id: NodeId,
    /// Number of `Evidence` provenance links wired.
    pub evidence_links: usize,
    /// Atomic-claim faithfulness score against cited evidence in `[0.0, 1.0]`.
    pub faithfulness_score: f64,
    /// Atomic claims not supported by cited evidence (or actively contradicting it).
    pub unsupported_claims: Vec<String>,
    /// `true` when the Faithfulness Critic Gate quarantined the filed node as `Disputed`
    /// to prevent hallucinated or contradictory memory poisoning.
    pub critic_quarantined: bool,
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
    let mut cited_texts = Vec::new();
    let mut citations_md = String::new();
    for &cid in &req.cited_nodes {
        if let Some(node) = store.node(cid)
            && !cited_valid.contains(&cid)
        {
            cited_valid.push(cid);
            cited_texts.push(format!(
                "{}. {} {}",
                node.title, node.content.digest, node.content.full
            ));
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

    // Faithfulness Critic Gate: verify every atomic claim in the synthesis against cited evidence
    // + active ClaimKeys in the store before promoting it as trusted Active memory.
    let critic = if cited_texts.is_empty() {
        None
    } else {
        Some(faithfulness_critic(
            &req.synthesis,
            &cited_texts,
            Some(store),
            None,
        ))
    };
    let (faithfulness_score, mut unsupported_claims, critic_quarantined) = match critic {
        Some(rep) => {
            let mut flagged = rep.contradicted_claims.clone();
            flagged.extend(rep.unsupported_claims.clone());
            let should_quarantine =
                !rep.contradicted_claims.is_empty() || (rep.total_claims >= 2 && rep.score < 0.30);
            (rep.score, flagged, should_quarantine)
        }
        None => (1.0, Vec::new(), false),
    };
    unsupported_claims.dedup();

    if critic_quarantined && !tags.iter().any(|t| t == "critic-quarantined") {
        tags.push("critic-quarantined".to_string());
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
    .with_trust(
        SourceTrust::CuratedWiki,
        if critic_quarantined { 0.35 } else { 0.90 },
    );

    let wiki_id = store.insert_raw_node(draft);
    if critic_quarantined && let Some(node) = store.node_mut(wiki_id) {
        node.status = NodeStatus::Disputed;
    }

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
            "Filed synthesis for '{}' as {} grounded in {} evidence nodes (faithfulness={:.2}, quarantined={})",
            req.query, wiki_id, evidence_links, faithfulness_score, critic_quarantined
        ),
    );

    Ok(FileBackOutcome {
        wiki_node_id: wiki_id,
        evidence_links,
        faithfulness_score,
        unsupported_claims,
        critic_quarantined,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::retain_node;
    use crate::model::ClaimKey;

    #[test]
    fn faithfulness_critic_gate_accepts_grounded_and_quarantines_contradicting_synthesis() {
        let mut store = HypergraphStore::new();
        let f1 = retain_node(
            &mut store,
            NodeDraft::new(
                NodeKind::Fact,
                "WAL Port Config",
                "Storage replication server listens on port 7443 with CRC32C checksums.",
                Timestamp(10),
            )
            .with_claim(ClaimKey::new("storage", "replication_port", "prod", "7443"))
            .with_trust(SourceTrust::HumanSpec, 0.95),
        )
        .expect("retain f1")
        .node_id;

        let ok = file_back_synthesis(
            &mut store,
            FileBackRequest {
                title: "Grounded Replication Summary".to_string(),
                query: "replication port".to_string(),
                digest: "Replication uses port 7443.".to_string(),
                synthesis: "Storage replication server listens on port 7443 with CRC32C checksums."
                    .to_string(),
                cited_nodes: vec![f1],
                tags: vec!["storage".to_string()],
                timestamp: Timestamp(20),
            },
        )
        .expect("grounded file_back");
        assert!(!ok.critic_quarantined);
        assert!(ok.faithfulness_score >= 0.95);
        assert_eq!(
            store.node(ok.wiki_node_id).unwrap().status,
            NodeStatus::Active
        );

        let bad = file_back_synthesis(
            &mut store,
            FileBackRequest {
                title: "Hallucinated Replication Summary".to_string(),
                query: "replication port".to_string(),
                digest: "Hallucinated port 9999.".to_string(),
                synthesis: "Storage replication server listens on port 9999 with CRC32C checksums."
                    .to_string(),
                cited_nodes: vec![f1],
                tags: vec!["storage".to_string()],
                timestamp: Timestamp(30),
            },
        )
        .expect("quarantined file_back");
        assert!(bad.critic_quarantined);
        assert_ne!(bad.unsupported_claims.len(), 0);
        assert_eq!(
            store.node(bad.wiki_node_id).unwrap().status,
            NodeStatus::Disputed
        );
    }
}
