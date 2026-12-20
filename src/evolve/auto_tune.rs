//! Zero-LLM Corpus-Adaptive Auto-Tuning (`microsoft/graphrag` `prompt-tune --discover-entity-types`
//! re-imagined in 100% pure-`std` Rust, zero external crates, zero LLM calls).
//!
//! Samples the synced hypergraph to automatically adapt the engine to any repository or domain:
//! 1. **Corpus Hub Stopwords:** Discovers ultra-frequent domain-ubiquitous words (`df >= 28%`)
//!    so generic corpus words (e.g. `"agent"`/`"wiki"` or `"patient"`/`"clinic"`) never pollute
//!    `MentionsEntity` edges as noisy super-hubs.
//! 2. **Domain Entity-Type & Taxonomy Bootstrap (`OntologySchema`):** Clusters subsystem/tag
//!    co-occurrences to auto-discover `is_a` concept hierarchies (`hnsw -> retrieval`, `wal -> storage`).
//! 3. **Acronym & Alias Discovery:** Detects duplicate surface forms across active entities via
//!    [`match_entity_titles`] (e.g. `WAL` ↔ `Write-Ahead Log`, `Microsoft Corp` ↔ `Microsoft`).
//! 4. **Adaptive Retrieval Profile:** Computes corpus statistics (code ratio, graph density,
//!    avg tokens, node scale) to recommend tuned `relevance_budget_q`, `hnsw_ef_search`, and
//!    `GraphRagMode` defaults.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::{
    CorpusProfile, EntityResolutionConfig, HypergraphStore, match_entity_titles,
    resolve_duplicate_entities,
};
use crate::model::{NodeKind, NodeStatus, OntologySchema, OntologyType, Timestamp};
use crate::retrieval::tokenizer::for_each_token;

/// Configuration for [`auto_tune_corpus`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoTuneConfig {
    /// Minimum document-frequency fraction `[0.15, 0.80]` to flag a corpus hub stopword (default `0.28`).
    pub hub_stopword_df_ratio: f64,
    /// Maximum corpus hub stopwords reported (default `24`).
    pub max_hub_stopwords: usize,
    /// Maximum domain entity types / tag categories discovered (default `16`).
    pub max_entity_types: usize,
    /// When `true`, installs newly discovered `is_a` ontology links (non-destructively) and
    /// runs deterministic entity resolution on `store`.
    pub apply_to_store: bool,
}

impl Default for AutoTuneConfig {
    fn default() -> Self {
        Self {
            hub_stopword_df_ratio: 0.28,
            max_hub_stopwords: 24,
            max_entity_types: 16,
            apply_to_store: false,
        }
    }
}

/// Recommended corpus-adaptive retrieval & indexing hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct RecommendedRetrievalProfile {
    /// Detected corpus archetype (`"codebase"`, `"conversational"`, `"knowledge_base"`, `"hybrid"`).
    pub corpus_archetype: &'static str,
    /// Recommended `LazyGraphRAG` relevance-test budget `q`.
    pub recommended_relevance_budget_q: usize,
    /// Recommended HNSW `ef_search` beam width.
    pub recommended_hnsw_ef_search: usize,
    /// Recommended `Block-Max WAND` engagement threshold flag.
    pub block_max_wand_active: bool,
    /// Fraction of active nodes tagged as source code (`[0.0, 1.0]`).
    pub code_node_ratio: f64,
    /// Mean incident hyperedge degree per active node.
    pub mean_degree: f64,
}

/// Complete audit output returned by [`auto_tune_corpus`].
#[derive(Debug, Clone, PartialEq)]
pub struct AutoTuneReport {
    /// Number of active nodes sampled.
    pub nodes_sampled: usize,
    /// Discovered corpus-specific hub stopwords `(token, doc_freq, df_ratio)`.
    pub hub_stopwords: Vec<(String, usize, f64)>,
    /// Discovered domain entity types / subsystem categories `(category, member_count)`.
    pub discovered_entity_types: Vec<(String, usize)>,
    /// Proposed or installed `(child, parent)` `is_a` ontology taxonomy edges.
    pub discovered_ontology_edges: Vec<(String, String)>,
    /// Proposed or merged `(alias, canonical, reason)` entity alias equivalences.
    pub discovered_aliases: Vec<(String, String, &'static str)>,
    /// Number of duplicate entities actually merged (when `apply_to_store = true`).
    pub entities_merged: usize,
    /// Recommended retrieval hyperparameter profile.
    pub profile: RecommendedRetrievalProfile,
    /// Human-readable Markdown summary report.
    pub markdown: String,
}

/// Runs pure-`std` zero-LLM corpus analysis & optional non-destructive tuning over `store`.
pub fn auto_tune_corpus(
    store: &mut HypergraphStore,
    cfg: AutoTuneConfig,
    now: Timestamp,
) -> AutoTuneReport {
    let active_nodes: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active)
        .collect();
    let n_active = active_nodes.len();
    if n_active == 0 {
        return AutoTuneReport {
            nodes_sampled: 0,
            hub_stopwords: Vec::new(),
            discovered_entity_types: Vec::new(),
            discovered_ontology_edges: Vec::new(),
            discovered_aliases: Vec::new(),
            entities_merged: 0,
            profile: RecommendedRetrievalProfile {
                corpus_archetype: "empty",
                recommended_relevance_budget_q: 32,
                recommended_hnsw_ef_search: 48,
                block_max_wand_active: false,
                code_node_ratio: 0.0,
                mean_degree: 0.0,
            },
            markdown: "# AgentWiki Auto-Tune Report\n\nStore is empty.\n".to_string(),
        };
    }

    // 1. Compute token document frequencies, tag frequencies, and corpus archetype metrics.
    let mut token_df: BTreeMap<String, usize> = BTreeMap::new();
    let mut tag_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut tag_cooccur: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut code_nodes = 0_usize;
    let mut turn_nodes = 0_usize;
    let mut total_degree = 0_usize;

    for node in &active_nodes {
        total_degree += store.incident_edges(node.id).len();
        if node.tags.iter().any(|t| t == "code") || node.source_loc.is_some() {
            code_nodes += 1;
        }
        if node.title.contains("(t=") {
            turn_nodes += 1;
        }

        let mut seen_toks: BTreeSet<String> = BTreeSet::new();
        for_each_token(&node.title, |t| {
            if t.len() >= 3 {
                seen_toks.insert(t.to_string());
            }
        });
        for_each_token(&node.content.digest, |t| {
            if t.len() >= 3 {
                seen_toks.insert(t.to_string());
            }
        });
        for tok in seen_toks {
            *token_df.entry(tok).or_insert(0) += 1;
        }

        let clean_tags: Vec<String> = node
            .tags
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| {
                t.len() >= 3
                    && !matches!(
                        t.as_str(),
                        "code"
                            | "rust"
                            | "python"
                            | "typescript"
                            | "javascript"
                            | "go"
                            | "java"
                            | "passage"
                            | "graph_rag"
                            | "auto_entity"
                            | "wiki"
                            | "raw"
                            | "fact"
                    )
            })
            .collect();
        for t in &clean_tags {
            *tag_counts.entry(t.clone()).or_insert(0) += 1;
        }
        for i in 0..clean_tags.len() {
            for j in (i + 1)..clean_tags.len() {
                let (a, b) = if clean_tags[i] <= clean_tags[j] {
                    (clean_tags[i].clone(), clean_tags[j].clone())
                } else {
                    (clean_tags[j].clone(), clean_tags[i].clone())
                };
                if a != b {
                    *tag_cooccur.entry((a, b)).or_insert(0) += 1;
                }
            }
        }
    }

    // 2. Discover corpus-specific hub stopwords (`df / n >= threshold`).
    let min_df = ((n_active as f64) * cfg.hub_stopword_df_ratio.clamp(0.15, 0.85))
        .ceil()
        .max(3.0) as usize;
    let mut hub_stopwords: Vec<(String, usize, f64)> = token_df
        .into_iter()
        .filter(|(_, df)| *df >= min_df)
        .map(|(tok, df)| (tok, df, df as f64 / n_active as f64))
        .collect();
    hub_stopwords.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hub_stopwords.truncate(cfg.max_hub_stopwords);

    // 3. Discover top domain entity types / subsystem categories & bootstrap `is_a` taxonomy!
    let mut discovered_entity_types: Vec<(String, usize)> = tag_counts
        .iter()
        .filter(|(_, c)| **c >= 2)
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    discovered_entity_types.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    discovered_entity_types.truncate(cfg.max_entity_types);

    // Infer directed `child is_a parent` edges when a rarer tag strongly co-occurs inside a
    // strictly broader parent tag (`cooccur(child, parent) >= 0.65 * count(child)` and
    // `count(parent) >= 1.5 * count(child)`).
    let mut discovered_ontology_edges: Vec<(String, String)> = Vec::new();
    for ((a, b), &co) in &tag_cooccur {
        let ca = tag_counts.get(a).copied().unwrap_or(0);
        let cb = tag_counts.get(b).copied().unwrap_or(0);
        if ca < 2 || cb < 2 || co < 2 {
            continue;
        }
        let (child, c_child, parent, c_parent) = if ca * 3 <= cb * 2 {
            (a, ca, b, cb)
        } else if cb * 3 <= ca * 2 {
            (b, cb, a, ca)
        } else {
            continue;
        };
        if co * 100 >= c_child * 65 && c_parent > c_child {
            let pair = (child.clone(), parent.clone());
            if !discovered_ontology_edges.contains(&pair) {
                discovered_ontology_edges.push(pair);
            }
        }
    }
    discovered_ontology_edges.sort();
    discovered_ontology_edges.truncate(24);

    // 4. Discover duplicate/acronym entity aliases across conceptual Entity nodes.
    let mut ent_titles: Vec<String> = active_nodes
        .iter()
        .filter(|n| {
            n.kind == NodeKind::Entity
                && !n.title.starts_with("Module ")
                && !n.title.starts_with("Boundary ")
                && !n.tags.iter().any(|t| t == "code")
        })
        .map(|n| n.title.clone())
        .collect();
    ent_titles.sort();
    ent_titles.dedup();
    let mut discovered_aliases: Vec<(String, String, &'static str)> = Vec::new();
    for i in 0..ent_titles.len().min(200) {
        for j in (i + 1)..ent_titles.len().min(200) {
            if let Some((reason, _)) =
                match_entity_titles(&ent_titles[i], &ent_titles[j], 0.88, true, false)
            {
                let (alias, canon) = if ent_titles[i].len() <= ent_titles[j].len() {
                    (ent_titles[i].clone(), ent_titles[j].clone())
                } else {
                    (ent_titles[j].clone(), ent_titles[i].clone())
                };
                discovered_aliases.push((alias, canon, reason));
                if discovered_aliases.len() >= 32 {
                    break;
                }
            }
        }
        if discovered_aliases.len() >= 32 {
            break;
        }
    }

    // 5. Compute corpus archetype & adaptive retrieval profile.
    let code_node_ratio = code_nodes as f64 / n_active as f64;
    let turn_ratio = turn_nodes as f64 / n_active as f64;
    let mean_degree = total_degree as f64 / n_active as f64;
    let corpus_archetype = if code_node_ratio >= 0.50 {
        "codebase"
    } else if turn_ratio >= 0.50 {
        "conversational"
    } else if code_node_ratio >= 0.15 {
        "hybrid"
    } else {
        "knowledge_base"
    };
    let recommended_relevance_budget_q = if n_active >= 2_000 {
        96
    } else if n_active >= 500 {
        64
    } else {
        36
    };
    let recommended_hnsw_ef_search = if n_active >= 5_000 { 64 } else { 48 };
    let profile = RecommendedRetrievalProfile {
        corpus_archetype,
        recommended_relevance_budget_q,
        recommended_hnsw_ef_search,
        block_max_wand_active: n_active >= 2_048,
        code_node_ratio,
        mean_degree,
    };

    // 6. Optionally apply non-destructive ontology bootstrap, persisted `CorpusProfile`
    //    (live hub-stopword suppression + budget-`q` + HNSW `ef_search`), and entity resolution.
    let mut entities_merged = 0_usize;
    if cfg.apply_to_store {
        if !discovered_ontology_edges.is_empty() {
            let mut ont: OntologySchema = store.ontology().clone();
            if ont.name.is_empty() {
                ont.name = format!("auto_tuned_{corpus_archetype}");
            }
            for (child, parent) in &discovered_ontology_edges {
                ont.add_type(OntologyType::new(
                    parent,
                    None::<&str>,
                    format!("Auto-discovered category `{parent}`"),
                ));
                ont.add_type(OntologyType::new(
                    child,
                    Some(parent.as_str()),
                    format!("Auto-discovered subtype `{child}` of `{parent}`"),
                ));
            }
            store.set_ontology(ont);
        }
        let installed_profile = CorpusProfile {
            hub_stopwords: hub_stopwords.iter().map(|(t, _, _)| t.clone()).collect(),
            recommended_relevance_budget_q: profile.recommended_relevance_budget_q,
            recommended_hnsw_ef_search: profile.recommended_hnsw_ef_search,
            corpus_archetype: profile.corpus_archetype.to_string(),
        };
        store.set_corpus_profile(installed_profile);
        let er = resolve_duplicate_entities(store, EntityResolutionConfig::default(), now);
        entities_merged = er.entities_merged;
        store.record_log(
            now,
            "auto-tune",
            format!("Corpus auto-tuned ({corpus_archetype})"),
            format!(
                "nodes={n_active}, hub_stops={}, types={}, ont_edges={}, aliases_merged={entities_merged}",
                hub_stopwords.len(),
                discovered_entity_types.len(),
                discovered_ontology_edges.len()
            ),
        );
    }

    let mut markdown = format!(
        "# AgentWiki Zero-LLM Corpus Auto-Tune Report\n\n\
         - **Nodes Sampled:** {n_active} | **Archetype:** `{}` (code={:.0}%, mean_deg={:.2})\n\
         - **Recommended Profile:** `relevance_budget_q={}`, `hnsw_ef_search={}`, `block_max_wand={}`\n",
        profile.corpus_archetype,
        profile.code_node_ratio * 100.0,
        profile.mean_degree,
        profile.recommended_relevance_budget_q,
        profile.recommended_hnsw_ef_search,
        profile.block_max_wand_active
    );
    if !hub_stopwords.is_empty() {
        let stops: Vec<String> = hub_stopwords
            .iter()
            .take(12)
            .map(|(t, _, r)| format!("`{t}` ({:.0}%)", r * 100.0))
            .collect();
        let _ = writeln!(markdown, "- **Corpus Hub Stopwords:** {}", stops.join(", "));
    }
    if !discovered_entity_types.is_empty() {
        let types: Vec<String> = discovered_entity_types
            .iter()
            .take(10)
            .map(|(t, c)| format!("`{t}` ({c})"))
            .collect();
        let _ = writeln!(
            markdown,
            "- **Discovered Entity Categories:** {}",
            types.join(", ")
        );
    }
    if !discovered_ontology_edges.is_empty() {
        let edges: Vec<String> = discovered_ontology_edges
            .iter()
            .take(10)
            .map(|(c, p)| format!("`{c}` is_a `{p}`"))
            .collect();
        let _ = writeln!(
            markdown,
            "- **Auto-Bootstrapped Ontology (`is_a`):** {}",
            edges.join(", ")
        );
    }
    if !discovered_aliases.is_empty() {
        let aliases: Vec<String> = discovered_aliases
            .iter()
            .take(8)
            .map(|(a, c, r)| format!("`{a}` -> `{c}` ({r})"))
            .collect();
        let _ = writeln!(
            markdown,
            "- **Entity Alias Candidates:** {} (merged={entities_merged})",
            aliases.join(", ")
        );
    }

    AutoTuneReport {
        nodes_sampled: n_active,
        hub_stopwords,
        discovered_entity_types,
        discovered_ontology_edges,
        discovered_aliases,
        entities_merged,
        profile,
        markdown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::NodeDraft;

    #[test]
    fn auto_tune_discovers_hub_stopwords_ontology_hierarchy_and_aliases_zero_llm() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(500);

        for i in 0..6_u64 {
            let mut tags = vec!["retrieval".to_string()];
            if i < 3 {
                tags.push("hnsw".to_string());
            }
            let _ = store.insert_raw_node(
                NodeDraft::new(
                    NodeKind::WikiPage,
                    format!("AcmeCorp Retrieval Spec {i}"),
                    format!("AcmeCorp internal platform retrieval note {i} using HNSW index."),
                    Timestamp(100 + i),
                )
                .with_tags(tags),
            );
        }
        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "Write-Ahead Log",
            "Durable log.",
            Timestamp(120),
        ));
        let _ = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "WAL",
            "Short acronym.",
            Timestamp(121),
        ));

        let rep = auto_tune_corpus(
            &mut store,
            AutoTuneConfig {
                apply_to_store: true,
                ..AutoTuneConfig::default()
            },
            now,
        );
        assert!(
            rep.hub_stopwords
                .iter()
                .any(|(t, _, _)| t.contains("acmecorp") || t.contains("retriev")),
            "stops={:?}",
            rep.hub_stopwords
        );
        assert!(
            rep.discovered_ontology_edges
                .contains(&("hnsw".to_string(), "retrieval".to_string())),
            "ont={:?}",
            rep.discovered_ontology_edges
        );
        assert_eq!(rep.entities_merged, 1);
        assert!(!store.ontology().is_empty());
    }
}
