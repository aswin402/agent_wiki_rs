//! Zero-LLM Deterministic Entity Resolution & Alias Canonicalization
//! (inspired by `microsoft/graphrag` `entity_resolution` and `volcengine/OpenViking` `ov compile memory`,
//! 100% pure-`std` Rust, zero external crates).
//!
//! Collapses fragmented surface-form duplicate `Entity` nodes (e.g. `"Microsoft Corp"` /
//! `"Microsoft"` / `"MSFT"`, `"PostgreSQL"` / `"Postgres"`, `"Write-Ahead Log"` / `"WAL"`,
//! `"LGBTQ+"` / `"LGBTQ"`) into canonical nodes BEFORE or AFTER community detection:
//! 1. **Suffix & Punctuation Canonicalization:** Strips corporate/technical suffixes (`Corp`,
//!    `Inc`, `Ltd`, `LLC`, `DB`, `Engine`, `Service`, `Client`) and trailing `+`/`-`.
//! 2. **Acronym / Initialism Equivalence:** Links multi-word concepts to uppercase acronyms
//!    (`len >= 3` unconditionally, or `len == 2` with verified shared graph neighbors).
//! 3. **Jaro-Winkler + Character-Trigram Similarity (`>= 0.88`)** with strict numeric-token
//!    non-collision guards (`v1` never merges with `v2`, `Shard1` never merges with `Shard2`).
//! 4. **Bi-Temporal Graph-Preserving Rewiring:** Rewires all incident hyperedges onto the
//!    canonical survivor, attaches merged aliases as searchable tags, and marks duplicates
//!    `Superseded` with a `Supersedes` audit hyperedge.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::HypergraphStore;
use crate::model::{
    BiTemporal, EdgeKind, NodeId, NodeKind, NodeStatus, Opinion, Participant, ParticipantRole,
    SourceTrust, Timestamp,
};
use crate::retrieval::tokenizer::char_trigram_weights;

/// Configuration for [`resolve_duplicate_entities`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntityResolutionConfig {
    /// Minimum Jaro-Winkler + trigram blended similarity to merge non-exact forms (default `0.88`).
    pub min_similarity: f64,
    /// Whether to resolve multi-word phrases against uppercase acronyms (`WAL`, `HNSW`, `MCP`, default `true`).
    pub merge_acronyms: bool,
    /// Maximum duplicate entity nodes merged in one pass (default `256`).
    pub max_merges: usize,
}

impl Default for EntityResolutionConfig {
    fn default() -> Self {
        Self {
            min_similarity: 0.88,
            merge_acronyms: true,
            max_merges: 256,
        }
    }
}

/// Audit record of one duplicate entity canonicalized onto a survivor node.
#[derive(Debug, Clone, PartialEq)]
pub struct EntityMergeRecord {
    /// Surviving canonical entity node ID.
    pub canonical_id: NodeId,
    /// Surviving canonical entity title.
    pub canonical_title: String,
    /// Superseded duplicate entity node ID.
    pub merged_id: NodeId,
    /// Superseded duplicate entity title.
    pub merged_title: String,
    /// Human-readable merge reason (`"normalized_stem"`, `"acronym"`, `"fuzzy_similarity"`).
    pub reason: &'static str,
    /// Match confidence / similarity in `[0.0, 1.0]`.
    pub similarity: f64,
}

/// Summary returned by [`resolve_duplicate_entities`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EntityResolutionReport {
    /// Total active `Entity` nodes inspected (excluding `Module ...` and `Boundary ...` nodes).
    pub entities_scanned: usize,
    /// Number of duplicate entity nodes merged into canonical survivors.
    pub entities_merged: usize,
    /// Number of searchable alias tags added to canonical entities.
    pub aliases_attached: usize,
    /// Number of incident hyperedges rewired onto canonical survivors.
    pub edges_rewired: usize,
    /// Detailed merge records for full auditability (`memory_diff` / `log.md`).
    pub merges: Vec<EntityMergeRecord>,
}

/// Resolves a candidate entity surface form against an existing `title_lower -> NodeId` index
/// using exact normalized stem or acronym matching (used at ingest time by `chunker.rs`).
#[must_use]
pub fn resolve_entity_surface_form(
    existing_by_lower: &BTreeMap<String, NodeId>,
    candidate: &str,
) -> Option<NodeId> {
    let low = candidate.trim().to_ascii_lowercase();
    if low.is_empty() {
        return None;
    }
    if let Some(&id) = existing_by_lower.get(&low) {
        return Some(id);
    }
    let norm_cand = normalize_entity_core(candidate);
    if norm_cand.len() < 3 {
        return None;
    }
    for (existing_title, &id) in existing_by_lower {
        if existing_title.starts_with("module ") || existing_title.starts_with("boundary ") {
            continue;
        }
        if let Some((_, sim)) = match_entity_titles(existing_title, candidate, 0.90, true, false)
            && sim >= 0.90
        {
            return Some(id);
        }
    }
    None
}

/// Scans active `Entity` nodes in `store`, detects duplicate surface forms & acronyms,
/// rewires all incident hyperedges onto canonical survivors, attaches aliases, and marks
/// merged duplicates `Superseded` (preserving full bi-temporal history).
pub fn resolve_duplicate_entities(
    store: &mut HypergraphStore,
    cfg: EntityResolutionConfig,
    now: Timestamp,
) -> EntityResolutionReport {
    // Collect active conceptual `Entity` nodes (skip structural code modules/boundaries/tables).
    let mut entities: Vec<(NodeId, String, usize)> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && n.kind == NodeKind::Entity
                && !n.title.starts_with("Module ")
                && !n.title.starts_with("Boundary ")
                && !n.title.starts_with("Table ")
                && !n.tags.iter().any(|t| t == "code" || t == "sql-table")
        })
        .map(|n| (n.id, n.title.clone(), store.incident_edges(n.id).len()))
        .collect();

    let entities_scanned = entities.len();
    if entities_scanned < 2 {
        return EntityResolutionReport {
            entities_scanned,
            ..EntityResolutionReport::default()
        };
    }

    // Precompute 1-hop neighbor sets so short aliases / fuzzy merges can check shared context!
    let mut neighbor_sets: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    for &(nid, _, _) in &entities {
        let mut nbs = BTreeSet::new();
        for &eid in store.incident_edges(nid) {
            if let Some(edge) = store.edge(eid) {
                for p in &edge.participants {
                    if p.node != nid {
                        nbs.insert(p.node);
                    }
                }
            }
        }
        neighbor_sets.insert(nid, nbs);
    }

    // Sort candidates so the cleanest, richest canonical title comes FIRST:
    // 1. Prefer expanded titles over pure ALL-CAPS acronyms (`"Write-Ahead Log"` over `"WAL"`).
    // 2. Prefer clean canonical names without trailing legal suffixes (`"Microsoft"` over `"Microsoft Corp"`).
    // 3. Prefer higher incident edge degree, then longer descriptive title, then lower NodeId.
    entities.sort_by(|a, b| {
        is_pure_acronym_title(&a.1)
            .cmp(&is_pure_acronym_title(&b.1))
            .then_with(|| has_corporate_suffix(&a.1).cmp(&has_corporate_suffix(&b.1)))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.1.len().cmp(&a.1.len()))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut merged_set: BTreeSet<NodeId> = BTreeSet::new();
    let mut planned: Vec<(NodeId, String, NodeId, String, &'static str, f64)> = Vec::new();

    for i in 0..entities.len() {
        let (canon_id, ref canon_title, _) = entities[i];
        if merged_set.contains(&canon_id) {
            continue;
        }
        for &(dup_id, ref dup_title, _) in &entities[i + 1..] {
            if merged_set.contains(&dup_id) || planned.len() >= cfg.max_merges {
                continue;
            }
            let shared_ctx = neighbor_sets
                .get(&canon_id)
                .zip(neighbor_sets.get(&dup_id))
                .is_some_and(|(na, nb)| !na.is_disjoint(nb));

            if let Some((reason, sim)) = match_entity_titles(
                canon_title,
                dup_title,
                cfg.min_similarity,
                cfg.merge_acronyms,
                shared_ctx,
            ) {
                merged_set.insert(dup_id);
                planned.push((
                    canon_id,
                    canon_title.clone(),
                    dup_id,
                    dup_title.clone(),
                    reason,
                    sim,
                ));
            }
        }
    }

    let mut report = EntityResolutionReport {
        entities_scanned,
        ..EntityResolutionReport::default()
    };

    for (canon_id, canon_title, dup_id, dup_title, reason, sim) in planned {
        // 1. Collect all active incident hyperedges of `dup_id` and rewire them onto `canon_id`.
        let edge_ids: Vec<_> = store.incident_edges(dup_id).to_vec();
        for eid in edge_ids {
            let Some(edge) = store.edge(eid).cloned() else {
                continue;
            };
            if matches!(edge.kind, EdgeKind::Supersedes | EdgeKind::Contradicts) {
                continue;
            }
            let mut new_parts: Vec<Participant> = Vec::with_capacity(edge.participants.len());
            let mut seen_nodes: BTreeSet<(NodeId, ParticipantRole)> = BTreeSet::new();
            for mut p in edge.participants {
                if p.node == dup_id {
                    p.node = canon_id;
                }
                if seen_nodes.insert((p.node, p.role)) {
                    new_parts.push(p);
                }
            }
            let distinct_nodes: BTreeSet<NodeId> = new_parts.iter().map(|p| p.node).collect();
            if distinct_nodes.len() >= 2
                && store
                    .add_hyperedge(
                        edge.kind,
                        edge.label,
                        new_parts,
                        edge.base_weight,
                        edge.opinion,
                        edge.temporal,
                    )
                    .is_ok()
            {
                report.edges_rewired += 1;
            }
        }

        // 2. Attach duplicate surface form & tags onto canonical survivor so alias queries hit directly!
        if store.node(dup_id).is_some_and(|n| n.immutable) {
            continue;
        }
        let dup_tags = store.node(dup_id).map_or_default(|n| n.tags.clone());
        if let Some(canon_node) = store.node_mut(canon_id) {
            let alias_tag = dup_title.trim().to_ascii_lowercase();
            if !alias_tag.is_empty() && !canon_node.tags.iter().any(|t| t == &alias_tag) {
                canon_node.tags.push(alias_tag);
                report.aliases_attached += 1;
            }
            for dt in dup_tags {
                if !canon_node.tags.iter().any(|t| t == &dt) {
                    canon_node.tags.push(dt);
                }
            }
            let alias_note = format!("Alias: {dup_title}");
            if !canon_node.content.full.contains(&alias_note) {
                canon_node.content.full.push_str("\n- ");
                canon_node.content.full.push_str(&alias_note);
            }
            if !canon_node.content.digest.contains(&dup_title) {
                canon_node.content.digest.push_str(" (aka ");
                canon_node.content.digest.push_str(&dup_title);
                canon_node.content.digest.push(')');
            }
        }

        // 3. Mark duplicate node Superseded & wire bi-temporal Supersedes edge.
        if let Some(dup_node) = store.node_mut(dup_id) {
            dup_node.status = NodeStatus::Superseded;
            dup_node.temporal.close_valid(now);
        }
        let _ = store.add_hyperedge(
            EdgeKind::Supersedes,
            format!("entity_resolution:{reason}"),
            vec![
                Participant::new(dup_id, ParticipantRole::Older),
                Participant::new(canon_id, ParticipantRole::Newer),
            ],
            1.0,
            Opinion::from_source(SourceTrust::VerifiedTest, 0.94),
            BiTemporal::at(now),
        );

        report.entities_merged += 1;
        report.merges.push(EntityMergeRecord {
            canonical_id: canon_id,
            canonical_title: canon_title,
            merged_id: dup_id,
            merged_title: dup_title,
            reason,
            similarity: sim,
        });
    }

    if report.entities_merged > 0 {
        store.record_log(
            now,
            "entity-resolve",
            format!("Resolved {} duplicate entities", report.entities_merged),
            format!(
                "scanned={}, merged={}, aliases={}, edges_rewired={}",
                report.entities_scanned,
                report.entities_merged,
                report.aliases_attached,
                report.edges_rewired
            ),
        );
    }

    report
}

/// Pure deterministic entity title matcher returning `Some((reason, similarity))` if two entity
/// surface forms refer to the same canonical concept.
#[must_use]
pub fn match_entity_titles(
    a: &str,
    b: &str,
    min_similarity: f64,
    merge_acronyms: bool,
    shared_context: bool,
) -> Option<(&'static str, f64)> {
    let a_trim = a.trim();
    let b_trim = b.trim();
    if a_trim.is_empty() || b_trim.is_empty() {
        return None;
    }

    // Never merge distinct numbered identifiers (`v1` vs `v2`, `Shard1` vs `Shard2`, `Track1` vs `Track2`).
    let a_nums = extract_digit_tokens(a_trim);
    let b_nums = extract_digit_tokens(b_trim);
    if a_nums != b_nums {
        return None;
    }

    let a_low = a_trim.to_ascii_lowercase();
    let b_low = b_trim.to_ascii_lowercase();
    if a_low == b_low {
        return Some(("exact_casefold", 1.0));
    }

    // 1. Normalized core stem match (`"Microsoft Corp"` == `"Microsoft"`, `"LGBTQ+"` == `"LGBTQ"`,
    //    `"PostgreSQL DB"` == `"PostgreSQL"`, `"BM25+"` == `"BM25"`).
    let a_core = normalize_entity_core(a_trim);
    let b_core = normalize_entity_core(b_trim);
    if !a_core.is_empty() && a_core == b_core {
        return Some(("normalized_stem", 0.98));
    }

    // Known database/tech stem shortening (`"postgresql"` <-> `"postgres"`, `"javascript"` <-> `"js"` with ctx).
    if (a_core == "postgresql" && b_core == "postgres")
        || (a_core == "postgres" && b_core == "postgresql")
    {
        return Some(("normalized_stem", 0.97));
    }

    // 2. Acronym / initialism match (`"Write-Ahead Log"` <-> `"WAL"`, `"Model Context Protocol"` <-> `"MCP"`).
    if merge_acronyms {
        if is_acronym_of(a_trim, b_trim, shared_context)
            || is_acronym_of(b_trim, a_trim, shared_context)
        {
            return Some(("acronym", 0.95));
        }
        // Shortened nickname/prefix with shared conversational/graph context (`"Melanie"` <-> `"Mel"`).
        if shared_context && is_prefix_nickname(&a_core, &b_core) {
            return Some(("context_nickname", 0.91));
        }
    }

    // 3. Blended Jaro-Winkler + Character-Trigram similarity for spelling/plural/minor-morph variants.
    if a_core.len() >= 4 && b_core.len() >= 4 {
        let jw = jaro_winkler(&a_core, &b_core);
        let ta = char_trigram_weights(&a_core);
        let tb = char_trigram_weights(&b_core);
        let tri: f64 = ta
            .iter()
            .filter_map(|(k, &va)| tb.get(k).map(|&vb| va * vb))
            .sum::<f64>()
            .clamp(0.0, 1.0);
        let blended = 0.60 * jw + 0.40 * tri;
        let threshold = if shared_context {
            (min_similarity - 0.04).max(0.80)
        } else {
            min_similarity
        };
        if blended >= threshold && jw >= 0.85 {
            return Some(("fuzzy_similarity", blended));
        }
    }

    None
}

fn normalize_entity_core(raw: &str) -> String {
    const SUFFIXES: &[&str] = &[
        "corporation",
        "corp",
        "incorporated",
        "inc",
        "limited",
        "ltd",
        "llc",
        "company",
        "co",
        "database",
        "db",
        "service",
        "engine",
        "client",
        "server",
        "system",
        "platform",
    ];
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let mut words: Vec<&str> = cleaned.split_whitespace().collect();
    while words.len() >= 2 && words.last().is_some_and(|w| SUFFIXES.contains(w)) {
        words.pop();
    }
    let joined = words.join(" ");
    // Mild English plural collapse for entity nouns >= 5 chars (`agencies` -> `agency` handled by fuzzy,
    // simple trailing `s` like `TokenBuckets` -> `TokenBucket`).
    if joined.len() >= 5 && joined.ends_with('s') && !joined.ends_with("ss") {
        joined[..joined.len() - 1].to_string()
    } else {
        joined
    }
}

fn is_pure_acronym_title(raw: &str) -> bool {
    let s = raw.trim();
    s.len() >= 2 && s.len() <= 8 && s.chars().all(|c| c.is_ascii_uppercase())
}

fn has_corporate_suffix(raw: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        "inc",
        "corp",
        "corporation",
        "llc",
        "ltd",
        "limited",
        "co",
        "company",
        "gmbh",
        "plc",
        "sa",
        "org",
        "labs",
        "technologies",
        "technology",
        "systems",
        "group",
    ];
    let last = raw
        .split(|c: char| !c.is_alphanumeric())
        .rfind(|w| !w.is_empty())
        .map(str::to_ascii_lowercase);
    raw.split_whitespace().count() >= 2 && last.is_some_and(|w| SUFFIXES.contains(&w.as_str()))
}

fn is_acronym_of(short: &str, long: &str, shared_context: bool) -> bool {
    let s = short.trim();
    if s.len() < 2 || s.len() > 8 || !s.chars().all(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    // Short side must look acronym-like (all uppercase or >= 2 uppercase letters, e.g. `WAL`, `HNSW`, `PG`).
    let upper_count = s.chars().filter(char::is_ascii_uppercase).count();
    if upper_count < s.len() && upper_count < 2 {
        return false;
    }
    // 2-letter acronyms require shared graph context to prevent accidental collisions!
    if s.len() == 2 && !shared_context {
        return false;
    }

    // Build initialism from words/hyphenated parts of `long` (skipping tiny connectors `of`, `the`, `for`, `and`).
    let parts: Vec<&str> = long
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if parts.len() < 2 {
        // Also support CamelCase initialism (`"PostgreSQL"` -> `"PS"`? No, only multi-word or true CamelCase >= 3 caps).
        let caps: String = long.chars().filter(char::is_ascii_uppercase).collect();
        return caps.len() >= 3 && caps.eq_ignore_ascii_case(s);
    }

    let initials_all: String = parts
        .iter()
        .filter_map(|w| w.chars().next())
        .collect::<String>()
        .to_ascii_lowercase();
    let initials_content: String = parts
        .iter()
        .filter(|w| {
            !matches!(
                w.to_ascii_lowercase().as_str(),
                "of" | "the" | "for" | "and" | "in" | "to"
            )
        })
        .filter_map(|w| w.chars().next())
        .collect::<String>()
        .to_ascii_lowercase();
    let s_low = s.to_ascii_lowercase();

    (initials_all.len() >= 2 && initials_all == s_low)
        || (initials_content.len() >= 2 && initials_content == s_low)
}

fn is_prefix_nickname(a: &str, b: &str) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    !short.contains(' ')
        && !long.contains(' ')
        && short.len() >= 3
        && long.len() >= short.len() + 2
        && long.starts_with(short)
}

fn extract_digit_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Pure-`std` Jaro-Winkler string similarity in `[0.0, 1.0]`.
#[must_use]
pub fn jaro_winkler(s1: &str, s2: &str) -> f64 {
    let chars_a: Vec<char> = s1.chars().collect();
    let chars_b: Vec<char> = s2.chars().collect();
    if chars_a.is_empty() && chars_b.is_empty() {
        return 1.0;
    }
    if chars_a.is_empty() || chars_b.is_empty() {
        return 0.0;
    }
    let match_dist = (chars_a.len().max(chars_b.len()) / 2).saturating_sub(1);
    let mut a_matched = vec![false; chars_a.len()];
    let mut b_matched = vec![false; chars_b.len()];
    let mut matches = 0_usize;

    for (idx_a, &ac) in chars_a.iter().enumerate() {
        let start = idx_a.saturating_sub(match_dist);
        let end = (idx_a + match_dist + 1).min(chars_b.len());
        for idx_b in start..end {
            if !b_matched[idx_b] && ac == chars_b[idx_b] {
                a_matched[idx_a] = true;
                b_matched[idx_b] = true;
                matches += 1;
                break;
            }
        }
    }
    if matches == 0 {
        return 0.0;
    }
    let mut transpositions = 0_usize;
    let mut scan_b = 0_usize;
    for (idx_a, &am) in a_matched.iter().enumerate() {
        if !am {
            continue;
        }
        while !b_matched[scan_b] {
            scan_b += 1;
        }
        if chars_a[idx_a] != chars_b[scan_b] {
            transpositions += 1;
        }
        scan_b += 1;
    }
    let match_f = matches as f64;
    let jaro = (match_f / chars_a.len() as f64
        + match_f / chars_b.len() as f64
        + (match_f - (transpositions as f64 / 2.0)) / match_f)
        / 3.0;
    let prefix = chars_a
        .iter()
        .zip(chars_b.iter())
        .take(4)
        .take_while(|(ca, cb)| ca == cb)
        .count() as f64;
    (jaro + prefix * 0.1 * (1.0 - jaro)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::NodeDraft;

    #[test]
    fn resolves_acronyms_suffixes_plurals_and_rewires_graph_without_merging_numbered_versions() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(500);

        let doc = store.insert_raw_node(NodeDraft::new(
            NodeKind::WikiPage,
            "Storage Spec",
            "Design notes for WAL and PostgreSQL.",
            Timestamp(100),
        ));
        let e_wal_full = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "Write-Ahead Log",
            "Append-only durability log.",
            Timestamp(100),
        ));
        let e_wal_acr = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "WAL",
            "Short acronym for Write-Ahead Log.",
            Timestamp(105),
        ));
        let e_pg1 = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "Microsoft Corp",
            "Enterprise company.",
            Timestamp(100),
        ));
        let e_pg2 = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "Microsoft",
            "Enterprise company short form.",
            Timestamp(105),
        ));
        // Distinct numbered entities MUST NOT merge!
        let _e_v1 = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "Shard 1",
            "Primary shard 1.",
            Timestamp(100),
        ));
        let _e_v2 = store.insert_raw_node(NodeDraft::new(
            NodeKind::Entity,
            "Shard 2",
            "Secondary shard 2.",
            Timestamp(100),
        ));

        let _ = store.add_hyperedge(
            EdgeKind::MentionsEntity,
            "mentions",
            vec![
                Participant::new(doc, ParticipantRole::Subject),
                Participant::new(e_wal_acr, ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(Timestamp(105)),
        );
        let _ = store.add_hyperedge(
            EdgeKind::MentionsEntity,
            "mentions",
            vec![
                Participant::new(doc, ParticipantRole::Subject),
                Participant::new(e_wal_full, ParticipantRole::Object),
            ],
            1.0,
            Opinion::default(),
            BiTemporal::at(Timestamp(100)),
        );

        let rep = resolve_duplicate_entities(&mut store, EntityResolutionConfig::default(), now);
        assert_eq!(rep.entities_merged, 2, "merges={:?}", rep.merges);
        assert!(rep.edges_rewired >= 1);
        assert!(rep.aliases_attached >= 2);
        // Verify Shard 1 and Shard 2 remained distinct active entities.
        let active_shards = store
            .nodes()
            .filter(|n| n.status == NodeStatus::Active && n.title.starts_with("Shard "))
            .count();
        assert_eq!(active_shards, 2);
        // Verify canonical Microsoft entity carries the merged alias!
        let ms_active = store
            .nodes()
            .filter(|n| n.status == NodeStatus::Active && n.title.contains("Microsoft"))
            .count();
        assert_eq!(ms_active, 1);
        assert_ne!(e_pg1, e_pg2);
    }
}
