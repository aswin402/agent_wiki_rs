//! Structure-Aware Contextual Document Chunker & Zero-LLM Bipartite Passage↔Entity
//! Graph Builder (`HippoRAG 2` + `Anthropic Contextual Retrieval` + `LazyGraphRAG` +
//! `LinearRAG`, pure `std` Rust).
//!
//! Solves two fundamental weaknesses of monolithic wiki ingestion and naive RAG chunking:
//! 1. **Long-Document Contextual Chunking:** Splits long Markdown/RFC/design specs along
//!    heading & paragraph boundaries without tearing fenced code blocks, automatically
//!    prepending zero-LLM structural breadcrumbs (`[Doc Title > H2 > H3]`) so isolated
//!    passages never lose subject/section context.
//! 2. **Zero-LLM Bipartite Tri-Graph (`Passages <-> Entities <-> Docs`):** Deterministically
//!    extracts technical identifiers, backticked symbols, `[[wikilinks]]`, acronyms, and
//!    proper noun phrases and wires $n$-ary [`EdgeKind::MentionsEntity`] hyperedges,
//!    [`EdgeKind::ContainsPassage`] hierarchy edges, and [`EdgeKind::NextPassage`] reading-order
//!    chains — unifying cross-document entity resolution at linear $O(N)$ cost with zero LLM calls.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::Result;
use crate::graph::{HypergraphStore, resolve_entity_surface_form, retain_node};
use crate::model::node::estimate_tokens;
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

/// Configuration controlling structural contextual chunking & entity graph extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkerConfig {
    /// Preferred passage size in estimated tokens (default `220`).
    pub target_tokens: usize,
    /// Hard upper bound per passage before splitting by paragraph/sentence (default `340`).
    pub max_tokens: usize,
    /// Trailing sentences carried over into the next passage for boundary continuity (default `1`).
    pub overlap_sentences: usize,
    /// Documents shorter than this threshold stay as a single passage unless multi-sectioned (default `140`).
    pub min_doc_tokens_to_chunk: usize,
    /// Whether to extract technical entities & wire bipartite `MentionsEntity` hyperedges (default `true`).
    pub extract_entities: bool,
    /// Maximum distinct entities attached per passage (default `10`).
    pub max_entities_per_passage: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            target_tokens: 220,
            max_tokens: 340,
            overlap_sentences: 1,
            min_doc_tokens_to_chunk: 140,
            extract_entities: true,
            max_entities_per_passage: 10,
        }
    }
}

/// One structure-aware contextualized passage extracted from a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedPassage {
    /// Zero-based sequential passage index within the parent document.
    pub index: usize,
    /// Full structural section breadcrumb (`Doc Title > H2 > H3`).
    pub breadcrumb: String,
    /// Immediate section heading.
    pub heading: String,
    /// 1-indexed inclusive start line in source document.
    pub line_start: usize,
    /// 1-indexed inclusive end line in source document.
    pub line_end: usize,
    /// Original section/chunk prose text.
    pub raw_text: String,
    /// Contextualized text with `[Context: ...]` structural breadcrumb prepended.
    pub contextual_text: String,
    /// Deterministically extracted technical entities & proper noun concepts.
    pub entities: Vec<String>,
}

/// Summary returned by [`ingest_document_graph_rag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkIngestReport {
    /// Parent document `WikiPage` node ID.
    pub doc_node_id: NodeId,
    /// Ordered passage `RawSource` node IDs created.
    pub passage_ids: Vec<NodeId>,
    /// Resolved or newly created `Entity` node IDs linked across passages.
    pub entity_ids: Vec<NodeId>,
    /// Number of `ContainsPassage` + `MentionsEntity` bipartite hyperedges created.
    pub bipartite_edges_created: usize,
    /// Number of sequential `NextPassage` edges created.
    pub next_passage_edges_created: usize,
}

/// Splits a Markdown or plain-text document into heading-aware, context-enriched [`ExtractedPassage`]s
/// while keeping fenced code blocks intact.
#[must_use]
pub fn chunk_document_structurally(
    doc_title: &str,
    body: &str,
    cfg: ChunkerConfig,
) -> Vec<ExtractedPassage> {
    struct Section {
        breadcrumb: String,
        heading: String,
        blocks: Vec<(usize, usize, String)>, // (line_start, line_end, block_text)
    }

    let clean_title = if doc_title.trim().is_empty() {
        "Document"
    } else {
        doc_title.trim()
    };

    // 1. Parse document into heading-scoped sections preserving exact 1-based line spans
    //    and keeping fenced code blocks atomic.

    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut sections: Vec<Section> = Vec::new();
    let mut cur_heading = clean_title.to_string();
    let mut cur_breadcrumb = clean_title.to_string();
    let mut cur_blocks: Vec<(usize, usize, String)> = Vec::new();

    let mut buf = String::new();
    let mut buf_start = 1_usize;
    let mut in_fence = false;

    let flush_buf = |buf: &mut String,
                     buf_start: usize,
                     end_line: usize,
                     blocks: &mut Vec<(usize, usize, String)>| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            blocks.push((buf_start, end_line.max(buf_start), trimmed.to_string()));
        }
        buf.clear();
    };

    let lines: Vec<&str> = body.lines().collect();
    for (idx, &raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();

        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            if buf.is_empty() {
                buf_start = line_no;
            } else {
                buf.push('\n');
            }
            buf.push_str(raw_line);
            in_fence = !in_fence;
            continue;
        }

        if !in_fence && let Some((level, h_text)) = parse_markdown_heading(trimmed) {
            flush_buf(
                &mut buf,
                buf_start,
                line_no.saturating_sub(1),
                &mut cur_blocks,
            );
            if !cur_blocks.is_empty() {
                sections.push(Section {
                    breadcrumb: cur_breadcrumb.clone(),
                    heading: cur_heading.clone(),
                    blocks: std::mem::take(&mut cur_blocks),
                });
            }
            while heading_stack.last().is_some_and(|(lvl, _)| *lvl >= level) {
                heading_stack.pop();
            }
            heading_stack.push((level, h_text.clone()));
            cur_heading = h_text;
            let mut crumbs = vec![clean_title.to_string()];
            for (_, h) in &heading_stack {
                if !crumbs
                    .last()
                    .is_some_and(|prev| prev.eq_ignore_ascii_case(h))
                {
                    crumbs.push(h.clone());
                }
            }
            cur_breadcrumb = crumbs.join(" > ");
            buf_start = line_no + 1;
            continue;
        }

        if !in_fence && trimmed.is_empty() {
            flush_buf(
                &mut buf,
                buf_start,
                line_no.saturating_sub(1),
                &mut cur_blocks,
            );
            buf_start = line_no + 1;
            continue;
        }

        if buf.is_empty() {
            buf_start = line_no;
        } else {
            buf.push('\n');
        }
        buf.push_str(raw_line);
    }
    flush_buf(&mut buf, buf_start, lines.len().max(1), &mut cur_blocks);
    if !cur_blocks.is_empty() {
        sections.push(Section {
            breadcrumb: cur_breadcrumb,
            heading: cur_heading,
            blocks: cur_blocks,
        });
    }

    if sections.is_empty() {
        let trimmed = body.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let contextual_text = format!("[Context: {clean_title}]\n{trimmed}");
        let entities = if cfg.extract_entities {
            extract_prose_entities(&contextual_text, cfg.max_entities_per_passage)
        } else {
            Vec::new()
        };
        return vec![ExtractedPassage {
            index: 0,
            breadcrumb: clean_title.to_string(),
            heading: clean_title.to_string(),
            line_start: 1,
            line_end: lines.len().max(1),
            raw_text: trimmed.to_string(),
            contextual_text,
            entities,
        }];
    }

    // 2. Pack section blocks into target-sized contextual passages with optional sentence overlap.
    let target = cfg.target_tokens.max(40);
    let max_tok = cfg.max_tokens.max(target);
    let mut passages: Vec<ExtractedPassage> = Vec::new();

    // Fast path for very short single-section docs.
    if sections.len() == 1 && estimate_tokens(body) < cfg.min_doc_tokens_to_chunk {
        let sec = &sections[0];
        let raw_text: String = sec
            .blocks
            .iter()
            .map(|(_, _, t)| t.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let line_start = sec.blocks.first().map_or(1, |(s, _, _)| *s);
        let line_end = sec.blocks.last().map_or(1, |(_, e, _)| *e);
        let contextual_text = format!("[Context: {}]\n{}", sec.breadcrumb, raw_text);
        let entities = if cfg.extract_entities {
            extract_prose_entities(&contextual_text, cfg.max_entities_per_passage)
        } else {
            Vec::new()
        };
        return vec![ExtractedPassage {
            index: 0,
            breadcrumb: sec.breadcrumb.clone(),
            heading: sec.heading.clone(),
            line_start,
            line_end,
            raw_text,
            contextual_text,
            entities,
        }];
    }

    for sec in sections {
        // Expand oversized non-code paragraphs by sentence so no single block overflows `max_tok`.
        let mut atomic_units: Vec<(usize, usize, String)> = Vec::new();
        for (ls, le, txt) in sec.blocks {
            if estimate_tokens(&txt) <= max_tok || txt.contains("```") || txt.contains("~~~") {
                atomic_units.push((ls, le, txt));
            } else {
                for sent in split_sentences(&txt) {
                    if !sent.trim().is_empty() {
                        atomic_units.push((ls, le, sent));
                    }
                }
            }
        }

        let mut acc_parts: Vec<String> = Vec::new();
        let mut acc_tokens = 0_usize;
        let mut acc_start = 1_usize;
        let mut acc_end = 1_usize;

        let emit_passage = |passages: &mut Vec<ExtractedPassage>,
                            acc_parts: &mut Vec<String>,
                            acc_start: usize,
                            acc_end: usize| {
            if acc_parts.is_empty() {
                return;
            }
            let raw_text = acc_parts.join("\n\n");
            let contextual_text = format!("[Context: {}]\n{}", sec.breadcrumb, raw_text);
            let entities = if cfg.extract_entities {
                extract_prose_entities(&contextual_text, cfg.max_entities_per_passage)
            } else {
                Vec::new()
            };
            let idx = passages.len();
            passages.push(ExtractedPassage {
                index: idx,
                breadcrumb: sec.breadcrumb.clone(),
                heading: sec.heading.clone(),
                line_start: acc_start,
                line_end: acc_end,
                raw_text,
                contextual_text,
                entities,
            });
        };

        for (ls, le, unit) in atomic_units {
            let utok = estimate_tokens(&unit);
            if !acc_parts.is_empty() && acc_tokens + utok > target {
                let tail_overlap = if cfg.overlap_sentences > 0 {
                    acc_parts
                        .last()
                        .and_then(|last| trailing_sentences(last, cfg.overlap_sentences))
                } else {
                    None
                };
                emit_passage(&mut passages, &mut acc_parts, acc_start, acc_end);
                acc_parts.clear();
                acc_tokens = 0;
                if let Some(ov) = tail_overlap
                    && !ov.is_empty()
                    && estimate_tokens(&ov) + utok <= max_tok
                {
                    acc_tokens += estimate_tokens(&ov);
                    acc_parts.push(ov);
                }
                acc_start = ls;
            }
            if acc_parts.is_empty() {
                acc_start = ls;
            }
            acc_end = le;
            acc_tokens += utok;
            acc_parts.push(unit);
        }
        emit_passage(&mut passages, &mut acc_parts, acc_start, acc_end);
    }

    passages
}

/// Zero-LLM deterministic entity & technical concept extractor (`LazyGraphRAG` + `LinearRAG`).
///
/// Extracts backticked identifiers, `[[wikilinks]]`, `PascalCase`/`snake_case` symbols, technical
/// acronyms (`gRPC`, `OAuth2`, `TLS`, `MVCC`), and multi-word capitalized proper noun phrases
/// while filtering generic sentence-initial stopwords.
#[must_use]
pub fn extract_prose_entities(text: &str, max_entities: usize) -> Vec<String> {
    if max_entities == 0 || text.trim().is_empty() {
        return Vec::new();
    }

    // Map lowercase normalized key -> (canonical display name, priority score, frequency).
    let mut candidates: BTreeMap<String, (String, u32, u32)> = BTreeMap::new();
    let mut record = |raw: &str, weight: u32| {
        let cleaned = raw
            .trim()
            .trim_matches(|c: char| {
                matches!(
                    c,
                    '.' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '\'' | '`' | '*'
                )
            })
            .trim();
        if cleaned.len() < 2 || cleaned.len() > 64 {
            return;
        }
        let low = cleaned.to_ascii_lowercase();
        if is_generic_entity_stopword(&low) {
            return;
        }
        if cleaned
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == '-')
        {
            return;
        }
        let entry = candidates
            .entry(low)
            .or_insert_with(|| (cleaned.to_string(), weight, 0));
        entry.1 = entry.1.max(weight);
        entry.2 = entry.2.saturating_add(1);
    };

    // 1. Explicit [[wikilinks]].
    let mut rest = text;
    while let Some(start) = rest.find("[[") {
        let after = &rest[start + 2..];
        if let Some(end) = after.find("]]") {
            let link = after[..end].split('|').next().unwrap_or("").trim();
            if !link.is_empty() {
                record(link, 5);
            }
            rest = &after[end + 2..];
        } else {
            break;
        }
    }

    // 2. Inline backticked technical identifiers (`TokenCache`, `pg_bouncer`, `X-Request-Id`).
    let mut in_bt = false;
    let mut bt_buf = String::new();
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            continue;
        }
        for ch in line.chars() {
            if ch == '`' {
                if in_bt {
                    let s = bt_buf.trim();
                    if !s.is_empty() && !s.contains(' ') && s.len() <= 48 {
                        record(s, 4);
                    }
                    bt_buf.clear();
                }
                in_bt = !in_bt;
            } else if in_bt {
                bt_buf.push(ch);
            }
        }
        in_bt = false;
        bt_buf.clear();
    }

    // 3. Token-level scan for PascalCase, snake_case, acronyms, and multi-word Proper Noun Phrases.
    let mut in_code_fence = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence {
            continue;
        }
        // Strip leading `[Context: ...]` wrapper so breadcrumbs also contribute clean entities.
        let clean_line = t
            .strip_prefix("[Context:")
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(t);

        let words: Vec<&str> = clean_line.split_whitespace().collect();
        let mut i = 0_usize;
        while i < words.len() {
            let w_raw = words[i];
            let w = w_raw.trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != '+'
            });
            if w.is_empty() {
                i += 1;
                continue;
            }
            let prev_ends_sentence = i == 0
                || words[i - 1].ends_with('.')
                || words[i - 1].ends_with('!')
                || words[i - 1].ends_with('?')
                || words[i - 1].ends_with(':')
                || words[i - 1] == ">"
                || words[i - 1] == "-"
                || words[i - 1] == "*";

            // 3A. Multi-word Capitalized Proper Noun Phrases ("Stripe Webhook", "Tokyo Region", "Payment Gateway").
            if starts_with_upper_alpha(w) && !is_generic_entity_stopword(&w.to_ascii_lowercase()) {
                let mut j = i + 1;
                let mut phrase_words = vec![w];
                let mut ended = w_raw.ends_with('.')
                    || w_raw.ends_with(',')
                    || w_raw.ends_with(':')
                    || w_raw.ends_with(';');
                while !ended && j < words.len() && phrase_words.len() < 4 {
                    let nw_raw = words[j];
                    let nw = nw_raw.trim_matches(|c: char| {
                        !c.is_alphanumeric() && c != '_' && c != '-' && c != '/'
                    });
                    if nw.is_empty()
                        || !starts_with_upper_alpha(nw)
                        || is_generic_entity_stopword(&nw.to_ascii_lowercase())
                    {
                        break;
                    }
                    phrase_words.push(nw);
                    ended = nw_raw.ends_with('.')
                        || nw_raw.ends_with(',')
                        || nw_raw.ends_with(':')
                        || nw_raw.ends_with(';');
                    j += 1;
                }
                if phrase_words.len() >= 2 {
                    let phrase = phrase_words.join(" ");
                    record(&phrase, 4);
                    // Also record distinctive PascalCase/acronym sub-tokens inside the phrase.
                    for &pw in &phrase_words {
                        if is_pascal_or_camel(pw) || is_technical_acronym(pw) {
                            record(pw, 3);
                        }
                    }
                    i = j;
                    continue;
                }
            }

            // 3B. Single-token technical identifiers: PascalCase, camelCase, snake_case, acronyms, mid-sentence proper nouns.
            if is_pascal_or_camel(w) {
                record(w, 4);
            } else if is_snake_identifier(w) || is_technical_acronym(w) {
                record(w, 3);
            } else if !prev_ends_sentence
                && starts_with_upper_alpha(w)
                && w.len() >= 3
                && !is_generic_entity_stopword(&w.to_ascii_lowercase())
            {
                record(w, 2);
            }

            i += 1;
        }
    }

    // 3C. Zero-LLM `FastGraphRAG` / `LazyGraphRAG` multi-word lowercase domain noun-phrase
    //     extraction (captures lowercase technical concepts like `"write ahead log"`, `"rate limiter"`,
    //     `"connection pool"`, `"adoption agency"` missed by uppercase-only NER!).
    for phrase in extract_lowercase_noun_phrases(text, 3) {
        record(&phrase, 2);
    }

    let mut ranked: Vec<(String, u32, u32)> = candidates.into_values().collect();
    ranked.sort_by(|a, b| {
        (b.1 * 10 + b.2.min(10))
            .cmp(&(a.1 * 10 + a.2.min(10)))
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(max_entities);
    ranked.into_iter().map(|(name, _, _)| name).collect()
}

/// Ingests a document into `store` as a **Hybrid Graph+RAG Tri-Graph** (`WikiPage` document ->
/// contextualized `RawSource` passages -> shared cross-document `Entity` nodes via $n$-ary
/// [`EdgeKind::MentionsEntity`], [`EdgeKind::ContainsPassage`], and [`EdgeKind::NextPassage`] edges).
#[allow(clippy::too_many_arguments)]
pub fn ingest_document_graph_rag(
    store: &mut HypergraphStore,
    title: &str,
    body: &str,
    source_path: Option<&str>,
    tags: &[String],
    project_scope: Option<&str>,
    trust: SourceTrust,
    now: Timestamp,
    cfg: ChunkerConfig,
) -> Result<ChunkIngestReport> {
    // 1. Retain parent WikiPage document node.
    let mut doc_draft = NodeDraft::new(NodeKind::WikiPage, title, body, now)
        .with_trust(trust, 0.90)
        .with_tags(tags.iter().cloned());
    if let Some(sp) = source_path {
        doc_draft = doc_draft.with_source_loc(sp);
    }
    if let Some(ps) = project_scope {
        doc_draft = doc_draft.with_project_scope(ps);
    }
    let doc_node_id = retain_node(store, doc_draft)?.node_id;

    // 2. Build fast lookup of existing active Entities by normalized lowercase name for
    //    deterministic cross-document entity resolution.
    let mut entity_index: BTreeMap<String, NodeId> = BTreeMap::new();
    for node in store.nodes() {
        if node.kind == NodeKind::Entity && node.status == NodeStatus::Active {
            entity_index
                .entry(node.title.trim().to_ascii_lowercase())
                .or_insert(node.id);
        }
    }

    // 3. Extract contextual passages and wire the Bipartite Tri-Graph.
    //    Honor persisted `CorpusProfile::hub_stopwords` installed by `auto_tune_corpus --apply`
    //    so corpus-ubiquitous noise words never form super-hub Entity nodes!
    let hub_stopwords: BTreeSet<String> = store.corpus_profile().hub_stopwords.clone();
    let passages = chunk_document_structurally(title, body, cfg);
    let mut passage_ids: Vec<NodeId> = Vec::with_capacity(passages.len());
    let mut resolved_entities: BTreeSet<NodeId> = BTreeSet::new();
    let mut bipartite_edges_created = 0_usize;
    let mut next_passage_edges_created = 0_usize;

    for p in passages {
        let mut p_tags: Vec<String> = vec!["passage".to_string(), "graph_rag".to_string()];
        p_tags.extend(tags.iter().cloned());
        let p_title = format!("{} [§{}]", p.breadcrumb, p.index + 1);
        let mut p_draft = NodeDraft::new(NodeKind::RawSource, p_title, p.contextual_text, now)
            .with_trust(trust, 0.90)
            .with_tags(p_tags);
        if let Some(sp) = source_path {
            p_draft = p_draft.with_source_loc(format!("{sp}:{}-{}", p.line_start, p.line_end));
        }
        if let Some(ps) = project_scope {
            p_draft = p_draft.with_project_scope(ps);
        }
        let pid = retain_node(store, p_draft)?.node_id;
        passage_ids.push(pid);

        // Parent Doc -> Passage (`ContainsPassage`).
        let _ = store.add_hyperedge(
            EdgeKind::ContainsPassage,
            format!("contains_passage:{title}"),
            vec![
                Participant::new(doc_node_id, ParticipantRole::Subject),
                Participant::new(pid, ParticipantRole::Object),
            ],
            1.0,
            Opinion::from_source(trust, 0.95),
            BiTemporal::at(now),
        );
        bipartite_edges_created += 1;

        // Sequential reading chain (`NextPassage`).
        if passage_ids.len() >= 2 {
            let prev = passage_ids[passage_ids.len() - 2];
            let _ = store.add_hyperedge(
                EdgeKind::NextPassage,
                "next_passage",
                vec![
                    Participant::new(prev, ParticipantRole::Subject),
                    Participant::new(pid, ParticipantRole::Object),
                ],
                0.85,
                Opinion::from_source(trust, 0.95),
                BiTemporal::at(now),
            );
            next_passage_edges_created += 1;
        }

        // Bipartite n-ary `MentionsEntity` hyperedge linking Passage -> all extracted Entities!
        if !p.entities.is_empty() {
            let mut participants = vec![Participant::new(pid, ParticipantRole::Source)];
            let mut seen_eids = BTreeSet::new();
            for ent_name in &p.entities {
                let key = ent_name.trim().to_ascii_lowercase();
                if !hub_stopwords.is_empty()
                    && (hub_stopwords.contains(&key)
                        || key
                            .split(|c: char| !c.is_alphanumeric())
                            .filter(|w| !w.is_empty())
                            .all(|w| hub_stopwords.contains(w)))
                {
                    continue;
                }
                let eid =
                    if let Some(existing) = resolve_entity_surface_form(&entity_index, ent_name) {
                        existing
                    } else {
                        let mut e_tags: Vec<String> =
                            vec!["auto_entity".to_string(), "graph_rag".to_string()];
                        e_tags.extend(tags.iter().cloned());
                        let mut e_draft = NodeDraft::new(
                            NodeKind::Entity,
                            ent_name.clone(),
                            format!(
                                "Auto-extracted technical entity `{ent_name}` mentioned in `{}`.",
                                p.breadcrumb
                            ),
                            now,
                        )
                        .with_trust(trust, 0.82)
                        .with_tags(e_tags);
                        if let Some(ps) = project_scope {
                            e_draft = e_draft.with_project_scope(ps);
                        }
                        let created = retain_node(store, e_draft)?.node_id;
                        entity_index.insert(key, created);
                        created
                    };
                if seen_eids.insert(eid) {
                    resolved_entities.insert(eid);
                    participants.push(Participant::new(eid, ParticipantRole::Object));
                }
            }
            if participants.len() >= 2 {
                let _ = store.add_hyperedge(
                    EdgeKind::MentionsEntity,
                    format!("mentions:{}", p.heading),
                    participants,
                    1.2,
                    Opinion::from_source(trust, 0.88),
                    BiTemporal::at(now),
                );
                bipartite_edges_created += 1;
            }
        }
    }

    Ok(ChunkIngestReport {
        doc_node_id,
        passage_ids,
        entity_ids: resolved_entities.into_iter().collect(),
        bipartite_edges_created,
        next_passage_edges_created,
    })
}

fn parse_markdown_heading(trimmed: &str) -> Option<(usize, String)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
        let text = trimmed[hashes..].trim().trim_end_matches('#').trim();
        if !text.is_empty() {
            return Some((hashes, text.to_string()));
        }
    }
    None
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        cur.push(ch);
        let is_end =
            matches!(ch, '.' | '!' | '?') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if is_end && cur.trim().len() >= 20 {
            out.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn trailing_sentences(text: &str, count: usize) -> Option<String> {
    if count == 0 || text.contains("```") {
        return None;
    }
    let sents = split_sentences(text);
    if sents.len() <= 1 {
        return None;
    }
    let start = sents.len().saturating_sub(count);
    let joined = sents[start..].join(" ");
    if joined.len() <= 240 {
        Some(joined)
    } else {
        None
    }
}

fn starts_with_upper_alpha(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

/// Zero-LLM `FastGraphRAG` / `LazyGraphRAG` lowercase multi-word technical/domain noun-phrase
/// extractor (e.g. `"connection pool"`, `"write ahead log"`, `"rate limiter"`, `"adoption agency"`).
///
/// Scans prose outside fenced code blocks for contiguous 2-word noun/compound phrases where
/// neither word is a stopword/verb/filler and at least one word is a concrete domain term (`>= 5`
/// chars), deduplicated and scored by frequency + specificity.
fn extract_lowercase_noun_phrases(text: &str, max_phrases: usize) -> Vec<String> {
    if max_phrases == 0 {
        return Vec::new();
    }
    let mut freq: BTreeMap<String, usize> = BTreeMap::new();
    let mut in_fence = false;

    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || t.starts_with("[Context:") || t.starts_with('#') {
            continue;
        }
        let words: Vec<&str> = t.split_whitespace().collect();
        for win in words.windows(2) {
            let w0_raw = win[0];
            let w1_raw = win[1];
            // Never span across punctuation boundaries!
            if w0_raw.ends_with(['.', ',', ';', ':', '!', '?', ')', ']']) {
                continue;
            }
            let w0 = w0_raw.trim_matches(|c: char| !c.is_ascii_alphabetic());
            let w1 = w1_raw.trim_matches(|c: char| !c.is_ascii_alphabetic());
            if w0.len() < 4
                || w1.len() < 4
                || !w0.chars().all(|c| c.is_ascii_lowercase())
                || !w1.chars().all(|c| c.is_ascii_lowercase())
            {
                continue;
            }
            if is_phrase_non_noun_stopword(w0) || is_phrase_non_noun_stopword(w1) {
                continue;
            }
            if w0 == w1 || (w0.len() < 5 && w1.len() < 5) {
                continue;
            }
            let phrase = format!("{w0} {w1}");
            *freq.entry(phrase).or_insert(0) += 1;
        }
    }

    let mut ranked: Vec<(String, usize)> = freq
        .into_iter()
        .filter(|(p, c)| *c >= 2 || p.len() >= 13)
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.0.len().cmp(&a.0.len()))
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(max_phrases);
    ranked.into_iter().map(|(p, _)| p).collect()
}

fn is_phrase_non_noun_stopword(w: &str) -> bool {
    is_generic_entity_stopword(w)
        || matches!(
            w,
            "have"
                | "been"
                | "were"
                | "will"
                | "would"
                | "could"
                | "should"
                | "must"
                | "does"
                | "using"
                | "used"
                | "uses"
                | "make"
                | "makes"
                | "made"
                | "also"
                | "just"
                | "only"
                | "more"
                | "most"
                | "some"
                | "many"
                | "much"
                | "such"
                | "very"
                | "then"
                | "than"
                | "them"
                | "they"
                | "their"
                | "there"
                | "here"
                | "each"
                | "both"
                | "into"
                | "onto"
                | "about"
                | "above"
                | "below"
                | "other"
                | "first"
                | "second"
                | "every"
                | "still"
                | "never"
                | "always"
                | "often"
                | "without"
                | "within"
                | "across"
                | "between"
                | "against"
                | "provide"
                | "provides"
                | "support"
                | "supports"
                | "require"
                | "requires"
                | "include"
                | "includes"
                | "ensure"
                | "ensures"
                | "return"
                | "returns"
                | "allows"
                | "allow"
                | "avoid"
                | "avoids"
                | "handles"
                | "handle"
                | "keeps"
                | "keep"
                | "runs"
                | "running"
                | "works"
                | "working"
                | "needs"
                | "need"
                | "want"
                | "wants"
                | "going"
                | "really"
                | "actually"
                | "currently"
                | "previously"
        )
}

fn is_pascal_or_camel(w: &str) -> bool {
    if w.len() < 4 || !w.chars().all(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    let has_lower = w.chars().any(|c| c.is_ascii_lowercase());
    let internal_upper = w.chars().skip(1).any(|c| c.is_ascii_uppercase());
    has_lower && internal_upper
}

fn is_snake_identifier(w: &str) -> bool {
    w.len() >= 5
        && (w.contains('_') || (w.contains("::") && w.len() >= 6))
        && w.chars().any(|c| c.is_ascii_alphabetic())
        && w.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

fn is_technical_acronym(w: &str) -> bool {
    if w.len() < 2 || w.len() > 10 {
        return false;
    }
    let upper_count = w.chars().filter(char::is_ascii_uppercase).count();
    let lower_count = w.chars().filter(char::is_ascii_lowercase).count();
    let valid_chars = w
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '/' || c == '-' || c == '+');
    valid_chars
        && upper_count >= 2
        && lower_count <= 1
        && !matches!(
            w,
            "NO" | "OK"
                | "OR"
                | "IF"
                | "IN"
                | "TO"
                | "BY"
                | "AS"
                | "AT"
                | "OF"
                | "ON"
                | "IS"
                | "IT"
                | "DO"
                | "US"
                | "WE"
        )
}

fn is_generic_entity_stopword(low: &str) -> bool {
    matches!(
        low,
        "the"
            | "this"
            | "that"
            | "these"
            | "those"
            | "when"
            | "where"
            | "while"
            | "which"
            | "what"
            | "with"
            | "from"
            | "into"
            | "over"
            | "under"
            | "after"
            | "before"
            | "during"
            | "through"
            | "because"
            | "however"
            | "therefore"
            | "additionally"
            | "note"
            | "notes"
            | "important"
            | "warning"
            | "example"
            | "examples"
            | "summary"
            | "overview"
            | "section"
            | "chapter"
            | "context"
            | "ensure"
            | "always"
            | "never"
            | "must"
            | "should"
            | "default"
            | "general"
            | "document"
            | "introduction"
            | "conclusion"
            | "references"
            | "appendix"
            | "table"
            | "figure"
            | "true"
            | "false"
            | "none"
            | "null"
            | "first"
            | "second"
            | "third"
            | "each"
            | "every"
            | "other"
            | "also"
            | "only"
            | "both"
            | "some"
            | "many"
            | "most"
            | "all"
            | "any"
            | "use"
            | "using"
            | "used"
            | "for"
            | "and"
            | "but"
            | "not"
            | "are"
            | "was"
            | "were"
            | "has"
            | "have"
            | "had"
            | "can"
            | "will"
            | "may"
            | "see"
            | "run"
            | "set"
            | "get"
            | "add"
    )
}

// =============================================================================
// `CocoIndex`-Inspired Syntax-Aware `SplitRecursively` Code & Prose Chunker
// =============================================================================

/// Configuration for [`split_recursively`] (`CocoIndex`-style syntax-aware recursive chunking).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitRecursivelyConfig {
    /// Soft maximum characters per emitted chunk.
    pub max_chunk_chars: usize,
    /// Minimum characters before small adjacent chunks are coalesced.
    pub min_chunk_chars: usize,
    /// Trailing character overlap carried into the next chunk when splitting oversized nodes.
    pub overlap_chars: usize,
    /// Whether to parse code using Python indentation-sensitive rules in `CstTree`.
    pub is_python: bool,
}

impl Default for SplitRecursivelyConfig {
    fn default() -> Self {
        Self {
            max_chunk_chars: 1_200,
            min_chunk_chars: 160,
            overlap_chars: 120,
            is_python: false,
        }
    }
}

/// One syntax-aware chunk emitted by [`split_recursively`] with exact byte/line spans
/// and a stable content-addressed memo key for `CocoIndex`-style incremental memoization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxChunk {
    /// Zero-based sequential chunk index within the source file.
    pub chunk_index: usize,
    /// Stable memo key (`"split:<cst_kind>:<symbol_or_idx>"`) for incremental reuse.
    pub memo_key: String,
    /// Deterministic FNV-1a 64-bit hash of the chunk text.
    pub content_hash: u64,
    /// Structural CST category (`"function_decl"`, `"type_decl"`, `"block"`, `"prose"`, etc.).
    pub cst_kind: String,
    /// Optional detected enclosing symbol/heading hint.
    pub symbol_hint: Option<String>,
    /// Inclusive UTF-8 start byte offset in the original source.
    pub start_byte: usize,
    /// Exclusive UTF-8 end byte offset in the original source.
    pub end_byte: usize,
    /// 1-indexed inclusive start line.
    pub start_line: usize,
    /// 1-indexed inclusive end line.
    pub end_line: usize,
    /// Chunk text (including any carried overlap or enclosing header hint).
    pub text: String,
}

/// Recursively splits source code (via pure-`std` `CstTree` syntactic boundaries) or Markdown/prose
/// (via heading -> paragraph -> line -> sentence boundaries) into byte-exact, memo-keyed chunks.
#[must_use]
pub fn split_recursively(
    source: &str,
    is_code: bool,
    cfg: &SplitRecursivelyConfig,
) -> Vec<SyntaxChunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }
    let max_c = cfg.max_chunk_chars.max(64);
    let min_c = cfg.min_chunk_chars.min(max_c / 2);
    let overlap = cfg.overlap_chars.min(max_c / 3);
    let line_starts = compute_line_starts(source);

    let mut raw_spans: Vec<(usize, usize, String, Option<String>)> = Vec::new();
    if is_code {
        let tree = crate::ingest::ast_grep::CstTree::parse(source, cfg.is_python);
        collect_cst_spans(source, &tree, 0, max_c, &mut raw_spans);
        if raw_spans.is_empty() {
            collect_prose_spans(source, 0, source.len(), max_c, &mut raw_spans);
        }
    } else {
        collect_prose_spans(source, 0, source.len(), max_c, &mut raw_spans);
    }

    // Coalesce tiny adjacent sibling spans so micro-statements don't create noisy 1-line chunks.
    let mut merged: Vec<(usize, usize, String, Option<String>)> = Vec::new();
    for (start, end, kind, hint) in raw_spans {
        if start >= end || end > source.len() {
            continue;
        }
        let span_chars = source[start..end].chars().count();
        if let Some(last) = merged.last_mut() {
            let last_chars = source[last.0..last.1].chars().count();
            let gap = start.saturating_sub(last.1);
            let combined_chars = source[last.0..end].chars().count();
            if gap <= 8 && (last_chars < min_c || span_chars < min_c) && combined_chars <= max_c {
                last.1 = end;
                if last.3.is_none() {
                    last.3 = hint;
                }
                continue;
            }
        }
        merged.push((start, end, kind, hint));
    }

    // Emit final chunks with sliding character overlap for oversized splits + memo keys!
    let mut chunks = Vec::with_capacity(merged.len());
    let mut seen_keys: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, (raw_start, raw_end, kind, hint)) in merged.into_iter().enumerate() {
        let start = if idx > 0 && overlap > 0 {
            rewind_chars(source, raw_start, overlap)
        } else {
            raw_start
        };
        let end = clamp_char_boundary(source, raw_end);
        if start >= end {
            continue;
        }
        let slice = &source[start..end];
        if slice.trim().is_empty() {
            continue;
        }
        let base_key = hint.as_deref().map_or_else(
            || format!("split:{kind}:{idx}"),
            |h| format!("split:{kind}:{h}"),
        );
        let occ = seen_keys.entry(base_key.clone()).or_insert(0);
        let memo_key = if *occ == 0 {
            base_key
        } else {
            format!("{base_key}#{}", *occ)
        };
        *occ += 1;

        let start_line = byte_to_line(&line_starts, start);
        let end_line = byte_to_line(&line_starts, end.saturating_sub(1));
        let content_hash = crate::ingest::sync::fnv1a_64(slice.trim().as_bytes());

        chunks.push(SyntaxChunk {
            chunk_index: chunks.len(),
            memo_key,
            content_hash,
            cst_kind: kind,
            symbol_hint: hint,
            start_byte: start,
            end_byte: end,
            start_line,
            end_line,
            text: slice.to_string(),
        });
    }
    chunks
}

fn collect_cst_spans(
    source: &str,
    tree: &crate::ingest::ast_grep::CstTree,
    node_idx: usize,
    max_chars: usize,
    out: &mut Vec<(usize, usize, String, Option<String>)>,
) {
    let Some(node) = tree.nodes.get(node_idx) else {
        return;
    };
    let start = clamp_char_boundary(source, node.start.min(source.len()));
    let end = clamp_char_boundary(source, node.end.min(source.len()));
    if start >= end {
        return;
    }
    let slice = &source[start..end];
    let char_len = slice.chars().count();

    if node.kind != crate::ingest::ast_grep::CstKind::File && char_len <= max_chars {
        let hint = extract_cst_symbol_hint(slice);
        out.push((start, end, node.kind.as_str().to_string(), hint));
        return;
    }

    if !node.children.is_empty() {
        let mut cursor = start;
        for &child_idx in &node.children {
            let Some(child) = tree.nodes.get(child_idx) else {
                continue;
            };
            let cs = clamp_char_boundary(source, child.start.min(source.len()));
            let ce = clamp_char_boundary(source, child.end.min(source.len()));
            if cs > cursor && !source[cursor..cs].trim().is_empty() {
                collect_prose_spans(source, cursor, cs, max_chars, out);
            }
            collect_cst_spans(source, tree, child_idx, max_chars, out);
            cursor = cursor.max(ce);
        }
        if end > cursor && !source[cursor..end].trim().is_empty() {
            collect_prose_spans(source, cursor, end, max_chars, out);
        }
        return;
    }

    collect_prose_spans(source, start, end, max_chars, out);
}

fn collect_prose_spans(
    source: &str,
    start: usize,
    end: usize,
    max_chars: usize,
    out: &mut Vec<(usize, usize, String, Option<String>)>,
) {
    let start = clamp_char_boundary(source, start.min(source.len()));
    let end = clamp_char_boundary(source, end.min(source.len()));
    if start >= end {
        return;
    }
    let slice = &source[start..end];
    if slice.trim().is_empty() {
        return;
    }
    if slice.chars().count() <= max_chars {
        let hint = slice
            .lines()
            .find(|l| !l.trim().is_empty())
            .and_then(|l| l.trim().strip_prefix('#'))
            .map(|h| h.trim_start_matches('#').trim().to_string())
            .filter(|h| !h.is_empty());
        out.push((start, end, "prose".to_string(), hint));
        return;
    }

    // Try progressive semantic separators: Markdown headings -> blank lines -> newlines -> sentences -> spaces.
    for sep in ["\n## ", "\n### ", "\n\n", "\n", ". ", " "] {
        if let Some(split_rel) = find_balanced_split(slice, sep, max_chars) {
            let mid = start + split_rel;
            if mid > start && mid < end {
                collect_prose_spans(source, start, mid, max_chars, out);
                collect_prose_spans(source, mid, end, max_chars, out);
                return;
            }
        }
    }

    // Guaranteed UTF-8 character-boundary fallback when a single token exceeds `max_chars`.
    let mut mid = start;
    for (count, (off, _)) in slice.char_indices().enumerate() {
        if count >= max_chars {
            mid = start + off;
            break;
        }
    }
    if mid <= start || mid >= end {
        out.push((start, end, "prose".to_string(), None));
    } else {
        out.push((start, mid, "prose".to_string(), None));
        collect_prose_spans(source, mid, end, max_chars, out);
    }
}

fn find_balanced_split(slice: &str, sep: &str, max_chars: usize) -> Option<usize> {
    let mut best: Option<usize> = None;
    let target_byte = slice
        .char_indices()
        .nth(max_chars)
        .map_or(slice.len(), |(i, _)| i);
    for (pos, _) in slice.match_indices(sep) {
        let split_at = if sep.starts_with("\n#") {
            pos + 1
        } else {
            pos + sep.len()
        };
        if split_at == 0 || split_at >= slice.len() {
            continue;
        }
        if split_at <= target_byte {
            best = Some(split_at);
        } else if best.is_some() {
            break;
        } else {
            return Some(split_at);
        }
    }
    best
}

fn extract_cst_symbol_hint(slice: &str) -> Option<String> {
    let first_line = slice.lines().find(|l| !l.trim().is_empty())?.trim();
    let tokens: Vec<&str> = first_line
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .collect();
    for (i, &tok) in tokens.iter().enumerate() {
        if matches!(
            tok,
            "fn" | "def" | "function" | "func" | "struct" | "enum" | "trait" | "class" | "impl"
        ) && let Some(&name) = tokens.get(i + 1)
        {
            return Some(name.to_string());
        }
    }
    None
}

fn compute_line_starts(s: &str) -> Vec<usize> {
    let mut starts = vec![0];
    for (idx, b) in s.bytes().enumerate() {
        if b == b'\n' {
            starts.push(idx + 1);
        }
    }
    starts
}

fn byte_to_line(line_starts: &[usize], byte_offset: usize) -> usize {
    line_starts.partition_point(|&s| s <= byte_offset).max(1)
}

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn rewind_chars(s: &str, byte_pos: usize, max_chars: usize) -> usize {
    let pos = clamp_char_boundary(s, byte_pos);
    let prefix = &s[..pos];
    prefix
        .char_indices()
        .rev()
        .nth(max_chars.saturating_sub(1))
        .map_or(0, |(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_recursively_preserves_syntax_boundaries_spans_and_memo_hashes() {
        let code = r"
pub struct AuthConfig {
    pub secret: String,
    pub ttl_secs: u64,
}

pub fn verify_token(cfg: &AuthConfig, token: &str) -> bool {
    let expected = cfg.secret.len();
    token.len() >= expected && cfg.ttl_secs > 0
}

pub fn rotate_secret(cfg: &mut AuthConfig, next: &str) {
    cfg.secret = next.to_string();
    cfg.ttl_secs = 3600;
}
";
        let chunks = split_recursively(
            code,
            true,
            &SplitRecursivelyConfig {
                max_chunk_chars: 180,
                min_chunk_chars: 40,
                overlap_chars: 0,
                is_python: false,
            },
        );
        assert!(
            chunks.len() >= 3,
            "expected >=3 syntactic chunks, got {}",
            chunks.len()
        );
        assert!(
            chunks
                .iter()
                .any(|c| c.symbol_hint.as_deref() == Some("verify_token")
                    && c.text.contains("token.len()"))
        );
        assert!(
            chunks
                .iter()
                .any(|c| c.symbol_hint.as_deref() == Some("rotate_secret") && c.start_line > 8)
        );
        // Editing only `rotate_secret` MUST keep `verify_token`'s content_hash identical!
        let edited = code.replace("3600", "7200");
        let chunks2 = split_recursively(
            &edited,
            true,
            &SplitRecursivelyConfig {
                max_chunk_chars: 180,
                min_chunk_chars: 40,
                overlap_chars: 0,
                is_python: false,
            },
        );
        let h1 = chunks
            .iter()
            .find(|c| c.symbol_hint.as_deref() == Some("verify_token"))
            .expect("v1")
            .content_hash;
        let h2 = chunks2
            .iter()
            .find(|c| c.symbol_hint.as_deref() == Some("verify_token"))
            .expect("v2")
            .content_hash;
        assert_eq!(h1, h2);
    }

    #[test]
    fn structural_chunker_prepends_breadcrumbs_preserves_code_and_links_shared_entities() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);

        let rfc_a = "# Payment Architecture RFC\n\n\
            ## Retry Policy\n\
            All outbound calls from `PaymentGateway` enforce exponential backoff with jitter.\n\n\
            ### Idempotency Keys\n\
            It uses a 24-hour TTL inside Redis Cluster using `X-Idempotency-Key` headers.\n\n\
            ```rust\n\
            fn retry_budget(attempt: u32) -> u64 {\n\
                100 * 2_u64.pow(attempt)\n\
            }\n\
            ```\n\n\
            ## Settlement Ledger\n\
            Every cleared capture commits to PostgreSQL Primary under MVCC isolation.";

        let rfc_b = "# Incident Postmortem #42\n\n\
            ## Root Cause\n\
            A misconfigured timeout inside `PaymentGateway` exhausted the connection pool in Tokyo Region.\n\n\
            ## Remediation\n\
            Enable `CircuitBreaker` failover before draining Redis Cluster shards.";

        let rep_a = ingest_document_graph_rag(
            &mut store,
            "Payment Architecture RFC",
            rfc_a,
            Some("docs/payment_rfc.md"),
            &["payments".to_string()],
            None,
            SourceTrust::HumanSpec,
            now,
            ChunkerConfig {
                target_tokens: 90,
                max_tokens: 140,
                min_doc_tokens_to_chunk: 40,
                ..ChunkerConfig::default()
            },
        )
        .expect("ingest a");

        let rep_b = ingest_document_graph_rag(
            &mut store,
            "Incident Postmortem #42",
            rfc_b,
            Some("docs/postmortem_42.md"),
            &["incident".to_string()],
            None,
            SourceTrust::HumanSpec,
            Timestamp(110),
            ChunkerConfig {
                target_tokens: 90,
                max_tokens: 140,
                min_doc_tokens_to_chunk: 40,
                ..ChunkerConfig::default()
            },
        )
        .expect("ingest b");

        assert!(rep_a.passage_ids.len() >= 3);
        assert!(rep_a.next_passage_edges_created >= 2);
        // Contextual breadcrumb preserved on buried "It uses a 24-hour TTL..." passage!
        let has_breadcrumb = rep_a.passage_ids.iter().any(|&pid| {
            let body = &store.node(pid).expect("p").content.full;
            body.contains("Payment Architecture RFC > Retry Policy > Idempotency Keys")
                && body.contains("24-hour TTL")
                && body.contains("fn retry_budget")
        });
        assert!(
            has_breadcrumb,
            "expected contextual breadcrumb + intact fenced code block"
        );

        // Cross-document entity resolution: `PaymentGateway` & `Redis Cluster` MUST resolve to the SAME Entity NodeIds!
        let shared: Vec<NodeId> = rep_a
            .entity_ids
            .iter()
            .filter(|id| rep_b.entity_ids.contains(id))
            .copied()
            .collect();
        assert!(
            !shared.is_empty(),
            "expected shared cross-document Entity linking RFC A and Postmortem B"
        );
        let shared_names: Vec<&str> = shared
            .iter()
            .filter_map(|&id| store.node(id).map(|n| n.title.as_str()))
            .collect();
        assert!(
            shared_names
                .iter()
                .any(|n| n.eq_ignore_ascii_case("PaymentGateway")),
            "expected shared PaymentGateway entity, got {shared_names:?}"
        );
    }
}
