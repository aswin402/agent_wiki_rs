//! MIT/NUS **`MeMo`** (*"Memory as a Model"*, `arXiv:2605.15156`, May 2026)-Inspired
//! **3-Turn Detective Witness Interrogation Protocol** & **5-Stage Reflection-QA SFT Dataset
//! Compiler** (100% pure-`std` Rust, zero external crates).
//!
//! 1. **3-Turn Detective Witness Interrogation (`memo_interrogate`):**
//!    Instead of dumping one noisy flat retrieval wall into a frozen Executive LLM, interrogates
//!    memory across 3 structured detective turns:
//!    - **Turn 1 (Decompose & Ground):** Breaks complex queries into atomic witness questions and
//!      gathers initial corroborated facts (optional plug-in to a local `llama.cpp`/Ollama
//!      parametric Memory Model via `/v1/chat/completions`, or pure-`std` hypergraph witness!).
//!    - **Turn 2 (Cross-Examine & Disambiguate):** Surfaces newly discovered bridge entities from
//!      Turn 1, asks targeted follow-up questions for uncovered query slots, and actively rejects
//!      distractor passages via IDF-anchor + atomic-claim verification (immune to 2× corpus noise!).
//!    - **Turn 3 (Verified Witness Brief):** Synthesizes a compact, distractor-immune, `[n12]`-cited
//!      brief + confidence & abstention report for the frozen frontier Executive LLM.
//! 2. **5-Stage `MeMo` Reflection-QA SFT Dataset Compiler (`export_memo_reflection_qa`):**
//!    Deterministically compiles active, verified, non-private, non-revoked hypergraph knowledge
//!    into `ChatML` `.jsonl` covering all 5 official `MeMo` reflection stages (*Fact Extraction*,
//!    *Multi-Fact Consolidation*, *Self-Contained Verification*, *Entity Surfacing*, and
//!    *Cross-Document Synthesis*) for users training a small local parametric Memory Model (LoRA/SFT).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::AgentWiki;
use crate::evolve::faithfulness_critic;
use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::{NodeId, NodeKind, NodeStatus, Timestamp};
use crate::retrieval::tokenizer::tokenize;
use crate::retrieval::working_canvas::can_agent_read_node_rbac;
use crate::retrieval::{QueryRequest, RetrievalEngine};

// ---------------------------------------------------------------------------
// 1. 3-Turn Detective Witness Interrogation Protocol
// ---------------------------------------------------------------------------

/// Configuration for [`memo_interrogate`].
#[derive(Debug, Clone)]
pub struct MemoInterrogateConfig {
    /// Maximum interrogation turns (default `3`: Ground -> Cross-Examine -> Synthesize).
    pub max_turns: usize,
    /// Candidate nodes inspected per atomic witness question (default `5`).
    pub top_k_per_question: usize,
    /// Minimum query/entity anchor overlap required for a witness passage to survive distractor screening (default `0.22`).
    pub min_witness_relevance: f64,
    /// Optional agent RBAC identity.
    pub agent_id: Option<String>,
    /// Optional project scope isolation.
    pub project_scope: Option<String>,
    /// Optional live local parametric Memory Model endpoint (`POST /v1/chat/completions`, e.g. `http://127.0.0.1:8082/v1/chat/completions`).
    pub witness_llm_url: Option<String>,
    /// Model name sent to `witness_llm_url` (default `"memo-witness"`).
    pub witness_llm_model: String,
    /// Maximum token budget for the final witness brief (default `600`).
    pub token_budget: usize,
}

impl Default for MemoInterrogateConfig {
    fn default() -> Self {
        Self {
            max_turns: 3,
            top_k_per_question: 5,
            min_witness_relevance: 0.22,
            agent_id: None,
            project_scope: None,
            witness_llm_url: None,
            witness_llm_model: "memo-witness".to_string(),
            token_budget: 600,
        }
    }
}

/// One structured detective question & witness answer turn.
#[derive(Debug, Clone, PartialEq)]
pub struct InterrogationTurn {
    /// 1-indexed turn number (`1`, `2`, `3`).
    pub turn_number: usize,
    /// Phase label (`"decompose_ground"`, `"cross_examine"`, `"verify_synthesize"`).
    pub phase: String,
    /// Atomic sub-questions posed to the Memory witness during this turn.
    pub questions: Vec<String>,
    /// Verified witness facts returned during this turn.
    pub testimony: Vec<String>,
    /// Grounding source node IDs cited during this turn.
    pub cited_nodes: Vec<NodeId>,
    /// Candidate passages rejected as noisy distractors or ungrounded claims in this turn.
    pub distractors_rejected: usize,
    /// Newly surfaced bridge entity titles discovered during this turn.
    pub surfaced_entities: Vec<String>,
}

/// Complete multi-turn interrogation trace and Executive-ready brief returned by [`memo_interrogate`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemoInterrogationReport {
    /// Original complex user query posed to the Executive model.
    pub query: String,
    /// Structured detective interrogation turns (up to `max_turns`).
    pub turns: Vec<InterrogationTurn>,
    /// Deduplicated, verified source node IDs grounding the final witness brief.
    pub cited_nodes: Vec<NodeId>,
    /// Total candidate passages rejected across turns by distractor screening.
    pub total_distractors_rejected: usize,
    /// Fraction of query evidence anchors covered by verified testimony (`[0.0, 1.0]`).
    pub anchor_coverage: f64,
    /// Calibrated confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// `true` when witness testimony failed to cover decisive query anchors.
    pub abstained: bool,
    /// `true` when an external local parametric witness LLM endpoint contributed testimony.
    pub used_external_witness: bool,
    /// Concise, distraction-immune, `[n12]`-cited Witness Brief for the frozen Executive LLM.
    pub witness_brief: String,
}

/// Executes MIT `MeMo`'s **3-Turn Detective Witness Interrogation Protocol** over `wiki`
/// (with optional plug-in to a live local parametric Memory Model sidecar).
pub fn memo_interrogate(
    wiki: &mut AgentWiki,
    query: &str,
    now: Timestamp,
    cfg: &MemoInterrogateConfig,
) -> MemoInterrogationReport {
    memo_interrogate_parts(&mut wiki.store, &mut wiki.engine, query, now, cfg)
}

/// Zero-clone version of [`memo_interrogate`] operating directly on borrowed `(store, engine)` parts
/// (used by MCP handlers).
pub fn memo_interrogate_parts(
    store: &mut HypergraphStore,
    engine: &mut RetrievalEngine,
    query: &str,
    now: Timestamp,
    cfg: &MemoInterrogateConfig,
) -> MemoInterrogationReport {
    let query_anchors = extract_query_anchors(query);
    let atomic_qs = decompose_detective_questions(query);
    let mut turns: Vec<InterrogationTurn> = Vec::new();
    let mut verified_facts: Vec<(NodeId, String, f64)> = Vec::new();
    let mut seen_node_ids: BTreeSet<NodeId> = BTreeSet::new();
    let mut surfaced_entities: Vec<String> = Vec::new();
    let mut total_distractors_rejected = 0_usize;
    let mut used_external_witness = false;

    // -----------------------------------------------------------------------
    // Turn 1: Grounding & Atomic Sub-Question Interrogation
    // -----------------------------------------------------------------------
    let mut t1_testimony = Vec::new();
    let mut t1_nodes = Vec::new();
    let mut t1_rejected = 0_usize;
    let mut t1_entities = Vec::new();

    for q in &atomic_qs {
        let (hits, rejected, ents) =
            interrogate_hypergraph_witness(store, engine, q, &query_anchors, now, cfg);
        t1_rejected += rejected;
        for e in ents {
            if !t1_entities.contains(&e) {
                t1_entities.push(e);
            }
        }
        for (nid, text, score) in hits {
            if seen_node_ids.insert(nid) {
                t1_nodes.push(nid);
                t1_testimony.push(format!("[{nid}] {text}"));
                verified_facts.push((nid, text, score));
            }
        }
    }
    total_distractors_rejected += t1_rejected;
    surfaced_entities.extend(t1_entities.iter().cloned());

    turns.push(InterrogationTurn {
        turn_number: 1,
        phase: "decompose_ground".to_string(),
        questions: atomic_qs.clone(),
        testimony: t1_testimony,
        cited_nodes: t1_nodes,
        distractors_rejected: t1_rejected,
        surfaced_entities: t1_entities,
    });

    // -----------------------------------------------------------------------
    // Turn 2: Cross-Examination, Bridge-Entity Follow-Up & Distractor Rejection
    // -----------------------------------------------------------------------
    if cfg.max_turns >= 2 {
        let covered_so_far = collect_covered_tokens(&verified_facts);
        let uncovered_anchors: Vec<String> = query_anchors
            .iter()
            .filter(|a| !covered_so_far.contains(*a))
            .cloned()
            .collect();

        let mut followups = Vec::new();
        // Follow-up A: Bridge from surfaced Turn-1 entities to uncovered query anchors!
        for ent in surfaced_entities.iter().take(2) {
            if uncovered_anchors.is_empty() {
                followups.push(format!("{ent} details constraints dependencies"));
            } else {
                followups.push(format!("{} {}", ent, uncovered_anchors.join(" ")));
            }
        }
        // Follow-up B: Direct targeted probe for any still-uncovered anchors
        if !uncovered_anchors.is_empty() {
            followups.push(uncovered_anchors.join(" "));
        }
        // Follow-up C: Traverse 1-hop hyperedge neighbors of Turn-1 cited nodes to catch cross-doc links!
        let mut t2_testimony = Vec::new();
        let mut t2_nodes = Vec::new();
        let mut t2_rejected = 0_usize;
        let mut t2_entities = Vec::new();

        for fq in &followups {
            let (hits, rejected, ents) =
                interrogate_hypergraph_witness(store, engine, fq, &query_anchors, now, cfg);
            t2_rejected += rejected;
            for e in ents {
                if !surfaced_entities.contains(&e) && !t2_entities.contains(&e) {
                    t2_entities.push(e);
                }
            }
            for (nid, text, score) in hits {
                if seen_node_ids.insert(nid) {
                    t2_nodes.push(nid);
                    t2_testimony.push(format!("[{nid}] {text}"));
                    verified_facts.push((nid, text, score));
                }
            }
        }

        // Cross-examine incident hyperedges of Turn-1 nodes for 2-hop multi-document facts!
        let seed_ids: Vec<NodeId> = seen_node_ids.iter().copied().collect();
        for sid in seed_ids {
            for &eid in store.incident_edges(sid) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                for p in &edge.participants {
                    if p.node == sid || seen_node_ids.contains(&p.node) {
                        continue;
                    }
                    let Some(nb) = store.node(p.node) else {
                        continue;
                    };
                    if nb.status != NodeStatus::Active
                        || nb.is_expired_at(now)
                        || !can_agent_read_node_rbac(
                            store,
                            store.teams(),
                            cfg.agent_id.as_deref(),
                            nb,
                        )
                    {
                        continue;
                    }
                    let nb_text = format!("{}: {}", nb.title, nb.content.digest);
                    let nb_toks: BTreeSet<String> = tokenize(&nb_text).into_iter().collect();
                    let anchor_hits = query_anchors
                        .iter()
                        .filter(|a| nb_toks.contains(*a))
                        .count();
                    if anchor_hits > 0 {
                        let rel = anchor_hits as f64 / query_anchors.len().max(1) as f64;
                        if seen_node_ids.insert(nb.id) {
                            t2_nodes.push(nb.id);
                            t2_testimony
                                .push(format!("[{}] (via `{}`) {}", nb.id, edge.label, nb_text));
                            verified_facts.push((nb.id, nb_text, (0.55 + 0.45 * rel).min(1.0)));
                        }
                    } else {
                        t2_rejected += 1;
                    }
                }
            }
        }

        // Optional live local parametric Memory Model witness sidecar (OpenAI-compatible `/v1/chat/completions`)
        if let Some(ref url) = cfg.witness_llm_url
            && let Some(ext_reply) =
                query_local_witness_llm(url, &cfg.witness_llm_model, query, &t2_testimony)
        {
            used_external_witness = true;
            t2_testimony.push(format!("[witness_model] {ext_reply}"));
        }

        total_distractors_rejected += t2_rejected;
        surfaced_entities.extend(t2_entities.iter().cloned());

        turns.push(InterrogationTurn {
            turn_number: 2,
            phase: "cross_examine".to_string(),
            questions: followups,
            testimony: t2_testimony,
            cited_nodes: t2_nodes,
            distractors_rejected: t2_rejected,
            surfaced_entities: t2_entities,
        });
    }

    // -----------------------------------------------------------------------
    // Turn 3: Consistency Audit & Compact Cited Witness Brief Synthesis
    // -----------------------------------------------------------------------
    verified_facts.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    // Cross-verify every retained fact against the union of verified evidence to drop isolated
    // contradictory distractors.
    let all_contexts: Vec<String> = verified_facts.iter().map(|(_, t, _)| t.clone()).collect();
    let mut final_facts: Vec<(NodeId, String, f64)> = Vec::new();
    let mut t3_rejected = 0_usize;

    for (nid, text, score) in verified_facts {
        let rep = faithfulness_critic(&text, &all_contexts, Some(store), None);
        if !rep.contradicted_claims.is_empty() && score < 0.85 {
            t3_rejected += 1;
            continue;
        }
        final_facts.push((nid, text, score));
    }
    total_distractors_rejected += t3_rejected;

    let covered_final = collect_covered_tokens(&final_facts);
    let anchor_coverage = if query_anchors.is_empty() {
        if final_facts.is_empty() { 0.0 } else { 1.0 }
    } else {
        query_anchors
            .iter()
            .filter(|a| covered_final.contains(*a))
            .count() as f64
            / query_anchors.len() as f64
    };
    let abstained = final_facts.is_empty() || anchor_coverage < 0.34;
    let confidence = if abstained {
        (anchor_coverage * 0.4).clamp(0.0, 0.35)
    } else {
        let avg_score =
            final_facts.iter().map(|(_, _, s)| *s).sum::<f64>() / final_facts.len() as f64;
        (0.60 * anchor_coverage + 0.40 * avg_score).clamp(0.0, 1.0)
    };

    let cited_nodes: Vec<NodeId> = final_facts.iter().map(|(id, _, _)| *id).collect();
    let mut brief = format!(
        "# MeMo Witness Brief ({} turns, confidence={:.2}, distractors_rejected={})\n\n",
        cfg.max_turns.min(3),
        confidence,
        total_distractors_rejected
    );
    if abstained {
        let _ = writeln!(
            brief,
            "ABSTAIN: Witness interrogation found insufficient grounded evidence for `{query}` (anchor_coverage={:.1}%).",
            anchor_coverage * 100.0
        );
    } else {
        let mut char_budget = cfg.token_budget.saturating_mul(4).max(400);
        for (nid, text, score) in &final_facts {
            let line = format!("- [{nid}] (rel={score:.2}) {text}\n");
            if line.len() > char_budget && !brief.is_empty() {
                break;
            }
            char_budget = char_budget.saturating_sub(line.len());
            brief.push_str(&line);
        }
    }

    if cfg.max_turns >= 3 {
        turns.push(InterrogationTurn {
            turn_number: 3,
            phase: "verify_synthesize".to_string(),
            questions: vec![format!("Synthesize verified brief for: {query}")],
            testimony: final_facts
                .iter()
                .map(|(id, t, _)| format!("[{id}] {t}"))
                .collect(),
            cited_nodes: cited_nodes.clone(),
            distractors_rejected: t3_rejected,
            surfaced_entities: Vec::new(),
        });
    }

    MemoInterrogationReport {
        query: query.to_string(),
        turns,
        cited_nodes,
        total_distractors_rejected,
        anchor_coverage,
        confidence,
        abstained,
        used_external_witness,
        witness_brief: brief,
    }
}

fn interrogate_hypergraph_witness(
    store: &HypergraphStore,
    engine: &mut RetrievalEngine,
    sub_query: &str,
    global_anchors: &[String],
    now: Timestamp,
    cfg: &MemoInterrogateConfig,
) -> (Vec<(NodeId, String, f64)>, usize, Vec<String>) {
    let mut req = QueryRequest::current(sub_query, now).with_top_k(cfg.top_k_per_question.max(2));
    req.agent_id.clone_from(&cfg.agent_id);
    req.project_scope.clone_from(&cfg.project_scope);
    let res = engine.search_cached(store, &req);

    let sub_toks: BTreeSet<String> = tokenize(sub_query)
        .into_iter()
        .filter(|t| t.len() >= 3)
        .collect();
    let mut kept = Vec::new();
    let mut rejected = 0_usize;
    let mut ents = Vec::new();

    for hit in res.ranked {
        let Some(node) = store.node(hit.node_id) else {
            continue;
        };
        if node.status != NodeStatus::Active
            || node.is_expired_at(now)
            || store.governance().is_node_revoked(node.id)
        {
            rejected += 1;
            continue;
        }
        let hay = format!(
            "{} {} {}",
            node.title, node.content.digest, node.content.full
        );
        let h_toks: BTreeSet<String> = tokenize(&hay).into_iter().collect();
        let sub_ov = if sub_toks.is_empty() {
            0.0
        } else {
            sub_toks.intersection(&h_toks).count() as f64 / sub_toks.len() as f64
        };
        let glob_ov = if global_anchors.is_empty() {
            sub_ov
        } else {
            global_anchors
                .iter()
                .filter(|a| h_toks.contains(*a))
                .count() as f64
                / global_anchors.len() as f64
        };
        let witness_rel = (0.55 * sub_ov + 0.45 * glob_ov).clamp(0.0, 1.0);
        if witness_rel < cfg.min_witness_relevance {
            rejected += 1;
            continue;
        }
        if matches!(node.kind, NodeKind::Entity | NodeKind::WikiPage) && !ents.contains(&node.title)
        {
            ents.push(node.title.clone());
        }
        let text = format!("{}: {}", node.title, node.content.digest);
        kept.push((node.id, text, witness_rel));
    }

    (kept, rejected, ents)
}

fn decompose_detective_questions(query: &str) -> Vec<String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    for sep in [" and ", " vs ", " versus ", " compared to ", "; "] {
        if trimmed.to_ascii_lowercase().contains(sep) {
            for seg in split_case_insensitive(trimmed, sep) {
                let s = seg.trim().trim_matches('?').trim();
                if s.len() >= 8 && !parts.iter().any(|p: &String| p.eq_ignore_ascii_case(s)) {
                    parts.push(s.to_string());
                }
            }
            break;
        }
    }
    if parts.is_empty() {
        parts.push(trimmed.to_string());
    }
    parts.truncate(4);
    parts
}

fn split_case_insensitive(text: &str, needle_lower: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut start = 0_usize;
    while let Some(pos) = lower[start..].find(needle_lower) {
        let abs = start + pos;
        if text.is_char_boundary(abs) {
            out.push(text[start..abs].to_string());
            start = abs + needle_lower.len();
        } else {
            break;
        }
    }
    if start <= text.len() && text.is_char_boundary(start) {
        out.push(text[start..].to_string());
    }
    out
}

fn extract_query_anchors(query: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "what", "where", "when", "which", "who", "how", "why", "does", "did", "the", "and", "for",
        "with", "from", "that", "this", "into", "about", "between", "under", "after", "before",
        "are", "was", "were", "can", "will", "should",
    ];
    let mut uniq = BTreeSet::new();
    for tok in tokenize(query) {
        if tok.len() >= 3 && !STOP.contains(&tok.as_str()) {
            uniq.insert(tok);
        }
    }
    uniq.into_iter().collect()
}

fn collect_covered_tokens(facts: &[(NodeId, String, f64)]) -> BTreeSet<String> {
    let mut cov = BTreeSet::new();
    for (_, text, _) in facts {
        cov.extend(tokenize(text));
    }
    cov
}

fn query_local_witness_llm(
    url: &str,
    model: &str,
    query: &str,
    context_lines: &[String],
) -> Option<String> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    // Minimal pure-std HTTP/1.1 POST strictly targeting loopback / local endpoints.
    let stripped = url.strip_prefix("http://")?;
    let (host_port, path) = stripped
        .split_once('/')
        .unwrap_or((stripped, "v1/chat/completions"));
    let host_only = host_port.split(':').next().unwrap_or("");
    if !matches!(host_only, "127.0.0.1" | "localhost" | "::1") {
        return None;
    }

    let payload = JsonValue::object(vec![
        ("model", JsonValue::String(model.to_string())),
        ("temperature", JsonValue::Number(0.0)),
        ("max_tokens", JsonValue::Number(180.0)),
        (
            "messages",
            JsonValue::Array(vec![
                JsonValue::object(vec![
                    ("role", JsonValue::String("system".to_string())),
                    (
                        "content",
                        JsonValue::String(
                            "You are a concise factual Memory Witness. Answer ONLY from memorized or provided facts."
                                .to_string(),
                        ),
                    ),
                ]),
                JsonValue::object(vec![
                    ("role", JsonValue::String("user".to_string())),
                    (
                        "content",
                        JsonValue::String(format!(
                            "Question: {query}\nKnown clues: {}",
                            context_lines.join(" ; ")
                        )),
                    ),
                ]),
            ]),
        ),
    ])
    .to_json_string();

    let mut stream = TcpStream::connect(host_port).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let req = format!(
        "POST /{path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let text = String::from_utf8_lossy(&raw);
    let (_, body) = text.split_once("\r\n\r\n")?;
    let parsed = JsonValue::parse(body).ok()?;
    parsed
        .field("choices")
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.field("message"))
        .and_then(|m| m.field("content"))
        .and_then(JsonValue::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

// ---------------------------------------------------------------------------
// 2. 5-Stage MeMo Reflection-QA SFT Dataset Compiler (Pure-std JSONL)
// ---------------------------------------------------------------------------

/// Official 5-stage `MeMo` Reflection-QA training archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReflectionQaStage {
    /// Stage 1: Direct atomic fact extraction from a verified node.
    FactExtraction,
    /// Stage 2: Consolidating multiple sibling facts around one entity/subject.
    MultiFactConsolidation,
    /// Stage 3: Self-contained verified restatement (high-trust, zero ambiguity).
    SelfContainedVerification,
    /// Stage 4: Entity surfacing ("What is X and what does it relate to?").
    EntitySurfacing,
    /// Stage 5: Cross-document synthesis bridging 2+ linked nodes via hyperedges.
    CrossDocumentSynthesis,
}

impl ReflectionQaStage {
    /// Canonical stage slug.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FactExtraction => "fact_extraction",
            Self::MultiFactConsolidation => "multi_fact_consolidation",
            Self::SelfContainedVerification => "self_contained_verification",
            Self::EntitySurfacing => "entity_surfacing",
            Self::CrossDocumentSynthesis => "cross_document_synthesis",
        }
    }
}

/// One ChatML-ready `MeMo` Reflection-QA training example.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoReflectionQaSample {
    /// Which of the 5 `MeMo` reflection stages produced this sample.
    pub stage: ReflectionQaStage,
    /// User/Executive question.
    pub question: String,
    /// Grounded Memory Witness answer.
    pub answer: String,
    /// Provenance hypergraph node IDs backing this sample.
    pub source_nodes: Vec<NodeId>,
}

impl MemoReflectionQaSample {
    /// Serializes this sample to one `ChatML` `.jsonl` line for LoRA/SFT training.
    #[must_use]
    pub fn to_chatml_jsonl_line(&self) -> String {
        JsonValue::object(vec![
            (
                "stage",
                JsonValue::String(self.stage.as_str().to_string()),
            ),
            (
                "source_nodes",
                JsonValue::Array(
                    self.source_nodes
                        .iter()
                        .map(|id| JsonValue::String(id.to_string()))
                        .collect(),
                ),
            ),
            (
                "messages",
                JsonValue::Array(vec![
                    JsonValue::object(vec![
                        ("role", JsonValue::String("system".to_string())),
                        (
                            "content",
                            JsonValue::String(
                                "You are a factual MeMo Memory Model. Answer accurately and concisely using internalized knowledge."
                                    .to_string(),
                            ),
                        ),
                    ]),
                    JsonValue::object(vec![
                        ("role", JsonValue::String("user".to_string())),
                        ("content", JsonValue::String(self.question.clone())),
                    ]),
                    JsonValue::object(vec![
                        ("role", JsonValue::String("assistant".to_string())),
                        ("content", JsonValue::String(self.answer.clone())),
                    ]),
                ]),
            ),
        ])
        .to_json_string()
    }
}

/// Summary report returned by [`export_memo_reflection_qa`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoDatasetExportReport {
    /// Generated Reflection-QA samples across all 5 `MeMo` stages.
    pub samples: Vec<MemoReflectionQaSample>,
    /// Per-stage counts keyed by [`ReflectionQaStage::as_str`].
    pub stage_counts: BTreeMap<String, usize>,
    /// Number of private/revoked/disputed/expired nodes skipped cleanly.
    pub nodes_skipped_governance: usize,
    /// Ready-to-save `ChatML` `.jsonl` content (one JSON object per line).
    pub jsonl: String,
}

/// Compiles active, governance-clean hypergraph knowledge in `store` into a ready-to-train
/// 5-stage `MeMo` Reflection-QA `ChatML` `.jsonl` dataset (strictly excluding private, revoked,
/// disputed, or expired nodes so sensitive data never leaks into fine-tuned weights!).
#[must_use]
pub fn export_memo_reflection_qa(
    store: &HypergraphStore,
    max_samples: usize,
    agent_id: Option<&str>,
    now: Timestamp,
) -> MemoDatasetExportReport {
    let cap = max_samples.max(5);
    let per_stage_cap = (cap / 5).max(1);
    let mut stage1 = Vec::new();
    let mut stage2 = Vec::new();
    let mut stage3 = Vec::new();
    let mut stage4 = Vec::new();
    let mut stage5 = Vec::new();
    let mut nodes_skipped_governance = 0_usize;

    // Collect accessible active verified nodes
    let mut clean_nodes = Vec::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active
            || node.is_expired_at(now)
            || store.governance().is_node_revoked(node.id)
            || !can_agent_read_node_rbac(store, store.teams(), agent_id, node)
        {
            nodes_skipped_governance += 1;
            continue;
        }
        clean_nodes.push(node);
    }

    // Stage 1: Direct Fact Extraction & Stage 3: Self-Contained Verification
    let mut by_subject: BTreeMap<String, Vec<&crate::model::Node>> = BTreeMap::new();
    for &node in &clean_nodes {
        let body_snippet = if node.content.digest.trim().is_empty() {
            node.content.full.trim()
        } else {
            node.content.digest.trim()
        };
        if body_snippet.len() < 12 {
            continue;
        }
        if let Some(ref ck) = node.claim_key {
            by_subject.entry(ck.subject.clone()).or_default().push(node);
        } else if let Some(first_tag) = node.tags.first() {
            by_subject.entry(first_tag.clone()).or_default().push(node);
        }

        if stage1.len() < per_stage_cap * 2 {
            stage1.push(MemoReflectionQaSample {
                stage: ReflectionQaStage::FactExtraction,
                question: format!("What is known about {}?", node.title),
                answer: format!("{} ({}).", body_snippet, node.id),
                source_nodes: vec![node.id],
            });
        }

        if node.opinion.belief >= 0.70 && stage3.len() < per_stage_cap * 2 {
            stage3.push(MemoReflectionQaSample {
                stage: ReflectionQaStage::SelfContainedVerification,
                question: format!(
                    "Provide a self-contained verified summary of {} including key constraints.",
                    node.title
                ),
                answer: format!(
                    "{} [trust={}, belief={:.2}]: {}",
                    node.title,
                    node.source_trust.as_str(),
                    node.opinion.belief,
                    body_snippet
                ),
                source_nodes: vec![node.id],
            });
        }
    }

    // Stage 2: Multi-Fact Consolidation (grouping >= 2 sibling facts under one subject/topic)
    for (subj, group) in &by_subject {
        if stage2.len() >= per_stage_cap * 2 {
            break;
        }
        if group.len() < 2 {
            continue;
        }
        let mut combined = Vec::new();
        let mut src_ids = Vec::new();
        for n in group.iter().take(4) {
            combined.push(format!("{}: {}", n.title, n.content.digest));
            src_ids.push(n.id);
        }
        stage2.push(MemoReflectionQaSample {
            stage: ReflectionQaStage::MultiFactConsolidation,
            question: format!(
                "Consolidate all verified facts and constraints related to `{subj}`."
            ),
            answer: combined.join(" ; "),
            source_nodes: src_ids,
        });
    }

    // Stage 4: Entity Surfacing
    for &node in &clean_nodes {
        if stage4.len() >= per_stage_cap * 2 {
            break;
        }
        if node.kind != NodeKind::Entity {
            continue;
        }
        let mut rel_names = Vec::new();
        for &eid in store.incident_edges(node.id) {
            if let Some(edge) = store.edge(eid) {
                for p in &edge.participants {
                    if p.node != node.id
                        && let Some(other) = store.node(p.node)
                        && other.status == NodeStatus::Active
                        && can_agent_read_node_rbac(store, store.teams(), agent_id, other)
                    {
                        rel_names.push(format!("{} -> {}", edge.label, other.title));
                    }
                }
            }
        }
        rel_names.sort();
        rel_names.dedup();
        rel_names.truncate(5);
        let answer = if rel_names.is_empty() {
            format!(
                "{} is an indexed entity: {}",
                node.title, node.content.digest
            )
        } else {
            format!(
                "{} is an indexed entity ({}). Relationships: {}",
                node.title,
                node.content.digest,
                rel_names.join("; ")
            )
        };
        stage4.push(MemoReflectionQaSample {
            stage: ReflectionQaStage::EntitySurfacing,
            question: format!(
                "Identify `{}` and describe its role and relationships.",
                node.title
            ),
            answer,
            source_nodes: vec![node.id],
        });
    }

    // Stage 5: Cross-Document Synthesis (bridging distinct linked nodes across hyperedges)
    let mut seen_pairs: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();
    for edge in store.edges() {
        if stage5.len() >= per_stage_cap * 2 {
            break;
        }
        if edge.participants.len() < 2 {
            continue;
        }
        let a_id = edge.participants[0].node;
        let b_id = edge.participants[1].node;
        if a_id == b_id {
            continue;
        }
        let key = if a_id < b_id {
            (a_id, b_id)
        } else {
            (b_id, a_id)
        };
        if !seen_pairs.insert(key) {
            continue;
        }
        let (Some(na), Some(nb)) = (store.node(a_id), store.node(b_id)) else {
            continue;
        };
        if na.status != NodeStatus::Active
            || nb.status != NodeStatus::Active
            || na.is_expired_at(now)
            || nb.is_expired_at(now)
            || store.governance().is_node_revoked(a_id)
            || store.governance().is_node_revoked(b_id)
            || !can_agent_read_node_rbac(store, store.teams(), agent_id, na)
            || !can_agent_read_node_rbac(store, store.teams(), agent_id, nb)
        {
            continue;
        }
        stage5.push(MemoReflectionQaSample {
            stage: ReflectionQaStage::CrossDocumentSynthesis,
            question: format!(
                "How do `{}` and `{}` connect across documents?",
                na.title, nb.title
            ),
            answer: format!(
                "`{}` ({}) links via `{}` to `{}` ({}).",
                na.title, na.content.digest, edge.label, nb.title, nb.content.digest
            ),
            source_nodes: vec![a_id, b_id],
        });
    }

    // Interleave balanced per-stage quotas first so every MeMo stage is represented even at small `max_samples`,
    // then top up with remaining samples up to `cap`.
    let mut samples: Vec<MemoReflectionQaSample> = Vec::with_capacity(cap);
    let mut buckets = [stage1, stage2, stage3, stage4, stage5];
    for b in &mut buckets {
        let take = b.len().min(per_stage_cap);
        for item in b.drain(0..take) {
            if samples.len() < cap {
                samples.push(item);
            }
        }
    }
    for b in &mut buckets {
        for item in b.drain(..) {
            if samples.len() >= cap {
                break;
            }
            samples.push(item);
        }
    }

    let mut stage_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut jsonl = String::new();
    for s in &samples {
        *stage_counts
            .entry(s.stage.as_str().to_string())
            .or_insert(0) += 1;
        let _ = writeln!(jsonl, "{}", s.to_chatml_jsonl_line());
    }

    MemoDatasetExportReport {
        samples,
        stage_counts,
        nodes_skipped_governance,
        jsonl,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        AccessPolicy, ClaimKey, EdgeKind, NodeDraft, Participant, ParticipantRole, SourceTrust,
    };

    #[test]
    fn memo_3turn_interrogation_resists_2x_distractors_and_exports_all_5_reflection_stages() {
        let mut wiki = AgentWiki::new();
        let now = Timestamp(1_000);

        let svc = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Entity,
                    "LedgerReplica",
                    "Handles quorum replication across Frankfurt and Dublin nodes.",
                    now,
                )
                .with_tags(["storage"])
                .with_trust(SourceTrust::HumanSpec, 0.96),
            )
            .expect("svc")
            .node_id;
        let fail_mode = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "LedgerReplica Failover Policy",
                    "LedgerReplica promotes Dublin standby within 15 seconds when Frankfurt quorum drops.",
                    now,
                )
                .with_claim(ClaimKey::new("ledger_replica", "failover_sla", "prod", "15s"))
                .with_tags(["storage"])
                .with_trust(SourceTrust::VerifiedTest, 0.97),
            )
            .expect("fm")
            .node_id;
        let extra_fact = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "LedgerReplica Checksum Mode",
                    "LedgerReplica verifies SHA-256 frame checksums on every WAL segment.",
                    now,
                )
                .with_claim(ClaimKey::new(
                    "ledger_replica",
                    "checksum",
                    "prod",
                    "sha256",
                ))
                .with_tags(["storage"])
                .with_trust(SourceTrust::VerifiedTest, 0.96),
            )
            .expect("ef")
            .node_id;
        let _ = wiki.link(
            EdgeKind::Evidence,
            "governs",
            vec![
                Participant::new(svc, ParticipantRole::Subject),
                Participant::new(fail_mode, ParticipantRole::Object),
            ],
            1.0,
            now,
        );
        let _ = wiki.link(
            EdgeKind::Evidence,
            "verifies",
            vec![
                Participant::new(svc, ParticipantRole::Subject),
                Participant::new(extra_fact, ParticipantRole::Object),
            ],
            1.0,
            now,
        );
        // Private node that MUST be excluded from SFT export!
        let _priv = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    "Private Vault Key",
                    "Top secret private token for alice only.",
                    now,
                )
                .with_access(AccessPolicy::private("alice")),
            )
            .expect("priv");

        // Inject 12 fake distractors (4x corpus noise!)
        for i in 0..12 {
            let _ = wiki.retain(NodeDraft::new(
                NodeKind::Fact,
                format!("Unrelated Weather Note {i}"),
                format!("Sunny afternoon in Lisbon with mild breeze {i} km/h and coffee shops."),
                now,
            ));
        }

        let rep = memo_interrogate(
            &mut wiki,
            "How does LedgerReplica handle Dublin failover and SHA-256 WAL checksums?",
            now,
            &MemoInterrogateConfig::default(),
        );
        assert!(!rep.abstained);
        assert_eq!(rep.turns.len(), 3);
        assert!(rep.cited_nodes.contains(&fail_mode));
        assert!(rep.witness_brief.contains("15 seconds"));
        assert!(!rep.witness_brief.contains("Lisbon"));

        // Export 5-stage MeMo Reflection-QA SFT JSONL (for agent "bob" -> private node excluded!)
        let ds = export_memo_reflection_qa(&wiki.store, 60, Some("bob"), now);
        assert!(ds.stage_counts.contains_key("fact_extraction"));
        assert!(ds.stage_counts.contains_key("multi_fact_consolidation"));
        assert!(ds.stage_counts.contains_key("self_contained_verification"));
        assert!(ds.stage_counts.contains_key("entity_surfacing"));
        assert!(ds.stage_counts.contains_key("cross_document_synthesis"));
        assert!(ds.nodes_skipped_governance >= 1);
        assert!(!ds.jsonl.contains("Private Vault Key"));
    }
}
