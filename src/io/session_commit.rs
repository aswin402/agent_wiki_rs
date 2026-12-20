//! Two-Phase Session Commit, `ov_wm_v2` Working-Memory Compression & `memory_diff.json`
//! (`OpenViking`-inspired, 100% pure-`std` Rust).
//!
//! Committing an agent session runs two deterministic phases:
//! 1. **Phase 1 — Synchronous Lossless Archive:** Persists the raw turn transcript under
//!    `wiki://episodes/...` (`Episode` node) so no conversational evidence is ever lost.
//! 2. **Phase 2 — Working-Memory Compression + 6-Category Memory Distillation + Audit Diff:**
//!    Compresses the transcript into a compact `ov_wm_v2` structured checkpoint (`Task & Goals`,
//!    `Decisions & Preferences`, `Current State & Events`, `Active Pitfalls & Cases`,
//!    `Reusable Patterns`), distills typed memories across `OpenViking`'s 6-category taxonomy
//!    (`Profile`, `Preference`, `Entity`, `Event`, `Case`, `Pattern`) using AGM `retain_node`,
//!    runs deterministic Entity Resolution, and emits a machine-auditable `memory_diff.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::graph::{
    EntityResolutionConfig, HypergraphStore, RetainAction, resolve_duplicate_entities, retain_node,
};
use crate::io::json::JsonValue;
use crate::model::node::estimate_tokens;
use crate::model::{
    BiTemporal, ClaimKey, EdgeKind, MemoryCategory, NodeDraft, NodeId, NodeKind, Opinion,
    Participant, ParticipantRole, SourceTrust, Timestamp,
};
use crate::retrieval::vfs::node_vfs_uri;

/// A single conversational turn submitted to [`commit_session`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTurnInput {
    /// Speaker role (e.g. `"user"`, `"assistant"`, `"tool"`, `"system"`).
    pub role: String,
    /// Raw turn content.
    pub content: String,
    /// Optional logical timestamp for this turn.
    pub timestamp: Option<Timestamp>,
}

impl SessionTurnInput {
    /// Constructs a turn input without an explicit per-turn timestamp.
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            timestamp: None,
        }
    }

    /// Attaches an explicit logical timestamp to this turn.
    #[must_use]
    pub const fn with_timestamp(mut self, ts: Timestamp) -> Self {
        self.timestamp = Some(ts);
        self
    }
}

/// One auditable mutation entry recorded in `memory_diff.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryDiffOp {
    /// Mutation verb: `"added"`, `"updated"`, `"corroborated"`, `"merged"`, or `"skipped"`.
    pub op: String,
    /// Target `wiki://` VFS URI.
    pub uri: String,
    /// Affected node ID, if applicable.
    pub node_id: Option<NodeId>,
    /// Assigned 6-category memory taxonomy, if applicable.
    pub category: Option<MemoryCategory>,
    /// Prior state before update/merge, if any.
    pub before: Option<String>,
    /// New state after commit.
    pub after: String,
}

impl MemoryDiffOp {
    /// Converts this diff operation into a deterministic JSON object.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("op".to_string(), JsonValue::String(self.op.clone()));
        obj.insert("uri".to_string(), JsonValue::String(self.uri.clone()));
        obj.insert(
            "node_id".to_string(),
            match self.node_id {
                Some(id) => JsonValue::String(id.to_string()),
                None => JsonValue::Null,
            },
        );
        obj.insert(
            "category".to_string(),
            match self.category {
                Some(cat) => JsonValue::String(cat.as_str().to_string()),
                None => JsonValue::Null,
            },
        );
        obj.insert(
            "before".to_string(),
            match &self.before {
                Some(b) => JsonValue::String(b.clone()),
                None => JsonValue::Null,
            },
        );
        obj.insert("after".to_string(), JsonValue::String(self.after.clone()));
        JsonValue::Object(obj)
    }
}

/// Complete report returned by [`commit_session`].
#[derive(Debug, Clone)]
pub struct SessionCommitReport {
    /// Session identifier.
    pub session_id: String,
    /// Phase-1 lossless transcript archive node ID.
    pub archive_node_id: NodeId,
    /// `wiki://` VFS URI of the archived transcript.
    pub archive_uri: String,
    /// Phase-2 compressed `ov_wm_v2` working-memory checkpoint node ID.
    pub checkpoint_node_id: NodeId,
    /// `wiki://` VFS URI of the working-memory checkpoint.
    pub checkpoint_uri: String,
    /// Estimated token count of the raw transcript.
    pub raw_tokens: usize,
    /// Estimated token count of the compressed working-memory checkpoint.
    pub compressed_tokens: usize,
    /// Number of typed memories distilled (added/updated/corroborated).
    pub memories_extracted: usize,
    /// Number of duplicate entities canonicalized in Phase 2.
    pub entities_merged: usize,
    /// Ordered list of auditable memory mutations.
    pub diff_ops: Vec<MemoryDiffOp>,
    /// Rendered `ov_wm_v2` structured working-memory Markdown.
    pub working_memory_md: String,
    /// Pretty-printed deterministic `memory_diff.json` audit document.
    pub memory_diff_json: String,
}

/// Parses a session transcript from JSONL (`{"role":..,"content":..}`) or plain text
/// (`User: ...` / `Assistant: ...` lines) into [`SessionTurnInput`] items.
#[must_use]
pub fn parse_session_transcript_text(raw: &str, default_now: Timestamp) -> Vec<SessionTurnInput> {
    let mut turns = Vec::new();
    let mut seq = 0_u64;

    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        // Try JSONL frame first.
        if line.starts_with('{')
            && let Ok(val) = JsonValue::parse(line)
            && let JsonValue::Object(ref obj) = val
        {
            let role = obj
                .get("role")
                .or_else(|| obj.get("speaker"))
                .and_then(JsonValue::as_str)
                .unwrap_or("user")
                .to_string();
            let content = obj
                .get("content")
                .or_else(|| obj.get("text"))
                .or_else(|| obj.get("message"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if !content.is_empty() {
                let ts = obj
                    .get("timestamp")
                    .and_then(JsonValue::as_u64)
                    .map_or_else(
                        || Timestamp(default_now.raw().saturating_add(seq)),
                        Timestamp,
                    );
                turns.push(SessionTurnInput {
                    role,
                    content,
                    timestamp: Some(ts),
                });
                seq += 1;
                continue;
            }
        }

        // Plaintext `Role: text` format.
        let (role, body) = if let Some((lhs, rhs)) = line.split_once(':') {
            let role_norm = lhs.trim().to_ascii_lowercase();
            if matches!(
                role_norm.as_str(),
                "user" | "human" | "assistant" | "agent" | "system" | "tool"
            ) {
                (role_norm, rhs.trim())
            } else {
                ("user".to_string(), line)
            }
        } else {
            ("user".to_string(), line)
        };
        if !body.is_empty() {
            turns.push(SessionTurnInput {
                role,
                content: body.to_string(),
                timestamp: Some(Timestamp(default_now.raw().saturating_add(seq))),
            });
            seq += 1;
        }
    }

    turns
}

/// Executes Two-Phase Session Commit (`OpenViking` `session commit` + `ov_wm_v2` + `memory_diff.json`).
///
/// Phase 1 synchronously archives the lossless transcript. Phase 2 compresses turns into
/// a structured `ov_wm_v2` working-memory checkpoint, distills typed memories across the
/// 6-category taxonomy via AGM belief revision, runs deterministic Entity Resolution, and
/// optionally writes `memory_diff.json` to `diff_out_path`.
pub fn commit_session(
    store: &mut HypergraphStore,
    session_id: &str,
    project_scope: Option<&str>,
    turns: &[SessionTurnInput],
    diff_out_path: Option<&Path>,
    now: Timestamp,
) -> Result<SessionCommitReport> {
    let clean_sid = session_id.trim();
    let sid = if clean_sid.is_empty() {
        "session-default"
    } else {
        clean_sid
    };

    // --- Phase 1: Synchronous Lossless Transcript Archive ---
    let mut raw_transcript = String::new();
    let _ = writeln!(raw_transcript, "# Session Transcript: {sid}\n");
    for (idx, turn) in turns.iter().enumerate() {
        let ts = turn.timestamp.unwrap_or(now);
        let _ = writeln!(
            raw_transcript,
            "### Turn {} [{} @ t={}]\n{}\n",
            idx + 1,
            turn.role,
            ts.raw(),
            turn.content.trim()
        );
    }
    let raw_tokens = estimate_tokens(&raw_transcript);

    let mut archive_draft = NodeDraft::new(
        NodeKind::Episode,
        format!("Session Archive: {sid}"),
        raw_transcript,
        now,
    )
    .with_digest(format!(
        "Lossless archive of session '{sid}' ({} turns, {raw_tokens}t)",
        turns.len()
    ))
    .with_tags(vec!["session-archive".to_string(), sid.to_string()]);
    if let Some(proj) = project_scope {
        archive_draft = archive_draft.with_project_scope(proj);
    }
    let archive_node_id = store.insert_raw_node(archive_draft);
    let archive_uri = uri_for_id(store, archive_node_id);

    // --- Phase 2A: `ov_wm_v2` Structured Working-Memory Compression ---
    let extracted = extract_working_memory_and_candidates(sid, turns);
    let working_memory_md = render_working_memory_v2(sid, &extracted);
    let compressed_tokens = estimate_tokens(&working_memory_md);

    let mut ckpt_draft = NodeDraft::new(
        NodeKind::WikiPage,
        format!("Working Memory Checkpoint: {sid}"),
        working_memory_md.clone(),
        now,
    )
    .with_digest(format!(
        "ov_wm_v2 working memory for '{sid}' ({raw_tokens}t -> {compressed_tokens}t)"
    ))
    .with_tags(vec![
        "working-memory".to_string(),
        "ov_wm_v2".to_string(),
        sid.to_string(),
    ]);
    if let Some(proj) = project_scope {
        ckpt_draft = ckpt_draft.with_project_scope(proj);
    }
    let checkpoint_node_id = store.insert_raw_node(ckpt_draft);
    let checkpoint_uri = uri_for_id(store, checkpoint_node_id);
    let _ = store.add_hyperedge(
        EdgeKind::Evidence,
        "session_working_memory",
        vec![
            Participant::new(checkpoint_node_id, ParticipantRole::Subject),
            Participant::new(archive_node_id, ParticipantRole::Source),
        ],
        1.0,
        Opinion::from_source(SourceTrust::CuratedWiki, 0.95),
        BiTemporal::new(now, now),
    );

    // --- Phase 2B: 6-Category Memory Distillation via AGM `retain_node` ---
    let mut diff_ops = Vec::new();
    let mut memories_extracted = 0_usize;

    for cand in &extracted.candidates {
        let mut draft = NodeDraft::new(cand.kind, cand.title.clone(), cand.body.clone(), now)
            .with_digest(cand.summary.clone())
            .with_memory_category(cand.category)
            .with_tags(vec![
                "session-memory".to_string(),
                cand.category.as_str().to_string(),
                sid.to_string(),
            ])
            .with_trust(cand.trust, 0.86);
        if let Some(proj) = project_scope {
            draft = draft.with_project_scope(proj);
        }
        if let Some(ref ck) = cand.claim_key {
            draft = draft.with_claim(ck.clone());
        }

        let outcome = retain_node(store, draft)?;
        let node_uri = uri_for_id(store, outcome.node_id);
        let prior_summary = outcome
            .superseded_nodes
            .first()
            .and_then(|&id| store.node(id))
            .map(|n| n.content.digest.clone());

        let op_verb = match outcome.action {
            RetainAction::Expanded => "added",
            RetainAction::Corroborated => "corroborated",
            RetainAction::UpdatedTemporal | RetainAction::RevisedOverride => "updated",
            RetainAction::QuarantinedDisputed | RetainAction::FlaggedConflict => "skipped",
        };
        if op_verb != "skipped" {
            memories_extracted += 1;
            let _ = store.add_hyperedge(
                EdgeKind::Evidence,
                format!("session_commit_{}", cand.category.as_str()),
                vec![
                    Participant::new(outcome.node_id, ParticipantRole::Subject),
                    Participant::new(archive_node_id, ParticipantRole::Source),
                ],
                0.95,
                Opinion::from_source(cand.trust, 0.90),
                BiTemporal::new(now, now),
            );
        }

        diff_ops.push(MemoryDiffOp {
            op: op_verb.to_string(),
            uri: node_uri,
            node_id: Some(outcome.node_id),
            category: Some(cand.category),
            before: prior_summary,
            after: cand.summary.clone(),
        });
    }

    // --- Phase 2C: Deterministic Entity Resolution ---
    let er_report = resolve_duplicate_entities(store, EntityResolutionConfig::default(), now);
    for merge in &er_report.merges {
        let canonical_uri = uri_for_id(store, merge.canonical_id);
        diff_ops.push(MemoryDiffOp {
            op: "merged".to_string(),
            uri: canonical_uri,
            node_id: Some(merge.canonical_id),
            category: Some(MemoryCategory::Entity),
            before: Some(merge.merged_title.clone()),
            after: format!("{} ({})", merge.canonical_title, merge.reason),
        });
    }

    // --- Phase 2D: Emit Deterministic `memory_diff.json` ---
    let memory_diff_json = build_memory_diff_json(
        sid,
        now,
        &archive_uri,
        &checkpoint_uri,
        raw_tokens,
        compressed_tokens,
        &diff_ops,
    );
    if let Some(out_path) = diff_out_path {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, &memory_diff_json)?;
    }

    Ok(SessionCommitReport {
        session_id: sid.to_string(),
        archive_node_id,
        archive_uri,
        checkpoint_node_id,
        checkpoint_uri,
        raw_tokens,
        compressed_tokens,
        memories_extracted,
        entities_merged: er_report.merges.len(),
        diff_ops,
        working_memory_md,
        memory_diff_json,
    })
}

struct DistilledCandidate {
    category: MemoryCategory,
    kind: NodeKind,
    title: String,
    summary: String,
    body: String,
    claim_key: Option<ClaimKey>,
    trust: SourceTrust,
}

struct ExtractedSession {
    title: String,
    goals: Vec<String>,
    decisions: Vec<String>,
    events: Vec<String>,
    pitfalls: Vec<String>,
    patterns: Vec<String>,
    candidates: Vec<DistilledCandidate>,
}

fn extract_working_memory_and_candidates(
    session_id: &str,
    turns: &[SessionTurnInput],
) -> ExtractedSession {
    let mut title = format!("Session {session_id}");
    for turn in turns {
        let role = turn.role.to_ascii_lowercase();
        let trimmed = turn.content.trim();
        if !trimmed.is_empty() && (role == "user" || role == "human" || turns.len() == 1) {
            title = truncate_clean(trimmed, 76);
            break;
        }
    }

    let mut goals = Vec::new();
    let mut decisions = Vec::new();
    let mut events = Vec::new();
    let mut pitfalls = Vec::new();
    let mut patterns = Vec::new();
    let mut candidates = Vec::new();
    let mut seen_summaries = BTreeSet::new();

    for turn in turns {
        let role_low = turn.role.to_ascii_lowercase();
        let is_user = matches!(role_low.as_str(), "user" | "human");

        for raw_sentence in split_turn_sentences(&turn.content) {
            let sent = raw_sentence.trim();
            if sent.len() < 12 {
                continue;
            }
            let low = sent.to_ascii_lowercase();
            let short = truncate_clean(sent, 110);

            // Detect goal statements from user turns.
            if is_user
                && goals.len() < 4
                && (low.contains("need to ")
                    || low.contains("let's ")
                    || low.contains("implement ")
                    || low.contains("fix ")
                    || low.contains("build ")
                    || low.contains("goal:")
                    || low.contains("migrate ")
                    || low.contains("add "))
                && !goals.contains(&short)
            {
                goals.push(short.clone());
            }

            // Classify into OpenViking's 6-category taxonomy.
            let classified = classify_memory_sentence(sent, &low, is_user);
            if let Some((cat, kind, subject, pred, trust)) = classified {
                match cat {
                    MemoryCategory::Profile | MemoryCategory::Preference => {
                        if decisions.len() < 6 && !decisions.contains(&short) {
                            decisions.push(short.clone());
                        }
                    }
                    MemoryCategory::Event => {
                        if events.len() < 6 && !events.contains(&short) {
                            events.push(short.clone());
                        }
                    }
                    MemoryCategory::Case => {
                        if pitfalls.len() < 6 && !pitfalls.contains(&short) {
                            pitfalls.push(short.clone());
                        }
                    }
                    MemoryCategory::Pattern => {
                        if patterns.len() < 6 && !patterns.contains(&short) {
                            patterns.push(short.clone());
                        }
                    }
                    MemoryCategory::Entity => {}
                }

                let dedup_key = format!("{}:{}", cat.as_str(), low);
                if seen_summaries.insert(dedup_key) && candidates.len() < 24 {
                    let claim_key = if matches!(
                        cat,
                        MemoryCategory::Profile
                            | MemoryCategory::Preference
                            | MemoryCategory::Event
                    ) {
                        Some(ClaimKey::new(
                            &subject,
                            &pred,
                            "session",
                            &truncate_clean(sent, 72),
                        ))
                    } else {
                        None
                    };
                    candidates.push(DistilledCandidate {
                        category: cat,
                        kind,
                        title: format!("[{}] {}", cat.as_str(), truncate_clean(sent, 56)),
                        summary: short,
                        body: sent.to_string(),
                        claim_key,
                        trust,
                    });
                }
            }
        }
    }

    if goals.is_empty() && !turns.is_empty() {
        goals.push(title.clone());
    }

    ExtractedSession {
        title,
        goals,
        decisions,
        events,
        pitfalls,
        patterns,
        candidates,
    }
}

fn classify_memory_sentence(
    sent: &str,
    low: &str,
    is_user: bool,
) -> Option<(MemoryCategory, NodeKind, String, String, SourceTrust)> {
    // 1. User Profile (identity, role, stack ownership).
    if is_user
        && (low.contains("my name is ")
            || low.contains("i am a ")
            || low.contains("i'm a ")
            || low.contains("i work on ")
            || low.contains("my role is ")
            || low.contains("my team "))
    {
        return Some((
            MemoryCategory::Profile,
            NodeKind::Fact,
            "user".to_string(),
            "profile".to_string(),
            SourceTrust::HumanSpec,
        ));
    }

    // 2. User Preferences / Coding Conventions.
    if low.contains("prefer ")
        || low.contains("preference")
        || low.contains("always use ")
        || low.contains("never use ")
        || low.contains("don't use ")
        || low.contains("do not use ")
        || low.contains("convention:")
        || low.contains("decided to use ")
        || low.contains("strictly use ")
    {
        let pred = extract_preference_slot(low);
        return Some((
            MemoryCategory::Preference,
            NodeKind::Fact,
            "user".to_string(),
            pred,
            if is_user {
                SourceTrust::HumanSpec
            } else {
                SourceTrust::CuratedWiki
            },
        ));
    }

    // 3. Agent Reusable Patterns / Procedures.
    if low.contains("pattern:")
        || low.contains("workflow:")
        || low.contains("runbook:")
        || low.contains("best practice")
        || low.contains("reusable pattern")
        || low.contains("whenever ")
        || low.contains("checklist:")
    {
        return Some((
            MemoryCategory::Pattern,
            NodeKind::Skill,
            "agent".to_string(),
            "pattern".to_string(),
            SourceTrust::CuratedWiki,
        ));
    }

    // 4. Agent Troubleshooting Cases / Pitfalls.
    if low.contains("root cause")
        || low.contains("workaround")
        || low.contains("pitfall")
        || low.contains("bug was ")
        || low.contains("fixed by ")
        || low.contains("fixed the ")
        || low.contains("failed because")
        || low.contains("error caused by")
        || low.contains("avoid ")
    {
        return Some((
            MemoryCategory::Case,
            NodeKind::Episode,
            "agent".to_string(),
            "case".to_string(),
            SourceTrust::AgentObserved,
        ));
    }

    // 5. Historical Events / Milestones (protected from time decay!).
    if low.contains("deployed ")
        || low.contains("released ")
        || low.contains("shipped ")
        || low.contains("migrated ")
        || low.contains("outage")
        || low.contains("incident ")
        || low.contains("launched ")
        || low.contains("completed migration")
    {
        return Some((
            MemoryCategory::Event,
            NodeKind::Fact,
            "timeline".to_string(),
            format!("event_{}", slug_first_words(sent, 3)),
            SourceTrust::CuratedWiki,
        ));
    }

    None
}

fn extract_preference_slot(low: &str) -> String {
    for topic in [
        "rust",
        "python",
        "typescript",
        "postgres",
        "sqlite",
        "docker",
        "testing",
        "logging",
        "formatting",
        "git",
        "wal",
        "api",
        "error",
        "async",
        "zero-dependency",
    ] {
        if low.contains(topic) {
            return format!("preference_{topic}");
        }
    }
    format!("preference_{}", slug_first_words(low, 2))
}

fn slug_first_words(text: &str, max_words: usize) -> String {
    let mut parts = Vec::new();
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        let w = raw.to_ascii_lowercase();
        if w.len() >= 3
            && !matches!(
                w.as_str(),
                "the" | "and" | "for" | "with" | "that" | "this" | "from" | "use" | "prefer"
            )
        {
            parts.push(w);
            if parts.len() >= max_words {
                break;
            }
        }
    }
    if parts.is_empty() {
        "general".to_string()
    } else {
        parts.join("_")
    }
}

fn split_turn_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim().trim_start_matches(['-', '*', '•', ' ']);
        if trimmed.is_empty() {
            continue;
        }
        let mut cur = String::new();
        for ch in trimmed.chars() {
            cur.push(ch);
            if matches!(ch, '.' | '!' | '?' | ';') && cur.len() >= 18 {
                let piece = cur.trim().to_string();
                if !piece.is_empty() {
                    out.push(piece);
                }
                cur.clear();
            }
        }
        let rem = cur.trim().to_string();
        if !rem.is_empty() {
            out.push(rem);
        }
    }
    out
}

fn render_working_memory_v2(session_id: &str, ex: &ExtractedSession) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Working Memory (`ov_wm_v2`) — {session_id}\n");
    let _ = writeln!(out, "## Session Title\n- {}\n", ex.title);

    out.push_str("## Task & Goals\n");
    for g in &ex.goals {
        let _ = writeln!(out, "- {g}");
    }
    out.push('\n');

    if !ex.decisions.is_empty() {
        out.push_str("## Decisions & Preferences\n");
        for d in &ex.decisions {
            let _ = writeln!(out, "- {d}");
        }
        out.push('\n');
    }

    if !ex.events.is_empty() {
        out.push_str("## Current State & Events\n");
        for ev in &ex.events {
            let _ = writeln!(out, "- {ev}");
        }
        out.push('\n');
    }

    if !ex.pitfalls.is_empty() {
        out.push_str("## Active Pitfalls & Cases\n");
        for p in &ex.pitfalls {
            let _ = writeln!(out, "- {p}");
        }
        out.push('\n');
    }

    if !ex.patterns.is_empty() {
        out.push_str("## Reusable Patterns\n");
        for pat in &ex.patterns {
            let _ = writeln!(out, "- {pat}");
        }
        out.push('\n');
    }

    out
}

fn uri_for_id(store: &HypergraphStore, id: NodeId) -> String {
    store
        .node(id)
        .map_or_else(|| format!("wiki://nodes/{id}"), node_vfs_uri)
}

fn build_memory_diff_json(
    session_id: &str,
    now: Timestamp,
    archive_uri: &str,
    checkpoint_uri: &str,
    raw_tokens: usize,
    compressed_tokens: usize,
    ops: &[MemoryDiffOp],
) -> String {
    let mut root = BTreeMap::new();
    root.insert(
        "schema".to_string(),
        JsonValue::String("memory_diff/v1".to_string()),
    );
    root.insert(
        "session_id".to_string(),
        JsonValue::String(session_id.to_string()),
    );
    #[allow(clippy::cast_precision_loss)]
    root.insert(
        "committed_at".to_string(),
        JsonValue::Number(now.raw() as f64),
    );
    root.insert(
        "archive_uri".to_string(),
        JsonValue::String(archive_uri.to_string()),
    );
    root.insert(
        "checkpoint_uri".to_string(),
        JsonValue::String(checkpoint_uri.to_string()),
    );
    #[allow(clippy::cast_precision_loss)]
    root.insert(
        "raw_tokens".to_string(),
        JsonValue::Number(raw_tokens as f64),
    );
    #[allow(clippy::cast_precision_loss)]
    root.insert(
        "compressed_tokens".to_string(),
        JsonValue::Number(compressed_tokens as f64),
    );
    root.insert(
        "ops".to_string(),
        JsonValue::Array(ops.iter().map(MemoryDiffOp::to_json).collect()),
    );
    JsonValue::Object(root).to_json_string()
}

fn truncate_clean(text: &str, max_chars: usize) -> String {
    let single_line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for ch in single_line.chars().take(max_chars) {
        out.push(ch);
    }
    if single_line.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_phase_session_commit_compresses_distills_categories_and_emits_memory_diff() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(500);
        let turns = vec![
            SessionTurnInput::new(
                "user",
                "I am a systems engineer working on AgentWiki. I always use pure-std Rust with zero external crates and never use unsafe code. We need to fix the WAL checksum truncation bug.",
            ),
            SessionTurnInput::new(
                "assistant",
                "Root cause: partial tail frames lacked CRC32 boundary validation and failed because EOF happened mid-line. Fixed by skipping truncated tail frames cleanly during replay.",
            ),
            SessionTurnInput::new(
                "assistant",
                "Pattern: whenever compacting a WAL journal, write to a temporary file, fsync, atomic rename, then truncate the journal. Released v0.5.0 after passing all 78 unit tests.",
            ),
        ];

        let report = commit_session(&mut store, "sess-wal-01", Some("core"), &turns, None, now)
            .expect("session commit succeeds");

        assert!(store.node(report.archive_node_id).is_some());
        assert!(store.node(report.checkpoint_node_id).is_some());
        assert!(report.working_memory_md.contains("## Task & Goals"));
        assert!(
            report
                .working_memory_md
                .contains("## Decisions & Preferences")
        );
        assert!(
            report
                .working_memory_md
                .contains("## Active Pitfalls & Cases")
        );
        assert!(report.working_memory_md.contains("## Reusable Patterns"));
        assert!(report.memories_extracted >= 4);

        let categories: BTreeSet<MemoryCategory> = report
            .diff_ops
            .iter()
            .filter_map(|op| op.category)
            .collect();
        assert!(categories.contains(&MemoryCategory::Profile));
        assert!(categories.contains(&MemoryCategory::Preference));
        assert!(categories.contains(&MemoryCategory::Case));
        assert!(categories.contains(&MemoryCategory::Pattern));
        assert!(categories.contains(&MemoryCategory::Event));

        // Verify Event memory got routed into wiki://user/memories/events/...
        assert!(
            report
                .diff_ops
                .iter()
                .any(|op| op.uri.starts_with("wiki://user/memories/events/"))
        );
        // Verify Preference memory got routed into wiki://user/memories/preferences/...
        assert!(
            report
                .diff_ops
                .iter()
                .any(|op| op.uri.starts_with("wiki://user/memories/preferences/"))
        );
        // Verify Case memory got routed into wiki://agent/memories/cases/...
        assert!(
            report
                .diff_ops
                .iter()
                .any(|op| op.uri.starts_with("wiki://agent/memories/cases/"))
        );

        // Verify memory_diff.json parses cleanly as valid JSON.
        let parsed = JsonValue::parse(&report.memory_diff_json).expect("valid memory_diff.json");
        assert_eq!(
            parsed.field("schema").and_then(JsonValue::as_str),
            Some("memory_diff/v1")
        );
        assert_eq!(
            parsed.field("session_id").and_then(JsonValue::as_str),
            Some("sess-wal-01")
        );
    }
}
