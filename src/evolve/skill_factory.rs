//! Incremental Cross-Page Wiki Synthesis & Knowledge-to-Skill Factory
//! (`VectifyAI/OpenKB`-inspired, pure `std` Rust, zero external crates).
//!
//! 1. **Incremental Cross-Page Synthesis (`compile_source_into_wiki`)**: When a new raw source
//!    arrives, retains it as an immutable `RawSource` (with privacy redaction), discovers
//!    overlapping active `WikiPage`/`Entity` nodes, weaves grounded `[[source]]` cross-references
//!    into them, and surfaces explicit `## Contradictions & Disagreements` callouts +
//!    `EdgeKind::Contradicts` edges whenever numeric or normative claims clash.
//! 2. **Knowledge-to-Skill Factory (`synthesize_domain_skill`)**: Compiles a `NodeSet` or
//!    topic neighborhood (verified facts, `CodingRules`, `SkillFailsUnder` pitfalls, and
//!    `Demonstrates` examples) directly into a ready-to-install, `AgentShield`-clean,
//!    `SHACL`-compliant `SKILL.md` node — even with zero prior agent execution episodes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::evolve::governance::{GraphShapePolicy, validate_graph_shape};
use crate::evolve::privacy::{PrivacyConfig, sanitize_for_memory};
use crate::evolve::shield::{SecuritySeverity, scan_text_security};
use crate::graph::{
    HypergraphStore, add_to_node_sets, is_node_set_anchor, node_sets_of, retain_node,
};
use crate::model::{
    BiTemporal, EdgeKind, MemoryCategory, NodeDraft, NodeId, NodeKind, NodeStatus, Opinion,
    Participant, ParticipantRole, SourceTrust, TierContent, Timestamp,
};
use crate::retrieval::tokenizer::tokenize;

/// Type of cross-page edit applied during [`compile_source_into_wiki`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossPageUpdateKind {
    /// Existing page gained a grounded `[[source]]` cross-reference + `Supports`/`WikiLink` edge.
    CrossReferenced,
    /// Existing page disagreed with the new source; `## Contradictions & Disagreements` callout +
    /// `EdgeKind::Contradicts` edge were appended.
    ContradictionFlagged,
}

impl CrossPageUpdateKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CrossReferenced => "cross_referenced",
            Self::ContradictionFlagged => "contradiction_flagged",
        }
    }
}

/// Summary of a single existing wiki page updated during [`compile_source_into_wiki`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossPageUpdate {
    /// Updated existing wiki/entity node ID.
    pub target_node_id: NodeId,
    /// Updated existing node title.
    pub target_title: String,
    /// Whether this was a clean cross-reference or a flagged contradiction.
    pub kind: CrossPageUpdateKind,
    /// Human-readable rationale / conflicting snippet summary.
    pub detail: String,
}

/// Report returned by [`compile_source_into_wiki`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossPageCompileReport {
    /// Newly retained `RawSource` node ID.
    pub source_node_id: NodeId,
    /// Canonical title of the retained source.
    pub source_title: String,
    /// Existing wiki pages updated across the hypergraph.
    pub updated_pages: Vec<CrossPageUpdate>,
    /// Number of contradictions explicitly surfaced and linked.
    pub contradiction_count: usize,
    /// Number of cross-page `WikiLink`/`Supports` links created.
    pub cross_links_added: usize,
}

/// Ingests a new raw source and incrementally compiles it across all related existing
/// `WikiPage` and `Entity` nodes, surfacing contradictions explicitly instead of silently overwriting.
pub fn compile_source_into_wiki(
    store: &mut HypergraphStore,
    title: &str,
    body: &str,
    source_loc: Option<&str>,
    project_scope: Option<&str>,
    now: Timestamp,
) -> Result<CrossPageCompileReport> {
    if title.trim().is_empty() || body.trim().is_empty() {
        return Err(WikiError::InvalidInput(
            "source title and body must be non-empty".to_string(),
        ));
    }

    let sanitized = sanitize_for_memory(body, &PrivacyConfig::default());
    let clean_body = sanitized.cleaned;
    let clean_title = title.trim().to_string();

    let mut source_draft = NodeDraft::new(NodeKind::RawSource, &clean_title, &clean_body, now);
    source_draft.source_trust = SourceTrust::HumanSpec;
    source_draft.source_loc = source_loc.map(str::to_string);
    source_draft.project_scope = project_scope.map(str::to_string);
    source_draft.tags.push("compiled-source".to_string());
    let source_node_id = retain_node(store, source_draft)?.node_id;

    let src_tokens: BTreeSet<String> = significant_tokens(&clean_title)
        .into_iter()
        .chain(significant_tokens(&clean_body))
        .collect();
    let src_lower = clean_body.to_ascii_lowercase();
    let src_sentences = split_sentences(&clean_body);
    let src_summary = first_substantive_line(&clean_body, 160);

    // Discover related active WikiPage / Entity nodes (deterministic NodeId order).
    let candidates: Vec<(NodeId, String, String, bool)> = store
        .nodes()
        .filter(|n| {
            n.id != source_node_id
                && n.status == NodeStatus::Active
                && !is_node_set_anchor(n)
                && matches!(n.kind, NodeKind::WikiPage | NodeKind::Entity)
        })
        .filter(|n| {
            let title_low = n.title.to_ascii_lowercase();
            let title_mentioned = title_low.len() >= 4 && src_lower.contains(&title_low);
            let title_toks: BTreeSet<String> = significant_tokens(&n.title).into_iter().collect();
            let heading_toks: BTreeSet<String> = n
                .content
                .full
                .lines()
                .filter(|l| l.trim_start().starts_with('#'))
                .flat_map(significant_tokens)
                .collect();
            let title_or_heading_overlap = src_tokens.intersection(&title_toks).count()
                + src_tokens.intersection(&heading_toks).count();
            let page_toks: BTreeSet<String> = title_toks
                .into_iter()
                .chain(significant_tokens(&n.content.full))
                .collect();
            let overlap = src_tokens.intersection(&page_toks).count();
            title_mentioned || (title_or_heading_overlap >= 1 && overlap >= 2)
        })
        .map(|n| (n.id, n.title.clone(), n.content.full.clone(), n.immutable))
        .collect();

    let mut updated_pages = Vec::new();
    let mut contradiction_count = 0_usize;
    let mut cross_links_added = 0_usize;

    for (target_id, target_title, target_body, is_immutable) in candidates {
        let target_sentences = split_sentences(&target_body);
        let conflict = detect_claim_contradiction(&target_sentences, &src_sentences);
        let marker = format!("[[{clean_title}]]");

        if let Some((existing_claim, new_claim)) = conflict {
            contradiction_count += 1;
            link_pair(
                store,
                EdgeKind::Contradicts,
                source_node_id,
                target_id,
                0.85,
                now,
            );
            link_pair(
                store,
                EdgeKind::WikiLink,
                target_id,
                source_node_id,
                0.70,
                now,
            );
            cross_links_added += 1;

            if !is_immutable
                && let Some(node) = store.node_mut(target_id)
                && !node.content.full.contains(&marker)
            {
                let mut next_body = node.content.full.clone();
                if !next_body.contains("## Contradictions & Disagreements") {
                    next_body.push_str("\n\n## Contradictions & Disagreements\n");
                }
                let _ = writeln!(
                    next_body,
                    "- Conflict with {marker}: existing `{}` vs incoming `{}`",
                    truncate_inline(&existing_claim, 100),
                    truncate_inline(&new_claim, 100)
                );
                let digest = node.content.digest.clone();
                node.content =
                    TierContent::new(node.kind, &node.title, &node.tags, digest, next_body);
                node.version += 1;
            }
            updated_pages.push(CrossPageUpdate {
                target_node_id: target_id,
                target_title,
                kind: CrossPageUpdateKind::ContradictionFlagged,
                detail: format!(
                    "existing `{}` vs incoming `{}`",
                    truncate_inline(&existing_claim, 80),
                    truncate_inline(&new_claim, 80)
                ),
            });
        } else {
            link_pair(
                store,
                EdgeKind::Supports,
                source_node_id,
                target_id,
                0.80,
                now,
            );
            link_pair(
                store,
                EdgeKind::WikiLink,
                target_id,
                source_node_id,
                0.75,
                now,
            );
            cross_links_added += 1;

            if !is_immutable
                && let Some(node) = store.node_mut(target_id)
                && !node.content.full.contains(&marker)
            {
                let mut next_body = node.content.full.clone();
                if !next_body.contains("## Sources & Cross-References") {
                    next_body.push_str("\n\n## Sources & Cross-References\n");
                }
                let _ = writeln!(next_body, "- {marker}: {src_summary}");
                let digest = node.content.digest.clone();
                node.content =
                    TierContent::new(node.kind, &node.title, &node.tags, digest, next_body);
                node.version += 1;
            }
            updated_pages.push(CrossPageUpdate {
                target_node_id: target_id,
                target_title,
                kind: CrossPageUpdateKind::CrossReferenced,
                detail: src_summary.clone(),
            });
        }
    }

    Ok(CrossPageCompileReport {
        source_node_id,
        source_title: clean_title,
        updated_pages,
        contradiction_count,
        cross_links_added,
    })
}

/// Configuration for [`synthesize_domain_skill`].
#[derive(Debug, Clone)]
pub struct SkillFactoryConfig {
    /// Maximum core rules included in the generated `SKILL.md` (default `8`).
    pub max_rules: usize,
    /// Maximum pitfalls included in the generated `SKILL.md` (default `6`).
    pub max_pitfalls: usize,
    /// Maximum examples included in the generated `SKILL.md` (default `4`).
    pub max_examples: usize,
    /// Minimum Subjective Logic projected belief required to cite a node (default `0.50`).
    pub min_belief: f64,
    /// Optional project scope filter and assignment for the generated skill.
    pub project_scope: Option<String>,
    /// Optional `NodeSet` to pull evidence from and enroll the generated skill into.
    pub node_set: Option<String>,
    /// Whether to validate the synthesized skill against `GraphShapePolicy` (`SHACL`).
    pub enforce_shacl: bool,
}

impl Default for SkillFactoryConfig {
    fn default() -> Self {
        Self {
            max_rules: 8,
            max_pitfalls: 6,
            max_examples: 4,
            min_belief: 0.50,
            project_scope: None,
            node_set: None,
            enforce_shacl: true,
        }
    }
}

/// Output report returned by [`synthesize_domain_skill`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillFactoryReport {
    /// Retained `NodeKind::Skill` ID (`None` if blocked by `AgentShield` or zero matching sources).
    pub skill_node_id: Option<NodeId>,
    /// Canonical title of the synthesized skill.
    pub skill_title: String,
    /// Number of hypergraph nodes synthesized into the skill.
    pub sources_synthesized: usize,
    /// Number of actionable rules compiled into `## Core Rules`.
    pub rules_extracted: usize,
    /// Number of pitfalls compiled into `## Pitfalls & Failure Modes`.
    pub pitfalls_extracted: usize,
    /// Number of grounded examples compiled into `## Grounded Examples`.
    pub examples_extracted: usize,
    /// Whether `AgentShield` scanned the synthesized skill with zero Critical/High findings.
    pub shield_passed: bool,
    /// Whether the retained skill satisfied `SHACL` `GraphShapePolicy`.
    pub shacl_passed: bool,
    /// Complete rendered `SKILL.md` body.
    pub rendered_skill_md: String,
    /// Diagnostic notes or warnings.
    pub notes: Vec<String>,
}

/// Compiles a `NodeSet` or topic neighborhood directly into a governed, grounded, `AgentShield`-clean,
/// `SHACL`-compliant `NodeKind::Skill` node — without needing prior execution episodes.
pub fn synthesize_domain_skill(
    store: &mut HypergraphStore,
    topic_or_nodeset: &str,
    skill_title: &str,
    cfg: &SkillFactoryConfig,
    now: Timestamp,
) -> Result<SkillFactoryReport> {
    let topic = topic_or_nodeset.trim();
    let title = if skill_title.trim().is_empty() {
        format!("{topic} Operating Skill")
    } else {
        skill_title.trim().to_string()
    };
    if topic.is_empty() {
        return Err(WikiError::InvalidInput(
            "topic_or_nodeset must be non-empty".to_string(),
        ));
    }

    let topic_tokens: BTreeSet<String> = significant_tokens(topic).into_iter().collect();
    let explicit_set = cfg
        .node_set
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // Collect grounded candidate source nodes.
    let mut matched_ids: BTreeSet<NodeId> = BTreeSet::new();
    let mut entity_ids: BTreeSet<NodeId> = BTreeSet::new();
    let mut pitfalls: Vec<String> = Vec::new();
    let mut examples: Vec<String> = Vec::new();
    let mut rules: Vec<String> = Vec::new();
    let mut source_citations: BTreeMap<NodeId, String> = BTreeMap::new();

    for node in store.nodes() {
        if node.status != NodeStatus::Active || is_node_set_anchor(node) {
            continue;
        }
        if matches!(node.kind, NodeKind::Episode) {
            continue;
        }
        if node.opinion.projected_probability() < cfg.min_belief {
            continue;
        }
        if let Some(ref ps) = cfg.project_scope
            && node
                .project_scope
                .as_deref()
                .is_some_and(|np| !np.eq_ignore_ascii_case(ps))
        {
            continue;
        }

        let topic_low = topic.to_ascii_lowercase();
        let sets = node_sets_of(store, node.id);
        let in_named_set = sets.iter().any(|s| {
            s.eq_ignore_ascii_case(topic)
                || explicit_set.is_some_and(|es| s.eq_ignore_ascii_case(es))
        });
        let topic_match = if explicit_set.is_some() {
            false
        } else if !topic_tokens.is_empty() {
            let exact_phrase = node.title.to_ascii_lowercase().contains(&topic_low)
                || node
                    .content
                    .digest
                    .to_ascii_lowercase()
                    .contains(&topic_low);
            let node_toks: BTreeSet<String> = significant_tokens(&node.title)
                .into_iter()
                .chain(node.tags.iter().flat_map(|t| significant_tokens(t)))
                .chain(significant_tokens(&node.content.digest))
                .collect();
            let min_overlap = topic_tokens.len().div_ceil(2).max(1);
            exact_phrase || topic_tokens.intersection(&node_toks).count() >= min_overlap
        } else {
            false
        };

        if !(in_named_set || topic_match) {
            continue;
        }

        matched_ids.insert(node.id);
        source_citations.insert(node.id, node.title.clone());
        if node.kind == NodeKind::Entity {
            entity_ids.insert(node.id);
        }

        let is_coding_rule = node
            .custom_category
            .as_deref()
            .is_some_and(|c| c.eq_ignore_ascii_case("coding_rules"))
            || matches!(node.memory_category, Some(MemoryCategory::Preference));
        let snippet = first_substantive_line(&node.content.full, 180);

        if is_coding_rule {
            rules.push(format!("{} (source: [[{}]])", snippet, node.title));
        } else {
            for sent in split_sentences(&node.content.full) {
                let low = sent.to_ascii_lowercase();
                if has_pitfall_cue(&low) && pitfalls.len() < cfg.max_pitfalls {
                    pitfalls.push(format!(
                        "{} (source: [[{}]])",
                        truncate_inline(&sent, 160),
                        node.title
                    ));
                } else if has_normative_cue(&low) && rules.len() < cfg.max_rules {
                    rules.push(format!(
                        "{} (source: [[{}]])",
                        truncate_inline(&sent, 160),
                        node.title
                    ));
                }
            }
            if rules.len() < cfg.max_rules
                && matches!(node.kind, NodeKind::Fact | NodeKind::WikiPage)
                && !snippet.is_empty()
            {
                let entry = format!("{} (source: [[{}]])", snippet, node.title);
                if !rules.contains(&entry) {
                    rules.push(entry);
                }
            }
        }

        if let Some(ref loc) = node.source_loc
            && examples.len() < cfg.max_examples
        {
            examples.push(format!(
                "`{}` ({loc}): {}",
                node.title,
                truncate_inline(&node.content.digest, 120)
            ));
        } else if node.content.full.contains("```") && examples.len() < cfg.max_examples {
            examples.push(format!(
                "See grounded snippet in [[{}]]: {}",
                node.title,
                truncate_inline(&node.content.digest, 120)
            ));
        }
    }

    // Harvest graph-linked pitfalls (`SkillFailsUnder` / `Contradicts`) & examples (`Demonstrates`).
    for &nid in &matched_ids {
        for &eid in store.incident_edges(nid) {
            if let Some(edge) = store.edge(eid)
                && edge.temporal.valid_to.is_none()
            {
                for p in &edge.participants {
                    if p.node != nid
                        && let Some(nb) = store.node(p.node)
                        && nb.status == NodeStatus::Active
                        && !is_node_set_anchor(nb)
                    {
                        if matches!(edge.kind, EdgeKind::SkillFailsUnder | EdgeKind::Contradicts)
                            && pitfalls.len() < cfg.max_pitfalls
                        {
                            let entry = format!(
                                "{}: {} (source: [[{}]])",
                                nb.title,
                                truncate_inline(&nb.content.digest, 140),
                                nb.title
                            );
                            if !pitfalls.contains(&entry) {
                                pitfalls.push(entry);
                            }
                        } else if edge.kind == EdgeKind::Demonstrates
                            && examples.len() < cfg.max_examples
                        {
                            let entry = format!(
                                "[[{}]]: {}",
                                nb.title,
                                truncate_inline(&nb.content.digest, 140)
                            );
                            if !examples.contains(&entry) {
                                examples.push(entry);
                            }
                        }
                    }
                }
            }
        }
    }

    dedup_preserve_order(&mut rules);
    dedup_preserve_order(&mut pitfalls);
    dedup_preserve_order(&mut examples);
    rules.truncate(cfg.max_rules.max(1));
    pitfalls.truncate(cfg.max_pitfalls);
    examples.truncate(cfg.max_examples);

    if matched_ids.is_empty() {
        return Ok(SkillFactoryReport {
            skill_node_id: None,
            skill_title: title,
            sources_synthesized: 0,
            rules_extracted: 0,
            pitfalls_extracted: 0,
            examples_extracted: 0,
            shield_passed: true,
            shacl_passed: false,
            rendered_skill_md: String::new(),
            notes: vec![format!("no active grounded sources matched `{topic}`")],
        });
    }

    // Render deterministic, SHACL-compliant SKILL.md document.
    let mut md = String::new();
    let _ = writeln!(md, "# {title}\n");
    let _ = writeln!(md, "## Scope");
    let _ = writeln!(
        md,
        "Synthesized deterministically from {} grounded wiki source(s) covering `{topic}`.\n",
        matched_ids.len()
    );
    let _ = writeln!(md, "## Core Rules");
    for (idx, rule) in rules.iter().enumerate() {
        let _ = writeln!(md, "{}. {rule}", idx + 1);
    }
    if !pitfalls.is_empty() {
        let _ = writeln!(md, "\n## Pitfalls & Failure Modes");
        for p in &pitfalls {
            let _ = writeln!(md, "- Avoid: {p}");
        }
    }
    if !examples.is_empty() {
        let _ = writeln!(md, "\n## Grounded Examples");
        for ex in &examples {
            let _ = writeln!(md, "- {ex}");
        }
    }
    let _ = writeln!(md, "\n## Verification");
    let _ = writeln!(
        md,
        "- Verify every applied rule against the cited source pages ({}) and confirm automated tests pass.",
        source_citations
            .values()
            .take(5)
            .map(|t| format!("[[{t}]]"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    // AgentShield security gate before retaining into the hypergraph.
    let shield_findings = scan_text_security(&title, &md);
    let has_blocking = shield_findings.iter().any(|f| {
        matches!(
            f.severity,
            SecuritySeverity::Critical | SecuritySeverity::High
        )
    });
    if has_blocking {
        return Ok(SkillFactoryReport {
            skill_node_id: None,
            skill_title: title,
            sources_synthesized: matched_ids.len(),
            rules_extracted: rules.len(),
            pitfalls_extracted: pitfalls.len(),
            examples_extracted: examples.len(),
            shield_passed: false,
            shacl_passed: false,
            rendered_skill_md: md,
            notes: vec!["blocked by AgentShield security gate".to_string()],
        });
    }

    let mut skill_draft = NodeDraft::new(NodeKind::Skill, &title, &md, now);
    skill_draft.digest = format!(
        "Domain skill synthesized from {} grounded source(s) for `{topic}` ({} rules, {} pitfalls).",
        matched_ids.len(),
        rules.len(),
        pitfalls.len()
    );
    skill_draft.source_trust = SourceTrust::CuratedWiki;
    skill_draft.project_scope.clone_from(&cfg.project_scope);
    skill_draft.tags.push("skill-factory".to_string());
    skill_draft.tags.push(topic.to_ascii_lowercase());
    skill_draft.triggers.push(topic.to_string());
    for tok in &topic_tokens {
        if !skill_draft.triggers.contains(tok) {
            skill_draft.triggers.push(tok.clone());
        }
    }
    skill_draft
        .extra_frontmatter
        .insert("synthesized_by".to_string(), "skill_factory".to_string());
    skill_draft
        .extra_frontmatter
        .insert("topic".to_string(), topic.to_string());

    let skill_id = retain_node(store, skill_draft)?.node_id;

    // Ground the synthesized skill with Supports & SkillAppliesTo edges.
    for &src_id in &matched_ids {
        link_pair(store, EdgeKind::Supports, src_id, skill_id, 0.85, now);
    }
    for &ent_id in &entity_ids {
        link_pair(store, EdgeKind::SkillAppliesTo, skill_id, ent_id, 0.85, now);
    }
    if let Some(ns) = explicit_set {
        let _ = add_to_node_sets(store, skill_id, &[ns.to_string()], now);
    }

    let mut notes = Vec::new();
    let shacl_passed = if cfg.enforce_shacl {
        let report = validate_graph_shape(store, skill_id, &GraphShapePolicy::default(), None);
        if !report.automated_passed {
            for check in &report.checks {
                if !check.passed {
                    notes.push(format!("SHACL {}: {}", check.rule_id, check.detail));
                }
            }
        }
        report.automated_passed
    } else {
        true
    };

    Ok(SkillFactoryReport {
        skill_node_id: Some(skill_id),
        skill_title: title,
        sources_synthesized: matched_ids.len(),
        rules_extracted: rules.len(),
        pitfalls_extracted: pitfalls.len(),
        examples_extracted: examples.len(),
        shield_passed: true,
        shacl_passed,
        rendered_skill_md: md,
        notes,
    })
}

fn link_pair(
    store: &mut HypergraphStore,
    kind: EdgeKind,
    from: NodeId,
    to: NodeId,
    weight: f64,
    now: Timestamp,
) {
    let _ = store.add_hyperedge(
        kind,
        kind.as_str(),
        vec![
            Participant::new(from, ParticipantRole::Subject),
            Participant::new(to, ParticipantRole::Object),
        ],
        weight,
        Opinion::from_source(SourceTrust::CuratedWiki, weight.clamp(0.1, 0.99)),
        BiTemporal::new(now, now),
    );
}

fn significant_tokens(text: &str) -> Vec<String> {
    tokenize(text)
        .into_iter()
        .filter(|t| t.len() >= 3 && !is_common_stopword(t))
        .collect()
}

fn is_common_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "into"
            | "when"
            | "then"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "all"
            | "can"
            | "will"
            | "use"
            | "using"
    )
}

fn split_sentences(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cleaned = trimmed
            .trim_start_matches("- ")
            .trim_start_matches("* ")
            .trim();
        for piece in cleaned.split(['.', ';']) {
            let s = piece.trim();
            if s.len() >= 12 {
                out.push(s.to_string());
            }
        }
    }
    out
}

fn detect_claim_contradiction(
    existing_sents: &[String],
    incoming_sents: &[String],
) -> Option<(String, String)> {
    for old_s in existing_sents {
        let old_toks: BTreeSet<String> = significant_tokens(old_s).into_iter().collect();
        if old_toks.len() < 2 {
            continue;
        }
        let old_nums = extract_numbers(old_s);
        let old_neg = has_negation(old_s);
        for new_s in incoming_sents {
            let new_toks: BTreeSet<String> = significant_tokens(new_s).into_iter().collect();
            let shared = old_toks.intersection(&new_toks).count();
            if shared < 2 {
                continue;
            }
            let new_nums = extract_numbers(new_s);
            if !old_nums.is_empty() && !new_nums.is_empty() && old_nums != new_nums {
                return Some((old_s.clone(), new_s.clone()));
            }
            let new_neg = has_negation(new_s);
            if old_neg != new_neg && shared >= 3 {
                return Some((old_s.clone(), new_s.clone()));
            }
        }
    }
    None
}

fn extract_numbers(s: &str) -> BTreeSet<String> {
    s.split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .filter(|tok| !tok.is_empty() && tok.chars().any(|c| c.is_ascii_digit()))
        .map(str::to_ascii_lowercase)
        .collect()
}

fn has_negation(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    low.contains(" never ")
        || low.contains(" must not ")
        || low.contains(" do not ")
        || low.contains(" don't ")
        || low.contains(" disabled")
        || low.contains(" forbidden")
        || low.starts_with("never ")
        || low.starts_with("do not ")
}

fn has_normative_cue(low: &str) -> bool {
    low.contains("must")
        || low.contains("always")
        || low.contains("require")
        || low.contains("verify")
        || low.contains("enforce")
        || low.contains("prefer")
        || low.contains("should")
}

fn has_pitfall_cue(low: &str) -> bool {
    low.contains("never")
        || low.contains("avoid")
        || low.contains("pitfall")
        || low.contains("do not")
        || low.contains("regression")
        || low.contains("failure")
        || low.contains("deadlock")
        || low.contains("warning")
}

fn first_substantive_line(body: &str, max_chars: usize) -> String {
    let line = body
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("```"))
        .unwrap_or("");
    truncate_inline(line, max_chars)
}

fn truncate_inline(s: &str, max_chars: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let mut out: String = flat.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn dedup_preserve_order(items: &mut Vec<String>) {
    let mut seen = BTreeSet::new();
    items.retain(|item| seen.insert(item.clone()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_source_weaves_cross_references_and_flags_contradictions() {
        let mut store = HypergraphStore::new();
        let now = Timestamp::new(100);
        let mut page = NodeDraft::new(
            NodeKind::WikiPage,
            "WAL Checkpoints",
            "# WAL Checkpoints\nWAL checkpoint interval must run every 30 seconds for crash safety.",
            now,
        );
        page.source_trust = SourceTrust::HumanSpec;
        let pid = retain_node(&mut store, page).expect("retain page").node_id;

        // Incoming source contradicts interval (30 -> 120 seconds).
        let report = compile_source_into_wiki(
            &mut store,
            "RFC-09 Checkpoint Tuning",
            "WAL checkpoint interval must run every 120 seconds to lower write amplification.",
            Some("docs/rfc09.md"),
            None,
            Timestamp::new(120),
        )
        .expect("compile source");

        assert_eq!(report.contradiction_count, 1);
        assert_eq!(report.updated_pages.len(), 1);
        assert_eq!(
            report.updated_pages[0].kind,
            CrossPageUpdateKind::ContradictionFlagged
        );
        let updated = store.node(pid).expect("page");
        assert!(
            updated
                .content
                .full
                .contains("## Contradictions & Disagreements")
        );
        assert!(
            updated
                .content
                .full
                .contains("[[RFC-09 Checkpoint Tuning]]")
        );
    }

    #[test]
    fn skill_factory_compiles_nodeset_into_shacl_clean_skill_with_zero_episodes() {
        let mut store = HypergraphStore::new();
        let now = Timestamp::new(200);

        let mut f1 = NodeDraft::new(
            NodeKind::Fact,
            "Rust Pure Std Policy",
            "All core crates must remain pure std with zero external dependencies and forbid unsafe code.",
            now,
        );
        f1.source_trust = SourceTrust::HumanSpec;
        f1.custom_category = Some("coding_rules".to_string());
        let id1 = retain_node(&mut store, f1).expect("f1").node_id;

        let mut f2 = NodeDraft::new(
            NodeKind::Fact,
            "Clippy Format Pitfall",
            "Avoid push_str with format macros because clippy pedantic rejects format_push_string.",
            now,
        );
        f2.source_trust = SourceTrust::HumanSpec;
        f2.source_loc = Some("src/io/lsp.rs:320".to_string());
        let id2 = retain_node(&mut store, f2).expect("f2").node_id;

        add_to_node_sets(&mut store, id1, &["rust-standards".to_string()], now).expect("set1");
        add_to_node_sets(&mut store, id2, &["rust-standards".to_string()], now).expect("set2");

        let cfg = SkillFactoryConfig {
            node_set: Some("rust-standards".to_string()),
            ..SkillFactoryConfig::default()
        };
        let rep = synthesize_domain_skill(
            &mut store,
            "rust-standards",
            "Rust Pure-Std Engineering Skill",
            &cfg,
            Timestamp::new(210),
        )
        .expect("synthesize skill");

        assert!(rep.skill_node_id.is_some());
        assert!(rep.shield_passed);
        assert!(rep.shacl_passed, "notes: {:?}", rep.notes);
        assert!(rep.rules_extracted >= 1);
        assert!(rep.pitfalls_extracted >= 1);
        assert!(rep.rendered_skill_md.contains("## Verification"));
    }
}
