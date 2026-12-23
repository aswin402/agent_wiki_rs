//! Zero-LLM Conversation-Aware Standalone Query Rewriter (`netease-youdao/QAnything`-inspired,
//! 100% pure-`std` safe Rust).
//!
//! Resolves vague multi-turn follow-up prompts (*"How do I fix it?"*, *"What about its timeout?"*,
//! *"Compare that with the second one"*, *"And memory usage?"*) into crisp, self-contained search
//! queries BEFORE hybrid retrieval runs — with zero external LLM calls and sub-millisecond latency.
//!
//! Algorithmic pipeline:
//! 1. **Self-Contained Guard:** Queries that already name explicit domain entities / code paths and
//!    contain no unresolved anaphora/ellipsis markers pass through untouched (`was_rewritten = false`).
//! 2. **Salience-Ordered Entity Stack:** Extracts salient subjects, corpus-matched `Entity` titles,
//!    code/path identifiers (`snake_case`, `CamelCase`, `.rs`, `/api/...`), quoted spans, and
//!    proper nouns from the most recent turns (ordered by recency & syntactic prominence).
//! 3. **Targeted Anaphora & Ellipsis Resolution:**
//!    - Ordinal anaphora (`"the first one"`, `"the second one"`, `"the former"`, `"the latter"`),
//!    - Singular/possessive pronouns (`"it"`, `"its"`, `"that"`, `"this"`),
//!    - Plural pronouns (`"they"`, `"their"`, `"them"`),
//!    - Locative references (`"there"`, `"in that file"`, `"in that module"`),
//!    - Elliptical follow-up fragments (`"and ..."`, `"what about ..."`, `"how about ..."`,
//!      short <= 4-word noun queries like `"timeout?"`).

use std::collections::BTreeSet;

use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::{NodeKind, NodeStatus};

/// Single prior conversation turn passed into [`rewrite_followup_query`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationTurn {
    /// Speaker role (`"user"` or `"assistant"`).
    pub role: String,
    /// Raw turn text.
    pub content: String,
}

impl ConversationTurn {
    /// Creates a user turn.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    /// Creates an assistant turn.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// Output of [`rewrite_followup_query`].
#[derive(Debug, Clone, PartialEq)]
pub struct QueryRewriteResult {
    /// Original incoming follow-up query.
    pub original: String,
    /// Standalone rewritten query ready for hybrid retrieval.
    pub rewritten: String,
    /// `true` if any anaphora, ordinal, locative, or ellipsis rewrite occurred.
    pub was_rewritten: bool,
    /// Ordered salient entities injected into [`Self::rewritten`].
    pub resolved_entities: Vec<String>,
    /// Human-readable audit trail of resolution mechanisms triggered.
    pub reasons: Vec<String>,
    /// Heuristic confidence in `[0.0, 1.0]`.
    pub confidence: f64,
}

impl QueryRewriteResult {
    /// Serializes this report to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("original", JsonValue::String(self.original.clone())),
            ("rewritten", JsonValue::String(self.rewritten.clone())),
            ("was_rewritten", JsonValue::Bool(self.was_rewritten)),
            (
                "resolved_entities",
                JsonValue::Array(
                    self.resolved_entities
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "reasons",
                JsonValue::Array(
                    self.reasons
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            ("confidence", JsonValue::Number(self.confidence)),
        ])
    }
}

/// Rewrites a potentially ambiguous follow-up `query` into a self-contained standalone query
/// using `history` (chronological, oldest -> newest) and optional `store` corpus entity grounding.
#[must_use]
pub fn rewrite_followup_query(
    history: &[ConversationTurn],
    query: &str,
    store: Option<&HypergraphStore>,
) -> QueryRewriteResult {
    let trimmed = query.trim();
    if trimmed.is_empty() || history.is_empty() {
        return QueryRewriteResult {
            original: trimmed.to_string(),
            rewritten: trimmed.to_string(),
            was_rewritten: false,
            resolved_entities: Vec::new(),
            reasons: Vec::new(),
            confidence: 1.0,
        };
    }

    let known_corpus_entities = collect_corpus_entities(store);
    let recent_turns: Vec<&ConversationTurn> = history.iter().rev().take(6).collect();

    // Extract salient entities & file/module locations from recent turns.
    let mut salience_stack: Vec<String> = Vec::new();
    let mut location_stack: Vec<String> = Vec::new();
    let mut seen_low: BTreeSet<String> = BTreeSet::new();
    let mut most_recent_turn_entities: Vec<String> = Vec::new();

    for (turn_idx, turn) in recent_turns.iter().enumerate() {
        let extracted = extract_turn_salient_entities(&turn.content, &known_corpus_entities);
        for (ent, is_loc) in extracted {
            let low = ent.to_ascii_lowercase();
            if is_loc && !location_stack.iter().any(|l| l.eq_ignore_ascii_case(&ent)) {
                location_stack.push(ent.clone());
            }
            if turn_idx == 0
                && !most_recent_turn_entities
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(&ent))
            {
                most_recent_turn_entities.push(ent.clone());
            }
            if seen_low.insert(low) {
                salience_stack.push(ent);
            }
        }
    }

    if salience_stack.is_empty() {
        return QueryRewriteResult {
            original: trimmed.to_string(),
            rewritten: trimmed.to_string(),
            was_rewritten: false,
            resolved_entities: Vec::new(),
            reasons: Vec::new(),
            confidence: 1.0,
        };
    }

    let ordinal_pool = if most_recent_turn_entities.len() >= 2 {
        &most_recent_turn_entities
    } else {
        &salience_stack
    };

    let mut working = trimmed.to_string();
    let mut resolved_entities: Vec<String> = Vec::new();
    let mut reasons: Vec<String> = Vec::new();
    let mut changed = false;

    let push_resolved = |list: &mut Vec<String>, ent: &str| {
        if !list.iter().any(|x| x.eq_ignore_ascii_case(ent)) {
            list.push(ent.to_string());
        }
    };

    // 1. Ordinal references ("the first one", "the second one", "the former", "the latter").
    let ordinal_patterns: [(&str, usize, &str); 6] = [
        ("the first one", 0, "ordinal:first"),
        ("the former", 0, "ordinal:former"),
        ("the second one", 1, "ordinal:second"),
        ("the latter", 1, "ordinal:latter"),
        ("the third one", 2, "ordinal:third"),
        (
            "the last one",
            ordinal_pool.len().saturating_sub(1),
            "ordinal:last",
        ),
    ];
    for (pat, idx, tag) in ordinal_patterns {
        if let Some(target) = ordinal_pool.get(idx)
            && let Some(replaced) = replace_phrase_ci(&working, pat, target)
        {
            working = replaced;
            push_resolved(&mut resolved_entities, target);
            reasons.push(tag.to_string());
            changed = true;
        }
    }

    // 2. Locative references ("in that file", "in that module", "there").
    if let Some(loc) = location_stack.first().or_else(|| salience_stack.first()) {
        for pat in [
            "in that file",
            "in that module",
            "in this file",
            "in this module",
        ] {
            let replacement = format!("in {loc}");
            if let Some(replaced) = replace_phrase_ci(&working, pat, &replacement) {
                working = replaced;
                push_resolved(&mut resolved_entities, loc);
                reasons.push("locative:file_ref".to_string());
                changed = true;
            }
        }
        if has_standalone_word_ci(&working, "there")
            && !location_stack.is_empty()
            && let Some(replaced) = replace_word_ci(&working, "there", &format!("in {loc}"))
        {
            working = replaced;
            push_resolved(&mut resolved_entities, loc);
            reasons.push("locative:there".to_string());
            changed = true;
        }
    }

    // 3. Plural anaphora ("they", "their", "them") -> top 2 salient entities.
    if salience_stack.len() >= 2 {
        let plural_target = format!("{} and {}", salience_stack[0], salience_stack[1]);
        let plural_poss = format!("{} and {}'s", salience_stack[0], salience_stack[1]);
        for (word, repl, tag) in [
            ("their", plural_poss.as_str(), "anaphora:their"),
            ("they", plural_target.as_str(), "anaphora:they"),
            ("them", plural_target.as_str(), "anaphora:them"),
        ] {
            if has_standalone_word_ci(&working, word)
                && let Some(replaced) = replace_word_ci(&working, word, repl)
            {
                working = replaced;
                push_resolved(&mut resolved_entities, &salience_stack[0]);
                push_resolved(&mut resolved_entities, &salience_stack[1]);
                reasons.push(tag.to_string());
                changed = true;
            }
        }
    }

    // 4. Singular/possessive anaphora ("its", "it", "that", "this") -> primary salient entity.
    let primary = &salience_stack[0];
    let primary_poss = format!("{primary}'s");
    if has_standalone_word_ci(&working, "its")
        && let Some(replaced) = replace_word_ci(&working, "its", &primary_poss)
    {
        working = replaced;
        push_resolved(&mut resolved_entities, primary);
        reasons.push("anaphora:its".to_string());
        changed = true;
    }
    if has_standalone_word_ci(&working, "it")
        && !is_pleonastic_it(&working)
        && let Some(replaced) = replace_word_ci(&working, "it", primary)
    {
        working = replaced;
        push_resolved(&mut resolved_entities, primary);
        reasons.push("anaphora:it".to_string());
        changed = true;
    }
    for demonstrative in ["that", "this"] {
        // Resolve demonstrative pronoun only when used standalone (e.g. "fix that", "compare that with", "how does that work"),
        // avoiding determiners directly followed by a concrete noun like "that timeout" unless it's "that one".
        let pat_one = format!("{demonstrative} one");
        if let Some(replaced) = replace_phrase_ci(&working, &pat_one, primary) {
            working = replaced;
            push_resolved(&mut resolved_entities, primary);
            reasons.push(format!("anaphora:{demonstrative}_one"));
            changed = true;
        } else if is_standalone_demonstrative(&working, demonstrative)
            && let Some(replaced) = replace_word_ci(&working, demonstrative, primary)
        {
            working = replaced;
            push_resolved(&mut resolved_entities, primary);
            reasons.push(format!("anaphora:{demonstrative}"));
            changed = true;
        }
    }

    // 5. Elliptical follow-up guard (when no pronoun fired, check for topic-dropping fragments).
    if !changed {
        let query_entities = extract_turn_salient_entities(&working, &known_corpus_entities);
        let q_low = working.to_ascii_lowercase();
        let word_count = working.split_whitespace().count();
        let starts_elliptical = q_low.starts_with("and ")
            || q_low.starts_with("what about ")
            || q_low.starts_with("how about ")
            || q_low.starts_with("same for ")
            || q_low.starts_with("also ")
            || q_low == "why?"
            || q_low == "why"
            || q_low == "how?"
            || q_low == "how";

        let already_mentions_primary = q_low.contains(&primary.to_ascii_lowercase());
        let is_short_fragment = word_count <= 4 && query_entities.is_empty();

        if !already_mentions_primary && (starts_elliptical || is_short_fragment) {
            let core = working.trim_end_matches('?').trim();
            let suffix = if working.trim_end().ends_with('?') {
                "?"
            } else {
                ""
            };
            working = format!("{core} regarding {primary}{suffix}");
            push_resolved(&mut resolved_entities, primary);
            reasons.push(if starts_elliptical {
                "ellipsis:continuation".to_string()
            } else {
                "ellipsis:short_fragment".to_string()
            });
            changed = true;
        }
    }

    let confidence = if !changed {
        1.0
    } else if !known_corpus_entities.is_empty()
        && resolved_entities
            .iter()
            .any(|e| known_corpus_entities.contains(&e.to_ascii_lowercase()))
    {
        0.94
    } else {
        0.84
    };

    QueryRewriteResult {
        original: trimmed.to_string(),
        rewritten: working,
        was_rewritten: changed,
        resolved_entities,
        reasons,
        confidence,
    }
}

fn collect_corpus_entities(store: Option<&HypergraphStore>) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let Some(st) = store else {
        return out;
    };
    for node in st.nodes() {
        if node.status != NodeStatus::Active {
            continue;
        }
        if matches!(
            node.kind,
            NodeKind::Entity | NodeKind::WikiPage | NodeKind::Skill | NodeKind::Workflow
        ) {
            let t = node.title.trim();
            if t.len() >= 3 && t.split_whitespace().count() <= 4 {
                out.insert(t.to_ascii_lowercase());
            }
        }
    }
    out
}

/// Extracts `(entity_surface, is_location)` pairs in turn-appearance order, prioritizing
/// corpus-known entities, code/file identifiers, backticked spans, and capitalized multi-word names.
fn extract_turn_salient_entities(
    text: &str,
    corpus_entities: &BTreeSet<String>,
) -> Vec<(String, bool)> {
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut push = |s: String, is_loc: bool| {
        let clean = s
            .trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '_' && c != '-' && c != '.' && c != '/' && c != ':'
            })
            .trim()
            .to_string();
        let low = clean.to_ascii_lowercase();
        if clean.len() >= 2 && !is_discourse_filler(&low) && seen.insert(low) {
            out.push((clean, is_loc));
        }
    };

    // 1. Backtick-quoted identifiers/paths (`src/retrieval/cognitive.rs`, `RedisPool`).
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('`') else {
            break;
        };
        let span = after[..end].trim();
        if !span.is_empty() && span.len() <= 64 {
            let is_loc = looks_like_path_or_module(span);
            push(span.to_string(), is_loc);
        }
        rest = &after[end + 1..];
    }

    // 2. Code identifiers, paths, CamelCase symbols, acronyms, and multi-word Title Case entities.
    let raw_words: Vec<&str> = text.split_whitespace().collect();
    let mut i = 0;
    while i < raw_words.len() {
        let tok = raw_words[i].trim_matches(|c: char| {
            matches!(
                c,
                ',' | ';' | '!' | '?' | '(' | ')' | '[' | ']' | '"' | '\'' | '`'
            )
        });
        let tok = tok.trim_end_matches('.');
        if tok.is_empty() {
            i += 1;
            continue;
        }
        let low = tok.to_ascii_lowercase();

        // File paths / module paths (`src/io/proxy.rs`, `crate::retrieval::faq`, `/v1/chat/completions`)
        if looks_like_path_or_module(tok) {
            push(tok.to_string(), true);
            i += 1;
            continue;
        }
        // Pure snake_case identifiers stay atomic (`rewrite_followup_query`, `max_wal_size`).
        if tok.contains('_') && tok.chars().any(char::is_alphabetic) {
            push(tok.to_string(), false);
            i += 1;
            continue;
        }
        // Known corpus entity (check 2-word then 1-word match)
        if i + 1 < raw_words.len() {
            let next_clean = raw_words[i + 1]
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
            let bigram = format!("{tok} {next_clean}");
            if corpus_entities.contains(&bigram.to_ascii_lowercase()) {
                push(bigram, false);
                i += 2;
                continue;
            }
        }
        if corpus_entities.contains(&low) {
            push(tok.to_string(), false);
            i += 1;
            continue;
        }
        // Proper noun / CamelCase / Acronym entity phrase (e.g. `Redis Cluster`, `PostgreSQL WAL`).
        let starts_upper = tok.chars().next().is_some_and(char::is_uppercase);
        let at_sentence_start = i == 0
            || raw_words[i - 1].ends_with('.')
            || raw_words[i - 1].ends_with('?')
            || raw_words[i - 1].ends_with('!');
        if (starts_upper || is_code_identifier(tok))
            && (!at_sentence_start || !is_discourse_filler(&low))
            && !is_discourse_filler(&low)
        {
            let mut phrase = vec![tok.to_string()];
            let mut j = i + 1;
            while j < raw_words.len() && phrase.len() < 3 {
                let prev_raw = raw_words[j - 1];
                if prev_raw.ends_with(',')
                    || prev_raw.ends_with('.')
                    || prev_raw.ends_with(';')
                    || prev_raw.ends_with(':')
                {
                    break;
                }
                let nxt = raw_words[j].trim_matches(|c: char| {
                    matches!(c, ',' | ';' | '!' | '?' | '(' | ')' | '"' | '\'' | '.')
                });
                let nxt_low = nxt.to_ascii_lowercase();
                if nxt.chars().next().is_some_and(char::is_uppercase)
                    && !is_discourse_filler(&nxt_low)
                {
                    phrase.push(nxt.to_string());
                    j += 1;
                } else {
                    break;
                }
            }
            push(phrase.join(" "), false);
            i = j;
            continue;
        }
        i += 1;
    }

    // Drop closure borrow before reading `out`.
    drop(push);

    // 3. Fallback: if no proper nouns or symbols were found, extract the most informative technical noun(s).
    if out.is_empty() {
        for raw in raw_words {
            let tok = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
            let low = tok.to_ascii_lowercase();
            if tok.len() >= 5 && !is_discourse_filler(&low) && seen.insert(low) {
                out.push((tok.to_string(), false));
                if out.len() >= 2 {
                    break;
                }
            }
        }
    }

    out
}

fn looks_like_path_or_module(tok: &str) -> bool {
    if tok.len() < 3 {
        return false;
    }
    if tok.contains('/') || tok.contains("::") {
        return true;
    }
    std::path::Path::new(tok)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "rs" | "py" | "ts" | "js" | "go" | "md" | "json" | "yaml" | "toml"
            )
        })
}

fn is_code_identifier(tok: &str) -> bool {
    if tok.len() < 3 {
        return false;
    }
    let has_underscore = tok.contains('_') && tok.chars().any(char::is_alphabetic);
    let has_internal_upper =
        tok.chars().skip(1).any(char::is_uppercase) && tok.chars().any(char::is_lowercase);
    let is_acronym = tok.len() >= 2
        && tok.len() <= 10
        && tok
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        && tok.chars().any(|c| c.is_ascii_uppercase());
    has_underscore || has_internal_upper || is_acronym
}

fn is_discourse_filler(low: &str) -> bool {
    matches!(
        low,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "can"
            | "could"
            | "should"
            | "would"
            | "will"
            | "may"
            | "might"
            | "must"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "whose"
            | "when"
            | "where"
            | "why"
            | "how"
            | "this"
            | "that"
            | "these"
            | "those"
            | "it"
            | "its"
            | "they"
            | "their"
            | "them"
            | "there"
            | "here"
            | "we"
            | "you"
            | "our"
            | "your"
            | "my"
            | "me"
            | "and"
            | "or"
            | "but"
            | "if"
            | "then"
            | "else"
            | "for"
            | "from"
            | "with"
            | "about"
            | "into"
            | "onto"
            | "over"
            | "under"
            | "between"
            | "compare"
            | "explain"
            | "describe"
            | "show"
            | "tell"
            | "give"
            | "fix"
            | "check"
            | "debug"
            | "run"
            | "use"
            | "using"
            | "used"
            | "work"
            | "works"
            | "working"
            | "also"
            | "just"
            | "only"
            | "both"
            | "first"
            | "second"
            | "third"
            | "former"
            | "latter"
            | "one"
            | "yes"
            | "no"
            | "ok"
            | "okay"
            | "thanks"
            | "please"
            | "sure"
            | "however"
            | "default"
            | "timeout"
            | "error"
            | "issue"
    )
}

fn is_pleonastic_it(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    low.contains("it is possible")
        || low.contains("it is better")
        || low.contains("it is safe")
        || low.contains("is it possible")
        || low.contains("is it safe")
}

fn is_standalone_demonstrative(s: &str, word: &str) -> bool {
    let words: Vec<&str> = s.split_whitespace().collect();
    for (idx, raw) in words.iter().enumerate() {
        let clean = raw
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if clean != word {
            continue;
        }
        // End of clause or followed by punctuation/verb/preposition => standalone pronoun!
        if raw.ends_with('?') || raw.ends_with('.') || raw.ends_with(',') || idx + 1 == words.len()
        {
            return true;
        }
        let next = words[idx + 1]
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if matches!(
            next.as_str(),
            "is" | "was"
                | "are"
                | "were"
                | "does"
                | "do"
                | "did"
                | "can"
                | "will"
                | "would"
                | "should"
                | "with"
                | "to"
                | "from"
                | "for"
                | "in"
                | "on"
                | "work"
                | "works"
                | "fail"
                | "fails"
                | "mean"
                | "means"
                | "happen"
                | "happens"
        ) {
            return true;
        }
    }
    false
}

fn has_standalone_word_ci(haystack: &str, word: &str) -> bool {
    find_word_ci_span(haystack, word).is_some()
}

fn find_word_ci_span(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    let h_low = haystack.to_ascii_lowercase();
    let n_low = needle.to_ascii_lowercase();
    if h_low.len() != haystack.len() || n_low.is_empty() {
        return None;
    }
    let bytes = h_low.as_bytes();
    let mut offset = 0;
    while let Some(pos) = h_low[offset..].find(&n_low) {
        let start = offset + pos;
        let end = start + n_low.len();
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return Some((start, end));
        }
        offset = start + 1;
    }
    None
}

fn replace_word_ci(haystack: &str, word: &str, replacement: &str) -> Option<String> {
    let (start, end) = find_word_ci_span(haystack, word)?;
    let mut out = String::with_capacity(haystack.len() + replacement.len());
    out.push_str(&haystack[..start]);
    out.push_str(replacement);
    out.push_str(&haystack[end..]);
    Some(out)
}

fn replace_phrase_ci(haystack: &str, phrase: &str, replacement: &str) -> Option<String> {
    find_word_ci_span(haystack, phrase).map(|(start, end)| {
        let mut out = String::with_capacity(haystack.len() + replacement.len());
        out.push_str(&haystack[..start]);
        out.push_str(replacement);
        out.push_str(&haystack[end..]);
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_pronouns_ordinals_and_ellipses_without_overrewriting() {
        let hist = vec![
            ConversationTurn::user("Compare Redis Cluster and PostgreSQL WAL for session storage."),
            ConversationTurn::assistant(
                "Redis Cluster excels at sub-millisecond reads, while PostgreSQL WAL guarantees ACID durability.",
            ),
        ];

        let r1 = rewrite_followup_query(&hist, "What about its failover timeout?", None);
        assert!(r1.was_rewritten);
        assert!(r1.rewritten.contains("Redis Cluster"));

        let r2 = rewrite_followup_query(&hist, "How do I tune the second one?", None);
        assert!(r2.was_rewritten);
        assert!(r2.rewritten.contains("PostgreSQL WAL"));

        let r3 = rewrite_followup_query(&hist, "And memory usage?", None);
        assert!(r3.was_rewritten);
        assert!(r3.rewritten.contains("Redis Cluster"));

        // Self-contained query passes through untouched!
        let r4 = rewrite_followup_query(&hist, "How does SQLite WAL checkpointing work?", None);
        assert!(!r4.was_rewritten);
        assert_eq!(r4.rewritten, "How does SQLite WAL checkpointing work?");
    }
}
