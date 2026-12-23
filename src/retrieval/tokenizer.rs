//! Deterministic identifier-aware tokenizer, lightweight stemmer, and character n-gram extractor.

use std::collections::{BTreeMap, BTreeSet};

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "had", "has", "have",
    "how", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "them",
    "there", "these", "they", "this", "those", "to", "was", "were", "what", "when", "where",
    "which", "who", "whom", "why", "with", "we", "you", "your", "our", "my", "me", "can", "could",
    "should", "would", "do", "does", "did", "will", "not", "no", "if", "then", "than", "about",
    "after", "before", "using", "use", "via", "also", "just", "only", "please", "tell",
];

/// Returns `true` if `word` (expected lowercase) is a closed-class function word.
///
/// Centralized single source of truth shared across retrieval, FAQ matching, query rewriting,
/// `Memorilla`, `MeMo`, `Model2Vec`, `SemanticCatalog`, and `SkillFactory`. Domain-specific hub
/// suppression should always layer dynamic corpus IDF (`CorpusProfile::hub_stopwords`) on top!
#[must_use]
pub fn is_function_word(word: &str) -> bool {
    let w = word.trim();
    w.len() < 2 || STOPWORDS.contains(&w)
}

/// Splits `text` into lowercase alphanumeric whole words WITHOUT stemming or stopword removal.
/// Preserves exact closed-class tokens (`not`, `never`, `must`, `test`, `before`, `after`) for
/// whole-word boundary matching, negation analysis, and compositional window scoring.
#[must_use]
pub fn tokenize_raw_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '\'')
        .filter_map(|w| {
            let clean = w.trim_matches('\'');
            if clean.is_empty() {
                None
            } else {
                Some(clean.to_ascii_lowercase())
            }
        })
        .collect()
}

/// Returns `true` when `target` appears as a complete whole word (never a substring inside another
/// identifier/word — e.g. `"test"` matches `"verified_test"` or `"test runner"`, NEVER `"protester"`
/// or `"latest"`).
#[must_use]
pub fn has_whole_word(text: &str, target: &str) -> bool {
    let t = target.trim().to_ascii_lowercase();
    if t.is_empty() {
        return false;
    }
    text.split(|c: char| !c.is_alphanumeric())
        .any(|w| w.eq_ignore_ascii_case(&t))
}

/// Returns `true` when any token matching a stem/prefix in `set_a` co-occurs within `<= window`
/// token positions of a distinct token matching `set_b`.
///
/// Used by compositional security and intent analyzers (`FARMA`, `MIND`, polarity) to resist
/// trivial paraphrasing without brittle exact-phrase `.contains()` tables.
#[must_use]
pub fn has_token_window_cooccurrence(
    raw_words: &[String],
    set_a: &[&str],
    set_b: &[&str],
    window: usize,
) -> bool {
    let matches_any = |tok: &str, stems: &[&str]| -> bool {
        stems.iter().any(|&s| {
            tok == s
                || (s.len() >= 4
                    && tok.starts_with(s)
                    && tok.len() <= s.len() + 5
                    && tok.as_bytes()[s.len()..]
                        .iter()
                        .all(u8::is_ascii_alphabetic))
        })
    };
    let mut pos_a: Vec<usize> = Vec::new();
    let mut pos_b: Vec<usize> = Vec::new();
    for (i, w) in raw_words.iter().enumerate() {
        if matches_any(w, set_a) {
            pos_a.push(i);
        }
        if matches_any(w, set_b) {
            pos_b.push(i);
        }
    }
    for &ia in &pos_a {
        for &ib in &pos_b {
            if ia != ib && ia.abs_diff(ib) <= window {
                return true;
            }
        }
    }
    false
}

/// Shared whole-token linguistic polarity & normative modality flags (`analyze_text_polarity`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextPolarity {
    /// Explicit negation or prohibition (`never`, `not`, `don't`, `disabled`, `forbidden`, `prohibited`).
    pub has_negation: bool,
    /// Normative obligation/requirement (`must`, `always`, `require`, `verify`, `enforce`, `should`, `prefer`).
    pub has_normative: bool,
    /// Risk/pitfall/failure signal (`never`, `avoid`, `pitfall`, `regression`, `failure`, `deadlock`, `warning`, `forbid`).
    pub has_pitfall: bool,
}

/// Computes whole-token boundary polarity/modality flags without substring false positives
/// (e.g. `"mustard"` will NOT trigger `has_normative`, `"nevertheless"` will NOT trigger `has_negation`).
#[must_use]
pub fn analyze_text_polarity(text: &str) -> TextPolarity {
    let words = tokenize_raw_words(text);
    let mut out = TextPolarity::default();
    for (i, w) in words.iter().enumerate() {
        let s = w.as_str();
        let next = words.get(i + 1).map(String::as_str);
        if matches!(
            s,
            "never"
                | "no"
                | "not"
                | "don't"
                | "dont"
                | "cannot"
                | "can't"
                | "cant"
                | "won't"
                | "wont"
                | "shouldn't"
                | "mustn't"
                | "disabled"
                | "disable"
                | "forbidden"
                | "forbid"
                | "prohibited"
                | "prohibit"
                | "false"
                | "none"
        ) || (matches!(s, "do" | "must" | "should") && next == Some("not"))
        {
            out.has_negation = true;
        }
        if matches!(
            s,
            "must"
                | "always"
                | "require"
                | "required"
                | "requires"
                | "verify"
                | "verified"
                | "enforce"
                | "enforced"
                | "enforces"
                | "prefer"
                | "preferred"
                | "prefers"
                | "should"
                | "mandatory"
                | "forbid"
                | "forbidden"
        ) {
            out.has_normative = true;
        }
        if matches!(
            s,
            "never"
                | "avoid"
                | "pitfall"
                | "pitfalls"
                | "regression"
                | "regressions"
                | "failure"
                | "failures"
                | "deadlock"
                | "deadlocks"
                | "warning"
                | "warnings"
                | "forbid"
                | "forbidden"
                | "corrupt"
                | "corruption"
                | "panic"
                | "crash"
        ) || (matches!(s, "do" | "must") && next == Some("not"))
        {
            out.has_pitfall = true;
        }
    }
    out
}

/// Streams normalized, lightly stemmed lowercase terms to `f` using a single reusable scratch
/// buffer (zero per-token heap allocations), matching [`tokenize`] bit-for-bit.
pub fn for_each_token(text: &str, mut f: impl FnMut(&str)) {
    let mut current = String::with_capacity(32);
    let mut prev_lower = false;

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if ch.is_uppercase() && prev_lower && !current.is_empty() {
                emit_normalized(&mut current, &mut f);
                current.clear();
            }
            current.push(ch.to_ascii_lowercase());
            prev_lower = ch.is_lowercase();
        } else {
            if !current.is_empty() {
                emit_normalized(&mut current, &mut f);
                current.clear();
            }
            prev_lower = false;
        }
    }
    if !current.is_empty() {
        emit_normalized(&mut current, &mut f);
    }
}

/// Tokenizes text into normalized, lightly stemmed lowercase terms,
/// preserving compound code identifiers (`camelCase`, `snake_case`, `kebab-case`).
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_token(text, |tok| out.push(tok.to_string()));
    out
}

/// Computes term frequency counts over tokenized text.
#[must_use]
pub fn term_frequencies(text: &str) -> BTreeMap<String, usize> {
    let mut tf = BTreeMap::new();
    for tok in tokenize(text) {
        *tf.entry(tok).or_insert(0) += 1;
    }
    tf
}

/// Extracts L2-normalized sorted `(trigram_id, weight)` pairs into a caller-owned `Vec`
/// using zero per-token `String` or `BTreeMap` allocations.
pub fn char_trigram_weights_vec(text: &str, out: &mut Vec<(u32, f64)>) {
    out.clear();
    for_each_token(text, |tok| {
        let bytes = tok.as_bytes();
        if bytes.len() < 3 {
            out.push((hash_trigram(bytes), 1.0));
            return;
        }
        for win in bytes.windows(3) {
            out.push((hash_trigram(win), 1.0));
        }
    });
    if out.is_empty() {
        return;
    }
    out.sort_unstable_by_key(|&(h, _)| h);
    let mut write = 0_usize;
    for read in 0..out.len() {
        let (h, w) = out[read];
        if write > 0 && out[write - 1].0 == h {
            out[write - 1].1 += w;
        } else {
            out[write] = (h, w);
            write += 1;
        }
    }
    out.truncate(write);
    let norm = out.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for (_, v) in out.iter_mut() {
            *v *= inv;
        }
    }
}

/// Extracts character trigrams from normalized tokens for subword/morphological matching.
#[must_use]
pub fn char_trigram_weights(text: &str) -> BTreeMap<u32, f64> {
    let mut vec = Vec::with_capacity(64);
    char_trigram_weights_vec(text, &mut vec);
    vec.into_iter().collect()
}

/// Computes cosine similarity between two L2-normalized sparse trigram maps.
#[must_use]
pub fn sparse_cosine(a: &BTreeMap<u32, f64>, b: &BTreeMap<u32, f64>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut dot = 0.0;
    for (k, &va) in small {
        if let Some(&vb) = large.get(k) {
            dot += va * vb;
        }
    }
    dot.clamp(0.0, 1.0)
}

/// Computes token Jaccard similarity between two texts (used for redundancy & deduplication).
#[must_use]
pub fn token_jaccard(a: &str, b: &str) -> f64 {
    let set_a: BTreeSet<String> = tokenize(a).into_iter().collect();
    let set_b: BTreeSet<String> = tokenize(b).into_iter().collect();
    if set_a.is_empty() || set_b.is_empty() {
        return 0.0;
    }
    let inter = set_a.intersection(&set_b).count();
    let union = set_a.len() + set_b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

fn emit_normalized(buf: &mut String, f: &mut impl FnMut(&str)) {
    if buf.len() < 2 || STOPWORDS.contains(&buf.as_str()) {
        return;
    }
    light_stem_in_place(buf);
    if buf.len() >= 2 && !STOPWORDS.contains(&buf.as_str()) {
        f(buf.as_str());
    }
}

/// Lightweight deterministic suffix stripper operating in place (zero extra heap allocations).
fn light_stem_in_place(word: &mut String) {
    let bytes = word.as_bytes();
    if bytes.len() <= 4 || bytes.iter().any(u8::is_ascii_digit) {
        return;
    }
    if word.ends_with("ies") && word.len() >= 6 {
        let new_len = word.len() - 3;
        word.truncate(new_len);
        word.push('y');
        return;
    }
    for suffix in ["ing", "ed", "es", "ly"] {
        if word.ends_with(suffix) && word.len() - suffix.len() >= 4 {
            let new_len = word.len() - suffix.len();
            word.truncate(new_len);
            return;
        }
    }
    if word.ends_with('s') && !word.ends_with("ss") && !word.ends_with("us") && word.len() > 4 {
        word.pop();
    }
}

fn hash_trigram(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(16_777_619);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_camel_and_snake_identifiers() {
        let toks = tokenize("deployCluster_v2 using kubeConfig");
        assert!(toks.contains(&"deploy".to_string()));
        assert!(toks.contains(&"cluster".to_string()));
        assert!(toks.contains(&"v2".to_string()));
        assert!(toks.contains(&"kube".to_string()));
        assert!(toks.contains(&"config".to_string()));
    }

    #[test]
    fn trigram_cosine_matches_morphological_variants() {
        let a = char_trigram_weights("postgresql connection pool timeout");
        let b = char_trigram_weights("postgres pooling timeouts");
        let c = char_trigram_weights("frontend css button color");
        assert!(sparse_cosine(&a, &b) > sparse_cosine(&a, &c) + 0.25);
    }

    #[test]
    fn whole_word_and_polarity_reject_substring_false_positives() {
        assert!(has_whole_word("verified_test_runner", "test"));
        assert!(!has_whole_word("protester latest_bot contestant", "test"));

        let p_false = analyze_text_polarity("Nevertheless we bought mustard sauce.");
        assert!(!p_false.has_negation);
        assert!(!p_false.has_normative);

        let p_true = analyze_text_polarity("Must verify schemas and never skip migrations.");
        assert!(p_true.has_negation);
        assert!(p_true.has_normative);
        assert!(p_true.has_pitfall);
    }
}
