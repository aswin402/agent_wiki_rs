//! Deterministic identifier-aware tokenizer, lightweight stemmer, and character n-gram extractor.

use std::collections::{BTreeMap, BTreeSet};

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in",
    "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with", "we", "you", "your", "our",
    "can", "could", "should", "would", "do", "does", "did", "will", "not", "no", "if", "then",
    "than", "about", "after", "before", "using", "use", "via",
];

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

/// Extracts character trigrams from normalized tokens for subword/morphological matching.
#[must_use]
pub fn char_trigram_weights(text: &str) -> BTreeMap<u32, f64> {
    let mut counts: BTreeMap<u32, f64> = BTreeMap::new();
    for tok in tokenize(text) {
        let bytes = tok.as_bytes();
        if bytes.len() < 3 {
            let h = hash_trigram(bytes);
            *counts.entry(h).or_insert(0.0) += 1.0;
            continue;
        }
        for win in bytes.windows(3) {
            let h = hash_trigram(win);
            *counts.entry(h).or_insert(0.0) += 1.0;
        }
    }
    // L2 normalize for fast dot-product cosine similarity.
    let norm = counts.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in counts.values_mut() {
            *v /= norm;
        }
    }
    counts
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
}
