//! Deterministic identifier-aware tokenizer, lightweight stemmer, and character n-gram extractor.

use std::collections::{BTreeMap, BTreeSet};

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in",
    "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with", "we", "you", "your", "our",
    "can", "could", "should", "would", "do", "does", "did", "will", "not", "no", "if", "then",
    "than", "about", "after", "before", "using", "use", "via",
];

/// Tokenizes text into normalized, lightly stemmed lowercase terms,
/// preserving compound code identifiers (`camelCase`, `snake_case`, `kebab-case`).
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut prev_lower = false;

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            // Split camelCase boundaries (e.g., `fetchUserData` -> `fetch`, `user`, `data`).
            if ch.is_uppercase() && prev_lower && !current.is_empty() {
                push_normalized(&mut out, &current);
                current.clear();
            }
            current.push(ch.to_ascii_lowercase());
            prev_lower = ch.is_lowercase();
        } else {
            if !current.is_empty() {
                push_normalized(&mut out, &current);
                current.clear();
            }
            prev_lower = false;
        }
    }
    if !current.is_empty() {
        push_normalized(&mut out, &current);
    }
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

fn push_normalized(out: &mut Vec<String>, raw: &str) {
    if raw.len() < 2 || STOPWORDS.contains(&raw) {
        return;
    }
    let stemmed = light_stem(raw);
    if stemmed.len() >= 2 && !STOPWORDS.contains(&stemmed.as_str()) {
        out.push(stemmed);
    }
}

/// Lightweight deterministic suffix stripper (safe for technical and code vocabulary).
fn light_stem(word: &str) -> String {
    let bytes = word.as_bytes();
    if bytes.len() <= 4 || bytes.iter().any(u8::is_ascii_digit) {
        return word.to_string();
    }
    if let Some(stem) = word.strip_suffix("ies")
        && stem.len() >= 3
    {
        return format!("{stem}y");
    }
    for suffix in ["ing", "ed", "es", "ly"] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 4
        {
            return stem.to_string();
        }
    }
    if let Some(stem) = word.strip_suffix('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && stem.len() >= 4
    {
        return stem.to_string();
    }
    word.to_string()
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
