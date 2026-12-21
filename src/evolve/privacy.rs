//! Write-Time Privacy & Secret Redaction Sanitizer
//! (`rohitg00/agentmemory`-inspired, 100% pure-`std` safe Rust, 0 external crates).
//!
//! Proactively strips user-marked `<private>...</private>` blocks AND scrubs sensitive credentials
//! (OpenAI/Anthropic keys, GitHub PATs, AWS access keys, Google API keys, PEM private keys,
//! `Bearer` tokens, JWTs, database connection passwords, and `API_KEY=`/`SECRET=`/`TOKEN=`
//! assignments) **before** text ever reaches [`crate::graph::HypergraphStore`], WAL,
//! `observations.jsonl`, `session_commit`, or portable `MemCube` exports!

use std::collections::BTreeSet;

use crate::model::NodeDraft;

/// Configuration governing write-time privacy & secret redaction.
#[derive(Debug, Clone)]
pub struct PrivacyConfig {
    /// Strip `<private>...</private>` blocks (case-insensitive, multiline-safe, default `true`).
    pub strip_private_tags: bool,
    /// Auto-redact API keys, tokens, PEM blocks, JWTs, and inline DB passwords (default `true`).
    pub redact_secrets: bool,
    /// Replacement placeholder emitted for stripped `<private>` blocks.
    pub private_placeholder: String,
    /// Replacement placeholder emitted for scrubbed credentials.
    pub secret_placeholder: String,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            strip_private_tags: true,
            redact_secrets: true,
            private_placeholder: "[REDACTED:PRIVATE]".to_string(),
            secret_placeholder: "[REDACTED:SECRET]".to_string(),
        }
    }
}

/// Auditable output produced by [`sanitize_for_memory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedText {
    /// Scrubbed text safe for persistent storage and sharing.
    pub cleaned: String,
    /// Number of `<private>...</private>` blocks removed.
    pub private_blocks_stripped: usize,
    /// Number of secret tokens / blocks scrubbed.
    pub secrets_redacted: usize,
    /// Distinct categories redacted (`"private_tag"`, `"pem_key"`, `"api_key"`, `"bearer_jwt"`, `"db_password"`, `"env_secret"`).
    pub redacted_categories: Vec<String>,
}

impl SanitizedText {
    /// Returns `true` if any private block or secret was removed.
    #[must_use]
    pub const fn had_redactions(&self) -> bool {
        self.private_blocks_stripped > 0 || self.secrets_redacted > 0
    }
}

/// Sanitizes `input` according to `cfg`, stripping `<private>...</private>` spans and redacting
/// credentials before persistence!
#[must_use]
pub fn sanitize_for_memory(input: &str, cfg: &PrivacyConfig) -> SanitizedText {
    let mut text = input.to_string();
    let mut private_blocks_stripped = 0_usize;
    let mut secrets_redacted = 0_usize;
    let mut cats: BTreeSet<String> = BTreeSet::new();

    if cfg.strip_private_tags {
        let (stripped, count) = strip_private_tag_blocks(&text, &cfg.private_placeholder);
        if count > 0 {
            text = stripped;
            private_blocks_stripped += count;
            cats.insert("private_tag".to_string());
        }
    }

    if cfg.redact_secrets {
        // 1. Multi-line PEM private key blocks.
        let (after_pem, pem_cnt) = redact_pem_blocks(&text, &cfg.secret_placeholder);
        if pem_cnt > 0 {
            text = after_pem;
            secrets_redacted += pem_cnt;
            cats.insert("pem_key".to_string());
        }

        // 2. Database URLs with inline credentials (`postgres://user:PASS@host`).
        let (after_db, db_cnt) = redact_db_passwords(&text, &cfg.secret_placeholder);
        if db_cnt > 0 {
            text = after_db;
            secrets_redacted += db_cnt;
            cats.insert("db_password".to_string());
        }

        // 3. `Bearer <token>` headers & JWTs.
        let (after_bearer, b_cnt) = redact_bearer_and_jwt(&text, &cfg.secret_placeholder);
        if b_cnt > 0 {
            text = after_bearer;
            secrets_redacted += b_cnt;
            cats.insert("bearer_jwt".to_string());
        }

        // 4. Prefixed vendor keys (`sk-`, `ghp_`, `github_pat_`, `AKIA`, `AIza`, `xoxb-`).
        let (after_keys, k_cnt) = redact_prefixed_keys(&text, &cfg.secret_placeholder);
        if k_cnt > 0 {
            text = after_keys;
            secrets_redacted += k_cnt;
            cats.insert("api_key".to_string());
        }

        // 5. Key-value secret assignments (`API_KEY=...`, `PASSWORD=...`, `SECRET_TOKEN=...`).
        let (after_kv, kv_cnt) = redact_secret_assignments(&text, &cfg.secret_placeholder);
        if kv_cnt > 0 {
            text = after_kv;
            secrets_redacted += kv_cnt;
            cats.insert("env_secret".to_string());
        }
    }

    SanitizedText {
        cleaned: text,
        private_blocks_stripped,
        secrets_redacted,
        redacted_categories: cats.into_iter().collect(),
    }
}

/// Sanitizes a [`NodeDraft`] in place (`body`, `digest`, and `extra_frontmatter`) prior to retention.
pub fn sanitize_node_draft(draft: &mut NodeDraft, cfg: &PrivacyConfig) -> SanitizedText {
    let mut priv_total = 0_usize;
    let mut sec_total = 0_usize;
    let mut cats: BTreeSet<String> = BTreeSet::new();

    let body_res = sanitize_for_memory(&draft.body, cfg);
    draft.body = body_res.cleaned;
    priv_total += body_res.private_blocks_stripped;
    sec_total += body_res.secrets_redacted;
    cats.extend(body_res.redacted_categories);

    if !draft.digest.is_empty() {
        let dig_res = sanitize_for_memory(&draft.digest, cfg);
        draft.digest = dig_res.cleaned;
        priv_total += dig_res.private_blocks_stripped;
        sec_total += dig_res.secrets_redacted;
        cats.extend(dig_res.redacted_categories);
    }

    for val in draft.extra_frontmatter.values_mut() {
        let vres = sanitize_for_memory(val, cfg);
        *val = vres.cleaned;
        priv_total += vres.private_blocks_stripped;
        sec_total += vres.secrets_redacted;
        cats.extend(vres.redacted_categories);
    }

    SanitizedText {
        cleaned: draft.body.clone(),
        private_blocks_stripped: priv_total,
        secrets_redacted: sec_total,
        redacted_categories: cats.into_iter().collect(),
    }
}

fn strip_private_tag_blocks(input: &str, placeholder: &str) -> (String, usize) {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0_usize;
    let mut count = 0_usize;

    while let Some(rel_open) = lower[pos..].find("<private>") {
        let open_idx = pos + rel_open;
        out.push_str(&input[pos..open_idx]);
        if !placeholder.is_empty() {
            out.push_str(placeholder);
        }
        count += 1;
        let after_open = open_idx + "<private>".len();
        if let Some(rel_close) = lower[after_open..].find("</private>") {
            pos = after_open + rel_close + "</private>".len();
        } else {
            // Unclosed `<private>` tag fails CLOSED (redacts to end of text!).
            pos = input.len();
            break;
        }
    }
    out.push_str(&input[pos..]);
    (out, count)
}

fn redact_pem_blocks(input: &str, placeholder: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut pos = 0_usize;
    let mut count = 0_usize;
    while let Some(rel) = input[pos..].find("-----BEGIN ") {
        let start = pos + rel;
        let line_end = input[start..].find('\n').map_or(input.len(), |r| start + r);
        let header = &input[start..line_end];
        if header.contains("PRIVATE KEY-----") {
            out.push_str(&input[pos..start]);
            out.push_str(placeholder);
            count += 1;
            if let Some(end_rel) = input[line_end..].find("-----END ") {
                let end_hdr = line_end + end_rel;
                let after_end = input[end_hdr..]
                    .find("-----")
                    .and_then(|_| {
                        input[end_hdr + 9..]
                            .find("-----")
                            .map(|r| end_hdr + 9 + r + 5)
                    })
                    .unwrap_or(input.len());
                pos = after_end;
            } else {
                pos = input.len();
                break;
            }
        } else {
            out.push_str(&input[pos..line_end]);
            pos = line_end;
        }
    }
    out.push_str(&input[pos..]);
    (out, count)
}

fn redact_db_passwords(input: &str, placeholder: &str) -> (String, usize) {
    let schemes = [
        "postgres://",
        "postgresql://",
        "mysql://",
        "mongodb://",
        "mongodb+srv://",
        "redis://",
        "rediss://",
        "amqp://",
    ];
    let mut out = input.to_string();
    let mut count = 0_usize;
    for scheme in schemes {
        let mut rebuilt = String::with_capacity(out.len());
        let mut pos = 0_usize;
        while let Some(rel) = out[pos..].find(scheme) {
            let s = pos + rel;
            let after_scheme = s + scheme.len();
            // Find end of URI token.
            let uri_end = out[after_scheme..]
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | '>' | ','))
                .map_or(out.len(), |r| after_scheme + r);
            let authority_and_path = &out[after_scheme..uri_end];
            if let Some(at_pos) = authority_and_path.find('@') {
                let creds = &authority_and_path[..at_pos];
                if let Some(colon_pos) = creds.find(':') {
                    let pass = &creds[colon_pos + 1..];
                    if !pass.is_empty() && pass != placeholder {
                        rebuilt.push_str(&out[pos..=(after_scheme + colon_pos)]);
                        rebuilt.push_str(placeholder);
                        rebuilt.push_str(&authority_and_path[at_pos..]);
                        pos = uri_end;
                        count += 1;
                        continue;
                    }
                }
            }
            rebuilt.push_str(&out[pos..uri_end]);
            pos = uri_end;
        }
        rebuilt.push_str(&out[pos..]);
        out = rebuilt;
    }
    (out, count)
}

fn redact_bearer_and_jwt(input: &str, placeholder: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut count = 0_usize;
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut i = 0_usize;

    while i < n {
        // Case-insensitive `Bearer <token>` (token len >= 16).
        if i + 7 < n
            && input.is_char_boundary(i)
            && input.is_char_boundary(i + 7)
            && input[i..i + 7].eq_ignore_ascii_case("bearer ")
        {
            let mut tok_start = i + 7;
            while tok_start < n && bytes[tok_start] == b' ' {
                tok_start += 1;
            }
            let mut tok_end = tok_start;
            while tok_end < n && is_token_byte(bytes[tok_end]) {
                tok_end += 1;
            }
            if tok_end.saturating_sub(tok_start) >= 16 {
                out.push_str(&input[i..tok_start]);
                out.push_str(placeholder);
                count += 1;
                i = tok_end;
                continue;
            }
        }
        // Standalone JWT (`eyJ<base64>.eyJ<base64>.<sig>`).
        if i + 3 < n && &bytes[i..i + 3] == b"eyJ" {
            let mut end = i;
            while end < n && is_token_byte(bytes[end]) {
                end += 1;
            }
            let cand = &input[i..end];
            let dot_count = cand.bytes().filter(|&b| b == b'.').count();
            if dot_count == 2 && cand.len() >= 30 {
                out.push_str(placeholder);
                count += 1;
                i = end;
                continue;
            }
        }
        let ch_len = input[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&input[i..i + ch_len]);
        i += ch_len;
    }
    (out, count)
}

fn redact_prefixed_keys(input: &str, placeholder: &str) -> (String, usize) {
    let prefixes: &[(&[u8], usize)] = &[
        (b"sk-ant-", 20),
        (b"sk-proj-", 20),
        (b"sk-", 20),
        (b"ghp_", 20),
        (b"gho_", 20),
        (b"ghu_", 20),
        (b"ghs_", 20),
        (b"github_pat_", 24),
        (b"AKIA", 20),
        (b"AIza", 24),
        (b"xoxb-", 20),
        (b"xoxp-", 20),
    ];

    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut count = 0_usize;
    let mut i = 0_usize;

    while i < n {
        let prev_boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let mut matched_end: Option<usize> = None;
        if prev_boundary {
            for &(pref, min_len) in prefixes {
                if i + pref.len() <= n && &bytes[i..i + pref.len()] == pref {
                    let mut end = i + pref.len();
                    while end < n && is_key_byte(bytes[end]) {
                        end += 1;
                    }
                    if end - i >= min_len {
                        matched_end = Some(end);
                        break;
                    }
                }
            }
        }
        if let Some(end) = matched_end {
            out.push_str(placeholder);
            count += 1;
            i = end;
        } else {
            let ch_len = input[i..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&input[i..i + ch_len]);
            i += ch_len;
        }
    }
    (out, count)
}

fn redact_secret_assignments(input: &str, placeholder: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut count = 0_usize;
    let secret_keys = [
        "api_key",
        "apikey",
        "secret_key",
        "access_token",
        "auth_token",
        "client_secret",
        "db_password",
        "password",
        "private_key",
    ];

    for (line_idx, line) in input.split('\n').enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        if let Some(eq_pos) = line.find('=') {
            let lhs = line[..eq_pos].trim();
            let lhs_low = lhs.to_ascii_lowercase();
            let key_token = lhs_low
                .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or("");
            let is_secret_key = secret_keys
                .iter()
                .any(|sk| key_token == *sk || key_token.ends_with(&format!("_{sk}")));
            let rhs = line[eq_pos + 1..].trim();
            let unquoted = rhs.trim_matches('"').trim_matches('\'');
            let already_redacted = unquoted.contains("REDACTED") || unquoted.starts_with('$');
            if is_secret_key && unquoted.len() >= 8 && !already_redacted {
                out.push_str(&line[..=eq_pos]);
                out.push_str(placeholder);
                count += 1;
                continue;
            }
        }
        out.push_str(line);
    }
    (out, count)
}

const fn is_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'/' | b'=')
}

const fn is_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn privacy_sanitizer_strips_private_tags_and_scrubs_credentials_before_persistence() {
        let raw = concat!(
            "Switched API client to timeout=30s.\n",
            "<private>My personal SSH passphrase is super-secret-xyz.</private>\n",
            "OPENAI_API_KEY=",
            "sk",
            "-proj-1234567890abcdefghij123456\n",
            "Connect via postgres://admin:TopSecretPass99@db.internal:5432/prod\n",
            "Auth header: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.signaturepayload123\n",
            "-----BEGIN RSA ",
            "PRIVATE KEY-----\nMIIEowIBAAKCAQEAtest\n-----END RSA ",
            "PRIVATE KEY-----\n"
        );
        let res = sanitize_for_memory(raw, &PrivacyConfig::default());
        assert!(res.had_redactions());
        assert_eq!(res.private_blocks_stripped, 1);
        assert!(res.secrets_redacted >= 4);
        assert!(!res.cleaned.contains("super-secret-xyz"));
        assert!(!res.cleaned.contains("1234567890abcdefghij"));
        assert!(!res.cleaned.contains("TopSecretPass99"));
        assert!(!res.cleaned.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!res.cleaned.contains("MIIEowIBAAKCAQEAtest"));
        assert!(res.cleaned.contains("Switched API client to timeout=30s."));
        assert!(
            res.cleaned
                .contains("postgres://admin:[REDACTED:SECRET]@db.internal:5432/prod")
        );
        assert!(res.cleaned.contains("[REDACTED:PRIVATE]"));
    }
}
