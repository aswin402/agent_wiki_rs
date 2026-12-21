//! `Headroom`-Inspired Content-Type-Aware `SmartCrusher` & Reversible `CCR`
//! (Compress-Cache-Retrieve) Engine (pure `std` Rust, zero external crates).
//!
//! Compresses verbose raw tool outputs (JSON arrays, build/test logs, source files, and prose)
//! by 60–95% while deterministically preserving **100% of errors, anomalies, and query-relevant
//! signals**, caching every original payload under a content-addressed key (`ccr_<hex>`) for
//! lossless on-demand recovery via `retrieve`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::ingest::ast_grep::{CstKind, CstTree};
use crate::io::crypto_log::jcs_canonicalize;
use crate::io::json::JsonValue;
use crate::model::node::estimate_tokens;

/// Auto-detected payload modality routed to a specialized compressor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentType {
    /// Structured JSON array or object payload.
    Json,
    /// Unified `git diff` / patch payload.
    Diff,
    /// Multi-line execution, build, test, or server log output.
    Log,
    /// Structured source code (Rust, Python, TS/JS, Go, Java, C#, C/C++).
    Code,
    /// General Markdown or natural-language prose.
    Prose,
}

impl ContentType {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Diff => "diff",
            Self::Log => "log",
            Self::Code => "code",
            Self::Prose => "prose",
        }
    }
}

/// Configuration knobs for `SmartCrusher` compression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressConfig {
    /// Target maximum token budget for compressed output (default `350`).
    pub target_max_tokens: usize,
    /// Optional focus query; matching rows/lines/symbols are always prioritized.
    pub query_focus: Option<String>,
    /// Number of leading items/lines to keep verbatim (default `3`).
    pub keep_head: usize,
    /// Number of trailing items/lines to keep verbatim (default `2`).
    pub keep_tail: usize,
    /// Neighboring context lines to retain around anomaly/error lines in logs (default `1`).
    pub context_window_lines: usize,
}

impl Default for CompressConfig {
    fn default() -> Self {
        Self {
            target_max_tokens: 350,
            query_focus: None,
            keep_head: 3,
            keep_tail: 2,
            context_window_lines: 1,
        }
    }
}

/// Output produced by [`CcrCache::compress`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompressedOutput {
    /// Content-addressed retrieval key (`ccr_<16-hex>`).
    pub cache_key: String,
    /// Detected payload modality.
    pub content_type: ContentType,
    /// Estimated token count of original uncompressed payload.
    pub raw_tokens: usize,
    /// Estimated token count of compressed payload.
    pub compressed_tokens: usize,
    /// Fraction of tokens saved in `[0.0, 1.0]`.
    pub savings_ratio: f64,
    /// Number of anomaly/error items explicitly preserved.
    pub anomalies_preserved: usize,
    /// Compressed text ready for agent context injection (contains `ccr_<hex>` marker).
    pub text: String,
}

/// Cumulative observability telemetry across `SmartCrusher` / `CCR` operations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompressionStats {
    /// Total compression calls processed.
    pub calls: usize,
    /// Cumulative raw uncompressed tokens observed.
    pub raw_tokens_total: usize,
    /// Cumulative compressed tokens emitted.
    pub compressed_tokens_total: usize,
    /// Number of reversible `CCR` retrieval lookups served.
    pub cache_hits: usize,
}

impl CompressionStats {
    /// Total tokens saved across all calls.
    #[must_use]
    pub const fn tokens_saved(&self) -> usize {
        self.raw_tokens_total
            .saturating_sub(self.compressed_tokens_total)
    }

    /// Aggregate compression savings ratio in `[0.0, 1.0]`.
    #[must_use]
    pub fn overall_savings_ratio(&self) -> f64 {
        if self.raw_tokens_total == 0 {
            0.0
        } else {
            self.tokens_saved() as f64 / self.raw_tokens_total as f64
        }
    }
}

/// Stored original payload inside [`CcrCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct CcrEntry {
    content_type: ContentType,
    raw_text: String,
    raw_tokens: usize,
}

/// In-memory (with optional disk mirror) content-addressed **Compress-Cache-Retrieve (CCR)** store.
#[derive(Debug, Clone, Default)]
pub struct CcrCache {
    entries: BTreeMap<String, CcrEntry>,
    stats: CompressionStats,
}

impl CcrCache {
    /// Creates an empty [`CcrCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns cumulative compression telemetry.
    #[must_use]
    pub const fn stats(&self) -> &CompressionStats {
        &self.stats
    }

    /// Returns the number of cached reversible payloads.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no payloads are cached yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Compresses `raw` using `SmartCrusher`, caches the exact original under `ccr_<hex>`,
    /// and returns a compact representation carrying the reversible retrieval marker.
    pub fn compress(&mut self, raw: &str, cfg: &CompressConfig) -> CompressedOutput {
        let content_type = detect_content_type(raw);
        let raw_tokens = estimate_tokens(raw);
        let cache_key = format!("ccr_{:016x}", fnv1a_64(raw.as_bytes()));

        self.entries
            .entry(cache_key.clone())
            .or_insert_with(|| CcrEntry {
                content_type,
                raw_text: raw.to_string(),
                raw_tokens,
            });

        let (compressed, anomalies_preserved) = if raw_tokens <= cfg.target_max_tokens {
            (raw.to_string(), count_anomaly_lines(raw))
        } else {
            match content_type {
                ContentType::Json => crush_json(raw, &cache_key, cfg),
                ContentType::Diff => crush_diff(raw, &cache_key, cfg),
                ContentType::Log => crush_log(raw, &cache_key, cfg),
                ContentType::Code => crush_code(raw, &cache_key, cfg),
                ContentType::Prose => crush_prose(raw, &cache_key, cfg),
            }
        };

        let compressed_tokens = estimate_tokens(&compressed);
        let savings_ratio = if raw_tokens == 0 || compressed_tokens >= raw_tokens {
            0.0
        } else {
            (raw_tokens - compressed_tokens) as f64 / raw_tokens as f64
        };

        self.stats.calls += 1;
        self.stats.raw_tokens_total += raw_tokens;
        self.stats.compressed_tokens_total += compressed_tokens;

        CompressedOutput {
            cache_key,
            content_type,
            raw_tokens,
            compressed_tokens,
            savings_ratio,
            anomalies_preserved,
            text: compressed,
        }
    }

    /// Also mirrors a cached payload to `<dir>/<cache_key>.txt` so cross-process CLI/MCP calls
    /// can retrieve it reversibly across restarts.
    pub fn mirror_to_dir(&self, cache_key: &str, dir: &Path) -> std::io::Result<()> {
        if let Some(entry) = self.entries.get(cache_key) {
            fs::create_dir_all(dir)?;
            fs::write(dir.join(format!("{cache_key}.txt")), &entry.raw_text)?;
        }
        Ok(())
    }

    /// Reversibly retrieves the original payload (full byte-exact text, optional line range
    /// `1-indexed inclusive`, or optional substring/keyword filter). Falls back to `disk_dir`
    /// when not resident in memory.
    pub fn retrieve(
        &mut self,
        cache_key: &str,
        filter: Option<&str>,
        line_range: Option<(usize, usize)>,
        disk_dir: Option<&Path>,
    ) -> Option<String> {
        let key = cache_key.trim().trim_start_matches("ccr:");
        let raw = if let Some(entry) = self.entries.get(key) {
            entry.raw_text.clone()
        } else {
            let dir = disk_dir?;
            let safe = sanitize_cache_key(key)?;
            let path = dir.join(format!("{safe}.txt"));
            let loaded = fs::read_to_string(path).ok()?;
            self.entries.insert(
                safe,
                CcrEntry {
                    content_type: detect_content_type(&loaded),
                    raw_tokens: estimate_tokens(&loaded),
                    raw_text: loaded.clone(),
                },
            );
            loaded
        };

        self.stats.cache_hits += 1;

        if filter.is_none() && line_range.is_none() {
            return Some(raw);
        }

        let lines: Vec<&str> = raw.lines().collect();
        let (start, end) = match line_range {
            Some((s, e)) => (s.saturating_sub(1).min(lines.len()), e.min(lines.len())),
            None => (0, lines.len()),
        };

        let mut selected = Vec::new();
        let needle = filter.map(str::to_ascii_lowercase);
        for (idx, &line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(ref q) = needle {
                if line.to_ascii_lowercase().contains(q) {
                    selected.push(format!("{}: {line}", idx + 1));
                }
            } else {
                selected.push(format!("{}: {line}", idx + 1));
            }
        }
        Some(selected.join("\n"))
    }
}

/// Auto-detects whether `raw` is JSON, execution logs, source code, or prose.
#[must_use]
pub fn detect_content_type(raw: &str) -> ContentType {
    let trimmed = raw.trim();
    if ((trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('{') && trimmed.ends_with('}')))
        && JsonValue::parse(trimmed).is_ok()
    {
        return ContentType::Json;
    }

    let lines: Vec<&str> = raw.lines().take(60).collect();
    let diff_signals = lines
        .iter()
        .filter(|l| {
            l.starts_with("diff --git ")
                || l.starts_with("--- a/")
                || l.starts_with("+++ b/")
                || l.starts_with("@@ -")
        })
        .count();
    if diff_signals >= 2 {
        return ContentType::Diff;
    }

    let mut code_signals = 0_usize;
    let mut log_signals = 0_usize;
    for line in &lines {
        let t = line.trim();
        if t.starts_with("pub fn ")
            || t.starts_with("fn ")
            || t.starts_with("struct ")
            || t.starts_with("pub struct ")
            || t.starts_with("impl ")
            || t.starts_with("def ")
            || t.starts_with("class ")
            || t.starts_with("import ")
            || t.starts_with("use ")
            || t.starts_with("export function ")
            || t.starts_with("func ")
        {
            code_signals += 1;
        }
        let low = t.to_ascii_lowercase();
        let has_iso_ts = t.len() >= 19
            && t.as_bytes()[4] == b'-'
            && t.as_bytes()[7] == b'-'
            && t.as_bytes()[0..4].iter().all(u8::is_ascii_digit)
            && t.as_bytes()[5..7].iter().all(u8::is_ascii_digit)
            && t.as_bytes()[8..10].iter().all(u8::is_ascii_digit);
        let kv_pairs = t
            .split_whitespace()
            .filter(|tok| {
                tok.split_once('=').is_some_and(|(k, v)| {
                    !k.is_empty()
                        && !v.is_empty()
                        && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                })
            })
            .count();
        if has_iso_ts
            || kv_pairs >= 2
            || low.starts_with('[')
            || low.contains(" info ")
            || low.contains(" warn ")
            || low.contains(" error ")
            || low.contains(" debug ")
            || low.starts_with("test ")
            || low.contains("passed")
            || low.contains("failed")
            || low.contains("panicked")
            || low.contains("traceback")
        {
            log_signals += 1;
        }
    }

    if code_signals >= 2 && code_signals >= log_signals {
        ContentType::Code
    } else if log_signals >= 3 {
        ContentType::Log
    } else {
        ContentType::Prose
    }
}

/// Specialized JSON `SmartCrusher`: preserves 100% of error/anomaly/query-matched rows
/// and converts uniform arrays to compact schema-header tabular form.
fn crush_json(raw: &str, cache_key: &str, cfg: &CompressConfig) -> (String, usize) {
    let Ok(parsed) = JsonValue::parse(raw.trim()) else {
        return crush_log(raw, cache_key, cfg);
    };
    let focus_terms = query_terms(cfg.query_focus.as_deref());

    // Locate either a top-level array or the largest wrapped array field (e.g. `items`, `results`, `logs`).
    let (wrapper_prefix, arr_opt) = match &parsed {
        JsonValue::Array(items) => (None, Some(items.as_slice())),
        JsonValue::Object(map) => {
            let mut best_key: Option<&str> = None;
            let mut best_arr: Option<&[JsonValue]> = None;
            for (k, v) in map {
                if let JsonValue::Array(items) = v
                    && best_arr.is_none_or(|b| items.len() > b.len())
                {
                    best_key = Some(k.as_str());
                    best_arr = Some(items.as_slice());
                }
            }
            (best_key, best_arr)
        }
        _ => (None, None),
    };

    if let Some(items) = arr_opt
        && items.len() > cfg.keep_head + cfg.keep_tail
    {
        let mut keep_indices: BTreeSet<usize> = BTreeSet::new();
        let mut anomaly_indices: BTreeSet<usize> = BTreeSet::new();
        let n = items.len();

        for i in 0..cfg.keep_head.min(n) {
            keep_indices.insert(i);
        }
        for i in n.saturating_sub(cfg.keep_tail)..n {
            keep_indices.insert(i);
        }
        let stat_outliers = detect_statistical_json_outliers(items);
        for (i, item) in items.iter().enumerate() {
            if is_anomalous_json(item) || stat_outliers.contains(&i) {
                keep_indices.insert(i);
                anomaly_indices.insert(i);
            } else if !focus_terms.is_empty() && json_matches_terms(item, &focus_terms) {
                keep_indices.insert(i);
            }
        }

        // Check whether items are uniform JSON objects for ultra-compact columnar tabular rendering!
        let common_keys = uniform_object_keys(items);
        let mut out = String::new();
        if let Some(wk) = wrapper_prefix {
            let _ = writeln!(
                out,
                "[SmartCrusher JSON `{wk}`: {n} items -> {} kept ({} anomalies), retrieve full via `{cache_key}`]",
                keep_indices.len(),
                anomaly_indices.len()
            );
        } else {
            let _ = writeln!(
                out,
                "[SmartCrusher JSON Array: {n} items -> {} kept ({} anomalies), retrieve full via `{cache_key}`]",
                keep_indices.len(),
                anomaly_indices.len()
            );
        }

        if let Some(keys) = common_keys {
            let _ = writeln!(out, "idx | {}", keys.join(" | "));
            let mut prev_idx: Option<usize> = None;
            for &idx in &keep_indices {
                if let Some(prev) = prev_idx
                    && idx > prev + 1
                {
                    let omitted = idx - prev - 1;
                    let _ = writeln!(
                        out,
                        "... [{omitted} normal rows omitted; `{cache_key}`] ..."
                    );
                }
                let marker = if anomaly_indices.contains(&idx) {
                    "!"
                } else {
                    ""
                };
                if let JsonValue::Object(map) = &items[idx] {
                    let cols: Vec<String> = keys
                        .iter()
                        .map(|k| {
                            map.get(k)
                                .map_or_else(|| "-".to_string(), compact_json_cell)
                        })
                        .collect();
                    let _ = writeln!(out, "{marker}{idx} | {}", cols.join(" | "));
                }
                prev_idx = Some(idx);
            }
        } else {
            let mut prev_idx: Option<usize> = None;
            for &idx in &keep_indices {
                if let Some(prev) = prev_idx
                    && idx > prev + 1
                {
                    let omitted = idx - prev - 1;
                    let _ = writeln!(out, "... [{omitted} items omitted; `{cache_key}`] ...");
                }
                let _ = writeln!(out, "[{idx}] {}", items[idx].to_json_string());
                prev_idx = Some(idx);
            }
        }

        return (out, anomaly_indices.len());
    }

    // Large non-array JSON object: keep error/status/scalar fields, summarize nested containers.
    if let JsonValue::Object(map) = &parsed {
        let mut out = format!(
            "[SmartCrusher JSON Object: {} keys; retrieve full via `{cache_key}`]\n",
            map.len()
        );
        let mut anomalies = 0_usize;
        for (k, v) in map {
            let is_anom = is_anomalous_key(k) || is_anomalous_json(v);
            if is_anom {
                anomalies += 1;
            }
            match v {
                JsonValue::Array(a) if !is_anom && a.len() > 3 => {
                    let _ = writeln!(out, "- {k}: [array len={}]", a.len());
                }
                JsonValue::Object(o) if !is_anom && o.len() > 4 => {
                    let _ = writeln!(out, "- {k}: {{object keys={}}}", o.len());
                }
                _ => {
                    let _ = writeln!(out, "- {k}: {}", compact_json_cell(v));
                }
            }
        }
        return (out, anomalies);
    }

    (raw.to_string(), 0)
}

/// Specialized Log / Test-Output `SmartCrusher`: deduplicates repeated lines and retains
/// 100% of error/warning/panic/failure lines + surrounding context window.
fn crush_log(raw: &str, cache_key: &str, cfg: &CompressConfig) -> (String, usize) {
    let raw_lines: Vec<&str> = raw.lines().collect();
    let total = raw_lines.len();
    let focus_terms = query_terms(cfg.query_focus.as_deref());

    // Pass 1: run-length dedup consecutive identical lines (normalized ignoring leading timestamps).
    let mut deduped: Vec<(usize, String, usize)> = Vec::new();
    for (idx, &line) in raw_lines.iter().enumerate() {
        let norm = normalize_log_line(line);
        if let Some(last) = deduped.last_mut()
            && normalize_log_line(&last.1) == norm
            && !norm.is_empty()
        {
            last.2 += 1;
        } else {
            deduped.push((idx + 1, line.to_string(), 1));
        }
    }

    let mut keep: BTreeSet<usize> = BTreeSet::new();
    let mut anomalies = 0_usize;
    let m = deduped.len();

    for i in 0..cfg.keep_head.min(m) {
        keep.insert(i);
    }
    for i in m.saturating_sub(cfg.keep_tail)..m {
        keep.insert(i);
    }

    // Pass 2: Drain-style masked log-template frequency table for statistical surprise detection
    // (preserves rare / non-English / novel crash lines even without English `"error"` tokens!).
    let mut template_freq: BTreeMap<String, usize> = BTreeMap::new();
    let mut max_template_freq = 0_usize;
    for (_, line, count) in &deduped {
        let tmpl = mask_log_template(line);
        if !tmpl.is_empty() {
            let entry = template_freq.entry(tmpl).or_insert(0);
            *entry += *count;
            max_template_freq = max_template_freq.max(*entry);
        }
    }
    let use_template_rarity = total >= 8 && max_template_freq >= 3;

    for (i, (_, line, count)) in deduped.iter().enumerate() {
        let tmpl_rare = use_template_rarity && *count == 1 && {
            let tmpl = mask_log_template(line);
            let f = template_freq.get(&tmpl).copied().unwrap_or(0);
            f == 1 && (f as f64 / total as f64) <= 0.08 && !line.trim().is_empty()
        };
        let is_anom = is_anomaly_log_line(line) || tmpl_rare;
        let is_focus = !focus_terms.is_empty() && text_matches_terms(line, &focus_terms);
        if is_anom {
            anomalies += 1;
        }
        if is_anom || is_focus {
            let lo = i.saturating_sub(cfg.context_window_lines);
            let hi = (i + cfg.context_window_lines + 1).min(m);
            for j in lo..hi {
                keep.insert(j);
            }
        }
    }

    let mut out = format!(
        "[SmartCrusher Log: {total} lines -> {} kept ({anomalies} error/warn anomalies); retrieve full via `{cache_key}`]\n",
        keep.len()
    );
    let mut prev: Option<usize> = None;
    for &i in &keep {
        if let Some(p) = prev
            && i > p + 1
        {
            let omitted: usize = deduped[p + 1..i].iter().map(|(_, _, c)| *c).sum();
            let _ = writeln!(
                out,
                "... [{omitted} boilerplate lines omitted; `{cache_key}`] ..."
            );
        }
        let (line_no, ref line, count) = deduped[i];
        if count > 1 {
            let _ = writeln!(out, "L{line_no}: {line} [x{count} repeated]");
        } else {
            let _ = writeln!(out, "L{line_no}: {line}");
        }
        prev = Some(i);
    }

    (out, anomalies)
}

/// Unified Diff `SmartCrusher`: keeps file headers, hunk coordinates, and changed (`+`/`-`)
/// lines while collapsing unchanged boilerplate context with exact line ranges + `cache_key`.
fn crush_diff(raw: &str, cache_key: &str, cfg: &CompressConfig) -> (String, usize) {
    let lines: Vec<&str> = raw.lines().collect();
    let focus_terms = query_terms(cfg.query_focus.as_deref());
    let mut out = format!(
        "[SmartCrusher Diff: {} lines; retrieve full via `{cache_key}`]\n",
        lines.len()
    );
    let mut anomalies = 0_usize;
    let mut budget_used = 24_usize;
    let mut omitted_ctx = 0_usize;

    for &line in &lines {
        let is_header = line.starts_with("diff --git ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
            || line.starts_with("@@ ");
        let is_change = (line.starts_with('+') && !line.starts_with("+++"))
            || (line.starts_with('-') && !line.starts_with("---"));
        let is_anom = is_anomaly_log_line(line);
        if is_anom {
            anomalies += 1;
        }
        let is_focus = !focus_terms.is_empty() && text_matches_terms(line, &focus_terms);
        let cost = estimate_tokens(line);

        if is_header
            || is_anom
            || is_focus
            || (is_change && budget_used + cost <= cfg.target_max_tokens.saturating_mul(2))
        {
            if omitted_ctx > 0 {
                let _ = writeln!(
                    out,
                    "  ... [{omitted_ctx} unchanged context lines omitted; `{cache_key}`]"
                );
                omitted_ctx = 0;
            }
            let _ = writeln!(out, "{line}");
            budget_used += cost;
        } else {
            omitted_ctx += 1;
        }
    }
    if omitted_ctx > 0 {
        let _ = writeln!(
            out,
            "  ... [{omitted_ctx} unchanged context lines omitted; `{cache_key}`]"
        );
    }
    (out, anomalies)
}

/// CST-Aware Source-Code Skeleton `SmartCrusher`: combines pure-`std` `ast-grep` CST
/// (`FunctionDecl`/`TypeDecl` spans) with imports, docs, and anomaly/focus lines while
/// collapsing long implementation bodies with exact line markers.
fn crush_code(raw: &str, cache_key: &str, cfg: &CompressConfig) -> (String, usize) {
    let lines: Vec<&str> = raw.lines().collect();
    let focus_terms = query_terms(cfg.query_focus.as_deref());
    let is_py = raw.lines().any(|l| l.trim_start().starts_with("def "));
    let cst = CstTree::parse(raw, is_py);
    let mut cst_decl_lines: BTreeSet<usize> = BTreeSet::new();
    for node in &cst.nodes {
        if matches!(node.kind, CstKind::FunctionDecl | CstKind::TypeDecl) {
            cst_decl_lines.insert(node.line.saturating_sub(1));
        }
    }
    let mut out = format!(
        "[SmartCrusher CST Code Skeleton: {} lines, {} decls; retrieve full via `{cache_key}`]\n",
        lines.len(),
        cst.nodes
            .iter()
            .filter(|n| matches!(n.kind, CstKind::FunctionDecl | CstKind::TypeDecl))
            .count()
    );
    let mut anomalies = 0_usize;
    let mut omitted_start: Option<usize> = None;

    for (idx, &line) in lines.iter().enumerate() {
        let t = line.trim();
        let keep = idx < cfg.keep_head
            || idx >= lines.len().saturating_sub(cfg.keep_tail)
            || cst_decl_lines.contains(&idx)
            || t.starts_with("//!")
            || t.starts_with("///")
            || t.starts_with("use ")
            || t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("pub ")
            || t.starts_with("fn ")
            || t.starts_with("struct ")
            || t.starts_with("enum ")
            || t.starts_with("trait ")
            || t.starts_with("impl ")
            || t.starts_with("def ")
            || t.starts_with("class ")
            || t.starts_with("export ")
            || t.starts_with("interface ")
            || t.starts_with("func ")
            || t == "}"
            || is_anomaly_log_line(t)
            || (!focus_terms.is_empty() && text_matches_terms(t, &focus_terms));

        if is_anomaly_log_line(t) {
            anomalies += 1;
        }

        if keep {
            if let Some(s) = omitted_start.take() {
                let _ = writeln!(
                    out,
                    "    // ... [lines {}..{} omitted; `{cache_key}`] ...",
                    s + 1,
                    idx
                );
            }
            let _ = writeln!(out, "{line}");
        } else if omitted_start.is_none() {
            omitted_start = Some(idx);
        }
    }
    if let Some(s) = omitted_start {
        let _ = writeln!(
            out,
            "    // ... [lines {}..{} omitted; `{cache_key}`] ...",
            s + 1,
            lines.len()
        );
    }

    (out, anomalies)
}

/// Prose / Markdown `SmartCrusher`: retains headings, anomaly callouts, and top query-scored paragraphs.
fn crush_prose(raw: &str, cache_key: &str, cfg: &CompressConfig) -> (String, usize) {
    let focus_terms = query_terms(cfg.query_focus.as_deref());
    let blocks: Vec<&str> = raw.split("\n\n").filter(|b| !b.trim().is_empty()).collect();
    let mut kept = Vec::new();
    let mut budget_used = 24_usize;
    let mut anomalies = 0_usize;

    for (idx, &blk) in blocks.iter().enumerate() {
        let is_heading = blk.trim_start().starts_with('#');
        let is_anom = is_anomaly_log_line(blk);
        if is_anom {
            anomalies += 1;
        }
        let is_focus = !focus_terms.is_empty() && text_matches_terms(blk, &focus_terms);
        let cost = estimate_tokens(blk);
        if idx == 0
            || is_heading
            || is_anom
            || is_focus
            || budget_used + cost <= cfg.target_max_tokens
        {
            kept.push(blk);
            budget_used += cost;
        }
    }

    let mut out = format!(
        "[SmartCrusher Prose: {} -> {} blocks; retrieve full via `{cache_key}`]\n\n",
        blocks.len(),
        kept.len()
    );
    out.push_str(&kept.join("\n\n"));
    (out, anomalies)
}

fn uniform_object_keys(items: &[JsonValue]) -> Option<Vec<String>> {
    let JsonValue::Object(first) = items.first()? else {
        return None;
    };
    if first.is_empty() || first.len() > 10 {
        return None;
    }
    let keys: Vec<String> = first.keys().cloned().collect();
    let all_objects = items
        .iter()
        .take(32)
        .all(|v| matches!(v, JsonValue::Object(_)));
    if all_objects { Some(keys) } else { None }
}

fn compact_json_cell(val: &JsonValue) -> String {
    let raw = match val {
        JsonValue::String(s) => s.clone(),
        other => other.to_json_string(),
    };
    let clean = raw.replace(['\n', '|'], " ");
    if clean.len() > 64 {
        let cut: String = clean.chars().take(61).collect();
        format!("{cut}...")
    } else {
        clean
    }
}

fn is_anomalous_key(k: &str) -> bool {
    let l = k.to_ascii_lowercase();
    l.contains("error")
        || l.contains("err")
        || l.contains("exception")
        || l.contains("fail")
        || l.contains("panic")
        || l.contains("warning")
}

fn is_anomalous_json(val: &JsonValue) -> bool {
    match val {
        JsonValue::Object(map) => map.iter().any(|(k, v)| {
            let kl = k.to_ascii_lowercase();
            if is_anomalous_key(&kl) {
                return match v {
                    JsonValue::Null | JsonValue::Bool(false) => false,
                    JsonValue::String(s) => !s.trim().is_empty(),
                    JsonValue::Number(n) => *n != 0.0,
                    _ => true,
                };
            }
            if (kl == "ok" || kl == "success" || kl == "passed")
                && matches!(v, JsonValue::Bool(false))
            {
                return true;
            }
            if (kl == "status" || kl == "status_code" || kl == "code")
                && let JsonValue::Number(n) = v
                && *n >= 400.0
            {
                return true;
            }
            if (kl == "level" || kl == "severity" || kl == "status")
                && let JsonValue::String(s) = v
            {
                let sl = s.to_ascii_lowercase();
                if matches!(
                    sl.as_str(),
                    "error" | "fatal" | "critical" | "warn" | "warning" | "failed" | "timeout"
                ) {
                    return true;
                }
            }
            false
        }),
        JsonValue::String(s) => is_anomaly_log_line(s),
        _ => false,
    }
}

/// Statistical JSON array outlier detector (domain- and language-agnostic!):
/// 1. **Numeric Z-Score Outliers (`|z| >= 2.8`):** Flags rows with extreme latency, memory,
///    price, or metric spikes across uniform numeric fields (ignoring monotonic ID columns).
/// 2. **Schema-Entropy Outliers:** Flags rows containing rare extra keys appearing in `< 15%`
///    of records (e.g. a non-English fault field or unexpected diagnostic payload).
fn detect_statistical_json_outliers(items: &[JsonValue]) -> BTreeSet<usize> {
    let mut outliers = BTreeSet::new();
    let n = items.len();
    if n < 6 {
        return outliers;
    }

    let mut num_cols: BTreeMap<&str, Vec<(usize, f64)>> = BTreeMap::new();
    let mut key_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut obj_count = 0_usize;

    for (idx, item) in items.iter().enumerate() {
        if let JsonValue::Object(map) = item {
            obj_count += 1;
            for (k, v) in map {
                *key_counts.entry(k.as_str()).or_insert(0) += 1;
                if let JsonValue::Number(val) = v
                    && val.is_finite()
                {
                    num_cols.entry(k.as_str()).or_default().push((idx, *val));
                }
            }
        }
    }

    if obj_count < 6 {
        return outliers;
    }

    // 1. Numeric Z-Score outlier detection (excluding strictly monotonic sequence columns).
    for (col_name, vals) in num_cols {
        let kl = col_name.to_ascii_lowercase();
        if matches!(
            kl.as_str(),
            "id" | "idx" | "index" | "seq" | "line" | "ts" | "timestamp"
        ) {
            continue;
        }
        if vals.len() < 6 {
            continue;
        }
        let is_monotonic =
            vals.windows(2).all(|w| w[1].1 >= w[0].1) || vals.windows(2).all(|w| w[1].1 <= w[0].1);
        if is_monotonic && (vals.last().map_or(0.0, |v| v.1) - vals[0].1).abs() > 0.0 {
            // Check whether increments are nearly uniform (pure sequence counter).
            let diffs: Vec<f64> = vals.windows(2).map(|w| (w[1].1 - w[0].1).abs()).collect();
            let max_d = diffs.iter().copied().fold(0.0_f64, f64::max);
            let min_d = diffs.iter().copied().fold(f64::INFINITY, f64::min);
            if max_d <= min_d * 1.25 + 1e-6 {
                continue;
            }
        }
        let m = vals.len() as f64;
        let mean = vals.iter().map(|(_, v)| *v).sum::<f64>() / m;
        let var = vals.iter().map(|(_, v)| (*v - mean).powi(2)).sum::<f64>() / m;
        let std = var.sqrt();
        if std <= 1e-6 {
            continue;
        }
        for (idx, v) in vals {
            if ((v - mean).abs() / std) >= 2.8 {
                outliers.insert(idx);
            }
        }
    }

    // 2. Rare extra schema-key outlier detection (`key_freq / obj_count <= 0.12`).
    let rare_keys: BTreeSet<&str> = key_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt <= 2 && (cnt as f64 / obj_count as f64) <= 0.12)
        .map(|(k, _)| k)
        .collect();
    if !rare_keys.is_empty() {
        for (idx, item) in items.iter().enumerate() {
            if let JsonValue::Object(map) = item
                && map.keys().any(|k| rare_keys.contains(k.as_str()))
            {
                outliers.insert(idx);
            }
        }
    }

    outliers
}

/// Drain-style structural log template masker replacing numbers, hex addresses, IPs, and UUIDs
/// with `<*>` so identical structural log events collapse cleanly for rarity/IDF scoring.
fn mask_log_template(line: &str) -> String {
    let norm = normalize_log_line(line);
    let mut parts = Vec::new();
    for raw in norm.split_whitespace() {
        let has_digit = raw.chars().any(|c| c.is_ascii_digit());
        let is_hex = raw.starts_with("0x") || raw.starts_with("0X");
        if is_hex
            || (has_digit
                && raw.chars().all(|c| {
                    c.is_ascii_hexdigit() || matches!(c, '-' | '.' | ':' | ',' | '/' | '[' | ']')
                }))
        {
            parts.push("<*>");
        } else if let Some((lhs, rhs)) = raw.split_once('=')
            && rhs.chars().any(|c| c.is_ascii_digit())
        {
            parts.push(lhs);
            parts.push("=<*>");
        } else {
            parts.push(raw);
        }
    }
    parts.join(" ")
}

fn is_anomaly_log_line(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    low.contains("error")
        || low.contains("failed")
        || low.contains("failure")
        || low.contains("panicked")
        || low.contains("panic:")
        || low.contains("exception")
        || low.contains("traceback")
        || low.contains("fatal")
        || low.contains("timeout")
        || low.contains("warn:")
        || low.contains("[warn]")
        || low.contains("status=500")
        || low.contains("exit code ")
}

fn count_anomaly_lines(raw: &str) -> usize {
    raw.lines().filter(|l| is_anomaly_log_line(l)).count()
}

fn normalize_log_line(line: &str) -> String {
    // Strip leading ISO/bracketed timestamps so repeated log lines collapse cleanly.
    let t = line.trim();
    if t.starts_with('[')
        && let Some(end) = t.find(']')
        && end < 32
    {
        return t[end + 1..].trim().to_string();
    }
    if t.len() > 20 && t.as_bytes()[4] == b'-' && t.as_bytes()[7] == b'-' {
        return t
            .split_once(' ')
            .map_or_else(|| t.to_string(), |(_, r)| r.trim().to_string());
    }
    t.to_string()
}

fn query_terms(q: Option<&str>) -> Vec<String> {
    q.unwrap_or("")
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| t.len() >= 3)
        .map(str::to_ascii_lowercase)
        .collect()
}

fn text_matches_terms(text: &str, terms: &[String]) -> bool {
    let low = text.to_ascii_lowercase();
    terms.iter().any(|t| low.contains(t))
}

fn json_matches_terms(val: &JsonValue, terms: &[String]) -> bool {
    text_matches_terms(&val.to_json_string(), terms)
}

/// Configuration for `headroom`-inspired Tool-Schema `CacheAligner` and Live-Zone-Only
/// conversation/tool-message compression (`align_and_compress_llm_request`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignContextConfig {
    /// Number of trailing messages in the "live zone" eligible for tool-output compression;
    /// all earlier prefix messages stay 100% byte-identical to protect provider KV caches (default `4`).
    pub live_zone_tail_messages: usize,
    /// Normalize volatile ISO timestamps & UUIDs inside system/prefix prompts (default `true`).
    pub stabilize_system_prefix: bool,
    /// Sort `tools[]` alphabetically by canonical tool name and canonicalize JSON keys via RFC 8785 JCS (default `true`).
    pub sort_tools_canonical: bool,
    /// Underlying `SmartCrusher` settings applied to bulky live-zone tool outputs.
    pub compress_cfg: CompressConfig,
}

impl Default for AlignContextConfig {
    fn default() -> Self {
        Self {
            live_zone_tail_messages: 4,
            stabilize_system_prefix: true,
            sort_tools_canonical: true,
            compress_cfg: CompressConfig::default(),
        }
    }
}

/// Auditable result of [`align_and_compress_llm_request`].
#[derive(Debug, Clone)]
pub struct AlignedRequestReport {
    /// Aligned & live-zone-compressed request JSON.
    pub aligned_json: JsonValue,
    /// Deterministic RFC 8785 JCS canonical JSON string ready to forward upstream.
    pub canonical_body: String,
    /// Estimated token count before alignment/compression.
    pub raw_tokens: usize,
    /// Estimated token count after alignment/compression.
    pub aligned_tokens: usize,
    /// Tokens saved in the live zone.
    pub tokens_saved: usize,
    /// Number of tool definitions deterministically sorted.
    pub tools_sorted: usize,
    /// Number of volatile timestamps/UUIDs stabilized in the system prefix.
    pub volatile_tokens_stabilized: usize,
    /// Leading prefix messages left 100% byte-identical for KV-cache prefix stability.
    pub prefix_messages_untouched: usize,
    /// Trailing live-zone messages compressed via `SmartCrusher` + `CCR`.
    pub live_zone_messages_compressed: usize,
    /// Reversible `ccr_<hex>` keys created for any compressed tool outputs.
    pub ccr_keys: Vec<String>,
}

/// Applies `headroom`-style Tool-Schema `CacheAligner` + System-Prefix Volatility Stabilization +
/// Live-Zone-Only Tool-Result Compression to an `OpenAI` or Anthropic JSON chat-completion payload.
///
/// Crucially, messages strictly before the trailing `live_zone_tail_messages` window are NEVER
/// mutated, preserving byte-exact provider KV-cache prefixes across multi-turn agent loops!
pub fn align_and_compress_llm_request(
    req_json: &JsonValue,
    ccr: &mut CcrCache,
    cfg: &AlignContextConfig,
) -> AlignedRequestReport {
    let raw_str = req_json.to_json_string();
    let raw_tokens = estimate_tokens(&raw_str);

    let JsonValue::Object(mut root) = req_json.clone() else {
        let canonical_body = jcs_canonicalize(req_json);
        return AlignedRequestReport {
            aligned_json: req_json.clone(),
            canonical_body,
            raw_tokens,
            aligned_tokens: raw_tokens,
            tokens_saved: 0,
            tools_sorted: 0,
            volatile_tokens_stabilized: 0,
            prefix_messages_untouched: 0,
            live_zone_messages_compressed: 0,
            ccr_keys: Vec::new(),
        };
    };

    let mut tools_sorted = 0_usize;
    let mut volatile_tokens_stabilized = 0_usize;
    let mut prefix_messages_untouched = 0_usize;
    let mut live_zone_messages_compressed = 0_usize;
    let mut ccr_keys = Vec::new();

    // 1. Deterministic Tool-Schema Canonicalization (supports Anthropic & OpenAI tool shapes).
    if cfg.sort_tools_canonical
        && let Some(JsonValue::Array(tools)) = root.get_mut("tools")
        && tools.len() > 1
    {
        tools.sort_by_key(tool_sort_name);
        tools_sorted = tools.len();
    }

    // 2. Stabilize volatile timestamps/UUIDs inside top-level Anthropic `system` string/blocks.
    if cfg.stabilize_system_prefix
        && let Some(sys_val) = root.get_mut("system")
    {
        volatile_tokens_stabilized += stabilize_json_strings(sys_val);
    }

    // 3. Process `messages[]`: protect cached prefix, compress ONLY trailing live-zone tool outputs!
    if let Some(JsonValue::Array(msgs)) = root.get_mut("messages") {
        let total = msgs.len();
        let live_start = total.saturating_sub(cfg.live_zone_tail_messages.max(1));

        for (idx, msg) in msgs.iter_mut().enumerate() {
            let role = msg
                .field("role")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();

            // Stabilize system prompt volatility in OpenAI format (`role == "system"`).
            if role == "system" && cfg.stabilize_system_prefix {
                if let JsonValue::Object(map) = msg
                    && let Some(content) = map.get_mut("content")
                {
                    volatile_tokens_stabilized += stabilize_json_strings(content);
                }
                prefix_messages_untouched += 1;
                continue;
            }

            // Strictly preserve cached conversation prefix turns byte-identically!
            if idx < live_start {
                prefix_messages_untouched += 1;
                continue;
            }

            // Live zone: compress bulky tool results (`role == "tool"` or Anthropic `tool_result` blocks).
            let mut compressed_here = false;
            if let JsonValue::Object(map) = msg
                && let Some(content) = map.get_mut("content")
            {
                match content {
                    JsonValue::String(s)
                        if (role == "tool" || role == "function")
                            && estimate_tokens(s) > cfg.compress_cfg.target_max_tokens =>
                    {
                        let out = ccr.compress(s, &cfg.compress_cfg);
                        if out.savings_ratio > 0.05 {
                            *s = out.text;
                            ccr_keys.push(out.cache_key);
                            compressed_here = true;
                        }
                    }
                    JsonValue::Array(blocks) => {
                        for blk in blocks.iter_mut() {
                            if let JsonValue::Object(bmap) = blk
                                && bmap.get("type").and_then(JsonValue::as_str)
                                    == Some("tool_result")
                                && let Some(JsonValue::String(s)) = bmap.get_mut("content")
                                && estimate_tokens(s) > cfg.compress_cfg.target_max_tokens
                            {
                                let out = ccr.compress(s, &cfg.compress_cfg);
                                if out.savings_ratio > 0.05 {
                                    *s = out.text;
                                    ccr_keys.push(out.cache_key);
                                    compressed_here = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if compressed_here {
                live_zone_messages_compressed += 1;
            }
        }
    }

    let aligned_json = JsonValue::Object(root);
    let canonical_body = jcs_canonicalize(&aligned_json);
    let aligned_tokens = estimate_tokens(&canonical_body);
    let tokens_saved = raw_tokens.saturating_sub(aligned_tokens);

    AlignedRequestReport {
        aligned_json,
        canonical_body,
        raw_tokens,
        aligned_tokens,
        tokens_saved,
        tools_sorted,
        volatile_tokens_stabilized,
        prefix_messages_untouched,
        live_zone_messages_compressed,
        ccr_keys,
    }
}

fn tool_sort_name(v: &JsonValue) -> String {
    if let Some(name) = v.field("name").and_then(JsonValue::as_str) {
        return name.to_string();
    }
    if let Some(name) = v
        .field("function")
        .and_then(|f| f.field("name"))
        .and_then(JsonValue::as_str)
    {
        return name.to_string();
    }
    String::new()
}

fn stabilize_json_strings(val: &mut JsonValue) -> usize {
    match val {
        JsonValue::String(s) => {
            let (clean, count) = stabilize_volatile_tokens(s);
            if count > 0 {
                *s = clean;
            }
            count
        }
        JsonValue::Array(arr) => arr.iter_mut().map(stabilize_json_strings).sum(),
        JsonValue::Object(map) => map.values_mut().map(stabilize_json_strings).sum(),
        _ => 0,
    }
}

/// Replaces volatile ISO-8601 timestamps (`YYYY-MM-DDTHH:MM:SS...`) and UUIDs (`8-4-4-4-12` hex)
/// inside static system prompts with canonical `<TS>` / `<UUID>` markers to prevent KV-cache churn.
#[must_use]
pub fn stabilize_volatile_tokens(raw: &str) -> (String, usize) {
    let mut out = String::with_capacity(raw.len());
    let mut replaced = 0_usize;
    let bytes = raw.as_bytes();
    let mut i = 0_usize;

    while i < bytes.len() {
        // Check ISO-8601 timestamp: `YYYY-MM-DDTHH:MM:SS` (+ optional fractional/Z/offset).
        if i + 19 <= bytes.len()
            && bytes[i..i + 4].iter().all(u8::is_ascii_digit)
            && bytes[i + 4] == b'-'
            && bytes[i + 5..i + 7].iter().all(u8::is_ascii_digit)
            && bytes[i + 7] == b'-'
            && bytes[i + 8..i + 10].iter().all(u8::is_ascii_digit)
            && matches!(bytes[i + 10], b'T' | b' ')
            && bytes[i + 11..i + 13].iter().all(u8::is_ascii_digit)
            && bytes[i + 13] == b':'
            && bytes[i + 14..i + 16].iter().all(u8::is_ascii_digit)
            && bytes[i + 16] == b':'
            && bytes[i + 17..i + 19].iter().all(u8::is_ascii_digit)
        {
            let mut end = i + 19;
            while end < bytes.len()
                && (bytes[end].is_ascii_digit()
                    || matches!(bytes[end], b'.' | b'Z' | b'+' | b'-' | b':'))
            {
                end += 1;
            }
            out.push_str("<TS>");
            replaced += 1;
            i = end;
            continue;
        }
        // Check UUID: `8-4-4-4-12` hex digits.
        if i + 36 <= bytes.len()
            && bytes[i + 8] == b'-'
            && bytes[i + 13] == b'-'
            && bytes[i + 18] == b'-'
            && bytes[i + 23] == b'-'
            && bytes[i..i + 8].iter().all(u8::is_ascii_hexdigit)
            && bytes[i + 9..i + 13].iter().all(u8::is_ascii_hexdigit)
            && bytes[i + 14..i + 18].iter().all(u8::is_ascii_hexdigit)
            && bytes[i + 19..i + 23].iter().all(u8::is_ascii_hexdigit)
            && bytes[i + 24..i + 36].iter().all(u8::is_ascii_hexdigit)
        {
            out.push_str("<UUID>");
            replaced += 1;
            i += 36;
            continue;
        }
        let ch = raw[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, replaced)
}

fn sanitize_cache_key(key: &str) -> Option<String> {
    if key.starts_with("ccr_") && key.len() == 20 && key[4..].chars().all(|c| c.is_ascii_hexdigit())
    {
        Some(key.to_string())
    } else {
        None
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_crusher_compresses_json_array_preserving_buried_anomaly_and_exact_ccr() {
        let mut rows = Vec::new();
        for i in 0..80 {
            if i == 57 {
                rows.push(format!(
                    r#"{{"id":{i},"service":"billing","status":503,"level":"error","msg":"deadlock timeout"}}"#
                ));
            } else {
                rows.push(format!(
                    r#"{{"id":{i},"service":"billing","status":200,"level":"info","msg":"request ok"}}"#
                ));
            }
        }
        let raw = format!("[{}]", rows.join(","));
        let mut ccr = CcrCache::new();
        let out = ccr.compress(&raw, &CompressConfig::default());
        assert_eq!(out.content_type, ContentType::Json);
        assert!(out.savings_ratio > 0.70, "savings={:.2}", out.savings_ratio);
        assert_eq!(out.anomalies_preserved, 1);
        assert!(out.text.contains("deadlock timeout"));
        assert!(out.text.contains(&out.cache_key));

        // Reversible byte-exact round-trip recovery!
        let restored = ccr
            .retrieve(&out.cache_key, None, None, None)
            .expect("ccr hit");
        assert_eq!(restored, raw);
    }

    #[test]
    fn smart_crusher_dedups_logs_and_keeps_panic() {
        let mut lines = Vec::new();
        for i in 0..100 {
            if i == 73 {
                lines.push(
                    "[2026-12-19T10:00:73Z] ERROR database connection panicked on shard 4"
                        .to_string(),
                );
            } else {
                lines.push(format!("[2026-12-19T10:00:{i:02}Z] INFO heartbeat ok"));
            }
        }
        let raw = lines.join("\n");
        let mut ccr = CcrCache::new();
        let out = ccr.compress(&raw, &CompressConfig::default());
        assert_eq!(out.content_type, ContentType::Log);
        assert!(out.savings_ratio > 0.75);
        assert!(out.text.contains("panicked on shard 4"));
        assert!(out.text.contains("repeated"));
    }

    #[test]
    fn diff_compressor_and_live_zone_cache_aligner_preserve_prefix_and_sort_tools() {
        use std::fmt::Write as _;

        let mut diff = String::from(
            "diff --git a/src/auth.rs b/src/auth.rs\n--- a/src/auth.rs\n+++ b/src/auth.rs\n@@ -1,60 +1,62 @@\n",
        );
        for i in 0..80 {
            let _ = writeln!(diff, " unchanged context line number {i} with padding text");
        }
        diff.push_str("-    let ok = true;\n+    let ok = verify_sig(tok); // ERROR guard\n");
        let mut ccr = CcrCache::new();
        let dout = ccr.compress(
            &diff,
            &CompressConfig {
                target_max_tokens: 80,
                ..CompressConfig::default()
            },
        );
        assert_eq!(dout.content_type, ContentType::Diff);
        assert!(dout.savings_ratio > 0.55);
        assert!(dout.text.contains("verify_sig(tok)"));

        // Live-Zone-Only + Tool-Schema CacheAligner across 2 requests with different timestamps/tool orders!
        let mut big_log = String::new();
        for i in 0..90 {
            let _ = writeln!(
                big_log,
                "[2026-12-21T10:00:{i:02}Z] INFO healthy worker tick {i}"
            );
        }
        big_log.push_str("[2026-12-21T10:01:30Z] ERROR shard 7 deadlock\n");

        let req_a = JsonValue::object(vec![
            (
                "system",
                JsonValue::String(
                    "Clock 2026-12-21T10:00:01Z req 12345678-1234-1234-1234-123456789abc"
                        .to_string(),
                ),
            ),
            (
                "tools",
                JsonValue::Array(vec![
                    JsonValue::object(vec![("name", JsonValue::String("z_tool".to_string()))]),
                    JsonValue::object(vec![("name", JsonValue::String("a_tool".to_string()))]),
                ]),
            ),
            (
                "messages",
                JsonValue::Array(vec![
                    JsonValue::object(vec![
                        ("role", JsonValue::String("user".to_string())),
                        ("content", JsonValue::String("old turn 1".to_string())),
                    ]),
                    JsonValue::object(vec![
                        ("role", JsonValue::String("tool".to_string())),
                        (
                            "content",
                            JsonValue::String(
                                "old cached tool output must stay untouched".to_string(),
                            ),
                        ),
                    ]),
                    JsonValue::object(vec![
                        ("role", JsonValue::String("assistant".to_string())),
                        ("content", JsonValue::String("ack".to_string())),
                    ]),
                    JsonValue::object(vec![
                        ("role", JsonValue::String("user".to_string())),
                        ("content", JsonValue::String("check logs".to_string())),
                    ]),
                    JsonValue::object(vec![
                        ("role", JsonValue::String("tool".to_string())),
                        ("content", JsonValue::String(big_log.clone())),
                    ]),
                ]),
            ),
        ]);
        let req_b = JsonValue::object(vec![
            (
                "system",
                JsonValue::String(
                    "Clock 2026-12-21T19:45:59Z req aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
                        .to_string(),
                ),
            ),
            (
                "tools",
                JsonValue::Array(vec![
                    JsonValue::object(vec![("name", JsonValue::String("a_tool".to_string()))]),
                    JsonValue::object(vec![("name", JsonValue::String("z_tool".to_string()))]),
                ]),
            ),
            ("messages", req_a.field("messages").cloned().expect("msgs")),
        ]);

        let cfg = AlignContextConfig {
            live_zone_tail_messages: 2,
            ..AlignContextConfig::default()
        };
        let ra = align_and_compress_llm_request(&req_a, &mut ccr, &cfg);
        let rb = align_and_compress_llm_request(&req_b, &mut ccr, &cfg);
        assert_eq!(ra.canonical_body, rb.canonical_body);
        assert_eq!(ra.tools_sorted, 2);
        assert_eq!(ra.volatile_tokens_stabilized, 2);
        assert_eq!(ra.prefix_messages_untouched, 3);
        assert_eq!(ra.live_zone_messages_compressed, 1);
        assert!(
            ra.canonical_body
                .contains("old cached tool output must stay untouched")
        );
        assert!(ra.canonical_body.contains("shard 7 deadlock"));
        assert!(ra.tokens_saved > 100);
    }
}
