//! Hash-Pinned, Self-Invalidating **Navigational Codebase Charts** (`CyrusNuevoDia/capn-hook`-inspired,
//! 100% pure-`std` safe Rust, 0 external crates).
//!
//! When an AI coding agent spends tens of thousands of tokens discovering *"where are payment
//! webhooks verified and routed?"*, [`ChartRegistry::chart_discovery`] pins the answer and file locations to the
//! exact **FIPS 180-4 SHA-256 content hashes** of every backing file (stored relative to the repo
//! root so charts work seamlessly across **Git worktrees**!) plus optional **`ast-grep` CST
//! symbol-body hashes**.
//!
//! On subsequent sessions (`ask_charts`), each candidate chart's backing files are verified in
//! microseconds:
//! - **All backing hashes match (`Fresh`)**: instant verified recall (~77% exploration token savings).
//! - **Any backing file changed or deleted (`StaleChanged`/`StaleMissing`)**: automatically hidden
//!   so agents never trust stale navigation memory.
//! - **File reverted or queried from a matching worktree**: automatically restored with zero
//!   re-charting!

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::ingest::ast_grep::{CstKind, CstTree};
use crate::io::crypto_log::sha256_hex;
use crate::io::json::JsonValue;
use crate::model::{NodeId, Timestamp};
use crate::retrieval::tokenizer::{char_trigram_weights, sparse_cosine, tokenize};

/// Pinned cryptographic fingerprint for one backing source file of a [`NavChart`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackingFileHash {
    /// Repository-root-relative normalized forward-slash path (Git worktree portable).
    pub rel_path: String,
    /// Full lowercase FIPS 180-4 SHA-256 hex digest of the file bytes at chart time.
    pub sha256_hex: String,
    /// Optional symbol-level SHA-256 hashes `(symbol_name, body_sha256_hex)` extracted via `ast-grep` CST.
    pub symbol_anchors: Vec<(String, String)>,
}

/// Live integrity verification verdict for a [`NavChart`] against a workspace/worktree root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChartIntegrity {
    /// Every backing file matches its exact pinned SHA-256 hash.
    Fresh,
    /// File bytes changed elsewhere, but every pinned symbol body's SHA-256 hash is still intact.
    SymbolIntactFileDrifted(Vec<String>),
    /// One or more backing files changed in a way that invalidates the chart.
    StaleChanged(Vec<String>),
    /// One or more backing files no longer exist in this worktree.
    StaleMissing(Vec<String>),
}

impl ChartIntegrity {
    /// Returns `true` when every backing file hash matches byte-for-byte.
    #[must_use]
    pub const fn is_strictly_fresh(&self) -> bool {
        matches!(self, Self::Fresh)
    }

    /// Returns `true` when valid under strict or symbol-anchored policy.
    #[must_use]
    pub const fn is_usable(&self, allow_symbol_intact: bool) -> bool {
        matches!(self, Self::Fresh)
            || (allow_symbol_intact && matches!(self, Self::SymbolIntactFileDrifted(_)))
    }

    /// Canonical lowercase status label.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::SymbolIntactFileDrifted(_) => "symbol_intact",
            Self::StaleChanged(_) => "stale_changed",
            Self::StaleMissing(_) => "stale_missing",
        }
    }
}

/// Persistent navigational discovery binding a natural-language question to hash-pinned backing files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavChart {
    /// Deterministic chart identifier (`chart_<16-hex>`).
    pub id: String,
    /// Navigational question or architectural topic (e.g. `"where are payment webhooks verified?"`).
    pub question: String,
    /// Concise line numbers, entry points, and architectural constraints discovered by the agent.
    pub details: String,
    /// Optional domain tags.
    pub tags: Vec<String>,
    /// All backing source files + SHA-256 digests validating this chart.
    pub backing_files: Vec<BackingFileHash>,
    /// Optional hypergraph node IDs linked to this chart.
    pub linked_nodes: Vec<NodeId>,
    /// Creation/update timestamp.
    pub created_at: Timestamp,
    /// Cumulative verified cache hits served by this chart.
    pub hits: u64,
}

impl NavChart {
    /// Renders one JSONL-compatible [`JsonValue`] record for `chart-ask` CLI/MCP consumers.
    #[must_use]
    pub fn to_hit_json(
        &self,
        workspace_root: &Path,
        score: f64,
        integrity: &ChartIntegrity,
    ) -> JsonValue {
        let abs_files: Vec<JsonValue> = self
            .backing_files
            .iter()
            .map(|bf| {
                let p = workspace_root.join(&bf.rel_path);
                JsonValue::String(p.to_string_lossy().to_string())
            })
            .collect();
        let rel_files: Vec<JsonValue> = self
            .backing_files
            .iter()
            .map(|bf| JsonValue::String(bf.rel_path.clone()))
            .collect();
        JsonValue::object(vec![
            ("id", JsonValue::String(self.id.clone())),
            ("question", JsonValue::String(self.question.clone())),
            ("details", JsonValue::String(self.details.clone())),
            ("score", JsonValue::Number(score)),
            (
                "integrity",
                JsonValue::String(integrity.as_str().to_string()),
            ),
            ("files", JsonValue::Array(rel_files)),
            ("abs_files", JsonValue::Array(abs_files)),
            ("hits", JsonValue::Number(self.hits as f64)),
        ])
    }
}

/// Ranked verified chart hit returned by [`ChartRegistry::ask`].
#[derive(Debug, Clone)]
pub struct ChartHit {
    /// Matched navigational chart.
    pub chart: NavChart,
    /// Relevance score in `[0.0, 1.0]`.
    pub score: f64,
    /// Verified live integrity status.
    pub integrity: ChartIntegrity,
}

/// Outcome of querying navigational charts against a live workspace/worktree.
#[derive(Debug, Clone, Default)]
pub struct ChartAskResult {
    /// Verified fresh hits sorted descending by relevance score.
    pub hits: Vec<ChartHit>,
    /// Candidate charts matched lexically but auto-hidden because backing files changed or vanished.
    pub stale_hidden: usize,
    /// JSONL payload (one compact JSON object per line, matching `capn ask` ergonomics).
    pub jsonl: String,
    /// Human/agent Markdown summary.
    pub rendered: String,
}

/// Persisted registry of hash-pinned [`NavChart`]s stored inside [`HypergraphStore`].
#[derive(Debug, Clone, Default)]
pub struct ChartRegistry {
    /// Deterministic map `chart_id -> NavChart`.
    pub charts: BTreeMap<String, NavChart>,
}

impl ChartRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored navigational charts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.charts.len()
    }

    /// Returns `true` when no navigational charts are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.charts.is_empty()
    }

    /// Records a new (or refreshes an existing) hash-pinned navigational chart for `question`.
    #[allow(clippy::too_many_arguments)]
    pub fn chart_discovery(
        &mut self,
        workspace_root: &Path,
        question: &str,
        files: &[String],
        details: &str,
        symbols: &[String],
        tags: Vec<String>,
        linked_nodes: Vec<NodeId>,
        now: Timestamp,
    ) -> Result<NavChart> {
        let q_clean = question.trim();
        if q_clean.is_empty() {
            return Err(WikiError::InvalidInput(
                "chart question cannot be empty".to_string(),
            ));
        }
        if files.is_empty() {
            return Err(WikiError::InvalidInput(
                "chart requires at least one backing file".to_string(),
            ));
        }

        let mut backing_files = Vec::with_capacity(files.len());
        let mut seen_paths = BTreeSet::new();
        for raw_file in files {
            let (rel_path, abs_path) = normalize_backing_path(workspace_root, raw_file)?;
            if !seen_paths.insert(rel_path.clone()) {
                continue;
            }
            let bytes = fs::read(&abs_path).map_err(|e| {
                WikiError::InvalidInput(format!(
                    "cannot read backing file `{}` ({}): {e}",
                    rel_path,
                    abs_path.display()
                ))
            })?;
            let digest = sha256_hex(&bytes);
            let symbol_anchors = if symbols.is_empty() {
                Vec::new()
            } else {
                let text = String::from_utf8_lossy(&bytes);
                extract_symbol_hashes(&text, symbols)
            };
            backing_files.push(BackingFileHash {
                rel_path,
                sha256_hex: digest,
                symbol_anchors,
            });
        }
        backing_files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

        let id = chart_id_for(q_clean, &backing_files);
        let prev_hits = self.charts.get(&id).map_or(0, |c| c.hits);
        let chart = NavChart {
            id: id.clone(),
            question: q_clean.to_string(),
            details: details.trim().to_string(),
            tags: tags
                .into_iter()
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect(),
            backing_files,
            linked_nodes,
            created_at: now,
            hits: prev_hits,
        };
        self.charts.insert(id, chart.clone());
        Ok(chart)
    }

    /// Queries stored charts against `workspace_root`, verifying every backing file's live SHA-256
    /// before surfacing any hit. Automatically hides stale charts and restores previously invalidated
    /// charts whenever the worktree returns to matching file hashes!
    pub fn ask(
        &mut self,
        workspace_root: &Path,
        query: &str,
        top_k: usize,
        allow_symbol_intact: bool,
    ) -> ChartAskResult {
        let q_tokens: BTreeSet<String> = tokenize(query).into_iter().collect();
        let q_tris = char_trigram_weights(query);
        if q_tokens.is_empty() && q_tris.is_empty() {
            return ChartAskResult::default();
        }

        let mut scored_ids: Vec<(String, f64, ChartIntegrity)> = Vec::new();
        let mut stale_hidden = 0_usize;

        for (id, chart) in &self.charts {
            let doc_text = format!(
                "{} {} {} {}",
                chart.question,
                chart.details,
                chart.tags.join(" "),
                chart
                    .backing_files
                    .iter()
                    .map(|b| b.rel_path.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            let d_tokens: BTreeSet<String> = tokenize(&doc_text).into_iter().collect();
            let overlap = q_tokens.intersection(&d_tokens).count();
            let token_cov = if q_tokens.is_empty() {
                0.0
            } else {
                overlap as f64 / q_tokens.len() as f64
            };
            let d_tris = char_trigram_weights(&doc_text);
            let tri_sim = sparse_cosine(&q_tris, &d_tris);
            let score = (0.65 * token_cov + 0.35 * tri_sim).clamp(0.0, 1.0);
            if score < 0.25 {
                continue;
            }

            let integrity = verify_chart_integrity(chart, workspace_root);
            if integrity.is_usable(allow_symbol_intact) {
                scored_ids.push((id.clone(), score, integrity));
            } else {
                stale_hidden += 1;
            }
        }

        scored_ids.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored_ids.truncate(top_k.max(1));

        let mut hits = Vec::with_capacity(scored_ids.len());
        let mut jsonl = String::new();
        let mut rendered = String::new();

        for (id, score, integrity) in scored_ids {
            if let Some(chart) = self.charts.get_mut(&id) {
                chart.hits = chart.hits.saturating_add(1);
                let j = chart.to_hit_json(workspace_root, score, &integrity);
                let _ = writeln!(jsonl, "{}", j.to_json_string());
                let files_csv = chart
                    .backing_files
                    .iter()
                    .map(|b| b.rel_path.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let _ = writeln!(
                    rendered,
                    "- `{}` [{}, score={:.2}] **{}** -> `{files_csv}`\n  {}",
                    chart.id,
                    integrity.as_str(),
                    score,
                    chart.question,
                    chart.details
                );
                hits.push(ChartHit {
                    chart: chart.clone(),
                    score,
                    integrity,
                });
            }
        }

        if hits.is_empty() {
            let _ = writeln!(
                rendered,
                "No verified navigational chart hit for `{query}` (stale_hidden={stale_hidden}). Explore the codebase and record findings via `agent-wiki chart`."
            );
        }

        ChartAskResult {
            hits,
            stale_hidden,
            jsonl,
            rendered,
        }
    }

    /// Removes all charts whose backing files are missing or stale against `workspace_root`.
    pub fn prune_stale(&mut self, workspace_root: &Path, allow_symbol_intact: bool) -> usize {
        let stale_ids: Vec<String> = self
            .charts
            .iter()
            .filter(|(_, c)| {
                !verify_chart_integrity(c, workspace_root).is_usable(allow_symbol_intact)
            })
            .map(|(id, _)| id.clone())
            .collect();
        let n = stale_ids.len();
        for id in stale_ids {
            self.charts.remove(&id);
        }
        n
    }

    /// Serializes this registry losslessly to [`JsonValue`] for Schema v10 snapshots.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let arr: Vec<JsonValue> = self
            .charts
            .values()
            .map(|c| {
                let bfiles: Vec<JsonValue> = c
                    .backing_files
                    .iter()
                    .map(|bf| {
                        let syms: Vec<JsonValue> = bf
                            .symbol_anchors
                            .iter()
                            .map(|(name, hash)| {
                                JsonValue::Array(vec![
                                    JsonValue::String(name.clone()),
                                    JsonValue::String(hash.clone()),
                                ])
                            })
                            .collect();
                        JsonValue::object(vec![
                            ("rel_path", JsonValue::String(bf.rel_path.clone())),
                            ("sha256_hex", JsonValue::String(bf.sha256_hex.clone())),
                            ("symbol_anchors", JsonValue::Array(syms)),
                        ])
                    })
                    .collect();
                JsonValue::object(vec![
                    ("id", JsonValue::String(c.id.clone())),
                    ("question", JsonValue::String(c.question.clone())),
                    ("details", JsonValue::String(c.details.clone())),
                    (
                        "tags",
                        JsonValue::Array(c.tags.iter().cloned().map(JsonValue::String).collect()),
                    ),
                    ("backing_files", JsonValue::Array(bfiles)),
                    (
                        "linked_nodes",
                        JsonValue::Array(
                            c.linked_nodes
                                .iter()
                                .map(|id| JsonValue::Number(id.raw() as f64))
                                .collect(),
                        ),
                    ),
                    ("created_at", JsonValue::Number(c.created_at.raw() as f64)),
                    ("hits", JsonValue::Number(c.hits as f64)),
                ])
            })
            .collect();
        JsonValue::Array(arr)
    }

    /// Restores a [`ChartRegistry`] from [`JsonValue`].
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Option<Self> {
        let arr = val.as_array()?;
        let mut reg = Self::new();
        for item in arr {
            let id = item.field("id").and_then(JsonValue::as_str)?.to_string();
            let question = item
                .field("question")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let details = item
                .field("details")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let tags = item
                .field("tags")
                .and_then(JsonValue::as_array)
                .map_or_default(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                });
            let mut backing_files = Vec::new();
            if let Some(bf_arr) = item.field("backing_files").and_then(JsonValue::as_array) {
                for bf in bf_arr {
                    let Some(rp) = bf.field("rel_path").and_then(JsonValue::as_str) else {
                        continue;
                    };
                    let Some(h) = bf.field("sha256_hex").and_then(JsonValue::as_str) else {
                        continue;
                    };
                    let mut syms = Vec::new();
                    if let Some(sarr) = bf.field("symbol_anchors").and_then(JsonValue::as_array) {
                        for s in sarr {
                            if let Some(pair) = s.as_array()
                                && pair.len() == 2
                                && let (Some(sn), Some(sh)) = (pair[0].as_str(), pair[1].as_str())
                            {
                                syms.push((sn.to_string(), sh.to_string()));
                            }
                        }
                    }
                    backing_files.push(BackingFileHash {
                        rel_path: rp.to_string(),
                        sha256_hex: h.to_string(),
                        symbol_anchors: syms,
                    });
                }
            }
            let linked_nodes = item
                .field("linked_nodes")
                .and_then(JsonValue::as_array)
                .map_or_default(|a| a.iter().filter_map(JsonValue::as_u64).map(NodeId).collect());
            let created_at = Timestamp(
                item.field("created_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            );
            let hits = item.field("hits").and_then(JsonValue::as_u64).unwrap_or(0);
            reg.charts.insert(
                id.clone(),
                NavChart {
                    id,
                    question,
                    details,
                    tags,
                    backing_files,
                    linked_nodes,
                    created_at,
                    hits,
                },
            );
        }
        Some(reg)
    }
}

/// Verifies every backing file of `chart` against `workspace_root` using FIPS 180-4 SHA-256
/// (falling back to CST symbol-body SHA-256 verification when `symbol_anchors` were recorded).
#[must_use]
pub fn verify_chart_integrity(chart: &NavChart, workspace_root: &Path) -> ChartIntegrity {
    let mut missing = Vec::new();
    let mut changed = Vec::new();
    let mut drifted_symbol_intact = Vec::new();

    for bf in &chart.backing_files {
        let abs = workspace_root.join(&bf.rel_path);
        let Ok(bytes) = fs::read(&abs) else {
            missing.push(bf.rel_path.clone());
            continue;
        };
        let live_hash = sha256_hex(&bytes);
        if live_hash == bf.sha256_hex {
            continue;
        }
        // File changed — if symbol anchors were pinned, check if ALL anchored symbol bodies are still byte-identical!
        if !bf.symbol_anchors.is_empty() {
            let text = String::from_utf8_lossy(&bytes);
            let wanted: Vec<String> = bf.symbol_anchors.iter().map(|(n, _)| n.clone()).collect();
            let live_syms: BTreeMap<String, String> =
                extract_symbol_hashes(&text, &wanted).into_iter().collect();
            let all_intact = bf
                .symbol_anchors
                .iter()
                .all(|(name, expected)| live_syms.get(name) == Some(expected));
            if all_intact {
                drifted_symbol_intact.push(bf.rel_path.clone());
                continue;
            }
        }
        changed.push(bf.rel_path.clone());
    }

    if !missing.is_empty() {
        ChartIntegrity::StaleMissing(missing)
    } else if !changed.is_empty() {
        ChartIntegrity::StaleChanged(changed)
    } else if !drifted_symbol_intact.is_empty() {
        ChartIntegrity::SymbolIntactFileDrifted(drifted_symbol_intact)
    } else {
        ChartIntegrity::Fresh
    }
}

/// High-level helper storing a hash-pinned [`NavChart`] onto `store` and linking any matching
/// synced code-file nodes in `store` automatically!
#[allow(clippy::too_many_arguments)]
pub fn chart_codebase_discovery(
    store: &mut HypergraphStore,
    workspace_root: &Path,
    question: &str,
    files: &[String],
    details: &str,
    symbols: &[String],
    tags: Vec<String>,
    now: Timestamp,
) -> Result<NavChart> {
    let mut normalized_rels = BTreeSet::new();
    for f in files {
        if let Ok((rel, _)) = normalize_backing_path(workspace_root, f) {
            normalized_rels.insert(rel.to_ascii_lowercase());
        }
    }
    let linked_nodes: Vec<NodeId> = store
        .nodes()
        .filter(|n| {
            n.source_loc.as_deref().is_some_and(|loc| {
                let p = loc
                    .split(':')
                    .next()
                    .unwrap_or(loc)
                    .trim()
                    .replace('\\', "/")
                    .to_ascii_lowercase();
                normalized_rels.iter().any(|r| p.ends_with(r))
            })
        })
        .map(|n| n.id)
        .collect();
    store.charts_mut().chart_discovery(
        workspace_root,
        question,
        files,
        details,
        symbols,
        tags,
        linked_nodes,
        now,
    )
}

fn normalize_backing_path(workspace_root: &Path, raw: &str) -> Result<(String, PathBuf)> {
    let clean = raw.trim();
    if clean.is_empty() {
        return Err(WikiError::InvalidInput(
            "empty backing file path".to_string(),
        ));
    }
    let p = Path::new(clean);
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        workspace_root.join(p)
    };
    let rel = abs
        .strip_prefix(workspace_root)
        .unwrap_or_else(|_| Path::new(clean))
        .to_string_lossy()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string();
    Ok((rel, abs))
}

fn chart_id_for(question: &str, files: &[BackingFileHash]) -> String {
    let mut buf = question.to_ascii_lowercase();
    for bf in files {
        buf.push('|');
        buf.push_str(&bf.rel_path);
    }
    let full_hex = sha256_hex(buf.as_bytes());
    format!("chart_{}", &full_hex[..16])
}

/// Extracts exact SHA-256 digests of named functions/types using our pure-`std` `ast-grep` CST.
fn extract_symbol_hashes(source: &str, wanted_symbols: &[String]) -> Vec<(String, String)> {
    let wanted: BTreeSet<String> = wanted_symbols
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if wanted.is_empty() {
        return Vec::new();
    }
    let is_py = source.lines().any(|l| l.trim_start().starts_with("def "));
    let cst = CstTree::parse(source, is_py);
    let mut found: BTreeMap<String, String> = BTreeMap::new();
    for node in &cst.nodes {
        if !matches!(node.kind, CstKind::FunctionDecl | CstKind::TypeDecl) {
            continue;
        }
        let slice = &source[node.start.min(source.len())..node.end.min(source.len())];
        for sym in &wanted {
            if slice.contains(sym.as_str()) {
                found.insert(sym.clone(), sha256_hex(slice.as_bytes()));
            }
        }
    }
    found.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capn_charts_hit_invalidate_on_edit_restore_on_revert_and_work_across_worktrees() {
        let base =
            std::env::temp_dir().join(format!("agent_wiki_charts_ut_{}", std::process::id()));
        let wt1 = base.join("wt1");
        let wt2 = base.join("wt2");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(wt1.join("src")).expect("wt1");
        fs::create_dir_all(wt2.join("src")).expect("wt2");

        let orig = "pub fn verify_webhook(sig: &str) -> bool {\n    !sig.is_empty()\n}\n\npub fn helper() -> u32 {\n    42\n}\n";
        fs::write(wt1.join("src/webhooks.rs"), orig).expect("write wt1");
        fs::write(wt2.join("src/webhooks.rs"), orig).expect("write wt2");

        let mut reg = ChartRegistry::new();
        let chart = reg
            .chart_discovery(
                &wt1,
                "where are payment webhooks verified?",
                &["src/webhooks.rs".to_string()],
                "verify_webhook checks signature near line 1",
                &["verify_webhook".to_string()],
                vec!["billing".to_string()],
                Vec::new(),
                Timestamp(100),
            )
            .expect("chart");
        assert_eq!(chart.backing_files.len(), 1);
        assert_eq!(chart.backing_files[0].symbol_anchors.len(), 1);

        // 1. Fresh hit on wt1 AND identical second Git worktree wt2!
        let r1 = reg.ask(&wt1, "where are payment webhooks verified", 5, false);
        assert_eq!(r1.hits.len(), 1);
        assert_eq!(r1.hits[0].integrity, ChartIntegrity::Fresh);
        let r_wt2 = reg.ask(&wt2, "payment webhooks verified", 5, false);
        assert_eq!(r_wt2.hits.len(), 1);

        // 2. Edit unrelated helper() -> strict file hash invalidates, symbol-anchored mode still intact!
        let drifted = "pub fn verify_webhook(sig: &str) -> bool {\n    !sig.is_empty()\n}\n\npub fn helper() -> u32 {\n    99\n}\n";
        fs::write(wt1.join("src/webhooks.rs"), drifted).expect("write drifted");
        let r_strict = reg.ask(&wt1, "where are payment webhooks verified", 5, false);
        assert!(r_strict.hits.is_empty());
        assert_eq!(r_strict.stale_hidden, 1);
        let r_sym = reg.ask(&wt1, "where are payment webhooks verified", 5, true);
        assert_eq!(r_sym.hits.len(), 1);
        assert!(matches!(
            r_sym.hits[0].integrity,
            ChartIntegrity::SymbolIntactFileDrifted(_)
        ));

        // 3. Edit anchored verify_webhook -> BOTH strict and symbol-anchored invalidate!
        let broken = "pub fn verify_webhook(sig: &str) -> bool {\n    sig.len() > 10\n}\n";
        fs::write(wt1.join("src/webhooks.rs"), broken).expect("write broken");
        let r_broken = reg.ask(&wt1, "where are payment webhooks verified", 5, true);
        assert!(r_broken.hits.is_empty());

        // 4. Revert file -> chart automatically restores with ZERO re-charting!
        fs::write(wt1.join("src/webhooks.rs"), orig).expect("revert");
        let r_restored = reg.ask(&wt1, "where are payment webhooks verified", 5, false);
        assert_eq!(r_restored.hits.len(), 1);
        assert_eq!(r_restored.hits[0].integrity, ChartIntegrity::Fresh);

        // 5. JSON round-trip!
        let rt = ChartRegistry::from_json(&reg.to_json()).expect("roundtrip");
        assert_eq!(rt.len(), 1);

        let _ = fs::remove_dir_all(&base);
    }
}
