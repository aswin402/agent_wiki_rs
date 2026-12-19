//! Google Cloud **Open Knowledge Format (`OKF` v0.3)** Exporter, Conformance Validator,
//! and Direct Bundle Importer (pure `std` Rust, zero external crates).
//!
//! Interoperates seamlessly with Git-native `OKF` knowledge bundles and Google Cloud Knowledge Catalog:
//! - Minimal YAML frontmatter (`type:` strictly required; `resource:` external URIs like
//!   `bigquery://...`, `postgres://...`, `dashboard://...`; `generated.by` provenance).
//! - Strict forward-compatible extensibility (`extra_frontmatter` custom keys are preserved losslessly).
//! - Hierarchical `index.md` progressive disclosure + standard Markdown `[label](target.md)` graph links.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::graph::HypergraphStore;
use crate::ingest::{SyncManifest, sync_directory};
use crate::model::{EdgeKind, NodeId, NodeKind, NodeStatus, SourceTrust, Timestamp};

/// Summary returned by [`export_okf_bundle`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OkfExportReport {
    /// Total concept `.md` files written across subdirectories.
    pub concept_files_written: usize,
    /// Total hierarchical `index.md` files written (root + subdirectories).
    pub index_files_written: usize,
    /// Number of concept files bound to an external `resource:` URI.
    pub resource_uris_exported: usize,
    /// Number of standard Markdown graph links emitted from hyperedges.
    pub graph_links_emitted: usize,
}

/// Severity of an `OKF` v0.3 conformance validation issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OkfIssueSeverity {
    /// Violates a mandatory `OKF` specification rule (missing `type:`, broken link, bad URI).
    Error,
    /// Recommended best practice warning (orphan file unlinked from `index.md`).
    Warning,
}

impl OkfIssueSeverity {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

/// Single `OKF` conformance finding returned by [`validate_okf_bundle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OkfIssue {
    /// Issue severity.
    pub severity: OkfIssueSeverity,
    /// Bundle-relative file path.
    pub file: String,
    /// Explanation of the conformance issue.
    pub detail: String,
}

/// Conformance audit report returned by [`validate_okf_bundle`].
#[derive(Debug, Clone, Default)]
pub struct OkfValidationReport {
    /// Number of `.md` files inspected in the bundle.
    pub files_checked: usize,
    /// Number of files containing valid `resource:` URIs.
    pub valid_resources: usize,
    /// All conformance issues detected.
    pub issues: Vec<OkfIssue>,
}

impl OkfValidationReport {
    /// Returns `true` when zero `Error`-level issues were found.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        !self
            .issues
            .iter()
            .any(|i| i.severity == OkfIssueSeverity::Error)
    }

    /// Renders a Markdown conformance summary.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let errs = self
            .issues
            .iter()
            .filter(|i| i.severity == OkfIssueSeverity::Error)
            .count();
        let warns = self.issues.len() - errs;
        let mut out = format!(
            "# OKF v0.3 Conformance Report\n\n\
             - **Status:** {} | **Files Checked:** {} | **Valid Resource URIs:** {} | **Errors:** {} | **Warnings:** {}\n",
            if self.is_valid() { "VALID" } else { "INVALID" },
            self.files_checked,
            self.valid_resources,
            errs,
            warns
        );
        if !self.issues.is_empty() {
            out.push_str("\n## Findings\n");
            for iss in &self.issues {
                let _ = writeln!(
                    out,
                    "- **[{}]** `{}` — {}",
                    iss.severity.as_str(),
                    iss.file,
                    iss.detail
                );
            }
        }
        out
    }
}

/// Summary returned by [`import_okf_bundle`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OkfImportReport {
    /// Files synced from the `OKF` bundle directory.
    pub files_imported: usize,
    /// Active nodes carrying an external `resource:` URI.
    pub resources_bound: usize,
    /// Total forward-compatible custom YAML keys preserved across imported nodes.
    pub custom_keys_preserved: usize,
    /// Graph edges wired from Markdown links.
    pub edges_wired: usize,
}

/// Exports `store` as a Git-native, spec-compliant **Open Knowledge Format (`OKF` v0.3)** bundle
/// ready for human review, AI agents, or Google Cloud Knowledge Catalog ingestion.
pub fn export_okf_bundle(
    store: &HypergraphStore,
    out_dir: impl AsRef<Path>,
    bundle_name: &str,
    now: Timestamp,
) -> Result<OkfExportReport> {
    let root = out_dir.as_ref();
    fs::create_dir_all(root)?;

    let mut report = OkfExportReport::default();
    let mut node_rel_paths: BTreeMap<NodeId, String> = BTreeMap::new();
    let mut dir_entries: BTreeMap<&'static str, Vec<(String, String, String)>> = BTreeMap::new();

    // Pass 1: assign deterministic bundle-relative paths to every active exportable node,
    // and map original `source_loc` filenames -> exported OKF paths for clean link rewriting.
    let mut source_to_okf: BTreeMap<String, String> = BTreeMap::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active || node.kind == NodeKind::Episode {
            continue;
        }
        // Skip internal synthetic index files to avoid circular self-exports.
        if node.title.eq_ignore_ascii_case("index")
            || node
                .okf_type
                .as_deref()
                .is_some_and(|t| t.eq_ignore_ascii_case("index"))
        {
            continue;
        }
        let subdir = okf_subdir_for(node.kind);
        let fname = format!("n{}_{}.md", node.id.raw(), slugify(&node.title));
        let rel = format!("{subdir}/{fname}");
        if let Some(ref loc) = node.source_loc {
            let clean = loc
                .split(':')
                .next()
                .unwrap_or(loc)
                .trim()
                .replace('\\', "/")
                .to_ascii_lowercase();
            source_to_okf.insert(clean.clone(), rel.clone());
            if let Some(base) = Path::new(&clean).file_name().and_then(|s| s.to_str()) {
                source_to_okf
                    .entry(base.to_string())
                    .or_insert_with(|| rel.clone());
            }
        }
        node_rel_paths.insert(node.id, rel);
    }

    // Pass 2: emit individual OKF concept Markdown files with lossless YAML frontmatter & graph links.
    for (&nid, rel_path) in &node_rel_paths {
        let Some(node) = store.node(nid) else {
            continue;
        };
        let subdir = okf_subdir_for(node.kind);
        fs::create_dir_all(root.join(subdir))?;

        let okf_type = node
            .okf_type
            .clone()
            .unwrap_or_else(|| default_okf_type(node.kind).to_string());
        let generated_by = trust_to_okf_generator(node.source_trust);

        let mut md = String::from("---\n");
        let _ = writeln!(md, "type: {}", yaml_quote(&okf_type));
        let _ = writeln!(md, "title: {}", yaml_quote(&node.title));
        let _ = writeln!(md, "description: {}", yaml_quote(&node.content.digest));
        if let Some(ref uri) = node.resource_uri {
            let _ = writeln!(md, "resource: {}", yaml_quote(uri));
            report.resource_uris_exported += 1;
        }
        if !node.tags.is_empty() {
            let _ = writeln!(md, "tags: [{}]", node.tags.join(", "));
        }
        if !node.triggers.is_empty() {
            let quoted: Vec<String> = node.triggers.iter().map(|t| yaml_quote(t)).collect();
            let _ = writeln!(md, "triggers: [{}]", quoted.join(", "));
        }
        if !node.workflow_steps.is_empty() {
            let quoted: Vec<String> = node.workflow_steps.iter().map(|s| yaml_quote(s)).collect();
            let _ = writeln!(md, "steps: [{}]", quoted.join(", "));
        }
        let _ = writeln!(
            md,
            "generated:\n  by: {generated_by}\n  at: \"{}\"",
            now.raw()
        );

        // Emit all forward-compatible custom YAML keys verbatim (excluding generated.* already emitted).
        for (k, v) in &node.extra_frontmatter {
            if !k.starts_with("generated.") && !k.eq_ignore_ascii_case("generated_by") {
                let _ = writeln!(md, "{k}: {}", yaml_quote(v));
            }
        }
        md.push_str("---\n\n");
        let rewritten_body = rewrite_okf_body_links(&node.content.full, &source_to_okf);
        let _ = writeln!(md, "# {}\n\n{}\n", node.title, rewritten_body);

        // Emit standard Markdown relative graph links for incident hyperedges!
        let mut rel_links = Vec::new();
        let mut seen_targets = BTreeSet::new();
        for &eid in store.incident_edges(nid) {
            let Some(edge) = store.edge(eid) else {
                continue;
            };
            if edge.kind == EdgeKind::Community {
                continue;
            }
            for p in &edge.participants {
                if p.node != nid
                    && seen_targets.insert(p.node)
                    && let Some(target_rel) = node_rel_paths.get(&p.node)
                    && let Some(target_node) = store.node(p.node)
                {
                    let rel_href = format!("../{target_rel}");
                    rel_links.push((target_node.title.clone(), rel_href, edge.kind.as_str()));
                }
            }
        }
        if !rel_links.is_empty() {
            md.push_str("## Related Knowledge\n\n");
            for (t_title, href, ek) in rel_links {
                let _ = writeln!(md, "- [{t_title}]({href}) (`{ek}`)");
                report.graph_links_emitted += 1;
            }
        }

        fs::write(root.join(rel_path), md)?;
        report.concept_files_written += 1;
        let fname = Path::new(rel_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("item.md")
            .to_string();
        dir_entries.entry(subdir).or_default().push((
            node.title.clone(),
            fname,
            node.content.digest.clone(),
        ));
    }

    // Pass 3: write subdirectory `index.md` files for progressive disclosure!
    let mut sub_index_links = Vec::new();
    for (subdir, mut entries) in dir_entries {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let mut sub_md = format!(
            "---\ntype: Index\ntitle: \"{bundle_name} — {subdir}\"\ndescription: \"OKF progressive-disclosure directory index for {subdir}.\"\n---\n\n\
             # {subdir}\n\n"
        );
        for (title, fname, desc) in &entries {
            let _ = writeln!(sub_md, "- [{title}]({fname}): {desc}");
        }
        fs::write(root.join(subdir).join("index.md"), sub_md)?;
        report.index_files_written += 1;
        sub_index_links.push((subdir, entries.len()));
    }

    // Pass 4: write root `index.md` (`okf_version: "0.3"`) + chronological `log.md`.
    let mut root_md = format!(
        "---\nokf_version: \"0.3\"\ntype: Index\ntitle: {}\ndescription: \"Open Knowledge Format (OKF v0.3) bundle exported by agent_wiki_rs.\"\n---\n\n\
         # {bundle_name}\n\n\
         ## Sections\n\n",
        yaml_quote(bundle_name)
    );
    for (subdir, count) in &sub_index_links {
        let _ = writeln!(root_md, "- [{subdir}]({subdir}/index.md): {count} entries");
    }
    root_md.push_str("\n## Changelog\n\n- [Operation Log](log.md)\n");
    fs::write(root.join("index.md"), root_md)?;
    report.index_files_written += 1;

    fs::write(root.join("log.md"), store.render_log_md())?;

    Ok(report)
}

/// Deterministically validates an `OKF` v0.3 bundle directory for spec conformance:
/// required `type:`, valid `index.md` reachability, non-dangling relative links, and valid `resource:` URIs.
pub fn validate_okf_bundle(bundle_dir: impl AsRef<Path>) -> Result<OkfValidationReport> {
    let root = bundle_dir.as_ref();
    let mut md_files = Vec::new();
    collect_md_files(root, root, &mut md_files)?;
    md_files.sort();

    let mut report = OkfValidationReport {
        files_checked: md_files.len(),
        ..OkfValidationReport::default()
    };

    if !root.join("index.md").exists() {
        report.issues.push(OkfIssue {
            severity: OkfIssueSeverity::Error,
            file: "index.md".to_string(),
            detail: "Missing required root `index.md` progressive-disclosure entry point"
                .to_string(),
        });
    }

    let mut linked_targets: BTreeSet<String> = BTreeSet::new();
    linked_targets.insert("index.md".to_string());
    linked_targets.insert("log.md".to_string());
    linked_targets.insert("README.md".to_string());

    for rel in &md_files {
        let abs = root.join(rel);
        let Ok(raw) = fs::read_to_string(&abs) else {
            continue;
        };
        let is_log = rel.eq_ignore_ascii_case("log.md") || rel.eq_ignore_ascii_case("readme.md");

        // 1. Validate YAML frontmatter & required `type:` key!
        if !is_log {
            let (has_fm, fm) = extract_frontmatter_map(&raw);
            if has_fm {
                let has_type = fm.get("type").is_some_and(|v| !v.trim().is_empty());
                if !has_type {
                    report.issues.push(OkfIssue {
                        severity: OkfIssueSeverity::Error,
                        file: rel.clone(),
                        detail: "Missing mandatory OKF frontmatter key `type:`".to_string(),
                    });
                }
                if let Some(uri) = fm.get("resource") {
                    if is_valid_resource_uri(uri) {
                        report.valid_resources += 1;
                    } else {
                        report.issues.push(OkfIssue {
                            severity: OkfIssueSeverity::Error,
                            file: rel.clone(),
                            detail: format!("Invalid `resource:` URI syntax `{uri}` (expected `<scheme>://<path>`)"),
                        });
                    }
                }
            } else {
                report.issues.push(OkfIssue {
                    severity: OkfIssueSeverity::Error,
                    file: rel.clone(),
                    detail: "Missing YAML frontmatter block (`---`)".to_string(),
                });
            }
        }

        // 2. Validate every relative Markdown link `[label](target.md)` resolves cleanly!
        let parent_dir = Path::new(rel).parent().unwrap_or_else(|| Path::new(""));
        for href in extract_relative_md_links(&raw) {
            let resolved = resolve_relative(parent_dir, &href);
            if root.join(&resolved).exists() {
                linked_targets.insert(resolved);
            } else {
                report.issues.push(OkfIssue {
                    severity: OkfIssueSeverity::Error,
                    file: rel.clone(),
                    detail: format!("Dangling relative link `({href})` -> missing `{resolved}`"),
                });
            }
        }
    }

    // 3. Warn on unlinked orphan concept files not reachable from `index.md` / sibling links.
    for rel in &md_files {
        if !linked_targets.contains(rel) {
            report.issues.push(OkfIssue {
                severity: OkfIssueSeverity::Warning,
                file: rel.clone(),
                detail: "Unreachable orphan file not linked from any `index.md`".to_string(),
            });
        }
    }

    Ok(report)
}

/// Imports an `OKF` v0.3 bundle directory into `store`, preserving `type:`, `resource:` URIs,
/// `generated.by` trust provenance, standard Markdown graph links, and all custom frontmatter keys.
pub fn import_okf_bundle(
    store: &mut HypergraphStore,
    manifest: &mut SyncManifest,
    bundle_dir: impl AsRef<Path>,
    now: Timestamp,
) -> Result<OkfImportReport> {
    let sync = sync_directory(store, manifest, bundle_dir, now)?;
    let mut resources_bound = 0_usize;
    let mut custom_keys_preserved = 0_usize;
    for node in store.nodes() {
        if node.status == NodeStatus::Active {
            if node.resource_uri.is_some() {
                resources_bound += 1;
            }
            custom_keys_preserved += node.extra_frontmatter.len();
        }
    }
    Ok(OkfImportReport {
        files_imported: sync.files_synced,
        resources_bound,
        custom_keys_preserved,
        edges_wired: sync.edges_wired,
    })
}

const fn okf_subdir_for(kind: NodeKind) -> &'static str {
    match kind {
        NodeKind::WikiPage | NodeKind::RawSource => "concepts",
        NodeKind::Entity => "entities",
        NodeKind::Fact => "facts",
        NodeKind::Skill => "skills",
        NodeKind::Workflow => "workflows",
        NodeKind::Episode => "episodes",
    }
}

const fn default_okf_type(kind: NodeKind) -> &'static str {
    match kind {
        NodeKind::WikiPage => "Concept",
        NodeKind::Entity => "Entity",
        NodeKind::Fact => "Fact",
        NodeKind::Skill => "Skill",
        NodeKind::Workflow => "Workflow",
        NodeKind::RawSource => "Source",
        NodeKind::Episode => "Episode",
    }
}

const fn trust_to_okf_generator(trust: SourceTrust) -> &'static str {
    match trust {
        SourceTrust::VerifiedTest => "verified:test",
        SourceTrust::HumanSpec => "human:spec",
        SourceTrust::CuratedWiki => "human:curated",
        SourceTrust::AgentObserved => "agent:observed",
        SourceTrust::AgentInferred => "agent:inferred",
        SourceTrust::Unverified => "unverified:external",
    }
}

fn yaml_quote(raw: &str) -> String {
    let clean = raw.replace(['\n', '\r'], " ").replace('"', "\\\"");
    format!("\"{clean}\"")
}

/// Rewrites repository-relative `[label](target.md)` links inside an exported concept's body so
/// exported `OKF` v0.3 bundles stay 100% self-contained with zero dangling links.
fn rewrite_okf_body_links(body: &str, source_to_okf: &BTreeMap<String, String>) -> String {
    let mut out_lines = Vec::new();
    let mut in_fence = false;
    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            out_lines.push(line.to_string());
            continue;
        }
        if in_fence || !line.contains("](") {
            out_lines.push(line.to_string());
            continue;
        }
        let mut rebuilt = String::new();
        let mut rest = line;
        while let Some(mid) = rest.find("](") {
            let after_mid = &rest[mid + 2..];
            let Some(close_par) = after_mid.find(')') else {
                rebuilt.push_str(rest);
                rest = "";
                break;
            };
            let target = after_mid[..close_par].trim();
            let path_part = target.split('#').next().unwrap_or(target);
            let is_rel_md = !path_part.is_empty()
                && !path_part.contains("://")
                && !path_part.starts_with("mailto:")
                && Path::new(path_part)
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("md"));
            if !is_rel_md {
                rebuilt.push_str(&rest[..=(mid + 2 + close_par)]);
                rest = &after_mid[close_par + 1..];
                continue;
            }
            let norm = path_part
                .trim_start_matches("../")
                .trim_start_matches("./")
                .to_ascii_lowercase();
            let base = Path::new(&norm)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&norm);
            if let Some(mapped) = source_to_okf.get(&norm).or_else(|| source_to_okf.get(base)) {
                rebuilt.push_str(&rest[..mid + 2]);
                rebuilt.push_str("../");
                rebuilt.push_str(mapped);
                rebuilt.push(')');
            } else {
                // Convert unresolved external relative `.md` link into plain label + inline code.
                rebuilt.push_str(&rest[..=mid]);
                let _ = write!(rebuilt, " (`{path_part}`)");
            }
            rest = &after_mid[close_par + 1..];
        }
        rebuilt.push_str(rest);
        out_lines.push(rebuilt);
    }
    out_lines.join("\n")
}

fn is_valid_resource_uri(uri: &str) -> bool {
    let t = uri.trim();
    if t.is_empty() || t.chars().any(char::is_whitespace) {
        return false;
    }
    let Some((scheme, rest)) = t.split_once("://") else {
        return false;
    };
    !scheme.is_empty()
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.')
        && !rest.is_empty()
}

fn extract_frontmatter_map(raw: &str) -> (bool, BTreeMap<String, String>) {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let Some(rest) = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
    else {
        return (false, BTreeMap::new());
    };
    let Some(end) = rest.find("\n---") else {
        return (false, BTreeMap::new());
    };
    let fm = &rest[..end];
    let mut map = BTreeMap::new();
    for line in fm.lines() {
        let t = line.trim();
        if let Some((k, v)) = t.split_once(':') {
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if !val.is_empty() {
                map.insert(k.trim().to_ascii_lowercase(), val);
            }
        }
    }
    (true, map)
}

fn extract_relative_md_links(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in raw.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut rest = line;
        while let Some(pos) = rest.find("](") {
            let after = &rest[pos + 2..];
            if let Some(end) = after.find(')') {
                let target = after[..end].trim();
                let path_part = target.split('#').next().unwrap_or(target);
                if !path_part.is_empty()
                    && !path_part.contains("://")
                    && !path_part.starts_with("mailto:")
                    && Path::new(path_part)
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("md"))
                {
                    out.push(path_part.to_string());
                }
                rest = &after[end + 1..];
            } else {
                break;
            }
        }
    }
    out
}

fn resolve_relative(base_dir: &Path, href: &str) -> String {
    let mut stack: Vec<String> = base_dir
        .components()
        .filter_map(|c| {
            let s = c.as_os_str().to_string_lossy();
            if s.is_empty() || s == "." {
                None
            } else {
                Some(s.to_string())
            }
        })
        .collect();
    for seg in href.replace('\\', "/").split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other.to_string()),
        }
    }
    stack.join("/")
}

fn collect_md_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path: PathBuf = entry.path();
        if path.is_dir() {
            collect_md_files(root, &path, out)?;
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("md"))
        {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push(rel);
        }
    }
    Ok(())
}

fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "concept".to_string()
    } else if trimmed.len() > 40 {
        trimmed[..40].trim_matches('-').to_string()
    } else {
        trimmed.to_string()
    }
}
