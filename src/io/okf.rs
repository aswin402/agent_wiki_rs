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

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::ingest::{SyncManifest, sync_directory};
use crate::io::crypto_log::{Ed25519Keypair, bytes_to_hex, sha256_hex};
use crate::model::{
    BiTemporal, EdgeKind, Node, NodeId, NodeKind, NodeStatus, Opinion, Participant,
    ParticipantRole, SourceTrust, Timestamp,
};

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
    /// `true` when interactive zero-dep `viz.html` graph explorer was generated inside the bundle.
    pub viz_html_written: bool,
}

/// Formal `OKF` v0.3 derived trust tier combining `verified:` attestations, agent-edit history,
/// and soft `stale_after` freshness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OkfTrustTier {
    /// Independently reviewed and signed off by a human actor (`human:*`).
    HumanReviewed,
    /// Confirmed by an automated pipeline or verified test (`process:*` / `verified:test`).
    MachineConfirmed,
    /// Previously human-reviewed concept edited by an AI agent without fresh human re-attestation.
    AgentModifiedDowngraded,
    /// Missing verification metadata or unverified external source.
    Unverified,
}

impl OkfTrustTier {
    /// Canonical `snake_case` label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HumanReviewed => "human_reviewed",
            Self::MachineConfirmed => "machine_confirmed",
            Self::AgentModifiedDowngraded => "agent_modified_downgraded",
            Self::Unverified => "unverified",
        }
    }

    /// Recommended Subjective Logic epistemic belief prior for this trust tier.
    #[must_use]
    pub const fn belief_prior(self) -> f64 {
        match self {
            Self::HumanReviewed => 0.94,
            Self::MachineConfirmed => 0.86,
            Self::AgentModifiedDowngraded => 0.62,
            Self::Unverified => 0.45,
        }
    }
}

/// Declarative `OKF` v0.3 `type: Attested Computation` contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttestedComputationSpec {
    /// Contract name / title.
    pub name: String,
    /// Sanctioned runtime (e.g. `"sql"`, `"rust"`, `"python"`, `"jq"`).
    pub runtime: String,
    /// Executor resource URI (e.g. `"bigquery://prod/analytics/mrr_calc"`).
    pub executor_uri: String,
    /// Deterministic parameter map.
    pub parameters: BTreeMap<String, String>,
    /// Optional expected canonical output SHA-256 digest (hex).
    pub expected_receipt_sha256: Option<String>,
    /// Independent attester policy label (e.g. `"process:ci-verifier"` or `"human:finance"`).
    pub attester_policy: String,
}

/// Verifiable cryptographic receipt produced by [`verify_attested_computation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttestedComputationReceipt {
    /// Contract name.
    pub name: String,
    /// Deterministic FIPS 180-4 SHA-256 digest of `(runtime, executor_uri, parameters, output)`.
    pub receipt_sha256: String,
    /// Whether `receipt_sha256` matched `expected_receipt_sha256` (or `true` if no pin was set).
    pub matched_expected: bool,
    /// Attester identity (`process:...` / `human:...`).
    pub attested_by: String,
    /// Attestation timestamp.
    pub attested_at: Timestamp,
    /// Optional RFC 8032 Ed25519 signature over `receipt_sha256`.
    pub ed25519_signature_hex: Option<String>,
    /// Optional Ed25519 public key hex.
    pub ed25519_public_key_hex: Option<String>,
}

/// Per-node OKF v0.3 trust & freshness audit entry.
#[derive(Debug, Clone, PartialEq)]
pub struct OkfTrustAuditEntry {
    /// Node ID.
    pub node_id: NodeId,
    /// Node title.
    pub title: String,
    /// Derived OKF v0.3 trust tier.
    pub trust_tier: OkfTrustTier,
    /// `true` when `stale_after` has passed at audit time (soft warning signal).
    pub is_stale: bool,
    /// Soft freshness multiplier (`1.0` fresh, `0.65` stale).
    pub freshness_factor: f64,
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
        let tier = derive_okf_trust_tier(node);
        let _ = writeln!(md, "trust_tier: {}", tier.as_str());
        if let Some(vby) = node.extra_frontmatter.get("verified_by") {
            let vat = node
                .extra_frontmatter
                .get("verified_at")
                .map_or_else(|| now.raw().to_string(), Clone::clone);
            let _ = writeln!(
                md,
                "verified:\n  - by: {}\n    at: \"{}\"",
                yaml_quote(vby),
                vat
            );
        }

        // Emit all forward-compatible custom YAML keys verbatim (excluding generated.* already emitted).
        for (k, v) in &node.extra_frontmatter {
            if !k.starts_with("generated.")
                && !k.eq_ignore_ascii_case("generated_by")
                && !k.eq_ignore_ascii_case("trust_tier")
                && !k.eq_ignore_ascii_case("verified")
            {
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
                if let Some(sa) = fm.get("stale_after")
                    && parse_okf_timestamp(sa).is_none()
                {
                    report.issues.push(OkfIssue {
                        severity: OkfIssueSeverity::Warning,
                        file: rel.clone(),
                        detail: format!("Unrecognized `stale_after` timestamp `{sa}` (expected ISO-8601 or epoch seconds)"),
                    });
                }
                if fm
                    .get("status")
                    .is_some_and(|s| s.eq_ignore_ascii_case("deprecated"))
                    && !fm.contains_key("superseded_by")
                {
                    report.issues.push(OkfIssue {
                        severity: OkfIssueSeverity::Warning,
                        file: rel.clone(),
                        detail: "Deprecated OKF concept should declare `superseded_by:` target"
                            .to_string(),
                    });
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

/// Exports an `OKF` v0.3 bundle AND emits a zero-dependency interactive `viz.html` concept
/// graph explorer right inside `out_dir`.
pub fn export_okf_bundle_with_viz(
    store: &HypergraphStore,
    out_dir: impl AsRef<Path>,
    bundle_name: &str,
    now: Timestamp,
) -> Result<OkfExportReport> {
    let mut rep = export_okf_bundle(store, &out_dir, bundle_name, now)?;
    let html = render_okf_viz_html(store, bundle_name, now);
    fs::write(out_dir.as_ref().join("viz.html"), html)?;
    rep.viz_html_written = true;
    Ok(rep)
}

/// Derives the formal `OKF` v0.3 [`OkfTrustTier`] for `node` from `verified_by`, downgrade
/// markers, and `source_trust`.
#[must_use]
pub fn derive_okf_trust_tier(node: &Node) -> OkfTrustTier {
    if node
        .extra_frontmatter
        .get("okf_trust_tier")
        .is_some_and(|v| v.eq_ignore_ascii_case("agent_modified_downgraded"))
    {
        return OkfTrustTier::AgentModifiedDowngraded;
    }
    if let Some(vby) = node.extra_frontmatter.get("verified_by") {
        let low = vby.trim().to_ascii_lowercase();
        if low.starts_with("human:") {
            return OkfTrustTier::HumanReviewed;
        }
        if low.starts_with("process:") || low.starts_with("verified:") || low.starts_with("ci:") {
            return OkfTrustTier::MachineConfirmed;
        }
    }
    match node.source_trust {
        SourceTrust::HumanSpec | SourceTrust::CuratedWiki => OkfTrustTier::HumanReviewed,
        SourceTrust::VerifiedTest => OkfTrustTier::MachineConfirmed,
        SourceTrust::AgentObserved | SourceTrust::AgentInferred | SourceTrust::Unverified => {
            OkfTrustTier::Unverified
        }
    }
}

/// Applies the `OKF` v0.3 **Automatic Trust-Tier Downgrade on Agent Edit** rule:
/// when an AI agent edits a previously `HumanReviewed` concept without fresh human re-attestation,
/// automatically downgrades its tier to [`OkfTrustTier::AgentModifiedDowngraded`] and recalibrates
/// its Subjective Logic `Opinion` (strictly respecting `immutable` locks!).
pub fn apply_okf_agent_edit_downgrade(
    store: &mut HypergraphStore,
    node_id: NodeId,
    agent_id: &str,
    now: Timestamp,
) -> Result<OkfTrustTier> {
    let Some(existing) = store.node(node_id).cloned() else {
        return Err(WikiError::NodeNotFound(node_id));
    };
    if existing.immutable {
        return Err(WikiError::InvalidInput(format!(
            "cannot agent-modify immutable OKF concept `{node_id}`"
        )));
    }
    let prev_tier = derive_okf_trust_tier(&existing);
    if prev_tier == OkfTrustTier::HumanReviewed {
        if let Some(node) = store.node_mut(node_id) {
            if let Some(prev_by) = node.extra_frontmatter.remove("verified_by") {
                node.extra_frontmatter
                    .insert("okf_prev_verified_by".to_string(), prev_by);
            }
            node.extra_frontmatter.insert(
                "okf_trust_tier".to_string(),
                OkfTrustTier::AgentModifiedDowngraded.as_str().to_string(),
            );
            node.extra_frontmatter
                .insert("okf_last_agent_editor".to_string(), agent_id.to_string());
            node.extra_frontmatter
                .insert("okf_downgraded_at".to_string(), now.raw().to_string());
            node.opinion = Opinion::from_source(
                SourceTrust::AgentObserved,
                OkfTrustTier::AgentModifiedDowngraded.belief_prior(),
            );
            node.version = node.version.saturating_add(1);
        }
        return Ok(OkfTrustTier::AgentModifiedDowngraded);
    }
    Ok(prev_tier)
}

/// Computes `OKF` v0.3 soft `stale_after` freshness multiplier (`1.0` when fresh or unset;
/// `0.65` when `now >= stale_after`) — treating staleness as a permissive trust signal rather
/// than a hard error.
#[must_use]
pub fn okf_freshness_factor(node: &Node, now: Timestamp) -> (bool, f64) {
    let Some(raw) = node.extra_frontmatter.get("stale_after") else {
        return (false, 1.0);
    };
    let Some(ts) = parse_okf_timestamp(raw) else {
        return (false, 1.0);
    };
    if now.raw() >= ts.raw() {
        (true, 0.65)
    } else {
        (false, 1.0)
    }
}

/// Audits OKF v0.3 trust tiers and soft `stale_after` freshness across all active store nodes.
#[must_use]
pub fn audit_okf_trust(store: &HypergraphStore, now: Timestamp) -> Vec<OkfTrustAuditEntry> {
    store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.kind != NodeKind::Episode)
        .map(|n| {
            let (is_stale, freshness_factor) = okf_freshness_factor(n, now);
            OkfTrustAuditEntry {
                node_id: n.id,
                title: n.title.clone(),
                trust_tier: derive_okf_trust_tier(n),
                is_stale,
                freshness_factor,
            }
        })
        .collect()
}

/// Parses an [`AttestedComputationSpec`] from a node carrying `okf_type == "Attested Computation"`.
#[must_use]
pub fn parse_attested_computation(node: &Node) -> Option<AttestedComputationSpec> {
    let is_ac = node
        .okf_type
        .as_deref()
        .is_some_and(|t| t.eq_ignore_ascii_case("Attested Computation"));
    if !is_ac {
        return None;
    }
    let runtime = node
        .extra_frontmatter
        .get("runtime")
        .cloned()
        .unwrap_or_else(|| "deterministic".to_string());
    let executor_uri = node
        .resource_uri
        .clone()
        .or_else(|| node.extra_frontmatter.get("executor").cloned())
        .unwrap_or_else(|| "local://executor".to_string());
    let mut parameters = BTreeMap::new();
    for (k, v) in &node.extra_frontmatter {
        if let Some(param_key) = k.strip_prefix("param.") {
            parameters.insert(param_key.to_string(), v.clone());
        }
    }
    let expected_receipt_sha256 = node
        .extra_frontmatter
        .get("expected_receipt_sha256")
        .cloned();
    let attester_policy = node
        .extra_frontmatter
        .get("attester_policy")
        .cloned()
        .unwrap_or_else(|| "process:agent-wiki-verifier".to_string());
    Some(AttestedComputationSpec {
        name: node.title.clone(),
        runtime,
        executor_uri,
        parameters,
        expected_receipt_sha256,
        attester_policy,
    })
}

/// Computes a deterministic FIPS 180-4 SHA-256 (and optional RFC 8032 Ed25519) execution receipt
/// for an `OKF` v0.3 `Attested Computation` contract and checks it against any pinned digest!
#[must_use]
pub fn verify_attested_computation(
    spec: &AttestedComputationSpec,
    actual_output: &str,
    attester_id: &str,
    keypair: Option<&Ed25519Keypair>,
    now: Timestamp,
) -> AttestedComputationReceipt {
    let mut canonical = format!(
        "okf:attested:v0.3|{}|{}|",
        spec.runtime.trim(),
        spec.executor_uri.trim()
    );
    for (k, v) in &spec.parameters {
        let _ = write!(canonical, "{k}={v};");
    }
    canonical.push('|');
    canonical.push_str(actual_output.trim());
    let receipt_sha256 = sha256_hex(canonical.as_bytes());
    let matched_expected = spec
        .expected_receipt_sha256
        .as_deref()
        .is_none_or(|exp| exp.trim().eq_ignore_ascii_case(&receipt_sha256));
    let (ed25519_signature_hex, ed25519_public_key_hex) = match keypair {
        Some(kp) => {
            let sig = kp.sign(receipt_sha256.as_bytes());
            (Some(bytes_to_hex(&sig)), Some(kp.public_key_hex()))
        }
        None => (None, None),
    };
    AttestedComputationReceipt {
        name: spec.name.clone(),
        receipt_sha256,
        matched_expected,
        attested_by: attester_id.to_string(),
        attested_at: now,
        ed25519_signature_hex,
        ed25519_public_key_hex,
    }
}

/// Verifies an `Attested Computation` node inside `store` against `actual_output`, upgrading its
/// OKF `verified_by` attestation & Subjective Logic `Opinion` on match (or flagging drift on mismatch).
pub fn attest_node_computation(
    store: &mut HypergraphStore,
    node_id: NodeId,
    actual_output: &str,
    attester_id: &str,
    keypair: Option<&Ed25519Keypair>,
    now: Timestamp,
) -> Result<AttestedComputationReceipt> {
    let Some(node) = store.node(node_id).cloned() else {
        return Err(WikiError::NodeNotFound(node_id));
    };
    let spec = parse_attested_computation(&node).ok_or_else(|| {
        WikiError::InvalidInput(format!(
            "node `{node_id}` does not have `okf_type: Attested Computation`"
        ))
    })?;
    let receipt = verify_attested_computation(&spec, actual_output, attester_id, keypair, now);
    if let Some(n) = store.node_mut(node_id) {
        n.extra_frontmatter.insert(
            "last_receipt_sha256".to_string(),
            receipt.receipt_sha256.clone(),
        );
        if receipt.matched_expected {
            n.extra_frontmatter
                .insert("verified_by".to_string(), attester_id.to_string());
            n.extra_frontmatter
                .insert("verified_at".to_string(), now.raw().to_string());
            n.extra_frontmatter.remove("okf_trust_tier");
            let tier = derive_okf_trust_tier(n);
            n.opinion = Opinion::from_source(SourceTrust::VerifiedTest, tier.belief_prior());
        } else {
            n.extra_frontmatter.insert(
                "okf_trust_tier".to_string(),
                OkfTrustTier::Unverified.as_str().to_string(),
            );
            n.opinion = Opinion::from_source(SourceTrust::Unverified, 0.30);
        }
    }
    Ok(receipt)
}

/// Renders a zero-dependency, self-contained interactive `viz.html` OKF v0.3 concept graph explorer
/// colored by Trust Tier (`HumanReviewed`, `MachineConfirmed`, `AgentModifiedDowngraded`, `Unverified`).
#[must_use]
pub fn render_okf_viz_html(store: &HypergraphStore, bundle_name: &str, now: Timestamp) -> String {
    let nodes: Vec<&Node> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.kind != NodeKind::Episode)
        .take(120)
        .collect();
    let id_set: BTreeSet<NodeId> = nodes.iter().map(|n| n.id).collect();
    let count = nodes.len().max(1);
    let cx = 460.0_f64;
    let cy = 280.0_f64;
    let r = 210.0_f64;

    let mut pos: BTreeMap<NodeId, (f64, f64)> = BTreeMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        let angle = (idx as f64 / count as f64) * std::f64::consts::TAU;
        pos.insert(n.id, (cx + r * angle.cos(), cy + r * angle.sin()));
    }

    let mut edges_svg = String::new();
    for e in store.edges() {
        if e.kind == EdgeKind::Community || e.participants.len() < 2 {
            continue;
        }
        let a = e.participants[0].node;
        let b = e.participants[1].node;
        if id_set.contains(&a)
            && id_set.contains(&b)
            && let (Some(&(x1, y1)), Some(&(x2, y2))) = (pos.get(&a), pos.get(&b))
        {
            let _ = writeln!(
                edges_svg,
                "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"#475569\" stroke-opacity=\"0.55\" stroke-width=\"1.2\" />"
            );
        }
    }

    let mut nodes_svg = String::new();
    let mut table_rows = String::new();
    for n in &nodes {
        let tier = derive_okf_trust_tier(n);
        let (is_stale, _) = okf_freshness_factor(n, now);
        let color = match tier {
            OkfTrustTier::HumanReviewed => "#10b981",
            OkfTrustTier::MachineConfirmed => "#38bdf8",
            OkfTrustTier::AgentModifiedDowngraded => "#f59e0b",
            OkfTrustTier::Unverified => "#94a3b8",
        };
        if let Some(&(x, y)) = pos.get(&n.id) {
            let safe_title = html_escape(&n.title);
            let _ = writeln!(
                nodes_svg,
                "<g><circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"10\" fill=\"{color}\" stroke=\"#0f172a\" stroke-width=\"2\"><title>{safe_title} ({})</title></circle><text x=\"{:.1}\" y=\"{:.1}\" fill=\"#e2e8f0\" font-size=\"10\">{}</text></g>",
                tier.as_str(),
                x + 13.0,
                y + 3.0,
                html_escape(&n.title.chars().take(24).collect::<String>())
            );
        }
        let stale_badge = if is_stale { " [STALE]" } else { "" };
        let _ = writeln!(
            table_rows,
            "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td style=\"color:{color}\">{}{}</td></tr>",
            n.id,
            html_escape(&n.title),
            html_escape(n.okf_type.as_deref().unwrap_or(default_okf_type(n.kind))),
            tier.as_str(),
            stale_badge
        );
    }

    format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>OKF v0.3 Explorer — {}</title>\
         <style>body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px}}\
         svg{{background:#1e293b;border-radius:12px;width:100%;max-width:920px;height:560px}}\
         table{{border-collapse:collapse;width:100%;max-width:920px;margin-top:16px}}\
         th,td{{border-bottom:1px solid #334155;padding:6px 10px;text-align:left;font-size:13px}}</style></head>\
         <body><h1>OKF v0.3 Concept Graph — {}</h1>\
         <p>Trust Tiers: <span style=\"color:#10b981\">HumanReviewed</span> · <span style=\"color:#38bdf8\">MachineConfirmed</span> · <span style=\"color:#f59e0b\">AgentModifiedDowngraded</span> · <span style=\"color:#94a3b8\">Unverified</span></p>\
         <svg viewBox=\"0 0 920 560\">{edges_svg}{nodes_svg}</svg>\
         <table><thead><tr><th>ID</th><th>Title</th><th>OKF Type</th><th>Trust Tier</th></tr></thead><tbody>{table_rows}</tbody></table></body></html>\n",
        html_escape(bundle_name),
        html_escape(bundle_name)
    )
}

fn html_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Parses an OKF timestamp (`stale_after` / `verified.at`) from either Unix epoch seconds or
/// `YYYY-MM-DD[THH:MM:SSZ]` ISO-8601 string using pure-`std` Gregorian calendar arithmetic.
#[must_use]
pub fn parse_okf_timestamp(raw: &str) -> Option<Timestamp> {
    let t = raw.trim().trim_matches('"').trim_matches('\'');
    if let Ok(secs) = t.parse::<u64>() {
        return Some(Timestamp(secs));
    }
    if t.len() >= 10 && t.as_bytes()[4] == b'-' && t.as_bytes()[7] == b'-' {
        let year = t[0..4].parse::<i64>().ok()?;
        let month = t[5..7].parse::<i64>().ok()?;
        let day = t[8..10].parse::<i64>().ok()?;
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) || year < 1970 {
            return None;
        }
        // Howard Hinnant civil-from-days inverse (`days_from_civil`) — 100% exact pure-`std`!
        let y = year - i64::from(month <= 2);
        let era = y.div_euclid(400);
        let yoe = y - era * 400;
        let mp = month + if month > 2 { -3 } else { 9 };
        let doy = (153 * mp + 2) / 5 + day - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + doe - 719_468;
        if days < 0 {
            return None;
        }
        let mut secs = (days as u64) * 86_400;
        if t.len() >= 19
            && matches!(t.as_bytes()[10], b'T' | b' ')
            && t.as_bytes()[13] == b':'
            && t.as_bytes()[16] == b':'
            && let (Ok(hh), Ok(mm), Ok(ss)) = (
                t[11..13].parse::<u64>(),
                t[14..16].parse::<u64>(),
                t[17..19].parse::<u64>(),
            )
        {
            secs += hh * 3_600 + mm * 60 + ss;
        }
        return Some(Timestamp(secs));
    }
    None
}

/// Imports an `OKF` v0.3 bundle directory into `store`, preserving `type:`, `resource:` URIs,
/// `generated.by` trust provenance, `verified_by` trust tiers, `superseded_by` -> `Supersedes`
/// hyperedges, standard Markdown graph links, and all custom frontmatter keys.
pub fn import_okf_bundle(
    store: &mut HypergraphStore,
    manifest: &mut SyncManifest,
    bundle_dir: impl AsRef<Path>,
    now: Timestamp,
) -> Result<OkfImportReport> {
    let sync = sync_directory(store, manifest, bundle_dir, now)?;
    let mut resources_bound = 0_usize;
    let mut custom_keys_preserved = 0_usize;
    let mut edges_wired = sync.edges_wired;

    // Wire `status: deprecated` + `superseded_by:` frontmatter into live `EdgeKind::Supersedes` edges!
    let mut title_or_file_to_id: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut deprecations: Vec<(NodeId, String)> = Vec::new();
    for node in store.nodes() {
        title_or_file_to_id.insert(node.title.to_ascii_lowercase(), node.id);
        if let Some(ref loc) = node.source_loc {
            let clean = loc
                .split(':')
                .next()
                .unwrap_or(loc)
                .replace('\\', "/")
                .to_ascii_lowercase();
            title_or_file_to_id.insert(clean.clone(), node.id);
            if let Some(base) = Path::new(&clean).file_name().and_then(|s| s.to_str()) {
                title_or_file_to_id.insert(base.to_string(), node.id);
            }
        }
        if let Some(sup) = node.extra_frontmatter.get("superseded_by") {
            deprecations.push((node.id, sup.trim().to_ascii_lowercase()));
        }
    }
    for (old_id, sup_target) in deprecations {
        let base = Path::new(&sup_target)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&sup_target);
        if let Some(&new_id) = title_or_file_to_id
            .get(&sup_target)
            .or_else(|| title_or_file_to_id.get(base))
            && new_id != old_id
        {
            if let Some(old_node) = store.node_mut(old_id) {
                old_node.status = NodeStatus::Superseded;
                old_node.temporal.close_valid(now);
            }
            if store
                .add_hyperedge(
                    EdgeKind::Supersedes,
                    "okf_superseded_by",
                    vec![
                        Participant::new(old_id, ParticipantRole::Older),
                        Participant::new(new_id, ParticipantRole::Newer),
                    ],
                    1.0,
                    Opinion::default(),
                    BiTemporal::at(now),
                )
                .is_ok()
            {
                edges_wired += 1;
            }
        }
    }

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
        edges_wired,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::crypto_log::{ed25519_verify, hex_to_bytes64};
    use crate::model::NodeDraft;

    #[test]
    fn okf_v03_trust_tiers_agent_downgrade_stale_after_attested_computation_and_viz() {
        let now = Timestamp(1_800_000_000);
        let mut store = HypergraphStore::new();
        let mut extra = BTreeMap::new();
        extra.insert("verified_by".to_string(), "human:alice".to_string());
        extra.insert(
            "stale_after".to_string(),
            "2026-01-01T00:00:00Z".to_string(),
        );
        let id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Net ARR Definition",
                "ARR excludes one-time professional services.",
                now,
            )
            .with_okf_type("Metric")
            .with_extra_frontmatter(extra)
            .with_trust(SourceTrust::HumanSpec, 0.95),
        );
        assert_eq!(
            derive_okf_trust_tier(store.node(id).expect("n")),
            OkfTrustTier::HumanReviewed
        );
        let (stale, factor) = okf_freshness_factor(store.node(id).expect("n"), now);
        assert!(stale);
        assert!(factor < 0.70);

        // Agent edit automatically downgrades HumanReviewed -> AgentModifiedDowngraded!
        let new_tier =
            apply_okf_agent_edit_downgrade(&mut store, id, "agent:coder", now).expect("downgrade");
        assert_eq!(new_tier, OkfTrustTier::AgentModifiedDowngraded);
        assert_eq!(
            derive_okf_trust_tier(store.node(id).expect("n")),
            OkfTrustTier::AgentModifiedDowngraded
        );

        // Attested Computation contract + Ed25519 receipt verification!
        let mut ac_extra = BTreeMap::new();
        ac_extra.insert("runtime".to_string(), "sql".to_string());
        ac_extra.insert("param.quarter".to_string(), "2026Q4".to_string());
        let ac_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Quarterly Revenue Rollup",
                "SELECT SUM(amount) FROM invoices WHERE quarter = '2026Q4';",
                now,
            )
            .with_okf_type("Attested Computation")
            .with_resource_uri("bigquery://prod/finance/revenue")
            .with_extra_frontmatter(ac_extra),
        );
        let kp = Ed25519Keypair::from_passphrase(b"okf-attested-test-key");
        let rec = attest_node_computation(
            &mut store,
            ac_id,
            "1245000.00",
            "process:ci-finance",
            Some(&kp),
            now,
        )
        .expect("attest");
        assert!(rec.matched_expected);
        let sig = hex_to_bytes64(rec.ed25519_signature_hex.as_deref().expect("sig")).expect("b64");
        assert!(ed25519_verify(
            &kp.public_key,
            rec.receipt_sha256.as_bytes(),
            &sig
        ));
        assert_eq!(
            derive_okf_trust_tier(store.node(ac_id).expect("ac")),
            OkfTrustTier::MachineConfirmed
        );

        // Export OKF v0.3 bundle with interactive zero-dep viz.html!
        let dir =
            std::env::temp_dir().join(format!("agent_wiki_okf_v03_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let exp = export_okf_bundle_with_viz(&store, &dir, "FinanceOKF", now).expect("export viz");
        assert!(exp.viz_html_written);
        let viz = fs::read_to_string(dir.join("viz.html")).expect("read viz");
        assert!(viz.contains("<svg") && viz.contains("Net ARR Definition"));
        let _ = fs::remove_dir_all(&dir);
    }
}
