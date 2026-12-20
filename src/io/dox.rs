//! `agent0ai/dox`-Inspired Hierarchical `AGENTS.md` Work-Contract Tree Compiler,
//! Deterministic Root-to-Target Resolver, and Post-Edit "DOX Pass" Compliance Gate (pure `std`).
//!
//! Turns localized `AGENTS.md` files mirrored along repository directories into machine-checked
//! hierarchical work contracts:
//! 1. **Compile (`compile_dox_tree`)**: emits a Root `AGENTS.md` (global constraints +
//!    `## Child DOX Index`) and per-subsystem Child `AGENTS.md` contracts grounded in the
//!    hypergraph's topology, design patterns, public symbols, and instincts (preserving any
//!    human-written content inside `<!-- DOX:CUSTOM_START --> ... <!-- DOX:CUSTOM_END -->`).
//! 2. **Read Before Editing (`resolve_dox_chain`)**: deterministically walks from repo root to
//!    `target_rel_path`, collecting every applicable `AGENTS.md` + parent-indexed child contract,
//!    enforcing the DOX precedence rule: *child refines local details, NEVER weakens a parent
//!    hard invariant*.
//! 3. **Update After Editing (`verify_dox_compliance`)**: audits `Child DOX Index` integrity,
//!    constraint-weakening violations, and stale owning `AGENTS.md` contracts for edited files.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::evolve::active_instincts_for_project;
use crate::graph::{DEFAULT_COMPLEXITY_THRESHOLD, HypergraphStore, analyze_topology};
use crate::model::{EdgeKind, NodeStatus, ParticipantRole};

const CUSTOM_START: &str = "<!-- DOX:CUSTOM_START -->";
const CUSTOM_END: &str = "<!-- DOX:CUSTOM_END -->";

/// Parsed representation of a single `AGENTS.md` DOX contract file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoxContract {
    /// Repository-relative path to this `AGENTS.md` (e.g. `"AGENTS.md"`, `"src/auth/AGENTS.md"`).
    pub rel_path: String,
    /// Directory scope governed by this contract (`""` for repository root).
    pub scope_dir: String,
    /// Non-negotiable hard invariants (`NEVER` / `MUST` / `FORBID` / `ALWAYS` / `DO NOT`).
    pub hard_constraints: Vec<String>,
    /// Local workflow and domain rules.
    pub local_rules: Vec<String>,
    /// Subordinate `AGENTS.md` paths listed under `## Child DOX Index`.
    pub child_index: Vec<String>,
    /// Full Markdown body.
    pub raw_body: String,
}

/// Violation category surfaced by DOX resolution or post-edit compliance auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DoxViolationKind {
    /// Child `AGENTS.md` attempts to weaken or contradict a root/parent hard constraint!
    ConstraintWeakening,
    /// A nested child `AGENTS.md` exists on disk but is missing from its parent's `Child DOX Index`.
    MissingFromChildIndex,
    /// An entry inside `## Child DOX Index` points to a non-existent `AGENTS.md` file.
    DanglingChildIndex,
    /// Source files in a governed subtree were edited without updating the owning `AGENTS.md`.
    StaleDoxPass,
}

impl DoxViolationKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstraintWeakening => "constraint_weakening",
            Self::MissingFromChildIndex => "missing_from_child_index",
            Self::DanglingChildIndex => "dangling_child_index",
            Self::StaleDoxPass => "stale_dox_pass",
        }
    }
}

/// A single DOX contract integrity or compliance finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoxViolation {
    /// Violation class.
    pub kind: DoxViolationKind,
    /// Primary `AGENTS.md` or target file location.
    pub location: String,
    /// Concise human-readable explanation.
    pub detail: String,
}

/// Summary returned by [`compile_dox_tree`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DoxCompileReport {
    /// Relative paths of root and child `AGENTS.md` files generated or updated.
    pub files_written: Vec<String>,
    /// Number of child `AGENTS.md` entries listed in root `## Child DOX Index`.
    pub child_contracts: usize,
    /// Number of human custom blocks preserved across re-compilation.
    pub custom_blocks_preserved: usize,
}

/// Resolved root-to-target contract chain produced by [`resolve_dox_chain`].
#[derive(Debug, Clone, Default)]
pub struct DoxResolution {
    /// Target workspace-relative file path requested.
    pub target_path: String,
    /// Ordered contracts from repository root down to the closest owning `AGENTS.md`.
    pub chain: Vec<DoxContract>,
    /// Effective merged hard constraints (root/parent floors always preserved).
    pub effective_hard_constraints: Vec<String>,
    /// Effective local guidance from closest owning contracts.
    pub effective_local_rules: Vec<String>,
    /// Any constraint-weakening violations detected along the chain.
    pub violations: Vec<DoxViolation>,
}

impl DoxResolution {
    /// Renders a concise, cache-aligned pre-flight contract packet for an AI agent.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let chain_paths: Vec<&str> = self.chain.iter().map(|c| c.rel_path.as_str()).collect();
        let mut out = format!(
            "# DOX Pre-Flight Work Contract for `{}`\n\n\
             - **Inherited Chain ({}):** {}\n",
            self.target_path,
            self.chain.len(),
            if chain_paths.is_empty() {
                "(none)".to_string()
            } else {
                chain_paths.join(" -> ")
            }
        );

        if !self.effective_hard_constraints.is_empty() {
            out.push_str("\n## Effective Hard Constraints (Non-Negotiable Floor)\n");
            for c in &self.effective_hard_constraints {
                let _ = writeln!(out, "- {c}");
            }
        }
        if !self.effective_local_rules.is_empty() {
            out.push_str("\n## Local Domain Rules\n");
            for r in &self.effective_local_rules {
                let _ = writeln!(out, "- {r}");
            }
        }
        if !self.violations.is_empty() {
            out.push_str("\n## DOX Precedence Alerts\n");
            for v in &self.violations {
                let _ = writeln!(
                    out,
                    "- **[{}]** `{}` — {}",
                    v.kind.as_str(),
                    v.location,
                    v.detail
                );
            }
        }
        out
    }
}

/// Full repository DOX contract tree compliance report returned by [`verify_dox_compliance`].
#[derive(Debug, Clone, Default)]
pub struct DoxComplianceReport {
    /// Total `AGENTS.md` contracts discovered in workspace.
    pub contracts_found: usize,
    /// Changed source files checked for post-edit DOX pass compliance.
    pub changed_files_checked: usize,
    /// All integrity, constraint-weakening, and stale-DOX findings.
    pub violations: Vec<DoxViolation>,
}

impl DoxComplianceReport {
    /// Returns `true` when zero DOX violations were detected.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.violations.is_empty()
    }

    /// Renders a CI-friendly Markdown compliance report.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "# DOX Compliance Report\n\n\
             - **Contracts Audited:** {} | **Changed Files Checked:** {} | **Status:** {}\n",
            self.contracts_found,
            self.changed_files_checked,
            if self.is_clean() { "PASS" } else { "WARN" }
        );
        if !self.violations.is_empty() {
            out.push_str("\n## Violations\n");
            for v in &self.violations {
                let _ = writeln!(
                    out,
                    "- **[{}]** `{}` — {}",
                    v.kind.as_str(),
                    v.location,
                    v.detail
                );
            }
        }
        out
    }
}

/// Parses a single `AGENTS.md` Markdown string into a structured [`DoxContract`].
#[must_use]
pub fn parse_dox_contract(rel_path: &str, raw: &str) -> DoxContract {
    let norm = normalize_rel(rel_path);
    let scope_dir = Path::new(&norm)
        .parent()
        .map(|p| normalize_rel(&p.to_string_lossy()))
        .unwrap_or_default();

    let mut hard_constraints = Vec::new();
    let mut local_rules = Vec::new();
    let mut child_index = Vec::new();
    let mut section = String::new();
    let mut in_fence = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if let Some(h) = trimmed
            .strip_prefix("## ")
            .or_else(|| trimmed.strip_prefix("### "))
        {
            section = h.trim().to_ascii_lowercase();
            continue;
        }

        if section.contains("child dox index") {
            for target in extract_dox_index_paths(trimmed) {
                if !child_index.contains(&target) {
                    child_index.push(target);
                }
            }
            continue;
        }

        if let Some(bullet) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let clean = bullet.trim();
            if clean.is_empty() {
                continue;
            }
            let in_hard_sec = section.contains("constraint")
                || section.contains("invariant")
                || section.contains("safety")
                || section.contains("hard rule")
                || section.contains("policy");
            if in_hard_sec || has_hard_modal(clean) {
                hard_constraints.push(clean.to_string());
            } else {
                local_rules.push(clean.to_string());
            }
        }
    }

    DoxContract {
        rel_path: norm,
        scope_dir,
        hard_constraints,
        local_rules,
        child_index,
        raw_body: raw.to_string(),
    }
}

/// Compiles a DOX hierarchical `AGENTS.md` contract tree from `store` into `out_root`
/// (preserving human custom blocks inside `<!-- DOX:CUSTOM_START --> ... <!-- DOX:CUSTOM_END -->`).
pub fn compile_dox_tree(
    store: &HypergraphStore,
    out_root: impl AsRef<Path>,
    project_name: &str,
    hard_constraints: &[String],
) -> Result<DoxCompileReport> {
    let root = out_root.as_ref();
    fs::create_dir_all(root)?;
    let topo = analyze_topology(store, DEFAULT_COMPLEXITY_THRESHOLD);
    let instincts = active_instincts_for_project(store, Some(project_name));

    // Group subsystem modules by their real directory path (e.g. `src/retrieval`).
    let mut sub_dirs: BTreeMap<String, (String, Vec<crate::model::NodeId>)> = BTreeMap::new();
    for (sub_name, mids) in &topo.subsystems {
        if sub_name == "root" {
            continue;
        }
        let dir_path = mids
            .iter()
            .filter_map(|&id| store.node(id))
            .filter_map(|n| n.source_loc.as_deref())
            .find_map(|loc| {
                let f = loc.split(':').next()?;
                let parent = Path::new(f).parent()?.to_string_lossy().replace('\\', "/");
                if parent.is_empty() || parent == "." {
                    None
                } else {
                    Some(parent)
                }
            })
            .unwrap_or_else(|| format!("src/{sub_name}"));
        sub_dirs.insert(dir_path, (sub_name.clone(), mids.clone()));
    }

    let mut report = DoxCompileReport::default();
    let mut child_index_entries = Vec::new();

    for (dir_rel, (sub_name, mids)) in &sub_dirs {
        let child_rel = format!("{dir_rel}/AGENTS.md");
        let child_abs = root.join(&child_rel);
        if let Some(parent) = child_abs.parent() {
            fs::create_dir_all(parent)?;
        }

        let preserved = extract_custom_block(&child_abs);
        if preserved.is_some() {
            report.custom_blocks_preserved += 1;
        }

        let mut mod_list = Vec::new();
        let mut sym_list = Vec::new();
        for &mid in mids {
            if let Some(m) = store.node(mid) {
                mod_list.push(m.title.trim_start_matches("Module ").to_string());
                for &eid in store.incident_edges(mid) {
                    if let Some(edge) = store.edge(eid)
                        && edge.kind == EdgeKind::CodeDefines
                    {
                        for p in &edge.participants {
                            if p.role == ParticipantRole::Object
                                && p.node != mid
                                && let Some(sym) = store.node(p.node)
                                && sym.status == NodeStatus::Active
                                && !sym
                                    .tags
                                    .iter()
                                    .any(|t| t == "test-example" || t == "boundary")
                            {
                                sym_list.push(sym.title.clone());
                            }
                        }
                    }
                }
            }
        }
        sym_list.sort();
        sym_list.dedup();

        let mut body = format!(
            "# `{sub_name}` Subsystem — Local DOX Contract (`{child_rel}`)\n\n\
             > Owning subtree: `{dir_rel}/`. Local rules refine root `AGENTS.md` and MUST NOT weaken parent hard constraints.\n\n\
             ## Owned Scope & Responsibilities\n\
             - Modules ({}): {}\n",
            mod_list.len(),
            mod_list.join(", ")
        );
        if !sym_list.is_empty() {
            let _ = writeln!(
                body,
                "- Public APIs: {}",
                sym_list
                    .iter()
                    .take(12)
                    .map(|s| format!("`{s}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }

        let sub_patterns: Vec<_> = topo
            .design_patterns
            .iter()
            .filter(|dp| mids.contains(&dp.node_id) || dp.title.contains(sub_name))
            .collect();
        if !sub_patterns.is_empty() {
            body.push_str("\n## Architectural Patterns\n");
            for dp in sub_patterns {
                let _ = writeln!(
                    body,
                    "- **{}** (`{}`): {}",
                    dp.pattern, dp.title, dp.evidence
                );
            }
        }

        let sub_inst: Vec<_> = instincts
            .iter()
            .filter(|i| i.domain == *sub_name || i.trigger.to_ascii_lowercase().contains(sub_name))
            .collect();
        if !sub_inst.is_empty() {
            body.push_str("\n## Learned Subsystem Rules\n");
            for inst in sub_inst {
                let _ = writeln!(body, "- When {}: {}", inst.trigger, inst.action);
            }
        }

        body.push_str("\n## DOX Update Pass\n- Update this `AGENTS.md` whenever public APIs, dependencies, or invariants in this subtree change.\n");
        if let Some(custom) = preserved {
            let _ = writeln!(body, "\n{CUSTOM_START}\n{custom}\n{CUSTOM_END}");
        }

        fs::write(&child_abs, body)?;
        report.files_written.push(child_rel.clone());
        child_index_entries.push((sub_name.clone(), child_rel, mod_list.len()));
    }

    // Write Root `AGENTS.md` with Child DOX Index!
    let root_path = root.join("AGENTS.md");
    let root_preserved = extract_custom_block(&root_path);
    if root_preserved.is_some() {
        report.custom_blocks_preserved += 1;
    }

    let mut root_md = format!(
        "# {project_name} — Root DOX Control Rail (`AGENTS.md`)\n\n\
         > Binding hierarchical work contract (`agent0ai/dox` pattern compiled by `agent_wiki_rs`).\n\n\
         ## Read Before Editing\n\
         - Walk from repository root down to the target file and read every governing `AGENTS.md` before modifying code.\n\
         - Closer child `AGENTS.md` files govern local domain details, but MUST NEVER weaken root Hard Constraints.\n\n\
         ## Hard Constraints\n"
    );
    if hard_constraints.is_empty() {
        root_md
            .push_str("- NEVER bypass verification tests or weaken repository safety policies.\n");
        root_md.push_str("- ALWAYS update the nearest owning `AGENTS.md` after changing module contracts (DOX Pass).\n");
    } else {
        for c in hard_constraints {
            let _ = writeln!(root_md, "- {c}");
        }
    }

    root_md.push_str("\n## Child DOX Index\n");
    if child_index_entries.is_empty() {
        root_md.push_str("- _(No nested subsystem contracts yet)_\n");
    } else {
        for (sub_name, child_rel, count) in &child_index_entries {
            let _ = writeln!(
                root_md,
                "- `{child_rel}` — `{sub_name}` subsystem ({count} module(s))"
            );
        }
    }

    if let Some(custom) = root_preserved {
        let _ = writeln!(root_md, "\n{CUSTOM_START}\n{custom}\n{CUSTOM_END}");
    }

    fs::write(&root_path, root_md)?;
    report.files_written.push("AGENTS.md".to_string());
    report.child_contracts = child_index_entries.len();

    Ok(report)
}

/// Deterministically resolves the full root-to-target `AGENTS.md` inheritance chain for `target_rel_path`,
/// verifying that no child contract weakens an ancestor hard constraint!
pub fn resolve_dox_chain(
    workspace_root: impl AsRef<Path>,
    target_rel_path: &str,
) -> Result<DoxResolution> {
    let root = workspace_root.as_ref();
    let norm_target = normalize_rel(target_rel_path);
    let target_dir = if root.join(&norm_target).is_dir() {
        norm_target.clone()
    } else {
        Path::new(&norm_target)
            .parent()
            .map(|p| normalize_rel(&p.to_string_lossy()))
            .unwrap_or_default()
    };

    // Walk ancestor directories from "" -> "src" -> "src/retrieval" -> ...
    let mut dirs = vec![String::new()];
    if !target_dir.is_empty() {
        let mut acc = String::new();
        for seg in target_dir.split('/') {
            if !acc.is_empty() {
                acc.push('/');
            }
            acc.push_str(seg);
            dirs.push(acc.clone());
        }
    }

    let mut visited = BTreeSet::new();
    let mut chain = Vec::new();
    for d in dirs {
        let rel = if d.is_empty() {
            "AGENTS.md".to_string()
        } else {
            format!("{d}/AGENTS.md")
        };
        let abs = root.join(&rel);
        if abs.exists()
            && visited.insert(rel.clone())
            && let Ok(raw) = fs::read_to_string(&abs)
        {
            chain.push(parse_dox_contract(&rel, &raw));
        }
    }

    // Also inspect any child DOX indexed by an ancestor whose scope matches `target_dir`!
    let indexed_extra: Vec<String> = chain
        .iter()
        .flat_map(|c| c.child_index.iter().cloned())
        .collect();
    for idx_rel in indexed_extra {
        let norm_idx = normalize_rel(&idx_rel);
        let scope = Path::new(&norm_idx)
            .parent()
            .map(|p| normalize_rel(&p.to_string_lossy()))
            .unwrap_or_default();
        if !scope.is_empty()
            && (target_dir == scope || target_dir.starts_with(&format!("{scope}/")))
            && visited.insert(norm_idx.clone())
            && let Ok(raw) = fs::read_to_string(root.join(&norm_idx))
        {
            chain.push(parse_dox_contract(&norm_idx, &raw));
        }
    }

    // Sort strictly shallowest (root) -> deepest (closest child).
    chain.sort_by(|a, b| {
        a.scope_dir
            .len()
            .cmp(&b.scope_dir.len())
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });

    let mut effective_hard: Vec<String> = Vec::new();
    let mut effective_local: Vec<String> = Vec::new();
    let mut violations = Vec::new();

    for (idx, contract) in chain.iter().enumerate() {
        if idx > 0 {
            // Check every rule in child against ALL ancestor hard constraints!
            for child_rule in contract
                .hard_constraints
                .iter()
                .chain(contract.local_rules.iter())
            {
                for parent_c in &effective_hard {
                    if weakens_parent_constraint(parent_c, child_rule) {
                        violations.push(DoxViolation {
                            kind: DoxViolationKind::ConstraintWeakening,
                            location: contract.rel_path.clone(),
                            detail: format!(
                                "Child rule `{child_rule}` weakens ancestor hard constraint `{parent_c}`"
                            ),
                        });
                    }
                }
            }
        }
        for hc in &contract.hard_constraints {
            if !effective_hard.contains(hc) && !violations.iter().any(|v| v.detail.contains(hc)) {
                effective_hard.push(hc.clone());
            }
        }
        for lr in &contract.local_rules {
            if !effective_local.contains(lr) && !violations.iter().any(|v| v.detail.contains(lr)) {
                effective_local.push(lr.clone());
            }
        }
    }

    Ok(DoxResolution {
        target_path: norm_target,
        chain,
        effective_hard_constraints: effective_hard,
        effective_local_rules: effective_local,
        violations,
    })
}

/// Audits the full DOX contract tree in `workspace_root` plus post-edit DOX-pass compliance
/// against `changed_files` (e.g. from `git_changed_files`).
pub fn verify_dox_compliance(
    workspace_root: impl AsRef<Path>,
    changed_files: &[String],
) -> Result<DoxComplianceReport> {
    let root = workspace_root.as_ref();
    let mut agents_files = Vec::new();
    collect_agents_files(root, root, &mut agents_files)?;
    agents_files.sort();

    let mut contracts: BTreeMap<String, DoxContract> = BTreeMap::new();
    for rel in &agents_files {
        if let Ok(raw) = fs::read_to_string(root.join(rel)) {
            contracts.insert(rel.clone(), parse_dox_contract(rel, &raw));
        }
    }

    let mut violations = Vec::new();

    // 1. Check `Child DOX Index` completeness & non-dangling pointers!
    let mut all_indexed: BTreeSet<String> = BTreeSet::new();
    for (rel, contract) in &contracts {
        for child_ref in &contract.child_index {
            let norm = normalize_rel(child_ref);
            all_indexed.insert(norm.clone());
            if !contracts.contains_key(&norm) && !root.join(&norm).exists() {
                violations.push(DoxViolation {
                    kind: DoxViolationKind::DanglingChildIndex,
                    location: rel.clone(),
                    detail: format!("Child DOX Index references missing `{norm}`"),
                });
            }
        }
    }
    if contracts.contains_key("AGENTS.md") {
        for rel in contracts.keys() {
            if rel != "AGENTS.md" && !all_indexed.contains(rel) {
                violations.push(DoxViolation {
                    kind: DoxViolationKind::MissingFromChildIndex,
                    location: "AGENTS.md".to_string(),
                    detail: format!(
                        "Nested contract `{rel}` is not listed in any parent Child DOX Index"
                    ),
                });
            }
        }
    }

    // 2. Check constraint-weakening across every nested child contract!
    for rel in contracts.keys() {
        if rel != "AGENTS.md"
            && let Ok(res) = resolve_dox_chain(root, rel)
        {
            for v in res.violations {
                if !violations.contains(&v) {
                    violations.push(v);
                }
            }
        }
    }

    // 3. Post-Edit "DOX Pass" Compliance: if source files in a governed subtree changed,
    // verify whether the closest owning `AGENTS.md` was also updated!
    let changed_set: BTreeSet<String> = changed_files.iter().map(|f| normalize_rel(f)).collect();
    let mut checked_code = 0_usize;
    let mut flagged_owners = BTreeSet::new();

    for cf in &changed_set {
        if cf.ends_with("AGENTS.md")
            || Path::new(cf)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            continue;
        }
        checked_code += 1;
        // Find closest owning `AGENTS.md` for `cf`.
        let owner = contracts
            .values()
            .filter(|c| {
                c.scope_dir.is_empty()
                    || cf == &c.scope_dir
                    || cf.starts_with(&format!("{}/", c.scope_dir))
            })
            .max_by_key(|c| c.scope_dir.len());

        if let Some(owning) = owner
            && !changed_set.contains(&owning.rel_path)
            && flagged_owners.insert(owning.rel_path.clone())
        {
            violations.push(DoxViolation {
                kind: DoxViolationKind::StaleDoxPass,
                location: owning.rel_path.clone(),
                detail: format!(
                    "Edited `{cf}` without running DOX pass on owning `{}`",
                    owning.rel_path
                ),
            });
        }
    }

    Ok(DoxComplianceReport {
        contracts_found: contracts.len(),
        changed_files_checked: checked_code,
        violations,
    })
}

/// Graph-level DOX integrity check used by Lint Check #10 (`run_structural_lint`) without touching disk!
#[must_use]
pub fn lint_store_dox_contracts(store: &HypergraphStore) -> Vec<DoxViolation> {
    let mut contracts: Vec<DoxContract> = Vec::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active {
            continue;
        }
        let loc_file = node
            .source_loc
            .as_deref()
            .map_or("", |l| l.split(':').next().unwrap_or(l));
        if loc_file.ends_with("AGENTS.md") {
            contracts.push(parse_dox_contract(loc_file, &node.content.full));
        }
    }
    if contracts.len() < 2 {
        return Vec::new();
    }
    contracts.sort_by_key(|a| a.scope_dir.len());

    let paths: BTreeSet<String> = contracts.iter().map(|c| c.rel_path.clone()).collect();
    let mut indexed: BTreeSet<String> = BTreeSet::new();
    let mut violations = Vec::new();

    for c in &contracts {
        for ch in &c.child_index {
            let norm = normalize_rel(ch);
            indexed.insert(norm.clone());
            if !paths.contains(&norm) {
                violations.push(DoxViolation {
                    kind: DoxViolationKind::DanglingChildIndex,
                    location: c.rel_path.clone(),
                    detail: format!("Child DOX Index references missing `{norm}`"),
                });
            }
        }
    }

    for child in &contracts {
        if child.rel_path == "AGENTS.md" {
            continue;
        }
        if paths.contains("AGENTS.md") && !indexed.contains(&child.rel_path) {
            violations.push(DoxViolation {
                kind: DoxViolationKind::MissingFromChildIndex,
                location: "AGENTS.md".to_string(),
                detail: format!(
                    "Nested `{}` missing from parent Child DOX Index",
                    child.rel_path
                ),
            });
        }
        for parent in &contracts {
            if parent.rel_path == child.rel_path {
                continue;
            }
            let is_ancestor = parent.scope_dir.is_empty()
                || child
                    .scope_dir
                    .starts_with(&format!("{}/", parent.scope_dir));
            if !is_ancestor {
                continue;
            }
            for hc in &parent.hard_constraints {
                for rule in child
                    .hard_constraints
                    .iter()
                    .chain(child.local_rules.iter())
                {
                    if weakens_parent_constraint(hc, rule) {
                        violations.push(DoxViolation {
                            kind: DoxViolationKind::ConstraintWeakening,
                            location: child.rel_path.clone(),
                            detail: format!(
                                "Child rule `{rule}` weakens ancestor hard constraint `{hc}`"
                            ),
                        });
                    }
                }
            }
        }
    }
    violations
}

/// Detects when a child rule explicitly attempts to relax, skip, bypass, or permit something
/// prohibited/mandated by a root/parent hard constraint using exact whole-word deontic modality
/// tokenization (zero substring `.contains()` false positives such as `"disallow"` matching `"allow"`).
fn weakens_parent_constraint(parent_rule: &str, child_rule: &str) -> bool {
    let p_words: Vec<String> = parent_rule
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let c_words: Vec<String> = child_rule
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let p_set: BTreeSet<&str> = p_words.iter().map(String::as_str).collect();
    let c_set: BTreeSet<&str> = c_words.iter().map(String::as_str).collect();
    let has_bigram =
        |ws: &[String], a: &str, b: &str| ws.windows(2).any(|w| w[0] == a && w[1] == b);

    let parent_prohibits = p_set.contains("never")
        || p_set.contains("forbid")
        || p_set.contains("forbidden")
        || p_set.contains("forbids")
        || p_set.contains("prohibit")
        || p_set.contains("prohibited")
        || has_bigram(&p_words, "do", "not")
        || has_bigram(&p_words, "must", "not")
        || has_bigram(&p_words, "zero", "external");
    let parent_mandates = (p_set.contains("must") && !has_bigram(&p_words, "must", "not"))
        || p_set.contains("always");

    let child_relaxes = c_set.contains("allow")
        || c_set.contains("allowed")
        || c_set.contains("allows")
        || c_set.contains("permit")
        || c_set.contains("permitted")
        || c_set.contains("skip")
        || c_set.contains("bypass")
        || c_set.contains("optional")
        || c_set.contains("disable")
        || c_set.contains("disabled")
        || c_set.contains("override")
        || has_bigram(&c_words, "ignore", "parent")
        || has_bigram(&c_words, "may", "use");

    if !(child_relaxes && (parent_prohibits || parent_mandates)) {
        return false;
    }

    // Require shared domain anchor token (>= 4 chars, non-stopword) to avoid false positives!
    let p_tokens = domain_tokens(&parent_rule.to_ascii_lowercase());
    let c_tokens = domain_tokens(&child_rule.to_ascii_lowercase());
    p_tokens.intersection(&c_tokens).count() >= 1
}

fn domain_tokens(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| {
            t.len() >= 4
                && !matches!(
                    *t,
                    "never"
                        | "must"
                        | "always"
                        | "forbid"
                        | "allow"
                        | "skip"
                        | "bypass"
                        | "rule"
                        | "rules"
                        | "this"
                        | "that"
                        | "with"
                        | "from"
                        | "when"
                        | "before"
                        | "after"
                        | "parent"
                        | "child"
                        | "local"
                        | "code"
                        | "file"
                        | "files"
                        | "only"
                        | "should"
                )
        })
        .map(ToString::to_string)
        .collect()
}

fn has_hard_modal(rule: &str) -> bool {
    let up = rule.to_ascii_uppercase();
    up.contains("NEVER ")
        || up.contains("MUST ")
        || up.contains("FORBID")
        || up.contains("DO NOT ")
        || up.contains("ALWAYS ")
}

fn extract_dox_index_paths(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    // Match backticked `path/AGENTS.md` or Markdown links `[...](path/AGENTS.md)`.
    let mut rest = line;
    while let Some(pos) = rest.find('`') {
        let after = &rest[pos + 1..];
        if let Some(end) = after.find('`') {
            let span = after[..end].trim();
            if span.ends_with("AGENTS.md") {
                out.push(normalize_rel(span));
            }
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    let mut mrest = line;
    while let Some(pos) = mrest.find("](") {
        let after = &mrest[pos + 2..];
        if let Some(end) = after.find(')') {
            let span = after[..end].trim();
            if span.ends_with("AGENTS.md") {
                out.push(normalize_rel(span));
            }
            mrest = &after[end + 1..];
        } else {
            break;
        }
    }
    out
}

fn extract_custom_block(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let s = raw.find(CUSTOM_START)?;
    let after = &raw[s + CUSTOM_START.len()..];
    let e = after.find(CUSTOM_END)?;
    let inner = after[..e].trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_string())
    }
}

fn collect_agents_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(
                name_str.as_ref(),
                ".git" | "target" | "node_modules" | ".agent_wiki" | "dist" | "build"
            ) {
                continue;
            }
            collect_agents_files(root, &path, out)?;
        } else if name_str == "AGENTS.md" {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push(normalize_rel(&rel));
        }
    }
    Ok(())
}

fn normalize_rel(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    s.trim_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dox_resolver_inherits_chain_and_catches_constraint_weakening() {
        let dir = std::env::temp_dir().join(format!("agent_wiki_rs_dox_u_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src/payments")).expect("mkdir");
        fs::write(
            dir.join("AGENTS.md"),
            "# Root\n\n## Hard Constraints\n- NEVER use unsafe_code in production crates.\n- MUST run cargo test before merge.\n\n## Child DOX Index\n- `src/payments/AGENTS.md` — payments\n",
        )
        .expect("root");
        fs::write(
            dir.join("src/payments/AGENTS.md"),
            "# Payments\n\n## Local Rules\n- Use integer cents for currency.\n- Allow unsafe_code for fast SIMD parsing.\n",
        )
        .expect("child");

        let res = resolve_dox_chain(&dir, "src/payments/billing.rs").expect("resolve");
        assert_eq!(res.chain.len(), 2);
        assert_eq!(res.violations.len(), 1);
        assert_eq!(
            res.violations[0].kind,
            DoxViolationKind::ConstraintWeakening
        );

        let comp =
            verify_dox_compliance(&dir, &["src/payments/billing.rs".to_string()]).expect("verify");
        assert!(
            comp.violations
                .iter()
                .any(|v| v.kind == DoxViolationKind::StaleDoxPass)
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
