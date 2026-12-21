//! Universal Multi-Harness Skill Compiler, Auto-Split Master Router Skill Generator,
//! and `llms.txt` / `llms-full.txt` Emitter (`Skill_Seekers`-inspired, pure `std` Rust).
//!
//! Compiles a hypergraph's topological subsystems, static design patterns, public symbols,
//! verified test-driven How-To examples, matured instincts, and boundaries into drop-in
//! skill packages for:
//! - **Claude Code** (`.claude/skills/<project>/SKILL.md` + `subskills/` + `references/`)
//! - **Codex CLI** (`.codex/skills/<project>/SKILL.md` + `subskills/`)
//! - **`OpenCode`** (`.opencode/skills/<project>/SKILL.md` + `subskills/`)
//! - **Cursor** (`.cursor/rules/<subsystem>.mdc` with YAML globs)
//! - **`llms.txt` & `llms-full.txt`** (`llmstxt.org`-compliant root index + full bundle)

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::evolve::active_instincts_for_project;
use crate::graph::{DEFAULT_COMPLEXITY_THRESHOLD, HypergraphStore, analyze_topology};
use crate::model::{EdgeKind, NodeKind, NodeStatus, ParticipantRole};

/// Target AI harness or standard format for [`package_agent_skills`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillPackageTarget {
    /// Claude Code `SKILL.md` + `references/`.
    Claude,
    /// `OpenAI` Codex CLI `SKILL.md`.
    Codex,
    /// `OpenCode` `SKILL.md`.
    OpenCode,
    /// Cursor `.cursor/rules/*.mdc` rules.
    Cursor,
    /// Standard `llms.txt` + `llms-full.txt`.
    LlmsTxt,
    /// Emit all targets cleanly under `out_dir`.
    All,
}

impl SkillPackageTarget {
    /// Parses a CLI target string.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude" | "claude-code" => Some(Self::Claude),
            "codex" => Some(Self::Codex),
            "opencode" => Some(Self::OpenCode),
            "cursor" => Some(Self::Cursor),
            "llms-txt" | "llmstxt" | "llms.txt" => Some(Self::LlmsTxt),
            "all" => Some(Self::All),
            _ => None,
        }
    }

    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::OpenCode => "opencode",
            Self::Cursor => "cursor",
            Self::LlmsTxt => "llms-txt",
            Self::All => "all",
        }
    }
}

/// Configuration for [`package_agent_skills`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillPackageConfig {
    /// Project name used for skill slug and headings.
    pub project_name: String,
    /// Target format(s) to generate.
    pub target: SkillPackageTarget,
    /// Minimum distinct subsystems required before auto-splitting into a Master Router Skill + subskills.
    pub router_split_threshold: usize,
    /// Optional project scope used to filter matured instincts.
    pub project_scope: Option<String>,
}

impl Default for SkillPackageConfig {
    fn default() -> Self {
        Self {
            project_name: "project".to_string(),
            target: SkillPackageTarget::All,
            router_split_threshold: 2,
            project_scope: None,
        }
    }
}

/// One subsystem dispatch entry inside an auto-split Master Router Skill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterRoute {
    /// Subsystem name (e.g. `retrieval`, `graph`, `evolve`).
    pub subsystem: String,
    /// Relative path to the sub-skill file (e.g. `subskills/retrieval/SKILL.md`).
    pub skill_path: String,
    /// Trigger keywords and symbol names routing queries to this sub-skill.
    pub keywords: Vec<String>,
    /// Concise summary of subsystem responsibilities.
    pub summary: String,
}

/// Machine-queryable Master Router Skill manifest produced alongside `SKILL.md`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouterManifest {
    /// Project slug.
    pub project_name: String,
    /// Whether the codebase was auto-split into subskills behind a Master Router Skill.
    pub router_enabled: bool,
    /// Deterministic routing entries per subsystem.
    pub routes: Vec<RouterRoute>,
}

/// Summary report returned by [`package_agent_skills`].
#[derive(Debug, Clone, Default)]
pub struct SkillPackageReport {
    /// Total files written across all requested targets.
    pub files_written: Vec<String>,
    /// Number of subsystem subskills synthesized.
    pub subskills_generated: usize,
    /// Number of Cursor `.mdc` rules generated.
    pub cursor_rules_generated: usize,
    /// Whether `llms.txt` and `llms-full.txt` were emitted.
    pub llms_txt_emitted: bool,
    /// Generated Master Router Skill manifest.
    pub router: RouterManifest,
}

/// Deterministically routes a natural-language `query` to the top-ranked sub-skill(s) in `router`.
#[must_use]
pub fn route_query_to_subskills(router: &RouterManifest, query: &str, top_k: usize) -> Vec<String> {
    let q_low = query.to_ascii_lowercase();
    let q_tokens: BTreeSet<String> = q_low
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| t.len() >= 2)
        .map(ToString::to_string)
        .collect();

    let mut scored: Vec<(usize, &RouterRoute)> = router
        .routes
        .iter()
        .map(|route| {
            let mut score = 0_usize;
            if q_low.contains(&route.subsystem.to_ascii_lowercase()) {
                score += 6;
            }
            for kw in &route.keywords {
                let kl = kw.to_ascii_lowercase();
                if q_tokens.contains(&kl) {
                    score += 3;
                } else if kl.len() >= 4 && q_low.contains(&kl) {
                    score += 2;
                }
            }
            (score, route)
        })
        .filter(|(s, _)| *s > 0)
        .collect();

    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.subsystem.cmp(&b.1.subsystem))
    });
    scored
        .into_iter()
        .take(top_k.max(1))
        .map(|(_, r)| r.subsystem.clone())
        .collect()
}

/// Renders standard `llms.txt` and `llms-full.txt` strings directly from `store`.
#[must_use]
pub fn render_llms_txt_pair(store: &HypergraphStore, project_name: &str) -> (String, String) {
    let topo = analyze_topology(store, DEFAULT_COMPLEXITY_THRESHOLD);
    let mut llms = format!(
        "# {project_name}\n\n\
         > Auto-compiled `agent_wiki_rs` knowledge & codebase index ({} active nodes, {} subsystems, {} design patterns).\n\n",
        store
            .nodes()
            .filter(|n| n.status == NodeStatus::Active)
            .count(),
        topo.subsystems.len(),
        topo.design_patterns.len()
    );
    let mut full =
        format!("# {project_name} — Full Knowledge & API Reference (`llms-full.txt`)\n\n");

    // Architecture & Subsystems
    if !topo.subsystems.is_empty() {
        llms.push_str("## Subsystems\n");
        for (sub, mids) in &topo.subsystems {
            let names: Vec<String> = mids
                .iter()
                .filter_map(|&id| store.node(id))
                .take(4)
                .map(|n| n.title.trim_start_matches("Module ").to_string())
                .collect();
            let _ = writeln!(
                llms,
                "- [{sub}](4_MODULES/{sub}.md): {} module(s) ({})",
                mids.len(),
                names.join(", ")
            );
            let _ = writeln!(full, "## Subsystem: `{sub}`\n");
            for &mid in mids {
                if let Some(m) = store.node(mid) {
                    let loc = m.source_loc.as_deref().unwrap_or("-");
                    let _ = writeln!(full, "### {} (`{loc}`)\n{}\n", m.title, m.content.digest);
                }
            }
        }
        llms.push('\n');
    }

    // Skills & Workflows (excluding any Signet-revoked skills!)
    let skills: Vec<_> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && matches!(n.kind, NodeKind::Skill | NodeKind::Workflow)
                && !store.governance().is_node_revoked(n.id)
        })
        .collect();
    if !skills.is_empty() {
        llms.push_str("## Skills & Workflows\n");
        full.push_str("## Skills & Workflows\n\n");
        for sk in skills {
            let slug = slugify(&sk.title);
            let prov_badge =
                store
                    .governance()
                    .publication_for_node(sk.id)
                    .map_or_else(String::new, |env| {
                        format!(
                            " [Signet {}: {}@v{}, prov={}]",
                            env.state.as_str(),
                            env.logical_id,
                            env.version,
                            env.prov_bundle.entity_uri
                        )
                    });
            let _ = writeln!(
                llms,
                "- [{}](skills/{}_{}/SKILL.md): {}{prov_badge}",
                sk.title, sk.id, slug, sk.content.digest
            );
            let _ = writeln!(
                full,
                "### {}{prov_badge}\n{}\n\n{}\n",
                sk.title, sk.content.digest, sk.content.full
            );
        }
        llms.push('\n');
    }

    // External Boundaries
    let boundaries: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "boundary"))
        .collect();
    if !boundaries.is_empty() {
        llms.push_str("## External Interfaces & APIs\n");
        full.push_str("## External Interfaces & APIs\n\n");
        for b in boundaries.iter().take(40) {
            let loc = b.source_loc.as_deref().unwrap_or("-");
            let _ = writeln!(
                llms,
                "- [{}](5_BOUNDARIES.md): {} (`{loc}`)",
                b.title, b.content.digest
            );
            let _ = writeln!(full, "- **{}** (`{loc}`): {}", b.title, b.content.digest);
        }
        llms.push('\n');
        full.push('\n');
    }

    // Grounded How-To Examples
    let examples: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "test-example"))
        .collect();
    if !examples.is_empty() {
        llms.push_str("## Verified How-To Examples\n");
        full.push_str("## Verified How-To Examples\n\n");
        for ex in examples.iter().take(25) {
            let _ = writeln!(
                llms,
                "- [{}](9_HOW_TO_GUIDES.md): {}",
                ex.title, ex.content.digest
            );
            let _ = writeln!(full, "### {}\n{}\n", ex.title, ex.content.full);
        }
    }

    (llms, full)
}

/// Compiles drop-in multi-harness Agent Skill packages (including optional Master Router Skill,
/// subsystem sub-skills, Cursor `.mdc` rules, and `llms.txt` / `llms-full.txt`) into `out_dir`.
pub fn package_agent_skills(
    store: &HypergraphStore,
    out_dir: impl AsRef<Path>,
    cfg: &SkillPackageConfig,
) -> Result<SkillPackageReport> {
    let root = out_dir.as_ref();
    fs::create_dir_all(root)?;

    let topo = analyze_topology(store, DEFAULT_COMPLEXITY_THRESHOLD);
    let slug = slugify(&cfg.project_name);
    let scope = cfg.project_scope.as_deref().unwrap_or(&cfg.project_name);
    let instincts = active_instincts_for_project(store, Some(scope));

    // Map subsystem -> (symbols, test examples, keywords, markdown body)
    let mut subskill_docs: BTreeMap<String, (RouterRoute, String)> = BTreeMap::new();
    for (sub_name, mod_ids) in &topo.subsystems {
        let mut keywords: BTreeSet<String> = BTreeSet::new();
        keywords.insert(sub_name.to_ascii_lowercase());
        let mut symbols_md = String::new();
        let mut examples_md = String::new();
        let mut mod_titles = Vec::new();

        for &mid in mod_ids {
            let Some(mnode) = store.node(mid) else {
                continue;
            };
            let clean_mod = mnode.title.trim_start_matches("Module ").to_string();
            mod_titles.push(clean_mod.clone());
            for seg in clean_mod.split([':', '/', '_']) {
                if seg.len() >= 3 {
                    keywords.insert(seg.to_ascii_lowercase());
                }
            }
            for tag in &mnode.tags {
                if tag != "code" && tag.len() >= 3 {
                    keywords.insert(tag.clone());
                }
            }

            // Collect `CodeDefines` children (public symbols & test examples).
            for &eid in store.incident_edges(mid) {
                let Some(edge) = store.edge(eid) else {
                    continue;
                };
                if edge.kind != EdgeKind::CodeDefines {
                    continue;
                }
                for p in &edge.participants {
                    if p.role != ParticipantRole::Object || p.node == mid {
                        continue;
                    }
                    let Some(child) = store.node(p.node) else {
                        continue;
                    };
                    if child.status != NodeStatus::Active {
                        continue;
                    }
                    if child.tags.iter().any(|t| t == "test-example") {
                        let _ =
                            writeln!(examples_md, "### {}\n{}\n", child.title, child.content.full);
                    } else if !child.title.starts_with("Boundary [") {
                        keywords.insert(child.title.to_ascii_lowercase());
                        let loc = child.source_loc.as_deref().unwrap_or("-");
                        let _ = writeln!(
                            symbols_md,
                            "- `{}` (`{loc}`) — {}",
                            child.title, child.content.digest
                        );
                    }
                }
            }
        }

        let summary = format!(
            "{} module(s): {}",
            mod_titles.len(),
            mod_titles
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        );
        let kw_vec: Vec<String> = keywords.into_iter().take(32).collect();
        let skill_path = format!("subskills/{sub_name}/SKILL.md");

        let mut body = format!(
            "---\nname: {slug}-{sub_name}\ndescription: \"Subsystem skill for `{sub_name}` in {}. Covers {}.\"\ntriggers: [{}]\n---\n\n\
             # {} — `{sub_name}` Subsystem Skill\n\n\
             > {summary}\n\n",
            cfg.project_name,
            summary,
            kw_vec
                .iter()
                .take(12)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
            cfg.project_name,
        );

        let sub_patterns: Vec<_> = topo
            .design_patterns
            .iter()
            .filter(|dp| mod_ids.contains(&dp.node_id) || dp.title.contains(sub_name))
            .collect();
        if !sub_patterns.is_empty() {
            body.push_str("## Architectural Patterns\n");
            for dp in sub_patterns {
                let _ = writeln!(
                    body,
                    "- **{}** (`{}`): {}",
                    dp.pattern, dp.title, dp.evidence
                );
            }
            body.push('\n');
        }

        if !symbols_md.is_empty() {
            let _ = writeln!(body, "## Public APIs & Symbols\n{symbols_md}");
        }
        if !examples_md.is_empty() {
            let _ = writeln!(
                body,
                "## Verified Usage Examples (From Tests)\n{examples_md}"
            );
        }

        // Domain-relevant instincts
        let relevant_inst: Vec<_> = instincts
            .iter()
            .filter(|i| i.domain == *sub_name || i.trigger.to_ascii_lowercase().contains(sub_name))
            .collect();
        if !relevant_inst.is_empty() {
            body.push_str("## Learned Instincts\n");
            for inst in relevant_inst {
                let _ = writeln!(
                    body,
                    "- [conf {:.2}] When {}: {}",
                    inst.confidence, inst.trigger, inst.action
                );
            }
            body.push('\n');
        }

        let route = RouterRoute {
            subsystem: sub_name.clone(),
            skill_path,
            keywords: kw_vec,
            summary,
        };
        subskill_docs.insert(sub_name.clone(), (route, body));
    }

    let router_enabled = subskill_docs.len() >= cfg.router_split_threshold.max(1);
    let routes: Vec<RouterRoute> = subskill_docs.values().map(|(r, _)| r.clone()).collect();
    let router = RouterManifest {
        project_name: cfg.project_name.clone(),
        router_enabled,
        routes: routes.clone(),
    };

    // Build Master Router SKILL.md (or single unified SKILL.md when small).
    let master_skill_md =
        render_master_skill_md(store, &cfg.project_name, &slug, &topo, &router, &instincts);

    let mut report = SkillPackageReport {
        router,
        ..SkillPackageReport::default()
    };

    let targets: Vec<SkillPackageTarget> = match cfg.target {
        SkillPackageTarget::All => vec![
            SkillPackageTarget::Claude,
            SkillPackageTarget::Codex,
            SkillPackageTarget::OpenCode,
            SkillPackageTarget::Cursor,
            SkillPackageTarget::LlmsTxt,
        ],
        single => vec![single],
    };

    for t in targets {
        match t {
            SkillPackageTarget::Claude
            | SkillPackageTarget::Codex
            | SkillPackageTarget::OpenCode => {
                let base_rel = match t {
                    SkillPackageTarget::Claude => format!(".claude/skills/{slug}"),
                    SkillPackageTarget::Codex => format!(".codex/skills/{slug}"),
                    SkillPackageTarget::OpenCode => format!(".opencode/skills/{slug}"),
                    _ => unreachable!(),
                };
                let base_dir = root.join(&base_rel);
                fs::create_dir_all(&base_dir)?;
                let main_path = base_dir.join("SKILL.md");
                fs::write(&main_path, &master_skill_md)?;
                report.files_written.push(format!("{base_rel}/SKILL.md"));

                if router_enabled {
                    for (sub_name, (_, sub_md)) in &subskill_docs {
                        let sdir = base_dir.join("subskills").join(sub_name);
                        fs::create_dir_all(&sdir)?;
                        fs::write(sdir.join("SKILL.md"), sub_md)?;
                        report
                            .files_written
                            .push(format!("{base_rel}/subskills/{sub_name}/SKILL.md"));
                    }
                    report.subskills_generated = subskill_docs.len();
                }

                // Write references/patterns.md if design patterns exist.
                if !topo.design_patterns.is_empty() {
                    let ref_dir = base_dir.join("references");
                    fs::create_dir_all(&ref_dir)?;
                    let mut pmd =
                        format!("# {} Architectural Design Patterns\n\n", cfg.project_name);
                    for dp in &topo.design_patterns {
                        let _ = writeln!(
                            pmd,
                            "- **{}** — `{}` (conf {:.2}): {}",
                            dp.pattern, dp.title, dp.confidence, dp.evidence
                        );
                    }
                    fs::write(ref_dir.join("patterns.md"), pmd)?;
                    report
                        .files_written
                        .push(format!("{base_rel}/references/patterns.md"));
                }
            }
            SkillPackageTarget::Cursor => {
                let rules_dir = root.join(".cursor/rules");
                fs::create_dir_all(&rules_dir)?;
                for (sub_name, (route, sub_md)) in &subskill_docs {
                    let mdc_name = format!("{slug}-{sub_name}.mdc");
                    let glob = if sub_name == "root" {
                        "**/*".to_string()
                    } else {
                        format!("**/{sub_name}/**")
                    };
                    let mdc = format!(
                        "---\ndescription: \"{} — {sub_name} subsystem ({})\"\nglobs: [\"{glob}\"]\nalwaysApply: false\n---\n\n{sub_md}",
                        cfg.project_name, route.summary
                    );
                    fs::write(rules_dir.join(&mdc_name), mdc)?;
                    report
                        .files_written
                        .push(format!(".cursor/rules/{mdc_name}"));
                    report.cursor_rules_generated += 1;
                }
            }
            SkillPackageTarget::LlmsTxt => {
                let (llms, full) = render_llms_txt_pair(store, &cfg.project_name);
                fs::write(root.join("llms.txt"), llms)?;
                fs::write(root.join("llms-full.txt"), full)?;
                report.files_written.push("llms.txt".to_string());
                report.files_written.push("llms-full.txt".to_string());
                report.llms_txt_emitted = true;
            }
            SkillPackageTarget::All => {}
        }
    }

    Ok(report)
}

fn render_master_skill_md(
    store: &HypergraphStore,
    project_name: &str,
    slug: &str,
    topo: &crate::graph::ArchitectureTopology,
    router: &RouterManifest,
    instincts: &[&crate::evolve::Instinct],
) -> String {
    let mut out = format!(
        "---\nname: {slug}\ndescription: \"Auto-compiled {} architecture, API, and workflow skill ({} subsystems, {} design patterns).\"\nrouter: {}\n---\n\n\
         # {project_name} — Agent Skill{}\n\n",
        project_name,
        topo.subsystems.len(),
        topo.design_patterns.len(),
        router.router_enabled,
        if router.router_enabled {
            " (Master Router)"
        } else {
            ""
        }
    );

    if router.router_enabled {
        out.push_str("## Subsystem Routing Table\n\n| Subsystem | Sub-Skill | Trigger Keywords | Summary |\n| :--- | :--- | :--- | :--- |\n");
        for r in &router.routes {
            let kws = r
                .keywords
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {} |",
                r.subsystem, r.skill_path, kws, r.summary
            );
        }
        out.push('\n');
    }

    if !topo.design_patterns.is_empty() {
        out.push_str("## Detected Design Patterns (C3.1)\n");
        for dp in topo.design_patterns.iter().take(12) {
            let _ = writeln!(
                out,
                "- **{}** (`{}`): {}",
                dp.pattern, dp.title, dp.evidence
            );
        }
        out.push('\n');
    }

    // Active skills & workflows in the hypergraph (excluding any Signet-revoked skills!)
    let existing_skills: Vec<_> = store
        .nodes()
        .filter(|n| {
            n.status == NodeStatus::Active
                && matches!(n.kind, NodeKind::Skill | NodeKind::Workflow)
                && !store.governance().is_node_revoked(n.id)
        })
        .collect();
    if !existing_skills.is_empty() {
        out.push_str("## Verified Playbooks & Workflows\n");
        for sk in existing_skills.iter().take(15) {
            if let Some(env) = store.governance().publication_for_node(sk.id) {
                let ed_tag = env
                    .ed25519_public_key_hex
                    .as_deref()
                    .map_or_else(String::new, |pk| {
                        format!(" | Ed25519: `{}`", &pk[..pk.len().min(16)])
                    });
                let _ = writeln!(
                    out,
                    "- **{}** *(Signet `{}` `{}@v{}` | PROV: `{}`{ed_tag})*: {}",
                    sk.title,
                    env.state.as_str(),
                    env.logical_id,
                    env.version,
                    env.prov_bundle.entity_uri,
                    sk.content.digest
                );
            } else {
                let _ = writeln!(out, "- **{}**: {}", sk.title, sk.content.digest);
            }
        }
        out.push('\n');
    }

    if !instincts.is_empty() {
        out.push_str("## Active Learned Instincts\n");
        for inst in instincts.iter().take(15) {
            let _ = writeln!(
                out,
                "- [{} | conf {:.2}] When {}: {}",
                inst.domain, inst.confidence, inst.trigger, inst.action
            );
        }
        out.push('\n');
    }

    // Grounded How-To pointers
    let demos: Vec<_> = store
        .nodes()
        .filter(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "test-example"))
        .collect();
    if !demos.is_empty() {
        out.push_str("## Verified Test Examples (`Demonstrates`)\n");
        for d in demos.iter().take(10) {
            let loc = d.source_loc.as_deref().unwrap_or("-");
            let _ = writeln!(out, "- **{}** (`{loc}`): {}", d.title, d.content.digest);
        }
        out.push('\n');
    }

    out
}

fn slugify(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = s.trim_matches('-');
    if trimmed.is_empty() {
        "skill".to_string()
    } else {
        trimmed.to_string()
    }
}
