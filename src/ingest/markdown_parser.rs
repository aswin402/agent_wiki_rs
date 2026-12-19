//! Zero-dependency Markdown, YAML frontmatter, `SKILL.md`, `AGENTS.md`, and `[[wikilink]]` parser.

use std::collections::BTreeMap;
use std::path::Path;

use crate::model::{ClaimKey, NodeKind, SourceTrust};

/// Structured representation extracted from a single Markdown / `SKILL.md` / `AGENTS.md` / `OKF` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDoc {
    /// Classified node kind (`Skill`, `Workflow`, `WikiPage`, `RawSource`).
    pub kind: NodeKind,
    /// Inferred trust tier based on file role (`HumanSpec` for `AGENTS.md`/`CLAUDE.md`, etc.).
    pub trust: SourceTrust,
    /// Canonical title (frontmatter `name`/`title`, first H1 heading, or filename stem).
    pub title: String,
    /// Concise L1 digest (frontmatter `description` or lead paragraph).
    pub digest: String,
    /// Full body text without frontmatter.
    pub body: String,
    /// Normalized tags from frontmatter + directory path.
    pub tags: Vec<String>,
    /// Trigger phrases from frontmatter `triggers` or description.
    pub triggers: Vec<String>,
    /// Ordered workflow steps (from frontmatter `steps` or numbered list in workflow files).
    pub steps: Vec<String>,
    /// Prerequisite targets listed in frontmatter `requires`.
    pub requires: Vec<String>,
    /// Outgoing `[[wikilink]]` and relative Markdown link targets.
    pub links: Vec<String>,
    /// Inline structured claims (`- **Key:** value`) extracted from the document.
    pub inline_claims: Vec<(String, ClaimKey)>,
    /// Optional `OKF` external `resource:` URI (`bigquery://...`, `postgres://...`, `dashboard://...`).
    pub resource_uri: Option<String>,
    /// Optional `OKF` `type:` discriminator (`Concept`, `Metric`, `Policy`, `Table`, `Guide`).
    pub okf_type: Option<String>,
    /// Lossless forward-compatible custom YAML frontmatter keys (`OKF` `MUST NOT` drop unknown keys).
    pub extra_frontmatter: BTreeMap<String, String>,
}

/// Parses a Markdown document (with optional YAML frontmatter) into a [`ParsedDoc`].
#[must_use]
pub fn parse_markdown_doc(path: &Path, raw: &str) -> ParsedDoc {
    let (frontmatter, body) = split_frontmatter(raw);
    let fm = parse_simple_yaml(&frontmatter);

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("untitled.md");
    let lower_name = file_name.to_ascii_lowercase();
    let lower_path = path.to_string_lossy().to_ascii_lowercase();

    let okf_type = fm
        .get("type")
        .map(|s| strip_quotes(s).to_string())
        .filter(|s| !s.is_empty());
    let resource_uri = fm
        .get("resource")
        .map(|s| strip_quotes(s).to_string())
        .filter(|s| !s.is_empty());

    // Classify kind from frontmatter `kind`, `OKF` `type`, or canonical harness file conventions.
    let kind = if let Some(k) = fm.get("kind") {
        match k.trim().to_ascii_lowercase().as_str() {
            "skill" => NodeKind::Skill,
            "workflow" => NodeKind::Workflow,
            "raw" => NodeKind::RawSource,
            "entity" => NodeKind::Entity,
            "fact" => NodeKind::Fact,
            _ => NodeKind::WikiPage,
        }
    } else if let Some(ref ot) = okf_type {
        match ot.to_ascii_lowercase().as_str() {
            "skill" => NodeKind::Skill,
            "workflow" | "runbook" => NodeKind::Workflow,
            "entity" | "table" | "dataset" | "service" | "bigquery table" => NodeKind::Entity,
            "fact" | "claim" | "metric" => NodeKind::Fact,
            "raw" | "source" => NodeKind::RawSource,
            _ => NodeKind::WikiPage,
        }
    } else if lower_name == "skill.md"
        || lower_path.contains("/skills/")
        || lower_path.starts_with("skills/")
    {
        NodeKind::Skill
    } else if lower_path.contains("/workflows/") || lower_path.starts_with("workflows/") {
        NodeKind::Workflow
    } else if lower_path.contains("/raw/") || lower_path.starts_with("raw/") {
        NodeKind::RawSource
    } else {
        NodeKind::WikiPage
    };

    let generated_by = fm
        .get("generated.by")
        .or_else(|| fm.get("generated_by"))
        .map(|s| strip_quotes(s).to_ascii_lowercase());

    let trust = if let Some(t) = fm.get("trust") {
        match t.trim().to_ascii_lowercase().as_str() {
            "verified_test" => SourceTrust::VerifiedTest,
            "human_spec" => SourceTrust::HumanSpec,
            "agent_observed" => SourceTrust::AgentObserved,
            "agent_inferred" => SourceTrust::AgentInferred,
            "unverified" => SourceTrust::Unverified,
            _ => SourceTrust::CuratedWiki,
        }
    } else if let Some(ref gb) = generated_by {
        if gb.starts_with("verified") || gb.starts_with("test") {
            SourceTrust::VerifiedTest
        } else if gb.starts_with("human") {
            SourceTrust::HumanSpec
        } else if gb.starts_with("agent") {
            SourceTrust::AgentObserved
        } else {
            SourceTrust::CuratedWiki
        }
    } else if matches!(
        lower_name.as_str(),
        "agents.md" | "claude.md" | "skill.md" | "readme.md"
    ) {
        SourceTrust::HumanSpec
    } else {
        SourceTrust::CuratedWiki
    };

    // Title priority: frontmatter `title` / `name` -> first `# Heading` -> parent folder (for SKILL.md) / file stem.
    let title = fm
        .get("title")
        .or_else(|| fm.get("name"))
        .map(|s| strip_quotes(s).to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| extract_first_heading(body))
        .unwrap_or_else(|| {
            if lower_name == "skill.md" {
                path.parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("skill")
                    .to_string()
            } else {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("document")
                    .to_string()
            }
        });

    let digest = fm
        .get("description")
        .or_else(|| fm.get("summary"))
        .map(|s| strip_quotes(s).to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| extract_lead_summary(body));

    let mut tags = parse_yaml_list(fm.get("tags").map_or("", String::as_str));
    // Add meaningful directory component tags (skip generic folders).
    for comp in path.parent().into_iter().flat_map(Path::components) {
        let seg = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
        if seg.len() >= 2
            && !matches!(
                seg.as_str(),
                "." | ".." | "/" | "docs" | "wiki" | "skills" | "workflows" | "raw" | "src"
            )
            && !tags.contains(&seg)
        {
            tags.push(seg);
        }
    }
    if tags.len() > 8 {
        tags.truncate(8);
    }

    let mut triggers = parse_yaml_list(fm.get("triggers").map_or("", String::as_str));
    if triggers.is_empty() && kind.is_procedural() && !digest.is_empty() {
        triggers.push(digest.clone());
    }

    let mut steps = parse_yaml_list(fm.get("steps").map_or("", String::as_str));
    if steps.is_empty() && kind == NodeKind::Workflow {
        steps = extract_numbered_steps(body);
    }

    let requires = parse_yaml_list(fm.get("requires").map_or("", String::as_str));
    let links = extract_links(body);
    let scope = fm.get("scope").map_or("repo", |s| strip_quotes(s));
    let inline_claims = extract_inline_claims(&title, scope, body);

    // Preserve ALL unrecognized custom YAML frontmatter keys losslessly (OKF forward-compatibility!).
    let mut extra_frontmatter = BTreeMap::new();
    for (k, v) in &fm {
        let is_known = matches!(
            k.as_str(),
            "kind"
                | "type"
                | "trust"
                | "title"
                | "name"
                | "description"
                | "summary"
                | "tags"
                | "triggers"
                | "steps"
                | "requires"
                | "scope"
                | "resource"
                | "generated"
        );
        let cleaned = strip_quotes(v).to_string();
        if !is_known && !cleaned.is_empty() {
            extra_frontmatter.insert(k.clone(), cleaned);
        }
    }

    ParsedDoc {
        kind,
        trust,
        title,
        digest,
        body: body.trim().to_string(),
        tags,
        triggers,
        steps,
        requires,
        links,
        inline_claims,
        resource_uri,
        okf_type,
        extra_frontmatter,
    }
}

fn split_frontmatter(raw: &str) -> (String, &str) {
    let trimmed = raw.trim_start_matches('\u{feff}');
    if let Some(rest) = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
        && let Some(end_idx) = rest.find("\n---")
    {
        let fm = rest[..end_idx].to_string();
        let after = &rest[end_idx + 4..];
        let body = after.trim_start_matches(['\r', '\n']);
        return (fm, body);
    }
    (String::new(), trimmed)
}

fn parse_simple_yaml(fm: &str) -> BTreeMap<String, String> {
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    let mut current_parent: Option<String> = None;

    for line in fm.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let is_indented = line.starts_with(' ') || line.starts_with('\t');
        if let Some(item) = trimmed.strip_prefix("- ")
            && let Some(ref key) = current_parent
        {
            let entry = map.entry(key.clone()).or_default();
            if !entry.is_empty() {
                entry.push(',');
            }
            entry.push_str(strip_quotes(item.trim()));
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if is_indented && let Some(ref parent) = current_parent {
                if !val.is_empty() {
                    map.insert(format!("{parent}.{key}"), val.to_string());
                }
                continue;
            }
            if val.is_empty() || val == ">" || val == ">-" || val == "|" {
                current_parent = Some(key.clone());
                map.entry(key).or_default();
            } else {
                current_parent = None;
                map.insert(key, val.to_string());
            }
        }
    }
    map
}

fn parse_yaml_list(raw: &str) -> Vec<String> {
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    inner
        .split(',')
        .map(|s| strip_quotes(s.trim()).to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn strip_quotes(s: &str) -> &str {
    s.trim().trim_matches('"').trim_matches('\'').trim()
}

fn extract_first_heading(body: &str) -> Option<String> {
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("# ") {
            let t = rest.trim().trim_matches('`');
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn extract_lead_summary(body: &str) -> String {
    let mut buf = String::new();
    let mut in_code = false;
    for line in body.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code
            || t.is_empty()
            || t.starts_with('#')
            || t.starts_with('|')
            || t.starts_with("---")
        {
            if !buf.is_empty() && t.is_empty() {
                break;
            }
            continue;
        }
        let clean = t.trim_start_matches("> ").trim_start_matches("- ");
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(clean);
        if buf.len() >= 180 {
            break;
        }
    }
    if buf.len() > 220 {
        let truncated: String = buf.chars().take(217).collect();
        format!("{truncated}...")
    } else {
        buf
    }
}

fn extract_numbered_steps(body: &str) -> Vec<String> {
    let mut steps = Vec::new();
    for line in body.lines() {
        let t = line.trim();
        if let Some((num_part, rest)) = t.split_once(". ")
            && !num_part.is_empty()
            && num_part.bytes().all(|b| b.is_ascii_digit())
        {
            let step = rest.trim().trim_matches('`').to_string();
            if !step.is_empty() {
                steps.push(step);
            }
        }
    }
    steps
}

fn strip_code_regions(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut in_fence = false;
    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut in_inline_code = false;
        for ch in line.chars() {
            if ch == '`' {
                in_inline_code = !in_inline_code;
                out.push(' ');
            } else if !in_inline_code {
                out.push(ch);
            }
        }
        out.push('\n');
    }
    out
}

fn extract_links(body: &str) -> Vec<String> {
    let mut links = Vec::new();
    let prose = strip_code_regions(body);

    // 1. Obsidian / Karpathy-style `[[wikilink]]` or `[[target|alias]]` (ignoring code blocks/spans).
    let mut rest = prose.as_str();
    while let Some(start) = rest.find("[[") {
        let after = &rest[start + 2..];
        if let Some(end) = after.find("]]") {
            let raw_target = &after[..end];
            let target = raw_target.split('|').next().unwrap_or(raw_target).trim();
            if !target.is_empty() && !links.iter().any(|l| l == target) {
                links.push(target.to_string());
            }
            rest = &after[end + 2..];
        } else {
            break;
        }
    }

    // 2. Standard Markdown relative links `[label](path/to/file.md)`.
    let mut scan = prose.as_str();
    while let Some(mid) = scan.find("](") {
        let after = &scan[mid + 2..];
        if let Some(close) = after.find(')') {
            let target = after[..close].trim();
            let clean = target.split('#').next().unwrap_or(target);
            if !clean.is_empty()
                && !clean.starts_with("http://")
                && !clean.starts_with("https://")
                && !clean.starts_with("mailto:")
                && Path::new(clean).extension().is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("rs")
                })
                && !links.iter().any(|l| l == clean)
            {
                links.push(clean.to_string());
            }
            scan = &after[close + 1..];
        } else {
            break;
        }
    }

    links
}

/// Extracts concise structured key-value claims from Markdown specs (`- **Runtime:** rust`).
fn extract_inline_claims(doc_title: &str, scope: &str, body: &str) -> Vec<(String, ClaimKey)> {
    let mut claims = Vec::new();
    let subject = doc_title
        .split(['—', '-', ':'])
        .next()
        .unwrap_or(doc_title)
        .trim()
        .trim_matches('`')
        .to_ascii_lowercase();
    if subject.is_empty() {
        return claims;
    }

    for line in body.lines() {
        let t = line.trim();
        let Some(bullet) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) else {
            continue;
        };
        if let Some(after_bold) = bullet.strip_prefix("**")
            && let Some(end_bold) = after_bold.find("**")
        {
            let key_raw = after_bold[..end_bold].trim().trim_end_matches(':');
            let val_raw = after_bold[end_bold + 2..]
                .trim()
                .trim_start_matches(':')
                .trim()
                .trim_matches('`');
            if !key_raw.is_empty()
                && !val_raw.is_empty()
                && key_raw.len() <= 32
                && val_raw.len() <= 120
                && !val_raw.contains('\n')
            {
                let claim = ClaimKey::new(&subject, key_raw, scope, val_raw);
                let sentence = format!("{subject} {key_raw} is {val_raw}.");
                claims.push((sentence, claim));
            }
        }
    }
    claims.truncate(12);
    claims
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_skill_frontmatter_wikilinks_and_inline_claims() {
        let md = "---\nname: Rust Release Gate\ndescription: Run clippy and tests before shipping\ntags: [rust, ci]\ntriggers: [release, ship]\nrequires: [Cargo.toml]\n---\n\n# Rust Release Gate\n\n- **Toolchain:** rustc 1.99\n- **Linter:** clippy pedantic\n\nSee [[Architecture]] and [Benchmark Log](docs/BENCHMARK_LOG.md).\n";
        let doc = parse_markdown_doc(Path::new(".opencode/skills/release/SKILL.md"), md);
        assert_eq!(doc.kind, NodeKind::Skill);
        assert_eq!(doc.trust, SourceTrust::HumanSpec);
        assert_eq!(doc.title, "Rust Release Gate");
        assert!(doc.tags.contains(&"rust".to_string()));
        assert!(doc.links.contains(&"Architecture".to_string()));
        assert!(doc.links.contains(&"docs/BENCHMARK_LOG.md".to_string()));
        assert_eq!(doc.inline_claims.len(), 2);
    }
}
