//! DevOps, CI/CD, Container & Build Artifact Parser (inspired by `FSoft-AI4Code/CodeWiki v2.0`).
//!
//! Indexes `Dockerfile`, `docker-compose.yml`, `.github/workflows/*.yml`, `Makefile`, and `justfile`
//! as first-class hypergraph nodes capturing build targets, CI jobs, base images, exposed ports,
//! and referenced source/script paths so agents know how a repository is built, tested, and deployed.

use std::fmt::Write as _;
use std::path::Path;

/// Category of an operational/build/CI artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactKind {
    /// `Dockerfile` or `Dockerfile.*` container image spec.
    Dockerfile,
    /// `docker-compose.yml` / `compose.yml` multi-service stack.
    Compose,
    /// `.github/workflows/*.yml` CI/CD automation workflow.
    GithubWorkflow,
    /// `Makefile` or `justfile` task/build runner.
    Buildfile,
}

impl ArtifactKind {
    /// Canonical lowercase tag label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dockerfile => "dockerfile",
            Self::Compose => "compose",
            Self::GithubWorkflow => "ci-workflow",
            Self::Buildfile => "buildfile",
        }
    }
}

/// Structured summary extracted from one DevOps / CI / build artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedArtifact {
    /// Artifact category.
    pub kind: ArtifactKind,
    /// Canonical human title (e.g., `"CI Workflow: rust-ci"` or `"Dockerfile"`).
    pub title: String,
    /// Relative file path.
    pub location: String,
    /// Build targets, CI jobs, or Compose services.
    pub jobs_or_targets: Vec<String>,
    /// Base images, exposed ports, or trigger events.
    pub runtime_specs: Vec<String>,
    /// Source files, scripts, or crates referenced by commands inside the artifact.
    pub references: Vec<String>,
    /// Concise Markdown description.
    pub body: String,
    /// One-line L1 digest.
    pub digest: String,
}

/// Returns `true` when `path` is a supported DevOps/CI/build artifact.
#[must_use]
pub fn is_artifact_file(path: &Path) -> bool {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let lower = fname.to_ascii_lowercase();
    if lower == "dockerfile"
        || lower.starts_with("dockerfile.")
        || lower == "makefile"
        || lower == "justfile"
        || lower == "docker-compose.yml"
        || lower == "docker-compose.yaml"
        || lower == "compose.yml"
        || lower == "compose.yaml"
    {
        return true;
    }
    let norm = path.to_string_lossy().replace('\\', "/");
    norm.contains(".github/workflows/")
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("yml") || e.eq_ignore_ascii_case("yaml"))
}

/// Parses a supported DevOps, CI/CD, container, or build file into a [`ParsedArtifact`].
#[must_use]
pub fn parse_artifact_file(rel_path: &str, raw: &str) -> Option<ParsedArtifact> {
    let path = Path::new(rel_path);
    if !is_artifact_file(path) {
        return None;
    }
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path);
    let lower = fname.to_ascii_lowercase();

    let kind = if lower == "dockerfile" || lower.starts_with("dockerfile.") {
        ArtifactKind::Dockerfile
    } else if lower.contains("compose") {
        ArtifactKind::Compose
    } else if rel_path.replace('\\', "/").contains(".github/workflows/") {
        ArtifactKind::GithubWorkflow
    } else {
        ArtifactKind::Buildfile
    };

    let (title, jobs_or_targets, runtime_specs, references) = match kind {
        ArtifactKind::Dockerfile => parse_dockerfile(rel_path, raw),
        ArtifactKind::Compose => parse_compose(rel_path, raw),
        ArtifactKind::GithubWorkflow => parse_github_workflow(rel_path, raw),
        ArtifactKind::Buildfile => parse_buildfile(rel_path, raw),
    };

    let mut body = format!(
        "Operational `{}` artifact at `{rel_path}`.\n",
        kind.as_str()
    );
    if !jobs_or_targets.is_empty() {
        let _ = writeln!(
            body,
            "\n## Jobs / Targets / Services\n- {}",
            jobs_or_targets.join("\n- ")
        );
    }
    if !runtime_specs.is_empty() {
        let _ = writeln!(
            body,
            "\n## Runtime / Triggers / Ports\n- {}",
            runtime_specs.join("\n- ")
        );
    }
    if !references.is_empty() {
        let _ = writeln!(body, "\n## Referenced Paths\n- {}", references.join(", "));
    }

    let digest = format!(
        "{title} ({rel_path}): {} targets/jobs, {} specs",
        jobs_or_targets.len(),
        runtime_specs.len()
    );

    Some(ParsedArtifact {
        kind,
        title,
        location: rel_path.to_string(),
        jobs_or_targets,
        runtime_specs,
        references,
        body,
        digest,
    })
}

fn parse_dockerfile(rel_path: &str, raw: &str) -> (String, Vec<String>, Vec<String>, Vec<String>) {
    let mut stages = Vec::new();
    let mut specs = Vec::new();
    let mut refs = Vec::new();

    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let upper = t.to_ascii_uppercase();
        if upper.starts_with("FROM ") {
            specs.push(format!("base: {}", t[5..].trim()));
            if let Some((_, stage)) = t.rsplit_once(" AS ").or_else(|| t.rsplit_once(" as ")) {
                push_uniq(&mut stages, stage.trim().to_string());
            }
        } else if upper.starts_with("EXPOSE ") {
            specs.push(format!("port: {}", t[7..].trim()));
        } else if upper.starts_with("ENTRYPOINT ") || upper.starts_with("CMD ") {
            specs.push(format!("cmd: {t}"));
            collect_path_tokens(t, &mut refs);
        } else if upper.starts_with("COPY ") || upper.starts_with("RUN ") {
            collect_path_tokens(t, &mut refs);
        }
    }
    if stages.is_empty() {
        stages.push("image".to_string());
    }
    (format!("Artifact {rel_path}"), stages, specs, refs)
}

fn parse_compose(rel_path: &str, raw: &str) -> (String, Vec<String>, Vec<String>, Vec<String>) {
    let mut services = Vec::new();
    let mut specs = Vec::new();
    let mut refs = Vec::new();
    let mut in_services = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if indent == 0 {
            in_services = trimmed == "services:";
            continue;
        }
        if in_services && indent == 2 && trimmed.ends_with(':') {
            push_uniq(&mut services, trimmed.trim_end_matches(':').to_string());
        } else if trimmed.starts_with("image:") || trimmed.starts_with("ports:") {
            specs.push(trimmed.to_string());
        } else if trimmed.starts_with("dockerfile:") || trimmed.starts_with("context:") {
            collect_path_tokens(trimmed, &mut refs);
        }
    }
    (format!("Compose {rel_path}"), services, specs, refs)
}

fn parse_github_workflow(
    rel_path: &str,
    raw: &str,
) -> (String, Vec<String>, Vec<String>, Vec<String>) {
    let mut wf_name = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ci")
        .to_string();
    let mut jobs = Vec::new();
    let mut specs = Vec::new();
    let mut refs = Vec::new();
    let mut in_jobs = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if indent == 0 {
            if let Some(rest) = trimmed.strip_prefix("name:") {
                let n = rest.trim().trim_matches(['"', '\'']);
                if !n.is_empty() {
                    wf_name = n.to_string();
                }
            } else if trimmed.starts_with("on:") {
                specs.push(format!("trigger: {trimmed}"));
            }
            in_jobs = trimmed == "jobs:";
            continue;
        }
        if in_jobs && indent == 2 && trimmed.ends_with(':') {
            push_uniq(&mut jobs, trimmed.trim_end_matches(':').to_string());
        } else if let Some(cmd) = trimmed.strip_prefix("run:") {
            let clean = cmd.trim().trim_matches(['"', '\'']);
            if !clean.is_empty() && specs.len() < 12 {
                specs.push(format!("run: {clean}"));
            }
            collect_path_tokens(clean, &mut refs);
        }
    }

    (format!("CI Workflow {wf_name}"), jobs, specs, refs)
}

fn parse_buildfile(rel_path: &str, raw: &str) -> (String, Vec<String>, Vec<String>, Vec<String>) {
    let mut targets = Vec::new();
    let mut specs = Vec::new();
    let mut refs = Vec::new();

    for line in raw.lines() {
        if !line.starts_with(' ')
            && !line.starts_with('\t')
            && !line.starts_with('#')
            && !line.starts_with('.')
            && let Some((lhs, _)) = line.split_once(':')
            && !lhs.contains('=')
        {
            let name = lhs.split_whitespace().next().unwrap_or("").trim();
            if !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            {
                push_uniq(&mut targets, name.to_string());
            }
        } else if line.starts_with('\t') || line.starts_with("    ") {
            let cmd = line.trim();
            if !cmd.is_empty() && !cmd.starts_with('#') && specs.len() < 10 {
                specs.push(cmd.to_string());
            }
            collect_path_tokens(cmd, &mut refs);
        }
    }
    (format!("Buildfile {rel_path}"), targets, specs, refs)
}

fn collect_path_tokens(line: &str, out: &mut Vec<String>) {
    for tok in line.split([' ', '"', '\'', ',', '[', ']']) {
        let clean = tok.trim();
        let has_code_ext = Path::new(clean)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| {
                e.eq_ignore_ascii_case("rs")
                    || e.eq_ignore_ascii_case("py")
                    || e.eq_ignore_ascii_case("ts")
                    || e.eq_ignore_ascii_case("sql")
            });
        if (clean.contains('/') || has_code_ext || clean == "Cargo.toml")
            && !clean.starts_with("http")
            && !clean.starts_with('-')
            && clean.len() <= 80
        {
            push_uniq(out, clean.to_string());
        }
    }
}

fn push_uniq(vec: &mut Vec<String>, item: String) {
    if !item.is_empty() && !vec.contains(&item) {
        vec.push(item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dockerfile_and_github_workflow_artifacts() {
        let df = "FROM rust:1.85 AS builder\nCOPY src/main.rs /app/\nEXPOSE 7878\nCMD [\"agent-wiki\", \"serve\"]\n";
        let p = parse_artifact_file("Dockerfile", df).expect("dockerfile");
        assert_eq!(p.kind, ArtifactKind::Dockerfile);
        assert!(p.jobs_or_targets.contains(&"builder".to_string()));
        assert!(p.runtime_specs.iter().any(|s| s.contains("7878")));
        assert!(p.references.iter().any(|r| r.contains("src/main.rs")));

        let ci = "name: Rust CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cargo test\n  clippy:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cargo clippy\n";
        let w = parse_artifact_file(".github/workflows/ci.yml", ci).expect("ci");
        assert_eq!(w.kind, ArtifactKind::GithubWorkflow);
        assert_eq!(w.jobs_or_targets, vec!["test", "clippy"]);
    }
}
