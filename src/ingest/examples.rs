//! `Skill_Seekers`-Inspired Test-Driven Example Extraction (C3.2), How-To Guide Synthesis (C3.3),
//! and Zero-Dependency Local Ingestion for `llms.txt`, OpenAPI/Swagger, and Jupyter Notebooks (`.ipynb`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::io::json::JsonValue;

/// A single extracted runnable test-case usage example grounded at `file:line` (C3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestExample {
    /// Test function or specification name.
    pub name: String,
    /// Relative path to source/test file.
    pub file: String,
    /// 1-indexed line number where the test starts.
    pub line: usize,
    /// Detected language (`rust`, `python`, `typescript`, `javascript`, `go`, `java`, `csharp`).
    pub language: &'static str,
    /// Public symbols / functions exercised inside the test body.
    pub exercised_symbols: Vec<String>,
    /// Concise cleaned setup + invocation code snippet.
    pub snippet: String,
    /// Extracted assertion statements demonstrating expected behavior.
    pub assertions: Vec<String>,
}

/// Structured entry parsed from an `llms.txt` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmsTxtLink {
    /// Section heading under which the link appears.
    pub section: String,
    /// Human-readable title.
    pub title: String,
    /// Target URL or relative file path.
    pub target: String,
    /// Optional concise description following `:`.
    pub description: String,
}

/// Parsed `llms.txt` document.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedLlmsTxt {
    /// Top-level `# Title`.
    pub title: String,
    /// Leading `> Summary` block.
    pub summary: String,
    /// Extracted structured resource links.
    pub links: Vec<LlmsTxtLink>,
}

/// Single HTTP endpoint parsed from an `OpenAPI` / Swagger specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenApiEndpoint {
    /// HTTP method (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`).
    pub method: String,
    /// Route path (e.g. `/api/v1/users`).
    pub path: String,
    /// Optional `operationId` or summary.
    pub summary: String,
    /// Parameter names declared on the operation.
    pub parameters: Vec<String>,
}

/// Parsed `OpenAPI` 3.x / Swagger 2.0 specification (JSON or YAML).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedOpenApi {
    /// Specification title (`info.title`).
    pub title: String,
    /// API version (`info.version`).
    pub version: String,
    /// Extracted HTTP endpoints.
    pub endpoints: Vec<OpenApiEndpoint>,
    /// Extracted schema model names (`components.schemas` or `definitions`).
    pub schemas: Vec<String>,
}

/// Parsed Jupyter Notebook (`.ipynb`) content.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedNotebook {
    /// Derived notebook title (from first Markdown heading or filename).
    pub title: String,
    /// Concatenated Markdown narrative cells.
    pub markdown_body: String,
    /// Concatenated code cell source.
    pub code_body: String,
    /// Extracted function/class identifiers defined in code cells.
    pub code_symbols: Vec<String>,
    /// Number of markdown and code cells parsed.
    pub cell_count: usize,
}

/// Extracts runnable test usage examples (`#[test]`, `def test_`, `it(`, `test(`, `func Test`, `@Test`)
/// from a source or test file (C3.2).
#[must_use]
pub fn extract_test_examples(
    rel_path: &str,
    language: &'static str,
    raw: &str,
) -> Vec<TestExample> {
    let lines: Vec<&str> = raw.lines().collect();
    let mut examples = Vec::new();
    let mut i = 0_usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        let detected = match language {
            "rust" => detect_rust_test(&lines, i),
            "python" => detect_python_test(trimmed, i),
            "typescript" | "javascript" => detect_js_ts_test(trimmed, i),
            "go" => detect_go_test(trimmed, i),
            "java" | "csharp" => detect_java_cs_test(&lines, i),
            _ => None,
        };

        if let Some((name, start_line, body_start)) = detected {
            let (snippet, assertions, exercised, end_idx) =
                capture_test_body(&lines, body_start, language);
            if !snippet.trim().is_empty() {
                examples.push(TestExample {
                    name,
                    file: rel_path.to_string(),
                    line: start_line,
                    language,
                    exercised_symbols: exercised,
                    snippet,
                    assertions,
                });
            }
            i = end_idx.max(i + 1);
        } else {
            i += 1;
        }
    }
    examples
}

/// Synthesizes step-by-step Markdown How-To Guides grouped by file/symbol from extracted tests (C3.3).
#[must_use]
pub fn render_how_to_guides_md(examples: &[TestExample]) -> String {
    let mut out = format!(
        "# Grounded How-To Guides (Synthesized from {} Verified Tests)\n\n\
         > Auto-generated from real test suites (`C3.2`/`C3.3`). Every example is anchored to `file:line`.\n",
        examples.len()
    );
    if examples.is_empty() {
        out.push_str("\nNo test examples extracted yet.\n");
        return out;
    }

    let mut by_file: BTreeMap<&str, Vec<&TestExample>> = BTreeMap::new();
    for ex in examples {
        by_file.entry(ex.file.as_str()).or_default().push(ex);
    }

    for (file, group) in by_file {
        let _ = writeln!(out, "\n## Suite: `{file}` ({} examples)\n", group.len());
        for ex in group.iter().take(12) {
            let _ = writeln!(out, "### How to: `{}` (`{}:{}`)", ex.name, ex.file, ex.line);
            if !ex.exercised_symbols.is_empty() {
                let _ = writeln!(
                    out,
                    "- **APIs Exercised:** {}",
                    ex.exercised_symbols
                        .iter()
                        .take(8)
                        .map(|s| format!("`{s}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            if !ex.assertions.is_empty() {
                let _ = writeln!(
                    out,
                    "- **Verified Assertions:** {}",
                    ex.assertions
                        .iter()
                        .take(4)
                        .map(|a| format!("`{a}`"))
                        .collect::<Vec<_>>()
                        .join("; ")
                );
            }
            let _ = writeln!(out, "\n```{}\n{}\n```\n", ex.language, ex.snippet);
        }
    }
    out
}

/// Returns `true` if `path` is an `llms.txt` or `llms-full.txt` manifest.
#[must_use]
pub fn is_llms_txt_file(path: &Path) -> bool {
    path.file_name().and_then(|s| s.to_str()).is_some_and(|f| {
        f.eq_ignore_ascii_case("llms.txt") || f.eq_ignore_ascii_case("llms-full.txt")
    })
}

/// Parses an `llms.txt` manifest into structured title, summary, and typed section links.
#[must_use]
pub fn parse_llms_txt(raw: &str) -> ParsedLlmsTxt {
    let mut title = String::new();
    let mut summary_lines = Vec::new();
    let mut section = "Overview".to_string();
    let mut links = Vec::new();

    for line in raw.lines() {
        let t = line.trim();
        if let Some(h1) = t.strip_prefix("# ")
            && title.is_empty()
        {
            title = h1.trim().to_string();
            continue;
        }
        if let Some(quote) = t.strip_prefix("> ") {
            summary_lines.push(quote.trim().to_string());
            continue;
        }
        if let Some(h2) = t.strip_prefix("## ") {
            section = h2.trim().to_string();
            continue;
        }
        if (t.starts_with("- [") || t.starts_with("* ["))
            && let Some(close_br) = t.find("](")
            && let Some(close_par) = t[close_br + 2..].find(')')
        {
            let link_title = t[3..close_br].trim().to_string();
            let target = t[close_br + 2..close_br + 2 + close_par].trim().to_string();
            let rest = t[close_br + 2 + close_par + 1..].trim();
            let description = rest.strip_prefix(':').map_or(rest, str::trim).to_string();
            if !link_title.is_empty() && !target.is_empty() {
                links.push(LlmsTxtLink {
                    section: section.clone(),
                    title: link_title,
                    target,
                    description,
                });
            }
        }
    }

    ParsedLlmsTxt {
        title: if title.is_empty() {
            "llms.txt".to_string()
        } else {
            title
        },
        summary: summary_lines.join(" "),
        links,
    }
}

/// Returns `true` if `path` looks like an `OpenAPI` or Swagger specification file.
#[must_use]
pub fn is_openapi_file(path: &Path) -> bool {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let has_valid_ext = path.extension().and_then(|s| s.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("json")
            || e.eq_ignore_ascii_case("yaml")
            || e.eq_ignore_ascii_case("yml")
    });
    (fname.contains("openapi") || fname.contains("swagger")) && has_valid_ext
}

/// Parses an `OpenAPI` 3.x / Swagger 2.0 JSON or YAML specification using pure `std` Rust.
#[must_use]
pub fn parse_openapi_spec(rel_path: &str, raw: &str) -> Option<ParsedOpenApi> {
    let ext = Path::new(rel_path).extension().and_then(|s| s.to_str())?;
    if ext.eq_ignore_ascii_case("json") {
        parse_openapi_json(raw)
    } else if ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml") {
        parse_openapi_yaml(raw)
    } else {
        None
    }
}

fn parse_openapi_json(raw: &str) -> Option<ParsedOpenApi> {
    let root = JsonValue::parse(raw).ok()?;
    if root.field("openapi").is_none() && root.field("swagger").is_none() {
        return None;
    }
    let title = root
        .field("info")
        .and_then(|i| i.field("title"))
        .and_then(JsonValue::as_str)
        .unwrap_or("OpenAPI Spec")
        .to_string();
    let version = root
        .field("info")
        .and_then(|i| i.field("version"))
        .and_then(JsonValue::as_str)
        .unwrap_or("0.0.0")
        .to_string();

    let mut endpoints = Vec::new();
    if let Some(JsonValue::Object(paths)) = root.field("paths") {
        for (path, methods_val) in paths {
            if let JsonValue::Object(methods) = methods_val {
                for (method, op_val) in methods {
                    let m_up = method.to_ascii_uppercase();
                    if !matches!(
                        m_up.as_str(),
                        "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "HEAD" | "OPTIONS"
                    ) {
                        continue;
                    }
                    let summary = op_val
                        .field("summary")
                        .or_else(|| op_val.field("operationId"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let mut parameters = Vec::new();
                    if let Some(arr) = op_val.field("parameters").and_then(JsonValue::as_array) {
                        for p in arr {
                            if let Some(pname) = p.field("name").and_then(JsonValue::as_str) {
                                parameters.push(pname.to_string());
                            }
                        }
                    }
                    endpoints.push(OpenApiEndpoint {
                        method: m_up,
                        path: path.clone(),
                        summary,
                        parameters,
                    });
                }
            }
        }
    }

    let mut schemas = Vec::new();
    let schema_obj = root
        .field("components")
        .and_then(|c| c.field("schemas"))
        .or_else(|| root.field("definitions"));
    if let Some(JsonValue::Object(map)) = schema_obj {
        schemas.extend(map.keys().cloned());
    }

    Some(ParsedOpenApi {
        title,
        version,
        endpoints,
        schemas,
    })
}

fn parse_openapi_yaml(raw: &str) -> Option<ParsedOpenApi> {
    if !raw.contains("openapi:") && !raw.contains("swagger:") {
        return None;
    }
    let mut title = "OpenAPI Spec".to_string();
    let mut version = "0.0.0".to_string();
    let mut endpoints = Vec::new();
    let mut schemas = Vec::new();

    let mut section = "";
    let mut in_schemas = false;
    let mut current_path: Option<String> = None;
    let mut current_ep: Option<OpenApiEndpoint> = None;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();

        if indent == 0 {
            if let Some(ep) = current_ep.take() {
                endpoints.push(ep);
            }
            in_schemas = false;
            current_path = None;
            if trimmed.starts_with("info:") {
                section = "info";
            } else if trimmed.starts_with("paths:") {
                section = "paths";
            } else if trimmed.starts_with("components:") || trimmed.starts_with("definitions:") {
                section = "components";
                in_schemas = trimmed.starts_with("definitions:");
            } else {
                section = "";
            }
            continue;
        }

        match section {
            "info" => {
                if let Some(v) = trimmed.strip_prefix("title:") {
                    title = v.trim().trim_matches(|c| c == '"' || c == '\'').to_string();
                } else if let Some(v) = trimmed.strip_prefix("version:") {
                    version = v.trim().trim_matches(|c| c == '"' || c == '\'').to_string();
                }
            }
            "paths" => {
                if indent <= 2 && trimmed.starts_with('/') && trimmed.ends_with(':') {
                    if let Some(ep) = current_ep.take() {
                        endpoints.push(ep);
                    }
                    current_path = Some(trimmed.trim_end_matches(':').trim().to_string());
                } else if let Some(ref path) = current_path {
                    let key = trimmed.trim_end_matches(':').to_ascii_uppercase();
                    if indent <= 4
                        && matches!(key.as_str(), "GET" | "POST" | "PUT" | "PATCH" | "DELETE")
                    {
                        if let Some(ep) = current_ep.take() {
                            endpoints.push(ep);
                        }
                        current_ep = Some(OpenApiEndpoint {
                            method: key,
                            path: path.clone(),
                            summary: String::new(),
                            parameters: Vec::new(),
                        });
                    } else if let Some(ref mut ep) = current_ep {
                        if let Some(s) = trimmed
                            .strip_prefix("summary:")
                            .or_else(|| trimmed.strip_prefix("operationId:"))
                        {
                            if ep.summary.is_empty() {
                                ep.summary =
                                    s.trim().trim_matches(|c| c == '"' || c == '\'').to_string();
                            }
                        } else if let Some(p) = trimmed
                            .strip_prefix("- name:")
                            .or_else(|| trimmed.strip_prefix("name:"))
                        {
                            let clean = p.trim().trim_matches(|c| c == '"' || c == '\'');
                            if !clean.is_empty() {
                                ep.parameters.push(clean.to_string());
                            }
                        }
                    }
                }
            }
            "components" => {
                if trimmed == "schemas:" {
                    in_schemas = true;
                } else if in_schemas && indent <= 4 && trimmed.ends_with(':') {
                    let sname = trimmed.trim_end_matches(':').trim();
                    if !sname.is_empty() && sname.chars().next().is_some_and(char::is_uppercase) {
                        schemas.push(sname.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(ep) = current_ep.take() {
        endpoints.push(ep);
    }

    Some(ParsedOpenApi {
        title,
        version,
        endpoints,
        schemas,
    })
}

/// Returns `true` if `path` is a Jupyter Notebook (`.ipynb`).
#[must_use]
pub fn is_ipynb_file(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ipynb"))
}

/// Parses a Jupyter Notebook (`.ipynb`) using pure `std` JSON parsing.
#[must_use]
pub fn parse_ipynb(rel_path: &str, raw: &str) -> Option<ParsedNotebook> {
    let root = JsonValue::parse(raw).ok()?;
    let cells = root.field("cells").and_then(JsonValue::as_array)?;
    let mut title = String::new();
    let mut md_parts = Vec::new();
    let mut code_parts = Vec::new();
    let mut code_symbols = BTreeSet::new();
    let mut cell_count = 0_usize;

    for cell in cells {
        let ctype = cell
            .field("cell_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let source = match cell.field("source") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(JsonValue::Array(lines)) => lines
                .iter()
                .filter_map(JsonValue::as_str)
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        if source.trim().is_empty() {
            continue;
        }
        cell_count += 1;
        match ctype {
            "markdown" => {
                if title.is_empty() {
                    for line in source.lines() {
                        if let Some(h) = line.trim().strip_prefix("# ") {
                            title = h.trim().to_string();
                            break;
                        }
                    }
                }
                md_parts.push(source.trim().to_string());
            }
            "code" => {
                for line in source.lines() {
                    let t = line.trim();
                    if let Some(rest) = t.strip_prefix("def ").or_else(|| t.strip_prefix("class "))
                    {
                        let name: String = rest
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if !name.is_empty() {
                            code_symbols.insert(name);
                        }
                    }
                }
                code_parts.push(source.trim().to_string());
            }
            _ => {}
        }
    }

    if title.is_empty() {
        title = Path::new(rel_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("notebook")
            .to_string();
    }

    Some(ParsedNotebook {
        title,
        markdown_body: md_parts.join("\n\n"),
        code_body: code_parts.join("\n\n"),
        code_symbols: code_symbols.into_iter().collect(),
        cell_count,
    })
}

fn detect_rust_test(lines: &[&str], idx: usize) -> Option<(String, usize, usize)> {
    let t = lines[idx].trim();
    if !t.starts_with("#[test]") && !t.starts_with("#[tokio::test") {
        return None;
    }
    for offset in 1..=3 {
        if let Some(&next_line) = lines.get(idx + offset) {
            let nt = next_line.trim();
            if nt.starts_with("#[") {
                continue;
            }
            if let Some(pos) = nt.find("fn ") {
                let after = &nt[pos + 3..];
                let name: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    return Some((name, idx + offset + 1, idx + offset));
                }
            }
        }
    }
    None
}

fn detect_python_test(trimmed: &str, idx: usize) -> Option<(String, usize, usize)> {
    let rest = trimmed
        .strip_prefix("def ")
        .or_else(|| trimmed.strip_prefix("async def "))?;
    if !rest.starts_with("test_") {
        return None;
    }
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        None
    } else {
        Some((name, idx + 1, idx))
    }
}

fn detect_js_ts_test(trimmed: &str, idx: usize) -> Option<(String, usize, usize)> {
    let rest = trimmed
        .strip_prefix("test(")
        .or_else(|| trimmed.strip_prefix("it("))?;
    let quote = rest.chars().next()?;
    if quote != '\'' && quote != '"' && quote != '`' {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find(quote)?;
    let name = inner[..end].trim().to_string();
    if name.is_empty() {
        None
    } else {
        Some((name, idx + 1, idx))
    }
}

fn detect_go_test(trimmed: &str, idx: usize) -> Option<(String, usize, usize)> {
    let rest = trimmed.strip_prefix("func Test")?;
    let tail: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    Some((format!("Test{tail}"), idx + 1, idx))
}

fn detect_java_cs_test(lines: &[&str], idx: usize) -> Option<(String, usize, usize)> {
    let t = lines[idx].trim();
    if !t.starts_with("@Test") && !t.starts_with("[Fact]") && !t.starts_with("[Test]") {
        return None;
    }
    let next = lines.get(idx + 1)?.trim();
    let paren = next.find('(')?;
    let before = next[..paren].trim();
    let name = before.split_whitespace().last()?.to_string();
    if name.is_empty() {
        None
    } else {
        Some((name, idx + 2, idx + 1))
    }
}

fn capture_test_body(
    lines: &[&str],
    start: usize,
    language: &'static str,
) -> (String, Vec<String>, Vec<String>, usize) {
    let mut snippet_lines = Vec::new();
    let mut assertions = Vec::new();
    let mut exercised = BTreeSet::new();
    let max_lines = 24;
    let mut end_idx = start + 1;

    if language == "python" {
        let base_indent = lines[start].len() - lines[start].trim_start().len();
        snippet_lines.push(lines[start]);
        for (offset, &line) in lines.iter().enumerate().skip(start + 1).take(max_lines) {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                let ind = line.len() - line.trim_start().len();
                if ind <= base_indent {
                    break;
                }
            }
            snippet_lines.push(line);
            collect_test_signals(trimmed, &mut assertions, &mut exercised);
            end_idx = offset + 1;
        }
    } else {
        let mut depth = 0_i32;
        let mut saw_open = false;
        for (offset, &line) in lines.iter().enumerate().skip(start).take(max_lines) {
            snippet_lines.push(line);
            let trimmed = line.trim();
            if offset > start {
                collect_test_signals(trimmed, &mut assertions, &mut exercised);
            }
            for ch in line.chars() {
                if ch == '{' {
                    depth += 1;
                    saw_open = true;
                } else if ch == '}' {
                    depth -= 1;
                }
            }
            end_idx = offset + 1;
            if saw_open && depth <= 0 {
                break;
            }
        }
    }

    (
        snippet_lines.join("\n"),
        assertions,
        exercised.into_iter().collect(),
        end_idx,
    )
}

fn collect_test_signals(
    trimmed: &str,
    assertions: &mut Vec<String>,
    exercised: &mut BTreeSet<String>,
) {
    if trimmed.starts_with("assert")
        || trimmed.contains("expect(")
        || trimmed.contains("Assert.")
        || trimmed.contains("t.Error")
        || trimmed.contains("t.Fatal")
    {
        assertions.push(trimmed.chars().take(100).collect());
    }

    // Extract function/type calls like `foo_bar(` or `MyStruct::new(`.
    let bytes = trimmed.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'(' && idx >= 3 {
            let mut s = idx;
            while s > 0 && (bytes[s - 1].is_ascii_alphanumeric() || bytes[s - 1] == b'_') {
                s -= 1;
            }
            let ident = &trimmed[s..idx];
            if ident.len() >= 4
                && !ident.starts_with("assert")
                && !matches!(
                    ident,
                    "expect"
                        | "unwrap"
                        | "clone"
                        | "to_string"
                        | "push"
                        | "insert"
                        | "collect"
                        | "into"
                        | "from"
                        | "Some"
                        | "None"
                        | "format"
                        | "println"
                        | "vec"
                        | "len"
                )
            {
                exercised.insert(ident.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rust_and_python_test_examples() {
        let rs = r"
#[test]
fn verifies_budget_packing() {
    let mut wiki = AgentWiki::new();
    let pkt = pack_context(&mut wiki, 500);
    assert!(pkt.used_tokens <= 500);
}
";
        let exs = extract_test_examples("tests/pack_test.rs", "rust", rs);
        assert_eq!(exs.len(), 1);
        assert_eq!(exs[0].name, "verifies_budget_packing");
        assert!(
            exs[0]
                .exercised_symbols
                .contains(&"pack_context".to_string())
        );
        assert_eq!(exs[0].assertions.len(), 1);
    }

    #[test]
    fn parses_llms_txt_openapi_and_ipynb() {
        let llms = "# Demo\n> Fast engine\n## Docs\n- [Guide](docs/guide.md): Main guide\n";
        let p = parse_llms_txt(llms);
        assert_eq!(p.title, "Demo");
        assert_eq!(p.links.len(), 1);

        let oa = r#"{"openapi":"3.0.0","info":{"title":"Orders","version":"1.0"},"paths":{"/api/orders":{"get":{"summary":"List orders","parameters":[{"name":"limit"}]}}},"components":{"schemas":{"Order":{}}}}"#;
        let parsed_oa = parse_openapi_spec("openapi.json", oa).expect("openapi");
        assert_eq!(parsed_oa.endpoints.len(), 1);
        assert_eq!(parsed_oa.endpoints[0].path, "/api/orders");
        assert_eq!(parsed_oa.schemas, vec!["Order".to_string()]);

        let nb = r##"{"cells":[{"cell_type":"markdown","source":["# Analysis\n","Demo"]},{"cell_type":"code","source":["def compute_alpha(x):\n","    return x + 1\n"]}]}"##;
        let parsed_nb = parse_ipynb("notebooks/exp.ipynb", nb).expect("ipynb");
        assert_eq!(parsed_nb.title, "Analysis");
        assert_eq!(parsed_nb.code_symbols, vec!["compute_alpha".to_string()]);
    }
}
