//! Automatic Boundary-Interface & SQL Database Schema Extractor (inspired by `deepwiki-rs` / Litho).
//!
//! Deterministically detects external system boundaries (`file:line` grounded):
//! - **CLI Subcommands** (`match args[0]`, `clap`, `click`, `commander`)
//! - **HTTP / REST Endpoints** (`/api/...`, Axum/Express/FastAPI routes)
//! - **MCP Tool Registrations** (`tool_def("...", ...)`)
//! - **Environment Variables** (`env::var("...")`, `process.env.X`, `os.getenv("X")`)
//!
//! And parses SQL DDL (`.sql`) `CREATE TABLE` schemas, primary keys, and `REFERENCES` foreign keys
//! for `SchemaReferences` hyperedges and deterministic Mermaid `erDiagram` generation.

use std::path::Path;

/// Category of an external system boundary interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoundaryKind {
    /// Command-line interface subcommand.
    CliCommand,
    /// HTTP / REST API route or web view path.
    HttpRoute,
    /// Model Context Protocol (MCP) tool endpoint.
    McpTool,
    /// Environment variable configuration knob.
    EnvVar,
}

impl BoundaryKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CliCommand => "cli",
            Self::HttpRoute => "http",
            Self::McpTool => "mcp",
            Self::EnvVar => "env",
        }
    }
}

/// A single extracted external interface boundary with `file:line` grounding.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct BoundaryInterface {
    /// Interface category.
    pub kind: BoundaryKind,
    /// Canonical name, route, tool ID, or env variable.
    pub name: String,
    /// Exact `file:line` location.
    pub location: String,
    /// Concise source snippet or summary.
    pub detail: String,
}

/// A parsed column inside a SQL `CREATE TABLE` definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlColumn {
    /// Column name.
    pub name: String,
    /// Normalized SQL data type (e.g. `INTEGER`, `TEXT`, `UUID`).
    pub col_type: String,
    /// Whether marked `PRIMARY KEY`.
    pub is_primary_key: bool,
}

/// A foreign-key relationship extracted from SQL DDL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlForeignKey {
    /// Local column name.
    pub column: String,
    /// Referenced target table name.
    pub target_table: String,
    /// Referenced target column name.
    pub target_column: String,
}

/// A parsed SQL database table with columns and foreign keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlTable {
    /// Table name.
    pub name: String,
    /// Exact `file:line` location of `CREATE TABLE`.
    pub location: String,
    /// Columns declared in the table.
    pub columns: Vec<SqlColumn>,
    /// Foreign-key edges to other tables.
    pub foreign_keys: Vec<SqlForeignKey>,
}

/// Returns `true` if `path` is a `.sql` schema or migration file.
#[must_use]
pub fn is_sql_file(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("sql"))
}

/// Extracts CLI commands, HTTP routes, MCP tools, and environment variables from a source file.
#[must_use]
pub fn extract_boundaries(rel_path: &str, raw: &str) -> Vec<BoundaryInterface> {
    let mut out = Vec::new();
    let mut in_test = false;
    let is_cli_file =
        rel_path.ends_with("main.rs") || rel_path.contains("cli.") || rel_path.contains("cli/");

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if t.starts_with("#[cfg(test)]") {
            in_test = true;
        }
        if in_test || t.starts_with("//") || t.starts_with('#') {
            continue;
        }
        let loc = format!("{rel_path}:{line_no}");

        // 1. Environment variables: `env::var("FOO")`, `os.getenv("FOO")`, `os.environ["FOO"]`, `process.env.FOO`.
        for needle in [
            "env::var(\"",
            "os.getenv(\"",
            "os.getenv('",
            "os.environ[\"",
            "os.environ['",
        ] {
            if let Some(pos) = t.find(needle) {
                let rest = &t[pos + needle.len()..];
                let var: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if var.len() >= 2 {
                    push_unique(
                        &mut out,
                        BoundaryInterface {
                            kind: BoundaryKind::EnvVar,
                            name: var,
                            location: loc.clone(),
                            detail: truncate(t, 96),
                        },
                    );
                }
            }
        }
        if let Some(pos) = t.find("process.env.") {
            let rest = &t[pos + 12..];
            let var: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if var.len() >= 2 {
                push_unique(
                    &mut out,
                    BoundaryInterface {
                        kind: BoundaryKind::EnvVar,
                        name: var,
                        location: loc.clone(),
                        detail: truncate(t, 96),
                    },
                );
            }
        }

        // 2. MCP tool definitions (`tool_def("wiki_...", ...)`).
        if let Some(pos) = t.find("tool_def(") {
            let rest = t[pos + 9..].trim();
            if let Some(name) = extract_first_quoted(rest)
                && !name.is_empty()
            {
                push_unique(
                    &mut out,
                    BoundaryInterface {
                        kind: BoundaryKind::McpTool,
                        name,
                        location: loc.clone(),
                        detail: format!("MCP tool at {loc}"),
                    },
                );
            }
        }
        // Multi-line `tool_def(\n "wiki_...",` support!
        if t.starts_with("\"wiki_") && t.ends_with("\",") {
            let name = t.trim_matches(['"', ',']).to_string();
            push_unique(
                &mut out,
                BoundaryInterface {
                    kind: BoundaryKind::McpTool,
                    name,
                    location: loc.clone(),
                    detail: format!("MCP tool at {loc}"),
                },
            );
        }

        // 3. HTTP routes: `"/api/..." =>`, `.route("/...",`, `app.get("/...")`, `@app.post("/...")`.
        if let Some(route) = extract_http_route(t) {
            push_unique(
                &mut out,
                BoundaryInterface {
                    kind: BoundaryKind::HttpRoute,
                    name: route,
                    location: loc.clone(),
                    detail: truncate(t, 96),
                },
            );
        }

        // 4. CLI subcommand dispatch arms (`"sync" => {` in CLI entrypoints, or `.command("...")`).
        if is_cli_file
            && t.starts_with('"')
            && let Some(end_q) = t[1..].find('"')
        {
            let cmd = &t[1..=end_q];
            let after = t[end_q + 2..].trim();
            if after.starts_with("=>")
                && !cmd.is_empty()
                && !cmd.starts_with('/')
                && cmd.len() <= 28
                && cmd
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            {
                push_unique(
                    &mut out,
                    BoundaryInterface {
                        kind: BoundaryKind::CliCommand,
                        name: cmd.to_string(),
                        location: loc.clone(),
                        detail: format!("CLI subcommand `{cmd}`"),
                    },
                );
            }
        }
        if let Some(pos) = t.find(".command(\"")
            && let Some(cmd) = extract_first_quoted(&t[pos + 9..])
        {
            push_unique(
                &mut out,
                BoundaryInterface {
                    kind: BoundaryKind::CliCommand,
                    name: cmd,
                    location: loc,
                    detail: truncate(t, 96),
                },
            );
        }
    }

    out
}

/// Parses SQL DDL files (`CREATE TABLE ...`) into structured [`SqlTable`] schemas and foreign keys.
///
/// Supports both multi-line formatted migrations and compact single-line `CREATE TABLE (...);` statements.
#[must_use]
pub fn parse_sql_schema(rel_path: &str, raw: &str) -> Vec<SqlTable> {
    let mut tables = Vec::new();
    let lines: Vec<&str> = raw.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let t = lines[i].trim();
        let upper = t.to_ascii_uppercase();
        if upper.starts_with("CREATE TABLE") {
            let line_no = i + 1;
            // Handle one or more inline single-line `CREATE TABLE ... (...);` statements on line `i`.
            if let Some(open_pos) = t.find('(')
                && find_matching_paren(t, open_pos).is_some()
            {
                let mut rest = t;
                while let Some(ct_pos) = rest.to_ascii_uppercase().find("CREATE TABLE") {
                    let stmt = rest[ct_pos..].trim();
                    let Some(op) = stmt.find('(') else {
                        break;
                    };
                    let Some(cl) = find_matching_paren(stmt, op) else {
                        break;
                    };
                    let header = stmt[12..op].trim();
                    let header = strip_prefix_ci(header, "IF NOT EXISTS")
                        .unwrap_or(header)
                        .trim();
                    let table_name: String = header
                        .chars()
                        .skip_while(|c| matches!(c, '"' | '`' | '['))
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    let inner = &stmt[op + 1..cl];
                    let col_items = split_top_level_commas(inner);
                    let (columns, foreign_keys) = parse_sql_body_items(&col_items);
                    if !table_name.is_empty() {
                        tables.push(SqlTable {
                            name: table_name,
                            location: format!("{rel_path}:{line_no}"),
                            columns,
                            foreign_keys,
                        });
                    }
                    rest = stmt[cl + 1..].trim_start_matches([';', ' ', '\t']);
                }
                i += 1;
                continue;
            }

            let after = t[12..].trim();
            let after = strip_prefix_ci(after, "IF NOT EXISTS")
                .unwrap_or(after)
                .trim();
            let table_name: String = after
                .chars()
                .skip_while(|c| matches!(c, '"' | '`' | '['))
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();

            let mut body_lines = Vec::new();
            let mut j = i + 1;
            while j < lines.len() {
                let lt = lines[j].trim();
                if lt.starts_with(");") || lt == ")" {
                    break;
                }
                body_lines.push(lt);
                j += 1;
            }
            let (columns, foreign_keys) = parse_sql_body_items(&body_lines);

            if !table_name.is_empty() {
                tables.push(SqlTable {
                    name: table_name,
                    location: format!("{rel_path}:{line_no}"),
                    columns,
                    foreign_keys,
                });
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }

    tables
}

fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0_usize;
    for (off, ch) in s[open_idx..].char_indices() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(open_idx + off);
            }
        }
    }
    None
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0_usize;
    let mut start = 0_usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn parse_sql_body_items(body_lines: &[&str]) -> (Vec<SqlColumn>, Vec<SqlForeignKey>) {
    let mut columns = Vec::new();
    let mut foreign_keys = Vec::new();
    for col_line in body_lines {
        let clean = col_line
            .split("--")
            .next()
            .unwrap_or(col_line)
            .trim()
            .trim_end_matches(',');
        if clean.is_empty() {
            continue;
        }
        let cu = clean.to_ascii_uppercase();

        // Table-level `FOREIGN KEY (col) REFERENCES target(tcol)`
        if cu.starts_with("FOREIGN KEY") || cu.contains("FOREIGN KEY") {
            if let Some(fk) = parse_table_fk(clean) {
                foreign_keys.push(fk);
            }
            continue;
        }
        if cu.starts_with("PRIMARY KEY")
            || cu.starts_with("UNIQUE")
            || cu.starts_with("CONSTRAINT")
            || cu.starts_with("CHECK")
            || cu.starts_with("INDEX")
        {
            continue;
        }

        let mut parts = clean.split_whitespace();
        let Some(col_raw) = parts.next() else {
            continue;
        };
        let Some(type_raw) = parts.next() else {
            continue;
        };
        let col_name = col_raw.trim_matches(['"', '`', '[', ']']).to_string();
        let col_type = type_raw
            .split('(')
            .next()
            .unwrap_or(type_raw)
            .to_ascii_uppercase();
        let is_primary_key = cu.contains("PRIMARY KEY");

        // Inline `REFERENCES target_table(target_col)`
        if let Some(ref_pos) = cu.find("REFERENCES ") {
            let ref_rest = clean[ref_pos + 11..].trim();
            let (target_table, target_col) = parse_ref_target(ref_rest);
            if !target_table.is_empty() {
                foreign_keys.push(SqlForeignKey {
                    column: col_name.clone(),
                    target_table,
                    target_column: target_col,
                });
            }
        }

        if !col_name.is_empty() {
            columns.push(SqlColumn {
                name: col_name,
                col_type,
                is_primary_key,
            });
        }
    }
    (columns, foreign_keys)
}

fn parse_table_fk(line: &str) -> Option<SqlForeignKey> {
    let cu = line.to_ascii_uppercase();
    let fk_pos = cu.find("FOREIGN KEY")?;
    let after_fk = &line[fk_pos + 11..];
    let open = after_fk.find('(')?;
    let close = after_fk[open + 1..].find(')')?;
    let col = after_fk[open + 1..open + 1 + close]
        .trim()
        .trim_matches(['"', '`'])
        .to_string();
    let ref_pos = cu.find("REFERENCES ")?;
    let (target_table, target_column) = parse_ref_target(line[ref_pos + 11..].trim());
    if col.is_empty() || target_table.is_empty() {
        None
    } else {
        Some(SqlForeignKey {
            column: col,
            target_table,
            target_column,
        })
    }
}

fn parse_ref_target(s: &str) -> (String, String) {
    let tbl: String = s
        .chars()
        .skip_while(|c| matches!(c, '"' | '`' | '['))
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    let col = if let Some(o) = s.find('(')
        && let Some(c) = s[o + 1..].find(')')
    {
        s[o + 1..o + 1 + c]
            .trim()
            .trim_matches(['"', '`'])
            .to_string()
    } else {
        "id".to_string()
    };
    (tbl, col)
}

fn extract_http_route(t: &str) -> Option<String> {
    // Pattern 1: Rust match arm `"/api/search" =>` or `"/graph" =>`
    if t.starts_with("\"/")
        && t.contains("=>")
        && let Some(route) = extract_first_quoted(t)
        && !route.contains(' ')
    {
        return Some(route);
    }
    // Pattern 2: `.route("/...",` / `app.get("/...")` / `@app.post("/...")`
    for marker in [
        ".route(\"",
        ".get(\"",
        ".post(\"",
        ".put(\"",
        ".delete(\"",
        ".patch(\"",
        ".get('",
        ".post('",
    ] {
        if let Some(pos) = t.find(marker) {
            let rest = &t[pos + marker.len() - 1..];
            if let Some(route) = extract_first_quoted(rest)
                && route.starts_with('/')
                && !route.contains(' ')
            {
                return Some(route);
            }
        }
    }
    None
}

fn extract_first_quoted(s: &str) -> Option<String> {
    let quote = s.chars().find(|&c| c == '"' || c == '\'')?;
    let start = s.find(quote)? + 1;
    let end = s[start..].find(quote)?;
    Some(s[start..start + end].to_string())
}

fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn push_unique(out: &mut Vec<BoundaryInterface>, item: BoundaryInterface) {
    if !out
        .iter()
        .any(|x| x.kind == item.kind && x.name == item.name)
    {
        out.push(item);
    }
}

fn truncate(s: &str, max: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_cli_http_mcp_and_env_boundaries() {
        let src = r#"
let db = env::var("AGENT_WIKI_DB").unwrap();
match path {
    "/api/search" => handle(),
    "/graph" => graph(),
}
tool_def("wiki_impact", "Compute blast radius");
"#;
        let b = extract_boundaries("src/io/web.rs", src);
        assert!(
            b.iter()
                .any(|x| x.kind == BoundaryKind::EnvVar && x.name == "AGENT_WIKI_DB")
        );
        assert!(
            b.iter()
                .any(|x| x.kind == BoundaryKind::HttpRoute && x.name == "/api/search")
        );
        assert!(
            b.iter()
                .any(|x| x.kind == BoundaryKind::McpTool && x.name == "wiki_impact")
        );
    }

    #[test]
    fn parses_sql_create_table_and_foreign_keys() {
        let sql = "\
CREATE TABLE users (
    id UUID PRIMARY KEY,
    email TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id UUID PRIMARY KEY,
    user_id UUID REFERENCES users(id),
    created_at TIMESTAMP
);
";
        let tables = parse_sql_schema("migrations/001_init.sql", sql);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].name, "users");
        assert!(tables[0].columns[0].is_primary_key);
        assert_eq!(tables[1].name, "sessions");
        assert_eq!(tables[1].foreign_keys.len(), 1);
        assert_eq!(tables[1].foreign_keys[0].target_table, "users");
    }
}
