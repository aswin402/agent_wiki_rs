//! Zero-dependency multi-language structural source-code parser (DeepWiki-Open inspired).
//!
//! Extracts module summaries, import dependencies, and public symbol definitions
//! (structs, enums, traits, classes, interfaces, functions) with exact `file:line`
//! citations across Rust, TypeScript/JavaScript, Python, Go, and `Cargo.toml` / `package.json`.

use std::path::Path;

/// A single extracted public symbol inside a source file with exact `file:line` grounding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeSymbol {
    /// Symbol kind (`struct`, `enum`, `trait`, `fn`, `class`, `interface`, `type`, `dep`).
    pub kind: &'static str,
    /// Canonical symbol identifier.
    pub name: String,
    /// 1-indexed line number where the symbol is defined.
    pub line: usize,
    /// Concise signature or declaration line.
    pub signature: String,
    /// Preceding doc comment if present.
    pub doc: String,
}

/// Complete structural extraction from one source-code file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCodeFile {
    /// Detected language label (`rust`, `typescript`, `javascript`, `python`, `go`, `manifest`).
    pub language: &'static str,
    /// Canonical module name (e.g., `retrieval::packer`, `api/server`).
    pub module_name: String,
    /// Leading module-level docstring or header comment.
    pub module_doc: String,
    /// Total source line count.
    pub line_count: usize,
    /// Imported module/file/crate paths.
    pub imports: Vec<String>,
    /// Extracted public symbols with `file:line` coordinates.
    pub symbols: Vec<CodeSymbol>,
}

/// Returns `true` if `path` is a supported source-code or manifest file for structural indexing.
#[must_use]
pub fn is_supported_code_file(path: &Path) -> bool {
    if let Some(fname) = path.file_name().and_then(|s| s.to_str())
        && matches!(
            fname,
            "Cargo.toml" | "package.json" | "pyproject.toml" | "go.mod"
        )
    {
        return true;
    }
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "go"
            )
        })
}

/// Parses a supported source-code or manifest file into a [`ParsedCodeFile`].
#[must_use]
pub fn parse_code_file(rel_path: &str, raw: &str) -> Option<ParsedCodeFile> {
    let path = Path::new(rel_path);
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let language = match fname {
        "Cargo.toml" | "package.json" | "pyproject.toml" | "go.mod" => "manifest",
        _ => match ext.as_str() {
            "rs" => "rust",
            "ts" | "tsx" => "typescript",
            "js" | "jsx" => "javascript",
            "py" => "python",
            "go" => "go",
            _ => return None,
        },
    };

    let line_count = raw.lines().count();
    let module_name = derive_module_name(rel_path, language);
    let (module_doc, imports, symbols) = match language {
        "rust" => parse_rust(raw),
        "typescript" | "javascript" => parse_ts_js(raw),
        "python" => parse_python(raw),
        "go" => parse_go(raw),
        "manifest" => parse_manifest(fname, raw),
        _ => return None,
    };

    Some(ParsedCodeFile {
        language,
        module_name,
        module_doc,
        line_count,
        imports,
        symbols,
    })
}

fn derive_module_name(rel_path: &str, language: &str) -> String {
    let cleaned = rel_path
        .strip_prefix("src/")
        .unwrap_or(rel_path)
        .trim_end_matches(".rs")
        .trim_end_matches(".ts")
        .trim_end_matches(".tsx")
        .trim_end_matches(".js")
        .trim_end_matches(".jsx")
        .trim_end_matches(".py")
        .trim_end_matches(".go");
    let cleaned = cleaned.strip_suffix("/mod").unwrap_or(cleaned);
    let cleaned = cleaned.strip_suffix("/index").unwrap_or(cleaned);
    if language == "rust" {
        cleaned.replace('/', "::")
    } else {
        cleaned.to_string()
    }
}

fn parse_rust(raw: &str) -> (String, Vec<String>, Vec<CodeSymbol>) {
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();
    let mut pending_doc: Vec<String> = Vec::new();
    let mut in_test_mod = false;

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();

        if t.starts_with("#[cfg(test)]") {
            in_test_mod = true;
            pending_doc.clear();
            continue;
        }
        if in_test_mod {
            continue;
        }

        if let Some(doc) = t.strip_prefix("//!") {
            let d = doc.trim();
            if !d.is_empty() && mod_doc.len() < 4 {
                mod_doc.push(d.to_string());
            }
            continue;
        }
        if let Some(doc) = t.strip_prefix("///") {
            let d = doc.trim();
            if !d.is_empty() && pending_doc.len() < 2 {
                pending_doc.push(d.to_string());
            }
            continue;
        }
        if t.starts_with("#[") {
            continue;
        }

        // Capture `use crate::...` or `pub use ...` imports.
        if let Some(after_use) = t
            .strip_prefix("use ")
            .or_else(|| t.strip_prefix("pub use "))
        {
            let target = after_use.trim_end_matches(';').trim();
            if let Some(crate_path) = target.strip_prefix("crate::") {
                let prefix = crate_path.split("::{").next().unwrap_or(crate_path).trim();
                let mod_parts: Vec<&str> = prefix.split("::").collect();
                let imp = if mod_parts.len() >= 2 {
                    format!("{}::{}", mod_parts[0], mod_parts[1])
                } else {
                    mod_parts[0].to_string()
                };
                if !imp.is_empty() && !imports.contains(&imp) {
                    imports.push(imp);
                }
            }
            pending_doc.clear();
            continue;
        }

        // Capture public type & function declarations.
        if let Some((kind, name)) = extract_rust_pub_symbol(t) {
            symbols.push(CodeSymbol {
                kind,
                name,
                line: line_no,
                signature: truncate_sig(t, 120),
                doc: pending_doc.join(" "),
            });
            pending_doc.clear();
        } else if !t.is_empty() {
            pending_doc.clear();
        }
    }

    symbols.truncate(24);
    (mod_doc.join(" "), imports, symbols)
}

fn extract_rust_pub_symbol(trimmed: &str) -> Option<(&'static str, String)> {
    let rest = trimmed
        .strip_prefix("pub ")
        .or_else(|| trimmed.strip_prefix("pub(crate) "))?;
    let rest = rest
        .strip_prefix("async ")
        .or_else(|| rest.strip_prefix("const "))
        .or_else(|| rest.strip_prefix("unsafe "))
        .unwrap_or(rest);

    for (kw, kind) in [
        ("struct ", "struct"),
        ("enum ", "enum"),
        ("trait ", "trait"),
        ("fn ", "fn"),
        ("type ", "type"),
    ] {
        if let Some(after) = rest.strip_prefix(kw) {
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some((kind, name));
            }
        }
    }
    None
}

fn parse_ts_js(raw: &str) -> (String, Vec<String>, Vec<CodeSymbol>) {
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if idx < 10 && (t.starts_with("//") || t.starts_with('*')) {
            let clean = t.trim_start_matches(['/', '*', ' ']).trim();
            if !clean.is_empty() && mod_doc.len() < 3 {
                mod_doc.push(clean.to_string());
            }
        }
        if t.starts_with("import ")
            && let Some(from_idx) = t.find(" from ")
        {
            let target = t[from_idx + 6..]
                .trim()
                .trim_end_matches(';')
                .trim_matches(['\'', '"']);
            if !target.is_empty() && !imports.contains(&target.to_string()) {
                imports.push(target.to_string());
            }
            continue;
        }
        if let Some(after_exp) = t.strip_prefix("export ") {
            let rest = after_exp
                .strip_prefix("default ")
                .unwrap_or(after_exp)
                .strip_prefix("async ")
                .unwrap_or(after_exp);
            for (kw, kind) in [
                ("class ", "class"),
                ("interface ", "interface"),
                ("type ", "type"),
                ("function ", "fn"),
                ("const ", "fn"),
            ] {
                if let Some(after) = rest.strip_prefix(kw) {
                    let name: String = after
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                        .collect();
                    if !name.is_empty() {
                        symbols.push(CodeSymbol {
                            kind,
                            name,
                            line: line_no,
                            signature: truncate_sig(t, 120),
                            doc: String::new(),
                        });
                        break;
                    }
                }
            }
        }
    }

    symbols.truncate(24);
    (mod_doc.join(" "), imports, symbols)
}

fn parse_python(raw: &str) -> (String, Vec<String>, Vec<CodeSymbol>) {
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if idx < 5 && t.starts_with("\"\"\"") {
            let clean = t.trim_matches('"').trim();
            if !clean.is_empty() {
                mod_doc.push(clean.to_string());
            }
        }
        if let Some(rest) = t.strip_prefix("from ")
            && let Some((mod_path, _)) = rest.split_once(" import ")
        {
            let m = mod_path.trim().to_string();
            if !m.is_empty() && !imports.contains(&m) {
                imports.push(m);
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("import ") {
            let m = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_end_matches(',');
            if !m.is_empty() && !imports.contains(&m.to_string()) {
                imports.push(m.to_string());
            }
            continue;
        }
        // Only top-level defs/classes (no leading indentation).
        if !line.starts_with(' ') && !line.starts_with('\t') {
            for (kw, kind) in [("class ", "class"), ("def ", "fn"), ("async def ", "fn")] {
                if let Some(after) = t.strip_prefix(kw) {
                    let name: String = after
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !name.is_empty() && !name.starts_with('_') {
                        symbols.push(CodeSymbol {
                            kind,
                            name,
                            line: line_no,
                            signature: truncate_sig(t, 120),
                            doc: String::new(),
                        });
                        break;
                    }
                }
            }
        }
    }

    symbols.truncate(24);
    (mod_doc.join(" "), imports, symbols)
}

fn parse_go(raw: &str) -> (String, Vec<String>, Vec<CodeSymbol>) {
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if idx < 6
            && let Some(c) = t.strip_prefix("//")
        {
            let clean = c.trim();
            if !clean.is_empty() {
                mod_doc.push(clean.to_string());
            }
        }
        if t.starts_with('"') && t.ends_with('"') && t.len() > 2 && t.contains('/') {
            let imp = t.trim_matches('"').to_string();
            if !imports.contains(&imp) {
                imports.push(imp);
            }
        }
        if let Some(after) = t.strip_prefix("type ") {
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if name.chars().next().is_some_and(char::is_uppercase) {
                let kind = if after.contains("interface") {
                    "interface"
                } else {
                    "struct"
                };
                symbols.push(CodeSymbol {
                    kind,
                    name,
                    line: line_no,
                    signature: truncate_sig(t, 120),
                    doc: String::new(),
                });
            }
        } else if let Some(after) = t.strip_prefix("func ") {
            let fn_part = after
                .strip_prefix('(')
                .and_then(|r| r.split_once(')').map(|(_, rest)| rest.trim()))
                .unwrap_or(after);
            let name: String = fn_part
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if name.chars().next().is_some_and(char::is_uppercase) {
                symbols.push(CodeSymbol {
                    kind: "fn",
                    name,
                    line: line_no,
                    signature: truncate_sig(t, 120),
                    doc: String::new(),
                });
            }
        }
    }

    symbols.truncate(24);
    (mod_doc.join(" "), imports, symbols)
}

fn parse_manifest(fname: &str, raw: &str) -> (String, Vec<String>, Vec<CodeSymbol>) {
    let mut symbols = Vec::new();
    let mut in_deps = false;
    for (idx, line) in raw.lines().enumerate() {
        let t = line.trim();
        if fname == "Cargo.toml" {
            if t.starts_with('[') {
                in_deps = t == "[dependencies]";
                continue;
            }
            if in_deps && let Some((dep, _)) = t.split_once('=') {
                let name = dep.trim().to_string();
                if !name.is_empty() && !name.starts_with('#') {
                    symbols.push(CodeSymbol {
                        kind: "dep",
                        name,
                        line: idx + 1,
                        signature: truncate_sig(t, 100),
                        doc: String::new(),
                    });
                }
            }
        }
    }
    (format!("Package manifest {fname}"), Vec::new(), symbols)
}

fn truncate_sig(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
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
    fn parses_rust_imports_and_pub_symbols_with_line_numbers() {
        let src = "\
//! Core retrieval module.
use crate::graph::HypergraphStore;
use crate::model::NodeId;

/// Main search result.
pub struct SearchHit {
    pub id: NodeId,
}

pub fn run_search(store: &HypergraphStore) -> Vec<SearchHit> {
    Vec::new()
}
";
        let parsed = parse_code_file("src/retrieval/search.rs", src).expect("parse rust");
        assert_eq!(parsed.language, "rust");
        assert_eq!(parsed.module_name, "retrieval::search");
        assert!(
            parsed
                .imports
                .contains(&"graph::HypergraphStore".to_string())
        );
        assert_eq!(parsed.symbols.len(), 2);
        assert_eq!(parsed.symbols[0].name, "SearchHit");
        assert_eq!(parsed.symbols[0].line, 6);
        assert_eq!(parsed.symbols[1].name, "run_search");
        assert_eq!(parsed.symbols[1].line, 10);
    }
}
