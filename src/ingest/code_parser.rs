//! Zero-dependency polyglot structural source-code, call-graph, inheritance, and complexity parser
//! (inspired by `DeepWiki-Open`, `CodeWiki`, and `deepwiki-rs` / Litho).
//!
//! Extracts module summaries, imports (`CodeImports`), public symbol definitions (`CodeDefines`
//! with exact `file:line`), symbol-level call relations (`CodeCalls`), trait/class inheritance
//! (`CodeExtends`), and McCabe-style branch complexity across Rust, TypeScript/JavaScript,
//! Python, Go, Java, C#, C/C++, and package manifests.

use std::collections::BTreeSet;
use std::path::Path;

/// A single extracted public symbol inside a source file with exact `file:line` grounding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeSymbol {
    /// Symbol kind (`struct`, `enum`, `trait`, `fn`, `const`, `static`, `class`, `interface`, `type`, `dep`).
    pub kind: &'static str,
    /// Canonical symbol identifier.
    pub name: String,
    /// 1-indexed line number where the symbol is defined.
    pub line: usize,
    /// Concise signature or declaration line.
    pub signature: String,
    /// Compact grounded body excerpt (struct fields, enum variants, `const` literals, `impl Default` values).
    pub body: String,
    /// Preceding doc comment if present.
    pub doc: String,
}

/// Complete structural extraction from one source-code file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCodeFile {
    /// Detected language label (`rust`, `typescript`, `javascript`, `python`, `go`, `java`, `csharp`, `cpp`, `manifest`).
    pub language: &'static str,
    /// Canonical module name (e.g., `retrieval::packer`, `api/server`).
    pub module_name: String,
    /// Leading module-level docstring or header comment.
    pub module_doc: String,
    /// Total source line count.
    pub line_count: usize,
    /// Estimated branch complexity (`1 + branch decisions`).
    pub complexity: usize,
    /// Imported module/file/crate paths (`CodeImports`).
    pub imports: Vec<String>,
    /// Extracted public symbols with `file:line` coordinates (`CodeDefines`).
    pub symbols: Vec<CodeSymbol>,
    /// Extracted `(caller_symbol_or_module, callee_identifier)` pairs (`CodeCalls`).
    pub calls: Vec<(String, String)>,
    /// Extracted `(child_type, parent_trait_or_class)` pairs (`CodeExtends`).
    pub extends: Vec<(String, String)>,
}

/// Returns `true` if `path` is a supported source-code or manifest file for structural indexing.
#[must_use]
pub fn is_supported_code_file(path: &Path) -> bool {
    if let Some(fname) = path.file_name().and_then(|s| s.to_str())
        && matches!(
            fname,
            "Cargo.toml" | "package.json" | "pyproject.toml" | "go.mod" | "pom.xml"
        )
    {
        return true;
    }
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "rs" | "ts"
                    | "tsx"
                    | "js"
                    | "jsx"
                    | "py"
                    | "go"
                    | "java"
                    | "cs"
                    | "c"
                    | "h"
                    | "cc"
                    | "cpp"
                    | "hpp"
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
        "Cargo.toml" | "package.json" | "pyproject.toml" | "go.mod" | "pom.xml" => "manifest",
        _ => match ext.as_str() {
            "rs" => "rust",
            "ts" | "tsx" => "typescript",
            "js" | "jsx" => "javascript",
            "py" => "python",
            "go" => "go",
            "java" => "java",
            "cs" => "csharp",
            "c" | "h" | "cc" | "cpp" | "hpp" => "cpp",
            _ => return None,
        },
    };

    let line_count = raw.lines().count();
    let module_name = derive_module_name(rel_path, language);
    let complexity = estimate_complexity(raw, language);
    let (module_doc, imports, symbols, calls, extends) = match language {
        "rust" => parse_rust(raw, &module_name),
        "typescript" | "javascript" => parse_ts_js(raw, &module_name),
        "python" => parse_python(raw, &module_name),
        "go" => parse_go(raw, &module_name),
        "java" | "csharp" => parse_java_csharp(raw, &module_name),
        "cpp" => parse_cpp(raw, &module_name),
        "manifest" => {
            let (doc, imps, syms) = parse_manifest(fname, raw);
            (doc, imps, syms, Vec::new(), Vec::new())
        }
        _ => return None,
    };

    Some(ParsedCodeFile {
        language,
        module_name,
        module_doc,
        line_count,
        complexity,
        imports,
        symbols,
        calls,
        extends,
    })
}

fn derive_module_name(rel_path: &str, language: &str) -> String {
    let mut cleaned = rel_path.strip_prefix("src/").unwrap_or(rel_path);
    for suffix in [
        ".rs", ".tsx", ".ts", ".jsx", ".js", ".py", ".go", ".java", ".cs", ".cpp", ".hpp", ".cc",
        ".c", ".h",
    ] {
        cleaned = cleaned.strip_suffix(suffix).unwrap_or(cleaned);
    }
    cleaned = cleaned.strip_suffix("/mod").unwrap_or(cleaned);
    cleaned = cleaned.strip_suffix("/index").unwrap_or(cleaned);
    if language == "rust" {
        cleaned.replace('/', "::")
    } else {
        cleaned.to_string()
    }
}

fn estimate_complexity(raw: &str, language: &str) -> usize {
    if language == "manifest" {
        return 1;
    }
    let mut score = 1_usize;
    let mut in_test = false;
    for line in raw.lines() {
        let t = line.trim();
        if language == "rust" && t.starts_with("#[cfg(test)]") {
            in_test = true;
        }
        if in_test || t.starts_with("//") || t.starts_with('#') || t.starts_with('*') {
            continue;
        }
        for kw in [
            "if ", "else if ", "for ", "while ", "match ", "case ", "catch ", "elif ",
        ] {
            if t.contains(kw) {
                score += 1;
            }
        }
        score += t.matches("&&").count();
        score += t.matches("||").count();
    }
    score
}

type ParseTuple = (
    String,
    Vec<String>,
    Vec<CodeSymbol>,
    Vec<(String, String)>,
    Vec<(String, String)>,
);

fn parse_rust(raw: &str, module_name: &str) -> ParseTuple {
    let lines: Vec<&str> = raw.lines().collect();
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols: Vec<CodeSymbol> = Vec::new();
    let mut default_bodies: std::collections::BTreeMap<String, String> =
        std::collections::BTreeMap::new();
    let mut calls_set: BTreeSet<(String, String)> = BTreeSet::new();
    let mut extends_set: BTreeSet<(String, String)> = BTreeSet::new();
    let mut pending_doc: Vec<String> = Vec::new();
    let mut in_test_mod = false;
    let mut current_fn: Option<String> = None;

    for (idx, &line) in lines.iter().enumerate() {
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
        if t.starts_with("//") || t.starts_with("#[") {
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

        // Capture trait implementations: `impl Trait for Type` (including `impl Default for Type` body!).
        if let Some((child, parent)) = extract_rust_impl_for(t) {
            if parent == "Default" {
                let body = extract_brace_block(&lines, idx, 18, 720);
                if !body.is_empty() {
                    default_bodies.entry(child.clone()).or_insert(body);
                }
            }
            extends_set.insert((child, parent));
        }

        // Track enclosing function (both `pub fn` and private `fn`) for accurate call edges!
        if let Some(fn_name) = extract_rust_any_fn(t) {
            current_fn = Some(fn_name);
        }

        // Capture public declarations + top-level UPPER_SNAKE_CASE `const` / `static` constants.
        if let Some((kind, name)) = extract_rust_symbol(line, t) {
            if kind == "fn" {
                current_fn = Some(name.clone());
                if let Some(brace) = t.find('{') {
                    extract_calls_in_line(&t[brace + 1..], &name, &mut calls_set);
                }
            }
            let body = match kind {
                "struct" | "enum" | "trait" => extract_brace_block(&lines, idx, 18, 720),
                "const" | "static" | "type" => extract_stmt_block(&lines, idx, 5, 280),
                _ => String::new(),
            };
            let sig_src = if matches!(kind, "const" | "static") && !body.is_empty() {
                body.lines().next().unwrap_or(t)
            } else {
                t
            };
            symbols.push(CodeSymbol {
                kind,
                name,
                line: line_no,
                signature: truncate_sig(sig_src, 140),
                body,
                doc: pending_doc.join(" "),
            });
            pending_doc.clear();
            continue;
        } else if !t.is_empty() {
            pending_doc.clear();
        }

        // Extract identifier calls `callee(` inside function bodies.
        let caller = current_fn.as_deref().unwrap_or(module_name);
        extract_calls_in_line(t, caller, &mut calls_set);
    }

    // Attach captured `impl Default for Type` blocks directly onto their owning struct/enum symbol!
    for sym in &mut symbols {
        if matches!(sym.kind, "struct" | "enum")
            && let Some(def_body) = default_bodies.get(&sym.name)
        {
            if !sym.body.is_empty() {
                sym.body.push_str("\n\n// Default:\n");
            }
            sym.body.push_str(def_body);
        }
    }

    // Keep high-signal declarations (structs, enums, consts, traits, types) first before truncating.
    if symbols.len() > 32 {
        symbols.sort_by_key(|s| match s.kind {
            "struct" | "enum" => (0_u8, s.line),
            "const" | "static" => (1_u8, s.line),
            "trait" | "type" => (2_u8, s.line),
            _ => (3_u8, s.line),
        });
        symbols.truncate(32);
        symbols.sort_by_key(|s| s.line);
    }
    let calls: Vec<_> = calls_set.into_iter().take(64).collect();
    let extends: Vec<_> = extends_set.into_iter().take(24).collect();
    (mod_doc.join(" "), imports, symbols, calls, extends)
}

fn extract_rust_impl_for(trimmed: &str) -> Option<(String, String)> {
    let rest = trimmed.strip_prefix("impl")?;
    if !rest.starts_with(' ') && !rest.starts_with('<') {
        return None;
    }
    let (lhs, rhs) = rest.split_once(" for ")?;
    let trait_part = lhs
        .rsplit('>')
        .next()
        .unwrap_or(lhs)
        .trim()
        .rsplit("::")
        .next()
        .unwrap_or("")
        .split('<')
        .next()
        .unwrap_or("")
        .trim();
    let type_part = rhs
        .split(['<', '{', ' '])
        .next()
        .unwrap_or("")
        .rsplit("::")
        .next()
        .unwrap_or("")
        .trim();
    if is_valid_ident(trait_part) && is_valid_ident(type_part) {
        Some((type_part.to_string(), trait_part.to_string()))
    } else {
        None
    }
}

fn extract_rust_any_fn(trimmed: &str) -> Option<String> {
    let mut rest = trimmed;
    for prefix in ["pub(crate) ", "pub ", "async ", "const ", "unsafe "] {
        if let Some(after) = rest.strip_prefix(prefix) {
            rest = after;
        }
    }
    let after = rest.strip_prefix("fn ")?;
    let name: String = after
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() { None } else { Some(name) }
}

fn extract_rust_symbol(raw_line: &str, trimmed: &str) -> Option<(&'static str, String)> {
    // Top-level private UPPER_SNAKE_CASE `const` / `static` (e.g., `const WAL_MAGIC: ... = ...;`).
    let is_top_level = !raw_line.starts_with(' ') && !raw_line.starts_with('\t');
    if is_top_level {
        for (kw, kind) in [("const ", "const"), ("static ", "static")] {
            if let Some(after) = trimmed.strip_prefix(kw)
                && !after.starts_with("fn ")
            {
                let name = take_ident(after);
                if name.len() >= 3
                    && name
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                {
                    return Some((kind, name));
                }
            }
        }
    }

    let rest = trimmed
        .strip_prefix("pub ")
        .or_else(|| trimmed.strip_prefix("pub(crate) "))?;

    // Check `pub const NAME: ...` / `pub static NAME: ...` BEFORE stripping `const ` for `pub const fn`!
    if let Some(after_const) = rest.strip_prefix("const ")
        && !after_const.starts_with("fn ")
        && !after_const.starts_with("unsafe ")
    {
        let name = take_ident(after_const);
        if !name.is_empty() {
            return Some(("const", name));
        }
    }
    if let Some(after_static) = rest.strip_prefix("static ") {
        let name = take_ident(after_static.strip_prefix("mut ").unwrap_or(after_static));
        if !name.is_empty() {
            return Some(("static", name));
        }
    }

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
            let name = take_ident(after);
            if !name.is_empty() {
                return Some((kind, name));
            }
        }
    }
    None
}

/// Extracts a compact brace-delimited block (`struct` / `enum` / `trait` / `impl Default` / `interface`),
/// stripping verbose inner doc comments so all fields, variants, and default values fit densely.
fn extract_brace_block(
    lines: &[&str],
    start_idx: usize,
    max_lines: usize,
    max_chars: usize,
) -> String {
    let mut out_lines: Vec<String> = Vec::new();
    let mut depth = 0_usize;
    let mut saw_open = false;
    let mut total_chars = 0_usize;

    for (offset, &raw_line) in lines[start_idx..].iter().enumerate() {
        let t = raw_line.trim();
        // Keep header line verbatim; inside body skip doc/attribute clutter so fields & values fit!
        let skip_clutter = offset > 0
            && (t.is_empty()
                || t.starts_with("///")
                || t.starts_with("//!")
                || t.starts_with("//")
                || t.starts_with("#["));

        let opens = t.chars().filter(|&c| c == '{').count();
        let closes = t.chars().filter(|&c| c == '}').count();
        if opens > 0 {
            saw_open = true;
        }
        depth = depth.saturating_add(opens).saturating_sub(closes);

        if !skip_clutter {
            let line_clean = if offset == 0 {
                t.to_string()
            } else {
                format!("  {t}")
            };
            if total_chars + line_clean.len() + 1 > max_chars || out_lines.len() >= max_lines {
                out_lines.push("  // ...".to_string());
                break;
            }
            total_chars += line_clean.len() + 1;
            out_lines.push(line_clean);
        }

        if saw_open && depth == 0 {
            break;
        }
        // Tuple struct / unit struct / single-line declaration ending with `;` before any `{`.
        if !saw_open && t.ends_with(';') {
            break;
        }
        if offset >= max_lines * 3 {
            break;
        }
    }
    out_lines.join("\n")
}

/// Extracts a single- or multi-line statement (`const`, `static`, `type`) up to its terminating `;`.
fn extract_stmt_block(
    lines: &[&str],
    start_idx: usize,
    max_lines: usize,
    max_chars: usize,
) -> String {
    let mut parts = Vec::new();
    let mut chars = 0_usize;
    for &raw_line in lines[start_idx..].iter().take(max_lines) {
        let t = raw_line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if chars + t.len() + 1 > max_chars {
            parts.push(truncate_sig(t, max_chars.saturating_sub(chars)));
            break;
        }
        chars += t.len() + 1;
        parts.push(t.to_string());
        if t.ends_with(';') {
            break;
        }
    }
    parts.join(" ")
}

fn parse_ts_js(raw: &str, module_name: &str) -> ParseTuple {
    let lines: Vec<&str> = raw.lines().collect();
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();
    let mut calls_set = BTreeSet::new();
    let mut extends_set = BTreeSet::new();
    let mut current_fn: Option<String> = None;

    for (idx, &line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if idx < 10 && (t.starts_with("//") || t.starts_with('*')) {
            let clean = t.trim_start_matches(['/', '*', ' ']).trim();
            if !clean.is_empty() && mod_doc.len() < 3 {
                mod_doc.push(clean.to_string());
            }
        }
        if t.starts_with("//") || t.starts_with('*') {
            continue;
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

        // Capture `class Child extends Parent` / `implements Iface`.
        if let Some(cls_pos) = t.find("class ") {
            let after_cls = &t[cls_pos + 6..];
            let child = take_ident(after_cls);
            if !child.is_empty() {
                if let Some((_, ext_rest)) = after_cls.split_once(" extends ") {
                    let parent = take_ident(ext_rest.trim());
                    if !parent.is_empty() {
                        extends_set.insert((child.clone(), parent));
                    }
                }
                if let Some((_, imp_rest)) = after_cls.split_once(" implements ") {
                    let iface = take_ident(imp_rest.trim());
                    if !iface.is_empty() {
                        extends_set.insert((child, iface));
                    }
                }
            }
        }

        if let Some(after_exp) = t.strip_prefix("export ") {
            let rest = after_exp
                .strip_prefix("default ")
                .unwrap_or(after_exp)
                .strip_prefix("async ")
                .unwrap_or(after_exp);
            let mut matched_decl = false;
            for (kw, kind) in [
                ("class ", "class"),
                ("interface ", "interface"),
                ("enum ", "enum"),
                ("type ", "type"),
                ("function ", "fn"),
                ("const ", "const"),
            ] {
                if let Some(after) = rest.strip_prefix(kw) {
                    let name: String = after
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                        .collect();
                    if !name.is_empty() {
                        if kind == "fn" || kind == "class" {
                            current_fn = Some(name.clone());
                        }
                        let body = match kind {
                            "class" | "interface" | "enum" => {
                                extract_brace_block(&lines, idx, 16, 600)
                            }
                            "const" | "type" => extract_stmt_block(&lines, idx, 4, 240),
                            _ => String::new(),
                        };
                        symbols.push(CodeSymbol {
                            kind,
                            name,
                            line: line_no,
                            signature: truncate_sig(t, 120),
                            body,
                            doc: String::new(),
                        });
                        matched_decl = true;
                        break;
                    }
                }
            }
            if matched_decl {
                continue;
            }
        } else if let Some(after_fn) = t
            .strip_prefix("async function ")
            .or_else(|| t.strip_prefix("function "))
        {
            let name = take_ident(after_fn);
            if !name.is_empty() {
                current_fn = Some(name);
                continue;
            }
        }

        let caller = current_fn.as_deref().unwrap_or(module_name);
        extract_calls_in_line(t, caller, &mut calls_set);
    }

    symbols.truncate(24);
    (
        mod_doc.join(" "),
        imports,
        symbols,
        calls_set.into_iter().take(64).collect(),
        extends_set.into_iter().take(24).collect(),
    )
}

fn parse_python(raw: &str, module_name: &str) -> ParseTuple {
    let lines: Vec<&str> = raw.lines().collect();
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();
    let mut calls_set = BTreeSet::new();
    let mut extends_set = BTreeSet::new();
    let mut current_fn: Option<String> = None;

    for (idx, &line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if idx < 5 && t.starts_with("\"\"\"") {
            let clean = t.trim_matches('"').trim();
            if !clean.is_empty() {
                mod_doc.push(clean.to_string());
            }
        }
        if t.starts_with('#') {
            continue;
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
            let mut matched_decl = false;
            for (kw, kind) in [("class ", "class"), ("def ", "fn"), ("async def ", "fn")] {
                if let Some(after) = t.strip_prefix(kw) {
                    let name = take_ident(after);
                    if !name.is_empty() && !name.starts_with('_') {
                        if kind == "class"
                            && let Some(paren) = after.find('(')
                            && let Some(close) = after[paren + 1..].find(')')
                        {
                            for base in after[paren + 1..paren + 1 + close].split(',') {
                                let b = take_ident(base.trim());
                                if !b.is_empty() && b != "object" {
                                    extends_set.insert((name.clone(), b));
                                }
                            }
                        }
                        current_fn = Some(name.clone());
                        let body = if kind == "class" {
                            extract_indented_block(&lines, idx, 14, 520)
                        } else {
                            String::new()
                        };
                        symbols.push(CodeSymbol {
                            kind,
                            name,
                            line: line_no,
                            signature: truncate_sig(t, 120),
                            body,
                            doc: String::new(),
                        });
                        matched_decl = true;
                        break;
                    }
                }
            }
            if matched_decl {
                continue;
            }
        }

        let caller = current_fn.as_deref().unwrap_or(module_name);
        extract_calls_in_line(t, caller, &mut calls_set);
    }

    symbols.truncate(24);
    (
        mod_doc.join(" "),
        imports,
        symbols,
        calls_set.into_iter().take(64).collect(),
        extends_set.into_iter().take(24).collect(),
    )
}

fn parse_go(raw: &str, module_name: &str) -> ParseTuple {
    let lines: Vec<&str> = raw.lines().collect();
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();
    let mut calls_set = BTreeSet::new();
    let mut current_fn: Option<String> = None;

    for (idx, &line) in lines.iter().enumerate() {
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
        if t.starts_with("//") {
            continue;
        }
        if t.starts_with('"') && t.ends_with('"') && t.len() > 2 && t.contains('/') {
            let imp = t.trim_matches('"').to_string();
            if !imports.contains(&imp) {
                imports.push(imp);
            }
            continue;
        }
        if let Some(after) = t.strip_prefix("type ") {
            let name = take_ident(after);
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
                    body: extract_brace_block(&lines, idx, 16, 600),
                    doc: String::new(),
                });
                continue;
            }
        } else if let Some(after) = t.strip_prefix("func ") {
            let fn_part = after
                .strip_prefix('(')
                .and_then(|r| r.split_once(')').map(|(_, rest)| rest.trim()))
                .unwrap_or(after);
            let name = take_ident(fn_part);
            if !name.is_empty() {
                current_fn = Some(name.clone());
                if name.chars().next().is_some_and(char::is_uppercase) {
                    symbols.push(CodeSymbol {
                        kind: "fn",
                        name,
                        line: line_no,
                        signature: truncate_sig(t, 120),
                        body: String::new(),
                        doc: String::new(),
                    });
                }
                continue;
            }
        }

        let caller = current_fn.as_deref().unwrap_or(module_name);
        extract_calls_in_line(t, caller, &mut calls_set);
    }

    symbols.truncate(24);
    (
        mod_doc.join(" "),
        imports,
        symbols,
        calls_set.into_iter().take(64).collect(),
        Vec::new(),
    )
}

fn parse_java_csharp(raw: &str, module_name: &str) -> ParseTuple {
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();
    let mut calls_set = BTreeSet::new();
    let mut extends_set = BTreeSet::new();
    let mut current_fn: Option<String> = None;

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if idx < 8 && (t.starts_with("//") || t.starts_with('*')) {
            let clean = t.trim_start_matches(['/', '*', ' ']).trim();
            if !clean.is_empty() && mod_doc.len() < 3 {
                mod_doc.push(clean.to_string());
            }
        }
        if t.starts_with("//") || t.starts_with('*') {
            continue;
        }
        if let Some(imp) = t
            .strip_prefix("import ")
            .or_else(|| t.strip_prefix("using "))
        {
            let clean = imp.trim_end_matches(';').trim().to_string();
            if !clean.is_empty() && !imports.contains(&clean) {
                imports.push(clean);
            }
            continue;
        }

        if let Some(after_pub) = t.strip_prefix("public ") {
            let rest = after_pub
                .strip_prefix("static ")
                .or_else(|| after_pub.strip_prefix("final "))
                .or_else(|| after_pub.strip_prefix("abstract "))
                .or_else(|| after_pub.strip_prefix("sealed "))
                .or_else(|| after_pub.strip_prefix("async "))
                .unwrap_or(after_pub);

            let mut matched_type = false;
            for (kw, kind) in [
                ("class ", "class"),
                ("interface ", "interface"),
                ("record ", "struct"),
                ("struct ", "struct"),
                ("enum ", "enum"),
            ] {
                if let Some(after) = rest.strip_prefix(kw) {
                    let name = take_ident(after);
                    if !name.is_empty() {
                        if let Some((_, ext)) = after.split_once(" extends ") {
                            let base = take_ident(ext.trim());
                            if !base.is_empty() {
                                extends_set.insert((name.clone(), base));
                            }
                        } else if let Some((_, col)) = after.split_once(" : ") {
                            let base = take_ident(col.trim());
                            if !base.is_empty() {
                                extends_set.insert((name.clone(), base));
                            }
                        }
                        if let Some((_, imp)) = after.split_once(" implements ") {
                            let iface = take_ident(imp.trim());
                            if !iface.is_empty() {
                                extends_set.insert((name.clone(), iface));
                            }
                        }
                        current_fn = Some(name.clone());
                        symbols.push(CodeSymbol {
                            kind,
                            name,
                            line: line_no,
                            signature: truncate_sig(t, 120),
                            body: String::new(),
                            doc: String::new(),
                        });
                        matched_type = true;
                        break;
                    }
                }
            }
            if matched_type {
                continue;
            }

            // Public method signature: `<ReturnType> <MethodName>(`.
            if let Some(paren) = rest.find('(') {
                let before = rest[..paren].trim();
                let parts: Vec<&str> = before.split_whitespace().collect();
                if parts.len() >= 2
                    && let Some(&mname) = parts.last()
                    && is_valid_ident(mname)
                {
                    current_fn = Some(mname.to_string());
                    symbols.push(CodeSymbol {
                        kind: "fn",
                        name: mname.to_string(),
                        line: line_no,
                        signature: truncate_sig(t, 120),
                        body: String::new(),
                        doc: String::new(),
                    });
                    continue;
                }
            }
        }

        let caller = current_fn.as_deref().unwrap_or(module_name);
        extract_calls_in_line(t, caller, &mut calls_set);
    }

    symbols.truncate(24);
    (
        mod_doc.join(" "),
        imports,
        symbols,
        calls_set.into_iter().take(64).collect(),
        extends_set.into_iter().take(24).collect(),
    )
}

fn parse_cpp(raw: &str, module_name: &str) -> ParseTuple {
    let mut mod_doc = Vec::new();
    let mut imports = Vec::new();
    let mut symbols = Vec::new();
    let mut calls_set = BTreeSet::new();
    let mut extends_set = BTreeSet::new();
    let mut current_fn: Option<String> = None;

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let t = line.trim();
        if idx < 8 && (t.starts_with("//") || t.starts_with('*')) {
            let clean = t.trim_start_matches(['/', '*', ' ']).trim();
            if !clean.is_empty() && mod_doc.len() < 3 {
                mod_doc.push(clean.to_string());
            }
        }
        if t.starts_with("//") || t.starts_with('*') {
            continue;
        }
        if let Some(inc) = t.strip_prefix("#include") {
            let header = inc.trim().trim_matches(['"', '<', '>']);
            if !header.is_empty() && !imports.contains(&header.to_string()) {
                imports.push(header.to_string());
            }
            continue;
        }
        for (kw, kind) in [("class ", "class"), ("struct ", "struct")] {
            if let Some(after) = t.strip_prefix(kw) {
                let name = take_ident(after);
                if !name.is_empty() && !t.ends_with(';') {
                    if let Some((_, base_part)) = after.split_once(':') {
                        let clean_base = base_part
                            .trim()
                            .trim_start_matches("public ")
                            .trim_start_matches("protected ")
                            .trim_start_matches("private ");
                        let base = take_ident(clean_base.trim());
                        if !base.is_empty() {
                            extends_set.insert((name.clone(), base));
                        }
                    }
                    symbols.push(CodeSymbol {
                        kind,
                        name,
                        line: line_no,
                        signature: truncate_sig(t, 120),
                        body: String::new(),
                        doc: String::new(),
                    });
                }
            }
        }
        if !line.starts_with(' ')
            && !line.starts_with('\t')
            && !t.starts_with('#')
            && let Some(paren) = t.find('(')
            && (t.ends_with('{') || t.ends_with(')'))
        {
            let before = t[..paren].trim();
            let cand = before
                .split_whitespace()
                .last()
                .unwrap_or("")
                .trim_start_matches(['*', '&'])
                .rsplit("::")
                .next()
                .unwrap_or("");
            if is_valid_ident(cand) && !is_ignored_call(cand) {
                current_fn = Some(cand.to_string());
                symbols.push(CodeSymbol {
                    kind: "fn",
                    name: cand.to_string(),
                    line: line_no,
                    signature: truncate_sig(t, 120),
                    body: String::new(),
                    doc: String::new(),
                });
                continue;
            }
        }

        let caller = current_fn.as_deref().unwrap_or(module_name);
        extract_calls_in_line(t, caller, &mut calls_set);
    }

    symbols.truncate(24);
    (
        mod_doc.join(" "),
        imports,
        symbols,
        calls_set.into_iter().take(64).collect(),
        extends_set.into_iter().take(24).collect(),
    )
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
                        body: String::new(),
                        doc: String::new(),
                    });
                }
            }
        }
    }
    (format!("Package manifest {fname}"), Vec::new(), symbols)
}

fn extract_calls_in_line(line: &str, caller: &str, out: &mut BTreeSet<(String, String)>) {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if !in_str && bytes[i] == b'(' && i > 0 {
            let mut end = i;
            // Skip optional Rust turbofish `::<...>` before `(`.
            if end >= 2 && bytes[end - 1] == b'>' {
                let mut j = end - 1;
                while j > 0 && bytes[j] != b'<' {
                    j -= 1;
                }
                if j >= 2 && &bytes[j - 2..j] == b"::" {
                    end = j - 2;
                }
            }
            let mut start = end;
            while start > 0
                && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_')
            {
                start -= 1;
            }
            if start < end {
                let ident = &line[start..end];
                if ident.len() >= 3
                    && is_valid_ident(ident)
                    && ident != caller
                    && !is_ignored_call(ident)
                {
                    out.insert((caller.to_string(), ident.to_string()));
                }
            }
        }
        i += 1;
    }
}

fn take_ident(s: &str) -> String {
    s.chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_ignored_call(ident: &str) -> bool {
    matches!(
        ident,
        "if" | "for"
            | "while"
            | "match"
            | "return"
            | "Some"
            | "None"
            | "Ok"
            | "Err"
            | "Vec"
            | "String"
            | "new"
            | "default"
            | "clone"
            | "from"
            | "into"
            | "len"
            | "push"
            | "insert"
            | "get"
            | "iter"
            | "collect"
            | "map"
            | "filter"
            | "unwrap"
            | "expect"
            | "format"
            | "println"
            | "eprintln"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "print"
            | "range"
            | "super"
            | "catch"
            | "switch"
            | "sizeof"
            | "typeof"
    )
}

/// Extracts a compact indented Python class/dataclass body (fields and method headers).
fn extract_indented_block(
    lines: &[&str],
    start_idx: usize,
    max_lines: usize,
    max_chars: usize,
) -> String {
    let mut out = vec![lines[start_idx].trim().to_string()];
    let mut chars = out[0].len();
    for &raw_line in lines[start_idx + 1..].iter().take(max_lines * 2) {
        if raw_line.trim().is_empty() {
            continue;
        }
        if !raw_line.starts_with(' ') && !raw_line.starts_with('\t') {
            break;
        }
        let t = raw_line.trim();
        if t.starts_with('#') {
            continue;
        }
        let line_clean = format!("  {t}");
        if chars + line_clean.len() + 1 > max_chars || out.len() >= max_lines {
            out.push("  # ...".to_string());
            break;
        }
        chars += line_clean.len() + 1;
        out.push(line_clean);
    }
    out.join("\n")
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
    fn parses_rust_imports_symbols_calls_and_trait_impls() {
        let src = "\
//! Core retrieval module.
use crate::graph::HypergraphStore;
use crate::model::NodeId;

/// Main search result.
pub struct SearchHit {
    pub id: NodeId,
}

impl Indexable for SearchHit {}

pub fn run_search(store: &HypergraphStore) -> Vec<SearchHit> {
    if store.node_count() > 0 {
        rank_candidates(store)
    } else {
        Vec::new()
    }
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
        assert!(
            parsed
                .calls
                .contains(&("run_search".to_string(), "rank_candidates".to_string()))
        );
        assert!(
            parsed
                .extends
                .contains(&("SearchHit".to_string(), "Indexable".to_string()))
        );
        assert!(parsed.complexity >= 2);
    }

    #[test]
    fn parses_rust_const_struct_enum_and_default_bodies() {
        let src = "\
const WAL_MAGIC: &[u8; 4] = b\"AWAL\";
pub const Q4_GROUP_SIZE: usize = 32;

/// HNSW parameters.
pub struct HnswConfig {
    /// Max connections per layer.
    pub m: usize,
    pub ef_search: usize,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 12,
            ef_search: 48,
        }
    }
}

pub enum MemR3Action {
    Answer,
    Abstain,
}
";
        let parsed = parse_code_file("src/retrieval/hnsw.rs", src).expect("parse rust rich bodies");
        let wal = parsed
            .symbols
            .iter()
            .find(|s| s.name == "WAL_MAGIC")
            .expect("WAL_MAGIC");
        assert_eq!(wal.kind, "const");
        assert!(wal.body.contains("b\"AWAL\""), "body={}", wal.body);

        let q4 = parsed
            .symbols
            .iter()
            .find(|s| s.name == "Q4_GROUP_SIZE")
            .expect("Q4_GROUP_SIZE");
        assert_eq!(q4.kind, "const");
        assert!(q4.body.contains("32"));

        let cfg = parsed
            .symbols
            .iter()
            .find(|s| s.name == "HnswConfig")
            .expect("HnswConfig");
        assert!(cfg.body.contains("pub m: usize"), "body={}", cfg.body);
        assert!(cfg.body.contains("m: 12"), "default missing: {}", cfg.body);
        assert!(
            cfg.body.contains("ef_search: 48"),
            "default missing: {}",
            cfg.body
        );

        let act = parsed
            .symbols
            .iter()
            .find(|s| s.name == "MemR3Action")
            .expect("MemR3Action");
        assert!(act.body.contains("Answer") && act.body.contains("Abstain"));
    }

    #[test]
    fn parses_java_and_cpp_inheritance_and_methods() {
        let java = "\
import com.app.Store;
public class OrderService extends BaseService implements Auditable {
    public Receipt checkoutOrder(Cart cart) {
        return chargeCard(cart);
    }
}
";
        let parsed = parse_code_file("src/OrderService.java", java).expect("java");
        assert_eq!(parsed.language, "java");
        assert!(
            parsed
                .extends
                .contains(&("OrderService".to_string(), "BaseService".to_string()))
        );
        assert!(
            parsed
                .calls
                .contains(&("checkoutOrder".to_string(), "chargeCard".to_string()))
        );
    }
}
