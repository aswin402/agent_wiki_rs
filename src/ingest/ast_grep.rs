//! Pure-`std` `ast-grep`-Inspired Polyglot Structural Code Search, Relational Rule Engine & Linter
//! (0 external crates, `#![forbid(unsafe_code)]`, zero C/Tree-sitter FFI).
//!
//! Builds a resilient polyglot **Token-Tree / Concrete Syntax Tree (CST)** across Rust, TypeScript,
//! JavaScript, Python, Go, Java, C#, and C/C++, then evaluates structural patterns and rules with:
//! - **Metavariables (`MetaVarEnv`):** `$VAR` (single structural node/expression with **strict
//!   consistent re-binding**, e.g. `$A == $A`), `$$$` / `$$$ARGS` (variadic sequence wildcard),
//!   and `$_` (anonymous wildcard).
//! - **Relational Rules:** `inside`, `has`, `follows`, and `precedes` threading `MetaVarEnv` across
//!   ancestor, descendant, and sibling statement boundaries (e.g., *"find `.unwrap()` `inside` a
//!   `fn` returning `Result`"*, or *"find `$M.lock()` NOT followed by `$M.unlock()`"*).
//! - **Composite Algebra & Declarative YAML Rules:** `all` / `any` / `not`, YAML rule-pack parser,
//!   and safe metavariable rewrite suggestion templates (`fix:`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::ingest::code_parser::is_supported_code_file;

// =============================================================================
// 1. Polyglot Lexer & Balanced Token-Tree / CST
// =============================================================================

/// Lexical token classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokKind {
    /// Identifier or keyword.
    Ident,
    /// Numeric literal.
    Number,
    /// Quoted string or char literal.
    StrLit,
    /// Multi- or single-char operator / punctuation.
    Punct,
    /// Opening delimiter `(`, `[`, `{`.
    OpenDelim(char),
    /// Closing delimiter `)`, `]`, `}`.
    CloseDelim(char),
}

/// Single source token with byte span and 1-indexed line number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    /// Token class.
    pub kind: TokKind,
    /// Exact source text slice.
    pub text: String,
    /// Start byte offset in source.
    pub start: usize,
    /// Exclusive end byte offset in source.
    pub end: usize,
    /// 1-indexed line number.
    pub line: usize,
}

/// Structural CST node classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CstKind {
    /// Whole source file root.
    File,
    /// Function / method definition (`fn`, `function`, `def`, `func`).
    FunctionDecl,
    /// Type / class / trait / impl declaration (`struct`, `enum`, `trait`, `impl`, `class`, `interface`).
    TypeDecl,
    /// Loop statement (`for`, `while`, `loop`).
    LoopStmt,
    /// Conditional / branch statement (`if`, `match`, `switch`).
    CondStmt,
    /// Braced block `{ ... }`.
    Block,
    /// Parenthesized group `( ... )`.
    ParenGroup,
    /// Bracketed group `[ ... ]`.
    BracketGroup,
    /// Single statement inside a file or block (delimited by `;`, block end, or top-level boundary).
    Statement,
}

impl CstKind {
    /// Canonical lowercase string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::FunctionDecl => "function_decl",
            Self::TypeDecl => "type_decl",
            Self::LoopStmt => "loop_stmt",
            Self::CondStmt => "cond_stmt",
            Self::Block => "block",
            Self::ParenGroup => "paren_group",
            Self::BracketGroup => "bracket_group",
            Self::Statement => "statement",
        }
    }

    /// Parses a canonical or alias kind string (for YAML rules & CLI).
    #[must_use]
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "file" => Some(Self::File),
            "function_decl" | "function" | "fn" | "method" => Some(Self::FunctionDecl),
            "type_decl" | "type" | "struct" | "class" | "impl" | "trait" => Some(Self::TypeDecl),
            "loop_stmt" | "loop" | "for" | "while" => Some(Self::LoopStmt),
            "cond_stmt" | "if" | "match" | "switch" => Some(Self::CondStmt),
            "block" => Some(Self::Block),
            "paren_group" | "paren" => Some(Self::ParenGroup),
            "bracket_group" | "bracket" => Some(Self::BracketGroup),
            "statement" | "stmt" => Some(Self::Statement),
            _ => None,
        }
    }
}

/// Recursive balanced token-tree item used for structural pattern matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyntaxItem {
    /// Single atomic token.
    Tok(Token),
    /// Balanced delimiter group `( ... )`, `[ ... ]`, or `{ ... }`.
    Group {
        /// Opening delimiter character (`'('`, `'['`, or `'{'`).
        delim: char,
        /// Start byte offset (at opening delimiter).
        start: usize,
        /// Exclusive end byte offset (past closing delimiter).
        end: usize,
        /// 1-indexed opening line.
        line: usize,
        /// Child syntax items inside the delimiters.
        items: Vec<Self>,
    },
}

impl SyntaxItem {
    /// Start byte offset in source.
    #[must_use]
    pub const fn start(&self) -> usize {
        match self {
            Self::Tok(t) => t.start,
            Self::Group { start, .. } => *start,
        }
    }

    /// Exclusive end byte offset in source.
    #[must_use]
    pub const fn end(&self) -> usize {
        match self {
            Self::Tok(t) => t.end,
            Self::Group { end, .. } => *end,
        }
    }

    /// 1-indexed start line.
    #[must_use]
    pub const fn line(&self) -> usize {
        match self {
            Self::Tok(t) => t.line,
            Self::Group { line, .. } => *line,
        }
    }

    /// Normalized whitespace-free canonical string representation (for consistent `$VAR` re-binding!).
    #[must_use]
    pub fn canonical_text(&self) -> String {
        match self {
            Self::Tok(t) => t.text.clone(),
            Self::Group { delim, items, .. } => {
                let close = matching_close(*delim);
                let mut out = String::new();
                out.push(*delim);
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    out.push_str(&it.canonical_text());
                }
                out.push(close);
                out
            }
        }
    }
}

/// Arena-allocated CST node with parent/sibling links for $O(1)$ relational rule evaluation.
#[derive(Debug, Clone)]
pub struct CstNode {
    /// Node index inside [`CstTree::nodes`].
    pub id: usize,
    /// Enclosing parent node index (`None` for root `File`).
    pub parent: Option<usize>,
    /// Index among parent's children (for `follows` / `precedes` sibling rules).
    pub sibling_index: usize,
    /// Structural node classification.
    pub kind: CstKind,
    /// Start byte offset in source.
    pub start: usize,
    /// Exclusive end byte offset in source.
    pub end: usize,
    /// 1-indexed start line.
    pub line: usize,
    /// Child CST node indices in source order.
    pub children: Vec<usize>,
    /// Flat balanced syntax items spanning this node (used by pattern matching).
    pub items: Vec<SyntaxItem>,
}

/// Parsed polyglot Concrete Syntax Tree for one source file.
#[derive(Debug, Clone)]
pub struct CstTree {
    /// Original source text.
    pub source: String,
    /// Flat node arena (`nodes[0]` is always `CstKind::File`).
    pub nodes: Vec<CstNode>,
}

impl CstTree {
    /// Parses `source` into a resilient balanced polyglot CST (`is_python` enables `#` line comments).
    #[must_use]
    pub fn parse(source: &str, is_python: bool) -> Self {
        let tokens = lex_source(source, is_python, false);
        let root_items = build_syntax_items(&tokens);

        let mut nodes: Vec<CstNode> = Vec::new();
        nodes.push(CstNode {
            id: 0,
            parent: None,
            sibling_index: 0,
            kind: CstKind::File,
            start: 0,
            end: source.len(),
            line: 1,
            children: Vec::new(),
            items: root_items.clone(),
        });

        populate_statements(&root_items, 0, &mut nodes);

        Self {
            source: source.to_string(),
            nodes,
        }
    }

    /// Slices the exact source text for CST node `id`.
    #[must_use]
    pub fn node_text(&self, id: usize) -> &str {
        let n = &self.nodes[id];
        let s = n.start.min(self.source.len());
        let e = n.end.min(self.source.len()).max(s);
        &self.source[s..e]
    }
}

/// Lexes source code (or pattern text when `allow_metavars` is `true`) while skipping comments.
#[must_use]
pub fn lex_source(src: &str, is_python: bool, allow_metavars: bool) -> Vec<Token> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0_usize;
    let mut line = 1_usize;
    let mut out = Vec::new();

    while i < n {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comments: `//` or Python `#` (avoid stripping Rust `#` attributes `#[...]`).
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if is_python && b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comments `/* ... */` (supports nesting).
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1_usize;
            while i < n && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Rust raw string literal `r#"..."#` / `r"..."`.
        if b == b'r' && !is_python && i + 1 < n && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#') {
            let start = i;
            let start_line = line;
            let mut scan = i + 1;
            let mut hashes = 0_usize;
            while scan < n && bytes[scan] == b'#' {
                hashes += 1;
                scan += 1;
            }
            if scan < n && bytes[scan] == b'"' {
                scan += 1;
                while scan < n {
                    if bytes[scan] == b'\n' {
                        line += 1;
                    }
                    if bytes[scan] == b'"' {
                        let mut end_scan = scan + 1;
                        let mut matched = 0_usize;
                        while matched < hashes && end_scan < n && bytes[end_scan] == b'#' {
                            matched += 1;
                            end_scan += 1;
                        }
                        if matched == hashes {
                            scan = end_scan;
                            break;
                        }
                    }
                    scan += 1;
                }
                out.push(Token {
                    kind: TokKind::StrLit,
                    text: src[start..scan].to_string(),
                    start,
                    end: scan,
                    line: start_line,
                });
                i = scan;
                continue;
            }
        }
        // Quoted strings `"..."` or `` `...` `` (and `'...'` char/string literals unless Rust lifetime `'a`).
        let is_char_or_py_quote = b == b'\'' && {
            if is_python {
                true
            } else if i + 1 < n && bytes[i + 1] == b'\\' {
                i + 3 < n && bytes[i + 3] == b'\''
            } else if i + 1 < n {
                let ch_len = src[i + 1..].chars().next().map_or(1, char::len_utf8);
                i + 1 + ch_len < n && bytes[i + 1 + ch_len] == b'\''
            } else {
                false
            }
        };
        if b == b'"' || b == b'`' || is_char_or_py_quote {
            let quote = b;
            let start = i;
            let start_line = line;
            i += 1;
            while i < n {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if bytes[i] == b'\\' && i + 1 < n {
                    let esc_len = src[i + 1..].chars().next().map_or(1, char::len_utf8);
                    i += 1 + esc_len;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                let ch_len = src[i..].chars().next().map_or(1, char::len_utf8);
                i += ch_len;
            }
            out.push(Token {
                kind: TokKind::StrLit,
                text: src[start..i].to_string(),
                start,
                end: i,
                line: start_line,
            });
            continue;
        }
        // Pattern metavariables `$VAR`, `$$$ARGS`, `$_`.
        if allow_metavars && b == b'$' {
            let start = i;
            while i < n && bytes[i] == b'$' {
                i += 1;
            }
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token {
                kind: TokKind::Ident,
                text: src[start..i].to_string(),
                start,
                end: i,
                line,
            });
            continue;
        }
        // Delimiters.
        if matches!(b, b'(' | b'[' | b'{') {
            out.push(Token {
                kind: TokKind::OpenDelim(char::from(b)),
                text: char::from(b).to_string(),
                start: i,
                end: i + 1,
                line,
            });
            i += 1;
            continue;
        }
        if matches!(b, b')' | b']' | b'}') {
            out.push(Token {
                kind: TokKind::CloseDelim(char::from(b)),
                text: char::from(b).to_string(),
                start: i,
                end: i + 1,
                line,
            });
            i += 1;
            continue;
        }
        // Identifiers / keywords.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token {
                kind: TokKind::Ident,
                text: src[start..i].to_string(),
                start,
                end: i,
                line,
            });
            continue;
        }
        // Numbers.
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < n
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || (bytes[i] == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()))
            {
                i += 1;
            }
            out.push(Token {
                kind: TokKind::Number,
                text: src[start..i].to_string(),
                start,
                end: i,
                line,
            });
            continue;
        }
        // 3-char & 2-char ASCII operators (matched directly on raw bytes for 100% UTF-8 safety).
        if i + 2 < n {
            let tri = &bytes[i..i + 3];
            if matches!(tri, b"===" | b"!==" | b"..=" | b"<<=" | b">>=" | b"...") {
                out.push(Token {
                    kind: TokKind::Punct,
                    text: src[i..i + 3].to_string(),
                    start: i,
                    end: i + 3,
                    line,
                });
                i += 3;
                continue;
            }
        }
        if i + 1 < n {
            let duo = &bytes[i..i + 2];
            if matches!(
                duo,
                b"=="
                    | b"!="
                    | b"<="
                    | b">="
                    | b"&&"
                    | b"||"
                    | b"->"
                    | b"=>"
                    | b"::"
                    | b".."
                    | b"+="
                    | b"-="
                    | b"*="
                    | b"/="
                    | b":="
                    | b"?."
                    | b"??"
            ) {
                out.push(Token {
                    kind: TokKind::Punct,
                    text: src[i..i + 2].to_string(),
                    start: i,
                    end: i + 2,
                    line,
                });
                i += 2;
                continue;
            }
        }
        // Single ASCII punct or UTF-8 char.
        let ch_len = src[i..].chars().next().map_or(1, char::len_utf8);
        out.push(Token {
            kind: TokKind::Punct,
            text: src[i..i + ch_len].to_string(),
            start: i,
            end: i + ch_len,
            line,
        });
        i += ch_len;
    }

    out
}

const fn matching_close(open: char) -> char {
    match open {
        '(' => ')',
        '[' => ']',
        '{' => '}',
        other => other,
    }
}

fn build_syntax_items(tokens: &[Token]) -> Vec<SyntaxItem> {
    let mut pos = 0_usize;
    parse_items_until(tokens, &mut pos, None)
}

fn parse_items_until(
    tokens: &[Token],
    pos: &mut usize,
    expected_close: Option<char>,
) -> Vec<SyntaxItem> {
    let mut items = Vec::new();
    while *pos < tokens.len() {
        let tok = &tokens[*pos];
        match tok.kind {
            TokKind::CloseDelim(c) => {
                if expected_close == Some(c) {
                    *pos += 1;
                    break;
                }
                // Unmatched closing delimiter: skip safely when at outer level or stop inner.
                if expected_close.is_some() {
                    break;
                }
                *pos += 1;
            }
            TokKind::OpenDelim(open) => {
                let start = tok.start;
                let line = tok.line;
                let close = matching_close(open);
                *pos += 1;
                let inner = parse_items_until(tokens, pos, Some(close));
                let end = if *pos > 0 && *pos <= tokens.len() {
                    tokens[*pos - 1].end
                } else {
                    tok.end
                };
                items.push(SyntaxItem::Group {
                    delim: open,
                    start,
                    end,
                    line,
                    items: inner,
                });
            }
            _ => {
                items.push(SyntaxItem::Tok(tok.clone()));
                *pos += 1;
            }
        }
    }
    items
}

fn populate_statements(items: &[SyntaxItem], parent_id: usize, nodes: &mut Vec<CstNode>) {
    // Partition `items` into statement / declaration chunks delimited by `;` or trailing `{ ... }` block!
    let mut chunks: Vec<&[SyntaxItem]> = Vec::new();
    let mut start_idx = 0_usize;
    let mut i = 0_usize;
    while i < items.len() {
        let split_after = match &items[i] {
            SyntaxItem::Tok(t) if t.text == ";" => true,
            SyntaxItem::Group { delim: '{', .. } => {
                // Keep trailing `;` attached if immediately following `{ ... }`.
                !(i + 1 < items.len()
                    && matches!(&items[i + 1], SyntaxItem::Tok(t) if t.text == ";"))
            }
            _ => false,
        };
        if split_after {
            chunks.push(&items[start_idx..=i]);
            start_idx = i + 1;
        }
        i += 1;
    }
    if start_idx < items.len() {
        chunks.push(&items[start_idx..]);
    }

    for (sib_idx, chunk) in chunks.into_iter().enumerate() {
        if chunk.is_empty() {
            continue;
        }
        let kind = classify_statement_chunk(chunk);
        let c_start = chunk.first().map_or(0, SyntaxItem::start);
        let c_end = chunk.last().map_or(c_start, SyntaxItem::end);
        let c_line = chunk.first().map_or(1, SyntaxItem::line);

        let stmt_id = nodes.len();
        nodes.push(CstNode {
            id: stmt_id,
            parent: Some(parent_id),
            sibling_index: sib_idx,
            kind,
            start: c_start,
            end: c_end,
            line: c_line,
            children: Vec::new(),
            items: chunk.to_vec(),
        });
        nodes[parent_id].children.push(stmt_id);

        // Recursively attach nested groups (`{ ... }`, `( ... )`, `[ ... ]`) inside this statement.
        populate_nested_groups(chunk, stmt_id, nodes);
    }
}

fn populate_nested_groups(items: &[SyntaxItem], parent_id: usize, nodes: &mut Vec<CstNode>) {
    let mut child_idx = nodes[parent_id].children.len();
    for it in items {
        if let SyntaxItem::Group {
            delim,
            start,
            end,
            line,
            items: inner,
        } = it
        {
            let kind = match delim {
                '(' => CstKind::ParenGroup,
                '[' => CstKind::BracketGroup,
                _ => CstKind::Block,
            };
            let gid = nodes.len();
            nodes.push(CstNode {
                id: gid,
                parent: Some(parent_id),
                sibling_index: child_idx,
                kind,
                start: *start,
                end: *end,
                line: *line,
                children: Vec::new(),
                items: inner.clone(),
            });
            nodes[parent_id].children.push(gid);
            child_idx += 1;

            if *delim == '{' {
                populate_statements(inner, gid, nodes);
            } else {
                populate_nested_groups(inner, gid, nodes);
            }
        }
    }
}

fn classify_statement_chunk(chunk: &[SyntaxItem]) -> CstKind {
    // Inspect leading keywords (skipping decorators/attributes `# [...]`, `@...`, visibility `pub`, `async`, `export`, etc.).
    let mut kws: Vec<&str> = Vec::new();
    for it in chunk.iter().take(8) {
        if let SyntaxItem::Tok(t) = it
            && t.kind == TokKind::Ident
        {
            kws.push(t.text.as_str());
        }
    }
    for kw in &kws {
        match *kw {
            "fn" | "function" | "def" | "func" => return CstKind::FunctionDecl,
            "struct" | "enum" | "trait" | "impl" | "class" | "interface" => {
                return CstKind::TypeDecl;
            }
            "for" | "while" | "loop" => return CstKind::LoopStmt,
            "if" | "match" | "switch" => return CstKind::CondStmt,
            _ => {}
        }
    }
    CstKind::Statement
}

// =============================================================================
// 2. Pattern Matching Engine & Consistent MetaVarEnv
// =============================================================================

/// Captured metavariable bindings threaded across patterns and relational rules.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetaVarEnv {
    /// `VAR_NAME -> (raw_source_text, canonical_text)`.
    pub bindings: BTreeMap<String, (String, String)>,
}

impl MetaVarEnv {
    /// Returns raw captured text for `var` (with or without leading `$`).
    #[must_use]
    pub fn get(&self, var: &str) -> Option<&str> {
        let key = var.trim_start_matches('$');
        self.bindings.get(key).map(|(raw, _)| raw.as_str())
    }

    /// Binds `var` to `(raw, canonical)`, returning `false` if already bound to a different value!
    pub fn bind(&mut self, var: &str, raw: String, canonical: String) -> bool {
        let key = var.trim_start_matches('$').to_string();
        if let Some((_, existing_canon)) = self.bindings.get(&key) {
            existing_canon == &canonical
        } else {
            self.bindings.insert(key, (raw, canonical));
            true
        }
    }
}

/// Compiled structural pattern item.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PatItem {
    /// Exact token match (e.g., `.`, `unwrap`, `==`, `await`).
    Exact(String),
    /// Single-node metavariable `$VAR` (enforces consistent re-binding).
    SingleVar(String),
    /// Anonymous single-node wildcard `$_`.
    Wildcard,
    /// Variadic `0..=N` sequence wildcard `$$$` or `$$$NAME`.
    Variadic(Option<String>),
    /// Balanced delimiter group `( ... )`, `[ ... ]`, `{ ... }`.
    Group { delim: char, items: Vec<Self> },
}

/// Compiled structural code pattern.
#[derive(Debug, Clone)]
pub struct AstPattern {
    /// Original pattern text.
    pub raw: String,
    items: Vec<PatItem>,
}

impl AstPattern {
    /// Compiles a code pattern string containing `$VAR`, `$$$ARGS`, and `$_` metavariables.
    pub fn compile(pattern: &str) -> Result<Self> {
        let toks = lex_source(pattern, false, true);
        let raw_items = build_syntax_items(&toks);
        let items = compile_pat_items(&raw_items);
        if items.is_empty() {
            return Err(WikiError::Parse(
                "ast-grep pattern cannot be empty".to_string(),
            ));
        }
        Ok(Self {
            raw: pattern.to_string(),
            items,
        })
    }

    /// Finds all structural sub-sequence matches inside `slice` (starting from initial `env`),
    /// returning `(start_byte, end_byte, line, updated_env)` tuples.
    fn match_in_slice(
        &self,
        source: &str,
        slice: &[SyntaxItem],
        initial_env: &MetaVarEnv,
    ) -> Vec<(usize, usize, usize, MetaVarEnv)> {
        let mut results = Vec::new();
        for start_i in 0..slice.len() {
            let mut env = initial_env.clone();
            if let Some(end_i) = match_pat_seq(source, &self.items, slice, start_i, false, &mut env)
                && end_i > start_i
            {
                let sb = slice[start_i].start();
                let eb = slice[end_i - 1].end();
                let ln = slice[start_i].line();
                results.push((sb, eb, ln, env));
            }
        }
        results
    }
}

fn compile_pat_items(items: &[SyntaxItem]) -> Vec<PatItem> {
    items
        .iter()
        .map(|it| match it {
            SyntaxItem::Tok(t) => {
                if t.text == "$_" {
                    PatItem::Wildcard
                } else if let Some(rest) = t.text.strip_prefix("$$$") {
                    let name = if rest.is_empty() {
                        None
                    } else {
                        Some(rest.to_string())
                    };
                    PatItem::Variadic(name)
                } else if let Some(rest) = t.text.strip_prefix('$')
                    && !rest.is_empty()
                    && rest
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                {
                    PatItem::SingleVar(rest.to_string())
                } else {
                    PatItem::Exact(t.text.clone())
                }
            }
            SyntaxItem::Group { delim, items, .. } => PatItem::Group {
                delim: *delim,
                items: compile_pat_items(items),
            },
        })
        .collect()
}

/// Computes the end indices (exclusive) of a single logical expression unit starting at `idx`
/// (e.g. `foo`, `self.store`, `foo(a, b)`, `arr[0]`, `crate::a::b`), bounded so it stops
/// before any next exact token required by the pattern!
///
/// Rejects non-expression punctuation starts (`=`, `;`, `,`, `.`) and postfix call/index
/// suffixes (`(args)` / `[idx]` immediately following an identifier or group).
fn single_expr_end(slice: &[SyntaxItem], idx: usize, stop_token: Option<&str>) -> Vec<usize> {
    let Some(first) = slice.get(idx) else {
        return Vec::new();
    };
    // Must start on a valid expression atom (identifier, literal, or standalone delimited group).
    match first {
        SyntaxItem::Tok(t)
            if matches!(t.kind, TokKind::Ident | TokKind::Number | TokKind::StrLit) => {}
        SyntaxItem::Group {
            delim: '(' | '[', ..
        } => {
            // If immediately preceded by an identifier or group, this is a postfix call/index
            // suffix (e.g. `(item)` in `fetch(item)`), NOT an independent expression root!
            if idx > 0 {
                let is_postfix_base = matches!(
                    &slice[idx - 1],
                    SyntaxItem::Tok(prev) if prev.kind == TokKind::Ident
                ) || matches!(
                    &slice[idx - 1],
                    SyntaxItem::Group {
                        delim: '(' | '[',
                        ..
                    }
                );
                if is_postfix_base {
                    return Vec::new();
                }
            }
        }
        SyntaxItem::Group { .. } => {}
        SyntaxItem::Tok(_) => return Vec::new(),
    }
    let mut ends = Vec::new();
    // Always allow the atomic 1-item match first.
    let mut cur = idx + 1;
    // Allow consuming postfix chain (`.field`, `::item`, `(args)`, `[idx]`) if not hitting `stop_token`.
    ends.push(cur);
    while cur < slice.len() {
        if let Some(st) = stop_token
            && matches!(&slice[cur], SyntaxItem::Tok(t) if t.text == st)
        {
            break;
        }
        match &slice[cur] {
            SyntaxItem::Group {
                delim: '(' | '[', ..
            } => {
                cur += 1;
                ends.push(cur);
            }
            SyntaxItem::Tok(t) if matches!(t.text.as_str(), "." | "::") => {
                if cur + 1 < slice.len() {
                    cur += 2;
                    ends.push(cur);
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    // Prefer longest logical expression first (e.g., `self.buf.read()` before `.unwrap()`),
    // falling back to shorter prefix if backtracking needs it.
    ends.reverse();
    ends
}

fn slice_canonical(slice: &[SyntaxItem]) -> String {
    let mut out = String::new();
    for (i, it) in slice.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&it.canonical_text());
    }
    out
}

fn slice_raw(source: &str, slice: &[SyntaxItem]) -> String {
    if slice.is_empty() {
        return String::new();
    }
    let s = slice[0].start().min(source.len());
    let e = slice[slice.len() - 1].end().min(source.len()).max(s);
    source[s..e].to_string()
}

fn match_pat_seq(
    source: &str,
    pats: &[PatItem],
    slice: &[SyntaxItem],
    pos: usize,
    must_reach_end: bool,
    env: &mut MetaVarEnv,
) -> Option<usize> {
    if pats.is_empty() {
        return (!must_reach_end || pos == slice.len()).then_some(pos);
    }
    match &pats[0] {
        PatItem::Variadic(name_opt) => {
            // Non-greedy 0..=remaining backtrack (respecting `must_reach_end` inside groups!).
            for end_i in pos..=slice.len() {
                let mut branch_env = env.clone();
                if let Some(name) = name_opt {
                    let sub = &slice[pos..end_i];
                    if !branch_env.bind(name, slice_raw(source, sub), slice_canonical(sub)) {
                        continue;
                    }
                }
                if let Some(final_pos) = match_pat_seq(
                    source,
                    &pats[1..],
                    slice,
                    end_i,
                    must_reach_end,
                    &mut branch_env,
                ) {
                    *env = branch_env;
                    return Some(final_pos);
                }
            }
            None
        }
        PatItem::Exact(expected) => {
            let item = slice.get(pos)?;
            if let SyntaxItem::Tok(t) = item
                && t.text == *expected
            {
                match_pat_seq(source, &pats[1..], slice, pos + 1, must_reach_end, env)
            } else {
                None
            }
        }
        PatItem::Group {
            delim,
            items: sub_pats,
        } => {
            let item = slice.get(pos)?;
            if let SyntaxItem::Group {
                delim: g_delim,
                items: g_items,
                ..
            } = item
                && g_delim == delim
            {
                let mut branch_env = env.clone();
                // Group contents must match from start to end of the delimiter (`must_reach_end = true`)!
                if let Some(end_inner) =
                    match_pat_seq(source, sub_pats, g_items, 0, true, &mut branch_env)
                    && end_inner == g_items.len()
                    && let Some(final_pos) = match_pat_seq(
                        source,
                        &pats[1..],
                        slice,
                        pos + 1,
                        must_reach_end,
                        &mut branch_env,
                    )
                {
                    *env = branch_env;
                    return Some(final_pos);
                }
            }
            None
        }
        PatItem::SingleVar(name) => {
            if pos >= slice.len() {
                return None;
            }
            let stop = pats.get(1).and_then(|p| match p {
                PatItem::Exact(s) => Some(s.as_str()),
                _ => None,
            });
            for end_i in single_expr_end(slice, pos, stop) {
                let sub = &slice[pos..end_i];
                let mut branch_env = env.clone();
                if !branch_env.bind(name, slice_raw(source, sub), slice_canonical(sub)) {
                    continue;
                }
                if let Some(final_pos) = match_pat_seq(
                    source,
                    &pats[1..],
                    slice,
                    end_i,
                    must_reach_end,
                    &mut branch_env,
                ) {
                    *env = branch_env;
                    return Some(final_pos);
                }
            }
            None
        }
        PatItem::Wildcard => {
            if pos >= slice.len() {
                return None;
            }
            let stop = pats.get(1).and_then(|p| match p {
                PatItem::Exact(s) => Some(s.as_str()),
                _ => None,
            });
            for end_i in single_expr_end(slice, pos, stop) {
                let mut branch_env = env.clone();
                if let Some(final_pos) = match_pat_seq(
                    source,
                    &pats[1..],
                    slice,
                    end_i,
                    must_reach_end,
                    &mut branch_env,
                ) {
                    *env = branch_env;
                    return Some(final_pos);
                }
            }
            None
        }
    }
}

// =============================================================================
// 3. Relational & Composite Rule Algebra (`ast-grep` Rules + YAML + Rewrites)
// =============================================================================

/// Declarative structural & relational rule AST (`ast-grep`-compatible).
#[derive(Debug, Clone)]
pub enum AstRule {
    /// Structural code pattern with `$VAR` / `$$$` / `$_` metavariables.
    Pattern(String),
    /// Match CST node structural kind (`function_decl`, `loop_stmt`, `cond_stmt`, `statement`, etc.).
    Kind(CstKind),
    /// Match node whose source text contains `needle`.
    TextContains(String),
    /// Conjunction: every sub-rule must hold on the node (threading `MetaVarEnv`!).
    All(Vec<Self>),
    /// Disjunction: at least one sub-rule must hold.
    Any(Vec<Self>),
    /// Negation: inner rule must NOT hold under current `MetaVarEnv`.
    Not(Box<Self>),
    /// Relational: target node must be nested inside an ancestor satisfying `rule`.
    Inside(Box<Self>),
    /// Relational: target node must contain a descendant satisfying `rule`.
    Has(Box<Self>),
    /// Relational: target node must be preceded by an earlier sibling in the same block satisfying `rule`.
    Follows(Box<Self>),
    /// Relational: target node must be followed by a later sibling in the same block satisfying `rule`.
    Precedes(Box<Self>),
}

/// A named declarative structural lint/search rule (loadable from YAML).
#[derive(Debug, Clone)]
pub struct AstYamlRule {
    /// Unique rule identifier (e.g. `"no-unwrap-in-result-fn"`).
    pub id: String,
    /// Severity (`"error"`, `"warning"`, `"info"`).
    pub severity: String,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional language / extension filter (e.g. `"rs"`, `"ts"`, `"py"`).
    pub language: Option<String>,
    /// Root rule expression.
    pub rule: AstRule,
    /// Optional rewrite fix template referencing captured `$VAR` / `$$$ARGS`.
    pub fix: Option<String>,
}

/// One grounded match of an [`AstRule`] or [`AstYamlRule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstMatch {
    /// Rule ID (or `"ad-hoc"`).
    pub rule_id: String,
    /// Severity level.
    pub severity: String,
    /// Diagnostic message.
    pub message: String,
    /// Relative source file path.
    pub file: String,
    /// 1-indexed line number.
    pub line: usize,
    /// Matched CST node index.
    pub node_id: usize,
    /// Matched CST kind.
    pub kind: CstKind,
    /// Exact matched code snippet.
    pub matched_text: String,
    /// Captured metavariable environment (`VAR -> raw text`).
    pub captures: BTreeMap<String, String>,
    /// Optional rendered rewrite suggestion when `fix:` is defined.
    pub suggested_fix: Option<String>,
}

/// Evaluates an [`AstRule`] across all CST nodes of `tree` and returns all grounded matches.
pub fn run_ast_rule(
    tree: &CstTree,
    file_path: &str,
    rule_id: &str,
    severity: &str,
    message: &str,
    rule: &AstRule,
    fix_template: Option<&str>,
) -> Result<Vec<AstMatch>> {
    let mut matches: Vec<AstMatch> = Vec::new();
    let mut seen_spans: BTreeSet<(usize, usize, usize)> = BTreeSet::new();

    for node in &tree.nodes {
        if node.kind == CstKind::File {
            continue;
        }
        let mut envs = eval_rule_on_node(tree, node.id, rule, &MetaVarEnv::default())?;
        for (span_start, span_end, line, env) in envs.drain(..) {
            // Prefer innermost node for identical spans to avoid duplicate parent/child spam.
            if !seen_spans.insert((span_start, span_end, line)) {
                continue;
            }
            let s = span_start.min(tree.source.len());
            let e = span_end.min(tree.source.len()).max(s);
            let snippet = tree.source[s..e].trim().to_string();
            let captures: BTreeMap<String, String> = env
                .bindings
                .iter()
                .map(|(k, (raw, _))| (k.clone(), raw.clone()))
                .collect();
            let suggested_fix = fix_template.map(|tpl| apply_fix_template(tpl, &env));
            matches.push(AstMatch {
                rule_id: rule_id.to_string(),
                severity: severity.to_string(),
                message: message.to_string(),
                file: file_path.to_string(),
                line,
                node_id: node.id,
                kind: node.kind,
                matched_text: snippet,
                captures,
                suggested_fix,
            });
        }
    }
    // Sort deterministically by `(file, line, node_id)`.
    matches.sort_by(|a, b| {
        a.file
            .cmp(&b.file)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    Ok(matches)
}

fn eval_rule_on_node(
    tree: &CstTree,
    node_id: usize,
    rule: &AstRule,
    init_env: &MetaVarEnv,
) -> Result<Vec<(usize, usize, usize, MetaVarEnv)>> {
    let node = &tree.nodes[node_id];
    match rule {
        AstRule::Pattern(pat_str) => {
            if node.kind == CstKind::Block && !node.children.is_empty() {
                return Ok(Vec::new());
            }
            let pat = AstPattern::compile(pat_str)?;
            // Search the flat syntax items of this CST node directly.
            let hits = pat.match_in_slice(&tree.source, &node.items, init_env);
            Ok(hits)
        }
        AstRule::Kind(k) => {
            if node.kind == *k {
                Ok(vec![(node.start, node.end, node.line, init_env.clone())])
            } else {
                Ok(Vec::new())
            }
        }
        AstRule::TextContains(needle) => {
            if tree.node_text(node_id).contains(needle.as_str()) {
                Ok(vec![(node.start, node.end, node.line, init_env.clone())])
            } else {
                Ok(Vec::new())
            }
        }
        AstRule::All(subs) => {
            if subs.is_empty() {
                return Ok(vec![(node.start, node.end, node.line, init_env.clone())]);
            }
            let mut states = eval_rule_on_node(tree, node_id, &subs[0], init_env)?;
            for sub in &subs[1..] {
                let mut next_states = Vec::new();
                for (s, e, ln, env) in states {
                    let sub_hits = eval_rule_on_node(tree, node_id, sub, &env)?;
                    for (_, _, _, merged_env) in sub_hits {
                        next_states.push((s, e, ln, merged_env));
                    }
                }
                states = next_states;
                if states.is_empty() {
                    break;
                }
            }
            Ok(states)
        }
        AstRule::Any(subs) => {
            let mut out = Vec::new();
            for sub in subs {
                out.extend(eval_rule_on_node(tree, node_id, sub, init_env)?);
            }
            Ok(out)
        }
        AstRule::Not(inner) => {
            let hits = eval_rule_on_node(tree, node_id, inner, init_env)?;
            if hits.is_empty() {
                Ok(vec![(node.start, node.end, node.line, init_env.clone())])
            } else {
                Ok(Vec::new())
            }
        }
        AstRule::Inside(anc_rule) => {
            let mut cur = node.parent;
            while let Some(pid) = cur {
                if pid == 0 {
                    break;
                }
                let hits = eval_rule_on_node(tree, pid, anc_rule, init_env)?;
                if !hits.is_empty() {
                    return Ok(hits
                        .into_iter()
                        .map(|(_, _, _, env)| (node.start, node.end, node.line, env))
                        .collect());
                }
                cur = tree.nodes[pid].parent;
            }
            Ok(Vec::new())
        }
        AstRule::Has(desc_rule) => {
            let mut stack: Vec<usize> = node.children.clone();
            let mut out = Vec::new();
            while let Some(cid) = stack.pop() {
                let hits = eval_rule_on_node(tree, cid, desc_rule, init_env)?;
                for (_, _, _, env) in hits {
                    out.push((node.start, node.end, node.line, env));
                }
                stack.extend(&tree.nodes[cid].children);
            }
            Ok(out)
        }
        AstRule::Follows(prev_rule) => {
            let Some(pid) = node.parent else {
                return Ok(Vec::new());
            };
            let sibs = &tree.nodes[pid].children;
            let mut out = Vec::new();
            for &sib_id in sibs.iter().take(node.sibling_index) {
                let hits = eval_rule_on_node(tree, sib_id, prev_rule, init_env)?;
                for (_, _, _, env) in hits {
                    out.push((node.start, node.end, node.line, env));
                }
            }
            Ok(out)
        }
        AstRule::Precedes(next_rule) => {
            let Some(pid) = node.parent else {
                return Ok(Vec::new());
            };
            let sibs = &tree.nodes[pid].children;
            let mut out = Vec::new();
            for &sib_id in sibs.iter().skip(node.sibling_index + 1) {
                let hits = eval_rule_on_node(tree, sib_id, next_rule, init_env)?;
                for (_, _, _, env) in hits {
                    out.push((node.start, node.end, node.line, env));
                }
            }
            Ok(out)
        }
    }
}

/// Renders a `fix:` rewrite template by substituting `$$$VAR` and `$VAR` captures.
#[must_use]
pub fn apply_fix_template(template: &str, env: &MetaVarEnv) -> String {
    let mut out = template.to_string();
    // Replace longer variable names first so `$AB` is replaced before `$A`.
    let mut keys: Vec<&String> = env.bindings.keys().collect();
    keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    for k in keys {
        let raw = &env.bindings[k].0;
        out = out.replace(&format!("$$${k}"), raw);
        out = out.replace(&format!("${k}"), raw);
    }
    out
}

/// Parses a lightweight `ast-grep`-compatible YAML rule list (`---`-separated or `- id:` blocks).
///
/// Supported keys per rule block:
/// `id`, `severity`, `message`, `language`, `pattern`, `kind`, `inside_kind`, `inside_pattern`,
/// `has_pattern`, `follows_pattern`, `precedes_pattern`, `not_precedes_pattern`, `fix`.
pub fn parse_ast_rules_yaml(yaml: &str) -> Result<Vec<AstYamlRule>> {
    let mut rules: Vec<AstYamlRule> = Vec::new();
    let mut current: BTreeMap<String, String> = BTreeMap::new();

    let flush_rule =
        |map: &mut BTreeMap<String, String>, out: &mut Vec<AstYamlRule>| -> Result<()> {
            if map.is_empty() {
                return Ok(());
            }
            let id = map
                .remove("id")
                .unwrap_or_else(|| format!("rule-{}", out.len() + 1));
            let severity = map
                .remove("severity")
                .unwrap_or_else(|| "warning".to_string());
            let message = map
                .remove("message")
                .unwrap_or_else(|| format!("Matched structural rule `{id}`"));
            let language = map.remove("language");
            let fix = map.remove("fix");

            let mut conjuncts: Vec<AstRule> = Vec::new();
            if let Some(pat) = map.remove("pattern") {
                conjuncts.push(AstRule::Pattern(pat));
            }
            if let Some(kstr) = map.remove("kind") {
                let k = CstKind::parse_str(&kstr)
                    .ok_or_else(|| WikiError::Parse(format!("unknown CST kind `{kstr}`")))?;
                conjuncts.push(AstRule::Kind(k));
            }
            if let Some(ik) = map.remove("inside_kind") {
                let k = CstKind::parse_str(&ik)
                    .ok_or_else(|| WikiError::Parse(format!("unknown inside_kind `{ik}`")))?;
                conjuncts.push(AstRule::Inside(Box::new(AstRule::Kind(k))));
            }
            if let Some(ip) = map.remove("inside_pattern") {
                conjuncts.push(AstRule::Inside(Box::new(AstRule::Pattern(ip))));
            }
            if let Some(hp) = map.remove("has_pattern") {
                conjuncts.push(AstRule::Has(Box::new(AstRule::Pattern(hp))));
            }
            if let Some(fp) = map.remove("follows_pattern") {
                conjuncts.push(AstRule::Follows(Box::new(AstRule::Pattern(fp))));
            }
            if let Some(pp) = map.remove("precedes_pattern") {
                conjuncts.push(AstRule::Precedes(Box::new(AstRule::Pattern(pp))));
            }
            if let Some(npp) = map.remove("not_precedes_pattern") {
                conjuncts.push(AstRule::Not(Box::new(AstRule::Precedes(Box::new(
                    AstRule::Pattern(npp),
                )))));
            }
            if conjuncts.is_empty() {
                return Err(WikiError::Parse(format!(
                    "ast-grep YAML rule `{id}` requires at least `pattern` or `kind`"
                )));
            }
            let rule = if conjuncts.len() == 1 {
                conjuncts.pop().expect("single")
            } else {
                AstRule::All(conjuncts)
            };
            out.push(AstYamlRule {
                id,
                severity,
                message,
                language,
                rule,
                fix,
            });
            map.clear();
            Ok(())
        };

    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "---" {
            flush_rule(&mut current, &mut rules)?;
            continue;
        }
        let line = if let Some(after_dash) = trimmed.strip_prefix("- ") {
            if after_dash.trim_start().starts_with("id:") {
                flush_rule(&mut current, &mut rules)?;
            }
            after_dash.trim()
        } else {
            trimmed
        };
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if !val.is_empty() {
                current.insert(key, val);
            }
        }
    }
    flush_rule(&mut current, &mut rules)?;
    Ok(rules)
}

/// Scans a directory recursively with a structural pattern (plus optional `inside_kind` and extension filter).
pub fn search_directory_ast_pattern(
    dir: impl AsRef<Path>,
    pattern: &str,
    inside_kind: Option<CstKind>,
    ext_filter: Option<&str>,
    max_matches: usize,
) -> Result<Vec<AstMatch>> {
    let mut rule = AstRule::Pattern(pattern.to_string());
    if let Some(ik) = inside_kind {
        rule = AstRule::All(vec![rule, AstRule::Inside(Box::new(AstRule::Kind(ik)))]);
    }
    let yaml_rule = AstYamlRule {
        id: "ad-hoc".to_string(),
        severity: "info".to_string(),
        message: format!("Matched `{pattern}`"),
        language: ext_filter.map(str::to_string),
        rule,
        fix: None,
    };
    scan_directory_ast_rules(dir, &[yaml_rule], max_matches)
}

/// Runs a suite of declarative [`AstYamlRule`]s over all supported source files under `dir`.
pub fn scan_directory_ast_rules(
    dir: impl AsRef<Path>,
    rules: &[AstYamlRule],
    max_matches: usize,
) -> Result<Vec<AstMatch>> {
    let root = dir.as_ref();
    let mut files: Vec<(String, std::path::PathBuf)> = Vec::new();
    collect_source_files(root, root, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut all_matches = Vec::new();
    for (rel, full) in files {
        if all_matches.len() >= max_matches {
            break;
        }
        let ext = full
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let active_rules: Vec<&AstYamlRule> = rules
            .iter()
            .filter(|r| {
                r.language
                    .as_deref()
                    .is_none_or(|lang| lang.eq_ignore_ascii_case(&ext))
            })
            .collect();
        if active_rules.is_empty() {
            continue;
        }
        let Ok(src) = fs::read_to_string(&full) else {
            continue;
        };
        let tree = CstTree::parse(&src, ext == "py");
        for r in active_rules {
            let hits = run_ast_rule(
                &tree,
                &rel,
                &r.id,
                &r.severity,
                &r.message,
                &r.rule,
                r.fix.as_deref(),
            )?;
            for h in hits {
                all_matches.push(h);
                if all_matches.len() >= max_matches {
                    break;
                }
            }
            if all_matches.len() >= max_matches {
                break;
            }
        }
    }
    Ok(all_matches)
}

/// Renders [`AstMatch`] hits into clean Markdown with `file:line`, captures, and optional rewrite fixes.
#[must_use]
pub fn render_ast_matches_markdown(matches: &[AstMatch]) -> String {
    let mut out = String::from("# Structural AST-Grep Matches\n\n");
    let _ = writeln!(out, "- **Total Matches:** {}\n", matches.len());
    for (i, m) in matches.iter().enumerate() {
        let _ = writeln!(
            out,
            "{}. `{}:{}` [{}] `{}` — `{}`",
            i + 1,
            m.file,
            m.line,
            m.severity,
            m.rule_id,
            m.matched_text.replace('\n', " ")
        );
        if !m.captures.is_empty() {
            let caps: Vec<String> = m
                .captures
                .iter()
                .map(|(k, v)| format!("`${k}`=`{v}`"))
                .collect();
            let _ = writeln!(out, "   - Captures: {}", caps.join(", "));
        }
        if let Some(ref fix) = m.suggested_fix {
            let _ = writeln!(out, "   - Suggested Fix: `{fix}`");
        }
    }
    out
}

fn collect_source_files(
    root: &Path,
    cur: &Path,
    out: &mut Vec<(String, std::path::PathBuf)>,
) -> Result<()> {
    if cur.is_file() {
        let rel = cur
            .strip_prefix(root)
            .unwrap_or(cur)
            .to_string_lossy()
            .replace('\\', "/");
        if is_supported_code_file(cur) {
            out.push((rel, cur.to_path_buf()));
        }
        return Ok(());
    }
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || matches!(name.as_str(), "target" | "node_modules" | "dist") {
            continue;
        }
        if p.is_dir() {
            collect_source_files(root, &p, out)?;
        } else if is_supported_code_file(&p) {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ast_grep_metavars_consistent_rebinding_relational_rules_and_yaml_fixes_work() {
        let rust_src = r"
fn safe_ok() -> i32 {
    let x = compute();
    let y = compute();
    if x == x {
        return 1;
    }
    if x == y {
        return 2;
    }
    0
}

fn leaky_lock(m: &Mutex, ok: &Mutex) {
    ok.lock();
    do_work();
    ok.unlock();

    m.lock();
    do_work();
}

pub fn load_cfg(path: &str) -> Result<String, Error> {
    let _utf8_dash = '—';
    for item in items {
        let val = fetch(item).unwrap();
    }
    Ok(String::new())
}
";
        let tree = CstTree::parse(rust_src, false);

        // 1. Consistent MetaVarEnv re-binding: `$A == $A` MUST match `x == x` and NOT `x == y`!
        let self_cmp = run_ast_rule(
            &tree,
            "sample.rs",
            "self-cmp",
            "warning",
            "Self-comparison",
            &AstRule::Pattern("$A == $A".to_string()),
            Some("true /* $A == $A */"),
        )
        .expect("self-cmp");
        assert_eq!(self_cmp.len(), 1);
        assert_eq!(self_cmp[0].captures["A"], "x");
        assert_eq!(
            self_cmp[0].suggested_fix.as_deref(),
            Some("true /* x == x */")
        );

        // 2. Relational `inside`: find `$EXPR.unwrap()` ONLY inside a `loop_stmt`!
        let unwrap_in_loop = run_ast_rule(
            &tree,
            "sample.rs",
            "unwrap-in-loop",
            "error",
            "Avoid unwrap inside loop",
            &AstRule::All(vec![
                AstRule::Pattern("$EXPR.unwrap()".to_string()),
                AstRule::Inside(Box::new(AstRule::Kind(CstKind::LoopStmt))),
            ]),
            Some("$EXPR?"),
        )
        .expect("unwrap-in-loop");
        assert_eq!(unwrap_in_loop.len(), 1);
        assert_eq!(unwrap_in_loop[0].captures["EXPR"], "fetch(item)");
        assert_eq!(
            unwrap_in_loop[0].suggested_fix.as_deref(),
            Some("fetch(item)?")
        );

        // 3. Relational `not(precedes)` with shared MetaVar `$MTX`:
        // `ok.lock()` IS followed by `ok.unlock()`, whereas `m.lock()` is NOT followed by `m.unlock()`!
        let yaml = r"
- id: missing-unlock
  severity: error
  message: Lock acquired without matching unlock
  language: rs
  pattern: $MTX.lock()
  not_precedes_pattern: $MTX.unlock()
  fix: // ensure $MTX.unlock()
";
        let rules = parse_ast_rules_yaml(yaml).expect("parse yaml");
        assert_eq!(rules.len(), 1);
        let leaks = run_ast_rule(
            &tree,
            "sample.rs",
            &rules[0].id,
            &rules[0].severity,
            &rules[0].message,
            &rules[0].rule,
            rules[0].fix.as_deref(),
        )
        .expect("leaks");
        assert_eq!(leaks.len(), 1);
        assert_eq!(leaks[0].captures["MTX"], "m");
        assert_eq!(
            leaks[0].suggested_fix.as_deref(),
            Some("// ensure m.unlock()")
        );
    }
}
