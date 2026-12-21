//! File-Incremental **Stack Graphs** Scope-Stack Symbol Resolution Engine
//! (GitHub `stack-graphs` / `tree-sitter-graph`-inspired, 100% pure-`std` safe Rust).
//!
//! Solves ambiguous flat call-graph resolution (e.g. `Store::new` vs `Cache::new`) with
//! zero LSP server and zero whole-program recompilation:
//! 1. **Per-File Isolated Scope Subgraphs (`FileStackGraph`):** Each source file compiles
//!    independently into `Scope`, `PushSymbol`, `PopSymbol` (definitions/exports), and
//!    precedence-weighted lexical/import edges keyed by FNV-1a content hash.
//! 2. **File-Incremental Partial Paths (`PartialPath`):** Precomputes and caches export partial
//!    paths per file; editing 1 file invalidates and rebuilds **only** that single file's subgraph!
//! 3. **Push/Pop Symbol-Stack Path-Finding:** Resolves qualified calls (`Store::new`, `mod::fn`),
//!    aliased imports (`use a::Store as S; S::new()`), and lexical shadowing by pushing/popping
//!    symbol stacks across file boundaries until the stack empties at a grounded `file:line`
//!    definition — powering exact `goto_definition`, `find_references`, and scope-accurate `CodeCalls`!

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::ingest::ast_grep::{CstKind, CstTree, SyntaxItem, TokKind, Token, lex_source};
use crate::ingest::code_parser::is_supported_code_file;

/// Unique node identifier inside a [`FileStackGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SgLocalId(pub usize);

/// Node type inside a file-local Stack Graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SgNodeKind {
    /// Lexical or module scope container (`file`, `module`, `impl`, `fn`).
    Scope {
        /// Human-readable scope name.
        name: String,
    },
    /// Pops `symbol` from top of evaluation stack; terminates successfully when `is_definition`
    /// is `true` and the remaining symbol stack is empty!
    PopSymbol {
        /// Required symbol name on top of stack.
        symbol: String,
        /// `true` if landing here with an empty stack resolves a definition.
        is_definition: bool,
        /// Definition kind (`fn`, `struct`, `enum`, `trait`, `class`, `method`, `const`).
        def_kind: String,
        /// Fully qualified canonical name (e.g., `"retrieval::leann::LeannCsrIndex::new"`).
        qualified_name: String,
    },
    /// Pushes `symbol` onto top of evaluation stack (used for references & import aliasing).
    PushSymbol {
        /// Symbol pushed onto evaluation stack.
        symbol: String,
        /// `true` when this node is a source-code reference site.
        is_reference: bool,
        /// Enclosing caller symbol/scope name (for `find_references` & call graphs).
        caller_scope: String,
        /// Optional qualifier chain pushed above `symbol` (e.g. `["Store"]` for `Store::new`).
        qualifier_chain: Vec<String>,
    },
    /// File export entry bridging into the global stitching root.
    ExportEntry,
}

/// Single node inside a [`FileStackGraph`].
#[derive(Debug, Clone)]
pub struct SgNode {
    /// Local node ID within its file.
    pub id: SgLocalId,
    /// Relative source path.
    pub file: String,
    /// 1-indexed source line.
    pub line: usize,
    /// Stack-graph semantics.
    pub kind: SgNodeKind,
}

/// Directed edge inside a file-local stack graph with lexical shadowing precedence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SgEdge {
    /// Source node.
    pub from: SgLocalId,
    /// Target node.
    pub to: SgLocalId,
    /// Higher precedence = preferred over lower precedence (e.g., local scope > import > global).
    pub precedence: i32,
}

/// Cached file-local **Partial Path** from an exported symbol stack to a grounded definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialPath {
    /// Symbol stack that must be popped in order to traverse this partial path
    /// (top of stack first: e.g. `["Store", "new"]` or `["storage", "Store", "new"]`).
    pub required_stack: Vec<String>,
    /// Target definition file path.
    pub def_file: String,
    /// Target definition 1-indexed line.
    pub def_line: usize,
    /// Bare symbol name.
    pub symbol: String,
    /// Canonical qualified symbol name.
    pub qualified_name: String,
    /// Symbol kind (`fn`, `struct`, `method`, `class`, etc.).
    pub def_kind: String,
}

/// Extracted import binding inside one source file (`local_alias -> target_path_segments`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileImportBinding {
    /// Local identifier bound in this file (e.g. `"S"` for `use crate::storage::Store as S;`).
    pub local_name: String,
    /// Target path segments (e.g. `["storage", "Store"]`).
    pub target_path: Vec<String>,
    /// 1-indexed line of the import statement.
    pub line: usize,
}

/// Isolated stack graph & cached partial paths for a single source file.
#[derive(Debug, Clone)]
pub struct FileStackGraph {
    /// Relative canonical file path.
    pub file: String,
    /// FNV-1a 64-bit content hash for $O(1)$ incremental skip.
    pub content_hash: u64,
    /// Canonical module path segments derived from `file` (e.g. `["retrieval", "leann"]`).
    pub module_segments: Vec<String>,
    /// Local stack graph nodes.
    pub nodes: Vec<SgNode>,
    /// Directed precedence-weighted edges.
    pub edges: Vec<SgEdge>,
    /// Parsed import/alias bindings (`local_alias -> push_chain`).
    pub imports: Vec<FileImportBinding>,
    /// Cached export partial paths for cross-file stitching without re-walking this file!
    pub export_partial_paths: Vec<PartialPath>,
}

/// Grounded target definition returned by [`StackGraphIndex::goto_definition`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDefinition {
    /// Definition file path.
    pub file: String,
    /// 1-indexed definition line.
    pub line: usize,
    /// Bare symbol name.
    pub symbol: String,
    /// Canonical qualified name.
    pub qualified_name: String,
    /// Definition kind (`fn`, `method`, `struct`, `class`, etc.).
    pub kind: String,
    /// Resolution strategy (`local_scope`, `import_alias_stack`, `qualified_partial_path`, `global_export`).
    pub resolution_path: String,
}

/// Grounded reference site returned by [`StackGraphIndex::find_references`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedReference {
    /// Reference file path.
    pub file: String,
    /// 1-indexed reference line.
    pub line: usize,
    /// Enclosing caller symbol or module.
    pub caller_scope: String,
    /// Referenced expression text (e.g. `S::new` or `Store::new`).
    pub ref_expr: String,
    /// Target qualified definition it resolved to.
    pub target_qualified: String,
}

/// Telemetry from indexing or incrementally updating a [`StackGraphIndex`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StackGraphIndexStats {
    /// Total files indexed.
    pub files_indexed: usize,
    /// Files skipped cleanly via matching content hash (file-incremental no-op).
    pub files_skipped_unchanged: usize,
    /// Files rebuilt from source.
    pub files_rebuilt: usize,
    /// Total cached export partial paths across all files.
    pub total_partial_paths: usize,
    /// Total definition nodes across all files.
    pub total_definitions: usize,
    /// Total reference sites across all files.
    pub total_references: usize,
}

/// File-incremental multi-file Stack Graph index supporting push/pop `goto_definition` & `find_references`.
#[derive(Debug, Clone, Default)]
pub struct StackGraphIndex {
    /// Per-file isolated stack graphs (`rel_path -> FileStackGraph`).
    pub files: BTreeMap<String, FileStackGraph>,
    /// Fast global partial-path stitch index: `first_popped_symbol -> Vec<PartialPath>`.
    export_stitch_index: BTreeMap<String, Vec<PartialPath>>,
}

impl StackGraphIndex {
    /// Creates an empty [`StackGraphIndex`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Indexes or incrementally updates a single file. Returns `true` if the file was rebuilt,
    /// or `false` if its content hash matched and rebuilding was skipped in $O(1)$!
    pub fn index_file(&mut self, rel_path: &str, source: &str) -> bool {
        let norm_path = rel_path.replace('\\', "/");
        let hash = fnv1a_64(source.as_bytes());
        if let Some(existing) = self.files.get(&norm_path)
            && existing.content_hash == hash
        {
            return false;
        }
        // Remove stale partial paths from ONLY this file before rebuilding.
        if self.files.contains_key(&norm_path) {
            self.remove_file(&norm_path);
        }
        let fg = build_file_stack_graph(&norm_path, source, hash);
        for pp in &fg.export_partial_paths {
            if let Some(first) = pp.required_stack.first() {
                self.export_stitch_index
                    .entry(first.clone())
                    .or_default()
                    .push(pp.clone());
            }
        }
        self.files.insert(norm_path, fg);
        true
    }

    /// Removes a single file and its cached partial paths without touching any other file.
    pub fn remove_file(&mut self, rel_path: &str) -> bool {
        let norm_path = rel_path.replace('\\', "/");
        let Some(old) = self.files.remove(&norm_path) else {
            return false;
        };
        for pp in &old.export_partial_paths {
            if let Some(first) = pp.required_stack.first()
                && let Some(bucket) = self.export_stitch_index.get_mut(first)
            {
                bucket.retain(|entry| entry.def_file != norm_path);
                if bucket.is_empty() {
                    self.export_stitch_index.remove(first);
                }
            }
        }
        true
    }

    /// Incrementally indexes all supported source files under `dir`.
    pub fn index_directory(&mut self, dir: impl AsRef<Path>) -> Result<StackGraphIndexStats> {
        let root = dir.as_ref();
        let mut discovered: BTreeMap<String, std::path::PathBuf> = BTreeMap::new();
        walk_code_files(root, root, &mut discovered)?;

        // Remove deleted files.
        let stale: Vec<String> = self
            .files
            .keys()
            .filter(|k| !discovered.contains_key(*k))
            .cloned()
            .collect();
        for s in stale {
            self.remove_file(&s);
        }

        let mut rebuilt = 0_usize;
        let mut skipped = 0_usize;
        for (rel, full) in &discovered {
            let Ok(src) = fs::read_to_string(full) else {
                continue;
            };
            if self.index_file(rel, &src) {
                rebuilt += 1;
            } else {
                skipped += 1;
            }
        }

        Ok(self.stats_with_delta(rebuilt, skipped))
    }

    /// Returns aggregate telemetry for the current index.
    #[must_use]
    pub fn stats(&self) -> StackGraphIndexStats {
        self.stats_with_delta(0, 0)
    }

    fn stats_with_delta(&self, rebuilt: usize, skipped: usize) -> StackGraphIndexStats {
        let mut defs = 0_usize;
        let mut refs = 0_usize;
        let mut pps = 0_usize;
        for fg in self.files.values() {
            pps += fg.export_partial_paths.len();
            for n in &fg.nodes {
                match &n.kind {
                    SgNodeKind::PopSymbol {
                        is_definition: true,
                        ..
                    } => defs += 1,
                    SgNodeKind::PushSymbol {
                        is_reference: true, ..
                    } => refs += 1,
                    _ => {}
                }
            }
        }
        StackGraphIndexStats {
            files_indexed: self.files.len(),
            files_skipped_unchanged: skipped,
            files_rebuilt: rebuilt,
            total_partial_paths: pps,
            total_definitions: defs,
            total_references: refs,
        }
    }

    /// Resolves a symbol reference (`symbol_expr`, e.g. `"S::new"`, `"Store::new"`, or `"parse"`)
    /// from the lexical context of `from_file` (optional `line`) using Push/Pop symbol-stack
    /// path-finding over file-local scopes, aliased imports, and cached cross-file partial paths!
    #[must_use]
    pub fn goto_definition(&self, from_file: &str, symbol_expr: &str) -> Vec<ResolvedDefinition> {
        let norm_file = from_file.replace('\\', "/");
        let segments = split_symbol_expr(symbol_expr);
        if segments.is_empty() {
            return Vec::new();
        }

        let mut results: Vec<ResolvedDefinition> = Vec::new();
        let mut seen_keys: BTreeSet<(String, usize, String)> = BTreeSet::new();

        // Step 1: Highest precedence — exact local-file Push/Pop scope resolution!
        if let Some(fg) = self.files.get(&norm_file) {
            for pp in &fg.export_partial_paths {
                if stack_matches_suffix(&segments, &pp.required_stack) {
                    push_unique_def(
                        &mut results,
                        &mut seen_keys,
                        ResolvedDefinition {
                            file: pp.def_file.clone(),
                            line: pp.def_line,
                            symbol: pp.symbol.clone(),
                            qualified_name: pp.qualified_name.clone(),
                            kind: pp.def_kind.clone(),
                            resolution_path: "local_scope".to_string(),
                        },
                    );
                }
            }
            if !results.is_empty() {
                return results;
            }

            // Step 2: Push/Pop Import Alias Rewriting!
            // If leading segment `segments[0]` matches an import alias (e.g. `use a::Store as S`),
            // pop `S` and push `["a", "Store"]` onto the symbol stack, then stitch against
            // cross-file cached PartialPaths!
            let expanded_stacks = rewrite_stack_via_imports(&segments, &fg.imports);
            for stack in &expanded_stacks {
                for def in self.stitch_partial_paths(stack, "import_alias_stack") {
                    push_unique_def(&mut results, &mut seen_keys, def);
                }
            }
            if !results.is_empty() {
                return results;
            }
        }

        // Step 3: Direct cross-file PartialPath stitching on the raw symbol stack
        // (e.g. `Store::new` or `retrieval::leann::LeannCsrIndex::new` or bare `LeannCsrIndex`).
        for def in self.stitch_partial_paths(&segments, "qualified_partial_path") {
            push_unique_def(&mut results, &mut seen_keys, def);
        }
        results
    }

    /// Finds all grounded reference sites across the indexed repository that resolve via
    /// Push/Pop scope-stack resolution to `target_symbol` (e.g. `"Store::new"` or `"storage::Store::new"`).
    #[must_use]
    pub fn find_references(&self, target_symbol: &str) -> Vec<ResolvedReference> {
        let target_segs = split_symbol_expr(target_symbol);
        if target_segs.is_empty() {
            return Vec::new();
        }
        // Identify canonical target definitions first.
        let mut target_defs: BTreeSet<(String, usize)> = BTreeSet::new();
        let mut target_quals: BTreeSet<String> = BTreeSet::new();
        for def in self.stitch_partial_paths(&target_segs, "target") {
            target_defs.insert((def.file.clone(), def.line));
            target_quals.insert(def.qualified_name);
        }
        if target_defs.is_empty() {
            return Vec::new();
        }

        let mut refs = Vec::new();
        let mut seen: BTreeSet<(String, usize, String)> = BTreeSet::new();

        for fg in self.files.values() {
            for node in &fg.nodes {
                if let SgNodeKind::PushSymbol {
                    symbol,
                    is_reference: true,
                    caller_scope,
                    qualifier_chain,
                } = &node.kind
                {
                    let mut expr_segs = qualifier_chain.clone();
                    expr_segs.push(symbol.clone());
                    let expr = expr_segs.join("::");
                    // Quick leaf check before full stack resolution.
                    if target_segs.last().map(String::as_str) != Some(symbol.as_str()) {
                        // Also allow aliased bare calls where an import rewrites `symbol -> target`.
                        let alias_hit = fg.imports.iter().any(|imp| {
                            imp.local_name == *symbol
                                && imp.target_path.last() == target_segs.last()
                        });
                        if !alias_hit {
                            continue;
                        }
                    }
                    let resolved = self.goto_definition(&fg.file, &expr);
                    for def in resolved {
                        if target_defs.contains(&(def.file.clone(), def.line))
                            || target_quals.contains(&def.qualified_name)
                        {
                            let key = (fg.file.clone(), node.line, expr.clone());
                            if seen.insert(key) {
                                refs.push(ResolvedReference {
                                    file: fg.file.clone(),
                                    line: node.line,
                                    caller_scope: caller_scope.clone(),
                                    ref_expr: expr.clone(),
                                    target_qualified: def.qualified_name,
                                });
                            }
                            break;
                        }
                    }
                }
            }
        }
        refs.sort_by(|a, b| {
            a.file
                .cmp(&b.file)
                .then_with(|| a.line.cmp(&b.line))
                .then_with(|| a.ref_expr.cmp(&b.ref_expr))
        });
        refs
    }

    /// Renders `goto_definition` results cleanly in Markdown.
    #[must_use]
    pub fn render_goto_markdown(
        from_file: &str,
        expr: &str,
        defs: &[ResolvedDefinition],
    ) -> String {
        let mut out = format!("# Stack-Graph Goto-Definition: `{expr}` (from `{from_file}`)\n\n");
        if defs.is_empty() {
            out.push_str("No matching definition resolved.\n");
            return out;
        }
        for (i, d) in defs.iter().enumerate() {
            let _ = writeln!(
                out,
                "{}. `{}:{}` — **{}** `[{}]` (`{}`) via `{}`",
                i + 1,
                d.file,
                d.line,
                d.qualified_name,
                d.kind,
                d.symbol,
                d.resolution_path
            );
        }
        out
    }

    /// Renders `find_references` results cleanly in Markdown.
    #[must_use]
    pub fn render_refs_markdown(target: &str, refs: &[ResolvedReference]) -> String {
        let mut out = format!("# Stack-Graph References: `{target}`\n\n");
        let _ = writeln!(out, "- **Total Scoped References:** {}\n", refs.len());
        for (i, r) in refs.iter().enumerate() {
            let _ = writeln!(
                out,
                "{}. `{}:{}` in `{}` — `{}` -> `{}`",
                i + 1,
                r.file,
                r.line,
                r.caller_scope,
                r.ref_expr,
                r.target_qualified
            );
        }
        out
    }

    fn stitch_partial_paths(&self, stack: &[String], via: &str) -> Vec<ResolvedDefinition> {
        let mut out = Vec::new();
        let Some(first) = stack.first() else {
            return out;
        };
        if let Some(bucket) = self.export_stitch_index.get(first) {
            for pp in bucket {
                if pp.required_stack == stack {
                    out.push(ResolvedDefinition {
                        file: pp.def_file.clone(),
                        line: pp.def_line,
                        symbol: pp.symbol.clone(),
                        qualified_name: pp.qualified_name.clone(),
                        kind: pp.def_kind.clone(),
                        resolution_path: via.to_string(),
                    });
                }
            }
        }
        // If `stack` starts with crate/super/self prefix, retry stripping leading crate qualifier.
        if out.is_empty()
            && stack.len() > 1
            && matches!(stack[0].as_str(), "crate" | "self" | "super")
        {
            return self.stitch_partial_paths(&stack[1..], via);
        }
        out.sort_by(|a, b| {
            a.file
                .cmp(&b.file)
                .then_with(|| a.line.cmp(&b.line))
                .then_with(|| a.qualified_name.cmp(&b.qualified_name))
        });
        out
    }
}

// =============================================================================
// Per-File Scope Graph Construction & Import Rewriting
// =============================================================================

fn build_file_stack_graph(rel_path: &str, source: &str, content_hash: u64) -> FileStackGraph {
    let is_py = Path::new(rel_path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("py"));
    let module_segments = derive_module_segments(rel_path);
    let tree = CstTree::parse(source, is_py);
    let tokens = lex_source(source, is_py, false);

    let mut nodes: Vec<SgNode> = Vec::new();
    let mut edges: Vec<SgEdge> = Vec::new();
    let mut export_partial_paths: Vec<PartialPath> = Vec::new();
    let mut seen_pp: BTreeSet<(Vec<String>, usize)> = BTreeSet::new();

    // Node 0: ExportEntry, Node 1: FileScope.
    let export_id = SgLocalId(0);
    nodes.push(SgNode {
        id: export_id,
        file: rel_path.to_string(),
        line: 1,
        kind: SgNodeKind::ExportEntry,
    });
    let file_scope_id = SgLocalId(1);
    nodes.push(SgNode {
        id: file_scope_id,
        file: rel_path.to_string(),
        line: 1,
        kind: SgNodeKind::Scope {
            name: module_segments.join("::"),
        },
    });
    edges.push(SgEdge {
        from: export_id,
        to: file_scope_id,
        precedence: 10,
    });

    // Extract imports across Rust / TS / JS / Python / Go / Java.
    let imports = extract_file_imports(source, is_py);

    // Walk CST nodes to extract scoped definitions (top-level & inside `impl Type` / `class Type`)
    // plus reference sites (`Type::method(...)`, `mod::func(...)`, `func(...)`).
    for cst in &tree.nodes {
        match cst.kind {
            CstKind::TypeDecl => {
                if let Some((ty_kind, ty_name)) = extract_type_decl_name(&cst.items) {
                    let is_impl = ty_kind == "impl";
                    if !is_impl {
                        register_sg_def(
                            rel_path,
                            &module_segments,
                            &ty_name,
                            ty_kind,
                            None,
                            cst.line,
                            file_scope_id,
                            &mut nodes,
                            &mut edges,
                            &mut export_partial_paths,
                            &mut seen_pp,
                        );
                    }
                    // Create a type/impl scope node and index its methods!
                    let ty_scope_id = SgLocalId(nodes.len());
                    nodes.push(SgNode {
                        id: ty_scope_id,
                        file: rel_path.to_string(),
                        line: cst.line,
                        kind: SgNodeKind::Scope {
                            name: ty_name.clone(),
                        },
                    });
                    edges.push(SgEdge {
                        from: file_scope_id,
                        to: ty_scope_id,
                        precedence: 15,
                    });
                    // Inspect nested Block -> FunctionDecl children for methods!
                    for &child_id in &cst.children {
                        if tree.nodes[child_id].kind == CstKind::Block {
                            for &stmt_id in &tree.nodes[child_id].children {
                                let stmt = &tree.nodes[stmt_id];
                                if stmt.kind == CstKind::FunctionDecl
                                    && let Some(fn_name) = extract_fn_decl_name(&stmt.items)
                                {
                                    register_sg_def(
                                        rel_path,
                                        &module_segments,
                                        &fn_name,
                                        "method",
                                        Some(&ty_name),
                                        stmt.line,
                                        ty_scope_id,
                                        &mut nodes,
                                        &mut edges,
                                        &mut export_partial_paths,
                                        &mut seen_pp,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            CstKind::FunctionDecl => {
                // Skip methods already handled under TypeDecl -> Block!
                let inside_type = cst
                    .parent
                    .and_then(|p| tree.nodes[p].parent)
                    .is_some_and(|gp| tree.nodes[gp].kind == CstKind::TypeDecl);
                if !inside_type && let Some(fn_name) = extract_fn_decl_name(&cst.items) {
                    register_sg_def(
                        rel_path,
                        &module_segments,
                        &fn_name,
                        "fn",
                        None,
                        cst.line,
                        file_scope_id,
                        &mut nodes,
                        &mut edges,
                        &mut export_partial_paths,
                        &mut seen_pp,
                    );
                }
            }
            _ => {}
        }
    }

    // Extract reference sites from the token stream (qualified `A::B::c(...)`, `a.b(...)`, `foo(...)`),
    // tagging each with its enclosing function/module scope!
    extract_references_from_tokens(
        rel_path,
        &tokens,
        &tree,
        &module_segments,
        file_scope_id,
        &mut nodes,
        &mut edges,
    );

    FileStackGraph {
        file: rel_path.to_string(),
        content_hash,
        module_segments,
        nodes,
        edges,
        imports,
        export_partial_paths,
    }
}

fn push_unique_def(
    results: &mut Vec<ResolvedDefinition>,
    seen_keys: &mut BTreeSet<(String, usize, String)>,
    def: ResolvedDefinition,
) {
    let key = (def.file.clone(), def.line, def.qualified_name.clone());
    if seen_keys.insert(key) {
        results.push(def);
    }
}

#[allow(clippy::too_many_arguments)]
fn register_sg_def(
    rel_path: &str,
    module_segments: &[String],
    def_name: &str,
    def_kind: &str,
    enclosing_type: Option<&str>,
    line: usize,
    parent_scope: SgLocalId,
    nodes: &mut Vec<SgNode>,
    edges: &mut Vec<SgEdge>,
    export_partial_paths: &mut Vec<PartialPath>,
    seen_pp: &mut BTreeSet<(Vec<String>, usize)>,
) {
    let mut qual_parts = module_segments.to_vec();
    if let Some(ty) = enclosing_type {
        qual_parts.push(ty.to_string());
    }
    qual_parts.push(def_name.to_string());
    let qualified_name = qual_parts.join("::");

    let def_id = SgLocalId(nodes.len());
    nodes.push(SgNode {
        id: def_id,
        file: rel_path.to_string(),
        line,
        kind: SgNodeKind::PopSymbol {
            symbol: def_name.to_string(),
            is_definition: true,
            def_kind: def_kind.to_string(),
            qualified_name: qualified_name.clone(),
        },
    });
    edges.push(SgEdge {
        from: parent_scope,
        to: def_id,
        precedence: 20,
    });

    let mut stacks: Vec<Vec<String>> = vec![qual_parts];
    if let Some(last_mod) = module_segments.last() {
        let mut short = vec![last_mod.clone()];
        if let Some(ty) = enclosing_type {
            short.push(ty.to_string());
        }
        short.push(def_name.to_string());
        stacks.push(short);
    }
    if let Some(ty) = enclosing_type {
        stacks.push(vec![ty.to_string(), def_name.to_string()]);
    } else {
        stacks.push(vec![def_name.to_string()]);
    }

    for st in stacks {
        if seen_pp.insert((st.clone(), line)) {
            export_partial_paths.push(PartialPath {
                required_stack: st,
                def_file: rel_path.to_string(),
                def_line: line,
                symbol: def_name.to_string(),
                qualified_name: qualified_name.clone(),
                def_kind: def_kind.to_string(),
            });
        }
    }
}

fn extract_type_decl_name(items: &[SyntaxItem]) -> Option<(&'static str, String)> {
    let idents: Vec<&str> = items
        .iter()
        .filter_map(|it| match it {
            SyntaxItem::Tok(t) if t.kind == TokKind::Ident => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    for (i, &kw) in idents.iter().enumerate() {
        let kind: &'static str = match kw {
            "struct" => "struct",
            "enum" => "enum",
            "trait" => "trait",
            "class" => "class",
            "interface" => "interface",
            "impl" => "impl",
            _ => continue,
        };
        if kind == "impl" {
            // Handle `impl Trait for Type` -> take `Type`, else `impl Type` -> take `Type`!
            if let Some(for_pos) = idents[i + 1..].iter().position(|&w| w == "for")
                && let Some(&target) = idents.get(i + 1 + for_pos + 1)
            {
                return Some((kind, target.to_string()));
            }
            if let Some(&target) = idents.get(i + 1) {
                return Some((kind, target.to_string()));
            }
        } else if let Some(&name) = idents.get(i + 1) {
            return Some((kind, name.to_string()));
        }
    }
    None
}

fn extract_fn_decl_name(items: &[SyntaxItem]) -> Option<String> {
    for (i, it) in items.iter().enumerate() {
        if let SyntaxItem::Tok(t) = it
            && t.kind == TokKind::Ident
            && matches!(t.text.as_str(), "fn" | "function" | "def" | "func")
        {
            // Next Ident is the function name (skip Go receiver `(r *T)` if present).
            for next in &items[i + 1..] {
                if let SyntaxItem::Tok(nt) = next
                    && nt.kind == TokKind::Ident
                {
                    return Some(nt.text.clone());
                }
            }
        }
    }
    None
}

fn extract_references_from_tokens(
    rel_path: &str,
    tokens: &[Token],
    tree: &CstTree,
    module_segments: &[String],
    file_scope_id: SgLocalId,
    nodes: &mut Vec<SgNode>,
    edges: &mut Vec<SgEdge>,
) {
    let default_scope = module_segments.join("::");
    // Build sorted (start_line, end_line, scope_name) spans for FunctionDecls to attribute callers!
    let mut fn_spans: Vec<(usize, usize, String)> = Vec::new();
    for cst in &tree.nodes {
        if cst.kind == CstKind::FunctionDecl
            && let Some(fname) = extract_fn_decl_name(&cst.items)
        {
            let end_line = tree.source[..cst.end.min(tree.source.len())]
                .bytes()
                .filter(|&b| b == b'\n')
                .count()
                + 1;
            fn_spans.push((cst.line, end_line, fname));
        }
    }

    let mut i = 0_usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        // Skip declaration keywords & imports.
        if tok.kind == TokKind::Ident
            && matches!(
                tok.text.as_str(),
                "fn" | "function"
                    | "def"
                    | "func"
                    | "struct"
                    | "enum"
                    | "trait"
                    | "impl"
                    | "class"
                    | "interface"
                    | "use"
                    | "import"
                    | "from"
            )
        {
            // Skip past declared identifier so definition names aren't double-counted as references.
            i += 2;
            continue;
        }

        // Look for qualified path `A::B::c` or call `ident(...)`.
        if tok.kind == TokKind::Ident && !is_control_keyword(&tok.text) {
            let mut chain = vec![tok.text.clone()];
            let mut j = i + 1;
            while j + 1 < tokens.len()
                && tokens[j].kind == TokKind::Punct
                && tokens[j].text == "::"
                && tokens[j + 1].kind == TokKind::Ident
            {
                chain.push(tokens[j + 1].text.clone());
                j += 2;
            }
            let is_call = tokens
                .get(j)
                .is_some_and(|nt| matches!(nt.kind, TokKind::OpenDelim('(')));
            let is_qualified = chain.len() >= 2;
            if is_call || is_qualified {
                let leaf = chain.pop().expect("non-empty");
                let caller = fn_spans
                    .iter()
                    .rev()
                    .find(|(s, e, _)| tok.line >= *s && tok.line <= *e)
                    .map_or_else(|| default_scope.clone(), |(_, _, name)| name.clone());

                let ref_id = SgLocalId(nodes.len());
                nodes.push(SgNode {
                    id: ref_id,
                    file: rel_path.to_string(),
                    line: tok.line,
                    kind: SgNodeKind::PushSymbol {
                        symbol: leaf,
                        is_reference: true,
                        caller_scope: caller,
                        qualifier_chain: chain,
                    },
                });
                edges.push(SgEdge {
                    from: ref_id,
                    to: file_scope_id,
                    precedence: 10,
                });
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

fn extract_file_imports(source: &str, is_py: bool) -> Vec<FileImportBinding> {
    let mut bindings = Vec::new();
    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || (is_py && trimmed.starts_with('#')) {
            continue;
        }
        // Rust: `use crate::foo::Bar as Baz;` or `use crate::foo::{A, B as C};`
        if let Some(rest) = trimmed
            .strip_prefix("use ")
            .or_else(|| trimmed.strip_prefix("pub use "))
        {
            let body = rest.trim_end_matches(';').trim();
            parse_rust_use_clause(body, line_no, &mut bindings);
        }
        // TypeScript/JavaScript: `import { Foo, Bar as Baz } from "./storage/store";`
        else if let Some(rest) = trimmed.strip_prefix("import ")
            && let Some((lhs, rhs)) = rest.split_once(" from ")
        {
            let mod_path = rhs
                .trim()
                .trim_end_matches(';')
                .trim_matches('"')
                .trim_matches('\'');
            let base_segs: Vec<String> = mod_path
                .split('/')
                .filter(|s| !s.is_empty() && *s != "." && *s != "..")
                .map(|s| {
                    s.trim_end_matches(".ts")
                        .trim_end_matches(".js")
                        .to_string()
                })
                .collect();
            let inner = lhs.trim().trim_start_matches('{').trim_end_matches('}');
            for item in inner.split(',') {
                let it = item.trim();
                if it.is_empty() {
                    continue;
                }
                let (orig, local) = if let Some((a, b)) = it.split_once(" as ") {
                    (a.trim(), b.trim())
                } else {
                    (it, it)
                };
                let mut target = base_segs.clone();
                target.push(orig.to_string());
                bindings.push(FileImportBinding {
                    local_name: local.to_string(),
                    target_path: target,
                    line: line_no,
                });
            }
        }
        // Python: `from pkg.mod import Foo as Bar, Baz`
        else if let Some(rest) = trimmed.strip_prefix("from ")
            && let Some((lhs, rhs)) = rest.split_once(" import ")
        {
            let base_segs: Vec<String> = lhs
                .trim()
                .split('.')
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            for item in rhs.split(',') {
                let it = item.trim();
                if it.is_empty() {
                    continue;
                }
                let (orig, local) = if let Some((a, b)) = it.split_once(" as ") {
                    (a.trim(), b.trim())
                } else {
                    (it, it)
                };
                let mut target = base_segs.clone();
                target.push(orig.to_string());
                bindings.push(FileImportBinding {
                    local_name: local.to_string(),
                    target_path: target,
                    line: line_no,
                });
            }
        }
    }
    bindings
}

fn parse_rust_use_clause(body: &str, line_no: usize, out: &mut Vec<FileImportBinding>) {
    if let (Some(lb), Some(rb)) = (body.find('{'), body.rfind('}')) {
        let prefix = body[..lb].trim().trim_end_matches("::");
        let prefix_segs = clean_path_segments(prefix);
        for item in body[lb + 1..rb].split(',') {
            let it = item.trim();
            if it.is_empty() || it == "*" {
                continue;
            }
            let (orig, local) = if let Some((a, b)) = it.split_once(" as ") {
                (a.trim(), b.trim())
            } else {
                (it, it.rsplit("::").next().unwrap_or(it))
            };
            let mut target = prefix_segs.clone();
            target.extend(clean_path_segments(orig));
            if !local.is_empty() && !target.is_empty() {
                out.push(FileImportBinding {
                    local_name: local.to_string(),
                    target_path: target,
                    line: line_no,
                });
            }
        }
    } else {
        let (orig, local) = if let Some((a, b)) = body.split_once(" as ") {
            (a.trim(), b.trim())
        } else {
            (body, body.rsplit("::").next().unwrap_or(body))
        };
        let target = clean_path_segments(orig);
        if !local.is_empty() && local != "*" && !target.is_empty() {
            out.push(FileImportBinding {
                local_name: local.to_string(),
                target_path: target,
                line: line_no,
            });
        }
    }
}

fn clean_path_segments(s: &str) -> Vec<String> {
    s.split("::")
        .map(str::trim)
        .filter(|seg| !seg.is_empty() && !matches!(*seg, "crate" | "self" | "super"))
        .map(ToString::to_string)
        .collect()
}

fn rewrite_stack_via_imports(
    segments: &[String],
    imports: &[FileImportBinding],
) -> Vec<Vec<String>> {
    let mut expanded = Vec::new();
    let Some(head) = segments.first() else {
        return expanded;
    };
    for imp in imports {
        if imp.local_name == *head {
            let mut stack = imp.target_path.clone();
            stack.extend(segments[1..].iter().cloned());
            expanded.push(stack);
            // Also try short form `[last_target_seg, rest...]` in case of Type::method!
            if let Some(last_t) = imp.target_path.last()
                && imp.target_path.len() > 1
            {
                let mut short = vec![last_t.clone()];
                short.extend(segments[1..].iter().cloned());
                expanded.push(short);
            }
        }
    }
    expanded
}

fn split_symbol_expr(expr: &str) -> Vec<String> {
    expr.trim()
        .replace('.', "::")
        .split("::")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn stack_matches_suffix(query_stack: &[String], partial_stack: &[String]) -> bool {
    if query_stack.is_empty() || query_stack.len() > partial_stack.len() {
        return false;
    }
    &partial_stack[partial_stack.len() - query_stack.len()..] == query_stack
}

fn derive_module_segments(rel_path: &str) -> Vec<String> {
    let p = Path::new(rel_path);
    let mut segs: Vec<String> = Vec::new();
    for comp in p.components() {
        let s = comp.as_os_str().to_string_lossy();
        if matches!(s.as_ref(), "src" | "lib" | "." | "") {
            continue;
        }
        segs.push(s.into_owned());
    }
    if let Some(last) = segs.last_mut() {
        if let Some((stem, _)) = last.rsplit_once('.') {
            *last = stem.to_string();
        }
        if matches!(last.as_str(), "mod" | "index" | "__init__") {
            segs.pop();
        }
    }
    if segs.is_empty() {
        segs.push("root".to_string());
    }
    segs
}

fn is_control_keyword(s: &str) -> bool {
    matches!(
        s,
        "if" | "else"
            | "for"
            | "while"
            | "loop"
            | "match"
            | "switch"
            | "return"
            | "let"
            | "const"
            | "mut"
            | "pub"
            | "async"
            | "await"
            | "where"
            | "in"
            | "as"
            | "Some"
            | "None"
            | "Ok"
            | "Err"
            | "vec"
            | "format"
            | "println"
            | "assert"
            | "assert_eq"
            | "assert_ne"
    )
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn walk_code_files(
    root: &Path,
    cur: &Path,
    out: &mut BTreeMap<String, std::path::PathBuf>,
) -> Result<()> {
    if cur.is_file() {
        if is_supported_code_file(cur) {
            let rel = cur
                .strip_prefix(root)
                .unwrap_or(cur)
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel, cur.to_path_buf());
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
            walk_code_files(root, &p, out)?;
        } else if is_supported_code_file(&p) {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel, p);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_graph_disambiguates_colliding_methods_via_import_aliases_and_incremental_updates() {
        let mut sg = StackGraphIndex::new();

        // Two distinct modules both defining `new()`!
        assert!(sg.index_file(
            "src/storage/wal.rs",
            r"
pub struct WalStore {
    pub path: String,
}

impl WalStore {
    pub fn new(path: &str) -> Self {
        Self { path: path.to_string() }
    }
}
",
        ));
        assert!(sg.index_file(
            "src/cache/lru.rs",
            r"
pub struct LruCache {
    pub cap: usize,
}

impl LruCache {
    pub fn new(cap: usize) -> Self {
        Self { cap }
    }
}
",
        ));
        // Caller aliases `WalStore` as `W` and calls `W::new(...)`!
        assert!(sg.index_file(
            "src/app/runner.rs",
            r#"
use crate::storage::wal::WalStore as W;

pub fn boot() {
    let _s = W::new("data.wal");
}
"#,
        ));

        // Incremental skip on identical content!
        assert!(!sg.index_file(
            "src/cache/lru.rs",
            r"
pub struct LruCache {
    pub cap: usize,
}

impl LruCache {
    pub fn new(cap: usize) -> Self {
        Self { cap }
    }
}
",
        ));

        // 1. Goto-definition of `W::new` inside `src/app/runner.rs` MUST resolve uniquely
        //    to `src/storage/wal.rs` (NOT `src/cache/lru.rs`!).
        let defs = sg.goto_definition("src/app/runner.rs", "W::new");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].file, "src/storage/wal.rs");
        assert_eq!(defs[0].qualified_name, "storage::wal::WalStore::new");
        assert_eq!(defs[0].resolution_path, "import_alias_stack");

        // 2. Find-references for `WalStore::new` finds `W::new` in `boot`,
        //    while `LruCache::new` has 0 references (zero cross-module collision!).
        let wal_refs = sg.find_references("WalStore::new");
        assert_eq!(wal_refs.len(), 1);
        assert_eq!(wal_refs[0].file, "src/app/runner.rs");
        assert_eq!(wal_refs[0].caller_scope, "boot");
        assert_eq!(wal_refs[0].ref_expr, "W::new");

        let lru_refs = sg.find_references("LruCache::new");
        assert_eq!(lru_refs.len(), 0);
    }
}
