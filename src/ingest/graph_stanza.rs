//! Declarative `tree-sitter-graph`-Style **Graph Stanza** Construction Engine
//! (0 external crates, `#![forbid(unsafe_code)]`).
//!
//! Pairs our pure-`std` `ast-grep` structural matcher ([`crate::ingest::ast_grep`]) with
//! `tree-sitter-graph`-inspired **stanzas** and **node-scoped inherited variables**
//! (`@scope.module`, `@scope.enclosing_fn`, `@scope.enclosing_type`, `@scope.file`) so users and
//! AI agents can declaratively wire custom framework patterns (HTTP routes, RPC handlers,
//! event-bus pub/sub, DI bindings) straight into [`HypergraphStore`] without editing Rust parser code.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Result, WikiError};
use crate::graph::HypergraphStore;
use crate::ingest::ast_grep::{AstRule, CstKind, CstTree, run_ast_rule};
use crate::model::{
    BiTemporal, EdgeKind, NodeDraft, NodeId, NodeKind, Opinion, Participant, ParticipantRole,
    SourceTrust, Timestamp,
};

/// Declarative node emission spec inside a [`GraphStanza`].
#[derive(Debug, Clone)]
pub struct StanzaNodeSpec {
    /// Title template referencing `$VAR` captures and inherited `@scope.*` vars.
    pub title_template: String,
    /// Node kind (`Entity`, `Fact`, `WikiPage`, `Skill`, `Workflow`).
    pub kind: NodeKind,
    /// Optional tags template list.
    pub tags: Vec<String>,
}

/// Declarative hyperedge emission spec inside a [`GraphStanza`].
#[derive(Debug, Clone)]
pub struct StanzaEdgeSpec {
    /// Source node title template.
    pub from_template: String,
    /// Target node title template.
    pub to_template: String,
    /// Emitted [`EdgeKind`].
    pub edge_kind: EdgeKind,
    /// Optional edge label template.
    pub label_template: String,
}

/// A single `tree-sitter-graph`-style declarative stanza rule.
#[derive(Debug, Clone)]
pub struct GraphStanza {
    /// Unique stanza identifier.
    pub name: String,
    /// Optional extension filter (e.g. `"rs"`, `"ts"`, `"py"`).
    pub language: Option<String>,
    /// Structural `ast-grep` match rule producing `$VAR` captures.
    pub rule: AstRule,
    /// Node definitions to upsert for each match.
    pub emit_nodes: Vec<StanzaNodeSpec>,
    /// Typed hyperedges to wire for each match.
    pub emit_edges: Vec<StanzaEdgeSpec>,
}

/// Summary of nodes and edges synthesized by applying stanzas to a file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StanzaApplyReport {
    /// Total structural stanza matches across the file.
    pub matches_triggered: usize,
    /// Nodes created (newly inserted into store).
    pub nodes_created: usize,
    /// Hyperedges created.
    pub edges_created: usize,
}

/// Built-in high-signal framework stanzas covering HTTP routes and pub/sub event buses
/// across Rust, TypeScript/JavaScript, Python, and Go.
#[must_use]
pub fn default_framework_stanzas() -> Vec<GraphStanza> {
    vec![
        // 1. Express / Axum / FastAPI-like route binding: `$ROUTER.route($PATH, $HANDLER)` or `.get($PATH, $HANDLER)`
        GraphStanza {
            name: "http-route-binding".to_string(),
            language: None,
            rule: AstRule::Any(vec![
                AstRule::Pattern("$ROUTER.route($PATH, $HANDLER)".to_string()),
                AstRule::Pattern("$ROUTER.get($PATH, $HANDLER)".to_string()),
                AstRule::Pattern("$ROUTER.post($PATH, $HANDLER)".to_string()),
            ]),
            emit_nodes: vec![
                StanzaNodeSpec {
                    title_template: "Route $PATH".to_string(),
                    kind: NodeKind::Entity,
                    tags: vec!["route".to_string(), "boundary".to_string()],
                },
                StanzaNodeSpec {
                    title_template: "$HANDLER".to_string(),
                    kind: NodeKind::Entity,
                    tags: vec!["handler".to_string()],
                },
            ],
            emit_edges: vec![
                StanzaEdgeSpec {
                    from_template: "Route $PATH".to_string(),
                    to_template: "$HANDLER".to_string(),
                    edge_kind: EdgeKind::CodeCalls,
                    label_template: "routes_to".to_string(),
                },
                StanzaEdgeSpec {
                    from_template: "Module @scope.module".to_string(),
                    to_template: "Route $PATH".to_string(),
                    edge_kind: EdgeKind::CodeDefines,
                    label_template: "exposes_route".to_string(),
                },
            ],
        },
        // 2. Event bus publisher: `$BUS.emit($EVENT, $$$ARGS)` / `$BUS.publish($EVENT, $$$ARGS)`
        GraphStanza {
            name: "event-bus-publish".to_string(),
            language: None,
            rule: AstRule::Any(vec![
                AstRule::Pattern("$BUS.emit($EVENT, $$$ARGS)".to_string()),
                AstRule::Pattern("$BUS.publish($EVENT, $$$ARGS)".to_string()),
            ]),
            emit_nodes: vec![StanzaNodeSpec {
                title_template: "Event $EVENT".to_string(),
                kind: NodeKind::Entity,
                tags: vec!["event".to_string(), "pubsub".to_string()],
            }],
            emit_edges: vec![StanzaEdgeSpec {
                from_template: "@scope.enclosing_fn".to_string(),
                to_template: "Event $EVENT".to_string(),
                edge_kind: EdgeKind::FactRelation,
                label_template: "publishes_event".to_string(),
            }],
        },
        // 3. Event bus subscriber: `$BUS.on($EVENT, $HANDLER)` / `$BUS.subscribe($EVENT, $HANDLER)`
        GraphStanza {
            name: "event-bus-subscribe".to_string(),
            language: None,
            rule: AstRule::Any(vec![
                AstRule::Pattern("$BUS.on($EVENT, $HANDLER)".to_string()),
                AstRule::Pattern("$BUS.subscribe($EVENT, $HANDLER)".to_string()),
            ]),
            emit_nodes: vec![
                StanzaNodeSpec {
                    title_template: "Event $EVENT".to_string(),
                    kind: NodeKind::Entity,
                    tags: vec!["event".to_string(), "pubsub".to_string()],
                },
                StanzaNodeSpec {
                    title_template: "$HANDLER".to_string(),
                    kind: NodeKind::Entity,
                    tags: vec!["subscriber".to_string()],
                },
            ],
            emit_edges: vec![StanzaEdgeSpec {
                from_template: "Event $EVENT".to_string(),
                to_template: "$HANDLER".to_string(),
                edge_kind: EdgeKind::CodeCalls,
                label_template: "dispatches_to".to_string(),
            }],
        },
    ]
}

/// Parses declarative YAML graph stanzas (`---` or `- name:` separated).
///
/// Supported keys per stanza:
/// `name`, `language`, `pattern`, `emit_node_title`, `emit_node_kind`, `emit_node_tags`,
/// `edge_from`, `edge_to`, `edge_kind`, `edge_label`.
pub fn parse_stanzas_yaml(yaml: &str) -> Result<Vec<GraphStanza>> {
    let mut out = Vec::new();
    let mut cur: BTreeMap<String, String> = BTreeMap::new();

    let flush = |map: &mut BTreeMap<String, String>, out: &mut Vec<GraphStanza>| -> Result<()> {
        if map.is_empty() {
            return Ok(());
        }
        let name = map
            .remove("name")
            .unwrap_or_else(|| format!("stanza-{}", out.len() + 1));
        let language = map.remove("language");
        let pattern = map
            .remove("pattern")
            .ok_or_else(|| WikiError::Parse(format!("graph stanza `{name}` requires `pattern`")))?;

        let mut emit_nodes = Vec::new();
        if let Some(title) = map.remove("emit_node_title") {
            let kind = map
                .remove("emit_node_kind")
                .as_deref()
                .map_or(NodeKind::Entity, parse_stanza_node_kind);
            let tags: Vec<String> = map.remove("emit_node_tags").map_or_default(|s| {
                s.split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
                    .collect()
            });
            emit_nodes.push(StanzaNodeSpec {
                title_template: title,
                kind,
                tags,
            });
        }

        let mut emit_edges = Vec::new();
        if let (Some(from_t), Some(to_t)) = (map.remove("edge_from"), map.remove("edge_to")) {
            let edge_kind = map
                .remove("edge_kind")
                .as_deref()
                .map_or(EdgeKind::FactRelation, parse_stanza_edge_kind);
            let label = map
                .remove("edge_label")
                .unwrap_or_else(|| edge_kind.as_str().to_string());
            emit_edges.push(StanzaEdgeSpec {
                from_template: from_t,
                to_template: to_t,
                edge_kind,
                label_template: label,
            });
        }

        out.push(GraphStanza {
            name,
            language,
            rule: AstRule::Pattern(pattern),
            emit_nodes,
            emit_edges,
        });
        map.clear();
        Ok(())
    };

    for raw in yaml.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "---" {
            flush(&mut cur, &mut out)?;
            continue;
        }
        let line = if let Some(after) = trimmed.strip_prefix("- ") {
            if after.trim_start().starts_with("name:") {
                flush(&mut cur, &mut out)?;
            }
            after.trim()
        } else {
            trimmed
        };
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if !val.is_empty() {
                cur.insert(key, val);
            }
        }
    }
    flush(&mut cur, &mut out)?;
    Ok(out)
}

/// Executes `stanzas` against one parsed source file, resolving node-scoped inherited variables
/// (`@scope.file`, `@scope.module`, `@scope.enclosing_fn`, `@scope.enclosing_type`) and upserting
/// emitted nodes & hyperedges directly into `store`!
pub fn apply_stanzas_to_store(
    store: &mut HypergraphStore,
    rel_path: &str,
    source: &str,
    stanzas: &[GraphStanza],
    now: Timestamp,
) -> Result<StanzaApplyReport> {
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let active: Vec<&GraphStanza> = stanzas
        .iter()
        .filter(|s| {
            s.language
                .as_deref()
                .is_none_or(|lang| lang.eq_ignore_ascii_case(&ext))
        })
        .collect();
    if active.is_empty() {
        return Ok(StanzaApplyReport::default());
    }

    let tree = CstTree::parse(source, ext == "py");
    let module_name = derive_module_label(rel_path);
    let mut title_index: BTreeMap<String, NodeId> = store
        .nodes()
        .map(|n| (n.title.to_ascii_lowercase(), n.id))
        .collect();

    let mut report = StanzaApplyReport::default();

    for stanza in active {
        let hits = run_ast_rule(
            &tree,
            rel_path,
            &stanza.name,
            "info",
            &stanza.name,
            &stanza.rule,
            None,
        )?;
        for hit in hits {
            report.matches_triggered += 1;
            let scope_vars =
                resolve_inherited_scope_vars(&tree, hit.node_id, rel_path, &module_name);

            for nspec in &stanza.emit_nodes {
                let title =
                    render_stanza_template(&nspec.title_template, &hit.captures, &scope_vars);
                let clean_title = title.trim();
                if clean_title.is_empty() {
                    continue;
                }
                let key = clean_title.to_ascii_lowercase();
                if let std::collections::btree_map::Entry::Vacant(entry) = title_index.entry(key) {
                    let tags: Vec<String> = nspec
                        .tags
                        .iter()
                        .map(|t| render_stanza_template(t, &hit.captures, &scope_vars))
                        .collect();
                    let loc = format!("{rel_path}:{}", hit.line);
                    let draft = NodeDraft::new(
                        nspec.kind,
                        clean_title,
                        format!(
                            "Stanza `{}` match at `{loc}`: `{}`",
                            stanza.name,
                            hit.matched_text.replace('\n', " ")
                        ),
                        now,
                    )
                    .with_trust(SourceTrust::CuratedWiki, 0.88)
                    .with_tags(tags)
                    .with_source_loc(loc);
                    let nid = store.insert_raw_node(draft);
                    entry.insert(nid);
                    report.nodes_created += 1;
                }
            }

            for espec in &stanza.emit_edges {
                let from_title =
                    render_stanza_template(&espec.from_template, &hit.captures, &scope_vars);
                let to_title =
                    render_stanza_template(&espec.to_template, &hit.captures, &scope_vars);
                let f_clean = from_title.trim();
                let t_clean = to_title.trim();
                if f_clean.is_empty() || t_clean.is_empty() || f_clean.eq_ignore_ascii_case(t_clean)
                {
                    continue;
                }
                let from_id = *title_index
                    .entry(f_clean.to_ascii_lowercase())
                    .or_insert_with(|| {
                        report.nodes_created += 1;
                        store.insert_raw_node(
                            NodeDraft::new(
                                NodeKind::Entity,
                                f_clean,
                                format!("Stanza `{}` anchor in `{rel_path}`", stanza.name),
                                now,
                            )
                            .with_trust(SourceTrust::CuratedWiki, 0.85)
                            .with_source_loc(format!("{rel_path}:{}", hit.line)),
                        )
                    });
                let to_id = *title_index
                    .entry(t_clean.to_ascii_lowercase())
                    .or_insert_with(|| {
                        report.nodes_created += 1;
                        store.insert_raw_node(
                            NodeDraft::new(
                                NodeKind::Entity,
                                t_clean,
                                format!("Stanza `{}` target in `{rel_path}`", stanza.name),
                                now,
                            )
                            .with_trust(SourceTrust::CuratedWiki, 0.85)
                            .with_source_loc(format!("{rel_path}:{}", hit.line)),
                        )
                    });
                let label =
                    render_stanza_template(&espec.label_template, &hit.captures, &scope_vars);
                let _ = store.add_hyperedge(
                    espec.edge_kind,
                    label,
                    vec![
                        Participant::new(from_id, ParticipantRole::Subject),
                        Participant::new(to_id, ParticipantRole::Object),
                    ],
                    1.0,
                    Opinion::from_evidence(6.0, 0.0, 0.5),
                    BiTemporal::new(now, now),
                );
                report.edges_created += 1;
            }
        }
    }

    Ok(report)
}

/// Walks CST ancestor chain upward from `node_id` to resolve `tree-sitter-graph`-style
/// node-scoped inherited variables (`@scope.file`, `@scope.module`, `@scope.enclosing_fn`, `@scope.enclosing_type`).
fn resolve_inherited_scope_vars(
    tree: &CstTree,
    node_id: usize,
    rel_path: &str,
    module_name: &str,
) -> BTreeMap<String, String> {
    let mut vars = BTreeMap::new();
    vars.insert("file".to_string(), rel_path.to_string());
    vars.insert("module".to_string(), module_name.to_string());

    let mut enclosing_fn: Option<String> = None;
    let mut enclosing_type: Option<String> = None;

    let mut cur = Some(node_id);
    while let Some(id) = cur {
        let node = &tree.nodes[id];
        if enclosing_fn.is_none() && node.kind == CstKind::FunctionDecl {
            enclosing_fn = extract_decl_ident(&node.items, &["fn", "function", "def", "func"]);
        }
        if enclosing_type.is_none() && node.kind == CstKind::TypeDecl {
            enclosing_type = extract_decl_ident(
                &node.items,
                &["struct", "enum", "trait", "impl", "class", "interface"],
            );
        }
        cur = node.parent;
    }

    vars.insert(
        "enclosing_fn".to_string(),
        enclosing_fn.unwrap_or_else(|| format!("Module {module_name}")),
    );
    vars.insert(
        "enclosing_type".to_string(),
        enclosing_type.unwrap_or_else(|| module_name.to_string()),
    );
    vars
}

fn extract_decl_ident(
    items: &[crate::ingest::ast_grep::SyntaxItem],
    kws: &[&str],
) -> Option<String> {
    use crate::ingest::ast_grep::{SyntaxItem, TokKind};
    for (i, it) in items.iter().enumerate() {
        if let SyntaxItem::Tok(t) = it
            && t.kind == TokKind::Ident
            && kws.contains(&t.text.as_str())
        {
            for nxt in &items[i + 1..] {
                if let SyntaxItem::Tok(nt) = nxt
                    && nt.kind == TokKind::Ident
                {
                    return Some(nt.text.clone());
                }
            }
        }
    }
    None
}

fn render_stanza_template(
    tpl: &str,
    captures: &BTreeMap<String, String>,
    scope_vars: &BTreeMap<String, String>,
) -> String {
    let mut out = tpl.to_string();
    for (k, v) in scope_vars {
        out = out.replace(&format!("@scope.{k}"), v);
    }
    let mut keys: Vec<&String> = captures.keys().collect();
    keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    for k in keys {
        let clean_v = captures[k].trim().trim_matches('"').trim_matches('\'');
        out = out.replace(&format!("$$${k}"), clean_v);
        out = out.replace(&format!("${k}"), clean_v);
    }
    out
}

fn derive_module_label(rel_path: &str) -> String {
    let p = Path::new(rel_path);
    let mut segs: Vec<String> = Vec::new();
    for c in p.components() {
        let s = c.as_os_str().to_string_lossy();
        if matches!(s.as_ref(), "src" | "." | "") {
            continue;
        }
        segs.push(s.into_owned());
    }
    if let Some(last) = segs.last_mut()
        && let Some((stem, _)) = last.rsplit_once('.')
    {
        *last = stem.to_string();
    }
    if segs.is_empty() {
        "root".to_string()
    } else {
        segs.join("::")
    }
}

fn parse_stanza_node_kind(s: &str) -> NodeKind {
    match s.trim().to_ascii_lowercase().as_str() {
        "fact" => NodeKind::Fact,
        "wikipage" | "wiki" => NodeKind::WikiPage,
        "skill" => NodeKind::Skill,
        "workflow" => NodeKind::Workflow,
        _ => NodeKind::Entity,
    }
}

fn parse_stanza_edge_kind(s: &str) -> EdgeKind {
    match s.trim().to_ascii_lowercase().replace('_', "").as_str() {
        "codecalls" | "calls" => EdgeKind::CodeCalls,
        "codedefines" | "defines" => EdgeKind::CodeDefines,
        "codeimports" | "imports" => EdgeKind::CodeImports,
        "codeextends" | "extends" => EdgeKind::CodeExtends,
        "schemareferences" | "schema" => EdgeKind::SchemaReferences,
        "supports" => EdgeKind::Supports,
        _ => EdgeKind::FactRelation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_stanzas_inherit_enclosing_scope_and_emit_typed_hyperedges() {
        let mut store = HypergraphStore::default();
        let src = r#"
pub fn setup_api(router: &mut Router, bus: &EventBus) {
    router.get("/v1/health", health_check);
    bus.on("order.created", handle_order);
}

pub fn create_order(bus: &EventBus, payload: Order) {
    bus.emit("order.created", payload);
}
"#;
        let stanzas = default_framework_stanzas();
        let rep = apply_stanzas_to_store(
            &mut store,
            "src/api/server.rs",
            src,
            &stanzas,
            Timestamp(200),
        )
        .expect("apply stanzas");
        assert_eq!(rep.matches_triggered, 3);
        assert!(rep.nodes_created >= 4);
        assert!(rep.edges_created >= 4);

        // Verify inherited `@scope.enclosing_fn` wired `create_order` -> `Event order.created` -> `handle_order`!
        let titles: Vec<String> = store.nodes().map(|n| n.title.clone()).collect();
        assert!(titles.iter().any(|t| t == "Route /v1/health"));
        assert!(titles.iter().any(|t| t == "Event order.created"));
        assert!(titles.iter().any(|t| t == "create_order"));
        assert!(titles.iter().any(|t| t == "handle_order"));

        // Verify custom YAML stanza parsing too!
        let custom_yaml = r"
- name: grpc-service
  pattern: server.register_grpc($SVC)
  emit_node_title: GrpcService $SVC
  emit_node_kind: entity
  emit_node_tags: grpc,rpc
  edge_from: @scope.enclosing_fn
  edge_to: GrpcService $SVC
  edge_kind: CodeDefines
  edge_label: registers_grpc
";
        let parsed = parse_stanzas_yaml(custom_yaml).expect("parse custom stanza");
        assert_eq!(parsed.len(), 1);
        let rep2 = apply_stanzas_to_store(
            &mut store,
            "src/rpc/boot.rs",
            "pub fn boot_rpc(server: &mut S) { server.register_grpc(BillingService); }",
            &parsed,
            Timestamp(201),
        )
        .expect("apply custom stanza");
        assert_eq!(rep2.matches_triggered, 1);
        assert!(
            store
                .nodes()
                .any(|n| n.title == "GrpcService BillingService")
        );
    }
}
