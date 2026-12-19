//! CLI and MCP stdio entrypoint for `agent-wiki`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use agent_wiki_rs::AgentWiki;
use agent_wiki_rs::evolve::{DreamConfig, FileBackRequest, LintConfig};
use agent_wiki_rs::io::{WikiVerbosity, run_mcp_stdio, serve_web_ui};
use agent_wiki_rs::model::{NodeDraft, NodeKind, SourceTrust, Timestamp};
use agent_wiki_rs::retrieval::{DeepResearchConfig, QueryRequest};

fn main() {
    if let Err(err) = run() {
        eprintln!("agent-wiki error: {err}");
        process::exit(1);
    }
}

fn run() -> agent_wiki_rs::error::Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }

    let db_path = PathBuf::from(
        env::var("AGENT_WIKI_DB").unwrap_or_else(|_| ".agent_wiki/store.json".to_string()),
    );

    match args[0].as_str() {
        "init" => {
            let wiki = AgentWiki::new();
            wiki.save(&db_path)?;
            println!("Initialized AgentWiki store at {}", db_path.display());
        }
        "sync" => {
            let dir = args.get(1).map_or(".", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.sync_dir(dir, now_ts())?;
            wiki.save(&db_path)?;
            println!(
                "Synced '{}': scanned={}, synced={} (code={}, symbols={}, calls={}, boundaries={}, tables={}), skipped={}, claims={}, edges={}, unresolved={}",
                dir,
                rep.files_scanned,
                rep.files_synced,
                rep.code_files_synced,
                rep.symbols_extracted,
                rep.calls_wired,
                rep.boundaries_extracted,
                rep.sql_tables_extracted,
                rep.files_skipped,
                rep.claims_extracted,
                rep.edges_wired,
                rep.unresolved_links_recorded
            );
        }
        "ingest-transcript" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki ingest-transcript <file>");
                process::exit(2);
            }
            let raw = fs::read_to_string(&args[1])?;
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.ingest_transcript(&raw, now_ts())?;
            wiki.save(&db_path)?;
            println!(
                "Ingested {}: turns={}, claims={}, updated={}, quarantined={}, edges={}",
                args[1],
                rep.turns_processed,
                rep.claims_extracted,
                rep.beliefs_updated,
                rep.claims_quarantined,
                rep.hyperedges_wired
            );
        }
        "retain" => {
            if args.len() < 4 {
                eprintln!("Usage: agent-wiki retain <kind> <title> <body>");
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let kind = match args[1].as_str() {
                "raw" => NodeKind::RawSource,
                "wiki" => NodeKind::WikiPage,
                "entity" => NodeKind::Entity,
                "skill" => NodeKind::Skill,
                "workflow" => NodeKind::Workflow,
                _ => NodeKind::Fact,
            };
            let now = now_ts();
            let draft = NodeDraft::new(kind, &args[2], &args[3], now)
                .with_trust(SourceTrust::HumanSpec, 0.90);
            let res = wiki.retain(draft)?;
            wiki.save(&db_path)?;
            println!("Retained {} ({:?})", res.node_id, res.action);
        }
        "search" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki search <query> [top_k]");
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let top_k = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6);
            let req = QueryRequest::current(&args[1], now_ts()).with_top_k(top_k);
            let res = wiki.search(&req);
            println!(
                "Search '{}' (confidence={:.2}, abstained={}):",
                args[1], res.confidence, res.abstained
            );
            for item in &res.ranked {
                if let Some(node) = wiki.store.node(item.node_id) {
                    println!(
                        "  {} [{}] score={:.3} (lex={:.2} hk={:.2} band={:.2}) — {}",
                        item.node_id,
                        node.kind.as_str(),
                        item.score,
                        item.lexical_score,
                        item.ppr_score,
                        item.bandit_score,
                        node.title
                    );
                }
            }
        }
        "pack" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki pack <query> [token_budget]");
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let budget = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1000);
            let req = QueryRequest::current(&args[1], now_ts());
            let pkt = wiki.pack(&req, budget);
            println!("{}", pkt.rendered);
        }
        "dream" => {
            let mut wiki = load_or_new(&db_path)?;
            let report = wiki.dream(now_ts(), DreamConfig::default());
            wiki.save(&db_path)?;
            println!(
                "Dream complete: merged={} ({}t freed), archived={}, communities={}, wiki_hubs={}, induced_workflows={}, conflicts={}",
                report.duplicates_merged,
                report.tokens_compacted,
                report.archived_procedures.len(),
                report.communities_detected,
                report.synthesized_wiki_pages.len(),
                report.induced_workflows.len(),
                report.unresolved_conflicts.len()
            );
        }
        "lint" => {
            let wiki = load_or_new(&db_path)?;
            let report = wiki.lint(now_ts(), LintConfig::default());
            println!("{}", report.to_markdown(&wiki.store));
        }
        "topology" => {
            let wiki = load_or_new(&db_path)?;
            let topo = wiki.topology();
            println!(
                "Architecture Topology: modules={}, subsystems={}, entry_points={}, leaves={}, dep_cycles={}, high_complexity={}",
                topo.modules.len(),
                topo.subsystems.len(),
                topo.entry_points.len(),
                topo.leaf_primitives.len(),
                topo.dependency_cycles.len(),
                topo.high_complexity_modules.len()
            );
            for &eid in &topo.entry_points {
                if let Some(n) = wiki.store.node(eid) {
                    println!("  [entry] {eid} {}", n.title);
                }
            }
            for cyc in &topo.dependency_cycles {
                let names: Vec<String> = cyc
                    .iter()
                    .filter_map(|&id| wiki.store.node(id).map(|n| n.title.clone()))
                    .collect();
                println!("  [cycle] {}", names.join(" <-> "));
            }
        }
        "impact" => {
            let wiki = load_or_new(&db_path)?;
            let report = if args.get(1).is_some_and(|a| a == "--git") {
                let root = args.get(2).map_or(".", String::as_str);
                wiki.impact_from_git(root, 6)
            } else if args.len() >= 2 {
                wiki.impact(&args[1..], 6)
            } else {
                eprintln!("Usage: agent-wiki impact [--git [repo_dir] | <file_or_symbol>...]");
                process::exit(2);
            };
            println!("{}", report.to_markdown(&wiki.store));
        }
        "file-back" => {
            if args.len() < 4 {
                eprintln!("Usage: agent-wiki file-back <title> <query> <synthesis>");
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            let search = wiki.search(&QueryRequest::current(&args[2], now).with_top_k(6));
            let cited = search.ranked.iter().map(|s| s.node_id).collect();
            let out = wiki.file_back(FileBackRequest {
                title: args[1].clone(),
                query: args[2].clone(),
                digest: String::new(),
                synthesis: args[3].clone(),
                cited_nodes: cited,
                tags: Vec::new(),
                timestamp: now,
            })?;
            wiki.save(&db_path)?;
            println!(
                "Filed back {} grounded in {} evidence links",
                out.wiki_node_id, out.evidence_links
            );
        }
        "research" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki research <query> [--file-back] [token_budget]");
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let file_back = args.iter().any(|a| a == "--file-back");
            let budget = args
                .iter()
                .skip(2)
                .find_map(|a| a.parse::<usize>().ok())
                .unwrap_or(900);
            let cfg = DeepResearchConfig {
                max_iterations: 3,
                token_budget: budget,
                file_back,
            };
            let dossier = wiki.deep_research(&args[1], &[], now_ts(), cfg)?;
            wiki.save(&db_path)?;
            println!("{}", dossier.markdown);
            if let Some(nid) = dossier.filed_back_node {
                println!("--> Filed back into hypergraph as {nid}");
            }
        }
        "compile-wiki" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map_or("./wiki_compiled", String::as_str);
            let static_site = args.iter().any(|a| a == "--static-site");
            let verbosity = if args.iter().any(|a| a == "concise") {
                WikiVerbosity::Concise
            } else {
                WikiVerbosity::Comprehensive
            };
            let now = now_ts();
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.compile_wiki(dir, verbosity, now)?;
            wiki.save(&db_path)?;
            println!(
                "Compiled {:?} C4 wiki to '{}': pages={}, c4_docs={}, subsystems={}, diagrams={}, lint_health={}%",
                verbosity,
                dir,
                rep.pages_written,
                rep.c4_docs_written,
                rep.subsystems_synthesized,
                rep.diagrams_generated,
                rep.lint_health_pct
            );
            if static_site {
                let site_dir = PathBuf::from(dir).join("site");
                let site = wiki.export_static_site(&site_dir, now)?;
                println!(
                    "Exported zero-server static HTML site to '{}': {} entries, {} subsystems ({} bytes)",
                    site_dir.display(),
                    site.entries_indexed,
                    site.subsystems,
                    site.html_bytes
                );
            }
        }
        "serve" => {
            let port = args
                .get(1)
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(7878);
            let mut wiki = load_or_new(&db_path)?;
            serve_web_ui(&mut wiki, &format!("127.0.0.1:{port}"))?;
        }
        "export-wiki" => {
            let dir = args.get(1).map_or("./wiki_export", String::as_str);
            let wiki = load_or_new(&db_path)?;
            let count = wiki.export_wiki(dir)?;
            println!("Exported {count} Markdown knowledge files to {dir}");
        }
        "mcp" => {
            let mut wiki = load_or_new(&db_path)?;
            run_mcp_stdio(
                &mut wiki.store,
                &mut wiki.engine,
                &mut wiki.sync_manifest,
                Some(&db_path),
            )?;
        }
        other => {
            eprintln!("Unknown command: {other}");
            print_usage();
            process::exit(2);
        }
    }
    Ok(())
}

fn load_or_new(path: &PathBuf) -> agent_wiki_rs::error::Result<AgentWiki> {
    if path.exists() {
        AgentWiki::load(path)
    } else {
        Ok(AgentWiki::new())
    }
}

fn now_ts() -> Timestamp {
    Timestamp(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    )
}

fn print_usage() {
    println!(
        "agent-wiki: Bi-Temporal Hypergraph Knowledge & Self-Improvement Engine\n\n\
         COMMANDS:\n  \
           init                                                      Create an empty store\n  \
           sync [dir]                                                Incrementally ingest Markdown + polyglot code + SQL + boundaries\n  \
           ingest-transcript <file>                                  Extract bi-temporal claims & causal links from transcript\n  \
           retain <kind> <title> <body>                              Retain a fact|wiki|entity|skill|workflow|raw node\n  \
           search <query> [top_k]                                    Run 5-stage cognitive-spectral search with confidence\n  \
           pack <query> [token_budget]                               Pack L0/L1/L2 context under strict token budget\n  \
           research <query> [--file-back] [budget]                   Run 3-pass DeepResearch with file:line citations & Mermaid\n  \
           file-back <title> <query> <synthesis>                     File a grounded synthesis back into the wiki\n  \
           lint                                                      Run 7-check structural & architecture health linter\n  \
           topology                                                  Inspect Tarjan SCC cycles, entry points & C4 layers\n  \
           impact [--git [dir] | <file_or_symbol>...]                Compute reverse-dependency blast radius (code + docs + skills)\n  \
           dream                                                     Run offline Dream consolidation & MDL workflow mining\n  \
           compile-wiki [dir] [concise|comprehensive] [--static-site] Compile C4 + bottom-up atlas (and optional static HTML site)\n  \
           serve [port]                                              Launch local HTTP web viewer (default 127.0.0.1:7878)\n  \
           export-wiki [dir]                                         Export raw Karpathy Markdown + SKILL.md mirror\n  \
           mcp                                                       Run stdio MCP JSON-RPC 2.0 server (14 tools)\n\n\
         Run `cargo run --release --bin agent-wiki-bench` for the 12-track benchmark suite."
    );
}
