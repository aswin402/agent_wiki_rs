//! CLI and MCP stdio entrypoint for `agent-wiki`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use agent_wiki_rs::AgentWiki;
use agent_wiki_rs::evolve::{
    DreamConfig, FileBackRequest, InstinctConfig, LintConfig, active_instincts_for_project,
    parse_eval_suite_json,
};
use agent_wiki_rs::io::{
    HarnessTarget, PreCompactRequest, ToolObservation, WikiVerbosity,
    generate_harness_hooks_config, hook_observe, hook_pre_compact, hook_session_end,
    hook_session_start, run_mcp_stdio, serve_web_ui,
};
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
                "Synced '{}': scanned={}, synced={} (code={}, symbols={}, calls={}, boundaries={}, tables={}, artifacts={}), skipped={}, claims={}, edges={}, unresolved={}",
                dir,
                rep.files_scanned,
                rep.files_synced,
                rep.code_files_synced,
                rep.symbols_extracted,
                rep.calls_wired,
                rep.boundaries_extracted,
                rep.sql_tables_extracted,
                rep.artifacts_extracted,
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
        "shield" => {
            let quarantine = args.iter().any(|a| a == "--quarantine");
            let mut wiki = load_or_new(&db_path)?;
            let rep = if quarantine {
                let r = wiki.shield_quarantine(now_ts());
                wiki.save(&db_path)?;
                r
            } else {
                wiki.shield_scan()
            };
            println!("{}", rep.to_markdown());
            if !rep.is_clean() && !quarantine {
                process::exit(3);
            }
        }
        "instinct" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "observe" => {
                    if args.len() < 6 {
                        eprintln!(
                            "Usage: agent-wiki instinct observe <project_id> <domain> <trigger> <action>"
                        );
                        process::exit(2);
                    }
                    let out =
                        wiki.observe_instinct(&args[2], &args[3], &args[4], &args[5], now_ts());
                    wiki.save(&db_path)?;
                    println!(
                        "Instinct `{}`: scope={}, conf={:.2}, promoted_global={}",
                        out.instinct_id,
                        out.scope.as_key(),
                        out.confidence,
                        out.promoted_to_global
                    );
                }
                "evolve" => {
                    let proj = args.get(2).map(String::as_str);
                    let rep =
                        wiki.evolve_instincts(proj, now_ts(), InstinctConfig::default(), false);
                    wiki.save(&db_path)?;
                    println!(
                        "Evolved {} skill candidate(s) for domains {:?}",
                        rep.created_skills.len(),
                        rep.domains_evolved
                    );
                }
                _ => {
                    let proj = args.get(2).map(String::as_str);
                    let list = active_instincts_for_project(&wiki.store, proj);
                    println!("Active instincts ({}):", list.len());
                    for i in list {
                        println!(
                            "  [{} | {:.2} | {} obs] {} -> {}",
                            i.scope.as_key(),
                            i.confidence,
                            i.observations,
                            i.trigger,
                            i.action
                        );
                    }
                }
            }
        }
        "hook" => {
            let phase = args.get(1).map_or("session-start", String::as_str);
            let project = args.get(2).map_or("default", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            match phase {
                "session-start" => {
                    let budget = args
                        .get(3)
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(400);
                    println!("{}", hook_session_start(&mut wiki, project, now, budget));
                }
                "observe" => {
                    let event = args.get(3).map_or("PostToolUse", String::as_str);
                    let tool = args.get(4).map_or("tool", String::as_str);
                    let domain = args.get(5).map_or("general", String::as_str);
                    let summary = args.get(6).map_or("", String::as_str);
                    let obs_path = db_path
                        .parent()
                        .unwrap_or_else(|| std::path::Path::new(".agent_wiki"))
                        .join("observations.jsonl");
                    let out = hook_observe(
                        &mut wiki,
                        &ToolObservation {
                            timestamp: now,
                            project_id: project.to_string(),
                            event: event.to_string(),
                            tool_name: tool.to_string(),
                            summary: summary.to_string(),
                            domain: domain.to_string(),
                            succeeded: true,
                            error_note: None,
                        },
                        Some(&obs_path),
                    )?;
                    wiki.save(&db_path)?;
                    println!(
                        "Observed event (jsonl={}, instinct={:?}, promoted_global={})",
                        out.logged_jsonl, out.instinct_id, out.promoted_to_global
                    );
                }
                "pre-compact" => {
                    let task = args.get(3).map_or("active session", String::as_str);
                    let cp = hook_pre_compact(
                        &mut wiki,
                        &PreCompactRequest {
                            project_id: project,
                            active_task: task,
                            decisions: &[],
                            unresolved_errors: &[],
                            repo_root: Some(std::path::Path::new(".")),
                            timestamp: now,
                            token_budget: 400,
                        },
                    )?;
                    wiki.save(&db_path)?;
                    println!("{}", cp.resume_brief);
                }
                "session-end" => {
                    let rep = hook_session_end(&mut wiki, project, now);
                    wiki.save(&db_path)?;
                    println!(
                        "SessionEnd: instincts_pruned={}, skills_evolved={}, merged={}, quarantined={}",
                        rep.instincts_pruned,
                        rep.skills_evolved,
                        rep.duplicates_merged,
                        rep.nodes_quarantined
                    );
                }
                other => {
                    eprintln!("Unknown hook phase: {other}");
                    process::exit(2);
                }
            }
        }
        "install-hooks" => {
            let target = HarnessTarget::parse(args.get(1).map_or("claude", String::as_str));
            let project = args.get(2).map_or("default", String::as_str);
            let bin = env::current_exe()
                .ok()
                .map_or_else(|| "agent-wiki".to_string(), |p| p.display().to_string());
            println!("{}", generate_harness_hooks_config(target, &bin, project));
        }
        "eval" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki eval <wiki_eval.json>");
                process::exit(2);
            }
            let raw = fs::read_to_string(&args[1])?;
            let cases = parse_eval_suite_json(&raw)?;
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.run_eval(&cases, now_ts());
            println!("{}", rep.to_markdown());
            if rep.failed > 0 {
                process::exit(1);
            }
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
                "Compiled {:?} C4 wiki to '{}': pages={} (updated={}, unchanged={}), c4_docs={}, subsystems={}, diagrams={}, lint_health={}%",
                verbosity,
                dir,
                rep.pages_written,
                rep.pages_updated,
                rep.pages_unchanged,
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
           sync [dir]                                                Incrementally ingest Markdown + 8-lang code + SQL + CI/Docker\n  \
           ingest-transcript <file>                                  Extract bi-temporal claims & causal links from transcript\n  \
           retain <kind> <title> <body>                              Retain a fact|wiki|entity|skill|workflow|raw node\n  \
           search <query> [top_k]                                    Run 5-stage cognitive-spectral search with confidence\n  \
           pack <query> [token_budget]                               Pack L0/L1/L2 context under strict token budget\n  \
           research <query> [--file-back] [budget]                   Run 3-pass DeepResearch with file:line citations & Mermaid\n  \
           file-back <title> <query> <synthesis>                     File a grounded synthesis back into the wiki\n  \
           lint                                                      Run 8-check structural, architecture & security linter\n  \
           shield [--quarantine]                                     Run AgentShield prompt-injection & secret scanner\n  \
           instinct <observe|list|evolve> [...]                      Manage project-scoped & global atomic instincts\n  \
           hook <session-start|observe|pre-compact|session-end>      Run deterministic harness lifecycle hooks\n  \
           install-hooks <claude|codex|opencode> [project_id]        Generate ready-to-use harness hook JSON config\n  \
           eval <wiki_eval.json>                                     Run declarative knowledge & skill CI eval suite\n  \
           topology                                                  Inspect Tarjan SCC cycles, entry points & C4 layers\n  \
           impact [--git [dir] | <file_or_symbol>...]                Compute reverse-dependency blast radius (code + docs + skills)\n  \
           dream                                                     Run offline Dream consolidation & MDL workflow mining\n  \
           compile-wiki [dir] [concise|comprehensive] [--static-site] Compile C4 + bottom-up atlas (incremental diff + static HTML)\n  \
           serve [port]                                              Launch local HTTP web viewer (default 127.0.0.1:7878)\n  \
           export-wiki [dir]                                         Export raw Karpathy Markdown + SKILL.md mirror\n  \
           mcp                                                       Run stdio MCP JSON-RPC 2.0 server (16 tools + side-channel)\n\n\
         Run `cargo run --release --bin agent-wiki-bench` for the 14-track benchmark suite."
    );
}
