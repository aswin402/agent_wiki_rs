//! CLI and MCP stdio entrypoint for `agent-wiki`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use agent_wiki_rs::AgentWiki;
use agent_wiki_rs::evolve::DreamConfig;
use agent_wiki_rs::io::mcp::run_mcp_stdio;
use agent_wiki_rs::model::{NodeDraft, NodeKind, SourceTrust, Timestamp};
use agent_wiki_rs::retrieval::QueryRequest;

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
                "Synced '{}': scanned={}, synced={}, skipped={}, claims={}, edges={}",
                dir,
                rep.files_scanned,
                rep.files_synced,
                rep.files_skipped,
                rep.claims_extracted,
                rep.edges_wired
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
        "export-wiki" => {
            let dir = args.get(1).map_or("./wiki_export", String::as_str);
            let wiki = load_or_new(&db_path)?;
            let count = wiki.export_wiki(dir)?;
            println!("Exported {count} Markdown knowledge files to {dir}");
        }
        "mcp" => {
            let mut wiki = load_or_new(&db_path)?;
            run_mcp_stdio(&mut wiki.store, &mut wiki.engine, Some(&db_path))?;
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
           init                               Create an empty store\n  \
           sync [dir]                         Incrementally ingest AGENTS.md, SKILL.md, wiki/, docs/\n  \
           ingest-transcript <file>           Extract bi-temporal claims & causal links from transcript\n  \
           retain <kind> <title> <body>       Retain a fact|wiki|entity|skill|workflow|raw node\n  \
           search <query> [top_k]             Run 5-stage cognitive-spectral search with confidence\n  \
           pack <query> [token_budget]        Pack L0/L1/L2 context under strict token budget\n  \
           dream                              Run offline Dream consolidation & MDL workflow mining\n  \
           export-wiki [dir]                  Export Karpathy LLM-Wiki + SKILL.md tree\n  \
           mcp                                Run stdio MCP JSON-RPC 2.0 server\n\n\
         Run `cargo run --release --bin agent-wiki-bench` for the 8-track benchmark suite."
    );
}
