//! CLI and MCP stdio entrypoint for `agent-wiki`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use agent_wiki_rs::AgentWiki;
use agent_wiki_rs::evolve::{
    AbEvalConfig, AspectCriticSpec, AutoTuneConfig, CheckKind, DecisionDraft, DecisionOutcome,
    DispositionProfile, DistillConfig, DreamConfig, DriftConfig, FileBackRequest, GraphShapePolicy,
    InstinctConfig, JitRetrieveConfig, LifecycleConfig, LintConfig, LiveAbConfig, MemSkillEvalCase,
    MindConfig, PrivacyConfig, PublicBenchConfig, PublicBenchmarkFormat, RagasEvalInput,
    ReferenceSession, RubricScale, SchedulerConfig, SkillEvalCase, SkillFactoryConfig,
    SkillOptConfig, SleepCycleConfig, StaticDynamicProfileConfig, SubprocessDistillConfig,
    TestsetGenConfig, TraceStep, VerificationCheck, accept_distilled_skill,
    active_instincts_for_project, check_answer_leakage, draft_skill_from_reference,
    extract_reference_from_episode, extract_reference_from_jsonl, filter_self_validating_checks,
    parse_eval_suite_json, parse_live_ab_manifest_json, parse_paired_observations_json,
    parse_swebench_tasks_json, run_subprocess_distillation_loop, sanitize_node_draft,
};
use agent_wiki_rs::graph::{
    CausalChainConfig, CertificationStatus, CertifiedMetric, CoAccessConfig, CommunityConfig,
    DataPointDraft, EntityResolutionConfig, MemifyConfig, MergeStrategy, StackGraphIndex,
    git_changed_files,
};
use agent_wiki_rs::ingest::{
    ChunkerConfig, CstKind, MemReadConfig, MerkleFileLeaf, MerkleTree, SplitRecursivelyConfig,
    builtin_domain_templates, is_supported_code_file, parse_ast_rules_yaml,
    render_ast_matches_markdown, scan_directory_ast_rules,
};
use agent_wiki_rs::io::{
    AgentFileConfig, DaemonConfig, Ed25519Keypair, EmbeddingModelPreset, HarnessTarget, JsonValue,
    JuliaClient, LocalModelEmbedder, McpHttpConfig, McpToolProfile, MemCubeExportConfig,
    MemFsConfig, MemoryRouterConfig, PreCompactRequest, ProxyConfig, SkillPackageConfig,
    SkillPackageTarget, SquashConfig, StagedFile, ToolObservation, WalOp, WatchConfig, WatchState,
    WikiVerbosity, discover_running_daemon, generate_harness_hooks_config,
    generate_mcp_server_config, hash_to_hex, hook_observe, hook_pre_compact,
    hook_session_end_with_observations, hook_session_start, list_staged_proposals,
    parse_session_transcript_text, run_lsp_stdio, run_mcp_stdio_with_profile, serve_context_proxy,
    serve_mcp_streamable_http_blocking, serve_memory_router_proxy, serve_web_ui, start_daemon,
    wal_path_for, watch_loop,
};
use agent_wiki_rs::model::{
    AccessVisibility, AllenRelation, BlockEditOp, BlockVisibility, ClaimKey, CoreMemoryBlock,
    DEFAULT_BLOCK_CHAR_LIMIT, EdgeKind, EpisodeId, MemoryTier, NodeDraft, NodeId, NodeKind,
    OntologySchema, Opinion, ResolutionTier, SourceTrust, TeamRole, Timestamp,
};
use agent_wiki_rs::retrieval::{
    AlignContextConfig, CanvasNodeKind, CanvasStatus, CompressConfig, ConversationTurn,
    DeepResearchConfig, ExactDistanceMetric, FacetField, FaqEntry, GraphRagConfig, GraphRagMode,
    LeannConfig, LeannSearchConfig, MemR3Config, MemoInterrogateConfig, MemorillaConfig,
    MetadataFilter, Model2VecModel, PageIndexConfig, PageIndexTree, QueryRequest,
    RecognitionMemoryConfig, RetrievalCriteria, ScrollCursor, SearchRecipe, SessionSearchConfig,
    StructuredExportSchema, TurboBitWidth, TurboQuantConfig, VfsSearchConfig, XMemoryConfig,
    XMemoryRetrieveConfig, render_session_hits_markdown,
};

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
        "setup" => {
            let target_raw = args.get(1).map_or("claude", String::as_str);
            let target = HarnessTarget::parse(target_raw);
            let workspace = PathBuf::from(flag_value(&args, "--dir").unwrap_or("."));
            let project = flag_value(&args, "--project").map_or_else(
                || {
                    workspace
                        .canonicalize()
                        .ok()
                        .and_then(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .map(ToString::to_string)
                        })
                        .unwrap_or_else(|| "default".to_string())
                },
                ToString::to_string,
            );
            let setup_db = if env::var("AGENT_WIKI_DB").is_ok() {
                db_path.clone()
            } else {
                workspace.join(".agent_wiki/store.json")
            };
            let setup_dir = setup_db
                .parent()
                .map_or_else(|| workspace.join(".agent_wiki"), PathBuf::from)
                .join("setup");
            fs::create_dir_all(&setup_dir)?;

            let mut wiki = load_or_new(&setup_db)?;
            let now = now_ts();
            let rep = wiki.sync_dir(&workspace, now)?;
            wiki.save_with_binary_cache(&setup_db)?;

            // Optional 4-bit Model2Vec quantize/copy + persistent `.rq4` HNSW pre-warm!
            let mut installed_model: Option<PathBuf> = None;
            let mut rq4_vecs = 0_usize;
            if let Some(model_arg) = flag_value(&args, "--model") {
                let src = std::path::Path::new(model_arg);
                let dst_m2v4 = setup_db
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .join("model.m2v4");
                let model = if src.is_dir() {
                    let m = Model2VecModel::load_dir(src)?;
                    m.save_q4(&dst_m2v4)?;
                    m
                } else {
                    let m = Model2VecModel::load_q4(src)?;
                    if src != dst_m2v4 {
                        fs::copy(src, &dst_m2v4)?;
                    }
                    m
                };
                let rq4_path = setup_db.with_extension("rq4");
                let (n_vecs, _) = wiki.attach_local_model2vec(model, Some(&rq4_path))?;
                rq4_vecs = n_vecs;
                installed_model = Some(dst_m2v4);
            } else if let Some((_, n_vecs, _)) = wiki.auto_attach_local_model2vec(&setup_db) {
                rq4_vecs = n_vecs;
                let sibling = setup_db
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .join("model.m2v4");
                if sibling.exists() {
                    installed_model = Some(sibling);
                }
            }

            let bin_str = env::current_exe()
                .ok()
                .and_then(|p| p.to_str().map(ToString::to_string))
                .unwrap_or_else(|| "agent-wiki".to_string());
            let hooks_json = generate_harness_hooks_config(target, &bin_str, &project);
            let db_str = setup_db.to_string_lossy().to_string();
            let model_str = installed_model
                .as_ref()
                .map(|p| p.to_string_lossy().to_string());
            let mcp_json = generate_mcp_server_config(&bin_str, &db_str, model_str.as_deref());

            let hooks_out = setup_dir.join(format!("{}_hooks.json", target.as_str()));
            let mcp_out = setup_dir.join(format!("{}_mcp.json", target.as_str()));
            fs::write(&hooks_out, &hooks_json)?;
            fs::write(&mcp_out, &mcp_json)?;

            let skills_dir = setup_dir.join("skills");
            let pkg_target = match target {
                HarnessTarget::ClaudeCode => SkillPackageTarget::Claude,
                HarnessTarget::CodexCli => SkillPackageTarget::Codex,
                HarnessTarget::OpenCode => SkillPackageTarget::OpenCode,
                HarnessTarget::Cursor => SkillPackageTarget::Cursor,
            };
            let pkg_rep = wiki.package_skills(
                &skills_dir,
                &SkillPackageConfig {
                    target: pkg_target,
                    project_scope: Some(project.clone()),
                    ..SkillPackageConfig::default()
                },
            )?;

            let shield = wiki.shield_scan();
            println!(
                "AgentWiki Setup Complete [harness={}, project={}]",
                target.as_str(),
                project
            );
            println!(
                "  Store:   {} ({} nodes, {} edges; synced {} files, {} symbols)",
                setup_db.display(),
                wiki.store.node_count(),
                wiki.store.edge_count(),
                rep.files_synced,
                rep.symbols_extracted
            );
            if let Some(ref mp) = installed_model {
                println!(
                    "  4-Bit:   {} + {} ({} RaBitQ-4bit HNSW vectors cached)",
                    mp.display(),
                    setup_db.with_extension("rq4").display(),
                    rq4_vecs
                );
            } else {
                println!(
                    "  4-Bit:   0-model pure-std mode (optional: pass `--model <potion.m2v4|hf_dir>` for 4.51 MB neural lift)"
                );
            }
            println!("  Hooks:   {}", hooks_out.display());
            println!("  MCP:     {}", mcp_out.display());
            println!(
                "  Skills:  {} ({} skill files packaged)",
                skills_dir.display(),
                pkg_rep.files_written.len()
            );
            println!(
                "  Shield:  {} ({} findings across {} nodes)",
                if shield.findings.is_empty() {
                    "PASS (clean)"
                } else {
                    "WARN"
                },
                shield.findings.len(),
                shield.nodes_scanned
            );
        }
        "doctor" => {
            let workspace = PathBuf::from(flag_value(&args, "--dir").unwrap_or("."));
            let mut critical_fail = false;
            println!("AgentWiki Doctor — Operational Health Check");
            println!("-------------------------------------------");

            // 1. Store & Snapshot
            if !db_path.exists() && !wal_path_for(&db_path).exists() {
                println!(
                    "[WARN] Store:        not initialized at {} (run `agent-wiki setup <claude|codex|opencode|cursor>`)",
                    db_path.display()
                );
                return Ok(());
            }
            let wiki = load_or_new(&db_path)?;
            println!(
                "[PASS] Store:        {} ({} nodes, {} edges, rev={})",
                db_path.display(),
                wiki.store.node_count(),
                wiki.store.edge_count(),
                wiki.store.revision()
            );

            // 2. WAL Durability
            let wal = AgentWiki::inspect_wal(&db_path)?;
            println!(
                "[PASS] WAL:          {} (pending_records={}, corrupted={}, {} bytes)",
                if wal.wal_exists {
                    "active"
                } else {
                    "clean/compacted"
                },
                wal.pending_records,
                wal.corrupted_lines,
                wal.wal_bytes
            );

            // 3. 4-Bit Model2Vec & `.rq4` HNSW Cache
            if let Some(model) = AgentWiki::discover_local_model2vec(&db_path) {
                let rq4_path = db_path.with_extension("rq4");
                let content_fp = wiki.store.active_content_fingerprint();
                let rq4_status = if rq4_path.exists()
                    && let Ok((idx, cached_fp, _)) =
                        agent_wiki_rs::retrieval::Rabitq4BitHnswIndex::load_rq4(&rq4_path)
                {
                    if cached_fp == content_fp {
                        format!("synced ({} vecs, <5ms cold start)", idx.len())
                    } else {
                        "stale (auto-rebuilds on next search/sync)".to_string()
                    }
                } else {
                    "not built yet (auto-builds on next search/sync)".to_string()
                };
                println!(
                    "[PASS] 4-Bit Neural: `{}` (Q4 {:.2} MB RAM, dim={}) | .rq4 cache: {rq4_status}",
                    model.model_name(),
                    model.weight_bytes() as f64 / (1024.0 * 1024.0),
                    model.dim()
                );
            } else {
                println!(
                    "[INFO] 4-Bit Neural: not attached (0-model pure-std mode; set AGENT_WIKI_M2V or place .agent_wiki/model.m2v4)"
                );
            }

            // 4. AgentShield Security
            let shield = wiki.shield_scan();
            if shield.findings.is_empty() {
                println!(
                    "[PASS] AgentShield:  clean (0 findings across {} nodes)",
                    shield.nodes_scanned
                );
            } else {
                critical_fail = true;
                println!(
                    "[FAIL] AgentShield:  {} security findings detected (run `agent-wiki shield --quarantine`)",
                    shield.findings.len()
                );
            }

            // 5. Structural Lint (11 checks)
            let lint = wiki.lint(now_ts(), LintConfig::default());
            let health_pct = lint.health_score() * 100.0;
            let lint_tag = if health_pct >= 70.0 { "PASS" } else { "WARN" };
            println!(
                "[{lint_tag}] Lint:         health={health_pct:.0}/100 (conflicts={}, broken_links={}, orphans={}, stale={})",
                lint.conflicts.len(),
                lint.broken_links.len(),
                lint.orphans.len(),
                lint.stale_nodes.len()
            );

            // 6. Doc-vs-Code Drift
            let drift = wiki.detect_drift(DriftConfig::default());
            println!(
                "[{}] Drift:        {} doc-vs-code drift findings",
                if drift.findings.is_empty() {
                    "PASS"
                } else {
                    "INFO"
                },
                drift.findings.len()
            );

            // 7. DOX Hierarchical AGENTS.md
            let dox = AgentWiki::verify_dox(&workspace, &[])?;
            println!(
                "[{}] DOX:          {} contracts verified ({} violations)",
                if dox.violations.is_empty() {
                    "PASS"
                } else {
                    "WARN"
                },
                dox.contracts_found,
                dox.violations.len()
            );

            if critical_fail {
                process::exit(1);
            }
        }
        "sync" => {
            let dir = args.get(1).map_or(".", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.sync_dir(dir, now_ts())?;
            wiki.save_with_binary_cache(&db_path)?;
            let m2v_note = wiki
                .auto_attach_local_model2vec(&db_path)
                .map_or_else(String::new, |(name, n, _)| {
                    format!(", rq4_cache={n} vecs ({name})")
                });
            println!(
                "Synced '{}': scanned={}, synced={} (code={}, symbols={}, calls={}, boundaries={}, tables={}, artifacts={}, tests={}, openapi={}, notebooks={}, llms_links={}), skipped={}, claims={}, edges={}, unresolved={}{m2v_note}",
                dir,
                rep.files_scanned,
                rep.files_synced,
                rep.code_files_synced,
                rep.symbols_extracted,
                rep.calls_wired,
                rep.boundaries_extracted,
                rep.sql_tables_extracted,
                rep.artifacts_extracted,
                rep.test_examples_extracted,
                rep.openapi_endpoints_extracted,
                rep.notebooks_extracted,
                rep.llms_txt_links_extracted,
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
                eprintln!(
                    "Usage: agent-wiki retain <kind> <title> <body> [--wal] [--sanitize] [--immutable] [--category <name>]"
                );
                process::exit(2);
            }
            let use_wal = args.iter().any(|a| a == "--wal");
            let use_sanitize = args.iter().any(|a| a == "--sanitize");
            let is_immutable = args.iter().any(|a| a == "--immutable");
            let custom_cat = flag_value(&args[4..], "--category");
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
            let mut draft = NodeDraft::new(kind, &args[2], &args[3], now)
                .with_trust(SourceTrust::HumanSpec, 0.90)
                .with_immutable(is_immutable);
            if let Some(cc) = custom_cat {
                draft = draft.with_custom_category(cc);
            }
            let mut redacted = 0_usize;
            if use_sanitize {
                let s = sanitize_node_draft(&mut draft, &PrivacyConfig::default());
                redacted = s.private_blocks_stripped + s.secrets_redacted;
            }
            let wal_draft = draft.clone();
            let res = wiki.retain(draft)?;
            if use_wal {
                let bytes =
                    AgentWiki::append_wal(&db_path, &WalOp::RetainNode(Box::new(wal_draft)))?;
                println!(
                    "Retained {} ({:?}) [WAL +{} bytes, immutable={}, redacted={}]",
                    res.node_id, res.action, bytes, is_immutable, redacted
                );
            } else {
                let _ = wiki.compact_wal(&db_path)?;
                println!(
                    "Retained {} ({:?}, immutable={}, redacted={})",
                    res.node_id, res.action, is_immutable, redacted
                );
            }
        }
        "search" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki search <query> [top_k] [--filter <expr>] [--max-per-source N] [--project <p>] [--soft-project <mult>] [--show-expired] [--criteria <expr>]"
                );
                process::exit(2);
            }
            let mut wiki = load_with_local_model(&db_path)?;
            let top_k = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6);
            let mut req = QueryRequest::current(&args[1], now_ts()).with_top_k(top_k);
            if let Some(raw_flt) = flag_value(&args[2..], "--filter") {
                req = req.with_filter(MetadataFilter::parse_expr(raw_flt)?);
            }
            if let Some(mps) =
                flag_value(&args[2..], "--max-per-source").and_then(|s| s.parse::<usize>().ok())
            {
                req = req.with_max_per_source(mps);
            }
            if let Some(proj) = flag_value(&args[2..], "--project") {
                req = req.with_project_scope(proj);
            }
            if let Some(pen) =
                flag_value(&args[2..], "--soft-project").and_then(|s| s.parse::<f64>().ok())
            {
                req = req.with_soft_project_penalty(pen);
            }
            if args.iter().any(|a| a == "--show-expired") {
                req = req.with_show_expired(true);
            }
            if args.iter().any(|a| a == "--show-forgotten") {
                req = req.with_show_forgotten(true);
            }
            if let Some(min_s) =
                flag_value(&args[2..], "--min-score").and_then(|s| s.parse::<f64>().ok())
            {
                req = req.with_score_threshold(min_s);
            }
            if let Some(crit_raw) = flag_value(&args[2..], "--criteria") {
                req = req.with_criteria(RetrievalCriteria::parse_expr(crit_raw)?);
            }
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
                eprintln!("Usage: agent-wiki pack <query> [token_budget] [--cache-aligned]");
                process::exit(2);
            }
            let mut wiki = load_with_local_model(&db_path)?;
            let cache_aligned = args.iter().any(|a| a == "--cache-aligned");
            let budget = args
                .iter()
                .skip(2)
                .find_map(|s| s.parse::<usize>().ok())
                .unwrap_or(1000);
            let req = QueryRequest::current(&args[1], now_ts());
            let pkt = if cache_aligned {
                wiki.pack_cache_aligned(&req, budget)
            } else {
                wiki.pack(&req, budget)
            };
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
                    let succeeded = !args.iter().any(|a| a == "--failed");
                    let error_note = flag_value(&args, "--error").map(ToString::to_string);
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
                            succeeded,
                            error_note,
                        },
                        Some(&obs_path),
                    )?;
                    wiki.save(&db_path)?;
                    println!(
                        "Observed event (jsonl={}, ok={}, instinct={:?}, promoted_global={})",
                        out.logged_jsonl, succeeded, out.instinct_id, out.promoted_to_global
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
                    let obs_path = flag_value(&args, "--observations").map_or_else(
                        || {
                            db_path
                                .parent()
                                .unwrap_or_else(|| std::path::Path::new(".agent_wiki"))
                                .join("observations.jsonl")
                        },
                        PathBuf::from,
                    );
                    let obs_opt = obs_path.exists().then_some(obs_path.as_path());
                    let rep = hook_session_end_with_observations(&mut wiki, project, obs_opt, now);
                    wiki.save(&db_path)?;
                    println!(
                        "SessionEnd: obs_replayed={}, nudges={}, harmful_pruned={}, instincts_pruned={}, skills_evolved={}, merged={}, quarantined={}, hot_prefetched={}",
                        rep.observations_replayed,
                        rep.nudges_applied,
                        rep.harmful_bullets_pruned,
                        rep.instincts_pruned,
                        rep.skills_evolved,
                        rep.duplicates_merged,
                        rep.nodes_quarantined,
                        rep.hot_prefetched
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
                "Filed back {} grounded in {} evidence links (faithfulness={:.1}%, critic_quarantined={}, unsupported={})",
                out.wiki_node_id,
                out.evidence_links,
                out.faithfulness_score * 100.0,
                out.critic_quarantined,
                out.unsupported_claims.len()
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
            let mut wiki = load_with_local_model(&db_path)?;
            serve_web_ui(&mut wiki, &format!("127.0.0.1:{port}"))?;
        }
        "export-wiki" => {
            let dir = args.get(1).map_or("./wiki_export", String::as_str);
            let wiki = load_or_new(&db_path)?;
            let count = wiki.export_wiki(dir)?;
            println!("Exported {count} Markdown knowledge files to {dir}");
        }
        "drift" => {
            let mut wiki = load_or_new(&db_path)?;
            let attach = args.iter().any(|a| a == "--attach-edges");
            let now = now_ts();
            let rep = if attach {
                let (r, linked) = wiki.detect_and_link_drift(DriftConfig::default(), now);
                wiki.save(&db_path)?;
                println!("Attached {linked} DocDriftsFrom hyperedge(s).");
                r
            } else {
                wiki.detect_drift(DriftConfig::default())
            };
            println!("{}", rep.to_markdown(&wiki.store));
        }
        "ab-eval" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki ab-eval <paired.json> [--require-sig] [--allow-regression]"
                );
                process::exit(2);
            }
            let raw = fs::read_to_string(&args[1])?;
            let obs = parse_paired_observations_json(&raw)?;
            let cfg = AbEvalConfig {
                strict_no_regression: !args.iter().any(|a| a == "--allow-regression"),
                require_significance: args.iter().any(|a| a == "--require-sig"),
                ..AbEvalConfig::default()
            };
            let rep = AgentWiki::ab_eval(&obs, cfg);
            println!("{}", rep.to_markdown());
            if !rep.gate_passed {
                process::exit(1);
            }
        }
        "skill-opt" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki skill-opt <skill_id> [--epochs N] [--lr N] [--stage]");
                process::exit(2);
            }
            let raw_id = args[1].strip_prefix('n').unwrap_or(&args[1]);
            let Ok(num) = raw_id.parse::<u64>() else {
                eprintln!("Invalid skill_id: {}", args[1]);
                process::exit(2);
            };
            let skill_id = NodeId(num);
            let epochs = flag_value(&args, "--epochs")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3);
            let lr = flag_value(&args, "--lr")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3);
            let stage_only = args.iter().any(|a| a == "--stage");
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            let query = wiki
                .store
                .node(skill_id)
                .map_or_else(|| "skill".to_string(), |n| n.title.clone());
            let held_out = vec![SkillEvalCase::new("cli_smoke", query, now)];
            let cfg = SkillOptConfig {
                epochs,
                initial_lr_edits: lr,
                dry_run_stage_only: stage_only,
                ..SkillOptConfig::default()
            };
            let rep = wiki.optimize_skill(skill_id, &held_out, &[], &cfg, now)?;
            if stage_only {
                let state_root = db_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new(".agent_wiki"));
                let run_id = format!("run_{}", now.raw());
                let rel_target = format!("skills/{}/SKILL.md", rep.skill_id);
                let manifest = AgentWiki::stage_proposals(
                    state_root,
                    ".",
                    &run_id,
                    &[StagedFile {
                        target_rel_path: rel_target,
                        proposed_content: rep.optimized_body.clone(),
                        unified_diff: rep.unified_diff.clone(),
                    }],
                    Some(&rep),
                    rep.final_ab.gate_passed,
                    now,
                )?;
                println!(
                    "Staged proposal `{}` at {} (gate_passed={})",
                    manifest.run_id,
                    manifest.staging_dir.display(),
                    manifest.gate_passed
                );
            }
            wiki.save(&db_path)?;
            println!(
                "SkillOpt `{}` ({}): accepted={}, rejected={}, tabu_skipped={}, slow_compacted={}\n{}",
                rep.skill_title,
                rep.skill_id,
                rep.accepted_patches.len(),
                rep.rejected_patches.len(),
                rep.tabu_skipped,
                rep.slow_compacted,
                rep.unified_diff
            );
        }
        "sleep" => {
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            let project = flag_value(&args, "--project").unwrap_or("default");
            let harvest_dir = flag_value(&args, "--harvest").unwrap_or(".agent_wiki");
            let h_rep = wiki.harvest_sessions(harvest_dir, project, now)?;
            let d_rep = wiki.dream(now, DreamConfig::default());
            let e_rep = wiki.evolve_instincts(Some(project), now, InstinctConfig::default(), false);
            wiki.save(&db_path)?;
            println!(
                "Sleep cycle complete: harvested={} tasks ({} episodes, {} instincts, {} redacted) | dream merged={} workflows={} | evolved_skills={}",
                h_rep.tasks.len(),
                h_rep.episodes_ingested,
                h_rep.instincts_updated,
                h_rep.lines_redacted,
                d_rep.duplicates_merged,
                d_rep.induced_workflows.len(),
                e_rep.created_skills.len()
            );
            let state_root = db_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".agent_wiki"));
            let staged = list_staged_proposals(state_root)?;
            if !staged.is_empty() {
                println!("Pending staged runs: {}", staged.len());
            }
        }
        "adopt" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki adopt <run_id> [--workspace <dir>] [--force]");
                process::exit(2);
            }
            let workspace = flag_value(&args, "--workspace").unwrap_or(".");
            let force = args.iter().any(|a| a == "--force");
            let state_root = db_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".agent_wiki"));
            let rep = AgentWiki::adopt_staged(state_root, workspace, &args[1], force)?;
            println!(
                "Adopted `{}`: {} file(s) updated, backup saved to {}",
                rep.run_id,
                rep.files_adopted.len(),
                rep.backup_dir.display()
            );
        }
        "rollback" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki rollback <run_id> [--workspace <dir>]");
                process::exit(2);
            }
            let workspace = flag_value(&args, "--workspace").unwrap_or(".");
            let state_root = db_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".agent_wiki"));
            let rep = AgentWiki::rollback_staged(state_root, workspace, &args[1])?;
            println!(
                "Rolled back `{}`: restored={} file(s), removed={} newly created file(s)",
                rep.run_id,
                rep.files_restored.len(),
                rep.files_removed.len()
            );
        }
        "package-skills" => {
            let out_dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map_or("./agent_skills_pack", String::as_str);
            let project = flag_value(&args, "--project").unwrap_or("project");
            let target = flag_value(&args, "--target")
                .and_then(SkillPackageTarget::parse)
                .unwrap_or(SkillPackageTarget::All);
            let split = flag_value(&args, "--split-threshold")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2);
            let wiki = load_or_new(&db_path)?;
            let cfg = SkillPackageConfig {
                project_name: project.to_string(),
                target,
                router_split_threshold: split,
                project_scope: Some(project.to_string()),
            };
            let rep = wiki.package_skills(out_dir, &cfg)?;
            println!(
                "Packaged {} files into '{}' (target={}, router={}, subskills={}, cursor_rules={}, llms_txt={})",
                rep.files_written.len(),
                out_dir,
                target.as_str(),
                rep.router.router_enabled,
                rep.subskills_generated,
                rep.cursor_rules_generated,
                rep.llms_txt_emitted
            );
        }
        "compress" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki compress <file> [--max-tokens N] [--query <focus>]");
                process::exit(2);
            }
            let raw = fs::read_to_string(&args[1])?;
            let max_tokens = flag_value(&args, "--max-tokens")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(350);
            let query_focus = flag_value(&args, "--query").map(ToString::to_string);
            let mut wiki = load_or_new(&db_path)?;
            let out = wiki.compress_payload(
                &raw,
                &CompressConfig {
                    target_max_tokens: max_tokens,
                    query_focus,
                    ..CompressConfig::default()
                },
            );
            let ccr_dir = db_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".agent_wiki"))
                .join("ccr");
            wiki.ccr.mirror_to_dir(&out.cache_key, &ccr_dir)?;
            println!(
                "CCR key={} type={} raw={}t -> {}t ({:.1}% saved, anomalies={})\n\n{}",
                out.cache_key,
                out.content_type.as_str(),
                out.raw_tokens,
                out.compressed_tokens,
                out.savings_ratio * 100.0,
                out.anomalies_preserved,
                out.text
            );
        }
        "ccr-get" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki ccr-get <ccr_key> [--filter <text>]");
                process::exit(2);
            }
            let filter = flag_value(&args, "--filter");
            let ccr_dir = db_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".agent_wiki"))
                .join("ccr");
            let mut wiki = AgentWiki::new();
            if let Some(text) = wiki.retrieve_cached(&args[1], filter, None, Some(&ccr_dir)) {
                println!("{text}");
            } else {
                eprintln!("CCR cache miss for `{}`", args[1]);
                process::exit(1);
            }
        }
        "dox" => {
            let sub = args.get(1).map_or("verify", String::as_str);
            match sub {
                "compile" => {
                    let out_dir = args
                        .get(2)
                        .filter(|a| !a.starts_with("--"))
                        .map_or(".", String::as_str);
                    let project = flag_value(&args, "--project").unwrap_or("project");
                    let wiki = load_or_new(&db_path)?;
                    let rep = wiki.compile_dox(out_dir, project, &[])?;
                    println!(
                        "Compiled DOX contract tree to '{}': {} files ({} child contracts, {} custom blocks preserved)",
                        out_dir,
                        rep.files_written.len(),
                        rep.child_contracts,
                        rep.custom_blocks_preserved
                    );
                }
                "resolve" => {
                    if args.len() < 3 {
                        eprintln!(
                            "Usage: agent-wiki dox resolve <target_path> [--workspace <dir>]"
                        );
                        process::exit(2);
                    }
                    let ws = flag_value(&args, "--workspace").unwrap_or(".");
                    let res = AgentWiki::resolve_dox(ws, &args[2])?;
                    println!("{}", res.to_markdown());
                    if !res.violations.is_empty() {
                        process::exit(1);
                    }
                }
                _ => {
                    let ws = flag_value(&args, "--workspace").unwrap_or(".");
                    let use_git = args.iter().any(|a| a == "--git");
                    let changed = if use_git {
                        git_changed_files(ws)
                    } else {
                        let mut files = Vec::new();
                        let mut idx = 2_usize;
                        while idx < args.len() {
                            if args[idx] == "--workspace" {
                                idx += 2;
                                continue;
                            }
                            if !args[idx].starts_with("--") {
                                files.push(args[idx].clone());
                            }
                            idx += 1;
                        }
                        files
                    };
                    let rep = AgentWiki::verify_dox(ws, &changed)?;
                    println!("{}", rep.to_markdown());
                    if !rep.is_clean() {
                        process::exit(1);
                    }
                }
            }
        }
        "okf-export" => {
            let out_dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map_or("./okf_bundle", String::as_str);
            let name = flag_value(&args, "--name").unwrap_or("AgentWiki");
            let with_viz = args.iter().any(|a| a == "--viz");
            let wiki = load_or_new(&db_path)?;
            let rep = if with_viz {
                wiki.export_okf_with_viz(out_dir, name, now_ts())?
            } else {
                wiki.export_okf(out_dir, name, now_ts())?
            };
            println!(
                "Exported OKF v0.3 bundle to '{}': concepts={}, indexes={}, resource_uris={}, graph_links={}, viz_html={}",
                out_dir,
                rep.concept_files_written,
                rep.index_files_written,
                rep.resource_uris_exported,
                rep.graph_links_emitted,
                rep.viz_html_written
            );
        }
        "okf-validate" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki okf-validate <bundle_dir>");
                process::exit(2);
            }
            let rep = AgentWiki::validate_okf(&args[1])?;
            println!("{}", rep.to_markdown());
            if !rep.is_valid() {
                process::exit(1);
            }
        }
        "okf-import" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki okf-import <bundle_dir>");
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.import_okf(&args[1], now_ts())?;
            wiki.save(&db_path)?;
            println!(
                "Imported OKF v0.3 bundle '{}': files={}, resource_uris={}, custom_keys={}, edges={}",
                args[1],
                rep.files_imported,
                rep.resources_bound,
                rep.custom_keys_preserved,
                rep.edges_wired
            );
        }
        "wal-status" => {
            let st = AgentWiki::inspect_wal(&db_path)?;
            println!(
                "Snapshot: {} (exists={}, {} bytes)\nWAL:      {} (exists={}, {} bytes, pending_records={}, corrupted_lines={})",
                st.snapshot_path.display(),
                st.snapshot_exists,
                st.snapshot_bytes,
                st.wal_path.display(),
                st.wal_exists,
                st.wal_bytes,
                st.pending_records,
                st.corrupted_lines
            );
        }
        "compact-wal" => {
            let wiki = load_or_new(&db_path)?;
            let rep = wiki.compact_wal(&db_path)?;
            println!(
                "Compacted WAL into {}: records={}, wal_bytes_freed={}, snapshot_bytes={}, nodes={}, edges={}",
                db_path.display(),
                rep.records_compacted,
                rep.wal_bytes_freed,
                rep.snapshot_bytes,
                rep.nodes_total,
                rep.edges_total
            );
        }
        "watch" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map_or(".", String::as_str);
            let once = args.iter().any(|a| a == "--once");
            let max_ticks = if once {
                Some(1)
            } else {
                flag_value(&args, "--ticks").and_then(|s| s.parse::<u64>().ok())
            };
            let interval_ms = flag_value(&args, "--interval-ms")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1_500);
            let run_shield = !args.iter().any(|a| a == "--no-shield");
            let run_drift = !args.iter().any(|a| a == "--no-drift");
            let run_dox_verify = args.iter().any(|a| a == "--dox-verify");

            let mut wiki = load_or_new(&db_path)?;
            let mut state = WatchState::from_manifest(&wiki.sync_manifest);
            let cfg = WatchConfig {
                interval_ms,
                max_ticks,
                run_shield,
                run_drift,
                run_dox_verify,
                persist_snapshot_path: Some(db_path.clone()),
            };
            let _ = watch_loop(&mut wiki, dir, &mut state, &cfg, |tick| {
                println!("{}", tick.to_summary_line());
                for alert in &tick.shield_alerts {
                    println!(
                        "  [AgentShield {:?}] {} — {}",
                        alert.severity, alert.location, alert.detail
                    );
                }
            })?;
        }
        "live-ab" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki live-ab <manifest.json> --cmd-a <cmd> --cmd-b <cmd> [--require-sig] [--json]"
                );
                process::exit(2);
            }
            let Some(cmd_a) = flag_value(&args, "--cmd-a") else {
                eprintln!("live-ab requires --cmd-a <shell_command>");
                process::exit(2);
            };
            let Some(cmd_b) = flag_value(&args, "--cmd-b") else {
                eprintln!("live-ab requires --cmd-b <shell_command>");
                process::exit(2);
            };
            let require_sig = args.iter().any(|a| a == "--require-sig");
            let as_json = args.iter().any(|a| a == "--json");
            let raw = fs::read_to_string(&args[1])?;
            let tasks = parse_live_ab_manifest_json(&raw)?;
            let cfg = LiveAbConfig {
                cmd_a: cmd_a.to_string(),
                cmd_b: cmd_b.to_string(),
                working_dir: flag_value(&args, "--cwd").map(PathBuf::from),
                ab_config: AbEvalConfig {
                    require_significance: require_sig,
                    ..AbEvalConfig::default()
                },
            };
            let rep = AgentWiki::run_live_ab(&tasks, &cfg)?;
            if as_json {
                println!("{}", rep.to_json().to_json_string());
            } else {
                println!("{}", rep.to_markdown());
            }
            if !rep.stats.gate_passed {
                process::exit(1);
            }
        }
        "ingest-dataset" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki ingest-dataset <locomo|longmemeval|swebench> <file> [--eval]"
                );
                process::exit(2);
            }
            let format = args[1].as_str();
            let raw = fs::read_to_string(&args[2])?;
            let run_eval = args.iter().any(|a| a == "--eval");
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            match format {
                "locomo" => {
                    let rep = wiki.ingest_locomo(&raw, now)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!(
                        "Ingested LoCoMo '{}': sessions={}, turns={}, claims={}, updates={}, qa_cases={}",
                        args[2],
                        rep.sessions_ingested,
                        rep.turns_ingested,
                        rep.claims_extracted,
                        rep.beliefs_updated,
                        rep.eval_cases.len()
                    );
                    if run_eval {
                        let qa = wiki.eval_external_qa(&rep.eval_cases, 5);
                        println!(
                            "LoCoMo QA Eval: {}/{} answerable, {}/{} abstention, overall={:.1}%",
                            qa.answerable_correct,
                            qa.answerable_total,
                            qa.abstention_correct,
                            qa.abstention_total,
                            qa.overall_accuracy * 100.0
                        );
                    }
                }
                "longmemeval" => {
                    let rep = wiki.ingest_longmemeval(&raw, now)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!(
                        "Ingested LongMemEval '{}': sessions={}, turns={}, claims={}, updates={}, qa_cases={}",
                        args[2],
                        rep.sessions_ingested,
                        rep.turns_ingested,
                        rep.claims_extracted,
                        rep.beliefs_updated,
                        rep.eval_cases.len()
                    );
                    if run_eval {
                        let qa = wiki.eval_external_qa(&rep.eval_cases, 5);
                        println!(
                            "LongMemEval QA Eval: {}/{} answerable, {}/{} abstention, overall={:.1}%",
                            qa.answerable_correct,
                            qa.answerable_total,
                            qa.abstention_correct,
                            qa.abstention_total,
                            qa.overall_accuracy * 100.0
                        );
                    }
                }
                "swebench" => {
                    let insts = parse_swebench_tasks_json(&raw)?;
                    let total_gold: usize = insts.iter().map(|i| i.gold_files.len()).sum();
                    println!(
                        "Parsed SWE-bench '{}': instances={}, total_gold_files={}",
                        args[2],
                        insts.len(),
                        total_gold
                    );
                }
                other => {
                    eprintln!("Unknown dataset format '{other}' (use locomo|longmemeval|swebench)");
                    process::exit(2);
                }
            }
        }
        "block" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let agent = flag_value(&args, "--agent");
            let exp_ver =
                flag_value(&args, "--expected-version").and_then(|s| s.parse::<u64>().ok());
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            match sub {
                "list" => {
                    for b in wiki.store.core_blocks().values() {
                        if b.can_read(agent) {
                            println!(
                                "{} [v{}, pinned={}, {:?}, {}/{} chars] — {}",
                                b.label,
                                b.version,
                                b.pinned,
                                b.visibility,
                                b.chars_used(),
                                b.limit_chars,
                                b.description
                            );
                        }
                    }
                }
                "get" => {
                    let label = args.get(2).map_or("persona", String::as_str);
                    if let Some(b) = wiki.store.block(label).filter(|b| b.can_read(agent)) {
                        println!(
                            "# Block '{}' (v{}, pinned={}, {}/{} chars)\n{}",
                            b.label,
                            b.version,
                            b.pinned,
                            b.chars_used(),
                            b.limit_chars,
                            b.value
                        );
                    } else {
                        eprintln!("Block '{label}' not found or access denied");
                        process::exit(1);
                    }
                }
                "create" => {
                    if args.len() < 4 {
                        eprintln!(
                            "Usage: agent-wiki block create <label> <value> [--desc <text>] [--limit N] [--agent <owner>] [--private|--shared <a,b>]"
                        );
                        process::exit(2);
                    }
                    let desc = flag_value(&args, "--desc").unwrap_or("");
                    let limit = flag_value(&args, "--limit")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(DEFAULT_BLOCK_CHAR_LIMIT);
                    let mut blk = CoreMemoryBlock::new(&args[2], desc, &args[3], limit, now)?;
                    if args.iter().any(|a| a == "--read-only") {
                        blk = blk.with_read_only(true);
                    }
                    if args.iter().any(|a| a == "--private") {
                        blk = blk.with_access(
                            agent.unwrap_or("system"),
                            BlockVisibility::Private,
                            Vec::<String>::new(),
                        );
                    } else if let Some(shared_csv) = flag_value(&args, "--shared") {
                        let peers: Vec<String> = shared_csv
                            .split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                        blk = blk.with_access(
                            agent.unwrap_or("system"),
                            BlockVisibility::Shared,
                            peers,
                        );
                    }
                    let label = blk.label.clone();
                    let wal_blk = blk.clone();
                    wiki.upsert_block(blk);
                    let _ = AgentWiki::append_wal(&db_path, &WalOp::UpsertBlock(wal_blk))?;
                    println!("Created Core Memory Block '{label}' (v1)");
                }
                "append" | "rethink" | "replace" | "pin" | "unpin" => {
                    if args.len() < 3 {
                        eprintln!(
                            "Usage: agent-wiki block <append|replace|rethink|pin|unpin> <label> [args...]"
                        );
                        process::exit(2);
                    }
                    let label = &args[2];
                    let op = match sub {
                        "append" => BlockEditOp::Append {
                            text: args.get(3).cloned().unwrap_or_default(),
                        },
                        "replace" => BlockEditOp::Replace {
                            old_str: args.get(3).cloned().unwrap_or_default(),
                            new_str: args.get(4).cloned().unwrap_or_default(),
                        },
                        "pin" => BlockEditOp::SetPinned { pinned: true },
                        "unpin" => BlockEditOp::SetPinned { pinned: false },
                        _ => BlockEditOp::Rethink {
                            new_value: args.get(3).cloned().unwrap_or_default(),
                        },
                    };
                    let out = wiki.edit_block(label, op, agent, exp_ver, now)?;
                    if let Some(blk) = wiki.store.block(&out.label) {
                        let _ = AgentWiki::append_wal(&db_path, &WalOp::UpsertBlock(blk.clone()))?;
                    }
                    println!(
                        "Updated block '{}' v{} -> v{} ({}/{} chars)",
                        out.label,
                        out.old_version,
                        out.new_version,
                        out.chars_used,
                        out.limit_chars
                    );
                }
                other => {
                    eprintln!("Unknown block subcommand '{other}'");
                    process::exit(2);
                }
            }
        }
        "vfs" => {
            let sub = args.get(1).map_or("ls", String::as_str);
            let uri = args
                .get(2)
                .filter(|a| !a.starts_with("--"))
                .map_or("wiki://", String::as_str);
            let agent = flag_value(&args, "--agent");
            let wiki = load_or_new(&db_path)?;
            let now = now_ts();
            match sub {
                "ls" => {
                    for e in wiki.vfs_ls(uri, agent, now)? {
                        println!(
                            "{:<5} {:<48} ({:>3}) {}",
                            e.kind.as_str(),
                            e.uri,
                            e.child_count,
                            e.abstract_l0
                        );
                    }
                }
                "tree" => {
                    let depth = flag_value(&args, "--depth")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(3);
                    println!("{}", wiki.vfs_tree(uri, depth, agent, now)?);
                }
                "cat" => {
                    let tier = match flag_value(&args, "--tier")
                        .unwrap_or("l1")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "l0" => ResolutionTier::L0,
                        "l2" => ResolutionTier::L2,
                        _ => ResolutionTier::L1,
                    };
                    println!("{}", wiki.vfs_cat(uri, tier, agent, now)?);
                }
                "grep" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki vfs grep <pattern> [scope_uri]");
                        process::exit(2);
                    }
                    let pat = &args[2];
                    let scope = args
                        .get(3)
                        .filter(|a| !a.starts_with("--"))
                        .map_or("wiki://", String::as_str);
                    for h in wiki.vfs_grep(scope, pat, agent, now) {
                        println!("{} — {}", h.uri, h.snippet);
                    }
                }
                "find" => {
                    if args.len() < 3 {
                        eprintln!(
                            "Usage: agent-wiki vfs find <query> [--scope wiki://...] [--beam N]"
                        );
                        process::exit(2);
                    }
                    let query = &args[2];
                    let scope = flag_value(&args, "--scope").unwrap_or("wiki://");
                    let beam = flag_value(&args, "--beam")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(3);
                    let res = wiki.vfs_search(
                        query,
                        scope,
                        &VfsSearchConfig {
                            beam_width: beam,
                            agent_id: agent.map(ToString::to_string),
                            now,
                            ..VfsSearchConfig::default()
                        },
                    );
                    println!("{}", res.trajectory.to_markdown());
                    for h in &res.hits {
                        println!("  [{:.3}] {} — {}", h.score, h.uri, h.title);
                    }
                }
                other => {
                    eprintln!("Unknown vfs subcommand '{other}' (use ls|tree|cat|grep|find)");
                    process::exit(2);
                }
            }
        }
        "ontology" => {
            let sub = args.get(1).map_or("show", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "load" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki ontology load <schema.json>");
                        process::exit(2);
                    }
                    let raw = fs::read_to_string(&args[2])?;
                    let ont = OntologySchema::parse_json(&raw)?;
                    let tc = ont.types.len();
                    let rc = ont.allowed_relations.len();
                    let name = ont.name.clone();
                    let wal_ont = ont.clone();
                    wiki.set_ontology(ont);
                    let _ = AgentWiki::append_wal(&db_path, &WalOp::SetOntology(wal_ont))?;
                    println!("Loaded ontology '{name}': types={tc}, allowed_relations={rc}");
                }
                "expand" => {
                    let q = args.get(2).map_or("", String::as_str);
                    let terms = wiki.store.ontology().expand_query_terms(q);
                    println!("Ontology expansion for '{q}': {}", terms.join(", "));
                }
                _ => {
                    println!("{}", wiki.store.ontology().to_json().to_json_string());
                }
            }
        }
        "ask" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki ask <query> [--budget N] [--agent <id>] [--project <p>]"
                );
                process::exit(2);
            }
            let budget = flag_value(&args, "--budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900);
            let agent = flag_value(&args, "--agent");
            let project = flag_value(&args, "--project");
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.ask(&args[1], agent, project, budget, now_ts())?;
            println!("{}", rep.rendered);
        }
        "cube" => {
            let sub = args.get(1).map_or("inspect", String::as_str);
            let agent = flag_value(&args, "--agent");
            let now = now_ts();
            match sub {
                "export" => {
                    let out = args
                        .get(2)
                        .filter(|a| !a.starts_with("--"))
                        .map_or("export.memcube.json", String::as_str);
                    let wiki = load_or_new(&db_path)?;
                    let cube_id = flag_value(&args, "--id").unwrap_or("agent_wiki_cube");
                    let vis = AccessVisibility::parse(
                        flag_value(&args, "--visibility").unwrap_or("public"),
                    );
                    let allowed = flag_value(&args, "--allow").map_or_else(
                        std::collections::BTreeSet::new,
                        |csv| {
                            csv.split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .collect()
                        },
                    );
                    let rep = wiki.export_cube(
                        &MemCubeExportConfig {
                            cube_id: cube_id.to_string(),
                            owner: agent.unwrap_or("system").to_string(),
                            visibility: vis,
                            allowed_agents: allowed,
                            filter_tag: flag_value(&args, "--tag").map(ToString::to_string),
                            filter_project: flag_value(&args, "--project").map(ToString::to_string),
                            exporting_agent: agent.map(ToString::to_string),
                            now,
                            ..MemCubeExportConfig::default()
                        },
                        out,
                    )?;
                    println!(
                        "Exported MemCube '{}' to {} ({} bytes, nodes={}, edges={}, blocks={}, checksum={})",
                        rep.metadata.cube_id,
                        rep.path.display(),
                        rep.bytes_written,
                        rep.metadata.node_count,
                        rep.metadata.edge_count,
                        rep.metadata.block_count,
                        rep.metadata.checksum
                    );
                }
                "mount" => {
                    if args.len() < 3 {
                        eprintln!(
                            "Usage: agent-wiki cube mount <file.memcube.json> [--agent <id>]"
                        );
                        process::exit(2);
                    }
                    let mut wiki = load_or_new(&db_path)?;
                    let rep = wiki.mount_cube(&args[2], agent, now)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!(
                        "Mounted MemCube '{}': nodes_mounted={}, nodes_updated={}, nodes_unchanged={}, edges={}, blocks={}, ontology_types={}, security_blocked={}",
                        rep.cube_id,
                        rep.nodes_mounted,
                        rep.nodes_updated,
                        rep.nodes_unchanged,
                        rep.edges_mounted,
                        rep.blocks_mounted,
                        rep.ontology_types_merged,
                        rep.security_blocked
                    );
                }
                "sweep-ttl" => {
                    let mut wiki = load_or_new(&db_path)?;
                    let expired = wiki.sweep_expired(now);
                    if !expired.is_empty() {
                        let _ = wiki.compact_wal(&db_path)?;
                    }
                    println!("Swept {} expired TTL nodes", expired.len());
                }
                _ => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki cube inspect <file.memcube.json>");
                        process::exit(2);
                    }
                    let meta = AgentWiki::inspect_cube(&args[2])?;
                    println!(
                        "MemCube '{}' [VALID checksum={}]\n  owner={} visibility={:?} nodes={} edges={} blocks={} provenance={}",
                        meta.cube_id,
                        meta.checksum,
                        meta.owner,
                        meta.visibility,
                        meta.node_count,
                        meta.edge_count,
                        meta.block_count,
                        meta.provenance
                    );
                }
            }
        }
        "prefetch" => {
            let agent = flag_value(&args, "--agent");
            let pin = args.iter().any(|a| a == "--pin");
            let mut recent = Vec::new();
            let mut idx = 1_usize;
            while idx < args.len() {
                if args[idx] == "--agent" {
                    idx += 2;
                    continue;
                }
                if !args[idx].starts_with("--")
                    && let Ok(n) = args[idx].trim_start_matches(['n', 'N']).parse::<u64>()
                {
                    recent.push(NodeId(n));
                }
                idx += 1;
            }
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            let plan = if pin {
                let p = wiki.prefetch_pin_hot_block(
                    &recent,
                    agent,
                    now,
                    SchedulerConfig::default(),
                    1_200,
                )?;
                let _ = wiki.compact_wal(&db_path)?;
                p
            } else {
                wiki.prefetch_next_turn(&recent, agent, now, SchedulerConfig::default())
            };
            println!("{}", plan.to_markdown());
        }
        "ledger" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            match sub {
                "verify" => {
                    let valid = wiki.store.evolution_ledger().verify_chain();
                    println!(
                        "Evolution Ledger: {} records | chain_valid={} | pending={} | head={}",
                        wiki.store.evolution_ledger().len(),
                        valid,
                        wiki.store.evolution_ledger().pending_approvals().len(),
                        wiki.store.evolution_ledger().head_hash()
                    );
                    if !valid {
                        process::exit(1);
                    }
                }
                "approve" => {
                    let id = args.get(2).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    let out = wiki.approve_mutation(id, now)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!(
                        "Approved mutation #{} on {}",
                        out.mutation_id,
                        out.target.as_canonical()
                    );
                }
                "reject" => {
                    let id = args.get(2).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    let out = wiki.reject_mutation(id, now)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!("Rejected mutation #{}", out.mutation_id);
                }
                "rollback" => {
                    let id = args.get(2).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    let out = wiki.rollback_mutation(id, now)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!(
                        "Rolled back mutation #{} on {} (audit={:?})",
                        out.mutation_id,
                        out.target.as_canonical(),
                        out.audit_record_id
                    );
                }
                _ => {
                    let limit = flag_value(&args, "--limit")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(20);
                    println!("{}", wiki.store.evolution_ledger().to_markdown(limit));
                }
            }
        }
        "user-model" => {
            let sub = args.get(1).map_or("show", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            match sub {
                "observe" => {
                    if args.len() < 4 {
                        eprintln!(
                            "Usage: agent-wiki user-model observe <slot> <statement> [--env]"
                        );
                        process::exit(2);
                    }
                    let is_env = args.iter().any(|a| a == "--env");
                    let outcome = if is_env {
                        wiki.store.dialectic_model_mut().observe_env_convention(
                            &args[2],
                            &args[3],
                            SourceTrust::HumanSpec,
                            true,
                            now,
                        )
                    } else {
                        wiki.observe_user_preference(
                            &args[2],
                            &args[3],
                            SourceTrust::HumanSpec,
                            true,
                            now,
                        )
                    };
                    let sync = wiki.sync_dialectic_blocks(now)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!(
                        "Dialectic model updated ({outcome:?}): user_model={} chars, env_model={} chars (total={} slots)",
                        sync.user_model_chars, sync.env_model_chars, sync.total_entries
                    );
                }
                _ => {
                    println!(
                        "=== user_model ===\n{}\n\n=== env_model ===\n{}",
                        wiki.store.dialectic_model().render_bounded(true, 1_375),
                        wiki.store.dialectic_model().render_bounded(false, 2_200)
                    );
                }
            }
        }
        "sleep-cycle" => {
            let project = flag_value(&args, "--project")
                .unwrap_or("global")
                .to_string();
            let agent = flag_value(&args, "--agent").map(ToString::to_string);
            let require_approval = args.iter().any(|a| a == "--require-approval");
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.run_sleep_cycle(
                now_ts(),
                &SleepCycleConfig {
                    project_id: project,
                    agent_id: agent,
                    write_approval_required: require_approval,
                    ..SleepCycleConfig::default()
                },
            )?;
            let _ = wiki.compact_wal(&db_path)?;
            println!(
                "Sleep-Time Compute complete: shield_quarantined={}, ttl_swept={}, stale_archived={}, snippets={}, harmful_pruned={}, gepa_promoted={}, skills_evolved={}, dream_dups={}, hot_prefetched={}, ledger_valid={} (total={})",
                rep.shield.quarantined_nodes.len(),
                rep.ttl_expired_swept,
                rep.skill_lifecycle.archived_skills.len(),
                rep.cheatsheet_snippets_curated,
                rep.harmful_bullets_pruned,
                rep.gepa_reports.iter().filter(|r| r.promoted).count(),
                rep.skills_evolved_from_instincts,
                rep.dream.duplicates_merged,
                rep.hot_candidates_prewarmed,
                rep.ledger_chain_valid,
                rep.ledger_total_mutations
            );
        }
        "session-search" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki session-search <query> [top_k] [--success-only] [--observations <path>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let top_k = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            let only_success = args.iter().any(|a| a == "--success-only");
            let obs_path = flag_value(&args, "--observations").map_or_else(
                || {
                    let default_obs = db_path
                        .parent()
                        .unwrap_or_else(|| std::path::Path::new(".agent_wiki"))
                        .join("observations.jsonl");
                    default_obs.exists().then_some(default_obs)
                },
                |p| Some(PathBuf::from(p)),
            );
            let mut wiki = load_or_new(&db_path)?;
            let hits = wiki.session_search(
                query,
                &SessionSearchConfig {
                    top_k: top_k.max(1),
                    only_success,
                    observations_path: obs_path,
                    now: now_ts(),
                    ..SessionSearchConfig::default()
                },
            );
            println!("{}", render_session_hits_markdown(query, &hits));
        }
        "ingest-doc" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki ingest-doc <file.md> [--title <title>] [--tags a,b] [--project <p>]"
                );
                process::exit(2);
            }
            let file_path = &args[1];
            let raw = fs::read_to_string(file_path)?;
            let title = flag_value(&args, "--title").map_or_else(
                || {
                    std::path::Path::new(file_path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Document")
                        .to_string()
                },
                ToString::to_string,
            );
            let tags: Vec<String> = flag_value(&args, "--tags").map_or_default(|s| {
                s.split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
                    .collect()
            });
            let project = flag_value(&args, "--project");
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.ingest_document_graph_rag(
                &title,
                &raw,
                Some(file_path),
                &tags,
                project,
                SourceTrust::HumanSpec,
                now_ts(),
                ChunkerConfig::default(),
            )?;
            let _ = wiki.compact_wal(&db_path)?;
            println!(
                "Ingested Graph+RAG doc '{}' ({}): passages={}, entities={}, bipartite_edges={}, next_edges={}",
                title,
                rep.doc_node_id,
                rep.passage_ids.len(),
                rep.entity_ids.len(),
                rep.bipartite_edges_created,
                rep.next_passage_edges_created
            );
        }
        "graph-rag" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki graph-rag <query> [--mode auto|local|global|dual|drift] [--budget N] [--budget-q N] [--agent <id>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let mode = flag_value(&args, "--mode").map_or(GraphRagMode::Auto, GraphRagMode::parse);
            let budget = flag_value(&args, "--budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900);
            let budget_q = flag_value(&args, "--budget-q")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(36);
            let agent = flag_value(&args, "--agent").map(ToString::to_string);
            let project = flag_value(&args, "--project").map(ToString::to_string);
            let mut wiki = load_with_local_model(&db_path)?;
            let res = wiki.graph_rag(
                query,
                now_ts(),
                &GraphRagConfig {
                    mode,
                    token_budget: budget,
                    relevance_budget_q: budget_q,
                    agent_id: agent,
                    project_scope: project,
                    ..GraphRagConfig::default()
                },
            );
            if res.abstained {
                println!(
                    "Abstained (confidence={:.2}): insufficient grounded Graph+RAG evidence.",
                    res.confidence
                );
            } else {
                println!("{}", res.rendered);
            }
        }
        "resolve-entities" => {
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.resolve_entities(EntityResolutionConfig::default(), now_ts());
            if rep.entities_merged > 0 {
                wiki.save(&db_path)?;
            }
            println!(
                "Entity Resolution: scanned={}, merged={}, aliases_attached={}, edges_rewired={}",
                rep.entities_scanned, rep.entities_merged, rep.aliases_attached, rep.edges_rewired
            );
            for m in &rep.merges {
                println!(
                    "  - `{}` ({}) -> `{}` ({}) [{} sim={:.2}]",
                    m.merged_title,
                    m.merged_id,
                    m.canonical_title,
                    m.canonical_id,
                    m.reason,
                    m.similarity
                );
            }
        }
        "auto-tune" => {
            let apply = args.iter().any(|a| a == "--apply");
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.auto_tune(
                AutoTuneConfig {
                    apply_to_store: apply,
                    ..AutoTuneConfig::default()
                },
                now_ts(),
            );
            if apply {
                wiki.save(&db_path)?;
            }
            println!("{}", rep.markdown);
        }
        "session-commit" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki session-commit <session_id> <transcript_file> [--project <p>] [--diff-out <memory_diff.json>]"
                );
                process::exit(2);
            }
            let session_id = &args[1];
            let raw = fs::read_to_string(&args[2])?;
            let project = flag_value(&args[3..], "--project");
            let diff_out = flag_value(&args[3..], "--diff-out").map(PathBuf::from);
            let now = now_ts();
            let turns = parse_session_transcript_text(&raw, now);
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.commit_session(session_id, project, &turns, diff_out.as_deref(), now)?;
            wiki.save(&db_path)?;
            println!(
                "Committed session '{}': archive={} checkpoint={} ({}t -> {}t), memories={}, merged_entities={}, diff_ops={}\n\n{}",
                rep.session_id,
                rep.archive_uri,
                rep.checkpoint_uri,
                rep.raw_tokens,
                rep.compressed_tokens,
                rep.memories_extracted,
                rep.entities_merged,
                rep.diff_ops.len(),
                rep.working_memory_md
            );
        }
        "plan-ask" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki plan-ask <query> [--budget N] [--agent <id>] [--project <p>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let budget = flag_value(&args[2..], "--budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900);
            let agent = flag_value(&args[2..], "--agent");
            let project = flag_value(&args[2..], "--project");
            let mut wiki = load_with_local_model(&db_path)?;
            let res = wiki.plan_ask(query, agent, project, budget, now_ts())?;
            println!("{}", res.rendered);
        }
        "communities" => {
            let agent = flag_value(&args, "--agent");
            let limit = flag_value(&args, "--limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20);
            let wiki = load_or_new(&db_path)?;
            let hier = wiki.communities(agent, now_ts(), CommunityConfig::default());
            println!("{}", hier.render_markdown(limit));
        }
        "memr3" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki memr3 <query> [--rounds N] [--agent <id>] [--project <p>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let max_rounds = flag_value(&args[2..], "--rounds")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, 5);
            let agent_id = flag_value(&args[2..], "--agent").map(ToString::to_string);
            let project_scope = flag_value(&args[2..], "--project").map(ToString::to_string);
            let mut wiki = load_with_local_model(&db_path)?;
            let res = wiki.memr3(
                query,
                now_ts(),
                &MemR3Config {
                    max_rounds,
                    agent_id,
                    project_scope,
                    ..MemR3Config::default()
                },
            );
            println!("{}", res.rendered);
        }
        "pageindex" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki pageindex <file.md> [query] [--budget N] [--top-k N]");
                process::exit(2);
            }
            let file_path = PathBuf::from(&args[1]);
            let md = fs::read_to_string(&file_path)?;
            let tree = PageIndexTree::from_markdown(file_path.display().to_string(), &md);
            if args.len() >= 3 && !args[2].starts_with("--") {
                let query = &args[2];
                let budget = flag_value(&args[3..], "--budget")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(900);
                let top_k = flag_value(&args[3..], "--top-k")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(4);
                let res = tree.search(query, top_k, budget);
                println!("{}", res.rendered);
            } else {
                println!("{}", tree.render_toc());
            }
        }
        "model2vec-quantize" => {
            if args.len() < 3 {
                eprintln!("Usage: agent-wiki model2vec-quantize <hf_model_dir> <out.m2v4>");
                process::exit(2);
            }
            let model = Model2VecModel::load_dir(std::path::Path::new(&args[1]))?;
            let out_path = std::path::Path::new(&args[2]);
            model.save_q4(out_path)?;
            println!(
                "Quantized `{}` (vocab={}, dim={}) -> {} ({:.2} MB Q4 vs {:.2} MB FP32, {:.2}x compression)",
                model.model_name(),
                model.vocab_size(),
                model.dim(),
                out_path.display(),
                model.weight_bytes() as f64 / (1024.0 * 1024.0),
                model.fp32_equivalent_bytes() as f64 / (1024.0 * 1024.0),
                model.compression_ratio()
            );
        }
        "model2vec-pack" => {
            if args.len() < 3 {
                eprintln!("Usage: agent-wiki model2vec-pack <model_dir_or_m2v4> <query> [budget]");
                process::exit(2);
            }
            let mpath = std::path::Path::new(&args[1]);
            let model = if mpath.is_dir() {
                Model2VecModel::load_dir(mpath)?
            } else {
                Model2VecModel::load_q4(mpath)?
            };
            let query = &args[2];
            let budget = args
                .get(3)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(800);
            let mut wiki = load_or_new(&db_path)?;
            let indexed = wiki.index_rabitq_4bit_with_embedder(&model);
            let req = QueryRequest::current(query, now_ts()).with_top_k(24);
            let res = wiki.search_with_embedder(&req, &model);
            let pkt = agent_wiki_rs::retrieval::pack_context_for_agent(
                &wiki.store,
                &wiki.engine.lexical,
                &res,
                agent_wiki_rs::retrieval::PackerConfig::with_budget(budget),
                None,
            );
            println!(
                "# AgentWiki 4-Bit Model2Vec + RaBitQ Packet (`{}`, {indexed} 4-bit vectors, {}/{}t)\n{}",
                model.model_name(),
                pkt.total_tokens,
                pkt.token_budget,
                pkt.rendered
            );
        }
        "generate-eval" => {
            let count = flag_value(&args[1..], "--count")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(16)
                .clamp(1, 128);
            let top_k = flag_value(&args[1..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(1, 20);
            let out_file = flag_value(&args[1..], "--out");
            let wiki = load_or_new(&db_path)?;
            let testset = wiki.generate_eval_testset(
                now_ts(),
                TestsetGenConfig {
                    max_cases: count,
                    top_k,
                    ..TestsetGenConfig::default()
                },
            );
            if let Some(out_path) = out_file {
                fs::write(out_path, testset.to_json_string(top_k))?;
                println!(
                    "Wrote {} synthetic eval cases to {} (SingleHop={}, MultiHop={}, Abstract={}, Abstain={}, OverlapBridges={})",
                    testset.cases.len(),
                    out_path,
                    testset.single_hop_count,
                    testset.multi_hop_specific_count,
                    testset.multi_hop_abstract_count,
                    testset.counterfactual_count,
                    testset.overlap_bridges_discovered
                );
            } else {
                println!("{}", testset.to_markdown());
            }
        }
        "critic" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki critic <text_or_file> [--cited n1,n2,...]");
                process::exit(2);
            }
            let raw_arg = &args[1];
            let text = if PathBuf::from(raw_arg).is_file() {
                fs::read_to_string(raw_arg)?
            } else {
                raw_arg.clone()
            };
            let cited: Vec<NodeId> = flag_value(&args[2..], "--cited").map_or_default(|raw| {
                raw.split(',')
                    .filter_map(|tok| {
                        let clean = tok.trim().trim_start_matches('N').trim_start_matches("n_");
                        clean.parse::<u64>().ok().map(NodeId)
                    })
                    .collect()
            });
            let mut wiki = load_with_local_model(&db_path)?;
            let now = now_ts();
            let effective_cited = if cited.is_empty() {
                wiki.search(&QueryRequest::current(&text, now).with_top_k(6))
                    .ranked
                    .into_iter()
                    .map(|s| s.node_id)
                    .collect()
            } else {
                cited
            };
            let rep = wiki.critic_verify(&text, &effective_cited);
            println!(
                "Faithfulness Critic: score={:.1}% ({}/{} claims grounded, {} contradicted, verdict={})",
                rep.score * 100.0,
                rep.supported_claims,
                rep.total_claims,
                rep.contradicted_claims.len(),
                rep.verdict
            );
            for d in &rep.details {
                let tag = if d.contradicted {
                    "CONTRADICTED"
                } else if d.supported {
                    "SUPPORTED"
                } else {
                    "UNSUPPORTED"
                };
                println!("  [{tag}] {} -- {}", d.claim, d.reason);
            }
        }
        "logic-query" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki logic-query <query> [--budget N] [--agent <id>] [--project <p>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let budget = flag_value(&args[2..], "--budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(900);
            let agent = flag_value(&args[2..], "--agent");
            let project = flag_value(&args[2..], "--project");
            let mut wiki = load_with_local_model(&db_path)?;
            let res = wiki.rograg_ask(query, None, agent, project, budget, now_ts());
            println!("{}", res.rendered);
        }
        "eval-ragas" => {
            let count = flag_value(&args[1..], "--count")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 64);
            let top_k = flag_value(&args[1..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(1, 20);
            let mut wiki = load_with_local_model(&db_path)?;
            let now = now_ts();
            let testset = wiki.generate_eval_testset(
                now,
                TestsetGenConfig {
                    max_cases: count,
                    top_k,
                    ..TestsetGenConfig::default()
                },
            );
            let mut cp_sum = 0.0_f64;
            let mut cr_sum = 0.0_f64;
            let mut faith_sum = 0.0_f64;
            let mut evaluated = 0_usize;
            let mut abstain_ok = 0_usize;
            let mut abstain_total = 0_usize;

            for case in &testset.cases {
                let mut req = QueryRequest::current(&case.query, now).with_top_k(top_k);
                if let Some(ref scope) = case.project_scope {
                    req = req.with_project_scope(scope);
                }
                let res = wiki.search_cached(&req);
                if case.expect_abstain {
                    abstain_total += 1;
                    if res.abstained {
                        abstain_ok += 1;
                    }
                    continue;
                }
                let retrieved_ids: Vec<NodeId> = res.ranked.iter().map(|s| s.node_id).collect();
                let retrieved_texts: Vec<String> = retrieved_ids
                    .iter()
                    .filter_map(|&id| {
                        wiki.store.node(id).map(|n| {
                            format!("{}. {} {}", n.title, n.content.digest, n.content.full)
                        })
                    })
                    .collect();
                let synth = retrieved_texts.first().cloned().unwrap_or_default();
                let ragas_in = RagasEvalInput {
                    response: synth,
                    reference_answer: Some(case.reference_answer.clone()),
                    retrieved_contexts: retrieved_texts,
                    retrieved_node_ids: retrieved_ids,
                    relevant_node_ids: case.expected_nodes.iter().copied().collect(),
                    ..RagasEvalInput::default()
                };
                let rep = wiki.evaluate_ragas(&ragas_in);
                cp_sum += rep.context_precision.unwrap_or(0.0);
                cr_sum += rep.context_recall.unwrap_or(0.0);
                faith_sum += rep.faithfulness.score;
                evaluated += 1;
            }
            let denom = evaluated.max(1) as f64;
            let cache_stats = wiki.cache_stats();
            println!(
                "# AgentWiki Ragas Live Evaluation ({evaluated} answerable + {abstain_total} abstain cases)"
            );
            println!(
                "- **Mean ContextPrecision (AP@{top_k}):** {:.1}%",
                (cp_sum / denom) * 100.0
            );
            println!("- **Mean ContextRecall:** {:.1}%", (cr_sum / denom) * 100.0);
            println!(
                "- **Mean Faithfulness:** {:.1}%",
                (faith_sum / denom) * 100.0
            );
            if abstain_total > 0 {
                println!(
                    "- **Counterfactual Abstention Calibration:** {abstain_ok}/{abstain_total} ({:.1}%)",
                    (abstain_ok as f64 / abstain_total as f64) * 100.0
                );
            }
            println!(
                "- **OverlapScoreBuilder Bridges Discovered:** {}",
                testset.overlap_bridges_discovered
            );
            println!(
                "- **SemanticQueryCache:** hits={} (semantic={}) / misses={}",
                cache_stats.hits, cache_stats.semantic_hits, cache_stats.misses
            );
        }
        "convert" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki convert <file> [--out <out.md>] [--ingest] [--tags a,b]"
                );
                process::exit(2);
            }
            let file_path = PathBuf::from(&args[1]);
            let out_path = flag_value(&args[2..], "--out");
            let do_ingest = args.iter().any(|a| a == "--ingest");
            let tags: Vec<String> = flag_value(&args[2..], "--tags").map_or_default(|s| {
                s.split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
                    .collect()
            });
            if do_ingest {
                let mut wiki = load_or_new(&db_path)?;
                let (doc, rep) = wiki.ingest_converted_document(&file_path, &tags, now_ts())?;
                wiki.save(&db_path)?;
                if let Some(op) = out_path {
                    fs::write(op, &doc.markdown)?;
                }
                println!(
                    "Converted `{}` (`{}`) -> ingested {} passages / {} entities into {}",
                    doc.title,
                    doc.format,
                    rep.passage_ids.len(),
                    rep.entity_ids.len(),
                    db_path.display()
                );
            } else {
                let doc = AgentWiki::convert_document(&file_path)?;
                if let Some(op) = out_path {
                    fs::write(op, &doc.markdown)?;
                    println!(
                        "Converted `{}` (`{}`) -> {} ({} bytes)",
                        doc.title,
                        doc.format,
                        op,
                        doc.markdown.len()
                    );
                } else {
                    println!("{}", doc.markdown);
                }
            }
        }
        "leann-build" => {
            let out_path = flag_value(&args[1..], "--out")
                .map_or_else(|| db_path.with_extension("leann"), PathBuf::from);
            let mut wiki = load_with_local_model(&db_path)?;
            let st = wiki.build_leann_index(LeannConfig::default());
            wiki.save_leann_index(&out_path)?;
            println!(
                "Built LEANN CSR index -> {} (nodes={}, dim={}, edges={}->{}, hubs={}, size={} B vs FP32 HNSW {} B, reduction={:.1}%)",
                out_path.display(),
                st.node_count,
                st.dim,
                st.edges_before_prune,
                st.edges_after_prune,
                st.hub_nodes_preserved,
                st.leann_bytes,
                st.fp32_hnsw_equivalent_bytes,
                st.storage_reduction_ratio * 100.0
            );
        }
        "leann-search" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki leann-search <query> [top_k] [--filter <expr>]");
                process::exit(2);
            }
            let query = &args[1];
            let top_k = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            let filter = flag_value(&args[2..], "--filter")
                .map(MetadataFilter::parse_expr)
                .transpose()?;
            let mut wiki = load_with_local_model(&db_path)?;
            let leann_path = db_path.with_extension("leann");
            if leann_path.exists() {
                let _ = wiki.load_leann_index(&leann_path);
            }
            let (hits, sstats) =
                wiki.search_leann(query, top_k, LeannSearchConfig::default(), filter.as_ref());
            let st = wiki.engine.leann_index.storage_stats();
            println!(
                "LEANN Two-Level Search '{}' (storage_reduction={:.1}%, aq_visited={}, eq_recomputed={}/{} [{:.1}%]):",
                query,
                st.storage_reduction_ratio * 100.0,
                sstats.aq_visited,
                sstats.eq_recomputed,
                sstats.total_nodes,
                sstats.recompute_fraction * 100.0
            );
            for (nid, score) in hits {
                if let Some(node) = wiki.store.node(nid) {
                    println!(
                        "  {} [{}] cos={:.3} — {}",
                        nid,
                        node.kind.as_str(),
                        score,
                        node.title
                    );
                }
            }
        }
        "merkle-diff" => {
            let dir = args.get(1).map_or(".", String::as_str);
            let wiki = load_or_new(&db_path)?;
            let prev_leaves: std::collections::BTreeMap<String, MerkleFileLeaf> = wiki
                .sync_manifest
                .entries
                .iter()
                .map(|(rel, &(hash, _))| {
                    (
                        rel.clone(),
                        MerkleFileLeaf {
                            rel_path: rel.clone(),
                            len: 0,
                            modified_secs: 0,
                            modified_nanos: 0,
                            content_hash: hash,
                        },
                    )
                })
                .collect();
            let prev = MerkleTree::from_leaves(prev_leaves, 0);
            let curr = AgentWiki::merkle_snapshot(dir, None)?;
            let diff = prev.diff(&curr);
            println!(
                "Merkle Tree `{dir}`: root={:016x} files={} dirs={} | root_unchanged={} unchanged_dirs_skipped={} | +{} ~{} -{}",
                curr.root_hash,
                curr.files.len(),
                curr.dirs.len(),
                diff.root_unchanged,
                diff.unchanged_dirs_skipped,
                diff.added.len(),
                diff.modified.len(),
                diff.deleted.len()
            );
        }
        "tq-build" => {
            let mut wiki = load_with_local_model(&db_path)?;
            let bits = flag_value(&args[1..], "--bits")
                .and_then(|s| s.parse::<u8>().ok())
                .and_then(TurboBitWidth::from_u8)
                .unwrap_or(TurboBitWidth::Bits4);
            let out_path = flag_value(&args[1..], "--out")
                .map_or_else(|| db_path.with_extension("tq"), PathBuf::from);
            let stats = wiki.build_turboquant_index(TurboQuantConfig {
                bit_width: bits,
                ..TurboQuantConfig::default()
            });
            let srep = wiki.sync_turboquant_index(&out_path)?;
            println!(
                "Built TurboQuant {}-bit+QJL index -> {} (vectors={}, dim={}, compressed={} B vs FP32 {} B, compression={:.2}x, file={} B)",
                stats.bits,
                out_path.display(),
                stats.active_vectors,
                stats.dim,
                stats.compressed_bytes,
                stats.fp32_baseline_bytes,
                stats.compression_ratio,
                srep.total_file_bytes
            );
        }
        "tq-search" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki tq-search <query> [top_k] [--bits 2|4] [--filter <expr>]"
                );
                process::exit(2);
            }
            let mut wiki = load_with_local_model(&db_path)?;
            let query = &args[1];
            let top_k = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            let bits = flag_value(&args[2..], "--bits")
                .and_then(|s| s.parse::<u8>().ok())
                .and_then(TurboBitWidth::from_u8)
                .unwrap_or(TurboBitWidth::Bits4);
            let flt = flag_value(&args[2..], "--filter")
                .map(MetadataFilter::parse_expr)
                .transpose()?;
            let tq_path = db_path.with_extension("tq");
            if tq_path.exists() && bits == TurboBitWidth::Bits4 {
                let _ = wiki.load_turboquant_index(&tq_path);
            }
            if wiki.engine.turboquant_index.is_empty()
                || wiki.engine.turboquant_index.stats().bits != bits.bits()
            {
                let _ = wiki.build_turboquant_index(TurboQuantConfig {
                    bit_width: bits,
                    ..TurboQuantConfig::default()
                });
            }
            let st = wiki.engine.turboquant_index.stats();
            let hits = wiki.search_turboquant(query, top_k, flt.as_ref());
            println!(
                "TurboQuant {}-bit+QJL Byte-LUT Search '{query}' (compression={:.2}x, vectors={}):",
                st.bits, st.compression_ratio, st.active_vectors
            );
            for (nid, score) in hits {
                if let Some(n) = wiki.store.node(nid) {
                    println!("  {nid} [{}] cos={score:.3} — {}", n.kind.as_str(), n.title);
                }
            }
        }
        "spof" => {
            let wiki = load_or_new(&db_path)?;
            let spof = wiki.spof(&[]);
            let dom = wiki.dominators(&[], &[]);
            let cond = wiki.condensation(&[]);
            println!("{}\n{}\n{}", spof.rendered, dom.rendered, cond.rendered);
        }
        "why-connected" => {
            if args.len() < 3 {
                eprintln!("Usage: agent-wiki why-connected <from_id> <to_id> [--directed]");
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let parse_id = |raw: &str| -> NodeId {
                NodeId(
                    raw.strip_prefix('n')
                        .unwrap_or(raw)
                        .parse::<u64>()
                        .unwrap_or(0),
                )
            };
            let s = parse_id(&args[1]);
            let t = parse_id(&args[2]);
            let directed = args.iter().any(|a| a == "--directed");
            let exp = wiki.why_connected(s, t, directed, &[]);
            println!("{}", exp.rendered);
        }
        "motif" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki motif <dsl> [--limit N]");
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let limit = flag_value(&args[2..], "--limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20);
            let rep = wiki.find_motif(&args[1], limit)?;
            println!("{}", rep.rendered);
        }
        "ast-grep" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki ast-grep <pattern> [dir] [--inside <kind>] [--ext <ext>] [--rules <rules.yaml>] [--limit N]"
                );
                process::exit(2);
            }
            let limit = flag_value(&args[1..], "--limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(50);
            if let Some(rules_file) = flag_value(&args[1..], "--rules") {
                let dir = args
                    .get(1)
                    .filter(|s| !s.starts_with("--"))
                    .map_or(".", String::as_str);
                let yaml = fs::read_to_string(rules_file)?;
                let rules = parse_ast_rules_yaml(&yaml)?;
                let hits = scan_directory_ast_rules(dir, &rules, limit)?;
                println!("{}", render_ast_matches_markdown(&hits));
            } else {
                let pat = &args[1];
                let dir = args
                    .get(2)
                    .filter(|s| !s.starts_with("--"))
                    .map_or(".", String::as_str);
                let inside = flag_value(&args[2..], "--inside").and_then(CstKind::parse_str);
                let ext = flag_value(&args[2..], "--ext");
                let hits = AgentWiki::ast_grep_dir(dir, pat, inside, ext, limit)?;
                println!("{}", render_ast_matches_markdown(&hits));
            }
        }
        "goto-def" => {
            if args.len() < 3 {
                eprintln!("Usage: agent-wiki goto-def <file> <symbol> [dir]");
                process::exit(2);
            }
            let dir = args.get(3).map_or(".", String::as_str);
            let sg = AgentWiki::build_stack_graph(dir)?;
            let defs = sg.goto_definition(&args[1], &args[2]);
            println!(
                "{}",
                StackGraphIndex::render_goto_markdown(&args[1], &args[2], &defs)
            );
        }
        "find-refs" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki find-refs <symbol> [dir]");
                process::exit(2);
            }
            let dir = args.get(2).map_or(".", String::as_str);
            let sg = AgentWiki::build_stack_graph(dir)?;
            let refs = sg.find_references(&args[1]);
            println!("{}", StackGraphIndex::render_refs_markdown(&args[1], &refs));
        }
        "certify" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki certify <node_id> --id <logical_id> [--reviewer <name>] [--key <secret>]"
                );
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let nid = NodeId(
                args[1]
                    .strip_prefix('n')
                    .or_else(|| args[1].strip_prefix('N'))
                    .unwrap_or(&args[1])
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let logical_id = flag_value(&args[2..], "--id").unwrap_or("skill.default");
            let reviewer = flag_value(&args[2..], "--reviewer");
            let key = flag_value(&args[2..], "--key").unwrap_or("agent-wiki-default-signing-key");
            let keypair = Ed25519Keypair::from_passphrase(key.as_bytes());
            let policy = GraphShapePolicy {
                require_human_signoff: reviewer.is_some(),
                min_grounding_edges: 0,
                ..GraphShapePolicy::default()
            };
            let env =
                wiki.certify_skill_ed25519(nid, logical_id, &policy, &keypair, reviewer, now_ts())?;
            if let Some(node) = wiki.store.node_mut(nid) {
                node.extra_frontmatter
                    .insert("signet_logical_id".to_string(), env.logical_id.clone());
                node.extra_frontmatter
                    .insert("signet_state".to_string(), env.state.as_str().to_string());
                node.extra_frontmatter
                    .insert("signet_sha256".to_string(), env.content_sha256.clone());
                node.extra_frontmatter
                    .insert("signet_root".to_string(), env.checkpoint_root_hex.clone());
            }
            let _ = wiki.compact_wal(&db_path)?;
            println!(
                "Signet {} {}@v{} (node={}):",
                env.state.as_str(),
                env.logical_id,
                env.version,
                env.node_id
            );
            println!("  content_sha256: {}", env.content_sha256);
            println!("  ed25519_pubkey: {}", keypair.public_key_hex());
            if let Some(ref sig) = env.ed25519_signature_hex {
                println!("  ed25519_sig:    {sig}");
            }
            println!("  merkle_leaf:    #{}", env.transparency_leaf_index);
            println!("  merkle_root:    {}", env.checkpoint_root_hex);
            println!("  prov_entity:    {}", env.prov_bundle.entity_uri);
        }
        "verify-cert" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki verify-cert <logical_id> [--pubkey <hex>] [--key <secret>]"
                );
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let logical_id = &args[1];
            let Some(env) = wiki.store.governance().latest_publication(logical_id) else {
                eprintln!("No persisted Signet publication found for `{logical_id}`");
                process::exit(1);
            };
            let pubkey = flag_value(&args[2..], "--pubkey");
            let rep = if env.ed25519_signature_hex.is_some() {
                wiki.verify_publication_ed25519(env, pubkey)
            } else {
                let key =
                    flag_value(&args[2..], "--key").unwrap_or("agent-wiki-default-signing-key");
                wiki.verify_publication(env, key.as_bytes())
            };
            println!("{}", rep.summary);
            println!("  prov_entity:    {}", env.prov_bundle.entity_uri);
            println!("  merkle_leaf:    #{}", env.transparency_leaf_index);
            if let Some(ref pk) = env.ed25519_public_key_hex {
                println!("  ed25519_pubkey: {pk}");
            }
            if !rep.valid {
                process::exit(1);
            }
        }
        "revoke" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki revoke <node_id> --id <logical_id> --reason <msg> [--revoker <name>] [--key <secret>]"
                );
                process::exit(2);
            }
            let mut wiki = load_or_new(&db_path)?;
            let nid = NodeId(
                args[1]
                    .strip_prefix('n')
                    .or_else(|| args[1].strip_prefix('N'))
                    .unwrap_or(&args[1])
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let logical_id = flag_value(&args[2..], "--id")
                .map(ToString::to_string)
                .or_else(|| {
                    wiki.store
                        .node(nid)
                        .and_then(|n| n.extra_frontmatter.get("signet_logical_id").cloned())
                })
                .unwrap_or_else(|| format!("skill.{nid}"));
            let reason = flag_value(&args[2..], "--reason").unwrap_or("operator revocation");
            let revoker = flag_value(&args[2..], "--revoker").unwrap_or("cli-operator");
            let key = flag_value(&args[2..], "--key").unwrap_or("agent-wiki-default-signing-key");
            let leaf =
                wiki.revoke_skill(&logical_id, None, reason, revoker, key.as_bytes(), now_ts())?;
            if let Some(node) = wiki.store.node_mut(nid) {
                node.status = agent_wiki_rs::model::NodeStatus::Archived;
                if !node.tags.iter().any(|t| t == "revoked") {
                    node.tags.push("revoked".to_string());
                }
                node.extra_frontmatter
                    .insert("signet_state".to_string(), "revoked".to_string());
                node.extra_frontmatter
                    .insert("revoked_reason".to_string(), reason.to_string());
            }
            let _ = wiki.compact_wal(&db_path)?;
            println!(
                "Revoked `{logical_id}` (node={nid}, archived=true, leaf=#{leaf}, root={})",
                hash_to_hex(&wiki.store.governance().transparency_log.root_hash())
            );
        }
        "audit-log" => {
            let wiki = load_or_new(&db_path)?;
            let ledger = wiki.store.evolution_ledger();
            let ledger_ok = ledger.verify_chain();
            let tlog = &wiki.store.governance().transparency_log;
            let signed_count = wiki.store.governance().publications.len();
            let revoked_count = wiki.store.governance().revoked_versions.len();
            println!("AgentWiki Cryptographic Audit & Transparency Log");
            println!(
                "  EvolutionLedger:  {} records (chain_integrity={})",
                ledger.records().len(),
                if ledger_ok { "PASS" } else { "FAIL" }
            );
            println!(
                "  RFC6962 Log:      {} leaves, {} checkpoints (integrity={})",
                tlog.len(),
                tlog.checkpoints.len(),
                if tlog.verify_all_integrity() {
                    "PASS"
                } else {
                    "FAIL"
                }
            );
            println!("  Signet Catalog:   {signed_count} logical IDs, {revoked_count} revocations");
            println!("  Current Root:     {}", hash_to_hex(&tlog.root_hash()));
        }
        "distill" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki distill (<session.json> | --episode <id> | --jsonl <file>) [--title <t>] [--student-cmd <cmd>] [--trials N] [--rounds N] [--out <SKILL.md>] [--accept]"
                );
                process::exit(2);
            }
            let title_override = flag_value(&args[1..], "--title");
            let session = if let Some(ep_raw) = flag_value(&args[1..], "--episode") {
                let wiki = load_or_new(&db_path)?;
                let ep_id = EpisodeId(ep_raw.parse::<u64>().unwrap_or(0));
                extract_reference_from_episode(&wiki.store, ep_id, title_override)?
            } else if let Some(jsonl_path) = flag_value(&args[1..], "--jsonl") {
                let raw = fs::read_to_string(jsonl_path)?;
                extract_reference_from_jsonl(&raw, title_override)?
            } else {
                let raw = fs::read_to_string(&args[1])?;
                let val = JsonValue::parse(&raw)?;
                let skill_title = title_override
                    .map(ToString::to_string)
                    .or_else(|| {
                        val.field("skill_title")
                            .and_then(JsonValue::as_str)
                            .map(ToString::to_string)
                    })
                    .unwrap_or_else(|| "Distilled Skill".to_string());
                let task_prompt = val
                    .field("task_prompt")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let reference_output = val
                    .field("reference_output")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let steps: Vec<TraceStep> = val
                    .field("steps")
                    .and_then(JsonValue::as_array)
                    .map_or_default(|arr| {
                        arr.iter()
                            .map(|item| TraceStep {
                                tool: item
                                    .field("tool")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("shell")
                                    .to_string(),
                                action: item
                                    .field("action")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                target_path: item
                                    .field("target_path")
                                    .and_then(JsonValue::as_str)
                                    .map(ToString::to_string),
                                succeeded: item
                                    .field("succeeded")
                                    .and_then(JsonValue::as_bool)
                                    .unwrap_or(true),
                                output_excerpt: item
                                    .field("output_excerpt")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                            })
                            .collect()
                    });
                let checks: Vec<VerificationCheck> = val
                    .field("checks")
                    .and_then(JsonValue::as_array)
                    .map_or_default(|arr| {
                        arr.iter()
                            .filter_map(|item| {
                                let name = item
                                    .field("name")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("check")
                                    .to_string();
                                let kind = item
                                    .field("kind")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("output_contains");
                                let needle = item
                                    .field("needle")
                                    .and_then(JsonValue::as_str)?
                                    .to_string();
                                let ck = match kind {
                                    "output_not_contains" => CheckKind::OutputNotContains(needle),
                                    "required_step" => CheckKind::RequiredStep(needle),
                                    "required_file" => CheckKind::RequiredFile(needle),
                                    _ => CheckKind::OutputContains(needle),
                                };
                                Some(VerificationCheck { name, kind: ck })
                            })
                            .collect()
                    });
                let tags: Vec<String> = val
                    .field("tags")
                    .and_then(JsonValue::as_array)
                    .map_or_default(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    });
                ReferenceSession {
                    skill_title,
                    task_prompt,
                    steps,
                    reference_output,
                    candidate_checks: checks,
                    tags,
                }
            };

            if let Some(student_cmd) = flag_value(&args[1..], "--student-cmd") {
                let trials = flag_value(&args[1..], "--trials")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(3)
                    .clamp(1, 20);
                let rounds = flag_value(&args[1..], "--rounds")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(5)
                    .clamp(1, 15);
                let dcfg = DistillConfig {
                    max_rounds: rounds,
                    trials_per_round: trials,
                    min_passes_required: trials,
                    ..DistillConfig::default()
                };
                let scfg = SubprocessDistillConfig {
                    student_cmd: student_cmd.to_string(),
                    work_root: None,
                };
                let rep = run_subprocess_distillation_loop(&session, &dcfg, &scfg)?;
                if let Some(out_path) = flag_value(&args[1..], "--out") {
                    fs::write(out_path, &rep.skill_markdown)?;
                }
                if args.iter().any(|a| a == "--accept") && rep.ready_for_accept {
                    let mut wiki = load_or_new(&db_path)?;
                    let nid = accept_distilled_skill(&mut wiki.store, &session, &rep, now_ts())?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!("Accepted k-of-n verified skill into store as {nid}");
                }
                println!("{}\n{}", rep.rendered, rep.skill_markdown);
                if !rep.ready_for_accept {
                    process::exit(1);
                }
            } else {
                let (valid_checks, discarded) = filter_self_validating_checks(&session);
                let drafted = draft_skill_from_reference(&session, &valid_checks);
                let leak = check_answer_leakage(&drafted, &session.reference_output, 0.25);
                if let Some(out_path) = flag_value(&args[1..], "--out") {
                    fs::write(out_path, &drafted)?;
                }
                if args.iter().any(|a| a == "--accept") && !leak.leaked {
                    let mut wiki = load_or_new(&db_path)?;
                    let mut draft =
                        NodeDraft::new(NodeKind::Skill, &session.skill_title, &drafted, now_ts())
                            .with_trust(SourceTrust::VerifiedTest, 0.90)
                            .with_tags(session.tags.clone());
                    draft.tags.push("distilled".to_string());
                    let res = wiki.retain(draft)?;
                    let _ = wiki.compact_wal(&db_path)?;
                    println!("Accepted distilled skill into store as {}", res.node_id);
                }
                println!(
                    "Distilled `{}` (valid_checks={}, discarded={:?}, answer_leaked={}, overlap={:.2}):\n\n{drafted}",
                    session.skill_title,
                    valid_checks.len(),
                    discarded,
                    leak.leaked,
                    leak.overlap_ratio
                );
            }
        }
        "get" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki get <node_id...> [--agent <id>] [--project <p>]");
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let agent = flag_value(&args[1..], "--agent");
            let project = flag_value(&args[1..], "--project");
            let mut ids = Vec::new();
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--agent" || args[i] == "--project" {
                    i += 2;
                    continue;
                }
                for tok in args[i].split(',') {
                    let s = tok.trim();
                    if let Ok(num) = s
                        .strip_prefix('n')
                        .or_else(|| s.strip_prefix('N'))
                        .unwrap_or(s)
                        .parse::<u64>()
                    {
                        ids.push(NodeId(num));
                    }
                }
                i += 1;
            }
            let rep = wiki.get_nodes(&ids, agent, project, now_ts());
            println!("{}", rep.rendered);
        }
        "redact" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki redact <file_or_text>");
                process::exit(2);
            }
            let input = if std::path::Path::new(&args[1]).is_file() {
                fs::read_to_string(&args[1])?
            } else {
                args[1..].join(" ")
            };
            let res = AgentWiki::sanitize_text(&input, &PrivacyConfig::default());
            println!(
                "Redacted {} private block(s), {} secret(s) (categories={:?}):\n{}",
                res.private_blocks_stripped,
                res.secrets_redacted,
                res.redacted_categories,
                res.cleaned
            );
        }
        "timeline" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki timeline <node_id> [--before N] [--after N] [--agent <id>] [--project <p>]"
                );
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let nid = NodeId(
                args[1]
                    .strip_prefix('n')
                    .or_else(|| args[1].strip_prefix('N'))
                    .unwrap_or(&args[1])
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let before = flag_value(&args[2..], "--before")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let after = flag_value(&args[2..], "--after")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let agent = flag_value(&args[2..], "--agent");
            let project = flag_value(&args[2..], "--project");
            let tl = wiki.timeline(nid, before, after, agent, project, now_ts());
            println!("{}", tl.rendered);
        }
        "branch" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "list" => {
                    for b in wiki.list_branches() {
                        let mark = if b.is_active { "*" } else { " " };
                        println!(
                            "{mark} {:<24} parent={:<12} nodes={:<5} edges={:<5} — {}",
                            b.name,
                            b.parent.as_deref().unwrap_or("-"),
                            b.node_count,
                            b.edge_count,
                            b.description
                        );
                    }
                }
                "fork" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki branch fork <name> [--desc <text>]");
                        process::exit(2);
                    }
                    let desc = flag_value(&args[3..], "--desc").unwrap_or("speculative branch");
                    let info = wiki.fork_branch(&args[2], desc, now_ts())?;
                    wiki.save(&db_path)?;
                    println!(
                        "Forked branch `{}` from `{}` ({} nodes, {} edges)",
                        info.name,
                        info.parent.as_deref().unwrap_or("main"),
                        info.node_count,
                        info.edge_count
                    );
                }
                "checkout" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki branch checkout <name>");
                        process::exit(2);
                    }
                    let info = wiki.checkout_branch(&args[2], now_ts())?;
                    wiki.save(&db_path)?;
                    println!(
                        "Switched to branch `{}` ({} nodes, {} edges)",
                        info.name, info.node_count, info.edge_count
                    );
                }
                "diff" => {
                    if args.len() < 4 {
                        eprintln!("Usage: agent-wiki branch diff <base> <head>");
                        process::exit(2);
                    }
                    let rep = wiki.diff_branches(&args[2], &args[3])?;
                    println!("{}", rep.rendered);
                }
                "merge" => {
                    if args.len() < 3 {
                        eprintln!(
                            "Usage: agent-wiki branch merge <source> [--strategy agm_trust|strict_conflict|ours|theirs]"
                        );
                        process::exit(2);
                    }
                    let strat = MergeStrategy::parse_str(
                        flag_value(&args[3..], "--strategy").unwrap_or("agm_trust"),
                    );
                    let rep = wiki.merge_branch(&args[2], strat, now_ts())?;
                    wiki.save(&db_path)?;
                    println!("{}", rep.rendered);
                }
                "cherry-pick" => {
                    if args.len() < 4 {
                        eprintln!("Usage: agent-wiki branch cherry-pick <source> <node_id...>");
                        process::exit(2);
                    }
                    let ids: Vec<NodeId> = args[3..]
                        .iter()
                        .flat_map(|s| s.split(','))
                        .filter_map(|tok| {
                            tok.trim()
                                .strip_prefix('n')
                                .or_else(|| tok.trim().strip_prefix('N'))
                                .unwrap_or(tok.trim())
                                .parse::<u64>()
                                .ok()
                                .map(NodeId)
                        })
                        .collect();
                    let rep = wiki.cherry_pick(&args[2], &ids, now_ts())?;
                    wiki.save(&db_path)?;
                    println!("{}", rep.rendered);
                }
                "delete" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki branch delete <name>");
                        process::exit(2);
                    }
                    wiki.delete_branch(&args[2])?;
                    wiki.save(&db_path)?;
                    println!("Deleted branch `{}`", args[2]);
                }
                other => {
                    eprintln!("Unknown branch subcommand: {other}");
                    process::exit(2);
                }
            }
        }
        "history" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki history <node_id>");
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let nid = NodeId(
                args[1]
                    .strip_prefix('n')
                    .or_else(|| args[1].strip_prefix('N'))
                    .unwrap_or(&args[1])
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            println!("{}", wiki.memory_history(nid).rendered);
        }
        "upsert" => {
            if args.len() < 4 {
                eprintln!(
                    "Usage: agent-wiki upsert <kind> <title> <body> [--target <id>] [--delete] [--immutable] [--category <c>] [--subject <s> --predicate <p> --value <v>]"
                );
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
            let mut draft = NodeDraft::new(kind, &args[2], &args[3], now)
                .with_trust(SourceTrust::HumanSpec, 0.90)
                .with_immutable(args.iter().any(|a| a == "--immutable"));
            if let Some(cc) = flag_value(&args[4..], "--category") {
                draft = draft.with_custom_category(cc);
            }
            if let (Some(sub), Some(pred), Some(val)) = (
                flag_value(&args[4..], "--subject"),
                flag_value(&args[4..], "--predicate"),
                flag_value(&args[4..], "--value"),
            ) {
                let scope = flag_value(&args[4..], "--scope").unwrap_or("global");
                draft = draft.with_claim(ClaimKey::new(sub, pred, scope, val));
            }
            let target = flag_value(&args[4..], "--target").and_then(|s| {
                s.strip_prefix('n')
                    .or_else(|| s.strip_prefix('N'))
                    .unwrap_or(s)
                    .parse::<u64>()
                    .ok()
                    .map(NodeId)
            });
            let delete = args.iter().any(|a| a == "--delete");
            let out = wiki.mem_upsert(draft, target, delete, now)?;
            wiki.save(&db_path)?;
            println!(
                "Upsert {} -> {} ({})",
                out.node_id,
                out.action.as_str(),
                out.reason
            );
        }
        "co-access" => {
            let sub = args.get(1).map_or("stats", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            if sub == "promote" {
                let mut cfg = CoAccessConfig::default();
                if let Some(m) =
                    flag_value(&args[2..], "--min-count").and_then(|s| s.parse::<u32>().ok())
                {
                    cfg.min_co_access = m;
                }
                if let Some(p) =
                    flag_value(&args[2..], "--min-pmi").and_then(|s| s.parse::<f64>().ok())
                {
                    cfg.min_pmi = p;
                }
                let rep = wiki.promote_co_access(&cfg, now_ts());
                wiki.save(&db_path)?;
                print!("{}", rep.rendered);
            } else {
                let ca = wiki.store.co_access();
                println!(
                    "Co-Access Tracker: events={}, tracked_nodes={}, tracked_pairs={}",
                    ca.total_events,
                    ca.node_hits.len(),
                    ca.pair_hits.len()
                );
            }
        }
        "consolidate" => {
            let mut wiki = load_or_new(&db_path)?;
            if let Some(raw_id) = flag_value(&args[1..], "--enqueue") {
                let nid = NodeId(
                    raw_id
                        .strip_prefix('n')
                        .or_else(|| raw_id.strip_prefix('N'))
                        .unwrap_or(raw_id)
                        .parse::<u64>()
                        .unwrap_or(0),
                );
                let added = wiki.enqueue_consolidation(nid, 0.84, now_ts());
                println!("Queued {added} candidate(s) for `{nid}`");
            }
            let rep = wiki.drain_consolidation(now_ts());
            wiki.save(&db_path)?;
            print!("{}", rep.rendered);
        }
        "category" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            if sub == "add" {
                if args.len() < 4 {
                    eprintln!(
                        "Usage: agent-wiki category add <name> <kw1,kw2,...> [--desc <text>]"
                    );
                    process::exit(2);
                }
                let kws: Vec<String> = args[3]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let desc = flag_value(&args[4..], "--desc").unwrap_or("custom domain category");
                wiki.register_custom_category(&args[2], desc, kws);
                wiki.save(&db_path)?;
                println!("Registered custom category `{}`", args[2]);
            } else if wiki.store.custom_categories().is_empty() {
                println!("No custom categories registered.");
            } else {
                for spec in wiki.store.custom_categories().categories.values() {
                    println!(
                        "  {:<24} keywords={:?} — {}",
                        spec.name, spec.keywords, spec.description
                    );
                }
            }
        }
        "export-schema" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki export-schema <schema.json> [--agent <id>]");
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let raw = fs::read_to_string(&args[1])?;
            let val = JsonValue::parse(&raw)?;
            let schema = StructuredExportSchema::from_json(&val)?;
            let agent = flag_value(&args[2..], "--agent");
            let out = wiki.export_structured(&schema, agent, now_ts());
            println!("{}", out.to_json_string());
        }
        "events" => {
            let limit = flag_value(&args[1..], "--limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20);
            if let Some(sink) = flag_value(&args[1..], "--sink")
                && std::path::Path::new(sink).exists()
            {
                let raw = fs::read_to_string(sink)?;
                let lines: Vec<&str> = raw.lines().collect();
                let start = lines.len().saturating_sub(limit);
                for line in &lines[start..] {
                    println!("{line}");
                }
            } else {
                let wiki = load_or_new(&db_path)?;
                println!(
                    "EventBus: total_emitted={}, recent={}",
                    wiki.events.total_emitted(),
                    wiki.events.recent(limit).len()
                );
            }
        }
        "chart" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki chart <question> --files f1,f2 [--details <text>] [--symbols s1,s2] [--dir <root>]"
                );
                process::exit(2);
            }
            let workspace = flag_value(&args[2..], "--dir").unwrap_or(".");
            let files: Vec<String> = flag_value(&args[2..], "--files")
                .unwrap_or("")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let details = flag_value(&args[2..], "--details").unwrap_or("");
            let symbols: Vec<String> = flag_value(&args[2..], "--symbols")
                .unwrap_or("")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let tags: Vec<String> = flag_value(&args[2..], "--tags")
                .unwrap_or("")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut wiki = load_or_new(&db_path)?;
            let ch = wiki.chart_discovery(
                workspace,
                &args[1],
                &files,
                details,
                &symbols,
                tags,
                now_ts(),
            )?;
            wiki.save(&db_path)?;
            println!(
                "Charted `{}` ({} hash-pinned backing file(s), {} linked node(s))",
                ch.id,
                ch.backing_files.len(),
                ch.linked_nodes.len()
            );
        }
        "chart-ask" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki chart-ask <query> [--dir <root>] [--top-k N] [--symbol-intact] [--jsonl]"
                );
                process::exit(2);
            }
            let workspace = flag_value(&args[2..], "--dir").unwrap_or(".");
            let top_k = flag_value(&args[2..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let allow_sym = args.iter().any(|a| a == "--symbol-intact");
            let as_jsonl = args.iter().any(|a| a == "--jsonl");
            let mut wiki = load_or_new(&db_path)?;
            let res = wiki.ask_charts(workspace, &args[1], top_k, allow_sym);
            if !res.hits.is_empty() {
                let _ = wiki.save(&db_path);
            }
            if as_jsonl {
                print!("{}", res.jsonl);
            } else {
                print!("{}", res.rendered);
            }
            if res.hits.is_empty() {
                process::exit(1);
            }
        }
        "chart-prune" => {
            let workspace = flag_value(&args[1..], "--dir").unwrap_or(".");
            let allow_sym = args.iter().any(|a| a == "--symbol-intact");
            let mut wiki = load_or_new(&db_path)?;
            let pruned = wiki.prune_stale_charts(workspace, allow_sym);
            wiki.save(&db_path)?;
            println!(
                "Pruned {pruned} stale chart(s); {} fresh chart(s) remaining.",
                wiki.store.charts().len()
            );
        }
        "align-request" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki align-request <request.json> [--live-tail N]");
                process::exit(2);
            }
            let raw = fs::read_to_string(&args[1])?;
            let val = JsonValue::parse(&raw)?;
            let tail = flag_value(&args[2..], "--live-tail")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.align_llm_request(
                &val,
                &AlignContextConfig {
                    live_zone_tail_messages: tail,
                    ..AlignContextConfig::default()
                },
            );
            println!(
                "Aligned LLM Request: raw={}t -> aligned={}t (saved={}t, tools_sorted={}, volatile_stabilized={}, prefix_untouched={}, live_compressed={})",
                rep.raw_tokens,
                rep.aligned_tokens,
                rep.tokens_saved,
                rep.tools_sorted,
                rep.volatile_tokens_stabilized,
                rep.prefix_messages_untouched,
                rep.live_zone_messages_compressed
            );
        }
        "proxy" => {
            let port = flag_value(&args[1..], "--port").unwrap_or("8787");
            let upstream = flag_value(&args[1..], "--upstream").unwrap_or("http://127.0.0.1:11434");
            let inject_memory = args.iter().any(|a| a == "--inject-memory");
            let capture_turns = args.iter().any(|a| a == "--capture-turns");
            let bind_addr = format!("127.0.0.1:{port}");
            let mut wiki = load_with_local_model(&db_path)?;
            let proxy_cfg = ProxyConfig {
                bind_addr: bind_addr.clone(),
                upstream_base_url: upstream.to_string(),
                ..ProxyConfig::default()
            };
            if inject_memory {
                let router_cfg = MemoryRouterConfig {
                    inject_memory: true,
                    project_scope: flag_value(&args[1..], "--project").map(ToString::to_string),
                    agent_id: flag_value(&args[1..], "--agent").map(ToString::to_string),
                    memory_token_budget: flag_value(&args[1..], "--memory-budget")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(600),
                    capture_turns,
                    score_threshold: flag_value(&args[1..], "--min-score")
                        .and_then(|s| s.parse::<f64>().ok()),
                    ..MemoryRouterConfig::default()
                };
                println!(
                    "Starting AgentWiki transparent Memory Router proxy on http://{bind_addr} -> {upstream} (inject_memory=true, capture_turns={capture_turns}, budget={})",
                    router_cfg.memory_token_budget
                );
                serve_memory_router_proxy(&proxy_cfg, &router_cfg, &mut wiki, now_ts)?;
            } else {
                println!(
                    "Starting AgentWiki transparent headroom context proxy on http://{bind_addr} -> {upstream}"
                );
                serve_context_proxy(&proxy_cfg, &mut wiki.ccr)?;
            }
        }
        "okf-attest" => {
            let sub = args.get(1).map_or("audit", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            if sub == "attest" {
                if args.len() < 4 {
                    eprintln!(
                        "Usage: agent-wiki okf-attest attest <node_id> <actual_output> [--attester <id>] [--key <secret>]"
                    );
                    process::exit(2);
                }
                let nid = NodeId(
                    args[2]
                        .strip_prefix('n')
                        .or_else(|| args[2].strip_prefix('N'))
                        .unwrap_or(&args[2])
                        .parse::<u64>()
                        .unwrap_or(0),
                );
                let attester =
                    flag_value(&args[4..], "--attester").unwrap_or("process:cli-verifier");
                let kp = flag_value(&args[4..], "--key")
                    .map(|k| Ed25519Keypair::from_passphrase(k.as_bytes()));
                let rec =
                    wiki.attest_okf_computation(nid, &args[3], attester, kp.as_ref(), now_ts())?;
                wiki.save(&db_path)?;
                println!(
                    "OKF Attested `{}`: matched={}, sha256={}, by={}",
                    rec.name, rec.matched_expected, rec.receipt_sha256, rec.attested_by
                );
            } else if sub == "downgrade" {
                if args.len() < 3 {
                    eprintln!("Usage: agent-wiki okf-attest downgrade <node_id> [--agent <id>]");
                    process::exit(2);
                }
                let nid = NodeId(
                    args[2]
                        .strip_prefix('n')
                        .or_else(|| args[2].strip_prefix('N'))
                        .unwrap_or(&args[2])
                        .parse::<u64>()
                        .unwrap_or(0),
                );
                let agent = flag_value(&args[3..], "--agent").unwrap_or("agent:cli");
                let tier = wiki.downgrade_okf_agent_edit(nid, agent, now_ts())?;
                wiki.save(&db_path)?;
                println!("OKF trust tier for `{nid}` downgraded -> {}", tier.as_str());
            } else {
                let entries = wiki.audit_okf_trust(now_ts());
                println!("OKF v0.3 Trust Audit ({} active concepts):", entries.len());
                for e in entries.iter().take(25) {
                    println!(
                        "  {} {:<24} stale={:<5} — {}",
                        e.node_id,
                        e.trust_tier.as_str(),
                        e.is_stale,
                        e.title
                    );
                }
            }
        }
        "lifecycle" => {
            let no_pin = args.iter().any(|a| a == "--no-pin");
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.run_lifecycle(
                LifecycleConfig {
                    pin_l3_core_block: !no_pin,
                    ..LifecycleConfig::default()
                },
                now_ts(),
            );
            wiki.save(&db_path)?;
            print!("{}", rep.rendered);
        }
        "mem-read" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki mem-read <file_or_text> [--title <t>] [--project <p>] [--tier working_l1|long_term_l2|activation_l3]"
                );
                process::exit(2);
            }
            let mut cfg = MemReadConfig::default();
            if let Some(p) = flag_value(&args[2..], "--project") {
                cfg.project_scope = Some(p.to_string());
            }
            if let Some(t) = flag_value(&args[2..], "--tier") {
                cfg.initial_tier = MemoryTier::parse_str(t);
            }
            let mut wiki = load_or_new(&db_path)?;
            let rep = if std::path::Path::new(&args[1]).is_file() {
                wiki.mem_read_file(&args[1], &cfg, now_ts())?
            } else {
                let title = flag_value(&args[2..], "--title").unwrap_or("MemReader Note");
                wiki.mem_read_text(title, &args[1], &cfg, now_ts())?
            };
            wiki.save(&db_path)?;
            print!("{}", rep.rendered);
        }
        "lineage" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki lineage <node_id_or_source_path>");
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let target = args[1].trim();
            if let Some(num) = target
                .strip_prefix('n')
                .or_else(|| target.strip_prefix('N'))
                .and_then(|s| s.parse::<u64>().ok())
            {
                let trace = wiki.inspect_node_lineage(NodeId(num));
                print!("{}", trace.rendered);
            } else {
                let imp = wiki.preview_source_impact(target);
                print!("{}", imp.rendered);
            }
        }
        "split" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki split <file> [--max-chars N] [--overlap N]");
                process::exit(2);
            }
            let path = std::path::Path::new(&args[1]);
            let raw = fs::read_to_string(path)?;
            let max_c = flag_value(&args[2..], "--max-chars")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1_200);
            let overlap = flag_value(&args[2..], "--overlap")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(120);
            let is_code = is_supported_code_file(path);
            let is_py = path.extension().and_then(|e| e.to_str()) == Some("py");
            let chunks = AgentWiki::split_recursively(
                &raw,
                is_code,
                &SplitRecursivelyConfig {
                    max_chunk_chars: max_c,
                    overlap_chars: overlap,
                    is_python: is_py,
                    ..SplitRecursivelyConfig::default()
                },
            );
            println!(
                "SplitRecursively `{}` (code={is_code}): {} chunk(s)",
                args[1],
                chunks.len()
            );
            for c in &chunks {
                println!(
                    "  [{}] L{}-L{} ({}..{}) kind={} memo=`{}` hash={:016x}",
                    c.chunk_index,
                    c.start_line,
                    c.end_line,
                    c.start_byte,
                    c.end_byte,
                    c.cst_kind,
                    c.memo_key,
                    c.content_hash
                );
            }
        }
        "nodeset" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "add" => {
                    if args.len() < 4 {
                        eprintln!("Usage: agent-wiki nodeset add <node_id> <set1,set2>");
                        process::exit(2);
                    }
                    let nid = NodeId(
                        args[2]
                            .strip_prefix('n')
                            .or_else(|| args[2].strip_prefix('N'))
                            .unwrap_or(&args[2])
                            .parse::<u64>()
                            .unwrap_or(0),
                    );
                    let sets: Vec<String> = args[3]
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    let linked = wiki.add_to_node_sets(nid, &sets, now_ts())?;
                    wiki.save(&db_path)?;
                    println!("Linked `{nid}` to {linked} new NodeSet(s)");
                }
                "members" => {
                    let name = args.get(2).map_or("coding_rules", String::as_str);
                    let members = wiki.nodes_in_set(name);
                    println!("NodeSet `{name}` ({} active member(s)):", members.len());
                    for nid in members {
                        let title = wiki
                            .store
                            .node(nid)
                            .map_or("<missing>", |n| n.title.as_str());
                        println!("  {nid} — {title}");
                    }
                }
                _ => {
                    let sets = wiki.list_node_sets();
                    println!("Materialized NodeSets ({}):", sets.len());
                    for s in sets {
                        println!(
                            "  {} ({}) — {} member(s)",
                            s.name, s.anchor_id, s.member_count
                        );
                    }
                }
            }
        }
        "datapoint" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki datapoint <type> <title> --fields k=v,k2=v2 [--index f1,f2] [--sets s1,s2]"
                );
                process::exit(2);
            }
            let mut dp = DataPointDraft::new(&args[1], &args[2]);
            if let Some(fraw) = flag_value(&args[3..], "--fields") {
                for pair in fraw.split(',') {
                    if let Some((k, v)) = pair.split_once('=') {
                        let kt = k.trim();
                        if !kt.is_empty() {
                            dp.fields.insert(kt.to_string(), v.trim().to_string());
                        }
                    }
                }
            }
            if let Some(iraw) = flag_value(&args[3..], "--index") {
                dp.index_fields = iraw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            if let Some(sraw) = flag_value(&args[3..], "--sets") {
                dp.node_sets = sraw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            let mut wiki = load_or_new(&db_path)?;
            let (out, linked) = wiki.retain_data_point(dp, now_ts())?;
            wiki.save(&db_path)?;
            println!(
                "Retained DataPoint `{}` (action={:?}, node_sets_linked={linked})",
                out.node_id, out.action
            );
        }
        "memify" => {
            let min_occ = flag_value(&args[1..], "--min-occ")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2);
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.memify(
                &MemifyConfig {
                    min_error_occurrences: min_occ,
                    ..MemifyConfig::default()
                },
                now_ts(),
            )?;
            wiki.save(&db_path)?;
            print!("{}", rep.rendered);
        }
        "memfs" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki memfs <push|pull|prompt> <dir> [--git] [--agent-edited]"
                );
                process::exit(2);
            }
            let sub = args[1].as_str();
            let dir = &args[2];
            let cfg = MemFsConfig {
                git_auto_commit: args.iter().any(|a| a == "--git"),
                agent_edited: args.iter().any(|a| a == "--agent-edited"),
                ..MemFsConfig::default()
            };
            match sub {
                "push" => {
                    let wiki = load_or_new(&db_path)?;
                    let rep = wiki.memfs_push(dir, &cfg)?;
                    print!("{}", rep.rendered);
                }
                "pull" => {
                    let mut wiki = load_or_new(&db_path)?;
                    let rep = wiki.memfs_pull(dir, &cfg, now_ts())?;
                    wiki.save(&db_path)?;
                    print!("{}", rep.rendered);
                }
                "prompt" => {
                    let prompt = AgentWiki::memfs_prompt(dir)?;
                    print!("{prompt}");
                }
                _ => {
                    eprintln!("Unknown memfs subcommand `{sub}` (expected push|pull|prompt)");
                    process::exit(2);
                }
            }
        }
        "af" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki af <export|inspect|import> <file.af> [--name <agent>]"
                );
                process::exit(2);
            }
            let sub = args[1].as_str();
            let path = &args[2];
            match sub {
                "export" => {
                    let wiki = load_or_new(&db_path)?;
                    let mut cfg = AgentFileConfig::default();
                    if let Some(name) = flag_value(&args[3..], "--name") {
                        cfg.agent_name = name.to_string();
                    }
                    let exp = wiki.write_agent_file(path, &cfg, now_ts())?;
                    println!(
                        "Exported Agent File `{path}` (agent={}, blocks={}, tools={}, nodes={}, redacted={}, sha256={})",
                        exp.agent_name,
                        exp.blocks_exported,
                        exp.tools_exported,
                        exp.nodes_exported,
                        exp.secrets_redacted,
                        exp.sha256
                    );
                }
                "inspect" => {
                    let raw = fs::read_to_string(path)?;
                    let insp = AgentWiki::inspect_agent_file(&raw)?;
                    print!("{}", insp.rendered);
                }
                "import" => {
                    let raw = fs::read_to_string(path)?;
                    let mut wiki = load_or_new(&db_path)?;
                    let rep = wiki.import_agent_file(&raw, now_ts())?;
                    wiki.save(&db_path)?;
                    print!("{}", rep.rendered);
                }
                _ => {
                    eprintln!("Unknown af subcommand `{sub}` (expected export|inspect|import)");
                    process::exit(2);
                }
            }
        }
        "lsp" => {
            let root = PathBuf::from(flag_value(&args[1..], "--root").unwrap_or("."));
            let wiki = load_or_new(&db_path)?;
            run_lsp_stdio(&wiki.store, &root)?;
        }
        "squash" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki squash <node_id> [--depth N] [--max-tokens N]");
                process::exit(2);
            }
            let raw = args[1]
                .strip_prefix('n')
                .or_else(|| args[1].strip_prefix('N'))
                .unwrap_or(&args[1]);
            let nid = NodeId(raw.parse::<u64>().unwrap_or(1));
            let depth = flag_value(&args[2..], "--depth")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2);
            let max_tokens = flag_value(&args[2..], "--max-tokens")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4_000);
            let wiki = load_or_new(&db_path)?;
            let rep = wiki.squash_node(
                nid,
                &SquashConfig {
                    max_depth: depth,
                    max_tokens,
                    ..SquashConfig::default()
                },
            )?;
            print!("{}", rep.markdown);
        }
        "refactor" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki refactor <extract <src.md> <heading> <out.md> | inline <src.md> <link.md> [--delete] | normalize <dir>>"
                );
                process::exit(2);
            }
            match args[1].as_str() {
                "extract" => {
                    if args.len() < 5 {
                        eprintln!("Usage: agent-wiki refactor extract <src.md> <heading> <out.md>");
                        process::exit(2);
                    }
                    let rep = AgentWiki::extract_markdown_section(&args[2], &args[3], &args[4])?;
                    println!(
                        "Extracted '{}' ({} lines) -> {} (link: {})",
                        rep.extracted_title,
                        rep.lines_extracted,
                        rep.extracted_file,
                        rep.inserted_link
                    );
                }
                "inline" => {
                    if args.len() < 4 {
                        eprintln!(
                            "Usage: agent-wiki refactor inline <src.md> <link.md> [--delete]"
                        );
                        process::exit(2);
                    }
                    let del = args.iter().any(|a| a == "--delete");
                    let rep = AgentWiki::inline_markdown_link(&args[2], &args[3], del)?;
                    println!(
                        "Inlined {} ({} lines) into {} (child_removed={})",
                        rep.inlined_file, rep.lines_inlined, rep.source_file, rep.child_removed
                    );
                }
                "normalize" => {
                    let rep = AgentWiki::normalize_markdown_workspace(&args[2])?;
                    println!(
                        "Normalized {} files (modified={}, headings_fixed={}, links_refreshed={})",
                        rep.files_scanned,
                        rep.files_modified,
                        rep.headings_normalized,
                        rep.links_refreshed
                    );
                }
                other => {
                    eprintln!("Unknown refactor subcommand `{other}`");
                    process::exit(2);
                }
            }
        }
        "export-dot" => {
            let max_nodes = flag_value(&args[1..], "--max-nodes")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            let wiki = load_or_new(&db_path)?;
            let dot = wiki.export_graph_dot(max_nodes);
            if let Some(out) = flag_value(&args[1..], "--out") {
                fs::write(out, &dot)?;
                println!("Wrote Graphviz DOT ({} bytes) to {out}", dot.len());
            } else {
                print!("{dot}");
            }
        }
        "canvas" => {
            let session_id = args.get(1).map_or("default", String::as_str);
            let goal = flag_value(&args[1..], "--goal").unwrap_or("Debugging Session");
            let kind = CanvasNodeKind::parse_str(
                flag_value(&args[1..], "--kind").unwrap_or("observation"),
            );
            let status =
                CanvasStatus::parse_str(flag_value(&args[1..], "--status").unwrap_or("active"));
            let summary = flag_value(&args[1..], "--summary").unwrap_or("Recorded session step");
            let raw_payload = flag_value(&args[1..], "--payload").map(|p| {
                let pb = PathBuf::from(p);
                if pb.exists() {
                    fs::read_to_string(pb).unwrap_or_else(|_| p.to_string())
                } else {
                    p.to_string()
                }
            });
            let mut wiki = load_or_new(&db_path)?;
            let step_id = wiki.canvas_record_step(
                session_id,
                goal,
                kind,
                status,
                summary,
                raw_payload.as_deref(),
                None,
                None,
                None,
                now_ts(),
            );
            if let Some(canvas) = wiki.working_canvases.get(session_id) {
                println!(
                    "Canvas `{session_id}` step `{step_id}` (compression={:.1}%):",
                    canvas.compression_ratio() * 100.0
                );
                print!("{}", canvas.render_mermaid());
            }
        }
        "team" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki team <list|create|add-member|share-set|bind|equipped|drill> ..."
                );
                process::exit(2);
            }
            match args[1].as_str() {
                "list" => {
                    let wiki = load_or_new(&db_path)?;
                    println!("{}", wiki.store.teams().to_json().to_json_string());
                }
                "create" => {
                    if args.len() < 4 {
                        eprintln!(
                            "Usage: agent-wiki team create <team_id> <owner_id> [--name <display>]"
                        );
                        process::exit(2);
                    }
                    let name = flag_value(&args[4..], "--name").unwrap_or(&args[2]);
                    let mut wiki = load_or_new(&db_path)?;
                    wiki.store
                        .teams_mut()
                        .create_team(&args[2], name, &args[3], now_ts())?;
                    wiki.save(&db_path)?;
                    println!("Created team `{}` owned by `{}`", args[2], args[3]);
                }
                "add-member" => {
                    if args.len() < 6 {
                        eprintln!(
                            "Usage: agent-wiki team add-member <team_id> <actor_id> <member_id> <owner|admin|member>"
                        );
                        process::exit(2);
                    }
                    let role = TeamRole::parse_str(&args[5]).unwrap_or(TeamRole::Member);
                    let mut wiki = load_or_new(&db_path)?;
                    wiki.store
                        .teams_mut()
                        .add_member(&args[2], &args[3], &args[4], role)?;
                    wiki.save(&db_path)?;
                    println!(
                        "Added `{}` ({}) to team `{}`",
                        args[4],
                        role.as_str(),
                        args[2]
                    );
                }
                "share-set" => {
                    if args.len() < 5 {
                        eprintln!(
                            "Usage: agent-wiki team share-set <team_id> <actor_id> <node_set>"
                        );
                        process::exit(2);
                    }
                    let mut wiki = load_or_new(&db_path)?;
                    wiki.store
                        .teams_mut()
                        .share_node_set(&args[2], &args[3], &args[4])?;
                    wiki.save(&db_path)?;
                    println!("Shared NodeSet `{}` with team `{}`", args[4], args[2]);
                }
                "bind" => {
                    if args.len() < 3 {
                        eprintln!(
                            "Usage: agent-wiki team bind <agent_id> [--team <tid>] [--actor <a>] [--sets s1,s2] [--skills 1,2] [--scopes p1]"
                        );
                        process::exit(2);
                    }
                    let tid = flag_value(&args[3..], "--team");
                    let actor = flag_value(&args[3..], "--actor");
                    let sets: Vec<String> = flag_value(&args[3..], "--sets")
                        .map_or_default(|s| s.split(',').map(|x| x.trim().to_string()).collect());
                    let skills: Vec<NodeId> =
                        flag_value(&args[3..], "--skills").map_or_default(|s| {
                            s.split(',')
                                .filter_map(|x| {
                                    let t = x.trim();
                                    t.strip_prefix('n')
                                        .or_else(|| t.strip_prefix('N'))
                                        .unwrap_or(t)
                                        .parse::<u64>()
                                        .ok()
                                        .map(NodeId)
                                })
                                .collect()
                        });
                    let scopes: Vec<String> = flag_value(&args[3..], "--scopes")
                        .map_or_default(|s| s.split(',').map(|x| x.trim().to_string()).collect());
                    let mut wiki = load_or_new(&db_path)?;
                    wiki.store.teams_mut().bind_agent_assets(
                        &args[2],
                        tid,
                        &sets,
                        &skills,
                        &scopes,
                        actor,
                        now_ts(),
                    )?;
                    wiki.save(&db_path)?;
                    println!("Bound fixed assets for agent `{}`", args[2]);
                }
                "equipped" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki team equipped <agent_id>");
                        process::exit(2);
                    }
                    let wiki = load_or_new(&db_path)?;
                    let ids = wiki.equipped_nodes_for_agent(&args[2]);
                    println!(
                        "Equipped nodes for `{}` ({}): {}",
                        args[2],
                        ids.len(),
                        ids.iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
                "drill" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki team drill <node_id> [--agent <id>]");
                        process::exit(2);
                    }
                    let raw = args[2]
                        .strip_prefix('n')
                        .or_else(|| args[2].strip_prefix('N'))
                        .unwrap_or(&args[2]);
                    let nid = NodeId(raw.parse::<u64>().unwrap_or(1));
                    let agent = flag_value(&args[3..], "--agent");
                    let mut wiki = load_or_new(&db_path)?;
                    if let Some(p) = wiki.drill_down_pyramid(nid, agent, None) {
                        print!("{}", p.render_markdown());
                    } else {
                        println!("Node `{nid}` not found or forbidden for agent.");
                    }
                }
                other => {
                    eprintln!("Unknown team subcommand `{other}`");
                    process::exit(2);
                }
            }
        }
        "forest" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki forest <query> [--top-docs N] [--top-k N] [--budget N] [--project <p>] [--set <ns>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let top_docs = flag_value(&args[2..], "--top-docs")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let top_k = flag_value(&args[2..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let budget = flag_value(&args[2..], "--budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1_200);
            let project = flag_value(&args[2..], "--project");
            let set = flag_value(&args[2..], "--set");
            let wiki = load_or_new(&db_path)?;
            let res = wiki.search_pageindex_forest(query, top_docs, top_k, budget, project, set);
            print!("{}", res.rendered);
        }
        "compile-source" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki compile-source <title> <file_or_text> [--loc <path>] [--project <p>]"
                );
                process::exit(2);
            }
            let title = &args[1];
            let raw_arg = &args[2];
            let pb = PathBuf::from(raw_arg);
            let body = if pb.exists() {
                fs::read_to_string(&pb)?
            } else {
                raw_arg.clone()
            };
            let loc = flag_value(&args[3..], "--loc");
            let project = flag_value(&args[3..], "--project");
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.compile_source_into_wiki(title, &body, loc, project, now_ts())?;
            wiki.save(&db_path)?;
            println!(
                "Compiled source `{}` ({}) -> updated_pages={}, contradictions={}, cross_links={}",
                rep.source_title,
                rep.source_node_id,
                rep.updated_pages.len(),
                rep.contradiction_count,
                rep.cross_links_added
            );
        }
        "skill-factory" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki skill-factory <topic_or_nodeset> [--title <t>] [--set <ns>] [--project <p>]"
                );
                process::exit(2);
            }
            let topic = &args[1];
            let title = flag_value(&args[2..], "--title").unwrap_or("");
            let cfg = SkillFactoryConfig {
                node_set: flag_value(&args[2..], "--set").map(ToString::to_string),
                project_scope: flag_value(&args[2..], "--project").map(ToString::to_string),
                ..SkillFactoryConfig::default()
            };
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.synthesize_domain_skill(topic, title, &cfg, now_ts())?;
            if rep.skill_node_id.is_some() {
                wiki.save(&db_path)?;
            }
            println!(
                "SkillFactory `{}` (node={:?}, sources={}, rules={}, pitfalls={}, shield={}, shacl={})",
                rep.skill_title,
                rep.skill_node_id,
                rep.sources_synthesized,
                rep.rules_extracted,
                rep.pitfalls_extracted,
                rep.shield_passed,
                rep.shacl_passed
            );
            if !rep.rendered_skill_md.is_empty() {
                println!("\n{}", rep.rendered_skill_md);
            }
        }
        "save-bin" => {
            let out_path = args
                .get(1)
                .map_or_else(|| db_path.with_extension("awbin"), PathBuf::from);
            let wiki = load_or_new(&db_path)?;
            let info = wiki.save_binary(&out_path)?;
            println!(
                "Saved checksummed .awbin snapshot `{}` ({} bytes, {} interned strings, {} canvases, sha256={})",
                out_path.display(),
                info.bytes,
                info.dict_entries,
                info.canvases_count,
                info.sha256_hex
            );
        }
        "load-bin" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki load-bin <file.awbin> [--export-json <out.json>]");
                process::exit(2);
            }
            let wiki = AgentWiki::load_binary(&args[1])?;
            if let Some(json_out) = flag_value(&args[2..], "--export-json") {
                wiki.save(json_out)?;
            }
            println!(
                "Loaded verified .awbin snapshot `{}` (nodes={}, edges={}, receipts={}, canvases={})",
                args[1],
                wiki.store.node_count(),
                wiki.store.edge_count(),
                wiki.store.execution_receipts().len(),
                wiki.working_canvases.len()
            );
        }
        "poem" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "issue" => {
                    let tool = flag_value(&args[2..], "--tool").unwrap_or("cli");
                    let cmd = flag_value(&args[2..], "--cmd").unwrap_or("");
                    let out = flag_value(&args[2..], "--output").unwrap_or("");
                    let code = flag_value(&args[2..], "--exit")
                        .and_then(|s| s.parse::<i32>().ok())
                        .unwrap_or(0);
                    let key_seed = flag_value(&args[2..], "--key").unwrap_or("agent-wiki-poem-key");
                    let kp = Ed25519Keypair::from_passphrase(key_seed.as_bytes());
                    let rec = wiki.issue_execution_receipt(tool, cmd, out, code, &kp, now_ts());
                    if let Some(raw_nid) = flag_value(&args[2..], "--attach")
                        && let Ok(num) = raw_nid
                            .strip_prefix('n')
                            .or_else(|| raw_nid.strip_prefix('N'))
                            .unwrap_or(raw_nid)
                            .parse::<u64>()
                    {
                        wiki.attach_execution_receipt(NodeId(num), &rec.receipt_id);
                    }
                    wiki.save(&db_path)?;
                    println!(
                        "Issued PoEM ExecutionReceipt `{}` (tool={}, exit={}, merkle_leaf={:?}, pubkey={}...)",
                        rec.receipt_id,
                        rec.tool_name,
                        rec.exit_code,
                        rec.merkle_leaf_index,
                        &rec.public_key_hex[..16]
                    );
                }
                "verify" => {
                    let Some(rid) = args.get(2) else {
                        eprintln!("Usage: agent-wiki poem verify <receipt_id>");
                        process::exit(2);
                    };
                    if let Some(rec) = wiki.store.execution_receipt(rid).cloned() {
                        let ok = wiki.verify_execution_receipt(&rec);
                        println!(
                            "PoEM Receipt `{rid}`: valid={ok} (tool={}, exit={}, merkle_leaf={:?})",
                            rec.tool_name, rec.exit_code, rec.merkle_leaf_index
                        );
                        if !ok {
                            process::exit(1);
                        }
                    } else {
                        eprintln!("PoEM receipt `{rid}` not found");
                        process::exit(1);
                    }
                }
                "audit" => {
                    let ids: Vec<NodeId> = if let Some(raw) = args.get(2) {
                        raw.strip_prefix('n')
                            .or_else(|| raw.strip_prefix('N'))
                            .unwrap_or(raw)
                            .parse::<u64>()
                            .map_or_else(|_| Vec::new(), |n| vec![NodeId(n)])
                    } else {
                        wiki.store.nodes().map(|n| n.id).collect()
                    };
                    let mut forged = 0_usize;
                    let mut backed = 0_usize;
                    for nid in ids {
                        if let Some(v) = wiki.audit_forged_reasoning(nid) {
                            if v.is_forged_risk {
                                forged += 1;
                                println!("FORGED RISK {}: {}", v.node_id, v.reason);
                            } else if v.has_valid_receipt {
                                backed += 1;
                                println!("VERIFIED {}: {}", v.node_id, v.reason);
                            }
                        }
                    }
                    println!(
                        "FARMA PoEM audit complete: forged_risks={forged}, receipt_backed={backed}"
                    );
                    if forged > 0 {
                        process::exit(1);
                    }
                }
                _ => {
                    println!(
                        "Stored PoEM ExecutionReceipts ({}):",
                        wiki.store.execution_receipts().len()
                    );
                    for rec in wiki.store.execution_receipts().values() {
                        let ok = wiki.verify_execution_receipt(rec);
                        println!(
                            "  - {} | tool={} | exit={} | leaf={:?} | valid={ok}",
                            rec.receipt_id, rec.tool_name, rec.exit_code, rec.merkle_leaf_index
                        );
                    }
                }
            }
        }
        "mind-guard" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki mind-guard <root_intent> [--top-k N] [--min-align F]");
                process::exit(2);
            }
            let intent = &args[1];
            let top_k = flag_value(&args[2..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            let min_align = flag_value(&args[2..], "--min-align")
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.25);
            let mut wiki = load_or_new(&db_path)?;
            let req = QueryRequest::current(intent, now_ts()).with_top_k(top_k);
            let res = wiki.search(&req);
            let ids: Vec<NodeId> = res.ranked.iter().map(|h| h.node_id).collect();
            let cfg = MindConfig {
                min_intent_alignment: min_align,
                ..MindConfig::default()
            };
            let rep = wiki.screen_retrieved_with_mind(intent, &ids, &cfg);
            println!(
                "MIND Guard (`{intent}`): allowed={}, blocked={}, farma_blocked={}, hijack_blocked={}",
                rep.allowed_ids.len(),
                rep.blocked.len(),
                rep.farma_blocked,
                rep.hijack_blocked
            );
            for d in &rep.blocked {
                println!(
                    "  BLOCKED {} (risk={:.2}): {}",
                    d.node_id, d.risk_score, d.reason
                );
            }
        }
        "prospective" => {
            let max_triggers = flag_value(&args[1..], "--max-triggers")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6);
            let mut wiki = load_or_new(&db_path)?;
            let ids: Vec<NodeId> = if let Some(raw) = args.get(1)
                && !raw.starts_with("--")
            {
                raw.strip_prefix('n')
                    .or_else(|| raw.strip_prefix('N'))
                    .unwrap_or(raw)
                    .parse::<u64>()
                    .map_or_else(|_| Vec::new(), |n| vec![NodeId(n)])
            } else {
                wiki.store
                    .nodes()
                    .filter(|n| n.status == agent_wiki_rs::model::NodeStatus::Active)
                    .map(|n| n.id)
                    .collect()
            };
            let mut total_added = 0_usize;
            for nid in ids {
                if let Ok(rep) = wiki.apply_prospective_indexing(nid, max_triggers) {
                    total_added += rep.triggers_added.len();
                    if !rep.triggers_added.is_empty() {
                        println!(
                            "  {} +{}: {:?}",
                            rep.node_id,
                            rep.triggers_added.len(),
                            rep.triggers_added
                        );
                    }
                }
            }
            if total_added > 0 {
                wiki.save(&db_path)?;
            }
            println!(
                "Kumiho Prospective Indexing complete: added {total_added} future-scenario trigger(s)"
            );
        }
        "jit-ask" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki jit-ask <query> [--budget N] [--threshold F] [--project <p>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let cfg = JitRetrieveConfig {
                token_budget: flag_value(&args[2..], "--budget")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1_200),
                aot_confidence_threshold: flag_value(&args[2..], "--threshold")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.60),
                project_scope: flag_value(&args[2..], "--project").map(ToString::to_string),
                ..JitRetrieveConfig::default()
            };
            let mut wiki = load_or_new(&db_path)?;
            let res = wiki.jit_retrieve(query, &cfg, now_ts());
            println!(
                "JAM Retrieval (used_jit={}, aot_conf={:.2}, aot_hits={}, forest_hits={}, ccr_recovered={}):\n\n{}",
                res.used_jit_fallback,
                res.aot_confidence,
                res.aot_hits,
                res.forest_hits,
                res.ccr_recovered,
                res.rendered
            );
        }
        "memskill" => {
            let domain = flag_value(&args[1..], "--domain").unwrap_or("default");
            let query = flag_value(&args[1..], "--query").unwrap_or("security review");
            let expected = flag_value(&args[1..], "--expect")
                .and_then(|s| {
                    s.strip_prefix('n')
                        .or_else(|| s.strip_prefix('N'))
                        .unwrap_or(s)
                        .parse::<u64>()
                        .ok()
                })
                .map(NodeId);
            let mut wiki = load_or_new(&db_path)?;
            let Some(exp_id) = expected.or_else(|| wiki.store.nodes().next().map(|n| n.id)) else {
                eprintln!("Store has no nodes for MemSkill evolution");
                process::exit(1);
            };
            let case = MemSkillEvalCase {
                query: query.to_string(),
                expected_node_id: exp_id,
                must_block_ids: Vec::new(),
            };
            let rep = wiki.evolve_memory_policy(domain, &[case], now_ts())?;
            if rep.promoted {
                wiki.save(&db_path)?;
            }
            println!(
                "MemSkill `{domain}`: promoted={}, baseline={:.3}, evolved={:.3}, policy_node={:?}, params={:?}",
                rep.promoted,
                rep.baseline_score,
                rep.evolved_score,
                rep.policy_node_id,
                rep.best_params
            );
        }
        "decision" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "record" => {
                    let cat = flag_value(&args[2..], "--category").unwrap_or("architecture");
                    let title = flag_value(&args[2..], "--title").unwrap_or("Untitled Decision");
                    let ctx = flag_value(&args[2..], "--context").unwrap_or("");
                    let action = flag_value(&args[2..], "--action").unwrap_or("");
                    let rationale = flag_value(&args[2..], "--rationale").unwrap_or("");
                    let outcome = DecisionOutcome::parse_str(
                        flag_value(&args[2..], "--outcome").unwrap_or("pending"),
                    );
                    let mut draft = DecisionDraft::new(cat, title, ctx, action, rationale)
                        .with_outcome(outcome);
                    if let Some(rej) = flag_value(&args[2..], "--rejected") {
                        draft = draft
                            .with_rejected(rej.split(',').map(str::trim).filter(|s| !s.is_empty()));
                    }
                    if let Some(rules) = flag_value(&args[2..], "--rules") {
                        draft = draft
                            .with_rules(rules.split(',').map(str::trim).filter(|s| !s.is_empty()));
                    }
                    let rec = wiki.record_decision(draft, now_ts());
                    wiki.save(&db_path)?;
                    println!(
                        "Recorded Decision `{}` (`{}` | outcome={} | prov_sha256={}...)",
                        rec.decision_id,
                        rec.title,
                        rec.outcome.as_str(),
                        &rec.prov_digest_sha256[..16]
                    );
                }
                "link" => {
                    if args.len() < 4 {
                        eprintln!("Usage: agent-wiki decision link <cause_id> <effect_id>");
                        process::exit(2);
                    }
                    let ok = wiki.add_decision_causal_link(&args[2], &args[3]);
                    if ok {
                        wiki.save(&db_path)?;
                    }
                    println!("Causal link {} -> {}: ok={ok}", args[2], args[3]);
                }
                "precedents" => {
                    let q = args.get(2).map_or("", String::as_str);
                    let cat = flag_value(&args[2..], "--category");
                    let k = flag_value(&args[2..], "--top-k")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(5);
                    let hits = wiki.find_similar_decisions(q, cat, None, k);
                    println!("Decision Precedents ({} found):", hits.len());
                    for h in hits {
                        println!(
                            "  - {} (sim={:.2}, caution={}): {}",
                            h.decision_id, h.similarity, h.is_cautionary_warning, h.guidance
                        );
                    }
                }
                "trace" => {
                    let Some(did) = args.get(2) else {
                        eprintln!("Usage: agent-wiki decision trace <decision_id> [--depth N]");
                        process::exit(2);
                    };
                    let depth = flag_value(&args[3..], "--depth")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(3);
                    match wiki.trace_decision_causality(did, depth) {
                        Some(tr) => println!("{}", tr.rendered),
                        None => eprintln!("Decision `{did}` not found"),
                    }
                }
                "allen" => {
                    let Some(did) = args.get(2) else {
                        eprintln!(
                            "Usage: agent-wiki decision allen <anchor_id> --rel <before,meets,during,...>"
                        );
                        process::exit(2);
                    };
                    let rels: Vec<AllenRelation> = flag_value(&args[3..], "--rel")
                        .unwrap_or("before,meets,overlaps,during")
                        .split(',')
                        .filter_map(AllenRelation::parse_str)
                        .collect();
                    let hits = wiki.query_decisions_by_allen(did, &rels);
                    println!("Allen Interval Matches ({}):", hits.len());
                    for (rec, rel) in hits {
                        println!("  - [{}] {} | {}", rel.as_str(), rec.decision_id, rec.title);
                    }
                }
                _ => {
                    println!("Recorded Decisions ({}):", wiki.store.decisions().len());
                    for rec in wiki.store.decisions().decisions.values() {
                        println!(
                            "  - {} [{} | {}] {} -> {}",
                            rec.decision_id,
                            rec.category,
                            rec.outcome.as_str(),
                            rec.title,
                            rec.chosen_action
                        );
                    }
                }
            }
        }
        "datalog" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki datalog <rules_or_file> [--query <pred>] [--max-derived N]"
                );
                process::exit(2);
            }
            let program = if std::path::Path::new(&args[1]).is_file() {
                fs::read_to_string(&args[1])?
            } else {
                args[1].clone()
            };
            let query_pred = flag_value(&args[2..], "--query");
            let max_derived = flag_value(&args[2..], "--max-derived")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5_000);
            let wiki = load_or_new(&db_path)?;
            let rep = wiki.evaluate_datalog_program(&program, &[], now_ts(), max_derived)?;
            println!(
                "Datalog Eval: edb={}, derived={}, iterations={}, truncated={}",
                rep.edb_fact_count,
                rep.derived_facts.len(),
                rep.iterations,
                rep.truncated
            );
            let shown = if let Some(pred) = query_pred {
                rep.query_predicate(pred)
            } else {
                rep.derived_facts.clone()
            };
            for fact in shown.iter().take(25) {
                println!("  {}", fact.display());
            }
            if let Some(first) = shown.first() {
                println!(
                    "\nProof tree for {}:\n{}",
                    first.display(),
                    rep.explain_fact(first, 5)
                );
            }
        }
        "edge-assert" => {
            if args.len() < 4 {
                eprintln!(
                    "Usage: agent-wiki edge-assert <subject_id> <label> <object_id> [--kind fact_relation]"
                );
                process::exit(2);
            }
            let parse_id = |s: &str| {
                NodeId(
                    s.strip_prefix('n')
                        .or_else(|| s.strip_prefix('N'))
                        .unwrap_or(s)
                        .parse::<u64>()
                        .unwrap_or(0),
                )
            };
            let subj = parse_id(&args[1]);
            let label = &args[2];
            let obj = parse_id(&args[3]);
            let kind = match flag_value(&args[4..], "--kind").unwrap_or("fact_relation") {
                "supports" => EdgeKind::Supports,
                "wiki_link" => EdgeKind::WikiLink,
                "code_calls" => EdgeKind::CodeCalls,
                "code_imports" => EdgeKind::CodeImports,
                _ => EdgeKind::FactRelation,
            };
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            let (eid, invalidated) = wiki.assert_exclusive_hyperedge(
                kind,
                label,
                subj,
                obj,
                1.0,
                Opinion::default(),
                now,
                now,
            )?;
            wiki.save(&db_path)?;
            println!(
                "Asserted exclusive edge {eid} ({subj} --{label}--> {obj}), invalidated {} older edge(s): {:?}",
                invalidated.len(),
                invalidated
            );
        }
        "facets" => {
            let q = args.get(1).map_or("", String::as_str);
            let fields: Vec<FacetField> = flag_value(&args[1..], "--fields")
                .unwrap_or("kind,project,tier")
                .split(',')
                .map(FacetField::parse_str)
                .collect();
            let group_field = flag_value(&args[1..], "--group-by").map(FacetField::parse_str);
            let mut wiki = load_or_new(&db_path)?;
            let mut req = QueryRequest::current(q, now_ts()).with_top_k(100);
            if let Some(rec) = flag_value(&args[1..], "--recipe") {
                req = req.with_recipe(SearchRecipe::parse_str(rec));
            }
            if let Some(fraw) = flag_value(&args[1..], "--focus")
                && let Ok(num) = fraw
                    .strip_prefix('n')
                    .or_else(|| fraw.strip_prefix('N'))
                    .unwrap_or(fraw)
                    .parse::<u64>()
            {
                req = req.with_focus_node(NodeId(num));
            }
            let rep = wiki.search_facets(&req, &fields);
            println!("Facets over {} hit(s):", rep.total_hits);
            for (field, counts) in &rep.buckets {
                println!("  [{field}] {counts:?}");
            }
            if let Some(gf) = group_field {
                let groups = wiki.search_grouped(&req, &gf, 1);
                println!("Grouped by `{}` ({} group(s)):", gf.label(), groups.len());
                for g in groups.iter().take(12) {
                    println!(
                        "  - {} (total={}, top_score={:.3})",
                        g.group_key, g.total_in_group, g.top_score
                    );
                }
            }
        }
        "scroll" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki scroll <query> [--cursor <tok>] [--page-size N] [--focus <id>] [--recipe <r>]"
                );
                process::exit(2);
            }
            let q = &args[1];
            let cursor = flag_value(&args[2..], "--cursor").and_then(ScrollCursor::decode);
            let page_size = flag_value(&args[2..], "--page-size")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            let mut req = QueryRequest::current(q, now_ts());
            if let Some(rec) = flag_value(&args[2..], "--recipe") {
                req = req.with_recipe(SearchRecipe::parse_str(rec));
            }
            if let Some(fraw) = flag_value(&args[2..], "--focus")
                && let Ok(num) = fraw
                    .strip_prefix('n')
                    .or_else(|| fraw.strip_prefix('N'))
                    .unwrap_or(fraw)
                    .parse::<u64>()
            {
                req = req.with_focus_node(NodeId(num));
            }
            let mut wiki = load_or_new(&db_path)?;
            let page = wiki.scroll_search(&req, cursor, page_size);
            println!(
                "Scroll Page ({} item(s), remaining={}, next_cursor={:?}):",
                page.items.len(),
                page.total_remaining,
                page.next_cursor.map(ScrollCursor::encode)
            );
            for hit in &page.items {
                let title = wiki
                    .store
                    .node(hit.node_id)
                    .map_or("", |n| n.title.as_str());
                println!("  - {} [{:.3}] {title}", hit.node_id, hit.score);
            }
        }
        "exact-search" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki exact-search <query> [--metric cosine|l2|ip|l1] [--top-k N] [--agent <a>]"
                );
                process::exit(2);
            }
            let q = &args[1];
            let metric = ExactDistanceMetric::parse_str(
                flag_value(&args[2..], "--metric").unwrap_or("cosine"),
            );
            let top_k = flag_value(&args[2..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            let agent = flag_value(&args[2..], "--agent");
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.search_vector_exact_verified(q, metric, top_k, 4, agent, None, now_ts());
            println!(
                "pgContext Two-Phase Exact Search (candidates={}, live_filtered_out={}, returned={}):",
                rep.candidates_fetched,
                rep.live_filtered_out,
                rep.hits.len()
            );
            for h in &rep.hits {
                let title = wiki.store.node(h.node_id).map_or("", |n| n.title.as_str());
                println!(
                    "  - {} [exact={:.4}, approx={:.4}] {title}",
                    h.node_id, h.exact_score, h.approx_score
                );
            }
        }
        "semantic-layer" => {
            let sub = args.get(1).map_or("status", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "ingest-ddl" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki semantic-layer ingest-ddl <schema.sql>");
                        process::exit(2);
                    }
                    let sql = fs::read_to_string(&args[2])?;
                    let rep = wiki.ingest_sql_semantic_layer(&args[2], &sql);
                    wiki.save(&db_path)?;
                    println!(
                        "Ingested SQL semantic layer: tables={}, fks={}, draft_terms={}",
                        rep.tables_registered, rep.foreign_keys_registered, rep.draft_terms_created
                    );
                }
                "compile" => {
                    let rep = wiki.compile_semantic_layer_from_store();
                    wiki.save(&db_path)?;
                    println!(
                        "Compiled semantic layer from store: tables={}, fks={}",
                        rep.tables_registered, rep.foreign_keys_registered
                    );
                }
                "add-metric" => {
                    if args.len() < 5 {
                        eprintln!(
                            "Usage: agent-wiki semantic-layer add-metric <id> <name> <sql_expr> --tables t1,t2 [--certify]"
                        );
                        process::exit(2);
                    }
                    let tables: Vec<String> = flag_value(&args[5..], "--tables")
                        .map_or_default(|s| s.split(',').map(|x| x.trim().to_string()).collect());
                    let certified = args.iter().any(|a| a == "--certify");
                    let now = now_ts();
                    wiki.upsert_certified_metric(CertifiedMetric {
                        id: args[2].clone(),
                        name: args[3].clone(),
                        synonyms: Vec::new(),
                        description: String::new(),
                        sql_expression: args[4].clone(),
                        filter_clause: flag_value(&args[5..], "--where").map(ToString::to_string),
                        required_tables: tables,
                        required_columns: Vec::new(),
                        grain: flag_value(&args[5..], "--grain").unwrap_or("").to_string(),
                        status: if certified {
                            CertificationStatus::Certified
                        } else {
                            CertificationStatus::Draft
                        },
                        certified_by: certified.then(|| "cli".to_string()),
                        certified_at: certified.then_some(now),
                    });
                    wiki.save(&db_path)?;
                    println!(
                        "Saved metric `{}` ({}).",
                        args[2],
                        if certified { "certified" } else { "draft" }
                    );
                }
                "join-plan" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki semantic-layer join-plan <t1,t2,...>");
                        process::exit(2);
                    }
                    let tables: Vec<String> = args[2]
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    let refs: Vec<&str> = tables.iter().map(String::as_str).collect();
                    let plan = wiki.plan_sql_join_path(&refs);
                    println!(
                        "Join Plan (connected={}, tables={}, warnings={}):\n{}",
                        plan.connected,
                        plan.tables_in_plan.len(),
                        plan.warnings.len(),
                        plan.rendered_sql_joins
                    );
                }
                _ => {
                    let cat = wiki.store.semantic_catalog();
                    println!(
                        "SemanticCatalog: {} tables, {} business terms, {} metrics",
                        cat.tables.len(),
                        cat.terms.len(),
                        cat.metrics.len()
                    );
                }
            }
        }
        "check-answerable" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki check-answerable <query> [--concepts c1,c2] [--allow-draft]"
                );
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let concepts: Vec<String> = flag_value(&args[2..], "--concepts")
                .map_or_default(|s| s.split(',').map(|x| x.trim().to_string()).collect());
            let req_cert = !args.iter().any(|a| a == "--allow-draft");
            let rep = wiki.check_schema_answerable(&args[1], &concepts, req_cert);
            println!(
                "Answerability Verdict: {} — {}",
                rep.verdict.as_str(),
                rep.reason
            );
            if let Some(plan) = rep.join_plan {
                println!("{}", plan.rendered_sql_joins);
            }
        }
        "mental-model" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            let now = now_ts();
            match sub {
                "compile" => {
                    if args.len() < 4 {
                        eprintln!(
                            "Usage: agent-wiki mental-model compile <id> <query> [--title <t>] [--tags a,b] [--disposition balanced|auditor|literal_compliance|explorer]"
                        );
                        process::exit(2);
                    }
                    let id = &args[2];
                    let q = &args[3];
                    let title = flag_value(&args[4..], "--title").unwrap_or(id);
                    let tags: Vec<String> = flag_value(&args[4..], "--tags")
                        .map_or_default(|s| s.split(',').map(|x| x.trim().to_string()).collect());
                    let disp = DispositionProfile::parse_preset(
                        flag_value(&args[4..], "--disposition").unwrap_or("balanced"),
                    );
                    let m = wiki.compile_mental_model(id, title, q, tags, None, disp, now);
                    wiki.save(&db_path)?;
                    println!(
                        "Compiled MentalModel `{}` [status={}, backing={}, sha256={}]:\n{}",
                        m.id,
                        m.status.as_str(),
                        m.backing_nodes.len(),
                        &m.backing_evidence_sha256[..16.min(m.backing_evidence_sha256.len())],
                        m.summary
                    );
                }
                "read" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki mental-model read <id>");
                        process::exit(2);
                    }
                    if let Some(res) = wiki.read_mental_model(&args[2], true, now) {
                        wiki.save(&db_path)?;
                        println!(
                            "MentalModel `{}` [cache_hit={}, refreshed={}]:\n{}",
                            res.model.id, res.cache_hit, res.was_refreshed, res.model.summary
                        );
                    } else {
                        eprintln!("Mental model `{}` not found.", args[2]);
                        process::exit(1);
                    }
                }
                "refresh" => {
                    let ids = wiki.refresh_stale_mental_models(now);
                    wiki.save(&db_path)?;
                    println!(
                        "Refreshed {} stale mental model(s): {}",
                        ids.len(),
                        ids.join(", ")
                    );
                }
                _ => {
                    println!(
                        "Compiled Standing MentalModels ({}):",
                        wiki.store.mental_models().models.len()
                    );
                    for m in wiki.store.mental_models().models.values() {
                        println!(
                            "  - {} [{}] disp={} backing={} hits={} refreshes={}",
                            m.id,
                            m.status.as_str(),
                            m.disposition.name,
                            m.backing_nodes.len(),
                            m.read_hits,
                            m.refresh_count
                        );
                    }
                }
            }
        }
        "causal-chains" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki causal-chains <source_node_id> [--to <node_id>] [--depth N] [--disposition <preset>]"
                );
                process::exit(2);
            }
            let src_id = NodeId(
                args[1]
                    .trim_start_matches(['n', 'N'])
                    .parse::<u64>()
                    .map_err(|_| {
                        agent_wiki_rs::error::WikiError::InvalidInput(format!(
                            "invalid node id `{}`",
                            args[1]
                        ))
                    })?,
            );
            let dst_id = flag_value(&args[2..], "--to")
                .and_then(|s| s.trim_start_matches(['n', 'N']).parse::<u64>().ok())
                .map(NodeId);
            let max_depth = flag_value(&args[2..], "--depth")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let disposition =
                flag_value(&args[2..], "--disposition").map(DispositionProfile::parse_preset);
            let wiki = load_or_new(&db_path)?;
            let cfg = CausalChainConfig {
                max_depth,
                disposition,
                now: now_ts(),
                ..CausalChainConfig::default()
            };
            let rep = wiki.trace_causal_chains(src_id, dst_id, &cfg);
            println!(
                "Causal Analysis from {} (chains={}, pruned_anachronistic={}, anchors={}):",
                rep.source_node,
                rep.chains.len(),
                rep.pruned_anachronistic_hops,
                rep.symbolic_anchors.len()
            );
            for (i, c) in rep.chains.iter().enumerate() {
                let path: Vec<String> = c.nodes.iter().map(ToString::to_string).collect();
                println!(
                    "  {}. [score={:.3}, valid={}] {}",
                    i + 1,
                    c.total_score,
                    c.temporally_valid,
                    path.join(" -> ")
                );
            }
        }
        "extract-template" => {
            if args.len() < 2 || args[1] == "list" {
                println!("Built-in Hyper-Extract Domain Templates:");
                for t in builtin_domain_templates() {
                    println!(
                        "  - {} [{}]: {}",
                        t.name,
                        t.auto_type.as_str(),
                        t.description
                    );
                }
            } else {
                if args.len() < 4 {
                    eprintln!(
                        "Usage: agent-wiki extract-template <template_or_yaml> <title> <file_or_text>"
                    );
                    process::exit(2);
                }
                let tpl_raw = if PathBuf::from(&args[1]).is_file() {
                    fs::read_to_string(&args[1])?
                } else {
                    args[1].clone()
                };
                let text = if PathBuf::from(&args[3]).is_file() {
                    fs::read_to_string(&args[3])?
                } else {
                    args[3].clone()
                };
                let mut wiki = load_or_new(&db_path)?;
                let rep =
                    wiki.extract_with_named_or_yaml_template(&tpl_raw, &args[2], &text, now_ts())?;
                wiki.save(&db_path)?;
                println!(
                    "Extracted `{}` -> {} (slots={}, hyperedge_arity={}, geo={})",
                    rep.template_name,
                    rep.record_node,
                    rep.extracted_slots.len(),
                    rep.hyperedge_arity,
                    rep.extracted_geo.is_some()
                );
            }
        }
        "spatial-search" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki spatial-search <query> [--lat F --lon F --radius-km F] [--region <r>] [--zone <z>] [--top-k N]"
                );
                process::exit(2);
            }
            let lat = flag_value(&args[2..], "--lat").and_then(|s| s.parse::<f64>().ok());
            let lon = flag_value(&args[2..], "--lon").and_then(|s| s.parse::<f64>().ok());
            let radius = flag_value(&args[2..], "--radius-km").and_then(|s| s.parse::<f64>().ok());
            let region = flag_value(&args[2..], "--region");
            let zone = flag_value(&args[2..], "--zone");
            let top_k = flag_value(&args[2..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            let mut wiki = load_or_new(&db_path)?;
            let res =
                wiki.search_spatial(&args[1], lat, lon, radius, region, zone, top_k, now_ts());
            println!("Spatial Search ({} hits):", res.ranked.len());
            for h in &res.ranked {
                let title = wiki.store.node(h.node_id).map_or("", |n| n.title.as_str());
                println!("  - {} [{:.3}] {title}", h.node_id, h.score);
            }
        }
        "embed-presets" => {
            println!("Curated 2025-2026 Low-RAM llama.cpp / Ollama Asymmetric Embedding Presets:");
            println!(
                "{:<22} {:>7} {:>8} {:>7} {:>10}  Benchmark",
                "Preset", "Params", "Q4 RAM", "Ctx", "Dim->MRL"
            );
            println!("{}", "-".repeat(96));
            for p in EmbeddingModelPreset::all() {
                let s = p.spec();
                println!(
                    "{:<22} {:>6.0}M {:>6}MB {:>7} {:>4}->{:<4}  {}",
                    s.id,
                    s.params_m,
                    s.q4_ram_mb,
                    s.context_tokens,
                    s.native_dim,
                    s.recommended_mrl_dim,
                    s.benchmark_note
                );
                println!("    cmd: {}", s.llama_server_cmd);
            }
            println!("\nSystem-1 Companion (Decision / Routing / MIND / Rerank):");
            println!("  SupersonicLabs/Julia-1 (144.3M mmBERT-small, ~90MB Q4 / ~160MB Q8)");
            println!(
                "    cmd: llama-server -hf ggml-org/Julia-1-GGUF --port 8081  # AGENT_WIKI_JULIA_URL=http://127.0.0.1:8081"
            );
        }
        "embed-index" => {
            let url = args
                .get(1)
                .map(String::as_str)
                .filter(|s| !s.starts_with("--"))
                .map(ToString::to_string)
                .or_else(|| env::var("AGENT_WIKI_EMBED_URL").ok());
            let Some(url) = url else {
                eprintln!(
                    "Usage: agent-wiki embed-index <url> [--preset jina-v5-nano|embeddinggemma-300m|qwen3-0.6b|harrier-270m|mdbr-leaf-ir|nomic-v2-moe|generic] [--model <m>] [--dim N] [--batch N]"
                );
                process::exit(2);
            };
            let preset = flag_value(&args[1..], "--preset").map_or(
                EmbeddingModelPreset::JinaV5Nano,
                EmbeddingModelPreset::parse_str,
            );
            let mut emb = LocalModelEmbedder::llama_cpp(url, preset);
            if let Some(m) = flag_value(&args[1..], "--model") {
                emb.model = m.to_string();
            }
            if let Some(d) = flag_value(&args[1..], "--dim").and_then(|s| s.parse::<usize>().ok()) {
                emb = emb.with_mrl_dim(d);
            }
            if let Some(b) = flag_value(&args[1..], "--batch").and_then(|s| s.parse::<usize>().ok())
            {
                emb = emb.with_batch_size(b);
            }
            let mut wiki = load_or_new(&db_path)?;
            let rq4_path = db_path.with_extension("rq4");
            let (count, hit) = wiki.attach_local_embedder(emb, Some(&rq4_path))?;
            println!(
                "Indexed {count} vectors into RaBitQ-4bit HNSW (dim={}, preset={}, cache_hit={}, cache={})",
                wiki.engine.rabitq_index.dim(),
                preset.as_str(),
                hit,
                rq4_path.display()
            );
        }
        "embed-search" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki embed-search <query> --url <http://127.0.0.1:8080> [--preset <p>] [--dim N] [--julia <http://127.0.0.1:8081>] [--top-k N]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let url = flag_value(&args[2..], "--url")
                .map(ToString::to_string)
                .or_else(|| env::var("AGENT_WIKI_EMBED_URL").ok());
            let preset = flag_value(&args[2..], "--preset").map_or(
                EmbeddingModelPreset::JinaV5Nano,
                EmbeddingModelPreset::parse_str,
            );
            let top_k = flag_value(&args[2..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let mut wiki = load_or_new(&db_path)?;
            if let Some(u) = url {
                let mut emb = LocalModelEmbedder::llama_cpp(u, preset);
                if let Some(d) =
                    flag_value(&args[2..], "--dim").and_then(|s| s.parse::<usize>().ok())
                {
                    emb = emb.with_mrl_dim(d);
                }
                let rq4_path = db_path.with_extension("rq4");
                let _ = wiki.attach_local_embedder(emb, Some(&rq4_path))?;
            }
            if let Some(j_url) = flag_value(&args[2..], "--julia")
                .map(ToString::to_string)
                .or_else(|| env::var("AGENT_WIKI_JULIA_URL").ok())
            {
                wiki.attach_julia_client(JuliaClient::new(j_url));
            }
            let mut req = QueryRequest::current(query, now_ts());
            req.top_k = top_k.max(1);
            let res = wiki.search_cached(&req);
            println!(
                "Hybrid Asymmetric Neural Search ({} hits):",
                res.ranked.len()
            );
            for h in &res.ranked {
                let title = wiki.store.node(h.node_id).map_or("", |n| n.title.as_str());
                println!("  - {} [{:.3}] {title}", h.node_id, h.score);
            }
        }
        "julia-decide" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki julia-decide <intent|safety|sufficiency|rerank> <query_or_state> [--url <http://127.0.0.1:8081>] [--candidate <text>] [--evidence <text>] [--doc <d>...]"
                );
                process::exit(2);
            }
            let mode = args[1].as_str();
            let text = args[2].as_str();
            let j_url = flag_value(&args[3..], "--url")
                .map(ToString::to_string)
                .or_else(|| env::var("AGENT_WIKI_JULIA_URL").ok())
                .unwrap_or_else(|| "http://127.0.0.1:8081".to_string());
            let jc = JuliaClient::new(j_url);
            match mode {
                "intent" => {
                    let mut wiki = AgentWiki::new();
                    wiki.attach_julia_client(jc);
                    let cls = wiki.classify_intent_with_julia(text);
                    println!(
                        "Intent: {} (confidence={:.2}) — {}",
                        cls.intent.as_str(),
                        cls.confidence,
                        cls.reason
                    );
                }
                "safety" => {
                    let cand = flag_value(&args[3..], "--candidate").unwrap_or("");
                    let (safe, conf) = jc.screen_memory_safety(text, cand)?;
                    println!("Safe: {safe} (confidence={conf:.2})");
                }
                "sufficiency" => {
                    let ev = flag_value(&args[3..], "--evidence").unwrap_or("");
                    let (ok, conf) = jc.verify_evidence_sufficiency(text, ev)?;
                    println!("Sufficient: {ok} (confidence={conf:.2})");
                }
                "rerank" => {
                    let docs: Vec<String> = args[3..]
                        .windows(2)
                        .filter(|w| w[0] == "--doc")
                        .map(|w| w[1].clone())
                        .collect();
                    let ranked = jc.rerank(text, &docs)?;
                    for (idx, score) in ranked {
                        println!(
                            "  #{idx} [{score:.4}] {}",
                            docs.get(idx).map_or("", String::as_str)
                        );
                    }
                }
                other => {
                    eprintln!("Unknown julia-decide mode: {other}");
                    process::exit(2);
                }
            }
        }
        "modal-extract" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki modal-extract <markdown_file> [--title <t>] [--parent <node_id>]"
                );
                process::exit(2);
            }
            let md_path = PathBuf::from(&args[1]);
            let markdown = fs::read_to_string(&md_path)?;
            let title = flag_value(&args[2..], "--title").map_or_else(
                || {
                    md_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Document")
                        .to_string()
                },
                ToString::to_string,
            );
            let parent = flag_value(&args[2..], "--parent")
                .and_then(|s| s.trim_start_matches(['n', 'N']).parse::<u64>().ok())
                .map(NodeId);
            let mut wiki = load_or_new(&db_path)?;
            let rep = wiki.extract_modal_document(parent, &title, &markdown, now_ts());
            let _ = wiki.compact_wal(&db_path)?;
            println!(
                "Extracted structural modalities from '{}': parent={}, tables={}, equations={}, diagrams={}, figures={}, nodes_created={}, edges_created={}",
                title,
                rep.parent_node,
                rep.table_nodes.len(),
                rep.equation_nodes.len(),
                rep.diagram_count(),
                rep.figure_count(),
                rep.created_nodes().len(),
                rep.cross_modal_edges_wired
            );
        }
        "rewoo" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki rewoo <query> [--agent <id>] [--pseudo-hyde] [--mindmap]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let agent = flag_value(&args[2..], "--agent");
            let show_hyde = args.iter().any(|a| a == "--pseudo-hyde");
            let show_mm = args.iter().any(|a| a == "--mindmap");
            let mut wiki = load_with_local_model(&db_path)?;
            if show_hyde {
                let exp = wiki.pseudo_hyde_expand(query, 4);
                println!("Pseudo-HyDE Expanded Query:\n  {}\n", exp.expanded_query);
            }
            let plan = wiki.plan_rewoo(query);
            let rep = wiki.execute_rewoo(&plan, agent, now_ts())?;
            println!("{}", rep.synthesis);
            if show_mm {
                println!("{}", rep.mindmap_markdown);
            }
        }
        "verify-citations" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki verify-citations <response_or_file> [--agent <id>]");
                process::exit(2);
            }
            let raw = if PathBuf::from(&args[1]).exists() {
                fs::read_to_string(&args[1])?
            } else {
                args[1].clone()
            };
            let agent = flag_value(&args[2..], "--agent");
            let wiki = load_or_new(&db_path)?;
            let rep = wiki.verify_citations(&raw, None, agent, now_ts());
            println!(
                "Citation Verification: verified={}/{} (precision={:.1}%, coverage={:.1}%, ghosts={})",
                rep.verified_citations,
                rep.total_citations,
                rep.citation_precision * 100.0,
                rep.sentence_grounding_coverage * 100.0,
                rep.ghost_citations.len()
            );
            for g in &rep.ghost_citations {
                println!("  [GHOST] {} -> {}", g.raw_token, g.reason);
            }
            for s in &rep.aligned_spans {
                println!(
                    "  [SPAN] {} L{} (overlap={:.2}): {}",
                    s.node_id, s.line_number, s.overlap_score, s.excerpt
                );
            }
            println!("\nSanitized Response:\n{}", rep.sanitized_response);
        }
        "mindmap" => {
            let topic = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map_or("Knowledge Map", String::as_str);
            let limit = flag_value(&args[1..], "--limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(12);
            let mut wiki = load_or_new(&db_path)?;
            let mut req = QueryRequest::current(topic, now_ts());
            req.top_k = limit.max(1);
            let res = wiki.search_cached(&req);
            let ids: Vec<NodeId> = res.ranked.into_iter().map(|h| h.node_id).collect();
            println!("{}", wiki.render_mindmap(topic, &ids, limit));
        }
        "rubric-eval" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki rubric-eval <query> <response> [--context <c>...] [--aspect <name>] [--julia <url>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let response = &args[2];
            let contexts: Vec<String> = args[3..]
                .windows(2)
                .filter(|w| w[0] == "--context")
                .map(|w| w[1].clone())
                .collect();
            let mut wiki = AgentWiki::new();
            if let Some(j_url) = flag_value(&args[3..], "--julia")
                .map(ToString::to_string)
                .or_else(|| env::var("AGENT_WIKI_JULIA_URL").ok())
            {
                wiki.attach_julia_client(JuliaClient::new(j_url));
            }
            if let Some(aspect_name) = flag_value(&args[3..], "--aspect") {
                let spec = AspectCriticSpec {
                    name: aspect_name.to_string(),
                    definition: query.clone(),
                    require_grounded_in_contexts: !contexts.is_empty(),
                    ..AspectCriticSpec::default()
                };
                let v = wiki.evaluate_aspect_critic(response, &contexts, &spec);
                println!(
                    "AspectCritic '{}' [{}]: passed={} score={:.3} — {}",
                    v.aspect, v.source, v.passed, v.score, v.reason
                );
            } else {
                let rep = wiki.evaluate_rubrics_score(
                    query,
                    response,
                    &contexts,
                    &RubricScale::technical_grounding_5(),
                );
                println!(
                    "RubricsScore '{}' [{}]: {}/{} ({}) [norm={:.3}] — {}",
                    rep.rubric_name,
                    rep.source,
                    rep.level_index,
                    rep.max_level,
                    rep.level_label,
                    rep.normalized_score,
                    rep.rationale
                );
            }
        }
        "xmemory" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki xmemory <query> [--budget N] [--agent <a>] [--project <p>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let budget = flag_value(&args[2..], "--budget")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(600);
            let agent = flag_value(&args[2..], "--agent");
            let project = flag_value(&args[2..], "--project");
            let wiki = load_with_local_model(&db_path)?;
            let res = wiki.xmemory_retrieve(
                query,
                project,
                agent,
                now_ts(),
                &XMemoryConfig::default(),
                &XMemoryRetrieveConfig {
                    token_budget: budget,
                    ..XMemoryRetrieveConfig::default()
                },
            );
            println!("{}", res.rendered);
            println!(
                "Stats: themes={}, components={}, expanded_raw={}, U={:.2}->{:.2} [{}], tokens={}, savings={:.1}%",
                res.selected_themes.len(),
                res.selected_components.len(),
                res.expanded_messages.len(),
                res.uncertainty_before_expansion,
                res.uncertainty_after_expansion,
                res.uncertainty_source,
                res.tokens_used,
                res.token_savings_ratio * 100.0
            );
        }
        "memo-ask" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki memo-ask <query> [--turns N] [--witness-url <http://127.0.0.1:8082/v1/chat/completions>] [--agent <a>]"
                );
                process::exit(2);
            }
            let query = &args[1];
            let max_turns = flag_value(&args[2..], "--turns")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3);
            let mut wiki = load_with_local_model(&db_path)?;
            let rep = wiki.memo_interrogate(
                query,
                now_ts(),
                &MemoInterrogateConfig {
                    max_turns,
                    agent_id: flag_value(&args[2..], "--agent").map(ToString::to_string),
                    witness_llm_url: flag_value(&args[2..], "--witness-url")
                        .map(ToString::to_string),
                    ..MemoInterrogateConfig::default()
                },
            );
            println!("{}", rep.witness_brief);
        }
        "memo-export" => {
            let out_path = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from);
            let max_samples = flag_value(&args[1..], "--max")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(200);
            let agent = flag_value(&args[1..], "--agent");
            let wiki = load_or_new(&db_path)?;
            let ds = wiki.export_memo_reflection_qa(max_samples, agent, now_ts());
            if let Some(p) = out_path {
                fs::write(&p, &ds.jsonl)?;
                println!(
                    "Exported {} MeMo 5-stage Reflection-QA ChatML samples to {} (skipped_governance={}, stages={:?})",
                    ds.samples.len(),
                    p.display(),
                    ds.nodes_skipped_governance,
                    ds.stage_counts
                );
            } else {
                print!("{}", ds.jsonl);
            }
        }
        "pageindex-v2" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki pageindex-v2 <file.md> [query] [--max-node-tokens N] [--min-node-tokens N] [--toc-file <toc.txt>] [--julia <url>]"
                );
                process::exit(2);
            }
            let path = PathBuf::from(&args[1]);
            let md = fs::read_to_string(&path)?;
            let title = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Document")
                .to_string();
            let query = args
                .get(2)
                .filter(|a| !a.starts_with("--"))
                .map_or("", String::as_str);
            let cfg = PageIndexConfig {
                max_tokens_per_node: flag_value(&args[2..], "--max-node-tokens")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(600),
                min_tokens_per_node: flag_value(&args[2..], "--min-node-tokens")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(20),
                enable_tree_thinning: true,
                enable_recursive_split: true,
            };
            let (tree, stats) = PageIndexTree::from_markdown_with_config(&title, &md, &cfg);
            println!(
                "PageIndex v2 Built '{}': raw={}, split={}, thinned={}, final={}, physical_pages={}",
                title,
                stats.raw_nodes,
                stats.nodes_split,
                stats.nodes_thinned,
                stats.final_nodes,
                stats.physical_pages_detected
            );
            if let Some(toc_file) = flag_value(&args[2..], "--toc-file") {
                let toc_txt = fs::read_to_string(toc_file)?;
                let tr = tree.verify_toc_and_repair(&toc_txt);
                println!(
                    "ToC Verification: offset={:+}, verified={}, repaired={}, unmatched={}",
                    tr.detected_page_offset,
                    tr.verified_count,
                    tr.repaired_count,
                    tr.unmatched_count
                );
            }
            if query.is_empty() {
                println!("{}", tree.render_toc());
            } else {
                let mut wiki = AgentWiki::new();
                if let Some(j_url) = flag_value(&args[2..], "--julia")
                    .map(ToString::to_string)
                    .or_else(|| env::var("AGENT_WIKI_JULIA_URL").ok())
                {
                    wiki.attach_julia_client(JuliaClient::new(j_url));
                }
                let res = wiki.pageindex_reasoned_search(&tree, query, 4, 800, 16);
                println!("{}", res.base.rendered);
            }
        }
        "extend" => {
            if args.len() < 4 {
                eprintln!("Usage: agent-wiki extend <target_node_id> <title> <body> [--label <l>]");
                process::exit(2);
            }
            let target = NodeId(
                args[1]
                    .strip_prefix('n')
                    .or_else(|| args[1].strip_prefix('N'))
                    .unwrap_or(&args[1])
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let label = flag_value(&args[4..], "--label").unwrap_or("extends");
            let mut wiki = load_or_new(&db_path)?;
            let draft = NodeDraft::new(NodeKind::Fact, &args[2], &args[3], now_ts())
                .with_trust(SourceTrust::AgentObserved, 0.88);
            let out = wiki.extend_memory(target, draft, label, now_ts())?;
            wiki.save(&db_path)?;
            println!(
                "Extended {} with {} via MemoryExtends edge {}",
                out.target_id, out.extension_id, out.edge_id
            );
        }
        "derive" => {
            if args.len() < 4 {
                eprintln!("Usage: agent-wiki derive <src1,src2,...> <title> <body> [--label <l>]");
                process::exit(2);
            }
            let sources: Vec<NodeId> = args[1]
                .split(',')
                .filter_map(|s| {
                    s.trim()
                        .strip_prefix('n')
                        .or_else(|| s.trim().strip_prefix('N'))
                        .unwrap_or(s.trim())
                        .parse::<u64>()
                        .ok()
                        .map(NodeId)
                })
                .collect();
            let label = flag_value(&args[4..], "--label").unwrap_or("derives_from");
            let mut wiki = load_or_new(&db_path)?;
            let draft = NodeDraft::new(NodeKind::Fact, &args[2], &args[3], now_ts())
                .with_trust(SourceTrust::AgentObserved, 0.90);
            let out = wiki.derive_memory(&sources, draft, label, now_ts())?;
            wiki.save(&db_path)?;
            println!(
                "Derived {} from {:?} via Derives edge {} (discounted_prob={:.3})",
                out.derived_id, out.source_ids, out.edge_id, out.discounted_probability
            );
        }
        "forget" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki forget <node_id> [--reason <msg>] [--after <unix_ts>]"
                );
                process::exit(2);
            }
            let nid = NodeId(
                args[1]
                    .strip_prefix('n')
                    .or_else(|| args[1].strip_prefix('N'))
                    .unwrap_or(&args[1])
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let reason = flag_value(&args[2..], "--reason").unwrap_or("soft-forgotten via CLI");
            let mut wiki = load_or_new(&db_path)?;
            if let Some(after) =
                flag_value(&args[2..], "--after").and_then(|s| s.parse::<u64>().ok())
            {
                wiki.schedule_forget_memory(nid, Timestamp(after), reason)?;
                println!("Scheduled soft-forget for {nid} at t={after} ({reason})");
            } else {
                wiki.soft_forget_memory(nid, reason, now_ts())?;
                println!(
                    "Soft-forgotten {nid} ({reason}) — recoverable with `agent-wiki unforget {nid}`"
                );
            }
            wiki.save(&db_path)?;
        }
        "unforget" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki unforget <node_id>");
                process::exit(2);
            }
            let nid = NodeId(
                args[1]
                    .strip_prefix('n')
                    .or_else(|| args[1].strip_prefix('N'))
                    .unwrap_or(&args[1])
                    .parse::<u64>()
                    .unwrap_or(0),
            );
            let mut wiki = load_or_new(&db_path)?;
            let restored = wiki.unforget_memory(nid)?;
            wiki.save(&db_path)?;
            println!("Unforget {nid}: restored={restored}");
        }
        "profile" => {
            let mut wiki = load_or_new(&db_path)?;
            let cfg = StaticDynamicProfileConfig {
                project_scope: flag_value(&args[1..], "--project").map(ToString::to_string),
                agent_id: flag_value(&args[1..], "--agent").map(ToString::to_string),
                dynamic_window_secs: flag_value(&args[1..], "--window")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(agent_wiki_rs::evolve::DEFAULT_DYNAMIC_WINDOW_SECS),
                ..StaticDynamicProfileConfig::default()
            };
            let prof = if args.iter().any(|a| a == "--sync-blocks") {
                let p = wiki.sync_static_dynamic_profile_blocks(now_ts(), &cfg)?;
                wiki.save(&db_path)?;
                p
            } else {
                wiki.static_dynamic_profile(now_ts(), &cfg)
            };
            println!(
                "StaticDynamicProfile ({}): static={} ({} tok), dynamic={} ({} tok)\n{}",
                prof.namespace,
                prof.static_facts.len(),
                prof.static_tokens,
                prof.dynamic_context.len(),
                prof.dynamic_tokens,
                prof.render_combined()
            );
        }
        "faq" => {
            let sub = args.get(1).map_or("list", String::as_str);
            let mut wiki = load_or_new(&db_path)?;
            match sub {
                "upsert" => {
                    if args.len() < 5 {
                        eprintln!(
                            "Usage: agent-wiki faq upsert <id> <question> <answer> [--variants v1|v2] [--project <p>]"
                        );
                        process::exit(2);
                    }
                    let mut entry = FaqEntry::new(&args[2], &args[3], &args[4], now_ts());
                    if let Some(vs) = flag_value(&args[5..], "--variants") {
                        entry = entry.with_variants(vs.split('|'));
                    }
                    if let Some(ps) = flag_value(&args[5..], "--project") {
                        entry = entry.with_project_scope(ps);
                    }
                    let id = wiki.upsert_faq(entry);
                    wiki.save(&db_path)?;
                    println!("Upserted verified FAQ '{id}'");
                }
                "match" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki faq match <query> [--project <p>]");
                        process::exit(2);
                    }
                    let ps = flag_value(&args[3..], "--project");
                    let hits = wiki.match_faq(&args[2], ps, false, 5);
                    if hits.is_empty() {
                        println!("No FAQ matches for '{}'", args[2]);
                    } else {
                        for h in hits {
                            println!(
                                "[{}] score={:.3} short_circuit={} verified={} | Q: {} -> A: {}",
                                h.entry.id,
                                h.score,
                                h.short_circuited,
                                h.entry.verified,
                                h.entry.question,
                                h.entry.answer
                            );
                        }
                    }
                }
                "harvest" => {
                    let min_occ = flag_value(&args[2..], "--min-occ")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(2);
                    let auto_verify = args.iter().any(|a| a == "--verify");
                    let rep = wiki.harvest_faqs(min_occ, auto_verify, now_ts());
                    wiki.save(&db_path)?;
                    println!(
                        "Harvested {} FAQs from {} episodes (skipped_existing={}): {:?}",
                        rep.faqs_harvested,
                        rep.episodes_scanned,
                        rep.skipped_existing,
                        rep.harvested_ids
                    );
                }
                _ => {
                    println!("Stored FAQs ({}):", wiki.store.faqs().len());
                    for e in wiki.store.faqs().entries() {
                        println!(
                            "  [{}] hits={} verified={} Q: {}",
                            e.id, e.hit_count, e.verified, e.question
                        );
                    }
                }
            }
        }
        "rewrite-query" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki rewrite-query <prior_turn1|prior_turn2> <followup_query>"
                );
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let history: Vec<ConversationTurn> = args[1]
                .split('|')
                .map(|t| ConversationTurn::user(t.trim()))
                .collect();
            let res = wiki.rewrite_query(&history, &args[2]);
            println!(
                "Rewritten (changed={}, conf={:.2}, entities={:?}, reasons={:?}):\n  {}",
                res.was_rewritten,
                res.confidence,
                res.resolved_entities,
                res.reasons,
                res.rewritten
            );
        }
        "memorilla-slots" => {
            if args.len() < 2 {
                eprintln!(
                    "Usage: agent-wiki memorilla-slots <query> [--slots 12] [--project <p>] [--agent <a>]"
                );
                process::exit(2);
            }
            let wiki = load_or_new(&db_path)?;
            let cfg = MemorillaConfig {
                num_slots: flag_value(&args[2..], "--slots")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(12),
                project_scope: flag_value(&args[2..], "--project").map(ToString::to_string),
                agent_id: flag_value(&args[2..], "--agent").map(ToString::to_string),
                ..MemorillaConfig::default()
            };
            let pkt = wiki.memorilla_slots(&args[1], now_ts(), &cfg);
            println!(
                "Memorilla K={} slots (compressed={} tok vs top-k={} tok, ratio={:.2}x, bridge_slots={}):\n{}",
                pkt.slots.len(),
                pkt.compressed_tokens,
                pkt.raw_topk_tokens,
                pkt.compression_ratio,
                pkt.multi_hop_bridge_slots,
                pkt.rendered_prompt
            );
        }
        "memorilla-export" => {
            let out_path = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from);
            let ps = flag_value(&args[1..], "--project");
            let wiki = load_or_new(&db_path)?;
            let rep = wiki.export_memorilla_jsonl(&[], now_ts(), ps);
            if let Some(p) = out_path {
                fs::write(&p, &rep.jsonl)?;
                println!(
                    "Exported {} Memorilla node embeddings (dim={}) to {}",
                    rep.node_records,
                    rep.embedding_dim,
                    p.display()
                );
            } else {
                println!("{}", rep.jsonl);
            }
        }
        "daemon" => {
            let sub = args.get(1).map_or("status", String::as_str);
            match sub {
                "start" => {
                    let wiki = load_with_local_model(&db_path)?;
                    let mut cfg = DaemonConfig::new(&db_path);
                    cfg.auth_token = flag_value(&args[2..], "--token").map(ToString::to_string);
                    let handle = start_daemon(wiki, cfg)?;
                    println!(
                        "Warm AgentWiki daemon listening at {} (Ctrl-C to stop)",
                        handle.endpoint().to_uri()
                    );
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(60));
                    }
                }
                "status" => {
                    if let Some(client) = discover_running_daemon(&db_path) {
                        let st = client.stats()?;
                        println!(
                            "Daemon RUNNING: nodes={} edges={} served={} writes={} cache_hits={} uptime={}ms",
                            st.nodes,
                            st.edges,
                            st.requests_served,
                            st.writes_serialized,
                            st.cache_hits,
                            st.uptime_ms
                        );
                    } else {
                        println!("Daemon not running for {}", db_path.display());
                    }
                }
                "query" => {
                    if args.len() < 3 {
                        eprintln!("Usage: agent-wiki daemon query <query> [--top-k 5]");
                        process::exit(2);
                    }
                    let top_k = flag_value(&args[3..], "--top-k")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(5);
                    if let Some(client) = discover_running_daemon(&db_path) {
                        let resp = client.search(&args[2], top_k, now_ts())?;
                        println!("{}", resp.to_json_string());
                    } else {
                        eprintln!("No running daemon found for {}", db_path.display());
                        process::exit(1);
                    }
                }
                "stop" => {
                    if let Some(client) = discover_running_daemon(&db_path) {
                        let _ =
                            client.request(vec![("op", JsonValue::String("shutdown".to_string()))]);
                        println!("Sent shutdown to running daemon");
                    } else {
                        println!("No running daemon found");
                    }
                }
                other => {
                    eprintln!(
                        "Unknown daemon subcommand '{other}' (expected start|status|query|stop)"
                    );
                    process::exit(2);
                }
            }
        }
        "mcp-http" => {
            let bind_str = flag_value(&args[1..], "--bind").unwrap_or("127.0.0.1:7879");
            let bind_addr: std::net::SocketAddr = bind_str.parse().map_err(|e| {
                agent_wiki_rs::error::WikiError::InvalidInput(format!(
                    "invalid --bind '{bind_str}': {e}"
                ))
            })?;
            let profile = flag_value(&args[1..], "--profile")
                .map_or(McpToolProfile::Core, McpToolProfile::parse_str);
            let bearer_token = flag_value(&args[1..], "--token").map(ToString::to_string);
            let wiki = load_with_local_model(&db_path)?;
            serve_mcp_streamable_http_blocking(
                wiki,
                McpHttpConfig {
                    bind_addr,
                    profile,
                    snapshot_path: Some(db_path.clone()),
                    bearer_token,
                },
            )?;
        }
        "pipe" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki pipe '<json_steps_array>' [--agent <a>]");
                process::exit(2);
            }
            let parsed = JsonValue::parse(&args[1])?;
            let steps = parsed.as_array().ok_or_else(|| {
                agent_wiki_rs::error::WikiError::InvalidInput(
                    "pipe argument must be a JSON array of step objects".to_string(),
                )
            })?;
            let agent = flag_value(&args[2..], "--agent");
            let mut wiki = load_with_local_model(&db_path)?;
            let rep = wiki.execute_pipe(steps, agent, now_ts())?;
            println!("{}", rep.to_json().to_json_string());
        }
        "body-slab" => {
            let out_path = args.get(1).filter(|a| !a.starts_with("--")).map_or_else(
                || agent_wiki_rs::io::companion_slab_path(&db_path),
                PathBuf::from,
            );
            let dehydrate = args.iter().any(|a| a == "--dehydrate");
            let mut wiki = load_or_new(&db_path)?;
            let info = if dehydrate {
                wiki.dehydrate_bodies(&out_path, 256)?
            } else {
                wiki.write_body_slab(&out_path)?
            };
            println!(
                "Cold Body Slab '{}': records={} slab={}B raw_bodies={}B ram_freed={}B sha256={}",
                out_path.display(),
                info.records,
                info.slab_bytes,
                info.raw_body_bytes,
                info.ram_bytes_freed,
                &info.sha256_hex[..16]
            );
        }
        "eval-public" => {
            if args.len() < 3 {
                eprintln!(
                    "Usage: agent-wiki eval-public <locomo|longmemeval|memoryagentbench|amabench> <dataset_file> [--no-recognition]"
                );
                process::exit(2);
            }
            let fmt = PublicBenchmarkFormat::parse(&args[1])?;
            let cfg = PublicBenchConfig {
                use_recognition_memory: !args.iter().any(|a| a == "--no-recognition"),
                ..PublicBenchConfig::default()
            };
            let rep = AgentWiki::eval_public_dataset_file(&args[2], fmt, cfg)?;
            println!("{}", rep.to_json().to_json_string());
        }
        "recognition-search" => {
            if args.len() < 2 {
                eprintln!("Usage: agent-wiki recognition-search <query> [--top-k 5]");
                process::exit(2);
            }
            let top_k = flag_value(&args[2..], "--top-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let mut wiki = load_with_local_model(&db_path)?;
            let req = QueryRequest::current(&args[1], now_ts()).with_top_k(top_k);
            let (res, rec) = wiki.search_recognition(&req, RecognitionMemoryConfig::default());
            println!(
                "RecognitionMemory: accepted={} pruned={} julia={}",
                rec.seeds_accepted, rec.seeds_pruned, rec.julia_verified
            );
            for h in &res.ranked {
                let title = wiki.store.node(h.node_id).map_or("", |n| n.title.as_str());
                println!(
                    "  [{}] score={:.3} (ppr={:.3}) {}",
                    h.node_id.raw(),
                    h.score,
                    h.ppr_score,
                    title
                );
            }
        }
        "mcp" => {
            let profile = flag_value(&args[1..], "--profile")
                .map_or_else(McpToolProfile::from_env, McpToolProfile::parse_str);
            let mut wiki = load_with_local_model(&db_path)?;
            run_mcp_stdio_with_profile(
                &mut wiki.store,
                &mut wiki.engine,
                &mut wiki.sync_manifest,
                Some(&db_path),
                profile,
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
    if path.exists() || wal_path_for(path).exists() {
        AgentWiki::load(path)
    } else {
        Ok(AgentWiki::new())
    }
}

fn load_with_local_model(path: &PathBuf) -> agent_wiki_rs::error::Result<AgentWiki> {
    let mut wiki = load_or_new(path)?;
    let _ = wiki.auto_attach_env_models(path);
    Ok(wiki)
}

fn now_ts() -> Timestamp {
    Timestamp(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    )
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn print_usage() {
    println!(
        "agent-wiki: Bi-Temporal Hypergraph Knowledge & Self-Improvement Engine\n\n\
         COMMANDS:\n  \
           init                                                      Create an empty store\n  \
           setup <claude|codex|opencode|cursor> [--model <m2v4|dir>] One-command workspace sync + 4-bit .rq4 cache + harness hooks/MCP/skills setup\n  \
           doctor [--dir <workspace>]                                7-point operational health check (store, WAL, 4-bit .rq4, Shield, Lint, Drift, DOX)\n  \
           sync [dir]                                                Parallel pure-std ingest (Markdown + 8-lang code w/ bodies + SQL + CI + OpenAPI + .ipynb)\n  \
           ingest-transcript <file>                                  Extract bi-temporal claims & causal links from transcript\n  \
           retain <kind> <title> <body> [--wal] [--sanitize] [--immutable] [--category <c>] Retain a node with optional WAL, privacy, immutable lock & category\n  \
           upsert <kind> <title> <body> [--target <id>] [--delete] [--immutable]  Idempotent mem0-style ADD/UPDATE/DELETE/NOOP upsert with immutable guard\n  \
           history <node_id>                                         Inspect chronological version lineage & line-level diff trail for a node\n  \
           branch <list|fork|checkout|diff|merge|cherry-pick|delete> Git-style copy-on-write memory branching & 3-way epistemic AGM merge\n  \
           co-access <stats|promote [--min-count N] [--min-pmi F]>   Promote PMI-normalized recurring co-accessed pairs into CoAccessed edges\n  \
           consolidate [--enqueue <node_id>]                         Enqueue or drain O(Q) write-time near-duplicate/conflict ConsolidationQueue\n  \
           category <list|add <name> <kw1,kw2>>                      Register persisted custom domain categories for zero-LLM auto-classification\n  \
           export-schema <schema.json> [--agent <a>]                 Declarative schema-driven structured JSON export with ACL/TTL/Signet filters\n  \
           events [--limit N] [--sink <events.jsonl>]                Inspect reactive MemoryEventBus NDJSON lifecycle audit events\n  \
           certify <node_id> --id <id> [--reviewer <r>] [--key <k>]  Signet SHACL + RFC 8785 JCS + RFC 8032 Ed25519 + PROV-O + persisted RFC 6962 log\n  \
           verify-cert <logical_id> [--pubkey <hex>] [--key <k>]     Verify persisted Signet Ed25519/HMAC publication, digest, Merkle proof & revocation\n  \
           revoke <node_id> --id <id> --reason <msg> [--key <k>]     Instant Signet kill-switch revocation cascade (archives node + persisted RFC 6962 event)\n  \
           audit-log                                                 Verify persisted EvolutionLedger chain & RFC 6962 Merkle transparency checkpoints\n  \
           distill (<json>|--episode N|--jsonl <f>) [--student-cmd]  Live k-of-n clean-room Skill-Distill loop + JSONL/episode extractor + leak guard\n  \
           redact <file_or_text>                                     Write-time <private> block & credential/secret scrubber before persistence\n  \
           timeline <node_id> [--before N] [--after N] [--agent <a>] Chronological neighborhood timeline via NextPassage & tx_from with ACL/TTL isolation\n  \
           get <node_id...> [--agent <a>] [--project <p>]            Step-3 batch L2 node hydration with Signet provenance, neighbors & ACL/TTL checks\n  \
           wal-status                                                Inspect snapshot + companion append-only WAL status & pending records\n  \
           compact-wal                                               Atomically fold pending WAL records into a fresh v5 JSON snapshot\n  \
           watch [dir] [--once] [--ticks N] [--interval-ms N]        Real-time polling filesystem watcher (incremental sync + Shield + Drift + DOX)\n  \
           live-ab <tasks.json> --cmd-a <cmd> --cmd-b <cmd> [--json] Live paired CLI A/B harness with Exact McNemar + Bootstrap CI + token savings\n  \
           ingest-dataset <locomo|longmemeval|swebench> <file>       Ingest external LoCoMo/LongMemEval/SWE-bench datasets (--eval for QA score)\n  \
           block <list|get|create|append|replace|rethink|pin|unpin>  Manage bounded pinned Core Memory & Shared Multi-Agent CAS Blocks (Letta)\n  \
           vfs <ls|tree|cat|grep|find> [wiki://...]                  Browse wiki:// Virtual Context FS or run Directory Recursive Retrieval (OpenViking)\n  \
           ontology <load|show|expand> [...]                         Load/inspect Cognee-style domain ontology (is_a closure + Lint Check #11)\n  \
           ask <query> [--budget N] [--agent <id>]                   Intent-driven Auto-Router (Direct/Temporal/Procedural/DeepResearch/Impact/VFS)\n  \
           plan-ask <query> [--budget N] [--agent <id>]              Composite multi-scope TypedQuery planner (Resource + Memory + Skill VFS scopes)\n  \
           resolve-entities                                          Zero-LLM deterministic entity resolution & alias canonicalization (WAL <-> Write-Ahead Log)\n  \
           auto-tune [--apply]                                       Zero-LLM corpus auto-tuner (hub stopwords, ontology hierarchy, aliases & profile)\n  \
           session-commit <id> <file> [--project <p>] [--diff-out]   Two-phase session archive + ov_wm_v2 compression + 6-category memory_diff.json\n  \
           cube <export|inspect|mount|sweep-ttl> [...]               Governed portable .memcube.json containers with RBAC ACL, TTL & checksum (MemOS)\n  \
           prefetch <node_ids...> [--pin] [--agent <id>]             MemScheduler 2nd-order Markov predictive next-turn working-memory prefetch\n  \
           ledger <list|verify|approve|reject|rollback> [id]         Inspect cryptographic Evolution Ledger, approve/reject queue, or selectively rollback\n  \
           user-model <show|observe <slot> <stmt>> [--env]           Inspect or update Subjective-Logic Dialectic User & Environment Model blocks\n  \
           sleep-cycle [--project <p>] [--require-approval]          Run unified 6-phase Sleep-Time Compute self-improvement & consolidation cycle\n  \
           session-search <query> [top_k] [--success-only]           Sub-millisecond cross-session search across past episodes & observations.jsonl\n  \
           ingest-doc <file> [--title <t>] [--tags a,b]              Contextual chunker + zero-LLM Passage<->Entity bipartite Tri-Graph ingestion\n  \
           graph-rag <query> [--mode auto|local|global|dual|drift]   Hybrid Graph+RAG (Attributed Communities + PCST bridges + PathRAG chains + HNSW)\n  \
           memr3 <query> [--rounds N]                                MemR3 reflective evidence-gap controller & in-domain cousin-entity abstention\n  \
           pageindex <file.md> [query] [--budget N]                  PageIndex vectorless hierarchical ToC document tree retrieval\n  \
           model2vec-quantize <hf_dir> <out.m2v4>                    Quantize HuggingFace Model2Vec .safetensors into compact 4-bit .m2v4 cache\n  \
           model2vec-pack <model|m2v4> <query> [budget]              Hybrid 4-bit Model2Vec + Extended RaBitQ-4bit HNSW + Hypergraph packing\n  \
           communities [--agent <id>] [--limit N]                    Inspect 2-level Attributed Community Hierarchy & zero-LLM extractive reports\n  \
           search <query> [top_k] [--filter <expr>] [--max-per-source N] [--soft-project <f>] [--show-expired] [--show-forgotten] [--min-score F] [--criteria <expr>] Cognitive-spectral search\n  \
           convert <file> [--out <out.md>] [--ingest]                Convert .docx/.xlsx/.pptx/.pdf/.html/.csv/.eml/.epub/.zip via pure-std MarkItDown\n  \
           leann-build [--out <path.leann>]                          Build zero-vector LEANN High-Degree-Pruned CSR index (>90% storage reduction)\n  \
           leann-search <query> [top_k] [--filter <expr>]            Run LEANN Two-Level AQ->EQ search with batched on-the-fly recomputation\n  \
           tq-build [--bits 2|4] [--out <path.tq>]                   Build TurboQuant 2/4-bit Lloyd-Max + 1-bit QJL unbiased Byte-LUT vector index\n  \
           tq-search <query> [top_k] [--bits 2|4] [--filter <expr>]  Run pre-filtered TurboQuant Byte-LUT search with 100% quantization recall\n  \
           spof                                                      Run Tarjan Articulation Points, Bridges, Dominator choke-points & SCC cycle-breakers\n  \
           why-connected <from_id> <to_id> [--directed]              Find shortest highest-trust provenance path via Bidirectional Dijkstra\n  \
           motif <dsl> [--limit N]                                   Run VF2 typed subgraph isomorphism motif query (positive & forbidden edges)\n  \
           ast-grep <pattern> [dir] [--inside <kind>] [--ext <ext>]  Run pure-std polyglot structural CST search ($VAR, $$$, inside/has/follows/precedes)\n  \
           goto-def <file> <symbol> [dir]                            File-incremental Stack-Graph push/pop scope goto-definition (zero LSP)\n  \
           find-refs <symbol> [dir]                                  File-incremental Stack-Graph disambiguated find-references (zero LSP)\n  \
           merkle-diff [dir]                                         Compute bottom-up Merkle directory hash tree and O(changed) subtree diff\n  \
           pack <query> [token_budget] [--cache-aligned]             Pack L0/L1/L2 context (optional Headroom KV-CacheAligner)\n  \
           compress <file> [--max-tokens N] [--query <focus>]        SmartCrusher JSON/log/code compressor + reversible CCR cache\n  \
           ccr-get <ccr_key> [--filter <text>]                       Reversibly recover original payload from CCR hash store\n  \
           dox <compile|resolve|verify> [...]                        Hierarchical AGENTS.md DOX contracts & compliance gate\n  \
           okf-export [dir] [--name <title>] [--viz]                 Export Git-native Google Cloud OKF v0.3 knowledge bundle (+ optional interactive viz.html)\n  \
           okf-attest <audit|attest|downgrade> [...]                 Audit OKF v0.3 trust tiers, verify Attested Computation receipts, or apply edit downgrade\n  \
           chart <question> --files f1,f2 [--details <d>] [--symbols s] Pin hash-verified navigational codebase chart (capn-hook, Git-worktree portable)\n  \
           chart-ask <query> [--dir <root>] [--symbol-intact]        Recall verified hash-pinned charts (auto-invalidates on file edit, auto-restores on revert)\n  \
           chart-prune [--dir <root>]                                Prune stale navigational charts whose backing files no longer match\n  \
           align-request <request.json> [--live-tail N]              Apply headroom Tool-Schema CacheAligner + Live-Zone-Only tool-output compression\n  \
           proxy [--port 8787] [--upstream http://127.0.0.1:11434] [--inject-memory] [--capture-turns] Transparent HTTP/1.1 LLM context & Memory Router proxy\n  \
           lifecycle [--no-pin]                                      Run MemOS 3-tier MemLifecycle sweep (WorkingL1 <-> LongTermL2 <-> ActivationL3 + L3 pin)\n  \
           mem-read <file_or_text> [--title <t>] [--tier <tier>]     Unified multi-modal MemReader front door (redact -> SmartCrusher -> upsert -> queue)\n  \
           lineage <node_id_or_source_path>                          CocoInsight reverse/forward incremental dataflow lineage & delete-impact inspector\n  \
           split <file> [--max-chars N] [--overlap N]                CocoIndex syntax-aware SplitRecursively CstTree code & prose chunker\n  \
           nodeset <list|add <id> <s1,s2>|members <set>>             Cognee materialized graph NodeSets (EdgeKind::BelongsToSet) & membership scoping\n  \
           datapoint <type> <title> --fields k=v [--index f1,f2]     Cognee typed DataPoint retention with field-selective BM25+/trigram indexing\n  \
           memify [--min-occ N]                                      Cognee memify/improve() enrichment distilling CodingRules & pruning weak paths\n  \
           memfs <push|pull|prompt> <dir> [--git] [--agent-edited]   Letta bi-directional Git-backed MemFS context repository (system/ vs reference/)\n  \
           af <export|inspect|import> <file.af> [--name <agent>]     Letta open-standard SHA-256 .af (Agent File) whole-agent serialization\n  \
           lsp [--root <dir>]                                        IWE-inspired pure-std Wiki LSP 3.17 stdio server (def, refs, hover, completion, actions)\n  \
           squash <node_id> [--depth N] [--max-tokens N]             IWE-inspired cycle-safe heading-shifted graph squash into one linear Markdown doc\n  \
           refactor <extract|inline|normalize> ...                   IWE-inspired structural Markdown refactoring & workspace link/heading normalization\n  \
           export-dot [--max-nodes N] [--out <graph.dot>]            Export active hypergraph to deterministic Graphviz DOT syntax\n  \
           canvas <session_id> [--goal <g>] [--summary <s>]          TencentDB-inspired symbolic Mermaid Working Canvas with CCR raw-log offloading\n  \
           team <list|create|add-member|share-set|bind|equipped|drill> Enterprise Team RBAC, Fixed Asset Bindings & 4-layer pyramid drill-down\n  \
           forest <query> [--top-docs N] [--top-k N] [--budget N]    OpenKB-inspired multi-document PageIndexForest two-stage beam-pruned tree search\n  \
           compile-source <title> <file_or_text> [--loc <path>]      OpenKB-inspired incremental cross-page wiki synthesis & contradiction flagging\n  \
           skill-factory <topic_or_nodeset> [--title <t>] [--set <n>] OpenKB-inspired Knowledge-to-Skill Factory (zero-episode SHACL/Shield SKILL.md)\n  \
           save-bin [out.awbin]                                      Save compact SHA-256-checksummed pure-std .awbin binary snapshot (incl. canvases)\n  \
           load-bin <file.awbin> [--export-json <out.json>]          Verify SHA-256 and load .awbin binary snapshot (rejects bit-rot/tampering)\n  \
           poem <list|issue|verify|audit> [...]                      Anti-FARMA Proof-of-Execution Memory (Ed25519 + RFC 6962 Merkle execution receipts)\n  \
           mind-guard <root_intent> [--top-k N] [--min-align F]      MIND intent-aware read-time memory injection & FARMA screening\n  \
           prospective [node_id] [--max-triggers N]                  Kumiho prospective indexing synthesizing future-scenario trigger cues\n  \
           jit-ask <query> [--budget N] [--threshold F]              JAM hybrid AOT + Just-In-Time PageIndexForest + CCR retrieval fallback\n  \
           memskill [--domain <d>] [--query <q>] [--expect <id>]     MemSkill Pareto-gated evolution of domain memory-management policies\n  \
           decision <list|record|link|precedents|trace|allen> [...]  Semantica Decision Intelligence, causal traces & 13-relation Allen algebra\n  \
           datalog <rules_or_file> [--query <pred>]                  Semantica pure-std semi-naive recursive Datalog engine + proof trees\n  \
           edge-assert <subj> <label> <obj> [--kind <k>]             Graphiti exclusive edge assertion with automatic temporal invalid_at\n  \
           facets <query> [--fields kind,project] [--group-by <f>]   pgContext single-pass faceted aggregations, Group-By & focal/recipe search\n  \
           scroll <query> [--cursor <tok>] [--page-size N]           pgContext deterministic keyset-cursor pagination with focal/recipe reranking\n  \
           exact-search <query> [--metric cosine|l2|ip|l1]           pgContext two-phase exact FP32 + live ACL/TTL/Signet verification over HNSW\n  \
           semantic-layer <status|ingest-ddl|compile|add-metric|join-plan> NVIDIA/auto-ontology relational semantic catalog & Steiner SQL join planner\n  \
           check-answerable <query> [--concepts c1,c2]               NVIDIA/auto-ontology pre-execution Schema Answerability Gate\n  \
           mental-model <list|compile|read|refresh> [...]            Hindsight O(1) standing MentalModels & CARA epistemic DispositionProfiles\n  \
           causal-chains <node_id> [--to <id>] [--depth N]           graphrag-rs Allen-13 temporal-consistent causal chain analyzer & symbolic anchors\n  \
           extract-template <list|<name|yaml> <title> <file>>        Hyper-Extract zero-LLM YAML n-ary hyperedge & spatial domain extractor\n  \
           spatial-search <query> [--lat F --lon F --radius-km F]    Hyper-Extract Haversine radius, bbox & hierarchical region/zone search\n  \
           embed-presets                                             List curated 2025-2026 low-RAM llama.cpp/Ollama embedding presets + Julia-1\n  \
           embed-index <url> [--preset <p>] [--dim N] [--batch N]    Batch-index store via asymmetric llama.cpp/Ollama server into .rq4 RaBitQ-4bit\n  \
           embed-search <query> --url <url> [--preset <p>] [--julia] Hybrid asymmetric dense + BM25+ + Hypergraph search with optional Julia-1 rerank\n  \
           julia-decide <intent|safety|sufficiency|rerank> <text>    Invoke SupersonicLabs/Julia-1 (/v1/systemone + /v1/rerank) System-1 sidecar\n  \
           modal-extract <file.md> [--title <t>] [--parent <id>]     RAG-Anything structural table/LaTeX/diagram/figure modal extraction\n  \
           rewoo <query> [--agent <a>] [--pseudo-hyde] [--mindmap]   Kotaemon ReWOO pre-planned DAG execution + Pseudo-HyDE + MindMap\n  \
           verify-citations <text_or_file> [--agent <a>]             Kotaemon + R2R verbatim sentence-span citation aligner & ghost-citation guard\n  \
           mindmap [topic] [--limit N]                               Render deterministic hierarchical Mermaid mindmap around topic\n  \
           rubric-eval <query> <response> [--context <c>] [--julia]  Ragas 1..5 RubricsScore & AspectCritic (native Julia-1 /v1/systemone acceleration)\n  \
           xmemory <query> [--budget N] [--agent <a>] [--project]    xMemory 4-tier Decouple->Aggregate hierarchy & uncertainty-gated top-down retrieval\n  \
           memo-ask <query> [--turns N] [--witness-url <url>]        MIT MeMo 3-turn Detective Witness Interrogation (distractor-immune witness brief)\n  \
           memo-export [out.jsonl] [--max N] [--agent <a>]           Compile 5-stage MeMo Reflection-QA ChatML SFT dataset from clean hypergraph\n  \
           pageindex-v2 <file.md> [query] [--toc-file <f>] [--julia] PageIndex v2 (split oversized, thin stubs, PDF ToC offset repair & MCTS search)\n  \
           extend <node_id> <title> <body> [--label <l>]             Supermemory non-destructive MemoryExtends enrichment without superseding target\n  \
           derive <src1,src2> <title> <body> [--label <l>]           Supermemory Derives inference with conservative Subjective Logic discounting\n  \
           forget <node_id> [--reason <msg>] [--after <ts>]          Supermemory auditable soft-forget / scheduled forgetAfter (recoverable via unforget)\n  \
           unforget <node_id>                                        Restore a soft-forgotten or forget-scheduled memory back to active visibility\n  \
           profile [--project <p>] [--agent <a>] [--sync-blocks]     Supermemory dual Static vs Dynamic always-on context profile\n  \
           faq <list|upsert|match|harvest> [...]                     QAnything first-class direct-hit FAQ registry & episode auto-harvest\n  \
           rewrite-query <turn1|turn2> <followup>                    QAnything zero-LLM conversation-aware standalone query rewriter\n  \
           memorilla-slots <query> [--slots 12] [--project <p>]      Memorilla query-conditioned K-slot orthogonal cross-attention bottleneck\n  \
           memorilla-export [out.jsonl] [--project <p>]              Export active node embeddings + FactKG triples in Memorilla JSONL format\n  \
           okf-validate <bundle_dir>                                 Validate OKF v0.3 conformance (type, index.md, links, URIs)\n  \
           okf-import <bundle_dir>                                   Import OKF v0.3 bundle preserving resources & custom keys\n  \
           research <query> [--file-back] [budget]                   Run 3-pass DeepResearch with file:line citations & Mermaid\n  \
           file-back <title> <query> <synthesis>                     File a grounded synthesis back into the wiki\n  \
           lint                                                      Run 10-check structural, security, drift & DOX linter\n  \
           drift [--attach-edges]                                    Run Three-Stream Doc-vs-Code drift detector\n  \
           shield [--quarantine]                                     Run AgentShield prompt-injection & secret scanner\n  \
           instinct <observe|list|evolve> [...]                      Manage project-scoped & global atomic instincts\n  \
           skill-opt <skill_id> [--epochs N] [--lr N] [--stage]      Run SkillOpt bounded text-space skill optimizer + tabu buffer\n  \
           ab-eval <paired.json> [--require-sig]                     Run Exact McNemar + Bootstrap 95% CI paired A/B gate\n  \
           sleep [--harvest <dir>] [--project <name>]                Run offline SkillOpt-Sleep session harvest + dream + evolve\n  \
           adopt <run_id> [--workspace <dir>] [--force]              Atomically backup and adopt a staged proposal\n  \
           rollback <run_id> [--workspace <dir>]                     Restore exact pre-adoption live workspace files\n  \
           package-skills [out_dir] [--target claude|codex|cursor|opencode|llms-txt|all] Compile drop-in multi-harness skills + Router Skill\n  \
           hook <session-start|observe|pre-compact|session-end>      Run deterministic harness lifecycle hooks\n  \
           install-hooks <claude|codex|opencode> [project_id]        Generate ready-to-use harness hook JSON config\n  \
           eval <wiki_eval.json>                                     Run declarative knowledge & skill CI eval suite\n  \
           generate-eval [--count N] [--out <wiki_eval.json>]        Synthesize zero-LLM 4-archetype wiki_eval.json via OverlapScoreBuilder & communities\n  \
           eval-ragas [--count N] [--top-k N]                        Run pure-std Ragas RAG Triad evaluation over synthesized hypergraph testset\n  \
           critic <text_or_file> [--cited n1,n2,...]                 Verify atomic-claim Faithfulness against cited evidence & active ClaimKey beliefs\n  \
           logic-query <query> [--budget N] [--agent <id>]           Run ROGRAG symbolic LogicForm hypergraph query with cached Graph+RAG fallback\n  \
           topology                                                  Inspect Tarjan SCC cycles, entry points, C4 layers & design patterns\n  \
           impact [--git [dir] | <file_or_symbol>...]                Compute reverse-dependency blast radius (code + docs + skills)\n  \
           dream                                                     Run offline Dream consolidation & MDL workflow mining\n  \
           compile-wiki [dir] [concise|comprehensive] [--static-site] Compile C4 + bottom-up atlas (drift, how-to guides, llms.txt, static HTML)\n  \
           serve [port]                                              Launch local HTTP web viewer (default 127.0.0.1:7878)\n  \
           export-wiki [dir]                                         Export raw Karpathy Markdown + SKILL.md mirror\n  \
           daemon <start|status|query|stop> [--token <t>]             Warm local Unix-socket/loopback daemon (42-62 us RTT, >450x faster than cold CLI)\n  \
           mcp-http [--bind 127.0.0.1:7879] [--profile core|dev|full] MCP 2025-2026 Streamable HTTP server (/mcp POST + SSE + Mcp-Session-Id + wiki:// Resources)\n  \
           pipe '<json_steps_array>' [--agent <a>]                    Code-Mode multi-step in-process query pipeline (search|filter|expand|causal|pack|project)\n  \
           body-slab [out.awslab] [--dehydrate]                       Random-access cold L2 body slab (-98.8% RAM, O(1) seek + SHA-256 tamper guard)\n  \
           eval-public <locomo|longmemeval|memoryagentbench|amabench> <file> Standardized public benchmark runner (Token-F1, Recall@K, Abstention, Causal)\n  \
           recognition-search <query> [--top-k 5]                     HippoRAG 2 Recognition-Memory pre-PPR seed-pruned retrieval\n  \
           mcp [--profile core|dev|full]                             Run stdio MCP JSON-RPC 2.0 server (12 Core / 24 Dev / 131 Full tools + wiki:// Resources + wiki_pipe)\n\n\
         Run `forge run --release --bin agent-wiki-bench` for the 50-track benchmark suite."
    );
}
