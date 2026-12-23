//! CLI runner for the 50-track `agent_wiki_rs` benchmark suite.

use agent_wiki_rs::bench::run_all_benchmarks;
use agent_wiki_rs::retrieval::RetrievalWeights;

fn main() {
    let summary = run_all_benchmarks(
        RetrievalWeights::default(),
        "AgentWiki v0.26.0 (Runtime/MCP Leap + 2026 Frontier)",
    );

    println!("================================================================================");
    println!("             AGENT_WIKI_RS — 50-TRACK COMPARATIVE BENCHMARK SUITE               ");
    println!("================================================================================\n");

    println!("TRACK 1: Multi-Hop Associative, N-ary Hyperedge & Supersession-Forward Retrieval");
    println!(
        "{:<34} {:>9} {:>8} {:>9} {:>10} {:>9}",
        "System", "Recall@5", "MRR", "NDCG@10", "3-HopHit", "Clean%"
    );
    println!("{}", "-".repeat(84));
    for r in &summary.track1_multihop {
        println!(
            "{:<34} {:>8.1}% {:>8.3} {:>9.3} {:>9.1}% {:>8.1}%",
            r.system,
            r.recall_at_5 * 100.0,
            r.mrr,
            r.ndcg_at_10,
            r.three_hop_hit * 100.0,
            r.clean_rate * 100.0
        );
    }

    println!("\nTRACK 2: Bi-Temporal Truth, Historical Time-Travel, Anti-Poison & Conflict F1");
    println!(
        "{:<34} {:>10} {:>11} {:>10} {:>12}",
        "System", "CurAcc%", "StaleSupp%", "HistAcc%", "ConflictF1"
    );
    println!("{}", "-".repeat(84));
    for r in &summary.track2_temporal {
        println!(
            "{:<34} {:>9.1}% {:>10.1}% {:>9.1}% {:>12.3}",
            r.system,
            r.current_acc * 100.0,
            r.stale_suppression * 100.0,
            r.historical_acc * 100.0,
            r.conflict_f1
        );
    }

    println!("\nTRACK 3: Token-Budgeted Multi-Resolution Context Packing (260 / 400 / 580t)");
    println!(
        "{:<34} {:>11} {:>11} {:>12} {:>10}",
        "System", "AspectCov%", "RedundRatio", "Asp/100tok", "BudgetUtil"
    );
    println!("{}", "-".repeat(84));
    for r in &summary.track3_packing {
        println!(
            "{:<34} {:>10.1}% {:>11.3} {:>12.3} {:>9.1}%",
            r.system,
            r.aspect_coverage * 100.0,
            r.redundancy_ratio,
            r.aspects_per_100t,
            r.budget_util * 100.0
        );
    }

    println!("\nTRACK 4: Non-Stationary Skill & Workflow Routing Under Mid-Stream Regime Drift");
    println!(
        "{:<34} {:>10} {:>11} {:>10} {:>11}",
        "System", "SuccAll%", "PostDrift%", "Regret(↓)", "AdaptLag(↓)"
    );
    println!("{}", "-".repeat(84));
    for r in &summary.track4_bandit {
        println!(
            "{:<34} {:>9.1}% {:>10.1}% {:>10.2} {:>10.1}ep",
            r.system,
            r.overall_success * 100.0,
            r.post_drift_success * 100.0,
            r.cumulative_regret,
            r.adaptation_lag
        );
    }

    let c4b = &summary.track4b_contextual;
    println!(
        "  Track 4B Context-Conditional & Pitfall Guard: postgres={:.0}% | sqlite={:.0}% | pitfall_suppressed={}",
        c4b.postgres_acc * 100.0,
        c4b.sqlite_acc * 100.0,
        c4b.pitfall_suppressed
    );

    let s5 = &summary.track5_self_improve;
    println!("\nTRACK 5: Closed-Loop Self-Improvement, Dream Consolidation & Pareto Gate");
    println!("{}", "-".repeat(84));
    println!(
        "  Held-out composite:   {:.3} -> {:.3} ({:+.3})",
        s5.before_held_out,
        s5.after_held_out,
        s5.after_held_out - s5.before_held_out
    );
    println!(
        "  Dream deduplication:  {} duplicates merged ({} active tokens freed)",
        s5.duplicates_merged, s5.tokens_compacted
    );
    println!(
        "  Broken skills pruned: {}/2 | MDL workflows induced: {}/2 | Promoted: {} | Harmful Rejected: {}/1",
        s5.broken_skills_pruned,
        s5.workflows_induced,
        s5.candidates_promoted,
        s5.harmful_candidates_rejected
    );
    println!("  Bilevel meta-tuning:  accepted={}", s5.meta_tune_accepted);

    println!("\nTRACK 6: Systems Scaling & Sub-Millisecond Query Latency (Release Mode)");
    println!(
        "{:>8} {:>9} {:>13} {:>13} {:>13} {:>12}",
        "Nodes", "Edges", "Search p50", "Search p95", "Pack p50", "Dream ms"
    );
    println!("{}", "-".repeat(84));
    for r in &summary.track6_latency {
        println!(
            "{:>8} {:>9} {:>10} µs {:>10} µs {:>10} µs {:>10.2} ms",
            r.nodes, r.edges, r.search_p50_us, r.search_p95_us, r.pack_p50_us, r.dream_ms
        );
    }

    println!(
        "\nTRACK 7: Auto-Ingested Multi-Session Transcripts, Pure Synonyms & Abstention Safety"
    );
    println!(
        "{:<36} {:>11} {:>11} {:>11} {:>11}",
        "System", "SessTemp%", "SynRec@3%", "CrossHop%", "Abstain%"
    );
    println!("{}", "-".repeat(84));
    for r in &summary.track7_transcript {
        println!(
            "{:<36} {:>10.1}% {:>10.1}% {:>10.1}% {:>10.1}%",
            r.system,
            r.session_temporal_acc * 100.0,
            r.synonym_recall_at_3 * 100.0,
            r.cross_session_hop_acc * 100.0,
            r.abstention_acc * 100.0
        );
    }

    let w8 = &summary.track8_workspace;
    println!("\nTRACK 8: Real Workspace Sync (AGENTS.md + SKILL.md + [[Wikilinks]] + Resync)");
    println!("{}", "-".repeat(84));
    println!(
        "  Cold sync: {} files in {:.2} ms | Claims: {} | Auto-wired edges: {}",
        w8.files_synced, w8.cold_sync_ms, w8.claims_extracted, w8.edges_wired
    );
    println!(
        "  Incremental no-op skip: {}/{} files in {:.2} ms | Bandit preserved on edit: {}",
        w8.incremental_skipped, w8.files_synced, w8.inc_sync_ms, w8.bandit_preserved_on_resync
    );
    println!(
        "  End-to-end synced repository QA accuracy: {:.1}%",
        w8.repo_qa_acc * 100.0
    );

    let t9 = &summary.track9_code_lint;
    println!("\nTRACK 9: Polyglot Code Sync (file:line), 5-Check Lint & Compounding File-Back");
    println!("{}", "-".repeat(84));
    println!(
        "  Code sync: {} source files, {} symbols | Exact file:line citation Acc: {:.1}% | Cross-hop: {:.1}%",
        t9.code_files_synced,
        t9.symbols_extracted,
        t9.code_citation_acc * 100.0,
        t9.cross_code_doc_hop_acc * 100.0
    );
    println!(
        "  5-Check Lint: {}/5 defect classes caught | Clean-graph precision: {:.1}% | AGM Cascade Stale: {}",
        t9.lint_checks_detected,
        t9.lint_clean_precision * 100.0,
        t9.cascading_stale_caught
    );
    println!(
        "  Compounding File-Back MRR lift: {:.3} -> {:.3} ({:+.3})",
        t9.file_back_mrr_before,
        t9.file_back_mrr_after,
        t9.file_back_mrr_after - t9.file_back_mrr_before
    );

    let t10 = &summary.track10_deep_research;
    println!("\nTRACK 10: 3-Pass DeepResearch vs Single-Shot, Mermaid Validity & compile-wiki");
    println!("{}", "-".repeat(84));
    println!(
        "  Evidence Completeness: Single-Shot {:.1}% -> 3-Pass DeepResearch {:.1}% ({:+.1}%)",
        t10.single_shot_completeness * 100.0,
        t10.deep_research_completeness * 100.0,
        (t10.deep_research_completeness - t10.single_shot_completeness) * 100.0
    );
    println!(
        "  Pitfall Recall: Single-Shot {:.1}% -> DeepResearch {:.1}% | file:line Citation Cov: {:.1}%",
        t10.single_shot_pitfall_recall * 100.0,
        t10.deep_research_pitfall_recall * 100.0,
        t10.citation_coverage * 100.0
    );
    println!(
        "  Mermaid Syntax Valid: {:.1}% ({} diagrams) | compile-wiki: Concise {:.2}ms / Comp {:.2}ms ({} pages)",
        t10.mermaid_valid_rate * 100.0,
        t10.mermaid_diagrams_checked,
        t10.compile_concise_ms,
        t10.compile_comprehensive_ms,
        t10.compiled_pages
    );

    let t11 = &summary.track11_topology_impact;
    println!(
        "\nTRACK 11: CodeWiki Call-Graph, Tarjan SCC Cycles, Entry Points & Blast-Radius Impact"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Calls/Extends wired: {} | Entry/Leaf Acc: {:.1}% | SCC Cycle F1: {:.3} | Bottom-Up Valid: {}",
        t11.calls_and_extends_wired,
        t11.entry_leaf_acc * 100.0,
        t11.cycle_detection_f1,
        t11.bottom_up_order_valid
    );
    println!(
        "  Blast-Radius Impact (code + wiki + SKILL.md): Recall {:.1}% | Precision {:.1}%",
        t11.blast_radius_recall * 100.0,
        t11.blast_radius_precision * 100.0
    );

    let t12 = &summary.track12_c4_codewiki;
    println!(
        "\nTRACK 12: Litho C4 Atlas, Boundaries, SQL ER, Sequence Diagrams & Static HTML Site"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Boundaries detected: {} | SQL tables: {} | Subsystems synthesized: {} | 6-Dim Rubric: {:.1}%",
        t12.boundaries_detected,
        t12.sql_tables_extracted,
        t12.subsystems_synthesized,
        t12.rubric_score * 100.0
    );
    println!(
        "  Multimodal Mermaid Valid (C4 + Sequence + ER): {:.1}% | Static HTML site: {:.2}ms ({} entries)",
        t12.multimodal_mermaid_valid_rate * 100.0,
        t12.static_site_ms,
        t12.static_site_entries
    );

    let t13 = &summary.track13_ecc_shield;
    println!(
        "\nTRACK 13: ECC Project-Scoped Instincts, Decay, AgentShield & PreCompact Continuity"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Cross-Project Leakage: {:.1}% | Global Promo Acc: {:.1}% | Decay Pruned: {} | Skills Evolved: {}",
        t13.cross_project_leakage * 100.0,
        t13.global_promotion_acc * 100.0,
        t13.decay_prune_verified,
        t13.skills_evolved
    );
    println!(
        "  AgentShield Threat F1: {:.3} | Poisoned Skill Blocked: {} | PreCompact Rank-1 Recall: {:.1}%",
        t13.shield_detection_f1,
        t13.poisoned_skill_blocked,
        t13.pre_compact_recall * 100.0
    );

    let t14 = &summary.track14_ops_eval;
    println!(
        "\nTRACK 14: CodeWiki v2.0 CI/Docker Artifacts, MCP Side-Channel, --update & Eval Suite"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Ops/CI Artifacts: {} | Ops QA Acc: {:.1}% | Incremental Wiki Skip: {:.1}%",
        t14.artifacts_extracted,
        t14.ops_qa_acc * 100.0,
        t14.incremental_wiki_skip_rate * 100.0
    );
    println!(
        "  MCP Side-Channel Token Savings: {:.1}% | Declarative Eval Harness Pass Rate: {:.1}%",
        t14.sidechannel_token_savings * 100.0,
        t14.eval_suite_pass_rate * 100.0
    );

    let t15 = &summary.track15_skill_opt;
    println!(
        "\nTRACK 15: SkillOpt Bounded Text-Space Evolution, Tabu Buffer, McNemar+CI & Staging"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Skill Held-Out Pass Rate: {:.1}% -> {:.1}% (Mean Score Lift: {:+.3}) | Tabu Skips: {}",
        t15.skill_pass_rate_before * 100.0,
        t15.skill_pass_rate_after * 100.0,
        t15.mean_score_lift,
        t15.tabu_skips
    );
    println!(
        "  Stat Gate False Promo: {:.1}% | Stage->Adopt->Rollback Exact: {} | Harvest Secrets Scrubbed: {}",
        t15.stat_gate_false_promo_rate * 100.0,
        t15.staging_rollback_exact,
        t15.harvest_secrets_redacted
    );

    let t16 = &summary.track16_drift_pack;
    println!(
        "\nTRACK 16: Skill_Seekers Three-Stream Drift, Test How-To, Patterns & Router Packaging"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Three-Stream Drift F1: {:.3} | Test Examples: {} | Multi-Source (OpenAPI/ipynb/llms): {}",
        t16.drift_detection_f1, t16.test_examples_extracted, t16.multi_source_items
    );
    println!(
        "  C3.1 Design Patterns: {} | Master Router Acc: {:.1}% | Multi-Harness Files Packaged: {}",
        t16.design_patterns_detected,
        t16.router_routing_acc * 100.0,
        t16.packaged_files
    );

    let t17 = &summary.track17_headroom;
    println!("\nTRACK 17: Headroom SmartCrusher Compression, Reversible CCR & KV-CacheAligner");
    println!("{}", "-".repeat(84));
    println!(
        "  Token Savings: JSON {:.1}% | Logs {:.1}% | Code {:.1}% | Buried Anomaly Retention: {:.1}%",
        t17.json_savings_ratio * 100.0,
        t17.log_savings_ratio * 100.0,
        t17.code_savings_ratio * 100.0,
        t17.anomaly_retention_rate * 100.0
    );
    println!(
        "  CCR Lossless Exact: {} | Multi-Turn KV-Prefix Hit: Unaligned {:.1}% -> CacheAligner {:.1}%",
        t17.ccr_lossless_exact,
        t17.kv_prefix_hit_unaligned * 100.0,
        t17.kv_prefix_hit_aligned * 100.0
    );

    let t18 = &summary.track18_dox_okf;
    println!("\nTRACK 18: DOX Hierarchical AGENTS.md Contracts & Google Cloud OKF v0.3 Interop");
    println!("{}", "-".repeat(84));
    println!(
        "  DOX Chain & Custom Preserve: {:.1}% | DOX Guard (Weaken/Stale/Lint#10): {:.1}%",
        t18.dox_chain_acc * 100.0,
        t18.dox_guard_detection_rate * 100.0
    );
    println!(
        "  OKF v0.3 Conformance Exact: {} | Round-Trip Fidelity: {:.1}% ({} external resource URIs)",
        t18.okf_validation_exact,
        t18.okf_roundtrip_fidelity * 100.0,
        t18.okf_resources_roundtripped
    );

    let t19 = &summary.track19_wal_watch;
    println!("\nTRACK 19: Append-Only WAL Persistence, Crash Recovery & Real-Time Polling Watch");
    println!("{}", "-".repeat(84));
    println!(
        "  2.5K-Node Write: Snapshot {} µs vs WAL {} µs ({:.1}x faster) | Crash Recovery Exact: {} (corrupt tail skipped: {})",
        t19.snapshot_rewrite_us,
        t19.wal_append_us,
        t19.wal_speedup_ratio,
        t19.wal_crash_recovery_exact,
        t19.corrupted_tail_skipped
    );
    println!(
        "  Real-Time Watch: Change Acc {:.1}% | Shield+DOX Guards Fired: {} | No-Op Tick: {:.2} ms",
        t19.watch_change_detection_acc * 100.0,
        t19.watch_guards_fired,
        t19.watch_noop_tick_ms
    );

    let t20 = &summary.track20_live_ab_ext;
    println!("\nTRACK 20: Live Subprocess CLI A/B Harness & LoCoMo / LongMemEval / SWE-bench");
    println!("{}", "-".repeat(84));
    println!(
        "  Live CLI A/B: Arm A {:.1}% -> Arm B {:.1}% (McNemar p={:.5}, Tokens Saved {:.1}%, Sig Gate={})",
        t20.live_ab_pass_a * 100.0,
        t20.live_ab_pass_b * 100.0,
        t20.live_ab_mcnemar_p,
        t20.live_ab_tokens_saved_pct * 100.0,
        t20.live_ab_gate_passed
    );
    println!(
        "  External Adapters: LoCoMo {:.1}% | LongMemEval {:.1}% | SWE-bench Localization {:.1}%",
        t20.locomo_qa_acc * 100.0,
        t20.longmemeval_qa_acc * 100.0,
        t20.swebench_localization_acc * 100.0
    );

    let t21 = &summary.track21_blocks_vfs;
    println!("\nTRACK 21: Letta Core Memory Blocks & OpenViking wiki:// VFS Recursive Retrieval");
    println!("{}", "-".repeat(84));
    println!(
        "  Core Blocks: Guards (ACL/CAS/Limit/Shield) {:.1}% | Pinned KV-Prefix Hit: {:.1}%",
        t21.block_guard_acc * 100.0,
        t21.pinned_kv_hit_rate * 100.0
    );
    println!(
        "  wiki:// VFS: Top-1 Acc {:.1}% | Subtrees Pruned: {} | Hypergraph Bridge: {} | Trajectory Audited: {}",
        t21.vfs_top1_acc * 100.0,
        t21.vfs_dirs_pruned,
        t21.vfs_hypergraph_bridge_hit,
        t21.vfs_trajectory_audited
    );

    let t22 = &summary.track22_ont_cube_sched;
    println!("\nTRACK 22: Cognee Ontology + Auto-Router + MemOS MemCube ACL/TTL & MemScheduler");
    println!("{}", "-".repeat(84));
    println!(
        "  Ontology is_a Recall: {:.1}% -> {:.1}% | Lint #11 Caught: {} | 6-Intent Auto-Router Acc: {:.1}%",
        t22.ontology_recall_before * 100.0,
        t22.ontology_recall_after * 100.0,
        t22.ontology_lint_violation_caught,
        t22.auto_router_acc * 100.0
    );
    println!(
        "  MemCube: ACL Leakage {:.1}% | TTL Exact: {} | Mount Exact: {} | MemScheduler Prefetch Hit@3: {:.1}%",
        t22.acl_leakage_rate * 100.0,
        t22.ttl_expiry_exact,
        t22.memcube_roundtrip_exact,
        t22.prefetch_hit_at_3 * 100.0
    );

    let t23 = &summary.track23_adversarial_os_stress;
    println!(
        "\nTRACK 23: Adversarial 2K-Node OS-Context Stress (VFS Cache, Ontology, Router, Drift, Cube, WAL+v6)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  VFS 2K-Node Deep-4: Recall {:.1}% | Cold {:.2} ms | Warm {:.1} µs | Ontology False Exp: {} (Plural={})",
        t23.vfs_deep4_recall * 100.0,
        t23.vfs_cold_ms,
        t23.vfs_warm_us,
        t23.ontology_false_expansions,
        t23.ontology_plural_recall
    );
    println!(
        "  Router 12-Case: {:.1}% (PascalCase={}) | Scheduler Drift+2ndOrder: {} | Cube Idemp/v2/Tamper: {}",
        t23.router_paraphrase_acc * 100.0,
        t23.router_pascal_target_ok,
        t23.scheduler_drift_and_branch_ok,
        t23.memcube_idempotent_v2_tamper_ok
    );
    println!(
        "  CoreBlock Tight-Budget Safety Floor: {} | WAL+v6 Round-Trip (Blocks+Ont+ACL+TTL+CrashTail): {}",
        t23.tight_block_degradation_ok, t23.wal_v6_full_roundtrip_ok
    );

    let t24 = &summary.track24_lifelong_self_improve;
    println!(
        "\nTRACK 24: Evo-Memory 50-Task Lifelong Self-Improvement OS (Nudge, ACE, GEPA, Sleep, Ledger)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  50-Task Stream Acc: Stateless {:.1}% | AgentWiki Wave1 {:.1}% -> Wave5 {:.1}% | Repeat-Mistake Avoided: {:.1}%",
        t24.stateless_acc * 100.0,
        t24.early_wave_acc * 100.0,
        t24.late_wave_acc * 100.0,
        t24.repeat_mistake_avoidance * 100.0
    );
    println!(
        "  Steps/Task Decay: {:.2} -> {:.2} | Context Collapse Survival: Naive {:.1}% -> ACE {:.1}%",
        t24.avg_steps_early,
        t24.avg_steps_late,
        t24.naive_rewrite_survival * 100.0,
        t24.ace_collapse_survival * 100.0
    );
    println!(
        "  GEPA Pareto Lift: {:+.3} | Goodhart Attacks Blocked: {} | Governance/FrozenKV/Rollback/v7: {}",
        t24.gepa_mean_lift, t24.goodhart_attacks_blocked, t24.governance_ledger_v7_exact
    );

    let t25 = &summary.track25_autonomous_scale;
    println!(
        "\nTRACK 25: Autonomous Loop (Bullet Credit, Hooks, Session Search, Trace GEPA & 25K Scale)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Bullet Credit: Packer Pre-Sleep Filter={} | Sleep Pruned={} | Healthy Preserved={:.1}%",
        t25.packer_filtered_harmful_bullet,
        t25.sleep_harmful_pruned,
        t25.healthy_bullets_preserved_rate * 100.0
    );
    println!(
        "  Autonomous Hooks (JSONL->Nudge->FrozenBoot): {} | Session Search (1K eps): Top-1 {:.1}% @ {:.1} µs",
        t25.autonomous_hooks_roundtrip_ok,
        t25.session_search_top1_recall * 100.0,
        t25.session_search_warm_us
    );
    println!(
        "  Trace-Mined GEPA Lift (0 manual cases): {:+.3} | Implicit Corrections (6 slots): {:.1}%",
        t25.trace_gepa_lift,
        t25.implicit_correction_acc * 100.0
    );
    println!(
        "  25,000-Node Scale: Pure-Synonym R@5 {:.1}% | OOD Abstention={} | Search p50 {:.2} ms",
        t25.scale_25k_synonym_recall * 100.0,
        t25.scale_25k_abstention_ok,
        t25.scale_25k_search_p50_ms
    );

    let t26 = &summary.track26_hybrid_graph_rag;
    println!(
        "\nTRACK 26: Hybrid Graph+RAG Fusion (Tri-Graph Chunking, PCST/PathRAG, Global/DRIFT & Int8 HNSW)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Contextual Chunk Needle Recall: Naive {:.1}% -> Tri-Graph {:.1}%",
        t26.naive_chunk_needle_recall * 100.0,
        t26.contextual_trigraph_needle_recall * 100.0
    );
    println!(
        "  PCST Bridge Recovery: {:.1}% | PathRAG Noise Pruned: {:.1}% | Ascending Order: {}",
        t26.pcst_bridge_recovery * 100.0,
        t26.pathrag_noise_pruned_rate * 100.0,
        t26.pathrag_ascending_order_ok
    );
    println!(
        "  5-Domain Global Coverage (@700t): Local-Only {:.1}% -> Global/DRIFT {:.1}%",
        t26.local_only_global_coverage * 100.0,
        t26.global_drift_coverage * 100.0
    );
    println!(
        "  Pure-std Int8 HNSW (5K x 64d): Recall@10 {:.1}% @ {:.1} µs ({:.1}x vs Exact) | Compound+BiTemp: {}",
        t26.hnsw_5k_recall_at_10 * 100.0,
        t26.hnsw_5k_search_us,
        t26.hnsw_5k_speedup,
        t26.compound_and_bitemporal_exact
    );

    let t27 = &summary.track27_four_bit_frontier;
    println!(
        "\nTRACK 27: 4-Bit Neural & Frontier IR (Model2Vec-Q4, RaBitQ-4bit, MUVERA, Temporal, MemR3, PageIndex, BMW)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Model2Vec-Q4: Compression {:.2}x vs FP32 | Cosine Fidelity {:.4}",
        t27.model2vec_q4_compression, t27.model2vec_q4_fidelity
    );
    println!(
        "  RaBitQ-4bit HNSW (2.5K x 128d): Recall@10 {:.1}% @ {:.1} µs ({:.2}x vs FP32) | MUVERA-4bit Top-1: {}",
        t27.rabitq_4bit_recall_at_10 * 100.0,
        t27.rabitq_4bit_search_us,
        t27.rabitq_4bit_compression,
        t27.muvera_4bit_top1_ok
    );
    println!(
        "  TemporalAnchor Acc: {:.1}% | MemR3 Reflective+Abstain: {} | PageIndex Tree: {}",
        t27.temporal_anchor_acc * 100.0,
        t27.memr3_reflective_and_abstention_ok,
        t27.pageindex_tree_ok
    );
    println!(
        "  Block-Max WAND (2K docs): Score-Exact {} | 64-Doc Blocks Skipped: {}",
        t27.bmw_score_exact, t27.bmw_blocks_skipped
    );

    let t28 = &summary.track28_v050_production;
    println!(
        "\nTRACK 28: v0.5.0 Production Frontier (4-Bit MaxSim, MemR3 SPO, Rich Symbols, .rq4, Parallel Sync, Hot WAND)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  4-Bit MaxSim Rerank: {} | MemR3 SPO Abstention Acc: {:.1}% | Rich Code Bodies: {}",
        t28.maxsim_rerank_ok,
        t28.spo_abstention_acc * 100.0,
        t28.rich_symbol_bodies_ok
    );
    println!(
        "  .rq4 Cache Exact: {} (cold load {:.1} µs) | Parallel Sync Deterministic: {} | Hot-Path WAND: {}",
        t28.rq4_cache_exact,
        t28.rq4_cache_load_us,
        t28.parallel_sync_deterministic,
        t28.hotpath_wand_exact
    );

    let t29 = &summary.track29_v060_openviking_graphrag;
    println!(
        "\nTRACK 29: v0.6.0 OpenViking + Microsoft GraphRAG Frontier (ER, LazyGraphRAG, DynComm, Covariates, Auto-Tune, Dedup, TypedQuery)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Entity Resolution Exact: {} | LazyGraphRAG NP + Budget-q: {} | Dynamic Communities Pruned: {}",
        t29.entity_resolution_exact,
        t29.lazy_noun_phrase_and_budget_q_ok,
        t29.dynamic_communities_pruned
    );
    println!(
        "  Covariates + Inline Citations: {} | Zero-LLM Auto-Tune: {} | 6-Cat VFS + Event Protection: {}",
        t29.covariates_and_citations_ok, t29.auto_tune_ok, t29.taxonomy_and_event_decay_ok
    );
    println!(
        "  Cross-Turn Dedup Savings: {:.1}% | Session Commit + memory_diff.json: {} | Composite TypedQuery (3 Scopes): {}",
        t29.cross_turn_dedup_savings * 100.0,
        t29.session_commit_and_diff_ok,
        t29.composite_typed_query_ok
    );

    let t30 = &summary.track30_v070_algorithmic;
    println!(
        "\nTRACK 30: v0.7.0 Algorithmic Purification & Zero-Hardcoding Generalization (Non-Dev Domains)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Closed-Loop CorpusProfile: {} | Graph Entropy + Structural Risk: {} | Non-Dev Corpus-Affinity Routing: {}",
        t30.corpus_profile_closed_loop_ok,
        t30.graph_entropy_and_structural_risk_ok,
        t30.corpus_affinity_routing_non_dev_ok
    );
    println!(
        "  Ontology+IDF Non-Dev Slots: {} | Z-Score + Non-English Drain Anomaly: {} | Token DOX + Onto Semantic: {}",
        t30.idf_and_ontology_slots_non_dev_ok,
        t30.statistical_anomaly_non_english_and_zscore_ok,
        t30.dox_token_boundary_and_ontology_semantic_ok
    );

    let t31 = &summary.track31_v080_ragas_graphrag_rs;
    println!(
        "\nTRACK 31: v0.8.0 Ragas + graphrag-rs Frontier (Delta Communities, SemanticCache, ROGRAG, Ragas Triad, Critic Gate, KG Eval Gen)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Incremental Delta Communities: {} | SemanticCache (Paraphrase/Num/ACL/Rev): {} | ROGRAG Symbolic + Fallback: {}",
        t31.incremental_community_delta_ok,
        t31.semantic_cache_paraphrase_and_guards_ok,
        t31.rograg_logic_form_exact_and_fallback_ok
    );
    println!(
        "  Pure-Std Ragas Triad + Agentic: {} | FileBack Faithfulness Critic Gate: {} | Synthetic KG Eval Gen (100% Pass): {}",
        t31.ragas_metrics_exact_ok,
        t31.file_back_critic_gate_ok,
        t31.synthetic_testset_gen_and_eval_ok
    );

    let t32 = &summary.track32_v090_leann_markitdown;
    println!(
        "\nTRACK 32: v0.9.0 LEANN + MarkItDown Frontier (CSR Pruning, Two-Level Recompute, Filter, Merkle, DEFLATE/ZIP, Office/PDF Sync)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  LEANN CSR (>90% Savings + .leann): {} | Two-Level AQ->EQ Recall: {} | Composable MetadataFilter + Cache: {}",
        t32.leann_csr_pruning_and_binary_ok,
        t32.leann_two_level_recall_and_recompute_ok,
        t32.metadata_filter_pre_filter_and_cache_ok
    );
    println!(
        "  Merkle Subtree Pruning: {} | Pure-Std RFC1951 DEFLATE+Guards: {} | MarkItDown 10+ Formats + Live Sync: {}",
        t32.merkle_tree_clean_and_subtree_prune_ok,
        t32.deflate_zip_rfc1951_and_guards_ok,
        t32.markitdown_all_formats_and_sync_ok
    );

    let t33 = &summary.track33_v0100_turbo_petgraph_ast_stack;
    println!(
        "\nTRACK 33: v0.10.0 TurboQuant + petgraph + ast-grep + Stack Graphs / Stanzas Frontier"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  TurboQuant (2/4b+QJL+LUT+Sync): {} | petgraph (Dom/SPOF/BiDijk/Cycle): {} | VF2 Motif + ROGRAG: {}",
        t33.turboquant_compression_qjl_and_sync_ok,
        t33.petgraph_dominators_spof_dijkstra_and_cycle_ok,
        t33.vf2_motif_positive_forbidden_and_rograg_ok
    );
    println!(
        "  ast-grep (CST+MetaVar+Rel+Fix): {} | Stack Graphs (Push/Pop+Inc): {} | Graph Stanzas + Sync: {}",
        t33.ast_grep_metavars_relational_and_yaml_fix_ok,
        t33.stack_graph_disambiguation_and_incremental_ok,
        t33.graph_stanzas_inherited_scope_and_sync_ok
    );

    let t34 = &summary.track34_v0110_signet_distill_privacy_timeline;
    println!(
        "\nTRACK 34: v0.11.0 Signet Crypto Governance, Skill-Distill, Privacy Redaction, Diversity Cap & Timeline"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  SHA-256+JCS+RFC6962 Merkle: {} | Signet SHACL+Certify+Revoke: {} | Skill-Distill k-of-n+Leak: {}",
        t34.crypto_sha256_jcs_and_rfc6962_merkle_ok,
        t34.signet_shacl_certify_tamper_and_revoke_ok,
        t34.skill_distill_checks_leak_divergence_and_k_of_n_ok
    );
    println!(
        "  Write-Time Privacy Redact:  {} | Per-Source Diversity Cap:    {} | Timeline Window + ACL:     {}",
        t34.privacy_write_time_redaction_ok,
        t34.diversity_cap_across_sessions_ok,
        t34.chronological_timeline_acl_ok
    );

    let t35 = &summary.track35_v0120_ed25519_persistence_live_distill;
    println!(
        "\nTRACK 35: v0.12.0 RFC 8032 Ed25519, Persisted v8/WAL Governance, Auto-Privacy, Batch L2 & Live Distill"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  RFC8032 Ed25519 + PubKey:   {} | v8/WAL Persist + Pack/Cube:  {} | Auto-Privacy (Hooks/Sess/Tr): {}",
        t35.rfc8032_ed25519_and_public_key_signet_ok,
        t35.governance_v8_snapshot_wal_and_packaging_ok,
        t35.auto_privacy_redaction_hooks_session_transcript_ok
    );
    println!(
        "  3-Step Batch L2 + ACL:      {} | Live Subprocess Distill+Log: {}",
        t35.three_step_progressive_batch_hydrate_acl_ok,
        t35.live_subprocess_distill_and_extractors_ok
    );

    let t36 = &summary.track36_v0130_mem0_sediment_axonio;
    println!(
        "\nTRACK 36: v0.13.0 mem0 + sediment + axonio-sdk Frontier (Branch/AGM Merge, PMI CoAccess, SoftPenalty, Immutable/History/Upsert, Criteria/Export, EventBus)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Git Branch+AGM Merge+Pick:  {} | PMI CoAccess+Queue+Hub:      {} | SoftPenalty+RBAC Isolation: {}",
        t36.git_branch_diff_agm_merge_and_cherry_pick_ok,
        t36.pmi_co_access_hub_suppression_and_consolidation_queue_ok,
        t36.soft_project_penalty_and_acl_isolation_ok
    );
    println!(
        "  Immutable+History+Upsert:   {} | Criteria+Categories+Export:  {} | EventBus+v9 Persistence:    {}",
        t36.immutable_lock_memory_history_upsert_noop_and_restore_ok,
        t36.dynamic_criteria_custom_categories_and_schema_export_ok,
        t36.reactive_event_bus_and_v9_persistence_ok
    );

    let t37 = &summary.track37_v0140_capn_headroom_okf_memos;
    println!(
        "\nTRACK 37: v0.14.0 capn-hook + headroom + OKF v0.3 + MemOS Frontier (Charts, Proxy/Align, OKF Attest/Viz, Lifecycle, Priority Scheduler, MemReader)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  capn Charts+Worktree+v10:   {} | headroom Align+Diff+Proxy:   {} | OKF v0.3 Trust+Attest+Viz:  {}",
        t37.capn_hash_pinned_charts_worktree_invalidate_restore_ok,
        t37.headroom_cache_aligner_live_zone_diff_and_proxy_ok,
        t37.okf_v03_trust_tiers_downgrade_stale_attested_and_viz_ok
    );
    println!(
        "  MemLifecycle 3-Tier+Pin:    {} | Priority-Budgeted Scheduler: {} | Unified MultiModal Reader:  {}",
        t37.mem_lifecycle_three_tier_pin_and_immutable_guard_ok,
        t37.priority_budgeted_mem_scheduler_preemption_ok,
        t37.unified_mem_reader_multimodal_redact_crush_and_noop_ok
    );

    let t38 = &summary.track38_v0150_coco_cognee_letta;
    println!(
        "\nTRACK 38: v0.15.0 CocoIndex + Cognee + Letta Frontier (Lineage/Delete, SplitRecursively, Edge Feedback/memify, NodeSets/DataPoint, MemFS, .af)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Coco Lineage+Memo+Delete:   {} | SplitRecursively CST+Spans:  {} | Edge Feedback+memify Rules: {}",
        t38.cocoindex_lineage_memoization_and_orphan_delete_ok,
        t38.cocoindex_split_recursively_cst_spans_and_memo_ok,
        t38.cognee_edge_feedback_weight_and_memify_rules_ok
    );
    println!(
        "  NodeSets+DataPoint Index:   {} | Git MemFS Push/Prompt/Pull:  {} | Portable .af Export/Import: {}",
        t38.cognee_nodesets_and_datapoint_index_fields_ok,
        t38.letta_memfs_git_push_prompt_and_guarded_pull_ok,
        t38.letta_agent_file_export_tamper_and_import_ok
    );

    let t39 = &summary.track39_v0160_iwe_tencent_openkb;
    println!(
        "\nTRACK 39: v0.16.0 iwe + TencentDB-Agent-Memory + OpenKB Frontier (Wiki LSP, Squash/Refactor/DOT, Mermaid Canvas, Team RBAC/Pyramid, PageIndexForest, Skill Factory)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  IWE Pure-std Wiki LSP 3.17: {} | Squash+Refactor+GraphvizDOT: {} | Mermaid Canvas+CCR Drill:   {}",
        t39.iwe_lsp_protocol_def_refs_hover_completion_and_actions_ok,
        t39.iwe_squash_refactor_extract_inline_normalize_and_dot_ok,
        t39.tencent_mermaid_working_canvas_compression_and_drill_down_ok
    );
    println!(
        "  Team RBAC+Bindings+Pyramid: {} | Multi-Doc PageIndexForest:   {} | Cross-Page+Skill Factory:   {}",
        t39.tencent_team_rbac_fixed_bindings_pyramid_and_v12_persist_ok,
        t39.openkb_multi_doc_pageindex_forest_beam_pruning_ok,
        t39.openkb_cross_page_synthesis_contradictions_and_skill_factory_ok
    );

    let t40 = &summary.track40_v0170_security_speed_frontier;
    println!(
        "\nTRACK 40: v0.17.0 Security Hardening, Interned Incremental IR, .awbin & 2026 Anti-Poisoning / Cognitive Frontier"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  LSP/CSRF/SSRF/MCP Sandbox:  {} | Interned Incr Lex ({} µs):   {} | .awbin ({:.2}x JSON)+SHA256:  {}",
        t40.protocol_hardening_lsp_csrf_ssrf_mcp_timeout_ok,
        t40.incremental_lexical_sync_us,
        t40.incremental_interned_lexical_speed_and_parity_ok,
        t40.awbin_vs_json_size_ratio,
        t40.awbin_binary_store_compression_tamper_and_canvas_ok
    );
    println!(
        "  Taint+Anti-FARMA PoEM+MIND: {} | StateMem+Kumiho Prospective: {} | JAM JIT + MemSkill Pareto:  {}",
        t40.anti_poisoning_taint_poem_and_mind_ok,
        t40.statemem_live_propagation_and_kumiho_prospective_ok,
        t40.jam_jit_fallback_and_memskill_pareto_evolution_ok
    );

    let t41 = &summary.track41_v0180_semantica_llama_pg_graphiti;
    println!(
        "\nTRACK 41: v0.18.0 Semantica + LlamaIndex + pgContext + Graphiti Frontier (Decisions/Allen, Datalog, Focal/EdgeInval, AutoMerge/Window/LCR, ExactANN, Facets/Scroll)"
    );
    println!("{}", "-".repeat(84));
    println!(
        "  Allen-13+Decisions+v14:     {} | Semi-Naive Datalog+Proofs:   {} | Graphiti Focal+EdgeInval:   {}",
        t41.semantica_allen_13_and_decisions_v14_ok,
        t41.semantica_semi_naive_datalog_recursion_negation_proof_ok,
        t41.graphiti_focal_distance_edge_invalidation_and_recipes_ok
    );
    println!(
        "  Window+AutoMerge+LongCtx:   {} | pgContext ExactANN+LiveACL:  {} | Facets+GroupBy+KeyScroll:   {}",
        t41.llamaindex_sentence_window_auto_merge_and_long_context_ok,
        t41.pgcontext_two_phase_exact_verify_acl_and_metrics_ok,
        t41.pgcontext_facets_group_by_and_keyset_scroll_ok
    );

    let t42 = &summary.track42_v0190_auto_ontology_hindsight_hyper_graph;
    println!();
    println!(
        "=== Track 42: v0.19.0 auto-ontology Semantic/Join + Hindsight MentalModels/CARA + Hyper-Extract YAML/Spatial + graphrag-rs Causal ==="
    );
    println!(
        "  SteinerJoin+FanOut+Answer:  {} | MentalModel O(1)+CARA:       {} ({} us) | YAML N-ary+Spatial:         {}",
        t42.auto_ontology_steiner_join_fanout_and_answerability_ok,
        t42.hindsight_compiled_mental_model_o1_staleness_and_cara_ok,
        t42.mental_model_o1_read_us,
        t42.hyper_extract_yaml_nary_and_spatial_haversine_ok
    );
    println!(
        "  Allen13 Causal+Anchors+Sig: {} | Schema v15 + .awbin RoundTr: {}",
        t42.graphrag_allen13_causal_chains_anchors_and_signal_weights_ok,
        t42.schema_v15_and_awbin_roundtrip_ok
    );

    let t43 = &summary.track43_v0200_llamacpp_embed_and_julia;
    println!();
    println!(
        "=== Track 43: v0.20.0 Asymmetric llama.cpp Embedding Presets + RaBitQ-4bit MRL + Julia-1 System-1 ==="
    );
    println!(
        "  Zero-Overlap Paraphrase R@1: Lexical {:.1}% -> Asymmetric Neural {:.1}% | Batch HTTP: {:.1}x fewer calls",
        t43.lexical_only_zero_overlap_recall * 100.0,
        t43.asymmetric_neural_recall * 100.0,
        t43.batch_http_reduction_x
    );
    println!(
        "  MRL+RaBitQ-4bit RAM: {:.1}x smaller vs FP32 | .rq4 Cold Load: {} us | Asymmetric+Batch+.rq4: {}",
        t43.rq4_ram_compression_x, t43.rq4_cold_load_us, t43.asymmetric_batch_mrl_and_rq4_cache_ok
    );
    println!(
        "  7 Presets+Native /embedding: {} | Julia-1 (Route+MIND+MemR3+Rerank+Fallback): {}",
        t43.all_presets_and_llamacpp_native_ok, t43.julia_routing_mind_memr3_rerank_ok
    );

    let t44 = &summary.track44_v0210_ergonomics_and_speed;
    println!();
    println!(
        "=== Track 44: v0.21.0 Lean MCP Profiles + Parallel Julia-1 Rerank + AWBN v2 Fast Cold-Start ==="
    );
    println!(
        "  MCP Core (12 vs 131 tools): -{:.1}% schema bytes ({}) | Parallel Julia-1 (4 slots): {:.2}x faster ({})",
        t44.mcp_core_schema_savings * 100.0,
        t44.mcp_profiles_ok,
        t44.julia_parallel_speedup_x,
        t44.julia_parallel_and_sticky_501_ok
    );
    println!(
        "  AWBN v2 Direct-Typed Load:  {:.2}x faster than JSON | Size: {:.2}x JSON | Companion+WAL Exact: {}",
        t44.awbin_v2_load_speedup_x,
        t44.awbin_v2_vs_json_size_ratio,
        t44.awbin_v2_direct_and_companion_cache_ok
    );

    let t45 = &summary.track45_v0220_rag_anything_kotaemon_r2r_ragas;
    println!();
    println!(
        "=== Track 45: v0.22.0 RAG-Anything Modal + Kotaemon ReWOO/MindMap + Citation Guard + Pseudo-HyDE + Ragas Rubrics ==="
    );
    println!(
        "  RAG-Anything Modal+Filter:  {} | Kotaemon ReWOO DAG+MindMap: {} | Citation Span+Ghost Guard: {}",
        t45.rag_anything_modal_extract_and_filter_ok,
        t45.kotaemon_rewoo_dag_and_mindmap_ok,
        t45.citation_align_and_ghost_strip_ok
    );
    println!(
        "  Zero-LLM Pseudo-HyDE:       {} | Ragas MultiTurn/Rubric/J1:  {} (Level Separation: +{} / 4)",
        t45.pseudo_hyde_expansion_ok,
        t45.ragas_multiturn_aspect_and_rubrics_ok,
        t45.rubric_level_separation
    );

    let t46 = &summary.track46_v0230_xmemory_memo_pageindex_v2;
    println!();
    println!(
        "=== Track 46: v0.23.0 xMemory Decouple/Uncertainty + MIT MeMo Interrogation/SFT + PageIndex v2 ==="
    );
    println!(
        "  xMemory Decouple+Gate:      {} (Token Savings vs Raw: {:.1}%) | MeMo 3-Turn 6x Noise: {}",
        t46.xmemory_decouple_rebalance_and_gate_ok,
        t46.xmemory_token_savings * 100.0,
        t46.memo_3turn_distractor_immunity_ok
    );
    println!(
        "  MeMo 5-Stage SFT JSONL:     {} | PageIndex v2 Split/Thin/ToC/MCTS+J1: {}",
        t46.memo_5stage_sft_export_ok, t46.pageindex_v2_split_thin_toc_mcts_ok
    );

    let t47 = &summary.track47_v0240_supermemory_qanything_memorilla;
    println!();
    println!(
        "=== Track 47: v0.24.0 Supermemory Profiles/Router + QAnything FAQ/Rewrite/Threshold + Memorilla K-Slots ==="
    );
    println!(
        "  Static/Dynamic Profile:     {} | Extends/Derives/Soft-Forget: {}",
        t47.static_dynamic_profile_disjoint_ok, t47.extends_derives_soft_forget_ok
    );
    println!(
        "  QAnything FAQ Direct-Hit:   {} ({:.1} us) | Rewrite (+{:.1}pp) & Threshold Gate: {}",
        t47.faq_direct_hit_numeric_guard_harvest_ok,
        t47.faq_direct_hit_us,
        t47.rewrite_recall_gain_pp,
        t47.query_rewrite_and_threshold_ok
    );
    println!(
        "  Memorilla K-Slot Bridge:    {} ({:.2}x compression) | Proxy Memory Router & .awbin: {}",
        t47.memorilla_k_slot_bridge_and_export_ok,
        t47.memorilla_compression_ratio,
        t47.proxy_memory_router_and_persistence_ok
    );

    let t48 = &summary.track48_v0250_algorithmic_purification_v2;
    println!();
    println!(
        "=== Track 48: v0.25.0 Algorithmic Purification v2 (Zero Substring Bugs, Compositional Security & Store-Grounded Routing) ==="
    );
    println!(
        "  Whole-Word Trust+Polarity:  {} | Compositional FARMA+MIND Paraphrase: {}",
        t48.whole_word_trust_and_polarity_ok, t48.compositional_farma_and_mind_paraphrase_ok
    );
    println!(
        "  Domain-Agnostic Kumiho/Str: {} | Store-Grounded PPR/ReWOO/DRIFT:      {}",
        t48.domain_agnostic_prospective_and_structural_ok, t48.store_grounded_ppr_rewoo_drift_ok
    );
    println!(
        "  Ontology-First+Stopwords:   {}",
        t48.ontology_first_synonym_and_central_stopwords_ok
    );

    let t49 = &summary.track49_v0260_production_runtime;
    println!();
    println!(
        "=== Track 49: v0.26.0 Production Runtime (Atomic Locks, Warm Daemon, Cold Body Slab, Streamable HTTP & Code Mode wiki_pipe) ==="
    );
    println!(
        "  Atomic Lock (8-thr+Stale):  {} | Warm Daemon: {} ({:.1} us, {:.1}x faster than cold)",
        t49.atomic_file_lock_ok,
        t49.warm_daemon_ok,
        t49.warm_daemon_query_us,
        t49.warm_vs_cold_speedup_x
    );
    println!(
        "  Cold Body Slab (.awslab):   {} (-{:.1}% RAM) | MCP Streamable HTTP + wiki:// Res: {}",
        t49.cold_body_slab_ok,
        t49.body_slab_ram_savings * 100.0,
        t49.mcp_streamable_http_and_resources_ok
    );
    println!(
        "  Code Mode wiki_pipe (4-st): {} (-{:.1}% intermediate tokens, Core=12 tools)",
        t49.code_mode_wiki_pipe_ok,
        t49.wiki_pipe_token_savings * 100.0
    );

    let t50 = &summary.track50_v0260_cognitive_frontier;
    println!();
    println!(
        "=== Track 50: v0.26.0 2026 Cognitive Safety & Frontier (TAME, Anti-Over-Consolidation, HippoRAG 2, Surprise Gating, AMA-Bench & Public Eval) ==="
    );
    println!(
        "  TAME Misevolution Guard:    {} | Anti-Over-Consolidation Guard: {}",
        t50.tame_misevolution_guard_ok, t50.anti_over_consolidation_ok
    );
    println!(
        "  HippoRAG 2 Recognition Mem: {} | Surprise+Entropy Gating: {} (-{:.1}% tokens)",
        t50.hipporag2_recognition_memory_ok,
        t50.surprise_segmentation_ok,
        t50.surprise_stream_token_savings * 100.0
    );
    println!(
        "  AMA-Bench 40-Step Causal:   {} | Public Eval Runner (MAB+AMA): {}",
        t50.ama_causality_root_cause_ok, t50.public_eval_runner_ok
    );
}
