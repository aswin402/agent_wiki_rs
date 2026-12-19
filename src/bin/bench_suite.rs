//! CLI runner for the 6-track `agent_wiki_rs` benchmark suite.

use agent_wiki_rs::bench::run_all_benchmarks;
use agent_wiki_rs::retrieval::RetrievalWeights;

fn main() {
    let summary = run_all_benchmarks(
        RetrievalWeights::default(),
        "AgentWiki v6 (ColBERT-PPMI+Sync)",
    );

    println!("================================================================================");
    println!("              AGENT_WIKI_RS — 8-TRACK COMPARATIVE BENCHMARK SUITE               ");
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
}
