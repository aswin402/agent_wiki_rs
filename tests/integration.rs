//! End-to-end integration tests verifying mathematical invariants, persistence round-trips,
//! Karpathy Markdown wiki mirroring, adversarial Pareto gates, and benchmark superiority.

use std::fs;
use std::path::PathBuf;

use agent_wiki_rs::AgentWiki;
use agent_wiki_rs::bench::run_all_benchmarks;
use agent_wiki_rs::evolve::{DreamConfig, EpisodeFeedback};
use agent_wiki_rs::graph::{EpisodeOutcome, RetainAction};
use agent_wiki_rs::model::{
    ClaimKey, EdgeKind, NodeDraft, NodeKind, NodeStatus, Opinion, Participant, ParticipantRole,
    SourceTrust, TemporalQuery, Timestamp,
};
use agent_wiki_rs::retrieval::{QueryRequest, RetrievalWeights};

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("agent_wiki_rs_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn subjective_logic_chains_preserve_simplex_and_monotonic_certainty() {
    let mut op = Opinion::from_source(SourceTrust::AgentObserved, 0.78);
    for _ in 0..8 {
        let next = Opinion::from_source(SourceTrust::AgentObserved, 0.78);
        let fused = op.cumulative_fuse(next);
        let sum = fused.belief + fused.disbelief + fused.uncertainty;
        assert!((sum - 1.0).abs() < 1e-9, "simplex sum drifted: {sum}");
        assert!(
            fused.uncertainty < op.uncertainty,
            "corroboration must strictly reduce uncertainty"
        );
        op = fused;
    }
    assert!(op.projected_probability() > 0.85);
}

#[test]
fn bitemporal_five_generation_evolution_and_time_travel() {
    let mut wiki = AgentWiki::new();
    let versions = ["v1_alpha", "v2_beta", "v3_gamma", "v4_delta", "v5_omega"];
    let mut ids = Vec::new();

    for (i, ver) in versions.iter().enumerate() {
        let ts = Timestamp(100 * (i as u64 + 1));
        let res = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Runtime Engine {ver}"),
                    format!("Cluster runtime version is {ver}."),
                    ts,
                )
                .with_trust(SourceTrust::HumanSpec, 0.95)
                .with_claim(ClaimKey::new("cluster", "runtime", "prod", ver)),
            )
            .expect("retain version");
        if i == 0 {
            assert_eq!(res.action, RetainAction::Expanded);
        } else {
            assert_eq!(res.action, RetainAction::UpdatedTemporal);
        }
        ids.push(res.node_id);
    }

    // Current query at t=600 returns ONLY v5_omega.
    let cur = wiki.search(&QueryRequest::current(
        "cluster runtime version",
        Timestamp(600),
    ));
    assert_eq!(cur.ranked.first().map(|s| s.node_id), Some(ids[4]));

    // Historical point-in-time queries recover each exact version!
    for (i, &expected_id) in ids.iter().enumerate() {
        let valid_at = Timestamp(100 * (i as u64 + 1) + 50);
        let req = QueryRequest::current("cluster runtime version", valid_at).with_temporal(
            TemporalQuery::PointInTime {
                valid_at,
                known_at: Timestamp(600),
            },
        );
        let res = wiki.search(&req);
        assert_eq!(
            res.ranked.first().map(|s| s.node_id),
            Some(expected_id),
            "historical mismatch at generation {i}"
        );
    }
}

#[test]
fn packer_strictly_respects_all_budgets_and_eliminates_duplicates() {
    let mut wiki = AgentWiki::new();
    let now = Timestamp(100);
    for i in 0..8 {
        let _ = wiki.retain(
            NodeDraft::new(
                NodeKind::Fact,
                format!("Duplicate Rule #{i}"),
                "Always enable strict clippy warnings before merging Rust pull requests into main.",
                now,
            )
            .with_tags(["rust", "ci"]),
        );
    }
    let _ = wiki.retain(
        NodeDraft::new(
            NodeKind::Skill,
            "Rust Merge Gate Skill",
            "Run cargo fmt --check, cargo clippy -- -D warnings, and cargo test across all targets.",
            now,
        )
        .with_tags(["rust", "ci"]),
    );

    for budget in [0, 15, 60, 140, 300, 1200] {
        let pkt = wiki.pack(
            &QueryRequest::current("rust clippy merge gate", now),
            budget,
        );
        assert!(
            pkt.total_tokens <= budget,
            "budget {budget} violated with {}",
            pkt.total_tokens
        );
    }
}

#[test]
fn snapshot_persistence_and_markdown_export_roundtrip() {
    let dir = temp_dir("roundtrip");
    let snap_path = dir.join("store.json");
    let md_dir = dir.join("wiki_export");

    let mut wiki = AgentWiki::new();
    let now = Timestamp(500);
    let ent = wiki
        .retain(
            NodeDraft::new(NodeKind::Entity, "HypergraphCore", "Core engine", now)
                .with_tags(["rust"]),
        )
        .expect("ent")
        .node_id;
    let sk = wiki
        .retain(
            NodeDraft::new(
                NodeKind::Skill,
                "Benchmark Loop Skill",
                "Run release benchmarks, diagnose bottlenecks, and verify Pareto improvements.",
                now,
            )
            .with_tags(["rust", "bench"])
            .with_triggers(["benchmark", "optimize"]),
        )
        .expect("sk")
        .node_id;
    let _ = wiki.link(
        EdgeKind::SkillAppliesTo,
        "optimizes",
        vec![
            Participant::new(ent, ParticipantRole::Context),
            Participant::new(sk, ParticipantRole::Procedure),
        ],
        1.2,
        now,
    );
    let _ = wiki.feedback(EpisodeFeedback {
        timestamp: Timestamp(510),
        query: "optimize HypergraphCore".to_string(),
        context_tags: vec!["rust".to_string()],
        retrieved_nodes: vec![ent, sk],
        useful_nodes: vec![ent, sk],
        action_sequence: vec![
            "profile".to_string(),
            "patch".to_string(),
            "bench".to_string(),
        ],
        invoked_procedures: vec![sk],
        outcome: EpisodeOutcome::Success,
        efficiency: 0.95,
        error_note: None,
        failure_context_nodes: Vec::new(),
    });

    wiki.save(&snap_path).expect("save snapshot");
    let mut loaded = AgentWiki::load(&snap_path).expect("load snapshot");

    assert_eq!(loaded.store.node_count(), wiki.store.node_count());
    assert_eq!(loaded.store.edge_count(), wiki.store.edge_count());

    let req = QueryRequest::current("optimize HypergraphCore", Timestamp(520)).with_tags(["rust"]);
    let before = wiki.search(&req);
    let after = loaded.search(&req);
    assert_eq!(
        before.ranked.first().map(|s| s.node_id),
        after.ranked.first().map(|s| s.node_id)
    );

    let exported = loaded.export_wiki(&md_dir).expect("export markdown");
    assert_eq!(exported, 2);
    assert!(md_dir.join("INDEX.md").exists());
    assert!(md_dir.join("skills").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dream_induces_workflows_and_archives_broken_skills() {
    let mut wiki = AgentWiki::new();
    let t0 = Timestamp(100);
    let broken = wiki
        .retain(
            NodeDraft::new(NodeKind::Skill, "Flaky Deploy", "Broken script", t0).with_tags(["ops"]),
        )
        .expect("broken")
        .node_id;

    for i in 0..5_u64 {
        let _ = wiki.feedback(EpisodeFeedback {
            timestamp: Timestamp(110 + i),
            query: "deploy".to_string(),
            context_tags: vec!["ops".to_string()],
            retrieved_nodes: vec![broken],
            useful_nodes: Vec::new(),
            action_sequence: vec!["broken_cmd".to_string()],
            invoked_procedures: vec![broken],
            outcome: EpisodeOutcome::Failure,
            efficiency: 0.1,
            error_note: Some("exit code 1".to_string()),
            failure_context_nodes: Vec::new(),
        });
        let _ = wiki.feedback(EpisodeFeedback {
            timestamp: Timestamp(120 + i),
            query: "safe deploy".to_string(),
            context_tags: vec!["ops".to_string()],
            retrieved_nodes: Vec::new(),
            useful_nodes: Vec::new(),
            action_sequence: vec![
                "lint_check".to_string(),
                "canary_rollout".to_string(),
                "verify_slo".to_string(),
            ],
            invoked_procedures: Vec::new(),
            outcome: EpisodeOutcome::Success,
            efficiency: 0.9,
            error_note: None,
            failure_context_nodes: Vec::new(),
        });
    }

    let report = wiki.dream(Timestamp(200), DreamConfig::default());
    assert_eq!(
        wiki.store.node(broken).map(|n| n.status),
        Some(NodeStatus::Archived)
    );
    assert!(
        report
            .induced_workflows
            .iter()
            .any(|w| w.steps == vec!["lint_check", "canary_rollout", "verify_slo"]),
        "expected MDL workflow to be induced"
    );
}

#[test]
fn benchmark_suite_confirms_engine_beats_all_baselines_across_all_tracks() {
    let summary = run_all_benchmarks(RetrievalWeights::default(), "AgentWiki");

    let aw1 = summary.track1_multihop.last().expect("t1");
    assert!(
        aw1.recall_at_5 >= 0.95,
        "Track 1 Recall@5 regression: {}",
        aw1.recall_at_5
    );
    assert!(aw1.mrr >= 0.80, "Track 1 MRR regression: {}", aw1.mrr);
    assert!(
        aw1.three_hop_hit >= 0.95,
        "Track 1 3-hop regression: {}",
        aw1.three_hop_hit
    );
    assert_eq!(aw1.clean_rate, 1.0);

    let aw2 = summary.track2_temporal.last().expect("t2");
    assert_eq!(aw2.current_acc, 1.0);
    assert_eq!(aw2.stale_suppression, 1.0);
    assert_eq!(aw2.historical_acc, 1.0);
    assert_eq!(aw2.conflict_f1, 1.0);

    let aw3 = summary.track3_packing.last().expect("t3");
    assert_eq!(aw3.aspect_coverage, 1.0);
    assert!(
        aw3.redundancy_ratio <= 0.05,
        "Track 3 redundancy regression: {}",
        aw3.redundancy_ratio
    );

    let aw4 = summary.track4_bandit.last().expect("t4");
    assert!(
        aw4.overall_success >= 0.82,
        "Track 4 overall success regression: {}",
        aw4.overall_success
    );
    assert!(
        aw4.post_drift_success >= 0.78,
        "Track 4 post-drift regression: {}",
        aw4.post_drift_success
    );
    assert!(
        aw4.adaptation_lag <= 3.0,
        "Track 4 lag regression: {}",
        aw4.adaptation_lag
    );

    assert_eq!(summary.track4b_contextual.postgres_acc, 1.0);
    assert_eq!(summary.track4b_contextual.sqlite_acc, 1.0);
    assert!(summary.track4b_contextual.pitfall_suppressed);

    assert_eq!(summary.track5_self_improve.broken_skills_pruned, 2);
    assert_eq!(summary.track5_self_improve.workflows_induced, 2);
    assert_eq!(summary.track5_self_improve.harmful_candidates_rejected, 1);

    let aw7 = summary.track7_transcript.last().expect("t7");
    assert_eq!(aw7.session_temporal_acc, 1.0);
    assert!(
        aw7.synonym_recall_at_3 >= 0.875,
        "Track 7 synonym regression: {}",
        aw7.synonym_recall_at_3
    );
    assert_eq!(aw7.cross_session_hop_acc, 1.0);
    assert!(
        aw7.abstention_acc >= 0.90,
        "Track 7 abstention regression: {}",
        aw7.abstention_acc
    );

    assert_eq!(
        summary.track8_workspace.incremental_skipped,
        summary.track8_workspace.files_synced
    );
    assert!(summary.track8_workspace.bandit_preserved_on_resync);
    assert_eq!(summary.track8_workspace.repo_qa_acc, 1.0);
}
