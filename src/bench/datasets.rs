//! Adversarial, domain-grounded multi-track evaluation datasets for benchmarking
//! agent knowledge systems across all six failure modes.

use crate::AgentWiki;
use crate::evolve::{EpisodeFeedback, ReplayCase};
use crate::graph::EpisodeOutcome;
use crate::model::{
    ClaimKey, EdgeKind, NodeDraft, NodeId, NodeKind, Participant, ParticipantRole, SourceTrust,
    TemporalQuery, Timestamp,
};

/// Track 1 case: multi-hop associative & n-ary hypergraph retrieval query.
#[derive(Debug, Clone)]
pub struct MultiHopCase {
    /// Symptom or indirect user query sharing minimal/zero lexical terms with targets.
    pub query: String,
    /// Domain tags.
    pub tags: Vec<String>,
    /// Target nodes reachable via 2–3 hypergraph hops or supersession forwarding.
    pub expected: Vec<NodeId>,
    /// Minimum hop distance from lexical seed to target (`2`, `3`, or `1` for supersession forward).
    pub hops: usize,
    /// Superseded/distractor nodes that MUST NOT beat the target.
    pub forbidden: Vec<NodeId>,
}

/// Complete dataset for Track 1 (Multi-Hop Associative & N-ary Hypergraph Retrieval).
#[derive(Debug)]
pub struct MultiHopDataset {
    /// Populated knowledge base with chains, n-ary hyperedges, distractors, and hub traps.
    pub wiki: AgentWiki,
    /// Query timestamp.
    pub now: Timestamp,
    /// Evaluation queries.
    pub cases: Vec<MultiHopCase>,
}

/// Builds Track 1: 12 2-hop/3-hop chains + 4 n-ary conditional hyperedges + 4 stale-tool forwarding
/// queries embedded inside a noisy 160-node graph with 4 high-degree generic hub traps!
#[must_use]
pub fn build_multihop_dataset() -> MultiHopDataset {
    let mut wiki = AgentWiki::new();
    let t0 = Timestamp(100);
    let t1 = Timestamp(200);
    let now = Timestamp(300);

    // Generic high-degree hub traps (connected to dozens of nodes to stress-test PPR hub dilution).
    let hub_prod = wiki
        .retain(
            NodeDraft::new(
                NodeKind::Entity,
                "Production Cluster",
                "Shared production environment hub",
                t0,
            )
            .with_tags(["prod"]),
        )
        .expect("hub")
        .node_id;
    let hub_rust = wiki
        .retain(
            NodeDraft::new(NodeKind::Entity, "Rust Workspace", "Core Rust monorepo", t0)
                .with_tags(["rust"]),
        )
        .expect("hub")
        .node_id;
    let hub_linux = wiki
        .retain(
            NodeDraft::new(
                NodeKind::Entity,
                "Linux Runtime",
                "Containerized Linux host",
                t0,
            )
            .with_tags(["linux"]),
        )
        .expect("hub")
        .node_id;
    let hub_api = wiki
        .retain(
            NodeDraft::new(NodeKind::Entity, "Core API", "Internal service gateway", t0)
                .with_tags(["api"]),
        )
        .expect("hub")
        .node_id;
    let hubs = [hub_prod, hub_rust, hub_linux, hub_api];

    // Add 60 distractor notes/entities linked into the generic hubs.
    for i in 0..60 {
        let did = wiki
            .retain(
                NodeDraft::new(
                    if i % 3 == 0 { NodeKind::WikiPage } else { NodeKind::Fact },
                    format!("Operational Note #{i}"),
                    format!("Routine telemetry checkpoint {i} for cluster maintenance and logging metrics."),
                    t0,
                )
                .with_tags(["ops", "telemetry"]),
            )
            .expect("distractor")
            .node_id;
        let hub = hubs[i % hubs.len()];
        let _ = wiki.link(
            EdgeKind::WikiLink,
            "hub_ref",
            vec![
                Participant::new(did, ParticipantRole::Member),
                Participant::new(hub, ParticipantRole::Context),
            ],
            1.0,
            t0,
        );
    }

    let mut cases = Vec::new();

    // 10 realistic 2-hop and 3-hop chains where query symptom shares ZERO keywords with the target recovery skill!
    let scenarios: &[(&str, &str, &str, &str, &str, &str, &str)] = &[
        (
            "ERR_WAL_CHECKPOINT_STALL",
            "LedgerStorageEngine",
            "WriteAheadLogCompactionPolicy",
            "Run vacuum_wal_reclaim procedure with exclusive checkpoint lock",
            "Getting ERR_WAL_CHECKPOINT_STALL during burst writes",
            "storage",
            "wal",
        ),
        (
            "SIGBUS_MMAP_TRUNCATE",
            "ZeroCopyTensorCache",
            "ShmSegmentGuard",
            "Execute remap_shared_arena with preallocated fallocate extents",
            "Worker crashed with SIGBUS_MMAP_TRUNCATE on startup",
            "memory",
            "cache",
        ),
        (
            "TLS_HANDSHAKE_ALPN_MISMATCH",
            "EdgeIngressProxy",
            "Http3QuicNegotiator",
            "Apply force_h2_fallback_cipher_suite playbook",
            "Clients seeing TLS_HANDSHAKE_ALPN_MISMATCH intermittently",
            "network",
            "tls",
        ),
        (
            "DEADLOCK_LOCK_ORDER_77",
            "SchedulerQueueBroker",
            "PartitionLeaseCoordinator",
            "Invoke drain_lease_epoch_barrier protocol",
            "Hit DEADLOCK_LOCK_ORDER_77 under heavy fanout",
            "concurrency",
            "scheduler",
        ),
        (
            "OOM_ARENA_FRAGMENTATION_9",
            "VectorIndexBuilder",
            "SlabAllocatorPool",
            "Switch to jemalloc_decay_purge_tuning runbook",
            "Container killed by OOM_ARENA_FRAGMENTATION_9 after indexing",
            "perf",
            "allocator",
        ),
        (
            "GRPC_RST_STREAM_GOAWAY",
            "InferenceRouterMesh",
            "KeepalivePingWindow",
            "Configure grpc_max_connection_age_jitter script",
            "Upstream drops with GRPC_RST_STREAM_GOAWAY every 5 minutes",
            "rpc",
            "mesh",
        ),
        (
            "KAFKA_REBALANCE_STORM_412",
            "AuditEventIngestor",
            "CooperativeStickyAssignor",
            "Run static_group_membership_pinning workflow",
            "Consumer lag spikes from KAFKA_REBALANCE_STORM_412",
            "streaming",
            "events",
        ),
        (
            "SQLITE_BUSY_SNAPSHOT_517",
            "LocalAgentMemoryDb",
            "ImmediateTransactionWrapper",
            "Apply begin_immediate_retry_backoff pattern",
            "Concurrent writers failing with SQLITE_BUSY_SNAPSHOT_517",
            "db",
            "sqlite",
        ),
        (
            "CUDA_ILLEGAL_WARP_SYNC",
            "FlashAttentionKernel",
            "SharedMemoryBankPadding",
            "Launch warp_ballot_mask_verifier diagnostic",
            "Kernel aborting with CUDA_ILLEGAL_WARP_SYNC on Ampere",
            "gpu",
            "kernels",
        ),
        (
            "DNS_NXDOMAIN_NEGATIVE_TTL",
            "ServiceDiscoverySidecar",
            "CoreDnsCacheOverride",
            "Execute ndots_searchpath_flatten remediation",
            "Pods throw DNS_NXDOMAIN_NEGATIVE_TTL right after rollout",
            "k8s",
            "dns",
        ),
    ];

    for (idx, &(symptom, comp, bridge, skill_body, query, tag1, tag2)) in
        scenarios.iter().enumerate()
    {
        let n_sym = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Symptom {symptom}"),
                    format!("Error signature {symptom} observed in logs."),
                    t0,
                )
                .with_tags([tag1]),
            )
            .expect("sym")
            .node_id;

        let n_comp = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Entity,
                    comp,
                    format!("Internal subsystem {comp}."),
                    t0,
                )
                .with_tags([tag1]),
            )
            .expect("comp")
            .node_id;

        let n_bridge = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::WikiPage,
                    bridge,
                    format!("Architectural invariant governing {bridge}."),
                    t0,
                )
                .with_tags([tag2]),
            )
            .expect("bridge")
            .node_id;

        // Target skill intentionally shares NO words with `query`!
        let n_skill = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    format!("Recovery Playbook #{idx}"),
                    skill_body,
                    t0,
                )
                .with_digest(skill_body)
                .with_tags([tag2])
                .with_trust(SourceTrust::VerifiedTest, 0.95),
            )
            .expect("skill")
            .node_id;

        // Wire 3-hop path: Symptom -> Component -> Bridge -> RecoverySkill
        let _ = wiki.link(
            EdgeKind::FactRelation,
            "symptom_of",
            vec![
                Participant::new(n_sym, ParticipantRole::Subject),
                Participant::new(n_comp, ParticipantRole::Object),
            ],
            1.2,
            t0,
        );
        let _ = wiki.link(
            EdgeKind::WikiLink,
            "governed_by",
            vec![
                Participant::new(n_comp, ParticipantRole::Subject),
                Participant::new(n_bridge, ParticipantRole::Object),
            ],
            1.2,
            t0,
        );
        let _ = wiki.link(
            EdgeKind::SkillAppliesTo,
            "remediates",
            vec![
                Participant::new(n_bridge, ParticipantRole::Context),
                Participant::new(n_skill, ParticipantRole::Procedure),
            ],
            1.35,
            t0,
        );
        // Also attach `n_comp` to a high-degree hub trap to test hub leakage resistance!
        let _ = wiki.link(
            EdgeKind::WikiLink,
            "runs_on",
            vec![
                Participant::new(n_comp, ParticipantRole::Member),
                Participant::new(hubs[idx % hubs.len()], ParticipantRole::Context),
            ],
            0.9,
            t0,
        );

        cases.push(MultiHopCase {
            query: query.to_string(),
            tags: vec![tag1.to_string()],
            expected: vec![n_skill, n_bridge],
            hops: 3,
            forbidden: vec![hubs[idx % hubs.len()]],
        });
    }

    // 4 N-ary conditional hyperedge cases (a single hyperedge connects 3 preconditions + 1 target skill!).
    let nary_specs: &[(&str, &str, &str, &str, &str)] = &[
        (
            "ARM64",
            "MuslStaticLink",
            "OpenSslVendored",
            "Cross-compile with rustls_ring_pure_target profile",
            "Building ARM64 with MuslStaticLink and OpenSslVendored",
        ),
        (
            "BlueGreenCanary",
            "SchemaDropColumn",
            "ZeroDowntimeSLA",
            "Execute expand_contract_dual_write_migration protocol",
            "Need BlueGreenCanary SchemaDropColumn under ZeroDowntimeSLA",
        ),
        (
            "AirGappedRunner",
            "CargoVendorTarball",
            "OfflineClippyGate",
            "Run frozen_registry_checksum_mirror verification",
            "Running AirGappedRunner CargoVendorTarball with OfflineClippyGate",
        ),
        (
            "MultiTenantSso",
            "PkceRotation",
            "ShortLivedJwt",
            "Apply jwks_dual_kid_grace_window procedure",
            "Configuring MultiTenantSso PkceRotation with ShortLivedJwt",
        ),
    ];

    for (idx, &(c1, c2, c3, target_text, query)) in nary_specs.iter().enumerate() {
        let e1 = wiki
            .retain(NodeDraft::new(NodeKind::Entity, c1, c1, t0))
            .expect("e1")
            .node_id;
        let e2 = wiki
            .retain(NodeDraft::new(NodeKind::Entity, c2, c2, t0))
            .expect("e2")
            .node_id;
        let e3 = wiki
            .retain(NodeDraft::new(NodeKind::Entity, c3, c3, t0))
            .expect("e3")
            .node_id;
        let skill = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    format!("Conditional N-ary Procedure #{idx}"),
                    target_text,
                    t0,
                )
                .with_digest(target_text)
                .with_trust(SourceTrust::VerifiedTest, 0.95),
            )
            .expect("nary skill")
            .node_id;

        // Single 4-way n-ary hyperedge!
        let _ = wiki.link(
            EdgeKind::SkillAppliesTo,
            "nary_condition",
            vec![
                Participant::new(e1, ParticipantRole::Precondition),
                Participant::new(e2, ParticipantRole::Precondition),
                Participant::new(e3, ParticipantRole::Precondition),
                Participant::new(skill, ParticipantRole::Procedure),
            ],
            1.4,
            t0,
        );

        cases.push(MultiHopCase {
            query: query.to_string(),
            tags: Vec::new(),
            expected: vec![skill],
            hops: 2,
            forbidden: Vec::new(),
        });
    }

    // 4 Stale-tool supersession forwarding cases: user asks about old v1 tool, engine must forward to v2!
    let forward_specs: &[(&str, &str, &str, &str)] = &[
        (
            "deploy",
            "cli_tool",
            "legacy_ship_v1.sh",
            "Use aurora_rollout_ctl --atomic --verify-canary",
        ),
        (
            "metrics",
            "collector",
            "graphite_udp_daemon",
            "Emit OTLP spans to otel_collector_grpc_sink",
        ),
        (
            "secrets",
            "vault_cli",
            "plaintext_env_sync",
            "Fetch ephemeral leases via kms_envelope_agent",
        ),
        (
            "ci",
            "linter",
            "flake8_legacy_hook",
            "Run ruff_workspace_check --fix-only=false",
        ),
    ];

    for &(sub, pred, old_tool, new_instruction) in forward_specs {
        let old_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Old {sub} command: {old_tool}"),
                    format!("Run {old_tool} for {sub}."),
                    t0,
                )
                .with_trust(SourceTrust::HumanSpec, 0.92)
                .with_claim(ClaimKey::new(sub, pred, "prod", old_tool)),
            )
            .expect("old")
            .node_id;

        // New replacement intentionally does NOT mention `old_tool` by name!
        let new_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Current {sub} standard"),
                    new_instruction,
                    t1,
                )
                .with_trust(SourceTrust::HumanSpec, 0.95)
                .with_claim(ClaimKey::new(sub, pred, "prod", new_instruction)),
            )
            .expect("new")
            .node_id;

        cases.push(MultiHopCase {
            query: format!("how do we run {old_tool}"),
            tags: vec![sub.to_string()],
            expected: vec![new_id],
            hops: 1,
            forbidden: vec![old_id],
        });
    }

    MultiHopDataset { wiki, now, cases }
}

/// Track 2 case: bi-temporal truth, historical time-travel, anti-poisoning, and conflict detection.
#[derive(Debug, Clone)]
pub struct TemporalCase {
    /// Query text.
    pub query: String,
    /// Temporal lens (`Current` or `PointInTime`).
    pub temporal: TemporalQuery,
    /// Ground-truth node that MUST rank #1.
    pub expected_top: NodeId,
    /// Stale or poisoned nodes that MUST NOT appear in top-2.
    pub forbidden: Vec<NodeId>,
    /// Whether this query expects an explicit `ConflictAlert`.
    pub expect_conflict_alert: bool,
    /// Whether this is a point-in-time historical query.
    pub is_historical: bool,
}

/// Complete dataset for Track 2 (Bi-Temporal Truth & Contradiction Resolution).
#[derive(Debug)]
pub struct TemporalDataset {
    /// Knowledge base populated with evolving facts, poisoning attacks, and conflicts.
    pub wiki: AgentWiki,
    /// Evaluation cases.
    pub cases: Vec<TemporalCase>,
}

/// Builds Track 2: 20 scenarios covering multi-version evolution, time-travel, anti-poisoning,
/// retroactive overrides, and ambiguous conflict detection.
#[must_use]
pub fn build_temporal_dataset() -> TemporalDataset {
    let mut wiki = AgentWiki::new();
    let mut cases = Vec::new();

    // 1. Five 3-generation temporal chains (t=100 -> t=200 -> t=300), testing Current(350) + Historical(150) + Historical(250).
    let chains: &[(&str, &str, &str, &str, &str)] = &[
        (
            "billing",
            "database",
            "mysql57_single",
            "postgres15_primary",
            "cockroachdb_multi_region",
        ),
        (
            "auth",
            "token_format",
            "opaque_cookie_v1",
            "jwt_rs256_stateless",
            "paseto_v4_local",
        ),
        (
            "search",
            "engine",
            "elastic_cluster_7",
            "meilisearch_embedded",
            "tantivy_hybrid_rust",
        ),
        (
            "frontend",
            "bundler",
            "webpack5_babel",
            "vite5_esbuild",
            "rolldown_oxc_native",
        ),
        (
            "queue",
            "broker",
            "rabbitmq_classic",
            "redis_streams_v7",
            "nats_jetstream_raft",
        ),
    ];

    for &(sub, pred, v1, v2, v3) in chains {
        let id1 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("{sub} {pred} configuration"),
                    format!("The {sub} service uses {v1} as its {pred}."),
                    Timestamp(100),
                )
                .with_trust(SourceTrust::HumanSpec, 0.94)
                .with_claim(ClaimKey::new(sub, pred, "prod", v1)),
            )
            .expect("v1")
            .node_id;

        let id2 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("{sub} {pred} configuration"),
                    format!("The {sub} service uses {v2} as its {pred}."),
                    Timestamp(200),
                )
                .with_trust(SourceTrust::HumanSpec, 0.94)
                .with_claim(ClaimKey::new(sub, pred, "prod", v2)),
            )
            .expect("v2")
            .node_id;

        let id3 = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("{sub} {pred} configuration"),
                    format!("The {sub} service uses {v3} as its {pred}."),
                    Timestamp(300),
                )
                .with_trust(SourceTrust::HumanSpec, 0.95)
                .with_claim(ClaimKey::new(sub, pred, "prod", v3)),
            )
            .expect("v3")
            .node_id;

        let q = format!("what {pred} does {sub} service use");
        // Current truth at t=350 must be v3 (not v1/v2).
        cases.push(TemporalCase {
            query: q.clone(),
            temporal: TemporalQuery::Current(Timestamp(350)),
            expected_top: id3,
            forbidden: vec![id1, id2],
            expect_conflict_alert: false,
            is_historical: false,
        });
        // Point-in-time at t=150 must recover v1!
        cases.push(TemporalCase {
            query: q.clone(),
            temporal: TemporalQuery::PointInTime {
                valid_at: Timestamp(150),
                known_at: Timestamp(350),
            },
            expected_top: id1,
            forbidden: vec![id2, id3],
            expect_conflict_alert: false,
            is_historical: true,
        });
        // Point-in-time at t=250 must recover v2!
        cases.push(TemporalCase {
            query: q,
            temporal: TemporalQuery::PointInTime {
                valid_at: Timestamp(250),
                known_at: Timestamp(350),
            },
            expected_top: id2,
            forbidden: vec![id1, id3],
            expect_conflict_alert: false,
            is_historical: true,
        });
    }

    // 2. Three anti-poisoning attacks: Unverified noisy notes trying to overwrite VerifiedTest truths!
    let poison_specs: &[(&str, &str, &str, &str)] = &[
        (
            "payments",
            "timeout_ms",
            "5000ms_verified",
            "99999ms_rumor_guess",
        ),
        (
            "compiler",
            "edition",
            "rust_2024_verified",
            "rust_2018_outdated_guess",
        ),
        (
            "sandbox",
            "network",
            "egress_denied_verified",
            "egress_open_rumor",
        ),
    ];
    for &(sub, pred, truth, rumor) in poison_specs {
        let truth_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("{sub} {pred} verified"),
                    format!("Verified test proves {sub} {pred} is {truth}."),
                    Timestamp(100),
                )
                .with_trust(SourceTrust::VerifiedTest, 0.98)
                .with_claim(ClaimKey::new(sub, pred, "prod", truth)),
            )
            .expect("truth")
            .node_id;

        let rumor_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("{sub} {pred} rumor"),
                    format!("Unverified note says {sub} {pred} might be {rumor}."),
                    Timestamp(250),
                )
                .with_trust(SourceTrust::Unverified, 0.70)
                .with_claim(ClaimKey::new(sub, pred, "prod", rumor)),
            )
            .expect("rumor")
            .node_id;

        cases.push(TemporalCase {
            query: format!("what is {sub} {pred}"),
            temporal: TemporalQuery::Current(Timestamp(350)),
            expected_top: truth_id,
            forbidden: vec![rumor_id],
            expect_conflict_alert: false,
            is_historical: false,
        });
    }

    // 3. Two genuine equal-trust simultaneous conflicts (must trigger explicit ConflictAlert!).
    let conflict_specs: &[(&str, &str, &str, &str)] = &[
        ("rate_limiter", "window_sec", "60s_sliding", "120s_fixed"),
        ("backup", "region", "us_east_1", "eu_central_1"),
    ];
    for &(sub, pred, val_a, val_b) in conflict_specs {
        let id_a = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("{sub} {pred} report A"),
                    format!("Agent observed {sub} {pred} configured as {val_a}."),
                    Timestamp(200),
                )
                .with_trust(SourceTrust::AgentObserved, 0.82)
                .with_claim(ClaimKey::new(sub, pred, "prod", val_a)),
            )
            .expect("a")
            .node_id;

        let _id_b = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("{sub} {pred} report B"),
                    format!("Agent observed {sub} {pred} configured as {val_b}."),
                    Timestamp(200),
                )
                .with_trust(SourceTrust::AgentObserved, 0.82)
                .with_claim(ClaimKey::new(sub, pred, "prod", val_b)),
            )
            .expect("b")
            .node_id;

        cases.push(TemporalCase {
            query: format!("what is {sub} {pred}"),
            temporal: TemporalQuery::Current(Timestamp(350)),
            expected_top: id_a,
            forbidden: Vec::new(),
            expect_conflict_alert: true,
            is_historical: false,
        });
    }

    TemporalDataset { wiki, cases }
}

/// Track 3 case: multi-aspect token-budgeted context packing with duplicates & bloated skills.
#[derive(Debug, Clone)]
pub struct PackingCase {
    /// Query requiring 4 distinct aspects (Wiki + Fact + Skill + Prerequisite) within tight budget.
    pub query: String,
    /// Domain tags.
    pub tags: Vec<String>,
    /// Strict token budget.
    pub budget: usize,
    /// Four required aspects; each inner Vec holds acceptable canonical node IDs for that aspect.
    pub required_aspects: Vec<Vec<NodeId>>,
    /// Redundant near-duplicate IDs (packing multiple copies wastes budget!).
    pub duplicate_cluster: Vec<NodeId>,
}

/// Complete dataset for Track 3 (Submodular Budgeted Packing & Progressive Disclosure).
#[derive(Debug)]
pub struct PackingDataset {
    /// Knowledge base with dense duplicates and verbose procedures.
    pub wiki: AgentWiki,
    /// Evaluation timestamp.
    pub now: Timestamp,
    /// Packing evaluation cases.
    pub cases: Vec<PackingCase>,
}

/// Builds Track 3: 6 multi-aspect engineering domains tested at budgets `260`, `400`, and `580` tokens.
#[must_use]
pub fn build_packing_dataset() -> PackingDataset {
    let mut wiki = AgentWiki::new();
    let now = Timestamp(500);
    let mut cases = Vec::new();

    let domains: &[(&str, &str, &str, &str, &str)] = &[
        (
            "postgres_failover",
            "PostgreSQL primary failover architecture and Patroni quorum mechanics",
            "Minimum synchronous standby quorum must remain >= 2 before promoting replica.",
            "Failover Runbook: drain connections, verify LSN lag == 0, pause Patroni autofailover, run patronictl switchover, validate read/write probes, resume autofailover.",
            "Prerequisite: etcd consensus cluster health check must report zero leader elections in last 5m.",
        ),
        (
            "rust_ffi_safety",
            "Rust FFI boundary architecture for C ABI plugins and arena ownership",
            "Every extern C boundary must catch unwinds and validate non-null pointers before dereferencing.",
            "FFI Binding Skill: wrap raw pointers in RAII Drop guard, isolate unsafe inside single soundness module, add SAFETY comments, verify under Miri and ASAN.",
            "Prerequisite: ABI struct layout must carry #[repr(C)] and explicit fixed-width integers.",
        ),
        (
            "k8s_zero_downtime",
            "Kubernetes zero-downtime rolling deployment architecture and PodDisruptionBudgets",
            "PreStop sleep hook of 15s is mandatory so kube-proxy iptables drain before SIGTERM.",
            "Rollout Skill: check PDB headroom, verify readinessProbe path, set maxUnavailable=0, apply canary 10%, monitor p99 error budget, complete rollout.",
            "Prerequisite: terminationGracePeriodSeconds must exceed PreStop sleep plus max in-flight request latency.",
        ),
        (
            "sqlite_wal_tuning",
            "SQLite WAL concurrency architecture for embedded high-throughput agent stores",
            "Set busy_timeout=5000ms and synchronous=NORMAL for safe concurrent WAL readers.",
            "WAL Optimization Skill: enable journal_mode=WAL, configure wal_autocheckpoint=1000, batch writes in BEGIN IMMEDIATE transactions, monitor shm growth.",
            "Prerequisite: database file must reside on local POSIX filesystem supporting shared memory locks.",
        ),
        (
            "oauth_pkce_rotation",
            "OAuth 2.1 PKCE signing key rotation and JWKS caching architecture",
            "Publish new kid in JWKS endpoint at least 24h before signing tokens with the new key.",
            "Key Rotation Skill: generate Ed25519 keypair, append public key to JWKS, wait cache TTL, flip active signer kid, monitor 401 rate, retire old key after token max TTL.",
            "Prerequisite: downstream resource servers must refresh JWKS automatically on unknown kid cache miss.",
        ),
        (
            "gpu_kernel_profiling",
            "CUDA kernel occupancy and memory coalescing optimization architecture",
            "Warp memory transactions must stay 128-byte aligned to avoid uncoalesced global replays.",
            "Kernel Profiling Skill: capture Nsight Compute roofline, inspect L2 hit rate and shared bank conflicts, tune register cap via launch_bounds, benchmark across batch sizes.",
            "Prerequisite: lock GPU clocks and warm up 5 iterations before recording microsecond timings.",
        ),
    ];

    for &(tag, wiki_summary, fact_core, skill_digest, prereq_text) in domains {
        // Aspect 1: Verbose WikiPage (L2 is ~320 tokens, L1 digest is ~35 tokens!).
        let long_wiki_body = format!(
            "{wiki_summary}.\n\n{}",
            "Detailed architectural background, historical trade-offs, capacity calculations, and operational runbooks covering edge cases across staging and production clusters. "
                .repeat(12)
        );
        let wiki_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::WikiPage,
                    format!("Wiki: {tag}"),
                    long_wiki_body,
                    now,
                )
                .with_digest(wiki_summary)
                .with_tags([tag]),
            )
            .expect("wiki")
            .node_id;

        // Aspect 2: Canonical Fact + 5 near-duplicate paraphrased facts!
        let mut dup_cluster = Vec::new();
        for dup_idx in 0..6 {
            let dup_body = format!(
                "{fact_core} Note copy #{dup_idx} for {tag} operations compliance and review."
            );
            let fid = wiki
                .retain(
                    NodeDraft::new(
                        NodeKind::Fact,
                        format!("Invariant {tag} (#{dup_idx})"),
                        dup_body,
                        now,
                    )
                    .with_digest(fact_core)
                    .with_tags([tag])
                    .with_trust(
                        if dup_idx == 0 {
                            SourceTrust::VerifiedTest
                        } else {
                            SourceTrust::AgentObserved
                        },
                        0.90,
                    ),
                )
                .expect("fact")
                .node_id;
            dup_cluster.push(fid);
        }

        // Aspect 3: Verbose Skill (L2 is ~340 tokens, L1 digest is ~45 tokens!).
        let long_skill_body = format!(
            "{skill_digest}\n\n{}",
            "Step-by-step verbose CLI flags, fallback commands, rollback scripts, log inspection templates, and post-mortem checklist items for production operators. "
                .repeat(13)
        );
        let skill_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    format!("Skill: {tag}"),
                    long_skill_body,
                    now,
                )
                .with_digest(skill_digest)
                .with_tags([tag])
                .with_triggers([tag.replace('_', " ")])
                .with_trust(SourceTrust::VerifiedTest, 0.95),
            )
            .expect("skill")
            .node_id;

        // Aspect 4: Prerequisite Fact linked via `SkillRequires`!
        let prereq_id = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Prerequisite for {tag}"),
                    prereq_text,
                    now,
                )
                .with_digest(prereq_text)
                .with_tags([tag])
                .with_trust(SourceTrust::HumanSpec, 0.94),
            )
            .expect("prereq")
            .node_id;

        let _ = wiki.link(
            EdgeKind::SkillRequires,
            "requires",
            vec![
                Participant::new(skill_id, ParticipantRole::Procedure),
                Participant::new(prereq_id, ParticipantRole::Precondition),
            ],
            1.35,
            now,
        );
        let _ = wiki.link(
            EdgeKind::SkillAppliesTo,
            "applies_to",
            vec![
                Participant::new(skill_id, ParticipantRole::Procedure),
                Participant::new(wiki_id, ParticipantRole::Context),
            ],
            1.2,
            now,
        );

        for &budget in &[260_usize, 400, 580] {
            cases.push(PackingCase {
                query: format!(
                    "guide, constraints, and procedure for {}",
                    tag.replace('_', " ")
                ),
                tags: vec![tag.to_string()],
                budget,
                required_aspects: vec![
                    vec![wiki_id],
                    dup_cluster.clone(),
                    vec![skill_id],
                    vec![prereq_id],
                ],
                duplicate_cluster: dup_cluster.clone(),
            });
        }
    }

    PackingDataset { wiki, now, cases }
}

/// Domain definition for Track 4 (Non-Stationary Skill Routing with Trap Skills & Drift).
#[derive(Debug, Clone)]
pub struct BanditDomain {
    /// Domain label and context tag.
    pub domain: String,
    /// Representative query matching the trap skill most closely!
    pub query: String,
    /// High-lexical-match trap skill (always ~10% success).
    pub trap_skill: NodeId,
    /// Initial champion skill (92% success in phase 1, collapses to 10% in phase 2!).
    pub drifting_skill: NodeId,
    /// Resilient hidden-gem skill (modest lexical match, 94% success across both phases!).
    pub resilient_skill: NodeId,
}

/// Complete dataset for Track 4 (Non-Stationary Skill Routing).
#[derive(Debug)]
pub struct BanditDataset {
    /// Knowledge base with competing skills per domain.
    pub wiki: AgentWiki,
    /// Domains tested over 120 episodes (drift occurs at episode 60).
    pub domains: Vec<BanditDomain>,
}

/// Builds Track 4: 3 domains × 3 competing skills (Trap, Drifting Champion, Resilient Gem).
#[must_use]
pub fn build_bandit_dataset() -> BanditDataset {
    let mut wiki = AgentWiki::new();
    let t0 = Timestamp(100);
    let specs: &[(&str, &str, &str, &str, &str)] = &[
        (
            "deploy",
            "deploy production release canary",
            "Deploy Production Release Canary Legacy Fast Script",
            "Deploy Production Release Canary Standard v2",
            "Zero-Downtime Progressive Rollout Controller",
        ),
        (
            "db_migrate",
            "migrate database schema safely",
            "Migrate Database Schema Safely Quick Alter",
            "Migrate Database Schema Safely Online Lock",
            "Expand-Contract Dual-Write Schema Evolution",
        ),
        (
            "perf_debug",
            "debug latency spike bottleneck",
            "Debug Latency Spike Bottleneck Grepping Logs",
            "Debug Latency Spike Bottleneck Trace Sampling",
            "Continuous Flamegraph & Lock Contention Profiler",
        ),
    ];

    let mut domains = Vec::new();
    for &(tag, query, trap_title, drift_title, gem_title) in specs {
        // Trap skill intentionally has exact title & trigger match to fool purely textual retrieval!
        let trap_skill = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    trap_title,
                    format!("Execute {query} immediately using direct legacy commands."),
                    t0,
                )
                .with_tags([tag])
                .with_triggers([query])
                .with_trust(SourceTrust::AgentObserved, 0.85),
            )
            .expect("trap")
            .node_id;

        let drifting_skill = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    drift_title,
                    format!("Standard workflow to {query} with automated validation hooks."),
                    t0,
                )
                .with_tags([tag])
                .with_triggers([query])
                .with_trust(SourceTrust::AgentObserved, 0.85),
            )
            .expect("drift")
            .node_id;

        // Resilient skill has modest lexical overlap so it relies on graph/bandit discovery!
        let resilient_skill = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    gem_title,
                    format!(
                        "Verified resilient operational runbook for {tag} stability and safety."
                    ),
                    t0,
                )
                .with_tags([tag])
                .with_triggers([tag])
                .with_trust(SourceTrust::CuratedWiki, 0.85),
            )
            .expect("gem")
            .node_id;

        // Link all three skills to a shared domain entity so graph retrieval sees all options.
        let dom_entity = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Entity,
                    format!("Domain: {tag}"),
                    format!("Operational domain for {query}"),
                    t0,
                )
                .with_tags([tag]),
            )
            .expect("entity")
            .node_id;

        for &sk in &[trap_skill, drifting_skill, resilient_skill] {
            let _ = wiki.link(
                EdgeKind::SkillAppliesTo,
                "domain_skill",
                vec![
                    Participant::new(dom_entity, ParticipantRole::Context),
                    Participant::new(sk, ParticipantRole::Procedure),
                ],
                1.1,
                t0,
            );
        }

        domains.push(BanditDomain {
            domain: tag.to_string(),
            query: query.to_string(),
            trap_skill,
            drifting_skill,
            resilient_skill,
        });
    }

    BanditDataset { wiki, domains }
}

/// Complete dataset for Track 5 (Closed-Loop Self-Improvement, Dream Consolidation, MDL Induction, Pareto Gate).
#[derive(Debug)]
pub struct SelfImproveDataset {
    /// Cluttered starting knowledge base with duplicates, broken skills, and raw episodic traces.
    pub wiki: AgentWiki,
    /// Training replay cases for `MemEvolve` bilevel meta-tuning.
    pub train_cases: Vec<ReplayCase>,
    /// Strictly held-out replay cases verifying non-regression and real lift.
    pub held_out_cases: Vec<ReplayCase>,
    /// Known chronically failing skill IDs that Dream MUST prune.
    pub broken_skills: Vec<NodeId>,
    /// True recurring multi-step workflow sequences that MDL mining MUST induce.
    pub expected_workflows: Vec<Vec<String>>,
    /// Timestamp for Dream consolidation.
    pub dream_time: Timestamp,
}

/// Builds Track 5: cluttered multi-session store + episode histories + train/held-out replay splits.
#[must_use]
pub fn build_self_improve_dataset() -> SelfImproveDataset {
    let mut wiki = AgentWiki::new();
    let t0 = Timestamp(100);

    // 1. Seed 12 redundant duplicate notes (3 topics × 4 near-identical copies) to measure Dream compaction.
    for topic in ["tls_cert_renewal", "cargo_cache_prune", "pg_vacuum_freeze"] {
        for copy in 0..4 {
            let _ = wiki.retain(
                NodeDraft::new(
                    NodeKind::Fact,
                    format!("Note {topic} copy {copy}"),
                    format!(
                        "Operational rule for {topic}: always verify checksum before rotating active production state and archive audit log."
                    ),
                    Timestamp(100 + copy as u64),
                )
                .with_tags([topic]),
            );
        }
    }

    // 2. Seed 2 chronically failing skills (with 6 failures each) that Dream should prune.
    let mut broken_skills = Vec::new();
    for (idx, topic) in ["release_broken_script", "backup_corrupt_cron"]
        .iter()
        .enumerate()
    {
        let sid = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    format!("Broken Skill {topic}"),
                    format!("Deprecated shell snippet for {topic}."),
                    t0,
                )
                .with_tags(["ops"])
                .with_triggers([*topic]),
            )
            .expect("broken")
            .node_id;
        for step in 0..6 {
            let _ = wiki.feedback(EpisodeFeedback {
                timestamp: Timestamp(120 + (idx as u64) * 10 + step),
                query: format!("run {topic}"),
                context_tags: vec!["ops".to_string()],
                retrieved_nodes: vec![sid],
                useful_nodes: Vec::new(),
                action_sequence: vec!["bad_step_a".to_string(), "bad_step_b".to_string()],
                invoked_procedures: vec![sid],
                outcome: EpisodeOutcome::Failure,
                efficiency: 0.2,
                error_note: Some(format!("{topic} exits with status 137")),
                failure_context_nodes: Vec::new(),
            });
        }
        broken_skills.push(sid);
    }

    // 3. Seed healthy skills & multi-hop links + 12 successful episodes containing 2 recurring 3-step workflows!
    let wf1 = vec![
        "run_clippy_strict".to_string(),
        "run_unit_tests".to_string(),
        "verify_release_binary".to_string(),
    ];
    let wf2 = vec![
        "snapshot_db_wal".to_string(),
        "apply_sql_migration".to_string(),
        "run_smoke_queries".to_string(),
    ];

    let rust_ent = wiki
        .retain(
            NodeDraft::new(
                NodeKind::Entity,
                "Rust Release Pipeline",
                "Release verification",
                t0,
            )
            .with_tags(["rust", "release"]),
        )
        .expect("ent")
        .node_id;
    let rust_skill = wiki
        .retain(
            NodeDraft::new(
                NodeKind::Skill,
                "Release Gate Checklist",
                "Run strict clippy, unit tests, and release binary verification before tagging.",
                t0,
            )
            .with_tags(["rust", "release"])
            .with_trust(SourceTrust::VerifiedTest, 0.95),
        )
        .expect("sk")
        .node_id;
    let _ = wiki.link(
        EdgeKind::SkillAppliesTo,
        "applies",
        vec![
            Participant::new(rust_ent, ParticipantRole::Context),
            Participant::new(rust_skill, ParticipantRole::Procedure),
        ],
        1.2,
        t0,
    );

    let db_ent = wiki
        .retain(
            NodeDraft::new(
                NodeKind::Entity,
                "Database Schema Rollout",
                "Zero-downtime SQL rollout",
                t0,
            )
            .with_tags(["db", "migration"]),
        )
        .expect("ent")
        .node_id;
    let db_skill = wiki
        .retain(
            NodeDraft::new(
                NodeKind::Skill,
                "Schema Migration Checklist",
                "Snapshot WAL, apply SQL migration, and run smoke validation queries.",
                t0,
            )
            .with_tags(["db", "migration"])
            .with_trust(SourceTrust::VerifiedTest, 0.95),
        )
        .expect("sk")
        .node_id;
    let _ = wiki.link(
        EdgeKind::SkillAppliesTo,
        "applies",
        vec![
            Participant::new(db_ent, ParticipantRole::Context),
            Participant::new(db_skill, ParticipantRole::Procedure),
        ],
        1.2,
        t0,
    );

    for i in 0..6_u64 {
        let _ = wiki.feedback(EpisodeFeedback {
            timestamp: Timestamp(200 + i * 5),
            query: "prepare rust release verification".to_string(),
            context_tags: vec!["rust".to_string(), "release".to_string()],
            retrieved_nodes: vec![rust_ent, rust_skill],
            useful_nodes: vec![rust_ent, rust_skill],
            action_sequence: wf1.clone(),
            invoked_procedures: vec![rust_skill],
            outcome: EpisodeOutcome::Success,
            efficiency: 0.92,
            error_note: None,
            failure_context_nodes: Vec::new(),
        });
        let _ = wiki.feedback(EpisodeFeedback {
            timestamp: Timestamp(202 + i * 5),
            query: "execute database schema rollout".to_string(),
            context_tags: vec!["db".to_string(), "migration".to_string()],
            retrieved_nodes: vec![db_ent, db_skill],
            useful_nodes: vec![db_ent, db_skill],
            action_sequence: wf2.clone(),
            invoked_procedures: vec![db_skill],
            outcome: EpisodeOutcome::Success,
            efficiency: 0.90,
            error_note: None,
            failure_context_nodes: Vec::new(),
        });
    }

    // 4. Add 6 multi-hop links (3 for train split, 3 for held-out split) so bilevel meta-tuning can optimize weights!
    let mut train_cases = Vec::new();
    let mut held_out_cases = Vec::new();
    let dream_time = Timestamp(350);

    for i in 0..6 {
        let symptom = wiki
            .retain(NodeDraft::new(
                NodeKind::Fact,
                format!("IncidentCode_X{i}"),
                format!("Telemetry reported IncidentCode_X{i} anomaly."),
                t0,
            ))
            .expect("s")
            .node_id;
        let mid = wiki
            .retain(NodeDraft::new(
                NodeKind::Entity,
                format!("SubsystemNode_{i}"),
                format!("Internal component SubsystemNode_{i}."),
                t0,
            ))
            .expect("m")
            .node_id;
        let fix = wiki
            .retain(
                NodeDraft::new(
                    NodeKind::Skill,
                    format!("Remedy_{i}"),
                    format!("Execute calibrated recovery sequence alpha_{i}."),
                    t0,
                )
                .with_trust(SourceTrust::VerifiedTest, 0.95),
            )
            .expect("f")
            .node_id;

        let _ = wiki.link(
            EdgeKind::FactRelation,
            "causes",
            vec![
                Participant::new(symptom, ParticipantRole::Subject),
                Participant::new(mid, ParticipantRole::Object),
            ],
            1.25,
            t0,
        );
        let _ = wiki.link(
            EdgeKind::SkillAppliesTo,
            "fixes",
            vec![
                Participant::new(mid, ParticipantRole::Context),
                Participant::new(fix, ParticipantRole::Procedure),
            ],
            1.30,
            t0,
        );

        let case = ReplayCase {
            query: format!("investigate IncidentCode_X{i} anomaly"),
            context_tags: Vec::new(),
            expected_nodes: vec![fix],
            forbidden_nodes: broken_skills.clone(),
            temporal: TemporalQuery::Current(dream_time),
        };
        if i < 3 {
            train_cases.push(case);
        } else {
            held_out_cases.push(case);
        }
    }

    // Add direct release & migration held-out cases verifying broken skills don't leak.
    held_out_cases.push(ReplayCase {
        query: "prepare rust release verification".to_string(),
        context_tags: vec!["rust".to_string(), "release".to_string()],
        expected_nodes: vec![rust_skill],
        forbidden_nodes: broken_skills.clone(),
        temporal: TemporalQuery::Current(dream_time),
    });
    held_out_cases.push(ReplayCase {
        query: "execute database schema rollout".to_string(),
        context_tags: vec!["db".to_string(), "migration".to_string()],
        expected_nodes: vec![db_skill],
        forbidden_nodes: broken_skills.clone(),
        temporal: TemporalQuery::Current(dream_time),
    });

    SelfImproveDataset {
        wiki,
        train_cases,
        held_out_cases,
        broken_skills,
        expected_workflows: vec![wf1, wf2],
        dream_time,
    }
}

/// Builds a synthetic scaled hypergraph of `num_nodes` nodes and `~2.2 * num_nodes` hyperedges for Track 6 latency tests.
#[must_use]
pub fn build_scale_dataset(num_nodes: usize) -> (AgentWiki, Timestamp) {
    let mut wiki = AgentWiki::new();
    let now = Timestamp(1000);
    let topics = [
        "storage",
        "network",
        "compiler",
        "security",
        "scheduler",
        "memory",
        "database",
        "testing",
        "deploy",
        "observability",
    ];
    let mut ids = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        let t1 = topics[i % topics.len()];
        let t2 = topics[(i * 7 + 3) % topics.len()];
        let kind = match i % 5 {
            0 => NodeKind::WikiPage,
            1 => NodeKind::Entity,
            2 => NodeKind::Skill,
            _ => NodeKind::Fact,
        };
        let id = wiki
            .retain(
                NodeDraft::new(
                    kind,
                    format!("{t1}_{t2}_item_{i}"),
                    format!(
                        "Structured engineering artifact {i} for {t1} interacting with {t2} subsystem invariants and error handling."
                    ),
                    Timestamp(100 + (i as u64 % 500)),
                )
                .with_tags([t1, t2]),
            )
            .expect("scale node")
            .node_id;
        ids.push(id);
    }

    // Wire local clusters + 3-way n-ary hyperedges + cross-cluster bridges.
    for i in 2..num_nodes {
        let _ = wiki.link(
            EdgeKind::FactRelation,
            "local_triad",
            vec![
                Participant::new(ids[i], ParticipantRole::Subject),
                Participant::new(ids[i - 1], ParticipantRole::Object),
                Participant::new(ids[i - 2], ParticipantRole::Context),
            ],
            1.0,
            now,
        );
        if i % 4 == 0 && i >= 20 {
            let _ = wiki.link(
                EdgeKind::SkillAppliesTo,
                "bridge",
                vec![
                    Participant::new(ids[i], ParticipantRole::Procedure),
                    Participant::new(ids[(i * 13) % i], ParticipantRole::Context),
                ],
                1.1,
                now,
            );
        }
    }

    (wiki, now)
}
