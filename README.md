<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Release][release-shield]][release-url]
[![M8ven Score](https://m8ven.ai/badge/mcp/aswin402-agent-wiki-rs-uvq8ch?v=58d752d0d8edfaa8104f1f0bdab68099)](https://m8ven.ai/mcp/aswin402-agent-wiki-rs-uvq8ch?s=readme)
[![Rust][rust-badge]][rust-url]
[![Zero Dependencies][zero-deps-shield]][repo-url]
[![License][license-shield]][license-url]
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]

<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://github.com/aswin402/agent_wiki_rs">
    <img src="assets/logo.svg" alt="agent_wiki_rs logo" width="96" height="96">
  </a>

  <h3 align="center">agent_wiki_rs</h3>

  <p align="center">
    A zero-dependency, pure-Rust <strong>Bi-Temporal Attributed Hypergraph Knowledge, Skill, Workflow &amp; Self-Improvement Engine</strong> for AI Agent Harnesses.
    <br />
    <a href="docs/RESEARCH_AND_ARCHITECTURE.md"><strong>Explore the architecture »</strong></a>
    <br />
    <br />
    <a href="docs/EXTERNAL_BENCHMARK_SHOWDOWN.md">External Showdown</a>
    &middot;
    <a href="docs/BENCHMARK_LOG.md">50-Track Benchmarks</a>
    &middot;
    <a href="CHANGELOG.md">Changelog (v0.26.0)</a>
    &middot;
    <a href="https://github.com/aswin402/agent_wiki_rs/issues/new">Report Bug</a>
    &middot;
    <a href="https://github.com/aswin402/agent_wiki_rs/issues/new">Request Feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#architecture">Architecture</a></li>
        <li><a href="#key-mathematical-innovations">Key Mathematical Innovations</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li><a href="#benchmarks">Benchmarks</a></li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#cli-quickstart">CLI Quickstart</a></li>
        <li><a href="#mcp-server-integration">MCP Server Integration</a></li>
        <li><a href="#rust-library-api">Rust Library API</a></li>
      </ul>
    </li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

---

<!-- ABOUT THE PROJECT -->
## About The Project

Modern AI agent harnesses (**Claude Code**, **Codex CLI**, **OpenCode**, **Hermes Agent**, **Oh My Pi**, **Mercury Agent**, **Prime Agent**) excel at tool execution, yet their knowledge layers still fragment across flat markdown notes, isolated `SKILL.md` directories, naive RAG chunk buckets, and unverified self-edits:

- **Skills & wikis don't talk to each other** — a failing skill never updates a wiki invariant, and an updated architecture fact never stops a stale skill from firing.
- **Top-$k$ retrieval wastes tokens** — redundant near-duplicate notes and verbose skill files blow context budgets.
- **Append-only memory rots** — outdated facts coexist with current truth and noisy agent guesses poison verified specs.
- **Text-only routing repeats broken skills** — keyword-stuffed trap or regressed skills keep getting selected despite repeated failures.

**`agent_wiki_rs`** solves these problems in a single, blazing-fast, **zero-dependency safe Rust** engine (`unsafe_code = "forbid"`) that unifies **wikis, knowledge graphs, skills, workflows, and execution episodes** into one **Bi-Temporal Attributed Hypergraph** with formal belief revision, submodular token-budget packing, and Pareto-gated self-improvement.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Architecture

```mermaid
flowchart TD
    Harness["AI Agent Harness (CLI / Rust API / MCP stdio)"]
    Harness -->|"wiki_sync / wiki_ingest_transcript"| Ingest["Markdown, SKILL.md, Polyglot Code (file:line) & Transcript Extractor"]
    Harness -->|"wiki_retain / wiki_file_back"| AGM["Bi-Temporal AGM Belief Revision + Subjective Logic"]
    Harness -->|"wiki_search / wiki_pack / wiki_research"| Retrieve["5-Stage Cognitive-Spectral Engine + 3-Pass DeepResearch"]
    Harness -->|"wiki_feedback"| Feedback["Discounted Bandits, Page-Hinkley Drift & Pitfalls"]
    Harness -->|"wiki_reflect / wiki_lint"| Dream["Dream Consolidation, MDL Workflows & 5-Check Structural Lint"]

    Ingest --> AGM
    AGM --> HG[("Bi-Temporal Attributed Hypergraph\n(RawSource, WikiPage, Entity/Code, Fact, Skill, Workflow, Episode)")]
    HG --> Retrieve
    Retrieve --> Packer["CELF Multi-Resolution Submodular Knapsack Packer"]
    Packer -->|"L0 / L1 / L2 Packet + Mermaid + file:line"| Harness

    Feedback --> HG
    Dream --> Gate["Held-Out Pareto Non-Regression Gate + Bilevel Meta-Tuner"]
    Gate -->|"Promote Validated Workflows & Weights"| HG
    HG <-->|"compile-wiki / serve"| MD["Compiled Obsidian/DeepWiki Tree (INDEX.md, GRAPH.md, log.md, LINT_REPORT.md) + Local Web UI"]
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Key Mathematical Innovations

| Layer | Algorithm / Logic | Problem Solved |
|---|---|---|
| **Data Substrate** | **Typed Bi-Temporal Attributed Hypergraph** + `L0`/`L1`/`L2` tiers | Unifies wikis, $n$-ary facts, skills, workflows, and episodes with native progressive disclosure |
| **Epistemic Truth** | **AGM Belief Revision + Subjective Logic** ($\omega = (b, d, u, a)$) | Separates real-world `valid_time` from `tx_time`, blocks low-trust poisoning, preserves time-travel history, flags true conflicts |
| **Multi-Hop Recall** | **Conjunctive Heat Kernel Hypergraph Diffusion ($k \ge 1$)** | Soft logical AND-gate synergy ($1 + 0.65 \ln c$) on $n$-ary hyperedges + asymmetric `Old → New` supersession forwarding |
| **Zero-Dep Semantics** | **`ColBERT`-Style Late-Interaction `MaxSim` over 128-dim PPMI** | Matches pure zero-overlap synonyms locally with calibrated out-of-domain abstention (`abstained = true`) |
| **Skill Routing** | **Expected-Utility Bandits + Page-Hinkley Drift Detection** | Scores procedural skills by $\text{rel}^\eta \cdot \text{bandit}^\kappa$ with context-conditioned Beta shrinkage and ~1-episode drift recovery |
| **Context Packing** | **Novelty-Discounted CELF Submodular Knapsack** | Picks both *which* nodes and *which zoom tier* (`L0`/`L1`/`L2`) to maximize coverage under a hard token budget with zero redundancy |
| **Self-Improvement** | **MDL Workflow Induction + Dream + Held-Out Pareto Gate** | Compiles repeated multi-step traces into workflows via Minimum Description Length and blocks any regressive candidate (`0` regressions) |
| **DeepResearch & Code** | **3-Pass Hypergraph Expansion + 8-Language Call/Boundary/SQL Parser** | Indexes `.rs/.ts/.py/.go/.java/.cs/.cpp/.sql` symbols, `CodeCalls`/`CodeExtends`, CLI/HTTP/MCP/ENV boundaries, surfaces zero-overlap prerequisites & pitfalls, and compounds answers via `--file-back` |
| **Topology & Impact** | **Tarjan SCC + Kahn Layering + Reverse-Dependency Blast Radius** | Auto-detects zero-in-degree entry points, circular dependency cycles, C4 layers, bottom-up subsystem trees, and exact downstream code + doc + `SKILL.md` blast radius |
| **Context Compression & KV Cache** | **`SmartCrusher` + Reversible `CCR` + `CacheAligner`** | Compresses raw JSON/logs/code by 69–94% preserving 100% of errors behind content-addressed `ccr_<hex>` lossless lookup, and partitions stable context prefixes before `<!-- CACHE_BREAKPOINT -->` for 100% KV-cache hits |
| **Hierarchical Work Contracts** | **`DOX` `AGENTS.md` Tree + Constraint-Weakening Guard + Lint #10** | Compiles root/child `AGENTS.md` trees with `Child DOX Index`, resolves root-to-target inheritance before editing, and blocks child rules weakening parent hard invariants or stale post-edit DOX passes |
| **Open Knowledge Interop** | **Google Cloud `OKF` v0.3 Bundle Export / Import / Validator** | Binds external cloud/data `resource:` URIs (`bigquery://`, `postgres://`, `dashboard://`), preserves custom YAML frontmatter losslessly (v5 snapshots), and emits self-contained Git-native OKF v0.3 bundles |
| **Structural Health, Drift & Shield** | **11-Check `lint` + Three-Stream Drift + `AgentShield`** | Catches orphans, broken links, gaps, conflicts, AGM stale syntheses, SCC cycles, complexity hotspots, doc-vs-code drift, DOX & Ontology violations, prompt injection & leaked secrets |
| **SkillOpt Text-Space Evolution** | **Bounded Patch Algebra + Tabu Buffer + Exact `McNemar`/Bootstrap CI** | Iteratively patches `Skill` Markdown rules under a decaying `lr` budget with contrastive episode mining, persistent rejected-edit tabu memory, and non-destructive `stage -> adopt / rollback` |
| **Universal Skill Packaging** | **C3.1–C3.3 Patterns + Test How-To + Master Router Skill + `llms.txt`** | Extracts design patterns, runnable test tutorials (`Demonstrates`), `OpenAPI`/`.ipynb`/`llms.txt`, and compiles drop-in Claude/Codex/OpenCode/Cursor/`llms.txt` skill packages |
| **Continuous Learning & Hooks** | **Project-Scoped Instincts + Lifecycle Hooks + `PreCompact`** | Isolates project habits (`0%` leak), auto-promotes universal habits at ≥2 projects, clusters mature instincts into skills, and preserves state across context compaction |
| **WAL & Real-Time Watch** | **Checksummed Append-Only WAL + Stat-Cached `watch` Engine** | Persists high-frequency mutations in $O(1)$ microseconds (`228.9×` faster than full snapshot rewrite) with crash-tail recovery, atomic compaction, and sub-millisecond live workspace sync + `AgentShield`/`Drift`/`DOX` alerts |
| **Live A/B & External Evals** | **Subprocess CLI `live-ab` + `LoCoMo` / `LongMemEval` / `SWE-bench`** | Evaluates real agent harnesses head-to-head with Exact `McNemar`, Bootstrap 95% CI & token-savings tracking, and ingests standard external benchmark datasets natively |
| **Pinned Core RAM & `wiki://` VFS** | **CAS Core Memory Blocks + Bloom-Backed Revision-Cached `VfsIndex`** | Bounds pinned agent RAM (`persona`/`human`/`shared/*`) with optimistic CAS, `AgentShield`, KV-prefix pinning & tight-budget safety floors, and searches `wiki://` in `225 µs` warm via 2048-bit chance-corrected Bloom filters, subtree pruning, hypergraph bridges & audited `RetrievalTrajectory` |
| **Ontology, Auto-Router & `MemOS`** | **Strict-Boundary `is_a` Ontology + 6-Intent Auto-Router + Idempotent `MemCube` + 2nd-Order `MemScheduler`** | Expands abstract taxonomy queries with zero false positives + Lint #11, auto-routes queries across 6 strategies with `PascalCase` impact targets (`ask`), enforces RBAC ACLs, TTL expiry & idempotent/v2-superseding `.memcube.json` sharing, and predicts next-turn hot context via discounted 2nd-order Markov transitions |
| **Closed-Loop Self-Improvement OS** | **Bullet Credit + Online Nudge + `ACE` Curator + Trace-Mined `GEPA` + `Sleep-Time Compute` + `session_search` + Chained Ledger** | Attributes failures to exact ACE bullets (filtering harmful rules at `L1`/`L2` pre-sleep), detects explicit & implicit corrections across 10 slots (`0%` FP), searches past episodes/`observations.jsonl` in `2 µs`, evolves skills/tool descriptions/blocks autonomously from execution traces behind an Anti-Goodhart lock, runs idempotent watermarked lifecycle hooks, and supports surgical stacked rollback |
| **Hybrid Graph+RAG Fusion** | **Contextual Tri-Graph Chunker + Pure-`std` `Int8` HNSW + 2-Phase `ArchRAG` Communities + `PCST` + `PathRAG` + `Global`/`Dual`/`DRIFT`** | Chunks long docs with `[Doc > H2 > H3]` breadcrumbs & zero-LLM `MentionsEntity` hyperedges (`100%` needle recall), searches `5K` quantized vectors in `25 µs` (`100%` R@10, `9.9×` vs exact), synthesizes corpus-wide `Global`/`DRIFT` themes via MMR-diversified 2-phase Louvain communities (`100%` vs `40%` local-only), recovers zero-prize multi-hop `PCST` bridges, prunes `100%` noisy 1-hop distractors into ascending-reliability `PathRAG` chains, and decomposes compound queries with strict bi-temporal truth |
| **`OpenViking` + `GraphRAG` Synthesis (`v0.6.0`)** | **Entity Resolution + `LazyGraphRAG` Budget-`q` + Dynamic Community Pruning + Covariates/Citations + Auto-Tune + 6-Cat Taxonomy + Cross-Turn `dedup_turns` + `TypedQuery`** | Canonicalizes duplicate aliases (`WAL` ↔ `Write-Ahead Log`) while protecting numbered versions (`Shard 1` ≠ `Shard 2`), prunes irrelevant Level-1 macro community subtrees top-down, emits bi-temporal Covariates & verifiable `[Data: Nodes (...); ...]` citations, auto-tunes corpus stopwords/ontology zero-LLM, protects historical `Event` memories from time decay across `wiki://user\|agent/memories/...`, cuts repeated multi-turn tokens **`80%`** via `dedup_turns`, commits `ov_wm_v2` + `memory_diff.json`, and decomposes multi-scope prompts across `Resource` + `Memory` + `Skill` |
| **`LEANN` + `MarkItDown` Frontier (`v0.9.0`)** | **Zero-Vector CSR Graph Pruning + Two-Level `AQ → EQ` Recompute + `MetadataFilter` + `MerkleTree` + Pure-`std` `DEFLATE`/ZIP + 11-Format `MarkItDown` Pipeline** | Discards 100% of stored dense vectors (`>90%` storage reduction via CSR + 128-bit WHT sketches), recomputes only ~`4–20%` of candidate embeddings on the fly with exact pre-filtering (`ext==rs AND path^=src/`), prunes unchanged directories in $O(1)$ via bottom-up Merkle hashes, and converts `.docx`/`.xlsx`/`.pptx`/`.pdf`/`.epub`/`.odt`/`.html`/`.csv`/`.eml`/`.xml`/`.zip` straight into the Tri-Graph with zero external crates |
| **`TurboQuant` + `petgraph` + `ast-grep` + `Stack Graphs` (`v0.10.0`)** | **2/4-Bit Lloyd-Max + 1-Bit `QJL` Byte-LUT + Dominators/SPOF/BiDijkstra/Cycle-Breakers + `VF2` Motifs + Pure-`std` `ast-grep` CST + File-Incremental Stack Graphs & Stanzas** | Compresses dense embeddings `6.1–15.5×` with zero training and unbiased 1-bit QJL residuals + 100% quantization-bound recall under 95%-selective filters, pinpoints choke-points/SPOFs/cycle-breakers & shortest belief-weighted paths, matches exact typed/forbidden `VF2` graph motifs, runs structural `$VAR`/`$$$` + `inside`/`has`/`follows`/`precedes` code rules, resolves disambiguated zero-LSP `goto-def`/`find-refs`, and wires declarative `.agent_wiki/stanzas.yaml` graphs |
| **`Signet` Governance + `Skill-Distill` + Privacy & 3-Step Progressive Retrieval (`v0.11.0–v0.12.0`)** | **Pure-`std` SHA-256 / SHA-512 / RFC 8032 `Ed25519` / RFC 8785 `JCS` / Persisted v8+WAL RFC 6962 Merkle Log + SHACL & W3C `PROV-O` + Live Subprocess `Skill-Distill` + Auto-Privacy + 3-Step `search → timeline → get`** | Certifies skills with public-key-verifiable RFC 8032 `Ed25519` signatures & persisted Merkle proofs (with instant `Revoked` kill-switch cascades blocking retrieval, `skill_packager`, & `memcube`); runs real clean-room subprocess $k$-of-$n$ distillation straight from episodes or Claude/Codex JSONL logs; auto-scrubs `<private>` & credentials across hooks/sessions/transcripts; caps per-source crowding; and completes 3-step ACL-safe progressive retrieval (`search → timeline → get_nodes`) |
| **Git Memory Branching + PMI `CO_ACCESSED` + `mem0` Lifecycle & EventBus (`v0.13.0`)** | **Copy-on-Write Branches & 3-Way AGM Merge + PMI Hub-Suppressed `CoAccessed` & $O(Q)$ Queue + `SoftPenalty` + `immutable` / `memory_history` / `mem_upsert` + Dynamic `RetrievalCriteria` / Schema Export + `MemoryEventBus`** | Isolates speculative subagent edits on named Schema `v9` branches with 3-way Subjective-Logic AGM merge & evidence-carrying cherry-picks; discovers zero-overlap associative `CoAccessed` links while suppressing noisy hubs; enables opt-in `SoftPenalty` cross-project recall without breaking RBAC; guards invariants with `immutable` locks, line-diff `memory_history`, and zero-churn `NOOP` upserts; re-scores dynamically via runtime `RetrievalCriteria`; exports structured JSON schemas; and streams lifecycle events to NDJSON/webhooks |
| **Hash-Pinned Charts + KV-Aligned Proxy + `OKF` v0.3 Attestation + `MemOS` Lifecycle (`v0.14.0`)** | **`capn-hook` SHA-256/CST Worktree Charts + `headroom` Tool-Schema `CacheAligner` / Live-Zone Proxy / Diff & CST `SmartCrusher` + `OKF` v0.3 Trust Tiers / Ed25519 `Attested Computation` / `viz.html` + `MemOS` 3-Tier `MemLifecycle` / Priority `MemTaskScheduler` / Multi-Modal `MemReader`** | Pins codebase discoveries to FIPS 180-4 file & `ast-grep` symbol hashes (auto-invalidating on edit and auto-restoring on revert/worktree); aligns tool schemas & stabilizes volatile system tokens while compressing only live-zone tool outputs (`86.6%` savings, 100% prefix KV-cache hit); enforces OKF trust downgrade, soft `stale_after`, Ed25519 computation proofs & standalone `viz.html`; promotes `L1→L2→L3` into pinned Core Blocks; schedules priority-budgeted ticks; and routes files/diffs/logs/transcripts through one redacted, idempotent `MemReader` front door |
| **Incremental Lineage + `NodeSet`s/`DataPoint`s + Git `MemFS` & `.af` Bundles (`v0.15.0`)** | **`CocoIndex` Dataflow Lineage Table / Function Memoization / Cascading Orphan Delete & CST `SplitRecursively` + `Cognee` Hyperedge `feedback_weight` / `memify()` / Materialized `NodeSet`s (`BelongsToSet`) / `DataPoint` `index_fields` + `Letta` Bi-Directional Git `MemFS` (`system/` vs `reference/`) & SHA-256 `.af` Agent File** | Enforces `Target = F(Source)` preserving unchanged symbol IDs on edit and cleanly archiving orphans on file delete; chunks code along real CST boundaries; learns per-edge retrieval utility & auto-distills `coding_rules`; enables overlapping `NodeSet` algebra (`Any`/`All`/`Exclude`) & noise-free structured `DataPoint` indexing; projects live memory into a Git-committed progressive `MemFS` tree; and exports/imports complete stateful agents in a tamper-evident `.af` bundle |
| **Wiki LSP + Mermaid Canvas + Team RBAC + `PageIndexForest` & Skill Factory (`v0.16.0`)** | **`iwe` Pure-`std` Wiki LSP 3.17 / Graph `squash` / Refactor / `DOT` + `TencentDB` Mermaid `WorkingCanvas` / Enterprise Team RBAC / 4-Layer Pyramid + `OpenKB` Multi-Doc `PageIndexForest` / Cross-Page Synthesis / Zero-Episode Skill Factory** | Brings zero-dep IDE navigation (`definition`, `references`, `hover` with belief/OKF/Signet, `codeAction`) and cycle-safe graph squashing; compresses debugging traces into Mermaid canvases with byte-exact CCR drill-down; enforces Team RBAC + Fixed Asset Bindings + `L3→L0` pyramids; prunes unrelated docs in `PageIndexForest`; and compiles cross-page contradictions & zero-episode `SHACL`-clean `SKILL.md`s |
| **Hardening + Interned Incremental IR + `.awbin` + 2026 Anti-Poisoning & Cognitive Frontier (`v0.17.0`)** | **LSP/CSRF/SSRF/MCP/Timeout Hardening + `TermId(u32)` Incremental `LexicalIndex` & Flat Trigram Arena + SHA-256 `.awbin` Binary Store + Write-Channel Taint / Anti-FARMA `PoEM` / `MIND` + `StateMem` / `Kumiho` / `JAM` / `MemSkill`** | Locks down every local server/subprocess boundary; cuts 5K–25K retrieval p50 latency `22.6%–33.0%` (`15 µs` 1-node incremental sync); cuts snapshot size up to `48%` (`0.52×`) with SHA-256 tamper protection & `WorkingCanvas` persistence; stops untrusted L3 crystallization, forged reasoning attacks (`Ed25519` + RFC 6962 Merkle), and read-time injection hijacks; propagates AGM supersessions to downstream dependents; synthesizes prospective future triggers; falls back to JIT `PageIndexForest`+`CCR`; and evolves Pareto-gated memory policies |
| **Symbolic Reasoning + Decision Precedents + Focal/Post-Processing + Exact ANN (`v0.18.0`)** | **`Semantica` Semi-Naive Recursive `Datalog` + Proof Trees / Decision Precedents / 13-Relation Allen Interval Algebra + `Graphiti` Focal Center-Node Reranker / Edge-Level `invalid_at` / `SearchRecipe`s + `LlamaIndex` `SentenceWindow` / `AutoMerging` / `LongContextReorder` + `pgContext` Two-Phase Exact FP32 ANN / `Facets` / `Group-By` / Keyset `Scroll`** | Derives transitive multi-hop facts & proof trees without an LLM; surfaces past failed/succeeded decision precedents; invalidates stale edges without duplicating living entities; boosts focal module/user facts; merges sibling chunks & orders prompts at outer edges against *"lost in the middle"*; and re-verifies exact FP32 + live ACL/TTL/revocation over quantized ANN with analytical facets & keyset scroll |
| **Semantic SQL Layer + $O(1)$ MentalModels/`CARA` + YAML/Spatial + Causal Chains (`v0.19.0`)** | **`NVIDIA/auto-ontology` Semantic Metric Catalog / KMB Steiner SQL Join Planner / `check_answerable` Gate + `Hindsight` Compiled Standing `MentalModel`s ($O(1)$ `2µs` + SHA-256 Staleness) / `CARA` Dispositions + `Hyper-Extract` Zero-LLM YAML $n$-ary Templates / WGS84 Haversine & Hierarchical Spatial Filters + `graphrag-rs` Allen-13 Causal Chain Pruning / Symbolic Anchors / Dynamic Multi-Signal Edge Weights** | Prevents hallucinated SQL joins & formulas with certified metrics, fan-out chasm warnings & pre-execution answerability gating; serves standing reflections in `2 µs` with automatic supersession invalidation & persona-specific epistemic strictness; compiles semi-structured docs into true spatio-temporal $n$-ary hyperedges; and prunes anachronistic causal hops while grounding abstract nodes to code/schema symbols |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

* [![Rust][rust-badge]][rust-url]
* [![Cargo][cargo-badge]][cargo-url]
* [![MCP][mcp-badge]][mcp-url]
* [![Zero External Crates][zero-deps-shield]][repo-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- BENCHMARKS -->
## Benchmarks

Measured deterministically across **42 adversarial evaluation tracks** (`forge run --release --bin agent-wiki-bench`) against standard harness baselines (`FlatBM25`, `HybridRRF`, `BinaryGraphPPR`). See the full `v1 → v33` iteration log in [docs/BENCHMARK_LOG.md](docs/BENCHMARK_LOG.md).

| Track & Metric | FlatBM25 (FTS5-like) | HybridRRF (QMD-like) | BinaryGraphPPR (GraphRAG-like) | **`agent_wiki_rs` v0.19.0** |
|---|---:|---:|---:|---:|
| **T1 — Multi-Hop Recall@5 / MRR / NDCG@10** | 44.4% / 0.173 / 0.275 | 47.2% / 0.179 / 0.272 | 80.6% / 0.319 / 0.516 | **100.0% / 0.944 / 0.961** |
| **T1 — 3-Hop Hit@5 / Hub-Clean%** | 50.0% / 77.8% | 60.0% / 77.8% | 40.0% / 44.4% | **100.0% / 100.0%** |
| **T2 — Current / StaleSupp / Historical Acc** | 50% / 0% / 50% | 30% / 0% / 50% | 50% / 0% / 50% | **100% / 100% / 100%** |
| **T2 — Epistemic Conflict Detection F1** | 0.000 | 0.000 | 0.000 | **1.000** |
| **T3 — Aspect Coverage@Budget / Redundancy (↓)** | 47.2% / 0.715 | 69.4% / 0.393 | 50.0% / 0.463 | **100.0% / 0.000** |
| **T3 — Information Density (Aspects / 100 tok)** | 0.731 | 0.814 | 0.648 | **2.377** |
| **T4 — Skill Routing (All / Post-Drift)** | 26.7% / 13.3% | 26.7% / 13.3% | 26.7% / 13.3% | **88.3% / 85.0%** |
| **T4 — Cumulative Regret (↓) / Adapt Lag (↓)** | 84.40 / 20.0ep | 84.40 / 20.0ep | 84.40 / 20.0ep | **5.62 / 0.7ep** |
| **T4B — Context Split (PG / SQLite) + Pitfall** | — | — | — | **100% / 100% / Blocked** |
| **T5 — Held-Out Lift / Harmful Candidate Gate** | — | — | — | **0.930 → 1.000 / Rejected 1/1** |
| **T6 — Search p50 (500 / 2k / 5k / 10k nodes)** | — | — | — | **698µs / 855µs / 983µs / 1.27ms** |
| **T6 — Dream Consolidation (5k / 10k nodes)** | — | — | — | **30.9 ms / 56.3 ms** |
| **T7 — Auto-Transcript Temporal / Synonym@3** | 33.3% / 0.0% | 33.3% / 12.5% | — | **100.0% / 100.0%** |
| **T7 — Cross-Session Hop / Abstention Safety** | 50.0% / 68.8% | 50.0% / 77.1% | — | **100.0% / 100.0%** |
| **T8 — Repo Incremental Sync QA / Skip** | — | — | — | **100.0% / 5/5 (0.37ms)** |
| **T9 — Code `file:line` / 5-Check Lint / File-Back** | — | — | — | **100% / 5/5 / MRR +1.000** |
| **T10 — 3-Pass DeepResearch / Pitfalls / Mermaid** | 66.7% / 0.0% (1-shot) | — | — | **100% / 100% / 100%** |
| **T11 — Tarjan SCC F1 / Entry-Leaf / Impact R&P** | — | — | — | **1.000 / 100% / 100% & 100%** |
| **T12 — C4 Rubric / Multimodal Mermaid / Static Site** | — | — | — | **100% / 100% / 0.27 ms** |
| **T13 — Scope Leak / Global Promo / Shield F1 / PreCompact** | — | — | — | **0.0% / 100% / 1.000 / 100%** |
| **T14 — CI/Docker Ops QA / Inc Wiki Skip / Side-Ch / Eval** | — | — | — | **100% / 100% / -91.7% tok / 100%** |
| **T15 — SkillOpt Pass Lift / Tabu Skips / Stat False Promo / Rollback** | — | — | — | **0→100% (+0.75) / 2 / 0.0% / Exact** |
| **T16 — 3-Stream Drift F1 / Patterns / Router Acc / Packaged** | — | — | — | **1.000 / 5 / 100.0% / 28 files** |
| **T17 — SmartCrusher JSON / Log / Code / Anomalies / KV-Cache Hit** | 0% / 0% / 0% / — / 0% | — | — | **92.7% / 94.2% / 69.9% / 100% / 100%** |
| **T18 — DOX Chain / DOX Guards / OKF v0.3 Valid & Round-Trip** | — | — | — | **100% / 100% / Exact & 100%** |
| **T19 — WAL Write Speedup (2.5k) / Crash Recovery / Watch Acc** | — | — | — | **240.4× (`73µs`) / Exact / 100% (`0.07ms`)** |
| **T20 — Live CLI A/B (`McNemar` p) / LoCoMo / LongMemEval / SWE-bench** | — | — | — | **12.5→100% (`p=.0156`, -80.6% tok) / 100 / 100 / 100%** |
| **T21 — Core Blocks (ACL/CAS/Shield/KV) & `wiki://` VFS Recursive / Bridge** | — | — | — | **100% / 100% KV / 100% Top-1 (3 pruned) / Bridge** |
| **T22 — Ontology `is_a` / 6-Intent Router / ACL Leak / TTL / Prefetch@3** | — | — | — | **0→100% / 100% / 0.0% Leak / Exact / 100%** |
| **T23 — Adversarial 2K-Node OS-Context (Deep-4 VFS / Ont FP / 12-Router / Drift+2nd / Cube / WAL+v6)** | — | — | — | **100% (`223µs` warm) / 0 FP / 100% / Exact / Exact** |
| **T24 — `Evo-Memory` 50-Task Lifelong Self-Improvement (Wave 1→5 / Steps / ACE Collapse / GEPA / Goodhart / Ledger)** | 0.0% (Stateless) | 0.0% (Naive Collapse) | — | **40→100% / 2.8→1.0 / 100% / +0.575 / 3/3 Blocked / Exact** |
| **T25 — Autonomous Loop (Bullet Credit / Hooks / `session_search` 1K / Trace GEPA / 6-Slot Implicit / 25K Synonym Scale)** | — | — | — | **Pre-Sleep Filtered / Exact / 100% @ `2.0µs` / `+1.000` / 100% / 100% @ `1.09ms`** |
| **T26 — Hybrid Graph+RAG Fusion (Tri-Graph Chunks / PCST & PathRAG / 5-Domain Global / `Int8` HNSW 5K / Compound+BiTemp)** | 75.0% (Naive Chunks) | 40.0% (Local-Only) | — | **100% / 100% Bridge & Prune / 100% Global / 100% @ `34µs` (`8.3×`) / Exact** |
| **T27 — 4-Bit Neural & Frontier IR (`Model2Vec-Q4` / `RaBitQ-4bit` HNSW 2.5K / `MUVERA` / `TemporalAnchor` / `MemR³` / `PageIndex` / `BMW`)** | — | — | — | **`6.40×` (`0.9976` cos) / 100% @ `51µs` (`5.57×`) / Top-1 / 100% / Exact / Tree / Exact (18 blk skip)** |
| **T28 — `v0.5.0` Production Frontier (4-Bit `MaxSim` / `MemR³` SPO / Rich Code Bodies / `.rq4` Cache / Parallel Sync / Hot WAND)** | — | — | — | **Exact / 100.0% / Exact / Exact (`41µs` load) / Deterministic / Exact** |
| **T29 — `v0.6.0` `OpenViking` + `Microsoft GraphRAG` Frontier (ER / `LazyGraphRAG`+`q` / DynComm Prune / Covariates+Citations / Auto-Tune / 6-Cat+Event / `dedup_turns` / `session commit` / `TypedQuery`)** | — | — | — | **Exact / Exact / `6` Pruned / Exact / Exact / Exact / `-80.0%` tok / Exact / 3-Scope Exact** |
| **T30 — `v0.7.0` Algorithmic Purification & Non-Dev Generalization (Closed-Loop `CorpusProfile` / Shannon Entropy + Graph Risks / Non-Dev Corpus-Affinity / Ontology+IDF Slots / Z-Score + German Drain Anomaly / Token DOX + Onto Semantic)** | — | — | — | **Exact / Exact / Exact / Exact / Exact / Exact** |
| **T31 — `v0.8.0` `Ragas` + `graphrag-rs` Frontier (Incremental Delta Communities / LRU `SemanticQueryCache` / `ROGRAG` Symbolic+Fallback / Pure-`std` `Ragas` Triad+Agentic / `FileBack` Faithfulness Critic Gate / Synthetic KG Eval Gen)** | — | — | — | **Exact / Exact / Exact / Exact / Exact / 100% Pass** |
| **T32 — `v0.9.0` `LEANN` + `MarkItDown` Frontier (`LEANN` CSR >90% Savings + `.leann` / Two-Level `AQ→EQ` / `MetadataFilter` + Cache / `MerkleTree` Prune / Pure-`std` `DEFLATE`+Guards / 11-Format `MarkItDown` + Sync)** | — | — | — | **Exact (`90.6%` live) / Exact (`4.4%` recomp) / Exact / Exact / Exact / Exact** |
| **T33 — `v0.10.0` `TurboQuant` + `petgraph` + `ast-grep` + `Stack Graphs` Frontier (`TurboQuant` 2/4b+QJL+LUT+Sync / Dom+SPOF+BiDijk+Cycles / `VF2`+`ROGRAG` / `ast-grep` CST+Rel+Fix / Stack Graphs / Stanzas+Sync)** | — | — | — | **Exact (`6.1–9.9×` live) / Exact / Exact / Exact / Exact / Exact** |
| **T34 — `v0.11.0` `Signet` Crypto Governance + `Skill-Distill` + Privacy + Diversity + `timeline` (`SHA-256`+`JCS`+`RFC6962` / `SHACL`+`Certify`+`Revoke` / `k`-of-`n`+Leak / Write-Time Redact / Diversity Cap / ACL `timeline`)** | — | — | — | **Exact / Exact / Exact (`3/3`) / Exact / Exact / Exact** |
| **T35 — `v0.12.0` Production Closure (`RFC 8032 Ed25519`+PubKey / v8+WAL Persist+Pack/Cube / Auto-Privacy Hooks+Sess+Tr / 3-Step Batch `L2`+ACL / Live Subprocess Distill+JSONL/Ep)** | — | — | — | **Exact / Exact / Exact / Exact / Exact (`3/3`)** |
| **T36 — `v0.13.0` `mem0` + `sediment` + `axonio-sdk` Frontier (Branch+AGM Merge+Pick / PMI `CoAccessed`+Queue / `SoftPenalty`+RBAC / `immutable`+History+Upsert / Criteria+Categories+Export / EventBus+v9)** | — | — | — | **Exact / Exact / Exact / Exact / Exact / Exact** |
| **T37 — `v0.14.0` `capn-hook` + `headroom` + `OKF` v0.3 + `MemOS` Frontier (Charts+Worktree+v10 / Align+Diff+Proxy / OKF Trust+Attest+Viz / 3-Tier Lifecycle+Pin / Priority-Budgeted Scheduler / Unified `MemReader`)** | — | — | — | **Exact / Exact / Exact / Exact / Exact / Exact** |
| **T38 — `v0.15.0` `CocoIndex` + `Cognee` + `Letta` Frontier (Lineage+Memo+Delete / `SplitRecursively` CST / Edge `feedback_weight`+`memify` / `NodeSet`s+`DataPoint` `index_fields` / Git `MemFS` / Portable `.af`)** | — | — | — | **Exact / Exact / Exact / Exact / Exact / Exact** |
| **T39 — `v0.16.0` `iwe` + `TencentDB-Agent-Memory` + `OpenKB` Frontier (Pure-`std` Wiki LSP 3.17 / Squash+Refactor+DOT / Mermaid Canvas+CCR Drill / Team RBAC+Bindings+4-Layer Pyramid+v12 / Multi-Doc `PageIndexForest` / Cross-Page+Skill Factory)** | — | — | — | **Exact / Exact / Exact / Exact / Exact / Exact** |
| **T40 — `v0.17.0` Hardening, Interned Incremental IR, `.awbin` & 2026 Anti-Poisoning / Cognitive Frontier (LSP/CSRF/SSRF/MCP Sandbox / Interned Incr Lex / `.awbin`+SHA-256 / Taint+`PoEM`+`MIND` / `StateMem`+`Kumiho` / `JAM`+`MemSkill`)** | — | — | — | **Exact / Exact (`15µs`) / Exact (`0.52×`) / Exact / Exact / Exact** |
| **T41 — `v0.18.0` `Semantica` + `LlamaIndex` + `pgContext` + `Graphiti` Frontier (Allen-13+Decisions+v14 / Semi-Naive `Datalog`+Proofs / Focal+EdgeInval+Recipes / `SentenceWindow`+`AutoMerge`+`LongContextReorder` / Exact FP32 ANN+Live ACL / `Facets`+`Group-By`+Keyset `Scroll`)** | — | — | — | **Exact / Exact / Exact / Exact / Exact / Exact** |
| **T42 — `v0.19.0` `auto-ontology` + `Hindsight` + `Hyper-Extract` + `graphrag-rs` Frontier (Steiner SQL Join+FanOut+`check_answerable` / `MentalModel` $O(1)$+`CARA` / YAML $n$-ary+Haversine Spatial / Allen-13 Causal+Anchors+Dynamic Signal Weights / Schema `v15`+`.awbin`)** | — | — | — | **Exact / Exact (`2µs`) / Exact / Exact / Exact** |
| **T43 — `v0.20.0` Asymmetric `llama.cpp` Embedding Presets + `RaBitQ-4bit` MRL + `Julia-1` System-1 (`66.7→100%` Zero-Overlap R@1 / `8.0×` Batch HTTP / `21.3×` RAM vs FP32 / `.rq4` Cold Load / 7 Presets+`Julia-1` Route/MIND/MemR³/Rerank)** | `66.7%` (Lexical) | — | — | **`100.0%` / `8.0×` / `21.3×` / Exact / Exact** |
| **T44 — `v0.21.0` Lean MCP Profiles (`12` Core `-91.4%` schema + `wiki_dispatch`) / Parallel 4-Slot `Julia-1` Rerank / Direct-Typed `AWBN` v2 (`2.92×` load, `0.31×` JSON, Companion+WAL)** | — | — | — | **`-91.4%` MCP / `3.97×` Julia / `2.92×` (`0.31×`) `AWBN` v2** |
| **T45 — `v0.22.0` `RAG-Anything` Modal+Filter / `Kotaemon` `ReWOO` DAG+`MindMap` / Verbatim Citation Guard / Zero-LLM Pseudo-HyDE / `Ragas` Multi-Turn, `AspectCritic` & 1–5 `RubricsScore` (`Julia-1`)** | — | — | — | **Exact / Exact / Exact / Exact / Exact (`+4/4` sep)** |
| **T46 — `v0.23.0` `xMemory` Decouple+Split/Merge+Uncertainty Gate / MIT `MeMo` 3-Turn Interrogation (6× Noise) + 5-Stage SFT JSONL / `PageIndex` v2 (Split, Thin, PDF ToC Offset, `MCTS`+`Julia-1`)** | — | — | — | **Exact (`-76.4%` raw tok) / 0% Leak / 5/5 Stages / Exact** |
| **T47 — `v0.24.0` `Supermemory` Dual `Static`/`Dynamic` Profile + `MemoryExtends`/`Derives`/Soft-Forget + `--inject-memory` Proxy / `QAnything` FAQ Direct-Hit (`19.2µs`) + `query_rewrite` (`+33.3pp`) + `score_threshold` / `Memorilla` $K$-Slot Bridge (`7.93×` comp)** | — | — | — | **Exact / `19.2µs` FAQ / `+33.3pp` Rewrite / `7.93×` $K$-Slots / Exact** |
| **T48 — `v0.25.0` Algorithmic Purification v2 (Zero Substring Trust Escalation, Compositional Windowed `FARMA`/`MIND`, Domain-Agnostic Graph-Neighbor `Kumiho`, Structural Patterns/Drift, Live Seed-Topology `PPR`/`ReWOO`/`DRIFT` & Ontology-First Synonyms)** | — | — | — | **Exact / 100% Paraphrase Catch / 0% False Pos / Exact** |

### Real-World External Datasets, 4-Bit `Model2Vec` (`4.51 MB` RAM) & Live OpenAI Codex CLI A/B (`v0.5.0`)

Full reproducible protocol, per-category tables, and honest limitation analysis live in [`docs/EXTERNAL_BENCHMARK_SHOWDOWN.md`](docs/EXTERNAL_BENCHMARK_SHOWDOWN.md):

![Real-World External Benchmark Showdown](assets/external_showdown.svg)

| Real-World Evaluation | Baseline | `AgentWiki` *(0-Model Pure-`std`)* | `AgentWiki + 4-Bit potion-base-8M` *(`4.51 MB` RAM + 4-Bit `MaxSim`)* | Exact Paired Significance & Speed |
|---|---|---|---|---|
| **Official `LoCoMo`** *(ACL 2024 — 10 convs, `5,882` turns, `1,536` QA + `446` Cat-5 traps)* | `FlatBM25`: `60.7%` Hit@5 / `0.480` MRR<br>`HybridRRF`: `61.7%` Hit@5 / `0.486` MRR | `64.1%` Hit@5 · `72.5%` Hit@10<br>`0.510` MRR (`p < 0.00001`)<br>Cat-5 SPO: **`33.4%` (`149/446`)** | **`66.5%`** Hit@5 · **`74.8%`** Hit@10<br>**`59.3%`** FullEv@5 · **`0.525`** MRR | **`McNemar b=118, c=29, p < 0.00001`** vs BM25<br>**`b=102, c=27, p < 0.00001`** vs RRF · **`1.05 ms`** · **`98.7%`** context saved |
| **Official `LongMemEval`** *(ICLR 2025 — all `500/500` instances, `80,305` turns)* | `FlatBM25`: `82.8%` Hit@5 / `0.632` MRR<br>`HybridRRF`: `84.3%` Hit@5 / `0.633` MRR | `86.0%` Hit@5 · `92.8%` Hit@10<br>`0.689` MRR (`p = 0.00408`)<br>`_abs` Recall: **`36.7%` (`11/30`)** | **`89.1%`** Hit@5 · **`94.0%`** Hit@10<br>**`77.6%`** FullEv@5 · **`0.714`** MRR | **`McNemar b=35, c=5, p < 0.00001`** vs BM25<br>**`p = 0.00043`** vs RRF · **`-20.5%`** tokens · `7.9%` false-abs |
| **Live OpenAI Codex CLI — Codebase (`repo-*`)** *(6 tasks, `v0.5.0` rich bodies)* | Vanilla Codex: `6/6` PASS<br>`221,065` tok · `6` tool calls · `111.7s` | Codex + AgentWiki `v0.5.0`: **`6/6` PASS**<br>**`175,887`** tok · **`3`** tool calls · **`77.5s`** | — | **`-20.4%`** total tokens (up `11.3×` from `-1.8%` in `v0.3.1`!)<br>**`-50.0%`** shell calls (`3/6` zero-tool) · **`1.44×`** faster |
| **Live OpenAI Codex CLI — Multi-Session Memory (`mem-*`)** *(6 tasks)* | Vanilla Codex: `6/6` PASS<br>`231,695` tok · `8` tool calls · `96.0s` | Codex + AgentWiki: **`6/6` PASS**<br>**`116,595`** tok · **`1`** tool call · **`58.1s`** | — | **`-49.7%`** total tokens (up to **`-74.6%`**)<br>**`-87.5%`** tool calls (`5/6` zero-tool) · **`1.65×`** faster |
| **Live OpenAI Codex CLI — Multi-Session Self-Improvement** *(isolated 3-task Session 1→2)* | Stateless Session 2: **`0.0%`** (`0/3`)<br>`305,846` tok · `36.7s` avg | Self-Improved Session 2: **`100.0%`** (`3/3`)<br>**`48,624`** tok · **`15.2s`** avg | — | **`+100.0%`** pass rate (`b=3, c=0`, CI `[+1.0, +1.0]`)<br>**`-84.1%`** tokens (`6.29×` fewer) · **`2.42×`** faster |

Reproduce offline, 4-bit neural & live external benchmarks:
```sh
bash benchmarks/fetch_datasets.sh /tmp/agent_wiki_ext_datasets
bash benchmarks/fetch_model2vec.sh /tmp/agent_wiki_models potion-base-8M
cargo run --release --bin agent-wiki-ext-bench -- /tmp/agent_wiki_ext_datasets
bash benchmarks/run_live_codex_ab.sh /tmp/agent_wiki_ext_datasets /tmp/agent_wiki_live_ab
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- GETTING STARTED -->
## Getting Started

`agent_wiki_rs` has **zero external Rust dependencies** — it compiles completely offline in seconds with a standard Rust toolchain.

### One-Command MCP Binary Install (Recommended)

Install the standalone `agent-wiki` MCP server binary directly to your system PATH (downloads & SHA-256 verifies the prebuilt release binary, with automatic `forge`/`cargo` source fallback, and runs a live MCP JSON-RPC verification check):

* **Linux / macOS:**
  ```sh
  curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh
  ```
* **Linux / macOS + auto-register into installed AI MCP clients** (`claude`, `claude-desktop`, `cursor`, `codex`, `opencode`, `windsurf`, or `auto` / `all`):
  ```sh
  curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh -s -- --client auto
  ```
* **Windows (PowerShell):**
  ```powershell
  irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 | iex
  ```
* **Windows + auto-register into installed AI MCP clients:**
  ```powershell
  $env:AGENT_WIKI_MCP_CLIENT = "auto"
  irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 | iex
  ```

Options supported by [`install.sh`](install.sh) (`--version <tag>`, `--dir <path>`, `--system`, `--profile core|dev|full`, `--client <list>`, `--db <path>`, `--from-source`, `--uninstall`) and [`install.ps1`](install.ps1).

### Build from Source

`agent_wiki_rs` has **zero external Rust dependencies** — it compiles completely offline in seconds with a standard Rust toolchain (`rustc >= 1.85`, Edition 2024).

1. Clone the repository
   ```sh
   git clone https://github.com/aswin402/agent_wiki_rs.git
   cd agent_wiki_rs
   ```
2. Build optimized release binaries (`agent-wiki` and `agent-wiki-bench`)
   ```sh
   cargo build --release
   ```
3. Run the unit & integration test suite
   ```sh
   cargo test
   ```
4. Reproduce the full 50-track benchmark suite
   ```sh
   forge run --release --bin agent-wiki-bench
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- USAGE -->
## Usage

### CLI Quickstart

```sh
# 0. One-command harness setup & 7-point operational health check (Claude / Codex / OpenCode / Cursor)
./target/release/agent-wiki setup codex --dir . --model /path/to/potion-base-8M
./target/release/agent-wiki doctor --dir .

# 1. Parallel pure-std ingest (Markdown + 8-lang code w/ struct/enum/const/Default bodies + SQL + OpenAPI + .ipynb + CI)
./target/release/agent-wiki sync .

# 2. Run 11-check structural/drift/DOX/ontology/security lint, Three-Stream Drift & AgentShield
./target/release/agent-wiki lint
./target/release/agent-wiki drift --attach-edges
./target/release/agent-wiki shield --quarantine

# 3. Compress verbose raw JSON/logs/code via Headroom SmartCrusher + reversible CCR & KV-CacheAligner
./target/release/agent-wiki compress build.log --max-tokens 300
./target/release/agent-wiki ccr-get ccr_7406f79d4743efea --filter "ERROR"
./target/release/agent-wiki pack "hypergraph diffusion" 800 --cache-aligned

# 4. Compile, resolve & verify hierarchical DOX AGENTS.md work contracts
./target/release/agent-wiki dox compile . --project my_app
./target/release/agent-wiki dox resolve src/retrieval/packer.rs
./target/release/agent-wiki dox verify --git

# 5. Export, validate & import Google Cloud Open Knowledge Format (OKF v0.3) bundles
./target/release/agent-wiki okf-export ./okf_bundle --name my_app
./target/release/agent-wiki okf-validate ./okf_bundle
./target/release/agent-wiki okf-import ./okf_bundle

# 6. Optimize a Skill in text-space (bounded lr edits + tabu buffer + non-destructive staging)
./target/release/agent-wiki skill-opt n5 --epochs 3 --lr 3 --stage
./target/release/agent-wiki adopt run_1700000000
./target/release/agent-wiki rollback run_1700000000

# 7. Run Exact McNemar + Bootstrap 95% CI paired A/B gate, SkillOpt-Sleep, or multi-harness Skill Packager
./target/release/agent-wiki ab-eval paired_eval.json --require-sig
./target/release/agent-wiki sleep --harvest .agent_wiki --project my_app
./target/release/agent-wiki package-skills ./agent_skills_pack --project my_app --target all

# 8. O(1) WAL persistence, real-time watcher, live CLI A/B & external dataset benchmarks
./target/release/agent-wiki retain fact "Cache Rule" "Always verify checksums" --wal
./target/release/agent-wiki wal-status
./target/release/agent-wiki compact-wal
./target/release/agent-wiki watch . --interval-ms 1500 --dox-verify
./target/release/agent-wiki live-ab tasks.json --cmd-a "baseline_agent" --cmd-b "wiki_agent" --require-sig
./target/release/agent-wiki ingest-dataset locomo locomo_sample.json --eval
./target/release/agent-wiki ingest-dataset longmemeval longmemeval.jsonl --eval

# 9. Letta Core Memory Blocks, OpenViking wiki:// VFS, Cognee Ontology & Auto-Router, MemOS Cubes & Prefetch
./target/release/agent-wiki block create persona "Rust systems specialist." --limit 400
./target/release/agent-wiki block append persona "Keep zero external crates." --expected-version 1
./target/release/agent-wiki vfs tree wiki://code --depth 2
./target/release/agent-wiki vfs find "submodular context packing" --scope wiki://code/src --beam 2
./target/release/agent-wiki ask "What is the blast radius of changing src/io/wal.rs?"
./target/release/agent-wiki cube export ./core.memcube.json --id core_pack --tag code
./target/release/agent-wiki cube mount ./core.memcube.json
./target/release/agent-wiki prefetch n1 n2 --pin

# 10. Closed-Loop Self-Improvement OS & Hybrid Graph+RAG (Tri-Graph Docs, Global/DRIFT/PCST/PathRAG, Communities, Session Search & Ledger)
./target/release/agent-wiki ingest-doc docs/architecture.md --title "Architecture RFC" --tags arch,core
./target/release/agent-wiki communities --limit 10
./target/release/agent-wiki graph-rag "What are the primary architectural risks across all domains?" --mode global --budget 700
./target/release/agent-wiki graph-rag "Compare HnswIndex vs VfsIndex retrieval" --mode auto --budget 700 --budget-q 24
./target/release/agent-wiki resolve-entities
./target/release/agent-wiki auto-tune --apply
./target/release/agent-wiki plan-ask "Fix WAL checksum bug following my Rust preference and deploy skill" --budget 800
./target/release/agent-wiki session-commit sess-01 chat.jsonl --project my_app --diff-out memory_diff.json
./target/release/agent-wiki user-model observe tooling::crates "Zero external Rust crates; std only."
./target/release/agent-wiki sleep-cycle --project my_app
./target/release/agent-wiki session-search "openssl linker error" 5 --success-only
./target/release/agent-wiki ledger list
./target/release/agent-wiki ledger verify
./target/release/agent-wiki ledger rollback 1

# 11. Instincts, hooks, impact, DeepResearch, C4 wiki, HTTP viewer (/api/graph-rag, /api/communities, /api/sessions, /api/ledger, /api/user-model, /api/blocks, /api/vfs, /api/ontology, /api/wal, /api/dox, /api/okf) & CI eval
./target/release/agent-wiki instinct observe my_app rust "editing Cargo.toml" "run cargo clippy --all-targets"
./target/release/agent-wiki install-hooks claude my_app
./target/release/agent-wiki impact --git .
./target/release/agent-wiki research "how does submodular context packing eliminate duplicates" --file-back 650
./target/release/agent-wiki compile-wiki ./wiki_compiled comprehensive --static-site
./target/release/agent-wiki export-wiki ./wiki_export
./target/release/agent-wiki serve 7878
./target/release/agent-wiki eval wiki_eval.json

# 12. Ragas Deterministic Eval, Synthetic KG Testset Gen, Faithfulness Critic & ROGRAG Symbolic Queries
./target/release/agent-wiki generate-eval --count 16 --out wiki_eval.json
./target/release/agent-wiki eval-ragas --count 12
./target/release/agent-wiki critic "WAL replication server listens on port 7443 with CRC32C checksums."
./target/release/agent-wiki logic-query "entities calling run_graph_rag without tests"

# 13. LEANN Zero-Vector CSR Search, Composable MetadataFilter, Merkle Diff & Universal MarkItDown Conversion
./target/release/agent-wiki leann-build
./target/release/agent-wiki leann-search "submodular context packing" 5 --filter "ext==rs"
./target/release/agent-wiki search "LEANN CSR" 5 --filter "ext==rs AND path^=src/retrieval/"
./target/release/agent-wiki merkle-diff .
./target/release/agent-wiki convert architecture.docx --ingest --tags spec
./target/release/agent-wiki convert quarterly_report.pdf --out report.md

# 14. TurboQuant 2/4-bit+QJL LUT Search, petgraph SPOF/Dominators/Why-Connected, VF2 Motifs, ast-grep & Zero-LSP Stack Graphs
./target/release/agent-wiki tq-build --bits 4
./target/release/agent-wiki tq-search "TurboQuant Lloyd-Max QJL" 5 --filter "ext==rs"
./target/release/agent-wiki spof
./target/release/agent-wiki why-connected n1 n42
./target/release/agent-wiki motif "(?a:entity) -[CodeCalls]-> (?b:entity) -![CodeCalls]-> (?c:entity[tag=auth])"
./target/release/agent-wiki ast-grep '$EXPR.unwrap()' src --inside loop_stmt --ext rs
./target/release/agent-wiki goto-def src/lib.rs TurboQuantIndex::build_from_store src
./target/release/agent-wiki find-refs TurboQuantIndex::build_from_store src

# 15. Signet Ed25519 Cryptographic Governance (Persisted v8+WAL), Live Subprocess Skill-Distill, Privacy & 3-Step Progressive Retrieval
./target/release/agent-wiki redact 'Deploy <private>secret notes</private> postgres://u:pass@db:5432/app'
./target/release/agent-wiki retain skill "Release Check" $'## Steps\nRun tests.\n\n## Verification\nExit 0.' --sanitize
./target/release/agent-wiki distill --jsonl session.jsonl --student-cmd "my_student_runner {prompt_file} {skill_file}" --trials 3 --accept
./target/release/agent-wiki certify n5 --id ops.release_check --reviewer maintainer
./target/release/agent-wiki verify-cert ops.release_check
./target/release/agent-wiki audit-log
./target/release/agent-wiki revoke n5 --id ops.release_check --reason "superseded by v2"
./target/release/agent-wiki search "Release Check" 5 --max-per-source 1
./target/release/agent-wiki timeline n1 --before 3 --after 3
./target/release/agent-wiki get n1 n5

# 16. capn-hook Hash-Pinned Charts, headroom KV-Aligned Proxy, OKF v0.3 Attestation & viz.html, MemOS Lifecycle & MemReader
./target/release/agent-wiki chart "where are hash-pinned charts verified?" --dir . --files src/graph/charts.rs --details "ChartRegistry::verify_chart_integrity" --symbols verify_chart_integrity
./target/release/agent-wiki chart-ask "hash-pinned charts" --dir .
./target/release/agent-wiki align-request llm_payload.json --live-tail 2
./target/release/agent-wiki proxy --port 8787 --upstream http://127.0.0.1:11434
./target/release/agent-wiki okf-export ./okf_bundle --viz
./target/release/agent-wiki okf-attest audit
./target/release/agent-wiki lifecycle
./target/release/agent-wiki mem-read build_diff.patch --title "Auth Fix Diff"

# 17. CocoIndex Lineage & SplitRecursively, Cognee NodeSets / DataPoints / memify, Letta Git MemFS & Portable .af Agent File
./target/release/agent-wiki lineage src/ingest/lineage.rs
./target/release/agent-wiki split src/ingest/lineage.rs --max-chars 900 --overlap 80
./target/release/agent-wiki datapoint Contract "Release SLA" --fields "sla=zero-dep Rust,raw_uuid=noise-99" --index sla --sets payments,release
./target/release/agent-wiki nodeset list
./target/release/agent-wiki memify
./target/release/agent-wiki memfs push ./memfs_repo --git
./target/release/agent-wiki memfs prompt ./memfs_repo
./target/release/agent-wiki memfs pull ./memfs_repo --agent-edited
./target/release/agent-wiki af export ./my_agent.af --name rust_architect
./target/release/agent-wiki af inspect ./my_agent.af
./target/release/agent-wiki af import ./my_agent.af
```

### MCP Server Integration

`agent-wiki mcp` runs a built-in JSON-RPC 2.0 **Model Context Protocol (MCP)** stdio server (and `agent-wiki mcp-http` runs the **MCP 2025-2026 Streamable HTTP + SSE** transport with `Mcp-Session-Id`, `Origin` CSRF guard, and native `wiki://` Resources). Choose a tool profile to match your context budget:

* **`--profile core` (recommended default):** strictly **12 lean tools** (`wiki_ask`, `wiki_pack`, `wiki_search`, `wiki_retain`, `wiki_feedback`, `wiki_sync`, `wiki_impact`, `wiki_research`, `wiki_lint`, `wiki_mental_model`, `wiki_julia_decide`, plus lazy `wiki_dispatch` routing to all 131 tools & Code Mode `wiki_pipe`) — **`-91.9%` tool-schema context bytes** vs Full.
* **`--profile dev`:** focused **24-tool** engineering surface (`Core` + AST-Grep, Stack Graphs, Topology, Drift, Charts, Branches, SQL, Embeddings).
* **`--profile full`:** full **131-tool** manifest exposing every specialized capability directly, with live evolved tool descriptions, transparent 4-bit `Model2Vec`/`.rq4` auto-attach, $O(1)$ WAL durability, automatic file side-channel spillover, and reversible CCR cache.

Install and auto-wire in one command (`claude`, `claude-desktop`, `cursor`, `codex`, `opencode`, `windsurf`):

```sh
curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh -s -- --client auto
```

Or drop it manually into **Claude Code**, **Claude Desktop**, **Cursor**, **Windsurf**, **Codex CLI**, **OpenCode**, or **Hermes Agent**:

```json
{
  "mcpServers": {
    "agent-wiki": {
      "command": "agent-wiki",
      "args": ["mcp", "--profile", "core"],
      "env": {
        "AGENT_WIKI_DB": ".agent_wiki/store.json"
      }
    }
  }
}
```

### Rust Library API

```rust
use agent_wiki_rs::AgentWiki;
use agent_wiki_rs::evolve::DreamConfig;
use agent_wiki_rs::model::{ClaimKey, NodeDraft, NodeKind, SourceTrust, Timestamp};
use agent_wiki_rs::retrieval::QueryRequest;

fn main() -> agent_wiki_rs::error::Result<()> {
    let mut wiki = AgentWiki::new();
    let now = Timestamp(100);

    wiki.retain(
        NodeDraft::new(
            NodeKind::Fact,
            "Primary Database",
            "Migrated primary store to SQLite WAL mode.",
            now,
        )
        .with_trust(SourceTrust::VerifiedTest, 0.96)
        .with_claim(ClaimKey::new("app", "database", "prod", "sqlite_wal")),
    )?;

    let packet = wiki.pack(&QueryRequest::current("primary database", Timestamp(120)), 400);
    println!("{}", packet.rendered);

    let report = wiki.dream(Timestamp(200), DreamConfig::default());
    println!("Dream merged {} duplicates", report.duplicates_merged);
    Ok(())
}
```

_For architectural specifications and mathematical derivations, see [docs/RESEARCH_AND_ARCHITECTURE.md](docs/RESEARCH_AND_ARCHITECTURE.md) and [docs/BENCHMARK_LOG.md](docs/BENCHMARK_LOG.md)._

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- ROADMAP -->
## Roadmap

- [x] Unified bi-temporal attributed hypergraph (`RawSource`, `WikiPage`, `Entity`, `Fact`, `Skill`, `Workflow`, `Episode`)
- [x] Subjective Logic & formal AGM belief revision with anti-poisoning quarantine
- [x] Conjunctive Heat Kernel Hypergraph Diffusion + `ColBERT` `MaxSim` PPMI semantic layer
- [x] Bayesian Expected-Utility skill routing with Page-Hinkley drift detection & pitfall guards
- [x] CELF Multi-Resolution (`L0`/`L1`/`L2`) Submodular Knapsack context packer
- [x] Closed-loop episode feedback, MDL workflow induction, offline Dream consolidation & Pareto gate
- [x] Incremental Markdown/`SKILL.md`/`AGENTS.md`/`OKF` v0.3 + 8-language code (`CodeCalls`/`CodeExtends`), runnable test examples (`Demonstrates`), `OpenAPI`/`.ipynb`/`llms.txt`, boundaries, SQL DDL, CI/Docker artifacts & 34-tool MCP server with live evolved tool descriptions, side-channel spillover & reversible CCR
- [x] `Headroom` `SmartCrusher` JSON/log/code compression (69–94% savings, 100% anomaly retention), reversible `CCR` hash store & `CacheAligner` KV-prefix stability (`<!-- CACHE_BREAKPOINT -->`)
- [x] `DOX` hierarchical `AGENTS.md` contract compiler, root-to-target resolver, child constraint-weakening guard & post-edit DOX-pass verifier (Lint Check #10)
- [x] Google Cloud **Open Knowledge Format (`OKF` v0.3)** bidirectional export, conformance validator, external `resource:` URIs & forward-compatible custom YAML frontmatter
- [x] 11-check structural `lint` (incl. AGM cascading staleness, Tarjan SCC cycles, complexity, `AgentShield`, Three-Stream `drift`, `DOX` & Ontology #11), compounding `file-back`, and `log.md`
- [x] `SkillOpt` bounded text-space skill optimizer (`Add`/`Replace`/`Delete` + `lr` budget + persistent Rejected-Edit Tabu Buffer), Exact `McNemar` + Bootstrap 95% CI paired A/B gate, and non-destructive `stage` / `adopt` / `rollback` + session harvester
- [x] Universal multi-harness skill compiler (`Claude`/`Codex`/`OpenCode`/`Cursor`/`llms.txt`) with auto-split Master Router Skill and C3.1 static design-pattern detection
- [x] Project-scoped atomic instincts, confidence decay, >=2-project global promotion, lifecycle hooks (`SessionStart`, `observe`, `PreCompact`, `SessionEnd`), and declarative CI `eval` harness
- [x] 3-pass iterative `DeepResearch`, Tarjan/Kahn topology, reverse-dependency blast-radius `impact`, deterministic Mermaid (`C4`/`sequenceDiagram`/`erDiagram`), incremental C4 `compile-wiki` (`8_DRIFT_REPORT.md`, `9_HOW_TO_GUIDES.md`, `llms.txt`), static HTML site export & local HTTP viewer (`serve`)
- [x] Lossless v5 persistence + checksummed append-only WAL (`228.9×` faster incremental writes), crash-tail recovery & atomic snapshot compaction
- [x] Real-time polling filesystem watcher (`agent-wiki watch`) with incremental sync, `AgentShield`, `DriftDetector`, and `DOX` verification
- [x] Live subprocess CLI A/B evaluation runner (`agent-wiki live-ab`) & pure-`std` `LoCoMo` / `LongMemEval` / `SWE-bench` dataset adapters
- [x] Automated CI quality gates & cross-platform prebuilt binary GitHub Releases (`.github/workflows/ci.yml`, `.github/workflows/release.yml`)
- [x] Pinned Core Memory & Shared Multi-Agent CAS Blocks (`Letta` RAM tier) with `AgentShield` guards and KV-prefix stability
- [x] Virtual Context Filesystem (`wiki://`) with `ls`/`tree`/`cat`/`grep`, Priority-Queue Directory Recursive Retrieval, hypergraph bridging & audited `RetrievalTrajectory` (`OpenViking`)
- [x] Declarative Domain Ontologies (`is_a` query expansion + Lint Check #11) & 6-intent `FEELING_LUCKY` Auto-Router (`Cognee`)
- [x] Governed `MemCube` portable containers (RBAC ACL, TTL lifecycle sweep, checksum verification) & `MemScheduler` Markov predictive next-turn prefetch (`MemOS`)
- [x] Closed-Loop Self-Improvement OS: Online friction detector & proactive nudges (14d/30d stale skill lifecycle), `ACE` anti-collapse delta-playbook curator + `Dynamic Cheatsheet`, `GEPA`/Darwinian Pareto Archive with 2-parent crossover & Anti-Goodhart safety lock (skills, tool descriptions, core blocks), Subjective-Logic Dialectic `user_model`/`env_model` blocks, unified 6-phase `Sleep-Time Compute`, `Hermes` `FrozenSessionSnapshot` KV pinning, and cryptographic `EvolutionLedger` with non-clobbering surgical stacked rollback
- [x] Bullet-level ACE credit assignment + utility-aware `L1`/`L2` prompt filtering, sub-millisecond cross-session `session_search` (`2.0 µs` @ 1K episodes + `observations.jsonl`), watermarked idempotent lifecycle hooks, trace-mined zero-config GEPA + 10-slot implicit correction detector, and 25,000-node coverage-gated pure-synonym scale (`3.31 ms` p50)
- [x] Hybrid Graph+RAG Fusion: structural contextual document chunker + zero-LLM `Passages <-> Entities` bipartite Tri-Graph, pure-`std` `Int8`-quantized HNSW vector index (`100%` R@10 @ `25 µs`, `9.9×` vs exact), 2-phase `ArchRAG` attributed hierarchical communities + MMR Global/Dual/DRIFT search (`100%` vs `40%` local-only), `G-Retriever` `PCST` bridge recovery, `PathRAG` ascending-reliability flow pruning, and `KAG` compound sub-question decomposition
- [x] `v0.6.0` `OpenViking` + `Microsoft GraphRAG` Synthesis: Cross-turn `dedup_turns` (`-80%` repeat-turn tokens), Two-Phase `session commit` (`ov_wm_v2` + `memory_diff.json`), 6-Category `User`/`Agent` Memory Taxonomy + Event time-decay protection, Composite 3-Scope `TypedQuery` Planner, Deterministic Entity Resolution (`WAL` ↔ `Write-Ahead Log`), `LazyGraphRAG` lowercase noun-phrase extraction + relevance budget `q`, Top-Down Dynamic Community Selection subtree pruning, Structured Bi-Temporal Covariate Claims + verifiable `[Data: Nodes (...); ...]` citations, and Zero-LLM Corpus Auto-Tuning (`auto-tune`)
- [x] `v0.7.0` Algorithmic Purification & Closed-Loop Self-Tuning: Persisted `CorpusProfile` (`hub_stopwords` wired into live `chunker`, tuned `relevance_budget_q` & HNSW `ef_search` wired into `graph_rag`), normalized Shannon dispersion entropy + graph-structural risks (`SkillFailsUnder`/`DocDriftsFrom`/`Contradicts`/`Disputed`), live corpus-affinity multi-scope & procedural routing, Ontology+IDF domain-agnostic slot extraction, JSON numeric Z-score + Drain masked log-template rarity anomaly detection, graph-structural design patterns, token-boundary DOX deontic checks, and live ontology semantic cliques
- [x] `v0.8.0` `Ragas` + `graphrag-rs` Frontier: Incremental local-modularity Delta Community Patching, revision/ACL/TTL/numeric-guarded LRU `SemanticQueryCache`, `ROGRAG` symbolic `LogicForm` hypergraph algebra + dual fuzzy fallback, pure-`std` deterministic `Ragas` RAG Triad + Agentic metrics (`Faithfulness`, `ContextPrecision` AP@K, `ContextRecall`, `NoiseSensitivity`, `FactualCorrectness`, `ToolCallAccuracy`/`F1`, ontology `TopicAdherence`), Faithfulness `Critic` quarantine gate inside `file_back_synthesis`, and zero-LLM Knowledge-Graph synthetic eval generator (`OverlapScoreBuilder` + 4 archetypes)
- [x] `v0.9.0` `LEANN` + `MarkItDown` Frontier: Zero-vector High-Degree Preserving CSR graph pruning (`>90%` storage reduction, `.leann` binary), Two-Level `AQ → EQ` batched on-the-fly recomputation search, Composable `MetadataFilter` engine (CLI + JSON expressions, pre-filtering & cache isolation), bottom-up `MerkleTree` directory hashing (`O(1)` clean-root short-circuit & subtree pruning in `watch`), pure-`std` RFC 1951 `DEFLATE`/`zlib` inflater + zip-bomb/traversal-safe ZIP reader, and 11-format `MarkItDown` priority converter pipeline (`.docx`/`.xlsx`/`.pptx`/`.pdf`/`.epub`/`.odt`/`.html`/`.csv`/`.eml`/`.xml`/`.zip`) wired into parallel `sync_directory`
- [x] `v0.10.0` `TurboQuant` + `petgraph` + `ast-grep` + `Stack Graphs / tree-sitter-graph` Frontier: Data-oblivious 2/4-bit Lloyd-Max + 1-bit `QJL` unbiased Byte-LUT vector index + incremental `.tq` delta sync, Cooper–Harvey–Kennedy Dominators + Tarjan SPOF articulation/bridges + Bidirectional belief-weighted `why_connected` + SCC cycle-breakers, `VF2` typed/forbidden subgraph motif matcher (`LogicExpr::MatchMotif`), pure-`std` polyglot `ast-grep` CST + `$VAR`/`$$$` `MetaVarEnv` + relational `inside`/`has`/`follows`/`precedes` + YAML `fix:` linter, file-incremental GitHub Stack-Graphs Push/Pop zero-LSP `goto-def`/`find-refs`, and declarative `tree-sitter-graph`-style `.agent_wiki/stanzas.yaml` extraction
- [x] `v0.11.0–v0.12.0` `Signet` Cryptographic Governance + `Skill-Distill` + Write-Time Privacy + 3-Step Progressive Retrieval: Pure-`std` FIPS 180-4 `SHA-256`/`SHA-512`, RFC 2104 `HMAC-SHA256`, RFC 8032 `Ed25519` asymmetric signing, RFC 8785 `JCS`, schema `v8` + WAL persisted RFC 6962 Binary Merkle `TransparencyLog`, SHACL `GraphShapePolicy`, W3C `PROV-O`, instant `Revoked` kill-switch cascade across search/`skill_packager`/`memcube`, Live Subprocess Clean-Room `Skill-Distill` loop + automatic `EpisodeRecord`/Claude/Codex `.jsonl` extractors, automatic write-time `<private>` & credential scrubbing across `hooks`/`session_commit`/`transcript`, per-source/per-session diversity caps, and 3-step progressive retrieval (`search` → `timeline` → `get_nodes` batch `L2` hydration)
- [x] `v0.13.0` `mem0` + `sediment` + `axonio-sdk` Frontier: Git-style copy-on-write memory branching (`fork`/`checkout`/`diff`/`merge`/`cherry-pick`) with 3-way Subjective-Logic AGM merge & Schema `v9` persistence, PMI-normalized implicit `CO_ACCESSED` associative graph with hub suppression + $O(Q)$ write-time `ConsolidationQueue`, opt-in `SoftPenalty` cross-project scoping with strict RBAC isolation, `immutable` node lock + line-diff `memory_history` + idempotent `ADD`/`UPDATE`/`DELETE`/`NOOP` `mem_upsert` + `show_expired`/`restore_expired`, dynamic runtime `RetrievalCriteria` + persisted `CustomCategoryRegistry` + declarative `export_structured` JSON export, and reactive `MemoryEventBus` (ring buffer + NDJSON `.jsonl` sink + local HTTP webhooks)
- [x] `v0.14.0` `capn-hook` + `headroom` + `OKF` v0.3 + `MemOS` Frontier: Hash-pinned, self-invalidating Git-worktree-portable navigational charts (`ChartRegistry` + `ast-grep` CST symbol anchors + Schema `v10` / `WalOp::SyncCharts`), `headroom` Tool-Schema `CacheAligner` + Live-Zone-Only tool-output compressor + Diff/CST `SmartCrusher` + transparent pure-`std` HTTP/1.1 LLM proxy (`/health`, `/stats`, `/ccr/<key>`), `OKF` v0.3 trust tiers + agent-edit downgrade + soft `stale_after` + RFC 8032 Ed25519 `Attested Computation` + standalone `viz.html` explorer, `MemOS` 3-tier `MemLifecycle` (`L1→L2→L3` Core Block pinning), latency-budgeted 4-priority `MemTaskScheduler`, and unified multi-modal `MemReader` front door
- [x] `v0.15.0` `CocoIndex` + `Cognee` + `Letta` Frontier: Incremental dataflow `LineageTrackingTable` (`Target = F(Source)`), function-level memoization (`upsert_synced_node_preserving`), cascading orphan-delete reconciliation + `CocoInsight` reverse/forward inspector, CST-backed syntax-aware `SplitRecursively`, dynamic associative hyperedge `feedback_weight` reinforcement + `memify()` `CodingRules` distillation, materialized graph `NodeSet`s (`EdgeKind::BelongsToSet` `Any`/`All`/`Exclude`) + typed `DataPoint` field-selective `index_fields`, bi-directional Git-backed `MemFS` (`system/` vs `reference/` + auto-commit + `AgentShield`/`immutable`/`OKF` guarded pull), and tamper-evident SHA-256 `.af` (Agent File) whole-agent serialization
- [x] `v0.16.0` `iwe` + `TencentDB-Agent-Memory` + `OpenKB` Frontier: Built-in pure-`std` Wiki LSP 3.17 stdio server (`definition`, `references`, `hover` with belief/OKF/Signet, `completion`, `workspace/symbol`, `codeAction`), cycle-safe heading-shifted graph `squash` + structural Markdown refactoring (`extract`/`inline`/`normalize`) + Graphviz `export-dot`, symbolic Mermaid `WorkingCanvas` with automatic CCR raw-log offloading & white-box `drill_down`, Enterprise `TeamRegistry` RBAC (`Owner`/`Admin`/`Member`) + Fixed Asset Bindings + bidirectional 4-layer Progressive Pyramid (`L3 Persona → L2 Scenario → L1 Atom → L0 Raw/CCR`), corpus-wide multi-document `PageIndexForest` two-stage beam-pruned tree search, and incremental cross-page wiki synthesis (`## Contradictions & Disagreements`) + zero-episode `AgentShield`/`SHACL`-compliant Knowledge-to-Skill Factory
- [x] `v0.17.0` Protocol & Sandbox Security Hardening, Incremental Interned IR, `.awbin` Binary Store & 2026 Anti-Poisoning / Cognitive Frontier: LSP frame/header caps, Web UI DNS-rebinding & constant-time CSRF `POST` gate, Proxy SSRF guard, MCP canonicalized workspace path confinement, subprocess timeouts, `TermId(u32)` interned incremental `LexicalIndex` + flat trigram arena (`15 µs` 1-node sync, `1.03 ms` 25K p50), SHA-256-checksummed pure-`std` `.awbin` binary snapshots (`0.52×` JSON incl. `WorkingCanvas`), Write-Channel Taint blocking L3 promotion, Anti-FARMA `PoEM` (Ed25519 + RFC 6962 Merkle receipts persisted in Schema `v13`), `MIND` read-time injection defense, live `StateMem` supersession dependency propagation, `Kumiho` prospective indexing, `JAM` hybrid AOT+JIT retrieval, and `MemSkill` Pareto-gated policy evolution
- [x] `v0.18.0` `Semantica` + `LlamaIndex` + `pgContext` + `Graphiti` Frontier: 13-relation Allen Interval Algebra & persisted First-Class Decision Intelligence with SHA-256 provenance & causal precedent lookup (Schema `v14`), pure-`std` Semi-Naive Stratified Recursive `Datalog` engine with verifiable derivation proof trees, `Graphiti` Focal Center-Node Hop-Distance Reranker + Edge-Level `invalid_at` Temporal Invalidation + `EpisodeCorroborated`/`MmrDiverse` `SearchRecipe`s, `LlamaIndex` `SentenceWindow` Expansion + Hierarchical `AutoMerging` + `LongContextReorder`, and `pgContext` Two-Phase Exact FP32 + Live ACL/TTL/Revocation Verification over ANN + `Facets` / `Group-By` / Keyset Cursor `Scroll`
- [x] `v0.19.0` `NVIDIA/auto-ontology` + `Hindsight` + `Hyper-Extract` + `graphrag-rs` Frontier: Compiled Relational Semantic Metric Catalog (`Draft` → `Certified`) + Kou–Markowsky–Berman Steiner Multi-Table SQL Join-Path Planner (fan-out chasm & ambiguity warnings) + Pre-Execution Schema Answerability Gate (`check_answerable`), `Hindsight` Compiled Standing `MentalModel`s ($O(1)$ `2 µs` reads + SHA-256 auto-staleness + Sleep-Time refresh) & `CARA` Epistemic Disposition Profiles, `Hyper-Extract` Zero-LLM YAML Domain $n$-ary Templates + WGS84 Haversine / Hierarchical Spatial Filtering (`AutoSpatioTemporalGraph`), and `graphrag-rs` Allen-13 Temporal-Consistent Causal Chain Pruning + Symbolic Anchoring + Dynamic Multi-Signal Edge Weighting (Schema `v15` + WAL + `.awbin`)
- [x] `v0.20.0–v0.20.1` Asymmetric Batched `llama.cpp` Embedding Presets + `RaBitQ-4bit` MRL (`21.3×` RAM compression, `66 µs` `.rq4` cold load, `8.0×` fewer HTTP calls, `+33.3 pp` zero-overlap paraphrase lift) + Live-Verified **`SupersonicLabs/Julia-1`** System-1 Decision & Reranking Sidecar (`/v1/systemone` 7-intent routing, `MIND`, `MemR³`, 4-level `score` reranking + deterministic offline fallback)
- [x] `v0.21.0` Agent Ergonomics & Speed Frontier: Lean MCP Tool-Surface Profiles (`--profile core|dev|full`: `12` Core tools `-90.8%` schema tokens + lazy `wiki_dispatch` meta-router over all 117 tools), Pure-`std` `std::thread::scope` 4-Slot Parallel `Julia-1` Reranking (`3.95×` speedup + sticky HTTP 501 bypass), and Direct-Typed `AWBN` v2 Binary Codec (`2.96×` faster load, `0.31–0.55×` JSON size, $O(1)$-stamped companion `.awbin` cold-start cache + native `.awbin`+WAL support)
- [x] 44-track comparative benchmark suite scaling to 25,000+ nodes & 118-tool MCP server (`12` Core / `24` Dev / `118` Full, schema v15 + `AWBN` v2)
- [ ] Optional TLS (`https://`) feature flag for remote OpenAI/Anthropic embedding & extraction APIs
- [ ] Published crates.io release & Homebrew tap formula for one-line global installs

See the [open issues](https://github.com/aswin402/agent_wiki_rs/issues) for a full list of proposed features and known issues.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- CONTRIBUTING -->
## Contributing

Contributions make the open-source AI agent ecosystem stronger. Any improvements to retrieval math, hypergraph algorithms, ingestion parsers, or benchmarks are warmly welcome!

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Run `cargo fmt && cargo clippy --all-targets -- -D warnings && cargo test`
4. Commit your Changes (`git commit -m 'feat: add AmazingFeature'`)
5. Push to the Branch (`git push origin feature/AmazingFeature`)
6. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- LICENSE -->
## License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for full terms.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- CONTACT -->
## Contact

**Aswin** — [@aswin402](https://github.com/aswin402)

Project Link: [https://github.com/aswin402/agent_wiki_rs](https://github.com/aswin402/agent_wiki_rs)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

Design ideas and algorithmic inspirations synthesized from across the AI agent & IR research community:

* **Agent Harnesses**: [Everything Claude Code (`affaan-m/ecc`)](https://github.com/affaan-m/everything-claude-code), [Hermes Agent (Nous Research)](https://github.com/NousResearch), [OpenCode](https://opencode.ai), [Mercury Agent](https://github.com), [Oh My Pi](https://github.com), [Prime Agent (Prime Intellect)](https://primeintellect.ai), [OpenAI Codex CLI](https://github.com/openai/codex), [Anthropic Claude Code](https://claude.com)
* **Knowledge, Compression, Contracts & Standards**: [`xMemory` (*arXiv:2602.02007*)](https://arxiv.org/abs/2602.02007), [MIT/NUS `MeMo` (*arXiv:2605.15156*)](https://arxiv.org/abs/2605.15156), [`VectifyAI/PageIndex`](https://github.com/VectifyAI/PageIndex), [`HKUDS/RAG-Anything`](https://github.com/HKUDS/RAG-Anything), [`Cinnamon/kotaemon`](https://github.com/Cinnamon/kotaemon), [`SciPhi-AI/R2R`](https://github.com/SciPhi-AI/R2R), [`NVIDIA/auto-ontology`](https://github.com/NVIDIA/auto-ontology), [`Hindsight` (`hindsightai/hindsight`, *arXiv:2512.12818*)](https://github.com/hindsightai/hindsight), [`Hyper-Extract` (`yifanfeng97/Hyper-Extract`)](https://github.com/yifanfeng97/Hyper-Extract), [`Semantica` (`semantica-agi/semantica`)](https://github.com/semantica-agi/semantica), [`LlamaIndex` (`run-llama/llama_index`)](https://github.com/run-llama/llama_index), [`pgContext` (`evokoa/pgcontext`)](https://github.com/evokoa/pgcontext), [`Graphiti` (`getzep/graphiti`)](https://github.com/getzep/graphiti), [`iwe` (`iwe-org/iwe`)](https://github.com/iwe-org/iwe), [`TencentDB-Agent-Memory` (`TencentCloud/TencentDB-Agent-Memory`)](https://github.com/TencentCloud/TencentDB-Agent-Memory), [`OpenKB` (`VectifyAI/OpenKB`)](https://github.com/VectifyAI/OpenKB), [`CocoIndex` (`cocoindex-io/cocoindex`)](https://github.com/cocoindex-io/cocoindex), [`capn-hook` (`CyrusNuevoDia/capn-hook`)](https://github.com/CyrusNuevoDia/capn-hook), [`mem0` (`mem0ai/mem0`)](https://github.com/mem0ai/mem0), [`sediment` (`rendro/sediment`)](https://github.com/rendro/sediment), [`axonio-sdk` (`hackcat29/axonio-sdk`)](https://github.com/hackcat29/axonio-sdk), [`Signet` (`therandomsecurityguy/signet`)](https://github.com/therandomsecurityguy/signet), [`skill-distill` (`sybil-solutions/skill-distill`)](https://github.com/sybil-solutions/skill-distill), [`agentmemory` (`rohitg00/agentmemory`)](https://github.com/rohitg00/agentmemory), [`turbovec` / Google Research *TurboQuant* (`RyanCodrai/turbovec`)](https://github.com/RyanCodrai/turbovec) *(ICLR 2026)*, [`petgraph` (`petgraph/petgraph`)](https://github.com/petgraph/petgraph), [`ast-grep` (`ast-grep/ast-grep`)](https://github.com/ast-grep/ast-grep), [`tree-sitter-graph` & GitHub *Stack Graphs* (`tree-sitter/tree-sitter-graph`)](https://github.com/tree-sitter/tree-sitter-graph), [LEANN (`StarTrail-org/LEANN`)](https://github.com/StarTrail-org/LEANN) *(arXiv:2506.08276)*, [Microsoft `MarkItDown` (`microsoft/markitdown`)](https://github.com/microsoft/markitdown), [Ragas (`vibrantlabsai/ragas`)](https://github.com/vibrantlabsai/ragas), [`graphrag-rs` (`automataIA/graphrag-rs`)](https://github.com/automataIA/graphrag-rs), [Letta (`letta-ai/letta`)](https://github.com/letta-ai/letta), [OpenViking (`volcengine/OpenViking`)](https://github.com/volcengine/OpenViking), [Cognee (`topoteretes/cognee`)](https://github.com/topoteretes/cognee), [MemOS (`MemTensor/MemOS`)](https://github.com/MemTensor/MemOS), [Headroom (`headroomlabs-ai/headroom`)](https://github.com/headroomlabs-ai/headroom), [DOX (`agent0ai/dox`)](https://github.com/agent0ai/dox), [Google Cloud Open Knowledge Format (`OKF`)](https://github.com/GoogleCloudPlatform/open-knowledge-format), [Microsoft Research *SkillOpt*](https://github.com/microsoft/SkillOpt) *(arXiv:2605.23904)*, [*Skill_Seekers*](https://github.com/yusufkaraaslan/Skill_Seekers), Andrej Karpathy's *LLM Wiki*, *DeepWiki-Open* (AsyncFuncAI), *deepwiki-rs / Litho* (sopaco), *CodeWiki & CodeWikiBench* (FSoft-AI4Code), *Hindsight* (Vectorize), *HippoRAG 2* (ICML 2025), *HyperGraphRAG*, *Graphiti / Zep*, *A-MEM* (NeurIPS 2025), *ACE* (ICLR 2025), *Agent Workflow Memory (AWM)*, *SkillWeaver*, *GEPA* (ICLR 2026), *MemEvolve*, *SimpleMem*, *QMD*, and *Graphify*
* **Mathematical Foundations**: Jøsang's *Subjective Logic*, Alchourrón–Gärdenfors–Makinson (*AGM Belief Revision*), Chung's *Heat Kernel PageRank*, Anderson's *ACT-R*, Leskovec's *CELF Submodular Optimization*, Khattab & Zaharia's *ColBERT MaxSim*, and Rissanen's *Minimum Description Length (MDL)*

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[release-shield]: https://img.shields.io/badge/version-v0.26.0-F97316?style=for-the-badge
[release-url]: https://github.com/aswin402/agent_wiki_rs/releases/tag/v0.26.0
[repo-url]: https://github.com/aswin402/agent_wiki_rs
[zero-deps-shield]: https://img.shields.io/badge/dependencies-0_crates-10B981?style=for-the-badge
[contributors-shield]: https://img.shields.io/github/contributors/aswin402/agent_wiki_rs.svg?style=for-the-badge
[contributors-url]: https://github.com/aswin402/agent_wiki_rs/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/aswin402/agent_wiki_rs.svg?style=for-the-badge
[forks-url]: https://github.com/aswin402/agent_wiki_rs/network/members
[stars-shield]: https://img.shields.io/github/stars/aswin402/agent_wiki_rs.svg?style=for-the-badge
[stars-url]: https://github.com/aswin402/agent_wiki_rs/stargazers
[issues-shield]: https://img.shields.io/github/issues/aswin402/agent_wiki_rs.svg?style=for-the-badge
[issues-url]: https://github.com/aswin402/agent_wiki_rs/issues
[license-shield]: https://img.shields.io/github/license/aswin402/agent_wiki_rs.svg?style=for-the-badge
[license-url]: https://github.com/aswin402/agent_wiki_rs/blob/main/LICENSE
[rust-badge]: https://img.shields.io/badge/Rust-2024_Edition-000000?style=for-the-badge&logo=rust&logoColor=white
[rust-url]: https://www.rust-lang.org/
[cargo-badge]: https://img.shields.io/badge/Cargo-Pure_Std-EA580C?style=for-the-badge&logo=rust&logoColor=white
[cargo-url]: https://doc.rust-lang.org/cargo/
[mcp-badge]: https://img.shields.io/badge/MCP-JSON--RPC_2.0-38BDF8?style=for-the-badge
[mcp-url]: https://modelcontextprotocol.io/
