# Changelog

All notable changes to **`agent_wiki_rs`** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.0.1] - 2026-12-19

Initial public release of **`agent_wiki_rs`** — a zero-dependency, pure-Rust bi-temporal attributed hypergraph knowledge, skill, workflow, and self-improvement engine for AI agent harnesses.

### ✨ New Features

- **Unified Bi-Temporal Attributed Hypergraph Core (`src/model/`, `src/graph/`)**
  - Unified 7 first-class node kinds (`RawSource`, `WikiPage`, `Entity`, `Fact`, `Skill`, `Workflow`, `Episode`) and 12 typed $n$-ary hyperedge kinds (`Evidence`, `FactRelation`, `Supersedes`, `Contradicts`, `Supports`, `WorkflowStep`, `SkillAppliesTo`, `SkillRequires`, `SkillFailsUnder`, `EpisodeTrace`, `WikiLink`, `Community`).
  - Built-in 3-tier progressive disclosure (`L0` handle, `L1` digest, `L2` full body) with exact token accounting on every node.
- **Formal Bi-Temporal AGM Belief Revision & Subjective Logic (`src/model/belief.rs`, `src/graph/belief_revision.rs`)**
  - Full Subjective Logic opinion calculus $\omega = (b, d, u, a)$ with trust discounting ($\otimes$), cumulative belief fusion ($\oplus$), and epistemic conflict scoring.
  - Non-destructive `valid_time` vs. `tx_time` intervals supporting both current-truth queries and point-in-time historical time-travel.
  - Anti-poisoning quarantine protecting `VerifiedTest` and `HumanSpec` truths from low-trust rumors, plus explicit `ConflictAlert` surfacing on genuine equal-trust contradictions.
- **5-Stage Cognitive-Spectral Retrieval & Submodular Context Packing (`src/retrieval/`)**
  - Field-weighted **BM25+**, DF-pruned inverted subword trigrams, Reciprocal Rank Fusion (RRF), and reusable $O(\text{touched})$ scratchpad buffers.
  - Pure-Rust **`ColBERT`-style Late-Interaction `MaxSim`** over 128-dim Shifted-PPMI + hypergraph-smoothed Random-Indexing vectors for zero-dependency synonym/paraphrase recall and calibrated out-of-domain **abstention** (`confidence`, `abstained`).
  - **Conjunctive Heat Kernel Hypergraph Diffusion ($k \ge 1$)** with soft logical AND-gate synergy on $n$-ary hyperedges, non-backtracking sparse-frontier push, hub dampening, and asymmetric `Older -> Newer` supersession forwarding.
  - **ACT-R** power-law base-level activation and **Bayesian Expected-Utility Skill Routing** ($\text{rel}^\eta \cdot \text{bandit}^\kappa$) featuring a **Page-Hinkley change-point drift detector**, context-conditioned hierarchical Beta shrinkage, and `SkillFailsUnder` pitfall guards.
  - **Multi-Resolution Novelty-Discounted Submodular Knapsack Context Packer (CELF)** selecting optimal `L0`/`L1`/`L2` packets under strict token budgets in KV-cache-stable canonical order.
- **Closed-Loop Self-Improvement (`src/evolve/`)**
  - Online episode feedback applying discounted bandit credit assignment, ACT-R reinforcement, Hebbian edge plasticity, and automatic failure-pitfall creation.
  - **Minimum Description Length (MDL)** sequential workflow induction from recurring successful action traces.
  - Offline **Dream** consolidation with $O(N)$ rare-token inverted prefix blocking for Subjective Logic near-duplicate fusion, broken-skill UCB pruning, and label-propagation community `WikiPage` synthesis.
  - Strict **Held-Out Pareto Non-Regression Gate** + `MemEvolve`-style bilevel weight meta-tuning.
- **Autonomous Ingestion, Persistence, Markdown Mirror & Harness Interfaces (`src/ingest/`, `src/io/`, `src/main.rs`)**
  - Incremental repository synchronizer (`agent-wiki sync`) for `AGENTS.md`, `CLAUDE.md`, `SKILL.md` (YAML frontmatter), `workflows/`, `wiki/`, `docs/`, `[[wikilinks]]`, and inline structured facts — preserving learned bandit stats across file edits.
  - Multi-session transcript extractor (`agent-wiki ingest-transcript`) turning natural-language preference updates, causal chains, remedies, and pitfalls into AGM claims and hyperedges.
  - Built-in **MCP JSON-RPC 2.0 stdio server** (`agent-wiki mcp`) exposing 8 tools (`wiki_pack`, `wiki_search`, `wiki_retain`, `wiki_feedback`, `wiki_reflect`, `wiki_inspect`, `wiki_sync`, `wiki_ingest_transcript`).
  - Pluggable zero-dependency HTTP/1.1 adapters (`HttpEmbedder`, `HttpLlmExtractor`) for optional local Ollama or OpenAI-compatible servers.
  - Lossless deterministic JSON snapshots (`save`/`load`) and Karpathy-style Git-friendly Markdown export (`raw/`, `wiki/`, `skills/*/SKILL.md`, `workflows/`, `INDEX.md`).
- **8-Track Comparative Benchmark Suite (`src/bench/`, `src/bin/bench_suite.rs`)**
  - Deterministic benchmark harness comparing `FlatBM25`, `HybridRRF`, and `BinaryGraphPPR` against `agent_wiki_rs` across 8 tracks (multi-hop hypergraph retrieval, bi-temporal truth & conflict F1, token-budgeted packing, non-stationary skill drift & contextual split, closed-loop self-improvement & Pareto gate safety, 500–10,000-node latency scaling, auto-ingested transcript synonym/abstention safety, and incremental workspace sync).

### 📊 Benchmark Highlights (`v0.0.1` — 6 Internal Optimization Iterations)

- **Multi-Hop & 3-Hop Retrieval**: `100.0%` Recall@5, `0.944` MRR, `0.961` NDCG@10, `100.0%` 3-hop hit rate, `100.0%` hub/stale cleanliness.
- **Bi-Temporal Truth & Conflicts**: `100.0%` current accuracy, `100.0%` stale/poison suppression, `100.0%` historical time-travel accuracy, `1.000` conflict-alert F1.
- **Submodular Context Packing**: `100.0%` multi-aspect coverage with `0.000` duplicate redundancy and `2.377` aspects per 100 tokens.
- **Non-Stationary Skill Routing**: `88.3%` overall / `85.0%` post-drift success (`5.62` regret, `0.7`-episode adaptation lag), `100%`/`100%` context-conditional split (`postgres` vs. `sqlite`), pitfall suppression active.
- **Transcript Synonyms & Abstention**: `100.0%` session temporal accuracy, `100.0%` pure-synonym zero-overlap Recall@3, `100.0%` cross-session multi-hop accuracy, `100.0%` balanced abstention safety.
- **Scale & Speed (Release Rust)**: `588 µs` search p50 at 500 nodes, `869 µs` at 2,000 nodes, `1.45 ms` at 5,000 nodes, `2.03 ms` at 10,000 nodes (12,493 hyperedges), and `55.5 ms` full Dream consolidation at 10,000 nodes.

### 🛡️ Quality & Safety

- Pure safe Rust (`unsafe_code = "forbid"`), zero external crate dependencies.
- Clean under `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (pedantic), and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`.
- 19 unit and end-to-end integration tests verifying simplex conservation, 5-generation bi-temporal history, hard budget bounds, persistence fidelity, Pareto gate safety, and benchmark superiority.

[0.0.1]: https://github.com/aswin402/agent_wiki_rs/releases/tag/v0.0.1
