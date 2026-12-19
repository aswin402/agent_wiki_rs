# AgentWiki (`agent_wiki_rs`): Research Synthesis & Architecture Design

## 1. Landscape Analysis: Why Today's AI Agent Harnesses Struggle With Knowledge

A cross-study of seven leading AI agent harnesses and twelve state-of-the-art memory/knowledge systems reveals a clear pattern: harnesses have matured rapidly at tool execution and sandboxing, but their knowledge layers remain fragmented, heuristically retrieved, and vulnerable to memory rot.

### 1.1 Comparative Survey of AI Agent Harnesses

| Harness | Memory & Wiki Layer | Skills & Workflows | Self-Improvement Mechanism | Primary Architectural Limitation |
|---|---|---|---|---|
| **Hermes Agent** (Nous Research) | SQLite + FTS5 session search, LLM summarization, Honcho user modeling | Self-authored `~/.hermes/skills/SKILL.md` with YAML frontmatter | Solve → Distill → Reuse loop; staged `write_approval`; skill patching on friction | Flat lexical search (FTS5) without graph/hypergraph links; skills aren't empirically bandit-ranked against context |
| **OpenCode** | `AGENTS.md` injected at startup, compaction-resilient reinjection, SQLite state | `.opencode/skills/SKILL.md` dynamic discovery; `.opencode/agents/` subagents | Static config + user-edited rules; no built-in closed-loop skill/wiki evolution | No unified knowledge graph or automated contradiction/staleness lifecycle |
| **Mercury Agent** | SQLite second brain with typed deduplicated facts/entities & decay | `~/.mercury/skills/SKILL.md`; Lead/Worker multi-agent bots; strict token budgets | Deduplication & decay during memory writes | Lacks multi-hop associative traversal and empirical workflow induction |
| **Oh My Pi (`omp`)** | Pluggable: `local` (`memory_summary.md`) or **Hindsight** (`retain`/`recall`/`reflect`) | `SKILL.md` on-demand + LSP symbol awareness + git-worktree parallel workflows | Delegates reflection to Hindsight server when enabled | Split across LSP, skills folder, and external memory server; no unified packing optimizer |
| **Prime Agent** (Prime Intellect) | Persistent IPython REPL (context-as-variable) + durable storage files | Programmable skills & `rlm.spawn` recursive subagents | **Continual Harness**: CRUD over its own prompts/memory/skills + `/refine` trajectory updates | Unconstrained self-editing risks drift/collapse without formal belief revision & held-out Pareto gates |
| **Codex CLI** (OpenAI) | 3-tier cascading `AGENTS.md` (global → project → folder) + server-side compaction | Progressive disclosure `SKILL.md` (metadata first, full body on intent) | Manual codification of lessons into `AGENTS.md` / skills | Linear text hierarchy; no graph structure, no bi-temporal versioning, no automated consolidation |
| **Claude Code** (Anthropic) | `CLAUDE.md` static plane + Auto Memory (`MEMORY.md` 200-line/25KB index + topic files) | Progressive disclosure Skills + Hooks + Subagents | **Auto Dream** (`/dream`): sleep-inspired consolidation merging duplicates & pruning obsolete notes | Index hard-capped by lines/bytes rather than mathematical value-per-token; flat markdown links lack typed semantics |

### 1.2 Inspirations From Open-Source Projects & Research Papers (2024–2026)

1. **Karpathy's LLM Wiki (2026)**: Separates immutable evidence (`raw/`) from LLM-compiled interlinked synthesis (`wiki/`) and schema/lint rules (`AGENTS.md`). Replaces redundant per-query RAG rediscovery with incremental compilation and linting.
2. **Hindsight (Vectorize)**: Separates *World Facts*, *Agent Experiences*, *Synthesized Entity Summaries*, and *Evolving Beliefs*, governed by `retain`, `recall`, and `reflect` (achieving 83.6%–91.4% on LongMemEval and 89.6% on LoCoMo).
3. **HippoRAG 2 (ICML 2025)**: Unifies passage nodes and entity/phrase nodes in a knowledge graph and uses **Personalized PageRank (PPR)** for multi-hop associative recall without sacrificing factual precision.
4. **HyperGraphRAG / HyperMem (2025–2026)**: Replaces pairwise triples with **$n$-ary hyperedges** (incidence matrix $H$), eliminating tuple fragmentation on multi-entity facts and workflows.
5. **Graphiti / Zep (2025) & BeliefMem / Kumiho**: Introduces **bi-temporal graphs** (`valid_time` vs `transaction_time`) and **AGM Belief Revision** (`Expand`, `Revise`, `Contract`) so state changes close validity intervals rather than destructively overwriting history or leaving contradictory facts active.
6. **A-MEM (NeurIPS 2025)**: Zettelkasten-inspired self-organizing note cards that dynamically cross-link and evolve historical notes when new evidence arrives.
7. **ACE (ICLR 2025), AWM (CMU), SkillWeaver (2025), GEPA (ICLR 2026), SkillOpt**: Treats skills/workflows/context as an evolving playbook curated via Generator/Reflector/Curator roles, sequential workflow induction, executable skill verification, and Pareto-gated evolution to avoid *brevity bias* and *context collapse*.
8. **MemEvolve & SimpleMem (2025–2026)**: Bilevel meta-optimization (evolving retrieval/memory parameters themselves) and intent-aware token-compressed retrieval.
9. **QMD (Tobi Lütke) & Graphify**: Demonstrates the power of fast local-first hybrid BM25 + semantic + RRF search (QMD) paired with deterministic structural knowledge graphs (Graphify), exposed via CLI + MCP.

---

## 2. Core Architecture of `agent_wiki_rs` (Unified Cognitive Hypergraph Engine)

Rather than bolting four separate tools together (wiki + graph + skill folder + session log), `agent_wiki_rs` unifies **knowledge, graphs, skills, workflows, and episodes** into a single **Bi-Temporal Attributed Hypergraph** powered by six mathematical engines in pure, zero-dependency Rust.

```mermaid
flowchart TD
    Harness["AI Agent Harness (CLI / Rust API / MCP stdio)"]
    Harness -->|"wiki_retain"| Ingest["AGM Belief Revision + Subjective Logic"]
    Harness -->|"wiki_pack / wiki_search"| Retrieve["5-Stage Cognitive-Spectral Retrieval"]
    Harness -->|"wiki_feedback"| Feedback["Online Credit Assignment & Discounted Bandits"]
    Harness -->|"wiki_reflect / dream"| Dream["Offline Dream Consolidation + MDL Workflow Miner"]

    Ingest --> HG[("Bi-Temporal Attributed Hypergraph\n(RawSource, WikiPage, Entity, Fact, Skill, Workflow, Episode)")]
    HG --> Retrieve
    Retrieve --> Packer["Multi-Resolution Submodular Knapsack Packer (CELF)"]
    Packer -->|"L0/L1/L2 Budgeted Packet"| Harness

    Feedback --> HG
    Dream --> Gate["Held-Out Replay & Pareto Non-Regression Gate"]
    Gate -->|"Promote Validated Workflows & Weights"| HG
    HG <-->|"Bidirectional Sync"| MD["Karpathy Markdown Mirror (raw/, wiki/, skills/, workflows/, INDEX.md)"]
```

### Pillar 1: Unified Typed Bi-Temporal Attributed Hypergraph
- **7 First-Class Node Kinds**: `RawSource`, `WikiPage`, `Entity`, `Fact`, `Skill`, `Workflow`, `Episode`.
- **N-ary Typed Hyperedges**: `Evidence`, `FactRelation`, `Supersedes`, `Contradicts`, `Supports`, `WorkflowStep`, `SkillAppliesTo`, `SkillRequires`, `SkillFailsUnder`, `EpisodeTrace`, `WikiLink`, `Community`.
- **Built-In Progressive Disclosure (L0 / L1 / L2)**: Every node stores three exact token-accounted tiers:
  - `L0` (*handle*, ~15–25 tokens): ID, kind, title, tags, confidence/utility badge.
  - `L1` (*digest*, ~60–150 tokens): distilled summary, triggers, invariants.
  - `L2` (*full*): full markdown body, code/steps, verification checks.

### Pillar 2: Subjective Logic & Bi-Temporal AGM Belief Revision
- Every `Fact` and `Hyperedge` carries bi-temporal coordinates `(valid_from, valid_to, tx_from, tx_to)` and a Subjective Logic opinion $\omega = (b, d, u, a)$ with $b+d+u=1$ and projected probability $P(\omega) = b + a u$.
- Supports **Trust Discounting** ($\omega^A_B \otimes \omega^B_X$) by source tier (Verified Test / Human Spec > Curated Wiki > Agent Inference > Noisy Log) and **Cumulative Belief Fusion** ($\omega_1 \oplus \omega_2$) when independent evidence corroborates a claim.
- Canonical claim keys `(subject, predicate, scope)` trigger formal AGM resolution:
  - **Expand**: novel claim key → insert active fact.
  - **Belief Update** (newer `valid_from`): close prior fact's `valid_to`, add directed `Supersedes` hyperedge (preserving point-in-time history).
  - **Belief Revision** (overlapping `valid_time`, conflicting value): compare epistemic dominance; promote dominant claim, quarantine dominated low-trust claims (`Disputed`), or keep both with conflict alerts when genuinely ambiguous.

### Pillar 3: 5-Stage Cognitive-Spectral Hybrid Retrieval
1. **Multi-Signal Seeding & Local `ColBERT` `MaxSim` Semantics**: Field-weighted **BM25+** + DF-pruned inverted subword character-trigrams + **pure-Rust `ColBERT`-style Late-Interaction `MaxSim`** over 128-dim Shifted-PPMI + hypergraph-smoothed Random-Indexing vectors (plus optional `HttpEmbedder` for Ollama/OpenAI neural models), fused via **Reciprocal Rank Fusion (RRF)** with calibrated out-of-domain **abstention** (`confidence`, `abstained`).
2. **Conjunctive Heat Kernel Hypergraph Diffusion ($k \ge 1$)**: Sparse active-frontier bipartite diffusion over incidence matrix $H$ using zero-hash flat CSR scratchpads, soft logical AND-gate synergy ($1 + 0.65 \ln c$) when multiple preconditions hit the same $n$-ary hyperedge, hyperedge-size dampening $|e|^{-\gamma}$, hub-degree normalization, temporal validity gating, and **asymmetric supersession forwarding** (`Older → Newer` along `Supersedes` edges).
3. **ACT-R Cognitive Activation**: Base-level power-law reinforcement $B_i(t) = \ln(\sum_j \max(t - t_{i,j}, \Delta)^{-d} + \epsilon)$ smoothly blended with spreading activation and epistemic certainty $P(\omega_i)$.
4. **Bayesian Expected-Utility Skill Routing & Page-Hinkley Drift Detection**: Scores procedural skills/workflows via $\text{rel}^\eta \cdot \text{bandit}^\kappa$ using discounted Beta-Bernoulli posteriors (global + per-context hierarchical shrinkage) with a Page-Hinkley change-point detector that collapses stale optimistic priors within ~1–2 failures after environment drift, plus `SkillFailsUnder` pitfall guards.
5. **Multi-Resolution Novelty-Discounted Submodular Knapsack Context Packing (CELF)**: Optimizes a novelty-aware monotone submodular objective combining relevance, Facility Location coverage (zero duplicate waste), concave type-diversity ($\sqrt{\cdot}$ over Wiki/Workflow/Skill/Fact), and prerequisite dependency closure across upgrade transitions (`None → L0 → L1 → L2`) under a strict token budget $B$, emitted in KV-cache-friendly canonical order.

### Pillar 4: Closed-Loop Self-Improvement (`feedback`, `dream`, `gate`)
- **Online Credit Assignment**: Episodes update discounted Beta skill posteriors, reinforce Hebbian hyperedges on successes, attach `SkillFailsUnder` pitfall links on failures, and record ACT-R access traces.
- **MDL Workflow Induction**: Mines frequent successful skill/action sequences and distills staged `Candidate` `Workflow` nodes only when Minimum Description Length compression gain $\Delta L_{\text{MDL}} > 0$ and empirical success rate exceeds threshold.
- **Offline Dream Consolidation**: Runs $O(N)$ rare-token inverted prefix blocking for Subjective Logic near-duplicate fusion, broken-skill UCB pruning, label-propagation community `WikiPage` synthesis, and contradiction linting.
- **Held-Out Pareto Non-Regression Gate & Bilevel Meta-Tuning**: Staged workflows and meta-tuned retrieval weights are promoted from `Candidate` to `Active` only if held-out replay improves aggregate quality with **zero regressions** on previously solved tasks.

### Pillar 5: Autonomous Ingestion & Harness Interfaces
- **Incremental Workspace Sync (`src/ingest/sync.rs`)**: Content-hashed ingestion of `AGENTS.md`, `CLAUDE.md`, `SKILL.md` (YAML frontmatter), `workflows/`, `wiki/`, `docs/`, `[[wikilinks]]`, and inline facts while preserving learned bandit posteriors across file edits.
- **Multi-Session Transcript Extractor (`src/ingest/transcript.rs`)**: Deterministic extraction of evolving preferences, causal chains, remedies, and pitfalls directly into bi-temporal AGM claims and typed hyperedges (plus optional `HttpLlmExtractor` adapter).
- **MCP JSON-RPC 2.0 Stdio Server (`src/io/mcp.rs`)**: Exposes 8 native tools (`wiki_pack`, `wiki_search`, `wiki_retain`, `wiki_feedback`, `wiki_reflect`, `wiki_inspect`, `wiki_sync`, `wiki_ingest_transcript`).

---

## 3. Experimental Methodology & 8-Track Benchmark Suite

We validate every architectural choice through a deterministic 8-track Rust benchmark suite (`agent-wiki-bench`) comparing `FlatBM25`, `HybridRRF`, `BinaryGraphPPR`, and six iterative versions (`v1 → v6`) of `agent_wiki_rs`:

1. **Track 1 — Multi-Hop Associative, N-ary Hyperedge & Supersession-Forward Retrieval**: Recall@5, MRR, NDCG@10, 3-Hop Hit@5, Hub/Stale Clean%.
2. **Track 2 — Bi-Temporal Truth, Time-Travel, Anti-Poison & Conflict F1**: Current-Truth Acc, Stale/Poison Suppression, Historical Point-in-Time Acc, Conflict Detection F1.
3. **Track 3 — Token-Budgeted Submodular Context Packing**: Aspect Coverage@Budget, Redundancy Ratio, Aspects per 100 Tokens.
4. **Track 4 & 4B — Non-Stationary Skill Routing, Context Split & Pitfalls**: Overall & Post-Drift Success, Cumulative Regret, Adaptation Lag, Opposite-Context Routing (`postgres` vs. `sqlite`), Pitfall Suppression.
5. **Track 5 — Closed-Loop Self-Improvement, MDL Induction & Pareto Gate**: Held-Out Lift, Duplicate Compaction, Broken-Skill Pruning, MDL Workflow Induction, Adversarial Harmful Candidate Rejection.
6. **Track 6 — Systems Scale & Latency**: p50/p95 search, packing, and Dream consolidation latency across 500 → 10,000 nodes (12,493 hyperedges).
7. **Track 7 — Auto-Ingested Multi-Session Transcripts, Pure Synonyms & Abstention**: Evolving Session Temporal Acc, Zero-Overlap Pure-Synonym Recall@3, Cross-Session Multi-Hop Remedy, Balanced Abstention Safety.
8. **Track 8 — Real Workspace Incremental Sync**: Cold vs. incremental no-op sync timing, auto-wired `[[wikilinks]]`, bandit preservation on edit, and end-to-end repository QA accuracy.

See [BENCHMARK_LOG.md](BENCHMARK_LOG.md) for full `v1 → v6` measured tables.
