# Iterative Benchmark Log (`v1` → `v7`)

Every architectural decision in `agent_wiki_rs` was verified through a repeatable `test -> benchmark -> diagnose -> improve -> re-benchmark` loop on the deterministic 10-track Rust benchmark suite (`cargo run --release --bin agent-wiki-bench`).

## Iteration Progression Summary

| Metric | FlatBM25 | HybridRRF | BinaryGraphPPR | **v1** | **v2** | **v3/v4** | **v5** | **v6 (`v0.0.1`)** | **v7 (`v0.0.2`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1: Recall@5** | 44.4% | 47.2% | 80.6% | 94.4% | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** |
| **T1: MRR / NDCG@10** | 0.173 / 0.275 | 0.179 / 0.272 | 0.319 / 0.516 | 0.456 / 0.623 | 0.704 / 0.803 | 0.889 / 0.927 | 0.972 / 0.974 | 0.944 / 0.961 | **0.944 / 0.961** |
| **T1: 3-Hop Hit@5 / Clean%** | 50% / 77.8% | 60% / 77.8% | 40% / 44.4% | 80% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | **100% / 100%** |
| **T2: Cur / StaleSupp / Hist** | 50 / 0 / 50% | 30 / 0 / 50% | 50 / 0 / 50% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% | **100 / 100 / 100%** |
| **T2: Conflict Detection F1** | 0.000 | 0.000 | 0.000 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |
| **T3: AspectCov / Redund (↓)** | 47.2% / 0.715 | 69.4% / 0.393 | 50.0% / 0.463 | 100% / 0.389 | 100% / 0.000 | 100% / 0.000 | 100% / 0.000 | 100% / 0.000 | **100% / 0.000** |
| **T3: Aspects / 100 Tokens (↑)** | 0.731 | 0.814 | 0.648 | 1.086 | 1.614 | 2.377 | 2.150 | 2.377 | **2.377** |
| **T4: Skill Success (All / Post-Drift)** | 26.7% / 13.3% | 26.7% / 13.3% | 26.7% / 13.3% | 55.0% / 18.3% | 85.8% / 80.0% | 86.7% / 81.7% | 86.7% / 81.7% | 88.3% / 85.0% | **88.3% / 85.0%** |
| **T4: Regret (↓) / AdaptLag (↓)** | 84.40 / 20ep | 84.40 / 20ep | 84.40 / 20ep | 51.54 / 19ep | 8.44 / 1.7ep | 7.46 / 1.3ep | 7.46 / 1.3ep | 5.62 / 0.7ep | **5.62 / 0.7ep** |
| **T4B: PG / SQLite / Pitfall** | — | — | — | — | — | 100 / 100 / true | 100 / 100 / true | 100 / 100 / true | **100 / 100 / true** |
| **T5: Held-Out Lift & Harmful Rej** | — | — | — | 0.546 → 0.860 | 0.895 | 0.930 → 1.000 (1/1) | 0.895 (1/1) | 0.930 → 1.000 (1/1) | **0.930 → 1.000 (1/1)** |
| **T6: Search p50 (500 / 2k / 5k / 10k)** | — | — | — | 761µs / 3.6ms / 11.3ms / — | 918µs / 5.0ms / 15.4ms / — | 248µs / 856µs / 1.95ms / 2.68ms | 339µs / 861µs / 1.74ms / 4.86ms | 588µs / 869µs / 1.45ms / 2.03ms | **560µs / 840µs / 1.44ms / 1.99ms** |
| **T6: Dream ms (5k / 10k nodes)** | — | — | — | 12,470 ms / — | 28.69 ms / — | 33.14 / 62.44 ms | 27.32 / 58.52 ms | 28.51 / 55.48 ms | **26.76 / 53.59 ms** |
| **T7: Session Temporal Acc** | 33.3% | 33.3% | — | — | — | — | 100.0% | 100.0% | **100.0%** |
| **T7: Pure-Synonym Recall@3** | 0.0% | 12.5% | — | — | — | — | 50.0% | 100.0% | **100.0%** |
| **T7: Cross-Session Multi-Hop** | 50.0% | 50.0% | — | — | — | — | 50.0% | 100.0% | **100.0%** |
| **T7: Unanswerable Abstention** | 68.8% | 77.1% | — | — | — | — | 68.8% | 100.0% | **100.0%** |
| **T8: Repo Sync QA / Inc Skip** | — | — | — | — | — | — | 100% / 5/5 | 100% / 5/5 (0.35ms) | **100% / 5/5 (0.41ms)** |
| **T9: Code `file:line` / Cross-Hop** | — | — | — | — | — | — | — | — | **100.0% / 100.0%** |
| **T9: 5-Check Lint / Clean Prec** | — | — | — | — | — | — | — | — | **5/5 / 100.0% (AGM Cascade)** |
| **T9: File-Back MRR Lift** | — | — | — | — | — | — | — | — | **0.000 → 1.000 (+1.000)** |
| **T10: DeepResearch vs Single-Shot** | — | — | — | — | — | — | — | 66.7% (SS) | **100.0% (+33.3%)** |
| **T10: Pitfall Recall (SS → DR)** | — | — | — | — | — | — | — | 0.0% (SS) | **100.0% (+100%)** |
| **T10: Mermaid Valid / `compile-wiki`** | — | — | — | — | — | — | — | — | **100.0% / ~2.0 ms** |

## v6 → v7 (`v0.0.2`): Karpathy `llm-wiki` + `DeepWiki-Open` Upgrades (Tracks 9 & 10)
- Added polyglot structural source-code parser (`.rs`, `.ts`, `.tsx`, `.js`, `.jsx`, `.py`, `.go`, `Cargo.toml`, `package.json`) extracting `file:line` symbol nodes + `CodeDefines`/`CodeImports` hyperedges, 5-check structural `lint` with cascading AGM staleness, compounding `file_back`, append-only `log.md`, deterministic Mermaid generator, 3-pass iterative `DeepResearch`, `compile-wiki` (`Concise` / `Comprehensive`), zero-dep local HTTP viewer (`serve`), and lossless v2 snapshots persisting `SyncManifest` across CLI restarts.
- **Diagnosed via Track 9 + Live Dogfooding on `agent_wiki_rs`**:
  1. Unresolved link clearing inside the per-edge loop wiped dangling `WikiLink` records on files also declaring `requires:`; fixed to clear once per unique `src_id`, plus superseding previous `CodeDefines` symbols when a code file is edited.
  2. Live dogfooding on `agent_wiki_rs` (59 files, 238 symbols, 319 active nodes) revealed 4 false-positive broken links caused by literal `` `[[wikilinks]]` `` inside inline code spans; skipping fenced code blocks and inline backticks in `extract_links` lifted live repo health to **100.0% (0 false positives)**.
  3. Live `DeepResearch` on `agent_wiki_rs` exposed undirected `CodeImports` hub fan-out through `crate::model` / `crate::error` in Pass 3; restricting `CodeImports` expansion to outgoing dependencies with super-hub damping eliminated unrelated modules and surfaced `src/retrieval/packer.rs` + `src/retrieval/tokenizer.rs:98` (`token_jaccard`) directly.

## v4 → v5 → v6 Upgrades

### v5: Local PPMI Semantic Layer + Autonomous Ingesters + Tracks 7 & 8
- Built `LocalSemanticIndex` (128-dim PPMI Random Indexing), `HttpEmbedder` + `HttpLlmExtractor` (zero-dep HTTP/1.1 adapters for Ollama/OpenAI), Markdown/`SKILL.md`/`AGENTS.md`/`[[wikilink]]` incremental directory sync, and natural-language multi-session transcript claim/causal/remedy/pitfall extractor.
- Track 7 immediately exposed three flaws in v5: single-vector mean-pooling diluted pure-synonym scores (`SynRec@3 = 50%`) and caused false abstentions (`Abstain = 68.8%`), while a 3-node causal loop bounced heat back onto symptom anchors (`CrossHop = 50%`).

### v6: ColBERT-Style Late-Interaction `MaxSim` + Clean Causal Topology + Top-96 Candidate Pruning
- Upgraded `LocalSemanticIndex` from mean-pooling to **ColBERT-style Late-Interaction `MaxSim`** (`(1/|Q|) sum_q max_d cos(e(q), e(d))`) with inverted synonym-clique candidate ranking (capped at top-96 candidates for sub-millisecond speed) and OOV dilution for clean out-of-domain abstention.
- Rewired transcript causal edges as crisp non-looping `Symptom -> Cause` + `Evidence` hyperedges.
- **Measured impact**: Track 7 jumped to **100% / 100% / 100% / 100%** across all four metrics, Track 4 post-drift rose to **85.0%** (`Regret = 5.62`, `AdaptLag = 0.7 ep`), and Track 6 latency dropped to **869 µs** @ 2K nodes and **2.03 ms** @ 10K nodes!

## What Each Iteration Diagnosed & Fixed

### v1 → v2: Algorithmic Foundations Breakthrough
- **Diagnosed in v1**:
  1. Monotonically decaying PPR (`k=0` self-teleport mass) drowned out 3-hop recovery skills (`3-HopHit = 80%`, `MRR = 0.456`).
  2. Linearly mixing bounded bandit factors could not overcome a 2.3× lexical bias on broken/trap skills (`PostDrift = 18.3%`, `AdaptLag = 19 ep`).
  3. Spare-budget L0 pointer sweep leaked near-duplicates back into packed packets (`RedundRatio = 0.389`).
  4. Unfiltered top-5 conflict check caused 1 false positive (`ConflictF1 = 0.800`).
  5. Naive $O(N^2)$ Jaccard deduplication made 5,000-node Dream take 12.47 seconds.
- **Invented & Implemented in v2**:
  - **Heat Kernel Hypergraph Diffusion (Chung 2007, $k \ge 1$)** peaking at 2–3 hops → `3-HopHit` jumped `80% → 100%`, `MRR` `0.456 → 0.704`.
  - **Bayesian Decision-Theoretic Expected Utility (`rel^0.42 * bandit^1.85`) + Page-Hinkley Change-Point Drift Detector** → `PostDrift` jumped `18.3% → 80.0%`, `AdaptLag` plummeted `19.0 → 1.7 ep`, regret dropped **84%**.
  - **Novelty-Discounted MMR-Submodular Knapsack + Redundancy-Guarded L0 Pointers** → `RedundRatio` dropped `0.389 → 0.000`.
  - **Rare-Token Inverted Prefix Blocking for Dream Dedup** → **435× speedup** (`12,470 ms → 28.69 ms`).

### v2 → v3: Neuro-Symbolic Synergy & Zero-Hash Systems Speedup
- **Diagnosed in v2**:
  1. `HashMap` allocations inside 7-hop diffusion + $O(N)$ `active_conflicts` full scan inflated 5,000-node search to `15.4 ms`.
  2. Query-echoing raw `Symptom` seed nodes still beat 2–3 hop actionable `Skill`/`WikiPage` destinations on MRR (`0.704`).
  3. Page-Hinkley reset shrank `beta` too aggressively, inflating `posterior_std` and causing occasional UCB rebound onto freshly broken skills.
- **Invented & Implemented in v3**:
  - **Conjunctive N-ary Hyperedge Synergy (`1 + 0.65 ln(c)`)**: soft logical AND-gates inside hypergraph diffusion.
  - **Anchor-to-Answer Procedural Destination Lift**: prioritizes graph-reached remedies/workflows over echoing raw symptom seeds → `MRR` jumped `0.704 → 0.889`, `NDCG@10` `0.803 → 0.927`, Track 5 held-out composite reached **`1.000`**.
  - **Zero-Hash Flat Scratchpad Diffusion + $O(1)$ Slot-Indexed Conflict Lookup + DF-Pruned Inverted Trigrams** → **10× faster 5,000-node search** (`15.4 ms → 1.5 ms`).
  - **High-Certainty Failure Collapse on Page-Hinkley Reset** → `AdaptLag` tightened to `1.3 ep`, regret down to `7.46`.

### v3 → v4: Full Persistence Fidelity, Adversarial Stress Verification & 10K Scale
- **Diagnosed via integration tests**: Snapshot serialization originally dropped `bandit.context_posteriors` and `actr.accesses` on reload.
- **Fixed & Verified in v4**:
  - Full lossless JSON persistence of contextual bandit posteriors, ACT-R reinforcement traces, Subjective Logic opinions, bi-temporal intervals, and Hebbian hyperedge weights.
  - Reusable $O(\text{touched})$ scratch buffers in `LexicalIndex::score_query_fast`.
  - Added **Track 4B** (context-conditional Postgres vs SQLite routing: **100% / 100%** + pitfall suppression) and **Track 5B** (adversarial harmful candidate rejected **1/1** by strict zero-regression Pareto gate).
  - Verified **10,000-node / 12,493-hyperedge** scaling: **2.68 ms** search p50, **2.94 ms** submodular pack p50, **62.4 ms** Dream consolidation.
