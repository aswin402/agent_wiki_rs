<a id="readme-top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.jpg">
  <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.jpg">
  <img alt="agent_wiki_rs — Bi-Temporal Attributed Hypergraph Knowledge, Skill, Workflow &amp; Self-Improvement Engine" src="./assets/hero-dark.jpg" width="100%">
</picture>

<br /><br />

[![Release][release-shield]][release-url]
[![Stack][stack-shield]][quickstart-url]
[![Stars][stars-shield]][stars-url]
[![CI][ci-shield]][ci-url]
[![License][license-shield]][license-url]

</div>

---

### Unify Agent Knowledge, Skills, Workflows &amp; Self-Improvement in One Zero-Dependency Rust Hypergraph

> *Flat markdown notes rot, isolated `SKILL.md` directories never learn from failures, and top-k RAG blows context windows on redundant chunks.*

**`agent_wiki_rs`** (`v0.26.0`) is a single-binary, pure-`std` Rust engine (`0` external crates, `#![forbid(unsafe_code)]`) that unifies wikis, polyglot code graphs, $n$-ary facts, procedural skills, workflows, and execution episodes inside a **Bi-Temporal Attributed Hypergraph**. It pairs formal **AGM belief revision** and **Subjective Logic** with sub-millisecond **25,000-node retrieval (`0.93 ms`)**, a **`62.5 µs` warm local daemon**, **CELF submodular context packing**, and **Pareto-gated self-improvement** behind a lean **12-tool MCP** interface (`-91.9%` schema overhead).

---

## Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Bi-Temporal Truth &amp; Anti-Poisoning</h3>
      <p>Separates real-world <code>valid_time</code> from <code>tx_time</code> using Subjective Logic opinions and formal AGM belief revision. Blocks low-trust poisoning, preserves time-travel history, enforces Ed25519 + RFC 6962 Merkle <code>PoEM</code> execution receipts, and screens retrieved context with compositional <code>MIND</code> injection guards.</p>
    </td>
    <td width="50%" valign="top">
      <h3>Sub-Millisecond Hybrid Hypergraph IR</h3>
      <p>Combines interned <code>Block-Max WAND</code>, flat CSR Conjunctive Heat Kernel Diffusion, <code>ColBERT MaxSim</code> PPMI, optional pure-<code>std</code> 4-bit <code>Model2Vec</code> (<code>4.51 MB</code> RAM) / <code>RaBitQ-4bit</code> / <code>TurboQuant</code> / <code>LEANN</code>, and <code>HippoRAG 2</code> recognition memory—serving 25,000-node queries in <code>0.93 ms</code> (<code>62.5 µs</code> via warm daemon).</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Token-Budget Packing &amp; KV-Cache Stability</h3>
      <p>Novelty-discounted <code>CELF</code> submodular knapsack selects both which nodes and which zoom tier (<code>L0</code>/<code>L1</code>/<code>L2</code>) fit your hard token budget. <code>SmartCrusher</code> compresses noisy logs and JSON by 69–94% behind lossless <code>CCR</code> hashes while <code>CacheAligner</code> pins stable prefixes for 100% KV-cache hits.</p>
    </td>
    <td width="50%" valign="top">
      <h3>Pareto-Gated Autonomous Self-Improvement</h3>
      <p>Routes procedural skills via discounted bandits with Page-Hinkley drift detection (<code>0.7</code>-episode recovery), mines traces via <code>SkillOpt</code> / <code>GEPA</code> / <code>ACE</code> / <code>TAME</code> behind an Anti-Over-Consolidation and zero-regression Pareto gate, and compiles 8-language codebases, 11 document formats, and hierarchical <code>DOX</code> contracts offline.</p>
    </td>
  </tr>
</table>

<div align="center">
  <img src="./assets/external_showdown.svg" alt="agent_wiki_rs Real-World External Benchmark Showdown" width="96%">
  <br />
  <sub>Measured on unmodified official <code>LoCoMo</code> (1,536 QA), <code>LongMemEval</code> (500/500 instances, 80,305 turns), and Live OpenAI Codex CLI paired A/B evaluations. Full protocol in <a href="./docs/EXTERNAL_BENCHMARK_SHOWDOWN.md">docs/EXTERNAL_BENCHMARK_SHOWDOWN.md</a>.</sub>
</div>

---

## Quick Start

### Human Quick Start (30 Seconds)

```sh
# 1. Install the standalone binary and auto-wire your MCP clients (Claude, Codex, Cursor, OpenCode, Windsurf)
curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh | sh -s -- --client auto

# 2. Index your repository (Markdown, 8-language code with file:line, SQL, OpenAPI, CI & 11 doc formats)
agent-wiki sync .

# 3. Ask a grounded, auto-routed query or pack a token-budgeted context packet
agent-wiki ask "What is the blast radius of changing src/io/wal.rs?"
agent-wiki pack "hypergraph diffusion" 800 --cache-aligned
```

On Windows (PowerShell), run `$env:AGENT_WIKI_MCP_CLIENT = "auto"; irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 | iex`.

> [!TIP]
> Start with `--profile core` (the default): it exposes **12 lean MCP tools** (`-91.9%` schema context bytes vs the 131-tool Full manifest) plus `wiki_dispatch` and single-call `wiki_pipe` (`Code Mode`, `-99.8%` intermediate tokens) to reach every capability on demand. Run `agent-wiki daemon start` to keep indexes warm in RAM for `62.5 µs` queries.

### For AI Coding Agents &amp; LLMs

> [!NOTE]
> **Agent Entrypoint:** Before modifying this repository, read [AGENTS.md](./AGENTS.md) (architecture, commands, and safety policy), [onpkg.json](./onpkg.json) (project scripts and sources), [docs/RESEARCH_AND_ARCHITECTURE.md](./docs/RESEARCH_AND_ARCHITECTURE.md), and [docs/BENCHMARK_LOG.md](./docs/BENCHMARK_LOG.md).

**One-Line Setup Prompt** *(paste into Claude Code, Antigravity, Codex CLI, or Cursor)*:

```text
Read AGENTS.md, run `agent-wiki doctor --dir .` and `agent-wiki sync .`, then use `wiki_ask` or `wiki_pack` (profile: core) before editing any source files and verify changes with `forge fmt --check && forge clippy --all-targets -- -D warnings && forge test`.
```

**Connect as an MCP Server** *(stdio JSON-RPC 2.0, or `agent-wiki mcp-http` for MCP 2025–2026 Streamable HTTP + SSE + `wiki://` Resources)*:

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

---

## Visual Benchmark Breakdown

All numbers below are measured deterministically by `forge run --release --bin agent-wiki-bench` (50 tracks, 194/194 unit &amp; integration tests green) and `cargo run --release --bin agent-wiki-ext-bench`. See [docs/BENCHMARK_LOG.md](./docs/BENCHMARK_LOG.md) and [docs/EXTERNAL_BENCHMARK_SHOWDOWN.md](./docs/EXTERNAL_BENCHMARK_SHOWDOWN.md) for raw logs and statistical tests.

### Track 1 — Multi-Hop Recall@5 (Higher Is Better)

```text
agent_wiki_rs v0.26.0    ████████████████████████████████████████  100.0%  (MRR 0.944, NDCG@10 0.961)
BinaryGraphPPR           ████████████████████████████████          80.6%   (MRR 0.319, NDCG@10 0.516)
HybridRRF (QMD-like)     ███████████████████                       47.2%   (MRR 0.179, NDCG@10 0.272)
FlatBM25 (FTS5-like)     ██████████████████                        44.4%   (MRR 0.173, NDCG@10 0.275)
```

### Live OpenAI Codex CLI Paired A/B — Multi-Session Memory Token Usage (Lower Is Better)

```text
Codex + agent_wiki_rs    ████████████████████                      116,595 tok  (-49.7% tok, -87.5% tool calls, 1.65x faster)
Vanilla Codex CLI        ████████████████████████████████████████  231,695 tok  (6/6 PASS baseline, 8 tool calls)
```

### Latency &amp; Memory Footprint (`v0.26.0` Pure-`std` Release)

```text
Warm Local Daemon        █                                         62.5 us   (452.6x faster than cold load)
5,000-Node Search p50    ██████████████                            885 us    (2.68x faster vs v0.25.0)
25,000-Node Search p50   ███████████████                           0.93 ms   (sub-millisecond at 25K scale)
10,000-Node Search p50   ██████████████████                        1.15 ms   (Pack p50: 1.72 ms, Dream: 58.9 ms)
```

| Real-World Evaluation | Baseline | `agent_wiki_rs` *(0-Model Pure-`std`)* | `agent_wiki_rs + 4-Bit potion-base-8M` *(`4.51 MB` RAM)* | Paired Significance &amp; Efficiency |
| :--- | :--- | :--- | :--- | :--- |
| **Official `LoCoMo`** *(1,536 QA + 446 Cat-5 traps)* | `FlatBM25`: `60.7%` Hit@5 / `0.480` MRR<br>`HybridRRF`: `61.7%` Hit@5 / `0.486` MRR | `64.1%` Hit@5 &middot; `72.5%` Hit@10<br>`0.510` MRR &middot; `33.4%` Cat-5 SPO | **`66.5%`** Hit@5 &middot; **`74.8%`** Hit@10<br>**`59.3%`** FullEv@5 &middot; **`0.525`** MRR | `McNemar p < 0.00001` vs BM25 &amp; RRF &middot; `1.05 ms` &middot; `98.7%` context saved |
| **Official `LongMemEval`** *(500/500, 80,305 turns)* | `FlatBM25`: `82.8%` Hit@5 / `0.632` MRR<br>`HybridRRF`: `84.3%` Hit@5 / `0.633` MRR | `86.0%` Hit@5 &middot; `92.8%` Hit@10<br>`0.689` MRR &middot; `36.7%` `_abs` recall | **`89.1%`** Hit@5 &middot; **`94.0%`** Hit@10<br>**`77.6%`** FullEv@5 &middot; **`0.714`** MRR | `McNemar p < 0.00001` vs BM25 (`p = 0.00043` vs RRF) &middot; `-20.5%` tokens |
| **Live Codex CLI — Codebase (`repo-*`)** *(6 tasks)* | Vanilla Codex: `6/6` PASS<br>`221,065` tok &middot; `6` tool calls &middot; `111.7s` | **`6/6` PASS** &middot; **`175,887`** tok<br>**`3`** tool calls &middot; **`77.5s`** | — | **`-20.4%`** total tokens &middot; **`-50.0%`** shell calls (`3/6` zero-tool) &middot; **`1.44x`** faster |
| **Live Codex CLI — Self-Improvement** *(Session 1 &rarr; 2)* | Stateless Session 2: `0/3` (`0.0%`)<br>`305,846` tok &middot; `36.7s` avg | **`3/3` (`100.0%`)** &middot; **`48,624`** tok<br>**`15.2s`** avg | — | **`+100.0%`** pass lift (`b=3, c=0`) &middot; **`-84.1%`** tokens (`6.29x` fewer) &middot; **`2.42x`** faster |

---

## Why It's Fast: Execution Pipeline

```mermaid
flowchart LR
    A["Sources &amp; Transcripts\n(Code, Docs, 11 MarkItDown Formats)"] --> B["Merkle + Privacy + AGM\n(Bi-Temporal Hypergraph + CSR)"]
    B --> C["5-Stage Cognitive-Spectral IR\n(WAND, CSR Diffusion, 4-Bit Neural)"]
    C --> D["CELF Knapsack &amp; CacheAligner\n(L0/L1/L2 Budget + CCR)"]
    D --> E[("AWBN v2 / WAL / .awslab\n+ Warm Daemon &amp; MCP Core")]
```

| Stage | Complexity | Strategy |
| :--- | :---: | :--- |
| **Incremental Sync &amp; Lineage** | `O(delta)` | Bottom-up `MerkleTree` directory pruning, `CocoIndex` function memoization, and `std::thread::scope` parallel parsing across 8 languages and 11 document formats. |
| **Lexical &amp; Trigram Candidate Gen** | `O(log K)` | `TermId(u32)` interning, zero-`String` streaming query tokenization, 8-byte `(u32, f32)` cache-line postings, `FxHash` maps, and score-exact `BinaryHeap` `Block-Max WAND` pruning (`13 us` 1-node sync). |
| **Hypergraph Diffusion &amp; Neural Recall** | `O(E_active)` | Single-allocation flat CSR hypergraph with reused frontier buffers, inline dynamic `SignalEdgeWeights`, `HippoRAG 2` seed pruning, and optional 4-bit `Model2Vec` / `RaBitQ-4bit` / `TurboQuant` / `LEANN` zero-vector CSR. |
| **Context Packing &amp; Compression** | `O(C log C)` | Novelty-discounted `CELF` submodular knapsack across `L0`/`L1`/`L2` tiers, `SmartCrusher` anomaly-preserving compression with lossless `CCR` handles, and `CacheAligner` KV-prefix pinning. |
| **Durability &amp; Runtime Serving** | `O(1)` | Atomic `O_CREAT \| O_EXCL` file locks, checksummed append-only WAL (`240.4x` vs full rewrite), direct-typed `AWBN` v2 binary codec (`2.92x` faster load), `-98.8%` RAM `.awslab` cold body slabs, and a `62.5 us` resident daemon. |

---

## Configuration &amp; Secrets Contract

> [!CAUTION]
> `agent_wiki_rs` runs 100% offline by default with zero network calls. If you opt into local `llama.cpp` / Ollama embedding or `Julia-1` sidecars, never commit real API keys or tokens to version control—inject credentials exclusively via environment variables and keep local servers bound to loopback (`127.0.0.1`).

| Environment Variable | Type | Default | Sensitive | Validation / Notes |
| :--- | :---: | :--- | :---: | :--- |
| `AGENT_WIKI_DB` | `path` | `.agent_wiki/store.json` | No | Path to JSON or `AWBN` v2 (`.awbin`) store; paired automatically with `.wal`, `.awslab`, and `.lock`. |
| `AGENT_WIKI_WORKSPACE` | `path` | Current working directory | No | Canonicalized workspace sandbox root enforced by MCP file/sync/chart tools. |
| `AGENT_WIKI_MCP_PROFILE` | `enum` | `core` | No | MCP tool-surface profile: `core` (12 tools), `dev` (24 tools), or `full` (131 tools). |
| `AGENT_WIKI_M2V` | `path` | *(unset; checks sibling `model.m2v4`)* | No | Local pure-`std` 4-bit `Model2Vec` `.m2v4` file or directory (e.g., `potion-base-8M`, `4.51 MB` RAM). |
| `AGENT_WIKI_EMBED_URL` | `url` | *(unset; offline mode)* | No | Optional local OpenAI-compatible / `llama.cpp` / Ollama embeddings endpoint (loopback guarded). |
| `AGENT_WIKI_EMBED_PRESET` | `enum` | `auto` | No | Asymmetric prompt &amp; MRL preset for local embedders (7 built-in presets, e.g. `nomic`, `qwen3`, `bge`). |
| `AGENT_WIKI_EMBED_MODEL` | `string` | Preset default | No | Override embedding model identifier sent to `AGENT_WIKI_EMBED_URL`. |
| `AGENT_WIKI_EMBED_DIM` | `usize` | Preset default | No | Optional Matryoshka (MRL) truncation dimension for `RaBitQ-4bit` / `TurboQuant` storage. |
| `AGENT_WIKI_EMBED_API_KEY` | `secret` | *(unset)* | **Yes** | Optional Bearer token for authenticated embedding endpoints; never logged or persisted. |
| `AGENT_WIKI_JULIA_URL` | `url` | *(unset; deterministic fallback)* | No | Optional `SupersonicLabs/Julia-1` `/v1/systemone` sidecar URL for 4-slot parallel rerank &amp; routing. |
| `AGENT_WIKI_JULIA_MODEL` | `string` | Sidecar default | No | Optional model name override for `Julia-1` sidecar requests. |
| `AGENT_WIKI_JULIA_API_KEY` | `secret` | *(unset)* | **Yes** | Optional Bearer token for authenticated `Julia-1` sidecar; never logged or persisted. |

---

## Deep-Dive Accordion

<details>
<summary><strong>Commands, Workflows &amp; Rust Library API</strong></summary>
<br />

| Command | Purpose |
| :--- | :--- |
| `agent-wiki setup <harness> --dir .` | One-command setup for `claude`, `codex`, `opencode`, or `cursor` plus 7-point `doctor` health check |
| `agent-wiki sync .` | Parallel incremental ingest of Markdown, 8-language code (`file:line`), SQL, OpenAPI, CI, and 11 `MarkItDown` formats |
| `agent-wiki ask "<query>"` | 7-intent Auto-Router (factual, procedural, impact, graph-RAG, temporal, symbolic, or multi-scope) |
| `agent-wiki pack "<query>" 800 --cache-aligned` | Submodular `L0`/`L1`/`L2` token-budget packet with `<!-- CACHE_BREAKPOINT -->` KV-prefix stability |
| `agent-wiki daemon start\|status\|query\|stop` | Resident local daemon serving warm queries in `62.5 us` behind serialized atomic writes |
| `agent-wiki mcp --profile core` / `mcp-http` | Stdio JSON-RPC 2.0 or MCP 2025–2026 Streamable HTTP + SSE + `wiki://` Resources server |
| `agent-wiki pipe <plan.json>` | Single-call 12-stage `Code Mode` pipeline (`-99.8%` intermediate context tokens) |
| `agent-wiki research "<query>" --file-back 650` | 3-pass iterative DeepResearch with Faithfulness-Critic-gated compounding write-back |
| `agent-wiki graph-rag "<query>" --mode auto` | Local / Global / Dual / DRIFT Hybrid Graph+RAG with dynamic community pruning and inline citations |
| `agent-wiki lint` / `drift` / `shield --quarantine` | 11-check structural lint, Three-Stream doc-vs-code drift, and `AgentShield` injection/secret scan |
| `agent-wiki ast-grep '<pat>' src` / `goto-def` / `spof` | Pure-`std` structural CST search, zero-LSP Stack Graphs navigation, and Tarjan SPOF / cycle-breakers |
| `agent-wiki skill-opt <id> --stage` / `sleep-cycle` | Bounded text-space skill optimization, 6-phase Sleep-Time Compute, and `TAME` / `PoEM` trust auditing |
| `agent-wiki body-slab` / `compact-wal` / `serve 7878` | `-98.8%` RAM cold body slabs (`.awslab`), WAL compaction, and local HTTP + Wiki LSP 3.17 servers |

**Rust Library API:**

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

</details>

<details>
<summary><strong>All Installation Methods &amp; MCP Profiles</strong></summary>
<br />

| Platform / Method | Command |
| :--- | :--- |
| **Linux / macOS (Prebuilt + SHA-256 Verified)** | `curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh \| sh` |
| **Linux / macOS + Auto-Register MCP Clients** | `curl -fsSL https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.sh \| sh -s -- --client auto` |
| **Windows PowerShell (Prebuilt + Verified)** | `irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 \| iex` |
| **Windows + Auto-Register MCP Clients** | `$env:AGENT_WIKI_MCP_CLIENT = "auto"; irm https://raw.githubusercontent.com/aswin402/agent_wiki_rs/main/install.ps1 \| iex` |
| **Build from Source (Rust >= 1.85, Edition 2024)** | `git clone https://github.com/aswin402/agent_wiki_rs.git && cd agent_wiki_rs && cargo build --release` |

**MCP Profiles (`--profile core|dev|full`):**
- **`core` (default):** Strictly **12 lean tools** (`wiki_ask`, `wiki_pack`, `wiki_search`, `wiki_retain`, `wiki_feedback`, `wiki_sync`, `wiki_impact`, `wiki_research`, `wiki_lint`, `wiki_mental_model`, `wiki_julia_decide`, `wiki_dispatch` + `wiki_pipe`) — `-91.9%` schema bytes vs Full.
- **`dev`:** Focused **24-tool** engineering surface (`core` + `ast-grep`, Stack Graphs, Topology, Drift, Charts, Branches, SQL Semantic Layer, Embeddings).
- **`full`:** Complete **131-tool** manifest exposing every specialized capability directly.

Installer flags for [install.sh](./install.sh) and [install.ps1](./install.ps1): `--version <tag>`, `--dir <path>`, `--system`, `--profile core|dev|full`, `--client claude,claude-desktop,cursor,codex,opencode,windsurf|auto|all`, `--db <path>`, `--from-source`, `--uninstall`.

</details>

<details>
<summary><strong>50-Track Architecture, Verification &amp; Research Index</strong></summary>
<br />

`agent_wiki_rs` is validated continuously across **194 unit &amp; integration tests** and **50 comparative benchmark tracks** (`forge run --release --bin agent-wiki-bench`).

- **Deep Architecture &amp; Proofs:** [docs/RESEARCH_AND_ARCHITECTURE.md](./docs/RESEARCH_AND_ARCHITECTURE.md)
- **Full 50-Track Iteration Log (`v1` &rarr; `v0.26.0`):** [docs/BENCHMARK_LOG.md](./docs/BENCHMARK_LOG.md)
- **Real-World External Showdown (`LoCoMo`, `LongMemEval`, Live Codex CLI A/B):** [docs/EXTERNAL_BENCHMARK_SHOWDOWN.md](./docs/EXTERNAL_BENCHMARK_SHOWDOWN.md)
- **Release History (`v0.0.1` &rarr; `v0.26.0`):** [CHANGELOG.md](./CHANGELOG.md)
- **MCP Trust Verification:** [![M8ven Score](https://m8ven.ai/badge/mcp/aswin402-agent-wiki-rs-uvq8ch?v=58d752d0d8edfaa8104f1f0bdab68099)](https://m8ven.ai/mcp/aswin402-agent-wiki-rs-uvq8ch?s=readme)

**Reproduce offline, 4-bit neural &amp; live external benchmarks:**

```sh
forge run --release --bin agent-wiki-bench
bash benchmarks/fetch_datasets.sh /tmp/agent_wiki_ext_datasets
bash benchmarks/fetch_model2vec.sh /tmp/agent_wiki_models potion-base-8M
cargo run --release --bin agent-wiki-ext-bench -- /tmp/agent_wiki_ext_datasets
```

</details>

<details>
<summary><strong>Roadmap, Contributing, Brand Mark &amp; Acknowledgments</strong></summary>
<br />

**Completed Milestones (`v0.0.1` &ndash; `v0.26.0`):**
- [x] Bi-temporal attributed hypergraph, Subjective Logic + AGM belief revision, Allen-13 causal chains, recursive `Datalog`, and compiled relational Semantic SQL Layer
- [x] Flat CSR Conjunctive Heat Kernel Diffusion, interned `Block-Max WAND`, 4-bit `Model2Vec`/`RaBitQ-4bit`/`TurboQuant`/`LEANN`, `PageIndex` v2/`PageIndexForest`, `xMemory`, `MeMo`, `Supermemory`, `QAnything`, and `Memorilla`
- [x] Pure-`std` 8-language code parser, `ast-grep` CST, zero-LSP Stack Graphs, 11-format `MarkItDown` converter, `CocoIndex` lineage, Git `MemFS`, `.af` Agent Files, and Wiki LSP 3.17
- [x] `Signet` RFC 8032 Ed25519 + RFC 6962 Merkle governance, `TAME` Executor-Evaluator, Anti-Over-Consolidation guard, `PoEM` receipts, `MIND` read-time defense, `HippoRAG 2` recognition memory, `EM-LLM` surprise segmentation, and `AMA-Bench` causality
- [x] Cross-process atomic file locks, `62.5 us` warm local daemon, `-98.8%` RAM `.awslab` cold body slabs, `AWBN` v2 binary codec, MCP 2025–2026 Streamable HTTP + `wiki://` Resources + `Code Mode` `wiki_pipe`, and one-command installers

**Upcoming:**
- [ ] Optional TLS (`https://`) feature flag for remote embedding and extraction APIs
- [ ] Published `crates.io` release and Homebrew tap formula

**Contributing:**
1. Fork the repository and create a feature branch (`git checkout -b feat/your-improvement`).
2. Verify formatting, strict `clippy::pedantic`, docs, and tests: `forge fmt --check && forge clippy --all-targets -- -D warnings && forge test`.
3. Open a pull request describing the change and benchmark delta.

**Brand Mark (`assets/logo.png`):**

<div align="center">
  <img src="./assets/logo.png" alt="agent_wiki_rs Japanese Neo-Traditional Ink &amp; Watercolor Emblem" width="220">
  <br />
  <sub>Unfurling Makimono knowledge scroll, twin notched bi-temporal armillary rings, and five-node attributed hypergraph constellation.</sub>
</div>

<br />

**Acknowledgments:** Synthesizes mathematical foundations from J&oslash;sang's *Subjective Logic*, Alchourr&oacute;n&ndash;G&auml;rdenfors&ndash;Makinson (*AGM Belief Revision*), Chung's *Heat Kernel PageRank*, Anderson's *ACT-R*, Leskovec's *CELF Submodular Optimization*, Khattab &amp; Zaharia's *ColBERT MaxSim*, and Rissanen's *Minimum Description Length (MDL)*, alongside research ideas from *HippoRAG 2*, *TAME*, *EM-LLM*, *AMA-Bench*, *xMemory*, *MeMo*, *PageIndex*, *RAG-Anything*, *Kotaemon*, *Supermemory*, *QAnything*, *Memorilla*, *Semantica*, *Hindsight*, *Graphiti*, *LEANN*, *TurboQuant*, *Signet*, *SkillOpt*, *GEPA*, *ACE*, *OpenViking*, *Cognee*, *Letta*, *MemOS*, *Headroom*, *CocoIndex*, *DOX*, *OKF v0.3*, *ast-grep*, *Stack Graphs*, *MarkItDown*, and *Ragas*.

**Maintainer:** Aswin ([`@aswin402`](https://github.com/aswin402)) &middot; [Open an Issue](https://github.com/aswin402/agent_wiki_rs/issues)

</details>

---

<div align="center">

[![Rust 2024][tech-rust-shield]][rust-url]
[![Zero Crates][tech-zerodeps-shield]][repo-url]
[![Safe Rust][tech-safe-shield]][repo-url]
[![MCP 2025-2026][tech-mcp-shield]][mcp-url]

<br />

<sub>Built with Kurohi craftsmanship &middot; Distributed under the <strong>MIT License</strong> &middot; <a href="#readme-top">Back to top ↑</a></sub>

<br /><br />
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/footer-kurohi-sumie-waves-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./assets/footer-kurohi-sumie-waves-light.png">
  <img alt="Kurohi Sumi-e Ink &amp; Watercolor Waves Footer" src="./assets/footer-kurohi-sumie-waves-dark.png" width="100%">
</picture>

</div>

<!-- MARKDOWN LINKS & IMAGES -->
[release-shield]: https://img.shields.io/github/v/release/aswin402/agent_wiki_rs?style=for-the-badge&labelColor=0d090a&color=ff2414&include_prereleases
[release-url]: https://github.com/aswin402/agent_wiki_rs/releases/tag/v0.26.0
[stack-shield]: https://img.shields.io/badge/RUST_2024-0_CRATES-ff8c42?style=for-the-badge&labelColor=0d090a
[quickstart-url]: #quick-start
[stars-shield]: https://img.shields.io/github/stars/aswin402/agent_wiki_rs?style=for-the-badge&labelColor=0d090a&color=ffd07b
[stars-url]: https://github.com/aswin402/agent_wiki_rs/stargazers
[ci-shield]: https://img.shields.io/github/actions/workflow/status/aswin402/agent_wiki_rs/ci.yml?style=for-the-badge&labelColor=0d090a&color=5ee6b0&label=CI
[ci-url]: https://github.com/aswin402/agent_wiki_rs/actions
[license-shield]: https://img.shields.io/github/license/aswin402/agent_wiki_rs?style=for-the-badge&labelColor=0d090a&color=78dcff
[license-url]: ./LICENSE
[tech-rust-shield]: https://img.shields.io/badge/Rust-Edition_2024-ff8c42?style=for-the-badge&labelColor=0d090a&logo=rust&logoColor=ff8c42
[tech-zerodeps-shield]: https://img.shields.io/badge/Dependencies-Zero_Crates-5ee6b0?style=for-the-badge&labelColor=0d090a
[tech-safe-shield]: https://img.shields.io/badge/Safety-Zero_Unsafe-ff2414?style=for-the-badge&labelColor=0d090a
[tech-mcp-shield]: https://img.shields.io/badge/MCP-JSON--RPC_2.0_%2B_HTTP-78dcff?style=for-the-badge&labelColor=0d090a
[rust-url]: https://www.rust-lang.org/
[repo-url]: https://github.com/aswin402/agent_wiki_rs
[mcp-url]: https://modelcontextprotocol.io/
