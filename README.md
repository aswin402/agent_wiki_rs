<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Release][release-shield]][release-url]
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
    <a href="docs/BENCHMARK_LOG.md">View Benchmarks</a>
    &middot;
    <a href="CHANGELOG.md">Changelog (v0.0.4)</a>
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
| **Structural Health & Shield** | **8-Check `lint` + AGM Cascade + `AgentShield` Security Gate** | Catches orphans, broken links, gaps, conflicts, AGM stale syntheses, SCC cycles, complexity hotspots, prompt injection & leaked secrets automatically |
| **Continuous Learning & Hooks** | **Project-Scoped Instincts + Lifecycle Hooks + `PreCompact`** | Isolates project habits (`0%` leak), auto-promotes universal habits at ≥2 projects, clusters mature instincts into skills, and preserves state across context compaction |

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

Measured deterministically across **14 adversarial evaluation tracks** (`cargo run --release --bin agent-wiki-bench`) against standard harness baselines (`FlatBM25`, `HybridRRF`, `BinaryGraphPPR`). See the full `v1 → v9` iteration log in [docs/BENCHMARK_LOG.md](docs/BENCHMARK_LOG.md).

| Track & Metric | FlatBM25 (FTS5-like) | HybridRRF (QMD-like) | BinaryGraphPPR (GraphRAG-like) | **`agent_wiki_rs` v0.0.4** |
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
| **T6 — Search p50 (500 / 2k / 5k / 10k nodes)** | — | — | — | **632µs / 921µs / 1.62ms / 2.38ms** |
| **T6 — Dream Consolidation (5k / 10k nodes)** | — | — | — | **30.3 ms / 59.9 ms** |
| **T7 — Auto-Transcript Temporal / Synonym@3** | 33.3% / 0.0% | 33.3% / 12.5% | — | **100.0% / 100.0%** |
| **T7 — Cross-Session Hop / Abstention Safety** | 50.0% / 68.8% | 50.0% / 77.1% | — | **100.0% / 100.0%** |
| **T8 — Repo Incremental Sync QA / Skip** | — | — | — | **100.0% / 5/5 (0.49ms)** |
| **T9 — Code `file:line` / 5-Check Lint / File-Back** | — | — | — | **100% / 5/5 / MRR +1.000** |
| **T10 — 3-Pass DeepResearch / Pitfalls / Mermaid** | 66.7% / 0.0% (1-shot) | — | — | **100% / 100% / 100%** |
| **T11 — Tarjan SCC F1 / Entry-Leaf / Impact R&P** | — | — | — | **1.000 / 100% / 100% & 100%** |
| **T12 — C4 Rubric / Multimodal Mermaid / Static Site** | — | — | — | **100% / 100% / 0.27 ms** |
| **T13 — Scope Leak / Global Promo / Shield F1 / PreCompact** | — | — | — | **0.0% / 100% / 1.000 / 100%** |
| **T14 — CI/Docker Ops QA / Inc Wiki Skip / Side-Ch / Eval** | — | — | — | **100% / 100% / -91.7% tok / 100%** |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- GETTING STARTED -->
## Getting Started

`agent_wiki_rs` has **zero external Rust dependencies** — it compiles completely offline in seconds with a standard Rust toolchain.

### Prerequisites

* Rust toolchain (Edition 2024, `rustc >= 1.85`)
  ```sh
  rustc --version
  cargo --version
  ```

### Installation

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
4. Reproduce the full 14-track benchmark suite
   ```sh
   cargo run --release --bin agent-wiki-bench
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- USAGE -->
## Usage

### CLI Quickstart

```sh
# 1. Incrementally ingest Markdown + 8-language code + SQL + boundaries + Docker/CI/Makefile
./target/release/agent-wiki sync .

# 2. Run 8-check structural & security lint + AgentShield prompt-injection/secret scan
./target/release/agent-wiki lint
./target/release/agent-wiki shield --quarantine

# 3. Record project-scoped instincts (auto-promoting to global when seen in >=2 projects)
./target/release/agent-wiki instinct observe my_app rust "editing Cargo.toml" "run cargo clippy --all-targets"

# 4. Generate ready-to-use lifecycle hooks (SessionStart, PostToolUse, PreCompact, Stop)
./target/release/agent-wiki install-hooks claude my_app

# 5. Compute reverse-dependency blast radius for modified files (or --git)
./target/release/agent-wiki impact --git .

# 6. Run 3-pass iterative DeepResearch with file:line citations, Mermaid graph & --file-back
./target/release/agent-wiki research "how does submodular context packing eliminate duplicates" --file-back 650

# 7. Auto-compile an incremental C4 + Bottom-Up wiki tree AND a zero-server static HTML site
./target/release/agent-wiki compile-wiki ./wiki_compiled comprehensive --static-site

# 8. CI-gate your knowledge base & skills with a declarative wiki_eval.json suite
./target/release/agent-wiki eval wiki_eval.json
```

### MCP Server Integration

`agent-wiki mcp` runs a built-in JSON-RPC 2.0 **Model Context Protocol (MCP)** stdio server exposing **16 tools** (`wiki_pack`, `wiki_search`, `wiki_retain`, `wiki_feedback`, `wiki_reflect`, `wiki_inspect`, `wiki_sync`, `wiki_ingest_transcript`, `wiki_lint`, `wiki_file_back`, `wiki_research`, `wiki_compile_wiki`, `wiki_topology`, `wiki_impact`, `wiki_shield`, `wiki_instinct`) with automatic file side-channel spillover for oversized outputs.

Drop it into **Claude Code**, **Codex CLI**, **OpenCode**, **Hermes Agent**, or **Oh My Pi**:

```json
{
  "mcpServers": {
    "agent-wiki": {
      "command": "/path/to/agent_wiki_rs/target/release/agent-wiki",
      "args": ["mcp"],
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
- [x] Incremental Markdown/`SKILL.md`/`AGENTS.md` + 8-language code (`CodeCalls`/`CodeExtends`), boundaries, SQL DDL, CI/Docker artifacts & 16-tool MCP server with file side-channel spillover
- [x] 8-check structural `lint` (incl. AGM cascading staleness, Tarjan SCC cycles, complexity & `AgentShield` security), compounding `file-back`, and `log.md`
- [x] Project-scoped atomic instincts, confidence decay, >=2-project global promotion, lifecycle hooks (`SessionStart`, `observe`, `PreCompact`, `SessionEnd`), and declarative CI `eval` harness
- [x] 3-pass iterative `DeepResearch`, Tarjan/Kahn topology, reverse-dependency blast-radius `impact`, deterministic Mermaid (`C4`/`sequenceDiagram`/`erDiagram`), incremental C4 `compile-wiki`, static HTML site export & local HTTP viewer (`serve`)
- [x] Lossless v3 persistence of `SyncManifest`, instincts, episodes, operation log, and unresolved links
- [x] 14-track comparative benchmark suite scaling to 10,000+ nodes
- [ ] Optional TLS (`https://`) feature flag for remote OpenAI/Anthropic embedding & extraction APIs
- [ ] Live filesystem watcher daemon (`agent-wiki watch`) for real-time IDE/harness sync
- [ ] End-to-end live-LLM harness evaluation harness on public LoCoMo & LongMemEval JSONL datasets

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
* **Knowledge & Memory Systems**: Andrej Karpathy's *LLM Wiki*, *DeepWiki-Open* (AsyncFuncAI), *deepwiki-rs / Litho* (sopaco), *CodeWiki & CodeWikiBench* (FSoft-AI4Code), *Hindsight* (Vectorize), *HippoRAG 2* (ICML 2025), *HyperGraphRAG*, *Graphiti / Zep*, *A-MEM* (NeurIPS 2025), *ACE* (ICLR 2025), *Agent Workflow Memory (AWM)*, *SkillWeaver*, *GEPA* (ICLR 2026), *MemEvolve*, *SimpleMem*, *QMD*, and *Graphify*
* **Mathematical Foundations**: Jøsang's *Subjective Logic*, Alchourrón–Gärdenfors–Makinson (*AGM Belief Revision*), Chung's *Heat Kernel PageRank*, Anderson's *ACT-R*, Leskovec's *CELF Submodular Optimization*, Khattab & Zaharia's *ColBERT MaxSim*, and Rissanen's *Minimum Description Length (MDL)*

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[release-shield]: https://img.shields.io/badge/version-v0.0.4-F97316?style=for-the-badge
[release-url]: https://github.com/aswin402/agent_wiki_rs/releases/tag/v0.0.4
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
