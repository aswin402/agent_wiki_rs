# agent_wiki_rs — Agent Instructions

## Project
- **Name:** `agent_wiki_rs` (`v0.0.3`)
- **Runtime:** Rust (Edition 2024, pure `std`, zero external crates)
- **Package Manager:** `cargo`
- **Safety Policy:** `#![forbid(unsafe_code)]` via `Cargo.toml`, strict `clippy::pedantic`

## Commands
- **build:** `cargo build --release`
- **test:** `cargo test`
- **lint:** `cargo fmt --check && cargo clippy --all-targets -- -D warnings`
- **docs:** `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`
- **bench:** `cargo run --release --bin agent-wiki-bench`
- **cli:** `cargo run --release --bin agent-wiki -- --help`
- **mcp:** `cargo run --release --bin agent-wiki -- mcp`

## Architecture
- **Library Facade:** `src/lib.rs` (`AgentWiki`)
- **Domain Model:** `src/model/` (IDs, bi-temporal intervals, Subjective Logic opinions, ACT-R traces, discounted Page-Hinkley bandits, nodes with `source_loc` & `complexity`, 17 typed n-ary hyperedges including `CodeCalls`, `CodeExtends`, `SchemaReferences`)
- **Hypergraph, Belief Revision & Topology:** `src/graph/` (`HypergraphStore`, AGM `retain_node`, `contract_node`, `active_conflicts`, Tarjan SCC + Kahn topological layering `analyze_topology`, reverse-dependency blast-radius `analyze_impact` & `git_changed_files`)
- **Cognitive-Spectral Retrieval & Packing:** `src/retrieval/` (BM25+, inverted trigrams, `ColBERT` `MaxSim` PPMI local semantics, Conjunctive Heat Kernel Hypergraph Diffusion, 3-pass iterative `DeepResearch`, CELF multi-resolution submodular knapsack)
- **Self-Improvement & Structural Maintenance:** `src/evolve/` (online episode feedback, MDL sequential workflow induction, Dream consolidation, 7-check structural `lint` incl. Tarjan SCC cycles & complexity hotspots, compounding `file_back`, held-out Pareto non-regression gate & `MemEvolve` meta-tuner)
- **Ingestion:** `src/ingest/` (Markdown/YAML/`SKILL.md`/`AGENTS.md`/`[[wikilinks]]`, 8-language polyglot parser for Rust/TS/JS/Python/Go/Java/C#/C++ with `file:line`, `CodeCalls`/`CodeExtends` & complexity, CLI/HTTP/MCP/ENV boundary & SQL DDL extractor, multi-session transcript extractor, incremental content-hashed directory sync)
- **I/O & Harness Interfaces:** `src/io/` (deterministic JSON, lossless v2 snapshots with `SyncManifest` & `log.md`, deterministic Mermaid `flowchart`/`C4`/`sequenceDiagram`/`erDiagram` generator, C4 + bottom-up `compile-wiki`, zero-server static HTML site exporter, zero-dep local HTTP viewer `serve`, Karpathy Markdown export, zero-dep HTTP/1.1 adapter, MCP JSON-RPC 2.0 stdio server with 14 tools)
- **Benchmarks:** `src/bench/` & `src/bin/bench_suite.rs` (12-track comparative evaluation suite)

## Coding Guidelines
- Follow `onpkg_docs/rust.md` and `Cargo.toml` pedantic lint settings
- Keep the core engine zero-dependency (`std` only) and deterministic (`BTreeMap` / explicit tie-breakers)
- Never bypass the held-out Pareto non-regression gate or regress any of the 12 benchmark tracks
- Run `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` before committing
