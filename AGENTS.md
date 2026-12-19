# agent_wiki_rs — Agent Instructions

## Project
- **Name:** `agent_wiki_rs` (`v0.0.2`)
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
- **Domain Model:** `src/model/` (IDs, bi-temporal intervals, Subjective Logic opinions, ACT-R traces, discounted Page-Hinkley bandits, nodes, n-ary hyperedges)
- **Hypergraph & Belief Revision:** `src/graph/` (`HypergraphStore`, AGM `retain_node`, `contract_node`, `active_conflicts`)
- **Cognitive-Spectral Retrieval & Packing:** `src/retrieval/` (BM25+, inverted trigrams, `ColBERT` `MaxSim` PPMI local semantics, Conjunctive Heat Kernel Hypergraph Diffusion, 3-pass iterative `DeepResearch`, CELF multi-resolution submodular knapsack)
- **Self-Improvement & Structural Maintenance:** `src/evolve/` (online episode feedback, MDL sequential workflow induction, Dream consolidation, 5-check structural `lint`, compounding `file_back`, held-out Pareto non-regression gate & `MemEvolve` meta-tuner)
- **Ingestion:** `src/ingest/` (Markdown/YAML/`SKILL.md`/`AGENTS.md`/`[[wikilinks]]`, polyglot source-code parser for Rust/TS/JS/Python/Go with `file:line` citations, multi-session transcript extractor, incremental content-hashed directory sync)
- **I/O & Harness Interfaces:** `src/io/` (deterministic JSON, lossless v2 snapshots with `SyncManifest` & `log.md`, deterministic Mermaid generator, `compile-wiki` Concise/Comprehensive builder, zero-dep local HTTP web viewer `serve`, Karpathy Markdown export, zero-dep HTTP/1.1 adapter, MCP JSON-RPC 2.0 stdio server with 12 tools)
- **Benchmarks:** `src/bench/` & `src/bin/bench_suite.rs` (10-track comparative evaluation suite)

## Coding Guidelines
- Follow `onpkg_docs/rust.md` and `Cargo.toml` pedantic lint settings
- Keep the core engine zero-dependency (`std` only) and deterministic (`BTreeMap` / explicit tie-breakers)
- Never bypass the held-out Pareto non-regression gate or regress any of the 10 benchmark tracks
- Run `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` before committing
