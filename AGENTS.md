# agent_wiki_rs — Agent Instructions

## Project
- **Name:** `agent_wiki_rs` (`v0.0.9`)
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
- **Library Facade:** `src/lib.rs` (`AgentWiki` incl. `CcrCache`)
- **Domain Model:** `src/model/` (IDs, bi-temporal intervals, Subjective Logic opinions, ACT-R traces, discounted Page-Hinkley bandits, nodes with `source_loc`, `complexity`, `project_scope`, `OKF` `resource_uri`, `okf_type`, lossless `extra_frontmatter`, `MemCube` RBAC `AccessPolicy` & `expires_at` TTL, `Letta` pinned Core Memory & Shared Multi-Agent CAS Blocks `blocks`, `Cognee` domain `OntologySchema` `ontology`, 19 typed n-ary hyperedges including `CodeCalls`, `CodeExtends`, `SchemaReferences`, `Demonstrates`, `DocDriftsFrom`)
- **Hypergraph, Belief Revision & Topology:** `src/graph/` (`HypergraphStore` incl. Core Memory Blocks, Ontology, `sweep_expired` TTL lifecycle, atomic instincts & persistent Rejected-Edit Tabu Buffer, AGM `retain_node`, `contract_node`, `active_conflicts`, Tarjan SCC + Kahn topological layering + C3.1 static design patterns `analyze_topology`, reverse-dependency blast-radius `analyze_impact` & `git_changed_files`)
- **Cognitive-Spectral Retrieval, VFS, Auto-Router, Compression & Packing:** `src/retrieval/` (BM25+, inverted trigrams, zero-LLM strict word-boundary ontological `is_a` expansion, `ColBERT` `MaxSim` PPMI local semantics, project-scope + RBAC ACL + TTL isolation, Conjunctive Heat Kernel Hypergraph Diffusion, 3-pass iterative `DeepResearch`, `OpenViking` `wiki://` VFS & revision-cached `VfsIndex` Priority-Queue Directory Recursive Retrieval with bottom-up hashed IDF signatures & auditable `RetrievalTrajectory` `vfs`, `Cognee` 6-intent Auto-Router with `PascalCase` impact target extraction `auto_router`, `Headroom` `SmartCrusher` + reversible `CCR` store `compressor`, CELF multi-resolution submodular knapsack with tight-budget graceful Core Block packing & `CacheAligner` `<!-- CACHE_BREAKPOINT -->` KV-prefix stability)
- **Self-Improvement, Instincts, SkillOpt, Scheduler, Drift, Live A/B & Security:** `src/evolve/` (online episode feedback, `MemScheduler` recency-discounted 2nd-order interpolated Markov next-turn predictive prefetch `scheduler`, project-scoped atomic instincts with decay & >=2-project global promotion, `SkillOpt` bounded text-space skill optimizer with `lr` clipping & tabu buffer, Exact `McNemar` + deterministic Bootstrap 95% CI paired A/B `stats`, live subprocess CLI A/B runner & `LoCoMo`/`LongMemEval`/`SWE-bench` adapters `live_ab`, Three-Stream Doc-vs-Code `drift` detector, `AgentShield` prompt-injection/secret scanner, declarative `eval_harness`, MDL sequential workflow induction, Dream consolidation, 11-check structural `lint` incl. `DOX` contracts & Ontology Check #11, compounding `file_back`, held-out Pareto gate & `MemEvolve` meta-tuner)
- **Ingestion:** `src/ingest/` (Markdown/YAML/`SKILL.md`/`AGENTS.md`/`OKF` v0.3/`[[wikilinks]]`, 8-language polyglot parser for Rust/TS/JS/Python/Go/Java/C#/C++ with `file:line`, `CodeCalls`/`CodeExtends` & complexity, C3.2 test-driven usage examples, pure-`std` `OpenAPI`/Swagger JSON+YAML, Jupyter `.ipynb` & `llms.txt` parsers, CLI/HTTP/MCP/ENV boundary & SQL DDL extractor, DevOps/CI/Docker/Makefile artifact parser, multi-session transcript extractor, incremental content-hashed directory sync)
- **I/O & Harness Interfaces:** `src/io/` (deterministic JSON, crash-safe atomic v6 snapshots + checksummed append-only WAL incl. `UpsertBlock`/`SetOntology` & compaction `wal`, governed idempotent/v2-superseding portable `.memcube.json` export/inspect/mount `memcube`, pure-`std` real-time polling filesystem watcher `watch`, `DOX` hierarchical `AGENTS.md` compiler/resolver/compliance gate `dox`, Google Cloud `OKF` v0.3 bundle exporter/validator/importer `okf`, non-destructive `staging` / `adopt` / `rollback` & multi-harness JSONL session harvester, universal multi-harness `skill_packager` with Master Router Skill & `llms.txt`, harness lifecycle `hooks` & `install-hooks`, deterministic Mermaid `flowchart`/`C4`/`sequenceDiagram`/`erDiagram` generator, incremental C4 + bottom-up `compile-wiki` incl. `8_DRIFT_REPORT.md` & `9_HOW_TO_GUIDES.md`, zero-server static HTML site exporter, zero-dep local HTTP viewer `serve` incl. `/api/blocks`, `/api/ontology`, `/api/vfs`, `/api/wal`, `/api/drift`, `/api/patterns`, `/api/dox` & `/api/okf`, Karpathy Markdown export, zero-dep HTTP/1.1 adapter, 30-tool MCP JSON-RPC 2.0 stdio server with WAL durability, file side-channel spillover & `CCR`)
- **Benchmarks:** `src/bench/` & `src/bin/bench_suite.rs` (23-track comparative evaluation suite)

## Coding Guidelines
- Follow `onpkg_docs/rust.md` and `Cargo.toml` pedantic lint settings
- Keep the core engine zero-dependency (`std` only) and deterministic (`BTreeMap` / explicit tie-breakers)
- Never bypass the held-out Pareto / McNemar non-regression gate or regress any of the 23 benchmark tracks
- Run `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` before committing
