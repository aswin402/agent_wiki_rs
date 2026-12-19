# Technical Implementation Summary — `agent_wiki_rs`

## Technology Stack
- **Language:** Rust (Edition 2024, `#![forbid(unsafe_code)]`)
- **External Dependencies:** None (pure `std` library for offline builds, microsecond latency, and zero supply-chain surface)
- **Interfaces:** Embeddable library (`agent_wiki_rs`), CLI (`agent-wiki`), MCP stdio JSON-RPC 2.0 server (`agent-wiki mcp`), benchmark binary (`agent-wiki-bench`)

## Module Layout
- `src/model/` — Typed IDs, `BiTemporal`, `Opinion` (Subjective Logic), `ActrTrace`, `BanditStats` (Page-Hinkley + contextual shrinkage), `Node`, `Hyperedge`
- `src/graph/` — `HypergraphStore`, AGM `retain_node` / `contract_node` / `active_conflicts`
- `src/retrieval/` — `tokenizer`, `LexicalIndex`, `LocalSemanticIndex` (`ColBERT` `MaxSim` PPMI), `HypergraphCache` + Conjunctive Heat Kernel Diffusion, `RetrievalEngine`, `pack_context` (CELF)
- `src/evolve/` — `record_episode_feedback`, `mine_workflows` (MDL), `run_dream_cycle`, `validate_and_promote_candidates` + `meta_tune_weights`
- `src/ingest/` — `parse_markdown_doc`, `ingest_transcript_text`, `sync_directory`
- `src/io/` — deterministic `JsonValue`, `save_snapshot`/`load_snapshot`, `export_markdown_wiki`, `HttpEmbedder`, `run_mcp_stdio`
- `src/bench/` — 3 harness baselines + 8 adversarial evaluation tracks
