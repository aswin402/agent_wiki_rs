# Task Tracker — `agent_wiki_rs`

## v0.0.1 (Completed)
- [x] Research 7 AI agent harnesses and 12+ memory/wiki/graph/self-improvement papers
- [x] Build bi-temporal attributed hypergraph & AGM + Subjective Logic engine
- [x] Build 5-stage retrieval (`BM25+`, `ColBERT` `MaxSim` PPMI, Conjunctive Heat Kernel, ACT-R, Expected-Utility Bandits, CELF Packer)
- [x] Build closed-loop self-improvement (online feedback, MDL workflow induction, Dream consolidation, Pareto gate, meta-tuner)
- [x] Build Markdown/`SKILL.md`/`AGENTS.md` incremental sync, transcript extractor, CLI, and MCP stdio server
- [x] Iterate `v1 → v6` across 8 comparative benchmark tracks up to 10,000 nodes
- [x] Verify `cargo fmt`, `cargo clippy -D warnings`, `cargo doc -D warnings`, and 19/19 tests

## Post-v0.0.1 Backlog
- [ ] Persist `SyncManifest` and episode log inside JSON snapshots
- [ ] Add optional TLS feature for remote HTTPS embedding/LLM endpoints
- [ ] Add filesystem watcher daemon (`agent-wiki watch`)
- [ ] Add live-LLM evaluation harness on LoCoMo / LongMemEval JSONL datasets
