#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/agent_wiki_ext_datasets}"
mkdir -p "$OUT_DIR"

echo "==> Fetching official LoCoMo (locomo10.json)..."
curl -fsSL "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json" \
  -o "$OUT_DIR/locomo10.json"

echo "==> Fetching official LongMemEval cleaned oracle split (500 real multi-session QA)..."
curl -fsSL "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json" \
  -o "$OUT_DIR/longmemeval_oracle.json"

echo "==> Fetching official SWE-bench Lite test slice (50 real GitHub issues + gold patches)..."
curl -fsSL "https://datasets-server.huggingface.co/rows?dataset=princeton-nlp/SWE-bench_Lite&config=default&split=test&offset=0&length=50" \
  -o "$OUT_DIR/swebench_lite_rows.json"

ls -lh "$OUT_DIR"
