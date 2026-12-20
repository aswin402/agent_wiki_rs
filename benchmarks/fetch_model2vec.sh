#!/usr/bin/env bash
# Fetch ultra-tiny pretrained Model2Vec static embedding weights from HuggingFace
# into /tmp (never committed to git) for native pure-std 4-bit Rust inference & benchmarking.
set -euo pipefail

OUT_DIR="${1:-/tmp/agent_wiki_models}"
MODEL="${2:-potion-base-8M}"
mkdir -p "$OUT_DIR/$MODEL"

BASE_URL="https://huggingface.co/minishlab/$MODEL/resolve/main"
echo "==> Fetching minishlab/$MODEL (tokenizer.json, config.json, model.safetensors)..."
curl -fsSL "$BASE_URL/tokenizer.json" -o "$OUT_DIR/$MODEL/tokenizer.json"
curl -fsSL "$BASE_URL/config.json" -o "$OUT_DIR/$MODEL/config.json"
curl -fsSL "$BASE_URL/model.safetensors" -o "$OUT_DIR/$MODEL/model.safetensors"

ls -lh "$OUT_DIR/$MODEL"
