#!/usr/bin/env bash
# Baseline Arm A (Claude Code CLI): Vanilla Claude Code with standard Read/Grep/Glob tools, NO agent-wiki.
# Usage with agent-wiki live-ab (requires an authenticated `claude` CLI session):
#   agent-wiki live-ab benchmarks/live_ab_codex_tasks.json \
#     --cmd-a "bash benchmarks/arm_claude_vanilla.sh" \
#     --cmd-b "bash benchmarks/arm_claude_agent_wiki.sh" --json
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE_DIR="${AGENT_WIKI_LIVE_AB_DIR:-/tmp/agent_wiki_live_ab}"
TASK_ID="${AGENT_WIKI_TASK_ID:-unknown}"
PROMPT="${AGENT_WIKI_TASK_PROMPT:-$(cat)}"
MODEL="${CLAUDE_AB_MODEL:-haiku}"

if [[ "$TASK_ID" == mem-* ]]; then
  WORKDIR="$LIVE_DIR/memory_workspace"
else
  WORKDIR="$REPO_ROOT"
fi

RAW_JSON="$(mktemp)"
trap 'rm -f "$RAW_JSON"' EXIT

(cd "$WORKDIR" && claude -p "$PROMPT" --model "$MODEL" --output-format json --no-session-persistence --allowedTools "Read,Grep,Glob") >"$RAW_JSON" 2>/dev/null || true

python3 - "$RAW_JSON" <<'PY'
import json, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read() or "{}")
u = data.get("usage") or {}
tok = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("output_tokens") or 0)
sys.stderr.write(f"TOKENS:{tok}\n")
sys.stdout.write(str(data.get("result") or "").strip() + "\n")
PY
