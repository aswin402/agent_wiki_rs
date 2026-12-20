#!/usr/bin/env bash
# Treatment Arm B (Claude Code CLI): Claude Code powered by AgentWiki pre-retrieved context injection.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE_DIR="${AGENT_WIKI_LIVE_AB_DIR:-/tmp/agent_wiki_live_ab}"
TASK_ID="${AGENT_WIKI_TASK_ID:-unknown}"
PROMPT="${AGENT_WIKI_TASK_PROMPT:-$(cat)}"
MODEL="${CLAUDE_AB_MODEL:-haiku}"
WIKI_BIN="$REPO_ROOT/target/release/agent-wiki"

if [[ "$TASK_ID" == mem-* ]]; then
  WORKDIR="$LIVE_DIR/memory_workspace"
  case "$TASK_ID" in
    mem-locomo-01) STORE="$LIVE_DIR/stores/locomo_conv0.json" ;;
    mem-locomo-02) STORE="$LIVE_DIR/stores/locomo_conv1.json" ;;
    mem-locomo-03) STORE="$LIVE_DIR/stores/locomo_conv2.json" ;;
    mem-lme-04)    STORE="$LIVE_DIR/stores/lme_temporal.json" ;;
    mem-lme-05)    STORE="$LIVE_DIR/stores/lme_knowledge_update.json" ;;
    mem-lme-06)    STORE="$LIVE_DIR/stores/lme_assistant.json" ;;
    *)             STORE="$LIVE_DIR/stores/repo.json" ;;
  esac
  BUDGET=700
else
  WORKDIR="$REPO_ROOT"
  STORE="$LIVE_DIR/stores/repo.json"
  BUDGET=850
fi

WIKI_CTX="$(AGENT_WIKI_DB="$STORE" "$WIKI_BIN" pack "$PROMPT" "$BUDGET" 2>/dev/null || true)"
AUG_PROMPT="$(cat <<EOF
Pre-retrieved AgentWiki grounded knowledge packet:

$WIKI_CTX

---
Instructions: Use the grounded context above first. Answer directly if all requested facts are present; otherwise verify using read-only tools.

Task:
$PROMPT
EOF
)"

RAW_JSON="$(mktemp)"
trap 'rm -f "$RAW_JSON"' EXIT

(cd "$WORKDIR" && claude -p "$AUG_PROMPT" --model "$MODEL" --output-format json --no-session-persistence --allowedTools "Read,Grep,Glob") >"$RAW_JSON" 2>/dev/null || true

python3 - "$RAW_JSON" <<'PY'
import json, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read() or "{}")
u = data.get("usage") or {}
tok = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("output_tokens") or 0)
sys.stderr.write(f"TOKENS:{tok}\n")
sys.stdout.write(str(data.get("result") or "").strip() + "\n")
PY
