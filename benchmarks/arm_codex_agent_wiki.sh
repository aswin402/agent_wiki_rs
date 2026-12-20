#!/usr/bin/env bash
# Treatment Arm B: OpenAI Codex CLI powered by AgentWiki pre-retrieved Graph+RAG / Pack context.
# Identical model, flags, read-only sandbox, and task prompt as Arm A; ONLY difference is
# sub-5ms pure-Rust `agent-wiki pack` context injection (as deployed by `agent-wiki install-hooks`).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE_DIR="${AGENT_WIKI_LIVE_AB_DIR:-/tmp/agent_wiki_live_ab}"
TELEMETRY_LOG="${LIVE_AB_TELEMETRY_LOG:-$LIVE_DIR/telemetry.jsonl}"
TASK_ID="${AGENT_WIKI_TASK_ID:-unknown}"
PROMPT="${AGENT_WIKI_TASK_PROMPT:-$(cat)}"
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

RAW_JSON="$(mktemp)"
trap 'rm -f "$RAW_JSON"' EXIT

T0="$(python3 -c 'import time; print(time.time())')"
WIKI_CTX="$(AGENT_WIKI_DB="$STORE" "$WIKI_BIN" pack "$PROMPT" "$BUDGET" 2>/dev/null || true)"

AUG_PROMPT="$(cat <<EOF
Pre-retrieved AgentWiki grounded knowledge packet (sub-5ms pure-Rust hypergraph retrieval):

$WIKI_CTX

---
Instructions: Use the grounded context above first. If it already contains the exact facts/dates needed to answer accurately, respond directly and concisely without running redundant shell commands. If exact source lines/constants are needed, jump directly to the cited file:line path using a single targeted read-only command.

Task:
$PROMPT
EOF
)"

codex exec \
  --ephemeral \
  --ignore-user-config \
  --sandbox read-only \
  --skip-git-repo-check \
  --json \
  -C "$WORKDIR" \
  "$AUG_PROMPT" >"$RAW_JSON" 2>/dev/null || true

python3 - "$RAW_JSON" "$TELEMETRY_LOG" "B" "$TASK_ID" "$T0" <<'PY'
import json, sys, time

raw_path, log_path, arm, task_id, t0 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
elapsed_ms = (time.time() - t0) * 1000.0

last_msg = ""
in_tok = 0
cached_tok = 0
out_tok = 0
tool_calls = 0

with open(raw_path, encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("type")
        if t == "item.completed":
            item = ev.get("item") or {}
            itype = item.get("type")
            if itype == "agent_message" and item.get("text"):
                last_msg = item["text"]
            elif itype in ("command_execution", "mcp_tool_call"):
                tool_calls += 1
        elif t == "turn.completed":
            u = ev.get("usage") or {}
            in_tok += int(u.get("input_tokens") or 0)
            cached_tok += int(u.get("cached_input_tokens") or 0)
            out_tok += int(u.get("output_tokens") or 0)

total_tok = in_tok + out_tok
uncached_tok = max(0, in_tok - cached_tok)

rec = {
    "arm": arm,
    "task_id": task_id,
    "input_tokens": in_tok,
    "cached_input_tokens": cached_tok,
    "uncached_input_tokens": uncached_tok,
    "output_tokens": out_tok,
    "total_tokens": total_tok,
    "tool_calls": tool_calls,
    "latency_ms": round(elapsed_ms, 1),
}
with open(log_path, "a", encoding="utf-8") as lf:
    lf.write(json.dumps(rec) + "\n")

sys.stderr.write(f"TOKENS:{total_tok}\n")
sys.stdout.write(last_msg.strip() + "\n")
PY
