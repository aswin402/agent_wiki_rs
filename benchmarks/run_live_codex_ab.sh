#!/usr/bin/env bash
# End-to-end reproducible 12-task live OpenAI Codex CLI paired A/B showdown.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:-/tmp/agent_wiki_ext_datasets}"
LIVE_DIR="${2:-/tmp/agent_wiki_live_ab}"
export AGENT_WIKI_LIVE_AB_DIR="$LIVE_DIR"
export LIVE_AB_TELEMETRY_LOG="$LIVE_DIR/telemetry.jsonl"

rm -f "$LIVE_AB_TELEMETRY_LOG"
python3 "$REPO_ROOT/benchmarks/prepare_live_ab_env.py" "$DATA_DIR" "$LIVE_DIR"

echo "Running 12-task live paired Codex CLI A/B showdown via agent-wiki live-ab..."
"$REPO_ROOT/target/release/agent-wiki" live-ab \
  "$REPO_ROOT/benchmarks/live_ab_codex_tasks.json" \
  --cmd-a "bash $REPO_ROOT/benchmarks/arm_codex_vanilla.sh" \
  --cmd-b "bash $REPO_ROOT/benchmarks/arm_codex_agent_wiki.sh" \
  --json >"$LIVE_DIR/live_ab_report.json"

python3 - "$LIVE_DIR/live_ab_report.json" "$LIVE_AB_TELEMETRY_LOG" <<'PY'
import json, sys

rep = json.loads(open(sys.argv[1], encoding="utf-8").read())
tele = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
by_arm_task = {(r["arm"], r["task_id"]): r for r in tele}

print("\n=== LIVE CODEX CLI PAIRED A/B SUMMARY ===")
print(json.dumps({
    "pass_rate_a": rep.get("pass_rate_a"),
    "pass_rate_b": rep.get("pass_rate_b"),
    "mean_score_a": rep.get("mean_score_a"),
    "mean_score_b": rep.get("mean_score_b"),
    "total_tokens_a": rep.get("total_tokens_a"),
    "total_tokens_b": rep.get("total_tokens_b"),
    "tokens_saved_pct": rep.get("tokens_saved_pct"),
    "mean_latency_a_ms": rep.get("mean_latency_a_ms"),
    "mean_latency_b_ms": rep.get("mean_latency_b_ms"),
    "mcnemar_two_sided_p": rep.get("mcnemar_two_sided_p"),
    "bootstrap_ci_low": rep.get("bootstrap_ci_low"),
    "bootstrap_ci_high": rep.get("bootstrap_ci_high"),
    "gate_passed": rep.get("gate_passed"),
}, indent=2))

sum_a = {"in": 0, "uncached": 0, "out": 0, "tools": 0, "lat": 0.0}
sum_b = {"in": 0, "uncached": 0, "out": 0, "tools": 0, "lat": 0.0}
print("\n| Task | A Pass | B Pass | A Tok | B Tok | A Uncached | B Uncached | A Tools | B Tools | A ms | B ms |")
print("|------|--------|--------|-------|-------|------------|------------|---------|---------|------|------|")
for t in rep.get("tasks", []):
    tid = t["task_id"]
    ta = by_arm_task.get(("A", tid), {})
    tb = by_arm_task.get(("B", tid), {})
    for s, row in ((sum_a, ta), (sum_b, tb)):
        s["in"] += row.get("total_tokens", 0)
        s["uncached"] += row.get("uncached_input_tokens", 0) + row.get("output_tokens", 0)
        s["out"] += row.get("output_tokens", 0)
        s["tools"] += row.get("tool_calls", 0)
        s["lat"] += row.get("latency_ms", 0.0)
    pa = t.get("pass_a", False)
    pb = t.get("pass_b", False)
    print(
        f"| {tid} | {'PASS' if pa else 'FAIL'} | {'PASS' if pb else 'FAIL'} | "
        f"{ta.get('total_tokens', 0)} | {tb.get('total_tokens', 0)} | "
        f"{ta.get('uncached_input_tokens', 0) + ta.get('output_tokens', 0)} | {tb.get('uncached_input_tokens', 0) + tb.get('output_tokens', 0)} | "
        f"{ta.get('tool_calls', 0)} | {tb.get('tool_calls', 0)} | "
        f"{int(ta.get('latency_ms', 0))} | {int(tb.get('latency_ms', 0))} |"
    )

print("\nTOTALS:")
print(f"  Arm A: total_tok={sum_a['in']}, uncached+out={sum_a['uncached']}, tool_calls={sum_a['tools']}, total_s={sum_a['lat']/1000:.1f}s")
print(f"  Arm B: total_tok={sum_b['in']}, uncached+out={sum_b['uncached']}, tool_calls={sum_b['tools']}, total_s={sum_b['lat']/1000:.1f}s")
if sum_a["in"] > 0:
    print(f"  Total Tokens Saved: {(1.0 - sum_b['in']/sum_a['in'])*100:.1f}%")
if sum_a["uncached"] > 0:
    print(f"  Uncached+Output Tokens Saved: {(1.0 - sum_b['uncached']/sum_a['uncached'])*100:.1f}%")
if sum_a["tools"] > 0:
    print(f"  Shell Tool Calls Reduced: {sum_a['tools']} -> {sum_b['tools']} ({(1.0 - sum_b['tools']/sum_a['tools'])*100:.1f}%)")
if sum_a["lat"] > 0:
    print(f"  Wall-Clock Speedup: {sum_a['lat']/max(sum_b['lat'], 1.0):.2f}x ({(1.0 - sum_b['lat']/sum_a['lat'])*100:.1f}% faster)")
PY
