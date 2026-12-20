#!/usr/bin/env python3
"""Prepare clean workspaces and synced AgentWiki stores for the 12-task live A/B showdown.

Reads official unmodified LoCoMo and LongMemEval JSON files from DATA_DIR (default:
/tmp/agent_wiki_ext_datasets), writes raw multi-session Markdown transcripts into
OUT_DIR/memory_workspace, and syncs AgentWiki stores using the pure-Rust `agent-wiki` CLI.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


def write_locomo_conv(conv_obj: dict, md_path: Path, tr_path: Path) -> None:
    conv = conv_obj["conversation"]
    sess_nums = sorted(
        int(k.split("_")[1])
        for k in conv
        if k.startswith("session_") and k.split("_")[1].isdigit()
    )
    md_lines = [f"# Multi-Session Conversation Transcript ({md_path.stem})\n"]
    tr_lines = []
    ts = 100
    for s_num in sess_nums:
        date = conv.get(f"session_{s_num}_date_time", "")
        turns = conv.get(f"session_{s_num}", [])
        if not isinstance(turns, list):
            continue
        ts += 100
        md_lines.append(f"\n## Session {s_num} ({date})\n")
        for idx, t in enumerate(turns):
            speaker = str(t.get("speaker", "user")).strip()
            text = str(t.get("text", "")).strip().replace("\n", " ")
            dia_id = str(t.get("dia_id", "")).strip()
            if not text:
                continue
            md_lines.append(f"- [{dia_id}] **{speaker}**: {text}")
            prefix = f"[{date}] " if date else ""
            tr_lines.append(f"[t={ts + idx}] [{speaker}] {prefix}{text}")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tr_path.write_text("\n".join(tr_lines) + "\n", encoding="utf-8")


def write_lme_record(
    all_records: list, rec_idx: int, md_path: Path, tr_path: Path
) -> None:
    # Build deterministic 15-session haystack: oracle sessions + 12 real distractor sessions.
    all_sessions = []
    rec_ranges = []
    for i, rec in enumerate(all_records):
        start = len(all_sessions)
        dates = rec.get("haystack_dates", [])
        for si, sess in enumerate(rec.get("haystack_sessions", [])):
            if not isinstance(sess, list) or not sess:
                continue
            date = dates[si] if si < len(dates) else ""
            all_sessions.append((i, date, sess))
        rec_ranges.append((start, len(all_sessions)))

    s_start, s_end = rec_ranges[rec_idx]
    picked = list(range(s_start, s_end))
    cursor = (rec_idx * 37 + 19) % len(all_sessions)
    added = 0
    while added < 12:
        if all_sessions[cursor][0] != rec_idx:
            picked.append(cursor)
            added += 1
        cursor = (cursor + 29) % len(all_sessions)

    md_lines = [f"# Multi-Session Chat Log ({md_path.stem})\n"]
    tr_lines = []
    ts = 100
    for local_s, s_idx in enumerate(picked, start=1):
        _, date, sess = all_sessions[s_idx]
        ts += 100
        md_lines.append(f"\n## Session {local_s} ({date})\n")
        for idx, msg in enumerate(sess):
            role = str(msg.get("role", "user")).strip()
            content = str(msg.get("content", "")).strip().replace("\n", " ")
            if not content:
                continue
            md_lines.append(f"- **{role}**: {content}")
            prefix = f"[{date}] " if date else ""
            tr_lines.append(f"[t={ts + idx}] [{role}] {prefix}{content}")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tr_path.write_text("\n".join(tr_lines) + "\n", encoding="utf-8")


def run_wiki(bin_path: Path, db_path: Path, args: list[str], cwd: Path) -> None:
    env = os.environ.copy()
    env["AGENT_WIKI_DB"] = str(db_path)
    if db_path.exists():
        db_path.unlink()
    subprocess.run(
        [str(bin_path), *args],
        cwd=str(cwd),
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/agent_wiki_ext_datasets")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/agent_wiki_live_ab")
    bin_path = repo_root / "target" / "release" / "agent-wiki"
    if not bin_path.exists():
        sys.exit(f"Missing release binary {bin_path}; run `cargo build --release --bin agent-wiki`")

    mem_ws = out_dir / "memory_workspace"
    tr_dir = out_dir / "transcripts"
    db_dir = out_dir / "stores"
    for d in (mem_ws, tr_dir, db_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Sync live repository into AgentWiki store.
    print("[1/3] Syncing live repository into AgentWiki store...")
    run_wiki(bin_path, db_dir / "repo.json", ["sync", "."], repo_root)

    # 2. Export & ingest 3 official LoCoMo conversations.
    print("[2/3] Exporting & ingesting 3 official LoCoMo conversations...")
    loco = json.loads((data_dir / "locomo10.json").read_text(encoding="utf-8"))
    for ci in (0, 1, 2):
        name = f"locomo_conv{ci}"
        md_p = mem_ws / f"{name}.md"
        tr_p = tr_dir / f"{name}.txt"
        write_locomo_conv(loco[ci], md_p, tr_p)
        run_wiki(bin_path, db_dir / f"{name}.json", ["ingest-transcript", str(tr_p)], repo_root)

    # 3. Export & ingest 3 official LongMemEval 15-session haystacks.
    print("[3/3] Exporting & ingesting 3 official LongMemEval multi-session haystacks...")
    lme = json.loads((data_dir / "longmemeval_oracle.json").read_text(encoding="utf-8"))
    lme_targets = [
        ("lme_temporal", "gpt4_2655b836"),
        ("lme_knowledge_update", "6a1eabeb"),
        ("lme_assistant", "c4f10528"),
    ]
    qid_to_idx = {r["question_id"]: i for i, r in enumerate(lme)}
    for name, qid in lme_targets:
        idx = qid_to_idx[qid]
        md_p = mem_ws / f"{name}.md"
        tr_p = tr_dir / f"{name}.txt"
        write_lme_record(lme, idx, md_p, tr_p)
        run_wiki(bin_path, db_dir / f"{name}.json", ["ingest-transcript", str(tr_p)], repo_root)

    print(f"Prepared live A/B workspaces & stores under {out_dir}")


if __name__ == "__main__":
    main()
