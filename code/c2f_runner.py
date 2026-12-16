"""C2 follow-up (C2F) runner, draft 2026-12-11. Not frozen. NOT AUTHORIZED FOR LIVE USE until Eric approves spend.

    python3 c2f_runner.py --mock --logdir /some/tmp --budget 1.00     offline, never calls the API
    python3 c2f_runner.py --live --budget 1.00                        requires Eric's spending authorization

Uses C2's verified run loop (c2exec.run: budget check before every attempt with worst-case charging,
attempt record before send, exact model match, locking, overlap refusal, raw-body retention), C2's
parser (c2parse.parse), and C2's offline transport (c2runner.MockTransport). Unsharded, in the recorded
random order of design/c2f_execution_order.json, under a $1.00 ceiling.
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path

import c2exec
import c2parse
import c2runner
import smrunner

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "design" / "c2f_manifest.jsonl"
ORDER = ROOT / "design" / "c2f_execution_order.json"
CEILING = 1.00
STAGE = "c2f"
c2exec.SOURCES = c2exec.SOURCES + ["c2f_runner.py", "c2f_design.py", "c2f_stimuli.py"]   # provenance hashes


def entries() -> list[dict]:
    es = [json.loads(l) for l in MANIFEST.read_text().splitlines()]
    pos = {i: n for n, i in enumerate(json.loads(ORDER.read_text())["order"])}
    if set(pos) != {e["id"] for e in es}:
        raise SystemExit("execution order does not match the manifest")
    return sorted(es, key=lambda e: pos[e["id"]])


def execute(transport, budget: float, log: Path, limit=None, **kw) -> float:
    if budget > CEILING + 1e-9:
        raise SystemExit(f"budget ${budget:.2f} exceeds the C2F ceiling ${CEILING:.2f}")
    es = entries()[:limit] if limit else entries()
    return c2exec.run(es, transport, log, budget, c2parse.parse, STAGE, smrunner.file_sha256(MANIFEST), **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--logdir", type=str, default=None)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.live == a.mock:
        raise SystemExit("Pass exactly one of --live or --mock.")
    if a.mock:
        if not a.logdir:
            raise SystemExit("--mock requires --logdir (never the live log directory).")
        spent = execute(c2runner.MockTransport(), a.budget, Path(a.logdir) / STAGE / "responses.jsonl", a.limit,
                        sleep=lambda s: None)
        print(f"mock done. nominal ${spent:.4f}")
        return
    log = Path.home() / ".local" / "m2m-status-momentum" / STAGE / "responses.jsonl"
    copy = ROOT / "data" / STAGE / "responses.jsonl"
    try:
        spent = execute(c2exec.OpenAITransport(), a.budget, log, a.limit)
        print(f"done. spent at most ${spent:.4f}")
    finally:
        if log.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, copy)


if __name__ == "__main__":
    main()
