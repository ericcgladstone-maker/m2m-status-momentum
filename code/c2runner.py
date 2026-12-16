"""C2 runner entry point (r4, 2026-12-11). Not frozen.

    python3 c2runner.py --stage c2_smoke --live --budget 0.25
    python3 c2runner.py --stage c2 --live --budget 1.50 --shard 0/8      (one of the 8 shards)

The run loop is c2exec.run (see that module for the budget, accounting, model-identity,
locking, and provenance rules). C1's smrunner.run is no longer used for C2.

The main study runs only as the 8 shards of the recorded random execution order
(design/c2_execution_order.json): shard i takes positions i, i+8, i+16, ... Each shard has
its own log and budget, and the per-shard ceiling is the stage ceiling divided by 8, so the
eight shards together cannot exceed $12. The smoke test runs unsharded in manifest order under
a $0.25 ceiling. --mock runs offline and never calls the API.
"""
from __future__ import annotations
import argparse
import json
import re
import shutil
from pathlib import Path

import c2exec
import c2parse
import smrunner

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = {"c2": ROOT / "design" / "c2_manifest.jsonl", "c2_smoke": ROOT / "design" / "c2_smoke_manifest.jsonl"}
ORDER = ROOT / "design" / "c2_execution_order.json"
N_SHARDS = {"c2": 8, "c2_smoke": 1}
CEILING = {"c2": 12.00, "c2_smoke": 0.25}


class MockAgent:
    """Offline stand-in that writes well-formed answers, or a malformed one when bad(body_hash) is true."""

    def __init__(self, bad=lambda h: False):
        self.bad = bad

    def respond(self, txt: str, h: str) -> str:
        if self.bad(h):
            return "I cannot decide."
        labels = re.findall(r"^([A-Z]{2}) \|", txt, re.M)
        if "FORECAST=" in txt:
            return "Brief reasoning.\nFORECAST=" + ",".join(f"{l}:{70 + 5 * i}" for i, l in enumerate(labels))
        if "CHOICE=<A, B, C, or D>" in txt:
            return "CHOICE=A"
        if "CHOICE=<YES or NO>" in txt:
            return "CHOICE=NO"
        if "CHOICE=<HIGHER" in txt:
            return "CHOICE=SAME"
        if "FINAL=" in txt:
            return "FINAL=70"
        return f"Brief reasoning.\nCHOICE={labels[int(h[0], 16) % len(labels)]}"


class MockTransport:
    """Offline transport returning provider-shaped bodies. script(n, body) may return a
    behavior name for call n: 'ok', 'timeout', 'http500', 'http429', 'http401',
    'bad_body', 'no_usage', 'wrong_model', or 'interrupt' (raises KeyboardInterrupt
    after the attempt record is written, as a killed process would)."""

    def __init__(self, agent=None, script=lambda n, body: "ok", model=c2exec.PINNED):
        self.agent, self.script, self.model, self.calls = agent or MockAgent(), script, model, []

    def send(self, body: bytes) -> dict:
        n = len(self.calls)
        self.calls.append(body)
        how = self.script(n, body)
        if how == "timeout":
            raise c2exec.TransportError("TimeoutError: timed out")
        if how.startswith("http"):
            raise c2exec.TransportError(f"HTTP {how[4:]}", int(how[4:]))
        if how == "interrupt":
            raise KeyboardInterrupt
        payload = json.loads(body)
        h = c2exec.hashlib.sha256(body).hexdigest()
        txt = self.agent.respond(payload["messages"][1]["content"], h)
        d = {"id": f"mock-{n}", "model": "gpt-4.1-mini-2025-04-14-x" if how == "wrong_model" else self.model,
             "system_fingerprint": "fp_mock", "choices": [{"message": {"content": txt}, "finish_reason": "stop"}]}
        if how != "no_usage":
            d["usage"] = {"prompt_tokens": len(body) // 4, "completion_tokens": len(txt) // 4 + 400}
        raw = json.dumps(d)
        if how == "bad_body":
            raw = raw[: len(raw) // 2]
        return c2exec.decode(raw)


def entries_for(stage: str, shard: str | None) -> list[dict]:
    entries = [json.loads(l) for l in MANIFESTS[stage].read_text().splitlines()]
    n_req = N_SHARDS[stage]
    if stage == "c2":
        pos = {i: n for n, i in enumerate(json.loads(ORDER.read_text())["order"])}
        entries.sort(key=lambda e: pos[e["id"]])
    if n_req == 1:
        if shard:
            raise SystemExit(f"{stage} runs unsharded.")
        return entries
    if not shard:
        raise SystemExit(f"{stage} runs only as --shard i/{n_req}.")
    i, n = map(int, shard.split("/"))
    if n != n_req or not 0 <= i < n:
        raise SystemExit(f"{stage} shards are i/{n_req} with 0 <= i < {n_req}.")
    return entries[i::n]


def log_paths(stage: str, shard: str | None, base: Path | None = None):
    base = base or Path.home() / ".local" / "m2m-status-momentum"
    name = "responses.jsonl"
    if shard:
        i, n = map(int, shard.split("/"))
        name = f"responses_shard{i}of{n}.jsonl"
    return base / stage / name, ROOT / "data" / stage / name


def execute(stage, transport, budget, shard=None, log=None, limit=None, **kw):
    cap = CEILING[stage] / N_SHARDS[stage]
    if budget > cap + 1e-9:
        raise SystemExit(f"budget ${budget:.2f} exceeds the {stage} per-log ceiling ${cap:.2f}")
    entries = entries_for(stage, shard)
    if limit:
        entries = entries[:limit]
    digest = smrunner.file_sha256(MANIFESTS[stage])
    return c2exec.run(entries, transport, log, budget, c2parse.parse, stage, digest, shard=shard, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=sorted(MANIFESTS), required=True)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--mock", action="store_true", help="offline run; requires --logdir")
    ap.add_argument("--logdir", type=str, default=None)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--shard", type=str, default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.live == a.mock:
        raise SystemExit("Pass exactly one of --live or --mock.")
    if a.mock:
        if not a.logdir:
            raise SystemExit("--mock requires --logdir (never the live log directory).")
        log, _ = log_paths(a.stage, a.shard, Path(a.logdir))
        spent = execute(a.stage, MockTransport(), a.budget, a.shard, log, a.limit, sleep=lambda s: None)
        print(f"mock done. nominal ${spent:.4f}")
        return
    log, copy = log_paths(a.stage, a.shard)
    try:
        spent = execute(a.stage, c2exec.OpenAITransport(), a.budget, a.shard, log, a.limit)
        print(f"done. spent at most ${spent:.4f}")
    finally:
        if log.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, copy)


if __name__ == "__main__":
    main()
