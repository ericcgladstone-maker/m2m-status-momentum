"""C2X run loop and entry point (2026-12-12). Not frozen. Adapted from c2exec.run (C2's verified loop);
c2exec.py itself is unchanged.

    python3 c2x_exec.py --config sonnet55_off --stage pilot --mock --logdir /tmp/x --budget 0.50
    python3 c2x_exec.py --config sonnet55_off --stage pilot --live --budget 0.50
    python3 c2x_exec.py --config sonnet55_off --stage main  --live --budget 4.00

Rules carried over from c2exec: worst-case budget check before every outbound attempt (retries
included); attempt record flushed before each send; unknown or possibly billed outcomes charged at
worst case; exclusive lock per log; prior records must match study, manifest digest, ID, and payload
hash; full raw provider body kept; one re-ask after a parse failure; stop after 5 consecutive
transport failures. Changed for multiple providers: per-configuration prices and payloads;
model identity = the returned identifier must match the configuration's expected model (exactly,
or as a dated snapshot of it), and must be the same in every response of the log.
Stages: pilot = 14 requests (2 per component x record, fixed below), separate log, excluded from
analysis. main = all 1,008 requests in the recorded execution order.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import c2exec
import c2parse
import c2x_transports as X
from c2exec import LockedLog, load_log, spent_from, BudgetExceeded, ModelMismatch, TransportStreak, ProvenanceError

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "design" / "c2x_manifest.jsonl"
ORDER = ROOT / "design" / "c2x_execution_order.json"
SOURCES = ["c2x_exec.py", "c2x_transports.py", "c2x_design.py", "c2parse.py", "c2exec.py", "smparse.py"]
TOTAL_CEILING = 30.00
STREAK_STOP = 5


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def entries(stage: str) -> list[dict]:
    es = {e["id"]: e for e in (json.loads(l) for l in MANIFEST.read_text().splitlines())}
    order = json.loads(ORDER.read_text())["order"]
    assert set(order) == set(es)
    seq = [es[i] for i in order]
    if stage == "main":
        return seq
    picked, seen = [], {}
    for e in seq:                                   # first 2 of each component x record in execution order
        k = (e["component"], e["record"])
        if k[0] != "RP" and seen.get(k, 0) < 2:
            seen[k] = seen.get(k, 0) + 1
            picked.append(e)
    return picked


def model_ok(expected: str, returned) -> bool:
    return isinstance(returned, str) and (returned == expected or re.fullmatch(re.escape(expected) + r"-\d{4}-?\d{2}-?\d{2}", returned) is not None)


def run(cfg_name, es, transport, log_path: Path, budget: float, study: str, digest: str,
        transport_retries: int = 3, sleep=time.sleep, clock=time.time):
    c = X.CONFIGS[cfg_name]
    pin, pout = c["price"][0] / 1e6, c["price"][1] / 1e6
    expected_hash = {e["id"]: hashlib.sha256(X.payload_bytes(X.payload(cfg_name, e))).hexdigest() for e in es}
    with LockedLog(log_path) as L:
        prior = load_log(log_path)
        for r in prior:
            if r.get("study") != study or r.get("manifest_sha256") != digest:
                raise ProvenanceError(f"prior record fails provenance: study/digest ({r.get('study')})")
            if r["kind"] in ("response", "attempt") and r.get("payload_sha256") != expected_hash.get(r["id"]):
                raise ProvenanceError(f"prior record {r['id']!r}: payload hash mismatch or unknown ID")
        c2exec.check_no_overlap(log_path, es)
        status = {(r["id"], r["retry"]): r["status"] for r in prior
                  if r["kind"] == "response" and r["status"] not in ("transport_failed", "model_mismatch")}
        seen_models = {r["returned_model"] for r in prior if r["kind"] == "response" and r.get("returned_model")}
        spent = spent_from(prior)
        tag = dict(study=study, manifest_sha256=digest)

        def write(rec):
            L.f.write(json.dumps({**rec, **tag, "t": clock()}, ensure_ascii=False) + "\n")
            L.f.flush()
            os.fsync(L.f.fileno())

        write(dict(kind="run_start", pid=os.getpid(), config=cfg_name, config_spec=c, budget=budget,
                   n_entries=len(es), spent_before=spent,
                   sources={s: sha(Path(__file__).parent / s) for s in SOURCES}))
        streak = 0
        try:
            for e in es:
                for retry in (0, 1):
                    if retry == 1 and status.get((e["id"], 0)) in (None, "ok"):
                        break
                    if (e["id"], retry) in status:
                        continue
                    body = X.payload_bytes(X.payload(cfg_name, e))
                    ph = hashlib.sha256(body).hexdigest()
                    worst = len(body) * pin + c["max_out"] * pout
                    res = None
                    for attempt in range(transport_retries + 1):
                        if spent + worst > budget:
                            raise BudgetExceeded(f"spent ${spent:.4f} + worst case ${worst:.4f} > budget ${budget:.2f}")
                        uid = uuid.uuid4().hex
                        write(dict(kind="attempt", attempt_uid=uid, id=e["id"], retry=retry, attempt=attempt,
                                   payload_sha256=ph, worst=worst))
                        try:
                            res = transport.send(body)
                        except X.TransportError as ex:
                            possible = 0.0 if ex.http_status in X.UNBILLED_HTTP else worst
                            spent += possible
                            write(dict(kind="transport_error", attempt_uid=uid, id=e["id"], retry=retry, attempt=attempt,
                                       http_status=ex.http_status, error=str(ex)[:600], raw=ex.raw, possible_cost=possible))
                            if ex.http_status in X.FATAL_HTTP:
                                raise
                            sleep(min(2 ** attempt * 4, 60))
                            continue
                        u = res.get("usage") or {}
                        cost = u["in"] * pin + u["out"] * pout if "in" in u and "out" in u else worst
                        spent += cost
                        rec = dict(kind="response", attempt_uid=uid, id=e["id"], component=e["component"], retry=retry,
                                   payload_sha256=ph, returned_model=res["model"], finish_reason=res["finish_reason"],
                                   usage=u, cost=cost, response_id=res.get("response_id"),
                                   system_fingerprint=res.get("system_fingerprint"), block_types=res.get("block_types"),
                                   text=res["text"], raw=res.get("raw"))
                        if not model_ok(c["model"], res["model"]) or (seen_models and res["model"] not in seen_models):
                            write({**rec, "value": None, "status": "model_mismatch"})
                            raise ModelMismatch(f"returned model {res['model']!r} (expected {c['model']}, seen {seen_models})")
                        seen_models.add(res["model"])
                        v, st = c2parse.parse(e, res["text"])
                        write({**rec, "value": v, "status": st})
                        status[(e["id"], retry)] = st
                        break
                    if res is None:
                        write(dict(kind="response", id=e["id"], component=e["component"], retry=retry,
                                   status="transport_failed", value=None, payload_sha256=ph, cost=0.0))
                        streak += 1
                        if streak >= STREAK_STOP:
                            raise TransportStreak(f"{streak} consecutive items failed transport")
                        break
                    streak = 0
        finally:
            write(dict(kind="run_end", spent=spent))
    return spent


# ---------- offline mock: provider-shaped bodies ----------

class MockTransport:
    """Builds a provider-shaped body from the payload. Anthropic and Gemini mocks include thinking
    content containing a DIFFERENT CHOICE line, so an extractor that leaked thinking into the answer
    would produce multiple_choice. script(n) -> ok | timeout | http500 | http429 | http529 | http400 |
    bad_body | wrong_model | snapshot | refusal | truncated."""

    def __init__(self, cfg_name, script=lambda n: "ok"):
        self.c, self.script, self.calls = X.CONFIGS[cfg_name], script, []

    def send(self, body: bytes) -> dict:
        n = len(self.calls)
        self.calls.append(body)
        how = self.script(n)
        if how == "timeout":
            raise X.TransportError("TimeoutError: timed out")
        if how.startswith("http"):
            raise X.TransportError(f"HTTP {how[4:]}", int(how[4:]))
        p = json.loads(body)
        prov = self.c["provider"]
        if prov == "anthropic":
            user = p["messages"][0]["content"]
        elif prov == "gemini":
            user = p["contents"][0]["parts"][0]["text"]
        else:
            user = p["messages"][1]["content"]
        labels = re.findall(r"^([A-Z]{2}) \|", user, re.M)
        h = hashlib.sha256(body).hexdigest()
        pick = labels[int(h[0], 16) % 2]
        other = labels[1 - labels.index(pick)]
        ans = f"Comparing the records.\nCHOICE={pick}"
        if how == "truncated":
            ans = "Comparing the records and"
        model = self.c["model"] + ("-x" if how == "wrong_model" else "-2026-11-01" if how == "snapshot" else "")
        if prov == "anthropic":
            content = [{"type": "thinking", "thinking": f"maybe CHOICE={other}", "signature": "s"},
                       {"type": "text", "text": ans}] if how != "refusal" else []
            d = {"id": f"msg_{n}", "type": "message", "model": model, "content": content,
                 "stop_reason": "refusal" if how == "refusal" else "max_tokens" if how == "truncated" else "end_turn",
                 "usage": {"input_tokens": len(body) // 4, "output_tokens": 300}}
        elif prov == "openai":
            d = {"id": f"chatcmpl-{n}", "model": model, "choices": [{"message": {"content": ans},
                 "finish_reason": "length" if how == "truncated" else "stop"}],
                 "usage": {"prompt_tokens": len(body) // 4, "completion_tokens": 300,
                           "completion_tokens_details": {"reasoning_tokens": 100}}}
        elif prov == "gemini":
            d = {"responseId": f"g{n}", "modelVersion": model,
                 "candidates": [{"content": {"parts": [{"text": f"CHOICE={other}", "thought": True}, {"text": ans}]},
                                 "finishReason": "MAX_TOKENS" if how == "truncated" else "STOP"}],
                 "usageMetadata": {"promptTokenCount": len(body) // 4, "candidatesTokenCount": 100, "thoughtsTokenCount": 200}}
        else:
            d = {"model": model, "message": {"role": "assistant", "content": ans},
                 "done_reason": "length" if how == "truncated" else "stop", "prompt_eval_count": 300, "eval_count": 120}
        raw = json.dumps(d)
        if how == "bad_body":
            raw = raw[: len(raw) // 2]
        return X.DECODE[prov](raw)


def log_paths(cfg, stage, base=None):
    base = base or Path.home() / ".local" / "m2m-status-momentum"
    return base / f"c2x_{stage}" / cfg / "responses.jsonl", ROOT / "data" / f"c2x_{stage}" / cfg / "responses.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=sorted(X.CONFIGS), required=True)
    ap.add_argument("--stage", choices=["pilot", "main"], required=True)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--logdir", default=None)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.live == a.mock:
        raise SystemExit("Pass exactly one of --live or --mock.")
    if a.budget > TOTAL_CEILING:
        raise SystemExit("budget exceeds the $30 authorization")
    es = entries(a.stage)[: a.limit] if a.limit else entries(a.stage)
    study = f"c2x:{a.stage}:{a.config}"
    digest = sha(MANIFEST)
    if a.mock:
        if not a.logdir:
            raise SystemExit("--mock requires --logdir")
        log, _ = log_paths(a.config, a.stage, Path(a.logdir))
        spent = run(a.config, es, MockTransport(a.config), log, a.budget, study, digest, sleep=lambda s: None)
        print(f"mock done. nominal ${spent:.4f}")
        return
    log, copy = log_paths(a.config, a.stage)
    try:
        spent = run(a.config, es, X.live_transport(a.config), log, a.budget, study, digest)
        print(f"done. spent at most ${spent:.4f}")
    finally:
        if log.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, copy)


if __name__ == "__main__":
    main()
