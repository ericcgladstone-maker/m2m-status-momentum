"""Stage 0 runner (v4.1). Sends manifest requests through a transport and keeps an
append-only log. Never overwrites a record, never falls back to another model.

Transports:
  RecordingTransport  offline. Records every outbound payload and answers with a
                      mock agent. Used by validate_offline.py.
  OpenAITransport     live. Chat Completions via urllib, key read from the
                      Condorcet project's code/.env (never printed or logged).

Usage (live):  python3 smrunner.py --live --budget 10
Log:           ~/.local/m2m-status-momentum/<STAGE>/responses.jsonl, copied to ../data/<STAGE>/ at the end
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

import smparse

ROOT = Path(__file__).resolve().parent.parent
STAGE = "stage0b"
MANIFEST = ROOT / "design" / f"{STAGE}_manifest.jsonl"
# The live log is written on local disk, because Drive sync replaced an actively
# appended file with an empty copy during the first smoke test (2026-12-08).
# A copy goes to ../data/<STAGE>/ when a run finishes.
LOG = Path.home() / ".local" / "m2m-status-momentum" / STAGE / "responses.jsonl"
DRIVE_COPY = ROOT / "data" / STAGE / "responses.jsonl"
ENV = ROOT / ".env"  # optional; keys are read from the environment
PINNED = "gpt-4.1-mini-2025-04-14"
PRICE_IN, PRICE_OUT = 0.40e-6, 1.60e-6          # USD per token, gpt-4.1-mini standard tier
OUTBOUND_KEYS = {"model", "messages", "max_tokens", "temperature"}


class BudgetExceeded(RuntimeError):
    pass


class TransportStreak(RuntimeError):
    """Raised after STREAK_STOP consecutive items fail transport (amendment 2026-12-09)."""


STREAK_STOP = 5


class ProvenanceError(RuntimeError):
    pass


def max_request_cost(body: bytes, max_tokens: int) -> float:
    """Upper bound on one request's cost: every input byte a token, plus the full output cap."""
    return len(body) * PRICE_IN + max_tokens * PRICE_OUT


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_prior(records, entries, study, manifest_sha256):
    """Every prior record must carry this study and manifest digest, name a request ID in the
    current entries, and (for responses) carry exactly the payload hash that ID should produce.
    Payload-hash membership alone is not enough: studies share prompts, and IDs can coincide."""
    expected = {e["id"]: payload_hash(translate(e["request"])) for e in entries}
    bad = []
    for r in records:
        why = None
        if r.get("study") != study:
            why = f"study {r.get('study')!r}"
        elif r.get("manifest_sha256") != manifest_sha256:
            why = "manifest digest"
        elif r.get("id") not in expected:
            why = "unknown request ID"
        elif r.get("kind") == "response" and r.get("payload_sha256") != expected[r["id"]]:
            why = "payload hash does not match its request ID"
        if why:
            bad.append((r.get("id"), why))
    if bad:
        raise ProvenanceError(f"{len(bad)} prior records fail provenance, first: {bad[0]}")


def translate(req: dict) -> dict:
    """Manifest request -> provider payload. Only these four fields leave the machine.
    template_version and reasoning stay local. 'reasoning: none' is satisfied by
    using a non-reasoning model with no reasoning parameter."""
    assert req["reasoning"] == "none"
    return {"model": req["model"], "messages": req["messages"],
            "max_tokens": req["max_tokens"], "temperature": req["temperature"]}


def payload_bytes(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()


def payload_hash(payload: dict) -> str:
    return hashlib.sha256(payload_bytes(payload)).hexdigest()


class RecordingTransport:
    def __init__(self, mock):
        self.mock, self.sent = mock, []

    def send(self, body: bytes, rep: int) -> dict:
        payload = json.loads(body)
        self.sent.append(body)
        txt = self.mock.respond({"messages": payload["messages"]}, hashlib.sha256(body).hexdigest(), rep)
        return dict(text=txt, model=payload["model"], finish_reason="stop",
                    usage=dict(prompt_tokens=len(body) // 4, completion_tokens=len(txt) // 4), http_status=200)


class OpenAITransport:
    URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self):
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key and ENV.exists():
            for line in ENV.read_text().splitlines():
                if line.strip().startswith("OPENAI_API_KEY="):
                    key = line.split("=", 1)[1].strip()
        if not key:
            raise SystemExit("No OPENAI_API_KEY available")
        self._key = key

    def send(self, body: bytes, rep: int) -> dict:
        req = urllib.request.Request(self.URL, data=body, method="POST",
                                     headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            d = json.loads(resp.read().decode())
        ch = d["choices"][0]
        return dict(text=ch["message"].get("content") or "", model=d.get("model"), finish_reason=ch.get("finish_reason"),
                    usage=d.get("usage", {}), http_status=200)


def parse(entry: dict, text: str):
    if entry["block"] in ("consult", "attribution") or entry.get("response_type") == "choice":
        return smparse.strict_choice(text, entry["candidates"])
    return smparse.strict_final(text)


def load_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def run(entries, transport, log_path: Path, budget: float, transport_retries: int = 3, reask: bool = True,
        sleep=time.sleep, study: str | None = None, manifest_sha256: str | None = None):
    """Each entry gets one first attempt (retry=0). A substantive failure gets one
    re-ask (retry=1), logged as its own record. Transport errors are retried with
    backoff and every attempt is logged. Already-logged (id, retry) pairs are skipped,
    so the run resumes safely."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    all_prior = load_log(log_path)
    if study is not None:                                   # strict provenance (C1 onward)
        verify_prior(all_prior, entries, study, manifest_sha256)
    prior = [r for r in all_prior if r["kind"] == "response"]
    # Amendment 2026-12-09: a transport_failed pair was never answered, so it is not treated as done.
    # It is retried on resume, and the analysis keeps the answered record for that pair.
    status = {(r["id"], r["retry"]): r["status"] for r in prior if r["status"] != "transport_failed"}
    streak = 0
    spent = sum(r.get("cost", 0.0) + r.get("possible_cost", 0.0) for r in all_prior)
    tag = {} if study is None else dict(study=study, manifest_sha256=manifest_sha256)
    with log_path.open("a") as f:
        def write(rec):
            f.write(json.dumps({**rec, **tag}) + "\n")
            f.flush()
        for e in entries:
            for retry in (0, 1):
                if retry == 1 and (not reask or status.get((e["id"], 0)) in (None, "ok")):
                    break
                if (e["id"], retry) in status:
                    continue
                payload = translate(e["request"])
                assert set(payload) == OUTBOUND_KEYS and payload["model"] == PINNED
                body = payload_bytes(payload)
                worst = max_request_cost(body, payload["max_tokens"])
                if spent + worst > budget:                  # hard ceiling: the next request cannot cross it
                    raise BudgetExceeded(f"spent ${spent:.4f} + worst-case ${worst:.4f} > budget ${budget:.2f}")
                res = None
                for attempt in range(transport_retries + 1):
                    try:
                        res = transport.send(body, e.get("rep", 0) + 10 * retry)
                        break
                    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as ex:
                        code = getattr(ex, "code", None)
                        detail = ""
                        if code is not None and hasattr(ex, "read"):
                            try:
                                detail = " | " + ex.read().decode(errors="replace")[:300]
                            except Exception:
                                pass
                        # a timeout or dropped connection may still have been billed: count the worst case
                        possible = worst if code is None else 0.0
                        spent += possible
                        write(dict(kind="transport_error", id=e["id"], retry=retry, attempt=attempt, http_status=code,
                                   error=(str(ex) + detail)[:600], possible_cost=possible, t=time.time()))
                        if code in (400, 401, 403, 404):
                            raise
                        sleep(2 ** attempt * 2)
                if res is None:
                    st = "transport_failed"
                    write(dict(kind="response", id=e["id"], block=e["block"], retry=retry, status=st, value=None,
                               payload_sha256=hashlib.sha256(body).hexdigest(), t=time.time()))
                    streak += 1
                    if streak >= STREAK_STOP:
                        raise TransportStreak(f"{streak} consecutive items failed transport; stopping instead of logging more failures")
                    break
                streak = 0
                if not str(res["model"]).startswith("gpt-4.1-mini-2025-04-14"):
                    raise RuntimeError(f"returned model {res['model']} is not the pinned snapshot. Stopping, no fallback.")
                u = res.get("usage", {})
                cost = u.get("prompt_tokens", 0) * PRICE_IN + u.get("completion_tokens", 0) * PRICE_OUT
                spent += cost
                v, st = parse(e, res["text"])
                write(dict(kind="response", id=e["id"], block=e["block"], retry=retry, rep=e.get("rep", 0),
                           payload_sha256=hashlib.sha256(body).hexdigest(), returned_model=res["model"],
                           finish_reason=res["finish_reason"], usage=u, cost=cost, raw=res["text"], value=v, status=st,
                           t=time.time()))
                status[(e["id"], retry)] = st
    return spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--budget", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=None, help="first N manifest entries only (smoke test)")
    ap.add_argument("--stage", type=str, default=STAGE, help="stage0b | replicate_study | c1")
    ap.add_argument("--shard", type=str, default=None, help="i/n: run entries[i::n] into its own log (budget is per shard)")
    a = ap.parse_args()
    if not a.live:
        raise SystemExit("Refusing: pass --live to call the API. Offline testing goes through validate_offline.py.")
    manifest = ROOT / "design" / f"{a.stage}_manifest.jsonl"
    entries = [json.loads(l) for l in manifest.read_text().splitlines()]
    if a.limit:
        entries = entries[: a.limit]
    log = Path.home() / ".local" / "m2m-status-momentum" / a.stage / "responses.jsonl"
    copy = ROOT / "data" / a.stage / "responses.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        entries = entries[i::n]
        log = log.with_name(f"responses_shard{i}of{n}.jsonl")      # stage-specific (bug fixed 2026-12-08)
        copy = copy.with_name(log.name)
    digest = file_sha256(manifest)
    strict = a.stage not in ("stage0b", "replicate_study")      # completed pilots predate study tagging
    if strict:
        verify_prior(load_log(log), entries, a.stage, digest)    # refuses before any request is sent
    else:
        allowed = {payload_hash(translate(e["request"])) for e in entries}
        foreign = [r for r in load_log(log) if r.get("payload_sha256") and r["payload_sha256"] not in allowed]
        if foreign:
            raise SystemExit(f"Refusing: {log} holds {len(foreign)} records from another manifest.")
    try:
        spent = run(entries, OpenAITransport(), log, a.budget,
                    **(dict(study=a.stage, manifest_sha256=digest) if strict else {}))
        print(f"done. spent ~${spent:.4f}")
    finally:
        import shutil
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(log, copy)


if __name__ == "__main__":
    main()
