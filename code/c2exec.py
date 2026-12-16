"""C2 execution harness (r4, 2026-12-11). Not frozen. Replaces the use of smrunner.run for C2.

C1's frozen files (smrunner.py, smparse.py) are not modified. This module reuses only their
constants and payload functions, and carries its own run loop, which corrects the defects
identified in GPT Round 16:

1. Budget. The remaining budget is checked immediately before every outbound attempt,
   including every transport retry and the re-ask, against the worst case for that attempt
   (every input byte a token plus the full output cap).
2. Conservative accounting. An 'attempt' record is written and flushed before each send.
   Every attempt whose outcome is unknown or possibly billed is charged at its worst case:
   timeouts, dropped connections, HTTP 5xx, unreadable 200 bodies, a 200 body without usage,
   and any attempt left without an outcome by an interruption (charged on resume).
   Only HTTP 400, 401, 403, 404, and 429 are treated as unbilled, since the provider rejects
   those before generation.
3. Model identity. The returned model must equal the pinned snapshot exactly. A mismatch is
   logged with its usage, cost, and raw body before the run stops.
4. Exclusivity. Each log is held under an exclusive lock for the whole run, so a second
   process on the same log is refused. Before any request, every other log in the stage
   directory is scanned, and the run is refused if any of its request IDs appear there.
5. Provenance. Each run writes a run_start record with the manifest digest, the SHA-256 of
   each harness source file, the shard, the budget, and the process ID. Each response record
   keeps the full raw provider body, the response ID, and the system fingerprint. Prior records
   must match study, manifest digest, request ID, and payload hash, or nothing is sent.

Log record kinds: run_start, attempt, transport_error, response, run_end.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
import socket
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import smrunner
from smrunner import PRICE_IN, PRICE_OUT, payload_bytes, translate, max_request_cost

CODE = Path(__file__).resolve().parent
PINNED = "gpt-4.1-mini-2025-04-14"
UNBILLED_HTTP = {400, 401, 403, 404, 429}
FATAL_HTTP = {400, 401, 403, 404}
STREAK_STOP = 5
SOURCES = ["c2exec.py", "c2runner.py", "c2parse.py", "c2prompts.py", "c2histories.py", "c2design.py", "smparse.py", "smrunner.py"]


class BudgetExceeded(RuntimeError):
    pass


class ModelMismatch(RuntimeError):
    pass


class TransportStreak(RuntimeError):
    pass


class ProvenanceError(RuntimeError):
    pass


class LogBusy(RuntimeError):
    pass


class TransportError(Exception):
    """http_status None means no HTTP status was received (timeout, reset, DNS)."""

    def __init__(self, msg, http_status=None, raw=None):
        super().__init__(msg)
        self.http_status, self.raw = http_status, raw


def possibly_billed(err: TransportError) -> bool:
    return err.http_status not in UNBILLED_HTTP


class OpenAITransport:
    URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self):
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key and smrunner.ENV.exists():
            for line in smrunner.ENV.read_text().splitlines():
                if line.strip().startswith("OPENAI_API_KEY="):
                    key = line.split("=", 1)[1].strip()
        if not key:
            raise SystemExit("No OPENAI_API_KEY available")
        self._key = key

    def send(self, body: bytes) -> dict:
        req = urllib.request.Request(self.URL, data=body, method="POST",
                                     headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read().decode(errors="replace")
        except urllib.error.HTTPError as ex:
            detail = ""
            try:
                detail = ex.read().decode(errors="replace")[:500]
            except Exception:
                pass
            raise TransportError(f"HTTP {ex.code}: {detail}", ex.code) from None
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as ex:
            raise TransportError(f"{type(ex).__name__}: {ex}") from None
        return decode(raw)


def decode(raw: str) -> dict:
    """Provider body -> result. An unreadable 200 body is a possibly billed transport error."""
    try:
        d = json.loads(raw)
        ch = d["choices"][0]
        text = ch["message"].get("content") or ""
    except Exception as ex:
        raise TransportError(f"unreadable 200 body: {type(ex).__name__}", 200, raw[:4000]) from None
    return dict(text=text, model=d.get("model"), finish_reason=ch.get("finish_reason"), usage=d.get("usage"),
                response_id=d.get("id"), system_fingerprint=d.get("system_fingerprint"), raw=raw)


def source_hashes() -> dict:
    return {s: smrunner.file_sha256(CODE / s) for s in SOURCES if (CODE / s).exists()}


def load_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    out = []
    for n, line in enumerate(lines):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # A process killed mid-write can leave a partial last line. Anything else is corruption.
                if n != len(lines) - 1:
                    raise ProvenanceError(f"{path}: unreadable line {n + 1}")
    return out


def spent_from(records: list[dict]) -> float:
    """Charges recorded costs, possible costs of failed attempts, and the worst case of every
    attempt that has no recorded outcome (an interruption between send and log)."""
    settled = {r.get("attempt_uid") for r in records if r["kind"] in ("response", "transport_error")}
    total = 0.0
    for r in records:
        if r["kind"] == "response":
            total += r.get("cost") or 0.0
        elif r["kind"] == "transport_error":
            total += r.get("possible_cost") or 0.0
        elif r["kind"] == "attempt" and r["attempt_uid"] not in settled:
            total += r["worst"]
    return total


def verify_prior(records, entries, study, digest):
    expected = {e["id"]: smrunner.payload_hash(translate(e["request"])) for e in entries}
    for r in records:
        why = None
        if r.get("study") != study:
            why = f"study {r.get('study')!r}"
        elif r.get("manifest_sha256") != digest:
            why = "manifest digest"
        elif r["kind"] not in ("run_start", "run_end") and r.get("id") not in expected:
            why = "unknown request ID"
        elif r["kind"] in ("response", "attempt") and r.get("payload_sha256") != expected[r["id"]]:
            why = "payload hash does not match its request ID"
        if why:
            raise ProvenanceError(f"prior record {r.get('id')!r} fails provenance: {why}")


def check_no_overlap(log: Path, entries: list[dict]):
    """Refuse if any other log in this stage directory holds a request ID of this run."""
    ids = {e["id"] for e in entries}
    for other in sorted(log.parent.glob("responses*.jsonl")):
        if other.resolve() == log.resolve():
            continue
        hit = {r.get("id") for r in load_log(other)} & ids
        if hit:
            raise ProvenanceError(f"{other.name} already holds {len(hit)} request IDs of this run, e.g. {sorted(hit)[0]}")


class LockedLog:
    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lockf = open(self.path.with_suffix(".lock"), "w")
        try:
            fcntl.flock(self.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lockf.close()
            raise LogBusy(f"{self.path.name} is in use by another process") from None
        if self.path.exists() and self.path.stat().st_size:
            data = self.path.read_bytes()
            if not data.endswith(b"\n"):                  # partial last line from a killed process
                cut = data.rfind(b"\n") + 1
                self.path.with_name(f"{self.path.name}.partial-{int(time.time())}").write_bytes(data[cut:])
                with self.path.open("r+b") as g:
                    g.truncate(cut)
        self.f = self.path.open("a")
        return self

    def __exit__(self, *a):
        self.f.close()
        fcntl.flock(self.lockf, fcntl.LOCK_UN)
        self.lockf.close()


def run(entries, transport, log_path: Path, budget: float, parse, study: str, digest: str, shard=None,
        transport_retries: int = 3, sleep=time.sleep, clock=time.time):
    """Each entry gets one first attempt (retry 0). A parse failure gets one re-ask (retry 1).
    Transport failures are retried with backoff. Completed (id, retry) pairs are skipped on resume."""
    with LockedLog(log_path) as L:
        prior = load_log(log_path)
        verify_prior(prior, entries, study, digest)
        check_no_overlap(log_path, entries)
        status = {(r["id"], r["retry"]): r["status"] for r in prior
                  if r["kind"] == "response" and r["status"] not in ("transport_failed", "model_mismatch")}
        spent = spent_from(prior)
        tag = dict(study=study, manifest_sha256=digest)

        def write(rec):
            L.f.write(json.dumps({**rec, **tag, "t": clock()}, ensure_ascii=False) + "\n")
            L.f.flush()
            os.fsync(L.f.fileno())

        write(dict(kind="run_start", pid=os.getpid(), shard=shard, budget=budget, n_entries=len(entries),
                   spent_before=spent, sources=source_hashes()))
        streak = 0
        try:
            for e in entries:
                for retry in (0, 1):
                    if retry == 1 and status.get((e["id"], 0)) in (None, "ok"):
                        break
                    if (e["id"], retry) in status:
                        continue
                    payload = translate(e["request"])
                    assert set(payload) == smrunner.OUTBOUND_KEYS and payload["model"] == PINNED
                    body = payload_bytes(payload)
                    ph = hashlib.sha256(body).hexdigest()
                    worst = max_request_cost(body, payload["max_tokens"])
                    res = None
                    for attempt in range(transport_retries + 1):
                        if spent + worst > budget:
                            raise BudgetExceeded(f"spent ${spent:.4f} + worst case ${worst:.4f} > budget ${budget:.2f}")
                        uid = uuid.uuid4().hex
                        write(dict(kind="attempt", attempt_uid=uid, id=e["id"], retry=retry, attempt=attempt,
                                   payload_sha256=ph, worst=worst))
                        try:
                            res = transport.send(body)
                        except TransportError as ex:
                            possible = worst if possibly_billed(ex) else 0.0
                            spent += possible
                            write(dict(kind="transport_error", attempt_uid=uid, id=e["id"], retry=retry, attempt=attempt,
                                       http_status=ex.http_status, error=str(ex)[:600], raw=ex.raw, possible_cost=possible))
                            if ex.http_status in FATAL_HTTP:
                                raise
                            sleep(2 ** attempt * 2)
                            continue
                        u = res.get("usage") or {}
                        if "prompt_tokens" in u and "completion_tokens" in u:
                            cost = u["prompt_tokens"] * PRICE_IN + u["completion_tokens"] * PRICE_OUT
                        else:
                            cost = worst                                   # no usage reported: charge the worst case
                        spent += cost
                        rec = dict(kind="response", attempt_uid=uid, id=e["id"], block=e["block"], retry=retry,
                                   payload_sha256=ph, returned_model=res["model"], finish_reason=res["finish_reason"],
                                   usage=u, cost=cost, response_id=res.get("response_id"),
                                   system_fingerprint=res.get("system_fingerprint"), text=res["text"], raw=res.get("raw"))
                        if res["model"] != PINNED:
                            write({**rec, "value": None, "status": "model_mismatch"})
                            raise ModelMismatch(f"returned model {res['model']!r} is not {PINNED}. Stopping, no fallback.")
                        v, st = parse(e, res["text"])
                        write({**rec, "value": v, "status": st})
                        status[(e["id"], retry)] = st
                        break
                    if res is None:
                        write(dict(kind="response", id=e["id"], block=e["block"], retry=retry, status="transport_failed",
                                   value=None, payload_sha256=ph, cost=0.0))
                        streak += 1
                        if streak >= STREAK_STOP:
                            raise TransportStreak(f"{streak} consecutive items failed transport")
                        break
                    streak = 0
        finally:
            write(dict(kind="run_end", spent=spent))
    return spent
