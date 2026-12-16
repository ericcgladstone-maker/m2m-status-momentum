"""Offline validation of the C2 execution path (r4, 2026-12-11).

Drives c2runner.execute -> c2exec.run with mock transports in a temporary directory.
Never calls the API and never touches the live log directory. Writes design/c2_runner_validation.md.
Each check exercises a failure that could compromise the experiment.
"""
from __future__ import annotations
import hashlib
import json
import tempfile
from pathlib import Path

import c2exec
import c2runner as R

ROOT = Path(__file__).resolve().parent.parent
LIVE = Path.home() / ".local" / "m2m-status-momentum"
NOSLEEP = dict(sleep=lambda s: None)
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))


def recs(log, kind=None):
    return [r for r in c2exec.load_log(log) if kind is None or r["kind"] == kind]


def final_status(log):
    return {(r["id"], r["retry"]): r["status"] for r in recs(log, "response")}


def raises(fn, exc):
    try:
        fn()
    except exc as ex:
        return ex or True
    return None


def body_hash(e):
    return hashlib.sha256(c2exec.payload_bytes(c2exec.translate(e["request"]))).hexdigest()


def main():
    live_before = sorted(str(p) for p in LIVE.glob("c2*/**/*")) if LIVE.exists() else []
    smoke = R.entries_for("c2_smoke", None)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. clean run
        log = base / "clean" / "c2_smoke" / "responses.jsonl"
        t = R.MockTransport()
        spent = R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP)
        rs = recs(log, "response")
        check("clean run: 74 requests sent, 74 responses, all parsed", len(t.calls) == 74 and len(rs) == 74
              and all(r["status"] == "ok" for r in rs), f"{len(t.calls)} sent")
        check("clean run: raw body, response ID, fingerprint, and exact model kept on every response",
              all(r["raw"] and r["response_id"] and r["system_fingerprint"] == "fp_mock" and r["returned_model"] == c2exec.PINNED
                  for r in rs))
        st0 = recs(log, "run_start")[0]
        check("clean run: run_start records manifest digest and harness source hashes",
              st0["sources"].get("c2exec.py") and st0["manifest_sha256"])
        check("clean run: returned spend equals the spend reconstructed from the log",
              abs(spent - c2exec.spent_from(c2exec.load_log(log))) < 1e-12, f"${spent:.4f}")
        # pilot scorer on the mock answers (FINAL=70, CHOICE=A, NO, SAME): expected counts known in advance
        import c2smoke_report as SR
        sc = SR.score(smoke, recs(log, "response"))
        got = {}
        for c in sc["comp"]:
            got.setdefault(c["item"], []).append(c["correct"])
        want = {"last": 2, "mean": 0, "recent": 0, "role": 2, "process": 3, "stationary": 0}
        check("pilot scorer: comprehension counts on mock answers match hand-derived counts",
              {k: sum(v) for k, v in got.items()} == want, str({k: sum(v) for k, v in got.items()}))
        pr = SR.project_main(sc["toks"], R.entries_for("c2", "0/8") * 8)
        check("pilot scorer: main-study cost projection computed from observed tokens", pr and 0 < pr["expected"] < 12,
              f"${pr['expected']:.2f} at mock token counts")
        t2 = R.MockTransport()
        R.execute("c2_smoke", t2, 0.25, log=log, **NOSLEEP)
        check("resume of a complete log sends nothing", len(t2.calls) == 0)

        # 2. malformed answers
        log = base / "malformed" / "c2_smoke" / "responses.jsonl"
        h_persist, h_once = body_hash(smoke[3]), body_hash(smoke[40])
        seen = {}

        def bad(h):
            seen[h] = seen.get(h, 0) + 1
            return h == h_persist or (h == h_once and seen[h] == 1)
        R.execute("c2_smoke", R.MockTransport(agent=R.MockAgent(bad=bad)), 0.25, log=log, **NOSLEEP)
        rs = recs(log, "response")
        reask = [r for r in rs if r["retry"] == 1]
        first = {r["id"]: r["payload_sha256"] for r in rs if r["retry"] == 0}
        check("malformed: exactly the two failed items are re-asked once, with the identical payload",
              {r["id"] for r in reask} == {smoke[3]["id"], smoke[40]["id"]} and len(reask) == 2
              and all(r["payload_sha256"] == first[r["id"]] for r in reask))
        st = final_status(log)
        check("malformed: one re-ask recovers, the other stays failed with no third attempt",
              st[(smoke[40]["id"], 1)] == "ok" and st[(smoke[3]["id"], 1)] != "ok" and len(rs) == 76,
              f"{smoke[3]['id']} -> {st[(smoke[3]['id'], 1)]}")

        # 3. interruption between send and log, then resume
        log = base / "interrupt" / "c2_smoke" / "responses.jsonl"
        ex = raises(lambda: R.execute("c2_smoke", R.MockTransport(script=lambda n, b: "interrupt" if n == 20 else "ok"),
                                      0.25, log=log, **NOSLEEP), KeyboardInterrupt)
        prior = c2exec.load_log(log)
        settled = {x.get("attempt_uid") for x in prior if x["kind"] in ("response", "transport_error")}
        orphan = [r for r in prior if r["kind"] == "attempt" and r["attempt_uid"] not in settled]
        charged = c2exec.spent_from(prior) - sum(r.get("cost", 0) for r in prior if r["kind"] == "response")
        check("interrupt: the unanswered attempt is logged and charged at its worst case",
              ex and len(orphan) == 1 and orphan[0]["worst"] > 0 and abs(charged - orphan[0]["worst"]) < 1e-12,
              f"${charged:.5f}")
        t = R.MockTransport()
        R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP)
        keys = [(r["id"], r["retry"]) for r in recs(log, "response")]
        check("interrupt: resume completes the run without repeating answered requests",
              len(t.calls) == 54 and len(keys) == len(set(keys)) == 74, f"{len(t.calls)} sent on resume")

        # 4. partial last line from a killed write
        with log.open("a") as f:
            f.write('{"kind": "response", "id": "trunc')
        t = R.MockTransport()
        R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP)
        check("partial last line: kept in a sidecar file, log stays readable, nothing resent",
              len(list(log.parent.glob("*.partial-*"))) == 1 and len(t.calls) == 0 and c2exec.load_log(log))

        # 5. transport failures
        log = base / "transport" / "c2_smoke" / "responses.jsonl"
        seq = {0: "timeout", 1: "http500", 2: "http429"}
        R.execute("c2_smoke", R.MockTransport(script=lambda n, b: seq.get(n, "ok")), 0.25, log=log, **NOSLEEP)
        errs = recs(log, "transport_error")
        w = errs[0]["possible_cost"]
        check("transport: timeout and HTTP 500 charged at worst case, HTTP 429 charged nothing",
              len(errs) == 3 and w > 0 and errs[1]["possible_cost"] == w and errs[2]["possible_cost"] == 0.0)
        check("transport: the item succeeds on its fourth attempt and the run completes",
              final_status(log)[(smoke[0]["id"], 0)] == "ok" and len(recs(log, "response")) == 74)

        # 6. unreadable 200 body and missing usage
        log = base / "body" / "c2_smoke" / "responses.jsonl"
        R.execute("c2_smoke", R.MockTransport(script=lambda n, b: {0: "bad_body", 1: "no_usage"}.get(n, "ok")),
                  0.25, log=log, limit=2, **NOSLEEP)
        e0, r0 = recs(log, "transport_error")[0], recs(log, "response")[0]
        w0 = c2exec.max_request_cost(c2exec.payload_bytes(c2exec.translate(smoke[0]["request"])), 2048)
        check("unreadable 200 body: logged as a transport error, charged at worst case, raw text kept",
              e0["http_status"] == 200 and abs(e0["possible_cost"] - w0) < 1e-12 and e0["raw"])
        check("200 without usage: response kept and charged at worst case",
              r0["usage"] == {} and abs(r0["cost"] - w0) < 1e-12 and r0["status"] == "ok")

        # 7. HTTP 401
        log = base / "auth" / "c2_smoke" / "responses.jsonl"
        t = R.MockTransport(script=lambda n, b: "http401")
        ex = raises(lambda: R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP), c2exec.TransportError)
        check("HTTP 401: run stops after one call with no charge",
              ex and len(t.calls) == 1 and c2exec.spent_from(c2exec.load_log(log)) == 0.0)

        # 8. wrong model
        log = base / "model" / "c2_smoke" / "responses.jsonl"
        t = R.MockTransport(script=lambda n, b: "wrong_model" if n == 5 else "ok")
        ex = raises(lambda: R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP), c2exec.ModelMismatch)
        mm = [r for r in recs(log, "response") if r["status"] == "model_mismatch"]
        check("wrong model (suffixed snapshot name): stops after logging usage, cost, and raw body",
              ex and len(t.calls) == 6 and len(mm) == 1 and mm[0]["cost"] > 0 and mm[0]["usage"] and mm[0]["raw"]
              and abs(c2exec.spent_from(c2exec.load_log(log)) - sum(r["cost"] for r in recs(log, "response"))) < 1e-12)
        t = R.MockTransport()
        R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP)
        check("wrong model: resume re-sends that item and completes",
              len(t.calls) == 69 and final_status(log)[(mm[0]["id"], 0)] == "ok")

        # 9. budget
        log = base / "budget" / "c2_smoke" / "responses.jsonl"
        t = R.MockTransport(script=lambda n, b: "timeout")
        ex = raises(lambda: R.execute("c2_smoke", t, w0 * 1.5, log=log, **NOSLEEP), c2exec.BudgetExceeded)
        check("budget: a transport retry that could cross the ceiling is not sent", ex and len(t.calls) == 1,
              f"{len(t.calls)} sent under ${w0 * 1.5:.4f}")
        log = base / "budget2" / "c2_smoke" / "responses.jsonl"
        t = R.MockTransport()
        ex = raises(lambda: R.execute("c2_smoke", t, 0.02, log=log, **NOSLEEP), c2exec.BudgetExceeded)
        sp = c2exec.spent_from(c2exec.load_log(log))
        check("budget: exhaustion stops the run with charged spend at or below the ceiling",
              ex and 0 < sp <= 0.02, f"${sp:.4f} of $0.02 in {len(t.calls)} requests")
        check("budget: per-log ceilings enforced ($0.25 smoke, $1.50 per main shard)",
              raises(lambda: R.execute("c2_smoke", R.MockTransport(), 0.30, log=base / "x" / "r.jsonl"), SystemExit)
              and raises(lambda: R.execute("c2", R.MockTransport(), 1.60, shard="0/8", log=base / "x" / "s.jsonl"), SystemExit))

        # 10. streak
        log = base / "streak" / "c2_smoke" / "responses.jsonl"
        ex = raises(lambda: R.execute("c2_smoke", R.MockTransport(script=lambda n, b: "http429"), 0.25, log=log, **NOSLEEP),
                    c2exec.TransportStreak)
        check("five consecutive failed items stop the run", ex and len(recs(log, "response")) == 5)

        # 11. exclusivity
        log = base / "lock" / "c2_smoke" / "responses.jsonl"
        t = R.MockTransport()
        with c2exec.LockedLog(log):
            ex = raises(lambda: R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP), c2exec.LogBusy)
        check("lock: a second run on a log in use is refused before sending", ex and len(t.calls) == 0)
        R.execute("c2_smoke", R.MockTransport(), 0.25, log=log.with_name("responses_copy.jsonl"), limit=3, **NOSLEEP)
        t = R.MockTransport()
        ex = raises(lambda: R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP), c2exec.ProvenanceError)
        check("overlap: a run whose IDs already sit in another log of the stage is refused", ex and len(t.calls) == 0)

        # 12. provenance
        log = base / "prov" / "c2_smoke" / "responses.jsonl"
        R.execute("c2_smoke", R.MockTransport(), 0.25, log=log, limit=2, **NOSLEEP)
        lines = log.read_text().splitlines()
        k = next(i for i, l in enumerate(lines) if json.loads(l)["kind"] == "response")
        r = json.loads(lines[k])
        r["payload_sha256"] = "0" * 64
        lines[k] = json.dumps(r)
        log.write_text("\n".join(lines) + "\n")
        t = R.MockTransport()
        ex = raises(lambda: R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP), c2exec.ProvenanceError)
        check("provenance: a record whose payload hash does not match its ID blocks the run", ex and len(t.calls) == 0)

        # 13. shards
        ids = [e["id"] for i in range(8) for e in R.entries_for("c2", f"{i}/8")]
        check("shards: the 8 shards partition all 7,344 requests", len(ids) == len(set(ids)) == 7344)
        check("shards: main study refuses unsharded or non-8 sharding",
              raises(lambda: R.entries_for("c2", None), SystemExit) and raises(lambda: R.entries_for("c2", "0/4"), SystemExit))
        log = base / "shard" / "c2" / "responses_shard3of8.jsonl"
        t = R.MockTransport()
        R.execute("c2", t, 1.50, shard="3/8", log=log, limit=40, **NOSLEEP)
        check("shards: a main-study shard runs end to end through the C2 parser",
              len(t.calls) == 40 and all(r["status"] == "ok" for r in recs(log, "response")))

    live_after = sorted(str(p) for p in LIVE.glob("c2*/**/*")) if LIVE.exists() else []
    check("live log directory untouched", live_before == live_after)

    n_ok = sum(ok for _, ok, _ in results)
    out = ["# C2 runner validation (r4, 2026-12-11)", "",
           f"{n_ok} of {len(results)} checks pass. Offline only, mock transports, temporary directory.", "",
           "| Check | Result | Detail |", "|---|---|---|"]
    out += [f"| {n} | {'pass' if ok else 'FAIL'} | {d} |" for n, ok, d in results]
    (ROOT / "design" / "c2_runner_validation.md").write_text("\n".join(out) + "\n")
    for n, ok, d in results:
        print(("PASS " if ok else "FAIL ") + n + (f"  [{d}]" if d else ""))
    print(f"{n_ok}/{len(results)}")


if __name__ == "__main__":
    main()
