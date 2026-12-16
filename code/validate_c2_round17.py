"""Offline checks of the GPT Round 17 corrections (2026-12-11). Never calls the API and never touches the live
log directory. Writes design/c2_round17_validation.md.

A. The pilot report runs when a comprehension response stays unparsed through both attempts, and shows its text.
B. verify_responses and load_records reject altered values, duplicates, foreign or mismatched records, the wrong
   model, and mid-file corruption, and tolerate only a partial final line.
C. The conditional-logit level-equivalent value is withheld when the bootstrap yields no finite interval.
"""
from __future__ import annotations
import json
import tempfile
from pathlib import Path

import numpy as np

import c2analysis as AN
import c2exec
import c2runner as R
import c2smoke_report as REP
import smrunner

ROOT = Path(__file__).resolve().parent.parent
LIVE = Path.home() / ".local" / "m2m-status-momentum"
NOSLEEP = dict(sleep=lambda s: None)
SMOKE = ROOT / "design" / "c2_smoke_manifest.jsonl"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))


def raises(fn, exc):
    try:
        fn()
    except exc as ex:
        return str(ex) or True
    except Exception as ex:          # a different exception is a failure of the check
        return None if not isinstance(ex, exc) else True
    return None


def lines_of(log):
    return [json.loads(l) for l in Path(log).read_text().splitlines() if l.strip()]


def rewrite(log, recs, tail=""):
    Path(log).write_text("".join(json.dumps(r) + "\n" for r in recs) + tail)


def main():
    live_before = sorted(str(p) for p in LIVE.glob("c2*/**/*")) if LIVE.exists() else []
    entries = AN.load_manifest(SMOKE)
    digest = smrunner.file_sha256(SMOKE)
    comp = next(e for e in R.entries_for("c2_smoke", None) if e["block"] == "K")
    bad_hash = c2exec.hashlib.sha256(c2exec.payload_bytes(c2exec.translate(comp["request"]))).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        # A. one comprehension item malformed on both attempts
        log = base / "a" / "responses.jsonl"
        t = R.MockTransport(agent=R.MockAgent(bad=lambda h: h == bad_hash))
        R.execute("c2_smoke", t, 0.25, log=log, **NOSLEEP)
        st = [r for r in lines_of(log) if r.get("kind") == "response" and r["id"] == comp["id"]]
        check("A: the comprehension item failed on both attempts in the log", len(st) == 2 and all(r["status"] != "ok" for r in st),
              str([r["status"] for r in st]))
        txt = None
        try:
            txt = REP.report(log.parent)
        except Exception as ex:
            check("A: pilot report runs with an unparsed comprehension response", False, f"{type(ex).__name__}: {ex}")
        if txt is not None:
            check("A: pilot report runs with an unparsed comprehension response", True)
            check("A: the report shows the failed item with its status and raw text",
                  comp["id"] in txt and "I cannot decide." in txt)
            check("A: the report states that log verification passed", "Log verification" in txt and "passed" in txt)
            ss = REP.score(entries, [r for r in lines_of(log) if r.get("kind") == "response"])
            n_cov = sum(len(v) for v in ss["toks"].values())
            n_k = sum(len(v) for v in ss["comp_toks"].values())
            check("D: the cost projection uses the coverage responses only (44), comprehension kept apart",
                  n_cov == 44 and n_k >= 30 and "5% re-ask allowance" in txt, f"{n_cov} coverage, {n_k} comprehension")

        # B. a clean log verifies, then each alteration is rejected
        clean = base / "b" / "responses.jsonl"
        R.execute("c2_smoke", R.MockTransport(), 0.25, log=clean, **NOSLEEP)
        recs = lines_of(clean)
        ver = AN.verify_responses(entries, recs, "c2_smoke", digest, c2exec.PINNED)
        check("B: a clean mock log verifies", ver["analyzed_responses"] == 74 and ver["requests_with_responses"] == 74, str(ver))
        ok = [i for i, r in enumerate(recs) if r.get("kind") == "response" and r["status"] == "ok"]
        choice_i = next(i for i in ok if isinstance(recs[i]["value"], str))

        def altered(fn):
            rr = json.loads(json.dumps(recs))
            fn(rr)
            return lambda: AN.verify_responses(entries, rr, "c2_smoke", digest, c2exec.PINNED)

        def change_value(rr):
            e = next(x for x in entries if x["id"] == rr[choice_i]["id"])
            rr[choice_i]["value"] = next(c for c in e["candidates"] if c != rr[choice_i]["value"])
        check("B: a recorded answer that the raw text does not support is rejected",
              raises(altered(change_value), AN.LogIntegrityError))
        check("B: a recorded status that the raw text does not support is rejected",
              raises(altered(lambda rr: rr[choice_i].update(status="no_choice", value=None)), AN.LogIntegrityError))
        check("B: a duplicate analyzed response for the same request and attempt is rejected",
              raises(altered(lambda rr: rr.append(dict(rr[choice_i]))), AN.LogIntegrityError))
        check("B: a response for a request outside the manifest is rejected",
              raises(altered(lambda rr: rr[choice_i].update(id="not-a-request")), AN.LogIntegrityError))
        check("B: a payload hash that does not match the request is rejected",
              raises(altered(lambda rr: rr[choice_i].update(payload_sha256="0" * 64)), AN.LogIntegrityError))
        check("B: a different manifest digest is rejected",
              raises(altered(lambda rr: rr[choice_i].update(manifest_sha256="0" * 64)), AN.LogIntegrityError))
        check("B: an analyzed response from another model is rejected",
              raises(altered(lambda rr: rr[choice_i].update(returned_model="gpt-4.1-mini")), AN.LogIntegrityError))
        check("B: a transport_failed record does not count as a duplicate",
              not raises(altered(lambda rr: rr.append(dict(rr[choice_i], status="transport_failed", value=None))),
                         AN.LogIntegrityError))
        dup_table = raises(lambda: AN.build_table(entries, [recs[choice_i], dict(recs[choice_i])]), AN.LogIntegrityError)
        check("B: build_table no longer lets a later duplicate replace an earlier one", dup_table)

        bad_mid = base / "c" / "responses.jsonl"
        bad_mid.parent.mkdir()
        rewrite(bad_mid, recs[:5])
        bad_mid.write_text(bad_mid.read_text() + "{not json\n" + "".join(json.dumps(r) + "\n" for r in recs[5:]))
        check("B: an unreadable line before the end of a log is rejected",
              raises(lambda: AN.load_records([bad_mid]), AN.LogIntegrityError))
        partial = base / "d" / "responses.jsonl"
        partial.parent.mkdir()
        rewrite(partial, recs, tail='{"kind": "response", "id": "trunc')
        got = AN.load_records([partial])
        check("B: only a partial final line is tolerated, and it is dropped", len(got) == len(recs), f"{len(got)} of {len(recs)}")

    # C. separated bootstrap: no finite interval, so no level-equivalent value
    real = AN.clogit
    calls = {"n": 0}

    def fake(X, y, ridge=0.0, iters=100):
        calls["n"] += 1
        k = X.shape[2]
        b = np.array([0.5, 0.4] + [0.0] * (k - 2))
        return b, np.full(k, 0.1), True, calls["n"] > 1        # full fit fine, every bootstrap fit separated

    AN.clogit = fake
    try:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 3, len(AN.F_NAMES)))
        out = AN.f_estimates(X, rng.integers(0, 3, 40), np.repeat(np.arange(10), 4), B=20, seed=1, label="F")
    finally:
        AN.clogit = real
    ex = out[-1]
    check("C: with no finite bootstrap interval the level-equivalent value is withheld",
          np.isnan(ex["value"]) and np.isnan(ex["lo95"]) and "not identified" in ex["note"], str(ex))
    check("C: the coefficient rows report the separated bootstrap replicates",
          all(r.get("boot_separated") == 20 for r in out[:-1]))
    calls["n"] = 0
    AN.clogit = lambda X, y, ridge=0.0, iters=100: (np.array([30.0, 20.0] + [0.0] * (X.shape[2] - 2)),
                                                    np.full(X.shape[2], np.nan), False, True)
    try:
        out2 = AN.f_estimates(X, rng.integers(0, 3, 40), np.repeat(np.arange(10), 4), B=20, seed=1, label="F")
    finally:
        AN.clogit = real
    check("C: a separated full fit withholds the level-equivalent value and marks every coefficient as not interpreted",
          np.isnan(out2[-1]["value"]) and all("not interpreted" in r["note"] for r in out2[:-1]), str(out2[-1]))

    live_after = sorted(str(p) for p in LIVE.glob("c2*/**/*")) if LIVE.exists() else []
    check("live log directory untouched", live_before == live_after)
    n_ok = sum(ok for _, ok, _ in results)
    lines = ["# C2 Round 17 corrections: offline validation", "", f"{n_ok}/{len(results)} checks passed.", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'} {name}" + (f"  [{d}]" if d and not ok else "") for name, ok, d in results]
    (ROOT / "design" / "c2_round17_validation.md").write_text("\n".join(lines) + "\n")
    for name, ok, d in results:
        print("PASS" if ok else "FAIL", name, f"[{d}]" if d and not ok else "")
    print(f"{n_ok}/{len(results)}")


if __name__ == "__main__":
    main()
