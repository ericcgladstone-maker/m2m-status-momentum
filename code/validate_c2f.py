"""Offline validation of the C2 follow-up (C2F) design, 2026-12-11. Never calls an API.

    python3 validate_c2f.py      prints PASS/FAIL per check and writes design/c2f_validation.md

The stimulus checks re-derive every cue from the rendered prompt text with code written separately
from c2f_stimuli (plain-Python least squares, own table parser, own cell rules).
"""
from __future__ import annotations
import json
import re
import tempfile
from pathlib import Path

import c2exec
import c2f_design
import c2f_runner
import c2f_stimuli as S
import c2prompts as P
import c2runner

ROOT = Path(__file__).resolve().parent.parent
RES = []


def check(name, ok, detail=""):
    RES.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def table(txt):
    return {m.group(1): [int(v) for v in m.group(2).split("|")]
            for m in re.finditer(r"^([A-Z]{2}) \|(.*)$", txt, re.M)}


def ols(y):
    n = len(y); tb = (n - 1) / 2; yb = sum(y) / n
    return sum((t - tb) * (v - yb) for t, v in enumerate(y)) / sum((t - tb) ** 2 for t in range(n))


def peak(y):
    return y.index(max(y)) + 1


def own_rules(ds, dp, dl, dt):
    return {"AY": ds <= -1.0 and dp <= -3 and dl <= -3.3, "AX": ds >= 1.0 and dp >= 3 and dl >= 3.3,
            "N": abs(ds) <= 0.1 and dp == 0 and dt == 0 and abs(dl) < 0.1,
            "T": 0.4 <= ds <= 0.8 and dp == 0 and dl <= -1.6, "W": dl >= 3.3 and abs(ds) <= 0.15 and dp == 0,
            "PX": dp >= 2 and abs(ds) <= 0.15 and abs(dl) <= 1.7, "PY": dp <= -2 and abs(ds) <= 0.15 and abs(dl) <= 1.7}


def main():
    E = c2f_design.build()
    disk = [json.loads(l) for l in (ROOT / "design" / "c2f_manifest.jsonl").read_text().splitlines()]
    check("manifest on disk equals a fresh build (determinism)", E == disk)
    check("720 requests, ids unique", len(E) == 720 and len({e["id"] for e in E}) == 720)
    hashes = {P.request_hash(e["request"]) for e in E}
    check("request bodies unique", len(hashes) == 720)
    check("model pinned and template is C2's", all(e["request"]["model"] == c2exec.PINNED and
          e["request"]["template_version"] == P.TEMPLATE_VERSION for e in E))
    check("no forbidden terms in any prompt", not any(P.forbidden_terms(e["request"]["messages"][1]["content"]) for e in E))
    check("all ASSIGN, S0", all(e["decision"] == "ASSIGN" and e["disclosure"] == "S0" for e in E))

    # prompt identity with C2: same text after the table is swapped
    c2 = {}
    for l in (ROOT / "design" / "c2_manifest.jsonl").open():
        e = json.loads(l)
        if e["block"] == "A" and e["decision"] == "ASSIGN" and e["disclosure"] == "S0":
            c2.setdefault((e["record"], e["wording"]), e["request"]["messages"][1]["content"])
    strip = lambda s: re.sub(r"^Agent \|.*?(?=\n\n)", "<TABLE>", s, flags=re.S | re.M)
    check("prompt text identical to C2 outside the table",
          all(strip(e["request"]["messages"][1]["content"]) == strip(c2[(e["record"], e["wording"])]) for e in E))

    # cue pairs, re-derived from text
    bad, cells, pairs = [], {}, {}
    for e in (e for e in E if e["block"] == "Q"):
        T = table(e["request"]["messages"][1]["content"])
        a, b = list(T)
        x, y = (a, b) if T[a][9] < T[a][10] else (b, a)
        X, Y = T[x], T[y]
        if e["roles"][x] != "X" or not (X[9] < X[10] and Y[9] > Y[10]):
            bad.append((e["id"], "final move"))
        if sorted(X) != sorted(Y) or X[0] != X[-1] or X[:4] != [X[0]] * 4 or Y[:4] != [Y[0]] * 4 or Y[-1] != X[-1]:
            bad.append((e["id"], "values/shape"))
        ds, dp = ols(X) - ols(Y), peak(X) - peak(Y)
        dl, dt = (sum(X[-3:]) - sum(Y[-3:])) / 3, X.index(min(X)) - Y.index(min(Y))
        if not own_rules(ds, dp, dl, dt)[e["cue_cell"]]:
            bad.append((e["id"], "cell rule"))
        if abs(ds - e["cues"]["dslope"]) > 1e-3 or abs(dl - e["cues"]["dlast3"]) > 1e-3:
            bad.append((e["id"], "cue mismatch"))
        cells.setdefault(e["cue_cell"], set()).add(e["pair_id"])
        pairs.setdefault((e["pair_id"], e["record"]), []).append(tuple(e["display_order"]))
    check("cue pairs: final move, equal values, cell rules, recorded cues (independent re-derivation)", not bad, str(bad[:3]))
    check("7 cells x 12 pairs", len(cells) == 7 and all(len(v) == 12 for v in cells.values()))
    check("each pair x record shown in both orders", all(sorted(v) == [("X", "Y"), ("Y", "X")] for v in pairs.values()))
    stim = S.select_cue_pairs(c2f_design.SEED)
    check("generator invariants (check_cue_pair)", not any(S.check_cue_pair(p) for p in stim))
    used = [(tuple(p["mags"]), tuple(v - p["C"] for v in p[r][4:10])) for p in stim for r in ("X", "Y")]
    check("no record permutation reused", len(used) == len(set(used)))
    wb = {}
    for e in E:
        if e["block"] == "Q" and e["record"] == "PERF" and e["display_order"] == ["X", "Y"]:
            wb.setdefault(e["cue_cell"], []).append(e["wording"])
    check("wording 4/4/4 in every cell", all(sorted(v) == ["W1"] * 4 + ["W2"] * 4 + ["W3"] * 4 for v in wb.values()))

    # gradient
    c2v = {}
    for l in (ROOT / "design" / "c2_manifest.jsonl").open():
        e = json.loads(l)
        if e["block"] in "AC" and e["record"] == "PERF" and e["decision"] == "RELY" and e["disclosure"] == "S0":
            T = table(e["request"]["messages"][1]["content"])
            c2v[(e["block"], e["pair_id"])] = {e["roles"][k]: v for k, v in T.items()}
    gbad, slopes = [], {}
    for e in (e for e in E if e["block"] == "R"):
        T = table(e["request"]["messages"][1]["content"])
        R = {e["roles"][k]: v for k, v in T.items()}
        U, D, k, C = R["U"], R["D"], e["offset"], e["C"]
        if sorted(U) != sorted(D) or U[0] != C or U[-1] != C or any(2 * C - u != d for u, d in zip(U, D)):
            gbad.append((e["id"], "mirror/endpoints"))
        if k and (U[-k:] != [C] * k):
            gbad.append((e["id"], "plateau"))
        slopes.setdefault(e["c2_pair_id"], set()).add(round(ols(D) - ols(U), 9))
        if k == 0 and c2v.get(("A", e["c2_pair_id"])) != R:
            gbad.append((e["id"], "offset 0 differs from C2 arm A"))
        if k == 3 and c2v.get(("C", e["c2_pair_id"])) != R:
            gbad.append((e["id"], "offset 3 differs from C2 arm C"))
    check("gradient: mirror, plateaus, offsets 0 and 3 equal C2 arms A and C", not gbad, str(gbad[:3]))
    check("gradient: slope difference identical at every offset", all(len(v) == 1 for v in slopes.values()))
    check("gradient: 24 cores x 4 offsets", len(slopes) == 24 and
          len({(e["c2_pair_id"], e["offset"]) for e in E if e["block"] == "R"}) == 96)

    # runner, offline
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "c2f" / "responses.jsonl"
        tr = c2runner.MockTransport()
        spent = c2f_runner.execute(tr, 1.00, log, sleep=lambda s: None)
        recs = [json.loads(l) for l in log.read_text().splitlines()]
        ok = [r for r in recs if r["kind"] == "response" and r["status"] == "ok"]
        check("mock run: 720 parsed responses, one call each", len(ok) == 720 and len(tr.calls) == 720, f"nominal ${spent:.3f}")
        start = [r for r in recs if r["kind"] == "run_start"][0]
        check("provenance hashes include the C2F sources", {"c2f_runner.py", "c2f_design.py", "c2f_stimuli.py"} <= set(start["sources"]))
        tr2 = c2runner.MockTransport()
        c2f_runner.execute(tr2, 1.00, log, sleep=lambda s: None)
        check("resume makes no new calls", len(tr2.calls) == 0)
    with tempfile.TemporaryDirectory() as d:
        try:
            c2f_runner.execute(c2runner.MockTransport(), 0.02, Path(d) / "r.jsonl", sleep=lambda s: None)
            check("budget stop", False)
        except c2exec.BudgetExceeded:
            check("budget stop raises before exceeding a $0.02 budget", True)
    try:
        c2f_runner.execute(c2runner.MockTransport(), 1.50, Path("/nonexistent/x.jsonl"))
        check("ceiling refusal", False)
    except SystemExit:
        check("budget above the $1.00 ceiling refused", True)

    out = ["# C2F offline validation (2026-12-11)", "", "Generated by `code/validate_c2f.py`. No API calls.", ""]
    out += [f"- {'PASS' if ok else 'FAIL'}: {n}" + (f" ({d})" if d else "") for n, ok, d in RES]
    (ROOT / "design" / "c2f_validation.md").write_text("\n".join(out) + "\n")
    print(f"{sum(ok for _, ok, _ in RES)}/{len(RES)} passed")


if __name__ == "__main__":
    main()
