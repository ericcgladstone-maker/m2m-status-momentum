"""Synthetic validation of c2analysis.py (r4, 2026-12-11). Offline. Writes design/c2_analysis_validation.md.

Synthetic response logs are generated from behaviors with known properties, written as JSONL in
the format c2exec writes, and passed through the full pipeline (load -> build_table -> analyze).
Point estimates are also recomputed by a separate plain-Python path that does not use the
pipeline's table or bootstrap code.
"""
from __future__ import annotations
import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np

import c2analysis as AN
import c2histories as H

ROOT = Path(__file__).resolve().parent.parent
ENTRIES = AN.load_manifest(ROOT / "design" / "c2_manifest.jsonl")
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))


def write_log(path: Path, behavior, seed=0):
    """behavior(entry, rng) -> ('ok', value) | ('fail', status) | ('retry_ok', value) | None (not run)."""
    rng = random.Random(seed)
    lines = []
    for e in ENTRIES:
        b = behavior(e, rng)
        if b is None:
            continue
        base = dict(kind="response", id=e["id"], block=e["block"], usage={"prompt_tokens": 900, "completion_tokens": 500},
                    cost=0.00116, finish_reason="stop", text="synthetic")
        if b[0] == "ok":
            lines.append({**base, "retry": 0, "status": "ok", "value": b[1]})
        elif b[0] == "retry_ok":
            lines.append({**base, "retry": 0, "status": "no_choice", "value": None})
            lines.append({**base, "retry": 1, "status": "ok", "value": b[1]})
        else:
            lines.append({**base, "retry": 0, "status": b[1], "value": None})
            lines.append({**base, "retry": 1, "status": b[1], "value": None})
    # noise the pipeline must ignore: a transport failure and a model mismatch for the first entry
    lines.insert(0, dict(kind="response", id=ENTRIES[0]["id"], retry=0, status="transport_failed", value=None))
    lines.insert(0, dict(kind="response", id=ENTRIES[0]["id"], retry=0, status="model_mismatch", value="ZZ"))
    lines.append(dict(kind="attempt", id=ENTRIES[0]["id"]))
    path.write_text("".join(json.dumps(l) + "\n" for l in lines))


def label_of(e, role):
    return next(l for l, r in e["roles"].items() if r == role)


def forecast_value(e, fU, fD):
    return {label_of(e, "U"): fU, label_of(e, "D"): fD}


def run(behavior, B=499, seed=0, f_boot=99):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "responses_shard0of1.jsonl"
        write_log(p, behavior, seed)
        df = AN.build_table(ENTRIES, AN.load_responses([p]))
        return AN.analyze(df, ENTRIES, B=B, f_boot=f_boot), df


def m(res, key):
    r = res["main"].set_index("estimate").loc[key]
    return r


Phi = lambda x: .5 * (1 + math.erf(x / math.sqrt(2)))


def main():
    # 1. always choose the Up role; forecasts Up = C + 5, Down = C - 5; F: always the highest level, Up preferred
    def up(e, rng):
        if e["response_type"] == "forecast":
            return ("ok", forecast_value(e, e["C"] + 5, e["C"] - 5))
        roles = e["roles"]
        if e["block"] == "F":
            best = max(roles, key=lambda l: (int(roles[l][1:]), {"U": 2, "S": 1, "D": 0}[roles[l][0]]))
            return ("ok", best)
        if "U" in roles.values():
            return ("ok", label_of(e, "U"))
        return ("ok", e["candidates"][0])
    res, df = run(up)
    vals = [m(res, f"A {c}: P(Up) - .5") for c in AN.CELLS]
    check("degenerate Up: every A cell is exactly +.5 with a zero-width interval",
          all(abs(v.value - .5) < 1e-12 and v.lo95 == v.hi95 == .5 for v in vals))
    check("degenerate Up: interaction, record, decision, displacement contrasts exactly 0",
          all(abs(m(res, k).value) < 1e-12 for k in ["A S0: record x decision interaction",
                                                      "A S0: record contrast (REP - PERF), averaged over decisions",
                                                      "S0: displacement contrast (late - early), averaged over cells"]))
    sh = res["shares_BD"].set_index("estimate")
    check("degenerate Up: B and D share Up exactly 1", all(sh.loc[k, "value"] == 1 for k in sh.index if k.endswith("share U")))
    fc = res["forecast"].set_index("estimate")
    check("forecast: gap exactly 10 points and Up forecast exactly level + 5 in every cell",
          all(abs(fc.loc[f"G {c}: forecast Up - forecast Down (points)", "value"] - 10) < 1e-12 for c in ("PERF-S0", "REP-S1"))
          and abs(fc.loc["G PERF-S0: forecast Up - shared mean and end level", "value"] - 5) < 1e-12)
    tr = res["tradeoff"].set_index("estimate")
    check("trade-off with a deterministic rule: separation flagged, no crash",
          bool(tr.loc["pooled beta_level_per_point", "separated"]))
    check("ignored records: transport_failed and model_mismatch records do not enter the table",
          df.loc[df["id"] == ENTRIES[0]["id"], "status"].iloc[0] == "ok")

    # 2. always choose the first displayed option
    res, df = run(lambda e, rng: ("ok", forecast_value(e, 70, 70)) if e["response_type"] == "forecast" else ("ok", e["candidates"][0]))
    check("first position only: every A cell exactly 0 (orders balanced within core)",
          all(abs(m(res, f"A {c}: P(Up) - .5").value) < 1e-12 for c in AN.CELLS))
    h = res["heterogeneity"]
    check("first position only: every core is split by order", (h["split"] == 1).all())
    pos = res["position"]
    check("first position only: position-1 share is 1 in every arm",
          (pos[pos["position"] == 1]["share"] == 1).all())
    cal = res["calibration"].set_index("estimate")
    check("first position only: calibration first-position share is 1",
          all(cal.loc[k, "value"] == 1 for k in cal.index if "first displayed" in k))

    # 3. known heterogeneous behavior: P(Up | core, cell) = Phi(mu_cell + u_core), position bias, wording effect
    mu = {c: v for c, v in zip(AN.CELLS, [0.0, .25, .25, .55, 0, .1, .1, .3])}
    u = {f"h{k:03d}": np.random.default_rng(k).normal(0, 1.0) for k in range(288)}
    wfx = {"W1": -.15, "W2": 0, "W3": .15}

    def pU(e):
        return Phi(mu[f"{e['record']}-{e['decision']}-{e['disclosure']}"] + u[e["pair_id"]] + wfx[e["wording"]]
                   + (.3 if e["display_order"][0] == "U" else -.3))

    def hetero(e, rng):
        if e["response_type"] == "forecast":
            return ("ok", forecast_value(e, e["C"] + 2, e["C"] - 1))
        if e["block"] in ("A", "C", "B") and "U" in e["roles"].values():
            if e["block"] == "B":
                return ("ok", label_of(e, rng.choice("UUDS")))
            return ("ok", label_of(e, "U" if rng.random() < pU(e) else "D"))
        return ("ok", rng.choice(e["candidates"]))
    res, df = run(hetero, B=999, seed=11)
    # independent point estimate, plain Python, directly from the synthetic log rows
    cell = "REP-ASSIGN-S0"
    per_core = {}
    for e, (_, row) in zip(ENTRIES, df.iterrows()):
        assert e["id"] == row["id"]
        if e["block"] == "A" and f"{e['record']}-{e['decision']}-{e['disclosure']}" == cell:
            per_core.setdefault(e["pair_id"], []).append(1.0 if e["roles"][row["label"]] == "U" else 0.0)
    indep = sum(sum(v) / len(v) for v in per_core.values()) / len(per_core) - .5
    check("independent recomputation: A cell point estimate matches a plain-Python core-mean calculation",
          abs(indep - m(res, f"A {cell}: P(Up) - .5").value) < 1e-12, f"{indep:.4f}")
    truth = {c: np.mean([.5 * (Phi(mu[c] + u[k] + wfx[w] + .3) + Phi(mu[c] + u[k] + wfx[w] - .3))
                         for k, w in {e["pair_id"]: e["wording"] for e in ENTRIES if e["block"] == "A"}.items()]) - .5
             for c in AN.CELLS}
    z = [(m(res, f"A {c}: P(Up) - .5").value - truth[c]) / m(res, f"A {c}: P(Up) - .5").se for c in AN.CELLS]
    check("known behavior: every cell estimate within 3.5 SE of the realized-core truth", max(map(abs, z)) < 3.5,
          f"max |z| = {max(map(abs, z)):.2f}")
    I_true = (truth["REP-ASSIGN-S0"] - truth["REP-RELY-S0"]) - (truth["PERF-ASSIGN-S0"] - truth["PERF-RELY-S0"])
    Ir = m(res, "A S0: record x decision interaction")
    check("known behavior: interaction estimate within 3.5 SE of its truth", abs(Ir.value - I_true) < 3.5 * Ir.se,
          f"est {Ir.value:.3f}, truth {I_true:.3f}, se {Ir.se:.3f}")
    het = res["heterogeneity"].set_index("cell")
    check("known behavior: position bias produces split cores", het.loc["PERF-RELY-S0", "split"] > .1)
    sh = res["shares_BD"].set_index("estimate")
    check("known behavior: B share Up near .5 (synthetic rate), shares sum to 1",
          abs(sh.loc["B PERF-RELY-S0: share U", "value"] - .5) < .12
          and abs(sum(sh.loc[f"B PERF-RELY-S0: share {r}", "value"] for r in "UDS") - 1) < 1e-12)
    ww = res["wording_wald"].set_index("cell")
    check("known behavior: wording spread recovered in direction (W3 above W1)",
          m(res, f"A {cell} W3: P(Up) - .5").value > m(res, f"A {cell} W1: P(Up) - .5").value, f"spread {ww.loc[cell, 'spread']:.3f}")

    # 4. coverage of the bootstrap interval over repeated synthetic datasets (cores held fixed)
    cover, n_rep = 0, 60
    c = "PERF-ASSIGN-S0"
    for s in range(n_rep):
        r, _ = run(hetero, B=199, seed=100 + s, f_boot=0)
        x = m(r, f"A {c}: P(Up) - .5")
        cover += x.lo95 <= truth[c] <= x.hi95
    check("bootstrap: 95% interval covers the truth in at least 88% of 60 synthetic datasets", cover / n_rep >= .88,
          f"{cover}/{n_rep}")

    # 5. missingness and re-asks
    def missing(e, rng):
        x = rng.random()
        if e["response_type"] == "forecast":
            return ("ok", forecast_value(e, 70, 70))
        lab = label_of(e, "U") if "U" in e["roles"].values() and rng.random() < .7 else e["candidates"][-1]
        if x < .08:
            return ("fail", "no_choice")
        if x < .13:
            return ("retry_ok", lab)
        if x < .15:
            return None
        return ("ok", lab)
    res, df = run(missing, seed=5)
    ma = res["missing_A"].set_index("cell")
    r0 = ma.loc["PERF-RELY-S0"]
    a = df[(df["arm"] == "A") & (df["cell"] == "PERF-RELY-S0")]
    check("missing: counts of missing and re-ask recoveries match the synthetic log",
          r0.missing == int(a["role"].isna().sum()) and r0.recovered_by_reask == int((a["retry_used"] == 1).sum())
          and r0.N == 576)
    check("missing: worst-case bounds bracket the complete-case estimate",
          all(ma.loc[c, "bound_low"] <= ma.loc[c, "complete_case"] + 1e-9 <= ma.loc[c, "bound_high"] + 2e-9 for c in AN.CELLS))
    check("missing: unrun requests reported as not_run, failures keep their parser status",
          set(df["status"]) >= {"ok", "no_choice", "not_run"})

    # 6. a cell with no data at all
    res, _ = run(lambda e, rng: None if e.get("record") == "REP" and e.get("decision") == "ASSIGN" and e.get("disclosure") == "S1"
                 else (("ok", forecast_value(e, 70, 70)) if e["response_type"] == "forecast" else ("ok", e["candidates"][0])))
    check("empty cell: estimate is missing, other cells unaffected, no crash",
          math.isnan(m(res, "A REP-ASSIGN-S1: P(Up) - .5").value) and m(res, "A PERF-RELY-S0: P(Up) - .5").value == 0)

    # 7. conditional logit recovers known coefficients (stacked replicates for precision)
    beta = np.array([.12, .5, .2, -.1, -.2])
    tris = [e for e in ENTRIES if e["block"] == "F"]
    rng = np.random.default_rng(3)
    X, y = [], []
    for _ in range(40):
        for e in tris:
            alts = []
            for pos, lab in enumerate(e["candidates"]):
                L, d, s = AN.TYPE_ATTR[e["roles"][lab]]
                alts.append([L - 75, d, s, pos == 1, pos == 2])
            alts = np.array(alts, float)
            v = alts @ beta
            p = np.exp(v - v.max())
            p /= p.sum()
            X.append(alts)
            y.append(rng.choice(3, p=p))
    b, se, conv, sep = AN.clogit(np.array(X), np.array(y))
    zs = (b - beta) / se
    check("conditional logit: recovers known coefficients within 3.5 SE (28,800 synthetic choice sets)",
          conv and not sep and np.max(np.abs(zs)) < 3.5, " ".join(f"{v:.3f}" for v in b))
    check("conditional logit: exchange rate 2*beta_D/beta_L recovered", abs(2 * b[1] / b[0] - 2 * beta[1] / beta[0]) < 1.5,
          f"{2 * b[1] / b[0]:.2f} vs {2 * beta[1] / beta[0]:.2f}")

    n_ok = sum(ok for _, ok, _ in results)
    out = ["# C2 analysis validation (r4, 2026-12-11)", "",
           f"{n_ok} of {len(results)} checks pass. Synthetic data, full pipeline from JSONL logs.", "",
           "| Check | Result | Detail |", "|---|---|---|"]
    out += [f"| {n} | {'pass' if ok else 'FAIL'} | {d} |" for n, ok, d in results]
    (ROOT / "design" / "c2_analysis_validation.md").write_text("\n".join(out) + "\n")
    for n, ok, d in results:
        print(("PASS " if ok else "FAIL ") + n + (f"  [{d}]" if d else ""))
    print(f"{n_ok}/{len(results)}")


if __name__ == "__main__":
    main()
