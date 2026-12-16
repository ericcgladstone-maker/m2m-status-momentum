"""C2F analysis (2026-12-11), descriptive, per the analysis plan in the C2F design document.

    python3 c2f_analysis.py      reads data/c2f/responses.jsonl, writes analysis/c2f/*.csv and prints tables

Choice of X = the record whose final move rises into the shared value (cue pairs). Gradient choice of D =
the record with later high values (C2's "Down"). Intervals are 95% percentile bootstraps over pairs
(cue cells) or cores (gradient), 4,000 draws, seed 1.
"""
from __future__ import annotations
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "c2f"
B = 4000


def final_records(path: Path) -> dict:
    best = {}
    for l in path.read_text().splitlines():
        r = json.loads(l)
        if r["kind"] != "response":
            continue
        if r["id"] not in best or r["retry"] > best[r["id"]]["retry"] or (r["status"] == "ok" and best[r["id"]]["status"] != "ok"):
            best[r["id"]] = r
    return best


def load() -> pd.DataFrame:
    man = [json.loads(l) for l in (ROOT / "design" / "c2f_manifest.jsonl").read_text().splitlines()]
    fin = final_records(ROOT / "data" / "c2f" / "responses.jsonl")
    rows = []
    for e in man:
        r = fin.get(e["id"])
        v = r["value"] if r and r["status"] == "ok" else None
        role = e["roles"].get(v) if v else None
        rows.append(dict(id=e["id"], arm=e["block"], record=e["record"], wording=e["wording"], pair=e["pair_id"],
                         cell=e.get("cue_cell"), offset=e.get("offset"), core=e.get("c2_pair_id"),
                         first_role=e["display_order"][0], role=role, status=r["status"] if r else "missing",
                         text=r["text"] if r else None, **(e.get("cues") or {})))
    return pd.DataFrame(rows)


def boot(df, col, cluster, rng):
    g = df.groupby(cluster)[col].agg(["sum", "count"])
    s, n = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(g), size=(B, len(g)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return df[col].mean(), np.percentile(est, 2.5), np.percentile(est, 97.5)


def pattern(g, target):
    s = (g.role == target).sum()
    if s == 2:
        return "target_both"
    if s == 0:
        return "other_both"
    return "first_both" if (g.role == g.first_role).all() else "second_both"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    print("status:", df.status.value_counts().to_dict())
    ok = df[df.status == "ok"].copy()
    rng = np.random.default_rng(1)

    Q = ok[ok.arm == "Q"].copy()
    Q["X"] = (Q.role == "X").astype(int)
    Q["first"] = (Q.role == Q.first_role).astype(int)
    rows = []
    for (cell, rec), g in list(Q.groupby(["cell", "record"])) + [((c, "both"), g) for c, g in Q.groupby("cell")]:
        m, lo, hi = boot(g, "X", "pair", rng)
        pats = g.groupby(["pair", "record"]).apply(pattern, target="X").value_counts(normalize=True)
        rows.append(dict(cell=cell, record=rec, n=len(g), pX=m, lo=lo, hi=hi, p_first=g["first"].mean(),
                         pX_when_X_first=g[g.first_role == "X"].X.mean(), pX_when_Y_first=g[g.first_role == "Y"].X.mean(),
                         **{k: pats.get(k, 0.0) for k in ("target_both", "other_both", "first_both", "second_both")}))
    cells = pd.DataFrame(rows)
    cells.to_csv(OUT / "cue_cells.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(cells.round(3).to_string(index=False))

    # differences from N, pair-clustered
    diffs = []
    for rec in ("PERF", "REP", "both"):
        base = Q if rec == "both" else Q[Q.record == rec]
        n = base[base.cell == "N"]
        for cell in sorted(set(Q.cell) - {"N"}):
            c = base[base.cell == cell]
            gc, gn = c.groupby("pair").X.mean().values, n.groupby("pair").X.mean().values
            est = [rng.choice(gc, len(gc)).mean() - rng.choice(gn, len(gn)).mean() for _ in range(B)]
            diffs.append(dict(record=rec, cell=cell, minus_N=c.X.mean() - n.X.mean(),
                              lo=np.percentile(est, 2.5), hi=np.percentile(est, 97.5)))
    D = pd.DataFrame(diffs)
    D.to_csv(OUT / "cue_cells_minus_N.csv", index=False)
    print(D.round(3).to_string(index=False))

    Q["firstX"] = (Q.first_role == "X").astype(int)
    m = smf.logit("X ~ dslope + dpeak + dlast3 + C(record) + firstX", Q).fit(disp=0)
    pd.DataFrame(dict(coef=m.params, se=m.bse)).to_csv(OUT / "cue_logit.csv")
    print(pd.DataFrame(dict(coef=m.params, se=m.bse)).round(3))

    R = ok[ok.arm == "R"].copy()
    R["D"] = (R.role == "D").astype(int)
    R["first"] = (R.role == R.first_role).astype(int)
    rows = []
    for (k, rec), g in list(R.groupby(["offset", "record"])) + [((k, "both"), g) for k, g in R.groupby("offset")]:
        mm, lo, hi = boot(g, "D", "core", rng)
        pats = g.groupby(["pair", "record"]).apply(pattern, target="D").value_counts(normalize=True)
        rows.append(dict(offset=k, record=rec, n=len(g), pD=mm, lo=lo, hi=hi, p_first=g["first"].mean(),
                         **{kk: pats.get(kk, 0.0) for kk in ("target_both", "other_both", "first_both", "second_both")}))
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "gradient.csv", index=False)
    print(G.round(3).to_string(index=False))

    # C2 comparison on the same cores: arm A (offset 0) and arm C (offset 3), ASSIGN-S0
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    from c2explore_data import load as c2load
    c2, _, _ = c2load()
    cores = set(R.core)
    c2 = c2[(c2.decision == "ASSIGN") & (c2.disclosure == "S0") & c2.arm.isin(["A", "C"]) & c2.pair_id.isin(cores)]
    comp = []
    for (arm, rec), g in c2.groupby(["arm", "record"]):
        k = 0 if arm == "A" else 3
        f = R[(R.offset == k) & (R.record == rec)]
        a = g.assign(D=(g.role == "D").astype(int)).set_index(["pair_id", "first_role"]).D
        b = f.set_index(["core", "first_role"]).D
        j = pd.concat([a.rename("c2"), b.rename("c2f")], axis=1).dropna()
        comp.append(dict(offset=k, record=rec, c2_pD=a.mean(), c2f_pD=b.mean(), same_choice=(j.c2 == j.c2f).mean(), n=len(j)))
    C = pd.DataFrame(comp)
    C.to_csv(OUT / "gradient_vs_c2.csv", index=False)
    print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
