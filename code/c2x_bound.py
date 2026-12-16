"""C2X: the bound |PE| <= 2 min{P, 1 - P} and what it implies for contingent presentation dependence.

Existing data only. No API calls. Written 2026-12-13 in response to GPT's measurement point.

1. Observed decomposition. With one response per display order, every paired history falls into one of four
   patterns: r1 chosen in both orders (content-consistent for r1), r2 chosen in both (content-consistent for r2),
   first-listed chosen in both (fb), second-listed chosen in both (sb). PE = fb - sb and P(r1) = tb + (fb + sb)/2,
   so |PE| <= fb + sb = 1 - (share content-consistent) <= 2 min{P, 1 - P}. The script reports these shares by
   configuration.
2. Constant-position-weight benchmark. The slope and recency-weighted probits (c2_joint_models) have one
   position coefficient gamma per configuration and record type, the same in every history. They are fitted
   on the differentiated histories only (MA, R, AY, AX, T, W), as for F7. Their predictions for strongly
   differentiated histories, N, and E show what a constant position weight implies once content sensitivity is
   taken into account. Departures indicate that position dependence is not explained by a constant weight
   combined with the fitted content term. They do not by themselves locate the cause.
3. Luna: gamma under reasoning off and on, with a cluster bootstrap over histories for the difference.

Outputs: analysis/c2x/bound_decomposition.csv, bound_model_benchmark.csv, bound_luna_gamma.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
import c2x_analysis as A          # noqa: E402
import c2_joint_models as J       # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "analysis" / "c2x"
CONFIGS = ["gpt41mini", "qwen25_7b", "luna_none", "luna_medium", "sol62_medium", "astra62_medium",
           "haiku55_off", "sonnet55_off", "gemini38flash"]


def group_of(df, tert):
    g = np.where(df.cell == "E", "E", np.where(df.cell == "N", "N", ""))
    strong = (df.component == "MA") & (df.hid.map(tert) == 3)
    return np.where(strong, "strong", g)


def observed(df):
    rows = []
    for grp in ("strong", "N"):
        d = df[(df.grp == grp) & df.y.notna()]
        pats = []
        for h, g in d.groupby("hid"):
            if set(g.s) != {1, -1}:
                continue
            yf, ys = g[g.s == 1].y.iloc[0], g[g.s == -1].y.iloc[0]
            pats.append(dict(tb=yf and ys, ob=(not yf) and (not ys), fb=yf and not ys, sb=(not yf) and ys,
                             P=(yf + ys) / 2))
        p = pd.DataFrame(pats).astype(float)
        P = p.P.mean()
        rows.append(dict(group=grp, histories=len(p), P_r1=P, content_consistent=p.tb.mean() + p.ob.mean(),
                         first_both=p.fb.mean(), second_both=p.sb.mean(), PE=p.fb.mean() - p.sb.mean(),
                         bound_2min=2 * min(P, 1 - P)))
    e = df[(df.grp == "E") & df["first"].notna()]
    f = e["first"].mean()
    rows.append(dict(group="E", histories=len(e), P_r1=np.nan, content_consistent=0.0, first_both=np.nan,
                     second_both=np.nan, PE=2 * f - 1, bound_2min=1.0))
    return rows


def benchmark(df, rec, model):
    tr = df[(df.record == rec) & ~df.cell.isin(["E", "N"]) & (df.component != "RP") & df.y.notna()].copy()
    tr = tr.reset_index(drop=True)
    tr["y"] = tr.y.astype(int)
    tr["ds"], tr["sub"] = tr.component, tr.cell
    r = J.fit(model, tr)
    th = r.x
    out = dict(record=rec, model=model, **J.params(model, th), nll=r.fun)
    for grp in ("strong", "N"):
        d = df[(df.record == rec) & (df.grp == grp) & df.y.notna()].copy().reset_index(drop=True)
        d["y"] = d.y.astype(int)
        d["ds"], d["sub"] = d.component, d.cell
        J._DX.clear()
        pr = J.predict(model, th, d).dropna(subset=["pred_fb"])
        out[f"pred_PE_{grp}"] = float((pr.pred_fb - pr.pred_sb).mean())
        out[f"obs_PE_{grp}"] = float((pr.obs_fb - pr.obs_sb).mean())
        out[f"pred_P_{grp}"] = float(pr.pred_p.mean())
        out[f"obs_P_{grp}"] = float(pr.obs_p.mean())
    u = np.exp(th[2]) * J.GH_X
    out["pred_first_E"] = float(J.GH_W @ norm.cdf(th[1] + u))
    e = df[(df.record == rec) & (df.grp == "E") & df["first"].notna()]
    out["obs_first_E"] = float(e["first"].mean())
    J._DX.clear()
    return out


def main():
    man = A.manifest()
    M = A.meta(man)
    tert = dict(zip(M.hid, M.tert))
    dec, bench = [], []
    data = {}
    for cfg in CONFIGS:
        df = A.request_rows(cfg, man)
        df = df[df.component != "RP"].copy()
        df["grp"] = group_of(df, tert)
        data[cfg] = df
        for r in observed(df):
            dec.append(dict(config=cfg, **r))
        for rec in ("PERF", "REP"):
            for model in ("slope", "rw"):
                bench.append(dict(config=cfg, **benchmark(df, rec, model)))
        print(cfg, "done", flush=True)
    D, B = pd.DataFrame(dec), pd.DataFrame(bench)
    D.to_csv(OUT / "bound_decomposition.csv", index=False)
    B.to_csv(OUT / "bound_model_benchmark.csv", index=False)

    # Luna gamma: paired cluster bootstrap. Each draw resamples histories within component and refits both
    # configurations on the same resampled histories.
    rng = np.random.default_rng(20261213)
    rows = []
    reps = 200
    for rec in ("PERF", "REP"):
        a = data["luna_none"]
        b = data["luna_medium"]
        tra = a[(a.record == rec) & ~a.cell.isin(["E", "N"]) & a.y.notna()].copy()
        trb = b[(b.record == rec) & ~b.cell.isin(["E", "N"]) & b.y.notna()].copy()
        tra["y"], trb["y"] = tra.y.astype(int), trb.y.astype(int)
        strata = tra.groupby("hid").component.first()
        g0, g1 = J.fit("slope", tra).x[1], J.fit("slope", trb).x[1]
        diffs = []
        for _ in range(reps):
            pick = np.concatenate([rng.choice(strata[strata == c].index.values, (strata == c).sum())
                                   for c in strata.unique()])
            ga = []
            for tr in (tra, trb):
                parts = [tr[tr.hid == h].assign(hid=f"{h}#{i}") for i, h in enumerate(pick)]
                ga.append(J.fit("slope", pd.concat(parts, ignore_index=True)).x[1])
            diffs.append(ga[1] - ga[0])
        diffs = np.array(diffs)
        rows.append(dict(record=rec, gamma_none=g0, gamma_medium=g1, diff=g1 - g0,
                         lo=np.percentile(diffs, 2.5), hi=np.percentile(diffs, 97.5), reps=reps))
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "bound_luna_gamma.csv", index=False)
    pd.set_option("display.width", 220)
    print(D.round(3).to_string(index=False))
    print(B[["config", "record", "model", "beta", "gamma", "sigma", "pred_PE_strong", "obs_PE_strong",
             "pred_PE_N", "obs_PE_N", "pred_first_E", "obs_first_E"]].round(3).to_string(index=False))
    print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
