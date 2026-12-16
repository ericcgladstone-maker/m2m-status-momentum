"""C2X reconciliation analyses (2026-12-12), after GPT's review of the results. Existing data only.

1. Sensitivity of finding 1 to excluding the 2 MA cores (h144, h146) in which D lacks the trend advantage.
2. One signed position estimand, PE = 2 * P(first-listed chosen) - 1, across identical (E), near-identical (N),
   and strongly differentiated (MA top trend tertile) histories, plus AX; and the paired first-listed-in-both share.
3. Luna reasoning-on minus reasoning-off contrasts for those quantities.
4. Prospective T/W contrasts (T-N, W-N, T-W) restored, and direct cross-system differences in T-W.
5. Direct cross-system differences in near-identical position dependence and in later-high preference.
6. Observed versus held-out predicted first-listed rates in E and N, with degenerate fits flagged.
Paired cluster bootstrap over histories (same resamples for every configuration), as in c2x_analysis.py.
"""
import numpy as np
import pandas as pd
import c2x_analysis as A

OUT = A.OUT
man = A.manifest()
M = A.meta(man)
W = A.weights(M, np.random.default_rng(20261212))
cfgs = A.CONFIGS
H = {c: A.history_table(A.request_rows(c, man), M) for c in cfgs}
c_, r_, cell, tert = M.component.values, M.record.values, M.cell.values, M.tert.values
nearzero = M.hid.str.contains(r"\|h144$|\|h146$").values & (c_ == "MA")


def S(h):
    pr1, dl, fE, fb = (h[k].values.astype(float) for k in ("pr1", "delta", "firstE", "fb"))
    pe_paired = dl                     # for a paired history, 2*P(first)-1 = y_first - y_second
    pe_E = 2 * fE - 1
    pe = np.where(c_ == "E", pe_E, pe_paired)
    out = {}
    for rec, m in (("PERF", r_ == "PERF"), ("REP", r_ == "REP"), ("pooled", np.ones_like(r_, bool))):
        def mean(x, mask):
            if rec == "pooled":
                return (A.wmean(W, x, mask & (r_ == "PERF")) + A.wmean(W, x, mask & (r_ == "REP"))) / 2
            return A.wmean(W, x, mask & m)
        out[f"P(D) MA, all cores | {rec}"] = mean(pr1, c_ == "MA")
        out[f"P(D) MA, excl. h144 h146 | {rec}"] = mean(pr1, (c_ == "MA") & ~nearzero)
        for name, mask in (("identical (E)", c_ == "E"), ("near-identical (N)", cell == "N"),
                           ("strong trend (MA top tertile)", (c_ == "MA") & (tert == 3)),
                           ("all MA", c_ == "MA"), ("AX", cell == "AX"), ("AY", cell == "AY"),
                           ("T", cell == "T"), ("W", cell == "W")):
            out[f"PE {name} | {rec}"] = mean(pe, mask)
        for name, mask in (("near-identical (N)", cell == "N"), ("strong trend (MA top tertile)", (c_ == "MA") & (tert == 3))):
            out[f"first-in-both {name} | {rec}"] = mean(fb, mask)
        PX = {q: mean(pr1, cell == q) for q in ("T", "W", "N")}
        out[f"T-N | {rec}"], out[f"W-N | {rec}"], out[f"T-W | {rec}"] = PX["T"] - PX["N"], PX["W"] - PX["N"], PX["T"] - PX["W"]
        out[f"PE N minus PE strong | {rec}"] = out[f"PE near-identical (N) | {rec}"] - out[f"PE strong trend (MA top tertile) | {rec}"]
        out[f"PE E minus PE strong | {rec}"] = out[f"PE identical (E) | {rec}"] - out[f"PE strong trend (MA top tertile) | {rec}"]
    return out


St = {c: S(H[c]) for c in cfgs}


def fmt(v):
    pt, lo, hi = A.summarize(v)
    return pt, lo, hi


rows = [dict(config=c, stat=k, **dict(zip(("est", "lo", "hi"), fmt(v)))) for c in cfgs for k, v in St[c].items()]
E = pd.DataFrame(rows)
E.to_csv(OUT / "reconcile_estimates.csv", index=False)
pairs = [("luna_medium", "luna_none")] + [(c, "gpt41mini") for c in cfgs if c != "gpt41mini"] + [
    ("sonnet55_off", "gemini38flash"), ("haiku55_off", "gemini38flash"), ("sonnet55_off", "sol62_medium"),
    ("sol62_medium", "luna_medium"), ("astra62_medium", "luna_medium"), ("astra62_medium", "sol62_medium")]
D = pd.DataFrame([dict(contrast=f"{x} - {y}", stat=k, **dict(zip(("est", "lo", "hi"), fmt(St[x][k] - St[y][k]))))
                  for x, y in pairs for k in St[x]])
D.to_csv(OUT / "reconcile_contrasts.csv", index=False)

# 6. observed versus held-out predicted (E first-listed share; N first-in-both), flag degenerate fits
P = pd.read_csv(OUT / "f7_predictions.csv")
P["degenerate"] = (P[["beta", "gamma", "sigma"]].abs() > 50).any(axis=1)
obs = []
for c in cfgs:
    for rec in ("PERF", "REP"):
        e = E[(E.config == c)]
        oE = (e[e.stat == f"PE identical (E) | {rec}"].est.iloc[0] + 1) / 2
        oN = e[e.stat == f"first-in-both near-identical (N) | {rec}"].est.iloc[0]
        obs.append(dict(config=c, record=rec, obs_first_E=oE, obs_first_both_N=oN))
O = P.merge(pd.DataFrame(obs), on=["config", "record"])
O["E_obs_minus_pred"] = O.obs_first_E - O.pred_first_E
O["N_obs_minus_pred"] = O.obs_first_both_N - O.pred_first_both_N
O.to_csv(OUT / "reconcile_observed_vs_predicted.csv", index=False)
print("written")
